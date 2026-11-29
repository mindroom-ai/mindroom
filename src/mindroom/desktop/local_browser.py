"""Stable-identity local Playwright browser backend for the Matrix desktop bridge."""

from __future__ import annotations

import asyncio
import importlib.util
import json
import os
import shutil
import sys
from contextlib import suppress
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Any, Literal, cast
from urllib.parse import urlsplit, urlunsplit
from uuid import uuid4

import httpx

from mindroom.atomic_file import atomic_write_bytes_at
from mindroom.background_tasks import run_blocking_until_complete
from mindroom.browser import page_controller as pc
from mindroom.browser.destination_proxy import (
    PROXIED_WEBRTC_ONLY_ARG,
    RELAY_ONLY_PROXY_BYPASS,
    BrowserDestinationProxy,
)
from mindroom.browser.fetch_guard import continue_or_abort_browser_fetch, run_browser_tool_url_check
from mindroom.browser.profile_locks import clear_stale_singleton_locks
from mindroom.desktop.filesystem import DesktopFilesystem, DesktopFilesystemError
from mindroom.desktop.native_config import NativeBrowserConfig, NativeConfigError, validate_local_cdp_url
from mindroom.desktop.playwright_mcp import (
    ALL_BROWSER_ACTIONS,
    MAX_RESULT_CHARS,
    MAX_RESULT_JSON_BYTES,
    STABLE_BROWSER_CONTROL_ACTIONS,
    BrowserProvider,
    BrowserProviderResult,
    PlaywrightActionOutcomeUnknownError,
    PlaywrightBrowserError,
    PlaywrightMCPBrowserProvider,
    browser_action_requires_control,
    optional_browser_bool,
    optional_browser_nonnegative_int,
    optional_browser_positive_int,
    optional_browser_str,
    reject_unexpected_browser_params,
    required_browser_str,
    truncate_result_text,
    validated_browser_image,
)
from mindroom.path_confinement import open_directory_within_root
from mindroom.server_fetch_url import ServerFetchUrlError, validate_server_fetch_url

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from playwright.async_api import Browser, BrowserContext, Page, Playwright

type LocalBrowserMode = Literal["profile", "cdp"]

# Test seam: tests may monkeypatch this directly; normal runtime loads playwright lazily.
async_playwright: Callable[[], Any] | None = None

_LOCAL_BROWSER_MODES = frozenset({"profile", "cdp"})
_CDP_DISCOVERY_MAX_BYTES = 64 * 1024
_CDP_DISCOVERY_TIMEOUT_SECONDS = 10.0
_SNAPSHOT_ALLOWED_PARAMS = frozenset(
    {"targetId", "selector", "depth", "maxChars", "limit", "snapshotFormat", "interactive", "compact", "mode", "refs"},
)
_SCREENSHOT_ALLOWED_PARAMS = frozenset({"targetId", "fullPage", "ref", "element", "type"})
_UPLOAD_ALLOWED_PARAMS = frozenset({"paths", "ref", "inputRef", "element", "targetId", "timeoutMs"})
_DIALOG_ALLOWED_PARAMS = frozenset({"accept", "promptText", "targetId", "timeoutMs"})
_MACOS_CHROMIUM_BINARIES = (
    Path("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"),
    Path("/Applications/Brave Browser.app/Contents/MacOS/Brave Browser"),
    Path("/Applications/Chromium.app/Contents/MacOS/Chromium"),
    Path("/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge"),
)


def is_playwright_installed() -> bool:
    """Return whether ``playwright.async_api`` is importable without importing it eagerly."""
    if "playwright" in sys.modules and sys.modules["playwright"] is None:
        return False
    if "playwright.async_api" in sys.modules:
        return sys.modules["playwright.async_api"] is not None
    try:
        return importlib.util.find_spec("playwright.async_api") is not None
    except (ImportError, ValueError):
        return False


def _cached_playwright_chromium_executable() -> Path | None:
    """Find an installed Playwright Chromium executable in the standard cache without starting a driver."""
    cache_roots: list[Path] = []
    if configured := os.environ.get("PLAYWRIGHT_BROWSERS_PATH"):
        cache_roots.append(Path(configured).expanduser())
    home = Path.home()
    cache_roots.extend([home / ".cache" / "ms-playwright", home / "Library" / "Caches" / "ms-playwright"])
    relative_candidates = (
        Path("chrome-linux/chrome"),
        Path("chrome-linux64/chrome"),
        Path("chrome-mac/Chromium.app/Contents/MacOS/Chromium"),
        Path("chrome-mac-arm64/Google Chrome for Testing.app/Contents/MacOS/Google Chrome for Testing"),
        Path("chrome-mac-x64/Google Chrome for Testing.app/Contents/MacOS/Google Chrome for Testing"),
        Path("chrome-win/chrome.exe"),
    )
    for root in cache_roots:
        if not root.is_dir():
            continue
        for entry in sorted(root.iterdir(), reverse=True):
            if not entry.is_dir() or not entry.name.startswith("chromium-"):
                continue
            for rel in relative_candidates:
                candidate = entry / rel
                if candidate.is_file():
                    return candidate
    return None


def resolve_local_chromium_executable(executable_path: Path | None = None) -> Path | None:
    """Resolve an available Chromium/Chrome executable for profile mode, or None if unavailable."""
    if executable_path is not None:
        resolved = executable_path.expanduser()
        return resolved if resolved.is_file() else None
    if cached := _cached_playwright_chromium_executable():
        return cached
    for binary in ("chromium", "chromium-browser", "google-chrome", "google-chrome-stable", "brave-browser"):
        if found := shutil.which(binary):
            return Path(found)
    if sys.platform == "darwin":
        for app_binary in _MACOS_CHROMIUM_BINARIES:
            if app_binary.is_file():
                return app_binary
    return None


def local_browser_runtime_available(browser_config: NativeBrowserConfig) -> bool:
    """Check whether the runtime required by ``browser_config.mode`` is actually available."""
    if browser_config.mode == "extension":
        return shutil.which("npx") is not None
    if not is_playwright_installed():
        return False
    if browser_config.mode == "cdp":
        return True
    return resolve_local_chromium_executable(browser_config.executable_path) is not None


def _load_async_playwright() -> Callable[[], Any]:
    """Return the Playwright async entrypoint lazily so non-local modes never require Playwright."""
    if async_playwright is not None:
        return async_playwright
    if "playwright" in sys.modules and sys.modules["playwright"] is None:
        msg = (
            "Playwright is not installed on this computer. "
            "Install it (`uv pip install playwright && uv run playwright install chromium`) "
            "or switch desktop browser mode to 'extension'."
        )
        raise PlaywrightBrowserError(msg)
    try:
        from playwright.async_api import async_playwright as pw_async_playwright  # noqa: PLC0415
    except ImportError as exc:
        msg = (
            "Playwright is not installed on this computer. "
            "Install it (`uv pip install playwright && uv run playwright install chromium`) "
            "or switch desktop browser mode to 'extension'."
        )
        raise PlaywrightBrowserError(msg) from exc
    return pw_async_playwright


def _cdp_version_url(validated_url: str) -> str:
    parts = urlsplit(validated_url)
    path = parts.path or ""
    if path in {"", "/"}:
        version_path = "/json/version"
    elif path.endswith("/json/version"):
        version_path = path
    else:
        version_path = f"{path.rstrip('/')}/json/version"
    return urlunsplit((parts.scheme.lower(), parts.netloc, version_path, "", ""))


def _extract_validated_cdp_ws_url(response: httpx.Response) -> str:
    if response.is_redirect or 300 <= response.status_code < 400:
        msg = "Local CDP endpoint returned a redirect, which is not allowed."
        raise PlaywrightBrowserError(msg)
    if response.status_code != 200:
        msg = f"Local CDP endpoint returned HTTP {response.status_code}."
        raise PlaywrightBrowserError(msg)
    if len(response.content) > _CDP_DISCOVERY_MAX_BYTES:
        msg = "Local CDP /json/version response exceeded size limit."
        raise PlaywrightBrowserError(msg)
    try:
        metadata = json.loads(response.content.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        msg = "Local CDP /json/version did not return valid JSON."
        raise PlaywrightBrowserError(msg) from exc
    if not isinstance(metadata, dict):
        msg = "Local CDP /json/version must return a JSON object."
        raise PlaywrightBrowserError(msg)
    ws_url = metadata.get("webSocketDebuggerUrl")
    if not isinstance(ws_url, str) or not ws_url.strip():
        msg = "Local CDP /json/version did not provide webSocketDebuggerUrl."
        raise PlaywrightBrowserError(msg)
    try:
        validated_ws = validate_local_cdp_url(ws_url)
    except NativeConfigError as exc:
        msg = "Local CDP endpoint returned a non-loopback or invalid webSocketDebuggerUrl."
        raise PlaywrightBrowserError(msg) from exc
    if urlsplit(validated_ws).scheme.lower() not in {"ws", "wss"}:
        msg = "Local CDP endpoint webSocketDebuggerUrl must use ws:// or wss://."
        raise PlaywrightBrowserError(msg)
    return validated_ws


async def resolve_local_cdp_ws_url(cdp_url: str, *, timeout_seconds: float = _CDP_DISCOVERY_TIMEOUT_SECONDS) -> str:
    """Resolve an HTTP(S) local CDP URL to a validated loopback WebSocket debugger URL without following redirects."""
    try:
        validated = validate_local_cdp_url(cdp_url)
    except NativeConfigError as exc:
        raise PlaywrightBrowserError(str(exc)) from exc
    if urlsplit(validated).scheme.lower() in {"ws", "wss"}:
        return validated
    version_url = _cdp_version_url(validated)
    try:
        async with httpx.AsyncClient(
            follow_redirects=False,
            trust_env=False,
            timeout=min(timeout_seconds, _CDP_DISCOVERY_TIMEOUT_SECONDS),
        ) as client:
            response = await client.get(version_url)
    except httpx.HTTPError as exc:
        msg = f"Could not reach local CDP endpoint {version_url}: {exc}"
        raise PlaywrightBrowserError(msg) from exc
    return _extract_validated_cdp_ws_url(response)


def _browser_is_connected(browser: Browser) -> bool:
    checker = getattr(browser, "is_connected", None)
    return bool(checker()) if callable(checker) else True


def _json_byte_len(value: object) -> int:
    return len(json.dumps(value, allow_nan=False, separators=(",", ":")).encode())


def _bound_json_value(value: object, *, max_bytes: int = MAX_RESULT_JSON_BYTES) -> tuple[object, bool]:
    """Ensure an evaluate result is finite JSON within the inline desktop reply budget."""
    try:
        encoded = json.dumps(value, allow_nan=False, separators=(",", ":")).encode()
    except (TypeError, ValueError):
        return truncate_result_text(str(value), max_chars=MAX_RESULT_CHARS), True
    if len(encoded) <= max_bytes:
        return value, False
    if isinstance(value, str):
        return truncate_result_text(value, max_chars=MAX_RESULT_CHARS), True
    return truncate_result_text(encoded.decode("utf-8"), max_chars=MAX_RESULT_CHARS), True


def _bound_list_entries(
    entries: list[dict[str, Any]],
    *,
    keep_latest: bool,
    max_bytes: int = MAX_RESULT_JSON_BYTES,
) -> tuple[list[dict[str, Any]], bool]:
    """Trim a list of JSON dicts so its serialized form fits within ``max_bytes``."""
    if _json_byte_len(entries) <= max_bytes:
        return entries, False
    trimmed = list(entries)
    while trimmed and _json_byte_len(trimmed) > max_bytes:
        trimmed.pop(0 if keep_latest else -1)
    return trimmed, True


class LocalPlaywrightDesktopBrowser:
    """Stable-identity desktop browser provider backed by local Playwright persistent profile or CDP.

    Every page-bound operation resolves a bridge-owned immutable ``target_id -> Page`` handle
    and verifies liveness immediately before dispatch. Closed or unknown targets always fail
    closed without falling back to neighbor tabs.
    """

    def __init__(
        self,
        *,
        mode: LocalBrowserMode,
        output_dir: Path,
        profile_dir: Path | None = None,
        executable_path: Path | None = None,
        cdp_url: str | None = None,
        call_timeout_seconds: float = 90.0,
        allow_private_networks: bool = False,
        headless: bool = False,
        filesystem: DesktopFilesystem | None = None,
    ) -> None:
        if mode not in _LOCAL_BROWSER_MODES:
            msg = "Local desktop browser mode must be 'profile' or 'cdp'."
            raise ValueError(msg)
        if isinstance(call_timeout_seconds, bool) or not 1 <= call_timeout_seconds <= 120:
            msg = "Local desktop browser timeout must be between 1 and 120 seconds."
            raise ValueError(msg)
        validated_cdp_url: str | None = None
        if mode == "cdp":
            if cdp_url is None:
                msg = "Local desktop browser mode 'cdp' requires cdp_url."
                raise ValueError(msg)
            try:
                validated_cdp_url = validate_local_cdp_url(cdp_url)
            except NativeConfigError as exc:
                raise ValueError(str(exc)) from exc
        elif cdp_url is not None:
            try:
                validated_cdp_url = validate_local_cdp_url(cdp_url)
            except NativeConfigError as exc:
                raise ValueError(str(exc)) from exc

        self._mode: LocalBrowserMode = mode
        self._output_dir = output_dir.expanduser().resolve()
        self._profile_dir = profile_dir.expanduser().resolve() if profile_dir is not None else None
        self._executable_path = executable_path.expanduser().resolve() if executable_path is not None else None
        self._cdp_url = validated_cdp_url
        self._call_timeout_seconds = float(call_timeout_seconds)
        self._allow_private_networks = allow_private_networks
        self._headless = headless
        self._filesystem = filesystem

        self._playwright: Playwright | None = None
        self._browser: Browser | None = None
        self._context: BrowserContext | None = None
        self._destination_proxy: BrowserDestinationProxy | None = None
        self._watched_context_ids: set[int] = set()
        self._owned_page_ids: set[int] = set()
        self._cleanup_tasks: set[asyncio.Task[None]] = set()
        self._registry = pc.BrowserTabRegistry(fallback_active_on_close=False, fallback_to_any_tab=False)
        self._lifecycle_lock = asyncio.Lock()
        self._upload_lock = asyncio.Lock()
        self._closed = False
        self._stopping = False

    @property
    def mode(self) -> LocalBrowserMode:
        """Return whether this provider runs a persistent profile or attaches over local CDP."""
        return self._mode

    @property
    def stable_targeting(self) -> bool:
        """Return True because every tab maps to a bridge-owned immutable Page handle."""
        return True

    @property
    def provider_name(self) -> str:
        """Return the wire provider identifier for this mode."""
        return f"local_playwright_{self._mode}"

    @property
    def running(self) -> bool:
        """Return whether the local browser session is currently live."""
        if self._closed or self._stopping:
            return False
        if self._mode == "cdp":
            return self._browser is not None and _browser_is_connected(self._browser)
        if self._context is None:
            return False
        browser = getattr(self._context, "browser", None)
        return not (browser is not None and not _browser_is_connected(browser))

    def capabilities(self) -> dict[str, object]:
        """Report full stable-targeted capabilities for desktop status responses."""
        return {**self._capability_fields(), "running": self.running}

    def _capability_fields(self) -> dict[str, object]:
        fields: dict[str, object] = {
            "mode": self._mode,
            "stable_targeting": True,
            "supported_control_actions": list(STABLE_BROWSER_CONTROL_ACTIONS),
        }
        if self._mode == "cdp":
            fields["cdp_policy"] = "explicit_navigations_and_bridge_owned_tabs"
        return fields

    def _base_payload(self, action: str, *, running: bool | None = None) -> dict[str, object]:
        return {
            **self._capability_fields(),
            "action": action,
            "provider": self.provider_name,
            "running": self.running if running is None else running,
            "status": "ok",
        }

    async def execute(self, action: str, parameters: dict[str, object]) -> BrowserProviderResult:  # noqa: C901, PLR0911, PLR0912
        """Execute one validated desktop browser action with immutable target verification."""
        if action not in ALL_BROWSER_ACTIONS:
            msg = f"Unsupported Playwright browser action: {action}."
            raise PlaywrightBrowserError(msg)
        if self._closed:
            msg = "Playwright browser provider is closed."
            raise PlaywrightBrowserError(msg)

        if action == "profiles":
            reject_unexpected_browser_params(parameters, frozenset())
            return BrowserProviderResult(
                {**self._base_payload(action), "profiles": [self._mode], "selected_profile": self._mode},
            )
        if action == "status":
            reject_unexpected_browser_params(parameters, frozenset())
            return await self._tab_state_result("status", include_tab_count=True)
        if action == "tabs":
            reject_unexpected_browser_params(parameters, frozenset())
            return await self._tab_state_result("tabs", include_tab_count=False)
        if action == "start":
            reject_unexpected_browser_params(parameters, frozenset())
            await self._ensure_started()
            return await self._tab_state_result("start", include_tab_count=True)
        if action == "stop":
            reject_unexpected_browser_params(parameters, frozenset())
            await self._stop_session(permanent=False)
            return BrowserProviderResult(self._base_payload("stop", running=False))
        if action == "open":
            return await self._open_action(parameters)
        if action == "snapshot":
            return await self._snapshot_action(parameters)
        if action == "screenshot":
            return await self._screenshot_action(parameters)
        if action == "console":
            return await self._console_action(parameters)
        if action == "focus":
            return await self._focus_action(parameters)
        if action == "close":
            return await self._close_action(parameters)
        if action == "navigate":
            return await self._navigate_action(parameters)
        if action == "act":
            return await self._act_action(parameters)
        if action == "dialog":
            return await self._dialog_action(parameters)
        if action == "pdf":
            return await self._pdf_action(parameters)
        if action == "upload":
            return await self._upload_action(parameters)

        msg = f"Unsupported Playwright browser action: {action}."
        raise PlaywrightBrowserError(msg)

    async def close(self) -> None:
        """Permanently close the provider and release all owned resources."""
        await self._stop_session(permanent=True)
        if self._cleanup_tasks:
            await asyncio.gather(*tuple(self._cleanup_tasks), return_exceptions=True)

    async def _run_dispatched[T](self, action: str, call: Awaitable[T]) -> T:
        """Await one post-dispatch Playwright call with timeout and outcome-unknown error mapping."""
        requires_control = browser_action_requires_control(action)
        try:
            return await pc.within_seconds(self._call_timeout_seconds, call)
        except TimeoutError as exc:
            detail = (
                f"Local desktop browser action {action} did not finish within {self._call_timeout_seconds:g} seconds."
            )
            if requires_control:
                raise PlaywrightActionOutcomeUnknownError(detail) from exc
            raise PlaywrightBrowserError(detail) from exc
        except PlaywrightBrowserError:
            raise
        except Exception as exc:
            detail = truncate_result_text(
                f"Local desktop browser action {action} failed: {exc}",
                max_chars=MAX_RESULT_CHARS,
            )
            if requires_control:
                raise PlaywrightActionOutcomeUnknownError(detail) from exc
            raise PlaywrightBrowserError(detail) from exc

    async def _ensure_started(self) -> None:
        async with self._lifecycle_lock:
            if self._closed:
                msg = "Playwright browser provider is closed."
                raise PlaywrightBrowserError(msg)
            if self.running:
                await self._sync_contexts()
                return
            await self._teardown_handles()
            await self._launch_or_connect_locked()

    async def _launch_or_connect_locked(self) -> None:
        pw_factory = _load_async_playwright()
        resolved_cdp_ws: str | None = None
        if self._mode == "cdp":
            assert self._cdp_url is not None
            # Validate & resolve /json/version BEFORE starting Playwright so redirect/non-loopback errors fail cleanly.
            resolved_cdp_ws = await resolve_local_cdp_ws_url(
                self._cdp_url,
                timeout_seconds=self._call_timeout_seconds,
            )

        manager = pw_factory()
        try:
            playwright = await pc.within_seconds(self._call_timeout_seconds, manager.start())
            self._playwright = playwright
            if self._mode == "profile":
                await self._launch_profile_locked(playwright)
            else:
                assert resolved_cdp_ws is not None
                await self._connect_cdp_locked(playwright, resolved_cdp_ws)
        except BaseException as exc:
            await self._teardown_handles()
            if isinstance(exc, asyncio.CancelledError):
                raise
            if isinstance(exc, PlaywrightBrowserError):
                raise
            if pc.is_playwright_error(exc):
                friendly = pc.friendly_playwright_browser_error_message(cast("Exception", exc))
                if friendly is not None:
                    raise PlaywrightActionOutcomeUnknownError(friendly) from exc
            detail = truncate_result_text(
                f"Failed to start local desktop browser ({self._mode}): {exc}",
                max_chars=MAX_RESULT_CHARS,
            )
            raise PlaywrightActionOutcomeUnknownError(detail) from exc

    async def _launch_profile_locked(self, playwright: Playwright) -> None:
        profile_dir = self._profile_dir or (self._output_dir / "profile")
        profile_dir.mkdir(parents=True, exist_ok=True)
        profile_dir.chmod(0o700)
        clear_stale_singleton_locks(profile_dir)

        destination_proxy = BrowserDestinationProxy(allow_private_networks=self._allow_private_networks)
        await destination_proxy.start()
        self._destination_proxy = destination_proxy

        launch_kwargs: dict[str, Any] = {
            "args": [PROXIED_WEBRTC_ONLY_ARG],
            "headless": self._headless,
            "proxy": {"server": destination_proxy.endpoint, "bypass": RELAY_ONLY_PROXY_BYPASS},
            "service_workers": "block",
            "user_data_dir": str(profile_dir),
            "viewport": {"height": pc.VIEWPORT_HEIGHT, "width": pc.VIEWPORT_WIDTH},
        }
        executable = self._executable_path
        if executable is None and _cached_playwright_chromium_executable() is None:
            executable = resolve_local_chromium_executable(None)
        if executable is not None:
            launch_kwargs["executable_path"] = str(executable)
        pc.give_chromium_a_short_tmpdir(launch_kwargs)
        context = await pc.within_seconds(
            self._call_timeout_seconds,
            playwright.chromium.launch_persistent_context(**launch_kwargs),
        )
        self._context = context
        context.on("close", lambda _ctx=None: self._on_context_closed(context))
        await self._attach_profile_context(context)
        if not self._registry.tabs:
            page = await context.new_page()
            self._registry.active_target_id = self._registry.register(page, attach_dialog_handler=True)
        elif self._registry.active_target_id is None:
            self._registry.active_target_id = next(iter(self._registry.tabs))

    async def _connect_cdp_locked(self, playwright: Playwright, ws_url: str) -> None:
        browser = await pc.within_seconds(
            self._call_timeout_seconds,
            playwright.chromium.connect_over_cdp(
                ws_url,
                timeout=int(self._call_timeout_seconds * 1000),
            ),
        )
        self._browser = browser
        on_disconnect = getattr(browser, "on", None)
        if callable(on_disconnect):
            on_disconnect("disconnected", lambda _b=None: self._on_cdp_disconnected(browser))
        self._context = browser.contexts[0] if browser.contexts else await browser.new_context()
        await self._sync_contexts()
        if self._registry.active_target_id is None and self._registry.tabs:
            self._registry.active_target_id = next(iter(self._registry.tabs))

    def _on_context_closed(self, closed_context: BrowserContext) -> None:
        """Reset dead profile handles immediately if Chromium is quit externally."""
        if self._context is not closed_context or self._stopping:
            return
        self._context = None
        self._watched_context_ids.discard(id(closed_context))
        self._owned_page_ids.clear()
        self._registry.clear()
        dead_playwright, self._playwright = self._playwright, None
        dead_proxy, self._destination_proxy = self._destination_proxy, None
        self._schedule_dead_resource_cleanup(dead_playwright, dead_proxy)

    def _on_cdp_disconnected(self, disconnected_browser: Browser) -> None:
        """Reset dead CDP handles immediately if the remote browser closes."""
        if self._browser is not disconnected_browser or self._stopping:
            return
        self._browser = None
        self._context = None
        self._watched_context_ids.clear()
        self._owned_page_ids.clear()
        self._registry.clear()
        dead_playwright, self._playwright = self._playwright, None
        self._schedule_dead_resource_cleanup(dead_playwright, None)

    def _schedule_dead_resource_cleanup(
        self,
        dead_playwright: Playwright | None,
        dead_proxy: BrowserDestinationProxy | None,
    ) -> None:
        if dead_playwright is None and dead_proxy is None:
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return

        async def _cleanup() -> None:
            try:
                if dead_playwright is not None:
                    with suppress(Exception):
                        await dead_playwright.stop()
            finally:
                if dead_proxy is not None:
                    with suppress(Exception):
                        await dead_proxy.close()

        task = loop.create_task(_cleanup())
        self._cleanup_tasks.add(task)
        task.add_done_callback(self._cleanup_tasks.discard)

    async def _stop_session(self, *, permanent: bool) -> None:
        async with self._lifecycle_lock:
            self._stopping = True
            if permanent:
                self._closed = True
            try:
                await self._teardown_handles()
            finally:
                self._stopping = False

    async def _teardown_handles(self) -> None:
        context, self._context = self._context, None
        browser, self._browser = self._browser, None
        playwright, self._playwright = self._playwright, None
        destination_proxy, self._destination_proxy = self._destination_proxy, None
        self._watched_context_ids.clear()
        self._owned_page_ids.clear()
        self._registry.clear()
        try:
            if self._mode == "profile" and context is not None:
                with suppress(Exception):
                    await context.close()
            elif self._mode == "cdp" and browser is not None:
                # In Playwright connect_over_cdp, browser.close() disconnects CDP without killing the external browser.
                with suppress(Exception):
                    await browser.close()
        finally:
            try:
                if playwright is not None:
                    with suppress(Exception):
                        await playwright.stop()
            finally:
                if destination_proxy is not None:
                    with suppress(Exception):
                        await destination_proxy.close()

    def _contexts(self) -> tuple[BrowserContext, ...]:
        if self._mode == "cdp" and self._browser is not None:
            contexts = tuple(self._browser.contexts)
            if contexts:
                return contexts
        return (self._context,) if self._context is not None else ()

    def _live_pages(self) -> tuple[Page, ...]:
        return tuple(page for context in self._contexts() for page in context.pages)

    async def _attach_profile_context(self, context: BrowserContext) -> None:
        context_id = id(context)
        if context_id not in self._watched_context_ids:
            self._watched_context_ids.add(context_id)
            route_installer = getattr(context, "route", None)
            if callable(route_installer):
                await route_installer(
                    "**/*",
                    lambda route: continue_or_abort_browser_fetch(
                        route,
                        allow_private_networks=self._allow_private_networks,
                    ),
                )
            context.on("page", lambda page: self._registry.register(page, attach_dialog_handler=True))
        for page in context.pages:
            if not page.is_closed():
                self._registry.register(page, attach_dialog_handler=True)

    async def _attach_cdp_context(self, context: BrowserContext) -> None:
        """Observe existing CDP contexts without installing catch-all routes or auto-dismissing user dialogs."""
        context_id = id(context)
        if context_id not in self._watched_context_ids:
            self._watched_context_ids.add(context_id)
            context.on(
                "page",
                lambda page: self._registry.register(
                    page,
                    attach_dialog_handler=id(page) in self._owned_page_ids,
                ),
            )
        for page in context.pages:
            if not page.is_closed():
                self._registry.register(page, attach_dialog_handler=id(page) in self._owned_page_ids)

    async def _sync_contexts(self) -> None:
        for context in self._contexts():
            if self._mode == "profile":
                await self._attach_profile_context(context)
            else:
                await self._attach_cdp_context(context)

    async def _primary_context(self) -> BrowserContext:
        contexts = self._contexts()
        if contexts:
            return contexts[0]
        if self._mode == "cdp" and self._browser is not None:
            context = await self._browser.new_context()
            self._context = context
            await self._attach_cdp_context(context)
            return context
        msg = "Local desktop browser context is unavailable."
        raise PlaywrightBrowserError(msg)

    async def _require_bound_tab(
        self,
        target_id: str | None,
        *,
        action: str,
        require_explicit: bool = False,
    ) -> tuple[str, pc.BrowserTabState]:
        """Resolve and verify a live Page handle immediately before dispatch; fail closed on closed/missing targets."""
        if not self.running:
            msg = (
                f"Local desktop browser is not running for action={action}. "
                "Run browser_control(action='start', target='desktop') or open a tab first."
            )
            raise PlaywrightBrowserError(msg)
        if require_explicit and target_id is None:
            msg = f"targetId is required for action={action}."
            raise PlaywrightBrowserError(msg)
        await self._sync_contexts()
        live_pages = self._live_pages()
        try:
            tab = self._registry.find(target_id, live_pages=live_pages)
        except ValueError:
            if target_id is not None and target_id in self._registry.tabs:
                self._registry.remove(target_id)
            msg = (
                f"Desktop browser tab {target_id!r} was not found or is already closed. "
                "Run browser_read(action='tabs', target='desktop') to inspect open tabs."
            )
            raise PlaywrightBrowserError(msg) from None
        if tab is None:
            active_id = self._registry.active_target_id
            if active_id is not None and active_id in self._registry.tabs:
                self._registry.remove(active_id)
            msg = (
                "No live desktop browser tab is currently active. "
                "Pass an explicit targetId from browser_read(action='tabs', target='desktop'), "
                "focus a tab, or open a new tab first."
            )
            raise PlaywrightBrowserError(msg)
        if tab.page.is_closed():
            self._registry.remove(tab.target_id)
            msg = f"Desktop browser tab {tab.target_id!r} closed before dispatch."
            raise PlaywrightBrowserError(msg)
        return tab.target_id, tab

    async def _validate_url(self, raw_url: str) -> str:
        try:
            return await run_browser_tool_url_check(
                validate_server_fetch_url,
                raw_url,
                allow_private_networks=self._allow_private_networks,
            )
        except (ServerFetchUrlError, ValueError) as exc:
            raise PlaywrightBrowserError(str(exc)) from exc

    async def _tab_state_result(self, action: str, *, include_tab_count: bool) -> BrowserProviderResult:
        if not self.running:
            payload: dict[str, object] = {
                **self._base_payload(action, running=False),
                "activeTargetId": None,
                "tabs": [],
            }
            if include_tab_count:
                payload["tabCount"] = 0
            return BrowserProviderResult(payload)
        await self._sync_contexts()
        tabs = await self._registry.list_tabs()
        payload = {
            **self._base_payload(action, running=True),
            "activeTargetId": self._registry.active_target_id,
            "tabs": tabs,
        }
        if include_tab_count:
            payload["tabCount"] = len(tabs)
        return BrowserProviderResult(payload)

    async def _open_action(self, parameters: dict[str, object]) -> BrowserProviderResult:
        reject_unexpected_browser_params(parameters, frozenset({"targetUrl"}))
        validated_url = await self._validate_url(required_browser_str(parameters, "targetUrl"))
        await self._ensure_started()

        async def do_open() -> tuple[str, str, str]:
            context = await self._primary_context()
            page = await context.new_page()
            self._owned_page_ids.add(id(page))
            target_id = self._registry.register(page, attach_dialog_handler=True)
            if self._mode == "cdp":
                # Scope fetch filtering strictly to bridge-owned tabs; never intercept pre-existing user contexts.
                page_route = getattr(page, "route", None)
                if callable(page_route):
                    await page_route(
                        "**/*",
                        lambda route: continue_or_abort_browser_fetch(
                            route,
                            allow_private_networks=self._allow_private_networks,
                        ),
                    )
            self._registry.active_target_id = target_id
            with suppress(Exception):
                await page.bring_to_front()
            await pc.goto_page(page, validated_url, timeout_ms=pc.DEFAULT_TIMEOUT_MS)
            return target_id, await page.title(), page.url

        target_id, title, url = await self._run_dispatched("open", do_open())
        return BrowserProviderResult(
            {**self._base_payload("open", running=True), "targetId": target_id, "title": title, "url": url},
        )

    async def _focus_action(self, parameters: dict[str, object]) -> BrowserProviderResult:
        reject_unexpected_browser_params(parameters, frozenset({"targetId"}))
        resolved_target_id, tab = await self._require_bound_tab(
            optional_browser_str(parameters, "targetId"),
            action="focus",
            require_explicit=True,
        )

        async def do_focus() -> tuple[str, str]:
            await tab.page.bring_to_front()
            self._registry.active_target_id = resolved_target_id
            return await tab.page.title(), tab.page.url

        title, url = await self._run_dispatched("focus", do_focus())
        return BrowserProviderResult(
            {**self._base_payload("focus", running=True), "targetId": resolved_target_id, "title": title, "url": url},
        )

    async def _close_action(self, parameters: dict[str, object]) -> BrowserProviderResult:
        reject_unexpected_browser_params(parameters, frozenset({"targetId"}))
        resolved_target_id, tab = await self._require_bound_tab(
            optional_browser_str(parameters, "targetId"),
            action="close",
        )

        async def do_close() -> None:
            await tab.page.close()
            self._owned_page_ids.discard(id(tab.page))
            self._registry.remove(resolved_target_id)

        await self._run_dispatched("close", do_close())
        return BrowserProviderResult({**self._base_payload("close", running=True), "targetId": resolved_target_id})

    async def _navigate_action(self, parameters: dict[str, object]) -> BrowserProviderResult:
        reject_unexpected_browser_params(parameters, frozenset({"targetUrl", "targetId"}))
        validated_url = await self._validate_url(required_browser_str(parameters, "targetUrl"))
        resolved_target_id, tab = await self._require_bound_tab(
            optional_browser_str(parameters, "targetId"),
            action="navigate",
        )

        async def do_navigate() -> tuple[str, str]:
            title, url = await pc.navigate_tab(tab, validated_url, timeout_ms=pc.DEFAULT_TIMEOUT_MS)
            self._registry.active_target_id = resolved_target_id
            return title, url

        title, url = await self._run_dispatched("navigate", do_navigate())
        return BrowserProviderResult(
            {
                **self._base_payload("navigate", running=True),
                "targetId": resolved_target_id,
                "title": title,
                "url": url,
            },
        )

    async def _snapshot_action(self, parameters: dict[str, object]) -> BrowserProviderResult:
        reject_unexpected_browser_params(parameters, _SNAPSHOT_ALLOWED_PARAMS)
        requested_target_id = optional_browser_str(parameters, "targetId")
        selector = optional_browser_str(parameters, "selector")
        depth = optional_browser_positive_int(parameters, "depth")
        max_chars = optional_browser_nonnegative_int(parameters, "maxChars")
        limit = optional_browser_positive_int(parameters, "limit")
        snapshot_format = optional_browser_str(parameters, "snapshotFormat")
        interactive = optional_browser_bool(parameters, "interactive")
        compact = optional_browser_bool(parameters, "compact")
        snapshot_mode = optional_browser_str(parameters, "mode")
        refs_mode = optional_browser_str(parameters, "refs")
        _, tab = await self._require_bound_tab(requested_target_id, action="snapshot")

        effective_max_chars = min(max_chars, MAX_RESULT_CHARS) if max_chars and max_chars > 0 else MAX_RESULT_CHARS
        snapshot_payload = await self._run_dispatched(
            "snapshot",
            pc.capture_snapshot(
                tab,
                snapshot_format=snapshot_format,
                limit=limit,
                max_chars=effective_max_chars,
                mode=snapshot_mode,
                refs_mode=refs_mode,
                interactive=interactive,
                compact=compact,
                depth=depth,
                selector=selector,
            ),
        )
        if "snapshot" in snapshot_payload and isinstance(snapshot_payload["snapshot"], str):
            snapshot_payload["snapshot"] = truncate_result_text(
                snapshot_payload["snapshot"],
                max_chars=effective_max_chars,
            )
        elif "elements" in snapshot_payload and isinstance(snapshot_payload["elements"], list):
            elements, truncated = _bound_list_entries(snapshot_payload["elements"], keep_latest=False)
            snapshot_payload["elements"] = elements
            snapshot_payload["count"] = len(elements)
            if truncated:
                snapshot_payload["truncated"] = True

        result_payload: dict[str, object] = {**snapshot_payload, **self._base_payload("snapshot", running=True)}
        if snapshot_mode is not None:
            result_payload["snapshotMode"] = snapshot_mode
        return BrowserProviderResult(result_payload)

    async def _screenshot_action(self, parameters: dict[str, object]) -> BrowserProviderResult:
        reject_unexpected_browser_params(parameters, _SCREENSHOT_ALLOWED_PARAMS)
        full_page = optional_browser_bool(parameters, "fullPage") or False
        image_type = optional_browser_str(parameters, "type")
        if image_type is not None and image_type not in {"png", "jpeg"}:
            msg = "Browser parameter type must be 'png' or 'jpeg'."
            raise PlaywrightBrowserError(msg)
        resolved_target_id, tab = await self._require_bound_tab(
            optional_browser_str(parameters, "targetId"),
            action="screenshot",
        )
        image_bytes, resolved_type, selector = await self._run_dispatched(
            "screenshot",
            pc.capture_screenshot(
                tab,
                full_page=full_page,
                ref=optional_browser_str(parameters, "ref"),
                element=optional_browser_str(parameters, "element"),
                image_type=image_type,
            ),
        )
        image = validated_browser_image(image_bytes, f"image/{resolved_type}")
        return BrowserProviderResult(
            payload={
                **self._base_payload("screenshot", running=True),
                "fullPage": full_page,
                "selector": selector,
                "targetId": resolved_target_id,
                "type": resolved_type,
            },
            image=image,
        )

    async def _console_action(self, parameters: dict[str, object]) -> BrowserProviderResult:
        reject_unexpected_browser_params(parameters, frozenset({"targetId", "level"}))
        requested_target_id = optional_browser_str(parameters, "targetId")
        level = optional_browser_str(parameters, "level")
        if not self.running:
            if requested_target_id is not None:
                msg = f"Desktop browser is not running; cannot read console for tab {requested_target_id!r}."
                raise PlaywrightBrowserError(msg)
            return BrowserProviderResult(
                {**self._base_payload("console", running=False), "entries": [], "level": level, "targetId": None},
            )
        selected_tab: pc.BrowserTabState | None = None
        if requested_target_id is not None:
            _, selected_tab = await self._require_bound_tab(requested_target_id, action="console")
        else:
            await self._sync_contexts()
        entries = pc.collect_console(
            self._registry.tabs,
            target_id=requested_target_id,
            level=level,
            selected_tab=selected_tab,
        )
        bounded_entries, truncated = _bound_list_entries(entries, keep_latest=True)
        payload: dict[str, object] = {
            **self._base_payload("console", running=True),
            "entries": bounded_entries,
            "level": level,
            "targetId": requested_target_id,
        }
        if truncated:
            payload["truncated"] = True
        return BrowserProviderResult(payload)

    async def _dialog_action(self, parameters: dict[str, object]) -> BrowserProviderResult:
        reject_unexpected_browser_params(parameters, _DIALOG_ALLOWED_PARAMS)
        accept = optional_browser_bool(parameters, "accept") or False
        prompt_text = optional_browser_str(parameters, "promptText")
        timeout_ms = optional_browser_positive_int(parameters, "timeoutMs")
        resolved_target_id, tab = await self._require_bound_tab(
            optional_browser_str(parameters, "targetId"),
            action="dialog",
        )
        pc.arm_dialog(
            tab,
            accept=accept,
            prompt_text=prompt_text,
            attach_once_if_unattached=self._mode == "cdp",
        )
        return BrowserProviderResult(
            {
                **self._base_payload("dialog", running=True),
                "accept": accept,
                "armed": True,
                "promptText": prompt_text,
                "targetId": resolved_target_id,
                "timeoutMs": timeout_ms,
            },
        )

    async def _pdf_action(self, parameters: dict[str, object]) -> BrowserProviderResult:
        reject_unexpected_browser_params(parameters, frozenset({"targetId"}))
        resolved_target_id, tab = await self._require_bound_tab(
            optional_browser_str(parameters, "targetId"),
            action="pdf",
        )
        pdf_bytes = await self._run_dispatched("pdf", pc.capture_pdf(tab))
        output_path = await run_blocking_until_complete(self._write_pdf_artifact, pdf_bytes)
        return BrowserProviderResult(
            {
                **self._base_payload("pdf", running=True),
                "bytes": len(pdf_bytes),
                "path": str(output_path),
                "targetId": resolved_target_id,
            },
        )

    def _write_pdf_artifact(self, pdf_bytes: bytes) -> Path:
        self._output_dir.mkdir(parents=True, exist_ok=True)
        self._output_dir.chmod(0o700)
        filename = f"mindroom-{uuid4().hex}.pdf"
        with open_directory_within_root(self._output_dir, Path("pdfs"), create=True) as directory:
            atomic_write_bytes_at(directory, filename, pdf_bytes, file_mode=0o600)
        return self._output_dir / "pdfs" / filename

    async def _upload_action(self, parameters: dict[str, object]) -> BrowserProviderResult:
        reject_unexpected_browser_params(parameters, _UPLOAD_ALLOWED_PARAMS)
        raw_paths = parameters.get("paths")
        if (
            not isinstance(raw_paths, list)
            or not raw_paths
            or any(not isinstance(item, str) or not item.strip() for item in raw_paths)
        ):
            msg = "Browser parameter paths must be a non-empty list of file paths."
            raise PlaywrightBrowserError(msg)
        if self._filesystem is None:
            msg = "Desktop browser upload requires configured desktop file access (allowed local folders)."
            raise PlaywrightBrowserError(msg)

        resolved_target_id, tab = await self._require_bound_tab(
            optional_browser_str(parameters, "targetId"),
            action="upload",
        )
        selector = pc.resolve_selector(
            tab,
            optional_browser_str(parameters, "inputRef")
            or optional_browser_str(parameters, "ref")
            or optional_browser_str(parameters, "element"),
        )
        if selector is None:
            msg = "upload requires ref (snapshot ref or CSS selector)."
            raise PlaywrightBrowserError(msg)
        timeout_ms = optional_browser_positive_int(parameters, "timeoutMs")

        try:
            sources = [self._filesystem.resolve_upload_source(cast("str", path)) for path in raw_paths]
        except DesktopFilesystemError as exc:
            raise PlaywrightBrowserError(str(exc)) from exc

        async with self._upload_lock:
            retained_bytes = sum(open_tab.upload_staged_bytes for open_tab in self._registry.tabs.values())
            staging = TemporaryDirectory(prefix="mindroom-desktop-upload-")
            try:
                staged_paths, staged_bytes = await run_blocking_until_complete(
                    pc.stage_upload_files,
                    sources,
                    Path(staging.name),
                    pc.MAX_STAGED_UPLOAD_BYTES - retained_bytes,
                )
            except BaseException as exc:
                staging.cleanup()
                if isinstance(exc, ValueError):
                    raise PlaywrightBrowserError(str(exc)) from exc
                raise
            await self._run_dispatched(
                "upload",
                pc.attach_staged_upload(
                    tab,
                    selector=selector,
                    staged_paths=staged_paths,
                    staged_bytes=staged_bytes,
                    staging=staging,
                    timeout_ms=timeout_ms,
                    is_closing=lambda: self._closed or self._stopping,
                ),
            )
        return BrowserProviderResult(
            {
                **self._base_payload("upload", running=True),
                "paths": [source.display_path for source in sources],
                "selector": selector,
                "targetId": resolved_target_id,
            },
        )

    async def _act_action(self, parameters: dict[str, object]) -> BrowserProviderResult:
        reject_unexpected_browser_params(parameters, frozenset({"request", "targetId"}))
        raw_request = parameters.get("request")
        if not isinstance(raw_request, dict):
            msg = "Browser parameter request must be an object."
            raise PlaywrightBrowserError(msg)
        request = cast("dict[str, Any]", raw_request)
        param_target_id = optional_browser_str(parameters, "targetId")
        request_target_id = pc.clean_str(request.get("targetId"))
        if param_target_id is not None and request_target_id is not None and param_target_id != request_target_id:
            msg = "Conflicting targetId values in act parameters and request."
            raise PlaywrightBrowserError(msg)
        resolved_target_id, tab = await self._require_bound_tab(request_target_id or param_target_id, action="act")
        try:
            pc.validate_act_request(tab, request)
        except ValueError as exc:
            raise PlaywrightBrowserError(str(exc)) from exc

        async def do_act() -> tuple[str, dict[str, Any]]:
            kind, extra = await pc.execute_act(
                tab,
                request,
                on_close=lambda: (
                    self._owned_page_ids.discard(id(tab.page)),
                    self._registry.remove(resolved_target_id),
                ),
            )
            if kind != "close":
                self._registry.active_target_id = resolved_target_id
            return kind, extra

        try:
            kind, extra = await self._run_dispatched("act", do_act())
        except PlaywrightActionOutcomeUnknownError as exc:
            if isinstance(exc.__cause__, ValueError):
                raise PlaywrightBrowserError(str(exc.__cause__)) from exc.__cause__
            raise

        payload: dict[str, object] = {
            **self._base_payload("act", running=True),
            "kind": kind,
            "targetId": resolved_target_id,
        }
        if "result" in extra:
            bounded_result, truncated = _bound_json_value(extra["result"])
            extra = {**extra, "result": bounded_result}
            if truncated:
                payload["result_truncated"] = True
        payload.update(extra)
        return BrowserProviderResult(payload)


def build_desktop_browser_provider(
    config: NativeBrowserConfig,
    *,
    output_dir: Path,
    extension_token: str | None = None,
    filesystem: DesktopFilesystem | None = None,
    extension_provider_cls: Callable[..., BrowserProvider] = PlaywrightMCPBrowserProvider,
) -> BrowserProvider:
    """Build the configured desktop browser provider for extension, profile, or CDP mode."""
    if config.mode == "extension":
        return extension_provider_cls(
            output_dir=output_dir,
            executable_path=config.executable_path,
            user_data_dir=config.user_data_dir,
            call_timeout_seconds=config.timeout_seconds,
            extension_token=extension_token,
        )
    return LocalPlaywrightDesktopBrowser(
        mode=config.mode,
        output_dir=output_dir,
        profile_dir=config.profile_dir,
        executable_path=config.executable_path,
        cdp_url=config.cdp_url,
        call_timeout_seconds=config.timeout_seconds,
        allow_private_networks=config.allow_private_networks,
        filesystem=filesystem,
    )


__all__ = [
    "LocalBrowserMode",
    "LocalPlaywrightDesktopBrowser",
    "build_desktop_browser_provider",
    "is_playwright_installed",
    "local_browser_runtime_available",
    "resolve_local_cdp_ws_url",
    "resolve_local_chromium_executable",
]
