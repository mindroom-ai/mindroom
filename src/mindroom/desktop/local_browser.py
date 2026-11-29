"""Stable-identity local Playwright browser backend for the Matrix desktop bridge."""

from __future__ import annotations

import asyncio
import json
from contextlib import suppress
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Any, Literal, cast
from uuid import uuid4

from playwright.async_api import Error as PlaywrightError
from playwright.async_api import async_playwright

from mindroom.atomic_file import atomic_write_bytes_at
from mindroom.background_tasks import run_blocking_until_complete
from mindroom.browser.fetch_guard import continue_or_abort_browser_fetch, run_browser_tool_url_check
from mindroom.browser.page_controller import (
    DEFAULT_TIMEOUT_MS,
    MAX_STAGED_UPLOAD_BYTES,
    VIEWPORT_HEIGHT,
    VIEWPORT_WIDTH,
    BrowserTabRegistry,
    BrowserTabState,
    arm_dialog,
    attach_staged_upload,
    capture_pdf,
    capture_screenshot,
    capture_snapshot,
    clean_str,
    collect_console,
    execute_act,
    friendly_playwright_browser_error_message,
    give_chromium_a_short_tmpdir,
    goto_page,
    navigate_tab,
    resolve_selector,
    stage_upload_files,
    validate_act_request,
    within_seconds,
)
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
    truncate_result_text,
    validated_browser_image,
)
from mindroom.path_confinement import open_directory_within_root
from mindroom.server_fetch_url import ServerFetchUrlError, validate_server_fetch_url

if TYPE_CHECKING:
    from collections.abc import Awaitable, Mapping

    from playwright.async_api import Browser, BrowserContext, Page, Playwright

type LocalBrowserMode = Literal["profile", "cdp"]

_LOCAL_BROWSER_MODES = frozenset({"profile", "cdp"})
_SNAPSHOT_ALLOWED_PARAMS = frozenset(
    {"targetId", "selector", "depth", "maxChars", "limit", "snapshotFormat", "interactive", "compact", "mode", "refs"},
)
_SCREENSHOT_ALLOWED_PARAMS = frozenset({"targetId", "fullPage", "ref", "element", "type"})
_UPLOAD_ALLOWED_PARAMS = frozenset({"paths", "ref", "inputRef", "element", "targetId", "timeoutMs"})
_DIALOG_ALLOWED_PARAMS = frozenset({"accept", "promptText", "targetId", "timeoutMs"})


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
        rendered = truncate_result_text(str(value), max_chars=MAX_RESULT_CHARS)
        return rendered, True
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
        if keep_latest:
            trimmed.pop(0)
        else:
            trimmed.pop()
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
        self._watched_context_ids: set[int] = set()
        self._registry = BrowserTabRegistry(fallback_active_on_close=False, fallback_to_any_tab=False)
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

    def set_filesystem(self, filesystem: DesktopFilesystem | None) -> None:
        """Bind the desktop bridge's descriptor-confined filesystem for scoped uploads."""
        self._filesystem = filesystem

    @property
    def running(self) -> bool:
        """Return whether the local browser session is currently live."""
        if self._closed or self._stopping:
            return False
        if self._mode == "cdp":
            return self._browser is not None and _browser_is_connected(self._browser)
        return self._context is not None

    def capabilities(self) -> dict[str, object]:
        """Report full stable-targeted capabilities for desktop status responses."""
        return {
            **self._capability_fields(),
            "running": self.running,
        }

    def _capability_fields(self) -> dict[str, object]:
        return {
            "mode": self._mode,
            "stable_targeting": True,
            "supported_control_actions": list(STABLE_BROWSER_CONTROL_ACTIONS),
        }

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
            _reject_unexpected(parameters, frozenset())
            return BrowserProviderResult(
                {
                    **self._base_payload(action),
                    "profiles": [self._mode],
                    "selected_profile": self._mode,
                },
            )
        if action == "status":
            _reject_unexpected(parameters, frozenset())
            return await self._status_result(action="status")
        if action == "tabs":
            _reject_unexpected(parameters, frozenset())
            return await self._tabs_result()
        if action == "start":
            _reject_unexpected(parameters, frozenset())
            return await self._start_action()
        if action == "stop":
            _reject_unexpected(parameters, frozenset())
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

    async def _run_dispatched[T](self, action: str, call: Awaitable[T]) -> T:
        """Await one post-dispatch Playwright call with timeout and outcome-unknown error mapping."""
        requires_control = browser_action_requires_control(action)
        try:
            return await within_seconds(self._call_timeout_seconds, call)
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
            await self._reset_dead_handles()
            await self._launch_or_connect_locked()

    async def _launch_or_connect_locked(self) -> None:
        manager = async_playwright()
        playwright: Playwright | None = None
        try:
            playwright = await within_seconds(self._call_timeout_seconds, manager.start())
            self._playwright = playwright
            if self._mode == "profile":
                await self._launch_profile_locked(playwright)
            else:
                await self._connect_cdp_locked(playwright)
        except BaseException as exc:
            await self._teardown_handles()
            if isinstance(exc, asyncio.CancelledError):
                raise
            if isinstance(exc, PlaywrightError):
                friendly = friendly_playwright_browser_error_message(exc)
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
        launch_kwargs: dict[str, Any] = {
            "headless": self._headless,
            "service_workers": "block",
            "user_data_dir": str(profile_dir),
            "viewport": {"height": VIEWPORT_HEIGHT, "width": VIEWPORT_WIDTH},
        }
        if self._executable_path is not None:
            launch_kwargs["executable_path"] = str(self._executable_path)
        give_chromium_a_short_tmpdir(launch_kwargs)
        context = await within_seconds(
            self._call_timeout_seconds,
            playwright.chromium.launch_persistent_context(**launch_kwargs),
        )
        self._context = context
        await self._attach_context(context)
        if not self._registry.tabs:
            page = await context.new_page()
            self._registry.active_target_id = self._registry.register(page)
        elif self._registry.active_target_id is None:
            self._registry.active_target_id = next(iter(self._registry.tabs))

    async def _connect_cdp_locked(self, playwright: Playwright) -> None:
        assert self._cdp_url is not None
        browser = await within_seconds(
            self._call_timeout_seconds,
            playwright.chromium.connect_over_cdp(
                self._cdp_url,
                timeout=int(self._call_timeout_seconds * 1000),
            ),
        )
        self._browser = browser
        self._context = browser.contexts[0] if browser.contexts else await browser.new_context()
        await self._sync_contexts()
        if self._registry.active_target_id is None and self._registry.tabs:
            self._registry.active_target_id = next(iter(self._registry.tabs))

    async def _reset_dead_handles(self) -> None:
        if self._playwright is None and self._browser is None and self._context is None:
            return
        await self._teardown_handles()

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
        self._watched_context_ids.clear()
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
            if playwright is not None:
                with suppress(Exception):
                    await playwright.stop()

    def _contexts(self) -> tuple[BrowserContext, ...]:
        if self._mode == "cdp" and self._browser is not None:
            contexts = tuple(self._browser.contexts)
            if contexts:
                return contexts
        return (self._context,) if self._context is not None else ()

    def _live_pages(self) -> tuple[Page, ...]:
        pages: list[Page] = []
        for context in self._contexts():
            pages.extend(context.pages)
        return tuple(pages)

    async def _attach_context(self, context: BrowserContext) -> None:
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
            context.on("page", self._registry.register)
        for page in context.pages:
            if not page.is_closed():
                self._registry.register(page)

    async def _sync_contexts(self) -> None:
        for context in self._contexts():
            await self._attach_context(context)

    async def _primary_context(self) -> BrowserContext:
        contexts = self._contexts()
        if contexts:
            return contexts[0]
        if self._mode == "cdp" and self._browser is not None:
            context = await self._browser.new_context()
            self._context = context
            await self._attach_context(context)
            return context
        msg = "Local desktop browser context is unavailable."
        raise PlaywrightBrowserError(msg)

    async def _require_bound_tab(
        self,
        target_id: str | None,
        *,
        action: str,
        require_explicit: bool = False,
    ) -> tuple[str, BrowserTabState]:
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

    async def _status_result(self, *, action: str) -> BrowserProviderResult:
        if not self.running:
            return BrowserProviderResult(
                {
                    **self._base_payload(action, running=False),
                    "activeTargetId": None,
                    "tabCount": 0,
                    "tabs": [],
                },
            )
        await self._sync_contexts()
        tabs = await self._registry.list_tabs()
        return BrowserProviderResult(
            {
                **self._base_payload(action, running=True),
                "activeTargetId": self._registry.active_target_id,
                "tabCount": len(tabs),
                "tabs": tabs,
            },
        )

    async def _tabs_result(self) -> BrowserProviderResult:
        if not self.running:
            return BrowserProviderResult(
                {
                    **self._base_payload("tabs", running=False),
                    "activeTargetId": None,
                    "tabs": [],
                },
            )
        await self._sync_contexts()
        tabs = await self._registry.list_tabs()
        return BrowserProviderResult(
            {
                **self._base_payload("tabs", running=True),
                "activeTargetId": self._registry.active_target_id,
                "tabs": tabs,
            },
        )

    async def _start_action(self) -> BrowserProviderResult:
        await self._ensure_started()
        return await self._status_result(action="start")

    async def _open_action(self, parameters: dict[str, object]) -> BrowserProviderResult:
        _reject_unexpected(parameters, frozenset({"targetUrl"}))
        raw_url = _required_str(parameters, "targetUrl")
        validated_url = await self._validate_url(raw_url)
        await self._ensure_started()

        async def do_open() -> tuple[str, str, str]:
            context = await self._primary_context()
            page = await context.new_page()
            target_id = self._registry.register(page)
            self._registry.active_target_id = target_id
            with suppress(Exception):
                await page.bring_to_front()
            await goto_page(page, validated_url, timeout_ms=DEFAULT_TIMEOUT_MS)
            return target_id, await page.title(), page.url

        target_id, title, url = await self._run_dispatched("open", do_open())
        return BrowserProviderResult(
            {
                **self._base_payload("open", running=True),
                "targetId": target_id,
                "title": title,
                "url": url,
            },
        )

    async def _focus_action(self, parameters: dict[str, object]) -> BrowserProviderResult:
        _reject_unexpected(parameters, frozenset({"targetId"}))
        requested_target_id = _optional_str(parameters, "targetId")
        resolved_target_id, tab = await self._require_bound_tab(
            requested_target_id,
            action="focus",
            require_explicit=True,
        )

        async def do_focus() -> tuple[str, str]:
            await tab.page.bring_to_front()
            self._registry.active_target_id = resolved_target_id
            return await tab.page.title(), tab.page.url

        title, url = await self._run_dispatched("focus", do_focus())
        return BrowserProviderResult(
            {
                **self._base_payload("focus", running=True),
                "targetId": resolved_target_id,
                "title": title,
                "url": url,
            },
        )

    async def _close_action(self, parameters: dict[str, object]) -> BrowserProviderResult:
        _reject_unexpected(parameters, frozenset({"targetId"}))
        requested_target_id = _optional_str(parameters, "targetId")
        resolved_target_id, tab = await self._require_bound_tab(requested_target_id, action="close")

        async def do_close() -> None:
            await tab.page.close()
            self._registry.remove(resolved_target_id)

        await self._run_dispatched("close", do_close())
        return BrowserProviderResult(
            {
                **self._base_payload("close", running=True),
                "targetId": resolved_target_id,
            },
        )

    async def _navigate_action(self, parameters: dict[str, object]) -> BrowserProviderResult:
        _reject_unexpected(parameters, frozenset({"targetUrl", "targetId"}))
        raw_url = _required_str(parameters, "targetUrl")
        requested_target_id = _optional_str(parameters, "targetId")
        validated_url = await self._validate_url(raw_url)
        resolved_target_id, tab = await self._require_bound_tab(requested_target_id, action="navigate")

        async def do_navigate() -> tuple[str, str]:
            title, url = await navigate_tab(tab, validated_url, timeout_ms=DEFAULT_TIMEOUT_MS)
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
        _reject_unexpected(parameters, _SNAPSHOT_ALLOWED_PARAMS)
        requested_target_id = _optional_str(parameters, "targetId")
        selector = _optional_str(parameters, "selector")
        depth = _optional_positive_int(parameters, "depth")
        max_chars = _optional_nonnegative_int(parameters, "maxChars")
        limit = _optional_positive_int(parameters, "limit")
        snapshot_format = _optional_str(parameters, "snapshotFormat")
        interactive = _optional_bool(parameters, "interactive")
        compact = _optional_bool(parameters, "compact")
        snapshot_mode = _optional_str(parameters, "mode")
        refs_mode = _optional_str(parameters, "refs")
        _, tab = await self._require_bound_tab(requested_target_id, action="snapshot")

        effective_max_chars = min(max_chars, MAX_RESULT_CHARS) if max_chars and max_chars > 0 else MAX_RESULT_CHARS
        snapshot_payload = await self._run_dispatched(
            "snapshot",
            capture_snapshot(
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

        result_payload: dict[str, object] = {
            **snapshot_payload,
            **self._base_payload("snapshot", running=True),
        }
        if snapshot_mode is not None:
            result_payload["snapshotMode"] = snapshot_mode
        return BrowserProviderResult(result_payload)

    async def _screenshot_action(self, parameters: dict[str, object]) -> BrowserProviderResult:
        _reject_unexpected(parameters, _SCREENSHOT_ALLOWED_PARAMS)
        requested_target_id = _optional_str(parameters, "targetId")
        full_page = _optional_bool(parameters, "fullPage") or False
        ref = _optional_str(parameters, "ref")
        element = _optional_str(parameters, "element")
        image_type = _optional_str(parameters, "type")
        if image_type is not None and image_type not in {"png", "jpeg"}:
            msg = "Browser parameter type must be 'png' or 'jpeg'."
            raise PlaywrightBrowserError(msg)
        resolved_target_id, tab = await self._require_bound_tab(requested_target_id, action="screenshot")

        image_bytes, resolved_type, selector = await self._run_dispatched(
            "screenshot",
            capture_screenshot(
                tab,
                full_page=full_page,
                ref=ref,
                element=element,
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
        _reject_unexpected(parameters, frozenset({"targetId", "level"}))
        requested_target_id = _optional_str(parameters, "targetId")
        level = _optional_str(parameters, "level")
        if not self.running:
            if requested_target_id is not None:
                msg = f"Desktop browser is not running; cannot read console for tab {requested_target_id!r}."
                raise PlaywrightBrowserError(msg)
            return BrowserProviderResult(
                {
                    **self._base_payload("console", running=False),
                    "entries": [],
                    "level": level,
                    "targetId": None,
                },
            )
        selected_tab: BrowserTabState | None = None
        if requested_target_id is not None:
            _, selected_tab = await self._require_bound_tab(requested_target_id, action="console")
        else:
            await self._sync_contexts()
        entries = collect_console(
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
        _reject_unexpected(parameters, _DIALOG_ALLOWED_PARAMS)
        accept = _optional_bool(parameters, "accept")
        if accept is None:
            accept = False
        prompt_text = _optional_str(parameters, "promptText")
        requested_target_id = _optional_str(parameters, "targetId")
        timeout_ms = _optional_positive_int(parameters, "timeoutMs")
        resolved_target_id, tab = await self._require_bound_tab(requested_target_id, action="dialog")
        arm_dialog(tab, accept=accept, prompt_text=prompt_text)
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
        _reject_unexpected(parameters, frozenset({"targetId"}))
        requested_target_id = _optional_str(parameters, "targetId")
        resolved_target_id, tab = await self._require_bound_tab(requested_target_id, action="pdf")

        pdf_bytes = await self._run_dispatched("pdf", capture_pdf(tab))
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
        _reject_unexpected(parameters, _UPLOAD_ALLOWED_PARAMS)
        raw_paths = parameters.get("paths")
        if (
            not isinstance(raw_paths, list)
            or not raw_paths
            or any(not isinstance(item, str) or not item.strip() for item in raw_paths)
        ):
            msg = "Browser parameter paths must be a non-empty list of file paths."
            raise PlaywrightBrowserError(msg)
        requested_target_id = _optional_str(parameters, "targetId")
        ref = _optional_str(parameters, "ref")
        input_ref = _optional_str(parameters, "inputRef")
        element = _optional_str(parameters, "element")
        timeout_ms = _optional_positive_int(parameters, "timeoutMs")
        if self._filesystem is None:
            msg = "Desktop browser upload requires configured desktop file access (allowed local folders)."
            raise PlaywrightBrowserError(msg)

        resolved_target_id, tab = await self._require_bound_tab(requested_target_id, action="upload")
        selector = resolve_selector(tab, input_ref or ref or element)
        if selector is None:
            msg = "upload requires ref (snapshot ref or CSS selector)."
            raise PlaywrightBrowserError(msg)

        try:
            sources = [self._filesystem.resolve_upload_source(cast("str", path)) for path in raw_paths]
        except DesktopFilesystemError as exc:
            raise PlaywrightBrowserError(str(exc)) from exc

        async with self._upload_lock:
            retained_bytes = sum(open_tab.upload_staged_bytes for open_tab in self._registry.tabs.values())
            staging = TemporaryDirectory(prefix="mindroom-desktop-upload-")
            try:
                staged_paths, staged_bytes = await run_blocking_until_complete(
                    stage_upload_files,
                    sources,
                    Path(staging.name),
                    MAX_STAGED_UPLOAD_BYTES - retained_bytes,
                )
            except BaseException as exc:
                staging.cleanup()
                if isinstance(exc, ValueError):
                    raise PlaywrightBrowserError(str(exc)) from exc
                raise
            await self._run_dispatched(
                "upload",
                attach_staged_upload(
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
        _reject_unexpected(parameters, frozenset({"request", "targetId"}))
        raw_request = parameters.get("request")
        if not isinstance(raw_request, dict):
            msg = "Browser parameter request must be an object."
            raise PlaywrightBrowserError(msg)
        request = cast("dict[str, Any]", raw_request)
        param_target_id = _optional_str(parameters, "targetId")
        request_target_id = clean_str(request.get("targetId"))
        if param_target_id is not None and request_target_id is not None and param_target_id != request_target_id:
            msg = "Conflicting targetId values in act parameters and request."
            raise PlaywrightBrowserError(msg)
        requested_target_id = request_target_id or param_target_id
        resolved_target_id, tab = await self._require_bound_tab(requested_target_id, action="act")
        try:
            validate_act_request(tab, request)
        except ValueError as exc:
            raise PlaywrightBrowserError(str(exc)) from exc

        async def do_act() -> tuple[str, dict[str, Any]]:
            kind, extra = await execute_act(
                tab,
                request,
                on_close=lambda: self._registry.remove(resolved_target_id),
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
) -> BrowserProvider:
    """Build the configured desktop browser provider for extension, profile, or CDP mode."""
    if config.mode == "extension":
        return PlaywrightMCPBrowserProvider(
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


def _reject_unexpected(parameters: Mapping[str, object], allowed: frozenset[str]) -> None:
    unexpected = sorted(set(parameters) - allowed)
    if unexpected:
        msg = f"Unexpected browser parameters: {', '.join(unexpected)}."
        raise PlaywrightBrowserError(msg)


def _required_str(parameters: Mapping[str, object], key: str) -> str:
    value = _optional_str(parameters, key)
    if value is None:
        msg = f"Browser parameter {key} must be a non-empty string."
        raise PlaywrightBrowserError(msg)
    return value


def _optional_str(parameters: Mapping[str, object], key: str) -> str | None:
    value = parameters.get(key)
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip() or len(value) > 8_000:
        msg = f"Browser parameter {key} must be a non-empty string of at most 8000 characters."
        raise PlaywrightBrowserError(msg)
    return value.strip()


def _optional_positive_int(parameters: Mapping[str, object], key: str) -> int | None:
    value = parameters.get(key)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        msg = f"Browser parameter {key} must be a positive integer."
        raise PlaywrightBrowserError(msg)
    return value


def _optional_nonnegative_int(parameters: Mapping[str, object], key: str) -> int | None:
    value = parameters.get(key)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        msg = f"Browser parameter {key} must be a non-negative integer."
        raise PlaywrightBrowserError(msg)
    return value


def _optional_bool(parameters: Mapping[str, object], key: str) -> bool | None:
    value = parameters.get(key)
    if value is None:
        return None
    if not isinstance(value, bool):
        msg = f"Browser parameter {key} must be a boolean."
        raise PlaywrightBrowserError(msg)
    return value


__all__ = [
    "LocalBrowserMode",
    "LocalPlaywrightDesktopBrowser",
    "build_desktop_browser_provider",
]
