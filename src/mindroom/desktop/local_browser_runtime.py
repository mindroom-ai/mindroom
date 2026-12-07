"""Runtime discovery, lazy Playwright loading, CDP endpoint resolution, and payload bounding."""

from __future__ import annotations

import asyncio
import importlib.util
import json
import os
import re
import shutil
import sys
from contextlib import suppress
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal
from urllib.parse import urlsplit, urlunsplit
from uuid import uuid4
from weakref import WeakKeyDictionary

import httpx

from mindroom.atomic_file import atomic_write_bytes_at
from mindroom.browser.cdp_session import detach_cdp_session
from mindroom.browser.fetch_guard import (
    BROWSER_WORKER_BLOCK_SCRIPT,
    browser_paused_request_blocked,
    continue_or_abort_browser_fetch,
    continue_or_abort_browser_websocket,
    run_browser_tool_url_check,
)
from mindroom.desktop.browser_contract import (
    MAX_RESULT_CHARS,
    MAX_RESULT_JSON_BYTES,
    PlaywrightBrowserError,
    truncate_result_text,
)
from mindroom.desktop.native_config import NativeBrowserConfig, NativeConfigError, validate_local_cdp_url
from mindroom.path_confinement import open_directory_within_root
from mindroom.server_fetch_url import ServerFetchUrlError, is_loopback_url_target, validate_server_fetch_url

if TYPE_CHECKING:
    from collections.abc import Callable

    from playwright.async_api import Browser, CDPSession, Page, Playwright

type LocalBrowserMode = Literal["extension", "profile", "cdp"]

_ALL_WEBSOCKETS_PATTERN = re.compile(r".*")
_PAUSED_REQUEST_TASKS: set[asyncio.Task[None]] = set()
_WORKER_BLOCK_TIMEOUT_SECONDS = 1.0
_LOOPBACK_BLOCKED_GUIDANCE = (
    "Localhost/loopback URLs are blocked by the desktop browser policy. "
    "Enable `Allow localhost & loopback` in Settings -> This Mac -> Browser Control, "
    "or set `browser.allow_loopback: true` in native config and restart the desktop bridge."
)
_CDP_DISCOVERY_MAX_BYTES = 64 * 1024
_CDP_DISCOVERY_TIMEOUT_SECONDS = 10.0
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


def _resolve_local_chromium_executable(executable_path: Path | None = None) -> Path | None:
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


def resolve_profile_chromium_executable(
    playwright: Playwright,
    configured_executable_path: Path | None = None,
) -> Path | None:
    """Return an explicit Chromium executable for profile mode, or None to use Playwright's pinned binary."""
    if configured_executable_path is not None:
        return configured_executable_path
    chromium = getattr(playwright, "chromium", None)
    pinned_executable = getattr(chromium, "executable_path", None)
    if isinstance(pinned_executable, str | Path) and str(pinned_executable) and Path(pinned_executable).is_file():
        return None
    return _resolve_local_chromium_executable(None)


def local_browser_runtime_available(browser_config: NativeBrowserConfig) -> bool:
    """Check whether the runtime required by ``browser_config.mode`` is actually available."""
    if not is_playwright_installed():
        return False
    if browser_config.mode in {"extension", "cdp"}:
        return True
    return _resolve_local_chromium_executable(browser_config.executable_path) is not None


def load_async_playwright(*, override: Callable[[], Any] | None = None) -> Callable[[], Any]:
    """Return the Playwright async entrypoint lazily so non-local modes never require Playwright."""
    if override is not None:
        return override
    if "playwright" in sys.modules and sys.modules["playwright"] is None:
        msg = (
            "Playwright is not installed on this computer. "
            "Install it (`uv pip install playwright && uv run playwright install chromium`)."
        )
        raise PlaywrightBrowserError(msg)
    try:
        from playwright.async_api import async_playwright as pw_async_playwright  # noqa: PLC0415
    except ImportError as exc:
        msg = (
            "Playwright is not installed on this computer. "
            "Install it (`uv pip install playwright && uv run playwright install chromium`)."
        )
        raise PlaywrightBrowserError(msg) from exc
    return pw_async_playwright


async def start_local_playwright(manager: Any) -> Playwright:  # noqa: ANN401 - lazy entrypoint and test managers
    """Take ownership of the driver before awaiting Playwright's initialization handshake."""
    if not hasattr(manager, "_client"):
        # Older Playwright releases install the connection before waiting for initialization.
        try:
            return await manager.start()
        except BaseException:
            if getattr(manager, "_connection", None) is not None:
                with suppress(Exception):
                    await manager.__aexit__()
            raise

    from playwright._impl.out_of_process import PlaywrightClient  # noqa: PLC0415
    from playwright.async_api import Playwright  # noqa: PLC0415

    # In 1.65.3 the stock manager doesn't save its client until initialization succeeds.
    client = manager._client = PlaywrightClient()
    try:
        playwright = Playwright(await asyncio.shield(client._playwright))
    except BaseException:
        transport = client._transport
        transport.on_error_future.cancel()  # Wake a stalled initialization even if no reply comes back.
        if (process := getattr(transport, "_proc", None)) is None:
            client._playwright.cancel()  # asyncio tears down an in-progress subprocess spawn.
        else:
            # This unused driver has no browser session. Don't rely on it processing a graceful stop.
            with suppress(ProcessLookupError):
                process.kill()
            await manager.__aexit__()  # Close stdin and join the reader/driver.
        await asyncio.gather(client._playwright, transport.on_error_future, return_exceptions=True)
        raise
    playwright.stop = manager.__aexit__
    return playwright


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


def browser_is_connected(browser: Browser) -> bool:
    """Return whether a Playwright browser instance is still connected."""
    checker = getattr(browser, "is_connected", None)
    return bool(checker()) if callable(checker) else True


class CDPTabProvenance:
    """Track Chromium target identities, which outlive Playwright Pages and opener handles."""

    def __init__(self) -> None:
        self._session: CDPSession | None = None
        self._pages: WeakKeyDictionary[Page, str] = WeakKeyDictionary()
        self.owned: set[str] = set()
        self.popups: set[str] = set()
        self.redirects: set[str] = set()

    async def watch(self, browser: Browser) -> None:
        """Subscribe before creating any owned tabs, even if Playwright hasn't published a Page yet."""
        session = self._session = await browser.new_browser_cdp_session()

        def observe(event: dict[str, Any]) -> None:
            if self._session is session:
                self._observe(event["targetInfo"])

        def destroyed(event: dict[str, Any]) -> None:
            if self._session is session:
                target_id = event["targetId"]
                self.owned.discard(target_id)
                self.popups.discard(target_id)
                self.redirects.discard(target_id)

        session.on("Target.targetCreated", observe)
        session.on("Target.targetInfoChanged", observe)
        session.on("Target.targetDestroyed", destroyed)
        await session.send("Target.setDiscoverTargets", {"discover": True, "filter": [{"type": "page"}]})

    def disconnect(self) -> None:
        """Drop the connection, not classifications of targets which may still be alive."""
        self._session = None  # The Playwright connection owns and releases the session.

    def _observe(self, info: dict[str, Any]) -> None:
        opener = info.get("openerId")
        if opener in self.owned or opener in self.popups:
            self.popups.add(info["targetId"])

    async def identify(self, page: Page) -> str:
        """Prove the target for this exact Page, never by URL or position in the tab strip."""
        session = await page.context.new_cdp_session(page)
        try:
            info = (await session.send("Target.getTargetInfo"))["targetInfo"]
            target_id = info["targetId"]
            if not isinstance(target_id, str) or not target_id:
                msg = "Could not verify the Chromium target identity."
                raise RuntimeError(msg)
        finally:
            await detach_cdp_session(session, fast=True)
        self._observe(info)
        self._pages[page] = target_id
        return target_id

    def target_for(self, page: Page) -> str | None:
        """Return the cached, page-scoped proof if available."""
        return self._pages.get(page)


def _json_byte_len(value: object) -> int:
    return len(json.dumps(value, allow_nan=False, separators=(",", ":")).encode())


def bound_json_value(value: object, *, max_bytes: int = MAX_RESULT_JSON_BYTES) -> tuple[object, bool]:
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


def bound_list_entries(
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


def write_pdf_artifact(output_dir: Path, pdf_bytes: bytes) -> Path:
    """Atomically write one 0o600 PDF artifact beneath ``output_dir / 'pdfs'``."""
    output_dir.mkdir(parents=True, exist_ok=True)
    output_dir.chmod(0o700)
    filename = f"mindroom-{uuid4().hex}.pdf"
    with open_directory_within_root(output_dir, Path("pdfs"), create=True) as directory:
        atomic_write_bytes_at(directory, filename, pdf_bytes, file_mode=0o600)
    return output_dir / "pdfs" / filename


async def install_browser_page_guards(
    page: Page,
    *,
    allow_private_networks: bool = False,
    allow_loopback: bool = False,
    resolve_hostnames: bool = True,
    intercept_redirects: bool = False,
    recover_url: str | None = None,
) -> None:
    """Install HTTP fetch, redirect, worker, and WebSocket destination guards on one bridge-owned CDP page.

    ``intercept_redirects`` adds a page CDP session that checks every paused request, including the redirect
    hops Playwright routes never see. Extension mode leaves it off because its relay checks those requests on
    the tab's single debugger session.

    A reattached owned tab may already have run scripts. Recover it into a new document rather
    than asking its main world to verify itself. ``recover_url`` must already be validated.
    """
    await page.route(
        "**/*",
        lambda route: continue_or_abort_browser_fetch(
            route,
            allow_private_networks=allow_private_networks,
            allow_loopback=allow_loopback,
            resolve_hostnames=resolve_hostnames,
        ),
    )
    await page.route_web_socket(
        _ALL_WEBSOCKETS_PATTERN,
        lambda ws_route: continue_or_abort_browser_websocket(
            ws_route,
            allow_private_networks=allow_private_networks,
            allow_loopback=allow_loopback,
            resolve_hostnames=resolve_hostnames,
        ),
    )
    await page.add_init_script(BROWSER_WORKER_BLOCK_SCRIPT)
    session = await page.context.new_cdp_session(page)
    keep_session = False
    try:
        if intercept_redirects:
            session.on(
                "Fetch.requestPaused",
                lambda paused: _spawn_paused_request_check(
                    session,
                    paused,
                    allow_private_networks=allow_private_networks,
                    allow_loopback=allow_loopback,
                    resolve_hostnames=resolve_hostnames,
                ),
            )
            # Service worker bypass only applies to sessions with Network enabled. Extension tabs share
            # Playwright's debugger session, which already enabled it. This session never reads bodies.
            await session.send("Network.enable", {"maxTotalBufferSize": 0, "maxResourceBufferSize": 0})
            await session.send(
                "Fetch.enable",
                {"patterns": [{"urlPattern": "*", "requestStage": "Request"}], "handleAuthRequests": False},
            )
        await session.send("Network.setBypassServiceWorker", {"bypass": True})
        # Arm request checks first so a slow frame cannot delay them.
        if recover_url is not None:
            await page.goto("about:blank", wait_until="commit")
            # A back/forward-cache restore could otherwise revive an unguarded document without running init scripts.
            await session.send("Page.resetNavigationHistory")
        if page.url != "about:blank":
            msg = "Could not verify the desktop browser worker guard in a fresh document."
            raise RuntimeError(msg)
        await _block_workers_in_current_documents(page, session)
        if recover_url is not None and recover_url != "about:blank":
            # Use a new GET, not reload (which could replay a form submission).
            await page.goto(recover_url, wait_until="commit")
        keep_session = intercept_redirects
    finally:
        if not keep_session:
            # Only a successful Fetch guard needs to retain its CDP session.
            await detach_cdp_session(session, fast=True)


async def _block_workers_in_current_documents(page: Page, session: CDPSession) -> None:
    """Verify worker locks in the fresh document before navigating to any site."""
    msg = "Could not verify the desktop browser worker guard."
    async with asyncio.timeout(_WORKER_BLOCK_TIMEOUT_SECONDS):
        response = await session.send(
            "Runtime.evaluate",
            {"expression": BROWSER_WORKER_BLOCK_SCRIPT, "returnByValue": True},
        )
        if (
            not isinstance(response, dict)
            or "exceptionDetails" in response
            or not isinstance(result := response.get("result"), dict)
            or result.get("value") is not True
        ):
            raise RuntimeError(msg)
        for frame in page.frames:
            if frame is not page.main_frame and await frame.evaluate(BROWSER_WORKER_BLOCK_SCRIPT) is not True:
                raise RuntimeError(msg)


def _spawn_paused_request_check(
    session: CDPSession,
    paused: dict[str, Any],
    *,
    allow_private_networks: bool,
    allow_loopback: bool,
    resolve_hostnames: bool,
) -> None:
    async def settle() -> None:
        blocked = await browser_paused_request_blocked(
            paused,
            allow_private_networks=allow_private_networks,
            allow_loopback=allow_loopback,
            resolve_hostnames=resolve_hostnames,
        )
        # The page may close while a lookup runs; Chromium then drops the paused request itself.
        with suppress(Exception):
            if blocked:
                await session.send(
                    "Fetch.failRequest",
                    {"requestId": paused["requestId"], "errorReason": "BlockedByClient"},
                )
            else:
                await session.send("Fetch.continueRequest", {"requestId": paused["requestId"]})

    task = asyncio.create_task(settle(), name="browser_paused_request_check")
    _PAUSED_REQUEST_TASKS.add(task)
    task.add_done_callback(_PAUSED_REQUEST_TASKS.discard)


async def validate_local_browser_url(
    raw_url: str,
    *,
    allow_private_networks: bool,
    allow_loopback: bool = False,
) -> str:
    """Validate one target URL against the desktop browser's private-network, loopback, and scheme policy."""
    try:
        return await run_browser_tool_url_check(
            validate_server_fetch_url,
            raw_url,
            allow_private_networks=allow_private_networks,
            allow_loopback=allow_loopback,
        )
    except ServerFetchUrlError as exc:
        if (
            not allow_loopback
            and exc.reason in {"private_hostname", "private_address", "blocked_address"}
            and is_loopback_url_target(raw_url)
        ):
            raise PlaywrightBrowserError(_LOOPBACK_BLOCKED_GUIDANCE) from exc
        raise PlaywrightBrowserError(str(exc)) from exc
    except ValueError as exc:
        raise PlaywrightBrowserError(str(exc)) from exc


__all__ = [
    "CDPTabProvenance",
    "LocalBrowserMode",
    "bound_json_value",
    "bound_list_entries",
    "browser_is_connected",
    "install_browser_page_guards",
    "is_playwright_installed",
    "load_async_playwright",
    "local_browser_runtime_available",
    "resolve_local_cdp_ws_url",
    "resolve_profile_chromium_executable",
    "start_local_playwright",
    "validate_local_browser_url",
    "write_pdf_artifact",
]
