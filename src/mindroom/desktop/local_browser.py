"""Stable-identity local Playwright browser backend for the Matrix desktop bridge."""

from __future__ import annotations

import asyncio
import inspect
from contextlib import suppress
from typing import TYPE_CHECKING, Any, cast
from weakref import WeakSet

from mindroom.browser import page_controller as pc
from mindroom.browser.destination_proxy import (
    PROXIED_WEBRTC_ONLY_ARG,
    RELAY_ONLY_PROXY_BYPASS,
    BrowserDestinationProxy,
)
from mindroom.browser.fetch_guard import continue_or_abort_browser_fetch
from mindroom.browser.profile_locks import clear_stale_singleton_locks
from mindroom.desktop.local_browser_actions import ACTION_HANDLERS, run_tab_state
from mindroom.desktop.local_browser_runtime import (
    LocalBrowserMode,
    browser_is_connected,
    install_browser_page_guards,
    load_async_playwright,
    resolve_local_cdp_ws_url,
    resolve_profile_chromium_executable,
    validate_local_browser_url,
)
from mindroom.desktop.native_config import NativeBrowserConfig, NativeConfigError, validate_local_cdp_url
from mindroom.desktop.playwright_mcp import (
    ALL_BROWSER_ACTIONS,
    MAX_RESULT_CHARS,
    STABLE_BROWSER_CONTROL_ACTIONS,
    BrowserProvider,
    BrowserProviderResult,
    PlaywrightActionOutcomeUnknownError,
    PlaywrightBrowserError,
    PlaywrightMCPBrowserProvider,
    browser_action_requires_control,
    reject_unexpected_browser_params,
    truncate_result_text,
)

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Coroutine
    from pathlib import Path

    from playwright.async_api import Browser, BrowserContext, Dialog, Page, Playwright

    from mindroom.desktop.filesystem import DesktopFilesystem

# Test seam: tests may monkeypatch this directly; normal runtime loads playwright lazily.
_async_playwright: Callable[[], Any] | None = None

_LOCAL_BROWSER_MODES = frozenset({"profile", "cdp"})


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
        if mode == "cdp" and cdp_url is None:
            msg = "Local desktop browser mode 'cdp' requires cdp_url."
            raise ValueError(msg)
        if cdp_url is not None:
            try:
                validated_cdp_url = validate_local_cdp_url(cdp_url)
            except NativeConfigError as exc:
                raise ValueError(str(exc)) from exc

        self._mode: LocalBrowserMode = mode
        self.output_dir = output_dir.expanduser().resolve()
        self._profile_dir = profile_dir.expanduser().resolve() if profile_dir is not None else None
        self._executable_path = executable_path.expanduser().resolve() if executable_path is not None else None
        self._cdp_url = validated_cdp_url
        self._call_timeout_seconds = float(call_timeout_seconds)
        self._allow_private_networks = allow_private_networks
        self._headless = headless
        self.filesystem = filesystem

        self._playwright: Playwright | None = None
        self._browser: Browser | None = None
        self._context: BrowserContext | None = None
        self._destination_proxy: BrowserDestinationProxy | None = None
        self._watched_context_ids: set[int] = set()
        self.owned_pages: WeakSet[Page] = WeakSet()
        self._background_tasks: set[asyncio.Task[None]] = set()
        self.registry = pc.BrowserTabRegistry(fallback_active_on_close=False, fallback_to_any_tab=False)
        self._lifecycle_lock = asyncio.Lock()
        self.upload_lock = asyncio.Lock()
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

    def is_closing(self) -> bool:
        """Return whether the provider is stopping or permanently closed."""
        return self._closed or self._stopping

    @property
    def running(self) -> bool:
        """Return whether the local browser session is currently live."""
        if self._closed or self._stopping:
            return False
        if self._mode == "cdp":
            return self._browser is not None and browser_is_connected(self._browser)
        if self._context is None:
            return False
        browser = getattr(self._context, "browser", None)
        return not (browser is not None and not browser_is_connected(browser))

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

    def base_payload(self, action: str, *, running: bool | None = None) -> dict[str, object]:
        """Build the standard envelope fields returned by every browser action."""
        return {
            **self._capability_fields(),
            "action": action,
            "provider": self.provider_name,
            "running": self.running if running is None else running,
            "status": "ok",
        }

    async def execute(self, action: str, parameters: dict[str, object]) -> BrowserProviderResult:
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
                {**self.base_payload(action), "profiles": [self._mode], "selected_profile": self._mode},
            )
        if action == "status":
            reject_unexpected_browser_params(parameters, frozenset())
            return await run_tab_state(self, "status", include_tab_count=True)
        if action == "tabs":
            reject_unexpected_browser_params(parameters, frozenset())
            return await run_tab_state(self, "tabs", include_tab_count=False)
        if action == "start":
            reject_unexpected_browser_params(parameters, frozenset())
            await self.ensure_started()
            return await run_tab_state(self, "start", include_tab_count=True)
        if action == "stop":
            reject_unexpected_browser_params(parameters, frozenset())
            await self._stop_session(permanent=False)
            return BrowserProviderResult(self.base_payload("stop", running=False))
        return await ACTION_HANDLERS[action](self, parameters)

    async def close(self) -> None:
        """Permanently close the provider and release all owned resources."""
        await self._stop_session(permanent=True)
        if self._background_tasks:
            await asyncio.gather(*tuple(self._background_tasks), return_exceptions=True)

    def _spawn_background_task(self, coro: Coroutine[Any, Any, None]) -> None:
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        task = loop.create_task(coro)
        self._background_tasks.add(task)
        task.add_done_callback(self._background_tasks.discard)

    async def run_dispatched[T](self, action: str, call: Awaitable[T]) -> T:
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

    async def ensure_started(self) -> None:
        """Ensure the local browser profile or CDP connection is live."""
        async with self._lifecycle_lock:
            if self._closed:
                msg = "Playwright browser provider is closed."
                raise PlaywrightBrowserError(msg)
            if self.running:
                await self.sync_contexts()
                return
            await self._teardown_handles()
            await self._launch_or_connect_locked()

    async def _launch_or_connect_locked(self) -> None:
        pw_factory = load_async_playwright(override=_async_playwright)
        resolved_cdp_ws: str | None = None
        if self._mode == "cdp":
            assert self._cdp_url is not None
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
                friendly = pc.friendly_playwright_browser_error_message(
                    cast("Exception", exc),
                    include_desktop_sandbox_hint=True,
                )
                if friendly is not None:
                    raise PlaywrightActionOutcomeUnknownError(friendly) from exc
            detail = truncate_result_text(
                f"Failed to start local desktop browser ({self._mode}): {exc}",
                max_chars=MAX_RESULT_CHARS,
            )
            raise PlaywrightActionOutcomeUnknownError(detail) from exc

    async def _launch_profile_locked(self, playwright: Playwright) -> None:
        profile_dir = self._profile_dir or (self.output_dir / "profile")
        profile_dir.mkdir(parents=True, exist_ok=True)
        profile_dir.chmod(0o700)
        clear_stale_singleton_locks(profile_dir)

        destination_proxy = BrowserDestinationProxy(allow_private_networks=self._allow_private_networks)
        await destination_proxy.start()
        self._destination_proxy = destination_proxy

        launch_kwargs: dict[str, Any] = {
            "args": [PROXIED_WEBRTC_ONLY_ARG],
            "chromium_sandbox": True,
            "headless": self._headless,
            "proxy": {"server": destination_proxy.endpoint, "bypass": RELAY_ONLY_PROXY_BYPASS},
            "service_workers": "block",
            "user_data_dir": str(profile_dir),
            "viewport": {"height": pc.VIEWPORT_HEIGHT, "width": pc.VIEWPORT_WIDTH},
        }
        if (executable := resolve_profile_chromium_executable(playwright, self._executable_path)) is not None:
            launch_kwargs["executable_path"] = str(executable)
        pc.give_chromium_a_short_tmpdir(launch_kwargs)
        context = await pc.within_seconds(
            self._call_timeout_seconds,
            playwright.chromium.launch_persistent_context(**launch_kwargs),
        )
        self._context = context
        context.on("close", lambda _ctx=None: self._on_context_closed(context))
        await self._attach_profile_context(context)
        if not self.registry.tabs:
            page = await context.new_page()
            self.registry.active_target_id = self.registry.register(page, attach_dialog_handler=True)
        elif self.registry.active_target_id is None:
            self.registry.active_target_id = next(iter(self.registry.tabs))

    async def _connect_cdp_locked(self, playwright: Playwright, ws_url: str) -> None:
        browser = await pc.within_seconds(
            self._call_timeout_seconds,
            playwright.chromium.connect_over_cdp(
                ws_url,
                timeout=int(self._call_timeout_seconds * 1000),
                no_defaults=True,
            ),
        )
        self._browser = browser
        on_disconnect = getattr(browser, "on", None)
        if callable(on_disconnect):
            on_disconnect("disconnected", lambda _b=None: self._on_cdp_disconnected(browser))
        self._context = browser.contexts[0] if browser.contexts else await browser.new_context()
        await self.sync_contexts()

    def _reset_after_external_exit(self) -> None:
        self._context = None
        self._browser = None
        self._watched_context_ids.clear()
        self.owned_pages.clear()
        self.registry.clear()
        dead_playwright, self._playwright = self._playwright, None
        dead_proxy, self._destination_proxy = self._destination_proxy, None
        self._schedule_dead_resource_cleanup(dead_playwright, dead_proxy)

    def _on_context_closed(self, closed_context: BrowserContext) -> None:
        if self._context is closed_context and not self._stopping:
            self._reset_after_external_exit()

    def _on_cdp_disconnected(self, disconnected_browser: Browser) -> None:
        if self._browser is disconnected_browser and not self._stopping:
            self._reset_after_external_exit()

    def _schedule_dead_resource_cleanup(
        self,
        dead_playwright: Playwright | None,
        dead_proxy: BrowserDestinationProxy | None,
    ) -> None:
        if dead_playwright is None and dead_proxy is None:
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

        self._spawn_background_task(_cleanup())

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
        self.owned_pages.clear()
        self.registry.clear()
        try:
            if self._mode == "profile" and context is not None:
                with suppress(Exception):
                    await context.close()
            elif self._mode == "cdp" and browser is not None:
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

    async def install_page_route(self, page: Page) -> None:
        """Install the private-network fetch and WebSocket guards on one bridge-owned page."""
        await install_browser_page_guards(
            page,
            allow_private_networks=self._allow_private_networks,
            resolve_hostnames=True,
        )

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

            def _on_profile_page(page: Page) -> None:
                self.registry.register(page, attach_dialog_handler=True)

            context.on("page", _on_profile_page)
        for page in context.pages:
            if not page.is_closed():
                self.registry.register(page, attach_dialog_handler=True)

    def _handle_cdp_new_page(self, page: Page) -> None:
        owned = page in self.owned_pages
        self.registry.register(page, attach_dialog_handler=owned)
        if not owned and self.owned_pages and callable(getattr(page, "opener", None)):
            self._spawn_background_task(self._inherit_owned_popup(page))

    async def _inherit_owned_popup(self, page: Page) -> None:
        opener_fn = getattr(page, "opener", None)
        if not callable(opener_fn):
            return
        with suppress(Exception):
            result = opener_fn()
            opener = await result if inspect.isawaitable(result) else result
            if opener is not None and opener in self.owned_pages:
                self.owned_pages.add(page)
                self.registry.register(page, attach_dialog_handler=True)
                await self.install_page_route(page)

    def _on_cdp_context_dialog(self, dialog: Dialog) -> None:
        """Preserve unarmed user dialogs while recording open dialog metadata for snapshot virtualization."""
        dialog_page = getattr(dialog, "page", None)
        if dialog_page is None:
            return
        for tab in self.registry.tabs.values():
            if tab.page is dialog_page and not tab.dialog_listener_attached and tab._armed_dialog_handler is None:
                pc.record_active_dialog(tab, dialog)
                return

    async def _attach_cdp_context(self, context: BrowserContext) -> None:
        context_id = id(context)
        if context_id not in self._watched_context_ids:
            self._watched_context_ids.add(context_id)
            context.on("dialog", self._on_cdp_context_dialog)

            def _on_cdp_page(page: Page) -> None:
                self._handle_cdp_new_page(page)

            context.on("page", _on_cdp_page)
        for page in context.pages:
            if not page.is_closed():
                self._handle_cdp_new_page(page)

    async def sync_contexts(self) -> None:
        """Attach listeners and register any newly opened pages across live contexts."""
        for context in self._contexts():
            if self._mode == "profile":
                await self._attach_profile_context(context)
            else:
                await self._attach_cdp_context(context)

    async def primary_context(self) -> BrowserContext:
        """Return the primary context for opening a new bridge-owned tab."""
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

    async def require_bound_tab(
        self,
        target_id: str | None,
        *,
        action: str,
        require_explicit: bool = False,
    ) -> tuple[str, pc.BrowserTabState]:
        """Resolve and verify a live Page handle immediately before dispatch; fail closed on missing/closed tabs."""
        if not self.running:
            msg = (
                f"Local desktop browser is not running for action={action}. "
                "Run browser_control(action='start', target='desktop') or open a tab first."
            )
            raise PlaywrightBrowserError(msg)
        if require_explicit and target_id is None:
            msg = f"targetId is required for action={action}."
            raise PlaywrightBrowserError(msg)
        await self.sync_contexts()
        try:
            tab = self.registry.find(target_id, live_pages=self._live_pages())
        except ValueError:
            if target_id is not None and target_id in self.registry.tabs:
                self.registry.remove(target_id)
            msg = (
                f"Desktop browser tab {target_id!r} was not found or is already closed. "
                "Run browser_read(action='tabs', target='desktop') to inspect open tabs."
            )
            raise PlaywrightBrowserError(msg) from None
        if tab is None:
            active_id = self.registry.active_target_id
            if active_id is not None and active_id in self.registry.tabs:
                self.registry.remove(active_id)
            msg = (
                "No live desktop browser tab is currently active. "
                "Pass an explicit targetId from browser_read(action='tabs', target='desktop'), "
                "focus a tab, or open a new tab first."
            )
            raise PlaywrightBrowserError(msg)
        if tab.page.is_closed():
            self.registry.remove(tab.target_id)
            msg = f"Desktop browser tab {tab.target_id!r} closed before dispatch."
            raise PlaywrightBrowserError(msg)
        return tab.target_id, tab

    async def validate_url(self, raw_url: str) -> str:
        """Validate one target URL against the desktop browser's private-network and scheme policy."""
        return await validate_local_browser_url(raw_url, allow_private_networks=self._allow_private_networks)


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


__all__ = [
    "LocalBrowserMode",
    "LocalPlaywrightDesktopBrowser",
    "build_desktop_browser_provider",
]
