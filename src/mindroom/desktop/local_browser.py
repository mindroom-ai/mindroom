"""Stable-identity local Playwright browser backend for extension, profile, and CDP modes."""

from __future__ import annotations

import asyncio
from contextlib import nullcontext, suppress
from functools import partial
from typing import TYPE_CHECKING, Any, Literal, cast
from urllib.parse import urlsplit
from weakref import WeakKeyDictionary

from mindroom.browser import page_controller as pc
from mindroom.browser import page_snapshot
from mindroom.browser.cdp_session import detach_cdp_session
from mindroom.browser.destination_proxy import (
    PROXIED_WEBRTC_ONLY_ARG,
    RELAY_ONLY_PROXY_BYPASS,
    BrowserDestinationProxy,
)
from mindroom.browser.fetch_guard import continue_or_abort_browser_fetch
from mindroom.browser.input_authority import (
    BROWSER_INPUT_GUARD,
    BrowserInputDeniedError,
    check_browser_input,
    dispatch_browser_input,
    mark_browser_dispatch,
)
from mindroom.browser.profile_locks import clear_stale_singleton_locks
from mindroom.desktop.browser_contract import (
    ALL_BROWSER_ACTIONS,
    MAX_RESULT_CHARS,
    PARALLEL_EXPLICIT_TARGETS,
    STABLE_BROWSER_CONTROL_ACTIONS,
    BrowserProviderResult,
    NativeBrowserProvider,
    PlaywrightActionOutcomeUnknownError,
    PlaywrightBrowserError,
    browser_action_requires_control,
    reject_unexpected_browser_params,
    truncate_result_text,
)
from mindroom.desktop.local_browser_actions import ACTION_HANDLERS, run_tab_state
from mindroom.desktop.local_browser_extension import ExtensionBrowserController
from mindroom.desktop.local_browser_runtime import (
    CDPTabProvenance,
    CDPTargetClassifications,
    LocalBrowserMode,
    browser_is_connected,
    install_browser_page_guards,
    is_playwright_timeout,
    load_async_playwright,
    resolve_local_cdp_ws_url,
    resolve_profile_chromium_executable,
    start_local_playwright,
    validate_local_browser_url,
)
from mindroom.desktop.native_config import NativeBrowserConfig, NativeConfigError, validate_local_cdp_url
from mindroom.logging_config import get_logger

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Coroutine
    from pathlib import Path

    from playwright.async_api import Browser, BrowserContext, Dialog, Page, Playwright

    from mindroom.desktop.browser_extension_hub import BrowserExtensionHub
    from mindroom.desktop.extension_cdp_relay import ExtensionCDPRelay
    from mindroom.desktop.filesystem import DesktopFilesystem

# Test seam: tests may monkeypatch this directly; normal runtime loads playwright lazily.
_async_playwright: Callable[[], Any] | None = None

_PAGE_ADMISSION_TIMEOUT_SECONDS = 5.0
_LOCAL_BROWSER_MODES = frozenset({"extension", "profile", "cdp"})
type _Admission = Literal["user", "fresh-guarded", "rebound-guarded"] | None
logger = get_logger(__name__)


def _preserve_unarmed_dialog(_dialog: Dialog) -> None:
    """Keep Playwright from auto-dismissing JS dialogs or auto-accepting beforeunload on pre-existing user tabs."""


class _LocalPlaywrightDesktopBrowser:
    """Stable-identity desktop browser provider backed by MindRoom's MV3 extension, profile, or CDP.

    Every page-bound operation resolves a bridge-owned immutable ``target_id -> Page`` handle
    and verifies liveness immediately before dispatch. Closed or unknown targets always fail
    closed without falling back to neighbor tabs.
    """

    guarded_dispatch = True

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
        allow_loopback: bool = False,
        headless: bool = False,
        filesystem: DesktopFilesystem | None = None,
        extension_hub: BrowserExtensionHub | None = None,
        scoped_extension_cleanup: bool = False,
        cdp_instances: dict[str, CDPTargetClassifications] | None = None,
    ) -> None:
        if mode not in _LOCAL_BROWSER_MODES:
            msg = "Local desktop browser mode must be 'extension', 'profile', or 'cdp'."
            raise ValueError(msg)
        if isinstance(call_timeout_seconds, bool) or not 1 <= call_timeout_seconds <= 120:
            msg = "Local desktop browser timeout must be between 1 and 120 seconds."
            raise ValueError(msg)
        if mode == "cdp" and cdp_url is None:
            msg = "Local desktop browser mode 'cdp' requires cdp_url."
            raise ValueError(msg)
        try:
            validated_cdp_url = validate_local_cdp_url(cdp_url) if cdp_url is not None else None
        except NativeConfigError as exc:
            raise ValueError(str(exc)) from exc

        self._mode: LocalBrowserMode = mode
        self.output_dir = output_dir.expanduser().resolve()
        self._profile_dir = profile_dir.expanduser().resolve() if profile_dir is not None else None
        self._executable_path = executable_path.expanduser().resolve() if executable_path is not None else None
        self._cdp_url = validated_cdp_url
        self._call_timeout_seconds = float(call_timeout_seconds)
        self._allow_private_networks = allow_private_networks
        self._allow_loopback = allow_loopback
        self._headless = headless
        self.filesystem = filesystem

        self._playwright: Playwright | None = None
        self._browser: Browser | None = None
        self._context: BrowserContext | None = None
        self._destination_proxy: BrowserDestinationProxy | None = None
        self._watched_context_ids: set[int] = set()
        self._admissions: WeakKeyDictionary[Page, asyncio.Task[_Admission]] = WeakKeyDictionary()
        self._cdp_targets = CDPTabProvenance(cdp_instances, clear_console=self._clear_cdp_console)
        self._explicit_load_urls: WeakKeyDictionary[Page, str] = WeakKeyDictionary()
        self._cdp_reconnect: Literal["initial", "enabled", "disconnected"] = "initial"
        self._background_tasks: set[asyncio.Task[Any]] = set()
        self.registry = pc.BrowserTabRegistry(
            fallback_active_on_close=False,
            fallback_to_any_tab=False,
            retire_on_page_close=mode != "extension",
        )
        self._extension: ExtensionBrowserController | None = None
        if mode == "extension":
            if extension_hub is None:
                msg = "Local desktop browser mode 'extension' requires extension_hub."
                raise ValueError(msg)
            self._extension = ExtensionBrowserController(
                self.registry,
                extension_hub=extension_hub,
                scoped_cleanup=scoped_extension_cleanup,
                call_timeout_seconds=self._call_timeout_seconds,
                is_closing=self.is_closing,
                on_page_bound=self._admission_task,
                is_admitted=self.tab_is_admitted,
                allow_private_networks=allow_private_networks,
                allow_loopback=allow_loopback,
            )
        self._lifecycle_lock = asyncio.Lock()
        self.upload_lock = asyncio.Lock()
        self._closed = False
        self._stopping = False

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
        if self.is_closing() or self._cdp_reconnect == "disconnected":
            return False
        if self._mode == "profile":
            if self._context is None:
                return False
            browser = getattr(self._context, "browser", None)
            return browser is None or browser_is_connected(browser)
        if self._browser is None or not browser_is_connected(self._browser):
            return False
        return self._mode != "extension" or (self._extension is not None and self._extension.is_relay_for_active_peer())

    def capabilities(self) -> dict[str, object]:
        """Report full stable-targeted capabilities for desktop status responses."""
        return {**self._capability_fields(), "allow_loopback": self._allow_loopback, "running": self.running}

    def _capability_fields(self) -> dict[str, object]:
        fields: dict[str, object] = {
            "mode": self._mode,
            "stable_targeting": True,
            PARALLEL_EXPLICIT_TARGETS: True,
            "supported_control_actions": list(STABLE_BROWSER_CONTROL_ACTIONS),
        }
        if self._mode in {"cdp", "extension"}:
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

        if action in {"profiles", "status", "tabs", "start", "stop"}:
            reject_unexpected_browser_params(parameters, frozenset())
            return await self._execute_lifecycle(action)
        if action == "open" and self._extension is not None:
            self._extension.user_disconnected = False
        return await ACTION_HANDLERS[action](self, parameters)

    async def _execute_lifecycle(self, action: str) -> BrowserProviderResult:
        if action == "profiles":
            return BrowserProviderResult(
                {**self.base_payload(action), "profiles": [self._mode], "selected_profile": self._mode},
            )
        if action in {"status", "tabs"}:
            if not self.running and self._should_auto_connect(action):
                try:
                    await self.run_dispatched(action, self._ensure_started())
                except PlaywrightBrowserError:
                    # Unlike status, tabs must not report empty inventory when the connection failed.
                    if action == "tabs":
                        raise
            return await run_tab_state(self, action, include_tab_count=action == "status")
        if action == "stop":
            if self._extension is not None:
                self._extension.user_disconnected = True
            await self._stop_session(permanent=False)
            return BrowserProviderResult(self.base_payload("stop", running=False))
        if self._extension is not None:
            self._extension.user_disconnected = False
        return await self.run_dispatched("start", self._start_browser())

    async def _start_browser(self) -> BrowserProviderResult:
        await self._ensure_started()
        check_browser_input()
        return await run_tab_state(self, "start", include_tab_count=True)

    async def connect_locally(self) -> None:
        """Start the browser, lifting any explicit local CDP disconnect."""
        if self._cdp_reconnect == "disconnected":
            self._cdp_reconnect = "initial"
        await self.execute("start", {})

    async def disconnect_locally(self) -> None:
        """Stop the browser and keep Local CDP disconnected until the user reconnects."""
        if self._mode == "cdp":
            self._cdp_reconnect = "disconnected"
        await self.execute("stop", {})

    async def close(self) -> None:
        """Permanently close the provider and release all owned resources."""
        await self._stop_session(permanent=True)
        if self._background_tasks:
            await asyncio.gather(*tuple(self._background_tasks), return_exceptions=True)

    def _spawn_background_task[T](self, coro: Coroutine[Any, Any, T], *, eager: bool = False) -> asyncio.Task[T]:
        loop = asyncio.get_running_loop()
        task = asyncio.eager_task_factory(loop, coro) if eager else loop.create_task(coro)
        self._background_tasks.add(task)
        task.add_done_callback(self._finish_background_task)
        return task

    def _finish_background_task(self, task: asyncio.Task[Any]) -> None:
        self._background_tasks.discard(task)
        if not task.cancelled() and (error := task.exception()) is not None:
            logger.debug("desktop_browser_background_task_failed", error=str(error))

    async def run_dispatched[T](self, action: str, call: Awaitable[T]) -> T:
        """Bound a provider call and classify failure using the original command's dispatch history."""
        # PDF still needs a control grant, but even a lazy attach cannot make its result ambiguous.
        may_mutate = browser_action_requires_control(action) and action != "pdf"
        try:
            return await page_snapshot.within_seconds(self._call_timeout_seconds, call)
        except PlaywrightActionOutcomeUnknownError as exc:
            if action == "pdf":
                raise PlaywrightBrowserError(str(exc)) from exc
            raise
        except page_snapshot.BrowserDialogOpenError as exc:
            raise PlaywrightBrowserError(str(exc)) from exc
        except (PlaywrightBrowserError, BrowserInputDeniedError):
            raise
        except Exception as exc:
            guard = BROWSER_INPUT_GUARD.get()
            err_cls = (
                PlaywrightActionOutcomeUnknownError
                if may_mutate and (guard is None or guard.dispatches)
                else PlaywrightBrowserError
            )
            detail = (
                f"Local desktop browser action {action} did not finish within {self._call_timeout_seconds:g} seconds."
                if isinstance(exc, TimeoutError)
                else truncate_result_text(
                    f"Local desktop browser action {action} failed: {exc}",
                    max_chars=MAX_RESULT_CHARS,
                )
            )
            raise err_cls(detail) from exc

    async def _ensure_started(self) -> None:
        async with self._lifecycle_lock:
            await self._ensure_started_locked()

    async def _ensure_started_locked(self) -> None:
        if self._closed:
            msg = "Playwright browser provider is closed."
            raise PlaywrightBrowserError(msg)
        self._check_local_cdp_disconnect()
        if self.running:
            await self.sync_contexts()
            return
        if self._mode == "cdp":
            self._cdp_reconnect = "enabled"
        await self._teardown_handles()
        check_browser_input()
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
        elif self._mode == "extension":
            assert self._extension is not None
            resolved_cdp_ws = await self._extension.start_relay(
                on_relay_invalidated=self._on_extension_relay_invalidated,
            )

        manager = pw_factory()
        try:
            playwright = await start_local_playwright(manager)
            self._playwright = playwright
            if self._mode == "profile":
                await self._launch_profile_locked(playwright)
            else:
                assert resolved_cdp_ws is not None
                await self._connect_cdp_locked(playwright, resolved_cdp_ws)
        except BaseException as exc:
            await self._discard_session()
            if isinstance(
                exc,
                asyncio.CancelledError | TimeoutError | PlaywrightBrowserError | BrowserInputDeniedError,
            ):
                raise
            friendly = (
                page_snapshot.friendly_playwright_browser_error_message(
                    cast("Exception", exc),
                    include_desktop_sandbox_hint=True,
                )
                if page_snapshot.is_playwright_error(exc)
                else None
            )
            detail = friendly or truncate_result_text(
                f"Failed to start local desktop browser ({self._mode}): {exc}",
                max_chars=MAX_RESULT_CHARS,
            )
            raise PlaywrightActionOutcomeUnknownError(detail) from exc

    async def _launch_profile_locked(self, playwright: Playwright) -> None:
        profile_dir = self._profile_dir or (self.output_dir / "profile")
        profile_dir.mkdir(parents=True, exist_ok=True)
        profile_dir.chmod(0o700)
        clear_stale_singleton_locks(profile_dir)

        destination_proxy = BrowserDestinationProxy(
            allow_private_networks=self._allow_private_networks,
            allow_loopback=self._allow_loopback,
        )
        await destination_proxy.start()
        self._destination_proxy = destination_proxy

        launch_kwargs: dict[str, Any] = {
            "args": [PROXIED_WEBRTC_ONLY_ARG],
            "chromium_sandbox": True,
            "headless": self._headless,
            "proxy": {"server": destination_proxy.endpoint, "bypass": RELAY_ONLY_PROXY_BYPASS},
            "service_workers": "block",
            "user_data_dir": str(profile_dir),
            "viewport": {"height": page_snapshot.VIEWPORT_HEIGHT, "width": page_snapshot.VIEWPORT_WIDTH},
        }
        if (executable := resolve_profile_chromium_executable(playwright, self._executable_path)) is not None:
            launch_kwargs["executable_path"] = str(executable)
        page_snapshot.give_chromium_a_short_tmpdir(launch_kwargs)
        context = await dispatch_browser_input(playwright.chromium.launch_persistent_context, **launch_kwargs)
        self._context = context

        def on_close(_context: BrowserContext) -> None:
            self._on_external_disconnect(expected=context, current=self._context)

        context.on("close", on_close)
        await self._attach_profile_context(context)
        if not self.registry.tabs:
            page = await dispatch_browser_input(context.new_page)
            self.registry.active_target_id = self.registry.register(page, attach_dialog_handler=True)
        elif self.registry.active_target_id is None:
            self.registry.active_target_id = next(iter(self.registry.tabs))

    async def _connect_cdp_locked(self, playwright: Playwright, ws_url: str) -> None:
        browser = await playwright.chromium.connect_over_cdp(
            ws_url,
            timeout=int(self._call_timeout_seconds * 1000),
            no_defaults=True,
        )
        self._browser = browser
        if self._extension is not None and not self._extension.is_relay_for_active_peer():
            msg = "Browser extension disconnected during browser setup."
            raise PlaywrightBrowserError(msg)
        if callable(on_disconnect := getattr(browser, "on", None)):
            on_disconnect(
                "disconnected",
                lambda _b=None: self._on_external_disconnect(expected=browser, current=self._browser),
            )
        if self._mode == "cdp":
            await self._cdp_targets.watch(browser, ws_url)
        # Connecting for observation must not create a context. Open creates one if needed.
        self._context = next(iter(browser.contexts), None)
        await self.sync_contexts()

    def _reset_after_external_exit(self) -> None:
        _, _, dead_playwright, dead_proxy, dead_relay, targets = self._clear_live_handles()
        if dead_playwright is not None or dead_proxy is not None or dead_relay is not None:
            self._spawn_background_task(
                self._close_resources(
                    playwright=dead_playwright,
                    relay=dead_relay,
                    proxy=dead_proxy,
                    targets=targets,
                ),
                eager=dead_relay is not None,  # Enter peer retirement before replacement setup can run.
            )

    def _on_extension_relay_invalidated(self, relay: ExtensionCDPRelay) -> None:
        if self._extension is not None:
            self._on_external_disconnect(expected=relay, current=self._extension.relay)

    def _on_external_disconnect(self, *, expected: object = None, current: object = None) -> None:
        if not self._stopping and (expected is None or current is expected):
            self._reset_after_external_exit()

    async def _close_resources(
        self,
        *,
        playwright: Playwright | None,
        relay: ExtensionCDPRelay | None,
        proxy: BrowserDestinationProxy | None,
        targets: dict[int, str],
        close_agent_tabs: bool = False,
        deadline: float | None = None,
    ) -> None:
        try:
            if relay is not None:
                guard = BROWSER_INPUT_GUARD.get()
                with suppress(Exception):
                    async with asyncio.timeout_at(deadline):
                        removed = await relay.stop(
                            close_agent_tabs=close_agent_tabs or (guard is not None and guard.stopping()),
                        )
                        self.registry.retired_target_ids.update(
                            targets[tab_id] for tab_id in removed if tab_id in targets
                        )
        finally:
            try:
                if playwright is not None:
                    with suppress(Exception):
                        async with asyncio.timeout_at(deadline):
                            await playwright.stop()
            finally:
                if proxy is not None:
                    with suppress(Exception):
                        async with asyncio.timeout_at(deadline):
                            await proxy.close()

    async def _discard_session(self) -> None:
        """Retire partial handles without sending another browser command to a stalled session."""
        _, _, playwright, proxy, relay, targets = self._clear_live_handles()

        # Begin retiring the captured relay before yielding to another caller.
        deadline = asyncio.get_running_loop().time() + self._call_timeout_seconds
        task = self._spawn_background_task(
            self._close_resources(playwright=playwright, relay=relay, proxy=proxy, targets=targets, deadline=deadline),
            eager=True,
        )
        if (owner := asyncio.current_task()) is None or not owner.cancelling():
            await asyncio.shield(task)

    def _clear_live_handles(
        self,
    ) -> tuple[
        BrowserContext | None,
        Browser | None,
        Playwright | None,
        BrowserDestinationProxy | None,
        ExtensionCDPRelay | None,
        dict[int, str],
    ]:
        relay, targets = self._extension.reset_session_state() if self._extension is not None else (None, {})
        handles = (
            self._context,
            self._browser,
            self._playwright,
            self._destination_proxy,
            relay,
            targets,
        )
        self._context = self._browser = self._playwright = self._destination_proxy = None
        self._watched_context_ids.clear()
        self._cdp_targets.disconnect()
        for task in self._admissions.values():
            task.cancel()
        self._admissions.clear()
        if self._extension is not None:
            for tab in self.registry.tabs.values():
                tab.owns_tab = False  # The worker alone decides which tabs to close, including late arrivals.
                tab.pending_dialog = None
        self.registry.clear(retire=self._extension is None)
        return handles

    async def _stop_session(self, *, permanent: bool) -> None:
        async with self._lifecycle_lock:
            self._stopping = True
            if permanent:
                self._closed = True
            try:
                await self._teardown_handles(close_agent_tabs=True)
            finally:
                self._stopping = False

    async def _teardown_handles(self, *, close_agent_tabs: bool = False) -> None:
        if self._extension is not None:
            # Chrome alone decides which tabs to remove; preserve dialogs in all surviving tabs.
            for tab in self.registry.tabs.values():
                tab.pending_dialog = None
                page_snapshot.clear_active_dialog(tab, cancel_interrupted=True)
        else:
            await page_snapshot.close_tabs_for_teardown(self.registry.tabs.values())
        context, browser, playwright, proxy, relay, targets = self._clear_live_handles()
        target = context if self._mode == "profile" else browser
        try:
            if target is not None:
                with suppress(Exception):
                    await page_snapshot.within_seconds(self._call_timeout_seconds, target.close())
        finally:
            await self._close_resources(
                playwright=playwright,
                relay=relay,
                proxy=proxy,
                targets=targets,
                close_agent_tabs=close_agent_tabs,
            )

    def _contexts(self) -> tuple[BrowserContext, ...]:
        if self._mode in {"cdp", "extension"} and self._browser is not None and self._browser.contexts:
            return tuple(self._browser.contexts)
        return (self._context,) if self._context is not None else ()

    def _live_pages(self) -> tuple[Page, ...]:
        return tuple(page for context in self._contexts() for page in context.pages)

    def _admission_task(self, tab: page_snapshot.BrowserTabState) -> asyncio.Task[_Admission]:
        # Retain the decision for this Page, including failures, across scans and cancelled waiters.
        if (task := self._admissions.get(tab.page)) is None:
            # Admission outlives the command that discovers the Page, not its input grant.
            token = BROWSER_INPUT_GUARD.set(None)
            try:
                task = self._spawn_background_task(self._admit_page(tab))
                self._admissions[tab.page] = task
            finally:
                BROWSER_INPUT_GUARD.reset(token)
        return task

    def tab_is_admitted(self, tab: page_snapshot.BrowserTabState) -> bool:
        """Check the exact live attachment and its completed admission without consulting the renderer."""
        page, extension = tab.page, self._extension
        if (
            self._cdp_reconnect == "disconnected"
            or self.registry.tabs.get(tab.target_id) is not tab
            or page.is_closed()
        ):
            return False
        if self._mode == "profile":
            return True
        if (checked_url := self._explicit_load_urls.get(page)) is not None and page.url != checked_url:
            return False  # A parked explicit goto has not verified this destination yet.
        if self._is_quarantined(tab) or (extension is not None and not extension.is_bound(tab.target_id, page)):
            return False
        task = self._admissions.get(page)
        if task is None or not task.done() or task.cancelled():
            return False
        admission = task.result()
        return admission in {"fresh-guarded", "rebound-guarded"} or (admission == "user" and not tab.owns_tab)

    async def ensure_tab_admitted(self, tab: page_snapshot.BrowserTabState) -> None:
        """Join the single setup for this Page, then check its exact attachment."""
        task = self._admissions.get(tab.page) if self._mode != "profile" else None
        if task is not None and not self._is_quarantined(tab):
            try:
                await asyncio.shield(task)
            except asyncio.CancelledError:
                if (waiter := asyncio.current_task()) is None or waiter.cancelling():
                    raise
        if not self.tab_is_admitted(tab):
            msg = "Desktop browser tab is unavailable under the browser admission policy. Use open for a fresh tab."
            raise PlaywrightBrowserError(msg)

    def _is_quarantined(self, tab: page_snapshot.BrowserTabState) -> bool:
        if self._extension is not None:
            return self._extension.is_target_blocked(tab.target_id)
        target = self._cdp_targets.target_for(tab.page)
        targets = self._cdp_targets.targets
        return target in targets.redirects or target in targets.popups

    async def _classify_cdp_page(self, tab: page_snapshot.BrowserTabState) -> _Admission | Literal["popup"]:
        cdp, page = self._cdp_targets, tab.page
        targets = cdp.targets
        async with asyncio.timeout(_PAGE_ADMISSION_TIMEOUT_SECONDS):
            target = cdp.target_for(page) or await cdp.identify(page)
        # Don't charge another tab's open to this Page's admission budget or serialize identity RPCs.
        async with targets.open_lock:
            fresh = tab.owns_tab and target in targets.owned  # Open proved this specific target while holding the lock.
        if target in targets.popups:
            return "popup"
        if fresh:
            return "fresh-guarded"
        # Target discovery is authoritative even when the opener is gone; consult Playwright as well.
        async with asyncio.timeout(_PAGE_ADMISSION_TIMEOUT_SECONDS):
            opener = await page.opener()
        if target in targets.popups or (opener is not None and cdp.target_for(opener) in targets.owned):
            return "popup"
        return "rebound-guarded" if target in targets.owned else "user"

    def _refuse_cached_restore(self, tab: page_snapshot.BrowserTabState) -> None:
        if self.registry.tabs.get(tab.target_id) is tab and (target := self._cdp_targets.target_for(tab.page)):
            self._cdp_targets.targets.redirects[target] = None

    async def _admit_page(self, tab: page_snapshot.BrowserTabState) -> _Admission:
        page, extension = tab.page, self._extension
        try:
            admission = await self._classify_cdp_page(tab) if extension is None else None
            async with asyncio.timeout(_PAGE_ADMISSION_TIMEOUT_SECONDS):
                if extension is not None:
                    admission = await extension.classify_bound_tab(tab.target_id, page)
                if admission == "popup":
                    if extension is not None:
                        await extension.refuse_popup(tab.target_id, page)
                    elif (target := self._cdp_targets.target_for(page)) is not None:
                        self._cdp_targets.targets.popups.add(target)
                        await page.close()
                    return None
                if self._is_quarantined(tab):
                    return None
                if admission in {"fresh-guarded", "rebound-guarded"}:
                    tab.owns_tab = True
                    await install_browser_page_guards(
                        page,
                        allow_private_networks=self._allow_private_networks,
                        allow_loopback=self._allow_loopback,
                        intercept_redirects=extension is None,
                        fresh=admission == "fresh-guarded",
                        on_cache_restore=(lambda: self._refuse_cached_restore(tab))
                        if extension is None and admission == "rebound-guarded"
                        else None,
                    )
        except Exception as exc:
            logger.debug("desktop_browser_admission_failed", error_type=type(exc).__name__)
            return None
        return admission

    async def _attach_profile_context(self, context: BrowserContext) -> None:
        def register(page: Page) -> None:
            if self._context is context and not self.is_closing() and not page.is_closed():
                self.registry.register(page, attach_dialog_handler=True)

        if id(context) not in self._watched_context_ids:
            self._watched_context_ids.add(id(context))
            if callable(route_installer := getattr(context, "route", None)):
                await route_installer(
                    "**/*",
                    lambda route: continue_or_abort_browser_fetch(
                        route,
                        allow_private_networks=self._allow_private_networks,
                        allow_loopback=self._allow_loopback,
                    ),
                )
            context.on("page", register)
        for page in context.pages:
            register(page)

    def _handle_cdp_new_page(self, page: Page, browser: Browser | None) -> None:
        if self._browser is browser and not self.is_closing() and not page.is_closed():
            target_id = self.registry.register(page, attach_dialog_handler=False)
            self._admission_task(self.registry.tabs[target_id])

    async def _attach_cdp_context(self, context: BrowserContext) -> None:
        first = id(context) not in self._watched_context_ids
        if first:
            self._watched_context_ids.add(id(context))
            context.on("dialog", _preserve_unarmed_dialog)
        if self._extension is None:
            browser = self._browser
            if first:
                context.on("page", lambda page: self._handle_cdp_new_page(page, browser))
            for page in context.pages:
                self._handle_cdp_new_page(page, browser)
            if first:
                await asyncio.gather(
                    *(asyncio.shield(self._admissions[page]) for page in context.pages if page in self._admissions),
                    return_exceptions=True,
                )
        elif first and (relay := self._extension.relay) is not None:
            extension = self._extension

            def observe(page: Page) -> Coroutine[Any, Any, str | None]:
                if extension.relay is relay and not self.is_closing():
                    self.registry.observe_page(page)
                return extension.bind_new_page(page, relay)

            def enqueue(page: Page) -> None:
                self._spawn_background_task(observe(page))

            context.on("page", enqueue)
            await asyncio.gather(*(observe(page) for page in context.pages))

    async def sync_contexts(self) -> None:
        """Attach listeners and register any newly opened pages across live contexts."""
        for context in self._contexts():
            if self._mode == "profile":
                await self._attach_profile_context(context)
            else:
                await self._attach_cdp_context(context)

    async def list_tabs(self) -> tuple[list[dict[str, Any]], bool]:
        """List admitted tabs and report whether the underlying inventory is known to be empty."""
        tabs, empty = (
            await self._extension.list_tabs()
            if self._extension is not None
            else (await self.registry.list_tabs(include=self.tab_is_admitted), True)
        )
        return tabs, empty and self.running and not tabs and not any(
            not page.is_closed() for page in self._live_pages()
        )

    async def activate_tab(self, target_id: str, page: Page) -> None:
        """Explicitly bring ``page`` (and its extension tab/window in extension mode) to the front."""
        if self._extension is not None:
            await self._extension.activate_tab(target_id, page)
        else:
            await dispatch_browser_input(page.bring_to_front)

    async def close_extension_tab(self, target_id: str | None, *, action: str) -> str | None:
        """Close via the extension Tabs API, or leave non-extension modes to Playwright."""
        if self._extension is None:
            return None
        await self._require_running(action)
        resolved_id = self.registry.active_target_id if target_id is None else target_id
        if resolved_id is None:
            raise self._no_active_tab_error()
        if await self._extension.close_requires_admission(resolved_id):
            await self._prepare_bound_tab(resolved_id, action, require_explicit=True)
        if not await self._extension.close_tab(resolved_id):
            raise self._tab_not_found_error(resolved_id)
        return resolved_id

    @staticmethod
    async def _lookup_browser_context_id(cdp: Any) -> str | None:  # noqa: ANN401
        with suppress(Exception):
            info = await cdp.send("Target.getTargetInfo")
            bcid = (info.get("targetInfo") or {}).get("browserContextId") if isinstance(info, dict) else None
            return bcid if isinstance(bcid, str) and bcid else None
        return None

    async def _open_background_page(  # noqa: C901, PLR0912, PLR0915 - keep creation and its cleanup in one scope
        self,
        context: BrowserContext,
        check_session: Callable[[], None],
    ) -> Page:
        """Open a new tab without stealing foreground focus in ``profile``/``cdp`` modes."""
        existing_page = next((p for p in context.pages if not p.is_closed()), None)
        expect_event = getattr(context, "expect_event", None)
        if self._mode not in {"profile", "cdp"} or existing_page is None or not callable(expect_event):
            return await dispatch_browser_input(context.new_page)
        browser = getattr(context, "browser", None) or self._browser
        new_browser_cdp = getattr(browser, "new_browser_cdp_session", None)
        new_page_cdp = getattr(context, "new_cdp_session", None)
        if not callable(new_browser_cdp) and not callable(new_page_cdp):
            return await dispatch_browser_input(context.new_page)
        cdp: Any = None
        created_target_id: str | None = None
        attempted = False
        try:
            bcid: str | None = None
            if callable(new_browser_cdp):
                cdp = await new_browser_cdp()
                if callable(new_page_cdp):
                    with suppress(Exception):
                        page_cdp = await new_page_cdp(existing_page)
                        try:
                            bcid = await self._lookup_browser_context_id(page_cdp)
                        finally:
                            await detach_cdp_session(page_cdp, fast=True)
            else:
                assert callable(new_page_cdp)
                cdp = await new_page_cdp(existing_page)
                bcid = await self._lookup_browser_context_id(cdp)
            params: dict[str, Any] = {"url": "about:blank", "background": True}
            if bcid is not None:
                params["browserContextId"] = bcid
            async with expect_event("page", timeout=5_000) as page_info:
                check_session()
                mark_browser_dispatch()
                attempted = True
                created = await cdp.send("Target.createTarget", params)
                created_target_id = page_snapshot.clean_str(created.get("targetId"))
                if self._mode == "cdp" and created_target_id is not None:
                    self._cdp_targets.targets.owned.add(created_target_id)
            page = cast("Page", await page_info.value)
            if self._mode == "cdp":
                await self._verify_background_target(page, created_target_id)
        except Exception as exc:
            if cdp is not None and created_target_id is not None:
                with suppress(Exception):
                    await cdp.send("Target.closeTarget", {"targetId": created_target_id})
            if attempted or isinstance(exc, BrowserInputDeniedError):
                raise  # Never replay a possible creation or retry an explicit refusal.
            check_session()
            return await dispatch_browser_input(context.new_page)
        else:
            return page
        finally:
            if cdp is not None:
                await detach_cdp_session(cdp, fast=True)

    async def _verify_background_target(self, page: Page, created_target_id: str | None) -> None:
        if created_target_id is None or await self._cdp_targets.identify(page) != created_target_id:
            msg = "The announced browser page was not the Chromium target created by open."
            raise PlaywrightActionOutcomeUnknownError(msg)

    async def open_tab(self, *, focus: bool) -> page_snapshot.BrowserTabState:  # noqa: C901 - one ownership-scoped Open and retirement
        """Create a blank tab, install its guards, then make it available for input."""
        owner = relay = None
        extension = self._extension
        guard = BROWSER_INPUT_GUARD.get()
        dispatches = 0

        def current() -> bool:
            if owner is None or self.is_closing():
                return False
            return owner is (self._browser or self._context) and (extension is None or extension.relay is relay)

        def check_session() -> None:
            if not current() or not self.running:
                msg = "Local desktop browser session ended during open."
                raise RuntimeError(msg)

        try:
            async with self._lifecycle_lock:
                await self._ensure_started_locked()
                owner, relay = self._browser or self._context, extension.relay if extension is not None else None
                dispatches = guard.dispatches if guard is not None else 0
                context = await self._primary_context()
            check_session()
            async with self._cdp_targets.targets.open_lock if self._mode == "cdp" else nullcontext():
                page = await (
                    dispatch_browser_input(context.new_page)
                    if focus
                    else self._open_background_page(context, check_session)
                )
                check_session()
                if extension is None:
                    if self._mode == "cdp":
                        cdp_id = self._cdp_targets.target_for(page) or await self._cdp_targets.identify(page)
                        self._cdp_targets.targets.owned.add(cdp_id)
                        check_session()
                    target_id = self.registry.register(page)
                    if self._mode == "cdp":
                        self._admission_task(self.registry.tabs[target_id])
                else:
                    assert relay is not None  # The session check before creation required a live relay.
                    target_id = await extension.bind_new_page(page, relay)
                    if target_id is None or not extension.is_bound(target_id, page):
                        msg = "Could not verify the newly opened browser extension tab."
                        raise PlaywrightActionOutcomeUnknownError(msg)  # noqa: TRY301 - retire incomplete setup
            tab = self.registry.tabs[target_id]
        except BaseException:
            if current() and (guard is None or guard.dispatches != dispatches):
                # No await between checking ownership and capturing the handles in _discard_session.
                await self._discard_session()
            raise
        await self.ensure_tab_admitted(tab)
        check_session()
        self.registry.active_target_id = target_id
        if guard is not None:
            guard.target_is_current = lambda: current() and self.tab_is_admitted(tab)
        return tab

    async def _primary_context(self) -> BrowserContext:
        """Return the primary context for opening a new bridge-owned tab."""
        contexts = self._contexts()
        if contexts:
            return contexts[0]
        if self._mode == "cdp" and (browser := self._browser) is not None:
            context = await dispatch_browser_input(browser.new_context)
            if self._browser is browser and not self.is_closing():
                self._context = context
                await self._attach_cdp_context(context)
                return context
        msg = "Local desktop browser context is unavailable."
        raise PlaywrightBrowserError(msg)

    def _should_auto_connect(self, action: str) -> bool:
        # Re-observe after Esc or an agent stop, but do not start a never-connected or locally disconnected CDP session.
        return (self._cdp_reconnect == "enabled" and action in {"tabs", "snapshot"}) or (
            self._extension is not None and self._extension.should_auto_connect()
        )

    def _check_local_cdp_disconnect(self) -> None:
        if self._cdp_reconnect == "disconnected":
            msg = "Local CDP was disconnected in the desktop app. Reconnect it there to continue."
            raise PlaywrightBrowserError(msg)

    async def _require_running(self, action: str) -> None:
        self._check_local_cdp_disconnect()
        if not self.running and self._should_auto_connect(action):
            await self._ensure_started()
        if not self.running:
            msg = (
                f"Local desktop browser is not running for action={action}. "
                "Run browser_control(action='start', target='desktop') or open a tab first."
            )
            raise PlaywrightBrowserError(msg)

    @staticmethod
    def _tab_not_found_error(target_id: str | None) -> PlaywrightBrowserError:
        return PlaywrightBrowserError(
            f"Desktop browser tab {target_id!r} was not found or is already closed. "
            "Run browser_read(action='tabs', target='desktop') to inspect open tabs.",
        )

    @staticmethod
    def _no_active_tab_error() -> PlaywrightBrowserError:
        return PlaywrightBrowserError(
            "No live desktop browser tab is currently active. "
            "Pass an explicit targetId from browser_read(action='tabs', target='desktop'), "
            "focus a tab, or open a new tab first.",
        )

    async def require_bound_tab(
        self,
        target_id: str | None,
        *,
        action: str,
        require_explicit: bool = False,
    ) -> tuple[str, page_snapshot.BrowserTabState]:
        """Resolve and verify a live Page handle immediately before dispatch; fail closed on missing/closed tabs."""
        return await self.run_dispatched(action, self._prepare_bound_tab(target_id, action, require_explicit))

    async def _prepare_bound_tab(
        self,
        target_id: str | None,
        action: str,
        require_explicit: bool,
    ) -> tuple[str, page_snapshot.BrowserTabState]:
        if require_explicit and target_id is None:
            msg = f"targetId is required for action={action}."
            raise PlaywrightBrowserError(msg)
        await self._require_running(action)
        if self._extension is not None:
            if target_id is not None:
                await self._extension.ensure_target_attached(target_id, live_pages=self._live_pages)
        else:
            await self.sync_contexts()
        try:
            tab = self.registry.find(target_id, live_pages=self._live_pages() if self._extension is None else None)
        except ValueError:
            tab = None
        if tab is not None and (self._extension is None or self._extension.is_bound(tab.target_id, tab.page)):
            await self.ensure_tab_admitted(tab)
            if (guard := BROWSER_INPUT_GUARD.get()) is not None:
                guard.target_is_current = lambda: self.tab_is_admitted(tab)
            return tab.target_id, tab
        resolved_id = target_id or self.registry.active_target_id
        raise self._tab_not_found_error(resolved_id) if resolved_id is not None else self._no_active_tab_error()

    async def validate_url(self, raw_url: str) -> str:
        """Validate one target URL against the desktop browser's private-network, loopback, and scheme policy."""
        return await validate_local_browser_url(
            raw_url,
            allow_private_networks=self._allow_private_networks,
            allow_loopback=self._allow_loopback,
        )

    async def reject_redirected_url(
        self,
        tab: page_snapshot.BrowserTabState,
        requested_url: str | None = None,
        *,
        blank: bool = True,
    ) -> None:
        """Quarantine a blocked redirect, optionally blanking its exact attachment."""
        page, browser = tab.page, self._browser
        final_url = page.url
        if self._mode == "profile" or final_url == requested_url or urlsplit(final_url).scheme not in {"http", "https"}:
            return
        quarantine = self._bind_redirect_quarantine(tab)
        try:
            async with asyncio.timeout(_PAGE_ADMISSION_TIMEOUT_SECONDS):
                await self.validate_url(final_url)
        except (PlaywrightBrowserError, TimeoutError):
            complete = quarantine() if quarantine is not None else None
            if (
                blank
                and complete is not None
                and browser is self._browser
                and self.registry.tabs.get(tab.target_id) is tab
            ):
                with suppress(Exception):
                    self._check_local_cdp_disconnect()
                    check_browser_input()
                    async with asyncio.timeout(_PAGE_ADMISSION_TIMEOUT_SECONDS):
                        await page.goto("about:blank")
                    if (
                        page.url == "about:blank"
                        and not page.is_closed()
                        and browser is self._browser
                        and self.registry.tabs.get(tab.target_id) is tab
                    ):
                        complete()
            msg = "Navigation was redirected to a destination blocked by the desktop browser policy."
            raise PlaywrightBrowserError(msg) from None

    def _bind_redirect_quarantine(
        self,
        tab: page_snapshot.BrowserTabState,
    ) -> Callable[[], Callable[[], None] | None] | None:
        if self._extension is not None:
            return self._extension.bind_redirect_quarantine(tab.target_id, tab.page)
        return partial(self._cdp_targets.targets.quarantine, self._cdp_targets.target_for(tab.page))

    def _clear_cdp_console(self, target: str) -> None:
        for tab in self.registry.tabs.values():
            if self._cdp_targets.target_for(tab.page) == target:
                tab.console.clear()

    async def navigate_tab(
        self,
        tab: page_snapshot.BrowserTabState,
        url: str,
        *,
        settle_ms: int,
    ) -> tuple[str, str]:
        """Keep redirect verification with this explicit load when a dialog parks its task."""
        if self._mode == "profile":
            return await pc.navigate_tab(tab, url, settle_ms=settle_ms)
        page = tab.page
        result = await pc.load_tab_interruptible(
            tab,
            self._goto_explicit(tab, url),
            settle_ms=settle_ms,
            reset_baseline=True,
        )
        # An in-page dialog can also open after the destination commits but before goto returns.
        if tab.active_dialog is not None and (checked_url := self._explicit_load_urls.get(page)) is not None:
            observed = page.url
            if observed != checked_url:
                await self.reject_redirected_url(tab, url, blank=False)
                if page in self._explicit_load_urls:
                    self._explicit_load_urls[page] = observed
            return page_snapshot.cached_tab_title(tab), observed
        # Client-side redirects can still commit while the explicit navigation settles.
        await self.reject_redirected_url(tab, url, blank=tab.active_dialog is None)
        return result

    async def _goto_explicit(self, tab: page_snapshot.BrowserTabState, url: str) -> None:
        page = tab.page
        before = self._explicit_load_urls[page] = page.url
        quarantine = self._bind_redirect_quarantine(tab)
        guard = BROWSER_INPUT_GUARD.get()
        dispatches = guard.dispatches if guard is not None else 0
        try:
            try:
                await pc.goto_page(page, url)
            except Exception as exc:
                if page.url != before:
                    await self.reject_redirected_url(tab, url)
                elif (
                    is_playwright_timeout(exc)
                    and quarantine is not None
                    and (guard is None or guard.dispatches != dispatches)
                ):
                    # The driver stopped waiting; Chrome may still commit the already-dispatched navigation.
                    quarantine()
                raise
            await self.reject_redirected_url(tab, url)
        except asyncio.CancelledError:
            if guard is None or guard.dispatches != dispatches:
                if page.url == before:
                    # Cancelling the Playwright wait doesn't cancel a navigation already sent to Chrome.
                    if quarantine is not None:
                        quarantine()
                else:
                    with suppress(PlaywrightBrowserError):
                        await self.reject_redirected_url(tab, url, blank=False)
            raise
        finally:
            self._explicit_load_urls.pop(page, None)


def build_desktop_browser_provider(
    config: NativeBrowserConfig,
    *,
    output_dir: Path,
    extension_hub: BrowserExtensionHub | None = None,
    scoped_extension_cleanup: bool = False,
    filesystem: DesktopFilesystem | None = None,
    cdp_instances: dict[str, CDPTargetClassifications] | None = None,
) -> NativeBrowserProvider:
    """Build the configured stable-targeted desktop browser provider for extension, profile, or CDP mode."""
    return _LocalPlaywrightDesktopBrowser(
        mode=config.mode,
        output_dir=output_dir,
        profile_dir=config.profile_dir,
        executable_path=config.executable_path,
        cdp_url=config.cdp_url,
        call_timeout_seconds=config.timeout_seconds,
        allow_private_networks=config.allow_private_networks,
        allow_loopback=config.allow_loopback,
        filesystem=filesystem,
        extension_hub=extension_hub,
        scoped_extension_cleanup=scoped_extension_cleanup,
        cdp_instances=cdp_instances,
    )


__all__ = [
    "build_desktop_browser_provider",
]
