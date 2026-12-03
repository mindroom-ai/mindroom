"""Shared Playwright tab-registry, dialog, navigation, and ``act`` execution controller."""

from __future__ import annotations

import time
from contextlib import suppress
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Protocol
from uuid import uuid4

from mindroom.browser.browser_settle import (
    DEFAULT_SETTLE_MAX_WAIT_MS,
    browser_settle_scope,
    normalize_settle_ms,
    wait_for_browser_settle,
)
from mindroom.browser.input_authority import dispatch_browser_input
from mindroom.browser.page_act import BrowserActionNotSentError, evaluate_script, execute_act
from mindroom.browser.page_act_schema import (
    ACT_REQUEST_KINDS,
    BATCH_STEP_KINDS,
    MAX_BATCH_STEPS,
    BrowserRefError,
    capture_observation_snapshot,
    capture_post_action_observation,
    normalize_observation,
    resolve_act_options,
    validate_act_request,
)
from mindroom.browser.page_snapshot import (
    DEFAULT_AI_SNAPSHOT_MAX_CHARS,
    DEFAULT_SCREENSHOT_MAX_WIDTH,
    DEFAULT_TIMEOUT_MS,
    MAX_STAGED_UPLOAD_BYTES,
    VIEWPORT_HEIGHT,
    VIEWPORT_WIDTH,
    ActiveDialog,
    BrowserDialogOpenError,
    BrowserTabState,
    PendingDialog,
    ResolvedRef,
    attach_staged_upload,
    cached_tab_title,
    capture_pdf,
    capture_screenshot,
    capture_snapshot,
    clean_str,
    clear_active_dialog,
    close_tab_page,
    close_tabs_for_teardown,
    collect_console,
    copy_within_limit,
    dialog_interrupt_payload,
    dismiss_dialog_best_effort,
    downscale_screenshot,
    friendly_playwright_browser_error_message,
    give_chromium_a_short_tmpdir,
    is_playwright_error,
    is_session_detach_error,
    record_active_dialog,
    record_console,
    record_page_error,
    resolve_active_dialog,
    resolve_ref,
    resolve_selector,
    resolve_snapshot_max_chars,
    run_interruptible_by_dialog,
    spawn_dialog_task,
    stage_upload_files,
    within_seconds,
)

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Collection, Coroutine, Mapping

    from playwright.async_api import Dialog, Download, Page

# A page whose script never yields cannot even give its title, so a tab listing waits only this long for each tab.
TAB_TITLE_TIMEOUT_SECONDS = 2.0


async def _answer_pending_dialog(tab: BrowserTabState, dialog: Dialog, behavior: PendingDialog) -> None:
    if behavior.may_answer is not None and not behavior.may_answer():
        record_active_dialog(tab, dialog)
        return
    if behavior.accept:
        await (dialog.accept(behavior.prompt_text) if behavior.prompt_text is not None else dialog.accept())
        return
    await dialog.dismiss()


async def _answer_pending_dialog_safe(tab: BrowserTabState, dialog: Dialog, behavior: PendingDialog) -> None:
    with suppress(Exception):
        await _answer_pending_dialog(tab, dialog, behavior)


async def _dismiss_then_close_cdp(tab: BrowserTabState, active: ActiveDialog) -> None:
    await dismiss_dialog_best_effort(active.dialog)
    await tab.cdp_session.close(fast=True)


def _take_pending_dialog(tab: BrowserTabState) -> PendingDialog | None:
    behavior, tab.pending_dialog = tab.pending_dialog, None
    if behavior is not None and (behavior.deadline is None or time.monotonic() < behavior.deadline):
        return behavior
    return None


def _on_page_dialog(tab: BrowserTabState, dialog: Dialog) -> None:
    if (behavior := _take_pending_dialog(tab)) is None:
        record_active_dialog(tab, dialog)
        return
    spawn_dialog_task(_answer_pending_dialog_safe(tab, dialog, behavior))


def _on_page_dialog_closed(tab: BrowserTabState, dialog: Dialog) -> None:
    clear_active_dialog(tab, expected_dialog=dialog)


def _observe_dialogs(tab: BrowserTabState) -> None:
    tab.page.on("dialog", lambda dialog: _on_page_dialog(tab, dialog))
    tab.page.on("dialogclosed", lambda dialog: _on_page_dialog_closed(tab, dialog))


class TabRegistryState(Protocol):
    """Minimal state shape shared by profile states and desktop tab registries."""

    tabs: dict[str, BrowserTabState]
    active_target_id: str | None


@dataclass
class BrowserTabRegistry:
    """Immutable target_id -> Page registry for one browser session."""

    tabs: dict[str, BrowserTabState] = field(default_factory=dict)
    active_target_id: str | None = None
    fallback_active_on_close: bool = True
    fallback_to_any_tab: bool = True
    retired_target_ids: set[str] = field(default_factory=set)
    retire_on_page_close: bool = True
    _unbound_pages: dict[Page, BrowserTabState] = field(default_factory=dict, init=False)

    def observe_page(self, page: Page) -> None:
        """Listen for dialogs without assigning an address or taking ownership of the page."""
        if page.is_closed() or page in self._unbound_pages or any(tab.page is page for tab in self.tabs.values()):
            return
        tab = self._unbound_pages[page] = BrowserTabState(target_id="", page=page, owns_tab=False)
        _observe_dialogs(tab)

        def on_close(_: Page) -> None:
            self._unbound_pages.pop(page, None)

        page.once("close", on_close)

    def register(
        self,
        page: Page,
        *,
        on_download: Callable[[Download], Awaitable[None]] | None = None,
        attach_dialog_handler: bool = True,
        target_id: str | None = None,
    ) -> str:
        """Register one page with an immutable target ID, returning the existing ID if already tracked."""
        registered_id = register_tab(
            self,
            page,
            on_download=on_download,
            fallback_active_on_close=self.fallback_active_on_close,
            attach_dialog_handler=attach_dialog_handler,
            retired_target_ids=self.retired_target_ids,
            retire_on_close=self.retire_on_page_close,
            target_id=target_id,
            observed=self._unbound_pages.get(page),
        )
        self._unbound_pages.pop(page, None)
        return registered_id

    def remove(self, target_id: str, *, retire: bool = True) -> None:
        """Remove one tab and optionally retire its ID, even if a close event already removed the page."""
        if retire:
            self.retired_target_ids.add(target_id)
        remove_tab(self, target_id, fallback_active=self.fallback_active_on_close)

    def find(
        self,
        target_id: str | None,
        *,
        live_pages: Collection[Page] | None = None,
    ) -> BrowserTabState | None:
        """Resolve an existing live tab without ever re-indexing."""
        return find_existing_tab(
            self,
            target_id,
            fallback_to_any=self.fallback_to_any_tab,
            live_pages=live_pages,
        )

    async def list_tabs(self, *, title_timeout_seconds: float = TAB_TITLE_TIMEOUT_SECONDS) -> list[dict[str, Any]]:
        """List all live tabs and prune closed ones."""
        return await list_tabs(
            self,
            title_timeout_seconds=title_timeout_seconds,
            fallback_active_on_close=self.fallback_active_on_close,
        )

    def clear(self, *, retire: bool = True) -> None:
        """Remove all tabs and release all staged upload directories."""
        for target_id in tuple(self.tabs):
            self.remove(target_id, retire=retire)
        self._unbound_pages.clear()
        self.active_target_id = None


async def tab_title(page: Page, *, timeout_seconds: float = TAB_TITLE_TIMEOUT_SECONDS) -> str | None:
    """Return a tab's title, or None when its page cannot answer, such as one a script froze or whose renderer crashed."""
    try:
        return await within_seconds(timeout_seconds, page.title())
    except TimeoutError:
        return None
    except Exception as exc:
        if is_playwright_error(exc):
            return None
        raise


async def goto_page(page: Page, target_url: str, *, timeout_ms: int = DEFAULT_TIMEOUT_MS) -> None:
    """Load one URL, saying when the relay or egress proxy may have refused its destination."""
    try:
        await dispatch_browser_input(page.goto, target_url, wait_until="domcontentloaded", timeout=timeout_ms)
    except Exception as exc:
        if not is_playwright_error(exc):
            raise
        message = str(getattr(exc, "message", exc))
        if "net::ERR_SOCKS_CONNECTION_FAILED" not in message:
            raise
        msg = (
            f"{message}\nThe browser's proxy could not connect to this destination; outbound access to its host "
            "or port may not be allowed from this browser."
        )
        raise RuntimeError(msg) from exc


async def load_tab_interruptible(
    tab: BrowserTabState,
    load_coro: Coroutine[Any, Any, None],
    *,
    settle_ms: int = DEFAULT_SETTLE_MAX_WAIT_MS,
    reset_baseline: bool = False,
) -> tuple[str, str]:
    """Run a tab load/navigation racing against JS dialogs and return ``(title, url)`` safely."""
    resolved_settle = normalize_settle_ms(settle_ms)
    async with browser_settle_scope(tab.page, max_wait_ms=resolved_settle, abort_event=tab.dialog_opened_event):
        _, interrupted = await run_interruptible_by_dialog(tab, load_coro)
    if interrupted is not None or tab.active_dialog is not None:
        return cached_tab_title(tab), tab.page.url
    if reset_baseline:
        tab.snapshot_baseline = None
    return await tab.page.title(), tab.page.url


async def navigate_tab(
    tab: BrowserTabState,
    target_url: str,
    *,
    timeout_ms: int = DEFAULT_TIMEOUT_MS,
    settle_ms: int = DEFAULT_SETTLE_MAX_WAIT_MS,
) -> tuple[str, str]:
    """Navigate one bound tab, settle post-navigation, reset snapshot baseline, and return ``(title, url)``."""
    return await load_tab_interruptible(
        tab,
        goto_page(tab.page, target_url, timeout_ms=timeout_ms),
        settle_ms=settle_ms,
        reset_baseline=True,
    )


def _next_target_id(existing: Mapping[str, object], retired: set[str] | None) -> str:
    target_id = uuid4().hex[:12]
    while target_id in existing or (retired is not None and target_id in retired):
        target_id = uuid4().hex[:12]
    return target_id


def register_tab(  # noqa: C901 - one registry transition for passive and already-bound Pages
    state: TabRegistryState,
    page: Page,
    *,
    on_download: Callable[[Download], Awaitable[None]] | None = None,
    fallback_active_on_close: bool = True,
    attach_dialog_handler: bool = True,
    retired_target_ids: set[str] | None = None,
    retire_on_close: bool = True,
    target_id: str | None = None,
    observed: BrowserTabState | None = None,
) -> str:
    """Register one page with an immutable collision-safe target ID, returning the existing ID if already tracked."""
    for tab in state.tabs.values():
        if tab.page is page:
            if attach_dialog_handler:
                tab.owns_tab = True
            return tab.target_id
    if target_id is None:
        resolved_target_id = _next_target_id(state.tabs, retired_target_ids)
    else:
        if target_id in state.tabs or (retired_target_ids is not None and target_id in retired_target_ids):
            msg = f"Target ID {target_id!r} is already in use or retired."
            raise ValueError(msg)
        resolved_target_id = target_id
    target_id = resolved_target_id
    if observed is None:
        tab = BrowserTabState(target_id=target_id, page=page, owns_tab=attach_dialog_handler)
        _observe_dialogs(tab)
    else:
        tab = observed
        tab.target_id = target_id
        tab.owns_tab = attach_dialog_handler
    state.tabs[target_id] = tab
    page.on("console", lambda message: record_console(tab, message))
    page.on("pageerror", lambda error: record_page_error(tab, error))

    def on_close(_: object) -> None:
        # A delayed event from a previous transport must not remove a replacement Page.
        if state.tabs.get(target_id) is not tab:
            return
        if retire_on_close and retired_target_ids is not None:
            retired_target_ids.add(target_id)
        remove_tab(state, target_id, fallback_active=fallback_active_on_close)

    page.on("close", on_close)
    if on_download is not None:
        page.on("download", on_download)
    return target_id


def remove_tab(state: TabRegistryState, target_id: str, *, fallback_active: bool = True) -> None:
    """Remove one tab, safely release dialogs and CDP sessions, clean up staged uploads, and update active_target_id."""
    tab = state.tabs.pop(target_id, None)
    if tab is not None:
        active = clear_active_dialog(tab, cancel_interrupted=True)
        is_closed = getattr(tab.page, "is_closed", None)
        if active is not None and tab.owns_tab and not (callable(is_closed) and is_closed()):
            if not spawn_dialog_task(_dismiss_then_close_cdp(tab, active)):
                tab.cdp_session.schedule_close(fast=True)
        else:
            tab.cdp_session.schedule_close(fast=active is not None)
        for staging in tab.upload_staging:
            staging.cleanup()
        tab.upload_staging.clear()
        tab.upload_staged_bytes = 0
    if state.active_target_id == target_id:
        state.active_target_id = next(iter(state.tabs.keys()), None) if fallback_active else None


def _is_tab_live(tab: BrowserTabState, live_pages: Collection[Page] | None) -> bool:
    if tab.page.is_closed():
        return False
    if live_pages is None:
        return True
    return any(live is tab.page for live in live_pages)


def find_existing_tab(
    state: TabRegistryState,
    target_id: str | None,
    *,
    fallback_to_any: bool = True,
    live_pages: Collection[Page] | None = None,
) -> BrowserTabState | None:
    """Look up an open tab by explicit target ID or active tab without mutating state or re-indexing."""
    if target_id is not None:
        tab = state.tabs.get(target_id)
        if tab is None or not _is_tab_live(tab, live_pages):
            msg = f"tab not found: {target_id}"
            raise ValueError(msg)
        return tab

    tab = state.tabs.get(state.active_target_id or "")
    if tab is not None and _is_tab_live(tab, live_pages):
        return tab
    if not fallback_to_any:
        return None
    return next((candidate for candidate in state.tabs.values() if _is_tab_live(candidate, live_pages)), None)


async def list_tabs(
    state: TabRegistryState,
    *,
    title_timeout_seconds: float = TAB_TITLE_TIMEOUT_SECONDS,
    fallback_active_on_close: bool = True,
) -> list[dict[str, Any]]:
    """Return metadata for live tabs while pruning closed ones."""
    payload_tabs: list[dict[str, Any]] = []
    stale: dict[str, BrowserTabState] = {}
    for target_id, tab in list(state.tabs.items()):
        if tab.page.is_closed():
            stale[target_id] = tab
            continue
        entry: dict[str, Any] = {
            "active": target_id == state.active_target_id,
            "targetId": target_id,
            "url": tab.page.url,
        }
        if (active := tab.active_dialog) is not None:
            entry["dialog"] = active.to_payload()
            entry["title"] = cached_tab_title(tab)
        else:
            title = await tab_title(tab.page, timeout_seconds=title_timeout_seconds)
            entry["title"] = title
            if title is None:
                entry["unresponsive"] = True
        payload_tabs.append(entry)
    for target_id, tab in stale.items():
        if state.tabs.get(target_id) is tab:
            remove_tab(state, target_id, fallback_active=fallback_active_on_close)
    return payload_tabs


async def handle_dialog(tab: BrowserTabState, dialog: Dialog) -> None:
    """Answer one browser dialog if pre-armed; otherwise record it passively as ``tab.active_dialog``."""
    if (behavior := _take_pending_dialog(tab)) is None:
        record_active_dialog(tab, dialog)
        return
    await _answer_pending_dialog(tab, dialog, behavior)


async def resolve_dialog_and_settle(
    tab: BrowserTabState,
    *,
    accept: bool,
    prompt_text: str | None = None,
) -> ActiveDialog:
    """Resolve ``tab.active_dialog`` and settle the page unless another dialog opened."""
    resolved = await resolve_active_dialog(tab, accept=accept, prompt_text=prompt_text)
    if tab.active_dialog is None:
        await wait_for_browser_settle(tab.page, abort_event=tab.dialog_opened_event)
    return resolved


def arm_dialog(
    tab: BrowserTabState,
    *,
    accept: bool,
    prompt_text: str | None,
    timeout_ms: int | None = None,
    may_answer: Callable[[], bool] | None = None,
) -> None:
    """Arm how the next browser dialog on one tab should be handled, optionally until a deadline."""
    deadline = None if timeout_ms is None else time.monotonic() + timeout_ms / 1000
    tab.pending_dialog = PendingDialog(accept=accept, prompt_text=prompt_text, deadline=deadline, may_answer=may_answer)


__all__ = [
    "ACT_REQUEST_KINDS",
    "BATCH_STEP_KINDS",
    "DEFAULT_AI_SNAPSHOT_MAX_CHARS",
    "DEFAULT_SCREENSHOT_MAX_WIDTH",
    "DEFAULT_SETTLE_MAX_WAIT_MS",
    "DEFAULT_TIMEOUT_MS",
    "MAX_BATCH_STEPS",
    "MAX_STAGED_UPLOAD_BYTES",
    "TAB_TITLE_TIMEOUT_SECONDS",
    "VIEWPORT_HEIGHT",
    "VIEWPORT_WIDTH",
    "ActiveDialog",
    "BrowserActionNotSentError",
    "BrowserDialogOpenError",
    "BrowserRefError",
    "BrowserTabRegistry",
    "BrowserTabState",
    "PendingDialog",
    "ResolvedRef",
    "TabRegistryState",
    "arm_dialog",
    "attach_staged_upload",
    "cached_tab_title",
    "capture_observation_snapshot",
    "capture_pdf",
    "capture_post_action_observation",
    "capture_screenshot",
    "capture_snapshot",
    "clean_str",
    "clear_active_dialog",
    "close_tab_page",
    "close_tabs_for_teardown",
    "collect_console",
    "copy_within_limit",
    "dialog_interrupt_payload",
    "downscale_screenshot",
    "evaluate_script",
    "execute_act",
    "find_existing_tab",
    "friendly_playwright_browser_error_message",
    "give_chromium_a_short_tmpdir",
    "goto_page",
    "handle_dialog",
    "is_playwright_error",
    "is_session_detach_error",
    "list_tabs",
    "load_tab_interruptible",
    "navigate_tab",
    "normalize_observation",
    "normalize_settle_ms",
    "record_active_dialog",
    "register_tab",
    "remove_tab",
    "resolve_act_options",
    "resolve_active_dialog",
    "resolve_dialog_and_settle",
    "resolve_ref",
    "resolve_selector",
    "resolve_snapshot_max_chars",
    "run_interruptible_by_dialog",
    "stage_upload_files",
    "tab_title",
    "validate_act_request",
    "wait_for_browser_settle",
    "within_seconds",
]
