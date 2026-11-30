"""Shared Playwright tab-registry, dialog, navigation, and ``act`` execution controller."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Protocol
from uuid import uuid4

from mindroom.browser.page_snapshot import (
    DEFAULT_AI_SNAPSHOT_MAX_CHARS,
    DEFAULT_TIMEOUT_MS,
    MAX_STAGED_UPLOAD_BYTES,
    VIEWPORT_HEIGHT,
    VIEWPORT_WIDTH,
    BrowserTabState,
    PendingDialog,
    attach_staged_upload,
    capture_pdf,
    capture_screenshot,
    capture_snapshot,
    clean_str,
    collect_console,
    copy_within_limit,
    friendly_playwright_browser_error_message,
    give_chromium_a_short_tmpdir,
    is_playwright_error,
    record_console,
    record_page_error,
    resolve_selector,
    resolve_snapshot_max_chars,
    stage_upload_files,
    within_seconds,
)

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Collection, Mapping

    from playwright.async_api import Dialog, Download, Page

# A page whose script never yields cannot even give its title, so a tab listing waits only this long for each tab.
TAB_TITLE_TIMEOUT_SECONDS = 2.0

ACT_REQUEST_KINDS = (
    "click",
    "type",
    "press",
    "hover",
    "drag",
    "select",
    "fill",
    "resize",
    "wait",
    "evaluate",
    "close",
)

_BACKGROUND_DIALOG_TASKS: set[asyncio.Task[None]] = set()


def _spawn_dialog_task(tab: BrowserTabState, dialog: Dialog) -> None:
    task = asyncio.create_task(handle_dialog(tab, dialog))
    _BACKGROUND_DIALOG_TASKS.add(task)
    task.add_done_callback(_BACKGROUND_DIALOG_TASKS.discard)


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

    def register(
        self,
        page: Page,
        *,
        on_download: Callable[[Download], Awaitable[None]] | None = None,
        attach_dialog_handler: bool = True,
        target_id: str | None = None,
    ) -> str:
        """Register one page with an immutable target ID, returning the existing ID if already tracked."""
        return register_tab(
            self,
            page,
            on_download=on_download,
            fallback_active_on_close=self.fallback_active_on_close,
            attach_dialog_handler=attach_dialog_handler,
            retired_target_ids=self.retired_target_ids,
            target_id=target_id,
        )

    def remove(self, target_id: str) -> None:
        """Remove one tab, retire its target ID, and clean up any staged upload directories."""
        if target_id in self.tabs:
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

    def clear(self) -> None:
        """Remove all tabs and release all staged upload directories."""
        for target_id in tuple(self.tabs):
            self.remove(target_id)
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
        await page.goto(target_url, wait_until="domcontentloaded", timeout=timeout_ms)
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


async def navigate_tab(
    tab: BrowserTabState,
    target_url: str,
    *,
    timeout_ms: int = DEFAULT_TIMEOUT_MS,
) -> tuple[str, str]:
    """Navigate one bound tab and return its ``(title, url)``."""
    await goto_page(tab.page, target_url, timeout_ms=timeout_ms)
    return await tab.page.title(), tab.page.url


def _next_target_id(existing: Mapping[str, object], retired: set[str] | None) -> str:
    target_id = uuid4().hex[:12]
    while target_id in existing or (retired is not None and target_id in retired):
        target_id = uuid4().hex[:12]
    return target_id


def attach_dialog_listener(tab: BrowserTabState) -> None:
    """Attach a persistent dialog handler to ``tab.page`` once (for bridge-owned pages)."""
    if tab.dialog_listener_attached:
        return
    if tab._armed_dialog_handler is not None:
        remover = getattr(tab.page, "remove_listener", None)
        if callable(remover):
            remover("dialog", tab._armed_dialog_handler)
        tab._armed_dialog_handler = None
    tab.page.on("dialog", lambda dialog: _spawn_dialog_task(tab, dialog))
    tab.dialog_listener_attached = True


def register_tab(
    state: TabRegistryState,
    page: Page,
    *,
    on_download: Callable[[Download], Awaitable[None]] | None = None,
    fallback_active_on_close: bool = True,
    attach_dialog_handler: bool = True,
    retired_target_ids: set[str] | None = None,
    target_id: str | None = None,
) -> str:
    """Register one page with an immutable collision-safe target ID, returning the existing ID if already tracked."""
    for tab in state.tabs.values():
        if tab.page is page:
            if attach_dialog_handler and not tab.dialog_listener_attached:
                attach_dialog_listener(tab)
            return tab.target_id
    if target_id is None:
        resolved_target_id = _next_target_id(state.tabs, retired_target_ids)
    else:
        if target_id in state.tabs or (retired_target_ids is not None and target_id in retired_target_ids):
            msg = f"Target ID {target_id!r} is already in use or retired."
            raise ValueError(msg)
        resolved_target_id = target_id
    target_id = resolved_target_id
    tab = BrowserTabState(target_id=target_id, page=page)
    state.tabs[target_id] = tab
    page.on("console", lambda message: record_console(tab, message))
    page.on("pageerror", lambda error: record_page_error(tab, error))
    if attach_dialog_handler:
        attach_dialog_listener(tab)

    def on_close(_: object) -> None:
        if retired_target_ids is not None:
            retired_target_ids.add(target_id)
        remove_tab(state, target_id, fallback_active=fallback_active_on_close)

    page.on("close", on_close)
    if on_download is not None:
        page.on("download", on_download)
    return target_id


def remove_tab(state: TabRegistryState, target_id: str, *, fallback_active: bool = True) -> None:
    """Remove one tab, clean up its staged uploads, and update active_target_id."""
    tab = state.tabs.pop(target_id, None)
    if tab is not None:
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
    stale: list[str] = []
    for target_id, tab in list(state.tabs.items()):
        if tab.page.is_closed():
            stale.append(target_id)
            continue
        title = await tab_title(tab.page, timeout_seconds=title_timeout_seconds)
        entry: dict[str, Any] = {
            "active": target_id == state.active_target_id,
            "targetId": target_id,
            "title": title,
            "url": tab.page.url,
        }
        if title is None:
            entry["unresponsive"] = True
        payload_tabs.append(entry)
    for target_id in stale:
        remove_tab(state, target_id, fallback_active=fallback_active_on_close)
    return payload_tabs


async def handle_dialog(tab: BrowserTabState, dialog: Dialog) -> None:
    """Answer one browser dialog using any armed behavior or dismiss by default."""
    behavior = tab.pending_dialog
    if behavior is None:
        await dialog.dismiss()
        return
    tab.pending_dialog = None
    if behavior.accept:
        await dialog.accept(behavior.prompt_text or "")
        return
    await dialog.dismiss()


def arm_dialog(
    tab: BrowserTabState,
    *,
    accept: bool,
    prompt_text: str | None,
    attach_once_if_unattached: bool = False,
) -> None:
    """Arm how the next browser dialog on one tab should be handled.

    When ``attach_once_if_unattached`` is True (used for pre-existing CDP user tabs), a one-shot
    listener is attached only for this armed dialog so unrelated user dialogs are never auto-dismissed.
    """
    tab.pending_dialog = PendingDialog(accept=accept, prompt_text=prompt_text)
    if not attach_once_if_unattached or tab.dialog_listener_attached:
        return
    if tab._armed_dialog_handler is not None:
        remover = getattr(tab.page, "remove_listener", None)
        if callable(remover):
            remover("dialog", tab._armed_dialog_handler)
        tab._armed_dialog_handler = None

    def on_armed_dialog(dialog: Dialog) -> None:
        tab._armed_dialog_handler = None
        remover = getattr(tab.page, "remove_listener", None)
        if callable(remover):
            remover("dialog", on_armed_dialog)
        _spawn_dialog_task(tab, dialog)

    tab._armed_dialog_handler = on_armed_dialog
    once = getattr(tab.page, "once", None)
    if callable(once):
        once("dialog", on_armed_dialog)
    else:
        tab.page.on("dialog", on_armed_dialog)


async def evaluate_script(tab: BrowserTabState, fn: str, selector: str | None) -> Any:  # noqa: ANN401 - JS value
    """Evaluate a JS expression or arrow function on the page or one selected element."""
    try:
        return await tab.page.evaluate(fn) if selector is None else await tab.page.eval_on_selector(selector, fn)
    except Exception as exc:
        if is_playwright_error(exc) and "Illegal return statement" in str(exc):
            msg = (
                "evaluate fn must be a JS expression (e.g. 'document.title') or arrow function "
                "(e.g. '() => { return ... }'), not a bare return statement."
            )
            raise ValueError(msg) from exc
        raise


def validate_act_request(tab: BrowserTabState, request: Mapping[str, Any]) -> str:  # noqa: C901, PLR0912, PLR0915
    """Validate an ``act`` request against a bound tab before dispatching any mutation."""
    kind = clean_str(request.get("kind"))
    if kind is None:
        msg = "request.kind required"
        raise ValueError(msg)
    if kind == "click":
        if resolve_selector(tab, clean_str(request.get("ref"))) is None:
            msg = "click requires request.ref"
            raise ValueError(msg)
    elif kind == "type":
        if resolve_selector(tab, clean_str(request.get("ref"))) is None:
            msg = "type requires request.ref"
            raise ValueError(msg)
    elif kind == "press":
        if clean_str(request.get("key")) is None:
            msg = "press requires request.key"
            raise ValueError(msg)
    elif kind == "hover":
        if resolve_selector(tab, clean_str(request.get("ref"))) is None:
            msg = "hover requires request.ref"
            raise ValueError(msg)
    elif kind == "drag":
        if (
            resolve_selector(tab, clean_str(request.get("startRef"))) is None
            or resolve_selector(tab, clean_str(request.get("endRef"))) is None
        ):
            msg = "drag requires request.startRef and request.endRef"
            raise ValueError(msg)
    elif kind == "select":
        values = request.get("values")
        if resolve_selector(tab, clean_str(request.get("ref"))) is None or not isinstance(values, list) or not values:
            msg = "select requires request.ref and request.values"
            raise ValueError(msg)
    elif kind == "fill":
        fields = request.get("fields")
        if not isinstance(fields, list) or not fields:
            msg = "fill requires request.fields"
            raise ValueError(msg)
        has_valid = any(
            isinstance(item, dict)
            and resolve_selector(tab, clean_str(item.get("ref")) or clean_str(item.get("selector"))) is not None
            for item in fields
        )
        if not has_valid:
            msg = "fill requires at least one field with a valid ref or selector"
            raise ValueError(msg)
    elif kind == "resize":
        width = request.get("width")
        height = request.get("height")
        if (
            isinstance(width, bool)
            or isinstance(height, bool)
            or not isinstance(width, int)
            or not isinstance(height, int)
            or width <= 0
            or height <= 0
        ):
            msg = "resize requires positive integer request.width and request.height"
            raise ValueError(msg)
    elif kind == "evaluate":
        if clean_str(request.get("fn")) is None:
            msg = "evaluate requires request.fn"
            raise ValueError(msg)
    elif kind not in {"wait", "close"}:
        msg = f"Unsupported act kind: {kind}"
        raise ValueError(msg)
    return kind


async def execute_act(  # noqa: C901, PLR0911, PLR0912, PLR0915
    tab: BrowserTabState,
    request: Mapping[str, Any],
    *,
    on_close: Callable[[], None],
) -> tuple[str, dict[str, Any]]:
    """Execute one validated ``act`` request on a bound tab and return ``(kind, extra_fields)``."""
    kind = validate_act_request(tab, request)

    if kind == "click":
        selector = resolve_selector(tab, clean_str(request.get("ref")))
        assert selector is not None
        click_kwargs: dict[str, Any] = {}
        if request.get("doubleClick") is True:
            click_kwargs["click_count"] = 2
        button = clean_str(request.get("button"))
        if button is not None:
            click_kwargs["button"] = button
        modifiers = request.get("modifiers")
        if isinstance(modifiers, list):
            click_kwargs["modifiers"] = [str(modifier) for modifier in modifiers]
        await tab.page.locator(selector).first.click(**click_kwargs)
        return kind, {}

    if kind == "type":
        selector = resolve_selector(tab, clean_str(request.get("ref")))
        assert selector is not None
        text = str(request.get("text", ""))
        locator = tab.page.locator(selector).first
        if request.get("slowly") is True:
            await locator.type(text, delay=75)
        else:
            await locator.fill(text)
        if request.get("submit") is True:
            await locator.press("Enter")
        return kind, {"text": text}

    if kind == "press":
        key = clean_str(request.get("key"))
        assert key is not None
        await tab.page.keyboard.press(key)
        return kind, {"key": key}

    if kind == "hover":
        selector = resolve_selector(tab, clean_str(request.get("ref")))
        assert selector is not None
        await tab.page.locator(selector).first.hover()
        return kind, {}

    if kind == "drag":
        start_selector = resolve_selector(tab, clean_str(request.get("startRef")))
        end_selector = resolve_selector(tab, clean_str(request.get("endRef")))
        assert start_selector is not None
        assert end_selector is not None
        await tab.page.drag_and_drop(start_selector, end_selector)
        return kind, {}

    if kind == "select":
        selector = resolve_selector(tab, clean_str(request.get("ref")))
        values = request.get("values")
        assert selector is not None
        assert isinstance(values, list)
        await tab.page.select_option(selector, [str(value) for value in values])
        return kind, {"values": values}

    if kind == "fill":
        fields = request.get("fields")
        assert isinstance(fields, list)
        updated: list[dict[str, str]] = []
        for field_item in fields:
            if not isinstance(field_item, dict):
                continue
            selector = resolve_selector(
                tab,
                clean_str(field_item.get("ref")) or clean_str(field_item.get("selector")),
            )
            if selector is None:
                continue
            value = str(field_item.get("value", ""))
            await tab.page.locator(selector).first.fill(value)
            updated.append({"selector": selector, "value": value})
        return kind, {"fields": updated}

    if kind == "resize":
        width = request["width"]
        height = request["height"]
        await tab.page.set_viewport_size({"height": height, "width": width})
        return kind, {"width": width, "height": height}

    if kind == "wait":
        time_ms = request.get("timeMs")
        text = clean_str(request.get("text"))
        text_gone = clean_str(request.get("textGone"))
        if isinstance(time_ms, int) and not isinstance(time_ms, bool) and time_ms >= 0:
            await tab.page.wait_for_timeout(time_ms)
        elif text is not None:
            await tab.page.wait_for_selector(f"text={text}", state="visible", timeout=DEFAULT_TIMEOUT_MS)
        elif text_gone is not None:
            await tab.page.wait_for_selector(f"text={text_gone}", state="detached", timeout=DEFAULT_TIMEOUT_MS)
        else:
            await tab.page.wait_for_timeout(500)
        return kind, {}

    if kind == "evaluate":
        fn = clean_str(request.get("fn"))
        assert fn is not None
        selector = resolve_selector(tab, clean_str(request.get("ref")))
        result = await evaluate_script(tab, fn, selector)
        return kind, {"result": result}

    assert kind == "close"
    await tab.page.close()
    on_close()
    return kind, {}


__all__ = [
    "ACT_REQUEST_KINDS",
    "DEFAULT_AI_SNAPSHOT_MAX_CHARS",
    "DEFAULT_TIMEOUT_MS",
    "MAX_STAGED_UPLOAD_BYTES",
    "TAB_TITLE_TIMEOUT_SECONDS",
    "VIEWPORT_HEIGHT",
    "VIEWPORT_WIDTH",
    "BrowserTabRegistry",
    "BrowserTabState",
    "PendingDialog",
    "TabRegistryState",
    "arm_dialog",
    "attach_dialog_listener",
    "attach_staged_upload",
    "capture_pdf",
    "capture_screenshot",
    "capture_snapshot",
    "clean_str",
    "collect_console",
    "copy_within_limit",
    "evaluate_script",
    "execute_act",
    "find_existing_tab",
    "friendly_playwright_browser_error_message",
    "give_chromium_a_short_tmpdir",
    "goto_page",
    "handle_dialog",
    "is_playwright_error",
    "list_tabs",
    "navigate_tab",
    "register_tab",
    "remove_tab",
    "resolve_selector",
    "resolve_snapshot_max_chars",
    "stage_upload_files",
    "tab_title",
    "validate_act_request",
    "within_seconds",
]
