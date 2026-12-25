"""Shared Playwright snapshot, screenshot, console, PDF, upload staging, and error helpers."""

from __future__ import annotations

import asyncio
import io
import os
import re
import sys
from contextlib import suppress
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, BinaryIO, Literal, Protocol

from mindroom.browser.browser_ax_snapshot import capture_cdp_ax_snapshot
from mindroom.browser.browser_dom_snapshot import SNAPSHOT_JS
from mindroom.browser.browser_snapshot_models import (
    REDACTED_VALUE,
    SnapshotElement,
    bounded_snapshot_name,
    build_dialog_snapshot_elements,
    format_dialog_snapshot_text,
    is_sensitive_field,
    redact_secrets,
)
from mindroom.browser.browser_state_diff import SnapshotBaseline, compute_snapshot_diff
from mindroom.browser.cdp_session import WarmCDPSession
from mindroom.browser.cdp_targeting import ResolvedRef, cdp_screenshot, cdp_set_input_files
from mindroom.browser.input_authority import BROWSER_INPUT_GUARD, check_browser_input, dispatch_browser_input

if TYPE_CHECKING:
    import weakref
    from collections.abc import Awaitable, Callable, Coroutine, Iterable, Mapping, Sequence
    from contextlib import AbstractContextManager
    from tempfile import TemporaryDirectory

    from playwright.async_api import ConsoleMessage, Dialog, Frame, Page

DEFAULT_SCREENSHOT_MAX_WIDTH = 1568
_DEFAULT_SNAPSHOT_LIMIT = 200
DEFAULT_AI_SNAPSHOT_MAX_CHARS = 12_000
DEFAULT_TIMEOUT_MS = 30_000
_MAX_CONSOLE_ENTRIES = 200
# Upload snapshots stay on disk until their tab closes, so bound what one browser holds at once.
MAX_STAGED_UPLOAD_BYTES = 256 * 1024 * 1024
VIEWPORT_WIDTH = 1280
VIEWPORT_HEIGHT = 720
_PLAYWRIGHT_INSTALL_COMMAND = "uv run playwright install chromium"
# Chromium binds its SingletonSocket in a new directory under TMPDIR, and a Unix
# socket path holds at most 107 bytes. Under a long inherited TMPDIR, Chromium aborts
# at startup with "Socket path too long".
_CHROMIUM_SINGLETON_SOCKET_SUFFIX = "/org.chromium.Chromium.XXXXXX/SingletonSocket"
_UNIX_SOCKET_PATH_MAX_BYTES = 107


class BrowserDialogOpenError(ValueError):
    """A native JavaScript dialog blocked an operation before it was sent."""


class UploadSource(Protocol):
    """Authorized file source that opens without following untrusted symlinks."""

    @property
    def name(self) -> str:
        """File basename presented to the browser upload input."""
        ...

    @property
    def display_path(self) -> str:
        """Human-readable canonical path returned in tool results."""
        ...

    def open(self) -> AbstractContextManager[BinaryIO]:
        """Return a context manager yielding a binary reader for the authorized regular file."""
        ...


_INTERRUPTED_TASK_DRAIN_SECONDS = 0.5
_DIALOG_TEARDOWN_TIMEOUT_SECONDS = 1.0
# Keep dialog helpers and parked actions alive until their done callback consumes any failure.
_PARKED_DIALOG_TASKS: set[asyncio.Task[Any]] = set()


@dataclass(frozen=True, slots=True)
class PendingDialog:
    """How a tab answers its next dialog."""

    accept: bool
    prompt_text: str | None
    deadline: float | None
    may_answer: Callable[[], bool] | None = None


@dataclass(slots=True)
class ActiveDialog:
    """Live JavaScript dialog currently open on a browser tab."""

    dialog: Any
    dialog_type: str
    message: str
    default_value: str
    staged_prompt_text: str | None = None
    interrupted_task: asyncio.Task[Any] | None = None

    def to_payload(self) -> dict[str, str]:
        """Serialize redacted dialog metadata for JSON tool payloads."""
        return {"type": self.dialog_type, "message": self.message, "defaultValue": self.default_value}


@dataclass
class BrowserTabState:
    """State for one browser tab bound to an immutable bridge/host target ID."""

    target_id: str
    page: Page
    refs: dict[str, str] = field(default_factory=dict)
    ref_targets: dict[str, ResolvedRef] = field(default_factory=dict)
    snapshot_baseline: SnapshotBaseline | None = None
    pending_dialog: PendingDialog | None = None
    active_dialog: ActiveDialog | None = None
    dialog_opened_event: asyncio.Event = field(default_factory=asyncio.Event, repr=False, compare=False)
    console: list[dict[str, Any]] = field(default_factory=list)
    upload_staging: list[TemporaryDirectory[str]] = field(default_factory=list)
    upload_staged_bytes: int = 0
    owns_tab: bool = True
    cdp_session: WarmCDPSession = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        """Initialize the tab's lazy warm CDP session holder."""
        self.cdp_session = WarmCDPSession(self.page)

    def mark_snapshot_truncated(self, revision: int) -> None:
        """Disable diffing from a clipped or undelivered revision without discarding refs."""
        if (baseline := self.snapshot_baseline) is not None and baseline.revision == revision:
            self.snapshot_baseline = replace(baseline, truncated=True)


def cached_tab_title(tab: BrowserTabState) -> str:
    """Return the last cached snapshot title for ``tab`` without touching the renderer."""
    return tab.snapshot_baseline.title if tab.snapshot_baseline is not None else ""


def dialog_interrupt_payload(tab: BrowserTabState) -> dict[str, Any]:
    """Return ``interruptedByDialog`` and ``dialog`` payload fields when ``tab`` has an active dialog."""
    if (active := tab.active_dialog) is None:
        return {}
    return {"interruptedByDialog": True, "dialog": active.to_payload()}


def _page_closed(page: Page) -> bool:
    is_closed = getattr(page, "is_closed", None)
    return bool(is_closed()) if callable(is_closed) else False


def _sanitize_dialog_value(value: object) -> str:
    return redact_secrets(str(value or "").replace("\r", " ").replace("\n", " "))


def _suppress_task_exc(task: asyncio.Task[Any]) -> None:
    _PARKED_DIALOG_TASKS.discard(task)
    if not task.cancelled():
        with suppress(Exception):
            task.exception()


def _track_parked_task(task: asyncio.Task[Any], *, cancel: bool = False) -> None:
    _PARKED_DIALOG_TASKS.add(task)
    task.add_done_callback(_suppress_task_exc)
    if cancel and not task.cancelling():
        task.cancel()


def spawn_dialog_task(coro: Coroutine[Any, Any, None]) -> bool:
    """Schedule one tracked background dialog helper task when an event loop is running."""
    try:
        task = asyncio.get_running_loop().create_task(coro)
    except RuntimeError:
        coro.close()
        return False
    _track_parked_task(task)
    return True


async def _drain_interrupted_task(
    task: asyncio.Task[Any] | None,
    *,
    tab: BrowserTabState,
    timeout_s: float = _INTERRUPTED_TASK_DRAIN_SECONDS,
) -> None:
    if task is None or task.done():
        if task is not None and not task.cancelled():
            with suppress(Exception):
                task.exception()
        return
    if (active := tab.active_dialog) is not None:
        active.interrupted_task = active.interrupted_task or task
        return
    dialog_wait = asyncio.create_task(tab.dialog_opened_event.wait())
    try:
        await asyncio.wait({task, dialog_wait}, timeout=timeout_s, return_when=asyncio.FIRST_COMPLETED)
    finally:
        dialog_wait.cancel()
        with suppress(asyncio.CancelledError):
            await dialog_wait
    if not task.done():
        task.cancel()
        with suppress(asyncio.CancelledError, Exception):
            await task
    elif not task.cancelled():
        with suppress(Exception):
            task.exception()


def record_active_dialog(tab: BrowserTabState, dialog: Dialog) -> ActiveDialog:
    """Record an unarmed JavaScript dialog on ``tab`` and wake any waiting action race."""
    raw_type = dialog.type.strip().lower() if isinstance(dialog.type, str) else ""
    active = ActiveDialog(
        dialog=dialog,
        dialog_type=raw_type or "alert",
        message=redact_secrets(" ".join(str(dialog.message or "").split())),
        default_value=_sanitize_dialog_value(dialog.default_value),
    )
    tab.active_dialog = active
    tab.dialog_opened_event.set()
    return active


def _detach_active_dialog(tab: BrowserTabState, active: ActiveDialog) -> asyncio.Task[Any] | None:
    interrupted_task, active.interrupted_task = active.interrupted_task, None
    tab.active_dialog = None
    tab.dialog_opened_event.clear()
    tab.ref_targets = {ref: target for ref, target in tab.ref_targets.items() if target.dialog_action is None}
    return interrupted_task


def clear_active_dialog(
    tab: BrowserTabState,
    *,
    expected_dialog: object | None = None,
    cancel_interrupted: bool = False,
) -> ActiveDialog | None:
    """Clear ``tab.active_dialog`` (when matching ``expected_dialog``) and drain/cancel any parked task."""
    active = tab.active_dialog
    if active is None or (expected_dialog is not None and active.dialog is not expected_dialog):
        return None
    interrupted_task = _detach_active_dialog(tab, active)
    if interrupted_task is not None and (
        cancel_interrupted or not spawn_dialog_task(_drain_interrupted_task(interrupted_task, tab=tab))
    ):
        _track_parked_task(interrupted_task, cancel=True)
    return active


async def resolve_active_dialog(
    tab: BrowserTabState,
    *,
    accept: bool,
    prompt_text: str | None = None,
) -> ActiveDialog:
    """Accept or dismiss ``tab.active_dialog`` and cleanly drain any parked interrupted action."""
    active = tab.active_dialog
    if active is None:
        msg = "No active JavaScript dialog on this tab."
        raise ValueError(msg)
    check_browser_input()
    interrupted_task = _detach_active_dialog(tab, active)
    try:
        if accept:
            resolved_prompt = prompt_text if prompt_text is not None else active.staged_prompt_text
            await dispatch_browser_input(active.dialog.accept, *(() if resolved_prompt is None else (resolved_prompt,)))
        else:
            await dispatch_browser_input(active.dialog.dismiss)
    finally:
        await _drain_interrupted_task(interrupted_task, tab=tab)
    return active


async def run_interruptible_by_dialog[T](
    tab: BrowserTabState,
    coro: Coroutine[Any, Any, T],
) -> tuple[T | None, ActiveDialog | None]:
    """Run ``coro`` racing against ``tab.dialog_opened_event`` without cancelling parked actions."""
    if tab.active_dialog is not None:
        coro.close()
        return None, tab.active_dialog
    tab.dialog_opened_event.clear()
    action_task: asyncio.Task[T] = asyncio.create_task(coro)
    dialog_wait: asyncio.Task[bool] = asyncio.create_task(tab.dialog_opened_event.wait())
    try:
        done, _ = await asyncio.wait({action_task, dialog_wait}, return_when=asyncio.FIRST_COMPLETED)
        dialog_wait.cancel()
        # Return cancellation of the waiter as data, but let owner cancellation stop the input task.
        await asyncio.gather(dialog_wait, return_exceptions=True)
    except BaseException:
        dialog_wait.cancel()
        action_task.cancel()
        with suppress(asyncio.CancelledError, Exception):
            await asyncio.gather(dialog_wait, action_task, return_exceptions=True)
        raise
    if action_task in done:
        return action_task.result(), tab.active_dialog
    if (active := tab.active_dialog) is not None:
        if (guard := BROWSER_INPUT_GUARD.get()) is not None:
            guard.park(action_task)
        _track_parked_task(action_task)
        active.interrupted_task = action_task
        return None, active
    return await action_task, tab.active_dialog


async def dismiss_dialog_best_effort(dialog: Any) -> None:  # noqa: ANN401 - Playwright Dialog
    """Dismiss one dangling dialog with a short timeout during tab or session teardown."""
    with suppress(Exception):
        await asyncio.wait_for(dialog.dismiss(), timeout=_DIALOG_TEARDOWN_TIMEOUT_SECONDS)


async def close_tab_page(tab: BrowserTabState) -> None:
    """Dismiss any active dialog on an explicitly closed tab, close its warm CDP session, and close the page."""
    check_browser_input()
    active = clear_active_dialog(tab, cancel_interrupted=True)
    if active is not None and not _page_closed(tab.page):
        with suppress(Exception):
            async with asyncio.timeout(_DIALOG_TEARDOWN_TIMEOUT_SECONDS):
                await dispatch_browser_input(active.dialog.dismiss)
    await tab.cdp_session.close(fast=True)
    await dispatch_browser_input(tab.page.close)


async def close_tabs_for_teardown(tabs: Iterable[BrowserTabState]) -> None:
    """Safely close per-tab dialogs and warm CDP sessions during browser/profile teardown."""

    async def _teardown_one(tab: BrowserTabState) -> None:
        active = clear_active_dialog(tab, cancel_interrupted=True)
        if active is not None and not tab.owns_tab:
            # Leave the dialog open and do not block waiting on cdp.detach().
            tab.cdp_session.schedule_close(fast=True)
            return
        if active is not None and not _page_closed(tab.page):
            await dismiss_dialog_best_effort(active.dialog)
        await tab.cdp_session.close(fast=True)

    tab_list = tuple(tabs)
    if tab_list:
        await asyncio.gather(*(_teardown_one(tab) for tab in tab_list), return_exceptions=True)


def clean_str(value: object) -> str | None:
    """Normalize a value to a stripped non-empty string."""
    if not isinstance(value, str):
        return None
    cleaned = value.strip()
    return cleaned or None


def _playwright_error_types() -> tuple[type[Exception], ...]:
    """Return ``(playwright.async_api.Error,)`` lazily when Playwright is installed, else ``()``."""
    if "playwright" in sys.modules and sys.modules["playwright"] is None:
        return ()
    try:
        from playwright.async_api import Error as PlaywrightError  # noqa: PLC0415
    except ImportError:
        return ()
    return (PlaywrightError,)


def is_playwright_error(exc: BaseException) -> bool:
    """Return whether ``exc`` is an instance of Playwright's runtime error class."""
    error_types = _playwright_error_types()
    return bool(error_types) and isinstance(exc, error_types)


def give_chromium_a_short_tmpdir(launch_kwargs: dict[str, Any]) -> None:
    """Point Chromium at ``/tmp`` when its singleton socket would not fit under the inherited TMPDIR."""
    env: Mapping[str, str] = launch_kwargs.get("env", os.environ)
    tmpdir = env.get("TMPDIR")
    if tmpdir and len(os.fsencode(tmpdir + _CHROMIUM_SINGLETON_SOCKET_SUFFIX)) > _UNIX_SOCKET_PATH_MAX_BYTES:
        launch_kwargs["env"] = {**env, "TMPDIR": "/tmp"}  # noqa: S108


async def within_seconds[T](seconds: float, call: Awaitable[T]) -> T:
    """Await a browser call, stopping it with ``TimeoutError`` once ``seconds`` pass."""
    return await asyncio.wait_for(asyncio.ensure_future(call), seconds)


def _playwright_cache_root(expected_executable_path: Path | None) -> Path | None:
    if expected_executable_path is None:
        return None
    for parent in expected_executable_path.parents:
        if parent.name == "ms-playwright":
            return parent
    return None


def _playwright_revision_dir_name(expected_executable_path: Path | None) -> str | None:
    if expected_executable_path is None:
        return None
    for parent in expected_executable_path.parents:
        if re.fullmatch(r"(chromium|chromium_headless_shell)-\d+", parent.name):
            return parent.name
    return None


def _installed_playwright_chromium_revisions(cache_root: Path | None) -> list[str]:
    if cache_root is None or not cache_root.is_dir():
        return []
    return sorted(
        entry.name
        for entry in cache_root.iterdir()
        if entry.is_dir() and re.fullmatch(r"(chromium|chromium_headless_shell)-\d+", entry.name)
    )


def friendly_playwright_browser_error_message(
    exc: Exception,
    *,
    include_desktop_sandbox_hint: bool = False,
) -> str | None:
    """Translate Playwright's install or desktop sandbox banners into MindRoom-specific guidance."""
    raw_message = str(exc)
    sandbox_markers = ("No usable sandbox", "SUID sandbox", "setuid sandbox", "zygote_host_impl_linux")
    if include_desktop_sandbox_hint and any(marker in raw_message for marker in sandbox_markers):
        return (
            "Chromium failed to start with its renderer sandbox enabled. "
            "Enable OS user namespaces / Chrome sandbox on this computer, or switch desktop browser mode to "
            "'cdp' or 'extension'."
        )
    expected_path: Path | None = None
    executable_match = re.search(r"Executable doesn't exist at (?P<path>[^\n]+)", raw_message)
    if executable_match is not None:
        expected_path = Path(executable_match.group("path").strip()).expanduser()
    elif "Looks like Playwright was just installed or updated" not in raw_message:
        return None

    cache_root = _playwright_cache_root(expected_path)
    expected_revision = _playwright_revision_dir_name(expected_path)
    installed_revisions = _installed_playwright_chromium_revisions(cache_root)

    expected_text = (
        f"Expected Chromium runtime revision {expected_revision}"
        if expected_revision is not None
        else "Expected the Chromium runtime revision pinned by the installed Playwright package"
    )
    cache_text = f" in {cache_root}" if cache_root is not None else ""
    installed_text = (
        f" Cached Chromium revisions: {', '.join(installed_revisions)}."
        if installed_revisions
        else " No cached Chromium runtime for that revision was found."
    )
    return (
        f"{expected_text}{cache_text}.{installed_text} Run `{_PLAYWRIGHT_INSTALL_COMMAND}` from the MindRoom checkout."
    )


def resolve_ref(tab: BrowserTabState, ref_or_selector: str | None) -> ResolvedRef | None:
    """Resolve a snapshot ref (including CDP ``backend_dom_node_id`` targets) or raw CSS selector."""
    if ref_or_selector is None:
        return None
    if (target := tab.ref_targets.get(ref_or_selector)) is not None:
        return target
    if (selector := tab.refs.get(ref_or_selector)) is not None:
        return ResolvedRef(ref=ref_or_selector, selector=selector)
    return ResolvedRef(ref=None, selector=ref_or_selector)


def resolve_selector(tab: BrowserTabState, ref_or_selector: str | None) -> str | None:
    """Resolve a snapshot ref (e.g. 'e1') or fall back to a raw CSS selector."""
    if ref_or_selector is None:
        return None
    if ref_or_selector in tab.refs:
        return tab.refs[ref_or_selector]
    if (target := tab.ref_targets.get(ref_or_selector)) is not None:
        return target.selector
    return ref_or_selector


def record_console(tab: BrowserTabState, message: ConsoleMessage) -> None:
    """Record one Playwright console message onto its tab."""
    _append_console(tab, {"level": message.type, "location": message.location, "text": message.text})


def record_page_error(tab: BrowserTabState, error: Exception) -> None:
    """Record an uncaught page error onto its tab's console log."""
    name = getattr(error, "name", None) or "Error"
    message = getattr(error, "message", None) or str(error)
    _append_console(tab, {"level": "error", "text": f"Uncaught {name}: {message}"})


def _append_console(tab: BrowserTabState, entry: dict[str, Any]) -> None:
    """Append a bounded console entry to one tab."""
    tab.console.append(entry)
    if len(tab.console) > _MAX_CONSOLE_ENTRIES:
        del tab.console[:-_MAX_CONSOLE_ENTRIES]


def collect_console(
    tabs: Mapping[str, BrowserTabState],
    *,
    target_id: str | None = None,
    level: str | None = None,
    selected_tab: BrowserTabState | None = None,
) -> list[dict[str, Any]]:
    """Collect bounded console entries for one tab or across all tabs."""
    if selected_tab is not None:
        entries = list(selected_tab.console)
    elif target_id is not None:
        tab = tabs.get(target_id)
        entries = list(tab.console) if tab is not None else []
    else:
        entries = [entry for tab in tabs.values() for entry in tab.console]
    if level is not None:
        entries = [entry for entry in entries if entry.get("level") == level]
    return entries[-_MAX_CONSOLE_ENTRIES:]


def _resolve_snapshot_max_chars(*, max_chars: int | None, mode: str | None) -> int | None:
    """Resolve the effective snapshot character limit."""
    if max_chars is not None:
        return max_chars if max_chars > 0 else None
    if mode == "efficient":
        return None
    return DEFAULT_AI_SNAPSHOT_MAX_CHARS


def _fallback_rows_to_elements(rows: list[Any]) -> tuple[SnapshotElement, ...]:
    elements: list[SnapshotElement] = []
    for index, row in enumerate(rows, start=1):
        if not isinstance(row, dict):
            continue
        selector_value = clean_str(row.get("selector"))
        if selector_value is None:
            continue
        input_type = clean_str(row.get("type")) or ""
        autocomplete = clean_str(row.get("autocomplete")) or ""
        raw_val = clean_str(row.get("value"))
        value: str | None = None
        if raw_val is not None:
            value = (
                REDACTED_VALUE
                if is_sensitive_field(input_type=input_type, autocomplete=autocomplete)
                else redact_secrets(raw_val)
            )
        elements.append(
            SnapshotElement(
                ref=f"e{index}",
                role=clean_str(row.get("role")) or "",
                name=bounded_snapshot_name(clean_str(row.get("name")) or ""),
                value=value,
                selector=selector_value,
                tag=clean_str(row.get("tag")) or "",
                input_type=input_type,
            ),
        )
    return tuple(elements)


async def _capture_dom_fallback(
    tab: BrowserTabState,
    *,
    limit: int,
    depth: int,
    interactive_only: bool,
    selector: str | None,
) -> tuple[str, str, tuple[SnapshotElement, ...]]:
    rows = await tab.page.evaluate(
        SNAPSHOT_JS,
        {"depth": depth, "interactiveOnly": interactive_only, "limit": limit, "selector": selector},
    )
    title = await tab.page.title()
    return str(tab.page.url), title, _fallback_rows_to_elements(rows if isinstance(rows, list) else [])


async def _capture_page_elements(
    tab: BrowserTabState,
    *,
    limit: int,
    depth: int,
    interactive_only: bool,
    selector: str | None,
) -> tuple[str, str, tuple[SnapshotElement, ...], dict[str, weakref.ref[Frame]], str | None, bool] | None:
    try:
        cdp_snap = await capture_cdp_ax_snapshot(
            tab.page,
            limit=limit,
            depth=depth,
            interactive_only=interactive_only,
            selector=selector,
            warm_cdp=tab.cdp_session,
        )
        if tab.active_dialog is not None:
            return None
        if not isinstance(cdp_snap, str):
            return cdp_snap.url, cdp_snap.title, cdp_snap.elements, cdp_snap.frame_refs, None, cdp_snap.iframes_missing
        url, title, raw_elements = await _capture_dom_fallback(
            tab,
            limit=limit,
            depth=depth,
            interactive_only=interactive_only,
            selector=selector,
        )
    except Exception:
        if tab.active_dialog is not None:
            return None
        raise
    return None if tab.active_dialog is not None else (url, title, raw_elements, {}, cdp_snap, False)


def _capture_active_dialog_snapshot(
    tab: BrowserTabState,
    active: ActiveDialog,
    *,
    compact: bool,
) -> tuple[str, str, tuple[SnapshotElement, ...], str, int, dict[str, str]]:
    url, title = str(tab.page.url), cached_tab_title(tab)
    prompt_val = (
        _sanitize_dialog_value(active.staged_prompt_text)
        if active.staged_prompt_text is not None
        else active.default_value
    )
    entries = build_dialog_snapshot_elements(active.dialog_type, prompt_value=prompt_val)
    elements = tuple(el for el, _ in entries)
    tab.refs = {}
    tab.ref_targets = {el.ref: ResolvedRef(ref=el.ref, selector=None, dialog_action=action) for el, action in entries}
    text = format_dialog_snapshot_text(
        url=url,
        title=title,
        dialog_type=active.dialog_type,
        message=active.message,
        elements=elements,
        compact=compact,
    )
    revision = tab.snapshot_baseline.revision if tab.snapshot_baseline is not None else 0
    return url, title, elements, text, revision, active.to_payload()


async def capture_snapshot(
    tab: BrowserTabState,
    *,
    snapshot_format: str | None = None,
    limit: int | None = None,
    max_chars: int | None = None,
    mode: str | None = None,
    refs_mode: str | None = None,
    interactive: bool | None = None,
    compact: bool | None = None,
    depth: int | None = None,
    selector: str | None = None,
    diff: bool = False,
) -> dict[str, Any]:
    """Capture a CDP AX + DOMSnapshot (or DOM fallback) snapshot and refresh tab ref targets."""
    fmt = "aria" if snapshot_format == "aria" else "ai"
    interactive_only = interactive if interactive is not None else True
    resolved_limit = limit if limit is not None and limit > 0 else _DEFAULT_SNAPSHOT_LIMIT
    resolved_depth = depth if depth is not None and depth > 0 else 12

    captured = (
        None
        if tab.active_dialog is not None
        else await _capture_page_elements(
            tab,
            limit=resolved_limit,
            depth=resolved_depth,
            interactive_only=interactive_only,
            selector=selector,
        )
    )
    dialog_meta: dict[str, str] | None = None
    fallback_reason: str | None = None
    iframes_missing = False
    is_diff = False
    if (active := tab.active_dialog) is not None or captured is None:
        assert active is not None
        url, title, elements, snapshot_text, revision, dialog_meta = _capture_active_dialog_snapshot(
            tab,
            active,
            compact=bool(compact),
        )
    else:
        url, title, raw_elements, frame_refs, fallback_reason, iframes_missing = captured
        diff_result = compute_snapshot_diff(
            tab.snapshot_baseline,
            url=url,
            title=title,
            elements=raw_elements,
            snapshot_format=fmt,
            interactive=interactive_only,
            compact=bool(compact),
            selector=selector,
            limit=resolved_limit,
            depth=resolved_depth,
            diff_enabled=diff,
        )
        tab.snapshot_baseline = diff_result.baseline
        tab.refs = {el.ref: el.selector for el in diff_result.elements if el.selector is not None}
        tab.ref_targets = {
            el.ref: ResolvedRef.from_element(el, oopif_frame=frame_refs.get(el.frame_id or ""))
            for el in diff_result.elements
        }
        elements, snapshot_text, revision, is_diff = (
            diff_result.elements,
            diff_result.text,
            diff_result.revision,
            diff_result.is_diff,
        )

    payload: dict[str, Any] = {
        "action": "snapshot",
        "count": len(elements),
        "diff": is_diff,
        "format": fmt,
        "interactive": interactive_only,
        "refCount": len(elements),
        "refs": refs_mode or "role",
        "revision": revision,
        "status": "ok",
        "targetId": tab.target_id,
        "title": title,
        "url": url,
    }
    if dialog_meta is not None:
        payload["dialog"] = dialog_meta
    if fallback_reason is not None:
        warning = (
            f"Accessibility snapshot unavailable ({fallback_reason}). Frames, shadow DOM, and expanded/collapsed states "
            "may be missing."
        )
        if fallback_reason != "size limit":
            warning += " A re-read may return the full tree."
        payload["warning"] = warning
    elif iframes_missing:
        payload["warning"] = "Some iframes could not be read and may be missing. A re-read may return them."
    if fmt == "aria":
        return {**payload, "elements": [el.to_aria_dict() for el in elements]}
    resolved_max_chars = _resolve_snapshot_max_chars(max_chars=max_chars, mode=mode)
    if resolved_max_chars is not None and len(snapshot_text) > resolved_max_chars:
        suffix = "\n…" if resolved_max_chars >= 2 else "…"
        snapshot_text = snapshot_text[: resolved_max_chars - len(suffix)].rstrip() + suffix
        if dialog_meta is None:
            tab.mark_snapshot_truncated(revision)
    return {**payload, "snapshot": snapshot_text}


def downscale_screenshot(
    image_bytes: bytes,
    *,
    image_type: str,
    max_width: int | None = DEFAULT_SCREENSHOT_MAX_WIDTH,
    full_page: bool = False,
) -> bytes:
    """Downscale PNG/JPEG screenshot bytes to cap long edge (or width for full-page) at ``max_width``."""
    if not image_bytes or max_width is None or max_width <= 0:
        return image_bytes
    from PIL import Image as PILImage  # noqa: PLC0415
    from PIL import UnidentifiedImageError  # noqa: PLC0415

    try:
        with PILImage.open(io.BytesIO(image_bytes)) as img:
            width, height = img.size
            if full_page:
                if width <= max_width:
                    return image_bytes
                target_size = (max_width, max(1, round(height * (max_width / width))))
                resized = img.resize(target_size, PILImage.Resampling.LANCZOS)
            else:
                if max(width, height) <= max_width:
                    return image_bytes
                resized = img.copy()
                resized.thumbnail((max_width, max_width), PILImage.Resampling.LANCZOS)
            output = io.BytesIO()
            if image_type == "jpeg":
                resized.convert("RGB").save(output, format="JPEG", quality=85, optimize=True)
            else:
                resized.save(output, format="PNG", optimize=True)
            return output.getvalue()
    except (OSError, ValueError, UnidentifiedImageError):
        return image_bytes


def _require_no_active_dialog(tab: BrowserTabState, action_label: str) -> None:
    if (active := tab.active_dialog) is not None:
        msg = f"Cannot {action_label} while an active JavaScript {active.dialog_type} dialog is open; resolve it first."
        raise BrowserDialogOpenError(msg)


async def capture_screenshot(
    tab: BrowserTabState,
    *,
    full_page: bool = False,
    ref: str | None = None,
    element: str | None = None,
    image_type: str | None = None,
    max_width: int | None = DEFAULT_SCREENSHOT_MAX_WIDTH,
) -> tuple[bytes, str, str | None]:
    """Capture a viewport, full-page, or element screenshot from one bound tab."""
    _require_no_active_dialog(tab, "take a screenshot")
    resolved_type: Literal["png", "jpeg"] = "jpeg" if image_type == "jpeg" else "png"
    target = resolve_ref(tab, element or ref)
    if target is None:
        image_bytes = await dispatch_browser_input(tab.page.screenshot, type=resolved_type, full_page=full_page)
        display_target: str | None = None
    elif target.needs_cdp_targeting:
        image_bytes = await cdp_screenshot(tab.page, target, image_type=resolved_type, warm_cdp=tab.cdp_session)
        display_target = target.display_target
    elif target.selector is None:
        msg = f"ref {target.ref!r} is not targetable (missing DOM node and CSS selector)"
        raise ValueError(msg)
    else:
        image_bytes = await dispatch_browser_input(
            tab.page.locator(target.selector).first.screenshot,
            type=resolved_type,
        )
        display_target = target.selector
    if max_width is not None:
        image_bytes = await asyncio.to_thread(
            downscale_screenshot,
            image_bytes,
            image_type=resolved_type,
            max_width=max_width,
            full_page=full_page and target is None,
        )
    return image_bytes, resolved_type, display_target


async def capture_pdf(tab: BrowserTabState) -> bytes:
    """Render one bound tab as PDF bytes."""
    _require_no_active_dialog(tab, "render a PDF")
    check_browser_input()
    try:
        return await tab.page.pdf()
    except _playwright_error_types() as exc:
        detail = str(exc).lower()
        if "printing is not available" in detail or "only supported for headless" in detail:
            msg = "PDF export is unsupported by this browser. Try headless Chromium."
            raise ValueError(msg) from exc
        raise


def copy_within_limit(source: BinaryIO, output: BinaryIO, max_bytes: int) -> int:
    """Copy one file and return its size, refusing it as soon as it passes ``max_bytes``."""
    copied = 0
    while chunk := source.read(1024 * 1024):
        copied += len(chunk)
        if copied > max_bytes:
            msg = (
                f"Browser uploads keep at most {MAX_STAGED_UPLOAD_BYTES // (1024 * 1024)} MiB of files "
                "until their tabs close; close tabs to release earlier uploads."
            )
            raise ValueError(msg)
        output.write(chunk)
    return copied


def stage_upload_files(
    sources: Sequence[UploadSource],
    staging_dir: Path,
    max_bytes: int,
    *,
    copy_fn: Callable[[BinaryIO, BinaryIO, int], int] = copy_within_limit,
) -> tuple[list[str], int]:
    """Snapshot authorized descriptors to private paths that Playwright can reopen, and return their total size."""
    staged_paths: list[str] = []
    staged_bytes = 0
    for index, source_file in enumerate(sources):
        with source_file.open() as source:
            destination = staging_dir / str(index) / source_file.name
            destination.parent.mkdir(mode=0o700)
            with destination.open("xb") as output:
                staged_bytes += copy_fn(source, output, max_bytes - staged_bytes)
        staged_paths.append(str(destination))
    return staged_paths, staged_bytes


async def attach_staged_upload(
    tab: BrowserTabState,
    *,
    selector: str,
    staged_paths: list[str],
    staged_bytes: int,
    staging: TemporaryDirectory[str],
    timeout_ms: int | None,
    is_closing: Callable[[], bool],
    target: ResolvedRef | None = None,
) -> None:
    """Attach staged files; keep guarded staging only if the file-setting call might have run."""
    guard = BROWSER_INPUT_GUARD.get()
    before_dispatches = guard.dispatches if guard is not None else 0
    try:
        _require_no_active_dialog(tab, "upload files")
        if target is not None and target.needs_cdp_targeting:
            await cdp_set_input_files(tab.page, target, staged_paths, warm_cdp=tab.cdp_session)
        else:
            resolved_selector = target.selector if target is not None else selector
            if not resolved_selector:
                ref_label = target.ref if target is not None else selector
                msg = f"ref {ref_label!r} is not targetable (missing DOM node and CSS selector)"
                raise ValueError(msg)
            set_files = tab.page.locator(resolved_selector).first.set_input_files
            await dispatch_browser_input(set_files, staged_paths, timeout=timeout_ms or DEFAULT_TIMEOUT_MS)
    finally:
        if (guard is None or guard.dispatches != before_dispatches) and not is_closing() and not tab.page.is_closed():
            tab.upload_staging.append(staging)
            tab.upload_staged_bytes += staged_bytes
        else:
            staging.cleanup()


__all__ = [
    "DEFAULT_AI_SNAPSHOT_MAX_CHARS",
    "DEFAULT_SCREENSHOT_MAX_WIDTH",
    "DEFAULT_TIMEOUT_MS",
    "MAX_STAGED_UPLOAD_BYTES",
    "VIEWPORT_HEIGHT",
    "VIEWPORT_WIDTH",
    "ActiveDialog",
    "BrowserDialogOpenError",
    "BrowserTabState",
    "PendingDialog",
    "UploadSource",
    "attach_staged_upload",
    "cached_tab_title",
    "capture_pdf",
    "capture_screenshot",
    "capture_snapshot",
    "clean_str",
    "clear_active_dialog",
    "close_tab_page",
    "close_tabs_for_teardown",
    "collect_console",
    "copy_within_limit",
    "dialog_interrupt_payload",
    "dismiss_dialog_best_effort",
    "downscale_screenshot",
    "friendly_playwright_browser_error_message",
    "give_chromium_a_short_tmpdir",
    "is_playwright_error",
    "record_active_dialog",
    "record_console",
    "record_page_error",
    "resolve_active_dialog",
    "resolve_ref",
    "resolve_selector",
    "run_interruptible_by_dialog",
    "spawn_dialog_task",
    "stage_upload_files",
    "within_seconds",
]
