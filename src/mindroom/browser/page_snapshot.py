"""Shared Playwright snapshot, screenshot, console, PDF, upload staging, and error helpers."""

from __future__ import annotations

import asyncio
import io
import os
import re
import sys
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, BinaryIO, Literal, Protocol

from mindroom.browser.browser_ax_snapshot import capture_cdp_ax_snapshot
from mindroom.browser.browser_dom_snapshot import SNAPSHOT_JS
from mindroom.browser.browser_snapshot_models import (
    REDACTED_VALUE,
    SnapshotElement,
    is_sensitive_field,
    redact_secrets,
)
from mindroom.browser.browser_state_diff import SnapshotBaseline, compute_snapshot_diff
from mindroom.browser.cdp_session import WarmCDPSession
from mindroom.browser.cdp_targeting import ResolvedRef, cdp_screenshot, cdp_set_input_files

if TYPE_CHECKING:
    import weakref
    from collections.abc import Awaitable, Callable, Mapping, Sequence
    from contextlib import AbstractContextManager
    from tempfile import TemporaryDirectory

    from playwright.async_api import ConsoleMessage, Dialog, Frame, Page

DEFAULT_SCREENSHOT_MAX_WIDTH = 1568
DEFAULT_SNAPSHOT_LIMIT = 200
DEFAULT_AI_SNAPSHOT_MAX_CHARS = 12_000
DEFAULT_TIMEOUT_MS = 30_000
MAX_CONSOLE_ENTRIES = 200
# Upload snapshots stay on disk until their tab closes, so bound what one browser holds at once.
MAX_STAGED_UPLOAD_BYTES = 256 * 1024 * 1024
VIEWPORT_WIDTH = 1280
VIEWPORT_HEIGHT = 720
PLAYWRIGHT_INSTALL_COMMAND = "uv run playwright install chromium"
# Chromium binds its SingletonSocket in a new directory under TMPDIR, and a Unix
# socket path holds at most 107 bytes. Under a long inherited TMPDIR, Chromium aborts
# at startup with "Socket path too long".
_CHROMIUM_SINGLETON_SOCKET_SUFFIX = "/org.chromium.Chromium.XXXXXX/SingletonSocket"
_UNIX_SOCKET_PATH_MAX_BYTES = 107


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


@dataclass(frozen=True, slots=True)
class PendingDialog:
    """How a tab answers its next dialog."""

    accept: bool
    prompt_text: str | None


@dataclass
class BrowserTabState:
    """State for one browser tab bound to an immutable bridge/host target ID."""

    target_id: str
    page: Page
    refs: dict[str, str] = field(default_factory=dict)
    ref_targets: dict[str, ResolvedRef] = field(default_factory=dict)
    snapshot_baseline: SnapshotBaseline | None = None
    pending_dialog: PendingDialog | None = None
    console: list[dict[str, Any]] = field(default_factory=list)
    upload_staging: list[TemporaryDirectory[str]] = field(default_factory=list)
    upload_staged_bytes: int = 0
    dialog_listener_attached: bool = False
    cdp_session: WarmCDPSession = field(init=False, repr=False, compare=False)
    _armed_dialog_handler: Callable[[Dialog], Any] | None = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        """Initialize the tab's lazy warm CDP session holder."""
        self.cdp_session = WarmCDPSession(self.page)


def clean_str(value: object) -> str | None:
    """Normalize a value to a stripped non-empty string."""
    if not isinstance(value, str):
        return None
    cleaned = value.strip()
    return cleaned or None


def playwright_error_types() -> tuple[type[Exception], ...]:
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
    error_types = playwright_error_types()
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
        f"{expected_text}{cache_text}.{installed_text} Run `{PLAYWRIGHT_INSTALL_COMMAND}` from the MindRoom checkout."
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
    append_console(tab, {"level": message.type, "location": message.location, "text": message.text})


def record_page_error(tab: BrowserTabState, error: Exception) -> None:
    """Record an uncaught page error onto its tab's console log."""
    name = getattr(error, "name", None) or "Error"
    message = getattr(error, "message", None) or str(error)
    append_console(tab, {"level": "error", "text": f"Uncaught {name}: {message}"})


def append_console(tab: BrowserTabState, entry: dict[str, Any]) -> None:
    """Append a bounded console entry to one tab."""
    tab.console.append(entry)
    if len(tab.console) > MAX_CONSOLE_ENTRIES:
        del tab.console[:-MAX_CONSOLE_ENTRIES]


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
    return entries[-MAX_CONSOLE_ENTRIES:]


def resolve_snapshot_max_chars(*, max_chars: int | None, mode: str | None) -> int | None:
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
                name=redact_secrets(clean_str(row.get("name")) or ""),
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
    resolved_limit = limit if limit is not None and limit > 0 else DEFAULT_SNAPSHOT_LIMIT
    resolved_depth = depth if depth is not None and depth > 0 else 12
    interactive_only = interactive if interactive is not None else True

    cdp_snap = await capture_cdp_ax_snapshot(
        tab.page,
        limit=resolved_limit,
        depth=resolved_depth,
        interactive_only=interactive_only,
        selector=selector,
        warm_cdp=tab.cdp_session,
    )
    frame_refs: dict[str, weakref.ref[Frame]] = {}
    if cdp_snap is not None:
        url, title, raw_elements, frame_refs = cdp_snap.url, cdp_snap.title, cdp_snap.elements, cdp_snap.frame_refs
    else:
        url, title, raw_elements = await _capture_dom_fallback(
            tab,
            limit=resolved_limit,
            depth=resolved_depth,
            interactive_only=interactive_only,
            selector=selector,
        )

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

    payload: dict[str, Any] = {
        "action": "snapshot",
        "count": len(diff_result.elements),
        "diff": diff_result.is_diff,
        "format": fmt,
        "interactive": interactive_only,
        "refCount": len(diff_result.elements),
        "refs": refs_mode or "role",
        "revision": diff_result.revision,
        "status": "ok",
        "targetId": tab.target_id,
        "title": title,
        "url": url,
    }
    if fmt == "aria":
        return {**payload, "elements": [el.to_aria_dict() for el in diff_result.elements]}

    snapshot_text = diff_result.text
    resolved_max_chars = resolve_snapshot_max_chars(max_chars=max_chars, mode=mode)
    if resolved_max_chars is not None and len(snapshot_text) > resolved_max_chars:
        snapshot_text = snapshot_text[:resolved_max_chars].rstrip() + "\n…"
        tab.snapshot_baseline = replace(diff_result.baseline, truncated=True)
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
    resolved_type: Literal["png", "jpeg"] = "jpeg" if image_type == "jpeg" else "png"
    target = resolve_ref(tab, element or ref)
    if target is None:
        image_bytes = await tab.page.screenshot(type=resolved_type, full_page=full_page)
        display_target: str | None = None
    elif target.needs_cdp_targeting:
        image_bytes = await cdp_screenshot(tab.page, target, image_type=resolved_type, warm_cdp=tab.cdp_session)
        display_target = target.display_target
    elif target.selector is None:
        msg = f"ref {target.ref!r} is not targetable (missing DOM node and CSS selector)"
        raise ValueError(msg)
    else:
        image_bytes = await tab.page.locator(target.selector).first.screenshot(type=resolved_type)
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
    return await tab.page.pdf()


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
    """Apply staged paths to a file input and retain staging until tab/session teardown."""
    try:
        if target is not None and target.needs_cdp_targeting:
            await cdp_set_input_files(tab.page, target, staged_paths, warm_cdp=tab.cdp_session)
        else:
            resolved_selector = target.selector if target is not None else selector
            if not resolved_selector:
                ref_label = target.ref if target is not None else selector
                msg = f"ref {ref_label!r} is not targetable (missing DOM node and CSS selector)"
                raise ValueError(msg)
            await tab.page.locator(resolved_selector).first.set_input_files(
                staged_paths,
                timeout=timeout_ms or DEFAULT_TIMEOUT_MS,
            )
    finally:
        if is_closing() or tab.page.is_closed():
            staging.cleanup()
        else:
            tab.upload_staging.append(staging)
            tab.upload_staged_bytes += staged_bytes


__all__ = [
    "DEFAULT_AI_SNAPSHOT_MAX_CHARS",
    "DEFAULT_SCREENSHOT_MAX_WIDTH",
    "DEFAULT_SNAPSHOT_LIMIT",
    "DEFAULT_TIMEOUT_MS",
    "MAX_CONSOLE_ENTRIES",
    "MAX_STAGED_UPLOAD_BYTES",
    "PLAYWRIGHT_INSTALL_COMMAND",
    "SNAPSHOT_JS",
    "VIEWPORT_HEIGHT",
    "VIEWPORT_WIDTH",
    "BrowserTabState",
    "PendingDialog",
    "ResolvedRef",
    "UploadSource",
    "append_console",
    "attach_staged_upload",
    "capture_pdf",
    "capture_screenshot",
    "capture_snapshot",
    "clean_str",
    "collect_console",
    "copy_within_limit",
    "downscale_screenshot",
    "friendly_playwright_browser_error_message",
    "give_chromium_a_short_tmpdir",
    "is_playwright_error",
    "playwright_error_types",
    "record_console",
    "record_page_error",
    "resolve_ref",
    "resolve_selector",
    "resolve_snapshot_max_chars",
    "stage_upload_files",
    "within_seconds",
]
