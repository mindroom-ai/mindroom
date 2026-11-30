"""Shared Playwright snapshot, screenshot, console, PDF, upload staging, and error helpers."""

from __future__ import annotations

import asyncio
import io
import os
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, BinaryIO, Protocol

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Mapping, Sequence
    from contextlib import AbstractContextManager
    from tempfile import TemporaryDirectory

    from playwright.async_api import ConsoleMessage, Dialog, Page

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

SNAPSHOT_JS = """
({ selector, limit, depth, interactiveOnly }) => {
  const root = selector ? document.querySelector(selector) : (document.body || document.documentElement);
  if (!root) return [];

  const maxItems = Math.max(1, Number.isFinite(limit) ? Number(limit) : 200);
  const maxDepth = Math.max(1, Number.isFinite(depth) ? Number(depth) : 12);

  const isVisible = (el) => {
    if (!(el instanceof HTMLElement)) return false;
    const style = window.getComputedStyle(el);
    if (style.display === "none" || style.visibility === "hidden" || style.opacity === "0") return false;
    const rect = el.getBoundingClientRect();
    return rect.width > 0 && rect.height > 0;
  };

  const isInteractive = (el) => {
    const tag = el.tagName.toLowerCase();
    if (["a", "button", "input", "select", "textarea", "summary", "option", "label"].includes(tag)) return true;
    if (el.hasAttribute("contenteditable")) return true;
    if (el.hasAttribute("onclick")) return true;
    const role = (el.getAttribute("role") || "").trim();
    return role.length > 0;
  };

  const inferRole = (el) => {
    const explicit = (el.getAttribute("role") || "").trim();
    if (explicit) return explicit;
    const tag = el.tagName.toLowerCase();
    if (tag === "a") return "link";
    if (tag === "button") return "button";
    if (tag === "input") return "input";
    if (tag === "select") return "select";
    if (tag === "textarea") return "textbox";
    return "";
  };

  const selectorFor = (el) => {
    if (el.id) return `#${CSS.escape(el.id)}`;
    const parts = [];
    let node = el;
    let safety = 0;
    while (node && node.nodeType === Node.ELEMENT_NODE && safety < 12) {
      let part = node.tagName.toLowerCase();
      const parent = node.parentElement;
      if (parent) {
        const siblings = Array.from(parent.children).filter((sib) => sib.tagName === node.tagName);
        if (siblings.length > 1) {
          const idx = siblings.indexOf(node) + 1;
          part += `:nth-of-type(${idx})`;
        }
      }
      parts.unshift(part);
      if (node.id) {
        parts[0] = `#${CSS.escape(node.id)}`;
        break;
      }
      node = parent;
      safety += 1;
    }
    return parts.join(" > ");
  };

  const depthFromRoot = (el) => {
    let d = 0;
    let node = el;
    while (node && node !== root) {
      d += 1;
      node = node.parentElement;
      if (d > 200) break;
    }
    return d;
  };

  const candidates = [root, ...root.querySelectorAll("*")];
  const rows = [];
  for (const el of candidates) {
    if (!(el instanceof HTMLElement)) continue;
    if (!isVisible(el)) continue;
    if (depthFromRoot(el) > maxDepth) continue;
    if (interactiveOnly && !isInteractive(el)) continue;
    const text = (
      el.getAttribute("aria-label") ||
      el.getAttribute("alt") ||
      el.getAttribute("title") ||
      el.innerText ||
      el.textContent ||
      el.getAttribute("value") ||
      ""
    ).replace(/\\s+/g, " ").trim();
    rows.push({
      selector: selectorFor(el),
      role: inferRole(el),
      name: text.slice(0, 140),
      tag: el.tagName.toLowerCase(),
      type: (el.getAttribute("type") || "").trim(),
    });
    if (rows.length >= maxItems) break;
  }
  return rows;
}
"""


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
    pending_dialog: PendingDialog | None = None
    console: list[dict[str, Any]] = field(default_factory=list)
    upload_staging: list[TemporaryDirectory[str]] = field(default_factory=list)
    upload_staged_bytes: int = 0
    dialog_listener_attached: bool = False
    _armed_dialog_handler: Callable[[Dialog], Any] | None = field(default=None, repr=False, compare=False)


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


def resolve_selector(tab: BrowserTabState, ref_or_selector: str | None) -> str | None:
    """Resolve a snapshot ref (e.g. 'e1') or fall back to a raw CSS selector."""
    if ref_or_selector is None:
        return None
    return tab.refs.get(ref_or_selector, ref_or_selector)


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
) -> dict[str, Any]:
    """Capture a model-friendly snapshot and refresh ``tab.refs``."""
    fmt = "aria" if snapshot_format == "aria" else "ai"
    resolved_limit = limit if limit is not None and limit > 0 else DEFAULT_SNAPSHOT_LIMIT
    resolved_depth = depth if depth is not None and depth > 0 else 12
    interactive_only = interactive if interactive is not None else True
    rows = await tab.page.evaluate(
        SNAPSHOT_JS,
        {
            "depth": resolved_depth,
            "interactiveOnly": interactive_only,
            "limit": resolved_limit,
            "selector": selector,
        },
    )
    if not isinstance(rows, list):
        rows = []

    ref_entries: list[dict[str, Any]] = []
    tab.refs = {}
    for index, row in enumerate(rows, start=1):
        if not isinstance(row, dict):
            continue
        selector_value = clean_str(row.get("selector"))
        if selector_value is None:
            continue
        ref_id = f"e{index}"
        tab.refs[ref_id] = selector_value
        ref_entries.append(
            {
                "name": clean_str(row.get("name")) or "",
                "ref": ref_id,
                "role": clean_str(row.get("role")) or "",
                "selector": selector_value,
                "tag": clean_str(row.get("tag")) or "",
                "type": clean_str(row.get("type")) or "",
            },
        )

    title = await tab.page.title()
    payload: dict[str, Any] = {
        "action": "snapshot",
        "count": len(ref_entries),
        "format": fmt,
        "interactive": interactive_only,
        "refs": refs_mode or "role",
        "status": "ok",
        "targetId": tab.target_id,
        "title": title,
        "url": tab.page.url,
    }
    if fmt == "aria":
        return {**payload, "elements": ref_entries}

    lines: list[str] = [f"URL: {tab.page.url}", f"Title: {title}", "Elements:"]
    for entry in ref_entries:
        role_or_tag = entry["role"] or entry["tag"] or "element"
        name = entry["name"]
        base = f"[{entry['ref']}] {role_or_tag}"
        lines.append(f"{base}: {name}" if name else base)
    snapshot_text = "\n".join(lines if not compact else lines[:2] + lines[3:])
    resolved_max_chars = resolve_snapshot_max_chars(max_chars=max_chars, mode=mode)
    if resolved_max_chars is not None and len(snapshot_text) > resolved_max_chars:
        snapshot_text = snapshot_text[:resolved_max_chars].rstrip() + "\n…"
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
    resolved_type = "jpeg" if image_type == "jpeg" else "png"
    selector = resolve_selector(tab, element or ref)
    if selector is None:
        image_bytes = await tab.page.screenshot(type=resolved_type, full_page=full_page)
    else:
        image_bytes = await tab.page.locator(selector).first.screenshot(type=resolved_type)
    if max_width is not None:
        image_bytes = await asyncio.to_thread(
            downscale_screenshot,
            image_bytes,
            image_type=resolved_type,
            max_width=max_width,
            full_page=full_page,
        )
    return image_bytes, resolved_type, selector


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
) -> None:
    """Apply staged paths to a file input and retain staging until tab/session teardown."""
    locator = tab.page.locator(selector).first
    try:
        await locator.set_input_files(staged_paths, timeout=timeout_ms or DEFAULT_TIMEOUT_MS)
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
    "resolve_selector",
    "resolve_snapshot_max_chars",
    "stage_upload_files",
    "within_seconds",
]
