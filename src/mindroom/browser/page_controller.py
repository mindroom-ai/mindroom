"""Shared Playwright Page/tab-registry, snapshot, act, dialog, and upload controller."""

from __future__ import annotations

import asyncio
import os
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, BinaryIO, Protocol
from uuid import uuid4

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Collection, Mapping, Sequence
    from tempfile import TemporaryDirectory

    from playwright.async_api import ConsoleMessage, Dialog, Download, Page

DEFAULT_SNAPSHOT_LIMIT = 200
DEFAULT_AI_SNAPSHOT_MAX_CHARS = 12_000
DEFAULT_TIMEOUT_MS = 30_000
# A page whose script never yields cannot even give its title, so a tab listing waits only this long for each tab.
TAB_TITLE_TIMEOUT_SECONDS = 2.0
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

    def open(self) -> BinaryIO:
        """Open the authorized regular file descriptor for reading."""
        ...


@dataclass(frozen=True, slots=True)
class PendingDialog:
    """How a tab answers its next dialog."""

    accept: bool
    prompt_text: str | None


_BACKGROUND_DIALOG_TASKS: set[asyncio.Task[None]] = set()


def _spawn_dialog_task(tab: BrowserTabState, dialog: Dialog) -> None:
    task = asyncio.create_task(handle_dialog(tab, dialog))
    _BACKGROUND_DIALOG_TASKS.add(task)
    task.add_done_callback(_BACKGROUND_DIALOG_TASKS.discard)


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
    ) -> str:
        """Register one page with an immutable target ID, returning the existing ID if already tracked."""
        return register_tab(
            self,
            page,
            on_download=on_download,
            fallback_active_on_close=self.fallback_active_on_close,
            attach_dialog_handler=attach_dialog_handler,
            retired_target_ids=self.retired_target_ids,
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


def clean_str(value: object) -> str | None:
    """Normalize a value to a stripped non-empty string."""
    if not isinstance(value, str):
        return None
    cleaned = value.strip()
    return cleaned or None


def give_chromium_a_short_tmpdir(launch_kwargs: dict[str, Any]) -> None:
    """Point Chromium at ``/tmp`` when its singleton socket would not fit under the inherited TMPDIR."""
    env: Mapping[str, str] = launch_kwargs.get("env", os.environ)
    tmpdir = env.get("TMPDIR")
    if tmpdir and len(os.fsencode(tmpdir + _CHROMIUM_SINGLETON_SOCKET_SUFFIX)) > _UNIX_SOCKET_PATH_MAX_BYTES:
        launch_kwargs["env"] = {**env, "TMPDIR": "/tmp"}  # noqa: S108


async def within_seconds[T](seconds: float, call: Awaitable[T]) -> T:
    """Await a browser call, stopping it with ``TimeoutError`` once ``seconds`` pass.

    The call runs in its own task, because Playwright drops a request it waits on only when the task that sent it ends
    cancelled; a limit on the caller's own task turns that cancellation into ``TimeoutError``, which leaves the request
    to fail later with an error nobody reads.
    """
    return await asyncio.wait_for(asyncio.ensure_future(call), seconds)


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


def friendly_playwright_browser_error_message(exc: Exception) -> str | None:
    """Translate Playwright's install banner into MindRoom-specific guidance."""
    raw_message = str(exc)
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
) -> str:
    """Register one page with an immutable collision-safe target ID, returning the existing ID if already tracked."""
    for tab in state.tabs.values():
        if tab.page is page:
            if attach_dialog_handler and not tab.dialog_listener_attached:
                attach_dialog_listener(tab)
            return tab.target_id
    target_id = _next_target_id(state.tabs, retired_target_ids)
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


def resolve_selector(tab: BrowserTabState, ref_or_selector: str | None) -> str | None:
    """Resolve a snapshot ref (e.g. 'e1') or fall back to a raw CSS selector."""
    if ref_or_selector is None:
        return None
    return tab.refs.get(ref_or_selector, ref_or_selector)


def record_console(tab: BrowserTabState, message: ConsoleMessage) -> None:
    """Record one Playwright console message onto its tab."""
    entry = {
        "level": message.type,
        "location": message.location,
        "text": message.text,
    }
    append_console(tab, entry)


def record_page_error(tab: BrowserTabState, error: Exception) -> None:
    """Record an uncaught page error onto its tab's console log."""
    name = getattr(error, "name", None) or "Error"
    message = getattr(error, "message", None) or str(error)
    append_console(
        tab,
        {"level": "error", "text": f"Uncaught {name}: {message}"},
    )


def append_console(tab: BrowserTabState, entry: dict[str, Any]) -> None:
    """Append a bounded console entry to one tab."""
    tab.console.append(entry)
    if len(tab.console) > MAX_CONSOLE_ENTRIES:
        del tab.console[:-MAX_CONSOLE_ENTRIES]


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


async def capture_screenshot(
    tab: BrowserTabState,
    *,
    full_page: bool = False,
    ref: str | None = None,
    element: str | None = None,
    image_type: str | None = None,
) -> tuple[bytes, str, str | None]:
    """Capture a viewport, full-page, or element screenshot from one bound tab."""
    resolved_type = "jpeg" if image_type == "jpeg" else "png"
    selector = resolve_selector(tab, element or ref)
    if selector is None:
        image_bytes = await tab.page.screenshot(type=resolved_type, full_page=full_page)
    else:
        image_bytes = await tab.page.locator(selector).first.screenshot(type=resolved_type)
    return image_bytes, resolved_type, selector


async def navigate_tab(
    tab: BrowserTabState,
    target_url: str,
    *,
    timeout_ms: int = DEFAULT_TIMEOUT_MS,
) -> tuple[str, str]:
    """Navigate one bound tab and return its ``(title, url)``."""
    await goto_page(tab.page, target_url, timeout_ms=timeout_ms)
    return await tab.page.title(), tab.page.url


async def capture_pdf(tab: BrowserTabState) -> bytes:
    """Render one bound tab as PDF bytes."""
    return await tab.page.pdf()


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
        # Open the canonical file relative to the root that authorized it, without following links.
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
        # Chromium reads selected paths lazily, including during a later form submit, and a selection that
        # failed or was stopped may already hold them, so keep snapshots until tab/profile teardown.
        if is_closing() or tab.page.is_closed():
            staging.cleanup()
        else:
            tab.upload_staging.append(staging)
            tab.upload_staged_bytes += staged_bytes


__all__ = [
    "ACT_REQUEST_KINDS",
    "DEFAULT_AI_SNAPSHOT_MAX_CHARS",
    "DEFAULT_SNAPSHOT_LIMIT",
    "DEFAULT_TIMEOUT_MS",
    "MAX_CONSOLE_ENTRIES",
    "MAX_STAGED_UPLOAD_BYTES",
    "PLAYWRIGHT_INSTALL_COMMAND",
    "SNAPSHOT_JS",
    "TAB_TITLE_TIMEOUT_SECONDS",
    "VIEWPORT_HEIGHT",
    "VIEWPORT_WIDTH",
    "BrowserTabRegistry",
    "BrowserTabState",
    "PendingDialog",
    "TabRegistryState",
    "UploadSource",
    "append_console",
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
    "playwright_error_types",
    "record_console",
    "record_page_error",
    "register_tab",
    "remove_tab",
    "resolve_selector",
    "resolve_snapshot_max_chars",
    "stage_upload_files",
    "tab_title",
    "validate_act_request",
    "within_seconds",
]
