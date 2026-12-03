"""macOS NSPasteboard rich-text paste helper with Markdown-to-HTML conversion and clipboard save/restore."""

from __future__ import annotations

import html
import re
import time
from contextlib import suppress
from typing import TYPE_CHECKING, Any

from mindroom.desktop.input import PASTE_FORMATS

# PyObjC AppKit/Foundation exposes dynamic runtime symbols.
# ruff: noqa: ANN401

if TYPE_CHECKING:
    from collections.abc import Callable

DEFAULT_RESTORE_DELAY_SECONDS = 0.15
_SKIP_RESTORE_PASTEBOARD_TYPES = frozenset(
    {"org.nspasteboard.ConcealedType", "org.nspasteboard.TransientType"},
)
_SAFE_LINK_SCHEMES = ("http://", "https://", "mailto:")
_INLINE_CODE_RE = re.compile(r"`([^`\n]+)`")
_LINK_RE = re.compile(r"\[([^\]]+)\]\(([^)\s]+)\)")
_BOLD_RE = re.compile(r"\*\*(.+?)\*\*|__(.+?)__")
_ITALIC_RE = re.compile(r"(?<!\*)\*(?!\s)(.+?)(?<!\s)\*(?!\*)|(?<!\w)_(?!\s)(.+?)(?<!\s)_(?!\w)")
_STRIKE_RE = re.compile(r"~~(.+?)~~")
_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
_UNORDERED_RE = re.compile(r"^\s*[-*+]\s+(.+)$")
_ORDERED_RE = re.compile(r"^\s*\d+\.\s+(.+)$")
_SCRIPT_STYLE_RE = re.compile(r"<(script|style)\b[^>]*>.*?</\1>", re.IGNORECASE | re.DOTALL)
_BLOCK_BREAK_RE = re.compile(r"<br\s*/?>|</(?:p|div|li|h[1-6]|blockquote|pre|tr)>", re.IGNORECASE)
_HTML_TAG_RE = re.compile(r"<[^>]+>")


class ClipboardChangedError(RuntimeError):
    """A new clipboard owner was detected before or during paste delivery."""

    def __init__(self, message: str, *, input_sent: bool = False) -> None:
        super().__init__(message)
        self.input_sent = input_sent


def _render_inline_markdown(raw_text: str) -> str:
    """Convert inline Markdown spans to safe HTML with all untrusted characters escaped."""
    code_tokens: list[str] = []

    def _stash_code(match: re.Match[str]) -> str:
        token = f"\x00CODE{len(code_tokens)}\x00"
        code_tokens.append(f"<code>{html.escape(match.group(1))}</code>")
        return token

    working = _INLINE_CODE_RE.sub(_stash_code, raw_text)
    escaped = html.escape(working)

    def _replace_link(match: re.Match[str]) -> str:
        label = match.group(1)
        url = html.unescape(match.group(2))
        if any(url.lower().startswith(scheme) for scheme in _SAFE_LINK_SCHEMES):
            safe_url = html.escape(url, quote=True)
            return f'<a href="{safe_url}">{label}</a>'
        return label

    escaped = _LINK_RE.sub(_replace_link, escaped)
    escaped = _BOLD_RE.sub(lambda m: f"<strong>{m.group(1) or m.group(2)}</strong>", escaped)
    escaped = _STRIKE_RE.sub(lambda m: f"<del>{m.group(1)}</del>", escaped)
    escaped = _ITALIC_RE.sub(lambda m: f"<em>{m.group(1) or m.group(2)}</em>", escaped)
    for index, rendered_code in enumerate(code_tokens):
        escaped = escaped.replace(f"\x00CODE{index}\x00", rendered_code)
    return escaped


def _consume_fenced_code(lines: list[str], index: int) -> tuple[str, int]:
    index += 1
    code_lines: list[str] = []
    while index < len(lines) and not lines[index].strip().startswith("```"):
        code_lines.append(lines[index])
        index += 1
    if index < len(lines):
        index += 1
    return f"<pre><code>{html.escape(chr(10).join(code_lines))}</code></pre>", index


def _consume_blockquote(lines: list[str], index: int) -> tuple[str, int]:
    quote_lines: list[str] = []
    while index < len(lines) and lines[index].strip().startswith(">"):
        quote_lines.append(lines[index].strip().lstrip(">").strip())
        index += 1
    rendered = "<br>".join(_render_inline_markdown(item) for item in quote_lines)
    return f"<blockquote><p>{rendered}</p></blockquote>", index


def _consume_list(lines: list[str], index: int, pattern: re.Pattern[str], tag: str) -> tuple[str, int]:
    items: list[str] = []
    while index < len(lines) and (match := pattern.match(lines[index])):
        items.append(f"<li>{_render_inline_markdown(match.group(1).strip())}</li>")
        index += 1
    return f"<{tag}>{''.join(items)}</{tag}>", index


def _is_block_boundary(line: str) -> bool:
    stripped = line.strip()
    return (
        not stripped
        or stripped.startswith(("```", ">"))
        or bool(_HEADING_RE.match(stripped))
        or bool(_UNORDERED_RE.match(line))
        or bool(_ORDERED_RE.match(line))
    )


def _consume_paragraph(lines: list[str], index: int) -> tuple[str, int]:
    paragraph_lines: list[str] = []
    while index < len(lines) and not _is_block_boundary(lines[index]):
        paragraph_lines.append(lines[index])
        index += 1
    rendered = "<br>".join(_render_inline_markdown(item) for item in paragraph_lines)
    return f"<p>{rendered}</p>", index


def markdown_to_html(markdown_text: str) -> str:
    """Convert lightweight Markdown text into clean, safe HTML suitable for macOS rich paste."""
    lines = markdown_text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    blocks: list[str] = []
    index = 0
    while index < len(lines):
        line = lines[index]
        stripped = line.strip()
        if not stripped:
            index += 1
            continue
        if stripped.startswith("```"):
            block, index = _consume_fenced_code(lines, index)
        elif heading_match := _HEADING_RE.match(stripped):
            level = len(heading_match.group(1))
            block = f"<h{level}>{_render_inline_markdown(heading_match.group(2))}</h{level}>"
            index += 1
        elif stripped.startswith(">"):
            block, index = _consume_blockquote(lines, index)
        elif _UNORDERED_RE.match(line):
            block, index = _consume_list(lines, index, _UNORDERED_RE, "ul")
        elif _ORDERED_RE.match(line):
            block, index = _consume_list(lines, index, _ORDERED_RE, "ol")
        else:
            block, index = _consume_paragraph(lines, index)
        blocks.append(block)
    return "".join(blocks)


def html_to_plain_text(html_text: str) -> str:
    """Derive a clean plain-text fallback from HTML markup for text-only paste targets."""
    without_scripts = _SCRIPT_STYLE_RE.sub("", html_text)
    with_breaks = _BLOCK_BREAK_RE.sub("\n", without_scripts)
    stripped = _HTML_TAG_RE.sub("", with_breaks)
    unescaped = html.unescape(stripped)
    lines = [line.rstrip() for line in unescaped.replace("\r\n", "\n").split("\n")]
    return "\n".join(lines).strip()


def _snapshot_pasteboard(pasteboard: Any) -> list[list[tuple[str, bytes]]]:
    """Copy non-concealed, non-transient ``NSPasteboardItem`` representations into owned Python bytes."""
    board_types_getter = getattr(pasteboard, "types", None)
    if callable(board_types_getter) and any(
        str(pb_type) in _SKIP_RESTORE_PASTEBOARD_TYPES for pb_type in (board_types_getter() or ())
    ):
        return []
    saved_items: list[list[tuple[str, bytes]]] = []
    raw_items = pasteboard.pasteboardItems() or ()
    for item in raw_items:
        raw_types = list(item.types() or ())
        if any(str(pb_type) in _SKIP_RESTORE_PASTEBOARD_TYPES for pb_type in raw_types):
            continue
        entries: list[tuple[str, bytes]] = []
        for pb_type in raw_types:
            with suppress(Exception):
                data = item.dataForType_(pb_type)
                if data is not None:
                    entries.append((str(pb_type), bytes(data)))
        if entries:
            saved_items.append(entries)
    return saved_items


def _write_paste_payload(
    appkit: Any,
    pasteboard: Any,
    *,
    plain_text: str,
    html_text: str | None,
) -> None:
    string_type = getattr(appkit, "NSPasteboardTypeString", "public.utf8-plain-text")
    html_type = getattr(appkit, "NSPasteboardTypeHTML", "public.html")
    html_data = None if html_text is None else _ns_data(appkit, f'<meta charset="utf-8">{html_text}'.encode())
    pasteboard.clearContents()
    item_cls = getattr(appkit, "NSPasteboardItem", None)
    write_objects = getattr(pasteboard, "writeObjects_", None)
    if item_cls is not None and callable(write_objects):
        item = item_cls.alloc().init()
        if html_data is not None:
            # Publish HTML as data, ahead of the string fallback for consumers that choose in pasteboard order.
            item.setData_forType_(html_data, html_type)
        item.setString_forType_(plain_text, string_type)
        write_objects([item])
        return
    if html_data is not None:
        pasteboard.setData_forType_(html_data, html_type)
    pasteboard.setString_forType_(plain_text, string_type)


def _ns_data(appkit: Any, raw_bytes: bytes) -> object:
    ns_data_cls = getattr(appkit, "NSData", None)
    if ns_data_cls is None:
        try:
            import Foundation  # noqa: PLC0415

            ns_data_cls = getattr(Foundation, "NSData", None)
        except ImportError:
            ns_data_cls = None
    if ns_data_cls is not None:
        return ns_data_cls.dataWithBytes_length_(raw_bytes, len(raw_bytes))
    return raw_bytes


def _restore_pasteboard(appkit: Any, pasteboard: Any, saved_items: list[list[tuple[str, bytes]]]) -> None:
    pasteboard.clearContents()
    if not saved_items:
        return
    item_cls = getattr(appkit, "NSPasteboardItem", None)
    write_objects = getattr(pasteboard, "writeObjects_", None)
    if item_cls is not None and callable(write_objects):
        restored: list[object] = []
        for entries in saved_items:
            item = item_cls.alloc().init()
            for pb_type, raw_bytes in entries:
                item.setData_forType_(_ns_data(appkit, raw_bytes), pb_type)
            restored.append(item)
        write_objects(restored)
        return
    for pb_type, raw_bytes in saved_items[0]:
        pasteboard.setData_forType_(_ns_data(appkit, raw_bytes), pb_type)


def _paste_payload(text: str, fmt: str) -> tuple[str, str | None]:
    if fmt == "md":
        return text, markdown_to_html(text)
    if fmt == "html":
        return html_to_plain_text(text) or text, text
    return text, None


def paste_with_clipboard(
    *,
    text: str,
    fmt: str = "text",
    before_paste: Callable[[], None] | None = None,
    send_paste: Callable[[Callable[[], None]], None],
    restore_delay_seconds: float = DEFAULT_RESTORE_DELAY_SECONDS,
) -> None:
    """Write ``text`` (plain, Markdown->HTML, or HTML) to ``NSPasteboard``, paste, and restore safely."""
    if fmt not in PASTE_FORMATS:
        msg = "paste format must be text, md, or html."
        raise ValueError(msg)
    if not text:
        msg = "paste text must be non-empty."
        raise ValueError(msg)

    import AppKit  # noqa: PLC0415

    plain_text, html_text = _paste_payload(text, fmt)
    pasteboard = AppKit.NSPasteboard.generalPasteboard()  # ty: ignore[missing-attribute]
    initial_change_count = int(pasteboard.changeCount())
    saved_items = _snapshot_pasteboard(pasteboard)
    if int(pasteboard.changeCount()) != initial_change_count:
        msg = "The clipboard changed while preparing paste; nothing was pasted."
        raise ClipboardChangedError(msg)

    written_change_count: int | None = None
    paste_sent = False

    def check_clipboard() -> None:
        if int(pasteboard.changeCount()) != written_change_count:
            msg = "The clipboard changed before delivery; nothing was pasted."
            raise ClipboardChangedError(msg)

    try:
        _write_paste_payload(AppKit, pasteboard, plain_text=plain_text, html_text=html_text)
        written_change_count = int(pasteboard.changeCount())
        if before_paste is not None:
            before_paste()
        check_clipboard()
        send_paste(check_clipboard)
        paste_sent = True
    finally:
        if paste_sent and restore_delay_seconds > 0:
            time.sleep(restore_delay_seconds)
        current_change_count = int(pasteboard.changeCount())
        clipboard_modified = current_change_count != initial_change_count
        if clipboard_modified and (written_change_count is None or current_change_count == written_change_count):
            _restore_pasteboard(AppKit, pasteboard, saved_items)
    if current_change_count != written_change_count:
        msg = "The clipboard changed during paste; the outcome is unknown."
        raise ClipboardChangedError(msg, input_sent=True)


__all__ = [
    "DEFAULT_RESTORE_DELAY_SECONDS",
    "ClipboardChangedError",
    "html_to_plain_text",
    "markdown_to_html",
    "paste_with_clipboard",
]
