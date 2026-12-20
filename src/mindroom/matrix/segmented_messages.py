"""Split oversized text responses into complete Matrix message events.

Matrix has a hard per-event size limit.  A long response should therefore be
represented by several ordinary rich-text events instead of one truncated
preview plus a private sidecar.  The first event can still be an edit of the
streaming placeholder; subsequent events are thread replies.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

from mindroom.matrix.inline_media import copy_referenced_inline_media
from mindroom.matrix.large_messages import calculate_event_size, is_edit_message
from mindroom.matrix.message_builder import build_thread_relation, markdown_to_html
from mindroom.matrix.provenance import with_event_nonce
from mindroom.matrix_content_keys import (
    COMPACTIONS_CONTENT_KEY,
    EVENT_NONCE_KEY,
    INLINE_MEDIA_CONTENT_KEY,
    REASONING_CONTENT_KEY,
    REPLY_ID_CONTENT_KEY,
    RESOLVED_IN_TURN_KEY,
    STREAM_VISIBLE_BODY_KEY,
    TOOL_TRACE_CONTENT_KEY,
)
from mindroom.tool_system.events import (
    ToolTraceEntry,
    build_tool_trace_content,
    message_tool_trace,
    renumbered_tool_trace,
    strip_visible_tool_markers,
)

if TYPE_CHECKING:
    from collections.abc import Callable

# Budgets stay below the ``large_messages`` sidecar thresholds so every segment
# is sent as built. Encrypted budgets leave room for Megolm base64 expansion.
_SEGMENT_TARGET_PLAINTEXT_BYTES = 46_000
_SEGMENT_TARGET_EDIT_BYTES = 22_000
_SEGMENT_TARGET_ENCRYPTED_PLAINTEXT_BYTES = 30_000
_SEGMENT_TARGET_ENCRYPTED_EDIT_BYTES = 16_000
_SEGMENT_SHRINK_MARGIN = 0.9
# The first segment of a split reply says how many segments the reply has, so a receiver can answer them as one turn.
SEGMENT_COUNT_KEY = "io.mindroom.segment_count"
# Rebuilt per segment after sizing (the tool trace) or not part of the visible
# answer, so metadata can never split an answer or push it into a sidecar. A split
# reply keeps no reasoning, which would otherwise repeat on every segment.
_INTERNAL_STREAM_KEYS = frozenset({TOOL_TRACE_CONTENT_KEY, STREAM_VISIBLE_BODY_KEY, REASONING_CONTENT_KEY})
# Rebuilt per segment from the chunk it carries, or dropped as internal.
_SEGMENT_DROPPED_KEYS = _INTERNAL_STREAM_KEYS | {
    INLINE_MEDIA_CONTENT_KEY,
    "body",
    "format",
    "formatted_body",
    "m.new_content",
    "m.relates_to",
    "m.mentions",
}
_MENTION_PILL_PATTERN = re.compile(r'<a href="(?P<href>https://matrix\.to/#/[^"]+)">[^<]+</a>')
_CODE_REGION_PATTERN = re.compile(r"(<code\b[^>]*>.*?</code>)", re.DOTALL)
_FENCE_LINE_PATTERN = re.compile(r"[ \t]*((?:>[ \t]{0,3})*)(`{3,}|~{3,})(.*)")
_INLINE_MXC_IMAGE_PATTERN = re.compile(r"!\[(?:\\.|[^\]\\])*\]\(mxc://[^)\s]+\)")


def _user_id_boundary_pattern(user_ids: list[str]) -> re.Pattern[str]:
    """Match whole user IDs only, longest first, never inside a longer token.

    A bare substring test both attributes a prefix-overlapping ID (``@a:s`` inside
    ``@a:s2``) and matches inside URLs; the lookarounds restrict matches to
    positions the mention pipeline could have produced.
    """
    alternation = "|".join(re.escape(user_id) for user_id in sorted(user_ids, key=lambda uid: -len(uid)))
    return re.compile(r"(?<![\w@.:/=-])(?:" + alternation + r")(?![\w:/=-])")


@dataclass(frozen=True, slots=True)
class SegmentedMatrixContent:
    """The first event payload and the continuation event payloads."""

    first: dict[str, Any]
    continuations: tuple[dict[str, Any], ...]


def _source_content(content: dict[str, Any]) -> dict[str, Any] | None:
    if is_edit_message(content):
        replacement = content.get("m.new_content")
        return replacement if isinstance(replacement, dict) else None
    return content


def _mention_pills(source: Mapping[str, Any]) -> dict[str, str]:
    """Map each mentioned user ID to its pill anchor from the rendered source.

    The plain ``body`` carries only the bare user ID where a mention goes; the
    pill link exists solely in ``formatted_body``. Re-rendering one chunk from
    its body would silently drop the link, so the anchor is copied across.
    """
    formatted = source.get("formatted_body")
    if not isinstance(formatted, str):
        return {}
    pills: dict[str, str] = {}
    for match in _MENTION_PILL_PATTERN.finditer(formatted):
        target = match.group("href").removeprefix("https://matrix.to/#/")
        if target.startswith("@"):
            pills[target] = match.group(0)
    return pills


def _chunk_mentions(source: Mapping[str, Any], body: str) -> dict[str, Any] | None:
    """Return the mention metadata for just the mentions one chunk carries.

    ``m.mentions`` must travel with the event whose body carries the mention;
    leaving every mentioned user on the first segment both misattributes the
    mention and can notify a user whose name never visibly arrived. A room
    mention follows the same rule for the ``@room`` text.
    """
    mentions = source.get("m.mentions")
    if not isinstance(mentions, Mapping):
        return None
    chunk_mentions: dict[str, Any] = {}
    user_ids = mentions.get("user_ids")
    if isinstance(user_ids, list):
        candidates = [user_id for user_id in user_ids if isinstance(user_id, str)]
        if candidates:
            present = set(_user_id_boundary_pattern(candidates).findall(body))
            if present:
                chunk_mentions["user_ids"] = [user_id for user_id in candidates if user_id in present]
    if mentions.get("room") is True and "@room" in body:
        chunk_mentions["room"] = True
    return chunk_mentions or None


def _render_segment_html(source: Mapping[str, Any], body: str, *, enable_footnotes: bool = True) -> str:
    """Render one chunk, restoring mention pills its plain body cannot carry.

    Substitution is boundary-aware and skips code regions: a user ID appearing
    as literal text (code span, URL path) is content, not a mention.
    """
    formatted = markdown_to_html(body, enable_footnotes=enable_footnotes)
    pills = _mention_pills(source)
    if not pills:
        return formatted
    pattern = _user_id_boundary_pattern(list(pills))
    parts = _CODE_REGION_PATTERN.split(formatted)
    return "".join(
        part if part.startswith("<code") else pattern.sub(lambda match: pills[match.group(0)], part) for part in parts
    )


def _rich_text_content(
    source: Mapping[str, Any],
    body: str,
    *,
    relation: Mapping[str, Any] | None = None,
    enable_footnotes: bool = True,
) -> dict[str, Any]:
    """Build one normal rich-text content payload from one body chunk."""
    content = {key: value for key, value in source.items() if key not in _SEGMENT_DROPPED_KEYS}
    content.setdefault("msgtype", "m.text")
    content["body"] = body
    content["format"] = "org.matrix.custom.html"
    content["formatted_body"] = _render_segment_html(source, body, enable_footnotes=enable_footnotes)
    copy_referenced_inline_media(source, content)
    mentions = _chunk_mentions(source, body)
    if mentions is not None:
        content["m.mentions"] = mentions
    if relation is not None:
        content["m.relates_to"] = dict(relation)
    return content


def _edit_content_chunk(
    content: dict[str, Any],
    source: dict[str, Any],
    body: str,
    *,
    enable_footnotes: bool = True,
) -> dict[str, Any]:
    """Build the first edit event with one complete rich-text chunk.

    The outer envelope keeps the source edit's own ``m.mentions`` -- for an
    edit that is the revision delta, and re-deriving it from one chunk could
    re-notify recipients an earlier revision already mentioned. The resolved
    per-chunk set lives under ``m.new_content``.
    """
    replacement = _rich_text_content(source, body, enable_footnotes=enable_footnotes)
    edit = {key: value for key, value in content.items() if key not in _INTERNAL_STREAM_KEYS}
    edit["body"] = f"* {body}"
    edit["format"] = "org.matrix.custom.html"
    edit["formatted_body"] = replacement["formatted_body"]
    edit["m.new_content"] = replacement
    return edit


def _continuation_content(
    source: dict[str, Any],
    body: str,
    *,
    thread_id: str | None,
    reply_to_event_id: str | None,
    enable_footnotes: bool = True,
) -> dict[str, Any]:
    """Build a continuation that recovery cannot mistake for a fresh answer.

    Copying the source relation verbatim would repeat a genuine reply to the
    turn's source event, and replay recovery counts every such event as a
    visible response of the turn -- several for one segmented answer, which it
    refuses. Continuations therefore always take the thread-fallback form (or
    no relation outside threads), which recovery explicitly excludes.
    """
    relation = (
        build_thread_relation(thread_id, latest_thread_event_id=reply_to_event_id or thread_id) if thread_id else None
    )
    content = _rich_text_content(source, body, relation=relation, enable_footnotes=enable_footnotes)
    # Compactions and the original reply binding belong on the primary only.
    content.pop(COMPACTIONS_CONTENT_KEY, None)
    content.pop(REPLY_ID_CONTENT_KEY, None)
    # Continuations belong to an already-created reply and must not auto-reopen a resolved thread.
    content[RESOLVED_IN_TURN_KEY] = True
    return content


def _shrinking_trace_slices(entries: list[ToolTraceEntry]) -> tuple[list[ToolTraceEntry], ...]:
    """Return one segment's tool trace from fullest to leanest: all previews, inputs only, names only."""
    without_outputs = [replace(entry, result_preview=None, truncated=True) for entry in entries]
    names_only = [replace(entry, args_preview=None, result_preview=None, truncated=True) for entry in entries]
    return (entries, without_outputs, names_only)


def _with_tool_trace(
    chunk: str,
    trace: list[ToolTraceEntry],
    build: Callable[[str], dict[str, Any]],
    *,
    target_bytes: int,
    in_new_content: bool,
) -> dict[str, Any]:
    """Build one segment carrying only its own tool calls, trimmed to fit its budget.

    Clients resolve marker ``[n]`` against the trace of the same event, so the
    chunk's markers count from 1. The body alone already fits, and renumbering
    never lengthens it, so tool data can only shed previews, never split the answer.
    """
    renumbered, entries = renumbered_tool_trace(chunk, trace)
    segment = build(renumbered)
    holder = segment["m.new_content"] if in_new_content else segment
    for entries_slice in _shrinking_trace_slices(entries):
        holder.update(build_tool_trace_content(entries_slice) or {})
        if calculate_event_size(segment) <= target_bytes:
            return segment
        holder.pop(TOOL_TRACE_CONTENT_KEY, None)
    # Without a trace, readers cannot tell the markers from typed text, so they go too.
    return build(strip_visible_tool_markers(renumbered))


def first_segment_target_bytes(content: dict[str, Any], *, room_encrypted: bool) -> int:
    """Return the size above which the split strategy segments one payload."""
    return _segment_target_bytes(room_encrypted=room_encrypted, is_edit=is_edit_message(content))


def _segment_target_bytes(*, room_encrypted: bool, is_edit: bool) -> int:
    """Return a conservative per-event budget for one response segment."""
    budgets = {
        (False, False): _SEGMENT_TARGET_PLAINTEXT_BYTES,
        (False, True): _SEGMENT_TARGET_EDIT_BYTES,
        (True, False): _SEGMENT_TARGET_ENCRYPTED_PLAINTEXT_BYTES,
        (True, True): _SEGMENT_TARGET_ENCRYPTED_EDIT_BYTES,
    }
    return budgets[room_encrypted, is_edit]


def _preferred_boundary(text: str, start: int, end: int) -> int:
    """Prefer a paragraph or line boundary without making chunks too small."""
    minimum = start + max(1, (end - start) // 3)
    paragraph = text.rfind("\n\n", start + 1, end)
    if paragraph >= minimum and paragraph + 2 <= end:
        return paragraph + 2
    line = text.rfind("\n", start + 1, end)
    if line >= minimum and line + 1 <= end:
        return line + 1
    return end


def _unclosed_fence_start(text: str, start: int, end: int) -> int | None:
    """Return where an unclosed fenced code block opens inside text[start:end].

    Segments are rendered as standalone Markdown, so a cut inside a fence
    renders the remainder as plain text in one segment and a dangling opener
    in the other. Chunks always begin fence-balanced, so a single scan finds
    the offending opener. Per CommonMark a fence closes only on the same
    marker character, at least the opening length, and nothing but trailing
    whitespace, and a fence opened inside a block quote closes only at the
    same quote depth.
    """
    opener: tuple[int, str, int, int] | None = None
    pos = start
    while pos < end:
        line_end = text.find("\n", pos, end)
        line_end = end if line_end == -1 else line_end
        match = _FENCE_LINE_PATTERN.match(text[pos:line_end])
        if match:
            quote_depth = match.group(1).count(">")
            marker = match.group(2)
            if opener is None:
                opener = (quote_depth, marker[0], len(marker), pos)
            elif (
                quote_depth == opener[0]
                and marker[0] == opener[1]
                and len(marker) >= opener[2]
                and not match.group(3).strip()
            ):
                opener = None
        pos = line_end + 1
    return opener[3] if opener is not None else None


def _fitting_end(text: str, start: int, build: Callable[[str], dict[str, Any]], target_bytes: int) -> int | None:
    """Return the largest end whose built event fits, or None when one character does not.

    Rendering Markdown is the expensive step, so instead of bisecting the
    search shrinks the chunk in proportion to the measured overshoot; a chunk
    normally converges in one to three renders.
    """
    overhead = calculate_event_size(build(""))
    budget = target_bytes - overhead
    if budget <= 0:
        return None
    end = min(len(text), start + budget)
    while True:
        used = calculate_event_size(build(text[start:end])) - overhead
        if used <= budget:
            return end
        if end == start + 1:
            return None
        end = start + max(1, int((end - start) * budget / used * _SEGMENT_SHRINK_MARGIN))


def _back_up_past_inline_image(text: str, offset: int, end: int) -> int | None:
    """Keep any ``![alt](mxc://...)`` token straddling ``end`` intact, or return None if it starts at ``offset``."""
    for match in _INLINE_MXC_IMAGE_PATTERN.finditer(text, offset):
        if match.start() >= end:
            return end
        if match.end() > end:
            return None if match.start() == offset else match.start()
    return end


def _split_body(
    text: str,
    first_build: Callable[[str], dict[str, Any]],
    continuation_build: Callable[[str], dict[str, Any]],
    *,
    first_target: int,
    continuation_target: int,
    keep_inline_media_tokens: bool = False,
) -> list[str] | None:
    """Split text at fitting Markdown boundaries while retaining every character."""
    chunks: list[str] = []
    offset = 0
    while offset < len(text):
        build, target = (first_build, first_target) if offset == 0 else (continuation_build, continuation_target)
        end = _fitting_end(text, offset, build, target)
        if end is None:
            return None
        if end < len(text):
            end = _preferred_boundary(text, offset, end)
            if keep_inline_media_tokens:
                adjusted = _back_up_past_inline_image(text, offset, end)
                if adjusted is None:
                    return None
                end = adjusted
        fence_start = _unclosed_fence_start(text, offset, end)
        if fence_start is not None:
            if fence_start == offset:
                # One fence spans the whole remaining budget; no cut can keep
                # every segment self-contained, so the sidecar keeps it intact.
                return None
            end = fence_start
        chunks.append(text[offset:end])
        offset = end
    return chunks or None


def _count_segments(first: dict[str, Any], visible_first: dict[str, Any], count: int, target_bytes: int) -> None:
    """Tell receivers how many segments the reply has, on its first segment's visible content, where the count fits.

    A first segment the count would push over its budget goes without it, and receivers answer it as it comes.
    """
    visible_first[SEGMENT_COUNT_KEY] = count
    if calculate_event_size(first) > target_bytes:
        del visible_first[SEGMENT_COUNT_KEY]


def _segment_builders(
    content: dict[str, Any],
    source: dict[str, Any],
    *,
    is_edit: bool,
    continuation_thread_id: str | None,
    continuation_reply_to_event_id: str | None,
    enable_footnotes: bool,
) -> tuple[Callable[[str], dict[str, Any]], Callable[[str], dict[str, Any]]]:
    """Return ``(first_build, continuation_build)`` callables for one segmentation pass."""

    def first_build(chunk: str) -> dict[str, Any]:
        if is_edit:
            return _edit_content_chunk(content, source, chunk, enable_footnotes=enable_footnotes)
        return _rich_text_content(
            source,
            chunk,
            relation=source.get("m.relates_to"),
            enable_footnotes=enable_footnotes,
        )

    def continuation_build(chunk: str) -> dict[str, Any]:
        continuation = _continuation_content(
            source,
            chunk,
            thread_id=continuation_thread_id,
            reply_to_event_id=continuation_reply_to_event_id,
            enable_footnotes=enable_footnotes,
        )
        if EVENT_NONCE_KEY in content:
            continuation[EVENT_NONCE_KEY] = content[EVENT_NONCE_KEY]  # Reserve the final nonce size.
        return continuation

    return first_build, continuation_build


def segment_matrix_content(
    content: dict[str, Any],
    *,
    room_encrypted: bool,
    continuation_thread_id: str | None = None,
    continuation_reply_to_event_id: str | None = None,
) -> SegmentedMatrixContent | None:
    """Return lossless rich-text payloads when one event is too large.

    The first segment is sized against the edit budget when the source is an
    edit; continuations are plain messages and use the larger plain budget.
    Internal streaming metadata that is not needed by the visible answer is
    omitted before sizing, so metadata alone cannot force a Markdown response
    into a sidecar. A ``None`` result means the payload is not a plain text
    response, its fixed metadata alone is too large, or a code fence cannot be
    kept whole; the caller uses the sidecar fallback in those cases.
    """
    source = _source_content(content)
    if source is None or not isinstance(source.get("body"), str):
        return None

    is_edit = is_edit_message(content)
    first_target = _segment_target_bytes(room_encrypted=room_encrypted, is_edit=is_edit)
    if calculate_event_size(content) <= first_target:
        return None
    continuation_target = _segment_target_bytes(room_encrypted=room_encrypted, is_edit=False)

    first_build, continuation_build = _segment_builders(
        content,
        source,
        is_edit=is_edit,
        continuation_thread_id=continuation_thread_id,
        continuation_reply_to_event_id=continuation_reply_to_event_id,
        enable_footnotes=True,
    )
    keep_inline_media_tokens = INLINE_MEDIA_CONTENT_KEY in source
    chunks = _split_body(
        source["body"],
        first_build,
        continuation_build,
        first_target=first_target,
        continuation_target=continuation_target,
        keep_inline_media_tokens=keep_inline_media_tokens,
    )
    if chunks is not None and len(chunks) > 1 and "[^" in source["body"]:
        # Splitting across events can separate `[^1]` from `[^1]: ...`, which would make footnote_plugin drop
        # unreferenced definitions; re-split and render without footnotes so sizing matches what is sent.
        first_build, continuation_build = _segment_builders(
            content,
            source,
            is_edit=is_edit,
            continuation_thread_id=continuation_thread_id,
            continuation_reply_to_event_id=continuation_reply_to_event_id,
            enable_footnotes=False,
        )
        chunks = _split_body(
            source["body"],
            first_build,
            continuation_build,
            first_target=first_target,
            continuation_target=continuation_target,
            keep_inline_media_tokens=keep_inline_media_tokens,
        )
    if chunks is None:
        return None
    trace = message_tool_trace(source)
    if trace:
        first = _with_tool_trace(
            chunks[0],
            trace,
            first_build,
            target_bytes=first_target,
            in_new_content=is_edit,
        )
        continuations = tuple(
            _with_tool_trace(
                chunk,
                trace,
                continuation_build,
                target_bytes=continuation_target,
                in_new_content=False,
            )
            for chunk in chunks[1:]
        )
    else:
        first = first_build(chunks[0])
        continuations = tuple(continuation_build(chunk) for chunk in chunks[1:])
    if calculate_event_size(first) > first_target or any(
        calculate_event_size(candidate) > continuation_target for candidate in continuations
    ):
        return None
    if continuations:
        _count_segments(first, first["m.new_content"] if is_edit else first, 1 + len(continuations), first_target)
    continuations = tuple(with_event_nonce(chunk, room_encrypted=EVENT_NONCE_KEY in content) for chunk in continuations)
    return SegmentedMatrixContent(first=first, continuations=continuations)


__all__ = [
    "SEGMENT_COUNT_KEY",
    "SegmentedMatrixContent",
    "first_segment_target_bytes",
    "segment_matrix_content",
]
