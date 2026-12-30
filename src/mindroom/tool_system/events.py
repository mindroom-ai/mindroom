"""Reply stream events, presentation state, and tool trace formatting."""

from __future__ import annotations

import json
import re
import time
from copy import deepcopy
from dataclasses import dataclass, field, replace
from functools import lru_cache
from typing import TYPE_CHECKING, Any, Literal, cast

from mindroom.constants import (
    DEFAULT_TOOL_TRACE_PREVIEW_LIMITS,
    MAX_TOOL_TRACE_PREVIEW_CHARS,
    REDACTION_MAX_TEXT_INPUT_CHARS,
    ToolTracePreviewLimits,
)
from mindroom.llm.events import RunFinished, ToolCompleted, ToolProgress, ToolStarted
from mindroom.llm.provider import ReasoningDelta, ReasoningReset, TextDelta
from mindroom.logging_config import get_logger
from mindroom.matrix_content_keys import (
    DURABLE_DELIVERY_ID_KEY,
    NONTERMINAL_STREAM_STATUSES,
    STREAM_STATUS_KEY,
    STREAM_VISIBLE_BODY_KEY,
    TOOL_TRACE_CONTENT_KEY,
    is_no_reply_prefix,
    is_standalone_no_reply,
)
from mindroom.redaction import REDACTION_FAILED, redact_sensitive_data, redact_sensitive_text
from mindroom.tool_jobs.wait_note import strip_work_job_wait_note

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Mapping, Sequence

    from mindroom.llm.events import ReportedCall, ToolCallOrigin
    from mindroom.llm.runs import ToolExecution

__all__ = [
    "CollectedStreamPresentation",
    "FailedReply",
    "StreamInputChunk",
    "StreamingLifecycleSuspensionError",
    "StreamingPresentation",
    "StreamingToolTracker",
    "StructuredStreamChunk",
    "ToolTraceEntry",
    "append_stream_text",
    "body_with_tool_tags",
    "body_without_tool_markers",
    "build_tool_trace_content",
    "complete_pending_tool_block",
    "deserialize_tool_trace",
    "ensure_visible_tool_marker_spacing",
    "escape_tool_marker_name",
    "format_tool_combined",
    "format_tool_completed_event",
    "format_tool_started_event",
    "has_placeholder_body",
    "has_tool_trace",
    "html_block_spans",
    "is_visible_tool_marker_line",
    "message_tool_trace",
    "project_reply_text",
    "remap_visible_tool_marker_indices",
    "render_canonical_tool_markdown",
    "renumbered_tool_trace",
    "serialize_tool_trace",
    "serialize_tool_trace_entry",
    "strip_matching_visible_tool_markers",
    "strip_visible_tool_markers",
    "tool_args_chat_preview",
    "tool_entry_live_started_at",
    "tool_markers_in_text",
    "tool_markers_match_trace",
    "tool_markers_out_of_text",
    "tool_trace_identity",
    "tool_traces_match",
    "with_stored_calls",
    "without_terminal_no_report",
]

logger = get_logger(__name__)

_TOOL_TRACE_KEY = TOOL_TRACE_CONTENT_KEY
# Version 3 is what Matrix gets: text without marker lines, each call's place as ``body_line`` and ``at`` on its entry.
_TOOL_TRACE_VERSION = 3
# Version 2 has its markers in the text, as the pipeline builds a reply before sending it.
_MARKED_TEXT_VERSION = 2
# The text of a streaming reply of calls alone, whose version-3 trace says so with ``placeholder_body``.
_PLACEHOLDER_BODY = "Thinking..."

_TRUNCATABLE_RESULT_ITEM_FIELDS = frozenset({"body_preview"})
# LEGACY_COMPAT: Confidential tool traces for retired calls.
# Legacy format: stored calls and bounded previews; preview text may omit the deferred target.
# Last legacy release: v2026.12.405 (latest tagged writer); replacement: no writer for these calls.
# Handling: Keep bounded internal previews with safe enum arguments and masked errors; omit public previews.
# Coverage: tests/test_interrupted_replay.py::test_retired_tool_trace_keeps_same_agent_history_out_of_public_previews
#   and tests/test_background_subagent_behavior.py::test_subagent_continuation_recovers_bounded_previews_for_retired_calls
_PREVIEW_SAFE_ARG_VALUES: dict[str, dict[str, frozenset[str]]] = {
    "sharing_write": {
        "action": frozenset({"stage_item", "update_item", "dismiss_item", "create_rule", "toggle_rule"}),
        "source_kind": frozenset({"call_excerpt", "note", "agent_draft", "external"}),
    },
    "sharing_read": {"action": frozenset({"list_items", "get_item", "list_rules"})},
}
# The bounded redactor uses its logging suffix; trace previews use a single ellipsis instead.
_REDACTION_TRUNCATION_SUFFIX = "... [truncated]"
# Screen for the array key, including JSON-escaped spellings, without decoding unrelated objects.
_ROOM_THREADS_KEY_PATTERN = re.compile(
    '"' + "".join(rf"(?:{letter}|\\u{ord(letter):04x})" for letter in "threads") + r'"[ \t\r\n]*+:[ \t\r\n]*+\[',
)
_TOOL_REF_ICON = "🔧"
_TOOL_PENDING_MARKER = " ⏳"
_CANONICAL_MARKER_NAME = re.compile(r"[A-Za-z0-9_-]+")
_CANONICAL_MARKER_INTRO = re.compile(r"[A-Za-z][A-Za-z0-9 .,!?'-]*")
_VISIBLE_TOOL_MARKER_LINE_PATTERN = re.compile(r"^\s*🔧 `[^`]+` \[\d+\](?: ⏳)?\s*$")
# Bounded so an index in untrusted text never reaches int()'s digit limit.
_VISIBLE_TOOL_MARKER_INDEX_PATTERN = re.compile(r"(?<= \[)\d{1,9}(?=\](?: ⏳)?\s*$)")
_VISIBLE_TOOL_MARKER_SEPARATOR_PATTERN = re.compile(r"^\s{0,3}---\s*$")
# Top-level HTML blocks as MindRoom Chat counts them (``matrix/protocol/toolPositions.ts`` there).
# ASCII, so a tag name ends where JavaScript's word boundary ends it.
_HTML_TAG_PATTERN = re.compile(r"<(/?)([A-Za-z][A-Za-z0-9-]*)\b[^>]*?(/?)>", re.ASCII)
_HTML_VOID_TAG_PATTERN = re.compile(r"area|base|br|col|embed|hr|img|input|link|meta|source|track|wbr", re.IGNORECASE)
_NON_BLANK_PATTERN = re.compile(r"[^ \t\n\r\f]")
_StructuredResultDict = dict[str, object]
_StructuredResultList = list[object]
_MALFORMED_TRACE = "Durable tool trace contains a malformed event"


@dataclass(slots=True)
class ToolTraceEntry:
    """Normalized representation of a tool event for message metadata."""

    type: Literal["tool_call_started", "tool_call_completed"]
    tool_name: str
    args_preview: str | None = None
    result_preview: str | None = None
    truncated: bool = False
    # The call's id, which public Matrix metadata carries too, so a client draws a card that names its call (a secret
    # request's) at the call's line.
    tool_call_id: str | None = field(default=None, compare=False)
    background_job_id: str | None = None
    # Internal continuation identity; public Matrix metadata omits these fields.
    # The team member whose slot shows the call, by config name; None for a team leader's call and any call outside a
    # team.
    member_id: str | None = field(default=None, compare=False)
    parent_bash_call_id: str | None = field(default=None, compare=False)
    toolkit_name: str | None = field(default=None, compare=False)
    # Whether the completed call did not succeed, as its run recorded it: it errored, was refused or denied, or was
    # cancelled or interrupted. An interrupted replay and a client say so; the result preview says why. The reply's
    # records keep it, and public Matrix metadata carries it as ``is_error: true`` on such a completed call only.
    is_error: bool = field(default=False, compare=False)
    # The call as its tool event reported it, with its full arguments and result, which an interrupted replay renders.
    # Never serialized, so Matrix metadata and the reply's records keep only the previews, and a restored entry has none.
    call: ReportedCall | None = field(default=None, compare=False, repr=False)
    # Unix seconds when the tool call started in a live stream; only live frames emit it, never durable writes.
    started_at: float | None = field(default=None, compare=False)

    def public_previews(self) -> tuple[str | None, str | None]:
        """Return previews for outbound traces without modifying the reply's internal entry."""
        args = _tool_args(self.call) if self.call is not None else None
        if _hide_public_previews(self.tool_name, args):
            return None, None
        return self.args_preview, self.result_preview


@dataclass(frozen=True, slots=True)
class StreamingPresentation:
    """The suspending span's ordered answer and, for a stream, its acknowledged whole reply body."""

    response_text: str
    acknowledged_body: str | None = None
    tool_trace: tuple[ToolTraceEntry, ...] = ()
    state: dict[str, object] | None = None


class StreamingLifecycleSuspensionError(Exception):
    """A response-stream exit that must reach the lifecycle owner unchanged."""

    def __init__(self, *args: object) -> None:
        super().__init__(*args)
        self.presentation: StreamingPresentation | None = None

    def capture_presentation(self, presentation: StreamingPresentation) -> None:
        """Attach the last transport-committed presentation before handoff."""
        self.presentation = presentation


@dataclass(slots=True)
class StructuredStreamChunk:
    """Streaming chunk that carries fully-rendered content plus structured metadata."""

    content: str
    tool_trace: list[ToolTraceEntry] | None = None
    presentation_state: dict[str, object] | None = None
    # The latest output of each running call, by call ID, which only live frames show.
    tool_progress: dict[str, str] | None = None
    # A completed document the final delivery owns, not a progress snapshot.
    terminal_only: bool = False


@dataclass(frozen=True, slots=True)
class FailedReply:
    """The last chunk of a failed response turn's stream: the text shown in place of an answer, and its failure.

    The turn driver yields it once it recorded the failure, and the two refusals before any turn runs yield it too (an
    agent turn that names a configured team, and a team turn whose members cannot be resolved), so a reader of the
    stream tells a failed turn's reply from its answer by type alone.
    """

    text: str
    error: Exception


type StreamInputChunk = (
    str
    | StructuredStreamChunk
    | TextDelta
    | ReasoningDelta
    | ReasoningReset
    | FailedReply
    | RunFinished
    | ToolStarted
    | ToolProgress
    | ToolCompleted
)


@dataclass(frozen=True, slots=True)
class _PendingStreamingTool:
    member_id: str | None
    tool_name: str
    trace_entry: ToolTraceEntry
    tool_call_id: str | None = None
    visible_tool_index: int | None = None
    visible_text: str = ""


@dataclass(slots=True)
class StreamingToolTracker:
    """Track pending and completed tool traces for one streaming response."""

    pending_tools: list[_PendingStreamingTool] = field(default_factory=list)
    completed_tools: list[ToolTraceEntry] = field(default_factory=list)
    preview_limits: ToolTracePreviewLimits = DEFAULT_TOOL_TRACE_PREVIEW_LIMITS

    def start(
        self,
        call: ReportedCall,
        *,
        member_id: str | None = None,
        tool_index: int | None = None,
        origin: ToolCallOrigin | None = None,
    ) -> tuple[str, ToolTraceEntry | None]:
        """Record one started tool call and return its visible marker, or no trace entry for a call already pending.

        ``member_id`` names the team member whose run made the call, None for a leader's or another reply's.
        """
        if any(
            pending.member_id == member_id and pending.tool_call_id == call.tool_call_id
            for pending in self.pending_tools
        ):
            return "", None
        visible_text, trace_entry = format_tool_started_event(
            call,
            tool_index=tool_index,
            origin=origin,
            preview_limits=self.preview_limits,
        )
        trace_entry.member_id = member_id
        trace_entry.started_at = time.time()
        self.pending_tools.append(
            _PendingStreamingTool(
                member_id=member_id,
                tool_name=trace_entry.tool_name,
                trace_entry=trace_entry,
                tool_call_id=call.tool_call_id,
                visible_tool_index=tool_index,
                visible_text=visible_text,
            ),
        )
        return visible_text, trace_entry

    def complete(
        self,
        call: ReportedCall,
        *,
        member_id: str | None = None,
        origin: ToolCallOrigin | None = None,
    ) -> tuple[_PendingStreamingTool | None, ToolTraceEntry]:
        """Record one completed tool call; return the pending slot it completes, if any, and its completed trace."""
        pending_pos = self._find_pending_tool_index(member_id=member_id, call=call)
        pending_tool = self.pending_tools.pop(pending_pos) if pending_pos is not None else None
        completed_trace = format_tool_completed_event(call, origin=origin, preview_limits=self.preview_limits)
        completed_trace.member_id = member_id
        if completed_trace.background_job_id is None:
            self.completed_tools.append(completed_trace)
        return pending_tool, completed_trace

    def update_visible_trace_entry(
        self,
        tool_trace: list[ToolTraceEntry],
        pending_tool: _PendingStreamingTool,
        completed_trace: ToolTraceEntry,
    ) -> bool:
        """Update the visible trace snapshot slot for a matched completion."""
        index = pending_tool.visible_tool_index
        if index is None or not 0 < index <= len(tool_trace):
            return False
        existing_entry = tool_trace[index - 1]
        existing_entry.type = "tool_call_completed"
        existing_entry.result_preview = completed_trace.result_preview
        existing_entry.truncated = existing_entry.truncated or completed_trace.truncated
        existing_entry.is_error = completed_trace.is_error
        existing_entry.call = completed_trace.call
        existing_entry.background_job_id = completed_trace.background_job_id
        if completed_trace.background_job_id is not None and completed_trace.parent_bash_call_id is not None:
            existing_entry.parent_bash_call_id = completed_trace.parent_bash_call_id
        return True

    def restore_pending(self, tool_trace: Sequence[ToolTraceEntry]) -> None:
        """Restore only exact pending slots from a durable presentation snapshot."""
        for tool_index, trace_entry in enumerate(tool_trace, start=1):
            if trace_entry.type == "tool_call_completed":
                if trace_entry.background_job_id is None:
                    self.completed_tools.append(trace_entry)
                continue
            self.pending_tools.append(
                _PendingStreamingTool(
                    member_id=trace_entry.member_id,
                    tool_name=trace_entry.tool_name,
                    trace_entry=trace_entry,
                    tool_call_id=trace_entry.tool_call_id,
                    visible_tool_index=tool_index,
                ),
            )

    def sync_visible_indices(self, tool_trace: Sequence[ToolTraceEntry]) -> None:
        """Synchronize pending completion targets after visible trace reordering."""
        visible_indices = {id(trace_entry): tool_index for tool_index, trace_entry in enumerate(tool_trace, start=1)}
        synchronized: list[_PendingStreamingTool] = []
        for pending_tool in self.pending_tools:
            tool_index = visible_indices.get(id(pending_tool.trace_entry))
            if tool_index is None:
                msg = "Pending tool is missing from its visible trace"
                raise RuntimeError(msg)
            synchronized.append(replace(pending_tool, visible_tool_index=tool_index))
        self.pending_tools = synchronized

    def _find_pending_tool_index(self, *, member_id: str | None, call: ReportedCall) -> int | None:
        for pos in range(len(self.pending_tools) - 1, -1, -1):
            pending_tool = self.pending_tools[pos]
            if pending_tool.member_id == member_id and pending_tool.tool_call_id == call.tool_call_id:
                return pos
        # A slot restored from a trace that kept no call ids is matched by its tool's name.
        for pos in range(len(self.pending_tools) - 1, -1, -1):
            pending_tool = self.pending_tools[pos]
            if (
                pending_tool.member_id == member_id
                and pending_tool.tool_call_id is None
                and pending_tool.tool_name == call.tool_name
            ):
                return pos
        return None


@dataclass(slots=True)
class CollectedStreamPresentation:
    """Reduce an ordered stream into a span-local presentation, independent of transport."""

    show_tool_calls: bool
    response_text: str = ""
    tool_trace: list[ToolTraceEntry] = field(default_factory=list)
    track_hidden_tools: bool = False
    # The live stream tracks hidden progress without a trace and holds owned, non-shrinking snapshots.
    live: bool = False
    final_candidate: str | StructuredStreamChunk | None = None
    # The structured state of a team document the stream showed whole, which a resume restores.
    document_state: dict[str, object] | None = None
    # Whether a text chunk replaces the collected text, as in a team's stream of whole documents, instead of continuing it.
    replaces_text: bool = False
    preview_limits: ToolTracePreviewLimits = DEFAULT_TOOL_TRACE_PREVIEW_LIMITS
    # The latest output of each running call, by call ID, which a live reply shows and nothing stores.
    tool_progress: dict[str, str] = field(default_factory=dict, init=False)
    tool_tracker: StreamingToolTracker = field(init=False)
    separate_next_text: bool = field(default=False, init=False, repr=False)
    has_hidden_tools: bool = field(default=False, init=False)
    tool_trace_version: int = field(default=0, init=False)
    tool_progress_version: int = field(default=0, init=False)

    def __post_init__(self) -> None:
        """Restore pending tool identity from the durable trace."""
        self.tool_tracker = StreamingToolTracker(preview_limits=self.preview_limits)
        self.tool_tracker.restore_pending(self.tool_trace)
        self.separate_next_text = bool(self.response_text and self.tool_tracker.pending_tools)

    def apply_chunk(self, chunk: StreamInputChunk) -> tuple[int, ...] | None:
        """Report text mutation weights for a visible chunk, or None when there's no visible update to queue."""
        if isinstance(chunk, RunFinished):
            if chunk.record.content is not None:
                self.final_candidate = chunk.record.content
        elif isinstance(chunk, ToolProgress):
            self.show_tool_progress(chunk.tool_call_id, chunk.text)
        elif isinstance(chunk, ToolStarted):
            weight = self.start_tool(chunk.call, origin=chunk.origin)
            return None if weight is None else (weight,)
        elif isinstance(chunk, ToolCompleted):
            return self.complete_tool(chunk.call, origin=chunk.origin)
        elif isinstance(chunk, StructuredStreamChunk):
            return self._apply_document(chunk)
        elif isinstance(chunk, TextDelta):
            self.separate_next_text |= chunk.separate
            return self._apply_text_chunk(chunk.text) if self.live else _text_weights(self.append_text(chunk.text))
        elif isinstance(chunk, (str, FailedReply)):
            return self._apply_text_chunk(chunk if isinstance(chunk, str) else chunk.text)
        return None  # Reasoning is not part of the answer.

    def _apply_text_chunk(self, text: str) -> tuple[int, ...] | None:
        if not text and self.live:
            return None
        weights = _text_weights(self.show_text(text))
        if self.live and self.replaces_text:
            for pending in self.tool_tracker.pending_tools:
                suffix = pending.visible_text
                # A quoted marker is not the call's standalone paragraph.
                if suffix and f"\n\n{suffix}\n\n" not in f"\n\n{self.response_text}\n\n":
                    weights += _text_weights(self.append_text(suffix, marker=True))
        return weights

    def show_text(self, content: str) -> int | None:
        """Apply one text chunk: it replaces the collected text in a stream of whole documents, else continues it."""
        if self.replaces_text:
            return self._replace_text(content)
        return self.append_text(content)

    def _replace_text(self, content: str) -> int:
        """Replace the collected text; a paragraph break stays pending only where the new text ends at its tool call."""
        if not self.live:
            ending = content.rstrip("\r\n")
            last_line = ending.rsplit("\n", maxsplit=1)[-1]
            at_marker = self.show_tool_calls and last_line in _trace_marker_lines(self.tool_trace)
            unchanged = ending == self.response_text.rstrip("\r\n")
            self.separate_next_text = at_marker or (self.separate_next_text and unchanged)
        self.response_text = content
        return len(content)

    def append_text(self, content: object | None, *, separate: bool = False, marker: bool = False) -> int | None:
        """Append one delta or marker; report added characters, or None for a swallowed newline delta."""
        text = str(content or "")
        self.separate_next_text |= separate
        updated = append_stream_text(self.response_text, text, separate=self.separate_next_text, marker=marker)
        added = len(updated) - len(self.response_text)
        if text and not added:
            return None
        if text and (self.live or text.strip("\r\n")):
            self.separate_next_text = marker
        self.response_text = updated
        return added

    def start_tool(self, call: ReportedCall, *, origin: ToolCallOrigin | None = None) -> int | None:
        """Record one tool start and append its marker when visible."""
        if not self.show_tool_calls and not self.track_hidden_tools:
            if self.live:
                self.has_hidden_tools = True
                self.separate_next_text = bool(self.response_text)
            return None
        tool_index = len(self.tool_trace) + 1
        text, trace_entry = self.tool_tracker.start(call, tool_index=tool_index, origin=origin)
        if trace_entry is None:
            return None
        self.append_tool_trace(trace_entry)
        self.separate_next_text = bool(self.response_text)
        return self.append_text(text, marker=True) if self.show_tool_calls else None

    def visible_tool_count(self) -> int:
        """Return how many tool calls the reply shows so far."""
        return len(self.tool_trace) if self.show_tool_calls else 0

    def has_progress(self) -> bool:
        """Return whether the reply collected any text or tool call yet; a tracked hidden call counts."""
        return bool(self.response_text or self.tool_trace or self.has_hidden_tools)

    def show_tool_progress(self, tool_call_id: str, text: str) -> None:
        """Keep a running call's latest output for the live reply until the call completes."""
        if self.tool_progress.get(tool_call_id) != text:
            self.tool_progress[tool_call_id] = text
            self.tool_progress_version += 1

    def clear_tool_progress(self, tool_call_id: str | None) -> None:
        """Drop a running call's output, if any."""
        if tool_call_id is not None and self.tool_progress.pop(tool_call_id, None) is not None:
            self.tool_progress_version += 1

    def replace_tool_progress(self, incoming: dict[str, str]) -> None:
        """Apply an authoritative live tool output snapshot."""
        if incoming != self.tool_progress:
            self.tool_progress = dict(incoming)
            self.tool_progress_version += 1

    def append_tool_trace(self, entry: ToolTraceEntry) -> None:
        """Append a trace entry and mark the durable trace changed."""
        self.tool_trace.append(entry)
        self.tool_trace_version += 1

    def replace_tool_trace(self, incoming: list[ToolTraceEntry]) -> bool:
        """Replace the span's trace with owned entry copies; return whether durable identity changed."""
        existing = self.tool_trace
        durable_changed = not tool_traces_match(existing, incoming)
        if not durable_changed and all(
            tool_entry_live_started_at(a) == tool_entry_live_started_at(b)
            for a, b in zip(existing, incoming, strict=True)
        ):
            return False
        self.tool_trace = _copy_changed_tool_trace(existing, incoming)
        if durable_changed:
            self.tool_trace_version += 1
        else:
            self.tool_progress_version += 1
        return durable_changed

    def complete_tool(self, call: ReportedCall, *, origin: ToolCallOrigin | None = None) -> tuple[int, ...] | None:
        """Complete the exact pending slot represented by a provider event."""
        self.clear_tool_progress(call.tool_call_id)
        if not self.show_tool_calls and not self.track_hidden_tools:
            return None
        pending_tool, completed_trace = self.tool_tracker.complete(call, origin=origin)
        if pending_tool is None or pending_tool.visible_tool_index is None:
            if self.live:
                logger.warning(
                    "Missing pending tool start in streaming response; skipping completion marker",
                    tool_name=call.tool_name,
                )
            return None
        previous = self.response_text
        if self.show_tool_calls:
            self.response_text = complete_pending_tool_block(
                self.response_text,
                call.tool_name,
                tool_index=pending_tool.visible_tool_index,
            )
        if self.tool_tracker.update_visible_trace_entry(self.tool_trace, pending_tool, completed_trace):
            self.tool_trace_version += 1
        elif self.live:
            logger.warning(
                "Missing tool trace slot in streaming response for completion",
                tool_name=call.tool_name,
                tool_index=pending_tool.visible_tool_index,
                trace_len=len(self.tool_trace),
            )
        return (1,) if self.response_text != previous else ()

    def _apply_document(self, chunk: StructuredStreamChunk) -> tuple[int, ...] | None:
        if chunk.terminal_only and (self.live or not self.replaces_text):
            # An agent's terminal override is not new prose and must not replace its collected tool markers.
            self.final_candidate = chunk
            return None
        if self.live:
            # A normal stream may interleave deltas with structured snapshots. Unlike an approval
            # progress publication, a snapshot is not authoritative over a longer trace.
            if chunk.tool_trace is not None:
                self.apply_tool_trace_snapshot(chunk.tool_trace)
            if chunk.presentation_state is not None:
                self.document_state = deepcopy(chunk.presentation_state)
            return self._apply_text_chunk(chunk.content)
        if chunk.tool_trace is not None:
            self.tool_trace = list(chunk.tool_trace)
        self.document_state = chunk.presentation_state
        return (self._replace_text(chunk.content),)

    def apply_tool_trace_snapshot(self, incoming: list[ToolTraceEntry]) -> None:
        """Apply an owned snapshot when it covers all known calls."""
        if len(incoming) >= len(self.tool_trace):
            self.replace_tool_trace(incoming)

    def final_text(self) -> str:
        """Return collected deltas, falling back to the provider's canonical final body."""
        candidate = self.final_candidate
        return (
            self.response_text
            or (candidate.content if isinstance(candidate, StructuredStreamChunk) else candidate)
            or ""
        )

    async def publish(self, progress: Callable[[StructuredStreamChunk], Awaitable[None]] | None) -> None:
        """Show the current ordered presentation in a live reply, when a progress publisher is attached."""
        if progress is not None:
            await progress(
                StructuredStreamChunk(
                    content=self.response_text,
                    tool_trace=self.tool_trace,
                    tool_progress=dict(self.tool_progress),
                ),
            )


def tool_trace_identity(entry: ToolTraceEntry) -> tuple[object, ...]:
    """Return every field that determines one trace entry's durable identity."""
    return (
        entry.type,
        entry.tool_name,
        entry.args_preview,
        entry.result_preview,
        entry.truncated,
        entry.tool_call_id,
        entry.member_id,
        entry.parent_bash_call_id,
        entry.toolkit_name,
        entry.is_error,
        entry.background_job_id,
    )


def tool_traces_match(
    left: list[ToolTraceEntry] | tuple[ToolTraceEntry, ...],
    right: list[ToolTraceEntry] | tuple[ToolTraceEntry, ...],
) -> bool:
    """Compare trace presentation and continuation identity together."""
    return len(left) == len(right) and all(
        tool_trace_identity(a) == tool_trace_identity(b) for a, b in zip(left, right, strict=True)
    )


def tool_entry_live_started_at(entry: ToolTraceEntry) -> float | None:
    """Return a running entry's live-only start timestamp, or None once completed."""
    return entry.started_at if entry.type == "tool_call_started" else None


def _copy_changed_tool_trace(
    existing: Sequence[ToolTraceEntry],
    incoming: Sequence[ToolTraceEntry],
) -> list[ToolTraceEntry]:
    """Return owned trace entries, reusing unchanged existing entries and copying changed or new ones."""
    return [
        existing[index]
        if index < len(existing)
        and tool_trace_identity(existing[index]) == tool_trace_identity(entry)
        and tool_entry_live_started_at(existing[index]) == tool_entry_live_started_at(entry)
        else replace(entry)
        for index, entry in enumerate(incoming)
    ]


def _text_weights(weight: int | None) -> tuple[int, ...]:
    return () if weight is None else (weight,)


def _to_compact_text(value: object) -> str:
    if isinstance(value, str):
        return value
    try:
        return json.dumps(value, ensure_ascii=False, sort_keys=True)
    except TypeError:
        return str(value)


def _as_structured_result_dict(value: object) -> _StructuredResultDict | None:
    if not isinstance(value, dict):
        return None
    return cast("_StructuredResultDict", value)


def _as_structured_result_list(value: object) -> _StructuredResultList | None:
    if not isinstance(value, list):
        return None
    return cast("_StructuredResultList", value)


def _parse_structured_result(result: object) -> _StructuredResultDict | None:
    if isinstance(result, str):
        if not result.lstrip().startswith("{") or _ROOM_THREADS_KEY_PATTERN.search(result) is None:
            return None
        try:
            result = json.loads(result)
        except (ValueError, RecursionError):
            return None

    parsed = _as_structured_result_dict(result)
    if parsed is None:
        return None

    threads = _as_structured_result_list(parsed.get("threads"))
    if not threads:
        return None
    are_threads_valid = all(
        (thread_item := _as_structured_result_dict(item)) is not None
        and isinstance(thread_item.get("thread_id"), str)
        and isinstance(thread_item.get("body_preview"), str)
        for item in threads
    )
    return parsed if are_threads_valid else None


def _bounded_rendered_preview(text: str, limit: int) -> tuple[str, bool]:
    """Scan with the redactor's conservative input bound, since rendered mapping keys may still hold secrets."""
    scan_limit = min(limit + len(_REDACTION_TRUNCATION_SUFFIX), MAX_TOOL_TRACE_PREVIEW_CHARS)
    safe = redact_sensitive_text(text, max_length=scan_limit)
    head = safe.removesuffix(_REDACTION_TRUNCATION_SUFFIX)
    return head, head != safe or (safe == REDACTION_FAILED and len(text) > limit)


# Serialization also defends against supplied previews, and repeatedly sees the same text.
_redact_preview = lru_cache(maxsize=4096)(redact_sensitive_text)


def _truncate_preview(text: str, limit: int, *, cut: bool = False) -> tuple[str, bool]:
    """Fit already safe text without exposing a partial credential or expanding the budget."""
    if len(text) <= limit and not cut:
        return text, False
    if limit <= 1:
        return "…", True
    preview = f"{text[: limit - 1]}…"
    checked = redact_sensitive_text(preview)
    if len(checked) <= limit:
        return checked, True
    # The cut shortened a redacted assignment so that its whole marker no longer fits. Keep only the label.
    end = max(preview.rfind("="), preview.rfind(":"))
    label = f"{preview[:end]}…" if end >= 0 else "…"
    return (label if redact_sensitive_text(label) == label else "…"), True


def _truncate_result_item_field(
    item: _StructuredResultDict,
    field_name: str,
    limit: int,
) -> tuple[_StructuredResultDict, bool]:
    value = item.get(field_name)
    if not isinstance(value, str):
        return item, False

    truncated_value, truncated = _truncate_preview(value, limit)
    if not truncated:
        return item, False

    updated_item = dict(item)
    updated_item[field_name] = truncated_value
    return updated_item, True


def _fit_structured_result_item(
    preview_payload: dict[str, object],
    list_key: str,
    kept_items: list[object],
    item: object,
    limit: int,
) -> tuple[object | None, bool]:
    candidate_payload = dict(preview_payload)
    candidate_payload[list_key] = [*kept_items, item]
    if len(_to_compact_text(candidate_payload)) <= limit:
        return item, False

    item_dict = _as_structured_result_dict(item)
    if item_dict is None:
        return None, False

    best_item: object | None = None
    item_truncated = False
    for field_name in _TRUNCATABLE_RESULT_ITEM_FIELDS:
        field_value = item_dict.get(field_name)
        if not isinstance(field_value, str):
            continue

        low = 0
        high = min(len(field_value), limit)
        while low <= high:
            mid = (low + high) // 2
            candidate_item, field_truncated = _truncate_result_item_field(item_dict, field_name, mid)
            candidate_payload[list_key] = [*kept_items, candidate_item]
            if len(_to_compact_text(candidate_payload)) <= limit:
                best_item = candidate_item
                item_truncated = field_truncated
                low = mid + 1
            else:
                high = mid - 1

    return best_item, item_truncated


def _drop_last_structured_result_item(preview_payload: dict[str, object], list_keys: list[str]) -> bool:
    for list_key in reversed(list_keys):
        items = _as_structured_result_list(preview_payload.get(list_key))
        if items:
            items.pop()
            return True
    return False


def _shrink_last_structured_result_item(
    preview_payload: dict[str, object],
    list_keys: list[str],
    limit: int,
) -> bool:
    for list_key in reversed(list_keys):
        items = _as_structured_result_list(preview_payload.get(list_key))
        if not items:
            continue

        last_item = _as_structured_result_dict(items[-1])
        if last_item is None:
            continue

        for field_name in _TRUNCATABLE_RESULT_ITEM_FIELDS:
            field_value = last_item.get(field_name)
            if not isinstance(field_value, str):
                continue

            low = 0
            high = min(len(field_value), limit)
            best_item: object | None = None
            while low <= high:
                mid = (low + high) // 2
                candidate_item, _ = _truncate_result_item_field(last_item, field_name, mid)
                if candidate_item == last_item:
                    high = mid - 1
                    continue

                candidate_payload = dict(preview_payload)
                candidate_items = list(items)
                candidate_items[-1] = candidate_item
                candidate_payload[list_key] = candidate_items
                if len(_to_compact_text(candidate_payload)) <= limit:
                    best_item = candidate_item
                    low = mid + 1
                else:
                    high = mid - 1

            if best_item is not None:
                items[-1] = best_item
                return True

    return False


def _format_structured_result_preview(  # noqa: C901, PLR0912
    result: object,
    *,
    preview_limits: ToolTracePreviewLimits = DEFAULT_TOOL_TRACE_PREVIEW_LIMITS,
) -> tuple[str, bool] | None:
    """Fit an already-redacted room-thread result supplied as a dict or JSON text."""
    limit = preview_limits.max_result_chars
    structured_result = _parse_structured_result(result)
    if structured_result is None:
        return None

    full_text = _to_compact_text(structured_result)
    safe_text, cut = _bounded_rendered_preview(full_text, limit)
    if (
        not cut
        and len(safe_text) <= limit
        and (safe_text == full_text or _parse_structured_result(safe_text) is not None)
    ):
        return safe_text, False

    list_keys = [key for key, value in structured_result.items() if _as_structured_result_list(value) is not None]
    if not list_keys:
        return None

    preview_payload: _StructuredResultDict = {
        key: ([] if _as_structured_result_list(value) is not None else value)
        for key, value in structured_result.items()
    }
    truncated = False
    dropped_entries = False

    for list_key in list_keys:
        items = _as_structured_result_list(structured_result[list_key])
        assert items is not None

        kept_items: list[object] = []
        for item in items:
            preview_payload[list_key] = kept_items
            fitted_item, item_truncated = _fit_structured_result_item(
                preview_payload,
                list_key,
                kept_items,
                item,
                limit,
            )
            if fitted_item is None:
                dropped_entries = True
                truncated = True
                break
            kept_items.append(fitted_item)
            if item_truncated:
                truncated = True

        preview_payload[list_key] = kept_items
        if len(kept_items) < len(items):
            dropped_entries = True

    if dropped_entries:
        preview_payload["truncated"] = True
        while len(_to_compact_text(preview_payload)) > limit:
            if _shrink_last_structured_result_item(
                preview_payload,
                list_keys,
                limit,
            ):
                continue
            if not _drop_last_structured_result_item(preview_payload, list_keys):
                return None
        truncated = True

    preview_text = _to_compact_text(preview_payload)
    if len(preview_text) <= limit:
        safe_text = redact_sensitive_text(preview_text)
        if len(safe_text) <= limit and (safe_text == preview_text or _parse_structured_result(safe_text) is not None):
            return safe_text, truncated
    return None


def _fit_work_job_handle(text: str, limit: int) -> str | None:
    """Omit the wait note if it would crowd out an otherwise fitting work-job handle."""
    if len(text) > REDACTION_MAX_TEXT_INPUT_CHARS or not text.startswith("{") or '"job_id"' not in text:
        return None
    try:
        handle = _as_structured_result_dict(json.loads(text))
    except (ValueError, RecursionError):
        return None
    if handle is None:
        return None
    preview = strip_work_job_wait_note(handle)
    # Serialization redacts again; only use this projection if it will stay within budget and remain valid JSON.
    return (
        preview if preview is not None and len(preview) <= limit and redact_sensitive_text(preview) == preview else None
    )


def _format_tool_result_preview(
    result: object,
    *,
    preview_limits: ToolTracePreviewLimits = DEFAULT_TOOL_TRACE_PREVIEW_LIMITS,
) -> tuple[str, bool]:
    limit = preview_limits.max_result_chars
    safe_result = redact_sensitive_data(result)
    if (structured := _format_structured_result_preview(safe_result, preview_limits=preview_limits)) is not None:
        return structured
    text = _to_compact_text(safe_result)
    if isinstance(result, str):
        if len(text) > limit and (handle := _fit_work_job_handle(text, limit)) is not None:
            return handle, True
        return _truncate_preview(text, limit)
    text, cut = _bounded_rendered_preview(text, limit)
    return _truncate_preview(text, limit, cut=cut)


def escape_tool_marker_name(tool_name: str) -> str:
    """Neutralize mentions and escape backticks in a Markdown tool marker's name."""
    return tool_name.replace("@", "@\u200b").replace("`", r"\`")


def _tool_marker_line(tool_name: str, tool_index: int | None, *, pending: bool) -> str:
    safe_tool_name = escape_tool_marker_name(tool_name)
    suffix = f" [{tool_index}]" if tool_index is not None else ""
    pending_suffix = _TOOL_PENDING_MARKER if pending else ""
    return f"{_TOOL_REF_ICON} `{safe_tool_name}`{suffix}{pending_suffix}"


def is_visible_tool_marker_line(line: str) -> bool:
    """Return whether one plain-text line is a Matrix-visible tool marker."""
    return _VISIBLE_TOOL_MARKER_LINE_PATTERN.fullmatch(line) is not None


def strip_visible_tool_markers(text: str) -> str:
    """Remove display-only tool marker lines before text re-enters model context.

    The text around each removed marker stays one blank line apart, as a hidden tool call leaves it; a marker that
    opens or ends the text leaves nothing. A markdown separator (``---``) after a marker goes with it. Text without
    markers is returned unchanged.
    """
    lines = text.splitlines()
    if not any(is_visible_tool_marker_line(line) for line in lines):
        return text
    pieces: list[list[str]] = [[]]
    index = 0
    while index < len(lines):
        line = lines[index]
        index += 1
        if not is_visible_tool_marker_line(line):
            pieces[-1].append(line)
            continue
        after_spacer = index
        while after_spacer < len(lines) and not lines[after_spacer].strip():
            after_spacer += 1
        if after_spacer < len(lines) and _VISIBLE_TOOL_MARKER_SEPARATOR_PATTERN.fullmatch(lines[after_spacer]):
            index = after_spacer + 1
        pieces.append([])
    segments = ("\n".join(piece).strip("\n") for piece in pieces)
    return "\n\n".join(segment for segment in segments if segment.strip()).rstrip()


def message_tool_trace(content: Mapping[str, object]) -> list[ToolTraceEntry] | None:
    """Return the tool trace stored on one Matrix message, or None when it carries none."""
    payload = content.get(_TOOL_TRACE_KEY)
    if not isinstance(payload, dict):
        return None
    events = cast("dict[str, object]", payload).get("events")
    # Marker [n] names entry n, so a list with an entry that is no call has no entry to trust.
    if not isinstance(events, list) or not all(isinstance(event, dict) for event in events):
        return []
    try:
        return deserialize_tool_trace(cast("list[Mapping[str, object]]", events))
    except RuntimeError:
        # Any room member can send this key, so a malformed trace reads as one without entries.
        return []


def _html_block_spans(html: str) -> list[tuple[int, int]]:
    """Return each top-level block of ``html``: an element with its content, a void element, or a run of text not blank."""
    spans: list[tuple[int, int]] = []
    depth = 0
    text_start = 0
    # No tag ends after the last ">", and before it every tag that opens ends, so no "<" is read twice.
    for tag in [*_HTML_TAG_PATTERN.finditer(html, 0, html.rfind(">") + 1), None]:
        text_end = len(html) if tag is None else tag.start()
        if depth == 0 and (text := _NON_BLANK_PATTERN.search(html, text_start, text_end)) is not None:
            spans.append((text.start(), text_end))
        if tag is None:
            break
        closing, name, self_closing = tag.groups()
        if closing:
            depth = max(0, depth - 1)
            if depth == 0 and spans:
                spans[-1] = (spans[-1][0], tag.end())
        else:
            void = bool(self_closing) or _HTML_VOID_TAG_PATTERN.fullmatch(name) is not None
            if depth == 0:
                spans.append((tag.start(), tag.end() if void else len(html)))
            depth += 0 if void else 1
        text_start = tag.end()
    return spans


def html_block_spans(html: str) -> list[tuple[int, int]]:
    """Return each top-level block of ``html`` as ``(start, end)`` character offsets."""
    return _html_block_spans(html)


def _trace_calls(layer: Mapping[str, Any], version: int) -> dict[int, dict[str, Any]] | None:
    """Return the named calls of a layer's trace of ``version`` by marker index; None unless each entry is a mapping."""
    payload = layer.get(_TOOL_TRACE_KEY)
    if not isinstance(payload, dict) or payload.get("version") != version:
        return None
    events = payload.get("events")
    if not isinstance(events, list) or not all(isinstance(event, dict) for event in events):
        return None
    return {
        index: event
        for index, event in enumerate(cast("list[dict[str, Any]]", events), start=1)
        if isinstance(event.get("tool_name"), str) and event["tool_name"]
    }


def _marker_texts(index: int, event: Mapping[str, Any]) -> tuple[str, str]:
    """Return one call's marker as a body line and as a top-level HTML block, as MindRoom Chat writes them back."""
    return _tool_marker_pair(event["tool_name"], index, pending=event.get("type") == "tool_call_started")


def _tool_marker_pair(name: str, index: int, *, pending: bool) -> tuple[str, str]:
    """Render a canonical marker line and its matching HTML paragraph."""
    suffix = f" [{index}]{_TOOL_PENDING_MARKER if pending else ''}"
    code = name.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;")
    return f"{_TOOL_REF_ICON} `{name}`{suffix}", f"<p>{_TOOL_REF_ICON} <code>{code}</code>{suffix}</p>"


def render_canonical_tool_markdown(
    text: str,
    trace: Sequence[ToolTraceEntry],
    render_markdown: Callable[[str], str],
) -> str:
    """Render exact trace-ordered marker paragraphs without invoking the general Markdown parser on them."""
    blocks = text.split("\n\n")
    start = len(blocks) - len(trace)
    # Only a plain, single-line intro is independent of the markers (e.g. a reference could turn [1] into a link).
    if start not in (0, 1) or (start and not _CANONICAL_MARKER_INTRO.fullmatch(blocks[0])):
        return render_markdown(text)
    html: list[str] = []
    for index, (block, entry) in enumerate(zip(blocks[start:], trace, strict=True), start=1):
        if not _CANONICAL_MARKER_NAME.fullmatch(entry.tool_name):
            return render_markdown(text)
        line, paragraph = _tool_marker_pair(entry.tool_name, index, pending=entry.type == "tool_call_started")
        if block != line:
            return render_markdown(text)
        html.append(f"{paragraph}\n")
    intro = render_markdown(blocks[0]) if start else ""
    return intro + "".join(html)


def _body_with_markers(body: str, placed: list[tuple[int, dict[str, Any]]]) -> str | None:
    """Return ``body`` with each call's marker before its ``body_line``; None unless each is a line, in their order."""
    lines = body.split("\n") if body else []
    marked: list[str] = []
    line = 0
    for index, event in placed:
        next_line = event.get("body_line")
        if type(next_line) is not int or not line <= next_line <= len(lines):
            return None
        marker = _marker_texts(index, event)[0]
        marked += lines[line:next_line]
        marked += [marker, ""] if next_line < len(lines) else [*([""] if marked else []), marker]
        line = next_line
    return "\n".join(marked + lines[line:])


def has_placeholder_body(layer: Mapping[str, Any]) -> bool:
    """Return whether a layer's text stands in for a reply that is its calls' markers alone."""
    payload = layer.get(_TOOL_TRACE_KEY)
    return isinstance(payload, dict) and payload.get("placeholder_body") is True


def _is_zero(value: object) -> bool:
    """Return whether a JSON value is the number 0, which MindRoom Chat cannot tell from 0.0; no boolean is."""
    return isinstance(value, int | float) and not isinstance(value, bool) and value == 0


def _placeholder_calls(
    placed: list[tuple[int, dict[str, Any]]],
    *,
    all_named: bool,
) -> list[tuple[int, dict[str, Any]]]:
    """Return the placed calls of a ``placeholder_body`` trace, each at the start; none unless the trace is sound.

    Its text stands in for a reply that is its markers alone, so the trace says all of the reply: every entry is a
    named call (``all_named``), at least one has a position, and each position is ``body_line`` 0 with ``at`` 0.
    MindRoom Chat's ``isPlaceholderTrace`` holds a trace to the same rule, so both discard the same texts.
    """
    if not all_named or not all(_is_zero(event.get(key)) for _index, event in placed for key in ("body_line", "at")):
        return []
    return [(index, {**event, "body_line": 0, "at": 0}) for index, event in placed]


def _layer_with_markers(layer: Mapping[str, Any], fallback: str | None) -> tuple[dict[str, Any], str] | None:
    """Restore ordered v3 positions in body, HTML and any edit fallback; None for invalid or missing positions."""
    calls = _trace_calls(layer, _TOOL_TRACE_VERSION)
    body, html = layer.get("body"), layer.get("formatted_body")
    if calls is None or not isinstance(body, str) or not isinstance(html, str):
        return None
    placed = [(index, event) for index, event in calls.items() if "body_line" in event or "at" in event]
    payload = layer[_TOOL_TRACE_KEY]
    placeholder_body = has_placeholder_body(layer)
    if placeholder_body:
        placed = _placeholder_calls(placed, all_named=len(calls) == len(payload["events"]))
    if not placed:
        return None
    if placeholder_body:
        # The markers go back in place of the text, which a reader that puts none back shows instead.
        body, html, fallback = "", "", None if fallback is None else ""
    marked_body = _body_with_markers(body, placed)
    marked_fallback = "" if fallback is None else _body_with_markers(fallback, placed)
    if marked_body is None or marked_fallback is None:
        return None
    starts = [start for start, _end in _html_block_spans(html)] + [len(html)]
    marked_html = ""
    block = offset = 0
    for index, event in placed:
        next_block = event.get("at")
        if type(next_block) is not int or not block <= next_block < len(starts):
            return None
        marked_html += f"{html[offset : starts[next_block]]}{_marker_texts(index, event)[1]}\n"
        block, offset = next_block, starts[next_block]
    events = [
        {key: value for key, value in event.items() if key not in ("at", "body_line")} for event in payload["events"]
    ]
    trace = {**payload, "version": _MARKED_TEXT_VERSION, "events": events}
    if placeholder_body:
        del trace["placeholder_body"]
    return {
        **layer,
        "body": marked_body,
        "formatted_body": marked_html + html[offset:],
        _TOOL_TRACE_KEY: trace,
    }, marked_fallback


def _body_without_markers(body: str, index_of_line: Mapping[str, int]) -> tuple[list[str], list[tuple[int, int]]]:
    """Return the lines of ``body`` that are no call's marker, and each marker's call with the lines kept before it."""
    kept: list[str] = []
    body_lines: list[tuple[int, int]] = []
    index = None
    for line in body.split("\n"):
        after_marker = index is not None
        if (index := index_of_line.get(line)) is not None:
            body_lines.append((index, len(kept)))
        elif line or not after_marker:
            kept.append(line)
    # A marker's blank line follows it, but comes before the markers that end the text.
    if body_lines and body_lines[-1][1] == len(kept) and kept and not kept[-1]:
        kept.pop()
        body_lines = [(index, min(place, len(kept))) for index, place in body_lines]
    return kept, body_lines


def _layer_without_markers(layer: Mapping[str, Any], fallback: str | None) -> tuple[dict[str, Any], str] | None:
    """Move v2 marker lines and top-level marker blocks to v3 positions in body, HTML and any edit fallback."""
    calls = _trace_calls(layer, _MARKED_TEXT_VERSION)
    body, html = layer.get("body"), layer.get("formatted_body")
    # A warm-up frame's canonical body keeps its markers, so the frame does too.
    if calls is None or not isinstance(body, str) or not isinstance(html, str) or STREAM_VISIBLE_BODY_KEY in layer:
        return None
    if not message_tool_trace(layer):
        # Readers take a trace with a malformed entry for none, so its marker lines are text to them and stay.
        return None
    markers = [_marker_texts(index, event) for index, event in calls.items()]
    index_of_line = {marker_line: index for index, (marker_line, _block) in zip(calls, markers, strict=True)}
    marker_blocks = {marker_block for _line, marker_block in markers}
    kept, body_lines = _body_without_markers(body, index_of_line)
    other = [] if fallback is None else _body_without_markers(fallback, index_of_line)[0]
    pieces: list[str] = []
    blocks: list[int] = []
    cursor = other_blocks = 0
    for start, stop in _html_block_spans(html):
        if html[start:stop] not in marker_blocks:
            other_blocks += 1
            continue
        blocks.append(other_blocks)
        pieces.append(html[cursor:start])
        cursor = stop + html.startswith("\n", stop)
    # A marker line left in the text is text; the read-back in ``tool_markers_out_of_text`` rejects the rest.
    if any(is_visible_tool_marker_line(line) for line in (*kept, *other)):
        return None
    places = {index: {"body_line": line, "at": block} for (index, line), block in zip(body_lines, blocks)}
    payload = layer[_TOOL_TRACE_KEY]
    events = [{**event, **places.get(index, {})} for index, event in enumerate(payload["events"], start=1)]
    rest = "".join(pieces) + html[cursor:]
    trace = {**payload, "version": _TOOL_TRACE_VERSION, "events": events}
    if any(line.strip() for line in kept):
        return {**layer, "body": "\n".join(kept), "formatted_body": rest, _TOOL_TRACE_KEY: trace}, "\n".join(other)
    # A reply of calls alone keeps its lines, or a reader that puts no markers back would see no message. Only a
    # progress write of a stream, sent outside the outbox, says it is thinking in their place: an outbox row is found
    # again by its exact content, which the release before this one does not restore from ``placeholder_body``.
    status = layer.get(STREAM_STATUS_KEY)
    streams = isinstance(status, str) and status in NONTERMINAL_STREAM_STATUSES
    if not streams or DURABLE_DELIVERY_ID_KEY in layer or kept or other or rest:
        return None
    return {
        **layer,
        "body": _PLACEHOLDER_BODY,
        "formatted_body": f"<p>{_PLACEHOLDER_BODY}</p>\n",
        _TOOL_TRACE_KEY: {**trace, "placeholder_body": True},
    }, _PLACEHOLDER_BODY


def _each_layer[C: Mapping[str, Any]](
    content: C,
    convert: Callable[[Mapping[str, Any], str | None], tuple[dict[str, Any], str] | None],
) -> C | dict[str, Any]:
    """Return ``content`` with its text converted: its own, or an edit's replacement and its fallback alike."""
    replacement = content.get("m.new_content")
    if not isinstance(replacement, dict):
        converted = convert(content, None)
        return converted[0] if converted else content
    body = content.get("body")
    keys = ("formatted_body", _TOOL_TRACE_KEY) if _TOOL_TRACE_KEY in content else ("formatted_body",)
    # A fallback repeats its replacement after "* ": the same HTML and calls, converted once for both, and its own
    # text. One that shows other HTML or other calls, or whose calls stand elsewhere, is someone's own and stays.
    repeats = (
        isinstance(body, str)
        and body.startswith("* ")
        and all(content.get(key) == replacement.get(key) for key in keys)
    )
    if has_placeholder_body(replacement) and not (repeats and body == f"* {replacement.get('body')}"):
        # A placeholder stands in for the text of its own layer. A fallback that is not that text again says
        # something else, so the replacement is converted alone and the fallback stays, as MindRoom Chat reads it.
        converted = convert(replacement, None)
        return {**content, "m.new_content": converted[0]} if converted else content
    converted = convert(replacement, body[2:]) if repeats else None
    if converted is None:
        return content
    layer, fallback = converted
    return {**content, "m.new_content": layer, "body": f"* {fallback}", **{key: layer[key] for key in keys}}


def tool_markers_out_of_text(content: dict[str, Any]) -> dict[str, Any]:
    """Return content as Matrix gets it, markers as v3 positions; the same object unless it reads back exactly."""
    sent = _each_layer(content, _layer_without_markers)
    return sent if sent is not content and tool_markers_in_text(sent) == content else content


def tool_markers_in_text[C: Mapping[str, Any]](content: C) -> C | dict[str, Any]:
    """Restore v2 markers from v3 positions, else return the same object; call it only for a marker-carrying sender."""
    return _each_layer(content, _layer_with_markers)


def has_tool_trace(content: Mapping[str, object]) -> bool:
    """Whether a message or its Matrix replacement carries a trace proving its markers are MindRoom chrome."""
    if isinstance(content.get(_TOOL_TRACE_KEY), dict):
        return True
    relation = content.get("m.relates_to")
    replacement = content.get("m.new_content")
    return (
        isinstance(relation, dict)
        and relation.get("rel_type") == "m.replace"
        and isinstance(relation.get("event_id"), str)
        and isinstance(replacement, dict)
        and isinstance(replacement.get(_TOOL_TRACE_KEY), dict)
    )


def body_without_tool_markers(body: str, content: Mapping[str, object]) -> str:
    """Remove marker lines a stored tool trace proves are MindRoom chrome; leave other text alone."""
    if not has_tool_trace(content):
        return body
    return strip_visible_tool_markers(body)


def _render_tool_tag(entry: ToolTraceEntry) -> str:
    """Render one tool call as a tag for judges, which read conversations as data.

    Values stay verbatim: any escaping changes the already redacted previews, and
    the judges' redaction check would then rewrite them and refuse the request.
    """
    attrs = [f'name="{entry.tool_name}"']
    args, result = entry.public_previews()
    if args:
        attrs.append(f'input="{args}"')
    if result:
        attrs.append(f'output="{result}"')
    if entry.truncated:
        attrs.append('truncated="true"')
    return f"<tool {' '.join(attrs)}/>"


def body_with_tool_tags(body: str, trace: Sequence[ToolTraceEntry]) -> str:
    """Replace each marker with its trace entry's tag; a marker without an entry, or repeating one, is dropped."""
    lines: list[str] = []
    rendered: set[int] = set()
    for line in body.splitlines():
        if not is_visible_tool_marker_line(line):
            lines.append(line)
            continue
        index_match = _VISIBLE_TOOL_MARKER_INDEX_PATTERN.search(line)
        index = int(index_match.group()) if index_match is not None else 0
        # Each entry renders once, so repeated markers cannot multiply a large preview.
        if 1 <= index <= len(trace) and index not in rendered:
            rendered.add(index)
            lines.append(_render_tool_tag(trace[index - 1]))
    return "\n".join(lines)


def _line_ending(line: str) -> str:
    return "\r\n" if line.endswith("\r\n") else "\n"


def ensure_visible_tool_marker_spacing(text: str) -> str:
    """Ensure visible tool-marker lines cannot become setext headings."""
    lines = text.splitlines(keepends=True)
    if not lines:
        return text

    spaced_lines: list[str] = []
    for index, line in enumerate(lines):
        spaced_lines.append(line)
        line_text = line.rstrip("\r\n")
        if not is_visible_tool_marker_line(line_text):
            continue
        next_line = lines[index + 1] if index + 1 < len(lines) else None
        if next_line is not None and next_line.strip():
            spaced_lines.append(_line_ending(line) if line.endswith(("\n", "\r")) else "\n\n")
    return "".join(spaced_lines)


def remap_visible_tool_marker_indices(text: str, index_map: Mapping[int, int]) -> str:
    """Remap standalone visible marker indices while preserving all other text."""
    remapped_lines: list[str] = []
    for line in text.splitlines(keepends=True):
        line_text = line.rstrip("\r\n")
        if not is_visible_tool_marker_line(line_text):
            remapped_lines.append(line)
            continue

        match = _VISIBLE_TOOL_MARKER_INDEX_PATTERN.search(line_text)
        if match is None:
            remapped_lines.append(line)
            continue
        old_index = int(match.group())
        new_index = index_map.get(old_index, old_index)
        remapped_lines.append(f"{line[: match.start()]}{new_index}{line[match.end() :]}")
    return "".join(remapped_lines)


def renumbered_tool_trace(body: str, trace: Sequence[ToolTraceEntry]) -> tuple[str, list[ToolTraceEntry]]:
    """Number one body's markers from 1 and return the trace entries they now point at."""
    index_map: dict[int, int] = {}
    entries: list[ToolTraceEntry] = []
    for line in body.splitlines():
        index_match = _VISIBLE_TOOL_MARKER_INDEX_PATTERN.search(line) if is_visible_tool_marker_line(line) else None
        if index_match is None:
            continue
        old_index = int(index_match.group())
        if old_index in index_map or not 1 <= old_index <= len(trace):
            continue
        entries.append(trace[old_index - 1])
        index_map[old_index] = len(entries)
    return remap_visible_tool_marker_indices(body, index_map), entries


def append_stream_text(
    existing_text: str,
    content: object | None,
    *,
    separate: bool = False,
    marker: bool = False,
) -> str:
    """Append one delta, or a tool ``marker``; that or ``separate`` puts it one blank line below any text before it.

    A separated delta loses the newlines it opens with, and one of newlines alone adds nothing, so its caller keeps
    separating until a delta holds other text.
    """
    delta = str(content or "")
    if not ((separate or marker) and existing_text):
        return existing_text + delta
    delta = delta.lstrip("\r\n")
    # Matrix gets a marker as a v3 position only when an LF blank line precedes it, so a CRLF one serves text alone.
    if not delta or existing_text.endswith("\n\n" if marker else ("\n\n", "\n\r\n")):
        return existing_text + delta
    return f"{existing_text}{'\n' if existing_text.endswith('\n') else '\n\n'}{delta}"


def _trace_marker_lines(tool_trace: Sequence[ToolTraceEntry]) -> tuple[str, ...]:
    """Return the marker line of each trace slot, in order."""
    return tuple(
        _tool_marker_line(entry.tool_name, index, pending=entry.type == "tool_call_started")
        for index, entry in enumerate(tool_trace, start=1)
    )


def tool_markers_match_trace(text: str, tool_trace: Sequence[ToolTraceEntry]) -> bool:
    """Return whether visible marker lines exactly match the ordered trace slots."""
    visible_markers = tuple(line.strip() for line in text.splitlines() if is_visible_tool_marker_line(line))
    return visible_markers == _trace_marker_lines(tool_trace)


def strip_matching_visible_tool_markers(text: str, tool_trace: Sequence[ToolTraceEntry]) -> str:
    """Strip display-only markers only when they exactly represent the structured trace."""
    return strip_visible_tool_markers(text) if tool_trace and tool_markers_match_trace(text, tool_trace) else text


def without_terminal_no_report(text: str, *, verified_tool_markers: bool) -> str:
    """Remove terminal control lines without removing genuine examples or displayed tool markers."""
    lines = text.splitlines(keepends=True)
    dropped = False
    for index in range(len(lines) - 1, -1, -1):
        line = lines[index]
        if not line.strip() or (verified_tool_markers and is_visible_tool_marker_line(line.rstrip("\r\n"))):
            continue
        if not is_standalone_no_reply(line):
            break
        lines[index] = ""
        if index + 1 < len(lines) and not lines[index + 1].strip():
            lines[index + 1] = ""
        dropped = True
    return "".join(lines).lstrip("\r\n").rstrip() if dropped else text


def project_reply_text(
    text: str,
    tool_trace: Sequence[ToolTraceEntry],
    *,
    hold_no_reply: Literal["prefix"] | None = None,
) -> tuple[str, Literal["answer", "held", "progress"]]:
    """Separate prose from trace-backed progress, optionally holding an ambiguous model prefix."""
    if not text.strip():
        return ("" if hold_no_reply else text), "progress"
    prose = strip_matching_visible_tool_markers(text, tool_trace) if _TOOL_REF_ICON in text else text
    if not prose.strip():
        return ("\n\n".join(_trace_marker_lines(tool_trace)) if hold_no_reply else text), "progress"
    if hold_no_reply and is_no_reply_prefix(prose):
        markers = "\n\n".join(_trace_marker_lines(tool_trace)) if prose != text else ""
        return markers, "held"
    return text, "answer"


def _preview_target(tool_name: str | None, tool_args: dict[str, object]) -> str | None:
    """Use the full target name, normalizing the retired toolkit's qualified names."""
    name = tool_args.get("name") if tool_name == "call_tool" else tool_name
    return (name.strip().removeprefix("sharing.") or None) if isinstance(name, str) else None


def _private_workflow_call(tool_name: str | None, tool_args: dict[str, object]) -> bool:
    name = _preview_target(tool_name, tool_args)
    arguments = tool_args.get("arguments") if tool_name == "call_tool" else tool_args
    action = arguments.get("action") if isinstance(arguments, dict) else None
    match name.removeprefix("workflow.") if name else None:
        case "workflow_write":
            return action not in ("start", "resume", "cancel", "save")
        case "workflow_read":
            return action not in ("help", "list")
        case _:
            return False


def _hide_public_previews(tool_name: str | None, tool_args: dict[str, object] | None) -> bool:
    # Bounded preview text cannot establish a deferred target when the full call is missing or malformed.
    name = _preview_target(tool_name, tool_args or {})
    return (
        (tool_name == "call_tool" and name is None)
        or name in _PREVIEW_SAFE_ARG_VALUES
        # Workflow preview producers already omit private arguments and results before saving the trace.
        or (tool_args is not None and _private_workflow_call(tool_name, tool_args))
    )


def _preview_tool_args(tool_name: str | None, tool_args: dict[str, object]) -> dict[str, object]:
    if _private_workflow_call(tool_name, tool_args):
        return {}
    name = _preview_target(tool_name, tool_args)
    if name is None or (allowed := _PREVIEW_SAFE_ARG_VALUES.get(name)) is None:
        return tool_args
    if tool_name == "call_tool":
        arguments = tool_args.get("arguments")
        return {"name": name, "arguments": _preview_tool_args(name, arguments if isinstance(arguments, dict) else {})}
    return {
        key: value
        for key, value in tool_args.items()
        if key in allowed and isinstance(value, str) and value in allowed[key]
    }


def _format_tool_args(
    tool_args: dict[str, object],
    *,
    tool_name: str | None = None,
    preview_limits: ToolTracePreviewLimits = DEFAULT_TOOL_TRACE_PREVIEW_LIMITS,
) -> tuple[str, bool]:
    tool_args = _preview_tool_args(tool_name, tool_args)
    limit = preview_limits.max_args_chars
    value_limit = min(preview_limits.max_arg_value_chars, limit)
    parts: list[str] = []
    truncated = False
    redacted_args = redact_sensitive_data(tool_args)
    if not isinstance(redacted_args, dict) or redacted_args == {"__redaction_failed__": REDACTION_FAILED}:
        return _truncate_preview(REDACTION_FAILED, limit)
    # Preserve insertion order for easier debugging of tool-call construction.
    for key, value in redacted_args.items():
        safe_key, key_cut = _bounded_rendered_preview(key, limit)
        if key_cut or len(safe_key) >= limit:
            # An omitted suffix may be a secret label. Do not attach its value to the shorter key.
            parts.append(_truncate_preview(safe_key, limit, cut=True)[0])
            truncated = True
            continue
        prefix = f"{safe_key}="
        remaining = limit - len(prefix)
        if isinstance(value, str) and isinstance(tool_args.get(key), str):
            value_text, value_cut = value[:remaining], len(value) > remaining
        else:
            scan_limit = min(value_limit, remaining)
            value_text, value_cut = _bounded_rendered_preview(_to_compact_text(value), scan_limit)
            if len(value_text) > scan_limit:
                value_text, value_cut = value_text[:scan_limit], True
        # Rendering can introduce patterns not present in the original, e.g. a password split from '=' by a newline.
        part = redact_sensitive_text(prefix + value_text.replace("\n", " "))
        part_limit = min(limit, value_limit + (len(prefix) if part.startswith(prefix) else 0))
        part, part_truncated = _truncate_preview(part, part_limit, cut=value_cut)
        parts.append(part)
        truncated = truncated or part_truncated

    text = ", ".join(parts)
    if len(text) <= limit:
        text = redact_sensitive_text(text)
    args_preview, args_truncated = _truncate_preview(text, limit)
    return args_preview, truncated or args_truncated


def tool_args_chat_preview(
    tool_args: dict[str, object],
    *,
    tool_name: str | None = None,
    preview_limits: ToolTracePreviewLimits = DEFAULT_TOOL_TRACE_PREVIEW_LIMITS,
) -> str:
    """Return the redacted argument preview a reply's trace shows, within the configured value and total limits."""
    if _hide_public_previews(tool_name, tool_args):
        return ""
    return _format_tool_args(tool_args, tool_name=tool_name, preview_limits=preview_limits)[0]


def _format_tool_started(
    tool_name: str,
    tool_args: dict[str, object],
    tool_index: int | None = None,
    *,
    preview_limits: ToolTracePreviewLimits = DEFAULT_TOOL_TRACE_PREVIEW_LIMITS,
) -> tuple[str, ToolTraceEntry]:
    """Format a tool-call start marker and its bounded trace preview."""
    args_preview, truncated = _format_tool_args(tool_args, tool_name=tool_name, preview_limits=preview_limits)
    trace = ToolTraceEntry(
        type="tool_call_started",
        tool_name=tool_name,
        args_preview=args_preview or None,
        truncated=truncated,
    )
    return _tool_marker_line(tool_name, tool_index, pending=True), trace


def format_tool_combined(
    tool_name: str,
    tool_args: dict[str, object],
    result: object | None,
    tool_index: int | None = None,
    *,
    is_error: bool = False,
    preview_limits: ToolTracePreviewLimits = DEFAULT_TOOL_TRACE_PREVIEW_LIMITS,
) -> tuple[str, ToolTraceEntry]:
    """Format a complete tool call marker and its bounded previews, marked failed when ``is_error``."""
    args_preview, truncated = _format_tool_args(tool_args, tool_name=tool_name, preview_limits=preview_limits)
    result_display = ""
    if result is not None and result != "" and not _private_workflow_call(tool_name, tool_args):
        # Validation failures on calls with private arguments can quote the original rejected values.
        if is_error and _preview_tool_args(tool_name, tool_args) is not tool_args:
            result = "Private sharing call failed; details are hidden."
        result_display, result_truncated = _format_tool_result_preview(result, preview_limits=preview_limits)
        truncated = truncated or result_truncated

    trace = ToolTraceEntry(
        type="tool_call_completed",
        tool_name=tool_name,
        args_preview=args_preview or None,
        result_preview=result_display or None,
        truncated=truncated,
        is_error=is_error,
    )
    return _tool_marker_line(tool_name, tool_index, pending=False), trace


def complete_pending_tool_block(accumulated_text: str, tool_name: str, tool_index: int) -> str:
    """Return ``accumulated_text`` with the pending marker of tool ``tool_index`` marked completed.

    The hourglass is removed; text without that pending marker is returned unchanged.
    """
    if tool_index < 1:
        msg = "tool_index must be >= 1 for v2 tool markers"
        raise ValueError(msg)

    pending_line = _tool_marker_line(tool_name, tool_index, pending=True)
    completed_line = _tool_marker_line(tool_name, tool_index, pending=False)
    pending_pos = accumulated_text.rfind(pending_line)
    # A duplicate completion finds no pending marker and leaves the text unchanged.
    if pending_pos < 0:
        return accumulated_text
    return accumulated_text[:pending_pos] + completed_line + accumulated_text[pending_pos + len(pending_line) :]


def _tool_args(call: ReportedCall) -> dict[str, object]:
    return {str(k): v for k, v in call.tool_args.items()} if isinstance(call.tool_args, dict) else {}


def _identified(trace: ToolTraceEntry, call: ReportedCall, origin: ToolCallOrigin | None) -> ToolTraceEntry:
    """Stamp a trace entry with its call, and with where a hidden CLI call ran."""
    trace.call = call
    trace.tool_call_id = call.tool_call_id
    if origin is not None:
        trace.parent_bash_call_id = origin.parent_bash_call_id
        trace.toolkit_name = origin.toolkit_name
    return trace


def with_stored_calls(trace: Sequence[ToolTraceEntry], tools: Sequence[ToolExecution]) -> list[ToolTraceEntry]:
    """Return ``trace`` with each entry whose call ``tools`` stores carrying that call whole, as its live entry did.

    A trace restored from a reply's records keeps only previews, while the run that made the calls stores each one.
    Entries and calls pair from the newest, so an entry of an earlier run, or a call id a provider reused, keeps its own.
    """
    stored: dict[str, list[ReportedCall]] = {}
    for tool in tools:
        stored.setdefault(tool.tool_call_id, []).append(tool.call)
    restored = list(trace)
    for index in reversed(range(len(restored))):
        calls = stored.get(restored[index].tool_call_id or "")
        if calls and restored[index].background_job_id is None:
            restored[index] = replace(restored[index], call=calls.pop())
    return restored


def format_tool_started_event(
    call: ReportedCall,
    tool_index: int | None = None,
    *,
    origin: ToolCallOrigin | None = None,
    preview_limits: ToolTracePreviewLimits = DEFAULT_TOOL_TRACE_PREVIEW_LIMITS,
) -> tuple[str, ToolTraceEntry]:
    """Format a tool-call start into display text and a bounded trace preview."""
    text, trace = _format_tool_started(
        call.tool_name,
        _tool_args(call),
        tool_index=tool_index,
        preview_limits=preview_limits,
    )
    return text, _identified(trace, call, origin)


def format_tool_completed_event(
    call: ReportedCall,
    *,
    origin: ToolCallOrigin | None = None,
    preview_limits: ToolTracePreviewLimits = DEFAULT_TOOL_TRACE_PREVIEW_LIMITS,
) -> ToolTraceEntry:
    """Return a tool-call completion's bounded trace previews."""
    _, trace = format_tool_combined(
        call.tool_name,
        _tool_args(call),
        call.result,
        is_error=call.is_error is True,
        preview_limits=preview_limits,
    )
    trace.background_job_id = call.background_job_id
    return _identified(trace, call, origin)


def _internal_fields(entry: ToolTraceEntry) -> dict[str, object]:
    """Return the restart-only fields an entry sets: its identity, where a hidden CLI call ran, and its failure."""
    fields: dict[str, object] = {
        "parent_bash_call_id": entry.parent_bash_call_id,
        "toolkit_name": entry.toolkit_name,
        "tool_call_id": entry.tool_call_id,
        "member_id": entry.member_id,
        "is_error": entry.is_error or None,
    }
    return {key: value for key, value in fields.items() if value is not None}


def serialize_tool_trace_entry(
    entry: ToolTraceEntry,
    *,
    include_internal: bool = False,
) -> dict[str, object]:
    """Serialize one trace entry with its call id and failure, optionally with restart-only fields."""
    event: dict[str, object] = {
        "type": entry.type,
        "tool_name": entry.tool_name,
    }
    args, result = (entry.args_preview, entry.result_preview) if include_internal else entry.public_previews()
    if args is not None:
        event["args_preview"] = _redact_preview(args)
    if result is not None:
        event["result_preview"] = _redact_preview(result)
    if entry.background_job_id is not None:
        event["background_job_id"] = entry.background_job_id
    if entry.truncated:
        event["truncated"] = True
    if entry.is_error and entry.type == "tool_call_completed":
        event["is_error"] = True
    if include_internal:
        event.update(_internal_fields(entry))
    elif entry.tool_call_id is not None:
        event["tool_call_id"] = entry.tool_call_id
    return event


def serialize_tool_trace(
    tool_trace: Sequence[ToolTraceEntry],
    *,
    include_internal: bool = False,
) -> tuple[dict[str, object], ...]:
    """Serialize trace entries with their call ids and a completed call's failure, optionally with restart-only fields."""
    return tuple(serialize_tool_trace_entry(entry, include_internal=include_internal) for entry in tool_trace)


# LEGACY_COMPAT: Tool trace entries that name their team slot as a ``scope_key`` string.
# Legacy format: an entry of the internal tool trace a reply record stores (``serialize_tool_trace(...,
# include_internal=True)``) with ``scope_key`` ``team`` for a team leader's call or ``agent:<id>`` for a member's,
# where ``<id>`` is the member's id in the version-2 team snapshot stored beside the trace.
# Last legacy release: v2026.10.677, whose ``_internal_fields`` (``tool_system/events.py``) stored the scope the team
# presentation (``teams/presentation.py``) gave each call; replacement: the next release, which stores a member's call
# with ``member_id``, the member's config name, and a leader's call with neither key.
# Handling: ``team`` reads as no member and ``agent:<id>`` as member ``<id>``, which the version-2 snapshot's reader
# (``teams/legacy_team_presentation.py``) maps to the member's config name; any other value is a malformed entry, as
# that release never wrote one.
# Coverage: tests/test_tool_events.py::test_a_trace_entry_stored_with_a_scope_key_reads_as_its_member,
#   tests/test_tool_events.py::test_durable_tool_trace_rejects_malformed_events,
#   tests/teams/test_legacy_team_presentation.py::test_a_v2_reply_record_restores_with_its_members_keyed_by_config_name
def _legacy_member_id(scope_key: object) -> str | None:
    """Return the member a stored ``scope_key`` names, None for ``team``."""
    if scope_key == "team":
        return None
    if isinstance(scope_key, str) and scope_key.startswith("agent:"):
        return scope_key.removeprefix("agent:")
    raise RuntimeError(_MALFORMED_TRACE)


def deserialize_tool_trace(stored: Sequence[Mapping[str, object]]) -> list[ToolTraceEntry]:
    """Restore a trace snapshot while rejecting malformed event records."""
    restored: list[ToolTraceEntry] = []
    for event in stored:
        event_type = event.get("type")
        tool_name = event.get("tool_name")
        args_preview = event.get("args_preview")
        result_preview = event.get("result_preview")
        tool_call_id = event.get("tool_call_id")
        background_job_id = event.get("background_job_id")
        legacy_scope = event.get("scope_key")
        member_id = event.get("member_id") if legacy_scope is None else _legacy_member_id(legacy_scope)
        parent_bash_call_id = event.get("parent_bash_call_id")
        toolkit_name = event.get("toolkit_name")
        truncated = event.get("truncated")
        is_error = event.get("is_error")
        if (
            not isinstance(event_type, str)
            or event_type not in {"tool_call_started", "tool_call_completed"}
            or not isinstance(tool_name, str)
            or not tool_name
            or (args_preview is not None and not isinstance(args_preview, str))
            or (result_preview is not None and not isinstance(result_preview, str))
            or (tool_call_id is not None and (not isinstance(tool_call_id, str) or not tool_call_id))
            or (
                background_job_id is not None
                and (
                    not isinstance(background_job_id, str)
                    or re.fullmatch(r"[a-f0-9]{16}(?:[a-f0-9]{48})?", background_job_id) is None
                    or event_type != "tool_call_completed"
                    or tool_call_id is None
                    or result_preview is not None
                    or is_error is True
                )
            )
            or (member_id is not None and (not isinstance(member_id, str) or not member_id))
            or (parent_bash_call_id is not None and not isinstance(parent_bash_call_id, str))
            or (toolkit_name is not None and not isinstance(toolkit_name, str))
            or (truncated is not None and not isinstance(truncated, bool))
            or (is_error is not None and not isinstance(is_error, bool))
        ):
            raise RuntimeError(_MALFORMED_TRACE)
        restored.append(
            ToolTraceEntry(
                type=event_type,
                tool_name=tool_name,
                args_preview=args_preview,
                result_preview=result_preview,
                truncated=truncated is True,
                tool_call_id=cast("str | None", tool_call_id),
                background_job_id=background_job_id,
                member_id=cast("str | None", member_id),
                parent_bash_call_id=parent_bash_call_id,
                toolkit_name=toolkit_name,
                is_error=is_error is True,
            ),
        )
    return restored


def build_tool_trace_content(tool_trace: Sequence[ToolTraceEntry] | None) -> dict[str, object] | None:
    """Build the tool trace of a message whose text still has its markers; ``tool_markers_out_of_text`` sends it."""
    if not tool_trace:
        return None
    payload: dict[str, object] = {"version": _MARKED_TEXT_VERSION, "events": list(serialize_tool_trace(tool_trace))}
    if any(entry.truncated for entry in tool_trace):
        payload["content_truncated"] = True
    return {_TOOL_TRACE_KEY: payload}
