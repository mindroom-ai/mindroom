"""What one agent or team reply shows, and how its terminal writes render.

A reply is one Matrix event that several execution spans write over time: the
turn that starts it, a restart's replay, an approval resume, an edit
regeneration. Its presentation is therefore a sequence of segments rather than
one string, so a later span can continue below an earlier one, a note can be
placed between them, and the tool markers of every segment can be numbered
across the whole reply.

Rendering is pure. It decides the body text, the visible tool trace, and the
terminal ``io.mindroom.stream_status`` value for one write; the delivery layer
turns that into Matrix content with the same formatting helpers every other
message uses.
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass, replace
from enum import Enum
from typing import TYPE_CHECKING, Any, Literal, cast

from mindroom.legacy_streaming import has_legacy_terminal_suffix, strip_legacy_terminal_suffixes
from mindroom.reply_lifecycle import NoteKind
from mindroom.tool_system.events import (
    ToolTraceEntry,
    complete_pending_tool_block,
    deserialize_tool_trace,
    project_reply_text,
    remap_visible_tool_marker_indices,
    serialize_tool_trace,
)
from mindroom.turn_restrictions import UNRESTRICTED, TurnRestrictions, parse_turn_restrictions

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

__all__ = [
    "AGENT_PLACEHOLDER",
    "INTERRUPTED_RESPONSE_NOTE",
    "PROGRESS_PLACEHOLDER",
    "STREAM_ERROR_RESPONSE_NOTE",
    "TEAM_PLACEHOLDER",
    "TEAM_PROGRESS_PLACEHOLDER",
    "Presentation",
    "ProgressPermission",
    "RenderedReply",
    "Segment",
    "after_restart",
    "clean_partial_reply_text",
    "continued_by",
    "current_answer",
    "decode_presentation",
    "encode_presentation",
    "format_error_note",
    "is_interrupted_partial_reply",
    "note_segment",
    "pending_span_ids",
    "project_active_answer",
    "project_answer",
    "render",
    "render_body",
    "render_stream_body",
    "restart_note",
    "with_answer",
    "with_display_body",
    "with_trailing_note",
]

PROGRESS_PLACEHOLDER = "Thinking..."
TEAM_PROGRESS_PLACEHOLDER = "🤝 Team Response: Thinking..."
_CANCELLED_RESPONSE_NOTE = "**[Response cancelled by user]**"
INTERRUPTED_RESPONSE_NOTE = "**[Response interrupted]**"
_RESTART_INTERRUPTED_RESPONSE_NOTE = "**[Response interrupted by service restart]**"
_CONFIG_CHANGE_INTERRUPTED_RESPONSE_NOTE = "**[Response interrupted: agent restarted to apply a config change]**"
STREAM_ERROR_RESPONSE_NOTE = "**[Response interrupted by an error"
_INTERRUPTED_TOOL_RESULT_PREVIEW = "Interrupted before returning a result; outcome unknown."


def _format_stream_error_note(error: Exception | str) -> str:
    """Return a concise user-facing note for stream-time exceptions."""
    normalized_error = " ".join(str(error).split())
    if not normalized_error:
        return f"{STREAM_ERROR_RESPONSE_NOTE}. Please retry.]**"
    if len(normalized_error) > 220:
        normalized_error = f"{normalized_error[:219]}…"
    return f"{STREAM_ERROR_RESPONSE_NOTE}: {normalized_error}]**"


# The notes that end a reply a Stop, a restart, or an interruption cut short, in the order their stripping checks them.
_PARTIAL_REPLY_NOTES = (
    _CANCELLED_RESPONSE_NOTE,
    INTERRUPTED_RESPONSE_NOTE,
    _RESTART_INTERRUPTED_RESPONSE_NOTE,
    _CONFIG_CHANGE_INTERRUPTED_RESPONSE_NOTE,
)


def is_interrupted_partial_reply(text: object) -> bool:
    """Return True when text carries a terminal interrupted partial-reply marker."""
    if not isinstance(text, str):
        return False
    trimmed_text = text.rstrip()
    return (
        has_legacy_terminal_suffix(trimmed_text)
        or trimmed_text.endswith(_PARTIAL_REPLY_NOTES)
        or (STREAM_ERROR_RESPONSE_NOTE in trimmed_text)
    )


def clean_partial_reply_text(text: str) -> str:
    """Strip partial-reply status notes from persisted text."""
    cleaned = strip_legacy_terminal_suffixes(text.rstrip())

    while True:
        matched = next((marker for marker in _PARTIAL_REPLY_NOTES if cleaned.endswith(marker)), None)
        if matched is None:
            break
        cleaned = cleaned[: -len(matched)].rstrip()

    if STREAM_ERROR_RESPONSE_NOTE in cleaned:
        cleaned = cleaned.split(STREAM_ERROR_RESPONSE_NOTE, 1)[0].rstrip()

    if cleaned in {PROGRESS_PLACEHOLDER, TEAM_PROGRESS_PLACEHOLDER} or not any(char.isalnum() for char in cleaned):
        return ""
    return cleaned


class ProgressPermission(Enum):
    """What a reply's records allow for one direct progress edit."""

    SEND = "send"
    # An earlier durable write of the reply is unresolved, and a later edit shows this progress; or a Stop is
    # recorded, and its note is the only write left.
    DEFER = "defer"
    REFUSE = "refuse"


_PRESENTATION_VERSION = 1
AGENT_PLACEHOLDER = PROGRESS_PLACEHOLDER
TEAM_PLACEHOLDER = TEAM_PROGRESS_PLACEHOLDER
_DELIVERY_FAILED_NOTE = "Response delivery failed. Please retry."
_APPROVAL_START_FAILED_NOTE = "Tool approval could not be started. Please try again."
# A tool may have posted the answer already, so the note says only that the turn ended.
_NOTHING_TO_SHOW_NOTE = "Done."


def format_error_note(error: object) -> str:
    """Return the note a stream ended by an exception shows."""
    return _format_stream_error_note(str(error))


_FIXED_NOTE_TEXTS = {
    NoteKind.RESTART: _RESTART_INTERRUPTED_RESPONSE_NOTE,
    NoteKind.CANCELLED: _CANCELLED_RESPONSE_NOTE,
    NoteKind.INTERRUPTED: INTERRUPTED_RESPONSE_NOTE,
    NoteKind.DELIVERY_FAILED: _DELIVERY_FAILED_NOTE,
    NoteKind.APPROVAL_FAILED: _APPROVAL_START_FAILED_NOTE,
    NoteKind.NOTHING_TO_SHOW: _NOTHING_TO_SHOW_NOTE,
}


@dataclass(frozen=True, slots=True)
class Segment:
    """An answer, its visible progress without prose, or a lifecycle note."""

    kind: Literal["answer", "progress", "note"]
    text: str
    span_id: str | None = None
    # Visible trace as collected; marker indices in ``text`` count from one within this segment.
    tool_trace: tuple[ToolTraceEntry, ...] = ()
    # A team document's restorable state; ``text`` is its rendered body.
    team_state: Mapping[str, object] | None = None
    note: NoteKind | None = None
    # Aligned with tool_trace when a frozen display needs to reconcile pending cards from several spans.
    trace_span_ids: tuple[str | None, ...] = ()

    def __post_init__(self) -> None:
        """Reject segments that mix answer and note fields."""
        if (self.kind == "note") != (self.note is not None):
            msg = "A note segment carries a note kind and an answer segment carries none"
            raise ValueError(msg)


def note_segment(kind: NoteKind, text: str | None = None) -> Segment:
    """Return one note segment, with the fixed text of its kind unless one is given."""
    resolved = text if text is not None else _FIXED_NOTE_TEXTS.get(kind)
    if resolved is None:
        msg = f"Note kind {kind.value!r} needs explicit text"
        raise ValueError(msg)
    return Segment(kind="note", text=resolved, note=kind)


def restart_note(*, config_change: bool = False) -> Segment:
    """Return the note of a reply a restart cut short, which names a config reload that replaced only its agent."""
    return note_segment(NoteKind.RESTART, _CONFIG_CHANGE_INTERRUPTED_RESPONSE_NOTE if config_change else None)


@dataclass(frozen=True, slots=True)
class Presentation:
    """Everything a reply shows, as structured segments."""

    segments: tuple[Segment, ...] = ()
    trailing_note: Segment | None = None
    placeholder: str = AGENT_PLACEHOLDER
    show_tool_calls: bool = True
    # Frozen provisional, status-less io.mindroom.ai_run payload last shown on this reply.
    ai_run: Mapping[str, Any] | None = None
    turn_restrictions: TurnRestrictions = UNRESTRICTED
    # The original command's mention pills, not the names displayed when a reaction reruns the reply.
    mention_names: tuple[str, ...] = ()
    # Verified author of a marked handoff; a rerun keeps it after the source journal payload is cleared.
    handoff_author_id: str | None = None

    def __post_init__(self) -> None:
        """Keep the trailing note a note and never carry the turn's allowance into its output."""
        if self.trailing_note is not None and self.trailing_note.kind != "note":
            msg = "A reply's trailing note must be a note segment"
            raise ValueError(msg)
        derived = self.turn_restrictions.derived()
        if derived is not self.turn_restrictions:
            object.__setattr__(self, "turn_restrictions", derived)

    def with_turn_restrictions(self, *restrictions: TurnRestrictions) -> Presentation:
        """Keep denials from the turn and any work this reply retains."""
        combined = TurnRestrictions.combine((self.turn_restrictions, *restrictions)).derived()
        return self if combined == self.turn_restrictions else replace(self, turn_restrictions=combined)


@dataclass(frozen=True, slots=True)
class RenderedReply:
    """The body, trace, and terminal status one write of a reply carries."""

    body: str
    tool_trace: tuple[ToolTraceEntry, ...]
    stream_status: Literal["completed", "cancelled", "error"]


def _combined(segments: Sequence[Segment], placeholder: str) -> tuple[str, tuple[ToolTraceEntry, ...]]:
    """Join segments into one body, numbering each segment's tool markers after the earlier ones."""
    parts: list[str] = []
    trace: list[ToolTraceEntry] = []
    for segment in segments:
        text = segment.text
        if segment.tool_trace:
            offset = len(trace)
            if offset:
                text = remap_visible_tool_marker_indices(
                    text,
                    {index: index + offset for index in range(1, len(segment.tool_trace) + 1)},
                )
            trace.extend(segment.tool_trace)
        stripped = text.rstrip()
        if segment.kind != "note" and stripped == placeholder:
            continue
        if stripped:
            parts.append(stripped)
    return "\n\n".join(parts), tuple(trace)


def render_body(presentation: Presentation) -> tuple[str, tuple[ToolTraceEntry, ...]]:
    """Return the full body and visible trace the reply shows, or its placeholder when empty."""
    body, trace = _combined(presentation.segments, presentation.placeholder)
    note = presentation.trailing_note
    if note is not None and (note.note is not NoteKind.APPROVAL_WAIT or not body):
        # A paused reply keeps showing its answer; the wait text appears only
        # when there is nothing else to show.
        body = f"{body}\n\n{note.text}" if body else note.text
    return (body or presentation.placeholder), trace


def _entry_span_id(segment: Segment, index: int) -> str | None:
    return segment.trace_span_ids[index] if index < len(segment.trace_span_ids) else segment.span_id


def with_display_body(presentation: Presentation, body: str, trace: tuple[ToolTraceEntry, ...]) -> Presentation:
    """Freeze a whole display body separately from the canonical segments that produced it."""
    trace_span_ids: tuple[str | None, ...] = ()
    if any(entry.type == "tool_call_started" for entry in trace):
        source_spans = tuple(
            _entry_span_id(segment, index)
            for segment in presentation.segments
            for index in range(len(segment.tool_trace))
        )
        if len(source_spans) == len(trace) and any(span_id is not None for span_id in source_spans):
            trace_span_ids = source_spans
    segment = Segment(kind="answer", text=body, tool_trace=trace, trace_span_ids=trace_span_ids)
    return replace(presentation, segments=(segment,), trailing_note=None)


def render_stream_body(
    presentation: Presentation,
    span: Segment,
    *,
    has_base: bool,
) -> tuple[str, tuple[ToolTraceEntry, ...]]:
    """Render the entire streamed answer without trimming the active span's open end."""
    if not has_base:
        return span.text, span.tool_trace
    body, trace = render_body(presentation)
    stripped = span.text.rstrip()
    if (
        presentation.trailing_note is None
        and presentation.segments
        and presentation.segments[-1] is span
        and stripped
        and stripped != presentation.placeholder
    ):
        body += span.text[len(stripped) :]
    return body, trace


def _terminal_status(state: str) -> Literal["completed", "cancelled", "error"]:
    if state == "completed":
        return "completed"
    if state == "cancelled":
        return "cancelled"
    if state == "failed":
        return "error"
    msg = f"No terminal wire status for reply state {state!r}"
    raise ValueError(msg)


def render(presentation: Presentation, *, state: str) -> RenderedReply:
    """Render a terminal write of a reply, or a note it owes, for the reply's state."""
    body, trace = render_body(presentation)
    return RenderedReply(
        body=body,
        tool_trace=trace if presentation.show_tool_calls else (),
        stream_status=_terminal_status(state),
    )


def pending_span_ids(presentation: Presentation) -> tuple[str, ...]:
    """Return the spans whose presentation still shows a pending tool card."""
    return tuple(
        dict.fromkeys(
            span_id
            for segment in presentation.segments
            for index, entry in enumerate(segment.tool_trace)
            if entry.type == "tool_call_started" and (span_id := _entry_span_id(segment, index)) is not None
        ),
    )


def with_trailing_note(
    presentation: Presentation,
    note: Segment,
    *,
    recorded_by_span: Mapping[str, Sequence[ToolTraceEntry]] | None = None,
) -> Presentation:
    """Return the presentation with its trailing note replaced.

    A note other than the approval wait ends the reply's work, so its running calls stop showing as running.
    """
    if note.note is not NoteKind.APPROVAL_WAIT:
        records = recorded_by_span or {}
        presentation = replace(
            presentation,
            segments=tuple(_cut_short(segment, recorded_by_span=records) for segment in presentation.segments),
        )
    return replace(presentation, trailing_note=note)


def _cut_short(work: Segment, *, recorded_by_span: Mapping[str, Sequence[ToolTraceEntry]]) -> Segment:
    """Resolve a stopped segment's pending cards using recorded results, or mark their outcomes unknown.

    A later attempt is told about them only from the reply's tool-call records, which keep a recorded call as started.
    """
    if not any(entry.type == "tool_call_started" for entry in work.tool_trace):
        return work
    # Providers can reuse IDs within a span; only reconcile keys that identify one call in both traces.
    shown_keys = tuple(
        (_entry_span_id(work, index), entry.tool_name, entry.tool_call_id)
        for index, entry in enumerate(work.tool_trace)
    )
    shown_counts = Counter(shown_keys)
    completed_calls: dict[tuple[str | None, str, str | None], ToolTraceEntry] = {}
    for span_id in {span_id for span_id, _, _ in shown_keys if span_id is not None}:
        recorded = recorded_by_span.get(span_id, ())
        recorded_counts = Counter((entry.tool_name, entry.tool_call_id) for entry in recorded)
        for entry in recorded:
            tool_key = (entry.tool_name, entry.tool_call_id)
            shown_key = (span_id, *tool_key)
            if (
                entry.type == "tool_call_completed"
                and entry.tool_call_id is not None
                and recorded_counts[tool_key] == shown_counts[shown_key] == 1
            ):
                completed_calls[shown_key] = entry
    text = work.text
    trace = list(work.tool_trace)
    for index, entry in enumerate(work.tool_trace):
        if entry.type == "tool_call_started":
            text = complete_pending_tool_block(text, entry.tool_name, index + 1)
            completed = completed_calls.get(shown_keys[index])
            if completed is None:
                is_error = True
                result_preview = entry.result_preview or _INTERRUPTED_TOOL_RESULT_PREVIEW
                truncated = entry.truncated
            else:
                is_error = completed.is_error
                result_preview = completed.result_preview
                truncated = entry.truncated or completed.truncated
            trace[index] = replace(
                entry,
                type="tool_call_completed",
                is_error=is_error,
                result_preview=result_preview,
                truncated=truncated,
                background_job_id=None if completed is None else completed.background_job_id,
                started_at=None,
            )
    return replace(work, text=text, tool_trace=tuple(trace), trace_span_ids=())


def after_restart(
    possibly_shown: Presentation,
    *,
    config_change: bool = False,
    recorded_by_span: Mapping[str, Sequence[ToolTraceEntry]] | None = None,
) -> Presentation:
    """Continue below the shown work, keeping earlier notes between answers, not in them."""
    work: list[Segment] = []
    records = recorded_by_span or {}
    for segment in possibly_shown.segments:
        if segment.kind == "note":
            work.append(segment)
            continue
        text = segment.text.rstrip()
        if text == possibly_shown.placeholder:
            text = ""
        if text or segment.tool_trace:
            work.append(_cut_short(replace(segment, text=text), recorded_by_span=records))
    # If the last replay showed nothing, replace its note rather than stacking another beneath it.
    while work and work[-1].kind == "note":
        work.pop()
    if not work:
        return replace(possibly_shown, segments=(), trailing_note=None, ai_run=None)
    return replace(possibly_shown, segments=(*work, restart_note(config_change=config_change)), trailing_note=None)


def with_answer(presentation: Presentation, answer: Segment) -> Presentation:
    """Set this span's answer, preserving a continued answer during approval resume until there is output.

    Blank text without trace or team state is not output. An empty team state still counts.
    """
    if answer.kind == "note":
        msg = "Only an answer segment can be a span's answer"
        raise ValueError(msg)
    if not answer.text.strip() and not answer.tool_trace and answer.team_state is None:
        return presentation
    segments = list(presentation.segments)
    if segments and segments[-1].kind != "note" and segments[-1].span_id == answer.span_id:
        segments[-1] = answer
    else:
        segments.append(answer)
    return replace(presentation, segments=tuple(segments))


def current_answer(presentation: Presentation, span_id: str | None) -> Segment | None:
    """Return the answer segment a span is still writing, if the reply ends with one."""
    if presentation.segments and presentation.segments[-1].kind != "note":
        last = presentation.segments[-1]
        if span_id is None or last.span_id == span_id:
            return last
    return None


def project_answer(answer: Segment, *, hold_no_reply: Literal["prefix"] | None = None) -> Segment:
    """Give a visible segment its kind before delivery or checkpointing."""
    text, kind = project_reply_text(answer.text, answer.tool_trace, hold_no_reply=hold_no_reply)
    return replace(answer, text=text, kind="answer" if kind == "answer" else "progress")


def project_active_answer(
    presentation: Presentation,
    span_id: str,
    *,
    hold_no_reply: Literal["prefix"] | None = "prefix",
) -> Presentation:
    """Project the current answer, leaving earlier segments intact."""
    answer = current_answer(presentation, span_id)
    if answer is None or (shown := project_answer(answer, hold_no_reply=hold_no_reply)) == answer:
        return presentation
    return replace(presentation, segments=(*presentation.segments[:-1], shown))


def continued_by(presentation: Presentation, span_id: str) -> Presentation:
    """Hand the reply's last answer segment to a span that continues it, as an approval resume does."""
    last = current_answer(presentation, None)
    if last is None:
        return replace(presentation, trailing_note=None)
    return replace(
        presentation,
        segments=(*presentation.segments[:-1], replace(last, span_id=span_id)),
        trailing_note=None,
    )


# ---------------------------------------------------------------------------
# Codec


def _encode_segment(segment: Segment) -> dict[str, object]:
    encoded: dict[str, object] = {"kind": segment.kind, "text": segment.text}
    if segment.kind == "progress":
        # v1 readers ignore the subtype and render the same text and trace as an answer.
        encoded.update(kind="answer", subtype="progress")
    if segment.span_id is not None:
        encoded["span_id"] = segment.span_id
    if segment.tool_trace:
        encoded["tool_trace"] = list(serialize_tool_trace(segment.tool_trace, include_internal=True))
    if segment.trace_span_ids:
        encoded["trace_span_ids"] = segment.trace_span_ids
    if segment.team_state is not None:
        encoded["team_state"] = dict(segment.team_state)
    if segment.note is not None:
        encoded["note"] = segment.note.value
    return encoded


def _decode_segment(raw: object) -> Segment:
    if not isinstance(raw, dict):
        msg = "Stored reply segment is not an object"
        raise TypeError(msg)
    item = cast("dict[str, object]", raw)
    kind = item.get("kind")
    text = item.get("text")
    span_id = item.get("span_id")
    trace = item.get("tool_trace", [])
    trace_span_ids = item.get("trace_span_ids", [])
    team_state = item.get("team_state")
    note = item.get("note")
    if (
        kind not in {"answer", "note"}
        or not isinstance(text, str)
        or (span_id is not None and not isinstance(span_id, str))
        or not isinstance(trace, list)
        or not isinstance(trace_span_ids, list)
        or not all(span is None or isinstance(span, str) for span in trace_span_ids)
        or (team_state is not None and not isinstance(team_state, dict))
        or (note is not None and not isinstance(note, str))
    ):
        msg = "Stored reply segment is malformed"
        raise TypeError(msg)
    return Segment(
        kind="progress"
        if kind == "answer" and item.get("subtype") == "progress"
        else cast("Literal['answer', 'note']", kind),
        text=text,
        span_id=span_id,
        tool_trace=tuple(deserialize_tool_trace(cast("list[Mapping[str, object]]", trace))),
        team_state=cast("dict[str, object] | None", team_state),
        note=NoteKind(note) if note is not None else None,
        trace_span_ids=tuple(trace_span_ids),
    )


def encode_presentation(presentation: Presentation) -> str:
    """Serialize one presentation for the reply store."""
    encoded: dict[str, object] = {
        "version": _PRESENTATION_VERSION,
        "segments": [_encode_segment(segment) for segment in presentation.segments],
        "placeholder": presentation.placeholder,
        "show_tool_calls": presentation.show_tool_calls,
    }
    if presentation.trailing_note is not None:
        encoded["trailing_note"] = _encode_segment(presentation.trailing_note)
    if presentation.ai_run is not None:
        encoded["ai_run"] = dict(presentation.ai_run)
    if presentation.mention_names:
        encoded["mention_names"] = presentation.mention_names
    if presentation.handoff_author_id is not None:
        encoded["handoff_author_id"] = presentation.handoff_author_id
    if (restrictions := presentation.turn_restrictions.to_dict()) is not None:
        encoded["turn_restrictions"] = restrictions
    return json.dumps(encoded, ensure_ascii=True, separators=(",", ":"), sort_keys=True)


def decode_presentation(stored: str) -> Presentation:
    """Restore one stored presentation, rejecting unknown versions."""
    raw = json.loads(stored)
    if not isinstance(raw, dict):
        msg = "Stored reply presentation is not an object"
        raise TypeError(msg)
    data = cast("dict[str, object]", raw)
    if data.get("version") != _PRESENTATION_VERSION:
        msg = f"Unsupported reply presentation version {data.get('version')!r}"
        raise ValueError(msg)
    segments = data.get("segments")
    placeholder = data.get("placeholder")
    show_tool_calls = data.get("show_tool_calls")
    trailing = data.get("trailing_note")
    ai_run = data.get("ai_run")
    mention_names = data.get("mention_names", [])
    handoff_author_id = data.get("handoff_author_id")
    if (
        not isinstance(segments, list)
        or not isinstance(placeholder, str)
        or not isinstance(show_tool_calls, bool)
        or not isinstance(mention_names, list)
        or not all(isinstance(name, str) for name in mention_names)
        or (ai_run is not None and not isinstance(ai_run, dict))
        or (handoff_author_id is not None and not isinstance(handoff_author_id, str))
    ):
        msg = "Stored reply presentation is malformed"
        raise TypeError(msg)
    return Presentation(
        segments=tuple(_decode_segment(segment) for segment in segments),
        trailing_note=_decode_segment(trailing) if trailing is not None else None,
        placeholder=placeholder,
        show_tool_calls=show_tool_calls,
        mention_names=tuple(mention_names),
        handoff_author_id=handoff_author_id,
        ai_run=cast("dict[str, Any] | None", ai_run),
        # An absent field has no denials; a present null is malformed just like any other invalid payload.
        turn_restrictions=(
            parse_turn_restrictions(data["turn_restrictions"]) if "turn_restrictions" in data else UNRESTRICTED
        ),
    )
