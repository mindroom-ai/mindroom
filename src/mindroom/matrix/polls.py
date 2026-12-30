"""Wire payloads and deterministic reduction for native Matrix polls (MSC3381)."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from secrets import token_hex
from typing import TYPE_CHECKING

from mindroom.matrix.event_types import (
    POLL_RESPONSE_EVENT_TYPES,
    POLL_START_EVENT_TYPES,
    STABLE_POLL_END_TYPE,
    STABLE_POLL_RESPONSE_TYPE,
    STABLE_POLL_START_TYPE,
    UNSTABLE_POLL_END_TYPE,
    UNSTABLE_POLL_START_TYPE,
    is_timeline_event,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable

__all__ = [
    "PollAnswer",
    "PollKind",
    "PollRelationEvent",
    "PollStart",
    "PollState",
    "build_poll_edit_content",
    "build_poll_end_content",
    "build_poll_start_content",
    "derive_poll_state",
    "format_poll_context_summary",
    "format_poll_end_summary",
    "is_poll_end_for",
    "new_answer_id",
    "parse_poll_replacement",
    "parse_poll_response_content",
    "parse_poll_start_content",
    "parse_poll_start_event_content",
    "poll_relation_type",
    "validate_poll_draft",
]

_MIN_ANSWERS = 2
_MAX_AUTHOR_ANSWERS = 10
_MAX_INCOMING_ANSWERS = 20
_MAX_SAFE_INTEGER = (1 << 53) - 1
_UNSTABLE_TEXT = ("org.matrix.msc1767.text", "m.text")
_UNSTABLE_MESSAGE = ("org.matrix.msc1767.message", "m.message")


class PollKind(StrEnum):
    """Whether results are visible before the poll ends."""

    DISCLOSED = "disclosed"
    UNDISCLOSED = "undisclosed"


@dataclass(frozen=True, slots=True)
class PollAnswer:
    """An option's opaque wire ID and human-readable text."""

    id: str
    text: str


@dataclass(frozen=True, slots=True)
class PollStart:
    """The definition of a poll at one revision."""

    question: str
    answers: tuple[PollAnswer, ...]
    kind: PollKind = PollKind.DISCLOSED
    max_selections: int = 1
    event_type: str = UNSTABLE_POLL_START_TYPE


@dataclass(frozen=True, slots=True)
class PollRelationEvent:
    """A readable timeline event; the same envelope is used for the poll root."""

    event_id: str
    sender: str
    origin_server_ts: int
    event_type: str
    content: Mapping[str, object]

    @classmethod
    def from_source(cls, source: Mapping[str, object]) -> PollRelationEvent | None:
        """Read a timeline envelope, excluding redacted or contentless events."""
        unsigned = source.get("unsigned")
        if (
            not is_timeline_event(source)
            or "redacted_because" in source
            or (isinstance(unsigned, Mapping) and "redacted_because" in unsigned)
            or not isinstance(event_id := source.get("event_id"), str)
            or not event_id
            or not isinstance(sender := source.get("sender"), str)
            or not sender
            or type(ts := source.get("origin_server_ts")) is not int
            or not isinstance(event_type := source.get("type"), str)
            or not isinstance(content := source.get("content"), Mapping)
            or not content
        ):
            return None
        return cls(event_id, sender, ts, event_type, content)

    @property
    def order(self) -> tuple[int, str]:
        """Order events consistently even on a timestamp tie."""
        return self.origin_server_ts, self.event_id


@dataclass(frozen=True, slots=True)
class PollState:
    """The effective definition, response tally and read completeness."""

    start: PollStart
    ended: bool
    end_event_id: str | None
    show_results: bool
    has_responses: bool
    total_voters: int
    counts: Mapping[str, int]
    winner_ids: tuple[str, ...]
    unreadable_count: int
    unreadable_edit: bool
    complete: bool


def _read_text(content: object, *, stable: bool) -> str:
    if not isinstance(content, Mapping):
        return ""
    if not stable:
        for key in _UNSTABLE_TEXT:
            if isinstance(text := content.get(key), str) and text.strip():
                return text.strip()
    for key in ("m.text",) if stable else _UNSTABLE_MESSAGE:
        if not isinstance(messages := content.get(key), list):
            continue
        for message in messages:
            if (
                isinstance(message, Mapping)
                and message.get("mimetype", "text/plain") == "text/plain"
                and isinstance(body := message.get("body"), str)
                and body.strip()
            ):
                return body.strip()
    return ""


def parse_poll_start_content(content: Mapping[str, object], event_type: str) -> PollStart | None:
    """Parse the event's wire namespace, reading at most twenty options."""
    if event_type not in POLL_START_EVENT_TYPES:
        return None
    # Besides the MSC3381 blocks, Matrix JS SDK clients use the older payload under the named event type.
    stable_blocks = event_type == STABLE_POLL_START_TYPE and "m.poll" in content
    record = content.get("m.poll" if stable_blocks else event_type)
    return _parse_start(record, event_type, stable_blocks=stable_blocks) if isinstance(record, Mapping) else None


def parse_poll_start_event_content(content: Mapping[str, object], event_type: str) -> PollStart | None:
    """Read a start or a replacement, never treating an edit's fallback as its definition."""
    relation = content.get("m.relates_to")
    if isinstance(relation, Mapping) and relation.get("rel_type") == "m.replace":
        if not isinstance(relation.get("event_id"), str) or not relation["event_id"]:
            return None
        replacement = content.get("m.new_content")
        if not isinstance(replacement, Mapping):
            return None
        content = replacement
    return parse_poll_start_content(content, event_type)


def _parse_start(record: Mapping[str, object], event_type: str, *, stable_blocks: bool) -> PollStart | None:
    question = _read_text(record.get("question"), stable=stable_blocks)
    if not question or not isinstance(options := record.get("answers"), list) or not options:
        return None
    answers: list[PollAnswer] = []
    ids: set[str] = set()
    id_key = "m.id" if stable_blocks else "id"
    for option in options[:_MAX_INCOMING_ANSWERS]:
        if (
            not isinstance(option, Mapping)
            or not isinstance(answer_id := option.get(id_key), str)
            or not answer_id
            or answer_id in ids
            or not (text := _read_text(option, stable=stable_blocks))
        ):
            return None
        answers.append(PollAnswer(answer_id, text))
        ids.add(answer_id)
    maximum = record.get("max_selections")
    limit = min(maximum, len(answers)) if type(maximum) is int and 0 < maximum <= _MAX_SAFE_INTEGER else 1
    namespace = (
        "m" if stable_blocks else "m.poll" if event_type == STABLE_POLL_START_TYPE else "org.matrix.msc3381.poll"
    )
    kind = PollKind.DISCLOSED if record.get("kind") == f"{namespace}.disclosed" else PollKind.UNDISCLOSED
    return PollStart(question, tuple(answers), kind, limit, event_type)


def parse_poll_response_content(content: Mapping[str, object], event_type: str) -> list[str] | None:
    """Distinguish a string-array response (including retraction) from malformed content."""
    if event_type == STABLE_POLL_RESPONSE_TYPE and "m.selections" in content:
        answers = content["m.selections"]
    elif event_type in POLL_RESPONSE_EVENT_TYPES and isinstance(record := content.get(event_type), Mapping):
        answers = record.get("answers")
    else:
        return None
    return list(answers) if isinstance(answers, list) and all(isinstance(answer, str) for answer in answers) else None


def validate_poll_draft(draft: PollStart) -> None:
    """Raise ValueError when a draft cannot be authored."""
    if not draft.question.strip():
        msg = "A non-blank question is required."
        raise ValueError(msg)
    if not _MIN_ANSWERS <= len(draft.answers) <= _MAX_AUTHOR_ANSWERS:
        msg = "A poll must have 2-10 answers."
        raise ValueError(msg)
    texts = {answer.text.strip().casefold() for answer in draft.answers}
    ids = {answer.id for answer in draft.answers}
    if (
        "" in texts
        or any(not answer_id.strip() for answer_id in ids)
        or len(texts) != len(draft.answers)
        or len(ids) != len(draft.answers)
    ):
        msg = "Poll answers must have unique, non-blank text and IDs."
        raise ValueError(msg)
    if type(draft.max_selections) is not int or not 1 <= draft.max_selections <= len(draft.answers):
        msg = "max_selections must be between 1 and the number of answers."
        raise ValueError(msg)


def new_answer_id() -> str:
    """Generate an opaque eight-byte answer ID."""
    return token_hex(8)


def _text_fields(text: str, *, stable: bool) -> dict[str, object]:
    return {"m.text": [{"body": text}]} if stable else dict.fromkeys(_UNSTABLE_TEXT, text)


def _fallback(body: str, *, stable: bool) -> dict[str, object]:
    return {"body": body, **_text_fields(body, stable=stable)}


def build_poll_start_content(
    draft: PollStart,
    *,
    thread_relation: Mapping[str, object] | None = None,
) -> dict[str, object]:
    """Build a start payload in the draft's event namespace (unstable by default)."""
    validate_poll_draft(draft)
    question = draft.question.strip()
    answers = tuple(PollAnswer(answer.id, answer.text.strip()) for answer in draft.answers)
    body = "\n".join([question, *(f"{i}. {answer.text}" for i, answer in enumerate(answers, 1))])
    stable = draft.event_type == STABLE_POLL_START_TYPE
    namespace = "m" if stable else "org.matrix.msc3381.poll"
    id_key = "m.id" if stable else "id"
    content: dict[str, object] = {
        **_fallback(body, stable=stable),
        ("m.poll" if stable else UNSTABLE_POLL_START_TYPE): {
            "question": _text_fields(question, stable=stable),
            "answers": [{id_key: answer.id, **_text_fields(answer.text, stable=stable)} for answer in answers],
            "kind": f"{namespace}.{draft.kind}",
            "max_selections": draft.max_selections,
        },
    }
    if thread_relation is not None:
        content["m.relates_to"] = dict(thread_relation)
    return content


def build_poll_edit_content(poll_id: str, draft: PollStart) -> dict[str, object]:
    """Build an m.replace payload; draft.event_type must be the root's exact wire type."""
    content = build_poll_start_content(draft)
    return {
        **content,
        **_fallback(f"* {content['body']}", stable=draft.event_type == STABLE_POLL_START_TYPE),
        "m.new_content": content,
        "m.relates_to": {"rel_type": "m.replace", "event_id": poll_id},
    }


def build_poll_end_content(
    poll_id: str,
    body: str = "Poll closed.",
    *,
    event_type: str = UNSTABLE_POLL_END_TYPE,
) -> dict[str, object]:
    """Build a reference end with a text fallback for older clients."""
    stable = event_type == STABLE_POLL_END_TYPE
    content = {
        **_fallback(body, stable=stable),
        "m.relates_to": {"rel_type": "m.reference", "event_id": poll_id},
    }
    if not stable:
        content[UNSTABLE_POLL_END_TYPE] = {}
    return content


def poll_relation_type(content: Mapping[str, object], poll_id: str) -> str | None:
    """Return how a clear or encrypted envelope directly relates to this poll."""
    relates = content.get("m.relates_to")
    if isinstance(relates, Mapping) and relates.get("event_id") == poll_id:
        kind = relates.get("rel_type")
        return kind if isinstance(kind, str) else None
    return None


def is_poll_end_for(event: PollRelationEvent, poll_id: str) -> bool:
    """Check the reference and required end payload, independent of the sender's authority."""
    if poll_relation_type(event.content, poll_id) != "m.reference":
        return False
    if event.event_type == STABLE_POLL_END_TYPE:
        # The Matrix JS SDK alias pairs scalar text with an explicit end marker.
        text = event.content.get("m.text")
        return bool(_read_text(event.content, stable=True)) or (
            isinstance(event.content.get(STABLE_POLL_END_TYPE), Mapping)
            and isinstance(text, str)
            and bool(text.strip())
        )
    return (
        event.event_type == UNSTABLE_POLL_END_TYPE
        and isinstance(event.content.get(UNSTABLE_POLL_END_TYPE), Mapping)
        and bool(_read_text(event.content, stable=False))
    )


def parse_poll_replacement(root: PollRelationEvent, edit: PollRelationEvent) -> PollStart | None:
    """Return the replacement definition only for a valid edit of this original."""
    if (
        edit.sender != root.sender
        or edit.event_type != root.event_type
        or edit.order <= root.order
        or poll_relation_type(edit.content, root.event_id) != "m.replace"
    ):
        return None
    return parse_poll_start_event_content(edit.content, edit.event_type)


def _effective_start(
    root: PollRelationEvent,
    edits: Iterable[PollRelationEvent],
    end: PollRelationEvent | None,
) -> PollStart:
    start = parse_poll_start_content(root.content, root.event_type)
    if start is None:
        msg = "Expected a readable poll start."
        raise ValueError(msg)
    order = root.order
    for edit in edits:
        if (
            edit.order > order
            and (end is None or edit.order < end.order)
            and (parsed := parse_poll_replacement(root, edit)) is not None
        ):
            start, order = parsed, edit.order
    return start


def derive_poll_state(
    root_event: PollRelationEvent,
    edits: Iterable[PollRelationEvent],
    responses: Iterable[PollRelationEvent],
    ends: Iterable[PollRelationEvent],
    *,
    may_close: Callable[[str], bool],
    unreadable_count: int = 0,
    unreadable_edit: bool = False,
    complete: bool = True,
) -> PollState:
    """Reduce a snapshot without I/O; select each sender's newest vote before validating it."""
    end = min(
        (event for event in ends if is_poll_end_for(event, root_event.event_id) and may_close(event.sender)),
        key=lambda event: event.order,
        default=None,
    )
    start = _effective_start(root_event, edits, end)
    latest: dict[str, PollRelationEvent] = {}
    for response in responses:
        if (
            response.event_type in POLL_RESPONSE_EVENT_TYPES
            and poll_relation_type(response.content, root_event.event_id) == "m.reference"
            and (end is None or response.origin_server_ts <= end.origin_server_ts)
            and ((prior := latest.get(response.sender)) is None or response.order > prior.order)
        ):
            latest[response.sender] = response
    counts = dict.fromkeys((answer.id for answer in start.answers), 0)
    total = 0
    for response in latest.values():
        ids = parse_poll_response_content(response.content, response.event_type)
        if ids and all(answer_id in counts for answer_id in ids):
            total += 1
            for answer_id in list(dict.fromkeys(ids))[: start.max_selections]:
                counts[answer_id] += 1
    return PollState(
        start=start,
        ended=end is not None,
        end_event_id=end.event_id if end else None,
        show_results=end is not None or start.kind is PollKind.DISCLOSED,
        has_responses=bool(latest),
        total_voters=total,
        counts=counts,
        winner_ids=_top_answer_ids(counts) if end else (),
        unreadable_count=unreadable_count,
        unreadable_edit=unreadable_edit,
        complete=complete,
    )


def _top_answer_ids(counts: Mapping[str, int]) -> tuple[str, ...]:
    highest = max(counts.values())
    return tuple(key for key, count in counts.items() if count == highest) if highest else ()


def format_poll_end_summary(state: PollState) -> str:
    """Summarize the final tally for clients that only render the fallback text."""
    if not state.complete:
        return "Poll closed."
    winners = _top_answer_ids(state.counts)
    if not winners:
        return "Poll closed. No votes."
    labels = []
    for answer in state.start.answers:
        if answer.id in winners:
            label = " ".join(answer.text.split())
            # A poll may have long answers; keep the fallback small enough to send on its own.
            labels.append(label if len(label) <= 80 else f"{label[:79]}…")
    count = state.counts[winners[0]]
    votes = "vote" if count == 1 else "votes"
    if len(labels) == 1:
        return f"Poll closed. Top answer: {labels[0]} ({count} {votes})."
    return f"Poll closed. Tied top answers: {', '.join(labels)} ({count} {votes} each)."


def format_poll_context_summary(start: PollStart, event_id: str | None = None) -> str:
    """Render only the definition, never a tally or open/closed state."""
    lines = [f"[poll, {start.kind}, choose up to {start.max_selections}]", start.question]
    lines.extend(f"{i}. {answer.text} (ID: {answer.id})" for i, answer in enumerate(start.answers, 1))
    if event_id:
        lines.append(f'poll {event_id}; call polls(action="get", event_id={event_id!r}) for live status/tallies')
    return "\n".join(lines)
