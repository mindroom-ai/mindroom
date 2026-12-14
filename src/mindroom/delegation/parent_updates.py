"""Bounded, private updates and retained attachment handoffs from a child to its caller."""

from __future__ import annotations

import json
from contextlib import suppress
from dataclasses import asdict, dataclass, fields, replace
from typing import TYPE_CHECKING, Any, Literal

from mindroom.attachments.storage import load_attachment
from mindroom.delegation.state import DELEGATION_FUNCTIONS
from mindroom.redaction import redact_sensitive_text
from mindroom.tool_system.context_scope import get_tool_runtime_context
from mindroom.tool_system.output_files import saved_output_envelope
from mindroom.tool_system.runtime_context import append_tool_runtime_attachment_id

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence

    from mindroom.attachments.storage import AttachmentRecord
    from mindroom.tool_system.runtime_context import ToolRuntimeContext

__all__ = [
    "MAX_ATTACHMENTS_PER_NOTIFY",
    "PARENT_CHANNEL_KEY",
    "ParentChannelState",
    "ParentUpdate",
    "append_result_note",
    "can_wake_for_blocker",
    "decode_result_envelope",
    "grant_parent_attachments",
    "has_unseen_blocker",
    "latest_blocker_seq",
    "mark_blocker_woke",
    "mark_delivered",
    "output_receipt",
    "parent_channel_result",
    "parse_parent_channel",
    "record_parent_update",
    "render_parent_handoff",
    "scoped_parent_attachment",
    "serialize_parent_channel",
    "undelivered_updates",
]

PARENT_CHANNEL_KEY = "parent_channel"
_MAX_PARENT_UPDATE_CHARS = 4_000
_MAX_RETAINED_UPDATES = 10
MAX_ATTACHMENTS_PER_NOTIFY = 5
_MAX_BLOCKER_WAKES_PER_TURN = 3


@dataclass(frozen=True)
class ParentUpdate:
    """One sequenced child notification."""

    seq: int
    kind: Literal["update", "blocker"]
    message: str
    attachment_ids: tuple[str, ...]
    created_at: str


@dataclass(frozen=True)
class ParentChannelState:
    """The child turn's retained notes, delivery cursors, and explicit artifact grants."""

    next_seq: int = 1
    updates: tuple[ParentUpdate, ...] = ()
    delivered_seq: int = 0
    woke_seq: int = 0
    blocker_wakes: int = 0
    attachment_ids: tuple[str, ...] = ()


def record_parent_update(
    state: ParentChannelState,
    *,
    message: str,
    attachment_ids: Sequence[str],
    kind: Literal["update", "blocker"],
    created_at: str,
) -> tuple[ParentChannelState, ParentUpdate]:
    """Append a redacted note, retaining unread blockers ahead of routine or already delivered notes."""
    update = ParentUpdate(
        state.next_seq,
        kind,
        redact_sensitive_text(message.strip())[:_MAX_PARENT_UPDATE_CHARS],
        tuple(dict.fromkeys(attachment_ids)),
        created_at,
    )
    updates = [*state.updates, update]
    if len(updates) > _MAX_RETAINED_UPDATES:
        updates.pop(
            next((i for i, note in enumerate(updates) if note.kind == "update" or note.seq <= state.delivered_seq), 0),
        )
    return replace(
        state,
        next_seq=update.seq + 1,
        updates=tuple(updates),
        attachment_ids=tuple(dict.fromkeys((*state.attachment_ids, *update.attachment_ids))),
    ), update


def undelivered_updates(state: ParentChannelState) -> tuple[ParentUpdate, ...]:
    """Return notes the caller has not yet received, in order."""
    return tuple(note for note in state.updates if note.seq > state.delivered_seq)


def latest_blocker_seq(state: ParentChannelState) -> int:
    """Return the latest retained blocker sequence, or zero."""
    return next((note.seq for note in reversed(state.updates) if note.kind == "blocker"), 0)


def has_unseen_blocker(state: ParentChannelState, *, after_seq: int = 0) -> bool:
    """Whether a blocker has arrived past both the delivery and caller's cursors."""
    return latest_blocker_seq(state) > max(state.delivered_seq, after_seq)


def can_wake_for_blocker(state: ParentChannelState) -> bool:
    """Whether a new unread blocker may start another idle follow-up."""
    return state.blocker_wakes < _MAX_BLOCKER_WAKES_PER_TURN and has_unseen_blocker(state, after_seq=state.woke_seq)


def mark_delivered(state: ParentChannelState, up_to_seq: int) -> ParentChannelState:
    """Acknowledge notes through this sequence without consuming the job."""
    return replace(state, delivered_seq=max(state.delivered_seq, up_to_seq))


def mark_blocker_woke(state: ParentChannelState, up_to_seq: int) -> ParentChannelState:
    """Count a wake and remember the blockers covered by it without marking them delivered."""
    return replace(state, woke_seq=up_to_seq, blocker_wakes=state.blocker_wakes + 1)


def parse_parent_channel(raw: object) -> ParentChannelState:
    """Read the private job adapter data, including jobs with no channel yet."""
    if not isinstance(raw, dict):
        return ParentChannelState()
    values = {field.name: raw[field.name] for field in fields(ParentChannelState) if field.name in raw}
    updates = tuple(
        ParentUpdate(**(item | {"attachment_ids": tuple(item["attachment_ids"])})) for item in values.pop("updates", ())
    )
    ids = tuple(values.pop("attachment_ids", ()))
    return ParentChannelState(**values, updates=updates, attachment_ids=ids)


def serialize_parent_channel(state: ParentChannelState) -> dict[str, Any]:
    """Encode the channel as job adapter data."""
    return asdict(state)


def scoped_parent_attachment(context: ToolRuntimeContext, attachment_id: str) -> AttachmentRecord | None:
    """Resolve a retained attachment from this exact conversation."""
    if context.storage_path is None or not attachment_id.startswith("att_"):
        return None
    record = load_attachment(context.storage_path, attachment_id)
    return (
        record
        if record is not None and (record.room_id, record.thread_id) == (context.room_id, context.resolved_thread_id)
        else None
    )


def _parent_records(attachment_ids: Sequence[str], *, grant: bool) -> Iterator[AttachmentRecord]:
    if (context := get_tool_runtime_context()) is not None:
        for attachment_id in dict.fromkeys(attachment_ids):
            if (record := scoped_parent_attachment(context, attachment_id)) is not None:
                if grant:
                    append_tool_runtime_attachment_id(record.attachment_id)
                yield record


def grant_parent_attachments(attachment_ids: Sequence[str]) -> tuple[str, ...]:
    """Grant validated artifacts to the current caller, returning only the IDs now available."""
    return tuple(record.attachment_id for record in _parent_records(attachment_ids, grant=True))


def render_parent_handoff(
    updates: Sequence[ParentUpdate],
    attachment_ids: Sequence[str],
    *,
    heading: str = "Subagent notes:",
    grant: bool = True,
) -> str:
    """Render notes and validated artifacts, granting them only when presenting a result to the caller."""
    lines = [heading, *(f"- {note.kind}: {note.message}" for note in updates)] if updates else []
    artifacts = [
        f"- {record.attachment_id}: {record.filename or record.kind}"
        for record in _parent_records(attachment_ids, grant=grant)
    ]
    if artifacts:
        lines.extend(("Subagent artifacts (use attachment to open):", *artifacts))
    return "\n".join(lines)


def decode_result_envelope(value: object) -> dict[str, Any] | None:
    """Recognize a delivery that may already be decoded, without interpreting ordinary result text."""
    if isinstance(value, str) and value.lstrip().startswith("{"):
        with suppress(ValueError, RecursionError):
            value = json.loads(value)
    return value if isinstance(value, dict) else None


def output_receipt(envelope: dict[str, Any] | None) -> dict[str, Any] | None:
    """Recognize a valid saved output or its redirect error, not an arbitrary result object."""
    if (
        envelope is not None
        and envelope.keys() == {"mindroom_tool_output"}
        and isinstance(output := envelope["mindroom_tool_output"], dict)
        and (output.get("status") == "error" or saved_output_envelope(envelope) is not None)
    ):
        return output
    return None


def append_result_note(
    text: str | dict[str, Any] | None,
    note: str,
    *,
    field: Literal["handoff", "notices"],
    tool_name: str | None = None,
    saved_output: dict[str, object] | None = None,
) -> str | None:
    """Add a note to a recognized delivery, optionally already decoded, without changing the original."""
    # Some tools render their typed saved file receipt with str(dict), not as JSON.
    receipt_repr = saved_output is not None and text == str(saved_output)
    envelope = saved_output if receipt_repr else decode_result_envelope(text)
    if (output := output_receipt(envelope)) is not None:
        delivery = dict(output)
        envelope = {"mindroom_tool_output": delivery}
    elif envelope is None or not isinstance(envelope.get("runtime"), dict):
        return None
    elif (
        tool_name in ("workflow_write", "job")
        and isinstance(envelope.get("run_id"), str)
        and isinstance(envelope.get("status"), str)
        and ("report" in envelope or "error" in envelope)
    ) or (
        (field == "handoff" or tool_name in ("job", *DELEGATION_FUNCTIONS))
        and all(isinstance(envelope.get(key), str) for key in ("result", "receipt"))
    ):
        delivery = envelope = dict(envelope)
    else:
        return None
    previous = delivery.get(field)
    delivery[field] = f"{previous}\n\n{note}" if isinstance(previous, str) and previous else note
    return str(envelope) if receipt_repr else json.dumps(envelope, ensure_ascii=False)


def parent_channel_result(
    state: ParentChannelState,
    text: str,
    *,
    grant: bool = True,
    delegation_envelope: bool = False,
) -> str:
    """Return an outcome with unread notes and all its explicitly handed-off artifacts."""
    handoff = render_parent_handoff(undelivered_updates(state), state.attachment_ids, grant=grant)
    if handoff and delegation_envelope and (envelope := append_result_note(text, handoff, field="handoff")) is not None:
        return envelope
    return "\n\n".join(filter(None, (text, handoff)))
