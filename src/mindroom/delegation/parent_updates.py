"""Bounded, private updates and retained attachment handoffs from a child to its caller."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from typing import TYPE_CHECKING, Any, Literal

from mindroom.attachments.storage import load_attachment
from mindroom.redaction import redact_sensitive_text
from mindroom.tool_system.runtime_context import append_tool_runtime_attachment_id, get_tool_runtime_context

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from mindroom.attachments.storage import AttachmentRecord
    from mindroom.tool_system.runtime_context import ToolRuntimeContext

__all__ = [
    "BLOCKER_WAKE_COOLDOWN_SECONDS",
    "MAX_ATTACHMENTS_PER_NOTIFY",
    "MAX_BLOCKER_WAKES_PER_TURN",
    "MAX_PARENT_UPDATE_CHARS",
    "MAX_RETAINED_UPDATES",
    "PARENT_CHANNEL_KEY",
    "ParentChannelState",
    "ParentUpdate",
    "can_wake_for_blocker",
    "format_artifact_manifest",
    "format_parent_updates",
    "grant_parent_attachments",
    "has_unseen_blocker",
    "latest_blocker_seq",
    "mark_blocker_woke",
    "mark_delivered",
    "parent_channel_result",
    "parse_parent_channel",
    "record_parent_update",
    "scoped_parent_attachment",
    "serialize_parent_channel",
    "undelivered_updates",
]

PARENT_CHANNEL_KEY = "parent_channel"
MAX_PARENT_UPDATE_CHARS = 4_000
MAX_RETAINED_UPDATES = 10
MAX_ATTACHMENTS_PER_NOTIFY = 5
MAX_BLOCKER_WAKES_PER_TURN = 3
BLOCKER_WAKE_COOLDOWN_SECONDS = 30.0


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
    last_blocker_wake_at: float | None = None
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
        redact_sensitive_text(message.strip())[:MAX_PARENT_UPDATE_CHARS],
        tuple(dict.fromkeys(attachment_ids)),
        created_at,
    )
    updates = [*state.updates, update]
    if len(updates) > MAX_RETAINED_UPDATES:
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


def can_wake_for_blocker(state: ParentChannelState, *, now: float) -> bool:
    """Whether an unseen blocker may start another idle follow-up."""
    return (
        has_unseen_blocker(state, after_seq=state.woke_seq)
        and state.blocker_wakes < MAX_BLOCKER_WAKES_PER_TURN
        and (state.last_blocker_wake_at is None or now >= state.last_blocker_wake_at + BLOCKER_WAKE_COOLDOWN_SECONDS)
    )


def mark_delivered(state: ParentChannelState, up_to_seq: int) -> ParentChannelState:
    """Acknowledge notes through this sequence without consuming the job."""
    return replace(state, delivered_seq=max(state.delivered_seq, up_to_seq))


def mark_blocker_woke(state: ParentChannelState, up_to_seq: int, *, now: float) -> ParentChannelState:
    """Count a wake and remember the blockers covered by it without marking them delivered."""
    return replace(state, woke_seq=up_to_seq, blocker_wakes=state.blocker_wakes + 1, last_blocker_wake_at=now)


def parse_parent_channel(raw: object) -> ParentChannelState:
    """Read the private job adapter data, including jobs with no channel yet."""
    if not isinstance(raw, dict):
        return ParentChannelState()
    fields = raw.copy()
    updates = tuple(
        ParentUpdate(**(item | {"attachment_ids": tuple(item["attachment_ids"])})) for item in fields.pop("updates", ())
    )
    ids = tuple(fields.pop("attachment_ids", ()))
    return ParentChannelState(**fields, updates=updates, attachment_ids=ids)


def serialize_parent_channel(state: ParentChannelState) -> dict[str, Any]:
    """Encode the channel as job adapter data."""
    return asdict(state)


def scoped_parent_attachment(
    attachment_id: str,
    *,
    storage_path: Path | None,
    room_id: str | None,
    thread_id: str | None,
) -> AttachmentRecord | None:
    """Resolve only a retained attachment from this exact conversation."""
    record = (
        load_attachment(storage_path, attachment_id)
        if storage_path is not None and attachment_id.startswith("att_")
        else None
    )
    return record if record is not None and (record.room_id, record.thread_id) == (room_id, thread_id) else None


def grant_parent_attachments(context: ToolRuntimeContext | None, attachment_ids: Sequence[str]) -> tuple[str, ...]:
    """Add validated handed-off IDs to the current caller's turn, including a fresh turn with no incoming attachments."""
    if context is None or context is not get_tool_runtime_context():
        return ()
    granted = []
    for attachment_id in dict.fromkeys(attachment_ids):
        if (
            scoped_parent_attachment(
                attachment_id,
                storage_path=context.storage_path,
                room_id=context.room_id,
                thread_id=context.resolved_thread_id,
            )
            is not None
        ):
            append_tool_runtime_attachment_id(attachment_id)
            granted.append(attachment_id)
    return tuple(granted)


def format_artifact_manifest(
    attachment_ids: Sequence[str],
    *,
    storage_path: Path | None,
    room_id: str | None,
    thread_id: str | None,
) -> str:
    """List retained artifact IDs and names, not local paths or media bytes."""
    lines = [
        f"- {record.attachment_id}: {record.filename or record.kind}"
        for aid in dict.fromkeys(attachment_ids)
        if (record := scoped_parent_attachment(aid, storage_path=storage_path, room_id=room_id, thread_id=thread_id))
    ]
    return "\n".join(["Subagent artifacts (use attachment to open):", *lines]) if lines else ""


def format_parent_updates(
    updates: Sequence[ParentUpdate],
    *,
    storage_path: Path | None,
    room_id: str | None,
    thread_id: str | None,
    heading: str | None = None,
) -> str:
    """Render notes and their artifact manifest for the caller only."""
    if not updates:
        return ""
    manifest = format_artifact_manifest(
        [aid for note in updates for aid in note.attachment_ids],
        storage_path=storage_path,
        room_id=room_id,
        thread_id=thread_id,
    )
    return "\n".join(filter(None, (_format_notes(updates, heading), manifest)))


def _format_notes(updates: Sequence[ParentUpdate], heading: str | None) -> str:
    return (
        "\n".join([heading or "Subagent notes:", *(f"- {note.kind}: {note.message}" for note in updates)])
        if updates
        else ""
    )


def parent_channel_result(state: ParentChannelState, text: str) -> str:
    """Grant the channel's artifacts and append notes and the full manifest to a collected result."""
    context = get_tool_runtime_context()
    grant_parent_attachments(context, state.attachment_ids)
    notes = _format_notes(undelivered_updates(state), None)
    manifest = format_artifact_manifest(
        state.attachment_ids,
        storage_path=context.storage_path if context else None,
        room_id=context.room_id if context else None,
        thread_id=context.resolved_thread_id if context else None,
    )
    return "\n\n".join(filter(None, (text, notes, manifest)))
