"""Durable reply records: the single owner of each agent or team reply's state.

Rows hold presentations as opaque JSON written by the reply layer, so this
module never imports tool-system or presentation types.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast

from mindroom.matrix_content_keys import SILENT_SCHEDULE_RUN_EVENT_TYPE
from mindroom.matrix_identifiers import storable_matrix_id
from mindroom.reply_lifecycle import (
    NoteKind,
    OwedWrite,
    Reply,
    ReplyState,
    departed,
)

from . import reply_spans

if TYPE_CHECKING:
    from mindroom.reply_lifecycle import Transition

    from .backend import Row, Transaction

__all__ = [
    "DeletionEnding",
    "active_generation",
    "depart_room",
    "drop_unbindable_stops",
    "event_ids_of_spans",
    "for_event",
    "for_live_event",
    "for_sources",
    "forget_pending_stops",
    "forget_reply",
    "forgettable_replies",
    "has_open_delivery",
    "has_unresolved_create",
    "held_by",
    "in_states",
    "load",
    "lock",
    "naming_redaction_source",
    "open_event_id",
    "open_replies",
    "persist",
    "record_deletion_ending",
    "record_pending_stop",
    "spans_in_room",
    "take_deletion_endings",
    "take_pending_stop",
    "waiting_to_replay",
    "with_pending_work",
    "write_generation",
]

# The approval that holds a ``reply_messages`` row: a continuation that names one of the
# reply's spans. The continuation row is the only record of the hold; the reply reads
# it, so the two cannot disagree.
_HELD_BY = """(
    SELECT continuation.approval_id FROM approval_continuations AS continuation
    JOIN reply_spans AS held_span
      ON held_span.principal_id = continuation.principal_id AND held_span.span_id = continuation.span_id
    WHERE held_span.principal_id = reply_messages.principal_id AND held_span.reply_id = reply_messages.reply_id
    ORDER BY continuation.created_at_ns, continuation.approval_id
    LIMIT 1
)"""

_REPLY_COLUMNS = f"""
    reply_id, entity_name, room_id, thread_id, membership_epoch,
    event_id, live_event_id, state, current_span_id, last_span_id, presentation_json,
    possibly_shown_json, confirmed_seq, revision,
    placeholder_only, stop_receipt_order, stop_applied_receipt_order, stop_button_event_id,
    redaction_pending_json, owed_write_json, reply_sequence, {_HELD_BY} AS approval_id, created_at_ns, updated_at_ns
"""


def _ids_json(event_ids: tuple[str, ...]) -> str | None:
    return json.dumps(list(event_ids), separators=(",", ":")) if event_ids else None


def _ids(stored: object) -> tuple[str, ...]:
    if stored is None:
        return ()
    raw = json.loads(str(stored))
    if not isinstance(raw, list) or not all(isinstance(item, str) for item in raw):
        msg = "Stored reply event id list is malformed"
        raise TypeError(msg)
    return tuple(cast("list[str]", raw))


def _owed_json(owed: OwedWrite | None) -> str | None:
    if owed is None:
        return None
    payload: dict[str, Any] = {"span_id": owed.span_id, "note": owed.note, "text": owed.text}
    if owed.error_info is not None:
        payload["error_info"] = dict(owed.error_info)
    if owed.silent_schedule is not None:
        payload["silent_schedule"] = dict(owed.silent_schedule)
    return json.dumps(
        payload,
        separators=(",", ":"),
        sort_keys=True,
    )


def _owed(stored: object) -> OwedWrite | None:
    if stored is None:
        return None
    raw = json.loads(str(stored))
    if not isinstance(raw, dict):
        msg = "Stored owed reply write is malformed"
        raise TypeError(msg)
    data = cast("dict[str, object]", raw)
    text = data.get("text")
    raw_error_info = data.get("error_info")
    raw_schedule = data.get("silent_schedule")
    return OwedWrite(
        span_id=str(data["span_id"]),
        note=NoteKind(str(data["note"])),
        text=text if isinstance(text, str) else None,
        error_info=dict(raw_error_info) if isinstance(raw_error_info, dict) else None,
        silent_schedule=dict(raw_schedule) if isinstance(raw_schedule, dict) else None,
    )


def _optional_int(value: object) -> int | None:
    return None if value is None else int(cast("int", value))


def _reply(row: Row) -> Reply:
    return Reply(
        reply_id=str(row["reply_id"]),
        entity_name=str(row["entity_name"]),
        room_id=str(row["room_id"]),
        thread_id=storable_matrix_id(row["thread_id"]),
        membership_epoch=int(row["membership_epoch"]),
        state=ReplyState(str(row["state"])),
        last_span_id=str(row["last_span_id"]),
        presentation=str(row["presentation_json"]),
        revision=int(row["revision"]),
        reply_sequence=int(row["reply_sequence"]),
        created_at_ns=int(row["created_at_ns"]),
        updated_at_ns=int(row["updated_at_ns"]),
        event_id=cast("str | None", row["event_id"]),
        live_event_id=cast("str | None", row["live_event_id"]),
        current_span_id=cast("str | None", row["current_span_id"]),
        possibly_shown=cast("str | None", row["possibly_shown_json"]),
        confirmed_seq=_optional_int(row["confirmed_seq"]),
        placeholder_only=bool(row["placeholder_only"]),
        stop_receipt_order=_optional_int(row["stop_receipt_order"]),
        stop_applied_receipt_order=_optional_int(row["stop_applied_receipt_order"]),
        stop_button_event_id=cast("str | None", row["stop_button_event_id"]),
        redaction_pending=_ids(row["redaction_pending_json"]),
        approval_id=cast("str | None", row["approval_id"]),
        owed_write=_owed(row["owed_write_json"]),
    )


def load(transaction: Transaction, principal_id: str, reply_id: str) -> Reply | None:
    """Return one reply, if it exists."""
    row = transaction.fetchone(
        f"SELECT {_REPLY_COLUMNS} FROM reply_messages WHERE principal_id = ? AND reply_id = ?",  # noqa: S608
        (principal_id, reply_id),
    )
    return None if row is None else _reply(row)


def held_by(transaction: Transaction, principal_id: str, reply_id: str) -> str | None:
    """Return the approval that holds one reply now, if any."""
    row = transaction.fetchone(
        f"SELECT {_HELD_BY} AS approval_id FROM reply_messages WHERE principal_id = ? AND reply_id = ?",  # noqa: S608
        (principal_id, reply_id),
    )
    return None if row is None else cast("str | None", row["approval_id"])


def lock(transaction: Transaction, principal_id: str, reply_id: str) -> Reply | None:
    """Return one reply after taking its row lock, so concurrent transitions serialize on PostgreSQL."""
    row = transaction.fetchone(
        f"""
        UPDATE reply_messages SET revision = revision
        WHERE principal_id = ? AND reply_id = ?
        RETURNING {_REPLY_COLUMNS}
        """,  # noqa: S608 - a fixed column list
        (principal_id, reply_id),
    )
    return None if row is None else _reply(row)


def for_event(transaction: Transaction, principal_id: str, event_id: str) -> Reply | None:
    """Return the reply bound to one Matrix event."""
    row = transaction.fetchone(
        f"SELECT {_REPLY_COLUMNS} FROM reply_messages WHERE principal_id = ? AND event_id = ?",  # noqa: S608
        (principal_id, event_id),
    )
    return None if row is None else _reply(row)


def for_live_event(transaction: Transaction, principal_id: str, event_id: str) -> Reply | None:
    """Find a provisional target for Stop without exposing it as a public reply binding."""
    row = transaction.fetchone(
        f"SELECT {_REPLY_COLUMNS} FROM reply_messages WHERE principal_id = ? AND live_event_id = ?",  # noqa: S608
        (principal_id, event_id),
    )
    return None if row is None else _reply(row)


def in_states(transaction: Transaction, principal_id: str, states: tuple[ReplyState, ...]) -> tuple[Reply, ...]:
    """Return this principal's replies in the given states, oldest first."""
    placeholders = ", ".join("?" for _ in states)
    rows = transaction.fetchall(
        f"""
        SELECT {_REPLY_COLUMNS} FROM reply_messages
        WHERE principal_id = ? AND state IN ({placeholders})
        ORDER BY created_at_ns, reply_id
        """,  # noqa: S608 - fixed columns and placeholders
        (principal_id, *(state.value for state in states)),
    )
    return tuple(_reply(row) for row in rows)


def event_ids_of_spans(
    transaction: Transaction,
    principal_id: str,
    room_id: str,
    span_ids: tuple[str, ...],
) -> frozenset[str]:
    """Return the bound events of a room's replies whose current span is one of these."""
    placeholders = ", ".join("?" for _ in span_ids)
    rows = transaction.fetchall(
        f"""
        SELECT event_id FROM reply_messages
        WHERE principal_id = ? AND room_id = ? AND event_id IS NOT NULL AND current_span_id IN ({placeholders})
        """,  # noqa: S608 - fixed placeholders
        (principal_id, room_id, *span_ids),
    )
    return frozenset(str(row["event_id"]) for row in rows)


def open_event_id(transaction: Transaction, principal_id: str, room_id: str, thread_id: str | None) -> str | None:
    """Return the bound event of the newest unfinished reply in one conversation."""
    row = transaction.fetchone(
        """
        SELECT event_id FROM reply_messages
        WHERE principal_id = ? AND room_id = ? AND thread_id IS NOT DISTINCT FROM ?
          AND event_id IS NOT NULL AND state IN (?, ?)
        ORDER BY created_at_ns DESC, reply_id DESC
        LIMIT 1
        """,
        (principal_id, room_id, thread_id, ReplyState.ACTIVE.value, ReplyState.PAUSED.value),
    )
    return None if row is None else str(row["event_id"])


def depart_room(transaction: Transaction, principal_id: str, room_id: str, *, now_ns: int) -> None:
    """End the room's replies as its membership ends, without touching Matrix.

    Running replies end gone with their spans released, and what finished
    replies still owed the room is dropped. The departing bot cancels the span
    tasks it runs after this commits.
    """
    rows = transaction.fetchall(
        f"""
        SELECT {_REPLY_COLUMNS} FROM reply_messages
        WHERE principal_id = ? AND room_id = ?
          AND (state IN ('active', 'paused') OR redaction_pending_json IS NOT NULL OR owed_write_json IS NOT NULL)
        ORDER BY created_at_ns, reply_id
        """,  # noqa: S608 - a fixed column list
        (principal_id, room_id),
    )
    for reply in (_reply(row) for row in rows):
        current = (
            None
            if reply.current_span_id is None
            else reply_spans.load(transaction, principal_id, reply.current_span_id)
        )
        persist(transaction, principal_id, departed(reply, current, now_ns=now_ns))


def naming_redaction_source(transaction: Transaction, principal_id: str, event_id: str) -> tuple[str, ...]:
    """Find replies that may lose an owned source or a discovered dependency to this redaction."""
    rows = transaction.fetchall(
        """
        SELECT DISTINCT span.reply_id FROM reply_span_sources AS source
        JOIN reply_spans AS span ON span.principal_id = source.principal_id AND span.span_id = source.span_id
        WHERE source.principal_id = ? AND source.role IN ('logical', 'discovery') AND source.event_id = ?
        """,
        (principal_id, event_id),
    )
    return tuple(str(row["reply_id"]) for row in rows)


def waiting_to_replay(transaction: Transaction, principal_id: str, event_ids: tuple[str, ...]) -> tuple[str, ...]:
    """Return the active replies no span runs whose last span left one of these sources pending."""
    placeholders = ", ".join("?" for _ in event_ids)
    # Sorted here: an ORDER BY makes the planner walk every reply of the principal by its key.
    rows = transaction.fetchall(
        f"""
        SELECT reply.reply_id FROM reply_messages AS reply
        WHERE reply.principal_id = ? AND reply.state = 'active' AND reply.current_span_id IS NULL
            AND EXISTS (
                SELECT 1 FROM reply_span_sources AS source
                WHERE source.principal_id = reply.principal_id AND source.span_id = reply.last_span_id
                    AND source.role = 'pending' AND source.event_id IN ({placeholders})
            )
        """,  # noqa: S608 - fixed placeholders
        (principal_id, *event_ids),
    )
    return tuple(sorted(str(row["reply_id"]) for row in rows))


@dataclass(frozen=True, slots=True)
class DeletionEnding:
    """A reply a source deletion ended, and the span it cancelled when one was running."""

    reply_id: str
    span_id: str | None


def record_deletion_ending(transaction: Transaction, principal_id: str, ending: DeletionEnding) -> None:
    """Record, in the deletion's transaction, a reply it ended and the span it cancelled."""
    transaction.execute(
        """
        INSERT INTO reply_deletion_endings (principal_id, reply_id, span_id) VALUES (?, ?, ?)
        ON CONFLICT (principal_id, reply_id) DO NOTHING
        """,
        (principal_id, ending.reply_id, ending.span_id),
    )


def take_deletion_endings(transaction: Transaction, principal_id: str) -> tuple[DeletionEnding, ...]:
    """Remove and return the replies source deletions ended since the last take."""
    rows = transaction.fetchall(
        "DELETE FROM reply_deletion_endings WHERE principal_id = ? RETURNING reply_id, span_id",
        (principal_id,),
    )
    endings = (
        DeletionEnding(str(row["reply_id"]), None if row["span_id"] is None else str(row["span_id"])) for row in rows
    )
    return tuple(sorted(endings, key=lambda ending: ending.reply_id))


# Whether the finished reply `reply` is forgettable; the one parameter is ``before_ns``.
# Keep the state predicate identical to the reply_messages_finished_updated partial index.
_FORGETTABLE = """
    reply.state IN ('completed', 'cancelled', 'failed', 'gone')
      AND reply.updated_at_ns < ?
      AND reply.redaction_pending_json IS NULL AND reply.owed_write_json IS NULL
      AND NOT EXISTS (
        SELECT 1 FROM approval_continuations AS continuation
        JOIN reply_spans AS named ON named.principal_id = continuation.principal_id AND named.span_id = continuation.span_id
        WHERE named.principal_id = reply.principal_id AND named.reply_id = reply.reply_id
      )
      AND (reply.stop_receipt_order IS NULL OR reply.stop_applied_receipt_order >= reply.stop_receipt_order)
      AND NOT EXISTS (
        SELECT 1 FROM matrix_delivery_outbox AS row
        WHERE row.principal_id = reply.principal_id AND row.reply_id = reply.reply_id
          AND row.acknowledged_event_id IS NULL AND row.retired = 0 AND row.permanent_failure_reason IS NULL
      )
"""


def forgettable_replies(transaction: Transaction, principal_id: str, *, before_ns: int) -> tuple[str, ...]:
    """Return the finished replies unchanged since ``before_ns`` that owe nothing.

    Only replies that owe nothing: no redaction, note, unsent row, or Stop still
    to apply, and that no continuation names, superseded or not: its cleanup
    reads the reply.
    """
    rows = transaction.fetchall(
        f"SELECT reply.reply_id FROM reply_messages AS reply WHERE reply.principal_id = ? AND {_FORGETTABLE}",  # noqa: S608
        (principal_id, before_ns),
    )
    return tuple(str(row["reply_id"]) for row in rows)


# Whether one reply, by key, is still forgettable: a lookup by its primary key, never a walk of the finished replies.
_STILL_FORGETTABLE = (
    "SELECT 1 FROM reply_messages AS reply "  # noqa: S608 - a fixed predicate
    f"WHERE reply.principal_id = ? AND reply.reply_id = ? AND {_FORGETTABLE}"
)


def forget_reply(transaction: Transaction, principal_id: str, *, before_ns: int, reply_id: str) -> bool:
    """Delete one reply with its spans if it is still forgettable; return whether it went."""
    if transaction.fetchone(_STILL_FORGETTABLE, (principal_id, reply_id, before_ns)) is None:
        return False
    for table in ("reply_span_sources", "reply_tool_calls"):
        transaction.execute(
            f"""
            DELETE FROM {table} WHERE principal_id = ? AND span_id IN (
                SELECT span_id FROM reply_spans WHERE principal_id = ? AND reply_id = ?
            )
            """,  # noqa: S608 - fixed table names
            (principal_id, principal_id, reply_id),
        )
    transaction.execute("DELETE FROM reply_spans WHERE principal_id = ? AND reply_id = ?", (principal_id, reply_id))
    transaction.execute("DELETE FROM reply_messages WHERE principal_id = ? AND reply_id = ?", (principal_id, reply_id))
    return True


def forget_pending_stops(transaction: Transaction, principal_id: str, *, before_ns: int) -> None:
    """Drop Stops that have waited since before ``before_ns`` for a reply to bind their event."""
    transaction.execute(
        "DELETE FROM pending_reply_stops WHERE principal_id = ? AND created_at_ns < ?",
        (principal_id, before_ns),
    )


def spans_in_room(
    transaction: Transaction,
    principal_id: str,
    room_id: str,
    span_ids: tuple[str, ...],
) -> frozenset[str]:
    """Return which of these spans belong to the room's replies."""
    placeholders = ", ".join("?" for _ in span_ids)
    rows = transaction.fetchall(
        f"""
        SELECT span.span_id FROM reply_spans AS span
        JOIN reply_messages AS reply ON reply.principal_id = span.principal_id AND reply.reply_id = span.reply_id
        WHERE span.principal_id = ? AND reply.room_id = ? AND span.span_id IN ({placeholders})
        """,  # noqa: S608 - fixed placeholders
        (principal_id, room_id, *span_ids),
    )
    return frozenset(str(row["span_id"]) for row in rows)


_OPEN_REPLIES_SQL = (
    f"SELECT principal_id, {_REPLY_COLUMNS} FROM reply_messages "  # noqa: S608 - a fixed column list
    "WHERE state IN ('active', 'paused') "
    "ORDER BY principal_id, created_at_ns, reply_id"
)


def has_open_delivery(transaction: Transaction, entity_name: str, reply_id: str, delivery_id: str) -> bool:
    """Return whether this delivery is still the reply's to run, even if its current span was lost."""
    return (
        transaction.fetchone(
            """
        SELECT 1 FROM reply_messages AS reply
        WHERE entity_name = ? AND reply_id = ? AND state IN ('active', 'paused')
          AND (stop_receipt_order IS NULL OR stop_applied_receipt_order >= stop_receipt_order)
          AND EXISTS (SELECT 1 FROM reply_spans AS span WHERE span.principal_id = reply.principal_id
            AND span.span_id = COALESCE(reply.current_span_id, reply.last_span_id) AND span.delivery_id = ?)
        """,
            (entity_name, reply_id, delivery_id),
        )
        is not None
    )


def open_replies(transaction: Transaction) -> tuple[tuple[str, Reply], ...]:
    """Return every principal's replies not yet terminal, with their principal."""
    rows = transaction.fetchall(_OPEN_REPLIES_SQL)
    return tuple((str(row["principal_id"]), _reply(row)) for row in rows)


def with_pending_work(transaction: Transaction, principal_id: str) -> tuple[Reply, ...]:
    """Return replies owing a redaction or a write that has not been enqueued yet."""
    rows = transaction.fetchall(
        f"""
        SELECT {_REPLY_COLUMNS} FROM reply_messages
        WHERE principal_id = ? AND (redaction_pending_json IS NOT NULL OR owed_write_json IS NOT NULL)
        ORDER BY created_at_ns, reply_id
        """,  # noqa: S608 - a fixed column list
        (principal_id,),
    )
    return tuple(_reply(row) for row in rows)


def for_sources(transaction: Transaction, principal_id: str, event_ids: tuple[str, ...]) -> Reply | None:
    """Return the most recently created reply whose last span answers any of these sources."""
    reply_id = reply_spans.newest_reply_id_for_sources(transaction, principal_id, event_ids)
    return None if reply_id is None else load(transaction, principal_id, reply_id)


def _save(transaction: Transaction, principal_id: str, reply: Reply) -> None:
    """Insert or replace one reply row."""
    transaction.execute(
        """
        INSERT INTO reply_messages (
            principal_id, reply_id, entity_name, room_id, thread_id, membership_epoch, event_id, live_event_id, state,
            current_span_id, last_span_id, presentation_json, possibly_shown_json,
            confirmed_seq, revision, placeholder_only, stop_receipt_order,
            stop_applied_receipt_order, stop_button_event_id, redaction_pending_json,
            owed_write_json, reply_sequence, created_at_ns, updated_at_ns
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT (principal_id, reply_id) DO UPDATE SET
            membership_epoch = excluded.membership_epoch,
            event_id = excluded.event_id,
            live_event_id = excluded.live_event_id,
            state = excluded.state,
            current_span_id = excluded.current_span_id,
            last_span_id = excluded.last_span_id,
            presentation_json = excluded.presentation_json,
            possibly_shown_json = excluded.possibly_shown_json,
            confirmed_seq = excluded.confirmed_seq,
            revision = excluded.revision,
            placeholder_only = excluded.placeholder_only,
            stop_receipt_order = excluded.stop_receipt_order,
            stop_applied_receipt_order = excluded.stop_applied_receipt_order,
            stop_button_event_id = excluded.stop_button_event_id,
            redaction_pending_json = excluded.redaction_pending_json,
            owed_write_json = excluded.owed_write_json,
            reply_sequence = excluded.reply_sequence,
            updated_at_ns = excluded.updated_at_ns
        """,
        (
            principal_id,
            reply.reply_id,
            reply.entity_name,
            reply.room_id,
            reply.thread_id,
            reply.membership_epoch,
            reply.event_id,
            reply.live_event_id,
            reply.state.value,
            reply.current_span_id,
            reply.last_span_id,
            reply.presentation,
            reply.possibly_shown,
            reply.confirmed_seq,
            reply.revision,
            reply.placeholder_only,
            reply.stop_receipt_order,
            reply.stop_applied_receipt_order,
            reply.stop_button_event_id,
            _ids_json(reply.redaction_pending),
            _owed_json(reply.owed_write),
            reply.reply_sequence,
            reply.created_at_ns,
            reply.updated_at_ns,
        ),
    )


def persist(transaction: Transaction, principal_id: str, transition: Transition) -> None:
    """Write the reply and spans one transition produced.

    A transition that did not apply writes nothing, except a claim deferred
    for durable-write debt, which can still end a span an older bot instance
    left current.
    """
    if not transition.applied and not transition.spans:
        return
    if transition.reply is not None:
        _save(transaction, principal_id, transition.reply)
    for span in transition.spans:
        reply_spans.save(transaction, principal_id, span)


def has_unresolved_create(transaction: Transaction, principal_id: str, room_id: str) -> bool:
    """Return whether a running reply in the room offered a create the homeserver has not acknowledged yet.

    Only then can a Stop name an event no reply is bound to: the user saw the
    event before this bot learned which one it was. A silent approval resume
    can have an unresolved live create even while its public reply is bound.
    """
    row = transaction.fetchone(
        """
        SELECT 1 AS present FROM reply_messages AS reply
        WHERE reply.principal_id = ? AND reply.room_id = ?
          AND reply.state IN ('active', 'paused')
          AND EXISTS (
            SELECT 1 FROM matrix_delivery_outbox AS row
            WHERE row.principal_id = reply.principal_id AND row.reply_id = reply.reply_id
              AND row.stage IN ('initial', 'final') AND row.edits_event_id IS NULL
              AND row.attempted = 1 AND row.acknowledged_event_id IS NULL
              AND row.retired = 0 AND row.permanent_failure_reason IS NULL
              AND CASE WHEN row.event_type = ? THEN
                    row.stage = 'initial' AND row.span_id = reply.last_span_id AND reply.live_event_id IS NULL
                  ELSE reply.event_id IS NULL
                  END
          )
        LIMIT 1
        """,
        (principal_id, room_id, SILENT_SCHEDULE_RUN_EVENT_TYPE),
    )
    return row is not None


def record_pending_stop(
    transaction: Transaction,
    principal_id: str,
    *,
    target_event_id: str,
    receipt_order: int,
    room_id: str,
    now_ns: int,
) -> bool:
    """Store a Stop for an event no reply is bound to yet; return whether it is newer than any stored."""
    row = transaction.fetchone(
        """
        INSERT INTO pending_reply_stops (principal_id, target_event_id, receipt_order, room_id, created_at_ns)
        VALUES (?, ?, ?, ?, ?)
        ON CONFLICT (principal_id, room_id, target_event_id) DO UPDATE SET receipt_order = excluded.receipt_order
        WHERE pending_reply_stops.receipt_order < excluded.receipt_order
        RETURNING receipt_order
        """,
        (principal_id, target_event_id, receipt_order, room_id, now_ns),
    )
    return row is not None


def drop_unbindable_stops(transaction: Transaction, principal_id: str, room_id: str) -> None:
    """Forget the room's pending Stops once no create in it is unresolved: no acknowledgement can bind them."""
    if has_unresolved_create(transaction, principal_id, room_id):
        return
    transaction.execute(
        "DELETE FROM pending_reply_stops WHERE principal_id = ? AND room_id = ?",
        (principal_id, room_id),
    )


def take_pending_stop(transaction: Transaction, principal_id: str, event_id: str, room_id: str) -> int | None:
    """Remove and return the receipt order of the pending Stop a reaction in the event's own room left."""
    row = transaction.fetchone(
        """
        DELETE FROM pending_reply_stops WHERE principal_id = ? AND room_id = ? AND target_event_id = ?
        RETURNING receipt_order
        """,
        (principal_id, room_id, event_id),
    )
    return None if row is None else int(row["receipt_order"])


def write_generation(transaction: Transaction, principal_id: str, *, generation: str) -> None:
    """Make one bot instance the owner of this principal's replies."""
    transaction.execute(
        """
        INSERT INTO reply_principal_generations (principal_id, generation)
        VALUES (?, ?)
        ON CONFLICT (principal_id) DO UPDATE SET generation = excluded.generation
        """,
        (principal_id, generation),
    )


def active_generation(transaction: Transaction, principal_id: str) -> str | None:
    """Return the bot instance that owns this principal's replies now."""
    row = transaction.fetchone(
        "SELECT generation FROM reply_principal_generations WHERE principal_id = ?",
        (principal_id,),
    )
    return None if row is None else str(row["generation"])
