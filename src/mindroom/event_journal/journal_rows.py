"""Journal event reads, replay payloads, and settlement.

There is deliberately no durable ``running`` state. A process that dies
mid-turn must leave its event eligible for retry, and a state that says
"someone is working on this" would instead leave it stranded until a human
noticed.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import TYPE_CHECKING

from mindroom.dispatch_source import (
    SCHEDULED_SOURCE_KIND,
    SILENT_SCHEDULE_SOURCE_KIND,
    automation_origin_from_content,
    source_kind_from_content,
)
from mindroom.logging_config import get_logger
from mindroom.matrix_content_keys import (
    ROUTE_EVENT_TYPE,
    ROUTE_REVISION_KEY,
    SCHEDULED_TASK_ID_KEY,
    SILENT_SCHEDULE_RUN_CONTENT_KEY,
)
from mindroom.turn_restrictions import TurnRestrictions, from_legacy_hook_source, parse_turn_restrictions

from . import approval_continuations, turn_rows
from .identity import agent_of_principal, decode_thread_id, encode_thread_id, matrix_user_of_principal
from .membership_state import current_membership_epoch
from .models import RUNTIME_SOURCE_KINDS, TURN_BACKED_KINDS, EventKind, JournalEvent, PendingPage, SemanticConsumer
from .schema import SETTLED_STATE

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from .backend import Row, Transaction

__all__ = [
    "TURN_BACKED_KIND_PLACEHOLDERS",
    "TURN_BACKED_KIND_VALUES",
    "QueuedScheduledWake",
    "ScheduledWakeEvidence",
    "admitted_membership_owner",
    "admitted_thread_id",
    "claim_semantic_consumer",
    "has_pending_for_conversation",
    "is_pending",
    "is_settled",
    "load",
    "pending",
    "pending_among",
    "pending_thread_events_after",
    "record_follow_up_turn_restrictions",
    "revise_pending",
    "scheduled_wake_evidence",
    "settle_many",
    "settle_runtime_sources_of",
    "unsettled_event_ids",
]

logger = get_logger(__name__)

_JOURNAL_COLUMNS = """
    event_id, room_id, thread_id, kind, sender,
    origin_server_ts, source_json, receipt_order, semantic_consumer
"""
_EVENT_JOURNAL_COLUMNS = """
    events.event_id AS event_id, events.room_id AS room_id,
    events.thread_id AS thread_id, events.kind AS kind, events.sender AS sender,
    events.origin_server_ts AS origin_server_ts, events.source_json AS source_json,
    events.receipt_order AS receipt_order, events.semantic_consumer AS semantic_consumer
"""

TURN_BACKED_KIND_VALUES = tuple(sorted(kind.value for kind in TURN_BACKED_KINDS))
TURN_BACKED_KIND_PLACEHOLDERS = ", ".join("?" for _ in TURN_BACKED_KIND_VALUES)


def admitted_thread_id(
    transaction: Transaction,
    principal_id: str,
    *,
    room_id: str,
    event_id: str,
) -> tuple[bool, str | None]:
    """Return whether this event was admitted, and the thread it belongs to.

    Two facts rather than one, because ``None`` is a real answer: an event in
    no thread and an event nobody here has seen are opposite situations, and
    only the second is worth a homeserver round trip.

    The journal records the MSC3440 root from the event's own relation, which
    is what a caller resolving thread membership is asking for.
    """
    row = transaction.fetchone(
        """
        SELECT thread_id FROM journal_events
        WHERE principal_id = ? AND room_id = ? AND event_id = ?
        """,
        (principal_id, room_id, event_id),
    )
    if row is None:
        return False, None
    return True, decode_thread_id(row["thread_id"])


def admitted_membership_owner(
    transaction: Transaction,
    principal_id: str,
    event_id: str,
) -> tuple[str, int] | None:
    """Return the room and membership that admitted one event, or nothing.

    Nothing means no membership: the caller named something the journal never
    admitted -- a scheduled task, a hook-authored turn -- and there is no
    previous membership for its work to belong to.

    The row survives every fence on purpose, so this answer stays available
    for as long as the turn it authorized can still be running.
    """
    row = transaction.fetchone(
        "SELECT room_id, membership_epoch FROM journal_events WHERE principal_id = ? AND event_id = ?",
        (principal_id, event_id),
    )
    return None if row is None else (str(row["room_id"]), int(row["membership_epoch"]))


def pending(
    transaction: Transaction,
    principal_id: str,
    *,
    limit: int,
    room_id: str | None = None,
    after_receipt_order: int | None = None,
    runtime_generation: str = "unmanaged",
) -> PendingPage:
    """Return actionable events awaiting semantic work, in receipt order.

    ``after_receipt_order`` resumes the scan past rows a caller has already
    seen. Without it, a caller whose first page is entirely events it cannot
    act on yet — turns still running — could never reach the ones behind them.

    ``limit`` bounds the rows read, not the events returned. An unreadable row
    is dropped from the result but not from the backlog, so a page can come
    back shorter than its limit — or empty — with work still behind it. The
    page says which of those happened rather than leaving the caller to infer
    it from a length: ``reached_end`` is the only statement that there is
    nothing behind this page, and ``resume_after`` is where the next pass
    starts, counted in rows looked at rather than events returned. One query, one page: reading further because too
    few rows decoded is how a corrupt prefix turned a bounded read into a scan of the whole pending table, so the bound
    is on the rows the query may return and nothing here goes back for more.
    """
    rows = _pending_rows(
        transaction,
        principal_id,
        limit=limit,
        room_id=room_id,
        after_receipt_order=after_receipt_order,
        runtime_generation=runtime_generation,
    )
    events = _decode_rows(rows)
    return PendingPage(
        events,
        # The last row looked at, which is not the last event returned when the
        # tail of the page is unreadable. Taken from the events, a resume point
        # would step back onto that row on every pass and never get past it.
        resume_after=int(rows[-1]["receipt_order"]) if rows else after_receipt_order,
        # Fewer rows than the query was allowed to return means there were no
        # more to give, whatever the page's length turned out to be.
        reached_end=len(rows) < limit,
        unreadable_rows=len(rows) - len(events),
    )


def _pending_rows(
    transaction: Transaction,
    principal_id: str,
    *,
    limit: int,
    after_receipt_order: int | None,
    room_id: str | None,
    runtime_generation: str,
) -> tuple[Row, ...]:
    """Return one raw page of pending rows, in receipt order."""
    cursor_clause = "" if after_receipt_order is None else " AND receipt_order > ?"
    cursor_params: tuple[object, ...] = () if after_receipt_order is None else (after_receipt_order,)
    room_clause = "" if room_id is None else " AND events.room_id = ?"
    room_params: tuple[object, ...] = () if room_id is None else (room_id,)
    # The rows of `LEFT JOIN (HELD_SOURCES)`, as two LEFT JOINs: SQLite cannot
    # flatten a join on the right of a LEFT JOIN, so that form builds every
    # principal's held sources, and an index over them, on each page with a
    # pending row. The EXISTS keeps out a pending source no continuation holds.
    continuation_joins = """
        LEFT JOIN reply_span_sources AS held_source
          ON held_source.principal_id = events.principal_id
         AND held_source.event_id = events.event_id
         AND held_source.role = 'pending'
         AND EXISTS (
             SELECT 1 FROM approval_continuations AS holder
             WHERE holder.principal_id = held_source.principal_id
               AND holder.span_id = held_source.span_id
         )
        LEFT JOIN approval_continuations AS continuations
          ON continuations.principal_id = held_source.principal_id
         AND continuations.span_id = held_source.span_id
        LEFT JOIN reply_spans AS claim_span
          ON claim_span.principal_id = continuations.principal_id
         AND claim_span.span_id = continuations.claim_span_id
    """
    # A claim this instance's span holds keeps its sources until that span's
    # FINAL exists; one an older instance left goes to recovery.
    continuation_clause = """
          AND (
            continuations.approval_id IS NULL
            OR (
              held_source.ordinal = 0
              AND (
                continuations.state = 'failing'
                OR (
                  continuations.state = 'waiting'
                  AND continuations.runtime_generation IS NOT NULL
                  AND continuations.runtime_generation <> ?
                )
                OR (
                  continuations.state = 'ready'
                  AND (
                    continuations.claim_span_id IS NULL
                    OR claim_span.bot_generation <> ?
                    OR EXISTS (
                      SELECT 1 FROM matrix_delivery_outbox AS approval_final
                      WHERE approval_final.principal_id = events.principal_id
                        AND approval_final.delivery_id = claim_span.delivery_id
                        AND approval_final.stage = 'final'
                    )
                  )
                )
              )
            )
          )
    """
    continuation_params = (runtime_generation, runtime_generation)
    return transaction.fetchall(
        f"""
        SELECT {_EVENT_JOURNAL_COLUMNS} FROM journal_events AS events
        {continuation_joins}
        WHERE events.principal_id = ? AND events.state = 'pending'
          {continuation_clause}{room_clause}{cursor_clause}
        ORDER BY events.receipt_order
        LIMIT ?
        """,  # noqa: S608 - a fixed column list and fixed clauses, not input
        (principal_id, *continuation_params, *room_params, *cursor_params, limit),
    )


def has_pending_for_conversation(
    transaction: Transaction,
    principal_id: str,
    *,
    room_id: str,
    thread_id: str | None,
) -> bool:
    """Return whether the room (or one exact thread) has unfinished journal work."""
    if thread_id is None:
        row = transaction.fetchone(
            "SELECT 1 FROM journal_events WHERE principal_id = ? AND state = 'pending' AND room_id = ? LIMIT 1",
            (principal_id, room_id),
        )
    else:
        row = transaction.fetchone(
            """
            SELECT 1 FROM journal_events
            WHERE principal_id = ? AND state = 'pending' AND room_id = ? AND thread_id = ? LIMIT 1
            """,
            (principal_id, room_id, encode_thread_id(thread_id)),
        )
    return row is not None


def pending_thread_events_after(
    transaction: Transaction,
    principal_id: str,
    *,
    room_id: str,
    thread_id: str,
    after_origin_server_ts: int,
    excluding_event_id: str,
    limit: int,
) -> tuple[JournalEvent, ...]:
    """Return unsettled turn-backed events in one thread newer than a timestamp, oldest first.

    The set a replay guard asks about: work this bot accepted in the
    conversation it is about to answer and has not finished. Restricting it to
    pending rows is not an optimization. Settlement clears the replay payload,
    so a settled row has no body left to inspect -- and it is the wrong answer
    anyway, because an event that already settled will never produce the turn
    that would supersede an older one.

    Restricting it to ``TURN_BACKED_KINDS`` is the same argument one step
    further: pending means unfinished, not *will answer*. Thread membership is
    derived from content for every kind alike -- ``_inbound_event`` calls
    ``thread_root`` regardless of kind -- so a reaction, an approval, or an
    ``m.room.encrypted`` event this bot could not decrypt can all sit pending
    in a thread under the requester's own sender. An interactive reaction can
    produce a response, but only as a continuation of its selected question;
    it is not a newer conversation turn that supersedes older ingress.
    Counting one as such can drop the older message without replacing it.
    Only a message or a media event can become the turn that legitimately
    supersedes another.

    Strictly newer. Two events stamped in the same millisecond are not ordered
    by their timestamps, and treating either as proof that the other is stale
    would drop a message on a coin flip.
    """
    rows = transaction.fetchall(
        f"""
        SELECT {_JOURNAL_COLUMNS} FROM journal_events
        WHERE principal_id = ? AND state = 'pending'
          AND room_id = ? AND thread_id = ?
          AND kind IN ({TURN_BACKED_KIND_PLACEHOLDERS})
          AND origin_server_ts > ? AND event_id <> ?
        ORDER BY origin_server_ts, receipt_order
        LIMIT ?
        """,  # noqa: S608 - a fixed column list and generated placeholders, not interpolated input
        (
            principal_id,
            room_id,
            encode_thread_id(thread_id),
            *TURN_BACKED_KIND_VALUES,
            after_origin_server_ts,
            excluding_event_id,
            limit,
        ),
    )
    return _decode_rows(rows)


def _decode_rows(rows: tuple[Row, ...]) -> tuple[JournalEvent, ...]:
    """Decode pending rows, skipping any whose payload cannot be read.

    One unreadable row must not hide every other pending event behind it.
    A row that cannot be decoded stays in place rather than being settled,
    because settling it would claim work was done that never ran.
    """
    events: list[JournalEvent] = []
    for row in rows:
        try:
            events.append(_journal_event(row))
        except (TypeError, ValueError, json.JSONDecodeError):
            logger.exception("journal_event_row_unreadable", event_id=row["event_id"])
    return tuple(events)


def load(
    transaction: Transaction,
    principal_id: str,
    event_id: str,
) -> JournalEvent | None:
    """Return one admitted event regardless of its settlement state."""
    row = transaction.fetchone(
        f"SELECT {_JOURNAL_COLUMNS} FROM journal_events WHERE principal_id = ? AND event_id = ?",  # noqa: S608
        (principal_id, event_id),
    )
    return None if row is None else _journal_event(row)


def revise_pending(transaction: Transaction, principal_id: str, event_id: str, content: Mapping[str, object]) -> None:
    """Store the content its sender edited a pending message to, which names that edit under ``ROUTE_REVISION_KEY``.

    Its row keeps the kind it was admitted as, which a redelivery is matched against.
    """
    stored = load(transaction, principal_id, event_id)
    if stored is not None:
        transaction.execute(
            "UPDATE journal_events SET source_json = ? WHERE principal_id = ? AND event_id = ? AND state = 'pending'",
            (json.dumps({**stored.source, "content": content}), principal_id, event_id),
        )


def record_follow_up_turn_restrictions(
    transaction: Transaction,
    principal_id: str,
    event_id: str,
    restrictions: TurnRestrictions,
) -> TurnRestrictions:
    """Meet with the durable policy inside the write transaction before a pending follow-up can expose jobs."""
    # Lock the pending row for the read/meet/update on both backends, including concurrent Postgres writers.
    row = transaction.fetchone(
        """
        UPDATE journal_events SET state = state
        WHERE principal_id = ? AND event_id = ? AND kind = ? AND state = 'pending'
        RETURNING source_json
        """,
        (principal_id, event_id, EventKind.JOB_FOLLOW_UP.value),
    )
    if row is None:
        return restrictions.derived()
    source = json.loads(row["source_json"])
    raw = source.get("turn_restrictions")
    # LEGACY_COMPAT: Pending job follow-ups with string watch provenance.
    # Legacy format: journal source `hook_source` without a typed `turn_restrictions` field.
    # Last legacy release: v2026.12.80 is the newest native writer at implementation; replacement: unreleased.
    # Handling: recover denials, never scope; preserve them in the transactional meet on replay.
    # Coverage: tests/test_tool_job_follow_ups.py::test_a_follow_up_a_restart_cut_short_answers_again.
    legacy = source.get("hook_source")
    previous = (
        parse_turn_restrictions(raw, allow_none=True)
        if "turn_restrictions" in source
        else from_legacy_hook_source(legacy if isinstance(legacy, str) else None)
    )
    combined = TurnRestrictions.combine((previous, restrictions)).derived()
    if (payload := combined.to_dict()) != raw:
        transaction.execute(
            "UPDATE journal_events SET source_json = ? WHERE principal_id = ? AND event_id = ?",
            (json.dumps({**source, "turn_restrictions": payload}), principal_id, event_id),
        )
    return combined


def is_pending(transaction: Transaction, principal_id: str, event_id: str) -> bool:
    """Return whether one event still owes semantic work."""
    row = transaction.fetchone(
        "SELECT 1 AS present FROM journal_events WHERE principal_id = ? AND event_id = ? AND state = 'pending'",
        (principal_id, event_id),
    )
    return row is not None


def is_settled(transaction: Transaction, principal_id: str, event_id: str) -> bool:
    """Return whether one event has already settled."""
    row = transaction.fetchone(
        "SELECT 1 AS present FROM journal_events WHERE principal_id = ? AND event_id = ? AND state = 'settled'",
        (principal_id, event_id),
    )
    return row is not None


def pending_among(transaction: Transaction, principal_id: str, event_ids: tuple[str, ...]) -> frozenset[str]:
    """Return which of these events still owe semantic work."""
    rows = turn_rows.fetch_in(
        transaction,
        "SELECT event_id FROM journal_events WHERE principal_id = ? AND state = 'pending' AND event_id IN ({in})",
        (principal_id,),
        event_ids,
    )
    return frozenset(str(row["event_id"]) for row in rows)


def _settle(transaction: Transaction, principal_id: str, event_id: str) -> None:
    """Mark one event's semantic work terminal and release its replay payload.

    The payload is cleared rather than the row deleted: the row is the proof
    that this event already produced its one turn, and it has to outlive the
    work it authorized.

    Settled is the whole source fact. Why ordinary work ended -- answered, or
    deliberately not answered -- was recorded for a while and never once read
    back. An interactive prompt revision is different: its consumed-by source
    remains on that immutable revision so projection repair cannot revive it.
    """
    transaction.execute(
        """
        UPDATE journal_events
        SET state = ?, source_json = '', semantic_consumer = NULL
        WHERE principal_id = ? AND event_id = ? AND state = 'pending'
        """,
        (SETTLED_STATE, principal_id, event_id),
    )
    transaction.execute(
        "DELETE FROM interactive_selections WHERE principal_id = ? AND source_event_id = ?",
        (principal_id, event_id),
    )


def settle_runtime_sources_of(transaction: Transaction, ends: Callable[[str], bool]) -> None:
    """Settle the pending runtime sources of every principal whose entity ``ends`` names: it has no bot any more.

    Only the entity's own runtime runs such a source, so its row would wait for an owner that never comes. One an
    approval continuation holds is that approval's to settle, and replays if the entity returns before it does.
    """
    kinds = tuple(sorted(kind.value for kind in RUNTIME_SOURCE_KINDS))
    # Placeholders are generated, values are still bound.
    owed = f"state = 'pending' AND kind IN ({', '.join('?' for _ in kinds)})"
    unheld = transaction.fetchall(
        f"""
        SELECT principal_id, event_id FROM journal_events WHERE {owed}
          AND NOT EXISTS (
              SELECT 1 FROM {approval_continuations.HELD_SOURCES}
              WHERE held_source.principal_id = journal_events.principal_id
                AND held_source.event_id = journal_events.event_id
          )
        """,  # noqa: S608
        kinds,
    )
    for principal_id, event_id in ((str(row["principal_id"]), str(row["event_id"])) for row in unheld):
        if ends(agent_of_principal(principal_id)):
            _settle(transaction, principal_id, event_id)


def settle_many(transaction: Transaction, principal_id: str, event_ids: tuple[str, ...]) -> None:
    """Settle several events that one terminal turn accounted for."""
    for event_id in event_ids:
        _settle(transaction, principal_id, event_id)


def unsettled_event_ids(transaction: Transaction, principal_id: str) -> frozenset[str]:
    """Return every event that still owes semantic work."""
    rows = transaction.fetchall(
        "SELECT event_id FROM journal_events WHERE principal_id = ? AND state = 'pending'",
        (principal_id,),
    )
    return frozenset(row["event_id"] for row in rows)


def claim_semantic_consumer(
    transaction: Transaction,
    principal_id: str,
    event_id: str,
    consumer: SemanticConsumer,
) -> SemanticConsumer | None:
    """Record the sole consumer, or retire a stale interactive reaction.

    First claim wins, durably. A replay after a crash therefore cannot let a
    second consumer act on the same reaction.
    """
    row = transaction.fetchone(
        """
        UPDATE journal_events
        SET semantic_consumer = COALESCE(semantic_consumer, ?)
        WHERE principal_id = ? AND event_id = ? AND state = 'pending'
        RETURNING semantic_consumer, room_id, kind, membership_epoch
        """,
        (consumer.value, principal_id, event_id),
    )
    if row is None:
        msg = f"Cannot claim a consumer for settled or missing event {event_id!r}"
        raise RuntimeError(msg)
    claimed = SemanticConsumer(row["semantic_consumer"])
    if (
        claimed is SemanticConsumer.INTERACTIVE_REACTION
        and EventKind(row["kind"]) is EventKind.REACTION
        and int(row["membership_epoch"]) != current_membership_epoch(transaction, principal_id, row["room_id"])
    ):
        _settle(transaction, principal_id, event_id)
        return None
    return claimed


def _journal_event(row: Row) -> JournalEvent:
    source = json.loads(row["source_json"]) if row["source_json"] else {}
    if not isinstance(source, dict):
        msg = f"Journal event {row['event_id']!r} has a non-object source"
        raise TypeError(msg)
    kind, content = EventKind(row["kind"]), source.get("content")
    if kind in (EventKind.MESSAGE, EventKind.MEDIA) and isinstance(content, dict) and ROUTE_REVISION_KEY in content:
        # A waiting message replays as what its sender edited it to (revise_pending): a file event only for a long text.
        kind = EventKind.MEDIA if content.get("msgtype") == "m.file" else EventKind.MESSAGE
    return JournalEvent(
        event_id=row["event_id"],
        room_id=row["room_id"],
        thread_id=decode_thread_id(row["thread_id"]),
        kind=kind,
        sender=row["sender"],
        origin_server_ts=int(row["origin_server_ts"]),
        source=source,
        receipt_order=int(row["receipt_order"]),
        semantic_consumer=(
            SemanticConsumer(row["semantic_consumer"]) if row["semantic_consumer"] is not None else None
        ),
    )


@dataclass(frozen=True, slots=True)
class QueuedScheduledWake:
    """One unsettled admission with no durable turn, reply, or approval owner yet."""

    principal_id: str
    sender: str
    kind: EventKind
    source: dict[str, object]


@dataclass(frozen=True, slots=True)
class ScheduledWakeEvidence:
    """Owned work and, if nothing is owned, copies that have not been selected."""

    owned: bool = False
    queued: tuple[QueuedScheduledWake, ...] = ()


def scheduled_wake_evidence(
    transaction: Transaction,
    *,
    room_id: str,
    task_id: str,
    principal_ids: tuple[str, ...],
    owner_sender: str | None,
) -> ScheduledWakeEvidence:
    """Find same-task work in the room's active admissions, without changing replay ownership."""
    if not principal_ids:
        return ScheduledWakeEvidence()
    # A turn is keyed by agent, but the pending admission proves the current login and tenure.
    # Seek aliases by exact event (the bound range avoids an agent-wide SQLite index walk).
    principals = ", ".join("(?, ?)" for _ in principal_ids)
    bindings = tuple(value for principal in principal_ids for value in (principal, agent_of_principal(principal)))
    rows = transaction.fetchall(
        f"""
        WITH principals (principal_id, agent_name) AS (VALUES {principals})
        SELECT events.event_id, events.principal_id, events.kind, events.sender, events.source_json,
          (EXISTS (
              SELECT 1 FROM turns AS turn
              WHERE turn.agent_name = p.agent_name AND turn.room_id = events.room_id AND NOT turn.completed
                AND turn.turn_key IN (
                    SELECT turn_key FROM turn_sources WHERE agent_name = p.agent_name AND event_id = events.event_id
                    UNION ALL
                    SELECT turn_key FROM turn_aliases WHERE agent_name = p.agent_name
                      AND event_id BETWEEN events.event_id AND events.event_id
                )
          ) OR EXISTS (
              SELECT 1 FROM reply_span_sources AS source
              JOIN reply_spans AS span USING (principal_id, span_id)
              JOIN reply_messages AS reply USING (principal_id, reply_id)
              WHERE source.principal_id = events.principal_id AND source.event_id = events.event_id
                AND reply.last_span_id = span.span_id AND reply.room_id = events.room_id
                AND reply.membership_epoch = events.membership_epoch AND reply.state IN ('active', 'paused')
          ) OR EXISTS (
              SELECT 1 FROM {approval_continuations.HELD_SOURCES}
              WHERE held_source.principal_id = events.principal_id AND held_source.event_id = events.event_id
          )) AS owned
        FROM principals AS p JOIN journal_events AS events USING (principal_id)
        LEFT JOIN room_membership AS membership ON membership.principal_id = events.principal_id
          AND membership.room_id = events.room_id
        WHERE events.state = 'pending' AND events.room_id = ?
          AND (events.kind = 'route' OR (events.kind IN ('message', 'media', 'schedule_trigger') AND events.sender = ?))
          AND events.membership_epoch = COALESCE(membership.membership_epoch, 0)
          AND COALESCE(membership.departure_fenced, 0) = 0
        """,  # noqa: S608 - generated parameter markers and a fixed join
        (*bindings, room_id, owner_sender),
    )
    queued = []
    for row in rows:
        kind = EventKind(row["kind"])
        if (source := _scheduled_task_wake_source(row, kind, task_id)) is None:
            continue
        if row["owned"]:
            return ScheduledWakeEvidence(owned=True)
        queued.append(QueuedScheduledWake(row["principal_id"], row["sender"], kind, source))
    return ScheduledWakeEvidence(queued=tuple(queued))


def _scheduled_task_wake_source(row: Row, kind: EventKind, task_id: str) -> dict[str, object] | None:
    try:
        source = json.loads(row["source_json"])
    except (TypeError, ValueError):
        logger.exception("journal_event_row_unreadable", event_id=row["event_id"])
        return None
    content = source.get("content") if isinstance(source, dict) else None
    if not isinstance(content, dict):
        return None
    if kind == EventKind.ROUTE:
        # Only managed senders enter the journal as routes; this copy must also be addressed here.
        route = content.get(ROUTE_EVENT_TYPE)
        if not isinstance(route, dict) or route.get("entity") != matrix_user_of_principal(row["principal_id"]):
            return None
    origin = source_kind_from_content(content)
    if kind == EventKind.SCHEDULE_TRIGGER or (kind == EventKind.ROUTE and origin == SILENT_SCHEDULE_SOURCE_KIND):
        run = content.get(SILENT_SCHEDULE_RUN_CONTENT_KEY)
        matches = origin == SILENT_SCHEDULE_SOURCE_KIND and isinstance(run, dict) and run.get("task_id") == task_id
    else:
        if kind == EventKind.ROUTE:
            origin = automation_origin_from_content(content)
        matches = origin == SCHEDULED_SOURCE_KIND and content.get(SCHEDULED_TASK_ID_KEY) == task_id
    return source if matches else None
