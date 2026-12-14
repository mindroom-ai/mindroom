"""Read durable proof of answered requester turns for the replay guard."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import TYPE_CHECKING

from mindroom.run_metadata_keys import AI_RUN_METADATA_KEY

from .identity import encode_thread_id
from .journal import TURN_BACKED_KIND_PLACEHOLDERS, TURN_BACKED_KIND_VALUES
from .membership_state import current_active_membership_epoch
from .outbox import active_run_outcome

if TYPE_CHECKING:
    from .backend import Transaction

__all__ = [
    "DEFAULT_ANSWERED_TURN_LIMIT",
    "AnsweredThreadTurnPage",
    "AnsweredThreadTurnSource",
    "AnsweredTurnCursor",
    "answered_thread_turn_sources_after",
]

DEFAULT_ANSWERED_TURN_LIMIT = 32
_AUTHORED_TS = "CASE WHEN source.discovery_event_id IS NULL THEN event.origin_server_ts ELSE visible.created_ts END"

# The order of an answered source: authored timestamp, journal receipt order, reply span ID.
type AnsweredTurnCursor = tuple[int, int, str]


def _is_completed_ai_run_payload(payload_json: str) -> bool:
    """An acknowledged fixed notice also looks successful, but does not identify an AI run."""
    try:
        content = json.loads(payload_json)
    except json.JSONDecodeError:
        return False
    if not isinstance(content, dict):
        return False
    relation = content.get("m.relates_to")
    if isinstance(relation, dict) and relation.get("rel_type") == "m.replace":
        content = content.get("m.new_content")
    ai_run = content.get(AI_RUN_METADATA_KEY) if isinstance(content, dict) else None
    if not isinstance(ai_run, dict) or ai_run.get("status") != "completed":
        return False
    run_id = ai_run.get("run_id")
    return isinstance(run_id, str) and bool(run_id.strip())


@dataclass(frozen=True, slots=True)
class AnsweredThreadTurnSource:
    """A successfully answered source whose retained message can prove its thread."""

    event_id: str
    discovery_event_id: str | None
    visible_content_json: str
    visible_sender: str
    visible_event_type: str
    in_thread: bool


@dataclass(frozen=True, slots=True)
class AnsweredThreadTurnPage:
    """Answer proofs from one bounded read and the cursor past its last scanned row."""

    sources: tuple[AnsweredThreadTurnSource, ...]
    next_cursor: AnsweredTurnCursor | None


def answered_thread_turn_sources_after(
    transaction: Transaction,
    principal_id: str,
    *,
    agent_name: str,
    room_id: str,
    thread_id: str,
    requester_id: str,
    speaker: str | None,
    after_origin_server_ts: int,
    source_event_ids: tuple[str, ...],
    discovery_event_ids: tuple[str, ...] = (),
    before: AnsweredTurnCursor | None = None,
    limit: int = DEFAULT_ANSWERED_TURN_LIMIT,
) -> AnsweredThreadTurnPage:
    """Read a page of answered sources authored and admitted after the candidate's sources.

    Every logical source and selected edit needs a receipt. Discovery aliases may be hydrated
    without a journal row, but any receipts they have also constrain the proof.
    """
    if limit < 1:
        msg = "Answered turn page limit must be positive"
        raise ValueError(msg)
    if not source_event_ids:
        return AnsweredThreadTurnPage((), None)
    epoch = current_active_membership_epoch(transaction, principal_id, room_id)
    if epoch is None:
        return AnsweredThreadTurnPage((), None)
    # Authored time alone cannot distinguish replay from a prompt first seen after the answer.
    required_ids = tuple(dict.fromkeys(source_event_ids))
    receipt_ids = (*required_ids, *discovery_event_ids)
    watermark = transaction.fetchone(
        f"""
        SELECT MAX(receipt_order) AS receipt_order FROM journal_events
        WHERE principal_id = ? AND room_id = ? AND event_id IN ({", ".join("?" for _ in receipt_ids)})
        HAVING COUNT(*) FILTER (WHERE event_id IN ({", ".join("?" for _ in required_ids)})) = ?
        """,  # noqa: S608 - only fixed SQL and generated placeholders
        (principal_id, room_id, *receipt_ids, *required_ids, len(required_ids)),
    )
    if watermark is None:
        return AnsweredThreadTurnPage((), None)
    before_clause = ""
    before_values = ()
    if before is not None:
        before_ts, before_receipt_order, before_span_id = before
        before_clause = f"""
          AND ({_AUTHORED_TS} < ? OR ({_AUTHORED_TS} = ? AND (
            event.receipt_order < ? OR (event.receipt_order = ? AND span.span_id < ?)
          )))
        """
        before_values = (before_ts, before_ts, before_receipt_order, before_receipt_order, before_span_id)
    # CROSS JOIN anchors SQLite on this thread's completed replies, not every source of this principal.
    rows = transaction.fetchall(
        f"""
        SELECT event.event_id, {_AUTHORED_TS} AS authored_ts, event.receipt_order, span.span_id,
               source.discovery_event_id, visible.content_json AS visible_content_json,
               visible.sender AS visible_sender, visible.event_type AS visible_event_type,
               (visible.thread_id = reply.thread_id OR visible.logical_event_id = reply.thread_id) AS in_thread,
               delivery.membership_epoch, delivery.result_json, delivery.payload_json
        FROM reply_messages AS reply
        CROSS JOIN reply_spans AS span
        CROSS JOIN matrix_delivery_outbox AS delivery
        CROSS JOIN reply_span_sources AS logical
        CROSS JOIN journal_events AS event
        CROSS JOIN turn_sources AS source
        CROSS JOIN turns AS turn
        JOIN visible_messages AS visible
          ON visible.principal_id = event.principal_id AND visible.room_id = event.room_id AND visible.membership_epoch = ?
          AND visible.logical_event_id = COALESCE(source.discovery_event_id, event.event_id)
        WHERE reply.principal_id = ? AND reply.entity_name = ? AND reply.room_id = ?
          AND reply.state = 'completed' AND reply.thread_id IS NOT NULL AND reply.thread_id = ?
          AND span.principal_id = reply.principal_id AND span.reply_id = reply.reply_id AND span.outcome = 'completed'
          AND delivery.principal_id = span.principal_id AND delivery.delivery_id = span.delivery_id
          AND delivery.span_id = span.span_id AND delivery.room_id = reply.room_id
          AND delivery.stage = 'final' AND delivery.retired = 0
          AND delivery.acknowledged_event_id IS NOT NULL AND delivery.result_json IS NOT NULL
          AND delivery.payload_json IS NOT NULL
          AND logical.principal_id = span.principal_id AND logical.span_id = span.span_id AND logical.role = 'logical'
          AND event.principal_id = logical.principal_id AND event.event_id = logical.event_id
          AND event.room_id = reply.room_id AND event.kind IN ({TURN_BACKED_KIND_PLACEHOLDERS})
          AND event.receipt_order > ?
          -- turn_sources.sender stores the attributed requester, not the Matrix transport sender.
          AND source.agent_name = reply.entity_name AND source.event_id = event.event_id
          AND source.disposition IS NULL AND source.sender = ? AND source.speaker IS NOT DISTINCT FROM ?
          AND turn.agent_name = source.agent_name AND turn.turn_key = source.turn_key
          AND turn.room_id = reply.room_id AND turn.completed AND NOT turn.command_execution_started
          AND turn.requester_id = ?
          -- A batch can answer in a thread while carrying prompts authored outside it.
          -- A message with no native thread can still inherit one through its original relations.
          AND visible.content_json IS NOT NULL
          AND (visible.thread_id = reply.thread_id OR visible.logical_event_id = reply.thread_id
            OR (visible.thread_id = ? AND visible.revision_event_id = visible.logical_event_id))
          -- A steward can route an old message after a later one was written. Compare authored timestamps.
          AND ({_AUTHORED_TS}) > ?
          -- A text selection is not an independent prompt even after settlement removes the live selection.
          AND NOT EXISTS (
              SELECT 1 FROM interactive_questions AS question
              WHERE question.principal_id = event.principal_id
                AND question.consumed_by_source_event_id = event.event_id
          )
          AND NOT EXISTS (
              SELECT 1 FROM event_redactions AS redaction
              WHERE redaction.agent_name = source.agent_name AND redaction.room_id = event.room_id
                AND redaction.event_id IN (event.event_id, source.discovery_event_id)
          )
          AND (
              -- A question redaction removes the consumption record, but not the selection span's discovery alias.
              (source.discovery_event_id IS NULL AND visible.sender = event.sender AND NOT EXISTS (
                  SELECT 1 FROM reply_span_sources AS discovery
                  WHERE discovery.principal_id = span.principal_id AND discovery.span_id = span.span_id
                    AND discovery.role = 'discovery'
              ))
              OR (event.kind = 'route' AND EXISTS (
                  SELECT 1 FROM reply_span_sources AS discovery
                  WHERE discovery.principal_id = span.principal_id AND discovery.span_id = span.span_id
                    AND discovery.role = 'discovery' AND discovery.event_id = source.discovery_event_id
              ))
          )
          {before_clause}
        ORDER BY authored_ts DESC, event.receipt_order DESC, span.span_id DESC
        LIMIT ?
        """,  # noqa: S608 - only fixed SQL and generated placeholders
        (
            epoch,
            principal_id,
            agent_name,
            room_id,
            thread_id,
            *TURN_BACKED_KIND_VALUES,
            watermark["receipt_order"],
            requester_id,
            speaker,
            requester_id,
            encode_thread_id(None),
            after_origin_server_ts,
            *before_values,
            limit,
        ),
    )
    # A full page can contain no proof; advance past the raw rows, not just the accepted sources.
    next_cursor = None
    if len(rows) == limit:
        last = rows[-1]
        next_cursor = (last["authored_ts"], last["receipt_order"], last["span_id"])
    sources = tuple(
        AnsweredThreadTurnSource(
            event_id=row["event_id"],
            discovery_event_id=row["discovery_event_id"],
            visible_content_json=row["visible_content_json"],
            visible_sender=row["visible_sender"],
            visible_event_type=row["visible_event_type"],
            in_thread=bool(row["in_thread"]),
        )
        for row in rows
        if active_run_outcome(row, epoch) is True and _is_completed_ai_run_payload(row["payload_json"])
    )
    return AnsweredThreadTurnPage(sources, next_cursor)
