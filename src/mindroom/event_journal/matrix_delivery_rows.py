"""The transactions that record a Matrix delivery together with the journal, reply, and turn rows it couples to.

The outbox's own rows live in ``outbox``. What lives here writes them in the
same commit as the facts a delivery hands over -- the turn it settles, the
reply row its lifecycle rule chose, the projection an acknowledgement makes
visible -- so no crash can leave one without the other.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from mindroom import reply_lifecycle as rl
from mindroom.matrix_content_keys import SILENT_SCHEDULE_RUN_EVENT_TYPE
from mindroom.reply_lifecycle import WriteStage as DeliveryStage
from mindroom.run_metadata_keys import AI_RUN_METADATA_KEY

from . import journal, outbox, replies, reply_messages, reply_spans, turn_rows
from .identity import agent_of_principal, encode_thread_id
from .membership_state import (
    claim_active_membership_epoch,
    claim_membership_epoch,
    current_active_membership_epoch,
    current_membership_epoch,
)
from .models import (
    TURN_BACKED_KINDS,
    DeliveryAcknowledgement,
    FinalAnswerEnqueue,
    PermanentDeliveryFailure,
    ReplyRowFacts,
)
from .projection import discard_delivery_event, project
from .replies import AppliedTransition, ReplyRowEnqueue

if TYPE_CHECKING:
    from collections.abc import Mapping

    from .backend import Row, Transaction
    from .projection import ProjectedEvent
    from .replies import Decide, PostCommitEffect, PreparedReplyRow, ReplyRowRequest

__all__ = [
    "AnsweredThreadTurnSource",
    "ReplyRowRefusedError",
    "acknowledge_delivery",
    "acknowledged_response_outcomes",
    "answered_thread_turn_sources_after",
    "enqueue_delivery",
    "enqueue_final_answer",
    "enqueue_reply_row",
    "record_permanent_failure",
    "retire_delivery",
    "settle_silent_run",
    "turn_membership_is_current",
]


class ReplyRowRefusedError(Exception):
    """The outbox refused a reply row the lifecycle had already decided; roll both back."""


def enqueue_delivery(
    transaction: Transaction,
    principal_id: str,
    *,
    delivery_id: str,
    admitted_event_id: str,
    stage: DeliveryStage,
    event_type: str,
    room_id: str,
    thread_id: str | None,
    payload: Mapping[str, object] | None = None,
    response_intent: Mapping[str, object] | None = None,
    result: Mapping[str, object] | None,
    edits_event_id: str | None,
    permanent_failure_reason: str | None = None,
    edit_target_pending: bool = False,
    reply_id: str | None = None,
    span_id: str | None = None,
    reply_sequence: int | None = None,
    reply_row: ReplyRowFacts | None = None,
) -> str | None:
    """Record delivery intent unless the membership that admitted ``admitted_event_id``, which authorized it, has ended.

    The fence retires a room's unattempted deliveries because they answer a
    conversation the bot has left. This closes the other half of the same
    window: a turn that was still running when the fence committed would
    otherwise write its answer back in afterwards, and the fence has already
    been and gone. Because both are writes that claim the membership row, the
    two possible orderings are "enqueued, then retired" and "fenced, then
    refused". Neither leaves a sendable answer behind, while the retired row
    prevents a later stage from adopting the rejoined membership.

    An already-attempted row remains recoverable, and deliberately so. Its
    outcome is unknown -- the homeserver may be holding it -- and refusing the
    retry would strand it unacknowledged forever while leaving whatever it
    sent visible. Same-device recovery can reuse the frozen transaction ID;
    changed-device recovery first reconciles exact room history and then
    follows the delivery type's explicit replay-or-retain policy.

    """
    admitted_owner = journal.admitted_membership_owner(transaction, principal_id, admitted_event_id)
    attempted = outbox.is_attempted(
        transaction,
        principal_id,
        delivery_id=delivery_id,
        stage=stage,
    )
    if attempted:
        ownership = outbox.delivery_ownership(
            transaction,
            principal_id,
            delivery_id=delivery_id,
            stage=stage,
        )
        if ownership is None:
            msg = f"Attempted delivery {delivery_id!r}/{stage.value!r} has no outbox row"
            raise RuntimeError(msg)
        _stored_room_id, membership_epoch = ownership
    elif admitted_owner is None:
        active_epoch = claim_active_membership_epoch(
            transaction,
            principal_id,
            room_id=room_id,
        )
        if active_epoch is None:
            return None
        membership_epoch = active_epoch
    else:
        admitted_room_id, admitted_epoch = admitted_owner
        if admitted_room_id != room_id or not claim_membership_epoch(
            transaction,
            principal_id,
            room_id=room_id,
            expected_membership_epoch=admitted_epoch,
        ):
            return None
        membership_epoch = admitted_epoch
    return outbox.enqueue(
        transaction,
        principal_id,
        delivery_id=delivery_id,
        stage=stage,
        event_type=event_type,
        room_id=room_id,
        membership_epoch=membership_epoch,
        thread_id=thread_id,
        payload=payload,
        response_intent=response_intent,
        result=result,
        edits_event_id=edits_event_id,
        edit_target_pending=edit_target_pending,
        permanent_failure_reason=permanent_failure_reason,
        reply_id=reply_id,
        span_id=span_id,
        reply_sequence=reply_sequence,
        reply_row=reply_row,
    )


def enqueue_final_answer(
    transaction: Transaction,
    principal_id: str,
    *,
    delivery_id: str,
    event_type: str,
    room_id: str,
    thread_id: str | None,
    payload: Mapping[str, object] | None = None,
    response_intent: Mapping[str, object] | None = None,
    result: Mapping[str, object] | None,
    edits_event_id: str | None,
    permanent_failure_reason: str | None,
    turn_key: str | None,
) -> FinalAnswerEnqueue | None:
    """Record a FINAL answer and settle what its bound turn answers; a refusal settles nothing.

    Nothing durable would owe the answer after a refusal, so the turn stays the
    journal's.
    """
    transaction_id = enqueue_delivery(
        transaction,
        principal_id,
        delivery_id=delivery_id,
        admitted_event_id=delivery_id,
        stage=DeliveryStage.FINAL,
        event_type=event_type,
        room_id=room_id,
        thread_id=thread_id,
        payload=payload,
        response_intent=response_intent,
        result=result,
        edits_event_id=edits_event_id,
        permanent_failure_reason=permanent_failure_reason,
    )
    if transaction_id is None:
        return None
    bound = (
        None
        if turn_key is None
        else turn_rows.bind_final_delivery(
            transaction,
            agent_of_principal(principal_id),
            delivery_id=delivery_id,
            room_id=room_id,
            turn_key=turn_key,
        )
    )
    settled = tuple(dict.fromkeys(bound or (delivery_id,)))
    journal.settle_many(transaction, principal_id, settled)
    return FinalAnswerEnqueue(transaction_id=transaction_id, settled_event_ids=settled)


def settle_silent_run(
    transaction: Transaction,
    principal_id: str,
    *,
    reply_id: str,
    span_id: str,
    author_generation: str,
    decide: Decide,
    delivery_id: str,
    payload: Mapping[str, object],
) -> tuple[AppliedTransition, bool]:
    """Give the outbox a frozen audit in the same commit that settles the trigger."""
    enqueued = False

    def decide_and_enqueue(reply: rl.Reply, span: rl.Span) -> rl.Transition:
        nonlocal enqueued
        transition = decide(reply, span)
        if (
            transition.applied
            and any(ended.outcome is rl.SpanOutcome.SUPPRESSED for ended in transition.spans)
            and any(isinstance(effect, rl.SettleSources) for effect in transition.effects)
            and reply.event_id is None
            and transition.reply is not None
            and transition.reply.event_id is None
            and not replies.has_unresolved_rows(transaction, principal_id, reply_id)
        ):
            # The trigger authorizes the send. The audit is not a reply row and never binds a visible event.
            enqueued = (
                enqueue_delivery(
                    transaction,
                    principal_id,
                    delivery_id=delivery_id,
                    admitted_event_id=span.sources.pending_event_ids[0],
                    stage=DeliveryStage.FINAL,
                    event_type=SILENT_SCHEDULE_RUN_EVENT_TYPE,
                    room_id=reply.room_id,
                    thread_id=reply.thread_id,
                    payload=payload,
                    result=None,
                    edits_event_id=None,
                )
                is not None
            )
        return transition

    applied = replies.decide_on_span(
        transaction,
        principal_id,
        reply_id=reply_id,
        span_id=span_id,
        decide=decide_and_enqueue,
        author_generation=author_generation,
    )
    return applied, enqueued


def turn_membership_is_current(
    transaction: Transaction,
    principal_id: str,
    *,
    turn_id: str,
    room_id: str,
) -> bool:
    """Return whether the membership that admitted a turn is still the room's."""
    owner = journal.admitted_membership_owner(transaction, principal_id, turn_id)
    if owner is None:
        owner = outbox.turn_ownership(transaction, principal_id, delivery_id=turn_id)
    if owner is None:
        # Nothing admitted or enqueued this turn, so no membership owns it yet.
        return True
    owner_room_id, owner_epoch = owner
    return owner_room_id == room_id and owner_epoch == current_membership_epoch(
        transaction,
        principal_id,
        room_id,
    )


def record_permanent_failure(
    transaction: Transaction,
    principal_id: str,
    *,
    delivery_id: str,
    stage: DeliveryStage,
    reason: str,
    expected_response_intent: Mapping[str, object] | None = None,
) -> PermanentDeliveryFailure:
    """Stop retrying one refused payload, applying the rule of every reply row the refusal fails."""
    failed_rows, acknowledged = outbox.record_permanent_failure(
        transaction,
        principal_id,
        delivery_id=delivery_id,
        stage=stage,
        reason=reason,
        expected_response_intent=expected_response_intent,
    )
    effects: list[PostCommitEffect] = []
    for failed_id, failed_stage in failed_rows:
        delivery = outbox.load(transaction, principal_id, delivery_id=failed_id, stage=failed_stage)
        applied = None if delivery is None else replies.fail_row(transaction, principal_id, delivery)
        if applied is not None:
            effects.extend(applied.post_commit)
    return PermanentDeliveryFailure(acknowledged_event_id=acknowledged, reply_effects=tuple(effects))


def retire_delivery(
    transaction: Transaction,
    principal_id: str,
    *,
    delivery_id: str,
    stage: DeliveryStage,
    room_id: str,
    membership_epoch: int,
) -> str | None:
    """Retain an obsolete send as an identity tombstone, or return its ACK."""
    # Projection and acknowledgement take the membership row before
    # the delivery row. Retirement uses the same order, so an echo
    # either projects first and is removed below, or observes the
    # committed tombstone and is refused.
    claim_membership_epoch(
        transaction,
        principal_id,
        room_id=room_id,
        expected_membership_epoch=membership_epoch,
    )
    delivery = outbox.retire(
        transaction,
        principal_id,
        delivery_id=delivery_id,
        stage=stage,
        room_id=room_id,
        membership_epoch=membership_epoch,
    )
    if delivery is None:
        return None
    if delivery.retired and delivery.edits_event_id is not None:
        discard_delivery_event(
            transaction,
            principal_id,
            event_id=delivery.edits_event_id,
        )
    return delivery.acknowledged_event_id


def acknowledged_response_outcomes(
    transaction: Transaction,
    principal_id: str,
    source_event_ids: tuple[str, ...],
) -> dict[str, bool]:
    """Read final run outcomes for the logical sources they actually answer.

    The stored flag only describes generation. The ACK and completed span prove that
    the answer reached delivery, as the live response path also requires.
    """
    outcomes: dict[str, bool] = {}
    for event_id in source_event_ids:
        for row in transaction.fetchall(
            """
            SELECT delivery.result_json, delivery.room_id, delivery.membership_epoch
            FROM reply_span_sources AS source
            JOIN reply_spans AS span
              ON span.principal_id = source.principal_id AND span.span_id = source.span_id
            JOIN matrix_delivery_outbox AS delivery
              ON delivery.principal_id = span.principal_id AND delivery.delivery_id = span.delivery_id
              AND delivery.span_id = span.span_id AND delivery.stage = 'final'
            WHERE source.principal_id = ? AND source.event_id = ? AND source.role = 'logical'
              AND span.outcome = 'completed' AND delivery.retired = 0
              AND delivery.acknowledged_event_id IS NOT NULL AND delivery.result_json IS NOT NULL
            ORDER BY delivery.created_at_ns, span.span_id
            """,
            (principal_id, event_id),
        ):
            epoch = current_active_membership_epoch(transaction, principal_id, row["room_id"])
            if (succeeded := _active_run_outcome(row, epoch)) is not None:
                outcomes[event_id] = succeeded
                break
    return outcomes


def _active_run_outcome(delivery: Row, active_epoch: int | None) -> bool | None:
    # Reconciliation can ACK a stale membership's send only to discard it, not to answer the prompt.
    if active_epoch is None or delivery["membership_epoch"] != active_epoch:
        return None
    result = json.loads(delivery["result_json"])
    succeeded = result.get(outbox.RUN_SUCCEEDED_RESULT_KEY) if isinstance(result, dict) else None
    return succeeded if type(succeeded) is bool else None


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
    run_id, model = ai_run.get("run_id"), ai_run.get("model")
    return (isinstance(run_id, str) and bool(run_id.strip())) or (isinstance(model, dict) and bool(model))


@dataclass(frozen=True, slots=True)
class AnsweredThreadTurnSource:
    """A successfully answered source whose retained message can prove its thread."""

    event_id: str
    discovery_event_id: str | None
    visible_content_json: str
    visible_sender: str
    visible_event_type: str
    in_thread: bool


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
    exclude_event_ids: tuple[str, ...],
) -> tuple[AnsweredThreadTurnSource, ...]:
    """Read newer sources with a successful final answer in this thread, plus their membership evidence."""
    epoch = current_active_membership_epoch(transaction, principal_id, room_id)
    if epoch is None:
        return ()
    kinds = tuple(sorted(TURN_BACKED_KINDS))
    kind_slots = ", ".join("?" for _ in kinds)
    excluded = f"AND event.event_id NOT IN ({', '.join('?' for _ in exclude_event_ids)})" if exclude_event_ids else ""
    # CROSS JOIN anchors SQLite on this thread's completed replies, not every source of this principal.
    rows = transaction.fetchall(
        f"""
        SELECT event.event_id,
               CASE WHEN source.discovery_event_id IS NULL THEN event.origin_server_ts ELSE visible.created_ts END
                 AS authored_ts,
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
          AND event.room_id = reply.room_id AND event.kind IN ({kind_slots}) {excluded}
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
          AND (CASE WHEN source.discovery_event_id IS NULL THEN event.origin_server_ts ELSE visible.created_ts END) > ?
          AND NOT EXISTS (
              SELECT 1 FROM event_redactions AS redaction
              WHERE redaction.agent_name = source.agent_name AND redaction.room_id = event.room_id
                AND redaction.event_id IN (event.event_id, source.discovery_event_id)
          )
          AND (
              (source.discovery_event_id IS NULL AND visible.sender = event.sender)
              OR (event.kind = 'route' AND EXISTS (
                  SELECT 1 FROM reply_span_sources AS discovery
                  WHERE discovery.principal_id = span.principal_id AND discovery.span_id = span.span_id
                    AND discovery.role = 'discovery' AND discovery.event_id = source.discovery_event_id
              ))
          )
        ORDER BY authored_ts DESC, event.receipt_order DESC
        """,  # noqa: S608 - only generated placeholders
        (
            epoch,
            principal_id,
            agent_name,
            room_id,
            thread_id,
            *kinds,
            *exclude_event_ids,
            requester_id,
            speaker,
            requester_id,
            encode_thread_id(None),
            after_origin_server_ts,
        ),
    )
    return tuple(
        AnsweredThreadTurnSource(
            event_id=row["event_id"],
            discovery_event_id=row["discovery_event_id"],
            visible_content_json=row["visible_content_json"],
            visible_sender=row["visible_sender"],
            visible_event_type=row["visible_event_type"],
            in_thread=bool(row["in_thread"]),
        )
        for row in rows
        if _active_run_outcome(row, epoch) is True and _is_completed_ai_run_payload(row["payload_json"])
    )


def acknowledge_delivery(
    transaction: Transaction,
    principal_id: str,
    *,
    delivery_id: str,
    stage: DeliveryStage,
    event_id: str,
    delivered_projections: tuple[ProjectedEvent, ...],
    terminal_response_event_id: str | None,
) -> DeliveryAcknowledgement:
    """Record the Matrix event one claimed delivery produced, with what it projects and completes, if nothing else has."""
    ownership = outbox.claim_active_delivery_ownership(
        transaction,
        principal_id,
        delivery_id=delivery_id,
        stage=stage,
    )
    bound = outbox.acknowledge(
        transaction,
        principal_id,
        delivery_id=delivery_id,
        stage=stage,
        event_id=event_id,
    )
    if not bound:
        # Lost the row. Whatever is on it now is the answer this delivery
        # resolves to, and the caller has to be told that rather than its
        # own event id -- everything downstream records what `flush`
        # returns, so a loser reporting its own send is how the outbox and
        # the turn record end up naming different events. A loser must not
        # write the record either: a terminal record pointing somewhere
        # else is the disagreement this whole transaction exists to prevent.
        settled = transaction.fetchone(
            """
            SELECT acknowledged_event_id FROM matrix_delivery_outbox
            WHERE principal_id = ? AND delivery_id = ? AND stage = ?
            """,
            (principal_id, delivery_id, stage.value),
        )
        return DeliveryAcknowledgement(
            settled_event_id=None if settled is None else str(settled["acknowledged_event_id"]),
        )
    if ownership is None:
        discard_delivery_event(
            transaction,
            principal_id,
            event_id=event_id,
        )
    else:
        if terminal_response_event_id is not None:
            turn_rows.complete_bound_delivery(
                transaction,
                agent_of_principal(principal_id),
                delivery_id=delivery_id,
                response_event_id=terminal_response_event_id,
            )
        for delivered_projection in delivered_projections:
            project(
                transaction,
                principal_id,
                delivered_projection,
                receipt_order=0,
                membership_epoch=ownership[1],
            )
    delivery = outbox.load(transaction, principal_id, delivery_id=delivery_id, stage=stage)
    reply_applied = (
        None
        if delivery is None
        else replies.acknowledge_row(
            transaction,
            principal_id,
            delivery,
            event_id=event_id,
            membership_current=ownership is not None,
        )
    )
    return DeliveryAcknowledgement(
        settled_event_id=event_id,
        reply_effects=() if reply_applied is None else reply_applied.post_commit,
    )


def _decide_reply_row(
    transaction: Transaction,
    principal_id: str,
    request: ReplyRowRequest,
) -> ReplyRowEnqueue | tuple[rl.Reply, rl.Span, rl.Transition]:
    """Return the row a retried write resolves to, or the reply, span, and transition the rule decided."""
    if request.create is not None:
        claim = request.create.claim
        earlier = reply_spans.latest_for_delivery(transaction, principal_id, claim.delivery_id)
        if earlier is not None:
            # A retried acknowledgement finds the reply its first attempt created,
            # and resolves that attempt's row instead of writing another.
            created = reply_messages.lock(transaction, principal_id, earlier.reply_id)
            assert created is not None
            reused = _span_row(transaction, principal_id, created, earlier, rl.WriteStage.INITIAL)
            assert reused is not None, "an acknowledgement's reply is created with its INITIAL row"
            return replace(
                reused,
                applied=AppliedTransition(
                    transition=rl.Transition(outcome=rl.Outcome.DUPLICATE, reply=created, spans=(earlier,)),
                    post_commit=(),
                ),
            )
        transition = rl.interactive_acknowledgement(claim, shown=request.create.shown)
        assert transition.reply is not None
        reply, span = transition.reply, transition.spans[0]
    else:
        assert request.decide is not None
        reply, span = replies.lock_reply_and_span(transaction, principal_id, request.reply_id, request.span_id)
        earlier = _span_row(transaction, principal_id, reply, span, request.stage)
        if earlier is not None:
            return earlier
        transition = (
            rl.Transition(outcome=rl.Outcome.STALE, reply=reply)
            if replies.retired(transaction, principal_id, span, author_generation=request.author_generation)
            else request.decide(reply, span)
        )
    return reply, span, transition


# Every reply row is a room message.
_REPLY_ROW_EVENT_TYPE = "m.room.message"


def enqueue_reply_row(
    transaction: Transaction,
    principal_id: str,
    request: ReplyRowRequest,
    prepared: PreparedReplyRow,
) -> ReplyRowEnqueue:
    """Decide one reply write with its lifecycle rule and record the row it chose, in one transaction.

    The rule runs against the locked reply and its span as they are now, so a
    payload rendered before a Stop or deletion committed is refused rather
    than written (``Outcome.RECOMPUTE``). Sources the rule settles are settled
    here, replacing the turn handoff a plain ``FINAL`` carries.
    """
    decided = _decide_reply_row(transaction, principal_id, request)
    if isinstance(decided, ReplyRowEnqueue):
        return decided
    reply, span, transition = decided
    if not transition.applied or transition.row is None:
        return ReplyRowEnqueue(
            applied=replies.with_ended_span(replies.apply(transaction, principal_id, transition), span),
            settled_event_ids=replies.settled_event_ids(transaction, principal_id, transition),
        )
    row = transition.row
    stage = row.stage
    edits_event_id = None if stage is DeliveryStage.INITIAL else reply.event_id
    # A row waits for the reply's event only while an earlier row may still create it. With none left, as when
    # Matrix refused the only create for good, the row creates the event itself.
    edit_target_pending = (
        edits_event_id is None
        and stage is not DeliveryStage.INITIAL
        and replies.has_unresolved_rows(transaction, principal_id, reply.reply_id)
    )
    facts = ReplyRowFacts(placeholder_only=request.placeholder_only)
    if stage is DeliveryStage.EDIT:
        delivery_id = replies.edit_delivery_id(span.delivery_id, row.sequence)
        if not claim_membership_epoch(
            transaction,
            principal_id,
            room_id=reply.room_id,
            expected_membership_epoch=reply.membership_epoch,
        ):
            raise ReplyRowRefusedError
        transaction_id = outbox.enqueue(
            transaction,
            principal_id,
            delivery_id=delivery_id,
            stage=stage,
            event_type=_REPLY_ROW_EVENT_TYPE,
            room_id=reply.room_id,
            membership_epoch=reply.membership_epoch,
            thread_id=reply.thread_id,
            payload=prepared.payload,
            response_intent=prepared.response_intent,
            result=prepared.result,
            edits_event_id=edits_event_id,
            edit_target_pending=edit_target_pending,
            reply_id=reply.reply_id,
            span_id=span.span_id,
            reply_sequence=row.sequence,
            reply_row=facts,
        )
    else:
        delivery_id = span.delivery_id
        transaction_id = enqueue_delivery(
            transaction,
            principal_id,
            delivery_id=delivery_id,
            # The message driving the span authorized its rows, whatever names them.
            admitted_event_id=span.sources.pending_event_ids[0],
            stage=stage,
            event_type=_REPLY_ROW_EVENT_TYPE,
            room_id=reply.room_id,
            thread_id=reply.thread_id,
            payload=prepared.payload,
            response_intent=prepared.response_intent,
            result=prepared.result,
            edits_event_id=edits_event_id,
            edit_target_pending=edit_target_pending,
            reply_id=reply.reply_id,
            span_id=span.span_id,
            reply_sequence=row.sequence,
            reply_row=facts,
        )
    if transaction_id is None:
        raise ReplyRowRefusedError
    applied = replies.apply(transaction, principal_id, transition)
    return ReplyRowEnqueue(
        applied=applied,
        delivery_id=delivery_id,
        stage=stage,
        settled_event_ids=replies.settled_event_ids(transaction, principal_id, transition),
        sequence=row.sequence,
    )


def _span_row(
    transaction: Transaction,
    principal_id: str,
    reply: rl.Reply,
    span: rl.Span,
    stage: rl.WriteStage | None,
) -> ReplyRowEnqueue | None:
    """Return the span's INITIAL or FINAL row already recorded, which a retried write resolves to.

    A send that failed after its row was recorded leaves the row owed; writing
    it again would decide a second time against a span that has moved on. The
    stored row keeps its payload, as a re-enqueued attempted row does.
    """
    if stage not in {rl.WriteStage.INITIAL, rl.WriteStage.FINAL}:
        return None
    stored = outbox.load(transaction, principal_id, delivery_id=span.delivery_id, stage=stage)
    if stored is None or stored.reply_id != reply.reply_id:
        return None
    if stage is rl.WriteStage.FINAL and stored.span_id != span.span_id:
        return None
    return ReplyRowEnqueue(
        applied=AppliedTransition(
            transition=rl.Transition(outcome=rl.Outcome.DUPLICATE, reply=reply),
            post_commit=(),
        ),
        delivery_id=stored.delivery_id,
        stage=stage,
        sequence=stored.reply_sequence,
    )
