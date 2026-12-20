"""Transactional application of reply lifecycle transitions.

The pure rules in ``mindroom.reply_lifecycle`` decide; this module reads the
facts a rule needs inside the transaction that also performs the journal's coupled
durable step, writes what the rule decided, and runs the in-transaction
effects. Post-commit effects are returned to the caller.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from mindroom import reply_lifecycle as rl
from mindroom.logging_config import get_logger
from mindroom.message_target import ResponseLifecycleKey
from mindroom.reply_lifecycle import (
    CancelSpan,
    Effect,
    FenceApproval,
    Reply,
    SettleSources,
    Span,
    Transition,
)

from . import approval_continuations, goals, journal, outbox, reply_messages, reply_spans, turn_rows
from .identity import agent_of_principal
from .membership_state import claim_membership_epoch, current_active_membership_epoch
from .models import WORKFLOW_CONTROL_FOLLOW_UP_ID_PREFIX, EventKind
from .principal_rows import PrincipalRows

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from .backend import Transaction
    from .models import MatrixDelivery

__all__ = [
    "AppliedTransition",
    "ApprovalEnded",
    "Decide",
    "PostCommitEffect",
    "PreparedReplyRow",
    "ReplyCreation",
    "ReplyRowEnqueue",
    "ReplyRowRequest",
    "ReplyStopped",
    "ReplyStore",
    "SourcesSettled",
    "WakeApproval",
    "acknowledge_row",
    "apply",
    "approval_finished",
    "approval_released",
    "claim",
    "decide_on_span",
    "drop_replays",
    "edit_delivery_id",
    "end_entity_replies",
    "end_replies_of_deleted_source",
    "fail_row",
    "halt_goal",
    "has_open_delivery",
    "has_unresolved_rows",
    "lock_paused_reply",
    "lock_reply_and_span",
    "retired",
    "settled_event_ids",
    "with_ended_span",
]

logger = get_logger(__name__)


@dataclass(frozen=True, slots=True)
class WakeApproval:
    """After commit: wake the source of an approval a transition fenced, so its failure settlement runs."""

    approval_id: str


@dataclass(frozen=True, slots=True)
class ApprovalEnded:
    """After commit: the approval that held this reply ended.

    The claims that waited for it retry and the reply's debt is due; the
    conversation it held learns of its end from the approval signals.
    """

    reply_id: str


@dataclass(frozen=True, slots=True)
class ReplyStopped:
    """After commit: a Stop reached this reply, so the jobs its calls started stop waiting for approval."""

    reply_id: str


@dataclass(frozen=True, slots=True)
class SourcesSettled:
    """After commit: these journal sources settled with their reply, so the worker can forget their deferrals."""

    event_ids: tuple[str, ...]


# Effects the caller runs after the transaction commits.
type PostCommitEffect = CancelSpan | WakeApproval | ApprovalEnded | ReplyStopped | SourcesSettled


type Decide = Callable[[Reply, Span], Transition]


@dataclass(frozen=True, slots=True)
class AppliedTransition:
    """A committed transition and the work left for after the commit."""

    transition: Transition
    post_commit: tuple[PostCommitEffect, ...]


def _span_for(transaction: Transaction, principal_id: str, transition: Transition, span_id: str) -> Span:
    """Return a span as the transition left it, falling back to the stored row."""
    for span in transition.spans:
        if span.span_id == span_id:
            return span
    stored = reply_spans.load(transaction, principal_id, span_id)
    if stored is None:
        msg = f"Reply span {span_id} does not exist"
        raise RuntimeError(msg)
    return stored


def settled_event_ids(transaction: Transaction, principal_id: str, transition: Transition) -> tuple[str, ...]:
    """Return the journal sources a transition's effects settle."""
    settled: list[str] = []
    for effect in transition.effects:
        if isinstance(effect, SettleSources):
            settled.extend(_span_for(transaction, principal_id, transition, effect.span_id).sources.pending_event_ids)
    return tuple(dict.fromkeys(settled))


def apply(transaction: Transaction, principal_id: str, transition: Transition) -> AppliedTransition:
    """Write one transition and run its in-transaction effects; return the post-commit ones.

    The reply comes back with the approval that holds it after those effects,
    read from the continuations, so a caller never caches a hold the
    transaction removed.
    """
    if transition.unmodeled is not None:
        logger.warning(
            "reply_unmodeled",
            principal_id=principal_id,
            reply_id=None if transition.reply is None else transition.reply.reply_id,
            reason=transition.unmodeled,
        )
    reply_messages.persist(transaction, principal_id, transition)
    post_commit: list[PostCommitEffect] = []
    for effect in transition.effects:
        _run(transaction, principal_id, transition, effect, post_commit)
    if transition.reply is not None:
        # Dispatch failures (including preparation after admission) bypass normal turn settlement.
        if (
            transition.applied
            and transition.reply.state is rl.ReplyState.FAILED
            and transition.reply.owed_write is not None
            and transition.reply.owed_write.note in {rl.NoteKind.ERROR, rl.NoteKind.DELIVERY_FAILED}
        ):
            goals.pause_bound(transaction, transition.reply, "turn_error")
        held = reply_messages.held_by(transaction, principal_id, transition.reply.reply_id)
        if held != transition.reply.approval_id:
            transition = replace(transition, reply=replace(transition.reply, approval_id=held))
    return AppliedTransition(transition=transition, post_commit=tuple(post_commit))


def _run(
    transaction: Transaction,
    principal_id: str,
    transition: Transition,
    effect: Effect,
    post_commit: list[PostCommitEffect],
) -> None:
    match effect:
        case SettleSources(span_id=span_id, answered=answered):
            span = _span_for(transaction, principal_id, transition, span_id)
            reply = transition.reply
            assert reply is not None, "a settlement belongs to a reply's transition"
            journal.settle_many(transaction, principal_id, span.sources.pending_event_ids)
            if span.sources.pending_event_ids:
                post_commit.append(SourcesSettled(span.sources.pending_event_ids))
            # Nothing answers a turn whose every message the user deleted, whichever rule settles it.
            logical = span.sources.logical_source_event_ids
            if answered and not set(logical).issubset(
                turn_rows.deleted_events(transaction, reply.entity_name, reply.room_id, logical),
            ):
                turn_rows.complete_turn_of(transaction, reply.entity_name, logical)
        case rl.SettleGoal():
            assert transition.reply is not None
            goals.finish_bound(transaction, transition.reply, effect)
        case FenceApproval(approval_id=approval_id, kind=kind, detail=detail):
            failure = approval_continuations.ApprovalFailure(kind, detail)
            approval_continuations.fence(transaction, principal_id, approval_id=approval_id, failure=failure)
            post_commit.append(WakeApproval(approval_id))
        case CancelSpan():
            post_commit.append(effect)
        case _:
            msg = f"Reply effect {effect!r} has no transactional owner yet"
            raise NotImplementedError(msg)


def retired(transaction: Transaction, principal_id: str, span: Span, *, author_generation: str | None) -> bool:
    """Return whether a write on a running span comes from a bot instance that no longer owns the principal's replies.

    Such a span writes nothing more: the instance that took over replays its
    sources, and the retired one shuts down once it notices. A write the
    span's own task makes names its instance as ``author_generation``, so a
    retired instance's resume is refused too. A resume an older instance left
    running stays open to the owner's approval recovery, which ends it.
    """
    if span.ended:
        return False
    active = reply_messages.active_generation(transaction, principal_id)
    if active is None:
        return False
    if author_generation is not None and author_generation != active:
        return True
    return span.kind is not rl.SpanKind.APPROVAL_RESUME and span.bot_generation != active


def lock_reply_and_span(transaction: Transaction, principal_id: str, reply_id: str, span_id: str) -> tuple[Reply, Span]:
    """Lock one reply and read the named span, raising when either does not exist."""
    reply = reply_messages.lock(transaction, principal_id, reply_id)
    span = reply_spans.load(transaction, principal_id, span_id)
    if reply is None or span is None:
        msg = f"Reply {reply_id} or span {span_id} does not exist"
        raise RuntimeError(msg)
    return reply, span


def decide_on_span(
    transaction: Transaction,
    principal_id: str,
    *,
    reply_id: str,
    span_id: str,
    decide: Decide,
    author_generation: str | None = None,
) -> AppliedTransition:
    """Lock one reply, read the named span, apply the rule, and write what it decided.

    ``author_generation`` names the bot instance of the span's own task, when it writes.
    """
    reply, span = lock_reply_and_span(transaction, principal_id, reply_id, span_id)
    if retired(transaction, principal_id, span, author_generation=author_generation):
        return AppliedTransition(transition=rl.Transition(outcome=rl.Outcome.STALE, reply=reply), post_commit=())
    return with_ended_span(apply(transaction, principal_id, decide(reply, span)), span)


def with_ended_span(applied: AppliedTransition, span: Span) -> AppliedTransition:
    """Return a refused decision carrying its span when that span already ended, so the task running it learns so.

    A deletion or departure ends a running span from outside; the span's own
    exits are then refused, and must stop trying.
    """
    if applied.transition.applied or not span.ended or applied.transition.spans:
        return applied
    return replace(applied, transition=replace(applied.transition, spans=(span,)))


def lock_paused_reply(
    transaction: Transaction,
    principal_id: str,
    continuation: approval_continuations.ApprovalContinuation,
) -> Reply | None:
    """Lock the reply a continuation paused, before the continuation itself.

    A departure locks a room's replies before their continuations, and so
    does every path that reads a continuation to change its reply. A pause or
    an advance writes its continuation first and then locks the reply, as a
    source deletion it races locks the source and then the reply; one writer
    per journal runs them one at a time.
    """
    assert continuation.span_id is not None, "a stored continuation names the span whose pause created it"
    span = reply_spans.load(transaction, principal_id, continuation.span_id)
    return None if span is None else reply_messages.lock(transaction, principal_id, span.reply_id)


def _lost_sources(
    transaction: Transaction,
    principal_id: str,
    reply: Reply,
    span: Span,
    deleted: tuple[str, ...],
) -> bool:
    sources = span.sources
    logical = set(sources.logical_source_event_ids)
    if not logical.isdisjoint(deleted):
        return logical.issubset(turn_rows.deleted_events(transaction, reply.entity_name, reply.room_id, logical))
    if set(deleted).isdisjoint(sources.discovery_event_ids):
        return False
    # Only reruns depend on every discovered source without owning any of them.
    return _is_rerun_source(transaction, principal_id, sources.pending_event_ids[0])


def _is_rerun_source(transaction: Transaction, principal_id: str, event_id: str) -> bool:
    event = journal.load(transaction, principal_id, event_id)
    return event is not None and event.kind is EventKind.TURN_RERUN


def end_replies_of_deleted_source(
    transaction: Transaction,
    principal_id: str,
    *,
    room_id: str,
    event_id: str,
) -> None:
    """End replies that lost their logical sources or a required rerun dependency, settling only their own sources.

    A source is deleted when it was redacted, or when the human message a
    router relayed and it answers for was: the redacted event is resolved to
    the sources it deletes before the replies naming them are looked up. An
    answer already written is kept; a reply an approval holds ends too, and its
    approval is fenced for its settlement. The bot cancels the spans it runs,
    wakes those approvals, and redacts what the replies showed after the
    deletion commits.
    """
    agent_name = agent_of_principal(principal_id)
    deleted = (event_id, *turn_rows.sources_deleted_by(transaction, agent_name, room_id, event_id))
    reply_ids = dict.fromkeys(
        reply_id
        for source_event_id in deleted
        for reply_id in reply_messages.naming_redaction_source(transaction, principal_id, source_event_id)
    )
    for reply_id in reply_ids:
        reply = reply_messages.lock(transaction, principal_id, reply_id)
        if reply is None or reply.terminal or reply.room_id != room_id:
            continue
        span = reply_spans.load(transaction, principal_id, reply.current_span_id or reply.last_span_id)
        if span is None or not _lost_sources(transaction, principal_id, reply, span, deleted):
            continue
        transition = rl.sources_deleted(reply, span, now_ns=time.time_ns())
        if transition.applied:
            # The projection cannot run post-commit effects; the bot takes the span to cancel from this record.
            applied = apply(transaction, principal_id, transition)
            cancelled = next((effect.span_id for effect in applied.post_commit if isinstance(effect, CancelSpan)), None)
            reply_messages.record_deletion_ending(
                transaction,
                principal_id,
                reply_messages.DeletionEnding(reply.reply_id, cancelled),
            )


def approval_finished(
    transaction: Transaction,
    principal_id: str,
    continuation: approval_continuations.ApprovalContinuation,
    *,
    owner_available: bool,
) -> AppliedTransition:
    """Apply a finished continuation to the reply it paused, settling the sources its pause held.

    Its turn stays unanswered when no owner is left to answer it.
    """
    reply = lock_paused_reply(transaction, principal_id, continuation)
    assert reply is not None, "a continuation's paused reply exists while the continuation does"
    assert continuation.span_id is not None
    failure_kind = None if continuation.failure is None else continuation.failure.kind
    if failure_kind is rl.ApprovalFailureKind.USER_STOP:
        goals.pause_bound(transaction, reply, "stopped_by_user")
    elif failure_kind in {rl.ApprovalFailureKind.ERROR, rl.ApprovalFailureKind.INTERRUPTED}:
        goals.pause_bound(transaction, reply, "turn_error")
    return apply(
        transaction,
        principal_id,
        rl.approval_settled(
            reply,
            reply_spans.load(transaction, principal_id, reply.last_span_id),
            approval_id=continuation.approval_id,
            paused_span_id=continuation.span_id,
            failure_kind=failure_kind,
            answers_turn=owner_available,
            now_ns=time.time_ns(),
        ),
    )


def approval_released(
    transaction: Transaction,
    principal_id: str,
    continuation: approval_continuations.ApprovalContinuation,
) -> AppliedTransition | None:
    """End the span running for a continuation handed back to replay; see ``rl.approval_released``.

    That is its resume span, or a span it was approved in place in; a reply
    whose span a restart already ended only loses the approval's hold.
    """
    reply = lock_paused_reply(transaction, principal_id, continuation)
    # It runs before the continuation is deleted, so the approval still holds its reply (I13).
    if reply is None or reply.approval_id != continuation.approval_id:
        return None
    span = None if reply.current_span_id is None else reply_spans.load(transaction, principal_id, reply.current_span_id)
    if reply.current_span_id is not None and span is None:
        return None
    return apply(transaction, principal_id, rl.approval_released(reply, span, now_ns=time.time_ns()))


# ---------------------------------------------------------------------------
# Claims


def _memory_answers(
    transaction: Transaction,
    principal_id: str,
    room_id: str,
    candidates: frozenset[tuple[str, str, str]],
) -> tuple[set[tuple[str, str]], set[str]]:
    """Read the ACK and unresolved delivery facts for candidate (event, scope, run) triples in one snapshot."""
    answers: set[tuple[str, str]] = set()
    waiting: set[str] = set()
    scopes = {(event_id, scope) for event_id, scope, _ in candidates}
    epoch = current_active_membership_epoch(transaction, principal_id, room_id)
    event_ids = sorted({event_id for event_id, _, _ in candidates})
    for offset in range(0, len(event_ids), 500):
        batch = event_ids[offset : offset + 500]
        placeholders = ", ".join("?" for _ in batch)
        rows = transaction.fetchall(
            f"""
            SELECT event.event_id, event.first_memory_scope, event.memory_answer_run_id,
              EXISTS (
                SELECT 1 FROM reply_span_sources AS source
                JOIN reply_spans AS span ON span.principal_id = source.principal_id AND span.span_id = source.span_id
                JOIN reply_messages AS reply ON reply.principal_id = span.principal_id AND reply.reply_id = span.reply_id
                WHERE source.principal_id = event.principal_id AND source.event_id = event.event_id
                  AND source.role IN ('logical', 'discovery') AND reply.last_span_id = span.span_id
                  AND event.memory_answer_run_id IS NULL AND reply.membership_epoch = ?
                  AND span.kind <> 'regeneration'
                  AND ((reply.state = 'active' AND reply.current_span_id = span.span_id AND span.outcome IS NULL)
                    OR (reply.state = 'completed' AND EXISTS (
                        SELECT 1 FROM matrix_delivery_outbox AS delivery
                        WHERE delivery.principal_id = span.principal_id AND delivery.span_id = span.span_id
                          AND delivery.reply_sequence = reply.reply_sequence AND delivery.stage = 'final'
                          AND delivery.acknowledged_event_id IS NULL AND delivery.retired = 0
                          AND delivery.permanent_failure_reason IS NULL
                    )))
              ) AS waiting
            FROM journal_events AS event
            WHERE event.principal_id = ? AND event.room_id = ? AND NOT event.memory_mutation
              AND event.event_id IN ({placeholders})
            """,  # noqa: S608 - only the count of placeholders is interpolated
            (epoch, principal_id, room_id, *batch),
        )
        for row in rows:
            event_id, scope, run_id = row["event_id"], row["first_memory_scope"], row["memory_answer_run_id"]
            if isinstance(run_id, str) and (event_id, scope, run_id) in candidates:
                answers.add((event_id, run_id))
            elif run_id is None and row["waiting"] and (event_id, scope) in scopes:
                waiting.add(event_id)
    return answers, waiting


def _stamp_first_memory_scope(
    transaction: Transaction,
    principal_id: str,
    room_id: str,
    span: Span,
    memory_claim: tuple[str, frozenset[str]] | None,
) -> None:
    """Record the initial memory disposition of the span's logical and discovery sources."""
    scope, eligible = memory_claim or ("-", frozenset())
    for event_id in sorted(set(span.sources.logical_source_event_ids) | set(span.sources.discovery_event_ids)):
        transaction.execute(
            """
            UPDATE journal_events SET first_memory_scope = ?
            WHERE principal_id = ? AND room_id = ? AND event_id = ? AND first_memory_scope = ''
              AND kind IN ('message', 'media')
              AND NOT EXISTS (
                SELECT 1 FROM reply_span_sources AS prior
                WHERE prior.principal_id = journal_events.principal_id AND prior.event_id = journal_events.event_id
                  AND prior.role IN ('logical', 'discovery') AND prior.span_id <> ?
              )
            """,
            (scope if event_id in eligible else "-", principal_id, room_id, event_id, span.span_id),
        )


def claim(
    transaction: Transaction,
    principal_id: str,
    request: rl.ClaimRequest,
    *,
    existing_event_id: str | None = None,
    memory_claim: tuple[str, frozenset[str]] | None = None,
) -> AppliedTransition:
    """Find the reply a span continues and claim it, in one transaction.

    The reply is the one a selection's acknowledgement span belongs to, else
    the one bound to ``existing_event_id``, else the one owning the sources.
    """
    source_id = request.sources.pending_event_ids[0]
    admitted = None
    if source_id.startswith(WORKFLOW_CONTROL_FOLLOW_UP_ID_PREFIX):
        # Order the claim against departure: lock the admitted membership before taking a reply lock.
        admitted = journal.admitted_membership_owner(transaction, principal_id, source_id)
        if (
            admitted is None
            or admitted[0] != request.room_id
            or not claim_membership_epoch(
                transaction,
                principal_id,
                room_id=request.room_id,
                expected_membership_epoch=admitted[1],
            )
            or not journal.is_pending(transaction, principal_id, source_id)
        ):
            return AppliedTransition(Transition(rl.Outcome.DUPLICATE, None), ())
    interactive = (
        None
        if request.interactive_span_id is None
        else reply_spans.load(transaction, principal_id, request.interactive_span_id)
    )
    reply: Reply | None = None
    if interactive is not None:
        reply = reply_messages.lock(transaction, principal_id, interactive.reply_id)
    if reply is None and existing_event_id is not None:
        found = reply_messages.for_event(transaction, principal_id, existing_event_id)
        reply = None if found is None else reply_messages.lock(transaction, principal_id, found.reply_id)
    if reply is None:
        found = reply_messages.for_sources(
            transaction,
            principal_id,
            (*request.sources.pending_event_ids, *request.sources.logical_source_event_ids),
        )
        reply = None if found is None else reply_messages.lock(transaction, principal_id, found.reply_id)
    if reply is not None and reply.state is rl.ReplyState.GONE and request.driving_edit_id is None:
        # A removed reply is never continued; the turn answers again in a new one.
        reply = None
    active_generation = reply_messages.active_generation(transaction, principal_id) or request.bot_generation
    context = rl.ClaimContext(
        reply=reply,
        last_span=None if reply is None else reply_spans.load(transaction, principal_id, reply.last_span_id),
        current_span=(
            None
            if reply is None or reply.current_span_id is None
            else reply_spans.load(transaction, principal_id, reply.current_span_id)
        ),
        interactive_span=interactive,
        durable_write_debt=reply is not None and has_unresolved_rows(transaction, principal_id, reply.reply_id),
        active_generation=active_generation,
    )
    if reply is None or request.driving_edit_id is not None:
        # A new reply, or a regeneration of one, writes in the membership the message driving it was admitted in.
        admitted = admitted or journal.admitted_membership_owner(transaction, principal_id, source_id)
        if admitted is not None:
            request = replace(request, membership_epoch=admitted[1])
    applied = apply(transaction, principal_id, rl.claim(request, context))
    if (span := applied.transition.claimed) is not None:
        _stamp_first_memory_scope(transaction, principal_id, request.room_id, span, memory_claim)
    return applied


# ---------------------------------------------------------------------------
# Stop


async def halt_goal(
    store: goals.GoalStore,
    goal: goals.Goal,
    *,
    clear: bool,
    receipt_order: int,
) -> AppliedTransition | bool:
    """Atomically halt this revision and Stop its bound reply, even while the owner is offline."""

    def write(tx: Transaction) -> AppliedTransition | bool:
        # Lock reply before goal, just as a Stop reaction does. The steward need not own the reply.
        row = tx.fetchone("SELECT principal_id FROM reply_messages WHERE reply_id=?", (goal.bound_reply_id,))
        reply = reply_messages.lock(tx, row["principal_id"], goal.bound_reply_id) if row else None
        if not goals.halt(tx, goal, clear=clear):
            return False
        if row is None or reply is None or goal.status == "completed":
            return True
        principal = row["principal_id"]
        span = reply_spans.load(tx, principal, reply.current_span_id or reply.last_span_id)
        return _apply_stop(tx, principal, reply, span, receipt_order=receipt_order, now_ns=time.time_ns())

    return await store.backend.write(write)


def _record_stop(
    transaction: Transaction,
    principal_id: str,
    *,
    event_id: str,
    room_id: str,
    receipt_order: int,
    may_wait: bool,
    now_ns: int,
) -> AppliedTransition | bool:
    """Record a Stop on the reply bound to one event in its room, returning what it applied.

    With no reply bound to the event yet, the Stop waits for a create still
    unresolved in its room, whose acknowledgement applies it; the result then
    says whether it waits.
    """
    found = reply_messages.for_event(transaction, principal_id, event_id)
    if found is None:
        if not may_wait or not reply_messages.has_unresolved_create(transaction, principal_id, room_id):
            return False
        reply_messages.record_pending_stop(
            transaction,
            principal_id,
            target_event_id=event_id,
            receipt_order=receipt_order,
            room_id=room_id,
            now_ns=now_ns,
        )
        return True
    if found.room_id != room_id:
        return False
    stopped = _stop_reply(transaction, principal_id, found.reply_id, receipt_order=receipt_order, now_ns=now_ns)
    assert stopped is not None
    return stopped


def _stop_reply(
    transaction: Transaction,
    principal_id: str,
    reply_id: str,
    *,
    receipt_order: int,
    now_ns: int,
    superseded_by_edit: bool = False,
) -> AppliedTransition | None:
    """Record a Stop on one reply, before or after Matrix acknowledged its event; ``None`` when no record of it remains."""
    reply = reply_messages.lock(transaction, principal_id, reply_id)
    if reply is None:
        return None
    span = reply_spans.load(transaction, principal_id, reply.current_span_id or reply.last_span_id)
    return _apply_stop(
        transaction,
        principal_id,
        reply,
        span,
        receipt_order=receipt_order,
        now_ns=now_ns,
        superseded_by_edit=superseded_by_edit,
    )


def _apply_stop(
    transaction: Transaction,
    principal_id: str,
    reply: Reply,
    span: Span | None,
    *,
    receipt_order: int,
    now_ns: int,
    superseded_by_edit: bool = False,
) -> AppliedTransition:
    """Apply a Stop to a reply, cancelling its span when this bot instance runs it and its jobs that await approval."""
    span_live = _runs_here(transaction, principal_id, reply, span)
    facts = rl.StopFacts(receipt_order=receipt_order, span_live=span_live, superseded_by_edit=superseded_by_edit)
    applied = apply(transaction, principal_id, rl.stop(reply, span, facts, now_ns=now_ns))
    if not applied.transition.applied:
        return applied
    if not superseded_by_edit:
        goals.pause_bound(transaction, reply, "stopped_by_user")
    return replace(applied, post_commit=(ReplyStopped(reply.reply_id), *applied.post_commit))


def _runs_here(transaction: Transaction, principal_id: str, reply: Reply, span: Span | None) -> bool:
    """Return whether this bot instance runs the reply's current span, so a Stop cancels it instead of ending it."""
    return (
        span is not None
        and not span.ended
        and span.span_id == reply.current_span_id
        and span.bot_generation == reply_messages.active_generation(transaction, principal_id)
    )


def _supersede_replay(
    transaction: Transaction,
    principal_id: str,
    source_event_ids: tuple[str, ...],
    *,
    now_ns: int,
) -> AppliedTransition | None:
    """Settle a superseded replay's sources with the reply they left; ``None`` when no reply has them."""
    found = reply_messages.for_sources(transaction, principal_id, source_event_ids)
    if found is None:
        return None
    reply = reply_messages.lock(transaction, principal_id, found.reply_id)
    last = reply_spans.load(transaction, principal_id, found.last_span_id)
    assert reply is not None
    assert last is not None
    return apply(
        transaction,
        principal_id,
        rl.replay_superseded(
            reply,
            last,
            durable_write_debt=has_unresolved_rows(transaction, principal_id, reply.reply_id),
            # The superseded sources are pending until this settles them.
            sources_pending=_sources_pending(transaction, principal_id, last, besides=source_event_ids),
            now_ns=now_ns,
        ),
    )


def _sources_pending(transaction: Transaction, principal_id: str, span: Span, *, besides: tuple[str, ...] = ()) -> bool:
    """Return whether any of the span's sources, other than ``besides``, still waits in the journal for its replay."""
    return bool(journal.pending_among(transaction, principal_id, span.sources.pending_event_ids).difference(besides))


def drop_replays(
    transaction: Transaction,
    principal_id: str,
    event_ids: tuple[str, ...],
    *,
    now_ns: int,
) -> tuple[str, ...]:
    """End the replies waiting to replay these sources, which just settled without a turn; return their ids."""
    if not event_ids:
        return ()
    ended: list[str] = []
    for reply_id in reply_messages.waiting_to_replay(transaction, principal_id, event_ids):
        reply = reply_messages.lock(transaction, principal_id, reply_id)
        assert reply is not None
        last = reply_spans.load(transaction, principal_id, reply.last_span_id)
        assert last is not None
        applied = apply(
            transaction,
            principal_id,
            rl.replay_dropped(
                reply,
                last,
                sources_pending=_sources_pending(transaction, principal_id, last),
                now_ns=now_ns,
            ),
        )
        if applied.transition.applied:
            ended.append(reply_id)
    return tuple(ended)


def has_open_delivery(transaction: Transaction, entity_name: str, reply_id: str, delivery_id: str) -> bool:
    """Return whether a delivery still belongs to an open, unstopped reply of an entity."""
    return reply_messages.has_open_delivery(transaction, entity_name, reply_id, delivery_id)


def end_entity_replies(transaction: Transaction, ends: Callable[[str], bool], *, now_ns: int) -> int:
    """End the open replies and settle the runtime sources of entities with no bot any more; nothing goes to Matrix."""
    journal.settle_runtime_sources_of(transaction, ends)
    ended = 0
    for principal_id, found in reply_messages.open_replies(transaction):
        if not ends(found.entity_name):
            continue
        reply = reply_messages.lock(transaction, principal_id, found.reply_id)
        assert reply is not None
        span = reply_spans.load(transaction, principal_id, reply.current_span_id or reply.last_span_id)
        assert span is not None, "a reply's last span exists"
        if apply(transaction, principal_id, rl.removed_entity(reply, span, now_ns=now_ns)).transition.applied:
            ended += 1
    return ended


def _owner_lost(
    transaction: Transaction,
    principal_id: str,
    *,
    active_generation: str,
    now_ns: int,
) -> tuple[AppliedTransition, ...]:
    """End the work an older bot instance left on this principal's replies.

    Runs once per bot instance at start, after its generation is written and
    before journal replay: records and rows only, nothing is sent here.
    """
    applied: list[AppliedTransition] = []
    for found in reply_messages.in_states(transaction, principal_id, (rl.ReplyState.ACTIVE, rl.ReplyState.PAUSED)):
        reply = reply_messages.lock(transaction, principal_id, found.reply_id)
        last = reply_spans.load(transaction, principal_id, found.last_span_id)
        assert reply is not None
        assert last is not None
        facts = rl.OwnerLostFacts(
            active_generation=active_generation,
            sources_pending=_sources_pending(transaction, principal_id, last),
        )
        transition = rl.owner_lost(reply, last, facts, now_ns=now_ns)
        if transition.applied:
            applied.append(apply(transaction, principal_id, transition))
    return tuple(applied)


def _continued_replies(transaction: Transaction, principal_id: str) -> dict[str, ResponseLifecycleKey | None]:
    """Index pending physical sources; only reclaimable interrupted turns have ordering targets."""
    continued: dict[str, ResponseLifecycleKey | None] = {}
    for found in reply_messages.in_states(transaction, principal_id, (rl.ReplyState.ACTIVE, rl.ReplyState.PAUSED)):
        last = reply_spans.load(transaction, principal_id, found.last_span_id)
        assert last is not None
        pending = journal.pending_among(transaction, principal_id, last.sources.pending_event_ids)
        if (
            found.state is rl.ReplyState.ACTIVE
            and last.kind is not rl.SpanKind.REGENERATION
            and (
                last.outcome in rl.RESTART_INTERRUPTED_OUTCOMES
                # Approval recovery, not takeover, releases an interrupted resume to ordinary replay.
                or (last.kind is rl.SpanKind.APPROVAL_RESUME and found.current_span_id == last.span_id)
            )
        ):
            continued.update(dict.fromkeys(pending, ResponseLifecycleKey(found.room_id, found.thread_id)))
        else:
            for source in pending:
                continued.setdefault(source)
    return continued


# ---------------------------------------------------------------------------
# Rows


def edit_delivery_id(span_delivery_id: str, sequence: int) -> str:
    """Return the derived delivery id of a reply's non-terminal durable write."""
    return f"{span_delivery_id}:edit:{sequence}"


@dataclass(frozen=True, slots=True)
class ReplyCreation:
    """A reply whose first row creates it: an interactive selection's acknowledgement."""

    claim: rl.ClaimRequest
    # The encoded presentation the acknowledgement shows.
    shown: str


@dataclass(frozen=True, slots=True)
class PreparedReplyRow:
    """The content to enqueue for one reply row, before its target is decided."""

    payload: Mapping[str, object] | None = None
    response_intent: Mapping[str, object] | None = None
    result: Mapping[str, object] | None = None

    def __post_init__(self) -> None:
        """A prepared reply row carries either wire content or a response to materialize."""
        if (self.payload is None) == (self.response_intent is None):
            msg = "A prepared reply row requires exactly one of payload or response_intent"
            raise ValueError(msg)


@dataclass(frozen=True, slots=True)
class ReplyRowRequest:
    """A durable write of a reply, decided by a lifecycle rule inside its enqueue transaction.

    A row that creates its reply carries ``create`` instead of ``decide``.
    """

    reply_id: str
    span_id: str
    decide: Decide | None
    # Whether the row shows only the reply's placeholder.
    placeholder_only: bool = False
    create: ReplyCreation | None = None
    # The stage the caller rendered for; a span's INITIAL or FINAL is written
    # once, and a retry of either resolves to the row already recorded.
    stage: rl.WriteStage | None = None
    # The bot instance of the span's own task, when it writes the row.
    author_generation: str | None = None

    def __post_init__(self) -> None:
        """Require exactly one of a rule for an existing reply and a reply to create."""
        if (self.decide is None) == (self.create is None):
            msg = "A reply row either decides on an existing reply or creates one"
            raise ValueError(msg)


@dataclass(frozen=True, slots=True)
class ReplyRowEnqueue:
    """What one reply-row enqueue committed."""

    applied: AppliedTransition
    # Set when the rule chose a row and the outbox recorded it.
    delivery_id: str | None = None
    stage: rl.WriteStage | None = None
    settled_event_ids: tuple[str, ...] = ()
    # The row's place in the reply's write sequence.
    sequence: int | None = None

    @property
    def transition(self) -> Transition:
        """Return the transition the rule decided."""
        return self.applied.transition


def has_unresolved_rows(transaction: Transaction, principal_id: str, reply_id: str) -> bool:
    """Return whether any durable write of the reply has an unknown Matrix outcome."""
    return bool(outbox.unresolved_reply_rows(transaction, principal_id, reply_id))


def _write_facts(delivery: MatrixDelivery) -> rl.WriteFacts:
    assert delivery.span_id is not None
    assert delivery.reply_sequence is not None
    return rl.WriteFacts(
        stage=delivery.stage,
        sequence=delivery.reply_sequence,
        creates_event=delivery.edits_event_id is None,
        placeholder_only=delivery.reply_row is not None and delivery.reply_row.placeholder_only,
    )


def acknowledge_row(
    transaction: Transaction,
    principal_id: str,
    delivery: MatrixDelivery,
    *,
    event_id: str,
    membership_current: bool,
) -> AppliedTransition | None:
    """Apply Matrix's acknowledgement of one reply row, then any Stop that waited for its event."""
    if delivery.reply_id is None or delivery.span_id is None or delivery.reply_sequence is None:
        return None
    reply = reply_messages.lock(transaction, principal_id, delivery.reply_id)
    if reply is None:
        return None
    now_ns = time.time_ns()
    applied = apply(
        transaction,
        principal_id,
        rl.write_acknowledged(
            reply,
            _write_facts(delivery),
            event_id=event_id,
            membership_current=membership_current,
            now_ns=now_ns,
        ),
    )
    bound = applied.transition.reply or reply
    if membership_current:
        _acknowledge_memory_answer(transaction, principal_id, delivery, bound, event_id)
    if delivery.edits_event_id is not None:
        return applied
    # A Stop reaction in another room never reaches this reply, whatever event it names.
    receipt_order = (
        reply_messages.take_pending_stop(transaction, principal_id, event_id, bound.room_id)
        if bound.event_id == event_id
        else None
    )
    reply_messages.drop_unbindable_stops(transaction, principal_id, bound.room_id)
    if receipt_order is None:
        return applied
    # An interactive selection's acknowledgement span is not current yet, but the Stop ends it too.
    current = reply_spans.load(transaction, principal_id, bound.current_span_id or bound.last_span_id)
    if current is not None and current.ended:
        current = None
    stopped = _apply_stop(transaction, principal_id, bound, current, receipt_order=receipt_order, now_ns=now_ns)
    return AppliedTransition(transition=stopped.transition, post_commit=(*applied.post_commit, *stopped.post_commit))


def _acknowledge_memory_answer(
    transaction: Transaction,
    principal_id: str,
    delivery: MatrixDelivery,
    reply: Reply,
    event_id: str,
) -> None:
    result = delivery.result or {}
    run_id = result.get(outbox.ANSWERED_RUN_RESULT_KEY)
    scope, sources = result.get("memory_scope"), result.get("memory_sources")
    if (
        delivery.stage is not rl.WriteStage.FINAL
        or result.get(outbox.RUN_SUCCEEDED_RESULT_KEY) is not True
        or not isinstance(run_id, str)
        or not run_id
        or not isinstance(scope, str)
        or len(scope) != 64
        or not isinstance(sources, list)
        or reply.state is not rl.ReplyState.COMPLETED
        or reply.placeholder_only
        or reply.last_span_id != delivery.span_id
        or reply.confirmed_seq != reply.reply_sequence
        or reply.reply_sequence != delivery.reply_sequence
        or reply.event_id != (delivery.edits_event_id or event_id)
    ):
        return
    span = reply_spans.load(transaction, principal_id, delivery.span_id)
    if span is None or span.outcome is not rl.SpanOutcome.COMPLETED or span.kind is rl.SpanKind.REGENERATION:
        return
    originals = set(span.sources.logical_source_event_ids) | set(span.sources.discovery_event_ids)
    for source in sorted(originals.intersection(source for source in sources if isinstance(source, str))):
        transaction.execute(
            """
            UPDATE journal_events SET memory_answer_run_id = ?
            WHERE principal_id = ? AND room_id = ? AND event_id = ? AND first_memory_scope = ?
              AND memory_answer_run_id IS NULL AND NOT memory_mutation
            """,
            (run_id, principal_id, reply.room_id, source, scope),
        )


def fail_row(
    transaction: Transaction,
    principal_id: str,
    delivery: MatrixDelivery,
) -> AppliedTransition | None:
    """Apply a permanent refusal of one reply row."""
    if delivery.reply_id is None or delivery.span_id is None or delivery.reply_sequence is None:
        return None
    reply = reply_messages.lock(transaction, principal_id, delivery.reply_id)
    span = reply_spans.load(transaction, principal_id, delivery.span_id)
    if reply is None or span is None:
        return None
    applied = apply(
        transaction,
        principal_id,
        rl.write_failed(reply, span, _write_facts(delivery), now_ns=time.time_ns()),
    )
    if delivery.edits_event_id is None:
        reply_messages.drop_unbindable_stops(transaction, principal_id, reply.room_id)
    return applied


def _veto_memory_proposal(transaction: Transaction, principal_id: str, reply_id: str, span_id: str) -> bool:
    reply, span = lock_reply_and_span(transaction, principal_id, reply_id, span_id)
    if not rl.admits_tool_start(reply, span):
        return False
    sources = span.sources.discovery_event_ids or span.sources.logical_source_event_ids
    if len(sources) == 1:
        source = sources[0]
        # A routed original is evidence; a reaction rerun only names the original for redaction discovery.
        if source not in span.sources.logical_source_event_ids and _is_rerun_source(
            transaction,
            principal_id,
            span.sources.pending_event_ids[0],
        ):
            return True
        transaction.execute(
            """
            UPDATE journal_events SET memory_mutation = TRUE
            WHERE principal_id = ? AND event_id = ? AND first_memory_scope NOT IN ('', '-')
              AND memory_answer_run_id IS NULL AND NOT memory_mutation
            """,
            (principal_id, source),
        )
    return True


def _start_tool_call(
    transaction: Transaction,
    principal_id: str,
    *,
    span_id: str,
    call_id: str,
    entry_json: str,
    now_ns: int,
) -> bool:
    """Record a tool call before it runs only while its span may still start one; return whether it may run."""
    span = reply_spans.load(transaction, principal_id, span_id)
    reply = None if span is None else reply_messages.lock(transaction, principal_id, span.reply_id)
    if span is None or reply is None or not rl.admits_tool_start(reply, span):
        return False
    reply_spans.record_tool_call(
        transaction,
        principal_id,
        span_id=span_id,
        call_id=call_id,
        entry_json=entry_json,
        now_ns=now_ns,
    )
    return True


def _write_ahead(
    transaction: Transaction,
    principal_id: str,
    *,
    reply_id: str,
    span_id: str,
    shown: str,
    previous: rl.ProgressConfirmation | None,
    active_generation: str,
    now_ns: int,
    shown_live: bool,
) -> AppliedTransition:
    """Record a span's next direct progress edit against the reply's unresolved durable writes."""
    return decide_on_span(
        transaction,
        principal_id,
        reply_id=reply_id,
        span_id=span_id,
        author_generation=active_generation,
        decide=lambda reply, span: rl.write_ahead(
            reply,
            span,
            shown=shown,
            previous=previous,
            active_generation=active_generation,
            durable_write_debt=has_unresolved_rows(transaction, principal_id, reply_id),
            now_ns=now_ns,
            shown_live=shown_live,
        ),
    )


def _update(
    transaction: Transaction,
    principal_id: str,
    reply_id: str,
    decide: Callable[[Reply], Transition],
) -> AppliedTransition | None:
    """Apply one reply-only rule to the locked reply."""
    reply = reply_messages.lock(transaction, principal_id, reply_id)
    return None if reply is None else apply(transaction, principal_id, decide(reply))


def _record_stop_button(
    transaction: Transaction,
    principal_id: str,
    reply_id: str,
    event_id: str,
    *,
    now_ns: int,
) -> AppliedTransition | None:
    """Record the Stop button sent for a reply, in the membership the reply was written in."""
    reply = reply_messages.lock(transaction, principal_id, reply_id)
    if reply is None:
        return None
    membership_current = claim_membership_epoch(
        transaction,
        principal_id,
        room_id=reply.room_id,
        expected_membership_epoch=reply.membership_epoch,
    )
    return apply(
        transaction,
        principal_id,
        rl.record_stop_button(reply, event_id=event_id, membership_current=membership_current, now_ns=now_ns),
    )


def _accepts_stop(transaction: Transaction, principal_id: str, event_id: str, room_id: str) -> bool:
    """Return whether a Stop on this event reaches a reply: a running one bound to it, or a create in its room."""
    found = reply_messages.for_event(transaction, principal_id, event_id)
    if found is not None:
        return found.room_id == room_id and not found.terminal
    return reply_messages.has_unresolved_create(transaction, principal_id, room_id)


# ---------------------------------------------------------------------------
# Store view


class ReplyStore(PrincipalRows):
    """One principal's reply records."""

    __slots__ = ()

    async def load(self, reply_id: str) -> Reply | None:
        """Return one reply."""
        return await self._read(reply_messages.load, reply_id)

    async def for_event(self, event_id: str) -> Reply | None:
        """Return the reply bound to one Matrix event."""
        return await self._read(reply_messages.for_event, event_id)

    async def for_sources(self, event_ids: tuple[str, ...]) -> Reply | None:
        """Return the newest reply answering any of these sources."""
        return await self._read(reply_messages.for_sources, event_ids)

    async def span(self, span_id: str) -> Span | None:
        """Return one span."""
        return await self._read(reply_spans.load, span_id)

    async def spans(self, reply_id: str) -> tuple[Span, ...]:
        """Return every span of one reply, oldest first."""
        return await self._read(reply_spans.for_reply, reply_id)

    async def memory_answers(
        self,
        room_id: str,
        candidates: frozenset[tuple[str, str, str]],
    ) -> tuple[set[tuple[str, str]], set[str]]:
        """Return the matching acknowledged answers and whether any relevant answer is still unresolved."""
        return await self._read(_memory_answers, room_id, candidates)

    async def veto_memory_proposal(self, reply_id: str, span_id: str) -> bool:
        """Veto singleton evidence for a fresh memory write proposal, only while this span is current."""
        return await self._write(_veto_memory_proposal, reply_id, span_id)

    async def start_tool_call(
        self,
        *,
        span_id: str,
        call_id: str,
        entry_json: str,
        now_ns: int,
    ) -> bool:
        """Record a tool call before the tool runs, when its span may still start one; return whether it may run."""
        return await self._write(
            _start_tool_call,
            span_id=span_id,
            call_id=call_id,
            entry_json=entry_json,
            now_ns=now_ns,
        )

    async def record_tool_call(self, *, span_id: str, call_id: str, entry_json: str, now_ns: int) -> None:
        """Record what a started tool call returned, replacing its start."""
        await self._write(
            reply_spans.record_tool_call,
            span_id=span_id,
            call_id=call_id,
            entry_json=entry_json,
            now_ns=now_ns,
        )

    async def tool_calls(self, span_ids: tuple[str, ...]) -> tuple[str, ...]:
        """Return the recorded tool calls of these spans, in the order they started."""
        return await self._read(reply_spans.tool_calls, span_ids)

    async def tool_calls_by_span(self, span_ids: tuple[str, ...]) -> dict[str, tuple[str, ...]]:
        """Return calls keyed by their span, preserving the order within each span."""
        return await self._read(reply_spans.tool_calls_by_span, span_ids)

    async def write_generation(self, generation: str) -> None:
        """Make one bot instance the owner of this principal's replies."""
        await self._write(reply_messages.write_generation, generation=generation)

    async def active_generation(self) -> str | None:
        """Return the bot instance that owns this principal's replies now."""
        return await self._read(reply_messages.active_generation)

    async def claim(
        self,
        request: rl.ClaimRequest,
        *,
        existing_event_id: str | None = None,
        memory_claim: tuple[str, frozenset[str]] | None = None,
    ) -> AppliedTransition:
        """Find and claim the reply one span continues; see ``claim``."""
        return await self._write(claim, request, existing_event_id=existing_event_id, memory_claim=memory_claim)

    async def decide(
        self,
        *,
        reply_id: str,
        span_id: str,
        decide: Decide,
        author_generation: str | None = None,
    ) -> AppliedTransition:
        """Apply one rule to a locked reply and its span, in a transaction of its own."""
        return await self._write(
            decide_on_span,
            reply_id=reply_id,
            span_id=span_id,
            decide=decide,
            author_generation=author_generation,
        )

    async def write_ahead(
        self,
        *,
        reply_id: str,
        span_id: str,
        shown: str,
        previous: rl.ProgressConfirmation | None,
        active_generation: str,
        now_ns: int,
        shown_live: bool = False,
    ) -> AppliedTransition:
        """Record a span's next direct progress edit, deferring it while earlier durable writes are unresolved."""
        return await self._write(
            _write_ahead,
            reply_id=reply_id,
            span_id=span_id,
            shown=shown,
            previous=previous,
            active_generation=active_generation,
            now_ns=now_ns,
            shown_live=shown_live,
        )

    async def update(self, reply_id: str, decide: Callable[[Reply], Transition]) -> AppliedTransition | None:
        """Apply one reply-only rule to the locked reply, in a transaction of its own."""
        return await self._write(_update, reply_id, decide)

    async def record_stop_button(self, reply_id: str, event_id: str, *, now_ns: int) -> AppliedTransition | None:
        """Record the Stop button sent for a reply, in the membership the reply was written in."""
        return await self._write(_record_stop_button, reply_id, event_id, now_ns=now_ns)

    async def owner_lost(self, active_generation: str, *, now_ns: int) -> tuple[AppliedTransition, ...]:
        """End what an older bot instance left running on these replies; see ``_owner_lost``."""
        return await self._write(_owner_lost, active_generation=active_generation, now_ns=now_ns)

    async def continued_replies(self) -> dict[str, ResponseLifecycleKey | None]:
        """Return the pending replies replay continues after takeover."""
        return await self._read(_continued_replies)

    async def supersede_replay(self, source_event_ids: tuple[str, ...], *, now_ns: int) -> AppliedTransition | None:
        """Settle a superseded replay's sources with the reply they left; see ``_supersede_replay``."""
        return await self._write(_supersede_replay, source_event_ids, now_ns=now_ns)

    async def record_stop(
        self,
        event_id: str,
        *,
        room_id: str,
        receipt_order: int,
        may_wait: bool,
        now_ns: int,
    ) -> AppliedTransition | bool:
        """Record a Stop on the reply bound to one event in its room; see ``_record_stop``."""
        return await self._write(
            _record_stop,
            event_id=event_id,
            room_id=room_id,
            receipt_order=receipt_order,
            may_wait=may_wait,
            now_ns=now_ns,
        )

    async def stop(
        self,
        reply_id: str,
        *,
        receipt_order: int,
        now_ns: int,
        superseded_by_edit: bool = False,
    ) -> AppliedTransition | None:
        """Record a Stop on one reply; an edit cancels only the superseded work."""
        return await self._write(
            _stop_reply,
            reply_id,
            receipt_order=receipt_order,
            now_ns=now_ns,
            superseded_by_edit=superseded_by_edit,
        )

    async def accepts_stop(self, event_id: str, room_id: str) -> bool:
        """Return whether a Stop on this event reaches a reply: a running one bound to it, or a create in its room."""
        return await self._read(_accepts_stop, event_id, room_id)

    async def open_event_id(self, room_id: str, thread_id: str | None) -> str | None:
        """Return the event of the newest unfinished reply in one conversation, which a Stop on it reaches."""
        return await self._read(reply_messages.open_event_id, room_id, thread_id)

    async def event_ids_of_spans(self, room_id: str, span_ids: frozenset[str]) -> frozenset[str]:
        """Return the events of a room's replies whose current span is one of these."""
        if not span_ids:
            return frozenset()
        return await self._read(reply_messages.event_ids_of_spans, room_id, tuple(sorted(span_ids)))

    async def forget_finished(self, *, before_ns: int) -> int:
        """Delete the finished replies that owe nothing and are older than ``before_ns``; return how many.

        Finding them reads every finished reply the principal has, so that runs
        on a reader rather than holding the single writer, and every other
        journal write, for the whole scan. Each reply then goes in its own write
        that re-checks it, so a reply written since the scan stays. One at a
        time because deleting a reply reads back all its spans and tool calls:
        batched, those costs add up into one long hold of the writer.
        """
        candidates = await self._read(reply_messages.forgettable_replies, before_ns=before_ns)
        forgotten = 0
        for reply_id in candidates:
            forgotten += await self._write(reply_messages.forget_reply, before_ns=before_ns, reply_id=reply_id)
        await self._write(reply_messages.forget_pending_stops, before_ns=before_ns)
        return forgotten

    async def take_deletion_endings(self) -> tuple[reply_messages.DeletionEnding, ...]:
        """Remove and return the replies source deletions ended, with the spans they cancelled."""
        return await self._write(reply_messages.take_deletion_endings)

    async def spans_in_room(self, room_id: str, span_ids: frozenset[str]) -> frozenset[str]:
        """Return which of these spans belong to the room's replies."""
        if not span_ids:
            return frozenset()
        return await self._read(reply_messages.spans_in_room, room_id, tuple(sorted(span_ids)))

    async def with_pending_work(self) -> tuple[Reply, ...]:
        """Return replies owing a redaction or a note not yet enqueued."""
        return await self._read(reply_messages.with_pending_work)

    async def has_unresolved_rows(self, reply_id: str) -> bool:
        """Return whether any durable write of the reply has an unknown Matrix outcome."""
        return await self._read(has_unresolved_rows, reply_id)
