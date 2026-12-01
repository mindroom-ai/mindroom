"""Deliver frozen Matrix events from the durable shared outbox.

Responses become durable intents before any upload. The worker installs the
wire payload before claiming it, and only the claimed payload can be sent.
Every crash boundary leaves either the intent or the frozen event to recover.

Ordinary responses additionally hand their journal sources to the outbox in
that first commit. Other event types reserve their domain owner and delivery
debt together before this worker runs.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Protocol
from weakref import WeakValueDictionary

from mindroom.background_tasks import run_coroutine_until_complete
from mindroom.event_journal.models import DeliveryStage, UnreadableMatrixDelivery
from mindroom.logging_config import get_logger

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Mapping

    from mindroom.event_journal.models import MatrixDelivery
    from mindroom.event_journal.projection import ProjectedEvent
    from mindroom.event_journal.replies import PostCommitEffect, PreparedReplyRow, ReplyRowEnqueue, ReplyRowRequest
    from mindroom.event_journal.views import MatrixDeliveryView

logger = get_logger(__name__)


class PermanentDeliveryError(RuntimeError):
    """A definitive refusal that must not remain ordinary recovery work."""


type SendDelivery = Callable[[MatrixDelivery], Awaitable[str]]
# Decides and records one reply row: the store's own enqueue, or one coupled to another durable step.
type ReplyRowEnqueuer = Callable[["ReplyRowRequest", "PreparedReplyRow"], Awaitable["ReplyRowEnqueue | None"]]
type _ObserveDelivered = Callable[[MatrixDelivery, str], Awaitable[tuple[ProjectedEvent, ...]]]

# Finding the Matrix event a previous attempt already produced, when the frozen
# transaction ID can no longer prove there wasn't one. Returns the event ID if
# the answer is already in the room, or ``None`` if it never arrived.
type ResolveDelivered = Callable[[MatrixDelivery], Awaitable[str | None]]


@dataclass(frozen=True, slots=True)
class RecoveryOutcome:
    """What one recovery pass sent, and what it still owes."""

    recovered: int
    failed: int
    failed_deliveries: frozenset[tuple[str, DeliveryStage]] = field(default_factory=frozenset, compare=False)

    @property
    def complete(self) -> bool:
        """Return whether nothing is left for a later pass to retry."""
        return self.failed == 0


@dataclass(frozen=True, slots=True)
class ReplyRowDelivery:
    """What delivering one reply row did."""

    # ``None`` when the outbox refused the row for an ended membership.
    enqueue: ReplyRowEnqueue | None
    # The event the row resolved to, when it was decided, sent, and acknowledged.
    event_id: str | None = None


def _reply_lock_key(reply_id: str) -> str:
    """Return the sending-lock key that orders every row of one reply."""
    return f"reply:{reply_id}"


@dataclass(frozen=True, slots=True)
class _FlushOutcome:
    """One locked send result and the callback it leaves for after unlock."""

    event_id: str | None
    retry_required: bool = False
    blocked_by_initial: bool = False
    propagate_cancellation: asyncio.CancelledError | None = field(default=None, repr=False, compare=False)
    reply_effects: tuple[PostCommitEffect, ...] = ()


class _PrepareDelivery(Protocol):
    """Materialize an intent; return false only for a retryable preparation error."""

    async def __call__(self, delivery: MatrixDelivery, /, *, resolved_edits_event_id: str | None) -> bool:
        """Prepare without holding a database transaction."""
        ...


@dataclass(frozen=True, slots=True)
class MatrixDeliveryWorker:
    """Claim-before-send delivery against one principal's outbox."""

    store: MatrixDeliveryView
    send: SendDelivery
    observe_delivered: _ObserveDelivered | None = None
    event_type: str = "m.room.message"
    resend_after_reconciliation_miss: bool | Callable[[MatrixDelivery], bool] = True
    # The device this process is logged in as, recorded on every claim. A
    # Matrix transaction ID is idempotent within one device and meaningless
    # across a change of one, so the row has to remember which device's
    # namespace its frozen ID belongs to.
    sending_device_id: str | None = None
    # How to find out whether an answer this process cannot vouch for is
    # already in the room. Only consulted when the transaction ID has stopped
    # being proof, which is the one case where resending blind duplicates.
    resolve_delivered: ResolveDelivered | None = None
    # Where a turn stops being the journal's work and becomes the outbox's: a
    # FINAL answer's enqueue settles the turn's journal sources, and this hears
    # their event IDs only after that commit, because an enqueue that rolled
    # back handed nothing over. Deliberately unused for `INITIAL`: a
    # placeholder is not an answer, and handing the turn over on one would
    # leave a crash before the model finished with nothing pending to replay
    # and "Thinking..." in the room forever.
    handoff: Callable[[tuple[str, ...]], None] | None = None
    # Whether a delivered answer completes the turn it was bound to when its
    # row became durable, in the acknowledgement's own transaction. The
    # acknowledgement is the proof that an answer is visible and what its event
    # ID is; the turn is the thing that needs to know it. Committing them apart
    # leaves a delivered answer whose turn cannot be edited.
    completes_turns: bool = False
    process_shutdown_requested: Callable[[], bool] = lambda: False
    # Told the reply whose row just stopped being unknown, so claims that
    # waited for that reply's earlier writes run again.
    reply_row_resolved: Callable[[str], None] | None = None
    # Runs what a reply row's acknowledgement or failure left for after its commit.
    run_reply_effects: Callable[[tuple[PostCommitEffect, ...]], Awaitable[None]] | None = None
    delivery_locks: WeakValueDictionary[str, asyncio.Lock] = field(
        default_factory=WeakValueDictionary,
        repr=False,
        compare=False,
    )

    prepare_before_claim: _PrepareDelivery | None = None

    def _delivery_lock(self, delivery_id: str) -> asyncio.Lock:
        """Return the lock ordering visible delivery for one durable identity."""
        lock = self.delivery_locks.get(delivery_id)
        if lock is None:
            lock = asyncio.Lock()
            self.delivery_locks[delivery_id] = lock
        return lock

    async def deliver(
        self,
        *,
        delivery_id: str,
        stage: DeliveryStage,
        room_id: str,
        thread_id: str | None,
        payload: Mapping[str, object] | None = None,
        response_intent: Mapping[str, object] | None = None,
        result: Mapping[str, object] | None = None,
        edits_event_id: str | None = None,
        permanent_failure_reason: str | None = None,
        turn_key: str | None = None,
    ) -> str | None:
        """Enqueue, materialize if needed, claim, send, and acknowledge one delivery.

        Enqueueing an already-attempted delivery leaves the stored payload
        alone, so a turn that ran twice still sends what was sent the first
        time. Content that could never become visible is worse than content
        that is slightly stale: the homeserver would silently drop it as a
        duplicate transaction and the durable result and the room would
        disagree forever.

        Nothing means the delivery must not become visible: either the store
        refused the intent, the row was retired between recording it and
        claiming it, or a FINAL already superseded an INITIAL. A transient preparation failure
        also returns None; recovery will try again.

        A refusal is the one outcome that must leave the turn where it was.
        Nothing durable owes the answer afterwards -- there is no row -- so
        handing the turn over would leave no owner at all, which is the silent
        loss this ordering exists to prevent. A row withdrawn after it was
        recorded is different: the intent existed, and the fence decided
        against it.

        The handoff rides inside the enqueue rather than following it. Both
        halves of "the outbox owes this answer, the journal no longer does"
        commit together, so the send below is the only step a crash can leave
        half done -- and resending a frozen row is what recovery is for.
        ``turn_key`` names the turn a FINAL answers, as its producer recorded it.
        """
        async with self._delivery_lock(delivery_id):
            outcome = await self._complete_delivery_across_cancellation(
                delivery_id=delivery_id,
                stage=stage,
                room_id=room_id,
                thread_id=thread_id,
                payload=payload,
                response_intent=response_intent,
                result=result,
                edits_event_id=edits_event_id,
                permanent_failure_reason=permanent_failure_reason,
                turn_key=turn_key,
            )
        return await self._finish_flush(outcome)

    async def deliver_reply_row(
        self,
        request: ReplyRowRequest,
        prepared: PreparedReplyRow,
        *,
        enqueue: ReplyRowEnqueuer | None = None,
        on_enqueued: Callable[[ReplyRowEnqueue], None] | None = None,
    ) -> ReplyRowDelivery:
        """Decide and record one row of a reply, then send the reply's rows in write order.

        The lifecycle rule decides the row inside its enqueue transaction, before
        anything is sent, so a send that fails leaves the row owed to recovery
        rather than lost. One sending lock per reply orders the rows of all of
        its spans and delivery ids: earlier rows whose outcome is unknown are
        sent first, because a later row must never overtake one; an edit whose
        target the reply's create has not bound yet is aimed at it when claimed.
        A rule that refuses (a Stop committed meanwhile) enqueues nothing and
        the caller re-renders. ``on_enqueued`` hears what committed before any
        send can fail.
        """
        async with self._delivery_lock(_reply_lock_key(request.reply_id)):
            enqueue_row = self.store.enqueue_reply_row if enqueue is None else enqueue
            enqueued = await enqueue_row(request, prepared)
            if enqueued is not None and on_enqueued is not None:
                on_enqueued(enqueued)
            if enqueued is None or enqueued.delivery_id is None or enqueued.stage is None:
                return ReplyRowDelivery(enqueue=enqueued)
            if self.handoff is not None and enqueued.settled_event_ids:
                self.handoff(enqueued.settled_event_ids)
            if self.process_shutdown_requested():
                return ReplyRowDelivery(enqueue=enqueued)
            if not await self._flush_reply_rows(request.reply_id, before_sequence=enqueued.sequence):
                # An earlier row cannot be sent yet; recovery sends both in order.
                return ReplyRowDelivery(enqueue=enqueued)
            shutdown = False

            def note_cancellation() -> None:
                nonlocal shutdown
                shutdown |= self.process_shutdown_requested()

            outcome = await run_coroutine_until_complete(
                self._flush(
                    delivery_id=enqueued.delivery_id,
                    stage=enqueued.stage,
                    process_shutdown_requested=lambda: shutdown,
                ),
                on_cancelled=note_cancellation,
            )
        event_id = await self._finish_flush(outcome)
        return ReplyRowDelivery(enqueue=enqueued, event_id=event_id)

    async def send_reply_rows(self, reply_id: str) -> bool:
        """Send a reply's owed rows in write order; return whether none is left unknown."""
        async with self._delivery_lock(_reply_lock_key(reply_id)):
            return await self._flush_reply_rows(reply_id)

    async def _flush_reply_rows(
        self,
        reply_id: str,
        *,
        before_sequence: int | None = None,
        failed_deliveries: set[tuple[str, DeliveryStage]] | None = None,
        process_shutdown_requested: Callable[[], bool] | None = None,
        on_cancelled: Callable[[], None] | None = None,
    ) -> bool:
        """Resolve a reply's earlier rows in write order; return whether none is left unknown.

        Called with the reply's sending lock held. A row that still cannot be
        sent stops the walk, because a later row must never overtake it.
        """
        for delivery_id, stage in await self.store.unresolved_reply_rows(
            reply_id,
            before_sequence=before_sequence,
        ):
            if failed_deliveries is not None and (delivery_id, stage) in failed_deliveries:
                return False
            outcome = await self._flush(
                delivery_id=delivery_id,
                stage=stage,
                process_shutdown_requested=process_shutdown_requested,
                on_cancelled=on_cancelled,
            )
            await self._finish_flush(outcome)
            if outcome.event_id is None and outcome.retry_required:
                if failed_deliveries is not None:
                    failed_deliveries.add((delivery_id, stage))
                return False
        return not await self.store.unresolved_reply_rows(reply_id, before_sequence=before_sequence)

    async def _enqueue(
        self,
        *,
        delivery_id: str,
        stage: DeliveryStage,
        room_id: str,
        thread_id: str | None,
        payload: Mapping[str, object] | None,
        response_intent: Mapping[str, object] | None,
        result: Mapping[str, object] | None,
        edits_event_id: str | None,
        permanent_failure_reason: str | None,
        turn_key: str | None,
        hands_over: bool,
    ) -> tuple[str | None, tuple[str, ...]]:
        """Record the delivery; a FINAL that hands its turn over also returns the journal sources it settled."""
        if not hands_over:
            transaction_id = await self.store.enqueue_matrix_delivery(
                delivery_id=delivery_id,
                stage=stage,
                event_type=self.event_type,
                room_id=room_id,
                thread_id=thread_id,
                payload=payload,
                response_intent=response_intent,
                result=result,
                edits_event_id=edits_event_id,
                permanent_failure_reason=permanent_failure_reason,
            )
            return transaction_id, ()
        enqueued = await self.store.enqueue_final_answer(
            delivery_id=delivery_id,
            event_type=self.event_type,
            room_id=room_id,
            thread_id=thread_id,
            payload=payload,
            response_intent=response_intent,
            result=result,
            edits_event_id=edits_event_id,
            permanent_failure_reason=permanent_failure_reason,
            turn_key=turn_key,
        )
        return (None, ()) if enqueued is None else (enqueued.transaction_id, enqueued.settled_event_ids)

    async def _complete_delivery_across_cancellation(
        self,
        *,
        delivery_id: str,
        stage: DeliveryStage,
        room_id: str,
        thread_id: str | None,
        payload: Mapping[str, object] | None,
        response_intent: Mapping[str, object] | None,
        result: Mapping[str, object] | None,
        edits_event_id: str | None,
        permanent_failure_reason: str | None,
        turn_key: str | None,
    ) -> _FlushOutcome:
        """Finish a delivery whose durable handoff may already have committed."""
        completed: _FlushOutcome | None = None
        process_shutdown_requested = False

        def note_cancellation() -> None:
            nonlocal process_shutdown_requested
            process_shutdown_requested |= self.process_shutdown_requested()

        async def finish() -> _FlushOutcome:
            nonlocal completed
            handoff = self.handoff if stage is DeliveryStage.FINAL else None
            transaction_id, handed_over = await self._enqueue(
                delivery_id=delivery_id,
                stage=stage,
                room_id=room_id,
                thread_id=thread_id,
                payload=payload,
                response_intent=response_intent,
                result=result,
                edits_event_id=edits_event_id,
                permanent_failure_reason=permanent_failure_reason,
                turn_key=turn_key,
                hands_over=handoff is not None,
            )
            if transaction_id is None:
                logger.info("matrix_delivery_refused_for_ended_membership", delivery_id=delivery_id, stage=stage.value)
                completed = _FlushOutcome(event_id=None)
                return completed
            if handoff is not None:
                handoff(handed_over)
            if process_shutdown_requested:
                completed = _FlushOutcome(event_id=None)
                return completed
            outcome = await self._flush(
                delivery_id=delivery_id,
                stage=stage,
                process_shutdown_requested=lambda: process_shutdown_requested,
                on_cancelled=note_cancellation,
            )
            if outcome.blocked_by_initial:
                # A prior process may have attempted the placeholder without
                # recording whether Matrix accepted it. FINAL is durably
                # queued, but reporting that temporary ordering block as a
                # delivery failure would run terminal cancellation hooks even
                # though recovery later shows the answer. Resolve INITIAL,
                # then retry FINAL before returning a lifecycle-visible result.
                await self._flush(
                    delivery_id=delivery_id,
                    stage=DeliveryStage.INITIAL,
                    process_shutdown_requested=lambda: process_shutdown_requested,
                    on_cancelled=note_cancellation,
                )
                if process_shutdown_requested:
                    completed = _FlushOutcome(event_id=None)
                    return completed
                outcome = await self._flush(
                    delivery_id=delivery_id,
                    stage=DeliveryStage.FINAL,
                    process_shutdown_requested=lambda: process_shutdown_requested,
                    on_cancelled=note_cancellation,
                )
            completed = outcome
            return completed

        try:
            return await run_coroutine_until_complete(
                finish(),
                on_cancelled=note_cancellation,
            )
        except asyncio.CancelledError as cancellation:
            if completed is None:
                raise
            return replace(completed, propagate_cancellation=cancellation)

    def _transaction_id_still_deduplicates(self, claimed: MatrixDelivery) -> bool:
        """Return whether resending this row can only collapse onto its own event.

        True in the ordinary case, and the reason recovery can resend without
        thinking: the homeserver remembers the transaction ID and returns the
        event the first attempt produced.

        It stops being true when the sending device changes, because a Matrix
        transaction ID is scoped to the device that used it. A row attempted by
        a device this process is no longer logged in as carries an ID the
        homeserver has never seen from *this* device, so the resend is accepted
        as a new message and the room gets the answer twice.

        What separates the safe rows from the rest is whether anyone has
        *attempted* this one, not whether a device is recorded. An unattempted
        row has no device for the uninteresting reason that nothing has sent
        it, and there is no earlier event for a resend to collide with, so it
        is exempt and no first delivery pays for this guard.

        Once a row is attempted, an unrecorded device is not "unchanged" -- it
        is a device nobody can name, which is the case the resend cannot be
        proven safe in. That covers a row written before the column existed,
        and a process that cannot name the device it is about to send from.
        An earlier version of this returned True for both, reasoning that
        reconciling would put a backward scan in front of every ordinary
        recovery. That reasoning was wrong twice over: ordinary recovery
        records its device before sending, so those rows compare equal and
        scan nothing, and the rows that do reach here are the rare ones --
        attempted, unacknowledged, and older than the column or sent by a
        process mid-login. Reconciling them costs one scan and cannot lose an
        ordinary answer because ordinary workers resend after a miss. Workers
        for actionable events instead retain the debt when a miss cannot prove
        the earlier event absent.

        Edits follow the same rule. A delayed duplicate edit can arrive after
        a newer replacement and overwrite it, so recovery must adopt the first
        physical edit instead of sending another.
        """
        if not claimed.attempted:
            return True
        if claimed.sending_device_id is None or self.sending_device_id is None:
            return False
        return claimed.sending_device_id == self.sending_device_id

    async def flush(self, *, delivery_id: str, stage: DeliveryStage) -> str | None:
        """Send one enqueued delivery, or resend the identical one.

        Nothing means the row was retired, or this is an INITIAL a FINAL
        already superseded.

        Between the claim and the send sits the one question the outbox cannot
        answer from its own state: is the frozen transaction ID still proof
        that a resend cannot duplicate? When it is not -- when the device that
        attempted this row is not the device about to retry it -- the room is
        asked directly, and an answer already there is adopted instead of sent
        again.
        """
        process_shutdown_requested = False

        def note_cancellation() -> None:
            nonlocal process_shutdown_requested
            process_shutdown_requested |= self.process_shutdown_requested()

        async with self._delivery_lock(delivery_id):
            outcome = await self._flush(
                delivery_id=delivery_id,
                stage=stage,
                process_shutdown_requested=lambda: process_shutdown_requested,
                on_cancelled=note_cancellation,
            )
        return await self._finish_flush(outcome)

    def _notify_reply_row_resolved(self, delivery: MatrixDelivery) -> None:
        if delivery.reply_id is not None and self.reply_row_resolved is not None:
            self.reply_row_resolved(delivery.reply_id)

    async def _prepare_pending_delivery(  # noqa: C901, PLR0911, PLR0912 - early eligibility and retry outcomes
        self,
        delivery_id: str,
        stage: DeliveryStage,
        *,
        process_shutdown_requested: Callable[[], bool],
    ) -> _FlushOutcome | None:
        """Check eligibility and prepare without a SQL transaction before claiming."""
        pending = await self.store.load_matrix_delivery(delivery_id=delivery_id, stage=stage)
        if pending is None or pending.attempted or pending.resolved or pending.response_intent is None:
            return None
        if process_shutdown_requested():
            return _FlushOutcome(event_id=None)
        if pending.membership_epoch != await self.store.membership_epoch(pending.room_id):
            outcome = await self._retire_delivery(pending)
            self._notify_reply_row_resolved(pending)
            return outcome
        if stage is DeliveryStage.INITIAL:
            final = await self.store.load_matrix_delivery(delivery_id=delivery_id, stage=DeliveryStage.FINAL)
            if final is not None and not final.edit_target_pending:
                return None  # Claim rechecks and withdraws INITIAL under the stage lock.
        target = None
        if pending.edit_target_pending:
            assert pending.reply_id is not None, "only reply intents can have a pending edit target"
            reply = await self.store.replies.load(pending.reply_id)
            if reply is None or reply.event_id is None:
                return _FlushOutcome(event_id=None, retry_required=True)
            target = reply.event_id
        elif stage is DeliveryStage.FINAL and pending.edits_event_id is None:
            initial = await self.store.load_matrix_delivery(delivery_id=delivery_id, stage=DeliveryStage.INITIAL)
            if initial is not None and initial.attempted and not initial.resolved:
                return _FlushOutcome(event_id=None, retry_required=True, blocked_by_initial=True)
        if self.prepare_before_claim is None:
            return _FlushOutcome(event_id=None, retry_required=True)
        if process_shutdown_requested():
            return _FlushOutcome(event_id=None)
        try:
            if not await self.prepare_before_claim(pending, resolved_edits_event_id=target):
                return _FlushOutcome(event_id=None, retry_required=True)
        except PermanentDeliveryError as error:
            outcome = await self._record_permanent_failure(pending, error)
            current = await self.store.load_matrix_delivery(delivery_id=delivery_id, stage=stage)
            if current is None or current.resolved:
                self._notify_reply_row_resolved(pending)
                return outcome
            # A concurrent enqueue or materialization won the CAS. Only the store's row can be claimed.
        return None

    async def _flush(
        self,
        *,
        delivery_id: str,
        stage: DeliveryStage,
        process_shutdown_requested: Callable[[], bool] | None = None,
        on_cancelled: Callable[[], None] | None = None,
    ) -> _FlushOutcome:
        """Send one delivery while holding its visible-delivery lock."""
        shutdown_requested = process_shutdown_requested or self.process_shutdown_requested
        preparation_outcome = await self._prepare_pending_delivery(
            delivery_id,
            stage,
            process_shutdown_requested=shutdown_requested,
        )
        if preparation_outcome is not None:
            return preparation_outcome
        if shutdown_requested():
            return _FlushOutcome(event_id=None)
        claimed = await self.store.claim_matrix_delivery(
            delivery_id=delivery_id,
            stage=stage,
            sending_device_id=self.sending_device_id,
        )
        if claimed is None:
            stored = await self.store.load_matrix_delivery(delivery_id=delivery_id, stage=stage)
            live = stored is not None and not stored.resolved
            needs_preparation = stored is not None and stored.response_intent is not None
            blocked_final = live and stage is DeliveryStage.FINAL and not needs_preparation
            retry_required = live and (blocked_final or needs_preparation)
            logger.info(
                "matrix_delivery_stage_blocked" if retry_required else "matrix_delivery_row_withdrawn",
                delivery_id=delivery_id,
                stage=stage.value,
            )
            return _FlushOutcome(event_id=None, retry_required=retry_required, blocked_by_initial=blocked_final)
        outcome = await self._flush_claimed(
            claimed,
            process_shutdown_requested=process_shutdown_requested,
            on_cancelled=on_cancelled,
        )
        if claimed.reply_id is not None and self.reply_row_resolved is not None:
            stored = await self.store.load_matrix_delivery(delivery_id=delivery_id, stage=stage)
            if stored is None or stored.resolved:
                self._notify_reply_row_resolved(claimed)
        return outcome

    async def _flush_claimed(
        self,
        claimed: MatrixDelivery,
        *,
        process_shutdown_requested: Callable[[], bool] | None,
        on_cancelled: Callable[[], None] | None,
    ) -> _FlushOutcome:
        """Send or reconcile one claimed delivery."""
        if claimed.acknowledged_event_id is not None:
            return _FlushOutcome(event_id=claimed.acknowledged_event_id)
        if process_shutdown_requested is not None and process_shutdown_requested():
            return _FlushOutcome(event_id=None)
        current_epoch = await self.store.membership_epoch(claimed.room_id)
        if claimed.membership_epoch != current_epoch:
            return await self._reconcile_stale_delivery(claimed)
        return await self._flush_current_delivery(
            claimed,
            process_shutdown_requested=process_shutdown_requested,
            on_cancelled=on_cancelled,
        )

    async def _flush_current_delivery(
        self,
        claimed: MatrixDelivery,
        *,
        process_shutdown_requested: Callable[[], bool] | None = None,
        on_cancelled: Callable[[], None] | None = None,
    ) -> _FlushOutcome:
        """Reconcile or send one delivery owned by the current membership."""
        if not self._transaction_id_still_deduplicates(claimed):
            already_delivered = await self._resolve_delivered_event(claimed)
            if already_delivered is not None:
                return await self._acknowledge(claimed, already_delivered)
            # An actionable root card must not be duplicated after an
            # inconclusive bounded scan. Its terminal edit is different: the
            # exact decision is already durable, so replaying the identical
            # replacement preserves cleanup liveness without another action.
            may_resend = (
                self.resend_after_reconciliation_miss(claimed)
                if callable(self.resend_after_reconciliation_miss)
                else self.resend_after_reconciliation_miss
            )
            if not may_resend and claimed.edits_event_id is None:
                return _FlushOutcome(event_id=None, retry_required=True)
        # Only now, with a send actually about to happen. Writing this at claim
        # time instead loses the fact that a lookup is still owed: a room scan
        # that raises would leave the row unacknowledged but stamped with this
        # device, and the next pass would see its own marker, skip the lookup
        # and post the answer twice.
        return await self._complete_send_across_cancellation(
            claimed,
            process_shutdown_requested=process_shutdown_requested,
            on_cancelled=on_cancelled,
        )

    async def _complete_send_across_cancellation(
        self,
        claimed: MatrixDelivery,
        *,
        process_shutdown_requested: Callable[[], bool] | None = None,
        on_cancelled: Callable[[], None] | None = None,
    ) -> _FlushOutcome:
        """Retain a completed outcome while delaying cancellation until post-lock work."""
        completed: _FlushOutcome | None = None

        async def finish() -> _FlushOutcome:
            nonlocal completed
            completed = await self._send_and_acknowledge(
                claimed,
                process_shutdown_requested=process_shutdown_requested,
            )
            return completed

        try:
            return await run_coroutine_until_complete(
                finish(),
                on_cancelled=on_cancelled,
            )
        except asyncio.CancelledError as cancellation:
            if completed is None:
                raise
            return replace(completed, propagate_cancellation=cancellation)

    async def _reconcile_stale_delivery(self, claimed: MatrixDelivery) -> _FlushOutcome:
        """Adopt or retire an old membership's attempt without sending it now."""
        if self.resolve_delivered is None:
            await self._resolve_delivered_event(claimed)
            return _FlushOutcome(event_id=None, retry_required=True)
        already_delivered = await self._resolve_delivered_event(claimed)
        if already_delivered is not None:
            return await self._acknowledge(claimed, already_delivered)
        return await self._retire_delivery(claimed)

    async def _retire_delivery(self, claimed: MatrixDelivery) -> _FlushOutcome:
        """Stop retrying one obsolete attempt while retaining its identity."""
        acknowledged_event_id = await self.store.retire_matrix_delivery(
            delivery_id=claimed.delivery_id,
            stage=claimed.stage,
            room_id=claimed.room_id,
            membership_epoch=claimed.membership_epoch,
        )
        return _FlushOutcome(event_id=acknowledged_event_id)

    async def _send_and_acknowledge(
        self,
        claimed: MatrixDelivery,
        *,
        process_shutdown_requested: Callable[[], bool] | None = None,
    ) -> _FlushOutcome:
        """Finish an accepted Matrix attempt before propagating local cancellation."""
        await self.store.record_matrix_delivery_device(
            delivery_id=claimed.delivery_id,
            stage=claimed.stage,
            device_id=self.sending_device_id,
        )
        if process_shutdown_requested is not None and process_shutdown_requested():
            return _FlushOutcome(event_id=None)
        try:
            event_id = await self.send(claimed)
        except PermanentDeliveryError as error:
            return await self._record_permanent_failure(claimed, error)
        return await self._acknowledge(claimed, event_id)

    async def _record_permanent_failure(self, delivery: MatrixDelivery, error: PermanentDeliveryError) -> _FlushOutcome:
        failure = await self.store.record_permanent_matrix_delivery_failure(
            delivery_id=delivery.delivery_id,
            stage=delivery.stage,
            reason=str(error),
            expected_response_intent=delivery.response_intent,
        )
        return _FlushOutcome(event_id=failure.acknowledged_event_id, reply_effects=failure.reply_effects)

    async def _acknowledge(self, claimed: MatrixDelivery, event_id: str) -> _FlushOutcome:
        """Bind the row, completing in the same transaction the turn a non-AI FINAL answers.

        Only a bound acknowledgement completes it. A loser committed nothing and
        must not report its own send.

        Ownership is the store's answer, never this call's own inference. The
        settled event matching the one just sent looks like proof of winning
        and is not: two processes resending one frozen transaction ID from the
        same device are deduplicated by Matrix into the *same* event, so a
        loser sees its own event on the row while the write that put it there
        was somebody else's.

        Returns the event the row actually names, which is not always the one
        just sent. A caller that lost the race must report the winner's event
        upward, because everything downstream records what delivery returns --
        and a loser reporting its own send is how the outbox and the terminal
        record end up naming different events even though the acknowledgement
        itself was guarded.
        """
        delivered_projections = await self._delivered_projections(claimed, event_id)
        acknowledged = await self.store.acknowledge_matrix_delivery(
            delivery_id=claimed.delivery_id,
            stage=claimed.stage,
            event_id=event_id,
            delivered_projections=delivered_projections,
            terminal_response_event_id=self._terminal_response_event_id(claimed, event_id),
        )
        if acknowledged.settled_event_id is None:
            return _FlushOutcome(event_id=event_id)
        return _FlushOutcome(event_id=acknowledged.settled_event_id, reply_effects=acknowledged.reply_effects)

    async def _delivered_projections(
        self,
        claimed: MatrixDelivery,
        event_id: str,
    ) -> tuple[ProjectedEvent, ...]:
        """Avoid Matrix reads once this delivery's membership is already stale."""
        if self.observe_delivered is None:
            return ()
        # This is only an I/O short-circuit. The acknowledgement transaction
        # reclaims the membership row and remains authoritative if departure
        # races this read.
        if claimed.membership_epoch != await self.store.membership_epoch(claimed.room_id):
            return ()
        return await self.observe_delivered(claimed, event_id)

    async def _finish_flush(self, outcome: _FlushOutcome) -> str | None:
        """Run post-lock bookkeeping and return the visible event."""
        event_id = outcome.event_id
        if outcome.reply_effects and self.run_reply_effects is not None:
            await self.run_reply_effects(outcome.reply_effects)
        if outcome.propagate_cancellation is not None:
            raise outcome.propagate_cancellation
        return event_id

    def _terminal_response_event_id(self, delivery: MatrixDelivery, event_id: str) -> str | None:
        """Return the response event the turn this acknowledgement also completes names, if it completes one.

        Only for ``FINAL``. An ``INITIAL`` row is a placeholder, and binding a
        turn's terminal record to one would call a turn finished while the
        model is still running. A reply's row completes nothing here: the
        reply's records record its turn answered when they settle its sources.
        """
        if not self.completes_turns or delivery.stage is not DeliveryStage.FINAL or delivery.reply_id is not None:
            return None
        return delivery.edits_event_id or event_id

    async def _resolve_delivered_event(self, claimed: MatrixDelivery) -> str | None:
        """Return the event an earlier attempt left in the room, if any.

        Failing to find one is not the same as there not being one, and the
        difference decides between a duplicate and a lost answer. Both are bad;
        ordinary-output workers resend after a miss, while actionable-event
        workers retain the debt rather than risk a duplicate. An unavailable
        resolver follows that same configured policy.

        A lookup that runs and *raises* is different: it propagates, the row
        stays unacknowledged, and -- because the device marker has not moved --
        the next pass asks the room again. That costs a repeated scan while the
        homeserver is unreachable, which is the right price for not guessing.
        """
        if self.resolve_delivered is None:
            logger.warning(
                "matrix_delivery_reconciliation_unavailable",
                delivery_id=claimed.delivery_id,
                stage=claimed.stage.value,
                room_id=claimed.room_id,
                claimed_by_device=claimed.sending_device_id,
                sending_device=self.sending_device_id,
            )
            return None
        already_delivered = await self.resolve_delivered(claimed)
        logger.info(
            "matrix_delivery_attempt_reconciled",
            delivery_id=claimed.delivery_id,
            stage=claimed.stage.value,
            room_id=claimed.room_id,
            claimed_by_device=claimed.sending_device_id,
            sending_device=self.sending_device_id,
            adopted_event_id=already_delivered,
        )
        return already_delivered

    async def _recover_one(
        self,
        delivery: MatrixDelivery,
        *,
        process_shutdown_requested: Callable[[], bool],
        on_cancelled: Callable[[], None],
        failed_deliveries: set[tuple[str, DeliveryStage]],
    ) -> _FlushOutcome:
        """Flush one unacknowledged row under its sending lock, in reply write order."""
        reply_id = delivery.reply_id
        lock_key = delivery.delivery_id if reply_id is None else _reply_lock_key(reply_id)
        async with self._delivery_lock(lock_key):
            if reply_id is not None and not await self._flush_reply_rows(
                reply_id,
                before_sequence=delivery.reply_sequence,
                failed_deliveries=failed_deliveries,
                process_shutdown_requested=process_shutdown_requested,
                on_cancelled=on_cancelled,
            ):
                return _FlushOutcome(event_id=None, retry_required=True)
            return await self._flush(
                delivery_id=delivery.delivery_id,
                stage=delivery.stage,
                process_shutdown_requested=process_shutdown_requested,
                on_cancelled=on_cancelled,
            )

    async def recover(
        self,
        worker_for: Callable[[str], Awaitable[MatrixDeliveryWorker]] | None = None,
    ) -> RecoveryOutcome:
        """Reconcile every delivery whose Matrix outcome is unknown.

        An outbox whose deliveries go out through several accounts names the worker of each delivery's account
        with ``worker_for``; this worker then only walks the outbox.

        A delivery the homeserver already accepted is resent under the same
        transaction ID and collapses back to the same event, so recovery
        cannot duplicate a visible message -- as long as the device that made
        the first attempt is the one retrying. When it is not, ``flush`` asks
        the room before it sends; see ``_transaction_id_still_deduplicates``.

        Every unacknowledged delivery is walked, not one page of them. The
        store reads in bounded batches, but stopping after the first would
        report success while leaving answers the user is waiting for unsent.

        The failure count is what the caller schedules on. A pass that could
        not send is not a pass that finished, and the rows it left behind are
        answers a user is waiting for.
        """
        process_shutdown_requested = False

        def note_cancellation() -> None:
            nonlocal process_shutdown_requested
            process_shutdown_requested |= self.process_shutdown_requested()

        recovered = 0
        failed_deliveries: set[tuple[str, DeliveryStage]] = set()
        # A failure leaves the row unacknowledged, so it stays in the query's
        # window. Filtering it in memory is not enough: a whole page of
        # failures would be re-read forever and everything behind it starved.
        # The scan therefore advances past every row it has visited.
        cursor: tuple[int, str, str] | None = None
        while True:
            batch = await self.store.unacknowledged_matrix_deliveries(event_type=self.event_type, after=cursor)
            if not batch:
                return RecoveryOutcome(
                    recovered=recovered,
                    failed=len(failed_deliveries),
                    failed_deliveries=frozenset(failed_deliveries),
                )
            cursor = (batch[-1].created_at_ns, batch[-1].delivery_id, batch[-1].stage.value)
            for delivery in batch:
                if (delivery.delivery_id, delivery.stage) in failed_deliveries:
                    continue
                if isinstance(delivery, UnreadableMatrixDelivery):
                    logger.error(
                        "matrix_delivery_row_unreadable",
                        delivery_id=delivery.delivery_id,
                        stage=delivery.stage.value,
                        room_id=delivery.room_id,
                        error=delivery.error,
                    )
                    failed_deliveries.add((delivery.delivery_id, delivery.stage))
                    continue
                try:
                    worker = self if worker_for is None else await worker_for(delivery.delivery_id)
                    outcome = await worker._recover_one(
                        delivery,
                        process_shutdown_requested=lambda: process_shutdown_requested,
                        on_cancelled=note_cancellation,
                        failed_deliveries=failed_deliveries,
                    )
                    sent = await worker._finish_flush(outcome)
                except Exception:
                    logger.exception(
                        "matrix_delivery_recovery_failed",
                        delivery_id=delivery.delivery_id,
                        stage=delivery.stage.value,
                        room_id=delivery.room_id,
                    )
                    # Left unacknowledged deliberately: a later recovery pass
                    # picks it up again, while this pass moves on to the rest.
                    failed_deliveries.add((delivery.delivery_id, delivery.stage))
                    continue
                if sent is None:
                    if outcome.retry_required:
                        failed_deliveries.add((delivery.delivery_id, delivery.stage))
                        continue
                    # The row was retired, permanently failed, or superseded.
                    # Nothing remains for a later recovery pass.
                    continue
                recovered += 1


__all__ = [
    "DeliveryStage",
    "MatrixDeliveryWorker",
    "PermanentDeliveryError",
    "RecoveryOutcome",
    "ReplyRowDelivery",
    "ReplyRowEnqueuer",
    "ResolveDelivered",
    "SendDelivery",
]
