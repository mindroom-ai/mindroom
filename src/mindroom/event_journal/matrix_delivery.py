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
from typing import TYPE_CHECKING, Literal, Protocol
from weakref import WeakValueDictionary

from mindroom.background_tasks import run_coroutine_until_complete
from mindroom.event_journal.models import UnreadableMatrixDelivery
from mindroom.event_journal.outbox import MATRIX_RECEIPT_RESULT_KEY, WITHHELD_RESULT_KEY
from mindroom.logging_config import get_logger
from mindroom.reply_lifecycle import WriteStage as DeliveryStage

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Coroutine, Mapping
    from typing import Any

    from mindroom.event_journal.models import MatrixDelivery
    from mindroom.event_journal.projection import ProjectedEvent
    from mindroom.event_journal.replies import PostCommitEffect, PreparedReplyRow, ReplyRowEnqueue, ReplyRowRequest
    from mindroom.event_journal.views import MatrixDeliveryView

logger = get_logger(__name__)


class PermanentDeliveryError(RuntimeError):
    """A definitive refusal that must not remain ordinary recovery work."""


class ReconcileDeliveryError(RuntimeError):
    """A send could not proceed, but an earlier attempt may already be visible."""

    def __init__(self, reason: str, *, withheld: bool = False) -> None:
        super().__init__(reason)
        self.withheld = withheld


type SendDelivery = Callable[[MatrixDelivery], Awaitable[str]]
# Decides and records one reply row: the store's own enqueue, or one coupled to another durable step.
type ReplyRowEnqueuer = Callable[["ReplyRowRequest", "PreparedReplyRow"], Awaitable["ReplyRowEnqueue | None"]]
type _ObserveDelivered = Callable[[MatrixDelivery, str], Awaitable[tuple[ProjectedEvent, ...]]]

# Finding the Matrix event a previous attempt already produced, when the frozen
# transaction ID can no longer prove there wasn't one. Returns the event ID if
# the answer is already in the room, or ``None`` if it never arrived.
type ResolveDelivered = Callable[[MatrixDelivery], Awaitable[str | None]]

type RecoveryReason = Literal[
    "busy",
    "blocked_by_initial",
    "retry_required",
    "unreadable",
    "recovery_exception",
    "redaction_pending",
    "owed_write",
]


@dataclass(frozen=True, slots=True)
class StuckDelivery:
    """Identify an outbox row or reply debt that recovery could not resolve."""

    reason: RecoveryReason
    delivery_id: str | None = None
    stage: DeliveryStage | None = None
    room_id: str | None = None
    reply_id: str | None = None


@dataclass(frozen=True, slots=True)
class RecoveryOutcome:
    """What one recovery pass sent, and what it still owes."""

    recovered: int
    unsent: tuple[StuckDelivery, ...] = ()
    busy_attempted_prompt_rooms: frozenset[str] = field(default_factory=frozenset, compare=False)

    @property
    def failed(self) -> int:
        """Count every unfinished item, including busy ones that need a later pass."""
        return len(self.unsent)

    @property
    def complete(self) -> bool:
        """Return whether nothing is left for a later pass to retry."""
        return self.failed == 0


@dataclass(frozen=True, slots=True)
class ReplyRowDelivery:
    """What delivering one reply row did."""

    # ``None`` when no row was enqueued (ended membership or recovery skipped a busy reply).
    enqueue: ReplyRowEnqueue | None
    # The event the row resolved to, when it was decided, sent, and acknowledged.
    event_id: str | None = None
    deferred: RecoveryReason | None = None


def _reply_lock_key(reply_id: str) -> str:
    """Return the sending-lock key that orders every row of one reply."""
    return f"reply:{reply_id}"


@dataclass(frozen=True, slots=True)
class _FlushOutcome:
    """One locked send result and the callback it leaves for after unlock."""

    event_id: str | None
    retry_reason: RecoveryReason | None = None
    reply_effects: tuple[PostCommitEffect, ...] = ()
    skipped_busy: bool = False


@dataclass(slots=True)
class _DeliveryPass:
    """Track retry policy, failed predecessors and deferred cancellation for one pass."""

    process_shutdown_requested: Callable[[], bool]
    # A live write must not let a user Stop overtake a claim that already started.
    drain_claimed_delivery: bool = False
    for_recovery: bool = False
    unsent: dict[tuple[str, DeliveryStage], StuckDelivery] = field(default_factory=dict)
    error: asyncio.CancelledError | None = None
    shutdown_seen: bool = False

    def stopping(self) -> bool:
        return self.shutdown_seen or self.process_shutdown_requested()

    def propagate(self) -> None:
        if self.error is not None:
            raise self.error

    async def finish[T](self, operation: Coroutine[Any, Any, T]) -> T:
        completed: tuple[T] | None = None

        def note_cancellation() -> None:
            self.shutdown_seen |= self.process_shutdown_requested()

        async def remember() -> T:
            nonlocal completed
            result = await operation
            completed = (result,)
            return result

        try:
            return await run_coroutine_until_complete(remember(), on_cancelled=note_cancellation)
        except asyncio.CancelledError as error:
            if completed is None:
                raise
            self.error = self.error or error
            return completed[0]
        except Exception as error:
            if self.error is not None:
                raise self.error from error
            raise


class _PrepareDelivery(Protocol):
    """Materialize an intent; return false only for a retryable preparation error."""

    async def __call__(
        self,
        delivery: MatrixDelivery,
        /,
        *,
        resolved_edits_event_id: str | None,
        for_recovery: bool,
    ) -> bool:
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
    # already in the room, when retrying the transaction is unsafe or forbidden.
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

        async def record() -> bool:
            handoff = self.handoff if stage is DeliveryStage.FINAL else None
            if handoff is None:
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
                )
            else:
                enqueued = await self.store.enqueue_final_answer(
                    delivery_id=delivery_id,
                    event_type=self.event_type,
                    room_id=room_id,
                    thread_id=thread_id,
                    payload=payload,
                    response_intent=response_intent,
                    result=result,
                    edits_event_id=edits_event_id,
                    turn_key=turn_key,
                )
                transaction_id = None if enqueued is None else enqueued.transaction_id
                if enqueued is not None:
                    handoff(enqueued.settled_event_ids)
            if transaction_id is None:
                logger.info("matrix_delivery_refused_for_ended_membership", delivery_id=delivery_id, stage=stage.value)
            return transaction_id is not None

        cancellation = _DeliveryPass(self.process_shutdown_requested, drain_claimed_delivery=True)
        async with self._delivery_lock(delivery_id):
            enqueued = await cancellation.finish(record())
            outcome = _FlushOutcome(event_id=None)
            if enqueued:
                outcome = await self._flush(delivery_id=delivery_id, stage=stage, cancellation=cancellation)
                if outcome.retry_reason == "blocked_by_initial":
                    # Resolve an earlier placeholder's unknown outcome before sending the already durable FINAL.
                    await self._flush(delivery_id=delivery_id, stage=DeliveryStage.INITIAL, cancellation=cancellation)
                    outcome = await self._flush(delivery_id=delivery_id, stage=stage, cancellation=cancellation)
        return await self._finish_flush(outcome, cancellation)

    async def deliver_reply_row(
        self,
        request: ReplyRowRequest,
        prepared: PreparedReplyRow,
        *,
        enqueue: ReplyRowEnqueuer | None = None,
        on_enqueued: Callable[[ReplyRowEnqueue], None] | None = None,
        failed_deliveries: Mapping[tuple[str, DeliveryStage], StuckDelivery] | None = None,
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

        async def record() -> ReplyRowEnqueue | None:
            enqueue_row = self.store.enqueue_reply_row if enqueue is None else enqueue
            enqueued = await enqueue_row(request, prepared)
            if enqueued is not None:
                if on_enqueued is not None:
                    on_enqueued(enqueued)
                if (
                    self.handoff is not None
                    and enqueued.delivery_id is not None
                    and enqueued.stage is not None
                    and enqueued.settled_event_ids
                ):
                    self.handoff(enqueued.settled_event_ids)
            return enqueued

        cancellation = _DeliveryPass(
            self.process_shutdown_requested,
            drain_claimed_delivery=True,
            for_recovery=failed_deliveries is not None,
            unsent=dict(failed_deliveries) if failed_deliveries is not None else {},
        )
        lock = self._delivery_lock(_reply_lock_key(request.reply_id))
        if cancellation.for_recovery and lock.locked():
            # Leave the note owed rather than waiting behind a live upload.
            return ReplyRowDelivery(enqueue=None, deferred="busy")
        async with lock:
            enqueued = await cancellation.finish(record())
            if enqueued is None or enqueued.delivery_id is None or enqueued.stage is None or cancellation.stopping():
                cancellation.propagate()
                return ReplyRowDelivery(enqueue=enqueued)
            reason = await self._flush_reply_rows(request.reply_id, cancellation, before_sequence=enqueued.sequence)
            if reason is not None:
                # An earlier row cannot be sent yet; recovery sends both in order.
                cancellation.propagate()
                return ReplyRowDelivery(enqueue=enqueued, deferred=reason if cancellation.for_recovery else None)
            outcome = await self._flush(
                delivery_id=enqueued.delivery_id,
                stage=enqueued.stage,
                cancellation=cancellation,
            )
        event_id = await self._finish_flush(outcome, cancellation)
        return ReplyRowDelivery(enqueue=enqueued, event_id=event_id)

    async def send_reply_rows(self, reply_id: str) -> bool:
        """Recover one reply's owed rows in write order; return whether none is left unknown."""
        async with self._delivery_lock(_reply_lock_key(reply_id)):
            reason = await self._flush_reply_rows(
                reply_id,
                _DeliveryPass(self.process_shutdown_requested, for_recovery=True),
            )
            return reason is None

    async def _flush_reply_rows(
        self,
        reply_id: str,
        cancellation: _DeliveryPass,
        *,
        before_sequence: int | None = None,
        room_id: str | None = None,
    ) -> RecoveryReason | None:
        """Resolve a reply's earlier rows in write order; return why one still blocks.

        Called with the reply's sending lock held. A row that still cannot be
        sent stops the walk, because a later row must never overtake it.
        """
        for key in await self.store.unresolved_reply_rows(reply_id, before_sequence=before_sequence):
            if key in cancellation.unsent:
                return cancellation.unsent[key].reason
            delivery_id, stage = key
            outcome = await self._flush(delivery_id=delivery_id, stage=stage, cancellation=cancellation)
            await self._finish_flush(outcome, cancellation)
            if outcome.retry_reason is not None:
                cancellation.unsent[key] = StuckDelivery(outcome.retry_reason, *key, room_id)
                return outcome.retry_reason
        if await self.store.unresolved_reply_rows(reply_id, before_sequence=before_sequence):
            return "retry_required"
        return None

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
        cancellation = _DeliveryPass(self.process_shutdown_requested)
        async with self._delivery_lock(delivery_id):
            outcome = await self._flush(delivery_id=delivery_id, stage=stage, cancellation=cancellation)
        return await self._finish_flush(outcome, cancellation)

    def _notify_reply_row_resolved(self, delivery: MatrixDelivery) -> None:
        if delivery.reply_id is not None and self.reply_row_resolved is not None:
            self.reply_row_resolved(delivery.reply_id)

    async def _prepare_pending_delivery(
        self,
        delivery_id: str,
        stage: DeliveryStage,
        cancellation: _DeliveryPass,
    ) -> _FlushOutcome | None:
        """Check eligibility and prepare without a SQL transaction before claiming."""
        pending = await self.store.load_matrix_delivery(delivery_id=delivery_id, stage=stage)
        if pending is None or pending.attempted or pending.resolved or pending.response_intent is None:
            return None
        if pending.membership_epoch != await self.store.membership_epoch(pending.room_id):
            retired = await self.store.retire_unattempted_intent(pending)
            if retired:
                self._notify_reply_row_resolved(pending)
            # A claimed winner still needs reconciliation.
            return _FlushOutcome(event_id=None) if retired else None
        if stage is DeliveryStage.INITIAL:
            final = await self.store.load_matrix_delivery(delivery_id=delivery_id, stage=DeliveryStage.FINAL)
            if final is not None and not final.edit_target_pending:
                return None  # Claim rechecks and withdraws INITIAL under the stage lock.
        target = None
        if pending.edit_target_pending:
            assert pending.reply_id is not None, "only reply intents can have a pending edit target"
            reply = await self.store.replies.load(pending.reply_id)
            if reply is None or reply.event_id is None:
                return _FlushOutcome(event_id=None, retry_reason="retry_required")
            target = reply.event_id
        elif stage is DeliveryStage.FINAL and pending.edits_event_id is None:
            initial = await self.store.load_matrix_delivery(delivery_id=delivery_id, stage=DeliveryStage.INITIAL)
            if initial is not None and initial.attempted and not initial.resolved:
                return _FlushOutcome(event_id=None, retry_reason="blocked_by_initial")
        # If cancellation already arrived while enqueue was committing, do not start the upload.
        cancellation.propagate()
        return await self._materialize_pending_delivery(pending, target, cancellation)

    async def _materialize_pending_delivery(
        self,
        pending: MatrixDelivery,
        target: str | None,
        cancellation: _DeliveryPass,
    ) -> _FlushOutcome | None:
        """Install a wire payload or record the definitive refusal of the still-current intent."""
        if self.prepare_before_claim is None:
            return _FlushOutcome(event_id=None, retry_reason="retry_required")
        try:
            if not await self.prepare_before_claim(
                pending,
                resolved_edits_event_id=target,
                for_recovery=cancellation.for_recovery,
            ):
                return _FlushOutcome(event_id=None, retry_reason="retry_required")
        except PermanentDeliveryError as error:
            outcome = await self._record_permanent_failure(pending, error)
            current = await self.store.load_matrix_delivery(delivery_id=pending.delivery_id, stage=pending.stage)
            if current is None or current.resolved:
                self._notify_reply_row_resolved(pending)
                return outcome if current is None else replace(outcome, event_id=current.acknowledged_event_id)
            # A concurrent enqueue or materialization won the CAS. Only the store's row can be claimed.
        return None

    async def _flush(
        self,
        *,
        delivery_id: str,
        stage: DeliveryStage,
        cancellation: _DeliveryPass,
    ) -> _FlushOutcome:
        """Prepare cancellably, then claim and send while holding the delivery lock."""
        if cancellation.stopping():
            return _FlushOutcome(event_id=None)
        preparation_outcome = await self._prepare_pending_delivery(delivery_id, stage, cancellation)
        if preparation_outcome is not None:
            return preparation_outcome
        if cancellation.stopping():
            return _FlushOutcome(event_id=None)
        claim_and_send = self._claim_and_flush(delivery_id, stage, cancellation)
        if cancellation.drain_claimed_delivery:
            return await cancellation.finish(claim_and_send)
        return await claim_and_send

    async def _claim_and_flush(
        self,
        delivery_id: str,
        stage: DeliveryStage,
        cancellation: _DeliveryPass,
    ) -> _FlushOutcome:
        """Claim the prepared row and resolve it without letting a later live write overtake it."""
        if cancellation.stopping():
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
            retry_reason = "blocked_by_initial" if blocked_final else "retry_required" if retry_required else None
            return _FlushOutcome(event_id=None, retry_reason=retry_reason)
        outcome = await self._flush_claimed(claimed, cancellation)
        if claimed.reply_id is not None and self.reply_row_resolved is not None:
            stored = await self.store.load_matrix_delivery(delivery_id=delivery_id, stage=stage)
            if stored is None or stored.resolved:
                self._notify_reply_row_resolved(claimed)
        return outcome

    async def _flush_claimed(self, claimed: MatrixDelivery, cancellation: _DeliveryPass) -> _FlushOutcome:
        """Send or reconcile one claimed delivery."""
        if claimed.acknowledged_event_id is not None:
            return _FlushOutcome(event_id=claimed.acknowledged_event_id)
        if cancellation.stopping():
            return _FlushOutcome(event_id=None)
        receipt = (claimed.result or {}).get(MATRIX_RECEIPT_RESULT_KEY)
        if isinstance(receipt, str):
            return await self._acknowledge(claimed, receipt)
        if claimed.membership_epoch != await self.store.membership_epoch(claimed.room_id):
            return await self._reconcile_stale_delivery(claimed)
        return await self._flush_current_delivery(claimed, cancellation)

    async def _flush_current_delivery(
        self,
        claimed: MatrixDelivery,
        cancellation: _DeliveryPass,
    ) -> _FlushOutcome:
        """Reconcile or send one delivery owned by the current membership."""
        reason = (claimed.result or {}).get(WITHHELD_RESULT_KEY)
        if isinstance(reason, str):
            return await self._reconcile_blocked_send(claimed, withheld_reason=reason)
        if not self._transaction_id_still_deduplicates(claimed):
            already_delivered = await self._resolve_delivered_event(claimed)
            if already_delivered is not None:
                return await self._acknowledge(claimed, already_delivered)
            # A producer can withhold a fresh send when bounded reconciliation could not prove delivery.
            may_resend = (
                self.resend_after_reconciliation_miss(claimed)
                if callable(self.resend_after_reconciliation_miss)
                else self.resend_after_reconciliation_miss or claimed.edits_event_id is not None
            )
            if not may_resend:
                return _FlushOutcome(event_id=None, retry_reason="retry_required")
        # Only advance the device marker after reconciliation. A failed room
        # scan must not make recovery mistake the previous attempt for its own.
        send = self._send_and_acknowledge(claimed, cancellation)
        # Live delivery already shields the whole claim-to-ACK section. A recovery
        # send has its own shield so the preceding history lookup stays cancellable.
        return await send if cancellation.drain_claimed_delivery else await cancellation.finish(send)

    async def _reconcile_stale_delivery(self, claimed: MatrixDelivery) -> _FlushOutcome:
        """Adopt or retire an old membership's attempt without sending it now."""
        if self.resolve_delivered is None:
            await self._resolve_delivered_event(claimed)
            return _FlushOutcome(event_id=None, retry_reason="retry_required")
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
        cancellation: _DeliveryPass,
    ) -> _FlushOutcome:
        """Finish an accepted Matrix attempt before propagating local cancellation."""
        await self.store.record_matrix_delivery_device(
            delivery_id=claimed.delivery_id,
            stage=claimed.stage,
            device_id=self.sending_device_id,
        )
        if cancellation.stopping():
            return _FlushOutcome(event_id=None)
        try:
            event_id = await self.send(claimed)
        except ReconcileDeliveryError as error:
            reason = str(error) if error.withheld else None
            if reason is not None:
                reason = await self.store.record_matrix_delivery_result(claimed, key=WITHHELD_RESULT_KEY, value=reason)
            return await self._reconcile_blocked_send(claimed, withheld_reason=reason)
        except PermanentDeliveryError as error:
            return await self._record_permanent_failure(claimed, error)
        return await self._acknowledge(claimed, event_id)

    async def _reconcile_blocked_send(self, claimed: MatrixDelivery, *, withheld_reason: str | None) -> _FlushOutcome:
        """Adopt a receipt without another PUT, even after an authorization denial."""
        try:
            already_delivered = await self._resolve_delivered_event(claimed)
        except Exception:
            # The denial (if any) is already durable. A failed read only defers settlement.
            logger.warning("matrix_delivery_reconciliation_deferred", delivery_id=claimed.delivery_id)
            return _FlushOutcome(event_id=None, retry_reason="retry_required")
        if already_delivered is not None:
            return await self._acknowledge(claimed, already_delivered)
        if withheld_reason is not None:
            return await self._record_permanent_failure(claimed, PermanentDeliveryError(withheld_reason))
        return _FlushOutcome(event_id=None, retry_reason="retry_required")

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
        needs_receipt = (
            self.observe_delivered is not None
            and claimed.needs_delivery_projections
            and claimed.reply_row is not None
            and claimed.reply_row.requires_memory_authorization
        )
        if needs_receipt and not isinstance((claimed.result or {}).get(MATRIX_RECEIPT_RESULT_KEY), str):
            # A failed projection GET must not turn a known acceptance back into a send.
            event_id = await self.store.record_matrix_delivery_result(
                claimed,
                key=MATRIX_RECEIPT_RESULT_KEY,
                value=event_id,
            )
        try:
            delivered_projections = await self._delivered_projections(claimed, event_id)
        except Exception:
            if not needs_receipt:
                raise
            # The outbox owns settlement from the receipt; the live run need not fail.
            logger.warning("matrix_delivery_projection_deferred", delivery_id=claimed.delivery_id)
            return _FlushOutcome(event_id=None, retry_reason="retry_required")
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

    async def _finish_flush(self, outcome: _FlushOutcome, cancellation: _DeliveryPass) -> str | None:
        """Run post-lock bookkeeping and return the visible event."""
        if outcome.reply_effects and self.run_reply_effects is not None:
            await self.run_reply_effects(outcome.reply_effects)
        cancellation.propagate()
        return outcome.event_id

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
        cancellation: _DeliveryPass,
    ) -> _FlushOutcome:
        """Flush one unacknowledged row in reply write order, without waiting for a busy lock."""
        reply_id = delivery.reply_id
        lock_key = delivery.delivery_id if reply_id is None else _reply_lock_key(reply_id)
        lock = self._delivery_lock(lock_key)
        if lock.locked():
            return _FlushOutcome(event_id=None, retry_reason="busy", skipped_busy=True)
        async with lock:
            if reply_id is not None:
                reason = await self._flush_reply_rows(
                    reply_id,
                    cancellation,
                    before_sequence=delivery.reply_sequence,
                    room_id=delivery.room_id,
                )
                if reason is not None:
                    return _FlushOutcome(event_id=None, retry_reason=reason)
            return await self._flush(
                delivery_id=delivery.delivery_id,
                stage=delivery.stage,
                cancellation=cancellation,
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
        cancellation = _DeliveryPass(self.process_shutdown_requested, for_recovery=True)
        recovered = 0
        busy_attempted_prompt_rooms: set[str] = set()
        unsent = cancellation.unsent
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
                    unsent=tuple(unsent.values()),
                    busy_attempted_prompt_rooms=frozenset(busy_attempted_prompt_rooms),
                )
            cursor = (batch[-1].created_at_ns, batch[-1].delivery_id, batch[-1].stage.value)
            for delivery in batch:
                key = (delivery.delivery_id, delivery.stage)
                if key in unsent:
                    continue
                if isinstance(delivery, UnreadableMatrixDelivery):
                    logger.error(
                        "matrix_delivery_row_unreadable",
                        delivery_id=delivery.delivery_id,
                        stage=delivery.stage.value,
                        room_id=delivery.room_id,
                        error=delivery.error,
                    )
                    unsent[key] = StuckDelivery("unreadable", *key, delivery.room_id)
                    continue
                try:
                    worker = self if worker_for is None else await worker_for(delivery.delivery_id)
                    outcome = await worker._recover_one(delivery, cancellation)
                    sent = await worker._finish_flush(outcome, cancellation)
                except Exception:
                    logger.exception(
                        "matrix_delivery_recovery_failed",
                        delivery_id=delivery.delivery_id,
                        stage=delivery.stage.value,
                        room_id=delivery.room_id,
                    )
                    # Left unacknowledged deliberately: a later recovery pass
                    # picks it up again, while this pass moves on to the rest.
                    unsent[key] = StuckDelivery("recovery_exception", *key, delivery.room_id)
                    continue
                if sent is not None:
                    recovered += 1
                elif (reason := outcome.retry_reason) is not None:
                    initial = (
                        unsent.get((delivery.delivery_id, DeliveryStage.INITIAL))
                        if reason == "blocked_by_initial" and delivery.reply_id is None
                        else None
                    )
                    reason = initial.reason if initial is not None else reason
                    unsent[key] = StuckDelivery(reason, *key, delivery.room_id)
                    if (
                        outcome.skipped_busy
                        and delivery.attempted
                        and (delivery.edits_event_id is not None or delivery.has_interactive_prompt)
                    ):
                        busy_attempted_prompt_rooms.add(delivery.room_id)


__all__ = [
    "MatrixDeliveryWorker",
    "PermanentDeliveryError",
    "ReconcileDeliveryError",
    "RecoveryOutcome",
    "RecoveryReason",
    "ReplyRowDelivery",
    "ReplyRowEnqueuer",
    "ResolveDelivered",
    "SendDelivery",
    "StuckDelivery",
]
