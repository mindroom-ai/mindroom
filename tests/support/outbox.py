"""In-memory Matrix outbox for tests that do not open a journal."""

from collections.abc import (
    Mapping,
)
from dataclasses import replace
from typing import cast

from mindroom.event_journal.models import (
    DeliveryAcknowledgement,
    FinalAnswerEnqueue,
    MatrixDelivery,
    PermanentDeliveryFailure,
)
from mindroom.event_journal.outbox import matrix_delivery_payload
from mindroom.event_journal.projection import ProjectedEvent
from mindroom.event_journal.views import MatrixDeliveryView
from mindroom.reply_lifecycle import WriteStage as DeliveryStage


class _NoReplyRecords:
    """Reply records of an outbox that never writes a reply row."""

    async def with_pending_work(self) -> tuple[object, ...]:
        return ()

    async def for_event(self, _event_id: str) -> None:
        return None

    async def for_sources(self, _event_ids: tuple[str, ...]) -> None:
        return None

    async def load(self, _reply_id: str) -> None:
        return None


class FakeOutbox:
    """An in-memory outbox with the real claim-before-send semantics.

    A plain mock would let a test pass while the delivery never went through
    the outbox at all. This keeps the two rules that matter: a claimed row's
    payload is frozen, and an acknowledged row replays its recorded event ID
    instead of sending again.
    """

    def __init__(self) -> None:
        self.rows: dict[tuple[str, str], MatrixDelivery] = {}
        self.acknowledged_projections: list[tuple[ProjectedEvent, ...]] = []
        # Turns whose membership has ended, as the journal would report it.
        self.ended_membership_turn_ids: set[str] = set()
        # The journal sources each FINAL enqueue handed over, in order.
        self.handed_over: list[tuple[str, ...]] = []
        self.room_membership_epochs: dict[str, int] = {}

    @property
    def principal_id(self) -> str:
        """Return the principal this in-memory delivery store represents."""
        return "agent@alice"

    @property
    def replies(self) -> _NoReplyRecords:
        """Return the reply records this outbox never writes."""
        return _NoReplyRecords()

    async def membership_epoch(self, room_id: str) -> int:
        """Return the fake room's current membership epoch."""
        return self.room_membership_epochs.get(room_id, 0)

    async def turn_membership_is_current(self, *, turn_id: str, room_id: str) -> bool:
        """Return whether a turn still speaks for the room's current membership."""
        del room_id
        return turn_id not in self.ended_membership_turn_ids

    async def enqueue_matrix_delivery(
        self,
        *,
        delivery_id: str,
        stage: DeliveryStage,
        room_id: str,
        thread_id: str | None,
        payload: Mapping[str, object] | None = None,
        response_intent: Mapping[str, object] | None = None,
        result: Mapping[str, object] | None = None,
        event_type: str = "m.room.message",
        edits_event_id: str | None = None,
        permanent_failure_reason: str | None = None,
    ) -> str | None:
        """Record intent, leaving an already-attempted row's payload alone.

        An unattempted row is rewritten, exactly as the real `ON CONFLICT DO
        UPDATE ... WHERE attempted = 0` does. Refusing that too would make this
        double stricter than production and hide a same-turn re-enqueue -- a
        continuation replacing the answer it has not sent yet -- behind a stale
        payload no real deployment would serve.

        An attempted row is exempt from the membership check for the same
        reason production exempts it: its outcome is unknown, so the retry has
        to go out under the frozen transaction rather than strand whatever it
        may already have made visible.

        """
        if (payload is None) == (response_intent is None):
            msg = "A Matrix delivery requires exactly one of payload or response_intent"
            raise ValueError(msg)
        frozen = None if payload is None else matrix_delivery_payload(self.principal_id, delivery_id, stage, payload)
        membership_epoch = await self.membership_epoch(room_id)
        existing_owner = next(
            (
                delivery
                for (existing_delivery_id, _stage), delivery in self.rows.items()
                if existing_delivery_id == delivery_id
            ),
            None,
        )
        if existing_owner is not None and (
            existing_owner.retired
            or existing_owner.room_id != room_id
            or existing_owner.membership_epoch != membership_epoch
        ):
            return None
        key = (delivery_id, stage.value)
        existing = self.rows.get(key)
        if existing is not None:
            if existing.attempted or existing.permanently_failed:
                return existing.transaction_id
            self.rows[key] = replace(
                existing,
                room_id=room_id,
                thread_id=thread_id,
                payload=frozen,
                response_intent=response_intent,
                result=dict(result) if result is not None else None,
                event_type=event_type,
                edits_event_id=edits_event_id,
                permanent_failure_reason=permanent_failure_reason,
            )
            return existing.transaction_id
        if delivery_id in self.ended_membership_turn_ids:
            return None
        transaction_id = f"tx-{delivery_id}-{stage.value}"
        self.rows[key] = MatrixDelivery(
            delivery_id=delivery_id,
            stage=stage,
            event_type=event_type,
            room_id=room_id,
            membership_epoch=membership_epoch,
            thread_id=thread_id,
            transaction_id=transaction_id,
            payload=frozen,
            response_intent=response_intent,
            result=dict(result) if result is not None else None,
            edits_event_id=edits_event_id,
            acknowledged_event_id=None,
            created_at_ns=len(self.rows),
            permanent_failure_reason=permanent_failure_reason,
        )
        return transaction_id

    async def claim_matrix_delivery(
        self,
        *,
        delivery_id: str,
        stage: DeliveryStage,
        sending_device_id: str | None = None,
    ) -> MatrixDelivery | None:
        """Freeze one delivery before any network call, returning its prior state.

        The prior attempted state comes back while the first device intent is
        committed atomically, exactly as the real outbox does.
        """
        key = (delivery_id, stage.value)
        row = self.rows.get(key)
        if row is None or row.retired or row.permanently_failed:
            return None
        final = self.rows.get((delivery_id, DeliveryStage.FINAL.value))
        if stage is DeliveryStage.INITIAL and not row.attempted and final is not None and not final.edit_target_pending:
            del self.rows[key]
            return None
        if row.payload is None:
            return None
        initial = self.rows.get((delivery_id, DeliveryStage.INITIAL.value))
        if (
            stage is DeliveryStage.FINAL
            and row.edits_event_id is None
            and initial is not None
            and initial.attempted
            and initial.acknowledged_event_id is None
        ):
            return None
        claimed = replace(
            row,
            attempted=True,
            sending_device_id=sending_device_id if not row.attempted else row.sending_device_id,
        )
        self.rows[key] = claimed
        return replace(claimed, attempted=row.attempted)

    async def record_matrix_delivery_device(
        self,
        *,
        delivery_id: str,
        stage: DeliveryStage,
        device_id: str | None,
    ) -> None:
        """Record the device namespace this delivery is about to send under."""
        key = (delivery_id, stage.value)
        if key in self.rows:
            self.rows[key] = replace(self.rows[key], sending_device_id=device_id)

    async def load_matrix_delivery(self, *, delivery_id: str, stage: DeliveryStage) -> MatrixDelivery | None:
        """Return one delivery without claiming it."""
        return self.rows.get((delivery_id, stage.value))

    async def materialize_matrix_delivery(
        self,
        *,
        delivery_id: str,
        stage: DeliveryStage,
        expected_response_intent: Mapping[str, object],
        expected_result: Mapping[str, object] | None,
        payload: Mapping[str, object],
        result: Mapping[str, object] | None,
        edits_event_id: str | None = None,
    ) -> bool:
        """Install a payload only for the exact pending intent."""
        key = (delivery_id, stage.value)
        row = self.rows.get(key)
        if (
            row is None
            or row.attempted
            or row.resolved
            or row.payload is not None
            or row.response_intent != expected_response_intent
            or row.result != expected_result
            or (row.edit_target_pending and edits_event_id is None)
        ):
            return False
        self.rows[key] = replace(
            row,
            payload=matrix_delivery_payload(self.principal_id, delivery_id, stage, payload),
            result=result,
            response_intent=None,
            edits_event_id=edits_event_id or row.edits_event_id,
            edit_target_pending=False,
        )
        return True

    async def record_permanent_matrix_delivery_failure(
        self,
        *,
        delivery_id: str,
        stage: DeliveryStage,
        reason: str,
        expected_response_intent: Mapping[str, object] | None = None,
    ) -> PermanentDeliveryFailure:
        """Stop retrying one definitively refused immutable payload, or report its ACK."""
        if not reason:
            msg = "A permanent Matrix delivery failure requires a reason"
            raise ValueError(msg)
        key = (delivery_id, stage.value)
        row = self.rows.get(key)
        if row is None or row.acknowledged_event_id is not None:
            return PermanentDeliveryFailure(acknowledged_event_id=None if row is None else row.acknowledged_event_id)
        if not row.resolved and (
            expected_response_intent is None
            or (not row.attempted and row.payload is None and row.response_intent == expected_response_intent)
        ):
            self.rows[key] = replace(row, permanent_failure_reason=reason)
        return PermanentDeliveryFailure()

    async def retire_unattempted_intent(self, delivery: MatrixDelivery) -> bool:
        """Retire a stale intent that is still unmaterialized."""
        key = (delivery.delivery_id, delivery.stage.value)
        row = self.rows.get(key)
        if row is None or row.resolved or row.payload is not None or row.membership_epoch != delivery.membership_epoch:
            return False
        self.rows[key] = replace(row, retired=True)
        return True

    async def retire_matrix_delivery(
        self,
        *,
        delivery_id: str,
        stage: DeliveryStage,
        room_id: str,
        membership_epoch: int,
    ) -> str | None:
        """Retain one obsolete row as an in-memory identity tombstone."""
        key = (delivery_id, stage.value)
        row = self.rows.get(key)
        if row is None:
            return None
        assert (row.room_id, row.membership_epoch) == (room_id, membership_epoch)
        if row.acknowledged_event_id is not None:
            return row.acknowledged_event_id
        self.rows[key] = replace(row, retired=True)
        return None

    async def enqueue_final_answer(
        self,
        *,
        delivery_id: str,
        room_id: str,
        thread_id: str | None,
        payload: Mapping[str, object] | None = None,
        response_intent: Mapping[str, object] | None = None,
        turn_key: str | None,
        result: Mapping[str, object] | None = None,
        event_type: str = "m.room.message",
        edits_event_id: str | None = None,
        permanent_failure_reason: str | None = None,
    ) -> FinalAnswerEnqueue | None:
        """Record a FINAL answer and hand over its delivery's own source.

        There is no turn store here to bind, so only the delivery id is handed
        over and kept, because the handoff is a durable effect of this call in
        production and a double that swallowed it would let a lost handoff pass
        unnoticed; what a bound turn settles is pinned against the real backends.
        """
        del turn_key
        transaction_id = await self.enqueue_matrix_delivery(
            delivery_id=delivery_id,
            stage=DeliveryStage.FINAL,
            room_id=room_id,
            thread_id=thread_id,
            payload=payload,
            response_intent=response_intent,
            result=result,
            event_type=event_type,
            edits_event_id=edits_event_id,
            permanent_failure_reason=permanent_failure_reason,
        )
        if transaction_id is None:
            return None
        self.handed_over.append((delivery_id,))
        return FinalAnswerEnqueue(transaction_id=transaction_id, settled_event_ids=(delivery_id,))

    async def acknowledge_matrix_delivery(
        self,
        *,
        delivery_id: str,
        stage: DeliveryStage,
        event_id: str,
        delivered_projections: tuple[ProjectedEvent, ...],
        terminal_response_event_id: str | None = None,  # noqa: ARG002 - this fake keeps no turns
    ) -> DeliveryAcknowledgement:
        """Record the Matrix event one claimed delivery produced."""
        key = (delivery_id, stage.value)
        already = self.rows[key].acknowledged_event_id
        if already is not None:
            # First-writer-wins, like the real store: a loser is told the event
            # the row already names rather than its own, and told it bound
            # nothing -- which stays true even when the two events are equal.
            return DeliveryAcknowledgement(settled_event_id=already)
        self.rows[key] = replace(
            self.rows[key],
            acknowledged_event_id=event_id,
            permanent_failure_reason=None,
        )
        self.acknowledged_projections.append(delivered_projections)
        return DeliveryAcknowledgement(settled_event_id=event_id)

    async def unacknowledged_matrix_deliveries(
        self,
        *,
        event_type: str = "m.room.message",
        limit: int = 256,
        after: tuple[int, str, str] | None = None,
    ) -> tuple[MatrixDelivery, ...]:
        """Return deliveries whose Matrix outcome is unknown, oldest first.

        The cursor is honoured, because recovery relies on it to make
        progress: a row it visits but does not acknowledge -- a failure, or a
        placeholder its answer overtook -- must not come back on the next
        page, or the scan never ends.
        """
        pending = sorted(
            (
                row
                for row in self.rows.values()
                if (
                    row.event_type == event_type
                    and row.acknowledged_event_id is None
                    and not row.retired
                    and not row.permanently_failed
                )
            ),
            key=lambda row: (row.created_at_ns, row.delivery_id, row.stage.value),
        )
        if after is not None:
            pending = [row for row in pending if (row.created_at_ns, row.delivery_id, row.stage.value) > after]
        return tuple(pending[:limit])


def make_outbox_mock() -> MatrixDeliveryView:
    """Return an outbox a delivery test can actually send through."""
    return cast("MatrixDeliveryView", FakeOutbox())


def ignore_final_delivery_handoff(_event_ids: tuple[str, ...]) -> None:
    """Drop the outbox-enqueue journal handoff, for tests that are not about it.

    Named so a reader can see that the handoff was deliberately stubbed here,
    not forgotten. Tests that care what the handoff settles use a real journal
    store instead.
    """


async def ignore_delivered_projection(
    _delivery: MatrixDelivery,
    _event_id: str,
) -> tuple[ProjectedEvent, ...]:
    """Return no projection for outbox-only tests."""
    return ()
