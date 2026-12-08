"""Crash doubles for event-journal writes and Matrix delivery acknowledgements."""

from collections.abc import (
    Mapping,
)
from dataclasses import dataclass
from typing import TYPE_CHECKING

from mindroom.event_journal.models import (
    DeliveryAcknowledgement,
    FinalAnswerEnqueue,
    MatrixDelivery,
    PermanentDeliveryFailure,
)
from mindroom.event_journal.projection import ProjectedEvent
from mindroom.event_journal.views import MatrixDeliveryView
from mindroom.reply_lifecycle import WriteStage as DeliveryStage

if TYPE_CHECKING:
    from mindroom.event_journal.backend import Backend, Operation


class CrashError(RuntimeError):
    """The process died here."""


@dataclass
class DiesAfterNextWriteCommit:
    """An event-journal backend whose process ends as its next write commits.

    The window a two-commit handoff opens is *between* commits, so a probe for
    it has to sit at the commit boundary. A wrapper one layer up can only stop
    between whole store calls, and would step straight over a store method that
    quietly runs two write transactions of its own -- passing while the very
    ordering it was written to forbid is back in production.
    """

    inner: "Backend"
    armed: bool = False
    # How many write transactions have committed through this view, so a test
    # can say which side of a commit something else happened on.
    commits: int = 0

    async def write[T](self, operation: "Operation[T]") -> T:
        """Commit one write transaction, then die if this was the armed one."""
        result = await self.inner.write(operation)
        self.commits += 1
        if self.armed:
            self.armed = False
            msg = "crashed the instant a write committed"
            raise CrashError(msg)
        return result

    async def read[T](self, operation: "Operation[T]") -> T:
        """Run one read transaction."""
        return await self.inner.read(operation)

    async def close(self) -> None:
        """Do nothing: the wrapped backend outlives this view of it."""


@dataclass
class DiesAfterAcknowledgement:
    """One principal's outbox, whose process ends as an outcome is recorded.

    Only useful for boundaries that are one store call and one write, which
    acknowledgement is. A crash between two writes inside a single store call
    is invisible from here, so probing for that needs
    ``DiesAfterNextWriteCommit`` instead.
    """

    inner: MatrixDeliveryView

    @property
    def principal_id(self) -> str:
        """Return the wrapped delivery principal."""
        return self.inner.principal_id

    async def membership_epoch(self, room_id: str) -> int:
        """Return the wrapped room membership epoch."""
        return await self.inner.membership_epoch(room_id)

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
        """Record delivery intent."""
        return await self.inner.enqueue_matrix_delivery(
            delivery_id=delivery_id,
            stage=stage,
            room_id=room_id,
            thread_id=thread_id,
            payload=payload,
            response_intent=response_intent,
            result=result,
            event_type=event_type,
            edits_event_id=edits_event_id,
            permanent_failure_reason=permanent_failure_reason,
        )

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
        """Record a FINAL answer and its handoff."""
        return await self.inner.enqueue_final_answer(
            delivery_id=delivery_id,
            room_id=room_id,
            thread_id=thread_id,
            payload=payload,
            response_intent=response_intent,
            turn_key=turn_key,
            result=result,
            event_type=event_type,
            edits_event_id=edits_event_id,
            permanent_failure_reason=permanent_failure_reason,
        )

    async def turn_membership_is_current(self, *, turn_id: str, room_id: str) -> bool:
        """Return whether a turn still speaks for the room's current membership."""
        return await self.inner.turn_membership_is_current(turn_id=turn_id, room_id=room_id)

    async def claim_matrix_delivery(
        self,
        *,
        delivery_id: str,
        stage: DeliveryStage,
        sending_device_id: str | None = None,
    ) -> MatrixDelivery | None:
        """Freeze one delivery before network I/O and return what to send."""
        return await self.inner.claim_matrix_delivery(
            delivery_id=delivery_id,
            stage=stage,
            sending_device_id=sending_device_id,
        )

    async def record_matrix_delivery_device(
        self,
        *,
        delivery_id: str,
        stage: DeliveryStage,
        device_id: str | None,
    ) -> None:
        """Record the device namespace this delivery is about to send under."""
        await self.inner.record_matrix_delivery_device(
            delivery_id=delivery_id,
            stage=stage,
            device_id=device_id,
        )

    async def load_matrix_delivery(self, *, delivery_id: str, stage: DeliveryStage) -> MatrixDelivery | None:
        """Return one delivery without claiming it."""
        return await self.inner.load_matrix_delivery(delivery_id=delivery_id, stage=stage)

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
        """Install a prepared payload before the wrapped store claims it."""
        return await self.inner.materialize_matrix_delivery(
            delivery_id=delivery_id,
            stage=stage,
            expected_response_intent=expected_response_intent,
            expected_result=expected_result,
            payload=payload,
            result=result,
            edits_event_id=edits_event_id,
        )

    async def record_permanent_matrix_delivery_failure(
        self,
        *,
        delivery_id: str,
        stage: DeliveryStage,
        reason: str,
        expected_response_intent: Mapping[str, object] | None = None,
    ) -> PermanentDeliveryFailure:
        """Stop retrying one definitively refused immutable payload, or report its ACK."""
        return await self.inner.record_permanent_matrix_delivery_failure(
            delivery_id=delivery_id,
            stage=stage,
            reason=reason,
            expected_response_intent=expected_response_intent,
        )

    async def retire_unattempted_intent(self, delivery: MatrixDelivery) -> bool:
        """Retire a stale intent unless materialized by the wrapped store."""
        return await self.inner.retire_unattempted_intent(delivery)

    async def retire_matrix_delivery(
        self,
        *,
        delivery_id: str,
        stage: DeliveryStage,
        room_id: str,
        membership_epoch: int,
    ) -> str | None:
        """Retain an obsolete delivery as an identity tombstone."""
        return await self.inner.retire_matrix_delivery(
            delivery_id=delivery_id,
            stage=stage,
            room_id=room_id,
            membership_epoch=membership_epoch,
        )

    async def acknowledge_matrix_delivery(
        self,
        *,
        delivery_id: str,
        stage: DeliveryStage,
        event_id: str,
        delivered_projections: tuple[ProjectedEvent, ...],
        terminal_response_event_id: str | None = None,
    ) -> DeliveryAcknowledgement:
        """Record the Matrix outcome, then die before anything else can run."""
        await self.inner.acknowledge_matrix_delivery(
            delivery_id=delivery_id,
            stage=stage,
            event_id=event_id,
            delivered_projections=delivered_projections,
            terminal_response_event_id=terminal_response_event_id,
        )
        msg = "crashed the instant the outcome was recorded"
        raise CrashError(msg)

    async def unacknowledged_matrix_deliveries(
        self,
        *,
        event_type: str = "m.room.message",
        limit: int = 256,
        after: tuple[int, str, str] | None = None,
    ) -> tuple[MatrixDelivery, ...]:
        """Return deliveries whose Matrix outcome is unknown, oldest first."""
        return await self.inner.unacknowledged_matrix_deliveries(
            event_type=event_type,
            limit=limit,
            after=after,
        )
