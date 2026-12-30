"""Convert trusted nio batches and commit application effects before acknowledgement."""

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import replace
from typing import Literal, Protocol

import nio
from nio.durable import RecordKind, SyncBatch, SyncRecord

from mindroom.dispatch_source import (
    SILENT_SCHEDULE_SOURCE_KIND,
    scheduled_task_id_from_content,
    source_kind_from_content,
)
from mindroom.event_journal import journal, models
from mindroom.event_journal.views import IngestionBatchAdmissionView
from mindroom.matrix.journal_ingress import ingestion_timeline_views
from mindroom.matrix.room_membership import invalidate_membership_lookups
from mindroom.matrix.transport_progress import is_transport_progress_source
from mindroom.router.route_event import parse_route_payload

__all__ = ["run_ingestion_pump"]

# The longest a batch that admits nothing new may wait to wake the dispatcher,
# counted from the last wake, so a busy agent scans at most this often for such
# batches. Another agent's write can make this agent's pending work runnable
# without waking it: an account that leaves a room fails the paused approvals its cards held.
_RECHECK_SECONDS = 20.0


class _OwnedIngestionSession(Protocol):
    """Public durable session operations needed by the application pump."""

    async def next_batch(self) -> SyncBatch | None: ...
    async def ack(self, batch: SyncBatch) -> None: ...
    async def dispatch(self, record: SyncRecord, *, event: object | None = None) -> None: ...


type _BeforeAdmission = Callable[[models.IngestionRecordAdmission, nio.TimelineEventProvenance | None], None]
type _AfterAdmission = Callable[
    [models.IngestionRecordAdmission, models.AdmissionFacts, nio.TimelineEventProvenance | None],
    Awaitable[None],
]


type _ObserveResponse = Callable[[models.InboundEvent], models.ResponseRole | None]


def _observe_response(
    record: models.IngestionRecordAdmission,
    account_id: str,
    sender_is_managed: Callable[[str], bool],
    observe: _ObserveResponse | None,
) -> models.IngestionRecordAdmission:
    event = record.event
    if (
        event is None
        or event.event_class is not models.EventClass.ACTIONABLE
        or event.kind
        not in {
            models.EventKind.MESSAGE,
            models.EventKind.MEDIA,
            models.EventKind.SCHEDULE_TRIGGER,
            models.EventKind.ROUTE,
        }
    ):
        return record
    content = event.source.get("content")
    if not isinstance(content, dict):
        return record
    routed = event.kind is models.EventKind.ROUTE
    work_key = scheduled_task_id_from_content(content, routed=routed)
    if (
        work_key is None
        or not sender_is_managed(event.sender)
        or (
            not routed
            and (event.kind is models.EventKind.SCHEDULE_TRIGGER)
            != (source_kind_from_content(content) == SILENT_SCHEDULE_SOURCE_KIND)
        )
    ):
        return record
    if routed:
        try:
            route = parse_route_payload(content)
        except (TypeError, ValueError):
            return record  # Dispatch still runs its normal handling of invalid routes.
        if route.owner_id != account_id:
            return record
        role = models.ResponseRole.ROUTED
    else:
        role = observe(event) if observe is not None else None
    return replace(record, event=replace(event, work_key=work_key, response_role=role))


def _record_admission(
    record: SyncRecord,
    account_id: str,
    sender_is_managed: Callable[[str], bool],
) -> models.IngestionRecordAdmission:
    admission = _record_disposition(record, account_id, sender_is_managed)
    membership = record.membership
    if membership is None:
        if record.kind is RecordKind.ROOM_LIFECYCLE:
            message = "Missing own-membership transition"
            raise models.IngestionBatchValidationError(message)
        return admission
    return replace(
        admission,
        source=models.DepartureSource(membership.source),
        room_id=record.room_id,
        previous_membership=membership.previous,
        membership=membership.current,
        previous_membership_epoch=membership.previous_epoch,
        membership_epoch=membership.current_epoch,
    )


def _record_disposition(
    record: SyncRecord,
    account_id: str,
    sender_is_managed: Callable[[str], bool],
) -> models.IngestionRecordAdmission:
    if record.kind is RecordKind.ROOM_LIFECYCLE:
        return models.IngestionRecordAdmission(models.IngestionRecordDisposition.ROOM_LIFECYCLE)
    if record.kind is RecordKind.LOSS:
        return models.IngestionRecordAdmission(models.IngestionRecordDisposition.HISTORY_LOSS, room_id=record.room_id)
    if record.kind is RecordKind.ROOM_HISTORY:
        return models.IngestionRecordAdmission(models.IngestionRecordDisposition.ROOM_HISTORY, room_id=record.room_id)
    member_snapshot = record.kind is RecordKind.STATE and record.source.get("type") == "m.room.member"
    if record.kind is RecordKind.TIMELINE or member_snapshot:
        source = record.clear if record.clear is not None else record.source
        if not is_transport_progress_source(source, self_sender=account_id):
            # State snapshots only seed baselines; they never authorize callbacks.
            provenance = nio.TimelineEventProvenance.HISTORY if member_snapshot else record.provenance
            if record.room_id is None or provenance is None:
                message = "Timeline observation lacks room or provenance"
                raise models.IngestionBatchValidationError(message)
            views = ingestion_timeline_views(
                room_id=record.room_id,
                source=source,
                provenance=provenance,
                sender_is_managed=sender_is_managed,
                security_metadata=(
                    {
                        "decrypted": True,
                        "verified": record.crypto.verified,
                        "sender_key": record.crypto.sender_key,
                        "session_id": record.crypto.session_id,
                    }
                    if record.clear is not None and record.crypto is not None
                    else None
                ),
            )
            if views is not None:
                event, projected = views
                return models.IngestionRecordAdmission(
                    models.IngestionRecordDisposition.SEMANTIC_EVENT,
                    event=event,
                    projected=projected,
                )
    return models.IngestionRecordAdmission(models.IngestionRecordDisposition.COMPATIBILITY_ONLY)


def _validate_ingestion_batch(
    batch: SyncBatch,
    *,
    account_id: str,
    sender_is_managed: Callable[[str], bool] = lambda _sender: False,
) -> models.IngestionBatchAdmission:
    """Convert the owned stream's typed observations into ordered application effects."""
    admission = models.IngestionBatchAdmission(
        batch.stream_id,
        batch.sequence,
        tuple(_record_admission(record, account_id, sender_is_managed) for record in batch.records),
    )
    journal.validate_ingestion_batch_admission(admission)
    return admission


async def _consume_one_ingestion_batch(
    session: _OwnedIngestionSession,
    admission: IngestionBatchAdmissionView,
    *,
    account_id: str,
    before_admission: _BeforeAdmission | None = None,
    after_admission: _AfterAdmission | None = None,
    after_sync: Callable[[bool], Awaitable[None]] | None = None,
    on_decryption_failure: Callable[[SyncRecord], None] | None = None,
    on_timeline_record: Callable[[SyncRecord], None] | None = None,
    sender_is_managed: Callable[[str], bool] = lambda _sender: False,
    observe_response: _ObserveResponse | None = None,
    allow_unresolved_prompt_delivery: bool | frozenset[str] = False,
) -> models.AdmissionFacts | None:
    """Commit the whole batch, run ordered hooks and callbacks, then acknowledge."""
    batch = await session.next_batch()
    if batch is None:
        return None
    converted = _validate_ingestion_batch(
        batch,
        account_id=account_id,
        sender_is_managed=sender_is_managed,
    )
    invalidate_membership_lookups(batch.records, account_id=account_id)
    if before_admission is not None:
        for record, converted_record in zip(batch.records, converted.records, strict=True):
            before_admission(converted_record, record.provenance)
    result = await admission.admit_ingestion_batch(
        replace(
            converted,
            records=tuple(
                _observe_response(record, account_id, sender_is_managed, observe_response)
                for record in converted.records
            ),
        ),
        allow_unresolved_prompt_delivery=allow_unresolved_prompt_delivery,
    )
    for record, converted_record, facts in zip(batch.records, converted.records, result.record_facts, strict=True):
        if after_admission is not None:
            await after_admission(converted_record, facts, record.provenance)
        if (
            record.kind is RecordKind.TIMELINE
            and record.clear is None
            and record.source.get("type") == "m.room.encrypted"
        ):
            if on_decryption_failure is not None:
                on_decryption_failure(record)
            continue
        if converted_record.disposition is models.IngestionRecordDisposition.COMPATIBILITY_ONLY:
            await _dispatch_auxiliary_record(session, record, account_id)
        _notify_timeline_record(on_timeline_record, record, facts)
    if batch.completes_sync and after_sync is not None:
        await after_sync(result.receipt_new)
    await session.ack(batch)
    return result


def _notify_timeline_record(
    on_timeline_record: Callable[[SyncRecord], None] | None,
    record: SyncRecord,
    facts: models.AdmissionFacts,
) -> None:
    if (
        on_timeline_record is not None
        and facts.receipt_new
        and record.kind is RecordKind.TIMELINE
        and record.provenance is not nio.TimelineEventProvenance.HISTORY
        and record.room_id is not None
    ):
        on_timeline_record(record)


async def _dispatch_auxiliary_record(
    session: _OwnedIngestionSession,
    record: SyncRecord,
    account_id: str,
) -> None:
    """Dispatch auxiliary callbacks at least once, filtering transport-only edits."""
    if record.kind is RecordKind.TIMELINE and is_transport_progress_source(
        record.clear if record.clear is not None else record.source,
        self_sender=account_id,
    ):
        return
    await session.dispatch(record)


async def run_ingestion_pump(
    session: _OwnedIngestionSession,
    admission: IngestionBatchAdmissionView,
    *,
    account_id: str,
    wait_for_work: Callable[[], Awaitable[None]],
    wake_semantic_dispatch: Callable[[], None],
    wait_for_delivery_projection: Callable[[str | None], Awaitable[bool | None]] | None = None,
    before_admission: _BeforeAdmission | None = None,
    after_admission: _AfterAdmission | None = None,
    after_sync: Callable[[bool], Awaitable[None]] | None = None,
    after_ack: Callable[[], None] | None = None,
    on_decryption_failure: Callable[[SyncRecord], None] | None = None,
    on_timeline_record: Callable[[SyncRecord], None] | None = None,
    sender_is_managed: Callable[[str], bool] = lambda _sender: False,
    observe_response: _ObserveResponse | None = None,
) -> None:
    """Drain batches, giving blocked input one delivery projection pass before admitting it."""
    loop = asyncio.get_running_loop()
    last_wake = loop.time()
    recheck: asyncio.TimerHandle | None = None

    def wake_now() -> None:
        nonlocal last_wake, recheck
        if recheck is not None:
            recheck.cancel()
        last_wake, recheck = loop.time(), None
        wake_semantic_dispatch()

    bypass_rooms: Literal[True] | frozenset[str] = frozenset()
    while True:
        await asyncio.sleep(0)
        try:
            facts = await _consume_one_ingestion_batch(
                session,
                admission,
                account_id=account_id,
                before_admission=before_admission,
                after_admission=after_admission,
                after_sync=after_sync,
                on_decryption_failure=on_decryption_failure,
                on_timeline_record=on_timeline_record,
                sender_is_managed=sender_is_managed,
                observe_response=observe_response,
                allow_unresolved_prompt_delivery=bypass_rooms,
            )
        except models.DeliveryProjectionPendingError as error:
            room_id = error.room_id
            if wait_for_delivery_projection is None or bypass_rooms is True or room_id in bypass_rooms:
                raise
            progressed = await wait_for_delivery_projection(room_id)
            # A replay can still be blocked behind a live prompt in a different room of the same batch.
            granted = True if room_id is None else bypass_rooms | {room_id}
            bypass_rooms = granted if progressed is not False else bypass_rooms
            continue
        bypass_rooms = frozenset()
        if facts is None:
            await wait_for_work()
        else:
            # A new actionable event wakes the dispatcher now, and so does a
            # replay, which may be acknowledging work committed before the prior
            # pump could notify it. Any other batch (the bot's own streaming
            # edits, a sync with nothing in its timeline, a redelivered event)
            # schedules the recheck. One left behind when the pump stops costs a
            # spare wake at most, which a stopped dispatcher ignores.
            if facts.semantic_event_new or not facts.receipt_new:
                wake_now()
            elif recheck is None:
                recheck = loop.call_at(last_wake + _RECHECK_SECONDS, wake_now)
            if after_ack is not None:
                after_ack()
