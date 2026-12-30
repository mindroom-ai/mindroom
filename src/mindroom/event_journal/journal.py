"""Durable admission, membership fencing, and recovery of inbound Matrix events.

Admission is the boundary that makes the no-loss guarantee real: nio is told an
event was accepted only after this transaction commits, so a crash before the
commit leaves the event for redelivery rather than losing it.
"""

from __future__ import annotations

import json
import time
from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, cast
from uuid import UUID

from mindroom.constants import ROUTER_AGENT_NAME
from mindroom.event_journal.history_recovery import (
    HistoryRecoveryOutcome,
    HistoryRecoveryState,
    RoomHistoryRecovery,
)
from mindroom.matrix_identifiers import storable_matrix_id
from mindroom.reply_lifecycle import WriteStage as DeliveryStage

from . import (
    approval_cards,
    approval_continuations,
    approval_decisions,
    interactive_questions,
    journal_rows,
    membership_hooks,
    outbox,
    reads,
    replies,
    reply_messages,
    turn_rows,
)
from .identity import agent_of_principal, decode_thread_id, encode_thread_id
from .membership_state import claim_active_membership_epoch as claim_active
from .membership_state import claim_membership_epoch, current_membership_epoch, projection_generation
from .models import (
    TURN_BACKED_KINDS,
    WORKFLOW_CONTROL_FOLLOW_UP_ID_PREFIX,
    AdmissionFacts,
    AdmissionResult,
    DeliveryProjectionPendingError,
    DepartureSource,
    EventClass,
    EventKind,
    InboundEvent,
    IngestionBatchAdmission,
    IngestionBatchIntegrityError,
    IngestionBatchSequenceError,
    IngestionBatchValidationError,
    IngestionConsumerBindingError,
    IngestionRecordAdmission,
    IngestionRecordDisposition,
    RoomMembershipPosition,
    SemanticConsumer,
)
from .projection import ProjectedEvent, project, scrub_redacted_projection
from .schema import PENDING_STATE, SETTLED_STATE

if TYPE_CHECKING:
    from .backend import Row, Transaction

__all__ = [
    "admit_ingestion_batch",
    "admit_snapshotting_source",
    "ingestion_membership_position",
    "install_hydration_chunk",
    "install_room_history_recovery_chunk",
    "read_generation",
    "redact_for_agent",
    "room_history_recovery",
    "settle_room_history_recovery",
    "settle_turn_sources",
    "store_generation",
    "unfinished_room_history_recovery_principals",
    "validate_ingestion_batch_admission",
]

# Successful repair is hidden from callers but retained as the revision carrier,
# so a later gap cannot reuse the identity of an old in-flight walk.
_REPAIRED_RECOVERY_STATE = "repaired"
_MATRIX_MEMBERSHIPS = frozenset({"ban", "invite", "join", "knock", "leave"})


def validate_ingestion_batch_admission(admission: IngestionBatchAdmission) -> None:
    """Check sequence and application effects at the journal boundary."""
    if (
        not isinstance(admission, IngestionBatchAdmission)
        or not isinstance(admission.stream_id, UUID)
        or type(admission.sequence) is not int
        or not 1 <= admission.sequence <= 2**63 - 2
    ):
        message = "Invalid batch sequence or stream"
        raise IngestionBatchValidationError(message)
    for record in admission.records:
        _validate_ingestion_record(record)


def _validate_ingestion_record(item: IngestionRecordAdmission) -> None:
    invalid = IngestionBatchValidationError("Invalid ingestion record admission")

    def require(condition: object) -> None:
        if not condition:
            raise invalid

    require(isinstance(item, IngestionRecordAdmission))
    require(type(item.disposition) is IngestionRecordDisposition)
    _validate_membership_effect(item)
    effect = item.disposition
    room_id = item.room_id
    e = item.event
    p = item.projected
    if effect is not IngestionRecordDisposition.SEMANTIC_EVENT:
        require(e is None and p is None)
        if effect in {IngestionRecordDisposition.HISTORY_LOSS, IngestionRecordDisposition.ROOM_HISTORY}:
            require(storable_matrix_id(room_id) is not None)
            require(effect is not IngestionRecordDisposition.ROOM_HISTORY or item.membership is None)
        elif effect is IngestionRecordDisposition.ROOM_LIFECYCLE:
            require(item.membership is not None)
        elif item.membership is None:
            require(room_id is None)
        return
    if item.membership is None:
        require(room_id is None)
    require(type(e) is InboundEvent)
    event = cast("InboundEvent", e)
    require(room_id is None or room_id == event.room_id)
    require(all(storable_matrix_id(v) is not None for v in (event.event_id, event.room_id, event.sender)))
    require(event.thread_id is None or storable_matrix_id(event.thread_id) is not None)
    require(type(event.kind) is EventKind and type(event.event_class) is EventClass)
    require(type(event.origin_server_ts) is int and isinstance(event.source, Mapping))
    if event.kind is EventKind.OPAQUE_HISTORY:
        require(event.event_class is EventClass.CONTEXT_ONLY and p is None)
    if p is None:
        return
    require(type(p) is ProjectedEvent and isinstance(p.content, Mapping))
    projected = p
    require(all(type(v) is str for v in (projected.event_id, projected.room_id, projected.sender)))
    require(type(projected.thread_id) is type(event.thread_id) and type(projected.origin_server_ts) is int)
    require(projected.event_id == event.event_id and projected.room_id == event.room_id)
    require(projected.thread_id == event.thread_id and projected.sender == event.sender)
    require(projected.origin_server_ts == event.origin_server_ts)
    redacts = projected.redacts_event_id
    require(redacts is None or storable_matrix_id(redacts) is not None)


def _validate_membership_effect(item: IngestionRecordAdmission) -> None:
    """Validate own membership independently of the event's disposition."""
    invalid = IngestionBatchValidationError("Invalid own-membership effect")
    if item.membership is None:
        if any(
            value is not None
            for value in (
                item.source,
                item.previous_membership,
                item.previous_membership_epoch,
                item.membership_epoch,
            )
        ):
            raise invalid
        return
    if (
        type(item.source) is not DepartureSource
        or storable_matrix_id(item.room_id) is None
        or item.membership not in _MATRIX_MEMBERSHIPS
        or type(item.previous_membership_epoch) is not int
        or type(item.membership_epoch) is not int
        or item.previous_membership_epoch < 0
    ):
        raise invalid
    if item.previous_membership is None:
        if (
            item.source is not DepartureSource.REPORTED
            or item.previous_membership_epoch != 0
            or item.membership_epoch != 0
        ):
            raise invalid
    elif (
        item.previous_membership not in _MATRIX_MEMBERSHIPS
        # A local command can confirm an unobserved room's initial leave/0
        # position through HTTP even though it does not advance producer epoch.
        or (item.previous_membership == item.membership and item.source is not DepartureSource.LOCAL)
        or item.membership_epoch
        != item.previous_membership_epoch + int(item.previous_membership == "join" and item.membership != "join")
    ):
        raise invalid


def _require_matching_semantic_event(
    transaction: Transaction,
    principal_id: str,
    event: InboundEvent,
) -> Row:
    row = transaction.fetchone(
        """
        SELECT receipt_order, room_id, thread_id, kind, sender, origin_server_ts
        FROM journal_events
        WHERE principal_id = ? AND event_id = ?
        """,
        (principal_id, event.event_id),
    )
    if row is None:
        raise IngestionBatchIntegrityError
    envelope = tuple(row[column] for column in ("room_id", "sender", "origin_server_ts"))
    if tuple(map(type, envelope)) != (str, str, int) or envelope != (
        event.room_id,
        event.sender,
        event.origin_server_ts,
    ):
        raise IngestionBatchIntegrityError
    # An opaque history marker identifies an envelope, whose encrypted kind
    # and thread are unknown. It never owns a callback or becomes actionable.
    # A redacted membership event still arrives, without any thread relation.
    if EventKind.OPAQUE_HISTORY not in (row["kind"], event.kind) and (
        row["kind"] != event.kind.value
        or (event.kind is not EventKind.ROOM_LIFECYCLE and decode_thread_id(row["thread_id"]) != event.thread_id)
    ):
        raise IngestionBatchIntegrityError
    return row


def _admit_suppressed_semantic_identity(
    transaction: Transaction,
    principal_id: str,
    event: InboundEvent,
) -> None:
    """Retain a settled identity for turn work fenced out of this tenure."""
    result = _admit(
        transaction,
        principal_id,
        replace(event, event_class=EventClass.CONTEXT_ONLY),
        None,
    )
    if result is AdmissionResult.DUPLICATE:
        _require_matching_semantic_event(transaction, principal_id, event)


def _apply_semantic_ingestion_disposition(
    transaction: Transaction,
    principal_id: str,
    event: InboundEvent,
    projected: ProjectedEvent | None,
    *,
    projected_redactions: list[str],
) -> bool:
    """Admit or deduplicate one semantic event under the locked tenure."""
    state = _claim_membership_state(transaction, principal_id, event.room_id)
    if event.kind in TURN_BACKED_KINDS and state.departure_fenced:
        _admit_suppressed_semantic_identity(transaction, principal_id, event)
        return False
    semantic_result = _admit(transaction, principal_id, event, projected, projected_redactions=projected_redactions)
    if semantic_result is AdmissionResult.DUPLICATE:
        retained = _require_matching_semantic_event(transaction, principal_id, event)
        if retained["kind"] == EventKind.OPAQUE_HISTORY and projected is not None:
            _project_with_redactions(
                transaction,
                principal_id,
                projected,
                receipt_order=int(retained["receipt_order"]),
                membership_epoch=state.membership_epoch,
                settle_redacted_arrival=True,
            )
    if event.kind is EventKind.ROOM_LIFECYCLE and event.event_class is EventClass.CONTEXT_ONLY:
        content = cast("Mapping[str, object]", event.source["content"])
        if content.get("membership") == "join":
            membership_hooks.record_baseline(
                transaction,
                principal_id,
                event.room_id,
                cast("str", event.source["state_key"]),
            )
    return semantic_result is AdmissionResult.ADMITTED and event.event_class is EventClass.ACTIONABLE


def _apply_membership_effect(
    transaction: Transaction,
    principal_id: str,
    admission: IngestionRecordAdmission,
) -> None:
    """Apply the tenure change before any semantic effect on the same record."""
    room_id = cast("str", admission.room_id)
    producer = ingestion_membership_position(transaction, principal_id, room_id)
    previous_epoch = 0 if producer is None else producer.membership_epoch
    if admission.previous_membership_epoch != previous_epoch:
        raise IngestionBatchIntegrityError
    if producer is not None and (
        admission.previous_membership is None
        or ("join" if admission.previous_membership == "join" else "leave") != producer.membership
    ):
        raise IngestionBatchIntegrityError
    state = _claim_membership_state(transaction, principal_id, room_id)
    # The owner account's principal is the approval ledger: it sends no card, and no departure advances its epoch.
    fences = agent_of_principal(principal_id) != ROUTER_AGENT_NAME
    if fences and admission.membership != "join" and admission.previous_membership == "join":
        if state.departure_fenced:
            raise IngestionBatchIntegrityError
        _advance_membership_epoch(transaction, principal_id, room_id)
    elif admission.membership != "join" and admission.previous_membership == "join":
        # The owner account still reads rooms it stewards, and a rejoin can show it another slice of history.
        _drop_room_projection(transaction, principal_id, room_id)
    transaction.execute(
        "UPDATE room_membership SET departure_fenced = ? WHERE principal_id = ? AND room_id = ?",
        (int(fences and admission.membership != "join"), principal_id, room_id),
    )
    transaction.execute(
        """
        INSERT INTO matrix_ingestion_membership (principal_id, room_id, membership, membership_epoch)
        VALUES (?, ?, ?, ?)
        ON CONFLICT (principal_id, room_id) DO UPDATE SET
            membership = excluded.membership, membership_epoch = excluded.membership_epoch
        """,
        (
            principal_id,
            room_id,
            "join" if admission.membership == "join" else "leave",
            admission.membership_epoch,
        ),
    )


def _apply_ingestion_disposition(
    transaction: Transaction,
    principal_id: str,
    admission: IngestionRecordAdmission,
    *,
    projected_redactions: list[str],
) -> bool:
    """Apply one validated record effect, returning whether it dispatches."""
    disposition = admission.disposition
    if admission.membership is not None:
        _apply_membership_effect(transaction, principal_id, admission)
    if disposition in {IngestionRecordDisposition.COMPATIBILITY_ONLY, IngestionRecordDisposition.ROOM_LIFECYCLE}:
        return False

    if disposition is IngestionRecordDisposition.HISTORY_LOSS:
        _record_room_history_recovery(transaction, principal_id, cast("str", admission.room_id))
        return False

    if disposition is IngestionRecordDisposition.ROOM_HISTORY:
        room_id = cast("str", admission.room_id)
        # Claim the same row as a walk so it cannot republish a stale marker after this delete.
        transaction.execute(
            """
            INSERT INTO room_membership (principal_id, room_id, membership_epoch, history_generation)
            VALUES (?, ?, 0, 1)
            ON CONFLICT (principal_id, room_id) DO UPDATE
            SET history_generation = room_membership.history_generation + 1
            """,
            (principal_id, room_id),
        )
        reads.revoke_room_hydration(transaction, principal_id, room_id=room_id)
        return False

    return _apply_semantic_ingestion_disposition(
        transaction,
        principal_id,
        cast("InboundEvent", admission.event),
        admission.projected,
        projected_redactions=projected_redactions,
    )


def admit_ingestion_batch(
    transaction: Transaction,
    principal_id: str,
    admission: IngestionBatchAdmission,
    *,
    allow_unresolved_prompt_delivery: bool | frozenset[str] = False,
) -> AdmissionFacts:
    """Commit semantic effects and the consumer's acceptance in one transaction."""
    validate_ingestion_batch_admission(admission)
    stream = str(admission.stream_id)
    row = transaction.fetchone(
        "UPDATE matrix_sync_consumers SET next_sequence = next_sequence + 1 "
        "WHERE principal_id = ? AND stream_id = ? AND next_sequence = ? "
        "RETURNING next_sequence",
        (principal_id, stream, admission.sequence),
    )
    if row is None:
        state = transaction.fetchone(
            "SELECT stream_id, next_sequence FROM matrix_sync_consumers WHERE principal_id = ?",
            (principal_id,),
        )
        if state is None or state["stream_id"] != stream:
            raise IngestionConsumerBindingError
        if admission.sequence != state["next_sequence"] - 1:
            raise IngestionBatchSequenceError
        return AdmissionFacts(False, False, tuple(AdmissionFacts(False, False) for _ in admission.records))
    facts = []
    projected_redactions: list[str] = []
    for record in admission.records:
        semantic_new = _apply_ingestion_disposition(
            transaction,
            principal_id,
            record,
            projected_redactions=projected_redactions,
        )
        if semantic_new and record.event is not None:
            _snapshot_interactive_source(
                transaction,
                principal_id,
                record.event,
                allow_unresolved_prompt_delivery=(
                    allow_unresolved_prompt_delivery
                    if isinstance(allow_unresolved_prompt_delivery, bool)
                    else record.event.room_id in allow_unresolved_prompt_delivery
                ),
            )
        facts.append(AdmissionFacts(True, semantic_new))
    # An earlier redaction callback would drain even the debt of a later record or another room.
    if projected_redactions and not reply_messages.has_deletion_endings(transaction, principal_id):
        # New redactions are not turn sources, so there is no turn or approval replay to settle.
        journal_rows.settle_many(transaction, principal_id, tuple(projected_redactions))
        settled = set(projected_redactions)
        for index, record in enumerate(admission.records):
            if record.event is not None and record.event.event_id in settled:
                facts[index] = AdmissionFacts(True, False)
    return AdmissionFacts(True, any(f.semantic_event_new for f in facts), tuple(facts))


def store_generation(transaction: Transaction, *, new_generation: str) -> str:
    """Return this database's generation, minting it on first use.

    The install's journal binding uses this identity to reject an accidental
    database replacement that would lose turn, delivery, and recovery ownership.
    ``new_generation`` is only used if no row exists; an established database
    keeps its identity across process restarts.
    """
    transaction.execute(
        """
        INSERT INTO journal_identity (singleton, generation)
        VALUES (?, ?)
        ON CONFLICT (singleton) DO NOTHING
        """,
        (True, new_generation),
    )
    row = transaction.fetchone("SELECT generation FROM journal_identity WHERE singleton = ?", (True,))
    if row is None:
        msg = "Event journal identity row is missing immediately after it was written"
        raise RuntimeError(msg)
    return str(row["generation"])


def read_generation(transaction: Transaction) -> str | None:
    """Return this database's generation, or ``None`` when it has never been opened.

    Deliberately does not mint. The caller asking this question is deciding
    whether the database belongs to this install, and a database that answers
    "none" has never been used by anything -- a fact that writing a generation
    on the way past would destroy.
    """
    row = transaction.fetchone("SELECT generation FROM journal_identity WHERE singleton = ?", (True,))
    return None if row is None else str(row["generation"])


def _room_history_recovery_from_row(room_id: str, row: Row, generation: int) -> RoomHistoryRecovery:
    """Decode one durable recovery row into its transport-neutral value."""
    return RoomHistoryRecovery(
        room_id=room_id,
        state=HistoryRecoveryState(str(row["state"])),
        revision=int(row["revision"]),
        attempted_policy_rank=int(row["attempted_policy_rank"]),
        projection_generation=generation,
    )


def room_history_recovery(
    transaction: Transaction,
    principal_id: str,
    room_id: str,
) -> RoomHistoryRecovery | None:
    """Return one room's current history-recovery obligation, if any."""
    row = transaction.fetchone(
        """
        SELECT state, revision, attempted_policy_rank FROM room_history_recovery
        WHERE principal_id = ? AND room_id = ? AND state <> ?
        """,
        (principal_id, room_id, _REPAIRED_RECOVERY_STATE),
    )
    if row is None:
        return None
    return _room_history_recovery_from_row(room_id, row, projection_generation(transaction, principal_id, room_id))


def unfinished_room_history_recovery_principals(
    transaction: Transaction,
    room_ids: tuple[str, ...],
) -> dict[str, set[str]]:
    """Return the active recovery obligations for a nonempty batch of rooms across all principals."""
    placeholders = ", ".join("?" for _ in room_ids)
    unfinished: dict[str, set[str]] = {}
    for row in transaction.fetchall(
        f"""SELECT room_id, principal_id FROM room_history_recovery
        WHERE room_id IN ({placeholders}) AND state <> ?""",  # noqa: S608 - only placeholders are interpolated
        (*room_ids, _REPAIRED_RECOVERY_STATE),
    ):
        unfinished.setdefault(str(row["room_id"]), set()).add(str(row["principal_id"]))
    return unfinished


def _record_room_history_recovery(
    transaction: Transaction,
    principal_id: str,
    room_id: str,
) -> RoomHistoryRecovery | None:
    """Record one unknown gap while serialized with membership fencing; None once the room's departure is fenced."""
    if _claim_membership_state(transaction, principal_id, room_id).departure_fenced:
        return None
    row = transaction.fetchone(
        """
        INSERT INTO room_history_recovery (
            principal_id, room_id, state, revision, attempted_policy_rank
        )
        VALUES (?, ?, ?, 0, 0)
        ON CONFLICT (principal_id, room_id) DO UPDATE SET
            state = excluded.state,
            revision = room_history_recovery.revision + 1,
            attempted_policy_rank = 0
        RETURNING state, revision, attempted_policy_rank
        """,
        (principal_id, room_id, HistoryRecoveryState.REPAIRABLE.value),
    )
    if row is None:
        msg = f"Room history recovery for {room_id!r} is missing immediately after it was written"
        raise RuntimeError(msg)
    return _room_history_recovery_from_row(room_id, row, projection_generation(transaction, principal_id, room_id))


def _claim_room_history_recovery(
    transaction: Transaction,
    principal_id: str,
    recovery: RoomHistoryRecovery,
) -> bool:
    """Lock and compare one exact recovery value before installing its answer."""
    row = transaction.fetchone(
        """
        UPDATE room_history_recovery SET state = state
        WHERE principal_id = ? AND room_id = ? AND state = ? AND revision = ?
          AND attempted_policy_rank = ?
        RETURNING room_id
        """,
        (
            principal_id,
            recovery.room_id,
            recovery.state.value,
            recovery.revision,
            recovery.attempted_policy_rank,
        ),
    )
    return row is not None


def _settle_claimed_room_history_recovery(
    transaction: Transaction,
    principal_id: str,
    recovery: RoomHistoryRecovery,
    *,
    exhausted_server: bool,
    attempted_policy_rank: int,
) -> HistoryRecoveryOutcome:
    """Commit the terminal state of a previously claimed recovery obligation."""
    if exhausted_server:
        transaction.execute(
            """
            UPDATE room_history_recovery SET state = ?
            WHERE principal_id = ? AND room_id = ?
            """,
            (_REPAIRED_RECOVERY_STATE, principal_id, recovery.room_id),
        )
        return HistoryRecoveryOutcome.REPAIRED
    transaction.execute(
        """
        UPDATE room_history_recovery SET state = ?, attempted_policy_rank = ?
        WHERE principal_id = ? AND room_id = ?
        """,
        (
            HistoryRecoveryState.TRUNCATED.value,
            attempted_policy_rank,
            principal_id,
            recovery.room_id,
        ),
    )
    return HistoryRecoveryOutcome.TRUNCATED


def install_room_history_recovery_chunk(
    transaction: Transaction,
    principal_id: str,
    recovery: RoomHistoryRecovery,
    *,
    events: tuple[ProjectedEvent, ...],
    expected_membership_epoch: int,
) -> bool:
    """Project one chunk only while its membership and exact recovery stand."""
    if not _claim_recovery(transaction, principal_id, recovery, expected_membership_epoch=expected_membership_epoch):
        return False
    _project_walked(transaction, principal_id, events, membership_epoch=expected_membership_epoch)
    return True


def settle_room_history_recovery(
    transaction: Transaction,
    principal_id: str,
    recovery: RoomHistoryRecovery,
    *,
    exhausted_server: bool,
    unreadable: bool,
    attempted_policy_rank: int,
    expected_membership_epoch: int,
) -> HistoryRecoveryOutcome:
    """Publish a recovery and settle its exact obligation in one transaction."""
    if not _claim_recovery(transaction, principal_id, recovery, expected_membership_epoch=expected_membership_epoch):
        return HistoryRecoveryOutcome.SUPERSEDED
    if exhausted_server and unreadable:
        # Repairing unmasks every marker the gap retracted, and one from before
        # the gap cannot vouch for an event this walk could not read: it may be
        # a reply in that very thread. A truncated obligation already withholds
        # their completeness.
        reads.revoke_room_hydration(transaction, principal_id, room_id=recovery.room_id)
    reads.publish_conversation_hydration(
        transaction,
        principal_id,
        room_id=recovery.room_id,
        thread_id=None,
        complete=exhausted_server and not unreadable,
        attempted_policy_rank=attempted_policy_rank,
        membership_epoch=expected_membership_epoch,
    )
    return _settle_claimed_room_history_recovery(
        transaction,
        principal_id,
        recovery,
        exhausted_server=exhausted_server,
        attempted_policy_rank=attempted_policy_rank,
    )


def install_hydration_chunk(
    transaction: Transaction,
    principal_id: str,
    *,
    room_id: str,
    events: tuple[ProjectedEvent, ...],
    expected_membership_epoch: int,
    expected_projection_generation: int,
) -> bool:
    """Project one chunk only while its membership epoch and projection generation are current."""
    if not claim_membership_epoch(
        transaction,
        principal_id,
        room_id=room_id,
        expected_membership_epoch=expected_membership_epoch,
        expected_projection_generation=expected_projection_generation,
    ):
        return False
    _project_walked(transaction, principal_id, events, membership_epoch=expected_membership_epoch)
    return True


def _claim_recovery(
    transaction: Transaction,
    principal_id: str,
    recovery: RoomHistoryRecovery,
    *,
    expected_membership_epoch: int,
) -> bool:
    """Lock the room's membership epoch, then the exact recovery, so a write that superseded either wins."""
    return claim_membership_epoch(
        transaction,
        principal_id,
        room_id=recovery.room_id,
        expected_membership_epoch=expected_membership_epoch,
        expected_projection_generation=recovery.projection_generation,
    ) and _claim_room_history_recovery(transaction, principal_id, recovery)


def _project_walked(
    transaction: Transaction,
    principal_id: str,
    events: tuple[ProjectedEvent, ...],
    *,
    membership_epoch: int,
) -> None:
    """Project events a history walk read, which settle no redacted arrival and take no receipt order."""
    for event in events:
        _project_with_redactions(
            transaction,
            principal_id,
            event,
            receipt_order=0,
            membership_epoch=membership_epoch,
            settle_redacted_arrival=False,
        )


def ingestion_membership_position(
    transaction: Transaction,
    principal_id: str,
    room_id: str,
) -> RoomMembershipPosition | None:
    """Return the last admitted producer position, independent of journal tenure."""
    row = transaction.fetchone(
        "SELECT membership, membership_epoch FROM matrix_ingestion_membership WHERE principal_id = ? AND room_id = ?",
        (principal_id, room_id),
    )
    if row is None:
        return None
    membership, epoch = row["membership"], row["membership_epoch"]
    if membership not in {"join", "leave"} or type(epoch) is not int or epoch < 0:
        raise IngestionBatchIntegrityError
    return RoomMembershipPosition(membership, epoch)


def _drop_room_projection(transaction: Transaction, principal_id: str, room_id: str) -> None:
    """Drop the conversations one membership of a room projected, with their hydration and recovery state."""
    for table in (
        "conversation_hydration",
        "visible_messages",
        "unresolved_edits",
        "room_history_recovery",
    ):
        transaction.execute(
            f"DELETE FROM {table} WHERE principal_id = ? AND room_id = ?",  # noqa: S608 - a fixed table list
            (principal_id, room_id),
        )


def _advance_membership_epoch(
    transaction: Transaction,
    principal_id: str,
    room_id: str,
) -> None:
    """Invalidate everything derived for a room the bot has left and rejoined.

    Rejoining can expose a different slice of history than the bot saw before,
    so anything derived from the previous membership has to stop being trusted
    rather than be merged with the new view. Clearing the hydration marker
    alone would not do that: the projected messages it produced would still be
    readable, and the next hydration would merge the two memberships into one
    conversation. The projection is therefore dropped with it, and rebuilt from
    what the new membership can actually see.

    The journal rows survive on purpose. They are the proof that an event
    already produced its one turn, and that has to outlive any rejoin.

    A history-recovery obligation goes with the membership whose missing
    interval it describes. Keeping it would ask the next membership to repair a
    conversation that no longer exists.
    """
    epoch = current_membership_epoch(transaction, principal_id, room_id) + 1
    transaction.execute(
        """
        INSERT INTO room_membership (principal_id, room_id, membership_epoch)
        VALUES (?, ?, ?)
        ON CONFLICT (principal_id, room_id) DO UPDATE SET membership_epoch = excluded.membership_epoch
        """,
        (principal_id, room_id, epoch),
    )
    _drop_room_projection(transaction, principal_id, room_id)
    # A delivery that was never attempted was written for the conversation this
    # bot was in before it left, and nothing outside this process has seen it.
    # Sending it now would answer the previous membership inside the new one.
    # Keep its identity as a retired tombstone: a source-less stream may have
    # enqueued INITIAL just before this fence and still be running, and deleting
    # the row would let FINAL adopt the rejoined membership.
    #
    # An attempted delivery is a different object entirely, and deleting it was
    # the mistake worth naming. Its outcome is unknown: the homeserver may hold
    # it already. Dropping the row frees the turn to run again and post a second
    # answer, and re-deriving a fresh transaction for that answer guarantees the
    # duplicate rather than preventing it. Keeping the row preserves the exact
    # payload and transaction needed for recovery. That durable identity is the
    # property this table exists for.
    # A terminal acknowledgement may have committed just before a crash that
    # prevented its card from being retired. Retire it before either side of
    # the cross-principal relationship is fenced or deleted below.
    approval_cards.retire_completed_for_departure(
        transaction,
        principal_id,
        room_id=room_id,
    )
    approval_decisions.deny_for_departed_card_owner(
        transaction,
        principal_id,
        room_id=room_id,
        reason="Approval transport left the room.",
    )
    replies.depart_room(transaction, principal_id, room_id, now_ns=time.time_ns())
    retired = transaction.fetchall(
        """
        UPDATE matrix_delivery_outbox AS delivery SET retired = 1
        WHERE principal_id = ? AND room_id = ? AND acknowledged_event_id IS NULL AND attempted = 0 AND retired = 0
          AND NOT EXISTS (
              SELECT 1 FROM approval_cards AS cards
              WHERE cards.principal_id = delivery.principal_id
                AND cards.delivery_id = delivery.delivery_id
                AND cards.kind = 'request'
          )
        RETURNING stage, reply_id, span_id, reply_sequence
        """,
        (principal_id, room_id),
    )
    for row in retired:
        if row["stage"] == DeliveryStage.FINAL:
            replies.retired_final(transaction, principal_id, row["reply_id"], row["span_id"], row["reply_sequence"])
    # Approval cards are kept by the bookkeeping principal, while the paused
    # run belongs to the responding entity principal. Decide its calls and keep
    # the cards' terminal Matrix edit debt before this fence removes it.
    approval_decisions.expire_for_departed_responder(
        transaction,
        principal_id,
        room_id=room_id,
        reason="Requesting agent left the room.",
    )
    # A paused run owns exactly the source rows this fence is about to settle.
    # Delete the aggregate first so no durable continuation survives with no
    # runnable source. Its calls go with it unless a live card still shows them,
    # and the conversation it held is free from this commit.
    for departed in transaction.fetchall(
        f"""
        SELECT approval_id FROM approval_continuations
        WHERE principal_id = ?
          AND {approval_continuations.holds_source_in_room("approval_continuations")}
        """,  # noqa: S608 - a fixed SQL fragment, not input
        (principal_id, room_id),
    ):
        approval_continuations.delete(transaction, principal_id, approval_id=str(departed["approval_id"]))
    # Turn-backed work still pending from the membership that just ended can
    # never finish. Its answer would have to be enqueued, and enqueue refuses
    # any turn whose admitted epoch is not the room's current one -- correctly,
    # because that answer belongs to a conversation this bot is no longer in.
    #
    # Leaving those rows pending makes the refusal permanent rather than final:
    # the worker offers the source again on every replay, the model runs again,
    # and the enqueue refuses again, forever. Settling them here is what turns
    # "cannot be answered" into "will not be attempted". The rows themselves
    # survive, as everything above does, because they are still the proof that
    # these events already had their one turn.
    #
    # Settle turn-backed kinds, workflow decisions, and reactions already claimed by an interactive
    # response. Ordinary job wakes and other reactions keep their independent pending work. A
    # redaction in particular still owes real cleanup -- removing
    # the redacted request from durable turn and session state -- and sweeping
    # it up here would drop that work silently and let the redacted content
    # survive in later context.
    transaction.execute(
        f"""
        UPDATE journal_events
        SET state = ?, source_json = '', semantic_consumer = NULL
        WHERE principal_id = ? AND room_id = ? AND state = 'pending'
          AND (
            kind IN ({journal_rows.TURN_BACKED_KIND_PLACEHOLDERS})
            OR (kind = ? AND substr(event_id, 1, ?) = ?)
            OR (kind = ? AND semantic_consumer = ?)
          )
        """,  # noqa: S608 - placeholders are generated, values are still bound
        (
            SETTLED_STATE,
            principal_id,
            room_id,
            *journal_rows.TURN_BACKED_KIND_VALUES,
            EventKind.JOB_FOLLOW_UP.value,
            len(WORKFLOW_CONTROL_FOLLOW_UP_ID_PREFIX),
            WORKFLOW_CONTROL_FOLLOW_UP_ID_PREFIX,
            EventKind.REACTION.value,
            SemanticConsumer.INTERACTIVE_REACTION.value,
        ),
    )


@dataclass(frozen=True, slots=True)
class _MembershipState:
    """One room's application tenure and delivery fence."""

    membership_epoch: int
    departure_fenced: bool


def _claim_membership_state(
    transaction: Transaction,
    principal_id: str,
    room_id: str,
) -> _MembershipState:
    """Create or lock one membership row and decode its exact durable state."""
    row = transaction.fetchone(
        """
        INSERT INTO room_membership (
            principal_id, room_id, membership_epoch,
            departure_fenced
        ) VALUES (?, ?, 0, 0)
        ON CONFLICT (principal_id, room_id) DO UPDATE SET
            membership_epoch = room_membership.membership_epoch
        RETURNING membership_epoch, departure_fenced
        """,
        (principal_id, room_id),
    )
    if row is None:
        raise IngestionBatchIntegrityError
    values = (
        row["membership_epoch"],
        row["departure_fenced"],
    )
    if tuple(map(type, values)) != (int, int):
        raise IngestionBatchIntegrityError
    membership_epoch, departure_fenced = values
    if membership_epoch < 0 or departure_fenced not in (0, 1):
        raise IngestionBatchIntegrityError
    return _MembershipState(
        membership_epoch=membership_epoch,
        departure_fenced=bool(departure_fenced),
    )


def _admit(
    transaction: Transaction,
    principal_id: str,
    event: InboundEvent,
    projected: ProjectedEvent | None,
    *,
    projected_redactions: list[str] | None = None,
) -> AdmissionResult:
    """Insert, deduplicate, and project one event in a single transaction.

    A context-only event is projected here and never replayed, so it keeps no
    payload: it is admitted already settled, and settlement is what would
    otherwise have cleared it. Storing the source anyway would turn the journal
    into the raw-event cache this design exists to remove, at roughly half a
    kilobyte for every message the bot has ever seen.
    """
    epoch = _claim_membership_state(transaction, principal_id, event.room_id).membership_epoch
    actionable = event.event_class is EventClass.ACTIONABLE
    row = transaction.fetchone(
        """
        INSERT INTO journal_events (
            principal_id, event_id, room_id, thread_id, kind, sender,
            origin_server_ts, source_json, membership_epoch, state
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT (principal_id, event_id) DO NOTHING
        RETURNING receipt_order
        """,
        (
            principal_id,
            event.event_id,
            event.room_id,
            encode_thread_id(event.thread_id),
            event.kind.value,
            event.sender,
            event.origin_server_ts,
            (
                json.dumps(dict(event.source), ensure_ascii=True, separators=(",", ":"), sort_keys=True)
                if actionable
                else ""
            ),
            epoch,
            PENDING_STATE if actionable else SETTLED_STATE,
        ),
    )
    if row is None:
        return AdmissionResult.DUPLICATE
    if projected is not None:
        _project_with_redactions(
            transaction,
            principal_id,
            projected,
            receipt_order=int(row["receipt_order"]),
            membership_epoch=epoch,
            settle_redacted_arrival=True,
            projected_redactions=projected_redactions if actionable and event.kind is EventKind.REDACTION else None,
        )
    return AdmissionResult.ADMITTED


def admit_snapshotting_source(
    transaction: Transaction,
    principal_id: str,
    event: InboundEvent,
    projected: ProjectedEvent | None,
) -> AdmissionResult:
    """Admit one event as ``_admit`` does, then freeze it as an interactive source once its visible target is durable.

    Batch admission snapshots only the actionable events it admits, after their disposition, so it calls ``_admit``.
    """
    needs_membership = event.kind in {EventKind.COMPACTION, EventKind.TURN_RERUN} or (
        event.kind is EventKind.JOB_FOLLOW_UP and event.event_id.startswith(WORKFLOW_CONTROL_FOLLOW_UP_ID_PREFIX)
    )
    if needs_membership and claim_active(transaction, principal_id, room_id=event.room_id) is None:
        return AdmissionResult.MEMBERSHIP_FENCED
    result = _admit(transaction, principal_id, event, projected)
    if result is AdmissionResult.ADMITTED:
        _snapshot_interactive_source(transaction, principal_id, event)
    return result


def _snapshot_interactive_source(
    transaction: Transaction,
    principal_id: str,
    event: InboundEvent,
    *,
    allow_unresolved_prompt_delivery: bool = False,
) -> None:
    """Freeze a prompt only when no unresolved delivery could change the selection."""
    candidate = interactive_questions.source_candidate(event)
    if candidate is None:
        return
    membership_epoch = current_membership_epoch(transaction, principal_id, event.room_id)
    text_prompt = None
    if candidate.question is None:
        text_prompt = interactive_questions.oldest_open_text_prompt(
            transaction,
            principal_id,
            room_id=event.room_id,
            thread_id=event.thread_id,
            membership_epoch=membership_epoch,
        )
    if outbox.has_attempted_unacknowledged_prompt_delivery(
        transaction,
        principal_id,
        room_id=event.room_id,
        membership_epoch=membership_epoch,
        target_event_id=candidate.question,
        thread_id=event.thread_id,
        oldest_question_event_id=None if text_prompt is None else str(text_prompt["question_event_id"]),
    ):
        if allow_unresolved_prompt_delivery:
            return  # Admit the event without binding it to a possibly stale revision.
        msg = f"Matrix delivery projection is pending in room {event.room_id!r}"
        raise DeliveryProjectionPendingError(msg, room_id=event.room_id)
    interactive_questions.snapshot_source_candidate(
        transaction,
        principal_id,
        event,
        candidate,
        text_prompt=text_prompt,
    )


def _project_with_redactions(
    transaction: Transaction,
    principal_id: str,
    projected: ProjectedEvent,
    *,
    receipt_order: int,
    membership_epoch: int,
    settle_redacted_arrival: bool,
    projected_redactions: list[str] | None = None,
) -> None:
    """Project one event and apply the redaction authority it reports, in this transaction.

    A redaction is recorded once for the principal's agent and applied to every
    login of it. An event that arrives already redacted ends the replies that
    lost their last source to it, and with ``settle_redacted_arrival`` its own
    pending row retires, as admission does for the event it just admitted.

    With a batch collector, record the admitted redaction's ID only after its deletion took effect.
    """
    redacted_event_id = project(
        transaction,
        principal_id,
        projected,
        receipt_order=receipt_order,
        membership_epoch=membership_epoch,
    )
    if redacted_event_id is None:
        return
    if projected.redacts_event_id is not None:
        redact_for_agent(
            transaction,
            agent_of_principal(principal_id),
            room_id=projected.room_id,
            event_id=redacted_event_id,
            receipt_order=receipt_order,
        )
        if projected_redactions is not None and projected.event_type == "m.room.redaction":
            projected_redactions.append(projected.event_id)
        return
    if settle_redacted_arrival:
        _settle_redacted_turn_source(
            transaction,
            principal_id,
            room_id=projected.room_id,
            event_id=redacted_event_id,
        )
    replies.end_replies_of_deleted_source(
        transaction,
        principal_id,
        room_id=projected.room_id,
        event_id=redacted_event_id,
    )


def redact_for_agent(
    transaction: Transaction,
    agent_name: str,
    *,
    room_id: str,
    event_id: str,
    receipt_order: int,
) -> None:
    """Record one redaction for every Matrix login of an agent and apply its effects to each, in one transaction.

    The deletion is agent-scoped, as turn truth is: the agent's turn rows lose
    the event's plaintext, and every principal of the agent that has state in
    the room loses it from its projection, retires a pending turn row of it,
    and ends the replies that lost every source to it, exactly as the
    principal that observed the redaction does. An earlier login the agent
    returns to would otherwise still read the deleted text. Another agent's
    rows are never touched, and reads stay principal-scoped: sharing the
    deletion fact shares no content.
    """
    turn_rows.record_redaction(transaction, agent_name, room_id=room_id, event_id=event_id)
    for principal_id in _principals_of_agent(transaction, agent_name, room_id=room_id):
        scrub_redacted_projection(
            transaction,
            principal_id,
            room_id=room_id,
            event_id=event_id,
            receipt_order=receipt_order,
        )
        _settle_redacted_turn_source(transaction, principal_id, room_id=room_id, event_id=event_id)
        replies.end_replies_of_deleted_source(
            transaction,
            principal_id,
            room_id=room_id,
            event_id=event_id,
        )


def _principals_of_agent(transaction: Transaction, agent_name: str, *, room_id: str) -> tuple[str, ...]:
    """Return every Matrix login of one agent that has membership state in ``room_id``.

    A principal is stored as ``agent@mxid`` and agent names hold no ``@``, so the
    prefix names the agent exactly; it is compared here rather than with
    ``LIKE``, which SQLite matches case-insensitively.
    """
    rows = transaction.fetchall(
        "SELECT principal_id FROM room_membership WHERE room_id = ? ORDER BY principal_id/*bytes*/",
        (room_id,),
    )
    return tuple(
        principal_id for row in rows if agent_of_principal(principal_id := str(row["principal_id"])) == agent_name
    )


def _settle_redacted_turn_source(
    transaction: Transaction,
    principal_id: str,
    *,
    room_id: str,
    event_id: str,
) -> None:
    """Retire redacted turn ingress unless a durable continuation owns it.

    Approval continuations dispatch before event-kind ingress, so preserving
    one cannot replay its source through a message or media callback.
    """
    transaction.execute(
        f"""
        UPDATE journal_events
        SET state = ?, source_json = '', semantic_consumer = NULL
        WHERE principal_id = ? AND room_id = ? AND event_id = ? AND state = ?
          AND kind IN ({journal_rows.TURN_BACKED_KIND_PLACEHOLDERS})
          AND NOT EXISTS (
              SELECT 1 FROM {approval_continuations.HELD_SOURCES}
              WHERE held_source.principal_id = ? AND held_source.event_id = ?
          )
        """,  # noqa: S608 - placeholders are generated, values are still bound
        (
            SETTLED_STATE,
            principal_id,
            room_id,
            event_id,
            PENDING_STATE,
            *journal_rows.TURN_BACKED_KIND_VALUES,
            principal_id,
            event_id,
        ),
    )


def settle_turn_sources(transaction: Transaction, principal_id: str, event_ids: tuple[str, ...]) -> tuple[str, ...]:
    """Settle a terminal turn's sources, ending the replies left waiting to replay them; return those replies."""
    journal_rows.settle_many(transaction, principal_id, event_ids)
    return replies.drop_replays(transaction, principal_id, event_ids, now_ns=time.time_ns())
