"""Deterministic, claim-before-send delivery.

Two crashes have to be survivable at once: a crash after Matrix accepted a
message but before MindRoom recorded it, and a crash after a model produced
content but before it was sent. The first is handled by the deterministic
transaction ID, which makes a resend a no-op on the homeserver. The second is
handled by claiming: the row's payload becomes immutable at the moment it is
first attempted.

That first guarantee has a boundary, and the row records where it ends. A
Matrix transaction ID is idempotent within the device that used it, so a row
attempted before a re-login carries an ID the homeserver has never seen from
the device now retrying, and the "no-op" resend posts a second answer. The
claim therefore stores the sending device alongside the attempt, which is what
lets delivery notice that the guarantee no longer holds and go and look
instead.

Claiming is what closes the dangerous case. Without it, a restarted turn could
regenerate different content, send it under the transaction ID the homeserver
already accepted, and have it silently discarded — leaving the durable result
and the visible message permanently disagreeing.
"""

from __future__ import annotations

import json
import time
from collections.abc import Mapping
from dataclasses import replace
from typing import TYPE_CHECKING, cast

from mindroom.interactive_models import INTERACTIVE_PROMPT_KEY
from mindroom.matrix_content_keys import DURABLE_DELIVERY_ID_KEY, INTERACTIVE_ANSWER_EVENT_TYPE
from mindroom.reply_lifecycle import WriteStage as DeliveryStage

from . import approval_signals
from .identity import decode_thread_id, delivery_transaction_id, encode_thread_id, matrix_user_of_principal
from .membership_state import claim_membership_epoch, current_membership_epoch
from .models import MatrixDelivery, ReplyRowFacts, UnreadableMatrixDelivery

if TYPE_CHECKING:
    from .backend import Row, Transaction
    from .history_recovery import RoomHistoryRecovery

__all__ = [
    "RUN_SUCCEEDED_RESULT_KEY",
    "acknowledge",
    "canonical_json",
    "claim",
    "claim_active_delivery_ownership",
    "delivery_ownership",
    "enqueue",
    "event_belongs_to_membership",
    "has_attempted_unacknowledged_prompt_delivery",
    "is_attempted",
    "load",
    "materialize_intent",
    "matrix_delivery_payload",
    "pending_prompt_owners",
    "record_matrix_delivery_device",
    "record_permanent_failure",
    "record_sent_prompt_event",
    "retire",
    "retire_unattempted_intent",
    "turn_ownership",
    "unacknowledged",
    "unresolved_reply_rows",
]

# The recorded model outcome and the delivery's visible shape are separate facts.
RUN_SUCCEEDED_RESULT_KEY = "run_succeeded"

_OUTBOX_COLUMNS = """
    delivery_id, stage, event_type, room_id, membership_epoch, thread_id, transaction_id,
    payload_json, response_intent_json, result_json, edits_event_id, edit_target_pending, acknowledged_event_id,
    created_at_ns, attempted, retired, permanent_failure_reason, sending_device_id,
    reply_id, span_id, reply_sequence, reply_row_json
"""
_DELIVERY_STAGE_VALUES = frozenset(item.value for item in DeliveryStage)
_UNSET_THREAD = object()


def matrix_delivery_payload(
    principal_id: str,
    delivery_id: str,
    stage: DeliveryStage,
    payload: Mapping[str, object],
) -> dict[str, object]:
    """Return one frozen payload carrying its stable journal identity."""
    identity = {
        "principal": principal_id,
        "delivery_id": delivery_id,
        "stage": stage.value,
    }
    frozen = {
        **payload,
        DURABLE_DELIVERY_ID_KEY: identity,
    }
    replacement = payload.get("m.new_content")
    if isinstance(replacement, Mapping):
        frozen["m.new_content"] = {**replacement, DURABLE_DELIVERY_ID_KEY: identity}
    return frozen


def _delivery_payload_json(
    principal_id: str,
    delivery_id: str,
    stage: DeliveryStage,
    payload: Mapping[str, object],
) -> str:
    """Return the canonical stored Matrix payload, including its identity."""
    return canonical_json(matrix_delivery_payload(principal_id, delivery_id, stage, payload))


def canonical_json(value: Mapping[str, object]) -> str:
    """Encode a JSON object deterministically for storage and exact CAS comparisons."""
    return json.dumps(dict(value), ensure_ascii=True, separators=(",", ":"), sort_keys=True)


def _delivery_identity(content: Mapping[str, object] | None) -> tuple[str, str, DeliveryStage] | None:
    """Return the stable outbox identity carried by one Matrix payload."""
    if content is None:
        return None
    raw_identity = content.get(DURABLE_DELIVERY_ID_KEY)
    if not isinstance(raw_identity, dict):
        return None
    identity = cast("dict[str, object]", raw_identity)
    principal_id = identity.get("principal")
    delivery_id = identity.get("delivery_id")
    stage = identity.get("stage")
    if (
        not isinstance(principal_id, str)
        or not principal_id
        or not isinstance(delivery_id, str)
        or not delivery_id
        or not isinstance(stage, str)
        or stage not in _DELIVERY_STAGE_VALUES
    ):
        return None
    return principal_id, delivery_id, DeliveryStage(stage)


def _lock_delivery_stages(transaction: Transaction, principal_id: str, delivery_id: str) -> None:
    """Serialize stage decisions on the INITIAL row shared by both stages."""
    transaction.execute(
        """
        UPDATE matrix_delivery_outbox SET attempted = attempted
        WHERE principal_id = ? AND delivery_id = ? AND stage = ?
        """,
        (principal_id, delivery_id, DeliveryStage.INITIAL.value),
    )


def enqueue(
    transaction: Transaction,
    principal_id: str,
    *,
    delivery_id: str,
    stage: DeliveryStage,
    event_type: str,
    room_id: str,
    membership_epoch: int,
    thread_id: str | None,
    payload: Mapping[str, object] | None = None,
    response_intent: Mapping[str, object] | None = None,
    edits_event_id: str | None,
    result: Mapping[str, object] | None = None,
    edit_target_pending: bool = False,
    permanent_failure_reason: str | None = None,
    reply_id: str | None = None,
    span_id: str | None = None,
    reply_sequence: int | None = None,
    reply_row: ReplyRowFacts | None = None,
) -> str | None:
    """Record delivery intent without changing its durable membership owner."""
    if (payload is None) == (response_intent is None):
        msg = "A Matrix delivery requires exactly one of payload or response_intent"
        raise ValueError(msg)
    if permanent_failure_reason is not None and not permanent_failure_reason:
        msg = "A permanent Matrix delivery failure requires a reason"
        raise ValueError(msg)
    _lock_delivery_stages(transaction, principal_id, delivery_id)
    existing_owner = transaction.fetchone(
        """
        SELECT room_id, membership_epoch, retired FROM matrix_delivery_outbox
        WHERE principal_id = ? AND delivery_id = ?
        LIMIT 1
        """,
        (principal_id, delivery_id),
    )
    if existing_owner is not None and (
        bool(existing_owner["retired"])
        or str(existing_owner["room_id"]) != room_id
        or int(existing_owner["membership_epoch"]) != membership_epoch
    ):
        return None
    if stage is DeliveryStage.FINAL and edit_target_pending:
        initial = transaction.fetchone(
            """
            SELECT acknowledged_event_id, permanent_failure_reason FROM matrix_delivery_outbox
            WHERE principal_id = ? AND delivery_id = ? AND stage = ?
            """,
            (principal_id, delivery_id, DeliveryStage.INITIAL.value),
        )
        if reply_id is None and initial is not None and initial["acknowledged_event_id"] is not None:
            # A reply row takes its edit target from its reply when it is claimed.
            edits_event_id = str(initial["acknowledged_event_id"])
            edit_target_pending = False
        elif (
            permanent_failure_reason is None and initial is not None and initial["permanent_failure_reason"] is not None
        ):
            permanent_failure_reason = "required edit target was permanently refused: " + str(
                initial["permanent_failure_reason"],
            )
    transaction_id = delivery_transaction_id(principal_id, delivery_id, stage.value)
    transaction.execute(
        """
        INSERT INTO matrix_delivery_outbox (
            principal_id, delivery_id, stage, event_type, room_id, membership_epoch,
            thread_id, transaction_id, payload_json, response_intent_json, result_json, edits_event_id,
            edit_target_pending, attempted, permanent_failure_reason, created_at_ns,
            reply_id, span_id, reply_sequence, reply_row_json
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?, ?, ?, ?, ?, ?)
        ON CONFLICT (principal_id, delivery_id, stage) DO UPDATE SET
            room_id = excluded.room_id,
            membership_epoch = excluded.membership_epoch,
            thread_id = excluded.thread_id,
            event_type = excluded.event_type,
            payload_json = excluded.payload_json,
            response_intent_json = excluded.response_intent_json,
            result_json = excluded.result_json,
            edits_event_id = excluded.edits_event_id,
            edit_target_pending = excluded.edit_target_pending,
            permanent_failure_reason = excluded.permanent_failure_reason,
            reply_id = excluded.reply_id,
            span_id = excluded.span_id,
            reply_sequence = excluded.reply_sequence,
            reply_row_json = excluded.reply_row_json
        WHERE matrix_delivery_outbox.attempted = 0
          AND matrix_delivery_outbox.permanent_failure_reason IS NULL
        """,
        (
            principal_id,
            delivery_id,
            stage.value,
            event_type,
            room_id,
            membership_epoch,
            encode_thread_id(thread_id),
            transaction_id,
            None if payload is None else _delivery_payload_json(principal_id, delivery_id, stage, payload),
            None if response_intent is None else canonical_json(response_intent),
            None if result is None else canonical_json(result),
            edits_event_id,
            int(edit_target_pending),
            permanent_failure_reason,
            time.time_ns(),
            reply_id,
            span_id,
            reply_sequence,
            None if reply_row is None else _reply_row_json(reply_row),
        ),
    )
    return transaction_id


def materialize_intent(
    transaction: Transaction,
    principal_id: str,
    *,
    delivery_id: str,
    stage: DeliveryStage,
    expected_response_intent: Mapping[str, object],
    expected_result: Mapping[str, object] | None,
    payload: Mapping[str, object],
    result: Mapping[str, object] | None,
    edits_event_id: str | None = None,
) -> bool:
    """Install a wire payload only if the intent and result read before preparation are unchanged."""
    installed = transaction.fetchone(
        """
        UPDATE matrix_delivery_outbox
        SET payload_json = ?, response_intent_json = NULL, result_json = ?,
            edits_event_id = COALESCE(?, edits_event_id), edit_target_pending = 0
        WHERE principal_id = ? AND delivery_id = ? AND stage = ?
          AND attempted = 0 AND retired = 0 AND acknowledged_event_id IS NULL AND permanent_failure_reason IS NULL
          AND payload_json IS NULL AND response_intent_json = ? AND result_json IS NOT DISTINCT FROM ?
          AND (edit_target_pending = 0 OR CAST(? AS TEXT) IS NOT NULL)
        RETURNING delivery_id
        """,
        (
            _delivery_payload_json(principal_id, delivery_id, stage, payload),
            None if result is None else canonical_json(result),
            edits_event_id,
            principal_id,
            delivery_id,
            stage.value,
            canonical_json(expected_response_intent),
            None if expected_result is None else canonical_json(expected_result),
            edits_event_id,
        ),
    )
    return installed is not None


def _delete_superseded_initial(transaction: Transaction, principal_id: str, *, delivery_id: str) -> bool:
    """Withdraw a never-attempted INITIAL if FINAL does not need it to bind a target."""
    deleted = transaction.fetchone(
        """
        DELETE FROM matrix_delivery_outbox
        WHERE principal_id = ? AND delivery_id = ? AND stage = 'initial' AND attempted = 0
          AND EXISTS (
              SELECT 1 FROM matrix_delivery_outbox AS final
              WHERE final.principal_id = matrix_delivery_outbox.principal_id
                AND final.delivery_id = matrix_delivery_outbox.delivery_id
                AND final.stage = 'final' AND final.edit_target_pending = 0
          )
        RETURNING delivery_id
        """,
        (principal_id, delivery_id),
    )
    return deleted is not None


def is_attempted(
    transaction: Transaction,
    principal_id: str,
    *,
    delivery_id: str,
    stage: DeliveryStage,
) -> bool:
    """Return whether this delivery has already been offered to the homeserver.

    An attempted row is a different object from an unattempted one. Its
    outcome is unknown, the homeserver may hold it already, and the frozen
    transaction ID is the only thing that makes a retry collapse onto the same
    event rather than post a second answer.
    """
    row = transaction.fetchone(
        """
        SELECT 1 AS present FROM matrix_delivery_outbox
        WHERE principal_id = ? AND delivery_id = ? AND stage = ? AND attempted = 1
        """,
        (principal_id, delivery_id, stage.value),
    )
    return row is not None


def _resolve_reply_edit_target(
    transaction: Transaction,
    principal_id: str,
    *,
    delivery_id: str,
    stage: DeliveryStage,
    reply_id: str,
) -> str | None:
    """Point a reply row at the event its reply's create bound, or leave it waiting.

    A reply row written before the reply's create was acknowledged edits
    whatever event that create bound, which may belong to another span's
    delivery id.
    """
    reply = transaction.fetchone(
        "SELECT event_id FROM reply_messages WHERE principal_id = ? AND reply_id = ?",
        (principal_id, reply_id),
    )
    if reply is None or reply["event_id"] is None:
        return None
    transaction.execute(
        """
        UPDATE matrix_delivery_outbox
        SET edits_event_id = ?, edit_target_pending = 0
        WHERE principal_id = ? AND delivery_id = ? AND stage = ?
        """,
        (reply["event_id"], principal_id, delivery_id, stage.value),
    )
    return str(reply["event_id"])


def claim(  # noqa: C901, PLR0911
    transaction: Transaction,
    principal_id: str,
    *,
    delivery_id: str,
    stage: DeliveryStage,
    sending_device_id: str | None,
    proven_recovery: RoomHistoryRecovery | None = None,
    receipt_encrypted: bool | None = None,
) -> MatrixDelivery | None:
    """Freeze one delivery and atomically record its first device intent.

    The conditional update is the PostgreSQL-safe claim winner: only its caller
    sees ``attempted=False``. It also records that winner's device before a
    process can die between this commit and the send. Later claims preserve the
    original marker so a changed device still owes history reconciliation.

    INITIAL and FINAL are also one durable ordering decision. An unattempted
    INITIAL is withdrawn once FINAL exists. An attempted, unacknowledged
    INITIAL is different: Matrix may still accept it, so FINAL cannot be
    offered under its distinct transaction ID until retrying INITIAL has
    resolved that unknown outcome. Locking the INITIAL row makes those
    checks atomic with both claiming and insertion on PostgreSQL as well as
    SQLite.
    """
    if stage is not DeliveryStage.INITIAL:
        _lock_delivery_stages(transaction, principal_id, delivery_id)
    # Lock the current row as well: a concurrent enqueue could otherwise replace
    # its materialized payload with a new response intent before the claim writes.
    current = transaction.fetchone(
        """
        UPDATE matrix_delivery_outbox SET attempted = attempted
        WHERE principal_id = ? AND delivery_id = ? AND stage = ?
        RETURNING attempted, retired, permanent_failure_reason, edits_event_id, edit_target_pending, reply_id,
                  payload_json IS NOT NULL AS materialized, event_type
        """,
        (principal_id, delivery_id, stage.value),
    )
    if current is None or bool(current["retired"]) or current["permanent_failure_reason"] is not None:
        return None
    if (
        stage is DeliveryStage.INITIAL
        and not current["attempted"]
        and _delete_superseded_initial(transaction, principal_id, delivery_id=delivery_id)
    ):
        return None
    if not current["materialized"]:
        return None
    if current["reply_id"] is not None and bool(current["edit_target_pending"]):
        target = _resolve_reply_edit_target(
            transaction,
            principal_id,
            delivery_id=delivery_id,
            stage=stage,
            reply_id=str(current["reply_id"]),
        )
        if target is None:
            return None
        current = {**current, "edits_event_id": target, "edit_target_pending": 0}
    current_edits_event_id = current["edits_event_id"]
    if stage is DeliveryStage.FINAL and bool(current["edit_target_pending"]):
        initial = transaction.fetchone(
            """
            SELECT acknowledged_event_id FROM matrix_delivery_outbox
            WHERE principal_id = ? AND delivery_id = ? AND stage = ?
            """,
            (principal_id, delivery_id, DeliveryStage.INITIAL.value),
        )
        if initial is None or initial["acknowledged_event_id"] is None:
            return None
        current_edits_event_id = initial["acknowledged_event_id"]
        transaction.execute(
            """
            UPDATE matrix_delivery_outbox
            SET edits_event_id = ?, edit_target_pending = 0
            WHERE principal_id = ? AND delivery_id = ? AND stage = ?
            """,
            (current_edits_event_id, principal_id, delivery_id, DeliveryStage.FINAL.value),
        )
    if stage is DeliveryStage.FINAL and current_edits_event_id is None:
        unresolved_initial = transaction.fetchone(
            """
            SELECT 1 AS present FROM matrix_delivery_outbox
            WHERE principal_id = ? AND delivery_id = ? AND stage = ?
              AND attempted = 1 AND acknowledged_event_id IS NULL
              AND retired = 0 AND permanent_failure_reason IS NULL
            """,
            (principal_id, delivery_id, DeliveryStage.INITIAL.value),
        )
        if unresolved_initial is not None:
            return None
    result_json = None
    if current["event_type"] == INTERACTIVE_ANSWER_EVENT_TYPE:
        receipt = load(transaction, principal_id, delivery_id=delivery_id, stage=stage)
        assert receipt is not None, "the receipt row is locked"
        if not _receipt_claim_allowed(transaction, principal_id, receipt, proven_recovery, receipt_encrypted):
            return None
        # Before the first attempt this is a floor. Freeze the actual send endpoint with that attempt.
        result_json = (
            canonical_json({**(receipt.result or {}), "require_encryption": receipt_encrypted})
            if receipt_encrypted is not None
            else None
        )
    marked = transaction.fetchone(
        """
        UPDATE matrix_delivery_outbox SET attempted = 1, sending_device_id = ?, result_json = COALESCE(?, result_json)
        WHERE principal_id = ? AND delivery_id = ? AND stage = ? AND attempted = 0
        RETURNING delivery_id
        """,
        (sending_device_id, result_json, principal_id, delivery_id, stage.value),
    )
    delivery = load(transaction, principal_id, delivery_id=delivery_id, stage=stage)
    return None if delivery is None else replace(delivery, attempted=marked is None)


def _receipt_claim_allowed(
    transaction: Transaction,
    principal_id: str,
    receipt: MatrixDelivery,
    proven_recovery: RoomHistoryRecovery | None,
    receipt_encrypted: bool | None,
) -> bool:
    """Require current prompt and encryption evidence before marking a receipt attempted."""
    from .journal import room_history_recovery  # noqa: PLC0415 - journal imports the outbox

    if receipt.resolved:
        return True
    if _receipt_prompt_redacted(transaction, receipt):
        retire(
            transaction,
            principal_id,
            delivery_id=receipt.delivery_id,
            stage=receipt.stage,
            room_id=receipt.room_id,
            membership_epoch=receipt.membership_epoch,
        )
        return False
    if receipt.membership_epoch != current_membership_epoch(transaction, principal_id, receipt.room_id):
        return True  # The worker only reconciles a stale membership; it never sends.
    if not receipt.attempted:
        requires_encryption = (receipt.result or {}).get("require_encryption") is True
        if receipt_encrypted is None or (requires_encryption and not receipt_encrypted):
            return False
    recovery = room_history_recovery(transaction, principal_id, receipt.room_id)
    return recovery is None or recovery == proven_recovery


def _receipt_prompt_redacted(transaction: Transaction, delivery: MatrixDelivery) -> bool:
    """A tombstone from any observer blocks publication, without changing the answer turn."""
    payload = delivery.payload or {}
    relation = payload.get("m.relates_to")
    question_id = relation.get("event_id") if isinstance(relation, Mapping) else None
    revision_id = payload.get("revision_event_id")
    tombstone = transaction.fetchone(
        "SELECT 1 FROM event_redactions WHERE room_id = ? AND event_id IN (?, ?) LIMIT 1",
        (
            delivery.room_id,
            question_id if isinstance(question_id, str) else None,
            revision_id if isinstance(revision_id, str) else None,
        ),
    )
    return tombstone is not None


def record_matrix_delivery_device(
    transaction: Transaction,
    principal_id: str,
    *,
    delivery_id: str,
    stage: DeliveryStage,
    device_id: str | None,
) -> None:
    """Record the device whose transaction-ID namespace is about to be used.

    Committed before the network call, for the reason ``attempted`` is: a crash
    mid-send has to leave behind the fact that this device may already hold the
    ID, so the next attempt resends rather than reading the room.

    Only ever called on the path that is about to send. A pass that could not
    determine whether an earlier device's answer reached the room leaves the
    marker alone, so the lookup stays owed.
    """
    transaction.execute(
        """
        UPDATE matrix_delivery_outbox SET sending_device_id = ?
        WHERE principal_id = ? AND delivery_id = ? AND stage = ?
        """,
        (device_id, principal_id, delivery_id, stage.value),
    )


def record_sent_prompt_event(
    transaction: Transaction,
    principal_id: str,
    *,
    delivery_id: str,
    stage: DeliveryStage,
    event_id: str,
) -> None:
    """Make a newly sent prompt discoverable without binding or settling the delivery."""
    transaction.execute(
        """
        UPDATE matrix_delivery_outbox SET sent_prompt_event_id = ?
        WHERE principal_id = ? AND delivery_id = ? AND stage = ? AND edits_event_id IS NULL
          AND attempted = 1 AND retired = 0 AND acknowledged_event_id IS NULL AND permanent_failure_reason IS NULL
        """,
        (event_id, principal_id, delivery_id, stage.value),
    )


def acknowledge(
    transaction: Transaction,
    principal_id: str,
    *,
    delivery_id: str,
    stage: DeliveryStage,
    event_id: str,
) -> bool:
    """Record the Matrix event a claimed delivery produced, if nothing else has.

    Returns whether this call is the one that bound the row. Acknowledgement is
    first-writer-wins, so a second caller for the same delivery changes nothing
    here -- and anything it wanted to write *beside* the acknowledgement must
    not be written either. A losing caller that carried on would leave the row
    naming one event and whatever it wrote naming another.

    The conditional update reports its own ownership through ``RETURNING``,
    which is the only way this answer is trustworthy. Reading the column first
    and then updating it looks equivalent and is not: both readers can see a
    null, and the loser's update then matches zero rows while it still believes
    it won.

    Two callers for one row is ordinary, not exotic, and does not need a second
    process to arrive at. ``_recover_unacknowledged_matrix_deliveries`` runs after
    every sync response and flushes each unacknowledged row, while the live
    turn that owns that row is still inside its own flush -- the row stays
    unacknowledged across the network send, and nothing excludes the two. Two
    stores over one PostgreSQL database reach it as well, and that is how it
    was reproduced: both returned success, the outbox named the first event and
    the terminal record named the second. Only the writing statement knows
    whether it wrote.
    """
    bound = transaction.fetchone(
        """
        UPDATE matrix_delivery_outbox
        SET acknowledged_event_id = ?, permanent_failure_reason = NULL
        WHERE principal_id = ? AND delivery_id = ? AND stage = ? AND acknowledged_event_id IS NULL
        RETURNING delivery_id
        """,
        (event_id, principal_id, delivery_id, stage.value),
    )
    if bound is not None and stage is DeliveryStage.INITIAL:
        # The event now shows the approval card this delivery carries, if any.
        transaction.execute(
            """
            INSERT INTO approval_card_events (principal_id, card_event_id, delivery_id)
            SELECT principal_id, ?, delivery_id FROM approval_cards
            WHERE principal_id = ? AND delivery_id = ?
            ON CONFLICT (principal_id, card_event_id) DO NOTHING
            """,
            (event_id, principal_id, delivery_id),
        )
        _signal_shown_request_card(transaction, principal_id, delivery_id=delivery_id, event_id=event_id)
        # A reply row takes its edit target from its reply when it is claimed.
        transaction.execute(
            """
            UPDATE matrix_delivery_outbox
            SET edits_event_id = ?, edit_target_pending = 0, permanent_failure_reason = NULL
            WHERE principal_id = ? AND delivery_id = ? AND stage = ?
              AND attempted = 0
              AND edit_target_pending = 1
              AND reply_id IS NULL
            """,
            (event_id, principal_id, delivery_id, DeliveryStage.FINAL.value),
        )
    return bound is not None


def _signal_shown_request_card(transaction: Transaction, principal_id: str, *, delivery_id: str, event_id: str) -> None:
    """Signal the first showing of the request card this delivery carries, while its call is undecided."""
    row = transaction.fetchone(
        """
        SELECT cards.room_id, initial.payload_json, cards.sender_principal_id
        FROM approval_cards AS cards
        INNER JOIN matrix_delivery_outbox AS initial
          ON initial.principal_id = cards.principal_id
         AND initial.delivery_id = cards.delivery_id
         AND initial.stage = 'initial'
        JOIN approval_calls AS calls
          ON calls.owner_id = cards.owner_id
         AND calls.generation = cards.generation
         AND calls.tool_call_id = cards.tool_call_id
        WHERE cards.principal_id = ? AND cards.delivery_id = ? AND cards.kind = 'request' AND calls.decision IS NULL
        """,
        (principal_id, delivery_id),
    )
    if row is not None:
        approval_signals.shown(
            transaction,
            approval_signals.ShownCard(
                delivery_id,
                event_id,
                str(row["room_id"]),
                json.loads(row["payload_json"]),
                principal_id=principal_id,
                sender_principal_id=row["sender_principal_id"],
            ),
        )


def record_permanent_failure(
    transaction: Transaction,
    principal_id: str,
    *,
    delivery_id: str,
    stage: DeliveryStage,
    reason: str,
    expected_response_intent: Mapping[str, object] | None = None,
) -> tuple[tuple[tuple[str, DeliveryStage], ...], str | None]:
    """Stop retrying one refused immutable payload.

    Returns the rows this call failed (the row itself, then the rows waiting
    on a refused create), and any concurrent ACK.
    """
    if not reason:
        msg = "A permanent Matrix delivery failure requires a reason"
        raise ValueError(msg)
    intent = None if expected_response_intent is None else canonical_json(expected_response_intent)
    failed = transaction.fetchone(
        """
        UPDATE matrix_delivery_outbox SET permanent_failure_reason = ?
        WHERE principal_id = ? AND delivery_id = ? AND stage = ?
          AND acknowledged_event_id IS NULL AND retired = 0
          AND permanent_failure_reason IS NULL
          AND (CAST(? AS TEXT) IS NULL OR (attempted = 0 AND payload_json IS NULL AND response_intent_json = ?))
        RETURNING delivery_id
        """,
        (reason, principal_id, delivery_id, stage.value, intent, intent),
    )
    failed_rows: list[tuple[str, DeliveryStage]] = []
    if failed is not None:
        failed_rows.append((delivery_id, stage))
    if failed is not None and stage is DeliveryStage.INITIAL:
        cascaded_final = transaction.fetchall(
            """
            UPDATE matrix_delivery_outbox
            SET permanent_failure_reason = ?
            WHERE principal_id = ? AND delivery_id = ? AND stage = ?
              AND acknowledged_event_id IS NULL AND retired = 0
              AND edit_target_pending = 1 AND permanent_failure_reason IS NULL
            RETURNING delivery_id
            """,
            (
                f"required edit target was permanently refused: {reason}",
                principal_id,
                delivery_id,
                DeliveryStage.FINAL.value,
            ),
        )
        failed_rows.extend((str(row["delivery_id"]), DeliveryStage.FINAL) for row in cascaded_final)
        # The reply's non-terminal rows waiting on this create can never land either.
        cascaded_edits = transaction.fetchall(
            """
            UPDATE matrix_delivery_outbox
            SET permanent_failure_reason = ?
            WHERE principal_id = ? AND stage = ? AND edit_target_pending = 1
              AND acknowledged_event_id IS NULL AND retired = 0 AND permanent_failure_reason IS NULL
              AND reply_id = (
                SELECT reply_id FROM matrix_delivery_outbox
                WHERE principal_id = ? AND delivery_id = ? AND stage = ?
              )
            RETURNING delivery_id
            """,
            (
                f"required edit target was permanently refused: {reason}",
                principal_id,
                DeliveryStage.EDIT.value,
                principal_id,
                delivery_id,
                DeliveryStage.INITIAL.value,
            ),
        )
        failed_rows.extend((str(row["delivery_id"]), DeliveryStage.EDIT) for row in cascaded_edits)
    row = transaction.fetchone(
        """
        SELECT acknowledged_event_id FROM matrix_delivery_outbox
        WHERE principal_id = ? AND delivery_id = ? AND stage = ?
        """,
        (principal_id, delivery_id, stage.value),
    )
    if row is None or row["acknowledged_event_id"] is None:
        return tuple(failed_rows), None
    return tuple(failed_rows), str(row["acknowledged_event_id"])


def delivery_ownership(
    transaction: Transaction,
    principal_id: str,
    *,
    delivery_id: str,
    stage: DeliveryStage,
) -> tuple[str, int] | None:
    """Return one delivery's room and frozen membership, if the row exists."""
    row = transaction.fetchone(
        """
        SELECT room_id, membership_epoch FROM matrix_delivery_outbox
        WHERE principal_id = ? AND delivery_id = ? AND stage = ?
        """,
        (principal_id, delivery_id, stage.value),
    )
    if row is None:
        return None
    return str(row["room_id"]), int(row["membership_epoch"])


def turn_ownership(
    transaction: Transaction,
    principal_id: str,
    *,
    delivery_id: str,
) -> tuple[str, int] | None:
    """Return the room and membership shared by one delivery's stages."""
    row = transaction.fetchone(
        """
        SELECT room_id, membership_epoch FROM matrix_delivery_outbox
        WHERE principal_id = ? AND delivery_id = ?
        LIMIT 1
        """,
        (principal_id, delivery_id),
    )
    if row is None:
        return None
    return str(row["room_id"]), int(row["membership_epoch"])


def _projection_ownership(
    transaction: Transaction,
    principal_id: str,
    *,
    delivery_id: str,
    stage: DeliveryStage,
) -> tuple[str, int] | None:
    """Lock one delivery and return its projection owner unless it was retired."""
    row = transaction.fetchone(
        """
        UPDATE matrix_delivery_outbox SET retired = retired
        WHERE principal_id = ? AND delivery_id = ? AND stage = ?
        RETURNING room_id, membership_epoch, retired
        """,
        (principal_id, delivery_id, stage.value),
    )
    if row is None or bool(row["retired"]):
        return None
    return str(row["room_id"]), int(row["membership_epoch"])


def claim_active_delivery_ownership(
    transaction: Transaction,
    principal_id: str,
    *,
    delivery_id: str,
    stage: DeliveryStage,
    expected_room_id: str | None = None,
) -> tuple[str, int] | None:
    """Claim one delivery's membership and row while both remain current."""
    ownership = delivery_ownership(
        transaction,
        principal_id,
        delivery_id=delivery_id,
        stage=stage,
    )
    if ownership is None:
        return None
    room_id, membership_epoch = ownership
    if expected_room_id is not None and room_id != expected_room_id:
        return None
    membership_is_current = claim_membership_epoch(
        transaction,
        principal_id,
        room_id=room_id,
        expected_membership_epoch=membership_epoch,
    )
    locked_ownership = _projection_ownership(
        transaction,
        principal_id,
        delivery_id=delivery_id,
        stage=stage,
    )
    return ownership if membership_is_current and locked_ownership == ownership else None


def event_belongs_to_membership(
    transaction: Transaction,
    principal_id: str,
    *,
    room_id: str,
    event_id: str,
    membership_epoch: int,
    sender: str,
    transaction_id: str | None = None,
    content: Mapping[str, object] | None = None,
) -> bool:
    """Return whether a delivery event belongs to this room membership."""
    delivery: Row | None = None
    delivery_identity = _delivery_identity(content)
    sender_owns_principal = matrix_user_of_principal(principal_id) == sender
    if delivery_identity is not None and sender_owns_principal:
        marked_principal, delivery_id, stage = delivery_identity
        if marked_principal == principal_id:
            delivery = transaction.fetchone(
                """
                SELECT delivery_id, stage, room_id, membership_epoch FROM matrix_delivery_outbox
                WHERE principal_id = ? AND delivery_id = ? AND stage = ?
                """,
                (principal_id, delivery_id, stage.value),
            )
            if delivery is not None and str(delivery["room_id"]) != room_id:
                delivery = None
    if delivery is None and sender_owns_principal:
        delivery = transaction.fetchone(
            """
            SELECT delivery_id, stage, room_id, membership_epoch FROM matrix_delivery_outbox
            WHERE principal_id = ? AND room_id = ? AND acknowledged_event_id = ?
            LIMIT 1
            """,
            (principal_id, room_id, event_id),
        )
    if delivery is None and sender_owns_principal and transaction_id is not None:
        delivery = transaction.fetchone(
            """
            SELECT delivery_id, stage, room_id, membership_epoch FROM matrix_delivery_outbox
            WHERE principal_id = ? AND room_id = ? AND transaction_id = ?
            LIMIT 1
            """,
            (principal_id, room_id, transaction_id),
        )
    if delivery is None:
        return True
    owner = claim_active_delivery_ownership(
        transaction,
        principal_id,
        delivery_id=str(delivery["delivery_id"]),
        stage=DeliveryStage(str(delivery["stage"])),
        expected_room_id=room_id,
    )
    return owner == (room_id, membership_epoch)


def unacknowledged(
    transaction: Transaction,
    principal_id: str,
    *,
    limit: int,
    event_type: str,
    after: tuple[int, str, str] | None = None,
) -> tuple[MatrixDelivery | UnreadableMatrixDelivery, ...]:
    """Return deliveries that may or may not have reached Matrix, oldest first.

    ``after`` resumes past a row already visited, in the same order the scan
    uses. A failed delivery stays unacknowledged on purpose, so without a
    cursor a page of failures is re-read forever and nothing behind it is ever
    attempted.
    """
    # delivery_id and stage shipped as unpinned TEXT and cannot be retyped without
    # rewriting the table, so the byte-order pin goes on the comparison itself.
    # Without it a server whose collation is not byte order sorts these
    # differently from the cursor's own comparison, and the scan skips rows or
    # revisits them.
    cursor_clause = "" if after is None else " AND (created_at_ns, delivery_id/*bytes*/, stage/*bytes*/) > (?, ?, ?)"
    cursor_params: tuple[object, ...] = () if after is None else after
    rows = transaction.fetchall(
        f"""
        SELECT {_OUTBOX_COLUMNS} FROM matrix_delivery_outbox
        WHERE principal_id = ? AND event_type = ?
          AND acknowledged_event_id IS NULL AND retired = 0
          AND permanent_failure_reason IS NULL{cursor_clause}
        ORDER BY created_at_ns, delivery_id/*bytes*/, stage/*bytes*/
        LIMIT ?
        """,  # noqa: S608 - a fixed column list and a fixed clause, not input
        (principal_id, event_type, *cursor_params, limit),
    )
    return tuple(_recovery_delivery(row) for row in rows)


_PROMPT_PAYLOAD_PATTERN = f'%"{INTERACTIVE_PROMPT_KEY}"%'
# Keep room_id as a filter on the question lookup. Otherwise SQLite prefers the
# room/revision index and walks the room instead of seeking the question ID.
_PROMPT_TARGET = "COALESCE(delivery.edits_event_id, delivery.sent_prompt_event_id)"
_PENDING_PROMPT_DELIVERY = """
    delivery.event_type = 'm.room.message'
    AND delivery.attempted = 1 AND delivery.retired = 0 AND delivery.acknowledged_event_id IS NULL
    AND delivery.permanent_failure_reason IS NULL
    AND (
        delivery.payload_json LIKE ?
        OR (delivery.edits_event_id IS NOT NULL AND EXISTS (
            SELECT 1 FROM interactive_questions AS question
            WHERE question.principal_id = delivery.principal_id
              AND question.question_event_id = delivery.edits_event_id
              AND (question.room_id = delivery.room_id) IS TRUE
        ))
    )
"""


def pending_prompt_owners(transaction: Transaction, *, target_event_id: str) -> tuple[Row, ...]:
    """Find up to two candidate owners and any projected timestamps for this pending prompt target."""
    return transaction.fetchall(
        f"""
        SELECT DISTINCT delivery.principal_id, delivery.room_id, vm.created_ts, vm.revision_ts, vm.revision_event_id
        FROM matrix_delivery_outbox AS delivery
        JOIN room_membership AS membership
          ON membership.principal_id = delivery.principal_id AND membership.room_id = delivery.room_id
         AND membership.membership_epoch = delivery.membership_epoch AND membership.departure_fenced = 0
        LEFT JOIN visible_messages AS vm
          ON vm.principal_id = delivery.principal_id AND vm.room_id = delivery.room_id
         AND vm.logical_event_id = ? AND vm.membership_epoch = delivery.membership_epoch
        WHERE {_PROMPT_TARGET} = ? AND {_PENDING_PROMPT_DELIVERY}
        LIMIT 2
        """,  # noqa: S608 - fixed predicate, not input
        (target_event_id, target_event_id, _PROMPT_PAYLOAD_PATTERN),
    )


def has_attempted_unacknowledged_prompt_delivery(
    transaction: Transaction,
    principal_id: str,
    *,
    room_id: str,
    membership_epoch: int,
    target_event_id: str | None = None,
    thread_id: str | None | object = _UNSET_THREAD,
    oldest_question_event_id: str | None = None,
    allow_unbound_create: bool = True,
) -> bool:
    """Return whether unresolved delivery could affect a prompt target, thread, or the whole membership."""
    scope = ""
    scope_params: tuple[str, ...] = ()
    if target_event_id is not None:
        if allow_unbound_create:
            # An unbound create cannot be a different event we already projected.
            scope = f"""
            AND (
              {_PROMPT_TARGET} = ?
              OR ({_PROMPT_TARGET} IS NULL AND NOT EXISTS (
                  SELECT 1 FROM visible_messages AS vm
                  WHERE vm.principal_id = delivery.principal_id AND vm.room_id = delivery.room_id
                    AND vm.logical_event_id = ?
              ))
            )
            """  # noqa: S608 - fixed target expression
            scope_params = (target_event_id, target_event_id)
        else:
            scope = f"AND {_PROMPT_TARGET} = ?"
            scope_params = (target_event_id,)
    elif thread_id is not _UNSET_THREAD:
        # Replacements keep the original message's thread. The stored delivery target can differ from that
        # projection (e.g. a hook overrode the original relation), so fall back to it only without a projection.
        scope = """
          AND COALESCE((
              SELECT vm.thread_id FROM visible_messages AS vm
              WHERE vm.principal_id = delivery.principal_id AND vm.room_id = delivery.room_id
                AND vm.logical_event_id = delivery.edits_event_id
          ), delivery.thread_id) = ?
        """
        scope_params = (encode_thread_id(cast("str | None", thread_id)),)
        if oldest_question_event_id is not None:
            # A numeric answer selects the oldest prompt. Its edits and pending creates can still change that choice.
            scope += " AND (delivery.edits_event_id IS NULL OR delivery.edits_event_id = ?)"
            scope_params += (oldest_question_event_id,)
    row = transaction.fetchone(
        f"""
        SELECT 1 AS present FROM matrix_delivery_outbox AS delivery
        WHERE principal_id = ? AND room_id = ? AND membership_epoch = ?
          AND {_PENDING_PROMPT_DELIVERY}
          {scope}
        LIMIT 1
        """,  # noqa: S608 - fixed predicate and scope clauses, not input
        (principal_id, room_id, membership_epoch, _PROMPT_PAYLOAD_PATTERN, *scope_params),
    )
    return row is not None


def load(
    transaction: Transaction,
    principal_id: str,
    *,
    delivery_id: str,
    stage: DeliveryStage,
) -> MatrixDelivery | None:
    """Return one delivery without claiming it."""
    row = transaction.fetchone(
        f"""
        SELECT {_OUTBOX_COLUMNS} FROM matrix_delivery_outbox
        WHERE principal_id = ? AND delivery_id = ? AND stage = ?
        """,  # noqa: S608 - a fixed column list, not interpolated input
        (principal_id, delivery_id, stage.value),
    )
    return None if row is None else _delivery(row)


def retire_unattempted_intent(
    transaction: Transaction,
    principal_id: str,
    *,
    delivery_id: str,
    stage: DeliveryStage,
    membership_epoch: int,
) -> bool:
    """Retire a stale intent only if it still cannot have produced a Matrix event."""
    retired = transaction.fetchone(
        """
        UPDATE matrix_delivery_outbox SET retired = 1
        WHERE principal_id = ? AND delivery_id = ? AND stage = ? AND membership_epoch = ?
          AND attempted = 0 AND payload_json IS NULL AND retired = 0
          AND acknowledged_event_id IS NULL AND permanent_failure_reason IS NULL
        RETURNING delivery_id
        """,
        (principal_id, delivery_id, stage.value, membership_epoch),
    )
    return retired is not None


def retire(
    transaction: Transaction,
    principal_id: str,
    *,
    delivery_id: str,
    stage: DeliveryStage,
    room_id: str,
    membership_epoch: int,
) -> MatrixDelivery | None:
    """Retire one obsolete delivery and return its concurrent durable outcome."""
    row = transaction.fetchone(
        f"""
        UPDATE matrix_delivery_outbox SET attempted = attempted
        WHERE principal_id = ? AND delivery_id = ? AND stage = ?
        RETURNING {_OUTBOX_COLUMNS}
        """,  # noqa: S608 - a fixed column list, not interpolated input
        (principal_id, delivery_id, stage.value),
    )
    if row is None:
        return None
    delivery = _delivery(row)
    if delivery.room_id != room_id or delivery.membership_epoch != membership_epoch:
        msg = f"Delivery owner changed while retiring {delivery_id!r}/{stage.value!r}"
        raise RuntimeError(msg)
    if delivery.acknowledged_event_id is not None:
        return delivery
    transaction.execute(
        """
        UPDATE matrix_delivery_outbox SET retired = 1
        WHERE principal_id = ? AND delivery_id = ? AND stage = ?
        """,
        (principal_id, delivery_id, stage.value),
    )
    return replace(delivery, retired=True)


def _outbox_json_object(row: Row, column: str) -> dict[str, object] | None:
    raw = row[column]
    if raw is None:
        return None
    value = json.loads(raw)
    if not isinstance(value, dict):
        msg = f"Outbox {column} for delivery {row['delivery_id']!r} is not an object"
        raise TypeError(msg)
    return value


def _delivery(row: Row) -> MatrixDelivery:
    return MatrixDelivery(
        delivery_id=row["delivery_id"],
        stage=DeliveryStage(row["stage"]),
        event_type=row["event_type"],
        room_id=row["room_id"],
        membership_epoch=int(row["membership_epoch"]),
        thread_id=decode_thread_id(row["thread_id"]),
        transaction_id=row["transaction_id"],
        payload=_outbox_json_object(row, "payload_json"),
        response_intent=_outbox_json_object(row, "response_intent_json"),
        edits_event_id=row["edits_event_id"],
        edit_target_pending=bool(row["edit_target_pending"]),
        acknowledged_event_id=row["acknowledged_event_id"],
        created_at_ns=int(row["created_at_ns"]),
        result=_outbox_json_object(row, "result_json"),
        attempted=bool(row["attempted"]),
        retired=bool(row["retired"]),
        permanent_failure_reason=row["permanent_failure_reason"],
        sending_device_id=row["sending_device_id"],
        reply_id=row["reply_id"],
        span_id=row["span_id"],
        reply_sequence=None if row["reply_sequence"] is None else int(row["reply_sequence"]),
        reply_row=None if row["reply_row_json"] is None else _reply_row(str(row["reply_row_json"])),
    )


def _reply_row_json(facts: ReplyRowFacts) -> str:
    return canonical_json({"placeholder_only": facts.placeholder_only})


def _reply_row(stored: str) -> ReplyRowFacts:
    data = json.loads(stored)
    new_text = data.get("new_text")
    return ReplyRowFacts(
        placeholder_only=data.get("placeholder_only") is True,
        new_text=new_text if isinstance(new_text, str) else None,
    )


def unresolved_reply_rows(
    transaction: Transaction,
    principal_id: str,
    reply_id: str,
    *,
    before_sequence: int | None = None,
) -> tuple[tuple[str, DeliveryStage], ...]:
    """Return a reply's rows whose Matrix outcome is unknown, in write order.

    Every durable write of one reply takes the next value of its write
    sequence, so sending in this order is sending in the order the reply's
    spans decided them, across all of its delivery ids.
    """
    bound = "" if before_sequence is None else " AND reply_sequence < ?"
    rows = transaction.fetchall(
        f"""
        SELECT delivery_id, stage FROM matrix_delivery_outbox
        WHERE principal_id = ? AND reply_id = ?
          AND acknowledged_event_id IS NULL AND retired = 0 AND permanent_failure_reason IS NULL{bound}
        ORDER BY reply_sequence
        """,  # noqa: S608 - a fixed clause, not input
        (principal_id, reply_id, *(() if before_sequence is None else (before_sequence,))),
    )
    return tuple((str(row["delivery_id"]), DeliveryStage(str(row["stage"]))) for row in rows)


def _recovery_delivery(row: Row) -> MatrixDelivery | UnreadableMatrixDelivery:
    """Decode one recovery row without hiding later durable debt behind it."""
    try:
        return _delivery(row)
    except (json.JSONDecodeError, TypeError) as exc:
        return UnreadableMatrixDelivery(
            delivery_id=str(row["delivery_id"]),
            stage=DeliveryStage(row["stage"]),
            room_id=str(row["room_id"]),
            created_at_ns=int(row["created_at_ns"]),
            error=str(exc),
        )
