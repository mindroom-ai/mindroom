"""Terminal approval transactions, including edits, continuation wakeups, and departure fences."""

from __future__ import annotations

import time
from dataclasses import replace
from typing import TYPE_CHECKING, cast

from mindroom.tool_approval_grants import EXACT_ARGUMENTS

from . import approval_cards, approval_continuations, approval_signals
from .approval_calls import CallKey

if TYPE_CHECKING:
    from .approval_calls import DecisionStatus, OwnerKind
    from .approval_cards import ApprovalDecisionMetadata, RecordedApprovalDecision
    from .backend import Transaction

__all__ = ["deny_for_departed_card_owner", "deny_pending", "expire_for_departed_responder", "resolve_call"]


def resolve_call(
    transaction: Transaction,
    call: CallKey,
    *,
    requested: DecisionStatus,
    reason: str | None,
    metadata: ApprovalDecisionMetadata | None,
    grant_id: str | None = None,
    now_ns: int | None = None,
) -> RecordedApprovalDecision:
    """Decide one call unless it is decided already, and queue its live request card's terminal edit.

    A reply-owned call is decided only while its paused reply is ``waiting`` or
    ``failing`` at the call's generation, and a failing reply turns an approval
    into a denial. The deadline always wins, judged at ``now_ns`` when a caller
    already judged the call's eligibility at that instant. A paused reply whose
    calls are all decided becomes ready once its publication lease is released.
    """
    owner = transaction.fetchone(
        "SELECT owner_kind FROM approval_calls WHERE owner_id = ? AND generation = ? AND tool_call_id = ?",
        (call.owner_id, call.generation, call.tool_call_id),
    )
    if owner is None:
        return approval_cards.RecordedApprovalDecision(resolution=None)
    owner_kind = cast("OwnerKind", str(owner["owner_kind"]))
    if owner_kind == "reply":
        # A failure fence and a decision can arrive through different stores.
        # Lock their paused reply before trusting its state, then the call.
        transaction.execute(
            "UPDATE approval_continuations SET state = state WHERE approval_id = ?",
            (call.owner_id,),
        )
    transaction.execute(
        "UPDATE approval_calls SET decision = decision WHERE owner_id = ? AND generation = ? AND tool_call_id = ?",
        (call.owner_id, call.generation, call.tool_call_id),
    )
    row = transaction.fetchone(
        """
        SELECT calls.expires_at_ns, calls.decision,
               continuations.principal_id AS continuation_principal_id, continuations.state,
               continuations.generation AS continuation_generation,
               continuations.failure_kind, continuations.failure_detail
        FROM approval_calls AS calls
        LEFT JOIN approval_continuations AS continuations
          ON calls.owner_kind = 'reply' AND continuations.approval_id = calls.owner_id
        WHERE calls.owner_id = ? AND calls.generation = ? AND calls.tool_call_id = ?
        """,
        (call.owner_id, call.generation, call.tool_call_id),
    )
    assert row is not None, "a call locked in this transaction exists"
    card = approval_cards.request_card(transaction, call)
    delivery_id = None if card is None else card.delivery_id
    card_event_id = None if card is None else card.card_event_id
    if row["decision"] is not None:
        return approval_cards.RecordedApprovalDecision(
            resolution=None if card is None else approval_cards.terminal_resolution(transaction, card),
            delivery_id=delivery_id,
            card_event_id=card_event_id,
        )
    if owner_kind == "reply" and (
        row["state"] not in {"waiting", "failing"} or int(row["continuation_generation"]) != call.generation
    ):
        return approval_cards.RecordedApprovalDecision(resolution=None)
    # Only a paused reply joins a continuation, so only a reply-owned call can carry a failure.
    failure = approval_continuations.failure_of_row(row)
    now = time.time_ns() if now_ns is None else now_ns
    decision, decision_reason = _effective_decision(
        requested=requested,
        reason=reason,
        expired=now >= int(row["expires_at_ns"]),
        failure_reason=None if failure is None else failure.reason,
    )
    decided_by = metadata.resolved_by if metadata is not None and decision == requested else None
    approved_scope = (
        (None if metadata is None else metadata.scheduled_scope) or EXACT_ARGUMENTS
        if owner_kind == "scheduled" and decision == "approved" and decided_by is not None
        else None
    )
    transaction.execute(
        """
        UPDATE approval_calls
        SET decision = ?, reason = ?, resolved_by = ?, resolved_at_ns = ?, approved_scope = ?, grant_id = ?
        WHERE owner_id = ? AND generation = ? AND tool_call_id = ? AND decision IS NULL
        """,
        (
            decision,
            decision_reason,
            decided_by,
            now,
            approved_scope,
            grant_id if decision == "approved" else None,
            call.owner_id,
            call.generation,
            call.tool_call_id,
        ),
    )
    resolution = None
    decided_card = None
    if card is not None:
        resolution = approval_cards.queue_terminal_edit(
            transaction,
            card,
            status=decision,
            reason=decision_reason,
            metadata=metadata if decision == requested else None,
        )
        decided_card = approval_signals.DecidedCard(
            card.delivery_id,
            card.card_event_id,
            card.room_id,
            status=decision,
            reason=decision_reason,
            resolved_by=decided_by,
            created_grant=decided_by is not None and "auto_approval" in resolution,
            payload=approval_cards.decode_object_payload(card.payload_json, description="approval card"),
            principal_id=card.principal_id,
            sender_principal_id=card.sender_principal_id,
        )
    # Its waiter wakes, and its card's terminal edit is sent, as this commits, whoever decided it.
    approval_signals.decided(transaction, call, decided_card)
    recorded = approval_cards.RecordedApprovalDecision(
        resolution=resolution,
        recorded_status=decision,
        delivery_id=delivery_id,
        card_event_id=card_event_id,
    )
    if owner_kind != "reply":
        return recorded
    continuation_principal_id = str(row["continuation_principal_id"])
    ready = transaction.fetchone(
        """
        UPDATE approval_continuations SET state = 'ready'
        WHERE principal_id = ? AND approval_id = ? AND generation = ? AND state = 'waiting'
          AND runtime_generation IS NULL
          AND NOT EXISTS (
              SELECT 1 FROM approval_calls
              WHERE owner_id = ? AND generation = ? AND decision IS NULL
          )
        RETURNING approval_id
        """,
        (continuation_principal_id, call.owner_id, call.generation, call.owner_id, call.generation),
    )
    continuation = approval_continuations.get(transaction, continuation_principal_id, approval_id=call.owner_id)
    assert continuation is not None, "a paused reply decided in this transaction exists"
    return replace(
        recorded,
        continuation_ready=ready is not None,
        continuation_entity_name=continuation.entity_name,
        continuation_room_id=continuation.room_id,
        source_event_ids=continuation.source_event_ids,
    )


def _effective_decision(
    *,
    requested: DecisionStatus,
    reason: str | None,
    expired: bool,
    failure_reason: str | None,
) -> tuple[DecisionStatus, str | None]:
    """Apply the deadline and failure fences to one requested decision."""
    if expired:
        return "expired", approval_cards.TIMEOUT_REASON
    if requested == "expired":
        return "expired", reason or approval_cards.TIMEOUT_REASON
    if requested == "approved" and failure_reason is not None:
        return "denied", failure_reason
    return requested, reason


def deny_pending(transaction: Transaction, *, owner_id: str, reason: str) -> tuple[RecordedApprovalDecision, ...]:
    """Deny every pending call of one detached run, returning the decisions this recorded."""
    rows = transaction.fetchall(
        """
        SELECT tool_call_id FROM approval_calls
        WHERE owner_id = ? AND generation = 0 AND decision IS NULL
        ORDER BY tool_call_id/*bytes*/
        """,
        (owner_id,),
    )
    decisions = [
        resolve_call(
            transaction,
            CallKey.detached(owner_id, str(row["tool_call_id"])),
            requested="denied",
            reason=reason,
            metadata=None,
        )
        for row in rows
    ]
    return tuple(decision for decision in decisions if decision.recorded)


def deny_for_departed_card_owner(
    transaction: Transaction,
    sender_principal_id: str,
    *,
    room_id: str,
    reason: str,
) -> None:
    """Fail the paused replies a departed sender's cards wait on, and deny every call those cards show.

    A card never attempted is deleted outright; an attempted one keeps its
    terminal-edit debt, as the ledger that holds it never leaves a room.
    """
    # LEGACY_COMPAT: Approval cards the router sent, stored without a sender; see legacy_approval_records.py.
    failed = transaction.fetchall(
        """
        UPDATE approval_continuations
        SET state = 'failing', failure_kind = 'error', failure_detail = ?, runtime_generation = NULL
        WHERE state = 'waiting'
          AND EXISTS (
              SELECT 1 FROM approval_cards AS cards
              JOIN approval_calls AS calls
                ON calls.owner_id = cards.owner_id
               AND calls.generation = cards.generation
               AND calls.tool_call_id = cards.tool_call_id
              WHERE COALESCE(cards.sender_principal_id, cards.principal_id) = ? AND cards.room_id = ?
                AND cards.kind = 'request' AND cards.retired = 0
                AND calls.owner_kind = 'reply' AND calls.owner_id = approval_continuations.approval_id
                AND calls.decision IS NULL
          )
        RETURNING principal_id, approval_id
        """,
        (reason, sender_principal_id, room_id),
    )
    # A failing reply's sources are runnable again, and its own principal is not the one writing this.
    for row in failed:
        approval_signals.freed(transaction, str(row["principal_id"]), str(row["approval_id"]))
    # LEGACY_COMPAT: Approval cards the router sent, stored without a sender; see legacy_approval_records.py.
    rows = transaction.fetchall(
        """
        SELECT cards.principal_id, cards.delivery_id, cards.owner_id, cards.generation, cards.tool_call_id,
               initial.attempted
        FROM approval_cards AS cards
        JOIN matrix_delivery_outbox AS initial
          ON initial.principal_id = cards.principal_id
         AND initial.delivery_id = cards.delivery_id
         AND initial.stage = 'initial'
        WHERE COALESCE(cards.sender_principal_id, cards.principal_id) = ? AND cards.room_id = ?
          AND cards.kind = 'request' AND cards.retired = 0
        """,
        (sender_principal_id, room_id),
    )
    for row in rows:
        card_principal_id, delivery_id = str(row["principal_id"]), str(row["delivery_id"])
        resolve_call(
            transaction,
            CallKey.of_row(row),
            requested="denied",
            reason=reason,
            metadata=None,
        )
        if not bool(row["attempted"]):
            _delete_unattempted(transaction, card_principal_id, delivery_id)


def expire_for_departed_responder(
    transaction: Transaction,
    continuation_principal_id: str,
    *,
    room_id: str,
    reason: str,
) -> None:
    """Expire every call a departed responder's paused replies still wait on, keeping the router's terminal-edit debt."""
    # A decision locks its paused reply before the card delivery shared with
    # this cleanup. Keep the same order before fencing the deliveries and
    # deleting the paused reply, otherwise the two transactions can deadlock.
    transaction.execute(
        f"""
        UPDATE approval_continuations SET state = state
        WHERE principal_id = ?
          AND {approval_continuations.holds_source_in_room("approval_continuations")}
        """,  # noqa: S608 - a fixed SQL fragment, not input
        (continuation_principal_id, room_id),
    )
    rows = transaction.fetchall(
        f"""
        SELECT cards.principal_id, cards.delivery_id, cards.owner_id, cards.generation, cards.tool_call_id,
               initial.attempted
        FROM approval_cards AS cards
        JOIN approval_calls AS calls
          ON calls.owner_id = cards.owner_id
         AND calls.generation = cards.generation
         AND calls.tool_call_id = cards.tool_call_id
        JOIN approval_continuations AS continuations
          ON continuations.approval_id = calls.owner_id
        JOIN matrix_delivery_outbox AS initial
          ON initial.principal_id = cards.principal_id
         AND initial.delivery_id = cards.delivery_id
         AND initial.stage = 'initial'
        WHERE cards.kind = 'request' AND cards.retired = 0 AND calls.owner_kind = 'reply'
          AND continuations.principal_id = ?
          AND {approval_continuations.holds_source_in_room("continuations")}
        """,  # noqa: S608 - a fixed SQL fragment, not input
        (continuation_principal_id, room_id),
    )
    for row in rows:
        if not bool(row["attempted"]):
            _delete_unattempted(transaction, str(row["principal_id"]), str(row["delivery_id"]))
            continue
        resolve_call(
            transaction,
            CallKey.of_row(row),
            requested="expired",
            reason=reason,
            metadata=None,
        )


def _delete_unattempted(transaction: Transaction, principal_id: str, delivery_id: str) -> None:
    """Delete a card, its scope, and every stage that provably never reached Matrix."""
    for table in ("approval_cards", "approval_card_scopes"):
        transaction.execute(
            f"DELETE FROM {table} WHERE principal_id = ? AND delivery_id = ?",  # noqa: S608 - a fixed table list
            (principal_id, delivery_id),
        )
    transaction.execute(
        "DELETE FROM matrix_delivery_outbox WHERE principal_id = ? AND delivery_id = ? AND attempted = 0",
        (principal_id, delivery_id),
    )
