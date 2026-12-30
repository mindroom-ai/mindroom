"""Reserve pending approval cards, or let an existing timed grant decide the call at reservation."""

from __future__ import annotations

from typing import TYPE_CHECKING

from mindroom.tool_approval_grants import ApprovalGrantScope

from . import approval_calls, approval_cards, approval_continuations, approval_grants, membership_state

if TYPE_CHECKING:
    from collections.abc import Mapping

    from .approval_calls import CallKey, OwnerKind
    from .approval_cards import ApprovalCardReservation
    from .backend import Transaction

__all__ = ["reserve_detached_card", "reserve_reply_cards"]


def _reserve_card(
    transaction: Transaction,
    principal_id: str,
    *,
    call: CallKey,
    card: ApprovalCardReservation,
    scope: ApprovalGrantScope | None,
    room_id: str,
    thread_id: str | None,
    membership_epoch: int,
) -> None:
    """Reserve one call's request card, or the receipt of an active timed grant that approves it at once."""
    offer = (
        None if scope is None else approval_grants.offer(transaction, card, scope, membership_epoch=membership_epoch)
    )
    if offer is not None and approval_grants.apply_active(
        transaction,
        principal_id,
        call=call,
        offer=offer,
        room_id=room_id,
        thread_id=thread_id,
        membership_epoch=membership_epoch,
    ):
        return
    reserved = card if offer is None else offer.card
    approval_cards.reserve(
        transaction,
        principal_id,
        kind="request",
        call=call,
        delivery_id=reserved.delivery_id,
        event_type=reserved.event_type,
        payload=reserved.payload,
        room_id=room_id,
        thread_id=thread_id,
        membership_epoch=membership_epoch,
        approvable=reserved.approvable,
        sender_principal_id=card.sender_principal_id,
    )
    if offer is not None and offer.scope is not None:
        approval_grants.insert_scope(transaction, principal_id, delivery_id=card.delivery_id, scope=offer.scope)


def reserve_reply_cards(
    transaction: Transaction,
    card_principal_id: str,
    *,
    continuation_principal_id: str,
    continuation_id: str,
    expected_generation: int,
    cards: tuple[ApprovalCardReservation, ...],
) -> bool:
    """Reserve every undecided call's card of one paused generation and release its publication lease, atomically."""
    approval_grants.lock(transaction, card_principal_id)
    # Reservation and a failure fence can arrive through different stores.
    # Lock the paused reply before reading its publication lease so either
    # every card and activation wins, or the failure wins without orphan deliveries.
    continuation = approval_continuations.get_locked(
        transaction,
        continuation_principal_id,
        approval_id=continuation_id,
    )
    if (
        continuation is None
        or continuation.state != "waiting"
        or continuation.generation != expected_generation
        or continuation.runtime_generation is None
        or not cards
    ):
        return False
    required = approval_calls.undecided_tool_call_ids(
        transaction,
        approval_id=continuation_id,
        generation=expected_generation,
    )
    reserved = tuple(card.tool_call_id for card in cards)
    if len(set(reserved)) != len(reserved) or set(reserved) != set(required):
        return False
    for card in cards:
        if _reply_identity(card.payload) != (continuation_id, expected_generation, card.tool_call_id):
            msg = f"Approval delivery {card.delivery_id!r} changed exact-call identity"
            raise ValueError(msg)
    sender = cards[0].sender_principal_id
    membership_epoch = _claim_membership(transaction, card_principal_id, continuation.room_id, sender)
    if membership_epoch is None:
        return False
    invoking_agents = {call.tool_call_id: call.invoking_agent for call in continuation.calls}
    for card in cards:
        call = approval_calls.CallKey(continuation_id, expected_generation, card.tool_call_id)
        approval_calls.set_approver(transaction, call, card.approver_user_id)
        _reserve_card(
            transaction,
            card_principal_id,
            call=call,
            card=card,
            scope=ApprovalGrantScope(
                room_id=continuation.room_id,
                thread_id=continuation.thread_id,
                requester_id=continuation.requester_id,
                entity_name=continuation.entity_name,
                responder_principal_id=continuation_principal_id,
                invoking_agent=invoking_agents[card.tool_call_id],
            ),
            room_id=continuation.room_id,
            thread_id=continuation.thread_id,
            membership_epoch=membership_epoch,
        )
    return (
        approval_continuations.activate(
            transaction,
            continuation_principal_id,
            approval_id=continuation_id,
            expected_generation=expected_generation,
        )
        is not None
    )


def _reply_identity(payload: Mapping[str, object]) -> tuple[str, int, str] | None:
    """Return the paused call a request card's payload names, which its reservation checks against the call."""
    continuation_id = payload.get("continuation_id")
    generation = payload.get("continuation_generation")
    tool_call_id = payload.get("tool_call_id")
    if (
        not isinstance(continuation_id, str)
        or not isinstance(generation, int)
        or isinstance(generation, bool)
        or not isinstance(tool_call_id, str)
    ):
        return None
    return continuation_id, generation, tool_call_id


def _claim_membership(transaction: Transaction, principal_id: str, room_id: str, sender: str | None) -> int | None:
    """Hold the ledger's epoch of a room for a reservation, or None once the account that sends the card left it."""
    claim_active = membership_state.claim_active_membership_epoch
    if sender is not None and claim_active(transaction, sender, room_id=room_id) is None:
        return None
    return claim_active(transaction, principal_id, room_id=room_id)


def reserve_detached_card(
    transaction: Transaction,
    principal_id: str,
    *,
    call: CallKey,
    owner_kind: OwnerKind,
    tool_name: str,
    toolkit_name: str | None,
    invoking_agent: str,
    room_id: str,
    thread_id: str | None,
    expires_at_ns: int,
    card: ApprovalCardReservation,
    grant_scope: ApprovalGrantScope | None = None,
) -> bool:
    """Reserve one detached call with its card, or apply an active grant in the card's place.

    A call already reserved reserves nothing more and still succeeds; a departed membership refuses.
    """
    if card.tool_call_id != call.tool_call_id:
        msg = f"Detached approval delivery {card.delivery_id!r} changed exact-call identity"
        raise ValueError(msg)
    if grant_scope is not None:
        approval_grants.lock(transaction, principal_id)
    membership_epoch = _claim_membership(transaction, principal_id, room_id, card.sender_principal_id)
    if membership_epoch is None:
        return False
    if not approval_calls.insert_detached(
        transaction,
        principal_id,
        call=call,
        owner_kind=owner_kind,
        tool_name=tool_name,
        invoking_agent=invoking_agent,
        toolkit_name=toolkit_name,
        approver_user_id=card.approver_user_id,
        expires_at_ns=expires_at_ns,
        arguments_digest=card.arguments_digest,
    ):
        return approval_calls.detached_arguments_match(
            transaction,
            principal_id,
            call=call,
            arguments_digest=card.arguments_digest,
        )
    _reserve_card(
        transaction,
        principal_id,
        call=call,
        card=card,
        scope=grant_scope,
        room_id=room_id,
        thread_id=thread_id,
        membership_epoch=membership_epoch,
    )
    return True
