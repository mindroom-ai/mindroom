"""Approval transport and manager test doubles."""

from collections.abc import (
    Awaitable,
    Callable,
)
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any
from unittest.mock import AsyncMock, MagicMock

import nio

from mindroom.approval.manager import (
    ApprovalActionResult,
    ApprovalManager,
    ToolApprovalTransportError,
    initialize_approval_store,
)
from mindroom.approval.transport import ApprovalMatrixTransport
from mindroom.constants import ROUTER_AGENT_NAME, RuntimePaths
from mindroom.event_journal.models import (
    MatrixDelivery,
)

if TYPE_CHECKING:
    from mindroom.approval.recovery import ApprovalRecovery
    from mindroom.event_journal.views import ApprovalDeliveryView


def undecryptable_target(room_id: str, event_id: str) -> nio.RoomGetEventResponse:
    """Return the single-event response nio leaves encrypted when the session key is missing."""
    response = nio.RoomGetEventResponse.from_dict(
        {
            "type": "m.room.encrypted",
            "room_id": room_id,
            "event_id": event_id,
            "sender": "@mindroom_code:localhost",
            "origin_server_ts": 0,
            "content": {
                "algorithm": "m.megolm.v1.aes-sha2",
                "ciphertext": "ciphertext",
                "device_id": "DEVICE",
                "sender_key": "sender-key",
                "session_id": "session",
            },
        },
    )
    assert isinstance(response, nio.RoomGetEventResponse)
    assert isinstance(response.event, nio.MegolmEvent)
    return response


async def _no_approval_event(
    _room_id: str,
    _thread_id: str | None,
    _content: dict[str, Any],
    _sender_entity: str,
) -> dict[str, Any] | None:
    return None


async def _no_approval_delivery(_delivery: MatrixDelivery) -> str:
    msg = "This test sends no approval delivery"
    raise ToolApprovalTransportError(msg)


async def _no_delivered_event(*_target: object) -> str | None:
    return None


async def _no_sources_to_wake(_entity_name: str, _room_id: str, _source_event_ids: tuple[str, ...]) -> None:
    return None


@dataclass
class FakeApprovalTransport:
    """The approval transport an approval manager uses, with the methods a test sets.

    The others prepare and send nothing, find no earlier delivery, find no card's sender in its room,
    name each entity's principal on one shared account, and wake nothing.
    """

    prepare_approval_event: Callable[[str, str | None, dict[str, Any], str], Awaitable[dict[str, Any] | None]] = (
        _no_approval_event
    )
    send_approval_delivery: Callable[[MatrixDelivery], Awaitable[str]] = _no_approval_delivery
    resolve_approval_delivery: Callable[[MatrixDelivery], Awaitable[str | None]] = _no_delivered_event
    resolve_approval_action_delivery: Callable[[str, str], Awaitable[str | None]] = _no_delivered_event
    sender_bot: Callable[[str | None, str], object | None] = lambda _sender, _room_id: None
    wake_continuation_sources: Callable[[str, str, tuple[str, ...]], Awaitable[None]] = _no_sources_to_wake
    responder_principal_id: Callable[[str], str | None] = lambda entity_name: entity_name + "@shared"

    async def pinned_delivery(self, _delivery_id: str | None) -> tuple[Any, Any]:
        """Return the send and adoption methods a test set."""
        return self.send_approval_delivery, self.resolve_approval_delivery


def approval_transport_for_test(
    bot_provider: "Callable[[str], Any]",
    *,
    cards: "ApprovalDeliveryView | None" = None,
    entities: tuple[str, ...] = (ROUTER_AGENT_NAME, "code"),
) -> ApprovalMatrixTransport:
    """Build the approval transport over one bot lookup, with the router's bot as the poster of every room.

    Its bots are the ones the lookup knows among ``entities``, each joined to the rooms its ``approval_room_ids`` name.
    Without ``cards`` every event that names a delivery is a card the router sent.
    """
    if cards is None:
        cards = MagicMock(principal_id="router@@mindroom_router:localhost")
        cards.approvals.approval_card_sender = AsyncMock(return_value=(None, "!room:localhost"))
        cards.approvals.unavailable_notice = AsyncMock(return_value=None)

    def bots() -> dict[str, Any]:
        found = {name: bot for name in entities if (bot := bot_provider(name)) is not None}
        for bot in found.values():
            if bot.client is not None:
                bot.client.rooms = bot.approval_room_ids
        return found

    return ApprovalMatrixTransport(
        bots=bots,
        room_poster=lambda _room_id: bot_provider(ROUTER_AGENT_NAME),
        cards=lambda: cards,
    )


def approval_manager_for_test(
    runtime_paths: RuntimePaths,
    *,
    cards: "ApprovalDeliveryView | None" = None,
    **transport: Any,  # noqa: ANN401
) -> ApprovalManager:
    """Build an approval manager over the transport methods a test names, as ``FakeApprovalTransport`` fields."""
    return ApprovalManager(runtime_paths, transport=FakeApprovalTransport(**transport), cards=cards)


def initialize_approval_store_for_test(
    runtime_paths: RuntimePaths,
    *,
    cards: "ApprovalDeliveryView | None" = None,
    recovery: "ApprovalRecovery | None" = None,
    **transport: Any,  # noqa: ANN401
) -> ApprovalManager:
    """Initialize the approval store over the transport methods a test names, as ``FakeApprovalTransport`` fields."""
    return initialize_approval_store(
        runtime_paths,
        transport=FakeApprovalTransport(**transport),
        cards=cards,
        recovery=recovery,
    )


async def handle_card_response_for_test(manager: ApprovalManager, **response: Any) -> ApprovalActionResult:  # noqa: ANN401
    """Answer one approval card through ``manager.handle_card_response`` as a plain card response does.

    ``response`` names the card, its responder, the decision, and whatever else a test sets; the reason, consume
    callback, timed approval, and binding and schedule scopes otherwise stay unset.
    """
    unset = dict.fromkeys(("reason", "before_consume", "auto_approve_seconds", "current_binding", "scheduled_scope"))
    return await manager.handle_card_response(**(unset | response))
