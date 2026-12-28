"""The asking account sends and edits its approval cards, and large argument evidence stays usable."""

import time
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import nio
import pytest
import pytest_asyncio

from mindroom.approval.manager import ApprovalManager, ToolApprovalTransportError, UnverifiableApprovalCardError
from mindroom.approval.recovery import ApprovalRecovery
from mindroom.approval.response import continuation_target, plan_approval_calls, publish_generation
from mindroom.approval.transport import ApprovalMatrixTransport, _offload_oversized_full_arguments
from mindroom.constants import TURN_RESTRICTIONS_KEY
from mindroom.custom_tools.contacts import ContactsTools
from mindroom.entity_resolution import current_entity_id
from mindroom.event_journal.approval_calls import ApprovalCall, ApprovalDecision, CallKey
from mindroom.event_journal.approval_cards import ApprovalCardReservation
from mindroom.event_journal.identity import journal_principal_id
from mindroom.event_journal.matrix_delivery import MatrixDeliveryWorker, RecoveryOutcome
from mindroom.event_journal.models import EventClass, EventKind, InboundEvent, MatrixDelivery
from mindroom.event_journal.store import EventJournalStore, PrincipalStore
from mindroom.event_journal.views import ApprovalDeliveryView
from mindroom.matrix.client_delivery import DeliveredMatrixEvent, MatrixDeliveryFailure, MatrixDeliveryFailureKind
from mindroom.matrix.client_session import MindRoomAsyncClient
from mindroom.matrix.large_messages import fits_one_event
from mindroom.matrix_content_keys import TOOL_APPROVAL_CONTENT_KEY
from mindroom.reply_lifecycle import WriteStage as DeliveryStage
from mindroom.tool_system.context_scope import tool_runtime_context
from mindroom.tool_system.toolkits import adapt_toolkit
from mindroom.turn_restrictions import (
    AUTOMATION_WRITE_CAPABILITY,
    SLACK_WRITE_CAPABILITY,
    UNRESTRICTED,
    GitHubPRScope,
    TurnRestrictions,
)
from tests.approval_continuation_helpers import approval_continuation
from tests.contacts.test_tools import CAROL, _setup
from tests.journal_membership_helpers import admit_room_membership
from tests.reply_span_helpers import paused_for_approval
from tests.runtime_fixture_helpers import test_runtime_paths
from tests.support.approvals import approval_manager_for_test, handle_card_response_for_test, undecryptable_target
from tests.support.turn_inputs import message_origin
from tests.test_generated_agents import OWNER

_ROOM = "!room:example.org"
_CARD_TYPE = "io.mindroom.tool_approval"
_CODE = "code@@mindroom_code:example.org"
_BOOKS = "router@@mindroom_router:example.org"


def _bot(name: str) -> MagicMock:
    """Return a running bot of one entity whose own client is joined to the room, which it was never invited to."""
    client = MagicMock(spec=nio.AsyncClient)
    client.user_id = f"@mindroom_{name}:example.org"
    client.device_id = f"{name}-device"
    client.rooms = {_ROOM: MagicMock()}
    return MagicMock(
        agent_name=name,
        running=True,
        client=client,
        latest_thread_event_id_if_needed=AsyncMock(return_value=None),
    )


def _transport(
    bots: dict[str, MagicMock],
    sender: str | None = _CODE,
    cards: ApprovalDeliveryView | None = None,
) -> ApprovalMatrixTransport:
    """Return the transport over these bots, reading card senders from ``cards``, or knowing one card ``sender`` sent."""
    if cards is None:
        cards = MagicMock(principal_id=_BOOKS)
        cards.approvals.approval_card_sender = AsyncMock(
            side_effect=lambda *, delivery_id: (sender, _ROOM) if delivery_id == "card-1" else None,
        )
    return ApprovalMatrixTransport(
        bots=lambda: bots,
        room_poster=lambda _room_id: next(iter(bots.values()), None),
        cards=lambda: cards,
    )


def _delivery(*, edits_event_id: str | None = None) -> MatrixDelivery:
    return MatrixDelivery(
        delivery_id="card-1",
        stage=DeliveryStage.INITIAL if edits_event_id is None else DeliveryStage.FINAL,
        room_id=_ROOM,
        membership_epoch=0,
        thread_id=None,
        transaction_id="txn-1",
        payload={"approval_id": "card-1", "body": "Approval required"},
        edits_event_id=edits_event_id,
        acknowledged_event_id=None,
        created_at_ns=1,
        event_type=_CARD_TYPE,
    )


@pytest.fixture
def sending_clients(monkeypatch: pytest.MonkeyPatch) -> list[nio.AsyncClient]:
    """Accept every send to a room the client may send to, and return the client each one went through."""
    used: list[nio.AsyncClient] = []

    async def send(client: nio.AsyncClient, _room_id: str, content: dict, **_options: object) -> DeliveredMatrixEvent:
        used.append(client)
        return DeliveredMatrixEvent(f"$event-{len(used)}", content)

    monkeypatch.setattr("mindroom.approval.transport.send_frozen_outcome", send)
    monkeypatch.setattr("mindroom.approval.transport.can_send_to_encrypted_room", lambda *_args, **_options: True)
    return used


@pytest.mark.asyncio
@pytest.mark.parametrize("edits_event_id", [None, "$card"])
async def test_card_is_sent_by_asking_agent(sending_clients: list[nio.AsyncClient], edits_event_id: str | None) -> None:
    """The bot of the account a card records sends the card and its terminal edit, with another bot in the room."""
    bots = {"other": _bot("other"), "code": _bot("code")}

    send, _resolve = await _transport(bots).pinned_delivery("card-1")
    await send(_delivery(edits_event_id=edits_event_id))

    assert sending_clients == [bots["code"].client]


@pytest.mark.asyncio
async def test_delivery_goes_out_through_the_client_pinned_before_its_claim(
    sending_clients: list[nio.AsyncClient],
) -> None:
    """A client that replaces the sender's after the delivery was pinned does not send it."""
    bots = {"code": _bot("code")}
    pinned = bots["code"].client

    send, _resolve = await _transport(bots).pinned_delivery("card-1")
    bots["code"] = _bot("code")
    await send(_delivery())

    assert sending_clients == [pinned]


@pytest.mark.asyncio
async def test_sender_outside_the_room_or_without_a_bot_pins_nothing() -> None:
    """A sender whose client is not joined, or whose bot is being replaced, defers the delivery unclaimed."""
    bots = {"code": _bot("code")}
    bots["code"].client.rooms = {}
    transport = _transport(bots)

    assert transport.sender_bot(_CODE, _ROOM) is None
    with pytest.raises(ToolApprovalTransportError, match="not ready"):
        await transport.pinned_delivery("card-1")

    del bots["code"]
    with pytest.raises(ToolApprovalTransportError, match="not ready"):
        await transport.pinned_delivery("card-1")


@pytest.mark.asyncio
async def test_team_turn_card_is_sent_by_team_account(tmp_path: Path) -> None:
    """A team turn's card names the team account as its sender, not the member whose tool asks."""
    prepared_for: list[str] = []

    async def prepare(_room_id: str, _thread_id: str | None, content: dict, sender_entity: str) -> dict:
        prepared_for.append(sender_entity)
        return content

    manager = approval_manager_for_test(
        test_runtime_paths(tmp_path),
        prepare_approval_event=prepare,
        responder_principal_id=lambda entity: f"{entity}@@mindroom_{entity}:example.org",
    )
    card = await manager.prepare_reply_card(
        approval_id="card-1",
        continuation_id="card-1",
        continuation_generation=0,
        entity_name="research_team",
        response_event_id="$reply",
        tool_call_id="call-1",
        tool_name="shell",
        arguments={"command": "ls"},
        room_id=_ROOM,
        requester_id="@alice:example.org",
        approver_user_id="@alice:example.org",
        expires_at_ns=time.time_ns() + 60_000_000_000,
        agent_name="member",
        thread_id=None,
        grant_operation=None,
    )

    assert card is not None
    assert card.sender_principal_id == "research_team@@mindroom_research_team:example.org"
    assert prepared_for == ["research_team"]


def _reservation(delivery_id: str = "card-1", tool_call_id: str = "call-1") -> ApprovalCardReservation:
    return ApprovalCardReservation(
        delivery_id=delivery_id,
        tool_call_id=tool_call_id,
        event_type=_CARD_TYPE,
        payload={"approval_id": delivery_id, "body": "Approval required"},
        approver_user_id="@alice:example.org",
        approvable=True,
        sender_principal_id=_CODE,
    )


async def _reserve_card(cards: ApprovalDeliveryView, card: ApprovalCardReservation | None = None) -> CallKey | None:
    """Reserve one detached card the code agent sends; None when the room refuses it."""
    card = card or _reservation()
    call = CallKey.detached("run-1", card.tool_call_id)
    reserved = await cards.approvals.reserve_detached_card(
        call=call,
        owner_kind="script",
        tool_name="shell",
        toolkit_name=None,
        invoking_agent="code",
        room_id=_ROOM,
        thread_id=None,
        expires_at_ns=time.time_ns() + 3_600_000_000_000,
        card=card,
    )
    return call if reserved else None


@pytest_asyncio.fixture
async def journal(tmp_path: Path) -> AsyncIterator[EventJournalStore]:
    """Open a fresh journal and close it after the test."""
    store = EventJournalStore.open_sqlite(tmp_path / "journal.db")
    yield store
    await store.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("wire_type", [_CARD_TYPE, "m.room.message"])
async def test_stale_approval_sent_in_a_restricted_turn_is_adopted_without_a_resend(
    journal: EventJournalStore,
    wire_type: str,
) -> None:
    """Reconcile the actual wire payload against the frozen card after a lost acknowledgement."""
    cards = journal.principal(_BOOKS)
    # Include metadata on the already-frozen row to detect fresh stamping even when the raw floor is fixed.
    card = _reservation()
    card = replace(card, payload={**card.payload, TURN_RESTRICTIONS_KEY: {"denied": [SLACK_WRITE_CAPABILITY]}})
    if wire_type == "m.room.message":
        card = replace(card, payload={**card.payload, "msgtype": "m.notice", TOOL_APPROVAL_CONTENT_KEY: True})
    assert await _reserve_card(cards, card) is not None
    claimed = await cards.claim_matrix_delivery(delivery_id=card.delivery_id, stage=DeliveryStage.INITIAL)
    assert claimed is not None
    sender = "@mindroom_code:example.org"
    bots = {"code": _bot("code")}
    transport = _transport(bots, cards=cards)
    original = MindRoomAsyncClient("https://example.org", sender, device_id="code-device")
    original.rooms[_ROOM] = nio.MatrixRoom(_ROOM, sender)
    bots["code"].client = original
    send, _ = await transport.pinned_delivery(card.delivery_id)

    with (
        patch.object(nio.AsyncClient, "room_send", return_value=nio.RoomSendResponse("$card", _ROOM)) as room_send,
        tool_runtime_context(
            SimpleNamespace(turn_restrictions=TurnRestrictions(frozenset({AUTOMATION_WRITE_CAPABILITY}))),
        ),
    ):
        assert await send(claimed) == "$card"
    room_send.assert_awaited_once_with(
        room_id=_ROOM,
        message_type=wire_type,
        content=claimed.payload,
        tx_id=claimed.transaction_id,
        ignore_unverified_devices=True,
    )
    wire_event = nio.Event.parse_event(
        {
            "event_id": "$card",
            "room_id": _ROOM,
            "sender": sender,
            "origin_server_ts": 1000,
            "type": wire_type,
            "content": room_send.await_args.kwargs["content"],
        },
    )
    assert isinstance(wire_event, nio.Event)

    # Leaving a room does not advance this account's epoch, so the test ends the card's membership itself.
    await journal.backend.write(
        lambda transaction: transaction.execute(
            "UPDATE room_membership SET membership_epoch = membership_epoch + 1 WHERE principal_id = ? AND room_id = ?",
            (cards.principal_id, _ROOM),
        ),
    )
    assert await cards.membership_epoch(_ROOM) == claimed.membership_epoch + 1
    bots["code"] = _bot("code")
    recovering = bots["code"].client
    recovering.room_messages.return_value = nio.RoomMessagesResponse(
        room_id=_ROOM,
        chunk=[wire_event],
        start="start",
        end=None,
    )
    send, resolve = await transport.pinned_delivery(card.delivery_id)
    worker = MatrixDeliveryWorker(store=cards, send=send, event_type=_CARD_TYPE, resolve_delivered=resolve)
    assert await worker.flush(delivery_id=card.delivery_id, stage=DeliveryStage.INITIAL) == "$card"

    stored = await cards.load_matrix_delivery(delivery_id=card.delivery_id, stage=DeliveryStage.INITIAL)
    assert stored is not None
    assert stored.acknowledged_event_id == "$card"
    assert not stored.retired
    recovering.room_messages.assert_awaited_once()
    recovering.room_send.assert_not_awaited()


@pytest.mark.asyncio
async def test_card_row_records_sender_entity(journal: EventJournalStore) -> None:
    """The card row keeps the principal of the account that sends the card."""
    cards = journal.principal(_BOOKS)
    await _reserve_card(cards)

    assert await cards.approvals.approval_card_sender(delivery_id="card-1") == (_CODE, _ROOM)
    assert await cards.approvals.approval_card_sender(delivery_id="unknown") is None


def _card_event(sender: str) -> MagicMock:
    """Return the room's answer for a card event one account sent."""
    response = MagicMock(spec=nio.RoomGetEventResponse)
    response.event = SimpleNamespace(
        event_id="$card",
        sender=sender,
        source={"type": _CARD_TYPE, "room_id": _ROOM, "content": {"approval_id": "card-1"}},
    )
    return response


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("event_id", "source_override"),
    [
        pytest.param("$card", {"content": {"approval_id": "card\x00id"}}, id="nul"),
        pytest.param("$card", {"content": {"approval_id": "card\ud800id"}}, id="surrogate"),
        pytest.param("$card", {"type": "m.room.message"}, id="not-a-card"),
        pytest.param(
            "$card",
            {
                "type": "m.room.message",
                "content": {"msgtype": "m.text", TOOL_APPROVAL_CONTENT_KEY: True, "approval_id": "card-1"},
            },
            id="marked-text",
        ),
        *(
            pytest.param(
                "$card",
                {
                    "type": wire_type,
                    "content": {
                        "approval_id": "card-1",
                        **(
                            {"msgtype": "m.notice", TOOL_APPROVAL_CONTENT_KEY: True}
                            if wire_type == "m.room.message"
                            else {}
                        ),
                        "m.relates_to": {"rel_type": "m.replace", "event_id": "$original"},
                    },
                },
                id=f"edit-{wire_type}",
            )
            for wire_type in (_CARD_TYPE, "m.room.message")
        ),
        pytest.param("$other", {}, id="wrong-event"),
        pytest.param("$card", {"room_id": "!other:example.org"}, id="wrong-room"),
        pytest.param("$card", {"room_id": []}, id="malformed-room"),
    ],
)
async def test_rejected_card_does_not_query_recorded_sender(event_id: str, source_override: dict[str, object]) -> None:
    """Verify the fetched card's envelope and delivery ID before looking it up in the journal."""
    bot = _bot("code")
    response = _card_event(bot.client.user_id)
    response.event.event_id = event_id
    response.event.source.update(source_override)
    bot.client.room_get_event = AsyncMock(return_value=response)
    cards = MagicMock(spec=ApprovalDeliveryView)
    cards.approvals.approval_card_sender = AsyncMock(return_value=(_CODE, _ROOM))

    assert await _transport({"code": bot}, cards=cards).resolve_approval_action_delivery(_ROOM, "$card") is None
    cards.approvals.approval_card_sender.assert_not_called()


@pytest.mark.asyncio
async def test_card_delivery_id_is_not_subject_to_the_matrix_id_limit() -> None:
    """A long internal delivery ID is still valid for a verified approval card."""
    delivery_id = "internal-" + "a" * 255
    bot = _bot("code")
    response = _card_event(bot.client.user_id)
    response.event.source["content"]["approval_id"] = delivery_id
    bot.client.room_get_event = AsyncMock(return_value=response)
    cards = MagicMock(spec=ApprovalDeliveryView)
    cards.approvals.approval_card_sender = AsyncMock(return_value=(_CODE, _ROOM))

    assert await _transport({"code": bot}, cards=cards).resolve_approval_action_delivery(_ROOM, "$card") == delivery_id
    cards.approvals.approval_card_sender.assert_awaited_once_with(delivery_id=delivery_id)


@pytest.mark.asyncio
async def test_click_on_card_from_other_account_is_rejected() -> None:
    """A card event counts only when the account of the card's recorded sender sent it."""
    bots = {"other": _bot("other"), "code": _bot("code")}
    transport = _transport(bots)
    reader = bots["other"].client

    reader.room_get_event = AsyncMock(return_value=_card_event("@mindroom_other:example.org"))
    assert await transport.resolve_approval_action_delivery(_ROOM, "$card") is None

    reader.room_get_event = AsyncMock(return_value=_card_event("@mindroom_code:example.org"))
    assert await transport.resolve_approval_action_delivery(_ROOM, "$card") == "card-1"


@pytest.mark.asyncio
async def test_click_is_verified_by_the_sender_when_another_account_cannot_read_the_card() -> None:
    """An account that joined after the card cannot read it; the click still counts when the sender can."""
    forbidden = nio.RoomGetEventError("forbidden", status_code="M_FORBIDDEN")
    bots = {"other": _bot("other"), "code": _bot("code")}
    bots["other"].client.room_get_event = AsyncMock(return_value=forbidden)
    bots["code"].client.room_get_event = AsyncMock(return_value=_card_event("@mindroom_code:example.org"))
    transport = _transport(bots)

    assert await transport.resolve_approval_action_delivery(_ROOM, "$card") == "card-1"

    bots["code"].client.room_get_event = AsyncMock(return_value=forbidden)
    with pytest.raises(UnverifiableApprovalCardError):
        await transport.resolve_approval_action_delivery(_ROOM, "$card")


@pytest.mark.asyncio
@pytest.mark.parametrize("wire_type", [_CARD_TYPE, "m.room.message"])
async def test_click_is_verified_by_the_sender_when_another_account_cannot_decrypt_the_card(wire_type: str) -> None:
    """The sender can still verify its card after another joined bot fetched only ciphertext."""
    bots = {"other": _bot("other"), "code": _bot("code")}
    bots["other"].client.room_get_event = AsyncMock(return_value=undecryptable_target(_ROOM, "$card"))
    card = _card_event(bots["code"].client.user_id)
    if wire_type == "m.room.message":
        card.event.source["type"] = wire_type
        card.event.source["content"].update(msgtype="m.notice", **{TOOL_APPROVAL_CONTENT_KEY: True})
    bots["code"].client.room_get_event = AsyncMock(return_value=card)

    assert await _transport(bots).resolve_approval_action_delivery(_ROOM, "$card") == "card-1"


@pytest.mark.asyncio
@pytest.mark.parametrize("refusal", [None, "M_FORBIDDEN", "M_NOT_FOUND"])
async def test_undecryptable_target_is_not_claimed(refusal: str | None) -> None:
    """A fetched encrypted target is not an approval, even if another bot is refused access."""
    bots = {"code": _bot("code")}
    bots["code"].client.room_get_event = AsyncMock(return_value=undecryptable_target(_ROOM, "$card"))
    if refusal is not None:
        bots["other"] = _bot("other")
        bots["other"].client.room_get_event = AsyncMock(return_value=nio.RoomGetEventError("unavailable", refusal))

    assert await _transport(bots).resolve_approval_action_delivery(_ROOM, "$card") is None


@pytest.mark.asyncio
async def test_undecryptable_target_does_not_mask_another_bots_transient_failure() -> None:
    """A joined bot whose fetch failed transiently may be able to decrypt the card on retry."""
    bots = {"other": _bot("other"), "code": _bot("code")}
    bots["other"].client.room_get_event = AsyncMock(
        return_value=nio.RoomGetEventError("rate limited", status_code="M_LIMIT_EXCEEDED"),
    )
    bots["code"].client.room_get_event = AsyncMock(return_value=undecryptable_target(_ROOM, "$card"))

    with pytest.raises(ToolApprovalTransportError, match="M_LIMIT_EXCEEDED"):
        await _transport(bots).resolve_approval_action_delivery(_ROOM, "$card")


@pytest.mark.asyncio
async def test_click_is_verified_while_the_fleet_changes_under_the_readers() -> None:
    """A bot replaced while one account reads the event does not stop the card's sender from verifying it."""
    bots = {"other": _bot("other"), "code": _bot("code")}

    async def forbidden_after_a_reload(*_event: object) -> nio.RoomGetEventError:
        bots["late"] = _bot("late")
        return nio.RoomGetEventError("forbidden", status_code="M_FORBIDDEN")

    bots["other"].client.room_get_event = forbidden_after_a_reload
    bots["code"].client.room_get_event = AsyncMock(return_value=_card_event("@mindroom_code:example.org"))

    assert await _transport(bots).resolve_approval_action_delivery(_ROOM, "$card") == "card-1"


@pytest.mark.asyncio
async def test_approval_works_in_room_with_one_agent_and_no_owner(sending_clients: list[nio.AsyncClient]) -> None:
    """One agent alone in a room it was never invited to, as its personal room, prepares and sends its own card."""
    bots = {"code": _bot("code")}
    transport = _transport(bots)
    content = {"approval_id": "card-1", "body": "Approval required"}

    assert await transport.prepare_approval_event(_ROOM, None, content, "code") == content
    send, _resolve = await transport.pinned_delivery("card-1")
    assert await send(_delivery()) == "$event-1"
    assert sending_clients == [bots["code"].client]


def _manager(tmp_path: Path, bots: dict[str, MagicMock], cards: ApprovalDeliveryView) -> ApprovalManager:
    return ApprovalManager(test_runtime_paths(tmp_path), transport=_transport(bots, cards=cards), cards=cards)


@pytest.mark.asyncio
@pytest.mark.usefixtures("sending_clients")
async def test_a_sender_removed_while_its_card_is_prepared_leaves_no_card(
    tmp_path: Path,
    journal: EventJournalStore,
) -> None:
    """A reload that removes the asking agent's bot while its card is prepared leaves no card, not one without a sender."""
    bots = {"code": _bot("code")}
    # The reload lands while the card's thread relation is resolved.
    bots["code"].latest_thread_event_id_if_needed = AsyncMock(side_effect=lambda *_args: bots.clear())
    manager = _manager(tmp_path, bots, journal.principal(_BOOKS))
    try:
        card = await manager.prepare_reply_card(
            approval_id="card-1",
            continuation_id="paused",
            continuation_generation=0,
            entity_name="code",
            response_event_id="$waiting",
            tool_call_id="call-1",
            tool_name="run_shell_command",
            arguments={"command": "ls"},
            room_id=_ROOM,
            requester_id="@alice:example.org",
            approver_user_id="@alice:example.org",
            expires_at_ns=time.time_ns() + 60_000_000_000,
            agent_name="code",
            thread_id="$thread",
            grant_operation=None,
        )

        assert card is None
    finally:
        await manager.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("wire_type", [_CARD_TYPE, "m.room.message"])
async def test_restart_edits_card_through_its_recorded_sender(
    tmp_path: Path,
    journal: EventJournalStore,
    wire_type: str,
) -> None:
    """A pending card can be answered after restart, using the same sender and wire type for its edit."""
    cards = journal.principal(_BOOKS)
    before = {"other": _bot("other"), "code": _bot("code")}
    after = {"other": _bot("other"), "code": _bot("code")}
    for bots, event_id in ((before, "$card"), (after, "$edit")):
        client = bots["code"].client
        client.rooms[_ROOM] = nio.MatrixRoom(_ROOM, client.user_id)
        client.room_send.return_value = nio.RoomSendResponse(event_id, _ROOM)
    managers = [_manager(tmp_path, bots, cards) for bots in (before, after)]
    card = _reservation()
    if wire_type == "m.room.message":
        card = replace(
            card,
            payload={
                **card.payload,
                "tool_name": "shell",
                "msgtype": "m.notice",
                "format": "org.matrix.custom.html",
                "formatted_body": "<p>Pending</p>",
                TOOL_APPROVAL_CONTENT_KEY: True,
            },
        )
    try:
        call = await _reserve_card(cards, card)
        assert call is not None
        assert (await managers[0].recover_cards_on_startup()).complete
        await managers[0].shutdown()

        assert (await managers[1].recover_cards_on_startup()).complete
        after["code"].client.room_send.assert_not_awaited()
        result = await handle_card_response_for_test(
            managers[1],
            room_id=_ROOM,
            sender_id=card.approver_user_id,
            card_event_id="$card",
            status="denied",
            reason="No.",
            authorize_responder=lambda name: name == "code",
        )
        assert result.recorded_status == "denied"

        initial = before["code"].client.room_send.await_args.kwargs
        edit = after["code"].client.room_send.await_args.kwargs
        assert initial["message_type"] == edit["message_type"] == wire_type
        assert edit["content"]["m.relates_to"] == {"rel_type": "m.replace", "event_id": "$card"}
        replacement = edit["content"]["m.new_content"]
        assert replacement["status"] == "denied"
        if wire_type == "m.room.message":
            assert replacement[TOOL_APPROVAL_CONTENT_KEY] is True
            assert replacement["body"] == replacement["formatted_body"] == "❌ Denied: shell — No."
        else:
            assert TOOL_APPROVAL_CONTENT_KEY not in replacement
            assert all("m.mentions" not in content for content in (initial["content"], edit["content"], replacement))
    finally:
        for manager in managers:
            await manager.shutdown()


@pytest.mark.asyncio
@pytest.mark.usefixtures("sending_clients")
@pytest.mark.parametrize("retire", [True, False], ids=["retired", "unsettled"])
async def test_startup_rechecks_a_busy_terminal_delivery(
    tmp_path: Path,
    journal: EventJournalStore,
    monkeypatch: pytest.MonkeyPatch,
    retire: bool,
) -> None:
    """A concurrent edit can clear the outbox before the sweep checks for unsettled cards."""
    cards = journal.principal(_BOOKS)
    manager = _manager(tmp_path, {"code": _bot("code")}, cards)
    try:
        call = await _reserve_card(cards)
        assert call is not None
        worker = await manager._worker("card-1")
        card_event_id = await worker.flush(delivery_id="card-1", stage=DeliveryStage.INITIAL)
        assert card_event_id is not None
        await cards.approvals.resolve_approval_call(call, requested_status="denied", reason="No.")
        recover = MatrixDeliveryWorker.recover

        async def recover_during_flush(
            scanning_worker: MatrixDeliveryWorker,
            worker_for: Callable[[str], Awaitable[MatrixDeliveryWorker]] | None,
        ) -> RecoveryOutcome:
            async with worker._delivery_lock("card-1"):
                outcome = await recover(scanning_worker, worker_for)
            (pending,) = outcome.unsent
            assert (pending.delivery_id, pending.stage, pending.reason) == ("card-1", DeliveryStage.FINAL, "busy")
            # Finish the live flush before the sweep reads pending cards.
            assert (await manager._flush_card_delivery("card-1", card_event_id)) is retire
            return outcome

        monkeypatch.setattr(MatrixDeliveryWorker, "recover", recover_during_flush)
        if not retire:
            monkeypatch.setattr(type(cards.approvals), "retire_approval_card", AsyncMock(return_value=False))

        sweep = await manager.recover_cards_on_startup()

        assert not await cards.unacknowledged_matrix_deliveries(event_type=_CARD_TYPE)
        assert sweep.complete is retire
        assert sweep.failed == (0 if retire else 1)
    finally:
        await manager.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("sender", ["stopped", "absent"])
async def test_recovery_without_the_senders_client_leaves_a_fresh_card_unattempted(
    tmp_path: Path,
    journal: EventJournalStore,
    sending_clients: list[nio.AsyncClient],
    sender: str,
) -> None:
    """A sweep finding the card's sender still starting, or with no bot during a reload gap, claims nothing.

    The card is sent whole once the sender runs, or once the replacement bot is there.
    """
    cards = journal.principal(_BOOKS)
    bot = _bot("code")
    bot.running = sender != "stopped"
    bots = {} if sender == "absent" else {"code": bot}
    manager = _manager(tmp_path, bots, cards)
    try:
        await _reserve_card(cards)

        sweep = await manager.recover_cards_on_startup()
        assert not sweep.complete
        assert sweep.failed == 1

        initial = await cards.load_matrix_delivery(delivery_id="card-1", stage=DeliveryStage.INITIAL)
        assert initial is not None
        assert not initial.attempted
        assert not initial.resolved
        bot.running = True
        bots["code"] = bot
        assert (await manager.recover_cards_on_startup()).complete
        assert sending_clients == [bot.client]
    finally:
        await manager.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("named_target", [True, False], ids=["named-agent", "unnamed-person"])
async def test_contacts_request_card_preserves_only_a_resolved_display_label(  # noqa: PLR0915 - full card lifecycle
    tmp_path: Path,
    journal: EventJournalStore,
    monkeypatch: pytest.MonkeyPatch,
    named_target: bool,
) -> None:
    """A resolved name is presentation only; the arguments and the normal approval lifecycle are unchanged."""
    config, paths = _setup(tmp_path)
    agent = "mind_alice"
    bot = _bot(agent)
    bot.client.user_id = current_entity_id(agent, paths).full_id
    owner = journal.principal(journal_principal_id(agent, bot.client.user_id))
    cards = journal.principal(_BOOKS)
    bot.client.rooms[_ROOM].encrypted = False
    bot.client.olm = None
    bot.client.room_send.side_effect = [nio.RoomSendResponse("$card", _ROOM), nio.RoomSendResponse("$edit", _ROOM)]
    bot.journal_principal.return_value = owner
    manager = ApprovalManager(paths, _transport({agent: bot}, cards=cards), cards=cards, config_getter=lambda: config)
    monkeypatch.setattr("mindroom.approval.manager._MANAGER", manager)
    target = current_entity_id("mind_bob", paths).full_id if named_target else CAROL
    args = {"action": "request", "target": target, "reason": "Say <hi> & " + "sk-" + "Ab3Z" * 6 + " to @room"}
    toolkit = adapt_toolkit(ContactsTools(agent), key="contacts")
    write = next(function for function in toolkit.functions if function.name == "contacts_write")
    tool = write.planned_execution("contact-request", args)
    assert write.registered_toolkit == "contacts"
    assert tool.approval_type is None
    await owner.admit(
        InboundEvent(
            event_id="$source",
            room_id=_ROOM,
            thread_id="$thread",
            kind=EventKind.MESSAGE,
            event_class=EventClass.ACTIONABLE,
            sender=OWNER,
            origin_server_ts=1_000,
            source={"type": "m.room.message", "content": {"msgtype": "m.text", "body": "Ask for contact"}},
        ),
    )
    plan = await plan_approval_calls(
        ((tool, agent),),
        config=config,
        runtime_paths=paths,
        requester_id=OWNER,
        toolkit_owners={(agent, write.name): write.registered_toolkit},
        room_id=_ROOM,
        thread_id="$thread",
    )
    paused = approval_continuation(
        entity_name=agent,
        room_id=_ROOM,
        requester_id=OWNER,
        calls=plan.calls,
        state="waiting",
        runtime_generation="gen-test",
    )
    continuation = await paused_for_approval(owner, paused)
    assert continuation is not None
    try:
        await publish_generation(
            continuation,
            plan,
            config=config,
            runtime_paths=paths,
            store=owner.approvals,
            target=continuation_target(continuation),
            failure_reason="publication failed",
            retry_sources=lambda _room, _sources: None,
        )
        initial = bot.client.room_send.await_args.kwargs["content"]
        assert bot.client.room_send.await_args.kwargs["message_type"] == "m.room.message"
        assert initial["msgtype"] == "m.notice"
        assert initial[TOOL_APPROVAL_CONTENT_KEY] is True
        assert initial["format"] == "org.matrix.custom.html"
        assert "Say <hi> & ⟦secret-1⟧" in initial["body"]
        assert "Say &lt;hi&gt; &amp; ⟦secret-1⟧" in initial["formatted_body"]
        assert "@room" in initial["body"]
        assert initial["m.mentions"] == {}
        assert "<pre><code>" in initial["formatted_body"]
        instructions = "React ✅ to approve or ❌ to deny · Reply to this message to deny with a reason"
        assert initial["body"].endswith(f"\n\n{instructions}")
        assert initial["formatted_body"].endswith(f"<p>{instructions}</p>")
        pending = await cards.load_matrix_delivery(delivery_id=initial["approval_id"], stage=DeliveryStage.INITIAL)
        assert pending is not None
        result = await handle_card_response_for_test(
            manager,
            room_id=_ROOM,
            sender_id=OWNER,
            card_event_id="$card",
            status="approved",
            authorize_responder=lambda name: name == agent,
        )
        assert result.consumed
        assert result.error_reason is None
        settled = await owner.approvals.approval_continuation(continuation.approval_id)
        assert settled is not None
        assert settled.calls[0].decision is ApprovalDecision.APPROVED
        assert settled.calls[0].binds_arguments(args)
        edit = bot.client.room_send.await_args.kwargs["content"]
        assert edit["m.mentions"] == {}
        resolved = edit["m.new_content"]
        assert resolved["m.mentions"] == {}
        assert resolved["status"] == "approved"
        for content in (pending.payload, initial, resolved):
            assert content["arguments"] == {**args, "reason": "Say <hi> & ⟦secret-1⟧ to @room"}
            if named_target:
                assert content["argument_labels"] == {"target": "Bob's Mind"}
            else:
                assert "argument_labels" not in content
    finally:
        await manager.shutdown()


async def _pause_with_card(
    owner: PrincipalStore,
    manager: ApprovalManager,
    *,
    restrictions: TurnRestrictions = UNRESTRICTED,
) -> None:
    """Pause code's reply on one gated call and publish the call's card."""
    await owner.admit(
        InboundEvent(
            event_id="$source",
            room_id=_ROOM,
            thread_id=None,
            kind=EventKind.MESSAGE,
            event_class=EventClass.ACTIONABLE,
            sender="@alice:example.org",
            origin_server_ts=1_000,
            source={"type": "m.room.message", "content": {"msgtype": "m.text", "body": "run it"}},
        ),
    )
    call = ApprovalCall(tool_call_id="call-1", tool_name="shell", invoking_agent="code", expires_at_ns=9 * 10**18)
    paused = approval_continuation(
        approval_id="approval-1",
        entity_name="code",
        room_id=_ROOM,
        thread_id=None,
        calls=(call,),
        state="waiting",
        runtime_generation="runtime-a",
        origin=replace(message_origin(sender_id="@alice:example.org"), restrictions=restrictions),
    )
    await paused_for_approval(owner, paused)
    card = replace(
        _reservation(),
        payload={
            "approval_id": "card-1",
            "continuation_id": "approval-1",
            "continuation_generation": 0,
            "tool_call_id": "call-1",
        },
    )
    assert await manager.reserve_and_publish(
        continuation_principal_id=_CODE,
        continuation_id="approval-1",
        continuation_generation=0,
        cards=(card,),
    )


@pytest.mark.asyncio
async def test_removed_owner_ends_once_after_its_card_edit_failed_before_the_removal(
    tmp_path: Path,
    journal: EventJournalStore,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An agent removed from the config, whose card edit failed while it still ran, ends its paused turn once."""
    cards = journal.principal(_BOOKS)
    owner = journal.principal(_CODE)
    bots = {"code": _bot("code"), "other": _bot("other")}
    bots["other"].journal_principal.return_value = journal.principal("other@@mindroom_other:example.org")
    configured = {"code", "other"}
    sent: list[tuple[nio.AsyncClient, dict]] = []

    async def send(client: nio.AsyncClient, _room_id: str, content: dict, **_options: object) -> object:
        if "m.new_content" in content:
            return MatrixDeliveryFailure(
                MatrixDeliveryFailureKind.UNEXPECTED_RESPONSE,
                "Matrix temporarily unavailable",
            )
        sent.append((client, content))
        return DeliveredMatrixEvent(f"$event-{len(sent)}", content)

    monkeypatch.setattr("mindroom.approval.transport.send_frozen_outcome", send)
    monkeypatch.setattr("mindroom.approval.transport.can_send_to_encrypted_room", lambda *_args, **_options: True)
    manager = _manager(tmp_path, bots, cards)
    recovery = ApprovalRecovery(
        deliver_unavailable_notice=manager.transport.deliver_unavailable_notice,
        journal_provider=lambda: journal,
        entity_configured=lambda name: name in configured,
    )
    recovery.bind(manager)
    try:
        await _pause_with_card(owner, manager)
        # The agent still runs when its removal first settles it, and Matrix refuses the edit for now.
        assert await recovery.reconcile_removed_entities({"code"}) == {"code"}

        del bots["code"]
        # No bot while the config still lists the agent is a gap, not a removal: the edit stays owed.
        assert await recovery.reconcile_removed_entities({"code"}) == {"code"}
        configured.discard("code")
        for _ in range(2):
            await recovery.reconcile_unavailable_entities({"code"})

        assert await owner.approvals.approval_continuation("approval-1") is None
        assert [(client, content["msgtype"]) for client, content in sent[1:]] == [(bots["other"].client, "m.notice")]
    finally:
        await recovery.close()
        await manager.shutdown()


@pytest.mark.asyncio
async def test_a_configured_owner_that_cannot_start_ends_its_paused_turn_with_a_notice(
    tmp_path: Path,
    journal: EventJournalStore,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An agent the config still lists but that can never start leaves its card unedited and ends its paused turn."""
    owner = journal.principal(_CODE)
    bots = {"code": _bot("code"), "other": _bot("other")}
    bots["other"].journal_principal.return_value = journal.principal("other@@mindroom_other:example.org")
    sent: list[tuple[nio.AsyncClient, dict]] = []

    async def send(client: nio.AsyncClient, _room_id: str, content: dict, **_options: object) -> object:
        sent.append((client, content))
        return DeliveredMatrixEvent(f"$event-{len(sent)}", content)

    monkeypatch.setattr("mindroom.approval.transport.send_frozen_outcome", send)
    monkeypatch.setattr("mindroom.approval.transport.can_send_to_encrypted_room", lambda *_args, **_options: True)
    manager = _manager(tmp_path, bots, journal.principal(_BOOKS))
    recovery = ApprovalRecovery(
        deliver_unavailable_notice=manager.transport.deliver_unavailable_notice,
        journal_provider=lambda: journal,
        entity_configured=lambda _name: True,
        entity_permanently_unavailable=lambda name: name == "code",
    )
    recovery.bind(manager)
    try:
        scope = GitHubPRScope("source", "@alice:example.org", "code", _ROOM, None, "a" * 64)
        restrictions = TurnRestrictions(frozenset({AUTOMATION_WRITE_CAPABILITY}), scope)
        await _pause_with_card(owner, manager, restrictions=restrictions)
        # The agent's bot fails to start after a restart.
        del bots["code"]

        await recovery.reconcile_unavailable_entities({"code"})

        assert await owner.approvals.approval_continuation("approval-1") is None
        assert [(client, content["body"]) for client, content in sent[1:]] == [
            (bots["other"].client, "Requesting agent 'code' could not start and is unavailable."),
        ]
        assert sent[1][1][TURN_RESTRICTIONS_KEY] == restrictions.derived().to_dict()
    finally:
        await recovery.close()
        await manager.shutdown()


def _notice_transport(journal: EventJournalStore, bots: dict[str, MagicMock], *posters: str) -> ApprovalMatrixTransport:
    """Return the transport whose room poster is each of ``posters`` in turn."""
    for name, bot in bots.items():
        bot.journal_principal.return_value = journal.principal(f"{name}@@mindroom_{name}:example.org")
    elected = iter(posters)
    return ApprovalMatrixTransport(
        bots=lambda: bots,
        room_poster=lambda _room_id: bots.get(next(elected)),
        cards=lambda: journal.principal(_BOOKS),
    )


_PAUSED = approval_continuation(approval_id="approval-1", room_id=_ROOM, thread_id=None, response_event_id="$reply")
_GONE = "Requesting agent 'gone' is no longer available."


@pytest.mark.asyncio
async def test_unavailable_notice_keeps_its_first_poster(
    journal: EventJournalStore,
    sending_clients: list[nio.AsyncClient],
) -> None:
    """A retry after the room's poster changed reuses the notice the first poster sent and posts no second one."""
    bots = {"code": _bot("code"), "other": _bot("other")}
    transport = _notice_transport(journal, bots, "code", "other")

    assert await transport.deliver_unavailable_notice(_PAUSED, _GONE)
    assert await transport.deliver_unavailable_notice(_PAUSED, _GONE)

    assert sending_clients == [bots["code"].client]


@pytest.mark.asyncio
async def test_pre_upgrade_unavailable_notice_is_stamped_when_flushed(
    journal: EventJournalStore,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Flush the original unstamped outbox row under its original Matrix transaction ID."""
    bot = _bot("code")
    transport = _notice_transport(journal, {"code": bot})
    code = journal.principal(_CODE)
    await admit_room_membership(code, _ROOM, "join")
    payload = {"msgtype": "m.notice", "body": _GONE}
    delivery_id = await code.approvals.enqueue_unavailable_approval_notice(
        approval_id=_PAUSED.approval_id,
        room_id=_ROOM,
        thread_id=None,
        payload=payload,
    )
    assert delivery_id is not None
    pending = await code.load_matrix_delivery(delivery_id=delivery_id, stage=DeliveryStage.FINAL)
    assert pending is not None
    assert pending.payload is not None
    assert TURN_RESTRICTIONS_KEY not in pending.payload
    scope = GitHubPRScope("source", _PAUSED.requester_id, "code", _ROOM, None, "a" * 64)
    restrictions = TurnRestrictions(frozenset({AUTOMATION_WRITE_CAPABILITY}), scope)
    continuation = replace(_PAUSED, origin=replace(_PAUSED.origin, restrictions=restrictions))
    send = AsyncMock(return_value=DeliveredMatrixEvent("$notice", {}))
    monkeypatch.setattr("mindroom.approval.transport.send_frozen_outcome", send)
    monkeypatch.setattr("mindroom.approval.transport.can_send_to_encrypted_room", lambda *_, **__: True)

    assert await transport.deliver_unavailable_notice(continuation, _GONE)
    send.assert_awaited_once_with(
        bot.client,
        _ROOM,
        {**pending.payload, TURN_RESTRICTIONS_KEY: restrictions.derived().to_dict()},
        message_type="m.room.message",
        transaction_id=pending.transaction_id,
        operation="send_approval_notice",
    )
    assert await code.approvals.unavailable_notice(_PAUSED.approval_id) == (_CODE, delivery_id, True)


@pytest.mark.asyncio
async def test_unavailable_notice_is_reused_after_its_poster_leaves(
    journal: EventJournalStore,
    sending_clients: list[nio.AsyncClient],
) -> None:
    """A notice its poster sent stays sent once that poster left the room and its bot is gone."""
    bots = {"code": _bot("code"), "other": _bot("other")}
    transport = _notice_transport(journal, bots, "code", "other")
    code = journal.principal(_CODE)
    await admit_room_membership(code, _ROOM, "join")
    assert await transport.deliver_unavailable_notice(_PAUSED, _GONE)

    await admit_room_membership(code, _ROOM, "leave")
    poster = bots.pop("code").client

    assert await transport.deliver_unavailable_notice(_PAUSED, _GONE)
    assert sending_clients == [poster]


@pytest.mark.asyncio
async def test_unavailable_notice_never_sent_falls_to_the_next_poster(
    journal: EventJournalStore,
    sending_clients: list[nio.AsyncClient],
) -> None:
    """A notice its first poster left without sending is posted once by the room's next poster."""
    bots = {"code": _bot("code"), "other": _bot("other")}
    transport = _notice_transport(journal, bots, "other")
    code = journal.principal(_CODE)
    await admit_room_membership(code, _ROOM, "join")
    assert await code.approvals.enqueue_unavailable_approval_notice(
        approval_id="approval-1",
        room_id=_ROOM,
        thread_id=None,
        payload={"body": _GONE},
    )

    await admit_room_membership(code, _ROOM, "leave")

    assert await transport.deliver_unavailable_notice(_PAUSED, _GONE)
    assert sending_clients == [bots["other"].client]


@pytest.mark.asyncio
async def test_owner_departure_leaves_another_accounts_cards_alone(
    tmp_path: Path,
    journal: EventJournalStore,
    sending_clients: list[nio.AsyncClient],
) -> None:
    """The owner account leaving a room decides no card an agent sent there, and the card is still sent and edited."""
    books = journal.principal(_BOOKS)
    bots = {"code": _bot("code")}
    manager = _manager(tmp_path, bots, books)
    await admit_room_membership(journal.principal(_CODE), _ROOM, "join")
    await admit_room_membership(books, _ROOM, "join")
    try:
        call = await _reserve_card(books)
        assert call is not None

        await admit_room_membership(books, _ROOM, "leave")

        assert await books.approvals.detached_decision(call) is None
        assert (await manager.recover_cards_on_startup()).complete
        pending = await books.approvals.pending_approval_cards(room_id=_ROOM, limit=10)
        assert [(card.delivery_id, card.current, card.card_event_id) for card in pending] == [
            ("card-1", True, "$event-1"),
        ]
        assert await _reserve_card(books, _reservation("card-2", "call-2")) is not None
        await books.approvals.resolve_approval_call(call, requested_status="denied", reason="No.")
        assert (await manager.recover_cards_on_startup()).complete
        assert sending_clients == [bots["code"].client] * 3
        # The ledger keeps its one epoch when the owner account comes back.
        assert await admit_room_membership(books, _ROOM, "join") == 0
    finally:
        await manager.shutdown()


@pytest.mark.asyncio
async def test_card_of_a_sender_that_rejoined_is_sent_and_acknowledged(
    tmp_path: Path,
    journal: EventJournalStore,
    sending_clients: list[nio.AsyncClient],
) -> None:
    """A sender in its second membership of a room the owner account never left still gets its card sent."""
    books = journal.principal(_BOOKS)
    code = journal.principal(_CODE)
    bots = {"code": _bot("code")}
    manager = _manager(tmp_path, bots, books)
    for membership in ("join", "leave", "join"):
        await admit_room_membership(code, _ROOM, membership)
    try:
        assert await _reserve_card(books) is not None

        assert (await manager.recover_cards_on_startup()).complete

        [card] = await books.approvals.pending_approval_cards(room_id=_ROOM, limit=10)
        assert (card.current, card.card_event_id) == (True, "$event-1")
        assert sending_clients == [bots["code"].client]
    finally:
        await manager.shutdown()


@pytest.mark.asyncio
async def test_sender_departure_denies_its_own_cards(journal: EventJournalStore) -> None:
    """The agent that sent a card leaving the room denies the card and refuses its next one."""
    books = journal.principal(_BOOKS)
    code = journal.principal(_CODE)
    await admit_room_membership(code, _ROOM, "join")
    call = await _reserve_card(books)
    assert call is not None

    await admit_room_membership(code, _ROOM, "leave")

    decision = await books.approvals.detached_decision(call)
    assert decision is not None
    assert decision.status == "denied"
    assert await _reserve_card(books, _reservation("card-2", "call-2")) is None


@pytest.mark.asyncio
async def test_timed_card_offloads_complete_arguments_before_receipt_enrichment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A near-limit original must leave space for durable timed decision evidence."""
    arguments = {"command": "x" * 52_000}
    content = {
        "arguments": {"command": "preview"},
        "arguments_truncated": True,
        "full_arguments": arguments,
        "auto_approve_options": [300, 600, 1800],
        "approvable": True,
    }
    encrypted_file = {
        "url": "mxc://example.org/arguments",
        "key": {"k": "key"},
        "iv": "iv",
        "hashes": {"sha256": "hash"},
        "v": "v2",
        "size": 53_000,
        "mimetype": "application/json",
    }
    upload = AsyncMock(return_value=("mxc://example.org/arguments", encrypted_file))
    monkeypatch.setattr("mindroom.approval.transport.upload_json_sidecar", upload)
    client = MagicMock(spec=nio.AsyncClient, olm=None, device_id="DEVICE")
    assert fits_one_event(client, _ROOM, content, room_encrypted=False)

    prepared = await _offload_oversized_full_arguments(client, "!room:example.org", content)

    # Encrypted in every room: the card is sent later, perhaps after the room turned encrypted.
    upload.assert_awaited_once_with(client, "!room:example.org", arguments, room_encrypted=True, durable=True)
    assert "full_arguments" not in prepared
    assert prepared["full_arguments_file"] == encrypted_file
    assert "full_arguments_url" not in prepared
    assert prepared["approvable"] is True
    receipt = {**prepared, "approval_provenance": {"evidence": "x" * 4_000}}
    assert fits_one_event(client, _ROOM, receipt, room_encrypted=True)


@pytest.mark.asyncio
@pytest.mark.parametrize("size", [70_000, 2_000_001], ids=["upload-failed", "over-full-argument-budget"])
async def test_card_with_unavailable_argument_evidence_is_not_approvable(
    tmp_path: Path,
    journal: EventJournalStore,
    size: int,
) -> None:
    """Only denial is offered when there is no complete argument evidence, including after upload failure."""
    bots = {"code": _bot("code")}
    client = bots["code"].client
    client.rooms[_ROOM] = nio.MatrixRoom(_ROOM, client.user_id)
    client.olm = None
    client.upload.side_effect = nio.LocalProtocolError("local transport detail")
    manager = _manager(tmp_path, bots, journal.principal(_BOOKS))
    try:
        card = await manager.prepare_reply_card(
            approval_id="card-1",
            continuation_id="paused",
            continuation_generation=0,
            entity_name="code",
            response_event_id="$waiting",
            tool_call_id="call-1",
            tool_name="write_file",
            arguments={"input": "x" * size},
            room_id=_ROOM,
            requester_id="@alice:example.org",
            approver_user_id="@alice:example.org",
            expires_at_ns=time.time_ns() + 60_000_000_000,
            agent_name="code",
            thread_id=None,
            grant_operation=None,
        )
        assert card is not None
        assert card.approvable is False
        assert card.payload["approvable"] is False
        assert "full_arguments" not in card.payload
        instruction = (
            "Full arguments are unavailable; this call can't be approved · "
            "React ❌ to deny · Reply to this message to deny with a reason"
        )
        assert card.payload["body"].endswith(f"\n\n{instruction}")
        assert card.payload["formatted_body"].endswith(f"<p>{instruction}</p>")
        assert client.upload.await_count == int(size == 70_000)
    finally:
        await manager.shutdown()
