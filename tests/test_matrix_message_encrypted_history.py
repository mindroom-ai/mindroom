"""Room-history reads retain encrypted wire events for the owned nio client."""

from __future__ import annotations

import json
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any
from unittest.mock import AsyncMock, patch
from urllib.parse import parse_qs, unquote, urlparse
from uuid import uuid4

import nio
import pytest
import pytest_asyncio
from nio.crypto import InboundGroupSession, OlmAccount, OutboundGroupSession
from nio.durable import DurableSyncConfig

from mindroom.custom_tools.matrix_message import MatrixMessageTools
from mindroom.event_journal.store import EventJournalStore
from mindroom.matrix._owned_session import MatrixCredentials, OwnedMatrixSession, open_owned_matrix_session
from mindroom.matrix.event_types import STABLE_POLL_START_TYPE, UNSTABLE_POLL_START_TYPE
from mindroom.matrix.message_builder import build_matrix_edit_content
from mindroom.matrix.polls import PollAnswer, PollStart, build_poll_edit_content, build_poll_start_content
from mindroom.matrix_content_keys import TOOL_APPROVAL_CONTENT_KEY
from mindroom.tool_system.runtime_context import ToolRuntimeContext, tool_runtime_context
from tests.polls.conftest import wire_event
from tests.support.delivery import delivered_matrix_side_effect, serve_conversation_reader
from tests.support.turn_mocks import make_visible_message
from tests.test_matrix_message_tool import _make_context

if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from pathlib import Path


@dataclass
class _HttpResponse:
    payload: dict[str, Any] | list[dict[str, Any]]
    status: int = 200
    content_type: str = "application/json"
    content_disposition: None = None

    async def json(self) -> dict[str, Any] | list[dict[str, Any]]:
        return json.loads(json.dumps(self.payload))


@dataclass
class _RoomHistory:
    context: ToolRuntimeContext
    owned: OwnedMatrixSession
    wire: list[dict[str, Any]] = field(default_factory=list)
    delivered: list[list[str]] = field(default_factory=list)

    def encrypted(
        self,
        event_id: str,
        timestamp: int,
        content: dict[str, Any],
        *,
        with_key: bool = True,
        sender: str = "@alice:localhost",
    ) -> dict[str, Any]:
        """Build real Megolm ciphertext and optionally retain its decryption key."""
        peer = OlmAccount()
        outbound = OutboundGroupSession()
        inbound = InboundGroupSession(
            outbound.session_key,
            peer.identity_keys["ed25519"],
            peer.identity_keys["curve25519"],
            self.context.room_id,
        )
        if with_key:
            assert self.owned.client.olm is not None
            with self.owned.session._outbound.transaction():
                self.owned.client.olm.merge_inbound_group_session(inbound)
                assert (
                    self.owned.client.olm.inbound_group_store.get(inbound.room_id, inbound.sender_key, inbound.id)
                    is inbound
                )
        outbound.mark_as_shared()
        ciphertext = outbound.encrypt(
            json.dumps({"room_id": self.context.room_id, "type": "m.room.message", "content": content}),
        )
        return {
            "type": "m.room.encrypted",
            "room_id": self.context.room_id,
            "event_id": event_id,
            "sender": sender,
            "origin_server_ts": timestamp,
            "content": {
                "algorithm": "m.megolm.v1.aes-sha2",
                "device_id": "PEER",
                "sender_key": peer.identity_keys["curve25519"],
                "session_id": outbound.id,
                "ciphertext": ciphertext,
            },
        }

    async def read(self, thread_id: str = "room", *, limit: int = 5) -> dict[str, Any]:
        with tool_runtime_context(self.context):
            response = await MatrixMessageTools().matrix_message(action="read", thread_id=thread_id, limit=limit)
            return json.loads(response)


@pytest_asyncio.fixture
async def history(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[_RoomHistory]:
    """Keep owned setup, URL encoding, parsing, and crypto real; replace HTTP only."""
    context = _make_context(thread_id=None, storage_path=tmp_path)
    journal = EventJournalStore.open_sqlite(tmp_path / "journal.db")
    owned = await open_owned_matrix_session(
        "https://localhost",
        MatrixCredentials(context.client.user_id, "DEVICE", "test-token"),
        context.runtime_paths,
        consumer_store=journal.principal(context.client.user_id),
        new_consumer_generation=uuid4(),
        config=DurableSyncConfig(),
    )
    owned.client.rooms.update(context.client.rooms)
    state = _RoomHistory(replace(context, client=owned.client), owned)

    async def transport(_client: nio.AsyncClient, method: str, path: str, *_args: object) -> _HttpResponse:
        parsed = urlparse(path)
        assert method == "GET"
        if parsed.path.endswith("/state"):
            return _HttpResponse([])
        if "/event/" in parsed.path:
            event_id = unquote(parsed.path.rsplit("/", 1)[-1])
            return _HttpResponse(next(event for event in state.wire if event["event_id"] == event_id))
        assert parsed.path.endswith("/messages")
        query = parse_qs(parsed.query)
        assert query["dir"] == ["b"]
        event_filter = json.loads(query.get("filter", ["{}"])[0])
        types = event_filter.get("types")
        # Apply the emitted wire filter before nio parses or decrypts any event.
        events = [event for event in state.wire if types is None or event["type"] in types]
        start = int(query.get("from", ["0"])[0])
        end = start + int(query["limit"][0])
        chunk = events[start:end]
        state.delivered.append([event["event_id"] for event in chunk])
        return _HttpResponse({"start": str(start), "chunk": chunk, **({"end": str(end)} if end < len(events) else {})})

    monkeypatch.setattr(nio.AsyncClient, "send", transport)
    MatrixMessageTools._recent_actions.clear()
    try:
        yield state
    finally:
        await owned.session.close()
        await owned.client.close()
        await journal.close()


def _plaintext() -> dict[str, Any]:
    return {
        "type": "m.room.message",
        "event_id": "$plain",
        "sender": "@alice:localhost",
        "origin_server_ts": 1,
        "content": {"msgtype": "m.text", "body": "older plaintext"},
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("edit", [False, True], ids=["card", "edit"])
async def test_plaintext_room_read_backfills_approval_notices(history: _RoomHistory, edit: bool) -> None:
    """A marked approval notice or edit must not spend the sole visible-history slot."""
    card = {"msgtype": "m.notice", "body": "Approval required", TOOL_APPROVAL_CONTENT_KEY: True}
    history.wire = [wire_event("$card", card, event_type="m.room.message", ts=2), _plaintext()]
    if edit:
        replacement = wire_event(
            "$edit",
            {
                "msgtype": "m.notice",
                "body": "* Approved",
                "m.relates_to": {"rel_type": "m.replace", "event_id": "$card"},
                "m.new_content": {**card, "body": "Approved"},
            },
            event_type="m.room.message",
            ts=3,
        )
        history.wire.insert(0, replacement)

    payload = await history.read(limit=1)

    assert payload["status"] == "ok"
    assert [message["event_id"] for message in payload["messages"]] == ["$plain"]
    assert history.delivered == ([["$edit"], ["$card", "$plain"]] if edit else [["$card"], ["$plain"]])


@pytest.mark.asyncio
async def test_room_read_backfills_a_batch_of_approval_cards_and_edits(history: _RoomHistory) -> None:
    """Five cards and their edits fit in one backfill page, even when the read requests one message."""
    card = {"msgtype": "m.notice", "body": "Approval required", TOOL_APPROVAL_CONTENT_KEY: True}
    for index in reversed(range(5)):
        card_id = f"$card-{index}"
        history.wire.extend(
            [
                wire_event(
                    f"$edit-{index}",
                    build_matrix_edit_content(card_id, {**card, "body": "Approved"}),
                    event_type="m.room.message",
                    ts=3 + 2 * index,
                ),
                wire_event(card_id, card, event_type="m.room.message", ts=2 + 2 * index),
            ],
        )
    history.wire.append(_plaintext())

    payload = await history.read(limit=1)

    assert payload["status"] == "ok"
    assert [message["event_id"] for message in payload["messages"]] == ["$plain"]
    assert history.delivered == [["$edit-4"], [event["event_id"] for event in history.wire[1:]]]


@pytest.mark.asyncio
async def test_room_read_trims_backfill_before_folding_edits(history: _RoomHistory) -> None:
    """An older original outside the requested window must not change the order of edits inside it."""
    card = {"msgtype": "m.notice", "body": "Approval required", TOOL_APPROVAL_CONTENT_KEY: True}
    text = {"msgtype": "m.text", "body": "Corrected text"}
    history.wire = [
        wire_event("$card", card, event_type="m.room.message", ts=4),
        wire_event(
            "$edit",
            build_matrix_edit_content("$plain", text),
            event_type="m.room.message",
            sender="@alice:localhost",
            ts=3,
        ),
        wire_event("$other", {"msgtype": "m.text", "body": "Other text"}, event_type="m.room.message", ts=2),
        _plaintext(),
    ]

    payload = await history.read(limit=1)

    assert payload["status"] == "ok"
    [message] = payload["messages"]
    assert (message["event_id"], message["body"]) == ("$plain", "Corrected text")
    assert message["thread_id_unknown"] is True


@pytest.mark.asyncio
async def test_owned_room_read_excludes_encrypted_approval_cards(history: _RoomHistory) -> None:
    """A readable approval notice must not become a conversation message."""
    card = {"msgtype": "m.notice", "body": "Approval required", TOOL_APPROVAL_CONTENT_KEY: True}
    history.wire = [history.encrypted("$card", 2, card), _plaintext()]
    control = await history.owned.client.room_messages(history.context.room_id, limit=5)
    assert isinstance(control, nio.RoomMessagesResponse)
    assert isinstance(control.chunk[0], nio.RoomMessageNotice)

    payload = await history.read()

    assert [message["event_id"] for message in payload["messages"]] == ["$plain"]


@pytest.mark.asyncio
@pytest.mark.parametrize("encrypted", [False, True], ids=["plaintext", "encrypted"])
@pytest.mark.parametrize("marked", [False, True], ids=["notice", "approval"])
async def test_matrix_message_edit_distinguishes_approval_cards_from_notices(
    history: _RoomHistory,
    *,
    encrypted: bool,
    marked: bool,
) -> None:
    """Only the approval manager may edit an approval notice, even if this agent sent it."""
    content: dict[str, Any] = {"msgtype": "m.notice", "body": "Original notice"}
    if marked:
        content[TOOL_APPROVAL_CONTENT_KEY] = True
    sender = history.context.client.user_id
    event = (
        history.encrypted("$notice", 2, content, sender=sender)
        if encrypted
        else wire_event("$notice", content, event_type="m.room.message", sender=sender, ts=2)
    )
    history.wire = [event]
    send = AsyncMock(side_effect=delivered_matrix_side_effect("$edit"))

    with patch("mindroom.matrix.client_delivery.send_message_outcome", send), tool_runtime_context(history.context):
        response = await MatrixMessageTools().matrix_message(action="edit", event_id="$notice", message="Revised")

    payload = json.loads(response)
    if marked:
        assert payload["status"] == "error"
        assert payload["message"] == "Target event is unavailable."
        send.assert_not_awaited()
    else:
        assert payload["status"] == "ok"
        send.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("scenario", ["encrypted-only", "mixed", "encrypted-edit"])
async def test_owned_room_read_decrypts_wire_history(history: _RoomHistory, scenario: str) -> None:
    """A plaintext-only server filter must not hide decryptable messages or edits."""
    history.wire = [history.encrypted("$encrypted", 2, {"msgtype": "m.text", "body": "encrypted original"})]
    expected = [("$encrypted", "encrypted original")]
    if scenario == "mixed":
        history.wire.append(_plaintext())
        expected.insert(0, ("$plain", "older plaintext"))
    elif scenario == "encrypted-edit":
        history.wire.insert(
            0,
            history.encrypted(
                "$edit",
                3,
                {
                    "msgtype": "m.text",
                    "body": "* corrected encrypted text",
                    "m.relates_to": {"rel_type": "m.replace", "event_id": "$encrypted"},
                    "m.new_content": {"msgtype": "m.text", "body": "corrected encrypted text"},
                },
            ),
        )
        expected = [("$encrypted", "corrected encrypted text")]

    # Establish valid wire envelopes and keys before exercising the tool's filter.
    control = await history.owned.client.room_messages(history.context.room_id, limit=5)
    assert isinstance(control, nio.RoomMessagesResponse)
    assert len(control.chunk) == len(history.wire)
    assert all(isinstance(event, nio.RoomMessageText) for event in control.chunk)

    payload = await history.read()

    assert payload["status"] == "ok"
    assert [(message["event_id"], message["body"]) for message in payload["messages"]] == expected
    if scenario == "encrypted-edit":
        assert payload["messages"][0]["timestamp"] == 2
        assert payload["messages"][0]["latest_event_id"] == "$edit"
    history.context.conversation_reader.read_strict.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("event_type", [STABLE_POLL_START_TYPE, UNSTABLE_POLL_START_TYPE])
@pytest.mark.parametrize("bundled", [False, True], ids=["timeline-edit", "bundled-edit"])
async def test_room_read_shows_poll_roots_at_their_latest_revision(
    history: _RoomHistory,
    event_type: str,
    bundled: bool,
) -> None:
    """The room sentinel discovers unedited and edited polls by their original event IDs."""
    draft = PollStart("Lunch?", (PollAnswer("a", "Pizza"), PollAnswer("b", "Tacos")), event_type=event_type)
    content = build_poll_start_content(draft)
    plain = wire_event("$plain-poll", content, event_type=event_type, ts=1)
    root = wire_event("$edited-poll", content, event_type=event_type, ts=2)
    edit = wire_event(
        "$edit",
        build_poll_edit_content("$edited-poll", replace(draft, question="Dinner?")),
        event_type=event_type,
        ts=4,
    )
    older_edit = wire_event(
        "$older-edit",
        build_poll_edit_content("$edited-poll", replace(draft, question="Breakfast?")),
        event_type=event_type,
        ts=3,
    )
    history.wire = [older_edit, root, plain]
    if bundled:
        root["unsigned"] = {"m.relations": {"m.replace": edit}}
    else:
        history.wire.insert(0, edit)

    payload = await history.read()

    assert payload["status"] == "ok"
    assert [(row["event_id"], row["latest_event_id"], row["timestamp"]) for row in payload["messages"]] == [
        ("$plain-poll", "$plain-poll", 1),
        ("$edited-poll", "$edit", 2),
    ]
    for row, question in zip(payload["messages"], ("Lunch?", "Dinner?"), strict=True):
        event_id = row["event_id"]
        assert row["body"] == (
            f"[poll, disclosed, choose up to 1]\n{question}\n1. Pizza (ID: a)\n2. Tacos (ID: b)\n"
            f'poll {event_id}; call polls(action="get", event_id={event_id!r}) for live status/tallies'
        )


@pytest.mark.asyncio
async def test_owned_room_read_skips_ciphertext_without_keys(history: _RoomHistory) -> None:
    """An admitted encrypted event without its key stays invisible beside readable history."""
    history.wire = [
        history.encrypted("$missing-key", 2, {"msgtype": "m.text", "body": "unreadable"}, with_key=False),
        _plaintext(),
    ]

    payload = await history.read()

    assert payload["status"] == "ok"
    assert [(message["event_id"], message["body"]) for message in payload["messages"]] == [
        ("$plain", "older plaintext"),
    ]
    assert history.delivered == [["$missing-key", "$plain"]]


@pytest.mark.asyncio
async def test_owned_thread_read_uses_projection_without_room_history(history: _RoomHistory) -> None:
    """A selected thread still reads the journal projection, without direct room pagination."""
    message = make_visible_message(event_id="$projected", timestamp=1, sender="@alice:localhost", body="projected")
    serve_conversation_reader(history.context.conversation_reader, [message])
    history.wire = [history.encrypted("$unrelated", 2, {"msgtype": "m.text", "body": "room history"})]

    payload = await history.read(thread_id="$thread")

    assert payload["status"] == "ok"
    assert [(row["event_id"], row["body"]) for row in payload["messages"]] == [("$projected", "projected")]
    assert history.delivered == []
