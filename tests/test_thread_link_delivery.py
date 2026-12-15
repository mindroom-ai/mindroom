"""Thread origins on actual Matrix message and attachment delivery, including keyed replay."""

from __future__ import annotations

import asyncio
import json
from dataclasses import replace
from typing import TYPE_CHECKING, Any, cast
from unittest.mock import AsyncMock, Mock, patch
from uuid import uuid4

import nio
import pytest
from aiohttp import web
from nio.crypto import OlmAccount
from nio.durable import open_durable_sync

from mindroom.attachments.storage import register_local_attachment
from mindroom.constants import TURN_RESTRICTIONS_KEY
from mindroom.custom_tools.matrix_message import MatrixMessageTools
from mindroom.custom_tools.thread_links import ThreadLinksTools
from mindroom.matrix.client_delivery import send_message_result
from mindroom.matrix.client_session import MindRoomAsyncClient
from mindroom.matrix.conversation_reads import ConversationReader
from mindroom.matrix.provenance import TurnOutput
from mindroom.matrix.thread_links import LINK_EVENT_TYPE, ORIGIN_KEY, LinkMarker, link_content, new_link_id
from mindroom.matrix_content_keys import SUPPRESS_PUSH_KEY
from mindroom.message_target import MessageTarget
from mindroom.tool_system.runtime_context import tool_runtime_context
from mindroom.turn_restrictions import TurnRestrictions
from tests.matrix_state_helpers import room_state_from_room
from tests.support.thread_links import server as server  # noqa: PLC0414
from tests.test_matrix_agent_discovery import context as context  # noqa: PLC0414
from tests.test_membership_encryption_ownership import PEER, ROOM, USER, _membership_app, _seed_peer_keys

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable
    from pathlib import Path

    from mindroom.event_journal.store import EventJournalStore
    from mindroom.matrix.conversation_hydration import ConversationHydrator
    from mindroom.tool_system.runtime_context import ToolRuntimeContext
    from tests.support.thread_links import ThreadLinksMatrix

pytestmark = [pytest.mark.asyncio, pytest.mark.usefixtures("enforce_turn_authorization")]


async def test_keyed_same_room_start_carries_origin_on_the_actual_message(server: ThreadLinksMatrix) -> None:
    """A lost response does not create a second send or change the originating anchor."""
    work = server.context.room_id
    await server.message(work, "$planning")
    await server.message(work, "$suggestion", **{"m.relates_to": {"rel_type": "m.thread", "event_id": "$planning"}})
    server.lost_type = "m.room.message"
    with tool_runtime_context(server.context):
        first = json.loads(
            await MatrixMessageTools().matrix_message(
                action="send",
                message="work here",
                new_thread=True,
                idempotency_key="origin",
            ),
        )
        second = json.loads(await MatrixMessageTools().matrix_message(action="send", idempotency_key="origin"))
    assert first["status"] == "error"
    assert second["status"] == "ok"
    assert len(server.transactions) == 1
    assert (
        server.attempts[0][2]["io.mindroom.origin"] == server.fixture["sameRoomOrigin"]["content"]["io.mindroom.origin"]
    )
    assert server.attempts[0] == server.attempts[1]


async def test_remote_marker_failure_and_replay_do_not_change_the_receipt(server: ThreadLinksMatrix) -> None:
    """Retry the same intent and marker ID, including after a source marker acknowledgement is lost."""
    work, notes = server.rooms
    await server.message(work, "$planning")
    await server.message(work, "$suggestion", **{"m.relates_to": {"rel_type": "m.thread", "event_id": "$planning"}})
    await server.message(notes, "$notes")
    server.lost_type = "io.mindroom.thread.link"
    with tool_runtime_context(server.context):
        first = json.loads(
            await MatrixMessageTools().matrix_message(
                action="send",
                room_id=notes,
                thread_id="$notes",
                message="memo",
                idempotency_key="cross-room",
            ),
        )
        second = json.loads(
            await MatrixMessageTools().matrix_message(action="send", room_id=notes, idempotency_key="cross-room"),
        )
    assert first["status"] == "ok"
    assert first == second
    sent, marker, repeated_marker = server.attempts
    assert marker == repeated_marker
    assert sent[2]["io.mindroom.origin"] == {"v": 1, "id": marker[2]["id"]}
    assert marker[0] == work
    assert marker[2]["event_id"] == "$suggestion"
    assert "$notes" not in json.dumps(marker[2])
    assert "$planning" not in json.dumps(sent[2])
    assert len(server.transactions) == 2
    assert (await server.tool())["links"][0]["evidence"][0]["kind"] == "sent"


@pytest.mark.parametrize("recipient", [None, "general"])
async def test_media_root_gets_origin_before_any_recipient_dispatch(
    server: ThreadLinksMatrix,
    tmp_path: Path,
    recipient: str | None,
) -> None:
    """A media-only start links the actual first file; a recipient dispatch doesn't get a second edge."""
    work = server.context.room_id
    await server.message(work, "$planning")
    await server.message(work, "$suggestion", **{"m.relates_to": {"rel_type": "m.thread", "event_id": "$planning"}})
    file = tmp_path / "example.txt"
    file.write_text("Sample attachment")
    assert register_local_attachment(
        tmp_path,
        file,
        kind="file",
        attachment_id="att_sample",
    )
    ctx = replace(server.context, storage_path=tmp_path, attachment_ids=("att_sample",))
    with tool_runtime_context(ctx):
        result = json.loads(
            await MatrixMessageTools().matrix_message(
                action="send",
                new_thread=True,
                attachments=["att_sample"],
                recipient=recipient,
            ),
        )
    assert result["status"] == "ok", result
    (attachment,) = result["attachment_event_ids"]
    assert attachment == result["thread_id"]
    first = server.attempts[0][2]
    assert first["msgtype"] == "m.file"
    assert first["io.mindroom.origin"] == {"v": 1, "thread_id": "$planning", "event_id": "$suggestion"}
    if recipient is not None:
        second = server.attempts[1][2]
        assert "io.mindroom.origin" not in second
        assert second["m.relates_to"]["event_id"] == attachment
        assert second["m.mentions"]["user_ids"]
    assert (await server.tool())["links"][0]["evidence"] == [
        {
            "kind": "started",
            "direction": "out",
            "here_event_id": "$suggestion",
            "there_event_id": attachment,
        },
    ]


@pytest.mark.parametrize("target", ["$planning", "room", "$alternate", "wider-target", "encrypted-target"])
async def test_send_origin_is_scoped_to_permitted_branch(server: ThreadLinksMatrix, target: str) -> None:
    """Timeline and same-thread sends get none; an unavailable trigger uses the root, not the latest reply."""
    work, notes = server.rooms
    await server.message(work, "$planning")
    await server.message(work, "$alternate")
    await server.message(work, "$latest", **{"m.relates_to": {"rel_type": "m.thread", "event_id": "$planning"}})
    await server.message(notes, "$notes")
    args = {"thread_id": target}
    if target.endswith("-target"):
        args = {"thread_id": "$notes", "room_id": notes}
        if target == "wider-target":
            server.rooms[notes].add_member("@elsewhere:example.org", "Elsewhere", None)
        else:
            server.rooms[notes].encrypted = True
            server.context.client.olm = Mock()
    with tool_runtime_context(server.context):
        result = json.loads(await MatrixMessageTools().matrix_message(action="send", message="memo", **args))
    assert result["status"] == "ok", result
    [(room_id, message_type, content)] = server.attempts
    assert room_id == args.get("room_id", work)
    assert message_type == "m.room.message"
    if target == "$alternate":
        assert content["io.mindroom.origin"] == {"v": 1, "thread_id": "$planning", "event_id": "$planning"}
    else:
        assert "io.mindroom.origin" not in content


async def test_start_is_listed_before_sync_echo_even_with_only_a_point_read(server: ThreadLinksMatrix) -> None:
    """Live discovery gets a chance before busy edited history consumes the room budget."""
    work = server.context.room_id
    await server.message(work, "$planning")
    for i in range(21):
        event_id = f"$older-{i}"
        await server.message(work, event_id)
        await server.message(
            work,
            f"$edit-{i}",
            "* No link",
            **{
                "m.relates_to": {"rel_type": "m.replace", "event_id": event_id},
                "m.new_content": {"msgtype": "m.text", "body": "No link"},
            },
        )

    async def get_event(room_id: str, event_id: str) -> nio.RoomGetEventResponse | nio.RoomGetEventError:
        if event_id.startswith("$older-"):
            await asyncio.sleep(0.1)
        return server.get_event(room_id, event_id)

    server.echo_sends = False
    with tool_runtime_context(server.context):
        result = json.loads(
            await MatrixMessageTools().matrix_message(action="send", message="a branch", new_thread=True),
        )
    assert result["status"] == "ok"
    root = result["thread_id"]
    with patch.object(server.context.client, "room_get_event", AsyncMock(side_effect=get_event)):
        assert (await server.tool())["links"][0]["thread_id"] == root
    server.hidden_history_events.add(root)
    assert (await server.tool(thread_id=root))["links"][0]["evidence"][0]["kind"] == "started"


@pytest.mark.parametrize(
    "change",
    ["source-redacted", "destination-redacted", "audience-changed", "destination-encrypted", "denials"],
)
async def test_retry_revalidates_marker_and_preserves_original_denials(server: ThreadLinksMatrix, change: str) -> None:
    """An undelivered marker may be retried only with fresh proofs and at least the original denials."""
    work, notes = server.rooms
    await server.message(work, "$planning")
    await server.message(work, "$suggestion", **{"m.relates_to": {"rel_type": "m.thread", "event_id": "$planning"}})
    await server.message(notes, "$notes")
    server.fail_room = work
    original = TurnRestrictions(frozenset({"slack:write"}))
    with tool_runtime_context(replace(server.context, turn_restrictions=original)):
        first = json.loads(
            await MatrixMessageTools().matrix_message(
                action="send",
                room_id=notes,
                thread_id="$notes",
                message="memo",
                idempotency_key="recheck",
            ),
        )
    assert first["status"] == "ok"
    assert len(server.attempts) == 2
    server.fail_room = None
    if change == "audience-changed":
        server.rooms[notes].add_member("@only-notes:example.org", "Only in notes", None)
    if change == "destination-encrypted":
        server.rooms[notes].encrypted = True
    if change.endswith("-redacted"):
        room_id, event_id = (work, "$suggestion") if change == "source-redacted" else (notes, first["event_id"])
        await server.ingest(
            {
                "type": "m.room.redaction",
                "room_id": room_id,
                "event_id": "$redaction",
                "sender": "@casey:example.org",
                "redacts": event_id,
                "content": {},
            },
        )
    current = TurnRestrictions(frozenset({"automation:write"}))
    with tool_runtime_context(replace(server.context, turn_restrictions=current)):
        replay = json.loads(
            await MatrixMessageTools().matrix_message(action="send", room_id=notes, idempotency_key="recheck"),
        )
    assert replay == first
    if change == "denials":
        assert len(server.attempts) == 3
        assert server.attempts[-1][2][TURN_RESTRICTIONS_KEY] == {"denied": ["automation:write", "slack:write"]}
    else:
        assert len(server.attempts) == 2


async def test_keyed_send_omits_encrypted_pairing_from_pending_and_completed_receipt(server: ThreadLinksMatrix) -> None:
    """The pre-send intent and the completed receipt do not serialize the private association."""
    work, notes = server.rooms
    server.rooms[work].encrypted = server.rooms[notes].encrypted = True
    server.context.client.olm = Mock()
    await server.message(work, "$planning")
    await server.message(work, "$suggestion", **{"m.relates_to": {"rel_type": "m.thread", "event_id": "$planning"}})
    await server.message(notes, "$notes")
    server.lost_type = "m.room.message"
    ledger_root = server.context.runtime_paths.control_state_root
    assert ledger_root is not None
    with tool_runtime_context(server.context):
        first = json.loads(
            await MatrixMessageTools().matrix_message(
                action="send",
                room_id=notes,
                thread_id="$notes",
                message="memo",
                idempotency_key="encrypted",
            ),
        )
        assert first["status"] == "error"
        (ledger,) = (ledger_root / "matrix_message_sends").glob("*.json")
        pending = ledger.read_text()
        replay = json.loads(
            await MatrixMessageTools().matrix_message(action="send", room_id=notes, idempotency_key="encrypted"),
        )
    assert replay["status"] == "ok"
    assert len(server.transactions) == 1
    for document in (pending, ledger.read_text()):
        for secret in (work, "$planning", "$suggestion", "remote_origin", "io.mindroom.origin"):
            assert secret not in document
    assert all(kind == "m.room.message" and "io.mindroom.origin" not in body for _, kind, body in server.attempts)


@pytest.mark.parametrize("target", ["local", "remote"])
async def test_pending_send_rechecks_origin_before_first_delivery(server: ThreadLinksMatrix, target: str) -> None:
    """A persisted intent does not grant a later send authority to publish its origin."""
    work, notes = server.rooms
    room_id = work if target == "local" else notes
    await server.message(work, "$planning")
    await server.message(work, "$suggestion", **{"m.relates_to": {"rel_type": "m.thread", "event_id": "$planning"}})
    with (
        tool_runtime_context(server.context),
        patch.object(
            server.context.client,
            "room_send",
            new=AsyncMock(return_value=nio.RoomSendError("Unavailable", "M_UNKNOWN")),
        ) as rejected_send,
    ):
        first = json.loads(
            await MatrixMessageTools().matrix_message(
                action="send",
                room_id=room_id,
                message="memo",
                new_thread=True,
                idempotency_key="pending",
            ),
        )
    assert first["status"] == "error"
    assert rejected_send.await_args is not None
    frozen = rejected_send.await_args.kwargs
    assert ORIGIN_KEY in frozen["content"]
    assert not server.transactions

    # The source became encrypted; existing clear roots are still readable.
    server.rooms[work].encrypted = True
    server.context.client.olm = Mock()
    with tool_runtime_context(server.context):
        retry = json.loads(
            await MatrixMessageTools().matrix_message(action="send", room_id=room_id, idempotency_key="pending"),
        )
        replay = json.loads(
            await MatrixMessageTools().matrix_message(action="send", room_id=room_id, idempotency_key="pending"),
        )
    assert retry["status"] == "ok"
    assert replay == retry
    assert server.transactions == {frozen["tx_id"]: retry["event_id"]}
    [(_, kind, sent)] = server.attempts
    assert kind == "m.room.message"
    assert sent["body"] == frozen["content"]["body"]
    assert ORIGIN_KEY not in sent


async def _check_encrypted_link_and_send_tools(
    client: MindRoomAsyncClient,
    wire_events: list[dict[str, Any]],
    reject_marker: asyncio.Event,
) -> None:
    opaque = new_link_id()
    for root in ("$a", "$b"):
        assert await send_message_result(
            client,
            ROOM,
            {**link_content(LinkMarker("link", opaque, root)), SUPPRESS_PUSH_KEY: True},
            provenance=TurnOutput(TurnRestrictions()),
            message_type=LINK_EVENT_TYPE,
        )
    # Prove this would otherwise be usable evidence to the bot alone.
    old_half = nio.Event.parse_event(wire_events[0])
    assert isinstance(old_half, nio.MegolmEvent)
    assert client.decrypt_event(old_half).source["content"]["id"] == opaque
    toolkit = ThreadLinksTools()
    with patch.object(client, "decrypt_event", wraps=client.decrypt_event) as decrypt:
        linked = json.loads(await toolkit.thread_links("link", "$b"))
        unlinked = json.loads(await toolkit.thread_links("unlink", "$b"))
        reject_marker.set()
        assert json.loads(await toolkit.thread_links("link", "$b")) == linked
        assert json.loads(await toolkit.thread_links("unlink", "$b")) == unlinked
        assert json.loads(await toolkit.thread_links("list", "$b"))["status"] == "error"
        decrypt.assert_not_called()
    assert linked["status"] == unlinked["status"] == "error"
    assert "$b" not in json.dumps([linked, unlinked])
    assert len(wire_events) == 2

    receipt = json.loads(
        await MatrixMessageTools().matrix_message(action="send", new_thread=True, message="ordinary memo"),
    )
    assert receipt["status"] == "ok", receipt
    assert len(wire_events) == 3
    assert wire_events[-1]["event_id"] == receipt["event_id"] == receipt["thread_id"]
    encrypted = nio.Event.parse_event(wire_events[-1])
    assert isinstance(encrypted, nio.MegolmEvent)
    content = client.decrypt_event(encrypted).source["content"]
    assert content["body"] == "ordinary memo"
    assert ORIGIN_KEY not in content


async def test_historical_encrypted_links_do_not_authorize_tool_writes_or_change_sends(
    context: ToolRuntimeContext,
    tmp_path: Path,
    journal_store: EventJournalStore,
) -> None:
    """The bot can read the old pair, but cannot prove a joined member has its keys."""
    no_key = "@no-key:example.org"
    shares: list[dict[str, Any]] = []
    wire_events: list[dict[str, Any]] = []
    reject_marker = asyncio.Event()

    @web.middleware
    async def routes(
        request: web.Request,
        handler: Callable[[web.Request], Awaitable[web.StreamResponse]],
    ) -> web.StreamResponse:
        if "/relations/" in request.path:
            root = request.path.split("/relations/")[-1].partition("/")[0]
            return web.json_response(
                {"chunk": [event for event in wire_events if event["content"]["m.relates_to"]["event_id"] == root]},
            )
        if "/send/m.room.encrypted/" not in request.path:
            return await handler(request)
        content = await request.json()
        if reject_marker.is_set() and content.get("m.relates_to", {}).get("rel_type") == "m.reference":
            return web.json_response({"errcode": "M_FORBIDDEN", "error": "Marker refused"}, status=403)
        event_id = f"$encrypted-{len(wire_events)}"
        wire_events.append(
            {
                "room_id": ROOM,
                "event_id": event_id,
                "sender": USER,
                "origin_server_ts": 100,
                "type": "m.room.encrypted",
                "content": content,
            },
        )
        return web.json_response({"event_id": event_id})

    app = _membership_app([USER, PEER, no_key], shares, [])
    app.middlewares.append(routes)
    runner = web.AppRunner(app)
    await runner.setup()
    try:
        await web.TCPSite(runner, "127.0.0.1", 0).start()
        host, port = runner.addresses[0]
        client = MindRoomAsyncClient(f"http://{host}:{port}", USER, "BOT", store_path=None)
        client.restore_login(USER, "BOT", "test-token")
        durable = open_durable_sync(client, consumer_id=uuid4(), store_path=tmp_path / "crypto")
        try:
            peer = OlmAccount()
            peer.generate_one_time_keys(1)
            _seed_peer_keys(durable, client, peer)
            room = nio.MatrixRoom(ROOM, USER, encrypted=True)
            for user in (USER, PEER, no_key):
                room.add_member(user, user, None)
            client.rooms[ROOM] = room
            ctx = replace(
                context,
                client=client,
                room=room,
                requester_id=PEER,
                conversation_reader=ConversationReader(
                    journal_store.principal("encrypted-links"),
                    cast("ConversationHydrator", None),
                ),
                target=MessageTarget.resolve(room_id=ROOM, thread_id="$a", reply_to_event_id=None),
            )
            with (
                patch.object(
                    MindRoomAsyncClient,
                    "room_get_authorization_state",
                    new=AsyncMock(return_value=room_state_from_room(room)),
                ),
                patch.object(
                    client,
                    "room_get_event",
                    new=AsyncMock(
                        side_effect=lambda room_id, event_id: nio.RoomGetEventResponse.from_dict(
                            {
                                "type": "m.room.message",
                                "event_id": event_id,
                                "room_id": room_id,
                                "sender": PEER,
                                "origin_server_ts": 1,
                                "content": {"msgtype": "m.text", "body": "Root"},
                            },
                        ),
                    ),
                ),
                tool_runtime_context(ctx),
            ):
                await _check_encrypted_link_and_send_tools(client, wire_events, reject_marker)
            assert any(PEER in share for share in shares)
            assert all(no_key not in share for share in shares)
        finally:
            await durable.close()
            await client.close()
    finally:
        await runner.cleanup()
