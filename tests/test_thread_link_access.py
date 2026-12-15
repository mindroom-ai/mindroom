"""Requester and audience policy for Matrix thread links."""

from __future__ import annotations

import asyncio
import json
from dataclasses import replace
from typing import TYPE_CHECKING, Any, cast
from unittest.mock import AsyncMock, patch
from uuid import uuid4

import nio
import pytest
from aiohttp import web
from nio.crypto import OlmAccount
from nio.durable import open_durable_sync

from mindroom.contacts.store import ContactParty, ContactRecord, ContactSide, update_contacts
from mindroom.custom_tools.matrix_message import MatrixMessageTools
from mindroom.custom_tools.thread_link_access import LinkAccess
from mindroom.custom_tools.thread_links import ThreadLinksTools
from mindroom.matrix.client_delivery import send_message_result
from mindroom.matrix.client_session import MindRoomAsyncClient
from mindroom.matrix.conversation_reads import ConversationReader
from mindroom.matrix.event_types import STABLE_POLL_START_TYPE, UNSTABLE_POLL_START_TYPE
from mindroom.matrix.polls import PollAnswer, PollStart, build_poll_start_content
from mindroom.matrix.provenance import TurnOutput
from mindroom.matrix.thread_links import LINK_EVENT_TYPE, ORIGIN_KEY, LinkMarker, link_content, new_link_id
from mindroom.matrix_content_keys import SUPPRESS_PUSH_KEY
from mindroom.message_target import MessageTarget
from mindroom.requester_identity import is_persisted_managed_entity_id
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


@pytest.mark.parametrize(
    "failure",
    [nio.RoomGetEventError("Unavailable", code) for code in ("M_NOT_FOUND", "M_SENDER_IGNORED", "M_FORBIDDEN")]
    + [TimeoutError("Point read timed out"), nio.LocalProtocolError("Client not ready")],
)
async def test_unavailable_point_read_is_not_link_evidence(
    server: ThreadLinksMatrix,
    failure: nio.RoomGetEventError | TimeoutError | nio.LocalProtocolError,
) -> None:
    """Ignore missing or unreadable originals even when the journal has them."""
    ctx = server.context
    await server.message(ctx.room_id, "$planning")
    assert await LinkAccess(ctx).event(ctx.room_id, "$planning") is not None
    cast("AsyncMock", ctx.client._send).side_effect = [failure]
    assert await LinkAccess(ctx).event(ctx.room_id, "$planning") is None


@pytest.mark.parametrize("late_joiner", ["requester", "audience"])
async def test_plain_reply_requires_a_native_child_visible_to_requester_and_audience(
    server: ThreadLinksMatrix,
    late_joiner: str,
) -> None:
    """Visible root and reply point reads do not authorize evidence from an older native child."""
    work, notes = server.rooms
    await server.message(notes, "$notes", echo=False)
    await server.message(
        notes,
        "$native",
        echo=False,
        **{"m.relates_to": {"rel_type": "m.thread", "event_id": "$notes"}},
    )
    # Cross-server origin timestamps need not follow event arrival order.
    server.events[notes, "$native"]["origin_server_ts"] = 50
    await server.message(notes, "$plain", echo=False, **{"m.relates_to": {"m.in_reply_to": {"event_id": "$notes"}}})
    user_id = server.context.requester_id
    if late_joiner == "audience":
        user_id = "@late:example.org"
        for room_id in (work, notes):
            server.rooms[room_id].add_member(user_id, "Late", None)
    server.rooms[notes].history_visibility = "joined"
    state = room_state_from_room(server.rooms[notes])
    next(event for event in state.events if event.get("state_key") == user_id)["origin_server_ts"] = 75
    server.state_overrides[notes] = state
    access = LinkAccess(server.context)
    assert await access.endpoint(notes, "$notes") is not None
    assert await access.visible(notes, server.events[notes, "$plain"]["origin_server_ts"])
    assert await access.endpoint(notes, "$plain") is None


@pytest.mark.parametrize("kind", ["unknown", "malformed-poll", "stable-poll", "unstable-poll", "voice"])
async def test_unindexed_native_child_must_be_a_visible_message(server: ThreadLinksMatrix, kind: str) -> None:
    """Direct reads and relation proofs agree on what can be linked as a visible message."""
    _, notes = server.rooms
    await server.message(notes, "$notes", echo=False)
    await server.message(notes, "$plain", echo=False, **{"m.relates_to": {"m.in_reply_to": {"event_id": "$notes"}}})
    event_type = "m.room.message"
    content: dict[str, object]
    if kind == "unknown":
        content = {"msgtype": "m.unknown", "body": "Not readable by the journal"}
    elif kind == "malformed-poll":
        event_type = STABLE_POLL_START_TYPE
        content = {"m.poll": {"answers": []}}
    elif kind == "voice":
        content = {"msgtype": "m.audio", "body": "Voice message", "url": "mxc://example.org/voice", "m.voice": {}}
    else:
        event_type = STABLE_POLL_START_TYPE if kind == "stable-poll" else UNSTABLE_POLL_START_TYPE
        content = build_poll_start_content(
            PollStart("Which?", (PollAnswer("a", "Yes"), PollAnswer("b", "No")), event_type=event_type),
        )
    await server.ingest(
        {
            "room_id": notes,
            "event_id": "$native",
            "type": event_type,
            "sender": "@reader:example.org",
            "content": {**content, "m.relates_to": {"rel_type": "m.thread", "event_id": "$notes"}},
        },
        echo=False,
    )

    access = LinkAccess(server.context)
    expected = kind not in {"unknown", "malformed-poll"}
    assert (
        await access.endpoint(notes, "$plain") is not None,
        await access.endpoint(notes, "$native") is not None,
    ) == (expected, expected)


@pytest.mark.parametrize("scenario", ["same-room", "cross-room", "different-sender"])
async def test_regenerated_edit_send_anchors_to_its_original_reply(server: ThreadLinksMatrix, scenario: str) -> None:
    """The regenerated turn names the replacement; the link must jump to the same-sender original."""
    work, notes = server.rooms
    destination_room = notes if scenario == "cross-room" else work
    await server.message(work, "$planning")
    await server.message(destination_room, "$branch")
    for event_id, rel_type, target in (
        ("$suggestion", "m.thread", "$planning"),
        ("$revision", "m.replace", "$suggestion"),
    ):
        content: dict[str, object] = {
            "body": "Reply",
            "msgtype": "m.text",
            "m.relates_to": {"rel_type": rel_type, "event_id": target},
        }
        if rel_type == "m.replace":
            content["body"] = "* Updated reply"
            content["m.new_content"] = {"body": "Updated reply", "msgtype": "m.text"}
        await server.ingest(
            {
                "room_id": work,
                "event_id": event_id,
                "type": "m.room.message",
                "sender": (
                    "@other:example.org"
                    if event_id == "$suggestion" and scenario == "different-sender"
                    else server.context.requester_id
                ),
                "content": content,
            },
        )

    # Edit regeneration keeps the saved thread target and uses the replacement as its turn source.
    with tool_runtime_context(replace(server.context, membership_turn_id="$revision")):
        result = json.loads(
            await MatrixMessageTools().matrix_message(
                action="send",
                message="Follow-up",
                room_id=destination_room,
                thread_id="$branch",
            ),
        )
    assert result["status"] == "ok", result
    if scenario == "cross-room":
        [(_, _, sent), (marker_room, kind, marker)] = server.attempts
        assert (marker_room, kind, marker["event_id"]) == (work, LINK_EVENT_TYPE, "$suggestion")
        assert sent[ORIGIN_KEY] == {"v": 1, "id": marker["id"]}
    else:
        [(_, _, sent)] = server.attempts
        anchor = "$planning" if scenario == "different-sender" else "$suggestion"
        assert sent[ORIGIN_KEY] == {"v": 1, "thread_id": "$planning", "event_id": anchor}


@pytest.mark.parametrize(
    "denied",
    [
        "requester-left",
        "wider-output",
        "same-room-old",
        "local-audience-old",
        "unknown-state",
        "contact",
        "encrypted-state",
        "encrypted-cache",
        "malformed-encryption",
    ],
)
async def test_pair_hidden_without_both_history_and_audience_proofs(server: ThreadLinksMatrix, denied: str) -> None:
    """Bot membership does not let it expose a private counterpart or its activity."""
    work, notes = server.rooms
    await server.message(work, "$planning", "Secret source")
    await server.message(notes, "$notes", "Secret counterpart")
    for event in server.fixture["manualHalves"]:
        await server.ingest(event)
    assert (await server.tool())["links"]
    if denied == "requester-left":
        state = room_state_from_room(server.rooms[notes])
        state.events = [event for event in state.events if event.get("state_key") != server.context.requester_id]
        server.state_overrides[notes] = state
    elif denied == "wider-output":
        server.rooms[work].add_member("@not-in-notes:example.org", "Not in notes", None)
    elif denied in ("same-room-old", "local-audience-old"):
        late_user = server.context.requester_id if denied == "same-room-old" else "@late:example.org"
        if denied == "local-audience-old":
            for room in server.rooms.values():
                room.add_member(late_user, "Late in work only", None)
        server.rooms[work].history_visibility = "joined"
        state = room_state_from_room(server.rooms[work])
        member = next(event for event in state.events if event.get("state_key") == late_user)
        member["origin_server_ts"] = 1000
        server.state_overrides[work] = state
    elif denied == "contact":
        record = ContactRecord(
            id="example-contact",
            status="active",
            reason="Example",
            room_id=notes,
            requester=ContactParty(kind="remote_agent", id="@remote:example.org", owner=None),
            target=ContactParty(kind="person", id=server.context.requester_id, owner=server.context.requester_id),
            requester_side=ContactSide(),
            target_side=ContactSide(),
            origin_room_id=None,
            origin_thread_id=None,
        )
        update_contacts(server.context.runtime_paths, lambda book: book.contacts.append(record))
    elif denied in ("encrypted-state", "encrypted-cache", "malformed-encryption"):
        state = room_state_from_room(server.rooms[notes])
        encryption = {"algorithm": "m.megolm.v1.aes-sha2"}
        if denied == "encrypted-cache":
            server.rooms[notes].encrypted = True
        else:
            state.events.append(
                {
                    "type": "m.room.encryption",
                    "state_key": "",
                    "content": encryption if denied == "encrypted-state" else {},
                },
            )
        server.state_overrides[notes] = state
    else:
        cast("AsyncMock", server.context.client.room_get_state).return_value = nio.RoomGetStateError("Unknown")
        cast("AsyncMock", server.context.client.room_get_state).side_effect = None
    assert not (await server.tool()).get("links")
    rejected = await server.tool("link", room_id=notes, thread_id="$notes")
    assert rejected["status"] == "error"
    assert "$notes" not in json.dumps(rejected)


async def test_targeted_read_checks_managed_output_audience(server: ThreadLinksMatrix) -> None:
    """A managed bot in the output room must be able to read the counterpart, too."""
    work, notes = server.rooms
    await server.message(work, "$planning")
    await server.message(notes, "$notes")
    for event in server.fixture["manualHalves"]:
        await server.ingest(event)
    ctx = server.context
    other_bot = "@actual_code:localhost"
    assert is_persisted_managed_entity_id(other_bot, ctx.current_config, ctx.runtime_paths)
    server.rooms[work].add_member(other_bot, "Code", None)
    assert not (await server.tool(room_id=notes, thread_id="$notes")).get("links")
    server.rooms[notes].add_member(other_bot, "Code", None)
    assert (await server.tool(room_id=notes, thread_id="$notes"))["links"]


@pytest.mark.parametrize("encrypted_rooms", ["counterpart", "both"])
async def test_list_withholds_encrypted_counterpart(server: ThreadLinksMatrix, encrypted_rooms: str) -> None:
    """Even a currently joined audience that predates all evidence need not have the old keys."""
    work, notes = server.rooms
    await server.message(work, "$planning")
    await server.message(notes, "$notes")
    for half in server.fixture["manualHalves"]:
        await server.ingest(half)
    await server.message(notes, "$mention", f"https://matrix.to/#/{work}/$planning")
    await server.message(
        work,
        "$outgoing-reference",
        f"https://matrix.to/#/{notes}/$notes",
        **{"m.relates_to": {"rel_type": "m.thread", "event_id": "$planning"}},
    )
    await server.message(work, "$clear-reference", f"https://matrix.to/#/{work}/$planning")
    assert {row["thread_id"] for row in (await server.tool())["links"]} == {"$notes", "$mention", "$clear-reference"}

    server.rooms[work].encrypted = encrypted_rooms == "both"
    server.rooms[notes].encrypted = True
    listed = await server.tool()
    assert [row["thread_id"] for row in listed.get("links", [])] == (
        [] if encrypted_rooms == "both" else ["$clear-reference"]
    )
    targeted = await server.tool(room_id=notes, thread_id="$notes")
    assert not targeted.get("links")
    assert "$notes" not in json.dumps(targeted)


async def test_audience_history_reuses_only_successful_walks_in_one_snapshot(server: ThreadLinksMatrix) -> None:
    """Timestamp probes reuse the same profile chain, not a failed read or another call's proof."""
    room_id = server.context.room_id
    room = server.rooms[room_id]
    member_id = "@reader:example.org"
    room.add_member(member_id, "Reader", None)
    room.history_visibility = "joined"
    state = room_state_from_room(room)
    profile = next(event for event in state.events if event.get("state_key") == member_id)
    profile.update(origin_server_ts=200, unsigned={"replaces_state": "$join"})
    server.state_overrides[room_id] = state
    get_event = cast("AsyncMock", server.context.client.room_get_event)
    join = nio.RoomGetEventResponse.from_dict(
        {
            **profile,
            "event_id": "$join",
            "sender": member_id,
            "origin_server_ts": 100,
            "unsigned": {},
        },
    )
    assert isinstance(join, nio.RoomGetEventResponse)
    get_event.side_effect = [nio.RoomGetEventError("Unavailable", "M_NOT_FOUND"), join, join, join, join]

    access = LinkAccess(server.context)
    assert not await access.visible(room_id, 150)  # The unavailable predecessor cannot prove a join before 150.
    assert await access.visible(room_id, 160)
    assert await access.visible(room_id, 170)
    assert not await access.visible(room_id, 100)  # An equal timestamp is still insufficient.
    assert get_event.await_count == 2

    profile["unsigned"] = {"replaces_state": "$rejoined"}
    get_event.side_effect = [nio.RoomGetEventError("Unavailable", "M_NOT_FOUND")]
    assert not await LinkAccess(server.context).visible(room_id, 160)
    get_event.assert_awaited_with(room_id, "$rejoined")


@pytest.mark.parametrize("visibility", ["joined", "shared"])
@pytest.mark.parametrize("cutoff", [150, 200, 250])
async def test_unlink_only_mirrors_a_marker_visible_to_its_local_audience(
    server: ThreadLinksMatrix,
    visibility: str,
    cutoff: int,
) -> None:
    """A readable counterpart root does not prove its prior marker is readable there."""
    work, notes = server.rooms
    await server.message(work, "$planning")
    await server.message(notes, "$notes")
    server.events[notes, "$notes"]["origin_server_ts"] = 300
    for event in server.fixture["manualHalves"]:
        await server.ingest({**event, "origin_server_ts": 200})
    assert (await server.tool())["links"]

    # Matrix timestamps from different servers need not follow event arrival order.
    late = "@late:example.org"
    server.rooms[notes].history_visibility = visibility
    if visibility == "joined":
        server.rooms[notes].add_member(late, "Late", None)
    state = room_state_from_room(server.rooms[notes])
    if visibility == "joined":
        next(event for event in state.events if event.get("state_key") == late)["origin_server_ts"] = cutoff
    else:
        state.events.append(
            {
                "type": "m.room.history_visibility",
                "state_key": "",
                "origin_server_ts": cutoff,
                "content": {"history_visibility": "shared"},
            },
        )
    server.state_overrides[notes] = state
    result = await server.tool("unlink", room_id=notes, thread_id="$notes")
    assert result["status"] == "ok"
    assert result["changed"]
    assert {room for room, _, _ in server.attempts} == ({work, notes} if cutoff < 200 else {work})
    assert (await server.tool())["links"] == []


async def _check_encrypted_link_and_send_tools(
    client: MindRoomAsyncClient,
    wire_events: list[dict[str, Any]],
    send_attempts: list[str],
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
    assert len(send_attempts) == len(wire_events) == 2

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
    send_attempts: list[str] = []
    reject_marker = asyncio.Event()
    ciphertext_reads: list[str] = []

    @web.middleware
    async def routes(
        request: web.Request,
        handler: Callable[[web.Request], Awaitable[web.StreamResponse]],
    ) -> web.StreamResponse:
        if "/send/" in request.path:
            send_attempts.append(request.path)
        if "/event/" in request.path:
            return _link_point_read(request.path.rsplit("/", 1)[-1], wire_events, ciphertext_reads)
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
                    new=AsyncMock(side_effect=lambda *_: room_state_from_room(room)),
                ),
                tool_runtime_context(ctx),
            ):
                await _check_encrypted_link_and_send_tools(client, wire_events, send_attempts, reject_marker)
                await _check_conflicting_ciphertext(ctx, client, room, wire_events[-1]["event_id"])
                assert ciphertext_reads == [wire_events[-1]["event_id"]] * 2
                assert len(send_attempts) == len(wire_events) == 3
            assert any(PEER in share for share in shares)
            assert all(no_key not in share for share in shares)
        finally:
            await durable.close()
            await client.close()
    finally:
        await runner.cleanup()


def _link_point_read(
    event_id: str,
    wire_events: list[dict[str, Any]],
    ciphertext_reads: list[str],
) -> web.Response:
    for event in wire_events:
        if event["event_id"] == event_id:
            ciphertext_reads.append(event_id)
            return web.json_response(event)
    content: dict[str, Any] = {"msgtype": "m.text", "body": "Root"}
    if event_id == "$clear-edit":
        content["m.relates_to"] = {"rel_type": "m.replace", "event_id": wire_events[-1]["event_id"]}
    return web.json_response(
        {
            "type": "m.room.message",
            "event_id": event_id,
            "room_id": ROOM,
            "sender": PEER,
            "origin_server_ts": 1,
            "content": content,
        },
    )


async def _check_conflicting_ciphertext(
    context: ToolRuntimeContext,
    client: MindRoomAsyncClient,
    room: nio.MatrixRoom,
    encrypted_root: str,
) -> None:
    # The room looks clear, but both a direct point read and an edit's original are historical Megolm.
    room.encrypted = False
    client.encrypted_rooms.discard(ROOM)
    room.history_visibility = "joined"
    toolkit = ThreadLinksTools()
    with patch.object(client, "decrypt_event", wraps=client.decrypt_event) as decrypt:
        assert await LinkAccess(context).endpoint(ROOM, "$b") is not None
        for candidate in (encrypted_root, "$clear-edit"):
            denied = json.loads(await toolkit.thread_links("link", candidate))
            assert denied["status"] == "error"
            assert candidate not in json.dumps(denied)
        decrypt.assert_not_called()
