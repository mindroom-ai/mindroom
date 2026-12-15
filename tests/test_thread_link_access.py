"""Requester and audience policy for Matrix thread links."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, cast

import nio
import pytest

from mindroom.contacts.store import ContactParty, ContactRecord, ContactSide, update_contacts
from tests.matrix_state_helpers import room_state_from_room
from tests.support.thread_links import server as server  # noqa: PLC0414
from tests.test_matrix_agent_discovery import context as context  # noqa: PLC0414

if TYPE_CHECKING:
    from unittest.mock import AsyncMock

    from tests.support.thread_links import ThreadLinksMatrix

pytestmark = [pytest.mark.asyncio, pytest.mark.usefixtures("enforce_turn_authorization")]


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
        server.rooms[notes].users.pop(server.context.requester_id)
    elif denied == "wider-output":
        server.rooms[work].add_member("@not-in-notes:example.org", "Not in notes", None)
    elif denied in ("same-room-old", "local-audience-old"):
        late_user = server.context.requester_id if denied == "same-room-old" else "@late:example.org"
        if denied == "local-audience-old":
            for room in server.rooms.values():
                room.add_member(late_user, "Late in work only", None)
        state = room_state_from_room(server.rooms[work])
        member = next(event for event in state.events if event.get("state_key") == late_user)
        member["origin_server_ts"] = 1000
        state.events.append(
            {
                "type": "m.room.history_visibility",
                "state_key": "",
                "origin_server_ts": 0,
                "content": {"history_visibility": "joined"},
            },
        )
        cast("AsyncMock", server.context.client.room_get_state).side_effect = lambda room_id: (
            state if room_id == work else room_state_from_room(server.rooms[notes])
        )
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
        cast("AsyncMock", server.context.client.room_get_state).side_effect = lambda room_id: (
            state if room_id == notes else room_state_from_room(server.rooms[work])
        )
    else:
        cast("AsyncMock", server.context.client.room_get_state).return_value = nio.RoomGetStateError("Unknown")
        cast("AsyncMock", server.context.client.room_get_state).side_effect = None
    assert not (await server.tool()).get("links")
    rejected = await server.tool("link", room_id=notes, thread_id="$notes")
    assert rejected["status"] == "error"
    assert "$notes" not in json.dumps(rejected)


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


@pytest.mark.parametrize("join_ts", [150, 250])
async def test_unlink_only_mirrors_a_marker_visible_to_its_local_audience(
    server: ThreadLinksMatrix,
    join_ts: int,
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
    server.rooms[notes].add_member(late, "Late", None)
    server.rooms[notes].history_visibility = "joined"
    state = room_state_from_room(server.rooms[notes])
    next(event for event in state.events if event.get("state_key") == late)["origin_server_ts"] = join_ts
    cast("AsyncMock", server.context.client.room_get_state).side_effect = lambda room_id: (
        state if room_id == notes else room_state_from_room(server.rooms[work])
    )
    result = await server.tool("unlink", room_id=notes, thread_id="$notes")
    assert result["status"] == "ok"
    assert result["changed"]
    assert {room for room, _, _ in server.attempts} == ({work, notes} if join_ts == 150 else {work})
    assert (await server.tool())["links"] == []
