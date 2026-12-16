"""The agent tool pairs only local markers and returns only readable thread roots."""

from __future__ import annotations

import json
from dataclasses import replace
from typing import TYPE_CHECKING

import pytest

from mindroom.constants import ACTING_REQUESTER_KEY
from mindroom.contacts.store import ContactParty, ContactRecord, ContactSide, update_contacts
from mindroom.message_target import MessageTarget
from mindroom.tool_system.metadata import get_tool_by_name
from mindroom.tool_system.registry import builtin_tool_registry
from tests.matrix_state_helpers import room_state_from_room
from tests.support.thread_links import server as server  # noqa: PLC0414
from tests.test_matrix_agent_discovery import context as context  # noqa: PLC0414

if TYPE_CHECKING:
    from mindroom.tool_system.runtime_context import ToolRuntimeContext
    from tests.support.thread_links import ThreadLinksMatrix

pytestmark = [pytest.mark.asyncio, pytest.mark.usefixtures("enforce_turn_authorization")]


async def test_catalog_offers_action_scoped_thread_links(context: ToolRuntimeContext) -> None:
    """Register the tool with ordinary room-scoped approval."""
    registry = builtin_tool_registry()
    entry = registry.entries["thread_links"]
    assert entry.requires_room_context
    assert "thread_links" in (entry.action_scoped_grants or ())
    assert (toolkit := get_tool_by_name("thread_links", context.runtime_paths, worker_target=None, tools=registry))
    assert set(toolkit.functions) == {"thread_links"}


async def test_tool_writes_local_halves_once_and_can_unlink_either_way(server: ThreadLinksMatrix) -> None:
    """An incomplete write stays invisible and either endpoint can unlink a complete pair."""
    work, notes = server.rooms
    await server.message(work, "$planning")
    await server.message(notes, "$notes")
    await server.message(notes, "$reply", **{"m.relates_to": {"rel_type": "m.thread", "event_id": "$notes"}})
    target = {"room_id": notes, "thread_id": "$reply"}
    server.fail_room = notes
    assert (await server.tool("link", **target))["status"] == "error"
    assert (await server.tool())["links"] == []
    server.fail_room = None
    assert (await server.tool("link", **target))["changed"]
    assert not (await server.tool("link", **target))["changed"]
    first, second = [record[2] for record in server.attempts[-2:]]
    for half, wire in zip((first, second), server.fixture["manualHalves"], strict=True):
        assert {key: half[key] for key in wire["content"]} == {**wire["content"], "id": first["id"]}
    assert len(bytes.fromhex(first["id"])) == 32
    assert "$notes" not in json.dumps(first)
    assert "$planning" not in json.dumps(second)
    listing = await server.tool()
    assert listing["coverage"] == "partial"
    assert listing["links"] == [{"room_id": notes, "thread_id": "$notes"}]
    server.context = replace(server.context, target=MessageTarget.resolve(notes, "$notes", None))
    assert (await server.tool())["links"] == [{"room_id": work, "thread_id": "$planning"}]
    assert not (await server.tool("link", room_id=work, thread_id="$planning"))["changed"]
    assert (await server.tool("unlink", room_id=work, thread_id="$planning"))["changed"]
    assert (await server.tool())["links"] == []
    assert not (await server.tool("unlink", room_id=work, thread_id="$planning"))["changed"]


@pytest.mark.parametrize(
    "damage",
    ["none", "wrong-sender", "redacted", "foreign-selector", "acting-requester", "unlinked"],
)
async def test_fixture_pairing_ignores_message_bodies_and_incomplete_markers(
    server: ThreadLinksMatrix,
    damage: str,
) -> None:
    """Only valid, complete, uncanceled pairs are visible."""
    work, notes = server.rooms
    await server.message(work, "$planning", f"See https://matrix.to/#/{notes}/$notes")
    await server.message(notes, "$notes", f"See https://matrix.to/#/{work}/$planning")
    assert (await server.tool())["links"] == []
    first, other = server.fixture["manualHalves"]
    await server.ingest(first)
    assert (await server.tool())["links"] == []
    if damage == "wrong-sender":
        other["sender"] = "@another:example.org"
    elif damage == "redacted":
        other["unsigned"] = {"redacted_because": {}}
    elif damage == "foreign-selector":
        other["content"]["room_id"] = work
    elif damage == "acting-requester":
        other["content"][ACTING_REQUESTER_KEY] = server.context.requester_id
    await server.ingest(other)
    if damage == "unlinked":
        # The newer page can omit the tombstone; local relation reads must still check it.
        unlink = server.fixture["unlink"]
        server.hidden_history_events.add(unlink["event_id"])
        await server.ingest(unlink)
    assert (await server.tool())["links"] == ([{"room_id": notes, "thread_id": "$notes"}] if damage == "none" else [])


@pytest.mark.parametrize(
    "denial",
    ["requester-left", "new-reader", "old-root", "old-marker", "encrypted", "unknown", "contact"],
)
async def test_cross_room_list_withholds_inaccessible_links(server: ThreadLinksMatrix, denial: str) -> None:
    """Neither roots nor old markers can be disclosed by a targeted or broad list."""
    work, notes = server.rooms
    await server.message(work, "$planning")
    await server.message(notes, "$notes")
    for event in server.fixture["manualHalves"]:
        await server.ingest(event)
    target = {"room_id": notes, "thread_id": "$notes"}
    assert (await server.tool(**target))["links"]
    state = room_state_from_room(server.rooms[notes])
    server.state_overrides[notes] = state
    if denial == "requester-left":
        state.events = [event for event in state.events if event.get("state_key") != server.context.requester_id]
    elif denial == "new-reader":
        server.rooms[work].add_member("@actual_code:localhost", "Code", None)
    elif denial in ("old-root", "old-marker"):
        state.events.append(
            {
                "type": "m.room.history_visibility",
                "state_key": "",
                "origin_server_ts": 5,
                "content": {"history_visibility": "joined"},
            },
        )
        member = next(event for event in state.events if event.get("state_key") == "@actual_general:localhost")
        member["origin_server_ts"] = 150
        if denial == "old-marker":
            server.events[notes, "$notes"]["origin_server_ts"] = 200
    elif denial == "encrypted":
        state.events.append(
            {"type": "m.room.encryption", "state_key": "", "content": {"algorithm": "m.megolm.v1.aes-sha2"}},
        )
    elif denial == "unknown":
        state.events = []
    else:
        record = ContactRecord(
            id="example-contact",
            status="active",
            reason="Example",
            room_id=notes,
            requester=ContactParty(kind="remote_agent", id="@remote:example.org", owner=None),
            target=ContactParty(
                kind="person",
                id=server.context.requester_id,
                owner=server.context.requester_id,
            ),
            requester_side=ContactSide(),
            target_side=ContactSide(),
            origin_room_id=None,
            origin_thread_id=None,
        )
        update_contacts(server.context.runtime_paths, lambda book: book.contacts.append(record))
    assert not (await server.tool()).get("links")
    targeted = await server.tool(**target)
    assert not targeted.get("links")
    assert "$notes" not in json.dumps(targeted)


async def test_unlink_does_not_mirror_a_marker_hidden_from_its_local_audience(server: ThreadLinksMatrix) -> None:
    """A visible root does not make a prior marker visible to a later member."""
    work, notes = server.rooms
    await server.message(work, "$planning")
    await server.message(notes, "$notes")
    for half in server.fixture["manualHalves"]:
        await server.ingest({**half, "origin_server_ts": 200})
    late = "@late:example.org"
    server.rooms[notes].add_member(late, "Late", None)
    server.rooms[notes].history_visibility = "joined"
    state = room_state_from_room(server.rooms[notes])
    next(event for event in state.events if event.get("state_key") == late)["origin_server_ts"] = 250
    server.state_overrides[notes] = state
    server.events[notes, "$notes"]["origin_server_ts"] = 300
    assert (await server.tool("unlink", room_id=notes, thread_id="$notes"))["changed"]
    assert [room for room, _, _ in server.attempts] == [work]
    assert (await server.tool())["links"] == []


async def test_truncated_marker_relations_do_not_prove_an_active_pair(server: ThreadLinksMatrix) -> None:
    """Fail closed when the capped local snapshot cannot establish absence of a tombstone."""
    work, notes = server.rooms
    await server.message(work, "$planning")
    await server.message(notes, "$notes")
    first, second = server.fixture["manualHalves"]
    await server.ingest(server.fixture["unlink"])
    await server.ingest(first)
    await server.ingest(second)
    # A relation page cannot be treated as complete even if it includes both link halves.
    for index in range(99):
        await server.ingest({**second, "event_id": f"$extra-{index}"})
    target = {"room_id": notes, "thread_id": "$notes"}
    assert (await server.tool(**target))["links"] == []
    assert (await server.tool("link", **target))["status"] == "error"
    assert server.attempts == []


async def test_room_batches_scan_only_markers_and_targeted_list_can_skip_discovery(server: ThreadLinksMatrix) -> None:
    """Bound broad discovery while allowing a direct check of a known endpoint."""
    work, notes = server.rooms
    await server.message(work, "$planning")
    await server.message(notes, "$notes")
    for i in range(8):
        server.add_room(f"!before-notes-{i}:example.org")
    for half in server.fixture["manualHalves"]:
        await server.ingest(half)
    page = await server.tool()
    assert page["links"] == []
    assert page["next_room_page"] == 1
    expected = [{"room_id": notes, "thread_id": "$notes"}]
    assert (await server.tool(room_page=1))["links"] == expected
    assert (await server.tool(room_id=notes, thread_id="$notes"))["links"] == expected


@pytest.mark.parametrize("with_link", [False, True])
async def test_inaccessible_lazy_rooms_do_not_affect_discovery_pages(
    server: ThreadLinksMatrix,
    with_link: bool,
) -> None:
    """Neither page hints nor link results depend on which inaccessible rooms the bot has joined."""
    work, notes = server.rooms
    for room_id in (work, notes):
        server.rooms[room_id].add_member("@reader:example.org", "Reader", None)
    await server.message(work, "$planning")
    await server.message(notes, "$notes")
    if with_link:
        for half in server.fixture["manualHalves"]:
            await server.ingest(half)
    expected = await server.tool()
    assert expected["next_room_page"] is None
    assert expected["links"] == ([{"room_id": notes, "thread_id": "$notes"}] if with_link else [])
    # Some rooms exclude the requester; the others still exclude another member of the output audience.
    for i in range(9):
        room = server.add_room(f"!hidden-{i}:example.org")
        room.members_synced = False
        if i % 2 == 0:
            room.users.pop(server.context.requester_id)
    assert await server.tool() == expected


@pytest.mark.parametrize("joined", [True, False])
async def test_cross_room_discovery_checks_live_audience_with_lazy_membership(
    server: ThreadLinksMatrix,
    joined: bool,
) -> None:
    """An audience member missing from Sliding Sync may still be joined at the server."""
    work, notes = server.rooms
    reader = "@reader:example.org"
    server.rooms[work].add_member(reader, "Reader", None)
    counterpart = server.rooms[notes]
    if joined:
        counterpart.add_member(reader, "Reader", None)
    server.state_overrides[notes] = room_state_from_room(counterpart)
    counterpart.members_synced = False
    counterpart.users.pop(reader, None)
    await server.message(work, "$planning")
    await server.message(notes, "$notes")
    for half in server.fixture["manualHalves"]:
        await server.ingest(half)
    expected = [{"room_id": notes, "thread_id": "$notes"}] if joined else []
    targeted = await server.tool(room_id=notes, thread_id="$notes")
    assert targeted.get("links", []) == expected
    assert (await server.tool())["links"] == expected
