"""The agent tool pairs only local markers and returns only readable thread roots."""

from __future__ import annotations

import json
from dataclasses import replace
from typing import TYPE_CHECKING, cast

import pytest

from mindroom.constants import ACTING_REQUESTER_KEY
from mindroom.contacts.store import ContactParty, ContactRecord, ContactSide, update_contacts
from mindroom.matrix.thread_links import parse_link_marker
from mindroom.matrix_content_keys import SUPPRESS_PUSH_KEY
from mindroom.message_target import MessageTarget
from mindroom.tool_system.metadata import get_tool_by_name
from mindroom.tool_system.registry import builtin_tool_registry
from tests.matrix_state_helpers import room_state_from_room
from tests.support.thread_links import encrypted_server as encrypted_server  # noqa: PLC0414
from tests.support.thread_links import server as server  # noqa: PLC0414
from tests.test_matrix_agent_discovery import context as context  # noqa: PLC0414

if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from unittest.mock import AsyncMock, Mock

    import nio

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


@pytest.mark.parametrize("audience", ["matching", "different-members", "world-readable"])
async def test_tool_writes_local_halves_once_and_can_unlink_either_way(
    server: ThreadLinksMatrix,
    audience: str,
) -> None:
    """An incomplete write stays invisible and a complete pair works regardless of the audiences."""
    work, notes = server.rooms
    if audience != "matching":
        server.add_distinct_members()
    if audience == "world-readable":
        server.rooms[work].history_visibility = "world_readable"
    await server.message(work, "$planning")
    await server.message(notes, "$notes")
    await server.message(notes, "$reply", **{"m.relates_to": {"rel_type": "m.thread", "event_id": "$notes"}})
    target = {"room_id": notes, "thread_id": "$reply"}
    server.fail_room = notes
    assert (await server.tool("link", **target))["status"] == "error"
    assert [room for room, _, _ in server.attempts] == [work, notes]
    assert (await server.tool())["links"] == []
    server.fail_room = None
    assert (await server.tool("link", **target))["changed"]
    assert not (await server.tool("link", **target))["changed"]
    first, second = [record[2] for record in server.attempts[-2:]]
    for half, wire in zip((first, second), server.fixture["manualHalves"], strict=True):
        assert half == {**wire["content"], "id": first["id"], SUPPRESS_PUSH_KEY: True}
    assert len(bytes.fromhex(first["id"])) == 32
    assert await server.tool() == {
        "tool": "thread_links",
        "status": "ok",
        "action": "list",
        "links": [{"room_id": notes, "thread_id": "$notes"}],
    }
    assert (await server.tool(**target))["links"] == [{"room_id": notes, "thread_id": "$notes"}]
    server.context = replace(server.context, target=MessageTarget.resolve(notes, "$notes", None))
    assert (await server.tool())["links"] == [{"room_id": work, "thread_id": "$planning"}]
    assert not (await server.tool("link", room_id=work, thread_id="$planning"))["changed"]
    assert (await server.tool("unlink", room_id=work, thread_id="$planning"))["changed"]
    for room, marker_type, content in server.attempts[-2:]:
        assert marker_type == server.fixture["unlink"]["type"]
        assert content == {
            **server.fixture["unlink"]["content"],
            "id": first["id"],
            "m.relates_to": {"rel_type": "m.reference", "event_id": "$notes" if room == notes else "$planning"},
            SUPPRESS_PUSH_KEY: True,
        }
    assert (await server.tool())["links"] == []
    assert not (await server.tool("unlink", room_id=work, thread_id="$planning"))["changed"]
    server.context = replace(server.context, target=MessageTarget.resolve(work, "$planning", None))
    assert (await server.tool())["links"] == []


async def test_links_room_v3_event_ids(server: ThreadLinksMatrix) -> None:
    """Write and discover a link to an event ID using standard base64."""
    work, notes = server.rooms
    root = "$xFy2y5EqWpXSNf2FeT5li/ly9S4HIpxM9ZEPdB+3mYU"
    await server.message(work, "$planning")
    await server.message(notes, root)
    assert (await server.tool("link", room_id=notes, thread_id=root))["changed"]
    assert (await server.tool())["links"] == [{"room_id": notes, "thread_id": root}]


async def test_list_reads_only_nominated_peers_including_same_room(server: ThreadLinksMatrix) -> None:
    """List direct peers once in sorted order, regardless of other joined rooms."""
    work, notes = server.rooms
    for i in range(9):
        server.add_room(f"!before-notes-{i}:example.org").members_synced = False
    await server.message(work, "$planning")
    await server.message(work, "$same-room")
    await server.message(notes, "$notes")
    assert (await server.tool("link", thread_id="$same-room"))["changed"]
    first, second = server.fixture["manualHalves"]
    for half in (first, second, {**first, "event_id": "$duplicate-half"}):
        await server.ingest(half)
    relations = cast("Mock", server.context.client.room_get_event_relations)
    relations.reset_mock()
    reads = cast("AsyncMock", server.context.client.room_get_state)
    reads.reset_mock()
    assert (await server.tool())["links"] == [
        {"room_id": notes, "thread_id": "$notes"},
        {"room_id": work, "thread_id": "$same-room"},
    ]
    assert sorted(call.args for call in relations.call_args_list) == [
        (notes, "$notes"),
        (work, "$planning"),
        (work, "$same-room"),
    ]
    assert {call.args[0] for call in reads.call_args_list} == {work, notes}
    cast("AsyncMock", server.context.client.room_messages).assert_not_called()


def _join_at(server: ThreadLinksMatrix, room_id: str, timestamp: int) -> None:
    server.rooms[room_id].history_visibility = "joined"
    state = room_state_from_room(server.rooms[room_id])
    next(event for event in state.events if event.get("state_key") == server.context.requester_id)[
        "origin_server_ts"
    ] = timestamp
    server.state_overrides[room_id] = state


@pytest.mark.parametrize("visible", [True, False], ids=["visible", "invisible"])
@pytest.mark.parametrize("side", ["focus", "peer"])
async def test_unlink_cancels_by_id_even_from_another_sender(
    server: ThreadLinksMatrix,
    visible: bool,
    side: str,
) -> None:
    """Either tombstone cancels the pair, and a focus tombstone prevents looking up the peer."""
    work, notes = server.rooms
    room = work if side == "focus" else notes
    _join_at(server, room, 50)
    await server.message(work, "$planning")
    await server.message(notes, "$notes")
    first, second = server.fixture["manualHalves"]
    await server.ingest(first)
    await server.ingest(second)
    assert (await server.tool())["links"]
    unlink = server.fixture["unlink"]
    await server.ingest(
        {
            **unlink,
            "room_id": room,
            "origin_server_ts": 200 if visible else 20,
            "content": {
                **unlink["content"],
                "m.relates_to": (first if side == "focus" else second)["content"]["m.relates_to"],
            },
        },
    )
    relations = cast("Mock", server.context.client.room_get_event_relations)
    relations.reset_mock()
    assert (await server.tool())["links"] == []
    expected = [(work, "$planning")] if side == "focus" else [(work, "$planning"), (notes, "$notes")]
    assert [call.args for call in relations.call_args_list] == expected
    assert (await server.tool(room_id=notes, thread_id="$notes"))["links"] == []


@pytest.mark.parametrize("stamped", [False, True])
async def test_fixture_requires_both_unredacted_halves(server: ThreadLinksMatrix, stamped: bool) -> None:
    """Accept the delivery stamps, but not pasted URLs, a lone half, or a redacted marker."""
    work, notes = server.rooms
    await server.message(work, "$planning", f"See https://matrix.to/#/{notes}/$notes")
    await server.message(notes, "$notes", f"See https://matrix.to/#/{work}/$planning")
    assert (await server.tool())["links"] == []
    first, other = server.fixture["manualHalves"]
    if stamped:
        first = server.fixture["restrictionStamp"]
        other["content"]["id"] = first["content"]["id"]
    await server.ingest(first)
    assert (await server.tool())["links"] == []
    await server.ingest(other)
    assert (await server.tool())["links"] == [{"room_id": notes, "thread_id": "$notes"}]
    server.events[notes, other["event_id"]]["unsigned"] = {
        "redacted_because": {"sender": other["sender"], "content": {}},
    }
    assert (await server.tool())["links"] == []


@pytest.mark.parametrize("case", ["senderMismatch", "wrongPeer", "conflictingPeers", "invisibleConflict"])
async def test_fixture_unpaired_markers_are_not_links(server: ThreadLinksMatrix, case: str) -> None:
    """Even an invisible conflicting declaration invalidates its sender's otherwise reciprocal pair."""
    work, notes = server.rooms
    await server.message(work, "$planning")
    await server.message(notes, "$notes")
    if case == "invisibleConflict":
        _join_at(server, work, 50)
        markers = server.fixture["unpaired"]["conflictingPeers"]
        markers[1]["origin_server_ts"] = 20
    else:
        markers = server.fixture["unpaired"][case]
    for event in markers:
        assert parse_link_marker(event["content"]) is not None
        await server.ingest(event)
    assert (await server.tool())["links"] == []
    assert (await server.tool(room_id=notes, thread_id="$notes"))["links"] == []


@pytest.mark.parametrize("case", ["legacyV1", "unlinkWithPeer", "linkMissingPeer", "extraKey"])
async def test_rejects_invalid_fixture_wire_content(server: ThreadLinksMatrix, case: str) -> None:
    """Reject old versions and wire shapes with missing or unexpected selectors or keys."""
    assert parse_link_marker(server.fixture["rejected"][case]["content"]) is None


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("v", 2.0),
        ("v", "2"),
        ("v", True),
        ("peer_room_id", "#notes:example.org"),
        ("peer_thread_id", "notes"),
        ("id", "A" * 64),
        ("id", "a" * 63),
        (ACTING_REQUESTER_KEY, "@casey:example.org"),
    ],
)
async def test_rejects_invalid_link_fields(server: ThreadLinksMatrix, key: str, value: object) -> None:
    """Validate the exact version, concrete selectors, opaque ID, and delivery stamp allowlist."""
    valid = server.fixture["manualHalves"][0]["content"]
    assert parse_link_marker({**valid, key: value}) is None


async def test_ignores_self_link_markers(server: ThreadLinksMatrix) -> None:
    """A self-link is not a valid declaration and cannot interfere with a genuine pair."""
    work, notes = server.rooms
    await server.message(work, "$planning")
    await server.message(notes, "$notes")
    self_link = server.fixture["rejected"]["selfLink"]
    await server.ingest(self_link)
    for half in server.fixture["manualHalves"]:
        await server.ingest({**half, "content": {**half["content"], "id": self_link["content"]["id"]}})
    assert (await server.tool())["links"] == [{"room_id": notes, "thread_id": "$notes"}]


@pytest.mark.parametrize(
    "denial",
    ["requester-left", "agent-left", "old-root", "old-marker", "unknown", "contact"],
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
    if denial in ("requester-left", "agent-left"):
        user_id = server.context.requester_id if denial == "requester-left" else server.context.client.user_id
        state.events = [event for event in state.events if event.get("state_key") != user_id]
    elif denial in ("old-root", "old-marker"):
        _join_at(server, notes, 150)
        if denial == "old-marker":
            server.events[notes, "$notes"]["origin_server_ts"] = 200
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
    if denial == "old-marker":
        assert targeted["status"] == "ok"
        assert targeted["links"] == []
    else:
        assert targeted["status"] == "error"
        assert targeted["message"] == "No accessible current thread or distinct counterpart."
        assert (await server.tool("link", **target))["status"] == "error"
    assert not (await server.tool("unlink", **target)).get("changed")
    assert server.attempts == []
    assert "$notes" not in json.dumps(targeted)


@pytest.mark.parametrize("pair", ["same-room", "mixed", "both-encrypted"])
async def test_link_list_unlink_encrypted_threads(encrypted_server: ThreadLinksMatrix, pair: str) -> None:
    """List and remove reciprocal pairs written with real Megolm on either side."""
    server = encrypted_server
    work, notes = server.rooms
    dest = work if pair == "same-room" else notes
    server.encrypt_room(work)
    if pair == "both-encrypted":
        server.encrypt_room(notes)
        server.decrypt_relations = True
    await server.message(work, "$planning")
    await server.message(dest, "$notes")
    await server.message(dest, "$reply", **{"m.relates_to": {"rel_type": "m.thread", "event_id": "$notes"}})
    await server.message(dest, "$legacy-reply", **{"m.relates_to": {"m.in_reply_to": {"event_id": "$notes"}}})
    target = {"room_id": dest, "thread_id": "$legacy-reply" if pair == "same-room" else "$reply"}
    result = await server.tool("link", **target)
    assert result.get("changed"), result
    room, kind, wire = server.attempts[0]
    assert (room, kind) == (work, "m.room.encrypted")
    assert wire["ciphertext"]
    assert wire[SUPPRESS_PUSH_KEY] is True
    assert wire["m.relates_to"] == {"rel_type": "m.reference", "event_id": "$planning"}
    assert not {"id", "op", "peer_room_id", "peer_thread_id"} & wire.keys()
    assert server.attempts[1][1] == (server.fixture["unlink"]["type"] if pair == "mixed" else kind)
    assert (await server.tool())["links"] == [{"room_id": dest, "thread_id": "$notes"}]
    server.context = replace(server.context, target=MessageTarget.resolve(dest, "$notes", None))
    assert (await server.tool())["links"] == [{"room_id": work, "thread_id": "$planning"}]
    assert (await server.tool("unlink", room_id=work, thread_id="$planning"))["changed"]
    assert (await server.tool())["links"] == []


@pytest.mark.parametrize("noise_count", [110, 300])
async def test_encrypted_links_scan_a_bounded_window_of_references(
    encrypted_server: ThreadLinksMatrix,
    noise_count: int,
) -> None:
    """Other encrypted references use scan space, not marker capacity."""
    server = encrypted_server
    work, notes = server.rooms
    server.encrypt_room(work)
    await server.message(work, "$planning")
    await server.message(notes, "$notes")
    target = {"room_id": notes, "thread_id": "$notes"}
    assert (await server.tool("link", **target))["changed"]
    for index in range(noise_count):
        if index % 90 == 0:
            server.encrypt_room(work)
        await server.message(
            work,
            f"$scheduled-{index}",
            **{
                "m.relates_to": {
                    "rel_type": "m.reference",
                    "event_id": "$planning",
                },
            },
        )
    result = await server.tool()
    assert result.get("links") == ([target] if noise_count < 300 else []), result
    assert (await server.tool("unlink", **target))["changed"] == (noise_count < 300)
    assert (await server.tool("link", **target))["changed"]
    assert (await server.tool())["links"] == [target]


async def test_encrypted_links_still_limit_marker_capacity(encrypted_server: ThreadLinksMatrix) -> None:
    """A readable snapshot with 100 actual markers is full, not unverifiable."""
    server = encrypted_server
    work, notes = server.rooms
    server.encrypt_room(work)
    await server.message(work, "$planning")
    await server.message(notes, "$notes")
    marker = server.fixture["unlink"]
    marker["content"]["m.relates_to"]["event_id"] = "$planning"
    for index in range(100):
        if index == 90:
            server.encrypt_room(work)
        await server.ingest(server.encrypted_event({**marker, "room_id": work, "event_id": f"$unlink-{index}"}))
    assert (await server.tool())["links"] == []
    result = await server.tool("link", room_id=notes, thread_id="$notes")
    assert result["message"] == "A thread has reached its link marker limit."
    assert server.attempts == []


@pytest.mark.parametrize("wire_relation", [None, {"rel_type": "m.thread", "event_id": "$notes"}])
async def test_encrypted_root_cannot_disagree_with_its_wire_relation(
    encrypted_server: ThreadLinksMatrix,
    wire_relation: dict[str, str] | None,
) -> None:
    """An empty inner relation is not evidence of a root if the envelope disagrees."""
    server = encrypted_server
    work, notes = server.rooms
    server.encrypt_room(notes)
    await server.message(work, "$planning")
    await server.message(notes, "$notes")
    await server.message(notes, "$reply", **{"m.relates_to": {}})
    content = server.events[notes, "$reply"]["content"]
    if wire_relation is None:
        del content["m.relates_to"]
    else:
        content["m.relates_to"] = wire_relation
    assert (await server.tool("link", room_id=notes, thread_id="$reply"))["status"] == "error"
    assert server.attempts == []


async def test_encrypted_room_skips_undecryptable_markers_and_roots(encrypted_server: ThreadLinksMatrix) -> None:
    """An unreadable marker cannot prove a pair or hide an older plaintext pair."""
    server = encrypted_server
    work, notes = server.rooms
    server.encrypt_room(work)
    await server.message(work, "$planning")
    await server.message(notes, "$notes")
    local, peer = server.fixture["manualHalves"]
    await server.ingest(server.encrypted_event(local, with_key=False))
    await server.ingest(peer)
    assert (await server.tool())["links"] == []
    for event_id, invalid in (("$redacted", {"redacted_because": {}}), ("$state", {"state_key": ""})):
        await server.ingest({**server.encrypted_event({**local, "event_id": event_id}), **invalid})
    assert (await server.tool())["links"] == []
    await server.ingest({**local, "event_id": "$legacy-half"})
    assert (await server.tool())["links"] == [{"room_id": notes, "thread_id": "$notes"}]
    root = {
        **server.events[work, "$planning"],
        "type": "m.room.message",
        "content": {"msgtype": "m.text", "body": "root"},
    }
    await server.ingest(server.encrypted_event(root, with_key=False))
    assert (await server.tool())["status"] == "error"


@pytest.mark.parametrize("state", ["unknown", "stale-clear-cache", "stale-counterpart"])
async def test_never_writes_plaintext_to_unverified_room(encrypted_server: ThreadLinksMatrix, state: str) -> None:
    """Fresh encryption evidence must not be overridden by a stale clear nio room."""
    server = encrypted_server
    work, notes = server.rooms
    dest = notes if state == "stale-counterpart" else work
    server.encrypt_room(dest)
    await server.message(work, "$planning")
    await server.message(dest, "$notes")
    snapshot = room_state_from_room(server.rooms[dest])
    server.state_overrides[dest] = snapshot
    server.rooms[dest].encrypted = False
    server.context.client.encrypted_rooms.clear()
    if state == "unknown":
        snapshot.events = []
    assert (await server.tool("link", room_id=dest, thread_id="$notes"))["status"] == "error"
    assert server.attempts == []


@pytest.mark.parametrize("peer_full", [False, True], ids=["has-space", "at-limit"])
async def test_unlink_mirrors_when_peer_has_space_even_if_a_later_member_cannot_see_its_marker(
    server: ThreadLinksMatrix,
    peer_full: bool,
) -> None:
    """Only capacity, not a late joiner, can prevent mirroring a readable link."""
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
    if peer_full:
        marker = server.fixture["manualHalves"][1]
        for i in range(98):
            await server.ingest({**marker, "event_id": f"$malformed-{i}", "content": {**marker["content"], "v": 0}})
    assert (await server.tool("unlink", room_id=notes, thread_id="$notes"))["changed"]
    assert [room for room, _, _ in server.attempts] == ([work] if peer_full else [work, notes])
    assert (await server.tool())["links"] == []


@pytest.mark.parametrize("side", ["focus", "peer"])
@pytest.mark.parametrize("failure", ["at-limit", "timeout"])
async def test_unverified_relations_fail_closed(server: ThreadLinksMatrix, side: str, failure: str) -> None:
    """Omit an unverified peer in discovery, but error when it was explicitly selected."""
    work, notes = server.rooms
    await server.message(work, "$planning")
    await server.message(work, "$same-room")
    await server.message(notes, "$notes")
    assert (await server.tool("link", thread_id="$same-room"))["changed"]
    first, second = server.fixture["manualHalves"]
    await server.ingest(first)
    await server.ingest(second)
    expected = [{"room_id": work, "thread_id": "$same-room"}]
    assert (await server.tool())["links"] == [{"room_id": notes, "thread_id": "$notes"}, *expected]
    room_id, event_id = (work, "$planning") if side == "focus" else (notes, "$notes")
    if failure == "at-limit":
        marker, count = (first, 98) if side == "focus" else (second, 99)
        for index in range(count):
            await server.ingest({**marker, "event_id": f"$extra-{index}"})
    else:

        async def relations(room: str, root: str, **kwargs: object) -> AsyncIterator[nio.Event]:
            if (room, root) == (room_id, event_id):
                raise TimeoutError
            async for event in server.relations(room, root, **kwargs):
                yield event

        cast("Mock", server.context.client.room_get_event_relations).side_effect = relations
    result = await server.tool()
    if side == "focus":
        assert result["status"] == "error"
        assert result["message"] == "Could not verify this thread's link records."
        assert "links" not in result
    else:
        assert result["status"] == "ok"
        assert result["links"] == expected
    targeted = await server.tool(room_id=notes, thread_id="$notes")
    assert targeted == {
        "tool": "thread_links",
        "status": "error",
        "action": "list",
        "message": (
            "Could not verify this thread's link records."
            if side == "focus"
            else "Could not verify the counterpart's link records."
        ),
    }
    assert (await server.tool("link", room_id=notes, thread_id="$notes"))["status"] == "error"
    assert len(server.attempts) == 2


async def test_link_writes_reserve_unlinks_within_raw_relation_limit(server: ThreadLinksMatrix) -> None:
    """Malformed relations still consume raw slots; each outstanding ID reserves a tombstone."""
    work, _ = server.rooms
    for root in ("$planning", "$first", "$second", "$third"):
        await server.message(work, root)
    marker = server.fixture["manualHalves"][0]
    for i in range(95):
        await server.ingest({**marker, "event_id": f"$malformed-{i}", "content": {**marker["content"], "v": 0}})
    for root in ("$first", "$second"):
        assert (await server.tool("link", thread_id=root))["changed"]
    assert (await server.tool("link", thread_id="$third"))["status"] == "error"
    assert len(server.attempts) == 4
    assert not (await server.tool("link", thread_id="$first"))["changed"]
    for root in ("$first", "$second"):
        assert (await server.tool("unlink", thread_id=root))["changed"]
    assert not (await server.tool("unlink", thread_id="$second"))["changed"]  # Exactly 99, still complete.


async def test_same_room_link_ignores_a_late_joiners_history(server: ThreadLinksMatrix) -> None:
    """A join cutoff for someone other than the requester does not hide a root or marker."""
    work, _ = server.rooms
    await server.message(work, "$planning")
    await server.message(work, "$same-room")
    late = "@late:example.org"
    server.rooms[work].add_member(late, "Late", None)
    _join_at(server, work, 50)
    next(event for event in server.state_overrides[work].events if event.get("state_key") == late)[
        "origin_server_ts"
    ] = 200
    assert (await server.tool("link", thread_id="$same-room"))["changed"]
    assert (await server.tool())["links"] == [{"room_id": work, "thread_id": "$same-room"}]
    assert (await server.tool("unlink", thread_id="$same-room"))["changed"]
    assert (await server.tool())["links"] == []
