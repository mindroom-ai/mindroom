"""Linked threads use the registered tool and actual Matrix send operations."""

from __future__ import annotations

import json
from dataclasses import replace
from typing import TYPE_CHECKING, cast

import nio
import pytest

from mindroom.contacts.store import ContactParty, ContactRecord, ContactSide, update_contacts
from mindroom.matrix_content_keys import SUPPRESS_PUSH_KEY
from mindroom.message_target import MessageTarget
from mindroom.tool_system.metadata import get_tool_by_name
from mindroom.tool_system.registry import builtin_tool_registry
from tests.matrix_state_helpers import room_state_from_room
from tests.support.thread_links import server as server  # noqa: PLC0414
from tests.test_matrix_agent_discovery import context as context  # noqa: PLC0414

if TYPE_CHECKING:
    from unittest.mock import AsyncMock

    from mindroom.tool_system.runtime_context import ToolRuntimeContext
    from tests.support.thread_links import ThreadLinksMatrix

pytestmark = [pytest.mark.asyncio, pytest.mark.usefixtures("enforce_turn_authorization")]


async def test_catalog_offers_action_scoped_thread_links(context: ToolRuntimeContext) -> None:
    """The tool runs under normal room-scoped approval, not a standalone action."""
    registry = builtin_tool_registry()
    assert "thread_links" in registry
    entry = registry.entries["thread_links"]
    assert entry.requires_room_context
    assert "thread_links" in (entry.action_scoped_grants or ())
    assert (toolkit := get_tool_by_name("thread_links", context.runtime_paths, worker_target=None, tools=registry))
    assert set(toolkit.functions) == {"thread_links"}


async def test_manual_pairing_writes_two_local_halves_and_no_duplicate(server: ThreadLinksMatrix) -> None:
    """Each side can read and remove the link; partial linking remains invisible."""
    work, notes = server.rooms
    await server.message(work, "$planning")
    await server.message(notes, "$notes")
    target = {"room_id": notes, "thread_id": "$notes"}
    server.fail_room = notes
    assert (await server.tool("link", **target))["status"] == "error"
    assert (await server.tool())["links"] == []
    server.fail_room = None
    assert (await server.tool("link", **target))["changed"]
    assert (await server.tool("link", **target))["changed"] is False
    first, second = [record[2] for record in server.attempts[-2:]]
    assert first["id"] == second["id"]
    assert len(bytes.fromhex(first["id"])) == 32
    assert first[SUPPRESS_PUSH_KEY]
    assert second[SUPPRESS_PUSH_KEY]
    assert first["m.relates_to"] == {"rel_type": "m.reference", "event_id": "$planning"}
    assert second["m.relates_to"] == {"rel_type": "m.reference", "event_id": "$notes"}
    assert "$notes" not in json.dumps(first)
    assert "$planning" not in json.dumps(second)
    listing = await server.tool()
    assert listing["coverage"] == "partial"
    assert listing["links"] == [
        {
            "room_id": notes,
            "thread_id": "$notes",
            "evidence": [
                {
                    "kind": "manual",
                    "direction": "both",
                    "here_event_id": "$planning",
                    "there_event_id": "$notes",
                },
            ],
        },
    ]
    # A separate device/author may have linked the same endpoints with a second random ID.
    for event in server.fixture["manualHalves"]:
        await server.ingest(event)
    server.context = replace(
        server.context,
        target=MessageTarget.resolve(room_id=notes, thread_id="$notes", reply_to_event_id=None),
    )
    server.fail_room = work
    assert (await server.tool("unlink", room_id=work, thread_id="$planning"))["changed"]
    assert (await server.tool())["links"] == []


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
    elif denied == "encrypted-state":
        state = room_state_from_room(server.rooms[notes])
        encryption = {"algorithm": "m.megolm.v1.aes-sha2"}
        state.events.append({"type": "m.room.encryption", "state_key": "", "content": encryption})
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


@pytest.mark.parametrize("late_requester", [False, True])
@pytest.mark.parametrize("late_in_source", [False, True])
async def test_encrypted_shared_history_does_not_authorize_pre_join_links(
    server: ThreadLinksMatrix,
    *,
    late_requester: bool,
    late_in_source: bool,
) -> None:
    """Even when the bot can read both halves, a late join does not establish key access."""
    work, notes = server.rooms
    for room in server.rooms.values():
        room.encrypted = True
    await server.message(work, "$planning")
    await server.message(notes, "$notes")
    for half in server.fixture["manualHalves"]:
        await server.ingest(half)
    assert (await server.tool())["links"]

    late_user = server.context.requester_id if late_requester else "@late:example.org"
    if not late_requester:
        for room in server.rooms.values():
            room.add_member(late_user, "Participant", None)
    late_room = work if late_in_source else notes

    def room_state(room_id: str) -> nio.RoomGetStateResponse:
        state = room_state_from_room(server.rooms[room_id])
        if room_id == late_room:
            membership = next(event for event in state.events if event.get("state_key") == late_user)
            membership["origin_server_ts"] = 1000
        return state

    cast("AsyncMock", server.context.client.room_get_state).side_effect = room_state
    assert not (await server.tool()).get("links")


async def test_fixture_evidence_edits_redaction_and_original_metadata(server: ThreadLinksMatrix) -> None:
    """One counterpart can have several reasons, which are independently retractable."""
    work, notes = server.rooms
    await server.message(work, "$planning")
    await server.message(work, "$suggestion", **{"m.relates_to": {"rel_type": "m.thread", "event_id": "$planning"}})
    await server.message(notes, "$notes")
    await server.ingest(server.fixture["sameRoomOrigin"])
    await server.ingest(server.fixture["crossRoomOrigin"])
    await server.ingest(server.fixture["crossRoomMarker"])
    await server.ingest(server.fixture["unlink"])  # Before the matching two link halves.
    for event in server.fixture["manualHalves"]:
        await server.ingest(event)
    await server.message(
        work,
        "$mention",
        "[There](https://matrix.to/#/!notes:example.org/$crossSent)",
        **{
            "m.relates_to": {"rel_type": "m.thread", "event_id": "$planning"},
        },
    )
    await server.message(work, "$fork", **{"io.mindroom.fork": {"thread_id": "$planning", "event_id": "$suggestion"}})
    links = {row["thread_id"]: row["evidence"] for row in (await server.tool())["links"]}
    assert [(r["kind"], r["here_event_id"], r["there_event_id"]) for r in links["$notes"]] == [
        ("sent", "$suggestion", "$crossSent"),
        ("reference", "$mention", "$crossSent"),
    ]
    assert links["$started"][0]["kind"] == "started"
    assert links["$fork"][0]["kind"] == "fork"
    await server.message(
        work,
        "$edit",
        "* revised",
        **{
            "m.relates_to": {"rel_type": "m.replace", "event_id": "$mention"},
            "m.new_content": {
                "msgtype": "m.text",
                "body": "> <@casey:example.org> https://matrix.to/#/!notes:example.org/$notes\n\nNo reference now",
            },
        },
    )
    started = {
        **server.fixture["sameRoomOrigin"],
        "event_id": "$edit-started",
        "content": {
            "msgtype": "m.text",
            "body": "* New wording",
            "m.relates_to": {"rel_type": "m.replace", "event_id": "$started"},
            "m.new_content": {"msgtype": "m.text", "body": "New wording"},
        },
    }
    await server.ingest(started)
    links = {row["thread_id"]: row["evidence"] for row in (await server.tool())["links"]}
    assert [r["kind"] for r in links["$notes"]] == ["sent"]
    assert links["$started"][0]["kind"] == "started"
    await server.ingest(
        {
            "type": "m.room.redaction",
            "room_id": work,
            "event_id": "$redact",
            "sender": "@casey:example.org",
            "redacts": "$suggestion",
            "content": {"redacts": "$suggestion"},
        },
    )
    assert (await server.tool())["links"] == []


async def test_unlink_outside_counterpart_discovery_page_is_respected(server: ThreadLinksMatrix) -> None:
    """A bounded history page cannot resurrect a link absent from the current relations snapshot."""
    work, notes = server.rooms
    await server.message(work, "$planning")
    await server.message(notes, "$notes")
    for event in server.fixture["manualHalves"]:
        await server.ingest(event)
    assert (await server.tool())["links"]
    event = server.fixture["unlink"]
    await server.ingest(event)
    server.hidden_history_events.add(event["event_id"])
    assert (await server.tool())["links"] == []


@pytest.mark.parametrize("damage", ["sender", "redacted", "extra-endpoint", "state-event"])
async def test_manual_links_require_exactly_two_live_same_sender_halves(server: ThreadLinksMatrix, damage: str) -> None:
    """A third observed root, unmatched sender, redaction or state event cannot form a link."""
    work, notes = server.rooms
    await server.message(work, "$planning")
    await server.message(notes, "$notes")
    first, other = server.fixture["manualHalves"]
    await server.ingest(first)
    if damage == "sender":
        other["sender"] = "@robin:example.org"
    if damage == "state-event":
        other["state_key"] = ""
    await server.ingest(other)
    if damage == "extra-endpoint":
        await server.message(notes, "$third")
        await server.ingest(
            {
                **other,
                "event_id": "$thirdHalf",
                "content": {
                    **other["content"],
                    "m.relates_to": {"rel_type": "m.reference", "event_id": "$third"},
                },
            },
        )
    if damage == "redacted":
        await server.ingest(
            {
                "type": "m.room.redaction",
                "room_id": notes,
                "event_id": "$redact",
                "sender": other["sender"],
                "redacts": other["event_id"],
                "content": {"redacts": other["event_id"]},
            },
        )
    assert (await server.tool())["links"] == []


@pytest.mark.parametrize(
    "origin",
    [
        {"v": 1, "thread_id": "$planning", "event_id": "$wrongThread"},
        {"v": 1, "thread_id": "$started", "event_id": "$started"},
        {"v": True, "thread_id": "$planning", "event_id": "$planning"},
        {"v": 1, "thread_id": "$planning", "event_id": "not-an-id"},
        {"v": 1, "thread_id": "$planning", "event_id": "$planning", "room_id": "!notes:example.org"},
    ],
)
async def test_invalid_origin_markers_are_not_evidence(server: ThreadLinksMatrix, origin: dict[str, object]) -> None:
    """An origin must name an actual anchor in a different thread and exactly match the v1 wire."""
    work = server.context.room_id
    await server.message(work, "$planning")
    await server.message(work, "$wrongThread")
    await server.message(work, "$started", **{"io.mindroom.origin": origin})
    assert (await server.tool())["links"] == []


async def test_html_and_native_permalinks_resolve_replies_but_ignore_quotes(server: ThreadLinksMatrix) -> None:
    """Both supported host formats resolve to one exact jump, without detecting fallback quotations."""
    work, notes = server.rooms
    await server.message(work, "$planning")
    await server.message(notes, "$notes")
    await server.message(notes, "$quoted")
    await server.message(notes, "$reply", **{"m.relates_to": {"rel_type": "m.thread", "event_id": "$notes"}})
    await server.message(notes, "$legacy", **{"m.relates_to": {"m.in_reply_to": {"event_id": "$reply"}}})
    await server.message(
        work,
        "$ref",
        "> https://matrix.to/#/!notes:example.org/$quoted\n\nLook there",
        **{
            "m.relates_to": {"rel_type": "m.thread", "event_id": "$planning"},
            "format": "org.matrix.custom.html",
            "formatted_body": '<mx-reply><a href="https://matrix.to/#/!notes:example.org/$quoted">Quoted</a></mx-reply>'
            '<a href="https://chat.mindroom.chat/home/%21notes%3Aexample.org/%24legacy?threadId=%24notes">Look there</a>'
            '<a href="https://matrix.to/#/!notes:example.org/$legacy?via=example.org">Same anchor</a>',
        },
    )
    assert (await server.tool())["links"] == [
        {
            "room_id": notes,
            "thread_id": "$notes",
            "evidence": [
                {
                    "kind": "reference",
                    "direction": "out",
                    "here_event_id": "$ref",
                    "there_event_id": "$legacy",
                },
            ],
        },
    ]


async def test_a_focused_counterpart_reveals_historical_projected_evidence(server: ThreadLinksMatrix) -> None:
    """An old backlink appears after backfill, even if a busy room's recent page does not reach it."""
    work, notes = server.rooms
    await server.message(work, "$planning")
    await server.message(notes, "$notes")
    historical = {
        "room_id": notes,
        "event_id": "$old",
        "sender": "@casey:example.org",
        "origin_server_ts": 90,
        "type": "m.room.message",
        "content": {
            "msgtype": "m.text",
            "body": "See https://matrix.to/#/!work:example.org/$planning",
            "m.relates_to": {"rel_type": "m.thread", "event_id": "$notes"},
        },
    }
    for index in range(45):
        await server.message(notes, f"$noise-{index}")
    server.events[notes, "$old"] = historical
    counterpart = {"room_id": notes, "thread_id": "$notes"}
    assert (await server.tool(**counterpart))["links"] == []
    await server.ingest(historical, provenance=nio.TimelineEventProvenance.HISTORY)
    assert (await server.tool())["links"] == []
    focused = await server.tool(**counterpart)
    assert focused["coverage"] == "partial"
    assert focused["links"][0]["evidence"] == [
        {
            "kind": "reference",
            "direction": "in",
            "here_event_id": "$planning",
            "there_event_id": "$old",
        },
    ]


async def test_manual_discovery_pages_rooms_and_prioritizes_the_just_linked_pair(server: ThreadLinksMatrix) -> None:
    """A fresh link is visible now and can be found from a room page after losing the turn hint."""
    work = server.context.room_id
    await server.message(work, "$planning")
    for i in range(10):
        server.add_room(f"!a{i}:example.org")
    target = "!z:example.org"
    server.add_room(target)
    await server.message(target, "$far")
    assert (await server.tool("link", room_id=target, thread_id="$far"))["changed"]
    assert [row["thread_id"] for row in (await server.tool())["links"]] == ["$far"]
    server.context = replace(server.context, _recent_thread_link=[])
    first = await server.tool()
    assert first["links"] == []
    second = await server.tool(room_page=first["next_room_page"])
    assert [row["thread_id"] for row in second["links"]] == ["$far"]


async def test_busy_relation_threads_can_link_list_and_unlink(server: ThreadLinksMatrix) -> None:
    """The relations request size is not a lifetime maximum for a thread."""
    work, notes = server.rooms
    await server.message(work, "$planning")
    await server.message(notes, "$notes")
    for half in server.fixture["manualHalves"]:
        for i in range(101):
            await server.ingest(
                {
                    **half,
                    "event_id": f"$extra-{i}",
                    "content": {**half["content"], "id": f"{i + (200 if half['room_id'] == notes else 0):064x}"},
                },
            )
    target = {"room_id": notes, "thread_id": "$notes"}
    assert (await server.tool("link", **target))["changed"]
    assert (await server.tool(**target))["links"][0]["evidence"][0]["kind"] == "manual"
    assert not (await server.tool("link", **target))["changed"]
    assert (await server.tool("unlink", **target))["changed"]
    assert (await server.tool(**target))["links"] == []


@pytest.mark.parametrize("repair_fails", [True, False])
async def test_pending_edit_repair_does_not_hide_originals_or_unrelated_evidence(
    server: ThreadLinksMatrix,
    *,
    repair_fails: bool,
) -> None:
    """Origin and fork metadata are immutable; mentions need repaired effective text."""
    work, notes = server.rooms
    await server.message(work, "$planning")
    await server.message(work, "$suggestion", **{"m.relates_to": {"rel_type": "m.thread", "event_id": "$planning"}})
    await server.message(notes, "$notes")
    await server.message(work, "$unrelated-reference", f"https://matrix.to/#/{work}/$planning")
    origin = server.fixture["sameRoomOrigin"]
    await server.ingest(origin)
    await server.message(work, "$fork", **{"io.mindroom.fork": {"thread_id": "$planning", "event_id": "$suggestion"}})
    await server.message(work, "$edited-reference", f"https://matrix.to/#/{work}/$planning")
    server.fail_edit_reads = repair_fails
    for event_id in ("$started", "$fork", "$edited-reference"):
        await server.message(
            work,
            f"{event_id}-edit",
            "* Now with no link",
            **{
                "m.relates_to": {"rel_type": "m.replace", "event_id": event_id},
                "m.new_content": {"msgtype": "m.text", "body": "Now with no link"},
            },
        )
        await server.ingest(
            {
                "type": "m.room.redaction",
                "room_id": work,
                "event_id": f"{event_id}-redaction",
                "sender": "@casey:example.org",
                "redacts": f"{event_id}-edit",
                "content": {},
            },
        )
        server.hidden_history_events.add(event_id)
    result = await server.tool()
    links = {row["thread_id"]: row["evidence"][0]["kind"] for row in result["links"]}
    assert links == {
        "$started": "started",
        "$fork": "fork",
        "$unrelated-reference": "reference",
        **({} if repair_fails else {"$edited-reference": "reference"}),
    }


async def test_list_paginates_results(server: ThreadLinksMatrix, monkeypatch: pytest.MonkeyPatch) -> None:
    """A result budget does not permanently hide another counterpart in the same batch."""
    monkeypatch.setattr("mindroom.custom_tools.thread_link_reads._LINK_LIMIT", 1)
    work = server.context.room_id
    await server.message(work, "$planning")
    origin = {"v": 1, "thread_id": "$planning", "event_id": "$planning"}
    for root in ("$first", "$second"):
        await server.message(work, root, **{"io.mindroom.origin": origin})
    first = await server.tool()
    assert [row["thread_id"] for row in first["links"]] == ["$first"]
    second = await server.tool(result_page=first["next_result_page"])
    assert [row["thread_id"] for row in second["links"]] == ["$second"]
    assert second["next_result_page"] is None
