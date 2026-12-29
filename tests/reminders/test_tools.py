"""The tool's authority comes from the turn's human requester, not the agent account."""

from __future__ import annotations

import json
from dataclasses import replace
from typing import TYPE_CHECKING, Any
from unittest.mock import AsyncMock, Mock

import nio
import pytest
from aiohttp import ClientResponse

from mindroom.config.main import Config
from mindroom.custom_tools.reminders import RemindersTools
from mindroom.matrix.event_info import EventInfo
from mindroom.message_target import MessageTarget
from mindroom.reminders.store import ReminderStore
from mindroom.tool_system.runtime_context import tool_runtime_context
from mindroom.tool_system.toolkits import adapt_toolkit
from mindroom.turn_restrictions import AUTOMATION_WRITE_CAPABILITY, TurnRestrictions
from tests.authorization_helpers import make_test_tool_runtime_context
from tests.reminders.conftest import ALICE, BOB, BOT, DUE, EVENT, ROOM

if TYPE_CHECKING:
    from mindroom.constants import RuntimePaths
    from mindroom.tool_system.runtime_context import ToolRuntimeContext

pytestmark = [pytest.mark.asyncio, pytest.mark.usefixtures("enforce_turn_authorization")]
_ALIAS = "@alice-bridge:localhost"
_CROSS = "!other:localhost"
_THREAD = "$thread"
_REPLIED_TO = "$replied-to"


@pytest.fixture
def context(paths: RuntimePaths) -> ToolRuntimeContext:
    """A turn started by a bridged human with an explicit threaded reply relation."""
    client = Mock(spec=nio.AsyncClient, user_id=BOT, rooms={})
    client.joined_members = AsyncMock(
        return_value=nio.JoinedMembersResponse([nio.RoomMember(_ALIAS, "Alice", "")], _CROSS),
    )
    client.list_direct_rooms = AsyncMock(return_value=nio.DirectRoomsErrorResponse("Missing", "M_NOT_FOUND"))
    client.room_get_state = AsyncMock(return_value=nio.RoomGetStateResponse([], ROOM))
    return make_test_tool_runtime_context(
        agent_name="helper",
        target=MessageTarget.resolve(room_id=ROOM, thread_id=_THREAD, reply_to_event_id=EVENT),
        requester_id=_ALIAS,
        client=client,
        config=Config(bot_accounts=[BOT], authorization={"aliases": {ALICE: [_ALIAS]}}),
        runtime_paths=paths,
        conversation_reader=AsyncMock(),
        relations=Mock(event_info=AsyncMock(return_value=_relation(fallback=False))),
    )


def _relation(*, fallback: bool) -> EventInfo:
    return EventInfo.from_event(
        {
            "type": "m.room.message",
            "content": {
                "m.relates_to": {
                    "rel_type": "m.thread",
                    "event_id": _THREAD,
                    "is_falling_back": fallback,
                    "m.in_reply_to": {"event_id": _REPLIED_TO},
                },
            },
        },
    )


async def _call(context: ToolRuntimeContext, action: str, **kwargs: object) -> dict[str, Any]:
    with tool_runtime_context(context):
        return json.loads(await RemindersTools().reminders(action, **kwargs))


async def test_owner_defaults_and_mutations(context: ToolRuntimeContext) -> None:
    """Create uses a same-room explicit reply when present, with mutations scoped to the canonical human."""
    created = await _call(context, "create", due_at=DUE, note="The only private note")
    assert created["status"] == "ok", created
    reminder = created["reminder"]
    rid = reminder["reminder_id"]
    assert reminder["event_id"] == _REPLIED_TO
    assert reminder["room_id"] == ROOM
    assert reminder["thread_root_id"] == _THREAD
    assert "note" not in reminder
    store = ReminderStore(context.runtime_paths)
    assert (await store.get(ALICE, rid)).note == "The only private note"
    assert (await store.list_paginated(_ALIAS))[0] == []
    empty_update = await _call(context, "update", reminder_id=rid)
    assert empty_update.get("message") == "Specify due_at, note, or clear_note to update."
    assert (await _call(context, "update", reminder_id=rid, clear_note=True))["status"] == "ok"
    assert (await store.get(ALICE, rid)).note is None
    assert (await _call(context, "cancel", reminder_id=rid))["cancelled"] is True
    assert (await _call(context, "list", status="cancelled"))["items"][0]["reminder_id"] == rid
    context.client.joined_members.assert_not_awaited()


async def test_same_room_explicit_event_does_not_inherit_thread(context: ToolRuntimeContext) -> None:
    """The current thread is only a default when the event is inferred."""
    assert context.resolved_thread_id == _THREAD
    event_id = "$other-thread-msg"
    result = await _call(context, "create", event_id=event_id, due_at=DUE)
    assert result["status"] == "ok", result
    assert result["reminder"]["event_id"] == event_id
    assert result["reminder"]["thread_root_id"] is None

    explicit = await _call(context, "create", event_id=event_id, thread_root_id="$explicit-thread", due_at=DUE)
    assert explicit["status"] == "ok", explicit
    assert explicit["reminder"]["thread_root_id"] == "$explicit-thread"


async def test_cross_room_requires_explicit_event_and_authoritative_membership(context: ToolRuntimeContext) -> None:
    """A different room cannot inherit reply/thread defaults, even when the current requester has an alias."""
    denied = await _call(context, "create", room_id=_CROSS, due_at=DUE)
    assert denied["status"] == "error"
    assert "event_id" in denied["message"]
    result = await _call(context, "create", room_id=_CROSS, event_id="$explicit", due_at=DUE)
    assert result["status"] == "ok", result
    store = ReminderStore(context.runtime_paths)
    record = await store.get(ALICE, result["reminder"]["reminder_id"])
    assert record.thread_root_id is None
    assert record.event_id == "$explicit"
    context.client.joined_members.assert_awaited_once_with(_CROSS)
    context.relations.event_info.assert_not_awaited()
    context.client.joined_members.return_value = nio.JoinedMembersResponse([], _CROSS)
    answer = await _call(context, "create", room_id=_CROSS, event_id="$explicit", due_at=DUE)
    assert answer["status"] == "error"
    assert "joined" in answer["message"]
    context.relations.event_info.return_value = _relation(fallback=True)
    result = await _call(context, "create", due_at=DUE)
    assert result["reminder"]["event_id"] == EVENT


async def test_shared_room_create_hides_cross_room_source_and_note(context: ToolRuntimeContext) -> None:
    """A cross-room create in a shared room returns a receipt rather than the source details."""
    result = await _call(
        context,
        "create",
        room_id=_CROSS,
        event_id="$source",
        thread_root_id="$thread-root",
        due_at=DUE,
        note="Private",
    )
    assert result["status"] == "ok", result
    reminder = result["reminder"]
    assert reminder == {"reminder_id": reminder["reminder_id"], "due_at": DUE, "status": "pending"}


async def test_shared_room_list_is_scoped_to_current_room_without_notes(context: ToolRuntimeContext) -> None:
    """Even a requester joined to both rooms cannot list other rooms' reminders here."""
    created = await _call(context, "create", due_at=DUE, note="Current room note")
    cross = await _call(context, "create", room_id=_CROSS, event_id="$cross", due_at=DUE, note="Other room note")
    assert cross["status"] == "ok", cross

    listed = await _call(context, "list")
    assert listed["status"] == "ok", listed
    assert listed["items"] == [created["reminder"]]
    assert "note" not in listed["items"][0]


async def test_shared_room_rejects_cross_room_list_filter(context: ToolRuntimeContext) -> None:
    """A room filter cannot widen a shared room's list scope, even with source membership."""
    listed = await _call(context, "list", room_id=_CROSS)
    assert listed["status"] == "error"
    assert "private DM" in listed["message"]
    context.client.joined_members.assert_not_awaited()


@pytest.mark.parametrize(
    "membership_response",
    [nio.JoinedMembersResponse([], ROOM), nio.JoinedMembersError("Forbidden", "M_FORBIDDEN", room_id=ROOM)],
    ids=["requester-left-source", "agent-not-joined-to-source"],
)
async def test_owner_can_change_reminder_from_another_room_without_source_membership(
    context: ToolRuntimeContext,
    membership_response: nio.JoinedMembersResponse | nio.JoinedMembersError,
) -> None:
    """Only the owner may reschedule or cancel, even if the source room is inaccessible."""
    created = await _call(context, "create", due_at=DUE, note="Do not reveal")
    rid = created["reminder"]["reminder_id"]
    context.client.joined_members.return_value = membership_response
    other_room = replace(context, target=MessageTarget.resolve(_CROSS, thread_id=None, reply_to_event_id=None))
    non_owner = replace(other_room, requester_id=BOB)
    reschedule = {"reminder_id": rid, "due_at": "2030-01-01T01:00:00Z"}

    for action, args in (("update", reschedule), ("cancel", {"reminder_id": rid})):
        denied = await _call(non_owner, action, **args)
        assert denied["status"] == "error"
        assert denied["message"] == "Reminder not found."

    updated = await _call(other_room, "update", **reschedule)
    assert updated["status"] == "ok", updated
    assert updated["reminder"] == {**reschedule, "status": "pending"}
    assert (await _call(other_room, "cancel", reminder_id=rid))["cancelled"] is True
    context.client.joined_members.assert_not_awaited()


async def test_create_and_update_wake_reminder_runtime(context: ToolRuntimeContext) -> None:
    """Tool writes that schedule delivery wake the orchestrator's reminder service."""
    reminders = Mock()
    context = replace(context, orchestrator=Mock(reminders=reminders))
    created = await _call(context, "create", due_at=DUE)
    assert created["status"] == "ok", created
    reminders.notify_work.assert_called_once_with()
    reminders.notify_work.reset_mock()

    updated = await _call(context, "update", reminder_id=created["reminder"]["reminder_id"], note="Updated note")
    assert updated["status"] == "ok", updated
    assert updated["reminder"] == created["reminder"]
    reminders.notify_work.assert_called_once_with()


async def test_action_scope_restrictions_and_human_requester(context: ToolRuntimeContext) -> None:
    """Automation-denied turns may read, but may not mutate; managed identities may do neither."""
    allowed = await _call(context, "create", due_at=DUE)
    rid = allowed["reminder"]["reminder_id"]
    restricted = replace(context, turn_restrictions=TurnRestrictions(frozenset({AUTOMATION_WRITE_CAPABILITY})))
    assert (await _call(restricted, "list"))["items"][0]["reminder_id"] == rid
    for action, args in (
        ("create", {"due_at": DUE}),
        ("update", {"reminder_id": rid, "note": "write"}),
        ("cancel", {"reminder_id": rid}),
    ):
        assert (await _call(restricted, action, **args))["status"] == "error"
    assert (await _call(replace(context, requester_id=BOT), "list"))["status"] == "error"
    assert (await _call(context, "list", note="not a list argument"))["status"] == "error"
    assert (await _call(context, "cancel"))["status"] == "error"
    assert "mindroom_output_path" not in adapt_toolkit(RemindersTools()).functions[0].parameters["properties"]


def _make_owner_private_dm(context: ToolRuntimeContext, sender: str) -> list[dict[str, object]]:
    response = nio.DirectRoomsResponse({ALICE: [ROOM]})
    response.transport_response = Mock(spec=ClientResponse, status=200)
    context.client.list_direct_rooms.return_value = response
    # Use a distinct bot account in each Matrix state scenario so the detector cannot reuse cached account data.
    context.client.user_id = sender
    state: list[dict[str, object]] = [
        {"type": "m.room.join_rules", "state_key": "", "content": {"join_rule": "invite"}},
        {"type": "m.room.encryption", "state_key": "", "content": {"algorithm": "m.megolm.v1.aes-sha2"}},
        *[
            {"type": "m.room.member", "state_key": person, "content": {"membership": "join"}}
            for person in (sender, ALICE)
        ],
    ]
    context.client.room_get_state.return_value = nio.RoomGetStateResponse(state, ROOM)
    return state


async def test_notes_are_only_visible_in_a_verified_private_dm(context: ToolRuntimeContext) -> None:
    """A stale m.direct marker must not leak a note into a room with a third party, even an invitee."""
    await _call(context, "create", due_at=DUE, note="Keep this personal")
    state = _make_owner_private_dm(context, "@mindroom_private:localhost")
    assert (await _call(context, "list"))["items"][0]["note"] == "Keep this personal"
    state.append({"type": "m.room.member", "state_key": BOB, "content": {"membership": "invite"}})
    assert "note" not in (await _call(context, "list"))["items"][0]


async def test_owner_private_dm_lists_and_updates_full_cross_room_records(context: ToolRuntimeContext) -> None:
    """Verified private DMs show full owned records without requiring source-room membership."""
    local = await _call(context, "create", due_at=DUE, note="Local note")
    _make_owner_private_dm(context, "@mindroom_private_cross_room:localhost")
    cross = await _call(
        context,
        "create",
        room_id=_CROSS,
        event_id="$cross",
        thread_root_id="$other-thread",
        due_at=DUE,
        note="Cross note",
    )
    context.client.joined_members.reset_mock()
    context.client.joined_members.return_value = nio.JoinedMembersError("Forbidden", "M_FORBIDDEN", room_id=_CROSS)
    assert cross["reminder"] == {
        "reminder_id": cross["reminder"]["reminder_id"],
        "room_id": _CROSS,
        "event_id": "$cross",
        "thread_root_id": "$other-thread",
        "due_at": DUE,
        "status": "pending",
    }
    full_cross = {**cross["reminder"], "note": "Cross note"}

    listed = await _call(context, "list")
    assert sorted(listed["items"], key=lambda item: item["room_id"]) == [
        full_cross,
        {**local["reminder"], "note": "Local note"},
    ]
    filtered = await _call(context, "list", room_id=_CROSS)
    assert filtered["status"] == "ok", filtered
    assert filtered["items"] == [full_cross]
    updated = await _call(context, "update", reminder_id=full_cross["reminder_id"], note="Revised note")
    assert updated["status"] == "ok", updated
    assert updated["reminder"] == {**full_cross, "note": "Revised note"}
    context.client.joined_members.assert_not_awaited()
