"""Poll reads and writes honor requester history, membership, and power."""

from __future__ import annotations

import json
from dataclasses import replace
from typing import TYPE_CHECKING

import pytest

from mindroom.config.auth import AuthorizationConfig
from mindroom.constants import ACTING_REQUESTER_KEY
from mindroom.custom_tools.matrix_message import MatrixMessageTools
from mindroom.custom_tools.room_read_history import read_room_history_window
from mindroom.matrix.event_types import (
    STABLE_POLL_END_TYPE,
    STABLE_POLL_START_TYPE,
    UNSTABLE_POLL_END_TYPE,
    UNSTABLE_POLL_START_TYPE,
)
from mindroom.matrix.polls import PollKind, build_poll_end_content, build_poll_start_content
from mindroom.tool_system.runtime_context import tool_runtime_context
from tests.polls.conftest import wire_event
from tests.polls.toolkit_harness import (
    _ALICE,
    _BOB,
    _BRIDGE,
    _POLL,
    _restrict_history,
    _vote,
    room_fixture,  # noqa: F401 - pytest fixture.
)
from tests.support.delivery import serve_conversation_reader
from tests.support.turn_mocks import make_visible_message

if TYPE_CHECKING:
    from typing import Any, Literal

    import nio

    from mindroom.matrix.polls import PollStart
    from tests.polls.toolkit_harness import _Room

pytestmark = pytest.mark.asyncio


async def test_history_window_on_root_and_relations(room: _Room) -> None:
    """A joined-only window filters a hidden vote even if this agent can decrypt it."""
    _restrict_history(room)
    room.root["origin_server_ts"] = 8
    denied = await room.run("get")
    assert denied["status"] == "error"
    assert "readable room history" in denied["message"]
    assert room.reads == ["root", "state"]
    room.root["origin_server_ts"] = 10
    hidden = _vote("$hidden", ["a"], ts=8)
    room.pages = [[room.encrypt(hidden, with_key=True)]]
    result = await room.run("get")
    assert result["status"] == "ok"
    assert {"has_responses", "total_voters"}.isdisjoint(result)
    assert result["unreadable_count"] == 0
    assert not result["complete"]
    assert (await room.run("close"))["status"] == "error"
    assert not room.sent


async def test_configured_bot_requester_reads_its_own_joined_history(room: _Room) -> None:
    """Use the bot requester's join cutoff, not the audience cutoff of an unattended call."""
    config = room.context.config.model_copy(update={"bot_accounts": [_BOB]})
    room.context = replace(room.context, config=config, requester_id=_BOB)
    _restrict_history(room)
    room.additional_state.append(
        {"type": "m.room.member", "state_key": _BOB, "origin_server_ts": 12, "content": {"membership": "join"}},
    )
    denied = await room.run("get")
    assert denied["status"] == "error"
    assert "readable room history" in denied["message"]

    room.context = replace(room.context, requester_id=None)
    assert (await room.run("get"))["status"] == "ok"
    room.context = replace(room.context, requester_id=_BOB)
    room.root["origin_server_ts"] = 12
    assert (await room.run("get"))["status"] == "ok"


async def test_matrix_message_read_does_not_advertise_poll_edits(room: _Room) -> None:
    """An agent-authored poll is visible but not editable as a text message."""
    poll = replace(
        make_visible_message(event_id=_POLL, sender=room.bot, content=room.root["content"], timestamp=10),
        event_type=room.root["type"],
    )
    serve_conversation_reader(room.context.conversation_reader, [poll])
    with tool_runtime_context(room.context):
        result = json.loads(await MatrixMessageTools().matrix_message(action="read"))
    [row] = result["messages"]
    assert row["event_id"] == _POLL
    assert row["can_edit"] is False
    assert "Lunch?" in row["body"]
    assert "Pizza" in row["body"]


@pytest.mark.parametrize("visibility", ["clear", "decrypted", "hidden", "no-key"])
async def test_matrix_message_edit_refuses_polls(
    room: _Room,
    visibility: Literal["clear", "decrypted", "hidden", "no-key"],
) -> None:
    """Only a readable poll reveals that it needs the dedicated edit tool."""
    _restrict_history(room)
    if visibility == "hidden":
        room.root["origin_server_ts"] = 8
    if visibility != "clear":
        room.root = room.encrypt(room.root, with_key=visibility != "no-key")
    with tool_runtime_context(room.context):
        result = json.loads(await MatrixMessageTools().matrix_message(action="edit", event_id=_POLL, message="Dinner?"))
    assert result["status"] == "error"
    assert result["message"] == (
        'Use polls(action="edit") to edit a poll.'
        if visibility in ("clear", "decrypted")
        else "Target event is unavailable."
    )
    assert not room.sent


async def test_edited_poll_root_is_visible_in_joined_history(room: _Room, draft: PollStart) -> None:
    """A visible native poll can prove the original content of its edited thread root."""
    _restrict_history(room)
    window = await read_room_history_window(room.context, room.context.room_id)
    assert not window.is_unrestricted
    poll = replace(
        make_visible_message(event_id=_POLL, sender=room.bot, content=room.root["content"], timestamp=10),
        event_type=room.root["type"],
    )
    poll.apply_edit(
        body="",
        timestamp=12,
        latest_event_id="$edit",
        content=build_poll_start_content(replace(draft, question="Dinner?")),
    )
    assert await window.allows_thread(_POLL, [poll])
    assert room.reads == ["state", "root"]


@pytest.mark.parametrize("action", ["edit", "close"])
async def test_requester_cannot_borrow_sender_authority(room: _Room, action: Literal["edit", "close"]) -> None:
    """The poll sender has authority, but a distinct requester needs their own grant."""
    room.context = replace(room.context, requester_id=_BOB)
    room.powers = {"users": {_BOB: 60}, "redact": 50, "events": {"m.room.redaction": 70}}
    kwargs = {"question": "Dinner?", "answers": ["Pizza", "Tacos"]} if action == "edit" else {}
    result = await room.run(action, **kwargs)
    assert result["status"] == "error"
    assert "Requester" in result["message"]
    assert not room.sent
    room.powers["users"][_BOB] = 70
    assert (await room.run(action, **kwargs))["status"] == "ok"


async def test_close_requires_both_actors_and_rejects_forged_marker(room: _Room) -> None:
    """A requester cannot borrow another account's power, or gain power from untrusted provenance."""
    room.root["sender"] = _ALICE
    assert "sending account" in (await room.run("close"))["message"]
    room.context = replace(room.context, requester_id=_BOB)
    room.root["content"][ACTING_REQUESTER_KEY] = _BOB
    room.powers = {"users": {room.bot: 100}}
    assert "poll sender" in (await room.run("edit", question="Q?", answers=["A", "B"]))["message"]
    assert "Requester" in (await room.run("close"))["message"]
    assert not room.sent


async def test_v12_creator_moderation_and_idempotent_refusal(room: _Room, draft: PollStart) -> None:
    """Room v12 additional creators have redact power despite being absent from users."""
    room.create = {"room_version": "12", "additional_creators": [room.bot]}
    room.root = wire_event(_POLL, build_poll_start_content(replace(draft, kind=PollKind.UNDISCLOSED)), sender=_ALICE)
    room.powers = {"redact": 80, "events": {"m.room.redaction": 100}}
    vote = _vote("$hidden", ["a"], ts=15)
    room.pages = [[room.encrypt(vote, with_key=False)]]
    result = await room.run("close")
    assert result["status"] == "ok"
    [(event_type, content)] = room.sent
    assert event_type == UNSTABLE_POLL_END_TYPE
    assert content["body"] == "Poll closed."
    room.pages[0].append(wire_event(result["event_id"], content, event_type=event_type, sender=room.bot, ts=16))
    read = await room.run("get")
    assert read["ended"]
    assert read["end_event_id"] == result["event_id"]
    assert read["unreadable_count"] == 1
    assert not read["complete"]
    assert "winner_ids" not in read
    assert "already closed" in (await room.run("close"))["message"]
    assert len(room.sent) == 1


@pytest.mark.parametrize("moderator", [False, True], ids=["poll-author", "moderator"])
async def test_unreadable_reference_from_authorized_closer_blocks_close(room: _Room, moderator: bool) -> None:
    """A sender who may end the poll might already have done so with an unreadable event."""
    room.powers = {"users": {_BOB: 50}}
    end = wire_event(
        "$hidden-end",
        build_poll_end_content(_POLL),
        event_type=UNSTABLE_POLL_END_TYPE,
        sender=_BOB if moderator else room.bot,
        ts=15,
    )
    room.pages = [[room.encrypt(end, with_key=False)]]
    result = await room.run("get")
    assert not result["complete"]
    assert result["unreadable_count"] == 1
    assert "complete poll history" in (await room.run("close"))["message"]
    assert not room.sent


@pytest.mark.parametrize("action", ["create", "edit", "close"])
@pytest.mark.parametrize("requester_id", ["", " \t"], ids=["empty", "blank"])
async def test_poll_write_rejects_blank_requester_before_reading_or_sending(
    room: _Room,
    action: Literal["create", "edit", "close"],
    requester_id: str,
) -> None:
    """A blank actor ID must not grant the sending account unattended authority."""
    room.context = replace(room.context, requester_id=requester_id)
    kwargs = {"question": "Q?", "answers": ["A", "B"]} if action != "close" else {}
    result = await room.run(action, **kwargs)
    assert result["status"] == "error"
    assert result["message"] == "Requester ID must not be blank when writing polls."
    assert not room.reads
    assert not room.sent


@pytest.mark.parametrize("action", ["create", "edit", "close"])
async def test_poll_write_fails_when_power_is_unreadable(
    room: _Room,
    action: Literal["create", "edit", "close"],
) -> None:
    """An unavailable power-level read never authorizes sending a poll event."""
    room.powers = None
    kwargs = {"question": "Q?", "answers": ["A", "B"]} if action != "close" else {}
    assert "power levels" in (await room.run(action, **kwargs))["message"]
    assert not room.sent


@pytest.mark.parametrize(
    ("action", "event_type"),
    [("create", UNSTABLE_POLL_START_TYPE), ("edit", STABLE_POLL_START_TYPE), ("close", STABLE_POLL_END_TYPE)],
)
async def test_poll_write_requires_both_actors_to_meet_event_send_level(
    room: _Room,
    stable_content: dict[str, Any],
    action: Literal["create", "edit", "close"],
    event_type: str,
) -> None:
    """Even the original requester needs send power, for the exact event type being written."""
    room.use_stable_root(stable_content)
    kwargs = {"question": "Q?", "answers": ["A", "B"]} if action != "close" else {}
    room.powers = {"events": {event_type: 50}, "users": {room.bot: 50}}
    denied = await room.run(action, **kwargs)
    assert denied["status"] == "error"
    assert denied["message"] == f"Requester lacks permission to send {event_type} in this room."

    room.powers["users"] = {_ALICE: 50}
    denied = await room.run(action, **kwargs)
    assert denied["status"] == "error"
    assert denied["message"] == f"The sending account lacks permission to send {event_type} in this room."

    room.powers["users"][room.bot] = 50
    room.powers["events"][event_type] = None
    assert "power levels" in (await room.run(action, **kwargs))["message"]
    assert not room.sent

    room.powers["events"][event_type] = 50
    assert (await room.run(action, **kwargs))["status"] == "ok"
    assert [wire_type for wire_type, _ in room.sent] == [event_type]


async def test_encrypted_poll_requires_requester_power_for_encrypted_envelope(room: _Room) -> None:
    """The logical start type being allowed does not let the requester bypass the encrypted send threshold."""
    room.encrypted = True
    room.context.client.rooms[room.context.room_id].encrypted = True
    room.powers = {"events": {"m.room.encrypted": 50}, "users": {room.bot: 50}}
    denied = await room.run("create", thread_id="room", question="Q?", answers=["A", "B"])
    assert denied["status"] == "error"
    assert denied["message"] == "Requester lacks permission to send m.room.encrypted in this room."
    assert not room.sent


async def test_encryption_cache_update_enforces_power_and_size(room: _Room, monkeypatch: pytest.MonkeyPatch) -> None:
    """The cache can become encrypted while the verified plaintext state request is in flight."""
    client, room_id = room.context.client, room.context.room_id
    cached = client.rooms[room_id]
    read_state = client.room_get_state_event

    async def update_cache(room_id: str, event_type: str) -> nio.RoomGetStateEventResponse | nio.RoomGetStateEventError:
        result = await read_state(room_id, event_type)
        if event_type == "m.room.encryption":
            cached.encrypted = True
        return result

    monkeypatch.setattr(client, "room_get_state_event", update_cache)
    room.powers = {"events": {"m.room.encrypted": 50}, "users": {room.bot: 50}}
    denied = await room.run("create", thread_id="room", question="Q?", answers=["A", "B"])
    assert denied["status"] == "error"
    assert denied["message"] == "Requester lacks permission to send m.room.encrypted in this room."

    cached.encrypted = False
    room.powers["users"][_ALICE] = 50
    oversized = await room.run("create", thread_id="room", question="x" * 10_200, answers=["A", "B"])
    assert oversized["status"] == "error"
    assert oversized["message"] == "Poll payload exceeds the size of one Matrix event."
    assert not room.sent


@pytest.mark.parametrize(
    ("action", "event_type"),
    [("create", UNSTABLE_POLL_START_TYPE), ("edit", UNSTABLE_POLL_START_TYPE), ("close", UNSTABLE_POLL_END_TYPE)],
)
async def test_poll_write_uses_only_the_power_of_joined_requester_ids(
    room: _Room,
    action: Literal["create", "edit", "close"],
    event_type: str,
) -> None:
    """An alias can't lend its membership to a non-joined canonical account with retained power."""
    config = room.context.config.model_copy(update={"authorization": AuthorizationConfig(aliases={_ALICE: [_BRIDGE]})})
    room.context = replace(room.context, config=config)
    room.joined = {_BRIDGE}
    room.powers = {"events": {event_type: 50}, "users": {room.bot: 50, _ALICE: 100}}
    kwargs = {"question": "Q?", "answers": ["A", "B"]} if action != "close" else {}
    denied = await room.run(action, **kwargs)
    assert denied["status"] == "error"
    assert denied["message"] == f"Requester lacks permission to send {event_type} in this room."
    assert not room.sent

    room.powers["users"] = {room.bot: 50, _BRIDGE: 50}
    assert (await room.run(action, **kwargs))["status"] == "ok"


@pytest.mark.parametrize("action", ["edit", "close"])
async def test_poll_moderation_requires_a_joined_requester(room: _Room, action: Literal["edit", "close"]) -> None:
    """A non-joined account's power cannot authorize an edit or close even if the joined alias can send."""
    config = room.context.config.model_copy(update={"authorization": AuthorizationConfig(aliases={_ALICE: [_BRIDGE]})})
    room.context = replace(room.context, config=config)
    room.joined = {_BRIDGE}
    room.root["content"][ACTING_REQUESTER_KEY] = _BOB
    room.powers = {"users": {_ALICE: 100, _BRIDGE: 10}}
    kwargs = {"question": "Q?", "answers": ["A", "B"]} if action == "edit" else {}
    assert (await room.run(action, **kwargs))["message"] == f"Requester is not authorized to {action} this poll."
    assert not room.sent

    room.powers["users"] = {_BRIDGE: 50}
    assert (await room.run(action, **kwargs))["status"] == "ok"


async def test_poll_close_cannot_split_ownership_and_send_power_between_joined_ids(room: _Room) -> None:
    """The join, close authority, and power to send must belong to the same requester account."""
    config = room.context.config.model_copy(update={"authorization": AuthorizationConfig(aliases={_ALICE: [_BRIDGE]})})
    room.context = replace(room.context, config=config)
    room.joined = {_ALICE, _BRIDGE}
    room.root["sender"] = _BRIDGE
    room.powers = {"events": {UNSTABLE_POLL_END_TYPE: 40}, "users": {room.bot: 50, _ALICE: 40}}
    denied = await room.run("close")
    assert denied["message"] == f"Requester lacks permission to send {UNSTABLE_POLL_END_TYPE} in this room."
    assert not room.sent

    room.powers["users"][_BRIDGE] = 40
    assert (await room.run("close"))["status"] == "ok"


@pytest.mark.parametrize("joined", [None, {_BOB}], ids=["unreadable", "not-joined"])
async def test_poll_write_requires_verified_requester_membership(room: _Room, joined: set[str] | None) -> None:
    """The current conversation alone doesn't prove the requester is joined."""
    room.joined = joined
    result = await room.run("create", question="Q?", answers=["A", "B"])
    assert result["status"] == "error"
    assert "membership" in result["message"]
    assert not room.sent


async def test_create_cannot_post_to_inherited_subagent_thread(room: _Room) -> None:
    """A delegated child must report to its caller instead of posting an inherited-thread poll."""
    room.context = replace(room.context, _delegated_child=True)
    denied = await room.run("create", question="Q?", answers=["A", "B"])
    assert denied["status"] == "error"
    assert "inherited" in denied["message"]
    assert not room.sent
