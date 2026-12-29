"""Actual Matrix membership and readable root proof for the picker."""

from __future__ import annotations

from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, MagicMock

import nio
import pytest

from mindroom.agent_reply_membership import AgentReplyMembershipIndex
from mindroom.config.access import ResponderAccessConfig
from mindroom.config.agent import AgentConfig
from mindroom.config.main import Config
from mindroom.config.models import ModelConfig
from mindroom.entity_resolution import entity_identity_registry
from mindroom.model_selection_scope import ModelPickerScope, validate_model_picker_scope
from tests.runtime_fixture_helpers import bind_runtime_paths, runtime_paths_for, test_runtime_paths
from tests.test_conversation_hydration import encrypted

pytestmark = pytest.mark.usefixtures("enforce_turn_authorization")

if TYPE_CHECKING:
    from pathlib import Path

    from mindroom.constants import RuntimePaths

ROOM = "!room:localhost"
USER = "@user:localhost"


def picker_setup(tmp_path: Path) -> tuple:
    """Use real config, identity registry, room and membership response types."""
    config = bind_runtime_paths(
        Config(
            agents={"helper": AgentConfig(display_name="Helper", access=ResponderAccessConfig(users=[USER]))},
            models={"default": ModelConfig(provider="openai", id="test-model")},
        ),
        test_runtime_paths(tmp_path),
    )
    paths = runtime_paths_for(config)
    agent = entity_identity_registry(config, paths).current_id("helper").full_id
    client = picker_client(config, paths, USER, agent)
    return client, config, paths, AgentReplyMembershipIndex(), client.user_id, agent


def picker_client(config: Config, paths: RuntimePaths, *members: str, account: str = "router") -> AsyncMock:
    """Return ``account``'s client in a room where it and *members* are joined and ``$root`` is readable."""
    router = entity_identity_registry(config, paths).current_id(account).full_id
    client = AsyncMock(spec=nio.AsyncClient)
    client.user_id = router
    client.device_id = "DEVICE"
    client.olm = None
    room = nio.MatrixRoom(ROOM, router)
    for member in (router, *members):
        room.add_member(member, member, None)
    room.members_synced = True
    client.rooms = {ROOM: room}
    client.joined_members.return_value = joined_response(router, *members)
    client.room_get_event.return_value = nio.RoomGetEventResponse.from_dict(root_event().source)
    client.room_messages.return_value = nio.RoomMessagesResponse(room_id=ROOM, chunk=[], start="", end=None)
    return client


def joined_response(*users: str) -> nio.JoinedMembersResponse:
    """Build an authoritative response at the network boundary."""
    return nio.JoinedMembersResponse.from_dict({"joined": {user: {} for user in users}}, ROOM)


def root_event(**changes: object) -> nio.Event:
    """Parse real Matrix message shapes, including malformed scope hints."""
    source = {
        "type": "m.room.message",
        "event_id": "$root",
        "room_id": ROOM,
        "sender": USER,
        "origin_server_ts": 1,
        "content": {"msgtype": "m.text", "body": "Root"},
    }
    source.update(changes)
    return nio.Event.parse_event(source)


@pytest.mark.asyncio
async def test_scope_requires_actual_joined_authorized_agent(tmp_path: Path) -> None:
    """Configured presence alone must not advertise inaccessible models."""
    client, config, paths, index, router, agent = picker_setup(tmp_path)
    scope = await validate_model_picker_scope(
        client=client,
        config=config,
        runtime_paths=paths,
        membership_index=index,
        room_id=ROOM,
        requester_user_id=USER,
        thread_id="$root",
    )
    assert isinstance(scope, ModelPickerScope)
    assert scope.agent_user_ids == (agent,)
    assert scope.entity_user_ids == (("helper", agent),)
    client.joined_members.return_value = joined_response(USER, router)
    assert (
        await validate_model_picker_scope(
            client=client,
            config=config,
            runtime_paths=paths,
            membership_index=index,
            room_id=ROOM,
            requester_user_id=USER,
            thread_id="$root",
        )
        == "no_addressable_agent"
    )


@pytest.mark.asyncio
async def test_room_only_scope_does_not_reread_membership(tmp_path: Path) -> None:
    """A room-only validation needs no second read because it does not await a root."""
    client, config, paths, index, _, _ = picker_setup(tmp_path)
    scope = await validate_model_picker_scope(
        client=client,
        config=config,
        runtime_paths=paths,
        membership_index=index,
        room_id=ROOM,
        requester_user_id=USER,
        thread_id=None,
    )
    assert isinstance(scope, ModelPickerScope)
    client.joined_members.assert_awaited_once_with(ROOM)
    client.room_get_event.assert_not_awaited()


@pytest.mark.asyncio
async def test_agent_device_answers_discovery_in_room_without_owner(tmp_path: Path) -> None:
    """The answering account is the one that must be joined: an agent validates a room the owner is not in."""
    _, config, paths, index, router, agent = picker_setup(tmp_path)
    client = picker_client(config, paths, USER, account="helper")
    scope = await validate_model_picker_scope(
        client=client,
        config=config,
        runtime_paths=paths,
        membership_index=index,
        room_id=ROOM,
        requester_user_id=USER,
        thread_id="$root",
    )
    assert router not in client.rooms[ROOM].users
    assert scope is not None
    assert scope.agent_user_ids == (agent,)


@pytest.mark.asyncio
async def test_scope_reads_a_member_list_refused_for_a_membership_change_again(tmp_path: Path) -> None:
    """A member list the client refused for a membership change during the read is read again."""
    client, config, paths, index, _router, agent = picker_setup(tmp_path)
    answer = client.joined_members.return_value
    client.joined_members.side_effect = [
        nio.LocalProtocolError("room membership changed during lookup"),
        answer,
        nio.LocalProtocolError("room membership changed during lookup"),
        answer,
    ]

    scope = await validate_model_picker_scope(
        client=client,
        config=config,
        runtime_paths=paths,
        membership_index=index,
        room_id=ROOM,
        requester_user_id=USER,
        thread_id="$root",
    )

    assert isinstance(scope, ModelPickerScope)
    assert scope.agent_user_ids == (agent,)


@pytest.mark.parametrize(
    ("root", "reason"),
    [
        (root_event(room_id="!foreign:localhost"), "thread_root_unreadable"),
        (root_event(event_id="$wrong"), "thread_root_unreadable"),
        (
            root_event(
                content={
                    "msgtype": "m.text",
                    "body": "Child",
                    "m.relates_to": {"rel_type": "m.thread", "event_id": "$parent"},
                },
            ),
            "not_thread_root",
        ),
        (
            root_event(
                content={
                    "msgtype": "m.text",
                    "body": "Edit",
                    "m.relates_to": {"rel_type": "m.replace", "event_id": "$parent"},
                },
            ),
            "not_thread_root",
        ),
        (root_event(content={}, unsigned={"redacted_because": {}}), "thread_root_unreadable"),
    ],
)
@pytest.mark.asyncio
async def test_invalid_root_cannot_grant_scope(tmp_path: Path, root: nio.Event, reason: str) -> None:
    """A native thread relation shortcut cannot prove the referenced root."""
    client, config, paths, index, _, _ = picker_setup(tmp_path)
    client.room_get_event.return_value = nio.RoomGetEventResponse.from_dict(root.source)
    assert (
        await validate_model_picker_scope(
            client=client,
            config=config,
            runtime_paths=paths,
            membership_index=index,
            room_id=ROOM,
            requester_user_id=USER,
            thread_id="$root",
        )
        == reason
    )


@pytest.mark.asyncio
async def test_membership_loss_during_root_fetch_denies_scope(tmp_path: Path) -> None:
    """A requester leaving during awaited validation must not retain access."""
    client, config, paths, index, router, agent = picker_setup(tmp_path)

    async def fetch(*_args: object) -> nio.RoomGetEventResponse:
        client.joined_members.return_value = joined_response(router, agent)
        return nio.RoomGetEventResponse.from_dict(root_event().source)

    client.room_get_event.side_effect = fetch
    assert (
        await validate_model_picker_scope(
            client=client,
            config=config,
            runtime_paths=paths,
            membership_index=index,
            room_id=ROOM,
            requester_user_id=USER,
            thread_id="$root",
        )
        == "not_joined"
    )
    reads = [call[0] for call in client.mock_calls if call[0] in {"joined_members", "room_get_event"}]
    assert reads == ["joined_members", "room_get_event", "joined_members"]


@pytest.mark.parametrize("absent", ["requester", "router"])
@pytest.mark.asyncio
async def test_missing_joined_member_denies_scope(tmp_path: Path, absent: str) -> None:
    """Cached or invited users cannot replace actual joined membership."""
    client, config, paths, index, router, agent = picker_setup(tmp_path)
    users = {"requester": USER, "router": router, "agent": agent}
    client.joined_members.return_value = joined_response(*(user for name, user in users.items() if name != absent))
    assert (
        await validate_model_picker_scope(
            client=client,
            config=config,
            runtime_paths=paths,
            membership_index=index,
            room_id=ROOM,
            requester_user_id=USER,
            thread_id="$root",
        )
        == "not_joined"
    )
    client.joined_members.assert_awaited_once_with(ROOM)
    client.room_get_event.assert_not_awaited()


@pytest.mark.asyncio
async def test_joined_but_unauthorized_agent_does_not_grant_scope(tmp_path: Path) -> None:
    """Actual presence cannot bypass responder access rules."""
    client, config, paths, index, _, _ = picker_setup(tmp_path)
    config.agents["helper"].access = ResponderAccessConfig(current_room_members=False, users=["@someone:localhost"])
    assert (
        await validate_model_picker_scope(
            client=client,
            config=config,
            runtime_paths=paths,
            membership_index=index,
            room_id=ROOM,
            requester_user_id=USER,
            thread_id="$root",
        )
        == "no_addressable_agent"
    )


@pytest.mark.parametrize("decrypted", ["root", "child", "foreign", "unreadable"])
@pytest.mark.asyncio
async def test_encrypted_root_proof_uses_only_readable_content(tmp_path: Path, decrypted: str) -> None:
    """Outer encrypted relation hints cannot authorize an unreadable or non-root event."""
    client, config, paths, index, _, _ = picker_setup(tmp_path)
    source = encrypted("$root", sender=USER)
    source["room_id"] = ROOM
    source["content"]["m.relates_to"] = {"rel_type": "m.thread", "event_id": "$outer"}
    client.room_get_event.return_value = nio.RoomGetEventResponse.from_dict(source)
    client.olm = MagicMock()
    if decrypted == "unreadable":
        client.decrypt_event.side_effect = nio.EncryptionError("No key")
    else:
        clear = root_event()
        if decrypted == "child":
            clear = root_event(
                content={
                    "msgtype": "m.text",
                    "body": "child",
                    "m.relates_to": {"rel_type": "m.thread", "event_id": "$parent"},
                },
            )
        elif decrypted == "foreign":
            clear = root_event(room_id="!foreign:localhost")
        client.decrypt_event.return_value = clear
    scope = await validate_model_picker_scope(
        client=client,
        config=config,
        runtime_paths=paths,
        membership_index=index,
        room_id=ROOM,
        requester_user_id=USER,
        thread_id="$root",
    )
    expected = {"child": "not_thread_root", "foreign": "thread_root_unreadable", "unreadable": "thread_root_unreadable"}
    if decrypted == "root":
        assert isinstance(scope, ModelPickerScope)
    else:
        assert scope == expected[decrypted]
