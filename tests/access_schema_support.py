"""Shared builders for membership-access behavior tests."""

from __future__ import annotations

import time
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock

import nio

from mindroom.agent_reply_membership import AgentReplyMembershipIndex
from mindroom.config.access import ResponderAccessConfig
from mindroom.config.main import Config
from mindroom.constants import ROUTER_AGENT_NAME
from mindroom.matrix.state import MatrixState
from tests.matrix_state_helpers import save_matrix_state
from tests.runtime_fixture_helpers import bind_runtime_paths, runtime_paths_for, test_runtime_paths

if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Mapping, Sequence
    from pathlib import Path

    from mindroom.constants import RuntimePaths

OBSERVER_USER_ID = "@mindroom_router:example.com"


def membership_config(
    tmp_path: Path,
    *,
    administrators: Sequence[str] = (),
    room_defaults: Mapping[str, object] | None = None,
    rooms: Mapping[str, Mapping[str, object]] | None = None,
    agent_rooms: Sequence[str] = (),
    access: Mapping[str, object] | None = None,
    credential_managers: Sequence[str] = (),
) -> Config:
    """Build one runtime-bound membership-mode config with a ``talent`` agent."""
    agent: dict[str, object] = {
        "display_name": "Talent",
        "role": "Talent assistant",
        "rooms": list(agent_rooms),
        "credential_managers": list(credential_managers),
    }
    if access is not None:
        agent["access"] = dict(access)
    data: dict[str, object] = {
        "administrators": list(administrators),
        "agents": {"talent": agent},
    }
    if room_defaults is not None:
        data["room_defaults"] = dict(room_defaults)
    if rooms is not None:
        data["rooms"] = {room_key: dict(room) for room_key, room in rooms.items()}
    config = Config.model_validate(data)
    return bind_runtime_paths(config, test_runtime_paths(tmp_path))


def with_current_room_member_access(config: Config, *, enabled: bool = True) -> Config:
    """Return a config whose responders explicitly allow current-room members."""
    if not enabled:
        return config
    config.router.access = ResponderAccessConfig(current_room_members=True)
    for agent in config.agents.values():
        agent.access = ResponderAccessConfig(current_room_members=True)
    for team in config.teams.values():
        team.access = ResponderAccessConfig(current_room_members=True)
    return config


def with_responder_access(
    config: Config,
    entity_name: str,
    *,
    current_room_members: bool = False,
    members_of_rooms: Sequence[str] = (),
    users: Sequence[str] = (),
) -> Config:
    """Return a config with one named responder assigned an explicit access policy."""
    access = ResponderAccessConfig(
        current_room_members=current_room_members,
        members_of_rooms=list(members_of_rooms),
        users=list(users),
    )
    if entity_name == ROUTER_AGENT_NAME:
        config.router.access = access
    elif entity_name in config.agents:
        config.agents[entity_name].access = access
    else:
        config.teams[entity_name].access = access
    return config


def joined_members_response(room_id: str, *user_ids: str) -> nio.JoinedMembersResponse:
    """Return a joined-members response listing ``user_ids`` in ``room_id``."""
    return nio.JoinedMembersResponse(
        members=[nio.RoomMember(user_id, None, None) for user_id in user_ids],
        room_id=room_id,
    )


def joined_member_state_response(
    room_id: str,
    event_type: str,
    user_id: str,
    *,
    joined_users: Collection[str],
) -> nio.RoomGetStateEventResponse | nio.RoomGetStateEventError:
    """Answer a targeted membership lookup against the fake room's joined roster."""
    assert event_type == "m.room.member"
    if user_id not in joined_users:
        return nio.RoomGetStateEventError("No membership", "M_NOT_FOUND", room_id=room_id)
    return nio.RoomGetStateEventResponse({"membership": "join"}, event_type, user_id, room_id)


async def membership_index(
    config: Config,
    memberships_by_room_key: Mapping[str, set[str]],
    *,
    clock: Callable[[], float] = time.monotonic,
) -> AgentReplyMembershipIndex:
    """Build an authoritative ready membership index for configured grant rooms."""
    runtime_paths = runtime_paths_for(config)
    state = MatrixState.load(runtime_paths=runtime_paths)
    room_ids: dict[str, str] = {}
    for room_key in sorted(memberships_by_room_key):
        room_id = f"!{room_key}:example.com"
        room_ids[room_key] = room_id
        state.add_room(room_key, room_id, f"#{room_key}:example.com", room_key.title())
    save_matrix_state(state, runtime_paths)

    client = AsyncMock()
    client.joined_rooms.return_value = nio.JoinedRoomsResponse(rooms=list(room_ids.values()))
    client.joined_members.side_effect = [
        joined_members_response(room_ids[room_key], *sorted(memberships_by_room_key[room_key]))
        for room_key in sorted(memberships_by_room_key)
    ]
    index = AgentReplyMembershipIndex(clock=clock)
    await refresh_memberships(index, config, runtime_paths, client)
    return index


async def refresh_memberships(
    index: AgentReplyMembershipIndex,
    config: Config,
    runtime_paths: RuntimePaths,
    client: nio.AsyncClient | AsyncMock,
    *,
    observer_user_id: str | None = None,
) -> None:
    """Refresh ``index`` with ``client`` as its only observing account, under ``observer_user_id`` when given.

    A mock client without a Matrix ID of its own observes as ``OBSERVER_USER_ID``.
    """
    if observer_user_id is not None or not isinstance(getattr(client, "user_id", None), str):
        client.user_id = observer_user_id or OBSERVER_USER_ID
    await index.refresh(
        config,
        runtime_paths,
        lambda: ([client], lambda _room_id, user_ids: min(user_ids, default=None), True),
    )


def unresolved_membership_index(config: Config) -> AgentReplyMembershipIndex:
    """Build an index whose configured grant room has no authoritative identity."""
    index = AgentReplyMembershipIndex()
    index.invalidate(config, reason="test_unresolved_room")
    return index


def member_event(
    user_id: str,
    membership: str,
    previous: str | None = None,
    *,
    sender: str | None = None,
    event_id: str | None = None,
) -> nio.RoomMemberEvent:
    """Build one membership event, with the earlier membership in ``unsigned`` when given."""
    source: dict[str, object] = {
        "type": "m.room.member",
        "event_id": event_id or f"${membership}-{user_id}",
        "origin_server_ts": 1,
        "sender": sender or user_id,
        "state_key": user_id,
        "content": {"membership": membership},
    }
    if previous is not None:
        source["unsigned"] = {"prev_content": {"membership": previous}}
    event = nio.RoomMemberEvent.from_dict(source)
    assert isinstance(event, nio.RoomMemberEvent)
    return event
