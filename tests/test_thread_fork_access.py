"""Tests for the fail-closed cross-room thread fork authorization gate."""

from __future__ import annotations

import asyncio
import json
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, MagicMock, call
from urllib.parse import parse_qs, unquote, urlsplit

import nio
import pytest

from mindroom.config.agent import AgentConfig
from mindroom.config.auth import AuthorizationConfig
from mindroom.config.main import Config
from mindroom.config.matrix import MatrixSyncConfig
from mindroom.config.models import ModelConfig
from mindroom.constants import FORK_CONTENT_KEY, ORIGINAL_SENDER_KEY, RuntimePaths
from mindroom.contacts.store import ContactParty, ContactRecord, ContactSide, update_contacts
from mindroom.matrix.client_session import _RoomStateResponse
from mindroom.matrix.state import MatrixState
from mindroom.matrix.thread_diagnostics import is_thread_history_degraded
from mindroom.matrix.thread_fork_access import authorize_cross_room_fork_access
from mindroom.matrix.thread_forks import CrossRoomForkDecision, CrossRoomForkHop, with_fork_prefix
from mindroom.matrix.thread_history_result import thread_history_result
from tests.conftest import bind_runtime_paths, make_visible_message, test_runtime_paths
from tests.matrix_state_helpers import room_state_from_room, save_matrix_state

if TYPE_CHECKING:
    from pathlib import Path

    from mindroom.matrix.conversation_reads import ConversationReader
    from mindroom.matrix.thread_forks import CrossRoomForkAuthorization

_SOURCE = "!source:localhost"
_TARGET = "!target:localhost"
_AGENT = "@mindroom_general:localhost"
_OTHER_AGENT = "@mindroom_neon:localhost"
_ALICE = "@alice:localhost"
_ALICE_BRIDGE = "@alice_tg:localhost"
_BOB = "@bob:localhost"
_BOT_ACCOUNT = "@bridge_bot:localhost"
_OUTPUT = "!output:localhost"


def _setup(
    tmp_path: Path,
    *,
    sync_mode: str = "classic",
    persist_other_agent: bool = True,
) -> tuple[Config, RuntimePaths]:
    paths = test_runtime_paths(tmp_path)
    config = bind_runtime_paths(
        Config(
            models={"default": ModelConfig(provider="openai", id="gpt-4o-mini")},
            agents={
                "general": AgentConfig(display_name="General", rooms=[_SOURCE, _TARGET]),
                "neon": AgentConfig(display_name="Neon", rooms=[_TARGET]),
            },
            authorization=AuthorizationConfig(
                aliases={_ALICE: [_ALICE_BRIDGE]},
            ),
            bot_accounts=[_BOT_ACCOUNT],
            matrix_sync=MatrixSyncConfig(mode=sync_mode),  # type: ignore[arg-type]
        ),
        paths,
    )
    if not persist_other_agent:
        state = MatrixState.load(runtime_paths=paths)
        state.accounts.pop("agent_neon", None)
        save_matrix_state(state, paths)
    return config, paths


def _room(
    room_id: str,
    *,
    joined: tuple[str, ...] = (_AGENT, _ALICE),
    invited: tuple[str, ...] = (),
    encrypted: bool = False,
    history_visibility: str = "shared",
    members_synced: bool = True,
    invited_member_count: int | None = None,
) -> nio.MatrixRoom:
    room = nio.MatrixRoom(room_id, _AGENT)
    room.encrypted = encrypted
    room.history_visibility = history_visibility
    room.members_synced = members_synced
    for user_id in joined:
        room.add_member(user_id, user_id, None)
    for user_id in invited:
        room.add_member(user_id, user_id, None, invited=True)
    if invited_member_count is not None:
        room.summary = nio.RoomSummary(
            invited_member_count=invited_member_count,
            joined_member_count=len(joined),
        )
    return room


def _client(rooms: dict[str, nio.MatrixRoom], *, user_id: str = _AGENT) -> AsyncMock:
    client = AsyncMock(spec=nio.AsyncClient)
    client.user_id = user_id
    client.rooms = rooms
    client.olm = MagicMock()
    client.joined_members = AsyncMock(return_value=nio.JoinedMembersError("forbidden"))

    async def _room_state(room_id: str) -> nio.RoomGetStateResponse | nio.RoomGetStateError:
        if room_id not in rooms:
            return nio.RoomGetStateError("forbidden")
        return room_state_from_room(rooms[room_id])

    client.room_get_state = AsyncMock(side_effect=_room_state)
    client.room_get_state_event = AsyncMock(return_value=nio.RoomGetStateEventError("forbidden"))
    return client


def _serve_room_state(
    client: AsyncMock,
    room_id: str,
    response: nio.RoomGetStateResponse | nio.RoomGetStateError | Exception,
) -> None:
    """Override a room's response without changing any other room's state."""
    previous = client.room_get_state

    async def read(requested_room: str) -> nio.RoomGetStateResponse | nio.RoomGetStateError:
        if requested_room != room_id:
            return await previous(requested_room)
        if isinstance(response, Exception):
            raise response
        return response

    client.room_get_state = AsyncMock(side_effect=read)


def _hop(
    *,
    target_room_id: str = _TARGET,
    child_room_id: str = _TARGET,
    parent_room_id: str = _SOURCE,
    sender: str = _ALICE,
    content: dict[str, object] | None = None,
) -> CrossRoomForkHop:
    return CrossRoomForkHop(
        target_room_id=target_room_id,
        child_room_id=child_room_id,
        parent_room_id=parent_room_id,
        fork_root=make_visible_message(event_id="$fork_root", sender=sender, content=content),
        fork_point_event_id="$fork_point",
    )


def _member_state_event(
    user_id: str,
    *,
    membership: str,
    origin_server_ts: int,
    replaces_state: str | None = None,
) -> dict[str, object]:
    event: dict[str, object] = {
        "type": "m.room.member",
        "state_key": user_id,
        "sender": user_id,
        "origin_server_ts": origin_server_ts,
        "content": {"membership": membership},
    }
    if replaces_state is not None:
        event["unsigned"] = {"replaces_state": replaces_state}
    return event


@pytest.mark.asyncio
async def test_cross_room_fork_denies_a_dropped_parent_history_policy(tmp_path: Path) -> None:
    """A parent snapshot with an invalid policy cannot be mistaken for default shared history."""
    config, paths = _setup(tmp_path)
    client = _client({_SOURCE: _room(_SOURCE), _TARGET: _room(_TARGET)})
    members = [
        {**_member_state_event(user_id, membership="join", origin_server_ts=0), "event_id": f"$join-{index}"}
        for index, user_id in enumerate((_AGENT, _ALICE))
    ]
    policy = {
        "type": "m.room.history_visibility",
        "state_key": "",
        "sender": _ALICE,
        "event_id": "$policy",
        "content": {"history_visibility": "joined"},
    }
    response = _RoomStateResponse.from_dict([*members, policy], _SOURCE)
    assert isinstance(response, nio.RoomGetStateResponse)
    assert response.has_invalid_history_state
    assert response.events == members
    client.room_get_state = AsyncMock(return_value=response)
    auth = await authorize_cross_room_fork_access(
        client=client,
        config=config,
        runtime_paths=paths,
        hop=_hop(),
        requester_id=_ALICE,
        nonblocking=False,
    )
    assert auth.decision is CrossRoomForkDecision.DENIED


@pytest.mark.asyncio
async def test_nonblocking_always_defers_without_matrix_calls(tmp_path: Path) -> None:
    """Any cross-room hop in nonblocking mode defers immediately to the single strict policy path."""
    config, paths = _setup(tmp_path)
    source = _room(_SOURCE, joined=(_AGENT, _ALICE))
    target = _room(_TARGET, joined=(_AGENT, _ALICE))
    client = _client({_SOURCE: source, _TARGET: target})

    for requester_id in (_ALICE, _BOB, None):
        auth = await authorize_cross_room_fork_access(
            client=client,
            config=config,
            runtime_paths=paths,
            hop=_hop(),
            requester_id=requester_id,
            nonblocking=True,
            target_room=target,
        )
        assert auth.decision is CrossRoomForkDecision.DEFERRED
        assert auth.allow_segment is None
    client.room_get_state.assert_not_awaited()
    client.room_get_state_event.assert_not_awaited()
    client.joined_members.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("source_encrypted", "target_encrypted"),
    [(False, False), (False, True), (True, True)],
)
async def test_authorized_encryption_and_audience_subset_allowed(
    tmp_path: Path,
    source_encrypted: bool,
    target_encrypted: bool,
) -> None:
    """Matching or upgraded encryption with subset audience (ignoring persisted managed entities) is ALLOWED."""
    config, paths = _setup(tmp_path)
    source = _room(_SOURCE, joined=(_AGENT, _ALICE, _BOB, _BOT_ACCOUNT), encrypted=source_encrypted)
    target = _room(
        _TARGET,
        joined=(_AGENT, _OTHER_AGENT, _BOT_ACCOUNT, _ALICE_BRIDGE),
        invited=(_BOB,),
        encrypted=target_encrypted,
    )
    client = _client({_SOURCE: source, _TARGET: target})

    auth = await authorize_cross_room_fork_access(
        client=client,
        config=config,
        runtime_paths=paths,
        hop=_hop(sender=_ALICE_BRIDGE),
        requester_id=_ALICE_BRIDGE,
        nonblocking=False,
        target_room=target,
    )
    assert auth.decision is CrossRoomForkDecision.ALLOWED


@pytest.mark.asyncio
async def test_unpersisted_generated_username_is_not_exempt_from_parent_membership(tmp_path: Path) -> None:
    """An unowned account matching a generated agent username is never exempted from parent-room membership."""
    config, paths = _setup(tmp_path, persist_other_agent=False)
    source = _room(_SOURCE, joined=(_AGENT, _ALICE))
    target = _room(_TARGET, joined=(_AGENT, _OTHER_AGENT, _ALICE))
    client = _client({_SOURCE: source, _TARGET: target})

    # `neon` has no persisted account, so `@mindroom_neon:localhost` is NOT exempted -> DENIED.
    auth_unpersisted = await authorize_cross_room_fork_access(
        client=client,
        config=config,
        runtime_paths=paths,
        hop=_hop(),
        requester_id=_ALICE,
        nonblocking=False,
    )
    assert auth_unpersisted.decision is CrossRoomForkDecision.DENIED

    # When `neon` is persisted under a renamed account, ONLY the persisted account is exempted;
    # the unowned synthetic `@mindroom_neon:localhost` still fails closed!
    state = MatrixState.load(runtime_paths=paths)
    state.add_account("agent_neon", "renamed_neon", "pw", domain="localhost")
    save_matrix_state(state, paths)

    auth_synthetic = await authorize_cross_room_fork_access(
        client=client,
        config=config,
        runtime_paths=paths,
        hop=_hop(),
        requester_id=_ALICE,
        nonblocking=False,
    )
    assert auth_synthetic.decision is CrossRoomForkDecision.DENIED

    target_with_persisted = _room(_TARGET, joined=(_AGENT, "@renamed_neon:localhost", _ALICE))
    client_persisted = _client({_SOURCE: source, _TARGET: target_with_persisted})
    auth_persisted = await authorize_cross_room_fork_access(
        client=client_persisted,
        config=config,
        runtime_paths=paths,
        hop=_hop(),
        requester_id=_ALICE,
        nonblocking=False,
    )
    assert auth_persisted.decision is CrossRoomForkDecision.ALLOWED


@pytest.mark.asyncio
async def test_encrypted_source_to_unencrypted_target_and_unknown_encryption_denied(tmp_path: Path) -> None:
    """Encrypted -> unencrypted and unknown encryption states fail closed."""
    config, paths = _setup(tmp_path)
    source = _room(_SOURCE, encrypted=True)
    target = _room(_TARGET, encrypted=False)
    client = _client({_SOURCE: source, _TARGET: target})

    assert (
        await authorize_cross_room_fork_access(
            client=client,
            config=config,
            runtime_paths=paths,
            hop=_hop(),
            requester_id=_ALICE,
            nonblocking=False,
        )
    ).decision is CrossRoomForkDecision.DENIED

    # Unknown target encryption when target room is not cached and state fetch errors.
    client_uncached_target = _client({_SOURCE: _room(_SOURCE, encrypted=False)})
    assert (
        await authorize_cross_room_fork_access(
            client=client_uncached_target,
            config=config,
            runtime_paths=paths,
            hop=_hop(),
            requester_id=_ALICE,
            nonblocking=False,
        )
    ).decision is CrossRoomForkDecision.DENIED


@pytest.mark.asyncio
@pytest.mark.parametrize("contact_room_id", [_SOURCE, _TARGET])
async def test_contact_room_source_or_target_denied(tmp_path: Path, contact_room_id: str) -> None:
    """Contact rooms are never allowed as cross-room fork source or target."""
    config, paths = _setup(tmp_path)
    record = ContactRecord(
        id="c1",
        status="active",
        requester=ContactParty(kind="agent", id="general", owner=_ALICE),
        target=ContactParty(kind="person", id=_BOB, owner=_BOB),
        reason="test",
        requester_side=ContactSide(),
        target_side=ContactSide(),
        origin_room_id="!origin:localhost",
        origin_thread_id=None,
        room_id=contact_room_id,
    )
    update_contacts(paths, lambda book: book.contacts.append(record))
    client = _client({_SOURCE: _room(_SOURCE), _TARGET: _room(_TARGET)})

    assert (
        await authorize_cross_room_fork_access(
            client=client,
            config=config,
            runtime_paths=paths,
            hop=_hop(),
            requester_id=_ALICE,
            nonblocking=False,
        )
    ).decision is CrossRoomForkDecision.DENIED


@pytest.mark.asyncio
async def test_agent_not_joined_to_parent_room_denied(tmp_path: Path) -> None:
    """Reading agent must be currently joined to parent room."""
    config, paths = _setup(tmp_path)

    # Parent absent from client.rooms and joined_members fails.
    client_missing = _client({_TARGET: _room(_TARGET)})
    assert (
        await authorize_cross_room_fork_access(
            client=client_missing,
            config=config,
            runtime_paths=paths,
            hop=_hop(),
            requester_id=_ALICE,
            nonblocking=False,
        )
    ).decision is CrossRoomForkDecision.DENIED

    # Parent in client.rooms but agent not in joined members.
    client_stale = _client({_SOURCE: _room(_SOURCE, joined=(_ALICE,)), _TARGET: _room(_TARGET)})
    assert (
        await authorize_cross_room_fork_access(
            client=client_stale,
            config=config,
            runtime_paths=paths,
            hop=_hop(),
            requester_id=_ALICE,
            nonblocking=False,
        )
    ).decision is CrossRoomForkDecision.DENIED


@pytest.mark.asyncio
@pytest.mark.parametrize("requester_id", [None, _AGENT, _BOT_ACCOUNT, _BOB])
async def test_requester_validation_and_membership_denied(tmp_path: Path, requester_id: str | None) -> None:
    """Missing, non-human, or unjoined human requesters fail closed."""
    config, paths = _setup(tmp_path)
    client = _client({_SOURCE: _room(_SOURCE, joined=(_AGENT, _ALICE)), _TARGET: _room(_TARGET)})

    assert (
        await authorize_cross_room_fork_access(
            client=client,
            config=config,
            runtime_paths=paths,
            hop=_hop(),
            requester_id=requester_id,
            nonblocking=False,
        )
    ).decision is CrossRoomForkDecision.DENIED


@pytest.mark.asyncio
async def test_fork_root_author_checks_and_original_sender_trust(tmp_path: Path) -> None:
    """Fork root author must be a joined human; ORIGINAL_SENDER_KEY is only trusted from managed senders."""
    config, paths = _setup(tmp_path)
    client = _client(
        {
            _SOURCE: _room(_SOURCE, joined=(_AGENT, _ALICE)),
            _TARGET: _room(_TARGET, joined=(_AGENT, _ALICE)),
        },
    )

    # Unjoined human author spoofing ORIGINAL_SENDER_KEY of joined Alice -> DENIED.
    assert (
        await authorize_cross_room_fork_access(
            client=client,
            config=config,
            runtime_paths=paths,
            hop=_hop(sender=_BOB, content={ORIGINAL_SENDER_KEY: _ALICE}),
            requester_id=_ALICE,
            nonblocking=False,
        )
    ).decision is CrossRoomForkDecision.DENIED

    # Trusted managed relay without ORIGINAL_SENDER_KEY -> DENIED.
    assert (
        await authorize_cross_room_fork_access(
            client=client,
            config=config,
            runtime_paths=paths,
            hop=_hop(sender=_AGENT),
            requester_id=_ALICE,
            nonblocking=False,
        )
    ).decision is CrossRoomForkDecision.DENIED

    # Trusted managed relay with joined human ORIGINAL_SENDER_KEY -> ALLOWED.
    assert (
        await authorize_cross_room_fork_access(
            client=client,
            config=config,
            runtime_paths=paths,
            hop=_hop(sender=_AGENT, content={ORIGINAL_SENDER_KEY: _ALICE}),
            requester_id=_ALICE,
            nonblocking=False,
        )
    ).decision is CrossRoomForkDecision.ALLOWED

    # Same-room ancestor edge inside _SOURCE (child_room_id == parent_room_id) does not require old author membership.
    assert (
        await authorize_cross_room_fork_access(
            client=client,
            config=config,
            runtime_paths=paths,
            hop=_hop(child_room_id=_SOURCE, parent_room_id=_SOURCE, sender=_BOB),
            requester_id=_ALICE,
            nonblocking=False,
        )
    ).decision is CrossRoomForkDecision.ALLOWED


@pytest.mark.asyncio
async def test_audience_boundary_denies_joined_outsider_invited_outsider_and_world_readable(tmp_path: Path) -> None:
    """Target room with any outsider human (joined or invited) or world_readable history fails closed."""
    config, paths = _setup(tmp_path)
    source = _room(_SOURCE, joined=(_AGENT, _ALICE))

    for target in (
        _room(_TARGET, joined=(_AGENT, _ALICE, _BOB)),
        _room(_TARGET, joined=(_AGENT, _ALICE), invited=(_BOB,)),
        _room(_TARGET, joined=(_AGENT, _ALICE), history_visibility="world_readable"),
    ):
        client = _client({_SOURCE: source, _TARGET: target})
        assert (
            await authorize_cross_room_fork_access(
                client=client,
                config=config,
                runtime_paths=paths,
                hop=_hop(),
                requester_id=_ALICE,
                nonblocking=False,
            )
        ).decision is CrossRoomForkDecision.DENIED


@pytest.mark.asyncio
@pytest.mark.parametrize(("room_id", "invited"), [(_TARGET, False), (_OUTPUT, True)])
async def test_synced_destination_cache_cannot_omit_a_server_member(
    tmp_path: Path,
    room_id: str,
    *,
    invited: bool,
) -> None:
    """Even a fully synced target or output may be missing a more recent join or invite."""
    config, paths = _setup(tmp_path)
    server_rooms = {key: _room(key) for key in (_SOURCE, _TARGET, _OUTPUT)}
    server_rooms[room_id].add_member(_BOB, None, None, invited=invited)
    client = _client(server_rooms)
    client.rooms = {key: _room(key) for key in server_rooms}

    auth = await authorize_cross_room_fork_access(
        client=client,
        config=config,
        runtime_paths=paths,
        hop=_hop(),
        requester_id=_ALICE,
        nonblocking=False,
        output_room_id=_OUTPUT,
    )
    assert auth.decision is CrossRoomForkDecision.DENIED


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("server_parent", "server_target", "cached_parent", "cached_target", "decision"),
    [
        (True, False, False, False, CrossRoomForkDecision.DENIED),
        (True, True, True, False, CrossRoomForkDecision.DENIED),
        (False, False, True, False, CrossRoomForkDecision.DENIED),
        (True, False, True, True, CrossRoomForkDecision.DENIED),
        (True, True, False, None, CrossRoomForkDecision.ALLOWED),
    ],
)
async def test_authoritative_encryption_with_stale_cache(
    tmp_path: Path,
    *,
    server_parent: bool,
    server_target: bool,
    cached_parent: bool,
    cached_target: bool | None,
    decision: CrossRoomForkDecision,
) -> None:
    """The parent uses the stricter view, and a destination known to the sender must agree with the server."""
    config, paths = _setup(tmp_path)
    client = _client(
        {_SOURCE: _room(_SOURCE, encrypted=server_parent), _TARGET: _room(_TARGET, encrypted=server_target)},
    )
    client.rooms = {_SOURCE: _room(_SOURCE, encrypted=cached_parent)}
    if cached_target is not None:
        client.rooms[_TARGET] = _room(_TARGET, encrypted=cached_target)
    client.olm = None  # The ordinary sender still refuses encrypted sends without local E2EE support.
    auth = await authorize_cross_room_fork_access(
        client=client,
        config=config,
        runtime_paths=paths,
        hop=_hop(),
        requester_id=_ALICE,
        nonblocking=False,
    )
    assert auth.decision is decision


@pytest.mark.asyncio
async def test_non_managed_bot_in_target_must_be_in_parent(tmp_path: Path) -> None:
    """Non-managed bots (configured bot_accounts or unknown external relays) are checked as room audience."""
    config, paths = _setup(tmp_path)
    source = _room(_SOURCE, joined=(_AGENT, _ALICE))

    for bot_id in (_BOT_ACCOUNT, "@external_relay:localhost"):
        target_with_bot = _room(_TARGET, joined=(_AGENT, _OTHER_AGENT, _ALICE, bot_id))
        client = _client({_SOURCE: source, _TARGET: target_with_bot})
        assert (
            await authorize_cross_room_fork_access(
                client=client,
                config=config,
                runtime_paths=paths,
                hop=_hop(),
                requester_id=_ALICE,
                nonblocking=False,
            )
        ).decision is CrossRoomForkDecision.DENIED

        # Once the same non-managed bot is also joined in source, the hop is ALLOWED.
        source_with_bot = _room(_SOURCE, joined=(_AGENT, _ALICE, bot_id))
        client_both = _client({_SOURCE: source_with_bot, _TARGET: target_with_bot})
        assert (
            await authorize_cross_room_fork_access(
                client=client_both,
                config=config,
                runtime_paths=paths,
                hop=_hop(),
                requester_id=_ALICE,
                nonblocking=False,
            )
        ).decision is CrossRoomForkDecision.ALLOWED


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["world_readable", "malformed_member", "dropped_policy", "error", "transport"])
async def test_destination_requires_valid_authoritative_state(tmp_path: Path, failure: str) -> None:
    """A synced cache cannot substitute for unknown, unsafe, or invalid destination state."""
    config, paths = _setup(tmp_path, sync_mode="sliding")
    client = _client({_SOURCE: _room(_SOURCE), _TARGET: _room(_TARGET)})
    member = {**_member_state_event(_ALICE, membership="join", origin_server_ts=0), "event_id": "$member"}
    policy = {
        "type": "m.room.history_visibility",
        "state_key": "",
        "sender": _ALICE,
        "event_id": "$policy",
        "origin_server_ts": 0,
        "content": {"history_visibility": "world_readable"},
    }
    match failure:
        case "world_readable":
            response = nio.RoomGetStateResponse([member, policy], _TARGET)
        case "malformed_member":
            response = nio.RoomGetStateResponse([member, {**member, "state_key": _BOB, "content": []}], _TARGET)
        case "dropped_policy":
            del policy["origin_server_ts"]
            response = _RoomStateResponse.from_dict([member, policy], _TARGET)
        case "error":
            response = nio.RoomGetStateError("forbidden")
        case _:
            response = OSError("state unavailable")
    _serve_room_state(client, _TARGET, response)
    auth = await authorize_cross_room_fork_access(
        client=client,
        config=config,
        runtime_paths=paths,
        hop=_hop(),
        requester_id=_ALICE,
        nonblocking=False,
    )
    assert auth.decision is CrossRoomForkDecision.DENIED
    assert client.room_get_state.await_args_list == [call(_SOURCE), call(_TARGET)]


@pytest.mark.asyncio
@pytest.mark.parametrize("room_id", [_TARGET, _OUTPUT])
@pytest.mark.parametrize("snapshot", ["name_only", "no_policy", "departed"])
async def test_destination_requires_current_membership_and_visibility(
    tmp_path: Path,
    room_id: str,
    snapshot: str,
) -> None:
    """Neither partial state nor state as of the bot's departure establishes the live audience."""
    config, paths = _setup(tmp_path)
    client = _client({key: _room(key) for key in (_SOURCE, _TARGET, _OUTPUT)})
    if snapshot == "name_only":
        events = [{"type": "m.room.name", "state_key": "", "content": {"name": "Destination"}}]
    elif snapshot == "no_policy":
        events = [_member_state_event(_AGENT, membership="join", origin_server_ts=0)]
    else:
        events = [
            {"type": "m.room.create", "state_key": "", "content": {}},
            _member_state_event(_AGENT, membership="leave", origin_server_ts=0),
            _member_state_event(_ALICE, membership="join", origin_server_ts=0),
        ]
    _serve_room_state(client, room_id, nio.RoomGetStateResponse(events, room_id))
    auth = await authorize_cross_room_fork_access(
        client=client,
        config=config,
        runtime_paths=paths,
        hop=_hop(),
        requester_id=_ALICE,
        nonblocking=False,
        output_room_id=_OUTPUT,
    )
    assert auth.decision is CrossRoomForkDecision.DENIED


@pytest.mark.asyncio
@pytest.mark.parametrize("dropped", [False, True])
async def test_invalid_parent_encryption_is_not_treated_as_clear(tmp_path: Path, *, dropped: bool) -> None:
    """Reject bad encryption entries, whether surfaced in the snapshot or dropped by its decoder."""
    config, paths = _setup(tmp_path)
    client = _client({_SOURCE: _room(_SOURCE), _TARGET: _room(_TARGET)})
    members = [
        {**_member_state_event(user_id, membership="join", origin_server_ts=0), "event_id": f"$join-{index}"}
        for index, user_id in enumerate((_AGENT, _ALICE))
    ]
    encryption = {"type": "m.room.encryption", "state_key": "", "content": None}
    response = (
        _RoomStateResponse.from_dict([*members, encryption], _SOURCE)
        if dropped
        else nio.RoomGetStateResponse([*members, encryption], _SOURCE)
    )
    _serve_room_state(client, _SOURCE, response)
    auth = await authorize_cross_room_fork_access(
        client=client,
        config=config,
        runtime_paths=paths,
        hop=_hop(),
        requester_id=_ALICE,
        nonblocking=False,
    )
    assert auth.decision is CrossRoomForkDecision.DENIED


@pytest.mark.asyncio
async def test_output_room_checked_independently_from_fork_target_room(tmp_path: Path) -> None:
    """When output_room_id differs from hop.target_room_id, encryption, visibility, and audience check output_room_id."""
    config, paths = _setup(tmp_path)
    output_room_id = "!output-c:localhost"
    source = _room(_SOURCE, joined=(_AGENT, _ALICE), encrypted=True)
    target_b = _room(_TARGET, joined=(_AGENT, _ALICE), encrypted=True)

    # Unencrypted output room C -> DENIED even though target B is encrypted.
    client_unenc = _client(
        {
            _SOURCE: source,
            _TARGET: target_b,
            output_room_id: _room(output_room_id, joined=(_AGENT, _ALICE), encrypted=False),
        },
    )
    assert (
        await authorize_cross_room_fork_access(
            client=client_unenc,
            config=config,
            runtime_paths=paths,
            hop=_hop(),
            requester_id=_ALICE,
            nonblocking=False,
            target_room=target_b,
            output_room_id=output_room_id,
            output_room=client_unenc.rooms[output_room_id],
        )
    ).decision is CrossRoomForkDecision.DENIED

    # Output room C has an outsider -> DENIED even though target B only has Alice.
    client_outsider = _client(
        {
            _SOURCE: source,
            _TARGET: target_b,
            output_room_id: _room(output_room_id, joined=(_AGENT, _ALICE, _BOB), encrypted=True),
        },
    )
    assert (
        await authorize_cross_room_fork_access(
            client=client_outsider,
            config=config,
            runtime_paths=paths,
            hop=_hop(),
            requester_id=_ALICE,
            nonblocking=False,
            target_room=target_b,
            output_room_id=output_room_id,
            output_room=client_outsider.rooms[output_room_id],
        )
    ).decision is CrossRoomForkDecision.DENIED

    # Output room C is world_readable -> DENIED.
    client_world = _client(
        {
            _SOURCE: source,
            _TARGET: target_b,
            output_room_id: _room(
                output_room_id,
                joined=(_AGENT, _ALICE),
                encrypted=True,
                history_visibility="world_readable",
            ),
        },
    )
    assert (
        await authorize_cross_room_fork_access(
            client=client_world,
            config=config,
            runtime_paths=paths,
            hop=_hop(),
            requester_id=_ALICE,
            nonblocking=False,
            target_room=target_b,
            output_room_id=output_room_id,
            output_room=client_world.rooms[output_room_id],
        )
    ).decision is CrossRoomForkDecision.DENIED

    # Output room C is encrypted, private, and subset audience -> ALLOWED.
    client_ok = _client(
        {
            _SOURCE: source,
            _TARGET: target_b,
            output_room_id: _room(output_room_id, joined=(_AGENT, _ALICE), encrypted=True),
        },
    )
    assert (
        await authorize_cross_room_fork_access(
            client=client_ok,
            config=config,
            runtime_paths=paths,
            hop=_hop(),
            requester_id=_ALICE,
            nonblocking=False,
            target_room=target_b,
            output_room_id=output_room_id,
            output_room=client_ok.rooms[output_room_id],
        )
    ).decision is CrossRoomForkDecision.ALLOWED


@pytest.mark.asyncio
async def test_initial_shared_visibility_is_the_only_full_history_fast_path(tmp_path: Path) -> None:
    """Without a creation event, the fork still needs membership proof for its parent prefix."""
    config, paths = _setup(tmp_path)
    client = _client({_SOURCE: _room(_SOURCE), _TARGET: _room(_TARGET)})

    async def authorize() -> CrossRoomForkAuthorization:
        return await authorize_cross_room_fork_access(
            client=client,
            config=config,
            runtime_paths=paths,
            hop=_hop(),
            requester_id=_ALICE,
            nonblocking=False,
        )

    auth = await authorize()
    assert auth.decision is CrossRoomForkDecision.ALLOWED
    assert auth.allow_segment is None
    assert client.room_get_state.await_args_list == [call(_SOURCE), call(_TARGET)]
    client.room_get_event.assert_not_awaited()

    # Without m.room.create, absence of the policy event does not prove the room always used shared history.
    _serve_room_state(
        client,
        _SOURCE,
        nio.RoomGetStateResponse(
            [
                _member_state_event(_AGENT, membership="join", origin_server_ts=0),
                _member_state_event(_ALICE, membership="join", origin_server_ts=2000),
            ],
            _SOURCE,
        ),
    )
    auth = await authorize()
    assert auth.allow_segment is not None
    assert (
        await auth.allow_segment(
            [
                make_visible_message(event_id="$p1", sender=_AGENT, timestamp=1000, body="earlier"),
            ],
        )
        is CrossRoomForkDecision.DENIED
    )
    assert client.room_get_state.await_args_list == [call(_SOURCE), call(_TARGET)]


@pytest.mark.asyncio
@pytest.mark.parametrize("visibility", ["shared", "invited", "joined"])
@pytest.mark.parametrize("join_timestamp", [1400, 1500])
@pytest.mark.parametrize("tuwunel", [False, True])
async def test_parent_membership_is_checked_at_each_original_and_edit(  # noqa: PLR0915 - exercise the whole fork path
    tmp_path: Path,
    visibility: str,
    join_timestamp: int,
    tuwunel: bool,
) -> None:
    """A later join does not authorize a message with a tied or apparently later timestamp."""
    config, paths = _setup(tmp_path)
    client = _client({key: _room(key, joined=(_AGENT, _ALICE, _BOB)) for key in (_SOURCE, _TARGET)})
    agent = _member_state_event(_AGENT, membership="join", origin_server_ts=0)
    alice = _member_state_event(_ALICE, membership="join", origin_server_ts=1000)
    bob = _member_state_event(_BOB, membership="join", origin_server_ts=join_timestamp)
    current = [agent, alice, bob]
    _serve_room_state(
        client,
        _SOURCE,
        nio.RoomGetStateResponse(
            [
                {
                    "type": "m.room.history_visibility",
                    "state_key": "",
                    "origin_server_ts": 500,
                    "content": {"history_visibility": visibility},
                },
                *current,
            ],
            _SOURCE,
        ),
    )
    fork = make_visible_message(
        event_id="$fork",
        sender=_ALICE,
        content={FORK_CONTENT_KEY: {"room_id": _SOURCE, "thread_id": "$p1", "event_id": "$p2"}},
    )
    root = make_visible_message(event_id="$p1", sender=_ALICE, timestamp=1500, body="original")
    reply = make_visible_message(event_id="$p2", thread_id="$p1", sender=_ALICE, timestamp=2500, body="reply")
    reply.latest_event_id = "$edit"
    reply.edited_timestamp = 2600
    read_thread = AsyncMock(return_value=thread_history_result([root, reply], is_full_history=True))

    async def read_fork() -> list[str]:
        result = await with_fork_prefix(
            thread_history_result([fork], is_full_history=True),
            room_id=_TARGET,
            thread_id="$fork",
            read_thread=read_thread,
            authorize_cross_room=lambda hop: authorize_cross_room_fork_access(
                client=client,
                config=config,
                runtime_paths=paths,
                hop=hop,
                requester_id=_ALICE,
                nonblocking=False,
            ),
            logger=MagicMock(),
        )
        assert result.is_full_history
        assert not is_thread_history_degraded(result)
        return [message.event_id for message in result]

    anchors = {"$p1": 20, "$p2": 21, "$edit": 22}
    historical = dict.fromkeys(anchors, current)
    later_events: list[dict[str, object]] = []
    membership_at_event = "join"

    async def read(method: str, path: str, **_kwargs: object) -> MagicMock:
        uri = urlsplit(path)
        query = parse_qs(uri.query)
        assert method == "GET"
        if path == "/_matrix/client/versions":
            return _json_response(
                {"net.zemos.msc4383.server": {"name": "Tuwunel", "version": "2.1.0-mindroom.9"}} if tuwunel else {},
            )
        if uri.path == nio.Api._build_path(["rooms", _SOURCE, "members"]):
            assert tuwunel
            assert query["membership"] == ["join"]
            count = int(query["at"][0]) + 1
            anchor = next(key for key, value in anchors.items() if value == count)
            if membership_at_event == "leave":
                return _json_response({}, status=404)  # No historical state at the anchor.
            return _json_response({"chunk": historical[anchor]})
        assert query["limit"] == ["0"]
        if tuwunel:
            assert json.loads(query["filter"][0]) == {"lazy_load_members": True}
        event_id = unquote(uri.path.rsplit("/", 1)[-1])
        assert uri.path.startswith(nio.Api._build_path(["rooms", _SOURCE, "context"]) + "/")
        snapshot: dict[str, object] = {
            "event": {"event_id": event_id},
            "state": current if tuwunel else historical[event_id],
        }
        if tuwunel:
            snapshot.update(start=str(anchors[event_id]), end=str(anchors[event_id] + 1))
        else:
            snapshot["event"] = {"event_id": event_id, "unsigned": {"membership": membership_at_event}}
        if later_events:
            snapshot["events_after"] = later_events
        return _json_response(snapshot)

    client.access_token = ""
    client.send = AsyncMock(side_effect=read)

    historical["$p1"] = [alice, _member_state_event(_BOB, membership="invite", origin_server_ts=1000)]
    assert await read_fork() == ["$fork"]
    assert client.room_get_state.await_args_list == [call(_SOURCE), call(_TARGET)]

    historical["$p1"] = [alice, bob]
    if tuwunel:
        assert await read_fork() == ["$fork"]  # The reader was not joined in the members snapshot.
    historical["$p1"] = current
    assert await read_fork() == ["$p1", "$p2", "$fork"]

    # Having read the original does not authorize a replacement sent while someone was absent.
    historical["$edit"] = [agent, alice]
    assert await read_fork() == ["$fork"]

    historical["$edit"] = current
    later_events.append({"event_id": "$later"})
    assert await read_fork() == ["$fork"]

    # A backfilled event can return current state instead of historical state.
    later_events.clear()
    membership_at_event = "leave"
    assert await read_fork() == ["$fork"]

    client.send.side_effect = OSError("historical state unavailable")
    assert await read_fork() == ["$fork"]


def _json_response(payload: dict[str, object], *, status: int = 200) -> MagicMock:
    response = MagicMock(status=status)
    response.__aenter__.return_value = response
    response.json = AsyncMock(return_value=payload)
    return response


@pytest.mark.asyncio
async def test_authorized_parent_segment_above_100_event_checks(tmp_path: Path) -> None:
    """Large authorized segments are checked with bounded concurrency, not refused based on size."""
    config, paths = _setup(tmp_path)
    client = _client({key: _room(key, joined=(_AGENT, _ALICE)) for key in (_SOURCE, _TARGET)})
    members = [_member_state_event(user, membership="join", origin_server_ts=1000) for user in (_AGENT, _ALICE)]
    _serve_room_state(
        client,
        _SOURCE,
        nio.RoomGetStateResponse(
            [
                {
                    "type": "m.room.history_visibility",
                    "state_key": "",
                    "origin_server_ts": 500,
                    "content": {"history_visibility": "joined"},
                },
                *members,
            ],
            _SOURCE,
        ),
    )
    auth = await authorize_cross_room_fork_access(
        client=client,
        config=config,
        runtime_paths=paths,
        hop=_hop(),
        requester_id=_ALICE,
        nonblocking=False,
    )
    assert auth.allow_segment is not None

    in_flight = peak = 0
    checked: set[str] = set()

    async def read(_method: str, path: str, **_kwargs: object) -> MagicMock:
        nonlocal in_flight, peak
        if path == "/_matrix/client/versions":
            return _json_response({})
        event_id = unquote(urlsplit(path).path.rsplit("/", 1)[-1])
        in_flight += 1
        peak = max(peak, in_flight)
        await asyncio.sleep(0)
        in_flight -= 1
        checked.add(event_id)
        return _json_response({"event": {"event_id": event_id, "unsigned": {"membership": "join"}}, "state": members})

    client.access_token = ""
    client.send = AsyncMock(side_effect=read)
    parent = [make_visible_message(event_id=f"$p{i}", sender=_ALICE) for i in range(100)]
    parent[-1].latest_event_id = "$last_edit"
    assert await auth.allow_segment(parent) is CrossRoomForkDecision.ALLOWED
    assert checked == {message.event_id for message in parent} | {"$last_edit"}
    assert 1 < peak <= 8


@pytest.mark.asyncio
async def test_stale_cached_parent_membership_denies_cross_room_prefix_and_provisional_title(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When cached_room says Bob is joined in parent but room_get_state says leave, prefix and provisional title are denied."""
    from mindroom.agent_reply_membership import AgentReplyMembershipIndex  # noqa: PLC0415
    from mindroom.constants import THREAD_SUMMARY_CONTENT_KEY  # noqa: PLC0415
    from mindroom.thread_summary import automatic  # noqa: PLC0415
    from tests.conftest import (  # noqa: PLC0415
        fresh_thread_summary_baselines,
        make_conversation_reader_mock,
        serve_conversation_reader,
    )

    fresh_thread_summary_baselines(monkeypatch)

    config, paths = _setup(tmp_path, sync_mode="sliding")
    # Cached parent room is stale: it still reports Bob as joined in _SOURCE.
    source = _room(_SOURCE, joined=(_AGENT, _ALICE, _BOB), members_synced=True)
    target = _room(_TARGET, joined=(_AGENT, _ALICE, _BOB), members_synced=True)
    client = _client({_SOURCE: source, _TARGET: target})
    client.room_send = AsyncMock(return_value=nio.RoomSendResponse(event_id="$summary-sent", room_id=_TARGET))

    parent_summary = make_visible_message(
        event_id="$p-summary",
        thread_id="$p1",
        sender=_AGENT,
        timestamp=1600,
        body="Confidential parent title",
        content={
            "msgtype": "m.notice",
            "body": "Confidential parent title",
            "m.relates_to": {
                "rel_type": "m.thread",
                "event_id": "$p1",
                "is_falling_back": True,
                "m.in_reply_to": {"event_id": "$p1"},
            },
            THREAD_SUMMARY_CONTENT_KEY: {
                "version": 1,
                "summary": "Confidential parent title",
                "message_count": 2,
                "model": "manual",
                "generated_at": "2026-01-01T00:00:00+00:00",
                "initial_enrichment_complete": True,
            },
        },
    )
    parent_messages = [
        make_visible_message(event_id="$p1", sender=_ALICE, timestamp=1000, body="parent question"),
        make_visible_message(event_id="$p2", thread_id="$p1", sender=_AGENT, timestamp=1500, body="parent answer"),
        parent_summary,
    ]
    fork_content: dict[str, object] = {
        "body": "forked",
        FORK_CONTENT_KEY: {"room_id": _SOURCE, "thread_id": "$p1", "event_id": "$p2"},
    }

    async def read_thread(_room_id: str, _thread_id: str) -> object:
        return thread_history_result(parent_messages, is_full_history=True)

    def _make_reader(fork_root_msg: object) -> ConversationReader:
        reader = make_conversation_reader_mock()
        pages = {}
        for key, msgs in (((_SOURCE, "$p1"), parent_messages), ((_TARGET, fork_root_msg.event_id), [fork_root_msg])):  # type: ignore[attr-defined]
            serve_conversation_reader(reader, msgs, room_id=key[0], thread_id=key[1])
            pages[key] = reader.read_strict.return_value  # type: ignore[attr-defined]

        async def _read(*, room_id: str, thread_id: str, **_kwargs: object) -> object:
            return pages[(room_id, thread_id)]

        reader.read.side_effect = _read  # type: ignore[attr-defined]
        reader.read_strict.side_effect = _read  # type: ignore[attr-defined]
        return reader

    # Control: authoritative room_get_state agrees Bob is joined -> both prefix and provisional title succeed.
    control_fork = make_visible_message(event_id="$fork-ok", sender=_ALICE, timestamp=2000, content=fork_content)
    allowed_prefix = await with_fork_prefix(
        thread_history_result([control_fork], is_full_history=True),
        room_id=_TARGET,
        thread_id="$fork-ok",
        read_thread=read_thread,  # type: ignore[arg-type]
        authorize_cross_room=lambda hop: authorize_cross_room_fork_access(
            client=client,
            config=config,
            runtime_paths=paths,
            hop=hop,
            requester_id=_ALICE,
            nonblocking=False,
        ),
        logger=MagicMock(),
    )
    assert [m.event_id for m in allowed_prefix] == ["$p1", "$p2", "$fork-ok"]
    await automatic.maybe_generate_prompt_summary(
        client,
        _TARGET,
        "$fork-ok",
        config,
        paths,
        prompt_event_ids=("$fork-ok",),
        prompt=None,
        conversation_reader=_make_reader(control_fork),
        entity_name="general",
        membership_index=AgentReplyMembershipIndex(),
        requester_id=_ALICE,
    )
    assert client.room_send.await_count == 1
    assert client.room_send.await_args.kwargs["content"][THREAD_SUMMARY_CONTENT_KEY]["summary"] == (
        "Confidential parent title (forked)"
    )

    # Stale cache regression: cached_room(_SOURCE) still has Bob joined, but room_get_state(_SOURCE) says Bob left.
    client.room_send.reset_mock()
    client.joined_members.reset_mock()
    _serve_room_state(
        client,
        _SOURCE,
        nio.RoomGetStateResponse(
            room_id=_SOURCE,
            events=[
                _member_state_event(_AGENT, membership="join", origin_server_ts=0),
                _member_state_event(_ALICE, membership="join", origin_server_ts=0),
                _member_state_event(_BOB, membership="leave", origin_server_ts=1800),
            ],
        ),
    )
    assert _BOB in client.rooms[_SOURCE].users

    stale_fork = make_visible_message(event_id="$fork-stale", sender=_ALICE, timestamp=2000, content=fork_content)
    denied_prefix = await with_fork_prefix(
        thread_history_result([stale_fork], is_full_history=True),
        room_id=_TARGET,
        thread_id="$fork-stale",
        read_thread=read_thread,  # type: ignore[arg-type]
        authorize_cross_room=lambda hop: authorize_cross_room_fork_access(
            client=client,
            config=config,
            runtime_paths=paths,
            hop=hop,
            requester_id=_ALICE,
            nonblocking=False,
        ),
        logger=MagicMock(),
    )
    assert [m.event_id for m in denied_prefix] == ["$fork-stale"]
    assert denied_prefix.is_full_history is True
    assert not is_thread_history_degraded(denied_prefix)

    await automatic.maybe_generate_prompt_summary(
        client,
        _TARGET,
        "$fork-stale",
        config,
        paths,
        prompt_event_ids=("$fork-stale",),
        prompt=None,
        conversation_reader=_make_reader(stale_fork),
        entity_name="general",
        membership_index=AgentReplyMembershipIndex(),
        requester_id=_ALICE,
    )
    client.room_send.assert_not_awaited()
    client.joined_members.assert_not_awaited()
