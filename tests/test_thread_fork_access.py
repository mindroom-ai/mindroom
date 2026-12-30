"""Tests for the fail-closed cross-room thread fork authorization gate."""

from __future__ import annotations

import asyncio
import json
from dataclasses import replace
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, MagicMock, call

import nio
import pytest
from aiohttp import web

from mindroom.config.agent import AgentConfig
from mindroom.config.auth import AuthorizationConfig
from mindroom.config.main import Config
from mindroom.config.matrix import MatrixSyncConfig
from mindroom.config.models import ModelConfig
from mindroom.constants import FORK_CONTENT_KEY, ORIGINAL_SENDER_KEY, RuntimePaths
from mindroom.contacts.store import ContactParty, ContactRecord, ContactSide, update_contacts
from mindroom.matrix.client_session import _RoomStateResponse
from mindroom.matrix.server_features import STRICT_FILTERED_STATE_FEATURE
from mindroom.matrix.state import MatrixState
from mindroom.matrix.thread_diagnostics import is_thread_history_degraded
from mindroom.matrix.thread_fork_access import authorize_cross_room_fork_access
from mindroom.matrix.thread_forks import CrossRoomForkDecision, CrossRoomForkHop, with_fork_prefix
from mindroom.matrix.thread_history_result import thread_history_result
from tests.matrix_state_helpers import make_room_get_state_mock, room_state_from_room, save_matrix_state
from tests.runtime_fixture_helpers import bind_runtime_paths, test_runtime_paths
from tests.support.turn_mocks import make_visible_message
from tests.test_matrix_room_state_read import authorization_state_client

if TYPE_CHECKING:
    from pathlib import Path

    from mindroom.matrix.conversation_reads import ConversationReader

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
    members_synced: bool = True,
) -> nio.MatrixRoom:
    room = nio.MatrixRoom(room_id, _AGENT)
    room.encrypted = encrypted
    room.members_synced = members_synced
    for user_id in joined:
        room.add_member(user_id, user_id, None)
    for user_id in invited:
        room.add_member(user_id, user_id, None, invited=True)
    return room


def _client(rooms: dict[str, nio.MatrixRoom], *, user_id: str = _AGENT) -> AsyncMock:
    client = AsyncMock(spec=nio.AsyncClient)
    client.user_id = user_id
    client.rooms = rooms
    client.olm = MagicMock()
    client.joined_members = AsyncMock(return_value=nio.JoinedMembersError("forbidden"))

    client.room_get_state = make_room_get_state_mock(client)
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


def _initial_state_events() -> list[dict[str, object]]:
    return [
        {
            "type": "m.room.create",
            "state_key": "",
            "sender": _ALICE,
            "event_id": "$create",
            "origin_server_ts": 0,
            "content": {"creator": _ALICE},
        },
        *(
            {**_member_state_event(user_id, membership="join", origin_server_ts=0), "event_id": f"$join-{index}"}
            for index, user_id in enumerate((_AGENT, _ALICE))
        ),
    ]


@pytest.mark.asyncio
async def test_cross_room_fork_denies_a_dropped_parent_history_policy(tmp_path: Path) -> None:
    """A parent snapshot with an invalid policy cannot be mistaken for default shared history."""
    config, paths = _setup(tmp_path)
    client = _client({_SOURCE: _room(_SOURCE), _TARGET: _room(_TARGET)})
    events = _initial_state_events()
    policy = {
        "type": "m.room.history_visibility",
        "state_key": "",
        "sender": _ALICE,
        "event_id": "$policy",
        "content": {"history_visibility": "joined"},
    }
    response = _RoomStateResponse.from_dict([*events, policy], _SOURCE)
    assert isinstance(response, _RoomStateResponse)
    assert response.has_invalid_history_state
    assert response.events == events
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
        )
        assert auth.decision is CrossRoomForkDecision.DEFERRED
        assert auth.allow_segment is None
    client.room_get_state.assert_not_awaited()
    client.room_get_state_event.assert_not_awaited()
    client.joined_members.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("failed_room", [None, _SOURCE, _TARGET])
async def test_strict_fork_reads_parent_and_destination_concurrently(tmp_path: Path, failed_room: str | None) -> None:
    """Both authoritative reads start before either completes, and either failure denies the hop."""
    config, paths = _setup(tmp_path)
    client = _client({room_id: _room(room_id) for room_id in (_SOURCE, _TARGET)})
    both_started = asyncio.Barrier(2)

    async def room_state(room_id: str) -> nio.RoomGetStateResponse:
        await both_started.wait()
        if room_id == failed_room:
            msg = "state unavailable"
            raise OSError(msg)
        return room_state_from_room(client.rooms[room_id])

    client.room_get_state = AsyncMock(side_effect=room_state)
    async with asyncio.timeout(3):
        auth = await authorize_cross_room_fork_access(
            client=client,
            config=config,
            runtime_paths=paths,
            hop=_hop(),
            requester_id=_ALICE,
            nonblocking=False,
        )

    expected = CrossRoomForkDecision.ALLOWED if failed_room is None else CrossRoomForkDecision.DENIED
    assert auth.decision is expected
    assert client.room_get_state.await_args_list == [call(_SOURCE), call(_TARGET)]


@pytest.mark.asyncio
@pytest.mark.usefixtures("real_strict_filtered_state_discovery")
@pytest.mark.parametrize("strict", [False, True])
@pytest.mark.parametrize("destination", ["same-audience", "unencrypted", "outsider-invited", "invalid-tombstone"])
async def test_fork_authorization_parity_on_a_cold_homeserver(
    tmp_path: Path,
    *,
    strict: bool,
    destination: str,
) -> None:
    """Cold discovery is shared without serializing room reads, and filtering preserves audience and encryption."""
    config, paths = _setup(tmp_path)
    both_started = asyncio.Barrier(2)
    versions_requests = 0
    room_reads: set[str] = set()
    initial = _initial_state_events()
    encryption = {**initial[0], "type": "m.room.encryption", "content": {"algorithm": "m.megolm.v1.aes-sha2"}}

    async def versions(_request: web.Request) -> web.Response:
        nonlocal versions_requests
        versions_requests += 1
        return web.json_response({"unstable_features": {STRICT_FILTERED_STATE_FEATURE: strict}})

    async def state(request: web.Request) -> web.Response:
        room_id = request.match_info["room_id"]
        room_reads.add(room_id)
        await asyncio.wait_for(both_started.wait(), timeout=3)
        events = [*initial, {**initial[0], "type": "m.room.name", "content": {"name": "Room"}}]
        if room_id == _SOURCE or destination != "unencrypted":
            events.append(encryption)
        if room_id == _TARGET:
            membership = "invite" if destination == "outsider-invited" else "leave"
            events.extend(
                {**_member_state_event(user, membership=status, origin_server_ts=10), "event_id": f"${status}"}
                for user, status in [(_BOB, membership), ("@banned:localhost", "ban"), ("@knocker:localhost", "knock")]
            )
            if destination == "invalid-tombstone":
                events.append({**initial[0], "type": "m.room.tombstone", "content": {"replacement_room": None}})
        if strict:
            types = json.loads(request.query["io.mindroom.types"])
            events = [event for event in events if event["type"] in types]
        else:
            assert not request.query
        return web.json_response(events)

    async with authorization_state_client(versions, state, user_id=_AGENT) as client, asyncio.timeout(5):
        auth = await authorize_cross_room_fork_access(
            client=client,
            config=config,
            runtime_paths=paths,
            hop=_hop(),
            requester_id=_ALICE,
            nonblocking=False,
        )

    assert versions_requests == 1
    assert room_reads == {_SOURCE, _TARGET}
    expected = CrossRoomForkDecision.ALLOWED if destination == "same-audience" else CrossRoomForkDecision.DENIED
    assert auth.decision is expected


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
@pytest.mark.parametrize("invited", [False, True], ids=["joined", "invited"])
async def test_audience_boundary_denies_outsider(tmp_path: Path, *, invited: bool) -> None:
    """A joined or invited outsider is part of the target audience."""
    config, paths = _setup(tmp_path)
    target = _room(_TARGET)
    target.add_member(_BOB, None, None, invited=invited)
    client = _client({_SOURCE: _room(_SOURCE), _TARGET: target})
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
@pytest.mark.parametrize(("room_id", "invited"), [(_TARGET, False), (_OUTPUT, True)])
async def test_synced_destination_cache_cannot_omit_a_server_member(
    tmp_path: Path,
    room_id: str,
    *,
    invited: bool,
) -> None:
    """Even a fully synced target or output may be missing a more recent join or invite."""
    config, paths = _setup(tmp_path)
    client = _client({key: _room(key) for key in (_SOURCE, _TARGET, _OUTPUT)})
    server_room = _room(room_id)
    server_room.add_member(_BOB, None, None, invited=invited)
    _serve_room_state(client, room_id, room_state_from_room(server_room))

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
    cache = {_SOURCE: _room(_SOURCE, encrypted=cached_parent)}
    if cached_target is not None:
        cache[_TARGET] = _room(_TARGET, encrypted=cached_target)
    client = _client(cache)
    _serve_room_state(client, _SOURCE, room_state_from_room(_room(_SOURCE, encrypted=server_parent)))
    _serve_room_state(client, _TARGET, room_state_from_room(_room(_TARGET, encrypted=server_target)))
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
    events = _initial_state_events()
    policy = {
        "type": "m.room.history_visibility",
        "state_key": "",
        "sender": _ALICE,
        "event_id": "$policy",
        "origin_server_ts": 0,
        "content": {"history_visibility": "shared"},
    }
    match failure:
        case "world_readable":
            policy["content"] = {"history_visibility": "world_readable"}
            response = nio.RoomGetStateResponse([*events, policy], _TARGET)
        case "malformed_member":
            events[-1]["origin_server_ts"] = True
            response = nio.RoomGetStateResponse(events, _TARGET)
        case "dropped_policy":
            del policy["origin_server_ts"]
            response = _RoomStateResponse.from_dict([*events, policy], _TARGET)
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
@pytest.mark.parametrize("room_id", [pytest.param(_SOURCE, id="parent"), pytest.param(_TARGET, id="destination")])
@pytest.mark.parametrize(
    ("content", "dropped"),
    [
        pytest.param(None, False, id="not-an-object"),
        pytest.param(None, True, id="dropped"),
        pytest.param({}, False, id="missing-algorithm"),
        pytest.param({"algorithm": "unknown"}, False, id="unknown-algorithm"),
    ],
)
async def test_invalid_encryption_denies_fork(tmp_path: Path, room_id: str, content: object, *, dropped: bool) -> None:
    """Reject invalid encryption state even when the cached rooms are encrypted."""
    config, paths = _setup(tmp_path)
    client = _client({key: _room(key, encrypted=True) for key in (_SOURCE, _TARGET)})
    encryption = {"type": "m.room.encryption", "state_key": "", "content": content}
    events = [*_initial_state_events(), encryption]
    response = _RoomStateResponse.from_dict(events, room_id) if dropped else nio.RoomGetStateResponse(events, room_id)
    _serve_room_state(client, room_id, response)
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
async def test_default_shared_visibility_needs_no_segment_check(tmp_path: Path) -> None:
    """Complete parent state with default shared visibility needs no segment check."""
    config, paths = _setup(tmp_path)
    client = _client({_SOURCE: _room(_SOURCE), _TARGET: _room(_TARGET)})

    auth = await authorize_cross_room_fork_access(
        client=client,
        config=config,
        runtime_paths=paths,
        hop=_hop(),
        requester_id=_ALICE,
        nonblocking=False,
    )
    assert auth.decision is CrossRoomForkDecision.ALLOWED
    assert auth.allow_segment is None
    assert client.room_get_state.await_args_list == [call(_SOURCE), call(_TARGET)]
    client.room_get_event.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("room_id", [pytest.param(_SOURCE, id="parent"), pytest.param(_TARGET, id="destination")])
async def test_cross_room_fork_denies_state_without_create_event(tmp_path: Path, room_id: str) -> None:
    """A partial snapshot cannot authorize a fork even with valid membership and visibility."""
    config, paths = _setup(tmp_path)
    client = _client({_SOURCE: _room(_SOURCE), _TARGET: _room(_TARGET)})
    _, *members = _initial_state_events()
    policy = {
        "type": "m.room.history_visibility",
        "state_key": "",
        "sender": _ALICE,
        "event_id": "$policy",
        "origin_server_ts": 0,
        "content": {"history_visibility": "shared"},
    }
    _serve_room_state(client, room_id, nio.RoomGetStateResponse([*members, policy], room_id))
    auth = await authorize_cross_room_fork_access(
        client=client,
        config=config,
        runtime_paths=paths,
        hop=_hop(),
        requester_id=_ALICE,
        nonblocking=False,
    )
    assert auth.decision is CrossRoomForkDecision.DENIED
    assert auth.allow_segment is None


def _serve_explicit_parent_history(
    client: AsyncMock,
    *members: dict[str, object],
    visibility: str = "shared",
    visibility_timestamp: int = 500,
    encrypted: bool = False,
) -> None:
    _serve_room_state(
        client,
        _SOURCE,
        nio.RoomGetStateResponse(
            [
                {"type": "m.room.create", "state_key": "", "content": {}},
                {
                    "type": "m.room.history_visibility",
                    "state_key": "",
                    "origin_server_ts": visibility_timestamp,
                    "content": {"history_visibility": visibility},
                },
                _member_state_event(_AGENT, membership="join", origin_server_ts=0),
                *members,
                *(
                    [{"type": "m.room.encryption", "state_key": "", "content": {"algorithm": "m.megolm.v1.aes-sha2"}}]
                    if encrypted
                    else []
                ),
            ],
            _SOURCE,
        ),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("cached_encrypted", "bob_joined_at", "allowed"),
    [
        pytest.param(False, 1000, False, id="stale-clear-output-cache"),
        pytest.param(True, 2000, False, id="late-joiner-in-output-only"),
        pytest.param(True, 1000, True, id="encrypted-output-with-earlier-joins"),
    ],
)
async def test_parent_as_output_room_checks_encryption_and_audience(
    tmp_path: Path,
    *,
    cached_encrypted: bool,
    bob_joined_at: int,
    allowed: bool,
) -> None:
    """Reading another room's fork from its parent still checks delivery and that parent's audience."""
    config, paths = _setup(tmp_path)
    client = _client(
        {
            _SOURCE: _room(_SOURCE, joined=(_AGENT, _ALICE, _BOB), encrypted=cached_encrypted),
            _TARGET: _room(_TARGET, encrypted=True),
        },
    )
    _serve_explicit_parent_history(
        client,
        _member_state_event(_ALICE, membership="join", origin_server_ts=1000),
        _member_state_event(_BOB, membership="join", origin_server_ts=bob_joined_at),
        visibility="joined",
        encrypted=True,
    )
    auth = await authorize_cross_room_fork_access(
        client=client,
        config=config,
        runtime_paths=paths,
        hop=_hop(),
        requester_id=_ALICE,
        nonblocking=False,
        output_room_id=_SOURCE,
    )
    assert client.room_get_state.await_args_list == [call(_SOURCE), call(_TARGET)]
    if not cached_encrypted:
        assert auth.decision is CrossRoomForkDecision.DENIED
        return
    assert auth.decision is CrossRoomForkDecision.ALLOWED
    assert auth.allow_segment is not None
    segment = [make_visible_message(event_id="$fork_point", sender=_ALICE, timestamp=1500)]
    expected = CrossRoomForkDecision.ALLOWED if allowed else CrossRoomForkDecision.DENIED
    assert await auth.allow_segment(segment) is expected


@pytest.mark.asyncio
@pytest.mark.parametrize("visibility", ["shared", "world_readable"])
@pytest.mark.parametrize("previous_state", [pytest.param(None, id="late-join"), pytest.param("$leave", id="rejoin")])
async def test_explicit_broad_parent_history_skips_membership_walks(
    tmp_path: Path,
    visibility: str,
    previous_state: str | None,
) -> None:
    """An explicit broad policy at creation covers messages from before an audience member's current join."""
    config, paths = _setup(tmp_path)
    client = _client({key: _room(key, joined=(_AGENT, _ALICE, _BOB)) for key in (_SOURCE, _TARGET)})
    _serve_explicit_parent_history(
        client,
        _member_state_event(_ALICE, membership="join", origin_server_ts=0),
        _member_state_event(_BOB, membership="join", origin_server_ts=2000, replaces_state=previous_state),
        visibility=visibility,
    )
    if previous_state is not None:
        client.room_get_event.return_value = nio.RoomGetEventResponse.from_dict(
            {"event_id": previous_state, **_member_state_event(_BOB, membership="leave", origin_server_ts=1400)},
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
    segment = [make_visible_message(sender=_ALICE, timestamp=1500)]
    assert await auth.allow_segment(segment) is CrossRoomForkDecision.ALLOWED
    client.room_get_event.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("timestamp", "bob_joined_at", "expected"),
    [
        pytest.param(1499, 2000, CrossRoomForkDecision.DENIED, id="before-change-late-join"),
        pytest.param(1499, 1499, CrossRoomForkDecision.DENIED, id="before-change-same-millisecond-join"),
        pytest.param(1499, 1000, CrossRoomForkDecision.ALLOWED, id="before-change-all-joined"),
        pytest.param(1500, 2000, CrossRoomForkDecision.DENIED, id="at-change-late-join"),
        pytest.param(1501, 2000, CrossRoomForkDecision.ALLOWED, id="after-change-late-join"),
    ],
)
async def test_parent_switched_to_shared_only_skips_walks_for_later_segments(
    tmp_path: Path,
    timestamp: int,
    bob_joined_at: int,
    expected: CrossRoomForkDecision,
) -> None:
    """Messages at or before the switch from joined still need proof of every audience member's earlier join."""
    config, paths = _setup(tmp_path)
    client = _client({key: _room(key, joined=(_AGENT, _ALICE, _BOB)) for key in (_SOURCE, _TARGET)})
    _serve_explicit_parent_history(
        client,
        _member_state_event(_ALICE, membership="join", origin_server_ts=900),
        _member_state_event(_BOB, membership="join", origin_server_ts=2500, replaces_state="$bob-join"),
        visibility_timestamp=1500,
    )
    client.room_get_event.return_value = nio.RoomGetEventResponse.from_dict(
        {"event_id": "$bob-join", **_member_state_event(_BOB, membership="join", origin_server_ts=bob_joined_at)},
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
    assert await auth.allow_segment([make_visible_message(sender=_ALICE, timestamp=timestamp)]) is expected
    if timestamp > 1500:
        client.room_get_event.assert_not_awaited()
    else:
        client.room_get_event.assert_awaited_once_with(_SOURCE, "$bob-join")


@pytest.mark.asyncio
@pytest.mark.parametrize("visibility", ["invited", "joined"])
@pytest.mark.parametrize(
    ("join_timestamp", "prefix"),
    [
        pytest.param(1400, ["$p1", "$p2"], id="joined-before"),
        pytest.param(1500, [], id="same-millisecond"),
        pytest.param(1600, [], id="joined-after"),
    ],
)
async def test_clear_parent_fork_prefix_requires_a_strictly_earlier_join(
    tmp_path: Path,
    visibility: str,
    join_timestamp: int,
    prefix: list[str],
) -> None:
    """A restrictive policy predating the segment still requires a strictly earlier join, not just an invite."""
    config, paths = _setup(tmp_path)
    client = _client({key: _room(key, joined=(_AGENT, _ALICE, _BOB)) for key in (_SOURCE, _TARGET)})
    _serve_explicit_parent_history(
        client,
        _member_state_event(_ALICE, membership="join", origin_server_ts=1000),
        _member_state_event(_BOB, membership="join", origin_server_ts=join_timestamp, replaces_state="$invite"),
        visibility=visibility,
    )
    client.room_get_event.return_value = nio.RoomGetEventResponse.from_dict(
        {"event_id": "$invite", **_member_state_event(_BOB, membership="invite", origin_server_ts=1300)},
    )
    fork = make_visible_message(
        event_id="$fork",
        sender=_ALICE,
        content={FORK_CONTENT_KEY: {"room_id": _SOURCE, "thread_id": "$p1", "event_id": "$p2"}},
    )
    root = make_visible_message(event_id="$p1", sender=_ALICE, timestamp=1500)
    reply = make_visible_message(event_id="$p2", thread_id="$p1", sender=_ALICE, timestamp=2500)
    reply.latest_event_id = "$edit"
    reply.edited_timestamp = 2600

    result = await with_fork_prefix(
        thread_history_result([fork], is_full_history=True),
        room_id=_TARGET,
        thread_id="$fork",
        read_thread=AsyncMock(return_value=thread_history_result([root, reply], is_full_history=True)),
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

    assert [message.event_id for message in result] == [*prefix, "$fork"]
    assert result.is_full_history
    assert not is_thread_history_degraded(result)
    assert client.room_get_state.await_args_list == [call(_SOURCE), call(_TARGET)]
    client.send.assert_not_awaited()
    client.room_get_event.assert_awaited_once_with(_SOURCE, "$invite")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("changes", "expected"),
    [
        pytest.param({"edited_timestamp": 501}, CrossRoomForkDecision.ALLOWED, id="edit-after-policy-before-join"),
        pytest.param({"edited_timestamp": 500}, CrossRoomForkDecision.DENIED, id="edit-at-policy"),
        pytest.param({"edited_timestamp": 499}, CrossRoomForkDecision.DENIED, id="edit-before-policy"),
        pytest.param({"timestamp": 500}, CrossRoomForkDecision.DENIED, id="original-at-policy"),
        pytest.param({"timestamp": 499}, CrossRoomForkDecision.DENIED, id="original-before-policy"),
        pytest.param({"original_timestamp_known": False}, CrossRoomForkDecision.DENIED, id="unknown-original"),
        pytest.param({"timestamp": "2500"}, CrossRoomForkDecision.DENIED, id="noninteger-original"),
        pytest.param({"edited_timestamp": 2600.0}, CrossRoomForkDecision.DENIED, id="noninteger-edit"),
        pytest.param({"timestamp": True}, CrossRoomForkDecision.DENIED, id="boolean-original"),
        pytest.param({"edited_timestamp": True}, CrossRoomForkDecision.DENIED, id="boolean-edit"),
    ],
)
async def test_parent_segment_validates_every_original_and_edit_timestamp(
    tmp_path: Path,
    changes: dict[str, object],
    expected: CrossRoomForkDecision,
) -> None:
    """Broad visibility cannot bypass invalid timestamps or cover an original or edit at or before the policy."""
    config, paths = _setup(tmp_path)
    client = _client({_SOURCE: _room(_SOURCE), _TARGET: _room(_TARGET)})
    _serve_explicit_parent_history(client, _member_state_event(_ALICE, membership="join", origin_server_ts=1000))
    auth = await authorize_cross_room_fork_access(
        client=client,
        config=config,
        runtime_paths=paths,
        hop=_hop(),
        requester_id=_ALICE,
        nonblocking=False,
    )
    assert auth.allow_segment is not None
    root = make_visible_message(event_id="$p1", sender=_ALICE, timestamp=1500)
    reply = make_visible_message(event_id="$p2", thread_id="$p1", sender=_ALICE, timestamp=2500)
    reply.latest_event_id = "$edit"
    reply.edited_timestamp = 2600

    assert await auth.allow_segment([root, replace(reply, **changes)]) is expected


@pytest.mark.asyncio
@pytest.mark.parametrize("history_available", [True, False])
async def test_equivalent_parent_member_can_prove_an_earlier_join(tmp_path: Path, *, history_available: bool) -> None:
    """One equivalent ID can prove an earlier join when the first member lookup fails."""
    config, paths = _setup(tmp_path)
    client = _client({_SOURCE: _room(_SOURCE), _TARGET: _room(_TARGET, joined=(_AGENT, _ALICE, _ALICE_BRIDGE))})
    _serve_explicit_parent_history(
        client,
        _member_state_event(_ALICE, membership="join", origin_server_ts=2000, replaces_state="$alice-join"),
        _member_state_event(_ALICE_BRIDGE, membership="join", origin_server_ts=2000, replaces_state="$bridge-join"),
        visibility="joined",
    )
    earlier_join = nio.RoomGetEventResponse.from_dict(
        {"event_id": "$bridge-join", **_member_state_event(_ALICE_BRIDGE, membership="join", origin_server_ts=1000)},
    )
    client.room_get_event.side_effect = [
        OSError("membership read failed"),
        earlier_join if history_available else OSError("membership read failed"),
    ]
    auth = await authorize_cross_room_fork_access(
        client=client,
        config=config,
        runtime_paths=paths,
        hop=_hop(),
        requester_id=_ALICE,
        nonblocking=False,
    )
    assert auth.allow_segment is not None
    assert await auth.allow_segment([]) is CrossRoomForkDecision.ALLOWED
    client.room_get_event.assert_not_awaited()

    segment = [make_visible_message(event_id="$p1", sender=_AGENT, timestamp=1500)]
    expected = CrossRoomForkDecision.ALLOWED if history_available else CrossRoomForkDecision.DENIED
    assert await auth.allow_segment(segment) is expected
    assert client.room_get_event.await_args_list == [call(_SOURCE, "$alice-join"), call(_SOURCE, "$bridge-join")]


@pytest.mark.asyncio
async def test_stale_cached_parent_membership_denies_cross_room_prefix_and_provisional_title(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When cached_room says Bob is joined in parent but room_get_state says leave, prefix and provisional title are denied."""
    from mindroom.agent_reply_membership import AgentReplyMembershipIndex  # noqa: PLC0415
    from mindroom.matrix_content_keys import THREAD_SUMMARY_CONTENT_KEY  # noqa: PLC0415
    from mindroom.thread_summary import automatic  # noqa: PLC0415
    from tests.runtime_fixture_helpers import make_conversation_reader_mock  # noqa: PLC0415
    from tests.support.delivery import serve_conversation_reader  # noqa: PLC0415
    from tests.support.turn_inputs import fresh_thread_summary_baselines  # noqa: PLC0415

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
            events=[*_initial_state_events(), _member_state_event(_BOB, membership="leave", origin_server_ts=1800)],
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
