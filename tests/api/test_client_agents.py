"""Exercise invite and pin discovery through the real client auth and responder access policies."""

from __future__ import annotations

import asyncio
import threading
from dataclasses import replace
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, Mock

import pytest
from fastapi.testclient import TestClient
from httpx import ASGITransport, AsyncClient
from nio.crypto import Olm, OlmAccount

from mindroom.agent_reply_membership import (
    AgentReplyMembershipIndex,
    _agent_reply_membership_policy_signature,
    _AgentReplyMembershipSnapshot,
    _GrantRoomMembership,
)
from mindroom.api import client_agents, main
from mindroom.api.app_state import app_state
from mindroom.api.client_sessions import client_session_store
from mindroom.api.config_lifecycle import require_api_state
from mindroom.config.access import ResponderAccessConfig
from mindroom.config.agent import AgentConfig
from mindroom.config.generated_agents import GeneratedAgentInfo
from mindroom.config.main import Config
from mindroom.config.personal_agents import (
    CreatedAgentEntry,
    GeneratedAgentEdits,
    PersonalAgentRoster,
    PersonalAgentRosterEntry,
    live_generated_agent_owners,
)
from mindroom.config.runtime import validate_config_with_runtime
from mindroom.constants import ROUTER_AGENT_NAME, resolve_runtime_paths
from mindroom.entity_resolution import current_entity_id, persist_offline_entity_accounts
from mindroom.matrix.client_session import MindRoomAsyncClient
from mindroom.matrix.http_receiver import MatrixHttpTarget
from mindroom.personal_agents import _write_personal_agent_roster, update_generated_agent
from mindroom.runtime_resolution import resolve_agent_runtime
from mindroom.tool_system.worker_routing import build_requester_execution_identity
from tests.api.conftest import publish_api_config
from tests.runtime_fakes import bind_test_embedded_runtime
from tests.support.matrix_http import matrix_http_client, matrix_identity

if TYPE_CHECKING:
    from pathlib import Path

    from httpx import Response

    from mindroom.constants import RuntimePaths

pytestmark = pytest.mark.usefixtures("enforce_turn_authorization")

_PATH = "/api/client/agents"
_PINS = "/api/client-sessions/matrix-devices"
_ORIGIN = "https://chat.example.org"
_ALICE = "@alice:localhost"
_ALIAS = "@bridge_alice:localhost"
_BOB = "@bob:localhost"
_CAROL = "@carol:localhost"
_ROOM = "!lobby:localhost"


@pytest.fixture
def paths(tmp_path: Path) -> RuntimePaths:
    """Publish a fresh runtime context shared by the Direct HTTPS and Matrix HTTP apps."""
    runtime_paths = resolve_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=tmp_path / "storage",
        process_env={
            "MATRIX_HOMESERVER": "http://localhost:8008",
            "MINDROOM_NAMESPACE": "",
            "MINDROOM_COMPUTER_ALLOWED_ORIGINS": f'["{_ORIGIN}"]',
        },
    )
    main.initialize_api_app(main.app, runtime_paths)
    return runtime_paths


def _get(user_id: str | None, *, olm: bool = False, path: str = _PATH) -> Response:
    if olm:
        identity = matrix_identity(user_id) if user_id is not None else None
        return matrix_http_client(main.client_api_app, identity).get(path)
    headers = {"Origin": _ORIGIN}
    if user_id is not None:
        headers["Authorization"] = f"Bearer {client_session_store(main.app).create(user_id).token}"
    return TestClient(main.app, base_url="https://mindroom.example.org").get(path, headers=headers)


def test_discovery_returns_sorted_prepared_identities_on_both_transports(paths: RuntimePaths) -> None:
    """A non-admin with no room roster can find an inviteable custom MXID and a shared team, nothing else."""
    config = Config.model_validate(
        {
            "authorization": {"aliases": {_ALICE: [_ALIAS]}},
            "mindroom_user": {},
            "agents": {
                "helper": {
                    "display_name": "Helper",
                    "matrix_username": "support",
                    "rooms": [],
                    "access": {"current_room_members": True},
                    "accept_invites": ["@ali*:localhost"],
                },
                "closed": {
                    "display_name": "Closed",
                    "access": {"current_room_members": True},
                    "accept_invites": False,
                },
                "invite_only": {"display_name": "Invite only", "accept_invites": True},
                "disabled": {"display_name": "Disabled", "access": {"users": [_ALICE]}},
                "retired": {"display_name": "Retired", "access": {"users": [_ALICE]}},
            },
            "teams": {
                "devteam": {
                    "display_name": "Dev Team",
                    "role": "Development",
                    "agents": ["helper"],
                    "access": {"users": ["@ali*:localhost"]},
                    "accept_invites": False,
                },
            },
        },
    )
    persist_offline_entity_accounts(config, paths, usernames={"helper": "support"})
    del config.agents["retired"]
    config.agents["unprepared"] = AgentConfig.model_validate({"display_name": "Pending", "access": {"users": [_ALICE]}})
    publish_api_config(main.app, config)
    bind_test_embedded_runtime(main.app, agent_is_disabled=lambda name: name == "disabled")

    for olm in (False, True):
        response = _get(_ALIAS, olm=olm)
        assert response.status_code == 200
        assert response.headers["cache-control"] == "no-store"
        assert response.json() == {
            "agents": [
                {"user_id": "@mindroom_devteam:localhost", "kind": "team"},
                {"user_id": "@support:localhost", "kind": "agent"},
            ],
        }
        assert _get(_BOB, olm=olm).json() == {"agents": []}
        if not olm:
            assert response.headers["access-control-allow-origin"] == _ORIGIN


@pytest.mark.usefixtures("paths")
def test_matrix_device_pins_require_a_direct_client_session() -> None:
    """Neither anonymous HTTPS nor a verified Olm sender can discover device pins."""
    assert _get(None, path=_PINS).status_code == 401
    assert matrix_http_client(main.app, matrix_identity(_ALICE)).get(_PINS).status_code == 401
    assert _get(_ALICE, olm=True, path=_PINS).status_code == 404


def _pin_bot(user_id: str) -> Mock:
    client = MindRoomAsyncClient("https://localhost", user_id, device_id="CURRENT")
    client.user_id = user_id
    client.olm = Mock(spec=Olm, account=OlmAccount())
    client.cross_signed_device_id = client.device_id
    client.on_matrix_http_event = lambda _event: None
    target = MatrixHttpTarget(main.client_api_app, "epoch")
    return Mock(
        client=client,
        running=True,
        can_receive_matrix_http=True,
        orchestrator=Mock(matrix_http_target=target),
    )


@pytest.mark.parametrize("enabled", [False, True], ids=["disabled", "enabled"])
def test_matrix_device_pins_are_live_cross_signed_and_viewer_scoped(
    paths: RuntimePaths,
    monkeypatch: pytest.MonkeyPatch,
    enabled: bool,
) -> None:
    """Pins come from currently reachable clients themselves, not from other devices or the room roster."""
    names = ("visible", "hidden", "unsigned", "stopped", "unbound", "disabled")
    agents = {
        name: AgentConfig(display_name=name, access=ResponderAccessConfig(users=[_BOB if name == "hidden" else _ALICE]))
        for name in names
    }
    config = Config(agents=agents)
    persist_offline_entity_accounts(config, paths)
    publish_api_config(main.app, config)
    bind_test_embedded_runtime(main.app, agent_is_disabled=lambda name: name == "disabled")
    bots = {name: _pin_bot(current_entity_id(name, paths).full_id) for name in config.agents}
    bots["unsigned"].client.cross_signed_device_id = "PREVIOUS"
    bots["stopped"].running = False
    bots["unbound"].client.on_matrix_http_event = None
    monkeypatch.setattr(app_state(main.app), "room_bots", bots)
    if not enabled:
        state = require_api_state(main.app)
        disabled_paths = replace(paths, process_env={**paths.process_env, "MINDROOM_MATRIX_HTTP_ENABLED": "false"})
        monkeypatch.setattr(state, "snapshot", replace(state.snapshot, runtime_paths=disabled_paths))

    response = _get(_ALICE, path=_PINS)
    assert response.status_code == 200
    assert response.headers["cache-control"] == "no-store"
    client = bots["visible"].client
    assert response.json() == {
        "v": 1,
        "devices": [{"user_id": client.user_id, "device_id": client.device_id, **client.olm.account.identity_keys}]
        if enabled
        else [],
    }
    if enabled:
        # A closing target immediately stops supplying a pin even before the bot stops.
        bots["visible"].orchestrator.matrix_http_target.closing = True
        assert _get(_ALICE, path=_PINS).json() == {"v": 1, "devices": []}


def test_matrix_device_pins_use_only_proven_current_room_grants(
    paths: RuntimePaths,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Pins can use exact cojoins, but the invite picker and other responders gain nothing."""
    current_room = {"access": {"current_room_members": True}, "accept_invites": False}
    config = Config.model_validate(
        {
            "authorization": {"aliases": {_ALICE: [_ALIAS]}},
            "agents": {
                "helper": {**current_room, "display_name": "Helper", "matrix_username": "support"},
                "member": {**current_room, "display_name": "Member"},
                "unready": {**current_room, "display_name": "Unready"},
                "disabled": {**current_room, "display_name": "Disabled"},
                "no_grant": {**current_room, "display_name": "No grant", "access": {"current_room_members": False}},
            },
            "teams": {"team": {**current_room, "display_name": "Team", "role": "Test", "agents": ["member"]}},
        },
    )
    persist_offline_entity_accounts(config, paths, usernames={"helper": "support"})
    publish_api_config(main.app, config)
    ids = {name: current_entity_id(name, paths).full_id for name in (*config.agents, *config.teams)}
    monkeypatch.setattr(app_state(main.app), "room_bots", {name: _pin_bot(user_id) for name, user_id in ids.items()})
    memberships = AgentReplyMembershipIndex()
    ready = _AgentReplyMembershipSnapshot(
        policy_signature=_agent_reply_membership_policy_signature(config),
        rooms=(
            _GrantRoomMembership(
                None,
                _ROOM,
                ready=True,
                raw_joined_user_ids=frozenset({_ALICE, ids["helper"], ids["team"], ids["disabled"], ids["no_grant"]}),
            ),
            _GrantRoomMembership(None, "!other:localhost", ready=True, raw_joined_user_ids=frozenset({ids["member"]})),
            _GrantRoomMembership(
                None,
                "!unready:localhost",
                ready=False,
                raw_joined_user_ids=frozenset({_ALICE, ids["unready"]}),
            ),
        ),
    )
    memberships._publish(ready)
    refresh = AsyncMock()
    bind_test_embedded_runtime(
        main.app,
        agent_reply_memberships=memberships,
        refresh_agent_reply_memberships_when_needed=refresh,
        agent_is_disabled=lambda name: name == "disabled",
    )

    response = _get(_ALICE, path=_PINS)
    refresh.assert_awaited_once_with()
    assert response.status_code == 200
    assert [pin["user_id"] for pin in response.json()["devices"]] == sorted([ids["helper"], ids["team"]])
    assert _get(_ALIAS, path=_PINS).json() == {"v": 1, "devices": []}
    assert _get(_ALICE, path=f"{_PATH}?include_current_rooms=true").json() == {"agents": []}
    assert _get(_ALICE, olm=True).json() == {"agents": []}

    memberships._publish(replace(ready, policy_signature=None))
    assert _get(_ALICE, path=_PINS).json() == {"v": 1, "devices": []}


@pytest.mark.usefixtures("paths")
def test_cors_preflight() -> None:
    """A configured browser origin can send a bearer session, not cookies; other origins are rejected."""
    client = TestClient(main.app)
    for origin, status in ((_ORIGIN, 200), ("https://other.example.org", 400)):
        response = client.options(
            _PATH,
            headers={
                "Origin": origin,
                "Access-Control-Request-Method": "GET",
                "Access-Control-Request-Headers": "authorization",
            },
        )
        assert response.status_code == status
        assert response.headers.get("access-control-allow-origin") == (_ORIGIN if status == 200 else None)
        assert "access-control-allow-credentials" not in response.headers
        if status == 200:
            assert response.headers["access-control-allow-headers"] == "authorization"


@pytest.mark.parametrize("olm", [False, True], ids=["direct", "olm"])
def test_discovery_requires_an_access_checked_caller_and_config(paths: RuntimePaths, olm: bool) -> None:
    """Authentication precedes discovery, and a managed account cannot enumerate agents."""
    unauthenticated = _get(None, olm=olm)
    assert unauthenticated.status_code == 401
    assert unauthenticated.headers["cache-control"] == "no-store"
    assert _get(_ALICE, olm=olm).status_code == 503
    config = Config()
    persist_offline_entity_accounts(config, paths)
    publish_api_config(main.app, config)
    assert _get(current_entity_id(ROUTER_AGENT_NAME, paths).full_id, olm=olm).status_code == 403


def test_generated_agents_never_discovered_by_non_owners(paths: RuntimePaths, monkeypatch: pytest.MonkeyPatch) -> None:
    """Permissive reply and invite policies cannot expose generated agents to guests or even admins."""
    open_room = {"current_room_members": True}
    permissive = {
        "display_name": "Generated",
        "access": {**open_room, "users": ["@*:localhost"]},
        "accept_invites": True,
    }
    config = Config.model_validate(
        {
            "administrators": [_ALICE],
            "authorization": {"aliases": {_BOB: [_ALIAS]}},
            "agents": {
                "personal": permissive,
                "created": permissive,
                "restricted": {**permissive, "access": open_room},
            },
            "teams": {
                "open_team": {"display_name": "Open", "role": "Test", "agents": ["personal"], "access": open_room},
                "granted_team": {
                    "display_name": "Granted",
                    "role": "Test",
                    "agents": ["created"],
                    "access": {"users": [_BOB]},
                },
            },
        },
    )
    config.record_generated_agents(
        {
            "personal": GeneratedAgentInfo(created=False, allowed_tools=(), owners=(_BOB,)),
            "created": GeneratedAgentInfo(created=True, allowed_tools=(), owners=(_BOB, _CAROL)),
            "restricted": GeneratedAgentInfo(created=True, allowed_tools=(), owners=(_BOB,)),
        },
        added_agents_section=False,
    )
    created_entry = CreatedAgentEntry(
        agent_name="created",
        creator="personal",
        owner=_BOB,
        co_owners=[_CAROL],
        edits=GeneratedAgentEdits(),
    )
    _write_personal_agent_roster(
        paths,
        PersonalAgentRoster(
            entries=[
                PersonalAgentRosterEntry(
                    template="personal_template",
                    user_id=_BOB,
                    username="bob",
                    agent_name="personal",
                    matrix_username=None,
                    user_display_name="Bob",
                    source_room_id=_ROOM,
                ),
            ],
            created=[created_entry, created_entry.model_copy(update={"agent_name": "restricted", "co_owners": []})],
        ),
    )
    persist_offline_entity_accounts(config, paths)
    publish_api_config(main.app, config)

    read_owners = Mock(wraps=live_generated_agent_owners)
    monkeypatch.setattr(client_agents, "live_generated_agent_owners", read_owners)
    assert _get(_ALICE).json() == {"agents": []}
    read_owners.assert_not_called()
    created = {"user_id": "@mindroom_created:localhost", "kind": "agent"}
    assert _get(_CAROL).json() == {"agents": [created]}
    assert _get(_ALIAS).json() == {
        "agents": [
            created,
            {"user_id": "@mindroom_granted_team:localhost", "kind": "team"},
            {"user_id": "@mindroom_personal:localhost", "kind": "agent"},
        ],
    }
    assert read_owners.call_count == 2


def test_generated_agent_discovery_honors_live_co_owner_revocation(
    paths: RuntimePaths,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A new discovery request sees a roster change without waiting for the config reload."""
    entry = CreatedAgentEntry(
        agent_name="created",
        creator="creator",
        owner=_BOB,
        co_owners=[_CAROL],
        edits=GeneratedAgentEdits(),
    )
    _write_personal_agent_roster(paths, PersonalAgentRoster(created=[entry]))
    config = validate_config_with_runtime(
        {
            "models": {"default": {"provider": "openai", "id": "test-model"}},
            "agents": {"creator": {"display_name": "Creator", "created_agents_per_owner": 1}},
        },
        paths,
    )
    persist_offline_entity_accounts(config, paths)
    publish_api_config(main.app, config)
    created = "@mindroom_created:localhost"
    monkeypatch.setattr(app_state(main.app), "room_bots", {"created": _pin_bot(created)})
    expected = {"agents": [{"user_id": created, "kind": "agent"}]}
    assert _get(_CAROL).json() == expected
    assert [pin["user_id"] for pin in _get(_CAROL, path=_PINS).json()["devices"]] == [created]

    update_generated_agent(config, paths, agent_name="created", requester_id=_BOB, changes={"co_owners": []})

    assert _get(_CAROL).json() == {"agents": []}
    assert _get(_CAROL, path=_PINS).json() == {"v": 1, "devices": []}
    assert _get(_BOB).json() == expected


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("publication", "expected_agents", "expected_reads"),
    [
        ("unchanged", ("a_shared", "created"), 1),
        ("same-policy", None, 2),
        ("new-policy", ("b_shared",), 2),
        ("unavailable", None, 1),
    ],
    ids=["unchanged", "same-policy", "new-policy", "unavailable"],
)
async def test_discovery_rechecks_state_after_nonblocking_roster_read(
    paths: RuntimePaths,
    monkeypatch: pytest.MonkeyPatch,
    publication: str,
    expected_agents: tuple[str, ...] | None,
    expected_reads: int,
) -> None:
    """The loop can publish changes while a read is blocked; stale results cannot authorize discovery."""
    config = Config.model_validate(
        {
            "rooms": {"lobby": {}, "office": {}},
            "agents": {
                "a_shared": {"display_name": "Old room agent", "access": {"members_of_rooms": ["lobby"]}},
                "b_shared": {"display_name": "New room agent"},
                "created": {"display_name": "Created", "access": {"users": [_ALICE]}},
            },
        },
    )
    config.record_generated_agents(
        {"created": GeneratedAgentInfo(created=True, allowed_tools=(), owners=(_ALICE,))},
        added_agents_section=False,
    )
    persist_offline_entity_accounts(config, paths)
    publish_api_config(main.app, config)
    state = require_api_state(main.app)
    memberships = AgentReplyMembershipIndex()
    memberships.invalidate(config, reason="initial policy")

    async def publish_membership() -> None:
        pending = memberships.snapshot
        (room,) = pending.rooms
        memberships._publish(
            replace(
                pending,
                rooms=(replace(room, room_id=_ROOM, ready=True, raw_joined_user_ids=frozenset({_ALICE})),),
                possible_joined_room_ids=frozenset({_ROOM}),
                refresh_required=False,
            ),
        )

    refresh = AsyncMock(side_effect=publish_membership)
    bind_test_embedded_runtime(
        main.app,
        agent_reply_memberships=memberships,
        refresh_agent_reply_memberships_when_needed=refresh,
    )

    loop = asyncio.get_running_loop()
    started, release = asyncio.Event(), threading.Event()
    reads = 0

    def read_owners(_paths: RuntimePaths) -> dict[str, list[str]]:
        nonlocal reads
        reads += 1
        if reads == 1:
            loop.call_soon_threadsafe(started.set)
            assert release.wait(timeout=5), "Roster read blocked the event loop"
            return {"created": [_ALICE]}
        return {}

    async def progress_during_read() -> None:
        try:
            await asyncio.wait_for(started.wait(), timeout=5)
            refresh.assert_awaited_once_with()
            if publication == "unavailable":
                state.snapshot = replace(state.snapshot, runtime_config=None)
            elif publication != "unchanged":
                updated = config.model_copy(deep=True)
                if publication == "new-policy":
                    del updated.agents["a_shared"]
                    updated.agents["b_shared"].access = ResponderAccessConfig(members_of_rooms=["office"])
                memberships.invalidate(updated, reason="reload during roster read")
                state.snapshot = replace(state.snapshot, runtime_config=updated)
        finally:
            release.set()

    monkeypatch.setattr(client_agents, "live_generated_agent_owners", read_owners)
    token = client_session_store(main.app).create(_ALICE).token
    async with AsyncClient(transport=ASGITransport(app=main.app), base_url="https://mindroom.example.org") as client:
        response, _ = await asyncio.gather(
            client.get(_PATH, headers={"Origin": _ORIGIN, "Authorization": f"Bearer {token}"}),
            progress_during_read(),
        )

    assert response.status_code == (503 if expected_agents is None else 200), response.json()
    if expected_agents is not None:
        assert response.json() == {
            "agents": [{"user_id": f"@mindroom_{name}:localhost", "kind": "agent"} for name in expected_agents],
        }
    elif publication == "unavailable":
        assert response.json() == {"detail": "Agent discovery is not available."}
    assert refresh.await_count == (2 if publication == "new-policy" else 1)
    assert reads == expected_reads


def test_private_workspace_uses_one_shared_identity(paths: RuntimePaths) -> None:
    """The invite picker sees the responder account, independent of anyone's private workspace state."""
    config = Config.model_validate(
        {
            "agents": {
                "notes": {"display_name": "Notes", "private": {"per": "user"}, "access": {"users": [_ALICE, _BOB]}},
            },
        },
    )
    persist_offline_entity_accounts(config, paths)
    publish_api_config(main.app, config)
    expected = {"agents": [{"user_id": "@mindroom_notes:localhost", "kind": "agent"}]}
    assert _get(_ALICE).json() == expected
    execution = build_requester_execution_identity(agent_name="notes", runtime_paths=paths, requester_id=_BOB)
    resolve_agent_runtime("notes", config, paths, execution, create=True)
    assert _get(_ALICE).json() == _get(_BOB).json() == expected
    assert _get(_CAROL).json() == {"agents": []}


@pytest.mark.parametrize("membership", ["ready", "unready", "unknown"])
def test_room_grants_and_pending_membership(paths: RuntimePaths, membership: str) -> None:
    """Room grants follow aliases, and unresolved membership only hides responders without another grant."""
    config = Config.model_validate(
        {
            "authorization": {"aliases": {_ALICE: [_ALIAS]}},
            "agents": {
                "explicit": {
                    "display_name": "Explicit",
                    "access": {"members_of_rooms": ["lobby"], "current_room_members": True},
                    "accept_invites": True,
                },
                "inferred": {"display_name": "Inferred", "rooms": ["lobby"]},
                "direct": {"display_name": "Direct grant", "access": {"users": [_ALICE]}},
            },
        },
    )
    persist_offline_entity_accounts(config, paths)
    publish_api_config(main.app, config)
    memberships = AgentReplyMembershipIndex()
    memberships._publish(
        _AgentReplyMembershipSnapshot(
            policy_signature=_agent_reply_membership_policy_signature(config),
            rooms=(_GrantRoomMembership("lobby", _ROOM, membership == "ready", frozenset({_ALIAS})),),
            possible_joined_room_ids=None if membership == "unknown" else frozenset({_ROOM}),
            refresh_required=False,
        ),
    )
    refresh = AsyncMock()
    bind_test_embedded_runtime(
        main.app,
        agent_reply_memberships=memberships,
        refresh_agent_reply_memberships_when_needed=refresh,
    )

    response = _get(_ALICE)
    assert refresh.await_count == (0 if membership == "ready" else 1)
    if membership == "unknown":
        assert response.status_code == 503
    else:
        assert response.status_code == 200
        names = ["direct", "explicit"]
        if membership == "ready":
            names.append("inferred")
        assert response.json() == {
            "agents": [{"user_id": f"@mindroom_{name}:localhost", "kind": "agent"} for name in names],
        }


@pytest.mark.parametrize("stale", [False, True], ids=["pending", "stale"])
def test_discovery_includes_membership_grant_published_during_refresh(paths: RuntimePaths, stale: bool) -> None:
    """The first response sees the refreshed grant, without scanning responders on known-stale state."""
    config = Config.model_validate(
        {
            "agents": {
                "helper": {"display_name": "Helper", "rooms": ["lobby"], "access": {"members_of_rooms": ["lobby"]}},
            },
        },
    )
    persist_offline_entity_accounts(config, paths)
    publish_api_config(main.app, config)
    memberships = AgentReplyMembershipIndex()
    ready = _AgentReplyMembershipSnapshot(
        policy_signature=_agent_reply_membership_policy_signature(config),
        rooms=(_GrantRoomMembership("lobby", _ROOM, True, frozenset({_ALICE})),),
        possible_joined_room_ids=frozenset({_ROOM}),
        refresh_required=False,
    )
    memberships._publish(replace(ready, rooms=(_GrantRoomMembership("lobby", _ROOM, False),), refresh_required=stale))

    async def publish_membership() -> None:
        memberships._publish(ready)

    refresh = AsyncMock(side_effect=publish_membership)
    is_disabled = Mock(return_value=False)
    bind_test_embedded_runtime(
        main.app,
        agent_reply_memberships=memberships,
        refresh_agent_reply_memberships_when_needed=refresh,
        agent_is_disabled=is_disabled,
    )

    response = _get(_ALICE)
    assert response.status_code == 200
    assert response.json() == {"agents": [{"user_id": "@mindroom_helper:localhost", "kind": "agent"}]}
    refresh.assert_awaited_once_with()
    assert is_disabled.call_count == (1 if stale else 2)


def test_pending_membership_does_not_hide_inviteable_shared_agent(paths: RuntimePaths) -> None:
    """A pending room grant does not block discovery based on the independent invite rule."""
    config = Config.model_validate(
        {
            "agents": {
                "helper": {
                    "display_name": "Helper",
                    "rooms": ["lobby"],
                    "access": {"members_of_rooms": ["lobby"], "current_room_members": True},
                    "accept_invites": True,
                },
            },
        },
    )
    persist_offline_entity_accounts(config, paths)
    publish_api_config(main.app, config)
    bind_test_embedded_runtime(
        main.app,
        agent_reply_memberships=AgentReplyMembershipIndex(),
        refresh_agent_reply_memberships_when_needed=AsyncMock(),
    )

    response = _get(_ALICE)
    assert response.status_code == 200
    assert response.json() == {"agents": [{"user_id": "@mindroom_helper:localhost", "kind": "agent"}]}


@pytest.mark.parametrize("unavailable", [False, True])
def test_membership_refresh_rebinds_config(paths: RuntimePaths, unavailable: bool) -> None:
    """A replacement publication during refresh must not leak agents from the old config."""
    config = Config(agents={"helper": AgentConfig(display_name="Helper")}, administrators=[_ALICE])
    persist_offline_entity_accounts(config, paths)
    publish_api_config(main.app, config)
    state = require_api_state(main.app)

    async def reload() -> None:
        state.snapshot = replace(state.snapshot, runtime_config=None if unavailable else Config())

    refresh = AsyncMock(side_effect=reload)
    bind_test_embedded_runtime(main.app, refresh_agent_reply_memberships_when_needed=refresh)
    response = _get(_ALICE)
    refresh.assert_awaited_once_with()
    assert response.status_code == (503 if unavailable else 200)
    if not unavailable:
        assert response.json() == {"agents": []}
