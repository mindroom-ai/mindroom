"""Tests for runtime-derived entity resolution helpers."""

from __future__ import annotations

from typing import TYPE_CHECKING

import nio
import pytest

from mindroom.authorization import configured_responder_entities_for_room
from mindroom.config.agent import AgentConfig, TeamConfig
from mindroom.config.calls import CallsConfig, RealtimeCallProfile
from mindroom.config.main import Config
from mindroom.config.models import ModelConfig
from mindroom.config.runtime import validate_config_with_runtime
from mindroom.constants import ROUTER_AGENT_NAME, resolve_runtime_paths
from mindroom.entity_resolution import (
    DuplicateManagedEntityIdentityError,
    MissingManagedEntityAccountError,
    configured_bot_user_ids_for_room,
    configured_call_agent_name_for_room,
    configured_routable_entity_names_for_room,
    entity_identity_registry,
    persisted_bot_user_ids,
    prepared_entity_names_by_user_id,
)
from mindroom.matrix import state as matrix_state
from mindroom.matrix.identity import MatrixID, managed_account_key
from mindroom.matrix.state import MatrixState
from tests.matrix_state_helpers import save_matrix_state
from tests.runtime_fixture_helpers import bind_runtime_paths, runtime_paths_for

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from mindroom.constants import RuntimePaths


def _call_config(tmp_path: Path, **accept_invites_by_agent: bool) -> Config:
    runtime_paths = resolve_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=tmp_path / "mindroom_data",
        process_env={},
    )
    return bind_runtime_paths(
        Config(
            agents={
                name: AgentConfig(display_name=name.title(), accept_invites=accept_invites)
                for name, accept_invites in accept_invites_by_agent.items()
            },
            calls=CallsConfig(
                enabled=True,
                profiles={
                    "voice": RealtimeCallProfile(
                        backend="realtime",
                        model="gpt-realtime",
                        credentials_service="openai",
                        voice="marin",
                    ),
                },
                agents=dict.fromkeys(accept_invites_by_agent, "voice"),
            ),
        ),
        runtime_paths=runtime_paths,
    )


def test_configured_bot_user_ids_for_room_includes_agents_teams_and_router(tmp_path: Path) -> None:
    """Room membership resolution returns agent, team, and router bot user IDs."""
    config = bind_runtime_paths(
        Config(
            agents={
                "general": AgentConfig(display_name="General", role="General agent", rooms=["!room:server"]),
                "other": AgentConfig(display_name="Other", role="Other agent", rooms=["!other:server"]),
            },
            teams={
                "team": TeamConfig(
                    display_name="Team",
                    role="Team role",
                    agents=["general"],
                    rooms=["!room:server"],
                ),
            },
        ),
        runtime_paths=resolve_runtime_paths(
            config_path=tmp_path / "config.yaml",
            storage_path=tmp_path / "mindroom_data",
            process_env={},
        ),
    )
    runtime_paths = runtime_paths_for(config)
    state = MatrixState()
    state.add_account(f"agent_{ROUTER_AGENT_NAME}", "mindroom_router", "pw", domain="localhost")
    state.add_account("agent_general", "mindroom_general", "pw", domain="localhost")
    state.add_account("agent_other", "mindroom_other", "pw", domain="localhost")
    state.add_account("agent_team", "mindroom_team", "pw", domain="localhost")
    save_matrix_state(state, runtime_paths)

    user_ids = configured_bot_user_ids_for_room(config, "!room:server", runtime_paths)

    assert user_ids == {
        f"@mindroom_{ROUTER_AGENT_NAME}:localhost",
        "@mindroom_general:localhost",
        "@mindroom_team:localhost",
    }


def test_configured_bot_user_ids_for_room_uses_persisted_current_user_ids(tmp_path: Path) -> None:
    """Room membership user IDs should resolve through live persisted account user IDs."""
    config = bind_runtime_paths(
        Config(
            agents={
                "general": AgentConfig(display_name="General", role="General agent", rooms=["!room:server"]),
            },
            teams={
                "team": TeamConfig(
                    display_name="Team",
                    role="Team role",
                    agents=["general"],
                    rooms=["!room:server"],
                ),
            },
        ),
        runtime_paths=resolve_runtime_paths(
            config_path=tmp_path / "config.yaml",
            storage_path=tmp_path / "mindroom_data",
            process_env={},
        ),
    )
    runtime_paths = runtime_paths_for(config)
    state = MatrixState()
    state.add_account(f"agent_{ROUTER_AGENT_NAME}", "actual_router", "pw", domain="matrix.example")
    state.add_account("agent_general", "actual_general", "pw", domain="matrix.example")
    state.add_account("agent_team", "actual_team", "pw", domain="matrix.example")
    save_matrix_state(state, runtime_paths)

    user_ids = configured_bot_user_ids_for_room(config, "!room:server", runtime_paths)

    assert user_ids == {
        "@actual_router:matrix.example",
        "@actual_general:matrix.example",
        "@actual_team:matrix.example",
    }


@pytest.mark.parametrize(
    ("namespace", "canonical_alias", "expected"),
    [
        ("team1", "#dev:localhost", None),
        ("", "#dev:other.org", None),
        ("team1", "#dev_team1:localhost", "a"),
        ("", "#dev:localhost", "a"),
    ],
    ids=["namespace-missing", "other-server", "namespaced", "plain"],
)
def test_live_canonical_alias_selects_configured_responders_only_when_it_is_the_managed_alias(
    tmp_path: Path,
    namespace: str,
    canonical_alias: str,
    expected: str | None,
) -> None:
    """A room outside MindRoom whose alias only shares a room key's localpart answers with the agents present."""
    runtime_paths = resolve_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=tmp_path / "mindroom_data",
        process_env={"MATRIX_HOMESERVER": "http://localhost:8008", "MINDROOM_NAMESPACE": namespace},
    )
    config = bind_runtime_paths(
        Config(agents={"a": AgentConfig(display_name="A", rooms=["dev"])}),
        runtime_paths,
    )
    room = nio.MatrixRoom("!other:localhost", "@user:localhost")
    room.canonical_alias = canonical_alias

    responders = configured_responder_entities_for_room(room, config, runtime_paths)

    expected_ids = None if expected is None else [entity_identity_registry(config, runtime_paths).current_id(expected)]
    assert responders == expected_ids


def test_configured_call_agent_includes_authorized_ad_hoc_invited_room(tmp_path: Path) -> None:
    """A calls-enabled agent may answer in a room accepted through its invite policy."""
    config = _call_config(tmp_path, general=True, other=False)
    runtime_paths = runtime_paths_for(config)
    assert (
        configured_call_agent_name_for_room(
            config,
            "!agent-call:server",
            runtime_paths,
            invited_rooms_by_agent={"general": {"!agent-call:server"}},
            personal_rooms_by_agent={},
        )
        == "general"
    )


def test_configured_call_agent_rejects_ambiguous_invited_room(tmp_path: Path) -> None:
    """One ad-hoc room cannot silently select between two calls-enabled invitees."""
    config = _call_config(tmp_path, general=True, other=True)
    runtime_paths = runtime_paths_for(config)
    with pytest.raises(ValueError, match="general, other"):
        configured_call_agent_name_for_room(
            config,
            "!agent-call:server",
            runtime_paths,
            invited_rooms_by_agent={
                "general": {"!agent-call:server"},
                "other": {"!agent-call:server"},
            },
            personal_rooms_by_agent={},
        )


def test_explicit_call_room_owner_overrides_ambiguous_invited_membership(tmp_path: Path) -> None:
    """Explicit room configuration wins over stale overlapping invite state."""
    config = _call_config(tmp_path, general=True, other=True)
    config.agents["general"].rooms = ["!agent-call:server"]

    assert (
        configured_call_agent_name_for_room(
            config,
            "!agent-call:server",
            runtime_paths_for(config),
            invited_rooms_by_agent={
                "general": {"!agent-call:server"},
                "other": {"!agent-call:server"},
            },
            personal_rooms_by_agent={},
        )
        == "general"
    )


def test_multiple_configured_call_agents_fail_closed_without_mixing_invited_agents(tmp_path: Path) -> None:
    """Multiple configured call agents fail closed immediately, naming only the configured agents."""
    config = _call_config(tmp_path, general=True, other=True, third=True)
    config.agents["general"].rooms = ["!agent-call:server"]
    config.agents["other"].rooms = ["!agent-call:server"]

    with pytest.raises(
        ValueError,
        match=r"^calls\.agents resolves multiple agents for live room !agent-call:server: general, other$",
    ):
        configured_call_agent_name_for_room(
            config,
            "!agent-call:server",
            runtime_paths_for(config),
            invited_rooms_by_agent={"third": {"!agent-call:server"}},
            personal_rooms_by_agent={},
        )


def test_configured_call_agent_ignores_stale_invites_when_acceptance_is_disabled(tmp_path: Path) -> None:
    """Disabling invite acceptance revokes persisted ad-hoc call-room ownership."""
    config = _call_config(tmp_path, general=False)
    runtime_paths = runtime_paths_for(config)
    assert (
        configured_call_agent_name_for_room(
            config,
            "!agent-call:server",
            runtime_paths,
            invited_rooms_by_agent={"general": {"!agent-call:server"}},
            personal_rooms_by_agent={},
        )
        is None
    )


def test_configured_call_agent_uses_live_invited_room_state(tmp_path: Path) -> None:
    """Call ownership follows the invite lifecycle's current in-memory state."""
    config = _call_config(tmp_path, general=True)
    runtime_paths = runtime_paths_for(config)
    invited_rooms: set[str] = set()
    invited_rooms_by_agent = {"general": invited_rooms}

    assert (
        configured_call_agent_name_for_room(
            config,
            "!agent-call:server",
            runtime_paths,
            invited_rooms_by_agent=invited_rooms_by_agent,
            personal_rooms_by_agent={},
        )
        is None
    )

    invited_rooms.add("!agent-call:server")

    assert (
        configured_call_agent_name_for_room(
            config,
            "!agent-call:server",
            runtime_paths,
            invited_rooms_by_agent=invited_rooms_by_agent,
            personal_rooms_by_agent={},
        )
        == "general"
    )


def test_entity_identity_registry_uses_only_persisted_current_ids(tmp_path: Path) -> None:
    """Runtime identity should be exact persisted entity aliases to Matrix IDs."""
    config = bind_runtime_paths(
        Config(
            agents={
                "general": AgentConfig(display_name="General", role="General agent"),
            },
        ),
        runtime_paths=resolve_runtime_paths(
            config_path=tmp_path / "config.yaml",
            storage_path=tmp_path / "mindroom_data",
            process_env={},
        ),
    )
    runtime_paths = runtime_paths_for(config)
    state = MatrixState()
    state.add_account(f"agent_{ROUTER_AGENT_NAME}", "mindroom_router_oldns", "pw", domain="localhost")
    state.add_account("agent_general", "mindroom_general_oldns", "pw", domain="localhost")
    save_matrix_state(state, runtime_paths)

    identity = entity_identity_registry(config, runtime_paths)

    assert identity.current_ids["general"].full_id == "@mindroom_general_oldns:localhost"
    assert identity.current_entity_name_for_user_id("@mindroom_general_oldns:localhost") == "general"
    assert identity.current_entity_name_for_user_id("@mindroom_general:localhost") is None
    # Team resolution names the router too, and an unmanaged member by its username.
    assert identity.entity_name_or_username(MatrixID.parse("@mindroom_router_oldns:localhost")) == ROUTER_AGENT_NAME
    assert identity.entity_name_or_username(MatrixID.parse("@mindroom_general:localhost")) == "mindroom_general"


def test_entity_identity_registry_requires_prepared_entity_accounts(tmp_path: Path) -> None:
    """Runtime identity lookup fails at the account-preparation boundary."""
    runtime_paths = resolve_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=tmp_path / "mindroom_data",
        process_env={},
    )
    config = validate_config_with_runtime(
        Config(
            agents={"general": AgentConfig(display_name="General", role="General agent")},
            models={"default": ModelConfig(provider="openai", id="test-model")},
        ).authored_model_dump(),
        runtime_paths,
    )

    with pytest.raises(MissingManagedEntityAccountError, match="general"):
        entity_identity_registry(config, runtime_paths)


def test_persisted_bot_user_ids_keep_removed_entities_and_skip_internal_user(tmp_path: Path) -> None:
    """Every persisted bot account counts, whether or not it is configured, but the internal user never does."""
    runtime_paths = resolve_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=tmp_path / "mindroom_data",
        process_env={},
    )
    state = MatrixState()
    state.add_account(f"agent_{ROUTER_AGENT_NAME}", "mindroom_router", "pw", domain="server")
    state.add_account("agent_retired", "mindroom_retired", "pw", domain="server")
    state.add_account("agent_legacy", "mindroom_legacy", "pw")
    state.add_account("agent_user", "mindroom_user", "pw", domain="server")
    save_matrix_state(state, runtime_paths)

    assert persisted_bot_user_ids(runtime_paths) == frozenset(
        {"@mindroom_router:server", "@mindroom_retired:server", "@mindroom_legacy:mindroom.chat"},
    )


def test_entity_identity_registry_rejects_duplicate_persisted_entity_ids(tmp_path: Path) -> None:
    """Persisted Matrix IDs must map to one configured entity alias."""
    config = bind_runtime_paths(
        Config(
            agents={
                "general": AgentConfig(display_name="General", role="General agent"),
                "writer": AgentConfig(display_name="Writer", role="Writer agent"),
            },
        ),
        runtime_paths=resolve_runtime_paths(
            config_path=tmp_path / "config.yaml",
            storage_path=tmp_path / "mindroom_data",
            process_env={},
        ),
    )
    runtime_paths = runtime_paths_for(config)
    state = MatrixState()
    state.add_account(f"agent_{ROUTER_AGENT_NAME}", "mindroom_router", "pw", domain="localhost")
    state.add_account("agent_general", "shared_bot", "pw", domain="localhost")
    state.add_account("agent_writer", "shared_bot", "pw", domain="localhost")
    save_matrix_state(state, runtime_paths)

    with pytest.raises(DuplicateManagedEntityIdentityError, match="shared_bot"):
        entity_identity_registry(config, runtime_paths)


def test_prepared_entity_names_skip_entities_without_accounts(tmp_path: Path) -> None:
    """Entities whose Matrix accounts are prepared are named by their user ID; one not prepared yet is left out."""
    config = Config(agents={"mind": AgentConfig(display_name="Mind"), "pal": AgentConfig(display_name="Pal")})
    runtime_paths = resolve_runtime_paths(config_path=tmp_path / "config.yaml", storage_path=tmp_path)
    domain = config.get_domain(runtime_paths)
    state = MatrixState.load(runtime_paths=runtime_paths)
    state.add_account(managed_account_key("mind"), "mindroom_mind", "pw", domain=domain)
    save_matrix_state(state, runtime_paths)

    assert prepared_entity_names_by_user_id(config, runtime_paths) == {f"@mindroom_mind:{domain}": "mind"}


@pytest.mark.parametrize("resolve", [entity_identity_registry, prepared_entity_names_by_user_id])
def test_resolving_every_entity_reads_matrix_state_once(
    resolve: Callable[[Config, RuntimePaths], object],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Resolving every configured entity reads Matrix state once, not once per entity.

    Message handling builds the identity registry many times per turn.
    """
    config = bind_runtime_paths(
        Config(agents={name: AgentConfig(display_name=name.title()) for name in ("general", "writer", "coder")}),
        runtime_paths=resolve_runtime_paths(
            config_path=tmp_path / "config.yaml",
            storage_path=tmp_path / "mindroom_data",
            process_env={},
        ),
    )
    runtime_paths = runtime_paths_for(config)
    state = MatrixState()
    for entity_name in (ROUTER_AGENT_NAME, *config.agents):
        state.add_account(managed_account_key(entity_name), f"mindroom_{entity_name}", "pw", domain="localhost")
    save_matrix_state(state, runtime_paths)
    reads = 0
    cache_key = matrix_state._matrix_state_cache_key

    def counting_cache_key(state_file: Path) -> tuple[Path, int, int | None, int | None]:
        nonlocal reads
        reads += 1
        return cache_key(state_file)

    monkeypatch.setattr(matrix_state, "_matrix_state_cache_key", counting_cache_key)

    resolve(config, runtime_paths)

    assert reads == 1


def test_room_entity_lookup_reads_matrix_state_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Finding a room's agents and teams reads Matrix state once, not once per entity.

    Call reconciliation runs this for every joined room of every call agent.
    """
    config = bind_runtime_paths(
        Config(
            agents={
                "by_key": AgentConfig(display_name="By Key", rooms=["dev"]),
                "by_alias": AgentConfig(display_name="By Alias", rooms=["#dev:localhost"]),
                "by_id": AgentConfig(display_name="By ID", rooms=["!dev:localhost"]),
                "elsewhere": AgentConfig(display_name="Elsewhere", rooms=["lobby", "!other:localhost"]),
            },
            teams={"crew": TeamConfig(display_name="Crew", role="Crew", agents=["by_key"], rooms=["dev"])},
        ),
        runtime_paths=resolve_runtime_paths(
            config_path=tmp_path / "config.yaml",
            storage_path=tmp_path / "mindroom_data",
            process_env={"MATRIX_HOMESERVER": "http://localhost:8008"},
        ),
    )
    runtime_paths = runtime_paths_for(config)
    state = MatrixState()
    state.add_room("dev", "!dev:localhost", "#dev:localhost", "Dev")
    state.add_room("lobby", "!lobby:localhost", "#lobby:localhost", "Lobby")
    save_matrix_state(state, runtime_paths)
    reads = 0
    cache_key = matrix_state._matrix_state_cache_key

    def counting_cache_key(state_file: Path) -> tuple[Path, int, int | None, int | None]:
        nonlocal reads
        reads += 1
        return cache_key(state_file)

    monkeypatch.setattr(matrix_state, "_matrix_state_cache_key", counting_cache_key)

    names = configured_routable_entity_names_for_room(config, "!dev:localhost", runtime_paths)

    assert names == ["by_key", "by_alias", "by_id", "crew"]
    assert reads == 1
