"""Managed entity recognition in requester identity checks."""

from __future__ import annotations

from collections import Counter
from typing import TYPE_CHECKING
from unittest.mock import Mock

import nio
import pytest

from mindroom import constants, entity_resolution, requester_identity
from mindroom.agent_reply_membership import AgentReplyMembershipIndex
from mindroom.authorization import classify_responder_candidates_from_cached_room
from mindroom.config.agent import AgentConfig, AgentPrivateConfig
from mindroom.config.main import Config
from mindroom.constants import ROUTER_AGENT_NAME
from mindroom.entity_resolution import entity_identity_registry
from mindroom.matrix import state as matrix_state
from mindroom.matrix.state import MatrixState
from mindroom.matrix_identifiers import agent_username_localpart
from mindroom.requester_identity import (
    is_human_requester_id,
    is_managed_entity_id,
    is_persisted_managed_entity_id,
    resolve_human_requester_alias,
)
from tests.matrix_state_helpers import save_matrix_state
from tests.runtime_fixture_helpers import bind_runtime_paths, runtime_paths_for, test_runtime_paths

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path


def test_human_without_internal_user_only_derives_domain_for_managed_check(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The managed-account check and Matrix state read share the same single domain derivation."""
    paths = test_runtime_paths(tmp_path)
    config = bind_runtime_paths(Config(agents={"helper": AgentConfig(display_name="Helper")}), paths)
    assert config.mindroom_user is None
    homeserver = Mock(return_value="https://custom.example")
    monkeypatch.setattr(requester_identity, "runtime_matrix_homeserver", homeserver)
    monkeypatch.setattr(constants, "runtime_matrix_homeserver", homeserver)
    assert is_human_requester_id("@alice:custom.example", config, paths)
    homeserver.assert_called_once_with(paths)
    assert not is_human_requester_id("@mindroom_helper:custom.example", config, paths)


def test_private_scan_exception_is_returned_by_discovery_but_raised_by_the_list_projection(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A scan that raises is not a completed scan with zero owners."""
    config = Config(
        agents={
            "pal": AgentConfig(display_name="Pal", private=AgentPrivateConfig(per="user")),
            "shared": AgentConfig(display_name="Shared"),
        },
    )
    paths = test_runtime_paths(tmp_path)
    error = OSError("private scan aborted")
    monkeypatch.setattr(requester_identity, "scan_private_instances_for_agent", Mock(side_effect=error))

    listing = requester_identity.discover_agent_instances(config, paths, config.agents)
    assert listing.instances == [("shared", None)]
    assert listing.incomplete_agents == {"pal"}
    assert listing.uncertain_scopes == {("pal", None)}
    assert listing.errors == (error,)
    with pytest.raises(OSError, match="private scan aborted"):
        requester_identity.agent_instances(config, paths, config.agents)
    on_incomplete = Mock()
    assert list(
        requester_identity.agent_execution_instances(config, paths, config.agents, on_incomplete=on_incomplete),
    ) == [("shared", None)]
    on_incomplete.assert_called_once_with()


def test_managed_entity_check_reads_matrix_state_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """One check reads Matrix state once for all entities, and still knows persisted accounts and generated IDs.

    API requests run this check hundreds of times, so a state read per entity made the Connections page slow.
    """
    config = bind_runtime_paths(
        Config(agents={name: AgentConfig(display_name=name.title()) for name in ("helper", "coder", "writer")}),
        test_runtime_paths(tmp_path),
    )
    runtime_paths = runtime_paths_for(config)
    state = MatrixState.load(runtime_paths=runtime_paths)
    state.add_account("agent_coder", "renamed_coder", "pw", domain="localhost")
    state.add_account("agent_helper", "helper", "pw", domain="old.example")
    save_matrix_state(state, runtime_paths)
    reads = 0
    cache_key = matrix_state._matrix_state_cache_key

    def counting_cache_key(state_file: Path) -> tuple[Path, int, int | None, int | None]:
        nonlocal reads
        reads += 1
        return cache_key(state_file)

    monkeypatch.setattr(matrix_state, "_matrix_state_cache_key", counting_cache_key)

    assert is_managed_entity_id("@renamed_coder:localhost", config, runtime_paths)
    assert is_managed_entity_id("@helper:old.example", config, runtime_paths)
    # Coder's saved account was renamed, so only the generated ID can match.
    assert is_managed_entity_id("@mindroom_coder:localhost", config, runtime_paths)
    assert not is_managed_entity_id("@alice:localhost", config, runtime_paths)
    assert reads == 4

    # Persisted managed-entity checks accept only prepared accounts, never unconfigured synthetic generated IDs.
    assert is_persisted_managed_entity_id("@renamed_coder:localhost", config, runtime_paths)
    assert is_persisted_managed_entity_id("@helper:old.example", config, runtime_paths)
    assert not is_persisted_managed_entity_id("@mindroom_coder:localhost", config, runtime_paths)
    assert not is_persisted_managed_entity_id("@alice:localhost", config, runtime_paths)


@pytest.mark.usefixtures("enforce_turn_authorization")
def test_authorizing_a_message_derives_entity_identities_once_for_every_responder(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Every agent authorizes each message against each responder, so those checks must not derive identities again.

    Deriving every entity's Matrix IDs per check made a burst of messages to a room of 20 agents cost the fourth
    power of the agent count and held each agent's prompt for seconds behind the others.
    """
    config = bind_runtime_paths(
        Config(agents={f"agent{i:02d}": AgentConfig(display_name=f"Agent {i}", rooms=["lobby"]) for i in range(12)}),
        test_runtime_paths(tmp_path),
    )
    runtime_paths = runtime_paths_for(config)
    registry = entity_identity_registry(config, runtime_paths)
    room = nio.MatrixRoom("!lobby:localhost", registry.current_id(ROUTER_AGENT_NAME).full_id)
    for matrix_id in registry.current_ids.values():
        room.add_member(matrix_id.full_id, None, None)
    room.add_member("@alice:localhost", None, None)
    # Both identity sets are derived here, once, as the first message after a start derives them.
    assert not is_managed_entity_id("@alice:localhost", config, runtime_paths)
    derivations: Counter[str] = Counter()

    def counted[**P, T](name: str, function: Callable[P, T]) -> Callable[P, T]:
        def count(*args: P.args, **kwargs: P.kwargs) -> T:
            derivations[name] += 1
            return function(*args, **kwargs)

        return count

    monkeypatch.setattr(
        requester_identity,
        "agent_username_localpart",
        counted("generated ID", agent_username_localpart),
    )
    monkeypatch.setattr(
        entity_resolution,
        "_persisted_entity_id_map",
        counted("registry", entity_resolution._persisted_entity_id_map),
    )

    decisions = [
        classify_responder_candidates_from_cached_room(
            room,
            "@alice:localhost",
            config,
            runtime_paths,
            AgentReplyMembershipIndex(),
        )
        for _ in range(3)
    ]

    assert len(decisions[0].allowed) + len(decisions[0].pending) == 12
    assert decisions[1:] == decisions[:1] * 2
    # Without the memo, each classification derived both sets once per responder, at every check.
    assert derivations == Counter()


def test_managed_entity_ids_follow_renamed_accounts_and_added_agents(tmp_path: Path) -> None:
    """Remembered managed IDs are derived again when the persisted accounts or the configured entities change."""
    config = bind_runtime_paths(
        Config(agents={"helper": AgentConfig(display_name="Helper")}),
        test_runtime_paths(tmp_path),
    )
    runtime_paths = runtime_paths_for(config)
    assert not is_managed_entity_id("@renamed_helper:localhost", config, runtime_paths)
    assert not is_managed_entity_id("@mindroom_coder:localhost", config, runtime_paths)

    state = MatrixState.load(runtime_paths=runtime_paths)
    state.add_account("agent_helper", "renamed_helper", "pw", domain="localhost")
    state.add_account("agent_coder", "coder_account", "pw", domain="localhost")
    save_matrix_state(state, runtime_paths)
    config.agents["coder"] = AgentConfig(display_name="Coder")

    assert is_managed_entity_id("@renamed_helper:localhost", config, runtime_paths)
    assert is_managed_entity_id("@mindroom_coder:localhost", config, runtime_paths)
    registry = entity_identity_registry(config, runtime_paths)
    assert registry.current_entity_name_for_user_id("@renamed_helper:localhost") == "helper"
    assert registry.current_entity_name_for_user_id("@coder_account:localhost") == "coder"


@pytest.mark.parametrize("owner_persisted", [False, True])
def test_the_owners_generated_id_is_a_managed_bot_only_once_its_account_is_persisted(
    tmp_path: Path,
    *,
    owner_persisted: bool,
) -> None:
    """Anyone may register the owner's generated name while no owner account exists, and is then a person."""
    guess = "@mindroom_router:localhost"
    config = bind_runtime_paths(
        Config(
            agents={"helper": AgentConfig(display_name="Helper")},
            authorization={"aliases": {"@alice:localhost": [guess]}},
        ),
        test_runtime_paths(tmp_path),
    )
    runtime_paths = runtime_paths_for(config)
    if not owner_persisted:
        state = MatrixState.load(runtime_paths=runtime_paths)
        del state.accounts[f"agent_{ROUTER_AGENT_NAME}"]
        save_matrix_state(state, runtime_paths)

    assert is_managed_entity_id(guess, config, runtime_paths) is owner_persisted
    assert is_human_requester_id(guess, config, runtime_paths) is not owner_persisted
    granted = guess if owner_persisted else "@alice:localhost"
    assert resolve_human_requester_alias(guess, config, runtime_paths) == granted
    # Another entity's generated ID stays reserved before its account exists.
    assert is_managed_entity_id("@mindroom_helper:localhost", config, runtime_paths)
