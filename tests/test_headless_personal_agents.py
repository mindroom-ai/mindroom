"""Validate authored personal-agent references without using a Matrix instance's roster."""

from __future__ import annotations

import re
from copy import deepcopy
from typing import TYPE_CHECKING, Any

import pytest
from pydantic import ValidationError

from mindroom import logging_config
from mindroom.config.main import ConfigRuntimeValidationError
from mindroom.config.personal_agents import personal_agent_roster_path
from mindroom.config.runtime import validate_config_with_runtime
from mindroom.constants import resolve_runtime_paths
from mindroom.headless import HeadlessConfigError, HeadlessSession, run_team, validate_config
from tests.headless_cli_helpers import (
    cli_fixture,  # noqa: F401 - pytest fixture.
    run_state,
)
from tests.identity_helpers import persist_entity_accounts
from tests.minimal_agent_fixtures import ScriptedProvider

if TYPE_CHECKING:
    from pathlib import Path

    from tests.headless_cli_helpers import Cli


def _config() -> dict[str, Any]:
    return {
        "administrators": ["@alice:localhost"],
        "models": {"default": {"provider": "openai", "id": "scripted"}},
        "memory": "none",
        "agents": {"research": {"display_name": "Research", "include_default_tools": False}},
        "personal_agents": {"mind": {"agent": {"display_name": "{user_display_name}'s Mind", "model": "default"}}},
    }


_CALLS = {
    "profiles": {
        "voice": {"backend": "live", "model": "gpt-live-1", "credentials_service": "openai-live", "voice": "marin"},
    },
    "agents": {"mind_alice": "voice"},
}
_TEAM = {"display_name": "Support", "role": "Help with research", "agents": ["research", "mind_alice"]}
_COORDINATOR = {"display_name": "Coordinator", "delegate_to": ["mind_alice"]}


def _egress(*agents: str) -> dict[str, Any]:
    return {"services": {"svc": {"preset": "openai", "agents": list(agents)}}}


@pytest.fixture(autouse=True)
def _restore_library_logging(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(logging_config, "_library_logging", False)


@pytest.mark.parametrize("mode", ["absent", "empty", "production"])
@pytest.mark.parametrize(
    ("section", "values", "error"),
    [
        pytest.param("calls", _CALLS, r"calls\.agents references unknown agent\(s\): mind_alice", id="calls"),
        pytest.param(
            "egress_broker",
            _egress("research", "mind_alice"),
            r"egress_broker\.services\.svc\.agents references unknown agent\(s\): mind_alice",
            id="egress",
        ),
        pytest.param("room_thread_summary_models", {"mind_alice": "default"}, "must be a room key", id="summary"),
        pytest.param("teams", {"support_team": _TEAM}, "Team 'support_team' references unknown agent", id="team"),
        pytest.param("agents", {"coordinator": _COORDINATOR}, "delegates to unknown agent", id="delegate"),
    ],
)
def test_strict_personal_references(
    tmp_path: Path,
    mode: str,
    section: str,
    values: dict[str, Any],
    error: str,
) -> None:
    """Unresolved names are rejected with a known-empty roster or without templates."""
    data = _config()
    data.setdefault(section, {}).update(deepcopy(values))
    storage = tmp_path / "storage"
    if mode == "production":
        paths = resolve_runtime_paths(config_path=tmp_path / "config.yaml", storage_path=storage)
        with pytest.raises(ValidationError, match=error):
            validate_config_with_runtime(data, paths)
        return
    if mode == "absent":
        data.pop("personal_agents")
    else:
        data["personal_agents"] = {}
    with pytest.raises(ValidationError, match=error):
        validate_config(data, agent="research", storage=storage)


@pytest.fixture
def renamed_template_config() -> dict[str, Any]:
    """A provisioned agent retains its old name when the template pattern changes."""
    data = _config() | {
        "calls": _CALLS | {"agents": {"mind_bob": "voice"}},
        "egress_broker": _egress("research", "mind_bob"),
        "room_thread_summary_models": {"mind_bob": "default"},
        "teams": {"support_team": _TEAM | {"agents": ["research", "mind_bob"]}},
    }
    data["agents"]["coordinator"] = _COORDINATOR | {"delegate_to": ["mind_bob"]}
    template = data["personal_agents"]["mind"]
    template["name"] = "assistant_{username}"
    template["agent"]["delegate_to"] = ["research", "mind", "mind_bob"]
    template["users"] = {"@alice:example.org": {"delegate_to": ["mind_bob"]}}
    return data


def test_legacy_name_is_preserved(renamed_template_config: dict[str, Any], tmp_path: Path) -> None:
    """Offline validation preserves authored settings without expanding the roster or mutating the input."""
    original = deepcopy(renamed_template_config)
    config = validate_config(renamed_template_config, agent="research", storage=tmp_path / "storage")
    assert set(config.agents) == {"research", "coordinator"}
    authored = config.authored_model_dump()
    for section in ("calls", "egress_broker", "room_thread_summary_models", "teams", "agents", "personal_agents"):
        assert authored[section] == original[section]
    assert renamed_template_config == original


def test_ephemeral_cli_with_legacy_personal_agent_name(
    renamed_template_config: dict[str, Any],
    cli: Cli,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The CLI runs a static agent from YAML without provisioning a personal agent."""
    path = cli.config(renamed_template_config)
    original = path.read_bytes()
    ScriptedProvider(["done"]).install(monkeypatch)
    result = cli.invoke("run", "go", "--agent", "research", "--ephemeral", "--storage-path", str(cli.root))
    assert run_state(result)["text"] == "done"
    assert not cli.root.exists()
    assert path.read_bytes() == original


def test_ephemeral_cli_with_file_memory_and_incomplete_team(cli: Cli, monkeypatch: pytest.MonkeyPatch) -> None:
    """A static member can recall memory without using an unexpanded team's scope."""
    cli.config(_config() | {"memory": {"backend": "file"}, "teams": {"support_team": deepcopy(_TEAM)}})
    ScriptedProvider(["done"]).install(monkeypatch)
    result = cli.invoke("run", "go", "--agent", "research", "--ephemeral", "--storage-path", str(cli.root))
    assert run_state(result)["text"] == "done"


@pytest.mark.asyncio
async def test_session_with_personal_calls(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A session can serve a static agent even if calls are assigned to a personal agent."""
    data = _config() | {"calls": deepcopy(_CALLS)}
    ScriptedProvider(["done"]).install(monkeypatch)
    async with HeadlessSession(data, agent="research", storage=tmp_path / "storage") as session:
        assert (await session.send("go")).text == "done"


@pytest.mark.asyncio
async def test_run_team_with_unrelated_personal_team(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """An unrelated team with an unexpanded member does not block a fully configured team."""
    data = _config() | {"teams": {"support_team": deepcopy(_TEAM), "research_team": _TEAM | {"agents": ["research"]}}}
    ScriptedProvider(["done"]).install(monkeypatch)
    result = await run_team(data, team="research_team", prompt="go", storage=tmp_path / "storage")
    assert (result.completed, result.text) == (True, "done")


@pytest.mark.parametrize("target", ["mind", "mind_alice"], ids=["template", "unexpanded-agent"])
def test_personal_call_profile_is_validated(tmp_path: Path, target: str) -> None:
    """Template and possible roster targets are preserved, but their profiles must exist."""
    assignments = {target: "voice"}
    data = _config() | {"calls": _CALLS | {"agents": assignments}}
    storage = tmp_path / "storage"
    config = validate_config(data, agent="research", storage=storage)
    assert config.authored_model_dump()["calls"]["agents"] == assignments
    assert not config.calls.agents

    assignments[target] = "missing"
    with pytest.raises(ValueError, match=r"calls\.agents references unknown profile\(s\): missing"):
        validate_config(data, agent="research", storage=storage)


@pytest.mark.parametrize("target", ["router", "support_team", "not-an-agent!"])
def test_impossible_personal_call_targets_are_rejected(tmp_path: Path, target: str) -> None:
    """Offline expansion must not hide call assignments that cannot target a personal agent."""
    data = _config() | {
        "calls": _CALLS | {"agents": {target: "voice"}},
        "teams": {"support_team": _TEAM | {"agents": ["research"]}},
    }
    with pytest.raises(ValidationError, match=re.escape(f"calls.agents references unknown agent(s): {target}")):
        validate_config(data, agent="research", storage=tmp_path / "storage")


@pytest.mark.parametrize(
    ("fields", "error"),
    [
        pytest.param({"model": "missing"}, "Unknown model.*missing", id="model"),
        pytest.param({"delegate_to": ["bad-name!"]}, "delegates to unknown agent 'bad-name!'", id="delegate"),
    ],
)
@pytest.mark.parametrize("override", [False, True], ids=["template", "override"])
def test_personal_agent_probe_is_validated(
    tmp_path: Path,
    fields: dict[str, Any],
    error: str,
    *,
    override: bool,
) -> None:
    """The template and user overrides are checked even though none of them are provisioned."""
    data = _config()
    template = data["personal_agents"]["mind"]
    if override:
        template["users"] = {"@alice:localhost": fields}
    else:
        template["agent"].update(fields)
    with pytest.raises(ConfigRuntimeValidationError, match=f"personal_agents would generate an invalid agent.*{error}"):
        validate_config(data, agent="research", storage=tmp_path / "storage")


def test_possible_personal_summary_key_still_needs_a_model(tmp_path: Path) -> None:
    """Deferring the summary's key does not defer its model lookup."""
    data = _config() | {"room_thread_summary_models": {"mind_alice": "missing"}}
    with pytest.raises(ConfigRuntimeValidationError, match=r"Unknown model for room_thread_summary_models\.mind_alice"):
        validate_config(data, agent="research", storage=tmp_path / "storage")


def test_rooms_declared_only_by_personal_agents(tmp_path: Path) -> None:
    """Template and user rooms can be named by key or alias without a provisioned agent."""
    data = _config()
    template = data["personal_agents"]["mind"]
    template["agent"]["rooms"] = ["lobby"]
    template["users"] = {"@alice:example.org": {"rooms": ["studio"]}}
    room_refs = ["lobby", "studio", "#lobby:localhost", "#studio:localhost"]
    data["agents"]["research"].update(tools=["react"], listen={"rooms": room_refs, "tools": ["react"]})
    data["room_models"] = dict.fromkeys(room_refs, "default")
    # Without a roster, a bare name like "loby" might also be an old agent name.
    data["room_thread_summary_models"] = dict.fromkeys([*room_refs, "loby", "!outside:example.org"], "default")
    config = validate_config(data, agent="research", storage=tmp_path / "storage")
    assert config.room_models == data["room_models"]
    assert config.room_thread_summary_models == data["room_thread_summary_models"]
    assert config.agents["research"].listen is not None
    assert config.agents["research"].listen.rooms == room_refs
    assert not config.managed_room_keys()


def test_personal_onboarding_rooms_declared_only_by_personal_agents(tmp_path: Path) -> None:
    """Headless onboarding references can name template and override rooms without a roster."""
    data = _config()
    template = data["personal_agents"]["mind"]
    template["agent"]["rooms"] = ["lobby"]
    template["users"] = {"@alice:example.org": {"rooms": ["!studio:example.org"]}}
    rooms = ["lobby", "!studio:example.org"]
    data["personal_rooms"] = {"agent": "mind", "onboarding_rooms": rooms}
    storage = tmp_path / "storage"
    config = validate_config(data, agent="research", storage=storage)
    assert config.personal_rooms is not None
    assert config.personal_rooms.onboarding_rooms == rooms

    error = r"personal_rooms\.onboarding_rooms must name configured rooms"
    paths = resolve_runtime_paths(config_path=tmp_path / "config.yaml", storage_path=storage)
    with pytest.raises(ValidationError, match=error):
        validate_config_with_runtime(data, paths)
    data["personal_rooms"]["onboarding_rooms"] = [*rooms, "nowhere"]
    with pytest.raises(ValidationError, match=error):
        validate_config(data, agent="research", storage=storage)


def test_membership_access_rooms_declared_only_by_personal_agents(tmp_path: Path) -> None:
    """Headless membership grants can name managed keys from templates and overrides without a roster."""
    data = _config()
    template = data["personal_agents"]["mind"]
    template["agent"]["rooms"] = ["lobby"]
    template["users"] = {"@alice:example.org": {"rooms": ["studio"]}}
    rooms = ["lobby", "studio"]
    data["agents"]["research"]["access"] = {"members_of_rooms": rooms}
    storage = tmp_path / "storage"
    config = validate_config(data, agent="research", storage=storage)
    access = config.agents["research"].access
    assert access is not None
    assert access.members_of_rooms == rooms

    error = "members_of_rooms must reference configured managed room keys: research -> lobby, research -> studio"
    paths = resolve_runtime_paths(config_path=tmp_path / "config.yaml", storage_path=storage)
    with pytest.raises(ValidationError, match=error):
        validate_config_with_runtime(data, paths)
    data["agents"]["research"]["access"]["members_of_rooms"] = [*rooms, "nowhere"]
    with pytest.raises(ValidationError, match="managed room keys: research -> nowhere"):
        validate_config(data, agent="research", storage=storage)


@pytest.mark.parametrize(
    ("section", "room"),
    [("room_models", "nowhere"), ("room_thread_summary_models", "#ideas:example.org")],
)
def test_unmanaged_room_references_are_rejected(tmp_path: Path, section: str, room: str) -> None:
    """A room-only key or foreign summary alias still has to identify a room."""
    data = _config() | {section: {room: "default"}}
    with pytest.raises(ValidationError, match=re.escape(f"{section} -> {room}")):
        validate_config(data, agent="research", storage=tmp_path / "storage")


@pytest.mark.parametrize("target", ["router", "mind", "support_team", "bad-name!"])
@pytest.mark.parametrize("section", ["delegate_to", "teams", "egress_broker", "room_thread_summary_models"])
def test_impossible_roster_names_are_not_deferred(tmp_path: Path, target: str, section: str) -> None:
    """Impossible roster names fail in unrelated config, except actual summary rooms or teams."""
    data = _config() | {"teams": {"support_team": _TEAM | {"agents": ["research"]}}}
    storage = tmp_path / "storage"
    if section == "delegate_to":
        data["agents"]["coordinator"] = _COORDINATOR | {"delegate_to": [target]}
        error = f"Agent 'coordinator' delegates to unknown agent '{target}'"
    elif section == "teams":
        data["teams"]["support_team"]["agents"].append(target)
        error = f"Team 'support_team' references unknown agent '{target}'"
    elif section == "egress_broker":
        data[section] = _egress("research", target)
        error = f"egress_broker.services.svc.agents references unknown agent(s): {target}"
    else:
        data[section] = {target: "default"}
        if target == "support_team":
            assert validate_config(data, agent="research", storage=storage).room_thread_summary_models == data[section]
            return
        error = f"room_thread_summary_models -> {target}"
    with pytest.raises(ValidationError, match=re.escape(error)):
        validate_config(data, agent="research", storage=storage)
    if section == "room_thread_summary_models":
        data["rooms"] = {target: {}}
        assert validate_config(data, agent="research", storage=storage).room_thread_summary_models == data[section]


def test_private_member_of_unrelated_team_is_rejected(tmp_path: Path) -> None:
    """Deferring absent members must not hide a concrete private member of a configured team."""
    data = _config() | {"teams": {"support_team": _TEAM | {"agents": ["mind_alice", "private_research"]}}}
    data["agents"]["private_research"] = {"display_name": "Private Research", "private": {"per": "user"}}
    with pytest.raises(ValidationError, match="includes private agent 'private_research'"):
        validate_config(data, agent="research", storage=tmp_path / "storage")


def test_unexpanded_agent_reachable_by_transitive_delegation_is_rejected(tmp_path: Path) -> None:
    """Headless checks delegation through other static agents, not just the selected agent's targets."""
    data = _config()
    data["agents"]["coordinator"] = deepcopy(_COORDINATOR)
    data["agents"]["research"]["delegate_to"] = ["coordinator"]
    with pytest.raises(HeadlessConfigError, match="agent 'coordinator': delegates to unknown agent 'mind_alice'"):
        validate_config(data, agent="research", storage=tmp_path / "storage")


@pytest.mark.parametrize(
    ("flag", "target", "reason"),
    [
        ("--agent", "mind_alice", "no agent named 'mind_alice' is configured"),
        ("--team", "support_team", "Team 'support_team' references unknown agent 'mind_alice'"),
        ("--agent", "coordinator", "agent 'coordinator': delegates to unknown agent 'mind_alice'"),
    ],
)
def test_cli_unexpanded(cli: Cli, monkeypatch: pytest.MonkeyPatch, flag: str, target: str, reason: str) -> None:
    """A run still needs its selected target and all its reachable agents to be configured."""
    data = _config() | {"teams": {"support_team": deepcopy(_TEAM)}}
    data["agents"]["coordinator"] = deepcopy(_COORDINATOR)
    cli.config(data)
    model = ScriptedProvider()
    model.install(monkeypatch)
    error = run_state(cli.invoke("run", "go", flag, target, "--ephemeral"), code=2)["error"]
    assert error["type"] == "config_error"
    assert reason in error["message"]
    assert not model.requests


def test_headless_ignores_the_personal_roster_but_rejects_matrix_storage(tmp_path: Path) -> None:
    """Only the Matrix account guard inspects the supplied live storage; headless does not use its roster."""
    paths = resolve_runtime_paths(config_path=tmp_path / "config.yaml", storage_path=tmp_path)
    data = _config()
    config = validate_config(data, agent="research", storage=tmp_path)
    roster = personal_agent_roster_path(paths)
    roster.parent.mkdir(exist_ok=True)
    roster.write_text("not a roster")
    with pytest.raises(ConfigRuntimeValidationError, match=r"Personal agent roster .* is invalid"):
        validate_config_with_runtime(data, paths)
    assert set(validate_config(data, agent="research", storage=tmp_path).agents) == {"research"}
    persist_entity_accounts(config, paths)
    with pytest.raises(HeadlessConfigError, match="give headless runs a storage of their own"):
        validate_config(data, agent="research", storage=tmp_path)
    assert roster.read_text() == "not a roster"
