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


@pytest.fixture(autouse=True)
def _restore_library_logging(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(logging_config, "_library_logging", False)


@pytest.fixture(
    params=[
        pytest.param(("calls", _CALLS, r"calls\.agents references unknown agent\(s\): mind_alice"), id="calls"),
        pytest.param(
            (
                "egress_broker",
                {"services": {"svc": {"preset": "openai", "agents": ["research", "mind_alice"]}}},
                r"egress_broker\.services\.svc\.agents references unknown agent\(s\): mind_alice",
            ),
            id="egress",
        ),
        pytest.param(
            ("room_thread_summary_models", {"mind_alice": "default"}, "must be a room key"),
            id="room-summary",
        ),
        pytest.param(("teams", {"support_team": _TEAM}, "Team 'support_team' references unknown agent"), id="team"),
        pytest.param(
            ("agents", {"coordinator": _COORDINATOR}, "delegates to unknown agent 'mind_alice'"),
            id="delegate",
        ),
    ],
)
def personal_reference(request: pytest.FixtureRequest) -> tuple[dict[str, Any], str, str]:
    """An authored config with one independently validated reference to an unexpanded agent."""
    section, values, error = request.param
    data = _config()
    data.setdefault(section, {}).update(deepcopy(values))
    return data, section, error


def test_validate_config_with_personal_reference(
    personal_reference: tuple[dict[str, Any], str, str],
    tmp_path: Path,
) -> None:
    """A roomless agent can run without dropping authored settings or changing the input mapping."""
    data, section, _ = personal_reference
    original = deepcopy(data)
    validated = validate_config(data, agent="research", storage=tmp_path / "storage")
    assert "mind_alice" not in validated.agents
    assert validated.authored_model_dump()[section] == original[section]
    assert data == original


def test_ephemeral_cli_with_personal_reference(
    personal_reference: tuple[dict[str, Any], str, str],
    cli: Cli,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The CLI runs a static agent from YAML without provisioning a personal agent."""
    data, _, _ = personal_reference
    path = cli.config(data)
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


@pytest.mark.parametrize("empty_templates", [False, True], ids=["absent", "empty"])
def test_personal_references_stay_strict_without_templates(
    personal_reference: tuple[dict[str, Any], str, str],
    tmp_path: Path,
    *,
    empty_templates: bool,
) -> None:
    """The offline mode does not accept unresolved names when there are no templates."""
    data, _, error = personal_reference
    data.pop("personal_agents")
    if empty_templates:
        data["personal_agents"] = {}
    with pytest.raises(ValidationError, match=error):
        validate_config(data, agent="research", storage=tmp_path / "storage")


def test_personal_call_profile_is_validated(tmp_path: Path) -> None:
    """Setting aside a personal-agent assignment must still validate the assigned profile's name."""
    data = _config() | {"calls": _CALLS | {"agents": {"mind_alice": "missing"}}}
    with pytest.raises(ValueError, match=r"calls\.agents references unknown profile\(s\): missing"):
        validate_config(data, agent="research", storage=tmp_path / "storage")


@pytest.mark.parametrize(
    ("fields", "error"),
    [
        pytest.param({"model": "missing"}, "Unknown model.*missing", id="model"),
        pytest.param({"delegate_to": ["missing"]}, "delegates to unknown agent 'missing'", id="delegate"),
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


def test_personal_agent_probe_allows_possible_unexpanded_delegates(tmp_path: Path) -> None:
    """Static, self, and possible roster targets remain valid when probing a template offline."""
    data = _config()
    template = data["personal_agents"]["mind"]
    template["agent"]["delegate_to"] = ["research", "mind", "mind_alice", "helper_bob_agent"]
    data["personal_agents"]["helper"] = {"name": "helper_{username}_agent", "agent": {"display_name": "Helper"}}
    config = validate_config(data, agent="research", storage=tmp_path / "storage")
    assert set(config.agents) == {"research"}
    assert config.authored_model_dump()["personal_agents"] == data["personal_agents"]


def test_only_personal_summary_room_check_is_deferred(tmp_path: Path) -> None:
    """Neither summary model aliases nor other room references are exempt from validation."""
    data = _config() | {"room_thread_summary_models": {"mind_alice": "missing"}}
    with pytest.raises(ConfigRuntimeValidationError, match=r"Unknown model for room_thread_summary_models\.mind_alice"):
        validate_config(data, agent="research", storage=tmp_path / "storage")
    data["room_thread_summary_models"]["mind_alice"] = "default"
    data["room_models"] = {"unknown_room": "default"}
    with pytest.raises(ValidationError, match="room_models -> unknown_room"):
        validate_config(data, agent="research", storage=tmp_path / "storage")


@pytest.mark.parametrize("unknown_room", ["#ideas:example.org", "loby"], ids=["outside-alias", "typo"])
def test_summary_room_keys_are_validated_with_personal_agents(tmp_path: Path, unknown_room: str) -> None:
    """Unknown room keys and aliases are rejected without rejecting rooms or possible personal agents."""
    summaries = dict.fromkeys(("mind_alice", "lobby", "#lobby:localhost", "!outside:example.org"), "default")
    data = _config() | {
        "rooms": {"lobby": {}},
        "room_thread_summary_models": summaries | {unknown_room: "default"},
    }
    with pytest.raises(ValidationError, match=re.escape(f"room_thread_summary_models -> {unknown_room}")):
        validate_config(data, agent="research", storage=tmp_path / "storage")

    data["room_thread_summary_models"] = summaries
    config = validate_config(data, agent="research", storage=tmp_path / "storage")
    assert config.room_thread_summary_models == summaries


def test_private_member_of_unrelated_team_is_rejected(tmp_path: Path) -> None:
    """Deferring absent members must not hide a concrete private member of a configured team."""
    data = _config() | {"teams": {"support_team": _TEAM | {"agents": ["mind_alice", "private_research"]}}}
    data["agents"]["private_research"] = {"display_name": "Private Research", "private": {"per": "user"}}
    with pytest.raises(ValidationError, match="includes private agent 'private_research'"):
        validate_config(data, agent="research", storage=tmp_path / "storage")


@pytest.mark.parametrize("via", [None, "coordinator", "research"], ids=["target", "direct", "transitive"])
def test_unexpanded_agent_target_is_rejected(tmp_path: Path, via: str | None) -> None:
    """Headless cannot target an unexpanded agent or reach one through delegation."""
    data = _config()
    if via is None:
        target, reason = "mind_alice", "no agent named 'mind_alice' is configured"
    else:
        data["agents"]["coordinator"] = deepcopy(_COORDINATOR)
        if via == "research":
            data["agents"]["research"]["delegate_to"] = ["coordinator"]
        target, reason = via, "agent 'coordinator': delegates to unknown agent 'mind_alice'"
    with pytest.raises(HeadlessConfigError, match=reason):
        validate_config(data, agent=target, storage=tmp_path / "storage")


@pytest.mark.asyncio
async def test_unexpanded_team_member_is_rejected(tmp_path: Path) -> None:
    """Headless cannot run the team containing the unexpanded agent."""
    data = _config() | {"teams": {"support_team": deepcopy(_TEAM)}}
    with pytest.raises(HeadlessConfigError, match="Team 'support_team' references unknown agent 'mind_alice'"):
        await run_team(data, team="support_team", prompt="go", storage=tmp_path / "storage")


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
