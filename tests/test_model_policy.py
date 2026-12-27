"""Per-entity ``allowed_models`` fences: their schema, static validation, and selection-surface reads."""

from __future__ import annotations

import re
from dataclasses import replace
from typing import TYPE_CHECKING

import pytest
from pydantic import ValidationError

from mindroom.ai_policy import selectable_models
from mindroom.config.agent import AgentConfig, TeamConfig
from mindroom.config.budgets import BudgetsConfig
from mindroom.config.main import Config
from mindroom.config.model_policy import (
    ModelPolicyError,
    _entity_allowed_models,
    check_model_allowed,
    transitive_fallback_refusal,
)
from mindroom.config.models import ModelConfig, ModelPricing
from mindroom.config.resolution import agent_model_references
from mindroom.config.runtime import validate_config_with_runtime
from mindroom.matrix.state import update_matrix_state
from mindroom.thread_models import resolve_thread_model_override, set_thread_model_override
from mindroom.turn_model import ModelScope, TurnBudget, resolve_team_turn_models, resolve_turn_model
from tests.runtime_fixture_helpers import bind_runtime_paths, runtime_paths_for, test_runtime_paths

if TYPE_CHECKING:
    from pathlib import Path

_LOCAL = "local_smart"
_CLOUD = "codex_gpt"


def _models() -> dict[str, ModelConfig]:
    return {
        name: ModelConfig(provider="openai", id=f"{name}-id", context_window=8192)
        for name in ("default", _LOCAL, _CLOUD, "compaction_local")
    }


def _config(**overrides: object) -> Config:
    return Config.model_validate({"models": _models(), **overrides})


def test_absent_fence_is_unrestricted() -> None:
    """An agent without ``allowed_models`` keeps today's behavior and answers every configured model."""
    config = _config(agents={"coder": AgentConfig(display_name="C", role="R", model=_LOCAL)})
    assert _entity_allowed_models(config, "coder") is None
    assert check_model_allowed(config, "coder", _CLOUD, site="test") is None
    assert selectable_models(config, ["coder"]) == frozenset(config.models)


@pytest.mark.parametrize("allowed", [[], ["nope"], ["local_smart@high"], ["local_smart", "local_smart"]])
def test_invalid_fence_entries(allowed: list[str]) -> None:
    """Reject an empty, unknown, level-suffixed, or duplicated allowlist before startup."""
    with pytest.raises(ValidationError, match="allowed_models"):
        _config(
            agents={
                "coder": AgentConfig(
                    display_name="C",
                    role="R",
                    model=_LOCAL,
                    allowed_models=allowed,
                ),
            },
        )


@pytest.mark.parametrize(
    "overrides",
    [
        {"model": _CLOUD},
        {"cheap_model": _CLOUD},
        {"default_subagent_model": _CLOUD},
        {"compaction": {"model": _CLOUD}},
        {"listen": {"rooms": ["development"], "model": _CLOUD}},
        {"skill_learning": {"model": _CLOUD}},
        {"skill_learning": {"triage_model": _CLOUD}},
    ],
)
def test_reference_outside_fence_is_refused(overrides: dict[str, object]) -> None:
    """Refuse an authored reply, cheap, subagent-default, compaction, listen, or skill-review model outside the fence."""
    with pytest.raises(ValidationError, match="allowed_models"):
        Config.model_validate(
            {
                "models": _models(),
                "agents": {
                    "coder": {
                        "display_name": "C",
                        "role": "R",
                        "model": _LOCAL,
                        "allowed_models": [_LOCAL],
                        **overrides,
                    },
                },
            },
        )


def test_reasoning_level_inherits_base_alias() -> None:
    """A reasoning variant is allowed when its base alias is, and refused when its base is not."""
    config = _config(
        agents={"coder": AgentConfig(display_name="C", role="R", model=_LOCAL, allowed_models=[_LOCAL])},
    )
    config.models["local_smart@high"] = ModelConfig(
        provider="openai",
        id="local-high",
        context_window=8192,
        reasoning={"levels": ["high"], "default": "high"},
    )
    assert check_model_allowed(config, "coder", "local_smart@high", site="test") is None
    assert check_model_allowed(config, "coder", _CLOUD, site="test") is not None


def test_transitive_fallback_leaving_fence_is_refused() -> None:
    """Refuse a fallback chain that reaches a model the entity may not run."""
    models = _models()
    models[_LOCAL] = ModelConfig(provider="openai", id="local-id", context_window=8192, fallbacks=[_CLOUD])
    with pytest.raises(ValidationError, match="allowed_models"):
        Config.model_validate(
            {
                "models": models,
                "agents": {"coder": AgentConfig(display_name="C", role="R", model=_LOCAL, allowed_models=[_LOCAL])},
            },
        )


def test_transitive_fallback_inside_fence_is_allowed() -> None:
    """Accept a chain that stays inside the fence, including one hop through another allowed alias."""
    models = _models()
    models[_LOCAL] = ModelConfig(provider="openai", id="local-id", context_window=8192, fallbacks=["default"])
    config = Config.model_validate(
        {
            "models": models,
            "agents": {
                "coder": AgentConfig(display_name="C", role="R", model=_LOCAL, allowed_models=[_LOCAL, "default"]),
            },
        },
    )
    assert transitive_fallback_refusal(config, "coder", _LOCAL) is None


def test_team_fence_is_member_intersection() -> None:
    """A configured team may run only what every fenced member may run."""
    config = _config(
        agents={
            "local_only": AgentConfig(display_name="L", role="R", model=_LOCAL, allowed_models=[_LOCAL]),
            "both": AgentConfig(display_name="B", role="R", model=_LOCAL, allowed_models=[_LOCAL, _CLOUD]),
            "open": AgentConfig(display_name="O", role="R", model=_CLOUD),
        },
        teams={"crew": TeamConfig(display_name="Crew", role="R", agents=["local_only", "both", "open"], model=_LOCAL)},
    )
    assert _entity_allowed_models(config, "crew") == {_LOCAL}
    assert selectable_models(config, ["crew"]) == {_LOCAL}
    assert check_model_allowed(config, "crew", _CLOUD, site="test") is not None


def test_team_without_fenced_members_is_unrestricted() -> None:
    """A team whose members all omit the fence stays unrestricted, matching ``allow_ai_tags``."""
    config = _config(
        agents={
            "a": AgentConfig(display_name="A", role="R", model=_LOCAL),
            "b": AgentConfig(display_name="B", role="R", model=_CLOUD),
        },
        teams={"crew": TeamConfig(display_name="Crew", role="R", agents=["a", "b"])},
    )
    assert _entity_allowed_models(config, "crew") is None
    assert selectable_models(config, ["crew"]) == frozenset(config.models)


def test_selectable_models_intersects_addressable_entities() -> None:
    """A surface that changes several entities offers only the models every one of them allows."""
    config = _config(
        agents={
            "coder": AgentConfig(display_name="C", role="R", model=_LOCAL, allowed_models=[_LOCAL]),
            "planner": AgentConfig(display_name="P", role="R", model=_CLOUD, allowed_models=[_CLOUD]),
        },
    )
    assert selectable_models(config, ["coder", "planner"]) == frozenset()
    assert selectable_models(config, ["coder"]) == {_LOCAL}
    assert selectable_models(config, ["planner"]) == {_CLOUD}


def test_a_refusal_names_the_entity_model_and_fence() -> None:
    """A refusal names the entity, the refused alias, and the aliases it may use."""
    config = _config(agents={"coder": AgentConfig(display_name="C", role="R", model=_LOCAL, allowed_models=[_LOCAL])})
    denial = check_model_allowed(config, "coder", _CLOUD, site="turn")
    assert denial is not None
    assert (denial.entity, denial.model, denial.allowed_models) == ("coder", _CLOUD, (_LOCAL,))
    assert "turn" in denial.site


def test_fenced_agent_refuses_disallowed_thread_override(tmp_path: Path) -> None:
    """A disallowed thread override is refused where its turn resolves, not silently replaced or ignored."""
    config = bind_runtime_paths(
        _fenced_config(),
        test_runtime_paths(tmp_path),
    )
    set_thread_model_override(
        runtime_paths_for(config),
        thread_id="$root",
        model_name=_CLOUD,
        entity_names=("coder",),
        config=config,
    )
    with pytest.raises(ModelPolicyError) as raised:
        resolve_turn_model(config, runtime_paths_for(config), ModelScope(entity="coder", thread_id="$root"), None)
    assert raised.value.model == _CLOUD
    assert "thread" in raised.value.site
    # The record survives the refusal, so its requester can see and clear what it set.
    assert resolve_thread_model_override(runtime_paths_for(config), "$root", config=config).active["coder"] == _CLOUD


def test_fenced_agent_runs_its_authored_model(tmp_path: Path) -> None:
    """A fenced agent with no override still resolves its own authored model."""
    config = bind_runtime_paths(_fenced_config(), test_runtime_paths(tmp_path))
    resolved = resolve_turn_model(config, runtime_paths_for(config), ModelScope(entity="coder"), None)
    assert resolved.requested_model_name == _LOCAL
    assert resolved.model_name == _LOCAL


def test_unfenced_agent_is_unaffected_by_another_fence(tmp_path: Path) -> None:
    """An agent without a fence keeps resolving every model, even beside a fenced one."""
    config = bind_runtime_paths(
        Config.model_validate(
            {
                "models": _models(),
                "agents": {
                    "coder": AgentConfig(display_name="C", role="R", model=_LOCAL, allowed_models=[_LOCAL]),
                    "planner": AgentConfig(display_name="P", role="R", model=_CLOUD),
                },
            },
        ),
        test_runtime_paths(tmp_path),
    )
    resolved = resolve_turn_model(config, runtime_paths_for(config), ModelScope(entity="planner"), None)
    assert resolved.requested_model_name == _CLOUD


def _fenced_config() -> Config:
    return Config.model_validate(
        {
            "models": _models(),
            "agents": {"coder": AgentConfig(display_name="C", role="R", model=_LOCAL, allowed_models=[_LOCAL])},
        },
    )


@pytest.mark.parametrize(
    ("override", "extra", "field"),
    [
        ({}, {"defaults": {"compaction": {"model": _CLOUD}}}, r"compaction\.model"),
        ({"compaction": {"reserve_tokens": 50}}, {"defaults": {"compaction": {"model": _CLOUD}}}, r"compaction\.model"),
        ({}, {"defaults": {"cold_cache": {"enabled": True}, "cheap_model": _CLOUD}}, r"defaults\.cheap_model"),
        ({"rooms": ["development"]}, {"room_models": {"development": _CLOUD}}, r"room_models\.development"),
    ],
)
@pytest.mark.parametrize("personal", [False, True], ids=["configured-agent", "personal-template"])
def test_effective_model_references_are_validated(
    override: dict[str, object],
    extra: dict[str, object],
    field: str,
    personal: bool,
) -> None:
    """Both responders and unexpanded templates must keep inherited models inside their fence."""
    agent = {"display_name": "Coder", "model": _LOCAL, "allowed_models": [_LOCAL], **override}
    entities = {"personal_agents": {"coder": {"agent": agent}}} if personal else {"agents": {"coder": agent}}
    with pytest.raises(ValidationError, match=rf"{field} .*allowed_models"):
        _config(**entities, **extra)


def test_invalid_fence_reports_a_level_before_an_unknown_alias() -> None:
    """Even a nonexistent reasoning level is not a bare alias."""
    with pytest.raises(ValidationError, match="must be a configured model alias without"):
        _config(agents={"coder": AgentConfig(display_name="C", model=_LOCAL, allowed_models=[f"{_LOCAL}@high"])})


@pytest.mark.parametrize(
    ("coordinator", "summary", "second", "message"),
    [
        (_LOCAL, None, [_CLOUD], "intersection is empty"),
        (_CLOUD, None, [_LOCAL, _CLOUD], r"teams\.crew\.model .*intersection"),
        (_LOCAL, _CLOUD, [_LOCAL, _CLOUD], r"teams\.crew\.compaction\.model .*intersection"),
    ],
)
def test_team_validates_its_coordinator_and_summary(
    coordinator: str,
    summary: str | None,
    second: list[str],
    message: str,
) -> None:
    """A team cannot start with an impossible shared fence or send its members' history outside it."""
    with pytest.raises(ValidationError, match=message):
        _config(
            agents={
                "coder": AgentConfig(display_name="C", model=_LOCAL, allowed_models=[_LOCAL]),
                "planner": AgentConfig(display_name="P", model=second[0], allowed_models=second),
            },
            teams={
                "crew": TeamConfig(
                    display_name="Crew",
                    role="Work",
                    agents=["coder", "planner"],
                    model=coordinator,
                    compaction={"model": summary},
                ),
            },
        )


@pytest.mark.parametrize("budget_swap", [False, True])
def test_ad_hoc_coordinator_respects_member_fences(tmp_path: Path, budget_swap: bool) -> None:
    """An unnamed coordinator must pass the same member checks, after budgeting too."""
    config = _fenced_config()
    config.models[_LOCAL].pricing = ModelPricing(input=1, output=2)
    config.budgets = BudgetsConfig(monthly_limit_usd=0, fallback_model=_CLOUD)
    with pytest.raises(ModelPolicyError, match=_CLOUD):
        resolve_team_turn_models(
            config,
            test_runtime_paths(tmp_path),
            ModelScope(entity=None, explicit=_LOCAL if budget_swap else _CLOUD),
            ["coder"],
            TurnBudget(None, "@alice:example.org") if budget_swap else None,
        )


def test_team_room_model_must_be_in_the_member_fence() -> None:
    """A team and its members may join different rooms, but the team still inherits the fences."""
    with pytest.raises(ValidationError, match=r"room_models\.team_room.*teams\.crew.*allowed_models"):
        _config(
            agents={"coder": AgentConfig(display_name="C", model=_LOCAL, allowed_models=[_LOCAL])},
            teams={
                "crew": TeamConfig(
                    display_name="Crew",
                    role="Help",
                    model=_LOCAL,
                    agents=["coder"],
                    rooms=["team_room"],
                ),
            },
            room_models={"team_room": _CLOUD},
        )


@pytest.mark.parametrize("namespace", ["", "test1"])
@pytest.mark.parametrize("join_by_alias", [False, True])
def test_team_room_model_fence_before_room_provisioning(tmp_path: Path, namespace: str, *, join_by_alias: bool) -> None:
    """A configured room key and its full alias name the same room before Matrix records it."""
    paths = test_runtime_paths(tmp_path)
    paths = replace(paths, process_env={**paths.process_env, "MINDROOM_NAMESPACE": namespace})
    key = "team_room"
    localpart = f"{key}_{namespace}" if namespace else key
    alias = f"#{localpart}:localhost"
    join_ref, model_ref = (alias, key) if join_by_alias else (key, alias)
    authored = {
        "models": _models(),
        "rooms": {key: {}},
        "agents": {"coder": {"display_name": "Coder", "model": _LOCAL, "allowed_models": [_LOCAL]}},
        "teams": {
            "crew": {"display_name": "Crew", "role": "Help", "model": _LOCAL, "agents": ["coder"], "rooms": [join_ref]},
        },
        "room_models": {model_ref: _CLOUD},
    }
    with pytest.raises(ValidationError, match=rf"room_models\.{re.escape(model_ref)}.*teams\.crew.*allowed_models"):
        validate_config_with_runtime(authored, paths)

    # The key takes precedence over the full alias both before and after provisioning.
    authored["room_models"] = {alias: _CLOUD, key: _LOCAL}
    assert validate_config_with_runtime(authored, paths).room_models[key] == _LOCAL
    update_matrix_state(paths, lambda state: state.add_room(key, "!team_room:localhost", alias, "Team Room"))
    assert validate_config_with_runtime(authored, paths).room_models[key] == _LOCAL


@pytest.mark.parametrize("entity", ["team", "agent", "listener", "personal"])
@pytest.mark.parametrize("room_ref", ["team_room", "#team_room:localhost"])
def test_room_model_fences_resolve_persisted_room_identity(tmp_path: Path, entity: str, room_ref: str) -> None:
    """The same room may be joined by key or alias while its model is configured by ID."""
    paths = test_runtime_paths(tmp_path)
    room_id = "!team_room:localhost"
    update_matrix_state(paths, lambda state: state.add_room("team_room", room_id, "#team_room:localhost", "Team Room"))
    agent = {"display_name": "Coder", "model": _LOCAL, "allowed_models": [_LOCAL]}
    authored = {"models": _models(), "agents": {"coder": agent}, "room_models": {room_id: _CLOUD}}
    if entity == "team":
        authored["teams"] = {
            "crew": {"display_name": "Crew", "role": "Help", "model": _LOCAL, "agents": ["coder"], "rooms": [room_ref]},
        }
    elif entity == "personal":
        authored["personal_agents"] = {"mine": {"agent": agent | {"rooms": [room_ref]}}}
    elif entity == "listener":
        agent.update({"tools": ["react"], "listen": {"rooms": [room_ref], "tools": ["react"]}})
    else:
        agent["rooms"] = [room_ref]

    with pytest.raises(ValidationError, match=r"room_models\.!team_room:localhost.*allowed_models"):
        validate_config_with_runtime(authored, paths)

    # An exact ID takes precedence at runtime; the shadowed key does not cross the fence.
    authored["room_models"] = {room_ref: _CLOUD, room_id: _LOCAL}
    assert validate_config_with_runtime(authored, paths).room_models[room_id] == _LOCAL


@pytest.mark.parametrize("section", ["agents", "personal_agents"])
@pytest.mark.parametrize(("backend", "enabled"), [("file", True), ("none", True), ("file", False)])
def test_auto_flush_model_must_be_allowed_by_eligible_agents(section: str, backend: str, enabled: bool) -> None:
    """Only an enabled flush for an effective file-memory agent inherits the agent's fence."""
    agent = {"display_name": "C", "model": _LOCAL, "allowed_models": [_LOCAL]}
    authored = agent if section == "agents" else {"agent": agent}
    args = {
        section: {"coder": authored},
        "memory": {"backend": backend, "auto_flush": {"enabled": enabled, "extractor": {"model": _CLOUD}}},
    }
    if backend == "file" and enabled:
        with pytest.raises(ValidationError, match=r"memory\.auto_flush\.extractor\.model.*allowed_models"):
            _config(**args)
    else:
        _config(**args)


def test_auto_flush_extractor_outside_fence_is_refused() -> None:
    """The auto-flush extractor reads an agent's conversation lines, so its model must stay inside that agent's fence."""
    with pytest.raises(ValidationError, match="allowed_models"):
        Config.model_validate(
            {
                "models": _models(),
                "agents": {
                    "coder": {
                        "display_name": "C",
                        "role": "R",
                        "model": _LOCAL,
                        "allowed_models": [_LOCAL],
                    },
                },
                "memory": {
                    "backend": "file",
                    "auto_flush": {"enabled": True, "extractor": {"model": _CLOUD}},
                },
            },
        )


def test_auto_flush_extractor_inside_fence_is_accepted() -> None:
    """An extractor model the agent's fence allows passes validation and joins its reference enumeration."""
    config = Config.model_validate(
        {
            "models": _models(),
            "agents": {
                "coder": {
                    "display_name": "C",
                    "role": "R",
                    "model": _LOCAL,
                    "allowed_models": [_LOCAL],
                },
            },
            "memory": {
                "backend": "file",
                "auto_flush": {"enabled": True, "extractor": {"model": _LOCAL}},
            },
        },
    )
    references = dict(agent_model_references(config, "coder", None))
    assert references["memory.auto_flush.extractor.model"] == _LOCAL


def test_disabled_auto_flush_extractor_is_not_fenced() -> None:
    """A disabled auto-flush worker never reads the agent's lines, so its extractor model is not fenced."""
    Config.model_validate(
        {
            "models": _models(),
            "agents": {
                "coder": {
                    "display_name": "C",
                    "role": "R",
                    "model": _LOCAL,
                    "allowed_models": [_LOCAL],
                },
            },
            "memory": {
                "backend": "file",
                "auto_flush": {"enabled": False, "extractor": {"model": _CLOUD}},
            },
        },
    )


def test_inherited_cold_cache_cheap_model_outside_fence_is_refused() -> None:
    """An active inherited cold-cache route must keep its inherited cheap model inside the agent fence."""
    with pytest.raises(ValidationError, match="allowed_models"):
        Config.model_validate(
            {
                "models": _models(),
                "defaults": {"cheap_model": _CLOUD, "cold_cache": {}},
                "agents": {
                    "coder": {
                        "display_name": "C",
                        "role": "R",
                        "model": _LOCAL,
                        "allowed_models": [_LOCAL],
                    },
                },
            },
        )


def test_disabled_agent_cold_cache_does_not_inherit_the_default_route() -> None:
    """An authored disabled override prevents the inherited cold-cache route from running its cheap model."""
    config = Config.model_validate(
        {
            "models": _models(),
            "defaults": {"cheap_model": _CLOUD, "cold_cache": {}},
            "agents": {
                "coder": {
                    "display_name": "C",
                    "role": "R",
                    "model": _LOCAL,
                    "allowed_models": [_LOCAL],
                    "cold_cache": {"enabled": False},
                },
            },
        },
    )
    assert config.agents["coder"].model == _LOCAL


def test_inherited_compaction_model_outside_fence_is_refused() -> None:
    """Refuse a compaction model inherited from ``defaults`` that the agent's fence does not allow.

    An agent with no compaction override runs the summary model from ``defaults``; a fence must cover that
    effective model too, or a cloud default would carry the agent's history outside its restriction.
    """
    with pytest.raises(ValidationError, match="allowed_models"):
        Config.model_validate(
            {
                "models": _models(),
                "defaults": {"compaction": {"model": _CLOUD}},
                "agents": {
                    "coder": {
                        "display_name": "C",
                        "role": "R",
                        "model": _LOCAL,
                        "allowed_models": [_LOCAL],
                    },
                },
            },
        )


def test_inherited_compaction_model_inside_fence_is_allowed() -> None:
    """Allow a compaction model inherited from ``defaults`` when the agent's fence includes it."""
    config = Config.model_validate(
        {
            "models": _models(),
            "defaults": {"compaction": {"model": "compaction_local"}},
            "agents": {
                "coder": {
                    "display_name": "C",
                    "role": "R",
                    "model": _LOCAL,
                    "allowed_models": [_LOCAL, "compaction_local"],
                },
            },
        },
    )
    assert check_model_allowed(config, "coder", "compaction_local", site="test") is None


def test_authored_null_compaction_model_clears_the_inherited_default() -> None:
    """An authored ``compaction.model: null`` clears the inherited summary model instead of inheriting it.

    The runtime treats an authored null as a clear and summarizes on the agent's active model, so the fence must
    not refuse the configuration for an inherited default the agent never runs.
    """
    config = Config.model_validate(
        {
            "models": _models(),
            "defaults": {"compaction": {"model": _CLOUD}},
            "agents": {
                "coder": {
                    "display_name": "C",
                    "role": "R",
                    "model": _LOCAL,
                    "allowed_models": [_LOCAL],
                    "compaction": {"model": None},
                },
            },
        },
    )
    assert config.resolve_agent("coder").history_settings.compaction_config.model is None


def test_omitted_compaction_model_still_inherits_the_default() -> None:
    """An override block that omits ``model`` inherits the default, so a fence must cover that inherited model."""
    with pytest.raises(ValidationError, match="allowed_models"):
        Config.model_validate(
            {
                "models": _models(),
                "defaults": {"compaction": {"model": _CLOUD}},
                "agents": {
                    "coder": {
                        "display_name": "C",
                        "role": "R",
                        "model": _LOCAL,
                        "allowed_models": [_LOCAL],
                        "compaction": {"enabled": True},
                    },
                },
            },
        )


@pytest.mark.parametrize("listen_model", [None, _LOCAL], ids=["inherits-room-model", "overrides-room-model"])
def test_listening_fence_only_checks_a_room_model_the_listener_inherits(listen_model: str | None) -> None:
    """An explicit listen model supersedes room_models in rooms used only for listening."""
    room = "!listen:localhost"
    agent = {
        "display_name": "Coder",
        "model": _LOCAL,
        "allowed_models": [_LOCAL],
        "tools": ["react"],
        "listen": {"rooms": [room], "model": listen_model, "tools": ["react"]},
    }
    authored = {"agents": {"coder": agent}, "models": _models(), "room_models": {room: _CLOUD}}
    if listen_model is None:
        with pytest.raises(ValidationError, match=r"room_models.*allowed_models"):
            Config.model_validate(authored)
    else:
        config = Config.model_validate(authored)
        assert ("agents.coder.listen.model", _LOCAL) in agent_model_references(config, "coder", None)
