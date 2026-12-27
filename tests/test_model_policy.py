"""Per-entity ``allowed_models`` fences: their schema, static validation, and selection-surface reads."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
from pydantic import ValidationError

from mindroom.config.agent import AgentConfig, TeamConfig
from mindroom.config.main import Config
from mindroom.config.model_policy import (
    ModelPolicyError,
    _entity_allowed_models,
    check_model_allowed,
    selectable_models,
    transitive_fallback_refusal,
)
from mindroom.config.models import ModelConfig
from mindroom.config.resolution import agent_model_references
from mindroom.thread_models import resolve_thread_model_override, set_thread_model_override
from mindroom.turn_model import ModelScope, resolve_turn_model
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
    references = dict(agent_model_references(config, "coder"))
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
        teams={"crew": TeamConfig(display_name="Crew", role="R", agents=["local_only", "both", "open"])},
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
    assert "turn" in str(denial)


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
    assert "thread" in str(raised.value)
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
