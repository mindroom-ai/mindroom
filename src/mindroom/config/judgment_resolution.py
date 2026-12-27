"""Resolve judgment backends and merge per-agent settings for judged features."""

from __future__ import annotations

from typing import TYPE_CHECKING

from mindroom.config.cold_cache import ColdCacheConfig
from mindroom.config.judgment import DEFAULT_JUDGMENT, LLMJudgmentConfig
from mindroom.config.mid_turn import MidTurnConfig
from mindroom.config.models import unsupported_level_message
from mindroom.config.participation import ParticipationConfig
from mindroom.config.resolution import cheap_model

if TYPE_CHECKING:
    from mindroom.config.judgment import JudgmentConfig
    from mindroom.config.main import Config

__all__ = [
    "cold_cache",
    "cold_cache_cheap_model_issue",
    "cold_cache_judgment",
    "contacts_judgment",
    "mid_turn",
    "mid_turn_judgment",
    "participation",
    "participation_judgment",
    "resolve_judgment",
    "router_judgment",
]


def _merge_agent_feature[T: ParticipationConfig | MidTurnConfig | ColdCacheConfig](
    default: T | None,
    override: T | None,
    model_cls: type[T],
) -> T | None:
    if override is None:
        return default if default is not None and default.enabled else None
    if not override.enabled:
        return None
    merged = default.model_dump() if default is not None else {}
    authored = override.model_dump(exclude_unset=True)
    merged.update(authored)
    if "enabled" not in authored:
        merged["enabled"] = True
    return model_cls.model_validate(merged)


def resolve_judgment(config: Config, alias: str | None) -> JudgmentConfig | None:
    """Resolve an alias (None uses ``default``); unregistered and disabled aliases have no backend."""
    return config.judgments.get(DEFAULT_JUDGMENT if alias is None else alias)


def router_judgment(config: Config) -> JudgmentConfig | None:
    """Return the router's judgment backend, if any."""
    return resolve_judgment(config, config.router.judgment)


def participation(config: Config, agent_name: str) -> ParticipationConfig | None:
    """Return the agent's active participation settings, with defaults applied."""
    agent = config.agents.get(agent_name)
    if agent is None:
        return None
    return _merge_agent_feature(config.defaults.participation, agent.participation, ParticipationConfig)


def participation_judgment(config: Config, settings: ParticipationConfig) -> JudgmentConfig | None:
    """Return the separate participation backend, if any."""
    return resolve_judgment(config, settings.judgment)


def mid_turn(config: Config, agent_name: str) -> MidTurnConfig | None:
    """Return the agent's active mid-turn settings, with defaults applied."""
    agent = config.agents.get(agent_name)
    if agent is None:
        return None
    return _merge_agent_feature(config.defaults.mid_turn, agent.mid_turn, MidTurnConfig)


def mid_turn_judgment(config: Config, settings: MidTurnConfig) -> JudgmentConfig | None:
    """Return the mid-turn judgment backend."""
    return resolve_judgment(config, settings.judgment)


def cold_cache_cheap_model_issue(config: Config, agent_name: str, cheap_model_name: str) -> str | None:
    """Reject substitutions that cross subscription boundaries or shrink the agent's context."""
    target = config.models.get(cheap_model_name)
    if target is None:
        label = f"cheap_model for agent {agent_name!r}"
        reason = unsupported_level_message(config.models, cheap_model_name)
        return f"{label}: {reason}" if reason else f"Unknown {label}: {cheap_model_name!r}"
    agent_model = config.get_agent(agent_name).model
    if cheap_model_name == agent_model:
        return f"cheap_model must differ from the model of agent {agent_name!r}"
    source = config.models.get(agent_model)
    if source is not None and source.uses_google_ai_ultra != target.uses_google_ai_ultra:
        return f"cheap_model {cheap_model_name!r} cannot switch between Google AI Ultra and other routes for agent {agent_name!r}"
    if source is not None and source.codex_connection != target.codex_connection:
        return f"cheap_model {cheap_model_name!r} cannot switch Codex connections for agent {agent_name!r}"
    cheap_window = config.get_model_context_window(cheap_model_name)
    agent_window = config.get_model_context_window(agent_model)
    # Without a window on both sides, compaction cannot keep the cheap model's turns in bounds.
    if (cheap_window is None) != (agent_window is None) or (
        cheap_window is not None and agent_window is not None and cheap_window < agent_window
    ):
        return (
            f"cheap_model {cheap_model_name!r} for agent {agent_name!r} needs a context window "
            f"at least as large as {agent_model!r}, and both or neither must set one"
        )
    return None


def cold_cache(config: Config, agent_name: str) -> tuple[ColdCacheConfig, str] | None:
    """Return the agent's active cold-cache settings and compatible cheap model, if both exist."""
    agent = config.agents.get(agent_name)
    if agent is None:
        return None
    effective = _merge_agent_feature(config.defaults.cold_cache, agent.cold_cache, ColdCacheConfig)
    if effective is None:
        return None
    cheap = cheap_model(config, agent_name)
    if cheap is None or cold_cache_cheap_model_issue(config, agent_name, cheap) is not None:
        return None
    return effective, cheap


def cold_cache_judgment(config: Config, settings: ColdCacheConfig, cheap_model_name: str) -> JudgmentConfig:
    """Return the separate cold-cache backend, or ask the cheap model itself."""
    return resolve_judgment(config, settings.judgment) or LLMJudgmentConfig(
        provider="llm",
        model=cheap_model_name,
    )


def contacts_judgment(config: Config, agent_name: str) -> JudgmentConfig | None:
    """Return the agent's contacts judgment backend, if contacts and their judgment are active."""
    agent = config.agents.get(agent_name)
    if agent is None or agent.contacts is None:
        return None
    return resolve_judgment(config, agent.contacts.judgment)
