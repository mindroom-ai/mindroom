"""Process-wide embedder request health, scoped to the active embedder generation."""

from __future__ import annotations

from dataclasses import dataclass
from threading import Lock
from typing import TYPE_CHECKING

from mindroom.ai_policy import allowed_tags
from mindroom.config.resolution import memory_backend, memory_search, team_uses_mem0

if TYPE_CHECKING:
    from pydantic import BaseModel

    from mindroom.config.main import Config


type _HealthConfig = tuple[BaseModel, bool, frozenset[str] | None]

_failure_lock = Lock()
_current_failure: str | None = None
# Bumped when a reload changes the active embedder or its use, so a slow
# probe holding a pre-reload config snapshot cannot overwrite newer health.
_health_generation = 0
_active_config: _HealthConfig | None = None


@dataclass(frozen=True)
class EmbedderHealthRecorder:
    """Generation-bound writer for embedding request outcomes."""

    generation: int

    def record(self, error: str | None) -> bool:
        """Record an outcome only while this recorder is current."""
        return _record_embedder_health_for_generation(self.generation, error)

    def is_current(self) -> bool:
        """Return whether this recorder still belongs to the active config."""
        return self.generation == _health_generation_snapshot()


INERT_EMBEDDER_HEALTH_RECORDER = EmbedderHealthRecorder(-1)


def get_embedder_failure() -> str | None:
    """Return the last recorded embedder failure, or None when healthy."""
    with _failure_lock:
        return _current_failure


def _health_generation_snapshot() -> int:
    with _failure_lock:
        return _health_generation


def _health_config(config: Config) -> _HealthConfig:
    return (
        config.memory.embedder,
        semantic_embedder_configured(config),
        allowed_tags(config.ai_policy, "embedding", include_active_scope=False),
    )


def capture_embedder_health_recorder(config: Config | None = None) -> EmbedderHealthRecorder:
    """Capture a writer for this config, before resolving credentials or deferring work."""
    identity = _health_config(config) if config is not None else None
    with _failure_lock:
        if identity is not None and _active_config is not None and identity != _active_config:
            return INERT_EMBEDDER_HEALTH_RECORDER
        return EmbedderHealthRecorder(_health_generation)


def _record_embedder_health_for_generation(generation: int, error: str | None) -> bool:
    """Record a probe outcome unless the config generation moved on."""
    global _current_failure
    with _failure_lock:
        if _health_generation != generation:
            return False
        _current_failure = error
        return True


def _reset_generation() -> EmbedderHealthRecorder:
    """Advance health while holding the owner lock."""
    global _current_failure, _health_generation
    _health_generation += 1
    _current_failure = None
    return EmbedderHealthRecorder(_health_generation)


def reset_embedder_health_generation(config: Config | None = None) -> EmbedderHealthRecorder:
    """Clear health after rotating the active config's credentials."""
    identity = _health_config(config) if config is not None else None
    with _failure_lock:
        if identity is not None and _active_config is not None and identity != _active_config:
            return INERT_EMBEDDER_HEALTH_RECORDER
        return _reset_generation()


def publish_embedder_health_config(
    config: Config,
    *,
    previous: Config | None = None,
) -> EmbedderHealthRecorder | None:
    """Bind health at publication and return a fresh writer only when the identity changes."""
    global _active_config
    embedder, in_use, tags = _health_config(config)
    identity = embedder.model_copy(deep=True), in_use, tags
    prior = _health_config(previous) if previous is not None else None
    with _failure_lock:
        changed = (prior if _active_config is None else _active_config) != identity
        _active_config = identity
        return _reset_generation() if changed else None


def embedder_in_use(config: Config) -> bool:
    """Return whether the active config can send embedder requests whose credentials can be rejected."""
    return config.memory.embedder.provider in {"openai", "vertex_ai"} and semantic_embedder_configured(config)


def semantic_embedder_configured(config: Config) -> bool:
    """Return whether memory, a knowledge base, or a knowledge graph uses the shared embedder."""
    if config.knowledge_graph_agents() or any(base.mode == "semantic" for base in config.knowledge_bases.values()):
        return True
    for name in config.agents or (None,):
        backend = memory_backend(config, name)
        if backend == "mem0" or (backend == "file" and memory_search(config, name).mode == "semantic"):
            return True
    return any(team_uses_mem0(config, name) for name in config.teams) or any(
        policy.private_agent_knowledge_enabled for policy in config.get_agent_policies().values()
    )


__all__ = [
    "INERT_EMBEDDER_HEALTH_RECORDER",
    "EmbedderHealthRecorder",
    "capture_embedder_health_recorder",
    "embedder_in_use",
    "get_embedder_failure",
    "publish_embedder_health_config",
    "reset_embedder_health_generation",
    "semantic_embedder_configured",
]
