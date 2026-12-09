"""Frozen, path-free storage bindings for retained delegated runs."""

from __future__ import annotations

from typing import TYPE_CHECKING

from mindroom.config.agent import AgentConfig
from mindroom.history.session_context import create_scope_session_storage
from mindroom.history.types import HistoryScope
from mindroom.session_storage.agent_storage import probe_agent_storage

if TYPE_CHECKING:
    from collections.abc import Iterable

    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.session_storage.store import ConversationStore
    from mindroom.tool_system.worker_routing import ToolExecutionIdentity

__all__ = ["delegation_storage_config", "freeze_delegation_storage", "open_child_storage", "probe_child_storage"]


def freeze_delegation_storage(config: Config, agent_names: Iterable[str]) -> dict[str, dict[str, object]]:
    """Retain only fields that locate session state and workspace audit records."""
    bindings: dict[str, dict[str, object]] = {}
    for name in agent_names:
        agent = config.get_agent(name)
        bindings[name] = {
            "display_name": name,
            "private": {"per": agent.private.per, "root": agent.private.root} if agent.private is not None else None,
            "worker_scope": None if agent.private is not None else agent.worker_scope or config.defaults.worker_scope,
        }
    return bindings


def delegation_storage_config(config: Config, bindings: dict[str, dict[str, object]]) -> Config:
    """Resolve retained storage after config removal without reconstructing capabilities."""
    agents = {**config.agents, **{name: AgentConfig.model_validate(binding) for name, binding in bindings.items()}}
    return config.model_copy(update={"agents": agents})


def open_child_storage(config: Config, paths: RuntimePaths, identity: ToolExecutionIdentity) -> ConversationStore:
    """Open the retained agent storage without resolving any execution grants."""
    return create_scope_session_storage(
        scope=HistoryScope(kind="agent", scope_id=identity.agent_name),
        config=config,
        runtime_paths=paths,
        execution_identity=identity,
    )


def probe_child_storage(
    config: Config,
    paths: RuntimePaths,
    identity: ToolExecutionIdentity,
) -> ConversationStore | None:
    """Locate a child's existing session storage without materializing its scope."""
    return probe_agent_storage(identity.agent_name, config, paths, identity)
