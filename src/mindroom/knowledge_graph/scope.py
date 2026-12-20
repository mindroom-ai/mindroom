"""Which graph an agent or private instance reads and writes.

Each scope has its own database because Graphiti's ``group_id`` is not an access boundary. MindRoom derives the
store name from the caller's resolved identity and never lets a model name one.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import TYPE_CHECKING

from mindroom.config.resolution import uses_graph_memory
from mindroom.embeddings.signatures import effective_knowledge_embedder_signature
from mindroom.requester_identity import agent_instances
from mindroom.runtime_resolution import resolve_agent_storage
from mindroom.tool_system.worker_routing import build_requester_execution_identity
from mindroom.workspaces import runs_in_sandbox_runner

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.tool_system.worker_routing import ToolExecutionIdentity

__all__ = [
    "GRAPH_NAME_PREFIX",
    "GraphScope",
    "authorized_graph_memory_scope",
    "graph_embedder_signature",
    "graph_name_for_state_root",
    "graph_scope",
    "graph_scopes",
    "memory_claim_scope",
]


_GRAPH_BACKEND = "relate"
# Namespacing the filenames lets startup skip a previous backend's cursors even for unconfigured scopes.
GRAPH_NAME_PREFIX = f"kg_{_GRAPH_BACKEND}_"


def memory_claim_scope(graph: str, session_id: str, requester: str) -> str:
    """Name a learning scope without storing the graph, session, or requester in the journal stamp."""
    return hashlib.sha256(json.dumps([graph, session_id, requester]).encode()).hexdigest()


@dataclass(frozen=True)
class GraphScope:
    """One agent, or one requester's private instance of it, and the graph it owns."""

    agent_name: str
    execution_identity: ToolExecutionIdentity | None
    graph_name: str
    embedder_signature: tuple[str, ...] = ()
    memory: bool = False


def _graph_name(scope_key: str, signature: Sequence[str]) -> str:
    """Return the graph name for a scope and its signature, which reveals neither."""
    digest = hashlib.sha256("|".join((scope_key, *signature)).encode()).hexdigest()
    return f"{GRAPH_NAME_PREFIX}{digest[:24]}"


def graph_embedder_signature(config: Config) -> tuple[str, str, str, str]:
    """Identify the embedder settings that must match a graph's stored vectors."""
    embedder = config.memory.embedder
    return effective_knowledge_embedder_signature(
        embedder.provider,
        embedder.config.model,
        host=embedder.config.host,
        dimensions=embedder.config.dimensions,
        query_prefix=embedder.config.query_prefix,
        document_prefix=embedder.config.document_prefix,
    )


def graph_name_for_state_root(state_root: Path, config: Config, runtime_paths: RuntimePaths) -> str:
    """Name a graph from its state root, without resolving or trusting its owner."""
    scope = state_root.relative_to(runtime_paths.storage_root)
    if scope.parts[:1] == ("agent_state",):
        scope = scope.relative_to("agent_state")
    return _scoped_graph_name(scope.as_posix(), config, graph_embedder_signature(config))


def _scoped_graph_name(
    scope_key: str,
    config: Config,
    embedder_signature: Sequence[str],
    *,
    memory: bool = False,
) -> str:
    # Rebuild both the graph and its ingestion progress on a backend or incompatible format change.
    signature = (_GRAPH_BACKEND, *embedder_signature)
    if memory:
        signature = (*signature, "graph-memory")
    if generation := config.knowledge_graph.generation:
        signature = (*signature, f"generation {generation}")
    return _graph_name(scope_key, signature)


def graph_scope(
    agent_name: str,
    config: Config,
    runtime_paths: RuntimePaths,
    execution_identity: ToolExecutionIdentity | None,
) -> GraphScope:
    """Return the graph of one agent, or of the private instance the identity resolves to."""
    resolved = resolve_agent_storage(agent_name, config, runtime_paths, execution_identity)
    embedder_signature = graph_embedder_signature(config)
    memory = uses_graph_memory(config, agent_name)
    return GraphScope(
        agent_name=agent_name,
        execution_identity=execution_identity if resolved.execution.is_private else None,
        graph_name=_scoped_graph_name(resolved.scope_path.as_posix(), config, embedder_signature, memory=memory),
        embedder_signature=embedder_signature,
        memory=memory,
    )


def authorized_graph_memory_scope(
    agent: str,
    config: Config,
    paths: RuntimePaths,
    identity: ToolExecutionIdentity | None,
    live: Config | None,
) -> GraphScope | None:
    """Resolve the same eligible Graph provider and storage identity under both serving configs."""
    if runs_in_sandbox_runner(paths) or not uses_graph_memory(config, agent):
        return None
    if live is not None and not uses_graph_memory(live, agent):
        return None
    try:
        scope = graph_scope(agent, config, paths, identity)
        if live is None or live is config or graph_scope(agent, live, paths, identity) == scope:
            return scope
    except ValueError:
        # A private instance without a valid requester must not fall back to shared storage.
        return None
    return None


def _graph_scope_for_instance(
    agent_name: str,
    requester_id: str | None,
    config: Config,
    runtime_paths: RuntimePaths,
) -> GraphScope:
    """Resolve one enumerated shared or private agent instance's graph."""
    identity = (
        None
        if requester_id is None
        else build_requester_execution_identity(
            agent_name=agent_name,
            runtime_paths=runtime_paths,
            requester_id=requester_id,
        )
    )
    return graph_scope(agent_name, config, runtime_paths, identity)


def graph_scopes(config: Config, runtime_paths: RuntimePaths) -> list[GraphScope]:
    """Return every graph to maintain: each graph-enabled shared agent, and each private instance of a private one."""
    return [
        _graph_scope_for_instance(agent_name, requester_id, config, runtime_paths)
        for agent_name, requester_id in agent_instances(config, runtime_paths, config.graph_store_agents())
    ]
