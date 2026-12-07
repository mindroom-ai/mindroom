"""Which graph an agent or private instance reads and writes.

Graphiti's ``group_id`` partitions a graph but does not authorize access, so MindRoom derives the graph from the
caller's resolved identity and never lets a model name one.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import TYPE_CHECKING

from mindroom.embeddings.signatures import effective_knowledge_embedder_signature
from mindroom.requester_identity import agent_instances
from mindroom.runtime_resolution import resolve_agent_storage, shared_agent_progress_root
from mindroom.tool_system.worker_routing import build_requester_execution_identity

if TYPE_CHECKING:
    from collections.abc import Sequence

    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.tool_system.worker_routing import ToolExecutionIdentity

__all__ = ["GraphScope", "graph_scope", "graph_scope_for_instance", "graph_scopes"]


@dataclass(frozen=True)
class GraphScope:
    """One agent, or one requester's private instance of it, and the graph it owns."""

    agent_name: str
    execution_identity: ToolExecutionIdentity | None
    graph_name: str
    progress_key: str


def _graph_name(scope_key: str, signature: Sequence[str]) -> str:
    """Return the graph name for a scope and its signature, which reveals neither."""
    digest = hashlib.sha256("|".join((scope_key, *signature)).encode()).hexdigest()
    return f"kg_{digest[:24]}"


def _graph_signature(config: Config) -> tuple[str, ...]:
    """Return what names a graph besides its scope: the embedder its vectors depend on, and the generation."""
    embedder = config.memory.embedder
    # Graph vectors come from MindRoom's own embedder, like knowledge vectors.
    signature = effective_knowledge_embedder_signature(
        embedder.provider,
        embedder.config.model,
        host=embedder.config.host,
        dimensions=embedder.config.dimensions,
        query_prefix=embedder.config.query_prefix,
        document_prefix=embedder.config.document_prefix,
    )
    generation = config.knowledge_graph.generation
    # LEGACY_COMPAT: Graph names derived from the scope and embedder alone.
    # Legacy format: A graph name hashed the scope key and the embedder signature, with no generation.
    # Last legacy release: v2026.10.380; replacement: v2026.10.381, which adds a nonzero `knowledge_graph.generation`.
    # Handling: Generation 0 adds nothing to the signature, so every existing graph keeps its name and its progress.
    # Coverage: tests/test_knowledge_graph_scope.py::test_a_new_generation_names_new_graphs.
    return (*signature, f"generation {generation}") if generation else signature


def graph_scope(
    agent_name: str,
    config: Config,
    runtime_paths: RuntimePaths,
    execution_identity: ToolExecutionIdentity | None,
) -> GraphScope:
    """Return the graph of one agent, or of the private instance the identity resolves to."""
    state_root = resolve_agent_storage(agent_name, config, runtime_paths, execution_identity).state_root
    storage_root = runtime_paths.storage_root.expanduser().resolve()
    graph_name = _graph_name(state_root.relative_to(storage_root).as_posix(), _graph_signature(config))
    is_private = config.get_agent(agent_name).private is not None
    # Config validates names against AGENT_NAME_PATTERN, so the suffix is one filename component.
    separate_progress = not is_private and state_root != shared_agent_progress_root(agent_name, config, storage_root)
    return GraphScope(
        agent_name=agent_name,
        execution_identity=execution_identity if is_private else None,
        graph_name=graph_name,
        progress_key=f"{graph_name}__{agent_name}" if separate_progress else graph_name,
    )


def graph_scope_for_instance(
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
        graph_scope_for_instance(agent_name, requester_id, config, runtime_paths)
        for agent_name, requester_id in agent_instances(config, runtime_paths, config.knowledge_graph_agents())
    ]
