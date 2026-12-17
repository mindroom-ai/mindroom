"""Authorize automatic graph evidence for a fresh turn or its paused continuation."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING

from mindroom.ai_policy import AIPolicyError, agent_ai_policy_scope
from mindroom.approval.tool_approval import tool_may_require_approval
from mindroom.config.resolution import recalls_knowledge_graph
from mindroom.knowledge.retrieval import Candidate
from mindroom.knowledge.search import KNOWLEDGE_SEARCH_TOOL_NAME
from mindroom.knowledge_graph.read import render_fact, search_graph_facts
from mindroom.knowledge_graph.scope import graph_scope
from mindroom.logging_config import get_logger
from mindroom.memory.contracts import RecallSource
from mindroom.memory.file_backend import RECALL_DEADLINE_SECONDS, RECALL_SEARCH_LIMIT
from mindroom.tool_system.context_scope import get_detached_requester_context, get_tool_runtime_context
from mindroom.tool_system.runtime_context import live_runtime_config
from mindroom.tool_system.tool_function import ToolGate
from mindroom.tool_system.tool_hooks import implicit_tool_read_allowed
from mindroom.workspaces import runs_in_sandbox_runner

if TYPE_CHECKING:
    from mindroom.agent_loop.build import AgentBuild
    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.memory.contracts import RecallContext
    from mindroom.tool_system.worker_routing import ToolExecutionIdentity

__all__ = ["GRAPH_RECALL"]

logger = get_logger(__name__)


def _allows_graph_recall(build: AgentBuild, config: Config, runtime_paths: RuntimePaths) -> bool:
    """An implicit read must not bypass a restricted, replaced or approval-gated graph search."""
    context = get_tool_runtime_context()
    authority = context or get_detached_requester_context()
    reader = build.spec.model_functions.get("knowledge_graph")
    if (
        build.surface.mode != "standard"
        or build.surface.worker_sandbox is not None
        or runs_in_sandbox_runner(runtime_paths)
        or (authority is not None and authority.turn_restrictions.is_restricted)
        or (context is not None and context.tool_function_filter is not None)
        or reader is None
        or reader.registered_toolkit != "knowledge_graph"
        or reader.require_explicit_approval
        or reader.gate is ToolGate.CONFIRM
    ):
        return False
    live = live_runtime_config()
    for policy in (config,) if live is None or live is config else (config, live):
        if (
            not recalls_knowledge_graph(policy, build.spec.id)
            or tool_may_require_approval(
                policy,
                reader.name,
                agent_name=build.spec.id,
                fixed_arguments={"action": "search"},
            )
            or tool_may_require_approval(policy, KNOWLEDGE_SEARCH_TOOL_NAME, agent_name=build.spec.id)
        ):
            return False
    return implicit_tool_read_allowed(
        reader,
        config,
        runtime_paths,
        detached_registry=build.tool_hook_registry,
        live=live,
        provider_facing=True,
    )


def _authorized_scope(ctx: RecallContext) -> str | None:
    """Authorize both pinned and live reads, which must resolve to the same requester graph."""
    if not _allows_graph_recall(ctx.build, ctx.config, ctx.runtime_paths):
        return None
    agent = ctx.build.spec.id
    try:
        pinned = graph_scope(agent, ctx.config, ctx.runtime_paths, ctx.identity).graph_name
        live = live_runtime_config()
        if (
            live is not None
            and live is not ctx.config
            and pinned != graph_scope(agent, live, ctx.runtime_paths, ctx.identity).graph_name
        ):
            return None
    except ValueError:
        return None
    return pinned


async def _graph_recall_candidates(
    query: str,
    agent_name: str,
    config: Config,
    runtime_paths: RuntimePaths,
    identity: ToolExecutionIdentity | None,
) -> tuple[list[Candidate[str]], str, str | None]:
    """Recall current, scoped evidence within the retrieval deadline, or keep the writer's ordinary recall."""
    try:
        with agent_ai_policy_scope(config, agent_name):
            async with asyncio.timeout(RECALL_DEADLINE_SECONDS):
                scope = graph_scope(agent_name, config, runtime_paths, identity)
                live = live_runtime_config()
                if (
                    live is not None
                    and live is not config
                    and scope.graph_name != graph_scope(agent_name, live, runtime_paths, identity).graph_name
                ):
                    return [], "", None
                facts = await search_graph_facts(scope, query, RECALL_SEARCH_LIMIT, current_only=True)
    except AIPolicyError:
        # AI policy already reported the denial; the writer can still recall what it is allowed to read.
        return [], "Knowledge graph recall was blocked by AI policy this turn.", None
    except Exception as exc:
        logger.warning("Knowledge graph recall unavailable", agent=agent_name, error_type=type(exc).__name__)
        return [], "Knowledge graph recall is unavailable this turn.", None
    candidates = [
        Candidate(fact.fact, f"[knowledge graph] {render_fact(fact).removeprefix('- ')}", 0.0) for fact in facts
    ]
    return candidates, "", scope.graph_name


async def _search(query: str, ctx: RecallContext, scope: str) -> tuple[list[Candidate[str]], str]:
    hits, notice, found = await _graph_recall_candidates(
        query,
        ctx.build.spec.id,
        ctx.config,
        ctx.runtime_paths,
        ctx.identity,
    )
    return (hits if found == scope else []), notice


GRAPH_RECALL = RecallSource("knowledge_graph", _authorized_scope, _search)
