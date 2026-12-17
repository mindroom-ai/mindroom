"""Authorize automatic graph evidence for a fresh turn or its paused continuation."""

from __future__ import annotations

from contextlib import suppress
from dataclasses import replace
from typing import TYPE_CHECKING

from mindroom.approval.tool_approval import tool_may_require_approval
from mindroom.config.resolution import recalls_knowledge_graph
from mindroom.knowledge.search import KNOWLEDGE_SEARCH_TOOL_NAME
from mindroom.knowledge_graph.scope import graph_scope
from mindroom.tool_system.context_scope import get_detached_requester_context, get_tool_runtime_context
from mindroom.tool_system.runtime_context import live_runtime_config
from mindroom.tool_system.tool_function import ToolGate
from mindroom.tool_system.tool_hooks import implicit_tool_read_allowed
from mindroom.workspaces import runs_in_sandbox_runner

if TYPE_CHECKING:
    from mindroom.agent_loop.build import AgentBuild
    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.llm.runs import RunRecord
    from mindroom.response_turn import ResponseTurnContext
    from mindroom.tool_system.worker_routing import ToolExecutionIdentity

__all__ = ["allows_graph_recall", "graph_recall_turn", "reauthorize_paused_recall"]


def graph_recall_turn(ctx: ResponseTurnContext, config: Config, runtime_paths: RuntimePaths) -> bool:
    """Only unrestricted, standard primary agent turns can read automatically."""
    return (
        recalls_knowledge_graph(config, ctx.entity_label)
        and ctx.agent_mode == "standard"
        and ctx.persona is None
        and ctx.worker_sandbox is None
        and ctx.tool_names is None
        and ctx.tool_function_filter is None
        and ctx.usage_kind is None
        and not runs_in_sandbox_runner(runtime_paths)
    )


def allows_graph_recall(build: AgentBuild, config: Config, runtime_paths: RuntimePaths) -> bool:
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


def reauthorize_paused_recall(
    paused: RunRecord,
    build: AgentBuild,
    config: Config,
    runtime_paths: RuntimePaths,
    identity: ToolExecutionIdentity | None,
) -> RunRecord:
    """Keep the paused turn's original evidence only while the same graph is still readable."""
    if not any(message.meta.graph_recall_scope is not None for message in paused.messages):
        return paused
    allowed_scope = None
    if allows_graph_recall(build, config, runtime_paths):
        # A private agent may no longer resolve to the instance the paused turn used.
        with suppress(ValueError):
            live = live_runtime_config() or config
            allowed_scope = graph_scope(build.spec.id, live, runtime_paths, identity).graph_name
    messages = []
    invalidated = False
    for message in paused.messages:
        if message.meta.graph_recall_scope not in (None, allowed_scope):
            invalidated = True
        elif invalidated and message.role == "assistant":
            messages.append(replace(message, meta=replace(message.meta, replay_prefix_invalidated=True)))
        else:
            messages.append(message)
    return replace(paused, messages=messages)
