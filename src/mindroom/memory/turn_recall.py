"""Read Graph memory only with the same authority as an unprompted search tool call."""

from __future__ import annotations

from typing import TYPE_CHECKING

from mindroom.ai_policy import agent_ai_policy_scope, allowed_tags, retained_destination
from mindroom.approval.tool_approval import tool_may_require_approval
from mindroom.config.resolution import uses_graph_memory
from mindroom.knowledge_graph.scope import authorized_graph_memory_scope
from mindroom.tool_system.agent_tools import resolve_agent_tools
from mindroom.tool_system.context_scope import get_detached_requester_context, get_tool_runtime_context
from mindroom.tool_system.plugins import config_plugins
from mindroom.tool_system.runtime_context import live_runtime_config
from mindroom.tool_system.tool_function import ToolGate
from mindroom.tool_system.tool_hooks import implicit_tool_read_allowed

if TYPE_CHECKING:
    from mindroom.agent_loop.build import AgentBuild
    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.tool_system.worker_routing import ToolExecutionIdentity

__all__ = ["authorized_turn_memory"]


def authorized_turn_memory(  # noqa: PLR0911 - independent fail-closed authority checks
    build: AgentBuild,
    config: Config,
    paths: RuntimePaths,
    identity: ToolExecutionIdentity | None,
) -> str | None:
    """Return a turn-local scope token, or refuse without calling a provider or AI destination."""
    agent = build.spec.id
    if not uses_graph_memory(config, agent):
        return None
    context = get_tool_runtime_context()
    authority = context or get_detached_requester_context()
    reader = build.spec.model_functions.get("memory")
    if (
        build.surface.mode != "standard"
        or build.surface.worker_sandbox is not None
        or build.surface.identity is not None
        or (authority is not None and authority.turn_restrictions.is_restricted)
        or (context is not None and context.tool_function_filter is not None)
        or reader is None
        or reader.registered_toolkit != "memory"
        or reader.require_explicit_approval
        or reader.gate is ToolGate.CONFIRM
    ):
        return None
    live = live_runtime_config()
    scope = authorized_graph_memory_scope(agent, config, paths, identity, live)
    if scope is None:
        return None
    for policy in (config,) if live is None or live is config else (config, live):
        with agent_ai_policy_scope(policy, agent):
            accepted = allowed_tags(policy.ai_policy, "embedding")
            if accepted is not None and accepted.isdisjoint(
                retained_destination(config.memory.embedder, policy.memory.embedder).tags,
            ):
                return None
        if tool_may_require_approval(policy, reader.name, agent_name=agent, fixed_arguments={"action": "search"}):
            return None
    if live is not None and live is not config:
        view = config_plugins(live, paths)
        if "memory" not in resolve_agent_tools(live, agent, view.tools).tool_names:
            return None
    if not implicit_tool_read_allowed(
        reader,
        config,
        paths,
        detached_registry=build.tool_hook_registry,
        live=live,
        provider_facing=True,
    ):
        return None
    return f"graph:{scope.graph_name}"
