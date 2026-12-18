"""Read Graph memory only with the same authority as an unprompted search tool call."""

from __future__ import annotations

from typing import TYPE_CHECKING

from mindroom.ai_policy import agent_ai_policy_scope, allowed_tags, retained_destination
from mindroom.approval.tool_approval import tool_may_require_approval
from mindroom.authorization import is_sender_allowed_for_responder
from mindroom.knowledge_graph.scope import authorized_graph_memory_scope
from mindroom.runtime_resolution import resolve_agent_execution
from mindroom.tool_system.agent_tools import resolve_agent_tools
from mindroom.tool_system.context_scope import get_detached_requester_context, get_tool_runtime_context
from mindroom.tool_system.plugins import config_plugins
from mindroom.tool_system.runtime_context import current_execution_identity, live_runtime_config
from mindroom.tool_system.tool_function import ToolGate
from mindroom.tool_system.tool_hooks import implicit_tool_read_allowed

if TYPE_CHECKING:
    from mindroom.agent_loop.build import AgentBuild
    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.knowledge_graph.scope import GraphScope
    from mindroom.tool_system.worker_routing import ToolExecutionIdentity

__all__ = ["authorized_recall_scope"]

_PORTABLE_SEARCH_TOOLS = frozenset({"tool_search", "call_tool"})


def authorized_recall_scope(  # noqa: PLR0911 - independent fail-closed authority checks
    build: AgentBuild,
    config: Config,
    paths: RuntimePaths,
    identity: ToolExecutionIdentity | None,
) -> GraphScope | None:
    """Authorize a new read, not use of conversation context already admitted."""
    agent = build.spec.id
    identity = identity or current_execution_identity()
    context = get_tool_runtime_context()
    authority = context or get_detached_requester_context()
    functions = build.spec.model_functions
    reader = functions.get("memory")
    if (
        build.surface.mode != "standard"
        or build.surface.worker_sandbox is not None
        or build.surface.identity is not None
        or authority is None
        or not authority.requester_id
        or (identity is not None and identity.requester_id != authority.requester_id)
        or authority.turn_restrictions.is_restricted
        or (context is not None and context.tool_function_filter is not None)
        or reader is None
        or reader.registered_toolkit != "memory"
        or reader.require_explicit_approval
        or reader.gate is ToolGate.CONFIRM
    ):
        return None
    deferred = build.request_template.deferred_tools
    if deferred.portable and reader.name in deferred.names:
        wrappers = {name for name, tool in functions.items() if tool.registered_toolkit == "dynamic_tools"}
        if not _PORTABLE_SEARCH_TOOLS.issubset(wrappers - deferred.names):
            return None
    live = live_runtime_config()
    scope = authorized_graph_memory_scope(agent, config, paths, identity, live)
    memberships = authority.agent_reply_memberships
    if (
        scope is None
        or memberships is None
        or (live is None and context is None)
        or not is_sender_allowed_for_responder(
            authority.requester_id,
            agent,
            context.room_id if context is not None else None,
            live or config,
            paths,
            memberships,
        )
    ):
        return None
    portable_search = not build.spec.model.capabilities.native_tool_search
    for policy in (config,) if live is None or live is config else (config, live):
        with agent_ai_policy_scope(policy, agent):
            accepted = allowed_tags(policy.ai_policy, "embedding")
            if accepted is not None and accepted.isdisjoint(
                retained_destination(config.memory.embedder, policy.memory.embedder).tags,
            ):
                return None
        if not _offers_memory_search(policy, agent, paths, identity, portable=portable_search):
            return None
    if not implicit_tool_read_allowed(
        reader,
        config,
        paths,
        detached_registry=build.tool_hook_registry,
        live=live,
        provider_facing=True,
        check_live_hooks=True,
    ):
        return None
    return scope


def _offers_memory_search(
    config: Config,
    agent: str,
    paths: RuntimePaths,
    identity: ToolExecutionIdentity | None,
    *,
    portable: bool,
) -> bool:
    """Check the configured direct or deferred route without constructing another set of tools."""
    try:
        tools = resolve_agent_tools(config, agent, config_plugins(config, paths).tools)
        entries = {entry.name: entry for entry in tools.candidates(portable_search=portable)}
        entry = entries.get("memory")
        if (
            entry is None
            or entry.defer == "code_mode"
            or tool_may_require_approval(config, "memory", agent_name=agent, fixed_arguments={"action": "search"})
        ):
            return False
        target = resolve_agent_execution(agent, config, paths, identity).worker_target
        functions, _ = tools.functions_for(entry, paths, target, validate_filters=True)
        if functions is None or "memory" not in functions:
            return False
        if not (portable and entry.defer is True and not entry.initial):
            return True
        dynamic = entries.get("dynamic_tools")
        if dynamic is None:
            return False
        functions, _ = tools.functions_for(dynamic, paths, target, validate_filters=True)
    except ValueError:
        return False
    return (
        functions is not None
        and _PORTABLE_SEARCH_TOOLS.issubset(functions)
        and not any(tool_may_require_approval(config, name, agent_name=agent) for name in _PORTABLE_SEARCH_TOOLS)
    )
