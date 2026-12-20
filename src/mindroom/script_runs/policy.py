"""Capability and approval policy for background script tool calls."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from mindroom.delegation.personas import persona_allows
from mindroom.delegation.state import RUN_SUBAGENT
from mindroom.mcp.registry import cached_mcp_function_names
from mindroom.script_runs.models import ScriptToolGrant
from mindroom.tool_system.agent_tools import offered_without_room, resolve_agent_tools, turn_keeps_room_tools
from mindroom.tool_system.placement import tool_placement
from mindroom.tool_system.runtime_context import DetachedToolRuntime
from mindroom.tool_system.tool_access import ToolKey, exact_function_key
from mindroom.tool_system.toolkits import adapt_toolkit, toolkit_function

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from mindroom.config.main import Config
    from mindroom.config.models import EffectiveToolConfig
    from mindroom.script_runs.models import RunKind
    from mindroom.tool_system.agent_tools import AgentTools
    from mindroom.tool_system.authoring import Toolkit
    from mindroom.tool_system.runtime_context import ToolExecutionContext
    from mindroom.tool_system.tool_function import ToolFunction

__all__ = [
    "CurrentScriptTool",
    "resolve_current_script_tool",
    "resolve_script_launch_grants",
    "resolve_script_launch_toolkit_names",
    "resolve_workflow_function_key",
]


# These act on the calling turn's context, loaded tools, or tool ceiling.
_WORKFLOW_RESTRICTED_TOOLKITS = frozenset({"compact_context", "dynamic_tools", "script", "slack"})

_SCRIPT_RESTRICTED_TOOLKITS = _WORKFLOW_RESTRICTED_TOOLKITS | frozenset(
    {
        "browser",
        "agent_manager",
        "claude_agent",
        "contacts",
        "delegate",
        "memory",
        "self_config",
        "skill_manage",
        # A run is started by a turn, whose tool ceiling it keeps, or inside a run: a plain script is neither.
        "workflow",
    },
)

_SCRIPT_CHECK_RESTRICTED_TOOLKITS = _SCRIPT_RESTRICTED_TOOLKITS | frozenset(
    {
        "browser_mcp",
        "callback_manager",
        "config_manager",
        "desktop",
        "oauth_connections",
        "scheduler",
        "shared_directories",
        "terminal",
        "triggers",
    },
)


def resolve_script_launch_grants(context: ToolExecutionContext) -> tuple[ScriptToolGrant, ...]:
    """Resolve the stable registered function surface captured when a script launches."""
    agent_tools, entries = _resolve_script_tools(context, context.config)
    toolkits = _build_script_toolkits(context, agent_tools, entries)
    return tuple(
        ScriptToolGrant(entry.name, function_name)
        for entry in entries
        if (toolkit := toolkits.get(entry.name)) is not None
        for function_name in _visible_function_names(context, entry, toolkit)
    )


def resolve_script_launch_toolkit_names(context: ToolExecutionContext) -> frozenset[str]:
    """Resolve eligible toolkit names independently of their current function catalogs."""
    return frozenset(entry.name for entry in _visible_script_tool_entries(context, context.config))


@dataclass(frozen=True, slots=True)
class CurrentScriptTool:
    """The live toolkit a script's call runs from and its granted function, adapted alone as an agent is offered it."""

    toolkit: Toolkit
    function: ToolFunction


def resolve_current_script_tool(
    context: ToolExecutionContext,
    grant: ScriptToolGrant,
    *,
    run_kind: RunKind = "script",
    rejected_toolkit_cleanup: Callable[[Toolkit], None] | None = None,
    placed_shell: bool = False,
) -> CurrentScriptTool | None:
    """Build one requested live toolkit only when its granted function remains visible, adapting that function alone."""
    config = context.current_config
    if context.agent_name not in config.agents:
        return None
    agent_tools, entries = _resolve_script_tools(context, config, run_kind=run_kind)
    tool_entry = next((entry for entry in entries if entry.name == grant.toolkit_name), None)
    if tool_entry is None:
        return None
    toolkit = _build_script_toolkits(context, agent_tools, (tool_entry,)).get(grant.toolkit_name)
    if toolkit is None:
        return None
    # The function as the agent's build offers it, so the grant rule judges what the agent sees.
    function = toolkit_function(
        toolkit,
        grant.function_name,
        key=tool_entry.authored_name or tool_entry.name,
        registered=tool_entry.name,
    )
    if placed_shell and function is not None and _grantable(context, function):
        function = toolkit_function(
            toolkit,
            "run_worker_command",
            key=tool_entry.authored_name or tool_entry.name,
            registered=tool_entry.name,
        )
    if function is None or not _grantable(context, function, placed_shell=placed_shell):
        if rejected_toolkit_cleanup is not None:
            rejected_toolkit_cleanup(toolkit)
        return None
    return CurrentScriptTool(toolkit, function)


def resolve_workflow_function_key(
    context: ToolExecutionContext,
    name: str,
    *,
    persona_tools: tuple[str, ...] | None,
) -> ToolKey | None:
    """Match a fresh exact name without constructing toolkits; the broker checks the grant live."""
    candidates: list[ToolKey | None] = []
    agent_tools, entries = _resolve_script_tools(context, context.current_config, run_kind="workflow")
    room_tools = turn_keeps_room_tools(context.execution_identity)
    for entry in entries:
        toolkit = entry.name
        if (
            agent_tools.config.is_tool_preset(toolkit)
            or (toolkit == "delegate" and name != RUN_SUBAGENT)
            or (toolkit, name) == ("shell", "run_worker_command")
            or (persona_tools is not None and not persona_allows(persona_tools, toolkit, name))
            or (not room_tools and not offered_without_room(toolkit, name))
        ):
            continue
        metadata = agent_tools.tools.entries[toolkit]
        names = metadata.function_names or None if toolkit not in {"apify", "composio"} else None
        if metadata.mcp_server_id is not None:
            target = None
            if metadata.auth_provider is not None:
                runtime = context
                if not isinstance(context, DetachedToolRuntime):
                    runtime = replace(context, config=agent_tools.config)
                target = runtime.worker_target()
            names = cached_mcp_function_names(metadata, worker_target=target)
        if names is None or name in names:
            candidates.append(None if names is None else ToolKey(toolkit, name))
    return exact_function_key(name, candidates)


def _resolve_script_tools(
    context: ToolExecutionContext,
    config: Config,
    *,
    run_kind: RunKind = "script",
) -> tuple[AgentTools, tuple[EffectiveToolConfig, ...]]:
    if context.agent_name not in config.agents:
        msg = f"Background scripts require a configured agent owner; {context.agent_name!r} is not an agent."
        raise ValueError(msg)
    # The registry the call's tool hooks come from, so its toolkits and hooks share one generation.
    tools = context.plugins.tools
    agent_tools = resolve_agent_tools(config, context.agent_name, tools)
    if run_kind == "script_check":
        restricted = _SCRIPT_CHECK_RESTRICTED_TOOLKITS
        allowed = config.triggers.script_check_allowed_tools
        allowed_set = None if allowed is None else frozenset(allowed)
    else:
        restricted = _WORKFLOW_RESTRICTED_TOOLKITS if run_kind == "workflow" else _SCRIPT_RESTRICTED_TOOLKITS
        allowed_set = None
    entries = tuple(
        entry
        for entry in agent_tools.ordinary_candidates(
            context.runtime_paths,
            room_tools=turn_keeps_room_tools(context.execution_identity),
        )
        if (metadata := tools.get(entry.name)) is not None
        and not metadata.requires_native_run
        and entry.name not in restricted
        and (allowed_set is None or entry.name in allowed_set)
    )
    return agent_tools, entries


def _visible_script_tool_entries(
    context: ToolExecutionContext,
    config: Config,
    *,
    run_kind: RunKind = "script",
) -> tuple[EffectiveToolConfig, ...]:
    _, entries = _resolve_script_tools(context, config, run_kind=run_kind)
    return entries


def _build_script_toolkits(
    context: ToolExecutionContext,
    agent_tools: AgentTools,
    tool_entries: Sequence[EffectiveToolConfig],
) -> dict[str, Toolkit]:
    # Imported lazily to keep script-run state imports independent of the toolkit-builder graph.
    from mindroom.runtime_resolution import resolve_agent_runtime  # noqa: PLC0415
    from mindroom.tool_system.toolkit_builder import build_agent_toolkit  # noqa: PLC0415

    placement = tool_placement(context.runtime_paths, agent_tools.tools)
    workspace_in_worker = agent_tools.workspace_in_worker([entry.name for entry in tool_entries], placement)
    execution_identity = context.execution_identity
    agent_runtime = resolve_agent_runtime(
        agent_tools.agent_name,
        agent_tools.config,
        context.runtime_paths,
        execution_identity=execution_identity,
        create=True,
    )
    toolkits: dict[str, Toolkit] = {}
    for tool_entry in tool_entries:
        toolkit = build_agent_toolkit(
            tool_entry.name,
            agent_tools=agent_tools,
            placement=placement,
            runtime_paths=context.runtime_paths,
            workspace_in_worker=workspace_in_worker,
            agent_runtime=agent_runtime,
            tool_config_overrides=tool_entry.tool_config_overrides,
            execution_identity=execution_identity,
        )
        if toolkit is not None:
            toolkits[tool_entry.name] = toolkit
    return toolkits


def _visible_function_names(
    context: ToolExecutionContext,
    tool_entry: EffectiveToolConfig,
    toolkit: Toolkit,
) -> tuple[str, ...]:
    # One function per name, the one an agent's run offers. Each function carries the toolkit names the agent's build
    # gives it: the authored toolkit it is offered from, which for an implied or preset tool is the tool that brings it
    # in, and the registered tool it comes from, so the run's filter judges the same function the agent sees.
    functions = adapt_toolkit(
        toolkit,
        key=tool_entry.authored_name or tool_entry.name,
        registered=tool_entry.name,
    ).functions
    return tuple(function.name for function in functions if _grantable(context, function))


def _grantable(context: ToolExecutionContext, function: ToolFunction, *, placed_shell: bool = False) -> bool:
    """Whether the run's filter keeps the function and its call can answer a script instead of the run."""
    run_filter = context.tool_function_filter
    return (
        (
            turn_keeps_room_tools(context.execution_identity)
            or offered_without_room(function.registered_toolkit or "", function.name)
        )
        and (placed_shell or (function.registered_toolkit, function.name) != ("shell", "run_worker_command"))
        and not (function.requires_native_run or function.direct_only)
        and not (function.controls_run or function.require_explicit_approval or function.reviews_in_job)
        and (run_filter is None or run_filter(function))
    )
