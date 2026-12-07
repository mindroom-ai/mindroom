"""Restore recorded approval toolkit origins under current tool permissions, and bind approvals to them."""

from __future__ import annotations

import asyncio
import json
from typing import TYPE_CHECKING, Any

from mindroom.approval.tool_approval import approval_policy_names, effective_tool_approval_policy
from mindroom.authorization import (
    accessed_entities,
    is_sender_allowed_for_entity_replies_in_room,
    is_sender_allowed_for_responder,
)
from mindroom.credentials.manager import get_runtime_credentials_manager
from mindroom.desktop.credentials import has_ready_self_service_desktop
from mindroom.matrix.state import resolve_room_aliases, resolve_room_id
from mindroom.mcp.toolkit import require_mcp_server_manager
from mindroom.runtime_resolution import resolve_agent_runtime
from mindroom.tool_system.agent_tools import resolve_agent_tools, turn_keeps_room_tools
from mindroom.tool_system.plugins import config_plugins
from mindroom.tool_system.runtime_context import DetachedToolRuntime

if TYPE_CHECKING:
    from collections.abc import Collection, Mapping, Sequence

    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.event_journal.approval_calls import ApprovalCall
    from mindroom.llm.runs import RunRequirement
    from mindroom.tool_system.agent_tool_calls import PreparedAgentToolBinding, PreparedAgentToolCatalog
    from mindroom.tool_system.registry import ToolRegistry
    from mindroom.tool_system.runtime_context import ToolRuntimeContext
    from mindroom.tool_system.tool_access import ToolKey
    from mindroom.tool_system.worker_routing import ResolvedWorkerTarget, ToolExecutionIdentity

__all__ = [
    "authorize_prepared_tool_call",
    "check_prepared_catalog_authority",
    "require_original_toolkit",
    "required_approval_tool_names",
    "validate_approval_tool_owners",
]

# Root `Config` sections whose authority is checked per agent, per call, or live rather than dumped whole.
_SCOPED_CONFIG_FIELDS = frozenset({"agents", "personal_agents", "teams", "tool_approval"})

# Root `Config` fields that never affect a prepared CLI catalog's toolkits or permissions. Every other root field,
# including any added later, stays included in `_catalog_authority` (fail-closed).
_NON_CATALOG_CONFIG_FIELDS = frozenset(
    {
        "calls",
        "debug",
        "event_journal",
        "judgments",
        "matrix_space",
        "models",
        "prompts",
        "room_defaults",
        "room_models",
        "room_thread_summary_models",
        "rooms",
        "scheduler_catch_up_grace_seconds",
        "server_emoji",
        "slack",
        "tailnet_ssh",
        "timezone",
        "triggers",
        "voice",
    },
)

# `DefaultsConfig` fields that shape only prompts, streaming/UI presentation, Matrix dispatch/history replay,
# thread summaries, or background automations—never prepared toolkits or permissions. Every other
# `DefaultsConfig` field (including future ones) stays included in `_catalog_authority` (fail-closed).
_NON_CATALOG_DEFAULTS_FIELDS = frozenset(
    {
        "automations",
        "cheap_model",
        "coalescing",
        "cold_cache",
        "enable_streaming",
        "large_message_strategy",
        "markdown",
        "max_consecutive_agent_replies",
        "max_preload_file_chars",
        "max_tool_calls_from_history",
        "mid_turn",
        "num_history_messages",
        "num_history_runs",
        "participation",
        "room_activity",
        "show_reasoning",
        "show_stop_button",
        "show_tool_calls",
        "streaming",
        "thread_summary_first_threshold",
        "thread_summary_model",
        "thread_summary_passive",
        "thread_summary_subsequent_interval",
        "thread_summary_temperature",
        "tool_trace_preview",
    },
)

# `AgentConfig` fields of an agent's own entry that never affect the toolkits a prepared catalog built or their
# permissions (its `rooms` are checked separately for the active room). Every other field of the entry, including
# any added later, stays included in `_catalog_authority` (fail-closed).
_NON_CATALOG_AGENT_FIELDS = frozenset(
    {
        "accept_invites",
        "automations",
        "cheap_model",
        "cold_cache",
        "display_name",
        "instructions",
        "markdown",
        "max_tool_calls_from_history",
        "mid_turn",
        "minimal_instructions",
        "model",
        "num_history_messages",
        "num_history_runs",
        "participation",
        "role",
        "room_activity",
        "room_thread_modes",
        "show_reasoning",
        "show_tool_calls",
        "thread_exports",
        "thread_mode",
        "timezone",
    },
)

# `RouterConfig` fields that never affect a prepared catalog's toolkits or permissions (`router.access` stays
# included fail-closed).
_NON_CATALOG_ROUTER_FIELDS = frozenset({"accept_invites", "judgment", "model", "threshold"})
# Private config state that records where the config came from or how agents were generated, never what they hold;
# every other private field, such as whether approved egress is enabled, counts as authority.
_PROVENANCE_PRIVATE_FIELDS = frozenset(
    {
        "_source_files",
        "_source_fingerprint",
        "_uses_includes",
        "_generated_agent_dumps",
        "_personal_agent_call_templates",
        "_personal_agent_call_agents",
        "_personal_agents_added_agents_section",
    },
)
# Private config state kept per agent, of which only the catalog's own agent's entry counts.
_PER_AGENT_PRIVATE_FIELDS = frozenset({"_personal_agent_instances", "_generated_agents"})


def validate_approval_tool_owners(
    owners: Mapping[tuple[str, str], str],
    calls: Sequence[ApprovalCall],
    requirements: Sequence[RunRequirement],
) -> None:
    """Refuse an approved call unless the waiting call it names still has its recorded function, arguments, member, and toolkit.

    ``owners`` are the rebuilt agent's, as ``require_original_toolkit`` reads them. The resume itself refuses decisions
    that do not cover the waiting calls exactly; this check binds each approval to the toolkit it was granted for.
    """
    pending = {
        requirement.tool_execution.tool_call_id: requirement
        for requirement in requirements
        if requirement.needs_confirmation
    }
    for call in calls:
        requirement = pending.get(call.tool_call_id)
        if requirement is None:
            msg = "Saved approval calls no longer match the pending requirements; retry the request"
            raise RuntimeError(msg)
        tool = requirement.tool_execution
        if (
            tool.tool_name != call.tool_name
            or not call.binds_arguments(tool.tool_args)
            or (requirement.member_agent_id is not None and requirement.member_agent_id != call.invoking_agent)
        ):
            msg = "Saved approval function, arguments, or member no longer match the pending call; retry the request"
            raise RuntimeError(msg)
        require_original_toolkit(owners, call)


def require_original_toolkit(owners: Mapping[tuple[str, str], str], call: ApprovalCall) -> None:
    """Refuse an approved ``call`` unless its agent still offers the function from the toolkit the approval recorded.

    ``owners`` maps ``(agent id, function name)`` to the authored toolkit the rebuilt agent offers the function from,
    as ``tool_owners_by_agent`` returns it, so a removed or replaced tool cannot run under an old approval.
    """
    if call.toolkit_name is None or owners.get((call.invoking_agent, call.tool_name)) != call.toolkit_name:
        msg = f"Saved approval tool {call.tool_name!r} no longer has its original toolkit; retry the request"
        raise RuntimeError(msg)


async def _warm_approval_mcp_catalog(
    server_id: str,
    tool_name: str,
    *,
    agent_name: str,
    config: Config,
    runtime_paths: RuntimePaths,
    execution_identity: ToolExecutionIdentity,
) -> None:
    """Warm one required catalog through normal agent credential routing."""
    manager = require_mcp_server_manager()
    if manager is None:
        msg = f"MCP tool {tool_name!r} is unavailable for approval continuation"
        raise RuntimeError(msg)
    runtime = await asyncio.to_thread(
        resolve_agent_runtime,
        agent_name,
        config,
        runtime_paths,
        execution_identity=execution_identity,
        create=False,
    )
    await manager.get_request_catalog(
        server_id,
        credentials_manager=get_runtime_credentials_manager(runtime_paths),
        worker_target=runtime.execution.worker_target,
        expected_config=config,
    )


async def required_approval_tool_names(
    agent_name: str,
    calls: Sequence[ApprovalCall],
    *,
    config: Config,
    runtime_paths: RuntimePaths,
    tools: ToolRegistry,
    execution_identity: ToolExecutionIdentity,
    delegation_depth: int,
    runtime_toolkits: Collection[str] = (),
) -> tuple[str, ...]:
    """Return the toolkits a saved approval recorded, after checking that the agent may still use each.

    ``tools`` is the registry the resumed run builds from, and ``delegation_depth`` the depth of the paused run, whose
    build offers the toolkits at that depth.
    """
    if not calls:
        return ()
    if any(call.invoking_agent != agent_name or not call.toolkit_name for call in calls):
        msg = "Saved approval has unknown toolkit ownership; retry the request"
        raise RuntimeError(msg)
    agent_tools = resolve_agent_tools(config, agent_name, tools)
    offered = agent_tools.candidates(
        depth=delegation_depth,
        room_tools=turn_keeps_room_tools(execution_identity),
        portable_search=True,
    )
    required = sorted({call.toolkit_name for call in calls if call.toolkit_name is not None})
    for name in required:
        if name in runtime_toolkits:
            if agent_name not in config.agents:
                msg = f"Saved approval toolkit {name!r} is no longer permitted; retry the request"
                raise RuntimeError(msg)
            continue
        # A call names its authored entry; the toolkits a preset or an implied tool brings in share that name.
        owned = [entry for entry in offered if (entry.authored_name or entry.name) == name]
        if (
            not owned
            and name == "desktop"
            and "desktop" not in agent_tools.facts.disabled
            and turn_keeps_room_tools(execution_identity)
            and agent_tools.tools.available("desktop")
            and has_ready_self_service_desktop(config, runtime_paths, agent_name, execution_identity.requester_id)
        ):
            continue
        if not owned:
            in_room = agent_tools.candidates(depth=delegation_depth, portable_search=True)
            needs_room = any((entry.authored_name or entry.name) == name for entry in in_room)
            reason = "requires room context" if needs_room else "is no longer permitted"
            msg = f"Saved approval toolkit {name!r} {reason}; retry the request"
            raise RuntimeError(msg)
        await _warm_owned_mcp_servers(
            tuple(entry.name for entry in owned),
            toolkit_name=name,
            agent_name=agent_name,
            tools=agent_tools.tools,
            config=config,
            runtime_paths=runtime_paths,
            execution_identity=execution_identity,
        )
    return tuple(required)


async def _warm_owned_mcp_servers(
    entry_names: Sequence[str],
    *,
    toolkit_name: str,
    agent_name: str,
    tools: ToolRegistry,
    config: Config,
    runtime_paths: RuntimePaths,
    execution_identity: ToolExecutionIdentity,
) -> None:
    for entry_name in entry_names:
        server_id = tools.mcp_server_id(entry_name)
        if server_id is None:
            continue
        server_config = config.mcp_servers.get(server_id)
        if server_config is None or not server_config.enabled:
            msg = f"Saved approval toolkit {toolkit_name!r} is unavailable; retry the request"
            raise RuntimeError(msg)
        await _warm_approval_mcp_catalog(
            server_id,
            entry_name,
            agent_name=agent_name,
            config=config,
            runtime_paths=runtime_paths,
            execution_identity=execution_identity,
        )


def _catalog_authority(config: Config, agent_name: str) -> dict[str, Any] | None:
    """Return the config inputs this agent's catalog depends on, or None once the agent is gone.

    Authority is fail-closed via explicit exclusion sets: any field not listed in
    ``_SCOPED_CONFIG_FIELDS``, ``_NON_CATALOG_CONFIG_FIELDS``, ``_NON_CATALOG_DEFAULTS_FIELDS``,
    ``_NON_CATALOG_AGENT_FIELDS``, or ``_NON_CATALOG_ROUTER_FIELDS``—including fields added later—remains
    part of the catalog's authority.

    ``agents`` keeps only this agent's own entry (with room removals checked against the active room),
    ``personal_agents`` keeps this agent's template metadata: its ``agent`` fields and ``users`` overrides are
    already reflected in the expanded agent entry. ``teams`` is re-checked live in ``_prepared_requester_allowed``,
    and ``tool_approval`` is checked per called key in ``_call_approval_authority``.
    Tools that consult excluded fields (``debug.log_llm_requests``, ``triggers``, ``judgments``, ``timezone``,
    ``tool_trace_preview``) read ``current_config`` live; ``thread_mode`` and ``room_thread_modes`` shape Matrix
    reply threading rather than tool permissions.
    """
    agent = config.agents.get(agent_name)
    if agent is None:
        return None
    private = config.__pydantic_private__ or {}
    exclude: dict[str, set[str] | bool] = {
        **dict.fromkeys(_SCOPED_CONFIG_FIELDS | _NON_CATALOG_CONFIG_FIELDS, True),
        "defaults": set(_NON_CATALOG_DEFAULTS_FIELDS),
        "router": set(_NON_CATALOG_ROUTER_FIELDS),
    }
    dump = config.model_dump(exclude=exclude)
    personal_instance = config.personal_agent_instance(agent_name)
    own_template = config.personal_agents.get(personal_instance.template) if personal_instance is not None else None
    return {
        **dump,
        "agent": agent.model_dump(exclude=set(_NON_CATALOG_AGENT_FIELDS) | {"rooms"}),
        "personal_agent_template": (
            own_template.model_dump(exclude={"agent", "users"}) if own_template is not None else None
        ),
        "private": {
            name: value.get(agent_name) if name in _PER_AGENT_PRIVATE_FIELDS else value
            for name, value in private.items()
            if name not in _PROVENANCE_PRIVATE_FIELDS
        },
    }


def _call_approval_authority(
    config: Config,
    tools: ToolRegistry,
    key: ToolKey | str,
    catalog: PreparedAgentToolCatalog,
) -> tuple[Any, ...]:
    if isinstance(key, str):
        return (json.dumps(config.tool_approval.model_dump(), sort_keys=True, separators=(",", ":")),)
    registered_toolkit = None if key.toolkit == "agent" else key.toolkit
    names = (catalog.enclosing_tool, *approval_policy_names(config, tools, registered_toolkit, key.function))
    return (
        config.tool_approval.model_dump(exclude={"rules"}),
        *((name, effective_tool_approval_policy(config, name, agent_name=catalog.agent_name)) for name in names),
    )


def _active_room_not_removed(
    old_rooms: list[str],
    new_rooms: list[str],
    context: ToolRuntimeContext,
    *,
    invites_disabled: bool = False,
) -> bool:
    """Keep the active room eligible after room removals, requiring a configured room when invites turn off."""
    dropped = set(old_rooms).difference(new_rooms)
    if not dropped and not invites_disabled:
        return True

    def is_room_id(room: str) -> bool:
        return room.startswith("!") and len(room) > 1 and not any(char.isspace() for char in room)

    retained = set(resolve_room_aliases(new_rooms, context.runtime_paths))
    active = resolve_room_id(context.room_id, context.runtime_paths)
    active_resolved = is_room_id(active)
    if invites_disabled and not (active_resolved and active in retained):
        return False
    return not dropped or all(
        is_room_id(room) and (room in retained or (active_resolved and room != active))
        for room in resolve_room_aliases(list(dropped), context.runtime_paths)
    )


def check_prepared_catalog_authority(catalog: PreparedAgentToolCatalog, *, key: ToolKey | str) -> Config:
    """Return the current config if it still permits the prepared catalog and key."""
    context = catalog.authority
    actor = context.agent_name
    msg = "Current configuration no longer permits this prepared CLI call"
    if isinstance(context, DetachedToolRuntime):
        current = context.authority.config_provider()
        if current is None or actor not in current.agents:
            raise PermissionError(msg)
    else:
        current = context.current_config
    if current is context.config:
        return current
    if isinstance(context, DetachedToolRuntime):
        pinned = context.authority.plugins
        old_tools = (pinned or config_plugins(context.config, context.runtime_paths)).tools
        current_tools = (
            pinned.for_config(current, context.runtime_paths)
            if pinned is not None
            else config_plugins(current, context.runtime_paths)
        ).tools
    else:
        old_tools = context.plugins.tools
        current_tools = config_plugins(current, context.runtime_paths).tools
    old_agent, current_agent = context.config.agents.get(actor), current.agents.get(actor)
    if (
        old_agent is None
        or current_agent is None
        or (
            not isinstance(context, DetachedToolRuntime)
            and not _active_room_not_removed(
                old_agent.rooms,
                current_agent.rooms,
                context,
                invites_disabled=bool(old_agent.accept_invites) and not current_agent.accept_invites,
            )
        )
        or _call_approval_authority(current, current_tools, key, catalog)
        != _call_approval_authority(context.config, old_tools, key, catalog)
        or _catalog_authority(current, actor) != _catalog_authority(context.config, actor)
    ):
        raise PermissionError(msg)
    return current


def _prepared_requester_allowed(catalog: PreparedAgentToolCatalog, config: Config) -> bool:
    context = catalog.authority
    if not isinstance(context, DetachedToolRuntime):
        actor = context.agent_name
        responders = {actor}
        if catalog.allow_team_member and not context.is_delegated_child:
            recipient = context.recipient
            original_team = context.config.teams.get(recipient)
            if original_team is not None:
                # A configured team grants its actual members. A removed team or lost active room invalidates
                # the prepared authority; never fall back to the member's independent access.
                team = config.teams.get(recipient)
                if (
                    team is None
                    or actor not in original_team.agents
                    or actor not in team.agents
                    or not _active_room_not_removed(
                        original_team.rooms,
                        team.rooms,
                        context,
                        invites_disabled=bool(original_team.accept_invites) and not team.accept_invites,
                    )
                ):
                    return False
            # Use the original relationship: a newly configured team cannot grant access to a prepared call.
            responders = accessed_entities(context.config, recipient, actor)
        return is_sender_allowed_for_entity_replies_in_room(
            context.requester_id,
            responders,
            config,
            context.room_id,
            context.runtime_paths,
            context.require_agent_reply_memberships(),
            require_resolved_membership=True,
        )
    return is_sender_allowed_for_responder(
        context.requester_id,
        catalog.agent_name,
        None,
        config,
        context.runtime_paths,
        context.authority.agent_reply_memberships,
    )


async def authorize_prepared_tool_call(
    binding: PreparedAgentToolBinding,
    *,
    expected_worker_target: ResolvedWorkerTarget,
) -> None:
    """Recheck a prepared dispatch against its original authority.

    Native catalogs may opt into the configured team's requester policy for non-delegated members or, for an ad hoc
    team, recheck both the transport and member. CLI catalogs default to the member's own access and shell approval.

    Its toolkits must still be what the current config would give the agent (`check_prepared_catalog_authority`), so
    only live membership, worker routing, and function filters change. Recovery restores configured toolkits through
    ``required_approval_tool_names`` before rebuilding the agent.
    """
    catalog = binding.catalog
    tool_function_filter = catalog.authority.tool_function_filter
    config = check_prepared_catalog_authority(catalog, key=binding.key)
    # The reserved namespace is assigned only to functions generated for this agent's
    # build. Never accept a binding the catalog does not own or use the namespace to
    # bypass current config/membership/worker checks.
    if binding.key.toolkit == "agent" and (
        not catalog.owns(binding)
        or binding.function.name != binding.key.function
        or catalog.agent_name not in config.agents
    ):
        msg = "Generated CLI function no longer belongs to its prepared Agent"
        raise PermissionError(msg)
    current_worker_target = catalog.worker_target()
    sandbox_placement_changed = (
        (expected_worker_target.placement is not None and expected_worker_target.placement.sandbox is not None)
        or (current_worker_target.placement is not None and current_worker_target.placement.sandbox is not None)
    ) and current_worker_target.placement != expected_worker_target.placement
    if (
        current_worker_target != expected_worker_target
        or sandbox_placement_changed
        or not _prepared_requester_allowed(catalog, config)
        or (tool_function_filter is not None and not tool_function_filter(binding.function))
    ):
        msg = "Current authorization no longer permits this prepared CLI call"
        raise PermissionError(msg)
