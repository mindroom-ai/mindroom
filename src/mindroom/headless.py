"""Run one configured agent's turn from another Python program, without a Matrix homeserver or ``mindroom run``."""

from __future__ import annotations

import asyncio
import inspect
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass, replace
from functools import partial
from time import monotonic
from typing import TYPE_CHECKING, Any
from uuid import uuid4

from mindroom._headless_gateway import agent_cli_scope
from mindroom._headless_workflow import (
    HeadlessWorkflowNode,
    HeadlessWorkflowResult,
    HeadlessWorkflowUsage,
    execute_workflow,
    workflow_arguments,
    workflow_problems,
)
from mindroom.agent_cli.minimal_mode_preflight import minimal_mode_problems
from mindroom.agent_reply_membership import AgentReplyMembershipIndex
from mindroom.ai import ai_response
from mindroom.background_tasks import run_coroutine_until_complete
from mindroom.config.resolution import agent_knowledge_base_ids, memory_backend, memory_search, uses_knowledge_graph
from mindroom.config.runtime import validate_config_with_runtime_tools
from mindroom.config.tool_aliases import canonical_tool_name
from mindroom.constants import AI_RUN_METADATA_KEY, resolve_runtime_paths
from mindroom.delegation.lifecycle import detached_child_run_scope, running_child_run
from mindroom.entity_resolution import persist_offline_entity_accounts
from mindroom.hooks import HookBindings, HookRegistryState, get_hook_metadata
from mindroom.llm.request_context import bind_request_headers
from mindroom.logging_config import use_library_logging
from mindroom.matrix.state import matrix_state_for_runtime
from mindroom.mcp.errors import MCPConnectionError, MCPError
from mindroom.mcp.toolkit import mcp_server_manager_scope
from mindroom.providers.model_http_client import aclose_model_http_client
from mindroom.response_turn import detached_turn_context
from mindroom.script_runs.manager import ScriptRunManagerError
from mindroom.tool_jobs.instances import background_runtime_scope
from mindroom.tool_system.agent_tools import resolve_agent_tools
from mindroom.tool_system.authoring import Toolkit
from mindroom.tool_system.output_files import tool_workdir
from mindroom.tool_system.placement import tool_placement
from mindroom.tool_system.plugins import (
    HeadlessPluginOwnershipError,
    load_headless_plugins,
    mask_runtime_unavailable_tools,
    raise_if_required_plugin_skipped,
    with_toolkit_grants,
)
from mindroom.tool_system.registry import ToolMetadataValidationError
from mindroom.tool_system.runtime_context import (
    DetachedRequesterContext,
    detached_authority_scope,
)
from mindroom.tool_system.toolkits import toolkit_worker_stand_ins
from mindroom.tool_system.worker_routing import build_tool_execution_identity
from mindroom.turn_model import ModelScope, TurnBudget, resolve_turn_model
from mindroom.workflow_runs.store import WorkflowRunStoreError

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Callable
    from contextlib import AbstractContextManager
    from pathlib import Path

    from pydantic import JsonValue

    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.hooks import HookCallback
    from mindroom.mcp.manager import MCPServerManager
    from mindroom.tool_system.plugins import ConfigPlugins
    from mindroom.tool_system.registry import ToolkitGrants, ToolRegistry
    from mindroom.tool_system.worker_routing import ToolExecutionIdentity
    from mindroom.workflow_runs.models import WorkflowNode, WorkflowRun


__all__ = [
    "HeadlessConfigError",
    "HeadlessResult",
    "HeadlessRun",
    "HeadlessWorkflowNode",
    "HeadlessWorkflowResult",
    "HeadlessWorkflowUsage",
    "run_turn",
    "run_workflow",
    "validate_config",
]


class HeadlessConfigError(ValueError):
    """A config, storage, workdir, or requester that a headless run cannot serve; ``problems`` names each reason."""

    def __init__(self, problems: list[str]) -> None:
        self.problems = problems
        super().__init__("; ".join(problems))

    def __reduce__(self) -> tuple[type[HeadlessConfigError], tuple[list[str]]]:
        """Pickle by the problems, so the error keeps its message in another process, such as a process pool's."""
        return type(self), (self.problems,)


@dataclass(frozen=True)
class HeadlessResult:
    """How one headless turn ended: its reply text, and whether the turn completed or failed with that text."""

    text: str
    completed: bool
    failed: bool
    # The tool calls the agent itself made in the attempt that ended the turn; a subagent's calls are not counted.
    tool_calls: int
    run_metadata: Mapping[str, Any]


@dataclass(frozen=True)
class HeadlessRun:
    """One run within a headless turn that sends model requests: the lead agent's, or a subagent's."""

    agent_name: str
    # The subagent's ID, which its follow-ups keep; None for the lead.
    subagent_id: str | None
    # The ID of the subagent that started this one; None for the lead and the lead's own subagents.
    parent_subagent_id: str | None
    # 0 for the lead, 1 for its subagents, and one more for each nested level.
    depth: int
    workflow_run_id: str | None = None
    workflow_node_key: str | None = None
    workflow_node_label: str | None = None
    workflow_node_name: str | None = None


def _running_run(lead: str) -> HeadlessRun:
    """Return the run whose model request is being sent in this context: a running subagent, else the lead."""
    observation = running_child_run()
    if observation is None:
        return HeadlessRun(agent_name=lead, subagent_id=None, parent_subagent_id=None, depth=0)
    child, parent = observation.child, observation.parent
    return HeadlessRun(
        agent_name=child.child_agent_name,
        subagent_id=child.subagent_id,
        parent_subagent_id=None if parent is None else parent.child.subagent_id,
        depth=child.depth,
    )


# The last headless turn or workflow to end closes its event loop's pooled model connections.
_ACTIVE_TURNS: Counter[asyncio.AbstractEventLoop] = Counter()


@asynccontextmanager
async def _headless_model_connections() -> AsyncIterator[None]:
    """Keep model connections open until the last headless invocation on this loop ends."""
    loop = asyncio.get_running_loop()
    _ACTIVE_TURNS[loop] += 1
    try:
        yield
    finally:
        _ACTIVE_TURNS[loop] -= 1
        if not _ACTIVE_TURNS[loop]:
            del _ACTIVE_TURNS[loop]
            await aclose_model_http_client()


def _agent_problems(
    config: Config,
    runtime_paths: RuntimePaths,
    agent: str,
    *,
    tools: ToolRegistry,
) -> list[str]:
    """Return why ``agent`` or a subagent it may delegate to needs a running MindRoom or a Matrix room."""
    placement = tool_placement(runtime_paths, tools)
    allow_shell = config.defaults.allow_shell_without_worker
    problems = []
    for name in sorted(config.get_agent_delegation_closure(agent)):
        if agent_knowledge_base_ids(config, name):
            problems.append(f"agent {name!r}: knowledge bases need a running MindRoom to index them")
        if memory_backend(config, name) == "file" and memory_search(config, name).mode == "semantic":
            problems.append(f"agent {name!r}: semantic memory_search needs a running MindRoom to index memory")
        if uses_knowledge_graph(config, name):
            problems.append(f"agent {name!r}: the knowledge graph needs a running MindRoom")
        agent_tools = resolve_agent_tools(config, name, tools)
        mcp_tools = {tool: tools.mcp_server_id(tool) for tool in agent_tools.tool_names}
        for tool, server_id in mcp_tools.items():
            if server_id is not None:
                server = config.mcp_servers.get(server_id)
                if server is not None and server.enabled and server.auth is not None:
                    problems.append(
                        f"agent {name!r}: OAuth-backed MCP server {server_id!r} (tool {tool!r}) needs a running MindRoom",
                    )
        routed = [
            tool for tool, sid in mcp_tools.items() if sid is None and agent_tools.runs_in_worker(tool, placement)
        ]
        if routed:
            problems.append(
                f"agent {name!r} runs {', '.join(routed)} in a worker; set its worker_tools: [] to run them here",
            )
        if "shell" in agent_tools.tool_names and not allow_shell:
            problems.append(
                f"agent {name!r}: shell runs in this process; set defaults.allow_shell_without_worker: true",
            )
    return problems


@asynccontextmanager
async def _headless_mcp_scope(
    config: Config,
    runtime_paths: RuntimePaths,
    agent: str,
    tools: ToolRegistry,
) -> AsyncIterator[MCPServerManager | None]:
    """Own only the MCP sessions the lead and its reachable subagents can use."""
    server_ids = {
        tools.mcp_server_id(tool)
        for name in config.get_agent_delegation_closure(agent)
        for tool in resolve_agent_tools(config, name, tools).tool_names
    }
    servers = {
        sid: server
        for sid, server in config.mcp_servers.items()
        if sid in server_ids and server.enabled and server.auth is None
    }
    if not servers:
        with mcp_server_manager_scope(None):
            yield None
        return
    from mindroom.mcp.manager import MCPServerManager  # noqa: PLC0415 - keep the SDK transports out of ordinary runs.

    subset = config.model_copy(update={"mcp_servers": servers})
    manager = MCPServerManager(runtime_paths)
    try:
        await manager.sync_servers(subset)
        if failed := sorted(manager.failed_required_server_ids()):
            reasons = []
            for sid in failed:
                try:
                    manager.get_catalog(sid)
                except MCPError as exc:
                    # Transport errors can contain URLs or response details; report only the recorded error kind.
                    reasons.append(f"{sid} ({type(exc).__name__})")
                else:
                    reasons.append(sid)
            msg = f"Required MCP servers failed discovery: {', '.join(reasons)}"
            raise MCPConnectionError(failed[0], msg)
        with mcp_server_manager_scope(manager):
            yield manager
    finally:
        await run_coroutine_until_complete(manager.shutdown())


def _problems(
    config: Config,
    runtime_paths: RuntimePaths,
    agent: str,
    requester_id: str | None,
    workdir: Path | None,
    *,
    tools: ToolRegistry,
) -> list[str]:
    problems = []
    if agent in config.teams:
        problems.append(f"{agent!r} is a team; headless runs serve agents only")
    elif agent not in config.agents:
        problems.append(f"no agent named {agent!r} is configured")
    else:
        problems.extend(_agent_problems(config, runtime_paths, agent, tools=tools))
    problems.extend(_local_toolkit_problems(config, runtime_paths, tools))
    if requester_id is None:
        problems.append("administrators is empty; add the requester to it")
    elif requester_id not in config.administrators:
        problems.append(f"requester {requester_id!r} is not in administrators")
    if any(
        account.password or account.access_token
        for account in matrix_state_for_runtime(runtime_paths).accounts.values()
    ):
        problems.append(
            f"storage {runtime_paths.storage_root} holds a MindRoom instance's Matrix accounts; "
            "give headless runs a storage of their own",
        )
    if workdir is not None and not workdir.is_dir():
        problems.append(f"workdir {workdir} is not an existing directory")
    return problems


def _local_toolkit_problems(config: Config, paths: RuntimePaths, tools: ToolRegistry) -> list[str]:
    """Check explicit grants and effective filters without constructing any borrowed toolkit."""
    local_names = tools.local_tool_names
    if not local_names:
        return []
    problems = []
    for name, agent in config.agents.items():
        grant = tools.local_toolkits.get(name, {})
        problems.extend(
            f"agents.{name}.tools: in-process toolkit {entry.name!r} is not granted to this agent"
            for entry in agent.tools
            if entry.name in local_names and entry.name not in grant
        )
        if not grant:
            continue
        agent_tools = resolve_agent_tools(config, name, tools)
        for entry in agent_tools.facts.authored:
            if entry.name not in grant:
                continue
            try:
                agent_tools.functions_for(entry, paths, None, validate_filters=True)
            except ValueError as exc:
                problems.append(f"agent {name!r}, in-process toolkit {entry.name!r}: {exc}")
    return problems


def _check_mode(
    config: Config,
    paths: RuntimePaths,
    identity: ToolExecutionIdentity,
    tools: ToolRegistry,
    *,
    minimal: bool,
    workflow: bool,
) -> None:
    agent = identity.agent_name
    if minimal and (
        problems := minimal_mode_problems(config, paths, agent, identity, require_api_server=False, tools=tools)
    ):
        raise HeadlessConfigError([f"agent {agent!r}: {problem}" for problem in problems])
    if workflow and (problems := workflow_problems(config, paths, agent, tools=tools)):
        raise HeadlessConfigError(problems)


@dataclass(frozen=True)
class _LocalExtensions:
    toolkits: ToolkitGrants
    hooks: tuple[HookCallback, ...]

    def _overlay(self, config: Config, tools: ToolRegistry) -> ToolRegistry:
        try:
            return with_toolkit_grants(tools, self.toolkits, config.mcp_servers)
        except ToolMetadataValidationError as exc:
            raise HeadlessConfigError([str(exc)]) from exc


def _toolkit_grant(agent: str, values: Sequence[Toolkit]) -> Mapping[str, Toolkit]:
    if not isinstance(values, Sequence) or isinstance(values, str | bytes):
        raise HeadlessConfigError([f"In-process toolkits for agent {agent!r} must be a sequence of Toolkit instances"])
    grant: dict[str, Toolkit] = {}
    for toolkit in values:
        if not isinstance(toolkit, Toolkit):
            raise HeadlessConfigError([f"In-process toolkits for agent {agent!r} must be Toolkit instances"])
        name = toolkit.name
        if not isinstance(name, str) or not re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", name):
            raise HeadlessConfigError([f"In-process toolkit for agent {agent!r} must have a valid tool name"])
        canonical = canonical_tool_name(name)
        if name != canonical:
            raise HeadlessConfigError([f"In-process toolkit {name!r} is an alias for {canonical!r}"])
        if name in grant:
            raise HeadlessConfigError([f"Duplicate in-process toolkit {name!r} for agent {agent!r}"])
        if toolkit.requires_connect:
            raise HeadlessConfigError([f"In-process toolkit {name!r} cannot use requires_connect"])
        if toolkit_worker_stand_ins(toolkit) is not None:
            raise HeadlessConfigError([f"In-process toolkit {name!r} cannot run in a worker"])
        grant[name] = toolkit
    return grant


def _local_extensions(
    agent: str,
    toolkits: Sequence[Toolkit] | Mapping[str, Sequence[Toolkit]],
    hooks: Sequence[HookCallback],
) -> _LocalExtensions:
    # The empty flat sequence is the default, not an explicit grant.
    assignments = toolkits if isinstance(toolkits, Mapping) else ({agent: toolkits} if toolkits else {})
    grants = {name: _toolkit_grant(name, values) for name, values in assignments.items()}
    hook_names: set[str] = set()
    callbacks = tuple(hooks)
    for callback in callbacks:
        metadata = get_hook_metadata(callback)
        if metadata is None or not inspect.iscoroutinefunction(callback):
            raise HeadlessConfigError(["In-process hooks must be async callbacks decorated with @hook"])
        if metadata.hook_name in hook_names:
            raise HeadlessConfigError([f"Duplicate in-process hook {metadata.hook_name!r}"])
        hook_names.add(metadata.hook_name)
    return _LocalExtensions(grants, callbacks)


def _load_and_check_plugins(
    config: Config,
    paths: RuntimePaths,
    identity: ToolExecutionIdentity,
    local: _LocalExtensions,
    *,
    minimal: bool = False,
    workflow: bool = False,
) -> ConfigPlugins:
    try:
        plugins = load_headless_plugins(config, paths)
        if local.toolkits or local.hooks:
            plugins = replace(plugins, local_toolkits=local.toolkits, local_hooks=local.hooks)
        tools = plugins.tools
    except (HeadlessPluginOwnershipError, ToolMetadataValidationError) as exc:
        raise HeadlessConfigError([str(exc)]) from exc
    if problems := _agent_problems(config, paths, identity.agent_name, tools=tools):
        raise HeadlessConfigError(problems)
    _check_mode(config, paths, identity, tools, minimal=minimal, workflow=workflow)
    return plugins


def _validated(
    config: Mapping[str, Any],
    *,
    agent: str,
    storage: Path,
    config_dir: Path | None,
    toolkits: Sequence[Toolkit] | Mapping[str, Sequence[Toolkit]],
    hooks: Sequence[HookCallback],
    workdir: Path | None,
    requester_id: str | None,
    minimal: bool,
    workflow: bool = False,
) -> tuple[Config, RuntimePaths, Path | None, ToolExecutionIdentity, _LocalExtensions]:
    """Return the validated config, paths, and turn identity, or raise ``HeadlessConfigError``.

    The path tools open their base directory without following a link, so the workdir is the directory itself.
    """
    if minimal and workflow:
        raise HeadlessConfigError(["workflow=True cannot be combined with minimal=True; select minimal on agent nodes"])
    # The calling program owns the process's output, so MindRoom logs through its logging setup instead of stdout.
    use_library_logging()
    storage = storage.expanduser().resolve()
    runtime_paths = resolve_runtime_paths(
        config_path=(storage if config_dir is None else config_dir) / "config.yaml",
        config_dir=config_dir,
        storage_path=storage,
    )
    local = _local_extensions(agent, toolkits, hooks)
    validated, tools, skipped = validate_config_with_runtime_tools(
        dict(config),
        runtime_paths,
        tolerate_plugin_load_errors=True,
        tool_registry_overlay=local._overlay if any(local.toolkits.values()) else None,
    )
    raise_if_required_plugin_skipped(validated, skipped)
    if problems := [
        f"In-process toolkit grant names unknown agent or team {name!r}"
        for name in local.toolkits
        if name not in validated.agents or name in validated.teams
    ]:
        raise HeadlessConfigError(problems)
    tools = mask_runtime_unavailable_tools(tools, runtime_paths)
    workdir = workdir.expanduser().resolve() if workdir is not None else None
    requester = requester_id if requester_id is not None else next(iter(validated.administrators), None)
    if problems := _problems(validated, runtime_paths, agent, requester, workdir, tools=tools):
        raise HeadlessConfigError(problems)
    assert requester is not None, "a missing requester is one of the problems"
    identity = build_tool_execution_identity(
        channel="headless",
        agent_name=agent,
        runtime_paths=runtime_paths,
        requester_id=requester,
        room_id=None,
        thread_id=None,
        resolved_thread_id=None,
        session_id=f"headless:{uuid4().hex}",
    )
    _check_mode(validated, runtime_paths, identity, tools, minimal=minimal, workflow=workflow)
    return validated, runtime_paths, workdir, identity, local


def validate_config(
    config: Mapping[str, Any],
    *,
    agent: str,
    storage: Path,
    config_dir: Path | None = None,
    toolkits: Sequence[Toolkit] | Mapping[str, Sequence[Toolkit]] = (),
    hooks: Sequence[HookCallback] = (),
    workdir: Path | None = None,
    requester_id: str | None = None,
    minimal: bool = False,
    workflow: bool = False,
) -> Config:
    """Validate a turn or (with ``workflow=True``) workflow config without starting any services."""
    return _validated(
        config,
        agent=agent,
        storage=storage,
        config_dir=config_dir,
        toolkits=toolkits,
        hooks=hooks,
        workdir=workdir,
        requester_id=requester_id,
        minimal=minimal,
        workflow=workflow,
    )[0]


@asynccontextmanager
async def _requester_context(
    validated: Config,
    runtime_paths: RuntimePaths,
    identity: ToolExecutionIdentity,
    *,
    plugins: ConfigPlugins,
) -> AsyncIterator[DetachedRequesterContext]:
    requester = identity.requester_id
    assert requester is not None
    lifetime = HookRegistryState(plugins.hooks).lifetime()
    authority = DetachedRequesterContext(
        requester_id=requester,
        config=validated,
        runtime_paths=runtime_paths,
        agent_reply_memberships=AgentReplyMembershipIndex(),
        config_provider=lambda: validated,
        budget_monitor=None,
        plugins=plugins,
        hooks=HookBindings(registry=lifetime.registry, registry_state=lifetime),
    )
    try:
        yield authority
    finally:
        lifetime.end()


def _headers_scope(
    agent: str,
    request_headers: Callable[[HeadlessRun], Mapping[str, str]] | None,
    run: WorkflowRun | None = None,
    node: WorkflowNode | None = None,
) -> AbstractContextManager[None]:
    if request_headers is None:
        return bind_request_headers(None)
    if run is None or node is None:
        return bind_request_headers(lambda: request_headers(_running_run(agent)))
    run_id, key, label, name = run.run_id, node.key, node.label, node.name
    return bind_request_headers(
        lambda: request_headers(
            replace(
                _running_run(agent),
                workflow_run_id=run_id,
                workflow_node_key=key,
                workflow_node_label=label,
                workflow_node_name=name,
            ),
        ),
    )


async def run_turn(
    config: Mapping[str, Any],
    *,
    agent: str,
    prompt: str,
    storage: Path,
    config_dir: Path | None = None,
    toolkits: Sequence[Toolkit] | Mapping[str, Sequence[Toolkit]] = (),
    hooks: Sequence[HookCallback] = (),
    workdir: Path | None = None,
    requester_id: str | None = None,
    request_headers: Callable[[HeadlessRun], Mapping[str, str]] | None = None,
    minimal: bool = False,
) -> HeadlessResult:
    """Run ``agent``'s reply to ``prompt`` on this event loop, as ``requester_id`` or else the first administrator.

    MindRoom keeps its state under ``storage``. ``workdir``, when set, is where the file and shell tools of the agent
    and its subagents work. ``request_headers``, when set, gives the headers a run's OpenAI-family and Claude model
    requests carry.
    With ``minimal=True``, the lead agent reaches its tools through Bash.
    Cancelling the call cancels the turn and its running tool calls.
    """
    validated, runtime_paths, workdir, identity, local = _validated(
        config,
        agent=agent,
        storage=storage,
        config_dir=config_dir,
        toolkits=toolkits,
        hooks=hooks,
        workdir=workdir,
        requester_id=requester_id,
        minimal=minimal,
    )
    plugins = _load_and_check_plugins(validated, runtime_paths, identity, local, minimal=minimal)
    persist_offline_entity_accounts(validated, runtime_paths)
    model = resolve_turn_model(
        validated,
        runtime_paths,
        ModelScope(entity=agent),
        TurnBudget(None, identity.requester_id),
    )
    turn = detached_turn_context(
        agent,
        session_id=identity.session_id,
        execution_identity=identity,
        model_name=model.model_name,
        prompt=prompt,
    )
    async with (
        _requester_context(validated, runtime_paths, identity, plugins=plugins) as authority,
        _headless_mcp_scope(validated, runtime_paths, agent, plugins.tools),
        agent_cli_scope(validated, runtime_paths, identity, minimal=minimal, tools=plugins.tools),
        _headless_model_connections(),
    ):
        with (
            detached_authority_scope(authority, identity),
            detached_child_run_scope(),
            tool_workdir(workdir),
            background_runtime_scope(runtime_paths, None),
            _headers_scope(agent, request_headers),
        ):
            result = await ai_response(
                replace(turn, show_tool_calls=False, agent_mode="minimal" if minimal else "standard"),
                runtime_paths,
                validated,
            )
    metadata = result.run_metadata
    return HeadlessResult(
        text=result.text,
        completed=result.completed is not None,
        failed=result.failed is not None,
        tool_calls=metadata.get(AI_RUN_METADATA_KEY, {}).get("tools", {}).get("count", 0),
        run_metadata=metadata,
    )


async def run_workflow(
    config: Mapping[str, Any],
    *,
    agent: str,
    storage: Path,
    config_dir: Path | None = None,
    toolkits: Sequence[Toolkit] | Mapping[str, Sequence[Toolkit]] = (),
    hooks: Sequence[HookCallback] = (),
    source: str | None = None,
    name: str | None = None,
    args: Mapping[str, JsonValue] | None = None,
    workdir: Path | None = None,
    requester_id: str | None = None,
    request_headers: Callable[[HeadlessRun], Mapping[str, str]] | None = None,
    max_concurrent: int = 16,
    max_cost_usd: float | None = None,
    max_wall_seconds: float | None = None,
) -> HeadlessWorkflowResult:
    """Run trusted local workflow Python as ``agent`` without a Matrix homeserver.

    Supply either inline ``source`` or the ``name`` of a saved workflow in the owner's workspace. ``workdir``
    changes the file and shell tools' base directory, not the script workspace. Cancellation stops the owned
    process and agent jobs before propagating; a wall deadline instead returns an interrupted result.
    """
    started = monotonic()
    try:
        arguments = workflow_arguments(source, name, args, max_concurrent, max_cost_usd, max_wall_seconds)
        wall_deadline = None if max_wall_seconds is None else started + max_wall_seconds
        validated, paths, workdir, identity, local = _validated(
            config,
            agent=agent,
            storage=storage,
            config_dir=config_dir,
            toolkits=toolkits,
            hooks=hooks,
            workdir=workdir,
            requester_id=requester_id,
            minimal=False,
            workflow=True,
        )
        plugins = _load_and_check_plugins(validated, paths, identity, local, workflow=True)
        persist_offline_entity_accounts(validated, paths)
        with detached_child_run_scope():
            async with (
                _requester_context(validated, paths, identity, plugins=plugins) as authority,
                _headless_model_connections(),
                _headless_mcp_scope(validated, paths, agent, plugins.tools) as mcp,
            ):
                return await execute_workflow(
                    authority,
                    identity,
                    arguments,
                    workdir=workdir,
                    mcp=mcp,
                    headers=partial(_headers_scope, agent, request_headers),
                    wall_deadline=wall_deadline,
                )
    except (ScriptRunManagerError, WorkflowRunStoreError) as exc:
        raise HeadlessConfigError([str(exc)]) from exc
