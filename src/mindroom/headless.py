"""Run one configured agent's turn from another Python program, without a Matrix homeserver or ``mindroom run``."""

from __future__ import annotations

import asyncio
from collections import Counter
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
from mindroom.constants import AI_RUN_METADATA_KEY, resolve_runtime_paths
from mindroom.delegation.lifecycle import detached_child_run_scope, running_child_run
from mindroom.entity_resolution import persist_offline_entity_accounts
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
from mindroom.tool_system.output_files import tool_workdir
from mindroom.tool_system.placement import tool_placement
from mindroom.tool_system.plugins import (
    HeadlessPluginOwnershipError,
    config_plugins,
    load_headless_plugins,
    mask_runtime_unavailable_tools,
    raise_if_required_plugin_skipped,
)
from mindroom.tool_system.runtime_context import (
    DetachedRequesterContext,
    detached_authority_scope,
)
from mindroom.tool_system.worker_routing import build_tool_execution_identity
from mindroom.turn_model import ModelScope, TurnBudget, resolve_turn_model
from mindroom.workflow_runs.store import WorkflowRunStoreError

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Callable, Mapping
    from contextlib import AbstractContextManager
    from pathlib import Path

    from pydantic import JsonValue

    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.mcp.manager import MCPServerManager
    from mindroom.tool_system.plugins import ConfigPlugins
    from mindroom.tool_system.registry import ToolRegistry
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
    tools: ToolRegistry | None = None,
) -> list[str]:
    """Return why ``agent`` or a subagent it may delegate to needs a running MindRoom or a Matrix room."""
    tools = tools if tools is not None else config_plugins(config, runtime_paths).tools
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
) -> AsyncIterator[MCPServerManager | None]:
    """Own only the MCP sessions the lead and its reachable subagents can use."""
    tools = config_plugins(config, runtime_paths).tools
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
    tools: ToolRegistry | None = None,
) -> list[str]:
    problems = []
    if agent in config.teams:
        problems.append(f"{agent!r} is a team; headless runs serve agents only")
    elif agent not in config.agents:
        problems.append(f"no agent named {agent!r} is configured")
    else:
        problems.extend(_agent_problems(config, runtime_paths, agent, tools=tools))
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


def _load_and_check_plugins(
    config: Config,
    paths: RuntimePaths,
    identity: ToolExecutionIdentity,
    *,
    minimal: bool = False,
    workflow: bool = False,
) -> ConfigPlugins:
    try:
        plugins = load_headless_plugins(config, paths)
    except HeadlessPluginOwnershipError as exc:
        raise HeadlessConfigError([str(exc)]) from exc
    if problems := _agent_problems(config, paths, identity.agent_name, tools=plugins.tools):
        raise HeadlessConfigError(problems)
    _check_mode(config, paths, identity, plugins.tools, minimal=minimal, workflow=workflow)
    return plugins


def _validated(
    config: Mapping[str, Any],
    *,
    agent: str,
    storage: Path,
    workdir: Path | None,
    requester_id: str | None,
    minimal: bool,
    workflow: bool = False,
) -> tuple[Config, RuntimePaths, Path | None, ToolExecutionIdentity]:
    """Return the validated config, paths, and turn identity, or raise ``HeadlessConfigError``.

    The path tools open their base directory without following a link, so the workdir is the directory itself.
    """
    if minimal and workflow:
        raise HeadlessConfigError(["workflow=True cannot be combined with minimal=True; select minimal on agent nodes"])
    # The calling program owns the process's output, so MindRoom logs through its logging setup instead of stdout.
    use_library_logging()
    storage = storage.expanduser().resolve()
    runtime_paths = resolve_runtime_paths(config_path=storage / "config.yaml", storage_path=storage)
    validated, tools, skipped = validate_config_with_runtime_tools(
        dict(config),
        runtime_paths,
        tolerate_plugin_load_errors=True,
    )
    raise_if_required_plugin_skipped(validated, skipped)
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
    return validated, runtime_paths, workdir, identity


def validate_config(
    config: Mapping[str, Any],
    *,
    agent: str,
    storage: Path,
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
        workdir=workdir,
        requester_id=requester_id,
        minimal=minimal,
        workflow=workflow,
    )[0]


def _requester_context(
    validated: Config,
    runtime_paths: RuntimePaths,
    identity: ToolExecutionIdentity,
) -> DetachedRequesterContext:
    requester = identity.requester_id
    assert requester is not None
    return DetachedRequesterContext(
        requester_id=requester,
        config=validated,
        runtime_paths=runtime_paths,
        agent_reply_memberships=AgentReplyMembershipIndex(),
        config_provider=lambda: validated,
        budget_monitor=None,
    )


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
    validated, runtime_paths, workdir, identity = _validated(
        config,
        agent=agent,
        storage=storage,
        workdir=workdir,
        requester_id=requester_id,
        minimal=minimal,
    )
    _load_and_check_plugins(validated, runtime_paths, identity, minimal=minimal)
    persist_offline_entity_accounts(validated, runtime_paths)
    authority = _requester_context(validated, runtime_paths, identity)
    requester = authority.requester_id
    model = resolve_turn_model(validated, runtime_paths, ModelScope(entity=agent), TurnBudget(None, requester))
    turn = detached_turn_context(
        agent,
        session_id=identity.session_id,
        execution_identity=identity,
        model_name=model.model_name,
        prompt=prompt,
    )
    async with (
        _headless_mcp_scope(validated, runtime_paths, agent),
        agent_cli_scope(validated, runtime_paths, identity, minimal=minimal),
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
        validated, paths, workdir, identity = _validated(
            config,
            agent=agent,
            storage=storage,
            workdir=workdir,
            requester_id=requester_id,
            minimal=False,
            workflow=True,
        )
        plugins = _load_and_check_plugins(validated, paths, identity, workflow=True)
        persist_offline_entity_accounts(validated, paths)
        with detached_child_run_scope():
            async with _headless_model_connections(), _headless_mcp_scope(validated, paths, agent) as mcp:
                return await execute_workflow(
                    _requester_context(validated, paths, identity),
                    identity,
                    arguments,
                    plugins=plugins,
                    workdir=workdir,
                    mcp=mcp,
                    headers=partial(_headers_scope, agent, request_headers),
                    wall_deadline=wall_deadline,
                )
    except (ScriptRunManagerError, WorkflowRunStoreError) as exc:
        raise HeadlessConfigError([str(exc)]) from exc
