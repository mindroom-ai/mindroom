"""Invocation-owned adapter for the durable workflow runtime and its loopback capabilities."""

from __future__ import annotations

import asyncio
import json
from contextlib import AsyncExitStack, asynccontextmanager, contextmanager
from dataclasses import dataclass, replace
from sys import float_info
from typing import TYPE_CHECKING, Any, cast
from uuid import uuid4

from fastapi import FastAPI

from mindroom.agent_cli.minimal_mode_preflight import minimal_mode_problems
from mindroom.agent_cli.session import ScopedAgentCliEndpoint, TurnToolRegistry, scoped_agent_cli_endpoint
from mindroom.api.agent_cli import bind_agent_cli_registry
from mindroom.api.agent_cli import router as agent_cli_router
from mindroom.api.listener import serve_listener
from mindroom.api.script_gateway import bind_script_tool_broker
from mindroom.api.script_gateway import router as script_router
from mindroom.api.workflow_gateway import bind_workflow_engine
from mindroom.api.workflow_gateway import router as workflow_router
from mindroom.approval.tool_approval import ToolApprovalDecision
from mindroom.background_tasks import run_coroutine_until_complete
from mindroom.custom_tools.workflow_peers import workflow_peer_engine_scope
from mindroom.event_journal import EventJournalStore
from mindroom.mcp.toolkit import mcp_server_manager_scope
from mindroom.script_runs.broker import ScriptRuntimeWorkerAuthority, ScriptToolBroker, drain_script_tool_cleanup
from mindroom.script_runs.manager import ScriptRunManager, workflow_placement
from mindroom.script_runs.store import ScriptRunStore
from mindroom.script_runs.worker_client import ScriptWorkerClient
from mindroom.shell.supervisor import background_script_supervision_supported
from mindroom.tool_jobs.runtime import JobAccessError, ToolJobRuntime, background_runtime_scope, is_workflow_node_job
from mindroom.tool_system.agent_tools import resolve_agent_tools
from mindroom.tool_system.output_files import tool_workdir
from mindroom.tool_system.plugins import config_plugins
from mindroom.tool_system.runtime_context import DetachedToolRuntime, tool_execution_scope
from mindroom.tool_system.worker_routing import durable_conversation_scope, serialize_tool_execution_identity
from mindroom.workflow_runs.agent_nodes import AgentRuntime
from mindroom.workflow_runs.engine import WorkflowEngine
from mindroom.workflow_runs.limits import run_usage
from mindroom.workflow_runs.models import TERMINAL_RUN_STATES, WorkflowRunState
from mindroom.workflow_runs.start import (
    reserve_workflow,
    validate_max_concurrent,
    validate_max_cost_usd,
    workflow_limits,
)
from mindroom.workflow_runs.store import WorkflowRunStore, WorkflowRunStoreError

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Callable, Iterator, Mapping
    from contextlib import AbstractAsyncContextManager, AbstractContextManager
    from pathlib import Path

    from pydantic import JsonValue
    from starlette.types import ASGIApp, Receive, Scope, Send

    from mindroom.approval.tool_approval import BackgroundScriptToolOrigin
    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.mcp.manager import MCPServerManager
    from mindroom.script_runs.models import ScriptRunRecord
    from mindroom.tool_jobs.runtime import BackgroundJob, JobGrant
    from mindroom.tool_system.runtime_context import DetachedRequesterContext, ToolExecutionContext
    from mindroom.tool_system.worker_routing import ToolExecutionIdentity
    from mindroom.workflow_runs.engine import ResumeAccess
    from mindroom.workflow_runs.models import WorkflowNode, WorkflowNodeState, WorkflowRun


@dataclass(frozen=True, slots=True)
class HeadlessWorkflowNode:
    """One current node in the root workflow, in durable sequence order."""

    id: str
    key: str
    kind: str
    label: str
    name: str | None
    state: WorkflowNodeState
    generation: int
    cached: bool


@dataclass(frozen=True, slots=True)
class HeadlessWorkflowUsage:
    """Recorded usage; cost is a lower bound when ``cost_unknown`` is true."""

    input_tokens: int
    output_tokens: int
    tool_calls: int
    cost_usd: float
    cost_unknown: bool
    attempt_cost_usd: float


@dataclass(frozen=True, slots=True)
class HeadlessWorkflowResult:
    """The terminal root state, its script report, and a summary of its durable nodes and usage."""

    run_id: str
    state: WorkflowRunState
    result: JsonValue
    error: str | None
    nodes: tuple[HeadlessWorkflowNode, ...]
    usage: HeadlessWorkflowUsage


def workflow_problems(config: Config, paths: RuntimePaths, agent: str) -> list[str]:
    """Explain why this configuration cannot own a local headless workflow."""
    tools = config_plugins(config, paths).tools
    problems = []
    if "workflow" not in resolve_agent_tools(config, agent, tools).tool_names:
        problems.append(f"agent {agent!r} needs the workflow tool grant")
    if not background_script_supervision_supported():
        problems.append("Headless workflows require Linux or macOS process supervision")
    elif (placement := workflow_placement(config, paths)) != "local":
        problems.append(f"Headless workflows require local placement (got {placement})")
    if paths.control_state_root != paths.storage_root / "control_state":
        problems.append("Headless workflows require control state under their own storage (no overrides)")
    return problems


def workflow_arguments(
    source: str | None,
    name: str | None,
    args: Mapping[str, JsonValue] | None,
    max_concurrent: int,
    max_cost_usd: float | None,
    wall_seconds: float | None,
) -> dict[str, Any]:
    """Normalize a headless start and refuse invalid arguments before opening a listener or discovering MCP tools."""
    if (source is None) == (name is None):
        msg = "Give exactly one of source or name."
        raise WorkflowRunStoreError(msg)
    concurrency = validate_max_concurrent(max_concurrent)
    if wall_seconds is not None and (
        isinstance(wall_seconds, bool)
        or not isinstance(wall_seconds, (int, float))
        or not 0 < wall_seconds <= float_info.max
    ):
        msg = "max_wall_seconds must be positive and finite."
        raise WorkflowRunStoreError(msg)
    cost = validate_max_cost_usd(max_cost_usd)
    try:
        script_args = json.loads(json.dumps(dict(args) if args is not None else {}, allow_nan=False))
    except (TypeError, ValueError, RecursionError) as exc:
        msg = "args must be a JSON-serializable object with finite numbers."
        raise WorkflowRunStoreError(msg) from exc
    return {
        "source": source,
        "name": name,
        "args": script_args,
        "max_concurrent": concurrency,
        "max_cost_usd": cost,
    }


def _project_result(run: WorkflowRun, store: WorkflowRunStore) -> HeadlessWorkflowResult:
    nodes = store.nodes(run.run_id, light=True)
    return HeadlessWorkflowResult(
        run.run_id,
        run.state,
        cast("JsonValue", run.result),
        run.error,
        tuple(
            HeadlessWorkflowNode(f"n{n.seq}", n.key, n.kind, n.label, n.name, n.state, n.generation, n.cached)
            for n in nodes
        ),
        HeadlessWorkflowUsage(**run_usage(store, run.run_id)),
    )


def _listen(app: ASGIApp, name: str) -> AbstractAsyncContextManager[int]:
    return serve_listener(
        app,
        name=name,
        host="127.0.0.1",
        port=0,
        log_level="WARNING",
        ws="none",
        access_log=False,
        configure_logging=False,
    )


def _include_agent_cli(app: FastAPI) -> TurnToolRegistry:
    registry = TurnToolRegistry()
    app.include_router(agent_cli_router)
    bind_agent_cli_registry(app, registry)
    return registry


def _cli_reachable(
    config: Config,
    runtime_paths: RuntimePaths,
    identity: ToolExecutionIdentity,
    *,
    include_self: bool = False,
) -> bool:
    delegatees = {
        child
        for name in config.get_agent_delegation_closure(identity.agent_name)
        for child in config.agents[name].delegate_to
    }
    return any(
        not minimal_mode_problems(
            config,
            runtime_paths,
            child,
            replace(identity, agent_name=child),
            require_api_server=False,
        )
        for child in (delegatees | {identity.agent_name} if include_self else delegatees)
    )


@asynccontextmanager
async def agent_cli_scope(
    config: Config,
    paths: RuntimePaths,
    identity: ToolExecutionIdentity,
    *,
    minimal: bool,
) -> AsyncIterator[None]:
    """Serve the CLI only when a standalone headless turn or a reachable child can use it."""
    if not minimal and not _cli_reachable(config, paths, identity):
        with scoped_agent_cli_endpoint(None):
            yield
        return
    app = FastAPI(openapi_url=None, docs_url=None, redoc_url=None)
    registry = _include_agent_cli(app)
    async with _listen(app, "headless_agent_cli") as port:
        try:
            with scoped_agent_cli_endpoint(ScopedAgentCliEndpoint(registry, f"http://127.0.0.1:{port}")):
                yield
        finally:
            registry.close()


@dataclass(slots=True)
class _Owner:
    """Authenticate only this host's root and its current local script attempt."""

    context: DetachedToolRuntime
    store: WorkflowRunStore
    run_id: str | None = None

    def authorize(self, run: WorkflowRun) -> ResumeAccess:
        identity = self.context.execution_identity
        if (
            run.run_id == self.run_id
            and run.execution_identity == serialize_tool_execution_identity(identity)
            and (run.agent_name, run.owner_user_id, run.room_id, run.thread_root_event_id)
            == (identity.agent_name, self.context.requester_id, durable_conversation_scope(identity), None)
        ):
            return self.context
        return "revoked"

    def is_authorized(self, run: ScriptRunRecord, *, config: Config | None = None) -> bool | None:
        if (
            self.run_id is None
            or run.workflow_run_id != self.run_id
            or run.runtime != "process"
            or not run.local_unsafe
            or run.worker_id is not None
            or run.worker_key is not None
            or (config is not None and config != self.context.config)
        ):
            return False
        root = self.store.get_run(self.run_id)
        if self.authorize(root) == "revoked" or (
            run.execution_identity,
            run.agent_name,
            run.owner_user_id,
            run.room_id,
            run.thread_root_event_id,
        ) != (root.execution_identity, root.agent_name, root.owner_user_id, root.room_id, root.thread_root_event_id):
            return False
        # The child may reach the socket before launch has recorded its attempt. Only this owner can retry.
        if root.script_run_id is None and root.state is WorkflowRunState.STARTING:
            return None
        return root.script_run_id == run.run_id

    def resolve(self, run: ScriptRunRecord, *, correlation_id: str) -> DetachedToolRuntime:
        if not self.is_authorized(run):
            msg = "Script attempt does not belong to this headless workflow."
            raise ValueError(msg)
        return replace(self.context, correlation_id=correlation_id)

    def resolve_worker_authority(
        self,
        run: ScriptRunRecord,  # noqa: ARG002 - resolver protocol
        *,
        context: ToolExecutionContext,
    ) -> ScriptRuntimeWorkerAuthority:
        return ScriptRuntimeWorkerAuthority(None, True, context.resolve_worker_target())

    async def request_approval(self, **_request: object) -> ToolApprovalDecision:
        return ToolApprovalDecision(approved=False, reason="Headless workflows cannot request human approval.")

    async def settle_approval(self, origin: BackgroundScriptToolOrigin, *, reason: str) -> None:
        """No approval was created."""

    async def settle_run_approvals(self, run_id: str, *, reason: str) -> None:
        """No approval was created."""

    def job_grant(self, job: BackgroundJob) -> JobGrant:
        # This private journal admits only agent jobs made for the inline root, not detached background tools.
        if (
            self.run_id is not None
            and job.owner == self.context.execution_identity
            and is_workflow_node_job(job)
            and job.adapter["child"].get("workflow_run_id") == self.run_id
        ):
            return "allowed"
        return "denied"


def _deny_background_tool(*_: object) -> None:
    msg = "Headless workflows do not admit generic background jobs."
    raise JobAccessError(msg)


async def _no_retained_cleanup(_job: BackgroundJob) -> None:
    """Leave empty-journal recovery alone; live specs carry their own cancellation cleanup."""


async def _reconcile(engine: WorkflowEngine, owned: WorkflowRun) -> WorkflowRun:
    run_id = owned.run_id
    condition = engine.condition(run_id)
    while True:
        run = engine.store.get_run(run_id)
        if owned.owner != run.owner:
            msg = f"Run {run_id} was resumed by another call."
            raise WorkflowRunStoreError(msg)
        if run.state in TERMINAL_RUN_STATES:
            return run
        if run.script_run_id is not None:
            await engine.scripts.reconcile_durable(run_id=run.script_run_id)
            current = engine.store.get_run(run_id)
            if current.epoch == run.epoch and current.state not in TERMINAL_RUN_STATES:
                await engine.settle(current)
        async with condition:
            if engine.store.get_run(run_id).state not in TERMINAL_RUN_STATES:
                await engine.wait_for_change(condition)


async def _run(engine: WorkflowEngine, run: WorkflowRun, wall_seconds: float | None) -> WorkflowRun:
    deadline = asyncio.timeout(wall_seconds)
    try:
        async with deadline:
            await engine.launch(run.run_id, owner=run.owner, epoch=run.epoch)
            return await _reconcile(engine, run)
    except TimeoutError:
        if not deadline.expired():
            raise
        return await engine.cancel(
            run.run_id,
            owner=run.owner,
            state=WorkflowRunState.INTERRUPTED,
            reason="Headless workflow exceeded max_wall_seconds.",
        )


async def execute_workflow(
    authority: DetachedRequesterContext,
    identity: ToolExecutionIdentity,
    arguments: Mapping[str, Any],
    *,
    workdir: Path | None,
    mcp: MCPServerManager | None,
    headers: Callable[[WorkflowRun | None, WorkflowNode | None], AbstractContextManager[None]],
    wall_seconds: float | None,
) -> HeadlessWorkflowResult:
    """Reserve, launch and settle an inline root, returning its durable report and ledger."""
    paths = authority.runtime_paths
    context = DetachedToolRuntime(authority, identity, config_plugins(authority.config, paths))
    assert paths.control_state_root is not None
    directory = paths.control_state_root / "workflow_runs"
    store = WorkflowRunStore(directory / "workflow_runs.sqlite3")
    stack = AsyncExitStack()
    stack.callback(store.close)
    try:
        owner = _Owner(context, store)
        script_store = ScriptRunStore(paths)
        broker = ScriptToolBroker(store=script_store, runtime_resolver=owner)
        scripts = ScriptRunManager(script_store, broker, ScriptWorkerClient(), None, "")
        engine = WorkflowEngine(store, scripts, broker)
        engine.owner_access = owner.authorize
        engine.owner_limits = workflow_limits
        app = FastAPI(openapi_url=None, docs_url=None, redoc_url=None)
        app.include_router(script_router)
        app.include_router(workflow_router)
        bind_script_tool_broker(app, broker)
        bind_workflow_engine(app, engine)
        registry = (
            _include_agent_cli(app) if _cli_reachable(context.config, paths, identity, include_self=True) else None
        )
        if registry is not None:
            stack.callback(registry.close)
        endpoint: ScopedAgentCliEndpoint | None = None

        @contextmanager
        def bind(run: WorkflowRun | None = None, node: WorkflowNode | None = None) -> Iterator[None]:
            runtime = engine.agents()
            with (
                tool_execution_scope(context),
                tool_workdir(workdir),
                mcp_server_manager_scope(mcp),
                scoped_agent_cli_endpoint(endpoint),
                background_runtime_scope(paths, None if runtime is None else runtime.jobs),
                workflow_peer_engine_scope(engine),
                headers(run, node),
            ):
                yield

        async def bound_app(scope: Scope, receive: Receive, send: Send) -> None:
            with bind():
                await app(scope, receive, send)

        port = await stack.enter_async_context(_listen(bound_app, "headless_workflow_gateway"))
        origin = f"http://127.0.0.1:{port}"
        scripts.gateway_url = f"{origin}/api/script-gateway"
        if registry is not None:
            endpoint = ScopedAgentCliEndpoint(registry, origin)
        run = await reserve_workflow(
            workflow_limits(context, context.agent_name),
            engine,
            context,
            f"inline:{uuid4().hex}",
            arguments,
        )
        owner.run_id = run.run_id
        return await _run_root(stack, owner, engine, run, directory, bind, wall_seconds)
    finally:
        await run_coroutine_until_complete(stack.aclose())


async def _run_root(
    stack: AsyncExitStack,
    owner: _Owner,
    engine: WorkflowEngine,
    run: WorkflowRun,
    directory: Path,
    bind: Callable[[WorkflowRun | None, WorkflowNode | None], AbstractContextManager[None]],
    wall_seconds: float | None,
) -> HeadlessWorkflowResult:
    async def stop() -> None:
        with bind(None, None):
            engine.broker.close_call_admission()
            try:
                await engine.cancel(run.run_id, owner=run.owner, reason="Headless workflow caller stopped.")
            finally:
                await engine.scripts.begin_shutdown()
                await engine.close()
                await drain_script_tool_cleanup(
                    engine.broker,
                    timeout_seconds=engine.scripts.cancellation_grace_seconds,
                )

    try:
        journal = EventJournalStore.open_sqlite(directory / "jobs" / f"{run.run_id}.sqlite3")
        stack.push_async_callback(journal.close)
        job_store = journal.tool_jobs(run.run_id)
        await job_store.take_ownership()
        context = owner.context
        jobs = ToolJobRuntime(
            job_store,
            grant=owner.job_grant,
            authorize_execution=_deny_background_tool,
            cancel=_no_retained_cleanup,
        )
        stack.push_async_callback(jobs.shutdown)
        engine.agents = lambda: AgentRuntime(jobs, context.config, context.runtime_paths, bind)
        engine.broker.open_call_admission()
        with bind(None, None):
            return _project_result(await _run(engine, run, wall_seconds), engine.store)
    finally:
        stack.push_async_callback(stop)
