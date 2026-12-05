"""Invocation-owned adapter for the durable workflow runtime and its loopback capabilities."""

from __future__ import annotations

import asyncio
import json
import os
import re
from contextlib import AsyncExitStack, contextmanager, suppress
from dataclasses import dataclass, replace
from sys import float_info
from time import monotonic
from typing import TYPE_CHECKING, Any, cast
from uuid import uuid4

from fastapi import FastAPI

from mindroom._headless_gateway import cli_reachable, headless_listener, include_agent_cli
from mindroom.agent_cli.session import ScopedAgentCliEndpoint, scoped_agent_cli_endpoint
from mindroom.api.script_gateway import bind_script_tool_broker
from mindroom.api.script_gateway import router as script_router
from mindroom.api.workflow_gateway import bind_workflow_engine
from mindroom.api.workflow_gateway import router as workflow_router
from mindroom.approval.tool_approval import ToolApprovalDecision
from mindroom.background_tasks import run_coroutine_until_complete
from mindroom.custom_tools.workflow_peers import workflow_peer_engine_scope
from mindroom.delegation.lifecycle import bind_child_run, running_child_run
from mindroom.event_journal import EventJournalStore
from mindroom.file_locks import wait_for_exclusive_lock
from mindroom.mcp.toolkit import mcp_server_manager_scope
from mindroom.path_confinement import open_directory_within_root, open_regular_file_at
from mindroom.script_runs.broker import ScriptRuntimeWorkerAuthority, ScriptToolBroker, drain_script_tool_cleanup
from mindroom.script_runs.manager import ScriptRunManager, workflow_placement
from mindroom.script_runs.store import ScriptRunStore
from mindroom.script_runs.worker_client import ScriptWorkerClient
from mindroom.shell.supervisor import background_script_supervision_supported
from mindroom.tool_jobs.instances import background_runtime_scope
from mindroom.tool_jobs.runtime import JobAccessError, ToolJobRuntime, is_workflow_node_job
from mindroom.tool_system.output_files import tool_workdir
from mindroom.tool_system.runtime_context import (
    DetachedToolRuntime,
    tool_execution_scope,
    with_derived_turn_restrictions,
)
from mindroom.workflow_runs.agent_nodes import AgentRuntime
from mindroom.workflow_runs.engine import WorkflowEngine
from mindroom.workflow_runs.limits import run_usage, validate_max_cost_usd
from mindroom.workflow_runs.models import TERMINAL_RUN_STATES, WorkflowRunState
from mindroom.workflow_runs.start import (
    reserve_workflow,
    validate_max_concurrent,
    workflow_limits,
)
from mindroom.workflow_runs.store import (
    SupersededAttemptError,
    WorkflowRunNotFoundError,
    WorkflowRunStore,
    WorkflowRunStoreError,
    matches_detached_owner,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Mapping
    from contextlib import AbstractContextManager
    from pathlib import Path

    from pydantic import JsonValue
    from starlette.types import Receive, Scope, Send

    from mindroom.approval.tool_approval import BackgroundScriptToolOrigin
    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.mcp.manager import MCPServerManager
    from mindroom.script_runs.models import ScriptRunRecord
    from mindroom.tool_jobs.runtime import BackgroundJob, JobGrant
    from mindroom.tool_system.runtime_context import ToolExecutionContext, WorkflowResume
    from mindroom.workflow_runs.engine import ResumeAccess
    from mindroom.workflow_runs.limits import WorkflowLimits
    from mindroom.workflow_runs.models import WorkflowNode, WorkflowNodeState, WorkflowRun

__all__ = [
    "HeadlessWorkflowNode",
    "HeadlessWorkflowResult",
    "HeadlessWorkflowUsage",
    "execute_tool_workflow",
    "execute_workflow",
    "workflow_arguments",
    "workflow_problems",
]


type _NodeScope = Callable[[WorkflowRun | None, WorkflowNode | None], AbstractContextManager[None]]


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


def workflow_problems(config: Config, paths: RuntimePaths) -> list[str]:
    """Explain why this configuration cannot own a local headless workflow."""
    problems = []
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


@dataclass(slots=True)
class _Owner:
    """Authenticate only this host's root and its current local script attempt."""

    context: DetachedToolRuntime
    store: WorkflowRunStore
    run_id: str | None = None

    def authorize(self, run: WorkflowRun) -> ResumeAccess:
        if run.run_id == self.run_id and matches_detached_owner(run, self.context.execution_identity):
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
        context = with_derived_turn_restrictions(self.context, run.turn_restrictions)
        return context if context.correlation_id == correlation_id else replace(context, correlation_id=correlation_id)

    def resolve_worker_authority(
        self,
        run: ScriptRunRecord,  # noqa: ARG002 - resolver protocol
        *,
        context: ToolExecutionContext,
    ) -> ScriptRuntimeWorkerAuthority:
        return ScriptRuntimeWorkerAuthority(None, True, context.worker_target())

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


_ACTIVE_OWNERS: set[str] = set()


@contextmanager
def _owner_lock(directory: int, owner_id: str, *, create: bool = False) -> Iterator[bool]:
    """Hold an invocation's non-inherited lock, or claim a stale owner that predates locks."""
    name = f"{owner_id}.lock"
    try:
        fd = open_regular_file_at(directory, name, os.O_RDWR | (os.O_CREAT | os.O_EXCL if create else 0))
    except FileNotFoundError:
        if create:
            raise
        fd = None
    try:
        if fd is not None and not wait_for_exclusive_lock(fd, timeout_seconds=0):
            yield False
            return
        _ACTIVE_OWNERS.add(owner_id)
        try:
            yield True
        finally:
            _ACTIVE_OWNERS.discard(owner_id)
            if fd is not None:
                with suppress(FileNotFoundError):
                    os.unlink(name, dir_fd=directory)
    finally:
        if fd is not None:
            os.close(fd)


async def _recover_abandoned(engine: WorkflowEngine, locks: int) -> None:
    for run in engine.store.list_runs(include_finished=False):
        owner = run.owner
        if (
            owner is None
            or owner in _ACTIVE_OWNERS
            or not run.room_id.startswith("headless:")
            or not re.fullmatch(r"inline:[0-9a-f]{32}", owner)
        ):
            continue
        with _owner_lock(locks, owner) as acquired:
            if not acquired:
                continue
            # This terminates an attempt on our supervisor; a dead caller's own supervisor reaps its children.
            with suppress(SupersededAttemptError, WorkflowRunNotFoundError):
                await run_coroutine_until_complete(
                    engine.cancel(
                        run.run_id,
                        owner=owner,
                        state=WorkflowRunState.INTERRUPTED,
                        reason="Headless workflow caller exited unexpectedly.",
                    ),
                )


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


async def _run(engine: WorkflowEngine, run: WorkflowRun, wall_deadline: float | None) -> WorkflowRun:
    remaining = None if wall_deadline is None else wall_deadline - monotonic()
    if remaining is None or remaining > 0:
        deadline = asyncio.timeout(remaining)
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
    context: DetachedToolRuntime,
    arguments: Mapping[str, Any],
    *,
    workdir: Path | None,
    mcp: MCPServerManager | None,
    headers: _NodeScope,
    wall_deadline: float | None = None,
    limits: WorkflowLimits | None = None,
    resume: WorkflowResume | None = None,
) -> HeadlessWorkflowResult:
    """Reserve or reopen an inline root, then launch, settle and return its durable report and ledger."""
    authority, identity, paths = context.authority, context.execution_identity, context.runtime_paths
    # The initiating turn can own a workflow, but neither its script nor its nodes acquire that capability.
    context = replace(context, authority=replace(authority, workflow_host=None))
    context = with_derived_turn_restrictions(context, None)
    limits = limits or workflow_limits(context, context.agent_name)
    assert paths.control_state_root is not None
    directory = paths.control_state_root / "workflow_runs"
    store = WorkflowRunStore(directory / "workflow_runs.sqlite3")
    stack = AsyncExitStack()
    stack.callback(store.close)
    try:
        owner = _Owner(context, store)
        if resume is not None:
            previous = store.get_run(str(arguments["run_id"]))
            if not matches_detached_owner(previous, identity):
                raise WorkflowRunNotFoundError(previous.run_id)
            if previous.state not in TERMINAL_RUN_STATES:
                msg = f"Run {previous.run_id} is still running in its original call."
                raise WorkflowRunStoreError(msg)
            owner.run_id = previous.run_id
        script_store = ScriptRunStore(paths)
        broker = ScriptToolBroker(store=script_store, runtime_resolver=owner)
        scripts = ScriptRunManager(script_store, broker, ScriptWorkerClient(), None, "")
        engine = WorkflowEngine(store, scripts, broker)
        engine.owner_access = owner.authorize
        engine.owner_limits = lambda _context, _agent: limits
        locks = stack.enter_context(open_directory_within_root(directory, "locks", create=True, mode=0o700))
        owner_id = f"inline:{uuid4().hex}"
        if not stack.enter_context(_owner_lock(locks, owner_id, create=True)):
            msg = "Could not acquire the new headless workflow owner's lock."
            raise WorkflowRunStoreError(msg)
        await _recover_abandoned(engine, locks)
        bind = await _open_gateway(stack, engine, context, workdir=workdir, mcp=mcp, headers=headers)
        if resume is None:
            run = await reserve_workflow(limits, engine, context, owner_id, arguments)
            owner.run_id = run.run_id
        else:
            try:
                run = await resume(engine, context, owner_id)
            except asyncio.CancelledError:
                # Reopen drains its database write before unwinding. The call may have taken the run but not launched it.
                assert owner.run_id is not None
                if store.get_run(owner.run_id).owner == owner_id:
                    await run_coroutine_until_complete(
                        engine.cancel(owner.run_id, owner=owner_id, reason="Headless workflow caller stopped."),
                    )
                raise
        return await _run_root(stack, owner, engine, run, directory, bind, wall_deadline)
    finally:
        await run_coroutine_until_complete(stack.aclose())


async def _open_gateway(
    stack: AsyncExitStack,
    engine: WorkflowEngine,
    context: DetachedToolRuntime,
    *,
    workdir: Path | None,
    mcp: MCPServerManager | None,
    headers: _NodeScope,
) -> _NodeScope:
    paths, identity = context.runtime_paths, context.execution_identity
    initiating_child = running_child_run()
    app = FastAPI(openapi_url=None, docs_url=None, redoc_url=None)
    app.include_router(script_router)
    app.include_router(workflow_router)
    bind_script_tool_broker(app, engine.broker)
    bind_workflow_engine(app, engine)
    registry = (
        include_agent_cli(app)
        if cli_reachable(context.config, paths, identity, include_self=True, tools=context.plugins.tools)
        else None
    )
    if registry is not None:
        stack.callback(registry.close)
    endpoint: ScopedAgentCliEndpoint | None = None

    @contextmanager
    def bind(run: WorkflowRun | None = None, node: WorkflowNode | None = None) -> Iterator[None]:
        runtime = engine.agents()
        with (
            bind_child_run(initiating_child),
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

    port = await stack.enter_async_context(headless_listener(bound_app, "headless_workflow_gateway"))
    origin = f"http://127.0.0.1:{port}"
    engine.scripts.gateway_url = f"{origin}/api/script-gateway"
    if registry is not None:
        endpoint = ScopedAgentCliEndpoint(registry, origin)
    return bind


async def execute_tool_workflow(
    context: DetachedToolRuntime,
    arguments: Mapping[str, Any],
    limits: WorkflowLimits,
    resume: WorkflowResume | None,
    *,
    workdir: Path | None,
    mcp: MCPServerManager | None,
    headers: _NodeScope,
) -> str:
    """Return the ended run's handle and report to its awaiting tool call."""
    result = await execute_workflow(
        context,
        arguments,
        workdir=workdir,
        mcp=mcp,
        headers=headers,
        limits=limits,
        resume=resume,
    )
    outcome = {"report": result.result} if result.state is WorkflowRunState.COMPLETED else {"error": result.error}
    return json.dumps({"run_id": result.run_id, "status": result.state.value, **outcome}, ensure_ascii=False)


async def _run_root(
    stack: AsyncExitStack,
    owner: _Owner,
    engine: WorkflowEngine,
    run: WorkflowRun,
    directory: Path,
    bind: _NodeScope,
    wall_deadline: float | None,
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
            return _project_result(await _run(engine, run, wall_deadline), engine.store)
    finally:
        stack.push_async_callback(stop)
