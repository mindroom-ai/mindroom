"""Invocation-owned adapter for the durable workflow runtime and its loopback capabilities."""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import re
import sys
from contextlib import AsyncExitStack, asynccontextmanager, contextmanager, suppress
from dataclasses import dataclass, replace
from functools import partial
from time import monotonic
from typing import TYPE_CHECKING, Any, Literal, cast
from uuid import uuid4

from fastapi import FastAPI

from mindroom.agent_cli.session import ScopedAgentCliEndpoint, scoped_agent_cli_endpoint
from mindroom.api.script_gateway import bind_script_tool_broker
from mindroom.api.script_gateway import router as script_router
from mindroom.api.workflow_gateway import bind_workflow_engine
from mindroom.api.workflow_gateway import router as workflow_router
from mindroom.approval.tool_approval import ToolApprovalDecision
from mindroom.background_tasks import (
    run_blocking_or_compensate,
    run_blocking_until_complete,
    run_coroutine_until_complete,
)
from mindroom.budgets.run_budget import binding_budget_facts, current_wall_time_budget, wall_time_budget_scope
from mindroom.delegation.lifecycle import bind_child_run, budget_for_child_admission, running_child_run
from mindroom.event_journal.store import EventJournalStore
from mindroom.failure_text import failure_text
from mindroom.file_locks import wait_for_exclusive_lock
from mindroom.headless_runtime.gateway import cli_reachable, headless_listener, include_agent_cli
from mindroom.mcp.toolkit import mcp_server_manager_scope
from mindroom.path_confinement import (
    open_directory_within_root,
    open_durable_directory_within_root,
    open_regular_file_at,
)
from mindroom.script_runs.broker import ScriptRuntimeWorkerAuthority, ScriptToolBroker, drain_script_tool_cleanup
from mindroom.script_runs.manager import ScriptRunManager, workflow_placement
from mindroom.script_runs.store import ScriptRunStore
from mindroom.script_runs.worker_client import ScriptWorkerClient
from mindroom.shell.supervisor import background_script_supervision_supported
from mindroom.tool_jobs.execution_authority import without_tool_call_authority
from mindroom.tool_jobs.instances import background_runtime_scope
from mindroom.tool_jobs.results import ToolResultPayload, encode_result_payload
from mindroom.tool_jobs.runtime import (
    DETACHED_WORKFLOW_ADMISSION,
    BackgroundOutcome,
    JobAccessError,
    JobSpec,
    ToolJobRuntime,
    is_workflow_node_job,
    no_retained_cleanup,
)
from mindroom.tool_system.output_files import tool_workdir
from mindroom.tool_system.runtime_context import (
    DetachedToolRuntime,
    tool_execution_scope,
    with_derived_turn_restrictions,
)
from mindroom.tool_system.tool_function import ToolOutcome
from mindroom.tool_system.tool_hooks import check_external_tool_result, given_secret_masker
from mindroom.workflow_runs.agent_nodes import AgentRuntime
from mindroom.workflow_runs.engine import WorkflowEngine
from mindroom.workflow_runs.limits import (
    receive_workflow_attempt_cost,
    received_workflow_budget_stop,
    workflow_delivery,
)
from mindroom.workflow_runs.models import TERMINAL_RUN_STATES, WorkflowRunState
from mindroom.workflow_runs.peer_delivery import workflow_peer_engine_scope
from mindroom.workflow_runs.start import masked_failure_error, reserve_workflow, start_workflow_hooks, workflow_limits
from mindroom.workflow_runs.store import (
    SupersededAttemptError,
    WorkflowRunNotFoundError,
    WorkflowRunStoreError,
    matches_detached_owner,
    open_workflow_run_store,
)

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable, Iterable, Iterator, Mapping, Sequence
    from contextlib import AbstractContextManager
    from pathlib import Path

    from starlette.types import Receive, Scope, Send

    from mindroom.approval.tool_approval import BackgroundScriptToolOrigin
    from mindroom.budgets.run_budget import BudgetStatus
    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.mcp.manager import MCPServerManager
    from mindroom.script_runs.models import ScriptRunRecord
    from mindroom.tool_jobs.runtime import BackgroundJob, JobGrant
    from mindroom.tool_system.runtime_context import ToolExecutionContext, WorkflowResume
    from mindroom.workflow_runs.engine import ResumeAccess
    from mindroom.workflow_runs.limits import WorkflowLimits
    from mindroom.workflow_runs.models import WorkflowNode, WorkflowRun
    from mindroom.workflow_runs.store import WorkflowRunStore

__all__ = [
    "execute_tool_workflow",
    "execute_workflow",
    "prepare_workflow_job",
    "recover_tool_workflows",
    "workflow_problems",
]


type _NodeScope = Callable[[WorkflowRun | None, WorkflowNode | None], AbstractContextManager[None]]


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


_ACTIVE_OWNERS: set[str] = set()


@contextmanager
def _owner_lock(
    directory: int,
    owner_id: str,
    *,
    create: bool = False,
    allow_missing: bool = True,
    keep_on_error: Callable[[], bool] | None = None,
) -> Iterator[bool]:
    """Hold an invocation's non-inherited lock, or claim a stale owner that predates locks."""
    name = f"{owner_id}.lock"
    try:
        fd = open_regular_file_at(directory, name, os.O_RDWR | (os.O_CREAT | os.O_EXCL if create else 0))
    except FileNotFoundError:
        if create:
            raise
        if not allow_missing:
            yield False
            return
        fd = None
    try:
        if fd is not None and not wait_for_exclusive_lock(fd, timeout_seconds=0):
            yield False
            return
        _ACTIVE_OWNERS.add(owner_id)
        completed = False
        try:
            if fd is not None and create and not allow_missing:
                # PostgreSQL recovery needs this filename even after a host crash.
                os.fsync(fd)
                os.fsync(directory)
            yield True
            completed = True
        finally:
            _ACTIVE_OWNERS.discard(owner_id)
            # Keep PG evidence after a failed recovery or an admission that reached commit.
            remove = completed or allow_missing or (create and not (keep_on_error and keep_on_error()))
            if fd is not None and remove:
                with suppress(FileNotFoundError):
                    os.unlink(name, dir_fd=directory)
    finally:
        if fd is not None:
            os.close(fd)


@contextmanager
def _admission_lock(directory: int, owner_id: str, store: WorkflowRunStore) -> Iterator[None]:
    may_have_committed = False

    def reaching_commit() -> None:
        nonlocal may_have_committed
        may_have_committed = True

    with _owner_lock(
        directory,
        owner_id,
        create=True,
        allow_missing=not store.is_postgres,
        keep_on_error=lambda: may_have_committed,
    ) as acquired:
        if not acquired:
            msg = "Could not acquire the new headless workflow owner's lock."
            raise WorkflowRunStoreError(msg)
        store.before_admission_commit = reaching_commit
        try:
            yield
        finally:
            store.before_admission_commit = None


async def _recover_abandoned(engine: WorkflowEngine, locks: int, runs: Iterable[WorkflowRun]) -> None:
    for run in runs:
        owner = run.owner
        if (
            run.state in TERMINAL_RUN_STATES
            or owner is None
            or owner in _ACTIVE_OWNERS
            or not run.room_id.startswith("headless:")
            or not re.fullmatch(r"inline:[0-9a-f]{32}", owner)
        ):
            continue
        with (
            suppress(SupersededAttemptError, WorkflowRunNotFoundError),
            _owner_lock(locks, owner, allow_missing=not engine.store.is_postgres) as acquired,
        ):
            if acquired:
                # A dead caller's own supervisor reaps its children.
                await run_coroutine_until_complete(
                    engine.cancel(
                        run.run_id,
                        owner=owner,
                        state=WorkflowRunState.INTERRUPTED,
                        reason="Headless workflow caller exited unexpectedly.",
                    ),
                )


def _new_engine(owner: _Owner) -> WorkflowEngine:
    scripts = ScriptRunStore(owner.context.runtime_paths)
    broker = ScriptToolBroker(store=scripts, runtime_resolver=owner)
    return WorkflowEngine(
        owner.store,
        ScriptRunManager(scripts, broker, ScriptWorkerClient(), None, ""),
        broker,
        runtime_paths=owner.context.runtime_paths,
    )


@contextmanager
def _local_locks(paths: RuntimePaths, *, durable: bool = False) -> Iterator[int]:
    root = paths.control_state_root
    assert root is not None
    root.mkdir(parents=True, exist_ok=True)
    # Also persist the control-root entry when admitting a PostgreSQL run on a fresh volume.
    directory = (
        open_durable_directory_within_root(root.parent, f"{root.name}/workflow_runs/locks", mode=0o700)
        if durable
        else open_directory_within_root(root, "workflow_runs/locks", create=True, mode=0o700)
    )
    with directory as locks:
        yield locks


async def recover_tool_workflows(
    context: DetachedToolRuntime,
    store: WorkflowRunStore,
    runs: Sequence[WorkflowRun],
) -> list[WorkflowRun]:
    """Settle abandoned runs of this caller without opening a gateway or accepting any script calls."""
    owned = [run for run in runs if matches_detached_owner(run, context.execution_identity)]
    active = [run for run in owned if run.state not in TERMINAL_RUN_STATES]
    if not active:
        return owned
    with _local_locks(context.runtime_paths) as locks:
        engine = _new_engine(_Owner(context, store))
        try:
            await _recover_abandoned(engine, locks, active)
        finally:
            await run_coroutine_until_complete(engine.close())
    return await run_blocking_until_complete(
        lambda: [store.get_run(run.run_id) if run.state not in TERMINAL_RUN_STATES else run for run in owned],
    )


async def _reconcile(engine: WorkflowEngine, owned: WorkflowRun) -> WorkflowRun:
    run_id = owned.run_id
    condition = engine.condition(run_id)
    while True:
        run = await run_blocking_until_complete(engine.store.get_run, run_id)
        if owned.owner != run.owner:
            msg = f"Run {run_id} was resumed by another call."
            raise WorkflowRunStoreError(msg)
        if run.state in TERMINAL_RUN_STATES:
            return run
        if run.script_run_id is not None:
            await engine.scripts.reconcile_durable(run_id=run.script_run_id)
            current = await run_blocking_until_complete(engine.store.get_run, run_id)
            if current.epoch == run.epoch and current.state not in TERMINAL_RUN_STATES:
                await engine.settle(current)
        async with condition:
            current = await run_blocking_until_complete(engine.store.get_run, run_id)
            if current.state not in TERMINAL_RUN_STATES:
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


@dataclass(frozen=True, slots=True)
class _JobReporting:
    bind: Callable[[WorkflowRun, int], Awaitable[None]]
    publish: Callable[[int], Awaitable[None]]
    on_cancelled: Callable[[WorkflowRunStore, WorkflowRun], Awaitable[object]]


@asynccontextmanager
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
    standalone: bool = False,
    job_reporting: _JobReporting | None = None,
) -> AsyncIterator[tuple[WorkflowRun, WorkflowRunStore]]:
    """Reserve or reopen an inline root, then launch, settle and yield it while the store is still open."""
    authority, identity, paths = context.authority, context.execution_identity, context.runtime_paths
    # The initiating turn can own a workflow, but neither its script nor its nodes acquire that capability.
    context = replace(context, authority=replace(authority, workflow_host=None, job_host=None))
    context = with_derived_turn_restrictions(context, None)
    limits = limits or workflow_limits(context, context.agent_name)
    store = await run_blocking_or_compensate(
        partial(open_workflow_run_store, paths, config=context.config),
        lambda opened: opened.close(),
    )
    stack = AsyncExitStack()
    stack.push_async_callback(asyncio.to_thread, store.close)
    settled = False
    try:
        owner = _Owner(context, store)
        if resume is not None:
            previous = await run_blocking_until_complete(store.get_run, str(arguments["run_id"]))
            if not matches_detached_owner(previous, identity):
                raise WorkflowRunNotFoundError(previous.run_id)
            owner.run_id = previous.run_id
        engine = _new_engine(owner)
        engine.owner_access = owner.authorize
        engine.owner_limits = lambda _context, _agent: limits
        locks = stack.enter_context(_local_locks(paths, durable=store.is_postgres))
        # Standalone calls sweep storage. For tool calls, the quota spans this agent and requester's conversations.
        list_active = partial(
            store.list_runs,
            agent_name=None if standalone else identity.agent_name,
            owner_user_id=None if standalone else identity.requester_id,
            include_finished=False,
        )
        active = await run_blocking_until_complete(list_active)
        await _recover_abandoned(engine, locks, active)
        if owner.run_id is not None:
            previous = await run_blocking_until_complete(store.get_run, owner.run_id)
            if previous.state not in TERMINAL_RUN_STATES:
                msg = f"Run {owner.run_id} is still running in its original call."
                raise WorkflowRunStoreError(msg)
        owner_id = f"inline:{uuid4().hex}"
        stack.enter_context(_admission_lock(locks, owner_id, store))
        bind = await _open_gateway(stack, engine, context, workdir=workdir, mcp=mcp, headers=headers)
        if resume is None:
            run = await reserve_workflow(limits, engine, context, owner_id, arguments, standalone=standalone)
            owner.run_id = run.run_id
        else:
            try:
                run = await resume(engine, context, owner_id)
            except asyncio.CancelledError:
                # Reopen drains its database write before unwinding. The call may have taken the run but not launched it.
                assert owner.run_id is not None
                previous = await run_blocking_until_complete(store.get_run, owner.run_id)
                if previous.owner == owner_id:
                    await run_coroutine_until_complete(
                        engine.cancel(owner.run_id, owner=owner_id, reason="Headless workflow caller stopped."),
                    )
                raise
        run = await _run_root(stack, owner, engine, run, bind, wall_deadline, job_reporting)
        settled = True
        yield run, store
    finally:
        # Pass admission/execution failures to the owner lock, not errors from the caller consuming a settled run.
        await run_coroutine_until_complete(stack.aclose() if settled else stack.__aexit__(*sys.exc_info()))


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
    wall_budget = current_wall_time_budget()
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
            without_tool_call_authority(),
            bind_child_run(initiating_child),
            wall_time_budget_scope(wall_budget),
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
    async with execute_workflow(
        context,
        arguments,
        workdir=workdir,
        mcp=mcp,
        headers=headers,
        limits=limits,
        resume=resume,
    ) as (run, store):
        await receive_workflow_attempt_cost(store, run, nested=False)
        stop = received_workflow_budget_stop(context.config, run.budget_stop)
        return await run_blocking_until_complete(partial(workflow_delivery, store, run, stop=stop))


def _failed_workflow_outcome(text: str) -> BackgroundOutcome:
    payload = ToolResultPayload(value=text, project_workflow_budget_stop=False)
    return BackgroundOutcome("failed", text, encode_result_payload(payload))


@dataclass(slots=True)
class _DetachedWorkflowDelivery:
    context: DetachedToolRuntime
    arguments: Mapping[str, Any]
    terminal: tuple[WorkflowRun, str, BudgetStatus | None] | None = None
    outcome: BackgroundOutcome | None = None
    check_started: bool = False

    async def record(self, store: WorkflowRunStore, run: WorkflowRun) -> tuple[str, BudgetStatus | None]:
        await receive_workflow_attempt_cost(store, run, nested=False)
        raw_stop = None if run.budget_stop is None else binding_budget_facts(run.budget_stop)
        text = await run_blocking_until_complete(partial(workflow_delivery, store, run, stop=raw_stop))
        if run.state in TERMINAL_RUN_STATES:
            self.terminal = run, text, raw_stop
        return text, raw_stop

    async def checked(self, run: WorkflowRun, text: str, raw_stop: BudgetStatus | None) -> BackgroundOutcome:
        if self.outcome is not None:
            return self.outcome
        self.check_started = True
        context = self.context
        # An external interrupt can start the drain outside the originating send's hook context.
        with tool_execution_scope(context):
            checked, hooks_ran = await check_external_tool_result(
                execution_identity=context.execution_identity,
                config=context.config,
                runtime_paths=context.runtime_paths,
                tool_name="workflow_write",
                arguments=dict(self.arguments),
                result=text,
                correlation_id=context.correlation_id,
            )
        status = cast('Literal["completed", "failed", "cancelled", "interrupted"]', run.state.value)
        text = checked.content if isinstance(checked, ToolOutcome) else checked
        if isinstance(checked, ToolOutcome) and checked.is_error:
            status = "failed"
        project_workflow_budget_stop = raw_stop is not None and not hooks_ran and isinstance(checked, str)
        payload = ToolResultPayload(value=text, project_workflow_budget_stop=project_workflow_budget_stop)
        self.outcome = BackgroundOutcome(status, text, encode_result_payload(payload))
        return self.outcome

    async def cancelled(self, job: BackgroundJob) -> BackgroundOutcome | None:
        if self.outcome is not None:
            return self.outcome
        if self.check_started:
            return None  # A cancelled check cannot authorize a retry on the raw report.
        if self.terminal is None or job.adapter.get("workflow") != self.terminal[0].run_id:
            return None
        try:
            return await self.checked(*self.terminal)
        except Exception as error:
            mask = await given_secret_masker(self.context.execution_identity, self.context.runtime_paths)
            return _failed_workflow_outcome(mask(failure_text(error)))


def prepare_workflow_job(
    context: DetachedToolRuntime,
    arguments: Mapping[str, Any],
    limits: WorkflowLimits,
    resume: WorkflowResume | None,
    job_id: str,
    runtime: ToolJobRuntime,
    *,
    workdir: Path | None,
    mcp: MCPServerManager | None,
    headers: _NodeScope,
) -> JobSpec:
    """Describe the exact call without reserving a run or opening any execution resources."""
    fingerprint = hashlib.sha256(json.dumps(dict(arguments), sort_keys=True).encode()).hexdigest()
    delivery = _DetachedWorkflowDelivery(context, arguments)

    async def admitted(mask: Callable[[str], str], run: WorkflowRun, baseline: int) -> None:
        title = arguments.get("title") if resume is None else None
        display_title = mask(title) if isinstance(title, str) else None
        await runtime.bind_workflow_run(job_id, run.run_id, run.owner, display_title, progress_revision=baseline)

    async def operation() -> BackgroundOutcome:
        mask = await given_secret_masker(context.execution_identity, context.runtime_paths)
        try:
            return await execute(mask)
        except Exception as error:
            return _failed_workflow_outcome(mask(failure_text(error)))

    async def execute(mask: Callable[[str], str]) -> BackgroundOutcome:
        budget, remaining, scope_key = budget_for_child_admission(context.config)
        if budget is not None and remaining <= 0:
            raise WorkflowRunStoreError(budget.child_refusal(scope_key))
        after = await start_workflow_hooks(context, dict(arguments), mask_failure=mask)
        reporting = _JobReporting(
            partial(admitted, mask),
            partial(runtime.publish_progress_revision, job_id),
            delivery.record,
        )
        try:
            async with execute_workflow(
                context,
                arguments,
                workdir=workdir,
                mcp=mcp,
                headers=headers,
                limits=limits,
                resume=resume,
                job_reporting=reporting,
            ) as (run, store):
                text, raw_stop = await delivery.record(store, run)
            outcome = await delivery.checked(run, text, raw_stop)
        except asyncio.CancelledError:
            await after(error=asyncio.CancelledError())
            raise
        except Exception as error:
            text, report = masked_failure_error(error, mask)
            await after(error=report)
            return _failed_workflow_outcome(text)
        await after(result=outcome.result)
        return outcome

    def handle(job: BackgroundJob) -> str:
        return json.dumps(
            {
                "job_id": job.job_id,
                **({"run_id": run_id} if (run_id := job.adapter.get("workflow")) is not None else {}),
                "status": job.status,
                "progress_revision": job.progress_revision,
                "lifetime": "turn",
                "note": "Active jobs are cancelled and drained when this send ends; wait or collect before answering.",
            },
        )

    return JobSpec(
        tool_name="workflow",
        kind="workflow",
        toolkit_name="workflow",
        adapter={DETACHED_WORKFLOW_ADMISSION: fingerprint},
        operation=operation,
        cancel=delivery.cancelled,
        handle=handle,
    )


async def _run_root(  # noqa: PLR0915 - Keep root launch and owner-bound teardown together.
    stack: AsyncExitStack,
    owner: _Owner,
    engine: WorkflowEngine,
    run: WorkflowRun,
    bind: _NodeScope,
    wall_deadline: float | None,
    job_reporting: _JobReporting | None,
) -> WorkflowRun:
    ran = False

    async def stop() -> None:
        with bind(None, None):
            engine.broker.close_call_admission()
            reason = "Headless workflow caller stopped."
            try:
                ended = await engine.cancel(run.run_id, owner=run.owner, reason=reason)
            except Exception:
                # The workflow store may be down, but this engine still knows its local attempts.
                with suppress(Exception):
                    await engine.scripts.begin_shutdown()
                for script_run_id in tuple(engine.launched):
                    with suppress(Exception):
                        await engine.scripts.revoke(script_run_id, reason=reason)
                    with suppress(Exception):
                        await engine.scripts.reconcile_durable(run_id=script_run_id)
                raise
            else:
                if not ran and job_reporting is not None and ended.owner == run.owner:
                    if ended.state in TERMINAL_RUN_STATES:
                        await job_reporting.on_cancelled(engine.store, ended)
                    else:
                        await receive_workflow_attempt_cost(engine.store, ended, nested=False)
            finally:
                try:
                    await engine.scripts.begin_shutdown()
                finally:
                    try:
                        await engine.close()
                    finally:
                        await drain_script_tool_cleanup(
                            engine.broker,
                            timeout_seconds=engine.scripts.cancellation_grace_seconds,
                        )

    try:
        if job_reporting is not None:
            baseline = await run_blocking_until_complete(engine.store.settlement_revision, run.run_id)
            await job_reporting.bind(run, baseline)
            settlements = engine.publish_settlements(run.run_id, job_reporting.publish, revision=baseline)
            await stack.enter_async_context(settlements)
        journal = EventJournalStore.open_sqlite(engine.store.directory / "jobs" / f"{run.run_id}.sqlite3")
        stack.push_async_callback(journal.close)
        job_store = journal.tool_jobs(run.run_id)
        await job_store.take_ownership()
        context = owner.context
        jobs = ToolJobRuntime(
            job_store,
            grant=owner.job_grant,
            authorize_execution=_deny_background_tool,
            cancel=no_retained_cleanup,
        )
        stack.push_async_callback(jobs.shutdown)
        engine.agents = lambda: AgentRuntime(jobs, context.config, context.runtime_paths, bind)
        engine.broker.open_call_admission()
        with bind(None, None):
            ended = await _run(engine, run, wall_deadline)
        ran = True
        return ended
    finally:
        stack.push_async_callback(stop)
