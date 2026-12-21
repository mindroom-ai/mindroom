"""Tests for the `workflow` toolkit: the run's job, its admission, the inline path, ownership and cancellation.

Level: engine harness (`WorkflowStack`): the real stores, broker, engine and job runtime; the test plays the script.
"""

from __future__ import annotations

import ast
import asyncio
import json
import sqlite3
import textwrap
import threading
from copy import deepcopy
from dataclasses import asdict, replace
from datetime import UTC, datetime, timedelta
from functools import partial
from hashlib import sha256
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Literal
from unittest.mock import AsyncMock, MagicMock

import pytest
import pytest_asyncio

from mindroom.agent_reply_membership import AgentReplyMembershipIndex
from mindroom.agents import _apply_tool_approval_capability
from mindroom.cancellation import request_task_cancel
from mindroom.config.agent import AgentConfig
from mindroom.config.main import Config
from mindroom.config.models import BackgroundToolJobsConfig, DefaultsConfig, ModelConfig, ModelPricing, ModelPricingTier
from mindroom.constants import resolve_runtime_paths
from mindroom.custom_tools.workflow import WorkflowTools
from mindroom.delegation import lifecycle
from mindroom.delegation.state import SubagentPersona
from mindroom.hooks.decorators import hook
from mindroom.hooks.registry import HookRegistry
from mindroom.hooks.types import EVENT_TOOL_AFTER_CALL, EVENT_TOOL_BEFORE_CALL, EVENT_TOOL_ENVIRONMENT
from mindroom.llm.runs import RunStatus, run_tool_executions
from mindroom.orchestration.tool_job_runtime import ToolJobRuntimeCoordinator
from mindroom.script_runs import manager as manager_module
from mindroom.script_runs.manager import ScriptRunManager, ScriptRunManagerError
from mindroom.script_runs.models import ScriptRunState
from mindroom.script_runs.wire import WorkerScriptStatus
from mindroom.script_runs.worker_client import ScriptWorkerClient
from mindroom.tool_jobs import execution as job_execution
from mindroom.tool_jobs import runtime as job_runtime_module
from mindroom.tool_jobs.control import job_stopped_by_shutdown
from mindroom.tool_jobs.execution import assembled_job_tools
from mindroom.tool_jobs.follow_ups import follow_up_turn_restrictions
from mindroom.tool_jobs.publication import _job_state
from mindroom.tool_jobs.resources import execution_resources
from mindroom.tool_jobs.runtime import BackgroundJob, call_job_id, legacy_call_job_id
from mindroom.tool_system.metadata import get_tool_by_name
from mindroom.tool_system.output_files import ToolOutputFilePolicy, with_output_files
from mindroom.tool_system.runtime_context import tool_runtime_context
from mindroom.tool_system.tool_function import ToolGate
from mindroom.tool_system.toolkits import adapt_toolkit, toolkit_function_names
from mindroom.turn_restrictions import AUTOMATION_WRITE_CAPABILITY, SLACK_WRITE_CAPABILITY, TurnRestrictions
from mindroom.workflow_runs import store as store_module
from mindroom.workflow_runs.limits import WorkflowLimits, ceiling, duration_seconds
from mindroom.workflow_runs.models import WorkflowNode, WorkflowNodeState, WorkflowRunState
from mindroom.workflow_runs.peers import all_messages
from mindroom.workflow_runs.start import reserve_workflow
from tests.access_schema_support import with_responder_access
from tests.agent_tool_helpers import toolkit_offers
from tests.fakes.scripted_model import ScriptedModel, answer, calls, tool_call
from tests.support.common import SETTLE_TIMEOUT_SECONDS
from tests.test_tool_hooks import _plugin
from tests.tool_job_helpers import (
    intercept_job_saves,
    job_actor,
    resume_job_turn,
    run_job_turn,
    tool_job_journal,
    wait_for_status,
)
from tests.workflow_helpers import (
    CallFailed,
    NodeFailed,
    WorkflowStack,
    owner_context,
    set_run,
    tool_args,
    workflow_stack,
)

if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from pathlib import Path

    from mindroom.hooks.context import ToolAfterCallContext, ToolBeforeCallContext, ToolEnvironmentContext
    from mindroom.tool_jobs.execution import JobActor
    from mindroom.tool_system.runtime_context import ToolRuntimeContext
    from mindroom.workflow_runs.models import WorkflowRun

SCRIPT = "def main(args):\n    return 'counted'\n"
_UNKNOWN = "No workflow run {} in your runs."
_ROOM_HANDLE_KEYS = {"job_id", "run_id", "status", "title", "progress_revision"}


@pytest.fixture(autouse=True)
def _scripts_can_run_here(monkeypatch: pytest.MonkeyPatch) -> None:
    """Let the placement check pass on every platform; the stack starts no process."""
    monkeypatch.setattr(manager_module, "background_script_supervision_supported", lambda: True)


@pytest_asyncio.fixture
async def stack(tmp_path: Path) -> AsyncIterator[WorkflowStack]:
    """The engine harness with the `workflow` toolkit for its owner and the real job runtime."""
    with workflow_stack(tmp_path, extra_tools=("workflow",)) as stack:
        await stack.open_jobs()
        yield stack
        await stack.close()


def _other_requester(stack: WorkflowStack) -> ToolRuntimeContext:
    return replace(stack.context, requester_id="@bob:example.test")


async def _started(stack: WorkflowStack, **arguments: object) -> dict[str, str]:
    """Start a run as its job and return the handle, once its first attempt runs."""
    handle = json.loads(await stack.call("workflow_write", action="start", source=SCRIPT, **arguments))
    stack.run_id = handle["run_id"]
    await stack.until(lambda: stack.store.get_run(stack.run_id).state is WorkflowRunState.RUNNING)
    return handle


async def _inline(stack: WorkflowStack, runs: int = 1, **options: object) -> asyncio.Task[str]:
    """Start a run as a delegated child's call, which waits for it; return the waiting call once the run runs."""
    call = asyncio.create_task(stack.call("workflow_write", action="start", depth=1, source=SCRIPT, **options))
    await stack.until(
        lambda: [run.state for run in stack.store.list_runs()].count(WorkflowRunState.RUNNING) == runs,
    )
    return call


async def _waits_for_admission(stack: WorkflowStack) -> None:
    """Wait until a start has written its intent and waits for the job runtime, whose lock the test holds."""
    await stack.until(lambda: stack.store.list_runs() and stack.jobs._lock._waiters)


def _job_id(stack: WorkflowStack, call_id: str) -> str:
    """Return the ID of the job a managed call of the stack's owner with *call_id* runs as."""
    return call_job_id(stack.context.execution_identity, "run", call_id)


async def _refused(stack: WorkflowStack, name: str, /, **options: object) -> str:
    """Return the sentence a refused call fails with."""
    with pytest.raises(CallFailed) as refusal:
        await stack.call(name, **options)
    return str(refusal.value)


async def _ended_job(stack: WorkflowStack, job_id: str) -> BackgroundJob:
    owner = stack.context.execution_identity
    async with asyncio.timeout(SETTLE_TIMEOUT_SECONDS):
        return (await stack.jobs.wait(job_id, owner=owner, depth=0)).job


async def _inline_report(call: asyncio.Task[str]) -> str:
    return json.loads(await asyncio.wait_for(call, SETTLE_TIMEOUT_SECONDS))["report"]


@pytest.mark.asyncio
async def test_start_returns_a_handle_and_its_job_delivers_the_whole_report(stack: WorkflowStack) -> None:
    """The call returns at once with the run's ID, and the job ends with the report in full, not a summary."""
    handle = await _started(stack, title="Count things")

    assert handle.keys() == _ROOM_HANDLE_KEYS
    assert handle["run_id"].startswith("wf-")
    assert (handle["status"], handle["title"]) == ("running", "Count things")
    await stack.finish_attempt(result="x" * 20_000)
    job = await _ended_job(stack, handle["job_id"])

    assert (job.kind, job.tool_name, job.status) == ("workflow", "workflow", "completed")
    assert job.adapter == {"workflow_job": handle["job_id"], "workflow": handle["run_id"]}
    delivery = json.loads(str(await stack.collect(job, envelope=True)))
    assert delivery["report"] == "x" * 20_000
    assert delivery["runtime"]["status"] == "completed"
    assert stack.store.get_run(handle["run_id"]).job_id == handle["job_id"]


@pytest.mark.asyncio
async def test_completion_bounds_node_metadata_without_shortening_the_report(stack: WorkflowStack) -> None:
    """The compact completion links to a read that still exposes every node and the raw workflow result."""
    handle = await _started(stack)
    for index in range(12):
        assert await stack.result(f"@{index}", "tool", tool_args("counter", "text", size=3)) == "xxx"
    await stack.finish_attempt(result={"counted": 12})
    job = await _ended_job(stack, handle["job_id"])
    completion = json.loads(str(await stack.collect(job, envelope=True)))
    read = json.loads(await stack.call("workflow_read", action="get", run_id=handle["run_id"], nodes="all"))

    assert completion["report"] == read["result"] == '{\n  "counted": 12\n}'
    assert completion["node_count"] == len(read["nodes"]) == 12
    assert len(completion["nodes"]) == 10
    assert 'workflow_read(action="node")' in completion["details"]
    assert completion["nodes"][0]["status"] == read["nodes"][0]["runtime"]["status"] == "completed"
    assert "elapsed_seconds" in completion["runtime"]


@pytest.mark.asyncio
async def test_a_report_that_is_not_text_is_delivered_as_indented_json(stack: WorkflowStack) -> None:
    """A JSON report reaches the agent as JSON it can read."""
    handle = await _started(stack)
    await stack.finish_attempt(result={"counted": 3})

    assert await stack.collect(await _ended_job(stack, handle["job_id"])) == '{\n  "counted": 3\n}'


@pytest.mark.asyncio
async def test_refused_admission_starts_no_process_and_reserves_no_run(stack: WorkflowStack) -> None:
    """A job the runtime does not admit leaves nothing behind: the intent is deleted and no script starts."""
    stack.refuse_admission()

    with pytest.raises(CallFailed, match="not available"):
        await stack.call("workflow_write", action="start", source=SCRIPT)

    assert stack.scripts.launched == []
    assert stack.store.list_runs() == []


@pytest.mark.asyncio
async def test_a_call_cancelled_before_its_job_is_admitted_starts_nothing_and_frees_its_run_slot(
    stack: WorkflowStack,
) -> None:
    """A call cancelled while its job waits for the runtime has no job, so its intent goes at once; a retry starts anew."""
    async with stack.jobs._lock:
        first = asyncio.create_task(stack.call("workflow_write", action="start", source=SCRIPT, call_id="call-1"))
        await _waits_for_admission(stack)
        first.cancel()
    with pytest.raises(asyncio.CancelledError):
        await first

    assert stack.store.list_runs() == []
    assert await stack.jobs.list_jobs(owner=stack.context.execution_identity, depth=0) == []
    await _started(stack, call_id="call-1")
    assert len(stack.store.list_runs()) == 1
    assert len(stack.scripts.launched) == 1


@pytest.mark.asyncio
async def test_a_call_cancelled_while_it_reserves_its_run_takes_the_intent_back(stack: WorkflowStack) -> None:
    """The write of a cancelled call still ends, and the call then deletes the intent no job will ever own."""
    writer = sqlite3.connect(stack.store.database_path, isolation_level=None)
    writer.execute("BEGIN IMMEDIATE")
    try:
        call = asyncio.create_task(stack.call("workflow_write", action="start", source=SCRIPT))
        await asyncio.sleep(0.1)
        call.cancel()
    finally:
        writer.execute("ROLLBACK")
        writer.close()
    with pytest.raises(asyncio.CancelledError):
        await call
    # Long enough for a write that the call did not wait for to land.
    await asyncio.sleep(0.3)

    assert stack.store.list_runs() == []
    assert stack.scripts.launched == []


@pytest.mark.asyncio
async def test_a_redelivery_cancelled_while_it_finds_its_run_takes_nothing_from_the_admitted_job(
    stack: WorkflowStack,
) -> None:
    """A cancelled call takes back only an intent it wrote itself, never the run an earlier delivery was admitted with."""
    stack.scripts.hold_launch = asyncio.Event()
    handle = json.loads(await stack.call("workflow_write", action="start", source=SCRIPT, call_id="call-1"))
    await stack.until(lambda: stack.scripts.launched)
    writer = sqlite3.connect(stack.store.database_path, isolation_level=None)
    writer.execute("BEGIN IMMEDIATE")
    try:
        again = asyncio.create_task(stack.call("workflow_write", action="start", source=SCRIPT, call_id="call-1"))
        await asyncio.sleep(0.1)
        again.cancel()
    finally:
        writer.execute("ROLLBACK")
        writer.close()
    with pytest.raises(asyncio.CancelledError):
        await again

    assert stack.store.get_run(handle["run_id"]).state is WorkflowRunState.STARTING
    stack.scripts.hold_launch.set()
    await stack.until(lambda: stack.store.get_run(handle["run_id"]).state is WorkflowRunState.RUNNING)


@pytest.mark.asyncio
@pytest.mark.parametrize(("ceiling_", "asked", "saved"), [(4, 16, 4), (4, 2, 2), (None, 64, 64)])
async def test_the_operators_ceiling_caps_how_many_calls_of_a_run_work_at_once(
    stack: WorkflowStack,
    ceiling_: int | None,
    asked: int,
    saved: int,
) -> None:
    """`max_concurrent_agents` is the most a start may ask for: the run is saved with the lower of the two."""
    limits = WorkflowLimits(max_concurrent_agents=ceiling_)
    arguments = {"source": SCRIPT, "args": None, "title": None, "max_concurrent": asked, "resource_profile": None}

    run = await reserve_workflow(limits, stack.engine, stack.context, _job_id(stack, "call-1"), arguments)

    assert run.max_concurrent == saved


@pytest.mark.asyncio
async def test_a_refused_retry_takes_back_an_intent_that_no_job_owns(stack: WorkflowStack) -> None:
    """An intent an earlier delivery left without a job is taken back by the delivery the runtime refuses."""
    leftover = await reserve_workflow(
        WorkflowLimits(),
        stack.engine,
        stack.context,
        _job_id(stack, "call-1"),
        {"source": SCRIPT, "args": None, "title": None, "max_concurrent": 16, "resource_profile": None},
    )
    stack.refuse_admission()

    with pytest.raises(CallFailed, match="not available"):
        await stack.call("workflow_write", action="start", source=SCRIPT, call_id="call-1")

    assert leftover.run_id
    assert stack.store.list_runs() == []


@pytest.mark.asyncio
async def test_a_refused_redelivery_takes_nothing_from_the_job_that_was_admitted(stack: WorkflowStack) -> None:
    """A delivery refused while the call's job exists leaves that job's intent, which its launch is about to use."""
    stack.scripts.hold_launch = asyncio.Event()
    handle = json.loads(await stack.call("workflow_write", action="start", source=SCRIPT, call_id="call-1"))
    await stack.until(lambda: stack.scripts.launched)
    stack.refuse_admission()

    with pytest.raises(CallFailed):
        await stack.call("workflow_write", action="start", source=SCRIPT, call_id="call-1")

    assert stack.store.get_run(handle["run_id"]).state is WorkflowRunState.STARTING
    stack.admission = "allowed"
    stack.scripts.hold_launch.set()
    await stack.until(lambda: stack.store.get_run(handle["run_id"]).state is WorkflowRunState.RUNNING)


@pytest.mark.asyncio
async def test_a_refused_start_cancelled_while_it_takes_its_intent_back_finishes_before_the_next_delivery(
    stack: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The intent of a refused start is gone before the next delivery of the call prepares, so that one keeps its run."""
    grants = iter(["denied"])
    stack.jobs._grant = lambda _job: next(grants, "allowed")
    deleting, release = threading.Event(), threading.Event()
    delete_intent = stack.store.delete_intent

    def held(*intent: Any) -> bool:  # noqa: ANN401
        deleting.set()
        release.wait(SETTLE_TIMEOUT_SECONDS)
        return delete_intent(*intent)

    monkeypatch.setattr(stack.store, "delete_intent", held)
    stack.scripts.hold_launch = asyncio.Event()
    first = asyncio.create_task(stack.call("workflow_write", action="start", source=SCRIPT, call_id="call-1"))
    await stack.until(deleting.is_set)
    first.cancel()
    second = asyncio.create_task(stack.call("workflow_write", action="start", source=SCRIPT, call_id="call-1"))
    await asyncio.sleep(0.2)
    release.set()
    with pytest.raises(asyncio.CancelledError):
        await first
    stack.scripts.hold_launch.set()
    handle = json.loads(await asyncio.wait_for(second, SETTLE_TIMEOUT_SECONDS))
    stack.run_id = handle["run_id"]
    await stack.until(lambda: stack.store.get_run(stack.run_id).state is WorkflowRunState.RUNNING)

    assert [run.run_id for run in stack.store.list_runs()] == [handle["run_id"]]
    assert len(stack.scripts.launched) == 1


@pytest.mark.asyncio
async def test_a_cancelled_delivery_takes_no_run_from_the_delivery_admitted_beside_it(stack: WorkflowStack) -> None:
    """Two deliveries of one call wait for admission and the first is cancelled: the other gets one run, one attempt."""
    async with stack.jobs._lock:
        first = asyncio.create_task(stack.call("workflow_write", action="start", source=SCRIPT, call_id="call-1"))
        await _waits_for_admission(stack)
        second = asyncio.create_task(stack.call("workflow_write", action="start", source=SCRIPT, call_id="call-1"))
        await asyncio.sleep(0.05)
        first.cancel()
    with pytest.raises(asyncio.CancelledError):
        await first
    handle = json.loads(await asyncio.wait_for(second, SETTLE_TIMEOUT_SECONDS))
    stack.run_id = handle["run_id"]
    await stack.until(lambda: stack.store.get_run(stack.run_id).state is WorkflowRunState.RUNNING)
    await stack.finish_attempt(result="the report")

    assert (await _ended_job(stack, handle["job_id"])).status == "completed"
    assert [run.run_id for run in stack.store.list_runs()] == [handle["run_id"]]
    assert len(stack.scripts.launched) == 1


@pytest.mark.asyncio
async def test_a_refused_delivery_takes_back_only_its_own_intent(stack: WorkflowStack) -> None:
    """Deliveries of one call take turns: the next one prepares its job only after a refused one took its intent back."""
    grants = iter(["denied"])
    stack.jobs._grant = lambda _job: next(grants, "allowed")
    async with stack.jobs._lock:
        first = asyncio.create_task(stack.call("workflow_write", action="start", source=SCRIPT, call_id="call-1"))
        await _waits_for_admission(stack)
        second = asyncio.create_task(stack.call("workflow_write", action="start", source=SCRIPT, call_id="call-1"))
        await asyncio.sleep(0.05)
    with pytest.raises(CallFailed, match="not available"):
        await first
    handle = json.loads(await asyncio.wait_for(second, SETTLE_TIMEOUT_SECONDS))
    stack.run_id = handle["run_id"]
    await stack.until(lambda: stack.store.get_run(stack.run_id).state is WorkflowRunState.RUNNING)

    assert [run.run_id for run in stack.store.list_runs()] == [handle["run_id"]]
    assert len(stack.scripts.launched) == 1


@pytest.mark.asyncio
async def test_zero_wait_handle_names_the_run_before_the_first_attempt_exists(stack: WorkflowStack) -> None:
    """The handle holds the run's ID while the script's process is still starting."""
    stack.scripts.hold_launch = asyncio.Event()

    handle = json.loads(await stack.call("workflow_write", action="start", source=SCRIPT))
    run = stack.store.get_run(handle["run_id"])

    assert (run.state, run.attempt, run.script_run_id) == (WorkflowRunState.STARTING, 0, None)
    assert run.origin_job_id == handle["job_id"]
    stack.scripts.hold_launch.set()
    await stack.until(lambda: stack.store.get_run(handle["run_id"]).state is WorkflowRunState.RUNNING)
    assert stack.store.get_run(handle["run_id"]).attempt == 1


@pytest.mark.asyncio
async def test_redelivered_call_reattaches_and_launches_once(stack: WorkflowStack) -> None:
    """The same call delivered twice is one job and one run with one process."""
    first = await _started(stack, call_id="call-1")
    second = json.loads(await stack.call("workflow_write", action="start", source=SCRIPT, call_id="call-1"))

    assert first["run_id"] == second["run_id"]
    assert first["job_id"] == second["job_id"]
    assert len(stack.scripts.launched) == 1
    assert len(stack.store.list_runs()) == 1


def _workflow_approval_actor(context: ToolRuntimeContext) -> JobActor:
    toolkit = WorkflowTools(context.config)
    offered = _apply_tool_approval_capability(
        adapt_toolkit(toolkit, key="workflow"),
        toolkit,
        context.config,
        tools=context.plugins.tools,
        registered_tool_name="workflow",
        resumable=True,
        approvals_as_jobs=True,
    )
    tools = assembled_job_tools(((toolkit, function) for function in offered.functions), {})
    return job_actor(*tools.values(), name=context.agent_name)


@pytest.mark.asyncio
async def test_require_approval_rule_launches_only_after_the_user_approves(tmp_path: Path) -> None:
    """An operator's approval rule gates the call like any other: no intent and no process before the approval."""
    with workflow_stack(tmp_path, extra_tools=("workflow",), require_approval=("workflow_write",)) as stack:
        await stack.open_jobs()
        context = stack.context
        actor = _workflow_approval_actor(context)
        session_id = context.execution_identity.session_id or "session"
        async with execution_resources():
            with tool_runtime_context(context):
                model = ScriptedModel([calls(tool_call("workflow_write", "call-1", action="start", source=SCRIPT))])
                paused = await run_job_turn(actor, model, session_id=session_id)

                # The reply pauses for the approval, so the toolkit's job hook has not been asked yet.
                assert actor.tools["workflow_write"].function.gate is ToolGate.POLICY
                assert paused.status is RunStatus.paused
                assert stack.scripts.launched == []
                assert stack.store.list_runs() == []

                resumed = await resume_job_turn(actor, ScriptedModel([answer("Started.")]), paused)

        assert resumed.status is RunStatus.completed
        await stack.until(lambda: [run.state for run in stack.store.list_runs()] == [WorkflowRunState.RUNNING])
        assert len(stack.scripts.launched) == 1
        await stack.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("action", ["steer", "amend"])
async def test_live_controls_use_ordinary_approval_without_starting_a_job(tmp_path: Path, action: str) -> None:
    """The exact reviewed call has one inline effect only after ordinary interactive approval."""
    with workflow_stack(tmp_path, extra_tools=("workflow",), require_approval=("workflow_write",)) as stack:
        await stack.open_jobs()
        try:
            run = await stack.start(SCRIPT)
            context = stack.context
            actor = _workflow_approval_actor(context)
            candidate = SCRIPT.replace("counted", "approved replacement")
            arguments = {"action": action, "run_id": run.run_id} | (
                {"message": "approved instruction"}
                if action == "steer"
                else {"source": candidate, "reason": "reviewed"}
            )
            async with execution_resources():
                with tool_runtime_context(context):
                    model = ScriptedModel([calls(tool_call("workflow_write", "review", **arguments))])
                    paused = await run_job_turn(actor, model, session_id=context.session_id)
                    assert paused.status is RunStatus.paused
                    [requirement] = paused.requirements
                    assert requirement.needs_confirmation
                    assert requirement.tool_execution.tool_args == arguments
                    assert all_messages(stack.store, run.run_id) == stack.store.amendments(run.run_id) == []
                    assert len(stack.scripts.launched) == 1
                    assert stack.jobs.retained_jobs() == ()
                    receipts = []
                    for delivery in (paused, deepcopy(paused)):
                        finished = await resume_job_turn(actor, ScriptedModel([answer("Approved.")]), delivery)
                        assert finished.status is RunStatus.completed
                        [effect] = [item for item in run_tool_executions(finished) if item.tool_call_id == "review"]
                        assert effect.confirmed
                        assert not effect.is_error
                        assert effect.result is not None
                        receipts.append(json.loads(effect.result))
            first, replayed = receipts
            assert first == replayed
            assert first["run_id"] == run.run_id
            assert "job_id" not in first
            messages, proposals = all_messages(stack.store, run.run_id), stack.store.amendments(run.run_id)
            if action == "steer":
                assert [mail["text"] for mail in messages] == [arguments["message"]]
                assert not proposals
            else:
                [proposal] = proposals
                assert (proposal.reason, proposal.to_digest) == (
                    arguments["reason"],
                    sha256(candidate.encode()).hexdigest(),
                )
                assert not messages
            assert len(stack.scripts.launched) == 1
            assert stack.jobs.retained_jobs() == ()
        finally:
            await stack.close()


def _with_hooks(stack: WorkflowStack, *hooks: object) -> ToolRuntimeContext:
    registry = HookRegistry.from_plugins([_plugin("policy", list(hooks))])
    return replace(stack.context, hooks=replace(stack.context.hooks, registry=registry))


@pytest.mark.asyncio
async def test_a_plugin_hook_that_declines_the_start_leaves_no_intent_job_or_process(stack: WorkflowStack) -> None:
    """A start that becomes a job passes the plugins' `tool:before_call` hooks as any call does; a decline starts nothing."""
    seen: list[tuple[str, object]] = []

    @hook(EVENT_TOOL_BEFORE_CALL)
    async def decline(ctx: ToolBeforeCallContext) -> None:
        seen.append((ctx.tool_name, ctx.arguments["source"]))
        ctx.decline("workflows are paused")

    refusal = await _refused(
        stack,
        "workflow_write",
        action="start",
        context=_with_hooks(stack, decline),
        source=SCRIPT,
    )

    assert "Reason: workflows are paused" in refusal
    assert seen == [("workflow_write", SCRIPT)]
    assert stack.store.list_runs() == []
    assert await stack.jobs.list_jobs(owner=stack.context.execution_identity, depth=0) == []
    assert stack.scripts.launched == []


@pytest.mark.asyncio
async def test_an_environment_hook_that_declines_the_start_leaves_no_intent_job_or_process(
    stack: WorkflowStack,
) -> None:
    """A `tool:environment` hook may decline any call, a start that becomes a job too; after-call hooks see the decline."""
    seen: list[object] = []

    @hook(EVENT_TOOL_ENVIRONMENT)
    async def decline(ctx: ToolEnvironmentContext) -> None:
        seen.append((ctx.function_name, ctx.registered_toolkit))
        ctx.decline("no token for workflows")

    @hook(EVENT_TOOL_AFTER_CALL)
    async def after(ctx: ToolAfterCallContext) -> None:
        seen.append(ctx.blocked)

    refusal = await _refused(
        stack,
        "workflow_write",
        action="start",
        context=_with_hooks(stack, decline, after),
        source=SCRIPT,
    )

    assert "Reason: no token for workflows" in refusal
    assert seen == [("workflow_write", "workflow"), True]
    assert stack.store.list_runs() == []
    assert await stack.jobs.list_jobs(owner=stack.context.execution_identity, depth=0) == []
    assert stack.scripts.launched == []


@pytest.mark.asyncio
async def test_plugin_hooks_see_a_start_that_runs_once_before_it_and_once_with_its_report(stack: WorkflowStack) -> None:
    """The hooks of a start that becomes a job run as for any call: before anything is reserved, and after the run ended."""
    seen: list[object] = []

    @hook(EVENT_TOOL_BEFORE_CALL)
    async def before(ctx: ToolBeforeCallContext) -> None:
        seen.append((ctx.tool_name, stack.store.list_runs()))

    @hook(EVENT_TOOL_AFTER_CALL)
    async def after(ctx: ToolAfterCallContext) -> None:
        seen.append((ctx.tool_name, ctx.result, ctx.blocked))

    handle = json.loads(
        await stack.call("workflow_write", action="start", context=_with_hooks(stack, before, after), source=SCRIPT),
    )
    stack.run_id = handle["run_id"]
    await stack.until(lambda: stack.store.get_run(stack.run_id).state is WorkflowRunState.RUNNING)
    await stack.finish_attempt(result="the report")
    await _ended_job(stack, handle["job_id"])

    assert seen == [("workflow_write", []), ("workflow_write", "the report", False)]


@pytest.mark.asyncio
async def test_a_child_agent_gets_the_report_inline(stack: WorkflowStack) -> None:
    """A delegated child cannot start a job, so its call waits and returns the report itself."""
    call = await _inline(stack)
    [run] = stack.store.list_runs()
    stack.run_id = run.run_id
    await stack.finish_attempt(result="the report")

    assert await _inline_report(call) == "the report"
    assert await stack.jobs.list_jobs(owner=stack.context.execution_identity, depth=1) == []
    assert run.origin_job_id is not None
    assert run.origin_job_id.startswith("inline:")
    assert stack.store.get_run(run.run_id).job_id is None


@pytest.mark.asyncio
async def test_a_narrowed_childs_run_calls_the_tools_its_persona_keeps_and_no_other(tmp_path: Path) -> None:
    """A run has the tools of the turn that started it: a child narrowed to some tools gets no other tool of its agent.

    The child's turn is a real one (`running_child_id`), so its call waits for the run even with background jobs off.
    """
    with workflow_stack(tmp_path, extra_tools=("workflow",), require_approval=()) as stack:
        stack.context.config.background_tool_jobs = BackgroundToolJobsConfig(enabled=False)
        persona = SubagentPersona("inline", "counter", "Count.", tools=("workflow", "counter.text"))
        child = SimpleNamespace(delegation_id="child-1", depth=1, workflow_run_id=None)
        token = lifecycle._CHILD_RUN.set(lifecycle.ChildRunObservation(child, None))  # type: ignore[arg-type]
        try:
            call = asyncio.create_task(
                stack.call(
                    "workflow_write",
                    action="start",
                    context=replace(stack.context, persona=persona),
                    source=SCRIPT,
                ),
            )
            await stack.until(lambda: [run.state for run in stack.store.list_runs()] == [WorkflowRunState.RUNNING])
        finally:
            lifecycle._CHILD_RUN.reset(token)
        [run] = stack.store.list_runs()
        stack.run_id = run.run_id

        assert run.persona is not None
        assert run.persona["tools"] == ["workflow", "counter.text"]
        assert await stack.result("@0", "tool", tool_args("counter", "text", size=3)) == "xxx"
        with pytest.raises(NodeFailed, match=r"counter\.append is not a tool of the agent that started this run"):
            await stack.result("@1", "tool", tool_args("counter", "append", line="outside the persona"))
        assert stack.counting_tool.lines == []
        assert stack.counting_tool.calls == 1
        await stack.finish_attempt(result="the report")
        # The refused call is a failure the run completed in spite of, which the report's first line names.
        failed = (
            '1 call failed, handled by script (n2); workflow_read(action="get", run_id=..., nodes="failed") shows them.'
        )
        result = json.loads(await asyncio.wait_for(call, SETTLE_TIMEOUT_SECONDS))
        assert (result["notice"], result["report"]) == (failed, "the report")
        await stack.engine.close()


@pytest.mark.asyncio
async def test_two_requesters_with_the_same_tool_call_id_get_their_own_runs_and_reports(stack: WorkflowStack) -> None:
    """A provider's call ID alone is no key: the same ID from two requesters reserves two runs."""
    alice = await _inline(stack, call_id="call-1")
    bob = await _inline(stack, runs=2, call_id="call-1", context=_other_requester(stack))
    runs = {run.owner_user_id: run for run in stack.store.list_runs()}

    assert len(runs) == 2
    for requester, report in (("@alice:example.test", "for Alice"), ("@bob:example.test", "for Bob")):
        stack.run_id = runs[requester].run_id
        await stack.finish_attempt(result=report)
    assert await _inline_report(alice) == "for Alice"
    assert await _inline_report(bob) == "for Bob"


@pytest.mark.asyncio
async def test_a_repeated_inline_call_waits_for_the_run_the_first_one_started(stack: WorkflowStack) -> None:
    """The same call of the same model run, delivered again, finds its run: one process, and both get the report."""
    first = await _inline(stack, call_id="call-1")
    second = await _inline(stack, call_id="call-1")
    [run] = stack.store.list_runs()
    assert run.origin_job_id == "inline:" + legacy_call_job_id(stack.context.execution_identity, "run", "call-1")
    stack.run_id = run.run_id
    await stack.finish_attempt(result="the report")

    assert await _inline_report(first) == "the report"
    assert await _inline_report(second) == "the report"
    replay = await stack.call("workflow_write", action="start", depth=1, call_id="call-1", source=SCRIPT)
    assert json.loads(replay)["report"] == "the report"
    assert len(stack.scripts.launched) == 1


@pytest.mark.asyncio
async def test_a_repeated_inline_call_with_another_script_is_refused_and_tells_nothing_of_the_run(
    stack: WorkflowStack,
) -> None:
    """A reservation hit must match the script and arguments; a mismatch returns nothing of the run it hit."""
    first = await _inline(stack, call_id="call-1")
    [run] = stack.store.list_runs()

    other = await _refused(
        stack,
        "workflow_write",
        action="start",
        depth=1,
        call_id="call-1",
        source=SCRIPT + "# changed\n",
    )

    assert other == "This call already started a workflow run with another owner, script or arguments."
    assert len(stack.scripts.launched) == 1
    stack.run_id = run.run_id
    await stack.finish_attempt(result="the first report")
    assert "the first report" not in other
    assert await _inline_report(first) == "the first report"


@pytest.mark.asyncio
async def test_an_inline_call_that_is_cancelled_cancels_its_run(stack: WorkflowStack) -> None:
    """Nobody would receive the report of a run whose waiting call went away, so the run stops with it."""
    call = await _inline(stack)
    [run] = stack.store.list_runs()

    call.cancel()
    with pytest.raises(asyncio.CancelledError):
        await call

    assert stack.store.get_run(run.run_id).state is WorkflowRunState.CANCELLED
    assert stack.script_store.get_run(stack.scripts.launched[0].run_id).state is ScriptRunState.CANCELLED


@pytest.mark.asyncio
async def test_a_cancelled_inline_call_leaves_the_run_to_the_call_that_still_waits_for_it(stack: WorkflowStack) -> None:
    """The same call delivered twice waits twice; the run stops with its last waiter, not its first."""
    first = await _inline(stack, call_id="call-1")
    second = await _inline(stack, call_id="call-1")
    [run] = stack.store.list_runs()
    await asyncio.sleep(0.05)

    first.cancel()
    with pytest.raises(asyncio.CancelledError):
        await first

    assert stack.store.get_run(run.run_id).state is WorkflowRunState.RUNNING
    stack.run_id = run.run_id
    await stack.finish_attempt(result="the report")
    assert await _inline_report(second) == "the report"


@pytest.mark.asyncio
async def test_a_refused_retry_that_outlives_the_last_inline_caller_leaves_no_run_without_a_caller(
    stack: WorkflowStack,
) -> None:
    """A retry still reading its script when the last caller is cancelled is refused afterwards: the run then stops."""
    first = await _inline(stack, call_id="call-1")
    [run] = stack.store.list_runs()
    read, resolve_source = asyncio.Event(), stack.scripts.resolve_source

    async def held(context: ToolRuntimeContext, **options: str | None) -> bytes:
        await read.wait()
        return await resolve_source(context, **options)

    stack.scripts.resolve_source = held
    retry = asyncio.create_task(
        stack.call("workflow_write", action="start", depth=1, call_id="call-1", source=SCRIPT + "# changed\n"),
    )
    await asyncio.sleep(0.05)
    first.cancel()
    with pytest.raises(asyncio.CancelledError):
        await first
    assert stack.store.get_run(run.run_id).state is WorkflowRunState.RUNNING

    read.set()
    with pytest.raises(CallFailed, match="another owner, script or arguments"):
        await retry

    assert stack.store.get_run(run.run_id).state is WorkflowRunState.CANCELLED
    assert stack.script_store.get_run(stack.scripts.launched[0].run_id).state is ScriptRunState.CANCELLED


@pytest.mark.asyncio
async def test_an_inline_call_cancelled_because_mindroom_stops_does_not_cancel_its_run(stack: WorkflowStack) -> None:
    """A stopping MindRoom cancels its calls, which is no cancel of their runs: the restart judges those."""
    call = await _inline(stack)
    [run] = stack.store.list_runs()
    assert stack.context.orchestrator.running
    stack.engine.begin_shutdown()

    request_task_cancel(call, process_shutdown=True)
    with pytest.raises(asyncio.CancelledError):
        await call

    assert stack.store.get_run(run.run_id).state is WorkflowRunState.RUNNING


@pytest.mark.asyncio
async def test_a_call_cancelled_while_the_run_launches_leaves_the_run_to_the_other_delivery(
    stack: WorkflowStack,
) -> None:
    """Calls count as waiting from before the launch, so one of two cancelled during it does not stop the run."""
    stack.scripts.hold_launch = asyncio.Event()
    first = asyncio.create_task(stack.call("workflow_write", action="start", depth=1, call_id="call-1", source=SCRIPT))
    second = asyncio.create_task(stack.call("workflow_write", action="start", depth=1, call_id="call-1", source=SCRIPT))
    await stack.until(lambda: stack.scripts.launched)
    await asyncio.sleep(0.05)

    first.cancel()
    with pytest.raises(asyncio.CancelledError):
        await first
    stack.scripts.hold_launch.set()
    [run] = stack.store.list_runs()
    stack.run_id = run.run_id
    await stack.until(lambda: stack.store.get_run(run.run_id).state is WorkflowRunState.RUNNING)
    await stack.finish_attempt(result="the report")

    assert await _inline_report(second) == "the report"
    assert len(stack.scripts.launched) == 1


@pytest.mark.asyncio
async def test_an_inline_call_cancelled_while_it_reserves_its_run_frees_the_run_slot(stack: WorkflowStack) -> None:
    """The reservation of a cancelled call still ends, and with nobody left to wait the engine cancels the run."""
    writer = sqlite3.connect(stack.store.database_path, isolation_level=None)
    writer.execute("BEGIN IMMEDIATE")
    try:
        call = asyncio.create_task(stack.call("workflow_write", action="start", depth=1, source=SCRIPT))
        await asyncio.sleep(0.1)
        call.cancel()
    finally:
        writer.execute("ROLLBACK")
        writer.close()
    with pytest.raises(asyncio.CancelledError):
        await call

    [run] = stack.store.list_runs()
    assert (run.state, run.attempt) == (WorkflowRunState.CANCELLED, 0)
    assert stack.scripts.launched == []


@pytest.mark.asyncio
async def test_background_jobs_off_is_refused_in_one_sentence(tmp_path: Path) -> None:
    """A top-level call needs the job runtime: with it off, or with `workflow` excluded, the call says what to set."""
    refusal = "Workflows need background tool jobs. Set background_tool_jobs.enabled: true and do not exclude workflow."
    with workflow_stack(tmp_path, extra_tools=("workflow",)) as stack:
        stack.context.config.background_tool_jobs = BackgroundToolJobsConfig(enabled=False)
        assert await _refused(stack, "workflow_write", action="start", source=SCRIPT) == refusal

        stack.context.config.background_tool_jobs = BackgroundToolJobsConfig(
            enabled=True,
            exclude_toolkits=["workflow"],
        )
        await stack.open_jobs()
        assert await _refused(stack, "workflow_write", action="start", source=SCRIPT) == refusal

        assert stack.store.list_runs() == []
        assert stack.scripts.launched == []
        await stack.close()


@pytest.mark.asyncio
async def test_another_requesters_run_id_reads_as_unknown(stack: WorkflowStack) -> None:
    """Another requester's run answers exactly like an ID that does not exist, and is not cancelled."""
    handle = await _started(stack)
    bob = _other_requester(stack)
    unknown = _UNKNOWN.format(handle["run_id"])

    assert await _refused(stack, "workflow_read", action="get", context=bob, run_id=handle["run_id"]) == unknown
    assert (
        await _refused(stack, "workflow_read", action="node", context=bob, run_id=handle["run_id"], node_id="n1")
        == unknown
    )
    assert await _refused(stack, "workflow_write", action="cancel", context=bob, run_id=handle["run_id"]) == unknown
    missing = "wf-" + "0" * 32
    assert await _refused(stack, "workflow_read", action="get", run_id=missing) == _UNKNOWN.format(missing)
    assert stack.store.get_run(handle["run_id"]).state is WorkflowRunState.RUNNING


@pytest.mark.asyncio
async def test_another_agents_run_id_reads_as_unknown(stack: WorkflowStack) -> None:
    """A run belongs to the agent that started it, for the same requester too."""
    handle = await _started(stack)
    other_agent = replace(stack.context, agent_name="reviewer")
    unknown = _UNKNOWN.format(handle["run_id"])

    assert await _refused(stack, "workflow_read", action="get", context=other_agent, run_id=handle["run_id"]) == unknown
    assert (
        await _refused(
            stack,
            "workflow_read",
            action="node",
            context=other_agent,
            run_id=handle["run_id"],
            node_id="n1",
        )
        == unknown
    )
    assert (
        await _refused(stack, "workflow_write", action="cancel", context=other_agent, run_id=handle["run_id"])
        == unknown
    )
    assert stack.store.get_run(handle["run_id"]).state is WorkflowRunState.RUNNING


@pytest.mark.asyncio
async def test_a_long_title_is_kept_whole_on_the_run_and_stays_out_of_the_jobs_state(stack: WorkflowStack) -> None:
    """The run keeps the title as given, since only a frame that shows it shortens it; the job's room state has none."""
    title = "Count every placeholder thing in the invented inventory, twice, " * 4
    handle = await _started(stack, title=title)
    job = stack.jobs.retained_jobs()[0]

    assert len(title) > 200
    assert stack.store.get_run(handle["run_id"]).title == title
    assert handle["title"] == title
    assert title[:20] not in json.dumps([job.adapter, _job_state(job)])


def test_jobs_state_names_the_run_and_carries_no_title(stack: WorkflowStack) -> None:
    """Room state is not encrypted: a workflow job's entry holds IDs only."""
    run_id = "wf-" + "c" * 32
    job = BackgroundJob(
        job_id="job-1",
        owner=stack.context.execution_identity,
        tool_name="workflow",
        depth=0,
        kind="workflow",
        toolkit_name="workflow",
        adapter={"workflow_job": "job-1", "workflow": run_id},
    )

    assert _job_state(job) == {
        "job_id": "job-1",
        "thread_id": "$thread:example.test",
        "kind": "workflow",
        "tool": "workflow",
        "status": "running",
        "started_at": job.created_at,
        "workflow": run_id,
    }


@pytest.mark.asyncio
async def test_start_needs_exactly_one_source(stack: WorkflowStack) -> None:
    """Neither or both of `source` and `path` start nothing."""
    one = "Give exactly one of source, path, or name."

    assert await _refused(stack, "workflow_write", action="start") == one
    assert await _refused(stack, "workflow_write", action="start", source=SCRIPT, path="count.py") == one
    assert await _refused(stack, "workflow_write", action="start", depth=1, source=SCRIPT, path="count.py") == one
    assert stack.store.list_runs() == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("source", "error"),
    [
        ("# broken\nreturn 1\n", "SyntaxError on line 2: 'return' outside function"),
        ("async def main(args):\n    return 1\n", "main(args) must be synchronous"),
        (
            "async def main(args):\n    return 1\n\ndef helper():\n    pass\nARGS: dict = {}\n",
            "main(args) must be synchronous",
        ),
        ("def main():\n    return 1\n", "main must accept one positional argument"),
        ("def main(a, /, b):\n    return 1\n", "main must accept one positional argument"),
    ],
)
async def test_start_refuses_obvious_source_errors_before_reservation(
    stack: WorkflowStack,
    source: str,
    error: str,
) -> None:
    """Bad syntax and obvious entry-point mistakes never reserve a workflow or launch its worker."""
    assert error in await _refused(stack, "workflow_write", action="start", source=source)
    assert stack.store.list_runs() == []
    assert stack.scripts.launched == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "source",
    [
        "from builtins import str as main\n",
        "def adapt(fn):\n    return lambda args: fn()\n@adapt\ndef main():\n    return 'ok'\n",
        "async def main(args):\n    return 1\nmain = str\nARGS = {}\n",
        "def bind(fn):\n    global main\n    main = str\n    return fn\n"
        "async def main(args):\n    return 1\n@bind\ndef helper():\n    pass\n",
        "def main(*args, note='ok'):\n    return note\n",
    ],
    ids=["import", "decorator", "assignment", "decorated-helper", "varargs"],
)
async def test_start_allows_valid_entry_points_and_leaves_loading_to_the_worker(
    stack: WorkflowStack,
    source: str,
) -> None:
    """Preflight does not assume every entry point is an undecorated function with an explicit `args` parameter."""
    handle = json.loads(await stack.call("workflow_write", action="start", source=source))
    await stack.until(lambda: stack.scripts.launched)
    assert stack.store.get_run(handle["run_id"]).source == source


@pytest.mark.asyncio
async def test_path_reads_a_workspace_file_and_nothing_outside_the_workspace(stack: WorkflowStack) -> None:
    """`path` names a file in the agent's workspace, read as script sources are."""
    workspace = stack.context.agent_workspace_root(create=True)
    (workspace / "count.py").write_text(SCRIPT, encoding="utf-8")

    handle = json.loads(await stack.call("workflow_write", action="start", path="count.py"))
    outside = await _refused(stack, "workflow_write", action="start", path="../count.py")

    assert stack.store.get_run(handle["run_id"]).source == SCRIPT
    assert "within the workspace" in outside
    assert len(stack.store.list_runs()) == 1


@pytest.mark.asyncio
async def test_start_is_refused_where_the_operator_lets_no_code_run(stack: WorkflowStack) -> None:
    """Without a worker and without the operator's switch for shell on this machine, no run is reserved."""
    stack.context.config.defaults.allow_shell_without_worker = False

    refusal = await _refused(stack, "workflow_write", action="start", source=SCRIPT)

    assert refusal.startswith("Workflows run code. Route this agent to a worker")
    assert stack.store.list_runs() == []


@pytest.mark.asyncio
async def test_cancelling_the_job_cancels_the_run(stack: WorkflowStack) -> None:
    """Every cancel path of a job reaches the run: its attempt is revoked and the run ends cancelled."""
    handle = await _started(stack)
    owner = stack.context.execution_identity

    await stack.jobs.cancel(handle["job_id"], owner=owner, depth=0)
    await wait_for_status(stack.jobs, handle["job_id"], "cancelled")

    assert stack.store.get_run(handle["run_id"]).state is WorkflowRunState.CANCELLED
    assert stack.script_store.get_run(stack.scripts.launched[0].run_id).state is ScriptRunState.CANCELLED


@pytest.mark.asyncio
async def test_workflow_job_cancellation_saved_during_shutdown_revokes_its_attempt(
    stack: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Shutdown can stop the task first, but an admitted cancel still ends the run and revokes its script."""
    handle = await _started(stack)
    job_id = handle["job_id"]
    execution = stack.jobs._entries[job_id].task
    assert execution is not None
    script_run_id = stack.attempt.run_id
    writing, release_write = asyncio.Event(), asyncio.Event()
    cleanup_saw_shutdown: list[bool] = []

    async def blocked_save(job: dict[str, object], _payload: object) -> None:
        if job["status"] == "cancel_requested":
            writing.set()
            await release_write.wait()

    async def process_exited(*_args: object, **_kwargs: object) -> WorkerScriptStatus:
        cleanup_saw_shutdown.append(job_stopped_by_shutdown())
        return WorkerScriptStatus(state="exited", exit_code=-15)

    # The harness fakes launch. Use the real manager for revocation and settlement, faking only process exit.
    stack.engine.scripts = ScriptRunManager(
        store=stack.script_store,
        broker=stack.broker,
        worker_client=ScriptWorkerClient(),
        worker_backend=None,
        gateway_url="",
    )
    monkeypatch.setattr(ScriptRunManager, "_terminate_and_confirm", process_exited)
    intercept_job_saves(monkeypatch, before=blocked_save)
    cancelling = asyncio.create_task(
        stack.jobs.cancel(job_id, owner=stack.context.execution_identity, depth=0, drain=True),
    )
    try:
        await asyncio.wait_for(writing.wait(), SETTLE_TIMEOUT_SECONDS)
        stack.jobs.begin_shutdown()
    finally:
        release_write.set()
        job = await cancelling

    attempt = stack.script_store.get_run(script_run_id)
    run = stack.store.get_run(handle["run_id"])
    assert (job.status, run.state, attempt.state) == ("cancelled", WorkflowRunState.CANCELLED, ScriptRunState.CANCELLED)
    assert attempt.cancel_requested_at is not None
    assert cleanup_saw_shutdown == [False]
    assert execution.cancelling() == 1


@pytest.mark.asyncio
async def test_a_job_whose_grant_is_revoked_stops_its_run(stack: WorkflowStack) -> None:
    """A run must stop acting for someone who lost access: the revoked job is cancelled, and its run with it."""
    handle = await _started(stack)

    stack.refuse_admission()
    await stack.jobs.cancel_revoked()
    await stack.until(lambda: stack.store.get_run(handle["run_id"]).state is WorkflowRunState.CANCELLED)

    assert stack.script_store.get_run(stack.scripts.launched[0].run_id).state is ScriptRunState.CANCELLED


@pytest.mark.asyncio
async def test_a_stop_of_the_reply_that_started_the_run_does_not_reach_its_job(
    stack: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The run's job names no reply, so it outlives the one that started it and a later Stop of that reply."""
    span = SimpleNamespace(reply_id="reply-1", reply=SimpleNamespace(stop_receipt_order=3), stopped=lambda: False)
    monkeypatch.setattr("mindroom.tool_jobs.execution.current_span", lambda: span)

    handle = await _started(stack)
    await stack.jobs.cancel_stopped_reply("reply-1")
    [job] = await stack.jobs.list_jobs(owner=stack.context.execution_identity, depth=0)

    assert (job.job_id, job.reply_id, job.reply_stop_order) == (handle["job_id"], None, None)
    assert job.status == "running"
    assert stack.store.get_run(handle["run_id"]).state is WorkflowRunState.RUNNING


@pytest.mark.asyncio
async def test_a_job_cancelled_while_its_attempt_launches_leaves_no_running_attempt(stack: WorkflowStack) -> None:
    """A launch in progress is finished, not dropped, so the cancel finds the attempt and stops it."""
    stack.scripts.hold_launch = asyncio.Event()
    handle = json.loads(await stack.call("workflow_write", action="start", source=SCRIPT))
    await stack.until(lambda: len(stack.scripts.launched) == 1)
    owner = stack.context.execution_identity

    await stack.jobs.cancel(handle["job_id"], owner=owner, depth=0)
    stack.scripts.hold_launch.set()
    await wait_for_status(stack.jobs, handle["job_id"], "cancelled")

    assert stack.store.get_run(handle["run_id"]).state is WorkflowRunState.CANCELLED
    assert stack.script_store.get_run(stack.scripts.launched[0].run_id).state is ScriptRunState.CANCELLED


@pytest.mark.asyncio
async def test_cancel_workflow_ends_the_run_and_its_job(stack: WorkflowStack) -> None:
    """The agent's own cancel ends the run, and the run's job ends cancelled with it."""
    handle = await _started(stack)

    answer_text = json.loads(await stack.call("workflow_write", action="cancel", run_id=handle["run_id"]))
    job = await _ended_job(stack, handle["job_id"])

    assert answer_text == {"run_id": handle["run_id"], "status": "cancelled"}
    assert job.status == "cancelled"
    assert stack.script_store.get_run(stack.scripts.launched[0].run_id).state is ScriptRunState.CANCELLED


@pytest.mark.asyncio
async def test_a_shutdown_interrupts_the_job_and_does_not_cancel_the_run(stack: WorkflowStack) -> None:
    """A stopping primary is no cancel: the job ends interrupted and the run is left for the restart to judge."""
    handle = await _started(stack)

    await stack.jobs.quiesce()

    job = await _ended_job(stack, handle["job_id"])
    assert job.status == "interrupted"
    assert stack.store.get_run(handle["run_id"]).state is WorkflowRunState.RUNNING
    assert stack.attempt.cancel_requested_at is None


@pytest.mark.asyncio
async def test_a_shutdown_while_the_first_attempt_starts_leaves_the_run_starting(stack: WorkflowStack) -> None:
    """The engine stops before the jobs do: a launch it stops ends no run, which the next primary starts.

    This stack's job runtime continues no job, so the job ends here; `test_workflow_recovery.py` continues it.
    """
    stack.scripts.hold_launch = asyncio.Event()
    handle = json.loads(await stack.call("workflow_write", action="start", source=SCRIPT))
    await stack.until(lambda: stack.scripts.launched)

    await stack.engine.close()
    await stack.jobs.quiesce()

    job = await _ended_job(stack, handle["job_id"])
    run = stack.store.get_run(handle["run_id"])
    assert (run.state, run.attempt, run.error, run.finished_at) == (WorkflowRunState.STARTING, 0, None, None)
    assert job.status == "interrupted"


@pytest.mark.asyncio
async def test_a_start_after_the_engine_stopped_launches_nothing_and_stays_admitted(
    stack: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A start admitted between the engine's stop and the job runtime's launches nothing, and its run stays to start."""
    await stack.engine.close()
    answered, launch = asyncio.Event(), stack.engine.launch

    async def seen(*args: Any, **options: Any) -> WorkflowRun:  # noqa: ANN401
        try:
            return await launch(*args, **options)
        finally:
            answered.set()

    monkeypatch.setattr(stack.engine, "launch", seen)

    handle = json.loads(await stack.call("workflow_write", action="start", source=SCRIPT))
    await answered.wait()
    await stack.jobs.quiesce()
    job = await _ended_job(stack, handle["job_id"])

    assert job.status == "interrupted"
    assert stack.store.get_run(handle["run_id"]).state is WorkflowRunState.STARTING
    assert stack.scripts.launched == []


async def _failed(stack: WorkflowStack, **arguments: object) -> dict[str, str]:
    """Start a run as its job, let one call finish and the script fail, and return the handle once the job ended."""
    handle = await _started(stack, **arguments)
    assert await stack.result("@0", "tool", tool_args("counter", "append", line="a")) == "appended"
    await stack.end_attempt(ScriptRunState.FAILED, output="KeyError: 'tide'")
    assert (await _ended_job(stack, handle["job_id"])).status == "failed"
    return handle


def _persona(tools: tuple[str, ...] | None, skills: tuple[str, ...] | None = None) -> SubagentPersona:
    return SubagentPersona("inline", "counter", "Count.", tools=tools, skills=skills)


@pytest.mark.parametrize(
    ("own", "saved", "tools", "skills"),
    [
        (_persona(("workflow", "counter.text")), None, ["workflow", "counter.text"], None),
        (None, _persona(("workflow", "counter.text")), ["workflow", "counter.text"], None),
        # A whole toolkit and one of its functions keep the function; a function of a toolkit the other lacks goes.
        (_persona(("workflow", "counter")), _persona(("counter.text", "shell.run")), ["counter.text"], []),
        (_persona(("counter.text",)), _persona(("counter.append",)), [], []),
        # A list of tools without one of skills keeps no skill, whatever the other side kept.
        (_persona(("counter",)), _persona(None, ("notes",)), ["counter"], []),
        (_persona(None, ("notes", "maps")), _persona(None, ("maps",)), None, ["maps"]),
    ],
)
def test_a_runs_ceiling_is_what_its_caller_and_its_saved_persona_both_keep(
    stack: WorkflowStack,
    own: SubagentPersona | None,
    saved: SubagentPersona | None,
    tools: list[str] | None,
    skills: list[str] | None,
) -> None:
    """The one rule for a start, a start inside a run and a resume: the intersection, so nothing ever widens."""
    kept = ceiling(replace(stack.context, persona=own), saved and asdict(saved))
    assert kept is not None
    as_lists = [None if kept[name] is None else list(kept[name]) for name in ("tools", "skills")]  # type: ignore[call-overload]
    assert as_lists == [tools, skills]
    assert ceiling(stack.context, None) is None


@pytest.mark.asyncio
async def test_a_turn_whose_tools_a_filter_narrows_starts_and_resumes_no_run(stack: WorkflowStack) -> None:
    """A listening turn keeps to a list that no saved persona holds, so a run of it would get the agent's every tool."""
    first = await _failed(stack)
    filtered = replace(stack.context, tool_function_filter=lambda function: function.name != "append")
    refusal = "A turn that is limited to some of its agent's tools cannot start or resume a workflow."

    assert await _refused(stack, "workflow_write", action="start", context=filtered, source=SCRIPT) == refusal
    assert await _refused(stack, "workflow_write", action="resume", context=filtered, run_id=first["run_id"]) == refusal
    assert [run.run_id for run in stack.store.list_runs()] == [first["run_id"]]


@pytest.mark.asyncio
@pytest.mark.parametrize("edit", [{"source": SCRIPT + "# edited\n"}, {"rerun": ["n1"]}], ids=["edited", "rerun"])
async def test_a_narrowed_copys_resume_leaves_the_run_what_both_keep(
    stack: WorkflowStack,
    edit: dict[str, Any],
) -> None:
    """A copy of the owner that kept fewer tools resumes its run: the run has no more than the copy from then on.

    The job holds what the resume was accepted with, so a restart before the job took the run narrows it the same.
    """
    first = await _failed(stack)
    assert stack.store.get_run(stack.run_id).persona is None
    narrowed = replace(stack.context, persona=_persona(("workflow", "counter.text")))

    handle = json.loads(
        await stack.call("workflow_write", action="resume", context=narrowed, run_id=first["run_id"], **edit),
    )
    await stack.until(lambda: stack.store.get_run(stack.run_id).attempt == 2)

    persona = stack.store.get_run(stack.run_id).persona
    assert persona is not None
    assert persona["tools"] == ["workflow", "counter.text"]
    [job] = [job for job in stack.jobs.retained_jobs() if job.job_id == handle["job_id"]]
    assert list(job.adapter["resume"]["persona"]["tools"]) == ["workflow", "counter.text"]
    with pytest.raises(NodeFailed, match=r"counter\.append is not a tool of the agent that started this run"):
        await stack.result("@1", "tool", tool_args("counter", "append", line="outside the persona"))
    assert stack.counting_tool.lines == ["a"]
    # The owner resumes it again with every tool: a resume never widens.
    await stack.end_attempt(ScriptRunState.FAILED, output="KeyError: 'tide'")
    assert (await _ended_job(stack, handle["job_id"])).status == "failed"
    await stack.call("workflow_write", action="resume", run_id=first["run_id"])
    await stack.until(lambda: stack.store.get_run(stack.run_id).attempt == 3)
    assert stack.store.get_run(stack.run_id).persona == persona


@pytest.mark.asyncio
async def test_resume_registers_a_new_job_when_the_old_one_ended(stack: WorkflowStack) -> None:
    """The resumed run is a new job with the same handle shape; the run keeps the job that first started it."""
    first = await _failed(stack, title="Count things")
    ended = stack.store.get_run(stack.run_id).epoch
    read_node = partial(stack.call, "workflow_read", action="node", run_id=stack.run_id, node_id="n1")
    original = json.loads(await read_node())

    handle = json.loads(await stack.call("workflow_write", action="resume", run_id=first["run_id"]))
    await stack.until(lambda: stack.store.get_run(stack.run_id).attempt == 2)

    assert handle.keys() == _ROOM_HANDLE_KEYS
    assert (handle["run_id"], handle["status"], handle["title"]) == (first["run_id"], "running", "Count things")
    assert handle["job_id"] != first["job_id"]
    assert (await stack.submit("@0", "tool", tool_args("counter", "append", line="a"))).cached
    cached = json.loads(await read_node())
    assert cached["cached"] is True
    for field in ("started_at", "ended_at", "duration_seconds"):
        assert cached[field] == original[field]
    await stack.finish_attempt(result="the second report")
    job = await _ended_job(stack, handle["job_id"])
    run = stack.store.get_run(first["run_id"])
    assert (job.kind, job.status, await stack.collect(job)) == ("workflow", "completed", "the second report")
    assert job.adapter == {
        "workflow_job": handle["job_id"],
        "workflow": first["run_id"],
        # What the run was when the resume was accepted: the epoch its end gave it.
        "resume": {"source": None, "rerun": [], "epoch": ended, "persona": None},
    }
    assert (run.origin_job_id, run.job_id) == (first["job_id"], handle["job_id"])
    assert stack.counting_tool.lines == ["a"]


@pytest.mark.asyncio
async def test_resume_from_watch_turn_tightens_run_and_later_human_attempts(stack: WorkflowStack) -> None:
    """A human resume inherits the workflow's restriction in both its attempt and its background follow-up."""
    human = stack.context
    automation = TurnRestrictions(frozenset({AUTOMATION_WRITE_CAPABILITY}))
    slack = TurnRestrictions(frozenset({SLACK_WRITE_CAPABILITY}))
    all_denials = TurnRestrictions(automation.denied | slack.denied)
    stack.context = replace(human, turn_restrictions=automation)
    await _started(stack)
    await stack.finish_attempt("First attempt")
    stack.context = replace(human, turn_restrictions=slack)
    run = await stack.resume(stack.run_id)
    assert run.turn_restrictions == stack.attempt.turn_restrictions == all_denials
    await stack.finish_attempt("Watch attempt")
    stack.context = human
    handle = json.loads(await stack.call("workflow_write", action="resume", run_id=stack.run_id))
    await stack.until(lambda: stack.store.get_run(stack.run_id).attempt == 3)
    run = stack.store.get_run(stack.run_id)
    assert run.turn_restrictions == stack.attempt.turn_restrictions == all_denials
    await stack.finish_attempt("Human resume report")
    await wait_for_status(stack.jobs, handle["job_id"], "completed")
    job = stack.jobs.retained_job(handle["job_id"])
    assert job is not None
    assert job.adapter[job_runtime_module.JOB_TURN_RESTRICTIONS_KEY] == all_denials.to_dict()
    assert {"turn_restrictions", "watch_hook_source"}.isdisjoint(job.adapter)
    assert follow_up_turn_restrictions((job,)) == all_denials

    bot = MagicMock(admit_job_follow_up=AsyncMock())
    stack.coordinator.bot_provider = lambda _name: bot
    await stack.coordinator._admit_follow_ups(stack.jobs)
    bot.admit_job_follow_up.assert_awaited_once()
    assert bot.admit_job_follow_up.await_args.kwargs == {"turn_restrictions": all_denials}


@pytest.mark.asyncio
async def test_resume_from_another_thread_runs_in_the_runs_own_conversation(stack: WorkflowStack) -> None:
    """The run's calls stay in the conversation it was started in; only the report goes to where the resume was called."""
    first = await _failed(stack)
    elsewhere = replace(
        owner_context(stack.tmp_path, **stack.owner_options, thread_id="$elsewhere:example.test"),
        orchestrator=stack.context.orchestrator,
    )

    handle = json.loads(await stack.call("workflow_write", action="resume", context=elsewhere, run_id=first["run_id"]))
    await stack.until(lambda: stack.store.get_run(stack.run_id).attempt == 2)

    run = stack.store.get_run(stack.run_id)
    job = next(job for job in stack.jobs.retained_jobs() if job.job_id == handle["job_id"])
    assert run.thread_root_event_id == "$thread:example.test"
    assert stack.attempt.thread_root_event_id == "$thread:example.test"
    assert stack.attempt.execution_identity == run.execution_identity
    assert job.owner.resolved_thread_id == "$elsewhere:example.test"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("access", "refusal"),
    [
        ("revoked", "The requester no longer has access."),
        ("pending", "The run's agent is not ready in the run's room yet. Try again in a moment."),
    ],
)
async def test_resume_from_another_thread_that_the_runs_conversation_refuses_changes_nothing(
    stack: WorkflowStack,
    access: Literal["pending", "revoked"],
    refusal: str,
) -> None:
    """The run's own conversation is checked before the resume takes the run: its script, report and calls stay."""
    first = await _failed(stack)
    before = stack.store.get_run(stack.run_id), stack.store.nodes(stack.run_id)
    stack.access = access
    elsewhere = replace(
        owner_context(stack.tmp_path, **stack.owner_options, thread_id="$elsewhere:example.test"),
        orchestrator=stack.context.orchestrator,
    )

    options = {"context": elsewhere, "run_id": first["run_id"], "source": _EDITED.format("x"), "rerun": ["n1"]}

    assert await _refused(stack, "workflow_write", action="resume", **options) == refusal
    assert (stack.store.get_run(stack.run_id), stack.store.nodes(stack.run_id)) == before
    assert len(stack.scripts.launched) == 1


_EDITED = "def main(args):\n    return 'edited {}'\n"


@pytest.mark.asyncio
@pytest.mark.parametrize("loser_stage", ["reopen", "validate", "take"])
async def test_two_resume_calls_at_once_give_the_run_to_one_job(
    stack: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
    loser_stage: str,
) -> None:
    """Both calls were admitted against the same ended attempt; the loser sees the winner's newer epoch."""
    first = await _failed(stack)
    admitted, loser_ready, launched = asyncio.Event(), asyncio.Event(), asyncio.Event()
    reopen, validate, launch = stack.engine.reopen, stack.engine._validate_resume, stack.engine.launch

    async def held_reopen(*args: Any, **options: Any) -> WorkflowRun:  # noqa: ANN401
        await admitted.wait()
        if options["rerun"]:
            if loser_stage == "reopen":
                loser_ready.set()
                await launched.wait()
        else:
            await loser_ready.wait()
        return await reopen(*args, **options)

    async def held_validation(*args: Any, **options: Any) -> frozenset[str]:  # noqa: ANN401
        # Leave preflight alone. In the losing job, pause before its epoch check or before the atomic takeover.
        losing_job = admitted.is_set() and bool(args[2])
        if losing_job and loser_stage == "validate":
            loser_ready.set()
            await launched.wait()
        checked = await validate(*args, **options)
        if losing_job and loser_stage == "take":
            loser_ready.set()
            await launched.wait()
        return checked

    async def observe_launch(*args: Any, **options: Any) -> WorkflowRun:  # noqa: ANN401
        run = await launch(*args, **options)
        if run.state is WorkflowRunState.RUNNING:
            launched.set()
        return run

    monkeypatch.setattr(stack.engine, "reopen", held_reopen)
    monkeypatch.setattr(stack.engine, "_validate_resume", held_validation)
    monkeypatch.setattr(stack.engine, "launch", observe_launch)
    winner, loser = [
        json.loads(
            await stack.call(
                "workflow_write",
                action="resume",
                run_id=first["run_id"],
                source=_EDITED.format(name),
                rerun=rerun,
            ),
        )
        for name, rerun in (("a", []), ("b", ["n1"]))
    ]
    admitted.set()
    async with asyncio.timeout(SETTLE_TIMEOUT_SECONDS):
        await launched.wait()
        lost = await _ended_job(stack, loser["job_id"])

    run = stack.store.get_run(stack.run_id)
    assert (run.job_id, run.source) == (winner["job_id"], _EDITED.format("a"))
    assert (lost.status, await stack.collect(lost)) == ("failed", f"Run {run.run_id} was resumed by another call.")
    # The job that lost cleans up nothing of the run it does not own.
    assert run.state is WorkflowRunState.RUNNING
    assert (stack.attempt.state, len(stack.scripts.launched)) == (ScriptRunState.RUNNING, 2)


@pytest.mark.asyncio
async def test_resume_preflight_names_a_takeover_since_its_first_read(
    stack: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A call that read the ended run but lost before admission still reports that another resume took it."""
    first = await _failed(stack)
    checking, taken = asyncio.Event(), asyncio.Event()
    resumable = stack.engine.resumable

    async def hold_preflight(*args: Any, **options: Any) -> frozenset[str]:  # noqa: ANN401
        if args[2]:
            checking.set()
            await taken.wait()
        return await resumable(*args, **options)

    monkeypatch.setattr(stack.engine, "resumable", hold_preflight)
    async with asyncio.timeout(SETTLE_TIMEOUT_SECONDS), asyncio.TaskGroup() as group:
        refused = group.create_task(
            _refused(stack, "workflow_write", action="resume", run_id=first["run_id"], rerun=["n1"]),
        )
        await checking.wait()
        await stack.resume(first["run_id"])
        taken.set()

    assert refused.result() == f"Run {stack.run_id} was resumed by another call."


@pytest.mark.asyncio
async def test_resume_preflight_reports_a_run_that_finishes_starting_as_still_running(
    stack: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The original launch advancing the epoch is not a resume taking ownership."""
    launching = stack.scripts.hold_launch = asyncio.Event()
    handle = json.loads(await stack.call("workflow_write", action="start", source=SCRIPT))
    run_id = handle["run_id"]
    starting = stack.store.get_run(run_id)
    assert starting.state is WorkflowRunState.STARTING
    resumable = stack.engine.resumable

    async def finish_launch(*args: Any, **options: Any) -> frozenset[str]:  # noqa: ANN401
        launching.set()
        await stack.until(lambda: stack.store.get_run(run_id).state is WorkflowRunState.RUNNING)
        assert stack.store.get_run(run_id).epoch > starting.epoch
        return await resumable(*args, **options)

    monkeypatch.setattr(stack.engine, "resumable", finish_launch)
    assert await _refused(stack, "workflow_write", action="resume", run_id=run_id) == (
        f"Run {run_id} is still running. Cancel it first."
    )


@pytest.mark.asyncio
async def test_resume_that_took_the_run_and_could_not_start_keeps_it_from_a_call_admitted_with_it(
    stack: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The run was taken, also when no attempt came of it: the other call admitted against the same end owns nothing."""
    first = await _failed(stack)
    gates: dict[str, asyncio.Event] = {}
    reopen = stack.engine.reopen

    async def held(*args: Any, **options: Any) -> tuple[WorkflowRun, bool]:  # noqa: ANN401
        await gates.setdefault(options["job_id"], asyncio.Event()).wait()
        return await reopen(*args, **options)

    monkeypatch.setattr(stack.engine, "reopen", held)
    winner, loser = [
        json.loads(await stack.call("workflow_write", action="resume", run_id=first["run_id"], rerun=rerun))
        for rerun in ([], ["n1"])
    ]
    await stack.until(lambda: len(gates) == 2)
    stack.scripts.refuse_launch = ScriptRunManagerError("The worker backend refused the script.")
    gates[winner["job_id"]].set()
    won = await _ended_job(stack, winner["job_id"])
    stack.scripts.refuse_launch = None
    gates[loser["job_id"]].set()
    lost = await _ended_job(stack, loser["job_id"])

    run = stack.store.get_run(stack.run_id)
    assert (won.status, run.job_id, run.error) == ("failed", winner["job_id"], "The worker backend refused the script.")
    assert (lost.status, await stack.collect(lost)) == ("failed", f"Run {run.run_id} was resumed by another call.")
    assert (run.attempt, len(stack.scripts.launched)) == (1, 1)
    # The call it named to run again is not marked in a run it did not take.
    assert stack.store.nodes(stack.run_id)[0].digest


@pytest.mark.asyncio
async def test_resume_cancelled_at_its_write_marks_no_call_of_a_run_it_did_not_take(stack: WorkflowStack) -> None:
    """The run and the calls to run again are taken in one write: a call is marked only in a run the resume took."""
    first = await _failed(stack)
    writer = sqlite3.connect(stack.store.database_path, isolation_level=None)
    writer.execute("BEGIN IMMEDIATE")
    resuming = asyncio.create_task(stack.resume(first["run_id"], rerun=["n1"]))
    # The resume's write waits in its thread for the database, which is where the cancellation finds it.
    await asyncio.sleep(0.2)
    resuming.cancel()
    await asyncio.sleep(0.05)
    # The cancelled call waits for its write, so that whoever cleans up after it finds the run as the write left it.
    waited = not resuming.done()
    writer.execute("COMMIT")
    writer.close()
    with pytest.raises(asyncio.CancelledError):
        await resuming

    run, [node] = stack.store.get_run(stack.run_id), stack.store.nodes(stack.run_id)
    assert (waited, run.state, node.digest) == (True, WorkflowRunState.STARTING, "")


@pytest.mark.parametrize(
    ("status", "standing"),
    [
        ("running", "held"),
        ("awaiting_approval", "held"),
        ("cancel_requested", "held"),
        ("cancelled", "stopped"),
        ("denied", "stopped"),
        ("interrupted", "ended"),
        ("failed", "ended"),
        ("completed", "ended"),
    ],
)
def test_job_standing_says_what_the_job_runtime_knows(
    stack: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
    status: str,
    standing: str,
) -> None:
    """Only a Stop or a denial stopped a job; any unfinished or unsaved job is held."""
    job, paths = SimpleNamespace(job_id="job-1", status=status), stack.context.runtime_paths
    saved = [True]
    runtime = SimpleNamespace(
        retained_job=lambda job_id: job if job_id == "job-1" else None,
        _outcome_saved=lambda _job_id: saved[0],
        _job_delivered=lambda j: job_runtime_module.ToolJobRuntime._job_delivered(runtime, j),  # type: ignore[arg-type]
        _job_standing=lambda job_id: job_runtime_module.ToolJobRuntime._job_standing(runtime, job_id),  # type: ignore[arg-type]
    )
    monkeypatch.setattr(job_runtime_module, "get_background_runtime", lambda _paths: runtime)

    assert job_runtime_module.workflow_job_standing(paths, "job-1") == standing
    saved[0] = False
    assert job_runtime_module.workflow_job_standing(paths, "job-1") == "held"
    assert job_runtime_module.workflow_job_standing(paths, "job-2") == "absent"
    monkeypatch.setattr(job_runtime_module, "get_background_runtime", lambda _paths: None)
    assert job_runtime_module.workflow_job_standing(paths, "job-1") == "unknown"


@pytest.mark.asyncio
async def test_cancel_for_a_job_leaves_a_run_that_another_job_took(stack: WorkflowStack) -> None:
    """A job's cancel names the job: once a resume gave the run to another one, it ends nothing."""
    first = await _failed(stack)
    taken = json.loads(await stack.call("workflow_write", action="resume", run_id=first["run_id"]))
    await stack.until(lambda: stack.store.get_run(stack.run_id).attempt == 2)

    left = await stack.engine.cancel(stack.run_id, reason="The run's job was cancelled.", owner=first["job_id"])

    assert (left.state, left.job_id, stack.attempt.state) == (
        WorkflowRunState.RUNNING,
        taken["job_id"],
        ScriptRunState.RUNNING,
    )


@pytest.mark.asyncio
async def test_cancelled_resume_that_never_took_the_run_leaves_it_to_the_job_that_did(
    stack: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A job cancels the run only while the run is its own."""
    first = await _failed(stack)
    slow: list[str] = []
    never, reopen = asyncio.Event(), stack.engine.reopen

    async def held(*args: Any, **options: Any) -> tuple[WorkflowRun, bool]:  # noqa: ANN401
        slow.append(options["job_id"])
        if options["job_id"] == slow[0]:
            await never.wait()
        return await reopen(*args, **options)

    monkeypatch.setattr(stack.engine, "reopen", held)
    late = json.loads(await stack.call("workflow_write", action="resume", run_id=first["run_id"]))
    await stack.until(lambda: slow)
    taken = json.loads(await stack.call("workflow_write", action="resume", run_id=first["run_id"]))
    await stack.until(lambda: stack.store.get_run(stack.run_id).attempt == 2)

    await stack.jobs.cancel(late["job_id"], owner=stack.context.execution_identity, depth=0)
    await wait_for_status(stack.jobs, late["job_id"], "cancelled")

    run = stack.store.get_run(stack.run_id)
    assert (run.state, run.job_id, stack.attempt.state) == (
        WorkflowRunState.RUNNING,
        taken["job_id"],
        ScriptRunState.RUNNING,
    )


@pytest.mark.asyncio
async def test_resume_call_that_is_delivered_again_returns_the_job_it_started(stack: WorkflowStack) -> None:
    """The same call names the same job, also after that job took the run: nothing is refused and nothing starts twice."""
    first = await _failed(stack)

    once = json.loads(await stack.call("workflow_write", action="resume", run_id=first["run_id"], call_id="call-2"))
    await stack.until(lambda: stack.store.get_run(stack.run_id).attempt == 2)
    again = json.loads(await stack.call("workflow_write", action="resume", run_id=first["run_id"], call_id="call-2"))

    assert (again["job_id"], again["run_id"]) == (once["job_id"], first["run_id"])
    assert (stack.store.get_run(stack.run_id).attempt, len(stack.scripts.launched)) == (2, 2)


@pytest.mark.asyncio
async def test_resume_waits_until_the_runs_last_job_has_ended(
    stack: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A job that still has the run's last report to deliver keeps the run: a resume now would take that report away."""
    handle = await _started(stack)
    entered, release = asyncio.Event(), asyncio.Event()
    delivery = stack.engine.delivery

    async def hold_delivery(run: WorkflowRun) -> str:
        entered.set()
        await release.wait()
        return await delivery(run)

    monkeypatch.setattr(stack.engine, "delivery", hold_delivery)
    try:
        await stack.finish_attempt(result="the first report")
        await asyncio.wait_for(entered.wait(), timeout=SETTLE_TIMEOUT_SECONDS)
        refusal = await _refused(stack, "workflow_write", action="resume", run_id=handle["run_id"])
        assert refusal == f"Run {handle['run_id']} is still delivering its report. Try again in a moment."
        assert stack.store.get_run(stack.run_id).result == "the first report"
    finally:
        release.set()
    await _ended_job(stack, handle["job_id"])


@pytest.mark.asyncio
async def test_resume_of_a_run_that_still_runs_is_refused_and_admits_no_job(stack: WorkflowStack) -> None:
    """The model reads the sentence that says what to do first, and the run goes on untouched."""
    handle = await _started(stack)

    refusal = await _refused(stack, "workflow_write", action="resume", run_id=handle["run_id"])

    assert refusal == f"Run {handle['run_id']} is still running. Cancel it first."
    assert [job.job_id for job in stack.jobs.retained_jobs()] == [handle["job_id"]]
    assert len(stack.scripts.launched) == 1


@pytest.mark.asyncio
async def test_resume_is_refused_before_any_job_for_a_wrong_call_two_sources_or_another_owner(
    stack: WorkflowStack,
) -> None:
    """A refused resume starts nothing and leaves the run as it ended."""
    handle = await _failed(stack)
    run_id = handle["run_id"]

    assert (
        await _refused(stack, "workflow_write", action="resume", run_id=run_id, rerun=["n9"])
        == f"Run {run_id} has no call n9."
    )
    assert await _refused(stack, "workflow_write", action="resume", run_id=run_id, source=SCRIPT, path="wf.py") == (
        "Give at most one of source or path."
    )
    assert await _refused(stack, "workflow_write", action="resume", context=_other_requester(stack), run_id=run_id) == (
        _UNKNOWN.format(run_id)
    )
    assert stack.store.get_run(run_id).state is WorkflowRunState.FAILED
    assert [job.job_id for job in stack.jobs.retained_jobs()] == [handle["job_id"]]


@pytest.mark.asyncio
async def test_resume_runs_an_edited_script_and_the_calls_rerun_names(stack: WorkflowStack) -> None:
    """`source` replaces the script the next attempt runs, and `rerun` makes a saved call run again."""
    handle = await _failed(stack)
    edited = "def main(args):\n    return 'edited'\n"

    await stack.call("workflow_write", action="resume", run_id=handle["run_id"], source=edited, rerun=["n1"])
    await stack.until(lambda: stack.store.get_run(stack.run_id).attempt == 2)

    assert stack.store.get_run(handle["run_id"]).source == edited
    assert await stack.result("@0", "tool", tool_args("counter", "append", line="a")) == "appended"
    assert stack.counting_tool.lines == ["a", "a"]


@pytest.mark.asyncio
@pytest.mark.parametrize("legacy", [False, True], ids=["current", "legacy"])
@pytest.mark.parametrize("superseded", [False, True], ids=["owner", "past-claim"])
async def test_replay_of_expired_resume_does_not_rerun_a_node(
    stack: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
    superseded: bool,
    legacy: bool,
) -> None:
    """A run remembers which resume calls took it even after their jobs expire, with either ID format."""
    run_id = (await _failed(stack))["run_id"]
    options = {"action": "resume", "run_id": run_id, "call_id": "one-resume", "rerun": ["n1"]}
    with monkeypatch.context() as patch:
        if legacy:
            patch.setattr(job_execution, "JOB_ID_LENGTH", 64)
        handle = json.loads(await stack.call("workflow_write", **options))
    digest = legacy_call_job_id if legacy else call_job_id
    job_id = digest(stack.context.execution_identity, "run", "one-resume")
    assert handle["job_id"] == job_id
    await stack.until(lambda: stack.store.get_run(run_id).attempt == 2)
    assert await stack.result("@0", "tool", tool_args("counter", "append", line="a")) == "appended"
    await stack.finish_attempt(result="resumed")

    async def source_finished(job: BackgroundJob) -> bool:
        return job.job_id == job_id

    async with asyncio.timeout(SETTLE_TIMEOUT_SECONDS):
        await wait_for_status(stack.jobs, job_id, "completed")
    expired = await stack.jobs.expire_ended(
        now=datetime.now(UTC) + timedelta(days=365),
        source_finished=source_finished,
    )
    assert [job.job_id for job in expired] == [job_id]

    if superseded:
        later = json.loads(await stack.call("workflow_write", action="resume", run_id=run_id))
        await stack.until(lambda: stack.store.get_run(run_id).attempt == 3)
        await stack.finish_attempt(result="resumed again")
        assert (await _ended_job(stack, later["job_id"])).status == "completed"
        assert stack.store.get_run(run_id).claims[job_id] is None

    replayed = json.loads(await stack.call("workflow_write", **options))
    assert (replayed["job_id"], replayed["run_id"]) == (job_id, run_id)
    job = await _ended_job(stack, job_id)
    delivery = await stack.collect(job, envelope=True)
    if superseded:
        assert (job.status, delivery) == ("failed", f"Run {run_id} was resumed by another call.")
    else:
        assert job.status == "completed"
        envelope = json.loads(str(delivery))
        assert (envelope["run_id"], envelope["runtime"]["status"], envelope["report"]) == (
            run_id,
            "completed",
            "resumed",
        )
    assert stack.store.get_run(run_id).attempt == (3 if superseded else 2)
    assert stack.counting_tool.lines == ["a", "a"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("source", "error"),
    [
        ("def main(args):\n    return )\n", "SyntaxError on line 2: unmatched ')'"),
        (
            'def main():\n    return "ok"\nARGS = {"topic": "Report topic"}\n',
            "main must accept one positional argument",
        ),
        ("def main():\n    return 1\ndef helper():\n    pass\n", "main must accept one positional argument"),
    ],
    ids=["syntax", "trailing-args", "trailing-helper"],
)
async def test_preflight_of_an_edited_resume_leaves_the_run_unchanged(
    stack: WorkflowStack,
    source: str,
    error: str,
) -> None:
    """Invalid edits cannot replace a completed run's source, report, or saved calls."""
    handle = await _started(stack)
    await stack.result("@0", "tool", tool_args("counter", "text", size=3))
    await stack.finish_attempt(result="original report")
    await _ended_job(stack, handle["job_id"])
    old = stack.store.get_run(stack.run_id)
    old_nodes = stack.store.nodes(stack.run_id)
    assert old.result == "original report"
    path = stack.context.agent_workspace_root(create=True) / "invalid.py"
    path.write_text(source, encoding="utf-8")

    refusal = await _refused(stack, "workflow_write", action="resume", run_id=old.run_id, path=path.name, rerun=["n1"])
    assert error in refusal
    assert stack.store.get_run(old.run_id) == old
    assert stack.store.nodes(old.run_id) == old_nodes
    assert [job.job_id for job in stack.jobs.retained_jobs()] == [handle["job_id"]]
    assert len(stack.scripts.launched) == 1


@pytest.mark.asyncio
async def test_refused_admission_of_a_resume_leaves_the_run_as_it_ended(stack: WorkflowStack) -> None:
    """A resume whose job is not admitted starts no process, and the run can be resumed later."""
    handle = await _failed(stack)
    stack.refuse_admission()

    with pytest.raises(CallFailed, match="not available"):
        await stack.call("workflow_write", action="resume", run_id=handle["run_id"])

    run = stack.store.get_run(handle["run_id"])
    assert (run.state, run.attempt, len(stack.scripts.launched)) == (WorkflowRunState.FAILED, 1, 1)


@pytest.mark.asyncio
async def test_inline_resume_waits_for_the_run_and_returns_its_report(stack: WorkflowStack) -> None:
    """Where the call cannot be a job, it waits for the resumed run as an inline start does."""
    handle = await _failed(stack)

    call = asyncio.create_task(stack.call("workflow_write", action="resume", depth=1, run_id=handle["run_id"]))
    await stack.until(lambda: stack.store.get_run(stack.run_id).attempt == 2)
    await stack.finish_attempt(result="resumed")

    assert await _inline_report(call) == "resumed"


@pytest.mark.asyncio
async def test_an_inline_resume_that_is_cancelled_cancels_its_run(stack: WorkflowStack) -> None:
    """The engine's one rule for a run with no job: when its last waiting call leaves, the run stops."""
    handle = await _failed(stack)
    call = asyncio.create_task(stack.call("workflow_write", action="resume", depth=1, run_id=handle["run_id"]))
    await stack.until(lambda: stack.store.get_run(stack.run_id).attempt == 2)

    call.cancel()
    with pytest.raises(asyncio.CancelledError):
        await call

    assert stack.store.get_run(handle["run_id"]).state is WorkflowRunState.CANCELLED
    assert stack.script_store.get_run(stack.scripts.launched[-1].run_id).state is ScriptRunState.CANCELLED


@pytest.mark.asyncio
async def test_a_resumed_job_that_is_cancelled_cancels_the_run(stack: WorkflowStack) -> None:
    """The resumed run's job stops it as the first job did."""
    handle = await _failed(stack)
    resumed = json.loads(await stack.call("workflow_write", action="resume", run_id=handle["run_id"]))
    await stack.until(lambda: stack.store.get_run(stack.run_id).attempt == 2)

    await stack.jobs.cancel(resumed["job_id"], owner=stack.context.execution_identity, depth=0)
    await wait_for_status(stack.jobs, resumed["job_id"], "cancelled")

    assert stack.store.get_run(handle["run_id"]).state is WorkflowRunState.CANCELLED
    assert stack.script_store.get_run(stack.scripts.launched[-1].run_id).state is ScriptRunState.CANCELLED


@pytest.mark.asyncio
async def test_failed_run_delivers_the_error_tail(stack: WorkflowStack) -> None:
    """A failed run's job fails with the end of the script's traceback, so the agent can fix the script."""
    handle = await _started(stack)
    traceback = "Traceback (most recent call last):\n" + "x" * 6000 + "\nKeyError: 'tide'"

    await stack.end_attempt(ScriptRunState.FAILED, output=traceback)
    job = await _ended_job(stack, handle["job_id"])

    delivered = str(await stack.collect(job))
    assert job.status == "failed"
    assert delivered.endswith("KeyError: 'tide'")
    assert len(delivered.encode()) == 4096


@pytest.mark.asyncio
async def test_a_launch_that_is_refused_fails_the_run_and_its_job_with_the_reason(stack: WorkflowStack) -> None:
    """An admitted job whose script cannot start ends failed with why, and its run is not left starting."""
    stack.scripts.refuse_launch = ScriptRunManagerError("The worker backend refused the script.")

    handle = json.loads(await stack.call("workflow_write", action="start", source=SCRIPT))
    job = await _ended_job(stack, handle["job_id"])
    run = stack.store.get_run(handle["run_id"])

    assert job.status == "failed"
    assert await stack.collect(job) == "The worker backend refused the script."
    assert (run.state, run.attempt, run.error) == (WorkflowRunState.FAILED, 0, "The worker backend refused the script.")


@pytest.mark.asyncio
async def test_resume_after_a_refused_first_launch_is_not_fresh(
    stack: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A manual resume uses the reconnect handshake budget even if no attempt ever started."""
    launch = AsyncMock(wraps=stack.scripts.run)
    monkeypatch.setattr(stack.scripts, "run", launch)
    stack.scripts.refuse_launch = ScriptRunManagerError("The worker backend refused the script.")

    handle = json.loads(await stack.call("workflow_write", action="start", source=SCRIPT))
    await _ended_job(stack, handle["job_id"])
    run_id = handle["run_id"]
    failed = stack.store.get_run(run_id)
    assert (failed.state, failed.attempt) == (WorkflowRunState.FAILED, 0)

    stack.scripts.refuse_launch = None
    await stack.call("workflow_write", action="resume", run_id=run_id)
    await stack.until(lambda: stack.store.get_run(run_id).state is WorkflowRunState.RUNNING)

    assert [call.kwargs["fresh_attempt"] for call in launch.await_args_list] == [True, False]


@pytest.mark.asyncio
async def test_ninth_top_level_run_is_refused_and_nested_runs_do_not_count(stack: WorkflowStack) -> None:
    """Eight live top-level runs of one requester and agent are the limit; a run inside another is not one of them."""
    for _ in range(7):
        await _started(stack)
    nested = await _inline(stack, runs=8)
    [inline] = [run for run in stack.store.list_runs() if (run.origin_job_id or "").startswith("inline:")]
    set_run(stack.store, inline.run_id, parent_run_id=stack.run_id, parent_node_key="@0")

    eighth = await _started(stack)
    ninth = await _refused(stack, "workflow_write", action="start", source=SCRIPT)

    assert ninth == "You have 8 workflow runs in progress, the limit. Wait for one to end or cancel one."
    assert len(stack.scripts.launched) == 9
    await stack.call("workflow_write", action="cancel", run_id=eighth["run_id"])
    assert json.loads(await stack.call("workflow_write", action="start", source=SCRIPT))["run_id"].startswith("wf-")
    nested.cancel()


@pytest.mark.asyncio
async def test_a_start_waits_for_the_stores_writer_off_the_event_loop(stack: WorkflowStack) -> None:
    """While another write holds the database, the start waits on a thread and the loop goes on serving others."""
    loop = asyncio.get_running_loop()
    writer = sqlite3.connect(stack.store.database_path, isolation_level=None)
    writer.execute("BEGIN IMMEDIATE")
    try:
        began = loop.time()
        call = asyncio.create_task(stack.call("workflow_write", action="start", source=SCRIPT))
        for _ in range(10):
            await asyncio.sleep(0.01)
        waited = loop.time() - began
    finally:
        writer.execute("ROLLBACK")
        writer.close()

    assert waited < 1
    assert json.loads(await asyncio.wait_for(call, SETTLE_TIMEOUT_SECONDS))["run_id"].startswith("wf-")


@pytest.mark.asyncio
async def test_get_workflow_reports_the_state_counts_failed_calls_and_nodes(stack: WorkflowStack) -> None:
    """One read tells the agent where the run stands and which calls failed, and `nodes` picks which calls it lists."""
    handle = await _started(stack, title="Count things", max_cost_usd=2)
    await stack.result("@0", "tool", tool_args("counter", "text", size=3), {"phase": "Count"})
    with pytest.raises(Exception, match="The counter failed"):
        await stack.result("@1", "tool", tool_args("counter", "fail"))

    status = json.loads(await stack.call("workflow_read", action="get", run_id=handle["run_id"]))
    everything = json.loads(
        await stack.call("workflow_read", action="get", run_id=handle["run_id"], nodes="all", include_source=True),
    )
    failed = json.loads(await stack.call("workflow_read", action="get", run_id=handle["run_id"], nodes="failed"))

    run = stack.store.get_run(stack.run_id)
    assert "source" not in status
    assert status["logs"] == []
    assert (status["started_at"], status["ended_at"]) == (run.created_at, None)
    assert (status["max_cost_usd"], status["runtime_seconds_left"]) == (2, run.runtime_seconds_left)
    assert (status["title"], status["status"], status["attempt"]) == ("Count things", "running", 1)
    assert status["counts"] == {"completed": 1, "indeterminate": 1}
    assert status["waiting"] == []
    assert status["nodes"] == []
    [failure] = status["failed"]
    # A tool that raised after it was invoked may have had its effect: its call is not one to run again unasked.
    assert (failure["id"], failure["label"], failure["error"]["kind"]) == ("n2", "counter.fail", "indeterminate")
    assert [(node["id"], node["kind"], node["status"]) for node in everything["nodes"]] == [
        ("n1", "tool", "completed"),
        ("n2", "tool", "indeterminate"),
    ]
    assert [node["id"] for node in failed["nodes"]] == ["n2"]
    assert everything["source"] == SCRIPT
    first = everything["nodes"][0]
    assert (first["attempt"], first["generation"], first["cached"], first["phase"], first["preview"]) == (
        1,
        1,
        False,
        "Count",
        "xxx",
    )


@pytest.mark.asyncio
async def test_node_timing_agrees_in_list_and_detail_views(stack: WorkflowStack) -> None:
    """Stored timestamps describe settled, immediate and still-active nodes in every list that includes them."""
    await _started(stack)
    await stack.result("@0", "tool", tool_args("counter", "text", size=3))
    await stack.submit("@1", "error", {"type": "ValueError", "message": "invalid"})
    entered, release = asyncio.Event(), asyncio.Event()

    async def hold_running_tool() -> None:
        entered.set()
        await release.wait()

    stack.counting_tool.after_effect = hold_running_tool
    pending = await stack.submit("@2", "tool", tool_args("counter", "append", line="waiting"))
    read = partial(stack.call, "workflow_read", run_id=stack.run_id)

    try:
        async with asyncio.timeout(SETTLE_TIMEOUT_SECONDS):
            await entered.wait()
        settled, immediate, active = json.loads(await read(action="get", nodes="all"))["nodes"]
        [listed_active] = json.loads(await read(action="get", nodes="active"))["nodes"]
        [listed_failed] = json.loads(await read(action="get", nodes="failed"))["nodes"]
        assert (listed_active["id"], listed_failed["id"]) == (active["id"], immediate["id"])
        for summary in (settled, immediate, active, listed_active, listed_failed):
            node_id = summary["id"]
            detail = json.loads(await read(action="node", node_id=node_id))
            stored = stack.store.node_by_id(stack.run_id, node_id)
            assert stored is not None
            assert summary["started_at"] == detail["started_at"] == stored.started_at
            assert summary["ended_at"] == detail["ended_at"] == stored.ended_at
            assert summary["duration_seconds"] == detail["duration_seconds"]
            assert summary["runtime"] == detail["runtime"]

        assert isinstance(settled["duration_seconds"], float)
        assert settled["duration_seconds"] >= 0.0
        assert immediate["started_at"] == immediate["ended_at"]
        assert immediate["duration_seconds"] == 0.0
        assert active["runtime"]["status"] == "running"
        assert active["started_at"] is not None
        assert active["ended_at"] is None
        assert active["duration_seconds"] is None
    finally:
        release.set()
    await stack.settled(pending)


@pytest.mark.parametrize(
    ("started_at", "ended_at", "expected"),
    [
        ("2026-11-01T00:00:00Z", "2026-11-01T00:00:01.234567+00:00", 1.235),
        ("2026-11-01T00:00:00Z", "2026-11-01T00:00:00Z", 0.0),
        (None, "2026-11-01T00:00:00Z", None),
        ("2026-11-01T00:00:00Z", None, None),
        ("2026-11-01T00:00:01Z", "2026-11-01T00:00:00Z", 0.0),
        ("invalid", "2026-11-01T00:00:00Z", None),
        ("2026-11-01T00:00:00Z", "2026-11-01T00:00:00", None),
    ],
)
def test_duration_seconds(started_at: str | None, ended_at: str | None, expected: float | None) -> None:
    """Elapsed time is rounded, nonnegative, and absent when the timestamps cannot yield a duration."""
    assert duration_seconds(started_at, ended_at) == expected


@pytest.mark.asyncio
async def test_get_returns_only_the_current_attempts_log_tail(stack: WorkflowStack) -> None:
    """Script log lines and engine warnings are readable, even on a resumed run with prior logs."""
    handle = await _started(stack)
    run = stack.store.get_run(stack.run_id)
    stack.store.append_log(run.run_id, run.epoch, "First attempt")
    await stack.result("@0", "tool", tool_args("counter", "text", size=3))
    await stack.finish_attempt(result="done")
    await _ended_job(stack, handle["job_id"])

    resumed = json.loads(await stack.call("workflow_write", action="resume", run_id=run.run_id))
    await stack.until(lambda: stack.store.get_run(run.run_id).attempt == 2)
    run = stack.store.get_run(run.run_id)
    status = json.loads(await stack.call("workflow_read", action="get", run_id=run.run_id))
    assert status["logs"] == []
    for index in range(24):
        stack.store.append_log(run.run_id, run.epoch, f"Progress {index}")
    await stack.result("@0", "tool", tool_args("counter", "text", size=4))
    await stack.finish_attempt(result="done again")
    await _ended_job(stack, resumed["job_id"])

    status = json.loads(await stack.call("workflow_read", action="get", run_id=run.run_id))
    assert status["logs"][:-1] == [f"Progress {index}" for index in range(5, 24)]
    assert status["logs"][-1].startswith("Call n1 changed between attempts without a script edit.")
    assert status["ended_at"] == stack.store.get_run(run.run_id).finished_at


@pytest.mark.asyncio
async def test_node_inspection_returns_request_result_and_error(stack: WorkflowStack) -> None:
    """Inspect completed and indeterminate nodes by display ID, with a bounded result for long output."""
    await _started(stack)
    asked = tool_args("counter", "text", size=3)
    await stack.result("@0", "tool", asked, {"phase": "Count"})
    with pytest.raises(NodeFailed, match="The counter failed"):
        await stack.result("@1", "tool", tool_args("counter", "fail"))
    await stack.result("@2", "tool", tool_args("counter", "text", size=20_000, note="q" * 20_000))

    node = partial(stack.call, "workflow_read", action="node", run_id=stack.run_id)
    completed = json.loads(await node(node_id="n1"))
    assert (completed["id"], completed["kind"], completed["state"], completed["phase"]) == (
        "n1",
        "tool",
        "completed",
        "Count",
    )
    assert (completed["attempt"], completed["generation"], completed["cached"]) == (1, 1, False)
    assert (completed["request"], completed["result"], completed["links"]) == (asked, "xxx", {})
    assert "truncated_fields" not in completed
    assert "hint" not in completed
    workspace = stack.context.agent_workspace_root(create=True)
    read = _wrapped_node_reader(stack, ToolOutputFilePolicy(workspace))
    with tool_runtime_context(stack.context):
        assert json.loads(await read(node_id="n1")) == completed
    failed = json.loads(await node(node_id="n2"))
    assert failed["state"] == failed["error"]["kind"] == "indeterminate"
    assert "The counter failed" in failed["error"]["message"]
    assert failed["request"] == tool_args("counter", "fail")
    large = json.loads(await node(node_id="n3"))
    assert large["result"].startswith("xxx")
    assert large["request"].startswith('{"toolkit":"counter"')
    assert large["truncated_fields"] == ["request", "result"]
    assert "hint" not in large
    for preview in (large["request"], large["result"]):
        assert preview.endswith("... [truncated]")
        assert len(preview) == 8_192
    with pytest.raises(CallFailed, match="has no call n4"):
        await node(node_id="n4")


@pytest.mark.asyncio
async def test_node_inspection_keeps_internal_fork_cut_private(stack: WorkflowStack) -> None:
    """The bounded inline preview and the full export share the public request projection."""
    await _started(stack)
    await stack.result("@0", "session", {"name": "root"})
    await stack.result("@1", "session", {"name": "branch", "fork": "@0", "turn": 0})
    stored = stack.store.get_node(stack.run_id, "@1")
    assert stored is not None
    assert "fork" in stored.request
    detail = json.loads(await stack.call("workflow_read", action="node", run_id=stack.run_id, node_id="n2"))
    assert detail["request"] == {"name": "branch", "model": "default"}


@pytest.mark.asyncio
async def test_node_inspection_reads_usage_without_the_run_summary(
    stack: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A single-node read only needs accounting for its current generation."""
    await _started(stack)
    await stack.result("@0", "tool", tool_args("counter", "text", size=3))
    stack.store.add_usage(stack.run_id, "@0", 1, 2, 1, {"input_tokens": 10, "cost_usd": 0.25})
    stack.store.add_usage(stack.run_id, "@0", 2, 1, 2, {"input_tokens": 100, "cost_usd": 0.50})

    def unexpected_summary(*_args: object, **_kwargs: object) -> None:
        msg = "Single-node inspection must not scan the run ledger"
        raise AssertionError(msg)

    monkeypatch.setattr(stack.store, "usage_summary", unexpected_summary)
    detail = json.loads(await stack.call("workflow_read", action="node", run_id=stack.run_id, node_id="n1"))
    assert detail["runtime"]["cost_usd"] == 0.25


@pytest.mark.asyncio
async def test_node_inspection_clips_long_error_messages_without_losing_the_kind(stack: WorkflowStack) -> None:
    """The error kind survives while the owner's inspection gets a bounded message."""
    await _started(stack)
    receipt = await stack.submit("@0", "error", {"type": "ValueError", "message": "x" * 20_000})

    result = json.loads(await stack.call("workflow_read", action="node", run_id=stack.run_id, node_id=receipt.id))

    assert result["state"] == "failed"
    error = result["error"]
    assert error["kind"] == "error"
    assert error["message"].startswith("ValueError: xxx")
    assert error["message"].endswith("... [truncated]")
    assert len(error["message"]) == 8_192
    assert result["truncated_fields"] == ["request", "error.message"]


@pytest.mark.asyncio
async def test_node_inspection_preserves_null_when_there_is_no_inline_preview(stack: WorkflowStack) -> None:
    """A file-backed result with no stored preview remains null, without opening the file."""
    await _started(stack)
    await stack.result("@0", "tool", tool_args("counter", "text", size=3))
    with stack.store.write_transaction() as connection:
        connection.execute(
            "UPDATE workflow_nodes SET result_json = 'null', result_file = 'result.json' WHERE run_id = ? AND seq = 1",
            (stack.run_id,),
        )

    text = await stack.call("workflow_read", action="node", run_id=stack.run_id, node_id="n1")

    preview = json.loads(text)
    assert preview["result"] is None
    assert preview["truncated_fields"] == ["result"]
    assert "hint" not in preview
    assert text.startswith('{\n  "id": "n1",')

    workspace = stack.context.agent_workspace_root(create=True)
    read = _wrapped_node_reader(stack, ToolOutputFilePolicy(workspace, auto_save_threshold_bytes=1))
    with tool_runtime_context(stack.context):
        receipt = (await read(node_id="n1"))["mindroom_tool_output"]
    assert receipt["auto_saved"] is True
    saved = json.loads((workspace / receipt["path"]).read_text(encoding="utf-8"))
    assert saved == preview | {
        "hint": 'Pass mindroom_output_path="..." to save the full untruncated node payload as JSON.',
    }


def _wrapped_node_reader(stack: WorkflowStack, policy: ToolOutputFilePolicy) -> partial[Any]:
    toolkit = adapt_toolkit(WorkflowTools(stack.context.config), key="workflow")
    read = next(fn for fn in toolkit.functions if fn.name == "workflow_read")
    return partial(with_output_files(read, policy).entrypoint, action="node", run_id=stack.run_id)


async def _stored_inspection_node(
    stack: WorkflowStack,
    result: object,
    error: dict[str, object] | None = None,
) -> WorkflowNode:
    await _started(stack)
    run = stack.store.get_run(stack.run_id)
    node = WorkflowNode(
        run_id=run.run_id,
        attempt=run.attempt,
        key="@0",
        kind="tool",
        lane="",
        idx=0,
        digest="digest",
        request=tool_args("sample", "inspect", items=[{"text": "é" * 9_000, "count": 2}]),
        state=WorkflowNodeState.COMPLETED if error is None else WorkflowNodeState.FAILED,
        result=result,
        error=error,
        links={"job_id": "job-1"},
    )
    return stack.store.put_node(node, run.epoch)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("result", "error"),
    [
        ({"items": [True, None, "é" * 9_000]}, None),
        (42, None),
        ("null", None),
        (None, None),
        (None, {"kind": "error", "message": "é" * 9_000}),
    ],
    ids=["spill", "number", "string", "null", "error"],
)
async def test_node_inspection_exports_full_typed_payload(
    stack: WorkflowStack,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    result: object,
    error: dict[str, object] | None,
) -> None:
    """An explicit path exports the full stored request and result or error, not their previews."""
    monkeypatch.setattr(store_module, "_MAX_INLINE_RESULT_BYTES", 1024)
    node = await _stored_inspection_node(stack, result, error)
    assert (node.result_file is not None) == isinstance(result, dict)
    read = _wrapped_node_reader(stack, ToolOutputFilePolicy(tmp_path))

    with tool_runtime_context(stack.context):
        receipt = (await read(node_id=f"n{node.seq}", mindroom_output_path="node.json"))["mindroom_tool_output"]

    assert (receipt["status"], receipt["path"]) == ("saved_to_file", "node.json")
    detail = json.loads((tmp_path / receipt["path"]).read_text(encoding="utf-8"))
    inline = json.loads(await stack.call("workflow_read", action="node", run_id=stack.run_id, node_id=f"n{node.seq}"))
    assert detail["runtime"] == inline["runtime"]
    assert (detail["id"], detail["state"], detail["request"], detail["links"]) == (
        f"n{node.seq}",
        node.state.value,
        node.request,
        node.links,
    )
    if error is None:
        assert detail["result"] == result
        assert "error" not in detail
    else:
        assert detail["error"] == node.error == error
        assert "result" not in detail
    assert "truncated_fields" not in detail
    assert "hint" not in detail


@pytest.mark.asyncio
async def test_node_inspection_exports_spill_without_padding_past_the_byte_limit(
    stack: WorkflowStack,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A typed spill that fits the export cap must not be rejected because of indentation."""
    monkeypatch.setattr(store_module, "_MAX_INLINE_RESULT_BYTES", 1024)
    result = {"rows": [[index, True, None] for index in range(500)]}
    node = await _stored_inspection_node(stack, result)
    max_bytes = 30_000
    assert node.result_file is not None
    assert (stack.store.directory / node.result_file).stat().st_size <= max_bytes
    read = _wrapped_node_reader(stack, ToolOutputFilePolicy(tmp_path, max_bytes=max_bytes))

    with tool_runtime_context(stack.context):
        receipt = (await read(node_id=f"n{node.seq}", mindroom_output_path="node.json"))["mindroom_tool_output"]

    assert receipt["status"] == "saved_to_file", receipt
    saved = (tmp_path / "node.json").read_bytes()
    detail = json.loads(saved)
    assert detail["result"] == result
    assert len(saved) <= max_bytes < len(json.dumps(detail, indent=2, ensure_ascii=False).encode())


@pytest.mark.asyncio
@pytest.mark.parametrize("problem", ["missing", "corrupt", "oversized"])
async def test_node_inspection_refuses_unreadable_or_oversized_spills(
    stack: WorkflowStack,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    problem: str,
) -> None:
    """A failed spill read does not leak its path or publish a partial export."""
    monkeypatch.setattr(store_module, "_MAX_INLINE_RESULT_BYTES", 1024)
    node = await _stored_inspection_node(stack, {"items": ["x" * 20_000]})
    assert node.result_file is not None
    spill = stack.store.directory / node.result_file
    max_bytes = 30_000
    match = "could not be read"
    if problem == "missing":
        spill.unlink()
    elif problem == "corrupt":
        spill.write_bytes(b"not JSON")
    else:
        max_bytes = 19_000
        match = "exceeds the output size limit"
        monkeypatch.setattr(type(stack.store), "whole_result", lambda *_: pytest.fail("oversized spill was read"))
    read = _wrapped_node_reader(stack, ToolOutputFilePolicy(tmp_path, max_bytes=max_bytes))

    with tool_runtime_context(stack.context), pytest.raises(store_module.WorkflowRunStoreError, match=match) as caught:
        await read(node_id=f"n{node.seq}", mindroom_output_path="node.json")

    assert node.result_file not in str(caught.value)
    assert not (tmp_path / "node.json").exists()


@pytest.mark.usefixtures("enforce_turn_authorization")
def test_a_workflow_job_is_granted_while_the_agent_has_the_toolkit_and_the_requester_has_access(
    stack: WorkflowStack,
) -> None:
    """The job kind's own check: the owner agent still has `workflow`, and the requester may still talk to it."""
    config = with_responder_access(stack.context.config, "watcher", users=["@alice:example.test"])
    paths = stack.context.runtime_paths
    coordinator = ToolJobRuntimeCoordinator(
        runtime_paths=paths,
        config_provider=lambda: config,
        bot_provider=lambda _name: None,
        agent_reply_memberships=AgentReplyMembershipIndex(),
        journal_provider=partial(tool_job_journal, paths.storage_root),
    )
    job = BackgroundJob(
        job_id="job-1",
        owner=stack.context.execution_identity,
        tool_name="workflow",
        depth=0,
        kind="workflow",
        toolkit_name="workflow",
        adapter={"workflow_job": "job-1", "workflow": "wf-" + "c" * 32},
    )

    assert coordinator._grant(job) == "allowed"
    assert coordinator._grant(replace(job, owner=replace(job.owner, requester_id="@bob:example.test"))) == "denied"
    config.agents["watcher"].tools = ["counter", "shell"]
    assert coordinator._grant(job) == "denied"


@pytest.mark.asyncio
async def test_workflow_help_teaches_the_sdk_and_lists_available_agents_models_and_scripts(
    stack: WorkflowStack,
) -> None:
    """Workflow authoring offers the model choices up front and keeps the full guide on demand."""
    config, room_id = stack.context.config, stack.context.room_id
    config.agents["watcher"].delegate_to = ["helper"]
    config.agents["watcher"].model = "opus"
    config.agents |= {
        "helper": AgentConfig(display_name="Helper"),
        "roommate": AgentConfig(display_name="Roommate", rooms=[room_id]),
        "elsewhere": AgentConfig(display_name="Elsewhere", rooms=["!other:example.test"]),
    }
    levels = {"levels": ["low", "high"], "default": "low"}
    config.models = {
        "opus": ModelConfig(
            provider="anthropic",
            id="test-opus",
            reasoning=levels,
            context_window=200_000,
            pricing=ModelPricing(
                input=2,
                output=8,
                cache_read=0.2,
                cache_write=2.5,
                tiers=[ModelPricingTier(above_input_tokens=100_000, input=4, output=12, cache_read=0.4, cache_write=5)],
            ),
        ),
        "haiku": ModelConfig(provider="anthropic", id="test-haiku"),
    }
    toolkit = WorkflowTools(config, "watcher", room_id, stack.context.runtime_paths)
    functions = {function.name: function for function in adapt_toolkit(toolkit, key="workflow").functions}
    write_description = functions["workflow_write"].description or ""
    read_description = functions["workflow_read"].description or ""

    workspace = stack.context.agent_workspace_root(create=True)
    (workspace / "workflows").mkdir()
    (workspace / "workflows" / "daily.py").write_text(
        '"""Daily report."""\nARGS = {"topic": "Report topic"}\n' + SCRIPT,
        encoding="utf-8",
    )
    guide = await stack.call("workflow_read", action="help")

    choices = (
        "haiku (test-haiku): unknown ctx, unknown rates; "
        "opus[*low|high] (test-opus) [self-copy default]: 200k ctx, 2/8/0.2/2.5, >100k: 4/12/0.4/5 "
        "(rates in USD/1M tokens: input/output/cache-read/cache-write)."
    )
    catalog = f"(append @<level> for reasoning effort; * = default): {choices}"
    source_description = functions["workflow_write"].parameters["properties"]["source"]["description"]
    assert source_description.endswith(f"\nAvailable models {catalog}")
    assert "shell(cmd) -> .ok, .exit_code, .output." in write_description
    assert all(action in write_description for action in ("`start`", "`resume`", "`cancel`", "`save`"))
    assert "SDK:" not in write_description + read_description
    assert choices not in write_description + read_description
    assert all(
        f"{name}(" in guide
        for name in (
            "agent",
            "spawn",
            "foreach",
            "parallel",
            "ask_user",
            "shell",
            "tool",
            "phase",
            "log",
            "status",
            "run",
            "send",
            "inbox",
            "state.get",
            "state.get_versioned",
            "state.set",
            "now",
            "random",
        )
    )
    assert all(
        option in guide
        for option in (
            "timeout=3600",
            "tail=2000",
            "sandbox=True",
            "mount_dir=",
            "name labels the command",
            "workdir=None",
            "expected_version=...",
        )
    )
    assert "[a-z0-9][a-z0-9_-]{0,63}" in guide
    for contract in ("i in e.errors", "e.errors.items()", "Exit code N", "Output:", "Stderr:", "2>/dev/null"):
        assert contract in guide
    assert 'tool("filesystem.write_file", path=..., content=json.dumps(value, indent=2))' in guide
    assert "3-6 word" in guide
    assert f"\nModels {catalog}\n" in guide
    assert "Agents you can run with agent_name=: helper, roommate." in guide
    assert "elsewhere" not in guide
    assert all(value in guide for value in ("daily", "Daily report.", "Report topic"))
    assert set(functions["workflow_read"].parameters["properties"]) == {
        "action",
        "run_id",
        "nodes",
        "messages",
        "node_id",
        "include_source",
    }
    assert functions["workflow_read"].parameters["required"] == ["action"]
    assert set(functions["workflow_write"].parameters["properties"]) == {
        "action",
        "run_id",
        "source",
        "path",
        "name",
        "args",
        "title",
        "max_concurrent",
        "max_cost_usd",
        "rerun",
        "description",
        "message",
        "reason",
        "node_id",
        "attempt",
    }
    assert functions["workflow_write"].parameters["required"] == ["action"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "models",
    [None, {}, {"fast": ModelConfig(provider="anthropic", id="claude-haiku-5-5")}],
    ids=["no-config", "no-models", "configured-model"],
)
async def test_workflow_write_source_offers_models_only_when_configured(models: dict[str, ModelConfig] | None) -> None:
    """Only the source parameter description grows, and only when the runtime config supplies models."""
    runtime_config = Config(models=models) if models is not None else None
    toolkit = WorkflowTools(runtime_config=runtime_config)
    base_toolkit = WorkflowTools()
    base_write = toolkit_offers(base_toolkit, "workflow_write")
    write = toolkit_offers(toolkit, "workflow_write")
    source = write.parameters["properties"]["source"]

    assert write.description == base_write.description
    assert write.description is not None
    assert 'Call workflow_read(action="help")' in write.description
    assert "available agents and models." in write.description
    assert (
        toolkit_offers(toolkit, "workflow_read").description
        == toolkit_offers(base_toolkit, "workflow_read").description
    )
    help_text = await toolkit.workflow_read(action="help")
    if models:
        assert (
            "For agent(..., model=...), use a configured name or name@level, not the ID in parentheses."
            in source["description"]
        )
        choice = "fast (claude-haiku-5-5): unknown ctx, unknown rates."
        assert source["description"].endswith(f"\nAvailable models: {choice}")
        assert f"\nModels: {choice}\n" in help_text
    else:
        assert source == base_write.parameters["properties"]["source"]
        assert "\nModels: none configured.\n" in help_text


def test_workflow_write_description_fits_claude_code_with_a_large_model_catalog() -> None:
    """A large catalog stays in a copied source schema, outside Claude Code's 2048-character description limit."""
    models = {
        f"configured-model-{index:02d}": ModelConfig(provider="anthropic", id="claude-sonnet-5-5")
        for index in range(64)
    }
    base = toolkit_offers(WorkflowTools(), "workflow_write")
    base_source = dict(base.parameters["properties"]["source"])
    write = WorkflowTools(runtime_config=Config(models=models)).offered_function(base)

    assert write.description is not None
    assert len(write.description) <= 2048
    assert write.description == base.description
    assert base.parameters["properties"]["source"] == base_source
    catalog = write.parameters["properties"]["source"]["description"]
    assert len(catalog) > 2048
    assert all(f"{name} ({model.id})" in catalog for name, model in models.items())


def test_offered_workflow_description_example_is_valid_python(stack: WorkflowStack) -> None:
    """The rendered Python example block in the offered `workflow_write` tool description parses cleanly."""
    toolkit = WorkflowTools(stack.context.config, "watcher", stack.context.room_id, stack.context.runtime_paths)
    functions = {function.name: function for function in adapt_toolkit(toolkit, key="workflow").functions}
    description = functions["workflow_write"].description or ""
    start = description.index("    from mindroom.workflow import ")
    end = description.index("\n\nagent(task,", start)
    example = textwrap.dedent(description[start:end])

    assert 'agent_name=args.get("agent")' in example
    tree = ast.parse(example)
    assert any(isinstance(node, ast.FunctionDef) and node.name == "main" for node in tree.body)


@pytest.mark.asyncio
async def test_workflow_help_shows_how_to_change_a_running_workflow(stack: WorkflowStack) -> None:
    """Check live-control hints in the help and offered description, and parse the help's examples."""
    guide = await stack.call("workflow_read", action="help")
    live_help, _, _ = guide.partition("\nAdvanced workflow reference")
    for hint in (
        'action="steer"',
        "inbox()",
        'action="amend"',
        'action="skip"',
        'AgentError(kind="skipped")',
        "include_source=True",
        "amendments",
        "overtaken",
    ):
        assert hint in live_help

    examples = live_help.split("```python\n")[1:]
    assert len(examples) == 2
    for block in examples:
        source, closing_fence, _ = block.partition("```")
        assert closing_fence
        tree = ast.parse(source)
        assert any(isinstance(node, ast.FunctionDef) and node.name == "main" for node in tree.body)

    description = toolkit_offers(WorkflowTools(), "workflow_write").description or ""
    for hint in ("`steer`", "`amend`", "`skip`", "include_source=True", "`queued`", 'workflow_read(action="help")'):
        assert hint in description


@pytest.mark.asyncio
async def test_the_registered_toolkit_takes_its_limits_from_the_agents_tool_entry(stack: WorkflowStack) -> None:
    """An agent's `workflow` entry sets the limits, and `workflow_read` can write its answer to a workspace file."""
    context = stack.context
    toolkit = get_tool_by_name(
        "workflow",
        context.runtime_paths,
        tools=context.plugins.tools,
        runtime_config=context.config,
        tool_config_overrides={"max_concurrent_runs": 2, "max_runtime_hours": 0},
        tool_output_workspace_root=context.agent_workspace_root(create=True),
        worker_target=None,
    )
    functions = {function.name: function for function in adapt_toolkit(toolkit, key="workflow").functions}

    assert isinstance(toolkit, WorkflowTools)
    assert toolkit.limits == WorkflowLimits(max_concurrent_runs=2, max_runtime_hours=0)
    assert "Models: default (test-model): unknown ctx, unknown rates." in await toolkit.workflow_read(action="help")
    assert "mindroom_output_path" in functions["workflow_read"].parameters["properties"]
    assert "mindroom_output_path" not in functions["workflow_write"].parameters["properties"]
    assert functions["workflow_read"].offer_background_after is False
    assert functions["workflow_read"].offer_output_path is True
    assert functions["workflow_write"].offer_background_after is True
    assert functions["workflow_write"].offer_output_path is False


def test_workflow_toolkit_offers_expected_functions(stack: WorkflowStack) -> None:
    """The workflow toolkit exposes split `workflow_read` and `workflow_write` functions."""
    names = set(toolkit_function_names(WorkflowTools(stack.context.config)))

    assert names == {"workflow_read", "workflow_write"}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("fn_name", "kwargs", "expected_error"),
    [
        ("workflow_read", {"action": "get"}, "`run_id` is required for action='get'."),
        ("workflow_read", {"action": "node", "run_id": "wf-1"}, "`node_id` is required for action='node'."),
        ("workflow_read", {"action": "help", "include_source": True}, "cannot be used with action='help'."),
        ("workflow_write", {"action": "cancel"}, "`run_id` is required for action='cancel'."),
        ("workflow_write", {"action": "resume"}, "`run_id` is required for action='resume'."),
        ("workflow_write", {"action": "save", "run_id": "wf-1"}, "`name` is required for action='save'."),
        ("workflow_write", {"action": "save", "name": "flow"}, "`run_id` is required for action='save'."),
        (
            "workflow_write",
            {"action": "start", "source": SCRIPT, "run_id": "wf-1"},
            "cannot be used with action='start'.",
        ),
        (
            "workflow_write",
            {"action": "resume", "run_id": "wf-1", "max_concurrent": 4},
            "cannot be used with action='resume'.",
        ),
        ("workflow_read", {"action": "list", "run_id": "wf-1"}, "cannot be used with action='list'."),
        ("workflow_read", {"action": "list", "nodes": "all"}, "cannot be used with action='list'."),
        ("workflow_read", {"action": "list", "messages": True}, "cannot be used with action='list'."),
        (
            "workflow_write",
            {"action": "cancel", "run_id": "wf-1", "source": SCRIPT},
            "cannot be used with action='cancel'.",
        ),
        (
            "workflow_write",
            {"action": "save", "run_id": "wf-1", "name": "flow", "rerun": ["n1"]},
            "cannot be used with action='save'.",
        ),
    ],
)
async def test_workflow_validates_action_specific_parameters(
    stack: WorkflowStack,
    fn_name: str,
    kwargs: dict[str, object],
    expected_error: str,
) -> None:
    """Missing required parameters and cross-action parameters fail cleanly without launching a run."""
    refusal = await _refused(stack, fn_name, **kwargs)
    assert expected_error in refusal
    assert stack.store.list_runs() == []
    assert stack.scripts.launched == []


@pytest.mark.asyncio
async def test_workflow_read_and_write_reject_cross_boundary_actions(stack: WorkflowStack) -> None:
    """Direct Python calls still reject write actions on workflow_read and read actions on workflow_write."""
    from mindroom.workflow_runs.store import WorkflowRunStoreError  # noqa: PLC0415

    toolkit = WorkflowTools(stack.context.config)
    with pytest.raises(
        WorkflowRunStoreError,
        match=r"Unsupported workflow_read action 'start'.*Use workflow_write\(action='start'\) instead\.",
    ):
        await toolkit.workflow_read(action="start")  # type: ignore[arg-type]
    with pytest.raises(
        WorkflowRunStoreError,
        match=r"Unsupported workflow_write action 'list'.*Use workflow_read\(action='list'\) instead\.",
    ):
        await toolkit.workflow_write(action="list")  # type: ignore[arg-type]
    with pytest.raises(WorkflowRunStoreError, match=r"Unsupported workflow_read action 123\."):
        await toolkit.workflow_read(action=123)  # type: ignore[arg-type]
    assert await toolkit.managed_job("workflow_read", {"action": "get"}, job_id="j1", runtime=stack.jobs) is None
    assert await toolkit.managed_job("workflow_read", {"action": "start"}, job_id="j1", runtime=stack.jobs) is None
    assert await toolkit.managed_job("workflow_write", {"action": "cancel"}, job_id="j1", runtime=stack.jobs) is None


def test_workflow_default_wait_only_backgrounds_workflow_jobs_immediately(stack: WorkflowStack) -> None:
    """Workflow start/resume jobs use 0s wait; synchronous control actions and schema projection omit 0s."""
    from mindroom.tool_jobs.background_after import background_after_schema  # noqa: PLC0415
    from mindroom.tool_jobs.execution import _default_wait  # noqa: PLC0415

    toolkit = WorkflowTools(stack.context.config)
    functions = {fn.name: fn for fn in adapt_toolkit(toolkit, key="workflow").functions}
    write_fn = replace(functions["workflow_write"], registered_toolkit="workflow")
    read_fn = replace(functions["workflow_read"], registered_toolkit="workflow")
    assert _default_wait(write_fn) is None
    assert "description" not in background_after_schema(_default_wait(write_fn))
    assert _default_wait(write_fn, job_kind="workflow") == 0.0
    assert _default_wait(write_fn, job_kind="tool") is None
    assert _default_wait(read_fn, job_kind="workflow") is None


@pytest.mark.parametrize("with_models", [False, True])
@pytest.mark.parametrize("backend", [None, "docker", "kubernetes"])
def test_workflow_offers_resource_profile_only_for_supported_workers(
    tmp_path: Path,
    backend: str | None,
    *,
    with_models: bool,
) -> None:
    """Only supported workers advertise profiles, with or without a model catalog."""
    process = {} if backend is None else {"MINDROOM_WORKER_BACKEND": backend}
    paths = resolve_runtime_paths(config_path=tmp_path / "config.yaml", storage_path=tmp_path, process_env=process)
    models = {"default": ModelConfig(provider="openai", id="test-model")} if with_models else {}
    config = Config(defaults=DefaultsConfig(allow_shell_without_worker=True), models=models)
    function = toolkit_offers(WorkflowTools(config, runtime_paths=paths), "workflow_write")
    assert ("resource_profile" in function.parameters["properties"]) == (backend == "kubernetes")
    assert ("resource_profile" in (function.description or "")) == (backend == "kubernetes")
    assert function.parameters["required"] == ["action"]
    if backend != "kubernetes":
        assert function.parameters["additionalProperties"] is False
