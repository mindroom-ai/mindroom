"""Publish workflow spend on the replies that received it, rather than on the replies that started it."""

from __future__ import annotations

import asyncio
import json
from dataclasses import replace
from typing import TYPE_CHECKING, Any

import pytest
import pytest_asyncio

from mindroom.ai import ai_response
from mindroom.cancellation import request_task_cancel
from mindroom.config.models import ModelConfig, ModelPricing
from mindroom.constants import AI_RUN_METADATA_KEY, WORKFLOW_RECEIPT_PREFIX, subagent_sessions_dir
from mindroom.delegation.background import carried_job_cost
from mindroom.delegation.cost import SubagentCost, receiving_subagent_cost
from mindroom.delegation.state import DelegationChild
from mindroom.providers.identity import model_identity
from mindroom.reply_ai_run_progress import ReplyAiRunProgress
from mindroom.response_turn import TurnSinks
from mindroom.script_runs import manager
from mindroom.tool_jobs.follow_ups import follow_up_event
from mindroom.tool_jobs.results import ToolResultPayload, encode_result_payload
from mindroom.tool_jobs.runtime import BackgroundOutcome, _admitted_operation, held_workflow_jobs, saved_jobs
from mindroom.tool_system.runtime_context import tool_runtime_context
from mindroom.workflow_runs.models import WorkflowRunState
from mindroom.workflow_runs.store import InvocationCost, WorkflowRunStoreError
from tests.access_schema_support import with_responder_access
from tests.fakes.scripted_model import answer, calls, tool_call, usage
from tests.support.turn_mocks import make_turn_context
from tests.test_restart_turn_cost import (
    _FOLLOW_UP_ID,
    _collect,
    _job_conversation,
    _priced_bot,
    _register_cost_probe,  # noqa: F401 - pytest fixture
    _run_job_turn,
    _serve_jobs,
)
from tests.test_workflow_nested import _nested, _report
from tests.test_workflow_run_store import _run as workflow_run
from tests.test_workflow_tool import _inline, _started
from tests.tool_job_helpers import start_job, tool_job_runtime, wait_for_status
from tests.workflow_helpers import set_run, workflow_stack

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Sequence
    from pathlib import Path

    from mindroom.tool_jobs.runtime import BackgroundJob
    from tests.fakes.scripted_model import ScriptStep
    from tests.workflow_helpers import WorkflowStack

pytestmark = pytest.mark.asyncio
_SCRIPT = "def main(args):\n    return 'Report'\n"
# $0.002 per request on the test model.
_USAGE = usage(1000, 0)


@pytest_asyncio.fixture
async def stack(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[WorkflowStack]:
    """Real workflow, delegation, and job runtimes with scripted models and a fake script process."""
    monkeypatch.setattr(manager, "background_script_supervision_supported", lambda: True)
    with workflow_stack(
        tmp_path,
        extra_tools=("workflow",),
        other_agents=("helper",),
        delegate_to=("helper",),
        pricing=ModelPricing(input=2, output=8),
        require_approval=(),
    ) as stack:
        config = stack.context.config
        config.agents["helper"].tools = ["workflow"]
        with_responder_access(config, "helper", users=[stack.context.requester_id])
        await stack.open_jobs()
        try:
            yield stack
        finally:
            await stack.close()


async def _reply(stack: WorkflowStack, run_id: str, *, live: ReplyAiRunProgress | None = None) -> dict[str, Any]:
    context = stack.context
    identity = context.execution_identity
    turn = replace(
        make_turn_context(
            context.agent_name,
            session_id=identity.session_id,
            run_id=run_id,
            room_id=identity.room_id,
            thread_id=identity.thread_id,
            requester_id=identity.requester_id,
        ),
        prompt="Report the result.",
        execution_identity=identity,
    )
    with tool_runtime_context(context):
        reply = await ai_response(turn, context.runtime_paths, context.config, sinks=TurnSinks(live_ai_run=live))
    return reply.run_metadata[AI_RUN_METADATA_KEY]


def _script_turn(stack: WorkflowStack, monkeypatch: pytest.MonkeyPatch, *turns: Sequence[ScriptStep]) -> None:
    stack.child_script(*turns)
    stack.script_agents(monkeypatch)


def _charge(stack: WorkflowStack, usd: float | None, *, unknown: bool = False) -> None:
    run = stack.store.get_run(stack.run_id)
    assert stack.store.add_usage(
        run.run_id,
        "@0",
        run.attempt,
        1,
        run.attempt,
        {"cost_usd": usd, "cost_unknown": unknown},
        epoch=run.epoch,
    )


@pytest.mark.parametrize("action", ["wait", "collect"])
async def test_background_reply_receives_nested_workflow_spend_once(
    stack: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
    action: str,
) -> None:
    """A workflow agent's own nested workflow is not added again through the agent's receipt."""
    handle = await _started(stack)
    parent, job_id = handle["run_id"], handle["job_id"]
    _script_turn(
        stack,
        monkeypatch,
        calls(tool_call("workflow_write", "nested", action="start", source=_SCRIPT), metrics=_USAGE),
        answer("Nested report read", _USAGE),
    )
    node = await stack.submit("@0", "agent", {"prompt": "Run a nested workflow."})
    inner = await _nested(stack, parent)
    stack.run_id = inner.run_id
    _charge(stack, 0.25, unknown=True)
    stack.run_id = parent
    await _report(stack, inner.run_id, "Nested report")
    assert (await stack.settled(node)).result == "Nested report read"
    await stack.finish_attempt("Outer report")
    await wait_for_status(stack.jobs, job_id, "completed")

    job = stack.jobs.retained_job(job_id)
    assert job is not None
    assert "cost" not in await stack.jobs.read_payload(job)
    assert stack.store.invocation_cost(parent, job_id) == InvocationCost(0.254, True)

    params = {"job_id": job_id} if action == "wait" else {}
    _script_turn(
        stack,
        monkeypatch,
        calls(tool_call("job", "read", action=action, **params), metrics=_USAGE),
        answer("Read", _USAGE),
    )
    read = await _reply(stack, "reads-report")
    assert read["cost"] == {"usd": "0.004", "workflows_usd": "0.254"}
    assert read["cost_unknown"] is True

    _script_turn(
        stack,
        monkeypatch,
        calls(tool_call("job", "again", action="wait", job_id=job_id), metrics=_USAGE),
        answer("Read again", _USAGE),
    )
    reread = await _reply(stack, "rereads-report")
    assert reread["cost"] == {"usd": "0.004"}
    assert "cost_unknown" not in reread


async def test_an_agent_nodes_resume_is_charged_to_the_outer_invocation_once(
    stack: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The enclosed ledger owns resumed spend, so the agent's receipt must not also charge it."""
    prior = await stack.start(source=_SCRIPT, origin_job_id="previous-workflow")
    _charge(stack, 0.25)
    await stack.finish_attempt("Previous report")
    parent = await _started(stack)
    _script_turn(
        stack,
        monkeypatch,
        calls(tool_call("workflow_write", "resume", action="resume", run_id=prior.run_id), metrics=_USAGE),
        answer("Read the resumed report", _USAGE),
    )
    node = await stack.submit("@0", "agent", {"prompt": "Resume the earlier run."})
    await stack.until(lambda: stack.store.get_run(prior.run_id).state is WorkflowRunState.RUNNING)
    stack.run_id = prior.run_id
    _charge(stack, 0.125)
    stack.run_id = parent["run_id"]
    await _report(stack, prior.run_id, "Resumed report")
    assert (await stack.settled(node)).result == "Read the resumed report"
    await stack.finish_attempt("Outer report")
    await wait_for_status(stack.jobs, parent["job_id"], "completed")
    job = stack.jobs.retained_job(parent["job_id"])
    assert job is not None
    assert stack.store.invocation_cost(parent["run_id"], job.job_id) == InvocationCost(0.129, False)


@pytest.mark.parametrize("status", ["cancelled", "failed"])
async def test_collecting_a_stopped_workflow_and_its_resume_charges_each_invocation(
    stack: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
    status: str,
) -> None:
    """The first report retains partial spend even after a later invocation has added spend to the same run."""
    first = await _started(stack)
    _charge(stack, 0.25)
    if status == "cancelled":
        await stack.jobs.cancel(first["job_id"], owner=stack.context.execution_identity, depth=0)
    else:
        await stack.finish_attempt(error="The report could not be finished.")
    await wait_for_status(stack.jobs, first["job_id"], status)
    original = stack.jobs.retained_job(first["job_id"])
    assert original is not None

    _script_turn(stack, monkeypatch, calls(tool_call("job", "collect", action="collect")), answer("First report"))
    assert (await _reply(stack, "first-reply"))["cost"] == {"workflows_usd": "0.25"}

    await stack.call("workflow_write", action="resume", run_id=first["run_id"])
    await stack.until(lambda: stack.store.get_run(stack.run_id).state is WorkflowRunState.RUNNING)
    resumed = stack.store.get_run(stack.run_id).job_id
    assert resumed is not None
    assert resumed != original.job_id
    _charge(stack, 0.125)
    await stack.finish_attempt("Finished")
    await wait_for_status(stack.jobs, resumed, "completed")
    _script_turn(
        stack,
        monkeypatch,
        calls(tool_call("job", "wait", action="wait", job_id=resumed)),
        answer("Second report"),
    )
    assert (await _reply(stack, "second-reply"))["cost"] == {"workflows_usd": "0.125"}
    assert stack.store.invocation_cost(stack.run_id, original.job_id) == InvocationCost(0.25, False)
    assert stack.store.usage_summary(stack.run_id).totals["cost_usd"] == 0.375


@pytest.mark.parametrize("resumed", [False, True], ids=["current-job", "earlier-job"])
async def test_unread_workflow_job_keeps_its_cost_past_workflow_retention(
    stack: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
    resumed: bool,
) -> None:
    """The first wait still charges the full receipt after restart and workflow retention passes."""
    first = await _started(stack)
    job_id, run_id = first["job_id"], first["run_id"]
    job_ids = {job_id}
    _charge(stack, 0.375)
    await stack.finish_attempt("First report")
    await wait_for_status(stack.jobs, job_id, "completed")
    if resumed:
        await stack.call("workflow_write", action="resume", run_id=run_id)
        await stack.until(lambda: stack.store.get_run(run_id).state is WorkflowRunState.RUNNING)
        later_job = stack.store.get_run(run_id).job_id
        assert later_job is not None
        assert later_job != job_id
        job_ids.add(later_job)
        await stack.finish_attempt("Later report")
        await wait_for_status(stack.jobs, later_job, "completed")
        _script_turn(
            stack,
            monkeypatch,
            calls(tool_call("job", "wait", action="wait", job_id=later_job)),
            answer("Read"),
        )
        await _reply(stack, "reads-later-job")
    await stack.restart()
    cutoff = "9999-01-01T00:00:00Z"
    held = held_workflow_jobs(stack.context.runtime_paths)
    assert held == job_ids
    assert stack.store.prune(cutoff, held) == 0

    _script_turn(stack, monkeypatch, calls(tool_call("job", "wait", action="wait", job_id=job_id)), answer("Read"))
    reply = await _reply(stack, "reads-first-job")
    assert reply["cost"] == {"workflows_usd": "0.375"}
    assert "cost_unknown" not in reply
    held = held_workflow_jobs(stack.context.runtime_paths)
    assert held == job_ids
    assert stack.store.prune(cutoff, held) == 0


@pytest.mark.parametrize(
    ("workflow_cost", "priced_parent"),
    [
        pytest.param(InvocationCost(0.25, False), True, id="exact"),
        pytest.param(InvocationCost(0.25, True), True, id="lower-bound"),
        pytest.param(InvocationCost(None, True), True, id="priced-parent-only"),
        pytest.param(InvocationCost(None, True), False, id="entirely-unpriced"),
    ],
)
async def test_a_regular_subagents_inline_workflow_rolls_into_the_child_cost(
    stack: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
    workflow_cost: InvocationCost,
    priced_parent: bool,
) -> None:
    """A non-workflow child bills its inline workflow through the child's single delegation receipt."""
    known = workflow_cost.usd is not None
    config = stack.context.config
    if not known:
        config.models["unpriced"] = ModelConfig(provider="openai", id="unpriced-model")
        config.agents["helper"].model = "unpriced"
    if not priced_parent:
        config.models["default"].pricing = None
    helper = stack.child_script(
        calls(tool_call("workflow_write", "inline", action="start", source=_SCRIPT), metrics=_USAGE),
        answer("Read workflow", _USAGE),
        agent="helper",
    )
    if not known:
        helper.identity = model_identity(config.models["unpriced"])
    _script_turn(
        stack,
        monkeypatch,
        calls(tool_call("run_subagent", "delegate", agent_name="helper", task="Get a report")),
        answer("Read child", _USAGE),
    )
    live = ReplyAiRunProgress()
    async with asyncio.TaskGroup() as tasks:
        reply = tasks.create_task(_reply(stack, "delegate-reply", live=live))
        await stack.until(lambda: any(run.state is WorkflowRunState.RUNNING for run in stack.store.list_runs()))
        (workflow,) = stack.store.list_runs()
        assert workflow.parent_run_id is None
        stack.run_id = workflow.run_id
        _charge(stack, workflow_cost.usd, unknown=workflow_cost.unknown)
        await stack.finish_attempt("Inline report")
    provisional = live.payload()
    assert provisional is not None
    assert "status" not in provisional
    expected = ({"usd": "0.002"} if priced_parent else {}) | ({"subagents_usd": "0.254"} if known else {})
    for payload in (provisional, reply.result()):
        assert payload.get("cost") == (expected or None)
        assert payload.get("cost_unknown", False) is workflow_cost.unknown
    (child_file,) = subagent_sessions_dir(stack.context.runtime_paths).glob("*.json")
    child = DelegationChild.from_dict(json.loads(child_file.read_text())["child"])
    assert child.cost_usd == (pytest.approx(0.254) if known else None)
    assert child.subagents_cost_unknown is workflow_cost.unknown


@pytest.mark.parametrize("mode", ["stop", "shutdown", "reload"])
async def test_cancelled_inline_call_hands_off_accrued_spend_for_recovery(
    stack: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
) -> None:
    """Even when cancellation leaves the workflow running, save the receipt for a resumed reply."""
    cost = SubagentCost()
    with receiving_subagent_cost(cost):
        call = await _inline(stack)
    (run,) = stack.store.list_runs()
    stack.run_id = run.run_id
    _charge(stack, 0.25)
    with monkeypatch.context() as patch:
        if mode == "reload":
            patch.setattr(stack.context.orchestrator, "running", False)
            call.cancel()  # A task group can interrupt this call without a shutdown tag.
        else:
            request_task_cancel(call, process_shutdown=mode == "shutdown")
        with pytest.raises(asyncio.CancelledError):
            await call
    expected = WorkflowRunState.CANCELLED if mode == "stop" else WorkflowRunState.RUNNING
    assert stack.store.get_run(run.run_id).state is expected
    assert cost.receipts == {f"{WORKFLOW_RECEIPT_PREFIX}{run.owner}": 0.25}
    assert await carried_job_cost({"interrupted-reply": cost.to_metadata()}, stack.jobs.receipt_jobs) == cost


async def test_closed_workflow_store_does_not_mask_inline_cancellation(
    stack: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A shutdown can close the ledger before the cancelled call can collect its partial spend."""
    call = await _inline(stack)

    def closed_store(_origin: str) -> None:
        msg = "Workflow run store is closed."
        raise WorkflowRunStoreError(msg)

    monkeypatch.setattr(stack.store, "run_at_origin", closed_store)
    request_task_cancel(call, process_shutdown=True)
    with pytest.raises(asyncio.CancelledError):
        await call


async def test_redelivered_inline_resume_reads_its_own_report_and_cost(stack: WorkflowStack) -> None:
    """An old replay sees neither the next invocation's report nor its spend."""
    first = await _inline(stack)
    (run,) = stack.store.list_runs()
    stack.run_id = run.run_id
    _charge(stack, 0.25)
    await stack.finish_attempt("First report")
    assert await first == "First report"

    async def resume(call_id: str) -> str:
        return await stack.call("workflow_write", action="resume", run_id=run.run_id, depth=1, call_id=call_id)

    async def finish_resume(call_id: str, attempt: int, usd: float) -> None:
        cost = SubagentCost()
        with receiving_subagent_cost(cost):
            async with asyncio.TaskGroup() as tasks:
                call = tasks.create_task(resume(call_id))
                await stack.until(lambda: stack.store.get_run(run.run_id).attempt == attempt)
                _charge(stack, usd)
                await stack.finish_attempt(call_id)
            assert call.result() == call_id
        assert cost.workflows_usd == usd

    await finish_resume("first-resume", 2, 0.125)
    await finish_resume("second-resume", 3, 0.5)

    replayed = SubagentCost()
    with receiving_subagent_cost(replayed):
        assert await resume("first-resume") == "first-resume"
        assert await resume("first-resume") == "first-resume"
    assert replayed.workflows_usd == 0.125
    # The original tool call and both independent resumes are durably tied to their model turn.
    linked = stack.store.caller_invocation_costs(("run",))
    assert sorted(cost.usd or 0.0 for cost in linked.values()) == [0.125, 0.25, 0.5]
    assert all(not cost.unknown for cost in linked.values())


async def test_recovery_carries_only_acknowledged_workflow_cost_and_can_reattach(
    stack: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A saved acknowledgement controls restart attribution but does not change operation identity."""
    handle = await _started(stack, call_id="same-start")
    job_id, run_id = handle["job_id"], handle["run_id"]
    admission = stack.jobs.retained_job(job_id)
    assert admission is not None
    adapter = dict(admission.adapter)
    _charge(stack, 0.375, unknown=True)
    await stack.finish_attempt("Saved report")
    await wait_for_status(stack.jobs, job_id, "completed")
    receipt = f"{WORKFLOW_RECEIPT_PREFIX}{job_id}"
    cost = SubagentCost({receipt: 0.375}, unknown=True, received={receipt})
    ran = {"reads-report": cost.to_metadata()}
    assert await carried_job_cost(ran, stack.jobs.receipt_jobs, workflow_store=stack.store) == SubagentCost()

    _script_turn(stack, monkeypatch, calls(tool_call("job", "collect", action="collect")), answer("Read"))
    assert (await _reply(stack, "reads-report"))["cost"] == {"workflows_usd": "0.375"}
    (acknowledged,) = await stack.jobs.receipt_jobs([receipt])
    assert acknowledged.consumed
    assert acknowledged.adapter == adapter
    assert _admitted_operation(acknowledged) == _admitted_operation(admission)
    assert stack.store.invocation_acknowledger(run_id, job_id) == "reads-report"
    assert await carried_job_cost(ran, stack.jobs.receipt_jobs, workflow_store=stack.store) == cost

    # The caller's checkpoint still needs the acknowledger even after the job was consumed.
    stack.store.prune("9999-01-01T00:00:00Z", held_workflow_jobs(stack.context.runtime_paths))
    await stack.restart()

    async def saved(ids: Sequence[str]) -> list[BackgroundJob]:
        return await saved_jobs(stack.jobs.journal, receipt_ids=ids)

    assert await carried_job_cost(ran, saved, workflow_store=stack.store) == cost
    assert await carried_job_cost(ran, stack.jobs.receipt_jobs, workflow_store=stack.store) == cost
    wrong_turn = {"another-reply": cost.to_metadata()}
    assert await carried_job_cost(wrong_turn, stack.jobs.receipt_jobs, workflow_store=stack.store) == SubagentCost()
    (restored,) = await saved([receipt])
    assert restored.adapter == adapter
    assert "Saved report" in await stack.call(
        "workflow_write",
        action="start",
        source=stack.store.get_run(handle["run_id"]).source,
        call_id="same-start",
    )


async def test_workflow_job_follow_up_publishes_the_receipt(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A queued job follow-up that collects a workflow publishes the collected receipt beside its own spend."""
    bot = _priced_bot(tmp_path, background_jobs=True)
    await bot._take_over_replies()
    runtime = await tool_job_runtime(bot.runtime_paths.storage_root)
    try:
        _serve_jobs(bot, runtime)
        key, owner = _job_conversation()

        store = bot.orchestrator.workflow_engine.store
        run, _ = store.reserve_run(workflow_run(owner="report", origin_job_id="report"))
        store.add_usage(run.run_id, "@0", 1, 1, 1, {"cost_usd": 0.25})
        set_run(store, run.run_id, state=WorkflowRunState.COMPLETED)

        async def finish() -> BackgroundOutcome:
            return BackgroundOutcome(
                "completed",
                "Workflow report",
                encode_result_payload(ToolResultPayload(value="Workflow report")),
            )

        job = await start_job(
            runtime,
            "report",
            tool_name="workflow",
            kind="workflow",
            owner=owner,
            depth=0,
            adapter={"workflow": run.run_id},
            operation=finish,
        )
        await wait_for_status(runtime, job.job_id, "completed")
        await bot.journal_principal().admit(
            follow_up_event(key, _FOLLOW_UP_ID, sender_id="@mindroom_general:localhost", now_ms=2),
        )
        follow_up = await _run_job_turn(monkeypatch, bot, "job follow-up", _collect("collect"), answer("Delivered"))
        assert follow_up["cost"] == {"usd": "1.2", "workflows_usd": "0.25"}
    finally:
        await runtime.shutdown()
