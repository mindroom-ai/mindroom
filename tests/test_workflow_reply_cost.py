"""Publish workflow spend on the replies that received it, rather than on the replies that started it."""

from __future__ import annotations

import asyncio
import json
from dataclasses import replace
from datetime import datetime, timedelta
from typing import TYPE_CHECKING, Any
from unittest.mock import AsyncMock

import pytest
import pytest_asyncio

from mindroom.ai import ai_response
from mindroom.budgets.run_budget import BudgetLimit, RunCostBudget, run_cost_budget_scope
from mindroom.cancellation import request_task_cancel
from mindroom.config.models import ModelPricing
from mindroom.delegation.background import carried_job_cost, delegation_child
from mindroom.delegation.cost import SubagentCost, receiving_subagent_cost
from mindroom.orchestration.tool_job_runtime import _continues
from mindroom.reply_ai_run_progress import ReplyAiRunProgress
from mindroom.response_turn import TurnSinks
from mindroom.run_metadata_keys import AI_RUN_METADATA_KEY
from mindroom.script_runs import manager
from mindroom.tool_jobs.consumption import StagedConsumptions
from mindroom.tool_jobs.runtime import saved_jobs
from mindroom.tool_system.runtime_context import tool_runtime_context
from mindroom.workflow_constants import JOB_ACKNOWLEDGED_BY_KEY, WORKFLOW_RECEIPT_PREFIX
from mindroom.workflow_runs import agent_nodes
from mindroom.workflow_runs.models import WorkflowRunState
from mindroom.workflow_runs.postgres_backend import PostgresConnection
from mindroom.workflow_runs.store import InvocationCost, WorkflowRunStoreError
from tests.access_schema_support import with_responder_access
from tests.fakes.scripted_model import answer, calls, tool_call, usage
from tests.support.turn_mocks import make_turn_context
from tests.test_workflow_nested import _nested, _report
from tests.test_workflow_tool import _inline, _started
from tests.tool_job_helpers import wait_for_status
from tests.workflow_helpers import assert_workflow_store_off_loop, tool_args, workflow_stack

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Sequence
    from pathlib import Path

    from mindroom.config.database import ResolvedStoreDatabase
    from mindroom.tool_jobs.runtime import BackgroundJob
    from tests.fakes.scripted_model import ScriptStep
    from tests.workflow_helpers import WorkflowStack

pytestmark = pytest.mark.asyncio
_SCRIPT = "def main(args):\n    return 'Report'\n"
# $0.002 per request on the test model.
_USAGE = usage(1000, 0)


@pytest_asyncio.fixture
async def stack(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    workflow_database: ResolvedStoreDatabase,
) -> AsyncIterator[WorkflowStack]:
    """Real workflow, delegation, and job runtimes with scripted models and a fake script process."""
    monkeypatch.setattr(manager, "background_script_supervision_supported", lambda: True)
    with workflow_stack(
        tmp_path,
        database=workflow_database,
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


@pytest.mark.parametrize("usd", [None, 0.5], ids=["unknown-only", "partially-priced"])
async def test_staged_workflow_budget_stop_reports_incomplete_spend(stack: WorkflowStack, usd: float | None) -> None:
    """The receiving turn sees projected spend and completeness before its job receipt commits."""
    handle = await _started(stack)
    run = stack.store.get_run(stack.run_id)
    stop = BudgetLimit("explicit_cap", 0.9, 1).facts()
    await stack.engine.note_node_budget_stop(run, stop)
    _charge(stack, usd, unknown=True)
    await stack.finish_attempt("Report")
    job_id = handle["job_id"]
    await wait_for_status(stack.jobs, job_id, "completed")
    receiver = RunCostBudget(1)

    waited = await stack.jobs.wait(job_id, owner=stack.context.execution_identity, depth=0)
    assert waited.claim is not None
    staging = StagedConsumptions()
    with run_cost_budget_scope(receiver):
        await staging.stage(stack.jobs, waited.job, waited.claim)
        try:
            (prepared,) = staging.prepare_values()
            admitted = json.loads(prepared.value)["budget_stopped"]
            assert admitted["cost_unknown"] is True
            assert admitted["run_spend_usd"] == (usd or 0.0)
            assert admitted["binding_spend_usd"] == 0.9
            assert receiver.total_spend_usd == 0.0
            assert not receiver.meter_snapshot().partial
            await staging.commit()
        finally:
            await staging.release()

    assert receiver.meter_snapshot().spent_usd == usd
    assert receiver.meter_snapshot().partial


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
    live = ReplyAiRunProgress()
    with assert_workflow_store_off_loop(stack.store, monkeypatch):
        read = await _reply(stack, "reads-report", live=live)
    provisional = live.payload()
    assert provisional is not None
    for payload in (read, provisional):
        assert payload["cost"]["workflows_usd"] == "0.254"
        assert "subagents_usd" not in payload["cost"]
        assert payload["cost_unknown"] is True

    _script_turn(
        stack,
        monkeypatch,
        calls(tool_call("job", "again", action="wait", job_id=job_id), metrics=_USAGE),
        answer("Read again", _USAGE),
    )
    reread = await _reply(stack, "rereads-report")
    assert reread["cost"] == {"usd": "0.004"}
    assert "cost_unknown" not in reread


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


async def test_script_resume_charges_new_spend_to_the_calling_workflow(
    stack: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An unrelated run resumed by a script contributes only its new spend to that script's reply."""
    original = await _started(stack)
    _charge(stack, 0.10)
    await stack.finish_attempt("Original")
    await wait_for_status(stack.jobs, original["job_id"], "completed")
    caller = await _started(stack)
    original_id = original["run_id"]
    resume = tool_args("workflow", "workflow_write", action="resume", run_id=original_id)
    node = await stack.submit("@0", "tool", resume)
    await stack.until(lambda: stack.store.get_run(original_id).state is WorkflowRunState.RUNNING)
    stack.run_id = original_id
    _charge(stack, 0.25)
    await stack.finish_attempt("Resumed")
    stack.run_id = caller["run_id"]
    assert (await stack.settled(node)).state == "completed"
    resumed = stack.store.get_run(original_id)
    assert resumed.parent_run_id is None
    assert resumed.finished_at is not None
    cutoff = datetime.fromisoformat(resumed.finished_at) + timedelta(microseconds=1)
    assert stack.store.prune(cutoff.isoformat(), held=set()) == 0
    await stack.finish_attempt("Caller report")
    usage = json.loads(await stack.call("workflow_read", action="get", run_id=caller["run_id"]))["usage"]
    assert (usage["cost_usd"], usage["attempt_cost_usd"]) == pytest.approx((0.25, 0.25))

    for handle, usd in ((original, "0.1"), (caller, "0.25")):
        job_id, run_id = handle["job_id"], handle["run_id"]
        await wait_for_status(stack.jobs, job_id, "completed")
        assert stack.store.invocation_cost(run_id, job_id) == InvocationCost(float(usd), False)
        read = tool_call("job", "read", action="wait", job_id=job_id)
        _script_turn(stack, monkeypatch, calls(read), answer("Read report"))
        assert (await _reply(stack, f"reads-{job_id}"))["cost"] == {"workflows_usd": usd}
    assert stack.store.prune("9999-01-01T00:00:00Z", held=set()) == 2


async def test_script_resume_does_not_bill_an_independently_resumed_ancestor(
    stack: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A script resumes a grandchild after the grandchild's parent became a separate invocation."""
    root = await _started(stack)
    root_id = root["run_id"]
    start = tool_args("workflow", "workflow_write", action="start", source=_SCRIPT)
    middle_call = await stack.submit("@0", "tool", start)
    middle_id = (await _nested(stack, root_id)).run_id
    stack.run_id = middle_id
    leaf_call = await stack.submit("@0", "tool", start)
    leaf_id = (await _nested(stack, middle_id)).run_id
    prompt = {"prompt": "Get a report."}
    _script_turn(stack, monkeypatch, answer("Original leaf report"))
    stack.run_id = leaf_id
    await stack.result("@0", "agent", prompt)
    await _report(stack, leaf_id, "Original leaf")
    stack.run_id = middle_id
    assert (await stack.settled(leaf_call)).state == "completed"
    await _report(stack, middle_id, "Original middle")
    stack.run_id = root_id
    assert (await stack.settled(middle_call)).state == "completed"
    await stack.finish_attempt("Original root")
    await wait_for_status(stack.jobs, root["job_id"], "completed")

    async def resume_job(run_id: str, **options: object) -> str:
        await stack.call("workflow_write", action="resume", run_id=run_id, **options)
        await stack.until(lambda: stack.store.get_run(run_id).state is WorkflowRunState.RUNNING)
        stack.run_id = run_id
        job_id = stack.store.get_run(run_id).job_id
        assert job_id is not None
        return job_id

    async def read_job(job_id: str) -> dict[str, Any]:
        await wait_for_status(stack.jobs, job_id, "completed")
        read = tool_call("job", "read", action="wait", job_id=job_id)
        _script_turn(stack, monkeypatch, calls(read), answer("Read report"))
        return await _reply(stack, f"reads-{job_id}")

    middle_job_id = await resume_job(middle_id)
    _charge(stack, 0.125)
    await stack.finish_attempt("Independent middle")
    assert (await read_job(middle_job_id))["cost"] == {"workflows_usd": "0.125"}

    source = (
        "from mindroom.workflow import tool\n"
        "def main(args):\n"
        f"    return tool('workflow', 'workflow_write', action='resume', run_id={leaf_id!r}, rerun=['n1'])\n"
    )
    root_job_id = await resume_job(root_id, source=source)
    resume = tool_args("workflow", "workflow_write", action="resume", run_id=leaf_id, rerun=["n1"])
    node = await stack.submit("@0", "tool", resume)
    await stack.until(lambda: stack.store.get_run(leaf_id).state is WorkflowRunState.RUNNING)
    _script_turn(stack, monkeypatch, answer("New leaf report", usage(125_000, 0)))
    stack.run_id = leaf_id
    assert await stack.result("@0", "agent", prompt) == "New leaf report"
    await _report(stack, leaf_id, "Resumed leaf")
    stack.run_id = root_id
    assert (await stack.settled(node)).state == "completed"
    await stack.finish_attempt("Resumed root")
    assert (await read_job(root_job_id)).get("cost") == {"workflows_usd": "0.25"}
    assert stack.store.invocation_cost(middle_id, middle_job_id) == InvocationCost(0.125, False)


async def test_a_subagents_inline_workflow_rolls_into_the_child_cost(
    stack: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The parent receives one delegation receipt inclusive of the child's workflow spend."""
    stack.child_script(
        calls(tool_call("workflow_write", "inline", action="start", source=_SCRIPT), metrics=_USAGE),
        answer("Read workflow", _USAGE),
        agent="helper",
    )
    _script_turn(
        stack,
        monkeypatch,
        calls(tool_call("run_subagent", "delegate", agent_name="helper", task="Get a report")),
        answer("Read child", _USAGE),
    )
    async with asyncio.TaskGroup() as tasks:
        reply = tasks.create_task(_reply(stack, "delegate-reply"))
        await stack.until(lambda: any(run.state is WorkflowRunState.RUNNING for run in stack.store.list_runs()))
        (workflow,) = stack.store.list_runs()
        stack.run_id = workflow.run_id
        _charge(stack, 0.25, unknown=True)
        await stack.finish_attempt("Inline report")
    assert reply.result()["cost"] == {"usd": "0.002", "subagents_usd": "0.254"}
    assert reply.result()["cost_unknown"] is True


async def test_cancelled_inline_workflow_keeps_accrued_spend(
    stack: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A cancelled inline caller keeps the receipt under the same epoch key as the live budget."""
    cost = SubagentCost()
    with receiving_subagent_cost(cost):
        call = await _inline(stack)
    (run,) = stack.store.list_runs()
    stack.run_id = run.run_id
    _charge(stack, 0.25)
    with assert_workflow_store_off_loop(stack.store, monkeypatch):
        request_task_cancel(call)
        with pytest.raises(asyncio.CancelledError):
            await call
    ended = stack.store.get_run(run.run_id)
    assert ended.state is WorkflowRunState.CANCELLED
    assert cost.receipts == {ended.budget_scope_key: 0.25}
    assert cost.workflows_usd == 0.25
    assert cost.subagents_usd is None


async def test_recovery_carries_only_acknowledged_workflow_cost(
    stack: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The job journal alone can restore the receipt, only for its acknowledging reply."""
    handle = await _started(stack, call_id="same-start")
    job_id = handle["job_id"]
    _charge(stack, 0.375, unknown=True)
    poll = tool_call("job", "poll", action="wait", job_id=job_id, wait_timeout=0)
    _script_turn(stack, monkeypatch, calls(poll), answer("Still running"))
    assert "cost" not in await _reply(stack, "polls-report")
    await stack.finish_attempt("Saved report")
    await wait_for_status(stack.jobs, job_id, "completed")
    receipt = f"{WORKFLOW_RECEIPT_PREFIX}{job_id}"
    cost = SubagentCost({receipt: 0.375}, unknown=True, received={receipt})
    ran = {"reads-report": cost.to_metadata()}
    assert await carried_job_cost(ran, stack.jobs.receipt_jobs) == SubagentCost()

    _script_turn(stack, monkeypatch, calls(tool_call("job", "collect", action="collect")), answer("Read"))
    assert (await _reply(stack, "reads-report"))["cost"] == {"workflows_usd": "0.375"}
    await stack.restart()

    async def saved(ids: Sequence[str]) -> list[BackgroundJob]:
        return await saved_jobs(stack.jobs.journal, receipt_ids=ids)

    (restored,) = await saved([receipt])
    assert restored.consumed
    assert restored.adapter[JOB_ACKNOWLEDGED_BY_KEY] == "reads-report"
    assert await carried_job_cost(ran, saved) == cost
    assert await carried_job_cost(ran, stack.jobs.receipt_jobs) == cost
    assert await carried_job_cost({"another-reply": cost.to_metadata()}, saved) == SubagentCost()
    assert "Saved report" in await stack.call(
        "workflow_write",
        action="start",
        source=stack.store.get_run(handle["run_id"]).source,
        call_id="same-start",
    )


async def test_collecting_a_workflow_cancelled_after_restart_before_its_next_attempt(
    stack: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A restored job can be cancelled before attaching its live cancel handler or starting another attempt."""
    stack.continues = _continues
    handle = await _started(stack)
    _charge(stack, 0.25)
    await stack.restart()
    job_id = handle["job_id"]
    await stack.jobs.cancel(job_id, owner=stack.context.execution_identity, depth=0)
    await wait_for_status(stack.jobs, job_id, "cancelled")
    assert stack.store.get_run(handle["run_id"]).attempt == 1

    _script_turn(stack, monkeypatch, calls(tool_call("job", "collect", action="collect")), answer("Read"))
    assert (await _reply(stack, "reads-cancelled"))["cost"] == {"workflows_usd": "0.25"}


async def test_collecting_a_recovered_stop_reconciles_child_spend_before_workflow_recovery(
    stack: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A saved Stop can become collectable before the workflow pass sees its finished child."""
    stack.continues = _continues
    handle = await _started(stack)
    job_id, run_id = handle["job_id"], handle["run_id"]
    _script_turn(stack, monkeypatch, answer("Priced child result", _USAGE))
    writing, finish_write = asyncio.Event(), asyncio.Event()
    write_usage = agent_nodes.write_turn_usage

    async def hold_usage(*args: Any) -> None:  # noqa: ANN401 - forwards the real usage writer
        writing.set()
        await finish_write.wait()
        await write_usage(*args)

    with monkeypatch.context() as patch:
        patch.setattr(agent_nodes, "write_turn_usage", hold_usage)
        try:
            await stack.submit("@0", "agent", {"prompt": "Get a priced report."})
            await writing.wait()
            assert delegation_child(stack.node_job("@0")).cost_usd == pytest.approx(0.002)
            # kill() restores the local journals but cannot undo writes the old engine makes to shared PostgreSQL.
            # Model the primary dying before it stops the workflow, without suppressing cleanup on the new engine.
            patch.setattr(stack.engine, "cancel", AsyncMock(return_value=stack.store.get_run(run_id)))
            stopped = await stack.jobs.cancel(job_id, owner=stack.context.execution_identity, depth=0)
            assert stopped.status == "cancel_requested"
            assert not stack.tree_usage_entries(run_id)
        finally:
            finish_write.set()
        # kill snapshots the saved request and child outcome before any live cleanup resumes.
        await stack.kill()
    await wait_for_status(stack.jobs, job_id, "cancelled")
    assert stack.store.get_run(run_id).state is WorkflowRunState.RUNNING
    assert not stack.tree_usage_entries(run_id)

    waited = await stack.jobs.wait(job_id, owner=stack.context.execution_identity, depth=0)
    assert waited.claim is not None
    with monkeypatch.context() as patch:
        patch.setattr(stack.engine, "cancel", AsyncMock(side_effect=WorkflowRunStoreError("Could not save Stop.")))
        with pytest.raises(WorkflowRunStoreError, match="Could not save Stop"):
            await StagedConsumptions().stage(stack.jobs, waited.job, waited.claim)

    # A failed reconciliation released the claim so the next collection can complete the Stop.
    _script_turn(stack, monkeypatch, calls(tool_call("job", "collect", action="collect")), answer("Read"))
    payload = await _reply(stack, "collected-before-recovery")
    assert payload["cost"] == {"workflows_usd": "0.002"}
    assert "cost_unknown" not in payload
    assert stack.store.get_run(run_id).state is WorkflowRunState.CANCELLED
    assert await stack.recover() == []
    assert stack.store.invocation_cost(run_id, job_id) == InvocationCost(0.002, False)


@pytest.mark.parametrize("ledger", ["legacy", "multi-owner", "pruned", "unavailable"])
async def test_uncollected_workflow_job_reads_cost_from_its_ledger(
    stack: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
    ledger: str,
) -> None:
    """An unacknowledged job keeps its original adapter and can read legacy or missing usage."""
    handle = await _started(stack)
    job_id, run_id = handle["job_id"], handle["run_id"]
    admitted = stack.jobs.retained_job(job_id)
    assert admitted is not None
    adapter = dict(admitted.adapter)
    _charge(stack, 0.25)
    await stack.finish_attempt("Saved report")
    await wait_for_status(stack.jobs, job_id, "completed")

    if ledger == "multi-owner":
        await stack.call("workflow_write", action="resume", run_id=run_id)
        await stack.until(lambda: stack.store.get_run(run_id).state is WorkflowRunState.RUNNING)
        _charge(stack, 0.125)
        await stack.finish_attempt("Another report")
    if ledger == "pruned":
        assert stack.store.prune("9999-01-01T00:00:00Z") == 1
    elif ledger == "unavailable":

        def closed_store(_run_id: str, _owner: str) -> InvocationCost | None:
            msg = "Workflow run store is closed."
            raise WorkflowRunStoreError(msg)

        monkeypatch.setattr(stack.store, "invocation_cost", closed_store)
    else:
        with stack.store.write_transaction() as connection:
            connection.execute("DROP TABLE workflow_usage_owners")
            if isinstance(connection, PostgresConnection):
                connection.execute("UPDATE workflow_schema SET version = 1")
        await stack.restart()
    job = stack.jobs.retained_job(job_id)
    assert job is not None
    assert not job.consumed
    assert job.adapter == adapter

    read = tool_call("job", "read", action="wait", job_id=job_id)
    _script_turn(stack, monkeypatch, calls(read), answer("Read report"))
    payload = await _reply(stack, "reads-report")
    assert payload.get("cost") == ({"workflows_usd": "0.25"} if ledger == "legacy" else None)
    assert payload.get("cost_unknown", False) is (ledger != "legacy")


@pytest.mark.parametrize("workflow_database", ["postgres"], indirect=True)
async def test_collecting_a_workflow_report_when_the_postgres_pool_times_out(
    stack: WorkflowStack,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Collect the saved report from the job journal even when the workflow ledger is unreachable."""
    from psycopg_pool import ConnectionPool  # noqa: PLC0415 - optional postgres extra

    handle = await _started(stack)
    job_id = handle["job_id"]
    _charge(stack, 0.25)
    await stack.finish_attempt("Saved report")
    await wait_for_status(stack.jobs, job_id, "completed")

    model = stack.child_script(calls(tool_call("job", "collect", action="collect")), answer("Read report"))
    stack.script_agents(monkeypatch)
    backend = stack.store._postgres
    assert backend is not None
    socket_dir = str(tmp_path / "absent")
    with (
        ConnectionPool(kwargs={"host": socket_dir}, min_size=0, max_size=1, timeout=0.05, open=True) as pool,
        monkeypatch.context() as patch,
    ):
        patch.setattr(stack.store, "_postgres", replace(backend, pool=pool))
        payload = await _reply(stack, "reads-report")

    assert "Saved report" in str(model.requests[-1].messages[-1].content)
    assert "cost" not in payload
    assert payload["cost_unknown"] is True
    job = stack.jobs.retained_job(job_id)
    assert job is not None
    assert job.consumed


async def test_fast_workflow_tool_return_includes_the_job_receipt(
    stack: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When the start call waits for its job, no second collection tool is needed to receive the cost."""
    _script_turn(
        stack,
        monkeypatch,
        calls(tool_call("workflow_write", "start", action="start", source=_SCRIPT, background_after=30)),
        answer("Read report"),
    )
    async with asyncio.TaskGroup() as tasks:
        reply = tasks.create_task(_reply(stack, "inline-job"))
        await stack.until(lambda: any(run.state is WorkflowRunState.RUNNING for run in stack.store.list_runs()))
        (workflow,) = stack.store.list_runs()
        stack.run_id = workflow.run_id
        _charge(stack, 0.25)
        await stack.finish_attempt("Fast report")
    assert reply.result()["cost"] == {"workflows_usd": "0.25"}
