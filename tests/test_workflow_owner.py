"""Tests for the invocation that owns a workflow run: a job, or the call that waits for the run itself.

The owner is saved with the run's claim. Only it launches the run, cancels it or receives its report; the pass
deletes, launches and prunes nothing that an owner it cannot rule out still needs.
"""

from __future__ import annotations

import asyncio
import json
import threading
import time
from dataclasses import replace
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast
from unittest.mock import AsyncMock, Mock

import nio
import pytest
import pytest_asyncio

from mindroom.bot import AgentBot
from mindroom.budgets.run_budget import RunCostBudget, run_cost_budget_scope
from mindroom.config.agent import TeamConfig
from mindroom.config.matrix import MatrixSyncConfig
from mindroom.config.models import ToolConfigEntry
from mindroom.custom_tools import workflow as workflow_module
from mindroom.custom_tools.workflow import WorkflowTools
from mindroom.event_journal.replies import ReplyStopped
from mindroom.event_journal.store import ToolJobStore
from mindroom.history.session_context import resolve_bound_team_scope
from mindroom.message_target import MessageTarget
from mindroom.orchestration import tool_job_runtime as coordinator_module
from mindroom.orchestration.script_runtime import _LiveScriptRuntimeResolver
from mindroom.orchestration.workflow_runtime import WorkflowRuntimeLifecycle
from mindroom.script_runs import manager as manager_module
from mindroom.script_runs.broker import ScriptRuntimeUnavailableError
from mindroom.script_runs.launch_contract import WORKFLOW_INITIAL_CONTINUATION
from mindroom.script_runs.models import ScriptRunState
from mindroom.script_runs.reasons import RUNTIME_RESTARTED
from mindroom.tool_jobs.client_cancel import cancel_stopped_reply_jobs
from mindroom.tool_jobs.execution import with_job_admission
from mindroom.tool_jobs.resources import execution_resources
from mindroom.tool_jobs.runtime import call_job_id, legacy_call_job_id
from mindroom.tool_system.agent_tool_calls import cli_dispatch_scope
from mindroom.tool_system.invocation import DETACHED_SESSION_ID, ToolCallContext, execute_tool_call
from mindroom.tool_system.runtime_context import tool_runtime_context
from mindroom.tool_system.worker_routing import serialize_tool_execution_identity
from mindroom.turn_restrictions import TurnRestrictions
from mindroom.workflow_runs import amendments, nodes, peers
from mindroom.workflow_runs import engine as engine_module
from mindroom.workflow_runs import store as store_module
from mindroom.workflow_runs.limits import WorkflowLimits
from mindroom.workflow_runs.models import NodeProtection, NodeRequest, WorkflowNode, WorkflowNodeState, WorkflowRunState
from mindroom.workflow_runs.peers import visible_messages
from mindroom.workflow_runs.store import SupersededAttemptError, WorkflowRunStoreError
from tests.access_schema_support import OBSERVER_USER_ID, member_event, membership_index, with_responder_access
from tests.journal_membership_helpers import admit_room_membership, room_membership_admission
from tests.reply_span_helpers import reply_span
from tests.support.common import SETTLE_TIMEOUT_SECONDS
from tests.tool_job_helpers import job_actor, stopped_job_coordinator, toolkit_job_tools, wait_for_status
from tests.workflow_helpers import CallFailed, HeldWrite, WorkflowStack, set_run, tool_args, workflow_stack

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable, Mapping
    from pathlib import Path

    from mindroom.agent_reply_membership import AgentReplyMembershipIndex
    from mindroom.config.database import ResolvedStoreDatabase
    from mindroom.config.main import Config
    from mindroom.tool_jobs.runtime import BackgroundJob
    from mindroom.tool_system.runtime_context import ToolRuntimeContext
    from mindroom.workflow_runs.engine import ResumeAccess
    from mindroom.workflow_runs.models import WorkflowRun
    from mindroom.workflow_runs.replay import Outcome
    from mindroom.workflow_runs.store import WorkflowConnection, WorkflowRow

SCRIPT = "def main(args):\n    return 'counted'\n"
_A = tool_args("counter", "append", line="a")
_TAKEN = "Run {} was resumed by another call."


@pytest_asyncio.fixture
async def stack(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[WorkflowStack]:
    """The harness with the real job runtime, which keeps the jobs the coordinator continues after a restart."""
    monkeypatch.setattr(manager_module, "background_script_supervision_supported", lambda: True)
    monkeypatch.setattr(engine_module, "RECHECK_SECONDS", 0.05)
    with workflow_stack(tmp_path, extra_tools=("workflow",)) as stack:
        stack.continues = coordinator_module._continues
        await stack.open_jobs()
        yield stack
        await stack.close()


async def _started(stack: WorkflowStack, **arguments: object) -> dict[str, str]:
    """Start a run as its job and return the handle, once its first attempt runs."""
    handle = json.loads(await stack.call("workflow_write", action="start", source=SCRIPT, **arguments))
    stack.run_id = handle["run_id"]
    await stack.until(lambda: _run(stack).state is WorkflowRunState.RUNNING)
    return handle


async def _ended_job(stack: WorkflowStack, job_id: str) -> BackgroundJob:
    async with asyncio.timeout(SETTLE_TIMEOUT_SECONDS):
        return (await stack.jobs.wait(job_id, owner=stack.context.execution_identity, depth=0)).job


def _run(stack: WorkflowStack) -> WorkflowRun:
    return stack.store.get_run(stack.run_id)


@pytest.mark.asyncio
async def test_resume_call_delivered_again_after_its_run_ended_returns_that_report_and_runs_nothing(
    stack: WorkflowStack,
) -> None:
    """A call that waits for its run itself owns the run it took: delivered again, it finds its own run, as it ended.

    Its `rerun` was applied once. Another call, with another ID, is a new resume.
    """
    first = await _started(stack)
    await stack.result("@0", "tool", _A)
    await stack.finish_attempt(result="the first report")
    await _ended_job(stack, first["job_id"])
    resume = {"depth": 1, "call_id": "one-resume", "run_id": stack.run_id, "rerun": ["n1"]}
    call = asyncio.create_task(stack.call("workflow_write", action="resume", **resume))
    await stack.until(lambda: _run(stack).attempt == 2)
    assert await stack.result("@0", "tool", _A) == "appended"
    await stack.finish_attempt(result="the second report")
    assert json.loads(await call)["report"] == "the second report"
    ended = stack.status(stack.run_id)

    assert json.loads(await stack.call("workflow_write", action="resume", **resume))["report"] == "the second report"

    assert stack.status(stack.run_id) == ended
    assert (stack.counting_tool.lines, len(stack.scripts.launched)) == (["a", "a"], 2)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "report",
    ["the second report", "報告" * 6_000, "x" * (64 * 1024)],
    ids=["short", "unicode", "boundary"],
)
async def test_resume_call_delivered_again_after_a_later_resume_ended_returns_its_own_report_and_takes_nothing(
    stack: WorkflowStack,
    report: str,
) -> None:
    """A call that took a run once never takes it again: the run remembers each call that did, with how it ended.

    Another resume has owned the run since, so the first call is no longer the run's owner. Delivered again, it gets
    the report of its own attempt; no attempt starts, and its `rerun` is not applied a second time.
    """
    first = await _started(stack)
    await stack.result("@0", "tool", _A)
    await stack.finish_attempt(result="the first report")
    await _ended_job(stack, first["job_id"])
    resume = {"depth": 1, "call_id": "one-resume", "run_id": stack.run_id, "rerun": ["n1"]}
    call = asyncio.create_task(stack.call("workflow_write", action="resume", **resume))
    await stack.until(lambda: _run(stack).attempt == 2)
    assert await stack.result("@0", "tool", _A) == "appended"
    previous = _run(stack)
    stop = {"limiting_scope": "explicit_cap", "binding_cap_usd": 0.1}
    stack.store.note_budget_stop(previous.run_id, previous.epoch, previous.owner, stop, terminal=False)
    await stack.finish_attempt(result=report)
    original = json.loads(await call)
    assert original["report"] == report
    assert original["budget_stopped"]["binding_cap_usd"] == 0.1
    later = asyncio.create_task(
        stack.call("workflow_write", action="resume", depth=1, call_id="a-later-resume", run_id=stack.run_id),
    )
    await stack.until(lambda: _run(stack).attempt == 3)
    assert (await stack.submit("@0", "tool", _A)).cached
    newer = _run(stack)
    newer_stop = stop | {"binding_cap_usd": 0.2}
    stack.store.note_budget_stop(newer.run_id, newer.epoch, newer.owner, newer_stop, terminal=False)
    await stack.finish_attempt(result="the third report")
    assert json.loads(await later)["report"] == "the third report"
    ended = stack.status(stack.run_id)

    assert json.loads(await stack.call("workflow_write", action="resume", **resume)) == original
    with run_cost_budget_scope(RunCostBudget(1, child_budget_fraction=0.5)):
        received = json.loads(await stack.call("workflow_write", action="resume", **resume))
    assert received == original | {
        "budget_stopped": stop
        | {
            "run_spend_usd": 0,
            "run_cap_usd": 1,
            "run_remaining_usd": 1,
            "child_spend_usd": 0,
            "child_pool_cap_usd": 0.5,
            "lead_remaining_usd": 0.5,
            "cost_unknown": False,
            "can_admit_children": True,
            "child_remaining_usd": 0.5,
        },
    }

    assert stack.status(stack.run_id) == ended
    assert (stack.counting_tool.lines, len(stack.scripts.launched)) == (["a", "a"], 3)
    last = asyncio.create_task(
        stack.call("workflow_write", action="resume", depth=1, call_id="the-last-resume", run_id=stack.run_id),
    )
    await stack.until(lambda: _run(stack).attempt == 4)
    # Only the call the run was last taken from keeps its report: a run does not grow with each resume of it.
    [kept] = [claim for claim in _run(stack).claims.values() if claim]
    assert isinstance(kept, dict)
    assert kept["report"] == "the third report"
    assert kept["budget_stopped"] == stop | {"binding_cap_usd": 0.2}
    await stack.finish_attempt(result="the fourth report")
    assert json.loads(await last)["report"] == "the fourth report"


@pytest.mark.asyncio
@pytest.mark.parametrize("legacy_claim", [False, True], ids=["envelope", "legacy-claim"])
async def test_owner_that_a_store_upgrade_left_unrecorded_is_remembered_when_the_run_is_taken_from_it(
    stack: WorkflowStack,
    legacy_claim: bool,
) -> None:
    """A run from before runs remembered their takers names only its last owner: the takeover records that one too.

    So the call that owned the run at the upgrade, delivered again after a later resume ended, takes nothing and
    gets the report its own attempt ended with.
    """
    first = await _started(stack)
    await stack.result("@0", "tool", _A)
    await stack.finish_attempt(result="the first report")
    await _ended_job(stack, first["job_id"])
    resume = {"depth": 1, "call_id": "one-resume", "run_id": stack.run_id, "rerun": ["n1"]}
    call = asyncio.create_task(stack.call("workflow_write", action="resume", **resume))
    await stack.until(lambda: _run(stack).attempt == 2)
    assert await stack.result("@0", "tool", _A) == "appended"
    await stack.finish_attempt(result="the second report")
    original = json.loads(await call)
    assert original["report"] == "the second report"
    previous_owner = "inline:" + legacy_call_job_id(stack.context.execution_identity, "run", "one-resume")
    assert _run(stack).owner == previous_owner
    # What the upgrade of a store without `claims` leaves: the run's owner, and no record of who took it.
    set_run(stack.store, stack.run_id, claims={})
    later = asyncio.create_task(
        stack.call("workflow_write", action="resume", depth=1, call_id="a-later-resume", run_id=stack.run_id),
    )
    await stack.until(lambda: _run(stack).attempt == 3)
    assert (await stack.submit("@0", "tool", _A)).cached
    await stack.finish_attempt(result="the third report")
    assert json.loads(await later)["report"] == "the third report"

    if legacy_claim:
        # An old writer retained just the text in claims_json.
        set_run(stack.store, stack.run_id, claims=_run(stack).claims | {previous_owner: "the second report"})
    redelivery = await asyncio.wait_for(stack.call("workflow_write", action="resume", **resume), 5)
    assert redelivery == "the second report" if legacy_claim else json.loads(redelivery) == original

    assert (stack.counting_tool.lines, len(stack.scripts.launched), _run(stack).attempt) == (["a", "a"], 3, 3)


@pytest.mark.asyncio
async def test_invocation_that_took_a_run_before_takes_it_no_second_time_and_marks_no_call(
    stack: WorkflowStack,
) -> None:
    """The write that takes an ended run refuses an owner the run has had: a job whose record is gone gets no report.

    Its `rerun` marks nothing, in the same write that is refused.
    """
    first = await _started(stack)
    await stack.result("@0", "tool", _A)
    await stack.finish_attempt(result="the first report")
    await _ended_job(stack, first["job_id"])
    for owner in ("an-old-job", "a-later-job"):
        await stack.engine.reopen(stack.run_id, stack.context, owner=owner, job_id=owner)
        await stack.engine.launch(stack.run_id, stack.context, owner=owner)
        await stack.finish_attempt(result=f"the report of {owner}")
    ended = stack.status(stack.run_id)
    # The job that started the run, which the first takeover found as its owner, and the two that took it.
    assert ended[0].claims == {first["job_id"]: None, "an-old-job": None, "a-later-job": None}

    with pytest.raises(WorkflowRunStoreError, match=_TAKEN.format(stack.run_id)):
        await stack.engine.reopen(stack.run_id, stack.context, owner="an-old-job", job_id="an-old-job", rerun=["n1"])

    assert stack.status(stack.run_id) == ended
    assert (await stack.resume(stack.run_id)).attempt == 4
    assert (await stack.submit("@0", "tool", _A)).cached


@pytest.mark.asyncio
async def test_start_call_delivered_again_after_a_job_took_its_run_neither_stops_nor_receives_that_run(
    stack: WorkflowStack,
) -> None:
    """The call that started a run owns it no more once a resume took it: it is told so, and its leaving ends nothing."""
    start = {"depth": 1, "call_id": "one-start", "source": SCRIPT}
    call = asyncio.create_task(stack.call("workflow_write", action="start", **start))
    await stack.until(lambda: [run.state for run in stack.store.list_runs()] == [WorkflowRunState.RUNNING])
    stack.run_id = stack.store.list_runs()[0].run_id
    await stack.finish_attempt(result="the first report")
    assert json.loads(await call)["report"] == "the first report"
    handle = json.loads(await stack.call("workflow_write", action="resume", run_id=stack.run_id))
    await stack.until(lambda: _run(stack).attempt == 2)

    with pytest.raises(CallFailed, match=_TAKEN.format(stack.run_id)):
        await stack.call("workflow_write", action="start", **start)

    run = _run(stack)
    assert (run.state, run.job_id, stack.attempt.state) == (
        WorkflowRunState.RUNNING,
        handle["job_id"],
        ScriptRunState.RUNNING,
    )
    await stack.finish_attempt(result="the second report")
    assert await stack.collect(await _ended_job(stack, handle["job_id"])) == "the second report"


@pytest.mark.asyncio
@pytest.mark.parametrize("legacy", [False, True], ids=["current", "legacy"])
async def test_pass_deletes_no_intent_whose_start_is_being_admitted_again(
    stack: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
    legacy: bool,
) -> None:
    """An intent that an earlier primary left is its job's again once the start is delivered again.

    A pass during the legacy lookup or job acceptance must leave either format's intent alone.
    """
    lookup = WorkflowTools.has_job_reservation
    accept, at_accept, accepted = ToolJobStore.accept, asyncio.Event(), asyncio.Event()

    async def lookup_during_pass(
        toolkit: WorkflowTools,
        function_name: str,
        arguments: Mapping[str, Any],
        *,
        job_id: str,
    ) -> bool:
        assert await stack.maintain() == []
        return await lookup(toolkit, function_name, arguments, job_id=job_id)

    async def held(store: ToolJobStore, job_id: str, job_json: str) -> None:
        at_accept.set()
        await accepted.wait()
        await accept(store, job_id, job_json)

    start = {"call_id": "one-start", "source": SCRIPT}
    digest = legacy_call_job_id if legacy else call_job_id
    job_id = digest(stack.context.execution_identity, "run", "one-start")
    # As a kill between the two writes left it: the intent is saved, and no job with its ID is.
    intent = stack.reserve(SCRIPT, origin_job_id=job_id, job_id=job_id)
    await stack.restart(kill=True)
    monkeypatch.setattr(WorkflowTools, "has_job_reservation", lookup_during_pass)
    monkeypatch.setattr(ToolJobStore, "accept", held)

    again = asyncio.create_task(stack.call("workflow_write", action="start", **start))
    await asyncio.wait_for(at_accept.wait(), SETTLE_TIMEOUT_SECONDS)
    assert await stack.maintain() == []
    accepted.set()

    handle = json.loads(await again)
    assert (handle["job_id"], handle["run_id"]) == (job_id, intent.run_id)
    await stack.until(lambda: stack.store.get_run(intent.run_id).state is WorkflowRunState.RUNNING)
    assert len(stack.scripts.launched) == 1


@pytest.mark.asyncio
async def test_pass_that_judged_a_run_before_a_job_took_it_starts_no_attempt_for_that_job(
    stack: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The pass launches for the owner and the epoch it judged: a run that a resume took meanwhile is that job's."""
    await stack.start(SCRIPT)
    await stack.scripts.end(stack.attempt.run_id, ScriptRunState.FAILED)
    settle, wait = stack.engine.settle, stack.engine.wait
    judged, resumed, operating = asyncio.Event(), asyncio.Event(), asyncio.Event()

    async def slow_settle(run: WorkflowRun, **options: Any) -> WorkflowRun:  # noqa: ANN401
        judged.set()
        await resumed.wait()
        return await settle(run, **options)

    async def held_operation(run_id: str, *waiter: Any) -> WorkflowRun:  # noqa: ANN401
        if waiter:
            await operating.wait()
        return await wait(run_id, *waiter)

    monkeypatch.setattr(stack.engine, "settle", slow_settle)
    monkeypatch.setattr(stack.engine, "wait", held_operation)
    passing = asyncio.create_task(stack.maintain())
    await asyncio.wait_for(judged.wait(), SETTLE_TIMEOUT_SECONDS)
    # Another look ends the run, and a resume's job takes it; its operation has not launched yet.
    await settle(_run(stack))
    handle = json.loads(await stack.call("workflow_write", action="resume", run_id=stack.run_id))
    await stack.until(lambda: _run(stack).state is WorkflowRunState.STARTING)
    resumed.set()

    assert await passing == []
    run = _run(stack)
    assert (run.state, run.job_id, run.attempt, len(stack.scripts.launched)) == (
        WorkflowRunState.STARTING,
        handle["job_id"],
        1,
        1,
    )
    operating.set()
    await stack.until(lambda: _run(stack).attempt == 2)


@pytest.mark.asyncio
@pytest.mark.parametrize("stop", ["reply", "job"])
async def test_workflow_waiting_to_continue_is_owned_by_its_job_not_the_reply(
    stack: WorkflowStack,
    stop: str,
) -> None:
    """A workflow started in a reply can outlive it, but cancelling the workflow job prevents another attempt."""
    principal = stack.jobs.journal.principal("watcher@test")
    async with reply_span(
        principal,
        source_event_id="$workflow-source",
        room_id=stack.context.room_id,
        entity_name="watcher",
    ) as span:
        handle = await _started(stack)
    job_id = handle["job_id"]
    accepted = stack.jobs.retained_job(job_id)
    assert accepted is not None
    assert accepted.reply_id is None

    await stack.restart()
    assert [job.job_id for job in stack.jobs.awaiting_continuation()] == [job_id]
    assert await stack.recover() == []
    if stop == "job":
        await stack.call("job", action="cancel", job_id=job_id)
        job = await _ended_job(stack, job_id)
        assert await stack.maintain() == []
        assert (job.status, _run(stack).state, _run(stack).attempt, stack.scripts.launched) == (
            "cancelled",
            WorkflowRunState.CANCELLED,
            1,
            [],
        )
    else:
        principal = stack.jobs.journal.principal("watcher@test")
        recorded = await principal.replies.stop(span.reply_id, receipt_order=1, now_ns=time.time_ns())
        assert recorded is not None
        assert ReplyStopped(span.reply_id) in recorded.post_commit
        await cancel_stopped_reply_jobs(stack.context.runtime_paths, span.reply_id)
        assert [job.job_id for job in stack.jobs.awaiting_continuation()] == [job_id]
        await stack.next_primary()
        await stack.finish_attempt(result="the report")
        job = await _ended_job(stack, job_id)
        assert (job.status, await stack.collect(job), _run(stack).attempt, len(stack.scripts.launched)) == (
            "completed",
            "the report",
            2,
            1,
        )


@pytest.mark.asyncio
async def test_stop_that_a_restart_found_saved_delivers_the_report_of_a_run_that_had_completed(
    stack: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The run completed, its job was stopped before it saved the report, and MindRoom died with only the Stop saved.

    The next start settles the job as the stopped job's own handler would have: with the report of its own run.
    """
    wait, save = stack.engine.wait, ToolJobStore.save

    async def never_returns(*waiter: Any) -> WorkflowRun:  # noqa: ANN401
        await wait(*waiter)
        return await asyncio.Event().wait()  # type: ignore[return-value]

    dying: list[str] = []

    async def only_the_stop(store: ToolJobStore, job_id: str, job_json: str, *args: Any, **options: Any) -> None:  # noqa: ANN401
        # The primary that dies saves the Stop and nothing after it; the next one saves as usual.
        dying.append(store._runtime_generation)
        if store._runtime_generation == dying[0] and '"cancel_requested"' not in job_json:
            msg = "MindRoom is gone."
            raise OSError(msg)
        await save(store, job_id, job_json, *args, **options)

    monkeypatch.setattr(stack.engine, "wait", never_returns)
    handle = await _started(stack)
    await stack.finish_attempt(result="the report")
    monkeypatch.setattr(ToolJobStore, "save", only_the_stop)
    await stack.jobs.cancel(handle["job_id"], owner=stack.context.execution_identity, depth=0)
    await stack.until(lambda: [job.status for job in stack.jobs.retained_jobs()] != ["cancel_requested"])

    await stack.restart(kill=True)
    await stack.until(lambda: stack.jobs.retained_jobs()[0].status in ("completed", "cancelled"))

    [job] = stack.jobs.retained_jobs()
    assert (job.status, await stack.collect(job)) == ("completed", "the report")
    assert (_run(stack).state, _run(stack).result) == (WorkflowRunState.COMPLETED, "the report")


@pytest.mark.asyncio
@pytest.mark.parametrize("settled", [True, False], ids=["completed", "exited"])
async def test_restart_roster_miss_preserves_saved_workflow_report(
    stack: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
    settled: bool,
) -> None:
    """A run that reported and exited keeps its outcome even if the job never got to publish it."""

    async def park_job(_run_id: str, launch: Callable[[], Awaitable[WorkflowRun]], _owner: str) -> None:
        await launch()
        await asyncio.Event().wait()

    monkeypatch.setattr(stack.engine, "wait", park_job)
    job_id = (await _started(stack))["job_id"]
    if settled:
        await stack.finish_attempt(result="the report")
    else:
        await nodes.finish(stack.engine, stack.attempt, result="the report", error=None)
        await stack.scripts.end(stack.attempt.run_id, ScriptRunState.EXITED)
    assert _run(stack).state is (WorkflowRunState.COMPLETED if settled else WorkflowRunState.RUNNING)
    await stack.kill()
    assert [job.job_id for job in stack.jobs.awaiting_continuation()] == [job_id]

    async def reconcile_roster_miss() -> None:
        config, room_id = stack.context.config, stack.context.room_id
        config.matrix_sync = MatrixSyncConfig(mode="sliding")
        coordinator = stopped_job_coordinator(stack.jobs, config, stack.context.runtime_paths, stack.context)
        coordinator.workflow_engine = lambda: stack.engine
        bot = coordinator.bot_provider("watcher")
        assert bot is not None
        assert bot.client is not None
        cached = nio.MatrixRoom(room_id, "@watcher:test")
        bot.client.rooms = {room_id: cached}
        bot.observed_sliding_join.return_value = False
        bot.current_joined_room_ids = AsyncMock(return_value=frozenset())

        await coordinator._continue_stopped_jobs(stack.jobs)
        await asyncio.gather(*coordinator._room_roster_probes.values())
        await coordinator._continue_stopped_jobs(stack.jobs)
        assert bot.client.rooms[room_id] is cached

    await reconcile_roster_miss()
    if settled:
        job = await _ended_job(stack, job_id)
        assert (job.status, await stack.collect(job)) == ("completed", "the report")
    else:
        # A roster miss before maintenance sees the exited attempt must leave no terminal outcome or cancel intent.
        saved = await stack.jobs._store.load_by_id(job_id)
        assert saved is not None
        assert json.loads(saved.job_json)["status"] == "running"
        assert [waiting.job_id for waiting in stack.jobs.awaiting_continuation()] == [job_id]

    await stack.kill()
    assert await stack.maintain() == []
    await reconcile_roster_miss()
    [job] = stack.jobs.retained_jobs()
    assert (job.job_id, job.status, await stack.collect(job)) == (job_id, "completed", "the report")
    assert (_run(stack).state, _run(stack).attempt, stack.scripts.launched) == (WorkflowRunState.COMPLETED, 1, [])


@pytest.mark.asyncio
async def test_recorded_recipient_leave_cancels_a_recovering_workflow_even_after_rejoin(stack: WorkflowStack) -> None:
    """Durable membership transitions still stop abandoned work, including a job waiting to continue."""
    job_id = (await _started(stack))["job_id"]
    room_id = stack.context.room_id
    principal = stack.jobs.journal.principal("watcher@test")
    await admit_room_membership(principal, room_id, "join")
    await stack.kill()
    assert [job.job_id for job in stack.jobs.awaiting_continuation()] == [job_id]
    assert await stack.recover() == []
    assert (_run(stack).state, _run(stack).attempt) == (WorkflowRunState.STARTING, 1)

    bot = cast(
        "AgentBot",
        SimpleNamespace(
            agent_name="watcher",
            config=stack.context.config,
            first_sync_complete=False,
            runtime_paths=stack.context.runtime_paths,
            journal_principal=lambda: stack.jobs.journal.principal("watcher@test"),
            steward_duties=Mock(),
            _call_manager=None,
            _kept_rooms=set(),
            _sliding_room_demand={},
            _reply_runtime=SimpleNamespace(departed=AsyncMock()),
            _room_lifecycle=SimpleNamespace(forget_invited_room=AsyncMock(), on_contact_room_left=AsyncMock()),
        ),
    )
    for membership, previous in (("leave", "join"), ("join", "leave")):
        admission = await room_membership_admission(bot.journal_principal(), room_id, membership)
        assert admission is not None
        [record] = admission.records
        assert record.previous_membership == previous
        facts = await bot.journal_principal().admit_ingestion_batch(admission)
        await AgentBot._apply_ingestion_membership(bot, record, receipt_new=facts.record_facts[0].receipt_new)
        job = await _ended_job(stack, job_id)
        assert job.status == "cancelled"
        assert await stack.maintain() == []
        assert (_run(stack).state, _run(stack).attempt, stack.scripts.launched) == (WorkflowRunState.CANCELLED, 1, [])

    await stack.continue_jobs()
    assert await stack.maintain() == []
    [job] = stack.jobs.retained_jobs()
    assert (job.job_id, job.status, _run(stack).attempt, stack.scripts.launched) == (job_id, "cancelled", 1, [])


@pytest.mark.asyncio
async def test_launch_for_an_owner_or_an_epoch_the_run_no_longer_has_starts_nothing(stack: WorkflowStack) -> None:
    """Whoever launches says for whom and for which state of the run: a run that moved on is left as it is."""
    run = stack.reserve(SCRIPT, owner="inline:the-call-that-waits")

    for stale in ({"owner": "a-job-that-had-it-before"}, {"owner": run.owner, "epoch": run.epoch + 1}):
        left = await stack.engine.launch(run.run_id, stack.context, **stale)
        assert (left.state, left.attempt, stack.scripts.launched) == (WorkflowRunState.STARTING, 0, [])

    launched = await stack.engine.launch(run.run_id, stack.context, owner=run.owner, epoch=run.epoch)
    assert (launched.state, launched.attempt) == (WorkflowRunState.RUNNING, 1)


@pytest.mark.asyncio
async def test_pass_whose_launch_waited_while_another_owner_took_the_run_starts_nothing(stack: WorkflowStack) -> None:
    """The pass names the owner and the epoch it judged, so its launch is no launch for whoever has the run by then."""
    await stack.start(SCRIPT)
    await stack.scripts.end(stack.attempt.run_id, ScriptRunState.INTERRUPTED, reason=RUNTIME_RESTARTED)
    lock = stack.engine.condition(stack.run_id)
    settle, settled = stack.engine.settle, asyncio.Event()

    async def seen(*run: Any, **options: Any) -> WorkflowRun:  # noqa: ANN401
        try:
            return await settle(*run, **options)
        finally:
            await lock.acquire()
            settled.set()

    stack.engine.settle = seen  # type: ignore[method-assign]
    passing = asyncio.create_task(stack.maintain())
    await asyncio.wait_for(settled.wait(), SETTLE_TIMEOUT_SECONDS)
    await asyncio.sleep(0.05)
    # A cancel and a resume by a job, while the pass's launch waits for the run's lock.
    set_run(stack.store, stack.run_id, state=WorkflowRunState.CANCELLED)
    set_run(stack.store, stack.run_id, state=WorkflowRunState.STARTING, owner="the-job-of-a-resume")
    lock.release()

    assert await passing == []
    assert (_run(stack).state, _run(stack).attempt, len(stack.scripts.launched)) == (WorkflowRunState.STARTING, 1, 1)


@pytest.mark.asyncio
async def test_stop_of_a_resume_that_never_took_its_run_is_no_report_of_that_run(
    stack: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The run is still its last owner's, report included: the stopped job ends cancelled, and the run stays as it ended."""
    first = await _started(stack)
    await stack.finish_attempt(result="the first report")
    await _ended_job(stack, first["job_id"])
    monkeypatch.setattr(stack.engine, "reopen", lambda *_args, **_options: asyncio.Event().wait())
    handle = json.loads(await stack.call("workflow_write", action="resume", run_id=stack.run_id))

    await stack.jobs.cancel(handle["job_id"], owner=stack.context.execution_identity, depth=0)
    await wait_for_status(stack.jobs, handle["job_id"], "cancelled")

    run = _run(stack)
    assert (run.state, run.result, run.job_id) == (WorkflowRunState.COMPLETED, "the first report", first["job_id"])


@pytest.mark.asyncio
async def test_resume_call_delivered_again_while_its_run_still_runs_waits_for_that_run(stack: WorkflowStack) -> None:
    """The second delivery of a call that waits for its run is no second resume: it is not told to cancel the run first."""
    first = await _started(stack)
    await stack.finish_attempt(result="the first report")
    await _ended_job(stack, first["job_id"])
    resume = {"depth": 1, "call_id": "one-resume", "run_id": stack.run_id}
    calls = [asyncio.create_task(stack.call("workflow_write", action="resume", **resume))]
    await stack.until(lambda: _run(stack).attempt == 2)

    calls.append(asyncio.create_task(stack.call("workflow_write", action="resume", **resume)))
    await asyncio.sleep(0.1)
    await stack.finish_attempt(result="the second report")

    assert [json.loads(value)["report"] for value in await asyncio.gather(*calls)] == ["the second report"] * 2
    assert len(stack.scripts.launched) == 2


@pytest.mark.asyncio
async def test_attempt_after_an_interruption_starts_with_the_limits_the_agent_has_now(stack: WorkflowStack) -> None:
    """The job's own context and limits are those of its call: a replay starts with what the live runtime answers."""
    await _started(stack)
    stack.limits = WorkflowLimits(max_tool_calls_per_minute=7)

    await stack.scripts.end(stack.attempt.run_id, ScriptRunState.INTERRUPTED, reason=RUNTIME_RESTARTED)
    assert await stack.maintain() == []
    await stack.until(lambda: _run(stack).attempt == 2)

    limits = stack.scripts.limits[-1]
    assert limits is not None
    assert limits.max_tool_calls_per_minute == 7


@pytest.mark.asyncio
async def test_owner_can_steer_once_without_changing_earlier_inbox_reads(stack: WorkflowStack) -> None:
    """Owner mail uses the existing inbox and retry receipt without editing earlier reads."""
    await _started(stack)
    assert (await stack.result("@0", "inbox", {}))["messages"] == []
    waiting = await stack.submit("@1", "inbox", {"wait_seconds": 30})
    assert waiting.state is WorkflowNodeState.WAITING
    send = {"action": "steer", "run_id": stack.run_id, "message": "add a benchmark", "call_id": "one-steer"}

    first = json.loads(await stack.call("workflow_write", **send))
    assert json.loads(await stack.call("workflow_write", **send)) == first
    assert first["delivered"] == 1
    assert (await stack.result("@0", "inbox", {}))["messages"] == []
    received = (await stack.settled(waiting)).result["messages"]
    assert [(msg["from"], msg["origin"], msg["text"]) for msg in received] == [("owner", "owner", "add a benchmark")]
    assert (await stack.result("@2", "inbox", {}))["messages"] == []
    assert visible_messages(stack.store, stack.run_id, stack.store.nodes(stack.run_id)) == []


@pytest.mark.asyncio
async def test_live_controls_do_not_borrow_the_owners_grants(stack: WorkflowStack) -> None:
    """Only the same direct Matrix agent and requester in the exact conversation may intervene."""
    await _started(stack)
    ctx = stack.context
    other_contexts = [
        replace(ctx, target=replace(ctx.target, room_id="!other:example.org")),
        replace(ctx, target=replace(ctx.target, resolved_thread_id="$different-thread")),
        replace(ctx, requester_id="@other:example.org"),
        replace(ctx, agent_name="other"),
        replace(ctx, parent_turn_id="a normal delegate"),
        replace(ctx, turn_restrictions=TurnRestrictions(no_tools=True)),
        replace(ctx, tool_function_filter=lambda _: True),
        replace(ctx, target=replace(ctx.target, session_id=DETACHED_SESSION_ID)),
        replace(ctx, target=replace(ctx.target, session_id="different-session")),
    ]
    for action, arguments in [
        ("amend", {"source": SCRIPT, "reason": "edit"}),
        ("steer", {"message": "instruction"}),
        ("skip", {"node_id": "n10", "reason": "review"}),
    ]:
        for other in other_contexts:
            with pytest.raises(CallFailed, match=r"same conversation|No workflow run"):
                await stack.call("workflow_write", action=action, run_id=stack.run_id, context=other, **arguments)
        with cli_dispatch_scope(), pytest.raises(CallFailed, match="same conversation"):
            await stack.call("workflow_write", action=action, run_id=stack.run_id, **arguments)
    assert stack.store.amendments(stack.run_id) == []
    assert (await stack.result("@0", "inbox", {}))["messages"] == []


@pytest.mark.asyncio
@pytest.mark.parametrize("source_options", [{}, {"source": SCRIPT, "path": "edit.py"}], ids=["neither", "both"])
async def test_amend_requires_exactly_one_source_or_path(stack: WorkflowStack, source_options: dict[str, str]) -> None:
    """The source validation must not recommend the forbidden name argument."""
    await _started(stack)
    with pytest.raises(CallFailed, match=r"(?i)exactly one of source or path"):
        await stack.call("workflow_write", action="amend", run_id=stack.run_id, reason="edit", **source_options)
    assert stack.store.amendments(stack.run_id) == []


@pytest.mark.asyncio
async def test_amendment_admission_deduplicates_a_path_and_overtakes_on_report(stack: WorkflowStack) -> None:
    """One concurrent edit wins, retries use the stored receipt, and reporting ends admission."""
    first = await _started(stack)
    path = stack.context.agent_workspace_root(create=True) / "amend.py"
    path.write_text(SCRIPT)
    send = {"action": "amend", "run_id": stack.run_id, "reason": "benchmark", "path": path.name}
    call_ids = ("path", "competing")
    outcomes = await asyncio.gather(
        *(stack.call("workflow_write", **send, call_id=call_id) for call_id in call_ids),
        return_exceptions=True,
    )
    [(winner, queued)] = [
        (call_id, result) for call_id, result in zip(call_ids, outcomes, strict=True) if isinstance(result, str)
    ]
    [conflict] = [result for result in outcomes if isinstance(result, CallFailed)]
    assert "already queued" in str(conflict)
    path.unlink()
    assert await stack.call("workflow_write", **send, call_id=winner) == queued

    # A failing report is not a cut, and the report immediately disallows controls even before process exit.
    await nodes.finish(stack.engine, stack.attempt, result=None, error="original failed")
    [decision] = stack.store.amendments(stack.run_id)
    assert decision.status == "overtaken"
    assert json.loads(await stack.call("workflow_write", **send, call_id=winner))["status"] == "overtaken"
    with pytest.raises(CallFailed, match="no longer accepting"):
        await stack.call("workflow_write", action="steer", run_id=stack.run_id, message="too late")
    await stack.end_attempt(ScriptRunState.FAILED)
    assert (await _ended_job(stack, first["job_id"])).status == "failed"
    with pytest.raises(CallFailed, match="no longer accepting live controls"):
        await stack.call("workflow_write", **send, call_id="after-end")
    assert json.loads(await stack.call("workflow_write", **send, call_id=winner))["status"] == "overtaken"


@pytest.mark.asyncio
async def test_sdk_without_live_handoff_support_keeps_running(stack: WorkflowStack) -> None:
    """A worker that predates the continuation header does not receive an offer it cannot understand."""
    first = await _started(stack)
    await stack.call("workflow_write", action="amend", run_id=stack.run_id, source=SCRIPT, reason="new SDK needed")
    assert await stack.result("@0", "tool", _A) == "appended"
    [decision] = stack.store.amendments(stack.run_id)
    assert decision.status == "rejected"
    assert "worker SDK" in (decision.detail or "")
    await stack.finish_attempt(result="original")
    assert (await _ended_job(stack, first["job_id"])).status == "completed"


@pytest.mark.asyncio
async def test_stop_intent_refuses_new_controls_while_revocation_waits(
    stack: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Committed receipts survive Stop, but no new work is admitted while revocation is pending."""
    handle = await _started(stack)
    reached, release = asyncio.Event(), asyncio.Event()
    original_revoke = stack.scripts.revoke

    async def revoke(run_id: str, *, reason: str) -> None:
        reached.set()
        await release.wait()
        await original_revoke(run_id, reason=reason)

    monkeypatch.setattr(stack.scripts, "revoke", revoke)
    run = _run(stack)
    gated = stack.store.put_node(
        WorkflowNode(
            run_id=run.run_id,
            key="@0",
            kind="agent",
            lane="",
            idx=0,
            digest="agent",
            request={},
            attempt=run.attempt,
        ),
        run.epoch,
    )

    async def allowed() -> Outcome:
        return WorkflowNodeState.COMPLETED, None, None

    control = {"run_id": handle["run_id"], "action": "steer", "message": "next"}
    committed = await stack.call("workflow_write", **control, call_id="first")
    attempt = stack.attempt
    stopping = asyncio.create_task(stack.engine.cancel(stack.run_id, reason="stop"))
    try:
        await asyncio.wait_for(reached.wait(), timeout=SETTLE_TIMEOUT_SECONDS)
        with pytest.raises(CallFailed, match="no longer accepting live controls"):
            await stack.call("workflow_write", **control, call_id="late")
        assert await stack.call("workflow_write", **control, call_id="first") == committed
        with pytest.raises(CallFailed, match="no longer accepting live controls"):
            await stack.call("workflow_write", action="amend", run_id=stack.run_id, source=SCRIPT, reason="review")
        with pytest.raises(SupersededAttemptError):
            await nodes.submit_node(stack.engine, attempt, NodeRequest("@0", "value", {"op": "now"}, {}))
        with pytest.raises(SupersededAttemptError):
            await nodes.finish(stack.engine, attempt, result="too late", error=None)
        await nodes.start_gated(stack.engine, run, gated, allowed)
        assert stack.engine._runs[run.run_id].places is None
    finally:
        release.set()
        await stopping


@pytest_asyncio.fixture
async def reload_stack(tmp_path: Path, workflow_database: ResolvedStoreDatabase) -> AsyncIterator[WorkflowStack]:
    """Use the normal owner and engine with either real backend."""
    with workflow_stack(tmp_path, database=workflow_database, extra_tools=("workflow",)) as stack:
        await stack.start(SCRIPT)
        try:
            yield stack
        finally:
            await stack.engine.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("kind", "args", "meta"),
    [
        ("group", {"op": "parallel"}, {"members": [1]}),
        ("tool", {"toolkit": "counter", "function": 1, "arguments": {}}, {}),
        ("ask", {"question": "Review?", "options": [f"Choice {i}" for i in range(21)]}, {}),
        ("sleep", {"seconds": 10**20}, {}),
    ],
    ids=["group-members", "tool-envelope", "ask-options", "sleep-overflow"],
)
async def test_candidate_must_validate_request_before_transfer(
    reload_stack: WorkflowStack,
    kind: str,
    args: dict[str, object],
    meta: dict[str, object],
) -> None:
    """A first new root call that fails before recording is not evidence of a successful replay."""
    stack = reload_stack
    attempt = stack.attempt
    original = WORKFLOW_INITIAL_CONTINUATION
    proposal = json.loads(
        await stack.call("workflow_write", action="amend", run_id=stack.run_id, source=SCRIPT, reason="review"),
    )
    with pytest.raises(amendments.AmendmentControl, match=r"^offer$"):
        await nodes.finish(stack.engine, attempt, result="original", error=None, continuation=original)
    async with stack.http() as client:
        invalid = await client.post(
            "nodes",
            json={"key": "@0", "kind": kind, "args": args, "meta": meta},
            headers={"X-Workflow-Continuation": f"v:{proposal['id']}"},
        )
    assert (invalid.status_code, invalid.json()["detail"]) == (412, {"amendment": "rejected"})
    await nodes.finish(stack.engine, attempt, result="original", error=None, continuation=original)
    assert (_run(stack).revision, _run(stack).result, stack.store.nodes(stack.run_id)) == (None, "original", [])


@pytest.mark.asyncio
async def test_candidate_transfers_before_a_new_tool_call_fails_durably(reload_stack: WorkflowStack) -> None:
    """A well-formed request can take over even though the new call cannot execute."""
    stack = reload_stack
    run = _run(stack)
    proposal = json.loads(
        await stack.call("workflow_write", action="amend", run_id=run.run_id, source=SCRIPT, reason="review"),
    )
    revision = proposal["id"]
    original = {"X-Workflow-Continuation": WORKFLOW_INITIAL_CONTINUATION}
    request = {"key": "@0", "kind": "tool", "args": tool_args(None, "not_a_workflow_tool")}
    async with stack.http() as client:
        offer = await client.post("nodes", json=request, headers=original)
        assert (offer.status_code, offer.json()["detail"]["amendment"]) == (412, "offer")
        transfer = await client.post("nodes", json=request, headers={"X-Workflow-Continuation": f"v:{revision}"})
        assert (transfer.status_code, transfer.json()["detail"]) == (412, {"amendment": "applied"})
        assert stack.store.nodes(run.run_id) == []
        assert (await client.post("nodes", json=request, headers=original)).status_code == 409
        failed = await client.post("nodes", json=request, headers={"X-Workflow-Continuation": revision})
    assert (failed.status_code, failed.json()["state"]) == (200, "failed")
    [node] = stack.store.nodes(run.run_id)
    assert (node.attempt, node.generation, node.error) == (
        run.attempt,
        1,
        {"kind": "failed", "message": "Tool is unavailable"},
    )
    current = _run(stack)
    assert (current.revision, current.attempt, current.epoch) == (revision, run.attempt, run.epoch)


@pytest.mark.asyncio
async def test_get_identifies_source_read_before_amendment_transfer(
    reload_stack: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The digest labels the included source even if the receipts are read after the transfer."""
    stack = reload_stack
    run = _run(stack)
    attempt = stack.attempt
    original = WORKFLOW_INITIAL_CONTINUATION
    proposal = json.loads(
        await stack.call(
            "workflow_write",
            action="amend",
            run_id=run.run_id,
            source=SCRIPT + "\n# Edited\n",
            reason="review",
        ),
    )
    with pytest.raises(amendments.AmendmentControl, match=r"^offer$"):
        await nodes.finish(stack.engine, attempt, result="original", error=None, continuation=original)
    hold = HeldWrite(stack.store, "amendments", monkeypatch)
    read = asyncio.create_task(stack.call("workflow_read", action="get", run_id=run.run_id, include_source=True))
    try:
        await hold.reached()
        with pytest.raises(amendments.AmendmentControl, match=r"^applied$"):
            await nodes.finish(stack.engine, attempt, result="edited", error=None, continuation=f"v:{proposal['id']}")
    finally:
        await hold.release()
    observed = json.loads(await read)
    [receipt] = observed["amendments"]
    assert (observed["source"], observed["source_digest"]) == (run.source, run.source_digest)
    assert (receipt["status"], receipt["from_digest"], receipt["to_digest"]) == (
        "applied",
        run.source_digest,
        _run(stack).source_digest,
    )
    assert receipt["from_digest"] != receipt["to_digest"]
    without_source = json.loads(await stack.call("workflow_read", action="get", run_id=run.run_id))
    assert "source_digest" not in without_source


@pytest.mark.asyncio
@pytest.mark.parametrize("workflow_database", ["sqlite", "postgres"], indirect=True)
@pytest.mark.parametrize("transport", ["crew", "relay"])
@pytest.mark.parametrize("action", ["steer", "amend"])
async def test_live_control_cannot_cross_the_runs_saved_transport(
    tmp_path: Path,
    workflow_database: ResolvedStoreDatabase,
    transport: str,
    action: str,
) -> None:
    """A direct turn cannot act for a root run that its agent started through a different bot."""
    with workflow_stack(
        tmp_path,
        database=workflow_database,
        extra_tools=("workflow",),
        other_agents=("relay",),
    ) as stack:
        direct = stack.context
        direct.config.teams["crew"] = TeamConfig(display_name="Crew", role="Review", agents=[direct.agent_name])
        stack.context = replace(direct, transport_agent_name=transport)
        run = await stack.start(SCRIPT)
        try:
            assert run.execution_identity == serialize_tool_execution_identity(stack.context.execution_identity)
            assert stack.engine.live_control_refusal(run)() is None  # The saved transport has access.
            path = direct.agent_workspace_root(create=True) / "candidate.py"
            path.write_text(SCRIPT)
            options = {"message": "once"} if action == "steer" else {"path": path.name, "reason": "review"}
            for context in (stack.context, direct):
                with pytest.raises(CallFailed, match="direct owner in the same conversation"):
                    await stack.call("workflow_write", action=action, run_id=run.run_id, context=context, **options)
            assert stack.store.amendments(run.run_id) == []
            assert peers.all_messages(stack.store, run.run_id) == []
        finally:
            await stack.engine.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("workflow_database", ["sqlite", "postgres"], indirect=True)
async def test_live_control_accepts_a_direct_followup_in_the_same_resolved_thread(
    tmp_path: Path,
    workflow_database: ResolvedStoreDatabase,
) -> None:
    """The initiating room event and a follow-up resolve to the same direct owner and session."""
    with workflow_stack(tmp_path, database=workflow_database, extra_tools=("workflow",)) as stack:
        followup = stack.context
        root = followup.resolved_thread_id
        start = MessageTarget.resolve(
            room_id=followup.room_id,
            thread_id=None,
            reply_to_event_id=root,
            thread_start_root_event_id=root,
        )
        assert start.source_thread_id != followup.thread_id
        stack.context = replace(followup, target=start)
        saved = serialize_tool_execution_identity(stack.context.execution_identity)
        # The saved producer may express self transport implicitly and use the source thread field.
        run = await stack.start(SCRIPT, execution_identity=saved | {"transport_agent_name": None, "thread_id": None})
        try:
            await stack.call("workflow_write", action="steer", run_id=run.run_id, context=followup, message="yes")
            await stack.call(
                "workflow_write",
                action="amend",
                run_id=run.run_id,
                context=followup,
                source=SCRIPT,
                reason="review",
            )
            assert [mail["text"] for mail in peers.all_messages(stack.store, run.run_id)] == ["yes"]
            assert [proposal.status for proposal in stack.store.amendments(run.run_id)] == ["queued"]
        finally:
            await stack.engine.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("action", ["steer", "amend"])
async def test_ad_hoc_team_caller_cannot_use_the_elected_agents_live_control(
    reload_stack: WorkflowStack,
    action: str,
) -> None:
    """An approved member call inherits team scope even when its Matrix bot is the agent itself."""
    stack = reload_stack
    context = stack.context
    scope = resolve_bound_team_scope(member_names=[context.agent_name, "other"], config=context.config, team_name=None)
    toolkit = WorkflowTools(context.config)
    tool = toolkit_job_tools(toolkit, authored_name="workflow")["workflow_write"]
    actor = job_actor(tool, name=context.agent_name, team=True)
    call = ToolCallContext(
        run_id="team-member",
        session_id=context.session_id,
        call_id="control",
        user_id=context.requester_id,
        history_scope=scope,
        human_approved=True,
    )
    options = {"message": "no"} if action == "steer" else {"source": SCRIPT, "reason": "no"}
    assert context.execution_identity.recipient == context.agent_name
    async with execution_resources():
        with tool_runtime_context(context):
            outcome = await execute_tool_call(
                tool.function,
                {"action": action, "run_id": stack.run_id, **options},
                call,
                middleware=with_job_admission(actor, ()),
            )
    assert outcome.is_error
    assert "direct owner in the same conversation" in outcome.content
    assert peers.all_messages(stack.store, stack.run_id) == []
    assert stack.store.amendments(stack.run_id) == []


@pytest.mark.asyncio
async def test_unreadable_live_control_owner_is_refused_before_amendment_lookup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A missing owner identity is not an authorization fallback or a way to query receipts or paths."""
    with workflow_stack(tmp_path, extra_tools=("workflow",)) as stack:
        run = await stack.start(SCRIPT, execution_identity={})
        try:

            def unexpected_lookup(*_args: object) -> None:
                pytest.fail("A caller without a matching saved owner cannot look up an amendment receipt.")

            monkeypatch.setattr(stack.store, "amendment", unexpected_lookup)
            with pytest.raises(CallFailed, match="direct owner in the same conversation"):
                await stack.call("workflow_write", action="amend", run_id=run.run_id, path="missing.py", reason="no")
        finally:
            await stack.engine.close()


def _code_mode_only(config: Config, agent_name: str) -> Config:
    updated = config.model_copy(deep=True)  # Publish a new config, as on a production reload.
    updated.agents[agent_name].tools = ["code_mode", ToolConfigEntry(name="workflow", defer="code_mode")]
    return updated


@pytest.mark.asyncio
@pytest.mark.parametrize("workflow_database", ["sqlite", "postgres"], indirect=True)
@pytest.mark.parametrize("action", ["steer", "amend"])
@pytest.mark.parametrize("shutdown", [False, True], ids=["reload", "shutdown"])
async def test_live_control_submission_rechecks_authority_at_writer(
    reload_stack: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
    action: str,
    shutdown: bool,
) -> None:
    """Revocation or shutdown after the live check cannot admit new mail or a proposal."""
    stack = reload_stack
    config = stack.context.config
    stack.context = replace(stack.context, config_provider=lambda: config)
    arguments = {"message": "fresh mail"} if action == "steer" else {"source": SCRIPT, "reason": "review"}
    hold = (
        HeldWrite(workflow_module, "steer", monkeypatch)
        if action == "steer"
        else HeldWrite(stack.store, "propose_amendment", monkeypatch)
    )
    submitting = asyncio.create_task(stack.call("workflow_write", run_id=stack.run_id, action=action, **arguments))
    try:
        await hold.reached()
        if shutdown:
            stack.engine.begin_shutdown()
        else:
            config = _code_mode_only(config, stack.context.agent_name)
    finally:
        await hold.release()
    with pytest.raises(CallFailed, match="access is unavailable"):
        await submitting
    assert stack.store.amendments(stack.run_id) == []
    assert peers.all_messages(stack.store, stack.run_id) == []


async def _live_membership(
    stack: WorkflowStack,
    *,
    independent: bool = False,
) -> tuple[dict[str, None], AgentReplyMembershipIndex]:
    """Use the production workflow lifecycle and resolver over a synced bot and published grant rooms."""
    context = stack.context
    config = with_responder_access(context.config, context.agent_name, members_of_rooms=["grant", "backup"])
    index = await membership_index(
        config,
        {
            "grant": {context.requester_id, "@other:example.test"},
            "backup": {context.requester_id} if independent else set(),
        },
    )
    rooms = dict.fromkeys([context.room_id])
    loop_thread = threading.get_ident()

    def resolve(_identity: object, **_owner: object) -> ToolRuntimeContext:
        assert threading.get_ident() == loop_thread
        return context

    bot = SimpleNamespace(
        running=True,
        first_sync_complete=True,
        client=SimpleNamespace(rooms=rooms),
        config=config,
        orchestrator=SimpleNamespace(agent_reply_memberships=index),
        tool_runtime_support=SimpleNamespace(context_for_identity=resolve),
    )
    resolver = _LiveScriptRuntimeResolver(context.runtime_paths, lambda _name: bot, lambda _run: None)  # type: ignore[arg-type]
    script_runtime = SimpleNamespace(
        resolver=resolver,
        config_provider=lambda: config,
        workflow_control_changed=asyncio.Event(),
    )
    lifecycle = WorkflowRuntimeLifecycle(engine=stack.engine, script_runtime=script_runtime)  # type: ignore[arg-type]
    await lifecycle.start()
    assert lifecycle._access(_run(stack)) is context
    return rooms, index


@pytest.mark.asyncio
@pytest.mark.usefixtures("enforce_turn_authorization")
@pytest.mark.parametrize(
    ("workflow_database", "action", "change"),
    [
        ("sqlite", "steer", "bot"),
        ("postgres", "amend", "bot"),
        ("sqlite", "amend", "grant"),
        ("postgres", "steer", "grant"),
        ("sqlite", "steer", "unrelated"),
        ("postgres", "amend", "independent"),
    ],
    indirect=["workflow_database"],
)
async def test_live_control_rechecks_membership_at_writer(
    reload_stack: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
    action: str,
    change: str,
) -> None:
    """A change after the on-loop sample fences only the controls no longer authorized by the same config."""
    stack = reload_stack
    rooms, index = await _live_membership(stack, independent=change == "independent")
    context, config = stack.context, stack.context.current_config
    arguments = {"message": "fresh mail"} if action == "steer" else {"source": SCRIPT, "reason": "review"}
    hold = (
        HeldWrite(workflow_module, "steer", monkeypatch)
        if action == "steer"
        else HeldWrite(stack.store, "propose_amendment", monkeypatch)
    )
    submitting = asyncio.create_task(stack.call("workflow_write", run_id=stack.run_id, action=action, **arguments))
    try:
        await hold.reached()
        if change == "bot":
            rooms.pop(context.room_id)
        else:
            leaving = "@other:example.test" if change == "unrelated" else context.requester_id
            assert index.apply_member_event(
                config,
                "!grant:example.com",
                member_event(leaving, "leave", "join"),
                control_user_id=OBSERVER_USER_ID,
            )
    finally:
        await hold.release()
    assert context.current_config is config
    if change in ("bot", "grant"):
        with pytest.raises(CallFailed, match="access is unavailable"):
            await submitting
        assert not stack.store.amendments(stack.run_id)
        assert not peers.all_messages(stack.store, stack.run_id)
    elif action == "amend":
        assert json.loads(await submitting)["status"] == "queued"
    else:
        assert json.loads(await submitting)["delivered"] == 1


@pytest.mark.asyncio
@pytest.mark.usefixtures("enforce_turn_authorization")
@pytest.mark.parametrize("workflow_database", ["postgres"], indirect=True)
async def test_live_control_rechecks_membership_on_postgres_retry(
    reload_stack: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The retry cannot commit a control whose initially authorized write was rolled back after membership loss."""
    from psycopg.errors import SerializationFailure  # noqa: PLC0415 - Optional PostgreSQL test dependency.

    stack = reload_stack
    rooms, _ = await _live_membership(stack)
    send = peers._send
    rolled_back = False

    def retry_after_first_send(*args: Any, **kwargs: Any) -> dict[str, object]:  # noqa: ANN401 - store callback arguments
        nonlocal rolled_back
        receipt = send(*args, **kwargs)
        if not rolled_back:
            rooms.clear()
            rolled_back = True
            raise SerializationFailure
        return receipt

    monkeypatch.setattr(peers, "_send", retry_after_first_send)
    with pytest.raises(CallFailed, match="access is unavailable"):
        await stack.call("workflow_write", run_id=stack.run_id, action="steer", message="no mail")
    assert rolled_back
    assert not peers.all_messages(stack.store, stack.run_id)


@pytest.mark.asyncio
@pytest.mark.parametrize("workflow_database", ["sqlite", "postgres"], indirect=True)
@pytest.mark.parametrize("phase", ["reload", "shutdown", "closed"])
async def test_inaccessible_live_controls_keep_receipts(
    reload_stack: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
    phase: str,
) -> None:
    """Only a committed receipt may be returned to an owner without fresh live-control access."""
    stack = reload_stack
    config = stack.context.config
    stack.context = replace(stack.context, config_provider=lambda: config)
    path = stack.context.agent_workspace_root(create=True) / "amend.py"
    path.write_text(SCRIPT)
    amend = {"action": "amend", "run_id": stack.run_id, "path": path.name, "reason": "review"}
    steer = {"action": "steer", "run_id": stack.run_id, "message": "once"}
    committed = [
        await stack.call("workflow_write", **control, call_id="original-" + control["action"])
        for control in (amend, steer)
    ]
    if phase == "closed":
        await stack.engine.close()
    elif phase == "shutdown":
        stack.engine.begin_shutdown()
    else:
        config = _code_mode_only(config, stack.context.agent_name)

    async def unexpected_source(*_args: object, **_kwargs: object) -> bytes:
        pytest.fail("An unauthorized fresh amendment must not resolve its source path.")

    monkeypatch.setattr(stack.scripts, "resolve_source", unexpected_source)
    for control, receipt in zip((amend, steer), committed, strict=True):
        assert await stack.call("workflow_write", **control, call_id="original-" + control["action"]) == receipt
        with pytest.raises(CallFailed, match=r"access is unavailable|no longer accepting live controls"):
            await stack.call("workflow_write", **control, call_id="fresh-" + control["action"])
    messages = peers.all_messages(stack.store, stack.run_id)
    assert [mail["text"] for mail in messages] == ["once"]
    assert len(stack.store.amendments(stack.run_id)) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("workflow_database", ["postgres"], indirect=True)
@pytest.mark.parametrize("action", ["steer", "amend"])
@pytest.mark.parametrize("shutdown", [False, True], ids=["reload", "shutdown"])
async def test_live_control_rechecks_authority_on_postgres_retry(
    reload_stack: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
    action: str,
    shutdown: bool,
) -> None:
    """A fresh transaction that lost its first write to serialization must not use a stale admission."""
    from psycopg.errors import SerializationFailure  # noqa: PLC0415 - Optional PostgreSQL test dependency.

    stack = reload_stack
    config = stack.context.config
    stack.context = replace(stack.context, config_provider=lambda: config)
    rolled_back = False
    target, name = (peers, "_send") if action == "steer" else (store_module, "_append_log")
    write = getattr(target, name)

    def fail_retry() -> None:
        raise SerializationFailure

    retry = SimpleNamespace(fail=fail_retry)
    hold = HeldWrite(retry, "fail", monkeypatch)

    def roll_back(*args: object, **kwargs: object) -> object:
        nonlocal rolled_back
        result = write(*args, **kwargs)
        if not rolled_back and (action == "steer" or args[2] == "Workflow amendment queued."):
            rolled_back = True
            retry.fail()
        return result

    monkeypatch.setattr(target, name, roll_back)
    arguments = {"message": "no mail"} if action == "steer" else {"source": SCRIPT, "reason": "review"}
    submitting = asyncio.create_task(stack.call("workflow_write", run_id=stack.run_id, action=action, **arguments))
    try:
        await hold.reached()  # The first transaction already passed admission.
        if shutdown:
            stack.engine.begin_shutdown()
        else:
            config = _code_mode_only(config, stack.context.agent_name)
    finally:
        await hold.release()
    with pytest.raises(CallFailed, match="access is unavailable"):
        await submitting
    assert rolled_back
    assert stack.store.amendments(stack.run_id) == []
    assert peers.all_messages(stack.store, stack.run_id) == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("workflow_database", "reload_at"),
    [("sqlite", "offer"), ("postgres", "offer"), ("sqlite", "commit"), ("postgres", "retry"), ("sqlite", "admitted")],
    indirect=["workflow_database"],
)
async def test_amendment_requires_direct_workflow_after_reload(  # noqa: PLR0915 - durable offer, retry and report
    reload_stack: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
    reload_at: str,
) -> None:
    """Reload before admission wins and restores the offered cut; an admitted transfer still wins."""
    stack = reload_stack
    resolve_owner, loop_thread = stack.engine.owner_access, threading.get_ident()

    def loop_access(run: WorkflowRun) -> ResumeAccess:
        assert threading.get_ident() == loop_thread
        return resolve_owner(run)

    monkeypatch.setattr(stack.engine, "owner_access", loop_access)
    attempt = stack.attempt
    original = WORKFLOW_INITIAL_CONTINUATION
    read = NodeRequest("@0", "value", {"op": "now"}, {})
    await nodes.submit_node(stack.engine, attempt, read, continuation=original)
    proposal = json.loads(
        await stack.call("workflow_write", action="amend", run_id=stack.run_id, source=SCRIPT, reason="review"),
    )
    revision = proposal["id"]
    if reload_at != "offer":
        with pytest.raises(amendments.AmendmentControl, match=r"^offer$"):
            await nodes.finish(stack.engine, attempt, result="original", error=None, continuation=original)
        await nodes.submit_node(stack.engine, attempt, read, continuation=f"v:{revision}")
    config = stack.context.config
    if reload_at in ("admitted", "retry"):
        write = store_module._write_run
        rolled_back = False

        def maybe_retry(db: WorkflowConnection, run: WorkflowRun, changes: dict[str, object]) -> WorkflowRun:
            nonlocal rolled_back
            updated = write(db, run, changes)
            if reload_at == "retry" and changes.get("revision") == revision and not rolled_back:
                from psycopg.errors import SerializationFailure  # noqa: PLC0415 - Optional PostgreSQL test dependency.

                rolled_back = True
                raise SerializationFailure
            return updated

        monkeypatch.setattr(store_module, "_write_run", maybe_retry)
        hold = HeldWrite(
            store_module,
            "_write_run",
            monkeypatch,
            lambda _, __, changes: changes.get("revision") == revision,
        )
    else:
        status = "validating" if reload_at == "offer" else "applied"
        hold = HeldWrite(stack.store, "decide_amendment", monkeypatch, lambda *args, **_kwargs: args[2] == status)
    if reload_at != "commit":
        stack.context = replace(stack.context, config_provider=lambda: config)
    report = asyncio.create_task(
        nodes.finish(
            stack.engine,
            attempt,
            result="original" if reload_at == "offer" else "amended",
            error=None,
            continuation=original if reload_at == "offer" else f"v:{revision}",
        ),
    )
    try:
        await hold.reached()
        if reload_at != "commit":
            config = config.model_copy(deep=True)  # Production publishes a new config instance.
        config.agents[stack.context.agent_name].tools = [
            "counter",
            "code_mode",
            ToolConfigEntry(name="workflow", defer="code_mode"),
        ]
    finally:
        await hold.release()
    if reload_at == "offer":
        await report
    else:
        outcome = "applied" if reload_at == "admitted" else "rejected"
        with pytest.raises(amendments.AmendmentControl, match=f"^{outcome}$"):
            await report
        current = revision if reload_at == "admitted" else original
        await nodes.finish(stack.engine, attempt, result="current", error=None, continuation=current)
    accepted = reload_at == "admitted"
    [decision] = stack.store.amendments(stack.run_id)
    [node] = stack.store.nodes(stack.run_id)
    assert (_run(stack).revision, decision.status, node.protected) == (
        (revision, "applied", NodeProtection.SEALED) if accepted else (None, "rejected", NodeProtection.NONE)
    )
    assert _run(stack).result == ("original" if reload_at == "offer" else "current")


@pytest.mark.asyncio
async def test_close_drains_report_before_its_first_task_step(stack: WorkflowStack) -> None:
    """Close is already runnable when finish registers its task, and a disconnected waiter cannot undo the report."""
    await _started(stack)
    attempt = stack.attempt
    report = asyncio.create_task(nodes.finish(stack.engine, attempt, result="current", error=None))
    asyncio.get_running_loop().call_soon(report.cancel)
    closing = asyncio.create_task(stack.engine.close())
    with pytest.raises(asyncio.CancelledError):
        await report
    await asyncio.wait_for(closing, timeout=SETTLE_TIMEOUT_SECONDS)
    assert _run(stack).result == "current"


@pytest.mark.asyncio
@pytest.mark.parametrize("workflow_database", ["postgres"], indirect=True)
async def test_offer_retry_rechecks_shutdown_before_sealing_cut(
    reload_stack: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An offered cut rolled back by serialization cannot be created by its retry during drain."""
    from psycopg.errors import SerializationFailure  # noqa: PLC0415 - Optional PostgreSQL test dependency.

    stack = reload_stack
    attempt = stack.attempt
    original = WORKFLOW_INITIAL_CONTINUATION
    await nodes.submit_node(stack.engine, attempt, NodeRequest("@0", "value", {"op": "now"}, {}), continuation=original)
    await stack.call("workflow_write", action="amend", run_id=stack.run_id, source=SCRIPT, reason="review")
    offer = store_module._offer_cut
    calls = 0

    def roll_back(
        connection: WorkflowConnection,
        run: WorkflowRun,
        pending: WorkflowRow,
        *,
        skipped_group: str | None,
    ) -> tuple[str, list[WorkflowNode]] | None:
        nonlocal calls
        calls += 1
        result = offer(connection, run, pending, skipped_group=skipped_group)
        if calls == 1:
            raise SerializationFailure
        return result

    monkeypatch.setattr(store_module, "_offer_cut", roll_back)
    hold = HeldWrite(store_module, "_offer_cut", monkeypatch)
    report = asyncio.create_task(
        nodes.finish(stack.engine, attempt, result="current", error=None, continuation=original),
    )
    try:
        await hold.reached()
        stack.engine.begin_shutdown()
    finally:
        await hold.release()
    await report
    [saved] = stack.store.nodes(stack.run_id)
    [decision] = stack.store.amendments(stack.run_id)
    assert (calls, saved.protected, decision.status, _run(stack).result) == (
        1,
        NodeProtection.NONE,
        "overtaken",
        "current",
    )


@pytest.mark.asyncio
async def test_shutdown_drains_parked_original_without_accepting_candidate(
    stack: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A validation revision cannot take over during drain, and a retry of the original report does not reoffer."""
    await _started(stack)
    attempt = stack.attempt
    proposal = json.loads(
        await stack.call("workflow_write", action="amend", run_id=stack.run_id, source=SCRIPT, reason="review"),
    )
    original = WORKFLOW_INITIAL_CONTINUATION
    with pytest.raises(amendments.AmendmentControl, match=r"^offer$"):
        await nodes.finish(stack.engine, attempt, result="original", error=None, continuation=original)
    candidate = f"v:{proposal['id']}"
    held = HeldWrite(stack.store, "get_node", monkeypatch)
    admission = asyncio.create_task(
        nodes.submit_node(
            stack.engine,
            attempt,
            NodeRequest("@0", "value", {"op": "now"}, {}),
            continuation=candidate,
        ),
    )
    try:
        await held.reached()
        stack.engine.begin_shutdown()
    finally:
        await held.release()
    with pytest.raises(ScriptRuntimeUnavailableError):
        await admission
    log, status = stack.store.log(stack.run_id), _run(stack).status_text
    for token in (original, candidate):
        await nodes.write_progress(stack.engine, attempt, "muted", status=False, continuation=token)
        await nodes.write_progress(stack.engine, attempt, "muted", status=True, continuation=token)
    assert (stack.store.log(stack.run_id), _run(stack).status_text) == (log, status)
    with pytest.raises(ScriptRuntimeUnavailableError):
        await nodes.finish(stack.engine, attempt, result="candidate", error=None, continuation=candidate)
    await nodes.finish(stack.engine, attempt, result="original", error=None, continuation=original)
    run = _run(stack)
    [decision] = stack.store.amendments(run.run_id)
    assert (run.result, run.revision, decision.status) == ("original", None, "overtaken")


@pytest.mark.asyncio
@pytest.mark.parametrize("admitted", [False, True], ids=["shutdown-first", "transfer-first"])
async def test_shutdown_orders_durable_transfer(
    stack: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
    admitted: bool,
) -> None:
    """The final transaction admission orders shutdown against transfer, even when the response is lost."""
    await _started(stack)
    run = _run(stack)
    attempt = stack.attempt
    original = WORKFLOW_INITIAL_CONTINUATION
    new = NodeRequest("@0", "tool", _A, {})
    proposal = json.loads(
        await stack.call("workflow_write", action="amend", run_id=run.run_id, source=SCRIPT, reason="cut"),
    )
    revision = proposal["id"]
    with pytest.raises(amendments.AmendmentControl, match=r"^offer$"):
        await nodes.submit_node(stack.engine, attempt, new, continuation=original)

    if admitted:
        # Wait inside the transaction at the first durable mutation, already past final admission.
        hold = HeldWrite(
            store_module,
            "_write_run",
            monkeypatch,
            lambda _, __, changes: changes.get("revision") == revision,
        )
    else:
        hold = HeldWrite(stack.store, "decide_amendment", monkeypatch, lambda *args, **_kwargs: args[2] == "applied")
    crossing = asyncio.create_task(nodes.submit_node(stack.engine, attempt, new, continuation=f"v:{revision}"))
    try:
        await hold.reached()
        stack.engine.begin_shutdown()
    finally:
        await hold.release()

    if admitted:
        with pytest.raises(amendments.AmendmentControl, match=r"^applied$"):
            await crossing  # Discard the control reply; the request below is an SDK retry of the same transfer.
        with pytest.raises(amendments.AmendmentControl, match=r"^applied$"):
            await nodes.submit_node(stack.engine, attempt, new, continuation=f"v:{revision}")
        with pytest.raises(SupersededAttemptError):
            await nodes.submit_node(stack.engine, attempt, new, continuation=original)
        with pytest.raises(ScriptRuntimeUnavailableError):
            await nodes.submit_node(stack.engine, attempt, new, continuation=revision)
    else:
        with pytest.raises(ScriptRuntimeUnavailableError):
            await crossing
    assert _run(stack).revision == (revision if admitted else None)
    assert stack.store.nodes(run.run_id) == []
    assert stack.counting_tool.lines == []
    current = revision if admitted else original
    await nodes.finish(stack.engine, attempt, result="current", error=None, continuation=current)
    settled = _run(stack)
    await nodes.finish(stack.engine, attempt, result="ignored", error=None, continuation=current)
    assert (_run(stack).finished_at, _run(stack).result) == (settled.finished_at, "current")
    [decision] = stack.store.amendments(run.run_id)
    assert decision.status == ("applied" if admitted else "overtaken")
