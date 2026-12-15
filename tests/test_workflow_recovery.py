"""Tests for workflow runs across a restart of MindRoom: inherited attempts, replay, the run's job, automatic resume.

Level: engine harness (`WorkflowStack`): the real stores, broker, engine and job runtime; the test plays the script.
A killed primary is the harness's `restart(kill=True)`: its tasks stop where they are and only saved state survives.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import re
import sqlite3
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from itertools import count
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any
from unittest.mock import Mock

import nio
import pytest
import pytest_asyncio
import structlog

from mindroom import authorization
from mindroom.agent_reply_membership import AgentReplyMembershipIndex
from mindroom.authorization import accessed_entities
from mindroom.budgets.run_budget import BudgetLimit, lookup_workflow_budget_binding
from mindroom.config.agent import AgentConfig, TeamConfig
from mindroom.config.database import ResolvedStoreDatabase, StoreDatabaseConfig
from mindroom.config.main import Config
from mindroom.credentials.manager import get_runtime_credentials_manager
from mindroom.delegation.cost import SubagentCost, receiving_subagent_cost
from mindroom.delegation.lifecycle import DelegationPendingError
from mindroom.orchestration import tool_job_runtime as coordinator_module
from mindroom.orchestration import workflow_runtime
from mindroom.orchestration.script_runtime import _LiveScriptRuntimeResolver
from mindroom.orchestration.workflow_runtime import WorkflowRuntimeLifecycle
from mindroom.orchestrator import _MultiAgentOrchestrator
from mindroom.reply_presentation import Presentation, Segment, encode_presentation
from mindroom.script_runs import manager as manager_module
from mindroom.script_runs.broker import ScriptToolBroker
from mindroom.script_runs.manager import ScriptRuntimeNotReadyError
from mindroom.script_runs.models import ScriptCallState, ScriptRunState
from mindroom.script_runs.reasons import (
    MAX_RUNTIME_EXCEEDED,
    PLUGIN_TOOLS_CHANGED,
    RUNTIME_RESTARTED,
    RUNTIME_SHUTDOWN,
    WORKFLOW_AUTO_RESUME_REASONS,
    WORKFLOW_TOOL_REMOVED,
)
from mindroom.script_runs.worker_client import ScriptWorkerClient
from mindroom.startup_errors import PermanentStartupError
from mindroom.tool_jobs import runtime as job_runtime_module
from mindroom.tool_jobs.consumption import consume_tool_job
from mindroom.tool_jobs.runtime import workflow_job_standing
from mindroom.tool_system.events import ToolTraceEntry
from mindroom.tool_system.worker_routing import (
    parse_tool_execution_identity_payload,
    serialize_tool_execution_identity,
)
from mindroom.turn_restrictions import AUTOMATION_WRITE_CAPABILITY, TurnRestrictions
from mindroom.workflow_runs import engine as engine_module
from mindroom.workflow_runs import nodes as nodes_module
from mindroom.workflow_runs import store as store_module
from mindroom.workflow_runs.models import DispatchHandle, NodeRequest, WorkflowNode, WorkflowNodeState, WorkflowRunState
from mindroom.workflow_runs.start import workflow_limits
from mindroom.workflow_runs.store import SupersededAttemptError, WorkflowRunNotFoundError, WorkflowRunStoreError
from tests.access_schema_support import with_responder_access
from tests.journal_helpers import sqlite_plan_database
from tests.support.common import SETTLE_TIMEOUT_SECONDS
from tests.support.postgres import postgres_schema_target
from tests.support.turn_inputs import bound_worker_launch_config
from tests.test_docker_worker_backend import _backend as _docker_backend
from tests.tool_job_helpers import wait_for_status
from tests.workflow_helpers import (
    NodeFailed,
    WorkflowStack,
    assert_workflow_store_off_loop,
    owner_context,
    set_run,
    tool_args,
    workflow_stack,
)
from tests.workflow_live import kill_after_write

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Callable, Collection
    from concurrent.futures import Executor
    from pathlib import Path

    from mindroom.constants import RuntimePaths
    from mindroom.script_runs.models import ScriptCallRecord, ScriptRunRecord
    from mindroom.tool_jobs.runtime import BackgroundJob, _JobWait
    from mindroom.tool_system.runtime_context import ToolRuntimeContext
    from mindroom.tool_system.worker_routing import ToolExecutionIdentity
    from mindroom.workflow_runs.limits import WorkflowLimits
    from mindroom.workflow_runs.models import WorkflowRun
    from tests.test_docker_worker_backend import _FakeImage

_A = tool_args("counter", "append", line="a")
_B = tool_args("counter", "append", line="b")
SCRIPT = "def main(args):\n    return 'counted'\n"


@pytest.fixture(autouse=True)
def _scripts_can_run_here(monkeypatch: pytest.MonkeyPatch) -> None:
    """Let the placement check pass on every platform; the stack starts no process. A job asks again soon."""
    monkeypatch.setattr(manager_module, "background_script_supervision_supported", lambda: True)
    monkeypatch.setattr(engine_module, "RECHECK_SECONDS", 0.05)


@pytest_asyncio.fixture
async def stack(tmp_path: Path, workflow_database: ResolvedStoreDatabase) -> AsyncIterator[WorkflowStack]:
    """The harness with the real job runtime, which keeps the jobs the coordinator continues after a restart."""
    with workflow_stack(tmp_path, database=workflow_database, extra_tools=("workflow",)) as stack:
        stack.continues = coordinator_module._continues
        await stack.open_jobs()
        yield stack
        await stack.close()


@pytest.fixture
def barrier(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Hold every fault barrier, as a crash test does; the directory shows which ones a call reached."""
    faults = tmp_path / "faults"
    faults.mkdir()
    monkeypatch.setenv("MINDROOM_WORKFLOW_FAULT_DIR", str(faults))
    return faults


async def _started(stack: WorkflowStack, **arguments: object) -> dict[str, str]:
    """Start a run as its job and return the handle, once its first attempt runs."""
    handle = json.loads(await stack.call("workflow_write", action="start", source=SCRIPT, **arguments))
    stack.run_id = handle["run_id"]
    await stack.until(lambda: stack.store.get_run(stack.run_id).state is WorkflowRunState.RUNNING)
    return handle


async def _woken(stack: WorkflowStack, job_id: str, *, after_revision: int | None = None) -> _JobWait:
    async with asyncio.timeout(SETTLE_TIMEOUT_SECONDS):
        return await stack.jobs.wait(
            job_id,
            owner=stack.context.execution_identity,
            depth=0,
            after_revision=after_revision,
        )


async def _ended_job(stack: WorkflowStack, job_id: str) -> BackgroundJob:
    return (await _woken(stack, job_id)).job


async def _killed_at(stack: WorkflowStack, barrier: Path, name: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """Submit the write, kill the primary once the call stands at the barrier *name*, and start a new primary."""
    if name == "before_settle":
        (barrier / "before_receipt.release").touch()
    await stack.submit("@0", "tool", _A)
    await stack.until((barrier / f"{name}.reached").exists)
    assert stack.counting_tool.lines == ["a"]
    await stack.restart(kill=True)
    monkeypatch.delenv("MINDROOM_WORKFLOW_FAULT_DIR")


async def _delivery(stack: WorkflowStack, job_id: str) -> tuple[list[str], str, object]:
    """Return what reaches the conversation of an ended job nobody collected: the follow-ups, its status, its payload."""
    follow_ups = await stack.follow_ups()
    [job] = [job for job in stack.jobs.retained_jobs() if job.job_id == job_id]
    return follow_ups, job.status, await stack.collect(job)


@pytest.mark.asyncio
async def test_crash_after_the_write_and_its_receipt_copies_the_result_and_writes_once(
    stack: WorkflowStack,
    barrier: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The acceptance test, receipt saved: one write, the result read back in attempt 2, one successful report.

    The node was never settled, and the replay reads the receipt instead. The report is delivered once, also when
    the primary is killed again after the delivery and before the conversation acknowledged it.
    """
    handle = await _started(stack)
    await _killed_at(stack, barrier, "before_settle", monkeypatch)
    node = stack.store.get_node(stack.run_id, "@0")
    assert node is not None
    assert node.state is WorkflowNodeState.RUNNING

    await stack.next_primary()
    receipt = await stack.submit("@0", "tool", _A)

    assert (receipt.state, receipt.result, receipt.cached) == ("completed", "appended", True)
    running, release = asyncio.Event(), asyncio.Event()

    async def pause_second() -> None:
        running.set()
        await release.wait()

    stack.counting_tool.after_effect = pause_second
    try:
        second = await stack.submit("@1", "tool", _B)
        await stack.until(running.is_set)
        waited = await stack.call("job", action="wait", job_id=handle["job_id"], after_revision=0, wait_timeout=2)
        wake = json.loads(waited)
        assert (wake["wake_reason"], wake["progress_revision"]) == ("progress", 1), wake
        node = stack.store.get_node(stack.run_id, "@1")
        assert node is not None
        assert node.state is WorkflowNodeState.RUNNING
    finally:
        release.set()
    assert (await stack.settled(second)).result == "appended"
    await stack.finish_attempt(result="report")
    await wait_for_status(stack.jobs, handle["job_id"], "completed")
    run = stack.store.get_run(stack.run_id)
    assert (run.state, run.attempt, run.result, run.job_id) == (
        WorkflowRunState.COMPLETED,
        2,
        "report",
        handle["job_id"],
    )
    [follow_up], status, payload = await _delivery(stack, handle["job_id"])
    assert (status, payload) == ("completed", "report")

    # Delivered and not acknowledged yet: a second kill here delivers the same follow-up, and starts nothing.
    await stack.restart(kill=True)
    assert await stack.recover() == []
    await stack.continue_jobs()
    assert await _delivery(stack, handle["job_id"]) == ([follow_up], "completed", "report")
    claimed = await stack.jobs.wait(handle["job_id"], owner=stack.context.execution_identity, depth=0)
    await stack.jobs.acknowledge_wait(handle["job_id"], claimed.claim)
    assert await stack.follow_ups() == []

    assert [job.job_id for job in stack.jobs.retained_jobs()] == [handle["job_id"]]
    assert (stack.store.get_run(stack.run_id).attempt, len(stack.script_store.list_runs())) == (2, 2)
    assert stack.counting_tool.lines == ["a", "b"]


@pytest.mark.asyncio
async def test_crash_after_the_write_without_a_receipt_is_indeterminate_and_writes_once(
    stack: WorkflowStack,
    barrier: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The acceptance test, no receipt: one write, one delivery of the failure in attempt 2, no successful report.

    The write happened and nothing says so, so the call is never issued again without `rerun`.
    """
    handle = await _started(stack)
    await _killed_at(stack, barrier, "before_receipt", monkeypatch)
    assert not (barrier / "before_settle.reached").exists()

    await stack.next_primary()
    receipt = await stack.submit("@0", "tool", _A)

    assert receipt.error is not None
    assert (receipt.state, receipt.error["kind"], stack.counting_tool.lines) == ("failed", "indeterminate", ["a"])
    failure = f"ToolError: {receipt.error['message']}"
    await stack.finish_attempt(error=failure)
    await wait_for_status(stack.jobs, handle["job_id"], "failed")
    run = stack.store.get_run(stack.run_id)
    node = stack.store.get_node(stack.run_id, "@0")
    assert node is not None
    assert (run.state, run.attempt, run.result, node.state) == (
        WorkflowRunState.FAILED,
        2,
        None,
        WorkflowNodeState.INDETERMINATE,
    )
    [follow_up], status, payload = await _delivery(stack, handle["job_id"])
    assert (status, payload) == ("failed", failure)
    assert await stack.follow_ups() == [follow_up]
    assert [job.status for job in stack.jobs.retained_jobs()] == ["failed"]
    assert (len(stack.script_store.list_runs()), stack.counting_tool.lines) == (2, ["a"])


@pytest.mark.asyncio
async def test_kill_after_the_node_was_settled_and_before_the_script_reported_reuses_it_and_reports_once(
    stack: WorkflowStack,
) -> None:
    """The node holds its result and the run has no report yet: attempt 2 reads the node back and reports once."""
    handle = await _started(stack)
    assert await stack.result("@0", "tool", _A) == "appended"
    settled = stack.store.get_node(stack.run_id, "@0")
    assert settled is not None

    await stack.restart(kill=True)
    await stack.next_primary()

    receipt = await stack.submit("@0", "tool", _A)
    node = stack.store.get_node(stack.run_id, "@0")
    assert node is not None
    assert (settled.state, receipt.cached, node.generation, node.attempt) == (WorkflowNodeState.COMPLETED, True, 1, 2)
    await stack.finish_attempt(result="report")
    await wait_for_status(stack.jobs, handle["job_id"], "completed")
    [_], status, payload = await _delivery(stack, handle["job_id"])
    assert (status, payload, stack.store.get_run(stack.run_id).attempt) == ("completed", "report", 2)
    assert stack.counting_tool.lines == ["a"]


@pytest.mark.asyncio
async def test_inherited_attempt_is_refused_before_anything_recovers(stack: WorkflowStack) -> None:
    """A new primary serves no attempt it did not start: a leftover process gets 409 on every route and adds nothing."""
    await _started(stack)
    old, token = stack.attempt, stack.token

    await stack.restart(kill=True)

    with pytest.raises(SupersededAttemptError):
        await nodes_module.submit_node(stack.engine, old, NodeRequest("@0", "tool", _A, {}))
    async with stack.http(token) as client:
        answers = [
            await client.get("run"),
            await client.post("nodes", json={"key": "@0", "kind": "tool", "args": _A}),
            await client.post("log", json={"text": "still here"}),
            await client.post("finish", json={"result": "late"}),
        ]
    assert [answer.status_code for answer in answers] == [409, 409, 409, 409]
    run, nodes = stack.status(stack.run_id)
    assert (nodes, stack.store.log(stack.run_id), run.finished_at, stack.counting_tool.calls) == ([], [], None, 0)

    await stack.recover()
    assert (
        stack.script_store.get_run(old.run_id).state,
        stack.script_store.get_run(old.run_id).cancellation_reason,
    ) == (
        ScriptRunState.INTERRUPTED,
        RUNTIME_RESTARTED,
    )
    # Its capability is revoked now, and a process that is still there is still told to exit, not that it is unknown.
    async with stack.http(token) as client:
        late = [await client.get("run"), await client.post("nodes", json={"key": "@0", "kind": "tool", "args": _A})]
    async with stack.http("another-capability") as client:
        unknown = await client.get("run")
    assert ([answer.status_code for answer in late], unknown.status_code) == ([409, 409], 404)
    assert late[0].json() == {"detail": "superseded"}


@pytest.mark.asyncio
async def test_restart_keeps_the_job_running_and_delivers_one_report(stack: WorkflowStack) -> None:
    """An orderly restart: the run gets its next attempt, reuses what finished, and its one job delivers the report."""
    restrictions = TurnRestrictions(frozenset({AUTOMATION_WRITE_CAPABILITY}))
    stack.context = replace(stack.context, turn_restrictions=restrictions)
    job_id = (await _started(stack))["job_id"]
    assert await stack.result("@0", "tool", _A) == "appended"
    settled = await _woken(stack, job_id, after_revision=0)
    assert settled.wake_reason == "progress"
    assert settled.job.progress_revision == 1
    first = stack.attempt.run_id

    await stack.restart()
    saved = stack.jobs.awaiting_continuation()
    assert [job.progress_revision for job in saved] == [1]
    await stack.next_primary()

    assert [(job.job_id, job.status) for job in saved] == [(job_id, "running")]
    assert stack.script_store.get_run(first).cancellation_reason == RUNTIME_SHUTDOWN
    run = stack.store.get_run(stack.run_id)
    assert (run.state, run.attempt, run.idle_resumes) == (WorkflowRunState.RUNNING, 2, 1)
    assert not stack.context.turn_restrictions.is_restricted
    assert run.turn_restrictions == stack.attempt.turn_restrictions == restrictions
    assert (await stack.submit("@0", "tool", _A)).cached
    assert await stack.result("@1", "tool", _B) == "appended"
    continued = await _woken(stack, job_id, after_revision=1)
    assert continued.wake_reason == "progress"
    assert continued.job.progress_revision == 2
    assert stack.store.get_run(stack.run_id).idle_resumes == 0
    await stack.finish_attempt(result="the report")
    job = await _ended_job(stack, job_id)
    assert (job.status, await stack.collect(job), stack.counting_tool.lines) == ("completed", "the report", ["a", "b"])
    assert [job.job_id for job in stack.jobs.retained_jobs()] == [job_id]


@pytest.mark.asyncio
async def test_progress_write_failure_does_not_change_the_workflow_outcome(
    stack: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A progress cursor is best effort, not part of the workflow's result commit."""
    writes: set[int] = set()

    async def refuse_progress(_job_id: str, revision: int) -> None:
        writes.add(revision)
        msg = "Test progress write refusal"
        raise RuntimeError(msg)

    monkeypatch.setattr(stack.jobs, "publish_progress_revision", refuse_progress)
    job_id = (await _started(stack))["job_id"]
    assert await stack.result("@0", "tool", _A) == "appended"
    await stack.finish_attempt(result="the report")
    job = await _ended_job(stack, job_id)
    assert writes == {1}
    assert job.status == "completed"
    assert await stack.collect(job) == "the report"


@pytest.mark.asyncio
async def test_restart_clears_progress_before_the_next_attempt_starts(stack: WorkflowStack) -> None:
    """Recovery retires the old attempt's progress even while the new attempt waits for its job."""
    await _started(stack)
    await nodes_module.set_status(stack.engine, stack.attempt, "Checking samples")

    await stack.restart(kill=True)
    assert await stack.recover() == []
    waiting = stack.store.get_run(stack.run_id)
    assert (waiting.state, waiting.attempt, waiting.status_text) == (WorkflowRunState.STARTING, 1, None)

    await stack.continue_jobs()
    await stack.until(lambda: stack.store.get_run(stack.run_id).attempt == 2)
    assert stack.store.get_run(stack.run_id).status_text is None


@pytest.mark.asyncio
async def test_restart_after_finish_was_stored_delivers_it_without_a_new_attempt(stack: WorkflowStack) -> None:
    """The script had reported: the run ends with that report, and its job delivers it once."""
    handle = await _started(stack)
    await nodes_module.finish(stack.engine, stack.attempt, result="reported before the kill", error=None)

    await stack.restart(kill=True)
    assert await stack.recover() == []
    # What the attempt left is settled at once: only a next attempt would wait for the job.
    settled = stack.store.get_run(stack.run_id).state
    await stack.continue_jobs()

    job = await _ended_job(stack, handle["job_id"])
    run = stack.store.get_run(stack.run_id)
    assert settled is WorkflowRunState.COMPLETED
    assert (run.state, run.attempt, len(stack.script_store.list_runs())) == (WorkflowRunState.COMPLETED, 1, 1)
    assert (job.status, await stack.collect(job)) == ("completed", "reported before the kill")


@pytest.mark.asyncio
async def test_crash_between_admission_and_launch_launches_once(
    stack: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The job was admitted and no attempt started: the intent stays, and the job's continuation launches it once."""
    monkeypatch.setattr(stack.engine, "launch", lambda *_args, **_options: asyncio.Event().wait())
    handle = json.loads(await stack.call("workflow_write", action="start", source=SCRIPT))
    stack.run_id = handle["run_id"]
    await stack.until(lambda: stack.store.get_run(stack.run_id).job_id == handle["job_id"])

    await stack.restart(kill=True)
    assert await stack.recover() == []
    assert stack.store.get_run(stack.run_id).state is WorkflowRunState.STARTING
    await stack.continue_jobs()
    await stack.until(lambda: stack.store.get_run(stack.run_id).state is WorkflowRunState.RUNNING)

    assert (stack.store.get_run(stack.run_id).attempt, len(stack.script_store.list_runs())) == (1, 1)
    await stack.finish_attempt(result="the report")
    assert await stack.collect(await _ended_job(stack, handle["job_id"])) == "the report"


@pytest.mark.asyncio
async def test_first_attempt_that_a_continued_job_cannot_start_fails_the_run_with_the_reason(
    stack: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A first attempt is the start the owner asked for, so its refusal is told, as before the restart."""
    monkeypatch.setattr(stack.engine, "launch", lambda *_args, **_options: asyncio.Event().wait())
    handle = json.loads(await stack.call("workflow_write", action="start", source=SCRIPT))
    stack.run_id = handle["run_id"]
    await stack.restart(kill=True)
    stack.scripts.refuse_launch = RuntimeError("No worker is free.")

    await stack.next_primary()

    job = await _ended_job(stack, handle["job_id"])
    run = stack.store.get_run(stack.run_id)
    assert (run.state, run.error, job.status) == (WorkflowRunState.FAILED, "No worker is free.", "failed")


@pytest.mark.asyncio
async def test_first_attempt_of_a_continued_job_waits_for_a_script_runtime_that_is_still_starting(
    stack: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The job coordinator may continue a job before the script runtime takes launches: the job tries until it does."""
    monkeypatch.setattr(stack.engine, "launch", lambda *_args, **_options: asyncio.Event().wait())
    handle = json.loads(await stack.call("workflow_write", action="start", source=SCRIPT))
    stack.run_id = handle["run_id"]
    await stack.restart(kill=True)
    stack.scripts.refuse_launch = ScriptRuntimeNotReadyError("Background script runtime reconciliation is in progress.")
    assert await stack.recover() == []

    await stack.continue_jobs()
    await stack.until(lambda: stack.scripts.refused >= 2)
    # The pass starts nothing for a run whose job is at work on it.
    assert await stack.maintain() == []
    waiting, refused = stack.store.get_run(stack.run_id), stack.scripts.refused
    stack.scripts.refuse_launch = None
    await stack.until(lambda: stack.store.get_run(stack.run_id).attempt == 1)

    run = stack.store.get_run(stack.run_id)
    assert (waiting.state, waiting.attempt, waiting.error) == (WorkflowRunState.STARTING, 0, None)
    assert (run.state, run.idle_resumes, stack.scripts.refused) == (WorkflowRunState.RUNNING, 0, refused)
    await stack.finish_attempt(result="the report")
    assert await stack.collect(await _ended_job(stack, handle["job_id"])) == "the report"


@pytest.mark.asyncio
async def test_resume_that_waits_for_a_starting_script_runtime_counts_as_no_idle_attempt(stack: WorkflowStack) -> None:
    """The attempt a person's resume asked for is that person's, however often its job had to try."""
    first = await _started(stack)
    await stack.end_attempt(ScriptRunState.FAILED)
    await _ended_job(stack, first["job_id"])
    stack.scripts.refuse_launch = ScriptRuntimeNotReadyError("Background script runtime reconciliation is in progress.")

    handle = json.loads(await stack.call("workflow_write", action="resume", run_id=first["run_id"]))
    await stack.until(lambda: stack.scripts.refused >= 2)
    assert await stack.maintain() == []
    waiting = stack.store.get_run(stack.run_id)
    stack.scripts.refuse_launch = None
    await stack.until(lambda: stack.store.get_run(stack.run_id).attempt == 2)

    run = stack.store.get_run(stack.run_id)
    assert (waiting.state, waiting.job_id, waiting.error) == (WorkflowRunState.STARTING, handle["job_id"], None)
    assert (run.state, run.attempt, run.idle_resumes) == (WorkflowRunState.RUNNING, 2, 0)


@pytest.mark.asyncio
async def test_first_attempt_of_a_call_that_waits_itself_fails_on_a_starting_script_runtime(
    stack: WorkflowStack,
) -> None:
    """No pass starts the run of a call that waits for it in this process, so that call is told why nothing started."""
    stack.scripts.refuse_launch = ScriptRuntimeNotReadyError("Background script runtime reconciliation is in progress.")

    run = await stack.start(SCRIPT)

    assert (run.state, run.error) == (
        WorkflowRunState.FAILED,
        "Background script runtime reconciliation is in progress.",
    )


@pytest.mark.asyncio
async def test_crash_between_launch_and_naming_the_attempt_retires_it_and_launches_once(stack: WorkflowStack) -> None:
    """A process the run never named is retired like any inherited attempt, and the run gets one that it names."""
    stack.scripts.hold_launch = asyncio.Event()
    handle = json.loads(await stack.call("workflow_write", action="start", source=SCRIPT))
    stack.run_id = handle["run_id"]
    await stack.until(lambda: len(stack.scripts.launched) == 1)
    unnamed = stack.scripts.launched[0].run_id

    await stack.restart(kill=True)
    assert await stack.recover() == []
    await stack.continue_jobs()
    await stack.until(lambda: stack.store.get_run(stack.run_id).state is WorkflowRunState.RUNNING)

    run = stack.store.get_run(stack.run_id)
    assert stack.script_store.get_run(unnamed).state is ScriptRunState.INTERRUPTED
    assert (run.attempt, run.script_run_id != unnamed, len(stack.script_store.list_runs())) == (1, True, 2)


@pytest.mark.asyncio
async def test_intent_without_a_job_is_deleted(stack: WorkflowStack) -> None:
    """An intent a dead primary left counts toward the run limit for nobody: it goes, and a fresh one stays."""
    never = "job-the-runtime-never-admitted"
    left = stack.reserve(SCRIPT, origin_job_id=never, job_id=never)

    await stack.restart(kill=True)
    fresh = stack.reserve(SCRIPT, origin_job_id="job-being-admitted-now", job_id="job-being-admitted-now")
    # A delivery of a call holds its job's admission lock from the reservation until the job is saved.
    async with stack.jobs.admission("job-being-admitted-now"):
        assert await stack.recover() == []

    with pytest.raises(WorkflowRunNotFoundError):
        stack.store.get_run(left.run_id)
    assert stack.store.get_run(fresh.run_id).state is WorkflowRunState.STARTING


@pytest.mark.asyncio
async def test_run_with_no_job_is_replayed_under_its_owner_and_keeps_its_report(
    tmp_path: Path,
    workflow_database: ResolvedStoreDatabase,
) -> None:
    """After a restart the committed node is reused, the next attempt runs, and the final report can be read."""
    with workflow_stack(tmp_path, database=workflow_database, extra_tools=("workflow",)) as stack:
        stack.continues = coordinator_module._continues
        await stack.open_jobs()
        try:
            await stack.start(SCRIPT)
            await stack.result("@0", "tool", _A)

            await stack.restart(kill=True)
            assert await stack.recover() == [stack.run_id]

            assert (await stack.submit("@0", "tool", _A)).cached
            await stack.finish_attempt(result="the report")
            status = json.loads(await stack.call("workflow_read", action="get", run_id=stack.run_id))
            assert (status["status"], status["attempt"], status["result"]) == ("completed", 2, "the report")
            assert stack.counting_tool.lines == ["a"]
        finally:
            await stack.close()


@pytest.mark.asyncio
async def test_run_with_no_job_that_no_longer_has_access_ends_interrupted(stack: WorkflowStack) -> None:
    """The saved owner is checked as a job's requester is."""
    await stack.start(SCRIPT)
    await stack.restart(kill=True)
    stack.access = "revoked"

    assert await stack.recover() == []

    run = stack.store.get_run(stack.run_id)
    assert (run.state, run.error, run.attempt) == (
        WorkflowRunState.INTERRUPTED,
        "The requester no longer has access.",
        1,
    )


@pytest.mark.asyncio
async def test_run_with_no_job_that_never_got_an_attempt_is_launched_once(stack: WorkflowStack) -> None:
    """A dead primary's reservation is an admitted run; one this primary just made is its own call's to launch."""
    left = stack.reserve(SCRIPT)

    await stack.restart(kill=True)
    # The call that reserves a run waits for it, and is counted before it reserves.
    stack.engine._attending["inline:here"] += 1
    fresh = stack.reserve(SCRIPT, origin_job_id="inline:here")
    assert await stack.recover() == [left.run_id]
    assert await stack.maintain() == []

    assert [stack.store.get_run(run.run_id).attempt for run in (left, fresh)] == [1, 0]
    assert len(stack.scripts.launched) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("managed", [True, False])
async def test_graceful_stop_while_the_first_attempt_starts_leaves_the_run_to_the_next_primary(
    stack: WorkflowStack,
    managed: bool,
) -> None:
    """A shutdown in the middle of a launch ends no admitted run: the next primary starts it, once."""
    stack.scripts.hold_launch = asyncio.Event()
    if managed:
        handle = json.loads(await stack.call("workflow_write", action="start", source=SCRIPT))
        stack.run_id = handle["run_id"]
    else:
        launching = asyncio.create_task(stack.start(SCRIPT))
    await stack.until(lambda: len(stack.scripts.launched) == 1)

    await stack.restart()
    stopped = stack.store.get_run(stack.run_id)
    resumed = await stack.recover()
    if managed:
        await stack.continue_jobs()
    else:
        await launching
    await stack.until(lambda: stack.store.get_run(stack.run_id).state is WorkflowRunState.RUNNING)

    assert (stopped.state, stopped.error, stopped.finished_at) == (WorkflowRunState.STARTING, None, None)
    assert resumed == ([] if managed else [stack.run_id])
    assert (stack.store.get_run(stack.run_id).attempt, len(stack.scripts.launched)) == (1, 1)
    await stack.finish_attempt(result="the report")
    if managed:
        assert await stack.collect(await _ended_job(stack, handle["job_id"])) == "the report"


async def _next_attempt(stack: WorkflowStack) -> None:
    """Run the pass on a run whose attempt ended, and wait for its next attempt.

    The pass settles the ended attempt. The next one is started by the operation of the run's job while that job is
    unfinished, and by the pass itself for a run that has no job or whose job has ended.
    """
    run = stack.store.get_run(stack.run_id)
    standing = "ended" if run.job_id is None else workflow_job_standing(stack.context.runtime_paths, run.job_id)
    assert await stack.maintain() == ([stack.run_id] if standing in ("ended", "absent") else [])
    await stack.until(lambda: stack.store.get_run(stack.run_id).attempt == run.attempt + 1)


async def _interrupt(stack: WorkflowStack, reason: str) -> None:
    """End the attempt as the script runtime does when it stops a process for *reason*, with MindRoom still running."""
    await stack.scripts.end(stack.attempt.run_id, ScriptRunState.INTERRUPTED, reason=reason)


def test_automatic_resume_follows_infrastructure_interruptions_only() -> None:
    """A removed tool, a removed agent and revoked access end a run; what MindRoom itself interrupted goes on."""
    assert PLUGIN_TOOLS_CHANGED in WORKFLOW_AUTO_RESUME_REASONS
    assert {RUNTIME_RESTARTED, RUNTIME_SHUTDOWN, MAX_RUNTIME_EXCEEDED} <= WORKFLOW_AUTO_RESUME_REASONS
    assert WORKFLOW_TOOL_REMOVED not in WORKFLOW_AUTO_RESUME_REASONS


@pytest.mark.asyncio
async def test_workflow_shutdown_does_not_wait_for_a_cold_docker_image_pull(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Leave a reserved workflow for the next primary while a cache-only Docker pull is still outstanding."""
    with (
        workflow_stack(tmp_path, extra_tools=("workflow",), process_env={"MINDROOM_WORKER_BACKEND": "docker"}) as stack,
        bound_worker_launch_config(stack.context.config),
    ):
        backend, docker, _ = _docker_backend(
            monkeypatch,
            tmp_path / "docker",
            storage_root=stack.script_store.storage_root,
        )
        backend.cleanup_locator = "docker:test"
        docker.images.by_name.pop(backend.config.image)
        docker.images.pull_image_id = "sha256:cold"
        pull = docker.images.pull
        entered, release, finished = threading.Event(), threading.Event(), threading.Event()

        def blocked_pull(image: str) -> _FakeImage:
            entered.set()
            release.wait()
            try:
                return pull(image)
            finally:
                finished.set()

        monkeypatch.setattr(docker.images, "pull", blocked_pull)
        manager = manager_module.ScriptRunManager(
            store=stack.script_store,
            broker=stack.broker,
            worker_client=ScriptWorkerClient(),
            worker_backend=backend,
            gateway_url="http://gateway.test/api/script-gateway",
        )
        engine = stack.engine
        engine.scripts = manager
        run = stack.reserve(SCRIPT)
        launching = asyncio.create_task(engine.launch(run.run_id, stack.context))
        closing: asyncio.Task[None] | None = None
        try:
            assert await asyncio.to_thread(entered.wait, 5.0), stack.store.get_run(run.run_id).error
            closing = asyncio.create_task(engine.close())
            await asyncio.wait_for(asyncio.shield(closing), timeout=2.0)
            saved = await launching
            assert (saved.state, saved.attempt, saved.script_run_id) == (WorkflowRunState.STARTING, 0, None)
            [pending] = manager.store.list_runs(include_finished=False)
            assert pending.cancellation_reason == RUNTIME_SHUTDOWN
            assert pending.worker_id is None

            await manager.begin_shutdown()
            await manager.reconcile_durable(run_id=pending.run_id)
            await stack.restart()
            assert await stack.recover() == [run.run_id]
            resumed = stack.store.get_run(run.run_id)
            assert (resumed.state, resumed.attempt) == (WorkflowRunState.RUNNING, 1)
            assert not finished.is_set()
        finally:
            release.set()
            if closing is not None:
                await asyncio.gather(closing, return_exceptions=True)
            await asyncio.gather(launching, return_exceptions=True)
            await stack.engine.close()

        assert await asyncio.to_thread(finished.wait, SETTLE_TIMEOUT_SECONDS)
        assert not docker.containers.created_containers


@pytest.mark.asyncio
async def test_attempt_interrupted_while_mindroom_runs_is_resumed_by_the_next_pass(stack: WorkflowStack) -> None:
    """A plugin reload stops the process, not the run: the pass starts the next attempt, and the same job goes on."""
    handle = await _started(stack)
    await stack.result("@0", "tool", _A)
    await _interrupt(stack, PLUGIN_TOOLS_CHANGED)

    await _next_attempt(stack)
    await stack.result("@0", "tool", _B)
    await _interrupt(stack, PLUGIN_TOOLS_CHANGED)
    await _next_attempt(stack)

    # What ran again in the second attempt dirties nothing in the third.
    assert (await stack.submit("@0", "tool", _B)).cached
    await stack.finish_attempt(result="the report")
    job = await _ended_job(stack, handle["job_id"])
    assert (job.status, await stack.collect(job), stack.store.get_run(stack.run_id).attempt) == (
        "completed",
        "the report",
        3,
    )


@pytest.mark.asyncio
async def test_blocked_question_post_does_not_delay_recovery_of_another_run(
    stack: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A newer, capped run can be busy posting a question while an older run needs a new attempt."""
    stack.show()
    room = stack.room
    assert room is not None
    older = await stack.start(SCRIPT)
    await _interrupt(stack, PLUGIN_TOOLS_CHANGED)
    newer = await stack.start(SCRIPT, max_cost_usd=1.0)
    posting, release = asyncio.Event(), asyncio.Event()

    async def blocked_send(**_kwargs: object) -> nio.RoomSendResponse:
        posting.set()
        await release.wait()
        return nio.RoomSendResponse("$question:example.test", room.room_id)

    monkeypatch.setattr(room.client, "room_send", blocked_send)
    question = asyncio.create_task(stack.submit("@0", "ask", {"question": "Continue?"}))
    try:
        async with asyncio.timeout(SETTLE_TIMEOUT_SECONDS):
            await posting.wait()
            stack.engine.places_for(newer).budget_recheck = True
            assert await stack.maintain() == [older.run_id]
        assert stack.store.get_run(older.run_id).attempt == 2
        assert not question.done()
    finally:
        release.set()
        await question


@pytest.mark.asyncio
async def test_removed_tool_ends_the_run_interrupted(stack: WorkflowStack) -> None:
    """An interruption that is no infrastructure fault is final, as before."""
    handle = await _started(stack)
    await _interrupt(stack, WORKFLOW_TOOL_REMOVED)

    assert await stack.maintain() == []

    run = stack.store.get_run(stack.run_id)
    assert (run.state, run.error) == (WorkflowRunState.INTERRUPTED, WORKFLOW_TOOL_REMOVED)
    assert (await _ended_job(stack, handle["job_id"])).status == "interrupted"


@pytest.mark.asyncio
async def test_restart_before_matrix_is_ready_waits_and_resumes_later(stack: WorkflowStack) -> None:
    """Access that cannot be checked yet is tried again at the next pass, and counts as no attempt."""
    await _started(stack)
    await _interrupt(stack, RUNTIME_RESTARTED)
    stack.access = "pending"

    assert await stack.maintain() == []
    await asyncio.sleep(0.2)
    assert await stack.maintain() == []
    waiting = stack.store.get_run(stack.run_id)
    stack.access = None
    await _next_attempt(stack)

    run = stack.store.get_run(stack.run_id)
    # The ended attempt is settled at once; only the next one waits for the access.
    assert (waiting.state, waiting.attempt, waiting.idle_resumes) == (WorkflowRunState.STARTING, 1, 0)
    assert (run.state, run.attempt, len(stack.scripts.launched)) == (WorkflowRunState.RUNNING, 2, 2)


@pytest.mark.asyncio
async def test_run_of_a_requester_without_access_ends_interrupted(stack: WorkflowStack) -> None:
    """Revoked access starts nothing and says why."""
    await _started(stack)
    await _interrupt(stack, RUNTIME_RESTARTED)
    stack.access = "revoked"

    assert await stack.maintain() == []
    await stack.until(lambda: stack.store.get_run(stack.run_id).state is not WorkflowRunState.STARTING)

    run = stack.store.get_run(stack.run_id)
    assert (run.state, run.error) == (WorkflowRunState.INTERRUPTED, "The requester no longer has access.")
    assert len(stack.scripts.launched) == 1


@pytest.mark.asyncio
async def test_cancelled_run_is_not_resumed(stack: WorkflowStack) -> None:
    """A cancel is the owner's word: no restart starts the run again."""
    await _started(stack)
    await stack.engine.cancel(stack.run_id, reason="Cancelled by the agent.")

    await stack.restart()
    assert await stack.recover() == []

    assert stack.store.get_run(stack.run_id).state is WorkflowRunState.CANCELLED
    assert stack.scripts.launched == []


@pytest.mark.asyncio
async def test_automatic_resume_stops_after_five_idle_attempts(stack: WorkflowStack) -> None:
    """A script that takes its attempt down every time is not started for ever; a finished call starts the count anew."""
    await _started(stack)
    for _ in range(2):
        await _interrupt(stack, RUNTIME_RESTARTED)
        await _next_attempt(stack)
    await stack.result("@0", "tool", _A)
    for _ in range(5):
        await _interrupt(stack, RUNTIME_RESTARTED)
        await _next_attempt(stack)
    await _interrupt(stack, RUNTIME_RESTARTED)

    assert await stack.maintain() == []
    await stack.until(lambda: stack.store.get_run(stack.run_id).state is not WorkflowRunState.STARTING)

    run = stack.store.get_run(stack.run_id)
    assert (run.state, run.attempt) == (WorkflowRunState.INTERRUPTED, 8)
    assert (
        run.error
        == 'Stopped resuming after 5 attempts that finished nothing. Fix the script and call workflow_write(action="resume", run_id=...).'
    )


@pytest.mark.asyncio
async def test_refused_launch_of_an_automatic_resume_is_tried_again(stack: WorkflowStack) -> None:
    """A worker that is not there yet fails no run: the run's job tries again."""
    await _started(stack)
    await _interrupt(stack, RUNTIME_RESTARTED)
    stack.scripts.refuse_launch = RuntimeError("Background script runtime reconciliation is in progress.")

    with structlog.testing.capture_logs() as logs:
        assert await stack.maintain() == []
        await stack.until(lambda: stack.scripts.refused >= 3)
    refused = stack.store.get_run(stack.run_id)
    stack.scripts.refuse_launch = None
    await _next_attempt(stack)

    assert (refused.state, refused.error) == (WorkflowRunState.STARTING, None)
    assert stack.store.get_run(stack.run_id).attempt == 2
    # Said once for the attempt the run waits for, not with every try.
    assert [log["event"] for log in logs].count("workflow_launch_refused") == 1


@pytest.mark.asyncio
async def test_recovery_quietly_defers_until_agent_runtime_is_ready(
    stack: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Maintenance can see an unfinished agent turn before the job runtime is published."""
    run = stack.reserve(SCRIPT, max_cost_usd=1.0)
    stack.store.put_node(
        WorkflowNode(
            run_id=run.run_id,
            key="@0",
            kind="agent",
            lane="",
            idx=0,
            digest="first",
            attempt=run.attempt,
            request={},
            state=WorkflowNodeState.WAITING,
            handle=DispatchHandle("job", "retained-job", dispatched=True),
        ),
        run.epoch,
    )
    with monkeypatch.context() as startup:
        startup.setattr(stack.engine, "agents", lambda: None)
        with pytest.raises(DelegationPendingError, match="agent runtime is not ready"):
            await stack.engine.ensure_run_budget(run)
        with structlog.testing.capture_logs() as logs:
            assert await stack.maintain() == []
        assert not any(log["event"] == "workflow_run_recovery_failed" for log in logs)

    assert await stack.maintain() == [run.run_id]
    assert lookup_workflow_budget_binding(run.run_id) is not None


@pytest.mark.asyncio
@pytest.mark.parametrize("snapshot", [False, True], ids=["restart-kill", "kill"])
async def test_missing_nested_job_makes_recovered_parent_cap_partial(stack: WorkflowStack, *, snapshot: bool) -> None:
    """Crash recovery forgets its old ledger; an unknown nested charge makes the parent's cap partial."""
    parent = await stack.start(SCRIPT, max_cost_usd=1.0)
    child = stack.reserve(SCRIPT, parent_run_id=parent.run_id, owner="nested:child")
    stack.store.put_node(
        WorkflowNode(
            run_id=child.run_id,
            key="@0",
            kind="agent",
            lane="",
            idx=0,
            digest="first",
            attempt=child.attempt,
            request={},
            state=WorkflowNodeState.RUNNING,
            handle=DispatchHandle("job", "missing-job", dispatched=True),
        ),
        child.epoch,
    )
    assert lookup_workflow_budget_binding(parent.run_id) is not None
    await (stack.kill() if snapshot else stack.restart(kill=True))
    assert lookup_workflow_budget_binding(parent.run_id) is None

    await stack.engine.ensure_run_budget(child)
    outer = lookup_workflow_budget_binding(parent.run_id)
    assert outer is not None
    assert outer.budget.child_cap_meter(parent.budget_scope_key) == (BudgetLimit("explicit_cap", 0, 1), True)


@pytest.mark.asyncio
async def test_launch_retry_preserves_rebuilt_tree_budget(stack: WorkflowStack) -> None:
    """A launch retry must not strand continuing nodes on different ledgers within one tree."""
    parent = stack.reserve(SCRIPT, max_cost_usd=1.5)
    child = stack.reserve(SCRIPT, parent_run_id=parent.run_id, owner="nested:child", max_cost_usd=1.0)
    stack.store.add_usage(parent.run_id, "@0", 1, 1, parent.attempt, {"cost_usd": 0.30})
    stack.store.add_usage(child.run_id, "@0", 1, 1, child.attempt, {"cost_usd": 0.40})
    stack.scripts.refuse_launch = ScriptRuntimeNotReadyError("Still starting")
    assert (await stack.engine.launch(parent.run_id, stack.context, recovering=True)).state is WorkflowRunState.STARTING
    outer = lookup_workflow_budget_binding(parent.run_id)
    inner = lookup_workflow_budget_binding(child.run_id)
    assert outer is not None
    assert inner is not None
    assert outer.budget is inner.budget
    assert outer.budget.total_spend_usd == pytest.approx(0.70)
    assert outer.budget.child_admission_limit(inner.scope_key).spent_usd == pytest.approx(0.40)

    stack.scripts.refuse_launch = None
    assert (await stack.engine.launch(parent.run_id, stack.context)).state is WorkflowRunState.RUNNING
    assert lookup_workflow_budget_binding(parent.run_id) is outer
    assert lookup_workflow_budget_binding(child.run_id) is inner


@pytest.mark.asyncio
async def test_refused_launches_count_as_no_idle_attempt(stack: WorkflowStack) -> None:
    """A worker that is away for six tries uses up none of the five attempts: no attempt started."""
    await _started(stack)
    await _interrupt(stack, RUNTIME_RESTARTED)
    stack.scripts.refuse_launch = RuntimeError("Background script runtime reconciliation is in progress.")

    assert await stack.maintain() == []
    await stack.until(lambda: stack.scripts.refused >= 6)
    refused = stack.store.get_run(stack.run_id)
    stack.scripts.refuse_launch = None

    assert (refused.state, refused.idle_resumes) == (WorkflowRunState.STARTING, 0)
    await _next_attempt(stack)
    assert stack.store.get_run(stack.run_id).idle_resumes == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["value", "group", "receipt"])
async def test_durable_progress_of_any_kind_starts_the_idle_count_again(
    stack: WorkflowStack,
    kind: str,
    barrier: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A value, a group, and a receipt that is copied into its node after the restart are each a finished call."""
    await _started(stack)
    await _interrupt(stack, RUNTIME_RESTARTED)
    await _next_attempt(stack)
    assert stack.store.get_run(stack.run_id).idle_resumes == 1

    if kind == "receipt":
        await _killed_at(stack, barrier, "before_settle", monkeypatch)
        await stack.next_primary()
        # The new attempt is the first one since the receipt was copied into its node.
        assert stack.store.get_run(stack.run_id).idle_resumes == 1
        return
    monkeypatch.delenv("MINDROOM_WORKFLOW_FAULT_DIR")
    request = ("value", {"op": "now"}, {}) if kind == "value" else ("group", {}, {"members": ["/0:0"]})
    await stack.submit("@0", *request)
    assert stack.store.get_run(stack.run_id).idle_resumes == 0
    # A call that is only read back is no progress.
    await _interrupt(stack, RUNTIME_RESTARTED)
    await _next_attempt(stack)
    assert (await stack.submit("@0", *request)).cached
    assert stack.store.get_run(stack.run_id).idle_resumes == 1


@pytest.mark.asyncio
async def test_automatic_resume_keeps_the_used_time(stack: WorkflowStack) -> None:
    """Only a person's resume gives the full working time again."""
    await _started(stack)
    full = stack.store.get_run(stack.run_id).runtime_seconds_left
    stack.now += 600
    await _interrupt(stack, RUNTIME_RESTARTED)

    await _next_attempt(stack)

    # Less the real milliseconds between the script's end and the engine's look at it.
    assert (full, stack.store.get_run(stack.run_id).runtime_seconds_left) == (72 * 3600, pytest.approx(258600, abs=1))


@pytest.mark.asyncio
@pytest.mark.parametrize(("left", "resumed"), [(None, True), (120.0, True), (0.0, False)])
async def test_attempt_at_its_process_limit_is_resumed_only_while_working_time_is_left(
    stack: WorkflowStack,
    left: float | None,
    resumed: bool,
) -> None:
    """The attempt's own 30-day limit ends a process, and the run goes on while it has time or no limit."""
    await _started(stack)
    await _interrupt(stack, MAX_RUNTIME_EXCEEDED)
    set_run(stack.store, stack.run_id, runtime_seconds_left=left)

    assert await stack.maintain() == []
    await stack.until(lambda: stack.store.get_run(stack.run_id).state is not WorkflowRunState.STARTING)

    run = stack.store.get_run(stack.run_id)
    assert (run.state, run.runtime_seconds_left) == (
        WorkflowRunState.RUNNING if resumed else WorkflowRunState.INTERRUPTED,
        left,
    )
    # A run with no time left gets no process that would be stopped at once.
    out_of_time = 'The run used its 72 hours of working time. workflow_write(action="resume", run_id=...) continues it.'
    assert (run.attempt, run.error, len(stack.scripts.launched)) == ((2, None, 2) if resumed else (1, out_of_time, 1))


@pytest.mark.asyncio
async def test_look_at_an_attempt_that_was_replaced_meanwhile_leaves_the_new_one(
    stack: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The engine's own look at an ended attempt, finished after a pass resumed the run, ends nothing."""
    await _started(stack)
    await _interrupt(stack, PLUGIN_TOOLS_CHANGED)
    reading, resumed = threading.Event(), threading.Event()
    get_run = stack.script_store.get_run

    def slow_first_read(run_id: str) -> ScriptRunRecord:
        if not reading.is_set():
            reading.set()
            resumed.wait(SETTLE_TIMEOUT_SECONDS)
        return get_run(run_id)

    monkeypatch.setattr(stack.script_store, "get_run", slow_first_read)
    look = asyncio.create_task(stack.settle())
    await stack.until(reading.is_set)

    await _next_attempt(stack)
    resumed.set()
    await look

    run = stack.store.get_run(stack.run_id)
    assert (run.state, run.attempt, run.error) == (WorkflowRunState.RUNNING, 2, None)


@pytest.mark.asyncio
async def test_rerun_names_a_call_for_one_attempt_only(stack: WorkflowStack) -> None:
    """The call a person asked to run again ran in the resumed attempt; the automatic attempt after it reads it back."""
    await _started(stack)
    await stack.result("@0", "tool", _A)
    node = stack.store.get_node(stack.run_id, "@0")
    assert node is not None
    resumed = await _resumed_by_a_person(stack, rerun=[f"n{node.seq}"])
    assert resumed["progress_revision"] == 1
    await stack.result("@0", "tool", _A)
    rerun = stack.store.get_node(stack.run_id, "@0")
    assert rerun is not None
    assert rerun.generation == 2
    wake = await _woken(stack, resumed["job_id"], after_revision=1)
    assert (wake.wake_reason, wake.job.progress_revision) == ("progress", 2)
    assert stack.store.settlement_revision(stack.run_id) == 2
    await _interrupt(stack, PLUGIN_TOOLS_CHANGED)

    await _next_attempt(stack)

    assert (await stack.submit("@0", "tool", _A)).cached
    assert stack.counting_tool.lines == ["a", "a"]


async def _resumed_by_a_person(stack: WorkflowStack, **arguments: object) -> dict[str, Any]:
    """End the attempt with a report and, once its job delivered it, resume the run as its owner's call does."""
    await stack.finish_attempt(result="the report")
    await _ended_job(stack, str(stack.store.get_run(stack.run_id).job_id))
    attempt = stack.store.get_run(stack.run_id).attempt
    handle = json.loads(await stack.call("workflow_write", action="resume", run_id=stack.run_id, **arguments))
    await stack.until(lambda: stack.store.get_run(stack.run_id).attempt == attempt + 1)
    return handle


@pytest.mark.asyncio
async def test_edited_resume_keeps_progress_when_a_work_node_becomes_a_fan_out(stack: WorkflowStack) -> None:
    """Replacing a settled key with a structural group cannot hide the first new branch's settlement."""
    await _started(stack)
    assert await stack.result("@0", "tool", _A) == "appended"
    resumed = await _resumed_by_a_person(
        stack,
        source="""\
from mindroom.workflow import parallel, tool

def main(args):
    return parallel([
        lambda: tool("counter", "append", line="a"),
        lambda: tool("counter", "append", line="b"),
    ])
""",
    )
    assert resumed["progress_revision"] == 1
    await stack.submit("@0", "group", {"op": "parallel"}, {"members": ["/0:0", "/0:1"]})
    assert await stack.result("/0:0@0", "tool", _A) == "appended"
    running, release = asyncio.Event(), asyncio.Event()

    async def pause_slow() -> None:
        running.set()
        await release.wait()

    stack.counting_tool.after_effect = pause_slow
    try:
        slow = await stack.submit("/0:1@0", "tool", _B)
        await stack.until(running.is_set)
        waited = await stack.call("job", action="wait", job_id=resumed["job_id"], after_revision=1, wait_timeout=2)
        wake = json.loads(waited)
        assert (wake["wake_reason"], wake["progress_revision"]) == ("progress", 2), wake
        node = stack.store.get_node(stack.run_id, "/0:1@0")
        assert node is not None
        assert node.state is WorkflowNodeState.RUNNING
    finally:
        release.set()
    assert (await stack.settled(slow)).result == "appended"
    await stack.finish_attempt(result="report")


async def _interrupted_and_resumed(stack: WorkflowStack) -> None:
    """Lose the attempt to a restart of its process and let the pass start the next one, which remembers nothing."""
    await _interrupt(stack, PLUGIN_TOOLS_CHANGED)
    await _next_attempt(stack)


@pytest.mark.asyncio
async def test_changed_call_in_an_attempt_that_mindroom_started_logs_the_notice(stack: WorkflowStack) -> None:
    """An attempt that follows an interruption runs the script the last one ran, so a changed call is told there too."""
    await _started(stack)
    await stack.result("@0", "tool", _A)
    seq = stack.store.nodes(stack.run_id)[0].seq

    await _interrupted_and_resumed(stack)
    await stack.result("@0", "tool", _B)

    assert stack.store.log(stack.run_id) == [
        f"Call n{seq} changed between attempts without a script edit. It probably contains the time or a random "
        "value; use now() or random() from mindroom.workflow.",
    ]


@pytest.mark.asyncio
async def test_rerun_of_an_ambiguous_call_survives_an_interruption_before_the_call(
    stack: WorkflowStack,
    barrier: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The resume that named the call was accepted, so a later attempt runs the call too, once."""
    await _started(stack)
    await _killed_at(stack, barrier, "before_receipt", monkeypatch)
    await stack.next_primary()
    with pytest.raises(NodeFailed):
        await stack.result("@0", "tool", _A)
    node = stack.store.get_node(stack.run_id, "@0")
    assert node is not None
    await _resumed_by_a_person(stack, rerun=[f"n{node.seq}"])

    await _interrupted_and_resumed(stack)

    assert await stack.result("@0", "tool", _A) == "appended"
    await _interrupted_and_resumed(stack)
    assert (await stack.submit("@0", "tool", _A)).cached
    assert stack.counting_tool.lines == ["a", "a"]


@pytest.mark.asyncio
async def test_call_after_a_rerun_runs_again_after_an_interruption_between_them(stack: WorkflowStack) -> None:
    """The call that follows a rerun may see something else, also when the attempt that reran died before it."""
    await _started(stack)
    await stack.result("@0", "tool", _A)
    await stack.result("@1", "tool", _B)
    node = stack.store.get_node(stack.run_id, "@0")
    assert node is not None
    await _resumed_by_a_person(stack, rerun=[f"n{node.seq}"])
    await stack.result("@0", "tool", _A)

    await _interrupted_and_resumed(stack)

    assert (await stack.submit("@0", "tool", _A)).cached
    assert await stack.result("@1", "tool", _B) == "appended"
    assert stack.counting_tool.lines == ["a", "b", "a", "b"]


@pytest.mark.asyncio
async def test_live_question_after_a_rerun_is_not_reattached_after_an_interruption_between_them(
    stack: WorkflowStack,
) -> None:
    """A crash between a rerun call and an earlier attempt's live question does not reattach that stale question (B4)."""
    question: dict[str, object] = {"question": "Ship?", "options": ["Yes", "No"]}
    stack.show()
    await _started(stack)
    await stack.result("@0", "tool", _A)
    first = await stack.submit("@1", "ask", question)
    assert first.state == "waiting"
    node = stack.store.get_node(stack.run_id, "@0")
    assert node is not None
    await _resumed_by_a_person(stack, rerun=[f"n{node.seq}"])
    await stack.result("@0", "tool", _A)

    await _interrupted_and_resumed(stack)

    assert (await stack.submit("@0", "tool", _A)).cached
    second = await stack.submit("@1", "ask", question)
    saved = stack.store.get_node(stack.run_id, "@1")
    assert saved is not None
    assert (second.state, saved.generation) == ("waiting", 2)


@pytest.mark.asyncio
async def test_call_after_a_changed_result_runs_again_when_the_attempt_died_before_it_compared(
    stack: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The result a `cached=False` call had before is saved with its dispatch, so the receipt alone tells it changed."""
    answer, every_time = tool_args("counter", "answer"), {"cached": False}
    stack.counting_tool.answers = ["old", "new", "new"]
    await _started(stack)
    await stack.result("@0", "tool", answer, every_time)
    await stack.result("@1", "tool", _A)
    await _interrupted_and_resumed(stack)
    execute, received = ScriptToolBroker.execute_for_workflow, asyncio.Event()

    async def stopped_after_the_receipt(*args: Any, **options: Any) -> ScriptCallRecord:  # noqa: ANN401
        await execute(*args, **options)
        received.set()
        return await asyncio.Event().wait()  # type: ignore[return-value]

    monkeypatch.setattr(ScriptToolBroker, "execute_for_workflow", stopped_after_the_receipt)
    await stack.submit("@0", "tool", answer, every_time)
    await received.wait()
    monkeypatch.setattr(ScriptToolBroker, "execute_for_workflow", execute)

    await _interrupted_and_resumed(stack)

    assert stack.store.get_node(stack.run_id, "@0").result == "new"  # type: ignore[union-attr]
    assert await stack.result("@0", "tool", answer, every_time) == "new"
    assert await stack.result("@1", "tool", _A) == "appended"
    assert stack.counting_tool.lines == ["a", "a"]


@pytest.mark.asyncio
async def test_call_after_a_changed_fan_out_runs_again_after_an_interruption_between_them(
    stack: WorkflowStack,
) -> None:
    """A fan-out whose items changed dirties what follows its join, and the next attempt still knows."""
    fan_out: dict[str, object] = {"op": "foreach"}
    await _started(stack)
    await stack.submit("@0", "group", fan_out, {"members": ["/0:0"]})
    await stack.result("@1", "tool", _A)
    await _resumed_by_a_person(stack)
    await stack.submit("@0", "group", fan_out, {"members": ["/0:0", "/0:1"]})

    await _interrupted_and_resumed(stack)

    assert (await stack.submit("@0", "group", fan_out, {"members": ["/0:0", "/0:1"]})).cached
    assert await stack.result("@1", "tool", _A) == "appended"
    assert stack.counting_tool.lines == ["a", "a"]


@pytest.mark.asyncio
async def test_call_that_may_have_run_is_not_run_because_a_call_before_it_ran_again(
    stack: WorkflowStack,
    barrier: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Only a resume that names it runs an ambiguous call again; a rerun before it does not, in any later attempt."""
    monkeypatch.delenv("MINDROOM_WORKFLOW_FAULT_DIR")
    await _started(stack)
    await stack.result("@0", "tool", _B)
    monkeypatch.setenv("MINDROOM_WORKFLOW_FAULT_DIR", str(barrier))
    await stack.submit("@1", "tool", _A)
    await stack.until((barrier / "before_receipt.reached").exists)
    await stack.restart(kill=True)
    monkeypatch.delenv("MINDROOM_WORKFLOW_FAULT_DIR")
    await stack.next_primary()
    first = stack.store.get_node(stack.run_id, "@0")
    assert first is not None
    await _resumed_by_a_person(stack, rerun=[f"n{first.seq}"])
    await stack.result("@0", "tool", _B)

    await _interrupted_and_resumed(stack)

    with pytest.raises(NodeFailed) as error:
        await stack.result("@1", "tool", _A)
    assert (error.value.kind, stack.counting_tool.lines) == ("indeterminate", ["b", "a", "b"])


@pytest.mark.asyncio
async def test_postgres_orchestrator_rejects_foreign_maintenance_with_a_live_job(
    tmp_path: Path,
    postgres_journal_url: str,
) -> None:
    """With separate control volumes and job journals, the second primary cannot start maintenance."""
    target = postgres_schema_target(postgres_journal_url, prefix="workflow_journal_owner")
    database = target.store_database()
    config = Config(workflow_runs=StoreDatabaseConfig(backend="postgres", postgres_schema=target.schema))

    def primary(paths: RuntimePaths) -> _MultiAgentOrchestrator:
        paths = replace(paths, env_file_values={config.database.database_url_env: target.database_url})
        return _MultiAgentOrchestrator(runtime_paths=paths, config=config, api_enabled=False)

    with workflow_stack(tmp_path / "owner", database=database, extra_tools=("workflow",)) as owner:
        local = primary(owner.context.runtime_paths)
        foreign = primary(owner_context(tmp_path / "foreign").runtime_paths)
        try:
            await local._bind_event_journal()
            await owner.open_jobs()
            try:
                handle = await _started(owner)
                run = owner.store.get_run(owner.run_id)
                assert run.job_id == handle["job_id"]
                assert foreign.workflow_engine.store.get_run(run.run_id) == run
                with pytest.raises(PermanentStartupError, match="belongs to another event journal"):
                    await foreign._bind_event_journal()
                assert owner.store.get_run(run.run_id) == run
                await owner.finish_attempt(result="still running")
                assert (await _ended_job(owner, handle["job_id"])).status == "completed"
            finally:
                await owner.close()
        finally:
            await foreign.stop()
            await local.stop()


@pytest.mark.asyncio
@pytest.mark.parametrize("prior_cost", [None, 0.25], ids=["no-usage", "subtotal"])
async def test_run_whose_job_ended_without_a_stop_is_replayed_under_its_owner(
    stack: WorkflowStack,
    prior_cost: float | None,
) -> None:
    """Collecting an interrupted job reports incomplete spend but leaves the replay under its owner."""
    handle = await _started(stack)
    job_id = handle["job_id"]
    if prior_cost is not None:
        run = stack.store.get_run(stack.run_id)
        assert stack.store.add_usage(run.run_id, "@0", 1, 1, 1, {"cost_usd": prior_cost}, epoch=run.epoch)
    await stack.restart(kill=True)
    await stack.jobs.continue_stopped(job_id, None)

    assert await stack.recover() == [stack.run_id]
    waited = await stack.jobs.wait(job_id, owner=stack.context.execution_identity, depth=0)
    assert waited.job.status == "interrupted"
    assert waited.claim is not None
    cost = SubagentCost()
    with receiving_subagent_cost(cost):
        await consume_tool_job(stack.jobs, waited.job, waited.claim)
    assert stack.store.get_run(stack.run_id).state is WorkflowRunState.RUNNING
    assert cost.workflows_usd == prior_cost
    assert cost.reply_cost_unknown(has_cost=prior_cost is not None)

    await stack.finish_attempt(result="the report")
    status = json.loads(await stack.call("workflow_read", action="get", run_id=stack.run_id))
    assert (status["status"], status["attempt"], status["result"]) == ("completed", 2, "the report")
    assert (await _ended_job(stack, job_id)).status == "interrupted"


@pytest.mark.asyncio
async def test_run_whose_job_ended_without_a_stop_ends_when_its_owner_lost_access(stack: WorkflowStack) -> None:
    """The owner's access decides, as for a run with no job."""
    handle = await _started(stack)
    await stack.restart(kill=True)
    await stack.jobs.continue_stopped(handle["job_id"], None)
    stack.access = "revoked"

    assert await stack.recover() == []

    run = stack.store.get_run(stack.run_id)
    assert (run.state, run.error, run.attempt) == (
        WorkflowRunState.INTERRUPTED,
        "The requester no longer has access.",
        1,
    )


@pytest.mark.asyncio
async def test_a_continued_job_that_is_cancelled_cancels_the_run(stack: WorkflowStack) -> None:
    """The job a restart continued still stops its run."""
    handle = await _started(stack)
    await stack.restart()
    await stack.next_primary()

    await stack.jobs.cancel(handle["job_id"], owner=stack.context.execution_identity, depth=0)
    await wait_for_status(stack.jobs, handle["job_id"], "cancelled")

    assert stack.store.get_run(stack.run_id).state is WorkflowRunState.CANCELLED
    assert stack.attempt.state is ScriptRunState.CANCELLED


@pytest.mark.asyncio
async def test_a_job_whose_run_is_gone_ends_instead_of_continuing(stack: WorkflowStack) -> None:
    """Nothing is left to wait for, so the job ends interrupted."""
    handle = await _started(stack)
    await stack.restart()
    assert stack.store.prune("9999-01-01T00:00:00Z") == 0
    await stack.engine.cancel(stack.run_id, reason="Cancelled by the agent.")
    assert stack.store.prune("9999-01-01T00:00:00Z") == 1

    await stack.continue_jobs()

    assert (await _ended_job(stack, handle["job_id"])).status == "interrupted"


@pytest.mark.asyncio
async def test_indeterminate_call_of_a_killed_primary_fails_the_script_that_does_not_catch_it(
    stack: WorkflowStack,
    barrier: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The broker's receipt of the cut call is closed as indeterminate, and the call's node says how to run it again."""
    await _started(stack)
    await _killed_at(stack, barrier, "before_receipt", monkeypatch)
    await stack.next_primary()

    with pytest.raises(NodeFailed) as error:
        await stack.result("@0", "tool", _A)

    node = stack.store.get_node(stack.run_id, "@0")
    assert node is not None
    assert node.handle is not None
    script_run_id, _, call_id = node.handle.ref.partition(":")
    assert stack.script_store.get_call(script_run_id, call_id).state is ScriptCallState.INDETERMINATE
    assert (node.state, error.value.kind) == (WorkflowNodeState.INDETERMINATE, "indeterminate")
    assert f'rerun=["n{node.seq}"]' in str(error.value)


@pytest.mark.asyncio
async def test_pass_leaves_the_next_attempt_to_a_job_that_is_not_continued_yet(stack: WorkflowStack) -> None:
    """Until the job runtime granted the job again and can cancel the run, nothing starts; then the job starts it."""
    handle = await _started(stack)
    await stack.restart(kill=True)

    assert await stack.recover() == []
    assert await stack.maintain() == []
    waiting = stack.store.get_run(stack.run_id)
    await stack.continue_jobs()
    await stack.until(lambda: stack.store.get_run(stack.run_id).attempt == 2)

    # The pass recorded the end of the attempt the kill left and started none; the job started the next one, once.
    assert (waiting.state, waiting.attempt, len(stack.scripts.launched)) == (WorkflowRunState.STARTING, 1, 1)
    await stack.jobs.cancel(handle["job_id"], owner=stack.context.execution_identity, depth=0)
    await wait_for_status(stack.jobs, handle["job_id"], "cancelled")
    assert stack.store.get_run(stack.run_id).state is WorkflowRunState.CANCELLED
    assert stack.attempt.state is ScriptRunState.CANCELLED


@pytest.mark.asyncio
async def test_job_stopped_before_it_was_continued_leaves_no_attempt_running(
    stack: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A Stop of the waiting job ends the run with it: no pass starts an attempt nobody can stop, also while it drains."""
    handle = await _started(stack)
    await stack.restart(kill=True)
    assert await stack.recover() == []
    drained, settle = asyncio.Event(), stack.jobs._settle

    async def held(*args: Any) -> None:  # noqa: ANN401
        await drained.wait()
        await settle(*args)

    monkeypatch.setattr(stack.jobs, "_settle", held)
    stopping = asyncio.create_task(stack.jobs.cancel(handle["job_id"], owner=stack.context.execution_identity, depth=0))
    await wait_for_status(stack.jobs, handle["job_id"], "cancel_requested")

    # The job no longer waits to be continued and has not ended: it is being stopped, and nothing may start.
    try:
        started = await stack.maintain()
    finally:
        drained.set()
        await stopping
    assert (started, len(stack.scripts.launched)) == ([], 0)
    await wait_for_status(stack.jobs, handle["job_id"], "cancelled")
    assert await stack.maintain() == []

    run = stack.store.get_run(stack.run_id)
    stopped = "The run's job was stopped before its next attempt started."
    assert (run.state, run.error, len(stack.scripts.launched)) == (WorkflowRunState.CANCELLED, stopped, 0)


@pytest.mark.asyncio
async def test_pass_that_began_before_a_resume_was_admitted_leaves_the_resumed_run(
    stack: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A run's job is looked up when the run is judged, so a job admitted after the pass began is not taken for gone."""
    first = await _started(stack)
    await stack.end_attempt(ScriptRunState.FAILED)
    await _ended_job(stack, first["job_id"])
    scanning, scanned, list_runs = threading.Event(), threading.Event(), stack.store.list_runs

    def slow_first_scan(**options: Any) -> list[WorkflowRun]:  # noqa: ANN401
        if not scanning.is_set():
            scanning.set()
            scanned.wait(SETTLE_TIMEOUT_SECONDS)
        return list_runs(**options)

    monkeypatch.setattr(stack.store, "list_runs", slow_first_scan)
    passing = asyncio.create_task(stack.maintain())
    await stack.until(scanning.is_set)
    stack.scripts.hold_launch = asyncio.Event()
    try:
        handle = json.loads(await stack.call("workflow_write", action="resume", run_id=first["run_id"]))
        await stack.until(lambda: len(stack.scripts.launched) == 2)
    finally:
        scanned.set()
    assert await passing == []
    stack.scripts.hold_launch.set()
    await stack.until(lambda: stack.store.get_run(stack.run_id).attempt == 2)

    run = stack.store.get_run(stack.run_id)
    assert (run.state, run.job_id, run.error) == (WorkflowRunState.RUNNING, handle["job_id"], None)


@pytest.mark.asyncio
async def test_pass_without_a_job_runtime_decides_nothing_about_the_run_of_a_job(
    stack: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With background jobs off the saved jobs wait untouched: no run of one is started, ended or deleted.

    Only the end of an attempt whose process is gone is recorded, which needs no word from the job.
    """
    never = "job-the-runtime-may-hold"
    intent = stack.reserve(SCRIPT, origin_job_id=never, job_id=never)
    await _started(stack)
    await stack.restart(kill=True)
    monkeypatch.setattr(job_runtime_module, "get_background_runtime", lambda _paths: None)

    assert await stack.recover() == []

    run = stack.store.get_run(stack.run_id)
    assert (run.state, run.attempt, len(stack.scripts.launched)) == (WorkflowRunState.STARTING, 1, 0)
    assert stack.store.get_run(intent.run_id).state is WorkflowRunState.STARTING


@pytest.mark.asyncio
async def test_cancel_of_a_run_that_waits_for_its_next_attempt_cancels_it(stack: WorkflowStack) -> None:
    """The run is judged as it is now, not by how its last process ended, and no later pass starts it."""
    handle = await _started(stack)
    await _interrupt(stack, RUNTIME_RESTARTED)
    stack.scripts.refuse_launch = RuntimeError("Background script runtime reconciliation is in progress.")
    assert await stack.maintain() == []
    assert stack.store.get_run(stack.run_id).state is WorkflowRunState.STARTING

    await stack.jobs.cancel(handle["job_id"], owner=stack.context.execution_identity, depth=0)
    await wait_for_status(stack.jobs, handle["job_id"], "cancelled")
    stack.scripts.refuse_launch = None
    assert await stack.maintain() == []

    run = stack.store.get_run(stack.run_id)
    assert (run.state, run.error, run.attempt) == (WorkflowRunState.CANCELLED, "The run's job was cancelled.", 1)


@pytest.mark.asyncio
@pytest.mark.parametrize("restarted", [True, False])
async def test_run_whose_job_was_stopped_for_the_access_its_owner_lost_ends_interrupted_with_that_reason(
    stack: WorkflowStack,
    restarted: bool,
) -> None:
    """The job runtime stops a job whose requester lost the access, also one a restart left waiting: the run says why."""
    handle = await _started(stack)
    if restarted:
        await stack.restart(kill=True)
        assert await stack.recover() == []
    stack.access = "revoked"
    stack.refuse_admission()

    await stack.jobs.cancel_revoked()
    # The job ends as its run did, where that had an attempt to stop.
    await wait_for_status(stack.jobs, handle["job_id"], "cancelled" if restarted else "interrupted")
    assert await stack.maintain() == []

    run = stack.store.get_run(stack.run_id)
    assert (run.state, run.error) == (WorkflowRunState.INTERRUPTED, "The requester no longer has access.")


@pytest.mark.asyncio
async def test_run_that_waits_for_an_attempt_when_its_job_is_stopped_is_ended_too(stack: WorkflowStack) -> None:
    """A run with no process and no job would wait for ever and count against its owner's limit."""
    handle = await _started(stack)
    await _interrupt(stack, RUNTIME_RESTARTED)
    stack.scripts.refuse_launch = RuntimeError("Background script runtime reconciliation is in progress.")
    assert await stack.maintain() == []
    await stack.restart()
    await stack.jobs.cancel(handle["job_id"], owner=stack.context.execution_identity, depth=0)
    await wait_for_status(stack.jobs, handle["job_id"], "cancelled")

    assert await stack.recover() == []

    run = stack.store.get_run(stack.run_id)
    assert (run.state, run.error) == (
        WorkflowRunState.CANCELLED,
        "The run's job was stopped before its next attempt started.",
    )


def _script_runtime(
    stack: WorkflowStack,
    config: Config | None = None,
    *,
    synced: bool = True,
    rooms: tuple[str, ...] | None = None,
) -> SimpleNamespace:
    """Return what the workflow lifecycle uses of the script runtime: the real resolver over a bot of the stack's owner.

    *config* is the live configuration, the stack's own when not given; the agents it names have a running bot,
    which finished its first sync if *synced* and is in *rooms*, the stack's own room when not given.
    """
    config = config or stack.context.config
    bot = SimpleNamespace(
        running=True,
        first_sync_complete=synced,
        client=SimpleNamespace(rooms=dict.fromkeys((stack.context.room_id,) if rooms is None else rooms)),
        config=config,
        orchestrator=SimpleNamespace(agent_reply_memberships=object()),
        tool_runtime_support=SimpleNamespace(context_for_identity=lambda _identity, **_owner: stack.context),
    )
    paths = stack.context.runtime_paths
    resolver = _LiveScriptRuntimeResolver(
        runtime_paths=paths,
        bot_provider=lambda name: bot if name in config.agents else None,  # type: ignore[arg-type, return-value]
        worker_backend_provider=lambda _run: None,
    )
    return SimpleNamespace(
        resolver=resolver,
        runtime_paths=paths,
        config_provider=lambda: config,
        pass_timeout_seconds=30.0,
        retention_seconds=3600.0,
        after_reconcile=None,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("queued", [False, True], ids=["executing-prune", "queued-recovery"])
async def test_maintenance_timeout_attributes_offload(
    stack: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
    queued: bool,
) -> None:
    """A pass reports whether its worker started and logs once if the worker finishes after cancellation."""
    script_runtime = _script_runtime(stack)
    lifecycle = WorkflowRuntimeLifecycle(engine=stack.engine, script_runtime=script_runtime)  # type: ignore[arg-type]
    loop = asyncio.get_running_loop()
    run_in_executor = loop.run_in_executor
    ready, release = asyncio.Event(), threading.Event()
    deadline = asyncio.timeout(None)
    # Expire the real asyncio timeout at the desired boundary rather than depending on host scheduling speed.
    monkeypatch.setattr(
        workflow_runtime,
        "asyncio",
        SimpleNamespace(timeout=lambda _seconds: deadline, to_thread=asyncio.to_thread),
    )
    prune = stack.store.prune

    def slow_prune(cutoff: str, held: Collection[str] | None, *, keep_headless: bool) -> int:
        loop.call_soon_threadsafe(ready.set)
        assert release.wait(SETTLE_TIMEOUT_SECONDS)
        return prune(cutoff, held, keep_headless=keep_headless)

    monkeypatch.setattr(stack.store, "prune", slow_prune)
    late_event = "workflow_maintenance_offload_finished_after_timeout"
    with ThreadPoolExecutor(max_workers=1) as pool, structlog.testing.capture_logs() as logs:
        if queued:
            pool.submit(release.wait, SETTLE_TIMEOUT_SECONDS)

        def submit[T](_executor: Executor | None, call: Callable[..., T], *args: object) -> asyncio.Future[T]:
            future = run_in_executor(pool, call, *args)
            if queued:
                ready.set()
            return future

        with monkeypatch.context() as submitting:
            submitting.setattr(loop, "run_in_executor", submit)
            passing = asyncio.create_task(lifecycle._maintain())
            try:
                await asyncio.wait_for(ready.wait(), SETTLE_TIMEOUT_SECONDS)
                deadline.reschedule(loop.time())
                await passing
                assert not any(entry["event"] == late_event for entry in logs)
            finally:
                release.set()
                await run_in_executor(pool, lambda: None)  # Drain the worker before ending log capture.

    [failed] = [entry for entry in logs if entry["event"] == "workflow_maintenance_pass_failed"]
    assert failed["phase"] == ("recover" if queued else "prune")
    assert failed["budget_seconds"] == script_runtime.pass_timeout_seconds / 2
    assert failed["elapsed_ms"] >= 0
    assert failed["offload_op"] == ("list_runs" if queued else "prune")
    assert failed["worker_started"] is not queued
    assert failed["queue_wait_ms"] >= 0
    late = [entry for entry in logs if entry["event"] == late_event]
    if queued:
        assert failed["worker_elapsed_ms"] is None
        assert not late
    else:
        [finished] = late
        assert finished["op"] == "prune"
        assert finished["queue_wait_ms"] == failed["queue_wait_ms"]
        assert finished["exec_ms"] >= failed["worker_elapsed_ms"] >= 0
        assert finished["total_ms"] == pytest.approx(finished["exec_ms"] + finished["queue_wait_ms"])


@pytest.mark.asyncio
@pytest.mark.parametrize("external", [False, True], ids=["descendant", "cross-tree"])
async def test_maintenance_reads_live_runs_and_nested_owners_off_loop(
    tmp_path: Path,
    workflow_database: ResolvedStoreDatabase,
    monkeypatch: pytest.MonkeyPatch,
    external: bool,
) -> None:
    """A live nested workflow follows its reply owner without reading the store on the event loop."""
    with workflow_stack(tmp_path, database=workflow_database) as stack:
        views = stack.show()
        try:
            owner = stack.reserve(owner="turn:reply:delivery")
            if external:
                owned_run = stack.reserve(owner=f"nested-caller:{owner.run_id}:inline")
            else:
                owned_run = stack.reserve(owner="nested:child", parent_run_id=owner.run_id)
            loop_thread = threading.get_ident()
            checked: list[tuple[str, str, str]] = []

            async def reply_open(agent: str, reply: str, delivery: str) -> bool:
                assert threading.get_ident() == loop_thread
                checked.append((agent, reply, delivery))
                return True

            lifecycle = WorkflowRuntimeLifecycle(
                engine=stack.engine,
                script_runtime=_script_runtime(stack),  # type: ignore[arg-type]
                reply_open=reply_open,
            )
            with assert_workflow_store_off_loop(stack.store, monkeypatch):
                await views.start()
                await lifecycle._maintain()

            assert checked == [(owner.agent_name, "reply", "delivery")] * 2
            assert stack.store.get_run(owned_run.run_id).state is WorkflowRunState.STARTING
        finally:
            await views.close()
            await stack.engine.close()


@pytest.mark.asyncio
async def test_maintenance_leaves_shared_headless_runs_to_their_owner(
    tmp_path: Path,
    workflow_database: ResolvedStoreDatabase,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Matrix retention and card discovery must not claim a separate volume's headless work."""
    monkeypatch.setattr(store_module, "_MAX_INLINE_RESULT_BYTES", 16)
    finished = {"attempt": 1, "state": WorkflowRunState.COMPLETED, "finished_at": "2025-01-01T00:00:00Z"}
    with workflow_stack(tmp_path, database=workflow_database) as stack:
        try:
            matrix = stack.reserve(**finished)
            headless = stack.reserve(room_id="headless:" + "a" * 32, owner="inline:" + "b" * 32, attempt=1)
            child = stack.reserve(parent_run_id=headless.run_id, **finished)
            result = "a detached result stored out of row"
            spill = stack.store.put_node(
                WorkflowNode(
                    run_id=headless.run_id,
                    key="@0",
                    kind="tool",
                    lane="",
                    idx=0,
                    digest="first",
                    attempt=headless.attempt,
                    request={},
                    state=WorkflowNodeState.COMPLETED,
                    result=result,
                ),
                headless.epoch,
            )
            assert spill.result_file is not None
            set_run(stack.store, headless.run_id, **finished)
            targets = {matrix.run_id} if stack.store.is_postgres else {matrix.run_id, headless.run_id}
            card_targets = set(stack.store.unshown_runs())

            lifecycle = WorkflowRuntimeLifecycle(engine=stack.engine, script_runtime=_script_runtime(stack))  # type: ignore[arg-type]
            await lifecycle._maintain()

            saved_ids = {run.run_id for run in stack.store.list_runs()}
            if stack.store.is_postgres:
                assert saved_ids == {headless.run_id, child.run_id}
                assert stack.store.whole_result(spill) == result
            else:
                assert not saved_ids
            assert card_targets == targets
        finally:
            await stack.engine.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("agents", [{"watcher": ["counter", "shell"]}, {"other": ["workflow"]}], ids=["tool", "agent"])
async def test_run_with_no_job_ends_when_its_agent_or_the_workflow_toolkit_was_removed_while_it_was_stopped(
    stack: WorkflowStack,
    agents: dict[str, list[str]],
) -> None:
    """The run's agent must still be offered `workflow`: what a restart finds removed ends the run, and it does not wait."""
    removed = stack.context.config.model_copy(
        update={"agents": {name: AgentConfig(display_name=name, tools=tools) for name, tools in agents.items()}},
    )
    script_runtime = _script_runtime(stack, removed)
    await stack.start(SCRIPT)
    await WorkflowRuntimeLifecycle(engine=stack.engine, script_runtime=script_runtime).start()  # type: ignore[arg-type]
    await _interrupt(stack, RUNTIME_RESTARTED)

    await script_runtime.after_reconcile()

    run = stack.store.get_run(stack.run_id)
    assert (run.state, run.attempt, run.error) == (
        WorkflowRunState.INTERRUPTED,
        1,
        "The requester no longer has access.",
    )
    assert len(stack.scripts.launched) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("synced", "rooms", "ends"),
    [
        (False, (), (WorkflowRunState.STARTING, None, 1)),
        (True, ("!another:example.test",), (WorkflowRunState.INTERRUPTED, "The requester no longer has access.", 1)),
        (True, None, (WorkflowRunState.RUNNING, None, 2)),
    ],
    ids=["before_sync", "left_the_room", "in_the_room"],
)
async def test_run_goes_on_only_once_its_bot_is_synced_and_still_in_the_runs_room(
    stack: WorkflowStack,
    synced: bool,
    rooms: tuple[str, ...] | None,
    ends: tuple[WorkflowRunState, str | None, int],
) -> None:
    """A requester the agent still answers does not make its bot serve a room it left: there the run gets no attempt.

    Before the bot's first sync nobody knows which rooms it is in, so the run waits.
    """
    script_runtime = _script_runtime(stack, synced=synced, rooms=rooms)
    await stack.start(SCRIPT)
    await WorkflowRuntimeLifecycle(engine=stack.engine, script_runtime=script_runtime).start()  # type: ignore[arg-type]
    await _interrupt(stack, RUNTIME_RESTARTED)

    await script_runtime.after_reconcile()

    run = stack.store.get_run(stack.run_id)
    assert (run.state, run.error, len(stack.scripts.launched)) == ends


def test_access_to_a_team_grants_its_members_and_no_agent_outside_it(stack: WorkflowStack) -> None:
    """Whoever reaches a team reaches its exact members through it; any other pair of bot and agent is asked for both."""
    config, member = stack.context.config.model_copy(deep=True), stack.context.agent_name
    config.teams["crew"] = TeamConfig(display_name="Crew", role="Answers together.", agents=[member])

    assert accessed_entities(config, "crew", member) == {"crew"}
    assert accessed_entities(config, "crew", "outsider") == {"crew", "outsider"}
    assert accessed_entities(config, "outsider", member) == {"outsider", member}


@pytest.mark.asyncio
@pytest.mark.usefixtures("enforce_turn_authorization")
async def test_run_that_a_teams_member_started_is_answered_for_by_the_team(stack: WorkflowStack) -> None:
    """The requester reaches the member through the team, and only the team's bot is in the room: the run goes on.

    The real resolver answers. A plain script of the same member is its agent's own, as it was.
    """
    context, alice = stack.context, stack.context.requester_id
    config = context.config.model_copy(deep=True)
    config.teams["crew"] = TeamConfig(display_name="Crew", role="Answers together.", agents=[context.agent_name])
    with_responder_access(config, "crew", users=[alice])
    with_responder_access(config, context.agent_name, users=["@somebody-else:example.test"])

    def bot(*rooms: str) -> SimpleNamespace:
        return SimpleNamespace(
            running=True,
            first_sync_complete=True,
            client=SimpleNamespace(rooms=dict.fromkeys(rooms)),
            config=config,
            orchestrator=SimpleNamespace(agent_reply_memberships=AgentReplyMembershipIndex()),
            tool_runtime_support=SimpleNamespace(context_for_identity=lambda _identity, **_owner: context),
        )

    bots = {context.agent_name: bot(), "crew": bot(context.room_id)}
    for name, named in bots.items():
        named.agent_name = name
    resolver = _LiveScriptRuntimeResolver(context.runtime_paths, bots.get, lambda _run: None)  # type: ignore[arg-type]
    script_runtime = SimpleNamespace(
        resolver=resolver,
        runtime_paths=context.runtime_paths,
        config_provider=lambda: config,
    )
    lifecycle = WorkflowRuntimeLifecycle(engine=stack.engine, script_runtime=script_runtime)  # type: ignore[arg-type]
    await stack.start(SCRIPT)
    served = serialize_tool_execution_identity(replace(context.execution_identity, transport_agent_name="crew"))
    run = replace(stack.store.get_run(stack.run_id), execution_identity=served)

    access = lifecycle._access(run)

    assert access is context
    # The team's bot posts the run's cards, so the answers and the Resume a person sends to them are its to act on.
    own = stack.store.get_run(stack.run_id)
    assert (lifecycle._served_by(run), lifecycle._served_by(own)) == ("crew", context.agent_name)
    attempt = replace(stack.attempt, execution_identity=served)
    assert resolver.is_authorized(attempt) is True
    assert resolver.is_authorized(replace(attempt, workflow_run_id=None)) is False


@pytest.mark.asyncio
async def test_run_that_a_named_child_started_is_served_by_the_bot_its_turn_ran_through(tmp_path: Path) -> None:
    """Agent A ran agent B as a child and B started the run: the run is B's, and A's bot carries its calls.

    The identity the run saved names A as its transport, so the context rebuilt for each call must too: B's own
    bot would stamp itself, and the broker would refuse every call of the run.
    """
    with workflow_stack(tmp_path, extra_tools=("workflow",), other_agents=("helper",), require_approval=()) as stack:
        # As `child_tool_runtime_context` leaves it: the child is the agent, and the caller's bot the transport.
        caller = replace(stack.context, agent_name="helper", transport_agent_name="watcher")
        built: list[str] = []

        def bot(name: str) -> SimpleNamespace:
            def build(identity: ToolExecutionIdentity, *, correlation_id: str) -> ToolRuntimeContext:
                built.append(name)
                assert identity.agent_name == caller.agent_name
                assert identity.requester_id == caller.requester_id
                return replace(caller, transport_agent_name=name, correlation_id=correlation_id)

            return SimpleNamespace(
                running=True,
                config=caller.config,
                tool_runtime_support=SimpleNamespace(context_for_identity=build),
            )

        bots = {name: bot(name) for name in ("watcher", "helper")}
        resolver = _LiveScriptRuntimeResolver(caller.runtime_paths, bots.get, lambda _run: None)  # type: ignore[arg-type]
        stack.context = caller
        await stack.start()
        try:
            attempt = stack.attempt
            saved = parse_tool_execution_identity_payload(attempt.execution_identity)

            resolved = resolver.resolve(attempt, correlation_id="a-call")

            assert (attempt.agent_name, saved.transport_agent_name, built) == ("helper", "watcher", ["watcher"])
            assert resolved.execution_identity == saved
            # A plain script of the child is its agent's own, as it was.
            resolver.resolve(replace(attempt, workflow_run_id=None), correlation_id="a-call")
            assert built == ["watcher", "helper"]
        finally:
            await stack.engine.close()


@pytest.mark.asyncio
@pytest.mark.usefixtures("enforce_turn_authorization")
@pytest.mark.parametrize("lost", ["the requester's access to the child", "the serving bot's place in the room"])
async def test_run_of_a_named_child_answers_to_the_childs_access_and_to_the_room_of_the_bot_that_serves_it(
    tmp_path: Path,
    lost: str,
) -> None:
    """Agent A's bot carries the calls of a run that is agent B's: it grants nothing that B's own access does not.

    One answer serves every call: the gateway's and the broker's (`is_authorized`) and an attempt's or an agent's
    (`_access`). The reproducers of the second full review (Sol R2-B and B2, Astra B4).
    """
    with workflow_stack(tmp_path, extra_tools=("workflow",), other_agents=("helper",)) as stack:
        context, config = stack.context, stack.context.config
        config.agents["helper"].tools = ["counter", "workflow"]
        for agent in ("watcher", "helper"):
            with_responder_access(config, agent, users=[context.requester_id])
        stack.context = replace(context, agent_name="helper", transport_agent_name="watcher")
        rooms = {context.room_id: None}
        bot = SimpleNamespace(
            running=True,
            first_sync_complete=True,
            client=SimpleNamespace(rooms=rooms),
            config=config,
            orchestrator=SimpleNamespace(agent_reply_memberships=AgentReplyMembershipIndex()),
            tool_runtime_support=SimpleNamespace(context_for_identity=lambda _identity, **_owner: stack.context),
        )
        resolver = _LiveScriptRuntimeResolver(context.runtime_paths, lambda _name: bot, lambda _run: None)  # type: ignore[arg-type]
        script_runtime = SimpleNamespace(resolver=resolver, config_provider=lambda: config)
        lifecycle = WorkflowRuntimeLifecycle(engine=stack.engine, script_runtime=script_runtime)  # type: ignore[arg-type]
        run = await stack.start()
        try:
            assert (lifecycle._access(run) is stack.context, resolver.is_authorized(stack.attempt)) == (True, True)

            if lost == "the serving bot's place in the room":
                rooms.clear()
            else:
                with_responder_access(config, "helper", users=["@somebody-else:example.test"])

            assert (lifecycle._access(run), resolver.is_authorized(stack.attempt)) == ("revoked", False)
        finally:
            await stack.engine.close()


_NOT_READY = "The run's agent is not ready in the run's room yet. Try again in a moment."
_NO_TOOLKIT = {"watcher": AgentConfig(display_name="watcher", tools=["counter", "shell"])}


@pytest.mark.asyncio
@pytest.mark.parametrize("path", ["start", "resume"])
@pytest.mark.parametrize(
    ("agents", "synced", "rooms", "answer"),
    [
        (None, False, None, None),
        (None, True, ("!another:example.test",), "The requester no longer has access."),
        (_NO_TOOLKIT, True, None, "The requester no longer has access."),
    ],
    ids=["before_sync", "left_the_room", "toolkit_removed"],
)
async def test_attempt_asked_for_in_the_runs_own_conversation_needs_the_owners_live_access_too(
    stack: WorkflowStack,
    path: str,
    agents: dict[str, AgentConfig] | None,
    synced: bool,
    rooms: tuple[str, ...] | None,
    answer: str | None,
) -> None:
    """The context of a call says who was allowed when it was made: each launch asks the live runtime, as a replay does.

    A start waits while that cannot answer and ends with its refusal; a resume is refused before it changes the run.
    """
    if path == "resume":
        await stack.start(SCRIPT)
        await stack.end_attempt(ScriptRunState.FAILED)
    before = stack.store.get_run(stack.run_id) if path == "resume" else None
    config = stack.context.config.model_copy(update={"agents": agents}) if agents else None
    script_runtime = _script_runtime(stack, config, synced=synced, rooms=rooms)
    await WorkflowRuntimeLifecycle(engine=stack.engine, script_runtime=script_runtime).start()  # type: ignore[arg-type]

    if path == "start":
        run = await stack.start(SCRIPT)
        ends = WorkflowRunState.INTERRUPTED if answer else WorkflowRunState.STARTING
        assert (run.state, run.error, len(stack.scripts.launched)) == (ends, answer, 0)
    else:
        with pytest.raises(WorkflowRunStoreError, match=re.escape(answer or _NOT_READY)):
            await stack.resume(stack.run_id)
        assert (stack.store.get_run(stack.run_id), len(stack.scripts.launched)) == (before, 1)


@pytest.mark.asyncio
async def test_pass_keeps_an_old_report_until_its_job_has_delivered_it(stack: WorkflowStack) -> None:
    """A report that was stored before a long stop is older than the retention, and still the job's to deliver."""
    handle = await _started(stack)
    await nodes_module.finish(stack.engine, stack.attempt, result="the report", error=None)
    set_run(stack.store, stack.run_id, finished_at="2026-01-01T00:00:00Z")
    await stack.restart(kill=True)
    await stack._retire_attempts(RUNTIME_RESTARTED)
    script_runtime = _script_runtime(stack)
    await WorkflowRuntimeLifecycle(engine=stack.engine, script_runtime=script_runtime).start()  # type: ignore[arg-type]

    # The job waits to be continued: the pass ends the run with its report and keeps it.
    await script_runtime.after_reconcile()
    run = stack.store.get_run(stack.run_id)
    assert (run.state, run.result, run.finished_at) == (
        WorkflowRunState.COMPLETED,
        "the report",
        "2026-01-01T00:00:00Z",
    )
    await stack.continue_jobs()
    job = await _ended_job(stack, handle["job_id"])
    assert (job.status, await stack.collect(job)) == ("completed", "the report")

    # The report is saved as the job's end now, so the run is as old as it is.
    await script_runtime.after_reconcile()
    with pytest.raises(WorkflowRunNotFoundError):
        stack.store.get_run(stack.run_id)


@pytest.mark.asyncio
@pytest.mark.usefixtures("enforce_turn_authorization")
@pytest.mark.parametrize("answer", ["ALLOWED", "DENIED"])
async def test_lifecycle_waits_for_room_membership_before_it_judges_the_owners_access(
    stack: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
    answer: str,
) -> None:
    """Membership that is still loading after a start is no denial: the run waits, and the loaded answer decides."""
    decisions = authorization._ReplyAuthorizationDecision
    decision = [decisions.PENDING]
    monkeypatch.setattr(authorization, "_responder_reply_authorization", lambda *_args, **_options: decision[0])
    script_runtime = _script_runtime(stack)
    lifecycle = WorkflowRuntimeLifecycle(engine=stack.engine, script_runtime=script_runtime)  # type: ignore[arg-type]
    await stack.start(SCRIPT)
    await lifecycle.start()
    await _interrupt(stack, RUNTIME_RESTARTED)

    await script_runtime.after_reconcile()
    pending = stack.store.get_run(stack.run_id)
    decision[0] = decisions[answer]
    await script_runtime.after_reconcile()

    run = stack.store.get_run(stack.run_id)
    assert (pending.state, pending.attempt, pending.error) == (WorkflowRunState.STARTING, 1, None)
    assert (run.state, run.attempt, run.error) == (
        (WorkflowRunState.RUNNING, 2, None)
        if answer == "ALLOWED"
        else (WorkflowRunState.INTERRUPTED, 1, "The requester no longer has access.")
    )


@pytest.mark.asyncio
async def test_stored_workflow_settings_apply_to_admit_without_reading_on_authorize(
    stack: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Dashboard-stored workflow settings apply at admit and auto-resume, while authorize returns the context alone."""
    get_runtime_credentials_manager(stack.context.runtime_paths).save_credentials(
        "workflow",
        {"max_tool_calls_per_minute": 42, "max_runtime_hours": 12},
    )
    reads = 0
    real_limits = workflow_limits

    def counted_limits(context: ToolRuntimeContext, agent_name: str) -> WorkflowLimits:
        nonlocal reads
        reads += 1
        return real_limits(context, agent_name)

    monkeypatch.setattr(workflow_runtime, "workflow_limits", counted_limits)
    script_runtime = _script_runtime(stack)
    lifecycle = WorkflowRuntimeLifecycle(engine=stack.engine, script_runtime=script_runtime)  # type: ignore[arg-type]
    await stack.start(SCRIPT)
    await lifecycle.start()
    await _interrupt(stack, RUNTIME_RESTARTED)

    await script_runtime.after_reconcile()

    run = stack.store.get_run(stack.run_id)
    reads_before_authorize = reads
    authorized = stack.engine.authorize(run)
    assert not isinstance(authorized, (tuple, str))
    assert authorized is not None
    assert reads == reads_before_authorize
    admitted = stack.engine.admit(run)
    assert isinstance(admitted, tuple)
    assert (admitted[1].max_tool_calls_per_minute, admitted[1].max_runtime_hours) == (42, 12)
    assert reads == reads_before_authorize + 1
    limits = stack.scripts.limits[-1]
    assert limits is not None
    assert limits.max_tool_calls_per_minute == 42


@pytest.mark.asyncio
async def test_resume_that_was_admitted_and_killed_before_it_took_the_run_takes_it_as_accepted(
    stack: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The accepted request is saved with its job: the edited script and the named call survive the kill."""
    edited = "def main(args):\n    return 'counted again'\n"
    first = await _started(stack)
    await stack.result("@0", "tool", _A)
    await stack.finish_attempt(result="the first report")
    await _ended_job(stack, first["job_id"])
    monkeypatch.setattr(stack.engine, "reopen", lambda *_args, **_options: asyncio.Event().wait())
    resumed = json.loads(
        await stack.call("workflow_write", action="resume", run_id=stack.run_id, source=edited, rerun=["n1"]),
    )

    await stack.restart(kill=True)
    assert await stack.recover() == []
    untouched = stack.store.get_run(stack.run_id)
    await stack.continue_jobs()
    await stack.until(lambda: stack.store.get_run(stack.run_id).attempt == 2)

    run = stack.store.get_run(stack.run_id)
    assert (untouched.state, untouched.attempt, untouched.job_id) == (WorkflowRunState.COMPLETED, 1, first["job_id"])
    assert (run.source, run.job_id) == (edited, resumed["job_id"])
    assert await stack.result("@0", "tool", _A) == "appended"
    await stack.finish_attempt(result="the second report")
    job = await _ended_job(stack, resumed["job_id"])
    assert (await stack.collect(job), stack.counting_tool.lines) == ("the second report", ["a", "a"])


@pytest.mark.asyncio
async def test_accepted_resume_waits_for_the_owners_access_instead_of_failing_its_job(
    stack: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A fresh call is refused while the access cannot be answered; a job that was accepted keeps its request.

    Until the answer comes it takes nothing and marks no call, and then it takes the run as it was accepted.
    """
    first = await _started(stack)
    await stack.result("@0", "tool", _A)
    await stack.finish_attempt(result="the first report")
    await _ended_job(stack, first["job_id"])
    monkeypatch.setattr(stack.engine, "reopen", lambda *_args, **_options: asyncio.Event().wait())
    resumed = json.loads(await stack.call("workflow_write", action="resume", run_id=stack.run_id, rerun=["n1"]))
    await stack.restart(kill=True)
    stack.access = "pending"

    await stack.continue_jobs()
    await asyncio.sleep(0.3)
    waiting = stack.store.get_run(stack.run_id)
    [job] = [job for job in stack.jobs.retained_jobs() if job.job_id == resumed["job_id"]]
    assert (waiting.state, waiting.job_id, job.status) == (WorkflowRunState.COMPLETED, first["job_id"], "running")
    stack.access = None
    await stack.until(lambda: stack.store.get_run(stack.run_id).attempt == 2)

    assert stack.store.get_run(stack.run_id).job_id == resumed["job_id"]
    assert await stack.result("@0", "tool", _A) == "appended"
    await stack.finish_attempt(result="the second report")
    job = await _ended_job(stack, resumed["job_id"])
    assert (await stack.collect(job), stack.counting_tool.lines) == ("the second report", ["a", "a"])


@pytest.mark.asyncio
async def test_live_fault_script_counts_the_follow_ups_of_one_job(stack: WorkflowStack, tmp_path: Path) -> None:
    """`tests/workflow_live` reads deliveries from the journal by the ID the runtime gives a job's follow-up."""
    handle = await _started(stack)
    await stack.finish_attempt(result="report")
    await wait_for_status(stack.jobs, handle["job_id"], "completed")
    [first] = await stack.follow_ups()
    slot = tmp_path / "slot"
    (slot / "storage" / "tracking").mkdir(parents=True)
    with contextlib.closing(sqlite3.connect(slot / "storage" / "tracking" / "event_journal.db")) as journal:
        journal.execute("CREATE TABLE journal_events (principal_id TEXT, event_id TEXT)")
        other = "job-follow-up:0123456789abcdef:0123456789abcdef:1"
        journal.executemany("INSERT INTO journal_events VALUES ('helper', ?)", [(first,), (other,)])
        journal.commit()
    deployment = kill_after_write.Deployment(50, {}, slot)

    assert first.startswith("job-follow-up:")
    assert (deployment.deliveries(handle["job_id"]), deployment.deliveries("another-job")) == (1, 0)


def _seed_live_fault_journal(tmp_path: Path, case: str, run_id: str, job: dict[str, Any]) -> None:
    """Write the initial reply and workflow job using the live journal's schema."""
    principal = "helper@@other:test" if case == "other-login" else "helper@@helper:test"
    pending = case in {"open", "exited"}
    trace = ToolTraceEntry("tool_call_completed", "workflow_write", result_preview=run_id)
    answer = Segment("answer", "Started" if case == "trace" else f"Started `{run_id}`", "span", (trace,))
    shown = encode_presentation(Presentation(segments=(answer,)))
    tracking = tmp_path / "storage" / "tracking"
    tracking.mkdir(parents=True)
    with sqlite_plan_database(tracking / "event_journal.db") as journal, journal:
        journal.execute(
            """INSERT INTO journal_events (principal_id, event_id, room_id, thread_id, kind, sender,
               origin_server_ts, source_json, membership_epoch, state)
               VALUES (?, '$start', '!room:test', '$start', 'message', '@tester:test', 1, '{}', 1, ?)""",
            (principal, "pending" if pending else "settled"),
        )
        journal.execute(
            "INSERT INTO reply_spans VALUES (?, 'span', 'reply', 'turn', '$start', NULL, 'gen', 0, NULL, ?, 1)",
            (principal, None if pending else "completed"),
        )
        journal.execute(
            "INSERT INTO reply_span_sources VALUES (?, 'span', '$start', ?, 0)",
            (principal, "discovery" if case == "discovery" else "pending"),
        )
        journal.execute(
            """INSERT INTO reply_messages (principal_id, reply_id, entity_name, room_id, thread_id, membership_epoch,
               event_id, state, current_span_id, last_span_id, presentation_json, possibly_shown_json, confirmed_seq,
               revision, placeholder_only, reply_sequence, created_at_ns, updated_at_ns)
               VALUES (?, 'reply', 'helper', '!room:test', '$start', 1, '$answer', ?, ?, 'span', ?, ?, ?, 2, ?, 2, 1, 2)""",
            (
                principal,
                "active" if pending else "completed",
                "span" if pending else None,
                shown,
                shown,
                1 if case == "unacked" else 2,
                case == "placeholder",
            ),
        )
        journal.execute("INSERT INTO tool_jobs (job_id, job_json) VALUES ('exact-job', ?)", (json.dumps(job),))


@pytest.mark.parametrize("barrier", ["before-receipt", "after-receipt"])
@pytest.mark.parametrize(
    "case",
    [
        "open",
        "other-login",
        "discovery",
        "unacked",
        "placeholder",
        "trace",
        "wrong-job",
        "consumed",
        "ready",
        "no-job",
        "no-login",
        "exited",
        "stop-failed",
    ],
)
def test_live_fault_script_kills_only_after_the_exact_initial_reply(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    barrier: str,
    case: str,
) -> None:
    """A reached barrier isn't enough: only the confirmed handle answer to this Helper source permits the kill."""
    run_id = "wf-0123456789abcdef0123456789abcdef"
    consumed = case in {"consumed", "stop-failed"}
    job = {
        "job_id": "exact-job",
        "kind": "workflow",
        "source_event_id": "$other" if case == "wrong-job" else "$start",
        "status": "failed" if consumed else "running",
        "consumed": consumed,
        "adapter": {"workflow": run_id, **({"acknowledged_by_run": "reply-run"} if consumed else {})},
    }
    _seed_live_fault_journal(tmp_path, case, run_id, job)

    deployment = kill_after_write.Deployment(50, {}, tmp_path)
    agents = {} if case == "no-login" else {"helper": "@helper:test"}
    (tmp_path / "state.json").write_text(json.dumps({"agents": agents}))
    backend = Mock(pid=123, running=case != "exited", **{"kill.side_effect": InterruptedError("reached SIGKILL")})
    if case == "stop-failed":
        backend.stop.side_effect = [None, kill_after_write.LiveError("the backend's graceful exit timed out")]
    barrier_name = "before_receipt" if barrier == "before-receipt" else "before_settle"

    def start(_deployment: object, _source: str, token: str, _dev: Path | None) -> str:
        (tmp_path / f"faults_{token}" / f"{barrier_name}.reached").touch()
        return "$start"

    monkeypatch.setattr(kill_after_write.Deployment, "find", lambda _slot: deployment)
    monkeypatch.setattr(deployment, "backend", lambda: backend)
    monkeypatch.setattr(deployment, "give_workflow_toolkit", Mock())
    run = {"run_id": run_id, "job_id": None if case == "no-job" else "exact-job"}
    monkeypatch.setattr(deployment, "run", lambda _token: (run, []))
    monkeypatch.setattr(kill_after_write, "start_run", start)
    monkeypatch.setattr(kill_after_write.sys, "argv", ["kill_after_write", "--barrier", barrier, "--send", "api"])
    clock = count(step=20)
    monkeypatch.setattr(kill_after_write, "time", SimpleNamespace(monotonic=lambda: next(clock), sleep=Mock()))

    if case == "ready":
        with pytest.raises(InterruptedError, match="reached SIGKILL"):
            kill_after_write.main()
        backend.stop.assert_called_once()
        return

    with pytest.raises(kill_after_write.LiveError, match="initial Helper reply") as caught:
        kill_after_write.main()
    assert backend.stop.call_count == (1 if case == "exited" else 2)
    backend.start.assert_called_once()
    backend.kill.assert_not_called()
    assert not (next(tmp_path.glob("faults_*")) / f"{barrier_name}.release").exists()
    stderr = capsys.readouterr().err
    assert "tear down slot 50 before reuse" in stderr
    diagnostic = str(caught.value)
    assert barrier_name in diagnostic
    assert "$start" in diagnostic
    if case in {"no-job", "no-login"}:
        assert "missing workflow job or Helper login" in diagnostic
    else:
        assert all(part in diagnostic for part in ("within 120 s", run_id, f"job=exact-job status={job['status']}"))
    if consumed:
        assert "acknowledged_by_run=reply-run" in diagnostic
    if case == "stop-failed":
        assert "the backend's graceful exit timed out" in stderr


def test_live_fault_script_stops_backend_after_startup_timeout(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The fault backend can be running even if its API health check times out."""
    deployment = kill_after_write.Deployment(50, {}, tmp_path)
    error = kill_after_write.LiveError("the backend's API did not happen within 240 s")
    backend = Mock(spec=kill_after_write.Backend, running=True)
    backend.start.side_effect = error
    start_run = Mock()
    monkeypatch.setattr(kill_after_write.Deployment, "find", lambda _slot: deployment)
    monkeypatch.setattr(deployment, "backend", lambda: backend)
    monkeypatch.setattr(deployment, "give_workflow_toolkit", Mock())
    monkeypatch.setattr(kill_after_write, "start_run", start_run)
    monkeypatch.setattr(
        kill_after_write.sys,
        "argv",
        ["kill_after_write", "--barrier", "before-receipt", "--send", "api"],
    )

    with pytest.raises(kill_after_write.LiveError, match="the backend's API did not happen within 240 s") as caught:
        kill_after_write.main()

    assert caught.value is error
    assert [entry[0] for entry in backend.mock_calls] == ["stop", "start", "stop"]
    start_run.assert_not_called()
    assert not list(next(tmp_path.glob("faults_*")).iterdir())
    assert "tear down slot 50 before reuse" in capsys.readouterr().err


def test_live_fault_script_finds_a_slot_that_only_the_agent_stack_started(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The Docker-worker stack has no `just live` state: the stack's own `state.json` names the same account."""
    state = {
        "homeserver": "http://127.0.0.1:28141",
        "tester": {"userId": "@tester:matrix.localhost", "username": "tester", "accessToken": "placeholder"},
        "rooms": {"lobby": "!lobby:matrix.localhost", "space": "!space:matrix.localhost"},
    }
    (tmp_path / "slot-41").mkdir()
    (tmp_path / "slot-41" / "state.json").write_text(json.dumps(state))
    monkeypatch.setattr(kill_after_write, "_SLOTS", tmp_path / "no-live-slots")
    monkeypatch.setattr(kill_after_write, "_STACKS", tmp_path)

    deployment = kill_after_write.Deployment.find(41)

    assert (deployment.directory, deployment.live["lobby"]["roomId"]) == (
        tmp_path / "slot-41",
        "!lobby:matrix.localhost",
    )
    assert (deployment.live["homeserver"], deployment.live["userId"]) == (
        state["homeserver"],
        "@tester:matrix.localhost",
    )
    with pytest.raises(kill_after_write.LiveError, match="no ready live deployment on slot 42"):
        kill_after_write.Deployment.find(42)
