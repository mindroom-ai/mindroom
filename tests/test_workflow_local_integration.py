"""Tests for a workflow attempt as a real child process that talks to the real gateway routes.

Level: local integration (`LocalWorkflowStack`): the real script manager in local mode, the shell supervisor, the
shim and the SDK in the child, the broker and the engine, served over a real listener.
"""

from __future__ import annotations

import asyncio
import json
from contextlib import asynccontextmanager
from functools import partial
from typing import TYPE_CHECKING

import pytest
import pytest_asyncio

from mindroom.api.listener import serve_listener
from mindroom.api.script_gateway import bind_script_tool_broker
from mindroom.api.script_gateway import router as script_router
from mindroom.api.workflow_gateway import bind_workflow_engine
from mindroom.orchestration import tool_job_runtime as coordinator_module
from mindroom.script_runs import manager as manager_module
from mindroom.script_runs.launch_contract import FRESH_ATTEMPT_FILE_NAME, WORKFLOW_INITIAL_CONTINUATION
from mindroom.script_runs.manager import ScriptRunManager, ScriptRunManagerError
from mindroom.script_runs.models import TERMINAL_SCRIPT_RUN_STATES, ScriptRunState
from mindroom.script_runs.reasons import MAX_RUNTIME_EXCEEDED, RUNTIME_RESTARTED
from mindroom.script_runs.supervised import launch_supervised_script
from mindroom.script_runs.worker_client import ScriptWorkerClient
from mindroom.shell.supervisor import background_script_supervision_supported
from mindroom.workflow_runs import nodes
from mindroom.workflow_runs.engine import WorkflowEngine
from mindroom.workflow_runs.graph import graph_rows
from mindroom.workflow_runs.models import WorkflowNodeState, WorkflowRunState
from mindroom.workflow_runs.store import SupersededAttemptError
from tests.support.common import SETTLE_TIMEOUT_SECONDS
from tests.support.turn_inputs import bound_worker_launch_config
from tests.tool_job_helpers import wait_for_status
from tests.workflow_helpers import WorkflowStack, set_run, workflow_stack

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Callable
    from pathlib import Path

    from fastapi import FastAPI

    from mindroom.config.database import ResolvedStoreDatabase
    from mindroom.event_journal.store import EventJournalStore
    from mindroom.script_runs.models import ScriptRunRecord
    from mindroom.script_runs.supervised import ScriptSnapshot
    from mindroom.tool_jobs.runtime import BackgroundJob

pytestmark = pytest.mark.skipif(
    not background_script_supervision_supported(),
    reason="Local workflow runs require process supervision.",
)

_SCRIPT = """\
from mindroom.workflow import log, shell, tool


def main(args):
    log("hi")
    appended = tool("counter", "append", line=args["line"])
    return {"n": args["n"] + 1, "code": shell("exit 3").exit_code, "appended": appended}
"""


_FAN_OUT = """\
from mindroom.workflow import PartialFailure, foreach, parallel, tool


def write(line):
    if line == "bad":
        return tool("counter", "fail")
    return tool("counter", "append", line=line)


def main(args):
    try:
        written = foreach(args["lines"], write)
    except PartialFailure as failure:
        written = {"ok": failure.ok, "failed": sorted(failure.errors), "said": str(failure)}
    both = parallel([lambda: tool("counter", "append", line="x"), lambda: tool("counter", "append", line="y")])
    return {"written": written, "both": both}
"""


class LocalWorkflowStack(WorkflowStack):
    """The engine harness with the real script manager: an attempt is a real child process of this test."""

    # Publish only URLs from a still-bound listener, never from a port probe.
    gateway_url = ""
    served: FastAPI | None = None
    """The app the listener serves; a restarted primary answers on the same port with its own engine."""

    def _open(self) -> None:
        super()._open()
        self.scripts = ScriptRunManager(  # type: ignore[assignment]
            store=self.script_store,
            broker=self.broker,
            worker_client=ScriptWorkerClient(),
            worker_backend=None,
            gateway_url=self.gateway_url,
            cancellation_grace_seconds=0.2,
            cancellation_poll_interval_seconds=0.02,
        )
        self.engine = WorkflowEngine(self.store, self.scripts, self.broker, runtime_paths=self.context.runtime_paths)
        self.engine.owner_access = self._owner_access
        self.engine.owner_limits = self._owner_limits
        self.context.orchestrator.workflow_engine = self.engine  # type: ignore[union-attr]
        if self.served is not None:
            bind_workflow_engine(self.served, self.engine)


@pytest_asyncio.fixture
async def local_stack(tmp_path: Path) -> AsyncIterator[LocalWorkflowStack]:
    """Serve the local worker on a real port and SQLite."""
    async with _serve_stack(tmp_path) as stack:
        yield stack


@pytest_asyncio.fixture
async def parity_stack(
    tmp_path: Path,
    workflow_database: ResolvedStoreDatabase,
    request: pytest.FixtureRequest,
) -> AsyncIterator[LocalWorkflowStack]:
    """Serve the local worker through the exact same gateway on both databases."""
    async with _serve_stack(tmp_path, workflow_database, extra_tools=getattr(request, "param", ())) as stack:
        yield stack


@asynccontextmanager
async def _serve_stack(
    tmp_path: Path,
    database: ResolvedStoreDatabase | None = None,
    *,
    extra_tools: tuple[str, ...] = (),
    job_journal: Callable[[], EventJournalStore] | None = None,
) -> AsyncIterator[LocalWorkflowStack]:
    with (
        workflow_stack(
            tmp_path,
            stack_type=LocalWorkflowStack,
            database=database,
            job_journal=job_journal,
            extra_tools=("workflow", *extra_tools),
            process_env={"MINDROOM_SANDBOX_EXECUTION_MODE": "local"},
        ) as stack,
        bound_worker_launch_config(stack.context.config),
    ):
        assert isinstance(stack, LocalWorkflowStack)
        stack.served = stack.app()
        stack.served.include_router(script_router)
        bind_script_tool_broker(stack.served, stack.broker)
        stack.continues = coordinator_module._continues
        await stack.open_jobs()
        async with serve_listener(
            stack.served,
            name="workflow_test_gateway",
            host="127.0.0.1",
            port=0,
            log_level="WARNING",
            ws="none",
            access_log=False,
        ) as port:
            stack.gateway_url = stack.scripts.gateway_url = f"http://127.0.0.1:{port}/api/script-gateway"
            try:
                yield stack
            finally:
                try:
                    for run in stack.store.list_runs(include_finished=False):
                        await stack.engine.cancel(run.run_id, reason="The test ended.")
                finally:
                    await stack.close()


@pytest.fixture
def fresh_markers(monkeypatch: pytest.MonkeyPatch) -> list[bool]:
    """Observe launch snapshots before their processes can exit and have them cleaned up."""
    markers: list[bool] = []

    async def record(*args: object, snapshot: ScriptSnapshot, **kwargs: object) -> str | None:
        markers.append(snapshot.source.with_name(FRESH_ATTEMPT_FILE_NAME).is_file())
        return await launch_supervised_script(*args, snapshot=snapshot, **kwargs)

    monkeypatch.setattr(manager_module, "launch_supervised_script", record)
    return markers


@pytest.mark.asyncio
async def test_real_local_script_returns_its_report(local_stack: LocalWorkflowStack) -> None:
    """A real script reads its arguments, logs, calls a tool and the shell, and its return value is the run's result."""
    run = await local_stack.start(_SCRIPT, args={"n": 1, "line": "a"})

    done = await local_stack.engine.wait(run.run_id)

    assert done.error is None
    assert (done.state, done.result) == (WorkflowRunState.COMPLETED, {"n": 2, "code": 3, "appended": "appended"})
    assert local_stack.counting_tool.lines == ["a"]
    assert local_stack.store.log(run.run_id) == ["hi"]
    _, nodes = local_stack.status(run.run_id)
    assert [(node.label, node.state) for node in nodes] == [
        ("counter.append", WorkflowNodeState.COMPLETED),
        ("Shell · exit", WorkflowNodeState.COMPLETED),
    ]


@pytest.mark.asyncio
async def test_nested_fanout_graph_preserves_branch_labels_and_order(local_stack: LocalWorkflowStack) -> None:
    """The real SDK and gateway persist labels and order through three nested fan-outs."""
    run = await local_stack.start("""\
from mindroom.workflow import foreach, parallel, shell


def _collect_samples():
    return foreach(
        ["First", {"title": "Second"}],
        lambda _: shell("printf sample").ok,
        item_label=lambda item: item if isinstance(item, str) else item["title"],
    )


def main(args):
    return foreach(["West", "East"], lambda _: parallel([
        _collect_samples, lambda: shell("printf sample", name="Tail check").ok,
    ]), name="Sample collection", item_label=str)
""")
    done = await local_stack.engine.wait(run.run_id)
    assert (done.state, done.result) == (WorkflowRunState.COMPLETED, [[[True, True], True]] * 2)
    graph = graph_rows(local_stack.store.nodes(run.run_id, light=True), {}, (), ())
    (root,) = [row for row in graph.groups if "parent" not in row]
    assert (root["label"], root["order"], root["branches"]) == ("Sample collection", [0, 0], 2)
    for branch, item in enumerate(("West", "East")):
        (middle,) = [row for row in graph.groups if row.get("parent") == root["id"] and row["label"] == item]
        (inner,) = [row for row in graph.groups if row.get("parent") == middle["id"]]
        assert (middle["order"], middle["branches"]) == ([branch, 0], 2)
        assert (inner["label"], inner["order"], inner["branches"]) == ("collect samples", [0, 0], 2)
        assert sorted((row["order"], row["label"]) for row in graph.nodes if row["group"] == inner["id"]) == [
            ([0, 0], "First · shell"),
            ([1, 0], "Second · shell"),
        ]
        assert [(row["order"], row["label"]) for row in graph.nodes if row["group"] == middle["id"]] == [
            ([1, 0], "Tail check"),
        ]


@pytest.mark.asyncio
async def test_foreach_inputs_do_not_become_persisted_labels(local_stack: LocalWorkflowStack) -> None:
    """A real workflow keeps raw items out of its stored display labels by default."""
    run = await local_stack.start(
        """\
from mindroom.workflow import foreach, shell

def main(args):
    return foreach(args["items"], lambda _: shell("printf sample").ok)
""",
        args={"items": ["(202) 555-0147", "604231", "4111 1111 1111 1111"]},
    )
    done = await local_stack.engine.wait(run.run_id)
    assert (done.state, done.result) == (WorkflowRunState.COMPLETED, [True] * 3)
    graph = graph_rows(local_stack.store.nodes(run.run_id, light=True), {}, (), ())
    assert "label" not in graph.groups[0]
    assert [row["label"] for row in graph.nodes] == ["Shell · printf"] * 3


@pytest.mark.asyncio
async def test_plain_script_uses_the_shared_sdk_without_workflow_nodes(local_stack: LocalWorkflowStack) -> None:
    """The shim runs a script with structured shell results, while its legacy client still returns text."""
    source = """\
from mindroom.script_sdk import MindRoomTools
from mindroom.workflow import PartialFailure, foreach, parallel, shell, tool

def fail():
    raise ValueError("one branch failed")

assert isinstance(MindRoomTools().call("shell", "run_shell_command", args="echo legacy"), str)
status = shell("echo shared; exit 3")
assert not status.ok and status.exit_code == 3 and "shared" in status.output, status
assert foreach(["left", "right"], str.upper, max_concurrent=1) == ["LEFT", "RIGHT"]
try:
    parallel([lambda: tool("shell", "run_shell_command", args="exit 0"), fail], max_concurrent=1)
except PartialFailure as exc:
    assert exc.results[0]["exit_code"] == 0 and isinstance(exc.errors[1], ValueError), exc
else:
    raise AssertionError("Failed branches should raise PartialFailure")
"""
    context = local_stack.context
    manager = local_stack.scripts
    assert isinstance(manager, ScriptRunManager)
    run = await manager.run(context, source=source)
    try:
        async with asyncio.timeout(SETTLE_TIMEOUT_SECONDS):
            while True:
                status = await manager.status(context, run_id=run.run_id)
                if status.run.state in TERMINAL_SCRIPT_RUN_STATES:
                    break
                await asyncio.sleep(0.01)
        assert status.run.state == ScriptRunState.EXITED, status.output
        assert local_stack.store.list_runs() == []
    finally:
        if local_stack.script_store.get_run(run.run_id).accepts_calls:
            await manager.cancel(context, run_id=run.run_id)


@pytest.mark.asyncio
async def test_real_script_fans_out_in_parallel_and_a_resume_runs_only_what_it_names_and_what_follows(
    local_stack: LocalWorkflowStack,
    fresh_markers: list[bool],
) -> None:
    """A real `foreach` and `parallel`: every item's call is saved in its own lane, and the named one alone runs again."""
    lines = ["a", "bad", "b", "c"]
    run = await local_stack.start(_FAN_OUT, args={"lines": lines})

    done = await local_stack.engine.wait(run.run_id)

    assert done.error is None
    assert done.result == {
        "written": {
            "ok": ["appended"] * 3,
            "failed": [1],
            "said": done.result["written"]["said"],
        },
        "both": ["appended", "appended"],
    }
    # The tool raised after it was invoked, so its call may have had its effect.
    said = "1 of 4 calls failed: [1] ToolError(indeterminate): The counter failed."
    assert done.result["written"]["said"].startswith(said)
    assert sorted(local_stack.counting_tool.lines) == ["a", "b", "c", "x", "y"]
    _, nodes = local_stack.status(run.run_id)
    foreach_group, parallel_group = [node for node in nodes if node.kind == "group"]
    assert (foreach_group.key, len(foreach_group.members or ()), parallel_group.key) == ("@0", 4, "@1")
    assert parallel_group.members == ("/1:p0", "/1:p1")

    # A bare resume runs nothing again: the finished calls are reused, and the one that may have run is not repeated.
    await local_stack.resume(run.run_id)
    assert (await local_stack.engine.wait(run.run_id)).result == done.result
    assert sorted(local_stack.counting_tool.lines) == ["a", "b", "c", "x", "y"]
    [failed] = [node for node in local_stack.status(run.run_id)[1] if node.state is WorkflowNodeState.INDETERMINATE]

    await local_stack.resume(run.run_id, rerun=[f"n{failed.seq}"])
    again = await local_stack.engine.wait(run.run_id)

    # The three finished items are reused. The named one ran again, so what follows the fan-out did too.
    assert again.result["written"]["failed"] == [1]
    assert sorted(local_stack.counting_tool.lines) == ["a", "b", "c", "x", "x", "y", "y"]
    _, nodes = local_stack.status(run.run_id)
    assert sorted(node.generation for node in nodes if node.kind == "tool") == [1, 1, 1, 2, 2, 2]
    assert fresh_markers == [True, False, False]  # Manual resume clears the script run ID, not the attempt number.


@pytest.mark.asyncio
async def test_real_local_script_that_raises_fails_the_run_with_its_traceback(local_stack: LocalWorkflowStack) -> None:
    """The traceback the SDK posts is the run's error, with the user's own line in it."""
    run = await local_stack.start("def main(args):\n    raise ValueError('no tide table')\n")

    done = await local_stack.engine.wait(run.run_id)

    assert done.state is WorkflowRunState.FAILED
    assert done.error is not None
    assert "ValueError: no tide table" in done.error
    assert "line 2, in main" in done.error


_WRITE_ONCE = """\
from mindroom.workflow import tool


def main(args):
    return {"appended": tool("counter", "append", line="a")}
"""


async def _start_job(stack: LocalWorkflowStack, source: str, **arguments: object) -> dict[str, str]:
    """Start a run as its job, as an agent's `workflow(action="start", ...)` call does, and return the handle."""
    handle = json.loads(await stack.call("workflow_write", action="start", source=source, **arguments))
    stack.run_id = handle["run_id"]
    return handle


async def _amend(stack: LocalWorkflowStack, run_id: str, *, source: str, reason: str) -> dict[str, str]:
    return json.loads(await stack.call("workflow_write", action="amend", run_id=run_id, source=source, reason=reason))


async def _ended_job(stack: LocalWorkflowStack, job_id: str) -> BackgroundJob:
    async with asyncio.timeout(SETTLE_TIMEOUT_SECONDS):
        return (await stack.jobs.wait(job_id, owner=stack.context.execution_identity, depth=0)).job


async def _kill_at(
    stack: LocalWorkflowStack,
    tmp_path: Path,
    barrier: str,
    monkeypatch: pytest.MonkeyPatch,
    *,
    source: str = _WRITE_ONCE,
) -> tuple[dict[str, str], str]:
    """Run the one-write script, kill the primary while the write stands at *barrier*, and start a new primary.

    Returns the job's handle and the first attempt. The new primary runs without barriers, as
    `tests/workflow_live/kill_after_write.py` restarts the backend.
    """
    faults = tmp_path / "faults"
    faults.mkdir()
    if barrier == "before_settle":
        (faults / "before_receipt.release").touch()
    monkeypatch.setenv("MINDROOM_WORKFLOW_FAULT_DIR", str(faults))
    handle = await _start_job(stack, source)
    # The barrier's own mark, never the counter file: the write is certain to have happened when it shows.
    await stack.until((faults / f"{barrier}.reached").exists)
    first = stack.attempt.run_id
    await stack.restart(kill=True)
    monkeypatch.delenv("MINDROOM_WORKFLOW_FAULT_DIR")
    return handle, first


@pytest.mark.asyncio
async def test_real_run_killed_after_the_receipt_resumes_writes_once_and_reports_once(
    local_stack: LocalWorkflowStack,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    fresh_markers: list[bool],
) -> None:
    """The acceptance test with a real script process, receipt saved: one write, the node reused, one report."""
    handle, first = await _kill_at(local_stack, tmp_path, "before_settle", monkeypatch)

    await local_stack.next_primary()
    await wait_for_status(local_stack.jobs, handle["job_id"], "completed")
    [job] = local_stack.jobs.retained_jobs()

    run, [node] = local_stack.status(local_stack.run_id)
    attempt = local_stack.script_store.get_run(first)
    assert (attempt.state, attempt.cancellation_reason) == (ScriptRunState.INTERRUPTED, RUNTIME_RESTARTED)
    assert local_stack.counting_tool.lines == ["a"]
    assert (node.state, node.generation, node.attempt) == (WorkflowNodeState.COMPLETED, 1, 2)
    assert (run.state, run.result, run.attempt) == (WorkflowRunState.COMPLETED, {"appended": "appended"}, 2)
    assert (job.status, json.loads(str(await local_stack.collect(job)))) == ("completed", {"appended": "appended"})
    # One job, and one follow-up that delivers it, however often the pass that admits follow-ups runs.
    [follow_up] = await local_stack.follow_ups()
    assert (job.job_id, await local_stack.follow_ups()) == (handle["job_id"], [follow_up])
    assert len(local_stack.script_store.list_runs()) == 2
    assert fresh_markers == [True, False]


@pytest.mark.asyncio
async def test_real_run_killed_before_the_receipt_is_indeterminate_and_writes_once(
    local_stack: LocalWorkflowStack,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The acceptance test with a real script process, no receipt: the write is not made again and no report comes.

    The script does not catch the error, so the run fails with it, and a resume that names the call runs it again.
    """
    handle, _ = await _kill_at(local_stack, tmp_path, "before_receipt", monkeypatch)

    await local_stack.next_primary()
    await wait_for_status(local_stack.jobs, handle["job_id"], "failed")
    [job] = local_stack.jobs.retained_jobs()

    run, [node] = local_stack.status(local_stack.run_id)
    assert local_stack.counting_tool.lines == ["a"]
    assert (node.state, node.generation) == (WorkflowNodeState.INDETERMINATE, 1)
    # The second attempt ran and failed at the call: the failure is delivered once, and no report is.
    assert (run.state, run.result, run.attempt, job.status) == (WorkflowRunState.FAILED, None, 2, "failed")
    assert len(await local_stack.follow_ups()) == 1
    assert await local_stack.collect(job) == run.error
    assert run.error is not None
    assert (
        f'ToolError: This call may already have run (attempt 1). Check its effect; to run it again call workflow_write(action="resume", run_id=..., rerun=["n{node.seq}"]).'
        in run.error
    )

    resumed = json.loads(
        await local_stack.call("workflow_write", action="resume", run_id=run.run_id, rerun=[f"n{node.seq}"]),
    )
    again = await _ended_job(local_stack, resumed["job_id"])

    assert (again.status, local_stack.counting_tool.lines) == ("completed", ["a", "a"])


_SLEEP_ONCE = """\
import pathlib
import time

from mindroom.workflow import tool


def main(args):
    tool("counter", "append", line="a")
    marker = pathlib.Path(args["marker"])
    if not marker.exists():
        marker.write_text("slept")
        time.sleep(600)
    return "done"
"""


@pytest.mark.asyncio
async def test_the_plain_script_controls_neither_list_nor_stop_a_workflow_attempt(
    local_stack: LocalWorkflowStack,
    tmp_path: Path,
) -> None:
    """`script_read` and `script_write(action="cancel")` are for plain scripts: an attempt answers to its run alone."""
    marker = tmp_path / "slept"
    run = await local_stack.start(_SLEEP_ONCE, args={"marker": str(marker)})
    await local_stack.until(marker.exists)
    attempt, context = local_stack.attempt.run_id, local_stack.context
    not_found = f"Background script '{attempt}' was not found."

    assert await local_stack.scripts.list(context) == []
    with pytest.raises(ScriptRunManagerError, match=not_found):
        await local_stack.scripts.status(context, run_id=attempt)
    with pytest.raises(ScriptRunManagerError, match=not_found):
        await local_stack.scripts.cancel(context, run_id=attempt)
    assert local_stack.attempt.cancel_requested_at is None
    assert local_stack.store.get_run(run.run_id).state is WorkflowRunState.RUNNING


@pytest.mark.asyncio
async def test_attempt_that_hits_its_process_limit_is_resumed_while_working_time_is_left(
    local_stack: LocalWorkflowStack,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The process limit of an attempt ends that process only: the run goes on, with the working time it had left."""
    month = manager_module._WORKFLOW_ATTEMPT_SECONDS
    monkeypatch.setattr(manager_module, "_WORKFLOW_ATTEMPT_SECONDS", 1)
    marker = tmp_path / "slept"
    handle = await _start_job(local_stack, _SLEEP_ONCE, args={"marker": str(marker)})
    await local_stack.until(marker.exists)
    first = local_stack.attempt.run_id
    await asyncio.to_thread(partial(set_run, local_stack.store, local_stack.run_id, runtime_seconds_left=1000.0))
    await asyncio.sleep(1)
    monkeypatch.setattr(manager_module, "_WORKFLOW_ATTEMPT_SECONDS", month)

    ended = await local_stack.scripts.reconcile_durable(run_id=first)
    assert (ended.state, ended.cancellation_reason) == (ScriptRunState.INTERRUPTED, MAX_RUNTIME_EXCEEDED)
    # The pass records the attempt's end, and the run's job starts the next one.
    assert await local_stack.maintain() == []
    job = await _ended_job(local_stack, handle["job_id"])

    run = local_stack.store.get_run(local_stack.run_id)
    assert (job.status, run.state, run.result, run.attempt) == ("completed", WorkflowRunState.COMPLETED, "done", 2)
    assert local_stack.counting_tool.lines == ["a"]
    assert run.runtime_seconds_left is not None
    assert 0 < run.runtime_seconds_left <= 1000


@pytest.mark.asyncio
@pytest.mark.parametrize("variant", ["original", "accepted", "error"])
async def test_report_during_orderly_drain_survives_restart(  # noqa: PLR0915 - ordered worker, drain and restart checkpoints
    local_stack: LocalWorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
    variant: str,
) -> None:
    """Drain before the worker's report, and do not start a new attempt or offer another edit."""
    reached, release, finishing, drain = (asyncio.Event() for _ in range(4))
    reported: asyncio.Future[None] = asyncio.get_running_loop().create_future()
    finish = nodes.finish

    local_stack.counting_tool.before_effect = reached.set
    local_stack.counting_tool.after_effect = release.wait

    async def held_finish(
        engine: WorkflowEngine,
        attempt: ScriptRunRecord,
        *,
        result: object,
        error: str | None,
        continuation: str | None = None,
        skipped_group: str | None = None,
    ) -> None:
        finishing.set()
        await drain.wait()
        try:
            await finish(
                engine,
                attempt,
                result=result,
                error=error,
                continuation=continuation,
                skipped_group=skipped_group,
            )
        except Exception as exc:
            if not reported.done():
                reported.set_exception(exc)
            raise
        if not reported.done():
            reported.set_result(None)

    monkeypatch.setattr(nodes, "finish", held_finish)
    tail = {
        "original": 'return "original"',
        "accepted": 'tool("counter", "append", line="old review")\n    return "original"',
        "error": 'raise ValueError("worker failure")',
    }[variant]
    source = f"""\
from mindroom.workflow import tool

def main(args):
    tool("counter", "append", line="test", cached=False)
    {tail}
"""
    handle = await _start_job(local_stack, source)
    run_id = handle["run_id"]
    try:
        await local_stack.until(reached.is_set)
        if variant == "accepted":
            source = source.replace('line="old review"', 'line="review", cached=False').replace(
                '"original"',
                '"amended"',
            )
            await local_stack.call(
                "workflow_write",
                action="amend",
                run_id=run_id,
                source=source,
                reason="Insert Review",
            )
        release.set()
        await local_stack.until(finishing.is_set)
        before = local_stack.store.get_run(run_id)
        assert (before.revision is not None) == (variant == "accepted")
        queued = json.loads(
            await local_stack.call(
                "workflow_write",
                action="amend",
                run_id=run_id,
                source=source + "\n# Next edit.\n",
                reason="Next edit",
            ),
        )
        local_stack.engine.begin_shutdown()
        if variant == "accepted":
            with pytest.raises(SupersededAttemptError):
                await finish(
                    local_stack.engine,
                    local_stack.attempt,
                    result="stale",
                    error=None,
                    continuation=WORKFLOW_INITIAL_CONTINUATION,
                )
        drain.set()
        async with asyncio.timeout(SETTLE_TIMEOUT_SECONDS):
            await reported
    finally:
        release.set()
        drain.set()
    assert local_stack.store.get_run(run_id).finished_at is not None
    await local_stack.restart()
    await local_stack.next_primary()
    done = local_stack.store.get_run(run_id)
    assert (done.attempt, done.script_run_id, done.job_id, done.revision) == (
        1,
        before.script_run_id,
        handle["job_id"],
        before.revision,
    )
    assert local_stack.counting_tool.lines == (["test", "review"] if variant == "accepted" else ["test"])
    assert done.state is (WorkflowRunState.FAILED if variant == "error" else WorkflowRunState.COMPLETED)
    assert done.result == ("amended" if variant == "accepted" else None if variant == "error" else "original")
    latest, *_ = local_stack.store.amendments(run_id)
    assert (latest.id, latest.status) == (queued["id"], "overtaken")
