"""Durable timers and targeted node long polls, against the real workflow store and gateway."""

from __future__ import annotations

import asyncio
from collections import Counter
from datetime import UTC, datetime, timedelta, tzinfo
from typing import TYPE_CHECKING, Self

import pytest
import pytest_asyncio

from mindroom import workflow
from mindroom.script_runs.launch_contract import ENTRY_ENV, RUN_ID_ENV
from mindroom.workflow_runs import engine as engine_module
from mindroom.workflow_runs import nodes
from mindroom.workflow_runs.models import WorkflowNodeState, WorkflowRunState
from mindroom.workflow_runs.store import SupersededAttemptError
from tests.workflow_helpers import FakeWorkflowGateway, WorkflowStack, sdk_env, tool_args, workflow_stack

if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from pathlib import Path

    from mindroom.workflow_runs.models import WorkflowNode


@pytest_asyncio.fixture
async def stack(tmp_path: Path) -> AsyncIterator[WorkflowStack]:
    """One started run with a working-time budget and one execution slot."""
    with workflow_stack(tmp_path) as stack:
        await stack.start(runtime_seconds_left=900.0, max_concurrent=1)
        yield stack
        await stack.engine.close()


def _saved(stack: WorkflowStack, key: str = "@0") -> WorkflowNode:
    found = stack.store.get_node(stack.run_id, key)
    assert found is not None
    return found


def _freeze_wall_clock(monkeypatch: pytest.MonkeyPatch, moment: datetime) -> None:
    class Clock(datetime):
        @classmethod
        def now(cls, tz: tzinfo | None = None) -> Self:
            return cls.fromtimestamp(moment.timestamp(), tz=tz)

    monkeypatch.setattr(nodes, "datetime", Clock)


@pytest.mark.asyncio
async def test_zero_and_short_sleep_over_gateway_then_replay(stack: WorkflowStack) -> None:
    """Zero completes at submission; a positive sleep settles at its saved deadline and replays as a cache hit."""
    async with stack.http() as client:
        zero = await client.post("nodes", json={"key": "@0", "kind": "sleep", "args": {"seconds": 0}})
        zero.raise_for_status()
        assert zero.json()["state"] == "completed"
        assert _saved(stack).links["wake_at"] == _saved(stack).started_at

        short = await client.post("nodes", json={"key": "@1", "kind": "sleep", "args": {"seconds": 0.2}})
        short.raise_for_status()
        assert short.json()["state"] == "waiting"
        saved = _saved(stack, "@1")
        wake_at = saved.links["wake_at"]
        assert saved.waiting_on == "timer"
        assert stack.store.get_run(stack.run_id).state is WorkflowRunState.WAITING
        done = await client.get(f"nodes/{short.json()['id']}", params={"wait": 3})
        done.raise_for_status()
        assert (done.json()["state"], done.json()["result"]) == ("completed", {"slept_until": wake_at})
        assert datetime.now(UTC) >= datetime.fromisoformat(wake_at)
        assert stack.store.get_run(stack.run_id).state is WorkflowRunState.RUNNING

    await stack.finish_attempt()
    await stack.resume(stack.run_id)
    hit = await stack.submit("@1", "sleep", {"seconds": 0.2})
    assert (hit.id, hit.state, hit.cached, hit.result) == (short.json()["id"], "completed", True, done.json()["result"])


@pytest.mark.asyncio
@pytest.mark.parametrize("due_before_reattach", [False, True])
async def test_restart_preserves_the_original_deadline(
    stack: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
    due_before_reattach: bool,
) -> None:
    """A restarted attempt either attaches to the same timer or completes it if its deadline passed meanwhile."""
    request = {"seconds": 3600}
    first = await stack.submit("@0", "sleep", request)
    wake_at = _saved(stack).links["wake_at"]
    deadline = datetime.fromisoformat(wake_at)
    _freeze_wall_clock(monkeypatch, deadline if due_before_reattach else deadline - timedelta(seconds=1))

    await stack.restart()
    assert await stack.recover() == [stack.run_id]
    attached = await stack.submit("@0", "sleep", request)
    assert attached.id == first.id
    assert _saved(stack).generation == 1
    assert _saved(stack).links == {"wake_at": wake_at}
    if due_before_reattach:
        assert (attached.state, attached.result) == ("completed", {"slept_until": wake_at})
    else:
        assert attached.state == "waiting"
        _freeze_wall_clock(monkeypatch, deadline)
        done = await nodes.node_receipt(stack.engine, stack.attempt, first.id, wait=0)
        assert (done.state, done.result) == ("completed", {"slept_until": wake_at})


@pytest.mark.asyncio
async def test_timer_parks_working_time_and_does_not_take_the_execution_slot(stack: WorkflowStack) -> None:
    """The run keeps its budget while only the timer waits, and can still admit an independent tool call."""
    tick = stack.engine.clock()
    stack.engine.clock = lambda: tick
    await stack.submit("@0", "sleep", {"seconds": 3600})
    before = stack.store.get_run(stack.run_id).runtime_seconds_left
    tick += 600

    assert await stack.result("@1", "tool", tool_args("counter", "append", line="ready")) == "appended"
    await stack.until(lambda: stack.store.get_run(stack.run_id).state is WorkflowRunState.WAITING)
    assert stack.store.get_run(stack.run_id).runtime_seconds_left == before


@pytest.mark.asyncio
async def test_child_sleep_does_not_arm_when_parent_budget_is_exhausted(stack: WorkflowStack) -> None:
    """A queued timer's long poll ends with the interrupted attempt, not the far-off deadline."""
    parent = stack.store.get_run(stack.run_id)
    stack.store.update_run(parent.run_id, parent.epoch, max_cost_usd=1.0)
    child = await stack.start(parent_run_id=parent.run_id, parent_node_key="@0", owner="nested:child")
    attempt = stack.attempt
    stack.store.add_usage(parent.run_id, "@0", 1, 1, parent.attempt, {"cost_usd": 1.0}, epoch=parent.epoch)

    pending = await stack.submit("@0", "sleep", {"seconds": 86400})
    assert pending.state == "queued"
    with pytest.raises(SupersededAttemptError):
        await asyncio.wait_for(nodes.node_receipt(stack.engine, attempt, pending.id, wait=25), timeout=5)

    ended = stack.store.get_run(child.run_id)
    assert (ended.state, ended.error) == (WorkflowRunState.INTERRUPTED, "Stopped at the cost limit ($1.00 of $1.00).")
    timer = _saved(stack)
    assert (timer.state, timer.waiting_on) == (WorkflowNodeState.CANCELLED, None)


@pytest.mark.asyncio
async def test_absolute_timestamp_normalizes_to_utc(stack: WorkflowStack) -> None:
    """An aware ISO timestamp in the past finishes now, storing its deadline in UTC."""
    done = await stack.submit("@0", "sleep", {"when": "2020-01-01T01:00:00+01:00"})
    assert (done.state, done.result) == ("completed", {"slept_until": "2020-01-01T00:00:00Z"})


@pytest.mark.asyncio
@pytest.mark.parametrize("args", [{"seconds": -1}, {"seconds": True}, {"when": "2026-01-01"}])
async def test_gateway_refuses_invalid_timers(stack: WorkflowStack, args: dict[str, object]) -> None:
    """Validation is enforced even when the gateway is called without the SDK."""
    async with stack.http() as client:
        response = await client.post("nodes", json={"key": "@0", "kind": "sleep", "args": args})
    assert response.status_code == 422
    assert stack.store.get_node(stack.run_id, "@0") is None


@pytest.mark.parametrize("seconds", [-1, float("nan"), float("inf"), True])
def test_sdk_refuses_invalid_durations(monkeypatch: pytest.MonkeyPatch, seconds: float) -> None:
    """Reject invalid durations before constructing a node or touching the gateway."""
    monkeypatch.setenv(RUN_ID_ENV, "durable")
    monkeypatch.setenv(ENTRY_ENV, "workflow")
    with pytest.raises(workflow.WorkflowError, match="finite non-negative"):
        workflow.sleep(seconds)


@pytest.mark.parametrize("when", ["not a timestamp", "2030-01-01T00:00:00", datetime.fromisoformat("2030-01-01")])
def test_sdk_refuses_invalid_absolute_deadlines(monkeypatch: pytest.MonkeyPatch, when: str | datetime) -> None:
    """Invalid dates fail locally, even before the SDK tries to get its lane or gateway."""
    monkeypatch.setenv(RUN_ID_ENV, "durable")
    monkeypatch.setenv(ENTRY_ENV, "workflow")
    with pytest.raises(workflow.WorkflowError, match="ISO-8601 timestamp with a time zone"):
        workflow.sleep_until(when)


def test_sdk_submits_both_forms_as_sleep_nodes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The SDK sends deterministic requests: a relative duration, or a serialized absolute datetime."""
    source = tmp_path / "workflow.py"
    source.write_text(
        "from datetime import UTC, datetime\n"
        "from mindroom.workflow import sleep, sleep_until\n"
        "def main(args):\n"
        "    sleep(0)\n"
        "    sleep_until(datetime(2020, 1, 1, tzinfo=UTC))\n"
        '    sleep_until("2020-01-01T00:00:00Z")\n',
        encoding="utf-8",
    )
    with FakeWorkflowGateway(tmp_path / "capability") as gateway:
        sdk_env(monkeypatch, gateway)
        workflow.run_workflow(str(source))
        assert [(node["kind"], node["args"]) for node in gateway.nodes] == [
            ("sleep", {"seconds": 0}),
            ("sleep", {"when": "2020-01-01T00:00:00+00:00"}),
            ("sleep", {"when": "2020-01-01T00:00:00Z"}),
        ]


@pytest.mark.asyncio
@pytest.mark.parametrize("end", [WorkflowRunState.CANCELLED, WorkflowRunState.STARTING])
async def test_only_changed_node_wakes_until_the_attempt_ends(
    stack: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
    end: WorkflowRunState,
) -> None:
    """Settling a tool does not make unrelated timer polls read SQLite; cancel or supersede wakes them both."""
    reads: Counter[str] = Counter()
    read = nodes.node_by_id

    def count(engine: engine_module.WorkflowEngine, run_id: str, node_id: str) -> WorkflowNode:
        reads[node_id] += 1
        return read(engine, run_id, node_id)

    monkeypatch.setattr(nodes, "node_by_id", count)
    monkeypatch.setattr(nodes, "RECHECK_SECONDS", 10)
    released = asyncio.Event()
    stack.counting_tool.after_effect = released.wait
    tool = await stack.submit("@2", "tool", tool_args("counter", "append", line="ready"))
    delays = [await stack.submit(key, "sleep", {"seconds": 3600}) for key in ("@0", "@1")]
    polls = [
        asyncio.create_task(nodes.node_receipt(stack.engine, stack.attempt, node.id, wait=25))
        for node in (tool, *delays)
    ]
    try:
        await stack.until(lambda: len(reads) == len(polls))
        released.set()
        assert (await asyncio.wait_for(polls[0], 2)).state == "completed"
        assert [reads[node.id] for node in delays] == [1, 1]

        run = stack.store.get_run(stack.run_id)
        if end is WorkflowRunState.CANCELLED:
            await stack.engine.cancel(stack.run_id, reason="stop test")
        else:
            await stack.engine.end_run(run, end, None)
        for poll in polls[1:]:
            with pytest.raises(SupersededAttemptError):
                await asyncio.wait_for(poll, 2)
        expected = WorkflowNodeState.CANCELLED if end is WorkflowRunState.CANCELLED else WorkflowNodeState.WAITING
        saved = [_saved(stack, key) for key in ("@0", "@1")]
        assert [node.state for node in saved] == [expected, expected]
        if end is WorkflowRunState.CANCELLED:
            assert saved[0].error == {"kind": "cancelled", "message": "The run ended before the sleep finished."}
    finally:
        for poll in polls:
            poll.cancel()
        await asyncio.gather(*polls, return_exceptions=True)
