"""Batch planners commit isolated decisions and the loop dispatches them in waves."""

from __future__ import annotations

import asyncio
from contextlib import aclosing
from dataclasses import FrozenInstanceError
from typing import TYPE_CHECKING

import pytest
from structlog.testing import capture_logs

from mindroom.agent_loop.model_loop import EMPTY_REQUEST, LoopEnded, LoopHooks, run_model_loop
from mindroom.agent_loop.tools import PreparedTools, failed_answer
from mindroom.config.main import Config
from mindroom.hooks.context import ToolBatchCall, ToolBeforeBatchContext
from mindroom.hooks.decorators import hook
from mindroom.hooks.execution import emit_tool_before_batch
from mindroom.hooks.types import EVENT_TOOL_BEFORE_BATCH
from mindroom.llm.events import ToolCompleted, ToolStarted
from mindroom.llm.messages import Message
from mindroom.llm.runs import FailingTool, RunRecord, TeamRunRecord, ToolExecution
from mindroom.llm.usage import RunMetrics
from tests.agent_loop.helpers import add, context, echo, gated, run_loop, run_record, spec, toolkit
from tests.fakes.scripted_model import ScriptedModel, answer, calls, tool_call
from tests.runtime_fixture_helpers import bind_runtime_paths, test_runtime_paths
from tests.support.plugins import publish_hook_plugin

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from mindroom.agent_loop.model_loop import LoopState
    from mindroom.agent_loop.tools import PlannedCall, ToolBatch

pytestmark = pytest.mark.asyncio


def _batch_context(tmp_path: Path) -> ToolBeforeBatchContext:
    paths = test_runtime_paths(tmp_path)
    return ToolBeforeBatchContext(
        config=bind_runtime_paths(Config(), paths),
        runtime_paths=paths,
        correlation_id="batch-correlation",
        agent_name="code",
        room_id="!room:example.org",
        thread_id="$thread",
        requester_id="@alice:example.org",
        session_id="session-1",
        calls=tuple(
            ToolBatchCall(tool_call_id=str(i), tool_name="echo", index=i, arguments={"items": [{"text": "original"}]})
            for i in range(3)
        ),
    )


async def test_planners_compose_in_priority_order_with_detached_arguments(tmp_path: Path) -> None:
    """Later planners see committed decisions but neither argument mutations nor subsequent snapshot edits."""
    batch = _batch_context(tmp_path)
    retained: list[ToolBatchCall] = []

    @hook(EVENT_TOOL_BEFORE_BATCH, priority=20)
    async def second(ctx: ToolBeforeBatchContext) -> None:
        first, other, _ = ctx.calls
        assert (first.declined, first.decline_reason, other.stage) == (True, "first refusal", 4)
        assert other.arguments == {"items": [{"text": "original"}]}
        first.decline("ignored")
        other.set_stage(1)
        retained[0].set_stage(20)
        for invalid in (-1, True, "1"):
            with pytest.raises(ValueError, match="non-negative integer"):
                other.set_stage(invalid)
        with pytest.raises(FrozenInstanceError):
            other.tool_name = "different"
        ctx.calls[2].set_stage(7)

    @hook(EVENT_TOOL_BEFORE_BATCH, priority=10, agents=("code",), rooms=("!room:example.org",))
    async def first(ctx: ToolBeforeBatchContext) -> None:
        assert (ctx.correlation_id, ctx.plugin_name) == ("batch-correlation", "planners")
        ctx.calls[0].decline("first refusal")
        other = ctx.calls[1]
        other.set_stage(4)
        other.arguments["items"][0]["text"] = "changed in snapshot"
        retained.append(other)

    @hook(EVENT_TOOL_BEFORE_BATCH, priority=0, agents=("other",))
    async def filtered(_ctx: ToolBeforeBatchContext) -> None:
        pytest.fail("planner is out of scope")

    registry = publish_hook_plugin(batch.config, batch.runtime_paths, "planners", [second, first, filtered]).hooks
    assert await emit_tool_before_batch(registry, batch)
    assert [call.stage for call in batch.calls] == [0, 4, 7]
    assert [call.decline_reason for call in batch.calls] == ["first refusal", "", ""]
    assert batch.calls[1].arguments == {"items": [{"text": "original"}]}


@pytest.mark.parametrize("failure", ["exception", "timeout", "invalid stage", "cleared decline", "replaced calls"])
async def test_planner_failure_discards_partial_decisions_and_fails_closed(tmp_path: Path, failure: str) -> None:
    """A failing planner cannot erase a prior refusal or publish any of its own partial edits."""
    batch = _batch_context(tmp_path)
    later_ran = False

    @hook(EVENT_TOOL_BEFORE_BATCH, priority=1)
    async def first(ctx: ToolBeforeBatchContext) -> None:
        ctx.calls[0].decline("first refusal")
        ctx.calls[1].set_stage(3)

    @hook(EVENT_TOOL_BEFORE_BATCH, priority=2, timeout_ms=20)
    async def broken(ctx: ToolBeforeBatchContext) -> None:
        ctx.calls[1].decline("partial edit")
        ctx.calls[2].set_stage(5)
        if failure == "exception":
            msg = "private exception payload"
            raise RuntimeError(msg)
        if failure == "timeout":
            try:
                await asyncio.Future[None]()
            except asyncio.CancelledError:
                return  # Catching a deadline does not make the plan succeed.
        if failure == "invalid stage":
            object.__setattr__(ctx.calls[2], "stage", True)
        elif failure == "cleared decline":
            object.__setattr__(ctx.calls[0], "declined", False)
        elif failure == "replaced calls":
            ctx.calls = ctx.calls[:2]

    @hook(EVENT_TOOL_BEFORE_BATCH, priority=3)
    async def later(_ctx: ToolBeforeBatchContext) -> None:
        nonlocal later_ran
        later_ran = True

    registry = publish_hook_plugin(batch.config, batch.runtime_paths, "planners", [first, broken, later]).hooks
    with capture_logs() as logs:
        assert not await emit_tool_before_batch(registry, batch)
    assert not later_ran
    assert [(call.declined, call.decline_reason, call.stage) for call in batch.calls] == [
        (True, "first refusal", 0),
        (True, "Tool batch planning failed", 3),
        (True, "Tool batch planning failed", 0),
    ]
    errors = [entry for entry in logs if entry["log_level"] == "error"]
    assert len(errors) == 1
    [error] = errors
    assert error["correlation_id"] == "batch-correlation"
    assert "exc_info" not in error
    assert "private exception payload" not in str(error)
    diagnostics = {"exception": ("RuntimeError", False), "timeout": ("TimeoutError", True)}
    assert (error.get("error_type"), error.get("timed_out")) == diagnostics.get(failure, (None, None))


async def test_caller_cancellation_propagates_even_if_a_planner_catches_it(tmp_path: Path) -> None:
    """Cancellation is not a planning failure and cannot commit the interrupted hook's decisions."""
    batch = _batch_context(tmp_path)
    entered = asyncio.Event()

    @hook(EVENT_TOOL_BEFORE_BATCH, timeout_ms=5000)
    async def waiting(ctx: ToolBeforeBatchContext) -> None:
        ctx.calls[0].decline("not committed")
        entered.set()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.Future[None]()

    registry = publish_hook_plugin(batch.config, batch.runtime_paths, "planners", [waiting]).hooks
    task = asyncio.create_task(emit_tool_before_batch(registry, batch))
    await entered.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert not any(call.declined for call in batch.calls)


async def _stage_first(_state: LoopState, batch: ToolBatch) -> ToolBatch:
    batch.planned[0].stage = 1
    return batch


def _prompt() -> list[Message]:
    return [Message(role="user", content="Work on this.")]


async def test_waves_run_concurrent_peers_after_one_checkpoint_and_answer_in_call_order() -> None:
    """Start order, completion order, answer order, and breaker aggregation have distinct guarantees."""
    concurrent = asyncio.Event()
    order: list[str] = []
    checkpoints: list[list[tuple[str, int]]] = []

    async def fail(label: str) -> str:
        """Fail with a label identifying this call."""
        if label == "second":
            await asyncio.wait_for(concurrent.wait(), timeout=5)
        elif label == "third":
            concurrent.set()
        order.append(label)
        raise ValueError(label)

    async def checkpoint(state: LoopState, planned: Sequence[PlannedCall]) -> None:
        assert not order
        assert state.record.tools == [call.execution for call in planned]
        checkpoints.append([(call.execution.tool_call_id, call.stage) for call in planned])

    model = ScriptedModel(
        [calls(*(tool_call("fail", label, label=label) for label in ("first", "second", "third"))), answer("done")],
    )
    events, record = await run_loop(
        spec(model, toolkit(fail)),
        _prompt(),
        hooks=LoopHooks(plan_tool_batch=_stage_first, before_dispatch=checkpoint),
    )
    assert checkpoints == [[("first", 1), ("second", 0), ("third", 0)]]
    assert order == ["third", "second", "first"]
    assert [event.call.tool_call_id for event in events if isinstance(event, ToolStarted)] == [
        "first",
        "second",
        "third",
    ]
    assert [event.call.tool_call_id for event in events if isinstance(event, ToolCompleted)] == order
    assert [m.tool_call_id for m in model.requests[1].messages if m.role == "tool"] == ["first", "second", "third"]
    assert record.failing_tools == {"fail": FailingTool(failures=1, last_error="third")}


@pytest.mark.parametrize("pause", ["native", "member", "later"])
async def test_pause_barrier_preserves_only_decisions_from_the_reached_wave(pause: str) -> None:
    """Native gates in later waves cannot preempt earlier work, and skipped calls cannot affect the breaker."""
    record = TeamRunRecord(run_id="run-1", team_id="team", metrics=RunMetrics())
    record.failing_tools["echo"] = FailingTool(failures=3)
    order: list[str] = []

    async def work() -> str:
        """Do the earlier wave's work and optionally leave a team member waiting."""
        order.append("work")
        if pause == "member":
            record.member_responses.append(
                RunRecord(
                    run_id="member",
                    agent_id="helper",
                    tools=[
                        ToolExecution(tool_call_id="child", tool_name="add", requires_confirmation=True),
                    ],
                ),
            )
        return "done"

    first_gate = [tool_call("add", "early-gate", a=1, b=2)] if pause == "native" else []
    model = ScriptedModel(
        [
            calls(
                tool_call("work", "peer"),
                *first_gate,
                tool_call("add", "late-gate", a=3, b=4),
                tool_call("echo", "late-peer", text="ran"),
            ),
        ],
    )

    # Use the call IDs, since the early gate is not present when testing delegation.
    async def plan(_state: LoopState, batch: ToolBatch) -> ToolBatch:
        for call in batch.planned:
            if call.execution.tool_call_id == "late-gate":
                call.stage = 1
            elif call.execution.tool_call_id == "late-peer":
                call.stage = 1 if pause == "later" else 2
        return batch

    messages = _prompt()
    events, _ = await run_loop(
        spec(model, toolkit(work, echo), gated(add)),
        messages,
        hooks=LoopHooks(plan_tool_batch=plan),
        record=record,
    )
    wanted = {"native": "early-gate", "member": "child", "later": "late-gate"}[pause]
    assert [req.tool_execution.tool_call_id for req in record.requirements] == [wanted]
    assert events[-1] == LoopEnded(paused=True)
    assert order == ["work"]
    assert len(model.requests) == 1
    completed = [event.call.tool_call_id for event in events if isinstance(event, ToolCompleted)]
    if pause == "later":
        assert completed == ["peer", "late-peer"]
        assert record.failing_tools == {}
    else:
        assert completed == ["peer", "late-gate", "late-peer"]
        assert record.tools is not None
        for call in record.tools[-2:]:
            assert (call.is_error, call.counts_as_tool_failure, call.is_paused) == (True, False, False)
        results = [m for m in messages if m.tool_call_error]
        assert [m.tool_call_id for m in results] == ["late-gate", "late-peer"]
        assert {m.content for m in results} == {
            "Tool call not executed because an earlier stage awaits a decision; request it again after resume.",
        }
        assert record.failing_tools == {"echo": FailingTool(failures=3)}


async def test_resume_can_retry_a_skipped_call_when_the_original_batch_filled_the_limit() -> None:
    """The approval counts toward the limit but the skipped call does not, even after loading the run."""
    model = ScriptedModel(
        [
            calls(tool_call("echo", "skipped", text="done"), tool_call("add", "gate", a=1, b=2)),
            calls(tool_call("echo", "retry", text="done")),
            answer("Finished."),
        ],
    )
    agent = spec(model, gated(add), toolkit(echo), max_tool_calls_per_turn=2)
    messages = _prompt()
    hooks = LoopHooks(plan_tool_batch=_stage_first)
    events, paused = await run_loop(agent, messages, hooks=hooks)
    assert events[-1] == LoopEnded(paused=True)

    stored = RunRecord.from_dict(paused.to_dict())
    [requirement] = stored.requirements
    requirement.confirm()
    events, record = await run_loop(agent, messages, record=stored, resumed=[requirement], hooks=hooks)

    [retried] = [message for message in messages if message.tool_call_id == "retry"]
    assert (retried.content, retried.tool_call_error) == ("done", False)
    assert record.counted_tool_calls == 2
    assert events[-1] == LoopEnded(paused=False)


async def test_stop_after_call_finishes_later_waves_without_another_request() -> None:
    """A stop flag applies to the batch, not to the remaining waves."""
    model = ScriptedModel([calls(tool_call("add", "later", a=2, b=3), tool_call("echo", "stop", text="stop"))])
    events, _ = await run_loop(
        spec(model, toolkit(add), toolkit(echo, stop_after_call=True)),
        _prompt(),
        hooks=LoopHooks(plan_tool_batch=_stage_first),
    )
    assert [event.call.tool_call_id for event in events if isinstance(event, ToolCompleted)] == ["stop", "later"]
    assert events[-1] == LoopEnded(paused=False)
    assert len(model.requests) == 1


async def test_cancelling_an_active_wave_records_later_waves_as_never_executed() -> None:
    """Recovery can distinguish calls that may have run from those that never reached dispatch."""
    started = asyncio.Event()

    async def wait() -> None:
        """Block until the run is cancelled."""
        started.set()
        await asyncio.Future[None]()

    model = ScriptedModel([calls(tool_call("add", "later", a=2, b=3), tool_call("wait", "first"))])
    agent = spec(model, gated(add), toolkit(wait))
    record = run_record()
    task = asyncio.create_task(run_loop(agent, _prompt(), hooks=LoopHooks(plan_tool_batch=_stage_first), record=record))
    await asyncio.wait_for(started.wait(), timeout=5)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert record.tools is not None
    later, first = record.tools
    assert (first.result, first.is_error) == (None, None)
    assert later.result == "Tool call not executed because the run was cancelled before this stage."
    assert (later.is_error, later.counts_as_tool_failure) == (True, False)
    assert (later.requires_confirmation, later.external_execution_required, later.approval_type) == (False, False, None)
    assert not record.requirements


async def test_cancellation_at_the_wave_boundary_does_not_start_later_calls() -> None:
    """Closing a cancelled consumer at the last completion of a wave closes dispatch before advancing."""
    model = ScriptedModel([calls(tool_call("echo", "later", text="never"), tool_call("echo", "first", text="done"))])
    record = run_record()

    async def consume() -> None:
        events = run_model_loop(
            model,
            _prompt(),
            PreparedTools(functions=spec(model, toolkit(echo)).functions),
            record=record,
            run=context(),
            hooks=LoopHooks(plan_tool_batch=_stage_first),
            max_tool_calls_per_turn=None,
            request_template=EMPTY_REQUEST,
        )
        async with aclosing(events):
            async for event in events:
                if isinstance(event, ToolCompleted):
                    assert event.call.tool_call_id == "first"
                    task = asyncio.current_task()
                    assert task is not None
                    task.cancel()
                    await asyncio.Future[None]()

    with pytest.raises(asyncio.CancelledError):
        await asyncio.create_task(consume())
    assert record.tools is not None
    later, first = record.tools
    assert (first.result, first.is_error) == ("done", False)
    assert (later.result, later.is_error) == (
        "Tool call not executed because the run was cancelled before this stage.",
        True,
    )


async def test_answered_and_resumed_batches_skip_planning() -> None:
    """A wholesale answer bypasses planning; a resume plans only newly generated batches."""
    planned: list[str] = []

    async def plan(_state: LoopState, batch: ToolBatch) -> ToolBatch:
        planned.extend(call.execution.tool_call_id for call in batch.planned)
        return batch

    model = ScriptedModel([calls(tool_call("echo", "answered", text="skip")), answer("done")])
    await run_loop(
        spec(model, toolkit(echo)),
        _prompt(),
        hooks=LoopHooks(plan_tool_batch=plan, answer_tool_calls=lambda *_: [failed_answer("answered", "echo", "skip")]),
    )
    assert planned == []

    model = ScriptedModel(
        [
            calls(tool_call("add", "paused", a=1, b=2)),
            calls(tool_call("echo", "new", text="done")),
            answer("done"),
        ],
    )
    agent, messages = spec(model, gated(add), toolkit(echo)), _prompt()
    hooks = LoopHooks(plan_tool_batch=plan)
    _, record = await run_loop(agent, messages, hooks=hooks)
    [requirement] = record.requirements
    requirement.confirm()
    await run_loop(agent, messages, hooks=hooks, record=record, resumed=[requirement])
    assert planned == ["paused", "new"]
