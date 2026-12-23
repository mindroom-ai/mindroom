"""Parking ends a turn without taking a same-turn continuation."""

from __future__ import annotations

import asyncio
import json
from dataclasses import replace
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest

from mindroom.agent_cli.checkpoint import BatchCheckpoint
from mindroom.agent_cli.protocol import ToolCallOperation
from mindroom.agent_cli.session import CliBashWindowRequiredError
from mindroom.agent_cli.shell_contract import AgentCliShellEnv
from mindroom.agent_loop.model_loop import EMPTY_REQUEST, LoopHooks
from mindroom.agent_loop.run import run_agent
from mindroom.delegation.lifecycle import observe_child_event
from mindroom.delegation.sessions import load_retained_subagent_turn
from mindroom.hooks.decorators import hook
from mindroom.hooks.registry import HookRegistry
from mindroom.hooks.types import EVENT_TOOL_RESULT_TRANSFORM
from mindroom.llm.messages import Message
from mindroom.llm.runs import RunRecord, RunStatus, ToolExecution, TurnDisposition
from mindroom.response_turn import CompletedAttempt
from mindroom.session_storage.agent_storage import create_agent_state_storage
from mindroom.tool_system.output_files import OUTPUT_PATH_ARGUMENT
from mindroom.tool_system.runtime_context import tool_runtime_context
from mindroom.tool_system.tool_function import ToolOutcome
from mindroom.tool_system.toolkits import configure_toolkit_functions
from mindroom.turn_continuation import continuation_decision_from_tools, stopped_calls
from tests.agent_loop.helpers import collect, context, spec, toolkit
from tests.delegation_helpers import _delegate_runtime_context, _runtime_paths
from tests.fakes.scripted_model import ScriptedModel, calls, tool_call
from tests.minimal_agent_fixtures import cli_window, run_bash_batch, settled_receipt
from tests.test_agent_cli_checkpoint import _assistant, _capture, _record, _stored_catalog
from tests.test_agent_cli_control_tools import _owner
from tests.test_agent_tool_calls import _catalog
from tests.test_background_delegation import _ended, _prepared_child, _start_job_body
from tests.test_response_turn import _continuation, _model_switch_execution, _run_turn, _streamed
from tests.test_tool_output_files import _EchoToolkit, _plugin, _policy, _run_through_hooks
from tests.tool_job_helpers import tool_job_runtime

if TYPE_CHECKING:
    from pathlib import Path

    from mindroom.delegation.state import DelegationChild
    from mindroom.hooks.context import ToolResultTransformContext
    from mindroom.response_turn import TurnContinuationRunState, TurnRunState

_PARKED = "Waiting for a worker."


def park() -> ToolOutcome:
    """Wait for a worker."""
    return ToolOutcome(content=_PARKED, stop_after_call=True, turn_disposition=TurnDisposition.PARKED)


def thread_model() -> str:
    """Switch models after this call."""
    return json.dumps(
        {"tool": "thread_model", "action": "switch", "status": "ok", "when": "after-toolcall", "model": "next"},
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("names", [("park",), ("thread_model",), ("thread_model", "park")])
async def test_a_park_keeps_turn_context_and_ends_the_loop(names: tuple[str, ...]) -> None:
    """The stored prefix and the paired tool messages survive, even alongside a switch."""
    model = ScriptedModel([calls(*(tool_call(name, name) for name in names))])
    standing = Message(role="user", content="Turn context", is_turn_context=True)
    after_batch = AsyncMock()
    saved: list[RunRecord] = []

    async def persist(record: RunRecord) -> None:
        saved.append(RunRecord.from_dict(record.to_dict()))

    await collect(
        run_agent(
            spec(model, toolkit(park, may_stop_run=True), toolkit(thread_model, name="model", stop_after_call=True)),
            [standing, Message(role="user", content="Do the work")],
            ctx=context(),
            persist=persist,
            hooks=LoopHooks(after_tool_batch=(after_batch,)),
            request_template=EMPTY_REQUEST,
        ),
    )

    after_batch.assert_not_awaited()
    assert len(model.requests) == 1
    [record] = saved
    assert record.status is RunStatus.completed
    parked = "park" in names
    assert any(message.id == standing.id for message in record.messages) is parked
    assert [call["id"] for message in record.messages for call in message.tool_calls or ()] == list(names)
    assert [message.tool_call_id for message in record.messages if message.role == "tool"] == list(names)
    executions = record.tools or []
    assert [item.turn_disposition for item in executions] == [
        TurnDisposition.PARKED if name == "park" else None for name in names
    ]
    decision = continuation_decision_from_tools(stopped_calls(executions), original_prompt="work", continuation_count=0)
    assert (decision.continuation is None) is parked


def test_unset_disposition_stays_absent_in_stored_tools() -> None:
    """Rows written before parking read unchanged, with no disposition."""
    row = {"tool_call_id": "old", "tool_name": "thread_model", "stop_after_tool_call": True}
    execution = ToolExecution.from_dict(row)
    assert execution.turn_disposition is None
    assert execution.to_dict() == row
    assert type(ToolExecution.from_dict(row | {"turn_disposition": "parked"}).turn_disposition) is TurnDisposition
    assert type(replace(execution, turn_disposition=TurnDisposition.PARKED).to_dict()["turn_disposition"]) is str


def test_park_requires_a_stop() -> None:
    """A disposition cannot be attached to a call that would keep the model loop running."""
    with pytest.raises(ValueError, match="stop_after_call"):
        ToolOutcome(content=_PARKED, turn_disposition=TurnDisposition.PARKED)


@pytest.mark.asyncio
@pytest.mark.parametrize("withhold", [False, True])
async def test_park_survives_a_file_receipt_or_withheld_result(tmp_path: Path, *, withhold: bool) -> None:
    """Changing what the model sees cannot undo a park that already happened."""

    @hook(EVENT_TOOL_RESULT_TRANSFORM)
    async def reject(_ctx: ToolResultTransformContext) -> None:
        msg = "result cannot be shown"
        raise ValueError(msg)

    echo = _EchoToolkit(result=park())
    configure_toolkit_functions(echo, output_files=_policy(tmp_path))
    registry = HookRegistry.from_plugins([_plugin(reject)]) if withhold else HookRegistry.empty()
    args = {"text": "hi"} if withhold else {"text": "hi", OUTPUT_PATH_ARGUMENT: "park.txt"}
    outcome = await _run_through_hooks(echo, registry, args)

    assert isinstance(outcome, ToolOutcome)
    assert outcome.stop_after_call
    assert outcome.turn_disposition is TurnDisposition.PARKED
    if withhold:
        assert outcome.is_error
        assert "withheld" in outcome.content
    else:
        assert "park.txt" in outcome.content
        assert (tmp_path / "park.txt").read_text() == _PARKED


@pytest.mark.asyncio
@pytest.mark.parametrize("sibling", [False, True])
async def test_a_cli_park_fences_later_calls_and_parks_the_bash_run(tmp_path: Path, *, sibling: bool) -> None:
    """Only the Bash that called the parking tool records its disposition, even if a sibling is still running."""
    call_id = str(uuid4())
    running, parked = asyncio.Event(), asyncio.Event()

    async def run_shell_command(args: str) -> str:
        if args == "sibling":
            running.set()
            await parked.wait()
            return "Sibling finished"
        assert args == "park"
        if sibling:
            await running.wait()
        await owner.operation(
            operation=ToolCallOperation(
                operation="tools.call",
                call_id=call_id,
                toolkit="coord",
                function="park",
            ),
            window=cli_window(),
        )
        receipt = await settled_receipt(owner, call_id)
        assert receipt["status"] == "completed"
        with pytest.raises(CliBashWindowRequiredError):
            await owner.operation(
                operation=ToolCallOperation(
                    operation="tools.call",
                    call_id=str(uuid4()),
                    toolkit="coord",
                    function="park",
                    arguments={},
                ),
                window=cli_window(),
            )
        parked.set()
        return str(receipt["outcome"])

    catalog = await _catalog(
        tmp_path,
        [toolkit(run_shell_command, name="shell"), toolkit(park, name="coord", may_stop_run=True)],
    )
    catalog.store = create_agent_state_storage("helper", tmp_path)
    owner = _owner(catalog)
    owner.shell_env = AgentCliShellEnv("http://127.0.0.1:9", "test-grant")
    try:
        commands = ("sibling", "park") if sibling else ("park",)
        async with asyncio.timeout(5):
            record = await run_bash_batch(owner, *commands)
        assert not owner.control_calls
    finally:
        await owner.close()

    assert record.status is RunStatus.completed
    assert not any(tool.is_error for tool in record.tools or ()), [tool.result for tool in record.tools or ()]
    assert record.content is None
    *siblings, bash = record.tools or []
    assert [tool.result for tool in siblings] == (["Sibling finished"] if sibling else [])
    assert all(tool.turn_disposition is None for tool in siblings)
    assert bash.turn_disposition is TurnDisposition.PARKED
    assert bash.stop_after_call
    assert bash.result == _PARKED
    assert not stopped_calls(record.tools or ())


@pytest.mark.asyncio
@pytest.mark.parametrize("text", [_PARKED, ""])
async def test_a_parked_child_job_completes_without_another_attempt(tmp_path: Path, text: str) -> None:
    """The job and its retained child settle successfully without a terminal assistant message."""
    paths = _runtime_paths(tmp_path)
    config, owner, child = _prepared_child(paths)
    model = ScriptedModel([calls(tool_call("child_park", "park"))])

    def child_park() -> ToolOutcome:
        return replace(park(), content=text)

    async def run_child(retained: DelegationChild, **_kwargs: object) -> str:
        events = run_agent(
            spec(model, toolkit(child_park, may_stop_run=True)),
            [Message(role="user", content="Do the work")],
            ctx=context(run_id=retained.run_id, session_id=retained.session_id),
            persist=None,
            request_template=EMPTY_REQUEST,
        )
        async for event in events:
            await observe_child_event(event)
        return ""

    runtime = await tool_job_runtime(tmp_path)
    try:
        with tool_runtime_context(_delegate_runtime_context(config, paths, execution_identity=owner)):
            await _start_job_body(runtime, child, owner=owner, config=config, paths=paths, run_child=run_child)
        outcome = await _ended(runtime, child, owner)
    finally:
        await runtime.shutdown()

    assert len(model.requests) == 1
    assert (outcome.status, outcome.result) == ("completed", text or "Turn parked awaiting coordination wake.")
    retained = await load_retained_subagent_turn(child, paths)
    assert retained is not None
    assert retained.status == "completed"
    assert retained.runtime_facts["turn_disposition"] == "parked"


@pytest.mark.parametrize("goal_started", [False, True])
def test_a_park_wins_over_other_response_controls(*, goal_started: bool) -> None:
    """The response driver does not continue on hidden CLI controls or a goal approval either."""
    attempts = 0

    async def attempt(_run: TurnRunState, _state: TurnContinuationRunState) -> CompletedAttempt:
        nonlocal attempts
        attempts += 1
        assert attempts == 1
        return CompletedAttempt(
            response_text=_PARKED,
            tool_executions=(
                ToolExecution(
                    tool_call_id="park",
                    tool_name="park",
                    stop_after_call=True,
                    turn_disposition=TurnDisposition.PARKED,
                ),
            ),
            control_calls=() if goal_started else (_model_switch_execution("after-toolcall").call,),
            goal_started=goal_started,
        )

    assert _run_turn(_streamed(attempt), continuation=_continuation()) == [f"notice:{_PARKED}"]


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", [park(), ToolOutcome(content="Switched", stop_after_call=True)])
async def test_only_a_park_keeps_its_stop_in_a_bash_approval_checkpoint(tmp_path: Path, outcome: ToolOutcome) -> None:
    """A finished Bash sibling carries a park in the saved batch but not a same-turn switch."""
    catalog = await _stored_catalog(tmp_path)
    checkpoint = BatchCheckpoint(catalog)
    await _capture(checkpoint, _record(), [_assistant("done", "waiting")])
    await checkpoint.persist("done")
    checkpoint.complete("done", outcome)
    await checkpoint.persist_approval("waiting")
    assert catalog.store is not None
    saved = catalog.store.get_run("run")
    assert saved is not None
    done, _waiting = saved.tools or ()
    assert done.turn_disposition is outcome.turn_disposition
    assert done.stop_after_call is (outcome.turn_disposition is TurnDisposition.PARKED)
