"""A goal keeps its owning run working until completion, interruption, or the normal limits."""

from __future__ import annotations

import asyncio
import re
from dataclasses import replace
from time import monotonic
from types import SimpleNamespace
from typing import TYPE_CHECKING, Literal
from unittest.mock import AsyncMock

import pytest

from mindroom import owner_run_options
from mindroom.agent_loop import run as agent_run
from mindroom.agent_loop import tools as loop_tools
from mindroom.agent_loop.model_loop import EMPTY_REQUEST, LoopHooks
from mindroom.agent_loop.run import run_agent
from mindroom.ai_runtime import queued_message_signal_context, reply_ended_for_follow_up
from mindroom.budgets.run_budget import RunCostBudget, WallTimeBudget, run_cost_budget_scope, wall_time_budget_scope
from mindroom.cancellation import request_task_cancel
from mindroom.config.models import ModelPricing
from mindroom.delegation.cost import SubagentCost, receive_subagent_cost
from mindroom.goal_mode import GOAL_CONTINUATION_NOTICE_TEXT, START_GOAL_TOOL_OFFER, _start_goal, persist_goal_outcome
from mindroom.history.conversation_text import utterances
from mindroom.history.mid_turn_compaction import _layout
from mindroom.history.request_messages import build_resume_request
from mindroom.history.summary_input import build_summary_input
from mindroom.judgment.state import JudgmentMessage
from mindroom.llm.messages import Message, is_continuation_notice, is_queued_notice_message
from mindroom.llm.provider import TextDelta, TurnCompleted
from mindroom.llm.runs import RunRecord, RunStatus
from mindroom.llm.usage import RunMetrics
from mindroom.mid_turn import MidTurnGate, MidTurnMode
from mindroom.owner_run_options import (
    OwnerRun,
    OwnerRunOption,
    owner_run_metadata,
    resolve_owner_run,
    restore_owner_run,
)
from mindroom.participation_hook import _external_decision_messages
from mindroom.providers.identity import model_identity
from mindroom.response_lifecycle import QueuedHumanNoticeReservation, _Conversation
from mindroom.run_metadata_keys import OWNER_RUN_METADATA_KEY
from mindroom.usage.turn import with_prior_usage
from tests.agent_loop.helpers import boom, collect, context, echo, spec, toolkit
from tests.fakes.scripted_model import Await, ScriptedModel, answer, calls, tool_call, usage
from tests.history_helpers import replay_settings
from tests.test_agent_turn_runtime import REQUESTER_ID, _reply, _stored, _stream

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from mindroom.judgment.state import JudgmentRequest
    from mindroom.llm.events import RunEvent
    from mindroom.tool_system.tool_function import AdaptedToolkit
    from tests.fakes.scripted_model import ScriptStep


_GOAL = "Check the deployment."
_OWNER = OwnerRun(OwnerRunOption.GOAL, "$goal")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "arguments",
    [{}, {"goal": "\t\n"}, {"goal": "a\x00b"}, {"goal": 3}, {"goal": "Check", "extra": 1}, None],
)
async def test_proposal_requires_valid_arguments_and_an_exclusive_batch(arguments: dict[str, object] | None) -> None:
    """Invalid proposals give the model ordinary tool errors rather than suspending for a card."""
    proposal = START_GOAL_TOOL_OFFER.project()
    [function] = proposal.functions
    assert function.definition().parameters == {
        "type": "object",
        "properties": {"goal": {"type": "string", "minLength": 1, "maxLength": 4000}},
        "required": ["goal"],
        "additionalProperties": False,
    }
    batch = [tool_call("start_goal", "proposal", **(arguments if arguments is not None else {"goal": "Check"}))]
    if arguments is None:
        batch.append(tool_call("echo", "ordinary", text="other call"))
    model = ScriptedModel([calls(*batch), answer("No goal started.")])
    _, run = await collect(
        run_agent(
            spec(model, proposal, toolkit(echo)),
            [Message(role="user", content=_GOAL)],
            ctx=context(),
            persist=None,
            request_template=EMPTY_REQUEST,
            hooks=LoopHooks(),
        ),
    )
    assert run.status is RunStatus.completed
    assert run.tools is not None
    first = run.tools[0]
    assert first.is_error
    assert not first.is_paused
    assert not first.stop_after_call
    assert (first.result or "").startswith("Call start_goal alone" if arguments is None else "Invalid tool arguments")


async def _run_goal(
    model: ScriptedModel,
    *toolkits: AdaptedToolkit,
    budget: int | None = None,
) -> tuple[list[RunEvent], RunRecord]:
    effects = resolve_owner_run(_OWNER)
    [completion] = effects.owner_tool_offers
    return await collect(
        run_agent(
            spec(model, *toolkits, completion.project(), max_tool_calls_per_turn=budget),
            [Message(role="user", content=_GOAL)],
            ctx=context(),
            persist=None,
            request_template=EMPTY_REQUEST,
            hooks=LoopHooks(continue_after_text=effects.continue_after_text),
            metadata=owner_run_metadata(None, _OWNER),
        ),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("finish_args", [{}, {"status": None}], ids=["omitted", "explicit-null"])
async def test_goal_continues_across_prose_and_tools_until_complete(finish_args: dict[str, None]) -> None:
    """Progress remains separate prose, and only a successful native receipt ends the goal."""
    model = ScriptedModel(
        [
            answer("Planning.", chunk=100),
            [
                TextDelta(""),
                TextDelta("\r\n"),
                TextDelta("Checking."),
                TurnCompleted(message=Message(role="assistant", content="\r\nChecking.")),
            ],
            calls(tool_call("complete_goal", "invalid", unexpected=True)),
            answer("Still checking.", chunk=100),
            calls(
                tool_call("complete_goal", "finish", **finish_args),
                tool_call("boom", "probe", reason="Unreachable"),
            ),
            answer("Healthy.", chunk=100),
        ],
    )

    events, record = await _run_goal(model, toolkit(boom))

    assert [event for event in events if isinstance(event, TextDelta)] == [
        TextDelta("Planning."),
        TextDelta(""),
        TextDelta("\r\n", separate=True),
        TextDelta("Checking."),
        TextDelta("Still checking.", separate=True),
        TextDelta("Healthy.", separate=True),
    ]
    assert [is_continuation_notice(request.messages[-1]) for request in model.requests] == [
        False,
        True,
        True,
        False,
        True,
        False,
    ]
    assert record.content == "Planning.\n\nChecking.\n\nStill checking.\n\nHealthy."
    assert [(tool.tool_call_id, tool.is_error) for tool in record.tools or ()] == [
        ("invalid", True),
        ("finish", False),
        ("probe", True),
    ]
    receipt = next(message for message in record.messages if message.tool_call_id == "finish")
    assert re.fullmatch(r"Goal closed at \d+(?:\.\d+)?[sm]", receipt.get_content_string())
    restored = restore_owner_run(RunRecord.from_dict(record.to_dict()))
    assert restored is not None
    assert restored.fulfilled
    assert restored.goal_status is None
    # A later fold can remove the assistant tool call and result while leaving the receipt durable.
    compacted = restore_owner_run(replace(record, messages=[]))
    assert compacted is not None
    assert compacted.fulfilled


@pytest.mark.asyncio
@pytest.mark.parametrize("status", ["achieved", "partial", "blocked"])
async def test_goal_records_the_native_status_after_invalid_values(status: str) -> None:
    """Reject bad values and persist the last success in call order when a batch closes more than once."""
    earlier = "partial" if status == "achieved" else "achieved"
    model = ScriptedModel(
        [
            calls(tool_call("complete_goal", "invalid-type", status=False)),
            calls(
                tool_call("complete_goal", "invalid-empty", status=""),
                tool_call("complete_goal", "earlier", status=earlier),
                tool_call("complete_goal", "last", status=status),
                tool_call("complete_goal", "invalid-value", status="done"),
            ),
            answer("My final answer."),
        ],
    )
    _, record = await _run_goal(model)
    assert record.tools is not None
    assert [result.is_error for result in record.tools] == [True, True, False, False, True]
    assert re.fullmatch(rf"Goal closed as {status} at \d+(?:\.\d+)?[sm]", record.tools[-2].result or "")
    assert (record.metadata or {})[OWNER_RUN_METADATA_KEY]["goal_status"] == status
    restored = restore_owner_run(replace(record, tools=[], messages=[]))
    assert restored is not None
    assert restored.fulfilled
    assert restored.goal_status == status


@pytest.mark.asyncio
async def test_goal_completion_preserves_owner_metadata_extensions() -> None:
    """Recording a receipt updates the existing invocation without dropping unrelated stored fields."""
    model = ScriptedModel([calls(tool_call("complete_goal", "close")), answer("Final.")])
    _, record = await _run_goal(model)
    owner = record.metadata[OWNER_RUN_METADATA_KEY] | {"fulfilled": False, "extra": "kept"}
    record.metadata[OWNER_RUN_METADATA_KEY] = owner
    persist_goal_outcome(record)
    assert record.metadata[OWNER_RUN_METADATA_KEY] == owner | {"fulfilled": True}


@pytest.mark.asyncio
async def test_goal_receipt_reports_fresh_budgets_and_job_counts(monkeypatch: pytest.MonkeyPatch) -> None:
    """Read facts without collecting jobs or adding a turn."""
    jobs = AsyncMock()
    jobs.active_job_count.return_value = 2
    monkeypatch.setattr(owner_run_options, "current_conversation", lambda: (jobs, "this conversation"))
    monkeypatch.setattr(owner_run_options, "current_ended_jobs", AsyncMock(return_value=(object(),)))
    model = ScriptedModel([calls(tool_call("complete_goal", "close", status="partial")), answer("Final.")])
    budget = RunCostBudget(45)
    budget.record_observed_total_usd(12.1)
    with run_cost_budget_scope(budget), wall_time_budget_scope(WallTimeBudget(monotonic() - 5590, 7080)):
        _, record = await _run_goal(model)
    assert record.tools is not None
    assert (
        record.tools[0].result == "Goal closed as partial at 93m/118m (24m left), $12.1/$45.0 ($32.9 left); "
        "active jobs: 2, uncollected jobs: 1"
    )
    jobs.active_job_count.assert_awaited_once_with("this conversation")


@pytest.mark.asyncio
async def test_capped_goal_receipt_prices_current_attempt_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Replace the precharged amount with live usage through the closing request, preserving child spend."""
    jobs = AsyncMock()
    jobs.active_job_count.return_value = 0
    monkeypatch.setattr(owner_run_options, "current_conversation", lambda: (jobs, "this conversation"))
    monkeypatch.setattr(owner_run_options, "current_ended_jobs", AsyncMock(return_value=()))
    reply = _reply(
        tmp_path,
        monkeypatch,
        [
            answer("Checking.", usage(1_000, 0)),
            calls(tool_call("complete_goal", "close"), metrics=usage(0, 2_000)),
            answer("Final.", usage(0, 3_000)),
        ],
        tools=(),
    )
    model = reply.config.models["default"]
    model.pricing = ModelPricing(input=10, output=20)
    reply.model.identity = model_identity(model)
    budget = RunCostBudget(1)
    budget.record_spend("capped", 0.01, is_child=False)
    budget.record_spend("child", 0.20, is_child=True)

    with run_cost_budget_scope(budget):
        await _stream(reply, prompt=_GOAL, run_id="capped", owner_run=_OWNER)

    [receipt] = [message for message in reply.model.requests[-1].messages if message.tool_call_id == "close"]
    assert receipt.get_content_string().endswith(", $0.25/$1.00 ($0.75 left); active jobs: 0")


@pytest.mark.asyncio
@pytest.mark.parametrize("carried", [False, True], ids=["current-attempt", "prior-attempt-and-child"])
async def test_uncapped_goal_receipt_prices_usage_through_the_tool_request(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    carried: bool,
) -> None:
    """Read elapsed time and spend so far, including carried attempts and known child receipts."""
    seconds = 0.0

    def clock() -> float:
        return seconds

    async def advance_clock() -> None:
        nonlocal seconds
        seconds = 12.0
        if carried:
            receive_subagent_cost("new-child", 0.20, unknown=True)

    monkeypatch.setattr(agent_run, "time", SimpleNamespace(monotonic=clock))
    monkeypatch.setattr(loop_tools, "monotonic", clock)
    reply = _reply(
        tmp_path,
        monkeypatch,
        [
            answer("Checking.", usage(1_000, 0)),
            [
                Await(advance_clock),
                *calls(tool_call("complete_goal", "close", status="partial"), metrics=usage(0, 2_000)),
            ],
            answer("Final.", usage(0, 3_000)),
        ],
        tools=(),
    )
    model_config = reply.config.models["default"]
    model_config.pricing = ModelPricing(input=10, output=20)
    identity = reply.model.identity = model_identity(model_config)

    metadata = None
    if carried:
        prior = RunMetrics()
        prior.add(usage(5_000, 0), model_id=identity.id, provider=identity.provider)
        metadata = with_prior_usage(SubagentCost(receipts={"saved-child": 0.60}).to_metadata(), {"earlier": prior})
    await _stream(reply, prompt=_GOAL, owner_run=_OWNER, matrix_run_metadata=metadata)

    _, _, final = reply.model.requests
    [receipt] = [message for message in final.messages if message.tool_call_id == "close"]
    priced = "$0.90+" if carried else "$0.05"
    assert receipt.get_content_string() == f"Goal closed as partial at 12s, {priced}"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("turns", "budget", "notice_count"),
    [
        pytest.param([answer("")], None, 0, id="empty"),
        pytest.param([answer(" \n")], None, 0, id="whitespace"),
        pytest.param(
            [
                [
                    TextDelta("Partial."),
                    TurnCompleted(message=Message(role="assistant", content="Partial."), stop_reason="output_limit"),
                ],
            ],
            None,
            0,
            id="abnormal-stop",
        ),
        pytest.param([answer("One.")], 0, 0, id="zero-tool-budget"),
        pytest.param(
            [calls(tool_call("echo", "probe", text="healthy")), answer("Partial.")],
            1,
            0,
            id="exhausted-tool-budget",
        ),
        pytest.param([answer("One."), answer("Two."), answer("Three.")], 1, 2, id="request-cap"),
    ],
)
async def test_goal_does_not_continue_past_an_unusable_answer_or_budget(
    turns: list[Sequence[ScriptStep]],
    budget: int | None,
    notice_count: int,
) -> None:
    """Only usable accepted prose with room for another request can request a continuation."""
    model = ScriptedModel(list(turns))
    _, record = await _run_goal(model, toolkit(echo), budget=budget)

    assert not model.turns
    assert sum(map(is_continuation_notice, record.messages)) == notice_count
    assert record.messages[-1].role == "assistant"
    restored = restore_owner_run(record)
    assert restored is not None
    assert not restored.fulfilled


@pytest.mark.asyncio
async def test_goal_has_no_iteration_cap_of_its_own() -> None:
    """A long goal follows the ordinary request budget, not a second, smaller iteration cap."""
    # Leave enough room in the ordinary budget for every progress request and the completion.
    progress_count = 64
    model = ScriptedModel(
        [
            *(answer(f"Checked section {index}.") for index in range(progress_count)),
            calls(tool_call("complete_goal", "finish")),
            answer("All sections verified."),
        ],
    )

    _, record = await _run_goal(model, budget=progress_count)

    assert len(model.requests) == progress_count + 2
    assert sum(map(is_continuation_notice, record.messages)) == progress_count
    assert record.messages[-1].content == "All sections verified."
    restored = restore_owner_run(record)
    assert restored is not None
    assert restored.fulfilled


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("mode", "judge", "verdict", "decision"),
    [
        pytest.param(MidTurnMode.STEER, True, True, "end", id="steer-bypasses-judge"),
        pytest.param(MidTurnMode.STEER, False, None, "end", id="steer-without-judge"),
        pytest.param(MidTurnMode.QUEUE, True, False, "continue", id="queue"),
        pytest.param(MidTurnMode.AUTO, False, None, "end", id="auto-without-judge"),
        pytest.param(MidTurnMode.AUTO, True, True, "continue", id="auto-can-wait"),
        pytest.param(MidTurnMode.AUTO, True, False, "end", id="auto-cannot-wait"),
        pytest.param(MidTurnMode.AUTO, True, None, "pause", id="auto-inconclusive"),
    ],
)
async def test_newer_messages_constrain_prose_continuation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mode: MidTurnMode,
    *,
    judge: bool,
    verdict: bool | None,
    decision: Literal["end", "continue", "pause"],
) -> None:
    """The owner applies the ordinary mid-turn queue policy before asking for more goal work."""
    queue = _Conversation()
    queue.bind_active_requester(REQUESTER_ID)
    judgments: list[JudgmentRequest] = []
    deferred: list[str] = []

    async def evaluate(request: JudgmentRequest) -> bool | None:
        judgments.append(request)
        return verdict

    async def acknowledge(event_id: str) -> None:
        deferred.append(event_id)

    if judge:
        queue.mid_turn_gate = MidTurnGate(
            active_text=_GOAL,
            evaluate=evaluate,
            requester_id=REQUESTER_ID,
            on_defer=acknowledge,
            on_stop=queue.mark_stopped_reply,
        )
    queue.add_waiting_human_message("$new", text="A newer message.", requester_id=REQUESTER_ID, mode=mode)
    turns = [answer("Checking.")]
    if decision == "continue":
        turns.extend([calls(tool_call("complete_goal", "finish")), answer("Healthy.")])
    if decision == "pause":
        turns.append(answer("Pausing for your message."))
    reply = _reply(tmp_path, monkeypatch, turns, tools=())

    with queued_message_signal_context(queue, mid_turn_gate=queue.mid_turn_gate):
        await _stream(reply, prompt=_GOAL, owner_run=_OWNER)
        assert reply_ended_for_follow_up() is (decision == "end")

    assert len(reply.model.requests) == {"end": 1, "pause": 2, "continue": 3}[decision]
    record = _stored(reply)
    assert sum(map(is_continuation_notice, record.messages)) == (1 if decision == "continue" else 0)
    assert sum(map(is_queued_notice_message, record.messages)) == (1 if decision == "pause" else 0)
    restored = restore_owner_run(record)
    assert restored is not None
    assert restored.fulfilled is (decision == "continue")
    assert len(judgments) == (1 if judge and mode is MidTurnMode.AUTO else 0)
    assert deferred == (["$new"] if decision == "continue" else [])
    assert [message.event_id for message in queue.pending_message_snapshot()] == ["$new"]
    stopped = mode is MidTurnMode.STEER or (verdict is False and decision == "end")
    assert QueuedHumanNoticeReservation(queue, "$new").stopped_reply is stopped


@pytest.mark.asyncio
async def test_stop_interrupts_a_goal_during_its_next_request(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Stop preserves accepted progress but never pretends the unfinished goal succeeded."""

    async def stop() -> None:
        task = asyncio.current_task()
        assert task is not None
        request_task_cancel(task, cancel_source="user_stop")
        await asyncio.sleep(0)

    reply = _reply(tmp_path, monkeypatch, [answer("First section verified."), [Await(stop)]], tools=())
    task = asyncio.create_task(_stream(reply, prompt=_GOAL, owner_run=_OWNER))

    with pytest.raises(asyncio.CancelledError):
        await task

    _, second = reply.model.requests
    assert is_continuation_notice(second.messages[-1])
    assert reply.recorder.assistant_text == "First section verified."
    assert reply.recorder.original_status is RunStatus.cancelled
    restored = restore_owner_run(_stored(reply))
    assert restored is not None
    assert not restored.fulfilled


@pytest.mark.asyncio
async def test_a_goal_notice_replays_to_the_model_but_not_as_conversation_text() -> None:
    """A real goal notice survives persisted replay, and the next accepted answer consumes it for compaction."""
    model = ScriptedModel(
        [answer("Checking."), calls(tool_call("complete_goal", "finish")), answer("Healthy.")],
    )
    _, record = await _run_goal(model)
    stored = RunRecord.from_dict(record.to_dict())
    prompt, prose, notice, *later = [message for message in stored.messages if message.role != "system"]
    assert is_continuation_notice(notice)
    assert GOAL_CONTINUATION_NOTICE_TEXT in notice.get_content_string()

    messages = build_resume_request(paused=[prompt, prose, notice], summary=None, history=[])
    assert messages == [prompt, prose, notice]
    pending = _layout(messages, None, scoped=False)
    assert pending.prompt is prompt
    assert pending.after_summary == (notice,)
    assert notice in _layout([*messages, *later], None, scoped=False).folded

    public_record = replace(record, messages=messages)
    assert [item.unredacted for item in utterances(public_record, agent_work=True)] == [_GOAL, "Checking."]
    projected, compacted_without_assistant_reply = _external_decision_messages(messages)
    assert not compacted_without_assistant_reply
    assert projected == (
        JudgmentMessage("user", _GOAL),
        JudgmentMessage("assistant", "Checking."),
    )
    summary, included, _ = build_summary_input(
        previous_summary=None,
        compacted_runs=[public_record],
        max_input_tokens=4_000,
        history_settings=replay_settings(),
        token_estimator=len,
    )
    assert included == [public_record]
    assert _GOAL in summary
    assert "Checking." in summary
    assert GOAL_CONTINUATION_NOTICE_TEXT not in summary
    assert OWNER_RUN_METADATA_KEY not in summary


def test_proposal_explains_the_objective_bounds() -> None:
    """Blank and oversized goals need different corrections."""
    assert _start_goal("  ").content == "Provide a non-blank goal."
    assert _start_goal("a\x00b").is_error
    oversized = _start_goal("x" * 4001)
    assert oversized.is_error
    assert oversized.content == "Keep the goal within 4000 characters."
