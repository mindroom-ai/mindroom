"""Goal completion, prose continuation, and interruption on the owned model loop."""
# ruff: noqa: D103

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

import pytest

from mindroom.agent_loop.model_loop import EMPTY_REQUEST, LoopHooks
from mindroom.agent_loop.run import run_agent
from mindroom.ai_runtime import queued_message_signal_context, reply_ended_for_follow_up
from mindroom.goal_mode import (
    COMPLETE_GOAL_TOOL_NAME,
    GOAL_MODE_METADATA_KEY,
    goal_continuation_hook,
    goal_mode_enrichment_item,
    goal_toolkit,
    is_goal_completed,
    is_goal_mode_metadata,
    with_goal_toolkit,
)
from mindroom.history.conversation_text import utterances
from mindroom.history.mid_turn_compaction import _current_prompt, _layout
from mindroom.history.request_messages import build_resume_request
from mindroom.history.summary_input import build_summary_input
from mindroom.judgment.state import JudgmentMessage
from mindroom.llm.messages import (
    GOAL_CONTINUATION_NOTICE_MARKER_KEY,
    Message,
    is_goal_continuation_notice,
    is_queued_notice_message,
)
from mindroom.llm.provider import TextDelta, TurnCompleted
from mindroom.llm.runs import RunRecord, RunStatus, ToolExecution
from mindroom.mid_turn import MidTurnGate, MidTurnMode
from mindroom.participation_hook import _external_decision_messages
from mindroom.prompts import GOAL_CONTINUATION_NOTICE_TEXT, QUEUED_MESSAGE_NOTICE_TEXT
from mindroom.response_lifecycle import QueuedHumanNoticeReservation, _Conversation
from tests.agent_loop.helpers import boom, collect, context, echo, spec, toolkit
from tests.fakes.scripted_model import ScriptedModel, answer, calls, tool_call
from tests.history_helpers import replay_settings

if TYPE_CHECKING:
    from collections.abc import Sequence

    from mindroom.judgment.state import JudgmentRequest
    from mindroom.llm.events import RunEvent
    from mindroom.tool_system.tool_function import AdaptedToolkit
    from tests.fakes.scripted_model import ScriptStep


_GOAL = "Check the deployment."
_REQUESTER = "@alice:example.org"
_GOAL_HOOKS = LoopHooks(
    after_text_turn=(goal_continuation_hook(GOAL_CONTINUATION_NOTICE_TEXT, QUEUED_MESSAGE_NOTICE_TEXT, steering=True),),
)


async def _run_goal(
    model: ScriptedModel,
    *toolkits: AdaptedToolkit,
    budget: int | None = None,
) -> tuple[list[RunEvent], RunRecord]:
    return await collect(
        run_agent(
            spec(model, *with_goal_toolkit(toolkits), max_tool_calls_per_turn=budget),
            [Message(role="user", content=_GOAL)],
            ctx=context(),
            persist=None,
            request_template=EMPTY_REQUEST,
            hooks=_GOAL_HOOKS,
            metadata={GOAL_MODE_METADATA_KEY: True},
        ),
    )


def test_built_in_completion_displaces_a_plugin_function_without_hiding_other_tools() -> None:
    built_in = goal_toolkit()
    (completion,) = built_in.functions
    plugin = toolkit(echo)
    conflicting = replace(plugin, functions=(replace(completion, entrypoint=echo), *plugin.functions))

    assert with_goal_toolkit((conflicting,)) == (plugin, built_in)
    assert with_goal_toolkit((built_in,)) == (built_in,)
    assert completion.toolkit is None
    assert not completion.stop_after_call
    assert completion.parameters == {"type": "object", "properties": {}, "required": [], "additionalProperties": False}
    item = goal_mode_enrichment_item()
    assert (item.key, item.cache_policy, item.minimal_required) == (GOAL_MODE_METADATA_KEY, "volatile", True)
    assert COMPLETE_GOAL_TOOL_NAME in item.text
    assert not is_goal_mode_metadata({GOAL_MODE_METADATA_KEY: "true"})


@pytest.mark.asyncio
async def test_goal_continues_across_prose_and_tools_until_complete() -> None:
    model = ScriptedModel(
        [
            answer("Planning.", chunk=100),
            [
                TextDelta(""),
                TextDelta("\r\n"),
                TextDelta("Checking."),
                TurnCompleted(message=Message(role="assistant", content="\r\nChecking.")),
            ],
            calls(tool_call("echo", "probe", text="healthy")),
            calls(tool_call(COMPLETE_GOAL_TOOL_NAME, "finish")),
            answer("Healthy.", chunk=100),
        ],
    )

    events, record = await _run_goal(model, toolkit(echo))

    assert [event for event in events if isinstance(event, TextDelta)] == [
        TextDelta("Planning."),
        TextDelta("", separate=True),
        TextDelta("\r\n", separate=True),
        TextDelta("Checking.", separate=True),
        TextDelta("Healthy."),
    ]
    assert [is_goal_continuation_notice(request.messages[-1]) for request in model.requests] == [
        False,
        True,
        True,
        False,
        False,
    ]
    assert record.content == "Planning.\n\nChecking.\n\nHealthy."
    assert record.messages[-2].content == "Goal marked complete. You may now send your final response to the user."
    assert is_goal_mode_metadata(record.metadata)
    assert is_goal_completed(record, [])  # The execution survives a fold that removed its assistant message.


@pytest.mark.asyncio
@pytest.mark.parametrize("sibling", [True, False], ids=["earlier-sibling", "later-batch"])
async def test_failed_work_invalidates_the_last_completion(sibling: bool) -> None:
    failure = tool_call("boom", "failed", reason="Probe failed")
    completion = tool_call(COMPLETE_GOAL_TOOL_NAME, "first")
    initial = [calls(failure, completion)] if sibling else [calls(completion), calls(failure)]
    model = ScriptedModel(
        [*initial, answer("Retrying."), calls(tool_call(COMPLETE_GOAL_TOOL_NAME, "retry")), answer("Fixed.")],
    )

    _, record = await _run_goal(model, toolkit(boom))

    assert is_goal_continuation_notice(model.requests[len(initial) + 1].messages[-1])
    assert is_goal_completed(record)


def test_a_paused_sibling_or_an_unfinished_completion_does_not_complete_the_goal() -> None:
    completion = ToolExecution(tool_call_id="finish", tool_name=COMPLETE_GOAL_TOOL_NAME, is_error=False)
    paused = ToolExecution(tool_call_id="probe", tool_name="echo", requires_confirmation=True)
    batch = calls(tool_call("echo", "probe"), tool_call(COMPLETE_GOAL_TOOL_NAME, "finish"))[-1]
    assert isinstance(batch, TurnCompleted)
    record = RunRecord(run_id="goal", tools=[paused, completion], messages=[batch.message])

    assert not is_goal_completed(record)
    assert not is_goal_completed(replace(record, tools=[replace(completion, is_error=None)]))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("turns", "budget", "notices"),
    [
        pytest.param([answer("")], None, 0, id="empty"),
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
    ],
)
async def test_goal_does_not_continue_past_an_unusable_answer_or_budget(
    turns: list[Sequence[ScriptStep]],
    budget: int | None,
    notices: int,
) -> None:
    _, record = await _run_goal(ScriptedModel(turns), toolkit(echo), budget=budget)

    assert sum(map(is_goal_continuation_notice, record.messages)) == notices
    assert record.messages[-1].role == "assistant"
    assert not is_goal_completed(record)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("mode", "judge", "verdict", "decision"),
    [
        (MidTurnMode.STEER, True, True, "end"),
        (MidTurnMode.QUEUE, True, False, "continue"),
        (MidTurnMode.AUTO, False, None, "end"),
        (MidTurnMode.AUTO, True, True, "continue"),
        (MidTurnMode.AUTO, True, False, "end"),
        (MidTurnMode.AUTO, True, None, "pause"),
    ],
)
async def test_newer_messages_constrain_prose_continuation(
    mode: MidTurnMode,
    judge: bool,
    verdict: bool | None,
    decision: str,
) -> None:
    queue = _Conversation()
    queue.bind_active_requester(_REQUESTER)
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
            requester_id=_REQUESTER,
            on_defer=acknowledge,
            on_stop=queue.mark_stopped_reply,
        )
    queue.add_waiting_human_message("$new", text="A newer message.", requester_id=_REQUESTER, mode=mode)
    model = ScriptedModel([answer("Checking.")])
    if decision == "continue":
        model.turns.extend([calls(tool_call(COMPLETE_GOAL_TOOL_NAME, "finish")), answer("Healthy.")])
    if decision == "pause":
        model.turns.append(answer("Pausing for your message."))

    with queued_message_signal_context(queue, mid_turn_gate=queue.mid_turn_gate):
        _, record = await _run_goal(model)
        assert reply_ended_for_follow_up() is (decision == "end")

    assert len(model.requests) == {"end": 1, "pause": 2, "continue": 3}[decision]
    assert sum(map(is_goal_continuation_notice, record.messages)) == (1 if decision == "continue" else 0)
    assert sum(map(is_queued_notice_message, record.messages)) == (1 if decision == "pause" else 0)
    assert len(judgments) == (1 if judge and mode is MidTurnMode.AUTO else 0)
    assert deferred == (["$new"] if decision == "continue" else [])
    assert [message.event_id for message in queue.pending_message_snapshot()] == ["$new"]
    stopped = mode is MidTurnMode.STEER or (verdict is False and decision == "end")
    assert QueuedHumanNoticeReservation(queue, "$new").stopped_reply is stopped


def test_goal_notices_survive_approval_replay_without_becoming_prompt_or_history_text() -> None:
    notice = Message.from_dict(
        Message(
            role="user",
            content=GOAL_CONTINUATION_NOTICE_TEXT,
            provider_data={GOAL_CONTINUATION_NOTICE_MARKER_KEY: True},
        ).to_dict(),
    )
    prompt = Message(role="user", content=_GOAL)
    prose = Message(role="assistant", content="Checking.")
    messages = build_resume_request(paused=[prompt, prose, notice], summary=None, history=[])
    assert messages[-1] is notice
    assert not notice.is_turn_context
    assert _current_prompt([notice, prompt], None) is prompt
    assert _layout(messages, None, scoped=False).after_summary == (notice,)
    assert _layout([*messages, prose], None, scoped=False).after_summary == ()
    record = RunRecord(
        run_id="goal",
        status=RunStatus.completed,
        messages=messages,
        metadata={GOAL_MODE_METADATA_KEY: True},
    )

    assert [utterance.unredacted for utterance in utterances(record, agent_work=True)] == [_GOAL, "Checking."]
    assert _external_decision_messages(messages) == (
        JudgmentMessage("user", _GOAL),
        JudgmentMessage("assistant", "Checking."),
    )
    summary, included = build_summary_input(
        previous_summary=None,
        compacted_runs=[record],
        max_input_tokens=4_000,
        history_settings=replay_settings(),
        token_estimator=len,
    )
    assert included == [record]
    assert _GOAL in summary
    assert GOAL_CONTINUATION_NOTICE_TEXT not in summary
    assert GOAL_MODE_METADATA_KEY not in summary
