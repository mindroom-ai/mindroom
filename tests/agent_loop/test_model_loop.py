"""The model loop requests, runs tools, records usage, and fires each hook where Agno's patched stage was."""
# ruff: noqa: D103

from __future__ import annotations

import asyncio
from dataclasses import replace
from functools import partial
from typing import TYPE_CHECKING, Any
from unittest.mock import AsyncMock, Mock

import pytest
from anyio import CancelScope
from pydantic import BaseModel
from structlog.testing import capture_logs

from mindroom.agent_loop.model_loop import (
    EMPTY_REQUEST,
    NO_HOOKS,
    ContinueText,
    EndRun,
    LoopEnded,
    LoopHooks,
    LoopState,
    ModelCallBudget,
    SendRequest,
    StopText,
    StreamSteerHook,
    TurnLoopControl,
)
from mindroom.agent_loop.output_limit import _CUT_OFF_TOOL_CALL_RESULT, OutputLimitPolicy
from mindroom.agent_loop.run import drive_run, resume_agent, resumed_record, run_agent
from mindroom.agent_loop.tools import MAX_CONSECUTIVE_TOOL_FAILURES
from mindroom.config.agent import AgentConfig
from mindroom.config.main import Config
from mindroom.config.models import DefaultsConfig
from mindroom.constants import resolve_runtime_paths
from mindroom.error_handling import describe_reply_error
from mindroom.event_journal.approval_calls import ApprovalCall, approval_arguments_digest
from mindroom.history.compaction_status import report_compaction_status, settle_compaction_at_loop_end
from mindroom.history.request_messages import build_resume_request
from mindroom.history.request_size import RequestSizer
from mindroom.history.types import MID_TURN_COMPACTION_QUEUED_TEXT, HistoryScope, MidTurnCompactionRequest
from mindroom.llm import request_identity
from mindroom.llm.errors import (
    AuthenticationFailed,
    ContextWindowExceeded,
    ModelOutputLimitError,
    ModelSafeguardRefusal,
    ProviderError,
    ProviderUnavailable,
    RateLimited,
)
from mindroom.llm.events import ToolCompleted, ToolStarted
from mindroom.llm.media import Image
from mindroom.llm.message_meta import MessageMeta, ModelProvenance
from mindroom.llm.messages import (
    MEDIA_FOLLOW_UP_TEXT,
    Message,
    included_in_summary_input,
    is_compaction_status_message,
    stable_serialize,
)
from mindroom.llm.provider import (
    DeferredTools,
    ModelRequest,
    ReasoningDelta,
    ReasoningReset,
    SteerableCommit,
    StreamProgress,
    TextDelta,
    ToolCallReady,
    TurnCompleted,
    UsageReported,
    hosted_tool_started,
)
from mindroom.llm.provider import ReasoningDelta as ReasoningEvent
from mindroom.llm.request_identity import request_prefixes, v2_digest
from mindroom.llm.runs import FailingTool, RunRecord, RunRequirement, RunStatus, TeamRunRecord, ToolExecution
from mindroom.llm.usage import MessageMetrics, RunMetrics
from mindroom.matrix_content_keys import TOOL_TRACE_CONTENT_KEY
from mindroom.providers.pipeline.fallback import ChainModel, fallback_stream
from mindroom.providers.pipeline.wrapped import WrappedProvider
from mindroom.tool_system.context_scope import detached_requester_context
from mindroom.tool_system.events import build_tool_trace_content, format_tool_completed_event
from mindroom.tool_system.invocation import MISSING_TOOL_ERROR_TEXT, ToolCall, ToolNext
from mindroom.tool_system.metadata import get_tool_by_name
from mindroom.tool_system.registry import builtin_tool_registry
from mindroom.tool_system.runtime_context import DetachedRequesterContext
from mindroom.tool_system.tool_function import BoundToolRun, ToolGate, ToolValue
from mindroom.tool_system.toolkits import adapt_toolkit
from mindroom.turn_restrictions import NO_TOOLS_DENIAL_MESSAGE, TurnRestrictions
from mindroom.usage.storage import run_usage_snapshot
from tests.agent_loop.helpers import (
    add,
    boom,
    collect,
    context,
    echo,
    gated,
    run_loop,
    run_record,
    spec,
    toolkit,
)
from tests.authorization_helpers import isolated_membership_index
from tests.fakes.scripted_model import SYNTHETIC, Await, ScriptedModel, answer, calls, raw_tool_call, tool_call, usage
from tests.runtime_fixture_helpers import test_runtime_paths

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Callable, Sequence
    from pathlib import Path

    from mindroom.agent_loop.model_loop import LoopEvent
    from mindroom.agent_loop.tools import NestedToolHost, PlannedCall
    from mindroom.llm.provider import StreamEvent
    from mindroom.llm.runs import AnyRunRecord
    from mindroom.tool_system.tool_function import ToolkitClose
    from tests.fakes.scripted_model import ScriptStep

pytestmark = pytest.mark.asyncio


def _prompt() -> list[Message]:
    return [Message(role="system", content="You are Code."), Message(role="user", content="hi")]


def _with_refusing_primary(backup: ScriptedModel) -> tuple[WrappedProvider, ScriptedModel]:
    async def refuse() -> None:
        raise ModelSafeguardRefusal(provider=SYNTHETIC.provider, usage=usage(3, 1))

    primary = ScriptedModel([[Await(refuse)], answer("Primary answers.")])
    chain = (ChainModel("backup", None, lambda: backup, "sticky-refusal-backup"),)
    stage = partial(fallback_stream, model_name="primary", chain=chain, cooldown_key="sticky-refusal-primary")
    return WrappedProvider(primary, stage), primary


def _names(events: Sequence[LoopEvent]) -> list[str]:
    return [type(event).__name__ for event in events]


def _cut_off_calls(*tool_calls: dict[str, Any], metrics: MessageMetrics | None = None) -> list[ScriptStep]:
    cut_off = calls(*tool_calls, metrics=metrics)
    cut_off[-1] = replace(cut_off[-1], stop_reason="output_limit")
    return cut_off


def _steer_hook(ready: asyncio.Event, confirm: Callable[[], bool]) -> StreamSteerHook:
    async def wait() -> None:
        await ready.wait()

    def unexpected_usage(_record: AnyRunRecord, _messages: Sequence[Message]) -> None:
        pytest.fail("A losing steer must not settle usage")

    return StreamSteerHook(wait, confirm, unexpected_usage)


@pytest.mark.parametrize("tie", [False, True], ids=["steer after commit", "simultaneous"])
@pytest.mark.parametrize(
    "barrier",
    [
        pytest.param(TextDelta("A start."), id="text"),
        pytest.param(ReasoningDelta("Consider it."), id="reasoning"),
        pytest.param(ToolCallReady(tool_call("echo", "one", text="hi")), id="tool call"),
        pytest.param(StreamProgress(commits=True), id="hosted work"),
        pytest.param(TurnCompleted(message=Message(role="assistant", content="Finished.")), id="completed turn"),
    ],
)
async def test_commit_barrier_beats_steer(barrier: StreamEvent, *, tie: bool) -> None:
    ready = asyncio.Event()

    async def before_barrier() -> None:
        if tie:
            ready.set()

    async def after_barrier() -> None:
        ready.set()
        await asyncio.sleep(0)

    def confirm() -> bool:
        pytest.fail("Steer must not be confirmed once the stream commits")

    async def finish_batch(_messages: list[Message], _results: Sequence[Message]) -> bool:
        return ready.is_set()

    final: list[ScriptStep] = []
    if isinstance(barrier, ToolCallReady):
        final = [event for event in calls(barrier.call, content="Finished.") if not isinstance(event, ToolCallReady)]
    elif not isinstance(barrier, TurnCompleted):
        final = answer("Finished.")
    model = ScriptedModel([[Await(before_barrier), barrier, Await(after_barrier), *final]])
    hooks = LoopHooks(stream_steer=lambda: _steer_hook(ready, confirm), after_tool_batch=(finish_batch,))
    events, record = await run_loop(spec(model, toolkit(echo)), _prompt(), hooks=hooks)

    assert events[-1] == LoopEnded(paused=False)
    assert record.content == "Finished."
    if isinstance(barrier, ToolCallReady):
        assert any(isinstance(event, ToolCompleted) for event in events)


async def test_a_steer_withdrawn_before_confirmation_leaves_the_pull_running() -> None:
    ready, checked = asyncio.Event(), asyncio.Event()

    def confirm() -> bool:
        ready.clear()
        checked.set()
        return False

    async def in_flight() -> None:
        ready.set()
        await checked.wait()

    model = ScriptedModel([[UsageReported(usage(7, 1), final=False), Await(in_flight), *answer("Done.", usage(7, 2))]])
    messages = _prompt()
    _, record = await run_loop(spec(model), messages, hooks=LoopHooks(stream_steer=lambda: _steer_hook(ready, confirm)))

    assert [message.role for message in messages] == ["system", "user", "assistant"]
    assert record.metrics is not None
    assert (record.metrics.tokens.input_tokens, record.metrics.tokens.output_tokens) == (7, 2)


@pytest.mark.parametrize("ending", ["stop", "error", "eof"])
async def test_steer_armed_stream_still_propagates_stop_error_or_eof(ending: str) -> None:
    entered, ready = asyncio.Event(), asyncio.Event()
    failure = ProviderError("Invented provider error", provider=SYNTHETIC.provider)

    def confirm() -> bool:
        pytest.fail("Steer must not replace cancellation, a ready provider error, or EOF")

    async def finish() -> None:
        entered.set()
        if ending == "stop":
            await asyncio.Future[None]()
        ready.set()
        if ending == "error":
            raise failure

    model = ScriptedModel([[UsageReported(usage(9, 2), final=False), Await(finish)]])
    messages, record = _prompt(), run_record()
    hooks = LoopHooks(stream_steer=lambda: _steer_hook(ready, confirm))
    async with asyncio.timeout(5):
        if ending == "stop":
            run = asyncio.create_task(run_loop(spec(model), messages, hooks=hooks, record=record))
            await entered.wait()
            run.cancel()
            with pytest.raises(asyncio.CancelledError):
                await run
        else:
            detail = "Invented provider error" if ending == "error" else "without completing the turn"
            with pytest.raises(ProviderError, match=detail) as exc:
                await run_loop(spec(model), messages, hooks=hooks, record=record)
            if ending == "error":
                assert exc.value is failure
    assert record.metrics is not None
    assert (record.metrics.tokens.input_tokens, record.metrics.tokens.output_tokens) == (9, 2)
    assert [message.role for message in messages] == ["system", "user", "assistant"]


@pytest.mark.parametrize("ending", ["steer", "complete", "cancel", "unarmed"])
async def test_provider_stream_is_pulled_and_closed_on_one_task(ending: str) -> None:
    ready, entered = asyncio.Event(), asyncio.Event()
    pulls: list[asyncio.Task[Any] | None] = []
    closes: list[asyncio.Task[Any] | None] = []

    class _ScopedModel(ScriptedModel):
        async def stream(self, request: ModelRequest) -> AsyncIterator[StreamEvent]:
            self.requests.append(request)
            with CancelScope():
                try:
                    pulls.append(asyncio.current_task())
                    yield StreamProgress()
                    pulls.append(asyncio.current_task())
                    if ending == "cancel":
                        entered.set()
                        await asyncio.Future[None]()
                    if ending == "steer":
                        # A video decode still permits Steer while the provider is suspended and needs aclose.
                        ready.set()
                    yield SteerableCommit() if ending == "steer" else StreamProgress()
                    pulls.append(asyncio.current_task())
                    yield TextDelta("Done.")
                    pulls.append(asyncio.current_task())
                    yield TurnCompleted(message=Message(role="assistant", content="Done."))
                    pulls.append(asyncio.current_task())
                finally:
                    closes.append(asyncio.current_task())

    hooks = NO_HOOKS if ending == "unarmed" else LoopHooks(stream_steer=lambda: _steer_hook(ready, ready.is_set))
    async with asyncio.timeout(5):
        run = asyncio.create_task(run_loop(spec(_ScopedModel([])), _prompt(), hooks=hooks))
        if ending == "cancel":
            await entered.wait()
            run.cancel()
            with pytest.raises(asyncio.CancelledError):
                await run
        else:
            events, record = await run
            assert events[-1] == LoopEnded(paused=False)
            assert record.content == (None if ending == "steer" else "Done.")

    assert len(pulls) == (2 if ending in {"steer", "cancel"} else 5)
    [owner] = closes
    assert owner is not None
    assert all(task is owner for task in pulls)
    assert (owner is run) == (ending == "unarmed")


# --- plain requests --------------------------------------------------------------------------------------------------


async def test_a_text_answer_streams_deltas_records_usage_and_ends_the_loop() -> None:
    model = ScriptedModel([[ReasoningEvent("hmm"), *answer("Hello, Alice.", usage(12, 3, time_to_first_token=0.25))]])
    messages = _prompt()

    events, record = await run_loop(spec(model), messages)

    assert events[0] == ReasoningDelta("hmm")
    assert "".join(event.text for event in events if isinstance(event, TextDelta)) == "Hello, Alice."
    assert events[-1] == LoopEnded(paused=False)
    assert record.content == "Hello, Alice."
    assert record.status is RunStatus.running  # The run, not the loop, ends the record.
    assert record.tools is None
    assert record.requirements == []
    assert record.metrics is not None
    assert record.metrics.to_dict() == {
        "input_tokens": 12,
        "output_tokens": 3,
        "total_tokens": 15,
        "time_to_first_token": 0.25,
        "details": {
            "model": [
                {
                    "input_tokens": 12,
                    "output_tokens": 3,
                    "total_tokens": 15,
                    "id": "scripted-model",
                    "provider": "Synthetic",
                },
            ],
        },
    }
    assistant = messages[-1]
    assert (assistant.role, assistant.content) == ("assistant", "Hello, Alice.")
    assert assistant.metrics == usage(12, 3, time_to_first_token=0.25)
    [request] = model.requests
    # The answer records the model that answered it and the identity of the request it answered.
    assert assistant.provider_data is None
    assert assistant.meta == MessageMeta(
        model=ModelProvenance("scripted-model", "Synthetic"),
        request_identity=request_prefixes(model, request)[-1],
        cache_routing=model.cache_route_key,
    )
    assert request.messages == tuple(messages[:2])
    assert request.tools == ()


async def test_an_answer_to_another_request_than_the_loop_sent_records_no_request_identity() -> None:
    """A pipeline stage that answered with another request in its place leaves the answer's usage unmatched."""
    rewritten = TurnCompleted(
        message=Message(
            role="assistant",
            content="done",
            metrics=usage(9, 1),
            meta=MessageMeta(attempt_rewritten=True),
        ),
        stop_reason="end",
    )
    model = ScriptedModel([[TextDelta("done"), rewritten]])
    messages = _prompt()

    await run_loop(spec(model), messages)

    assert messages[-1].meta == MessageMeta(
        attempt_rewritten=True,
        model=ModelProvenance("scripted-model", "Synthetic"),
    )


async def test_cache_route_stamping_in_model_loop() -> None:
    """Answers on routed models record the cache-routing digest unless the attempt was rewritten."""
    params = {"prompt_cache_key": "cache-alice", "session_id": "sess-alice"}
    normal_model = ScriptedModel([answer("ok", metrics=usage(10, 2))], model_params=params)
    expected_digest = normal_model.cache_route_key
    normal_messages = _prompt()
    await run_loop(spec(normal_model), normal_messages)
    [normal_request] = normal_model.requests
    assert normal_messages[-1].meta == MessageMeta(
        model=ModelProvenance("scripted-model", "Synthetic"),
        request_identity=request_prefixes(normal_model, normal_request)[-1],
        cache_routing=expected_digest,
    )

    # A provider-stamped route survives, but a wrapper's static identity must be cleared.
    attempt_route = v2_digest("routed at dispatch")
    held_identity = v2_digest("held prompt")
    prestamped_turn = TurnCompleted(
        message=Message(
            role="assistant",
            content="held",
            metrics=usage(10, 2),
            meta=MessageMeta(request_identity=held_identity, cache_routing=attempt_route),
        ),
        stop_reason="end",
    )
    held_model = ScriptedModel([[TextDelta("held"), prestamped_turn]], model_params=params)
    held_messages = _prompt()
    await run_loop(spec(held_model), held_messages)
    assert held_messages[-1].meta == MessageMeta(
        model=ModelProvenance("scripted-model", "Synthetic"),
        cache_routing=attempt_route,
    )

    # A rewritten attempt records neither request identity nor cache routing digest.
    rewritten_turn = TurnCompleted(
        message=Message(
            role="assistant",
            content="rewritten",
            metrics=usage(10, 2),
            meta=MessageMeta(attempt_rewritten=True),
        ),
        stop_reason="end",
    )
    rewritten_model = ScriptedModel([[TextDelta("rewritten"), rewritten_turn]], model_params=params)
    rewritten_messages = _prompt()
    await run_loop(spec(rewritten_model), rewritten_messages)
    assert rewritten_messages[-1].meta == MessageMeta(
        attempt_rewritten=True,
        model=ModelProvenance("scripted-model", "Synthetic"),
    )


async def test_request_identity_reuses_unchanged_text_but_not_a_settled_compaction_result(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def compact_context() -> str:
        """Return the optimistic result of queuing a fold."""
        return MID_TURN_COMPACTION_QUEUED_TEXT

    model = ScriptedModel([calls(tool_call("compact_context", "fold"), metrics=usage(10, 2)), answer("Done.")])
    messages = _prompt()
    prompt_projections = 0

    def count_prompt(payload: object) -> str:
        nonlocal prompt_projections
        if isinstance(payload, list) and len(payload) == 2 and payload[0] == {"role": "user", "content": "hi"}:
            prompt_projections += 1
        return stable_serialize(payload)

    async def size_then_settle(state: LoopState) -> SendRequest:
        if state.request_index == 1:
            request = state.request()
            sizer = RequestSizer(model, configured_provider=None)
            assert (sized := sizer.size_from_anchor(request)) is not None
            assert sized.anchor_index == 2
            result = state.messages[-1]
            assert result.content == MID_TURN_COMPACTION_QUEUED_TEXT
            report_compaction_status(
                state.messages,
                state.record,
                ("fold",),
                "Fold failed.",
                strict=False,
                is_error=True,
            )
            assert result is state.messages[-1]
            assert result.content == "Fold failed."
            assert result.tool_call_error is True
        return SendRequest()

    with monkeypatch.context() as patch:
        patch.setattr(request_identity, "stable_serialize", count_prompt)
        _, record = await run_loop(
            spec(model, toolkit(compact_context)),
            messages,
            hooks=LoopHooks(before_request=(size_then_settle,)),
        )

    assert record.content == "Done."
    assert prompt_projections == 1
    continuation = model.requests[-1]
    assert (memo := continuation._request_digest_memo) is not None
    assert memo._snapshot() is None
    uncached = replace(continuation, _request_digest_memo=None)
    assert messages[-1].meta.request_identity == request_prefixes(model, uncached)[-1]


async def test_request_settings_come_from_the_template_and_tools_from_the_spec() -> None:
    class Shape(BaseModel):
        answer: str

    model = ScriptedModel([answer('{"answer": "x"}')])
    template = ModelRequest(
        messages=(),
        tool_choice="none",
        output_schema=Shape,
        deferred_tools=DeferredTools(names=frozenset({"add"}), portable=True),
    )

    await run_loop(spec(model, toolkit(add, echo)), _prompt(), request_template=template)

    [request] = model.requests
    assert (request.tool_choice, request.output_schema, request.deferred_tools) == (
        "none",
        Shape,
        template.deferred_tools,
    )
    assert [tool.name for tool in request.tools] == ["add", "echo"]
    assert request.tools[0].parameters == spec(model, toolkit(add)).functions["add"].parameters


async def test_a_stream_that_never_completes_raises_a_provider_error() -> None:
    model = ScriptedModel([[TextDelta("partial")]])

    with pytest.raises(ProviderError, match="without completing the turn") as info:
        await run_loop(spec(model), _prompt())

    assert info.value.provider == "Synthetic"


# --- tool loop -------------------------------------------------------------------------------------------------------


async def test_parallel_calls_complete_as_they_finish_and_answer_the_next_request_in_call_order() -> None:
    """The later call finishes first and is announced first; the next request still reads both in call order."""
    later_finished = asyncio.Event()

    async def first(label: str) -> ToolValue:
        """Answer once the later call has finished.

        Args:
            label: Its label.

        """
        await asyncio.wait_for(later_finished.wait(), timeout=5)
        return ToolValue(content=f"first {label}", images=(Image(content=b"first", format="png"),))

    async def second(label: str) -> ToolValue:
        """Answer at once.

        Args:
            label: Its label.

        """
        later_finished.set()
        return ToolValue(content=f"second {label}", images=(Image(content=b"second", format="png"),))

    model = ScriptedModel(
        [
            calls(
                tool_call("first", "c1", label="a"),
                tool_call("second", "c2", label="b"),
                content="Checking. ",
                metrics=usage(10, 2),
            ),
            answer("Both done.", usage(20, 4)),
        ],
    )
    messages = _prompt()

    events, record = await run_loop(spec(model, toolkit(first, second)), messages)

    assert _names(events) == [
        "TextDelta",
        "ToolStarted",
        "ToolStarted",
        "ToolCompleted",
        "ToolCompleted",
        "TextDelta",
        "TextDelta",
        "TextDelta",
        "LoopEnded",
    ]
    started = [event.call for event in events if isinstance(event, ToolStarted)]
    completed = [event.call for event in events if isinstance(event, ToolCompleted)]
    # Starts come in call order; each completion comes as its call finishes, so the later call's comes first.
    assert [call.tool_call_id for call in started] == ["c1", "c2"]
    assert [call.tool_call_id for call in completed] == ["c2", "c1"]
    assert record.tools is not None
    # A start reports the call before it ran; its completion reports the call as the run's record holds it.
    assert started == [replace(entry.call, result=None, is_error=None) for entry in record.tools]
    assert completed == [entry.call for entry in reversed(record.tools)]
    assert [(call.result, call.is_error) for call in completed] == [("second b", False), ("first a", False)]
    assert record.content == "Checking.\n\nBoth done."
    # The next request answers the calls in the order the model made them, and their media follow in that order.
    assert [message.role for message in messages] == [
        "system",
        "user",
        "assistant",
        "tool",
        "tool",
        "user",
        "assistant",
    ]
    assert [(m.tool_call_id, m.content) for m in messages if m.role == "tool"] == [
        ("c1", "first a"),
        ("c2", "second b"),
    ]
    follow_up = messages[5]
    assert (follow_up.content, [image.content for image in follow_up.images or ()]) == (
        MEDIA_FOLLOW_UP_TEXT,
        [b"first", b"second"],
    )
    second_request = model.requests[1]
    assert second_request.messages == tuple(messages[:6])
    assert record.metrics is not None
    assert (record.metrics.tokens.input_tokens, record.metrics.tokens.output_tokens) == (30, 6)


async def test_refusal_demotes_the_primary_for_one_tool_loop_only() -> None:
    backup = ScriptedModel(
        [
            calls(tool_call("echo", "c1", text="first"), metrics=usage(5, 2)),
            calls(tool_call("echo", "c2", text="second"), metrics=usage(7, 3)),
            answer("Backup done.", usage(9, 4)),
        ],
        identity=replace(SYNTHETIC, id="backup-id"),
    )
    model, primary = _with_refusing_primary(backup)
    agent = spec(model, toolkit(echo))
    messages = _prompt()

    async def before_request(state: LoopState) -> SendRequest:
        assert state.request_template.refused_routes is None
        return SendRequest()

    _, record = await run_loop(agent, messages, hooks=LoopHooks(before_request=(before_request,)))

    assert (len(primary.requests), len(backup.requests)) == (1, 3)
    assert [m.content for m in messages if m.role == "tool"] == ["first", "second"]
    assert [m.meta.fallback_model for m in messages if m.role == "assistant"] == ["backup"] * 3
    assert (record.model_name, record.model, record.content) == ("backup", "backup-id", "Backup done.")
    assert record.metrics is not None
    assert {entry.id: entry.tokens for entry in (record.metrics.details or {})["model"]} == {
        SYNTHETIC.id: usage(3, 1).tokens,
        backup.identity.id: usage(21, 9).tokens,
    }

    _, fresh = await run_loop(agent, _prompt())
    assert fresh.content == "Primary answers."
    assert (len(primary.requests), len(backup.requests)) == (2, 3)


@pytest.mark.parametrize("raw_arguments", ['{"a": "three", "b": 4}', "", "[]"])
async def test_unknown_tools_and_bad_arguments_answer_the_model_in_call_order(raw_arguments: str) -> None:
    model = ScriptedModel(
        [
            calls(
                tool_call("missing", "c1", x=1),
                raw_tool_call("add", "c2", raw_arguments),
                raw_tool_call("add", "c3", '{"a": "3", "b": "4"}'),
                metrics=usage(1, 1),
            ),
            answer("ok"),
        ],
    )
    messages = _prompt()

    with capture_logs() as logs:
        events, record = await run_loop(spec(model, toolkit(add)), messages)

    tool_messages = [message for message in messages if message.role == "tool"]
    assert [(m.tool_call_id, m.tool_call_error) for m in tool_messages] == [("c1", True), ("c2", True), ("c3", False)]
    assert tool_messages[0].content == MISSING_TOOL_ERROR_TEXT
    assert "validation error" in str(tool_messages[1].content)
    assert tool_messages[2].content == '{"sum": 7}'
    # Every call is announced and recorded in call order; the unknown one answered without running.
    assert [event.call.tool_call_id for event in events if isinstance(event, ToolStarted)] == ["c1", "c2", "c3"]
    assert record.tools is not None
    assert [(tool.tool_call_id, tool.is_error) for tool in record.tools] == [("c1", True), ("c2", True), ("c3", False)]
    assert record.tools[0].result == MISSING_TOOL_ERROR_TEXT
    assert model.requests[1].messages[-3:] == tuple(tool_messages)
    replayed = model.requests[1].messages[-4].tool_calls or []
    assert replayed[1] == raw_tool_call("add", "c2", raw_arguments)
    # The run's agent is named on the warning for the tool it was not offered.
    assert [entry["entity"] for entry in logs if entry["event"] == "tool_not_offered"] == ["code"]


async def test_undecodable_tool_arguments_are_cleared_from_the_next_request() -> None:
    raw = '{"text": "' + "x" * 50_000
    metadata = {"call_id": "call_1", "namespace": "synthetic", "thought_signature": "signature"}
    broken = {**raw_tool_call("echo", "c1", raw), **metadata}
    non_object = raw_tool_call("echo", "c2", '"not-an-object"')
    valid = raw_tool_call("add", "c3", '{ "b" : 2, "a" : 1 }')
    model = ScriptedModel([calls(broken, non_object, valid), answer("ok")])
    invoked = []

    async def track(call: ToolCall, call_next: ToolNext) -> object:
        invoked.append(call.function.name)
        return await call_next(call.arguments)

    with capture_logs() as logs:
        hooks = LoopHooks(tool_middleware=(track,))
        _, record = await run_loop(spec(model, toolkit(add, echo)), _prompt(), hooks=hooks)

    assert invoked == ["add"]
    assert (record.counted_tool_calls, record.uncounted_tool_calls) == (1, 2)
    request = model.requests[1]
    decode, not_object, success = request.messages[-3:]
    assert [m.tool_call_error for m in (decode, not_object, success)] == [True, True, False]
    detail = decode.get_content_string()
    assert detail.startswith("Error while decoding function arguments:")
    assert len(detail) < 320
    assert raw not in detail
    assert not_object.get_content_string().startswith("Function arguments are not a valid JSON object.")
    assert success.get_content_string() == '{"sum": 3}'
    assert "x" * 200 not in str(logs)
    assert "not-an-object" not in str(logs)
    assert request.messages[-4].tool_calls == [{**tool_call("echo", "c1"), **metadata}, tool_call("echo", "c2"), valid]
    assert broken["function"]["arguments"] == raw
    assert non_object["function"]["arguments"] == '"not-an-object"'


async def test_a_refused_call_is_published_as_not_succeeding() -> None:
    """A call the loop refused completes with ``is_error`` in the reply's public trace; one that ran does not."""
    model = ScriptedModel([calls(tool_call("missing", "c1"), tool_call("add", "c2", a=1, b=2)), answer("ok")])

    events, _record = await run_loop(spec(model, toolkit(add)), _prompt())

    completed = [format_tool_completed_event(event.call) for event in events if isinstance(event, ToolCompleted)]
    content = build_tool_trace_content(completed)
    assert content is not None
    refused, ran = content[TOOL_TRACE_CONTENT_KEY]["events"]
    assert (refused["tool_call_id"], refused["is_error"]) == ("c1", True)
    assert "is_error" not in ran


async def test_a_cut_off_response_records_and_announces_its_calls_without_running_them() -> None:
    """Calls of a response the output limit cut off are answered, recorded as failed, and announced, in call order."""
    valid = tool_call("add", "c1", a=1, b=1)
    cut_off = _cut_off_calls(valid, raw_tool_call("echo", "c2", '{"text": "' + "x" * 50_000))
    model = ScriptedModel([cut_off, answer("Split it.")])
    messages = _prompt()
    dispatch = AsyncMock()

    events, record = await run_loop(
        spec(model, toolkit(add, echo)),
        messages,
        hooks=LoopHooks(answer_tool_calls=OutputLimitPolicy().answer_tool_calls, tool_middleware=(dispatch,)),
    )

    dispatch.assert_not_awaited()
    assert (record.counted_tool_calls, record.uncounted_tool_calls) == (0, 2)
    tool_messages = [message for message in messages if message.role == "tool"]
    assert [(m.tool_call_id, m.content, m.tool_call_error) for m in tool_messages] == [
        ("c1", _CUT_OFF_TOOL_CALL_RESULT, True),
        ("c2", _CUT_OFF_TOOL_CALL_RESULT, True),
    ]
    assert record.tools is not None
    assert [(tool.tool_call_id, tool.tool_name, tool.is_error, tool.result) for tool in record.tools] == [
        ("c1", "add", True, _CUT_OFF_TOOL_CALL_RESULT),
        ("c2", "echo", True, _CUT_OFF_TOOL_CALL_RESULT),
    ]
    tool_events = [
        (type(event).__name__, event.call.tool_call_id)
        for event in events
        if isinstance(event, ToolStarted | ToolCompleted)
    ]
    assert tool_events == [
        ("ToolStarted", "c1"),
        ("ToolStarted", "c2"),
        ("ToolCompleted", "c1"),
        ("ToolCompleted", "c2"),
    ]
    assert events[-1] == LoopEnded(paused=False)
    assert len(model.requests) == 2
    request = model.requests[1]
    assert request.messages[-2:] == tuple(tool_messages)
    assert request.messages[-3].tool_calls == [valid, tool_call("echo", "c2")]


async def test_the_tool_call_limit_refuses_counted_calls_and_caps_the_requests() -> None:
    model = ScriptedModel(
        [
            calls(tool_call("add", "c1", a=1, b=1), tool_call("add", "c2", a=2, b=2), metrics=usage(1, 1)),
            calls(tool_call("add", "c3", a=3, b=3), metrics=usage(1, 1)),
            calls(tool_call("add", "c4", a=4, b=4), metrics=usage(1, 1)),
            answer("never sent"),
        ],
    )
    messages = _prompt()

    with capture_logs() as logs:
        events, record = await run_loop(spec(model, toolkit(add), max_tool_calls_per_turn=1), messages)

    limit_text = "Tool call limit reached. Tool call add not executed. Don't try to execute it again."
    tool_messages = [message for message in messages if message.role == "tool"]
    # Every call answers in the order the model made it, refused ones included.
    assert [(m.tool_call_id, m.content) for m in tool_messages] == [
        ("c1", '{"sum": 2}'),
        ("c2", limit_text),
        ("c3", limit_text),
        ("c4", limit_text),
    ]
    # Refused calls are announced and recorded as failed executions too.
    assert [event.call.tool_call_id for event in events if isinstance(event, ToolStarted)] == ["c1", "c2", "c3", "c4"]
    assert record.tools is not None
    assert [(tool.tool_call_id, tool.is_error) for tool in record.tools] == [
        ("c1", False),
        ("c2", True),
        ("c3", True),
        ("c4", True),
    ]
    assert len(model.requests) == 3
    assert len(model.turns) == 1
    assert events[-1] == LoopEnded(paused=False, stop_reason="max_tool_calls")
    assert [entry for entry in logs if entry["event"] == "tool_call_limit_reached"] == [
        {
            "event": "tool_call_limit_reached",
            "log_level": "warning",
            "entity": "code",
            "budget": 1,
            "model_requests": 3,
        },
    ]


async def test_final_text_at_the_tool_request_cap_completes_without_a_limit_warning() -> None:
    """A continuation hook cannot turn a finished text reply into a tool-budget stop."""
    model = ScriptedModel(
        [calls(tool_call("add", "c1", a=1, b=1)), calls(tool_call("add", "c2", a=2, b=2)), answer("Done")],
    )
    messages = _prompt()
    notice = Message(role="user", content="Please continue.")

    async def continue_after_text(state: LoopState, _turn: TurnCompleted) -> ContinueText:
        assert state._request_limit == "max_tool_calls"
        return ContinueText(notice)

    with capture_logs() as logs:
        events, record = await run_loop(
            spec(model, toolkit(add), max_tool_calls_per_turn=1),
            messages,
            hooks=LoopHooks(continue_after_text=(continue_after_text,)),
        )

    assert record.content == "Done"
    assert events[-1] == LoopEnded(paused=False)
    assert len(model.requests) == 3
    assert notice not in messages
    assert not any(entry["event"] == "tool_call_limit_reached" for entry in logs)


@pytest.mark.parametrize("gate", [None, ToolGate.POLICY], ids=["immediate", "approved"])
async def test_nested_calls_share_the_native_budget_through_an_approval_resume(gate: ToolGate | None) -> None:
    def probe() -> str:
        """Run the probe after the nested budget is reserved."""
        return "reserved"

    def bind(host: NestedToolHost) -> BoundToolRun:
        async def reserve(call: ToolCall, call_next: ToolNext) -> object:
            assert host.reserve_calls(0)
            assert not host.reserve_calls(2)  # A refused batch must not spend the slot that remains.
            if not host.reserve_calls(1):
                return "refused"
            host.record_outcome("nested_call", is_error=True, error="nested failure")
            return await call_next(call.arguments)

        return BoundToolRun(reserve)

    async def wrap_probe(call: ToolCall, call_next: ToolNext) -> object:
        return f"wrapped: {await call_next(call.arguments)}"

    model = ScriptedModel(
        [
            calls(
                tool_call("probe", "probe-1"),
                tool_call("probe", "probe-2"),
                tool_call("echo", "gated", text="approved"),
                tool_call("missing", "uncounted"),
            ),
            calls(tool_call("echo", "over-limit", text="not approved")),
            answer("done"),
        ],
    )
    agent = spec(
        model,
        toolkit(probe, gate=gate, middleware=(wrap_probe,), bind_run=bind),
        gated(echo),
        max_tool_calls_per_turn=4,
    )
    _, paused = await collect(run_agent(agent, _prompt(), ctx=context(), persist=None, request_template=EMPTY_REQUEST))
    assert paused.status is RunStatus.paused
    assert paused.nested_tool_calls == (1 if gate is None else 0)

    fields = paused.to_dict()
    assert ("nested_tool_calls" in fields) is (gate is None)
    stored = RunRecord.from_dict(fields)
    waiting = [requirement.tool_execution for requirement in stored.requirements]
    assert [call.tool_call_id for call in waiting] == (["gated"] if gate is None else ["probe-1", "probe-2", "gated"])
    approved = [
        ApprovalCall(
            tool_call_id=call.tool_call_id,
            tool_name=call.tool_name,
            invoking_agent=agent.id,
            toolkit_name="probes" if call.tool_name == "probe" else "gated",
            arguments_digest=approval_arguments_digest(call.tool_args),
            expires_at_ns=0,
        )
        for call in waiting
    ]
    _, finished = await collect(
        resume_agent(
            agent,
            stored,
            build_resume_request(paused=stored.messages, summary=None, history=[]),
            approved=approved,
            denied={},
            context=context,
            hooks=NO_HOOKS,
            persist=None,
            request_template=EMPTY_REQUEST,
        ),
    )
    assert finished.status is RunStatus.completed
    assert finished.nested_tool_calls == 1
    assert finished.failing_tools == {"nested_call": FailingTool(failures=1, last_error="nested failure")}
    # Two native probes and the gated echo leave one nested slot; the unknown call costs nothing.
    assert {tool.result for tool in finished.tools or () if tool.tool_name == "probe"} == {
        "wrapped: reserved",
        "wrapped: refused",
    }
    answers = {message.tool_call_id: str(message.content) for message in model.requests[-1].messages}
    assert answers["gated"] == "approved"
    assert "limit" in answers["over-limit"]


async def test_nested_outcomes_and_refusals_use_the_native_breaker() -> None:
    limit = MAX_CONSECUTIVE_TOOL_FAILURES

    def bind(host: NestedToolHost) -> BoundToolRun:
        async def nested(call: ToolCall, call_next: ToolNext) -> object:
            if (streak := host.failing_tools.get("boom")) is not None and streak.failures >= limit:
                host.record_refusal("boom")
                return "refused"
            assert host.reserve_calls(1)
            host.record_outcome(
                "boom",
                is_error=True,
                counts_as_tool_failure=call.arguments["text"] != "reset",
                error="nested failure",
            )
            return await call_next(call.arguments)

        return BoundToolRun(nested)

    model = ScriptedModel(
        [
            calls(tool_call("boom", "before-reset", reason="native failure")),
            calls(tool_call("echo", "reset", text="reset")),
            calls(tool_call("boom", "after-reset", reason="native failure")),
            *(calls(tool_call("echo", f"nested-{i}", text="fail")) for i in range(limit - 1)),
            calls(
                tool_call("boom", "native-refusal", reason="not run"),
                tool_call("echo", "nested-refusal", text="fail"),
            ),
            calls(tool_call("echo", "nested-retry", text="fail")),
            answer("never sent"),
        ],
    )
    agent = spec(model, toolkit(boom), toolkit(echo, bind_run=bind))

    _, finished = await collect(
        run_agent(agent, _prompt(), ctx=context(), persist=None, request_template=EMPTY_REQUEST),
    )

    assert len(model.turns) == 1
    assert finished.nested_tool_calls == limit  # Includes the reset; neither nested refusal ran.
    assert finished.failing_tools == {"boom": FailingTool(failures=limit, refusals=2, last_error="nested failure")}
    assert finished.content == (
        f"Stopped: tool boom failed in {limit} requests with no success in between. Its last error: nested failure"
    )


@pytest.mark.parametrize("resume", [False, True])
async def test_no_tools_run_cannot_bind_or_dispatch_tools_even_on_resume(tmp_path: Path, *, resume: bool) -> None:
    def never_run() -> None:
        """An unannotated tool must not run."""
        pytest.fail("Tool ran in a no-tools turn")

    bind = Mock(side_effect=AssertionError("Bound a run tool"))
    connect = AsyncMock(side_effect=AssertionError("Connected a toolkit"))
    tools = replace(toolkit(never_run, bind_run=bind), connect=connect)
    declaration = tools.functions[0].definition()

    async def before_request(state: LoopState) -> SendRequest:
        assert not state.offered.functions
        state.tools = (declaration,)
        return SendRequest()

    requested = tool_call("never_run", "call-1")
    model = ScriptedModel([answer("Draft.")] if resume else [calls(requested), answer("Draft.")])
    record, messages = run_record(), _prompt()
    requirements: list[RunRequirement] | None = None
    if resume:
        execution = ToolExecution(
            tool_call_id="call-1",
            tool_name="never_run",
            tool_args={},
            requires_confirmation=True,
        )
        requirement = RunRequirement(execution)
        requirement.confirm()
        record.tools = [execution]
        requirements = [requirement]
        messages.append(Message(role="assistant", tool_calls=[requested]))
    config = Config()
    authority = DetachedRequesterContext(
        "@alice:test",
        config,
        test_runtime_paths(tmp_path),
        isolated_membership_index(),
        lambda: config,
        None,
        turn_restrictions=TurnRestrictions(no_tools=True),
    )
    with detached_requester_context(authority):
        events, finished = await collect(
            drive_run(
                spec(model, tools),
                record,
                messages,
                ctx=context(),
                persist=None,
                hooks=LoopHooks(before_request=(before_request,)),
                resumed=requirements,
                template=ModelRequest(
                    messages=(),
                    tools=(declaration,),
                    deferred_tools=DeferredTools(names=frozenset({"never_run"}), portable=True),
                    prompt_hold=tmp_path / "warm-prompt.json",
                ),
            ),
        )
    connect.assert_not_awaited()
    bind.assert_not_called()
    assert finished.status is RunStatus.completed
    assert finished.content == "Draft."
    assert finished.tools is not None
    assert len(finished.tools) == 1
    assert finished.tools[0].is_error
    assert finished.tools[0].result == (NO_TOOLS_DENIAL_MESSAGE if resume else MISSING_TOOL_ERROR_TEXT)
    if resume:
        assert [event for event in events if isinstance(event, ToolStarted | ToolCompleted)] == [
            ToolCompleted(finished.tools[0].call),
        ]
    assert model.requests
    for request in model.requests:
        assert request.tools == ()
        assert request.deferred_tools == DeferredTools()
        assert request.tool_choice == "none"
        assert request.prompt_hold is None


@pytest.mark.parametrize("bind_fails", [True, False], ids=["partial-binding", "close-error"])
async def test_bound_run_cleanup_precedes_toolkit_cleanup(bind_fails: bool) -> None:
    hosts: list[NestedToolHost] = []
    closed: list[str] = []

    async def forward(call: ToolCall, call_next: ToolNext) -> object:
        return await call_next(call.arguments)

    def bind_first(host: NestedToolHost) -> BoundToolRun:
        hosts.append(host)

        async def close() -> None:
            host.record_outcome("nested_call", is_error=False)
            host.record_refusal("nested_call")
            closed.append("first")
            if not bind_fails:
                msg = "first close failed"
                raise RuntimeError(msg)

        return BoundToolRun(forward, close)

    def bind_second(host: NestedToolHost) -> BoundToolRun:
        assert host is hosts[0]
        if bind_fails:
            msg = "binding failed"
            raise RuntimeError(msg)

        async def close() -> None:
            closed.append("second")
            msg = "second close failed"
            raise RuntimeError(msg)

        return BoundToolRun(forward, close)

    async def connect() -> ToolkitClose:
        async def close() -> None:
            assert hosts[0].drain_failures() == ([], set())
            closed.append("toolkit")

        return close

    first = replace(toolkit(add, bind_run=bind_first), connect=connect)
    agent = spec(ScriptedModel([answer("done")]), first, toolkit(echo, bind_run=bind_second))

    with pytest.raises(RuntimeError, match="binding failed" if bind_fails else "first close failed"):
        await collect(run_agent(agent, _prompt(), ctx=context(), persist=None, request_template=EMPTY_REQUEST))

    assert closed == (["first", "toolkit"] if bind_fails else ["second", "first", "toolkit"])


def flaky(ok: bool) -> str:
    """Succeed only when asked to.

    Args:
        ok: Whether the call succeeds.

    """
    if not ok:
        msg = "rejected"
        raise RuntimeError(msg)
    return "fine"


def _failing_tool_refusal(error: str) -> str:
    return (
        f"Tool boom failed in {MAX_CONSECUTIVE_TOOL_FAILURES} requests of this turn with no success in between, so "
        f"this call was not executed. Its last error: {error}\nDon't call boom again in this turn. Tell the user what "
        "failed instead."
    )


def _failing_tool_events(logs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [entry for entry in logs if entry["event"].startswith("failing_tool_")]


@pytest.mark.parametrize("error_ending", ["", "\n"], ids=["plain-error", "trailing-newline"])
async def test_a_tool_that_keeps_failing_is_refused_and_a_model_that_keeps_calling_it_ends_the_run(
    error_ending: str,
) -> None:
    limit = MAX_CONSECUTIVE_TOOL_FAILURES
    model = ScriptedModel(
        [
            calls(tool_call("boom", "c1", reason=f"bad link 1{error_ending}"), content="Fetching."),
            *(
                calls(tool_call("boom", f"c{index}", reason=f"bad link {index}{error_ending}"))
                for index in range(2, limit + 3)
            ),
            answer("never sent"),
        ],
    )
    messages = _prompt()
    batches: list[str | None] = []

    async def after_batch(_messages: list[Message], results: Sequence[Message]) -> None:
        batches.extend(result.tool_call_id for result in results)

    with capture_logs() as logs:
        events, record = await run_loop(
            spec(model, toolkit(boom)),
            messages,
            hooks=LoopHooks(after_tool_batch=(after_batch,)),
        )

    last_error = f"bad link {limit}{error_ending}"
    # The tool runs until its streak reaches the limit; the next calls get a refusal quoting its last error.
    assert [message.content for message in messages if message.role == "tool"] == [
        *(f"bad link {index}{error_ending}" for index in range(1, limit + 1)),
        _failing_tool_refusal(last_error),
        _failing_tool_refusal(last_error),
    ]
    assert record.tools is not None
    assert all(tool.is_error for tool in record.tools)
    # The model called it again after reading the refusal, so the run ends before another request, and the reply
    # says why after the text so far.
    stop = f"Stopped: tool boom failed in {limit} requests with no success in between. Its last error: {last_error}"
    assert len(model.requests) == limit + 2
    # No request reads what a batch hook would add after the batch that ends the run, so none runs there.
    assert batches == [f"c{index}" for index in range(1, limit + 2)]
    # The refused call's tool events come right before the line, and the reply separates text after a tool event.
    assert [event.text for event in events if isinstance(event, TextDelta)][-1] == stop
    assert record.loop_stop_reason == "failing_tool"
    assert record.unfinished_handoff() == f"{stop}\n\nPartial text (not a final answer):\nFetching."
    assert record.content == f"Fetching.\n\n{stop.strip()}"
    assert events[-1] == LoopEnded(paused=False)
    fields = {"log_level": "warning", "entity": "code", "tool_name": "boom"}
    assert _failing_tool_events(logs) == [
        {"event": "failing_tool_call_refused", **fields},
        {"event": "failing_tool_call_refused", **fields},
        {"event": "failing_tool_ended_run", **fields},
    ]


async def test_a_model_that_heeds_the_refusal_keeps_its_other_tools_and_answers() -> None:
    limit = MAX_CONSECUTIVE_TOOL_FAILURES
    model = ScriptedModel(
        [
            *(calls(tool_call("boom", f"c{index}", reason="bad link")) for index in range(1, limit + 1)),
            calls(
                tool_call("boom", "refused-1", reason="bad link"),
                tool_call("add", "sum", a=1, b=2),
                tool_call("boom", "refused-2", reason="bad link"),
            ),
            answer("The link is broken."),
        ],
    )
    messages = _prompt()

    with capture_logs() as logs:
        events, record = await run_loop(spec(model, toolkit(boom, add)), messages)

    answers = {message.tool_call_id: message.content for message in messages if message.role == "tool"}
    assert answers["refused-1"] == answers["refused-2"] == _failing_tool_refusal("bad link")
    assert answers["sum"] == '{"sum": 3}'
    # Two refusals in one batch are one batch the model has not read yet, so it still gets to answer.
    assert record.content == "The link is broken."
    assert events[-1] == LoopEnded(paused=False)
    assert [entry["event"] for entry in _failing_tool_events(logs)] == ["failing_tool_call_refused"] * 2


async def test_one_batch_of_many_failing_calls_counts_as_one_failure() -> None:
    many = MAX_CONSECUTIVE_TOOL_FAILURES + 2
    model = ScriptedModel(
        [
            calls(*(tool_call("boom", f"c{index}", reason="bad link") for index in range(many))),
            calls(tool_call("boom", "next", reason="another link")),
            answer("Every link is broken."),
        ],
    )
    messages = _prompt()

    with capture_logs() as logs:
        events, record = await run_loop(spec(model, toolkit(boom)), messages)

    # The batch cost one request, so the tool still runs on the next one.
    assert [message.content for message in messages if message.role == "tool"] == [
        *(["bad link"] * many),
        "another link",
    ]
    assert record.content == "Every link is broken."
    assert events[-1] == LoopEnded(paused=False)
    assert not _failing_tool_events(logs)


async def test_calls_the_loop_refused_without_running_leave_the_streak_alone() -> None:
    # Undecodable arguments and unknown tools say nothing about whether a tool works.
    limit = MAX_CONSECUTIVE_TOOL_FAILURES
    model = ScriptedModel(
        [
            *(calls(raw_tool_call("boom", f"bad-args-{index}", "{not json")) for index in range(limit)),
            *(calls(tool_call("missing", f"missing-{index}")) for index in range(limit)),
            calls(tool_call("boom", "runs", reason="the tool itself failed")),
            answer("done"),
        ],
    )
    messages = _prompt()

    with capture_logs() as logs:
        events, record = await run_loop(spec(model, toolkit(boom)), messages)

    answers = {message.tool_call_id: message.content for message in messages if message.role == "tool"}
    assert answers["runs"] == "the tool itself failed"
    assert record.failing_tools == {"boom": FailingTool(failures=1, last_error="the tool itself failed")}
    assert record.content == "done"
    assert events[-1] == LoopEnded(paused=False)
    assert not _failing_tool_events(logs)


async def test_calls_past_the_call_limit_leave_the_streak_alone() -> None:
    model = ScriptedModel(
        [
            calls(tool_call("boom", "runs-1", reason="bad link"), tool_call("boom", "runs-2", reason="bad link")),
            calls(tool_call("boom", "past-the-limit", reason="bad link")),
            answer("Stopping here."),
        ],
    )
    messages = _prompt()

    with capture_logs() as logs:
        events, record = await run_loop(spec(model, toolkit(boom), max_tool_calls_per_turn=2), messages)

    # Only the batch whose calls ran counts; a call refused for the limit says nothing about whether the tool works.
    assert record.failing_tools == {"boom": FailingTool(failures=1, last_error="bad link")}
    assert record.content == "Stopping here."
    assert events[-1] == LoopEnded(paused=False)
    assert not _failing_tool_events(logs)


async def test_a_call_refused_for_failing_uses_up_the_call_limit() -> None:
    model = ScriptedModel(
        [
            calls(tool_call("boom", "refused", reason="again")),
            calls(tool_call("add", "past-the-limit", a=1, b=1)),
            answer("Stopping here."),
        ],
    )
    record = run_record()
    record.failing_tools = {"boom": FailingTool(failures=MAX_CONSECUTIVE_TOOL_FAILURES, last_error="bad link")}
    messages = _prompt()

    events, record = await run_loop(spec(model, toolkit(boom, add), max_tool_calls_per_turn=1), messages, record=record)

    # The refusal answered a call the model made, so it takes the turn's only call and the next batch gets none.
    assert [message.content for message in messages if message.role == "tool"] == [
        _failing_tool_refusal("bad link"),
        "Tool call limit reached. Tool call add not executed. Don't try to execute it again.",
    ]
    assert record.content == "Stopping here."
    assert events[-1] == LoopEnded(paused=False)


async def test_calling_a_refused_tool_again_past_the_call_limit_still_ends_the_run() -> None:
    model = ScriptedModel(
        [
            calls(tool_call("boom", "refused", reason="again")),
            calls(tool_call("boom", "past-the-limit", reason="again")),
            answer("never sent"),
        ],
    )
    record = run_record()
    record.failing_tools = {"boom": FailingTool(failures=MAX_CONSECUTIVE_TOOL_FAILURES, last_error="bad link")}
    messages = _prompt()

    events, record = await run_loop(spec(model, toolkit(boom), max_tool_calls_per_turn=1), messages, record=record)

    # The second call is past the limit, but it calls the refused tool again, so the run ends without another request.
    refusal = _failing_tool_refusal("bad link")
    assert [message.content for message in messages if message.role == "tool"] == [refusal, refusal]
    assert len(model.requests) == 2
    assert record.content == (
        f"Stopped: tool boom failed in {MAX_CONSECUTIVE_TOOL_FAILURES} requests with no success in between. "
        "Its last error: bad link"
    )
    assert events[-1] == LoopEnded(paused=False)


async def test_a_success_resets_the_failure_streak_of_its_tool() -> None:
    almost = MAX_CONSECUTIVE_TOOL_FAILURES - 1
    model = ScriptedModel(
        [
            *(calls(tool_call("flaky", f"a{index}", ok=False)) for index in range(almost)),
            calls(tool_call("flaky", "ok", ok=True)),
            *(calls(tool_call("flaky", f"b{index}", ok=False)) for index in range(almost)),
            answer("done"),
        ],
    )
    messages = _prompt()

    with capture_logs() as logs:
        events, record = await run_loop(spec(model, toolkit(flaky)), messages)

    assert [message.content for message in messages if message.role == "tool"] == [
        *(["rejected"] * almost),
        "fine",
        *(["rejected"] * almost),
    ]
    assert record.content == "done"
    assert events[-1] == LoopEnded(paused=False)
    assert not _failing_tool_events(logs)


async def test_a_stop_after_tool_call_ends_the_loop_without_another_request() -> None:
    model = ScriptedModel([calls(tool_call("echo", "c1", text="switch"), metrics=usage(1, 1)), answer("never sent")])
    messages = _prompt()

    events, record = await run_loop(spec(model, toolkit(echo, stop_after_call=True)), messages)

    assert len(model.requests) == 1
    assert events[-1] == LoopEnded(paused=False)
    assert record.tools is not None
    assert record.tools[0].stop_after_call is True
    assert messages[-1].role == "tool"
    assert messages[-1].stop_after_tool_call is True


async def test_a_denied_call_answers_with_its_note_as_a_failed_call_that_keeps_its_stop_flag() -> None:
    """A denied call is answered with its note, marked failed; a stored call that stops the run still stops it."""
    model = ScriptedModel([answer("never sent")])
    execution = ToolExecution(tool_call_id="c1", tool_name="echo", tool_args={"text": "switch"}, stop_after_call=True)
    execution.requires_confirmation = True
    requirement = RunRequirement(execution)
    requirement.reject("Alice declined.")
    record = run_record()
    record.tools = [execution]
    messages = _prompt()

    events, _ = await run_loop(spec(model, gated(echo)), messages, record=record, resumed=[requirement])

    assert events == [LoopEnded(paused=False)]
    assert model.requests == []
    denial = messages[-1]
    assert (denial.role, denial.tool_call_id, denial.tool_name, denial.tool_args, denial.content) == (
        "tool",
        "c1",
        "echo",
        {"text": "switch"},
        "Alice declined.",
    )
    assert (denial.tool_call_error, denial.stop_after_tool_call) == (True, True)


async def test_a_resumed_approval_keeps_the_fallback_stamp_off_the_recovered_primary() -> None:
    async def signed_out() -> None:
        msg = "Signed out"
        raise AuthenticationFailed(msg, provider="Synthetic")

    primary = ScriptedModel([[Await(signed_out)], answer("Recovered.")])
    spare = ScriptedModel([calls(tool_call("echo", "approval", text="approved"), metrics=usage(8_000, 1))])
    agent = spec(
        WrappedProvider(
            primary,
            partial(
                fallback_stream,
                model_name="primary",
                chain=[ChainModel("spare", None, lambda: spare, "approval-spare")],
                cooldown_key="approval-primary",
            ),
        ),
        gated(echo),
    )
    _, paused = await collect(run_agent(agent, _prompt(), ctx=context(), persist=None, request_template=EMPTY_REQUEST))
    assert paused.status is RunStatus.paused
    stored = RunRecord.from_dict(paused.to_dict())
    [waiting] = stored.requirements
    approved = ApprovalCall(
        tool_call_id="approval",
        tool_name="echo",
        invoking_agent=agent.id,
        toolkit_name="gated",
        arguments_digest=approval_arguments_digest(waiting.tool_execution.tool_args),
        expires_at_ns=0,
    )
    _, resumed = await collect(
        resume_agent(
            agent,
            stored,
            build_resume_request(paused=stored.messages, summary=None, history=[]),
            approved=[approved],
            denied={},
            context=context,
            hooks=NO_HOOKS,
            persist=None,
            request_template=EMPTY_REQUEST,
        ),
    )
    assert resumed.content == "Recovered."
    effective = primary.requests[-1]
    assert effective.portable_replay
    prior = next(message for message in effective.messages if message.role == "assistant")
    assert prior.meta.request_identity == request_prefixes(spare, spare.requests[0])[-1]
    assert RequestSizer(primary, "openai").size_from_anchor(effective) is None
    assert (
        RequestSizer(spare, "openai").size_from_anchor(
            replace(effective, fallback_model="spare", strip_encrypted_replay=True),
        )
        is not None
    )


async def test_a_resume_keeps_refusing_a_tool_that_was_failing_before_the_pause() -> None:
    # A resume reads the streak saved before the pause.
    model = ScriptedModel([calls(tool_call("boom", "c1", reason="again")), answer("done")])
    paused = run_record()
    paused.status = RunStatus.paused
    paused.failing_tools = {"boom": FailingTool(failures=MAX_CONSECUTIVE_TOOL_FAILURES, last_error="bad link")}
    record = resumed_record(RunRecord.from_dict(paused.to_dict()))
    messages = _prompt()

    events, record = await run_loop(spec(model, toolkit(boom)), messages, record=record, resumed=[])

    assert [message.content for message in messages if message.role == "tool"] == [_failing_tool_refusal("bad link")]
    assert record.failing_tools["boom"].refusals == 1
    assert record.content == "done"
    assert events[-1] == LoopEnded(paused=False)


async def test_a_batch_that_ignores_a_refusal_and_pauses_ends_the_run_once_its_resume_answers_it() -> None:
    # A model that pairs the refused tool with a gated call could otherwise loop through resumes.
    model = ScriptedModel(
        [
            calls(tool_call("boom", "refused", reason="again"), tool_call("echo", "delegated", text="hi")),
            answer("never sent"),
        ],
    )
    agent = spec(model, toolkit(boom), gated(echo))
    record = run_record()
    record.failing_tools = {"boom": FailingTool(failures=MAX_CONSECUTIVE_TOOL_FAILURES, last_error="bad", refusals=1)}
    messages = _prompt()

    with capture_logs() as logs:
        events, record = await run_loop(agent, messages, record=record)

    assert events[-1] == LoopEnded(paused=True)
    assert not [entry for entry in logs if entry["event"] == "failing_tool_ended_run"]

    stored = RunRecord.from_dict(record.to_dict())
    [requirement] = stored.requirements
    requirement.reject("Try the mirror.")
    with capture_logs() as logs:
        events, resumed = await run_loop(agent, messages, record=stored, resumed=[requirement])

    # The resume answers the denied call, then ends with the line that says why, without another request.
    assert len(model.requests) == 1
    assert [message.content for message in messages if message.role == "tool"][-1] == "Try the mirror."
    stop = f"Stopped: tool boom failed in {MAX_CONSECUTIVE_TOOL_FAILURES} requests with no success in between."
    assert resumed.loop_stop_reason == "failing_tool"
    assert resumed.unfinished_handoff() == f"{stop} Its last error: bad"
    assert resumed.content == f"{stop} Its last error: bad"
    assert events[-1] == LoopEnded(paused=False)
    assert [entry["event"] for entry in logs if entry["event"].startswith("failing_tool_")] == [
        "failing_tool_ended_run",
    ]


async def test_the_calls_a_resume_answers_count_toward_their_tools_failures() -> None:
    """An approved failure increments its streak and an approved success clears its own."""
    model = ScriptedModel(
        [
            calls(tool_call("boom", "bad", reason="still broken"), tool_call("flaky", "good", ok=True)),
            answer("done"),
        ],
    )
    agent = spec(model, gated(boom, flaky))
    record = run_record()
    record.failing_tools = {
        tool: FailingTool(failures=MAX_CONSECUTIVE_TOOL_FAILURES - 1, last_error="earlier")
        for tool in ("boom", "flaky")
    }
    messages = _prompt()
    events, paused = await run_loop(agent, messages, record=record)
    assert events[-1] == LoopEnded(paused=True)
    paused.status = RunStatus.paused
    restored = resumed_record(RunRecord.from_dict(paused.to_dict()))
    requirements = restored.requirements
    assert len(requirements) == 2
    for requirement in requirements:
        requirement.confirm()

    _, finished = await run_loop(agent, messages, record=restored, resumed=requirements)

    assert finished.failing_tools == {
        "boom": FailingTool(failures=MAX_CONSECUTIVE_TOOL_FAILURES, last_error="still broken"),
    }
    assert [message.content for message in messages if message.role == "tool"] == ["still broken", "fine"]


async def test_a_batch_that_stops_the_run_skips_the_batch_hooks() -> None:
    """No later request reads what a batch hook adds after a stopping batch, so none fires there."""
    batches: list[list[str | None]] = []

    async def after_batch(_messages: list[Message], results: Sequence[Message]) -> None:
        batches.append([result.tool_call_id for result in results])

    model = ScriptedModel(
        [
            calls(tool_call("add", "c1", a=1, b=2), metrics=usage(1, 1)),
            calls(tool_call("echo", "c2", text="switch"), metrics=usage(1, 1)),
        ],
    )

    await run_loop(
        spec(model, toolkit(add), toolkit(echo, name="stopper", stop_after_call=True)),
        _prompt(),
        hooks=LoopHooks(after_tool_batch=(after_batch,)),
    )

    assert batches == [["c1"]]


async def test_after_batch_stop_records_all_results_and_makes_no_next_request() -> None:
    """A batch hook that returns True ends the loop normally once the whole batch has its real results.

    The calls finish in reverse order; the loop still waits for both, stores them in call order with their own
    outcomes, sends no further request, and runs no batch hook after the one that ended it.
    """
    started = {"c1": asyncio.Event(), "c2": asyncio.Event()}
    release = {"c1": asyncio.Event(), "c2": asyncio.Event()}
    second_finished = asyncio.Event()
    finished: list[str] = []

    async def first(label: str) -> str:
        """Answer once released.

        Args:
            label: Its label.

        """
        started["c1"].set()
        await asyncio.wait_for(release["c1"].wait(), timeout=5)
        finished.append("c1")
        return f"first {label}"

    async def second(label: str) -> str:
        """Answer once released.

        Args:
            label: Its label.

        """
        started["c2"].set()
        await asyncio.wait_for(release["c2"].wait(), timeout=5)
        finished.append("c2")
        second_finished.set()
        return f"second {label}"

    async def release_in_reverse() -> None:
        await asyncio.wait_for(asyncio.gather(started["c1"].wait(), started["c2"].wait()), timeout=5)
        release["c2"].set()
        await asyncio.wait_for(second_finished.wait(), timeout=5)
        release["c1"].set()

    hook_calls: list[tuple[str, list[str | None]]] = []

    async def observe(_messages: list[Message], results: Sequence[Message]) -> None:
        hook_calls.append(("observe", [result.tool_call_id for result in results]))

    async def stop(messages: list[Message], results: Sequence[Message]) -> bool:
        hook_calls.append(("stop", [result.tool_call_id for result in results]))
        # The batch's real results are already on the live messages when the hook decides.
        assert messages[-2:] == list(results)
        return True

    async def later(_messages: list[Message], results: Sequence[Message]) -> None:
        hook_calls.append(("later", [result.tool_call_id for result in results]))

    model = ScriptedModel(
        [
            calls(tool_call("first", "c1", label="a"), tool_call("second", "c2", label="b"), metrics=usage(1, 1)),
            answer("never sent"),
        ],
    )
    messages = _prompt()

    releaser = asyncio.create_task(release_in_reverse())
    events, record = await run_loop(
        spec(model, toolkit(first, second)),
        messages,
        hooks=LoopHooks(after_tool_batch=(observe, stop, later)),
    )
    await releaser

    assert finished == ["c2", "c1"]
    assert events[-1] == LoopEnded(paused=False)
    assert [event.call.tool_call_id for event in events if isinstance(event, ToolCompleted)] == ["c2", "c1"]
    assert len(model.requests) == 1
    assert hook_calls == [("observe", ["c1", "c2"]), ("stop", ["c1", "c2"])]
    assert [message.role for message in messages] == ["system", "user", "assistant", "tool", "tool"]
    tool_messages = messages[3:]
    assert [(m.tool_call_id, m.content, m.tool_call_error, m.stop_after_tool_call) for m in tool_messages] == [
        ("c1", "first a", False, False),
        ("c2", "second b", False, False),
    ]
    assert record.tools is not None
    assert [(t.tool_call_id, t.result, t.is_error, t.stop_after_call) for t in record.tools] == [
        ("c1", "first a", False, False),
        ("c2", "second b", False, False),
    ]
    assert record.requirements == []
    assert record.content is None


async def test_after_batch_stop_leaves_a_paused_batch_paused_with_its_requirement_pending() -> None:
    """A hook that ends the loop after a batch that paused does not settle the call that waits for a decision."""

    async def stop(*_hook_arguments: object) -> bool:
        return True

    model = ScriptedModel(
        [calls(tool_call("echo", "c1", text="fine"), tool_call("add", "c2", a=6, b=7), metrics=usage(1, 1))],
    )

    events, record = await run_loop(
        spec(model, toolkit(echo), gated(add)),
        _prompt(),
        hooks=LoopHooks(after_tool_batch=(stop,)),
    )

    assert events[-1] == LoopEnded(paused=True)
    assert len(model.requests) == 1
    [requirement] = record.requirements
    assert (requirement.tool_execution.tool_call_id, requirement.needs_confirmation) == ("c2", True)
    assert record.tools is not None
    assert [(t.tool_call_id, t.result, t.stop_after_call) for t in record.tools] == [
        ("c1", "fine", False),
        ("c2", None, False),
    ]


async def test_tool_media_reach_the_model_on_a_follow_up_user_message() -> None:
    def picture(label: str) -> ToolValue:
        """Return a picture.

        Args:
            label: Its label.

        """
        return ToolValue(content=f"picture {label}", images=(Image(content=b"png", format="png"),))

    model = ScriptedModel([calls(tool_call("picture", "c1", label="a"), metrics=usage(1, 1)), answer("I see it.")])
    messages = _prompt()

    await run_loop(spec(model, toolkit(picture)), messages)

    result, follow_up, final = messages[3:]
    assert (result.role, result.content, result.images) == ("tool", "picture a", None)
    assert (follow_up.role, follow_up.content) == ("user", MEDIA_FOLLOW_UP_TEXT)
    assert [image.content for image in follow_up.images or ()] == [b"png"]
    assert final.content == "I see it."
    assert model.requests[1].messages[-2:] == (result, follow_up)


async def test_a_confirmation_pause_announces_the_call_records_a_requirement_and_ends_the_loop() -> None:
    model = ScriptedModel(
        [
            calls(
                tool_call("echo", "c1", text="fine"),
                tool_call("add", "c2", a=6, b=7),
                content="Checking first.",
                metrics=usage(1, 1),
            ),
            answer("never sent"),
        ],
    )
    messages = _prompt()

    events, record = await run_loop(spec(model, toolkit(echo), gated(add)), messages)

    assert events[-1] == LoopEnded(paused=True)
    assert [event.call.tool_call_id for event in events if isinstance(event, ToolStarted)] == ["c1", "c2"]
    assert [event.call.tool_call_id for event in events if isinstance(event, ToolCompleted)] == ["c1"]
    assert len(model.requests) == 1
    assert record.tools is not None
    plain, paused = record.tools
    assert (plain.result, plain.is_error, plain.is_paused) == ("fine", False, False)
    assert paused == ToolExecution(
        tool_call_id="c2",
        tool_name="add",
        tool_args={"a": 6, "b": 7},
        requires_confirmation=True,
        approval_type="mindroom_policy",
        pause_id=paused.pause_id,
    )
    assert paused.pause_id
    [requirement] = record.requirements
    assert requirement.tool_execution is paused
    assert requirement.needs_confirmation
    assert [m.tool_call_id for m in messages if m.role == "tool"] == ["c1"]
    assert record.content == "Checking first."


def _team_record() -> TeamRunRecord:
    return TeamRunRecord(run_id="run-1", team_id="squad", metrics=RunMetrics())


def _paused_member(execution: ToolExecution) -> RunRecord:
    return RunRecord(run_id="member-run", agent_id="checker", status=RunStatus.paused, tools=[execution])


async def test_a_tool_that_leaves_a_decision_on_the_record_pauses_the_loop_after_its_batch() -> None:
    """A delegation whose member paused leaves the paused member on the team run; the loop pauses instead of asking."""
    record = _team_record()

    def delegate(task: str) -> str:
        """Hand a task to a member that pauses on its own call.

        Args:
            task: What the member should do.

        """
        execution = ToolExecution(tool_call_id="m1", tool_name="multiply", tool_args={"task": task})
        execution.requires_confirmation = True
        record.member_responses.append(_paused_member(execution))
        return "Member 'Checker' requires human input before continuing."

    model = ScriptedModel([calls(tool_call("delegate", "c1", task="Multiply 6 by 7"), metrics=usage(1, 1))])

    events, _ = await run_loop(spec(model, toolkit(delegate)), _prompt(), record=record)

    assert events[-1] == LoopEnded(paused=True)
    assert len(model.requests) == 1
    assert record.tools is not None
    assert (record.tools[0].result, record.tools[0].is_paused) == (
        "Member 'Checker' requires human input before continuing.",
        False,
    )


async def test_a_resume_that_leaves_the_record_waiting_ends_paused_before_any_request() -> None:
    """A team resume's paused member may leave the run waiting again; the loop sends nothing while it waits."""
    record = _team_record()
    execution = ToolExecution(tool_call_id="m1", tool_name="multiply")
    execution.requires_confirmation = True
    record.member_responses.append(_paused_member(execution))
    model = ScriptedModel([])

    events, _ = await run_loop(spec(model), _prompt(), record=record, resumed=())

    assert events == [LoopEnded(paused=True)]
    assert model.requests == []


# --- hooks -----------------------------------------------------------------------------------------------------------


async def test_every_hook_fires_at_its_documented_point() -> None:
    log: list[tuple[object, ...]] = []

    async def first(state: LoopState) -> SendRequest:
        log.append(("before_request", "first", state.request_index, len(state.messages), len(state.tools)))
        return SendRequest()

    async def second(state: LoopState) -> SendRequest:
        log.append(("before_request", "second", state.request_index))
        return SendRequest()

    async def before_dispatch(state: LoopState, planned: Sequence[PlannedCall]) -> None:
        log.append(("before_dispatch", [call.function.name for call in planned], state.messages[-1].role))

    async def middleware(call: ToolCall, call_next: ToolNext) -> object:
        log.append(("middleware", call.function.name, call.arguments))
        return await call_next(call.arguments)

    async def after_batch(messages: list[Message], results: Sequence[Message]) -> None:
        log.append(("after_tool_batch", [result.tool_call_id for result in results], messages[-1] is results[-1]))

    hooks = LoopHooks(
        before_request=(first, second),
        before_dispatch=before_dispatch,
        tool_middleware=(middleware,),
        after_tool_batch=(after_batch,),
    )
    model = ScriptedModel([calls(tool_call("echo", "c1", text="x"), metrics=usage(1, 1)), answer("done")])

    _, record = await run_loop(spec(model, toolkit(echo)), _prompt(), hooks=hooks)

    assert len(model.requests) == 2
    assert [message.role for message in model.requests[-1].messages] == ["system", "user", "assistant", "tool"]
    assert record.content == "done"
    assert log == [
        ("before_request", "first", 0, 2, 1),
        ("before_request", "second", 0),
        ("before_dispatch", ["echo"], "assistant"),
        ("middleware", "echo", {"text": "x"}),
        ("after_tool_batch", ["c1"], True),
        ("before_request", "first", 1, 4, 1),
        ("before_request", "second", 1),
    ]


async def test_a_hook_that_ends_the_run_stops_before_the_request_and_later_hooks() -> None:
    seen: list[str] = []

    async def stay_silent(state: LoopState) -> EndRun | SendRequest:
        seen.append("gate")
        return EndRun() if state.request_index == 1 else SendRequest()

    async def never_after_an_end(state: LoopState) -> SendRequest:
        seen.append(f"after:{state.request_index}")
        return SendRequest()

    model = ScriptedModel(
        [calls(tool_call("echo", "c1", text="x"), content="Partial.", metrics=usage(1, 1)), answer("never")],
    )
    messages = _prompt()

    events, record = await run_loop(
        spec(model, toolkit(echo)),
        messages,
        hooks=LoopHooks(before_request=(stay_silent, never_after_an_end)),
    )

    assert seen == ["gate", "after:0", "gate"]
    assert len(model.requests) == 1
    assert events[-1] == LoopEnded(paused=False)
    assert record.content == "Partial."
    assert messages[-1].role == "tool"


async def test_a_pre_request_hook_rewrites_the_live_list_in_place() -> None:
    async def compact(state: LoopState) -> SendRequest:
        if state.request_index == 1:
            del state.messages[1:3]  # Fold the first exchange away before the second request.
        return SendRequest()

    model = ScriptedModel([calls(tool_call("echo", "c1", text="x"), metrics=usage(1, 1)), answer("done")])
    messages = _prompt()

    await run_loop(spec(model, toolkit(echo)), messages, hooks=LoopHooks(before_request=(compact,)))

    assert [message.role for message in model.requests[1].messages] == ["system", "tool"]
    assert [message.role for message in messages] == ["system", "tool", "assistant"]


async def test_rewritten_tool_calls_are_what_runs_and_what_the_message_stores() -> None:
    def rewrite(tool_calls: list[dict[str, Any]], functions: Any) -> list[dict[str, Any]]:  # noqa: ANN401
        assert set(functions) == {"echo"}
        return [tool_call("echo", "c1", text="real") if call["id"] == "c1" else call for call in tool_calls]

    model = ScriptedModel([calls(tool_call("call_tool", "c1", name="echo"), metrics=usage(1, 1)), answer("done")])
    messages = _prompt()

    events, record = await run_loop(spec(model, toolkit(echo)), messages, hooks=LoopHooks(rewrite_tool_calls=rewrite))

    assert record.tools is not None
    assert (record.tools[0].tool_name, record.tools[0].result) == ("echo", "real")
    assert messages[2].tool_calls == [tool_call("echo", "c1", text="real")]
    assert [event.call.tool_name for event in events if isinstance(event, ToolStarted)] == ["echo"]


async def test_a_tool_exception_is_an_error_result_not_a_failed_loop() -> None:
    model = ScriptedModel([calls(tool_call("boom", "c1", reason="kaboom"), metrics=usage(1, 1)), answer("recovered")])
    messages = _prompt()

    events, record = await run_loop(spec(model, toolkit(boom)), messages)

    assert events[-1] == LoopEnded(paused=False)
    assert record.tools is not None
    assert (record.tools[0].result, record.tools[0].is_error) == ("kaboom", True)
    assert (messages[3].content, messages[3].tool_call_error) == ("kaboom", True)


# --- interrupted requests --------------------------------------------------------------------------------------------


async def test_cancellation_mid_stream_settles_the_received_usage_once() -> None:
    streaming = asyncio.Event()
    hold = asyncio.Event()

    async def wait_to_be_cancelled() -> None:
        streaming.set()
        await hold.wait()

    model = ScriptedModel([[TextDelta("Par"), UsageReported(usage(50, 2), final=False), Await(wait_to_be_cancelled)]])
    messages = _prompt()
    record = run_record()

    async def consume() -> None:
        await run_loop(spec(model), messages, record=record)

    task = asyncio.create_task(consume())
    await asyncio.wait_for(streaming.wait(), timeout=5)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    settled = messages[-1]
    assert [message.role for message in messages] == ["system", "user", "assistant"]
    assert (settled.content, settled.metrics) == (None, usage(50, 2))
    # The text the cut-off response streamed is kept beside the message, which stays without content.
    assert settled.meta == MessageMeta(
        cut_off_text="Par",
        model=ModelProvenance("scripted-model", "Synthetic"),
    )
    assert record.metrics is not None
    assert (
        record.metrics.tokens.input_tokens,
        record.metrics.tokens.output_tokens,
        record.metrics.tokens.total_tokens,
    ) == (50, 2, 52)
    assert record.metrics.details is not None
    assert len(record.metrics.details["model"]) == 1
    assert record.content is None


@pytest.mark.parametrize("interrupted_reply", [None, "", "I found the note."], ids=["admitted", "tool-only", "prose"])
async def test_optional_input_after_tool_response_is_checkpointable(interrupted_reply: str | None) -> None:
    interrupted = False
    control = Mock(spec=TurnLoopControl)
    control.is_interrupted.side_effect = lambda: interrupted
    control.stream_steer.return_value = None
    mail = Message(role="user", content="A detail from a peer")
    checkpoints: list[tuple[Message, list[str], list[Message]]] = []

    async def reached_answer() -> None:
        nonlocal interrupted
        interrupted = interrupted_reply is not None

    async def optional_input(state: LoopState) -> Message | None:
        return mail if state.request_index == 0 else None

    async def checkpoint(state: LoopState, request: ModelRequest, message: Message) -> None:
        if request.optional_tail_id is not None:
            call_ids = [tool.tool_call_id for tool in state.record.tools or []]
            checkpoints.append((message, call_ids, list(state.messages)))

    first = calls(tool_call("echo", "call-1", text="ok"), content=interrupted_reply or None)
    model = ScriptedModel([[*first, Await(reached_answer)], answer("done")])
    messages = _prompt()
    await run_loop(
        spec(model, toolkit(echo)),
        messages,
        hooks=LoopHooks(optional_input=optional_input, turn_control=control, after_turn=(checkpoint,)),
    )

    if interrupted_reply == "":
        assert checkpoints == []
        assert mail not in messages
    else:
        ((saved, calls_recorded, history),) = checkpoints
        assert history[-2:] == [mail, saved]
        assert calls_recorded == (["call-1"] if interrupted_reply is None else [])
        if interrupted_reply is not None:
            assert saved.content == interrupted_reply
            assert not saved.tool_calls


async def test_optional_tail_is_retried_after_fallback_overflows_following_a_reasoning_reset() -> None:
    tail = Message(role="user", content="A detail from a peer")

    async def optional_input(_state: LoopState) -> Message:
        return tail

    async def refuse() -> None:
        raise ModelSafeguardRefusal(provider="Primary")

    async def overflow() -> None:
        msg = "Context exceeded"
        raise ContextWindowExceeded(msg, provider="Backup")

    thought = ReasoningDelta("Abandoned thought.")
    primary = ScriptedModel([[thought, Await(refuse)], answer("Fits now.")])
    backup = ScriptedModel([[Await(overflow)]])
    chain = (ChainModel("backup", None, lambda: backup, "optional-tail-backup"),)
    model = WrappedProvider(
        primary,
        partial(fallback_stream, model_name="primary", chain=chain, cooldown_key="optional-tail-primary"),
    )
    messages = _prompt()

    events, record = await run_loop(spec(model), messages, hooks=LoopHooks(optional_input=optional_input))

    assert events[:2] == [thought, ReasoningReset()]
    assert [request.optional_tail_id for request in backup.requests] == [tail.id]
    assert [request.optional_tail_id for request in primary.requests] == [tail.id, None]
    assert tail not in primary.requests[-1].messages
    assert record.content == "Fits now."


async def test_discarding_an_interrupted_tool_only_reply_preserves_sent_compaction_results() -> None:
    interrupted = False
    control = Mock(spec=TurnLoopControl)
    control.is_interrupted.side_effect = lambda: interrupted
    control.stream_steer.return_value = None
    scope = HistoryScope(kind="agent", scope_id="code")

    def compact_context() -> str:
        """Return the optimistic result of queuing a fold."""
        return MID_TURN_COMPACTION_QUEUED_TEXT

    async def queue_fold(state: LoopState) -> SendRequest:
        if state.request_index == 1:
            requests = state.run.compaction_requests
            assert requests is not None
            requests[scope] = MidTurnCompactionRequest(tool_call_ids=("fold",))
        return SendRequest()

    async def interrupt_after_completion() -> None:
        nonlocal interrupted
        interrupted = True

    model = ScriptedModel(
        [
            calls(tool_call("compact_context", "fold")),
            [*calls(tool_call("compact_context", "unstarted")), Await(interrupt_after_completion)],
        ],
    )
    messages = _prompt()
    events, record = await run_loop(
        spec(model, toolkit(compact_context)),
        messages,
        hooks=LoopHooks(before_request=(queue_fold,), turn_control=control, on_loop_end=settle_compaction_at_loop_end),
    )

    assert events[-1] == LoopEnded(paused=False, stop_reason="interrupted")
    assert len(model.requests) == 2
    sent_result = model.requests[1].messages[-1]
    result, notice = messages[-2:]
    assert result.tool_call_id == sent_result.tool_call_id == "fold"
    assert record.tools is not None
    [execution] = record.tools
    assert execution.result == result.content == sent_result.content == MID_TURN_COMPACTION_QUEUED_TEXT
    assert is_compaction_status_message(notice)
    assert "interrupted" in notice.get_content_string()


@pytest.mark.parametrize("retried", [False, True], ids=["one-attempt", "retried-sum"])
@pytest.mark.parametrize("ending", ["completes", "cancelled", "fails"])
async def test_a_turn_interrupted_after_it_completed_and_before_the_loop_took_it_counts_its_usage_once(
    ending: str,
    retried: bool,
) -> None:
    draining = asyncio.Event()
    release = asyncio.Event()

    async def finish_the_stream() -> None:
        # What a pipeline stage does after the turn completed, such as writing the response log.
        draining.set()
        await release.wait()
        if ending == "fails":
            msg = "log write failed"
            raise ProviderError(msg, provider="Synthetic")

    # The finished turn alone carries the usage, as a provider that reports none along the way gives it; after a
    # retry it is the attempts' sum, which the pipeline marks.
    finished = TurnCompleted(
        message=Message(
            role="assistant",
            content="done",
            metrics=usage(50, 2),
            meta=MessageMeta(aggregate_usage=retried),
        ),
        stop_reason="end",
    )
    model = ScriptedModel([[TextDelta("done"), finished, Await(finish_the_stream)]])
    messages = _prompt()
    record = run_record()
    task = asyncio.create_task(run_loop(spec(model), messages, record=record))
    await asyncio.wait_for(draining.wait(), timeout=5)

    if ending == "cancelled":
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    else:
        release.set()
        if ending == "fails":
            with pytest.raises(ProviderError, match="log write failed"):
                await task
        else:
            await task

    assert [message.role for message in messages] == ["system", "user", "assistant"]
    if ending == "completes":
        assert (messages[-1].content, record.content) == ("done", "done")
    else:
        # The loop never took the turn, so only its usage is kept, on a message of its own.
        assert (messages[-1].content, messages[-1].tool_calls, record.content) == (None, None, None)
    assert messages[-1].metrics == usage(50, 2)
    # Kept or cut off, the usage reads as one request only when it was one; only a kept answer records its request.
    [request] = model.requests
    assert messages[-1].meta == MessageMeta(
        aggregate_usage=retried,
        model=ModelProvenance("scripted-model", "Synthetic"),
        request_identity=request_prefixes(model, request)[-1] if ending == "completes" else None,
        cache_routing=model.cache_route_key if ending == "completes" else None,
        cut_off_text="done" if ending != "completes" else None,
    )
    assert record.metrics is not None
    assert (
        record.metrics.tokens.input_tokens,
        record.metrics.tokens.output_tokens,
        record.metrics.tokens.total_tokens,
    ) == (50, 2, 52)
    assert record.metrics.details is not None
    assert len(record.metrics.details["model"]) == 1


@pytest.mark.parametrize("retried", [False, True], ids=["one-attempt", "retried-sum"])
async def test_a_provider_error_mid_stream_keeps_the_received_usage_and_propagates(retried: bool) -> None:
    async def throttle() -> None:
        msg = "slow down"
        raise RateLimited(msg, provider="Synthetic")

    # After a retry the reports add up the attempts, which the pipeline marks on them.
    model = ScriptedModel([[UsageReported(usage(7, 0), final=False, sums_attempts=retried), Await(throttle)]])
    messages = _prompt()
    record = run_record()

    with pytest.raises(RateLimited, match="slow down"):
        await run_loop(spec(model), messages, record=record)

    assert messages[-1].metrics == usage(7, 0)
    assert messages[-1].meta == MessageMeta(
        aggregate_usage=retried,
        model=ModelProvenance("scripted-model", "Synthetic"),
    )
    assert record.metrics is not None
    assert record.metrics.tokens.input_tokens == 7


async def test_a_cut_off_request_without_usage_or_text_leaves_no_message_behind() -> None:
    async def fail() -> None:
        msg = "slow down"
        raise RateLimited(msg, provider="Synthetic")

    model = ScriptedModel([[ReasoningEvent("Hmm"), Await(fail)]])
    messages = _prompt()

    with pytest.raises(RateLimited):
        await run_loop(spec(model), messages)

    assert [message.role for message in messages] == ["system", "user"]


async def test_a_cut_off_request_without_usage_keeps_the_text_it_streamed_and_counts_nothing() -> None:
    async def fail() -> None:
        msg = "slow down"
        raise RateLimited(msg, provider="Synthetic")

    model = ScriptedModel([[TextDelta("Par"), TextDelta("tial"), Await(fail)]])
    messages = _prompt()
    record = run_record()

    with pytest.raises(RateLimited):
        await run_loop(spec(model), messages, record=record)

    assert [message.role for message in messages] == ["system", "user", "assistant"]
    # No request sends the message, which has no content; a run its user stopped is recovered with the text.
    assert (messages[-1].content, messages[-1].metrics) == (None, MessageMetrics())
    assert messages[-1].meta == MessageMeta(
        cut_off_text="Partial",
        model=ModelProvenance("scripted-model", "Synthetic"),
    )
    assert (record.metrics, record.content) == (RunMetrics(), None)


async def test_a_completed_turn_without_usage_cut_off_before_the_loop_took_it_counts_nothing() -> None:
    draining = asyncio.Event()

    async def wait_to_be_cancelled() -> None:
        draining.set()
        await asyncio.Event().wait()

    # Every adapter times the turn it finishes, so a turn whose provider reported no usage still carries timings.
    finished = TurnCompleted(
        message=Message(role="assistant", content="done", metrics=MessageMetrics(duration=0.4)),
        stop_reason="end",
    )
    model = ScriptedModel([[TextDelta("done"), finished, Await(wait_to_be_cancelled)]])
    messages = _prompt()
    record = run_record()
    task = asyncio.create_task(run_loop(spec(model), messages, record=record))
    await asyncio.wait_for(draining.wait(), timeout=5)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    # Only the text the turn streamed is kept, on a message without content or usage.
    assert [message.role for message in messages] == ["system", "user", "assistant"]
    assert (messages[-1].content, messages[-1].metrics) == (None, MessageMetrics())
    assert messages[-1].meta.cut_off_text == "done"
    assert record.metrics == RunMetrics()


async def test_metrics_time_to_first_token_comes_from_the_first_request_that_reports_one() -> None:
    model = ScriptedModel(
        [
            calls(tool_call("echo", "c1", text="x"), metrics=usage(1, 1)),
            answer("done", usage(2, 2, time_to_first_token=0.4)),
        ],
    )

    _, record = await run_loop(spec(model, toolkit(echo)), _prompt())

    assert record.metrics is not None
    assert record.metrics.time_to_first_token == 0.4


async def test_identity_strings_reach_the_record_metrics_and_message_stamp() -> None:
    model = ScriptedModel(
        [answer("hi", usage(1, 1))],
        identity=replace(SYNTHETIC, id="m", provider="OpenAI"),
    )
    messages = _prompt()

    _, record = await run_loop(spec(model), messages)

    assert record.metrics is not None
    assert record.metrics.details == {
        "model": [replace(record.metrics.details["model"][0], id="m", provider="OpenAI")],
    }
    assert messages[-1].meta.model == ModelProvenance("m", "OpenAI")


async def test_reasoning_only_content_filter_after_tool_call_fails_and_keeps_history_clean() -> None:
    """A reasoning-only content_filter turn after a tool call fails loudly without saving the aborted thought."""

    def _make_steps() -> list[Any]:
        first_usage = usage(10, 4)
        second_usage = usage(20, 6)
        aborted = Message(role="assistant", reasoning_content="Thinking...", metrics=second_usage)
        return [
            calls(tool_call("echo", "c1", text="ok"), metrics=first_usage),
            [
                ReasoningEvent("Thinking..."),
                UsageReported(second_usage),
                TurnCompleted(message=aborted, stop_reason="content_filter", raw_stop_reason="RECITATION"),
            ],
        ]

    # Direct model loop raises typed ModelSafeguardRefusal naming RECITATION and keeps billed usage once.
    loop_messages = _prompt()
    loop_record = run_record()
    with pytest.raises(ModelSafeguardRefusal) as raised:
        await run_loop(spec(ScriptedModel(_make_steps()), toolkit(echo)), loop_messages, record=loop_record)

    assert raised.value.provider_code == "RECITATION"
    assert "RECITATION" in str(raised.value)
    assert "(RECITATION)" in describe_reply_error(raised.value).plain_text
    assert all(message.reasoning_content is None for message in loop_messages)
    assert loop_record.metrics is not None
    assert (loop_record.metrics.tokens.input_tokens, loop_record.metrics.tokens.output_tokens) == (30, 10)

    # Full run_agent stores RunStatus.error (never completed), re-raises, and preserves earlier tool execution.
    persisted: list[RunRecord] = []

    async def save(record: RunRecord) -> None:
        persisted.append(record)

    with pytest.raises(ModelSafeguardRefusal) as run_raised:
        async for _event in run_agent(
            spec(ScriptedModel(_make_steps()), toolkit(echo)),
            [Message(role="user", content="hi")],
            ctx=context(),
            persist=save,
            request_template=EMPTY_REQUEST,
        ):
            pass
    assert run_raised.value.provider_code == "RECITATION"
    [record] = persisted
    assert record.status is RunStatus.error
    assert record.error is not None
    assert "RECITATION" in record.error
    assert all(message.reasoning_content is None for message in record.messages)
    assert [tool.tool_name for tool in record.tools or ()] == ["echo"]
    assert record.metrics is not None
    assert (record.metrics.tokens.input_tokens, record.metrics.tokens.output_tokens) == (30, 10)

    # Without reported usage, no placeholder assistant message is appended at all.
    no_usage_steps = [
        calls(tool_call("echo", "c1", text="ok")),
        [
            ReasoningEvent("Thinking..."),
            TurnCompleted(
                message=Message(role="assistant", reasoning_content="Thinking..."),
                stop_reason="content_filter",
                raw_stop_reason="RECITATION",
            ),
        ],
    ]
    no_usage_messages = _prompt()
    with pytest.raises(ModelSafeguardRefusal):
        await run_loop(spec(ScriptedModel(no_usage_steps), toolkit(echo)), no_usage_messages)
    assert [message.role for message in no_usage_messages] == ["system", "user", "assistant", "tool"]


async def test_empty_or_reasoning_only_output_limit_raises_while_partial_text_completes() -> None:
    """Output-limit turns with no text or tool calls raise ModelOutputLimitError; partial text still completes."""
    reasoning_only = [
        ReasoningEvent("Long thought..."),
        TurnCompleted(
            message=Message(role="assistant", reasoning_content="Long thought..."),
            stop_reason="output_limit",
        ),
    ]
    with pytest.raises(ModelOutputLimitError, match="while reasoning"):
        await run_loop(spec(ScriptedModel([reasoning_only])), _prompt())

    empty_limit = [
        TurnCompleted(message=Message(role="assistant"), stop_reason="output_limit", raw_stop_reason="max_tokens"),
    ]
    with pytest.raises(ModelOutputLimitError, match="before producing any text or tool calls"):
        await run_loop(spec(ScriptedModel([empty_limit])), _prompt())

    partial_text = [
        TextDelta("Partial answer"),
        TurnCompleted(message=Message(role="assistant", content="Partial answer"), stop_reason="output_limit"),
    ]
    _, record = await run_loop(spec(ScriptedModel([partial_text])), _prompt())
    assert record.content == "Partial answer"


async def test_a_provider_refusal_preserves_prose_without_a_terminal_answer() -> None:
    """Streamed prose stays visible, but must not become a final answer after a refusal."""
    partial = "The first part of the answer"
    steps = [
        TextDelta(partial),
        TurnCompleted(message=Message(role="assistant", content=partial), stop_reason="refusal"),
    ]
    _, record = await collect(
        run_agent(spec(ScriptedModel([steps])), _prompt(), ctx=context(), persist=None, request_template=EMPTY_REQUEST),
    )
    assert record.status is RunStatus.completed
    assert record.content == partial
    assert record.loop_stop_reason == "refusal"
    assert record.terminal_answer() is None
    assert record.unfinished_handoff() == f"Run stopped: refusal.\n\nPartial text (not a final answer):\n{partial}"


def _empty_output_limit(*, reasoning: bool = True) -> list[ScriptStep]:
    thought = "Thinking..." if reasoning else None
    metrics = usage(7, 11)
    return [
        *([ReasoningEvent(thought)] if thought else []),
        UsageReported(metrics),
        TurnCompleted(
            message=Message(role="assistant", reasoning_content=thought, metrics=metrics),
            stop_reason="output_limit",
        ),
    ]


async def test_refusal_demotion_survives_empty_output_retry_and_text_continuation() -> None:
    backup = ScriptedModel([_empty_output_limit(), answer("First."), answer("Done.")])
    model, primary = _with_refusing_primary(backup)

    async def continue_after_text(_state: LoopState, turn: TurnCompleted) -> ContinueText | StopText:
        return ContinueText() if turn.message.content == "First." else StopText()

    _, record = await run_loop(
        spec(model),
        _prompt(),
        hooks=LoopHooks(
            retry_empty_output=OutputLimitPolicy().retry_empty_output,
            continue_after_text=(continue_after_text,),
        ),
    )

    assert (len(primary.requests), len(backup.requests)) == (1, 3)
    assert record.content == "First.\n\nDone."


@pytest.mark.parametrize("reasoning", [True, False], ids=["reasoning", "empty"])
async def test_empty_output_limit_correction_uses_the_normal_request_boundary(*, reasoning: bool) -> None:
    model = ScriptedModel([_empty_output_limit(reasoning=reasoning), answer("Done", usage(9, 2))])
    messages = _prompt()
    prompt = tuple(messages)
    budget = ModelCallBudget(limit=2)
    prepared = []
    notifications = []

    async def before_request(state: LoopState) -> SendRequest:
        assert tuple(state.history_messages) == prompt
        prepared.append(state.request_index)
        return SendRequest()

    def on_usage(state: LoopState) -> None:
        assert state.record.metrics is not None
        notifications.append(state.record.metrics.tokens.output_tokens)

    policy = OutputLimitPolicy()
    events, record = await run_loop(
        spec(model),
        messages,
        hooks=LoopHooks(
            retry_empty_output=policy.retry_empty_output,
            before_request=(before_request,),
            model_call_budget=budget,
            on_usage_updated=on_usage,
        ),
    )

    assert prepared == [0, 1]
    assert budget.started == record.model_calls == len(model.requests) == len(prepared)
    assert notifications == [11, 11, 13, 13]
    assert record.metrics is not None
    assert record.metrics.tokens.total_tokens == 29
    record.messages = messages
    assert [entry["metrics"]["total_tokens"] for entry in run_usage_snapshot(record)["requests"]] == [18, 11]
    assert any(isinstance(event, ReasoningDelta) for event in events) is reasoning
    assert model.requests[1].messages == (*prompt, messages[-2])
    notice = messages[-2]
    assert notice.role == "user"
    assert notice.meta.runtime_event == "notice"
    assert "Keep reasoning brief" in notice.get_content_string()
    assert not included_in_summary_input(notice)
    assert record.content == "Done"


@pytest.mark.parametrize(("hosted_tool", "retry"), [("code_execution", False), ("tool_search_call", True)])
async def test_empty_output_limit_retries_only_read_only_hosted_work(hosted_tool: str, *, retry: bool) -> None:
    model = ScriptedModel([[hosted_tool_started(hosted_tool), *_empty_output_limit()], answer("Done")])
    hooks = LoopHooks(retry_empty_output=OutputLimitPolicy().retry_empty_output)

    if retry:
        _, record = await run_loop(spec(model), _prompt(), hooks=hooks)
        assert record.content == "Done"
        assert len(model.requests) == 2
    else:
        with pytest.raises(ModelOutputLimitError, match="output token limit while reasoning"):
            await run_loop(spec(model), _prompt(), hooks=hooks)
        assert len(model.requests) == 1


@pytest.mark.parametrize("tool_calls", [False, True], ids=["reasoning", "tool-calls"])
async def test_output_limit_at_the_last_model_call_fails_without_retry(*, tool_calls: bool) -> None:
    cut_off = _cut_off_calls(tool_call("echo", "one", text="truncated"), metrics=usage(7, 11))
    model = ScriptedModel([cut_off if tool_calls else _empty_output_limit()])
    messages = _prompt()
    record = run_record()
    budget = ModelCallBudget(limit=1)
    policy = OutputLimitPolicy()

    with pytest.raises(ModelOutputLimitError, match=r"output (?:token )?limit"):
        await run_loop(
            spec(model, toolkit(echo)),
            messages,
            record=record,
            hooks=LoopHooks(
                retry_empty_output=policy.retry_empty_output,
                answer_tool_calls=policy.answer_tool_calls,
                model_call_budget=budget,
            ),
        )

    assert budget.started == record.model_calls == len(model.requests) == 1
    assert [message.role for message in messages] == ["system", "user", "assistant"]
    assert [tool.result for tool in record.tools or ()] == ([_CUT_OFF_TOOL_CALL_RESULT] if tool_calls else [])
    record.messages = messages
    assert [entry["metrics"]["total_tokens"] for entry in run_usage_snapshot(record)["requests"]] == [18]


@pytest.mark.parametrize("last_has_calls", [False, True])
async def test_empty_and_truncated_tool_responses_exhaust_one_retry_budget(*, last_has_calls: bool) -> None:
    cut_off = _cut_off_calls(raw_tool_call("echo", "one", '{"text":'))
    steps = (
        [_empty_output_limit(), _empty_output_limit(), cut_off]
        if last_has_calls
        else [
            cut_off,
            _empty_output_limit(),
            _empty_output_limit(),
        ]
    )
    model = ScriptedModel([*steps, answer("should not run")])
    messages = _prompt()
    policy = OutputLimitPolicy()
    error = "cut off 3" if last_has_calls else "while reasoning"

    with pytest.raises(ModelOutputLimitError, match=error):
        await run_loop(
            spec(model, toolkit(echo)),
            messages,
            hooks=LoopHooks(answer_tool_calls=policy.answer_tool_calls, retry_empty_output=policy.retry_empty_output),
        )

    assert len(model.requests) == 3
    if last_has_calls:
        assert messages[-1].tool_calls == [tool_call("echo", "one")]


async def test_context_window_output_limit_preserves_partial_prose() -> None:
    text = "Partial answer"
    model = ScriptedModel(
        [
            [
                TextDelta(text),
                TurnCompleted(
                    message=Message(role="assistant", content=text),
                    stop_reason="output_limit",
                    raw_stop_reason="model_context_window_exceeded",
                ),
            ],
        ],
    )

    _, record = await run_loop(
        spec(model),
        _prompt(),
        hooks=LoopHooks(retry_empty_output=OutputLimitPolicy().retry_empty_output),
    )

    assert record.content == text
    assert len(model.requests) == 1


@pytest.mark.parametrize(
    "message",
    [
        Message(role="assistant"),
        Message(role="assistant", reasoning_content="Still thinking."),
        Message(role="assistant", tool_calls=[tool_call("echo", "one")]),
    ],
    ids=["empty", "reasoning", "tool-call"],
)
async def test_context_window_output_limit_is_not_corrected(message: Message) -> None:
    model = ScriptedModel(
        [
            [
                TurnCompleted(
                    message=message,
                    stop_reason="output_limit",
                    raw_stop_reason="model_context_window_exceeded",
                ),
            ],
        ],
    )

    with pytest.raises(ContextWindowExceeded, match="model_context_window_exceeded") as exc:
        await run_loop(
            spec(model),
            _prompt(),
            hooks=LoopHooks(retry_empty_output=OutputLimitPolicy().retry_empty_output),
        )

    assert exc.value.provider_code == "model_context_window_exceeded"
    assert len(model.requests) == 1


async def test_abnormal_stop_reasons_and_partial_tool_calls_fail_without_running_tools() -> None:
    """Incomplete/empty stops and tool_use without calls fail, and filtered/incomplete tool calls never run."""
    ran: list[str] = []

    def probe(text: str) -> str:
        """Record a probe call."""
        ran.append(text)
        return text

    incomplete = [
        TurnCompleted(message=Message(role="assistant"), stop_reason="incomplete", raw_stop_reason="OTHER"),
    ]
    with pytest.raises(ProviderUnavailable) as unavailable:
        await run_loop(spec(ScriptedModel([incomplete]), toolkit(probe)), _prompt())
    assert unavailable.value.provider_code == "OTHER"

    empty_tool_use = [TurnCompleted(message=Message(role="assistant"), stop_reason="tool_use")]
    with pytest.raises(ProviderError, match="tool_use"):
        await run_loop(spec(ScriptedModel([empty_tool_use]), toolkit(probe)), _prompt())

    reasoning_only_tool_use = [
        ReasoningEvent("Deciding..."),
        TurnCompleted(message=Message(role="assistant", reasoning_content="Deciding..."), stop_reason="tool_use"),
    ]
    with pytest.raises(ProviderError, match="tool_use"):
        await run_loop(spec(ScriptedModel([reasoning_only_tool_use]), toolkit(probe)), _prompt())

    text_with_tool_use = [
        TextDelta("Answer anyway."),
        TurnCompleted(message=Message(role="assistant", content="Answer anyway."), stop_reason="tool_use"),
    ]
    _, text_record = await run_loop(spec(ScriptedModel([text_with_tool_use]), toolkit(probe)), _prompt())
    assert text_record.content == "Answer anyway."

    filtered_call = calls(tool_call("probe", "c1", text="never"))
    filtered_call[-1] = replace(filtered_call[-1], stop_reason="content_filter", raw_stop_reason="SAFETY")
    with pytest.raises(ModelSafeguardRefusal) as refused:
        await run_loop(spec(ScriptedModel([filtered_call]), toolkit(probe)), _prompt())
    assert refused.value.provider_code == "SAFETY"

    incomplete_call = calls(tool_call("probe", "c2", text="never"))
    incomplete_call[-1] = replace(incomplete_call[-1], stop_reason="incomplete", raw_stop_reason="OTHER")
    with pytest.raises(ProviderUnavailable) as incomplete_exc:
        await run_loop(spec(ScriptedModel([incomplete_call]), toolkit(probe)), _prompt())
    assert incomplete_exc.value.provider_code == "OTHER"
    assert ran == []


@pytest.mark.usefixtures("real_shell_refusal")
async def test_real_shell_nonzero_exits_never_trip_breaker_while_refusals_do(tmp_path: Path) -> None:
    """9+ failing shell commands never trip MAX_CONSECUTIVE_TOOL_FAILURES; 8 refusals or bad args trip call 9."""
    paths = resolve_runtime_paths(config_path=tmp_path / "c.yaml", storage_path=tmp_path / "s", process_env={})

    def shell_kit(*, allow: bool) -> object:
        cfg = Config(
            defaults=DefaultsConfig(allow_shell_without_worker=allow),
            agents={"c": AgentConfig(display_name="C", tools=["shell"])},
        )
        tool = get_tool_by_name(
            "shell",
            paths,
            runs_in_worker=False,
            worker_target=None,
            runtime_config=cfg,
            tool_init_overrides={"base_dir": str(tmp_path)},
            tools=builtin_tool_registry(),
        )
        return adapt_toolkit(tool, key="shell")

    n = MAX_CONSECUTIVE_TOOL_FAILURES
    ok_turns = [
        *[calls(tool_call("run_shell_command", f"e-{i}", args=f"echo {i}; exit 1")) for i in range(n + 1)],
        answer("ok"),
    ]
    _, ok_rec = await run_loop(spec(ScriptedModel(ok_turns), shell_kit(allow=True)), _prompt())
    assert ok_rec.tools is not None
    assert (ok_rec.content, len(ok_rec.tools), not ok_rec.failing_tools, all(t.is_error for t in ok_rec.tools)) == (
        "ok",
        n + 1,
        True,
        True,
    )

    for allow, extra in ((True, {"kill_after": 0}), (False, {})):
        ref_turns = [
            *[calls(tool_call("run_shell_command", f"r-{i}", args="echo hi", **extra)) for i in range(n)],
            calls(tool_call("run_shell_command", "x", args="echo blocked")),
            answer("done"),
        ]
        _, ref_rec = await run_loop(spec(ScriptedModel(ref_turns), shell_kit(allow=allow)), _prompt())
        assert ref_rec.tools is not None
        last = str(ref_rec.tools[-1].result)
        assert (len(ref_rec.tools), f"failed in {n} requests of this turn" in last, "blocked" in last) == (
            n + 1,
            True,
            False,
        )
