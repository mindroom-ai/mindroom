"""Judgment hooks are bounded, content-free notifications of settled evaluations."""

from __future__ import annotations

import asyncio
import json
from dataclasses import asdict
from functools import partial
from typing import TYPE_CHECKING
from unittest.mock import MagicMock
from uuid import UUID

import httpx
import pytest
from structlog.testing import capture_logs

from mindroom.config.judgment import OpenAIDecisionsJudgmentConfig
from mindroom.config.main import Config
from mindroom.hooks import execution
from mindroom.hooks.context import HookBindings, JudgmentCompletedContext
from mindroom.hooks.execution import make_judgment_observer
from mindroom.hooks.registry import HookRegistry
from mindroom.hooks.types import (
    EVENT_JUDGMENT_COMPLETED,
    RegisteredHook,
    default_timeout_ms_for_event,
    validate_event_name,
)
from mindroom.judgment.client import JudgmentClient
from mindroom.judgment.evaluator import BatchEvaluator, _logged_evaluator
from mindroom.judgment.execution import JudgmentCapacity
from mindroom.judgment.observation import bind_judgment_observer, current_judgment_observer
from mindroom.judgment.openai_decisions import OPENAI_DECISIONS
from mindroom.judgment.rerank import _JudgmentReranker
from mindroom.judgment.state import ChoiceQuestion, JudgmentMessage, JudgmentQuestion, build_judgment_request
from mindroom.mid_turn import MidTurnGate, MidTurnOutcome, QueuedMessage
from mindroom.model_defaults import OPENAI_DECISIONS_MODEL
from mindroom.tool_system.context_scope import get_tool_runtime_context, tool_runtime_context
from mindroom.tool_system.runtime_context import ToolRuntimeContext
from tests.conftest import test_runtime_paths

if TYPE_CHECKING:
    from pathlib import Path

    from mindroom.hooks.types import HookCallback
    from mindroom.judgment.evaluator import _JudgmentEvaluator
    from mindroom.judgment.observation import JudgmentObserver
    from mindroom.judgment.state import JudgmentRequest

_EVENT = EVENT_JUDGMENT_COMPLETED
_SETTINGS = OpenAIDecisionsJudgmentConfig(provider="openai_decisions")
_QUESTION = JudgmentQuestion(id="example", instructions="private rubric", when_true="approve", when_false="reject")
_MESSAGES = (JudgmentMessage("user", "private prompt"),)
_ROOM = "!room:localhost"
_OWNER = object()


def _bindings(callback: HookCallback) -> HookBindings:
    hook = RegisteredHook("example", "collect", _EVENT, 0, None, callback, {}, 0, 0, ("agent",), (_ROOM,))
    return HookBindings(registry=HookRegistry({_EVENT: (hook,)}))


def _observer(
    tmp_path: Path,
    bindings: HookBindings,
    *,
    agent: str = "agent",
    room: str = _ROOM,
    turn: str = "turn",
) -> JudgmentObserver:
    observer = make_judgment_observer(
        bindings,
        config=Config(),
        runtime_paths=test_runtime_paths(tmp_path),
        owner=_OWNER,
        correlation_id="corr",
        agent_name=agent,
        room_id=room,
        thread_id="$thread",
        turn_id=turn,
        parent_turn_id="parent",
    )
    assert observer is not None
    return observer


@pytest.fixture
def observations() -> tuple[HookBindings, asyncio.Queue[JudgmentCompletedContext]]:
    """One observer and the events the hooks actually receive."""
    events: asyncio.Queue[JudgmentCompletedContext] = asyncio.Queue()

    async def collect(context: object) -> None:
        assert isinstance(context, JudgmentCompletedContext)
        events.put_nowait(context)

    return _bindings(collect), events


def _reply(*answers: dict[str, object], usage: object = None) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "model": OPENAI_DECISIONS_MODEL,
            "answers": answers,
            "usage": {"input_tokens": 13, "output_tokens": 0} if usage is None else usage,
        },
    )


def _boolean_evaluator(client: JudgmentClient, question_id: str = "example") -> _JudgmentEvaluator[bool]:
    return _logged_evaluator(
        partial(client.judge, owner="private owner", allow_network=True),
        _SETTINGS,
        question_id=question_id,
    )


def test_judgment_namespace(tmp_path: Path) -> None:
    """Core judgments have one built-in event and allocate no observer without subscribers."""
    assert validate_event_name(_EVENT) == _EVENT
    assert default_timeout_ms_for_event(_EVENT) == 500
    with pytest.raises(ValueError, match="reserved namespace"):
        validate_event_name("judgment:plugin_event")
    assert (
        make_judgment_observer(
            HookBindings(),
            config=Config(),
            runtime_paths=test_runtime_paths(tmp_path),
            owner=_OWNER,
            correlation_id="corr",
        )
        is None
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(("score", "decision"), [(0.9, True), (0.1, False), (None, None)])
async def test_boolean_summary(
    tmp_path: Path,
    observations: tuple[HookBindings, asyncio.Queue[JudgmentCompletedContext]],
    score: float | None,
    decision: bool | None,
) -> None:
    """False is an answer; refusals have usage but no decision and content never reaches the hook."""
    bindings, events = observations
    answer: dict[str, object] = {"type": "refusal"} if score is None else {"type": "predicate", "probability": score}
    client = JudgmentClient(
        api_key="fake",
        wire=OPENAI_DECISIONS,
        transport=httpx.MockTransport(lambda _: _reply(answer)),
    )
    request = build_judgment_request(_QUESTION, _MESSAGES, instructions="private guidance")
    with bind_judgment_observer(_observer(tmp_path, bindings)):
        result = await _boolean_evaluator(client, "reactive_trigger:private-trigger-id")(request)
    context = await asyncio.wait_for(events.get(), 1)
    summary = context.summary
    assert summary.decision is result.decision is decision
    assert summary.outcome == ("abstained" if decision is None else "answered")
    assert summary.question_id == "reactive_trigger"
    assert (summary.kind, summary.backend, summary.model_id) == ("boolean", "openai_decisions", OPENAI_DECISIONS_MODEL)
    assert (summary.input_tokens, summary.output_tokens, summary.probability) == (13, 0, score)
    assert summary.state_bytes == request.state_bytes
    assert (context.correlation_id, context.turn_id, context.parent_turn_id) == ("corr", "turn", "parent")
    [attempt] = summary.provider_calls
    assert UUID(hex=summary.judgment_id).hex == summary.judgment_id
    assert UUID(hex=attempt.provider_attempt_id).hex == attempt.provider_attempt_id != summary.judgment_id
    assert attempt.outcome == "completed"
    assert attempt.duration_ms >= 0
    assert attempt.tokens is not None
    assert attempt.tokens.input_tokens == 13
    assert attempt.run_id is attempt.parent_run_id is attempt.workflow_run_id is None
    assert "private" not in repr(asdict(summary))


@pytest.mark.asyncio
async def test_choice_and_cached_reranker(
    tmp_path: Path,
    observations: tuple[HookBindings, asyncio.Queue[JudgmentCompletedContext]],
) -> None:
    """Expose just the chosen option or counts; a cached reranker uses each invocation's scope."""
    bindings, events = observations

    def respond(post: httpx.Request) -> httpx.Response:
        if json.loads(post.content)["questions"][0]["type"] == "choice":
            return _reply(
                {
                    "type": "choice",
                    "choice": "a",
                    "confidence": 0.9,
                    "probabilities": [{"value": "a", "probability": 0.9}, {"value": "b", "probability": 0.1}],
                },
            )
        return _reply({"type": "predicate", "probability": 0.9}, {"type": "refusal"})

    client = JudgmentClient(api_key="fake", wire=OPENAI_DECISIONS, transport=httpx.MockTransport(respond))
    choice = _logged_evaluator(
        partial(client.judge_choice, owner="fake", allow_network=True),
        _SETTINGS,
        question_id="example",
        kind="choice",
    )
    choice_request = build_judgment_request(
        ChoiceQuestion(id="example", instructions="private rubric", options=(("a", "private a"), ("b", "private b"))),
        _MESSAGES,
        instructions="",
    )
    batch = BatchEvaluator(
        evaluate=_logged_evaluator(
            partial(client.judge_many, owner="fake", allow_network=True),
            _SETTINGS,
            question_id="batch",
            kind="batch",
        ),
        fits=client.batch_fits,
    )
    reranker = _JudgmentReranker(batch)
    with bind_judgment_observer(_observer(tmp_path, bindings)):
        await choice(choice_request)
    selected = (await asyncio.wait_for(events.get(), 1)).summary
    assert (selected.kind, selected.decision, selected.probability) == ("choice", "a", 0.9)
    for turn in ("first", "second"):
        with bind_judgment_observer(_observer(tmp_path, bindings, turn=turn)):
            assert await reranker.ascore("private query", ["private passage one", "private passage two"]) == [0.9, 0.0]
        context = await asyncio.wait_for(events.get(), 1)
        summary = context.summary
        assert context.turn_id == turn
        assert (summary.question_id, summary.kind, summary.decision) == ("knowledge_rerank", "batch", None)
        assert (summary.batch_answered, summary.batch_abstained) == (1, 1)
        assert "private" not in repr(asdict(summary))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("times_out", "failure", "attempt_outcome"),
    [(False, "invalid_response", "failed"), (True, "timeout", "interrupted")],
)
async def test_failed_attempt(
    tmp_path: Path,
    observations: tuple[HookBindings, asyncio.Queue[JudgmentCompletedContext]],
    times_out: bool,
    failure: str,
    attempt_outcome: str,
) -> None:
    """Invalid counters and timeout never leak response text or manufacture tokens."""
    bindings, events = observations

    async def respond(_: httpx.Request) -> httpx.Response:
        if times_out:
            await asyncio.Event().wait()
        return _reply({"type": "refusal"}, usage={"input_tokens": True, "output_tokens": "private payload"})

    client = JudgmentClient(
        api_key="fake",
        wire=OPENAI_DECISIONS,
        transport=httpx.MockTransport(respond),
        timeout_seconds=0.05 if times_out else 1.5,
    )
    with bind_judgment_observer(_observer(tmp_path, bindings)):
        await _boolean_evaluator(client)(build_judgment_request(_QUESTION, _MESSAGES, instructions=""))
    summary = (await asyncio.wait_for(events.get(), 1)).summary
    assert (summary.outcome, summary.failure) == ("failed", failure)
    [attempt] = summary.provider_calls
    assert attempt.outcome == attempt_outcome
    assert attempt.tokens is None
    assert "private" not in repr(asdict(summary))


@pytest.mark.asyncio
async def test_capacity_and_cancellation(
    tmp_path: Path,
    observations: tuple[HookBindings, asyncio.Queue[JudgmentCompletedContext]],
) -> None:
    """A capacity refusal sends nothing, and cancellation still records the attempt that was sent."""
    bindings, events = observations
    sent = asyncio.Event()

    async def hold(_: httpx.Request) -> httpx.Response:
        sent.set()
        await asyncio.Event().wait()
        return httpx.Response(500)

    capacity = JudgmentCapacity(max_concurrent=1, max_per_owner=1)
    client = JudgmentClient(
        api_key="fake",
        wire=OPENAI_DECISIONS,
        transport=httpx.MockTransport(hold),
        capacity=capacity,
    )
    request = build_judgment_request(_QUESTION, _MESSAGES, instructions="")
    with bind_judgment_observer(_observer(tmp_path, bindings)):
        evaluate = _boolean_evaluator(client)
        task = asyncio.create_task(evaluate(request))
        try:
            await asyncio.wait_for(sent.wait(), 1)
            assert (await evaluate(request)).failure == "capacity_exhausted"
        finally:
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
    refused, cancelled = [(await asyncio.wait_for(events.get(), 1)).summary for _ in range(2)]
    assert (refused.outcome, refused.failure, refused.provider_calls) == ("failed", "capacity_exhausted", ())
    assert (cancelled.outcome, cancelled.failure) == ("cancelled", None)
    [attempt] = cancelled.provider_calls
    assert attempt.outcome == "interrupted"
    assert attempt.tokens is None


@pytest.mark.asyncio
async def test_detached_scope_backpressure_and_recursion(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A slow hook cannot block the gate; the hook cannot recursively observe that same gate's evaluator."""
    entered, release = asyncio.Event(), asyncio.Event()
    observed: list[str] = []
    client = JudgmentClient(
        api_key="fake",
        wire=OPENAI_DECISIONS,
        transport=httpx.MockTransport(lambda _: _reply({"type": "predicate", "probability": 0.9})),
    )
    request = build_judgment_request(_QUESTION, _MESSAGES, instructions="")

    async def callback(context: object) -> None:
        assert isinstance(context, JudgmentCompletedContext)
        assert current_judgment_observer() is None
        assert get_tool_runtime_context() is None
        assert (context.agent_name, context.room_id, context.thread_id) == ("agent", _ROOM, "$thread")
        observed.append(context.summary.judgment_id)
        entered.set()
        await release.wait()
        await evaluate(request)

    async def may_wait(request: JudgmentRequest) -> bool | None:
        return (await evaluate(request)).decision

    bindings = _bindings(callback)
    with bind_judgment_observer(_observer(tmp_path, bindings)):
        evaluate = _boolean_evaluator(client)
        gate = MidTurnGate(active_text="active request", evaluate=may_wait)
    monkeypatch.setattr(execution, "_MAX_PENDING_JUDGMENTS", 1)
    with capture_logs() as logs, tool_runtime_context(MagicMock(spec=ToolRuntimeContext)):
        pending = (QueuedMessage("$queued", "new question"),)
        assert await asyncio.create_task(gate.decide(pending, current=lambda: True)) is MidTurnOutcome.WAIT
        await asyncio.wait_for(entered.wait(), 1)
        try:
            await evaluate(request)  # Drop the newest observation while its predecessor waits.
        finally:
            release.set()
            await asyncio.gather(*execution._pending_judgments)
    assert len(observed) == 1
    assert any(record.get("dropped") is not None for record in logs)
    assert any("recursion limit" in record["event"] for record in logs)
    for agent, room in [("wrong-agent", _ROOM), ("agent", "!other:localhost")]:
        with bind_judgment_observer(_observer(tmp_path, bindings, agent=agent, room=room)):
            await evaluate(request)
        await asyncio.gather(*execution._pending_judgments)
        assert len(observed) == 1
