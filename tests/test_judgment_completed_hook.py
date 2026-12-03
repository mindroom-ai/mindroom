"""Judgment hooks are bounded, content-free notifications of settled evaluations."""

from __future__ import annotations

import asyncio
import json
from dataclasses import asdict, replace
from functools import partial
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock
from uuid import UUID

import httpx
import nio
import pytest
from structlog.testing import capture_logs

from mindroom.background_tasks import drain_tasks
from mindroom.config.agent import AgentConfig
from mindroom.config.ai_policy import AIPolicyConfig
from mindroom.config.judgment import LLMJudgmentConfig, OpenAIDecisionsJudgmentConfig
from mindroom.config.main import Config
from mindroom.config.mid_turn import MidTurnConfig
from mindroom.config.models import ModelConfig, ModelPricing
from mindroom.constants import SOURCE_KIND_KEY, TURN_RESTRICTIONS_KEY
from mindroom.dispatch_source import HOOK_DISPATCH_SOURCE_KIND
from mindroom.hooks import execution
from mindroom.hooks.context import HookBindings, JudgmentCompletedContext
from mindroom.hooks.execution import judgment_observation
from mindroom.hooks.registry import HookRegistry
from mindroom.hooks.sender import build_hook_message_sender
from mindroom.hooks.types import (
    EVENT_JUDGMENT_COMPLETED,
    RegisteredHook,
    default_timeout_ms_for_event,
    validate_event_name,
)
from mindroom.judgment.client import JudgmentClient
from mindroom.judgment.evaluator import BatchEvaluator, _logged_evaluator, create_judgment_evaluator
from mindroom.judgment.execution import JudgmentCapacity
from mindroom.judgment.observation import current_judgment_observer
from mindroom.judgment.openai_decisions import OPENAI_DECISIONS
from mindroom.judgment.rerank import _JudgmentReranker
from mindroom.judgment.state import ChoiceQuestion, JudgmentMessage, JudgmentQuestion, build_judgment_request
from mindroom.llm.provider import ModelIdentity
from mindroom.matrix.guarded_rooms import allowed_send, guarded_room
from mindroom.message_target import MessageTarget
from mindroom.mid_turn import MID_TURN_QUESTION, MidTurnGate, MidTurnMode, MidTurnOutcome, QueuedMessage
from mindroom.mid_turn_judgment import create_mid_turn_gate
from mindroom.model_defaults import OPENAI_DECISIONS_MODEL
from mindroom.response_lifecycle import ResponseLifecycleCoordinator
from mindroom.tool_system.runtime_context import get_tool_runtime_context, tool_runtime_context
from mindroom.turn_restrictions import (
    AUTOMATION_WRITE_CAPABILITY,
    SLACK_WRITE_CAPABILITY,
    GitHubPRScope,
    TurnRestrictions,
)
from tests.authorization_helpers import make_test_tool_runtime_context
from tests.conftest import (
    install_model_providers,
    make_conversation_reader_mock,
    make_matrix_client_mock,
    make_relation_lookup,
    request_envelope,
    test_runtime_paths,
)
from tests.fakes.scripted_model import ScriptedModel, answer, usage
from tests.identity_helpers import persist_entity_accounts
from tests.providers.golden_support import pipeline_provider

if TYPE_CHECKING:
    from contextlib import AbstractContextManager
    from pathlib import Path

    from mindroom.hooks.types import HookCallback
    from mindroom.judgment.evaluator import _JudgmentEvaluator
    from mindroom.judgment.state import JudgmentRequest
    from mindroom.tool_system.runtime_context import ToolRuntimeContext

_EVENT = EVENT_JUDGMENT_COMPLETED
_SETTINGS = OpenAIDecisionsJudgmentConfig(provider="openai_decisions")
_QUESTION = JudgmentQuestion(id="example", instructions="private rubric", when_true="approve", when_false="reject")
_MESSAGES = (JudgmentMessage("user", "private prompt"),)
_ROOM = "!room:localhost"


def _bindings(callback: HookCallback) -> HookBindings:
    hook = RegisteredHook("example", "collect", _EVENT, 0, None, callback, {}, 0, 0, ("agent",), (_ROOM,))
    return HookBindings(registry=HookRegistry({_EVENT: (hook,)}))


def _observe(
    tmp_path: Path,
    bindings: HookBindings,
    *,
    agent: str = "agent",
    room: str = _ROOM,
    turn: str = "turn",
) -> AbstractContextManager[None]:
    return judgment_observation(
        bindings,
        Config(),
        test_runtime_paths(tmp_path),
        correlation_id="corr",
        agent_name=agent,
        room_id=room,
        thread_id="$thread",
        turn_id=turn,
        parent_turn_id="parent",
    )


def _tool_context(tmp_path: Path, bindings: HookBindings) -> ToolRuntimeContext:
    return make_test_tool_runtime_context(
        agent_name="agent",
        target=MessageTarget.resolve(room_id=_ROOM, thread_id="$thread", reply_to_event_id="$event"),
        requester_id="@owner:localhost",
        client=make_matrix_client_mock(),
        config=Config(),
        runtime_paths=test_runtime_paths(tmp_path),
        hooks=bindings,
        conversation_reader=make_conversation_reader_mock(),
        relations=make_relation_lookup(),
        correlation_id="corr",
        turn_id="turn",
        parent_turn_id="parent",
    )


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


def _boolean_evaluator(
    client: JudgmentClient,
    question_id: str = "example",
    *,
    summary_question_id: str | None = None,
) -> _JudgmentEvaluator[bool]:
    return _logged_evaluator(
        partial(client.judge, owner="private owner", allow_network=True),
        _SETTINGS,
        question_id=question_id,
        threshold=0.8,
        summary_question_id=summary_question_id,
    )


def test_judgment_namespace(tmp_path: Path) -> None:
    """Core judgments have one built-in event and allocate no observer without subscribers."""
    assert validate_event_name(_EVENT) == _EVENT
    assert default_timeout_ms_for_event(_EVENT) == 500
    with pytest.raises(ValueError, match="reserved namespace"):
        validate_event_name("judgment:plugin_event")
    with _observe(tmp_path, HookBindings()):
        assert current_judgment_observer() is None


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
    with _observe(tmp_path, bindings):
        evaluate = _boolean_evaluator(
            client,
            "reactive_trigger:private-trigger-id",
            summary_question_id="reactive_trigger",
        )
        result = await evaluate(request)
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
    assert UUID(hex=attempt.provider_attempt_id).hex == attempt.provider_attempt_id
    assert attempt.outcome == "completed"
    assert attempt.duration_ms >= 0
    assert attempt.tokens is not None
    assert attempt.tokens.input_tokens == 13
    assert attempt.run_id is attempt.parent_run_id is attempt.workflow_run_id is None
    assert "private" not in repr(asdict(summary))


@pytest.mark.asyncio
async def test_policy_blocked_probability_judgment_has_no_provider_attempt(
    tmp_path: Path,
    observations: tuple[HookBindings, asyncio.Queue[JudgmentCompletedContext]],
) -> None:
    """A policy denial still emits the hook, without implying a provider was called or charged."""
    bindings, events = observations
    config = Config(ai_policy=AIPolicyConfig(default=[]), judgments={"judge": _SETTINGS})
    evaluate = create_judgment_evaluator(
        config.judgments["judge"],
        config,
        test_runtime_paths(tmp_path),
        owner="agent",
        question_id=_QUESTION.id,
        threshold=0.8,
    )
    assert evaluate is not None
    request = build_judgment_request(_QUESTION, _MESSAGES, instructions="")
    with _observe(tmp_path, bindings):
        result = await evaluate(request)
    summary = (await asyncio.wait_for(events.get(), 1)).summary
    assert summary.failure == result.failure == "policy_blocked"
    assert summary.state_bytes == result.state_bytes == request.state_bytes
    assert summary.decision is None
    assert summary.provider_calls == ()


@pytest.mark.asyncio
@pytest.mark.parametrize("priced", [True, False], ids=["priced", "unpriced"])
async def test_llm_judgment_hook_projects_attempt_price(
    tmp_path: Path,
    observations: tuple[HookBindings, asyncio.Queue[JudgmentCompletedContext]],
    monkeypatch: pytest.MonkeyPatch,
    priced: bool,
) -> None:
    """Public judgment summaries carry the same per-attempt pricing as reply hooks."""
    bindings, events = observations
    model = ModelConfig(provider="openai", id="judge", pricing=ModelPricing(input=1, output=2) if priced else None)
    config = Config(models={"judge": model})
    identity = ModelIdentity(provider="OpenAI", id=model.id)
    scripted = ScriptedModel([answer('{"decision": true}', usage(10, 2))], identity=identity)
    install_model_providers(monkeypatch, {"judge": pipeline_provider(scripted)})
    evaluate = create_judgment_evaluator(
        LLMJudgmentConfig(provider="llm", model="judge"),
        config,
        test_runtime_paths(tmp_path),
        owner="agent",
        question_id=_QUESTION.id,
        threshold=0.8,
    )
    assert evaluate is not None
    with _observe(tmp_path, bindings):
        result = await evaluate(build_judgment_request(_QUESTION, _MESSAGES, instructions=""))
    assert result.decision is True
    [call] = (await asyncio.wait_for(events.get(), 1)).summary.provider_calls
    assert call.cost_usd == (pytest.approx(0.000014) if priced else None)
    assert call.cost_unknown is not priced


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
        threshold=0.8,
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
            threshold=0.8,
            kind="batch",
            summary_question_id="knowledge_rerank",
        ),
        fits=client.batch_fits,
    )
    reranker = _JudgmentReranker(batch)
    with _observe(tmp_path, bindings):
        await choice(choice_request)
    selected = (await asyncio.wait_for(events.get(), 1)).summary
    assert (selected.kind, selected.decision, selected.probability) == ("choice", "a", 0.9)
    tool_context = _tool_context(tmp_path, bindings)
    for turn in ("first", "second"):
        with tool_runtime_context(replace(tool_context, turn_id=turn)):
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
    with _observe(tmp_path, bindings):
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
    with _observe(tmp_path, bindings):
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
async def test_detached_judgment_hook_send_inherits_tool_turn_denials(
    tmp_path: Path,
    observations: tuple[HookBindings, asyncio.Queue[JudgmentCompletedContext]],
) -> None:
    """Restrictions survive detaching from the original tool scope."""
    bindings, events = observations
    sender = AsyncMock(return_value="$audit")
    context = replace(
        _tool_context(tmp_path, replace(bindings, message_sender=sender)),
        turn_restrictions=TurnRestrictions(frozenset({SLACK_WRITE_CAPABILITY})),
    )
    client = JudgmentClient(
        api_key="fake",
        wire=OPENAI_DECISIONS,
        transport=httpx.MockTransport(lambda _: _reply({"type": "predicate", "probability": 0.9})),
    )
    with tool_runtime_context(context):
        await _boolean_evaluator(client)(build_judgment_request(_QUESTION, _MESSAGES, instructions=""))

    completed = await asyncio.wait_for(events.get(), 1)
    assert await completed.send_message(_ROOM, "Audit") == "$audit"
    assert sender.await_args.args[4][TURN_RESTRICTIONS_KEY] == {"denied": [SLACK_WRITE_CAPABILITY]}


@pytest.mark.asyncio
async def test_judgment_hook_resolves_turn_denials_when_the_judgment_completes(
    tmp_path: Path,
    observations: tuple[HookBindings, asyncio.Queue[JudgmentCompletedContext]],
) -> None:
    """A detached hook inherits restrictions added while the judgment was in flight."""
    bindings, events = observations
    sender = AsyncMock(return_value="$audit")
    restrictions = TurnRestrictions(frozenset({AUTOMATION_WRITE_CAPABILITY}))
    tightened = TurnRestrictions(frozenset({AUTOMATION_WRITE_CAPABILITY, SLACK_WRITE_CAPABILITY}))

    def respond(_: httpx.Request) -> httpx.Response:
        nonlocal restrictions
        restrictions = tightened
        return _reply({"type": "predicate", "probability": 0.9})

    client = JudgmentClient(api_key="fake", wire=OPENAI_DECISIONS, transport=httpx.MockTransport(respond))
    with judgment_observation(
        replace(bindings, message_sender=sender),
        Config(),
        test_runtime_paths(tmp_path),
        agent_name="agent",
        room_id=_ROOM,
        turn_restrictions=lambda: restrictions,
    ):
        await _boolean_evaluator(client)(build_judgment_request(_QUESTION, _MESSAGES, instructions=""))
    restrictions = TurnRestrictions()

    completed = await asyncio.wait_for(events.get(), 1)
    assert await completed.send_message(_ROOM, "Audit") == "$audit"
    assert sender.await_args.args[4][TURN_RESTRICTIONS_KEY] == tightened.to_dict()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "active_denials",
    [frozenset(), frozenset({"active:write"})],
    ids=["unrestricted", "restricted"],
)
async def test_mid_turn_judgment_hook_dispatch_inherits_only_judged_queue_denials(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    active_denials: frozenset[str],
) -> None:
    """The detached hook stamps every judged message's denials, but not messages the judge did not read."""
    settings = LLMJudgmentConfig(provider="llm", model="default")
    config = Config(
        agents={"agent": AgentConfig(display_name="Agent", mid_turn=MidTurnConfig())},
        models={"default": ModelConfig(provider="synthetic", id="judge")},
        judgments={"default": settings},
    )
    paths = test_runtime_paths(tmp_path)
    persist_entity_accounts(config, paths)
    scripted = ScriptedModel([answer('{"decision": false}'), answer('{"decision": false}')])
    install_model_providers(monkeypatch, {"default": scripted})
    active = request_envelope(room_id=_ROOM, thread_id="$thread", agent_name="agent", prompt="Do the task")
    active_policy = TurnRestrictions(active_denials)
    active = replace(active, origin=replace(active.origin, restrictions=active_policy))
    gate = create_mid_turn_gate(config, paths, active, prompt=active.body, has_media=False)
    assert gate is not None
    lifecycle = ResponseLifecycleCoordinator()
    scope = GitHubPRScope("watch", active.requester_id, "agent", _ROOM, "$thread", "0" * 64)

    async def judge_queue() -> None:
        for event_id, text, policy, mode in (
            ("$first", "Thanks", TurnRestrictions(frozenset({AUTOMATION_WRITE_CAPABILITY}), scope), MidTurnMode.AUTO),
            ("$second", "Keep going", TurnRestrictions(frozenset({SLACK_WRITE_CAPABILITY})), MidTurnMode.AUTO),
            ("$later", "Check this later", TurnRestrictions(frozenset({"unread:write"})), MidTurnMode.QUEUE),
        ):
            queued = request_envelope(target=active.target, reply_to_event_id=event_id, prompt=text, agent_name="agent")
            queued = replace(queued, origin=replace(queued.origin, restrictions=policy))
            assert lifecycle.reserve_waiting_human_message(target=active.target, response_envelope=queued, mode=mode)
        assert not await lifecycle._conversation_for(active.target)._interrupts()

    sends: asyncio.Queue[tuple[str, str | None]] = asyncio.Queue()

    async def dispatch(context: object) -> None:
        assert isinstance(context, JudgmentCompletedContext)
        sent = await context.send_message(_ROOM, "Audit", trigger_dispatch=True)
        sends.put_nowait((context.summary.question_id, sent))

    client = make_matrix_client_mock()
    client.room_send.return_value = nio.RoomSendResponse(event_id="$audit", room_id=_ROOM)
    sender = build_hook_message_sender(client, config, paths, conversation_reader=make_conversation_reader_mock())
    bindings = replace(_bindings(dispatch), message_sender=sender)
    with judgment_observation(
        bindings,
        config,
        paths,
        agent_name="agent",
        room_id=_ROOM,
        turn_restrictions=active_policy,
    ):
        await lifecycle.run_locked_response(
            target=active.target,
            response_envelope=active,
            pipeline_timing=None,
            locked_operation=judge_queue,
            mid_turn_gate=gate,
        )
        assert len(scripted.requests) == 1
        assert await asyncio.wait_for(sends.get(), 1) == (MID_TURN_QUESTION.id, "$audit")
        content = client.room_send.await_args.kwargs["content"]
        assert content[SOURCE_KIND_KEY] == HOOK_DISPATCH_SOURCE_KIND
        denied = active_denials | {AUTOMATION_WRITE_CAPABILITY, SLACK_WRITE_CAPABILITY}
        assert content[TURN_RESTRICTIONS_KEY] == {"denied": sorted(denied)}
        evidence = scripted.requests[0].messages[1].get_content_string()
        assert "Thanks" in evidence
        assert "Keep going" in evidence
        assert "Check this later" not in evidence
        assert all(capability not in evidence for capability in denied)

        # A different judgment under the same observer must not inherit the ended queue evaluation's policy.
        evaluate = create_judgment_evaluator(
            settings,
            config,
            paths,
            owner="agent",
            question_id=_QUESTION.id,
            threshold=0.8,
        )
        assert evaluate is not None
        await evaluate(build_judgment_request(_QUESTION, _MESSAGES, instructions=""))
        assert await asyncio.wait_for(sends.get(), 1) == (_QUESTION.id, "$audit")
        later_content = client.room_send.await_args.kwargs["content"]
        assert (TURN_RESTRICTIONS_KEY in later_content) is bool(active_denials)
        assert later_content.get(TURN_RESTRICTIONS_KEY) == active_policy.to_dict()


@pytest.mark.asyncio
async def test_detached_scope_backpressure_and_recursion(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A delayed hook keeps the room restriction, not the tool scope or send exemption."""
    entered, release = asyncio.Event(), asyncio.Event()
    sends: list[str | None] = []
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
        sends.append(await context.send_message(_ROOM, "Must not reach the room"))
        entered.set()
        await release.wait()
        # Recursion still has a hard cap if the hook explicitly enters another observed scope.
        with _observe(tmp_path, tool_context.hooks):
            await evaluate(request)

    async def may_wait(request: JudgmentRequest) -> bool | None:
        return (await evaluate(request)).decision

    bindings = _bindings(callback)
    tool_context = _tool_context(tmp_path, bindings)
    sender = build_hook_message_sender(
        tool_context.client,
        tool_context.config,
        tool_context.runtime_paths,
        conversation_reader=tool_context.conversation_reader,
    )
    tool_context = replace(tool_context, hooks=replace(bindings, message_sender=sender))
    with _observe(tmp_path, bindings, turn="constructor"):
        evaluate = _boolean_evaluator(client)
        gate = MidTurnGate(active_text="active request", evaluate=may_wait)
    await evaluate(request)
    assert not execution._pending_judgments  # An evaluator does not keep its construction scope.

    with capture_logs() as logs, tool_runtime_context(tool_context), guarded_room(_ROOM), allowed_send():
        with monkeypatch.context() as limits:
            limits.setattr(execution, "_MAX_PENDING_JUDGMENTS", 1)
            pending = (QueuedMessage("$queued", "new question"),)
            assert await asyncio.create_task(gate.decide(pending, current=lambda: True)) is MidTurnOutcome.WAIT
            await asyncio.wait_for(entered.wait(), 1)
            await evaluate(request)  # Drop the newest observation while its predecessor waits.
        release.set()
        await asyncio.wait_for(drain_tasks(execution._pending_judgments), 1)
    assert sends == [None] * execution._MAX_EMIT_DEPTH
    assert sum(record["event"] == "matrix_send_refused_in_guarded_room" for record in logs) == len(sends)
    assert any(record.get("dropped") is not None for record in logs)
    assert any("recursion limit" in record["event"] for record in logs)
    for agent, room in [("wrong-agent", _ROOM), ("agent", "!other:localhost")]:
        with _observe(tmp_path, bindings, agent=agent, room=room):
            await evaluate(request)
        await asyncio.wait_for(drain_tasks(execution._pending_judgments), 1)
        assert len(sends) == execution._MAX_EMIT_DEPTH
