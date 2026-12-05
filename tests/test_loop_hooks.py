"""The hooks an agent's run and a team leader's run install on the owned loop, in the order the loop applies them."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, Any
from unittest.mock import AsyncMock, Mock

import pytest

from mindroom import loop_hooks
from mindroom.agent_loop.build import AgentBuild, AgentSurface
from mindroom.agent_loop.model_loop import ContinueText, LoopEnded, LoopHooks, PassText, StopText
from mindroom.agent_loop.prompt import PromptSpec
from mindroom.agent_loop.spec import AgentSpec
from mindroom.ai_policy import agent_ai_policy_scope
from mindroom.ai_runtime import (
    queued_message_signal_context,
    queued_notice_on_text_continuation,
    reply_ended_for_follow_up,
)
from mindroom.config.ai_policy import AIPolicyConfig
from mindroom.config.main import Config
from mindroom.config.models import ModelConfig
from mindroom.config.participation import ParticipationConfig
from mindroom.final_delivery import Suppressed, Suppression
from mindroom.history.mid_turn_compaction import mid_turn_compaction_hook
from mindroom.history.native_compaction_hook import native_compaction_after_turn_hook
from mindroom.history.types import HistoryScope
from mindroom.hooks import (
    EVENT_TOOL_AFTER_CALL,
    EVENT_TOOL_BEFORE_BATCH,
    EVENT_TOOL_BEFORE_CALL,
    EVENT_TOOL_RESULT_TRANSFORM,
    HookBindings,
    ToolAfterCallContext,
    ToolBeforeBatchContext,
    ToolBeforeCallContext,
    ToolResultTransformContext,
    hook,
)
from mindroom.hooks.enrichment import continuation_notice_message
from mindroom.llm.events import ToolCompleted, ToolStarted
from mindroom.llm.messages import Message, is_continuation_notice, is_queued_notice_message
from mindroom.llm.provider import DeferredTools, ModelRequest, NativeCompactionReplay, RequestOverrides
from mindroom.llm.runs import FailingTool, RunRecord
from mindroom.llm.tool_search import resolve_call_tool_calls
from mindroom.loop_hooks import HookTurn, agent_loop_hooks, leader_loop_hooks
from mindroom.mid_turn import MidTurnGate, MidTurnMode
from mindroom.participation import ParticipationDecision, ParticipationGate
from mindroom.providers import registry as provider_registry
from mindroom.providers.openai.build import build_provider
from mindroom.providers.openai.chat import ChatAdapter
from mindroom.reply_turn.locked_turn import participation_silence
from mindroom.reply_turn.request import ResponseRequest
from mindroom.response_lifecycle import QueuedHumanNoticeReservation, _Conversation
from mindroom.response_runner import _participation_for_request
from mindroom.response_sources import ResponseSources
from mindroom.run_storage import RunStorage
from mindroom.session_storage.types import ConversationSession
from mindroom.skill_learning.capture import SkillReviewCapture
from mindroom.teams.members import BuiltTeam
from mindroom.tool_jobs.execution import JobActor
from mindroom.tool_system.context_scope import detached_requester_context
from mindroom.tool_system.runtime_context import DetachedRequesterContext, detached_tool_scope, live_config_context
from mindroom.tool_system.tool_hooks import build_tool_hook_middleware
from mindroom.tool_system.worker_routing import ToolExecutionIdentity
from tests.agent_loop.helpers import add, boom, echo, gated, run_loop, run_record, spec, toolkit
from tests.authorization_helpers import isolated_membership_index
from tests.conftest import bind_runtime_paths, publish_hook_plugin, request_envelope, test_runtime_paths
from tests.fakes.scripted_model import ScriptedModel, answer, calls, tool_call
from tests.history_helpers import replay_settings
from tests.providers.openai_family_support import provider_runtime
from tests.teams.squad import team_spec

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from mindroom.agent_loop.model_loop import BeforeRequestHook, LoopState, TextContinuation
    from mindroom.constants import RuntimePaths
    from mindroom.judgment.state import JudgmentRequest
    from mindroom.llm.provider import TurnCompleted
    from mindroom.tool_system.invocation import ToolCall, ToolNext


async def _middleware(call: ToolCall, call_next: ToolNext) -> object:
    return await call_next(call.arguments)


def _stages(hooks: Sequence[object]) -> list[str]:
    """Name each hook by the factory that built it."""
    return [hook.__qualname__.split(".")[0] for hook in hooks]


def _agent_build(model: ScriptedModel) -> AgentBuild:
    return AgentBuild(
        spec=AgentSpec(id="general", name="General", model=model, system_messages=(), toolkits=()),
        prompt=PromptSpec(role="test", instructions=()),
        request_template=ModelRequest(
            messages=(),
            deferred_tools=DeferredTools(names=frozenset({"deferred_tool"}), portable=True),
        ),
        history_settings=replay_settings(),
        surface=AgentSurface(
            mode="standard",
            cli_shell=False,
            deferred=(),
            context_documents=(),
            context_files=(),
            knowledge_sources=(),
            output_file_policy=None,
        ),
        tool_policy=(_middleware,),
        tool_jobs=JobActor(name="general", team=False, depth=0, tools={}),
    )


def _built_team(model: ScriptedModel) -> BuiltTeam:
    return BuiltTeam(
        spec=team_spec("squad", "Squad", model, "You lead the squad.", ()),
        history_settings=replay_settings(),
        timezone="UTC",
        leader_middleware=(_middleware,),
        leader_jobs=JobActor(name="squad", team=True, depth=0, tools={}),
    )


def _hook_turn(config: Config, paths: RuntimePaths, *, storage: RunStorage | None = None) -> HookTurn:
    return HookTurn(
        config=config,
        runtime_paths=paths,
        model_name="default",
        storage=storage,
        replay_plan=None,
        prompt_id=None,
    )


def test_agent_and_leader_runs_install_their_hooks_in_order(tmp_path: Path) -> None:
    """Both runs share one policy; the leader has no gate, job definitions, tool search, or skill capture.

    The job definitions project first, so the participation decision and mid-turn compaction see the definitions the
    request sends. The approval receipt and any parent steering join the request before mid-turn compaction sizes it.
    An agent publishes child usage before any of them, and only an agent can continue for unread parent steering.
    """
    runtime_paths = test_runtime_paths(tmp_path)
    config = bind_runtime_paths(
        Config.model_validate({"agents": {"general": {"display_name": "General"}}}),
        runtime_paths,
    )
    model = ScriptedModel([])
    build = _agent_build(model)
    turn = _hook_turn(config, runtime_paths)

    agent = agent_loop_hooks(
        build,
        turn,
        participation=ParticipationGate(),
        skill_review_capture=SkillReviewCapture(),
    )
    leader = leader_loop_hooks(_built_team(model), turn)

    assert _stages(agent.before_request) == [
        "child_usage_hook",
        "job_definitions_hook",
        "participation_hook",
        "approval_receipt_hook",
        "_prune_in_turn_tool_images_hook",
        "child_steering_before_request_hook",
        "mid_turn_compaction_hook",
    ]
    assert _stages(leader.before_request) == [
        "approval_receipt_hook",
        "_prune_in_turn_tool_images_hook",
        "mid_turn_compaction_hook",
    ]
    assert _stages(agent.continue_after_text) == ["queued_notice_on_text_continuation"]
    assert leader.continue_after_text == ()
    assert agent.answer_tool_calls is not None
    assert leader.answer_tool_calls is not None
    assert agent.rewrite_tool_calls is resolve_call_tool_calls
    assert leader.rewrite_tool_calls is None
    # The agent's calls run through its tool-call policy behind the admission of its tool jobs.
    assert _stages(agent.tool_middleware) == ["with_job_admission", "_middleware"]
    assert agent.tool_middleware[1:] == leader.tool_middleware == (_middleware,)
    for hooks in (agent, leader):
        assert _stages(hooks.after_turn) == ["native_compaction_after_turn_hook"]
        assert _stages(hooks.after_tool_batch) == ["queued_notice_after_tool_batch", "job_notice_hook"]
        assert _stages(hooks.on_resume_entry) == ["queued_notice_on_resume_entry"]
    assert agent.on_loop_end is not None
    assert leader.on_loop_end is None


@pytest.mark.asyncio
async def test_headless_leader_batch_policy_runs_before_per_call_hooks(tmp_path: Path) -> None:
    """The shared planner sees admitted siblings and can decline them without per-call middleware or a pause."""
    paths = test_runtime_paths(tmp_path)
    config = bind_runtime_paths(Config(), paths)
    seen: list[tuple[str, str]] = []
    agent_name = "squad"
    requester = "@alice:example.org"
    session = "session-1"

    @hook(EVENT_TOOL_BEFORE_BATCH, agents=(agent_name,))
    async def plan(ctx: ToolBeforeBatchContext) -> None:
        assert [(call.index, call.tool_name, call.paused) for call in ctx.calls] == [
            (1, "echo", False),
            (2, "boom", False),
            (3, "add", True),
        ]
        assert (ctx.agent_name, ctx.requester_id, ctx.session_id) == (agent_name, requester, session)
        assert (ctx.room_id, ctx.thread_id, ctx.shown) == (None, None, False)
        for call in ctx.calls:
            if call.tool_name != "echo":
                call.decline("Run echo by itself.")

    @hook(EVENT_TOOL_BEFORE_CALL)
    async def before(ctx: ToolBeforeCallContext) -> None:
        seen.append(("before", ctx.tool_name))

    @hook(EVENT_TOOL_AFTER_CALL)
    async def after(ctx: ToolAfterCallContext) -> None:
        seen.append(("after", ctx.tool_name))

    @hook(EVENT_TOOL_RESULT_TRANSFORM)
    async def transform(ctx: ToolResultTransformContext) -> str:
        seen.append(("transform", ctx.tool_name))
        return ctx.result + " (checked)"

    plugins = publish_hook_plugin(config, paths, "batch-policy", [plan, before, after, transform])
    bindings = HookBindings(registry=plugins.hooks)
    middleware = (build_tool_hook_middleware(bindings, config, paths),)
    model = ScriptedModel(
        [
            calls(
                tool_call("missing", "missing"),
                tool_call("echo", "echo", text="done"),
                tool_call("boom", "declined", reason="never ran"),
                tool_call("add", "declined-gate", a=1, b=2),
            ),
            answer("finished"),
        ],
    )
    turn = _hook_turn(config, paths)
    record = run_record()
    record.failing_tools = {"boom": FailingTool(failures=2), "add": FailingTool(failures=3)}
    messages = [Message(role="user", content="Work on this.")]
    agent = spec(model, toolkit(echo, boom), gated(add), max_tool_calls_per_turn=3)
    built = replace(_built_team(model), leader_middleware=middleware, tool_hook_registry=plugins.hooks)
    hooks = leader_loop_hooks(built, turn)
    detached = DetachedRequesterContext(
        requester_id=requester,
        config=config,
        runtime_paths=paths,
        agent_reply_memberships=isolated_membership_index(),
        config_provider=lambda: config,
        budget_monitor=None,
        plugins=plugins,
    )
    identity = ToolExecutionIdentity(
        channel="headless",
        agent_name=agent_name,
        requester_id=requester,
        room_id=None,
        thread_id=None,
        resolved_thread_id=None,
        session_id=session,
    )
    with detached_requester_context(detached), detached_tool_scope(identity):
        events, _ = await run_loop(agent, messages, hooks=hooks, record=record)

    assert events[-1] == LoopEnded(paused=False)
    announced = [
        (type(event), event.call.tool_call_id) for event in events if isinstance(event, ToolStarted | ToolCompleted)
    ]
    assert announced == [
        *((ToolStarted, call_id) for call_id in ("missing", "echo", "declined", "declined-gate")),
        *((ToolCompleted, call_id) for call_id in ("missing", "declined", "declined-gate", "echo")),
    ]
    assert {phase for phase, name in seen if name == "echo"} == {"before", "after", "transform"}
    assert len(seen) == 3
    assert record.counted_tool_calls == 3
    assert not record.requirements
    assert record.failing_tools == {"boom": FailingTool(failures=2), "add": FailingTool(failures=3)}
    results = [message for message in model.requests[1].messages if message.role == "tool"]
    assert [m.tool_call_id for m in results] == ["missing", "echo", "declined", "declined-gate"]
    assert [m.get_content_string() for m in results[1:]] == [
        "done (checked)",
        "Run echo by itself.",
        "Run echo by itself.",
    ]
    assert [m.tool_call_error for m in results] == [True, False, True, True]


def test_each_run_compacts_as_its_history_scope(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """An agent's run compacts as the agent, and a leader's as its team."""
    runtime_paths = test_runtime_paths(tmp_path)
    config = bind_runtime_paths(
        Config.model_validate({"agents": {"general": {"display_name": "General"}}}),
        runtime_paths,
    )
    model = ScriptedModel([])
    scopes: list[HistoryScope] = []
    native_scopes: list[HistoryScope] = []
    native_session_runs: list[list[Any]] = []
    real_compaction_hook = mid_turn_compaction_hook
    real_native_hook = native_compaction_after_turn_hook

    def capture_compaction_hook(**kwargs: Any) -> BeforeRequestHook:  # noqa: ANN401
        scopes.append(kwargs["scope"])
        return real_compaction_hook(**kwargs)

    def capture_native_hook(**kwargs: Any) -> Any:  # noqa: ANN401
        native_scopes.append(kwargs["scope"])
        runs = kwargs["session_runs"]
        native_session_runs.append(list(runs() if callable(runs) else runs))
        return real_native_hook(**kwargs)

    monkeypatch.setattr(loop_hooks, "mid_turn_compaction_hook", capture_compaction_hook)
    monkeypatch.setattr(loop_hooks, "native_compaction_after_turn_hook", capture_native_hook)
    stored_run = RunRecord(run_id="stored-1", messages=[Message(role="user", content="prior")])
    storage = RunStorage(
        store=None,
        session=ConversationSession(session_id="s1", kind="agent", owner_id="general", runs=[stored_run]),
        scope=HistoryScope(kind="agent", scope_id="general"),
    )
    turn = _hook_turn(config, runtime_paths, storage=storage)
    team = _built_team(model)

    agent_loop_hooks(_agent_build(model), turn)
    leader_loop_hooks(team, replace(turn, storage=None))

    expected = [
        HistoryScope(kind="agent", scope_id="general"),
        HistoryScope(kind="team", scope_id=team.spec.leader.id),
    ]
    assert scopes == expected
    assert native_scopes == expected
    assert native_session_runs == [[stored_run], []]


@pytest.mark.asyncio
@pytest.mark.parametrize("change", ["model-id", "unrestricted-model-id", "fallback-id", "add-policy", "narrow-caps"])
async def test_participation_builds_judgment_model_from_live_config(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    change: str,
) -> None:
    """The reply model stays pinned, while fallback judgment uses the live models and policy."""
    paths = test_runtime_paths(tmp_path)
    config = Config.model_validate(
        {
            "agents": {"general": {"display_name": "General", "participation": {}}},
            "ai_policy": {"default": ["cloud"]} if change == "model-id" else None,
            "models": {
                "default": {"provider": "synthetic", "id": "old", "tags": ["cloud"], "fallbacks": ["local"]},
                "local": {"provider": "synthetic", "id": "old-local"},
            },
        },
    )
    model = ScriptedModel([answer("old reply model")])
    build = _agent_build(model)
    turn = _hook_turn(config, paths)
    gate = ParticipationGate()
    live = config.model_copy(deep=True)
    if change == "fallback-id":
        live.models["local"].id = "new-local"
    else:
        live.models["default"].id = "new"
    if change == "add-policy":
        live.ai_policy = AIPolicyConfig(default=["cloud"], purposes={"judgment": []})
    elif change == "narrow-caps":
        live.agents["general"].allow_ai_tags = ["local"]
    judge = ScriptedModel([answer('{"action":"respond","reason":"Can help"}')])
    built: list[tuple[str, str]] = []

    def build_adapter(
        model_config: ModelConfig,
        cfg: Config,
        _paths: RuntimePaths,
        *,
        execution_identity: ToolExecutionIdentity | None,
    ) -> ScriptedModel:
        assert execution_identity is None
        assert cfg is live
        built.append((model_config.id, cfg.models["local"].id))
        return judge

    monkeypatch.setattr(provider_registry, "_build_adapter", build_adapter)
    with agent_ai_policy_scope(config, "general"):
        hooks = agent_loop_hooks(build, turn, participation=gate)
        with live_config_context(lambda: live):
            _, record = await run_loop(build.spec, [Message(role="user", content="Need a hand")], hooks=hooks)

    if change in {"model-id", "unrestricted-model-id", "fallback-id"}:
        expected = ("old", "new-local") if change == "fallback-id" else ("new", "old-local")
        assert built == [expected]
        assert gate.approved
        assert len(judge.requests) == 1
        assert record.content == "old reply model"
    else:
        assert gate.decision is not None
        assert gate.decision.reason == "policy_blocked"
        assert not built
        assert not model.requests


@pytest.mark.asyncio
@pytest.mark.parametrize("change", ["unchanged", "policy-rebuild", "metadata-only", "cosmetic-and-budget", "new-route"])
async def test_participation_judgment_resets_replay_only_when_primary_route_changes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    change: str,
) -> None:
    """Rebuilding a provider without a primary route change does not invalidate its replay state."""
    config = Config.model_validate(
        {
            "models": {
                "default": {"provider": "synthetic", "id": "old", "tags": ["approved"]},
                "backup": {"provider": "synthetic", "id": "backup"},
            },
        },
    )
    if change == "policy-rebuild":
        config.ai_policy = AIPolicyConfig(default=["approved"])
    live = config.model_copy(deep=True) if change not in {"unchanged", "policy-rebuild"} else config
    if change == "metadata-only":
        live.models["default"].tags = ["local"]
        live.models["default"].fallbacks = ["backup"]
    elif change == "cosmetic-and-budget":
        live.models["default"].display_name = "Renamed model"
        live.models["default"].context_window = 32_000
    elif change == "new-route":
        live.models["default"].id = "replacement"
    decision = answer('{"action":"respond","reason":"Can help"}')
    reply = answer("Pinned reply")
    rebuilt = change != "unchanged"
    model = ScriptedModel([reply] if rebuilt else [decision, reply])
    judge = ScriptedModel([decision])
    monkeypatch.setattr(provider_registry, "build_model_provider", Mock(return_value=judge))
    gate = ParticipationGate()
    build = _agent_build(model)
    hooks = agent_loop_hooks(build, _hook_turn(config, test_runtime_paths(tmp_path)), participation=gate)
    template = ModelRequest(
        messages=(),
        native_compaction=NativeCompactionReplay(route="original-route", threshold=2_000),
        compact_on_demand=True,
        portable_replay=False,
        retry_budget=object(),
        prompt_hold=tmp_path / "held-prompt.json",
        prompt_hold_pin=[None],
    )

    with live_config_context(lambda: live):
        _, record = await run_loop(
            build.spec,
            [Message(role="user", content="Need a hand")],
            hooks=hooks,
            request_template=template,
        )

    assert gate.approved
    assert record.content == "Pinned reply"
    request = (judge if rebuilt else model).requests[0]
    route_changed = change == "new-route"
    assert request.tool_choice == "none"
    assert request.native_compaction == (None if route_changed else template.native_compaction)
    assert request.compact_on_demand is not route_changed
    assert request.portable_replay is route_changed
    assert request.strip_encrypted_replay is route_changed
    assert request.retry_budget is (None if route_changed else template.retry_budget)
    assert request.prompt_hold == (None if route_changed else template.prompt_hold)
    assert request.prompt_hold_pin is (None if route_changed else template.prompt_hold_pin)
    assert model.requests[-1].native_compaction == template.native_compaction


def test_openrouter_chat_replays_a_primary_route_change_without_signed_or_encrypted_details(tmp_path: Path) -> None:
    """A reloaded primary has no fallback marker, so the replay flag must sanitize the actual Chat body."""
    adapter = build_provider(
        ModelConfig(provider="openrouter", id="anthropic/claude-sonnet-5.5", api_key="test-key"),
        provider_runtime(test_runtime_paths(tmp_path)),
    )
    assert isinstance(adapter, ChatAdapter)
    unsigned = {"type": "reasoning.text", "text": "Look up the weather.", "index": 2}
    details = [
        {"type": "reasoning.text", "text": "Signed thought", "signature": "signed-on-old-route", "index": 0},
        {"type": "reasoning.encrypted", "data": "sealed-on-old-route", "index": 1},
        unsigned,
    ]
    call = tool_call("lookup", "call-1")
    request = ModelRequest(
        messages=[
            Message(
                role="assistant",
                content="Checking the weather.",
                tool_calls=[call],
                provider_data={"reasoning_details": details},
            ),
            Message(role="tool", tool_call_id="call-1", content="Rain."),
        ],
        overrides=RequestOverrides(prompt_cache=False),
        portable_replay=True,
        strip_encrypted_replay=True,
    )

    replay, tool_reply = adapter._request_kwargs(request)["messages"]

    assert replay["content"] == "Checking the weather."
    assert replay["reasoning_details"] == [unsigned]
    [replayed_call] = replay["tool_calls"]
    assert replayed_call["type"] == call["type"]
    assert replayed_call["function"] == call["function"]
    assert tool_reply["tool_call_id"] == replayed_call["id"]
    same_route = adapter._request_kwargs(replace(request, strip_encrypted_replay=False))["messages"][0]
    assert same_route["reasoning_details"] == details


@pytest.mark.asyncio
@pytest.mark.parametrize("restriction", ["no-policy", "other-purpose", "principal", "instance"])
async def test_participation_requires_live_attestation_for_removed_alias(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    restriction: str,
) -> None:
    """A removed alias may judge only when unrestricted, regardless of its old approved tag."""
    config = Config.model_validate(
        {
            "agents": {"general": {"display_name": "General", "participation": {}}},
            "models": {"default": {"provider": "synthetic", "id": "old", "tags": ["approved"]}},
            "ai_policy": {"default": "any", "purposes": {"summary": ["approved"]}},
        },
    )
    live = config.model_copy(deep=True)
    del live.models["default"]
    if restriction == "no-policy":
        live.ai_policy = None
    elif restriction == "principal":
        live.agents["general"].allow_ai_tags = ["approved"]
    elif restriction == "instance":
        live.ai_policy = AIPolicyConfig(default="any", purposes={"judgment": ["approved"]})
    model = ScriptedModel([answer('{"action":"respond","reason":"Can help"}'), answer("Pinned reply")])
    build_provider = Mock(wraps=provider_registry.build_model_provider)
    monkeypatch.setattr(provider_registry, "build_model_provider", build_provider)
    monkeypatch.setattr(provider_registry, "_build_adapter", Mock(return_value=model))
    gate = ParticipationGate()
    build = _agent_build(model)
    turn = _hook_turn(config, test_runtime_paths(tmp_path))
    hooks = agent_loop_hooks(build, turn, participation=gate)
    with agent_ai_policy_scope(config, "general"), live_config_context(lambda: live):
        _, record = await run_loop(build.spec, [Message(role="user", content="Need a hand")], hooks=hooks)

    if restriction in {"no-policy", "other-purpose"}:
        assert len(model.requests) == 2
        assert gate.approved
        assert record.content == "Pinned reply"
    else:
        assert gate.decision == ParticipationDecision(action="error", reason="policy_blocked")
        assert not model.requests
    build_provider.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("has_judge", "content", "reload_before_hooks"),
    [
        pytest.param(False, "Need a hand", False, id="no-judge"),
        pytest.param(True, "Need a hand", False, id="configured-judge"),
        pytest.param(
            True,
            "Please check [Inline file attachment omitted] audit.csv",
            False,
            id="unreadable-reference",
        ),
        pytest.param(
            True,
            "Please check [Inline file attachment omitted] audit.csv",
            True,
            id="reload-before-hooks",
        ),
    ],
)
async def test_reloading_disabled_participation_ends_an_admitted_turn(
    tmp_path: Path,
    *,
    has_judge: bool,
    content: str,
    reload_before_hooks: bool,
) -> None:
    """Opting out stops a pending adaptive turn before either the dedicated or fallback judge runs."""
    config = Config.model_validate({"agents": {"general": {"display_name": "General", "participation": {}}}})
    model = ScriptedModel([answer('{"action":"respond","reason":"Can help"}'), answer("Unsolicited reply")])
    build = _agent_build(model)
    current = config
    paths = test_runtime_paths(tmp_path)
    envelope = request_envelope(agent_name="general", prompt=content)
    request = ResponseRequest(
        thread_history=[],
        prompt=content,
        response_envelope=envelope,
        sources=ResponseSources((envelope.source_event_id,), (envelope.source_event_id,)),
        participation=ParticipationConfig(decline_reaction="👍"),
    )
    gate = _participation_for_request(request, config, paths, config_provider=lambda: current)
    assert gate is not None
    judge = AsyncMock(return_value=ParticipationDecision(action="respond", reason="Can help"))
    gate.decider = judge if has_judge else None
    reloaded = config.model_copy(deep=True)
    reloaded.agents["general"].participation = ParticipationConfig(enabled=False)
    if reload_before_hooks:
        current = reloaded
    hooks = agent_loop_hooks(build, _hook_turn(current, paths), participation=gate)
    current = reloaded

    with live_config_context(lambda: current):
        events, _ = await run_loop(build.spec, [Message(role="user", content=content)], hooks=hooks)

    assert events == [LoopEnded(paused=False)]
    assert gate.decision == ParticipationDecision(action="error", reason="participation_disabled")
    assert gate.is_silent
    assert not gate.is_declined
    assert participation_silence(gate).ending == Suppressed(Suppression.PARTICIPATION_FAILED)
    judge.assert_not_awaited()
    assert not model.requests


def _batch(call_id: str, *, answered: bool) -> list[Message]:
    """Return a request that ends with one call, answered or still waiting for its result."""
    call = {"id": call_id, "type": "function", "function": {"name": "work", "arguments": "{}"}}
    messages = [Message(role="user", content="Do the task"), Message(role="assistant", tool_calls=[call])]
    if answered:
        messages.append(Message(role="tool", content="Done", tool_call_id=call_id, tool_name="work"))
    return messages


@pytest.mark.asyncio
@pytest.mark.parametrize("judge", [False, True], ids=["no_judge", "judge"])
async def test_delegated_child_keeps_owner_steer_for_parent_batch(tmp_path: Path, *, judge: bool) -> None:
    """A delegated child's batch never ends its run for the requester's Steer; the owning parent's resumed batch does.

    The child keeps the notice behavior it had, so the Steer stays queued for the parent, which ends its run once its
    batch records the child's result. A team leader owns its reply as a top-level agent does.
    """
    runtime_paths = test_runtime_paths(tmp_path)
    config = bind_runtime_paths(
        Config.model_validate({"agents": {"general": {"display_name": "General"}}}),
        runtime_paths,
    )
    model = ScriptedModel([])
    turn = _hook_turn(config, runtime_paths)
    build = _agent_build(model)
    child_build = replace(build, tool_jobs=JobActor(name="general", team=False, depth=1, tools={}))
    parent = agent_loop_hooks(build, turn, steering=True)
    child = agent_loop_hooks(child_build, turn)
    leader = leader_loop_hooks(_built_team(model), turn)
    queue = _Conversation()
    queue.bind_active_requester("@alice:localhost")
    judged: list[JudgmentRequest] = []

    async def evaluate(request: JudgmentRequest) -> bool | None:
        judged.append(request)
        return True

    gate = MidTurnGate(active_text="Do the task", evaluate=evaluate, requester_id="@alice:localhost") if judge else None
    queue.mid_turn_gate = gate
    queue.add_waiting_human_message(
        "$steer",
        text="Also print the date",
        requester_id="@alice:localhost",
        mode=MidTurnMode.STEER,
    )
    with queued_message_signal_context(queue, mid_turn_gate=gate):
        assert await child.after_tool_batch[0](_batch("child-work", answered=True), ()) is not True
        assert await child.on_resume_entry[0](_batch("child-work", answered=True), ()) is not True
        assert [message.event_id for message in queue.pending_message_snapshot()] == ["$steer"]
        # The parent's batch waits on the child's result, so its Steer waits for the resume that records it.
        assert await parent.after_tool_batch[0](_batch("delegate", answered=False), ()) is not True
        resumed = _batch("delegate", answered=True)
        assert await parent.on_resume_entry[0](resumed, resumed[-1:]) is True
        # The run ends as its batch stands: no notice joins it and no result changes.
        assert [(message.role, message.content, message.stop_after_tool_call) for message in resumed] == [
            ("user", "Do the task", False),
            ("assistant", None, False),
            ("tool", "Done", False),
        ]
        assert await leader.after_tool_batch[0](_batch("leader-work", answered=True), ()) is True
    assert [message.event_id for message in queue.pending_message_snapshot()] == ["$steer"]
    assert QueuedHumanNoticeReservation(queue, "$steer").stopped_reply


@pytest.mark.asyncio
@pytest.mark.parametrize("boundary", ["after_tool_batch", "on_resume_entry"])
async def test_a_childs_pause_notice_leaves_the_owner_its_cannot_wait(tmp_path: Path, boundary: str) -> None:
    """A child told to pause for a "cannot wait" leaves the verdict to its owner, whose completed batch it ends.

    The owner reuses the verdict the child's judgment cached: no second judgment, no notice of its own, results intact.
    """
    runtime_paths = test_runtime_paths(tmp_path)
    config = bind_runtime_paths(
        Config.model_validate({"agents": {"general": {"display_name": "General"}}}),
        runtime_paths,
    )
    model = ScriptedModel([])
    turn = _hook_turn(config, runtime_paths)
    build = _agent_build(model)
    parent = agent_loop_hooks(build, turn, steering=True)
    child = agent_loop_hooks(replace(build, tool_jobs=JobActor(name="general", team=False, depth=1, tools={})), turn)
    queue = _Conversation()
    queue.bind_active_requester("@alice:localhost")
    judged: list[JudgmentRequest] = []

    async def evaluate(request: JudgmentRequest) -> bool | None:
        judged.append(request)
        return False

    gate = MidTurnGate(
        active_text="Do the task",
        evaluate=evaluate,
        requester_id="@alice:localhost",
        on_stop=queue.mark_stopped_reply,
    )
    queue.mid_turn_gate = gate
    queue.add_waiting_human_message("$stop", text="Stop, wrong file", requester_id="@alice:localhost")
    with queued_message_signal_context(queue, mid_turn_gate=gate):
        child_batch = _batch("child-work", answered=True)
        assert await child.after_tool_batch[0](child_batch, ()) is not True
        assert child_batch[-1].role == "user"
        owner_batch = _batch("delegate", answered=True)
        hook = parent.after_tool_batch[0] if boundary == "after_tool_batch" else parent.on_resume_entry[0]
        assert await hook(owner_batch, owner_batch[-1:]) is True
    assert [(message.role, message.content) for message in owner_batch] == [
        ("user", "Do the task"),
        ("assistant", None),
        ("tool", "Done"),
    ]
    assert len(judged) == 1
    assert QueuedHumanNoticeReservation(queue, "$stop").stopped_reply


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("scenario", "mode", "judgment", "ended"),
    [
        ("final", MidTurnMode.AUTO, False, False),
        ("steer", MidTurnMode.STEER, False, True),
        ("end", MidTurnMode.AUTO, False, True),
        ("queue", MidTurnMode.QUEUE, False, False),
        ("pause", MidTurnMode.AUTO, None, False),
    ],
)
async def test_waiting_messages_intercept_only_proposed_prose_continuations(
    scenario: str,
    mode: MidTurnMode,
    judgment: bool | None,
    *,
    ended: bool,
) -> None:
    """An owner yields to Steer or cannot-wait; a wrap-up gets one pause notice instead of a continuation."""
    queue = _Conversation()
    queue.bind_active_requester("@alice:localhost")
    judged: list[JudgmentRequest] = []

    async def evaluate(request: JudgmentRequest) -> bool | None:
        judged.append(request)
        return judgment

    gate = MidTurnGate(active_text="Work on the draft", evaluate=evaluate, requester_id="@alice:localhost")
    queue.mid_turn_gate = gate
    queue.add_waiting_human_message(
        "$follow-up",
        text="Use the newer draft",
        requester_id="@alice:localhost",
        mode=mode,
    )
    model = ScriptedModel([answer("Draft progress."), answer("Wrap-up.")])

    async def propose(state: LoopState, turn: TurnCompleted) -> TextContinuation:
        assert turn.stop_reason == "end"
        if scenario == "final":
            return PassText()
        if state.request_index > 1 and scenario != "pause":
            return StopText()
        return ContinueText(continuation_notice_message("Keep working"))

    hooks = LoopHooks(continue_after_text=(queued_notice_on_text_continuation(propose, "Wrap up now", steering=True),))
    messages = [Message(role="user", content="Work on the draft")]
    with queued_message_signal_context(queue, mid_turn_gate=gate):
        await run_loop(spec(model), messages, hooks=hooks)
        assert reply_ended_for_follow_up() is ended
    assert len(judged) == (1 if scenario in {"end", "pause"} else 0)
    assert [message.event_id for message in queue.pending_message_snapshot()] == ["$follow-up"]
    assert len(model.requests) == (2 if scenario in {"queue", "pause"} else 1)
    assert sum(is_continuation_notice(message) for message in messages) == (scenario == "queue")
    assert sum(is_queued_notice_message(message) for message in messages) == (scenario == "pause")
