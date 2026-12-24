"""The hooks an agent's run and a team leader's run install on the owned loop, in the order the loop applies them."""

from __future__ import annotations

from dataclasses import replace
from threading import current_thread
from typing import TYPE_CHECKING, Any
from unittest.mock import AsyncMock, Mock

import pytest

from mindroom import loop_hooks, plugin_loop_hooks
from mindroom.agent_loop.build import AgentBuild, AgentSurface
from mindroom.agent_loop.model_loop import ContinueText, LoopEnded, LoopHooks, ModelCallBudget, PassText, StopText
from mindroom.agent_loop.prompt import PromptSpec
from mindroom.agent_loop.spec import AgentSpec, RunContext, UnstoredSession
from mindroom.ai_policy import agent_ai_policy_scope
from mindroom.ai_runtime import (
    queued_message_signal_context,
    queued_notice_on_text_continuation,
    reply_ended_for_follow_up,
)
from mindroom.approval.placement import freeze_worker_approval_options
from mindroom.config.ai_policy import AIPolicyConfig
from mindroom.config.main import Config
from mindroom.config.participation import ParticipationConfig
from mindroom.final_delivery import Suppressed, Suppression
from mindroom.history.compaction_status import carry_live_compaction_request, settle_compaction_at_loop_end
from mindroom.history.mid_turn_compaction import mid_turn_compaction_hook
from mindroom.history.native_compaction_hook import native_compaction_after_turn_hook
from mindroom.history.summary_message import compaction_summary_message
from mindroom.history.types import HistoryScope
from mindroom.hooks.context import (
    AfterAnswerContext,
    BeforeRequestContext,
    HookBindings,
    RequestMessage,
    RequestToolCall,
    ToolAfterCallContext,
    ToolBeforeBatchContext,
    ToolBeforeCallContext,
    ToolResultTransformContext,
)
from mindroom.hooks.decorators import hook
from mindroom.hooks.enrichment import continuation_notice_message
from mindroom.hooks.types import (
    EVENT_TOOL_AFTER_CALL,
    EVENT_TOOL_BEFORE_BATCH,
    EVENT_TOOL_BEFORE_CALL,
    EVENT_TOOL_RESULT_TRANSFORM,
)
from mindroom.llm.errors import AuthenticationFailed
from mindroom.llm.events import ToolCompleted, ToolStarted
from mindroom.llm.message_meta import MessageMeta
from mindroom.llm.messages import Message, is_continuation_notice, is_queued_notice_message
from mindroom.llm.provider import DeferredTools, ModelRequest, NativeCompactionReplay
from mindroom.llm.runs import FailingTool, RunRecord, ToolExecution
from mindroom.llm.tool_search import resolve_call_tool_calls
from mindroom.loop_hooks import HookTurn, agent_loop_hooks, leader_loop_hooks
from mindroom.mid_turn import MidTurnGate, MidTurnMode
from mindroom.participation import ParticipationDecision, ParticipationGate
from mindroom.providers import registry as provider_registry
from mindroom.providers.anthropic.native_compaction import native_replay_messages_for_route
from mindroom.providers.anthropic.wire import format_claude_messages
from mindroom.providers.openai.responses_wire import ResponsesWire, responses_request_kwargs
from mindroom.providers.openai.settings import ResponsesSettings
from mindroom.reply_turn.locked_turn import participation_silence
from mindroom.reply_turn.request import ResponseRequest
from mindroom.response_lifecycle import QueuedHumanNoticeReservation, _Conversation
from mindroom.response_runner import _participation_for_request
from mindroom.response_sources import ResponseSources
from mindroom.run_storage import RunStorage
from mindroom.session_storage.types import ConversationSession
from mindroom.teams.members import BuiltTeam
from mindroom.tool_jobs.execution import JobActor
from mindroom.tool_system.context_scope import detached_requester_context
from mindroom.tool_system.invocation import JobAdmission
from mindroom.tool_system.runtime_context import DetachedRequesterContext, detached_tool_scope, live_config_context
from mindroom.tool_system.tool_hooks import build_tool_hook_middleware
from mindroom.tool_system.toolkits import adapt_toolkit
from mindroom.tool_system.worker_routing import ToolExecutionIdentity
from mindroom.tools.shell import shell_tools
from tests.agent_loop.helpers import add, boom, gated, run_loop, run_record, spec, toolkit
from tests.authorization_helpers import isolated_membership_index
from tests.fakes.scripted_model import Await, ScriptedModel, answer, calls, tool_call
from tests.history_helpers import replay_settings
from tests.identity_helpers import persist_entity_accounts
from tests.runtime_fixture_helpers import bind_runtime_paths, test_runtime_paths
from tests.support.plugins import publish_hook_plugin
from tests.support.turn_inputs import request_envelope
from tests.teams.squad import team_spec

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path
    from typing import Literal

    from mindroom.agent_loop.model_loop import BeforeRequestHook, LoopState, TextContinuation
    from mindroom.config.models import ModelConfig
    from mindroom.constants import RuntimePaths
    from mindroom.history.types import ResolvedHistorySettings
    from mindroom.judgment.state import JudgmentRequest
    from mindroom.llm.provider import TurnCompleted
    from mindroom.tool_system.invocation import ToolCall, ToolNext
    from mindroom.tool_system.tool_function import AdaptedToolkit


async def _middleware(call: ToolCall, call_next: ToolNext) -> object:
    return await call_next(call.arguments)


def _stages(hooks: Sequence[object]) -> list[str]:
    """Name each hook by the factory that built it."""
    return [hook.__qualname__.split(".")[0] for hook in hooks]


def _agent_build(model: ScriptedModel, *toolkits: AdaptedToolkit) -> AgentBuild:
    return AgentBuild(
        spec=AgentSpec(id="general", name="General", model=model, system_messages=(), toolkits=toolkits),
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


def _built_team(model: ScriptedModel, *toolkits: AdaptedToolkit) -> BuiltTeam:
    return BuiltTeam(
        spec=team_spec("squad", "Squad", model, "You lead the squad.", (), toolkits=toolkits),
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


def test_agent_and_leader_runs_install_their_hooks_in_order(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Both runs share one policy; the leader has no gate, job definitions, or tool search.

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
    shell = adapt_toolkit(shell_tools()(runtime_paths=runtime_paths, named_workers=True), key="shell")
    build = _agent_build(model, shell)
    turn = _hook_turn(config, runtime_paths)
    settled = Mock()
    settled.attach_mock(Mock(wraps=freeze_worker_approval_options), "freeze")
    settled.attach_mock(Mock(wraps=settle_compaction_at_loop_end), "compact")
    monkeypatch.setattr(loop_hooks, "freeze_worker_approval_options", settled.freeze)
    monkeypatch.setattr(loop_hooks, "settle_compaction_at_loop_end", settled.compact)

    agent = agent_loop_hooks(
        build,
        turn,
        participation=ParticipationGate(),
    )
    leader = leader_loop_hooks(_built_team(model, shell), turn)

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
    assert _stages(agent.continue_after_text) == [
        "answer_plugins",
        "queued_notice_on_text_continuation",
        "queued_notice_on_text_continuation",
    ]
    assert _stages(leader.continue_after_text) == ["answer_plugins", "queued_notice_on_text_continuation"]
    assert agent.answer_tool_calls is not None
    assert leader.answer_tool_calls is not None
    assert agent.rewrite_tool_calls is resolve_call_tool_calls
    assert leader.rewrite_tool_calls is None
    # The agent's calls run through its tool-call policy behind the admission of its tool jobs.
    assert isinstance(agent.tool_middleware[0], JobAdmission)
    assert agent.tool_middleware[1:] == leader.tool_middleware == (_middleware,)
    for hooks in (agent, leader):
        assert hooks.on_run_start is carry_live_compaction_request
        assert hooks.optional_input is not None
        assert _stages(hooks.after_turn) == ["unread_tool_result_hooks", "native_compaction_after_turn_hook"]
        assert _stages(hooks.after_tool_batch) == ["queued_notice_after_tool_batch", "job_notice_hook"]
        assert _stages(hooks.on_resume_entry) == ["queued_notice_on_resume_entry"]
        record = run_record()
        tool = ToolExecution(tool_call_id="worker", tool_name="run_worker_command", requires_confirmation=True)
        record.tools = [tool]
        run = RunContext(run_id=record.run_id, session=UnstoredSession("session"))
        assert hooks.on_loop_end is not None
        settled.reset_mock()
        hooks.on_loop_end([], record, run, paused=True, interrupted=False, results_unsent=True)
        assert tool.worker_approval_options == {}
        assert [entry[0] for entry in settled.mock_calls] == ["freeze", "compact"]


@pytest.mark.asyncio
@pytest.mark.parametrize("registered_toolkit", ["shell", "other"], ids=["worker", "homonym"])
async def test_headless_leader_batch_policy_runs_before_per_call_hooks(
    tmp_path: Path,
    registered_toolkit: str,
) -> None:
    """The shared planner sees admitted siblings and can decline them without per-call middleware or a pause."""
    paths = test_runtime_paths(tmp_path)
    config = bind_runtime_paths(Config(), paths)
    seen: list[tuple[str, str]] = []
    policy_name = "run_shell_command" if registered_toolkit == "shell" else "run_worker_command"

    async def run_worker_command(worker: str, args: str) -> str:
        assert worker == "box"
        return args

    agent_name = "squad"
    requester = "@alice:example.org"
    session = "session-1"

    @hook(EVENT_TOOL_BEFORE_BATCH, agents=(agent_name,))
    async def plan(ctx: ToolBeforeBatchContext) -> None:
        assert [(call.index, call.tool_name, call.paused) for call in ctx.calls] == [
            (1, policy_name, False),
            (2, "boom", False),
            (3, "add", True),
        ]
        assert (ctx.agent_name, ctx.requester_id, ctx.session_id) == (agent_name, requester, session)
        assert (ctx.room_id, ctx.thread_id, ctx.shown) == (None, None, False)
        assert ctx.calls[0].arguments == {"worker": "box", "args": "done"}
        for call in ctx.calls:
            if call.tool_name != policy_name:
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
                tool_call("run_worker_command", "echo", worker="box", args="done"),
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
    agent = spec(
        model,
        toolkit(run_worker_command, name=registered_toolkit, registered_toolkit=registered_toolkit),
        toolkit(boom),
        gated(add),
        max_tool_calls_per_turn=3,
    )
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
    assert seen == [(phase, policy_name) for phase in ("before", "transform", "after")]
    assert "run_worker_command" in {tool.tool_name for tool in record.tools}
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


@pytest.mark.parametrize("minimal", [False, True], ids=["standard", "minimal"])
def test_each_run_compacts_as_its_history_scope(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    minimal: bool,
) -> None:
    """An agent compacts as itself, a leader as its team, and only minimal mode hides the tool cap."""
    runtime_paths = test_runtime_paths(tmp_path)
    config = bind_runtime_paths(
        Config.model_validate({"agents": {"general": {"display_name": "General"}}}),
        runtime_paths,
    )
    model = ScriptedModel([])
    scopes: list[HistoryScope] = []
    show_tool_limits: list[bool] = []
    native_scopes: list[HistoryScope] = []
    native_session_runs: list[list[Any]] = []
    real_compaction_hook = mid_turn_compaction_hook
    real_native_hook = native_compaction_after_turn_hook

    def capture_compaction_hook(**kwargs: Any) -> BeforeRequestHook:  # noqa: ANN401
        scopes.append(kwargs["scope"])
        show_tool_limits.append(kwargs.get("show_tool_limit", True))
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

    agent = _agent_build(model)
    if minimal:
        agent = replace(agent, surface=replace(agent.surface, mode="minimal"))
    agent_loop_hooks(agent, turn)
    leader_loop_hooks(team, replace(turn, storage=None))

    expected = [
        HistoryScope(kind="agent", scope_id="general"),
        HistoryScope(kind="team", scope_id=team.spec.leader.id),
    ]
    assert scopes == expected
    assert show_tool_limits == [not minimal, True]
    assert native_scopes == expected
    assert native_session_runs == [[stored_run], []]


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


@pytest.mark.asyncio
@pytest.mark.parametrize("restriction", ["instance", "principal"])
async def test_reloading_judgment_denial_blocks_both_participation_models(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    restriction: str,
) -> None:
    """An admitted reply cannot use its chat permission when a live policy denies its dedicated judge."""
    config = Config.model_validate(
        {
            "agents": {"general": {"display_name": "General", "participation": {}}},
            "models": {
                "default": {"provider": "synthetic", "id": "cloud-reply", "tags": ["cloud"]},
                "judge": {"provider": "synthetic", "id": "local-judge", "tags": ["local"]},
            },
            "judgments": {"default": {"provider": "llm", "model": "judge"}},
        },
    )
    paths = test_runtime_paths(tmp_path)
    persist_entity_accounts(config, paths)
    prompt = "Need a hand"
    envelope = request_envelope(agent_name="general", prompt=prompt)
    request = ResponseRequest(
        thread_history=(),
        prompt=prompt,
        response_envelope=envelope,
        sources=ResponseSources((envelope.source_event_id,), (envelope.source_event_id,)),
        participation=config.agents["general"].participation,
    )
    judge = ScriptedModel([answer('{"decision": true}')])
    reply = ScriptedModel([answer('{"action":"respond","reason":"Can help"}'), answer("Unsolicited reply")])
    adapters = {"cloud-reply": reply, "local-judge": judge}
    monkeypatch.setattr(provider_registry, "_build_adapter", lambda model, *_args, **_kwargs: adapters[model.id])
    build = _agent_build(reply)
    current = config
    with agent_ai_policy_scope(config, "general"), live_config_context(lambda: current):
        gate = _participation_for_request(request, config, paths, config_provider=lambda: current)
        assert gate is not None
        assert gate.decider is not None
        hooks = agent_loop_hooks(build, _hook_turn(config, paths), participation=gate)
        current = config.model_copy(deep=True)
        if restriction == "instance":
            current.ai_policy = AIPolicyConfig(default="any", purposes={"judgment": []})
        else:
            current.agents["general"].allow_ai_tags = []
        events, _ = await run_loop(build.spec, [Message(role="user", content=prompt)], hooks=hooks)

    assert not judge.requests
    assert not reply.requests
    assert events == [LoopEnded(paused=False)]
    assert gate.decision == ParticipationDecision(action="error", reason="policy_blocked")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("change", "model_name"),
    [("matching", "default"), ("matching", "default@high"), ("repointed", "default"), ("removed", "default")],
)
async def test_participation_checks_live_tags_on_pinned_judgment_routes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    change: str,
    model_name: str,
) -> None:
    """A live tag attests only to the same destination; allowed routes keep the turn's fallback order."""
    config = Config.model_validate(
        {
            "models": {
                "default": {
                    "provider": "ollama",
                    "id": "primary",
                    "tags": ["local"],
                    "fallbacks": ["cloud", "backup"],
                    "reasoning": {"levels": ["low", "high"], "default": "low"},
                },
                "cloud": {"provider": "synthetic", "id": "cloud", "tags": ["local"]},
                "backup": {"provider": "synthetic", "id": "backup", "tags": ["local"]},
            },
        },
    )
    live = config.model_copy(deep=True)
    live.ai_policy = AIPolicyConfig(default="any", purposes={"judgment": ["local"]})
    live.models["default"].fallbacks.clear()
    live.models["cloud"].tags.clear()
    if change == "repointed":
        live.models["default"].id = "new-primary"
    elif change == "removed":
        del live.models["default"]

    async def primary_rejected() -> None:
        msg = "Test primary credentials expired"
        raise AuthenticationFailed(msg, provider="ollama")

    primary = ScriptedModel([[Await(primary_rejected)], answer("Pinned reply")])
    backup = ScriptedModel([answer('{"action":"respond","reason":"Can help"}')])
    adapters = {"primary": primary, "backup": backup}
    built: list[str] = []

    def adapter(model: ModelConfig, *_args: object, **_kwargs: object) -> ScriptedModel:
        if model.id == "primary":
            assert model.reasoning is not None
            assert model.reasoning.default == ("high" if model_name.endswith("@high") else "low")
        built.append(model.id)
        return adapters[model.id]

    monkeypatch.setattr(provider_registry, "_build_adapter", adapter)
    gate = ParticipationGate()
    build = _agent_build(primary)
    turn = replace(_hook_turn(config, test_runtime_paths(tmp_path)), model_name=model_name)
    hooks = agent_loop_hooks(build, turn, participation=gate)
    with live_config_context(lambda: live):
        _, record = await run_loop(build.spec, [Message(role="user", content="Need a hand")], hooks=hooks)

    if change == "matching":
        assert gate.decision == ParticipationDecision(action="respond", reason="Can help")
        assert record.content == "Pinned reply"
        assert built == ["primary", "backup"]
        assert len(primary.requests) == 2
        assert primary.requests[0].tool_choice == "none"
        assert len(backup.requests) == 1
    else:
        assert gate.decision == ParticipationDecision(action="error", reason="policy_blocked")
        assert not built
        assert not primary.requests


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

    # A wrap-up must finish cleanly even when it spends the last allowed request.
    hooks = LoopHooks(
        continue_after_text=(queued_notice_on_text_continuation(propose, "Wrap up now", steering=True),),
        model_call_budget=ModelCallBudget(limit=2),
    )
    messages = [Message(role="user", content="Work on the draft")]
    with queued_message_signal_context(queue, mid_turn_gate=gate):
        events, _ = await run_loop(spec(model), messages, hooks=hooks)
        assert reply_ended_for_follow_up() is ended
    assert events[-1] == LoopEnded(paused=False)
    assert len(judged) == (1 if scenario in {"end", "pause"} else 0)
    assert [message.event_id for message in queue.pending_message_snapshot()] == ["$follow-up"]
    assert len(model.requests) == (2 if scenario in {"queue", "pause"} else 1)
    assert sum(is_continuation_notice(message) for message in messages) == (scenario == "queue")
    assert sum(is_queued_notice_message(message) for message in messages) == (scenario == "pause")


@pytest.mark.asyncio
@pytest.mark.parametrize("echo", [False, True])
async def test_no_op_rewrite_keeps_the_prepared_request_object(tmp_path: Path, echo: bool) -> None:
    """A missing hook and an exact echo leave the request object alone."""
    paths = test_runtime_paths(tmp_path)
    config = bind_runtime_paths(Config(), paths)
    model = ScriptedModel([answer("Done")])
    build = _agent_build(model)
    seen = []

    @hook("turn:before_request")
    async def echo_messages(ctx: BeforeRequestContext) -> list[RequestMessage]:
        seen.extend(ctx.messages)
        return list(ctx.messages)

    if echo:
        plugins = publish_hook_plugin(config, paths, "echo", [echo_messages])
        build = replace(build, tool_hook_registry=plugins.hooks)
    hooks = agent_loop_hooks(build, _hook_turn(config, paths))
    rewrite = hooks.rewrite_request
    assert rewrite is not None
    checked = []

    async def check(state: LoopState, request: ModelRequest) -> ModelRequest:
        assert await rewrite(state, request) is request
        checked.append(request)
        return request

    await run_loop(spec(model), [Message(role="user", content="Start")], hooks=replace(hooks, rewrite_request=check))
    assert model.requests[0].messages is checked[0].messages
    assert bool(seen) is echo


@pytest.mark.asyncio
@pytest.mark.parametrize("route", ["claude", "responses"])
async def test_assistant_rewrite_reaches_real_adapter_without_stale_provider_text(
    tmp_path: Path,
    route: str,
) -> None:
    """Both adapters replay stored provider text unless a plugin changed the corresponding message."""
    paths = test_runtime_paths(tmp_path)
    config = bind_runtime_paths(Config(), paths)
    model = ScriptedModel([answer("Done")])

    @hook("turn:before_request")
    async def rewrite(ctx: BeforeRequestContext) -> tuple[RequestMessage, ...]:
        return tuple(replace(m, text="Plugin text") if m.id == "changed" else m for m in ctx.messages)

    def data(text: str) -> dict[str, Any]:
        if route == "claude":
            return {"claude_blocks": [{"type": "text", "text": text}]}
        return {
            "mindroom_response_output": [
                {"type": "reasoning", "encrypted_content": f"{text} replay"},
                {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": text}]},
            ],
        }

    a = Message(role="assistant", id="changed", content="canonical", provider_data=data("stale provider text"))
    b = Message(
        role="assistant",
        content="kept provider text" if route == "responses" else "also canonical",
        provider_data=data("kept provider text"),
    )
    messages = [
        Message(role="user", content="Start"),
        a,
        Message(role="user", content="Next"),
        b,
        Message(role="user", content="End"),
    ]
    plugins = publish_hook_plugin(config, paths, "rewrite", [rewrite])
    build = replace(_agent_build(model), tool_hook_registry=plugins.hooks)
    await run_loop(spec(model), messages, hooks=agent_loop_hooks(build, _hook_turn(config, paths)))
    [request] = model.requests
    assert request.messages[3] is b
    assert request.messages[1].provider_data is None
    if route == "claude":
        body = format_claude_messages(
            request.messages,
            append_trailing_user_message=False,
            earlier_thinking=True,
            provider="Anthropic",
        ).messages
    else:
        body = responses_request_kwargs(
            model_id="scripted",
            request=request,
            settings=ResponsesSettings(),
            wire=ResponsesWire(route="openai", store=True, explicit_breakpoint=False, default_instructions=""),
            provider="OpenAI",
        )["input"]
    rendered = str(body)
    assert "Plugin text" in rendered
    assert "kept provider text" in rendered
    assert "stale provider text" not in rendered
    if route == "responses":
        assert "kept provider text replay" in rendered
    assert messages[1] is a
    assert a.authored_text() == "canonical"


@pytest.mark.asyncio
async def test_queued_steer_intercepts_a_plugin_continuation(tmp_path: Path) -> None:
    """A newer message keeps its pending slot and no plugin notice enters the ended run."""
    paths = test_runtime_paths(tmp_path)
    config = bind_runtime_paths(Config(), paths)
    queue = _Conversation()
    queue.bind_active_requester("@alice:localhost")

    @hook("turn:after_answer")
    async def decide(ctx: AfterAnswerContext) -> None:
        queue.add_waiting_human_message(
            "$follow-up",
            text="Use the new draft",
            requester_id="@alice:localhost",
            mode=MidTurnMode.STEER,
        )
        ctx.continue_with("Work on the old draft")

    model = ScriptedModel([answer("Progress")])
    plugins = publish_hook_plugin(config, paths, "queue", [decide])
    build = replace(_agent_build(model), tool_hook_registry=plugins.hooks)
    hooks = agent_loop_hooks(build, _hook_turn(config, paths), steering=True)
    messages = [Message(role="user", content="Start")]
    with queued_message_signal_context(queue):
        await run_loop(spec(model), messages, hooks=hooks)
        assert reply_ended_for_follow_up()
    assert [m.event_id for m in queue.pending_message_snapshot()] == ["$follow-up"]
    assert [m.content for m in messages] == ["Start", "Progress"]


@pytest.mark.asyncio
@pytest.mark.parametrize("change", ["role", "array", "null", "malformed", "reversed", "separated", "existing"])
async def test_invalid_rewrite_cannot_introduce_non_replayable_messages(tmp_path: Path, change: str) -> None:
    """Reject new malformed messages or split batches, without rejecting a preexisting odd shape."""
    paths = test_runtime_paths(tmp_path)
    config = bind_runtime_paths(Config(), paths)
    model = ScriptedModel([answer("Done")])
    user, call, result = (
        Message(role="user", content="Start"),
        Message(role="assistant", tool_calls=[tool_call("read", "call")]),
        Message(role="tool", tool_call_id="call", content="Found"),
    )
    tail = Message(role="user", content="Finish")
    original = [user, call, tail, result] if change == "existing" else [user, call, result, tail]

    @hook("turn:before_request")
    async def rewrite(ctx: BeforeRequestContext) -> tuple[RequestMessage, ...]:
        first, second, third, fourth = ctx.messages
        if change == "role":
            return (*ctx.messages, RequestMessage(role="developer", text="bad"))  # type: ignore[arg-type]
        if change == "reversed":
            return first, third, second, fourth
        if change == "separated":
            return first, second, fourth, third
        if change == "existing":
            return replace(first, text="Reworded"), second, third, fourth
        args = {"array": "[]", "null": "null", "malformed": "{"}[change]
        new = RequestToolCall(id="another", name="read", arguments=args)
        return (
            *ctx.messages,
            RequestMessage(role="assistant", tool_calls=(new,)),
            RequestMessage(role="tool", tool_call_id=new.id, text="Another result"),
        )

    plugins = publish_hook_plugin(config, paths, "replay-shape", [rewrite])
    hooks = agent_loop_hooks(replace(_agent_build(model), tool_hook_registry=plugins.hooks), _hook_turn(config, paths))
    await run_loop(spec(model), list(original), hooks=hooks)
    expected = [replace(user, content="Reworded"), *original[1:]] if change == "existing" else original
    assert list(model.requests[0].messages) == expected


@pytest.mark.asyncio
@pytest.mark.parametrize(("role", "existing"), [("user", False), ("system", False), ("tool", False), ("user", True)])
async def test_only_new_assistant_messages_can_carry_tool_calls(
    tmp_path: Path,
    role: Literal["user", "system", "tool"],
    existing: bool,
) -> None:
    """Reject new misplaced calls without preventing a text rewrite of stored messages."""
    paths = test_runtime_paths(tmp_path)
    config = bind_runtime_paths(Config(), paths)
    model = ScriptedModel([answer("Done")])
    user = Message(role="user", content="Start", tool_calls=[tool_call("read", "misplaced")] if existing else None)
    original = [
        user,
        Message(role="assistant", tool_calls=[tool_call("read", "paired")]),
        Message(role="tool", tool_call_id="paired", content="Found"),
    ]

    @hook("turn:before_request")
    async def rewrite(ctx: BeforeRequestContext) -> tuple[RequestMessage, ...]:
        if existing:
            return (replace(ctx.messages[0], text="Reworded"), *ctx.messages[1:])
        new = RequestMessage(
            role=role,
            text="New message",
            tool_calls=(RequestToolCall(id="misplaced", name="read", arguments="{}"),),
            tool_call_id="paired" if role == "tool" else None,
        )
        return (*(ctx.messages[:-1] if role == "tool" else ctx.messages), new)

    plugins = publish_hook_plugin(config, paths, "misplaced-calls", [rewrite])
    hooks = agent_loop_hooks(replace(_agent_build(model), tool_hook_registry=plugins.hooks), _hook_turn(config, paths))
    await run_loop(spec(model), list(original), hooks=hooks)
    expected = [replace(user, content="Reworded"), *original[1:]] if existing else original
    assert list(model.requests[0].messages) == expected


@pytest.mark.asyncio
@pytest.mark.parametrize("route", ["claude", "responses"])
@pytest.mark.parametrize("change", ["append", "prefix", "no-checkpoint"])
async def test_rewrite_replays_native_checkpoint_only_for_the_same_prefix(
    tmp_path: Path,
    route: str,
    change: str,
) -> None:
    """A tail addition keeps native replay; a changed covered message sends the full rewritten history."""
    paths = test_runtime_paths(tmp_path)
    config = bind_runtime_paths(Config(), paths)
    model = ScriptedModel([answer("Done")])
    native = NativeCompactionReplay(route="fixture-route", threshold=900)
    checkpoint = (
        {"type": "compaction", "content": "stored-checkpoint"}
        if route == "claude"
        else {"type": "compaction", "id": "cmp_1", "encrypted_content": "stored-checkpoint"}
    )
    messages = [Message(role="user", content="Covered prompt")]
    if change != "no-checkpoint":
        messages.append(
            Message(
                role="assistant",
                content="Covered answer",
                meta=MessageMeta(
                    native_compaction={"route": native.route, "items": [checkpoint], "checkpoint_prefix": True},
                ),
            ),
        )
    messages.append(Message(role="user", content="Next request"))

    @hook("turn:before_request")
    async def rewrite(ctx: BeforeRequestContext) -> tuple[RequestMessage, ...]:
        if change == "prefix":
            return replace(ctx.messages[0], text="Rewritten prompt"), *ctx.messages[1:]
        return *ctx.messages, RequestMessage(role="user", text="Plugin tail")

    plugins = publish_hook_plugin(config, paths, "native-rewrite", [rewrite])
    build = replace(_agent_build(model), tool_hook_registry=plugins.hooks)
    await run_loop(
        spec(model),
        messages,
        hooks=agent_loop_hooks(build, _hook_turn(config, paths)),
        request_template=ModelRequest(messages=(), native_compaction=native),
    )
    [request] = model.requests
    assert request.native_compaction is (None if change == "prefix" else native)
    if route == "claude":
        projected, _ = native_replay_messages_for_route(
            request.messages,
            route=request.native_compaction.route if request.native_compaction else None,
            manual_thinking=False,
        )
        body = format_claude_messages(
            projected,
            append_trailing_user_message=False,
            earlier_thinking=True,
            provider="Anthropic",
        ).messages
    else:
        body = responses_request_kwargs(
            model_id="scripted",
            request=request,
            settings=ResponsesSettings(),
            wire=ResponsesWire(route="openai", store=True, explicit_breakpoint=False, default_instructions=""),
            provider="OpenAI",
        )["input"]
    wire_text = str(body)
    assert ("stored-checkpoint" in wire_text) is (change == "append")
    assert ("Covered prompt" in wire_text) is (change == "no-checkpoint")
    assert ("Rewritten prompt" in wire_text) is (change == "prefix")
    assert ("Covered answer" in wire_text) is (change == "prefix")
    assert "Next request" in wire_text


@pytest.mark.asyncio
@pytest.mark.parametrize("run_local", [False, True])
async def test_compaction_summary_views_are_context(tmp_path: Path, run_local: bool) -> None:
    """A plugin selecting the last genuine user message does not mistake a built-in summary for the request."""
    paths = test_runtime_paths(tmp_path)
    config = bind_runtime_paths(Config(), paths)
    model = ScriptedModel([answer("Done")])
    seen = []

    @hook("turn:before_request")
    async def read(ctx: BeforeRequestContext) -> None:
        seen.extend(m.text for m in ctx.messages if m.role == "user" and not m.is_context)

    plugins = publish_hook_plugin(config, paths, "context-view", [read])
    build = replace(_agent_build(model), tool_hook_registry=plugins.hooks)
    messages = [
        Message(role="user", content="User request"),
        compaction_summary_message("Earlier context", run_local=run_local),
    ]
    await run_loop(spec(model), messages, hooks=agent_loop_hooks(build, _hook_turn(config, paths)))
    assert seen == ["User request"]


@pytest.mark.asyncio
async def test_preparing_hook_views_runs_off_loop(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The history preparation and its snapshots run together on a worker, not on the hook's loop."""
    paths = test_runtime_paths(tmp_path)
    config = bind_runtime_paths(Config(), paths)
    model = ScriptedModel([answer("Done")])
    view = plugin_loop_hooks._request_view
    history = plugin_loop_hooks._whole_request_history
    threads = []
    seen: list[str] = []

    def observed_history(
        turn: HookTurn,
        scope: HistoryScope,
        settings: ResolvedHistorySettings,
        messages: Sequence[Message],
    ) -> Sequence[Message]:
        threads.append(current_thread())
        return history(turn, scope, settings, messages)

    def observed_view(message: Message) -> RequestMessage:
        threads.append(current_thread())
        return view(message)

    @hook("turn:before_request")
    async def see(ctx: BeforeRequestContext) -> None:
        seen.append(ctx.messages[-1].text)

    monkeypatch.setattr(plugin_loop_hooks, "_whole_request_history", observed_history)
    monkeypatch.setattr(plugin_loop_hooks, "_request_view", observed_view)
    plugins = publish_hook_plugin(config, paths, "view-thread", [see])
    build = replace(_agent_build(model), tool_hook_registry=plugins.hooks)
    await run_loop(
        spec(model),
        [Message(role="user", content="Start")],
        hooks=agent_loop_hooks(build, _hook_turn(config, paths)),
    )
    assert seen == ["Start"]
    assert len(threads) == 2
    assert threads[0] is threads[1]
    assert threads[0] is not current_thread()
