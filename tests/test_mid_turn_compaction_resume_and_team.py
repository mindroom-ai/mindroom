"""Mid-turn compaction across approval resumes and team runs, on the owned loop.

The approval cases run one agent turn through ``run_agent`` under the hooks a reply installs, pause it on a gated
call, and resume it through ``ResumeRunner`` as a saved approval does. The team cases drive the ``squad`` team of
``tests/team_turn_helpers.py`` through the team envelope, where the leader's and each member run's hooks compact
their own loops.
"""
# ruff: noqa: D103

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any
from unittest.mock import Mock
from uuid import uuid4

import pytest

from mindroom import agents
from mindroom.agent_loop.build import prompt_for_turn
from mindroom.agent_loop.run import run_agent
from mindroom.agent_loop.spec import RunContext
from mindroom.agent_reply_membership import AgentReplyMembershipIndex
from mindroom.approval.resume import ResumeDecisions, ResumeRunner, forward_resume, resume_from_session
from mindroom.config.approval import ApprovalRuleConfig
from mindroom.config.main import Config
from mindroom.config.models import ModelConfig
from mindroom.event_journal.approval_calls import ApprovalCall, approval_arguments_digest
from mindroom.history.compaction_status import settle_compaction_at_loop_end
from mindroom.history.replay import configured_replay_plan
from mindroom.history.request_messages import TurnMessages, build_request, replayed_history
from mindroom.history.storage import new_scope_session
from mindroom.history.summary_call import SummaryBudgetExceededError
from mindroom.history.summary_message import is_compaction_summary
from mindroom.history.types import MID_TURN_COMPACTION_QUEUED_TEXT, CompactionOutcome
from mindroom.history.unread_tool_results import tool_results_handoff
from mindroom.llm.errors import ModelSafeguardRefusal
from mindroom.llm.events import RunFinished
from mindroom.llm.messages import Message, is_compaction_status_message
from mindroom.llm.provider import TurnCompleted
from mindroom.llm.runs import RunRecord, RunStatus
from mindroom.llm.usage import MessageMetrics, TokenCounts
from mindroom.loop_hooks import HookTurn, agent_loop_hooks
from mindroom.media_inputs import MediaInputs
from mindroom.providers import registry
from mindroom.providers.anthropic.wire import format_claude_messages
from mindroom.providers.claude_wire_blocks import CLAUDE_BLOCKS_KEY
from mindroom.response_turn import CompletedApprovalRun, PausedAttempt, ResponsePausedForApproval
from mindroom.run_metadata_keys import PAUSED_HANDOFF_KEY, PAUSED_TOOL_NOTICES_KEY
from mindroom.run_storage import RunStorage
from mindroom.session_storage.agent_storage import create_session_storage
from mindroom.session_storage.store import persist_to
from mindroom.session_storage.summary_rows import folded_tool_call_ids
from mindroom.teams import envelope as team_envelope
from mindroom.tool_system.authoring import Toolkit
from mindroom.tool_system.plugins import config_plugins
from mindroom.tool_system.runtime_context import DetachedRequesterContext, detached_authority_scope, live_config_context
from mindroom.tool_system.worker_routing import ToolExecutionIdentity, build_requester_execution_identity
from mindroom.usage.stats import collect_admin_usage
from mindroom.usage.storage import COMPACTED_REQUESTS_METADATA_KEY, run_usage_snapshot
from tests.agent_loop.helpers import external
from tests.fakes.scripted_model import Await, ScriptedModel, answer, calls, tool_call, usage
from tests.fakes.summary_model import summary_model
from tests.history_helpers import (
    TEST_AGENT_SCOPE,
    TOOL_RESULT,
    RecordingCompactionLifecycle,
    SummaryCalls,
    ToolLoopModel,
    _completed_team_run,
    _team_session,
    folds_of,
    log_of,
    seeded_storage,
    summary_rows_of,
    unread_tool_results_data,
)
from tests.runtime_fixture_helpers import bind_runtime_paths, test_runtime_paths
from tests.scripted_agent_helpers import registered_toolkit
from tests.support.sessions import seed_session
from tests.support.turn_mocks import install_model_providers
from tests.team_turn_helpers import (
    SESSION_ID,
    TEAM_SCOPE,
    ProbeToolkit,
    TeamTurn,
    member_approval,
    squad_turn,
)
from tests.turn_model_helpers import turn_model

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Iterator, Sequence
    from pathlib import Path

    from mindroom.agent_loop.build import AgentBuild
    from mindroom.agent_loop.model_loop import AfterToolBatchHook, LoopHooks
    from mindroom.constants import RuntimePaths
    from mindroom.llm.events import RunEvent
    from mindroom.llm.provider import ModelRequest, StreamEvent
    from mindroom.session_storage.store import ConversationStore
    from mindroom.session_storage.types import ConversationSession
    from mindroom.teams.members import BuiltTeam
    from tests.fakes.scripted_model import ScriptStep

# Metadata a follow-up after an approval resume seeds from the resumed run, including that run's folded usage.
_SEEDED_METADATA = {COMPACTED_REQUESTS_METADATA_KEY: [{"input_tokens": 10}], "room_topic": "kept"}
RESUME_PROBE_TOOL = "compaction_resume_probe"
_PAUSE_SKIP = "Mid-turn compaction skipped: the run paused before compaction could run."


@pytest.fixture
def summary_calls(monkeypatch: pytest.MonkeyPatch) -> SummaryCalls:
    calls = SummaryCalls()
    monkeypatch.setattr("mindroom.history.summarizer.generate_compaction_summary", calls)
    install_model_providers(monkeypatch, {"summary": summary_model()})
    return calls


def _personal_fallback(config: Config, monkeypatch: pytest.MonkeyPatch) -> tuple[Mock, ScriptedModel]:
    alias = "personal-summary"
    compaction = config.defaults.compaction
    assert compaction is not None
    assert compaction.model == "summary"
    config.models["summary"].fallbacks = [alias]
    config.models[alias] = ModelConfig(provider="codex", id="gpt-6.2-sol", context_window=100_000)
    refusal = ModelSafeguardRefusal(provider="openai", usage=MessageMetrics())
    primary = summary_model(refusal, provider="openai")
    fallback = summary_model("Summary from personal fallback", model_id="gpt-6.2-sol", provider="codex")
    install_model_providers(monkeypatch, {"summary": primary, alias: fallback})
    build_model = Mock(wraps=registry.build_single_model_provider)
    monkeypatch.setattr(registry, "build_single_model_provider", build_model)
    return build_model, fallback


def _fallback_identities(build_model: Mock) -> list[ToolExecutionIdentity | None]:
    return [
        call.kwargs["execution_identity"]
        for call in build_model.call_args_list
        if call.args[2:] == ("personal-summary",)
    ]


# ---------------------------------------------------------------------------
# Approval resumes
# ---------------------------------------------------------------------------


class _ResumeProbeToolkit(Toolkit):
    """``probe`` returns one large result; ``approve_me`` waits for the requester under the test's approval rule."""

    def __init__(self) -> None:
        super().__init__(name="probes", tools=[self.probe, self.approve_me])

    def probe(self) -> str:
        """Return one large tool result."""
        return TOOL_RESULT

    def approve_me(self) -> str:
        """Return once the requester approved the call."""
        return "approved"


@pytest.fixture
def resume_probe() -> Iterator[None]:
    """Register the resume probe toolkit for the test and restore the built-in tools afterwards."""
    with registered_toolkit(RESUME_PROBE_TOOL, _ResumeProbeToolkit):
        yield


class _PausingLoop(ToolLoopModel):
    """A tool loop whose fifth response calls ``approve_me``, which pauses the run for approval."""

    approval_fallback = False

    def respond(self, number: int, request: ModelRequest) -> Message:
        message = super().respond(number, request)
        if number == 5 and message.tool_calls:
            message.tool_calls[0]["function"]["name"] = "approve_me"
            if self.approval_fallback:
                message.meta = replace(message.meta, fallback_model="backup")
        return message


class _SignedPausingLoop(_PausingLoop):
    """Sign the response that sees the handoff and waits for an approval."""

    def respond(self, number: int, request: ModelRequest) -> Message:
        message = super().respond(number, request)
        if number == 5:
            [call] = message.tool_calls or ()
            message.provider_data = {
                CLAUDE_BLOCKS_KEY: [
                    {"type": "thinking", "thinking": "Review the sample.", "signature": "signed-paused-prefix"},
                    {"type": "tool_use", "id": call["id"], "name": "approve_me", "input": {}},
                ],
            }
        return message


@dataclass
class _Resumable:
    """The test agent as one reply builds it, with the store its runs and resumes share.

    ``replays_history`` puts the stored runs and the scope summary in the first request and binds its compaction
    to the scope, as a reply that replays its history does; a resume always replays under the configured policy.
    """

    build: AgentBuild
    config: Config
    runtime_paths: RuntimePaths
    store: ConversationStore
    session: ConversationSession
    replays_history: bool

    def runner(self) -> ResumeRunner:
        """Return the resume as a saved approval runs it: on the session as the store holds it after the pause."""
        session = self.store.load_session("session-1")
        assert session is not None
        return ResumeRunner(
            build=self.build,
            config=self.config,
            runtime_paths=self.runtime_paths,
            model_name="default",
            storage=RunStorage(self.store, session, TEST_AGENT_SCOPE),
            user_id=None,
        )


def _resumable(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    model: ToolLoopModel | ScriptedModel,
    *,
    context_window: int | None = 4000,
    replays_history: bool = False,
    with_compaction_tool: bool = False,
    deferred_compaction_tool: bool = False,
    with_code_mode: bool = False,
) -> _Resumable:
    tools: list[object] = [RESUME_PROBE_TOOL]
    if with_compaction_tool:
        tools.append({"compact_context": {"defer": True}} if deferred_compaction_tool else "compact_context")
    if with_code_mode:
        tools.append("code_mode")
    authored: dict[str, Any] = {
        "agents": {"test_agent": {"display_name": "Test Agent", "tools": tools}},
        "defaults": {"tools": [], "compaction": {"model": "summary", "reserve_tokens": 500}},
        "memory": {"backend": "none"},
        "models": {
            "default": {"provider": "openai", "id": "test-model", "context_window": context_window},
            "summary": {"provider": "openai", "id": "summary-model", "context_window": 100_000},
        },
        "tool_approval": {"rules": [{"match": "approve_me", "action": "require_approval"}]},
        "background_tool_jobs": {"enabled": False},
        "timezone": "UTC",
    }
    paths = test_runtime_paths(tmp_path)
    config = bind_runtime_paths(Config.model_validate(authored), paths)
    install_model_providers(monkeypatch, {"default": model})
    store = (
        seeded_storage(config, paths)
        if replays_history
        else create_session_storage("test_agent", config, paths, execution_identity=None)
    )
    identity = (
        replace(
            build_requester_execution_identity(agent_name="test_agent", runtime_paths=paths, requester_id=None),
            session_id="session-1",
        )
        if with_compaction_tool
        else None
    )
    build = agents.create_agent(
        "test_agent",
        config,
        paths,
        execution_identity=identity,
        supports_native_tool_approval=True,
        knowledge=None,
        model=turn_model(config, paths, "test_agent"),
        plugins=config_plugins(config, paths),
    )
    session = store.load_session("session-1") or new_scope_session(session_id="session-1", scope=TEST_AGENT_SCOPE)
    return _Resumable(build, config, paths, store, session, replays_history)


async def _run_first_leg(
    agent: _Resumable,
    *,
    ctx: RunContext | None = None,
    after_tool_batch: AfterToolBatchHook | None = None,
) -> RunRecord:
    """Run the first leg of a turn as a reply does and return its terminal record."""
    build = agent.build
    turn = TurnMessages(prompt=Message(role="user", content="Do the task"))
    plan = configured_replay_plan(history_settings=build.history_settings, estimated_tokens=0)
    history, summary = (
        replayed_history(agent.session, TEST_AGENT_SCOPE, build.history_settings, plan)
        if agent.replays_history
        else ([], None)
    )
    hooks = agent_loop_hooks(
        build,
        HookTurn(
            config=agent.config,
            runtime_paths=agent.runtime_paths,
            model_name="default",
            storage=RunStorage(store=agent.store, session=agent.session, scope=TEST_AGENT_SCOPE),
            replay_plan=plan if agent.replays_history else None,
            prompt_id=turn.prompt.id,
        ),
    )
    if after_tool_batch is not None:
        hooks = replace(hooks, after_tool_batch=(*hooks.after_tool_batch, after_tool_batch))
    events = run_agent(
        replace(build.spec, system_messages=prompt_for_turn(build)),
        build_request(summary=summary, history=history, turn=turn, media=MediaInputs()),
        ctx=ctx or RunContext(run_id=str(uuid4()), session=agent.session),
        hooks=hooks,
        persist=persist_to(agent.store, agent.session),
        request_template=build.request_template,
    )
    finished = [event async for event in events][-1]
    assert isinstance(finished, RunFinished)
    assert isinstance(finished.record, RunRecord)
    return finished.record


async def _pause(agent: _Resumable, *, ctx: RunContext | None = None) -> RunRecord:
    paused = await _run_first_leg(agent, ctx=ctx)
    assert paused.status is RunStatus.paused
    return paused


def _approved(paused: RunRecord) -> ResumeDecisions:
    """Approve every call the paused run waits for, as the requester's cards would."""
    return ResumeDecisions(
        approved=tuple(
            ApprovalCall(
                tool_call_id=str(tool.tool_call_id),
                tool_name=tool.tool_name,
                invoking_agent="test_agent",
                toolkit_name=RESUME_PROBE_TOOL,
                expires_at_ns=2**62,
                arguments_digest=approval_arguments_digest(tool.tool_args),
            )
            for tool in paused.tools or ()
            if tool.requires_confirmation
        ),
    )


async def _resume(agent: _Resumable, paused: RunRecord) -> RunRecord:
    return await forward_resume(agent.runner().events(paused, _approved(paused)), None, paused=paused)


def _live_resume_events(
    agent: _Resumable,
    paused: RunRecord,
    decisions: ResumeDecisions,
    ctx: RunContext,
) -> AsyncIterator[RunEvent]:
    build = agent.build
    storage = RunStorage(agent.store, agent.session, TEST_AGENT_SCOPE)
    return resume_from_session(
        build.spec,
        paused,
        decisions,
        storage=storage,
        settings=build.history_settings,
        plan=None,
        user_id=ctx.user_id,
        hooks=agent_loop_hooks(
            build,
            HookTurn(
                config=agent.config,
                runtime_paths=agent.runtime_paths,
                model_name="default",
                storage=storage,
                replay_plan=None,
                prompt_id=None,
            ),
        ),
        persist=persist_to(agent.store, agent.session),
        request_template=build.request_template,
        model_name="default",
        compaction_requests=ctx.compaction_requests,
    )


def _summaries(messages: Sequence[Message]) -> list[Message]:
    return [message for message in messages if is_compaction_summary(message)]


def _assert_compaction_result(record: RunRecord, expected: str) -> None:
    [result] = [message for message in record.messages if message.tool_call_id == "fold"]
    [execution] = [tool for tool in record.tools or () if tool.tool_call_id == "fold"]
    assert result.tool_name == execution.tool_name == "compact_context"
    assert result.content == execution.result == expected
    assert not execution.is_error


@pytest.mark.asyncio
@pytest.mark.usefixtures("resume_probe", "summary_calls")
@pytest.mark.parametrize("resume_from", ["live", "persisted", "paused-again"])
async def test_approval_resume_preserves_appended_notice_in_compacted_tool_receipt(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    resume_from: str,
) -> None:
    """A compacted result retains the runtime suffix even though the message codec excludes its tracking field."""
    first_notice = "The sample review finished."
    next_notice = "The sample is ready for inspection."

    def oversized_probe(_self: _ResumeProbeToolkit) -> str:
        """Return a sample too large for inline replay."""
        return "sample " * 8_000

    async def append_notice(_messages: list[Message], results: Sequence[Message]) -> None:
        [result] = results
        assert result.tool_call_id == "sample"
        result.append_plain_tool_notice(first_notice)

    monkeypatch.setattr(_ResumeProbeToolkit, "probe", oversized_probe)
    model = ScriptedModel([calls(tool_call("probe", "sample"), tool_call("approve_me", "approval")), answer("Done")])

    def size(request: ModelRequest, *, start: int = 0) -> int:
        # Only the compact receipt, not the original result, fits the test route.
        del start
        if any(m.role == "tool" and m.tool_call_id == "sample" for m in request.messages):
            return 4_100
        if packet := tool_results_handoff(request.messages):
            [sample] = [
                entry for entry in unread_tool_results_data([packet])["results"] if entry["tool_call_id"] == "sample"
            ]
            if "content" in sample:
                return 3_501
        return 200

    monkeypatch.setattr(model, "request_tokens", size)
    agent = _resumable(tmp_path, monkeypatch, model)
    paused = await _run_first_leg(agent, after_tool_batch=append_notice)
    assert paused.status is RunStatus.paused
    if resume_from != "live":
        paused = RunRecord.from_dict(paused.to_dict())
    [result] = [message for message in paused.messages if message.tool_call_id == "sample"]
    assert result.appended_tool_notice == (first_notice if resume_from == "live" else None)
    result.append_plain_tool_notice(next_notice)
    if resume_from == "paused-again":
        ctx = RunContext(run_id=paused.run_id, session=agent.session)
        settle_compaction_at_loop_end(paused.messages, paused, ctx, paused=True, interrupted=False, results_unsent=True)
        paused = RunRecord.from_dict(paused.to_dict())

    record = await _resume(agent, paused)

    assert record.status is RunStatus.completed
    assert PAUSED_TOOL_NOTICES_KEY not in (record.metadata or {})
    assert _summaries(model.requests[1].messages)
    handoff = unread_tool_results_data(model.requests[1].messages)
    [receipt] = [entry for entry in handoff["results"] if entry["tool_call_id"] == "sample"]
    assert "content" not in receipt
    assert receipt["appended_notice"] == f"{first_notice}\n\n{next_notice}"


@pytest.mark.asyncio
@pytest.mark.usefixtures("resume_probe")
@pytest.mark.parametrize("variant", ["direct", "deferred", "reload"])
async def test_persisted_approval_resume_replays_honest_compaction_skip(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    summary_calls: SummaryCalls,
    variant: str,
) -> None:
    focus = "Keep the measurement"
    fold = (
        tool_call("call_tool", "fold", name="compact_context", arguments={"focus": focus})
        if variant == "deferred"
        else tool_call("compact_context", "fold", focus=focus)
    )
    model = ScriptedModel([calls(fold, tool_call("approve_me", "gate")), answer("Done")])
    agent = _resumable(
        tmp_path,
        monkeypatch,
        model,
        context_window=1_000_000,
        with_compaction_tool=True,
        deferred_compaction_tool=variant == "deferred",
    )
    paused = await _pause(agent)

    runner = agent.runner()
    [stored] = runner.storage.session.runs
    assert isinstance(stored, RunRecord)
    assert stored.run_id == paused.run_id
    _assert_compaction_result(stored, MID_TURN_COMPACTION_QUEUED_TEXT)
    live = agent.config
    if variant == "reload":
        live = live.model_copy(deep=True)
        assert live.defaults.compaction is not None
        live.defaults.compaction.enabled = False
        live.models["summary"].context_window = None  # No text compaction policy, even for manual requests.
    with live_config_context(lambda: live):
        finished = await forward_resume(runner.events(stored, _approved(stored)), None, paused=stored)

    assert finished.status is RunStatus.completed
    assert not summary_calls.inputs
    first, resumed = model.requests
    assert _contents(resumed)[: len(first.messages)] == _contents(first)
    [result] = [message for message in resumed.messages if message.tool_call_id == "fold"]
    assert result.tool_name == "compact_context"
    assert result.content == _PAUSE_SKIP
    _assert_compaction_result(finished, _PAUSE_SKIP)
    [saved] = agent.runner().storage.session.runs
    assert isinstance(saved, RunRecord)
    assert saved.run_id == paused.run_id
    assert saved.status is RunStatus.completed
    _assert_compaction_result(saved, _PAUSE_SKIP)


@pytest.mark.asyncio
@pytest.mark.usefixtures("resume_probe")
async def test_manual_compaction_at_model_call_limit_is_saved_as_skipped(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    summary_calls: SummaryCalls,
) -> None:
    model = ScriptedModel([calls(tool_call("compact_context", "fold"))])
    agent = _resumable(tmp_path, monkeypatch, model, context_window=1_000_000, with_compaction_tool=True)
    agent.build = replace(agent.build, spec=replace(agent.build.spec, max_model_calls_per_turn=1))

    finished = await _run_first_leg(agent)

    assert finished.status is RunStatus.completed
    assert finished.loop_stop_reason == "max_model_calls"
    assert len(model.requests) == 1
    assert not summary_calls.inputs
    [saved] = agent.runner().storage.session.runs
    assert isinstance(saved, RunRecord)
    _assert_compaction_result(saved, "Mid-turn compaction skipped: the run ended before compaction could run.")
    assert not any(is_compaction_status_message(message) for message in saved.messages)


@pytest.mark.asyncio
@pytest.mark.usefixtures("resume_probe")
@pytest.mark.parametrize("live", [False, True], ids=["persisted", "live"])
async def test_parent_compaction_request_survives_only_live_delegation_continuation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    summary_calls: SummaryCalls,
    *,
    live: bool,
) -> None:
    model = ScriptedModel(
        [
            calls(tool_call("probe", "proof")),
            calls(tool_call("compact_context", "fold"), tool_call("run_subagent", "child", task="Help")),
            answer("Done"),
        ],
    )
    agent = _resumable(tmp_path, monkeypatch, model, context_window=1_000_000, with_compaction_tool=True)

    def run_subagent(task: str) -> str:
        """Wait for the delegated child outside the parent's model loop."""
        raise AssertionError(task)

    build = agent.build
    spec = replace(build.spec, toolkits=(*build.spec.toolkits, external(run_subagent)))
    agent.build = replace(build, spec=spec)
    ctx = RunContext(run_id=str(uuid4()), session=agent.session)
    paused = await _pause(agent, ctx=ctx)
    [requirement] = paused.requirements
    assert requirement.needs_external_execution
    assert not requirement.needs_confirmation
    assert ctx.compaction_requests is not None
    assert ctx.compaction_requests[TEST_AGENT_SCOPE].tool_call_ids == ("fold",)
    _assert_compaction_result(paused, MID_TURN_COMPACTION_QUEUED_TEXT)

    decisions = ResumeDecisions(external_results={(None, "child"): "Child finished after approval"})
    if live:
        events = _live_resume_events(agent, paused, decisions, ctx)
    else:
        runner = agent.runner()
        [stored] = runner.storage.session.runs
        assert isinstance(stored, RunRecord)
        paused = stored
        events = runner.events(paused, decisions)
    finished = await forward_resume(events, None, paused=paused)

    assert finished.status is RunStatus.completed
    resumed = model.requests[-1]
    if live:
        assert _summaries(resumed.messages)
        assert not ctx.compaction_requests
        [summary_input] = summary_calls.inputs
        assert "Child finished after approval" in summary_input
        assert MID_TURN_COMPACTION_QUEUED_TEXT in summary_input
    else:
        assert not _summaries(resumed.messages)
        assert not summary_calls.inputs
        assert "Child finished after approval" in _contents(resumed)
        [result] = [message for message in resumed.messages if message.tool_call_id == "fold"]
        assert result.content == _PAUSE_SKIP
        _assert_compaction_result(finished, _PAUSE_SKIP)
        [saved] = agent.runner().storage.session.runs
        assert isinstance(saved, RunRecord)
        _assert_compaction_result(saved, _PAUSE_SKIP)


@pytest.mark.asyncio
@pytest.mark.usefixtures("resume_probe")
@pytest.mark.parametrize("live", [False, True], ids=["persisted", "live"])
async def test_compaction_requested_by_code_mode_with_sibling_approval(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    summary_calls: SummaryCalls,
    *,
    live: bool,
) -> None:
    pytest.importorskip("pydantic_monty")
    model = ScriptedModel(
        [
            calls(
                tool_call("code_mode", "script", code="tool('compact_context.compact_context')"),
                tool_call("approve_me", "gate"),
            ),
            answer("Done"),
        ],
    )
    agent = _resumable(
        tmp_path,
        monkeypatch,
        model,
        context_window=1_000_000,
        with_compaction_tool=True,
        with_code_mode=True,
    )
    requester = "@alice:example.org"
    agent.config.administrators = [requester]
    authority = DetachedRequesterContext(
        requester_id=requester,
        config=agent.config,
        runtime_paths=agent.runtime_paths,
        agent_reply_memberships=AgentReplyMembershipIndex(),
        config_provider=lambda: agent.config,
        budget_monitor=None,
    )
    identity = ToolExecutionIdentity(
        channel="headless",
        agent_name="test_agent",
        requester_id=requester,
        room_id=None,
        thread_id=None,
        resolved_thread_id=None,
        session_id=agent.session.session_id,
    )
    ctx = RunContext(run_id=str(uuid4()), session=agent.session, user_id=requester)
    with detached_authority_scope(authority, identity):
        paused = await _pause(agent, ctx=ctx)
    [script] = [message for message in paused.messages if message.tool_name == "code_mode"]
    assert MID_TURN_COMPACTION_QUEUED_TEXT in script.get_content_string()

    runner = agent.runner()
    [stored] = runner.storage.session.runs
    assert isinstance(stored, RunRecord)
    events = (
        _live_resume_events(agent, paused, _approved(paused), ctx) if live else runner.events(stored, _approved(stored))
    )
    finished = await forward_resume(events, None, paused=stored)

    assert finished.status is RunStatus.completed
    first, resumed = model.requests
    notices = [message for message in resumed.messages if is_compaction_status_message(message)]
    if live:
        assert not notices
        assert _summaries(resumed.messages)
        [summary_input] = summary_calls.inputs
        assert MID_TURN_COMPACTION_QUEUED_TEXT in summary_input
    else:
        assert not summary_calls.inputs
        [notice] = notices
        assert _PAUSE_SKIP in notice.get_content_string()
        assert resumed.messages[: len(first.messages)] == first.messages
        [resumed_script] = [message for message in resumed.messages if message.tool_name == "code_mode"]
        assert resumed_script.content == script.content


@pytest.mark.asyncio
@pytest.mark.usefixtures("resume_probe")
async def test_folded_request_usage_survives_approval_resume(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    summary_calls: SummaryCalls,
) -> None:
    model = _PausingLoop(
        tool_rounds=9,
        usage=lambda number: MessageMetrics(tokens=TokenCounts(input_tokens=1001 * number, output_tokens=1)),
    )
    agent = _resumable(tmp_path, monkeypatch, model)

    paused = await _pause(agent)
    record = await _resume(agent, paused)

    assert record.status is RunStatus.completed
    assert len(summary_calls.inputs) >= 2
    requests = run_usage_snapshot(record)["requests"]
    assert [request["metrics"]["input_tokens"] for request in requests] == [
        1001 * number for number in range(1, len(model.requests) + 1)
    ]


@pytest.mark.asyncio
@pytest.mark.usefixtures("resume_probe")
async def test_resumed_run_compacts_before_its_first_request_from_its_paused_response_size(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The paused request size triggers compaction on resume, using the original requester's personal fallback."""
    model = _PausingLoop(
        tool_rounds=5,
        usage=lambda number: MessageMetrics(tokens=TokenCounts(input_tokens=999_900 if number == 5 else 10)),
    )
    agent = _resumable(tmp_path, monkeypatch, model, context_window=1_000_000)
    identity = build_requester_execution_identity(
        agent_name="test_agent",
        runtime_paths=agent.runtime_paths,
        requester_id="@requester:test",
    )
    paused = await _pause(agent)
    build_model, fallback = _personal_fallback(agent.config, monkeypatch)
    # A persisted approval resumes on a build made from the live settings.
    build = replace(agent.build, history_settings=agent.config.resolve_scope("test_agent").history_settings)
    runner = replace(agent.runner(), build=build, execution_identity=identity, user_id=identity.requester_id)
    await forward_resume(runner.events(paused, _approved(paused)), None, paused=paused)

    assert _fallback_identities(build_model) == [identity]
    assert len(fallback.requests) == 1
    assert len(model.requests) == 6
    assert len(_summaries(model.requests[5].messages)) == 1


@pytest.mark.asyncio
@pytest.mark.usefixtures("resume_probe")
async def test_run_local_summary_survives_approval_resume(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    summary_calls: SummaryCalls,
) -> None:
    model = _PausingLoop(tool_rounds=6)
    agent = _resumable(tmp_path, monkeypatch, model)

    paused = await _pause(agent)
    assert summary_calls.inputs
    before = len(model.requests)
    await _resume(agent, paused)

    resumed = model.requests[before]
    summaries = _summaries(resumed.messages)
    assert len(summaries) >= 1
    assert all(summary.from_history is False for summary in summaries)


@pytest.mark.asyncio
@pytest.mark.usefixtures("resume_probe")
async def test_scoped_compaction_after_resume_keeps_the_run_local_summary(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    summary_calls: SummaryCalls,
) -> None:
    """A run-local summary of the first leg is part of what the resume's scoped compaction summarizes."""
    model = _PausingLoop(tool_rounds=10)
    agent = _resumable(tmp_path, monkeypatch, model)

    paused = await _pause(agent)
    local_summaries = len(summary_calls.inputs)
    assert local_summaries
    # The resume replays the scope's stored history, so its compactions fold into the scope.
    await _resume(agent, paused)

    assert len(summary_calls.inputs) > local_summaries
    assert f"SUMMARY-{local_summaries}" in summary_calls.inputs[local_summaries]
    # The first leg's folds were run-local; only the resume's folds reached the scope.
    rows = summary_rows_of(agent.store, TEST_AGENT_SCOPE.key)
    assert [row.summary for row in rows] == [
        f"SUMMARY-{number}" for number in range(local_summaries + 1, len(summary_calls.inputs) + 1)
    ]


@pytest.mark.asyncio
@pytest.mark.usefixtures("resume_probe")
async def test_approval_resume_after_mid_turn_compaction(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    summary_calls: SummaryCalls,
) -> None:
    """The resumed request carries the summary the paused request saw, once, behind the same prefix."""
    model = _PausingLoop(tool_rounds=6)
    agent = _resumable(tmp_path, monkeypatch, model, replays_history=True)

    paused = await _pause(agent)
    assert summary_calls.inputs
    paused_request = model.requests[-1]
    before = len(model.requests)
    await _resume(agent, paused)

    resumed = model.requests[before]
    [summary] = _summaries(resumed.messages)
    [paused_summary] = _summaries(paused_request.messages)
    assert summary.content == paused_summary.content
    assert any(message.ephemeral for message in paused_request.messages)
    assert not any(message.ephemeral for message in resumed.messages)
    paused_contents = [str(message.content) for message in paused_request.messages if not message.ephemeral]
    assert [str(message.content) for message in resumed.messages][: len(paused_contents)] == paused_contents


@pytest.mark.asyncio
@pytest.mark.usefixtures("resume_probe")
@pytest.mark.parametrize("fallback", [False, True], ids=["strict-lead", "signed-fallback"])
@pytest.mark.parametrize("scoped", [False, True], ids=["run-local-pause", "scoped-pause"])
@pytest.mark.parametrize("fail_repair", [False, True], ids=["repair-succeeds", "repair-fails"])
async def test_signed_approval_after_a_handoff_requires_a_fresh_fold(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    summary_calls: SummaryCalls,
    *,
    fallback: bool,
    scoped: bool,
    fail_repair: bool,
) -> None:
    """A restored approval may not pair its signature with a prefix missing the model-only packet."""
    model = _SignedPausingLoop(tool_rounds=6)
    model.approval_fallback = fallback
    if not fallback:
        model.capabilities = replace(model.capabilities, strict_thinking_prefix=lambda _request: True)
    agent = _resumable(tmp_path, monkeypatch, model, replays_history=scoped)

    paused = await _pause(agent)
    before = len(model.requests)
    [unread] = unread_tool_results_data(model.requests[-1].messages)["results"]
    assert unread["tool_name"] == "probe"
    session = agent.store.load_session("session-1")
    assert session is not None
    stored = next(run for run in session.runs if run.run_id == paused.run_id)
    assert isinstance(stored, RunRecord)
    assert all(not message.ephemeral for message in stored.messages)
    [signed] = [message for message in stored.messages if CLAUDE_BLOCKS_KEY in (message.provider_data or {})]
    [call] = signed.tool_calls or ()
    if fail_repair:
        rows = summary_rows_of(agent.store, TEST_AGENT_SCOPE.key)
        summary_calls.fail = True
        with pytest.raises(SummaryBudgetExceededError, match=r"signed tool exchange.*missing handoff prefix"):
            await _resume(agent, stored)
        assert len(model.requests) == before
        assert summary_rows_of(agent.store, TEST_AGENT_SCOPE.key) == rows
        return

    result = await _resume(agent, stored)

    assert result.status is RunStatus.completed
    first = model.requests[before]
    wire = format_claude_messages(
        first.messages,
        append_trailing_user_message=True,
        earlier_thinking=False,
        provider="Bedrock Claude",
    )
    assert "signed-paused-prefix" not in str(wire.messages)
    [approval] = unread_tool_results_data(first.messages)["results"]
    assert approval["tool_call_id"] == call["id"]
    assert approval["content"] == "approved"
    assert any("approve_me" in xml for xml in summary_calls.inputs)


@pytest.mark.asyncio
@pytest.mark.usefixtures("resume_probe")
async def test_unsigned_fallback_approval_after_a_handoff_resumes_without_a_repair_fold(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    summary_calls: SummaryCalls,
) -> None:
    model = _PausingLoop(tool_rounds=5)
    model.approval_fallback = True
    agent = _resumable(tmp_path, monkeypatch, model)

    paused = RunRecord.from_dict((await _pause(agent)).to_dict())
    assert tool_results_handoff(model.requests[-1].messages) is not None
    assert (paused.metadata or {}).get(PAUSED_HANDOFF_KEY) is True
    reply = paused.messages[-1]
    assert reply.meta.fallback_model == "backup"
    assert CLAUDE_BLOCKS_KEY not in (reply.provider_data or {})
    [call] = reply.tool_calls or ()
    before = len(model.requests)
    summary_count = len(summary_calls.inputs)
    summary_calls.fail = True

    result = await _resume(agent, paused)

    assert result.status is RunStatus.completed
    assert len(summary_calls.inputs) == summary_count
    [resumed] = model.requests[before:]
    [approval] = [message for message in resumed.messages if message.tool_call_id == call["id"]]
    assert approval.content == "approved"


@pytest.mark.asyncio
@pytest.mark.usefixtures("resume_probe")
async def test_a_continuation_on_the_turns_own_session_replays_no_run_the_fold_summarized(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    summary_calls: SummaryCalls,
) -> None:
    """The fold leaves the turn's session as a fresh load holds it, so a same-turn continuation replays no folded run.

    An agent's delegation continuation resumes on the session its turn loaded, as this resume does.
    """
    model = _PausingLoop(tool_rounds=6)
    agent = _resumable(tmp_path, monkeypatch, model, replays_history=True)
    paused = await _pause(agent)
    assert summary_calls.inputs
    fresh = agent.store.load_session("session-1")
    assert fresh is not None
    assert [run.run_id for run in agent.session.runs] == [run.run_id for run in fresh.runs] == [paused.run_id]
    before = len(model.requests)
    plan = configured_replay_plan(history_settings=agent.build.history_settings, estimated_tokens=0)

    events = resume_from_session(
        agent.build.spec,
        paused,
        _approved(paused),
        storage=RunStorage(store=agent.store, session=agent.session, scope=TEST_AGENT_SCOPE),
        settings=agent.build.history_settings,
        plan=plan,
        user_id=None,
        hooks=agent_loop_hooks(
            agent.build,
            HookTurn(
                config=agent.config,
                runtime_paths=agent.runtime_paths,
                model_name="default",
                storage=RunStorage(store=agent.store, session=agent.session, scope=TEST_AGENT_SCOPE),
                replay_plan=plan,
                prompt_id=None,
            ),
        ),
        persist=persist_to(agent.store, agent.session),
        request_template=agent.build.request_template,
        model_name="default",
    )
    record = await forward_resume(events, None, paused=paused)

    assert record.status is RunStatus.completed
    resumed = model.requests[before]
    assert len(_summaries(resumed.messages)) == 1
    assert {"q1", "a1", "q2", "a2"}.isdisjoint(resumed.contents)


@pytest.mark.asyncio
@pytest.mark.usefixtures("resume_probe")
async def test_compaction_after_an_approval_resume_reaches_the_stored_session(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    summary_calls: SummaryCalls,
) -> None:
    model = _PausingLoop(tool_rounds=12)
    agent = _resumable(tmp_path, monkeypatch, model, replays_history=True)

    paused = await _pause(agent)
    compactions_before_resume = len(summary_calls.inputs)
    await _resume(agent, paused)

    assert len(summary_calls.inputs) > compactions_before_resume
    stored = agent.store.load_session("session-1")
    rows = summary_rows_of(agent.store, TEST_AGENT_SCOPE.key)
    assert stored is not None
    assert stored.summary is not None
    assert stored.summary.text == rows[-1].summary
    # The completed run sorts after every fold of both legs, and the next reply replays only it after the summary.
    assert log_of(agent.store, TEST_AGENT_SCOPE.key) == [
        "run:run-1",
        "run:run-2",
        *(f"row:{row.summary}" for row in rows),
        f"run:{paused.run_id}",
    ]
    assert [run.run_id for run in stored.runs] == [paused.run_id]


# ---------------------------------------------------------------------------
# Team turns
# ---------------------------------------------------------------------------


def _seed_team_history(team: TeamTurn) -> None:
    runs = [_completed_team_run("past-1", team_id="squad"), _completed_team_run("past-2", team_id="squad")]
    seed_session(team.storage, _team_session(SESSION_ID, team_id="squad", runs=runs))


def _big_answers(count: int) -> list[list[ScriptStep]]:
    """Return ``count`` member turns whose answers each fill a quarter of a 4,000-token window."""
    return [answer(TOOL_RESULT) for _ in range(count)]


def _delegation(call_id: str, member_id: str, task: str, metrics: MessageMetrics | None = None) -> list[ScriptStep]:
    """Return a leader turn that delegates ``task``; without ``metrics`` the next request is sized by estimate."""
    return calls(tool_call("delegate_task_to_member", call_id, member_id=member_id, task=task), metrics=metrics)


def _delegations(count: int, member_id: str = "writer") -> list[list[ScriptStep]]:
    return [_delegation(f"call-{number}", member_id, f"Part {number}") for number in range(1, count + 1)]


def _first_compacted(model: ScriptedModel) -> ModelRequest:
    return next(request for request in model.requests if _summaries(request.messages))


def _contents(request: ModelRequest) -> list[str]:
    return [str(message.content) for message in request.messages]


@pytest.mark.asyncio
@pytest.mark.usefixtures("squad_probe")
@pytest.mark.parametrize("member", [False, True], ids=["leader", "member"])
async def test_team_mid_turn_compaction_builds_personal_fallback_with_turn_identity(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    member: bool,
) -> None:
    team = squad_turn(
        tmp_path,
        monkeypatch,
        leader=[*_delegations(1 if member else 4), answer("Done")],
        writer=(
            [*(calls(tool_call("dig", f"dig-{n}")) for n in range(5)), answer("Dug.")] if member else _big_answers(4)
        ),
        context_window=4000,
    )
    assert team.identity is not None
    expected = replace(team.identity, agent_name="writer") if member else team.identity
    build_model, fallback = _personal_fallback(team.config, monkeypatch)

    assert (await team.respond()).endswith("Done")

    assert _fallback_identities(build_model) == [expected]
    assert len(fallback.requests) == 1
    [summary] = _summaries(_first_compacted(team.models["writer-model" if member else "default"]).messages)
    assert "Summary from personal fallback" in summary.get_content_string()


@pytest.mark.asyncio
@pytest.mark.usefixtures("squad_probe")
async def test_long_single_team_turn_compacts_mid_turn_and_continues(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    summary_calls: SummaryCalls,
) -> None:
    """The leader's delegation loop outgrows the window; the fold replaces the replayed history and the turn so far."""
    team = squad_turn(
        tmp_path,
        monkeypatch,
        leader=[*_delegations(5), answer("All parts done")],
        writer=_big_answers(5),
        context_window=4000,
    )
    _seed_team_history(team)

    text = await team.respond()

    assert text.endswith("All parts done")
    assert summary_calls.inputs
    compacted = _first_compacted(team.models["default"])
    [summary] = _summaries(compacted.messages)
    assert summary.from_history is True
    contents = _contents(compacted)
    # The fold leaves the turn's prompt in place and puts the summary of everything else after it.
    assert "Hello" in contents[contents.index(str(summary.content)) - 1]
    assert not any("team question" in content or "team answer" in content for content in contents)
    record, members = team.stored_runs()
    rows = summary_rows_of(team.storage, TEAM_SCOPE.key, SESSION_ID)
    assert log_of(team.storage, TEAM_SCOPE.key, SESSION_ID) == [
        "run:past-1",
        "run:past-2",
        *(f"row:{row.summary}" for row in rows),
        f"run:{record.run_id}",
    ]
    assert {fold.run_id for fold in folds_of(team.storage, TEAM_SCOPE.key, SESSION_ID)} == {record.run_id}
    stored = team.storage.load_session(SESSION_ID)
    assert stored is not None
    assert stored.summary is not None
    assert stored.summary.text == rows[-1].summary
    # The turn's member runs stay stored under the team run the fold summarized.
    assert len(members) == 5
    assert {member.parent_run_id for member in members} == {record.run_id}


@pytest.mark.asyncio
@pytest.mark.usefixtures("squad_probe")
async def test_a_team_continued_within_its_turn_after_a_fold_replays_no_run_the_fold_summarized(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    summary_calls: SummaryCalls,
) -> None:
    """The leader continues after a member's child finished on the session its turn loaded, which the fold updated."""
    team = squad_turn(
        tmp_path,
        monkeypatch,
        leader=[*_delegations(4), _delegation("call-team", "writer", "Research it"), answer("All parts done")],
        writer=[
            *_big_answers(4),
            calls(tool_call("run_subagent", "call-sub", agent_name="helper", task="Dig")),
            answer("Writer: the helper found it."),
        ],
        helper=[answer("Helper found it.")],
        context_window=4000,
    )
    _seed_team_history(team)

    chunks = await team.stream()

    assert chunks[-1].content.endswith("All parts done")
    assert summary_calls.inputs
    # The sixth leader request is the continuation after the writer's child finished.
    requests = team.models["default"].requests
    assert len(requests) == 6
    continued = requests[-1]
    assert len(_summaries(continued.messages)) == 1
    assert not any("team question" in content or "team answer" in content for content in _contents(continued))


@pytest.mark.asyncio
@pytest.mark.usefixtures("squad_probe")
async def test_prepared_team_reply_posts_mid_turn_compaction_notices(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    summary_calls: SummaryCalls,
) -> None:
    """The team reply binds its compaction notices and recorder, and its metadata leaves out the earlier run's folds."""
    # Each response reports a request 1,200 tokens larger than the last, so the fourth request compacts.
    team = squad_turn(
        tmp_path,
        monkeypatch,
        leader=[
            *(_delegation(f"call-{n}", "writer", f"Part {n}", usage(1200 * n, 1)) for n in range(1, 6)),
            answer("Done"),
        ],
        writer=_big_answers(5),
        context_window=4000,
    )
    lifecycle = RecordingCompactionLifecycle()

    await team.stream(
        ctx=team.ctx(matrix_run_metadata=_SEEDED_METADATA),
        compaction_lifecycle=lifecycle,
    )

    assert summary_calls.inputs
    assert any(isinstance(event, CompactionOutcome) for event in lifecycle.events)
    assert "call-1" in team.recorder.folded_tool_call_ids
    record, _members = team.stored_runs()
    assert record.metadata is not None
    assert record.metadata["room_topic"] == "kept"
    # The folded usage is this run's own; the fold records seeded from the earlier run are gone.
    folded = record.metadata[COMPACTED_REQUESTS_METADATA_KEY]
    assert [request["metrics"]["input_tokens"] for request in folded] == [1200 * n for n in range(1, len(folded) + 1)]
    assert len(folded) >= 3


@pytest.mark.asyncio
@pytest.mark.usefixtures("squad_probe")
async def test_each_team_fold_carries_the_members_that_ended_since_and_a_stop_drops_their_calls(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    summary_calls: SummaryCalls,
) -> None:
    """Each fold takes the member runs that ended since the run's last fold; a stop leaves their calls out."""
    stopped = asyncio.Event()

    async def wait_to_be_stopped() -> None:
        stopped.set()
        await asyncio.Event().wait()

    # The reported request grows to 3,600 tokens twice, so the fourth and the seventh request compact.
    team = squad_turn(
        tmp_path,
        monkeypatch,
        leader=[
            *(
                _delegation(f"call-{n}", "writer", f"Part {n}", usage(tokens, 1))
                for n, tokens in enumerate((1200, 2400, 3600) * 2, start=1)
            ),
            [Await(wait_to_be_stopped)],
        ],
        writer=[
            turn
            for n in range(1, 7)
            for turn in (calls(tool_call("touch", f"touch-{n}", label=f"part {n}")), answer(f"Part {n} done"))
        ],
        context_window=4000,
    )

    reply = asyncio.create_task(team.stream())
    await asyncio.wait_for(stopped.wait(), timeout=5)
    reply.cancel()
    with pytest.raises(asyncio.CancelledError):
        await reply

    assert summary_calls.inputs
    record, members = team.stored_runs()
    assert [member.content for member in members] == [f"Part {n} done" for n in range(1, 7)]
    [first, second] = folds_of(team.storage, TEAM_SCOPE.key, SESSION_ID)
    assert first.run_id == second.run_id == record.run_id
    # Each fold flags the stored member runs that ended since the run's last fold.
    contents = {member.run_id: member.content for member in members}
    assert [contents[member_id] for member_id in first.member_run_ids] == ["Part 1 done", "Part 2 done", "Part 3 done"]
    assert [contents[member_id] for member_id in second.member_run_ids] == ["Part 4 done", "Part 5 done", "Part 6 done"]
    member_calls = {f"touch-{n}" for n in range(1, 7)}
    assert member_calls <= folded_tool_call_ids(team.storage, session_id=SESSION_ID, run_id=record.run_id)
    assert member_calls <= team.recorder.folded_tool_call_ids
    snapshot = team.recorder.interrupted_snapshot()
    assert [tool.tool_name for tool in [*snapshot.completed_tools, *snapshot.interrupted_tools]] == []


@pytest.mark.asyncio
@pytest.mark.usefixtures("squad_probe")
async def test_team_approval_resume_after_mid_turn_compaction(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    summary_calls: SummaryCalls,
) -> None:
    """A member's approval pauses the team after the leader compacted; the resumed leader request keeps that summary."""
    team = squad_turn(
        tmp_path,
        monkeypatch,
        leader=[
            *_delegations(4),
            _delegation("call-team", "checker", "Touch it"),
            answer("Touched and done"),
        ],
        writer=_big_answers(4),
        checker=[calls(tool_call("touch", "call-touch", label="dangerous")), answer("Touched.")],
        approval_rules=[ApprovalRuleConfig(match="touch", action="require_approval")],
        context_window=4000,
    )
    _seed_team_history(team)
    with pytest.raises(ResponsePausedForApproval) as raised:
        await team.stream(show_tool_calls=False)
    assert summary_calls.inputs
    assert ProbeToolkit.calls == []
    paused_request = team.models["default"].requests[-1]
    before = len(team.models["default"].requests)

    result = await team.resume(
        raised.value.paused,
        approved=True,
        approvals=(member_approval("call-touch", "dangerous"),),
    )

    assert isinstance(result, CompletedApprovalRun)
    assert ProbeToolkit.calls == ["dangerous"]
    resumed = team.models["default"].requests[before]
    assert not any(is_compaction_status_message(message) for message in resumed.messages)
    [summary] = _summaries(resumed.messages)
    [paused_summary] = _summaries(paused_request.messages)
    assert summary.content == paused_summary.content
    stored = team.storage.load_session(SESSION_ID)
    rows = summary_rows_of(team.storage, TEAM_SCOPE.key, SESSION_ID)
    assert stored is not None
    assert stored.summary is not None
    assert stored.summary.text == rows[-1].summary


def _assert_delegation_notice(
    resumed: ModelRequest,
    delegation: str,
    *,
    delivery: str,
    expected: str,
    notice: str,
) -> None:
    if delivery == "uncompacted":
        [updated] = [m for m in resumed.messages if m.tool_call_id == delegation]
        assert updated.content == expected
        assert updated.appended_tool_notice == notice
        assert tool_results_handoff(resumed.messages) is None
        return
    [entry] = unread_tool_results_data(resumed.messages)["results"]
    assert entry["tool_call_id"] == delegation
    if delivery == "receipt":
        assert "content" not in entry
        assert entry["appended_notice"] == notice
    else:
        assert entry["content"] == expected


@pytest.mark.asyncio
@pytest.mark.usefixtures("squad_probe", "summary_calls")
@pytest.mark.parametrize(
    ("mode", "repauses", "delivery"),
    [
        ("coordinate", False, "uncompacted"),
        ("coordinate", False, "verbatim"),
        ("coordinate", False, "receipt"),
        ("collaborate", False, "verbatim"),
        ("collaborate", True, "verbatim"),
    ],
)
async def test_saved_team_approval_preserves_the_delegation_notice_once(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
    *,
    repauses: bool,
    delivery: str,
) -> None:
    """A notice acknowledged on the pause stays on the completed delegation, in whichever form the leader reads it."""
    notice = "The background sample review finished."
    delegation = "call-team"
    collaborate = mode == "collaborate"
    writer_check = calls(tool_call("touch", "touch-w", label="draft"))
    checker_recheck = calls(tool_call("touch", "touch-c2", label="recheck"))
    member_answer = "sample " * 8_000 if delivery == "receipt" else "Done."
    team = squad_turn(
        tmp_path,
        monkeypatch,
        leader=[
            calls(tool_call("delegate_task_to_members", delegation, task="Review it"))
            if collaborate
            else _delegation(delegation, "checker", "Review it"),
            answer("Leader done."),
        ],
        writer=[writer_check, answer("Drafted.")] if collaborate else [],
        checker=[
            calls(tool_call("touch", "touch-c", label="check")),
            *([checker_recheck] if repauses else []),
            answer(member_answer),
        ],
        mode=mode,
        approval_rules=[ApprovalRuleConfig(match="touch", action="require_approval")],
        context_window=4_000,
    )
    leader_hooks = team_envelope.leader_loop_hooks

    def with_job_notice(built: BuiltTeam, turn: HookTurn) -> LoopHooks:
        hooks = leader_hooks(built, turn)

        async def append_notice(_messages: list[Message], results: Sequence[Message]) -> None:
            # Inject the acknowledged update at the same boundary as the job notice hook.
            for message in results:
                if message.tool_call_id == delegation:
                    message.append_plain_tool_notice(notice)

        return replace(hooks, after_tool_batch=(*hooks.after_tool_batch, append_notice))

    def size(request: ModelRequest, *, start: int = 0) -> int:
        del start
        if delivery != "uncompacted" and any(
            m.role == "tool" and m.tool_call_id == delegation for m in request.messages
        ):
            return 4_100
        if delivery == "receipt" and (packet := tool_results_handoff(request.messages)) is not None:
            [result] = unread_tool_results_data([packet])["results"]
            return 3_501 if "content" in result else 200
        return 200

    monkeypatch.setattr(team_envelope, "leader_loop_hooks", with_job_notice)
    leader = team.models["default"]
    monkeypatch.setattr(leader, "request_tokens", size)
    with pytest.raises(ResponsePausedForApproval) as raised:
        await team.stream(show_tool_calls=False)
    paused, _ = team.stored_runs()
    [message] = [m for m in paused.messages if m.tool_call_id == delegation]
    assert message.get_content_string().endswith(f"\n\n{notice}")
    assert message.appended_tool_notice is None  # SQLite supplies the suffix only through run metadata.
    assert paused.metadata is not None
    assert paused.metadata[PAUSED_TOOL_NOTICES_KEY] == {message.id: notice}

    approvals = (member_approval("touch-w", "draft", agent="writer"),) if collaborate else ()
    result = await team.resume(
        raised.value.paused,
        approved=True,
        approvals=(*approvals, member_approval("touch-c", "check")),
    )
    if repauses:
        assert isinstance(result, PausedAttempt)
        paused, _ = team.stored_runs()
        assert paused.metadata is not None
        assert paused.metadata[PAUSED_TOOL_NOTICES_KEY] == {message.id: notice}
        result = await team.resume(result, approved=True, approvals=(member_approval("touch-c2", "recheck"),))

    assert isinstance(result, CompletedApprovalRun)
    _, resumed = leader.requests
    prefix = "Agent Writer: Drafted.\n\nAgent Checker: " if collaborate else ""
    expected = f"{prefix}{member_answer}\n\n{notice}"
    _assert_delegation_notice(resumed, delegation, delivery=delivery, expected=expected, notice=notice)
    completed, _ = team.stored_runs()
    assert PAUSED_TOOL_NOTICES_KEY not in (completed.metadata or {})


@pytest.mark.asyncio
@pytest.mark.usefixtures("squad_probe")
async def test_saved_team_approval_reports_member_compaction_skip_without_editing_sent_result(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    summary_calls: SummaryCalls,
) -> None:
    team = squad_turn(
        tmp_path,
        monkeypatch,
        leader=[_delegation("call-team", "checker", "Compact and then check"), answer("Leader done")],
        checker=[
            calls(tool_call("compact_context", "fold")),
            calls(tool_call("touch", "call-touch", label="check")),
            answer("Checker done"),
        ],
        approval_rules=[ApprovalRuleConfig(match="touch", action="require_approval")],
        context_window=1_000_000,
    )
    checker = team.config.agents["checker"]
    checker.tools = [*checker.tools, "compact_context"]
    with pytest.raises(ResponsePausedForApproval) as raised:
        await team.stream()
    members = team.models["checker-model"].requests
    sent = members[-1]
    assert MID_TURN_COMPACTION_QUEUED_TEXT in _contents(sent)

    result = await team.resume(
        raised.value.paused,
        approved=True,
        approvals=(member_approval("call-touch", "check"),),
    )

    assert isinstance(result, CompletedApprovalRun)
    assert not summary_calls.inputs
    assert _contents(members[-1])[: len(sent.messages)] == _contents(sent)
    saved, [member] = team.stored_runs()
    _assert_compaction_result(member, MID_TURN_COMPACTION_QUEUED_TEXT)
    resumed = team.models["default"].requests[-1]
    [notice] = [message for message in resumed.messages if is_compaction_status_message(message)]
    assert _PAUSE_SKIP in notice.get_content_string()
    assert [message.id for message in saved.messages if is_compaction_status_message(message)] == [notice.id]


def _answer_made_at(text: str, metrics: MessageMetrics, created_at: int) -> list[ScriptStep]:
    """Return a turn whose finished message reports ``created_at`` as the time its request was answered."""
    steps = answer(text, metrics)
    completed = steps[-1]
    assert isinstance(completed, TurnCompleted)
    completed.message.created_at = created_at
    return steps


@pytest.mark.asyncio
@pytest.mark.usefixtures("squad_probe")
async def test_a_member_run_after_a_team_resume_reports_only_its_own_requests(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    summary_calls: SummaryCalls,
) -> None:
    """A member the resumed leader starts after the leader's fold reports its own request, dated as it was made.

    The leader's folded requests are the team run's usage, which its own row reports once.
    """
    # 2023-11-14 UTC: the member's request reports a day its run was not created on, so its daily date shows its source.
    made_at = 1_700_000_000
    team = squad_turn(
        tmp_path,
        monkeypatch,
        leader=[
            *(_delegation(f"call-{n}", "writer", f"Part {n}", usage(1200 * n, 1)) for n in range(1, 5)),
            _delegation("call-team", "checker", "Touch it", usage(20, 1)),
            _delegation("call-after", "writer", "Wrap up", usage(30, 1)),
            answer("Done", usage(40, 1)),
        ],
        writer=[
            *(answer(f"Part {n} done", usage(7, 1)) for n in range(1, 5)),
            _answer_made_at("Wrapped up", usage(7, 1), made_at),
        ],
        checker=[
            calls(tool_call("touch", "call-touch", label="dangerous"), metrics=usage(5, 1)),
            answer("Touched.", usage(5, 1)),
        ],
        approval_rules=[ApprovalRuleConfig(match="touch", action="require_approval")],
        context_window=4000,
    )
    with pytest.raises(ResponsePausedForApproval) as raised:
        await team.stream(show_tool_calls=False)
    assert summary_calls.inputs
    paused, _members = team.stored_runs()
    assert paused.metadata is not None
    assert paused.metadata[COMPACTED_REQUESTS_METADATA_KEY]

    result = await team.resume(
        raised.value.paused,
        approved=True,
        approvals=(member_approval("call-touch", "dangerous"),),
    )

    assert isinstance(result, CompletedApprovalRun)
    _record, members = team.stored_runs()
    assert [member.content for member in members][-1] == "Wrapped up"
    report = collect_admin_usage(
        config=team.config,
        runtime_paths=team.runtime_paths,
        include_daily=True,
        include_requests=True,
    )
    requests = [(row.created_at, row.totals.total_tokens) for row in report.request_breakdown if row.kind == "run"]
    # The leader's seven requests, the writer's five, and the checker's two, each once.
    assert len(requests) == 14
    assert (made_at, 8) in requests
    assert sum(row.totals.total_tokens for row in report.request_breakdown) == report.totals.total_tokens == 12149
    # The members' own agent stores, which a team turn never writes, are unavailable to every breakdown alike.
    assert report.request_coverage is not None
    assert report.request_coverage.unavailable_sources == report.model_coverage.unavailable_sources
    [user] = report.user_breakdown
    assert ("2023-11-14", 8) in [(day.date, day.totals.total_tokens) for day in user.daily_breakdown or ()]


@pytest.mark.asyncio
@pytest.mark.usefixtures("squad_probe")
async def test_the_team_s_call_budget_caps_a_request_before_compacting_it(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    summary_calls: SummaryCalls,
) -> None:
    """The configured team budget refuses the fifth request before compaction could size it."""
    # The fourth response reports a request far over the window, so only the fifth request would compact.
    leader = [
        _delegation(f"call-{number}", "writer", f"Part {number}", usage(1_000_000, 1) if number == 4 else usage(10, 1))
        for number in range(1, 9)
    ]
    team = squad_turn(
        tmp_path,
        monkeypatch,
        leader=leader,
        writer=[answer("ok", usage(10, 1)) for _ in range(8)],
        context_window=12_000,
        max_tool_calls_per_turn=2,
    )

    await team.stream()

    # The cap allows the limit plus two requests, so it refuses the fifth.
    assert len(team.models["default"].requests) == 4
    assert summary_calls.inputs == []


@pytest.mark.asyncio
@pytest.mark.usefixtures("squad_probe")
async def test_team_member_loop_compacts_run_locally(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    summary_calls: SummaryCalls,
) -> None:
    """A member's own tool loop compacts within its run; the summary is the run's own, not replayed history.

    The member's run stores none of the team run's metadata, so its summary input shows none.
    """
    team = squad_turn(
        tmp_path,
        monkeypatch,
        leader=[_delegation("call-team", "writer", "Dig it up"), answer("The writer dug.")],
        writer=[
            *(calls(tool_call("dig", f"dig-{number}")) for number in range(1, 6)),
            answer("Dug."),
        ],
        context_window=4000,
    )

    chunks = await team.stream()

    assert chunks[-1].content.endswith("The writer dug.")
    assert summary_calls.inputs
    assert not any("<run_metadata>" in summary_input for summary_input in summary_calls.inputs)
    compacted = _first_compacted(team.models["writer-model"])
    assert [message.from_history for message in _summaries(compacted.messages)] == [False]
    _record, [member] = team.stored_runs()
    assert member.status is RunStatus.completed


@pytest.mark.asyncio
@pytest.mark.usefixtures("squad_probe")
async def test_member_recalls_its_folded_output_after_its_own_delegation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    summary_calls: SummaryCalls,
) -> None:
    team = squad_turn(
        tmp_path,
        monkeypatch,
        leader=[_delegation("call-team", "writer", "Research it"), answer("All done.")],
        writer=[
            calls(tool_call("touch", "original", label="unique marker")),
            *(calls(tool_call("dig", f"dig-{i}")) for i in range(4)),
            calls(tool_call("run_subagent", "call-sub", agent_name="helper", task="Double-check")),
            calls(
                tool_call("read_tool_output", "exact", tool_call_id="original"),
                tool_call("read_tool_output", "search", query="unique marker"),
            ),
            answer("Verified."),
        ],
        helper=[answer("Confirmed.")],
        context_window=4000,
    )

    chunks = await team.stream()

    assert chunks[-1].content.endswith("All done.")
    assert any("touched unique marker" in summary for summary in summary_calls.inputs)
    model = team.models["writer-model"]
    before_delegation = model.requests[5]
    assert _summaries(before_delegation.messages)
    assert not any(m.tool_call_id == "original" for m in before_delegation.messages)
    results = {m.tool_call_id: m.get_content_string() for m in model.requests[-1].messages if m.role == "tool"}
    assert "touched unique marker" in results["exact"]
    assert "touched unique marker" in results["search"]
    assert results["search"].count("tool_call_id=original") == 1


@dataclass(frozen=True)
class _Hold:
    """Hold ``task``'s run before it answers its ``request``-th request, until ``release`` is set."""

    task: str
    request: int
    release: asyncio.Event = field(default_factory=asyncio.Event)


@dataclass
class _PerTaskLoop(ScriptedModel):
    """Script each delegated task's run on its own: ``dig`` for ``tool_rounds`` requests, then the task's answer.

    Concurrent runs of one member share this model and interleave their requests, so each request is answered from
    the script of the task it carries; ``tasks`` names that task for each of ``requests``. A ``hold`` keeps one
    task's run waiting, at most five seconds, before one of its requests is answered.
    """

    turns: list[Sequence[ScriptStep]] = field(default_factory=list)
    tool_rounds: int = 6
    tasks: list[str] = field(default_factory=list)
    hold: _Hold | None = None

    async def stream(self, request: ModelRequest) -> AsyncIterator[StreamEvent]:
        """Yield the next turn of the task ``request`` carries."""
        task = next(name for name in ("Task A", "Task B") if any(name in str(m.content) for m in request.messages))
        self.tasks.append(task)
        number = self.tasks.count(task)
        turn = (
            calls(tool_call("dig", f"call_{task[-1]}_{number}"))
            if number <= self.tool_rounds
            else answer(f"{task} done")
        )
        hold = self.hold
        if hold is not None and (task, number) == (hold.task, hold.request):

            async def wait() -> None:
                await asyncio.wait_for(hold.release.wait(), timeout=5)

            turn = [Await(wait), *turn]
        # The base model takes the queued turn at once, before another run's request can queue its own.
        self.turns.append(turn)
        async for stream_event in super().stream(request):
            yield stream_event

    def compacted_tasks(self) -> list[str]:
        """Return the tasks whose runs sent a request that carries a compaction summary."""
        return sorted(
            {task for task, request in zip(self.tasks, self.requests, strict=True) if _summaries(request.messages)},
        )


def _two_writer_runs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[TeamTurn, _PerTaskLoop]:
    """Return the squad whose leader hands the writer two tasks at once, each outgrowing the writer's window."""
    team = squad_turn(
        tmp_path,
        monkeypatch,
        leader=[
            calls(
                tool_call("delegate_task_to_member", "delegate-a", member_id="writer", task="Task A"),
                tool_call("delegate_task_to_member", "delegate-b", member_id="writer", task="Task B"),
            ),
            answer("Both done"),
        ],
        context_window=4000,
    )
    writer = _PerTaskLoop()
    team.models["writer-model"] = writer
    return team, writer


@pytest.mark.asyncio
@pytest.mark.usefixtures("squad_probe")
async def test_parallel_delegations_to_one_member_both_compact(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    summary_calls: SummaryCalls,
) -> None:
    """Two concurrent runs of one member each compact their own loop."""
    team, writer = _two_writer_runs(tmp_path, monkeypatch)

    chunks = await team.stream()

    assert chunks[-1].content.endswith("Both done")
    assert summary_calls.inputs
    assert writer.compacted_tasks() == ["Task A", "Task B"]
    _record, members = team.stored_runs()
    assert sorted(str(member.content) for member in members) == ["Task A done", "Task B done"]


@pytest.mark.asyncio
@pytest.mark.usefixtures("squad_probe")
async def test_a_member_run_whose_compaction_failed_leaves_its_sibling_run_compacting(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    summary_calls: SummaryCalls,
) -> None:
    """Each member run keeps its own compaction state: the run whose summary failed stops, its sibling still compacts."""
    team, writer = _two_writer_runs(tmp_path, monkeypatch)
    failed: list[str] = []
    # Task B's run waits before its third request is answered, so Task A's run outgrows its window first.
    hold = _Hold("Task B", request=3)
    writer.hold = hold

    async def fail_task_a(*, summary_input: str, **kwargs: Any) -> str:  # noqa: ANN401
        if "Task A" in summary_input:
            failed.append(summary_input)
            hold.release.set()
            msg = "summary model unavailable"
            raise RuntimeError(msg)
        return await summary_calls(summary_input=summary_input, **kwargs)

    monkeypatch.setattr("mindroom.history.summarizer.generate_compaction_summary", fail_task_a)

    chunks = await team.stream()

    assert chunks[-1].content.endswith("Both done")
    # Task A's run tried once and then stopped; Task B's run, which outgrew its window after that, still compacted.
    assert len(failed) == 1
    assert summary_calls.inputs
    assert writer.compacted_tasks() == ["Task B"]
    _record, members = team.stored_runs()
    assert sorted(str(member.content) for member in members) == ["Task A done", "Task B done"]
