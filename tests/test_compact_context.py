"""Tests for the `compact_context` manual compaction trigger."""

from __future__ import annotations

import threading
import time
from dataclasses import replace
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any
from unittest.mock import AsyncMock, patch

import pytest

from mindroom import ai
from mindroom.agent_loop.spec import RunContext, UnstoredSession
from mindroom.config.agent import AgentConfig, TeamConfig
from mindroom.config.main import Config
from mindroom.config.memory import MemoryConfig
from mindroom.config.models import CompactionConfig, CompactionOverrideConfig, DefaultsConfig, ModelConfig
from mindroom.custom_tools.compact_context import CompactContextTools
from mindroom.history.manual import schedule_compaction_before_next_reply
from mindroom.history.session_context import load_scope_session
from mindroom.history.storage import has_queued_force_compaction, read_scope_state
from mindroom.history.summary_message import compaction_summary_message, is_scope_summary
from mindroom.history.types import (
    CompactionLifecycleFailure,
    HistoryScope,
    MidTurnCompactionRequest,
    with_force_compaction,
    with_force_compaction_flag,
)
from mindroom.llm.message_meta import MessageMeta, ModelProvenance
from mindroom.llm.messages import Message
from mindroom.llm.provider import ModelRequest
from mindroom.llm.runs import RunRecord, RunStatus
from mindroom.llm.usage import MessageMetrics, TokenCounts
from mindroom.message_target import MessageTarget
from mindroom.providers.registry import model_token_counter
from mindroom.session_storage.agent_storage import create_session_storage
from mindroom.session_storage.store import ConversationStore, persist_to
from mindroom.tool_jobs.execution import _detached, approval_can_run_as_job, wait_mode
from mindroom.tool_jobs.execution_authority import JobCall, JobTool
from mindroom.tool_system.invocation import ToolCallContext, run_tool_call
from mindroom.tool_system.runtime_context import ToolRuntimeContext, tool_runtime_context
from mindroom.tool_system.toolkits import adapt_toolkit
from mindroom.tool_system.worker_routing import ToolExecutionIdentity
from tests.access_schema_support import with_responder_access
from tests.authorization_helpers import (
    make_test_tool_runtime_context,
)
from tests.fakes.scripted_model import ScriptedModel, answer, calls, tool_call
from tests.fakes.summary_model import summary_model, summary_steps
from tests.history_helpers import (
    RecordingCompactionLifecycle,
    _runtime_paths,
    _session,
    completed_outcome,
    folded_run_ids,
    seed_summary,
    stamp_request_identity,
)
from tests.history_helpers import _make_config as _history_config
from tests.runtime_fixture_helpers import bind_runtime_paths, make_conversation_reader_mock, make_relation_lookup
from tests.support.sessions import seed_session
from tests.support.turn_mocks import install_model_providers, make_turn_context
from tests.support.turn_preparation import prepare_history_for_run_for_test

if TYPE_CHECKING:
    from pathlib import Path

    from mindroom.constants import RuntimePaths


COMPACT_CONTEXT_SUCCESS = "Compaction will run before the next reply in this conversation scope."


def _make_config(
    tmp_path: Path,
    *,
    context_window: int | None = 48_000,
    compaction: CompactionConfig | None = None,
) -> tuple[Config, RuntimePaths]:
    return _history_config(tmp_path, context_window=context_window, defaults_compaction=compaction)


def _completed_run(run_id: str, *, agent_id: str) -> RunRecord:
    return RunRecord(
        run_id=run_id,
        agent_id=agent_id,
        status=RunStatus.completed,
    )


def _execution_identity(*, agent_name: str = "test_agent") -> ToolExecutionIdentity:
    return ToolExecutionIdentity(
        channel="matrix",
        agent_name=agent_name,
        requester_id="@user:localhost",
        room_id="!room:localhost",
        thread_id=None,
        resolved_thread_id=None,
        session_id="session-1",
        tenant_id=None,
        account_id=None,
    )


_AGENT_SCOPE = HistoryScope(kind="agent", scope_id="test_agent")


def _member_runtime_context(
    config: Config,
    runtime_paths: RuntimePaths,
    *,
    agent_name: str = "test_agent",
) -> ToolRuntimeContext:
    """Return the tool context of a team member's turn; the team scope travels on each call's context instead."""
    return make_test_tool_runtime_context(
        agent_name=agent_name,
        target=MessageTarget(
            room_id="!room:localhost",
            source_thread_id="thread-1",
            resolved_thread_id="thread-1",
            reply_to_event_id=None,
            session_id="session-1",
        ),
        requester_id="@alice:localhost",
        client=SimpleNamespace(),
        config=config,
        runtime_paths=runtime_paths,
        relations=make_relation_lookup(),
        conversation_reader=make_conversation_reader_mock(),
    )


async def _compact_as_team_member(tool: CompactContextTools, team_scope: HistoryScope) -> object:
    """Call ``compact_context`` as the team runtime runs a member's call: with the team scope on its context."""
    [function] = adapt_toolkit(tool).functions
    context = ToolCallContext(run_id="member-run", session_id="session-1", history_scope=team_scope, user_id=None)
    return (await run_tool_call(function, {}, context, middleware=())).value


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "compaction",
    [None, CompactionConfig(enabled=False), CompactionConfig()],
    ids=["built-in", "disabled", "enabled"],
)
async def test_schedule_compaction_before_next_reply_is_public_manual_seam(
    tmp_path: Path,
    compaction: CompactionConfig | None,
) -> None:
    """Manual compaction is scheduled without the tool adapter, whether or not compaction runs automatically."""
    config, runtime_paths = _make_config(tmp_path, compaction=compaction)
    identity = _execution_identity()
    storage = create_session_storage("test_agent", config, runtime_paths, execution_identity=identity)
    seed_session(storage, _session("session-1", runs=[_completed_run("run-1", agent_id="test_agent")]))

    unavailable = await schedule_compaction_before_next_reply(
        scope=_AGENT_SCOPE,
        agent_name="test_agent",
        session_id="session-1",
        runtime_paths=runtime_paths,
        config=config,
        execution_identity=identity,
        active_model_name=None,
        room_id=None,
    )

    assert has_queued_force_compaction(storage, "session-1")
    assert unavailable is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("context_window", "expected_error"),
    [
        (
            None,
            "Error: Compaction is unavailable for this scope because no context_window is configured on the "
            "active model.",
        ),
        (
            4096,
            "Error: Compaction is unavailable for this scope because the active compaction model leaves no "
            "usable summary input budget after reserve and prompt overhead.",
        ),
        (
            10_000,
            "Error: Compaction is unavailable for this scope because the summary input budget must exceed "
            "2,000 tokens to provide meaningful headroom for a smaller retry.",
        ),
    ],
    ids=["no-context-window", "no-summary-input-budget", "no-retry-headroom"],
)
async def test_compact_context_refuses_a_scope_without_a_usable_summary_budget(
    tmp_path: Path,
    context_window: int | None,
    expected_error: str,
) -> None:
    """A request that manual validation refuses never opens the scope's store, so it leaves the session untouched."""
    config, runtime_paths = _make_config(tmp_path, context_window=context_window)
    identity = _execution_identity()
    storage = create_session_storage("test_agent", config, runtime_paths, execution_identity=identity)
    seed_session(storage, _session("session-1", runs=[_completed_run("run-1", agent_id="test_agent")]))
    tool = CompactContextTools(
        agent_name="test_agent",
        config=config,
        runtime_paths=runtime_paths,
        execution_identity=identity,
    )

    with patch("mindroom.history.manual.create_scope_session_storage") as open_store:
        result = await tool.compact_context()

    assert result == expected_error
    open_store.assert_not_called()
    assert not has_queued_force_compaction(storage, "session-1")


@pytest.mark.asyncio
@pytest.mark.parametrize("mid_turn", [True, False], ids=["mid-turn", "next-reply"])
async def test_compact_context_rejects_focus_that_exhausts_the_summary_budget(
    tmp_path: Path,
    *,
    mid_turn: bool,
) -> None:
    """Neither a live request nor a durable flag is accepted with too little room for summary input."""
    config, paths = _make_config(tmp_path, context_window=8192, compaction=CompactionConfig(reserve_tokens=3000))
    identity = _execution_identity()
    store = create_session_storage("test_agent", config, paths, execution_identity=identity)
    seed_session(store, _session("session-1", runs=[_completed_run("earlier", agent_id="test_agent")]))
    [function] = adapt_toolkit(CompactContextTools("test_agent", config, paths, identity)).functions
    requests: dict[HistoryScope, MidTurnCompactionRequest] = {}
    context = ToolCallContext(
        run_id="current",
        session_id="session-1",
        user_id=None,
        compaction_requests=requests if mid_turn else None,
    )

    rejected = await run_tool_call(function, {"focus": "界" * 885}, context, middleware=())
    assert rejected.succeeded
    assert "shorten focus" in str(rejected.value)
    assert not requests
    assert not has_queued_force_compaction(store, "session-1")

    accepted = await run_tool_call(function, {"focus": "Keep checks"}, context, middleware=())
    assert "Compaction will run" in str(accepted.value)
    assert requests == ({_AGENT_SCOPE: MidTurnCompactionRequest("Keep checks")} if mid_turn else {})
    assert has_queued_force_compaction(store, "session-1") is not mid_turn


@pytest.mark.asyncio
@pytest.mark.parametrize("mid_turn", [True, False], ids=["mid-turn", "next-reply"])
async def test_compact_context_accepts_long_focus_and_normalizes_whitespace(
    tmp_path: Path,
    *,
    mid_turn: bool,
) -> None:
    """Focus longer than 1,000 characters succeeds within the summary budget; blank focus normalizes to None."""
    config, paths = _make_config(tmp_path)
    identity = _execution_identity()
    store = create_session_storage("test_agent", config, paths, execution_identity=identity)
    seed_session(store, _session("session-1", runs=[_completed_run("earlier", agent_id="test_agent")]))
    tool = CompactContextTools("test_agent", config, paths, identity)
    [function] = adapt_toolkit(tool).functions
    requests: dict[HistoryScope, MidTurnCompactionRequest] = {}
    context = ToolCallContext(
        run_id="current",
        session_id="session-1",
        user_id=None,
        compaction_requests=requests if mid_turn else None,
    )

    long_focus = ("Keep benchmark numbers and exact file paths. " * 56).strip()
    assert len(long_focus) > 2_500
    accepted = await run_tool_call(function, {"focus": f"  \n{long_focus}\n  "}, context, middleware=())
    assert accepted.succeeded
    assert "Compaction will run" in str(accepted.value)
    if mid_turn:
        assert requests == {_AGENT_SCOPE: MidTurnCompactionRequest(long_focus)}
    else:
        stored = store.load_session("session-1")
        assert stored is not None
        assert read_scope_state(stored).compaction_focus == long_focus

    blank = await run_tool_call(function, {"focus": "  \n\t  "}, context, middleware=())
    assert blank.succeeded
    assert "Compaction will run" in str(blank.value)
    if mid_turn:
        assert requests == {_AGENT_SCOPE: MidTurnCompactionRequest()}
    else:
        stored = store.load_session("session-1")
        assert stored is not None
        assert read_scope_state(stored).compaction_focus is None

    non_string_focus: Any = 123
    with pytest.raises(ValueError, match=r"focus must be a string\."):
        await tool.compact_context(focus=non_string_focus)


@pytest.mark.asyncio
async def test_compact_context_executes_fold_with_long_focus(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A >2,500-char focus flows all the way through build_summary_input and the summary model fold."""
    config, runtime_paths = _make_config(tmp_path)
    identity = _execution_identity()
    storage = create_session_storage("test_agent", config, runtime_paths, execution_identity=identity)
    session = _session(
        "session-1",
        runs=[
            RunRecord(
                run_id="run-1",
                agent_id="test_agent",
                status=RunStatus.completed,
                messages=[
                    Message(role="user", content="Capture benchmark run 42 results."),
                    Message(role="assistant", content="Recorded p95 latency 12.4ms on commit abc123."),
                ],
            ),
        ],
    )
    seed_session(storage, session)
    seed_summary(storage, session, _AGENT_SCOPE, "Earlier handoff summary.")

    long_focus = ("Keep benchmark numbers, commit SHAs, and exact file paths. " * 45).strip()
    assert len(long_focus) > 2_500
    tool = CompactContextTools("test_agent", config, runtime_paths, identity)
    assert await tool.compact_context(focus=long_focus) == COMPACT_CONTEXT_SUCCESS

    reloaded = storage.load_session("session-1")
    assert reloaded is not None
    summary_provider = summary_model(
        "folded long-focus summary",
        token_counter=model_token_counter(config, runtime_paths, "default"),
    )
    install_model_providers(monkeypatch, {"default": summary_provider})
    prepared = await prepare_history_for_run_for_test(
        agent_name="test_agent",
        full_prompt="Next question",
        session_id="session-1",
        runtime_paths=runtime_paths,
        config=config,
        execution_identity=None,
        storage=storage,
        session=reloaded,
    )

    assert prepared.compaction_reply_outcome == "success"
    assert len(summary_provider.requests) == 1
    request = summary_provider.requests[0]
    system_text = "\n".join(str(m.content) for m in request.messages if m.role == "system")
    user_text = "\n".join(str(m.content) for m in request.messages if m.role == "user")
    assert f"<compaction_focus>\n{long_focus}\n</compaction_focus>" in system_text
    assert "Earlier handoff summary." in user_text
    assert "Recorded p95 latency 12.4ms on commit abc123." in user_text

    persisted = storage.load_session("session-1")
    assert persisted is not None
    assert persisted.summary is not None
    assert persisted.summary.text == "folded long-focus summary"
    assert persisted.runs == []
    assert not has_queued_force_compaction(storage, "session-1")
    assert read_scope_state(persisted).compaction_focus is None


@pytest.mark.asyncio
async def test_compact_context_warm_fork_succeeds_when_cold_xml_cannot_fit_existing_handoff(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A 16K warm-cache session with a large handoff + focus succeeds via warm fork instead of failing cold XML."""
    config, runtime_paths = _make_config(
        tmp_path,
        context_window=16_384,
        compaction=CompactionConfig(enabled=True, reserve_tokens=8_192),
    )
    identity = _execution_identity()
    storage = create_session_storage("test_agent", config, runtime_paths, execution_identity=identity)

    # ~4,800-token handoff exceeds the 16K cold XML focused budget (4,554 - 242 = 4,312), while the warm fork
    # input limit is ~7,865 tokens and comfortably fits the live request plus the focused summary prompt.
    existing_handoff = ("Keep benchmark numbers and exact file paths in mind. " * 380).strip()
    counter = model_token_counter(config, runtime_paths, "default")
    active_model = ScriptedModel(
        [summary_steps("## Goal\nWarm fork summary")],
        token_counter=counter,
    )
    system_message = Message(role="system", content="System.")
    user_message = Message(role="user", content="Follow up on benchmark run 42.")
    live_request = ModelRequest(
        messages=(
            system_message,
            compaction_summary_message(existing_handoff, run_local=False),
            user_message,
        ),
    )
    assistant_message = Message(
        role="assistant",
        content="Verified latency regression fix.",
        created_at=int(time.time()),
        metrics=MessageMetrics(tokens=TokenCounts(input_tokens=5_200, output_tokens=10)),
        meta=MessageMeta(model=ModelProvenance(active_model.identity.id, active_model.identity.provider)),
    )
    stamp_request_identity(assistant_message, active_model, live_request)
    session = _session(
        "session-1",
        runs=[
            RunRecord(
                run_id="run-1",
                agent_id="test_agent",
                status=RunStatus.completed,
                messages=[user_message, assistant_message],
            ),
        ],
    )
    seed_session(storage, session)
    seed_summary(storage, session, _AGENT_SCOPE, existing_handoff)

    focus = "Keep the benchmark numbers."
    tool = CompactContextTools("test_agent", config, runtime_paths, identity)
    [function] = adapt_toolkit(tool).functions
    mid_turn_requests: dict[HistoryScope, MidTurnCompactionRequest] = {}
    mid_turn_ctx = ToolCallContext(
        run_id="current",
        session_id="session-1",
        user_id=None,
        compaction_requests=mid_turn_requests,
    )
    mid_turn_result = await run_tool_call(function, {"focus": focus}, mid_turn_ctx, middleware=())
    assert mid_turn_result.succeeded
    assert "Compaction will run now" in str(mid_turn_result.value)
    assert mid_turn_requests == {_AGENT_SCOPE: MidTurnCompactionRequest(focus)}

    assert await tool.compact_context(focus=focus) == COMPACT_CONTEXT_SUCCESS
    reloaded = storage.load_session("session-1")
    assert reloaded is not None

    install_model_providers(
        monkeypatch,
        {
            "default": summary_model(
                model_id=active_model.identity.id,
                provider=active_model.identity.provider,
                token_counter=counter,
            ),
        },
    )
    xml_mock = AsyncMock(side_effect=AssertionError("cold XML fallback should not run when warm fork fits"))
    with patch("mindroom.history.summarizer.generate_compaction_summary", new=xml_mock):
        prepared = await prepare_history_for_run_for_test(
            agent_name="test_agent",
            full_prompt="Next question",
            session_id="session-1",
            runtime_paths=runtime_paths,
            config=config,
            execution_identity=None,
            model=active_model,
            system_prompt="System.",
            storage=storage,
            session=reloaded,
        )

    assert prepared.compaction_reply_outcome == "success"
    xml_mock.assert_not_awaited()
    assert len(active_model.requests) == 1
    fork_prompt = "\n".join(str(m.content) for m in active_model.requests[0].messages)
    assert f"<compaction_focus>\n{focus}\n</compaction_focus>" in fork_prompt
    persisted = storage.load_session("session-1")
    assert persisted is not None
    assert persisted.summary is not None
    assert persisted.summary.text == "## Goal\nWarm fork summary"
    assert not has_queued_force_compaction(storage, "session-1")


@pytest.mark.asyncio
async def test_compact_context_cold_fold_reports_focus_budget_error_when_focus_crowds_out_existing_handoff(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When cold XML cannot fit an existing handoff + run with the focus, it reports the focus budget error."""
    config, runtime_paths = _make_config(tmp_path, context_window=16_384)
    identity = _execution_identity()
    storage = create_session_storage("test_agent", config, runtime_paths, execution_identity=identity)
    existing_handoff = "Keep benchmark numbers and exact file paths in mind. " * 200
    session = _session(
        "session-1",
        runs=[
            RunRecord(
                run_id="run-1",
                agent_id="test_agent",
                status=RunStatus.completed,
                messages=[
                    Message(role="user", content="Follow up on benchmark run 42."),
                    Message(role="assistant", content="Verified latency regression fix."),
                ],
            ),
        ],
    )
    seed_session(storage, session)
    seed_summary(storage, session, _AGENT_SCOPE, existing_handoff)

    # On a 16K summary model (4,554 input budget), a 2,249-char focus leaves 2,090 tokens (>= 2,001),
    # which passes coarse admission but leaves no room for the ~2,500-token handoff on the cold XML path.
    long_focus = ("Keep benchmark details and open questions. " * 55)[:2_249]
    tool = CompactContextTools("test_agent", config, runtime_paths, identity)
    assert await tool.compact_context(focus=long_focus) == COMPACT_CONTEXT_SUCCESS

    reloaded = storage.load_session("session-1")
    assert reloaded is not None
    summary_provider = summary_model(
        "tight-budget folded summary",
        token_counter=model_token_counter(config, runtime_paths, "default"),
    )
    install_model_providers(monkeypatch, {"default": summary_provider})
    lifecycle = RecordingCompactionLifecycle()
    failed = await prepare_history_for_run_for_test(
        agent_name="test_agent",
        full_prompt="Next question",
        session_id="session-1",
        runtime_paths=runtime_paths,
        config=config,
        execution_identity=None,
        storage=storage,
        session=reloaded,
        compaction_lifecycle=lifecycle,
    )

    assert failed.compaction_reply_outcome == "failed"
    assert summary_provider.requests == []
    failures = [event for event in lifecycle.events if isinstance(event, CompactionLifecycleFailure)]
    assert len(failures) == 1
    assert "shorten focus" in failures[0].failure_reason
    assert not has_queued_force_compaction(storage, "session-1")

    # Retrying the same history with a shorter focus succeeds cleanly on the cold XML path.
    assert await tool.compact_context(focus="Keep benchmark details") == COMPACT_CONTEXT_SUCCESS
    reloaded = storage.load_session("session-1")
    assert reloaded is not None
    succeeded = await prepare_history_for_run_for_test(
        agent_name="test_agent",
        full_prompt="Next question",
        session_id="session-1",
        runtime_paths=runtime_paths,
        config=config,
        execution_identity=None,
        storage=storage,
        session=reloaded,
    )
    assert succeeded.compaction_reply_outcome == "success"
    assert len(summary_provider.requests) == 1
    persisted = storage.load_session("session-1")
    assert persisted is not None
    assert persisted.summary is not None
    assert persisted.summary.text == "tight-budget folded summary"


@pytest.mark.asyncio
async def test_compact_context_saves_only_the_scope_metadata(tmp_path: Path) -> None:
    """Scheduling writes only the session metadata, so it cannot overwrite runs or tool state a reply saves."""
    config, runtime_paths = _make_config(tmp_path)
    identity = _execution_identity()
    storage = create_session_storage("test_agent", config, runtime_paths, execution_identity=identity)
    seeded = _session("session-1", runs=[_completed_run("run-1", agent_id="test_agent")])
    seeded.metadata = {"other": "kept"}
    seeded.session_state = {"tool": "state"}
    seed_session(storage, seeded)
    tool = CompactContextTools(
        agent_name="test_agent",
        config=config,
        runtime_paths=runtime_paths,
        execution_identity=identity,
    )

    result = await tool.compact_context()

    assert result == COMPACT_CONTEXT_SUCCESS
    stored = storage.load_session("session-1")
    assert stored is not None
    assert [run.run_id for run in stored.runs] == ["run-1"]
    assert stored.session_state == {"tool": "state"}
    queued_state = read_scope_state(stored)
    assert queued_state.force_compact_before_next_run is True
    assert queued_state.compaction_intent_id is not None
    assert stored.metadata == with_force_compaction_flag(
        {"other": "kept"},
        forced=True,
        intent_id=queued_state.compaction_intent_id,
    )


@pytest.mark.asyncio
async def test_compact_context_writes_the_request_in_the_database_s_lane(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The request's metadata write runs in the database's lane, behind the session's other writes."""
    config, runtime_paths = _make_config(tmp_path)
    identity = _execution_identity()
    storage = create_session_storage("test_agent", config, runtime_paths, execution_identity=identity)
    seed_session(storage, _session("session-1", runs=[_completed_run("run-1", agent_id="test_agent")]))
    writing_threads: list[str] = []
    update_metadata = ConversationStore.update_metadata

    def recording(self: ConversationStore, *args: Any, **kwargs: Any) -> None:  # noqa: ANN401
        writing_threads.append(threading.current_thread().name)
        update_metadata(self, *args, **kwargs)

    monkeypatch.setattr(ConversationStore, "update_metadata", recording)
    tool = CompactContextTools(
        agent_name="test_agent",
        config=config,
        runtime_paths=runtime_paths,
        execution_identity=identity,
    )

    assert await tool.compact_context() == COMPACT_CONTEXT_SUCCESS

    assert len(writing_threads) == 1
    assert writing_threads[0].startswith("conversation-store"), writing_threads


@pytest.mark.asyncio
async def test_compact_context_can_use_compaction_model_window_when_active_model_has_none(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Manual compaction should work when only the selected compaction model declares a context window."""
    config, runtime_paths = _history_config(
        tmp_path,
        defaults_compaction=CompactionConfig(model="summary-model"),
        models={
            "default": ModelConfig(provider="openai", id="test-model", context_window=None),
            "summary-model": ModelConfig(provider="openai", id="summary-model", context_window=32_000),
        },
    )
    identity = _execution_identity()
    storage = create_session_storage("test_agent", config, runtime_paths, execution_identity=identity)
    session = _session(
        "session-1",
        runs=[
            _completed_run("run-1", agent_id="test_agent"),
            _completed_run("run-2", agent_id="test_agent"),
            _completed_run("run-3", agent_id="test_agent"),
            _completed_run("run-4", agent_id="test_agent"),
        ],
    )
    seed_session(storage, session)

    tool = CompactContextTools(
        agent_name="test_agent",
        config=config,
        runtime_paths=runtime_paths,
        execution_identity=identity,
    )

    result = await tool.compact_context()
    assert result == COMPACT_CONTEXT_SUCCESS

    install_model_providers(monkeypatch, {"summary-model": summary_model()})
    with patch(
        "mindroom.history.summarizer.generate_compaction_summary",
        new=AsyncMock(
            return_value="merged summary",
        ),
    ):
        lifecycle = RecordingCompactionLifecycle()
        prepared = await prepare_history_for_run_for_test(
            compaction_lifecycle=lifecycle,
            agent_name="test_agent",
            full_prompt="Current question",
            session_id="session-1",
            runtime_paths=runtime_paths,
            config=config,
            execution_identity=None,
            storage=storage,
        )

    persisted = storage.load_session("session-1")
    assert persisted is not None
    assert persisted.summary is not None
    assert persisted.summary.text == "merged summary"
    assert not has_queued_force_compaction(storage, "session-1")
    assert prepared.compaction_reply_outcome == "success"
    outcome = completed_outcome(lifecycle)
    assert outcome.window_tokens == 0
    assert outcome.history_budget_tokens is None
    assert outcome.to_notice_metadata()["version"] == 3
    assert outcome.to_notice_metadata()["window_tokens"] == 0
    assert "history budget" not in outcome.format_notice()
    assert "/ 0 " not in outcome.format_notice()


@pytest.mark.asyncio
async def test_compact_context_follows_the_agents_own_compaction_config(tmp_path: Path) -> None:
    """An agent's own compaction model makes manual compaction available where the defaults leave no window."""
    config, runtime_paths = _history_config(
        tmp_path,
        compaction=CompactionOverrideConfig(model="summary-model"),
        models={
            "default": ModelConfig(provider="openai", id="test-model", context_window=None),
            "summary-model": ModelConfig(provider="openai", id="summary-model", context_window=32_000),
        },
    )
    tool = CompactContextTools(
        agent_name="test_agent",
        config=config,
        runtime_paths=runtime_paths,
        execution_identity=_execution_identity(),
    )

    assert await tool.compact_context() == COMPACT_CONTEXT_SUCCESS


@pytest.mark.asyncio
async def test_compact_context_sets_force_flag_for_team_scope_only(tmp_path: Path) -> None:
    """Only the team scope should receive the forced-compaction flag."""
    config, runtime_paths = _make_config(tmp_path)
    identity = _execution_identity()
    storage = create_session_storage("test_agent", config, runtime_paths, execution_identity=identity)
    seed_session(storage, _session("session-1", runs=[_completed_run("run-1", agent_id="test_agent")]))

    tool = CompactContextTools(
        agent_name="test_agent",
        config=config,
        runtime_paths=runtime_paths,
        execution_identity=identity,
    )

    team_scope = HistoryScope(kind="team", scope_id="team-123")
    team_context = load_scope_session(
        scope=team_scope,
        session_id="session-1",
        runtime_paths=runtime_paths,
        config=config,
        execution_identity=identity,
    ).with_session()
    assert team_context.session is not None
    seed_session(team_context.storage, team_context.session)
    with tool_runtime_context(_member_runtime_context(config, runtime_paths)):
        await _compact_as_team_member(tool, team_scope)

    assert not has_queued_force_compaction(storage, "session-1")
    assert has_queued_force_compaction(team_context.storage, "session-1")


@pytest.mark.asyncio
async def test_prepare_history_for_run_clears_forced_flag_when_no_visible_runs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Forced compaction clears itself when the scope has no visible runs to compact."""
    config, runtime_paths = _make_config(tmp_path)
    storage = create_session_storage("test_agent", config, runtime_paths, execution_identity=_execution_identity())
    session = _session("session-1")
    session.metadata = with_force_compaction(session.metadata)
    seed_session(storage, session)

    summary_mock = AsyncMock()
    install_model_providers(monkeypatch, {"default": summary_model()})
    with patch(
        "mindroom.history.summarizer.generate_compaction_summary",
        new=summary_mock,
    ):
        prepared = await prepare_history_for_run_for_test(
            agent_name="test_agent",
            full_prompt="Current question",
            session_id="session-1",
            runtime_paths=runtime_paths,
            config=config,
            execution_identity=None,
            storage=storage,
            session=session,
        )

    persisted = storage.load_session("session-1")
    assert persisted is not None
    assert persisted.summary is None
    assert not has_queued_force_compaction(storage, "session-1")
    assert prepared.compaction_reply_outcome == "failed"
    summary_mock.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("focus", [None, "Keep the benchmark result"], ids=["legacy-flag", "focus"])
async def test_prepare_history_for_run_forced_compaction_compacts_single_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    focus: str | None,
) -> None:
    """Forced compaction of a single run produces a summary and clears the flag."""
    config, runtime_paths = _make_config(tmp_path)
    storage = create_session_storage("test_agent", config, runtime_paths, execution_identity=_execution_identity())
    session = _session(
        "session-1",
        runs=[
            _completed_run("run-1", agent_id="test_agent"),
        ],
    )
    if focus is None:
        session.metadata = with_force_compaction(session.metadata)
    seed_session(storage, session)
    if focus is not None:
        tool = CompactContextTools("test_agent", config, runtime_paths, _execution_identity())
        assert await tool.compact_context(focus=f"  {focus}\n") == COMPACT_CONTEXT_SUCCESS
        session = storage.load_session("session-1")
        assert session is not None
        assert read_scope_state(session).compaction_focus == focus

    install_model_providers(monkeypatch, {"default": summary_model()})
    summarize = AsyncMock(return_value="single run summary")
    with patch("mindroom.history.summarizer.generate_compaction_summary", new=summarize):
        prepared = await prepare_history_for_run_for_test(
            agent_name="test_agent",
            full_prompt="Current question",
            session_id="session-1",
            runtime_paths=runtime_paths,
            config=config,
            execution_identity=None,
            storage=storage,
            session=session,
        )

    persisted = storage.load_session("session-1")
    assert persisted is not None
    assert persisted.summary is not None
    assert persisted.summary.text == "single run summary"
    assert persisted.runs == []
    assert not has_queued_force_compaction(storage, "session-1")
    assert read_scope_state(persisted).compaction_focus is None
    prompt = summarize.await_args.kwargs["summary_prompt"]
    if focus is None:
        assert "<compaction_focus>" not in prompt
    else:
        assert f"<compaction_focus>\n{focus}\n</compaction_focus>" in prompt
    assert len(folded_run_ids(storage)) == 1
    assert prepared.compaction_reply_outcome == "success"


@pytest.mark.asyncio
async def test_a_request_survives_the_requesting_runs_terminal_save_and_a_concurrent_metadata_change(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The metadata flag alone carries a request to the next reply: no run save writes metadata, and changes merge."""
    config, runtime_paths = _make_config(tmp_path)
    identity = _execution_identity()
    storage = create_session_storage("test_agent", config, runtime_paths, execution_identity=identity)
    seed_session(storage, _session("session-1", runs=[_completed_run("run-1", agent_id="test_agent")]))
    # The requesting run and another writer both loaded the session before the run's tool call asked for compaction.
    running = storage.load_session("session-1")
    other_copy = storage.load_session("session-1")
    assert running is not None
    assert other_copy is not None
    tool = CompactContextTools(
        agent_name="test_agent",
        config=config,
        runtime_paths=runtime_paths,
        execution_identity=identity,
    )

    assert await tool.compact_context() == COMPACT_CONTEXT_SUCCESS
    storage.update_metadata(other_copy, lambda metadata: {**(metadata or {}), "other": "kept"})
    # The run's tools changed the state they share, which its terminal record saves with it.
    running.session_state["tool"] = "state"
    await persist_to(storage, running)(_completed_run("run-2", agent_id="test_agent"))

    stored = storage.load_session("session-1")
    assert stored is not None
    assert stored.session_state == {"tool": "state"}
    queued_state = read_scope_state(stored)
    assert queued_state.force_compact_before_next_run is True
    assert queued_state.compaction_intent_id is not None
    assert stored.metadata == with_force_compaction_flag(
        {"other": "kept"},
        forced=True,
        intent_id=queued_state.compaction_intent_id,
    )
    install_model_providers(monkeypatch, {"default": summary_model()})
    with patch("mindroom.history.summarizer.generate_compaction_summary", new=AsyncMock(return_value="summary")):
        prepared = await prepare_history_for_run_for_test(
            agent_name="test_agent",
            full_prompt="Current question",
            session_id="session-1",
            runtime_paths=runtime_paths,
            config=config,
            execution_identity=None,
            storage=storage,
        )

    assert prepared.compaction_reply_outcome == "success"
    compacted = storage.load_session("session-1")
    assert compacted is not None
    assert compacted.summary is not None
    assert compacted.summary.text == "summary"
    # The request was the flag, which the compaction cleared, so the reply after this one does not compact again.
    assert not has_queued_force_compaction(storage, "session-1")


@pytest.mark.asyncio
async def test_a_requested_compaction_keeps_metadata_another_writer_stored_meanwhile(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A reply that compacts on a queued request clears the flag in the row's metadata, not in its loaded copy."""
    config, runtime_paths = _make_config(tmp_path)
    storage = create_session_storage("test_agent", config, runtime_paths, execution_identity=_execution_identity())
    seeded = _session("session-1", runs=[_completed_run("run-1", agent_id="test_agent")])
    seeded.metadata = with_force_compaction(seeded.metadata)
    seed_session(storage, seeded)
    session = storage.load_session("session-1")
    assert session is not None
    # Another writer changes the row's metadata after this reply loaded it.
    other = storage.load_session("session-1")
    assert other is not None
    storage.update_metadata(other, lambda metadata: {**(metadata or {}), "other": "kept"})

    install_model_providers(monkeypatch, {"default": summary_model()})
    with patch("mindroom.history.summarizer.generate_compaction_summary", new=AsyncMock(return_value="summary")):
        await prepare_history_for_run_for_test(
            agent_name="test_agent",
            full_prompt="Current question",
            session_id="session-1",
            runtime_paths=runtime_paths,
            config=config,
            execution_identity=None,
            storage=storage,
            session=session,
        )

    stored = storage.load_session("session-1")
    assert stored is not None
    assert stored.metadata == {"other": "kept"}
    assert stored.summary is not None
    assert not has_queued_force_compaction(storage, "session-1")


@pytest.mark.asyncio
async def test_in_flight_compaction_preserves_newer_manual_request_with_different_focus(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Finishing one manual compaction clears only its own intent and preserves a newer request queued in flight."""
    config, runtime_paths = _make_config(tmp_path)
    identity = _execution_identity()
    storage = create_session_storage("test_agent", config, runtime_paths, execution_identity=identity)
    seed_session(storage, _session("session-1", runs=[_completed_run("run-1", agent_id="test_agent")]))
    tool = CompactContextTools(
        agent_name="test_agent",
        config=config,
        runtime_paths=runtime_paths,
        execution_identity=identity,
    )

    assert await tool.compact_context(focus="Keep API details") == COMPACT_CONTEXT_SUCCESS
    first_stored = storage.load_session("session-1")
    assert first_stored is not None
    first_intent_id = read_scope_state(first_stored).compaction_intent_id
    assert first_intent_id is not None

    prompts_seen: list[str] = []

    async def summarize_while_newer_request_arrives(
        *_args: object,
        summary_prompt: str,
        **_kwargs: object,
    ) -> str:
        prompts_seen.append(summary_prompt)
        # While compaction #1 is summarizing, a newer manual request arrives with a different focus.
        assert await tool.compact_context(focus="Keep deployment checklist") == COMPACT_CONTEXT_SUCCESS
        return "Summary for first request."

    install_model_providers(monkeypatch, {"default": summary_model()})
    with patch("mindroom.history.summarizer.generate_compaction_summary", new=summarize_while_newer_request_arrives):
        prepared = await prepare_history_for_run_for_test(
            agent_name="test_agent",
            full_prompt="Current question",
            session_id="session-1",
            runtime_paths=runtime_paths,
            config=config,
            execution_identity=None,
            storage=storage,
        )

    assert prepared.compaction_reply_outcome == "success"
    assert len(prompts_seen) == 1
    assert "Keep API details" in prompts_seen[0]
    after = storage.load_session("session-1")
    assert after is not None
    assert after.summary is not None
    assert after.summary.text == "Summary for first request."
    assert has_queued_force_compaction(storage, "session-1") is True
    queued_state = read_scope_state(after)
    assert queued_state.force_compact_before_next_run is True
    assert queued_state.compaction_focus == "Keep deployment checklist"
    assert queued_state.compaction_intent_id is not None
    assert queued_state.compaction_intent_id != first_intent_id


@pytest.mark.asyncio
async def test_compact_context_uses_stable_team_scope_storage(tmp_path: Path) -> None:
    """Team-scoped compaction should persist through the stable team session store."""
    runtime_paths = _runtime_paths(tmp_path)
    config = bind_runtime_paths(
        Config(
            agents={
                "alpha": AgentConfig(display_name="Alpha"),
                "beta": AgentConfig(display_name="Beta"),
            },
            defaults=DefaultsConfig(tools=[]),
            models={"default": ModelConfig(provider="openai", id="test-model", context_window=48_000)},
        ),
        runtime_paths,
    )
    legacy_storage = create_session_storage("alpha", config, runtime_paths, execution_identity=None)
    seed_session(legacy_storage, _session("session-1", runs=[_completed_run("run-1", agent_id="alpha")]))

    identity = _execution_identity(agent_name="beta")
    tool = CompactContextTools(
        agent_name="beta",
        config=config,
        runtime_paths=runtime_paths,
        execution_identity=identity,
    )
    team_scope = HistoryScope(kind="team", scope_id="team-123")

    with tool_runtime_context(_member_runtime_context(config, runtime_paths, agent_name="beta")):
        result = await _compact_as_team_member(tool, team_scope)

    team_context = load_scope_session(
        scope=team_scope,
        session_id="session-1",
        runtime_paths=runtime_paths,
        config=config,
        execution_identity=identity,
    )
    assert team_context.session is not None
    team_state = read_scope_state(team_context.session)
    assert team_state.force_compact_before_next_run is True
    assert result == COMPACT_CONTEXT_SUCCESS


@pytest.mark.asyncio
async def test_compact_context_uses_active_team_model_from_runtime_context(tmp_path: Path) -> None:
    """Team-scoped compaction should honor the actual per-run model override."""
    config, runtime_paths = _history_config(
        tmp_path,
        teams={
            "team_123": TeamConfig(
                display_name="Test Team",
                role="Coordinate work",
                agents=["test_agent"],
            ),
        },
        models={
            "default": ModelConfig(provider="openai", id="default-model", context_window=None),
            "large": ModelConfig(provider="openai", id="large-model", context_window=48_000),
        },
    )
    identity = _execution_identity()
    tool = CompactContextTools(
        agent_name="test_agent",
        config=config,
        runtime_paths=runtime_paths,
        execution_identity=identity,
    )
    team_scope = HistoryScope(kind="team", scope_id="team_123")
    team_context = load_scope_session(
        scope=team_scope,
        session_id="session-1",
        runtime_paths=runtime_paths,
        config=config,
        execution_identity=identity,
    ).with_session()
    assert team_context.session is not None
    team_context.session.runs = [_completed_run("run-1", agent_id="test_agent")]
    seed_session(team_context.storage, team_context.session)

    runtime_context = replace(_member_runtime_context(config, runtime_paths), active_model_name="large")

    with tool_runtime_context(runtime_context):
        result = await _compact_as_team_member(tool, team_scope)

    assert has_queued_force_compaction(team_context.storage, "session-1")
    assert result == COMPACT_CONTEXT_SUCCESS


@pytest.mark.asyncio
async def test_compact_context_uses_room_resolved_team_model_when_runtime_model_missing(
    tmp_path: Path,
) -> None:
    """Team-scoped compaction should reuse the room-aware team model resolver."""
    runtime_paths = _runtime_paths(tmp_path)
    config = bind_runtime_paths(
        Config(
            agents={"test_agent": AgentConfig(display_name="Test Agent")},
            teams={
                "team_123": TeamConfig(
                    display_name="Test Team",
                    role="Coordinate work",
                    agents=["test_agent"],
                    model="default",
                ),
            },
            defaults=DefaultsConfig(tools=[]),
            room_models={"!room:localhost": "large"},
            models={
                "default": ModelConfig(provider="openai", id="default-model", context_window=None),
                "large": ModelConfig(provider="openai", id="large-model", context_window=48_000),
            },
        ),
        runtime_paths,
    )

    identity = _execution_identity()
    tool = CompactContextTools(
        agent_name="test_agent",
        config=config,
        runtime_paths=runtime_paths,
        execution_identity=identity,
    )
    team_scope = HistoryScope(kind="team", scope_id="team_123")
    team_context = load_scope_session(
        scope=team_scope,
        session_id="session-1",
        runtime_paths=runtime_paths,
        config=config,
        execution_identity=identity,
    ).with_session()
    assert team_context.session is not None
    team_context.session.runs = [_completed_run("run-1", agent_id="test_agent")]
    seed_session(team_context.storage, team_context.session)

    runtime_context = _member_runtime_context(config, runtime_paths)

    with tool_runtime_context(runtime_context):
        result = await _compact_as_team_member(tool, team_scope)

    assert has_queued_force_compaction(team_context.storage, "session-1")
    assert result == COMPACT_CONTEXT_SUCCESS


@pytest.mark.asyncio
async def test_compact_context_uses_room_resolved_agent_model_when_runtime_model_missing(
    tmp_path: Path,
) -> None:
    """Agent-scoped compaction should reuse the room-aware runtime model resolver."""
    runtime_paths = _runtime_paths(tmp_path)
    config = bind_runtime_paths(
        Config(
            agents={
                "test_agent": AgentConfig(
                    display_name="Test Agent",
                    model="default",
                ),
            },
            defaults=DefaultsConfig(tools=[]),
            room_models={"!room:localhost": "large"},
            models={
                "default": ModelConfig(provider="openai", id="default-model", context_window=None),
                "large": ModelConfig(provider="openai", id="large-model", context_window=48_000),
            },
        ),
        runtime_paths,
    )

    identity = _execution_identity()
    tool = CompactContextTools(
        agent_name="test_agent",
        config=config,
        runtime_paths=runtime_paths,
        execution_identity=identity,
    )
    scope_context = load_scope_session(
        scope=_AGENT_SCOPE,
        session_id="session-1",
        runtime_paths=runtime_paths,
        config=config,
        execution_identity=identity,
    ).with_session()
    assert scope_context.session is not None
    scope_context.session.runs = [_completed_run("run-1", agent_id="test_agent")]
    seed_session(scope_context.storage, scope_context.session)

    runtime_context = _member_runtime_context(config, runtime_paths)

    with tool_runtime_context(runtime_context):
        result = await tool.compact_context()

    assert has_queued_force_compaction(scope_context.storage, "session-1")
    assert result == COMPACT_CONTEXT_SUCCESS


@pytest.mark.asyncio
async def test_compact_context_with_delegation_compacts_on_parent_resume(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Delegation resumes keep both pending compaction and access to older, committed disk folds."""
    runtime_paths = _runtime_paths(tmp_path)
    config = bind_runtime_paths(
        Config(
            agents={
                "coder": AgentConfig(
                    display_name="Coder",
                    tools=["calculator", "compact_context"],
                    delegate_to=["helper"],
                    model="default",
                ),
                "helper": AgentConfig(display_name="Helper", tools=[], model="helper"),
            },
            defaults=DefaultsConfig(
                tools=[],
                compaction=CompactionConfig(model="summary", reserve_tokens=500),
            ),
            memory=MemoryConfig(backend="none"),
            models={
                "default": ModelConfig(provider="openai", id="coder-model", context_window=48_000),
                "helper": ModelConfig(provider="openai", id="helper-model", context_window=48_000),
                "summary": ModelConfig(provider="openai", id="summary-model", context_window=48_000),
            },
        ),
        runtime_paths,
    )
    config.background_tool_jobs.enabled = False
    with_responder_access(config, "helper", users=["@alice:localhost"])
    coder_model = ScriptedModel(
        [
            calls(tool_call("calculate", "original", action="add", a=30, b=12)),
            calls(
                tool_call("compact_context", "call-compact"),
                tool_call("run_subagent", "call-sub", agent_name="helper", task="Check status"),
            ),
            answer("All done."),
            calls(tool_call("run_subagent", "call-sub-again", agent_name="helper", task="Double-check")),
            calls(tool_call("read_tool_output", "recall", tool_call_id="original")),
            answer("Recalled."),
        ],
    )
    helper_model = ScriptedModel([answer("Status is green."), answer("Confirmed.")])
    install_model_providers(
        monkeypatch,
        {"default": coder_model, "helper": helper_model, "summary": summary_model()},
    )
    summary_mock = AsyncMock(return_value="delegated mid-turn summary")
    runtime_context = _member_runtime_context(config, runtime_paths, agent_name="coder")
    turn_ctx = replace(
        make_turn_context(
            "coder",
            session_id="session-1",
            room_id="!room:localhost",
            thread_id="thread-1",
            requester_id="@alice:localhost",
        ),
        prompt="Delegate and compact",
        execution_identity=runtime_context.execution_identity,
        supports_native_tool_approval=True,
    )
    original_continue = ai._TurnRunContinuation.events
    continued_runs: list[str] = []

    def spy_continue(
        self: ai._TurnRunContinuation,
        paused: RunRecord,
        decisions: Any,  # noqa: ANN401
    ) -> Any:  # noqa: ANN401
        assert paused.status is RunStatus.paused
        if not continued_runs:
            assert summary_mock.await_count == 0
            assert self.run.compaction_requests == {
                HistoryScope(kind="agent", scope_id="coder"): MidTurnCompactionRequest(tool_call_ids=("call-compact",)),
            }
        continued_runs.append(paused.run_id)
        return original_continue(self, paused, decisions)

    monkeypatch.setattr(ai._TurnRunContinuation, "events", spy_continue)

    with (
        tool_runtime_context(runtime_context),
        patch("mindroom.history.summarizer.generate_compaction_summary", new=summary_mock),
    ):
        result = await ai.ai_response(turn_ctx, runtime_paths, config)

    assert result.text.endswith("All done.")
    assert len(continued_runs) == 1
    assert summary_mock.await_count == 1
    assert len(coder_model.requests) == 3
    assert any(
        is_scope_summary(message) and "delegated mid-turn summary" in str(message.content)
        for message in coder_model.requests[-1].messages
    )
    storage = create_session_storage(
        "coder",
        config,
        runtime_paths,
        execution_identity=runtime_context.execution_identity,
    )
    persisted = storage.load_session("session-1")
    assert persisted is not None
    assert persisted.summary is not None
    assert persisted.summary.text == "delegated mid-turn summary"
    assert not has_queued_force_compaction(storage, "session-1")

    with tool_runtime_context(runtime_context):
        followup = await ai.ai_response(replace(turn_ctx, prompt="Delegate and recall"), runtime_paths, config)
    assert followup.text.endswith("Recalled.")
    assert len(continued_runs) == 2
    [recalled] = [m for m in coder_model.requests[-1].messages if m.tool_call_id == "recall"]
    assert "tool_call_id=original" in recalled.get_content_string()
    assert "42" in recalled.get_content_string()


def test_compact_context_stays_in_loop_and_detached_job_clears_compaction_requests(tmp_path: Path) -> None:
    """compact_context never becomes a background job, and detached job copies clear compaction_requests."""
    config, runtime_paths = _make_config(tmp_path)
    tool = CompactContextTools(
        agent_name="test_agent",
        config=config,
        runtime_paths=runtime_paths,
        execution_identity=_execution_identity(),
    )
    [function] = adapt_toolkit(tool, key="compact_context").functions
    job_tool = JobTool(function=function, toolkit=tool, authority={})
    runtime_context = _member_runtime_context(config, runtime_paths)

    assert approval_can_run_as_job(function, tool) is False
    assert wait_mode(job_tool, depth=0, context=runtime_context) == "native"

    live_requests: dict[HistoryScope, MidTurnCompactionRequest] = {
        _AGENT_SCOPE: MidTurnCompactionRequest("Stay focused"),
    }
    job_call = JobCall(
        tool=job_tool,
        arguments={},
        context=ToolCallContext(
            run_id="run-1",
            session_id="session-1",
            user_id="@user:localhost",
            compaction_requests=live_requests,
        ),
        team=False,
    )
    detached = _detached(job_call)
    assert detached.context.compaction_requests is None
    assert live_requests == {_AGENT_SCOPE: MidTurnCompactionRequest("Stay focused")}


@pytest.mark.asyncio
async def test_compact_context_under_run_context_without_compaction_requests_falls_back_to_next_reply(
    tmp_path: Path,
) -> None:
    """A RunContext with compaction_requests=None (such as CLI approval recovery) uses the durable fallback."""
    config, runtime_paths = _make_config(tmp_path)
    identity = _execution_identity()
    storage = create_session_storage("test_agent", config, runtime_paths, execution_identity=identity)
    seed_session(storage, _session("session-1", runs=[_completed_run("run-1", agent_id="test_agent")]))
    tool = CompactContextTools(
        agent_name="test_agent",
        config=config,
        runtime_paths=runtime_paths,
        execution_identity=identity,
    )
    [function] = adapt_toolkit(tool, key="compact_context").functions
    run = RunContext(
        run_id="recovery-run",
        session=UnstoredSession("session-1"),
        model_name="default",
        compaction_requests=None,
    )

    with tool_runtime_context(_member_runtime_context(config, runtime_paths)):
        result = await run_tool_call(function, {}, run.call_context("call-1"), middleware=())

    assert result.value == COMPACT_CONTEXT_SUCCESS
    assert has_queued_force_compaction(storage, "session-1")


@pytest.mark.asyncio
@pytest.mark.parametrize("same_turn", [True, False], ids=["in-memory", "durable"])
@pytest.mark.parametrize("agent_removed", [False, True], ids=["retained", "removed"])
async def test_compact_context_validates_against_live_config(
    tmp_path: Path,
    *,
    same_turn: bool,
    agent_removed: bool,
) -> None:
    """A reload may supply the missing window, but only a still-configured agent can compact."""
    config, paths = _make_config(tmp_path, context_window=None)
    live, _ = _make_config(tmp_path)
    if agent_removed:
        del live.agents["test_agent"]
    identity = _execution_identity()
    tool = CompactContextTools("test_agent", config, paths, identity)
    [function] = adapt_toolkit(tool, key="compact_context").functions
    requests: dict[HistoryScope, MidTurnCompactionRequest] | None = {} if same_turn else None
    call = ToolCallContext(run_id="run-1", session_id="session-1", user_id=None, compaction_requests=requests)
    runtime = replace(_member_runtime_context(config, paths), config_provider=lambda: live)

    with tool_runtime_context(runtime):
        result = await run_tool_call(function, {"focus": "Keep the result"}, call, middleware=())

    if agent_removed:
        assert (
            result.value == "Error: Compaction is unavailable for this scope because the agent is no longer configured."
        )
        assert not requests
    elif same_turn:
        assert requests == {_AGENT_SCOPE: MidTurnCompactionRequest("Keep the result")}
        assert result.value == "Compaction will run now before the next model request in this scope."
    else:
        assert result.value == COMPACT_CONTEXT_SUCCESS
        storage = create_session_storage("test_agent", live, paths, execution_identity=identity)
        assert has_queued_force_compaction(storage, "session-1")
