"""Driver-level tests for the shared response-turn seam."""

from __future__ import annotations

import asyncio
import json
import threading
from dataclasses import dataclass, field, fields, replace
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any
from unittest.mock import Mock

import pytest
from structlog.testing import capture_logs

from mindroom import constants
from mindroom import response_turn as response_turn_module
from mindroom.ai_runtime import EMPTY_RESPONSE_NOTICE
from mindroom.constants import (
    MATRIX_EVENT_ID_METADATA_KEY,
    MATRIX_RESPONSE_EVENT_ID_METADATA_KEY,
    MATRIX_SEEN_EVENT_IDS_METADATA_KEY,
    TURN_INTENT_RUN_METADATA_KEY,
)
from mindroom.delegation.state import DELEGATION_STATE_KEY, DelegationChild, DelegationPendingTool, DelegationState
from mindroom.helper_usage import get_helper_usage_owner
from mindroom.history import storage as history_storage
from mindroom.history.interrupted_replay import NO_TURN_INPUT, TurnInput, persist_interrupted_replay_snapshot
from mindroom.history.session_context import ScopeSessionContext, load_scrubbed_scope_session
from mindroom.history.turn_recorder import TurnRecorder
from mindroom.history.types import HistoryScope, ScopeSummary
from mindroom.llm.messages import Message, MessageMeta
from mindroom.llm.runs import RunRecord, RunRequirement, RunStatus, TeamRunRecord, ToolExecution
from mindroom.llm.usage import RunMetrics, TokenCounts
from mindroom.participation import ParticipationGate
from mindroom.participation_hook import _external_decision_messages
from mindroom.prompts import BACKGROUND_JOBS_FOLLOW_UP_PROMPT
from mindroom.providers.errors import missing_api_key_error
from mindroom.response_turn import (
    AttemptResolved,
    CompletedAttempt,
    HandledAttempt,
    ResponseTurnContext,
    SkippedAttempt,
    StreamAttemptResolution,
    TurnAdapter,
    TurnContinuationRunState,
    TurnPartialSnapshot,
    TurnResume,
    TurnRunState,
    TurnSinks,
    is_empty_reply,
    replays_as_turn,
    stream_response_turn,
)
from mindroom.session_storage.agent_storage import create_state_storage
from mindroom.session_storage.store import ConversationStore
from mindroom.session_storage.types import ConversationSession
from mindroom.tool_system.events import FailedReply, ToolTraceEntry
from mindroom.turn_origin import TurnIntent
from tests.approval_continuation_helpers import answered_calls
from tests.conftest import make_visible_message, seed_session

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, AsyncIterator, Awaitable, Callable, Mapping, Sequence
    from pathlib import Path

    from mindroom.history.interrupted_replay import InterruptedReplaySnapshot


@dataclass
class _FakeTurnRecorder(TurnRecorder):
    """The real turn record, also logging each terminal record the driver writes into it."""

    completed_calls: list[dict[str, Any]] = field(default_factory=list)
    interrupted_calls: list[dict[str, Any]] = field(default_factory=list)

    def record_completed(
        self,
        *,
        run_id: str | None,
        run_metadata: Mapping[str, Any] | None,
        assistant_text: str,
        completed_tools: Sequence[ToolTraceEntry],
    ) -> None:
        self.completed_calls.append(
            {
                "run_metadata": run_metadata,
                "assistant_text": assistant_text,
                "completed_tools": list(completed_tools),
            },
        )
        super().record_completed(
            run_id=run_id,
            run_metadata=run_metadata,
            assistant_text=assistant_text,
            completed_tools=completed_tools,
        )

    def record_interrupted(
        self,
        *,
        run_id: str | None,
        run_metadata: Mapping[str, Any] | None,
        assistant_text: str,
        completed_tools: Sequence[ToolTraceEntry],
        interrupted_tools: Sequence[ToolTraceEntry],
        original_status: RunStatus,
        turn_input: TurnInput = NO_TURN_INPUT,
    ) -> None:
        self.interrupted_calls.append(
            {
                "run_metadata": run_metadata,
                "assistant_text": assistant_text,
                "completed_tools": list(completed_tools),
                "interrupted_tools": list(interrupted_tools),
            },
        )
        super().record_interrupted(
            run_id=run_id,
            run_metadata=run_metadata,
            assistant_text=assistant_text,
            completed_tools=completed_tools,
            interrupted_tools=interrupted_tools,
            original_status=original_status,
            turn_input=turn_input,
        )


@pytest.fixture(autouse=True)
def persisted(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, InterruptedReplaySnapshot]]:
    """Capture each interrupted record the driver stores into its turn's scope, with the run id it stores it under."""
    snapshots: list[tuple[str, InterruptedReplaySnapshot]] = []

    def _persist(*, run_id: str, snapshot: InterruptedReplaySnapshot, **_kwargs: object) -> None:
        snapshots.append((run_id, snapshot))

    monkeypatch.setattr(response_turn_module, "persist_interrupted_replay_snapshot", _persist)
    return snapshots


def _trace(tool_name: str) -> ToolTraceEntry:
    return ToolTraceEntry(type="tool_call_completed", tool_name=tool_name)


def _model_switch_execution(when: str) -> ToolExecution:
    return ToolExecution(
        tool_call_id="call-switch-model",
        tool_name="thread_model",
        tool_args={"action": "switch", "model_name": "large", "when": when},
        result=json.dumps(
            {
                "action": "switch",
                "model": "large",
                "status": "ok",
                "tool": "thread_model",
                "when": when,
            },
        ),
        stop_after_call=True,
    )


def _ctx(**overrides: object) -> ResponseTurnContext:
    values: dict[str, Any] = {
        "entity_label": "helper",
        "session_id": "session-1",
        "run_id": "run-1",
        "correlation_id": "corr-1",
        "reply_to_event_id": "$reply",
        "room_id": "!room",
        "thread_id": "$thread",
        "requester_id": "@user:hs",
        "matrix_run_metadata": {"correlation_id": "corr-1"},
    }
    values.update(overrides)
    return ResponseTurnContext(**values)


def _continuation(prompt: str = "hello") -> TurnContinuationRunState:
    return TurnContinuationRunState.initial(
        prompt=prompt,
        model_prompt=None,
        current_timestamp_ms=None,
        current_prompt_is_structured=False,
        current_event_id=None,
        run_id="run-1",
        continuation_model_prompt_tail="",
    )


# The reply a failed attempt hands the driver, which the driver yields as the turn's last chunk.
_FRIENDLY_ERROR = FailedReply("friendly error", RuntimeError("friendly error"))

type _RunAttempt = Callable[[TurnRunState, TurnContinuationRunState], AsyncGenerator[str | AttemptResolved]]


@dataclass(frozen=True)
class _FixedAttempt:
    """A running attempt whose partial output is fixed."""

    snapshot: TurnPartialSnapshot = field(default_factory=TurnPartialSnapshot)

    def partial_snapshot(self) -> TurnPartialSnapshot:
        return self.snapshot


def _scope() -> ScopeSessionContext:
    """Return the scope the fake adapter loads by default."""
    return ScopeSessionContext(
        scope=HistoryScope(kind="agent", scope_id="general"),
        storage=Mock(spec=ConversationStore),
        session=None,
        session_id="session-1",
        storage_factory=lambda: Mock(spec=ConversationStore),
    )


def test_short_cache_writes_require_an_automation_only_scope() -> None:
    """Unknown or human history is enough to keep the configured TTL; delegated runs never opt in."""
    scope = _scope()
    session = ConversationSession(session_id=scope.session_id, kind="agent", owner_id="general")
    scope = replace(scope, session=session)
    root = make_visible_message(event_id="$fire")
    scheduled = _ctx(
        turn_intent=TurnIntent.SCHEDULED_FIRE,
        thread_id="$fire",
        reply_to_event_id="$fire",
        thread_history=(),
    )
    follow_up = replace(scheduled, turn_intent=TurnIntent.JOB_FOLLOW_UP)
    assert scheduled.prompt_cache_ttl(scope) == "5m"
    assert replace(scheduled, thread_history=(root,)).prompt_cache_ttl(scope) == "5m"
    assert (
        replace(scheduled, thread_history=(make_visible_message(body="Human history"), root)).prompt_cache_ttl(scope)
        is None
    )
    assert replace(scheduled, thread_history=None).prompt_cache_ttl(scope) is None
    assert replace(scheduled, thread_id="$older-thread").prompt_cache_ttl(scope) is None
    assert replace(scheduled, thread_id=None).prompt_cache_ttl(scope) is None
    assert follow_up.prompt_cache_ttl(scope) is None

    for intent in (
        TurnIntent.SCHEDULED_FIRE,
        TurnIntent.EXTERNAL_TRIGGER,
        TurnIntent.HOOK_DISPATCH,
        TurnIntent.JOB_FOLLOW_UP,
    ):
        session.runs.append(
            RunRecord(
                run_id=intent.value,
                agent_id="general",
                status=RunStatus.completed,
                metadata={TURN_INTENT_RUN_METADATA_KEY: intent.value},
            ),
        )
        assert replace(scheduled, turn_intent=intent).prompt_cache_ttl(scope) == "5m"

    summary = ScopeSummary(text="Earlier work of unknown origin.", updated_at=datetime.now(UTC))
    compacted = replace(scope, session=replace(session, summary=summary))
    assert scheduled.prompt_cache_ttl(compacted) is None
    assert replace(scheduled, delegation_depth=1).prompt_cache_ttl(scope) is None
    assert replace(scheduled, turn_intent=TurnIntent.USER_MESSAGE).prompt_cache_ttl(scope) is None
    untrusted = replace(session.runs[0], run_id="untrusted", status=RunStatus.error, metadata=None)
    session.runs.append(untrusted)
    assert follow_up.prompt_cache_ttl(scope) == "5m"
    session.runs[-1] = replace(untrusted, status=RunStatus.completed)
    assert scheduled.prompt_cache_ttl(scope) is None
    session.runs[-1] = replace(
        untrusted,
        status=RunStatus.completed,
        metadata={TURN_INTENT_RUN_METADATA_KEY: TurnIntent.USER_MESSAGE.value},
    )
    assert follow_up.prompt_cache_ttl(scope) is None


def test_paused_attempt_from_team_requirement_keeps_invoking_member_identity() -> None:
    """Dropping the member requirement would evaluate and resume a team call under the wrong agent."""
    tool = ToolExecution(
        tool_call_id="call-member",
        tool_name="dangerous",
        tool_args={"value": 1},
        requires_confirmation=True,
    )
    member = RunRecord(
        run_id="member-run",
        agent_id="member-id",
        agent_display_name="researcher",
        status=RunStatus.paused,
        tools=[tool],
    )
    response = TeamRunRecord(
        run_id="team-run",
        session_id="team-session",
        status=RunStatus.paused,
        tools=[],
        member_responses=[member],
        team_id=None,
    )
    requirement = RunRequirement(
        tool,
        member_agent_id="member-id",
        member_display_name="researcher",
        member_run_id="member-run",
    )

    paused = response_turn_module.paused_attempt_from_response(
        response,
        toolkit_owners={},
    )

    assert paused is not None
    assert (paused.session_id, paused.run_id) == ("team-session", "team-run")
    assert paused.tools == (tool,)
    assert paused.requirements == (requirement,)
    assert paused.requirements[0].member_display_name == "researcher"


def test_a_paused_run_without_a_session_fails_instead_of_losing_its_pause() -> None:
    """The pause is resumed from the session its record names, so a record that names none cannot pause a reply."""
    tool = ToolExecution(tool_call_id="call", tool_name="dangerous", requires_confirmation=True)
    record = RunRecord(run_id="run-1", status=RunStatus.paused, tools=[tool])

    with pytest.raises(RuntimeError, match="names no session"):
        response_turn_module.paused_attempt_from_response(record, toolkit_owners={})


@pytest.mark.parametrize(
    ("recorded", "owners"),
    [("files", {("worker", "write"): "files"}), (None, {})],
)
def test_a_paused_child_s_toolkit_owners_are_the_toolkits_its_sources_recorded(
    recorded: str | None,
    owners: dict[tuple[str, str], str],
) -> None:
    """A source that recorded no toolkit leaves its call unowned, so the owner map never holds a missing owner."""
    tool = ToolExecution(tool_call_id="child-card", tool_name="write", tool_args={}, requires_confirmation=True)
    child = DelegationChild(
        delegation_id="delegation",
        parent_tool_call_id="parent-call",
        caller_agent_name="leader",
        child_agent_name="worker",
        task="write it",
        session_id="child-session",
        run_id="child-run",
        model_name="default",
        requested_model_name="default",
        depth=1,
        execution_identity={},
        subagent_id="delegation",
        agent_mode="standard",
        persona=None,
    )
    state = DelegationState(
        pending_tools=[tool.to_dict()],
        pending_tool_sources={"child-card": DelegationPendingTool(child, "child-call", toolkit_name=recorded)},
        pending_child_id="delegation",
    )
    response = RunRecord(
        run_id="parent-run",
        session_id="parent-session",
        status=RunStatus.paused,
        metadata={DELEGATION_STATE_KEY: state.to_dict()},
    )

    paused = response_turn_module.paused_attempt_from_response(
        response,
        toolkit_owners={},
    )

    assert paused is not None
    assert (paused.session_id, paused.run_id) == ("parent-session", "parent-run")
    assert paused.toolkit_owners == owners


@pytest.mark.parametrize(
    ("reason", "note"),
    [("Alice declined it.", "Alice declined it."), (None, "Not approved by requester")],
)
def test_a_denial_is_recorded_with_the_reason_given_or_the_default_note(reason: str | None, note: str) -> None:
    """The model is told the requester's reason, or that the call was not approved when there is none."""
    requirement = RunRequirement(ToolExecution(tool_call_id="call", tool_name="dangerous", requires_confirmation=True))

    [decided] = response_turn_module.apply_exact_approval_decisions(
        [requirement],
        answered_calls(["call"], approved=False, reason=reason),
    )

    assert decided.tool_execution.confirmation_note == note


@pytest.mark.parametrize("decided_ids", [["first"], ["first", "second", "unasked"], ["first", "first-again"]])
def test_decided_calls_that_do_not_name_exactly_the_waiting_calls_decide_nothing(decided_ids: list[str]) -> None:
    """A decision for a call nobody waits for, or none for one that waits, is refused before any call is decided."""
    requirements = [
        RunRequirement(ToolExecution(tool_call_id=call_id, tool_name="dangerous", requires_confirmation=True))
        for call_id in ("first", "second")
    ]

    with pytest.raises(RuntimeError, match="no longer match the approval continuation"):
        response_turn_module.apply_exact_approval_decisions(requirements, answered_calls(decided_ids, approved=True))

    assert [requirement.confirmation for requirement in requirements] == [None, None]


def test_paused_attempt_rejects_duplicate_requirement_call_ids() -> None:
    """One approval decision must never authorize two requirements sharing an ID."""
    requirements = [
        RunRequirement(ToolExecution(tool_call_id="duplicate-call", tool_name=tool_name, requires_confirmation=True))
        for tool_name in ("first", "second")
    ]

    paused_record = RunRecord(
        run_id="run-1",
        session_id="session-1",
        status=RunStatus.paused,
        tools=[requirement.tool_execution for requirement in requirements],
    )

    with pytest.raises(RuntimeError, match="duplicate tool-call IDs"):
        response_turn_module.paused_attempt_from_response(
            paused_record,
            toolkit_owners={},
        )


@pytest.mark.asyncio
async def test_streaming_paused_attempt_escapes_without_recording_terminal_interruption(
    persisted: list[tuple[str, InterruptedReplaySnapshot]],
) -> None:
    """Streaming must release the response lifecycle at the same persisted pause boundary."""
    recorder = _FakeTurnRecorder()
    tool = ToolExecution(
        tool_call_id="call-stream",
        tool_name="dangerous",
        tool_args={"value": 1},
        requires_confirmation=True,
    )
    paused = response_turn_module.PausedAttempt(
        session_id="session-1",
        run_id="run-stream",
        requirements=(RunRequirement(tool),),
        toolkit_owners={("general", "dangerous"): "test_toolkit"},
    )

    async def paused_attempt(
        _run: TurnRunState,
        _continuation_state: TurnContinuationRunState,
    ) -> AsyncGenerator[str | AttemptResolved]:
        yield AttemptResolved(paused)

    with pytest.raises(response_turn_module.ResponsePausedForApproval) as raised:
        await _collect_turn(paused_attempt, sinks=TurnSinks(turn_recorder=recorder))

    assert raised.value.paused.run_id == "run-stream"
    assert recorder.outcome == "suspended"
    # The paused run owns the turn; no interrupted record overwrites it.
    assert persisted == []


def _streaming_adapter(
    run_attempt: _RunAttempt,
    *,
    load_scope: Callable[[], ScopeSessionContext] | None = None,
    unexpected_error_text: Callable[[Exception], str] = lambda error: f"failed: {error}",
) -> TurnAdapter[str]:
    return TurnAdapter[str](
        load_scope=load_scope or _scope,
        run_attempt=run_attempt,
        make_text_chunk=lambda text: f"notice:{text}",
        user_message="hello",
        unexpected_error_text=unexpected_error_text,
    )


async def _collect(stream: AsyncIterator[str | FailedReply]) -> list[str | FailedReply]:
    return [chunk async for chunk in stream]


async def _collect_turn(
    attempt: _RunAttempt,
    *,
    ctx: ResponseTurnContext | None = None,
    sinks: TurnSinks | None = None,
    continuation: TurnContinuationRunState | None = None,
    resume: TurnResume | None = None,
    runtime_paths: constants.RuntimePaths | None = None,
    **adapter_options: object,
) -> list[str | FailedReply]:
    """Run one turn of ``attempt`` to its end and return what it streamed; unset inputs are the usual test ones."""
    return await _collect(
        stream_response_turn(
            ctx or _ctx(),
            _streaming_adapter(attempt, **adapter_options),
            sinks or TurnSinks(),
            continuation=continuation or _continuation(),
            resume=resume,
            runtime_paths=runtime_paths,
        ),
    )


def _run_turn(attempt: _RunAttempt, **options: object) -> list[str | FailedReply]:
    """Run ``_collect_turn`` on its own event loop."""
    return asyncio.run(_collect_turn(attempt, **options))


def _streamed(
    attempt: Callable[[TurnRunState, TurnContinuationRunState], Awaitable[StreamAttemptResolution]],
) -> _RunAttempt:
    """Run ``attempt`` as an attempt that streams nothing before it resolves."""

    async def _stream(
        run: TurnRunState,
        continuation: TurnContinuationRunState,
    ) -> AsyncGenerator[str | AttemptResolved]:
        yield AttemptResolved(await attempt(run, continuation))

    return _stream


@pytest.mark.asyncio
@pytest.mark.parametrize("finish", ["exhaust", "close"])
async def test_helper_usage_owner_stays_inside_attempt_across_task_handoff(finish: str) -> None:
    """The caller's owner must follow each attempt pull and close without leaking at public yields."""
    storage = Mock(spec=ConversationStore)
    scope = ScopeSessionContext(
        scope=HistoryScope(kind="agent", scope_id="general"),
        storage=storage,
        session=None,
        session_id="session-1",
        storage_factory=lambda: storage,
    )
    observed_phases: list[str] = []

    def observe_owner(phase: str) -> None:
        owner = get_helper_usage_owner()
        assert owner is not None
        assert owner.session_id == "session-1"
        assert owner.storage_factory is scope.storage_factory
        observed_phases.append(phase)

    async def streamed_attempt(
        _run: TurnRunState,
        _continuation_state: TurnContinuationRunState,
    ) -> AsyncGenerator[str | AttemptResolved]:
        try:
            observe_owner("first")
            yield "first"
            observe_owner("second")
            yield AttemptResolved(CompletedAttempt(replayable_text="first", has_visible_content=True))
        finally:
            observe_owner("close")

    assert get_helper_usage_owner() is None
    stream = stream_response_turn(
        _ctx(),
        _streaming_adapter(streamed_attempt, load_scope=lambda: scope),
        TurnSinks(),
        continuation=_continuation(),
    )
    try:
        assert await anext(stream) == "first"
        assert get_helper_usage_owner() is None

        async def finish_in_child() -> None:
            if finish == "close":
                await stream.aclose()
            else:
                assert await _collect(stream) == []
            assert get_helper_usage_owner() is None

        await asyncio.create_task(finish_in_child())
    finally:
        await stream.aclose()
    assert observed_phases == (["first", "close"] if finish == "close" else ["first", "second", "close"])
    assert get_helper_usage_owner() is None


@pytest.mark.asyncio
async def test_scope_session_loads_off_event_loop() -> None:
    """A slow synchronous session load must not stall every response."""
    event_loop_thread = threading.get_ident()
    load_threads: list[int] = []

    def _load_scope() -> ScopeSessionContext:
        load_threads.append(threading.get_ident())
        return _scope()

    async def _attempt(
        _run: TurnRunState,
        _continuation_state: TurnContinuationRunState,
    ) -> AsyncGenerator[str | AttemptResolved]:
        yield AttemptResolved(CompletedAttempt(replayable_text="done", has_visible_content=True))

    assert await _collect_turn(_attempt, load_scope=_load_scope) == []
    assert len(load_threads) == 1
    assert load_threads[0] != event_loop_thread


@pytest.mark.asyncio
async def test_stopping_a_wake_during_scope_load_keeps_its_runtime_provenance(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Stop waits for the scope load and stores the wake as a runtime event even without an attempt."""
    monkeypatch.setattr(
        response_turn_module,
        "persist_interrupted_replay_snapshot",
        persist_interrupted_replay_snapshot,
    )
    scope = HistoryScope(kind="agent", scope_id="helper")
    storage = create_state_storage("helper", tmp_path, scope)
    enter_started = threading.Event()
    allow_enter = threading.Event()
    loaded = threading.Event()

    def _load_scope() -> ScopeSessionContext:
        enter_started.set()
        if not allow_enter.wait(timeout=5):
            pytest.fail("scope load was never released")
        loaded.set()
        return ScopeSessionContext(
            scope=scope,
            storage=storage,
            session=None,
            session_id="session-1",
            storage_factory=lambda: storage,
        )

    async def _unexpected_attempt(
        _run: TurnRunState,
        _continuation_state: TurnContinuationRunState,
    ) -> CompletedAttempt:
        pytest.fail("a cancelled scope load must not start an attempt")

    ctx = _ctx(prompt=BACKGROUND_JOBS_FOLLOW_UP_PROMPT, prompt_meta=MessageMeta(runtime_event="wake"))
    adapter = _streaming_adapter(_streamed(_unexpected_attempt), load_scope=_load_scope)
    turn_task = asyncio.create_task(
        _collect(
            stream_response_turn(
                ctx,
                replace(adapter, user_message=ctx.prompt),
                TurnSinks(stopped_by_user=lambda: True),
                continuation=_continuation(ctx.prompt),
            ),
        ),
    )
    assert await asyncio.to_thread(enter_started.wait, 1)
    turn_task.cancel()
    allow_enter.set()
    with pytest.raises(asyncio.CancelledError):
        await turn_task

    assert loaded.is_set()
    record = storage.get_run("run-1")
    assert record is not None
    wake, interruption = record.messages
    assert wake.role == "user"
    assert wake.content == BACKGROUND_JOBS_FOLLOW_UP_PROMPT
    assert wake.meta.runtime_event == "wake"
    assert interruption.role == "assistant"
    assert interruption.content == "(turn stopped before completion)"
    assert _external_decision_messages(record.messages) == _external_decision_messages([interruption])


def _history_run(run_id: str, *, team: bool, event_id: str, seen: list[str]) -> RunRecord | TeamRunRecord:
    metadata: dict[str, Any] = {
        MATRIX_EVENT_ID_METADATA_KEY: event_id,
        MATRIX_SEEN_EVENT_IDS_METADATA_KEY: seen,
        MATRIX_RESPONSE_EVENT_ID_METADATA_KEY: f"{event_id}-reply",
    }
    if team:
        return TeamRunRecord(
            run_id=run_id,
            team_id="crew",
            session_id="session-1",
            status=RunStatus.completed,
            metadata=metadata,
        )
    return RunRecord(
        run_id=run_id,
        agent_id="crew",
        session_id="session-1",
        status=RunStatus.completed,
        metadata=metadata,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("redacted_event_id", ["$older", "$newer-reply"])
@pytest.mark.parametrize("team", [False, True])
async def test_turn_removes_history_derived_from_a_redacted_event_no_turn_owns(
    tmp_path: Path,
    redacted_event_id: str,
    team: bool,
) -> None:
    """A message a newer one superseded never gets a turn, yet the newer turn's run read it as context.

    Redacting it, or the reply that read it, must remove that run and everything after it
    before the history is used again, while the history before it stays.
    """
    storage = create_state_storage("crew", tmp_path, HistoryScope(kind="team" if team else "agent", scope_id="crew"))
    runs = [
        _history_run("earlier", team=team, event_id="$earlier", seen=["$earlier"]),
        _history_run("newer", team=team, event_id="$newer", seen=["$older", "$newer"]),
        _history_run("later", team=team, event_id="$later", seen=["$later"]),
    ]
    seed_session(
        storage,
        ConversationSession(session_id="session-1", kind="team" if team else "agent", owner_id="crew", runs=runs),
    )

    def _stored_session() -> ConversationSession | None:
        return storage.load_session("session-1")

    lookups: list[tuple[str, ...]] = []

    async def _redacted_history_events(event_ids: tuple[str, ...]) -> dict[str, str | None]:
        lookups.append(event_ids)
        return dict.fromkeys(set(event_ids) & {redacted_event_id})

    def _load_scope() -> ScopeSessionContext:
        return ScopeSessionContext(
            scope=HistoryScope(kind="team" if team else "agent", scope_id="crew"),
            storage=storage,
            session=_stored_session(),
            session_id="session-1",
            storage_factory=lambda: storage,
        )

    attempt_history: list[list[str | None]] = []

    async def _record_history(run: TurnRunState, _continuation_state: TurnContinuationRunState) -> CompletedAttempt:
        assert run.scope_context is not None
        assert run.scope_context.session is not None
        attempt_history.append([history_run.run_id for history_run in run.scope_context.session.runs or []])
        return CompletedAttempt(response_text="done", replayable_text="done", has_visible_content=True)

    ctx = _ctx(redacted_history_events=_redacted_history_events)
    for _turn in range(2):
        await _collect_turn(_streamed(_record_history), ctx=ctx, load_scope=_load_scope)

    assert redacted_event_id in lookups[0]
    # Nothing that derived from the redacted event is left for the next turn to find.
    assert redacted_event_id not in lookups[1]
    assert attempt_history == [["earlier"], ["earlier"]]
    stored = _stored_session()
    assert stored is not None
    assert [history_run.run_id for history_run in stored.runs or []] == ["earlier"]


@pytest.mark.asyncio
async def test_history_cleanup_repeats_until_a_pass_removes_nothing_new(monkeypatch: pytest.MonkeyPatch) -> None:
    """A rollback can restore older runs that read another redacted event; the same response removes those too."""
    histories = iter([{"$x", "$kept"}, {"$z", "$kept"}, {"$z", "$kept"}])
    removed: list[str] = []

    def read_history(*_args: object) -> set[str]:
        return next(histories)

    def remove(*_args: object, event_id: str, legacy_source_event_id: str | None, **_kwargs: object) -> bool:
        assert legacy_source_event_id is None
        removed.append(event_id)
        return True

    async def redacted_history_events(event_ids: tuple[str, ...]) -> dict[str, str | None]:
        return dict.fromkeys(set(event_ids) & {"$x", "$z"})

    monkeypatch.setattr(history_storage, "_read_scope_history_event_ids", read_history)
    monkeypatch.setattr(history_storage, "_remove_redacted_event_from_history", remove)
    scope_context = ScopeSessionContext(
        scope=HistoryScope(kind="agent", scope_id="general"),
        storage=Mock(spec=ConversationStore),
        session=ConversationSession(session_id="session-1", kind="agent", owner_id="general"),
        session_id="session-1",
        storage_factory=lambda: Mock(spec=ConversationStore),
    )

    await load_scrubbed_scope_session(lambda: scope_context, redacted_history_events)

    # The third pass still sees "$z" but has nothing new to remove, so it stops.
    assert removed == ["$x", "$z"]


def test_completion_records_and_updates_collector() -> None:
    """A completed attempt records the turn and publishes run metadata once."""
    recorder = _FakeTurnRecorder()
    collector: dict[str, Any] = {}
    trace = _trace("search")

    async def _attempt(run: TurnRunState, _c: TurnContinuationRunState) -> CompletedAttempt:
        run.run_metadata = {"room_id": "!room"}
        return CompletedAttempt(
            response_text="visible",
            replayable_text="replayable",
            has_visible_content=True,
            completed_tools=(trace,),
            build_run_metadata=lambda: {"io.mindroom.ai_run": {"usage": 1}},
        )

    chunks = _run_turn(_streamed(_attempt), sinks=TurnSinks(turn_recorder=recorder, run_metadata_collector=collector))

    assert chunks == ["notice:visible"]
    assert collector == {"io.mindroom.ai_run": {"usage": 1}}
    assert recorder.completed_calls == [
        {
            "run_metadata": {"room_id": "!room"},
            "assistant_text": "replayable",
            "completed_tools": [trace],
        },
    ]


@pytest.mark.parametrize(
    ("presentation", "allow_no_report_response", "expected_chunks"),
    [
        # A quiet turn reports nothing: an empty final text, which replaces any document a team showed.
        pytest.param("Tool: matrix alert sent", True, ["notice:"], id="silent-agent"),
        pytest.param("Team Response: no team prose", True, ["notice:"], id="silent-team"),
        pytest.param(
            "Tool: matrix alert sent",
            False,
            ["notice:Tool: matrix alert sent"],
            id="ordinary-agent",
        ),
        pytest.param(
            "Team Response: no team prose",
            False,
            ["notice:Team Response: no team prose"],
            id="ordinary-team",
        ),
    ],
)
def test_tool_only_agent_and_team_presentations_respect_quiet_delivery(
    presentation: str,
    allow_no_report_response: bool,
    expected_chunks: list[str],
) -> None:
    """Tool presentation is not semantic prose, while tool effects and records survive."""
    recorder = _FakeTurnRecorder()
    collector: dict[str, Any] = {}
    independent_alerts: list[str] = []
    trace = _trace("matrix_alert")
    tool = ToolExecution(
        tool_call_id="call-alert",
        tool_name="matrix_alert",
        tool_args={"message": "check completed"},
        result="sent",
    )

    async def _attempt(run: TurnRunState, _c: TurnContinuationRunState) -> CompletedAttempt:
        independent_alerts.append("$alert")
        run.run_metadata = {"tool_count": 1}
        return CompletedAttempt(
            response_text=presentation,
            replayable_text="",
            has_visible_content=False,
            tool_executions=(tool,),
            completed_tools=(trace,),
            build_run_metadata=lambda: {"ai_run": {"tools": 1}},
        )

    chunks = _run_turn(
        _streamed(_attempt),
        ctx=_ctx(allow_no_report_response=allow_no_report_response),
        sinks=TurnSinks(turn_recorder=recorder, run_metadata_collector=collector),
    )

    assert chunks == expected_chunks
    assert independent_alerts == ["$alert"]
    assert collector == {"ai_run": {"tools": 1}}
    assert recorder.completed_calls == [
        {
            "run_metadata": {"tool_count": 1},
            "assistant_text": "",
            "completed_tools": [trace],
        },
    ]


@pytest.mark.parametrize(("allow_no_report_response", "ending"), [(True, ["notice:"]), (False, [])])
def test_a_quiet_turn_without_an_answer_ends_with_an_empty_final_text(
    allow_no_report_response: bool,
    ending: list[str],
) -> None:
    """A quiet turn whose shown output is no answer ends with an empty final text, which a team's chunks give way to."""

    async def _attempt(_run: TurnRunState, _c: TurnContinuationRunState) -> AsyncGenerator[str | AttemptResolved]:
        yield "tool document"
        yield AttemptResolved(CompletedAttempt(completed_tools=(_trace("touch"),)))

    chunks = _run_turn(_attempt, ctx=_ctx(allow_no_report_response=allow_no_report_response))

    assert chunks == ["tool document", *ending]


def test_completion_skips_collector_without_run_metadata() -> None:
    """No collector update happens when the attempt resolved without metadata."""
    collector: dict[str, Any] = {}

    async def _attempt(_run: TurnRunState, _c: TurnContinuationRunState) -> CompletedAttempt:
        return CompletedAttempt(response_text="done", replayable_text="done", has_visible_content=True)

    chunks = _run_turn(_streamed(_attempt), sinks=TurnSinks(turn_recorder=None, run_metadata_collector=collector))

    assert chunks == ["notice:done"]
    assert collector == {}


def test_handled_attempt_preserves_seeded_turn_metadata() -> None:
    """A pre-prepare failure records the Matrix source metadata the turn started with."""
    seeded_metadata = {"matrix_source_event_ids": ["$source"], "matrix_seen_event_ids": ["$source"]}
    recorder = _FakeTurnRecorder()

    async def _attempt(
        _run: TurnRunState,
        _c: TurnContinuationRunState,
    ) -> AsyncGenerator[str | AttemptResolved]:
        yield AttemptResolved(HandledAttempt(_FRIENDLY_ERROR))

    chunks = _run_turn(_attempt, ctx=_ctx(matrix_run_metadata=seeded_metadata), sinks=TurnSinks(turn_recorder=recorder))

    assert chunks == [_FRIENDLY_ERROR]
    assert recorder.interrupted_calls[-1]["run_metadata"] == {
        "matrix_source_event_ids": ["$source"],
        "matrix_seen_event_ids": ["$reply", "$source"],
        "room_id": "!room",
        "thread_id": "$thread",
        "reply_to_event_id": "$reply",
        "requester_id": "@user:hs",
        "correlation_id": "corr-1",
        "matrix_event_id": "$reply",
    }


def test_handled_attempt_persists_its_interrupted_record(
    persisted: list[tuple[str, InterruptedReplaySnapshot]],
) -> None:
    """A handled error stores one interrupted record of the attempt's partial output, with no caller recorder."""

    async def _attempt(
        run: TurnRunState,
        _c: TurnContinuationRunState,
    ) -> AsyncGenerator[str | AttemptResolved]:
        run.run_metadata = {"room_id": "!room"}
        run.attempt = _FixedAttempt(
            TurnPartialSnapshot(
                assistant_text="partial",
                completed_tools=(_trace("search"),),
                interrupted_tools=(_trace("browse"),),
                attempt_run_id="run-live",
            ),
        )
        yield AttemptResolved(HandledAttempt(_FRIENDLY_ERROR))

    chunks = _run_turn(_attempt)

    assert chunks == [_FRIENDLY_ERROR]
    [(run_id, snapshot)] = persisted
    assert run_id == "run-live"
    assert snapshot.partial_text == "partial"
    assert snapshot.completed_tools == (_trace("search"),)
    assert snapshot.interrupted_tools == (_trace("browse"),)
    assert snapshot.run_metadata == {"room_id": "!room"}
    assert snapshot.original_status is RunStatus.error


def test_external_cancel_before_prepare_builds_fallback_metadata(
    persisted: list[tuple[str, InterruptedReplaySnapshot]],
) -> None:
    """An external cancel before prepare persists a replay with rebuilt run metadata."""

    async def _attempt(_run: TurnRunState, _c: TurnContinuationRunState) -> CompletedAttempt:
        raise asyncio.CancelledError

    with pytest.raises(asyncio.CancelledError):
        _run_turn(_streamed(_attempt))

    [(run_id, snapshot)] = persisted
    assert run_id == "run-1"
    assert snapshot.partial_text == ""
    run_metadata = snapshot.run_metadata
    assert run_metadata is not None
    assert run_metadata["room_id"] == "!room"
    assert run_metadata["correlation_id"] == "corr-1"
    assert run_metadata["reply_to_event_id"] == "$reply"


def test_a_cancel_after_the_turn_completed_keeps_its_completed_record(
    persisted: list[tuple[str, InterruptedReplaySnapshot]],
) -> None:
    """A stop that lands while a completed turn finishes its attempt leaves the turn's completed record as it is."""
    recorder = _FakeTurnRecorder()

    async def _attempt(_run: TurnRunState, _c: TurnContinuationRunState) -> AsyncGenerator[str | AttemptResolved]:
        yield AttemptResolved(CompletedAttempt(replayable_text="done", has_visible_content=True))

    def _cancel_once_completed(_resolution: CompletedAttempt) -> None:
        raise asyncio.CancelledError

    with pytest.raises(asyncio.CancelledError):
        _run_turn(_attempt, sinks=TurnSinks(turn_recorder=recorder, on_completed=_cancel_once_completed))

    assert recorder.outcome == "completed"
    assert recorder.interrupted_calls == []
    assert persisted == []


def test_external_cancel_skips_persist_after_handled_attempt_persisted(
    persisted: list[tuple[str, InterruptedReplaySnapshot]],
) -> None:
    """A cancel after a handled error persisted its replay does not persist a second one."""

    async def _attempt(
        run: TurnRunState,
        _c: TurnContinuationRunState,
    ) -> AsyncGenerator[str | AttemptResolved]:
        run.run_metadata = {"room_id": "!room"}
        yield AttemptResolved(HandledAttempt(_FRIENDLY_ERROR))

    def _cancel_once_failed(_failure: HandledAttempt) -> None:
        raise asyncio.CancelledError

    with pytest.raises(asyncio.CancelledError):
        _run_turn(_attempt, sinks=TurnSinks(on_failed=_cancel_once_failed))

    assert len(persisted) == 1


@pytest.mark.asyncio
async def test_interrupted_record_is_stored_off_the_event_loop(monkeypatch: pytest.MonkeyPatch) -> None:
    """Storing a stopped turn's record is blocking storage work, so it runs through the thread offload boundary."""
    in_worker = False
    stored_in_worker: list[bool] = []
    original_to_thread = asyncio.to_thread

    async def fake_to_thread(function: Callable[..., object], *args: object, **kwargs: object) -> object:
        nonlocal in_worker
        if function is not response_turn_module._persist_interrupted:
            return await original_to_thread(function, *args, **kwargs)
        in_worker = True
        try:
            return function(*args, **kwargs)
        finally:
            in_worker = False

    def _persist(**_kwargs: object) -> None:
        stored_in_worker.append(in_worker)

    async def _attempt(_run: TurnRunState, _c: TurnContinuationRunState) -> CompletedAttempt:
        raise asyncio.CancelledError

    monkeypatch.setattr(response_turn_module.asyncio, "to_thread", fake_to_thread)
    monkeypatch.setattr(response_turn_module, "persist_interrupted_replay_snapshot", _persist)
    with pytest.raises(asyncio.CancelledError):
        await _collect_turn(_streamed(_attempt))

    assert stored_in_worker == [True]


@pytest.mark.asyncio
async def test_a_second_cancel_waits_for_the_interrupted_record_store(monkeypatch: pytest.MonkeyPatch) -> None:
    """A cancellation that lands while the stopped turn's record is stored ends the turn only once the record is stored.

    The reply settles and the conversation's next turn reads history once the turn ends.
    """
    store_started = threading.Event()
    release_store = threading.Event()
    stored: list[str] = []

    def _persist(*, run_id: str, **_kwargs: object) -> None:
        store_started.set()
        assert release_store.wait(timeout=5)
        stored.append(run_id)

    async def _attempt(_run: TurnRunState, _c: TurnContinuationRunState) -> CompletedAttempt:
        raise asyncio.CancelledError

    monkeypatch.setattr(response_turn_module, "persist_interrupted_replay_snapshot", _persist)
    turn = asyncio.create_task(
        _collect(
            stream_response_turn(
                _ctx(),
                _streaming_adapter(_streamed(_attempt)),
                TurnSinks(),
                continuation=_continuation(),
            ),
        ),
    )
    assert await asyncio.to_thread(store_started.wait, 5)
    turn.cancel()
    done, _pending = await asyncio.wait({turn}, timeout=0.2)
    assert not done
    release_store.set()
    with pytest.raises(asyncio.CancelledError):
        await turn

    assert stored == ["run-1"]


@pytest.mark.parametrize("wake_folded", [False, True])
def test_continuation_advances_and_resets_turn_state(wake_folded: bool) -> None:
    """A model-switch attempt is dropped, and the turn reruns with the continuation prompt."""
    recorder = _FakeTurnRecorder()
    prompts: list[str] = []
    live_at_start: list[object] = []
    prior_tools_at_start: list[tuple[ToolTraceEntry, ...]] = []
    first_trace = _trace("thread_model")

    async def _attempt(
        run: TurnRunState,
        continuation: TurnContinuationRunState,
    ) -> CompletedAttempt:
        live_at_start.append(run.attempt)
        prior_tools_at_start.append(run.prior_completed_tools)
        run.attempt = _FixedAttempt()
        prompts.append(continuation.active_prompt)
        if len(prompts) == 1:
            run.record.record_folded_tool_calls((), prompt_folded=wake_folded)
            return CompletedAttempt(
                attempt_run_id="run-1",
                tool_executions=(_model_switch_execution("after-toolcall"),),
                completed_tools=(first_trace,),
            )
        return CompletedAttempt(
            response_text="final",
            replayable_text="final",
            has_visible_content=True,
            completed_tools=(_trace("sleep"),),
        )

    chunks = _run_turn(
        _streamed(_attempt),
        sinks=TurnSinks(turn_recorder=recorder),
        continuation=_continuation("original ask"),
    )

    assert chunks == ["notice:final"]
    assert len(prompts) == 2
    assert prompts[0] == "original ask"
    notice = "[SYSTEM NOTICE - MODEL SWITCH TOOL CALL COMPLETED]"
    assert prompts[1].startswith(notice if wake_folded else f"original ask\n\n{notice}")
    assert ("original ask" in prompts[1]) is not wake_folded
    assert live_at_start == [None, None]
    # The continuation dropped the spent attempt and carries its finished tools into the next one.
    assert prior_tools_at_start == [(), (first_trace,)]
    # The final recording carries the first attempt's tools plus the second's.
    assert recorder.completed_calls[-1]["completed_tools"] == [first_trace, _trace("sleep")]


def test_a_stop_between_continuation_attempts_records_the_turn_under_the_attempt_it_was_starting(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A Stop while a continuation prepares its next attempt stores the turn as a new run, after the spent attempts.

    Recording it under the turn's first run id would replace that attempt's stored run and put the stopped turn
    before the second attempt's work in replayed history.
    """
    run_ids: list[str | None] = []
    stored: list[str] = []

    def _persist(*, run_id: str, **_kwargs: object) -> None:
        stored.append(run_id)

    async def _attempt(run: TurnRunState, continuation: TurnContinuationRunState) -> CompletedAttempt:
        run_ids.append(continuation.active_run_id)
        if len(run_ids) == 3:
            # Stopped while the third attempt prepares, before it starts.
            raise asyncio.CancelledError
        run.attempt = _FixedAttempt()
        return CompletedAttempt(
            attempt_run_id=continuation.active_run_id,
            tool_executions=(_model_switch_execution("after-toolcall"),),
        )

    monkeypatch.setattr(response_turn_module, "persist_interrupted_replay_snapshot", _persist)
    with pytest.raises(asyncio.CancelledError):
        _run_turn(_streamed(_attempt), continuation=_continuation("original ask"))

    first, second, starting = run_ids
    assert first == "run-1"
    assert len({first, second, starting}) == 3
    assert stored == [starting]


@pytest.mark.parametrize("spent", ["continuation", "empty"])
@pytest.mark.parametrize("wake", [None, "unfolded", "folded"])
def test_a_stop_before_the_next_attempt_keeps_the_thread_messages_no_stored_turn_holds(
    persisted: list[tuple[str, InterruptedReplaySnapshot]],
    spent: str,
    wake: str | None,
) -> None:
    """A stop before the next attempt prepares keeps the spent attempt's thread messages only when its run is no turn.

    A continuation's spent run is stored as a turn with them, so the stopped turn's record leaves them out; an empty
    run is no turn, so the record keeps them.
    """
    context = Message(role="user", content='<msg event_id="$alice" from="@alice:hs"><![CDATA[Slot 7.]]></msg>')
    attempts = 0

    async def _attempt(run: TurnRunState, continuation: TurnContinuationRunState) -> CompletedAttempt:
        nonlocal attempts
        attempts += 1
        if attempts == 2:
            # Stopped while the next attempt prepares, before it starts.
            raise asyncio.CancelledError
        run.run_metadata = {MATRIX_SEEN_EVENT_IDS_METADATA_KEY: ["$reply", "$alice"]}
        run.turn_input = replace(run.turn_input, context=(context,))
        if wake == "folded":
            run.record.record_folded_tool_calls((), prompt_folded=True)
            run.turn_input = replace(run.turn_input, prompt_folded=True, prompt_runtime_event=None)
        run.attempt = _FixedAttempt()
        if spent == "empty":
            return CompletedAttempt(is_empty=True, attempt_run_id=continuation.active_run_id)
        return CompletedAttempt(
            attempt_run_id=continuation.active_run_id,
            tool_executions=(_model_switch_execution("after-toolcall"),),
        )

    with pytest.raises(asyncio.CancelledError):
        _run_turn(
            _streamed(_attempt),
            ctx=_ctx(prompt_meta=MessageMeta(runtime_event="wake" if wake else None)),
            continuation=_continuation("original ask"),
        )

    [(_run_id, snapshot)] = persisted
    assert snapshot.turn_input.context == (() if spent == "continuation" else (context,))
    assert snapshot.turn_input.prompt_runtime_event == ("wake" if wake == "unfolded" else None)
    assert bool(snapshot.user_message) == (wake != "folded")


def test_an_interrupted_retry_keeps_its_stored_prompt_verbatim_after_the_wake_folded() -> None:
    """The retry's saved prompt is structured and keeps the exact bytes of the request prefix."""
    saved_prompt = "  <context>Continue the reply.</context>\n  "
    recorder = TurnRecorder(
        user_message=BACKGROUND_JOBS_FOLLOW_UP_PROMPT,
        prompt_folded=True,
        turn_input=TurnInput(prompt_text=saved_prompt),
    )

    snapshot = recorder.interrupted_snapshot()

    assert snapshot.user_message == saved_prompt
    assert snapshot.user_message_is_structured


def test_an_empty_run_s_retry_runs_under_a_run_id_of_its_own() -> None:
    """The retry never reuses the empty attempt's run id, whose usage the retry's save would replace.

    A scoped fold changes the retry's prompt, but not its history boundary. The turn records the run that answered.
    """
    recorder = _FakeTurnRecorder()
    attempts: list[TurnContinuationRunState] = []

    async def _attempt(run: TurnRunState, continuation: TurnContinuationRunState) -> CompletedAttempt:
        attempts.append(continuation)
        if len(attempts) == 1:
            run.record.record_folded_tool_calls((), prompt_folded=True)
            return CompletedAttempt(is_empty=True, attempt_run_id=continuation.active_run_id)
        return CompletedAttempt(response_text="Answer.", attempt_run_id=continuation.active_run_id)

    chunks = _run_turn(
        _streamed(_attempt),
        sinks=TurnSinks(turn_recorder=recorder),
        continuation=TurnContinuationRunState.initial(
            prompt=BACKGROUND_JOBS_FOLLOW_UP_PROMPT,
            model_prompt=None,
            current_timestamp_ms=1_700_000_000_000,
            current_prompt_is_structured=True,
            current_event_id="$wake",
            run_id="run-1",
            continuation_model_prompt_tail="",
        ),
    )

    assert chunks == ["notice:Answer."]
    first, retry = attempts
    assert first.active_run_id == "run-1"
    assert retry.active_run_id not in (None, "run-1")
    assert retry.active_prompt.startswith("[SYSTEM NOTICE - EMPTY RESPONSE RETRY]")
    assert replace(retry, active_run_id=first.active_run_id, active_prompt=first.active_prompt) == first
    assert recorder.run_id == retry.active_run_id


@pytest.mark.parametrize("hidden", [False, True])
def test_after_toolcall_switch_selects_new_continuation_model(hidden: bool) -> None:
    """Dropping the requested alias during continuation would rebuild the old model."""
    active_models: list[str | None] = []

    async def _attempt(
        _run: TurnRunState,
        continuation: TurnContinuationRunState,
    ) -> CompletedAttempt:
        active_models.append(continuation.active_model_name)
        if len(active_models) == 1:
            return CompletedAttempt(
                attempt_run_id="run-1",
                tool_executions=() if hidden else (_model_switch_execution("after-toolcall"),),
                control_calls=(_model_switch_execution("after-toolcall").call,) if hidden else (),
            )
        return CompletedAttempt(response_text="final", replayable_text="final", has_visible_content=True)

    chunks = _run_turn(_streamed(_attempt), continuation=_continuation("original ask"))

    assert chunks == ["notice:final"]
    assert active_models == [None, "large"]


def test_empty_run_grants_one_retry_then_notice() -> None:
    """The empty-run guard logs each empty run, drops the spent attempt, retries once, then falls back to the notice."""
    recorder = _FakeTurnRecorder()
    attempts = 0
    live_at_start: list[object] = []

    async def _attempt(run: TurnRunState, _c: TurnContinuationRunState) -> CompletedAttempt:
        nonlocal attempts
        attempts += 1
        live_at_start.append(run.attempt)
        run.attempt = _FixedAttempt()
        return CompletedAttempt(
            is_empty=True,
            run_id=f"run-{attempts}",
            usage=RunMetrics(tokens=TokenCounts(output_tokens=attempts)),
        )

    with capture_logs() as logs:
        chunks = _run_turn(_streamed(_attempt), sinks=TurnSinks(turn_recorder=recorder))

    assert chunks == [f"notice:{EMPTY_RESPONSE_NOTICE}"]
    assert attempts == 2
    # The notice is delivery-only.
    assert [
        (entry["run_id"], entry["output_tokens"]) for entry in logs if entry["event"] == "model_returned_empty_response"
    ] == [("run-1", 1), ("run-2", 2)]
    assert live_at_start == [None, None]
    # The notice-only turn still records an empty completion.
    assert recorder.completed_calls == [
        {"run_metadata": None, "assistant_text": "", "completed_tools": []},
    ]


def test_empty_retry_borrows_continuation_slot_within_shared_budget() -> None:
    """One empty retry plus model-switch continuations share the iteration budget."""
    attempts = 0

    async def _attempt(_run: TurnRunState, _c: TurnContinuationRunState) -> CompletedAttempt:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return CompletedAttempt(is_empty=True, run_id="run-empty")
        return CompletedAttempt(
            attempt_run_id=f"run-{attempts}",
            tool_executions=(_model_switch_execution("after-toolcall"),),
        )

    chunks = _run_turn(_streamed(_attempt))

    # Attempt 1 spends the empty retry; attempts 2-4 continue; attempt 5 sits
    # at the decision limit and settles with the limit message.
    assert attempts == 5
    [limit_notice] = chunks
    assert "did not produce a final answer" in limit_notice


def test_an_empty_run_s_metadata_stays_out_of_collector() -> None:
    """An empty run's payload must not ride out on a later resolution.

    The retry's resolution owns the collector; here it errors without
    run metrics, so the collector records only a terminal error status
    rather than describing a run that history never holds.
    """
    collector: dict[str, Any] = {}
    attempts = 0

    async def _attempt(
        _run: TurnRunState,
        _c: TurnContinuationRunState,
    ) -> AsyncGenerator[str | AttemptResolved]:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            yield AttemptResolved(
                CompletedAttempt(
                    is_empty=True,
                    run_id="run-empty",
                    build_run_metadata=lambda: {"io.mindroom.ai_run": {"run_id": "run-empty", "status": "completed"}},
                ),
            )
            return
        yield AttemptResolved(HandledAttempt(_FRIENDLY_ERROR))

    chunks = _run_turn(_attempt, sinks=TurnSinks(run_metadata_collector=collector))

    assert attempts == 2
    assert chunks == [_FRIENDLY_ERROR]
    assert collector == {
        "io.mindroom.ai_run": {
            "version": 1,
            "status": "error",
            "error": {
                "kind": "runtime_error",
                "title": "Reply failed",
                "summary": "friendly error",
                "retryable": False,
                "fallback": "friendly error",
            },
        },
    }


def test_superseded_continuation_metadata_stays_out_of_collector() -> None:
    """Only the terminal attempt's metadata reaches the collector on continuation."""
    collector: dict[str, Any] = {}
    attempts = 0

    async def _attempt(_run: TurnRunState, _c: TurnContinuationRunState) -> CompletedAttempt:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return CompletedAttempt(
                attempt_run_id="run-1",
                tool_executions=(_model_switch_execution("after-toolcall"),),
                build_run_metadata=lambda: {"io.mindroom.ai_run": {"run_id": "run-1"}},
            )
        return CompletedAttempt(
            response_text="final",
            replayable_text="final",
            has_visible_content=True,
            build_run_metadata=lambda: {"io.mindroom.ai_run": {"run_id": "run-2"}},
        )

    chunks = _run_turn(_streamed(_attempt), sinks=TurnSinks(run_metadata_collector=collector))

    assert chunks == ["notice:final"]
    assert collector == {"io.mindroom.ai_run": {"run_id": "run-2"}}


def test_streaming_turn_yields_chunks_and_filters_sentinel() -> None:
    """The streaming driver forwards attempt chunks and never leaks the sentinel."""
    recorder = _FakeTurnRecorder()

    async def _attempt(
        run: TurnRunState,
        _c: TurnContinuationRunState,
    ) -> AsyncGenerator[str | AttemptResolved]:
        run.run_metadata = {"room_id": "!room"}
        yield "hello "
        yield "world"
        yield AttemptResolved(
            CompletedAttempt(replayable_text="hello world", has_visible_content=True),
        )

    chunks = _run_turn(_attempt, sinks=TurnSinks(turn_recorder=recorder))

    assert chunks == ["hello ", "world"]
    assert recorder.completed_calls[-1]["assistant_text"] == "hello world"


def test_streaming_handled_attempt_records_and_publishes_its_metadata() -> None:
    """A handled streaming error records the turn and publishes the metadata the attempt hands over."""
    recorder = _FakeTurnRecorder()
    collector: dict[str, Any] = {}
    error_metadata = {"io.mindroom.ai_run": {"status": "error"}}

    async def _attempt(
        _run: TurnRunState,
        _c: TurnContinuationRunState,
    ) -> AsyncGenerator[str | AttemptResolved]:
        yield AttemptResolved(
            HandledAttempt(_FRIENDLY_ERROR, build_run_metadata=lambda: error_metadata),
        )

    chunks = _run_turn(_attempt, sinks=TurnSinks(turn_recorder=recorder, run_metadata_collector=collector))

    assert chunks == [_FRIENDLY_ERROR]
    assert collector == error_metadata
    assert recorder.completed_calls == []
    assert len(recorder.interrupted_calls) == 1


def test_streaming_external_cancel_records_snapshot_partials(
    persisted: list[tuple[str, InterruptedReplaySnapshot]],
) -> None:
    """An external cancel records the running attempt's partial output and stores that record once."""
    recorder = _FakeTurnRecorder()

    async def _attempt(
        run: TurnRunState,
        _c: TurnContinuationRunState,
    ) -> AsyncGenerator[str | AttemptResolved]:
        run.attempt = _FixedAttempt(
            TurnPartialSnapshot(
                assistant_text="live partial",
                completed_tools=(_trace("search"),),
                interrupted_tools=(_trace("browse"),),
                attempt_run_id="run-live",
            ),
        )
        yield "chunk"
        raise asyncio.CancelledError

    collected: list[str] = []

    async def _run() -> None:
        async for chunk in stream_response_turn(
            _ctx(),
            _streaming_adapter(_attempt),
            TurnSinks(turn_recorder=recorder),
            continuation=_continuation(),
        ):
            # A comprehension would lose the chunks yielded before the cancel.
            collected.append(chunk)  # noqa: PERF401

    with pytest.raises(asyncio.CancelledError):
        asyncio.run(_run())

    assert collected == ["chunk"]
    assert len(recorder.interrupted_calls) == 1
    assert recorder.interrupted_calls[0]["assistant_text"] == "live partial"
    assert recorder.interrupted_calls[0]["completed_tools"] == [_trace("search")]
    assert recorder.interrupted_calls[0]["interrupted_tools"] == [_trace("browse")]
    assert [(run_id, snapshot.partial_text) for run_id, snapshot in persisted] == [("run-live", "live partial")]


def test_streaming_external_cancel_without_recorder_persists_snapshot(
    persisted: list[tuple[str, InterruptedReplaySnapshot]],
) -> None:
    """A recorder-less external cancel persists the interrupted record from the running attempt's partial output."""

    async def _attempt(
        run: TurnRunState,
        _c: TurnContinuationRunState,
    ) -> AsyncGenerator[str | AttemptResolved]:
        run.attempt = _FixedAttempt(TurnPartialSnapshot(assistant_text="live partial", attempt_run_id="run-live"))
        yield "chunk"
        raise asyncio.CancelledError

    with pytest.raises(asyncio.CancelledError):
        _run_turn(_attempt)

    [(run_id, snapshot)] = persisted
    assert snapshot.partial_text == "live partial"
    assert run_id == "run-live"


def test_streaming_no_report_empty_run_completes_without_retry_or_notice() -> None:
    """An allowed streamed empty completion records success without yielding a notice."""
    recorder = _FakeTurnRecorder()
    attempts = 0
    runs: list[TurnRunState] = []

    async def _attempt(
        run: TurnRunState,
        _c: TurnContinuationRunState,
    ) -> AsyncGenerator[str | AttemptResolved]:
        nonlocal attempts
        attempts += 1
        runs.append(run)
        run.attempt = _FixedAttempt()
        yield AttemptResolved(CompletedAttempt(is_empty=True, run_id="run-empty"))

    chunks = _run_turn(_attempt, ctx=_ctx(allow_no_report_response=True), sinks=TurnSinks(turn_recorder=recorder))

    assert chunks == []
    assert attempts == 1
    assert runs[0].attempt is not None
    assert recorder.completed_calls == [
        {"run_metadata": None, "assistant_text": "", "completed_tools": []},
    ]


@pytest.mark.parametrize("hidden", [False, True])
def test_streaming_continuation_advances_then_finishes(hidden: bool) -> None:
    """A streamed model-switch attempt is dropped, and the turn continues and streams the second attempt."""
    prompts: list[str] = []
    live_at_start: list[object] = []

    async def _attempt(
        run: TurnRunState,
        continuation: TurnContinuationRunState,
    ) -> AsyncGenerator[str | AttemptResolved]:
        live_at_start.append(run.attempt)
        run.attempt = _FixedAttempt()
        prompts.append(continuation.active_prompt)
        if len(prompts) == 1:
            yield "switching models"
            yield AttemptResolved(
                CompletedAttempt(
                    attempt_run_id="run-1",
                    tool_executions=() if hidden else (_model_switch_execution("after-toolcall"),),
                    control_calls=(_model_switch_execution("after-toolcall").call,) if hidden else (),
                ),
            )
            return
        yield "final answer"
        yield AttemptResolved(CompletedAttempt(replayable_text="final answer", has_visible_content=True))

    chunks = _run_turn(_attempt, continuation=_continuation("original ask"))

    assert chunks == ["switching models", "final answer"]
    assert len(prompts) == 2
    assert "MODEL SWITCH TOOL CALL COMPLETED" in prompts[1]
    assert live_at_start == [None, None]


def test_a_stop_before_the_next_attempt_starts_records_none_of_the_spent_attempt() -> None:
    """A stop between a dropped attempt and the next one records no text or calls of the dropped attempt.

    Its finished calls already carried over through the turn state, so keeping them here would count them twice.
    """
    recorder = _FakeTurnRecorder()
    switch = _trace("thread_model")
    attempts = 0

    async def _attempt(
        run: TurnRunState,
        _c: TurnContinuationRunState,
    ) -> AsyncGenerator[str | AttemptResolved]:
        nonlocal attempts
        attempts += 1
        if attempts == 2:
            raise asyncio.CancelledError
        run.attempt = _FixedAttempt(
            TurnPartialSnapshot(
                assistant_text="stale partial",
                completed_tools=(switch,),
                interrupted_tools=(_trace("browse"),),
                attempt_run_id="run-1",
            ),
        )
        yield "stale partial"
        yield AttemptResolved(
            CompletedAttempt(
                attempt_run_id="run-1",
                tool_executions=(_model_switch_execution("after-toolcall"),),
                completed_tools=(switch,),
            ),
        )

    with pytest.raises(asyncio.CancelledError):
        _run_turn(_attempt, sinks=TurnSinks(turn_recorder=recorder))

    assert attempts == 2
    [interrupted] = recorder.interrupted_calls
    assert interrupted["assistant_text"] == ""
    assert interrupted["completed_tools"] == [switch]
    assert interrupted["interrupted_tools"] == []


def test_streaming_continuation_limit_yields_limit_message() -> None:
    """Hitting the continuation limit mid-stream yields the limit notice chunk."""

    async def _attempt(
        _run: TurnRunState,
        _c: TurnContinuationRunState,
    ) -> AsyncGenerator[str | AttemptResolved]:
        yield AttemptResolved(
            CompletedAttempt(attempt_run_id="run-1", tool_executions=(_model_switch_execution("after-toolcall"),)),
        )

    chunks = _run_turn(_attempt)

    assert len(chunks) == 1
    assert chunks[0].startswith("notice:")
    assert "did not produce a final answer" in chunks[0]


@pytest.mark.parametrize(("saved_count", "expected_attempts"), [(0, 4), (2, 2), (4, 0)])
def test_resumed_continuation_uses_remaining_budget(saved_count: int, expected_attempts: int) -> None:
    """Restoring a model-switch continuation cannot reset the logical turn budget or leak stale text."""
    prompts: list[str] = []
    completed: list[CompletedAttempt] = []

    async def attempt(
        _run: TurnRunState,
        continuation: TurnContinuationRunState,
    ) -> AsyncGenerator[str | AttemptResolved]:
        prompts.append(continuation.active_prompt)
        yield AttemptResolved(
            CompletedAttempt(attempt_run_id="fresh", tool_executions=(_model_switch_execution("after-toolcall"),)),
        )

    restored = CompletedAttempt(
        response_text="stale",
        attempt_run_id="saved",
        tool_executions=(_model_switch_execution("after-toolcall"),),
    )
    chunks = _run_turn(
        attempt,
        sinks=TurnSinks(on_completed=completed.append),
        resume=TurnResume(attempt=restored, continuation_count=saved_count),
    )
    assert len(prompts) == expected_attempts
    assert all("MODEL SWITCH TOOL CALL COMPLETED" in prompt for prompt in prompts)
    assert len(chunks) == 1
    assert "did not produce a final answer" in chunks[0]
    assert "stale" not in chunks[0]
    assert len(completed) == 1
    assert completed[0].status is RunStatus.completed
    assert completed[0].build_run_metadata is None


def test_resumed_continuation_preserves_count_on_next_pause() -> None:
    """A second approval must save the consumed fresh continuation attempt."""
    completed: list[CompletedAttempt] = []

    async def attempt(
        _run: TurnRunState,
        _continuation: TurnContinuationRunState,
    ) -> AsyncGenerator[str | AttemptResolved]:
        yield AttemptResolved(
            response_turn_module.PausedAttempt(
                session_id="session",
                run_id="fresh",
                requirements=(),
                toolkit_owners={},
            ),
        )

    with pytest.raises(response_turn_module.ResponsePausedForApproval) as raised:
        _run_turn(
            attempt,
            sinks=TurnSinks(on_completed=completed.append),
            resume=TurnResume(
                attempt=CompletedAttempt(tool_executions=(_model_switch_execution("after-toolcall"),)),
                continuation_count=2,
            ),
        )
    assert raised.value.paused.continuation_count == 3
    assert completed == []


def test_fresh_continuation_saves_count_before_first_approval() -> None:
    """The budget starts with the first continuation, before any approval checkpoint."""
    calls = 0
    completed: list[CompletedAttempt] = []

    async def attempt(
        _run: TurnRunState,
        _continuation: TurnContinuationRunState,
    ) -> CompletedAttempt | response_turn_module.PausedAttempt:
        nonlocal calls
        calls += 1
        if calls == 1:
            return CompletedAttempt(tool_executions=(_model_switch_execution("after-toolcall"),))
        return response_turn_module.PausedAttempt(
            session_id="session",
            run_id="fresh",
            requirements=(),
            toolkit_owners={},
        )

    with pytest.raises(response_turn_module.ResponsePausedForApproval) as raised:
        _run_turn(_streamed(attempt), sinks=TurnSinks(on_completed=completed.append))
    assert raised.value.paused.continuation_count == 1
    assert calls == 2
    assert completed == []


@pytest.mark.parametrize(
    "resolution",
    [HandledAttempt(FailedReply("failed", RuntimeError("failed"))), SkippedAttempt()],
)
def test_noncompletion_does_not_publish_completed_attempt(resolution: StreamAttemptResolution) -> None:
    """Handled errors and quiet turns cannot report typed success."""
    completed: list[CompletedAttempt] = []

    async def attempt(
        _run: TurnRunState,
        _continuation: TurnContinuationRunState,
    ) -> AsyncGenerator[str | AttemptResolved]:
        yield AttemptResolved(resolution)

    _run_turn(attempt, sinks=TurnSinks(on_completed=completed.append))
    assert completed == []


def test_streaming_unexpected_error_yields_its_shaped_error_text() -> None:
    """An unexpected exception becomes the turn's failed reply, the adapter's shaped error text.

    The caller's failure sink receives the error and its text, as it does for a failure an attempt handled.
    """
    error = RuntimeError("boom")
    failures: list[HandledAttempt] = []

    async def _attempt(
        _run: TurnRunState,
        _c: TurnContinuationRunState,
    ) -> AsyncGenerator[str | AttemptResolved]:
        yield "chunk"
        raise error

    chunks = _run_turn(
        _attempt,
        sinks=TurnSinks(on_failed=failures.append),
        unexpected_error_text=lambda e: f"shaped: {e}",
    )

    assert chunks == ["chunk", FailedReply("shaped: boom", error)]
    assert failures == [HandledAttempt(FailedReply("shaped: boom", error))]


def test_streaming_completed_response_text_is_emitted_after_settle() -> None:
    """A resolution-carried final document is emitted once the attempt settles."""

    async def _attempt(
        _run: TurnRunState,
        _c: TurnContinuationRunState,
    ) -> AsyncGenerator[str | AttemptResolved]:
        yield AttemptResolved(
            CompletedAttempt(response_text="final doc", replayable_text="final doc", has_visible_content=True),
        )

    chunks = _run_turn(_attempt)

    assert chunks == ["notice:final doc"]


def test_streaming_empty_terminal_text_is_not_leaked_before_retry() -> None:
    """An empty attempt's fallback document is superseded by the retry, not emitted.

    Pre-fix, the team terminal branch yielded its formatted text before the
    driver settled, so an empty run leaked "No team response generated."
    ahead of the retry (or the empty notice).
    """
    attempts = 0

    async def _attempt(
        _run: TurnRunState,
        _c: TurnContinuationRunState,
    ) -> AsyncGenerator[str | AttemptResolved]:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            yield AttemptResolved(
                CompletedAttempt(response_text="No team response generated.", is_empty=True, run_id="run-1"),
            )
            return
        yield AttemptResolved(
            CompletedAttempt(response_text="Recovered", replayable_text="Recovered", has_visible_content=True),
        )

    chunks = _run_turn(_attempt)

    assert attempts == 2
    assert chunks == ["notice:Recovered"]


def test_streaming_continuation_does_not_emit_first_attempt_terminal_text() -> None:
    """A model-switch attempt's terminal text is superseded by the rerun's."""
    attempts = 0

    async def _attempt(
        _run: TurnRunState,
        _c: TurnContinuationRunState,
    ) -> AsyncGenerator[str | AttemptResolved]:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            yield AttemptResolved(
                CompletedAttempt(
                    response_text="stale first-attempt text",
                    attempt_run_id="run-1",
                    tool_executions=(_model_switch_execution("after-toolcall"),),
                ),
            )
            return
        yield AttemptResolved(
            CompletedAttempt(response_text="final", replayable_text="final", has_visible_content=True),
        )

    chunks = _run_turn(_attempt)

    assert attempts == 2
    assert chunks == ["notice:final"]


def test_streaming_attempt_without_sentinel_fails_the_turn() -> None:
    """A streaming attempt that never yields its sentinel fails the turn instead of ending it silently."""
    recorder = _FakeTurnRecorder()

    async def _attempt(
        _run: TurnRunState,
        _c: TurnContinuationRunState,
    ) -> AsyncGenerator[str | AttemptResolved]:
        yield "chunk"

    chunks = _run_turn(_attempt, sinks=TurnSinks(turn_recorder=recorder))

    assert chunks[0] == "chunk"
    assert isinstance(chunks[1], FailedReply)
    assert "AttemptResolved sentinel" in chunks[1].text
    assert recorder.completed_calls == []
    assert recorder.original_status is RunStatus.error


def test_streaming_aclose_runs_cleanup_and_records_the_stopped_turn(
    persisted: list[tuple[str, InterruptedReplaySnapshot]],
) -> None:
    """A consumer that stops reading mid-stream cleans the attempt up and leaves the turn recorded as stopped, once."""
    recorder = _FakeTurnRecorder()
    attempt_closed = False

    async def _attempt(
        run: TurnRunState,
        _c: TurnContinuationRunState,
    ) -> AsyncGenerator[str | AttemptResolved]:
        nonlocal attempt_closed
        run.attempt = _FixedAttempt()
        try:
            yield "first"
            yield "second"
            yield AttemptResolved(CompletedAttempt(replayable_text="full", has_visible_content=True))
        finally:
            attempt_closed = True

    async def _run() -> None:
        stream = stream_response_turn(
            _ctx(),
            _streaming_adapter(_attempt),
            TurnSinks(turn_recorder=recorder),
            continuation=_continuation(),
        )
        assert await anext(stream) == "first"
        await stream.aclose()
        assert attempt_closed

    asyncio.run(_run())

    assert recorder.completed_calls == []
    assert len(recorder.interrupted_calls) == 1
    assert recorder.original_status is RunStatus.cancelled
    assert [snapshot.original_status for _run_id, snapshot in persisted] == [RunStatus.cancelled]


def test_turn_adapter_callback_surface_stays_within_baseline() -> None:
    """The turn adapter must not grow beyond the reviewed callback baseline."""
    assert len(fields(TurnAdapter)) <= 5


def test_declined_participation_settles_once_without_retry() -> None:
    """A quiet decision settles the turn as skipped, with no retry and no completed record."""
    recorder = _FakeTurnRecorder()
    attempts = 0
    gate = ParticipationGate()
    gate.decline("Already answered.")

    async def attempt(_run: TurnRunState, _c: TurnContinuationRunState) -> SkippedAttempt:
        nonlocal attempts
        attempts += 1
        return SkippedAttempt()

    chunks = _run_turn(_streamed(attempt), ctx=_ctx(participation=gate), sinks=TurnSinks(turn_recorder=recorder))

    assert "".join(chunks) == ""
    assert attempts == 1
    assert recorder.outcome == "skipped"
    assert recorder.completed_calls == []


def _terminal_record(
    status: RunStatus = RunStatus.completed,
    *,
    content: str | None = None,
    tools: list[ToolExecution] | None = None,
    parent_run_id: str | None = None,
) -> RunRecord:
    return RunRecord(
        run_id="run-1",
        agent_id="helper",
        status=status,
        content=content,
        tools=tools,
        parent_run_id=parent_run_id,
    )


@pytest.mark.parametrize(
    ("record", "empty"),
    [
        (_terminal_record(), True),
        (_terminal_record(content=" \n"), True),
        (_terminal_record(content="Answer."), False),
        (_terminal_record(tools=[_model_switch_execution("after-toolcall")]), False),
        (_terminal_record(RunStatus.error), False),
        (_terminal_record(RunStatus.cancelled), False),
        (_terminal_record(RunStatus.paused), False),
    ],
)
def test_an_empty_reply_is_a_completed_run_with_no_text_and_no_tool_call(*, record: RunRecord, empty: bool) -> None:
    """Whitespace is no text; a run that stopped, failed, or paused is no empty reply."""
    assert is_empty_reply(record) is empty


def _gate(state: str) -> ParticipationGate | None:
    gate = None if state == "absent" else ParticipationGate()
    if state == "silent":
        assert gate is not None
        gate.decline("Already answered.")
    elif state == "approved":
        assert gate is not None
        gate.approve_existing_response()
    return gate


@pytest.mark.parametrize(
    ("gate_state", "status", "replays"),
    [
        ("pending", RunStatus.error, False),
        ("pending", RunStatus.cancelled, True),
        ("silent", RunStatus.completed, False),
        ("silent", RunStatus.error, False),
        ("silent", RunStatus.cancelled, True),
        ("approved", RunStatus.completed, True),
        ("approved", RunStatus.error, True),
        ("absent", RunStatus.completed, True),
    ],
)
def test_a_run_the_participation_gate_has_not_approved_is_no_turn_unless_it_was_cancelled(
    *,
    gate_state: str,
    status: RunStatus,
    replays: bool,
) -> None:
    """A declined run, or one that failed before the decision, keeps only its usage; a stopped one is recorded."""
    record = _terminal_record(status, content="Answer.")

    assert replays_as_turn(_ctx(participation=_gate(gate_state)), record, is_empty=False) is replays


@pytest.mark.parametrize(
    ("record", "quiet", "replays"),
    [
        (_terminal_record(), False, False),
        (_terminal_record(), True, True),
        (_terminal_record(content="Answer."), False, True),
        (_terminal_record(parent_run_id="team-run"), False, True),
    ],
)
def test_an_empty_reply_is_no_turn_outside_a_quiet_turn(*, record: RunRecord, quiet: bool, replays: bool) -> None:
    """A quiet turn keeps its empty reply, and a team's member run is stored with its team run."""
    assert replays_as_turn(_ctx(allow_no_report_response=quiet), record, is_empty=is_empty_reply(record)) is replays


@pytest.mark.asyncio
@pytest.mark.parametrize("gate_state", ["absent", "pending", "silent", "approved"])
async def test_outer_turn_failure_is_quiet_until_participation_approves(
    gate_state: str,
    persisted: list[tuple[str, InterruptedReplaySnapshot]],
) -> None:
    """Scope preparation failure cannot emit error text before primary approval."""
    recorder = _FakeTurnRecorder()
    gate = None if gate_state == "absent" else ParticipationGate()
    if gate is not None and gate_state == "approved":
        gate.approve_existing_response()
    elif gate is not None and gate_state == "silent":
        gate.decline("already_answered")

    def broken_scope() -> ScopeSessionContext | None:
        message = "Scope unavailable"
        raise RuntimeError(message)

    async def attempt(_run: TurnRunState, _continuation: TurnContinuationRunState) -> CompletedAttempt:
        pytest.fail("Scope must load before an attempt")

    chunks = await _collect_turn(
        _streamed(attempt),
        ctx=_ctx(participation=gate),
        sinks=TurnSinks(turn_recorder=recorder),
        load_scope=broken_scope,
        unexpected_error_text=lambda _: "Visible error",
    )
    if gate_state in {"absent", "approved"}:
        [failed] = chunks
        assert isinstance(failed, FailedReply)
        assert failed.text == "Visible error"
        assert recorder.outcome == "interrupted"
    else:
        assert chunks == []
        assert gate is not None
        assert gate.is_silent
        assert gate.decided.is_set()
        assert gate.decision is not None
        assert gate.decision.reason == ("already_answered" if gate_state == "silent" else "run_failed_before_decision")
        assert recorder.outcome == "skipped"
        assert recorder.interrupted_calls == []
        assert persisted == []


@pytest.mark.asyncio
async def test_settle_failure_uses_runtime_paths_for_missing_api_key_dashboard_url(tmp_path: Path) -> None:
    """Fallback error classification in _settle_failure keeps the configured dashboard URL when runtime_paths is passed."""
    runtime_paths = constants.resolve_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=tmp_path / "mindroom_data",
        process_env={"MINDROOM_PUBLIC_URL": "https://42.mindroom.chat/"},
    )
    collector: dict[str, Any] = {}

    missing_error = missing_api_key_error("OPENROUTER_API_KEY", provider="OpenRouter")

    async def attempt(_run: TurnRunState, _continuation: TurnContinuationRunState) -> StreamAttemptResolution:
        raise missing_error

    chunks = await _collect_turn(
        _streamed(attempt),
        sinks=TurnSinks(run_metadata_collector=collector),
        runtime_paths=runtime_paths,
    )

    assert len(chunks) == 1
    assert isinstance(chunks[0], FailedReply)
    assert collector["io.mindroom.ai_run"]["status"] == "error"
    assert collector["io.mindroom.ai_run"]["error"]["kind"] == "missing_api_key"
    assert "https://42.mindroom.chat" in collector["io.mindroom.ai_run"]["error"]["summary"]
    assert "**" not in collector["io.mindroom.ai_run"]["error"]["summary"]


def test_settle_failure_omits_fallback_for_empty_failed_reply() -> None:
    """An empty FailedReply omits io.mindroom.ai_run.error.fallback instead of synthesizing plain_text."""
    collector: dict[str, Any] = {}
    empty_failure = FailedReply("", RuntimeError("boom"))

    async def _attempt(
        _run: TurnRunState,
        _c: TurnContinuationRunState,
    ) -> AsyncGenerator[str | AttemptResolved]:
        yield AttemptResolved(HandledAttempt(empty_failure))

    chunks = _run_turn(_attempt, sinks=TurnSinks(run_metadata_collector=collector))

    assert chunks == [empty_failure]
    assert collector == {
        "io.mindroom.ai_run": {
            "version": 1,
            "status": "error",
            "error": {
                "kind": "runtime_error",
                "title": "Reply failed",
                "summary": "boom",
                "retryable": False,
            },
        },
    }
