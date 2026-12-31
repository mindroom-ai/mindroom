"""Tests for early model metadata on placeholders, streaming edits, pauses, and terminal notes."""

from __future__ import annotations

import asyncio
import time
from dataclasses import replace
from types import MappingProxyType
from typing import TYPE_CHECKING, Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from structlog.testing import capture_logs

from mindroom import reply_lifecycle as rl
from mindroom import response_runner
from mindroom.ai_run_metadata import (
    build_ai_run_metadata_content,
    build_prepared_history_metadata_content,
    build_streaming_ai_run_metadata_content,
    build_terminal_note_ai_run_metadata_content,
    model_payload,
    streaming_ai_run_content,
)
from mindroom.approval.card_actions import shutdown_approval_runtime
from mindroom.approval.response import continuation_target
from mindroom.config.approval import ApprovalRuleConfig, ToolApprovalConfig
from mindroom.config.budgets import BudgetsConfig
from mindroom.config.cold_cache import ColdCacheConfig
from mindroom.config.models import ModelPricing
from mindroom.constants import ACTING_REQUESTER_KEY, ATTACHMENT_IDS_KEY, TURN_RESTRICTIONS_KEY
from mindroom.delivery_gateway import FinalDeliveryRequest
from mindroom.dispatch_source import INTERACTIVE_SELECTION_SOURCE_KIND, SILENT_SCHEDULE_SOURCE_KIND
from mindroom.event_journal.approval_calls import CallKey
from mindroom.event_journal.approval_cards import ApprovalDecisionMetadata
from mindroom.event_journal.models import EventClass, EventKind, InboundEvent
from mindroom.interactive_models import InteractiveSelection
from mindroom.llm.errors import STREAM_STALLED, ProviderUnavailable
from mindroom.llm.provider import TextDelta
from mindroom.llm.runs import RunRecord, RunStatus
from mindroom.matrix.client_visible_messages import ResolvedVisibleMessage
from mindroom.matrix.provenance import UNRESTRICTED_OUTPUT
from mindroom.matrix_content_keys import (
    STREAM_STATUS_APPROVAL_PENDING,
    STREAM_STATUS_CANCELLED,
    STREAM_STATUS_COMPLETED,
    STREAM_STATUS_ERROR,
    STREAM_STATUS_PENDING,
    STREAM_STATUS_STREAMING,
)
from mindroom.message_target import MessageTarget
from mindroom.providers.identity import model_identity
from mindroom.reply_lifecycle import NoteKind
from mindroom.reply_presentation import AGENT_PLACEHOLDER, TEAM_PLACEHOLDER, Presentation, decode_presentation
from mindroom.reply_scope import SpanHandle
from mindroom.response_sources import Owned, ResponseSources
from mindroom.room_tree.note import with_room_tree
from mindroom.run_metadata_keys import AI_RUN_METADATA_KEY
from mindroom.streaming import StreamCompletion, send_streaming_response
from mindroom.thread_models import resolve_thread_model_override
from mindroom.tool_system.events import FailedReply
from mindroom.turn_model import resolve_turn_model
from mindroom.turn_policy import ResponseAction
from mindroom.turn_record import FixedReply
from mindroom.turn_restrictions import (
    AUTOMATION_WRITE_CAPABILITY,
    SCRIPT_CHECK_WRITE_CAPABILITY,
    GitHubPRScope,
    TurnRestrictions,
)
from tests.approval_continuation_helpers import dispatch_approval
from tests.budget_helpers import budget_monitor_with_spend
from tests.fakes.scripted_model import Await, answer, calls, tool_call, usage
from tests.response_runner_helpers import _plain_request, _target
from tests.runtime_fixture_helpers import make_matrix_client_mock, runtime_paths_for
from tests.scripted_agent_helpers import raising
from tests.streaming_helpers import FakeReplyRecords
from tests.streaming_metadata_helpers import (
    ECHO_TOOL,
    REQUESTER,
    ROOM,
    SOURCE,
    THREAD,
    Homeserver,
    TurnHarness,
    ai_run,
    assert_provisional_ai_run,
    assert_provisional_contract,
    gated_answer,
    install_approval_store,
    register_echo_tool,
    setup_turn,
    stream_status,
    streaming_metadata_config,
    visible_content,
)
from tests.support.turn_deps import unwrap_extracted_collaborator
from tests.support.turn_inputs import make_ingress_facts
from tests.test_streaming_finalize import _delivery_gateway, _reply_span, _stream_request

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Iterator, Mapping, Sequence
    from pathlib import Path

    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.event_journal.approval_continuations import ApprovalContinuation
    from mindroom.event_journal.store import EventJournalStore
    from mindroom.final_delivery import FinalDeliveryOutcome
    from mindroom.history.types import PreparedHistoryState
    from mindroom.hooks.types import EnrichmentItem
    from mindroom.reply_turn.request import ResponseRequest
    from mindroom.response_turn import PausedAttempt
    from mindroom.tool_system.runtime_context import ToolRuntimeContext
    from mindroom.turn_model import ModelScope, TurnBudget, TurnModel

_SOURCE = SOURCE
_ROOM = ROOM
_THREAD = THREAD
_REQUESTER = REQUESTER
_ECHO_TOOL = ECHO_TOOL
_gated_answer = gated_answer
_visible_content = visible_content
_ai_run = ai_run
_stream_status = stream_status
_assert_provisional_ai_run = assert_provisional_ai_run
_assert_provisional_contract = assert_provisional_contract
_Homeserver = Homeserver
_config = streaming_metadata_config
_TurnHarness = TurnHarness
_setup_turn = setup_turn
_install_approval_store = install_approval_store


def _assert_only_final_write_reports_error(
    writes: Sequence[Mapping[str, Any]],
    model: Mapping[str, str] | None,
) -> None:
    """Assert every write before the last is live and status-less, and the last one completes with ``status='error'``."""
    assert len(writes) >= 2
    for write in writes[:-1]:
        assert _stream_status(write) in {STREAM_STATUS_PENDING, STREAM_STATUS_STREAMING}
        if model is None:
            assert _ai_run(write) is None
        else:
            _assert_provisional_ai_run(write, model)
    final_ai_run = _ai_run(writes[-1])
    assert _stream_status(writes[-1]) == STREAM_STATUS_COMPLETED
    assert final_ai_run is not None
    assert final_ai_run["status"] == "error"
    assert final_ai_run.get("model") == model


@pytest.fixture
def echo_tool() -> Iterator[None]:
    """Register a lightweight echo toolkit for approval tests."""
    with register_echo_tool():
        yield


async def _approve_and_resume(
    turn: _TurnHarness,
    continuation: ApprovalContinuation,
    resume_gate: asyncio.Event,
) -> list[dict[str, Any]]:
    """Approve the paused ``call-1`` and resume its run, opening ``resume_gate`` once a progress edit shows.

    Returns the writes the resume made.
    """
    writes_before_resume = len(turn.homeserver.writes)
    approvals = turn.bot.journal_principal().approvals
    await approvals.resolve_approval_call(
        CallKey(continuation.approval_id, continuation.generation, "call-1"),
        requested_status="approved",
        reason=None,
        metadata=ApprovalDecisionMetadata(resolved_by=_REQUESTER),
    )
    updated = await approvals.approval_continuation(continuation.approval_id)
    assert updated is not None
    resume_task = asyncio.create_task(dispatch_approval(turn.runner.approvals, updated, target=_target()))
    try:
        for _ in range(200):
            resumed_writes = turn.homeserver.writes[writes_before_resume:]
            if any(_stream_status(w) == STREAM_STATUS_STREAMING for w in resumed_writes):
                break
            await asyncio.sleep(0.01)
        resume_gate.set()
        await asyncio.wait_for(resume_task, timeout=10)
    finally:
        resume_gate.set()
    return turn.homeserver.writes[writes_before_resume:]


def _store_pauses_without_model(turn: _TurnHarness, monkeypatch: pytest.MonkeyPatch) -> None:
    """Store the turn's approval pauses without their runtime model, as legacy releases stored them."""
    suspend = turn.runner.approvals.suspend_for_approval

    async def suspend_without_model(paused: PausedAttempt, **kwargs: Any) -> FinalDeliveryOutcome:  # noqa: ANN401
        return await suspend(replace(paused, runtime_model_name=None), **kwargs)

    monkeypatch.setattr(turn.runner.approvals, "suspend_for_approval", suspend_without_model)


# ---------------------------------------------------------------------------
# 1. Helper unit tests
# ---------------------------------------------------------------------------


def test_streaming_and_terminal_note_ai_run_metadata_helpers(tmp_path: Path) -> None:
    """Provisional helpers omit terminal/run fields; terminal note helper always sets a terminal status."""
    config = _config(tmp_path)
    expected_model = {"config": "default", "display_name": "Primary", "id": "gpt-primary", "provider": "openai"}

    assert model_payload(config, "default") == expected_model
    provisional = build_streaming_ai_run_metadata_content(config, "default")
    assert provisional == {AI_RUN_METADATA_KEY: {"version": 1, "model": expected_model}}
    assert streaming_ai_run_content(expected_model) == provisional
    for forbidden in ("status", "run_id", "session_id"):
        assert forbidden not in provisional[AI_RUN_METADATA_KEY]

    for status in ("completed", "cancelled", "error"):
        with_model = build_terminal_note_ai_run_metadata_content(status, model=expected_model)
        assert with_model == {AI_RUN_METADATA_KEY: {"version": 1, "status": status, "model": expected_model}}
        without_model = build_terminal_note_ai_run_metadata_content(status, model=None)
        assert without_model == {AI_RUN_METADATA_KEY: {"version": 1, "status": status}}

    sample_error = {"kind": "timeout", "title": "Request timed out", "summary": "Primary timed out.", "retryable": True}
    assert build_terminal_note_ai_run_metadata_content("error", model=expected_model, error_info=sample_error) == {
        AI_RUN_METADATA_KEY: {"version": 1, "status": "error", "model": expected_model, "error": sample_error},
    }
    full_error = build_ai_run_metadata_content(
        record=RunRecord(run_id="run-1", model="gpt-primary", model_provider="OpenAI"),
        config=config,
        model_name="default",
        session_id="sess-1",
        status=RunStatus.error,
        error_info=sample_error,
    )
    assert full_error[AI_RUN_METADATA_KEY]["error"] == sample_error


# ---------------------------------------------------------------------------
# 2. StreamingResponse unit tests (initial send, progress, mid-stream switch, final)
# ---------------------------------------------------------------------------


async def _finish_stream(
    tmp_path: Path,
    journal_store: EventJournalStore,
    client: AsyncMock,
    completion: StreamCompletion,
    *,
    model: dict[str, str] | None,
    extra_content: dict[str, Any] | None = None,
) -> None:
    principal = journal_store.principal("code@alice")
    gateway = _delivery_gateway(tmp_path, principal, client=client)
    async with _reply_span(principal, placeholder_event_id=completion.event_id) as handle:
        handle.reply_model = model
        await gateway.deliver_final(replace(_stream_request(completion), extra_content=extra_content))


@pytest.mark.asyncio
async def test_streaming_initial_send_progress_switch_and_final_settled_metadata(
    tmp_path: Path,
    journal_store: EventJournalStore,
) -> None:
    """Initial send without placeholder and progress edits carry active_model; final uses settled metadata."""
    config = _config(tmp_path)
    config.defaults.streaming.update_interval = 0.0
    config.defaults.streaming.min_update_interval = 0.0
    config.defaults.streaming.max_idle = 0.0
    client = make_matrix_client_mock(user_id="@mindroom_general:localhost")
    homeserver = _Homeserver()
    client.room_send = AsyncMock(side_effect=homeserver.room_send)
    records = FakeReplyRecords()

    active_model = [model_payload(config, "default")]
    run_metadata_content: dict[str, Any] = {}

    async def chunks() -> AsyncIterator[str]:
        yield "Initial chunk"
        await asyncio.sleep(0.02)
        yield " plus streaming chunk from default"
        await asyncio.sleep(0.02)
        active_model[0] = model_payload(config, "large")
        yield " and second chunk after switch."
        await asyncio.sleep(0.02)
        run_metadata_content[AI_RUN_METADATA_KEY] = {
            "version": 1,
            "run_id": "run-123",
            "session_id": "sess-123",
            "status": "completed",
            "model": model_payload(config, "large"),
            "tools": {"count": 1},
        }

    outcome = await send_streaming_response(
        client,
        MessageTarget.resolve(_ROOM, None, None, room_mode=True),
        config,
        runtime_paths_for(config),
        chunks(),
        provenance=UNRESTRICTED_OUTPUT,
        extra_content=run_metadata_content,
        active_model=lambda: active_model[0],
        **records.hooks(),
    )
    await _finish_stream(
        tmp_path,
        journal_store,
        client,
        outcome,
        model=active_model[0],
        extra_content=run_metadata_content,
    )
    assert outcome.acknowledged_visible_state == "visible_body"
    assert len(homeserver.writes) >= 3

    initial_write = homeserver.writes[0]
    assert _stream_status(initial_write) == STREAM_STATUS_PENDING
    _assert_provisional_ai_run(initial_write, model_payload(config, "default"))

    initial_streaming = [
        write
        for write in homeserver.writes[:-1]
        if _stream_status(write) == STREAM_STATUS_STREAMING
        and (_ai_run(write) or {}).get("model") == model_payload(config, "default")
    ]
    assert initial_streaming
    _assert_provisional_ai_run(initial_streaming[0], model_payload(config, "default"))

    switched_progress = [
        write
        for write in homeserver.writes[1:-1]
        if _stream_status(write) == STREAM_STATUS_STREAMING
        and (_ai_run(write) or {}).get("model") == model_payload(config, "large")
    ]
    assert switched_progress, "expected a streaming progress edit carrying the switched model"
    _assert_provisional_ai_run(switched_progress[0], model_payload(config, "large"))

    final_write = homeserver.writes[-1]
    assert _stream_status(final_write) == STREAM_STATUS_COMPLETED
    assert _ai_run(final_write) == run_metadata_content[AI_RUN_METADATA_KEY]


@pytest.mark.asyncio
@pytest.mark.parametrize("prepared", [False, True], ids=["model-only", "prepared-context"])
async def test_streaming_final_snapshots_read_only_metadata_and_stamps_terminal_status(
    tmp_path: Path,
    journal_store: EventJournalStore,
    prepared: bool,
) -> None:
    """Progress reads a read-only mapping; terminal delivery stamps status without mutating that metadata."""
    config = _config(tmp_path)
    config.defaults.streaming.update_interval = 0.0
    config.defaults.streaming.min_update_interval = 0.0
    config.defaults.streaming.max_idle = 0.0
    model = model_payload(config, "default")
    context = {"prepared_context": {"tokens": 42}} if prepared else {}
    extra_content = {AI_RUN_METADATA_KEY: {"version": 1, **context}} if prepared else {}
    client = make_matrix_client_mock(user_id="@mindroom_general:localhost")
    homeserver = _Homeserver()
    client.room_send = AsyncMock(side_effect=homeserver.room_send)

    async def chunks() -> AsyncIterator[str]:
        yield "Done"

    completion = await send_streaming_response(
        client,
        MessageTarget.resolve(_ROOM, None, None, room_mode=True),
        config,
        runtime_paths_for(config),
        chunks(),
        provenance=UNRESTRICTED_OUTPUT,
        extra_content=MappingProxyType(extra_content),
        active_model=lambda: model,
        **FakeReplyRecords().hooks(),
    )
    await _finish_stream(tmp_path, journal_store, client, completion, model=model, extra_content=extra_content)
    final_write = homeserver.writes[-1]
    assert _stream_status(final_write) == STREAM_STATUS_COMPLETED
    assert _ai_run(final_write) == {"version": 1, "status": "completed", "model": model, **context}
    if prepared:
        assert extra_content[AI_RUN_METADATA_KEY] == {"version": 1, **context}


# ---------------------------------------------------------------------------
# 3. Agent & team placeholder, streaming, final, budget, cold-cache, switch
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_agent_placeholder_streaming_and_final_metadata_lifecycle(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Agent Thinking... placeholder, streaming edit, and completed final carry early then settled ai_run."""
    gate = asyncio.Event()
    turn = await _setup_turn(
        tmp_path,
        monkeypatch,
        scripts={
            "default": [_gated_answer("Hello ", gate, "world!", metrics=usage(10, 5))],
        },
    )
    expected_model = model_payload(turn.bot.config, "default")

    task = asyncio.create_task(turn.runner.generate_response(_plain_request(_target())))
    try:
        for _ in range(100):
            if any(_stream_status(w) == STREAM_STATUS_STREAMING for w in turn.homeserver.writes):
                break
            await asyncio.sleep(0.01)
        gate.set()
        assert await asyncio.wait_for(task, timeout=10) == Owned()
    finally:
        gate.set()

    placeholder = turn.homeserver.writes[0]
    assert _visible_content(placeholder)["body"] == AGENT_PLACEHOLDER
    assert _stream_status(placeholder) == STREAM_STATUS_PENDING
    _assert_provisional_ai_run(placeholder, expected_model)

    streaming_writes = [w for w in turn.homeserver.writes if _stream_status(w) == STREAM_STATUS_STREAMING]
    assert streaming_writes
    _assert_provisional_ai_run(streaming_writes[0], expected_model)
    for write in streaming_writes[1:]:
        provisional = _assert_provisional_contract(_ai_run(write))
        assert provisional["model"] == expected_model
        if "usage" in provisional:
            assert provisional["usage"]["total_tokens"] == 15

    final_write = turn.homeserver.writes[-1]
    assert _stream_status(final_write) == STREAM_STATUS_COMPLETED
    final_ai_run = _ai_run(final_write)
    assert final_ai_run is not None
    assert final_ai_run["status"] == "completed"
    assert final_ai_run["model"] == expected_model
    assert "run_id" in final_ai_run
    assert "session_id" in final_ai_run
    assert final_ai_run["usage"]["total_tokens"] == 15


@pytest.mark.asyncio
async def test_team_placeholder_streaming_and_final_metadata_lifecycle(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Team Thinking... placeholder, streaming edits, and final carry early then settled ai_run."""
    gate = asyncio.Event()
    turn = await _setup_turn(
        tmp_path,
        monkeypatch,
        scripts={
            "default": [
                calls(tool_call("delegate_task_to_members", "call-1", task="Check")),
                _gated_answer("Consensus ", gate, "reached."),
            ],
            "writer-model": [answer("Writer note.")],
            "checker-model": [answer("Checker note.")],
        },
    )
    expected_model = model_payload(turn.bot.config, "default")

    task = asyncio.create_task(
        turn.runner.generate_team_response_helper(
            _plain_request(_target()),
            member_names=["writer", "checker"],
            team_mode="collaborate",
        ),
    )
    try:
        for _ in range(200):
            if any("Consensus" in str(_visible_content(w).get("body", "")) for w in turn.homeserver.writes):
                break
            await asyncio.sleep(0.01)
        gate.set()
        assert await asyncio.wait_for(task, timeout=10) == Owned()
    finally:
        gate.set()

    placeholder = turn.homeserver.writes[0]
    assert _visible_content(placeholder)["body"] == TEAM_PLACEHOLDER
    assert _stream_status(placeholder) == STREAM_STATUS_PENDING
    _assert_provisional_ai_run(placeholder, expected_model)

    streaming_writes = [w for w in turn.homeserver.writes if _stream_status(w) == STREAM_STATUS_STREAMING]
    assert streaming_writes
    for write in streaming_writes:
        _assert_provisional_ai_run(write, expected_model, expected_tools=1)

    final_write = turn.homeserver.writes[-1]
    assert _stream_status(final_write) == STREAM_STATUS_COMPLETED
    final_ai_run = _ai_run(final_write)
    assert final_ai_run is not None
    assert final_ai_run["status"] == "completed"
    assert final_ai_run["model"] == expected_model
    assert "run_id" in final_ai_run
    assert "session_id" in final_ai_run


@pytest.mark.asyncio
async def test_agent_placeholder_applies_budget_without_double_logging_and_keeps_unbudgeted_cold_cache(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Over-budget agent placeholder uses fallback model, logs fallback once, and passes unbudgeted model to cold-cache."""
    turn = await _setup_turn(
        tmp_path,
        monkeypatch,
        scripts={"cheap": [answer("Budgeted reply.")]},
        budgets=BudgetsConfig(monthly_limit_usd=10.0, fallback_model="cheap"),
    )
    turn.bot.config.models["default"].pricing = ModelPricing(input=5, output=30)
    monkeypatch.setattr(
        turn.bot.orchestrator,
        "_budgets",
        budget_monitor_with_spend(turn.bot.runtime_paths, {_REQUESTER: 15.0}),
    )

    observed_cold_cache_models: list[str] = []
    original_cold_cache = turn.runner._cold_cache_model

    async def spy_cold_cache(
        request: ResponseRequest,
        *,
        runtime_model: TurnModel,
        thread_id: str | None,
    ) -> str:
        observed_cold_cache_models.append(runtime_model.model_name)
        return await original_cold_cache(request, runtime_model=runtime_model, thread_id=thread_id)

    monkeypatch.setattr(turn.runner, "_cold_cache_model", spy_cold_cache)

    with capture_logs() as logs:
        assert await turn.runner.generate_response(_plain_request(_target())) == Owned()

    placeholder = turn.homeserver.writes[0]
    assert _stream_status(placeholder) == STREAM_STATUS_PENDING
    _assert_provisional_ai_run(placeholder, model_payload(turn.bot.config, "cheap"))

    # _cold_cache_model must still receive the pre-budget primary model.
    assert observed_cold_cache_models == ["default"]

    # Budget fallback must be logged exactly once (in prepare_response_runtime, not placeholder resolution).
    fallback_logs = [entry for entry in logs if entry.get("event") == "budget_fallback_applied"]
    assert len(fallback_logs) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("over_budget", [False, True], ids=["within-budget", "over-budget"])
async def test_interactive_selection_acknowledgement_names_the_model_from_its_first_write(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    over_budget: bool,
) -> None:
    """A selection's Thinking... acknowledgement, the placeholder its answer edits, names the answer's budgeted model."""
    model_name = "cheap" if over_budget else "default"
    turn = await _setup_turn(
        tmp_path,
        monkeypatch,
        scripts={model_name: [answer("Selected answer.")]},
        budgets=BudgetsConfig(monthly_limit_usd=10.0, fallback_model="cheap"),
    )
    turn.bot.config.models["default"].pricing = ModelPricing(input=5, output=30)
    monkeypatch.setattr(
        turn.bot.orchestrator,
        "_budgets",
        budget_monitor_with_spend(turn.bot.runtime_paths, {_REQUESTER: 15.0 if over_budget else 0.0}),
    )
    selections = turn.bot._interactive_selections
    selection = InteractiveSelection(
        question_event_id="$question",
        question_text="Proceed?",
        selection_key="1",
        selected_label="Yes",
        selected_value="yes",
        thread_id=None,
    )
    room = MagicMock()
    room.room_id = _ROOM

    with capture_logs() as logs:
        assert await selections._execute_admitted_interactive_selection(
            room,
            selection=selection,
            facts=make_ingress_facts(_REQUESTER, source_kind=INTERACTIVE_SELECTION_SOURCE_KIND),
            source_event_id=_SOURCE,
            response_target=selections._interactive_selection_target(_ROOM, selection),
        )

    writes = turn.homeserver.writes
    expected_model = model_payload(turn.bot.config, model_name)
    assert _visible_content(writes[0])["body"] == AGENT_PLACEHOLDER
    assert _stream_status(writes[0]) == STREAM_STATUS_PENDING
    _assert_provisional_ai_run(writes[0], expected_model)
    # The answer edits the acknowledgement instead of sending a placeholder of its own.
    assert all(write.get("m.relates_to", {}).get("rel_type") == "m.replace" for write in writes[1:])
    assert "Selected answer." in str(_visible_content(writes[-1]).get("body", ""))
    assert _stream_status(writes[-1]) == STREAM_STATUS_COMPLETED
    final_ai_run = _ai_run(writes[-1])
    assert final_ai_run is not None
    assert final_ai_run["status"] == "completed"
    assert final_ai_run["model"] == expected_model
    # The acknowledgement's model resolution logs no budget fallback of its own.
    fallback_logs = [entry for entry in logs if entry.get("event") == "budget_fallback_applied"]
    assert len(fallback_logs) == (1 if over_budget else 0)


@pytest.mark.asyncio
async def test_cold_cache_switch_updates_streaming_model_after_placeholder(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Placeholder uses primary model; once cold-cache switches to cheap, streaming and final edits carry cheap."""
    gate = asyncio.Event()
    turn = await _setup_turn(
        tmp_path,
        monkeypatch,
        scripts={
            "cheap": [_gated_answer("Cheap ", gate, "answer.")],
        },
        cheap_model="cheap",
        cold_cache=ColdCacheConfig(),
        thread_id=_THREAD,
    )
    monkeypatch.setattr("mindroom.response_runner.select_cold_cache_model", AsyncMock(return_value="cheap"))
    stale_ts_ms = int((time.time() - 7200) * 1000)
    request = replace(
        _plain_request(_target(thread_id=_THREAD)),
        thread_history=[
            ResolvedVisibleMessage.synthetic(
                sender="@mindroom_general:localhost",
                body="Earlier reply",
                timestamp=stale_ts_ms,
                event_id="$earlier",
                thread_id=_THREAD,
            ),
        ],
    )

    task = asyncio.create_task(turn.runner.generate_response(request))
    try:
        for _ in range(100):
            if any(_stream_status(w) == STREAM_STATUS_STREAMING for w in turn.homeserver.writes):
                break
            await asyncio.sleep(0.01)
        gate.set()
        assert await asyncio.wait_for(task, timeout=10) == Owned()
    finally:
        gate.set()

    placeholder = turn.homeserver.writes[0]
    _assert_provisional_ai_run(placeholder, model_payload(turn.bot.config, "default"))

    streaming_writes = [w for w in turn.homeserver.writes if _stream_status(w) == STREAM_STATUS_STREAMING]
    assert streaming_writes
    for write in streaming_writes:
        _assert_provisional_ai_run(write, model_payload(turn.bot.config, "cheap"))

    final_ai_run = _ai_run(turn.homeserver.writes[-1])
    assert final_ai_run is not None
    assert final_ai_run["status"] == "completed"
    assert final_ai_run["model"] == model_payload(turn.bot.config, "cheap")


@pytest.mark.asyncio
async def test_mid_turn_switch_thread_model_after_toolcall_updates_streaming_model(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """switch_thread_model(after-toolcall) updates io.mindroom.ai_run.model on subsequent streaming edits."""
    first_attempt_gate = asyncio.Event()
    second_attempt_gate = asyncio.Event()
    first_attempt = calls(
        tool_call("thread_model", "switch-1", action="switch", model_name="large", when="after-toolcall"),
        content="Switching now. ",
    )
    first_attempt.insert(1, Await(first_attempt_gate.wait))  # After the text delta, before the tool call.
    turn = await _setup_turn(
        tmp_path,
        monkeypatch,
        tools=["thread_model"],
        thread_id=_THREAD,
        scripts={
            "default": [first_attempt],
            "large": [_gated_answer("Continuing on large ", second_attempt_gate, "model.")],
        },
    )

    task = asyncio.create_task(turn.runner.generate_response(_plain_request(_target(thread_id=_THREAD))))
    try:
        async with asyncio.timeout(10):
            for text, gate in (("Switching now.", first_attempt_gate), ("Continuing on large", second_attempt_gate)):
                while not any(  # noqa: ASYNC110
                    _stream_status(w) == STREAM_STATUS_STREAMING and text in str(_visible_content(w).get("body", ""))
                    for w in turn.homeserver.writes
                ):
                    await asyncio.sleep(0.01)
                gate.set()
        assert await asyncio.wait_for(task, timeout=10) == Owned()
    finally:
        first_attempt_gate.set()
        second_attempt_gate.set()

    default_model = model_payload(turn.bot.config, "default")
    large_model = model_payload(turn.bot.config, "large")

    # Placeholder and first attempt's streaming writes carry default.
    _assert_provisional_ai_run(turn.homeserver.writes[0], default_model)
    first_streaming = [
        w
        for w in turn.homeserver.writes
        if _stream_status(w) == STREAM_STATUS_STREAMING
        and "Switching now." in str(_visible_content(w).get("body", ""))
        and "Continuing on large" not in str(_visible_content(w).get("body", ""))
    ]
    assert first_streaming
    _assert_provisional_ai_run(first_streaming[0], default_model)

    # Second attempt's streaming writes carry large.
    switched_streaming = [
        w
        for w in turn.homeserver.writes
        if _stream_status(w) == STREAM_STATUS_STREAMING
        and "Continuing on large" in str(_visible_content(w).get("body", ""))
    ]
    assert switched_streaming
    _assert_provisional_ai_run(switched_streaming[0], large_model)

    # Final completed write carries settled large metadata.
    final_ai_run = _ai_run(turn.homeserver.writes[-1])
    assert final_ai_run is not None
    assert final_ai_run["status"] == "completed"
    assert final_ai_run["model"] == large_model


@pytest.mark.asyncio
@pytest.mark.parametrize("reload_during_loop", [False, True], ids=["before-loop", "during-loop"])
async def test_immediate_switch_checks_the_config_the_model_loop_captured(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    reload_during_loop: bool,
) -> None:
    """A reload during preparation is visible to the loop; a later reload cannot replace its destination."""
    switch = tool_call("thread_model", "switch-1", action="switch", model_name="large", when="after-toolcall")
    first_attempt = calls(switch)
    turn = await _setup_turn(
        tmp_path,
        monkeypatch,
        tools=["thread_model"],
        thread_id=_THREAD,
        scripts={"default": [first_attempt, answer("Stayed on default.")], "large": [answer("Switched to large.")]},
    )
    ambient = turn.bot.config
    loop_config = ambient.model_copy(deep=True)
    for config in (ambient, loop_config):
        config.agents["general"].allow_ai_tags = ["local"]
        for model in config.models.values():
            model.tags = ["local"]
    loop_config.models["large"].id = "claude-reloaded"
    turn.models["large"].identity = replace(turn.models["large"].identity, id=loop_config.models["large"].id)

    async def publish_before_loop(
        items: Sequence[EnrichmentItem],
        context: ToolRuntimeContext,
    ) -> tuple[EnrichmentItem, ...]:
        assert context.config is ambient
        turn.bot.orchestrator.config = loop_config
        return await with_room_tree(items, context)

    async def publish_during_loop() -> None:
        # Restore the original destination: a check against the ambient config would now incorrectly accept it.
        turn.bot.orchestrator.config = ambient.model_copy(deep=True)

    monkeypatch.setattr(response_runner, "with_room_tree", publish_before_loop)
    if reload_during_loop:
        turn.models["default"].turns[0] = [Await(publish_during_loop), *first_attempt]

    assert await turn.runner.generate_response(_plain_request(_target(thread_id=_THREAD))) == Owned()
    active = resolve_thread_model_override(turn.bot.runtime_paths, _THREAD, config=turn.bot.config).active
    final = _ai_run(turn.homeserver.writes[-1])
    expected = "default" if reload_during_loop else "large"
    assert final is not None
    assert final["status"] == "completed"
    assert final["model"] == model_payload(loop_config, expected)
    assert len(turn.models["large"].requests) == (0 if reload_during_loop else 1)
    if reload_during_loop:
        assert not active
    else:
        assert active["general"] == "large"


@pytest.mark.asyncio
async def test_mid_turn_switch_to_a_model_that_fails_to_build_reports_the_error_on_that_model(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A switch_thread_model(after-toolcall) whose new model cannot be built ends the reply with that model's error."""
    turn = await _setup_turn(
        tmp_path,
        monkeypatch,
        tools=["thread_model"],
        thread_id=_THREAD,
        # No provider is installed for "large", so building it fails once the turn has resolved it.
        scripts={
            "default": [
                calls(
                    tool_call(
                        "thread_model",
                        "switch-1",
                        action="switch",
                        model_name="large",
                        when="after-toolcall",
                    ),
                    content="Switching now. ",
                ),
            ],
        },
    )

    assert await turn.runner.generate_response(_plain_request(_target(thread_id=_THREAD))) == Owned()

    writes = turn.homeserver.writes
    _assert_provisional_ai_run(writes[0], model_payload(turn.bot.config, "default"))
    for write in writes[:-1]:
        assert _stream_status(write) in {STREAM_STATUS_PENDING, STREAM_STATUS_STREAMING}
        assert "status" not in (_ai_run(write) or {})
    assert "no provider installed for model 'large'" in str(_visible_content(writes[-1]).get("body", ""))
    assert _stream_status(writes[-1]) == STREAM_STATUS_COMPLETED
    final_ai_run = _ai_run(writes[-1])
    assert final_ai_run is not None
    assert final_ai_run["prepared_context"]["tokens"] > 0
    assert final_ai_run["compaction"]["reason"] == "missing_session"
    assert {key: final_ai_run[key] for key in ("version", "status", "model", "error")} == {
        "version": 1,
        "status": "error",
        "model": model_payload(turn.bot.config, "large"),
        "error": {
            "kind": "runtime_error",
            "title": "Reply failed",
            "summary": "no provider installed for model 'large'",
            "retryable": False,
            "fallback": "⚠️ no provider installed for model 'large'",
        },
    }


@pytest.mark.asyncio
async def test_team_attempt_that_fails_to_build_reports_the_error_on_its_resolved_model(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A team attempt names the model it resolved before it builds the team, so a build failure reports that model."""
    turn = await _setup_turn(tmp_path, monkeypatch, scripts={"default": [answer("never called")]})

    def resolve_large(config: Config, paths: RuntimePaths, scope: ModelScope, budget: TurnBudget | None) -> TurnModel:
        return resolve_turn_model(config, paths, replace(scope, explicit="large"), budget)

    with (
        patch("mindroom.teams.envelope.resolve_turn_model", resolve_large),
        patch("mindroom.teams.envelope.build_team_spec", side_effect=RuntimeError("team build boom")),
    ):
        assert (
            await turn.runner.generate_team_response_helper(
                _plain_request(_target()),
                member_names=["writer", "checker"],
                team_mode="collaborate",
            )
            == Owned()
        )

    writes = turn.homeserver.writes
    _assert_provisional_ai_run(writes[0], model_payload(turn.bot.config, "default"))
    for write in writes[:-1]:
        assert _stream_status(write) in {STREAM_STATUS_PENDING, STREAM_STATUS_STREAMING}
        assert "status" not in (_ai_run(write) or {})
    assert "team build boom" in str(_visible_content(writes[-1]).get("body", ""))
    assert _stream_status(writes[-1]) == STREAM_STATUS_COMPLETED
    assert _ai_run(writes[-1]) == {
        "version": 1,
        "status": "error",
        "model": model_payload(turn.bot.config, "large"),
        "error": {
            "kind": "runtime_error",
            "title": "Reply failed",
            "summary": "team build boom",
            "retryable": False,
            "fallback": "[Team (Writer, Checker)] ⚠️ team build boom",
        },
    }


@pytest.mark.asyncio
async def test_provisional_model_never_masks_recorder_run_metadata_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When run_metadata_content is empty, deliver_final preserves recorder.run_metadata and stamps status=completed."""
    turn = await _setup_turn(
        tmp_path,
        monkeypatch,
        streaming=False,
        scripts={"default": [answer("unused")]},
    )
    gateway = unwrap_extracted_collaborator(turn.bot._delivery_gateway)
    target = _target()
    request = _plain_request(target)
    lifecycle = turn.runner.locked.build_lifecycle(request, response_kind="ai")

    async with turn.bot._reply_runtime.span_scope() as slot:
        handle = await turn.bot._reply_runtime.claim(
            sources=request.sources,
            room_id=_ROOM,
            thread_id=None,
            placeholder=AGENT_PLACEHOLDER,
            show_tool_calls=True,
        )
        assert isinstance(handle, SpanHandle)
        slot.handle = handle
        handle.reply_model = model_payload(turn.bot.config, "default")
        placeholder_id = await turn.runner._send_placeholder(
            request,
            history_scope=turn.bot._turn_store.response_history_scope(ResponseAction(kind="individual")),
            execution_identity=turn.runner.deps.tool_runtime.build_execution_identity(
                target=target,
                user_id=request.user_id,
            ),
            placeholder_message=AGENT_PLACEHOLDER,
        )
        assert placeholder_id is not None
        # Simulate final_extra_content() carrying only status-less prepared_history fallback from recorder.run_metadata.
        outcome = await gateway.deliver_final(
            FinalDeliveryRequest(
                target=target,
                existing_event_id=placeholder_id,
                response_text="Final text",
                identity=lifecycle.identity,
                tool_trace=None,
                extra_content={AI_RUN_METADATA_KEY: {"version": 1, "prepared_context": {"tokens": 77}}},
            ),
        )
    assert outcome.is_visible_response
    final_ai_run = _ai_run(turn.homeserver.writes[-1])
    assert final_ai_run == {
        "version": 1,
        "prepared_context": {"tokens": 77},
        "model": model_payload(turn.bot.config, "default"),
        "status": "completed",
    }


@pytest.mark.asyncio
async def test_deliver_final_over_placeholder_with_no_extra_content_writes_terminal_ai_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Finalizing over a placeholder whose span set reply_model never drops io.mindroom.ai_run."""
    turn = await _setup_turn(
        tmp_path,
        monkeypatch,
        streaming=False,
        scripts={"default": [answer("unused")]},
    )
    gateway = unwrap_extracted_collaborator(turn.bot._delivery_gateway)
    target = _target()
    request = _plain_request(target)
    lifecycle = turn.runner.locked.build_lifecycle(request, response_kind="ai")

    async with turn.bot._reply_runtime.span_scope() as slot:
        handle = await turn.bot._reply_runtime.claim(
            sources=request.sources,
            room_id=_ROOM,
            thread_id=None,
            placeholder=AGENT_PLACEHOLDER,
            show_tool_calls=True,
        )
        assert isinstance(handle, SpanHandle)
        slot.handle = handle
        handle.reply_model = model_payload(turn.bot.config, "default")
        placeholder_id = await turn.runner._send_placeholder(
            request,
            history_scope=turn.bot._turn_store.response_history_scope(ResponseAction(kind="individual")),
            execution_identity=turn.runner.deps.tool_runtime.build_execution_identity(
                target=target,
                user_id=request.user_id,
            ),
            placeholder_message=AGENT_PLACEHOLDER,
        )
        assert placeholder_id is not None
        outcome = await gateway.deliver_final(
            FinalDeliveryRequest(
                target=target,
                existing_event_id=placeholder_id,
                response_text="Final text without run metadata",
                identity=lifecycle.identity,
                tool_trace=None,
                extra_content=None,
            ),
        )
    assert outcome.is_visible_response
    assert _stream_status(turn.homeserver.writes[-1]) == STREAM_STATUS_COMPLETED
    assert _ai_run(turn.homeserver.writes[-1]) == {
        "version": 1,
        "status": "completed",
        "model": model_payload(turn.bot.config, "default"),
    }


# ---------------------------------------------------------------------------
# 4. Terminal-note contract tests (stop, error, restart owed note, approval failure)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_terminal_notes_always_carry_terminal_ai_run_status(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Stop/cancel note, error note, and post-crash owed note (handle=None) all carry terminal io.mindroom.ai_run."""
    # (a) User stop / cancel note
    gate = asyncio.Event()
    turn_cancel = await _setup_turn(
        tmp_path / "cancel",
        monkeypatch,
        scripts={"default": [_gated_answer("Working", gate, " more")]},
    )
    cancel_request = replace(_plain_request(_target()), attachment_ids=("att_cancel",))
    cancel_task = asyncio.create_task(turn_cancel.runner.generate_response(cancel_request))
    try:
        writes = turn_cancel.homeserver.writes
        for _ in range(100):
            streamed = next((w for w in writes if _stream_status(w) == STREAM_STATUS_STREAMING), None)
            if streamed is not None:
                break
            await asyncio.sleep(0.01)
        assert streamed is not None
        assert _visible_content(streamed)[ATTACHMENT_IDS_KEY] == ["att_cancel"]
        reply = await turn_cancel.bot.journal_principal().replies.for_sources((_SOURCE,))
        assert reply is not None
        assert reply.event_id is not None
        assert await turn_cancel.bot._user_stop_reconciler.finalize(reply.event_id, 7, room_id=_ROOM)
        await asyncio.wait_for(cancel_task, timeout=10)
    finally:
        gate.set()

    cancel_final = turn_cancel.homeserver.writes[-1]
    assert _stream_status(cancel_final) == STREAM_STATUS_CANCELLED
    assert ACTING_REQUESTER_KEY not in _visible_content(cancel_final)
    assert ATTACHMENT_IDS_KEY not in _visible_content(cancel_final)
    assert _ai_run(cancel_final) == {
        "version": 1,
        "status": "cancelled",
        "model": model_payload(turn_cancel.bot.config, "default"),
    }

    # (b) Error note when stream fails before completing
    turn_error = await _setup_turn(
        tmp_path / "error",
        monkeypatch,
        scripts={"default": [[TextDelta("Partial")]]},
    )

    with patch("mindroom.delivery_gateway.send_streaming_response", side_effect=RuntimeError("boom")):
        await turn_error.runner.generate_response(_plain_request(_target()))

    error_final = turn_error.homeserver.writes[-1]
    assert _stream_status(error_final) == STREAM_STATUS_ERROR
    assert _visible_content(error_final).get("body") == "**[Response interrupted by an error: boom]**"
    assert _ai_run(error_final) == {
        "version": 1,
        "status": "error",
        "model": model_payload(turn_error.bot.config, "default"),
        "error": {
            "kind": "runtime_error",
            "title": "Reply failed",
            "summary": "boom",
            "retryable": False,
            "fallback": "**[Response interrupted by an error: boom]**",
        },
    }

    # (c) Post-crash owed note via settle_reply_debt, without a live span handle.
    turn_owed = await _setup_turn(
        tmp_path / "owed",
        monkeypatch,
        scripts={"default": [answer("unused")]},
    )
    request = _plain_request(_target())
    async with turn_owed.bot._reply_runtime.span_scope() as slot:
        handle = await turn_owed.bot._reply_runtime.claim(
            sources=request.sources,
            room_id=_ROOM,
            thread_id=None,
            placeholder=AGENT_PLACEHOLDER,
            show_tool_calls=True,
        )
        assert isinstance(handle, SpanHandle)
        slot.handle = handle
        handle.reply_model = model_payload(turn_owed.bot.config, "default")
        placeholder_id = await turn_owed.runner._send_placeholder(
            request,
            history_scope=turn_owed.bot._turn_store.response_history_scope(ResponseAction(kind="individual")),
            execution_identity=turn_owed.runner.deps.tool_runtime.build_execution_identity(
                target=_target(),
                user_id=request.user_id,
            ),
            placeholder_message=AGENT_PLACEHOLDER,
        )
        assert placeholder_id is not None
        reply_id = handle.reply_id
        span = handle.span
    # Simulate a crash leaving an owed note on the reply.
    await turn_owed.bot.journal_principal().replies.update(
        reply_id,
        lambda current: rl.dispatch_failed(current, span, error_text="Crash before delivery", now_ns=time.time_ns()),
    )
    assert await turn_owed.bot._delivery_gateway.settle_reply_debt(reply_id)

    owed_write = turn_owed.homeserver.writes[-1]
    assert _stream_status(owed_write) == STREAM_STATUS_ERROR
    assert _ai_run(owed_write) == {"version": 1, "status": "error"}


# ---------------------------------------------------------------------------
# 5. Approval pause, resumed stream_progress, and approval failure note tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("team", "stores_model"),
    [(False, True), (False, False), (True, False)],
    ids=["agent-stored-model", "agent-legacy-no-model", "team-legacy-no-model"],
)
async def test_approval_pause_resumed_stream_progress_and_final_carry_model_metadata(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    echo_tool: None,
    *,
    team: bool,
    stores_model: bool,
) -> None:
    """Approval pause edit, resumed stream_progress edits, and final edit carry model metadata.

    A pause stored without its runtime model, as legacy releases stored it, resumes on the model its entity resolves.
    """
    del echo_tool
    resume_gate = asyncio.Event()
    resumed_answer = _gated_answer("Resumed ", resume_gate, "finished.")
    gated_call = calls(tool_call("echo", "call-1", text="hi"))
    turn = await _setup_turn(
        tmp_path,
        monkeypatch,
        tools=[_ECHO_TOOL],
        scripts=(
            {
                "default": [calls(tool_call("delegate_task_to_members", "delegate-1", task="Check")), resumed_answer],
                "writer-model": [gated_call, answer("Writer note.")],
                "checker-model": [answer("Checker note.")],
            }
            if team
            else {"default": [gated_call, resumed_answer]}
        ),
    )
    # The team's pause is its member's gated call.
    turn.bot.config.agents["writer"].tools = [_ECHO_TOOL]
    turn.bot.config.tool_approval = ToolApprovalConfig(
        rules=[ApprovalRuleConfig(match="echo", action="require_approval")],
    )
    turn.bot.config.background_tool_jobs.enabled = False

    _install_approval_store(turn)
    expected_model = model_payload(turn.bot.config, "default")
    if not stores_model:
        _store_pauses_without_model(turn, monkeypatch)
    request = replace(_plain_request(_target()), attachment_ids=("att_approval",))
    try:
        if team:
            started = turn.runner.generate_team_response_helper(
                request,
                member_names=["writer", "checker"],
                team_mode="collaborate",
            )
        else:
            started = turn.runner.generate_response(request)
        assert await started == Owned()

        expected_tools = 2 if team else 1
        pause_writes = [w for w in turn.homeserver.writes if _stream_status(w) == STREAM_STATUS_APPROVAL_PENDING]
        assert pause_writes
        _assert_provisional_ai_run(pause_writes[-1], expected_model, expected_tools=expected_tools)
        assert ATTACHMENT_IDS_KEY not in _visible_content(pause_writes[-1])

        continuation = await turn.bot.journal_principal().approvals.approval_continuation_for_source(_SOURCE)
        assert continuation is not None
        assert continuation.runtime_model_name == ("default" if stores_model else None)

        resumed_writes = await _approve_and_resume(turn, continuation, resume_gate)
        resumed_streaming = [w for w in resumed_writes if _stream_status(w) == STREAM_STATUS_STREAMING]
        assert resumed_streaming
        for write in resumed_streaming:
            _assert_provisional_ai_run(write, expected_model, expected_tools=expected_tools)
            assert _visible_content(write)[ATTACHMENT_IDS_KEY] == ["att_approval"]

        final_write = resumed_writes[-1]
        assert _stream_status(final_write) == STREAM_STATUS_COMPLETED
        assert _visible_content(final_write)[ATTACHMENT_IDS_KEY] == ["att_approval"]
        assert _visible_content(final_write)[ACTING_REQUESTER_KEY] == _REQUESTER
        final_ai_run = _ai_run(final_write)
        assert final_ai_run is not None
        assert final_ai_run["status"] == "completed"
        assert final_ai_run["model"] == expected_model
    finally:
        await shutdown_approval_runtime()


@pytest.mark.asyncio
@pytest.mark.parametrize("silent", [False, True], ids=["no-parent-create", "silent-parent-edit"])
async def test_approval_pause_propagates_turn_denials(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    echo_tool: None,
    *,
    silent: bool,
) -> None:
    """A real approval pause stamps its create or both layers of its replacement without the PR allowance."""
    del echo_tool
    turn = await _setup_turn(
        tmp_path,
        monkeypatch,
        tools=[_ECHO_TOOL],
        streaming=False,
        scripts={"default": [calls(tool_call("echo", "call-1", text="hi"))]},
    )
    turn.bot.config.tool_approval = ToolApprovalConfig(
        rules=[ApprovalRuleConfig(match="echo", action="require_approval")],
    )
    turn.bot.config.background_tool_jobs.enabled = False
    request = _plain_request(_target())
    envelope = request.response_envelope
    denied = {AUTOMATION_WRITE_CAPABILITY}
    if silent:
        denied.add(SCRIPT_CHECK_WRITE_CAPABILITY)
    else:
        monkeypatch.setattr(turn.runner, "_has_queued_forced_compaction", AsyncMock(return_value=True))
    restrictions = TurnRestrictions(
        frozenset(denied),
        GitHubPRScope("github", _REQUESTER, "general", _ROOM, None, "1" * 64),
    )
    origin = replace(
        envelope.origin,
        restrictions=restrictions,
        source_kind=SILENT_SCHEDULE_SOURCE_KIND if silent else envelope.origin.source_kind,
    )
    request = replace(request, response_envelope=replace(envelope, origin=origin))
    _install_approval_store(turn)
    try:
        assert await turn.runner.generate_response(request) == Owned()
        principal = turn.bot.journal_principal()
        continuation = await principal.approvals.approval_continuation_for_source(_SOURCE)
        assert continuation is not None
        assert continuation.state == "waiting"
        assert continuation.origin.restrictions == restrictions
        reply = await principal.replies.for_event(continuation.response_event_id)
        assert reply is not None
        assert decode_presentation(reply.presentation).turn_restrictions == restrictions.derived()
        [pause] = [write for write in turn.homeserver.writes if _stream_status(write) == STREAM_STATUS_APPROVAL_PENDING]
        assert pause[TURN_RESTRICTIONS_KEY] == {"denied": sorted(denied)}
        if silent:
            assert _stream_status(turn.homeserver.writes[0]) == STREAM_STATUS_PENDING
            assert continuation.response_event_id == "$sent0"
            assert pause["m.relates_to"] == {"rel_type": "m.replace", "event_id": continuation.response_event_id}
            assert pause["m.new_content"][TURN_RESTRICTIONS_KEY] == pause[TURN_RESTRICTIONS_KEY]
        else:
            assert turn.homeserver.writes == [pause]
            assert "m.new_content" not in pause
    finally:
        await shutdown_approval_runtime()


@pytest.mark.asyncio
async def test_capped_approval_resume_blocks_priced_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    echo_tool: None,
) -> None:
    """An approval resume after the requester hits their cap sends zero requests to a priced fallback."""
    from mindroom.budgets.monitor import BudgetMonitor  # noqa: PLC0415
    from mindroom.llm.errors import QUOTA_EXHAUSTED, ProviderError  # noqa: PLC0415
    from mindroom.providers import registry as provider_registry  # noqa: PLC0415
    from tests.budget_helpers import set_month_spend  # noqa: PLC0415

    del echo_tool
    real_build = provider_registry.build_model_provider
    gated_call = calls(tool_call("echo", "call-1", text="hi"))
    quota = ProviderError("quota", provider="openai", status_code=429, code=QUOTA_EXHAUSTED)
    turn = await _setup_turn(
        tmp_path,
        monkeypatch,
        tools=[_ECHO_TOOL],
        budgets=BudgetsConfig(fallback_model="cheap", monthly_limit_usd=10.0),
        scripts={"default": [gated_call, [raising(quota)]], "large": [answer("must not run")]},
    )
    config = turn.bot.config
    config.models["default"] = config.models["default"].model_copy(update={"fallbacks": ["large"]})
    config.models["large"] = config.models["large"].model_copy(
        update={"pricing": ModelPricing(input=5, output=25)},
    )
    config.tool_approval = ToolApprovalConfig(
        rules=[ApprovalRuleConfig(match="echo", action="require_approval")],
    )
    config.background_tool_jobs.enabled = False

    monitor = BudgetMonitor(runtime_paths=runtime_paths_for(config), config_provider=lambda: config)
    monkeypatch.setattr(turn.runner.deps.runtime.orchestrator, "_budgets", monitor)
    monkeypatch.setattr(provider_registry, "build_model_provider", real_build)
    monkeypatch.setattr(
        provider_registry,
        "_build_single_provider",
        lambda _cfg, _paths, ref, **_kw: turn.models[ref],
    )

    _install_approval_store(turn)
    request = _plain_request(_target())
    try:
        assert await turn.runner.generate_response(request) == Owned()
        continuation = await turn.bot.journal_principal().approvals.approval_continuation_for_source(_SOURCE)
        assert continuation is not None

        # Requester crosses cap before approving and resuming.
        set_month_spend(monitor, {_REQUESTER: 15.0})
        await _approve_and_resume(turn, continuation, asyncio.Event())

        assert len(turn.models["default"].requests) == 2
        assert turn.models["large"].requests == []
    finally:
        await shutdown_approval_runtime()


@pytest.mark.asyncio
async def test_approval_failure_note_carries_terminal_ai_run_with_model(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    echo_tool: None,
) -> None:
    """write_approval_failure_note writes terminal io.mindroom.ai_run with status and continuation model."""
    del echo_tool
    turn = await _setup_turn(
        tmp_path,
        monkeypatch,
        tools=[_ECHO_TOOL],
        scripts={"default": [calls(tool_call("echo", "call-1", text="hi"))]},
    )
    turn.bot.config.tool_approval = ToolApprovalConfig(
        rules=[ApprovalRuleConfig(match="echo", action="require_approval")],
    )
    turn.bot.config.background_tool_jobs.enabled = False

    _install_approval_store(turn)
    try:
        assert await turn.runner.generate_response(_plain_request(_target())) == Owned()
        continuation = await turn.bot.journal_principal().approvals.approval_continuation_for_source(_SOURCE)
        assert continuation is not None
        gateway = unwrap_extracted_collaborator(turn.bot._delivery_gateway)
        assert await gateway.write_approval_failure_note(
            continuation.response_event_id,
            approval_id=continuation.approval_id,
            note=NoteKind.ERROR,
            text="Approval timed out.",
            target=continuation_target(continuation),
            model_name=continuation.runtime_model_name,
        )
        note_write = turn.homeserver.writes[-1]
        assert _stream_status(note_write) == STREAM_STATUS_ERROR
        assert _ai_run(note_write) == {
            "version": 1,
            "status": "error",
            "model": model_payload(turn.bot.config, "default"),
            "tools": {"count": 1},
        }
    finally:
        await shutdown_approval_runtime()


@pytest.mark.asyncio
async def test_approval_failure_note_prefers_live_span_model_over_stale_continuation_model(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    echo_tool: None,
) -> None:
    """When a live span exists for the reply and switched models, approval failure note uses the span's model."""
    del echo_tool
    turn = await _setup_turn(
        tmp_path,
        monkeypatch,
        tools=[_ECHO_TOOL],
        scripts={"default": [calls(tool_call("echo", "call-1", text="hi"))]},
    )
    turn.bot.config.tool_approval = ToolApprovalConfig(
        rules=[ApprovalRuleConfig(match="echo", action="require_approval")],
    )
    turn.bot.config.background_tool_jobs.enabled = False

    _install_approval_store(turn)
    try:
        assert await turn.runner.generate_response(_plain_request(_target())) == Owned()
        continuation = await turn.bot.journal_principal().approvals.approval_continuation_for_source(_SOURCE)
        assert continuation is not None
        assert continuation.runtime_model_name == "default"
        reply = await turn.bot.journal_principal().replies.for_event(continuation.response_event_id)
        assert reply is not None
        span = await turn.bot.journal_principal().replies.span(reply.last_span_id)
        assert span is not None

        gateway = unwrap_extracted_collaborator(turn.bot._delivery_gateway)
        live_handle = SpanHandle(
            runtime=turn.bot._reply_runtime,
            span=span,
            reply=reply,
            base=Presentation(placeholder=AGENT_PLACEHOLDER, show_tool_calls=True),
            reply_model=model_payload(turn.bot.config, "large"),
        )
        async with turn.bot._reply_runtime.span_scope() as slot:
            slot.handle = live_handle
            assert await gateway.write_approval_failure_note(
                continuation.response_event_id,
                approval_id=continuation.approval_id,
                note=NoteKind.ERROR,
                text="Switched model failed.",
                target=continuation_target(continuation),
                model_name=continuation.runtime_model_name,
            )
        note_write = turn.homeserver.writes[-1]
        assert _stream_status(note_write) == STREAM_STATUS_ERROR
        assert _ai_run(note_write) == {
            "version": 1,
            "status": "error",
            "model": model_payload(turn.bot.config, "large"),
        }
    finally:
        await shutdown_approval_runtime()


@pytest.mark.asyncio
async def test_provider_failure_after_tool_approval_emits_structured_ai_run_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    echo_tool: None,
) -> None:
    """A provider exception during an approval resume emits structured io.mindroom.ai_run['error'] and friendly text."""
    del echo_tool
    secret = "sk-" + "live" + "-secret1234567890"
    resume_gate = asyncio.Event()

    async def fail_with_provider_error() -> None:
        await resume_gate.wait()
        message = f"upstream gateway failed with {secret}"
        raise ProviderUnavailable(message, provider="openrouter", status_code=503)

    turn = await _setup_turn(
        tmp_path,
        monkeypatch,
        tools=[_ECHO_TOOL],
        scripts={
            "default": [
                calls(tool_call("echo", "call-1", text="hi")),
                [Await(fail_with_provider_error)],
            ],
        },
    )
    turn.bot.config.tool_approval = ToolApprovalConfig(
        rules=[ApprovalRuleConfig(match="echo", action="require_approval")],
    )
    turn.bot.config.background_tool_jobs.enabled = False

    _install_approval_store(turn)
    try:
        assert await turn.runner.generate_response(_plain_request(_target())) == Owned()
        continuation = await turn.bot.journal_principal().approvals.approval_continuation_for_source(_SOURCE)
        assert continuation is not None

        resumed_writes = await _approve_and_resume(turn, continuation, resume_gate)
        assert resumed_writes
        final_write = resumed_writes[-1]
        assert _stream_status(final_write) == STREAM_STATUS_ERROR
        assert _ai_run(final_write) == {
            "version": 1,
            "status": "error",
            "model": model_payload(turn.bot.config, "default"),
            "tools": {"count": 1},
            "error": {
                "kind": "provider_unavailable",
                "title": "OpenRouter unavailable (503)",
                "summary": "Primary could not complete the reply. Try again shortly.",
                "detail": "upstream gateway failed with [redacted]",
                "status_code": 503,
                "provider": "OpenRouter",
                "retryable": True,
                "action": "continue",
                "fallback": "⚠️ OpenRouter unavailable (503) — Primary could not complete the reply. Try again shortly.",
            },
        }
        visible_body = str(_visible_content(final_write).get("body", ""))
        assert (
            "⚠️ OpenRouter unavailable (503) — Primary could not complete the reply. Try again shortly." in visible_body
        )
        assert secret not in visible_body
        assert "***redacted***" not in visible_body
    finally:
        await shutdown_approval_runtime()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("note_kind", "expected_stream_status", "expected_ai_run_status"),
    [
        pytest.param(NoteKind.CANCELLED, STREAM_STATUS_CANCELLED, "cancelled", id="cancelled"),
        pytest.param(NoteKind.RESTART, STREAM_STATUS_ERROR, "error", id="restart"),
    ],
)
async def test_approval_cancellation_and_restart_notes_omit_structured_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    echo_tool: None,
    note_kind: NoteKind,
    expected_stream_status: str,
    expected_ai_run_status: str,
) -> None:
    """Cancellation and restart approval notes never emit io.mindroom.ai_run['error']."""
    del echo_tool
    turn = await _setup_turn(
        tmp_path,
        monkeypatch,
        tools=[_ECHO_TOOL],
        scripts={"default": [calls(tool_call("echo", "call-1", text="hi"))]},
    )
    turn.bot.config.tool_approval = ToolApprovalConfig(
        rules=[ApprovalRuleConfig(match="echo", action="require_approval")],
    )
    turn.bot.config.background_tool_jobs.enabled = False

    _install_approval_store(turn)
    try:
        assert await turn.runner.generate_response(_plain_request(_target())) == Owned()
        continuation = await turn.bot.journal_principal().approvals.approval_continuation_for_source(_SOURCE)
        assert continuation is not None
        gateway = unwrap_extracted_collaborator(turn.bot._delivery_gateway)
        assert await gateway.write_approval_failure_note(
            continuation.response_event_id,
            approval_id=continuation.approval_id,
            note=note_kind,
            text="",
            target=continuation_target(continuation),
            model_name=continuation.runtime_model_name,
            error_info={"kind": "runtime_error", "title": "Reply failed", "summary": "ignored", "retryable": False},
        )
        note_write = turn.homeserver.writes[-1]
        assert _stream_status(note_write) == expected_stream_status
        assert _ai_run(note_write) == {
            "version": 1,
            "status": expected_ai_run_status,
            "model": model_payload(turn.bot.config, "default"),
            "tools": {"count": 1},
        }
    finally:
        await shutdown_approval_runtime()


# ---------------------------------------------------------------------------
# 6. Rejected team regeneration and handled FailedReply without metadata builder
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_rejected_team_regeneration_seals_terminal_ai_run_without_stale_model(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A team-rejection regeneration editing an earlier reply seals terminal ai_run with no stale model."""
    turn = await _setup_turn(
        tmp_path,
        monkeypatch,
        streaming=False,
        scripts={"default": [answer("Original reply.")]},
    )
    assert await turn.runner.generate_response(_plain_request(_target())) == Owned()
    reply = await turn.bot.journal_principal().replies.for_sources((_SOURCE,))
    assert reply is not None
    assert reply.event_id is not None
    original_event_id = reply.event_id
    original_ai_run = _ai_run(turn.homeserver.writes[-1])
    assert original_ai_run is not None
    assert original_ai_run["model"] == model_payload(turn.bot.config, "default")

    await turn.bot.journal_principal().admit(
        InboundEvent(
            event_id="$edit1",
            room_id=_ROOM,
            thread_id=None,
            kind=EventKind.MESSAGE,
            event_class=EventClass.ACTIONABLE,
            sender=_REQUESTER,
            origin_server_ts=2,
            source={},
        ),
    )
    base_request = _plain_request(_target())
    regen_request = replace(
        base_request,
        sources=ResponseSources(pending_event_ids=("$edit1",), logical_source_event_ids=(_SOURCE,)),
        response_envelope=replace(base_request.response_envelope, source_event_id="$edit1"),
        correlation_id="$edit1",
        existing_event_id=original_event_id,
        edit_regeneration=True,
    )
    writes_before = len(turn.homeserver.writes)
    assert (
        await turn.runner.deliver_fixed_reply(
            regen_request,
            FixedReply("Team cannot run for this regeneration."),
        )
        == Owned()
    )
    rejection_writes = turn.homeserver.writes[writes_before:]
    assert len(rejection_writes) == 1
    rejection_edit = rejection_writes[0]
    assert rejection_edit.get("m.relates_to") == {"rel_type": "m.replace", "event_id": original_event_id}
    assert _stream_status(rejection_edit) == STREAM_STATUS_COMPLETED
    assert _ai_run(rejection_edit) == {"version": 1, "status": "completed"}


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [True, False], ids=["streamed", "collected"])
async def test_handled_failed_reply_without_metadata_builder_reports_error_ai_run_status(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    streaming: bool,
) -> None:
    """Preparation failure yielding FailedReply with build_run_metadata=None sets ai_run.status='error' on the final write alone."""
    turn = await _setup_turn(
        tmp_path,
        monkeypatch,
        streaming=streaming,
        scripts={"default": [answer("never called")]},
    )
    model = model_payload(turn.bot.config, "default")

    with patch("mindroom.ai._prepare_agent_run_context", side_effect=RuntimeError("prep boom")):
        assert await turn.runner.generate_response(_plain_request(_target())) == Owned()

    writes = turn.homeserver.writes
    assert "prep boom" in str(_visible_content(writes[-1]).get("body", ""))
    assert _ai_run(writes[-1]) == {
        "version": 1,
        "status": "error",
        "model": model,
        "error": {
            "kind": "runtime_error",
            "title": "Reply failed",
            "summary": "prep boom",
            "retryable": False,
            "fallback": "⚠️ prep boom",
        },
    }
    _assert_only_final_write_reports_error(writes, model)
    if streaming:
        # The failure text reaches the room in a progress edit, after the turn settled its error metadata.
        assert any("prep boom" in str(_visible_content(write).get("body", "")) for write in writes[1:-1])


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [True, False], ids=["streamed", "collected"])
async def test_cleanup_failure_after_a_completed_run_keeps_its_published_run_metadata(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    streaming: bool,
) -> None:
    """A turn whose cleanup fails after its run published its metadata keeps the run's id, usage, and cost."""
    turn = await _setup_turn(
        tmp_path,
        monkeypatch,
        streaming=streaming,
        scripts={"default": [answer("All done.", usage(10, 5))]},
    )
    default = turn.bot.config.models["default"]
    default.pricing = ModelPricing(input=5, output=30)
    # The run records its usage under the identity its config prices.
    turn.models["default"].identity = model_identity(default)

    with patch("mindroom.response_turn.CliTurnLifetime.retire_attempt", side_effect=RuntimeError("cleanup boom")):
        assert await turn.runner.generate_response(_plain_request(_target())) == Owned()

    writes = turn.homeserver.writes
    for write in writes[:-1]:
        assert _stream_status(write) in {STREAM_STATUS_PENDING, STREAM_STATUS_STREAMING}
        assert "status" not in (_ai_run(write) or {})
    assert "cleanup boom" in str(_visible_content(writes[-1]).get("body", ""))
    assert _stream_status(writes[-1]) == STREAM_STATUS_COMPLETED
    final_ai_run = _ai_run(writes[-1])
    assert final_ai_run is not None
    assert final_ai_run["version"] == 1
    assert final_ai_run["status"] == "error"
    assert final_ai_run["model"]["config"] == "default"
    assert final_ai_run["run_id"]
    assert final_ai_run["session_id"]
    assert final_ai_run["usage"]["total_tokens"] == 15
    assert float(final_ai_run["cost"]["usd"]) > 0


@pytest.mark.asyncio
async def test_collected_failure_after_preparation_keeps_prepared_context_and_compaction(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A collected turn failing after preparation with no run record keeps its diagnostics beside status='error'."""
    turn = await _setup_turn(
        tmp_path,
        monkeypatch,
        streaming=False,
        scripts={"default": [answer("never called")]},
    )
    prepared: list[dict[str, Any]] = []

    def record_prepared_history(prepared_history: PreparedHistoryState) -> dict[str, Any]:
        prepared.append(build_prepared_history_metadata_content(prepared_history))
        return prepared[-1]

    async def failing_attempt(**_kwargs: object) -> AsyncIterator[str]:
        msg = "post-prep boom"
        raise RuntimeError(msg)
        yield ""

    with (
        patch("mindroom.ai.build_prepared_history_metadata_content", side_effect=record_prepared_history),
        patch("mindroom.ai._stream_agent_attempt_chunks", failing_attempt),
    ):
        assert await turn.runner.generate_response(_plain_request(_target())) == Owned()

    assert len(prepared) == 1
    prepared_ai_run = prepared[0][AI_RUN_METADATA_KEY]
    assert prepared_ai_run["prepared_context"]["tokens"] > 0
    assert prepared_ai_run["compaction"]["decision"] == "none"
    final_write = turn.homeserver.writes[-1]
    assert "post-prep boom" in str(_visible_content(final_write).get("body", ""))
    assert _stream_status(final_write) == STREAM_STATUS_COMPLETED
    assert _ai_run(final_write) == {
        **prepared_ai_run,
        "status": "error",
        "model": model_payload(turn.bot.config, "default"),
        "error": {
            "kind": "runtime_error",
            "title": "Reply failed",
            "summary": "post-prep boom",
            "retryable": False,
            "fallback": "⚠️ post-prep boom",
        },
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("with_model", [True, False], ids=["with-model", "without-model"])
async def test_streaming_response_failed_reply_chunk_sets_error_ai_run_status(
    tmp_path: Path,
    journal_store: EventJournalStore,
    *,
    with_model: bool,
) -> None:
    """A FailedReply stream reports ai_run.status='error' on its final write alone, though the turn settled it earlier."""
    config = _config(tmp_path)
    config.defaults.streaming.update_interval = 0.0
    config.defaults.streaming.min_update_interval = 0.0
    config.defaults.streaming.max_idle = 0.0
    client = make_matrix_client_mock(user_id="@mindroom_general:localhost")
    homeserver = _Homeserver()
    client.room_send = AsyncMock(side_effect=homeserver.room_send)
    records = FakeReplyRecords()
    model = model_payload(config, "default") if with_model else None
    run_metadata_content: dict[str, Any] = {}

    async def chunks() -> AsyncIterator[str | FailedReply]:
        yield "Partial answer."
        await asyncio.sleep(0.02)
        # The turn driver settles the failure's error metadata before it yields the reply.
        run_metadata_content.update(build_terminal_note_ai_run_metadata_content("error", model=model))
        yield FailedReply("\n\n[general] ⚠️ Error: prep failed", RuntimeError("prep failed"))
        await asyncio.sleep(0.02)

    completion = await send_streaming_response(
        client,
        MessageTarget.resolve(_ROOM, None, None, room_mode=True),
        config,
        runtime_paths_for(config),
        chunks(),
        provenance=UNRESTRICTED_OUTPUT,
        extra_content=run_metadata_content,
        active_model=(lambda: model) if with_model else None,
        **records.hooks(),
    )
    await _finish_stream(
        tmp_path,
        journal_store,
        client,
        completion,
        model=model,
        extra_content=run_metadata_content,
    )
    writes = homeserver.writes
    expected: dict[str, Any] = {
        "version": 1,
        "status": "error",
        "error": {
            "kind": "runtime_error",
            "title": "Reply failed",
            "summary": "prep failed",
            "retryable": False,
            "fallback": "[general] ⚠️ Error: prep failed",
        },
    }
    if model is not None:
        expected["model"] = model
    assert _ai_run(writes[-1]) == expected
    _assert_only_final_write_reports_error(writes, model)
    # A progress edit showed the failure after the error metadata settled, and stayed status-less.
    assert any("prep failed" in str(_visible_content(write).get("body", "")) for write in writes[:-1])


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [True, False], ids=["streamed", "collected"])
async def test_full_run_stream_stalled_emits_structured_ai_run_error_and_omits_agent_prefix(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    streaming: bool,
) -> None:
    """A full-run stream stall emits structured ai_run.error with model display name and clean own-user copy."""
    stall = ProviderUnavailable(
        "Model stream stalled: no provider event for 300s",
        provider="OpenRouter",
        status_code=504,
        code=STREAM_STALLED,
    )
    turn = await _setup_turn(
        tmp_path,
        monkeypatch,
        streaming=streaming,
        scripts={"default": [[raising(stall)]]},
    )

    assert await turn.runner.generate_response(_plain_request(_target())) == Owned()

    writes = turn.homeserver.writes
    final_body = str(_visible_content(writes[-1]).get("body", ""))
    assert final_body == "⚠️ Primary stopped responding — OpenRouter sent no data for 5 min."
    assert not final_body.startswith("[general]")
    final_ai_run = _ai_run(writes[-1])
    assert final_ai_run is not None
    assert final_ai_run["status"] == "error"
    assert final_ai_run["run_id"]
    assert final_ai_run["error"] == {
        "kind": "stream_stalled",
        "title": "Primary stopped responding",
        "summary": "OpenRouter sent no data for 5 min.",
        "detail": "Model stream stalled: no provider event for 300s",
        "code": STREAM_STALLED,
        "status_code": 504,
        "provider": "OpenRouter",
        "retryable": True,
        "action": "continue",
        "fallback": "⚠️ Primary stopped responding — OpenRouter sent no data for 5 min.",
    }
    _assert_only_final_write_reports_error(writes, model_payload(turn.bot.config, "default"))


@pytest.mark.asyncio
async def test_streaming_response_failed_reply_without_extra_content_populates_ai_run_error(
    tmp_path: Path,
    journal_store: EventJournalStore,
) -> None:
    """A FailedReply stream with no caller metadata collector still emits terminal ai_run.error on its final write."""
    config = _config(tmp_path)
    config.defaults.streaming.update_interval = 0.0
    config.defaults.streaming.min_update_interval = 0.0
    config.defaults.streaming.max_idle = 0.0
    client = make_matrix_client_mock(user_id="@mindroom_general:localhost")
    homeserver = _Homeserver()
    client.room_send = AsyncMock(side_effect=homeserver.room_send)
    records = FakeReplyRecords()
    model = model_payload(config, "default")
    stall = ProviderUnavailable(
        "Model stream stalled: no provider event for 300s",
        provider="OpenRouter",
        status_code=504,
        code=STREAM_STALLED,
    )

    async def chunks() -> AsyncIterator[str | FailedReply]:
        yield "Partial answer."
        await asyncio.sleep(0.02)
        yield FailedReply(
            "\n\n⚠️ Primary stopped responding — OpenRouter sent no data for 5 min.",
            stall,
        )

    completion = await send_streaming_response(
        client,
        MessageTarget.resolve(_ROOM, None, None, room_mode=True),
        config,
        runtime_paths_for(config),
        chunks(),
        provenance=UNRESTRICTED_OUTPUT,
        extra_content=None,
        active_model=lambda: model,
        **records.hooks(),
    )

    await _finish_stream(
        tmp_path,
        journal_store,
        client,
        completion,
        model=model,
    )
    writes = homeserver.writes
    assert _ai_run(writes[-1]) == {
        "version": 1,
        "status": "error",
        "model": model,
        "error": {
            "kind": "stream_stalled",
            "title": "Primary stopped responding",
            "summary": "OpenRouter sent no data for 5 min.",
            "detail": "Model stream stalled: no provider event for 300s",
            "code": STREAM_STALLED,
            "status_code": 504,
            "provider": "OpenRouter",
            "retryable": True,
            "action": "continue",
            "fallback": "⚠️ Primary stopped responding — OpenRouter sent no data for 5 min.",
        },
    }
    _assert_only_final_write_reports_error(writes, model)


@pytest.mark.asyncio
async def test_streaming_response_empty_failed_reply_omits_error_fallback(
    tmp_path: Path,
    journal_store: EventJournalStore,
) -> None:
    """An empty FailedReply omits io.mindroom.ai_run.error.fallback instead of synthesizing plain_text."""
    config = _config(tmp_path)
    config.defaults.streaming.update_interval = 0.0
    config.defaults.streaming.min_update_interval = 0.0
    config.defaults.streaming.max_idle = 0.0
    client = make_matrix_client_mock(user_id="@mindroom_general:localhost")
    homeserver = _Homeserver()
    client.room_send = AsyncMock(side_effect=homeserver.room_send)
    records = FakeReplyRecords()
    model = model_payload(config, "default")
    stall = ProviderUnavailable(
        "Model stream stalled: no provider event for 300s",
        provider="OpenRouter",
        status_code=504,
        code=STREAM_STALLED,
    )

    async def chunks() -> AsyncIterator[str | FailedReply]:
        yield "Partial answer."
        await asyncio.sleep(0.02)
        yield FailedReply("", stall)

    completion = await send_streaming_response(
        client,
        MessageTarget.resolve(_ROOM, None, None, room_mode=True),
        config,
        runtime_paths_for(config),
        chunks(),
        provenance=UNRESTRICTED_OUTPUT,
        extra_content=None,
        active_model=lambda: model,
        **records.hooks(),
    )

    await _finish_stream(
        tmp_path,
        journal_store,
        client,
        completion,
        model=model,
    )
    writes = homeserver.writes
    assert _visible_content(writes[-1]).get("body") == "Partial answer."
    assert _ai_run(writes[-1]) == {
        "version": 1,
        "status": "error",
        "model": model,
        "error": {
            "kind": "stream_stalled",
            "title": "Primary stopped responding",
            "summary": "OpenRouter sent no data for 5 min.",
            "detail": "Model stream stalled: no provider event for 300s",
            "code": STREAM_STALLED,
            "status_code": 504,
            "provider": "OpenRouter",
            "retryable": True,
            "action": "continue",
        },
    }
    _assert_only_final_write_reports_error(writes, model)


@pytest.mark.asyncio
async def test_team_run_failure_emits_structured_ai_run_error_with_model_label(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A failed team turn populates io.mindroom.ai_run.error with the resolved team model display name."""
    stall = ProviderUnavailable(
        "Model stream stalled: no provider event for 300s",
        provider="OpenRouter",
        status_code=504,
        code=STREAM_STALLED,
    )
    turn = await _setup_turn(
        tmp_path,
        monkeypatch,
        streaming=True,
        scripts={"default": [[raising(stall)]]},
    )

    assert (
        await turn.runner.generate_team_response_helper(
            _plain_request(_target()),
            member_names=["writer", "checker"],
            team_mode="collaborate",
        )
        == Owned()
    )

    writes = turn.homeserver.writes
    final_body = str(_visible_content(writes[-1]).get("body", ""))
    assert final_body == ("[Team (Writer, Checker)] ⚠️ Primary stopped responding — OpenRouter sent no data for 5 min.")
    final_ai_run = _ai_run(writes[-1])
    assert final_ai_run is not None
    assert final_ai_run["status"] == "error"
    assert final_ai_run["error"] == {
        "kind": "stream_stalled",
        "title": "Primary stopped responding",
        "summary": "OpenRouter sent no data for 5 min.",
        "detail": "Model stream stalled: no provider event for 300s",
        "code": STREAM_STALLED,
        "status_code": 504,
        "provider": "OpenRouter",
        "retryable": True,
        "action": "continue",
        "fallback": "[Team (Writer, Checker)] ⚠️ Primary stopped responding — OpenRouter sent no data for 5 min.",
    }
    _assert_only_final_write_reports_error(writes, model_payload(turn.bot.config, "default"))


@pytest.mark.asyncio
async def test_delivery_gateway_error_notes_override_fallback_with_rendered_note_text(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    echo_tool: None,
) -> None:
    """Owed and approval NoteKind.ERROR rows override stale error.fallback with the rendered note text."""
    del echo_tool
    stale_error = {
        "kind": "runtime_error",
        "title": "Reply failed",
        "summary": "boom",
        "retryable": False,
        "fallback": "stale fallback",
    }

    # (a) Approval NoteKind.ERROR overrides stale fallback with the rendered approval note text.
    turn = await _setup_turn(
        tmp_path / "approval",
        monkeypatch,
        tools=[_ECHO_TOOL],
        scripts={"default": [calls(tool_call("echo", "call-1", text="hi"))]},
    )
    turn.bot.config.tool_approval = ToolApprovalConfig(
        rules=[ApprovalRuleConfig(match="echo", action="require_approval")],
    )
    turn.bot.config.background_tool_jobs.enabled = False
    _install_approval_store(turn)
    try:
        assert await turn.runner.generate_response(_plain_request(_target())) == Owned()
        continuation = await turn.bot.journal_principal().approvals.approval_continuation_for_source(_SOURCE)
        assert continuation is not None
        gateway = unwrap_extracted_collaborator(turn.bot._delivery_gateway)
        assert await gateway.write_approval_failure_note(
            continuation.response_event_id,
            approval_id=continuation.approval_id,
            note=NoteKind.ERROR,
            text="Rendered approval error note.",
            target=continuation_target(continuation),
            model_name=continuation.runtime_model_name,
            error_info=stale_error,
        )
        approval_write = turn.homeserver.writes[-1]
        assert "Rendered approval error note." in str(_visible_content(approval_write).get("body", ""))
        assert (_ai_run(approval_write) or {})["error"] == {**stale_error, "fallback": "Rendered approval error note."}
    finally:
        await shutdown_approval_runtime()

    # (b) Owed NoteKind.ERROR overrides stale fallback with the rendered owed note text.
    turn_owed = await _setup_turn(tmp_path / "owed", monkeypatch, scripts={"default": [answer("unused")]})
    request = _plain_request(_target())
    async with turn_owed.bot._reply_runtime.span_scope() as slot:
        handle = await turn_owed.bot._reply_runtime.claim(
            sources=request.sources,
            room_id=_ROOM,
            thread_id=None,
            placeholder=AGENT_PLACEHOLDER,
            show_tool_calls=True,
        )
        assert isinstance(handle, SpanHandle)
        slot.handle = handle
        await turn_owed.runner._send_placeholder(
            request,
            history_scope=turn_owed.bot._turn_store.response_history_scope(ResponseAction(kind="individual")),
            execution_identity=turn_owed.runner.deps.tool_runtime.build_execution_identity(
                target=_target(),
                user_id=request.user_id,
            ),
            placeholder_message=AGENT_PLACEHOLDER,
        )
        reply_id, span = handle.reply_id, handle.span
    await turn_owed.bot.journal_principal().replies.update(
        reply_id,
        lambda current: rl.dispatch_failed(
            current,
            span,
            error_text="Rendered owed error note.",
            error_info=stale_error,
            now_ns=time.time_ns(),
        ),
    )
    assert await turn_owed.bot._delivery_gateway.settle_reply_debt(reply_id)
    owed_write = turn_owed.homeserver.writes[-1]
    assert _visible_content(owed_write).get("body") == "Rendered owed error note."
    assert (_ai_run(owed_write) or {})["error"] == {**stale_error, "fallback": "Rendered owed error note."}
