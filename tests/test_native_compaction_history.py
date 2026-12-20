"""Native checkpoints participate in history planning without replacing stored runs."""

from __future__ import annotations

import asyncio
import base64
import json
import random
import threading
from contextlib import contextmanager
from dataclasses import replace
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any
from unittest.mock import AsyncMock, Mock

import httpx
import pytest
from structlog.testing import capture_logs

from mindroom.agent_loop.model_loop import LoopHooks
from mindroom.config.agent import TeamConfig
from mindroom.config.models import CompactionConfig, CompactionOverrideConfig, ModelConfig
from mindroom.config.resolution import entity_model_name
from mindroom.history import native_checkpoint
from mindroom.history.compaction import ConversationChangedError
from mindroom.history.idle_compaction import compact_idle_scope
from mindroom.history.mid_turn_compaction import mid_turn_compaction_hook
from mindroom.history.native import (
    configure_native_history,
    native_history_route,
    restore_native_history,
    with_native_history,
)
from mindroom.history.policy import resolve_history_preparation_inputs
from mindroom.history.replay import compaction_marker
from mindroom.history.request_messages import TurnMessages, replayed_history, scope_history_messages
from mindroom.history.request_size import RequestSizer, request_sizer
from mindroom.history.runtime import (
    _ScopeCompactionLifecycleResult,
    finalize_history_preparation,
    prepare_scope_history,
)
from mindroom.history.session_context import ScopeSessionContext
from mindroom.history.storage import persist_native_after_checkpoint, read_scope_state
from mindroom.history.summarizer import SummaryModel, summarize_chunk
from mindroom.history.summary_call import (
    CompactionDeadline,
    CompactionSummaryIncompleteError,
    SummaryBudgetExceededError,
)
from mindroom.history.summary_message import compaction_summary_message
from mindroom.history.types import (
    CompactionLifecycleFailure,
    CompactionLifecycleStart,
    CompactionOutcome,
    HistoryScope,
    ScopeSummary,
    with_force_compaction,
)
from mindroom.history.warm_frames import remember_fork_frame, warm_frame_key
from mindroom.hooks.decorators import hook
from mindroom.hooks.registry import HookRegistry
from mindroom.hooks.types import EVENT_COMPACTION_AFTER, EVENT_COMPACTION_BEFORE
from mindroom.llm.errors import ModelSafeguardRefusal
from mindroom.llm.message_meta import EMPTY_META, MessageMeta
from mindroom.llm.messages import Message
from mindroom.llm.provider import ModelRequest, NativeCompactionReplay, complete
from mindroom.llm.runs import RunStatus
from mindroom.llm.usage import MessageMetrics, TokenCounts
from mindroom.native_compaction import (
    AFTER_CHECKPOINT_KEY,
    _NativeReplay,
    after_checkpoint_items,
    checkpoint_items,
    extract_native_checkpoint,
    iter_readable_checkpoints,
    native_replay,
    replay_basis,
    request_replay_basis,
)
from mindroom.providers.anthropic.native_compaction import native_replay_messages_for_route
from mindroom.providers.assistant_turn import _stamp_model
from mindroom.providers.claude_wire_blocks import CLAUDE_BLOCKS_KEY
from mindroom.providers.openai.responses_wire import _responses_replay, conversation_digest
from mindroom.providers.registry import build_model_provider
from mindroom.run_storage import RunStorage
from mindroom.session_storage import summary_rows
from mindroom.session_storage.agent_storage import create_agent_state_storage, create_state_storage
from mindroom.session_storage.schema import quote_identifier
from mindroom.tool_system.runtime_context import tool_runtime_context
from tests.agent_loop.helpers import run_loop, spec
from tests.fakes.scripted_model import Await, tool_call
from tests.fakes.summary_model import summary_model, summary_steps
from tests.history_helpers import (
    RecordingCompactionLifecycle,
    _completed_run,
    _completed_team_run,
    _hook_runtime_context,
    _make_config,
    _plugin,
    _session,
    _summarizer,
    _team_session,
    compact_runs,
    completed_outcome,
    record_native_checkpoint,
    stamp_request_identity,
)
from tests.providers.anthropic_family_support import (
    claude_message,
    isolated_provider_environment,
    native_settings,
    provider_for,
    route_provider,
    sse_reply,
)
from tests.providers.bare_adapter import bare_adapter
from tests.providers.golden_support import Wire, sse_response, streamed_reply
from tests.providers.openai_family_support import openai_family_adapter, responses_adapter
from tests.runtime_fixture_helpers import runtime_paths_for
from tests.support.sessions import seed_session
from tests.support.turn_mocks import install_model_providers
from tests.support.turn_preparation import request_frame

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence
    from pathlib import Path

    from mindroom.config.main import Config
    from mindroom.history.request_size import RequestFrame, RequestSize
    from mindroom.history.runtime import PreparedScopeHistory
    from mindroom.history.types import (
        CompactionLifecycle,
        HistoryPreparationInputs,
        NativeHistory,
        PreparedHistoryState,
    )
    from mindroom.hooks.context import CompactionHookContext
    from mindroom.llm.provider import ModelProvider
    from mindroom.llm.runs import RunRecord
    from mindroom.providers.anthropic.messages import ClaudeProvider
    from mindroom.providers.openai.responses import ResponsesAdapter
    from mindroom.session_storage.store import ConversationStore
    from mindroom.session_storage.types import ConversationSession
    from tests.providers.golden_support import SentRequest

_SCOPE = HistoryScope(kind="agent", scope_id="test_agent")
_CHECKPOINT = [{"type": "compaction", "id": "cmp", "encrypted_content": "small-checkpoint"}]


@pytest.fixture(autouse=True)
def _no_provider_environment() -> Iterator[None]:
    with isolated_provider_environment():
        yield


# The reply's first request around the scope's history: no system prompt or tools, and one prompt.
_FRAME = request_frame("Continue")


def _inputs(config: Config, entity: str = "test_agent") -> HistoryPreparationInputs:
    """Resolve the configured ``entity``'s history inputs."""
    return resolve_history_preparation_inputs(
        history_settings=config.resolve_scope(entity).history_settings,
        config=config,
        active_model_name=entity_model_name(config, entity),
        active_context_window=None,
    )


async def _prepare(
    model: ModelProvider,
    config: Config,
    scope_context: ScopeSessionContext,
    *,
    resolved: HistoryPreparationInputs | None = None,
    allow_native_compaction: bool = True,
    frame: RequestFrame = _FRAME,
    lifecycle: CompactionLifecycle | None = None,
) -> PreparedScopeHistory:
    """Prepare the scope's history for a reply of ``_FRAME`` to ``model``, configured as ``default``."""
    return await prepare_scope_history(
        sizer=request_sizer(model, config, "default"),
        frame=frame,
        resolved_inputs=resolved or _inputs(config),
        runtime_paths=runtime_paths_for(config),
        config=config,
        scope_context=scope_context,
        compaction_lifecycle=lifecycle,
        pipeline_timing=None,
        allow_native_compaction=allow_native_compaction,
    )


def _finalize(prepared: PreparedScopeHistory) -> PreparedHistoryState:
    return finalize_history_preparation(prepared_scope_history=prepared, frame=_FRAME, pipeline_timing=None)


def _sent(adapter: ResponsesAdapter, messages: Sequence[Message], native: NativeHistory | None) -> dict[str, Any]:
    """Return the ``responses.create`` arguments a request of ``messages`` sends under ``native``."""
    return adapter._request_kwargs(with_native_history(ModelRequest(messages=tuple(messages)), native))


def _continues(sent: dict[str, Any]) -> str | None:
    """Return the stored response a request continues, if any."""
    return sent.get("previous_response_id")


@pytest.mark.asyncio
async def test_bounded_legacy_replay_after_sqlite_restart_preserves_stored_history(tmp_path: Path) -> None:
    """Budget fitting must use safe explicit tool input without rewriting durable legacy records."""
    config, _paths = _make_config(
        tmp_path,
        defaults_compaction=CompactionConfig(enabled=False, reserve_tokens=1000, replay_window_tokens=1000),
        models={"default": ModelConfig(provider="openai", id="gpt-6-astra", context_window=5000)},
    )
    legacy = [
        Message(role="user", content="Check the service."),
        Message(
            role="assistant",
            tool_calls=[
                {
                    "id": "fc_status",
                    "call_id": "call_status",
                    "type": "function",
                    "function": {"name": "get_status", "arguments": "{}"},
                },
            ],
            provider_data={
                "response_id": "resp_legacy",
                "reasoning_output": {"type": "reasoning", "id": "rs_last", "summary": []},
            },
        ),
        Message(role="tool", tool_call_id="fc_status", content="ready"),
    ]
    db = create_agent_state_storage("test_agent", tmp_path)
    seed_session(
        db,
        _session(
            "session",
            runs=[
                _completed_run("old", messages=[Message(role="user", content="0123456789" * 1800)]),
                _completed_run("recent", messages=legacy),
            ],
        ),
    )
    db = create_agent_state_storage("test_agent", tmp_path)
    session = db.load_session("session")
    assert session is not None
    original = [run.to_dict() for run in session.runs]
    model = responses_adapter(tmp_path, store=True)

    prepared = await _prepare(
        model,
        config,
        ScopeSessionContext(_SCOPE, db, session, "session", storage_factory=lambda: db),
    )
    final = _finalize(prepared)

    assert final.replay_plan is not None
    assert final.replay_plan.mode == "limited"
    assert final.replay_plan.num_history_runs == 1
    messages = scope_history_messages(
        session.runs,
        scope=_SCOPE,
        num_history_runs=final.replay_plan.num_history_runs,
        num_history_messages=None,
        max_tool_calls_from_history=None,
    )
    replayed = with_native_history(ModelRequest(messages=tuple(messages)), final.native_history)
    assert model.request_tokens(replayed) <= final.replay_plan.estimated_tokens <= 1000
    messages.append(Message(role="user", content="Continue"))
    sent = _sent(model, messages, final.native_history)
    assert _continues(sent) is None
    assert sent["input"] == [
        {"role": "user", "content": "Check the service."},
        {
            "type": "function_call",
            "call_id": "call_status",
            "name": "get_status",
            "arguments": "{}",
            "status": "completed",
        },
        {"type": "function_call_output", "call_id": "call_status", "output": "ready"},
        {"role": "user", "content": "Continue"},
    ]
    persisted = db.load_session("session")
    assert persisted is not None
    assert [run.to_dict() for run in persisted.runs] == original
    assert [run.to_dict() for run in session.runs] == original


def test_portable_replay_follows_each_plans_request_limit(tmp_path: Path) -> None:
    """An unbounded plan continues the stored response; a bounded one replays its history explicitly."""
    config, _ = _make_config(tmp_path)
    model = responses_adapter(tmp_path, store=True)
    resolved = _inputs(config)
    messages = [
        Message(
            role="assistant",
            content="Previous answer",
            provider_data={"response_id": "resp_previous", "mindroom_conversation_sha256": conversation_digest([])},
        ),
        Message(role="user", content="Continue"),
    ]
    for limit in (1000, None, 2000):
        native = configure_native_history(
            model,
            plan=replace(resolved.execution_plan, limit_tokens=limit),
            history_settings=resolved.history_settings,
            session=None,
            allowed=False,
            runs=(),
            static_tokens=0,
        )
        sent = _sent(model, messages, native)
        if limit is None:
            assert _continues(sent) == "resp_previous"
            assert sent["input"] == [{"role": "user", "content": "Continue"}]
        else:
            assert _continues(sent) is None
            assert sent["input"][0] == {"role": "assistant", "content": "Previous answer"}


@pytest.mark.parametrize(
    ("static_tokens", "limit_tokens", "native"),
    [(999, 5_000, True), (1_000, 5_000, False), (999, 1_000, False)],
)
def test_native_compaction_needs_a_trigger_between_the_request_without_history_and_the_limit(
    tmp_path: Path,
    static_tokens: int,
    limit_tokens: int,
    *,
    native: bool,
) -> None:
    """A trigger the request reaches without history leaves nothing to compact; one at the limit would never fire."""
    config, _ = _make_config(tmp_path)
    model = responses_adapter(tmp_path, store=False)
    resolved = _inputs(config)
    plan = replace(
        resolved.execution_plan,
        automatic_compaction=True,
        explicit_compaction_model=False,
        trigger_threshold_tokens=1_000,
        limit_tokens=limit_tokens,
    )

    configured = configure_native_history(
        model,
        plan=plan,
        history_settings=resolved.history_settings,
        session=None,
        allowed=True,
        runs=(),
        static_tokens=static_tokens,
    )

    assert configured is not None
    threshold = configured.native_compaction.threshold if configured.native_compaction is not None else None
    assert threshold == (1_000 if native else None)


@pytest.mark.parametrize("change", ["none", "model", "endpoint", "summary", "disabled", "missing", "invalid_threshold"])
def test_restore_native_policy_requires_latest_compatible_response(tmp_path: Path, change: str) -> None:
    """A rebuild must not recover stale policy from an older checkpoint or foreign route."""
    paused = responses_adapter(tmp_path, store=False)
    native = paused.native_compaction_settings(threshold=1024, history_generation="", allow_authored=False)
    assert native is not None
    checkpoint = Message(role="assistant", content="Ready")
    record_native_checkpoint(checkpoint, _CHECKPOINT, native)
    latest = Message(role="assistant", content="Waiting for approval")
    record_native_checkpoint(latest, [], None if change == "disabled" else native)
    if change == "missing":
        latest.meta = EMPTY_META
    elif change == "invalid_threshold":
        assert isinstance(latest.meta.native_compaction, dict)
        latest.meta.native_compaction["threshold"] = True
    messages = [
        Message(role="user", content="Canonical facts"),
        checkpoint,
        Message(role="user", content="Continue"),
        latest,
    ]
    run = _completed_run("paused", messages=messages)
    session = _session("session", runs=[run])
    rebuilt_kwargs: dict[str, Any] = {"store": False}
    if change == "endpoint":
        rebuilt_kwargs["base_url"] = "https://other.example/v1"
    rebuilt = responses_adapter(tmp_path, "unsupported-route" if change == "model" else "gpt-6-astra", **rebuilt_kwargs)
    if change == "summary":
        session.summary = ScopeSummary(text="New portable summary", updated_at=datetime.now(UTC))

    restored = restore_native_history(rebuilt, persisted_run=run, session=session)

    assert restored is not None
    replay = _sent(rebuilt, messages, restored)["input"]
    if change == "none":
        assert restored.native_compaction is not None
        assert restored.native_compaction.threshold == 1024
        assert replay[0]["type"] == "compaction"
    else:
        assert restored.native_compaction is None
        assert replay[0] == {"role": "user", "content": "Canonical facts"}


@pytest.mark.asyncio
async def test_native_budget_keeps_large_canonical_history(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Sizing by canonical history or the checkpoint's billed size would compact before the API sees the checkpoint."""
    config, _paths = _make_config(
        tmp_path,
        defaults_compaction=CompactionConfig(threshold_tokens=120000),
        models={"default": ModelConfig(provider="openai", id="gpt-6-astra", context_window=200000)},
    )
    model = responses_adapter(tmp_path, store=False)
    native = model.native_compaction_settings(threshold=120000, history_generation="", allow_authored=False)
    transcript = Message(role="user", content="large old transcript " * 50000)
    answer = Message(
        role="assistant",
        content="Ready",
        # Billed for the transcript the checkpoint replaced, over the request limit.
        metrics=MessageMetrics(tokens=TokenCounts(input_tokens=190000)),
    )
    stamp_request_identity(answer, model, ModelRequest(messages=(transcript,), native_compaction=native))
    record_native_checkpoint(answer, _CHECKPOINT, native)
    run = _completed_run("old", messages=[transcript, answer])
    run.model = model.identity.id
    run.model_provider = model.identity.provider
    session = _session("session", runs=[run])
    db = create_agent_state_storage("test_agent", tmp_path)
    seed_session(db, session)
    text_compact = AsyncMock(side_effect=AssertionError("Canonical history must remain intact"))
    monkeypatch.setattr("mindroom.history.runtime.run_scope_compaction_with_lifecycle", text_compact)
    prepared = await _prepare(
        model,
        config,
        ScopeSessionContext(_SCOPE, db, session, "session", storage_factory=lambda: db),
    )
    final = _finalize(prepared)
    assert final.replay_plan is not None
    assert final.replay_plan.add_history_to_context
    assert final.replay_plan.num_history_runs is None
    assert final.replay_plan.num_history_messages is None
    assert final.replay_plan.estimated_tokens < 1000
    assert final.replays_persisted_history
    assert len(session.runs) == 1
    assert len(str(session.runs[0].messages[0].content)) > 900000


async def _prepare_after_native_answer(
    tmp_path: Path,
    *,
    checkpoint: bool,
    allow_native_compaction: bool,
) -> PreparedScopeHistory:
    """Prepare a reply after a native-route answer that reported a 30,000-token request over a long transcript.

    The answer records the request it answered: the transcript under the route's native settings.
    """
    config, _paths = _make_config(
        tmp_path,
        defaults_compaction=CompactionConfig(threshold_tokens=120000),
        models={"default": ModelConfig(provider="openai", id="gpt-6-astra", context_window=200000)},
    )
    model = responses_adapter(tmp_path, store=False)
    settings = model.native_compaction_settings(threshold=120000, history_generation="", allow_authored=False)
    assert settings is not None
    transcript = Message(role="user", content="old transcript " * 20000)
    answer = Message(role="assistant", content="Ready", metrics=MessageMetrics(tokens=TokenCounts(input_tokens=30000)))
    stamp_request_identity(answer, model, ModelRequest(messages=(transcript,), native_compaction=settings))
    record_native_checkpoint(answer, _CHECKPOINT if checkpoint else [], settings)
    _stamp_model(answer, model.identity)
    run = _completed_run("old", messages=[transcript, answer])
    run.model = model.identity.id
    run.model_provider = model.identity.provider
    session = _session("session", runs=[run])
    db = create_agent_state_storage("test_agent", tmp_path)
    seed_session(db, session)
    return await _prepare(
        model,
        config,
        ScopeSessionContext(_SCOPE, db, session, "session", storage_factory=lambda: db),
        allow_native_compaction=allow_native_compaction,
    )


@pytest.mark.asyncio
async def test_a_native_answer_without_a_checkpoint_sizes_the_next_reply_by_its_reported_request(
    tmp_path: Path,
) -> None:
    """A native request that did not compact is billed for what it sent, so its size describes the history replayed.

    The estimate of the transcript counts 40,000 tokens.
    """
    prepared = await _prepare_after_native_answer(tmp_path, checkpoint=False, allow_native_compaction=True)

    assert prepared.native_history is not None
    # The reported 30,000 tokens plus the answer and the prompt.
    assert prepared.compaction_decision.request_tokens is not None
    assert 30_000 < prepared.compaction_decision.request_tokens < 30_100


@pytest.mark.asyncio
async def test_a_native_answer_that_created_a_checkpoint_never_sizes_the_next_reply(tmp_path: Path) -> None:
    """Its request is billed for the transcript the checkpoint replaced, which the next request no longer replays."""
    prepared = await _prepare_after_native_answer(tmp_path, checkpoint=True, allow_native_compaction=True)

    assert prepared.compaction_decision.request_tokens is not None
    assert prepared.compaction_decision.request_tokens < 1_000


@pytest.mark.asyncio
async def test_a_native_answer_never_sizes_a_turn_without_native_compaction(tmp_path: Path) -> None:
    """A turn without native compaction renders its requests on another route, so the transcript is estimated."""
    prepared = await _prepare_after_native_answer(tmp_path, checkpoint=False, allow_native_compaction=False)

    assert prepared.native_history is None or prepared.native_history.native_compaction is None
    assert prepared.compaction_decision.request_tokens is not None
    assert prepared.compaction_decision.request_tokens > 35_000


@pytest.mark.asyncio
@pytest.mark.parametrize("auto_compact", [False, True])
async def test_proxy_replay_budget_counts_tokens_and_discards_stored_chain(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    auto_compact: bool,
) -> None:
    """Dense text and hidden stored context must not bypass portable replay fitting."""
    config, _paths = _make_config(
        tmp_path,
        defaults_compaction=CompactionConfig(enabled=auto_compact, reserve_tokens=1000, replay_window_tokens=6000),
        models={"default": ModelConfig(provider="openai", id="gpt-6-astra", context_window=30000)},
    )
    install_model_providers(monkeypatch, {"default": summary_model(model_id="summary")})
    monkeypatch.setattr(
        "mindroom.history.summarizer.generate_compaction_summary",
        AsyncMock(return_value="Keep the recent instruction"),
    )
    model = responses_adapter(tmp_path, base_url="https://proxy.example/v1", store=True)
    old = Message(role="user", content="0123456789" * 1800)
    answer = Message(
        role="assistant",
        content="Ready",
        provider_data={"response_id": "resp_large_context"},
        metrics=MessageMetrics(tokens=TokenCounts(input_tokens=9000, output_tokens=10)),
    )
    latest = [Message(role="user", content="Keep the recent instruction"), answer]
    # The stored response's context outgrew what the replayed history shows, which its reported size keeps in view.
    stamp_request_identity(answer, model, ModelRequest(messages=(old, latest[0])))
    stored_provider_data = dict(answer.provider_data or {})
    stored_meta = answer.meta
    session = _session(
        "session",
        runs=[_completed_run("old", messages=[old]), _completed_run("recent", messages=latest)],
    )
    db = create_agent_state_storage("test_agent", tmp_path)
    seed_session(db, session)
    prepared = await _prepare(
        model,
        config,
        ScopeSessionContext(_SCOPE, db, session, "session", storage_factory=lambda: db),
    )
    final = _finalize(prepared)
    assert prepared.compaction_decision.request_tokens is not None
    assert prepared.compaction_decision.request_tokens > 9000
    assert final.replay_plan is not None
    if auto_compact:
        assert prepared.compaction_reply_outcome == "success"
        assert session.summary is not None
        assert session.summary.text == "Keep the recent instruction"
        assert session.runs == []
    else:
        assert final.replay_plan.mode == "limited"
        assert final.replay_plan.num_history_runs == 1
        assert final.replay_plan.estimated_tokens < 100
        assert len(session.runs) == 2
    assert final.native_history is not None
    assert final.native_history.native_compaction is None
    sent = _sent(model, [*latest, Message(role="user", content="Continue")], final.native_history)
    assert _continues(sent) is None
    assert sent["input"][0] == {"role": "user", "content": "Keep the recent instruction"}
    assert latest[-1].provider_data == stored_provider_data
    assert latest[-1].meta == stored_meta


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "case",
    ["normal", "manual", "bounded", "custom_summary", "disabled", "built_in", "scheduled", "ephemeral"],
)
@pytest.mark.parametrize("authored_claude", [False, True])
async def test_native_activation_respects_history_policy(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    case: str,
    *,
    authored_claude: bool,
) -> None:
    """Manual, bounded, custom-model, disabled, built-in, and scheduled policies keep portable semantics."""
    compaction = CompactionConfig(threshold_tokens=120000, enabled=case != "disabled")
    if case == "custom_summary":
        compaction.model = "summary"
    config, _paths = _make_config(
        tmp_path,
        # Under `defaults.compaction: null` the built-in config is enabled, but nobody authored it to compact.
        defaults_compaction=None if case == "built_in" else compaction,
        num_history_runs=2 if case == "bounded" else None,
        models={
            "default": ModelConfig(provider="openai", id="gpt-6-astra", context_window=200000),
            "summary": ModelConfig(provider="openai", id="gpt-6-astra", context_window=200000),
        },
    )
    model = (
        provider_for(
            {
                "provider": "anthropic",
                "id": "claude-sonnet-5",
                "extra_kwargs": {
                    "api_key": "test-key",
                    "context_management": {"edits": [{"type": "compact_20260112"}]},
                },
            },
            tmp_path / "claude",
            httpx.AsyncClient(),
        )
        if authored_claude
        else responses_adapter(tmp_path, store=False)
    )
    session = _session("session", runs=[_completed_run("old")])
    if case == "manual":
        session.metadata = with_force_compaction(session.metadata)
    db = create_agent_state_storage("test_agent", tmp_path)
    seed_session(db, session)
    # A manual request must reach the portable text owner, which returns no outcome here.
    text_compact = AsyncMock(return_value=_ScopeCompactionLifecycleResult(outcome=None, reply_outcome="failed"))
    monkeypatch.setattr("mindroom.history.runtime.run_scope_compaction_with_lifecycle", text_compact)

    prepared = await _prepare(
        model,
        config,
        ScopeSessionContext(_SCOPE, db, session, "session", storage_factory=lambda: db),
        allow_native_compaction=case != "scheduled",
        frame=replace(
            _FRAME,
            turn=replace(_FRAME.turn, transient=(Message(role="user", content="goal", ephemeral=True),)),
        )
        if case == "ephemeral"
        else _FRAME,
    )

    native = prepared.native_history
    assert (native is not None and native.native_compaction is not None) is (case == "normal")
    assert text_compact.await_count == (1 if case == "manual" else 0)


@pytest.mark.asyncio
async def test_text_summary_change_invalidates_checkpoint(tmp_path: Path) -> None:
    """A retained native checkpoint cannot hide a newer portable summary rewrite."""
    config, _paths = _make_config(
        tmp_path,
        defaults_compaction=CompactionConfig(threshold_tokens=120000),
        models={"default": ModelConfig(provider="openai", id="gpt-6-astra", context_window=200000)},
    )
    model = responses_adapter(tmp_path, store=False)
    old = model.native_compaction_settings(threshold=120000, history_generation="", allow_authored=False)
    assert old is not None
    session = _session("session", summary=ScopeSummary(text="New portable summary.", updated_at=datetime.now(UTC)))
    db = create_agent_state_storage("test_agent", tmp_path)
    seed_session(db, session)
    prepared = await _prepare(
        model,
        config,
        ScopeSessionContext(_SCOPE, db, session, "session", storage_factory=lambda: db),
    )
    assert prepared.native_history is not None
    assert prepared.native_history.native_compaction is not None
    assert prepared.native_history.native_compaction.route != old.route


def test_native_requests_record_the_history_they_replay(tmp_path: Path) -> None:
    """Whole-history replay rejects checkpoints known to skip intervening runs; legacy unknown history still counts.

    A run that checkpointed before waiting for approval sorts after the turns it waited for, so replaying from its
    checkpoint would drop the intervening turns.
    """
    config, _ = _make_config(
        tmp_path,
        defaults_compaction=CompactionConfig(threshold_tokens=120000),
        models={"default": ModelConfig(provider="openai", id="gpt-6-astra", context_window=200000)},
    )
    model = responses_adapter(tmp_path, store=False)
    resolved = _inputs(config)

    def configured_history(runs: list[RunRecord]) -> NativeCompactionReplay | None:
        native = configure_native_history(
            model,
            plan=resolved.execution_plan,
            history_settings=resolved.history_settings,
            session=None,
            allowed=True,
            runs=runs,
            static_tokens=0,
        )
        assert native is not None
        return native.native_compaction

    def configured(runs: list[RunRecord]) -> NativeCompactionReplay:
        native = configured_history(runs)
        assert native is not None
        return native

    first = _completed_run("first", messages=[Message(role="user", content="First")])
    waited = _completed_run("waited", messages=[Message(role="user", content="Intervening turn")])
    settings = configured([])

    def resumed(basis: str | None, *, route: str = settings.route, run_id: str = "resumed") -> RunRecord:
        answer = Message(role="assistant", content="Done")
        items = [{"type": "compaction", "encrypted_content": "checkpoint"}]
        record_native_checkpoint(answer, items, replace(settings, route=route, basis=basis))
        return _completed_run(run_id, messages=[Message(role="user", content="Go"), answer])

    covering = resumed(replay_basis(None, [first, waited]))
    assert configured([first, waited, covering]).basis == replay_basis(None, [first, waited, covering])
    skipping = resumed(replay_basis(None, [first]))
    assert request_replay_basis(None, [first, waited, skipping], settings.route) == ""
    assert configured_history([first, waited, skipping]) is None
    # Disabling the incomplete route forces canonical replay so the intervening turn is never dropped.
    skipped_messages = [message for run in (first, waited, skipping) for message in run.messages]
    assert waited.messages[0] in native_replay(skipped_messages, native_history_route(None)).messages
    # A checkpoint recorded before bases existed counts as covering when no checkpoint on the route is known incomplete.
    unknown = resumed(None, run_id="unknown")
    assert configured([first, waited, unknown]).basis == replay_basis(None, [first, waited, unknown])
    # A legacy checkpoint after a known-skipping checkpoint on the same route cannot vouch for the skipped history.
    assert request_replay_basis(None, [first, waited, skipping, unknown], settings.route) == ""
    assert configured_history([first, waited, skipping, unknown]) is None
    # Replay checks every checkpoint on its own route, so one on another route does not vouch for it.
    elsewhere = resumed(replay_basis(None, [first, waited, skipping]), route="other-route", run_id="elsewhere")
    assert request_replay_basis(None, [first, waited, skipping, elsewhere], settings.route) == ""
    assert configured_history([first, waited, skipping, elsewhere]) is None
    # A persisted checkpoint explicitly marked with an empty basis is also ignored directly by native_replay.
    explicit_incomplete = resumed("", run_id="incomplete")
    assert checkpoint_items(explicit_incomplete.messages[-1], settings.route) == []
    incomplete_messages = [message for run in (first, waited, explicit_incomplete) for message in run.messages]
    assert native_replay(incomplete_messages, settings.route).messages == incomplete_messages

    # An approval continuation records what the paused request replayed, so its checkpoints stay reusable.
    paused_settings = configured([first])
    waiting = Message(role="assistant", content="Waiting for approval")
    record_native_checkpoint(waiting, [], paused_settings)
    paused = _completed_run("paused", messages=[Message(role="user", content="Go"), waiting])
    restored = restore_native_history(responses_adapter(tmp_path, store=False), persisted_run=paused, session=None)
    assert restored is not None
    assert restored.native_compaction is not None
    assert restored.native_compaction.basis == paused_settings.basis

    # A paused run that recorded an empty basis cannot resume native replay on that route.
    incomplete_waiting = Message(role="assistant", content="Waiting with incomplete basis")
    record_native_checkpoint(incomplete_waiting, [], replace(paused_settings, basis=""))
    incomplete_paused = _completed_run(
        "paused-incomplete",
        messages=[Message(role="user", content="Go"), incomplete_waiting],
    )
    restored_incomplete = restore_native_history(
        responses_adapter(tmp_path, store=False),
        persisted_run=incomplete_paused,
        session=None,
    )
    assert restored_incomplete is not None
    assert restored_incomplete.native_compaction is None


@pytest.mark.asyncio
async def test_native_route_names_the_summary_the_log_replays(tmp_path: Path) -> None:
    """A summary left in the session row cannot name the route checkpoints are recorded under."""
    config, _paths = _make_config(
        tmp_path,
        defaults_compaction=CompactionConfig(threshold_tokens=120000),
        models={"default": ModelConfig(provider="openai", id="gpt-6-astra", context_window=200000)},
    )
    model = responses_adapter(tmp_path, store=False)
    later = _completed_run("later", messages=[Message(role="user", content="Later")])
    seeded = _session(
        "session",
        runs=[_completed_run("folded", messages=[Message(role="user", content="Earlier")]), later],
        summary=ScopeSummary(text="Stale summary.", updated_at=datetime.now(UTC)),
    )
    db = create_agent_state_storage("test_agent", tmp_path)
    seed_session(db, seeded)
    compact_runs(db, seeded, ["folded"], "Archived summary.")
    session = db.load_session("session")
    assert session is not None
    resolved = _inputs(config)
    prepared = await _prepare(
        model,
        config,
        ScopeSessionContext(_SCOPE, db, session, "session", storage_factory=lambda: db),
        resolved=resolved,
    )

    assert session.summary is not None
    assert session.summary.text == "Archived summary."
    expected = configure_native_history(
        responses_adapter(tmp_path, store=False),
        plan=resolved.execution_plan,
        history_settings=resolved.history_settings,
        session=session,
        allowed=True,
        runs=(),
        static_tokens=0,
    )
    assert expected is not None
    assert expected.native_compaction is not None
    assert prepared.native_history is not None
    assert prepared.native_history.native_compaction is not None
    assert prepared.native_history.native_compaction.route == expected.native_compaction.route
    # A checkpoint records the history its request replayed, so text compaction can tell where it still stands in.
    answer = Message(role="assistant", content="Done")
    record_native_checkpoint(
        answer,
        [{"type": "compaction", "content": "Checkpoint."}],
        prepared.native_history.native_compaction,
    )
    assert list(iter_readable_checkpoints([_completed_run("checkpoint", messages=[answer])])) == [
        (0, 0, False, replay_basis("Archived summary.", [later]), "Checkpoint."),
    ]


@pytest.mark.asyncio
async def test_team_native_activation_uses_team_model(tmp_path: Path) -> None:
    """A team's native policy belongs to its leader model and the team's settings, not to its member's."""
    config, _paths = _make_config(
        tmp_path,
        compaction=CompactionOverrideConfig(threshold_tokens=30000),
        defaults_compaction=CompactionConfig(threshold_tokens=120000),
        models={
            "default": ModelConfig(provider="openai", id="gpt-6-astra", context_window=200000),
            "member": ModelConfig(provider="openai", id="gpt-6-luna", context_window=200000),
        },
    )
    # The member compacts on its own model at its own threshold; neither may reach the team's requests.
    config.agents["test_agent"].model = "member"
    config.teams["team"] = TeamConfig(agents=["test_agent"], display_name="Team", role="Coordinate work.")
    leader = responses_adapter(tmp_path, store=False)
    db = create_state_storage("team", tmp_path, HistoryScope(kind="team", scope_id="team"))
    session = _team_session("session", team_id="team", runs=[_completed_team_run("run", team_id="team")])
    seed_session(db, session)

    prepared = await _prepare(
        leader,
        config,
        ScopeSessionContext(
            HistoryScope(kind="team", scope_id="team"),
            db,
            session,
            "session",
            storage_factory=lambda: db,
        ),
        resolved=_inputs(config, "team"),
    )

    assert prepared.native_history is not None
    native = prepared.native_history.native_compaction
    assert native is not None
    expected = leader.native_compaction_settings(threshold=120000, history_generation="", allow_authored=False)
    assert expected is not None
    assert native == replace(expected, basis=replay_basis(None, session.runs))
    member = responses_adapter(tmp_path, "gpt-6-luna", store=False).native_compaction_settings(
        threshold=30000,
        history_generation="",
        allow_authored=False,
    )
    assert member is not None
    assert (native.route, native.threshold) != (member.route, member.threshold)


@pytest.mark.parametrize(
    ("provider_data", "portable"),
    [
        pytest.param({"mindroom_portable_replay": True}, True, id="saved-canonical"),
        pytest.param(
            {
                "mindroom_portable_replay": False,
                "mindroom_response_output": [{"type": "reasoning", "encrypted_content": "opaque"}],
            },
            False,
            id="saved-continuation-wins",
        ),
        pytest.param({}, False, id="legacy-unknown-policy"),
        pytest.param({"mindroom_portable_replay": None}, False, id="null-policy"),
        pytest.param({"mindroom_portable_replay": 1}, False, id="integer-policy"),
        pytest.param({"mindroom_portable_replay": "true"}, False, id="string-policy"),
        pytest.param({"mindroom_portable_replay": {}}, False, id="object-policy"),
        pytest.param({"mindroom_response_stored": False}, True, id="legacy-unstored"),
        pytest.param(
            {"mindroom_native_compaction": {"route": "old-route", "threshold": 1024}},
            True,
            id="legacy-native",
        ),
        pytest.param(
            {"mindroom_native_compaction": {"route": "old-route", "threshold": True}},
            False,
            id="malformed-native",
        ),
        pytest.param(
            {"mindroom_native_compaction": {"route": "", "threshold": 1024}},
            False,
            id="empty-native-route",
        ),
        pytest.param(
            {"mindroom_response_output": [{"type": "reasoning", "encrypted_content": "opaque"}]},
            True,
            id="legacy-ordered-reasoning",
        ),
        pytest.param({"mindroom_response_output": []}, False, id="empty-ordered-output"),
        pytest.param({"mindroom_response_output": [None]}, False, id="malformed-ordered-output"),
        pytest.param(
            {"mindroom_response_output": [{"type": "reasoning", "encrypted_content": ""}]},
            False,
            id="empty-reasoning",
        ),
        pytest.param(
            {"mindroom_response_output": [{"type": "reasoning", "encrypted_content": True}]},
            False,
            id="malformed-reasoning",
        ),
    ],
)
def test_restore_portable_policy_requires_latest_provenance(
    tmp_path: Path,
    provider_data: dict[str, Any],
    *,
    portable: bool,
) -> None:
    """Without legacy provenance the original budget is unknown; retain stored continuation."""
    older = Message(
        role="assistant",
        content="Older answer",
        provider_data={"response_id": "resp_older"},
        meta=MessageMeta(portable_replay=not portable),
    )
    messages = [
        older,
        Message.from_dict(
            {
                "role": "assistant",
                "content": "Latest answer",
                "provider_data": {
                    "response_id": "resp_latest",
                    "mindroom_response_stored": True,
                    "mindroom_conversation_sha256": conversation_digest([older]),
                    **provider_data,
                },
            },
        ),
        Message(role="user", content="Continue"),
    ]
    model = responses_adapter(tmp_path, store=True)
    restored = restore_native_history(model, persisted_run=_completed_run("paused", messages=messages), session=None)
    sent = _sent(model, messages, restored)
    if portable:
        assert _continues(sent) is None
    else:
        assert _continues(sent) == "resp_latest"
        assert sent["input"] == [{"role": "user", "content": "Continue"}]


@pytest.mark.parametrize("summary", ["S1", ""])
def test_native_route_identity_hashes_the_rendered_summary(tmp_path: Path, summary: str) -> None:
    """A checkpoint recorded while the summary lived in the system prompt is not reused once it is a message."""
    config, _paths = _make_config(
        tmp_path,
        defaults_compaction=CompactionConfig(threshold_tokens=120000),
        models={"default": ModelConfig(provider="openai", id="gpt-6-astra", context_window=200000)},
    )
    resolved = _inputs(config)
    session = _session("session", summary=ScopeSummary(text=summary, updated_at=datetime.now(UTC)) if summary else None)
    model = responses_adapter(tmp_path, store=False)
    configured = configure_native_history(
        model,
        plan=resolved.execution_plan,
        history_settings=resolved.history_settings,
        session=session,
        allowed=True,
        runs=(),
        static_tokens=0,
    )

    def route_for(history_generation: str) -> str:
        native = model.native_compaction_settings(
            threshold=120000,
            history_generation=history_generation,
            allow_authored=False,
        )
        assert native is not None
        return native.route

    assert configured is not None
    assert configured.native_compaction is not None
    rendered = str(compaction_summary_message(summary, run_local=False).content) if summary else ""
    assert configured.native_compaction.route == route_for(rendered)
    if summary:
        assert configured.native_compaction.route != route_for(summary)


def test_compaction_marker_names_the_newest_summary_and_native_checkpoint(tmp_path: Path) -> None:
    """A provider compaction changes the marker as a text compaction does, so inlined memory reloads after either.

    Only a run the scope replays counts: a stopped run's checkpoint never reaches a request.
    """
    native = responses_adapter(tmp_path, store=False).native_compaction_settings(
        threshold=1024,
        history_generation="",
        allow_authored=False,
    )
    assert native is not None

    def answer(items: list[dict[str, Any]]) -> Message:
        reply = Message(role="assistant", content="Answer")
        record_native_checkpoint(reply, items, native)
        return reply

    def run(run_id: str, reply: Message) -> RunRecord:
        return _completed_run(run_id, messages=[Message(role="user", content="question"), reply])

    first, second, stopped = (
        answer([{"type": "compaction", "encrypted_content": name}]) for name in ("first", "second", "stopped")
    )
    session = _session("session", runs=[run("plain", answer([]))])
    assert compaction_marker(session) == (None, None)

    # Every completed response records its route; only a compaction adds checkpoint items.
    cancelled = run("stopped", stopped)
    cancelled.status = RunStatus.cancelled
    session.runs = [run("first", first), run("second", second), run("later", answer([])), cancelled]
    session.summary = ScopeSummary(text=" Text summary. ", updated_at=datetime.now(UTC))
    assert compaction_marker(session) == ("Text summary.", second.id)


def test_history_reads_the_routes_native_settings_through_the_request_pipeline(tmp_path: Path) -> None:
    """The provider the registry builds hands history planning its route's native history and request sizing."""
    config, paths = _make_config(
        tmp_path,
        defaults_compaction=CompactionConfig(threshold_tokens=120000),
        models={
            "default": ModelConfig(
                provider="openai",
                id="gpt-6-astra",
                api="responses",
                context_window=200000,
                extra_kwargs={"store": False},
            ),
            "chat": ModelConfig(provider="openai", id="gpt-6-astra", api="chat_completions", context_window=200000),
        },
    )
    resolved = _inputs(config)

    def configured(model: ModelProvider) -> NativeHistory | None:
        return configure_native_history(
            model,
            plan=resolved.execution_plan,
            history_settings=resolved.history_settings,
            session=None,
            allowed=True,
            runs=(),
            static_tokens=0,
        )

    provider = build_model_provider(config, paths, "default")
    adapter = bare_adapter(provider)

    native = configured(provider)
    assert native is not None
    assert native.native_compaction is not None
    assert native == configured(adapter)
    request = with_native_history(
        ModelRequest(messages=(Message(role="user", content="Go"), Message(role="assistant", content="Done"))),
        native,
    )
    assert provider.request_tokens(request) == adapter.request_tokens(request)
    assert provider.request_tokens(request, start=1) == adapter.request_tokens(request, start=1)
    assert configured(build_model_provider(config, paths, "chat")) is None


def test_a_replayed_checkpoint_sizes_its_ciphertext_by_its_length_not_its_tokens(tmp_path: Path) -> None:
    """No tokenizer reads ciphertext: the provider counts the summary it decrypts to, so base64 is never tokenized."""
    ciphertext = base64.b64encode(random.Random(0).randbytes(30_000)).decode()  # noqa: S311 - reproducible, no secret
    model = responses_adapter(tmp_path, store=False)
    native = model.native_compaction_settings(threshold=1024, history_generation="", allow_authored=False)

    def request(encrypted: str) -> ModelRequest:
        answer = Message(role="assistant", content="Ready")
        record_native_checkpoint(
            answer,
            [{"type": "compaction", "id": "cmp_1", "encrypted_content": encrypted}],
            native,
        )
        messages = (Message(role="user", content="Go"), answer, Message(role="user", content="Continue"))
        return ModelRequest(messages=messages, native_compaction=native)

    # A quarter token per character of the ciphertext, beside one character's.
    assert model.request_tokens(request(ciphertext)) - model.request_tokens(request("x")) == (
        (len(ciphertext) + 3) // 4 - 1
    )


def test_native_replay_starts_over_at_the_later_of_a_checkpoint_and_a_reset() -> None:
    """One projection decides what a request replays, which its wire, its size, and its usage anchor all read."""
    system, question = Message(role="system", content="You help."), Message(role="user", content="Go")
    checkpoint = Message(
        role="assistant",
        content="Ready",
        meta=MessageMeta(native_compaction={"route": "route-1", "items": [{"type": "compaction", "content": "S"}]}),
    )
    reset = Message(role="assistant", content="Recovered", meta=MessageMeta(encrypted_replay_reset="scope-1"))
    follow_up = Message(role="user", content="Continue")
    checkpoint_first = [system, question, checkpoint, follow_up, reset, follow_up]
    reset_first = [system, question, reset, follow_up, checkpoint, follow_up]

    def replayed(messages: list[Message], **kwargs: Any) -> _NativeReplay:  # noqa: ANN401
        return native_replay(messages, "route-1", **kwargs)

    # A reset after the checkpoint gives the checkpoint up: everything goes, rebuilt before the reset.
    assert replayed(checkpoint_first, reset_scope="scope-1") == _NativeReplay(checkpoint_first, 4, 4)
    # A checkpoint after the reset stands for what precedes it, the reset included.
    after_checkpoint = [system, checkpoint, follow_up]
    assert replayed(reset_first, reset_scope="scope-1") == _NativeReplay(after_checkpoint, 0, 4, route="route-1")
    # Another route's reset, or a route that records none, leaves the checkpoint standing.
    assert replayed(checkpoint_first, reset_scope="scope-2") == _NativeReplay(
        [system, *checkpoint_first[2:]],
        0,
        2,
        route="route-1",
    )
    assert replayed(checkpoint_first).messages == native_replay(checkpoint_first, "route-1").messages
    # A request resent without encrypted state replays everything rebuilt, and no earlier usage sizes it.
    assert replayed(checkpoint_first, reset_scope="scope-1", stripped=True) == _NativeReplay(checkpoint_first, 6, 6)
    assert native_replay(checkpoint_first, None) == _NativeReplay(checkpoint_first)


_SIGNED = {"type": "compaction", "content": "Carry forward the relevant decision.", "signature": "from-anthropic"}
_WARM_AT = 1_760_000_000
_LAST_ACTIVITY_AT = _WARM_AT + 5
_LONG_PREFIX = "A record of completed work followed by the action items. " * 1_700


def _native_scope_fixture(
    tmp_path: Path,
    model: ModelProvider,
    native: NativeCompactionReplay,
    *,
    checkpoint_basis: str | None = None,
    reported_tokens: int = 22_000,
    large_tool_output: bool = False,
    prefix_text: str = _LONG_PREFIX,
) -> tuple[Config, ScopeSessionContext, ModelRequest]:
    config, _paths = _make_config(
        tmp_path,
        defaults_compaction=CompactionConfig(threshold_tokens=native.threshold, reserve_tokens=1_000),
        models={"default": ModelConfig(provider="anthropic", id=model.identity.id, context_window=120_000)},
    )
    earlier_messages = [Message(role="user", content="Review the report." if large_tool_output else prefix_text)]
    if large_tool_output:
        call = tool_call("read_file", "tool_report", path="archive.txt")
        earlier_messages.extend(
            (
                Message(role="assistant", tool_calls=[call]),
                Message(role="tool", tool_call_id=call["id"], tool_name="read_file", content=prefix_text),
            ),
        )
    earlier_answer = Message(role="assistant", content="Original earlier answer.", created_at=_WARM_AT - 60)
    stamp_request_identity(
        earlier_answer,
        model,
        ModelRequest(messages=tuple(earlier_messages), native_compaction=native),
    )
    earlier_messages.append(earlier_answer)
    earlier = _completed_run("earlier", messages=earlier_messages)
    current = Message(role="user", content="Please confirm completion.")
    counts = TokenCounts(input_tokens=reported_tokens, output_tokens=10, cache_read_tokens=min(2_000, reported_tokens))
    answer = Message(
        role="assistant",
        content="Completed as requested.",
        created_at=_WARM_AT,
        metrics=MessageMetrics(tokens=counts, context=counts),
        provider_data={"claude_blocks": [{"type": "text", "text": "Completed as requested."}]},
    )
    run = _completed_run("anchor", messages=[current, answer])
    record_native_checkpoint(answer, [], replace(native, basis=replay_basis(None, [earlier])))
    if checkpoint_basis is not None:
        checkpoint = {"type": "compaction", "content": "Earlier work."}
        basis = None if checkpoint_basis == "unknown" else checkpoint_basis
        record_native_checkpoint(earlier.messages[-1], [checkpoint], replace(native, basis=basis))
    warm = ModelRequest(messages=(*earlier.messages, current), native_compaction=native, portable_replay=True)
    stamp_request_identity(answer, model, warm)
    _stamp_model(answer, model.identity)
    session = _session("session", runs=[earlier, run])
    db = create_agent_state_storage("test_agent", tmp_path)
    seed_session(db, session)
    with db.transaction(write=True) as connection:
        connection.execute(
            f"UPDATE {quote_identifier(db.names.sessions)} SET updated_at = ? WHERE session_id = ?",  # noqa: S608
            (_LAST_ACTIVITY_AT, session.session_id),
        )
    stored = db.load_session(session.session_id)
    assert stored is not None
    remember_fork_frame(warm_frame_key(db.path, _SCOPE, stored.session_id), warm)
    return config, ScopeSessionContext(_SCOPE, db, stored, stored.session_id, lambda: db), warm


def _direct_claude_scope(
    tmp_path: Path,
    wire: Wire,
    *,
    threshold: int = 32_000,
    reported_tokens: int = 22_000,
    prefix_text: str = _LONG_PREFIX,
    large_tool_output: bool = False,
) -> tuple[ClaudeProvider, NativeCompactionReplay, Config, ScopeSessionContext, ModelRequest]:
    model = route_provider("anthropic", tmp_path, wire)
    native = native_settings(model, threshold=threshold)
    assert native is not None
    config, context, warm = _native_scope_fixture(
        tmp_path,
        model,
        native,
        reported_tokens=reported_tokens,
        prefix_text=prefix_text,
        large_tool_output=large_tool_output,
    )
    return model, native, config, context, warm


def _forbid_checkpoint_persist(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(*_args: object, **_kwargs: object) -> bool:
        msg = "A skipped compaction must not try to commit"
        raise AssertionError(msg)

    monkeypatch.setattr(native_checkpoint, "persist_native_after_checkpoint", refuse)


async def _idle(
    model: ModelProvider,
    config: Config,
    context: ScopeSessionContext,
    *,
    age: float = 10,
    threshold: int = 8_000,
) -> CompactionOutcome | None:
    return await compact_idle_scope(
        context,
        _inputs(config),
        model,
        config,
        idle_threshold=threshold,
        clock=lambda: _WARM_AT + age,
    )


@contextmanager
def _observe_compaction(
    config: Config,
    context: ScopeSessionContext,
    *,
    include_before: bool = True,
) -> Iterator[list[CompactionHookContext]]:
    events: list[CompactionHookContext] = []

    @hook(EVENT_COMPACTION_BEFORE)
    async def before(event: CompactionHookContext) -> None:
        events.append(event)

    @hook(EVENT_COMPACTION_AFTER)
    async def after(event: CompactionHookContext) -> None:
        events.append(event)

    registry = HookRegistry.from_plugins([_plugin("native-observers", [before, after] if include_before else [after])])
    runtime = _hook_runtime_context(
        config=config,
        runtime_paths=runtime_paths_for(config),
        registry=registry,
        session_id=context.session_id,
    )
    with tool_runtime_context(runtime):
        yield events


def _compaction_usage_count(storage: ConversationStore) -> int:
    with storage.transaction(write=False) as connection:
        (entries,) = connection.execute(
            f"SELECT count(*) FROM {quote_identifier(storage.names.usage)} WHERE run_id LIKE 'compaction:%'",  # noqa: S608
        ).fetchone()
    return int(entries)


def _assert_native_idle_completion(outcome: CompactionOutcome | None, logs: list[dict[str, Any]]) -> None:
    assert outcome is not None
    (event,) = [log for log in logs if log["event"] == "Idle compaction completed"]
    assert (event["log_level"], event["kind"], event["mode"], event["runs_compacted"]) == (
        "info",
        "idle",
        "native",
        None,
    )
    assert (event["before_tokens"], event["after_tokens"]) == (outcome.before_tokens, outcome.after_tokens)
    assert event["before_tokens"] > event["after_tokens"] > 0
    assert (event["input_tokens"], event["cache_read_tokens"]) == (40, 5)
    assert (event["idle_elapsed_s"], event["cache_age_s"]) == (5.0, 10.0)
    assert isinstance(event["duration_ms"], int)
    assert event["duration_ms"] >= 0


def _latest_top_level_seq(db: ConversationStore, session_id: str) -> int | None:
    with db.transaction(write=False) as connection:
        tail = summary_rows._latest_top_level_run(connection, db.names, session_id)
    return tail[0] if tail is not None else None


def _inject_native_idle_race(db: ConversationStore, session: ConversationSession, race: str) -> None:
    separate = db.load_session(session.session_id)
    assert separate is not None
    if race == "same-seq-rewrite":
        run = separate.runs[0]
        assert run.messages[0].id == session.runs[0].messages[0].id
        run.messages[0].content = "Edited in place without moving the log sequence."
        assert db.save_interrupted_record(separate, run) == "written"
    elif race == "paused-member":
        _save_paused_member_without_moving_tail(db, separate)
    elif race == "summary":
        compact_runs(db, separate, ["earlier"], "A different summary.")


def _save_paused_member_without_moving_tail(db: ConversationStore, session: ConversationSession) -> None:
    tail = _latest_top_level_seq(db, session.session_id)
    assert tail is not None
    member = replace(_completed_run("paused"), parent_run_id=session.runs[-1].run_id, status=RunStatus.paused)
    assert db.save_interrupted_record(session, member) == "written"
    assert _latest_top_level_seq(db, session.session_id) == tail


@pytest.mark.asyncio
@pytest.mark.parametrize("race", ["none", "same-seq-rewrite", "paused-member", "summary"])
async def test_direct_claude_idle_only_attaches_to_an_unchanged_answer(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    race: str,
) -> None:
    """Commit updates only the anchor JSON when SQLite CAS matches; a stale call is still billed."""
    wire = Wire(httpx.Response(200, json=claude_message([_SIGNED], stop_reason="compaction")))
    model, native, config, context, warm = _direct_claude_scope(tmp_path, wire)
    db, session = context.storage, context.session
    assert session is not None
    before = [message.to_dict() for run in session.runs for message in run.messages]
    marker = compaction_marker(session)
    real_persist = persist_native_after_checkpoint

    def persist_with_race(opened: ConversationStore, **kwargs: Any) -> bool:  # noqa: ANN401
        _inject_native_idle_race(db, session, race)
        appended = real_persist(opened, **kwargs)
        if appended:
            stored = db.load_session(session.session_id)
            # The checkpoint write itself only changes the anchor JSON.
            assert stored is not None
            assert stored.updated_at == session.updated_at
        return appended

    monkeypatch.setattr(native_checkpoint, "persist_native_after_checkpoint", persist_with_race)

    if race == "none":
        with capture_logs() as logs:
            outcome = await _idle(model, config, context)
        _assert_native_idle_completion(outcome, logs)
        stored = db.load_session(session.session_id)
        assert stored is not None
        assert (stored.summary, len(stored.runs)) == (None, 2)
        after = [message.to_dict() for run in stored.runs for message in run.messages]
        expected_basis = replay_basis(None, stored.runs)
        assert after[-1]["provider_data"].pop(AFTER_CHECKPOINT_KEY) == {
            "route": native.route,
            "basis": expected_basis,
            "items": [_SIGNED],
        }
        assert after == before
        assert compaction_marker(stored) == (None, f"{stored.runs[-1].messages[-1].id}:after") != marker
        assert request_replay_basis(None, stored.runs, native.route, require_known_basis=True) == expected_basis
        request = replace(warm, messages=tuple(message for run in stored.runs for message in run.messages))
        sizing = request_sizer(model, config, "default").size(request, now=_WARM_AT + 1)
        assert sizing.tokens < 1_000
        assert not sizing.cache.is_warm
        assert not sizing.reported
    else:
        with capture_logs() as logs, pytest.raises(ConversationChangedError):
            await _idle(model, config, context)
        assert not any(log["event"] == "Idle compaction completed" for log in logs)
        assert not any(
            after_checkpoint_items(message, native.route) for run in session.runs for message in run.messages
        )
    assert len(wire.requests) == 1
    assert wire.body()["messages"][-1]["role"] == "assistant"
    assert _compaction_usage_count(db) == 1


@pytest.mark.asyncio
async def test_native_idle_does_not_send_a_warm_prefix_over_the_active_window(tmp_path: Path) -> None:
    """Lowering the active model's window can leave a valid trigger but a prefix too large to send."""
    wire = Wire()
    model, _native, config, context, warm = _direct_claude_scope(tmp_path, wire, reported_tokens=70_000)
    config.models["default"].context_window = 40_000
    assert context.session is not None
    prefix = replace(warm, messages=tuple(message for run in context.session.runs for message in run.messages))
    sizing = request_sizer(model, config, "default").size(prefix, now=_WARM_AT + 10)
    assert sizing.cache.is_warm
    assert sizing.tokens > 40_000

    with capture_logs() as logs:
        outcome = await _idle(model, config, context)
    assert outcome is None
    (event,) = [log for log in logs if log["event"] == "Idle compaction skipped"]
    assert (event["reason"], event["scope"]) == ("exceeds_context_window", _SCOPE.key)
    assert not wire.requests


@pytest.mark.asyncio
async def test_responses_idle_compaction_attaches_and_replays_an_encrypted_checkpoint(tmp_path: Path) -> None:
    """Exercise a cached Responses trigger through HTTP, the ledger and hooks, and the next reply's replay."""
    bodies: list[dict[str, Any]] = []

    def respond(req: SentRequest) -> httpx.Response:
        bodies.append(json.loads(req.content))
        output = (
            [{**_CHECKPOINT[0], "created_by": "provider"}]
            if len(bodies) == 1
            else [
                {
                    "id": "msg_next",
                    "type": "message",
                    "role": "assistant",
                    "status": "completed",
                    "content": [{"type": "output_text", "text": "Continuing.", "annotations": []}],
                },
            ]
        )
        return streamed_reply(
            {
                "id": f"response_{len(bodies)}",
                "object": "response",
                "created_at": 1,
                "model": "gpt-6-astra",
                "status": "completed",
                "output": output,
                "usage": {
                    "input_tokens": 22_000,
                    "output_tokens": 18,
                    "total_tokens": 22_018,
                    "input_tokens_details": {"cached_tokens": 21_980},
                },
            },
        )

    model = openai_family_adapter(
        {
            "provider": "openai",
            "id": "gpt-6-astra",
            "api": "responses",
            "extra_kwargs": {"api_key": "test-key", "prompt_cache_retention": "24h"},
        },
        tmp_path,
        respond,
    )
    native = model.native_compaction_settings(threshold=32_000, history_generation="", allow_authored=False)
    assert native is not None
    config, context, warm = _native_scope_fixture(tmp_path, model, native)
    session = context.session
    assert session is not None
    original = session.runs[-1].messages[-1].to_dict()
    with _observe_compaction(config, context) as events:
        outcome = await _idle(model, config, context)
    assert outcome is not None
    assert bodies[0]["input"][-1] == {"type": "compaction_trigger"}
    assert "Completed as requested." in str(bodies[0]["input"][:-1])
    assert _compaction_usage_count(context.storage) == 1
    assert len(events) == 2
    assert all(
        (event.kind, event.compacted_run_count, event.compaction_summary) == ("idle", None, None) for event in events
    )
    assert events[-1].token_count_after == outcome.after_tokens
    stored = context.storage.load_session(context.session_id)
    assert stored is not None
    answer = stored.runs[-1].messages[-1].to_dict()
    assert answer["provider_data"].pop(AFTER_CHECKPOINT_KEY) == {
        "route": native.route,
        "basis": replay_basis(None, stored.runs),
        "items": _CHECKPOINT,
    }
    assert answer == original
    messages = tuple(message for run in stored.runs for message in run.messages)
    await complete(model, replace(warm, messages=(*messages, Message(role="user", content="Please continue."))))
    assert bodies[1]["input"] == [*_CHECKPOINT, {"role": "user", "content": "Please continue."}]


@pytest.mark.asyncio
async def test_native_preflight_keeps_the_entire_prefix_when_the_turn_is_empty(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Removing an empty turn must leave the final assistant anchor available for compaction."""
    wire = Wire(httpx.Response(200, json=claude_message([_SIGNED], stop_reason="compaction")))
    model, native, config, context, warm = _direct_claude_scope(tmp_path, wire, threshold=10_000)
    assert context.session is not None
    runs = context.session.runs
    request = replace(
        warm,
        messages=tuple(message for run in runs for message in run.messages),
        native_compaction=replace(native, basis=replay_basis(None, runs)),
    )
    monkeypatch.setattr(TurnMessages, "in_request_order", lambda _self: ())
    attempt = await native_checkpoint.prepare_native_before_reply(
        context,
        request_sizer(model, config, "default"),
        _FRAME,
        _inputs(config).execution_plan,
        runs,
        request,
        deadline=CompactionDeadline(60),
    )
    assert attempt is not None
    await attempt[1](None, None)
    assert wire.body()["messages"][-1]["role"] == "assistant"


@pytest.mark.asyncio
async def test_native_idle_rejects_an_oversize_checkpoint_before_hooks_or_write(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The provider's accepted call is billed even if its signed checkpoint would expand replay."""
    verbose = {**_SIGNED, "content": _LONG_PREFIX * 2}
    wire = Wire(httpx.Response(200, json=claude_message([verbose], stop_reason="compaction")))
    model, native, config, context, _warm = _direct_claude_scope(tmp_path, wire)
    _forbid_checkpoint_persist(monkeypatch)

    with _observe_compaction(config, context) as events, capture_logs() as logs:
        outcome = await _idle(model, config, context)
    assert outcome is None
    assert any(log["event"] == "Idle compaction skipped" for log in logs)
    assert not events
    assert len(wire.requests) == _compaction_usage_count(context.storage) == 1
    stored = context.storage.load_session(context.session_id)
    assert stored is not None
    assert not after_checkpoint_items(stored.runs[-1].messages[-1], native.route)


@pytest.mark.asyncio
async def test_cancelled_foreground_native_write_finishes_checkpoint_hook_and_notice(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Once the write is in flight, cancellation drains the commit and its success reports."""
    wire = Wire(httpx.Response(200, json=claude_message([_SIGNED], stop_reason="compaction")))
    model, native, config, context, _warm = _direct_claude_scope(tmp_path, wire, threshold=10_000)
    lifecycle = RecordingCompactionLifecycle()
    after_events: list[CompactionHookContext] = []

    @hook(EVENT_COMPACTION_AFTER)
    async def after(event: CompactionHookContext) -> None:
        assert [type(event) for event in lifecycle.events] == [CompactionLifecycleStart]
        after_events.append(event)

    registry = HookRegistry.from_plugins([_plugin("native-observer", [after])])
    runtime = _hook_runtime_context(
        config=config,
        runtime_paths=runtime_paths_for(config),
        registry=registry,
        session_id=context.session_id,
    )
    loop, writing, release = asyncio.get_running_loop(), asyncio.Event(), threading.Event()
    persist = persist_native_after_checkpoint

    def held_write(*args: Any, **kwargs: Any) -> bool:  # noqa: ANN401
        loop.call_soon_threadsafe(writing.set)
        assert release.wait(timeout=10)
        return persist(*args, **kwargs)

    monkeypatch.setattr(native_checkpoint, "persist_native_after_checkpoint", held_write)
    with tool_runtime_context(runtime):
        task = asyncio.create_task(_prepare(model, config, context, lifecycle=lifecycle))
        try:
            await asyncio.wait_for(writing.wait(), timeout=10)
            task.cancel()
            await asyncio.sleep(0)
        finally:
            release.set()
        with pytest.raises(asyncio.CancelledError):
            await task

    stored = context.storage.load_session(context.session_id)
    assert stored is not None
    assert after_checkpoint_items(stored.runs[-1].messages[-1], native.route) == [_SIGNED]
    (event,) = after_events
    assert event.kind == "native"
    assert [type(event) for event in lifecycle.events] == [CompactionLifecycleStart, CompactionOutcome]


@pytest.mark.asyncio
@pytest.mark.parametrize("expired", [True, False])
async def test_direct_claude_idle_logs_a_skipped_checkpoint(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    expired: bool,
) -> None:
    """An expired cache sends nothing; an unsigned result is billed but not attached or logged as a commit."""
    unsigned = {**_SIGNED, "signature": ""}
    wire = Wire(httpx.Response(200, json=claude_message([unsigned], stop_reason="compaction")))
    model, _native, config, context, _warm = _direct_claude_scope(tmp_path, wire)
    _forbid_checkpoint_persist(monkeypatch)
    policy = model.capabilities.prompt_cache
    assert policy is not None
    age = policy.warm_ttl_seconds + 1 if expired else 10

    with capture_logs() as logs:
        outcome = await _idle(model, config, context, age=age)
    assert outcome is None
    assert not any(log["event"] == "Idle compaction completed" for log in logs)
    (event,) = [log for log in logs if log["event"] == "Idle compaction skipped"]
    assert event["kind"] == "idle"
    assert event["reason"] == ("cache_not_warm" if expired else "native_checkpoint_unavailable")
    assert (event["idle_elapsed_s"], event["cache_age_s"]) == (_WARM_AT + age - _LAST_ACTIVITY_AT, age)
    assert event["request_tokens"] >= event["threshold_tokens"] == 8_000
    assert len(wire.requests) == _compaction_usage_count(context.storage) == int(not expired)


@pytest.mark.asyncio
async def test_foreground_native_compaction_precedes_persisting_tool_pruning(tmp_path: Path) -> None:
    """The over-budget reply gets a native attempt before a prunable tool result can disable its native policy."""
    wire = Wire(httpx.Response(200, json=claude_message([_SIGNED], stop_reason="compaction")))
    model, _native, config, context, warm = _direct_claude_scope(
        tmp_path,
        wire,
        threshold=10_000,
        large_tool_output=True,
    )
    assert config.defaults.compaction is not None
    config.defaults.compaction.replay_window_tokens = 18_000
    lifecycle = RecordingCompactionLifecycle()

    session = context.session
    assert session is not None
    prefix = replace(warm, messages=tuple(message for run in session.runs for message in run.messages))
    before = request_sizer(model, config, "default").size(prefix).tokens
    with _observe_compaction(config, context, include_before=False) as observed:
        prepared = await _prepare(
            model,
            config,
            context,
            lifecycle=lifecycle,
            frame=request_frame("New prompt. " * 300),
        )

    assert len(wire.requests) == 1
    assert _LONG_PREFIX in str(wire.body()["messages"])
    assert prepared.native_history is not None
    assert prepared.native_history.native_compaction is not None
    assert prepared.compaction_reply_outcome == "success"
    assert prepared.session is not None
    assert not read_scope_state(prepared.session).pruned_tool_output_map()
    assert prepared.session.summary is None
    outcome = completed_outcome(lifecycle)
    assert outcome.before_tokens == before
    (event,) = observed
    assert event.kind == "native"
    assert event.compacted_run_count is None
    assert (event.token_count_before, event.token_count_after) == (before, outcome.after_tokens)
    assert before > outcome.after_tokens
    assert outcome.lifecycle_notice_event_id == lifecycle.start_event_id


@pytest.mark.asyncio
@pytest.mark.parametrize("oversized", [False, True])
async def test_foreground_claude_does_not_dispatch_a_tiny_or_oversized_prefix(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    oversized: bool,
) -> None:
    """A huge incoming turn cannot by itself justify native compaction; an unfit prefix cannot be sent."""
    wire = Wire(sse_reply([{"type": "text", "text": "Answer the new prompt."}]))
    model, _native, config, context, _warm = _direct_claude_scope(
        tmp_path,
        wire,
        threshold=10_000,
        prefix_text=_LONG_PREFIX if oversized else "Brief prior work.",
        reported_tokens=130_000 if oversized else 80,
    )
    portable = summary_model("Fallback summary.")
    install_model_providers(monkeypatch, {"default": portable})
    frame = _FRAME if oversized else request_frame("Incoming prompt. " * 5_000)
    prepared = await _prepare(model, config, context, frame=frame)
    assert not wire.requests
    if oversized:
        return

    resolved = finalize_history_preparation(prepared_scope_history=prepared, frame=frame, pipeline_timing=None)
    assert resolved.compaction_decision.reason == "trigger_unreachable"
    settings = prepared.resolved_inputs.history_settings
    session = context.session
    assert session is not None
    history, summary = replayed_history(session, _SCOPE, settings, resolved.replay_plan)
    first = frame.request(history=history, summary=summary, native=resolved.native_history)
    assert first.native_compaction is not None
    before_request = mid_turn_compaction_hook(
        config=config,
        runtime_paths=runtime_paths_for(config),
        scope=_SCOPE,
        model_name="default",
        model=model,
        history_settings=settings,
        storage=RunStorage(store=context.storage, session=session, scope=_SCOPE),
        replay_plan=resolved.replay_plan,
        prompt_id=frame.turn.prompt.id,
        lifecycle=None,
        turn_recorder=None,
        inputs=prepared.resolved_inputs,
    )
    await run_loop(
        spec(model),
        list(first.messages),
        hooks=LoopHooks(before_request=(before_request,)),
        request_template=first,
    )
    assert not portable.requests
    assert len(wire.requests) == 1
    assert "Brief prior work." in str(wire.body()["messages"])
    assert "compaction" not in wire.body()


@pytest.mark.asyncio
@pytest.mark.parametrize("signed", [True, False])
async def test_direct_claude_foreground_compacts_the_persisted_prefix_or_falls_back(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    signed: bool,
) -> None:
    """Exceeding the trigger schedules native compaction first, even below the replay limit."""
    returned = _SIGNED if signed else {**_SIGNED, "signature": ""}
    wire = Wire(httpx.Response(200, json=claude_message([returned], stop_reason="compaction")))
    model, native, config, context, _warm = _direct_claude_scope(tmp_path, wire, threshold=10_000)
    portable = summary_model("Portable fallback.")
    install_model_providers(monkeypatch, {"default": portable})
    lifecycle = RecordingCompactionLifecycle()
    prepared = await _prepare(model, config, context, lifecycle=lifecycle)
    assert len(wire.requests) == 1
    assert "Continue" not in str(wire.body()["messages"])  # the new user prompt was not summarized
    session = context.session
    assert session is not None
    if signed:
        assert prepared.compaction_reply_outcome == "success"
        assert session.summary is None
        assert portable.requests == []
        assert prepared.request_size is not None
        assert prepared.request_size.tokens < 1_000
        assert prepared.compaction_decision.mode == "none"
        assert after_checkpoint_items(session.runs[-1].messages[-1], native.route) == [_SIGNED]
    else:
        assert portable.requests
        assert session.summary is not None
        assert session.summary.text == "Portable fallback."
        assert prepared.compaction_reply_outcome == "success"
        (failure,) = [event for event in lifecycle.events if isinstance(event, CompactionLifecycleFailure)]
        assert "valid native compaction checkpoint" in failure.failure_reason


@pytest.mark.asyncio
async def test_foreground_native_compaction_records_outcome_stays_native_within_limit_and_avoids_redundant_sizing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Successful on-demand native compaction records its reply outcome without falling back when within limit."""
    wire = Wire(httpx.Response(200, json=claude_message([_SIGNED], stop_reason="compaction")))
    model, native, config, context, _warm = _direct_claude_scope(tmp_path, wire, threshold=10_000)
    portable = summary_model("Unexpected portable fallback.")
    install_model_providers(monkeypatch, {"default": portable})
    # Large incoming prompt keeps the post-checkpoint request above trigger (10k) while staying well under limit (~119k).
    frame = request_frame("Incoming prompt context. " * 2_200)
    lifecycle = RecordingCompactionLifecycle()

    prepared = await _prepare(model, config, context, lifecycle=lifecycle, frame=frame)

    assert prepared.compaction_reply_outcome == "success"
    assert prepared.compaction_decision.mode == "none"
    assert prepared.compaction_decision.reason == "trigger_unreachable"
    assert prepared.native_history is not None
    assert prepared.native_history.native_compaction is not None
    assert prepared.session is not None
    assert prepared.session.summary is None
    assert not portable.requests
    assert after_checkpoint_items(prepared.session.runs[-1].messages[-1], native.route) == [_SIGNED]

    # When prepare_native_before_reply declines (tiny prefix), runtime reuses the initial sizing instead of re-sizing.
    tiny_wire = Wire()
    tiny_model, _tiny_native, tiny_config, tiny_context, _tiny_warm = _direct_claude_scope(
        tmp_path / "tiny",
        tiny_wire,
        threshold=10_000,
        prefix_text="Brief prior work.",
        reported_tokens=80,
    )
    sizer = request_sizer(tiny_model, tiny_config, "default")
    sized_requests: list[ModelRequest] = []
    real_size = RequestSizer.size

    def counting_size(self: RequestSizer, request: ModelRequest, *, now: float | None = None) -> Any:  # noqa: ANN401
        if self is sizer:
            sized_requests.append(request)
        return real_size(self, request, now=now)

    monkeypatch.setattr(RequestSizer, "size", counting_size)
    tiny_prepared = await prepare_scope_history(
        sizer=sizer,
        frame=request_frame("Incoming prompt. " * 5_000),
        resolved_inputs=_inputs(tiny_config),
        runtime_paths=runtime_paths_for(tiny_config),
        config=tiny_config,
        scope_context=tiny_context,
        compaction_lifecycle=None,
        pipeline_timing=None,
        allow_native_compaction=True,
    )
    assert tiny_prepared.compaction_reply_outcome == "none"
    assert tiny_prepared.compaction_decision.reason == "trigger_unreachable"
    # Once for the provisional full request and once for the prefix eligibility check; no redundant re-sizing after decline.
    assert len(sized_requests) == 2
    assert sum("Incoming prompt." in str(req.messages[-1].content) for req in sized_requests) == 1
    assert not tiny_wire.requests


@pytest.mark.asyncio
async def test_foreground_native_compaction_falls_back_when_post_checkpoint_request_exceeds_reachable_trigger(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With fixed input below trigger, a post-checkpoint request still above trigger falls back to portable compaction."""
    verbose_checkpoint = {
        "type": "compaction",
        "content": "<summary>" + "Detailed prior conversation recap. " * 1_100 + "</summary>",
        "signature": "sig-verbose",
    }
    wire = Wire(httpx.Response(200, json=claude_message([verbose_checkpoint], stop_reason="compaction")))
    model, _native, config, context, _warm = _direct_claude_scope(tmp_path, wire, threshold=10_000)
    portable = summary_model("Portable soft-trigger fallback.")
    install_model_providers(monkeypatch, {"default": portable})
    # Fixed input stays below the 10k trigger (~7.2k tokens), while checkpoint (~5k) + fixed input exceeds 10k.
    frame = request_frame("Incoming prompt context. " * 1_000)
    static_tokens = model.request_tokens(frame.request(history=(), summary=None, native=None))
    assert 4_000 < static_tokens < 10_000
    lifecycle = RecordingCompactionLifecycle()

    prepared = await _prepare(model, config, context, lifecycle=lifecycle, frame=frame)

    assert len(wire.requests) == 1
    assert len(portable.requests) == 1
    assert prepared.compaction_reply_outcome == "success"
    assert prepared.compaction_decision.mode == "required"
    assert prepared.compaction_decision.reason == "over_trigger_native_disabled"
    assert prepared.native_history is not None
    assert prepared.native_history.native_compaction is None
    assert prepared.session is not None
    assert prepared.session.summary is not None
    assert prepared.session.summary.text == "Portable soft-trigger fallback."


def test_incomplete_checkpoint_suppresses_earlier_checkpoint_in_claude_and_responses_serializers(
    tmp_path: Path,
) -> None:
    """When an incomplete checkpoint disables slicing on a route, neither Claude nor Responses emits earlier checkpoints."""
    route = "route-shared"
    claude_checkpoint = {
        "type": "compaction",
        "content": "<summary>Earlier Claude summary</summary>",
        "signature": "sig",
    }
    responses_checkpoint = {"type": "compaction", "id": "cmp_old", "encrypted_content": "enc-old"}
    earlier_claude = Message(
        role="assistant",
        content="Earlier Claude answer",
        provider_data={CLAUDE_BLOCKS_KEY: [{"type": "text", "text": "Earlier Claude answer"}]},
        meta=MessageMeta(
            native_compaction={
                "route": route,
                "threshold": 10_000,
                "basis": "valid-basis",
                "checkpoint_prefix": True,
                "items": [claude_checkpoint, {"type": "text", "text": "Earlier Claude answer"}],
            },
        ),
    )
    incomplete_claude = Message(
        role="assistant",
        content="Incomplete Claude answer",
        provider_data={CLAUDE_BLOCKS_KEY: [{"type": "text", "text": "Incomplete Claude answer"}]},
        meta=MessageMeta(
            native_compaction={
                "route": route,
                "threshold": 10_000,
                "basis": "",
                "checkpoint_prefix": True,
                "items": [
                    {"type": "compaction", "content": "<summary>Incomplete</summary>", "signature": "sig-bad"},
                    {"type": "text", "text": "Incomplete Claude answer"},
                ],
            },
        ),
    )
    claude_messages = [
        Message(role="user", content="Earlier canonical prompt"),
        earlier_claude,
        Message(role="user", content="Middle prompt"),
        incomplete_claude,
        Message(role="user", content="Latest prompt"),
    ]
    projected_claude = native_replay(claude_messages, route)
    assert projected_claude.messages == claude_messages
    assert projected_claude.route is None
    replayed_claude, replays_checkpoint = native_replay_messages_for_route(
        claude_messages,
        route=route,
        manual_thinking=False,
    )
    assert not replays_checkpoint
    assert len(replayed_claude) == len(claude_messages)
    assert replayed_claude[0].content == "Earlier canonical prompt"
    assert not any(
        block.get("type") == "compaction"
        for msg in replayed_claude
        for block in (msg.provider_data or {}).get(CLAUDE_BLOCKS_KEY, [])
    )

    earlier_responses = Message(
        role="assistant",
        content="Earlier Responses answer",
        meta=MessageMeta(
            native_compaction={
                "route": route,
                "threshold": 10_000,
                "basis": "valid-basis",
                "checkpoint_prefix": True,
                "items": [responses_checkpoint],
            },
        ),
    )
    incomplete_responses = Message(
        role="assistant",
        content="Incomplete Responses answer",
        meta=MessageMeta(
            native_compaction={
                "route": route,
                "threshold": 10_000,
                "basis": "",
                "checkpoint_prefix": True,
                "items": [{"type": "compaction", "id": "cmp_bad", "encrypted_content": "enc-bad"}],
            },
        ),
    )
    responses_messages = [
        Message(role="user", content="Earlier canonical prompt"),
        earlier_responses,
        Message(role="user", content="Middle prompt"),
        incomplete_responses,
        Message(role="user", content="Latest prompt"),
    ]
    native_settings = NativeCompactionReplay(route=route, threshold=10_000, basis="next-basis")
    replay_state = _responses_replay(
        responses_messages,
        store=False,
        portable_replay=True,
        native_compaction=native_settings,
    )
    assert replay_state.native_route is None
    wire_input = responses_adapter(tmp_path)._request_kwargs(
        ModelRequest(messages=tuple(responses_messages), portable_replay=True, native_compaction=native_settings),
    )["input"]
    assert not any(isinstance(item, dict) and item.get("type") == "compaction" for item in wire_input)
    rendered = json.dumps(wire_input)
    assert "Earlier canonical prompt" in rendered
    assert "Middle prompt" in rendered
    assert "Latest prompt" in rendered


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("notices", "fork_spends_budget"),
    [(True, False), (False, False), (True, True)],
    ids=["notices", "no-notices", "expiry-during-fork-preparation"],
)
async def test_foreground_native_provider_failure_reports_the_error_and_falls_back(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    notices: bool,
    fork_spends_budget: bool,
) -> None:
    """A failed native call falls back only with time left, whether or not the reply shows notices."""
    wire = Wire(
        httpx.Response(
            529,
            json={
                "type": "error",
                "error": {
                    "type": "overloaded_error",
                    "message": "The compaction endpoint is overloaded.",
                },
            },
        ),
    )
    model, _native, config, context, _warm = _direct_claude_scope(tmp_path, wire, threshold=10_000)
    lifecycle = RecordingCompactionLifecycle() if notices else None
    portable = summary_model("Portable fallback.")
    install_model_providers(monkeypatch, {"default": portable})
    if fork_spends_budget:
        now = 0.0
        timeout = _inputs(config).execution_plan.compaction_timeout_seconds

        async def expire_during_fork(*_args: object) -> None:
            nonlocal now
            now = timeout

        monkeypatch.setattr("mindroom.history.summary_call.monotonic", lambda: now)
        monkeypatch.setattr("mindroom.history.runtime._build_scope_fork", expire_during_fork)

    prepared = await _prepare(model, config, context, lifecycle=lifecycle)

    assert len(wire.requests) == 1
    assert len(portable.requests) == int(not fork_spends_budget)
    assert prepared.compaction_reply_outcome == ("timeout" if fork_spends_budget else "success")
    if lifecycle is not None:
        if fork_spends_budget:
            assert [type(event) for event in lifecycle.events] == [CompactionLifecycleStart, CompactionLifecycleFailure]
            assert _finalize(prepared).replays_persisted_history
        else:
            assert completed_outcome(lifecycle).summary == "Portable fallback."
        (failure,) = [event for event in lifecycle.events if isinstance(event, CompactionLifecycleFailure)]
        assert failure.status == "failed"
        assert "compaction endpoint is overloaded" in failure.failure_reason


@pytest.mark.asyncio
async def test_required_portable_compaction_counts_canonical_sizing_toward_deadline(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An over-limit server-managed route can spend the summary budget switching to canonical history."""
    model = responses_adapter(tmp_path, store=False)
    native = model.native_compaction_settings(threshold=10_000, history_generation="", allow_authored=False)
    assert native is not None
    assert not model.capabilities.native_compaction_client_triggered
    config, context, _warm = _native_scope_fixture(tmp_path, model, native)
    config.models["default"] = ModelConfig(provider="openai", id=model.identity.id, context_window=120_000)
    config.defaults.compaction = CompactionConfig(
        threshold_tokens=10_000,
        replay_window_tokens=12_000,
        reserve_tokens=1_000,
        timeout_seconds=10,
    )
    elapsed = 0.0
    real_size = RequestSizer.size

    def charge_canonical_size(self: RequestSizer, request: ModelRequest, *, now: float | None = None) -> RequestSize:
        nonlocal elapsed
        if self.model is model and request.native_compaction is None:
            elapsed = 10.0
        return real_size(self, request, now=now)

    monkeypatch.setattr("mindroom.history.summary_call.monotonic", lambda: elapsed)
    monkeypatch.setattr(RequestSizer, "size", charge_canonical_size)
    portable = summary_model("Unexpected portable summary.")
    install_model_providers(monkeypatch, {"default": portable})

    prepared = await _prepare(model, config, context)

    assert elapsed == 10.0
    assert prepared.compaction_decision.reason == "request_exceeds_limit"
    assert not portable.requests
    assert prepared.compaction_reply_outcome == "timeout"
    assert prepared.native_history is not None
    assert prepared.native_history.native_compaction is None
    assert _finalize(prepared).replays_persisted_history


@pytest.mark.asyncio
@pytest.mark.parametrize("native_stalls", [True, False], ids=["native-expiry", "portable-handoff"])
async def test_foreground_native_and_portable_share_the_deadline(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    native_stalls: bool,
) -> None:
    """Native expiry never starts portable compaction, and an early native failure passes only the remaining time."""
    wire = Wire(
        sse_response([{"type": "ping"}], named=True, pause_seconds=2)
        if native_stalls
        else sse_response(["provider busy"], status=529, pause_seconds=0.5),
    )
    model, _native, config, context, _warm = _direct_claude_scope(tmp_path, wire, threshold=10_000)
    config.defaults.compaction = CompactionConfig(threshold_tokens=10_000, reserve_tokens=1_000, timeout_seconds=1.0)
    portable = summary_model([Await(lambda: asyncio.sleep(0.75)), *summary_steps("Too late.")])
    install_model_providers(monkeypatch, {"default": portable})
    lifecycle = RecordingCompactionLifecycle()
    real_size = RequestSizer.size
    canonical_resizes = 0

    def count_canonical_size(self: RequestSizer, request: ModelRequest, *, now: float | None = None) -> RequestSize:
        nonlocal canonical_resizes
        canonical_resizes += int(self.model is model and request.native_compaction is None)
        return real_size(self, request, now=now)

    monkeypatch.setattr(RequestSizer, "size", count_canonical_size)

    prepared = await _prepare(model, config, context, lifecycle=lifecycle)
    assert canonical_resizes == int(not native_stalls)
    final = _finalize(prepared)

    assert len(wire.requests) == 1
    assert len(portable.requests) == (0 if native_stalls else 1)
    assert [type(event) for event in lifecycle.events] == [CompactionLifecycleStart, CompactionLifecycleFailure] * (
        1 if native_stalls else 2
    )
    failure = lifecycle.events[-1]
    assert isinstance(failure, CompactionLifecycleFailure)
    assert failure.status == prepared.compaction_reply_outcome == "timeout"
    assert final.replay_plan is not None
    assert final.replays_persisted_history
    assert prepared.session is not None
    assert prepared.session.summary is None


@pytest.mark.asyncio
async def test_ineligible_native_anchor_does_not_start_a_foreground_notice(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When a newer user message makes the assistant ineligible, only the portable attempt reports a lifecycle."""
    wire = Wire()
    model, _native, config, context, _warm = _direct_claude_scope(tmp_path, wire, threshold=10_000)
    assert context.session is not None
    trailing_user = _completed_run("last", messages=[Message(role="user", content="Please also check the test.")])
    context.storage.save_run(context.session, trailing_user, record_usage=False)
    lifecycle = RecordingCompactionLifecycle()
    install_model_providers(monkeypatch, {"default": summary_model("Portable summary.")})

    await _prepare(model, config, context, lifecycle=lifecycle)

    assert [type(event) for event in lifecycle.events] == [CompactionLifecycleStart, CompactionOutcome]
    assert not wire.requests


@pytest.mark.asyncio
async def test_successive_native_checkpoint_hooks_see_only_new_work(tmp_path: Path) -> None:
    """Both hooks observe only the active replay; the earlier checkpoint's carrier is not the old answer."""
    wire = Wire(httpx.Response(200, json=claude_message([_SIGNED], stop_reason="compaction")))
    model = route_provider("anthropic", tmp_path, wire)
    config, _paths = _make_config(
        tmp_path,
        defaults_compaction=CompactionConfig(threshold_tokens=8_000),
        models={"default": ModelConfig(provider="anthropic", id=model.identity.id, context_window=120_000)},
    )
    db = create_agent_state_storage("test_agent", tmp_path)
    session = _session("session")
    context = ScopeSessionContext(_SCOPE, db, session, session.session_id, lambda: db)
    with _observe_compaction(config, context) as observed:
        for label in ("a", "b"):
            run = _completed_run(
                label,
                messages=[
                    Message(role="user", content=f"Run {label} details. {_LONG_PREFIX}"),
                    Message(role="assistant", content=f"Answer {label}."),
                ],
            )
            run.user_id = f"@{label}:localhost"
            db.save_run(session, run, record_usage=False)
            await _prepare(model, config, context)

    assert len(wire.requests) == 2
    assert len(observed) == 4
    for pair, label in ((observed[:2], "a"), (observed[2:], "b")):
        for event in pair:
            question, answer = event.transcript
            assert question.sender == f"@{label}:localhost"
            assert question.text.startswith(f"Run {label} details.")
            assert answer.text == f"Answer {label}."


@pytest.mark.asyncio
@pytest.mark.parametrize(("later_turn", "refusal"), [(True, False), (False, False), (False, True)])
async def test_portable_fold_starts_strictly_after_readable_after_checkpoint(
    *,
    later_turn: bool,
    refusal: bool,
) -> None:
    """Portable summaries can reuse signed Claude content but never duplicate the consumed answer."""
    user = Message(role="user", content=_LONG_PREFIX)
    answer = Message(role="assistant", content="Answer already consumed by the checkpoint.")
    native = NativeCompactionReplay(route="prior-route", threshold=30_000, basis=replay_basis(None, []))
    inline = {"type": "compaction", "content": "Earlier checkpoint that produced this answer."}
    record_native_checkpoint(answer, [inline], native)
    anchor = _completed_run("anchor", messages=[user, answer])
    answer.provider_data = {
        AFTER_CHECKPOINT_KEY: {"route": "prior-route", "basis": replay_basis(None, [anchor]), "items": [_SIGNED]},
    }
    assert checkpoint_items(answer, native.route) == [_SIGNED]
    original = extract_native_checkpoint(answer)
    assert original is not None
    assert original.summary == inline["content"]
    later = _completed_run("after-checkpoint")
    runs = [anchor, later] if later_turn else [anchor]
    model = summary_model("Portable summary.")
    fallback_model = summary_model("Fallback summary.", model_id="fallback")
    primary = summary_model(ModelSafeguardRefusal(provider="fake", usage=MessageMetrics())) if refusal else model
    summarizer = _summarizer(
        primary,
        input_budget_tokens=60_000,
        fallback=SummaryModel(fallback_model, "fallback", 16_000),
    )
    chunk = await summarize_chunk(summarizer, None, runs)
    assert chunk is not None
    assert chunk.included_runs == runs
    served = fallback_model if refusal else model
    assert chunk.model_id == served.identity.id
    summary_input = str(served.requests[0].messages[-1].content)
    assert _SIGNED["content"] in summary_input
    assert "Answer already consumed" not in summary_input
    assert _LONG_PREFIX not in summary_input
    assert ("after-checkpoint answer" in summary_input) is later_turn


@pytest.mark.asyncio
@pytest.mark.parametrize("case", ["safe", "threshold-drift", "unknown-basis", "near-trigger", "unexpected", "too-big"])
async def test_openrouter_claude_idle_text_fork_respects_its_native_context(tmp_path: Path, case: str) -> None:
    """A proven cache-safe text fork keeps the managed edit and cannot fold inactive history or native output."""
    text = "Portable summary." if case != "too-big" else "A distinct detail. " * 4_000
    blocks = [{"type": "text", "text": text}]
    if case == "unexpected":
        blocks.insert(0, {"type": "compaction", "content": "An unexpected provider checkpoint."})
    wire = Wire(sse_reply(blocks))
    model = route_provider("anthropic", tmp_path, wire, extra_kwargs={"base_url": "https://openrouter.ai/api"})
    native = native_settings(model)
    assert native is not None
    assert not model.capabilities.native_compaction_on_demand
    config, context, warm = _native_scope_fixture(
        tmp_path,
        model,
        native,
        checkpoint_basis="unknown" if case == "unknown-basis" else replay_basis(None, []),
        reported_tokens={"near-trigger": 54_000, "too-big": 6_000}.get(case, 22_000),
    )
    if case == "threshold-drift":
        # Claude's context_key doesn't encode the threshold. Proof has to compare the recorded settings.
        key = warm_frame_key(context.storage.path, _SCOPE, context.session_id)
        remember_fork_frame(key, replace(warm, native_compaction=replace(native, threshold=61_000)))

    async def attempt() -> CompactionOutcome | None:
        return await _idle(model, config, context, age=1, threshold=8_000 if case != "too-big" else 6_000)

    outcome = None
    if case == "unexpected":
        with pytest.raises(CompactionSummaryIncompleteError, match="provider compacted"):
            await attempt()
    elif case == "too-big":
        with pytest.raises(SummaryBudgetExceededError, match="exceeds the history budget"):
            await attempt()
    else:
        outcome = await attempt()
    session = context.session
    assert session is not None
    if case == "safe":
        assert outcome is not None
        assert session.summary is not None
        assert session.summary.text == text
        assert not session.runs
    else:
        assert outcome is None
        assert session.summary is None
        assert len(session.runs) == 2
    if case in {"safe", "unexpected", "too-big"}:
        assert len(wire.requests) == 1
        body = wire.body()
        native_edit = model._request_body(warm).kwargs["context_management"]
        assert body["context_management"] == native_edit
        assert body["messages"][0]["content"][0] == {"type": "compaction", "content": "Earlier work."}
        assert "SYSTEM DIRECTIVE" in str(body["messages"][-1]["content"])
        assert _compaction_usage_count(context.storage) == 1
    else:
        assert not wire.requests


@pytest.mark.asyncio
async def test_native_idle_frame_is_skipped_after_summary_model_hot_reload(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A queued native frame cannot override a newly configured portable summary model."""
    wire = Wire()
    model, _native, config, context, _warm = _direct_claude_scope(tmp_path, wire)
    _forbid_checkpoint_persist(monkeypatch)
    assert config.defaults.compaction is not None
    config.defaults.compaction.model = "default"  # Explicit even when the same route would serve.

    with capture_logs() as logs:
        assert await _idle(model, config, context) is None
    assert any(log.get("fork_skip_reason") == "native_compaction_active" for log in logs)
    assert not wire.requests


_JSON_FORMAT = {"type": "json_schema", "schema": {"type": "object"}}
_THINKING_4K = {"type": "enabled", "budget_tokens": 4_096}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("old", "new", "age"),
    [
        pytest.param(
            {"request_params": {"extra_body": {"output_config": {"format": _JSON_FORMAT}}}},
            {},
            10,
            id="format",
        ),
        pytest.param({"request_params": {"tool_choice": {"type": "any"}}}, {}, 10, id="tool-choice"),
        pytest.param(
            {"thinking": _THINKING_4K},
            {
                "thinking": _THINKING_4K,
                "request_params": {"extra_body": {"thinking": {**_THINKING_4K, "budget_tokens": 8_192}}},
            },
            10,
            id="thinking",
        ),
        pytest.param(
            {"request_params": {"output_config": {"effort": "medium"}}},
            {"request_params": {"output_config": {"effort": "high"}}},
            10,
            id="effort",
        ),
        pytest.param({"extended_cache_time": False}, {"extended_cache_time": True}, 3_000, id="retention"),
    ],
)
async def test_queued_claude_native_compaction_refuses_cache_policy_drift(
    tmp_path: Path,
    old: dict[str, Any],
    new: dict[str, Any],
    age: int,
) -> None:
    """The same route is not a warm cache proof after its shaping settings or retention were reloaded."""
    wire = Wire()
    original = route_provider("anthropic", tmp_path, wire, extra_kwargs=old)
    model = route_provider("anthropic", tmp_path, wire, extra_kwargs=new)
    native = native_settings(original, threshold=32_000)
    assert native is not None
    config, context, warm = _native_scope_fixture(tmp_path, original, native)
    assert context.session is not None
    request = replace(warm, messages=tuple(message for run in context.session.runs for message in run.messages))
    assert request_sizer(original, config, "default").size(request, now=_WARM_AT + 10).cache.is_warm
    sizing = request_sizer(model, config, "default").size(request, now=_WARM_AT + age)
    assert not sizing.cache.is_warm
    if age == 3_000:
        assert original.cache_route_key != model.cache_route_key
        assert sizing.cache.is_cold

    assert await _idle(model, config, context, age=age) is None
    assert not wire.requests


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "changed",
    ["raw-key", "extra-body-key", "retention", "provider-routing", "effort", "text-format", "org", "client-org"],
)
async def test_idle_responses_native_does_not_dispatch_after_cache_routing_reload(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    changed: str,
) -> None:
    """A change in the prefix or its routing makes a previously warm Responses request unusable."""
    route = (
        {"model_id": "openai/gpt-6.2-sol", "base_url": "https://openrouter.ai/api/v1"}
        if changed == "provider-routing"
        else {}
    )
    raw = {"prompt_cache_key": "original"}
    common = {"prompt_cache_retention": "24h", "request_params": raw}
    options: dict[str, tuple[dict[str, Any], dict[str, Any]]] = {
        "raw-key": ({}, {"request_params": {"prompt_cache_key": "reloaded"}}),
        "extra-body-key": ({}, {"request_params": {**raw, "extra_body": {"prompt_cache_key": "reloaded"}}}),
        "retention": ({}, {"request_params": {**raw, "extra_body": {"prompt_cache_retention": "in_memory"}}}),
        "provider-routing": (
            {"request_params": {**raw, "extra_body": {"provider": {"only": ["openai"]}}}},
            {"request_params": {**raw, "extra_body": {"provider": {"only": ["azure"]}}}},
        ),
        "effort": ({"reasoning_effort": "low"}, {"reasoning_effort": "high"}),
        "text-format": (
            {"request_params": {**raw, "text": {"format": {"type": "text"}}}},
            {"request_params": {**raw, "extra_body": {"text": {"format": {"type": "json_object"}}}}},
        ),
        "org": ({"organization": "org-old"}, {"organization": "org-new"}),
        "client-org": (
            {"organization": "org-default", "client_params": {"organization": "org-old"}},
            {"organization": "org-default", "client_params": {"organization": "org-new"}},
        ),
    }
    old, new = options[changed]
    original = responses_adapter(tmp_path, **(common | old), **route)
    reloaded = responses_adapter(tmp_path, **(common | new), **route)
    native = original.native_compaction_settings(threshold=32_000, history_generation="", allow_authored=False)
    assert native is not None
    config, context, warm = _native_scope_fixture(tmp_path, original, native)
    assert context.session is not None
    prefix = replace(warm, messages=tuple(message for run in context.session.runs for message in run.messages))
    assert original.context_key(prefix) != reloaded.context_key(prefix)
    assert (original.cache_route_key == reloaded.cache_route_key) is (changed in {"effort", "text-format"})
    assert original.request_tokens(prefix) == reloaded.request_tokens(prefix)
    assert request_sizer(original, config, "default").size(prefix, now=_WARM_AT + 10).cache.is_warm
    assert not request_sizer(reloaded, config, "default").size(prefix, now=_WARM_AT + 10).cache.is_warm
    dispatch = Mock(side_effect=AssertionError("reloaded Responses cache routing must not dispatch"))
    monkeypatch.setattr(type(reloaded), "stream", dispatch)

    outcome = await _idle(reloaded, config, context)
    assert outcome is None
    dispatch.assert_not_called()
