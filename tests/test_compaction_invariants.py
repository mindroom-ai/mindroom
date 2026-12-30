"""Tests for the four history-compaction invariants.

1. Compacted runs stay behind their summary row and never reappear in replay (``mindroom.history.storage``).
2. Chunk progress survives interruption (``mindroom.history.storage``).
3. Summary calls send one request shape and keep only finished summaries (``mindroom.history.summary_call``).
4. Retry on provider failure is deterministic (``mindroom.history.summary_call``).

These tests exercise the owning interfaces directly, not the bot runtime.
"""
# ruff: noqa: D103, TC003

from __future__ import annotations

import asyncio
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest

from mindroom.config.agent import AgentConfig
from mindroom.config.ai_policy import AIPolicyConfig
from mindroom.config.budgets import BudgetsConfig
from mindroom.config.main import Config
from mindroom.config.models import (
    CompactionConfig,
    CompactionOverrideConfig,
    DefaultsConfig,
    ModelConfig,
    ModelPricing,
    ReasoningConfig,
)
from mindroom.constants import (
    DEFAULT_COMPACTION_TIMEOUT_SECONDS,
    RuntimePaths,
)
from mindroom.credentials.manager import get_runtime_shared_credentials_manager
from mindroom.history.compaction import compact_scope_history
from mindroom.history.policy import resolve_history_preparation_inputs
from mindroom.history.replay import HistorySummaryBudgetError, estimate_summary_text_tokens
from mindroom.history.runtime import _clear_manual_compaction_request
from mindroom.history.storage import has_queued_force_compaction, read_scope_state
from mindroom.history.summarizer import (
    ChunkState,
    Summarizer,
    SummaryModel,
    load_summarizer,
    summarize_chunk,
    summarize_runs,
)
from mindroom.history.summary_call import (
    DEFAULT_SUMMARY_RETRY_POLICY,
    CompactionSummaryIncompleteError,
    CompactionSummaryOutputLimitError,
    SummaryBudgetExceededError,
    SummaryRetryPolicy,
    _CompactionSummaryEmptyResultError,
    _SummaryRetryDecision,
    generate_compaction_summary,
)
from mindroom.history.summary_focus import format_compaction_focus, format_summary_body_budget
from mindroom.history.summary_input import SummaryInput, build_summary_input
from mindroom.history.types import (
    COMPACTION_SUMMARY_RETRY_FLOOR_TOKENS,
    CompactionOutcome,
    HistoryScope,
    HistoryScopeState,
    with_force_compaction,
)
from mindroom.llm.errors import (
    AuthenticationFailed,
    ContextWindowExceeded,
    ModelSafeguardRefusal,
    ProviderError,
    ProviderUnavailable,
)
from mindroom.llm.messages import Message
from mindroom.llm.provider import ModelIdentity, StreamProgress, TokenCounter
from mindroom.llm.runs import RunRecord, RunStatus
from mindroom.llm.usage import MessageMetrics
from mindroom.prompts import COMPACTION_SUMMARY_PROMPT
from mindroom.providers import registry
from mindroom.providers.errors import classify_provider_error, provider_failure
from mindroom.session_storage.agent_storage import create_session_storage
from mindroom.session_storage.types import ConversationSession
from mindroom.token_counting.counts import count, utf8_byte_bound
from mindroom.token_counting.families import counter_for_model, load_o200k
from mindroom.tool_system.runtime_context import live_config_context
from mindroom.tool_system.worker_routing import build_requester_execution_identity
from tests.fakes.scripted_model import Await, ScriptedModel
from tests.fakes.summary_model import formatted_summary, summary_model, summary_turn
from tests.fakes.token_counter import quarter_tokens
from tests.history_helpers import (
    _reported,
    _runtime_paths,
    _summarizer,
    codex_history_model,
    compact_runs,
    folded_run_ids,
    replay_settings,
    seed_summary,
)
from tests.runtime_fixture_helpers import bind_runtime_paths
from tests.scripted_agent_helpers import raising
from tests.support.sessions import seed_session
from tests.support.turn_mocks import install_model_providers
from tests.support.turn_preparation import prepare_history_for_run_for_test

if TYPE_CHECKING:
    from collections.abc import Callable

    from mindroom.history.types import HistoryPreparationInputs
    from mindroom.llm.provider import ModelProvider, StopReason
    from mindroom.session_storage.store import ConversationStore
    from mindroom.tool_system.worker_routing import ToolExecutionIdentity

_SCOPE = HistoryScope(kind="agent", scope_id="test_agent")
_HISTORY_SETTINGS = replay_settings()


def _provider_request() -> httpx.Request:
    return httpx.Request("POST", "https://api.example.test/v1/responses")


def _transport_failure(cause: httpx.TransportError) -> ProviderError:
    """Return the retryable error an adapter raises for a network failure before its response completed."""
    failure = provider_failure(cause, provider="fake")
    assert failure is not None
    return failure


def _retry_budget_value(
    policy: SummaryRetryPolicy,
    *,
    attempt: int,
    budget: int,
    input_tokens: int,
    error: Exception,
) -> int | None:
    decision = policy.retry_budget(
        attempt=attempt,
        budget=budget,
        input_tokens=input_tokens,
        minimum_progress_input_tokens=0,
        error=error,
    )
    return None if decision is None else decision.budget


def _chars_per_token_estimator(value: str) -> int:
    return len(value) // 4


def _make_config(
    tmp_path: Path,
    *,
    context_window: int = 64_000,
) -> tuple[Config, RuntimePaths]:
    runtime_paths = _runtime_paths(tmp_path)
    config = bind_runtime_paths(
        Config(
            agents={
                "test_agent": AgentConfig(
                    display_name="Test Agent",
                    compaction=CompactionOverrideConfig(enabled=True),
                ),
            },
            prompts={"COMPACTION_SUMMARY_PROMPT": "Summarize the conversation in plain text."},
            defaults=DefaultsConfig(tools=[], compaction=CompactionConfig()),
            models={
                "default": ModelConfig(provider="openai", id="test-model", context_window=context_window),
            },
        ),
        runtime_paths,
    )
    return config, runtime_paths


def _completed_run(run_id: str, *, marker: str | None = None, padding: int = 0) -> RunRecord:
    content = marker or f"{run_id} content"
    return RunRecord(
        run_id=run_id,
        agent_id="test_agent",
        status=RunStatus.completed,
        messages=[
            Message(role="user", content=f"{content} question {'u' * padding}"),
            Message(role="assistant", content=f"{content} answer {'a' * padding}"),
        ],
    )


def _session(runs: list[RunRecord]) -> ConversationSession:
    return ConversationSession(
        session_id="session-1",
        kind="agent",
        owner_id="test_agent",
        runs=list(runs),
        metadata=None,
        created_at=1,
    )


async def _compact(
    storage: ConversationStore,
    session: ConversationSession,
    summarizer: Summarizer,
    *,
    replay_window_tokens: int = 64_000,
) -> CompactionOutcome | None:
    """Compact ``session`` with ``summarizer``, reporting through the test lifecycle."""
    return await compact_scope_history(
        storage=storage,
        session=session,
        mode=read_scope_state(session).compaction_mode,
        summarizer=summarizer,
        available_history_budget=None,
        max_summary_tokens=None,
        replay_window_tokens=replay_window_tokens,
        threshold_tokens=None,
        before_tokens=0,
        progress=None,
        complete=_reported,
        model=ScriptedModel([]),
    )


# --- Invariant 1: compacted runs stay behind their summary row and never reappear ---


@pytest.mark.asyncio
async def test_a_stale_save_of_a_folded_run_never_replays(tmp_path: Path) -> None:
    """A later stale write of a compacted run leaves it folded behind its summary row (#1094)."""
    config, runtime_paths = _make_config(tmp_path)
    storage = create_session_storage("test_agent", config, runtime_paths, execution_identity=None)
    session = seed_session(storage, _session([_completed_run("run-1"), _completed_run("run-2")]))
    compact_runs(storage, session, ["run-1"], "summary")
    seed_session(storage, _session([_completed_run("run-1"), _completed_run("run-2")]))

    prepared = await prepare_history_for_run_for_test(
        agent_name="test_agent",
        full_prompt="Current prompt",
        session_id="session-1",
        runtime_paths=runtime_paths,
        config=config,
        execution_identity=None,
        storage=storage,
    )

    persisted = storage.load_session("session-1")
    assert persisted is not None
    assert [run.run_id for run in persisted.runs] == ["run-2"]
    assert folded_run_ids(storage) == ["run-1"]
    assert prepared.replay_plan is not None


def test_a_stale_save_of_a_folded_run_and_its_member_runs_changes_neither(tmp_path: Path) -> None:
    config, runtime_paths = _make_config(tmp_path)
    storage = create_session_storage("test_agent", config, runtime_paths, execution_identity=None)
    runs = [
        _completed_run("compacted"),
        RunRecord(run_id="child", agent_id="test_agent", parent_run_id="compacted", status=RunStatus.completed),
        _completed_run("kept"),
    ]
    session = seed_session(storage, _session(runs))
    compact_runs(storage, session, ["compacted"], "summary")
    seed_session(storage, _session(runs))

    persisted = storage.load_session("session-1")
    assert persisted is not None
    assert [run.run_id for run in persisted.runs] == ["kept"]


@pytest.mark.asyncio
async def test_a_reply_that_read_no_request_leaves_one_made_meanwhile(tmp_path: Path) -> None:
    """A reply that read no request leaves a request made while it ran for the next reply."""
    config, runtime_paths = _make_config(tmp_path)
    storage = create_session_storage("test_agent", config, runtime_paths, execution_identity=None)
    session = _session([_completed_run("run-1")])
    seed_session(storage, session)
    concurrent_session = storage.load_session("session-1")
    assert concurrent_session is not None
    storage.update_metadata(concurrent_session, with_force_compaction)

    await _clear_manual_compaction_request(storage=storage, session=session, state=HistoryScopeState())

    assert has_queued_force_compaction(storage, "session-1")


# --- Invariant 2: chunk progress survives interruption ------------------------


@pytest.mark.asyncio
async def test_chunk_progress_survives_interruption_and_restart(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An interrupted multi-chunk compaction keeps its partial summary and never re-compacts."""
    config, runtime_paths = _make_config(tmp_path)
    storage = create_session_storage("test_agent", config, runtime_paths, execution_identity=None)
    session = _session(
        [
            _completed_run("run-1", marker="RUN1-MARKER", padding=16_000),
            _completed_run("run-2", marker="RUN2-MARKER", padding=16_000),
        ],
    )
    session.metadata = with_force_compaction(session.metadata)
    seed_session(storage, session)
    first_pass_inputs: list[str] = []

    async def interrupted_summary(*, summary_input: str, **_kwargs: object) -> str:
        first_pass_inputs.append(summary_input)
        if len(first_pass_inputs) > 1:
            msg = "provider exploded"
            raise RuntimeError(msg)
        return "summary chunk 1"

    with (
        patch(
            "mindroom.history.summarizer.generate_compaction_summary",
            new=AsyncMock(side_effect=interrupted_summary),
        ),
        pytest.raises(RuntimeError, match="provider exploded"),
    ):
        await _compact(
            storage,
            session,
            _summarizer(summary_model(), 10_000),
        )

    interrupted = storage.load_session("session-1")
    assert interrupted is not None
    assert interrupted.summary is not None
    assert interrupted.summary.text == "summary chunk 1"
    assert [run.run_id for run in interrupted.runs] == ["run-2"]
    assert folded_run_ids(storage) == ["run-1"]
    assert read_scope_state(interrupted).force_compact_before_next_run is True
    assert "RUN1-MARKER" in first_pass_inputs[0]

    # A stale writer saves the already-compacted run again before the restart.
    stale_session = deepcopy(interrupted)
    stale_session.runs = [_completed_run("run-1", marker="RUN1-MARKER", padding=16_000), *interrupted.runs]
    seed_session(storage, stale_session)

    restart_inputs: list[str] = []

    async def restart_summary(*, summary_input: str, **_kwargs: object) -> str:
        restart_inputs.append(summary_input)
        return "summary chunk 2"

    install_model_providers(monkeypatch, {"default": summary_model()})
    with patch(
        "mindroom.history.summarizer.generate_compaction_summary",
        new=AsyncMock(side_effect=restart_summary),
    ):
        await prepare_history_for_run_for_test(
            agent_name="test_agent",
            full_prompt="Current prompt",
            session_id="session-1",
            runtime_paths=runtime_paths,
            config=config,
            execution_identity=None,
            storage=storage,
        )

    persisted = storage.load_session("session-1")
    assert persisted is not None
    assert persisted.summary is not None
    assert persisted.summary.text == "summary chunk 2"
    assert persisted.runs == []
    assert folded_run_ids(storage) == ["run-1", "run-2"]
    assert read_scope_state(persisted).force_compact_before_next_run is False
    # The restart consumed the partial summary and never re-summarized run-1.
    assert len(restart_inputs) == 1
    assert "summary chunk 1" in restart_inputs[0]
    assert "RUN2-MARKER" in restart_inputs[0]
    assert "RUN1-MARKER" not in restart_inputs[0]


# --- Invariant 3: one summary request shape ----------------------------------


@pytest.mark.asyncio
async def test_generate_compaction_summary_sends_the_prompt_and_input_as_one_request() -> None:
    model = summary_model("recorded summary")

    summary = await generate_compaction_summary(
        model=model,
        summary_input="conversation payload",
        summary_prompt="Summarize the conversation.",
        timeout_seconds=DEFAULT_COMPACTION_TIMEOUT_SECONDS,
        on_usage=None,
    )

    assert summary == "recorded summary"
    [request] = model.requests
    assert [(message.role, message.content) for message in request.messages] == [
        ("system", "Summarize the conversation."),
        ("user", "conversation payload"),
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("stop_reason", "error"),
    [
        ("output_limit", CompactionSummaryOutputLimitError),
        ("incomplete", CompactionSummaryIncompleteError),
        ("content_filter", CompactionSummaryIncompleteError),
        ("tool_use", CompactionSummaryIncompleteError),
    ],
)
async def test_generate_compaction_summary_refuses_a_summary_that_did_not_finish(
    stop_reason: StopReason,
    error: type[Exception],
) -> None:
    """Text cut off by the output limit or left unfinished is never persisted as the summary."""
    with pytest.raises(error):
        await generate_compaction_summary(
            model=summary_model(summary_turn("durable summary ended cleanly.", stop_reason=stop_reason)),
            summary_input="conversation payload",
            summary_prompt="Summarize the conversation.",
            timeout_seconds=DEFAULT_COMPACTION_TIMEOUT_SECONDS,
            on_usage=None,
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("stop_reason", ["end", None])
async def test_generate_compaction_summary_accepts_a_finished_summary(stop_reason: StopReason | None) -> None:
    """A summary that ended on its own is kept; a route that reports no stop reason counts as finished."""
    summary = await generate_compaction_summary(
        model=summary_model(summary_turn("durable summary ended cleanly.", stop_reason=stop_reason)),
        summary_input="conversation payload",
        summary_prompt="Summarize the conversation.",
        timeout_seconds=DEFAULT_COMPACTION_TIMEOUT_SECONDS,
        on_usage=None,
    )

    assert summary == "durable summary ended cleanly."


# --- Invariant 4: deterministic retry on provider failure ----------------------


@pytest.mark.parametrize(
    "error",
    [
        pytest.param(TimeoutError(), id="timeout"),
        pytest.param(CompactionSummaryOutputLimitError("renamed owned output-limit signal"), id="output-limit"),
    ],
)
def test_retry_policy_shrinks_on_timeout_and_output_limit(error: Exception) -> None:
    assert (
        _retry_budget_value(DEFAULT_SUMMARY_RETRY_POLICY, attempt=1, budget=16_000, input_tokens=16_000, error=error)
        == 8_000
    )


def test_retry_policy_halves_budget_for_typed_context_window_error() -> None:
    error = ContextWindowExceeded("provider-specific wording does not matter", provider="fake")

    assert (
        _retry_budget_value(
            DEFAULT_SUMMARY_RETRY_POLICY,
            attempt=1,
            budget=16_000,
            input_tokens=16_000,
            error=error,
        )
        == 8_000
    )


def test_retry_policy_propagates_second_typed_context_window_error() -> None:
    error = ContextWindowExceeded("provider-specific wording does not matter", provider="fake")

    assert (
        _retry_budget_value(
            DEFAULT_SUMMARY_RETRY_POLICY,
            attempt=2,
            budget=8_000,
            input_tokens=8_000,
            error=error,
        )
        is None
    )


def test_retry_policy_does_not_shrink_safeguard_refusal() -> None:
    """A safeguard refusal is a content decision, not a size problem: no shrink retry."""
    error = ModelSafeguardRefusal(provider="fake", usage=MessageMetrics())

    assert DEFAULT_SUMMARY_RETRY_POLICY.should_shrink(error) is False
    assert (
        _retry_budget_value(
            DEFAULT_SUMMARY_RETRY_POLICY,
            attempt=1,
            budget=16_000,
            input_tokens=16_000,
            error=error,
        )
        is None
    )


def test_retry_policy_shrinks_from_actual_serialized_input_size() -> None:
    assert (
        _retry_budget_value(
            DEFAULT_SUMMARY_RETRY_POLICY,
            attempt=1,
            budget=16_000,
            input_tokens=6_000,
            error=TimeoutError(),
        )
        == 3_000
    )


def test_retry_policy_clamps_shrink_target_to_minimum_progress_input() -> None:
    """A durable summary above half the failed input raises the shrink target instead of cancelling it."""
    decision = DEFAULT_SUMMARY_RETRY_POLICY.retry_budget(
        attempt=1,
        budget=10_000,
        input_tokens=8_573,
        minimum_progress_input_tokens=6_230,
        error=CompactionSummaryOutputLimitError("renamed owned output-limit signal"),
    )

    assert decision == _SummaryRetryDecision(budget=6_230, kind="shrink")


def test_retry_policy_declines_shrink_when_no_smaller_progress_input_exists() -> None:
    """An input already at the progress minimum gets no shrink retry."""
    assert (
        DEFAULT_SUMMARY_RETRY_POLICY.retry_budget(
            attempt=1,
            budget=10_000,
            input_tokens=6_230,
            minimum_progress_input_tokens=6_230,
            error=TimeoutError(),
        )
        is None
    )


def test_retry_policy_shrink_classification_precedes_transient_status() -> None:
    error = classify_provider_error("Request too large", provider="fake", status_code=429)
    decision = DEFAULT_SUMMARY_RETRY_POLICY.retry_budget(
        attempt=1,
        budget=16_000,
        input_tokens=6_000,
        minimum_progress_input_tokens=0,
        error=error,
    )

    assert decision == _SummaryRetryDecision(budget=3_000, kind="shrink")


def test_retry_policy_falls_through_to_transient_retry_when_input_cannot_shrink() -> None:
    error = classify_provider_error("upstream connection timed out", provider="fake", status_code=503)
    decision = DEFAULT_SUMMARY_RETRY_POLICY.retry_budget(
        attempt=1,
        budget=16_000,
        input_tokens=1_000,
        minimum_progress_input_tokens=0,
        error=error,
    )

    assert decision == _SummaryRetryDecision(budget=16_000, kind="same-budget-transient")
    assert (
        _retry_budget_value(
            DEFAULT_SUMMARY_RETRY_POLICY,
            attempt=2,
            budget=16_000,
            input_tokens=1_000,
            error=error,
        )
        is None
    )


@pytest.mark.parametrize(
    "error",
    [
        pytest.param(CompactionSummaryOutputLimitError("renamed owned output-limit signal"), id="output-limit"),
        pytest.param(TimeoutError(), id="timeout"),
    ],
)
def test_retry_policy_does_not_resend_non_transient_shrink_errors_at_floor(error: Exception) -> None:
    assert (
        _retry_budget_value(DEFAULT_SUMMARY_RETRY_POLICY, attempt=1, budget=16_000, input_tokens=1_000, error=error)
        is None
    )


@pytest.mark.parametrize("status_code", [408, 409, 429, 500, 502, 503, 504, 529])
def test_retry_policy_retries_transient_provider_errors_at_same_budget(status_code: int) -> None:
    error = classify_provider_error("temporary provider failure", provider="fake", status_code=status_code)
    decision = DEFAULT_SUMMARY_RETRY_POLICY.retry_budget(
        attempt=1,
        budget=16_000,
        input_tokens=4_000,
        minimum_progress_input_tokens=0,
        error=error,
    )

    assert decision == _SummaryRetryDecision(budget=16_000, kind="same-budget-transient")
    assert (
        _retry_budget_value(
            DEFAULT_SUMMARY_RETRY_POLICY,
            attempt=2,
            budget=16_000,
            input_tokens=4_000,
            error=error,
        )
        is None
    )


@pytest.mark.parametrize("status_code", [400, 401, 403, 404, 422])
def test_retry_policy_does_not_retry_non_transient_provider_statuses(status_code: int) -> None:
    error = classify_provider_error("provider failure", provider="fake", status_code=status_code)

    assert (
        _retry_budget_value(
            DEFAULT_SUMMARY_RETRY_POLICY,
            attempt=1,
            budget=16_000,
            input_tokens=4_000,
            error=error,
        )
        is None
    )


@pytest.mark.parametrize(
    "cause",
    [
        pytest.param(httpx.ConnectError("connection reset", request=_provider_request()), id="connection-reset"),
        pytest.param(httpx.ReadTimeout("The read operation timed out", request=_provider_request()), id="read-timeout"),
    ],
)
def test_retry_policy_retries_a_transport_failure_at_the_same_budget(cause: httpx.TransportError) -> None:
    """A network failure before the response completed may succeed unchanged, so the input is not shrunk."""
    decision = DEFAULT_SUMMARY_RETRY_POLICY.retry_budget(
        attempt=1,
        budget=16_000,
        input_tokens=4_000,
        minimum_progress_input_tokens=0,
        error=_transport_failure(cause),
    )

    assert decision == _SummaryRetryDecision(budget=16_000, kind="same-budget-transient")


def test_retry_policy_does_not_retry_a_final_provider_error() -> None:
    error = ProviderError("unclassified provider failure", provider="fake")

    assert (
        _retry_budget_value(
            DEFAULT_SUMMARY_RETRY_POLICY,
            attempt=1,
            budget=16_000,
            input_tokens=4_000,
            error=error,
        )
        is None
    )


def test_retry_policy_shrinks_on_typed_size_errors_not_on_wording() -> None:
    """Only typed size signals and the deadline shrink the input; a provider error's timeout wording never does."""
    policy = DEFAULT_SUMMARY_RETRY_POLICY

    def retry_budget(error: Exception) -> int | None:
        return _retry_budget_value(policy, attempt=1, budget=16_000, input_tokens=16_000, error=error)

    assert retry_budget(classify_provider_error("context_length_exceeded", provider="fake", status_code=400)) == 8_000
    tokens_per_minute = "Request too large for summary-model on tokens per min (TPM): Limit 30000, Requested 50000."
    assert retry_budget(classify_provider_error(tokens_per_minute, provider="fake", status_code=429)) == 8_000
    assert retry_budget(ProviderError("upstream request timed out", provider="fake")) is None
    untyped_timeout = RuntimeError(f"compaction summary timed out after {DEFAULT_COMPACTION_TIMEOUT_SECONDS}s")
    assert retry_budget(untyped_timeout) is None
    # A provider failure that mentions the context window is still the provider's to retry, not a size problem.
    assert retry_budget(classify_provider_error("context window", provider="fake", status_code=503)) == 16_000
    assert retry_budget(RuntimeError("context_length_exceeded")) is None
    assert retry_budget(RuntimeError("request too large")) is None
    assert retry_budget(classify_provider_error("input too large to cache", provider="fake", status_code=500)) == 16_000


@pytest.mark.parametrize(
    "error",
    [pytest.param(RuntimeError("boom"), id="runtime-error"), pytest.param(ValueError("401"), id="value-error")],
)
def test_retry_policy_gives_up_on_non_retryable_errors(error: Exception) -> None:
    assert (
        _retry_budget_value(DEFAULT_SUMMARY_RETRY_POLICY, attempt=1, budget=16_000, input_tokens=4_000, error=error)
        is None
    )


def test_retry_policy_gives_up_after_max_attempts() -> None:
    assert (
        _retry_budget_value(
            DEFAULT_SUMMARY_RETRY_POLICY,
            attempt=2,
            budget=16_000,
            input_tokens=16_000,
            error=TimeoutError(),
        )
        is None
    )


def test_retry_policy_clamps_to_floor_and_stops_there() -> None:
    policy = SummaryRetryPolicy(max_attempts=10)

    assert _retry_budget_value(policy, attempt=1, budget=1_500, input_tokens=1_500, error=TimeoutError()) == 1_000
    assert _retry_budget_value(policy, attempt=1, budget=1_000, input_tokens=1_000, error=TimeoutError()) is None
    assert _retry_budget_value(policy, attempt=1, budget=999, input_tokens=999, error=TimeoutError()) is None


def test_retry_schedule_halves_deterministically() -> None:
    policy = SummaryRetryPolicy(max_attempts=10)
    budgets = []
    budget = 16_000
    attempt = 1
    while (
        next_budget := _retry_budget_value(
            policy,
            attempt=attempt,
            budget=budget,
            input_tokens=budget,
            error=TimeoutError(),
        )
    ) is not None:
        budgets.append(next_budget)
        budget = next_budget
        attempt += 1

    assert budgets == [8_000, 4_000, 2_000, 1_000]


@pytest.mark.asyncio
async def test_summary_chunk_propagates_original_error_when_rebuilt_input_is_not_smaller() -> None:
    """A defensive estimate guard prevents a shrink retry from resending equal-size input."""
    run = _completed_run("run-1")
    initial_input = "original request " * 1_000
    original_error = CompactionSummaryOutputLimitError("renamed owned output-limit signal")
    generate_summary = AsyncMock(side_effect=original_error)

    with (
        patch(
            "mindroom.history.summarizer.generate_compaction_summary",
            new=generate_summary,
        ),
        patch(
            "mindroom.history.summarizer.build_summary_input",
            return_value=SummaryInput(initial_input, [run]),
        ) as rebuild_input,
        pytest.raises(CompactionSummaryOutputLimitError) as raised,
    ):
        await summarize_chunk(
            _summarizer(summary_model(), 4_000),
            None,
            [run],
        )

    assert raised.value is original_error
    # The first call builds the input; the shrink rebuild comes back no smaller.
    assert rebuild_input.call_count == 2
    generate_summary.assert_awaited_once()


@pytest.mark.asyncio
async def test_summary_chunk_honors_transient_fallthrough_for_shrink_message_at_floor() -> None:
    """A transient policy decision remains same-budget even when its message is shrinkable."""
    run = _completed_run("run-1")
    recovered_summary = "recovered summary"
    generate_summary = AsyncMock(
        side_effect=[
            classify_provider_error("upstream connection timed out", provider="fake", status_code=503),
            recovered_summary,
        ],
    )
    retry_sleep = AsyncMock()

    with (
        patch("mindroom.history.summarizer.build_summary_input", return_value=SummaryInput("original request", [run])),
        patch(
            "mindroom.history.summarizer.generate_compaction_summary",
            new=generate_summary,
        ),
        patch("mindroom.history.summarizer.asyncio.sleep", new=retry_sleep),
    ):
        generated = await summarize_chunk(
            _summarizer(summary_model(), 4_000),
            None,
            [run],
        )

    assert generated.summary is recovered_summary
    assert generated.included_runs == [run]
    assert generate_summary.await_count == 2
    assert [call.kwargs["summary_input"] for call in generate_summary.await_args_list] == [
        "original request",
        "original request",
    ]
    retry_sleep.assert_awaited_once_with(DEFAULT_SUMMARY_RETRY_POLICY.same_input_retry_delay_seconds)


@pytest.mark.asyncio
async def test_summary_chunk_shrinks_around_a_large_durable_summary() -> None:
    """A durable summary above half the failed input still gets a strictly smaller second attempt that keeps a run."""
    previous_summary = "s" * 24_000
    runs = [_completed_run(f"run-{index}", padding=2_000) for index in range(3)]
    summary_input_budget = 10_000
    initial_input, initial_runs, _ = build_summary_input(
        previous_summary=previous_summary,
        compacted_runs=runs,
        history_settings=_HISTORY_SETTINGS,
        max_input_tokens=summary_input_budget,
        token_estimator=_chars_per_token_estimator,
    )
    initial_tokens = _chars_per_token_estimator(initial_input)
    assert len(initial_runs) == 3
    assert initial_tokens > 8_000
    assert _chars_per_token_estimator(previous_summary) > initial_tokens // 2
    recovered_summary = "recovered summary"
    generate_summary = AsyncMock(
        side_effect=[CompactionSummaryOutputLimitError("renamed owned output-limit signal"), recovered_summary],
    )

    with patch("mindroom.history.summarizer.generate_compaction_summary", new=generate_summary):
        generated = await summarize_chunk(
            _summarizer(summary_model(), summary_input_budget),
            previous_summary,
            runs,
        )

    assert generated.summary is recovered_summary
    assert generate_summary.await_count == 2
    retry_input = generate_summary.await_args_list[1].kwargs["summary_input"]
    assert _chars_per_token_estimator(retry_input) < initial_tokens
    assert previous_summary in retry_input
    assert "<run " in retry_input.split("</previous_summary>")[1]
    assert [run.run_id for run in generated.included_runs] == ["run-0"]
    assert "Run truncated to fit compaction budget." in retry_input
    assert not generated.whole_run_xml


@pytest.mark.asyncio
async def test_summary_chunk_propagates_error_when_no_smaller_progress_input_exists() -> None:
    """An input at the progress minimum fails after one call without a run-less request."""
    previous_summary = "s" * 24_000
    runs = [_completed_run("run-1", padding=2_000)]
    summary_input_budget = 6_100
    _initial_input, initial_runs, _ = build_summary_input(
        previous_summary=previous_summary,
        compacted_runs=runs,
        history_settings=_HISTORY_SETTINGS,
        max_input_tokens=summary_input_budget,
        token_estimator=_chars_per_token_estimator,
    )
    assert [run.run_id for run in initial_runs] == ["run-1"]
    original_error = CompactionSummaryOutputLimitError("renamed owned output-limit signal")
    generate_summary = AsyncMock(side_effect=original_error)

    with (
        patch("mindroom.history.summarizer.generate_compaction_summary", new=generate_summary),
        pytest.raises(CompactionSummaryOutputLimitError) as raised,
    ):
        await summarize_chunk(
            _summarizer(summary_model(), summary_input_budget),
            previous_summary,
            runs,
        )

    assert raised.value is original_error
    generate_summary.assert_awaited_once()
    assert "<run " in generate_summary.await_args.kwargs["summary_input"]


@pytest.mark.asyncio
async def test_generate_compaction_summary_empty_result_raises_typed_error_with_diagnostics() -> None:
    """An empty summary response raises the typed error carrying response diagnostics."""
    with pytest.raises(
        _CompactionSummaryEmptyResultError,
        match=r"returned no result \(output_tokens=0, has_reasoning=False\)",
    ):
        await generate_compaction_summary(
            model=summary_model(""),
            summary_input="conversation payload",
            summary_prompt="Summarize the conversation.",
            timeout_seconds=DEFAULT_COMPACTION_TIMEOUT_SECONDS,
            on_usage=None,
        )


def test_retry_policy_shrinks_budget_for_empty_result() -> None:
    """Empty results may be a provider's response to an oversized request."""
    error = _CompactionSummaryEmptyResultError("summary generation returned no result")
    assert (
        _retry_budget_value(
            DEFAULT_SUMMARY_RETRY_POLICY,
            attempt=1,
            budget=16_000,
            input_tokens=16_000,
            error=error,
        )
        == 8_000
    )
    assert (
        _retry_budget_value(
            DEFAULT_SUMMARY_RETRY_POLICY,
            attempt=2,
            budget=16_000,
            input_tokens=16_000,
            error=error,
        )
        is None
    )


@pytest.mark.asyncio
async def test_claude_compaction_splits_dense_preserved_metadata_before_the_input_limit(tmp_path: Path) -> None:
    """Regression for the production request that tiktoken underestimated by 1.63x."""
    config, runtime_paths = _make_config(tmp_path)
    storage = create_session_storage("test_agent", config, runtime_paths, execution_identity=None)
    runs = []
    for run_index in range(20):
        run = _completed_run(f"run-{run_index}")
        run.metadata = {
            "durable_outcomes": [
                {
                    "name": f"outcome_{run_index}_{outcome_index}",
                    "description": "".join(
                        f"{run_index * 100_000 + outcome_index * 1_000 + value:08x}" for value in range(50)
                    ),
                }
                for outcome_index in range(20)
            ],
        }
        runs.append(run)
    session = _session(runs)
    session.metadata = with_force_compaction(session.metadata)
    seed_session(storage, session)
    summary_inputs: list[str] = []

    async def record_summary(*, summary_input: str, **_kwargs: object) -> str:
        summary_inputs.append(summary_input)
        return f"summary chunk {len(summary_inputs)}"

    summary_input_limit = 167_232
    claude = counter_for_model(ModelIdentity(id="claude-sonnet-5", provider="anthropic"))
    load_o200k()
    with patch(
        "mindroom.history.summarizer.generate_compaction_summary",
        new=AsyncMock(side_effect=record_summary),
    ):
        outcome = await _compact(
            storage,
            session,
            _summarizer(summary_model(model_id="claude-sonnet-5", token_counter=claude), summary_input_limit),
            replay_window_tokens=200_000,
        )

    assert outcome is not None
    assert outcome.compacted_run_count == 20
    # Claude counted that request at 1.63 times its o200k count, which every chunk must leave room for.
    o200k = load_o200k()
    assert all(
        len(o200k.encode(summary_input)) * 1.63 <= count(claude, summary_input) <= summary_input_limit
        for summary_input in summary_inputs
    )


@pytest.mark.asyncio
async def test_compaction_retries_empty_summary_result_with_smaller_input(tmp_path: Path) -> None:
    """An empty summary response retries with a smaller input."""
    config, runtime_paths = _make_config(tmp_path)
    storage = create_session_storage("test_agent", config, runtime_paths, execution_identity=None)
    session = _session(
        [
            _completed_run("run-1", marker="RUN1-MARKER", padding=16_000),
            _completed_run("run-2", marker="RUN2-MARKER", padding=16_000),
        ],
    )
    session.metadata = with_force_compaction(session.metadata)
    seed_session(storage, session)

    attempts: list[str] = []

    async def flaky_summary(*, summary_input: str, **_kwargs: object) -> str:
        attempts.append(summary_input)
        if len(attempts) == 1:
            msg = "summary generation returned no result (output_tokens=0, has_reasoning=False)"
            raise _CompactionSummaryEmptyResultError(msg)
        return "recovered summary"

    with patch(
        "mindroom.history.summarizer.generate_compaction_summary",
        new=AsyncMock(side_effect=flaky_summary),
    ):
        outcome = await _compact(
            storage,
            session,
            _summarizer(summary_model(), 10_000),
        )

    assert outcome is not None
    # Chunk 1 fails empty, is rebuilt smaller, then chunk 2 compacts run-2.
    assert len(attempts) == 3
    assert quarter_tokens(attempts[1]) < quarter_tokens(attempts[0])
    assert attempts[2] != attempts[1]
    persisted = storage.load_session("session-1")
    assert persisted is not None
    assert persisted.summary is not None
    assert persisted.summary.text == "recovered summary"


@pytest.mark.asyncio
async def test_summary_chunk_switches_to_fallback_once_with_unchanged_prompt_and_input() -> None:
    """A primary refusal resends the unchanged prompt and input bytes once to the fallback model."""
    run = _completed_run("run-1")
    primary = summary_model()
    fallback = summary_model(model_id="fallback-model-id")
    recovered_summary = formatted_summary("recovered summary")
    generate_summary = AsyncMock(
        side_effect=[ModelSafeguardRefusal(provider="fake", usage=MessageMetrics()), recovered_summary],
    )
    retry_sleep = AsyncMock()
    logger_mock = MagicMock()

    with (
        patch("mindroom.history.summarizer.build_summary_input", return_value=SummaryInput("original request", [run])),
        patch("mindroom.history.summarizer.generate_compaction_summary", new=generate_summary),
        patch("mindroom.history.summarizer.asyncio.sleep", new=retry_sleep),
        patch("mindroom.history.summarizer.logger", logger_mock),
    ):
        summarizer = _summarizer(
            primary,
            4_000,
            fallback=SummaryModel(fallback, "fallback-model", 4_000),
            prompt=COMPACTION_SUMMARY_PROMPT,
            timeout_seconds=420.0,
        )
        chunk_state = ChunkState(summarizer.model, summarizer.fallbacks)
        generated = await summarize_chunk(summarizer, None, [run], state=chunk_state)

    assert generated is not None
    assert generated.summary is recovered_summary
    assert generated.included_runs == [run]
    assert generated.model_id == fallback.identity.id
    assert generated.model_name == "fallback-model"
    assert chunk_state.current_model.model is fallback
    assert not chunk_state.fallbacks
    assert generate_summary.await_count == 2
    assert [call.kwargs["model"] for call in generate_summary.await_args_list] == [primary, fallback]
    assert [call.kwargs["summary_input"] for call in generate_summary.await_args_list] == [
        "original request",
        "original request",
    ]
    assert [call.kwargs["summary_prompt"] for call in generate_summary.await_args_list] == [
        COMPACTION_SUMMARY_PROMPT,
        COMPACTION_SUMMARY_PROMPT,
    ]
    assert [call.kwargs["timeout_seconds"] for call in generate_summary.await_args_list] == [420.0, 420.0]
    retry_sleep.assert_not_awaited()
    # Structured request/failure/completion logs identify the actual serving model.

    def logged(log: MagicMock, event: str, field: str) -> list[object]:
        return [call.kwargs[field] for call in log.call_args_list if call.args[0] == event]

    assert logged(logger_mock.info, "Compaction summary chunk request", "model_name") == [
        "summary-model",
        "fallback-model",
    ]
    assert logged(logger_mock.info, "Compaction summary chunk request", "timeout_seconds") == [420.0, 420.0]
    assert logged(logger_mock.warning, "Compaction summary chunk failed", "model_name") == ["summary-model"]
    assert logged(logger_mock.info, "Compaction summary chunk completed", "model_name") == ["fallback-model"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "fallback_error",
    [
        pytest.param(ModelSafeguardRefusal(provider="fake", usage=MessageMetrics()), id="fallback-refusal"),
        pytest.param(
            classify_provider_error("invalid request", provider="fake", status_code=400),
            id="fallback-failure",
        ),
    ],
)
async def test_summary_chunk_propagates_fallback_refusal_or_failure(fallback_error: Exception) -> None:
    """The fallback call is the one bounded second attempt; its errors propagate."""
    run = _completed_run("run-1")
    primary = summary_model()
    fallback = summary_model(model_id="fallback-model-id")
    generate_summary = AsyncMock(
        side_effect=[ModelSafeguardRefusal(provider="fake", usage=MessageMetrics()), fallback_error],
    )

    with (
        patch("mindroom.history.summarizer.build_summary_input", return_value=SummaryInput("original request", [run])),
        patch("mindroom.history.summarizer.generate_compaction_summary", new=generate_summary),
        pytest.raises(type(fallback_error)) as raised,
    ):
        await summarize_chunk(
            _summarizer(primary, 4_000, fallback=SummaryModel(fallback, "fallback-model", 4_000)),
            None,
            [run],
        )

    assert raised.value is fallback_error
    assert generate_summary.await_count == 2
    assert [call.kwargs["summary_input"] for call in generate_summary.await_args_list] == [
        "original request",
        "original request",
    ]


@pytest.mark.parametrize("refused", [True, False], ids=["refusal", "provider-error"])
@pytest.mark.asyncio
async def test_summary_chunk_exhausting_transient_retry_still_switches_to_fallback(*, refused: bool) -> None:
    """The per-model attempt bound does not suppress switching after an error."""
    run = _completed_run("run-1")
    primary = summary_model()
    fallback = summary_model(model_id="fallback-model-id")
    outage = classify_provider_error("temporary provider failure", provider="fake", status_code=503)
    last_error = ModelSafeguardRefusal(provider="fake", usage=MessageMetrics()) if refused else outage
    generate_summary = AsyncMock(side_effect=[outage, last_error, "recovered"])
    retry_sleep = AsyncMock()

    with (
        patch("mindroom.history.summarizer.build_summary_input", return_value=SummaryInput("original request", [run])),
        patch("mindroom.history.summarizer.generate_compaction_summary", new=generate_summary),
        patch("mindroom.history.summarizer.asyncio.sleep", new=retry_sleep),
    ):
        chunk = await summarize_chunk(
            _summarizer(primary, 4_000, fallback=SummaryModel(fallback, "fallback-model", 4_000)),
            None,
            [run],
        )

    assert chunk is not None
    assert chunk.summary == "recovered"
    assert [call.kwargs["model"] for call in generate_summary.await_args_list] == [primary, primary, fallback]
    retry_sleep.assert_awaited_once_with(DEFAULT_SUMMARY_RETRY_POLICY.same_input_retry_delay_seconds)


@pytest.mark.asyncio
@pytest.mark.parametrize("deadline", [False, True], ids=["provider-outage", "wall-deadline"])
async def test_summary_chunk_does_not_retry_or_fail_over_after_committed_work(*, deadline: bool) -> None:
    outage = ProviderUnavailable("upstream unavailable", provider="fake")
    failure_step = Await(asyncio.Event().wait) if deadline else raising(outage)
    primary = summary_model([StreamProgress(commits=True), failure_step], "would answer on retry")
    fallback = summary_model("would answer on fallback", model_id="backup")
    summarizer = _summarizer(primary, fallback=SummaryModel(fallback, "backup", 16_000), timeout_seconds=0.05)

    with pytest.raises(TimeoutError if deadline else ProviderUnavailable) as raised:
        await summarize_chunk(summarizer, None, [_completed_run("one")])

    if not deadline:
        assert raised.value is outage
    assert len(primary.requests) == 1
    assert not fallback.requests


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("committed", "base_prompt"),
    [(False, COMPACTION_SUMMARY_PROMPT), (False, "Write a maintenance handoff."), (True, COMPACTION_SUMMARY_PROMPT)],
    ids=["default-prompt", "custom-prompt", "hosted-work"],
)
async def test_summary_chunk_tightens_replay_guidance_only_before_committed_work(
    base_prompt: str,
    *,
    committed: bool,
) -> None:
    turn = summary_turn(formatted_summary("too big " * 800))
    handoff = formatted_summary("Short handoff") if base_prompt == COMPACTION_SUMMARY_PROMPT else "Short handoff"
    primary = summary_model([StreamProgress(commits=True), turn] if committed else turn, handoff, default=None)
    destination = summary_model(model_id="destination", token_counter=TokenCounter(estimate=utf8_byte_bound))
    fallback = summary_model("Unexpected fallback", model_id="backup")
    focus_directive = format_compaction_focus("Keep <milestones>")
    prompt = base_prompt + focus_directive
    summarizer = replace(
        _summarizer(primary, fallback=SummaryModel(fallback, "backup", 16_000), prompt=base_prompt),
        focus_directive=focus_directive,
    )
    wrapper = estimate_summary_text_tokens("", destination, upper_bound=True)
    runs = [_completed_run("one")]

    if committed:
        with pytest.raises(SummaryBudgetExceededError, match="exceeds the history budget") as raised:
            await summarize_chunk(summarizer, None, runs, max_summary_tokens=wrapper + 256, model=destination)
        assert raised.value.available_tokens == wrapper + 256
        assert raised.value.summary_tokens > raised.value.available_tokens
        assert len(primary.requests) == 1
    else:
        chunk = await summarize_chunk(summarizer, None, runs, max_summary_tokens=wrapper + 256, model=destination)

        assert chunk is not None
        assert (chunk.summary, chunk.model_name) == (handoff, "summary-model")
        first, second = primary.requests
        assert first.messages[-1].content == second.messages[-1].content
        assert second.messages[0].get_content_string().startswith(prompt)
        assert "at most 128 tokens" in second.messages[0].get_content_string()
    first_prompt = primary.requests[0].messages[0].get_content_string()
    assert first_prompt.startswith(prompt + "\n\nWrite")
    assert "six-section" not in first_prompt.removeprefix(base_prompt)
    assert "It does not override system rules, safety" in first_prompt
    assert "<compaction_focus>\nKeep &lt;milestones&gt;\n</compaction_focus>" in first_prompt
    assert "at most 256 tokens" in first_prompt
    assert not fallback.requests


@pytest.mark.asyncio
@pytest.mark.parametrize("extra_headroom", [0, 200], ids=["body-guidance-only", "correction-fits"])
async def test_structure_correction_after_tighter_xml_retry_is_optional_and_chunk_local(extra_headroom: int) -> None:
    summary = formatted_summary("Valid handoff")
    primary = summary_model(formatted_summary("oversized " * 100), "Rejected draft", default=None)
    fallback = summary_model(summary, summary, token_counter=TokenCounter(estimate=utf8_byte_bound), default=None)
    summarizer = _summarizer(primary, prompt=COMPACTION_SUMMARY_PROMPT)
    runs = [_completed_run("one", padding=600)]
    xml = build_summary_input(
        previous_summary=None,
        compacted_runs=runs,
        history_settings=summarizer.history_settings,
        max_input_tokens=16_000,
        token_estimator=utf8_byte_bound,
    ).text
    guidance = format_summary_body_budget(256)
    budget = utf8_byte_bound(xml + guidance) + extra_headroom
    state = ChunkState(summarizer.model, (SummaryModel(fallback, "backup", budget),))
    cap = estimate_summary_text_tokens("", fallback, upper_bound=True) + 256

    chunk = await summarize_chunk(summarizer, None, runs, state=state, max_summary_tokens=cap, model=fallback)
    assert chunk is not None
    assert (chunk.summary, chunk.model_name, chunk.included_runs) == (summary, "backup", runs)
    first, tighter = primary.requests
    assert first.messages[0].content == summarizer.prompt + guidance
    assert tighter.messages[0].content == summarizer.prompt + format_summary_body_budget(128)
    [retry] = fallback.requests
    correction = (
        "\n\nThe previous response missed the requested format. Return only the summary, "
        "with text under each Markdown heading."
    )
    assert retry.messages[0].content == summarizer.prompt + guidance + (correction if extra_headroom else "")
    assert retry.messages[-1].content == tighter.messages[-1].content == first.messages[-1].content == xml

    next_chunk = await summarize_chunk(
        summarizer,
        chunk.summary,
        [_completed_run("two")],
        state=state,
        max_summary_tokens=cap,
        model=fallback,
    )
    assert next_chunk is not None
    _, fresh = fallback.requests
    assert fresh.messages[0].content == summarizer.prompt + guidance


@pytest.mark.asyncio
async def test_cold_wrapper_byte_bound_does_not_drive_a_tighter_retry() -> None:
    destination = summary_model(token_counter=TokenCounter(estimate=lambda _text: None))
    primary = summary_model("Long draft " * 100, default=None)
    summarizer = _summarizer(primary)
    cap = estimate_summary_text_tokens("", destination, upper_bound=True) + 256

    with pytest.raises(SummaryBudgetExceededError, match="exceeds the history budget"):
        await summarize_chunk(summarizer, None, [_completed_run("one")], max_summary_tokens=cap, model=destination)

    [request] = primary.requests
    assert request.messages[0].content == summarizer.prompt


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("extra_tokens", "cold_at_start"),
    [(-1, False), (0, False), (None, False), (0, True)],
    ids=["less-than-wrapper", "just-wrapper", "zero-while-cold", "warms-before-xml"],
)
async def test_summary_chunk_fails_before_dispatch_when_only_the_replay_wrapper_fits(
    extra_tokens: int | None,
    *,
    cold_at_start: bool,
) -> None:
    cold = False

    def estimate(text: str) -> int | None:
        nonlocal cold
        if extra_tokens is None or cold:
            cold = False
            return None
        return utf8_byte_bound(text)

    primary = summary_model("would fit only without the wrapper", token_counter=TokenCounter(estimate=estimate))
    wrapper = estimate_summary_text_tokens("", primary, upper_bound=True)
    cap = 0 if extra_tokens is None else wrapper + extra_tokens
    cold = cold_at_start
    with pytest.raises(SummaryBudgetExceededError, match="exceeds the history budget"):
        await summarize_chunk(
            _summarizer(primary),
            None,
            [_completed_run("one")],
            max_summary_tokens=cap,
            model=primary,
        )
    assert not primary.requests


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("warm_on", "primary_replies", "serving_name", "cold_body_room"),
    [
        pytest.param("summary-model", ("Short handoff",), "summary-model", 1, id="primary-fits"),
        pytest.param(
            "summary-model",
            ("Long draft " * 2_500, "Short handoff"),
            "summary-model",
            5_000,
            id="retry-after-warming",
        ),
        pytest.param("backup", ("Short handoff",), "backup", -1, id="backup-fits"),
        pytest.param("summary-model", ("Long draft " * 100, TimeoutError()), "backup", 1, id="backup-after-warming"),
        pytest.param(
            "summary-model",
            (RuntimeError("summary service unavailable"),),
            "backup",
            1,
            id="backup-after-ordinary-failure",
        ),
    ],
)
async def test_cold_wrapper_estimate_does_not_reject_a_positive_replay_cap(
    warm_on: str,
    primary_replies: tuple[str | Exception, ...],
    serving_name: str,
    cold_body_room: int,
) -> None:
    warm = False

    def estimate(text: str) -> int | None:
        return (len(text) + 3) // 4 if warm else None

    def begin_attempt(name: str) -> None:
        nonlocal warm
        warm = warm or name == warm_on

    destination = summary_model(token_counter=TokenCounter(estimate=estimate))
    primary = summary_model(*primary_replies, default=None)
    fallback = summary_model("Backup handoff", default=None)
    summarizer = replace(
        _summarizer(primary, 6_000, fallback=SummaryModel(fallback, "backup", 4_000)),
        on_model_attempt=begin_attempt,
    )
    cold_wrapper = estimate_summary_text_tokens("", destination, upper_bound=True)
    cap = cold_wrapper + cold_body_room

    chunk = await summarize_chunk(summarizer, None, [_completed_run("one")], max_summary_tokens=cap, model=destination)

    assert chunk is not None
    assert chunk.model_name == serving_name
    assert estimate_summary_text_tokens(chunk.summary, destination, upper_bound=True) <= cap
    body_tokens = cap - estimate_summary_text_tokens("", destination, upper_bound=True)
    request, *retries = primary.requests
    assert request.messages[0].content == summarizer.prompt
    if len(primary_replies) > 1:
        [retry] = retries
        assert retry.messages[-1].content == request.messages[-1].content
        assert retry.messages[0].content == summarizer.prompt + format_summary_body_budget(body_tokens // 2)
    else:
        assert not retries
    assert len(fallback.requests) == (serving_name == "backup")
    if warm_on == "summary-model" and serving_name == "backup":
        [backup_request] = fallback.requests
        assert backup_request.messages[0].content == summarizer.prompt + format_summary_body_budget(body_tokens)


@pytest.mark.asyncio
async def test_optional_guidance_does_not_strand_carried_summary_or_skip_the_primary() -> None:
    budget = 4_000
    previous = "c" * (budget - 220)
    runs = [_completed_run("next", padding=4_000)]
    primary = summary_model("Short handoff", token_counter=TokenCounter(estimate=utf8_byte_bound), default=None)
    fallback = summary_model("Unneeded fallback")
    summarizer = _summarizer(primary, budget, fallback=SummaryModel(fallback, "backup", budget * 2))
    cap = estimate_summary_text_tokens("", primary, upper_bound=True) + 128
    xml, included, _ = build_summary_input(
        previous_summary=previous,
        compacted_runs=runs,
        max_input_tokens=budget,
        history_settings=summarizer.history_settings,
        token_estimator=utf8_byte_bound,
    )
    assert included == runs
    assert utf8_byte_bound(xml) <= budget < utf8_byte_bound(xml + format_summary_body_budget(128))

    chunk = await summarize_chunk(summarizer, previous, runs, max_summary_tokens=cap, model=primary)

    assert chunk is not None
    assert (chunk.summary, chunk.included_runs) == ("Short handoff", runs)
    assert not fallback.requests
    [request] = primary.requests
    assert request.messages[0].content == summarizer.prompt
    assert request.messages[-1].content == xml


@pytest.mark.asyncio
@pytest.mark.parametrize("extra_tokens", [0, 1], ids=["no-body-room", "positive-body-room"])
async def test_run_local_xml_uses_full_input_budget_without_replay_guidance(extra_tokens: int) -> None:
    input_budget = 4_000
    carried = "c" * (input_budget - 220)
    primary = summary_model(
        carried,
        "Final handoff",
        token_counter=TokenCounter(estimate=utf8_byte_bound),
        default=None,
    )
    summarizer = _summarizer(primary, input_budget)
    wrapper = estimate_summary_text_tokens("", primary, upper_bound=True)

    result = await summarize_runs(
        summarizer,
        None,
        [_completed_run("one", padding=1_200), _completed_run("two", padding=4_000)],
        max_summary_tokens=wrapper + extra_tokens,
        model=primary,
    )

    assert result == ("Final handoff", "summary-model")
    first, second = primary.requests
    assert first.messages[0].content == second.messages[0].content == summarizer.prompt
    assert utf8_byte_bound(first.messages[-1].get_content_string() + format_summary_body_budget(1)) <= input_budget
    xml = second.messages[-1].get_content_string()
    assert f"<previous_summary>\n{carried}\n</previous_summary>" in xml
    assert 'run_id="two"' in xml


@pytest.mark.asyncio
async def test_summary_guidance_leaves_room_on_intermediate_chunks_and_smaller_routes() -> None:
    primary = summary_model("First run handoff", RuntimeError("summary service unavailable"), default=None)
    fallback = summary_model("Final handoff", model_id="backup")
    summarizer = _summarizer(primary, 6_000, fallback=SummaryModel(fallback, "backup", 2_400))
    wrapper = estimate_summary_text_tokens("", primary, upper_bound=True)

    summary, served = await summarize_runs(
        summarizer,
        None,
        [_completed_run("one", padding=14_000), _completed_run("two", padding=14_000)],
        max_summary_tokens=wrapper + 5_000,
        model=primary,
        enforce_xml_budget=True,
    )

    assert (summary, served) == ("Final handoff", "backup")
    first, final = primary.requests
    [smaller] = fallback.requests
    assert "at most 1500 tokens" in first.messages[0].get_content_string()
    assert "at most 5000 tokens" in final.messages[0].get_content_string()
    assert "at most 600 tokens" in smaller.messages[0].get_content_string()
    xml = smaller.messages[-1].get_content_string()
    assert "<previous_summary>\nFirst run handoff\n</previous_summary>" in xml
    assert 'run_id="two"' in xml
    assert 'run_id="one"' not in xml


def _load_fallback_summarizer(
    inputs: HistoryPreparationInputs,
    config: Config,
    paths: RuntimePaths,
    *,
    active_model: ModelProvider | None = None,
    active_config: Config | None = None,
    execution_identity: ToolExecutionIdentity | None = None,
    on_model_attempt: Callable[[str], None] | None = None,
) -> Summarizer:
    return load_summarizer(
        inputs.execution_plan,
        inputs.history_settings,
        config=config,
        runtime_paths=paths,
        session_id="session-1",
        scope=_SCOPE,
        on_usage=None,
        active_model=active_model,
        active_config=active_config,
        execution_identity=execution_identity,
        on_model_attempt=on_model_attempt,
    )


@pytest.mark.parametrize(
    ("pinned_slot", "live_slot", "provide_bound", "can_fork", "fallbacks"),
    [
        ("personal", "personal", True, False, []),
        ("work", "personal", True, True, ["default"]),
        ("work", "personal", False, True, []),
        ("work", "api", False, True, []),
    ],
    ids=["same-id-different-slot", "retained-same-slot", "no-bound-route-do-not-substitute-live", "no-live-api"],
)
def test_summary_dispatch_respects_named_connection_on_retained_and_warm_routes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    pinned_slot: str,
    live_slot: str,
    *,
    provide_bound: bool,
    can_fork: bool,
    fallbacks: list[str],
) -> None:
    config, paths = _make_config(tmp_path)
    config.models["summary"] = codex_history_model("work")
    config.models["default"] = (
        ModelConfig(provider="openai", id="test-api", context_window=48_000)
        if live_slot == "api"
        else codex_history_model(live_slot)
    )
    config.defaults.compaction = CompactionConfig(model="summary", reserve_tokens=500)
    active_config = config.model_copy(deep=True)
    active_config.models["default"] = codex_history_model(pinned_slot)
    inputs = resolve_history_preparation_inputs(
        config=config,
        history_settings=config.resolve_scope("test_agent").history_settings,
        active_model_name="default",
        active_context_window=48_000,
        active_config=active_config,
    )
    primary = summary_model("a summary", model_id="same-upstream", provider="OpenAI Codex")
    active = summary_model("turn model", model_id="same-upstream", provider="OpenAI Codex")
    install_model_providers(monkeypatch, {"summary": primary})
    summary = _load_fallback_summarizer(
        inputs,
        config,
        paths,
        active_model=active if provide_bound else None,
        active_config=active_config,
    )
    assert summary.allow_warm_fork == can_fork
    assert [route.name for route in summary.fallbacks] == fallbacks
    assert all(route.model is active for route in summary.fallbacks)


@pytest.mark.parametrize("explicit", [None, "backup"], ids=["active-only", "configured-then-active"])
@pytest.mark.parametrize("rejection", ["refusal", "replay-budget", "rewrite-fit"])
@pytest.mark.asyncio
async def test_dedicated_summary_model_failure_on_second_chunk_falls_back_to_active_model(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    explicit: str | None,
    rejection: str,
) -> None:
    config, runtime_paths = _make_config(tmp_path)
    config.models["summary"] = ModelConfig(provider="anthropic", id="summary-model", context_window=14_000)
    if explicit:
        config.models[explicit] = ModelConfig(provider="anthropic", id="backup-model", context_window=14_000)
        config.models["summary"].fallbacks = [explicit]
    config.defaults.compaction = CompactionConfig(model="summary", reserve_tokens=500)
    settings = config.resolve_scope("test_agent").history_settings
    inputs = resolve_history_preparation_inputs(config=config, history_settings=settings, active_model_name="default")
    refusal = ModelSafeguardRefusal(provider="anthropic", usage=MessageMetrics(), model_id="summary-model")
    # The replay cap applies to the final chunk, not an intermediate summary carried into the next request.
    first_summary = "first chunk summary" + (" detail" * 500 if rejection != "refusal" else "")
    rejected = "too big " * 800
    primary = summary_model(
        first_summary,
        refusal if rejection == "refusal" else rejected,
        *([rejected] if rejection == "replay-budget" else []),
        provider="anthropic",
        default=None,
    )
    active = summary_model("integrated summary", model_id="test-model", provider="openai")
    backup = summary_model(RuntimeError("summary service unavailable"), model_id="backup-model", provider="anthropic")
    install_model_providers(monkeypatch, {"summary": primary, "backup": backup})
    summarizer = _load_fallback_summarizer(inputs, config, runtime_paths, active_model=active)
    runs = [_completed_run("one", padding=16_000), _completed_run("two", padding=16_000)]

    checked: list[str] = []

    def validate_rewrite(summary: str) -> None:
        checked.append(summary)
        if summary.startswith("too big"):
            raise HistorySummaryBudgetError(summary_tokens=1600, available_tokens=256)

    summary, served = await summarize_runs(
        summarizer,
        None,
        runs,
        max_summary_tokens=None if rejection == "rewrite-fit" else 256,
        model=active,
        enforce_xml_budget=True,
        validate_final_summary=validate_rewrite if rejection == "rewrite-fit" else None,
    )

    assert (summary, served) == ("integrated summary", "default")
    assert len(primary.requests) == (3 if rejection == "replay-budget" else 2)
    if rejection == "rewrite-fit":
        assert checked == [rejected.strip(), "integrated summary"]
    [request] = active.requests
    assert first_summary in str(request.messages[-1].content)
    assert "two content" in str(request.messages[-1].content)
    assert "one content" not in str(request.messages[-1].content)
    assert len(backup.requests) == int(explicit is not None)
    if explicit:
        assert backup.requests[0].messages[-1].content == request.messages[-1].content


@pytest.mark.asyncio
async def test_active_model_takes_over_when_a_later_chunk_outgrows_the_configured_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config, paths = _make_config(tmp_path)
    config.defaults.compaction = CompactionConfig(model="summary", reserve_tokens=5_000)
    config.models["summary"] = ModelConfig(provider="anthropic", id="summary-model", context_window=48_000)
    config.models["backup"] = ModelConfig(provider="openai", id="backup-model", context_window=12_000)
    config.models["summary"].fallbacks = ["backup"]
    settings = config.resolve_scope("test_agent").history_settings
    inputs = resolve_history_preparation_inputs(config=config, history_settings=settings, active_model_name="default")
    handoff = "Prior work from backup: " + "note " * 3_400
    primary = summary_model(ModelSafeguardRefusal(provider="anthropic", usage=MessageMetrics()), provider="anthropic")
    backup = summary_model(handoff, model_id="backup-model", provider="openai", default=None)
    active = summary_model("Final summary", model_id="test-model", provider="openai", default=None)
    install_model_providers(monkeypatch, {"summary": primary, "backup": backup})
    summarizer = _load_fallback_summarizer(inputs, config, paths, active_model=active)

    result = await summarize_runs(summarizer, None, [_completed_run(run, padding=6_500) for run in ("one", "two")])

    assert result == ("Final summary", "default")
    [first] = backup.requests
    [second] = active.requests
    assert "one content" in first.messages[-1].get_content_string()
    assert "two content" not in first.messages[-1].get_content_string()
    text = second.messages[-1].get_content_string()
    assert handoff.strip() in text
    assert "two content" in text
    assert "one content" not in text


@pytest.mark.asyncio
async def test_larger_active_fallback_rebuilds_the_full_run_after_an_excerpt_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config, paths = _make_config(tmp_path)
    config.defaults.compaction = CompactionConfig(model="summary", reserve_tokens=5_000)
    config.models["summary"] = ModelConfig(
        provider="anthropic",
        id="summary-model",
        context_window=48_000,
        fallbacks=["backup"],
    )
    config.models["backup"] = ModelConfig(provider="openai", id="backup-model", context_window=12_000)
    settings = config.resolve_scope("test_agent").history_settings
    inputs = resolve_history_preparation_inputs(config=config, history_settings=settings, active_model_name="default")
    primary = summary_model(ModelSafeguardRefusal(provider="anthropic"), provider="anthropic")
    rejected = AuthenticationFailed("bad key", provider="openai")
    backup = summary_model(rejected, model_id="backup-model", provider="openai")
    active = summary_model("Full summary", model_id="test-model", provider="openai")
    install_model_providers(monkeypatch, {"summary": primary, "backup": backup})
    summarizer = _load_fallback_summarizer(inputs, config, paths, active_model=active)
    run = _completed_run("oversized", padding=24_000)
    final_fact = "The delivery moved to Dock 17."
    run.messages[-1].content = f"{run.messages[-1].get_content_string()} {final_fact}"

    assert await summarize_runs(summarizer, None, [run]) == ("Full summary", "default")

    [first], [second], [third] = primary.requests, backup.requests, active.requests
    excerpt = second.messages[-1].get_content_string()
    full = third.messages[-1].get_content_string()
    assert "Run truncated to fit compaction budget." in excerpt
    assert final_fact not in excerpt
    assert final_fact in full
    assert full == first.messages[-1].get_content_string()


@pytest.mark.asyncio
async def test_flat_fallback_graph_rechunks_and_sticks_to_the_serving_model(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config, paths = _make_config(tmp_path)
    config.defaults.compaction = CompactionConfig(model="summary", reserve_tokens=500)
    config.models["inner-only"] = ModelConfig(provider="openai", id="inner-only", context_window=48_000)
    config.models["backup"] = ModelConfig(
        provider="openai",
        id="outer-backup",
        context_window=12_000,
        fallbacks=["inner-only"],
    )
    config.models["summary"] = ModelConfig(
        provider="openai",
        id="summary-model",
        context_window=14_000,
        fallbacks=["inner-only", "backup"],
    )
    outage = classify_provider_error("Unavailable", provider="OpenAI", status_code=503)
    primary = summary_model(outage, outage, provider="OpenAI", default=None)
    inner = summary_model(outage, outage, model_id="inner-only", provider="OpenAI", default=None)
    backup = summary_model("First summary", "Final summary", model_id="outer-backup", provider="OpenAI", default=None)
    adapters = {model.identity.id: model for model in (primary, inner, backup)}
    monkeypatch.setattr(registry, "_build_adapter", lambda model, *_args, **_kwargs: adapters[model.id])
    settings = config.resolve_scope("test_agent").history_settings
    inputs = resolve_history_preparation_inputs(config=config, history_settings=settings, active_model_name="default")
    attempts: list[str] = []
    summarizer = _load_fallback_summarizer(inputs, config, paths, on_model_attempt=attempts.append)

    result = await summarize_runs(summarizer, None, [_completed_run(run, padding=16_000) for run in ("one", "two")])

    assert result == ("Final summary", "backup")
    assert attempts == ["summary", "summary", "inner-only", "inner-only", "backup", "backup"]
    assert (len(primary.requests), len(inner.requests), len(backup.requests)) == (2, 2, 2)
    first, second = backup.requests
    assert "one content" in str(first.messages[-1].content)
    assert "two content" not in str(first.messages[-1].content)
    assert "First summary" in str(second.messages[-1].content)
    assert "two content" in str(second.messages[-1].content)
    assert all(not req.overrides.allow_fallbacks for provider in adapters.values() for req in provider.requests)


@pytest.mark.asyncio
async def test_implicit_active_compaction_fallback_does_not_expand_its_own_chain(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config, paths = _make_config(tmp_path)
    config.defaults.compaction = CompactionConfig(model="summary", reserve_tokens=500)
    config.models["summary"] = ModelConfig(provider="anthropic", id="summary-model", context_window=48_000)
    config.models["backup"] = ModelConfig(provider="openai", id="backup-model", context_window=48_000)
    config.models["default"].fallbacks = ["backup"]
    outage = classify_provider_error("Active model unavailable", provider="OpenAI", status_code=503)
    primary = summary_model(ModelSafeguardRefusal(provider="anthropic"), provider="Anthropic")
    active = summary_model(outage, outage, provider="OpenAI", model_id="test-model", default=None)
    backup = summary_model("Should not run", provider="OpenAI", model_id="backup-model")
    install_model_providers(monkeypatch, {"summary": primary, "default": active, "backup": backup})
    settings = config.resolve_scope("test_agent").history_settings
    inputs = resolve_history_preparation_inputs(config=config, history_settings=settings, active_model_name="default")
    summarizer = _load_fallback_summarizer(
        inputs,
        config,
        paths,
        active_model=registry.build_model_provider(config, paths, "default"),
    )

    with pytest.raises(ProviderError, match="Active model unavailable"):
        await summarize_runs(summarizer, None, [_completed_run("one")])
    assert (len(primary.requests), len(active.requests), len(backup.requests)) == (1, 2, 0)


@pytest.mark.asyncio
@pytest.mark.parametrize("active_ref", ["default@high", "default@low"], ids=["default-level", "different-level"])
async def test_compaction_does_not_repeat_a_refused_active_route_at_its_default_level(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    active_ref: str,
) -> None:
    config, paths = _make_config(tmp_path)
    config.defaults.compaction = CompactionConfig(model="summary", reserve_tokens=500)
    config.models["default"].reasoning = ReasoningConfig(levels=["low", "high"], default="high")
    config.models["summary"] = ModelConfig(
        provider="openai",
        id="summary-model",
        context_window=48_000,
        fallbacks=["default", "backup"],
    )
    config.models["backup"] = ModelConfig(provider="openai", id="backup-model", context_window=48_000)
    settings = config.resolve_scope("test_agent").history_settings
    inputs = resolve_history_preparation_inputs(
        config=config,
        history_settings=settings,
        active_model_name=active_ref,
        active_context_window=12_000,
    )
    primary, unbound, active, backup = (
        summary_model(ModelSafeguardRefusal(provider="openai"), model_id=model_id, default=None)
        for model_id in ("summary-model", "test-model", "test-model", "backup-model")
    )
    install_model_providers(monkeypatch, {"summary": primary, "default": unbound, "backup": backup})
    attempts: list[str] = []
    summarizer = _load_fallback_summarizer(inputs, config, paths, active_model=active, on_model_attempt=attempts.append)

    with pytest.raises(ModelSafeguardRefusal):
        await summarize_runs(summarizer, None, [_completed_run("one")])

    expected = ["summary", "default", "backup"]
    distinct_level = active_ref == "default@low"
    if distinct_level:
        expected.append(active_ref)
    assert attempts == expected
    assert len(active.requests) == 1
    assert len(unbound.requests) == int(distinct_level)
    if not distinct_level:
        bound, following = summarizer.fallbacks
        assert bound.input_budget_tokens < following.input_budget_tokens


@pytest.mark.parametrize(
    ("alias", "reload"),
    [("backup", False), ("default", False), ("default", True)],
    ids=["identical-alias", "same-config", "reloaded-config"],
)
def test_authored_fallback_reuses_only_the_same_bound_alias(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    alias: str,
    *,
    reload: bool,
) -> None:
    config, paths = _make_config(tmp_path)
    config.defaults.compaction = CompactionConfig(model="summary", reserve_tokens=500)
    config.models["backup"] = config.models["default"].model_copy()
    config.models["summary"] = ModelConfig(provider="anthropic", id="summary-model", context_window=48_000)
    config.models["summary"].fallbacks = [alias]
    creds = get_runtime_shared_credentials_manager(paths)
    for name in ("default", "backup"):
        creds.save_credentials(f"model:{name}", {"api_key": f"test-{name}"})
    identity = build_requester_execution_identity(agent_name="test_agent", runtime_paths=paths, requester_id="@a:test")
    active_config = config.model_copy(deep=True) if reload else config
    settings = config.resolve_scope("test_agent").history_settings
    inputs = resolve_history_preparation_inputs(
        config=config,
        history_settings=settings,
        active_model_name="default",
        active_context_window=12_000,
    )
    builds: list[str | None] = []

    def build_adapter(
        model: ModelConfig,
        _config: Config,
        _paths: RuntimePaths,
        *,
        execution_identity: ToolExecutionIdentity | None,
        codex_requester_id: str | None,
    ) -> ModelProvider:
        assert codex_requester_id is None
        assert execution_identity is identity
        builds.append(model.api_key)
        return summary_model(provider=model.provider, model_id=model.id)

    monkeypatch.setattr(registry, "_build_adapter", build_adapter)
    active = registry.build_model_provider(active_config, paths, execution_identity=identity)
    assert builds.pop() == "test-default"
    summarizer = _load_fallback_summarizer(
        inputs,
        config,
        paths,
        active_model=active,
        active_config=active_config,
        execution_identity=identity,
    )

    assert [model.name for model in summarizer.fallbacks] == (
        ["backup", "default"] if alias == "backup" else ["default"]
    )
    assert summarizer.fallbacks[-1].model is active
    assert builds == [None]
    assert (
        summarizer.fallbacks[-1].input_budget_tokens
        == inputs.execution_plan.compaction_fallbacks[-1].input_budget_tokens
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("primary_refuses", [False, True], ids=["healthy-primary", "fallback-needed"])
async def test_compaction_builds_fallbacks_only_when_reached(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    primary_refuses: bool,
) -> None:
    config, paths = _make_config(tmp_path)
    config.defaults.compaction = CompactionConfig(reserve_tokens=500)
    config.models["default"].fallbacks = ["cloud", "backup", "unused"]
    config.models["default"].tags = ["local"]
    credentials = get_runtime_shared_credentials_manager(paths)
    for name in ("cloud", "backup", "unused"):
        config.models[name] = ModelConfig(
            provider="openai",
            id=name,
            context_window=48_000,
            tags=["cloud" if name == "cloud" else "local"],
        )
        credentials.save_credentials(f"model:{name}", {"api_key": f"test-{name}"})
    settings = config.resolve_scope("test_agent").history_settings
    inputs = resolve_history_preparation_inputs(config=config, history_settings=settings, active_model_name="default")
    builds: list[tuple[str, str | None]] = []

    def build_adapter(model: ModelConfig, *_args: object, **_kwargs: object) -> ModelProvider:
        builds.append((model.id, model.api_key))
        reply = (
            ModelSafeguardRefusal(provider="openai")
            if primary_refuses and model.id == "test-model"
            else f"Summary by {model.id}"
        )
        return summary_model(reply, provider=model.provider, model_id=model.id)

    monkeypatch.setattr(registry, "_build_adapter", build_adapter)
    live = config
    with live_config_context(lambda: live):
        summarizer = _load_fallback_summarizer(inputs, config, paths)
        assert [candidate.name for candidate in summarizer.fallbacks] == ["cloud", "backup", "unused"]
        assert [model_id for model_id, _ in builds] == ["test-model"]
        # A formerly eligible fallback must be skipped before its credentials or SDK are loaded.
        live = config.model_copy(update={"ai_policy": AIPolicyConfig(default=["local"])})
        expected = ("Summary by backup", "backup") if primary_refuses else ("Summary by test-model", "default")
        assert await summarize_runs(summarizer, None, [_completed_run("one")]) == expected

    assert builds[1:] == ([("backup", "test-backup")] if primary_refuses else [])


@pytest.mark.asyncio
async def test_denied_authored_alias_does_not_displace_the_authorized_active_model(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config, paths = _make_config(tmp_path)
    config.defaults.compaction = CompactionConfig(model="summary", reserve_tokens=500)
    config.models["backup"] = config.models["default"].model_copy()
    config.models["default"].tags = ["allowed"]
    config.models["summary"] = ModelConfig(
        provider="anthropic",
        id="summary-model",
        context_window=48_000,
        tags=["allowed"],
    )
    config.models["summary"].fallbacks = ["backup"]
    config.ai_policy = AIPolicyConfig(default=["allowed"])
    primary = summary_model(ModelSafeguardRefusal(provider="anthropic", usage=MessageMetrics()), provider="anthropic")
    active = summary_model("Authorized summary", model_id="test-model", provider="openai", default=None)
    adapters = {model.identity.id: model for model in (primary, active)}
    monkeypatch.setattr(registry, "_build_adapter", lambda model, *_args, **_kwargs: adapters[model.id])
    settings = config.resolve_scope("test_agent").history_settings
    inputs = resolve_history_preparation_inputs(config=config, history_settings=settings, active_model_name="default")
    summarizer = _load_fallback_summarizer(
        inputs,
        config,
        paths,
        active_model=registry.build_model_provider(config, paths),
    )

    assert await summarize_runs(summarizer, None, [_completed_run("one")]) == ("Authorized summary", "default")
    assert len(active.requests) == 1


@pytest.mark.asyncio
async def test_compaction_rechecks_live_policy_and_budget_before_dispatch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config, paths = _make_config(tmp_path)
    config.defaults.compaction = CompactionConfig(reserve_tokens=500)
    config.models["default"].fallbacks = ["cloud", "paid", "free"]
    config.models["default"].tags = ["local"]
    config.models["cloud"] = ModelConfig(provider="openai", id="cloud", context_window=48_000, tags=["cloud"])
    config.models["paid"] = ModelConfig(
        provider="openai",
        id="paid",
        context_window=48_000,
        tags=["local"],
        pricing=ModelPricing(input=1, output=1),
    )
    config.models["free"] = ModelConfig(provider="openai", id="free", context_window=48_000, tags=["local"])
    config.budgets = BudgetsConfig(fallback_model="free", monthly_limit_usd=1)
    live = config
    monitor = MagicMock(caps={})
    monitor._spend_usd.return_value = 0.0
    monkeypatch.setattr(registry, "current_budget_monitor", lambda: monitor)
    primary = summary_model(ModelSafeguardRefusal(provider="openai"), model_id="test-model")
    cloud, paid, free = (summary_model(f"Summary by {name}", model_id=name) for name in ("cloud", "paid", "free"))
    install_model_providers(monkeypatch, {"default": primary, "cloud": cloud, "paid": paid, "free": free})
    identity = build_requester_execution_identity(agent_name="test_agent", runtime_paths=paths, requester_id="@a:test")
    settings = config.resolve_scope("test_agent").history_settings
    inputs = resolve_history_preparation_inputs(config=config, history_settings=settings, active_model_name="default")

    with live_config_context(lambda: live):
        summarizer = _load_fallback_summarizer(inputs, config, paths, execution_identity=identity)
        assert [model.name for model in summarizer.fallbacks] == ["cloud", "paid", "free"]
        live = config.model_copy(update={"ai_policy": AIPolicyConfig(default=["local"])})
        monitor._spend_usd.return_value = 1.0
        assert await summarize_runs(summarizer, None, [_completed_run("one")]) == ("Summary by free", "free")

    assert not cloud.requests
    assert not paid.requests
    assert len(primary.requests) == len(free.requests) == 1


@pytest.mark.asyncio
async def test_compaction_loads_a_fallback_that_becomes_eligible_during_the_primary_request(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config, paths = _make_config(tmp_path)
    config.defaults.compaction = CompactionConfig(reserve_tokens=500)
    config.models["default"].tags = ["local"]
    config.models["default"].fallbacks = ["cloud"]
    config.models["cloud"] = ModelConfig(provider="openai", id="cloud", context_window=48_000, tags=["cloud"])
    live = config.model_copy(update={"ai_policy": AIPolicyConfig(default=["local"])})
    built: list[str] = []
    primary_id = config.models["default"].id

    async def allow_cloud() -> None:
        nonlocal live
        assert built == [primary_id]
        live = config

    primary = ScriptedModel(
        [[Await(allow_cloud), raising(ModelSafeguardRefusal(provider="OpenAI"))]],
        identity=ModelIdentity(id=primary_id, provider="OpenAI"),
    )
    cloud = summary_model("Summary by cloud", model_id="cloud")

    def build_adapter(model: ModelConfig, *_args: object, **_kwargs: object) -> ModelProvider:
        built.append(model.id)
        return {primary_id: primary, "cloud": cloud}[model.id]

    monkeypatch.setattr(registry, "_build_adapter", build_adapter)
    settings = config.resolve_scope("test_agent").history_settings
    inputs = resolve_history_preparation_inputs(config=config, history_settings=settings, active_model_name="default")

    with live_config_context(lambda: live):
        summarizer = _load_fallback_summarizer(inputs, config, paths)
        assert built == [primary_id]
        assert await summarize_runs(summarizer, None, [_completed_run("one")]) == ("Summary by cloud", "cloud")

    assert built == [primary_id, "cloud"]
    assert len(primary.requests) == len(cloud.requests) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("lowered", [False, True], ids=["new-zero-cap", "lowered-cap-with-retargeted-budget-fallback"])
async def test_retargeted_implicit_active_fallback_still_obeys_the_live_cap(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    lowered: bool,
) -> None:
    config, paths = _make_config(tmp_path)
    config.defaults.compaction = CompactionConfig(model="summary", reserve_tokens=500)
    config.models["summary"] = ModelConfig(provider="openai", id="summary-model", context_window=48_000)
    config.models["default"].pricing = ModelPricing(input=1, output=1)
    if lowered:
        config.budgets = BudgetsConfig(fallback_model="summary", monthly_limit_usd=10)
    live = config.model_copy(deep=True)
    live.models["default"] = ModelConfig(provider="openai", id="replacement", context_window=48_000)
    live.budgets = BudgetsConfig(fallback_model="default" if lowered else "summary", monthly_limit_usd=int(lowered))
    settings = live.resolve_scope("test_agent").history_settings
    inputs = resolve_history_preparation_inputs(
        config=live,
        history_settings=settings,
        active_model_name="default",
        active_config=config,
        active_context_window=48_000,
        pin_active_context_window=True,
    )
    refusal = ModelSafeguardRefusal(provider="openai")
    primary = summary_model(refusal)
    active = summary_model("Must not send the summary to the retained paid route", model_id="test-model")
    install_model_providers(monkeypatch, {"summary": primary})
    identity = build_requester_execution_identity(agent_name="test_agent", runtime_paths=paths, requester_id="@a:test")
    monitor = MagicMock(caps={})
    monitor._spend_usd.return_value = 1 if lowered else 0
    monkeypatch.setattr(registry, "current_budget_monitor", lambda: monitor)

    with live_config_context(lambda: live):
        summarizer = _load_fallback_summarizer(
            inputs,
            live,
            paths,
            active_model=active,
            active_config=config,
            execution_identity=identity,
        )
        with pytest.raises(ModelSafeguardRefusal) as error:
            await summarize_runs(summarizer, None, [_completed_run("one")])

    assert error.value is refusal
    assert len(primary.requests) == 1
    assert not active.requests


@pytest.mark.asyncio
async def test_unloadable_dedicated_summary_model_uses_active_model(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config, runtime_paths = _make_config(tmp_path)
    config.models["summary"] = ModelConfig(provider="anthropic", id="summary-model", context_window=14_000)
    config.defaults.compaction = CompactionConfig(model="summary", reserve_tokens=500)
    settings = config.resolve_scope("test_agent").history_settings
    inputs = resolve_history_preparation_inputs(config=config, history_settings=settings, active_model_name="default")
    # The dedicated model cannot be built; the active one is still usable.
    active = summary_model("recovered summary", model_id="test-model", provider="openai")
    install_model_providers(monkeypatch, {})

    summarizer = _load_fallback_summarizer(inputs, config, runtime_paths, active_model=active)
    summary, served = await summarize_runs(summarizer, None, [_completed_run("one")])
    assert (summary, served, len(active.requests)) == ("recovered summary", "default", 1)


@pytest.mark.asyncio
@pytest.mark.parametrize("backup_window", [6_000, 10_000], ids=["smaller", "same-size"])
async def test_promoted_summary_model_guidance_uses_configured_primary_budget(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    backup_window: int,
) -> None:
    config, paths = _make_config(tmp_path)
    config.defaults.compaction = CompactionConfig(model="summary", reserve_tokens=500)
    config.models["summary"] = ModelConfig(
        provider="openai",
        id="summary-model",
        context_window=10_000,
        fallbacks=["backup"],
    )
    config.models["backup"] = ModelConfig(provider="openai", id="backup-model", context_window=backup_window)
    inputs = resolve_history_preparation_inputs(
        config=config,
        history_settings=config.resolve_scope("test_agent").history_settings,
        active_model_name="default",
    )
    backup = summary_model("Recovered handoff", model_id="backup-model", default=None)
    destination = summary_model(model_id="test-model")
    # The configured primary cannot load; the backup is promoted before any request is sent.
    install_model_providers(monkeypatch, {"backup": backup})
    summarizer = load_summarizer(
        inputs.execution_plan,
        inputs.history_settings,
        config=config,
        runtime_paths=paths,
        session_id="session-1",
        scope=_SCOPE,
        on_usage=None,
        focus="Keep milestones",
        active_model=destination,
    )
    assert summarizer.model.name == "backup"
    wrapper = estimate_summary_text_tokens("", destination, upper_bound=True)

    result = await summarize_runs(
        summarizer,
        None,
        [_completed_run("one")],
        max_summary_tokens=wrapper + 5_000,
        model=destination,
        enforce_xml_budget=True,
    )

    assert result == ("Recovered handoff", "backup")
    [request] = backup.requests
    target = summarizer.model.input_budget_tokens // 4 if backup_window < 10_000 else 5_000
    assert request.messages[0].content == summarizer.prompt + format_compaction_focus(
        "Keep milestones",
    ) + format_summary_body_budget(target)
    assert not destination.requests


@pytest.mark.asyncio
async def test_compaction_fallback_serves_later_chunks_state_and_outcome(tmp_path: Path) -> None:
    """After a fallback switch, the fallback serves later chunks and is the reported summary model."""
    config, runtime_paths = _make_config(tmp_path)
    storage = create_session_storage("test_agent", config, runtime_paths, execution_identity=None)
    session = _session(
        [
            _completed_run("run-1", marker="RUN1-MARKER", padding=16_000),
            _completed_run("run-2", marker="RUN2-MARKER", padding=16_000),
        ],
    )
    session.metadata = with_force_compaction(session.metadata)
    seed_session(storage, session)
    primary = summary_model()
    fallback = summary_model(model_id="fallback-model-id")
    attempts: list[tuple[str, str]] = []

    async def flaky_summary(*, model: ModelProvider, summary_input: str, **_kwargs: object) -> str:
        attempts.append((model.identity.id, summary_input))
        if len(attempts) == 1:
            raise ModelSafeguardRefusal(provider="fake", usage=MessageMetrics())
        return "recovered summary"

    with patch(
        "mindroom.history.summarizer.generate_compaction_summary",
        new=AsyncMock(side_effect=flaky_summary),
    ):
        outcome = await _compact(
            storage,
            session,
            _summarizer(primary, 100_000, fallback=SummaryModel(fallback, "fallback-model", 10_000)),
        )

    assert outcome is not None
    # The primary sees both runs. Its smaller-context fallback rebuilds the
    # refused chunk with run 1, then keeps its own budget for run 2.
    assert [model_id for model_id, _ in attempts] == ["summary-model", "fallback-model-id", "fallback-model-id"]
    assert "RUN1-MARKER" in attempts[0][1]
    assert "RUN2-MARKER" in attempts[0][1]
    assert "RUN1-MARKER" in attempts[1][1]
    assert "RUN2-MARKER" not in attempts[1][1]
    assert "RUN2-MARKER" in attempts[2][1]
    assert outcome.summary_model == "fallback-model"
    persisted = storage.load_session("session-1")
    assert persisted is not None
    assert persisted.summary is not None
    assert persisted.summary.text == "recovered summary"


@pytest.mark.asyncio
async def test_small_refused_summary_request_fails_without_identical_retry_or_persistent_state(
    tmp_path: Path,
) -> None:
    """A request below the retry floor fails only its current attempt without being resent."""
    config, runtime_paths = _make_config(tmp_path)
    storage = create_session_storage("test_agent", config, runtime_paths, execution_identity=None)
    session = _session([_completed_run("run-1", marker="RUN1-MARKER")])
    session.metadata = with_force_compaction(session.metadata)
    seed_session(storage, session)
    refuse_summary = AsyncMock(side_effect=ModelSafeguardRefusal(provider="fake", usage=MessageMetrics()))

    with (
        patch("mindroom.history.summarizer.generate_compaction_summary", new=refuse_summary),
        pytest.raises(ModelSafeguardRefusal),
    ):
        await _compact(
            storage,
            session,
            _summarizer(summary_model(), 10_000),
        )

    refuse_summary.assert_awaited_once()
    assert quarter_tokens(refuse_summary.await_args.kwargs["summary_input"]) < 1_000
    persisted = storage.load_session("session-1")
    assert persisted is not None
    assert persisted.summary is None
    assert [run.run_id for run in persisted.runs] == ["run-1"]
    assert read_scope_state(persisted) == HistoryScopeState(force_compact_before_next_run=True)


@pytest.mark.asyncio
async def test_minimum_available_budget_can_issue_smaller_degradation_retry(tmp_path: Path) -> None:
    """The smallest available plan can rebuild and issue its promised smaller retry."""
    config, runtime_paths = _make_config(tmp_path)
    storage = create_session_storage("test_agent", config, runtime_paths, execution_identity=None)
    session = _session([_completed_run("run-1", marker="RUN1-MARKER", padding=4_000)])
    session.metadata = with_force_compaction(session.metadata)
    seed_session(storage, session)
    summary_input_budget = 2 * COMPACTION_SUMMARY_RETRY_FLOOR_TOKENS + 1
    attempts: list[str] = []

    async def flaky_summary(*, summary_input: str, **_kwargs: object) -> str:
        attempts.append(summary_input)
        if len(attempts) == 1:
            message = "summary generation returned no result"
            raise _CompactionSummaryEmptyResultError(message)
        return "recovered summary"

    with (
        patch(
            "mindroom.history.summarizer.generate_compaction_summary",
            new=AsyncMock(side_effect=flaky_summary),
        ),
        patch(
            "mindroom.history.summarizer.build_summary_input",
            wraps=build_summary_input,
        ) as build_summary_input_spy,
    ):
        outcome = await _compact(
            storage,
            session,
            _summarizer(summary_model(), summary_input_budget),
        )

    assert outcome is not None
    assert len(attempts) == 2
    build_budgets = [call.kwargs["max_input_tokens"] for call in build_summary_input_spy.call_args_list]
    assert build_budgets[0] == summary_input_budget
    assert build_budgets[1] < build_budgets[0]
    assert quarter_tokens(attempts[1]) < quarter_tokens(attempts[0])
    persisted = storage.load_session("session-1")
    assert persisted is not None
    assert persisted.summary is not None
    assert persisted.summary.text == "recovered summary"
    assert persisted.runs == []


@pytest.mark.asyncio
async def test_near_cap_durable_summary_with_tiny_budget_is_unavailable_without_fact_loss(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A degenerate plan is unavailable and cannot repeatedly select a compaction rewrite."""
    summary_input_budget = COMPACTION_SUMMARY_RETRY_FLOOR_TOKENS + 1
    config, runtime_paths = _make_config(tmp_path, context_window=10_000)
    storage = create_session_storage("test_agent", config, runtime_paths, execution_identity=None)
    previous_summary = ("word " * 975) + "TAIL-FACT-MUST-SURVIVE"
    session = _session([_completed_run("run-1", marker="RUN1-MARKER")])
    session.metadata = with_force_compaction(session.metadata)
    seed_session(storage, session)
    seed_summary(storage, session, _SCOPE, previous_summary)
    session = storage.load_session("session-1")
    assert session is not None
    generate_summary = AsyncMock()

    with patch(
        "mindroom.history.summarizer.generate_compaction_summary",
        new=generate_summary,
    ):
        outcome = await _compact(
            storage,
            session,
            _summarizer(summary_model(), summary_input_budget, name="default"),
            replay_window_tokens=summary_input_budget,
        )

    assert outcome is None
    generate_summary.assert_not_awaited()
    persisted = storage.load_session("session-1")
    assert persisted is not None
    assert persisted.summary is not None
    assert persisted.summary.text == previous_summary
    assert "TAIL-FACT-MUST-SURVIVE" in persisted.summary.text
    assert [run.run_id for run in persisted.runs] == ["run-1"]
    # compact_scope_history does not own force-flag clearing; runtime preparation clears it below.
    assert read_scope_state(persisted) == HistoryScopeState(force_compact_before_next_run=True)

    runtime_generate_summary = AsyncMock()
    install_model_providers(monkeypatch, {"default": summary_model()})
    with patch(
        "mindroom.history.summarizer.generate_compaction_summary",
        new=runtime_generate_summary,
    ):
        prepared = await prepare_history_for_run_for_test(
            agent_name="test_agent",
            full_prompt="Current prompt",
            session_id="session-1",
            runtime_paths=runtime_paths,
            config=config,
            execution_identity=None,
            storage=storage,
            session=persisted,
        )

    runtime_generate_summary.assert_not_awaited()
    assert prepared.compaction_decision.reason == "compaction_unavailable"
    assert prepared.compaction_reply_outcome == "none"
    repeated = storage.load_session("session-1")
    assert repeated is not None
    assert repeated.summary is not None
    assert repeated.summary.text == previous_summary
    assert [run.run_id for run in repeated.runs] == ["run-1"]
    assert read_scope_state(repeated) == HistoryScopeState()


@pytest.mark.asyncio
async def test_two_timeouts_exhaust_current_attempt_without_persisting_suppression(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Retry exhaustion after a smaller timeout request leaves no durable policy state."""
    config, runtime_paths = _make_config(tmp_path)
    storage = create_session_storage("test_agent", config, runtime_paths, execution_identity=None)
    session = _session([_completed_run("run-1", marker="RUN1-MARKER", padding=16_000)])
    session.metadata = with_force_compaction(session.metadata)
    seed_session(storage, session)
    time_out_summary = AsyncMock(side_effect=TimeoutError)

    install_model_providers(monkeypatch, {"default": summary_model()})
    with patch("mindroom.history.summarizer.generate_compaction_summary", new=time_out_summary):
        prepared = await prepare_history_for_run_for_test(
            agent_name="test_agent",
            full_prompt="Current prompt",
            session_id="session-1",
            runtime_paths=runtime_paths,
            config=config,
            execution_identity=None,
            storage=storage,
            session=session,
        )

    attempts = [call.kwargs["summary_input"] for call in time_out_summary.await_args_list]
    assert len(attempts) == 2
    assert quarter_tokens(attempts[1]) < quarter_tokens(attempts[0])
    assert prepared.compaction_reply_outcome == "timeout"
    persisted = storage.load_session("session-1")
    assert persisted is not None
    assert persisted.summary is None
    assert [run.run_id for run in persisted.runs] == ["run-1"]
    assert read_scope_state(persisted) == HistoryScopeState()


@pytest.mark.parametrize(
    "first_error",
    [
        pytest.param(
            classify_provider_error("temporary provider failure", provider="fake", status_code=503),
            id="status-503",
        ),
        pytest.param(
            _transport_failure(httpx.ConnectError("connection reset", request=_provider_request())),
            id="transport-failure",
        ),
    ],
)
@pytest.mark.asyncio
async def test_compaction_retries_transient_provider_error_at_same_budget(
    tmp_path: Path,
    first_error: ProviderError,
) -> None:
    """A selected typed transient failure retries the same chunk and persists the result."""
    config, runtime_paths = _make_config(tmp_path)
    storage = create_session_storage("test_agent", config, runtime_paths, execution_identity=None)
    session = _session([_completed_run("run-1", marker="RUN1-MARKER", padding=4_000)])
    session.metadata = with_force_compaction(session.metadata)
    seed_session(storage, session)

    attempts: list[str] = []

    async def flaky_summary(*, summary_input: str, **_kwargs: object) -> str:
        attempts.append(summary_input)
        if len(attempts) == 1:
            raise first_error
        return "recovered summary"

    retry_sleep = AsyncMock()
    with (
        patch(
            "mindroom.history.summarizer.generate_compaction_summary",
            new=AsyncMock(side_effect=flaky_summary),
        ),
        patch("mindroom.history.summarizer.asyncio.sleep", new=retry_sleep),
    ):
        outcome = await _compact(
            storage,
            session,
            _summarizer(summary_model(), 10_000),
        )

    assert outcome is not None
    assert outcome.compacted_run_count == 1
    assert len(attempts) == 2
    assert attempts[1] == attempts[0]
    retry_sleep.assert_awaited_once_with(DEFAULT_SUMMARY_RETRY_POLICY.same_input_retry_delay_seconds)
    persisted = storage.load_session("session-1")
    assert persisted is not None
    assert persisted.summary is not None
    assert persisted.summary.text == "recovered summary"
