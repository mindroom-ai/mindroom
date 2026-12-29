"""Tests for working-session compaction rewrite, chunk persistence, and compaction hooks."""
# ruff: noqa: D103, TC003

from __future__ import annotations

import asyncio
from contextlib import nullcontext
from copy import deepcopy
from dataclasses import FrozenInstanceError, replace
from pathlib import Path
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, patch

import pytest

from mindroom.config.agent import AgentConfig, AgentPrivateConfig
from mindroom.config.models import CompactionOverrideConfig
from mindroom.constants import DEFAULT_COMPACTION_TIMEOUT_SECONDS
from mindroom.history.compaction import (
    _rewrite_working_session_for_compaction,
    compact_scope_history,
    emit_compaction_hook,
)
from mindroom.history.policy import resolve_history_preparation_inputs
from mindroom.history.replay import estimate_prompt_visible_history_tokens, estimate_summary_text_tokens
from mindroom.history.runtime import run_scope_compaction_with_lifecycle
from mindroom.history.storage import append_compaction_chunk, read_scope_seen_event_ids, read_scope_state
from mindroom.history.summarizer import SummaryModel, summarize_chunk, summarize_runs
from mindroom.history.summary_call import DEFAULT_SUMMARY_RETRY_POLICY, CompactionSummaryOutputLimitError
from mindroom.history.summary_input import build_summary_input
from mindroom.history.types import (
    CompactionLifecycleFailure,
    CompactionLifecycleProgress,
    CompactionLifecycleStart,
    HistoryScope,
    with_force_compaction,
)
from mindroom.hooks.context import CompactionHookContext, HookBindings, TranscriptLine
from mindroom.hooks.decorators import hook
from mindroom.hooks.enrichment import render_enrichment_block
from mindroom.hooks.matrix_admin import build_hook_matrix_admin
from mindroom.hooks.registry import HookRegistry, HookRegistryState
from mindroom.hooks.types import (
    BUILTIN_EVENT_NAMES,
    EVENT_COMPACTION_AFTER,
    EVENT_COMPACTION_BEFORE,
    EnrichmentItem,
    default_timeout_ms_for_event,
    validate_event_name,
)
from mindroom.llm.errors import ModelSafeguardRefusal, ProviderError, RateLimited
from mindroom.llm.message_meta import MessageMeta
from mindroom.llm.messages import Message
from mindroom.llm.provider import TokenCounter
from mindroom.llm.runs import RunRecord, RunStatus
from mindroom.llm.usage import MessageMetrics
from mindroom.message_target import MessageTarget
from mindroom.native_compaction import replay_basis
from mindroom.prompt_message_tags import render_msg_tag
from mindroom.providers.errors import classify_provider_error
from mindroom.run_metadata_keys import MATRIX_EVENT_ID_METADATA_KEY
from mindroom.session_storage import summary_rows
from mindroom.session_storage.agent_storage import create_session_storage
from mindroom.tool_system.runtime_context import tool_runtime_context
from tests.authorization_helpers import (
    make_test_tool_runtime_context,
)
from tests.fakes.scripted_model import ScriptedModel
from tests.fakes.summary_model import summary_model, summary_turn
from tests.fakes.token_counter import quarter_tokens
from tests.history_helpers import (
    _ALL_HISTORY_SETTINGS,
    RecordingCompactionLifecycle,
    StoredSummaryRow,
    _completed_run,
    _forced_compaction_context,
    _hook_runtime_context,
    _included_run_count,
    _make_config,
    _plugin,
    _reported,
    _session,
    _summarizer,
    checkpointed_answer,
    completed_outcome,
    folded_run_ids,
    log_of,
    summary_rows_of,
)
from tests.providers.openai_family_support import responses_adapter
from tests.runtime_fixture_helpers import make_conversation_reader_mock, make_relation_lookup
from tests.support.sessions import seed_session
from tests.support.turn_mocks import install_model_providers
from tests.support.turn_preparation import prepare_history_for_run_for_test

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from mindroom.history.summarizer import SummaryChunk
    from mindroom.history.types import CompactionOutcome
    from mindroom.llm.provider import ModelProvider
    from mindroom.session_storage.store import ConversationStore
    from mindroom.session_storage.types import ConversationSession


async def _rewrite_single_run(
    *,
    storage: ConversationStore,
    working_session: ConversationSession,
    selected_run_ids: tuple[str, ...] = ("run-1",),
    summary_input_budget: int = 8_000,
    max_summary_tokens: int | None = None,
    summary_model: ModelProvider | None = None,
    fallback_summary_model: ModelProvider | None = None,
    fallback_summary_model_name: str | None = None,
    fallback_summary_input_budget: int | None = None,
    served_models: list[str] | None = None,
) -> AsyncMock:
    """Fold the selected runs of a stored conversation and return the report the fold was given."""
    seed_session(storage, working_session)
    report = AsyncMock()

    async def after_persist(chunk: SummaryChunk, _compacted_run_count: int, _remaining: object) -> None:
        if served_models is not None:
            served_models.append(chunk.model_name)

    await _rewrite_working_session_for_compaction(
        storage=storage,
        persisted_session=working_session,
        summarizer=_summarizer(
            summary_model,
            summary_input_budget,
            fallback=(
                SummaryModel(
                    fallback_summary_model,
                    fallback_summary_model_name or "fallback-model",
                    fallback_summary_input_budget
                    if fallback_summary_input_budget is not None
                    else summary_input_budget,
                )
                if fallback_summary_model is not None
                else None
            ),
            session_id=working_session.session_id,
        ),
        runs=[run for run in working_session.runs if run.run_id in selected_run_ids],
        max_summary_tokens=max_summary_tokens,
        before_persist=AsyncMock(),
        after_persist=after_persist,
        report=report,
        model=ScriptedModel([]),
    )
    return report


def _assert_fold_reported(report: AsyncMock, storage: ConversationStore, run_count: int | None = None) -> None:
    """Assert what a returned rewrite result proved: a fold was stored, and reported once with the runs it folded."""
    report.assert_awaited_once()
    assert folded_run_ids(storage)
    if run_count is not None:
        assert report.await_args.args[1] == run_count


@pytest.mark.asyncio
@pytest.mark.parametrize("guided", [False, True], ids=["no-replay-cap", "guided"])
async def test_rewrite_builds_with_full_summary_input_budget(tmp_path: Path, *, guided: bool) -> None:
    """Regression for ISSUE-216: rewrite must forward the full summary_input_budget.

    Locks the contract that one healthy pass folds every selected run in one summary
    call sized at the full resolved budget, with no hidden per-call cap by any name.
    """
    config, runtime_paths = _make_config(tmp_path)
    storage = create_session_storage("test_agent", config, runtime_paths, execution_identity=None)
    runs = [
        _completed_run(
            f"run-{index}",
            messages=[
                Message(role="user", content=f"run-{index} user " + ("u" * 20_000)),
                Message(role="assistant", content=f"run-{index} assistant " + ("a" * 20_000)),
            ],
        )
        for index in range(1, 6)
    ]
    working_session = _session("session-1", runs=runs)
    wrapper = estimate_summary_text_tokens("", ScriptedModel([]), upper_bound=True)
    summary_inputs: list[str] = []

    async def fake_summary(*, summary_input: str, **_kwargs: object) -> str:
        summary_inputs.append(summary_input)
        return "merged summary"

    with (
        patch(
            "mindroom.history.summarizer.generate_compaction_summary",
            new=AsyncMock(side_effect=fake_summary),
        ),
        patch(
            "mindroom.history.summarizer.build_summary_input",
            wraps=build_summary_input,
        ) as build_summary_input_spy,
    ):
        report = await _rewrite_single_run(
            storage=storage,
            working_session=working_session,
            selected_run_ids=tuple(f"run-{index}" for index in range(1, 6)),
            summary_input_budget=110_000,
            max_summary_tokens=wrapper + 500 if guided else None,
        )

    _assert_fold_reported(report, storage, 5)
    assert len(summary_inputs) == 1
    assert build_summary_input_spy.call_count == 1
    assert build_summary_input_spy.call_args.kwargs["max_input_tokens"] == 110_000
    assert "run-1 user" in summary_inputs[0]
    assert "run-5 user" in summary_inputs[0]
    assert len(folded_run_ids(storage)) == 5


def test_build_summary_input_accounts_for_wrappers_separators_and_run_indexes() -> None:
    runs = [
        _completed_run(
            f"run-{index}",
            messages=[Message(role="user", content="payload")],
        )
        for index in range(300)
    ]
    full_input, full_runs, _ = build_summary_input(
        previous_summary="existing summary",
        compacted_runs=runs,
        max_input_tokens=1_000_000,
        history_settings=_ALL_HISTORY_SETTINGS,
        token_estimator=quarter_tokens,
    )
    assert len(full_runs) == len(runs)

    tight_budget = quarter_tokens(full_input) - 50
    summary_input, included_runs, _ = build_summary_input(
        previous_summary="existing summary",
        compacted_runs=runs,
        max_input_tokens=tight_budget,
        history_settings=_ALL_HISTORY_SETTINGS,
        token_estimator=quarter_tokens,
    )

    assert 0 < len(included_runs) < len(runs)
    assert quarter_tokens(summary_input) <= tight_budget


def test_build_summary_input_leaves_the_stored_runs_unchanged() -> None:
    """The summary input reads stored messages without copying them, so it must not strip their thinking."""
    run = _completed_run(
        "run-1",
        messages=[
            Message(role="user", content="old question"),
            Message(
                role="assistant",
                content="old answer",
                reasoning_content="old thinking",
                provider_data={"signature": "sig-old"},
            ),
            Message(role="user", content="current question"),
        ],
    )
    stored = deepcopy(run.messages)

    build_summary_input(
        previous_summary=None,
        compacted_runs=[run],
        max_input_tokens=1_000_000,
        history_settings=_ALL_HISTORY_SETTINGS,
        token_estimator=quarter_tokens,
    )

    assert run.messages == stored


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "first_error",
    [
        pytest.param(
            TimeoutError(f"compaction summary timed out after {DEFAULT_COMPACTION_TIMEOUT_SECONDS}s"),
            id="timeout",
        ),
        pytest.param(CompactionSummaryOutputLimitError("renamed owned output-limit signal"), id="output-cap"),
    ],
)
async def test_rewrite_retries_summary_with_smaller_chunk_after_shrinkable_error(
    tmp_path: Path,
    first_error: Exception,
) -> None:
    config, runtime_paths = _make_config(tmp_path)
    storage = create_session_storage("test_agent", config, runtime_paths, execution_identity=None)
    working_session = _session(
        "session-1",
        runs=[
            _completed_run(
                "run-1",
                messages=[
                    Message(role="user", content="u" * 8_000),
                    Message(role="assistant", content="a" * 8_000),
                ],
            ),
        ],
    )
    summary_inputs: list[str] = []

    async def fake_summary(*, summary_input: str, **_kwargs: object) -> str:
        summary_inputs.append(summary_input)
        if len(summary_inputs) == 1:
            raise first_error
        return "merged summary"

    with patch(
        "mindroom.history.summarizer.generate_compaction_summary",
        new=AsyncMock(side_effect=fake_summary),
    ):
        report = await _rewrite_single_run(storage=storage, working_session=working_session)

    _assert_fold_reported(report, storage)
    assert len(summary_inputs) == 2
    assert quarter_tokens(summary_inputs[1]) < quarter_tokens(summary_inputs[0])


def _filler_run(run_id: str, *, words: int, marker: str = "") -> RunRecord:
    half = "lorem ipsum dolor " * (words // 6)
    return _completed_run(
        run_id,
        messages=[
            Message(role="user", content=f"{run_id} question {half}{marker} {half}"),
            Message(role="assistant", content=f"{run_id} answer {half}{half}"),
        ],
    )


@pytest.mark.asyncio
async def test_rewrite_starts_later_chunks_at_a_shrunk_budget(tmp_path: Path) -> None:
    """A chunk that failed and shrank sets the size later chunks start at, so they do not repeat the failure."""
    config, runtime_paths = _make_config(tmp_path)
    storage = create_session_storage("test_agent", config, runtime_paths, execution_identity=None)
    run_ids = tuple(f"run-{index}" for index in range(1, 5))
    working_session = _session("session-1", runs=[_filler_run(run_id, words=1_200) for run_id in run_ids])
    timeout = TimeoutError(f"compaction summary timed out after {DEFAULT_COMPACTION_TIMEOUT_SECONDS}s")
    summary_mock = AsyncMock(side_effect=[timeout, *(f"summary {index}" for index in range(4))])

    with (
        patch("mindroom.history.summarizer.generate_compaction_summary", new=summary_mock),
        patch("mindroom.history.summarizer.build_summary_input", wraps=build_summary_input) as build_spy,
    ):
        report = await _rewrite_single_run(
            storage=storage,
            working_session=working_session,
            selected_run_ids=run_ids,
            summary_input_budget=50_000,
        )

    _assert_fold_reported(report, storage)
    budgets = [call.kwargs["max_input_tokens"] for call in build_spy.call_args_list]
    assert budgets[0] == 50_000
    assert len(budgets) > 2
    assert budgets[1:] == [budgets[1]] * (len(budgets) - 1)
    assert budgets[1] < 50_000
    assert folded_run_ids(storage) == list(run_ids)


@pytest.mark.asyncio
async def test_rewrite_keeps_a_later_run_whole_when_the_full_budget_holds_it(tmp_path: Path) -> None:
    """A later chunk grows past the shrunk size, within the model's budget, rather than truncating its first run."""
    config, runtime_paths = _make_config(tmp_path)
    storage = create_session_storage("test_agent", config, runtime_paths, execution_identity=None)
    working_session = _session(
        "session-1",
        runs=[
            _filler_run("run-1", words=1_200),
            _filler_run("run-2", words=1_200),
            _filler_run("run-3", words=6_000, marker="RUN3-MIDDLE"),
        ],
    )
    timeout = TimeoutError(f"compaction summary timed out after {DEFAULT_COMPACTION_TIMEOUT_SECONDS}s")
    summary_mock = AsyncMock(side_effect=[timeout, "first", "second"])

    with (
        patch("mindroom.history.summarizer.generate_compaction_summary", new=summary_mock),
        patch("mindroom.history.summarizer.build_summary_input", wraps=build_summary_input) as build_spy,
    ):
        report = await _rewrite_single_run(
            storage=storage,
            working_session=working_session,
            selected_run_ids=("run-1", "run-2", "run-3"),
            summary_input_budget=50_000,
        )

    _assert_fold_reported(report, storage)
    summary_inputs = [call.kwargs["summary_input"] for call in summary_mock.await_args_list]
    assert len(summary_inputs) == 3
    assert "run-3 question" not in summary_inputs[1]
    assert "RUN3-MIDDLE" in summary_inputs[2]
    assert "Run truncated to fit compaction budget." not in summary_inputs[2]
    budgets = [call.kwargs["max_input_tokens"] for call in build_spy.call_args_list]
    assert budgets[1] < budgets[2] < 50_000


@pytest.mark.asyncio
async def test_summary_starts_from_the_latest_readable_native_checkpoint() -> None:
    """A Claude checkpoint's text stands in for the summary and the history its request replayed, its own run's prompt included."""
    run_1 = _completed_run("run-1")
    run_2 = _completed_run(
        "run-2",
        messages=[
            Message(role="user", content="run-2 question"),
            checkpointed_answer(
                {"type": "compaction", "content": "OLDER CHECKPOINT"},
                replay_basis("PREVIOUS SUMMARY", [run_1]),
            ),
        ],
    )
    run_3 = _completed_run(
        "run-3",
        messages=[
            Message(role="user", content="run-3 question"),
            checkpointed_answer(
                {"type": "compaction", "content": "LATEST CHECKPOINT"},
                replay_basis("PREVIOUS SUMMARY", [run_1, run_2]),
            ),
        ],
    )
    later = replay_basis("PREVIOUS SUMMARY", [run_1, run_2, run_3])
    run_4 = _completed_run(
        "run-4",
        messages=[
            Message(role="user", content="run-4 question"),
            # An encrypted checkpoint and checkpoints whose request replayed other history are skipped.
            checkpointed_answer({"type": "compaction", "encrypted_content": "opaque"}, later),
            checkpointed_answer(
                {"type": "compaction", "content": "OTHER RUNS"},
                replay_basis("PREVIOUS SUMMARY", [run_1]),
            ),
            checkpointed_answer(
                {"type": "compaction", "content": "OTHER SUMMARY"},
                replay_basis("RETIRED", [run_1, run_2, run_3]),
            ),
            checkpointed_answer({"type": "compaction", "content": "NO BASIS"}, ""),
        ],
    )
    summary_mock = AsyncMock(return_value="merged summary")

    with patch("mindroom.history.summarizer.generate_compaction_summary", new=summary_mock):
        summary, _ = await summarize_runs(_summarizer(), "PREVIOUS SUMMARY", [run_1, run_2, run_3, run_4])

    assert summary == "merged summary"
    [call] = summary_mock.await_args_list
    summary_input = call.kwargs["summary_input"]
    for summarized in ("LATEST CHECKPOINT", "run-4 question"):
        assert summarized in summary_input
    for covered in (
        "run-3 question",
        "PREVIOUS SUMMARY",
        "OLDER CHECKPOINT",
        "OTHER RUNS",
        "OTHER SUMMARY",
        "NO BASIS",
        "run-1 question",
        "run-2 question",
    ):
        assert covered not in summary_input


@pytest.mark.asyncio
async def test_a_checkpoint_in_the_first_run_stands_in_for_the_work_before_it() -> None:
    """The run that checkpointed is read from its checkpoint on, as native replay sends it, yet still folds whole."""
    run_1 = _completed_run(
        "run-1",
        messages=[
            Message(role="user", content="run-1 question"),
            Message(role="assistant", content="EARLIER TOOL WORK"),
            checkpointed_answer({"type": "compaction", "content": "RUN-1 SO FAR"}, replay_basis(None, [])),
            Message(role="assistant", content="LATER TOOL WORK"),
        ],
    )
    run_2 = _completed_run("run-2")
    summary_mock = AsyncMock(return_value="merged summary")

    with patch("mindroom.history.summarizer.generate_compaction_summary", new=summary_mock):
        chunk = await summarize_chunk(_summarizer(), None, [run_1, run_2])

    assert chunk is not None
    # Compaction hooks read the transcript of the folded runs, so the fold keeps each run whole.
    assert chunk.included_runs == [run_1, run_2]
    summary_input = summary_mock.await_args.kwargs["summary_input"]
    for summarized in ("RUN-1 SO FAR", "answer after the checkpoint", "LATER TOOL WORK", "run-2 question"):
        assert summarized in summary_input
    for covered in ("run-1 question", "EARLIER TOOL WORK"):
        assert covered not in summary_input


@pytest.mark.asyncio
async def test_a_checkpoint_too_large_for_the_summary_input_gives_way_to_the_history_it_covers() -> None:
    """Compaction still makes progress when the checkpoint alone leaves no room for its run."""
    run_1 = _completed_run("run-1")
    run_2 = _completed_run(
        "run-2",
        messages=[
            Message(role="user", content="run-2 question"),
            checkpointed_answer(
                {"type": "compaction", "content": "word " * 20_000},
                replay_basis("PREVIOUS SUMMARY", [run_1]),
            ),
        ],
    )
    summary_mock = AsyncMock(return_value="merged summary")

    with patch("mindroom.history.summarizer.generate_compaction_summary", new=summary_mock):
        summary, _ = await summarize_runs(_summarizer(input_budget_tokens=4_000), "PREVIOUS SUMMARY", [run_1, run_2])

    assert summary == "merged summary"
    first_input = summary_mock.await_args_list[0].kwargs["summary_input"]
    assert "PREVIOUS SUMMARY" in first_input
    assert "run-1 question" in first_input


@pytest.mark.asyncio
async def test_a_fallback_too_small_for_the_checkpoint_summarizes_the_history_it_covers() -> None:
    """A safeguard refusal still reaches a fallback whose input budget the checkpoint alone exceeds."""
    run_1 = _completed_run("run-1")
    run_2 = _completed_run(
        "run-2",
        messages=[
            Message(role="user", content="run-2 question"),
            checkpointed_answer({"type": "compaction", "content": "word " * 10_000}, replay_basis(None, [run_1])),
        ],
    )
    # Too large to share the fallback's input with the first two runs, so it needs a chunk of its own.
    run_3 = _completed_run(
        "run-3",
        messages=[
            Message(role="user", content="run-3 question " + "filler " * 5_000),
            Message(role="assistant", content="ok"),
        ],
    )
    fallback = SummaryModel(summary_model(model_id="fallback-model-id"), "fallback", 4_000)
    summary_mock = AsyncMock(
        side_effect=[
            ModelSafeguardRefusal(provider="fake", usage=MessageMetrics()),
            "fallback summary",
            "final summary",
        ],
    )

    with patch("mindroom.history.summarizer.generate_compaction_summary", new=summary_mock):
        summary, _ = await summarize_runs(
            _summarizer(input_budget_tokens=30_000, fallback=fallback),
            None,
            [run_1, run_2, run_3],
        )

    assert summary == "final summary"
    inputs = [call.kwargs["summary_input"] for call in summary_mock.await_args_list]
    assert "run-1 question" in inputs[1]
    assert "run-2 question" in inputs[1]
    assert "run-3 question" not in inputs[1]
    assert "run-3 question" in inputs[2]


@pytest.mark.asyncio
async def test_checkpoint_before_an_approval_pause_does_not_cover_the_turns_it_waited_for(tmp_path: Path) -> None:
    """A completed approval sorts after the turns it waited for, which its earlier checkpoint never saw."""
    config, runtime_paths = _make_config(tmp_path)
    storage = create_session_storage("test_agent", config, runtime_paths, execution_identity=None)
    earlier = _completed_run("earlier")
    paused = _completed_run(
        "approval",
        messages=[
            Message(role="user", content="approval question"),
            checkpointed_answer({"type": "compaction", "content": "CHECKPOINT"}, replay_basis(None, [earlier])),
        ],
    )
    paused.status = RunStatus.paused
    session = _session("session-1", runs=[earlier, paused])
    seed_session(storage, session)
    intervening = _completed_run(
        "intervening",
        messages=[Message(role="user", content="INTERVENING FACT"), Message(role="assistant", content="Noted")],
    )
    storage.save_run(session, intervening, record_usage=False)
    completed = deepcopy(paused)
    completed.status = RunStatus.completed
    completed.messages.append(Message(role="assistant", content="Approval completed"))
    storage.save_run(session, completed, record_usage=False)
    loaded = storage.load_session("session-1")
    assert loaded is not None
    assert [run.run_id for run in loaded.runs] == ["earlier", "intervening", "approval"]
    summary_mock = AsyncMock(return_value="portable summary")

    with patch("mindroom.history.summarizer.generate_compaction_summary", new=summary_mock):
        report = await _rewrite_single_run(
            storage=storage,
            working_session=loaded,
            selected_run_ids=("earlier", "intervening", "approval"),
        )

    _assert_fold_reported(report, storage)
    summary_input = summary_mock.await_args.kwargs["summary_input"]
    assert "INTERVENING FACT" in summary_input
    assert "CHECKPOINT" not in summary_input


@pytest.mark.asyncio
async def test_summary_built_on_a_checkpoint_folds_its_run(tmp_path: Path) -> None:
    """The checkpoint also summarizes its own run's prompt, so redacting that prompt removes the summary built on it."""
    config, runtime_paths = _make_config(tmp_path)
    storage = create_session_storage("test_agent", config, runtime_paths, execution_identity=None)
    checkpoint_run = _completed_run(
        "run-3",
        messages=[
            Message(role="user", content="run-3 question"),
            checkpointed_answer(
                {"type": "compaction", "content": "CHECKPOINT"},
                replay_basis(None, [_completed_run("run-1"), _completed_run("run-2")]),
            ),
        ],
    )
    checkpoint_run.metadata = {MATRIX_EVENT_ID_METADATA_KEY: "$run-3"}
    working_session = _session(
        "session-1",
        runs=[_completed_run("run-1"), _completed_run("run-2"), checkpoint_run, _filler_run("run-4", words=12_000)],
    )
    summary_mock = AsyncMock(side_effect=["first", "second"])

    with patch("mindroom.history.summarizer.generate_compaction_summary", new=summary_mock):
        report = await _rewrite_single_run(
            storage=storage,
            working_session=working_session,
            selected_run_ids=("run-1", "run-2", "run-3", "run-4"),
            summary_input_budget=6_000,
        )

    _assert_fold_reported(report, storage)
    first_input = summary_mock.await_args_list[0].kwargs["summary_input"]
    assert "CHECKPOINT" in first_input
    assert "run-1 question" not in first_input
    scope_key = "agent:test_agent"
    assert log_of(storage, scope_key) == [
        "run:run-1",
        "run:run-2",
        "run:run-3",
        "row:first",
        "run:run-4",
        "row:second",
    ]
    assert summary_rows.cut_at_event(
        storage,
        session_id="session-1",
        scope_key=scope_key,
        event_id="$run-3",
        match="any",
    )
    assert log_of(storage, scope_key) == ["run:run-1", "run:run-2"]


@pytest.mark.asyncio
async def test_rewrite_switches_to_fallback_and_uses_it_for_later_chunks(tmp_path: Path) -> None:
    """A refusal switches once to the fallback; the fallback then serves later chunks and reporting."""
    config, runtime_paths = _make_config(tmp_path)
    storage = create_session_storage("test_agent", config, runtime_paths, execution_identity=None)
    working_session = _session(
        "session-1",
        runs=[
            _completed_run(
                "run-1",
                messages=[
                    Message(role="user", content="RUN1-MARKER " + ("u" * 16_000)),
                    Message(role="assistant", content="a" * 16_000),
                ],
            ),
            _completed_run(
                "run-2",
                messages=[
                    Message(role="user", content="RUN2-MARKER " + ("u" * 16_000)),
                    Message(role="assistant", content="b" * 16_000),
                ],
            ),
        ],
    )

    primary = summary_model()
    fallback = summary_model(
        model_id="fallback-model-id",
        token_counter=TokenCounter(estimate=lambda text: 999 if text == "probe" else quarter_tokens(text)),
    )
    summary_mock = AsyncMock(
        side_effect=[
            ModelSafeguardRefusal(provider="fake", usage=MessageMetrics()),
            "first chunk summary",
            "merged summary",
        ],
    )
    retry_sleep = AsyncMock()
    served_models: list[str] = []

    with (
        patch("mindroom.history.summarizer.generate_compaction_summary", new=summary_mock),
        patch("mindroom.history.summarizer.asyncio.sleep", new=retry_sleep),
        patch(
            "mindroom.history.summarizer.build_summary_input",
            wraps=build_summary_input,
        ) as build_summary_input_spy,
    ):
        report = await _rewrite_single_run(
            storage=storage,
            working_session=working_session,
            selected_run_ids=("run-1", "run-2"),
            summary_input_budget=6_000,
            summary_model=primary,
            fallback_summary_model=fallback,
            fallback_summary_model_name="fallback-model",
            served_models=served_models,
        )

    summary_inputs = [call.kwargs["summary_input"] for call in summary_mock.await_args_list]
    summary_models = [call.kwargs["model"] for call in summary_mock.await_args_list]
    assert len(summary_inputs) == 3
    # The fallback receives the refused first chunk's unchanged summary input.
    assert summary_inputs[1] == summary_inputs[0]
    assert summary_models == [primary, fallback, fallback]
    assert "RUN1-MARKER" in summary_inputs[0]
    assert "RUN2-MARKER" in summary_inputs[2]
    retry_sleep.assert_not_awaited()
    # The second chunk rebuilds its input with the fallback's token estimator.
    assert build_summary_input_spy.call_args_list[-1].kwargs["token_estimator"]("probe") == 999
    assert folded_run_ids(storage) == ["run-1", "run-2"]
    assert summary_rows_of(storage, "agent:test_agent") == [
        StoredSummaryRow(summary="first chunk summary", legacy=False),
        StoredSummaryRow(summary="merged summary", legacy=False),
    ]
    _assert_fold_reported(report, storage, 2)
    chunk, _ = report.await_args.args
    assert chunk.model_id == fallback.identity.id
    assert chunk.model_name == "fallback-model"
    assert served_models == ["fallback-model", "fallback-model"]
    persisted = storage.load_session("session-1")
    assert persisted is not None
    assert persisted.summary is not None
    assert persisted.summary.text == "merged summary"
    assert persisted.runs == []


@pytest.mark.asyncio
async def test_rewrite_propagates_fallback_refusal_without_persisting(tmp_path: Path) -> None:
    """A refusing fallback propagates after its single unchanged-input attempt."""
    config, runtime_paths = _make_config(tmp_path)
    storage = create_session_storage("test_agent", config, runtime_paths, execution_identity=None)
    working_session = _session("session-1", runs=[_completed_run("run-1")])
    summary_mock = AsyncMock(
        side_effect=ModelSafeguardRefusal(provider="fake", usage=MessageMetrics()),
    )
    retry_sleep = AsyncMock()

    with (
        patch("mindroom.history.summarizer.generate_compaction_summary", new=summary_mock),
        patch("mindroom.history.summarizer.asyncio.sleep", new=retry_sleep),
        patch(
            "mindroom.history.compaction.append_compaction_chunk",
            wraps=append_compaction_chunk,
        ) as persist_spy,
        pytest.raises(ModelSafeguardRefusal),
    ):
        await _rewrite_single_run(
            storage=storage,
            working_session=working_session,
            fallback_summary_model=summary_model(model_id="fallback-model-id"),
            fallback_summary_model_name="fallback-model",
        )

    assert summary_mock.await_count == 2
    summary_inputs = [call.kwargs["summary_input"] for call in summary_mock.await_args_list]
    assert summary_inputs[1] == summary_inputs[0]
    retry_sleep.assert_not_awaited()
    persist_spy.assert_not_called()
    assert working_session.summary is None
    assert [run.run_id for run in working_session.runs] == ["run-1"]


@pytest.mark.parametrize(
    "error",
    [
        RateLimited("rate limited", provider="fake", status_code=429),
        classify_provider_error("request timed out while provider unavailable", provider="fake", status_code=503),
        RateLimited("overloaded", provider="fake", status_code=529),
    ],
)
@pytest.mark.asyncio
async def test_rewrite_retries_transient_provider_error_with_same_input_and_one_persist(
    tmp_path: Path,
    error: ProviderError,
) -> None:
    config, runtime_paths = _make_config(tmp_path)
    storage = create_session_storage("test_agent", config, runtime_paths, execution_identity=None)
    working_session = _session(
        "session-1",
        runs=[
            _completed_run(
                "run-1",
                messages=[
                    Message(role="user", content="u" * 16_000),
                    Message(role="assistant", content="a" * 16_000),
                ],
            ),
        ],
    )
    summary_mock = AsyncMock(
        side_effect=[
            error,
            "merged summary",
        ],
    )
    retry_sleep = AsyncMock()

    with (
        patch("mindroom.history.summarizer.generate_compaction_summary", new=summary_mock),
        patch("mindroom.history.summarizer.asyncio.sleep", new=retry_sleep),
        patch(
            "mindroom.history.compaction.append_compaction_chunk",
            wraps=append_compaction_chunk,
        ) as persist_spy,
    ):
        report = await _rewrite_single_run(storage=storage, working_session=working_session)

    _assert_fold_reported(report, storage)
    summary_inputs = [call.kwargs["summary_input"] for call in summary_mock.await_args_list]
    assert len(summary_inputs) == 2
    assert summary_inputs[1] == summary_inputs[0]
    retry_sleep.assert_awaited_once_with(DEFAULT_SUMMARY_RETRY_POLICY.same_input_retry_delay_seconds)
    assert persist_spy.call_count == 1
    assert list(persist_spy.call_args.kwargs["included_run_ids"]) == ["run-1"]


@pytest.mark.parametrize(
    ("error", "expected_attempts", "expected_delay"),
    [
        pytest.param(
            ModelSafeguardRefusal(provider="fake", usage=MessageMetrics()),
            1,
            False,
            id="unshrinkable-refusal",
        ),
        pytest.param(
            classify_provider_error("service unavailable", provider="fake", status_code=503),
            2,
            True,
            id="transient-provider-error",
        ),
    ],
)
@pytest.mark.asyncio
async def test_rewrite_bounds_retry_attempts(
    tmp_path: Path,
    error: ProviderError,
    expected_attempts: int,
    expected_delay: bool,
) -> None:
    config, runtime_paths = _make_config(tmp_path)
    storage = create_session_storage("test_agent", config, runtime_paths, execution_identity=None)
    working_session = _session("session-1", runs=[_completed_run("run-1")])
    summary_mock = AsyncMock(side_effect=error)
    retry_sleep = AsyncMock()

    with (
        patch("mindroom.history.summarizer.generate_compaction_summary", new=summary_mock),
        patch("mindroom.history.summarizer.asyncio.sleep", new=retry_sleep),
        patch(
            "mindroom.history.compaction.append_compaction_chunk",
            wraps=append_compaction_chunk,
        ) as persist_spy,
        pytest.raises(type(error)),
    ):
        await _rewrite_single_run(storage=storage, working_session=working_session)

    assert summary_mock.await_count == expected_attempts
    if expected_delay:
        retry_sleep.assert_awaited_once_with(DEFAULT_SUMMARY_RETRY_POLICY.same_input_retry_delay_seconds)
    else:
        retry_sleep.assert_not_awaited()
    persist_spy.assert_not_called()
    assert working_session.summary is None
    assert [run.run_id for run in working_session.runs] == ["run-1"]


@pytest.mark.asyncio
async def test_rewrite_propagates_non_retryable_provider_error_without_persisting(tmp_path: Path) -> None:
    config, runtime_paths = _make_config(tmp_path)
    storage = create_session_storage("test_agent", config, runtime_paths, execution_identity=None)
    working_session = _session("session-1", runs=[_completed_run("run-1")])
    summary_mock = AsyncMock(side_effect=classify_provider_error("invalid request", provider="fake", status_code=400))

    with (
        patch("mindroom.history.summarizer.generate_compaction_summary", new=summary_mock),
        patch(
            "mindroom.history.compaction.append_compaction_chunk",
            wraps=append_compaction_chunk,
        ) as persist_spy,
        pytest.raises(ProviderError, match="invalid request"),
    ):
        await _rewrite_single_run(storage=storage, working_session=working_session)

    assert summary_mock.await_count == 1
    persist_spy.assert_not_called()


@pytest.mark.asyncio
async def test_rewrite_propagates_cancellation_without_retrying_or_persisting(tmp_path: Path) -> None:
    config, runtime_paths = _make_config(tmp_path)
    storage = create_session_storage("test_agent", config, runtime_paths, execution_identity=None)
    working_session = _session("session-1", runs=[_completed_run("run-1")])
    summary_mock = AsyncMock(side_effect=asyncio.CancelledError)

    with (
        patch("mindroom.history.summarizer.generate_compaction_summary", new=summary_mock),
        patch(
            "mindroom.history.compaction.append_compaction_chunk",
            wraps=append_compaction_chunk,
        ) as persist_spy,
        pytest.raises(asyncio.CancelledError),
    ):
        await _rewrite_single_run(storage=storage, working_session=working_session)

    assert summary_mock.await_count == 1
    persist_spy.assert_not_called()


@pytest.mark.asyncio
async def test_rewrite_propagates_cancellation_during_transient_retry_delay(tmp_path: Path) -> None:
    config, runtime_paths = _make_config(tmp_path)
    storage = create_session_storage("test_agent", config, runtime_paths, execution_identity=None)
    working_session = _session("session-1", runs=[_completed_run("run-1")])
    summary_mock = AsyncMock(
        side_effect=[
            RateLimited("rate limited", provider="fake", status_code=429),
            "must not run",
        ],
    )
    delay_started = asyncio.Event()

    async def wait_for_cancellation(_seconds: float) -> None:
        delay_started.set()
        await asyncio.Future()

    retry_sleep = AsyncMock(side_effect=wait_for_cancellation)
    with (
        patch("mindroom.history.summarizer.generate_compaction_summary", new=summary_mock),
        patch("mindroom.history.summarizer.asyncio.sleep", new=retry_sleep),
        patch(
            "mindroom.history.compaction.append_compaction_chunk",
            wraps=append_compaction_chunk,
        ) as persist_spy,
    ):
        rewrite_task = asyncio.create_task(_rewrite_single_run(storage=storage, working_session=working_session))
        await delay_started.wait()
        rewrite_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await rewrite_task

    assert summary_mock.await_count == 1
    retry_sleep.assert_awaited_once_with(DEFAULT_SUMMARY_RETRY_POLICY.same_input_retry_delay_seconds)
    persist_spy.assert_not_called()
    assert working_session.summary is None
    assert [run.run_id for run in working_session.runs] == ["run-1"]


def test_compaction_hook_events_are_registered() -> None:
    assert EVENT_COMPACTION_BEFORE in BUILTIN_EVENT_NAMES
    assert EVENT_COMPACTION_AFTER in BUILTIN_EVENT_NAMES
    assert validate_event_name(EVENT_COMPACTION_BEFORE) == EVENT_COMPACTION_BEFORE
    assert validate_event_name(EVENT_COMPACTION_AFTER) == EVENT_COMPACTION_AFTER
    with pytest.raises(ValueError, match="reserved namespace"):
        validate_event_name("compaction:custom")
    assert default_timeout_ms_for_event(EVENT_COMPACTION_BEFORE) == 15000
    assert default_timeout_ms_for_event(EVENT_COMPACTION_AFTER) == 5000


@pytest.mark.asyncio
async def test_prepare_history_for_run_emits_compaction_before_and_after_hooks(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config, runtime_paths = _make_config(
        tmp_path,
        compaction=CompactionOverrideConfig(enabled=True),
        context_window=64_000,
    )
    storage = create_session_storage("test_agent", config, runtime_paths, execution_identity=None)
    session = _session(
        "session-1",
        runs=[
            _completed_run("run-1"),
            _completed_run("run-2"),
        ],
    )
    session.metadata = with_force_compaction(session.metadata)
    seed_session(storage, session)

    observed: list[tuple[str, list[str], int, int | None, str | None]] = []
    active_states: list[bool] = []
    correlation_ids: list[str] = []

    @hook(EVENT_COMPACTION_BEFORE, priority=10)
    async def before_first(ctx: CompactionHookContext) -> None:
        correlation_ids.append(ctx.correlation_id)
        active_states.append(ctx.is_active())
        registry_state.registry = HookRegistry.empty()
        active_states.append(ctx.is_active())
        registry_state.registry = registry
        persisted = storage.load_session("session-1")
        assert persisted is not None
        assert [run.run_id for run in persisted.runs] == ["run-1", "run-2"]
        observed.append(
            (
                ctx.event_name,
                ctx.scope.key,
                [line.text for line in ctx.transcript],
                ctx.token_count_before,
                ctx.token_count_after,
                ctx.compaction_summary,
            ),
        )

    @hook(EVENT_COMPACTION_BEFORE, priority=20)
    async def before_second(ctx: CompactionHookContext) -> None:
        observed.append((f"{ctx.event_name}:second", [], 0, None, None))

    @hook(EVENT_COMPACTION_AFTER)
    async def after(ctx: CompactionHookContext) -> None:
        correlation_ids.append(ctx.correlation_id)
        observed.append(
            (
                ctx.event_name,
                ctx.scope.key,
                [line.text for line in ctx.transcript],
                ctx.token_count_before,
                ctx.token_count_after,
                ctx.compaction_summary,
            ),
        )

    registry = HookRegistry.from_plugins([_plugin("compaction-hooks", [before_first, before_second, after])])
    registry_state = HookRegistryState(registry)
    runtime_context = replace(
        _hook_runtime_context(
            config=config,
            runtime_paths=runtime_paths,
            registry=registry,
            session_id="session-1",
        ),
        hooks=HookBindings(registry=registry, registry_state=registry_state),
    )

    install_model_providers(monkeypatch, {"default": summary_model()})
    with (
        tool_runtime_context(runtime_context),
        patch(
            "mindroom.history.summarizer.generate_compaction_summary",
            new=AsyncMock(return_value="merged summary"),
        ),
    ):
        lifecycle = RecordingCompactionLifecycle()
        prepared = await prepare_history_for_run_for_test(
            compaction_lifecycle=lifecycle,
            agent_name="test_agent",
            full_prompt="Current prompt",
            session_id="session-1",
            runtime_paths=runtime_paths,
            config=config,
            execution_identity=None,
            storage=storage,
            session=session,
        )

    assert prepared.compaction_reply_outcome == "success"
    assert observed[0] == (
        "compaction:before",
        "agent:test_agent",
        ["run-1 question", "run-1 answer", "run-2 question", "run-2 answer"],
        observed[0][3],
        None,
        None,
    )
    assert observed[1] == ("compaction:before:second", [], 0, None, None)
    assert observed[2] == (
        "compaction:after",
        "agent:test_agent",
        ["run-1 question", "run-1 answer", "run-2 question", "run-2 answer"],
        observed[2][3],
        completed_outcome(lifecycle).after_tokens,
        "merged summary",
    )
    assert observed[0][3] == completed_outcome(lifecycle).before_tokens
    assert observed[2][3] == completed_outcome(lifecycle).before_tokens
    assert active_states == [True, False]
    # The hooks of one compaction share the turn's correlation ID.
    assert correlation_ids == ["corr-compaction", "corr-compaction"]


@pytest.mark.asyncio
async def test_compaction_hooks_see_who_said_each_line_without_what_mindroom_added(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Each line names its sender, without the context hooks attached, MindRoom's notices, or tool calls."""
    memory = render_enrichment_block([EnrichmentItem(key="memory", text="Alice prefers short answers.")])
    asked = RunRecord(
        run_id="run-1",
        agent_id="test_agent",
        status=RunStatus.completed,
        metadata={"requester_id": "@alice:localhost"},
        messages=[
            Message(role="user", content=f"When does Atlas ship?\n\n{memory}"),
            Message(
                role="assistant",
                tool_calls=[{"id": "c1", "type": "function", "function": {"name": "get_issue", "arguments": "{}"}}],
            ),
            Message(role="tool", tool_call_id="c1", tool_name="get_issue", content="Issue 42: Friday"),
            Message(role="assistant", content="Friday."),
        ],
    )
    relayed = RunRecord(
        run_id="run-2",
        agent_id="test_agent",
        status=RunStatus.completed,
        metadata={"requester_id": "@alice:localhost"},
        messages=[
            Message(
                role="user",
                content=render_msg_tag(sender="@carol:localhost", display_name="Carol", body="It slipped a week."),
            ),
            Message(
                role="user",
                content="A newer message is waiting.",
                meta=MessageMeta(queued_message_notice=True),
            ),
            Message(role="assistant", content="Noted: next Friday."),
        ],
    )
    observed: list[tuple[str, tuple[TranscriptLine, ...]]] = []

    @hook(EVENT_COMPACTION_BEFORE)
    async def before(ctx: CompactionHookContext) -> None:
        # Every hook shares the same lines, so none can change them for the next.
        with pytest.raises(FrozenInstanceError):
            ctx.transcript[0].text = "changed"  # type: ignore[misc]
        observed.append((ctx.event_name, ctx.transcript))

    @hook(EVENT_COMPACTION_AFTER)
    async def after(ctx: CompactionHookContext) -> None:
        observed.append((ctx.event_name, ctx.transcript))

    session = _session("session-1", runs=[asked, relayed])
    registry = HookRegistry.from_plugins([_plugin("compaction-hooks", [before, after])])
    config, runtime_paths, storage, _scope, runtime_context = _forced_compaction_context(
        tmp_path,
        session=session,
        registry=registry,
    )

    install_model_providers(monkeypatch, {"default": summary_model()})
    with (
        tool_runtime_context(runtime_context),
        patch(
            "mindroom.history.summarizer.generate_compaction_summary",
            new=AsyncMock(return_value="merged summary"),
        ),
    ):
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

    assert prepared.compaction_reply_outcome == "success"
    transcript = (
        TranscriptLine(role="user", sender="@alice:localhost", display_name=None, text="When does Atlas ship?"),
        TranscriptLine(role="assistant", sender=None, display_name=None, text="Friday."),
        TranscriptLine(role="user", sender="@carol:localhost", display_name="Carol", text="It slipped a week."),
        TranscriptLine(role="assistant", sender=None, display_name=None, text="Noted: next Friday."),
    )
    assert observed == [("compaction:before", transcript), ("compaction:after", transcript)]


@pytest.mark.asyncio
@pytest.mark.parametrize("second_chunk_stored", [True, False])
async def test_compact_scope_history_emits_before_hook_for_each_persisted_chunk(
    tmp_path: Path,
    *,
    second_chunk_stored: bool,
) -> None:
    """Every chunk exposes its transcript before it is stored; compaction:after sees only the stored chunks'."""
    config, runtime_paths = _make_config(tmp_path)
    storage = create_session_storage("test_agent", config, runtime_paths, execution_identity=None)
    first_run = _completed_run(
        "run-1",
        messages=[
            Message(role="user", content="u" * 200),
            Message(role="assistant", content="a" * 200),
        ],
    )
    second_run = _completed_run(
        "run-2",
        messages=[
            Message(role="user", content="v" * 200),
            Message(role="assistant", content="b" * 200),
        ],
    )
    session = _session("session-1", runs=[first_run, second_run])
    seed_session(storage, session)
    history_settings = config.resolve_scope("test_agent").history_settings
    summary_input_budget = next(
        budget
        for budget in range(1, 5_000)
        if len(
            build_summary_input(
                previous_summary=None,
                compacted_runs=[first_run, second_run],
                max_input_tokens=budget,
                history_settings=_ALL_HISTORY_SETTINGS,
                token_estimator=quarter_tokens,
            ).included_runs,
        )
        == 1
        and len(
            build_summary_input(
                previous_summary="merged summary",
                compacted_runs=[second_run],
                max_input_tokens=budget,
                history_settings=_ALL_HISTORY_SETTINGS,
                token_estimator=quarter_tokens,
            ).included_runs,
        )
        == 1
    )
    observed: list[tuple[str, list[str], list[str]]] = []

    @hook(EVENT_COMPACTION_BEFORE)
    async def before(ctx: CompactionHookContext) -> None:
        persisted = storage.load_session("session-1")
        assert persisted is not None
        observed.append(
            (
                ctx.event_name,
                [run.run_id for run in persisted.runs],
                [line.text for line in ctx.transcript],
            ),
        )

    @hook(EVENT_COMPACTION_AFTER)
    async def after(ctx: CompactionHookContext) -> None:
        persisted = storage.load_session("session-1")
        assert persisted is not None
        observed.append(
            (
                ctx.event_name,
                [run.run_id for run in persisted.runs],
                [line.text for line in ctx.transcript],
            ),
        )

    registry = HookRegistry.from_plugins([_plugin("compaction-hooks", [before, after])])
    runtime_context = _hook_runtime_context(
        config=config,
        runtime_paths=runtime_paths,
        registry=registry,
        session_id="session-1",
    )

    appended: list[bool] = []

    def append_chunk(*args: object, **kwargs: object) -> int | None:
        # The second chunk can lose its compare-and-append to a concurrent writer.
        stored = append_compaction_chunk(*args, **kwargs) if second_chunk_stored or not appended else None
        appended.append(stored is not None)
        return stored

    with (
        tool_runtime_context(runtime_context),
        patch(
            "mindroom.history.summarizer.generate_compaction_summary",
            new=AsyncMock(return_value="merged summary"),
        ),
        patch("mindroom.history.compaction.append_compaction_chunk", new=append_chunk),
    ):
        outcome = await compact_scope_history(
            storage=storage,
            session=session,
            mode="auto",
            summarizer=_summarizer(input_budget_tokens=summary_input_budget, history_settings=history_settings),
            available_history_budget=1,
            max_summary_tokens=None,
            before_tokens=2,
            replay_window_tokens=16_000,
            threshold_tokens=1,
            progress=None,
            complete=_reported,
            model=ScriptedModel([]),
        )

    assert outcome is not None
    assert appended == [True, second_chunk_stored]
    stored_lines = ["u" * 200, "a" * 200, "v" * 200, "b" * 200] if second_chunk_stored else ["u" * 200, "a" * 200]
    assert observed == [
        ("compaction:before", ["run-1", "run-2"], ["u" * 200, "a" * 200]),
        ("compaction:before", ["run-2"], ["v" * 200, "b" * 200]),
        ("compaction:after", [] if second_chunk_stored else ["run-2"], stored_lines),
    ]


@pytest.mark.asyncio
async def test_compaction_reports_success_for_committed_prefix_when_tighter_retry_times_out(tmp_path: Path) -> None:
    config, runtime_paths = _make_config(tmp_path)
    storage = create_session_storage("test_agent", config, runtime_paths, execution_identity=None)
    run_ids = ("run-1", "run-2")
    session = _session("session-1", runs=[_filler_run(run_id, words=600) for run_id in run_ids])
    primary = summary_model("First chunk summary", "Oversized summary " * 100, TimeoutError(), default=None)

    report = await _rewrite_single_run(
        storage=storage,
        working_session=session,
        selected_run_ids=run_ids,
        summary_input_budget=2_500,
        max_summary_tokens=200,
        summary_model=primary,
    )

    _assert_fold_reported(report, storage, 1)
    assert not report.await_args.kwargs.get("failed", False)
    assert report.await_args.args[0].summary == "First chunk summary"
    assert folded_run_ids(storage) == ["run-1"]
    _, draft, retry = primary.requests
    assert retry.messages[-1].content == draft.messages[-1].content
    assert retry.messages[0].content != draft.messages[0].content


@pytest.mark.asyncio
@pytest.mark.parametrize("reporting", ["observer-completes", "observer-cancels", "owner-cancels"])
async def test_compaction_reports_the_committed_prefix_when_a_later_summary_fails(
    tmp_path: Path,
    reporting: str,
) -> None:
    config, runtime_paths = _make_config(tmp_path)
    storage = create_session_storage("test_agent", config, runtime_paths, execution_identity=None)
    first_run, second_run = [
        _completed_run(
            run_id,
            messages=[
                Message(role="user", content=f"{run_id} question " + "word " * 500),
                Message(role="assistant", content=f"{run_id} answer"),
            ],
        )
        for run_id in ("run-1", "run-2")
    ]
    session = _session("session-1", runs=[first_run, second_run])
    seed_session(storage, session)
    history_settings = config.resolve_scope("test_agent").history_settings
    plan = resolve_history_preparation_inputs(
        config=config,
        history_settings=history_settings,
        active_model_name="default",
    ).execution_plan
    oversized = "Oversized summary " * 100
    primary = summary_model("First chunk summary", oversized, oversized, default=None)
    fallback = summary_model(summary_turn("Truncated", stop_reason="output_limit"), model_id="backup", default=None)
    # Each input fits one run and is already below the floor for shrink retries.
    summarizer = _summarizer(primary, 1_200, fallback=SummaryModel(fallback, "backup", 1_200))
    history_budget = 200
    observed: list[CompactionHookContext] = []
    owner = asyncio.current_task()
    assert owner is not None

    @hook(EVENT_COMPACTION_AFTER)
    async def after(ctx: CompactionHookContext) -> None:
        if reporting == "owner-cancels":
            owner.cancel()
            await asyncio.sleep(0)  # The owner receives cancellation while the shielded hook is still running.
        observed.append(ctx)
        if reporting == "observer-cancels":
            raise asyncio.CancelledError

    runtime_context = _hook_runtime_context(
        config=config,
        runtime_paths=runtime_paths,
        registry=HookRegistry.from_plugins([_plugin("compaction-hooks", [after])]),
        session_id=session.session_id,
    )

    async def compact(
        progress: Callable[[CompactionLifecycleProgress], Awaitable[None]] | None,
        complete: Callable[[CompactionOutcome], Awaitable[CompactionOutcome]],
        on_model_attempt: Callable[[str], None],
    ) -> CompactionOutcome | None:
        return await compact_scope_history(
            storage=storage,
            session=session,
            mode="auto",
            summarizer=replace(summarizer, on_model_attempt=on_model_attempt),
            available_history_budget=history_budget,
            max_summary_tokens=history_budget,
            before_tokens=12_000,
            replay_window_tokens=plan.replay_window_tokens,
            threshold_tokens=plan.trigger_threshold_tokens,
            progress=progress,
            complete=complete,
            model=primary,
        )

    lifecycle = RecordingCompactionLifecycle()
    result = None
    cancellation = pytest.raises(asyncio.CancelledError) if reporting == "owner-cancels" else nullcontext()
    with tool_runtime_context(runtime_context), cancellation:
        result = await run_scope_compaction_with_lifecycle(
            mode="auto",
            session_id=session.session_id,
            scope=HistoryScope(kind="agent", scope_id="test_agent"),
            execution_plan=plan,
            history_budget=history_budget,
            current_history_tokens=12_000,
            runs_before=2,
            compaction_lifecycle=lifecycle,
            compact=compact,
        )

    assert len(primary.requests) == 3
    assert len(fallback.requests) == 1
    assert folded_run_ids(storage) == ["run-1"]
    assert [run.run_id for run in session.runs] == ["run-2"]
    if result is None:
        assert [type(event) for event in lifecycle.events] == [CompactionLifecycleStart, CompactionLifecycleProgress]
    else:
        assert result.outcome is None
        assert result.reply_outcome == "failed"
        start, progress, failure = lifecycle.events
        assert isinstance(start, CompactionLifecycleStart)
        assert isinstance(progress, CompactionLifecycleProgress)
        assert isinstance(failure, CompactionLifecycleFailure)
        assert failure.summary_model == "backup"
        assert failure.failure_reason is not None
        assert "hit configured output token limit" in failure.failure_reason
    [after_event] = observed
    assert after_event.compacted_run_count == 1
    assert after_event.compaction_summary == "First chunk summary"
    assert [line.text for line in after_event.transcript] == [message.content for message in first_run.messages]


@pytest.mark.asyncio
async def test_a_summary_is_never_stored_on_a_count_that_undercounts_it_while_the_vocabulary_loads(
    tmp_path: Path,
) -> None:
    """Every later reply replays a stored summary, so the check before storing it counts its bytes until o200k_base loads.

    A quarter token per character counts this text at a fraction of its tokens.
    """
    config, runtime_paths = _make_config(tmp_path)
    storage = create_session_storage("test_agent", config, runtime_paths, execution_identity=None)
    session = _session("session-1", runs=[_filler_run("run-1", words=200)])
    seed_session(storage, session)
    summary = "要点" * 500
    loading = ScriptedModel([], token_counter=TokenCounter(estimate=lambda _text: None))
    stand_in = estimate_summary_text_tokens(summary, loading)
    assert stand_in < 2_000 < estimate_summary_text_tokens(summary, loading, upper_bound=True)

    with pytest.raises(RuntimeError, match="The summary exceeds the history budget"):
        await compact_scope_history(
            storage=storage,
            session=session,
            mode="auto",
            summarizer=_summarizer(summary_model(summary, default=None), 50_000),
            available_history_budget=1,
            max_summary_tokens=2_000,
            before_tokens=2,
            replay_window_tokens=16_000,
            threshold_tokens=1,
            progress=None,
            complete=_reported,
            model=loading,
        )

    assert summary_rows_of(storage, "agent:test_agent") == []


@pytest.mark.asyncio
async def test_compact_scope_history_keeps_earlier_chunks_when_a_later_summary_exceeds_the_budget(
    tmp_path: Path,
) -> None:
    """Replay never drops a saved summary, so a chunk whose summary exceeds the history budget is not stored.

    The earlier chunks stand.
    """
    config, runtime_paths = _make_config(tmp_path)
    storage = create_session_storage("test_agent", config, runtime_paths, execution_identity=None)
    runs = [_filler_run(f"run-{index}", words=200) for index in (1, 2)]
    session = _session("session-1", runs=runs)
    seed_session(storage, session)
    short_summary = "short summary"
    summary_input_budget = next(
        budget
        for budget in range(1, 5_000)
        if _included_run_count(None, runs, budget) == 1 and _included_run_count(short_summary, runs[1:], budget) == 1
    )
    destination = ScriptedModel([])
    max_summary_tokens = estimate_summary_text_tokens(short_summary, destination, upper_bound=True)
    model = summary_model(short_summary, "long " * 400, default=None)

    outcome = await compact_scope_history(
        storage=storage,
        session=session,
        mode="auto",
        summarizer=_summarizer(model, summary_input_budget),
        available_history_budget=1,
        max_summary_tokens=max_summary_tokens,
        before_tokens=2,
        replay_window_tokens=16_000,
        threshold_tokens=1,
        progress=None,
        complete=_reported,
        model=destination,
    )

    assert len(model.requests) == 2
    assert outcome is not None
    assert outcome.summary == short_summary
    assert outcome.compacted_run_count == 1
    assert [row.summary for row in summary_rows_of(storage, "agent:test_agent")] == [short_summary]
    persisted = storage.load_session("session-1")
    assert persisted is not None
    assert [run.run_id for run in persisted.runs] == ["run-2"]


@pytest.mark.asyncio
async def test_prepare_history_for_run_does_not_emit_compaction_hooks_for_no_op_branch(tmp_path: Path) -> None:
    config, runtime_paths = _make_config(
        tmp_path,
        compaction=CompactionOverrideConfig(enabled=True),
        context_window=64_000,
    )
    storage = create_session_storage("test_agent", config, runtime_paths, execution_identity=None)
    session = _session("session-1", runs=[_completed_run("run-1")])
    seed_session(storage, session)

    observed: list[str] = []

    @hook(EVENT_COMPACTION_BEFORE)
    async def before(_ctx: CompactionHookContext) -> None:
        observed.append("before")

    @hook(EVENT_COMPACTION_AFTER)
    async def after(_ctx: CompactionHookContext) -> None:
        observed.append("after")

    registry = HookRegistry.from_plugins([_plugin("compaction-hooks", [before, after])])
    runtime_context = _hook_runtime_context(
        config=config,
        runtime_paths=runtime_paths,
        registry=registry,
        session_id="session-1",
    )
    lifecycle = RecordingCompactionLifecycle()

    with tool_runtime_context(runtime_context):
        prepared = await prepare_history_for_run_for_test(
            agent_name="test_agent",
            full_prompt="Current prompt",
            session_id="session-1",
            runtime_paths=runtime_paths,
            config=config,
            execution_identity=None,
            storage=storage,
            session=session,
            compaction_lifecycle=lifecycle,
        )

    assert prepared.compaction_reply_outcome == "none"
    assert observed == []
    assert lifecycle.events == []


@pytest.mark.asyncio
async def test_prepare_history_for_run_does_not_build_the_compaction_transcript_without_hooks(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session = _session(
        "session-1",
        runs=[
            _completed_run("run-1"),
            _completed_run("run-2"),
        ],
    )

    config, runtime_paths, storage, _scope, runtime_context = _forced_compaction_context(
        tmp_path,
        session=session,
        registry=HookRegistry.empty(),
    )

    install_model_providers(monkeypatch, {"default": summary_model()})
    with (
        tool_runtime_context(runtime_context),
        patch(
            "mindroom.history.summarizer.generate_compaction_summary",
            new=AsyncMock(return_value="merged summary"),
        ),
        patch(
            "mindroom.history.compaction.utterances",
            side_effect=AssertionError("the compaction transcript should not be built without hooks"),
        ),
    ):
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

    assert prepared.compaction_reply_outcome == "success"


@pytest.mark.asyncio
async def test_prepare_history_for_run_does_not_emit_compaction_hooks_when_rewrite_returns_none(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session = _session(
        "session-1",
        runs=[
            _completed_run("run-1"),
            _completed_run("run-2"),
        ],
    )

    observed: list[str] = []

    @hook(EVENT_COMPACTION_BEFORE)
    async def before(_ctx: CompactionHookContext) -> None:
        observed.append("before")

    @hook(EVENT_COMPACTION_AFTER)
    async def after(_ctx: CompactionHookContext) -> None:
        observed.append("after")

    registry = HookRegistry.from_plugins([_plugin("compaction-hooks", [before, after])])
    config, runtime_paths, storage, _scope, runtime_context = _forced_compaction_context(
        tmp_path,
        session=session,
        registry=registry,
    )

    install_model_providers(monkeypatch, {"default": summary_model()})
    with (
        tool_runtime_context(runtime_context),
        patch(
            "mindroom.history.compaction._rewrite_working_session_for_compaction",
            new=AsyncMock(return_value=None),
        ),
    ):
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

    persisted = storage.load_session("session-1")
    assert persisted is not None
    assert persisted.summary is None
    assert len(persisted.runs) == 2
    assert read_scope_state(persisted).force_compact_before_next_run is False
    assert prepared.compaction_reply_outcome == "failed"
    assert observed == []


@pytest.mark.asyncio
async def test_prepare_history_for_run_applies_compaction_hook_agent_and_room_scopes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config, runtime_paths = _make_config(
        tmp_path,
        compaction=CompactionOverrideConfig(enabled=True),
        context_window=64_000,
    )
    storage = create_session_storage("test_agent", config, runtime_paths, execution_identity=None)
    session = _session(
        "session-1",
        runs=[
            _completed_run("run-1"),
            _completed_run("run-2"),
        ],
    )
    session.metadata = with_force_compaction(session.metadata)
    seed_session(storage, session)

    observed: list[str] = []
    correlation_ids: list[str] = []

    @hook(EVENT_COMPACTION_BEFORE, agents=["test_agent"], rooms=["!room:localhost"])
    async def matching(ctx: CompactionHookContext) -> None:
        correlation_ids.append(ctx.correlation_id)
        observed.append(f"{ctx.scope.key}:{ctx.agent_name}:{ctx.room_id}:{ctx.thread_id}")

    @hook(EVENT_COMPACTION_BEFORE, agents=["other_agent"], rooms=["!room:localhost"])
    async def wrong_agent(ctx: CompactionHookContext) -> None:
        observed.append(f"wrong-agent:{ctx.agent_name}")

    @hook(EVENT_COMPACTION_BEFORE, agents=["test_agent"], rooms=["!elsewhere:localhost"])
    async def wrong_room(ctx: CompactionHookContext) -> None:
        observed.append(f"wrong-room:{ctx.room_id}")

    registry = HookRegistry.from_plugins([_plugin("compaction-hooks", [matching, wrong_agent, wrong_room])])
    runtime_context = replace(
        _hook_runtime_context(
            config=config,
            runtime_paths=runtime_paths,
            registry=registry,
            session_id="session-1",
        ),
        correlation_id=None,
    )

    install_model_providers(monkeypatch, {"default": summary_model()})
    with (
        tool_runtime_context(runtime_context),
        patch(
            "mindroom.history.summarizer.generate_compaction_summary",
            new=AsyncMock(return_value="merged summary"),
        ),
    ):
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

    assert prepared.compaction_reply_outcome == "success"
    assert observed == ["agent:test_agent:test_agent:!room:localhost:$thread"]
    # A turn without a correlation ID gets one naming the event and the session.
    [correlation_id] = correlation_ids
    assert correlation_id.startswith("compaction:before:session-1:")


@pytest.mark.asyncio
async def test_compaction_hooks_use_team_scope_agent_name(tmp_path: Path) -> None:
    config, runtime_paths = _make_config(
        tmp_path,
        compaction=CompactionOverrideConfig(enabled=True),
        context_window=64_000,
    )
    observed: list[str] = []
    saw_matrix_admin: list[bool] = []

    @hook(EVENT_COMPACTION_BEFORE, agents=["team_general"], rooms=["!room:localhost"])
    async def matching(ctx: CompactionHookContext) -> None:
        saw_matrix_admin.append(ctx.matrix_admin is not None)
        observed.append(f"{ctx.scope.key}:{ctx.agent_name}:{ctx.room_id}:{ctx.thread_id}")

    registry = HookRegistry.from_plugins([_plugin("compaction-hooks", [matching])])
    client = AsyncMock()
    runtime_context = make_test_tool_runtime_context(
        agent_name="router",
        target=MessageTarget(
            room_id="!room:localhost",
            source_thread_id="$thread",
            resolved_thread_id="$thread",
            reply_to_event_id=None,
            session_id="session-1",
        ),
        requester_id="@user:localhost",
        client=client,
        config=config,
        runtime_paths=runtime_paths,
        relations=make_relation_lookup(),
        conversation_reader=make_conversation_reader_mock(),
        hooks=HookBindings(registry=registry, matrix_admin=build_hook_matrix_admin(client, runtime_paths)),
        correlation_id="corr-compaction",
    )

    with tool_runtime_context(runtime_context):
        await emit_compaction_hook(
            event_name=EVENT_COMPACTION_BEFORE,
            scope=HistoryScope(kind="team", scope_id="team_general"),
            transcript=(),
            session_id="session-1",
            token_count_before=10,
            token_count_after=None,
            compaction_summary=None,
        )

    assert observed == ["team:team_general:team_general:!room:localhost:$thread"]
    assert saw_matrix_admin == [True]


@pytest.mark.asyncio
async def test_compaction_hook_metadata_workspaces_and_team_member_attribution(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Pre-reply hooks carry metadata and resolve shared, private, team, and team-member workspaces lazily."""
    config, runtime_paths = _make_config(
        tmp_path,
        compaction=CompactionOverrideConfig(enabled=True, threshold_tokens=50),
        context_window=64_000,
    )
    config.agents["private_agent"] = AgentConfig(
        display_name="Private",
        private=AgentPrivateConfig(per="user"),
    )
    storage = create_session_storage("test_agent", config, runtime_paths, execution_identity=None)
    session = _session(
        "session-1",
        runs=[
            _completed_run(
                "run-1",
                messages=[Message(role="user", content="u " * 60), Message(role="assistant", content="a " * 60)],
            ),
        ],
    )
    seed_session(storage, session)

    contexts: list[CompactionHookContext] = []

    @hook(EVENT_COMPACTION_BEFORE)
    async def on_before(ctx: CompactionHookContext) -> None:
        contexts.append(ctx)

    @hook(EVENT_COMPACTION_AFTER)
    async def on_after(ctx: CompactionHookContext) -> None:
        contexts.append(ctx)

    registry = HookRegistry.from_plugins([_plugin("meta-hooks", [on_before, on_after])])
    runtime_context = _hook_runtime_context(
        config=config,
        runtime_paths=runtime_paths,
        registry=registry,
        session_id="session-1",
    )

    install_model_providers(monkeypatch, {"default": summary_model()})
    with (
        tool_runtime_context(runtime_context),
        patch(
            "mindroom.history.summarizer.generate_compaction_summary",
            new=AsyncMock(return_value="compact summary"),
        ),
    ):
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

    assert prepared.compaction_reply_outcome == "success"
    before_ctx, after_ctx = contexts
    expected_workspace = runtime_context.agent_workspace_root(create=False)
    assert before_ctx.kind == after_ctx.kind == "pre_reply"
    assert before_ctx.mode == after_ctx.mode == "auto"
    assert before_ctx.requester_id == after_ctx.requester_id == "@user:localhost"
    assert before_ctx.workspace_root == after_ctx.workspace_root == expected_workspace
    assert expected_workspace.is_dir()
    assert (before_ctx.summary_model, before_ctx.compacted_at, before_ctx.compacted_run_count) == (None, None, None)
    assert after_ctx.summary_model == "default"
    assert after_ctx.compacted_at is not None
    assert after_ctx.compacted_at.endswith("Z")
    assert after_ctx.compacted_run_count == 1

    # Team scope gets workspace_root=None; team member under ambient team/transport context gets member name + workspace.
    contexts.clear()
    team_ambient = replace(runtime_context, agent_name="team_general", transport_agent_name="router")
    with tool_runtime_context(team_ambient):
        await emit_compaction_hook(
            event_name=EVENT_COMPACTION_AFTER,
            scope=HistoryScope(kind="team", scope_id="team_general"),
            transcript=(),
            session_id="",
            token_count_before=100,
            token_count_after=20,
            compaction_summary="team summary",
        )
        await emit_compaction_hook(
            event_name=EVENT_COMPACTION_AFTER,
            scope=HistoryScope(kind="agent", scope_id="test_agent"),
            transcript=(),
            session_id="",
            token_count_before=100,
            token_count_after=20,
            compaction_summary="member summary",
        )
        await emit_compaction_hook(
            event_name=EVENT_COMPACTION_AFTER,
            scope=HistoryScope(kind="agent", scope_id="private_agent"),
            transcript=(),
            session_id="",
            token_count_before=100,
            token_count_after=20,
            compaction_summary="private summary",
        )

    team_ctx, member_ctx, private_ctx = contexts
    assert (team_ctx.agent_name, team_ctx.workspace_root, team_ctx.session_id) == ("team_general", None, "session-1")
    assert (member_ctx.agent_name, member_ctx.workspace_root, member_ctx.session_id) == (
        "test_agent",
        expected_workspace,
        "session-1",
    )
    assert private_ctx.agent_name == "private_agent"
    assert private_ctx.workspace_root is not None
    assert private_ctx.workspace_root.is_dir()
    assert private_ctx.workspace_root != expected_workspace

    # Unregistered hooks perform zero workspace resolution I/O.
    empty_ctx = _hook_runtime_context(
        config=config,
        runtime_paths=runtime_paths,
        registry=HookRegistry.empty(),
        session_id="session-1",
    )
    with (
        tool_runtime_context(empty_ctx),
        patch("mindroom.history.compaction.scope_workspace_root", side_effect=AssertionError("must not resolve")),
    ):
        await emit_compaction_hook(
            event_name=EVENT_COMPACTION_AFTER,
            scope=HistoryScope(kind="agent", scope_id="test_agent"),
            transcript=(),
            session_id="session-1",
            token_count_before=10,
        )

    # Workspace resolution errors degrade to None without breaking hook emission.
    contexts.clear()
    with (
        tool_runtime_context(runtime_context),
        patch.object(
            type(runtime_context),
            "agent_workspace_root",
            side_effect=OSError("disk unavailable"),
        ),
    ):
        await emit_compaction_hook(
            event_name=EVENT_COMPACTION_AFTER,
            scope=HistoryScope(kind="agent", scope_id="test_agent"),
            transcript=(),
            session_id="session-1",
            token_count_before=10,
        )
    assert len(contexts) == 1
    assert contexts[0].workspace_root is None


@pytest.mark.asyncio
async def test_compaction_hooks_continue_after_timeout(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    config, runtime_paths = _make_config(
        tmp_path,
        compaction=CompactionOverrideConfig(enabled=True),
        context_window=64_000,
    )
    storage = create_session_storage("test_agent", config, runtime_paths, execution_identity=None)
    session = _session(
        "session-1",
        runs=[
            _completed_run("run-1"),
            _completed_run("run-2"),
        ],
    )
    session.metadata = with_force_compaction(session.metadata)
    seed_session(storage, session)

    observed: list[str] = []

    @hook(EVENT_COMPACTION_BEFORE, priority=10, timeout_ms=10)
    async def slow_before(_ctx: CompactionHookContext) -> None:
        observed.append("slow")
        await asyncio.sleep(0.05)

    @hook(EVENT_COMPACTION_BEFORE, priority=20)
    async def fast_before(ctx: CompactionHookContext) -> None:
        observed.append(f"fast:{ctx.session_id}")

    registry = HookRegistry.from_plugins([_plugin("compaction-hooks", [slow_before, fast_before])])
    runtime_context = _hook_runtime_context(
        config=config,
        runtime_paths=runtime_paths,
        registry=registry,
        session_id="session-1",
    )

    install_model_providers(monkeypatch, {"default": summary_model()})
    with (
        tool_runtime_context(runtime_context),
        patch(
            "mindroom.history.summarizer.generate_compaction_summary",
            new=AsyncMock(return_value="merged summary"),
        ),
    ):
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

    assert prepared.compaction_reply_outcome == "success"
    assert observed == ["slow", "fast:session-1"]


@pytest.mark.asyncio
async def test_compaction_hooks_continue_after_runtime_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    session = _session(
        "session-1",
        runs=[
            _completed_run("run-1"),
            _completed_run("run-2"),
        ],
    )

    observed: list[str] = []

    @hook(EVENT_COMPACTION_BEFORE, priority=10)
    async def failing(_ctx: CompactionHookContext) -> None:
        observed.append("failed")
        msg = "hook failed"
        raise RuntimeError(msg)

    @hook(EVENT_COMPACTION_BEFORE, priority=20)
    async def fast(ctx: CompactionHookContext) -> None:
        observed.append(f"fast:{ctx.session_id}")

    registry = HookRegistry.from_plugins([_plugin("compaction-hooks", [failing, fast])])
    config, runtime_paths, storage, _scope, runtime_context = _forced_compaction_context(
        tmp_path,
        session=session,
        registry=registry,
    )

    install_model_providers(monkeypatch, {"default": summary_model()})
    with (
        tool_runtime_context(runtime_context),
        patch(
            "mindroom.history.summarizer.generate_compaction_summary",
            new=AsyncMock(return_value="merged summary"),
        ),
    ):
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

    assert prepared.compaction_reply_outcome == "success"
    assert observed == ["failed", "fast:session-1"]


@pytest.mark.asyncio
async def test_rewrite_working_session_for_compaction_keeps_the_remaining_runs_thinking(
    tmp_path: Path,
) -> None:
    """The run compaction kept keeps every turn's thinking, in memory and in the store."""
    config, runtime_paths = _make_config(tmp_path)
    storage = create_session_storage("test_agent", config, runtime_paths, execution_identity=None)
    remaining_run = _completed_run(
        "run-2",
        messages=[
            Message(role="user", content="old user"),
            Message(
                role="assistant",
                content="old assistant",
                provider_data={"signature": "sig-old", "keep": "yes"},
                reasoning_content="old thinking",
                redacted_reasoning_content="old redacted",
            ),
            Message(role="user", content="current user"),
            Message(
                role="assistant",
                content="current assistant",
                provider_data={"signature": "sig-current"},
                reasoning_content="current thinking",
                redacted_reasoning_content="current redacted",
            ),
        ],
    )
    working_session = _session(
        "session-1",
        runs=[
            _completed_run(
                "run-1",
                messages=[
                    Message(role="user", content="u" * 200),
                    Message(role="assistant", content="a" * 200),
                ],
            ),
            remaining_run,
        ],
    )
    summary_text = "merged summary " * 40
    summary_input_budget = next(
        budget
        for budget in range(1, 10_000)
        if len(
            build_summary_input(
                previous_summary=None,
                compacted_runs=list(working_session.runs),
                max_input_tokens=budget,
                history_settings=_ALL_HISTORY_SETTINGS,
                token_estimator=quarter_tokens,
            ).included_runs,
        )
        == 1
        and build_summary_input(
            previous_summary=summary_text,
            compacted_runs=[remaining_run],
            max_input_tokens=budget,
            history_settings=_ALL_HISTORY_SETTINGS,
            token_estimator=quarter_tokens,
        ).included_runs
        == []
    )

    seed_session(storage, working_session)
    report = AsyncMock()
    with patch(
        "mindroom.history.summarizer.generate_compaction_summary",
        new=AsyncMock(return_value=summary_text),
    ):
        await _rewrite_working_session_for_compaction(
            storage=storage,
            persisted_session=working_session,
            summarizer=_summarizer(input_budget_tokens=summary_input_budget),
            runs=list(working_session.runs),
            max_summary_tokens=None,
            before_persist=AsyncMock(),
            after_persist=AsyncMock(),
            report=report,
            model=ScriptedModel([]),
        )

    _assert_fold_reported(report, storage, 1)
    assert [run.run_id for run in working_session.runs] == ["run-2"]

    stored = storage.load_session("session-1")
    assert stored is not None
    for session in (working_session, stored):
        assert [run.run_id for run in session.runs] == ["run-2"]
        remaining_messages = session.runs[0].messages
        assert remaining_messages[1].provider_data == {"signature": "sig-old", "keep": "yes"}
        assert remaining_messages[1].reasoning_content == "old thinking"
        assert remaining_messages[1].redacted_reasoning_content == "old redacted"
        assert remaining_messages[3].provider_data == {"signature": "sig-current"}
        assert remaining_messages[3].reasoning_content == "current thinking"
        assert remaining_messages[3].redacted_reasoning_content == "current redacted"


@pytest.mark.asyncio
@pytest.mark.parametrize("split_runs", [False, True])
async def test_compact_scope_history_persists_the_remaining_runs_as_they_were(tmp_path: Path, split_runs: bool) -> None:
    """Final compaction persist keeps the remaining runs on the latest session, their stored thinking included."""
    config, _runtime_paths = _make_config(tmp_path)
    storage = create_session_storage("test_agent", config, _runtime_paths, execution_identity=None)
    remaining_run = _completed_run(
        "run-2",
        messages=[
            Message(role="user", content="old user"),
            Message(
                role="assistant",
                content="old assistant",
                provider_data={"signature": "sig-old", "keep": "yes"},
                reasoning_content="old thinking",
                redacted_reasoning_content="old redacted",
            ),
            Message(role="user", content="current user"),
            Message(
                role="assistant",
                content="current assistant",
                provider_data={"signature": "sig-current"},
                reasoning_content="current thinking",
                redacted_reasoning_content="current redacted",
            ),
        ],
    )
    remaining_runs = [remaining_run]
    if split_runs:
        remaining_runs.append(_completed_run("run-3", messages=remaining_run.messages[2:]))
        remaining_run.messages = remaining_run.messages[:2]
    session = _session(
        "session-1",
        runs=[
            _completed_run(
                "run-1",
                messages=[
                    Message(role="user", content="u" * 200),
                    Message(role="assistant", content="a" * 200),
                ],
            ),
            *remaining_runs,
        ],
    )
    seed_session(storage, session)
    summary_text = "merged summary " * 40
    summary_input_budget = next(
        budget
        for budget in range(1, 10_000)
        if len(
            build_summary_input(
                previous_summary=None,
                compacted_runs=list(session.runs),
                max_input_tokens=budget,
                history_settings=_ALL_HISTORY_SETTINGS,
                token_estimator=quarter_tokens,
            ).included_runs,
        )
        == 1
        and build_summary_input(
            previous_summary=summary_text,
            compacted_runs=[remaining_run],
            max_input_tokens=budget,
            history_settings=_ALL_HISTORY_SETTINGS,
            token_estimator=quarter_tokens,
        ).included_runs
        == []
    )

    with patch(
        "mindroom.history.summarizer.generate_compaction_summary",
        new=AsyncMock(return_value=summary_text),
    ):
        outcome = await compact_scope_history(
            storage=storage,
            session=session,
            mode="auto",
            summarizer=_summarizer(input_budget_tokens=summary_input_budget),
            available_history_budget=1,
            max_summary_tokens=None,
            before_tokens=2,
            replay_window_tokens=16_000,
            threshold_tokens=1,
            progress=None,
            complete=_reported,
            model=ScriptedModel([]),
        )

    assert outcome is not None
    persisted = storage.load_session("session-1")
    assert persisted is not None
    assert [run.run_id for run in persisted.runs] == [run.run_id for run in remaining_runs]
    remaining_messages = [message for run in persisted.runs for message in run.messages]
    assert remaining_messages[1].provider_data == {"signature": "sig-old", "keep": "yes"}
    assert remaining_messages[1].reasoning_content == "old thinking"
    assert remaining_messages[1].redacted_reasoning_content == "old redacted"
    assert remaining_messages[3].provider_data == {"signature": "sig-current"}
    assert remaining_messages[3].reasoning_content == "current thinking"
    assert remaining_messages[3].redacted_reasoning_content == "current redacted"


@pytest.mark.asyncio
@pytest.mark.parametrize("portable", [False, True])
async def test_compact_scope_history_emits_progress_after_persisted_chunks(tmp_path: Path, *, portable: bool) -> None:
    """Visible compaction should update progress after each durable non-final chunk."""
    config, runtime_paths = _make_config(tmp_path)
    storage = create_session_storage("test_agent", config, runtime_paths, execution_identity=None)
    first_run = _completed_run(
        "run-1",
        messages=[
            Message(role="user", content="u" * 200),
            Message(role="assistant", content="a" * 200),
        ],
    )
    second_run = _completed_run(
        "run-2",
        messages=[
            Message(role="user", content="0123456789" * 60),
            Message(role="assistant", content="b" * 200),
        ],
    )
    working_session = _session("session-1", runs=[first_run, second_run])
    seed_session(storage, working_session)
    history_settings = config.resolve_scope("test_agent").history_settings
    before_tokens = estimate_prompt_visible_history_tokens(
        session=working_session,
        history_settings=history_settings,
        model=ScriptedModel([]),
    )
    summary_input_budget = next(
        budget
        for budget in range(1, 5_000)
        if len(
            build_summary_input(
                previous_summary=None,
                compacted_runs=[first_run, second_run],
                max_input_tokens=budget,
                history_settings=_ALL_HISTORY_SETTINGS,
                token_estimator=quarter_tokens,
            ).included_runs,
        )
        == 1
        and len(
            build_summary_input(
                previous_summary="merged summary",
                compacted_runs=[second_run],
                max_input_tokens=budget,
                history_settings=_ALL_HISTORY_SETTINGS,
                token_estimator=quarter_tokens,
            ).included_runs,
        )
        == 1
    )
    progress_events: list[CompactionLifecycleProgress] = []
    model = responses_adapter(tmp_path) if portable else ScriptedModel([])

    async def record_progress(event: CompactionLifecycleProgress) -> None:
        persisted = storage.load_session("session-1")
        assert persisted is not None
        assert persisted.summary is not None
        assert [run.run_id for run in persisted.runs] == ["run-2"]
        progress_events.append(event)

    with patch(
        "mindroom.history.summarizer.generate_compaction_summary",
        new=AsyncMock(return_value="merged summary"),
    ):
        outcome = await compact_scope_history(
            storage=storage,
            session=working_session,
            summarizer=_summarizer(input_budget_tokens=summary_input_budget, history_settings=history_settings),
            mode="auto",
            available_history_budget=1,
            max_summary_tokens=None,
            before_tokens=estimate_prompt_visible_history_tokens(
                session=working_session,
                history_settings=history_settings,
                model=model,
            ),
            replay_window_tokens=None,
            threshold_tokens=None,
            progress=record_progress,
            complete=_reported,
            model=model,
        )

    assert outcome is not None
    assert outcome.compacted_run_count == 2
    assert len(progress_events) == 1
    assert progress_events[0].mode == "auto"
    assert progress_events[0].session_id == "session-1"
    assert progress_events[0].scope == "agent:test_agent"
    assert progress_events[0].summary_model == "summary-model"
    assert progress_events[0].before_tokens == outcome.before_tokens
    if portable:
        # Six hundred decimal digits need at least two hundred tokens, before
        # the retained answer, summary wrapper, and Responses framing.
        assert progress_events[0].after_tokens > 300
        assert outcome.before_tokens > before_tokens
    else:
        assert outcome.before_tokens == before_tokens
    assert outcome.after_tokens < progress_events[0].after_tokens
    assert progress_events[0].compacted_run_count == 1
    assert progress_events[0].runs_before == 2
    assert progress_events[0].runs_remaining == 1


@pytest.mark.asyncio
async def test_run_local_summary_switches_to_fallback_for_later_chunks() -> None:
    """Chunked run-local summaries switch once to the fallback, which then writes every later chunk."""
    runs = [
        _completed_run(
            f"run-{index}",
            messages=[
                Message(role="user", content=f"RUN{index}-MARKER " + ("u" * 16_000)),
                Message(role="assistant", content="a" * 16_000),
            ],
        )
        for index in (1, 2)
    ]
    primary = summary_model()
    fallback = summary_model(model_id="fallback-model-id")
    summary_mock = AsyncMock(
        side_effect=[
            ModelSafeguardRefusal(provider="fake", usage=MessageMetrics()),
            "first chunk summary",
            "merged summary",
        ],
    )

    with patch("mindroom.history.summarizer.generate_compaction_summary", new=summary_mock):
        summary, served_by = await summarize_runs(
            _summarizer(
                primary,
                6_000,
                fallback=SummaryModel(model=fallback, name="fallback-model", input_budget_tokens=6_000),
                timeout_seconds=30,
            ),
            None,
            runs,
        )

    assert summary == "merged summary"
    assert served_by == "fallback-model"
    assert [call.kwargs["model"] for call in summary_mock.await_args_list] == [primary, fallback, fallback]
    summary_inputs = [call.kwargs["summary_input"] for call in summary_mock.await_args_list]
    assert "RUN1-MARKER" in summary_inputs[1]
    assert "RUN2-MARKER" in summary_inputs[2]
    assert "first chunk summary" in summary_inputs[2]


@pytest.mark.asyncio
async def test_a_fallback_chunk_that_was_not_stored_does_not_name_the_serving_model(tmp_path: Path) -> None:
    """Only a stored chunk's model is reported; a refused chunk the fallback wrote but could not store is not."""
    config, runtime_paths = _make_config(tmp_path)
    storage = create_session_storage("test_agent", config, runtime_paths, execution_identity=None)
    session = _session(
        "session-1",
        runs=[
            _completed_run(
                f"run-{index}",
                messages=[
                    Message(role="user", content=f"RUN{index}-MARKER " + ("u" * 16_000)),
                    Message(role="assistant", content="a" * 16_000),
                ],
            )
            for index in (1, 2)
        ],
    )
    seed_session(storage, session)
    fallback = SummaryModel(summary_model(model_id="fallback-model-id"), "fallback-model", 6_000)
    summary_mock = AsyncMock(
        side_effect=[
            "first chunk summary",
            ModelSafeguardRefusal(provider="fake", usage=MessageMetrics()),
            "merged summary",
        ],
    )
    appended: list[bool] = []

    def append_chunk(*args: object, **kwargs: object) -> int | None:
        # The fallback's chunk loses its compare-and-append to a concurrent writer.
        stored = append_compaction_chunk(*args, **kwargs) if not appended else None
        appended.append(stored is not None)
        return stored

    with (
        patch("mindroom.history.summarizer.generate_compaction_summary", new=summary_mock),
        patch("mindroom.history.compaction.append_compaction_chunk", new=append_chunk),
    ):
        outcome = await compact_scope_history(
            storage=storage,
            session=session,
            mode="manual",
            summarizer=_summarizer(input_budget_tokens=6_000, fallback=fallback),
            available_history_budget=None,
            max_summary_tokens=None,
            before_tokens=0,
            replay_window_tokens=None,
            threshold_tokens=None,
            progress=None,
            complete=_reported,
            model=ScriptedModel([]),
        )

    assert appended == [True, False]
    assert outcome is not None
    assert outcome.summary == "first chunk summary"
    assert outcome.summary_model == "summary-model"


@pytest.mark.asyncio
async def test_prepare_history_for_run_compaction_preserves_seen_event_ids(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config, runtime_paths = _make_config(
        tmp_path,
        compaction=CompactionOverrideConfig(enabled=True),
        context_window=64_000,
    )
    storage = create_session_storage("test_agent", config, runtime_paths, execution_identity=None)
    session = _session(
        "session-1",
        runs=[
            RunRecord(
                run_id="run-1",
                agent_id="test_agent",
                status=RunStatus.completed,
                metadata={
                    "matrix_seen_event_ids": ["event-1", "event-2"],
                    "matrix_response_event_id": "response-1",
                },
            ),
            RunRecord(
                run_id="run-2",
                agent_id="test_agent",
                status=RunStatus.completed,
                metadata={
                    "matrix_seen_event_ids": ["event-3"],
                    "matrix_response_event_id": "response-2",
                },
            ),
            RunRecord(
                run_id="run-3",
                agent_id="test_agent",
                status=RunStatus.completed,
                metadata={
                    "matrix_seen_event_ids": ["event-4"],
                    "matrix_response_event_id": "response-3",
                },
            ),
            RunRecord(
                run_id="run-4",
                agent_id="test_agent",
                status=RunStatus.completed,
                metadata={
                    "matrix_seen_event_ids": ["event-5"],
                    "matrix_response_event_id": "response-4",
                },
            ),
        ],
    )
    session.metadata = with_force_compaction(session.metadata)
    seed_session(storage, session)

    install_model_providers(monkeypatch, {"default": summary_model()})
    with patch(
        "mindroom.history.summarizer.generate_compaction_summary",
        new=AsyncMock(
            return_value="merged summary",
        ),
    ):
        await prepare_history_for_run_for_test(
            agent_name="test_agent",
            full_prompt="Current prompt",
            session_id="session-1",
            runtime_paths=runtime_paths,
            config=config,
            execution_identity=None,
            storage=storage,
            session=session,
        )

    persisted = storage.load_session("session-1")
    assert persisted is not None
    assert persisted.runs == []
    assert read_scope_seen_event_ids(storage, persisted) == {
        "event-1",
        "event-2",
        "event-3",
        "event-4",
        "event-5",
        "response-1",
        "response-2",
        "response-3",
        "response-4",
    }


@pytest.mark.asyncio
async def test_xml_only_history_skips_replay_basis_computation() -> None:
    """When no run contains a readable native checkpoint, _after_native_checkpoint never calls replay_basis."""
    runs = [_completed_run(f"run-{index}") for index in range(5)]
    with (
        patch("mindroom.history.summarizer.replay_basis", side_effect=AssertionError("replay_basis should not run")),
        patch("mindroom.history.summarizer.generate_compaction_summary", new=AsyncMock(return_value="xml summary")),
    ):
        summary, _ = await summarize_runs(_summarizer(), "PREVIOUS SUMMARY", runs)
    assert summary == "xml summary"


@pytest.mark.asyncio
@pytest.mark.parametrize("rewrite_during", ["chunk1", "chunk2"])
async def test_two_chunk_compaction_does_not_overwrite_in_place_rewritten_second_run(
    tmp_path: Path,
    rewrite_during: str,
) -> None:
    """An in-place save_interrupted_record rewrite of run B during chunk 1 or chunk 2 must never lose B-new."""
    config, runtime_paths = _make_config(tmp_path)
    storage = create_session_storage("test_agent", config, runtime_paths, execution_identity=None)
    first_run = _completed_run(
        "run-1",
        messages=[
            Message(role="user", content="first question " + "u" * 200),
            Message(role="assistant", content="first answer " + "a" * 200),
        ],
    )
    second_run = _completed_run(
        "run-2",
        messages=[
            Message(role="user", content="second question " + "v" * 200),
            Message(role="assistant", content="OLD_B_ANSWER " + "b" * 200),
        ],
    )
    session = _session("session-1", runs=[first_run, second_run])
    seed_session(storage, session)
    history_settings = config.resolve_scope("test_agent").history_settings
    summary_input_budget = next(
        budget
        for budget in range(1, 5_000)
        if len(
            build_summary_input(
                previous_summary=None,
                compacted_runs=[first_run, second_run],
                max_input_tokens=budget,
                history_settings=history_settings,
                token_estimator=quarter_tokens,
            ).included_runs,
        )
        == 1
        and "OLD_B_ANSWER"
        in build_summary_input(
            previous_summary="summary of run-1",
            compacted_runs=[second_run],
            max_input_tokens=budget,
            history_settings=history_settings,
            token_estimator=quarter_tokens,
        ).text
    )

    def _run2_seq_and_status() -> tuple[int, str]:
        with storage.transaction(write=False) as connection:
            row = connection.execute(
                f"SELECT seq, status FROM {storage.names.log_runs} WHERE session_id = ? AND run_id = ?",  # noqa: S608
                ("session-1", "run-2"),
            ).fetchone()
        assert row is not None
        return (int(row[0]), str(row[1]))

    def _rewrite_second_run_in_place() -> None:
        before = _run2_seq_and_status()
        writer = storage.load_session("session-1")
        assert writer is not None
        target = next(run for run in writer.runs if run.run_id == "run-2")
        target.messages[1].content = "NEW_B_ANSWER " + "b" * 200
        assert storage.save_interrupted_record(writer, target) == "written"
        assert _run2_seq_and_status() == before

    seen_prompts: list[str] = []

    async def _summarize(**kwargs: object) -> str:
        prompt = str(kwargs["summary_input"])
        seen_prompts.append(prompt)
        call_index = len(seen_prompts)
        if (rewrite_during == "chunk1" and call_index == 1) or (rewrite_during == "chunk2" and call_index == 2):
            _rewrite_second_run_in_place()
        if call_index == 1:
            return "summary of run-1"
        if "NEW_B_ANSWER" in prompt:
            return "summary of NEW_B_ANSWER"
        return "summary of OLD_B_ANSWER"

    with patch("mindroom.history.summarizer.generate_compaction_summary", new=_summarize):
        outcome = await compact_scope_history(
            storage=storage,
            session=session,
            mode="auto",
            summarizer=_summarizer(input_budget_tokens=summary_input_budget, history_settings=history_settings),
            available_history_budget=1,
            max_summary_tokens=None,
            before_tokens=2,
            replay_window_tokens=16_000,
            threshold_tokens=1,
            progress=None,
            complete=_reported,
            model=ScriptedModel([]),
        )

    assert outcome is not None
    assert len(seen_prompts) == 2
    persisted = storage.load_session("session-1")
    assert persisted is not None
    assert persisted.summary is not None
    if rewrite_during == "chunk1":
        # Prefix-only validation allowed chunk 1 to commit run-1; chunk 2 refreshed run-2 and summarized NEW_B_ANSWER.
        assert "NEW_B_ANSWER" in seen_prompts[1]
        assert "OLD_B_ANSWER" not in seen_prompts[1]
        assert persisted.summary.text == "summary of NEW_B_ANSWER"
        assert persisted.runs == []
    else:
        # Chunk 2 captured a fresh proof of OLD_B_ANSWER before run-2 was rewritten, so CAS rejected publishing over NEW_B_ANSWER.
        assert "OLD_B_ANSWER" in seen_prompts[1]
        assert persisted.summary.text == "summary of run-1"
        assert [run.run_id for run in persisted.runs] == ["run-2"]
        assert "NEW_B_ANSWER" in str(persisted.runs[0].messages[1].content)
