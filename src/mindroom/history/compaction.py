"""Scoped compaction persistence, hook emission, and lifecycle orchestration."""

from __future__ import annotations

import asyncio
from dataclasses import replace
from datetime import UTC, datetime
from functools import partial
from typing import TYPE_CHECKING, Literal
from uuid import uuid4

from mindroom.background_tasks import run_blocking_until_complete, run_coroutine_until_complete
from mindroom.history.conversation_text import utterances
from mindroom.history.replay import (
    current_summary_text,
    estimate_prompt_visible_history_tokens,
    scope_visible_runs,
)
from mindroom.history.storage import (
    ChunkBasis,
    FoldBasis,
    append_compaction_chunk,
    append_fold,
    read_chunk_basis,
    record_summary_usage,
)
from mindroom.history.summarizer import (
    ChunkState,
    Summarizer,
    SummaryChunk,
    summarize_chunk,
    summarize_runs,
)
from mindroom.history.summary_call import CompactionSummaryOutputLimitError, SummaryBudgetExceededError
from mindroom.history.types import (
    CompactionLifecycleProgress,
    CompactionOutcome,
    HistoryScope,
    ScopeSummary,
    owner_scope,
    replayed_summary_text,
)
from mindroom.hooks import EVENT_COMPACTION_AFTER, EVENT_COMPACTION_BEFORE, CompactionHookContext, TranscriptLine, emit
from mindroom.llm.runs import RunRecord
from mindroom.logging_config import get_logger
from mindroom.session_storage.lanes import run_session_storage_operation
from mindroom.timing import timed
from mindroom.tool_system.runtime_context import (
    current_requester_id,
    get_tool_runtime_context,
    scope_hook_context_kwargs,
    scope_workspace_root,
)

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Coroutine, Sequence
    from pathlib import Path

    from mindroom.history.conversation_text import Utterance
    from mindroom.history.storage import Fold
    from mindroom.history.summary_call import SummaryUsageRecorder
    from mindroom.history.summary_fork import SummaryFork
    from mindroom.history.types import CompactionMode
    from mindroom.llm.messages import Message
    from mindroom.llm.provider import ModelProvider
    from mindroom.llm.runs import AnyRunRecord
    from mindroom.session_storage.store import ConversationStore
    from mindroom.session_storage.types import ConversationSession

logger = get_logger(__name__)


def scope_usage_recorder(
    storage: ConversationStore | Callable[[], ConversationStore],
    session_id: str,
    *,
    initial_session: ConversationSession | None = None,
) -> SummaryUsageRecorder:
    """Record each summary response's usage under the current request's requester, creating ``initial_session`` if needed."""
    return partial(
        record_summary_usage,
        storage=storage,
        session_id=session_id,
        requester_id=current_requester_id(),
        initial_session=initial_session,
    )


type CompactionKind = Literal["pre_reply", "mid_turn", "run_local", "native", "idle"]
type CompactionCommitGuard = Callable[[Callable[[], Awaitable[bool]]], Awaitable[bool]]


class _UnsetWorkspaceRoot:
    """Sentinel indicating ``emit_compaction_hook`` should resolve ``workspace_root`` lazily."""


_UNSET_WORKSPACE_ROOT = _UnsetWorkspaceRoot()


def _utterance_line(said: Utterance) -> TranscriptLine:
    return TranscriptLine(
        role="user" if said.kind == "said" else "assistant",
        sender=said.sender,
        display_name=said.display_name,
        text=said.unredacted,
    )


def _compaction_transcript(runs: Sequence[AnyRunRecord]) -> tuple[TranscriptLine, ...]:
    """Return what was said in ``runs``, oldest first, as compaction hooks read it."""
    return tuple(_utterance_line(said) for run in runs for said in utterances(run))


def _stored_lines_by_message_id(
    selected_ids: set[str],
    session_runs: Sequence[AnyRunRecord],
) -> dict[str, list[TranscriptLine]]:
    """Index stored-run transcript lines by message id, inspecting only runs matching ``selected_ids``."""
    stored_lines: dict[str, list[TranscriptLine]] = {}
    remaining_ids = set(selected_ids)
    for run in session_runs:
        if not remaining_ids:
            break
        matched_ids = {msg.id for msg in run.messages if msg.id and msg.id in remaining_ids}
        if not matched_ids:
            continue
        remaining_ids -= matched_ids
        run_lines: dict[str, list[TranscriptLine]] = {msg_id: [] for msg_id in matched_ids}
        for said in utterances(run):
            msg_id = said.message.id
            if msg_id and msg_id in run_lines:
                run_lines[msg_id].append(_utterance_line(said))
        for msg_id, msg_lines in run_lines.items():
            stored_lines.setdefault(msg_id, msg_lines)
    return stored_lines


def projected_messages_transcript(
    history_messages: Sequence[Message],
    current_messages: Sequence[Message],
    *,
    record: AnyRunRecord,
    session_runs: Sequence[AnyRunRecord] = (),
) -> tuple[TranscriptLine, ...]:
    """Project replayed ``history_messages`` and ``current_messages`` into compaction transcript lines.

    History messages matching a stored run in ``session_runs`` reuse that run's ``utterances`` projection so run-level
    attribution and exclusions (automation turns, job follow-up prompts, stopped turns) are preserved.
    """
    lines: list[TranscriptLine] = []
    if history_messages:
        selected_ids = {msg.id for msg in history_messages if msg.id}
        stored_lines_by_msg_id = _stored_lines_by_message_id(selected_ids, session_runs)
        seen_stored_ids: set[str] = set()
        for msg in history_messages:
            if msg.id and msg.id in stored_lines_by_msg_id:
                if msg.id not in seen_stored_ids:
                    seen_stored_ids.add(msg.id)
                    lines.extend(stored_lines_by_msg_id[msg.id])
            else:
                lines.extend(_compaction_transcript([RunRecord(run_id="", messages=[msg])]))
    if current_messages:
        lines.extend(
            _compaction_transcript(
                [
                    RunRecord(
                        run_id="",
                        user_id=record.user_id,
                        messages=list(current_messages),
                        metadata=record.metadata,
                    ),
                ],
            ),
        )
    return tuple(lines)


async def emit_compaction_hook(
    *,
    event_name: str,
    scope: HistoryScope,
    transcript: Sequence[TranscriptLine],
    session_id: str,
    token_count_before: int,
    token_count_after: int | None = None,
    compaction_summary: str | None = None,
    kind: CompactionKind | None = None,
    mode: CompactionMode | None = None,
    summary_model: str | None = None,
    compacted_at: str | None = None,
    compacted_run_count: int | None = None,
    workspace_root: Path | _UnsetWorkspaceRoot | None = _UNSET_WORKSPACE_ROOT,
) -> Path | _UnsetWorkspaceRoot | None:
    """Emit a compaction observer hook when registered, resolving and returning ``workspace_root`` lazily."""
    runtime_context = get_tool_runtime_context()
    if runtime_context is None or not runtime_context.hooks.registry.has_hooks(event_name):
        return workspace_root
    effective_session_id = session_id or runtime_context.session_id
    resolved_workspace = (
        await asyncio.to_thread(scope_workspace_root, runtime_context, scope)
        if isinstance(workspace_root, _UnsetWorkspaceRoot)
        else workspace_root
    )
    hook_kwargs = scope_hook_context_kwargs(
        runtime_context,
        event_name=event_name,
        correlation_id=runtime_context.correlation_id or f"{event_name}:{effective_session_id}:{uuid4().hex}",
        scope=scope,
        session_id=effective_session_id,
    )
    # Compaction hooks always attribute to the compacted scope's own id (e.g. a team member).
    hook_kwargs["agent_name"] = scope.scope_id
    context = CompactionHookContext(
        **hook_kwargs,
        transcript=tuple(transcript),
        token_count_before=token_count_before,
        token_count_after=token_count_after,
        compaction_summary=compaction_summary,
        workspace_root=resolved_workspace,
        kind=kind,
        mode=mode,
        summary_model=summary_model,
        compacted_at=compacted_at,
        compacted_run_count=compacted_run_count,
        requester_id=runtime_context.requester_id,
    )
    await emit(runtime_context.hooks.registry, event_name, context)
    return resolved_workspace


def compaction_hooks_registered(*event_names: str) -> bool:
    """Return whether any compaction hook for ``event_names`` (default: before or after) is registered."""
    runtime_context = get_tool_runtime_context()
    if runtime_context is None:
        return False
    events = event_names or (EVENT_COMPACTION_BEFORE, EVENT_COMPACTION_AFTER)
    return any(runtime_context.hooks.registry.has_hooks(event_name) for event_name in events)


@timed("system_prompt_assembly.history_prepare.compaction")
async def compact_scope_history(
    *,
    storage: ConversationStore,
    session: ConversationSession,
    mode: CompactionMode,
    summarizer: Summarizer,
    available_history_budget: int | None,
    max_summary_tokens: int | None,
    before_tokens: int,
    replay_window_tokens: int | None,
    threshold_tokens: int | None,
    progress: Callable[[CompactionLifecycleProgress], Awaitable[None]] | None,
    complete: Callable[[CompactionOutcome], Awaitable[CompactionOutcome]] | None = None,
    model: ModelProvider,
    fork: SummaryFork | None = None,
    fork_only: bool = False,
    kind: CompactionKind = "pre_reply",
    require_unmodified_tail: bool = False,
    guard_commit: CompactionCommitGuard | None = None,
) -> CompactionOutcome | None:
    """Compact the scope owning ``session`` by appending summary rows that fold its oldest runs, chunk by chunk.

    ``max_summary_tokens`` is the most history the reply can replay; no chunk whose summary exceeds it, as ``model``'s
    route sizes it, is stored. ``progress`` receives progress after each stored chunk that leaves runs to replay, and
    ``complete`` receives the outcome after the last stored chunk. ``guard_commit`` gates just the storage append,
    not the model request or hooks. Idle compaction always requires a warm fork, and propagates summary budget errors.
    """
    scope = owner_scope(session)
    history_settings = summarizer.history_settings
    visible_runs = scope_visible_runs(session)
    fork_only = fork_only or kind == "idle"
    if not visible_runs or (fork_only and fork is None):
        return None
    if kind == "idle":
        replay_cap = before_tokens - 1
        max_summary_tokens = replay_cap if max_summary_tokens is None else min(max_summary_tokens, replay_cap)

    hooks_registered = compaction_hooks_registered()
    compacted_transcript: list[TranscriptLine] = []
    resolved_workspace: Path | _UnsetWorkspaceRoot | None = _UNSET_WORKSPACE_ROOT
    estimate_tokens = partial(estimate_prompt_visible_history_tokens, history_settings=history_settings, model=model)

    async def before_persist(included_runs: Sequence[AnyRunRecord]) -> None:
        nonlocal resolved_workspace
        resolved_workspace = await emit_compaction_hook(
            event_name=EVENT_COMPACTION_BEFORE,
            scope=scope,
            transcript=_compaction_transcript(included_runs) if hooks_registered else (),
            session_id=session.session_id,
            token_count_before=before_tokens,
            kind=kind,
            mode=mode,
            workspace_root=resolved_workspace,
        )

    def on_chunk_committed(chunk: SummaryChunk) -> None:
        if hooks_registered:
            compacted_transcript.extend(_compaction_transcript(chunk.included_runs))

    async def after_persist(
        chunk: SummaryChunk,
        compacted_run_count: int,
        remaining_runs: Sequence[AnyRunRecord],
    ) -> None:
        if progress is None or not remaining_runs:
            return
        snapshot = replace(
            session,
            summary=ScopeSummary(text=chunk.summary, updated_at=datetime.now(UTC)),
            runs=list(remaining_runs),
        )
        after_tokens = await asyncio.to_thread(estimate_tokens, session=snapshot)
        await progress(
            CompactionLifecycleProgress(
                mode=mode,
                session_id=session.session_id,
                scope=scope.key,
                summary_model=chunk.model.name,
                before_tokens=before_tokens,
                after_tokens=after_tokens,
                history_budget_tokens=available_history_budget,
                runs_before=len(visible_runs),
                compacted_run_count=compacted_run_count,
                runs_remaining=len(remaining_runs),
                threshold_tokens=threshold_tokens,
            ),
        )

    outcome = None

    async def report(chunk: SummaryChunk, compacted_run_count: int) -> None:
        nonlocal outcome
        summary_model = chunk.model
        logger.info(
            "Compaction summary generated",
            session_id=session.session_id,
            scope=scope.key,
            compacted_runs=compacted_run_count,
            model=summary_model.model.identity.id,
        )
        after_tokens = await asyncio.to_thread(estimate_tokens, session=session)
        outcome = await report_committed(
            CompactionOutcome(
                mode=mode,
                session_id=session.session_id,
                scope=scope.key,
                summary=chunk.summary,
                summary_model=summary_model.name,
                before_tokens=before_tokens,
                after_tokens=after_tokens,
                window_tokens=replay_window_tokens or 0,
                threshold_tokens=threshold_tokens or 0,
                runs_before=len(visible_runs),
                runs_after=len(scope_visible_runs(session)),
                compacted_run_count=compacted_run_count,
                compacted_at=iso_utc_now(),
                history_budget_tokens=available_history_budget,
            ),
            scope=scope,
            transcript=compacted_transcript,
            hook_run_count=compacted_run_count,
            complete=complete,
            kind=kind,
            workspace_root=resolved_workspace,
        )

    try:
        await _rewrite_working_session_for_compaction(
            storage=storage,
            persisted_session=session,
            summarizer=summarizer,
            runs=visible_runs,
            max_summary_tokens=max_summary_tokens,
            model=model,
            before_persist=before_persist,
            after_persist=after_persist,
            report=report,
            on_chunk_committed=on_chunk_committed,
            fork=fork,
            fork_only=fork_only,
            require_unmodified_tail=require_unmodified_tail,
            guard_commit=guard_commit,
        )
    except ConversationChangedError:
        await run_session_storage_operation(lambda: storage, lambda opened: opened.reload_log(session))
        raise
    return outcome


async def _execute_storage_write(
    storage: ConversationStore,
    write: Callable[[ConversationStore], bool],
    *,
    guard_commit: CompactionCommitGuard | None = None,
    reload_session: ConversationSession | None = None,
) -> tuple[bool, asyncio.CancelledError | None]:
    """Run one CAS storage write, tracking whether it committed even if cancelled mid-write.

    When ``guard_commit`` is set, cancellation during an accepted lane write lets the lock release first and returns
    ``(True, cancelled)`` so the caller can drain hooks and markers outside the lock before re-raising.
    """
    committed = False

    def persist(opened: ConversationStore) -> bool:
        nonlocal committed
        committed = write(opened)
        return committed

    async def run_write() -> bool:
        return await run_session_storage_operation(lambda: storage, persist)

    cancelled: asyncio.CancelledError | None = None
    try:
        appended = await (run_write() if guard_commit is None else guard_commit(run_write))
    except ConversationChangedError:
        if reload_session is not None:
            await run_session_storage_operation(lambda: storage, lambda opened: opened.reload_log(reload_session))
        raise
    except asyncio.CancelledError as error:
        if not committed:
            raise
        appended, cancelled = True, error
    if not appended:
        if reload_session is not None:
            await run_session_storage_operation(lambda: storage, lambda opened: opened.reload_log(reload_session))
        return False, None
    return True, cancelled


async def commit_compaction(
    outcome: CompactionOutcome,
    *,
    scope: HistoryScope,
    kind: CompactionKind,
    transcript: Sequence[TranscriptLine],
    storage: ConversationStore | None = None,
    write: Callable[[ConversationStore], bool] | None = None,
    on_commit: Callable[[], None] | None = None,
    guard_commit: CompactionCommitGuard | None = None,
    reload_session: ConversationSession | None = None,
    hook_mode: CompactionMode | None = None,
    before_run_count: int | None = None,
    hook_run_count: int | None = None,
    complete: Callable[[CompactionOutcome], Awaitable[CompactionOutcome]] | None = None,
) -> CompactionOutcome:
    """Emit before-hook, commit once (optionally guarded), drain reporting outside any lock, and return the outcome.

    Token units follow the caller's contract: history-share tokens for pre-reply/idle text, persisted-prefix tokens
    for native checkpoints, and whole-request tokens for mid-turn and run-local folds.
    """
    effective_hook_mode = outcome.mode if hook_mode is None else hook_mode
    workspace_root = await emit_compaction_hook(
        event_name=EVENT_COMPACTION_BEFORE,
        scope=scope,
        transcript=transcript,
        session_id=outcome.session_id,
        token_count_before=outcome.before_tokens,
        kind=kind,
        mode=effective_hook_mode,
        compacted_run_count=before_run_count,
    )

    async def report() -> CompactionOutcome:
        return await run_coroutine_until_complete(
            report_committed(
                outcome,
                scope=scope,
                transcript=transcript,
                hook_run_count=hook_run_count,
                complete=complete,
                kind=kind,
                hook_mode=effective_hook_mode,
                workspace_root=workspace_root,
            ),
        )

    async def commit_and_report() -> CompactionOutcome:
        cancelled: asyncio.CancelledError | None = None
        if storage is not None and write is not None:
            appended, cancelled = await _execute_storage_write(
                storage,
                write,
                guard_commit=guard_commit,
                reload_session=reload_session,
            )
            if not appended:
                raise ConversationChangedError
        if on_commit is not None:
            on_commit()
        if cancelled is not None:
            await report()
            raise cancelled
        return await report()

    if storage is not None and write is not None and guard_commit is None:
        return await run_coroutine_until_complete(commit_and_report())
    return await commit_and_report()


async def _summarize_next_chunk(
    summarizer: Summarizer,
    *,
    previous_summary: str | None,
    remaining: Sequence[AnyRunRecord],
    state: ChunkState,
    max_summary_tokens: int | None,
    model: ModelProvider,
    fork_only: bool,
    session_id: str,
    scope: HistoryScope,
    compacted_run_count: int,
) -> SummaryChunk | None:
    try:
        chunk = await summarize_chunk(
            summarizer,
            previous_summary,
            remaining,
            state=state,
            max_summary_tokens=max_summary_tokens,
            model=model,
        )
    except SummaryBudgetExceededError as error:
        if fork_only or isinstance(error, CompactionSummaryOutputLimitError):
            raise
        _stop_compaction(error, session_id, scope, compacted_run_count)
        return None
    if chunk is None and not fork_only:
        logger.warning(
            "Compaction skipped because no run fit the single-pass summary budget",
            session_id=session_id,
            scope=scope.key,
            candidate_runs=len(remaining),
            summary_input_budget_tokens=state.current_model.input_budget_tokens,
        )
    return chunk


@timed("system_prompt_assembly.history_prepare.compaction.rewrite_working_session")
async def _rewrite_working_session_for_compaction(  # noqa: C901
    *,
    storage: ConversationStore,
    persisted_session: ConversationSession,
    summarizer: Summarizer,
    runs: Sequence[AnyRunRecord],
    max_summary_tokens: int | None,
    model: ModelProvider,
    before_persist: Callable[[Sequence[AnyRunRecord]], Awaitable[None]],
    after_persist: Callable[[SummaryChunk, int, Sequence[AnyRunRecord]], Awaitable[None]],
    report: Callable[[SummaryChunk, int], Coroutine[object, object, None]],
    on_chunk_committed: Callable[[SummaryChunk], None] | None = None,
    fork: SummaryFork | None = None,
    fork_only: bool = False,
    require_unmodified_tail: bool = False,
    guard_commit: CompactionCommitGuard | None = None,
) -> None:
    """Fold ``runs``, oldest first, into one appended summary row per chunk.

    Tries ``fork`` once on the first pass and falls back to XML only when the caller allows it.
    """
    scope = owner_scope(persisted_session)
    state = ChunkState(summarizer.model, summarizer.fallback, fork=fork, fork_only=fork_only)
    last_chunk: SummaryChunk | None = None
    reported = False
    previous_summary = current_summary_text(persisted_session)
    remaining = list(runs)

    async def _finish_report(chunk: SummaryChunk, compacted_count: int) -> None:
        nonlocal reported
        if reported:
            return
        reported = True
        await run_coroutine_until_complete(report(chunk, compacted_count))

    async def _write(chunk: SummaryChunk, basis: ChunkBasis, remaining_after: Sequence[AnyRunRecord]) -> bool:
        nonlocal last_chunk, previous_summary, remaining
        appended, cancelled = await _execute_storage_write(
            storage,
            partial(
                append_compaction_chunk,
                session=persisted_session,
                basis=basis,
                included_run_ids=tuple(run.run_id for run in chunk.included_runs),
                summary=chunk.summary,
                require_unmodified_tail=require_unmodified_tail,
            ),
            guard_commit=guard_commit,
        )
        if not appended:
            return False
        if on_chunk_committed is not None:
            on_chunk_committed(chunk)
        last_chunk, previous_summary, remaining = chunk, replayed_summary_text(chunk.summary), list(remaining_after)
        if cancelled is not None:
            await _finish_report(chunk, len(runs) - len(remaining))
            raise cancelled
        await after_persist(chunk, len(runs) - len(remaining), remaining)
        if not remaining:
            await _finish_report(chunk, len(runs))
        return True

    try:
        while remaining:
            compacted_run_count = len(runs) - len(remaining)
            basis = await run_blocking_until_complete(
                partial(
                    read_chunk_basis,
                    storage,
                    persisted_session,
                    [run.run_id for run in remaining],
                    previous_summary=previous_summary,
                    require_unmodified_tail=require_unmodified_tail,
                ),
            )
            if basis is None:
                _stop_compaction(ConversationChangedError(), persisted_session.session_id, scope, compacted_run_count)
                break
            chunk = await _summarize_next_chunk(
                summarizer,
                previous_summary=previous_summary,
                remaining=remaining,
                state=state,
                max_summary_tokens=max_summary_tokens,
                model=model,
                fork_only=fork_only,
                session_id=persisted_session.session_id,
                scope=scope,
                compacted_run_count=compacted_run_count,
            )
            if chunk is None:
                break
            remaining_after = remaining[len(chunk.included_runs) :]
            await before_persist(chunk.included_runs)
            commit = _write(chunk, basis, remaining_after)
            if not remaining_after and guard_commit is None:
                commit = run_coroutine_until_complete(commit)
            if not await commit:
                _stop_compaction(ConversationChangedError(), persisted_session.session_id, scope, compacted_run_count)
                break
    except asyncio.CancelledError:
        if last_chunk is not None and not reported:
            await _finish_report(last_chunk, len(runs) - len(remaining))
        raise
    if last_chunk is not None and not reported:
        await _finish_report(last_chunk, len(runs) - len(remaining))


class ConversationChangedError(RuntimeError):
    """The conversation no longer permits committing the compaction that read it."""

    def __init__(self) -> None:
        super().__init__("The conversation changed during compaction.")


def _stop_compaction(error: Exception, session_id: str, scope: HistoryScope, compacted_run_count: int) -> None:
    if compacted_run_count == 0:
        raise error
    logger.warning(
        "Compaction stopped early",
        reason=str(error),
        session_id=session_id,
        scope=scope.key,
        compacted_runs=compacted_run_count,
    )


async def compact_running_turn(
    *,
    storage: ConversationStore,
    session: ConversationSession,
    basis: FoldBasis,
    fold: Fold,
    snapshots: Sequence[AnyRunRecord],
    summarizer: Summarizer,
    before_tokens: int,
    replay_window_tokens: int | None,
    threshold_tokens: int | None,
    available_history_budget: int | None,
    max_summary_tokens: int | None,
    model: ModelProvider,
    on_commit: Callable[[str], None],
    rewritten_request_tokens: Callable[[str], int],
    complete: Callable[[CompactionOutcome], Awaitable[CompactionOutcome]],
    fork: SummaryFork | None = None,
    hook_mode: CompactionMode = "auto",
) -> CompactionOutcome:
    """Summarize ``basis.runs`` and ``snapshots``, validate and size pre-commit, then append one row storing ``fold``."""
    scope = owner_scope(session)
    summary, summary_model = await summarize_runs(
        summarizer,
        basis.summary,
        [*basis.runs, *snapshots],
        fork=fork,
        max_summary_tokens=max_summary_tokens,
        model=model,
        enforce_xml_budget=True,
    )
    after_tokens = await asyncio.to_thread(rewritten_request_tokens, summary)
    folded_run = RunRecord(
        run_id="",
        user_id=fold.run.user_id,
        messages=list(fold.messages),
        metadata=fold.run.metadata,
    )
    transcript = _compaction_transcript([*basis.runs, folded_run]) if compaction_hooks_registered() else ()
    outcome = CompactionOutcome(
        mode="auto",
        session_id=session.session_id,
        scope=scope.key,
        summary=summary,
        summary_model=summary_model.name,
        before_tokens=before_tokens,
        after_tokens=after_tokens,
        window_tokens=replay_window_tokens or 0,
        threshold_tokens=threshold_tokens or 0,
        runs_before=len(basis.runs) + 1,
        runs_after=1,
        compacted_run_count=len(basis.runs) + 1,
        compacted_at=iso_utc_now(),
        history_budget_tokens=available_history_budget,
    )
    return await commit_compaction(
        outcome,
        scope=scope,
        kind="mid_turn",
        transcript=transcript,
        storage=storage,
        write=partial(append_fold, session=session, basis=basis, summary=summary, fold=fold),
        on_commit=partial(on_commit, summary),
        hook_mode=hook_mode,
        hook_run_count=outcome.compacted_run_count,
        complete=complete,
    )


async def report_committed(
    outcome: CompactionOutcome,
    *,
    scope: HistoryScope,
    transcript: Sequence[TranscriptLine],
    hook_run_count: int | None,
    complete: Callable[[CompactionOutcome], Awaitable[CompactionOutcome]] | None = None,
    kind: CompactionKind,
    hook_mode: CompactionMode | None = None,
    workspace_root: Path | _UnsetWorkspaceRoot | None = _UNSET_WORKSPACE_ROOT,
) -> CompactionOutcome:
    """Report the stored result to hooks, then to the lifecycle if one owns this compaction."""
    await emit_compaction_hook(
        event_name=EVENT_COMPACTION_AFTER,
        scope=scope,
        transcript=transcript,
        session_id=outcome.session_id,
        token_count_before=outcome.before_tokens,
        token_count_after=outcome.after_tokens,
        compaction_summary=outcome.summary or None,
        kind=kind,
        mode=outcome.mode if hook_mode is None else hook_mode,
        summary_model=outcome.summary_model,
        compacted_at=outcome.compacted_at,
        compacted_run_count=hook_run_count,
        workspace_root=workspace_root,
    )
    return await complete(outcome) if complete is not None else outcome


def iso_utc_now() -> str:
    """Return the current UTC timestamp as an ISO-8601 string with ``Z`` suffix."""
    return datetime.now(UTC).replace(microsecond=0).isoformat().replace("+00:00", "Z")


__all__ = [
    "CompactionCommitGuard",
    "CompactionKind",
    "ConversationChangedError",
    "SummaryBudgetExceededError",
    "commit_compaction",
    "compact_running_turn",
    "compact_scope_history",
    "compaction_hooks_registered",
    "emit_compaction_hook",
    "iso_utc_now",
    "projected_messages_transcript",
    "report_committed",
    "scope_usage_recorder",
]
