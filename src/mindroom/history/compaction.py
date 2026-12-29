"""Scoped compaction persistence, hook emission, and lifecycle orchestration."""

from __future__ import annotations

import asyncio
from dataclasses import replace
from datetime import UTC, datetime
from functools import partial
from typing import TYPE_CHECKING, Literal, Protocol
from uuid import uuid4

from mindroom.background_tasks import run_blocking_until_complete, run_coroutine_until_complete
from mindroom.history.conversation_text import utterances
from mindroom.history.replay import (
    current_summary_text,
    estimate_prompt_visible_history_tokens,
    scope_visible_runs,
)
from mindroom.history.storage import (
    append_compaction_chunk,
    append_fold,
    latest_summary_row_id,
    read_chunk_basis,
    record_summary_usage,
)
from mindroom.history.summarizer import (
    ChunkState,
    Summarizer,
    SummaryChunk,
    check_summary_budget,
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
from mindroom.hooks.context import CompactionHookContext, TranscriptLine
from mindroom.hooks.execution import emit
from mindroom.hooks.types import EVENT_COMPACTION_AFTER, EVENT_COMPACTION_BEFORE
from mindroom.llm.runs import RunRecord
from mindroom.logging_config import get_logger
from mindroom.session_storage.lanes import run_session_storage_operation
from mindroom.timing import timed
from mindroom.tool_system.context_scope import current_requester_id, get_tool_runtime_context
from mindroom.tool_system.runtime_context import scope_hook_context_kwargs, scope_workspace_root

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Coroutine, Sequence
    from pathlib import Path
    from typing import Any

    from mindroom.history.conversation_text import Utterance
    from mindroom.history.summary_call import SummaryUsageRecorder
    from mindroom.history.summary_fork import SummaryFork
    from mindroom.history.types import CompactionMode
    from mindroom.llm.messages import Message
    from mindroom.llm.provider import ModelProvider
    from mindroom.llm.runs import AnyRunRecord
    from mindroom.session_storage.store import ConversationStore
    from mindroom.session_storage.summary_rows import Fold, FoldBasis, StoredPrefixProof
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
    kind: CompactionKind = "pre_reply",
    require_unmodified_tail: bool = False,
) -> CompactionOutcome | None:
    """Compact the scope owning ``session`` by appending summary rows that fold its oldest runs, chunk by chunk.

    ``max_summary_tokens`` is the most history the reply can replay; no chunk whose summary exceeds it, as ``model``'s
    route sizes it, is stored. ``progress`` receives progress after each stored chunk that leaves runs to replay, and
    ``complete`` receives the outcome after the last stored chunk. Idle compaction always requires a warm fork, and
    propagates summary budget errors.
    """
    scope = owner_scope(session)
    history_settings = summarizer.history_settings
    visible_runs = scope_visible_runs(session)
    fork_only = kind == "idle"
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
                summary_model=chunk.model_name,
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

    async def report(chunk: SummaryChunk, compacted_run_count: int, *, failed: bool = False) -> None:
        nonlocal outcome
        logger.info(
            "Compaction summary generated",
            session_id=session.session_id,
            scope=scope.key,
            compacted_runs=compacted_run_count,
            model=chunk.model_id,
        )
        after_tokens = await asyncio.to_thread(estimate_tokens, session=session)
        outcome = await _report_committed(
            CompactionOutcome(
                mode=mode,
                session_id=session.session_id,
                scope=scope.key,
                summary=chunk.summary,
                summary_model=chunk.model_name,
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
            complete=None if failed else complete,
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
        )
    except ConversationChangedError:
        await run_session_storage_operation(
            lambda: storage,
            lambda opened: opened.reload_log(session),
            session_id=session.session_id,
        )
        raise
    return outcome


async def _execute_storage_write[T](
    storage: ConversationStore,
    write: Callable[[ConversationStore], T],
    *,
    session_id: str,
    reload_session: ConversationSession | None = None,
) -> tuple[T | None, asyncio.CancelledError | None]:
    """Run one CAS storage write, retaining its result even if cancelled mid-write."""
    result: T | None = None

    def persist(opened: ConversationStore) -> T:
        nonlocal result
        result = write(opened)
        return result

    cancelled: asyncio.CancelledError | None = None
    try:
        appended = await run_session_storage_operation(lambda: storage, persist, session_id=session_id)
    except ConversationChangedError:
        if reload_session is not None:
            await run_session_storage_operation(
                lambda: storage,
                lambda opened: opened.reload_log(reload_session),
                session_id=session_id,
            )
        raise
    except asyncio.CancelledError as error:
        if not result:
            raise
        appended, cancelled = result, error
    if not appended and reload_session is not None:
        await run_session_storage_operation(
            lambda: storage,
            lambda opened: opened.reload_log(reload_session),
            session_id=session_id,
        )
    return appended, cancelled


async def commit_compaction(
    outcome: CompactionOutcome,
    *,
    scope: HistoryScope,
    kind: CompactionKind,
    transcript: Sequence[TranscriptLine],
    storage: ConversationStore,
    write: Callable[[ConversationStore], bool],
    before_transcript: Sequence[TranscriptLine] | None = None,
    on_commit: Callable[[], None] | None = None,
    reload_session: ConversationSession | None = None,
    before_commit: Callable[[], None] | None = None,
    hook_mode: CompactionMode | None = None,
    hook_run_count: int | None = None,
    complete: Callable[[CompactionOutcome], Awaitable[CompactionOutcome]] | None = None,
) -> CompactionOutcome:
    """Emit before-hook, revalidate, commit once, drain reporting cleanly under the lock, and return the outcome."""
    effective_hook_mode = outcome.mode if hook_mode is None else hook_mode
    workspace_root = await emit_compaction_hook(
        event_name=EVENT_COMPACTION_BEFORE,
        scope=scope,
        transcript=transcript if before_transcript is None else before_transcript,
        session_id=outcome.session_id,
        token_count_before=outcome.before_tokens,
        kind=kind,
        mode=effective_hook_mode,
    )
    if before_commit is not None:
        before_commit()

    async def commit_and_report() -> CompactionOutcome:
        appended, _ = await _execute_storage_write(
            storage,
            write,
            session_id=outcome.session_id,
            reload_session=reload_session,
        )
        if not appended:
            raise ConversationChangedError
        if on_commit is not None:
            on_commit()
        return await _report_committed(
            outcome,
            scope=scope,
            transcript=transcript,
            hook_run_count=hook_run_count,
            complete=complete,
            kind=kind,
            hook_mode=effective_hook_mode,
            workspace_root=workspace_root,
        )

    return await run_coroutine_until_complete(commit_and_report())


async def _summarize_next_chunk(
    summarizer: Summarizer,
    *,
    previous_summary: str | None,
    remaining: Sequence[AnyRunRecord],
    state: ChunkState,
    max_summary_tokens: int | None,
    model: ModelProvider,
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
        if state.fork_only or isinstance(error, CompactionSummaryOutputLimitError):
            raise
        _stop_compaction(error, session_id, scope, compacted_run_count)
        return None
    if chunk is None and not state.fork_only:
        logger.warning(
            "Compaction skipped because no run fit the single-pass summary budget",
            session_id=session_id,
            scope=scope.key,
            candidate_runs=len(remaining),
            summary_input_budget_tokens=state.current_model.input_budget_tokens,
        )
    return chunk


class _ReportCompaction(Protocol):
    """Report stored chunks, notifying only hooks if another chunk failed."""

    async def __call__(
        self,
        chunk: SummaryChunk,
        compacted_run_count: int,
        /,
        *,
        failed: bool = False,
    ) -> None: ...


@timed("system_prompt_assembly.history_prepare.compaction.rewrite_working_session")
async def _rewrite_working_session_for_compaction(  # noqa: C901, PLR0915
    *,
    storage: ConversationStore,
    persisted_session: ConversationSession,
    summarizer: Summarizer,
    runs: Sequence[AnyRunRecord],
    max_summary_tokens: int | None,
    model: ModelProvider,
    before_persist: Callable[[Sequence[AnyRunRecord]], Awaitable[None]],
    after_persist: Callable[[SummaryChunk, int, Sequence[AnyRunRecord]], Awaitable[None]],
    report: _ReportCompaction,
    on_chunk_committed: Callable[[SummaryChunk], None] | None = None,
    fork: SummaryFork | None = None,
    fork_only: bool = False,
    require_unmodified_tail: bool = False,
) -> None:
    """Fold ``runs``, oldest first, into one appended summary row per chunk.

    Tries ``fork`` once on the first pass and falls back to XML only when the caller allows it.
    """
    scope = owner_scope(persisted_session)
    state = ChunkState(summarizer.model, summarizer.fallbacks, fork=fork, fork_only=fork_only)
    last_chunk: SummaryChunk | None = None
    previous_summary = current_summary_text(persisted_session)
    remaining = list(runs)

    async def _write(
        chunk: SummaryChunk,
        basis: StoredPrefixProof,
        remaining_after: Sequence[AnyRunRecord],
        *,
        is_terminal: bool,
    ) -> bool:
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
            session_id=persisted_session.session_id,
        )
        if not appended:
            return False
        if on_chunk_committed is not None:
            on_chunk_committed(chunk)
        last_chunk, previous_summary = chunk, replayed_summary_text(chunk.summary)
        if remaining_after:
            # Reuse the reloaded session's snapshots so later chunks summarize and prove the current stored runs.
            reloaded = {run.run_id: run for run in scope_visible_runs(persisted_session)}
            remaining = [reloaded.get(run.run_id, run) for run in remaining_after]
        else:
            remaining = []
        if cancelled is not None:
            raise cancelled
        await after_persist(chunk, len(runs) - len(remaining), remaining)
        if is_terminal:
            await report(chunk, len(runs) - len(remaining))
        return True

    try:
        while remaining:
            compacted_run_count = len(runs) - len(remaining)
            basis = await run_blocking_until_complete(
                partial(
                    read_chunk_basis,
                    storage,
                    persisted_session,
                    remaining,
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
                session_id=persisted_session.session_id,
                scope=scope,
                compacted_run_count=compacted_run_count,
            )
            if chunk is None:
                break
            remaining_after = remaining[len(chunk.included_runs) :]
            summarizer.check_request_allowed()
            await before_persist(chunk.included_runs)
            summarizer.check_request_allowed()
            is_terminal = fork_only or not remaining_after
            commit = _write(chunk, basis, remaining_after, is_terminal=is_terminal)
            if is_terminal:
                commit = run_coroutine_until_complete(commit)
            if not await commit:
                _stop_compaction(ConversationChangedError(), persisted_session.session_id, scope, compacted_run_count)
                break
            if is_terminal:
                break
    except (Exception, asyncio.CancelledError):
        if remaining and last_chunk is not None and not fork_only:
            await _report_failed_prefix(
                partial(report, last_chunk, len(runs) - len(remaining), failed=True),
                session_id=persisted_session.session_id,
            )
        raise
    if remaining and last_chunk is not None and not fork_only:
        await run_coroutine_until_complete(report(last_chunk, len(runs) - len(remaining)))


async def _report_failed_prefix(report: Callable[[], Coroutine[Any, Any, None]], *, session_id: str) -> None:
    async def report_safely() -> None:
        try:
            await report()
        except (Exception, asyncio.CancelledError):
            # Observer failures must not replace the error from the rewrite.
            logger.exception("Could not report committed compaction prefix", session_id=session_id)

    # Cancellation of the owning task still propagates after the observer finishes.
    await run_coroutine_until_complete(report_safely())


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


async def compact_running_turn(  # noqa: C901, PLR0915 - prefix and final fold share their lifecycle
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
    on_commit: Callable[[], None],
    rewritten_request_tokens: Callable[[str], int],
    complete: Callable[[CompactionOutcome], Awaitable[CompactionOutcome]],
    fork: SummaryFork | None = None,
    hook_mode: CompactionMode = "auto",
    prefix_request_tokens: Callable[[], int] | None = None,
    prefix_excluded_run_ids: frozenset[str] = frozenset(),
    progress: Callable[[CompactionLifecycleProgress], Awaitable[None]] | None = None,
) -> CompactionOutcome:
    """Persist replayable historical prefixes, then commit all running-turn effects in one fold.

    ``prefix_request_tokens`` is supplied only when the live request replays the exact historical basis and has no
    compaction focus. It sizes a replay of the stored prefix without rewriting the live request.
    ``prefix_excluded_run_ids`` identifies historical runs that must stay replayable until the final fold.
    """
    scope = owner_scope(session)
    original_runs = basis.runs
    runs_before = len(original_runs) + 1
    after_tokens: int | None = None
    last_prefix: SummaryChunk | None = None
    prefix_tokens: int | None = None
    workspace_root: Path | _UnsetWorkspaceRoot | None = _UNSET_WORKSPACE_ROOT
    hooks_registered = compaction_hooks_registered()

    def validate_final_summary(summary: str) -> None:
        nonlocal after_tokens
        after_tokens = rewritten_request_tokens(summary)

    def outcome(summary: str, summary_model: str, tokens: int, remaining: int, compacted: int) -> CompactionOutcome:
        return CompactionOutcome(
            mode="auto",
            session_id=session.session_id,
            scope=scope.key,
            summary=summary,
            summary_model=summary_model,
            before_tokens=before_tokens,
            after_tokens=tokens,
            window_tokens=replay_window_tokens or 0,
            threshold_tokens=threshold_tokens or 0,
            runs_before=runs_before,
            runs_after=remaining,
            compacted_run_count=compacted,
            compacted_at=iso_utc_now(),
            history_budget_tokens=available_history_budget,
        )

    async def publish_prefix(chunk: SummaryChunk) -> None:
        nonlocal basis, last_prefix, prefix_tokens, workspace_root
        if prefix_request_tokens is None or not chunk.included_runs:
            return
        count = len(chunk.included_runs)
        if tuple(chunk.included_runs) != basis.runs[:count]:
            return
        if any(run.run_id in prefix_excluded_run_ids for run in chunk.included_runs):
            return
        try:
            await check_summary_budget(chunk.summary, max_summary_tokens, model)
        except SummaryBudgetExceededError:
            # It can still seed the next chunk, but must not be made visible on its own.
            return
        summarizer.check_request_allowed()
        workspace_root = await emit_compaction_hook(
            event_name=EVENT_COMPACTION_BEFORE,
            scope=scope,
            transcript=_compaction_transcript(chunk.included_runs) if hooks_registered else (),
            session_id=session.session_id,
            token_count_before=before_tokens,
            kind="mid_turn",
            mode=hook_mode,
            workspace_root=workspace_root,
        )
        summarizer.check_request_allowed()
        row_id, cancelled = await _execute_storage_write(
            storage,
            partial(
                append_compaction_chunk,
                session=session,
                basis=basis.proof,
                included_run_ids=tuple(run.run_id for run in chunk.included_runs),
                summary=chunk.summary,
                fence_run=(fold.run.run_id, fold.run.parent_run_id),
            ),
            session_id=session.session_id,
        )
        if row_id is None:
            raise ConversationChangedError
        remaining = basis.runs[count:]
        summary = replayed_summary_text(chunk.summary)
        # Keep the original run snapshots and order; only the summary row this proof builds on changes.
        proof = replace(basis.proof.subset({run.run_id for run in remaining}), based_on=row_id)
        basis = replace(basis, proof=proof, runs=remaining, summary=summary)
        last_prefix, prefix_tokens = chunk, None
        try:
            if progress is not None:
                await run_coroutine_until_complete(report_progress(chunk, runs_remaining=len(remaining) + 1))
        finally:
            if cancelled is not None:
                raise cancelled
        if remaining:
            reread = await run_blocking_until_complete(
                partial(read_chunk_basis, storage, session, remaining, previous_summary=summary),
            )
            if reread != proof:
                raise ConversationChangedError

    async def measure_prefix() -> int:
        nonlocal prefix_tokens
        if prefix_tokens is None:
            assert prefix_request_tokens is not None
            prefix_tokens = await asyncio.to_thread(prefix_request_tokens)
        return prefix_tokens

    async def report_progress(chunk: SummaryChunk, *, runs_remaining: int) -> None:
        assert progress is not None
        try:
            tokens = await measure_prefix()
        except Exception:
            logger.exception("Could not size committed compaction prefix", session_id=session.session_id)
            return
        await progress(
            CompactionLifecycleProgress(
                mode="auto",
                session_id=session.session_id,
                scope=scope.key,
                summary_model=chunk.model_name,
                before_tokens=before_tokens,
                after_tokens=tokens,
                history_budget_tokens=available_history_budget,
                runs_before=runs_before,
                compacted_run_count=runs_before - runs_remaining,
                runs_remaining=runs_remaining,
                threshold_tokens=threshold_tokens,
            ),
        )

    async def report_prefix(chunk: SummaryChunk) -> None:
        if not compaction_hooks_registered(EVENT_COMPACTION_AFTER):
            return
        tokens = await measure_prefix()
        # A cut can delete the prefix before a later chunk fails; do not disclose the cached content afterward.
        if await run_blocking_until_complete(partial(latest_summary_row_id, storage, session)) != basis.proof.based_on:
            return
        remaining = len(basis.runs) + 1
        compacted = runs_before - remaining
        await _report_committed(
            outcome(chunk.summary, chunk.model_name, tokens, remaining, compacted),
            scope=scope,
            transcript=_compaction_transcript(original_runs[:compacted]),
            hook_run_count=compacted,
            kind="mid_turn",
            hook_mode=hook_mode,
            workspace_root=workspace_root,
        )

    def finish_fold() -> None:
        nonlocal last_prefix
        last_prefix = None  # A committed final fold, even if reporting it is cancelled, supersedes the prefix.
        on_commit()

    try:
        summary, summary_model = await summarize_runs(
            summarizer,
            basis.summary,
            [*basis.runs, *snapshots],
            fork=fork,
            max_summary_tokens=max_summary_tokens,
            model=model,
            enforce_xml_budget=True,
            validate_final_summary=validate_final_summary,
            on_intermediate_chunk=publish_prefix if prefix_request_tokens is not None else None,
        )
        assert after_tokens is not None
        folded_run = RunRecord(
            run_id="",
            user_id=fold.run.user_id,
            messages=list(fold.messages),
            metadata=fold.run.metadata,
        )
        transcript = _compaction_transcript([*basis.runs, folded_run]) if hooks_registered else ()
        prefix_transcript = (
            _compaction_transcript(original_runs[: len(original_runs) - len(basis.runs)])
            if last_prefix is not None and hooks_registered
            else ()
        )
        return await commit_compaction(
            outcome(summary, summary_model, after_tokens, 1, runs_before),
            scope=scope,
            kind="mid_turn",
            transcript=(*prefix_transcript, *transcript),
            before_transcript=transcript,
            storage=storage,
            write=partial(append_fold, session=session, basis=basis, summary=summary, fold=fold),
            on_commit=finish_fold,
            before_commit=summarizer.check_request_allowed,
            hook_mode=hook_mode,
            hook_run_count=runs_before,
            complete=complete,
        )
    except (Exception, asyncio.CancelledError):
        if last_prefix is not None:
            await _report_failed_prefix(partial(report_prefix, last_prefix), session_id=session.session_id)
        raise


async def _report_committed(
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
    "CompactionKind",
    "ConversationChangedError",
    "commit_compaction",
    "compact_running_turn",
    "compact_scope_history",
    "compaction_hooks_registered",
    "emit_compaction_hook",
    "iso_utc_now",
    "projected_messages_transcript",
    "scope_usage_recorder",
]
