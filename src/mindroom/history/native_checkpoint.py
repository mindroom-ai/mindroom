"""On-demand native compaction of a durable conversation prefix and its guarded checkpoint write."""

from __future__ import annotations

import asyncio
from dataclasses import replace
from typing import TYPE_CHECKING

from mindroom.background_tasks import run_coroutine_until_complete
from mindroom.history.compaction import (
    ConversationChangedError,
    compaction_hooks_registered,
    emit_compaction_hook,
    iso_utc_now,
    report_committed,
    scope_usage_recorder,
)
from mindroom.history.native_compaction_hook import native_transcript
from mindroom.history.replay import current_summary_text, scope_visible_runs
from mindroom.history.storage import latest_summary_row_id, persist_native_after_checkpoint, read_chunk_basis
from mindroom.history.summary_call import CompactionSummaryIncompleteError, request_native_compaction
from mindroom.history.summary_fork import SummaryFork, compaction_fork_request, pin_warm_dispatch
from mindroom.history.summary_message import is_scope_summary
from mindroom.history.tool_pruning import tier1_min_headroom
from mindroom.history.types import CompactionOutcome, NativeCompactionAnchor, owner_scope
from mindroom.hooks import EVENT_COMPACTION_BEFORE
from mindroom.llm.errors import ProviderError, WarmCacheUnavailableError
from mindroom.llm.runs import RunStatus
from mindroom.logging_config import get_logger
from mindroom.native_compaction import (
    AFTER_CHECKPOINT_KEY,
    after_checkpoint_items,
    after_checkpoint_state,
    checkpoint_items,
    native_replay,
    request_replay_basis,
)
from mindroom.session_storage.lanes import run_session_storage_operation

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Sequence

    from mindroom.history.compaction import CompactionCommitGuard, CompactionKind
    from mindroom.history.request_size import RequestFrame, RequestSizer
    from mindroom.history.session_context import ScopeSessionContext
    from mindroom.history.summary_call import SummaryUsageRecorder
    from mindroom.history.types import CompactionLifecycleProgress, PendingIdleCompaction, ResolvedHistoryExecutionPlan
    from mindroom.hooks import TranscriptLine
    from mindroom.llm.messages import Message
    from mindroom.llm.provider import ModelProvider, ModelRequest
    from mindroom.llm.runs import AnyRunRecord
    from mindroom.session_storage.store import ConversationStore
    from mindroom.session_storage.types import ConversationSession

logger = get_logger(__name__)


def pending_idle_compaction_is_current(
    storage: ConversationStore,
    session: ConversationSession,
    pending: PendingIdleCompaction,
) -> bool:
    """Check whether the stored history still ends at this idle compaction's boundary."""
    if latest_summary_row_id(storage, session) != pending.summary_row_id:
        return False
    if pending.checkpoint_message_id is None:
        return session.summary is not None

    # A hook may have changed the log since the append. Check the store, not the committing snapshot.
    latest = storage.load_session(session.session_id)
    if latest is None:
        return False
    message = next(
        (
            message
            for run in reversed(scope_visible_runs(latest))
            for message in reversed(run.messages)
            if AFTER_CHECKPOINT_KEY in (message.provider_data or {})
        ),
        None,
    )
    return (
        message is not None
        and message.id == pending.checkpoint_message_id
        and bool(after_checkpoint_items(message, pending.checkpoint_route))
    )


def native_prefix_overhead(model: ModelProvider, request: ModelRequest) -> tuple[int, int]:
    """Size just the static prompt, then that prompt with the active checkpoint or saved summary."""
    static = tuple(message for message in request.messages if message.role == "system")
    static_tokens = model.request_tokens(replace(request, messages=static))
    assert request.native_compaction is not None
    route = request.native_compaction.route
    replay = native_replay(
        request.messages,
        route,
        reset_scope=model.capabilities.replay_reset_scope,
        stripped=request.strip_encrypted_replay,
    )
    # Resets keep canonical history; only include the boundary when replay actually dropped the prefix.
    tail = (
        (request.messages[replay.boundary],)
        if 0 <= replay.boundary < len(request.messages) and checkpoint_items(request.messages[replay.boundary], route)
        else tuple(message for message in request.messages if is_scope_summary(message))
    )
    return static_tokens, model.request_tokens(replace(request, messages=(*static, *tail))) if tail else static_tokens


def client_compaction_due(model: ModelProvider, request: ModelRequest, tokens: int, trigger: int | None) -> bool:
    """Decide whether an on-demand route should try to compact before replying."""
    return (
        model.capabilities.native_compaction_client_triggered
        and request.native_compaction is not None
        and trigger is not None
        and tokens > trigger
    )


def frame_static_tokens(model: ModelProvider, frame: RequestFrame) -> tuple[int, int]:
    """Size the reply's fixed input, and for client compaction size it without the incoming turn."""
    reply = model.request_tokens(frame.request())
    if not model.capabilities.native_compaction_client_triggered:
        return reply, reply
    prefix = replace(frame.template, messages=tuple(frame.system_messages))
    return reply, model.request_tokens(prefix)


def _native_anchor(
    session: ConversationSession,
    request: ModelRequest,
    runs: Sequence[AnyRunRecord],
    *,
    warm_basis: str | None = None,
) -> tuple[Message, str] | None:
    """Return the final assistant anchor and strict coverage proof, or decline without a provider call."""
    native = request.native_compaction
    if native is None or any(run.status is RunStatus.paused for run in session.runs):
        return None
    answer = runs[-1].messages[-1] if runs and runs[-1].messages else None
    if (
        answer is None
        or answer.role != "assistant"
        or answer.from_history
        or not answer.id
        or after_checkpoint_items(answer, native.route)
        or not request.messages
        or request.messages[-1].id != answer.id
    ):
        return None
    covered = warm_basis or request_replay_basis(
        current_summary_text(session),
        runs,
        native.route,
        require_known_basis=True,
    )
    return (answer, covered) if covered and (warm_basis or native.basis == covered) else None


type _Complete = Callable[[CompactionOutcome], Awaitable[CompactionOutcome]]
type _Progress = Callable[[CompactionLifecycleProgress], Awaitable[None]]
type _NativeReplyAttempt = tuple[int, Callable[[_Progress | None, _Complete | None], Awaitable[CompactionOutcome]]]


async def prepare_native_before_reply(
    context: ScopeSessionContext,
    sizer: RequestSizer,
    frame: RequestFrame,
    plan: ResolvedHistoryExecutionPlan,
    runs: Sequence[AnyRunRecord],
    request: ModelRequest,
) -> _NativeReplyAttempt | None:
    """Preflight the persisted prefix before the caller starts any foreground compaction notices."""
    trigger, fit_limit, session = plan.trigger_tokens, plan.fit_limit_tokens, context.session
    if session is None or trigger is None or fit_limit is None:
        return None
    turn_count = len(frame.turn.in_request_order())
    prefix = replace(request, messages=request.messages[: len(request.messages) - turn_count])
    if _native_anchor(session, prefix, runs) is None:
        return None
    prefix_size, (_, overhead) = await asyncio.to_thread(
        lambda: (sizer.size(prefix).tokens, native_prefix_overhead(sizer.model, prefix)),
    )
    if prefix_size > fit_limit or prefix_size - overhead < tier1_min_headroom(trigger):
        return None
    fork = SummaryFork(sizer, prefix, plan.replay_window_tokens or 0, plan.reserve_tokens, mid_turn=False)

    async def run(_progress: _Progress | None, complete: _Complete | None) -> CompactionOutcome:
        outcome = await compact_native_scope(
            context,
            plan,
            fork,
            runs,
            before_tokens=prefix_size,
            threshold_tokens=trigger,
            complete=complete,
        )
        if outcome is None:
            raise ConversationChangedError
        return outcome

    return prefix_size, run


async def compact_native_scope(  # noqa: C901, PLR0915 - keep the provider call and guarded commit boundaries together
    context: ScopeSessionContext,
    plan: ResolvedHistoryExecutionPlan,
    fork: SummaryFork,
    runs: Sequence[AnyRunRecord],
    *,
    before_tokens: int,
    threshold_tokens: int,
    warm_clock: Callable[[], float] | None = None,
    guard_commit: CompactionCommitGuard | None = None,
    before_request: Callable[[], None] | None = None,
    on_usage: SummaryUsageRecorder | None = None,
    complete: _Complete | None = None,
    max_after_tokens: int | None = None,
) -> CompactionOutcome | None:
    """Compact only the persisted prefix, never an incoming prompt; an idle call must stay pinned and warm."""
    session, storage = context.session, context.storage
    if session is None or (anchor := _native_anchor(session, fork.request, runs, warm_basis=fork.native_basis)) is None:
        return None
    native = fork.request.native_compaction
    assert native is not None
    answer, covered = anchor
    previous = current_summary_text(session)
    tail = next(run for run in reversed(session.runs) if run.parent_run_id is None)
    basis = await asyncio.to_thread(
        read_chunk_basis,
        storage,
        session,
        [run.run_id for run in runs],
        previous_summary=previous,
        require_unmodified_tail=True,
    )
    if basis is None:
        await run_session_storage_operation(lambda: storage, lambda opened: opened.reload_log(session))
        raise ConversationChangedError
    idle = warm_clock is not None
    request = compaction_fork_request(replace(fork.request, compact_on_demand=True), warm_only=idle)
    sent = request if warm_clock is None else pin_warm_dispatch(fork, request, warm_clock)[0]
    if sent is None:
        return None
    model = fork.sizer.model
    if before_request is not None:
        before_request()
    try:
        item, usage = await request_native_compaction(
            model=model,
            request=sent,
            timeout_seconds=plan.compaction_timeout_seconds,
            on_usage=on_usage if on_usage is not None else scope_usage_recorder(storage, session.session_id),
        )
    except (ProviderError, TimeoutError, WarmCacheUnavailableError, CompactionSummaryIncompleteError) as error:
        if not idle:
            raise
        logger.debug("Idle native checkpoint unavailable", error_type=type(error).__name__)
        return None
    checkpoint = after_checkpoint_state(native.route, covered, [item])
    updated = replace(answer, provider_data={**(answer.provider_data or {}), AFTER_CHECKPOINT_KEY: checkpoint})
    after_tokens = await asyncio.to_thread(
        model.request_tokens,
        replace(fork.request, messages=(*fork.request.messages[:-1], updated)),
    )
    if max_after_tokens is not None and after_tokens > max_after_tokens:
        return None
    scope = owner_scope(session)
    kind: CompactionKind = "idle" if idle else "native"
    outcome = CompactionOutcome(
        mode="auto",
        session_id=session.session_id,
        scope=scope.key,
        summary=item.get("content", ""),
        summary_model=plan.active_model_name,
        before_tokens=before_tokens,
        after_tokens=after_tokens,
        window_tokens=plan.replay_window_tokens or 0,
        threshold_tokens=threshold_tokens,
        runs_before=len(runs),
        runs_after=len(runs),
        compacted_run_count=len(runs),
        compacted_at=iso_utc_now(),
        history_budget_tokens=plan.limit_tokens if plan.limit_tokens is not None and plan.limit_tokens > 0 else None,
        native_checkpoint_anchor=NativeCompactionAnchor(answer.id, native.route, basis.based_on),
    )
    transcript: tuple[TranscriptLine, ...] = ()
    if compaction_hooks_registered():
        transcript = native_transcript(
            fork.request,
            tail,
            native.route,
            reset_scope=model.capabilities.replay_reset_scope,
            session_runs=runs,
        )
    workspace = await emit_compaction_hook(
        event_name=EVENT_COMPACTION_BEFORE,
        scope=scope,
        transcript=transcript,
        session_id=session.session_id,
        token_count_before=outcome.before_tokens,
        kind=kind,
        mode="auto",
    )

    committed = False

    def persist(opened: ConversationStore) -> bool:
        nonlocal committed
        committed = persist_native_after_checkpoint(
            opened,
            session=session,
            basis=basis,
            tail=tail,
            runs=runs,
            checkpoint=checkpoint,
        )
        return committed

    async def append() -> bool:
        return await run_session_storage_operation(lambda: storage, persist)

    async def report() -> CompactionOutcome:
        return await run_coroutine_until_complete(
            report_committed(
                outcome,
                scope=scope,
                transcript=transcript,
                kind=kind,
                workspace_root=workspace,
                hook_run_count=None,
                complete=complete,
            ),
        )

    async def commit_and_report() -> CompactionOutcome:
        try:
            if not await (append() if guard_commit is None else guard_commit(append)):
                raise ConversationChangedError  # noqa: TRY301 - reload on either the guard or the append rejecting
        except ConversationChangedError:
            await run_session_storage_operation(lambda: storage, lambda opened: opened.reload_log(session))
            raise
        except asyncio.CancelledError:
            # The storage lane can commit before re-raising cancellation; the guard has released its lock now.
            if committed:
                await report()
            raise
        return await report()

    commit = commit_and_report()
    outcome = await (run_coroutine_until_complete(commit) if guard_commit is None else commit)
    if not idle:
        logger.info(
            "Compaction completed",
            session_id=session.session_id,
            scope=scope.key,
            kind=kind,
            mode="native",
            before_tokens=before_tokens,
            after_tokens=after_tokens,
            cache_read_tokens=usage.tokens.cache_read_tokens,
        )
    return outcome
