"""On-demand native compaction of a durable conversation prefix and its guarded checkpoint write."""

from __future__ import annotations

import asyncio
from dataclasses import replace
from functools import partial
from typing import TYPE_CHECKING, Any

from mindroom.history.compaction import (
    ConversationChangedError,
    compaction_hooks_registered,
    compaction_transcript,
    emit_compaction_hook,
    iso_utc_now,
    scope_usage_recorder,
)
from mindroom.history.replay import current_summary_text
from mindroom.history.storage import persist_native_after_checkpoint, read_chunk_basis
from mindroom.history.summary_call import request_native_compaction
from mindroom.history.summary_fork import compaction_fork_request, pin_warm_dispatch
from mindroom.history.summary_message import is_scope_summary
from mindroom.history.types import CompactionOutcome, owner_scope
from mindroom.hooks import EVENT_COMPACTION_AFTER, EVENT_COMPACTION_BEFORE
from mindroom.llm.errors import ProviderError, WarmCacheUnavailableError
from mindroom.llm.runs import RunStatus
from mindroom.logging_config import get_logger
from mindroom.native_compaction import (
    AFTER_CHECKPOINT_KEY,
    after_checkpoint_items,
    checkpoint_items,
    native_replay,
    request_replay_basis,
)
from mindroom.session_storage.lanes import run_session_storage_operation

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from mindroom.history.compaction import CompactionCommitGuard, CompactionKind
    from mindroom.history.session_context import ScopeSessionContext
    from mindroom.history.storage import ChunkBasis
    from mindroom.history.summary_call import SummaryUsageRecorder
    from mindroom.history.summary_fork import SummaryFork
    from mindroom.history.types import ResolvedHistoryExecutionPlan
    from mindroom.llm.provider import ModelProvider, ModelRequest
    from mindroom.llm.runs import AnyRunRecord
    from mindroom.session_storage.store import ConversationStore
    from mindroom.session_storage.types import ConversationSession

logger = get_logger(__name__)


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


async def compact_native_scope(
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
) -> CompactionOutcome | None:
    """Compact only the persisted prefix, never an incoming prompt; an idle call must stay pinned and warm."""
    session, storage = context.session, context.storage
    native = fork.request.native_compaction
    if session is None or native is None or any(run.status is RunStatus.paused for run in session.runs):
        return None
    answer = runs[-1].messages[-1] if runs and runs[-1].messages else None
    if (
        answer is None
        or answer.role != "assistant"
        or answer.from_history
        or not answer.id
        or after_checkpoint_items(answer, native.route)
        or not fork.request.messages
        or fork.request.messages[-1].id != answer.id
    ):
        return None
    previous = current_summary_text(session)
    covered = fork.native_basis or request_replay_basis(previous, runs, native.route, require_known_basis=True)
    if not covered or (warm_clock is None and native.basis != covered):
        return None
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
    request = compaction_fork_request(replace(fork.request, compact_on_demand=True), warm_only=warm_clock is not None)
    sent = request if warm_clock is None else pin_warm_dispatch(fork, request, warm_clock)[0]
    if sent is None:
        return None
    model = fork.sizer.model
    if before_request is not None:
        before_request()
    try:
        result = await request_native_compaction(
            model=model,
            request=sent,
            timeout_seconds=plan.compaction_timeout_seconds,
            on_usage=on_usage if on_usage is not None else scope_usage_recorder(storage, session.session_id),
        )
    except (ProviderError, TimeoutError, WarmCacheUnavailableError):
        logger.warning("Native compaction request failed", session_id=session.session_id, exc_info=True)
        result = None
    if result is None:
        return None
    item, usage = result
    checkpoint = {"route": native.route, "basis": covered, "items": [item]}
    updated = replace(answer, provider_data={**(answer.provider_data or {}), AFTER_CHECKPOINT_KEY: checkpoint})
    after_tokens = await asyncio.to_thread(
        model.request_tokens,
        replace(fork.request, messages=(*fork.request.messages[:-1], updated)),
    )
    scope = owner_scope(session)
    kind: CompactionKind = "idle" if warm_clock is not None else "native"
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
    )
    await commit_native_checkpoint(
        storage=storage,
        session=session,
        basis=basis,
        tail=tail,
        runs=runs,
        checkpoint=checkpoint,
        outcome=outcome,
        kind=kind,
        guard_commit=guard_commit,
    )
    if kind == "native":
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


async def commit_native_checkpoint(
    *,
    storage: ConversationStore,
    session: ConversationSession,
    basis: ChunkBasis,
    tail: AnyRunRecord,
    runs: Sequence[AnyRunRecord],
    checkpoint: dict[str, Any],
    outcome: CompactionOutcome,
    kind: CompactionKind,
    guard_commit: CompactionCommitGuard | None,
) -> None:
    """Run the usual compaction observers around the guarded single-row commit."""
    scope = owner_scope(session)
    transcript = compaction_transcript(runs) if compaction_hooks_registered() else ()
    workspace = await emit_compaction_hook(
        event_name=EVENT_COMPACTION_BEFORE,
        scope=scope,
        transcript=transcript,
        session_id=session.session_id,
        token_count_before=outcome.before_tokens,
        kind=kind,
        mode="auto",
    )

    async def append() -> bool:
        return await run_session_storage_operation(
            lambda: storage,
            partial(
                persist_native_after_checkpoint,
                session=session,
                basis=basis,
                tail=tail,
                runs=runs,
                checkpoint=checkpoint,
            ),
        )

    try:
        if not await (append() if guard_commit is None else guard_commit(append)):
            raise ConversationChangedError  # noqa: TRY301 - reload on either the guard or the append rejecting
    except ConversationChangedError:
        await run_session_storage_operation(lambda: storage, lambda opened: opened.reload_log(session))
        raise
    await emit_compaction_hook(
        event_name=EVENT_COMPACTION_AFTER,
        scope=scope,
        transcript=transcript,
        session_id=session.session_id,
        token_count_before=outcome.before_tokens,
        token_count_after=outcome.after_tokens,
        compaction_summary=outcome.summary or None,
        kind=kind,
        mode="auto",
        summary_model=outcome.summary_model,
        compacted_at=outcome.compacted_at,
        compacted_run_count=None,
        workspace_root=workspace,
    )
