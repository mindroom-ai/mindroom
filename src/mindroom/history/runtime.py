"""Runtime integration for history text compaction."""

from __future__ import annotations

import asyncio
import time
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, replace
from functools import partial
from typing import TYPE_CHECKING

from mindroom.background_tasks import run_blocking_until_complete
from mindroom.failure_text import failure_text
from mindroom.history.compaction import (
    ConversationChangedError,
    compact_scope_history,
    scope_usage_recorder,
)
from mindroom.history.native import (
    configure_native_history,
    latest_native_settings,
    native_history_route,
    warm_native_basis,
    with_native_history,
)
from mindroom.history.native_checkpoint import (
    client_compaction_due,
    frame_static_tokens,
    pending_idle_compaction_is_current,
    prepare_native_before_reply,
)
from mindroom.history.policy import (
    classify_compaction_decision,
    describe_compaction_unavailability,
)
from mindroom.history.replay import (
    configured_replay_plan,
    estimate_prompt_visible_history_tokens,
    estimate_summary_tokens,
    has_effective_persisted_replay,
    log_replay_plan,
    plan_replay_that_fits,
    prompt_visible_history,
    scope_visible_runs,
)
from mindroom.history.request_size import RequestSize, request_sizer
from mindroom.history.storage import (
    read_scope_state,
    set_force_compaction,
    set_pending_idle_compaction,
    update_pruned_tool_outputs,
)
from mindroom.history.summarizer import load_summarizer
from mindroom.history.summary_call import CompactionDeadline, is_summary_timeout
from mindroom.history.summary_fork import build_scope_fork
from mindroom.history.tool_pruning import (
    PRUNED_TOOL_OUTPUT_VERSION,
    can_prune_tool_outputs,
    live_tool_output_ids,
    log_tool_output_pruning,
    select_cold_turn_prune_ids,
    select_pre_reply_tier1_prune_ids,
    tier1_pruning_avoids_compaction,
)
from mindroom.history.types import (
    CompactionDecision,
    CompactionLifecycleFailure,
    CompactionLifecycleProgress,
    CompactionLifecycleStart,
    CompactionLifecycleStatus,
    CompactionMode,
    CompactionReplyOutcome,
    HistoryPreparationInputs,
    HistoryScope,
    HistoryScopeState,
    PreparedHistoryState,
    ResolvedHistoryExecutionPlan,
    owner_scope,
)
from mindroom.history.warm_frames import lookup_fork_frame, remember_fork_frame, warm_frame_key
from mindroom.llm.prompt_cache import PromptCacheState, PromptCacheStatus
from mindroom.logging_config import get_logger
from mindroom.redaction import redact_sensitive_text
from mindroom.run_metadata_keys import AI_RUN_METADATA_KEY
from mindroom.session_storage.lanes import run_session_storage_operation
from mindroom.timing import timed

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Iterator, Sequence

    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.history.request_size import RequestFrame, RequestSizer
    from mindroom.history.session_context import ScopeSessionContext
    from mindroom.history.summary_fork import SummaryFork
    from mindroom.history.types import CompactionLifecycle, CompactionOutcome, NativeHistory, PendingIdleCompaction
    from mindroom.llm.messages import Message
    from mindroom.llm.provider import ModelIdentity, ModelProvider, ModelRequest
    from mindroom.llm.runs import AnyRunRecord
    from mindroom.session_storage.store import ConversationStore
    from mindroom.session_storage.types import ConversationSession
    from mindroom.timing import DispatchPipelineTiming

__all__ = [
    "PreparedScopeHistory",
    "compact_scope_now",
    "compaction_failure_reason",
    "finalize_history_preparation",
    "history_budget_for_runs",
    "note_prepared_history_timing",
    "prepare_scope_history",
    "run_scope_compaction_with_lifecycle",
    "scope_fork_from_warm_frame",
    "suppress_missing_window_compaction_warning",
    "try_tier1_prune",
]

logger = get_logger(__name__)
_QUIET_MISSING_WINDOW_MODELS: ContextVar[frozenset[str]] = ContextVar("quiet_missing_window", default=frozenset())


@contextmanager
def suppress_missing_window_compaction_warning(model_name: str) -> Iterator[None]:
    """Silence the implicit missing-window warning for this model without changing compaction policy."""
    token = _QUIET_MISSING_WINDOW_MODELS.set(_QUIET_MISSING_WINDOW_MODELS.get() | {model_name})
    try:
        yield
    finally:
        _QUIET_MISSING_WINDOW_MODELS.reset(token)


def _remember_scope_frame(
    scope_context: ScopeSessionContext | None,
    frame: RequestFrame,
    native_history: NativeHistory | None,
) -> None:
    if scope_context is None:
        return
    session_id = scope_context.session.session_id if scope_context.session is not None else scope_context.session_id
    remember_fork_frame(
        warm_frame_key(scope_context.storage.identity_key, scope_context.scope, session_id),
        with_native_history(frame.template, native_history),
        frame.system_messages,
    )


async def _build_scope_fork(
    sizer: RequestSizer,
    template: ModelRequest,
    system_messages: Sequence[Message],
    plan: ResolvedHistoryExecutionPlan,
    session: ConversationSession,
    runs: Sequence[AnyRunRecord],
    *,
    fork_only: bool = False,
    native_basis: str | None = None,
) -> SummaryFork | None:
    if not runs or plan.compaction_context_window is None:
        return None
    if native_basis is None and (template.native_compaction is not None or latest_native_settings(runs) is not None):
        logger.info(
            "Compaction fork skipped",
            session_id=session.session_id,
            scope=owner_scope(session).key,
            model_name=plan.active_model_name if fork_only else plan.compaction_model_name,
            mid_turn=False,
            compaction_strategy="skipped" if fork_only else "xml",
            fork_skip_reason="native_compaction_active",
        )
        return None
    return await asyncio.to_thread(
        build_scope_fork,
        sizer=sizer,
        template=template,
        system_messages=system_messages,
        context_window=plan.compaction_context_window,
        reserve_tokens=plan.reserve_tokens,
        scope=owner_scope(session),
        summary=session.summary,
        runs=runs,
        pruned_tool_outputs=read_scope_state(session).pruned_tool_output_map(),
        native_basis=native_basis,
    )


def _elapsed_ms(start: float) -> int:
    """Return elapsed monotonic milliseconds."""
    return int((time.monotonic() - start) * 1000)


def note_prepared_history_timing(
    pipeline_timing: DispatchPipelineTiming | None,
    prepared_history: PreparedHistoryState,
) -> None:
    """Attach reply-level history metadata to the dispatch timing summary."""
    if pipeline_timing is None:
        return
    decision = prepared_history.compaction_decision
    pipeline_timing.note(
        compaction_decision=decision.mode,
        compaction_reply_outcome=prepared_history.compaction_reply_outcome,
        compaction_reason=decision.reason,
        compaction_request_tokens=decision.request_tokens,
        compaction_trigger_tokens=decision.trigger_tokens,
        compaction_limit_tokens=decision.limit_tokens,
        prepared_context_tokens=prepared_history.prepared_context_tokens,
        fitted_replay_tokens=(
            prepared_history.replay_plan.estimated_tokens if prepared_history.replay_plan is not None else None
        ),
    )


@dataclass(frozen=True)
class _ScopeCompactionLifecycleResult:
    """The compaction outcome and reply-level status returned by ``run_scope_compaction_with_lifecycle``."""

    outcome: CompactionOutcome | None
    reply_outcome: CompactionReplyOutcome
    failure_reason: str | None = None


@dataclass(frozen=True)
class PreparedScopeHistory:
    """Durable history preparation result before final replay planning; ``session`` names its scope."""

    session: ConversationSession | None
    resolved_inputs: HistoryPreparationInputs
    compaction_decision: CompactionDecision
    # The native settings the run's requests carry, when the provider route manages history of its own.
    native_history: NativeHistory | None
    # The model the run's requests go to, whose route sizes the final replay plan.
    model: ModelProvider
    # The size of the provisional first request without its summary and history.
    static_tokens: int
    compaction_reply_outcome: CompactionReplyOutcome = "none"
    # The size of the provisional first request, when no compaction rewrote the history it holds.
    request_size: RequestSize | None = None
    pruned_tool_output_version: int = PRUNED_TOOL_OUTPUT_VERSION
    max_persisted_messages: int | None = None


async def _sized_without_held_updates(
    sizer: RequestSizer,
    request: ModelRequest,
    size: RequestSize,
    decide: Callable[..., CompactionDecision],
    limit: int | None,
) -> tuple[RequestSize, CompactionDecision]:
    """Return the size and compaction decision of ``request``, which ``sizer`` sized as ``size``.

    Updates of a held prompt alone must not fold or trim a history the current prompt fits with within ``limit``:
    then the conversation's hold starts over. Compare using the same baseline so discarding the hold does not
    throw out a provider's evidence that the history itself needs compaction.
    """
    decision = decide(request_tokens=size.tokens)

    def loses_history(tokens: int, decided: CompactionDecision) -> bool:
        return decided.mode == "required" or (limit is not None and tokens > limit)

    if not loses_history(size.tokens, decision) or request.prompt_hold is None or request.prompt_hold_pin is not None:
        return size, decision
    fresh = replace(request, prompt_hold=None)
    added = await asyncio.to_thread(lambda: sizer.model.request_tokens(request) - sizer.model.request_tokens(fresh))
    fresh_size = RequestSize(
        size.tokens - added,
        reported=size.reported,
        cache=PromptCacheState(status=PromptCacheStatus.UNKNOWN, reason="prefix_mismatch", policy=size.cache.policy),
    )
    fresh_decision = decide(request_tokens=fresh_size.tokens)
    if loses_history(fresh_size.tokens, fresh_decision):
        return size, decision
    try:
        request.prompt_hold.unlink(missing_ok=True)
    except OSError:
        return size, decision
    return fresh_size, fresh_decision


async def try_tier1_prune(
    *,
    sizer: RequestSizer,
    storage: ConversationStore,
    session: ConversationSession,
    visible_runs: Sequence[AnyRunRecord],
    add_ids: tuple[str, ...],
    trial_request: ModelRequest,
    before: RequestSize,
    sizing_basis: tuple[ModelRequest, RequestSize],
    target_tokens: int,
    limit_tokens: int | None,
    pruned_tool_output_version: int,
    avoided_log_message: str,
    storage_error_message: str,
    accept: Callable[[RequestSize], bool] | None = None,
    run_id: str | None = None,
) -> RequestSize | None:
    """Trial a tier-1 tool-output projection against ``sizing_basis``, persist accepted marks, and return its size.

    The trial always disables provider-native compaction on ``trial_request`` because sticky placeholders rewrite
    earlier turns. Storage failures are non-fatal and decline pruning so the caller can fall back to compaction.
    """
    pruned_request = replace(trial_request, native_compaction=None)
    base_request, base_size = sizing_basis
    trial = await asyncio.to_thread(sizer.size_after_pruning, base_request, base_size, pruned_request)
    if not tier1_pruning_avoids_compaction(
        before_tokens=before.tokens,
        effective_after_tokens=trial.tokens,
        target_tokens=target_tokens,
        limit_tokens=limit_tokens,
        allows_prefix_mutation=before.cache.allows_prefix_mutation,
    ):
        return None
    if accept is not None and not accept(trial):
        return None
    update = partial(
        update_pruned_tool_outputs,
        session=session,
        add_ids=add_ids,
        live_ids=live_tool_output_ids(visible_runs),
        pruned_tool_output_version=pruned_tool_output_version,
    )
    try:
        await run_session_storage_operation(lambda: storage, update, session_id=session.session_id)
    except Exception:
        log_kwargs: dict[str, object] = {"scope": owner_scope(session).key, "exc_info": True}
        if run_id is not None:
            log_kwargs["run_id"] = run_id
        logger.warning(storage_error_message, **log_kwargs)
        return None
    log_tool_output_pruning(
        avoided_log_message,
        owner_scope(session).key,
        len(add_ids),
        before.tokens,
        trial.tokens,
        before.cache,
    )
    return trial


@dataclass(frozen=True, slots=True)
class _SizedScopeReplay:
    request: ModelRequest
    native_history: NativeHistory | None
    size: RequestSize
    decision: CompactionDecision


async def _size_scope_replay(
    sizer: RequestSizer,
    frame: RequestFrame,
    *,
    scope_context: ScopeSessionContext,
    state: HistoryScopeState,
    visible_runs: Sequence[AnyRunRecord],
    resolved_inputs: HistoryPreparationInputs,
    native_history: NativeHistory | None,
    static_tokens: int,
    allow_tool_output_pruning: bool,
    pruned_tool_output_version: int,
    max_persisted_messages: int | None = None,
    defer_client_compaction: bool = True,
    initial_size: tuple[ModelRequest, RequestSize] | None = None,
) -> _SizedScopeReplay:
    """Size the provisional request, committing only the tool-output projections it will send."""
    session = scope_context.session
    assert session is not None
    execution_plan = resolved_inputs.execution_plan
    project = partial(
        prompt_visible_history,
        session,
        resolved_inputs.history_settings,
        max_messages=max_persisted_messages,
    )
    request = partial(frame.request, summary=session.summary)
    if initial_size is not None:
        probe_request, request_size = initial_size
    else:
        probe_request = request(history=project(), native=native_history)
        # Large provider projections spend seconds in tokenizers that release the GIL.
        request_size = await asyncio.to_thread(sizer.size, probe_request)
    # Both pruning passes measure savings from the same unpruned request and its usage evidence.
    sizing_basis = (probe_request, request_size)
    native_route = native_history_route(native_history)
    can_prune = (
        resolved_inputs.history_settings.replays_whole_history
        and max_persisted_messages is None
        and not state.force_compact_before_next_run
        and can_prune_tool_outputs(sizer.model, probe_request, session.runs, allowed=allow_tool_output_pruning)
    )
    pruned = state.pruned_tool_output_map()

    if (
        can_prune
        and native_route is None
        and request_size.cache.is_cold
        and (ids := select_cold_turn_prune_ids(visible_runs, already_pruned=pruned))
    ):
        pruned = await run_session_storage_operation(
            lambda: scope_context.storage,
            partial(
                update_pruned_tool_outputs,
                session=session,
                add_ids=ids,
                live_ids=live_tool_output_ids(visible_runs),
                pruned_tool_output_version=pruned_tool_output_version,
            ),
            session_id=session.session_id,
        )
        probe_request = request(history=project(), native=native_history)
        base_request, base_size = sizing_basis
        sized = await asyncio.to_thread(sizer.size_after_pruning, base_request, base_size, probe_request)
        log_tool_output_pruning(
            "Cold-turn tool output pruning",
            scope_context.scope.key,
            len(ids),
            request_size.tokens,
            sized.tokens,
            request_size.cache,
        )
        request_size = sized
    summary_tokens = await asyncio.to_thread(estimate_summary_tokens, session, sizer.model)
    decide = partial(
        classify_compaction_decision,
        plan=execution_plan,
        force_compact_before_next_run=state.force_compact_before_next_run,
        summary_request_tokens=static_tokens + summary_tokens,
        allow_native_compaction=native_route is not None,
    )
    if native_route is not None and sizer.model.capabilities.native_compaction_client_triggered:
        trigger = execution_plan.trigger_tokens
        # Native gets first use of the original prefix, even if the reply would exceed the limit.
        if defer_client_compaction or trigger is None or request_size.tokens <= trigger:
            return _SizedScopeReplay(
                probe_request,
                native_history,
                request_size,
                decide(request_tokens=request_size.tokens),
            )
        decide = partial(decide, allow_native_compaction=False)
    request_size, compaction_decision = await _sized_without_held_updates(
        sizer,
        probe_request,
        request_size,
        decide,
        execution_plan.limit_tokens,
    )
    if (
        can_prune
        and compaction_decision.mode == "required"
        and (ids := select_pre_reply_tier1_prune_ids(visible_runs, already_pruned=pruned))
    ):
        trial_map = {**dict.fromkeys(ids, pruned_tool_output_version), **pruned}
        trial_native = native_history.without_native_compaction() if native_history is not None else None
        trial_request = request(history=project(pruned_tool_outputs=trial_map), native=trial_native)
        target = compaction_decision.target_tokens
        assert target is not None  # Automatic required compaction always has a trigger or limit target.
        accepted_decision: CompactionDecision | None = None

        def accept_pre_reply(trial: RequestSize) -> bool:
            nonlocal accepted_decision
            decision = decide(request_tokens=trial.tokens, allow_native_compaction=False)
            if decision.mode == "required":
                return False
            accepted_decision = replace(decision, reason="pruned_tool_outputs")
            return True

        pruned_size = await try_tier1_prune(
            sizer=sizer,
            storage=scope_context.storage,
            session=session,
            visible_runs=visible_runs,
            add_ids=ids,
            trial_request=trial_request,
            before=request_size,
            sizing_basis=sizing_basis,
            target_tokens=target,
            limit_tokens=compaction_decision.limit_tokens,
            pruned_tool_output_version=pruned_tool_output_version,
            avoided_log_message="Tier-1 pre-compaction tool output pruning avoided LLM compaction",
            storage_error_message="Could not persist pre-reply tool output pruning",
            accept=accept_pre_reply,
        )
        if pruned_size is not None:
            assert accepted_decision is not None
            return _SizedScopeReplay(trial_request, trial_native, pruned_size, accepted_decision)
    return _SizedScopeReplay(probe_request, native_history, request_size, compaction_decision)


def _record_pending_idle_compaction(
    storage: ConversationStore,
    session: ConversationSession,
    pending: PendingIdleCompaction | None,
    lifecycle: CompactionLifecycle | None,
) -> None:
    if pending is None or lifecycle is None:
        return
    clear = partial(set_pending_idle_compaction, session=session, pending=None, expected_id=pending.id)

    async def on_delivered() -> None:
        try:
            await run_session_storage_operation(lambda: storage, clear, session_id=session.session_id)
        except Exception:
            logger.exception("Could not clear delivered idle compaction entry", session_id=session.session_id)

    lifecycle.record_idle(pending, on_delivered)


async def _maybe_run_on_demand_native_compaction(
    *,
    scope_context: ScopeSessionContext,
    sizer: RequestSizer,
    frame: RequestFrame,
    execution_plan: ResolvedHistoryExecutionPlan,
    visible_runs: list[AnyRunRecord],
    sized: _SizedScopeReplay,
    configure_native: Callable[..., NativeHistory | None],
    size_replay: Callable[..., Awaitable[_SizedScopeReplay]],
    compaction_lifecycle: CompactionLifecycle | None,
    deadline: CompactionDeadline | None,
) -> tuple[list[AnyRunRecord], _SizedScopeReplay, CompactionReplyOutcome, CompactionDeadline | None]:
    """Attempt native compaction when due, keeping its deadline for any portable handoff."""
    if not client_compaction_due(sizer.model, sized.request, sized.size.tokens, sized.decision.trigger_tokens):
        return visible_runs, sized, "none", deadline
    deadline = deadline or CompactionDeadline(execution_plan.compaction_timeout_seconds)
    attempt = await prepare_native_before_reply(
        scope_context,
        sizer,
        frame,
        execution_plan,
        visible_runs,
        sized.request,
        deadline=deadline,
    )
    if attempt is None:
        refreshed = await size_replay(
            visible_runs=visible_runs,
            native_history=sized.native_history,
            defer_client_compaction=False,
            initial_size=(sized.request, sized.size),
        )
        return visible_runs, refreshed, "none", deadline
    session = scope_context.session
    assert session is not None
    summary_before = session.summary
    prefix_tokens, compact_native = attempt

    async def compact(
        progress: _Progress | None,
        complete: _Complete,
        _on_model_attempt: Callable[[str], None],
    ) -> CompactionOutcome:
        return await compact_native(progress, complete)

    native_result = await run_scope_compaction_with_lifecycle(
        mode="auto",
        session_id=scope_context.session_id,
        scope=scope_context.scope,
        execution_plan=execution_plan,
        history_budget=execution_plan.trigger_tokens,
        current_history_tokens=prefix_tokens,
        runs_before=len(visible_runs),
        compaction_lifecycle=compaction_lifecycle,
        compact=compact,
    )
    updated_runs = scope_visible_runs(session)
    updated_native = configure_native(session=session, runs=updated_runs)
    unchanged = (
        native_result.outcome is None
        and session.summary == summary_before
        and updated_native == sized.native_history
        and updated_runs == visible_runs
    )
    refreshed = await size_replay(
        visible_runs=updated_runs,
        native_history=updated_native,
        defer_client_compaction=False,
        initial_size=(sized.request, sized.size) if unchanged else None,
    )
    return updated_runs, refreshed, native_result.reply_outcome, deadline


@timed("system_prompt_assembly.history_prepare.scope_history")
async def prepare_scope_history(
    *,
    sizer: RequestSizer,
    frame: RequestFrame,
    resolved_inputs: HistoryPreparationInputs,
    runtime_paths: RuntimePaths,
    config: Config,
    scope_context: ScopeSessionContext | None,
    compaction_lifecycle: CompactionLifecycle | None,
    pipeline_timing: DispatchPipelineTiming | None,
    allow_native_compaction: bool,
    allow_tool_output_pruning: bool = True,
    pruned_tool_output_version: int = PRUNED_TOOL_OUTPUT_VERSION,
    max_persisted_messages: int | None = None,
) -> PreparedScopeHistory:
    """Prepare durable scope history before final replay planning; ``sizer`` sizes the run's requests.

    ``frame`` holds what the run's first request holds around the scope's history, with the turn as provisionally
    prepared; compaction is decided from that request's size.
    """
    model = sizer.model
    execution_plan = resolved_inputs.execution_plan
    # Encoding a long prompt would stall the replies sharing the event loop.
    static_tokens, policy_static_tokens = await asyncio.to_thread(frame_static_tokens, model, frame)
    persisted_replay_disabled = max_persisted_messages is not None and max_persisted_messages <= 0
    whole_history_allowed = max_persisted_messages is None
    native_allowed = allow_native_compaction and whole_history_allowed and not frame.request().has_ephemeral_messages
    configure_native = partial(
        configure_native_history,
        model,
        plan=execution_plan,
        history_settings=resolved_inputs.history_settings,
        allowed=native_allowed,
        static_tokens=policy_static_tokens,
    )
    if persisted_replay_disabled or scope_context is None or scope_context.session is None:
        native_history = configure_native(session=None, runs=())
        if not persisted_replay_disabled:
            _remember_scope_frame(scope_context, frame, native_history)
        return PreparedScopeHistory(
            session=None,
            resolved_inputs=resolved_inputs,
            compaction_decision=CompactionDecision(
                mode="none",
                reason="scheduled_history_disabled" if persisted_replay_disabled else "missing_session",
            ),
            native_history=native_history,
            model=model,
            static_tokens=static_tokens,
            pruned_tool_output_version=pruned_tool_output_version,
            max_persisted_messages=None if persisted_replay_disabled else max_persisted_messages,
        )

    session = scope_context.session
    if pipeline_timing is not None:
        pipeline_timing.mark("history_classify_start")
    # Preparing the scope state may write the session row; it runs in the database's lane, behind the session's
    # other writes, and an in-flight write finishes before cancellation propagates.
    state = await run_session_storage_operation(
        lambda: scope_context.storage,
        partial(_prepare_scope_state_for_run, session=session, execution_plan=execution_plan),
        session_id=session.session_id,
    )
    deadline = (
        CompactionDeadline(execution_plan.compaction_timeout_seconds) if state.force_compact_before_next_run else None
    )
    _record_pending_idle_compaction(scope_context.storage, session, state.pending_idle_compaction, compaction_lifecycle)
    visible_runs = scope_visible_runs(session)
    configure_native = partial(
        configure_native,
        allowed=native_allowed and not state.force_compact_before_next_run,
    )
    native_history = configure_native(session=session, runs=visible_runs)
    size_replay = partial(
        _size_scope_replay,
        sizer,
        frame,
        scope_context=scope_context,
        state=state,
        resolved_inputs=resolved_inputs,
        static_tokens=static_tokens,
        allow_tool_output_pruning=allow_tool_output_pruning and whole_history_allowed,
        pruned_tool_output_version=pruned_tool_output_version,
        max_persisted_messages=max_persisted_messages,
    )
    sized = await size_replay(visible_runs=visible_runs, native_history=native_history)
    visible_runs, sized, compaction_reply_outcome, deadline = await _maybe_run_on_demand_native_compaction(
        scope_context=scope_context,
        sizer=sizer,
        frame=frame,
        execution_plan=execution_plan,
        visible_runs=visible_runs,
        sized=sized,
        configure_native=configure_native,
        size_replay=size_replay,
        compaction_lifecycle=compaction_lifecycle,
        deadline=deadline,
    )
    native_history, request_size, compaction_decision = sized.native_history, sized.size, sized.decision
    _remember_scope_frame(scope_context, frame, native_history)
    logger.info(
        "History preparation check",
        scope=scope_context.scope.key,
        auto_enabled=execution_plan.automatic_compaction and execution_plan.text_compaction_available,
        compaction_available=execution_plan.text_compaction_available,
        trigger_tokens=execution_plan.trigger_tokens,
        limit_tokens=execution_plan.limit_tokens,
        replay_window=execution_plan.replay_window_tokens,
        static_tokens=static_tokens,
        request_tokens=request_size.tokens,
        reported=request_size.reported,
        force=state.force_compact_before_next_run,
        compaction_decision=compaction_decision.mode,
        compaction_reason=compaction_decision.reason,
        unavailable_reason=execution_plan.unavailable_reason,
    )
    if pipeline_timing is not None:
        pipeline_timing.mark("history_classify_ready")
        pipeline_timing.note(
            compaction_decision=compaction_decision.mode,
            compaction_reason=compaction_decision.reason,
            compaction_request_tokens=compaction_decision.request_tokens,
            compaction_trigger_tokens=compaction_decision.trigger_tokens,
            compaction_limit_tokens=compaction_decision.limit_tokens,
        )

    required = compaction_decision.mode == "required"
    if required:
        deadline = deadline or CompactionDeadline(execution_plan.compaction_timeout_seconds)
        if pipeline_timing is not None:
            pipeline_timing.mark("required_compaction_start")
        # Fitted replay still needs canonical history when too little time remains to size a portable fold.
        if native_history is not None and native_history.native_compaction is not None:
            native_history = native_history.without_native_compaction()
            request_size = (
                request_size
                if deadline.expired
                else await asyncio.to_thread(sizer.size, with_native_history(sized.request, native_history))
            )
        fork = (
            None
            if deadline.expired
            else await _build_scope_fork(
                sizer,
                with_native_history(frame.template, native_history),
                frame.system_messages,
                execution_plan,
                session,
                visible_runs,
            )
        )
        # Fork preparation can spend the remaining budget after a native attempt; don't start a second notice.
        compaction_result = (
            _ScopeCompactionLifecycleResult(outcome=None, reply_outcome="timeout")
            if deadline.expired and compaction_reply_outcome != "none"
            else await _compact_stored_scope(
                scope_context,
                resolved_inputs,
                model,
                config,
                runtime_paths,
                state=state,
                history_budget=_history_share(compaction_decision.target_tokens, static_tokens),
                # A trigger-level pass may store a summary above its target, but never one the reply cannot replay.
                max_summary_tokens=_history_share(execution_plan.limit_tokens, static_tokens),
                before_tokens=max(0, request_size.tokens - static_tokens),
                runs_before=len(visible_runs),
                lifecycle=compaction_lifecycle,
                fork=fork,
                deadline=deadline,
            )
        )
        compaction_reply_outcome = compaction_result.reply_outcome
        if (outcome := compaction_result.outcome) is not None:
            logger.info(
                "Compaction completed",
                scope=scope_context.scope.key,
                outcome_mode=outcome.mode,
                before_tokens=outcome.before_tokens,
                after_tokens=outcome.after_tokens,
                runs_compacted=outcome.compacted_run_count,
            )
        if pipeline_timing is not None:
            pipeline_timing.mark("required_compaction_ready")
            pipeline_timing.note(compaction_reply_outcome=compaction_reply_outcome)
    return PreparedScopeHistory(
        session=scope_context.session,
        resolved_inputs=resolved_inputs,
        compaction_decision=compaction_decision,
        compaction_reply_outcome=compaction_reply_outcome,
        native_history=native_history,
        model=model,
        static_tokens=static_tokens,
        # A compaction rewrote the history that request held.
        request_size=None if required else request_size,
        pruned_tool_output_version=pruned_tool_output_version,
        max_persisted_messages=max_persisted_messages,
    )


async def _clear_manual_compaction_request(
    *,
    storage: ConversationStore,
    session: ConversationSession,
    state: HistoryScopeState,
) -> None:
    """Clear the manual compaction request this run read in ``state``, if it is still the queued request.

    The flag, focus, and intent id clear together only when the stored row still matches ``state``, so a newer
    request queued while compaction was in flight is preserved.
    """
    if state.force_compact_before_next_run:
        await run_session_storage_operation(
            lambda: storage,
            partial(
                set_force_compaction,
                session=session,
                forced=False,
                expected_intent_id=state.compaction_intent_id,
                expected_focus=state.compaction_focus,
            ),
            session_id=session.session_id,
        )


async def compact_scope_now(
    context: ScopeSessionContext,
    inputs: HistoryPreparationInputs,
    build_model: Callable[[], ModelProvider],
    lifecycle: CompactionLifecycle,
    config: Config,
    runtime_paths: RuntimePaths,
) -> bool:
    """Fold a live manual request; return whether it had nothing left to compact."""
    session = context.session
    if session is None:
        return False
    scope_state = read_scope_state(session)
    if not scope_state.force_compact_before_next_run:
        return False
    deadline = CompactionDeadline(inputs.execution_plan.compaction_timeout_seconds)
    runs = scope_visible_runs(session)
    if not runs:
        await _clear_manual_compaction_request(storage=context.storage, session=session, state=scope_state)
        return True
    model = await run_blocking_until_complete(build_model)
    limit = inputs.execution_plan.limit_tokens
    cap = None if limit is None else _manual_summary_cap(runs, limit, model.identity)
    # If model setup spent the budget, report the timeout without estimating a request that will not be sent.
    before = (
        0
        if deadline.expired
        else await asyncio.to_thread(
            estimate_prompt_visible_history_tokens,
            session=session,
            history_settings=inputs.history_settings,
            model=model,
        )
    )
    fork = await scope_fork_from_warm_frame(context, inputs, model=model, config=config, runs=runs, deadline=deadline)
    await _compact_stored_scope(
        context,
        inputs,
        model,
        config,
        runtime_paths,
        state=scope_state,
        history_budget=cap,
        max_summary_tokens=cap,
        before_tokens=before,
        runs_before=len(runs),
        lifecycle=lifecycle,
        fork=fork,
        deadline=deadline,
    )
    return False


async def scope_fork_from_warm_frame(
    context: ScopeSessionContext,
    inputs: HistoryPreparationInputs,
    *,
    model: ModelProvider,
    config: Config,
    runs: Sequence[AnyRunRecord],
    deadline: CompactionDeadline,
    fork_only: bool = False,
) -> SummaryFork | None:
    """Build the same stored-history fork for manual and idle compaction when a recent frame exists."""
    session = context.session
    if session is None:
        return None
    frame = lookup_fork_frame(warm_frame_key(context.storage.identity_key, context.scope, session.session_id))
    if frame is None:
        return None
    template, system_messages = frame
    plan = inputs.execution_plan
    native_basis = None
    if fork_only:
        # Idle compaction never uses the separately configured XML compaction model.
        window = config.get_model_context_window(plan.active_model_name) or plan.replay_window_tokens
        plan = replace(plan, compaction_context_window=window)
        if template.native_compaction is not None:
            native_basis = await asyncio.to_thread(
                warm_native_basis,
                model,
                template,
                system_messages,
                session,
                runs,
                inputs,
            )
    if deadline.expired:
        return None
    return await _build_scope_fork(
        request_sizer(model, config, plan.active_model_name),
        template,
        system_messages,
        plan,
        session,
        runs,
        fork_only=fork_only,
        native_basis=native_basis,
    )


def _manual_summary_cap(runs: Sequence[AnyRunRecord], limit: int, identity: ModelIdentity) -> int:
    """Bound a stored summary to half the usable window and the budget left by the last static prompt."""
    return min(limit // 2, history_budget_for_runs(runs, limit, identity))


def history_budget_for_runs(runs: Sequence[AnyRunRecord], limit: int, identity: ModelIdentity) -> int:
    """Return the replay limit less the last known static prompt size for this model."""
    for run in reversed(runs):
        if (run.model, run.model_provider) != (identity.id, identity.provider):
            continue
        match (run.metadata or {}).get(AI_RUN_METADATA_KEY):
            case {
                "prepared_context": {"tokens": int(total)},
                "compaction": {"replay_plan": {"estimated_tokens": int(history)}},
            } if type(total) is int and type(history) is int and 0 <= history <= total:
                return max(0, limit - (total - history))
    return max(0, limit)


type _Progress = Callable[[CompactionLifecycleProgress], Awaitable[None]]
type _Complete = Callable[[CompactionOutcome], Awaitable[CompactionOutcome]]
type _ScopeCompactor = Callable[
    [_Progress | None, _Complete, Callable[[str], None]],
    Awaitable[CompactionOutcome | None],
]


def compaction_failure_reason(error: BaseException) -> str:
    """Return a short, redacted reason safe for lifecycle notices and the continuing model."""
    return " ".join(redact_sensitive_text(failure_text(error), max_length=400).split()) or type(error).__name__


async def run_scope_compaction_with_lifecycle(
    *,
    mode: CompactionMode,
    session_id: str,
    scope: HistoryScope,
    execution_plan: ResolvedHistoryExecutionPlan,
    history_budget: int | None,
    current_history_tokens: int,
    runs_before: int,
    compaction_lifecycle: CompactionLifecycle | None,
    compact: _ScopeCompactor,
) -> _ScopeCompactionLifecycleResult:
    """Run ``compact`` while reporting start, progress, completion, and failure through ``compaction_lifecycle``.

    Pre-reply callers pass history-only counts for ``current_history_tokens`` and ``history_budget``;
    mid-turn callers pass whole-request counts.
    """
    lifecycle = compaction_lifecycle if runs_before else None
    compaction_start = time.monotonic()
    notify = partial(_send_notice, session_id=session_id, scope=scope)
    start = CompactionLifecycleStart(
        mode=mode,
        session_id=session_id,
        scope=scope.key,
        summary_model=execution_plan.compaction_model_name,
        before_tokens=current_history_tokens,
        history_budget_tokens=history_budget,
        runs_before=runs_before,
        threshold_tokens=execution_plan.trigger_threshold_tokens,
    )
    notice_event_id = await notify(lifecycle, "start", lambda lifecycle: lifecycle.start(start))
    # Later events carry back the handle start returned, so they are reported only when it returned one.
    notices = lifecycle if notice_event_id is not None else None

    # Report the model that actually ran even if its chunk failed before any progress could be committed.
    serving_summary_model = execution_plan.compaction_model_name

    def on_model_attempt(model_name: str) -> None:
        nonlocal serving_summary_model
        serving_summary_model = model_name

    async def _fail(status: CompactionLifecycleStatus, failure_reason: str) -> None:
        failure = CompactionLifecycleFailure(
            notice_event_id=notice_event_id,
            mode=mode,
            session_id=session_id,
            scope=scope.key,
            summary_model=serving_summary_model,
            status=status,
            duration_ms=_elapsed_ms(compaction_start),
            failure_reason=failure_reason,
            history_budget_tokens=history_budget,
        )
        await notify(notices, f"failure:{status}", lambda lifecycle: lifecycle.complete_failure(failure))

    async def _progress(event: CompactionLifecycleProgress) -> None:
        event = replace(event, notice_event_id=notice_event_id, duration_ms=_elapsed_ms(compaction_start))
        await notify(notices, "progress", lambda lifecycle: lifecycle.progress(event))

    completed_successfully = False

    async def _complete(outcome: CompactionOutcome) -> CompactionOutcome:
        nonlocal completed_successfully
        outcome = replace(outcome, lifecycle_notice_event_id=notice_event_id, duration_ms=_elapsed_ms(compaction_start))
        await notify(notices, "success", lambda lifecycle: lifecycle.complete_success(outcome))
        completed_successfully = True
        return outcome

    try:
        outcome = await compact(_progress if notices is not None else None, _complete, on_model_attempt)
    except asyncio.CancelledError as error:
        # A cancel cuts the compaction short; it did not fail. An automatic one rides on its reply, whose ending
        # already tells it was cut short, so its entry stays running. A manual notice has no other ending.
        if not completed_successfully and mode == "manual":
            await _fail("failed", compaction_failure_reason(error))
        raise
    except Exception as error:
        status: CompactionLifecycleStatus = "timeout" if is_summary_timeout(error) else "failed"
        reason = compaction_failure_reason(error)
        await _fail(status, reason)
        logger.exception(
            "Compaction failed; continuing without compaction",
            session_id=session_id,
            scope=scope.key,
            mode=mode,
        )
        return _ScopeCompactionLifecycleResult(outcome=None, reply_outcome=status, failure_reason=reason)

    if outcome is None:
        reason = "No compactable history remained."
        await _fail("failed", reason)
        return _ScopeCompactionLifecycleResult(outcome=None, reply_outcome="failed", failure_reason=reason)

    return _ScopeCompactionLifecycleResult(outcome=outcome, reply_outcome="success")


async def _send_notice[T](
    lifecycle: CompactionLifecycle | None,
    phase: str,
    send: Callable[[CompactionLifecycle], Awaitable[T]],
    *,
    session_id: str,
    scope: HistoryScope,
) -> T | None:
    """Report one lifecycle event through ``lifecycle``, if any; best-effort, so a failure is only logged."""
    if lifecycle is None:
        return None
    delivery = send(lifecycle)
    try:
        return await delivery
    except Exception:
        logger.exception(
            "Compaction lifecycle notice delivery failed",
            phase=phase,
            session_id=session_id,
            scope=scope.key,
        )
        return None


async def _compact_stored_scope(
    context: ScopeSessionContext,
    resolved_inputs: HistoryPreparationInputs,
    model: ModelProvider,
    config: Config,
    runtime_paths: RuntimePaths,
    *,
    state: HistoryScopeState,
    history_budget: int | None,
    max_summary_tokens: int | None,
    before_tokens: int,
    runs_before: int,
    lifecycle: CompactionLifecycle | None,
    deadline: CompactionDeadline,
    fork: SummaryFork | None = None,
) -> _ScopeCompactionLifecycleResult:
    storage, session, plan = context.storage, context.session, resolved_inputs.execution_plan
    assert session is not None

    async def compact(
        progress: _Progress | None,
        complete: _Complete,
        on_model_attempt: Callable[[str], None],
    ) -> CompactionOutcome | None:
        async def clear_and_complete(outcome: CompactionOutcome) -> CompactionOutcome:
            await _clear_manual_compaction_request(storage=storage, session=session, state=state)
            return await complete(outcome)

        try:
            deadline.remaining()
            outcome = await compact_scope_history(
                storage=storage,
                session=session,
                mode=state.compaction_mode,
                summarizer=await asyncio.to_thread(
                    load_summarizer,
                    plan,
                    resolved_inputs.history_settings,
                    config=config,
                    runtime_paths=runtime_paths,
                    execution_identity=context.execution_identity,
                    active_model=model,
                    session_id=session.session_id,
                    scope=owner_scope(session),
                    on_usage=scope_usage_recorder(storage, session.session_id),
                    focus=state.compaction_focus,
                    on_model_attempt=on_model_attempt,
                    deadline=deadline,
                ),
                available_history_budget=history_budget,
                max_summary_tokens=max_summary_tokens,
                before_tokens=before_tokens,
                replay_window_tokens=plan.replay_window_tokens,
                threshold_tokens=plan.trigger_threshold_tokens,
                progress=progress,
                complete=clear_and_complete,
                model=model,
                fork=fork,
                deadline=deadline,
            )
        except ConversationChangedError:
            # A request the conversation outran stays, so the next reply compacts what the conversation holds then.
            raise
        except Exception:
            # A failing manual compaction must not retry on every reply.
            await _clear_manual_compaction_request(storage=storage, session=session, state=state)
            raise
        if outcome is None:
            await _clear_manual_compaction_request(storage=storage, session=session, state=state)
        return outcome

    return await run_scope_compaction_with_lifecycle(
        mode=state.compaction_mode,
        session_id=session.session_id,
        scope=context.scope,
        execution_plan=plan,
        history_budget=history_budget,
        current_history_tokens=before_tokens,
        runs_before=runs_before,
        compaction_lifecycle=lifecycle,
        compact=compact,
    )


def _history_share(total: int | None, static_tokens: int) -> int | None:
    """Return the history's share of a whole-request size: what it holds beyond the request without its history."""
    return None if total is None else max(0, total - static_tokens)


def finalize_history_preparation(
    *,
    prepared_scope_history: PreparedScopeHistory,
    frame: RequestFrame,
    pipeline_timing: DispatchPipelineTiming | None,
) -> PreparedHistoryState:
    """Return the final persisted-replay decision after durable history prep, for the run's final ``frame``."""
    if pipeline_timing is not None:
        pipeline_timing.mark("replay_plan_start")
    resolved_inputs = prepared_scope_history.resolved_inputs
    history_settings = resolved_inputs.history_settings
    execution_plan = resolved_inputs.execution_plan
    quiet_missing_window = (
        execution_plan.unavailable_reason == "no_context_window"
        and not execution_plan.explicit_compaction_model
        and execution_plan.compaction_model_name in _QUIET_MISSING_WINDOW_MODELS.get()
    )
    if (
        execution_plan.automatic_compaction
        and execution_plan.unavailable_reason is not None
        and not quiet_missing_window
    ):
        logger.warning(
            "Compaction unavailable for this run",
            compaction_model=execution_plan.compaction_model_name,
            reason=describe_compaction_unavailability(execution_plan),
        )
    model = prepared_scope_history.model
    static_tokens = model.request_tokens(frame.request())
    session = prepared_scope_history.session
    native_history = prepared_scope_history.native_history
    if session is None:
        # A scope's first request holds no summary and no history.
        replay_plan = configured_replay_plan(history_settings=history_settings, estimated_tokens=0)
        replays_persisted_history = False
    else:
        estimate_history_tokens = partial(
            estimate_prompt_visible_history_tokens,
            session=session,
            history_settings=history_settings,
            model=model,
            max_messages=prepared_scope_history.max_persisted_messages,
        )
        request_size = prepared_scope_history.request_size
        estimated: int | None = None
        if request_size is not None:
            # The final request holds the prepared one's history beside what the final frame holds, whose turn can
            # hold unseen thread context the provisional turn did not.
            request_tokens = request_size.tokens + static_tokens - prepared_scope_history.static_tokens
        else:
            # Only a required compaction leaves no size, and it turned native compaction off.
            estimated = estimate_history_tokens()
            request_tokens = static_tokens + estimated
        # The history's share, which a reported size below the static estimate leaves at nothing.
        history_tokens = max(0, request_tokens - static_tokens)
        limit = execution_plan.limit_tokens
        if limit is not None and request_tokens > limit:
            if estimated is None:
                estimated = estimate_history_tokens()
            available_history_budget = _fitting_history_budget(
                limit=limit,
                static_tokens=static_tokens,
                history_tokens=history_tokens,
                estimated_history_tokens=estimated,
                reported=request_size is not None and request_size.reported,
            )
            if native_history is not None:
                # Never trim a native checkpoint by run/message count, and never let the provider checkpoint a trimmed
                # request, which would replace history it never held. Fall back to the canonical guard.
                native_history = native_history.without_native_compaction()
            replay_plan = plan_replay_that_fits(
                session=session,
                history_settings=history_settings,
                available_history_budget=available_history_budget,
                current_history_tokens=estimated,
                model=model,
            )
            log_replay_plan(
                replay_plan=replay_plan,
                scope=owner_scope(session),
                available_history_budget=available_history_budget,
                current_history_tokens=estimated,
            )
        else:
            replay_plan = configured_replay_plan(history_settings=history_settings, estimated_tokens=history_tokens)
        replays_persisted_history = has_effective_persisted_replay(session=session, replay_plan=replay_plan)

    prepared_context_tokens = static_tokens + replay_plan.estimated_tokens
    if pipeline_timing is not None:
        pipeline_timing.mark("replay_plan_ready")
        pipeline_timing.note(
            compaction_reply_outcome=prepared_scope_history.compaction_reply_outcome,
            prepared_context_tokens=prepared_context_tokens,
            fitted_replay_tokens=replay_plan.estimated_tokens,
        )
    return PreparedHistoryState(
        replay_plan=replay_plan,
        replays_persisted_history=replays_persisted_history,
        compaction_decision=prepared_scope_history.compaction_decision,
        compaction_reply_outcome=prepared_scope_history.compaction_reply_outcome,
        prepared_context_tokens=prepared_context_tokens,
        native_history=native_history,
        resolved_inputs=resolved_inputs,
        pruned_tool_output_version=prepared_scope_history.pruned_tool_output_version,
    )


def _fitting_history_budget(
    *,
    limit: int,
    static_tokens: int,
    history_tokens: int,
    estimated_history_tokens: int,
    reported: bool,
) -> int:
    """Return the most history, in estimate units, a trimmed replay may keep beside ``static_tokens`` within ``limit``.

    Trimming sizes candidate replays by estimate. When a provider-derived ``history_tokens`` (``reported``) shows
    the estimate undercounts by ``history_tokens / estimated_history_tokens``, the budget shrinks into
    the estimate's units; it never widens, since that ratio fits the whole history and the newest runs trimming keeps
    may overcount less. A static part at or over the limit leaves no room.
    """
    budget = max(0, limit - static_tokens)
    if not reported or history_tokens <= 0:
        return budget
    return min(budget, budget * estimated_history_tokens // history_tokens)


def _prepare_scope_state_for_run(
    storage: ConversationStore,
    *,
    session: ConversationSession,
    execution_plan: ResolvedHistoryExecutionPlan,
) -> HistoryScopeState:
    state = read_scope_state(session)
    if state.force_compact_before_next_run and not execution_plan.text_compaction_available:
        set_force_compaction(
            storage,
            session=session,
            forced=False,
            expected_intent_id=state.compaction_intent_id,
            expected_focus=state.compaction_focus,
        )
        state = replace(
            state,
            force_compact_before_next_run=False,
            compaction_focus=None,
            compaction_intent_id=None,
        )
        logger.warning(
            "Forced compaction skipped because text compaction is unavailable",
            session_id=session.session_id,
            scope=owner_scope(session).key,
            reason=describe_compaction_unavailability(execution_plan),
        )
    pending = state.pending_idle_compaction
    if pending is not None and not pending_idle_compaction_is_current(storage, session, pending):
        set_pending_idle_compaction(storage, session=session, pending=None, expected_id=pending.id)
        state = replace(state, pending_idle_compaction=None)
    return state
