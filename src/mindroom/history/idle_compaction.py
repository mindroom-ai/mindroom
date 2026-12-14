"""Cache- and spend-aware policy for compacting an idle conversation's stored history."""

from __future__ import annotations

import asyncio
import json
import time
from dataclasses import replace
from typing import TYPE_CHECKING
from uuid import uuid4

from mindroom.background_tasks import run_blocking_until_complete
from mindroom.history.compaction import compact_scope_history, scope_usage_recorder
from mindroom.history.native_checkpoint import (
    compact_native_scope,
    native_prefix_overhead,
    pending_idle_compaction_is_current,
)
from mindroom.history.replay import estimate_prompt_visible_history_tokens, estimate_summary_tokens, scope_visible_runs
from mindroom.history.runtime import history_budget_for_runs, scope_fork_from_warm_frame
from mindroom.history.session_context import load_scope_session, scope_session_storage_identity
from mindroom.history.storage import read_scope_state, set_pending_idle_compaction
from mindroom.history.summarizer import Summarizer, SummaryModel
from mindroom.history.tool_pruning import tier1_min_headroom
from mindroom.history.types import PendingIdleCompaction, owner_scope
from mindroom.history.warm_frames import has_fork_frame, warm_activity_window, warm_frame_key
from mindroom.llm.prompt_cache import prompt_activity_window
from mindroom.llm.provider import answering_identity
from mindroom.llm.runs import RunStatus
from mindroom.logging_config import get_logger
from mindroom.model_usage import message_context_tokens
from mindroom.native_compaction import native_checkpoint_id
from mindroom.providers.identity import model_identity
from mindroom.providers.prompt_cache_policy import configured_prompt_cache_policy
from mindroom.run_metadata_keys import AI_RUN_METADATA_KEY
from mindroom.session_storage.lanes import run_session_storage_operation

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    from mindroom.config.main import Config
    from mindroom.config.models import IdleCompactionConfig, ModelConfig
    from mindroom.constants import RuntimePaths
    from mindroom.history.session_context import ScopeSessionContext
    from mindroom.history.summary_fork import SummaryFork
    from mindroom.history.types import (
        CompactionOutcome,
        HistoryPreparationInputs,
        HistoryScope,
        ResolvedHistoryExecutionPlan,
    )
    from mindroom.history.warm_frames import WarmFrameKey
    from mindroom.llm.messages import Message
    from mindroom.llm.prompt_cache import PromptCachePolicy
    from mindroom.llm.provider import ModelIdentity, ModelProvider
    from mindroom.llm.runs import AnyRunRecord
    from mindroom.llm.usage import MessageMetrics, ProviderCall
    from mindroom.session_storage.store import ConversationStore
    from mindroom.session_storage.types import ConversationSession
    from mindroom.tool_system.worker_routing import ToolExecutionIdentity

__all__ = [
    "IDLE_PROVIDER_MAX_TIMEOUT_SECONDS",
    "compact_idle_scope",
    "fast_below_idle_threshold",
    "idle_compaction_window",
    "idle_policy_eligible",
    "idle_session_blocked",
    "latest_idle_anchor",
    "load_framed_idle_session",
    "reload_anchored_idle_session",
    "resolve_idle_compaction_threshold",
    "resolve_idle_prompt_cache_policy",
]

logger = get_logger(__name__)
_PLAIN_ANSWER_WRAPPER_BYTES = 128  # Heuristic allowance for the serialized reply envelope.
IDLE_PROVIDER_MAX_TIMEOUT_SECONDS = 60.0


def idle_session_blocked(session: ConversationSession) -> bool:
    """Keep idle compaction out of persisted forced-compaction and paused approval work."""
    return read_scope_state(session).force_compact_before_next_run or any(
        run.status is RunStatus.paused for run in session.runs
    )


def resolve_idle_compaction_threshold(
    plan: ResolvedHistoryExecutionPlan,
    idle_config: IdleCompactionConfig,
) -> int | None:
    """Resolve the idle threshold without exceeding the foreground trigger or usable replay budget."""
    window, trigger, limit = plan.replay_window_tokens, plan.trigger_tokens, plan.limit_tokens
    if window is None or trigger is None or limit is None:
        return None
    threshold = idle_config.threshold_tokens
    if threshold is None:
        percent = idle_config.threshold_percent
        threshold = trigger // 2 if percent is None else int(window * percent)
    return min(threshold, trigger, limit)


def resolve_idle_prompt_cache_policy(config: Config, model_name: str) -> PromptCachePolicy | None:
    """Get the route's actual configured cache bounds without opening a provider."""
    model_config = config.models.get(model_name)
    return configured_prompt_cache_policy(model_config) if model_config is not None else None


def latest_idle_anchor(visible_runs: Sequence[AnyRunRecord]) -> tuple[AnyRunRecord, Message] | None:
    """Find the newest assistant answer and its owning run, not a replayed copy."""
    return next(
        (
            (run, message)
            for run in reversed(visible_runs)
            for message in reversed(run.messages)
            if message.role == "assistant" and not message.from_history
        ),
        None,
    )


def load_framed_idle_session(
    scope: HistoryScope,
    session_id: str,
    runtime_paths: RuntimePaths,
    config: Config,
    identity: ToolExecutionIdentity,
) -> ScopeSessionContext | None:
    """Open history only when the exact store and scope still have an in-memory replay frame."""
    storage = scope_session_storage_identity(
        scope=scope,
        config=config,
        runtime_paths=runtime_paths,
        execution_identity=identity,
    )
    if storage is None or not has_fork_frame(warm_frame_key(storage, scope, session_id)):
        return None
    return load_scope_session(scope, session_id, runtime_paths, config, identity)


async def reload_anchored_idle_session(
    context: ScopeSessionContext,
    anchor_ids: tuple[str, str],
) -> tuple[ScopeSessionContext, list[AnyRunRecord]] | None:
    """Reload under the conversation lock; a different anchor must never spend for the old requester."""
    session = await run_blocking_until_complete(context.storage.load_session, context.session_id)
    if session is None or idle_session_blocked(session):
        return None
    runs = scope_visible_runs(session)
    latest = latest_idle_anchor(runs)
    if latest is None or (latest[0].run_id, latest[1].id) != anchor_ids:
        return None
    return replace(context, session=session), runs


def _latest_answer_window(
    visible_runs: Sequence[AnyRunRecord],
    key: WarmFrameKey | None = None,
) -> tuple[float, float] | None:
    """Return the idle anchor's cache activity, including confirmed keep-warm hits."""
    anchor = latest_idle_anchor(visible_runs)
    return warm_activity_window(key, anchor[1]) if anchor is not None else None


def _idle_timing(
    updated_at: float,
    visible_runs: Sequence[AnyRunRecord],
    now: float,
    key: WarmFrameKey,
) -> tuple[float | None, float | None]:
    if (window := _latest_answer_window(visible_runs, key)) is None:
        return None, None
    earliest, latest = window
    return round(max(0.0, now - max(float(updated_at), latest)), 1), round(max(0.0, now - earliest), 1)


def idle_policy_eligible(policy: PromptCachePolicy | None, idle_seconds_override: int | None) -> bool:
    """Allow automatic idle timing only for fixed TTLs, or an explicit opt-in for elastic caches."""
    return policy is not None and (policy.fixed_ttl or idle_seconds_override is not None)


def idle_compaction_window(
    updated_at: float,
    visible_runs: Sequence[AnyRunRecord],
    *,
    policy: PromptCachePolicy | None,
    idle_seconds_override: int | None,
    now: float,
    touch: tuple[float, float] | None = None,
) -> tuple[float, float] | None:
    """Return the planned fire time and conservative cache expiry, if there is room for a warm attempt."""
    if not idle_policy_eligible(policy, idle_seconds_override):
        return None
    assert policy is not None
    if (anchor := latest_idle_anchor(visible_runs)) is None or (activity := prompt_activity_window(anchor[1])) is None:
        return None
    earliest, latest = touch or activity
    ttl = policy.warm_ttl_seconds
    quiet_since = max(float(updated_at), latest)
    expires = earliest + ttl
    lead = min(300, ttl * 0.15)
    min_quiet = min(30, ttl * 0.2)
    headroom = min(15, ttl * 0.1)
    fire_at = (
        max(updated_at, activity[1]) + idle_seconds_override
        if idle_seconds_override is not None
        else max(quiet_since + min_quiet, expires - lead)
    )
    if fire_at >= expires - headroom or now >= expires:
        return None
    return fire_at, expires


def _latest_usage_anchor(
    run: AnyRunRecord,
    identity: ModelIdentity,
    configured_provider: str | None,
) -> tuple[Message, int] | None:
    if (run.model, run.model_provider) != (identity.id, identity.provider):
        return None
    # A reply that omitted history cannot anchor a whole-history replay.
    match (run.metadata or {}).get(AI_RUN_METADATA_KEY):
        case {"compaction": {"replay_plan": {"mode": "limited" | "disabled"}}}:
            return None
    last = next((msg for msg in reversed(run.messages) if msg.role == "assistant" and not msg.from_history), None)
    if last is None or answering_identity(last, identity) != identity:
        return None
    reported = message_context_tokens(
        last,
        provider=identity.provider,
        configured_provider=configured_provider,
        model_id=identity.id,
    )
    return (last, reported.tokens) if reported is not None else None


def fast_below_idle_threshold(
    visible_runs: Sequence[AnyRunRecord],
    *,
    model_config: ModelConfig | None,
    idle_threshold: int,
) -> bool:
    """Reject a whole-history scope when usage plus a cheap replay suffix bound stays below the threshold."""
    if not visible_runs or model_config is None:
        return False
    run = visible_runs[-1]
    anchor = _latest_usage_anchor(run, model_identity(model_config), model_config.provider)
    if anchor is None:
        return False
    answer, reported = anchor
    text = answer.content
    if answer is not run.messages[-1] or not isinstance(text, str) or len(text) >= idle_threshold - reported:
        return False
    if any(
        (
            answer.compressed_content,
            answer.name,
            answer.tool_calls,
            answer.reasoning_content,
            answer.redacted_reasoning_content,
            answer.provider_data,
            answer.images,
            answer.audio,
            answer.videos,
            answer.files,
            native_checkpoint_id(answer),
        ),
    ):
        return False
    # An ASCII JSON string bounds even escaped text on byte-level tokenizers. Allow room for the wire's wrapper.
    counts = answer.metrics.tokens
    wire_bound = len(json.dumps(text, ensure_ascii=True)) + _PLAIN_ANSWER_WRAPPER_BYTES
    tail_bound = max(wire_bound, counts.output_tokens) + counts.reasoning_tokens
    return reported + tail_bound < idle_threshold


def _idle_replay_budget(
    fork: SummaryFork,
    session: ConversationSession,
    runs: Sequence[AnyRunRecord],
    inputs: HistoryPreparationInputs,
    threshold: int,
    *,
    now: float,
    timing: tuple[float | None, float | None],
) -> tuple[int, int, int, int, int | None] | None:
    size = fork.sizer.size(fork.request, now=now)
    if size.tokens < threshold:
        return None
    model = fork.sizer.model
    if not size.cache.is_warm:
        reason = "cache_not_warm"
    elif (
        fork.request.native_compaction is not None
        and model.capabilities.native_compaction_on_demand
        and (fork.context_window <= 0 or size.tokens > fork.input_limit_tokens)
    ):
        reason = "exceeds_context_window"
    else:
        before = estimate_prompt_visible_history_tokens(
            session=session,
            history_settings=inputs.history_settings,
            model=model,
        )
        if fork.request.native_compaction is not None:
            static_tokens, overhead = native_prefix_overhead(model, fork.request)
            before = min(before, max(0, size.tokens - static_tokens))
            summary_tokens = overhead - static_tokens
        else:
            static_tokens = 0
            summary_tokens = estimate_summary_tokens(session, model)
        if before - summary_tokens >= tier1_min_headroom(threshold):
            limit = inputs.execution_plan.limit_tokens
            if limit is None:
                return before, before - 1, size.tokens, static_tokens, None
            budget = history_budget_for_runs(runs, limit, model.identity)
            cap = min(before - 1, limit // 2, budget)
            return before, cap, size.tokens, static_tokens, budget if limit > 0 else None
        reason = "insufficient_headroom"
    idle_elapsed_s, cache_age_s = timing
    logger.info(
        "Idle compaction skipped",
        kind="idle",
        reason=reason,
        scope=owner_scope(session).key,
        session_id=session.session_id,
        request_tokens=size.tokens,
        threshold_tokens=threshold,
        cache_reason=size.cache.reason,
        idle_elapsed_s=idle_elapsed_s,
        cache_age_s=cache_age_s,
    )
    return None


def _observe_idle_dispatch(
    fork: SummaryFork,
    before_request: Callable[[], None] | None,
    on_dispatch: Callable[[], None] | None,
) -> SummaryFork:
    """Mark dispatch only after the earlier send checks and the idle gate have succeeded."""
    if before_request is not None or on_dispatch is not None:
        on_send = fork.request.on_send

        async def dispatch(body: Mapping[str, object]) -> None:
            await on_send(body)
            if before_request is not None:
                before_request()
            if on_dispatch is not None:
                on_dispatch()

        return replace(fork, request=replace(fork.request, on_send=dispatch))
    return fork


async def compact_idle_scope(  # noqa: C901 - share completion for native checkpoints and text summaries
    context: ScopeSessionContext,
    inputs: HistoryPreparationInputs,
    model: ModelProvider,
    config: Config,
    *,
    idle_threshold: int,
    before_request: Callable[[], None] | None = None,
    on_dispatch: Callable[[], None] | None = None,
    clock: Callable[[], float] = time.time,
) -> CompactionOutcome | None:
    """Compact one eligible snapshot through the warm conversation model, never an XML summary provider."""
    storage, session, plan = context.storage, context.session, inputs.execution_plan
    if session is None or idle_session_blocked(session) or not (runs := scope_visible_runs(session)):
        return None
    started_wall, started_mono = clock(), time.monotonic()
    key = warm_frame_key(storage.identity_key, context.scope, context.session_id)
    timing = _idle_timing(session.updated_at, runs, started_wall, key)
    idle_elapsed_s, cache_age_s = timing
    fork = await scope_fork_from_warm_frame(context, inputs, model=model, config=config, runs=runs, fork_only=True)
    if fork is None:
        return None
    budget = await asyncio.to_thread(
        _idle_replay_budget,
        fork,
        session,
        runs,
        inputs,
        idle_threshold,
        now=clock(),
        timing=timing,
    )
    if budget is None:
        return None
    before, cap, request_tokens, static_tokens, history_budget = budget
    fork = _observe_idle_dispatch(fork, before_request, on_dispatch)
    record_usage = scope_usage_recorder(storage, session.session_id)
    last_usage: MessageMetrics | None = None

    async def on_usage(
        identity: ModelIdentity,
        usage: MessageMetrics,
        /,
        *,
        provider_calls: tuple[ProviderCall, ...] = (),
    ) -> None:
        nonlocal last_usage
        if usage.reported:
            last_usage = usage
        await record_usage(identity, usage, provider_calls=provider_calls)

    async def persist_pending_marker(outcome: CompactionOutcome) -> CompactionOutcome:
        checkpoint = outcome.native_checkpoint_anchor
        if checkpoint is not None:
            row_id = checkpoint.summary_row_id
        elif (summary := session.summary) is not None and summary.row_id is not None:
            row_id = summary.row_id
        else:
            logger.warning("Idle compaction summary row not loaded", session_id=session.session_id)
            return outcome
        duration_ms = max(0, int((time.monotonic() - started_mono) * 1000))
        pending = PendingIdleCompaction(
            id=uuid4().hex,
            started_at=int(started_wall * 1000),
            duration_ms=duration_ms,
            summary_model=outcome.summary_model,
            before_tokens=outcome.before_tokens,
            after_tokens=outcome.after_tokens,
            runs_before=outcome.runs_before,
            compacted_run_count=outcome.compacted_run_count,
            history_budget_tokens=outcome.history_budget_tokens,
            summary_row_id=row_id,
            checkpoint_message_id=checkpoint.message_id if checkpoint is not None else None,
            checkpoint_route=checkpoint.route if checkpoint is not None else None,
        )

        def persist(opened: ConversationStore) -> None:
            if pending_idle_compaction_is_current(opened, session, pending):
                set_pending_idle_compaction(opened, session=session, pending=pending)

        try:
            await run_session_storage_operation(lambda: storage, persist, session_id=session.session_id)
        except Exception:
            logger.exception("Could not persist idle compaction reply entry", session_id=session.session_id)
        tok = last_usage.tokens if last_usage is not None else None
        logger.info(
            "Idle compaction completed",
            kind="idle",
            scope=outcome.scope,
            session_id=outcome.session_id,
            model_name=outcome.summary_model,
            before_tokens=outcome.before_tokens,
            after_tokens=outcome.after_tokens,
            mode="native" if checkpoint is not None else "text",
            runs_compacted=None if checkpoint is not None else outcome.compacted_run_count,
            input_tokens=tok.input_tokens if tok is not None else None,
            cache_read_tokens=tok.cache_read_tokens if tok is not None else None,
            idle_elapsed_s=idle_elapsed_s,
            cache_age_s=cache_age_s,
            duration_ms=duration_ms,
        )
        return outcome

    timeout = min(plan.compaction_timeout_seconds, IDLE_PROVIDER_MAX_TIMEOUT_SECONDS)
    native = fork.request.native_compaction is not None and model.capabilities.native_compaction_on_demand
    if native:
        outcome = await compact_native_scope(
            context,
            replace(plan, compaction_timeout_seconds=timeout),
            fork,
            runs,
            before_tokens=request_tokens,
            threshold_tokens=idle_threshold,
            warm_clock=clock,
            before_request=before_request,
            on_usage=on_usage,
            complete=persist_pending_marker,
            max_after_tokens=static_tokens + cap,
        )
        if outcome is None:
            logger.info(
                "Idle compaction skipped",
                kind="idle",
                mode="native",
                reason="native_checkpoint_unavailable",
                scope=owner_scope(session).key,
                session_id=session.session_id,
                request_tokens=request_tokens,
                threshold_tokens=idle_threshold,
                idle_elapsed_s=idle_elapsed_s,
                cache_age_s=cache_age_s,
            )
        return outcome

    summarizer = Summarizer(
        model=SummaryModel(fork.sizer.model, plan.active_model_name, fork.input_limit_tokens),
        prompt=config.get_prompt("COMPACTION_SUMMARY_PROMPT"),
        timeout_seconds=timeout,
        history_settings=inputs.history_settings,
        session_id=session.session_id,
        scope=owner_scope(session),
        on_usage=on_usage,
        before_request=before_request,
        clock=clock,
    )

    return await compact_scope_history(
        storage=storage,
        session=session,
        mode="auto",
        kind="idle",
        summarizer=summarizer,
        available_history_budget=history_budget,
        max_summary_tokens=cap,
        before_tokens=before,
        replay_window_tokens=plan.replay_window_tokens,
        threshold_tokens=idle_threshold,
        progress=None,
        complete=persist_pending_marker,
        model=fork.sizer.model,
        fork=fork,
        require_unmodified_tail=True,
    )
