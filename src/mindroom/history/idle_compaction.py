"""Cache- and spend-aware policy for compacting an idle conversation's stored history."""

from __future__ import annotations

import asyncio
import json
import time
from dataclasses import replace
from datetime import UTC, datetime
from functools import partial
from itertools import takewhile
from typing import TYPE_CHECKING, Literal
from uuid import uuid4

from mindroom.dispatch_source import SCHEDULED_SOURCE_KIND, SILENT_SCHEDULE_SOURCE_KIND
from mindroom.history.compaction import compact_scope_history
from mindroom.history.native import configure_native_history, with_native_history
from mindroom.history.native_checkpoint import (
    compact_native_scope,
    native_prefix_overhead,
    pending_idle_compaction_is_current,
)
from mindroom.history.policy import resolve_history_preparation_inputs
from mindroom.history.replay import (
    estimate_prompt_visible_history_tokens,
    estimate_summary_tokens,
    prompt_visible_history,
    scope_visible_runs,
)
from mindroom.history.run_visibility import replays_in_scope
from mindroom.history.runtime import history_budget_for_runs, prepared_replay_measurement, scope_fork_from_warm_frame
from mindroom.history.storage import (
    read_scope_state,
    record_summary_usage,
    remove_history_of_redacted_events,
    set_pending_idle_compaction,
)
from mindroom.history.summarizer import Summarizer, SummaryModel
from mindroom.history.summary_call import CompactionSummaryIncompleteError, SummaryBudgetExceededError
from mindroom.history.summary_message import compaction_summary_message
from mindroom.history.tool_pruning import tier1_min_headroom
from mindroom.history.types import ConversationChangedError, PendingIdleCompaction, ScopeSummary, owner_scope
from mindroom.llm.errors import ProviderError
from mindroom.llm.prompt_cache import prompt_activity_window
from mindroom.llm.provider import ModelRequest, answering_identity
from mindroom.llm.runs import RunStatus
from mindroom.logging_config import get_logger
from mindroom.model_usage import message_context_tokens
from mindroom.native_compaction import native_checkpoint_id
from mindroom.providers.identity import model_identity
from mindroom.providers.prompt_cache_policy import configured_prompt_cache_policy
from mindroom.run_metadata_keys import (
    AI_RUN_METADATA_KEY,
    AUTOMATION_ORIGIN_RUN_METADATA_KEY,
    PREPARED_HISTORY_MODEL_RUN_METADATA_KEY,
    SCHEDULED_HISTORY_LIMIT_RUN_METADATA_KEY,
    SCHEDULED_TASK_ID_RUN_METADATA_KEY,
    TURN_INTENT_RUN_METADATA_KEY,
)
from mindroom.session_storage.lanes import run_session_storage_operation
from mindroom.turn_origin import TurnIntent

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Iterable, Iterator, Mapping, Sequence

    from mindroom.config.main import Config
    from mindroom.config.models import IdleCompactionConfig, ModelConfig
    from mindroom.history.session_context import ScopeSessionContext
    from mindroom.history.summarizer import SummaryChunk
    from mindroom.history.summary_call import SummaryUsageRecorder
    from mindroom.history.summary_fork import SummaryFork
    from mindroom.history.types import (
        CompactionOutcome,
        HistoryPreparationInputs,
        ResolvedHistoryExecutionPlan,
        ResolvedHistorySettings,
    )
    from mindroom.llm.messages import Message
    from mindroom.llm.prompt_cache import PromptCachePolicy
    from mindroom.llm.provider import ModelIdentity, ModelProvider
    from mindroom.llm.runs import AnyRunRecord
    from mindroom.llm.usage import MessageMetrics, ProviderCall
    from mindroom.session_storage.store import ConversationStore
    from mindroom.session_storage.types import ConversationSession

__all__ = [
    "compact_idle_scope",
    "fast_below_idle_threshold",
    "idle_compaction_window",
    "idle_policy_eligible",
    "idle_scheduled_history_limit",
    "idle_session_blocked",
    "latest_idle_answer",
    "resolve_idle_compaction_threshold",
    "resolve_idle_prompt_cache_policy",
]

logger = get_logger(__name__)
_PLAIN_ANSWER_WRAPPER_BYTES = 128  # Heuristic allowance for the serialized reply envelope.


def idle_session_blocked(session: ConversationSession) -> bool:
    """Keep idle compaction out of persisted forced-compaction and paused approval work."""
    return read_scope_state(session).force_compact_before_next_run or any(
        run.status is RunStatus.paused for run in session.runs
    )


def resolve_idle_compaction_threshold(
    plan: ResolvedHistoryExecutionPlan,
    idle_config: IdleCompactionConfig,
) -> int | None:
    """Resolve the idle threshold when the conversation's warm connection can summarize its history."""
    if not plan.can_summarize_on_active_connection:
        return None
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


def latest_idle_answer(visible_runs: Sequence[AnyRunRecord]) -> tuple[str, str | None, Message] | None:
    """Return the newest stored assistant answer with its run ID and owning user."""
    return next(
        (
            (run.run_id, run.user_id, message)
            for run in reversed(visible_runs)
            for message in reversed(run.messages)
            if message.role == "assistant" and not message.from_history
        ),
        None,
    )


def idle_scheduled_history_limit(runs: Sequence[AnyRunRecord], answer_run_id: str) -> int | None:
    """Return the trusted schedule limit of the stored answer, if available."""
    metadata = next((run.metadata or {} for run in reversed(runs) if run.run_id == answer_run_id), {})
    if (limit := _scheduled_history_limit(metadata)) is not None:
        return limit
    # Older records cannot distinguish zero from a positive cap exhausted by unseen thread context.
    match metadata.get(AI_RUN_METADATA_KEY):
        case {"compaction": {"reason": "scheduled_history_disabled"}}:
            return 0
    return None


def _scheduled_history_limit(metadata: Mapping[str, object]) -> int | None:
    limit = metadata.get(SCHEDULED_HISTORY_LIMIT_RUN_METADATA_KEY)
    return limit if type(limit) is int and limit >= 0 else None


def _cold_retained_runs(newest_first: Iterable[AnyRunRecord], scheduled_limit: int) -> list[AnyRunRecord]:
    messages_needed = max(1, scheduled_limit)
    retained = []
    for run in newest_first:
        retained.append(run)
        messages_needed -= sum(not message.is_turn_context for message in run.messages)
        if messages_needed <= 0:
            break
    retained.reverse()
    return retained


def _wire_text_bound(value: object) -> int:
    return len(json.dumps(value, ensure_ascii=True)) + _PLAIN_ANSWER_WRAPPER_BYTES


def _scheduled_tail_bound(
    session: ConversationSession,
    history_settings: ResolvedHistorySettings,
    limit: int,
) -> int | None:
    # The next capped tail can include the latest answer, which was not in the previous request's replay estimate.
    # Bound serialized text across tokenizers, but don't guess how a different provider counts attachments.
    tail = prompt_visible_history(session, history_settings, max_messages=limit)
    if any(m.images or m.audio or m.videos or m.files for m in tail):
        return None
    return sum(
        _wire_text_bound((m.content, m.tool_calls, m.provider_data, m.reasoning_content, m.redacted_reasoning_content))
        for m in tail
    )


def _prepared_alias(metadata: Mapping[str, object], answering_alias: str | None) -> str | None:
    prepared = metadata.get(PREPARED_HISTORY_MODEL_RUN_METADATA_KEY)
    return prepared if isinstance(prepared, str) else answering_alias


def _replay_fit_headroom(trigger: int, limit: int, static_tokens: int) -> int:
    # Foreground treats a soft trigger the static prompt already reaches as unreachable.
    return (min(trigger, limit) if static_tokens < trigger else limit) - static_tokens


def _observed_replay_budgets(  # noqa: C901 - one pass across ordinary, modern scheduled and legacy measurements
    storage: ConversationStore,
    session: ConversationSession,
    inputs: HistoryPreparationInputs,
    config: Config,
) -> tuple[int, dict[int | None, int]]:
    # A fold hides payloads from replay, not the routes that will consume the next summary.
    plan = inputs.execution_plan
    limit = plan.limit_tokens
    assert limit is not None
    ordinary_budget = limit
    budgets: dict[tuple[int, str | None, str | None], dict[tuple[int, int], int]] = {}
    headrooms: dict[int | None, int] = {}

    def bound(cap: int | None, available: int) -> None:
        headrooms[cap] = min(headrooms.get(cap, available), available)

    for answering_alias, metadata in storage.replay_run_metadata(session.session_id, owner_scope(session)):
        cap = _scheduled_history_limit(metadata)
        if cap == 0 or (cap is None and SCHEDULED_HISTORY_LIMIT_RUN_METADATA_KEY in metadata):
            continue
        alias = _prepared_alias(metadata, answering_alias)
        windows = None
        if cap is not None:
            task = metadata.get(SCHEDULED_TASK_ID_RUN_METADATA_KEY)
            task_id = task if isinstance(task, str) else None
            if answering_alias is not None and answering_alias != alias:
                # The answering fallback also replays the summary, but this run did not measure its budget.
                budgets.setdefault((cap, answering_alias, task_id), {})
            windows = budgets.setdefault((cap, alias, task_id), {})
        if (measurement := prepared_replay_measurement(metadata)) is None or (
            reason := measurement[2].get("reason")
        ) == "scheduled_history_disabled":
            continue
        static, history, decision = measurement
        replay = decision.get("replay_plan")
        mode = replay.get("mode") if isinstance(replay, dict) else None
        intent = metadata.get(TURN_INTENT_RUN_METADATA_KEY)
        scheduled = (
            windows is not None
            or intent == TurnIntent.SCHEDULED_FIRE
            or metadata.get(AUTOMATION_ORIGIN_RUN_METADATA_KEY) in (SCHEDULED_SOURCE_KIND, SILENT_SCHEDULE_SOURCE_KIND)
        )
        if (
            not scheduled
            and alias == plan.active_model_name
            and (mode not in ("limited", "disabled") or (isinstance(intent, str) and intent in TurnIntent))
        ):
            ordinary_budget = max(0, limit - static)
        if not scheduled or mode not in ("configured", "limited", "disabled"):
            continue
        trigger, input_limit = decision.get("trigger_tokens"), decision.get("limit_tokens")
        if (
            windows is not None
            and type(trigger) is int
            and trigger > 0
            and type(input_limit) is int
            and input_limit > 0
            and reason != "missing_session"
        ):
            windows[trigger, input_limit] = _replay_fit_headroom(trigger, input_limit, static)
        # LEGACY_COMPAT: Scheduled runs through v2026.12.709 did not persist their numeric raw cap.
        # Uncapped and cap-unknown schedules only constrain the mandatory summary; raw history can be trimmed.
        # Coverage: tests/test_idle_compaction.py::test_cold_idle_keeps_the_smaller_schedules_next_tick_within_budget
        elif windows is None and isinstance(reason, str) and reason:
            if reason == "missing_session":
                # Legacy positive caps can stamp a first-use plan as limited, but never as disabled.
                input_limit = (
                    resolve_history_preparation_inputs(
                        config=config,
                        history_settings=inputs.history_settings,
                        active_model_name=alias,
                    ).execution_plan.limit_tokens
                    if mode != "disabled"
                    and history == 0
                    and not any(key in decision for key in ("request_tokens", "trigger_tokens", "limit_tokens"))
                    and alias is not None
                    and alias in config.models
                    else None
                )
            if type(input_limit) is int and input_limit > 0:
                bound(None, max(0, input_limit - static))
    for (cap, *_), windows in budgets.items():
        bound(cap, min(windows.values(), default=0))
    return ordinary_budget, headrooms


def _scheduled_summary_headroom(
    session: ConversationSession,
    history_settings: ResolvedHistorySettings,
    budgets: Mapping[int | None, int],
) -> int:
    headrooms = []
    for cap, budget in budgets.items():
        tail = 0 if cap is None else _scheduled_tail_bound(session, history_settings, cap)
        headrooms.append(budget - tail if tail is not None else 0)
    return min(headrooms)


def _scheduled_summary_bound(summary: str) -> int:
    return _wire_text_bound(compaction_summary_message(summary, run_local=False).content)


def _validate_scheduled_summary(chunk: SummaryChunk, headroom: int) -> None:
    if _scheduled_summary_bound(chunk.summary) > headroom:
        msg = "The summary and post-chunk tail may exceed a capped schedule's replay budget."
        raise SummaryBudgetExceededError(msg)


def _idle_timing(
    updated_at: float,
    answer: Message,
    now: float,
) -> tuple[float | None, float | None]:
    if (window := prompt_activity_window(answer)) is None:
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
) -> tuple[float, float] | None:
    """Return the planned fire time and conservative cache expiry, if there is room for a warm attempt."""
    if not idle_policy_eligible(policy, idle_seconds_override):
        return None
    assert policy is not None
    anchor = latest_idle_answer(visible_runs)
    if anchor is None or (window := prompt_activity_window(anchor[2])) is None:
        return None
    earliest, latest = window
    ttl = policy.warm_ttl_seconds
    quiet_since = max(float(updated_at), latest)
    expires = earliest + ttl
    lead = min(300, ttl * 0.15)
    min_quiet = min(30, ttl * 0.2)
    headroom = min(15, ttl * 0.1)
    fire_at = (
        quiet_since + idle_seconds_override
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
    # Limited diagnostics do not establish a whole-history usage anchor for this shortcut.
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
    wire_bound = _wire_text_bound(text)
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


async def compact_idle_scope(  # noqa: C901, PLR0911, PLR0915 - shared reporting for warm and cold paths
    context: ScopeSessionContext,
    inputs: HistoryPreparationInputs,
    model: ModelProvider,
    config: Config,
    *,
    idle_threshold: int | None,
    cold_summarizer: Callable[[SummaryUsageRecorder], Awaitable[Summarizer]] | None = None,
    before_request: Callable[[], None] | None = None,
    redactions: Callable[[tuple[str, ...]], Awaitable[Mapping[str, str | None]]] | None = None,
    on_dispatch: Callable[[], None] | None = None,
    on_commit: Callable[[], None] | None = None,
    clock: Callable[[], float] = time.time,
) -> CompactionOutcome | Literal["warm_miss"] | None:
    """Compact warm or cold history; report a warm miss only when no warm request was made."""
    storage, session, plan = context.storage, context.session, inputs.execution_plan
    if session is None or idle_session_blocked(session):
        return None
    runs = scope_visible_runs(session)
    if (anchor := latest_idle_answer(runs)) is None:
        return None
    _, requester_id, answer = anchor
    started_wall, started_mono = clock(), time.monotonic()
    timing = _idle_timing(session.updated_at, answer, started_wall)
    idle_elapsed_s, cache_age_s = timing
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
        await record_summary_usage(
            identity,
            usage,
            storage=storage,
            session_id=session.session_id,
            requester_id=requester_id,
            provider_calls=provider_calls,
        )

    async def persist_pending_marker(outcome: CompactionOutcome) -> CompactionOutcome:
        checkpoint = outcome.native_checkpoint_anchor
        if checkpoint is None and outcome.summary_row_id is None:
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
            summary_row_id=outcome.summary_row_id,
            checkpoint_message_id=checkpoint.message_id if checkpoint is not None else None,
            checkpoint_route=checkpoint.route if checkpoint is not None else None,
        )

        def persist(opened: ConversationStore) -> bool:
            if not pending_idle_compaction_is_current(opened, session, pending):
                return False
            set_pending_idle_compaction(opened, session=session, pending=pending)
            return True

        try:
            current = await run_session_storage_operation(lambda: storage, persist, session_id=session.session_id)
            if not current and idle_threshold is None:
                return outcome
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

    compact_text = partial(
        compact_scope_history,
        storage=storage,
        session=session,
        mode="auto",
        kind="idle",
        replay_window_tokens=plan.replay_window_tokens,
        progress=None,
        complete=persist_pending_marker,
        model=model,
        on_commit=on_commit,
    )

    if idle_threshold is not None:
        fork = await scope_fork_from_warm_frame(context, inputs, model=model, config=config, runs=runs, fork_only=True)
        if fork is None:
            return "warm_miss"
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
            return "warm_miss"
        terminal_warm = False
        original_send = fork.request.on_send

        async def dispatch(body: Mapping[str, object]) -> None:
            nonlocal terminal_warm
            await original_send(body)
            if on_dispatch is not None:
                on_dispatch()
            terminal_warm = True

        fork = replace(fork, request=replace(fork.request, on_send=dispatch))
        before, cap, request_tokens, static_tokens, history_budget = budget
        if fork.request.native_compaction is not None and model.capabilities.native_compaction_on_demand:
            try:
                outcome = await compact_native_scope(
                    context,
                    plan,
                    fork,
                    runs,
                    before_tokens=request_tokens,
                    threshold_tokens=idle_threshold,
                    warm_clock=clock,
                    before_request=before_request,
                    on_usage=on_usage,
                    complete=persist_pending_marker,
                    max_after_tokens=static_tokens + cap,
                    on_commit=on_commit,
                )
            except (ProviderError, TimeoutError, CompactionSummaryIncompleteError) as error:
                logger.debug("Idle native checkpoint unavailable", error_type=type(error).__name__)
                outcome, terminal_warm = None, True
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
        else:
            idle = inputs.history_settings.compaction_config.idle
            ordinary_budget, schedules = (
                await asyncio.to_thread(_observed_replay_budgets, storage, session, inputs, config)
                if idle is not None and idle.allow_cold and plan.limit_tokens is not None
                else (cap, {})
            )
            # The warm text fork folds the whole proven prefix, leaving no raw tail to charge.
            headroom = min(schedules.values(), default=cap)
            outcome = await compact_text(
                summarizer=Summarizer(
                    model=SummaryModel(model, plan.active_model_name, fork.input_limit_tokens),
                    prompt=config.get_prompt("COMPACTION_SUMMARY_PROMPT"),
                    timeout_seconds=plan.compaction_timeout_seconds,
                    history_settings=inputs.history_settings,
                    session_id=session.session_id,
                    scope=owner_scope(session),
                    on_usage=on_usage,
                    before_request=before_request,
                    clock=clock,
                ),
                threshold_tokens=idle_threshold,
                available_history_budget=history_budget,
                max_summary_tokens=min(cap, ordinary_budget, headroom),
                before_tokens=before,
                fork=fork,
                validate_chunk=partial(_validate_scheduled_summary, headroom=headroom) if schedules else None,
            )
        return outcome if outcome is not None or terminal_warm else "warm_miss"

    trigger, limit = plan.trigger_tokens, plan.limit_tokens
    estimate = partial(estimate_prompt_visible_history_tokens, history_settings=inputs.history_settings, model=model)
    before = None
    if (
        cold_summarizer is None
        or not plan.text_compaction_available
        or trigger is None
        or limit is None
        # Canonical replay can rule out debt without looking up folded measurements.
        or (
            model.native_history_route is None
            and (before := await asyncio.to_thread(estimate, session=session)) <= trigger
        )
    ):
        return None
    history_budget, budgets = await asyncio.to_thread(_observed_replay_budgets, storage, session, inputs, config)
    static_tokens = limit - history_budget

    def estimate_replay(projected: ConversationSession, visible: Sequence[AnyRunRecord]) -> int:
        native = configure_native_history(
            model,
            plan=plan,
            history_settings=inputs.history_settings,
            session=projected,
            allowed=True,
            runs=visible,
            static_tokens=static_tokens,
        )
        return estimate(session=projected, template=with_native_history(ModelRequest(messages=()), native))

    before = before if before is not None else await asyncio.to_thread(estimate_replay, session, runs)
    if before <= trigger:
        return None

    scheduled_limit = max((cap for cap in budgets if cap is not None), default=0)
    summary_and_tail_budget = _replay_fit_headroom(trigger, limit, static_tokens)

    def choose_suffix() -> tuple[int, int] | None:
        wide = len(_cold_retained_runs(reversed(runs), scheduled_limit))
        for keep in dict.fromkeys((wide, 1)):
            if keep >= len(runs):
                continue
            retained = replace(session, runs=runs[-keep:], summary=None)
            cap = min(summary_and_tail_budget - estimate(session=retained), limit // 2)
            if budgets:
                headroom = _scheduled_summary_headroom(retained, inputs.history_settings, budgets)
                if headroom <= _scheduled_summary_bound(""):
                    continue
                cap = min(cap, headroom)
            if cap > 0:
                return keep, cap
        return None

    chosen = await asyncio.to_thread(choose_suffix)
    if chosen is None:
        logger.info(
            "Idle compaction skipped",
            kind="idle",
            reason="no_foldable_prefix" if len(runs) < 2 else "insufficient_headroom",
            scope=owner_scope(session).key,
            session_id=session.session_id,
            threshold_tokens=trigger,
        )
        return None
    keep_recent_runs, cap = chosen

    scope = owner_scope(session)

    def validate_chunk(chunk: SummaryChunk) -> None:
        folded_through = chunk.included_runs[-1].run_id
        suffix = takewhile(lambda run: run.run_id != folded_through, reversed(session.runs))
        remaining: Iterator[AnyRunRecord] = (run for run in suffix if replays_in_scope(run, scope))
        if before <= history_budget:
            ordinary = list(remaining)
            ordinary.reverse()
            projected = replace(session, runs=ordinary, summary=ScopeSummary(chunk.summary, datetime.now(UTC)))
            if estimate_replay(projected, ordinary) > history_budget:
                msg = "The summary and post-chunk tail may exceed the ordinary reply's input limit."
                raise SummaryBudgetExceededError(msg)
            remaining = reversed(ordinary)
        if not budgets:
            return
        # Keep the backlog scan bounded for oversized scopes; the extra message prevents a false leading stem.
        retained = _cold_retained_runs(remaining, scheduled_limit + 1)
        headroom = _scheduled_summary_headroom(replace(session, runs=retained), inputs.history_settings, budgets)
        _validate_scheduled_summary(chunk, headroom)

    async def scrub_redactions() -> bool:
        return redactions is not None and bool(await remove_history_of_redacted_events(storage, session, redactions))

    async def cold_send(_body: Mapping[str, object]) -> None:
        if await scrub_redactions():
            raise ConversationChangedError
        if on_dispatch is not None:
            on_dispatch()
        elif before_request is not None:
            before_request()

    return await compact_text(
        summarizer=replace(await cold_summarizer(on_usage), before_request=before_request, on_send=cold_send),
        threshold_tokens=trigger,
        available_history_budget=history_budget,
        max_summary_tokens=cap,
        before_tokens=before,
        keep_recent_runs=keep_recent_runs,
        validate_chunk=validate_chunk if budgets or before <= history_budget else None,
        scrub_redactions=scrub_redactions if redactions is not None else None,
    )
