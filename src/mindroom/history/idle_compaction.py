"""Cache- and spend-aware policy for compacting an idle conversation's stored history."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from mindroom.ai_run_metadata import prepared_context_tokens_from_metadata
from mindroom.constants import PROMPT_CACHE_IDLE_SECONDS
from mindroom.history.compaction import compact_scope_history, scope_usage_recorder
from mindroom.history.replay import estimate_prompt_visible_history_tokens, estimate_summary_tokens, scope_visible_runs
from mindroom.history.runtime import extract_last_static_tokens, scope_fork_from_warm_frame, summary_cap_for_runs
from mindroom.history.storage import read_scope_state
from mindroom.history.summarizer import load_summarizer
from mindroom.history.tool_pruning import PRUNED_TOOL_OUTPUT_VERSION, select_cold_turn_prune_ids, tier1_min_headroom
from mindroom.history.types import owner_scope, with_pruned_tool_outputs
from mindroom.llm.prompt_cache import PromptCachePolicy, assess_idle_prompt_cache, prompt_activity_window
from mindroom.llm.provider import answering_identity
from mindroom.llm.runs import RunStatus
from mindroom.model_usage import message_context_tokens
from mindroom.providers.identity import model_identity
from mindroom.providers.prompt_cache_policy import configured_prompt_cache_policy

if TYPE_CHECKING:
    from collections.abc import Sequence

    from mindroom.config.main import Config
    from mindroom.config.models import IdleCompactionConfig, ModelConfig
    from mindroom.constants import RuntimePaths
    from mindroom.history.compaction import CompactionCommitGuard
    from mindroom.history.session_context import ScopeSessionContext
    from mindroom.history.types import CompactionOutcome, HistoryPreparationInputs, ResolvedHistoryExecutionPlan
    from mindroom.llm.prompt_cache import PromptCacheState
    from mindroom.llm.provider import ModelIdentity, ModelProvider
    from mindroom.llm.runs import AnyRunRecord
    from mindroom.session_storage.types import ConversationSession


@dataclass(frozen=True, slots=True)
class IdleCandidateDecision:
    """Whether a loaded conversation warrants a provider summary call, and the budgets used to decide."""

    qualifies: bool
    reason: str
    idle_threshold_tokens: int | None = None
    effective_context_tokens: int | None = None
    history_tokens: int | None = None
    uncompacted_tokens: int | None = None
    max_summary_tokens: int | None = None
    cache_is_cold: bool = True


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


def resolve_idle_prompt_cache_policy(
    config: Config,
    model_name: str,
    idle_config: IdleCompactionConfig,
) -> PromptCachePolicy:
    """Get the configured cache bounds without opening a provider, or the quiet window for an uncached route."""
    model_config = config.models.get(model_name)
    policy = configured_prompt_cache_policy(model_config) if model_config is not None else None
    threshold = float(idle_config.idle_seconds or PROMPT_CACHE_IDLE_SECONDS)
    return policy or PromptCachePolicy(warm_ttl_seconds=threshold, cold_ttl_seconds=threshold)


def latest_assistant_touch(visible_runs: Sequence[AnyRunRecord]) -> float | None:
    """Return the newest possible cache touch from an assistant response."""
    return max(
        (
            window[1]
            for run in visible_runs
            for message in run.messages
            if message.role == "assistant" and not message.from_history and (window := prompt_activity_window(message))
        ),
        default=None,
    )


def assess_conversation_quietness(
    updated_at: int,
    visible_runs: Sequence[AnyRunRecord],
    *,
    policy: PromptCachePolicy,
    idle_seconds_override: int | None,
    now: float,
) -> tuple[bool, PromptCacheState]:
    """Use the latest storage or assistant activity for quietness, keeping cache warmth distinct on cached routes."""
    touched = max(float(updated_at), latest_assistant_touch(visible_runs) or 0.0)
    cache = assess_idle_prompt_cache(policy, last_touched_at=touched, now=now)
    return (cache.is_cold if idle_seconds_override is None else now - touched >= idle_seconds_override), cache


def _reported_context_tokens(
    runs: Sequence[AnyRunRecord],
    identity: ModelIdentity,
    configured_provider: str | None,
) -> int | None:
    if not runs or (runs[-1].model, runs[-1].model_provider) != (identity.id, identity.provider):
        return None
    run = runs[-1]
    last = next((msg for msg in reversed(run.messages) if msg.role == "assistant" and not msg.from_history), None)
    if last is not None and answering_identity(last, identity) == identity:
        reported = message_context_tokens(
            last,
            provider=identity.provider,
            configured_provider=configured_provider,
            model_id=identity.id,
        )
        if reported is not None:
            return reported.tokens
    return prepared_context_tokens_from_metadata(run.metadata)


def reported_context_tokens_for_runs(
    visible_runs: Sequence[AnyRunRecord],
    *,
    model_config: ModelConfig | None,
) -> int | None:
    """Read the newest run's same-model reported context or its saved pre-flight estimate."""
    if model_config is None:
        return None
    return _reported_context_tokens(visible_runs, model_identity(model_config), model_config.provider)


def fast_below_idle_threshold(
    visible_runs: Sequence[AnyRunRecord],
    *,
    model_config: ModelConfig | None,
    idle_threshold: int,
) -> bool:
    """Reject a small latest context without initializing a provider or tokenizer."""
    reported = reported_context_tokens_for_runs(visible_runs, model_config=model_config)
    return reported is not None and reported < idle_threshold


async def evaluate_idle_candidate(
    *,
    session: ConversationSession,
    visible_runs: Sequence[AnyRunRecord],
    inputs: HistoryPreparationInputs,
    model: ModelProvider,
    model_config: ModelConfig | None,
    idle_config: IdleCompactionConfig,
    cache_is_cold: bool,
) -> IdleCandidateDecision:
    """Size the loaded candidate off the event loop and reject idle compaction with insufficient gain."""
    plan = inputs.execution_plan
    threshold = resolve_idle_compaction_threshold(plan, idle_config)
    if not inputs.history_settings.idle_compaction_enabled or not idle_config.enabled:
        reason = "disabled"
    elif threshold is None or not plan.text_compaction_available:
        reason = "unavailable"
    elif any(run.status is RunStatus.paused for run in session.runs):
        reason = "paused_run"
    elif read_scope_state(session).force_compact_before_next_run:
        reason = "forced_pending"
    elif not visible_runs:
        reason = "no_visible_runs"
    else:
        return await asyncio.to_thread(
            _size_candidate,
            session,
            visible_runs,
            inputs,
            model,
            model_config,
            threshold,
            cache_is_cold,
        )
    return IdleCandidateDecision(False, reason, cache_is_cold=cache_is_cold)


def _size_candidate(
    session: ConversationSession,
    runs: Sequence[AnyRunRecord],
    inputs: HistoryPreparationInputs,
    model: ModelProvider,
    model_config: ModelConfig | None,
    threshold: int,
    cache_is_cold: bool,
) -> IdleCandidateDecision:
    settings, limit, identity = inputs.history_settings, inputs.execution_plan.limit_tokens, model.identity
    history = estimate_prompt_visible_history_tokens(session=session, history_settings=settings, model=model)
    uncompacted = max(0, history - estimate_summary_tokens(session, model))
    reported = _reported_context_tokens(runs, identity, model_config.provider if model_config else None)
    effective = reported if reported is not None else extract_last_static_tokens(runs, identity) + history
    cap = summary_cap_for_runs(runs, limit, identity) if limit is not None else None
    min_gain = tier1_min_headroom(threshold)
    reason = "qualifies"
    if effective < threshold:
        reason = "below_threshold"
    elif uncompacted < min_gain:
        reason = "below_min_gain"
    elif cap == 0:
        reason = "no_summary_budget"
    elif cache_is_cold and settings.replays_whole_history and model.native_history_route is None:
        pruned = read_scope_state(session).pruned_tool_output_map()
        if ids := select_cold_turn_prune_ids(runs, already_pruned=pruned):
            marks = {**dict.fromkeys(ids, PRUNED_TOOL_OUTPUT_VERSION), **pruned}
            projected = replace(session, metadata=with_pruned_tool_outputs(session.metadata, marks))
            projected_tokens = estimate_prompt_visible_history_tokens(
                session=projected,
                history_settings=settings,
                model=model,
            )
            savings = max(0, history - projected_tokens)
            effective, uncompacted = max(0, effective - savings), max(0, uncompacted - savings)
            if effective < threshold:
                reason = "cold_pruning_sufficient"
            elif uncompacted < min_gain:
                reason = "below_min_gain"
    return IdleCandidateDecision(
        qualifies=reason == "qualifies",
        reason=reason,
        idle_threshold_tokens=threshold,
        effective_context_tokens=effective,
        history_tokens=history,
        uncompacted_tokens=uncompacted,
        max_summary_tokens=cap,
        cache_is_cold=cache_is_cold,
    )


async def _identity_complete(outcome: CompactionOutcome) -> CompactionOutcome:
    return outcome


async def compact_idle_scope(
    *,
    context: ScopeSessionContext,
    inputs: HistoryPreparationInputs,
    model: ModelProvider,
    config: Config,
    runtime_paths: RuntimePaths,
    decision: IdleCandidateDecision,
    guard_commit: CompactionCommitGuard,
) -> CompactionOutcome | None:
    """Compact the already-sized snapshot without a reply lifecycle, letting provider refusals propagate."""
    storage, session, plan = context.storage, context.session, inputs.execution_plan
    if session is None or not decision.qualifies:
        return None
    summarizer = await asyncio.to_thread(
        load_summarizer,
        plan,
        inputs.history_settings,
        config=config,
        runtime_paths=runtime_paths,
        session_id=session.session_id,
        scope=owner_scope(session),
        on_usage=scope_usage_recorder(storage, session.session_id),
    )
    fork = None
    if not decision.cache_is_cold:
        fork = await scope_fork_from_warm_frame(
            context,
            plan,
            model=model,
            config=config,
            runs=scope_visible_runs(session),
        )
    return await compact_scope_history(
        storage=storage,
        session=session,
        mode="auto",
        kind="idle",
        summarizer=summarizer,
        available_history_budget=decision.max_summary_tokens,
        max_summary_tokens=decision.max_summary_tokens,
        before_tokens=decision.history_tokens or 0,
        replay_window_tokens=plan.replay_window_tokens,
        threshold_tokens=decision.idle_threshold_tokens,
        progress=None,
        complete=_identity_complete,
        model=model,
        fork=fork,
        require_unmodified_tail=True,
        guard_commit=guard_commit,
    )
