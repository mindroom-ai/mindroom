"""Shared history budgeting and compaction-trigger policy."""

from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING

from mindroom.history.types import (
    COMPACTION_SUMMARY_MIN_INPUT_TOKENS,
    COMPACTION_SUMMARY_RETRY_FLOOR_TOKENS,
    CompactionAvailabilityReason,
    CompactionDecision,
    CompactionFallbackCandidate,
    HistoryPreparationInputs,
    ResolvedHistoryExecutionPlan,
    ResolvedHistorySettings,
)
from mindroom.providers.claude_code.settings import ClaudeCodeTarget, configured_profile
from mindroom.providers.names import provider_route

if TYPE_CHECKING:
    from mindroom.config.main import Config
    from mindroom.config.models import CompactionConfig, ModelConfig

__all__ = [
    "classify_compaction_decision",
    "describe_compaction_unavailability",
    "fork_input_limit_tokens",
    "resolve_history_preparation_inputs",
    "same_compaction_connection",
    "static_compaction_fallbacks",
]


def _compaction_input_budget(
    context_window: int,
    *,
    reserve_tokens: int,
    prompt_overhead_tokens: int = 2000,
    safety_margin_ratio: float = 0.10,
) -> int:
    """Compute the max input tokens available for a compaction summary request.

    Subtracts output reserve, prompt overhead (system prompt + response format),
    and a safety margin from the compaction model's context window.
    """
    safety = int(context_window * safety_margin_ratio)
    budget = context_window - reserve_tokens - prompt_overhead_tokens - safety
    return max(0, budget)


def _resolve_history_execution_plan(
    *,
    config: Config,
    history_settings: ResolvedHistorySettings,
    active_model_name: str,
    active_context_window: int | None = None,
    pin_active_context_window: bool = False,
    active_config: Config | None = None,
) -> ResolvedHistoryExecutionPlan:
    """Resolve all history-budget policy for one run scope in one place.

    Its budgets bound a whole request, the system prompt, tools, history, and turn together, as providers report one.
    """
    compaction_config = history_settings.compaction_config
    active_config = active_config or config
    effective_active_window = (
        active_context_window
        if pin_active_context_window or active_context_window is not None
        else config.get_model_context_window(active_model_name)
    )
    compaction_model_name = compaction_config.model or active_model_name
    allow_active_connection = _same_compaction_connection(
        config,
        compaction_model_name,
        active_config,
        active_model_name,
    )
    compaction_context_window = config.get_model_context_window(compaction_model_name)
    if compaction_config.model is None and compaction_context_window is None:
        # Only the active model falls back to the runtime window; an explicit summary model has just its own.
        compaction_context_window = effective_active_window
    replay_window_tokens = _resolve_replay_window(
        active_context_window=effective_active_window,
        configured_replay_window=compaction_config.replay_window_tokens,
    )
    summary_input_budget_tokens, unavailable_reason = _resolve_summary_input_budget(
        compaction_context_window=compaction_context_window,
        reserve_tokens=compaction_config.reserve_tokens,
    )
    if compaction_config.model is None and not allow_active_connection:
        summary_input_budget_tokens, unavailable_reason = None, "active_connection_changed"
    threshold_tokens = None
    trigger_tokens = None
    limit_tokens = None
    if replay_window_tokens is not None:
        limit_tokens = _context_budget_after_reserve(replay_window_tokens, compaction_config.reserve_tokens)
        # Without automatic compaction nothing compacts at the trigger, so a request fits the limit.
        trigger_tokens = limit_tokens
        if history_settings.automatic_compaction:
            threshold_tokens = _resolve_effective_compaction_threshold(compaction_config, replay_window_tokens)
            trigger_tokens = min(threshold_tokens, limit_tokens)

    fit_window = effective_active_window if effective_active_window is not None else replay_window_tokens
    fit_limit_tokens = (
        _context_budget_after_reserve(fit_window, compaction_config.reserve_tokens) if fit_window is not None else None
    )

    return ResolvedHistoryExecutionPlan(
        automatic_compaction=history_settings.automatic_compaction,
        text_compaction_available=unavailable_reason is None,
        explicit_compaction_model=compaction_config.model is not None,
        compaction_model_name=compaction_model_name,
        replay_window_tokens=replay_window_tokens,
        trigger_threshold_tokens=threshold_tokens,
        reserve_tokens=compaction_config.reserve_tokens,
        trigger_tokens=trigger_tokens,
        limit_tokens=limit_tokens,
        summary_input_budget_tokens=summary_input_budget_tokens,
        compaction_timeout_seconds=compaction_config.timeout_seconds,
        unavailable_reason=unavailable_reason,
        compaction_fallbacks=_resolve_compaction_fallbacks(
            config,
            compaction_config,
            compaction_model_name,
            active_model_name,
            effective_active_window,
            active_config,
            allow_active_connection=allow_active_connection,
        ),
        compaction_context_window=compaction_context_window,
        active_model_name=active_model_name,
        fit_limit_tokens=fit_limit_tokens,
        active_context_window=effective_active_window,
        can_summarize_on_active_connection=allow_active_connection,
    )


def resolve_history_preparation_inputs(
    *,
    config: Config,
    history_settings: ResolvedHistorySettings,
    active_model_name: str,
    active_context_window: int | None = None,
    pin_active_context_window: bool = False,
    active_config: Config | None = None,
) -> HistoryPreparationInputs:
    """Resolve history policy for one run scope, optionally preserving even an unknown active window.

    On reload, ``active_config`` describes the turn's retained provider rather than the live routes in ``config``.
    """
    return HistoryPreparationInputs(
        history_settings=history_settings,
        execution_plan=_resolve_history_execution_plan(
            config=config,
            history_settings=history_settings,
            active_model_name=active_model_name,
            active_context_window=active_context_window,
            pin_active_context_window=pin_active_context_window,
            active_config=active_config,
        ),
    )


def classify_compaction_decision(  # noqa: PLR0911
    *,
    plan: ResolvedHistoryExecutionPlan,
    force_compact_before_next_run: bool,
    request_tokens: int,
    summary_request_tokens: int,
    allow_native_compaction: bool,
) -> CompactionDecision:
    """Classify compaction as none or required before the next reply, from its first request's size.

    Between the trigger and the limit, native provider compaction owns the history, so a run without an active native
    route (a text-only provider, or a scheduled run with a history limit) compacts at the trigger instead, unless the
    request would still reach the trigger with the summary as its only history (``summary_request_tokens``).
    """
    trigger = plan.trigger_tokens
    limit = plan.limit_tokens
    decision = partial(
        CompactionDecision,
        request_tokens=request_tokens,
        trigger_tokens=trigger,
        limit_tokens=limit,
    )

    if force_compact_before_next_run:
        if not plan.text_compaction_available:
            return decision(mode="none", reason="forced_unavailable")
        return decision(mode="required", reason="forced", target_tokens=limit)
    if not plan.automatic_compaction:
        return decision(mode="none", reason="auto_disabled")
    if not plan.text_compaction_available:
        return decision(mode="none", reason="compaction_unavailable")
    if trigger is None:
        return decision(mode="none", reason="missing_budget")
    if request_tokens <= trigger:
        return decision(mode="none", reason="under_trigger")
    if limit is not None and request_tokens > limit:
        return decision(mode="required", reason="request_exceeds_limit", target_tokens=limit)
    if not allow_native_compaction:
        # Compaction leaves the summary, so a trigger the request reaches with the summary alone (or one the static
        # prompt reaches) cannot be met and would rewrite the summary every reply.
        if summary_request_tokens >= trigger:
            return decision(mode="none", reason="trigger_unreachable")
        return decision(mode="required", reason="over_trigger_native_disabled", target_tokens=trigger)
    return decision(mode="none", reason="within_limit")


def describe_compaction_unavailability(plan: ResolvedHistoryExecutionPlan) -> str | None:
    """Return a short description for one unavailable text-compaction reason."""
    reason = plan.unavailable_reason
    if reason == "active_connection_changed":
        return "the live model's connection differs from the active turn's connection"
    if reason == "no_context_window":
        if plan.explicit_compaction_model:
            return "no context_window is configured on the selected compaction model"
        return "no context_window is configured on the active model"
    if reason == "non_positive_summary_input_budget":
        return "the active compaction model leaves no usable summary input budget after reserve and prompt overhead"
    if reason == "summary_input_budget_without_retry_headroom":
        return (
            "the summary input budget must exceed "
            f"{2 * COMPACTION_SUMMARY_RETRY_FLOOR_TOKENS:,} tokens to provide meaningful headroom "
            "for a smaller retry"
        )
    return None


def _resolve_summary_input_budget(
    *,
    compaction_context_window: int | None,
    reserve_tokens: int,
) -> tuple[int | None, CompactionAvailabilityReason | None]:
    """Resolve a summary budget large enough for the request envelope and one degradation retry.

    Summary input uses the selected compaction model's real context window.
    The smaller replay window controls persisted replay and trigger planning only.
    Plans require more than twice the shared retry floor so halving leaves a
    genuinely smaller target with room for the request envelope and run content.
    """
    if compaction_context_window is None:
        return None, "no_context_window"

    normalized_reserve_tokens = _normalize_compaction_budget_tokens(
        reserve_tokens,
        compaction_context_window,
    )
    summary_input_budget_tokens = _compaction_input_budget(
        compaction_context_window,
        reserve_tokens=normalized_reserve_tokens,
    )
    if summary_input_budget_tokens <= 0:
        return summary_input_budget_tokens, "non_positive_summary_input_budget"
    if summary_input_budget_tokens < COMPACTION_SUMMARY_MIN_INPUT_TOKENS:
        return summary_input_budget_tokens, "summary_input_budget_without_retry_headroom"
    return summary_input_budget_tokens, None


def _same_compaction_connection(config: Config, primary: str, active_config: Config, active: str) -> bool:
    """Compare the intended summary slot to the retained turn's slot, not to its possibly reloaded alias."""
    primary_alias = config.effective_model_reference(primary)[0]
    active_alias = active_config.effective_model_reference(active)[0]
    return same_compaction_connection(
        config.models.get(primary_alias),
        active_config.models.get(active_alias) or config.models.get(active_alias),
    )


def same_compaction_connection(summary: ModelConfig | None, active: ModelConfig | None) -> bool:
    """Allow implicit compaction routing only within the selected subscription connection."""
    summary_ultra = summary is not None and summary.uses_google_ai_ultra
    active_ultra = active is not None and active.uses_google_ai_ultra
    if summary_ultra != active_ultra:
        return False
    summary_slot = summary.codex_connection if summary is not None else None
    active_slot = active.codex_connection if active is not None else None
    summary_guarded = summary is not None and summary.requires_included_usage
    active_guarded = active is not None and active.requires_included_usage
    if summary_slot != active_slot or summary_guarded != active_guarded:
        return False
    claude = [
        model for model in (summary, active) if model is not None and provider_route(model.provider) == "claude_code"
    ]
    if any(configured_profile(model.extra_kwargs) is not None for model in claude):
        return len(claude) == 2 and (
            ClaudeCodeTarget.resolve(claude[0].extra_kwargs).scope_key
            == ClaudeCodeTarget.resolve(claude[1].extra_kwargs).scope_key
        )
    return True


def static_compaction_fallbacks(
    config: Config,
    compaction: CompactionConfig,
    primary: str,
    active: str,
) -> tuple[str, ...]:
    """List compaction fallback references that fit the configured summary budget, without live eligibility checks."""
    candidates = _resolve_compaction_fallbacks(
        config,
        compaction,
        primary,
        active,
        config.get_model_context_window(active),
        config,
        allow_active_connection=_same_compaction_connection(config, primary, config, active),
    )
    return tuple(candidate.model_name for candidate in candidates)


def _resolve_compaction_fallbacks(
    config: Config,
    compaction: CompactionConfig,
    primary: str,
    active: str,
    active_context_window: int | None,
    active_config: Config,
    *,
    allow_active_connection: bool,
) -> tuple[CompactionFallbackCandidate, ...]:
    pinned = active_config.models.get(active)
    refs = config.fallback_references(primary) if primary in config.models else []
    active_reference = active_config.effective_model_reference(active)
    bound_name: str | None = active
    for name in (primary, *refs):
        equivalent = config.effective_model_reference(name) == active_reference
        if name != active and not equivalent:
            continue
        # Keep the authored position, but don't reuse the turn's provider for a changed route.
        live = config.models.get(name)
        bound_name = (
            name
            if equivalent
            and pinned is not None
            and live is not None
            and pinned.configured_destination() == live.configured_destination()
            else None
        )
        break
    else:
        if allow_active_connection:
            # Only the same connection may use the retained active route as an implicit last resort.
            refs.append(active)
    candidates = []
    for name in refs:
        use_bound_route = name == bound_name
        budget, reason = _resolve_summary_input_budget(
            compaction_context_window=active_context_window
            if use_bound_route
            else config.get_model_context_window(name),
            reserve_tokens=compaction.reserve_tokens,
        )
        if budget is not None and reason is None:
            candidates.append(CompactionFallbackCandidate(name, budget, use_bound_active_route=use_bound_route))
    return tuple(candidates)


def _context_budget_after_reserve(context_window_tokens: int, reserve_tokens: int) -> int:
    """Return the usable context budget after the clamped reserve."""
    normalized_reserve_tokens = _normalize_compaction_budget_tokens(reserve_tokens, context_window_tokens)
    return max(0, context_window_tokens - normalized_reserve_tokens)


def fork_input_limit_tokens(context_window: int, reserve_tokens: int) -> int:
    """Return the max input tokens for a cache-warm fork request, or 0 for non-positive windows."""
    if context_window <= 0:
        return 0
    effective_reserve = max(reserve_tokens, min(4_096, context_window // 2))
    fit_limit = _context_budget_after_reserve(context_window, effective_reserve)
    safety_margin = min(4_096, context_window // 50)
    return max(0, fit_limit - safety_margin)


def _resolve_replay_window(
    *,
    active_context_window: int | None,
    configured_replay_window: int | None,
) -> int | None:
    """Cap persisted replay without changing the provider's real context window."""
    if configured_replay_window is None:
        return active_context_window
    if active_context_window is None:
        return configured_replay_window
    return min(active_context_window, configured_replay_window)


def _resolve_effective_compaction_threshold(compaction_config: CompactionConfig, replay_window_tokens: int) -> int:
    """Resolve the soft replay trigger budget in tokens."""
    threshold_tokens = compaction_config.threshold_tokens
    if threshold_tokens is not None:
        return threshold_tokens
    threshold_percent = compaction_config.threshold_percent
    if threshold_percent is not None:
        return int(replay_window_tokens * threshold_percent)
    return int(replay_window_tokens * 0.8)


def _normalize_compaction_budget_tokens(tokens: int, context_window: int) -> int:
    """Clamp one compaction knob against half of the available model window."""
    if context_window <= 0:
        return tokens
    return min(tokens, context_window // 2)
