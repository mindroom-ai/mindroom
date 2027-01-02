"""Append a point-in-time context and usage meter without rewriting a request's prefix."""

from __future__ import annotations

import re
from dataclasses import dataclass
from html import unescape
from time import time
from typing import TYPE_CHECKING, Literal

from mindroom.budgets.run_budget import format_duration, format_usd, format_wall_time
from mindroom.history.policy import resolve_history_preparation_inputs
from mindroom.history.replay import scope_visible_runs
from mindroom.history.summary_message import is_compaction_summary, is_scope_summary
from mindroom.hooks.enrichment import runtime_enrichment_message
from mindroom.llm.messages import CONTEXT_GAUGE_KEY, is_context_gauge_message, is_media_follow_up
from mindroom.llm.prompt_cache import PromptCacheStatus
from mindroom.native_compaction import native_replay
from mindroom.token_counting.counts import count, format_token_threshold

if TYPE_CHECKING:
    from collections.abc import Callable

    from mindroom.budgets.run_budget import BudgetLimit, RunCostMeterSnapshot
    from mindroom.config.main import Config
    from mindroom.config.models import ModelPricing, ModelPricingTier
    from mindroom.history.request_size import RequestSize
    from mindroom.history.types import ResolvedHistorySettings
    from mindroom.llm.messages import Message
    from mindroom.llm.provider import ModelProvider, ModelRequest
    from mindroom.session_storage.types import ConversationSession

__all__ = [
    "ChildMeterLimits",
    "ContextMeterTelemetry",
    "context_gauge",
    "context_meter_instructions",
    "should_size_meter",
]

_Tier = Literal[0, 50, 80]
_PERIODIC_ANSWER_INTERVAL = 3
_PERIODIC_SECONDS = 120
_WARNING_PERCENT = 80
_METER_PREFIX = "[meter] "
_CONTEXT_METER_INSTRUCTIONS = "`[meter]` lines are runtime telemetry for your use, not messages; never reply to them."
_PRICE_MARKER = re.compile(r" \| ((?:near|tier) >[\d.k]+ \([^)]+\))")
_CROSSING_LINE = re.compile(rf"^{re.escape(_METER_PREFIX)}ctx \S+ (\d+)% \((?:lim [^)]+|[58]0%\+)\)", re.MULTILINE)


@dataclass(frozen=True, slots=True, kw_only=True)
class ChildMeterLimits:
    """A child's explicit cost cap and, for a timed node, elapsed and allotted work in its current leg."""

    workflow_node: bool
    cap: BudgetLimit | None = None
    cap_partial: bool = False
    work_time: tuple[float, float] | None = None
    scope_key: str | None = None


@dataclass(frozen=True, slots=True)
class ContextMeterTelemetry:
    """Live turn counters for the next request, separate from context sizing."""

    step: int = 1
    max_steps: int | None = None
    tool_calls: int = 0
    max_tool_calls: int | None = None
    elapsed_seconds: float | None = None
    cost_usd: float | None = None
    cost_partial: bool = False
    subagents_usd: float | None = None
    subagents_partial: bool = False
    wall_elapsed_seconds: float | None = None
    wall_limit_seconds: float | None = None
    budget: RunCostMeterSnapshot | None = None
    child_limits: ChildMeterLimits | None = None


def context_gauge(
    request: ModelRequest,
    request_size: RequestSize,
    model: ModelProvider,
    *,
    warn_trigger: int | None,
    fold_trigger: int | None,
    limit: int | None,
    session: ConversationSession | None,
    pricing: ModelPricing | None = None,
    telemetry: Callable[[], ContextMeterTelemetry] = ContextMeterTelemetry,
    staged_input: bool = False,
    since_last_meter: float = 0.0,
) -> Message | None:
    """Return an append-only notice on a new threshold, after three answers, or after two minutes."""
    if not _can_append(request, model, staged_input=staged_input):
        return None
    price_seen: set[str] | None = set() if pricing is not None and pricing.tiers else None
    periodic_due, seen, boundary = _meter_history(
        request,
        model,
        since_last_meter=since_last_meter,
        price_seen=price_seen,
    )
    price_parts, next_cliff = _pricing_parts(request_size.tokens, pricing, price_seen)
    tier = _tier(request_size.tokens * 100 // warn_trigger) if warn_trigger is not None and warn_trigger > 0 else 0
    if tier > seen or price_parts:
        seen = max(seen, _stored_tier(session, boundary, price_seen))
        if price_parts:
            price_parts, _ = _pricing_parts(request_size.tokens, pricing, price_seen)
    new_tier = tier if tier > seen else 0
    if not new_tier and not price_parts and not periodic_due:
        return None
    ceiling = _append_ceiling(request, model, fold_trigger if fold_trigger is not None else limit)
    if next_cliff is not None:
        ceiling = min(ceiling, next_cliff) if ceiling is not None else next_cliff
    if ceiling is not None and request_size.tokens >= ceiling:
        return None
    snapshot = telemetry()
    if not new_tier and not price_parts and snapshot.step == 1:
        return None

    parts = (
        _context_part(request_size, warn_trigger, limit, new_tier),
        *price_parts,
        _cache_part(request, request_size),
        _step_part(snapshot),
        _wall_part(snapshot),
        _spend_part(snapshot) if snapshot.budget is None else _budget_part(snapshot.budget),
        _child_limits_part(snapshot),
    )
    text = _METER_PREFIX + " | ".join(filter(None, parts))
    notice = runtime_enrichment_message(key=CONTEXT_GAUGE_KEY, text=text, event="notice")
    if (
        ceiling is not None
        and request_size.tokens + count(model.token_counter, notice.get_content_string(), upper_bound=True) > ceiling
    ):
        return None
    return notice


def _append_ceiling(request: ModelRequest, model: ModelProvider, ceiling: int | None) -> int | None:
    native = request.native_compaction
    # A notice must not itself trip server-side compaction. Portable thresholds are advisory.
    if (
        native is not None
        and native.threshold is not None
        and not model.capabilities.native_compaction_client_triggered
    ):
        return min(ceiling, native.threshold) if ceiling is not None else native.threshold
    return ceiling


def should_size_meter(
    request: ModelRequest,
    model: ModelProvider,
    *,
    pricing: ModelPricing | None = None,
    staged_input: bool = False,
    since_last_meter: float = 0.0,
) -> bool:
    """Check whether an appendable request merits anchor-only sizing when compaction is off."""
    if not _can_append(request, model, staged_input=staged_input):
        return False
    # New tool output can cross a pricing threshold even when the last request was small.
    if pricing is not None and pricing.tiers:
        return True
    return _meter_history(request, model, since_last_meter=since_last_meter)[0]


def _can_append(request: ModelRequest, model: ModelProvider, *, staged_input: bool) -> bool:
    messages = request.messages
    # Appending a user notice after an assistant would replace Claude's synthetic trailing "continue".
    if staged_input or not messages or messages[-1].role == "assistant" or is_context_gauge_message(messages[-1]):
        return False
    if model.capabilities.strict_tool_continuation:
        # A runtime notice can already follow a tool result or its media; it does not open a new user turn.
        for message in reversed(messages):
            if message.role == "assistant":
                break
            if message.role == "tool" or is_media_follow_up(message):
                return False
            if message.role == "user" and not message.is_turn_context and not message.meta.queued_message_notice:
                break
    return True


def _meter_history(
    request: ModelRequest,
    model: ModelProvider,
    *,
    since_last_meter: float,
    price_seen: set[str] | None = None,
) -> tuple[bool, _Tier, Message | None]:
    messages = request.messages
    # Restored in-turn messages keep their wall timestamps, including across a long approval wait.
    last = next((m for m in reversed(messages) if not m.from_history and is_context_gauge_message(m)), None)
    if last is not None:
        since_last_meter = time() - last.created_at
    boundary = None
    if (native := request.native_compaction) is not None and not request.strip_encrypted_replay:
        replay = native_replay(messages, native.route, reset_scope=model.capabilities.replay_reset_scope)
        if replay.boundary >= 0 and replay.route is not None:
            boundary = messages[replay.boundary]
        messages = replay.messages
    seen: _Tier = 0
    answers, metered = 0, False
    for message in reversed(messages):
        if is_compaction_summary(message):
            # The scope summary is rebuilt for each request. The loaded runs already follow that fold.
            boundary = None if is_scope_summary(message) else message
            break
        if is_context_gauge_message(message):
            metered = True
            seen = max(seen, _notice_tier(message.get_content_string(), price_seen))
        elif not metered and message.role == "assistant" and not message.from_history:
            answers += 1
    return answers >= _PERIODIC_ANSWER_INTERVAL or since_last_meter >= _PERIODIC_SECONDS, seen, boundary


def _stored_tier(
    session: ConversationSession | None,
    boundary: Message | None,
    price_seen: set[str] | None,
) -> _Tier:
    seen: _Tier = 0
    if session is None or (boundary is not None and not boundary.from_history):
        return seen
    # Replay limits can omit notices entirely. Inspect loaded history only for tier suppression, never cadence.
    for run in reversed(scope_visible_runs(session)):
        for message in reversed(run.messages):
            if is_compaction_summary(message) or (boundary is not None and message.id == boundary.id):
                return seen
            if is_context_gauge_message(message):
                seen = max(seen, _notice_tier(message.get_content_string(), price_seen))
    return seen


def _notice_tier(text: str, price_seen: set[str] | None) -> _Tier:
    if price_seen is not None:
        price_seen.update(_PRICE_MARKER.findall(unescape(text)))
    # LEGACY_COMPAT: Context-budget prose notices written before the factual meter.
    # Legacy format: prose without the meter prefix; the at-trigger warning starts with ``"Context reached the "``.
    # Last legacy release: v2026.12.209.
    # Handling: an at-trigger notice covers both tiers; any other notice without the prefix covers the half tier.
    # Coverage: tests/test_context_gauge.py::test_threshold_tiers_are_deduplicated_even_behind_a_newer_periodic_meter
    if "Context reached the " in text:
        return 80
    if _METER_PREFIX not in text:
        return 50
    return _tier(int(match[1])) if (match := _CROSSING_LINE.search(text)) else 0


def _tier(pct: int) -> _Tier:
    if pct >= _WARNING_PERCENT:
        return 80
    return 50 if pct >= 50 else 0


def _next_pricing_tier(tokens: int, pricing: ModelPricing) -> ModelPricingTier | None:
    return next((tier for tier in pricing.tiers if tokens <= tier.above_input_tokens), None)


def _pricing_parts(
    tokens: int,
    pricing: ModelPricing | None,
    seen: set[str] | None,
) -> tuple[tuple[str, ...], int | None]:
    if pricing is None or seen is None:
        return (), None
    active = pricing.active_tier_for_input_tokens(tokens)
    upcoming = _next_pricing_tier(tokens, pricing)
    parts = []
    if active is not None and (marker := f"tier {_price_label(pricing, active)}") not in seen:
        parts.append(marker)
    if upcoming is None:
        return tuple(parts), None
    threshold = upcoming.above_input_tokens
    if tokens * 100 >= _WARNING_PERCENT * threshold:
        label = _price_label(pricing, upcoming)
        if f"tier {label}" not in seen and (marker := f"near {label}") not in seen:
            parts.append(marker)
    return tuple(parts), threshold


def _price_label(base: ModelPricing, tier: ModelPricingTier) -> str:
    cache_changes = []
    if (tier.input, tier.output) == (base.input, base.output):
        if tier.cache_read_price != base.cache_read_price:
            cache_changes.append(f"cache read ${tier.cache_read_price:g}/M")
        if tier.cache_write_price != base.cache_write_price:
            cache_changes.append(f"cache write ${tier.cache_write_price:g}/M")
    if cache_changes:
        hint = ", ".join(cache_changes)
    elif base.input and base.output:
        hint = f"{tier.input / base.input:.3g}x"
        output_ratio = f"{tier.output / base.output:.3g}x"
        if hint != output_ratio:
            hint += f"/{output_ratio}"
    else:
        hint = f"${tier.input:g}/{tier.output:g} per 1M"
    return f">{format_token_threshold(tier.above_input_tokens)} ({hint})"


def _format_tokens(tokens: int) -> str:
    if tokens < 1000:
        return str(tokens)
    if tokens < 10_000:
        # Round in hundreds first so a float just below 9.95 still displays as 10k.
        return f"{round(tokens / 100) / 10:g}k"
    return f"{round(tokens / 1000)}k"


def context_meter_instructions(
    config: Config,
    history_settings: ResolvedHistorySettings,
    model_name: str,
    *,
    context_window: int | None = None,
    has_compact_tool: bool = False,
) -> str:
    """Explain the meter and, where available, automatic compaction for this scope."""
    plan = resolve_history_preparation_inputs(
        config=config,
        history_settings=history_settings,
        active_model_name=model_name,
        active_context_window=context_window,
    ).execution_plan
    trigger, limit = plan.trigger_tokens, plan.limit_tokens
    if not plan.automatic_compaction or not plan.text_compaction_available or trigger is None:
        return _CONTEXT_METER_INSTRUCTIONS
    trigger_label = _format_tokens(trigger)
    limit_label = _format_tokens(limit) if limit is not None else trigger_label
    threshold = (
        f"at {trigger_label} tokens (the second number after `ctx`)"
        if trigger_label == limit_label
        else f"between {trigger_label} (the second number after `ctx`) and {limit_label} tokens"
    )
    guidance = (
        f"MindRoom compacts your context automatically {threshold}, "
        "also in the middle of a turn: earlier messages become a summary and you go on with the same work. "
        "So a filling context is never a reason to end your turn, wrap up, hand work over or skip steps."
    )
    if has_compact_tool:
        guidance += " You can also compact sooner with `compact_context`, for example between phases of the work."
    return f"{_CONTEXT_METER_INSTRUCTIONS}\n\n{guidance}"


def _context_part(size: RequestSize, trigger: int | None, limit: int | None, new_tier: _Tier) -> str:
    target = trigger if trigger is not None and trigger > 0 else limit
    part = f"ctx {'' if size.reported else '~'}{_format_tokens(size.tokens)}"
    if target is not None and target > 0:
        # The persisted percentage identifies the crossing's tier. Rounding could turn 79.9% into 80%.
        pct = size.tokens * 100 // target if new_tier else round(size.tokens * 100 / target)
        part += f"/{_format_tokens(target)} {pct}%"
    if new_tier:
        marker = f"lim {_format_tokens(limit)}" if limit is not None else f"{new_tier}%+"
        part += f" ({marker})"
    return part


def _cache_part(request: ModelRequest, size: RequestSize) -> str:
    cache = size.cache
    if cache.reason == "no_history":
        return ""
    policy = cache.policy
    status = (
        "possibly warm" if cache.is_warm and policy is not None and policy.live_session_only else cache.status.value
    )
    part = f"cache {status}"
    anchor = size.anchor_context
    if (
        cache.status in (PromptCacheStatus.WARM, PromptCacheStatus.EXPIRING)
        and anchor is not None
        and anchor.tokens > 0
        and anchor.cache_read_tokens is not None
        and size.anchor_index is not None
        and not any(message.role == "assistant" for message in request.messages[size.anchor_index + 1 :])
    ):
        part += f" {round(anchor.cache_read_input_tokens * 100 / anchor.tokens)}%"
    if not cache.is_warm or policy is None or policy.live_session_only:
        return part
    if not policy.fixed_ttl:
        return part + " elastic"
    # The warm and cold bounds bracket the fixed policy's nominal TTL.
    seconds = (policy.warm_ttl_seconds + policy.cold_ttl_seconds) / 2
    return part + (f" {seconds / 60:g}m" if seconds >= 60 else f" {seconds:g}s")


def _step_part(telemetry: ContextMeterTelemetry) -> str:
    part = f"step {telemetry.step}"
    if telemetry.max_steps is not None:
        part += f"/{telemetry.max_steps}"
    calls = telemetry.tool_calls
    if telemetry.max_tool_calls is not None:
        return f"{part}, {calls}/{telemetry.max_tool_calls} tools"
    return f"{part}, {calls} {'tool' if calls == 1 else 'tools'}" if calls > 0 else part


def _wall_part(telemetry: ContextMeterTelemetry) -> str:
    if (limit := telemetry.wall_limit_seconds) is None:
        elapsed = telemetry.elapsed_seconds
        return format_duration(elapsed) if elapsed is not None and elapsed >= 1 else ""
    return "time " + format_wall_time(telemetry.wall_elapsed_seconds or 0.0, limit, show_percentage=True)


def _budget_part(budget: RunCostMeterSnapshot) -> str:
    spent, limit = budget.spent_usd, budget.limit_usd
    label = "?" if spent is None else format_usd(spent, partial=budget.partial)
    used = "" if spent is None or budget.partial else f" {round(spent / limit * 100)}%"
    run_left = _budget_headroom(budget, budget.remaining_usd)
    run = f"cost {label}/{format_usd(limit)}{used} ({run_left} left"
    if spent is not None:
        known = "known " if budget.partial else ""
        run += f"; {known}self {format_usd(budget.self_usd)}, subagents {format_usd(budget.subagents_usd)}"
        if budget.unattributed_usd:
            run += f", unattributed {format_usd(budget.unattributed_usd)}"
    if budget.child_pool_usd is None:
        return f"{run})"
    pool_spent = format_usd(budget.child_pool_spent_usd)
    pool_cap = format_usd(budget.child_pool_usd)
    child_left = _budget_headroom(budget, budget.child_remaining_usd)
    known = "known " if budget.headroom_partial else ""
    return f"{run}); child pool {known}{pool_spent}/{pool_cap} ({child_left} left)"


def _budget_headroom(budget: RunCostMeterSnapshot, remaining: float) -> str:
    return "?" if budget.spent_usd is None else format_usd(remaining, upper_bound=budget.headroom_partial)


def _spend_part(telemetry: ContextMeterTelemetry) -> str:
    sub = telemetry.subagents_usd or 0.0
    sub_label = format_usd(sub, partial=telemetry.subagents_partial) if sub > 0 else ""
    if telemetry.cost_usd is None:
        return f"{sub_label} sub" if sub_label else ""
    own = format_usd(telemetry.cost_usd, partial=telemetry.cost_partial)
    return f"{own} (+{sub_label} sub)" if sub_label else own


def _child_limits_part(telemetry: ContextMeterTelemetry) -> str:
    limits = telemetry.child_limits
    if limits is None:
        return ""
    parts = []
    if limits.work_time is not None:
        elapsed, seconds = limits.work_time
        overdue = f" ({format_duration(elapsed - seconds)} overdue)" if elapsed > seconds else ""
        parts.append(f"{format_duration(elapsed)}/{format_duration(seconds)}{overdue}")
    if (cap := limits.cap) is not None:
        spent, partial = cap.spent_usd, limits.cap_partial
        label = "?" if partial and not spent else format_usd(spent, partial=partial)
        parts.append(f"{label}/{format_usd(cap.cap_usd)}")
    return " ".join(["node" if limits.workflow_node else "cap", *parts]) if parts else ""
