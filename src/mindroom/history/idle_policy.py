"""Choose one idle action without touching storage, provider clients, or the clock."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from typing import TYPE_CHECKING, Literal

from mindroom.history.idle_compaction import idle_compaction_window
from mindroom.llm.prompt_cache import prompt_activity_window
from mindroom.model_usage import message_context_tokens

if TYPE_CHECKING:
    from collections.abc import Sequence

    from mindroom.budgets.pricing import PricedModel
    from mindroom.config.models import IdleCompactionConfig, ModelConfig, PromptCacheKeepWarmConfig
    from mindroom.history.warm_frames import WarmCacheLease
    from mindroom.llm.messages import Message
    from mindroom.llm.prompt_cache import PromptCachePolicy
    from mindroom.llm.runs import AnyRunRecord

__all__ = ["IdleAction", "RefreshBudget", "plan_idle_action", "refresh_budget", "supports_refresh"]


@dataclass(frozen=True, slots=True)
class IdleAction:
    """The next action and its window; a future action means wait until its deadline."""

    kind: Literal["compact", "refresh"]
    due: float
    expires: float


@dataclass(frozen=True, slots=True)
class RefreshBudget:
    """Coverage needed for a successful read and the spend it may justify."""

    cached_tokens: int
    allowance: Decimal
    expected_cost: Decimal


def supports_refresh(policy: PromptCachePolicy | None) -> bool:
    """Only long, fixed caches justify speculative spend."""
    return policy is not None and policy.fixed_ttl and policy.warm_ttl_seconds >= 1800


def refresh_budget(answer: Message, model: ModelConfig, priced: PricedModel | None) -> RefreshBudget | None:
    """Quote another exact replay at the original request's tier; accounting fallbacks aren't evidence of savings."""
    if priced is None:
        return None
    context = message_context_tokens(answer, provider=None, configured_provider=model.provider, model_id=model.id)
    if context is None:
        return None
    cached = (context.cache_read_tokens or 0) + (context.cache_write_tokens or 0)
    rates = priced.pricing.rates_for_input_tokens(context.tokens)
    read, write = rates.cache_read, rates.cache_write
    if not 0 < cached <= context.tokens or read is None or write is None or write <= read:
        return None
    read_rate, write_rate = Decimal(str(read)), Decimal(str(write))
    # Uncached tail is still sent, and is charged again on a successful refresh.
    expected = (cached * read_rate + (context.tokens - cached) * Decimal(str(rates.input))) / 1_000_000
    allowance = cached * (write_rate - read_rate) / 2_000_000
    return RefreshBudget(cached, allowance, expected)


def plan_idle_action(
    *,
    updated_at: float,
    runs: Sequence[AnyRunRecord],
    answer: Message,
    lease: WarmCacheLease | None,
    policy: PromptCachePolicy | None,
    idle: IdleCompactionConfig | None,
    keep_warm: PromptCacheKeepWarmConfig | None,
    budget: RefreshBudget | None,
    now: float,
) -> IdleAction | None:
    """Prefer a viable compaction, even if a ping could run earlier; stop when neither can run warm."""
    if policy is None or (lease is not None and lease.stopped):
        return None
    touch = lease.touch if lease is not None else None
    if (
        idle is not None
        and (
            window := idle_compaction_window(
                updated_at,
                runs,
                policy=policy,
                idle_seconds_override=idle.idle_seconds,
                now=now,
                touch=touch,
            )
        )
        is not None
    ):
        return IdleAction("compact", *window)
    if (
        keep_warm is None
        or not keep_warm.enabled
        or not supports_refresh(policy)
        or budget is None
        or lease is None
        or lease.attempts >= keep_warm.max_pings
        or budget.cached_tokens < keep_warm.min_tokens
        or Decimal(str(lease.spent)) + budget.expected_cost > budget.allowance
    ):
        return None
    activity = touch or prompt_activity_window(answer)
    if activity is None:
        return None
    first, last = activity
    expires = first + policy.warm_ttl_seconds
    due = max(max(updated_at, last) + 30, expires - 120)
    return IdleAction("refresh", due, expires) if now < expires and due < expires - 15 else None
