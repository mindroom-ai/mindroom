"""Price token usage with the per-model prices authored in config."""

from __future__ import annotations

from dataclasses import dataclass, replace
from decimal import Decimal
from math import isfinite
from typing import TYPE_CHECKING

from mindroom.llm.usage import TokenCounts
from mindroom.logging_config import get_logger
from mindroom.model_usage import provider_reports_cache_tokens_outside_input
from mindroom.providers.identity import model_identity
from mindroom.providers.names import ROUTE_PROVIDERS
from mindroom.usage.legacy_usage_storage import current_provider_name

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping

    from mindroom.config.main import Config
    from mindroom.config.models import ModelPricing, _TokenRates
    from mindroom.llm.usage import ProviderCall, RunMetrics

__all__ = [
    "PricedModel",
    "aggregate_cost_usd",
    "cache_savings_usd",
    "cost_usd",
    "format_cost_usd",
    "model_prices",
    "price_provider_calls",
    "price_run_usage",
    "request_token_groups",
]

logger = get_logger(__name__)

type _Rates = tuple[float, float, float, float]

# LEGACY_COMPAT: Legacy Claude Code and Copilot SDK dispatches can bundle multiple billable requests.
# Legacy format: A provider attempt or dated usage snapshot holds the SDK total without request_tokens.
# Last legacy release: v2026.12.375 (replacement: tiered pricing records explicit billable request groups).
# Handling: Price unsplit totals at the aggregate lower bound for these routes.
# Coverage: tests/test_budget_spend.py::test_retained_sdk_dispatch_keeps_billable_request_boundaries.
_SDK_AGGREGATE_PROVIDERS = frozenset(ROUTE_PROVIDERS[route] for route in ("claude_code", "github_copilot"))


@dataclass(frozen=True, slots=True)
class PricedModel:
    """Prices for one recorded model and how its provider counts cached input."""

    pricing: ModelPricing
    input_includes_cache: bool


def _prompt_input_tokens(totals: TokenCounts, priced: PricedModel) -> int:
    """Return prompt input including cache, independent of the provider's usage convention."""
    if priced.input_includes_cache:
        return totals.input_tokens
    return totals.input_tokens + totals.cache_read_tokens + totals.cache_write_tokens


def cost_usd(totals: TokenCounts, priced: PricedModel) -> float:
    """Price one request in full at its prompt-length tier."""
    rates = priced.pricing.rates_for_input_tokens(_prompt_input_tokens(totals, priced))
    return _cost_at_rates(totals, priced, (rates.input, rates.cache_read_price, rates.cache_write_price, rates.output))


def aggregate_cost_usd(totals: TokenCounts, priced: PricedModel) -> tuple[float, bool]:
    """Price unsplit usage at a safe lower bound, exact when every request must fit the base tier."""
    base = priced.pricing
    threshold = base.first_tier_tokens
    total_input = _prompt_input_tokens(totals, priced)
    if threshold is None or total_input <= threshold:
        return cost_usd(totals, priced), True
    # With no request boundaries, no component can cost less than its cheapest reachable rate.
    reachable = (base, *(tier for tier in base.tiers if total_input > tier.above_input_tokens))
    rates = (
        min(rate.input for rate in reachable),
        min(rate.cache_read_price for rate in reachable),
        min(rate.cache_write_price for rate in reachable),
        min(rate.output for rate in reachable),
    )
    return _cost_at_rates(totals, priced, rates), False


def request_token_groups(
    totals: TokenCounts,
    requests: tuple[TokenCounts, ...] | None,
    *,
    provider: str,
) -> tuple[tuple[TokenCounts, bool], ...]:
    """Separate known billable requests (True) from any aggregate remainder (False)."""
    if requests is None:
        return ((totals, provider not in _SDK_AGGREGATE_PROVIDERS),)
    remainder = totals - sum(requests, TokenCounts())
    if any(count < 0 for count in remainder.to_dict().values()):
        return ((totals, False),)
    known = tuple((tokens, True) for tokens in requests if tokens != TokenCounts())
    return known if remainder == TokenCounts() else (*known, (remainder, False))


def cache_savings_usd(totals: TokenCounts, priced: PricedModel, *, per_request: bool) -> float:
    """Return the net cache discount, compared to uncached input at the same rates."""
    rates = (
        priced.pricing.rates_for_input_tokens(_prompt_input_tokens(totals, priced)) if per_request else priced.pricing
    )
    return (
        totals.cache_read_tokens * (rates.input - rates.cache_read_price)
        + totals.cache_write_tokens * (rates.input - rates.cache_write_price)
    ) / 1_000_000


def _cost_at_rates(totals: TokenCounts, priced: PricedModel, rates: _Rates) -> float:
    input_rate, cache_read, cache_write, output_rate = rates
    uncached_input = totals.input_tokens
    if priced.input_includes_cache:
        uncached_input = max(0, uncached_input - totals.cache_read_tokens - totals.cache_write_tokens)
    # Recorded output already includes reasoning and thinking tokens for every provider.
    return (
        uncached_input * input_rate
        + totals.cache_read_tokens * cache_read
        + totals.cache_write_tokens * cache_write
        + totals.output_tokens * output_rate
    ) / 1_000_000


def _price_table(config: Config) -> dict[tuple[str, str], PricedModel]:
    """Map each priced model's (provider, model ID) usage identity to its prices.

    Usage records a model under the identity its config gives it (``model_identity``), which can differ from the
    configured ID (for example by a CLI login's prefix), so entries that share an identity share one price.
    """
    table: dict[tuple[str, str], PricedModel] = {}
    for model_name in sorted(config.models):
        model_config = config.models[model_name]
        if model_config.pricing is None:
            continue
        identity = model_identity(model_config)
        key = (identity.provider, identity.id)
        priced = PricedModel(
            pricing=model_config.pricing,
            input_includes_cache=not provider_reports_cache_tokens_outside_input(
                provider=key[0],
                configured_provider=model_config.provider,
                model_id=identity.id,
            ),
        )
        existing = table.get(key)
        if existing is not None and existing.pricing != priced.pricing:
            logger.warning("budget_pricing_conflict", provider=key[0], model_id=key[1])
            if _price_weight(existing.pricing) >= _price_weight(priced.pricing):
                continue
        table[key] = priced
    return table


type _RateWeight = tuple[float, float, float, float, float]


def _rate_weight(rates: _TokenRates) -> _RateWeight:
    return rates.input + rates.output, rates.cache_read_price, rates.cache_write_price, rates.input, rates.output


def _price_weight(pricing: ModelPricing) -> tuple[_RateWeight, int, _RateWeight, tuple[tuple[_RateWeight, int], ...]]:
    base = _rate_weight(pricing)
    tiers = tuple((_rate_weight(tier), -tier.above_input_tokens) for tier in pricing.tiers)
    return max((base, *(weight for weight, _ in tiers))), len(tiers), base, tiers


# The table is kept for one config object, so a price conflict is logged once per config instead of on every reply.
_cached_prices: tuple[Config, Mapping[tuple[str, str], PricedModel]] | None = None


def model_prices(config: Config) -> Mapping[tuple[str, str], PricedModel]:
    """Return the price table of ``config``, by (provider, model ID) usage identity."""
    global _cached_prices
    cached = _cached_prices
    if cached is not None and cached[0] is config:
        return cached[1]
    table = _price_table(config)
    _cached_prices = (config, table)
    return table


def _priced_counts(counts: TokenCounts) -> TokenCounts:
    """Return only the counters prices apply to, so usage with none of them stays unpriced."""
    return TokenCounts(
        input_tokens=counts.input_tokens,
        output_tokens=counts.output_tokens,
        cache_read_tokens=counts.cache_read_tokens,
        cache_write_tokens=counts.cache_write_tokens,
    )


def _price_dispatch(call: ProviderCall, tokens: TokenCounts, priced: PricedModel) -> tuple[float, bool]:
    amount, exact = Decimal(0), True
    for counts, per_request in request_token_groups(tokens, call.request_tokens, provider=call.provider):
        cost, known = (cost_usd(counts, priced), True) if per_request else aggregate_cost_usd(counts, priced)
        if not isfinite(cost):
            return cost, False
        amount += Decimal(str(cost))
        exact &= known
    return float(amount), exact


def price_provider_calls(
    calls: Iterable[ProviderCall],
    prices: Mapping[tuple[str, str], PricedModel],
) -> tuple[tuple[ProviderCall, ...], bool]:
    """Fill absent attempt prices and report whether any spend is unknown or only partially reported."""
    priced_calls = []
    unknown = False
    for attempt in calls:
        call = attempt
        tokens = call.tokens
        call_unknown = call.cost_unknown or call.outcome == "interrupted"
        if tokens is None:
            call_unknown |= call.outcome == "completed" or call.time_to_first_token_ms is not None
        elif call.cost_usd is None and _priced_counts(tokens) != TokenCounts():
            model_id = call.model_id
            priced = prices.get((current_provider_name(call.provider), model_id)) if model_id is not None else None
            if priced is None:
                call_unknown = True
            else:
                amount, exact = _price_dispatch(call, tokens, priced)
                call_unknown |= not exact or not isfinite(amount)
                if isfinite(amount):
                    call = replace(call, cost_usd=amount)
        if call_unknown != call.cost_unknown:
            call = replace(call, cost_unknown=call_unknown)
        unknown |= call_unknown
        priced_calls.append(call)
    return tuple(priced_calls), unknown


def _metrics_by_model(
    metrics: RunMetrics | None,
    model_provider: str | None,
    model_id: str | None,
) -> tuple[dict[tuple[str, str], TokenCounts], bool]:
    entries: dict[tuple[str, str], TokenCounts] = {}
    if metrics is None:
        return entries, False
    for detail in (metrics.details or {}).values():
        for entry in detail:
            key = (current_provider_name(entry.provider), entry.id)
            entries[key] = entries.get(key, TokenCounts()) + _priced_counts(entry.tokens)
    root = _priced_counts(metrics.tokens)
    if entries:
        # A carried or member run without per-model detail may leave unattributed counters.
        missing = root - sum(entries.values(), TokenCounts())
        return entries, any(count > 0 for count in missing.to_dict().values())
    if model_provider is not None and model_id is not None:
        return {(current_provider_name(model_provider), model_id): root}, False
    return entries, root != TokenCounts()


def price_run_usage(
    metrics: RunMetrics | None,
    calls: Iterable[ProviderCall],
    *,
    model_provider: str | None,
    model_id: str | None,
    prices: Mapping[tuple[str, str], PricedModel],
    zero_when_known_empty: bool = True,
) -> tuple[float | None, bool, tuple[ProviderCall, ...]]:
    """Price a run's own usage and attempts without adding the same spend twice."""
    unique: dict[str, ProviderCall] = {}
    for call in calls:
        previous = unique.get(call.provider_attempt_id)
        if previous is None:
            unique[call.provider_attempt_id] = call
            continue
        effective_tokens = previous.tokens if call.tokens is None else call.tokens
        effective_request_tokens = (
            previous.request_tokens
            if call.tokens is None or (call.tokens == previous.tokens and call.request_tokens is None)
            else call.request_tokens
        )
        reuse_cost = (
            call.cost_usd is None
            and previous.cost_usd is not None
            and effective_tokens == previous.tokens
            and effective_request_tokens == previous.request_tokens
        )
        unique[call.provider_attempt_id] = replace(
            call,
            cost_usd=previous.cost_usd if reuse_cost else call.cost_usd,
            cost_unknown=(previous.cost_unknown or call.cost_unknown) if reuse_cost else call.cost_unknown,
            tokens=effective_tokens,
            request_tokens=effective_request_tokens,
        )
    priced, calls_unknown = price_provider_calls(unique.values(), prices)
    amounts: list[float] = []
    calls_by_model: dict[tuple[str, str | None], TokenCounts] = {}
    for call in priced:
        if call.cost_usd is not None:
            amounts.append(call.cost_usd)
        if call.tokens is not None:
            key = (current_provider_name(call.provider), call.model_id)
            calls_by_model[key] = calls_by_model.get(key, TokenCounts()) + _priced_counts(call.tokens)

    entries, unknown = _metrics_by_model(metrics, model_provider, model_id)
    unknown |= calls_unknown
    for provider, model in dict.fromkeys((*entries, *calls_by_model)):
        expected = entries.get((provider, model), TokenCounts()) if model is not None else TokenCounts()
        remainder = expected - calls_by_model.get((provider, model), TokenCounts())
        counters = remainder.to_dict()
        # Extra reported attempt tokens (e.g. a provisional report) did not make it into the run metrics.
        unknown |= any(count < 0 for count in counters.values())
        if not any(count > 0 for count in counters.values()):
            continue
        if model is None or (rates := prices.get((provider, model))) is None:
            unknown = True
            continue
        positive = TokenCounts(**{name: max(0, count) for name, count in counters.items()})
        amount, exact = aggregate_cost_usd(positive, rates)
        amounts.append(amount)
        unknown |= not exact
    finite_amounts = [Decimal(str(amount)) for amount in amounts if isfinite(amount)]
    unknown |= len(finite_amounts) != len(amounts)
    if not finite_amounts:
        empty_cost = 0.0 if zero_when_known_empty and priced and not unknown else None
        return empty_cost, unknown, priced
    cost = float(sum(finite_amounts, Decimal(0)))
    return (cost, unknown, priced) if isfinite(cost) else (None, True, priced)


def format_cost_usd(value: float) -> str:
    """Return a USD amount as a micro-dollar decimal string, because Matrix event JSON forbids floats."""
    return f"{value:.6f}".rstrip("0").rstrip(".")
