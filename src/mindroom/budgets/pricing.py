"""Price token usage with the per-model prices authored in config."""

from __future__ import annotations

from dataclasses import dataclass, replace
from math import isclose, isfinite
from typing import TYPE_CHECKING

from mindroom.llm.usage import TokenCounts
from mindroom.logging_config import get_logger
from mindroom.model_usage import provider_reports_cache_tokens_outside_input
from mindroom.providers.identity import model_identity
from mindroom.usage.legacy_usage_storage import current_provider_name

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping

    from mindroom.config.main import Config
    from mindroom.config.models import ModelPricing
    from mindroom.llm.usage import ProviderCall, RunMetrics

__all__ = [
    "PricedModel",
    "cost_usd",
    "format_cost_usd",
    "model_prices",
    "price_provider_calls",
    "price_run_usage",
    "run_cost_summary",
    "run_cost_usd",
]

logger = get_logger(__name__)


@dataclass(frozen=True, slots=True)
class PricedModel:
    """Prices for one recorded model and how its provider counts cached input."""

    pricing: ModelPricing
    input_includes_cache: bool


def cost_usd(totals: TokenCounts, priced: PricedModel) -> float:
    """Return the USD cost of token counters at the model's per-million prices."""
    pricing = priced.pricing
    uncached_input = totals.input_tokens
    if priced.input_includes_cache:
        uncached_input = max(0, uncached_input - totals.cache_read_tokens - totals.cache_write_tokens)
    # Recorded output already includes reasoning and thinking tokens for every provider.
    return (
        uncached_input * pricing.input
        + totals.cache_read_tokens * pricing.cache_read_price
        + totals.cache_write_tokens * pricing.cache_write_price
        + totals.output_tokens * pricing.output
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


def _price_weight(pricing: ModelPricing) -> tuple[float, float, float]:
    return (pricing.input + pricing.output, pricing.cache_read_price, pricing.cache_write_price)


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
        elif call.cost_usd is None and (counts := _priced_counts(tokens)) != TokenCounts():
            model_id = call.model_id
            priced = prices.get((current_provider_name(call.provider), model_id)) if model_id is not None else None
            if priced is not None and isfinite(amount := cost_usd(counts, priced)):
                call = replace(call, cost_usd=amount)
            else:
                call_unknown = True
        if call_unknown != call.cost_unknown:
            call = replace(call, cost_unknown=call_unknown)
        unknown |= call_unknown
        priced_calls.append(call)
    return tuple(priced_calls), unknown


def run_cost_usd(
    metrics: RunMetrics | None,
    *,
    model_provider: str | None,
    model_id: str | None,
    prices: Mapping[tuple[str, str], PricedModel],
) -> float | None:
    """Return the USD cost of one run's usage, or None when none of it used a priced model.

    Per-model details price every model the run used, such as team members on other models,
    as budgets do; without them the run's usage counters are priced at the run's own model.
    """
    return run_cost_summary(metrics, model_provider=model_provider, model_id=model_id, prices=prices)[0]


def run_cost_summary(
    metrics: RunMetrics | None,
    *,
    model_provider: str | None,
    model_id: str | None,
    prices: Mapping[tuple[str, str], PricedModel],
) -> tuple[float | None, bool]:
    """Return the known spend and whether any billable run counters were not priced."""
    if metrics is None:
        return None, False
    # A run paused before its route's per-API name was retired resumes with entries under that name.
    entries = [
        ((current_provider_name(entry.provider), entry.id), _priced_counts(entry.tokens))
        for model_type_entries in (metrics.details or {}).values()
        for entry in model_type_entries
    ]
    root = _priced_counts(metrics.tokens)
    unknown = False
    if entries:
        # A carried or member run without per-model details can leave counters outside the breakdown.
        covered = sum((totals for _, totals in entries), TokenCounts())
        unknown = any(count > 0 for count in (root - covered).to_dict().values())
    elif model_provider is not None and model_id is not None:
        entries = [((model_provider, model_id), root)]
    else:
        return None, root != TokenCounts()
    cost: float | None = None
    for key, totals in entries:
        if totals == TokenCounts():
            continue
        if (priced := prices.get(key)) is None:
            unknown = True
        else:
            cost = (cost or 0.0) + cost_usd(totals, priced)
    return cost, unknown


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
    cost, unknown = run_cost_summary(metrics, model_provider=model_provider, model_id=model_id, prices=prices)
    priced, calls_unknown = price_provider_calls({call.provider_attempt_id: call for call in calls}.values(), prices)
    unknown |= calls_unknown
    # A request can have a priced provisional report that never made it into the run metrics.
    calls_usd = sum((call.cost_usd for call in priced if call.cost_usd is not None), 0.0)
    if calls_usd > (cost or 0.0) and not isclose(calls_usd, cost or 0.0, rel_tol=1e-9, abs_tol=1e-12):
        return calls_usd, True, priced
    if cost is None and zero_when_known_empty and priced and not unknown:
        cost = 0.0
    return cost, unknown, priced


def format_cost_usd(value: float) -> str:
    """Return a USD amount as a micro-dollar decimal string, because Matrix event JSON forbids floats."""
    return f"{value:.6f}".rstrip("0").rstrip(".")
