"""Price token usage with the per-model prices authored in config."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from typing import TYPE_CHECKING

from mindroom.config.models import ModelPricing
from mindroom.logging_config import get_logger
from mindroom.model_defaults import GEMINI_DECISIONS_MODEL
from mindroom.model_usage import provider_reports_cache_tokens_outside_input
from mindroom.providers.identity import configured_model_prices, model_identity

if TYPE_CHECKING:
    from collections.abc import Mapping

    from mindroom.config.main import Config
    from mindroom.config.models import _TokenRates
    from mindroom.llm.usage import TokenCounts

__all__ = [
    "PricedModel",
    "aggregate_cost_usd",
    "cache_savings_usd",
    "cost_usd",
    "format_cost_usd",
    "is_priced_model",
    "model_prices",
]

logger = get_logger(__name__)

type _Rates = tuple[float, float, float, float]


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


def cache_savings_usd(totals: TokenCounts, priced: PricedModel, *, per_request: bool) -> float | None:
    """Net cache discount, unavailable for aggregates that can reach different discounts."""
    if not (totals.cache_read_tokens or totals.cache_write_tokens):
        return 0.0
    pricing = priced.pricing
    prompt = _prompt_input_tokens(totals, priced)
    read, write = _cache_discounts(pricing.rates_for_input_tokens(prompt) if per_request else pricing)
    if not per_request:
        for tier in pricing.tiers:
            if prompt <= tier.above_input_tokens:
                break
            tier_read, tier_write = _cache_discounts(tier)
            if (totals.cache_read_tokens and read != tier_read) or (totals.cache_write_tokens and write != tier_write):
                return None
    return float(totals.cache_read_tokens * read + totals.cache_write_tokens * write) / 1_000_000


def _cache_discounts(rates: _TokenRates) -> tuple[Decimal, Decimal]:
    return (
        Decimal(str(rates.input)) - Decimal(str(rates.cache_read_price)),
        Decimal(str(rates.input)) - Decimal(str(rates.cache_write_price)),
    )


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
    for identity, provider, pricing in configured_model_prices(config.models):
        key = (identity.provider, identity.id)
        priced = PricedModel(
            pricing=pricing,
            input_includes_cache=not provider_reports_cache_tokens_outside_input(
                provider=key[0],
                configured_provider=provider,
                model_id=identity.id,
            ),
        )
        existing = table.get(key)
        if existing is not None and existing.pricing != priced.pricing:
            logger.warning("budget_pricing_conflict", provider=key[0], model_id=key[1])
            if _price_weight(existing.pricing) >= _price_weight(priced.pricing):
                continue
        table[key] = priced
    # Gemini Decisions has a fixed model and no models: entry to carry its tariff.
    if any(judgment.provider == "gemini_decisions" for judgment in config.judgments.values()):
        table["gemini_decisions", GEMINI_DECISIONS_MODEL] = PricedModel(
            pricing=ModelPricing(input=0.10, output=0),
            input_includes_cache=True,
        )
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


def is_priced_model(config: Config, model_name: str) -> bool:
    """Return whether usage of this model adds spend: whether it or another entry with its identity has prices."""
    model_config = config.models.get(model_name)
    if model_config is None:
        return False
    identity = model_identity(model_config)
    return (identity.provider, identity.id) in model_prices(config)


def format_cost_usd(value: float) -> str:
    """Return a USD amount as a micro-dollar decimal string, because Matrix event JSON forbids floats."""
    return f"{value:.6f}".rstrip("0").rstrip(".")
