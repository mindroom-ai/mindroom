"""Tiered retained costs in seven-day provider analytics."""

from datetime import UTC, datetime

import pytest

from mindroom.config.main import Config
from mindroom.config.models import ModelConfig, ModelPricing, ModelPricingTier
from mindroom.llm.usage import TokenCounts
from mindroom.usage.provider_analytics import attribute_7d_usage
from mindroom.usage.provider_limits import _usage_sources_signature
from mindroom.usage.stats import UsageDailyBreakdownRow, UsageModelBreakdownRow


def test_analytics_use_precomputed_tier_costs_and_base_rates_for_aggregate_fallback() -> None:
    """An old daily row is never priced as if all its tokens belonged to one request."""
    pricing = ModelPricing(
        input=1,
        output=1,
        cache_read=0.1,
        tiers=[
            ModelPricingTier(above_input_tokens=100_000, input=5, output=5, cache_read=0.5),
        ],
    )
    config = Config(models={"long": ModelConfig(provider="openai", id="long", pricing=pricing)})
    totals = TokenCounts(input_tokens=200_000, cache_read_tokens=100_000, total_tokens=200_000)
    exact = UsageModelBreakdownRow("OpenAI", "long", totals, 1, cost_usd=0.39, cache_savings_usd=0.21)
    legacy = UsageModelBreakdownRow("OpenAI", "long", totals, 1)
    days = (
        UsageDailyBreakdownRow("2026-12-09", totals, 1, (exact,)),
        UsageDailyBreakdownRow("2026-12-10", totals, 1, (legacy,)),
    )
    result = attribute_7d_usage([], (days, {"agent": days}), config, datetime(2026, 12, 10, tzinfo=UTC))

    assert result.top_models_7d[0].cost_usd_7d == pytest.approx(0.50)
    assert result.top_agents_7d[0].cost_usd_7d == pytest.approx(0.50)
    assert result.cache_savings_usd_7d == pytest.approx(0.30)
    before = _usage_sources_signature(config)
    config.models["long"].pricing = pricing.model_copy(update={"tiers": []})
    assert _usage_sources_signature(config) != before
