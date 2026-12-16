"""Model pricing and per-user budget configuration."""
# ruff: noqa: D103

from __future__ import annotations

import pytest
from pydantic import ValidationError

from mindroom.config.budgets import BudgetsConfig
from mindroom.config.main import Config
from mindroom.config.models import ModelConfig, ModelPricing, ModelPricingTier


def _models() -> dict[str, ModelConfig]:
    return {
        "astra": ModelConfig(provider="openai", id="gpt-6-astra", pricing=ModelPricing(input=5.0, output=30.0)),
        "luna": ModelConfig(provider="openai", id="gpt-6-luna", pricing=ModelPricing(input=0.2, output=1.25)),
    }


def test_pricing_cache_prices_default_to_input() -> None:
    pricing = ModelPricing(input=3.0, output=15.0)

    assert (pricing.cache_read_price, pricing.cache_write_price) == (3.0, 3.0)


def test_pricing_keeps_explicit_cache_prices() -> None:
    pricing = ModelPricing(input=3.0, output=15.0, cache_read=0.3, cache_write=3.75)

    assert (pricing.cache_read_price, pricing.cache_write_price) == (0.3, 3.75)


def test_pricing_rejects_negative_prices() -> None:
    with pytest.raises(ValidationError):
        ModelPricing(input=-1.0, output=1.0)


def test_pricing_rejects_infinite_prices() -> None:
    with pytest.raises(ValidationError):
        ModelPricing(input=float("inf"), output=1.0)


def test_budgets_parse_default_cap_and_fallback() -> None:
    config = Config(models=_models(), budgets={"monthly_limit_usd": 20, "fallback_model": "luna"})

    assert config.budgets == BudgetsConfig(monthly_limit_usd=20.0, fallback_model="luna")


def test_budgets_are_disabled_by_default() -> None:
    assert Config(models=_models()).budgets is None


def test_budgets_reject_unknown_fallback_model() -> None:
    with pytest.raises(ValidationError, match="Unknown budgets fallback_model"):
        Config(models=_models(), budgets={"fallback_model": "missing"})


@pytest.mark.parametrize("via_api", [False, True], ids=["shared", "api-to-shared"])
def test_adding_unpriced_named_codex_preserves_legacy_budget_fallback(via_api: bool) -> None:
    models = _models() | {
        "shared": ModelConfig(provider="codex", id="same-upstream"),
        "work": ModelConfig(
            provider="codex",
            id="openai-codex/same-upstream",
            extra_kwargs={"auth_scope": "user", "connection": "work"},
        ),
    }
    models["luna"].fallbacks = ["bridge"]
    models["bridge"] = ModelConfig(provider="openrouter", id="other", fallbacks=["shared"])
    fallback = "luna" if via_api else "shared"
    assert Config(models=models, budgets=BudgetsConfig(fallback_model=fallback)).budgets is not None

    # The same upstream identity becomes priced for work too, even if only the other alias declares its price.
    models["shared"].pricing = ModelPricing(input=1.0, output=1.0)
    assert models["work"].pricing is None
    with pytest.raises(ValidationError, match="cannot switch Codex connections"):
        Config(models=models, budgets=BudgetsConfig(fallback_model=fallback))


@pytest.mark.parametrize("fallback", ["work", "luna"], ids=["direct", "transitive"])
def test_budget_fallback_never_enters_a_named_codex_login(fallback: str) -> None:
    models = _models() | {
        "work": ModelConfig(provider="codex", id="test", extra_kwargs={"auth_scope": "user", "connection": "work"}),
        "bridge": ModelConfig(provider="openrouter", id="other", fallbacks=["work"]),
    }
    models["luna"].fallbacks = ["bridge"]
    with pytest.raises(ValidationError, match="cannot switch Codex connections"):
        Config(models=models, budgets=BudgetsConfig(fallback_model=fallback))


def test_priced_guarded_codex_can_use_an_api_budget_fallback() -> None:
    models = _models() | {
        "work": ModelConfig(
            provider="codex",
            id="test",
            pricing=ModelPricing(input=1.0, output=1.0),
            extra_kwargs={"auth_scope": "user", "connection": "work", "require_included_usage": True},
        ),
    }
    assert Config(models=models, budgets=BudgetsConfig(fallback_model="luna")).budgets is not None


def test_budgets_reject_per_user_caps_in_config() -> None:
    with pytest.raises(ValidationError, match="users"):
        Config(models=_models(), budgets={"fallback_model": "luna", "users": {"@alice:example.test": 5}})


def test_budgets_reject_a_negative_default_cap() -> None:
    with pytest.raises(ValidationError):
        Config(models=_models(), budgets={"fallback_model": "luna", "monthly_limit_usd": -1})


def test_budgets_reject_unknown_fields() -> None:
    with pytest.raises(ValidationError):
        Config(models=_models(), budgets={"fallback_model": "luna", "period": "weekly"})


@pytest.mark.parametrize("threshold", [0, -1, True, 100.0, "100"])
def test_tier_threshold_must_be_a_positive_strict_integer(threshold: object) -> None:
    with pytest.raises(ValidationError, match="above_input_tokens"):
        ModelPricing.model_validate(
            {
                "input": 1,
                "output": 2,
                "tiers": [
                    {"above_input_tokens": threshold, "input": 3, "output": 6},
                ],
            },
        )


@pytest.mark.parametrize("field", ["cache_read", "cache_write"])
def test_tiers_must_explicitly_set_configured_base_cache_rates(field: str) -> None:
    with pytest.raises(ValidationError, match=rf"must set {field}"):
        ModelPricing.model_validate(
            {
                "input": 1,
                "output": 2,
                field: 0,
                "tiers": [
                    {"above_input_tokens": 100, "input": 3, "output": 6},
                ],
            },
        )


def test_tiers_are_sorted_and_thresholds_are_unique() -> None:
    tiers = [ModelPricingTier(above_input_tokens=n, input=n, output=1) for n in (200, 100)]
    prices = ModelPricing(input=1, output=1, tiers=tiers)
    assert prices == ModelPricing(input=1, output=1, tiers=tiers[::-1])
    assert prices.first_tier_tokens == 100
    assert [prices.rates_for_input_tokens(n).input for n in (99, 100, 101, 200, 201)] == [1, 1, 100, 100, 200]
    with pytest.raises(ValidationError, match="must not repeat"):
        ModelPricing(input=1, output=1, tiers=[tiers[0], tiers[0]])
