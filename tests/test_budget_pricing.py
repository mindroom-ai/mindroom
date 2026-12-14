"""Pricing retained token usage for budgets."""
# ruff: noqa: D103

from __future__ import annotations

from dataclasses import replace
from decimal import Decimal
from types import SimpleNamespace
from typing import TYPE_CHECKING, Literal
from unittest.mock import MagicMock, patch

import pytest
from openai.types import CompletionUsage
from structlog.testing import capture_logs

from mindroom.budgets.pricing import (
    PricedModel,
    aggregate_cost_usd,
    cache_savings_usd,
    cost_usd,
    format_cost_usd,
    model_prices,
)
from mindroom.budgets.run_budget import RunCostBudget
from mindroom.config.main import Config
from mindroom.config.models import ModelConfig, ModelPricing, ModelPricingTier
from mindroom.constants import RuntimePaths, resolve_runtime_paths
from mindroom.llm.usage import ModelMetrics, ProviderCall, RunMetrics, TokenCounts
from mindroom.memory._mem0_usage import counted_mem0_usage, install_mem0_usage_capture, mem0_usage
from mindroom.providers.registry import build_model_provider
from mindroom.usage.evidence import attempt_evidence
from mindroom.usage.settlement import price_run_usage

if TYPE_CHECKING:
    from pathlib import Path


def _paths(tmp_path: Path) -> RuntimePaths:
    return resolve_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=tmp_path / "storage",
        process_env={},
    )


def test_openai_cache_reads_are_charged_out_of_input() -> None:
    priced = PricedModel(ModelPricing(input=2.0, output=8.0, cache_read=0.5), input_includes_cache=True)
    totals = TokenCounts(input_tokens=1_000_000, cache_read_tokens=400_000, output_tokens=100_000)

    assert cost_usd(totals, priced) == pytest.approx((600_000 * 2.0 + 400_000 * 0.5 + 100_000 * 8.0) / 1e6)


def test_anthropic_cache_tokens_are_charged_beside_input() -> None:
    pricing = ModelPricing(input=3.0, output=15.0, cache_read=0.3, cache_write=3.75)
    priced = PricedModel(pricing, input_includes_cache=False)
    totals = TokenCounts(input_tokens=10_000, cache_read_tokens=90_000, cache_write_tokens=5_000, output_tokens=1_000)

    assert cost_usd(totals, priced) == pytest.approx((10_000 * 3.0 + 90_000 * 0.3 + 5_000 * 3.75 + 1_000 * 15.0) / 1e6)


def test_unset_cache_price_charges_cache_reads_at_input_price() -> None:
    priced = PricedModel(ModelPricing(input=2.0, output=8.0), input_includes_cache=True)
    totals = TokenCounts(input_tokens=1_000_000, cache_read_tokens=400_000)

    assert cost_usd(totals, priced) == pytest.approx(2.0)


def test_inconsistent_cache_counters_never_make_input_negative() -> None:
    priced = PricedModel(ModelPricing(input=2.0, output=8.0, cache_read=0.5), input_includes_cache=True)

    assert cost_usd(TokenCounts(input_tokens=10, cache_read_tokens=1_000_000), priced) == pytest.approx(0.5)


def test_price_table_keys_models_by_their_recorded_provider_identity(tmp_path: Path) -> None:
    config = Config(
        models={
            "sol": ModelConfig(
                provider="openai",
                id="gpt-6.1-sol",
                api_key="key",
                pricing=ModelPricing(input=1, output=4),
            ),
            "codex": ModelConfig(provider="codex", id="gpt-6.1-sol"),
            "opus": ModelConfig(
                provider="anthropic",
                id="claude-opus-5-5",
                api_key="key",
                pricing=ModelPricing(input=5, output=25),
            ),
        },
    )
    paths = _paths(tmp_path)

    table = model_prices(config)

    sol = build_model_provider(config, paths, "sol").identity
    opus = build_model_provider(config, paths, "opus").identity
    codex = build_model_provider(config, paths, "codex").identity
    assert set(table) == {(sol.provider, "gpt-6.1-sol"), (opus.provider, "claude-opus-5-5")}
    assert (codex.provider, "gpt-6.1-sol") not in table
    assert table[(sol.provider, "gpt-6.1-sol")].input_includes_cache is True
    assert table[(opus.provider, "claude-opus-5-5")].input_includes_cache is False


@pytest.mark.parametrize("provider", ["anthropic", "bedrock_claude", "vertexai_claude"])
def test_anthropic_family_providers_report_cache_outside_input(provider: str) -> None:
    extra = {"project_id": "project", "region": "global"} if provider == "vertexai_claude" else None
    if provider == "bedrock_claude":
        extra = {"aws_region": "us-east-1"}
    config = Config(
        models={
            "claude": ModelConfig(
                provider=provider,
                id="claude-sonnet-5-5",
                api_key="key" if provider == "anthropic" else None,
                extra_kwargs=extra,
                pricing=ModelPricing(input=3, output=15),
            ),
        },
    )

    (priced,) = model_prices(config).values()

    assert priced.input_includes_cache is False


def test_conflicting_prices_for_one_model_keep_the_higher_price() -> None:
    config = Config(
        models={
            "cheap": ModelConfig(
                provider="openai",
                id="gpt-6-luna",
                api_key="key",
                pricing=ModelPricing(input=0.1, output=1),
            ),
            "dear": ModelConfig(
                provider="openai",
                id="gpt-6-luna",
                api_key="key",
                pricing=ModelPricing(input=0.2, output=2),
            ),
        },
    )

    (priced,) = model_prices(config).values()

    assert priced.pricing == ModelPricing(input=0.2, output=2)


@pytest.mark.parametrize("provider", ["google", "gemini", "openai"])
def test_reasoning_tokens_are_charged_as_part_of_output(provider: str) -> None:
    """Recorded output already includes reasoning and Gemini thinking tokens, so they are not added again."""
    config = Config(
        models={
            "m": ModelConfig(
                provider=provider,
                id="some-model",
                api_key="key",
                pricing=ModelPricing(input=1, output=10),
            ),
        },
    )
    (priced,) = model_prices(config).values()
    totals = TokenCounts(input_tokens=1_000_000, output_tokens=500_000, reasoning_tokens=400_000)

    assert cost_usd(totals, priced) == pytest.approx(1.0 + 500_000 * 10.0 / 1e6)


def test_conflicting_cache_prices_keep_the_higher_cache_price() -> None:
    config = Config(
        models={
            "a": ModelConfig(
                provider="openai",
                id="gpt-6-luna",
                api_key="key",
                pricing=ModelPricing(input=1, output=2, cache_read=0.1),
            ),
            "b": ModelConfig(
                provider="openai",
                id="gpt-6-luna",
                api_key="key",
                pricing=ModelPricing(input=1, output=2, cache_read=0.5),
            ),
        },
    )

    (priced,) = model_prices(config).values()

    assert priced.pricing.cache_read_price == 0.5


def test_the_price_table_reads_each_models_identity_from_its_config_without_building_it() -> None:
    """Pricing builds no provider, so no SDK client or cloud session is created and none can fail to build."""
    config = Config(
        models={
            "bedrock": ModelConfig(
                provider="bedrock_claude",
                id="anthropic.claude-sonnet-5-5",
                pricing=ModelPricing(input=3, output=15),
            ),
            "codex": ModelConfig(
                provider="codex",
                id="openai-codex/gpt-6.1-sol",
                pricing=ModelPricing(input=1, output=4),
            ),
            "kimi": ModelConfig(provider="kimi_code", id="kimi-code/k3", pricing=ModelPricing(input=1, output=4)),
        },
    )

    with patch("mindroom.providers.registry._build_adapter", side_effect=AssertionError("built a provider")):
        table = model_prices(config)

    assert set(table) == {
        ("AwsBedrock", "anthropic.claude-sonnet-5-5"),
        ("OpenAI Codex", "gpt-6.1-sol"),
        ("Kimi", "k3"),
    }


def test_a_price_conflict_is_logged_once_per_config() -> None:
    """The table is computed once per config, so a reply or a budget check never repeats the warning."""
    config = Config(
        models={
            "cheap": ModelConfig(provider="openai", id="gpt-6-luna", pricing=ModelPricing(input=0.1, output=1)),
            "dear": ModelConfig(provider="openai", id="gpt-6-luna", pricing=ModelPricing(input=0.2, output=2)),
        },
    )

    with capture_logs() as logs:
        for _ in range(3):
            model_prices(config)

    assert [entry["event"] for entry in logs] == ["budget_pricing_conflict"]


@pytest.mark.parametrize("api", [None, "responses", "chat_completions"])
def test_openai_memory_extraction_is_priced_by_any_openai_entry_of_its_model(
    api: Literal["chat_completions", "responses"] | None,
) -> None:
    """Mem0's OpenAI usage costs what an ``openai`` entry for the model costs, whichever API that entry uses."""
    config = Config(
        models={
            "luna": ModelConfig(
                provider="openai",
                id="gpt-6-luna",
                api=api,
                api_key="key",
                pricing=ModelPricing(input=0.2, output=1.25),
            ),
        },
    )
    usage = CompletionUsage(prompt_tokens=1_000_000, completion_tokens=0, total_tokens=1_000_000)
    create = MagicMock(return_value=SimpleNamespace(usage=usage))
    llm = SimpleNamespace(
        config=SimpleNamespace(model="gpt-6-luna"),
        client=SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create))),
    )
    install_mem0_usage_capture(llm, "openai")
    with counted_mem0_usage() as calls:
        llm.client.chat.completions.create()
    extraction = mem0_usage(calls)
    assert extraction is not None

    cost, unknown, _ = price_run_usage(
        extraction.metrics,
        (),
        model_provider=extraction.provider,
        model_id=extraction.model,
        prices=model_prices(config),
    )

    assert (cost, unknown) == (pytest.approx(0.2), False)


@pytest.mark.parametrize(
    ("provider", "stored", "model_id"),
    [
        ("openai", "OpenAI Chat", "gpt-6-luna"),
        ("openai", "OpenAI Responses", "gpt-6-luna"),
        ("codex", "OpenAI Codex Responses", "gpt-6.1-sol"),
        ("kimi", "Kimi Chat", "k3"),
    ],
)
def test_a_run_stored_under_a_per_api_provider_name_is_priced_at_its_route_entry(
    provider: str,
    stored: str,
    model_id: str,
) -> None:
    """A run paused before its route had one provider name resumes with per-model usage under the per-API name."""
    config = Config(
        models={"m": ModelConfig(provider=provider, id=model_id, pricing=ModelPricing(input=1, output=10))},
    )
    metrics = RunMetrics(
        tokens=TokenCounts(input_tokens=1_000_000),
        details={"model": [ModelMetrics(tokens=TokenCounts(input_tokens=1_000_000), id=model_id, provider=stored)]},
    )

    cost, unknown, _ = price_run_usage(
        metrics,
        (),
        model_provider=None,
        model_id=None,
        prices=model_prices(config),
    )

    assert (cost, unknown) == (pytest.approx(1.0), False)


_GPT_X = PricedModel(ModelPricing(input=2.0, output=8.0), input_includes_cache=True)


def test_single_model_run_is_priced_from_usage() -> None:
    cost, unknown, _ = price_run_usage(
        RunMetrics(tokens=TokenCounts(input_tokens=1_000_000, output_tokens=100_000, total_tokens=1_100_000)),
        (),
        model_provider="OpenAI",
        model_id="gpt-x",
        prices={("OpenAI", "gpt-x"): _GPT_X},
    )

    assert (cost, unknown) == (pytest.approx(2.8), False)


def test_team_details_are_priced_per_model() -> None:
    """A team reply whose member runs another model is charged that model's prices, not the leader's."""
    metrics = RunMetrics(
        tokens=TokenCounts(input_tokens=1_000_000, output_tokens=1_000_000),
        details={
            "model": [
                ModelMetrics(tokens=TokenCounts(input_tokens=1_000_000), id="a", provider="P"),
                ModelMetrics(tokens=TokenCounts(output_tokens=1_000_000), id="b", provider="P"),
            ],
        },
    )
    prices = {
        ("P", "a"): PricedModel(ModelPricing(input=1, output=1), input_includes_cache=True),
        ("P", "b"): PricedModel(ModelPricing(input=10, output=10), input_includes_cache=True),
    }

    cost, unknown, _ = price_run_usage(metrics, (), model_provider="P", model_id="a", prices=prices)

    assert (cost, unknown) == (pytest.approx(11.0), False)


def test_summed_team_metrics_keep_each_member_model_priced() -> None:
    """Team replies add member metrics to the leader's, which must keep per-model details apart."""
    leader = RunMetrics(
        tokens=TokenCounts(input_tokens=1_000_000),
        details={"model": [ModelMetrics(tokens=TokenCounts(input_tokens=1_000_000), id="a", provider="P")]},
    )
    member = RunMetrics(
        tokens=TokenCounts(output_tokens=1_000_000),
        details={"model": [ModelMetrics(tokens=TokenCounts(output_tokens=1_000_000), id="b", provider="P")]},
    )
    prices = {
        ("P", "a"): PricedModel(ModelPricing(input=1, output=1), input_includes_cache=True),
        ("P", "b"): PricedModel(ModelPricing(input=10, output=10), input_includes_cache=True),
    }

    cost, unknown, _ = price_run_usage(leader + member, (), model_provider="P", model_id="a", prices=prices)
    assert (cost, unknown) == (pytest.approx(11.0), False)


def test_partly_priced_details_charge_only_priced_models() -> None:
    metrics = RunMetrics(
        details={
            "model": [
                ModelMetrics(tokens=TokenCounts(input_tokens=1_000_000), id="a", provider="P"),
                ModelMetrics(tokens=TokenCounts(input_tokens=5_000_000), id="local", provider="Ollama"),
            ],
        },
    )
    prices = {("P", "a"): PricedModel(ModelPricing(input=1, output=1), input_includes_cache=True)}

    cost, unknown, _ = price_run_usage(metrics, (), model_provider="P", model_id="a", prices=prices)
    assert (cost, unknown) == (pytest.approx(1.0), True)


def test_unpriced_run_has_no_cost() -> None:
    metrics = RunMetrics(tokens=TokenCounts(input_tokens=1_000, output_tokens=10))

    assert price_run_usage(metrics, (), model_provider="Ollama", model_id="qwen", prices={}) == (None, True, ())


def test_run_without_usage_has_no_cost() -> None:
    prices = {("OpenAI", "gpt-x"): _GPT_X}

    assert price_run_usage(None, (), model_provider="OpenAI", model_id="gpt-x", prices=prices) == (None, False, ())


@pytest.mark.parametrize(
    ("value", "expected"),
    [(0.0421, "0.0421"), (0.0000324, "0.000032"), (1.5, "1.5"), (12.0, "12"), (0.0, "0"), (0.00000004, "0")],
)
def test_format_cost_usd(value: float, expected: str) -> None:
    assert format_cost_usd(value) == expected


LONG_CONTEXT = ModelPricing(
    input=2,
    output=8,
    cache_read=0.2,
    cache_write=3,
    tiers=[
        ModelPricingTier(above_input_tokens=100_000, input=10, output=40, cache_read=1, cache_write=15),
    ],
)


@pytest.mark.parametrize("includes_cache", [True, False])
def test_tier_prices_the_whole_request_with_each_cache_convention(includes_cache: bool) -> None:
    priced = PricedModel(LONG_CONTEXT, includes_cache)
    at = TokenCounts(
        input_tokens=100_000 if includes_cache else 70_000,
        output_tokens=5_000,
        cache_read_tokens=20_000,
        cache_write_tokens=10_000,
    )
    above = replace(at, input_tokens=at.input_tokens + 1)
    assert cost_usd(at, priced) == pytest.approx(0.214)
    assert cost_usd(above, priced) == pytest.approx(1.07001)
    assert aggregate_cost_usd(at, priced) == (pytest.approx(0.214), True)
    assert aggregate_cost_usd(above, priced) == (pytest.approx(0.214002), False)


def test_discounted_aggregate_does_not_lock_in_spend_above_the_cap() -> None:
    pricing = ModelPricing(input=10, output=0, tiers=[ModelPricingTier(above_input_tokens=100_000, input=1, output=0)])
    priced = PricedModel(pricing, input_includes_cache=True)
    totals = TokenCounts(input_tokens=120_000)
    cost, exact = aggregate_cost_usd(totals, priced)
    assert (cost, exact) == (pytest.approx(0.12), False)

    budget = RunCostBudget(0.50)
    budget.record_spend("run", cost, is_child=False, unknown=not exact)
    budget.record_spend("run", cost_usd(totals, priced), is_child=False)
    assert budget.exhausted_run_limit() is None
    assert budget.remaining_run_usd == pytest.approx(0.38)


def test_aggregate_floor_uses_the_minimum_reachable_rate_for_each_component() -> None:
    pricing = ModelPricing(
        input=10,
        output=10,
        cache_read=2,
        cache_write=8,
        tiers=[
            ModelPricingTier(above_input_tokens=100_000, input=1, output=20, cache_read=10, cache_write=2),
            ModelPricingTier(above_input_tokens=110_000, input=5, output=1, cache_read=3, cache_write=3),
            ModelPricingTier(above_input_tokens=120_000, input=0, output=0, cache_read=0, cache_write=0),
        ],
    )
    totals = TokenCounts(input_tokens=90_000, cache_read_tokens=20_000, cache_write_tokens=10_000, output_tokens=10_000)
    assert aggregate_cost_usd(totals, PricedModel(pricing, False)) == (pytest.approx(0.16), False)


@pytest.mark.parametrize(
    ("remainder", "expected", "partial"),
    [
        (0, 1.2, False),
        (25_000, 1.25, False),
        (100_001, 1.400002, True),
        (-1, 1.2, True),
    ],
)
def test_run_reconciles_calls_by_billable_tokens_not_dollars(remainder: int, expected: float, *, partial: bool) -> None:
    priced = {("openai", "long"): PricedModel(LONG_CONTEXT, True)}
    call = ProviderCall(
        provider_attempt_id="request",
        provider="openai",
        model_id="long",
        outcome="completed",
        started_at=0,
        duration_ms=1,
        tokens=TokenCounts(input_tokens=120_000),
    )
    metrics = RunMetrics(tokens=TokenCounts(input_tokens=120_000 + remainder, total_tokens=120_000 + remainder))
    args = {"model_provider": "openai", "model_id": "long", "prices": priced}
    cost, unknown, (settled,) = price_run_usage(metrics, (call, call), **args)
    assert (cost, unknown, settled.cost_usd) == (pytest.approx(expected), partial, 1.2)
    replay, _, (settled_again,) = price_run_usage(metrics, (settled, call), **args)
    assert replay == cost
    assert settled_again == settled
    # Reopening records after a config reload must not recost already settled attempts.
    replay, unknown, _ = price_run_usage(
        RunMetrics(tokens=call.tokens or TokenCounts()),
        (settled,),
        model_provider="openai",
        model_id="long",
        prices={},
    )
    assert (replay, unknown) == (1.2, False)


@pytest.mark.parametrize("split_dispatch", [False, True], ids=["multiple-calls", "multiple-requests"])
def test_summing_request_costs_does_not_add_float_residue(*, split_dispatch: bool) -> None:
    first, second = TokenCounts(input_tokens=8), TokenCounts(input_tokens=5)
    total = first + second
    call = ProviderCall(
        provider_attempt_id="first",
        provider="OpenAI",
        model_id="gpt-x",
        outcome="completed",
        started_at=0,
        duration_ms=1,
        tokens=first,
    )
    calls = (
        (replace(call, tokens=total, request_tokens=(first, second)),)
        if split_dispatch
        else (call, replace(call, provider_attempt_id="second", tokens=second))
    )
    cost, unknown, _ = price_run_usage(
        RunMetrics(tokens=total),
        calls,
        model_provider=call.provider,
        model_id=call.model_id,
        prices={("OpenAI", "gpt-x"): PricedModel(ModelPricing(input=1, output=0), True)},
    )

    assert cost is not None
    assert Decimal(str(cost)) == Decimal("0.000013")
    assert unknown is False


@pytest.mark.parametrize(("updated_input", "expected"), [(None, 1.2), (120_000, 1.2), (80_000, 0.16)])
def test_duplicate_attempt_reuses_cost_when_tokens_are_unchanged(updated_input: int | None, expected: float) -> None:
    tokens = TokenCounts(input_tokens=120_000)
    settled = ProviderCall(
        provider_attempt_id="request",
        provider="openai",
        model_id="long",
        outcome="completed",
        started_at=0,
        duration_ms=1,
        cost_usd=1.2,
        tokens=tokens,
        request_tokens=(tokens,),
    )
    updated = TokenCounts(input_tokens=updated_input) if updated_input is not None else None
    later = replace(settled, tokens=updated, request_tokens=None, cost_usd=None)
    unchanged = (updated or tokens) == tokens

    cost, unknown, calls = price_run_usage(
        RunMetrics(tokens=updated or tokens),
        (settled, later),
        model_provider="openai",
        model_id="long",
        prices={} if unchanged else {("openai", "long"): PricedModel(LONG_CONTEXT, True)},
    )

    expected_call = settled if unchanged else replace(settled, cost_usd=expected, tokens=updated, request_tokens=None)
    assert (cost, unknown, calls) == (expected, False, (expected_call,))


def test_duplicate_attempt_preserves_the_partial_cost_it_reuses() -> None:
    tokens = TokenCounts(input_tokens=120_000).with_totals()
    settled = ProviderCall(
        provider_attempt_id="dispatch",
        provider="GitHub Copilot",
        model_id="long",
        outcome="completed",
        started_at=0,
        duration_ms=1,
        tokens=tokens,
        cost_usd=0.24,
        cost_unknown=True,
    )
    duplicate = replace(settled, cost_usd=None, cost_unknown=False)

    assert price_run_usage(
        RunMetrics(tokens=tokens),
        (settled, duplicate),
        model_provider=settled.provider,
        model_id=settled.model_id,
        prices={},
    ) == (0.24, True, (settled,))


def test_duplicate_attempt_reprices_when_request_tokens_become_known() -> None:
    requests = (TokenCounts(input_tokens=110_000), TokenCounts(input_tokens=10_000))
    tokens = sum(requests, TokenCounts())
    settled = ProviderCall(
        provider_attempt_id="dispatch",
        provider="GitHub Copilot",
        model_id="long",
        outcome="completed",
        started_at=0,
        duration_ms=1,
        tokens=tokens,
        cost_usd=0.24,
        cost_unknown=True,
    )
    later = replace(settled, request_tokens=requests, cost_usd=None, cost_unknown=False)

    cost, unknown, calls = price_run_usage(
        RunMetrics(tokens=tokens),
        (settled, later),
        model_provider=settled.provider,
        model_id=settled.model_id,
        prices={("GitHub Copilot", "long"): PricedModel(LONG_CONTEXT, True)},
    )

    assert (cost, unknown, calls) == (1.12, False, (replace(later, cost_usd=1.12),))


def test_a_tiered_alias_is_not_lost_to_an_equally_weighted_flat_alias() -> None:
    config = Config(
        models={
            "a": ModelConfig(
                provider="openai",
                id="long",
                pricing=ModelPricing(input=10, output=40, cache_read=1, cache_write=15),
            ),
            "z": ModelConfig(provider="openai", id="long", pricing=LONG_CONTEXT),
        },
    )
    assert next(iter(model_prices(config).values())).pricing == LONG_CONTEXT


@pytest.mark.parametrize(
    ("prompt", "tier_cache_rate", "boundary", "expected"),
    [
        (100_000, 0.20, "aggregate", 0.01),  # Cliff is exclusive.
        (120_000, 0.20, "aggregate", None),  # Reachable tier discounts differ.
        (120_000, 0.20, "request", 0.005),
        (120_000, 0.10, "aggregate", 0.01),  # Same discount, despite different prices.
    ],
)
def test_net_cache_discount_depends_on_proven_tariff(
    prompt: int,
    tier_cache_rate: float,
    boundary: str,
    expected: float | None,
) -> None:
    pricing = ModelPricing(
        input=0.4,
        output=1,
        cache_read=0.2,
        tiers=[ModelPricingTier(above_input_tokens=100_000, input=0.3, output=1, cache_read=tier_cache_rate)],
    )
    totals = TokenCounts(input_tokens=prompt, cache_read_tokens=50_000)
    # Deliberately use an inclusive provider: the tier sees input alone, not input + cache.
    savings = cache_savings_usd(totals, PricedModel(pricing, True), per_request=boundary == "request")
    assert savings == (None if expected is None else pytest.approx(expected))


def test_attempt_evidence_keeps_unreported_zero_and_partial_distinct() -> None:
    call = ProviderCall(
        provider_attempt_id="a",
        provider="OpenAI",
        model_id="long",
        started_at=0,
        duration_ms=0,
        outcome="completed",
    )
    reported_zero = replace(call, provider_attempt_id="b", tokens=TokenCounts())
    partial = replace(call, provider_attempt_id="c", outcome="interrupted", tokens=TokenCounts(input_tokens=1))
    evidence = attempt_evidence((call, reported_zero, partial))
    assert [(item.call.tokens, item.partial, len(item.pieces)) for item in evidence] == [
        (None, True, 0),
        (TokenCounts(), False, 0),
        (partial.tokens, True, 1),
    ]
