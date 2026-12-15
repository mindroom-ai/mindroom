"""Tiered retained costs in seven-day provider analytics."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING

import pytest

from mindroom.config.agent import AgentConfig
from mindroom.config.main import Config
from mindroom.config.models import ModelConfig, ModelPricing, ModelPricingTier
from mindroom.llm.runs import RunRecord, RunStatus
from mindroom.llm.usage import ProviderCall, RunMetrics, TokenCounts
from mindroom.providers.openai.codex_auth import user_codex_usage_scope
from mindroom.session_storage.agent_storage import create_session_storage
from mindroom.session_storage.types import ConversationSession
from mindroom.usage.provider_accounts import discover_accounts
from mindroom.usage.provider_analytics import attribute_7d_usage
from mindroom.usage.provider_limits import _usage_sources_signature
from mindroom.usage.stats import UsageDailyBreakdownRow, UsageModelBreakdownRow, collect_admin_daily_usage_with_entities
from tests.runtime_fixture_helpers import test_runtime_paths
from tests.support.sessions import persist_runs

if TYPE_CHECKING:
    from pathlib import Path


def test_analytics_attribute_precomputed_costs_without_repricing_report_buckets() -> None:
    """An unvalued report row is not new evidence for tariff settlement."""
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

    assert result.top_models_7d[0].cost_usd_7d == pytest.approx(0.39)
    assert result.top_agents_7d[0].cost_usd_7d == pytest.approx(0.39)
    assert result.cache_savings_usd_7d == pytest.approx(0.21)
    before = _usage_sources_signature(config)
    config.models["long"].pricing = pricing.model_copy(update={"tiers": []})
    assert _usage_sources_signature(config) != before


@pytest.mark.parametrize("same_bucket", [True, False], ids=["same-model-day", "different-models-days"])
def test_analytics_omit_cache_savings_when_a_priced_dispatch_has_an_unknown_discount(
    tmp_path: Path,
    same_bucket: bool,
) -> None:
    """A $0.09 read saving cannot offset an unknown write penalty that is at least $0.12."""
    now = datetime(2026, 12, 10, tzinfo=UTC)
    pricing = ModelPricing(
        input=1,
        output=1,
        cache_read=0.1,
        cache_write=2,
        tiers=[ModelPricingTier(above_input_tokens=100_000, input=2, output=2, cache_read=0.2, cache_write=4)],
    )
    config = Config(
        agents={"agent": AgentConfig(display_name="Agent")},
        models={model: ModelConfig(provider="anthropic", id=model, pricing=pricing) for model in ("tiered", "other")},
    )
    read_model, read_at = ("tiered", now) if same_bucket else ("other", now - timedelta(days=1))
    paths = test_runtime_paths(tmp_path)
    storage = create_session_storage("agent", config, paths, None)
    runs = []
    for run_id, model, at, tokens, known_request in (
        ("read", read_model, read_at, TokenCounts(cache_read_tokens=100_000), True),
        ("write", "tiered", now, TokenCounts(cache_write_tokens=120_000), False),
    ):
        runs.append(
            RunRecord(
                run_id=run_id,
                status=RunStatus.completed,
                model_provider="Anthropic",
                model=model,
                created_at=int(at.timestamp()),
                metrics=RunMetrics(tokens=tokens),
                provider_calls=[
                    ProviderCall(
                        provider_attempt_id=run_id,
                        provider="Anthropic",
                        model_id=model,
                        outcome="completed",
                        started_at=at.timestamp(),
                        duration_ms=1,
                        tokens=tokens,
                        request_tokens=(tokens,) if known_request else None,
                    ),
                ],
            ),
        )
    persist_runs(storage, ConversationSession(kind="agent", session_id="session", owner_id="agent"), *runs)

    usage = collect_admin_daily_usage_with_entities(config=config, runtime_paths=paths)
    assert attribute_7d_usage([], usage, config, now).cache_savings_usd_7d is None
    days, _ = usage
    (write_row,) = days[-1].model_breakdown
    assert write_row.cost_usd == pytest.approx(0.25 if same_bucket else 0.24)
    assert write_row.cache_savings_usd is None
    assert write_row.cache_savings_incomplete
    if not same_bucket:
        (read_row,) = days[0].model_breakdown
        assert read_row.cache_savings_usd == pytest.approx(0.09)
        assert not read_row.cache_savings_incomplete


def test_analytics_leave_cost_unknown_for_retained_total_only_usage(tmp_path: Path) -> None:
    """A retained token total without a billable split is not free usage."""
    now = datetime(2026, 12, 10, tzinfo=UTC)
    pricing = ModelPricing(input=1, output=1, tiers=[ModelPricingTier(above_input_tokens=100_000, input=5, output=5)])
    config = Config(
        agents={"agent": AgentConfig(display_name="Agent")},
        models={"long": ModelConfig(provider="openai", id="long", pricing=pricing)},
    )
    paths = test_runtime_paths(tmp_path)
    storage = create_session_storage("agent", config, paths, None)
    persist_runs(
        storage,
        ConversationSession(kind="agent", session_id="session", owner_id="agent"),
        RunRecord(
            run_id="run",
            status=RunStatus.completed,
            model_provider="OpenAI",
            model="long",
            created_at=int(now.timestamp()),
            metrics=RunMetrics(tokens=TokenCounts(total_tokens=120_000)),
        ),
    )

    usage = collect_admin_daily_usage_with_entities(config=config, runtime_paths=paths)
    result = attribute_7d_usage([], usage, config, now)

    (model,) = result.top_models_7d
    assert (model.model, model.tokens_7d) == ("long", 120_000)
    assert model.cost_usd_7d is None


def test_removed_personal_codex_still_prevents_shared_account_attribution(tmp_path: Path) -> None:
    """Removing an alias cannot charge its retained personal usage to the shared account."""
    now = datetime(2026, 12, 14, tzinfo=UTC)
    pricing = ModelPricing(input=1, output=1)
    shared = {
        "default": ModelConfig(provider="codex", id="mixed", pricing=pricing),
        "shared_only": ModelConfig(provider="codex", id="shared-only", pricing=pricing),
    }
    agent = {"agent": AgentConfig(display_name="Agent")}
    work = ModelConfig(
        provider="codex",
        id="mixed",
        extra_kwargs={"auth_scope": "user", "connection": "work"},
    )
    before = Config(agents=agent, models={**shared, "work": work})
    paths = test_runtime_paths(tmp_path)
    storage = create_session_storage("agent", before, paths, None)
    scope = user_codex_usage_scope("@human:example.test", "work")
    runs = []
    for alias, upstream, amount, mark in (
        ("work", "mixed", 60_000, scope),
        ("default", "mixed", 40_000, None),
        ("shared_only", "shared-only", 20_000, None),
    ):
        at = now - timedelta(days=1) if mark else now
        tokens = TokenCounts(input_tokens=amount, total_tokens=amount)
        call = ProviderCall(
            provider_attempt_id=alias,
            model_id=upstream,
            provider="OpenAI Codex",
            outcome="completed",
            started_at=at.timestamp(),
            duration_ms=1,
            tokens=tokens,
            codex_usage_scope=mark,
        )
        runs.append(
            RunRecord(
                run_id=alias,
                status=RunStatus.completed,
                model_provider="OpenAI Codex",
                model=upstream,
                created_at=int(at.timestamp()),
                metrics=RunMetrics(tokens=tokens),
                provider_calls=[call],
            ),
        )
    persist_runs(storage, ConversationSession(kind="agent", session_id="retained", owner_id="agent"), *runs)

    after = Config(agents=agent, models=shared)
    for config in (before, after):
        report = collect_admin_daily_usage_with_entities(config=config, runtime_paths=paths)
        days, _ = report
        assert [day.totals.total_tokens for day in days] == [60_000, 60_000]
        for day in days:
            assert set(day.to_dict()) == {"date", "totals", "run_count", "model_breakdown"}
            assert scope not in repr(day.to_dict())
        result = attribute_7d_usage(discover_accounts(config, paths), report, config, now)
        assert result.tokens_by_account == {"codex:default": 20_000}
        assert result.cost_by_account == {"codex:default": pytest.approx(0.02)}
        assert result.unattributed_tokens_7d == 100_000
        assert result.unattributed_cost_usd_7d == pytest.approx(0.10)
        assert sum(model.tokens_7d for model in result.top_models_7d) == 120_000
        assert sum(model.cost_usd_7d or 0 for model in result.top_models_7d) == pytest.approx(0.12)
