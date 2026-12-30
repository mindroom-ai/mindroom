"""Tiered retained costs in seven-day provider analytics."""

from __future__ import annotations

import asyncio
import signal
import sys
from dataclasses import asdict
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Any
from unittest.mock import AsyncMock

import pytest

from mindroom.config.agent import AgentConfig
from mindroom.config.main import Config
from mindroom.config.models import ModelConfig, ModelPricing, ModelPricingTier
from mindroom.constants import resolve_runtime_paths
from mindroom.llm.runs import RunRecord, RunStatus
from mindroom.llm.usage import ProviderCall, RunMetrics, TokenCounts
from mindroom.providers.identity import model_identity
from mindroom.providers.openai.codex_auth import user_codex_usage_scope
from mindroom.session_storage.agent_storage import create_session_storage
from mindroom.session_storage.types import ConversationSession
from mindroom.usage import provider_limits, provider_probes
from mindroom.usage.provider_accounts import discover_accounts
from mindroom.usage.provider_analytics import TokenMix, attribute_7d_usage
from mindroom.usage.provider_limits import _usage_sources_signature, get_provider_usage_snapshot
from mindroom.usage.provider_usage_scan import scan_provider_usage
from mindroom.usage.stats import UsageDailyBreakdownRow, UsageModelBreakdownRow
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


@pytest.mark.parametrize("change", ["remove-alias", "repoint-alias", "ambient-and-explicit"])
def test_claude_history_keeps_only_provider_attribution_after_profile_changes(tmp_path: Path, change: str) -> None:
    """The sole current profile cannot lay claim to rows that do not identify their original profile."""
    primary = ModelConfig(provider="claude_code", id="claude-invented", extra_kwargs={"config_dir": "/profiles/one"})
    backup = primary.model_copy(update={"extra_kwargs": {"config_dir": "/profiles/two"}})
    before = Config(models={"default": primary, "backup": backup})
    current = {
        "remove-alias": primary,
        "repoint-alias": primary.model_copy(update={"extra_kwargs": {"config_dir": "/profiles/three"}}),
        "ambient-and-explicit": primary.model_copy(update={"extra_kwargs": {}}),
    }[change]
    after = Config(models={"default": current, **({"backup": backup} if change == "ambient-and-explicit" else {})})
    now = datetime(2026, 12, 10, tzinfo=UTC)
    identity = model_identity(primary)
    totals = TokenCounts(input_tokens=100_000, total_tokens=100_000)
    model = UsageModelBreakdownRow(identity.provider, identity.id, totals, 2, cost_usd=0.1)
    day = UsageDailyBreakdownRow(now.date().isoformat(), totals, 2, (model,))
    report = (day,), {"agent": (day,)}

    paths = test_runtime_paths(tmp_path)
    for config in (before, after):
        result = attribute_7d_usage(discover_accounts(config, paths), report, config, now)
        assert result.tokens_by_account == {"claude_code:provider": 100_000}
        assert {key: cost for key, cost in result.cost_by_account.items() if cost is not None} == {
            "claude_code:provider": 0.1,
        }
        assert result.mix_by_account == {"claude_code:provider": TokenMix(input_tokens=100_000)}
        assert (result.unattributed_tokens_7d, result.unattributed_cost_usd_7d) == (0, None)
        (daily,) = result.daily_7d
        assert daily.by_account == {"claude_code:provider": 100_000}
        assert daily.cost_by_account == {"claude_code:provider": 0.1}
        assert (daily.unattributed_tokens, daily.unattributed_cost_usd) == (0, None)
        (rollup,) = result.top_models_7d
        assert (rollup.account_id, rollup.tokens_7d, rollup.cost_usd_7d) == (None, 100_000, 0.1)


@pytest.mark.parametrize("same_bucket", [True, False], ids=["same-model-day", "different-models-days"])
@pytest.mark.asyncio
async def test_analytics_omit_cache_savings_when_a_priced_dispatch_has_an_unknown_discount(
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

    key = (paths.config_path, paths.storage_root, _usage_sources_signature(config))
    usage = await provider_limits._ensure_usage_refresh(config, paths, key, 0, provider_limits._CACHE_EPOCH[0])
    assert attribute_7d_usage([], usage, config, now).cache_savings_usd_7d is None
    days, by_entity = usage
    (write_row,) = days[-1].model_breakdown
    assert write_row.cost_usd == pytest.approx(0.25 if same_bucket else 0.24)
    assert write_row.cache_savings_usd is None
    assert write_row.cache_savings_incomplete
    if not same_bucket:
        (read_row,) = days[0].model_breakdown
        assert read_row.cache_savings_usd == pytest.approx(0.09)
        assert not read_row.cache_savings_incomplete
    # Dataclass equality ignores the internal pricing and completeness fields.
    assert tuple(map(asdict, by_entity["agent"])) == tuple(map(asdict, days))


@pytest.mark.asyncio
async def test_analytics_leave_cost_unknown_for_retained_total_only_usage(tmp_path: Path) -> None:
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

    usage = await scan_provider_usage(config=config, runtime_paths=paths, since=0)
    result = attribute_7d_usage([], usage, config, now)

    (model,) = result.top_models_7d
    assert (model.model, model.tokens_7d) == ("long", 120_000)
    assert model.cost_usd_7d is None


@pytest.mark.asyncio
async def test_removed_personal_codex_still_prevents_shared_account_attribution(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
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
    paths = resolve_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=tmp_path / "state",
        process_env={"MINDROOM_SESSION_STORAGE_PATH": "separate session volume"},
    )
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

    spawn_calls: list[str] = []
    spawn = asyncio.create_subprocess_exec
    monkeypatch.setenv("FIXTURE_PROVIDER_SECRET", "synthetic-secret")

    async def record_spawn(program: str, *args: str, **kwargs: Any) -> asyncio.subprocess.Process:  # noqa: ANN401
        spawn_calls.append(program)
        assert "FIXTURE_PROVIDER_SECRET" not in kwargs["env"]
        return await spawn(program, *args, **kwargs)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", record_spawn)
    probe = AsyncMock(return_value=provider_probes.ProbeResult(unavailable_reason="not_signed_in"))
    monkeypatch.setattr(provider_limits, "probe_codex", probe)
    after = Config(agents=agent, models=shared)
    for config in (before, after):
        key = (paths.config_path, paths.storage_root, _usage_sources_signature(config))
        report = await provider_limits._ensure_usage_refresh(config, paths, key, 0, provider_limits._CACHE_EPOCH[0])
        days, _ = report
        assert [day.totals.total_tokens for day in days] == [60_000, 60_000]
        assert days[0].ambiguous_account_keys == {("OpenAI Codex", "mixed")}
        assert not days[1].ambiguous_account_keys
        for day in days:
            assert set(day.to_dict()) == {"date", "totals", "run_count", "model_breakdown"}
            assert scope not in repr(day.to_dict())
        result = await get_provider_usage_snapshot(config=config, runtime_paths=paths, now=now)
        real, group = result.accounts
        assert (real.id, real.model_keys, real.tokens_7d, real.cost_usd_7d) == (
            "codex:default",
            ("default", "shared_only"),
            20_000,
            0.02,
        )
        assert group.to_dict() == {
            "id": "codex:provider",
            "provider": "OpenAI Codex",
            "display_name": "OpenAI Codex",
            "model_keys": [],
            "windows": [],
            "stale": False,
            "tokens_7d": 100_000,
            "cost_usd_7d": 0.1,
            "cost_estimated": True,
            "token_mix_7d": TokenMix(input_tokens=100_000).to_dict(),
        }
        assert (result.unattributed_tokens_7d, result.unattributed_cost_usd_7d) == (0, None)
        assert [day.by_account for day in result.daily_7d] == [
            {"codex:provider": 60_000},
            {"codex:provider": 40_000, "codex:default": 20_000},
        ]
        assert [day.cost_by_account for day in result.daily_7d] == [
            {"codex:provider": 0.06},
            {"codex:provider": 0.04, "codex:default": 0.02},
        ]
        assert [(m.account_id, m.tokens_7d, m.cost_usd_7d) for m in result.top_models_7d] == [
            (None, 100_000, 0.1),
            ("codex:default", 20_000, 0.02),
        ]
        assert scope not in repr(result.to_dict())
    assert len(spawn_calls) == 2
    assert probe.await_count == 2


@pytest.mark.parametrize("during_spawn", [True, False], ids=["spawn", "communicate"])
@pytest.mark.asyncio
async def test_cancelled_provider_usage_scan_reaps_child(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    during_spawn: bool,
) -> None:
    """Cancelling the actual refresh (not a shielded observer) kills and reaps its leaf child."""
    arrived = asyncio.Event()
    finish_spawn = asyncio.Event()
    spawn = asyncio.create_subprocess_exec
    children: list[asyncio.subprocess.Process] = []

    async def delayed_child(*_args: str, **kwargs: Any) -> asyncio.subprocess.Process:  # noqa: ANN401
        child = await spawn(sys.executable, "-IB", "-c", "import signal; signal.pause()", **kwargs)
        children.append(child)
        if during_spawn:
            arrived.set()
            await finish_spawn.wait()
        else:
            communicate = child.communicate

            async def observe_input(payload: bytes | None = None) -> tuple[bytes, bytes]:
                if payload is not None:
                    arrived.set()
                return await communicate(payload)

            monkeypatch.setattr(child, "communicate", observe_input)
        return child

    monkeypatch.setattr(asyncio, "create_subprocess_exec", delayed_child)
    task = asyncio.create_task(
        scan_provider_usage(
            config=Config(agents={"agent": AgentConfig(display_name="Agent")}),
            runtime_paths=test_runtime_paths(tmp_path),
            since=0,
        ),
    )
    try:
        await asyncio.wait_for(arrived.wait(), timeout=5)
    finally:
        task.cancel()
        finish_spawn.set()
        with pytest.raises(asyncio.CancelledError):
            await task
    (child,) = children
    assert child.returncode == -signal.SIGKILL
