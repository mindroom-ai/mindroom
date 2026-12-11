"""Monthly per-user spend derived from retained usage."""
# ruff: noqa: D103

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import replace
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING

import pytest

from mindroom.budgets.pricing import PricedModel, cost_usd, model_prices
from mindroom.budgets.spend import SpendSnapshot, _UnpricedModelUsage, collect_monthly_spend, month_bounds
from mindroom.config.agent import AgentConfig, TeamConfig
from mindroom.config.auth import AuthorizationConfig
from mindroom.config.main import Config
from mindroom.config.models import ModelConfig, ModelPricing, ModelPricingTier
from mindroom.constants import RuntimePaths, resolve_runtime_paths
from mindroom.llm.message_meta import MessageMeta, ModelProvenance
from mindroom.llm.messages import Message
from mindroom.llm.runs import RunRecord, RunStatus
from mindroom.llm.usage import MessageMetrics, ModelMetrics, ProviderCall, RunMetrics, TokenCounts
from mindroom.matrix_rtc.call_tools import record_call_token_usage
from mindroom.matrix_rtc.voice_agent import RealtimeCallUsage, _RealtimeResponseUsage
from mindroom.providers.identity import model_identity
from mindroom.providers.registry import build_model_provider
from mindroom.session_storage.agent_storage import create_session_storage
from mindroom.session_storage.types import ConversationSession
from mindroom.tool_system.worker_routing import ToolExecutionIdentity
from mindroom.usage.stats import collect_admin_daily_usage_with_entities, collect_admin_usage
from mindroom.usage.stats_storage import (
    UsageModelMetrics,
    UsageRequestMetrics,
    UsageRunNode,
    UsageSessionRow,
    UsageStorageDiagnostic,
    UsageStorageSource,
)
from mindroom.usage.storage import SYSTEM_USAGE_ENTITY
from tests.runtime_fixture_helpers import test_runtime_paths
from tests.support.sessions import persist_runs, persist_session

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping

ALICE = "@alice:example.test"
BOB = "@bob:example.test"
ALICE_BRIDGE = "@bridge-alice:example.test"
NOW = datetime(2026, 10, 9, 12, tzinfo=UTC)


def _config() -> Config:
    return Config(
        agents={"code": AgentConfig(display_name="Code")},
        teams={"engineering": TeamConfig(display_name="Engineering", role="Team", agents=["code"])},
        models={
            "astra": ModelConfig(
                provider="openai",
                id="gpt-6-astra",
                api_key="key",
                pricing=ModelPricing(input=5, output=30),
            ),
            "luna": ModelConfig(
                provider="openai",
                id="gpt-6-luna",
                api_key="key",
                pricing=ModelPricing(input=0.2, output=1.25),
            ),
            "local": ModelConfig(provider="ollama", id="qwen3.8:27b"),
        },
        authorization=AuthorizationConfig(aliases={ALICE: [ALICE_BRIDGE]}),
        budgets={"fallback_model": "luna", "monthly_limit_usd": 10},
    )


def _paths(tmp_path: Path) -> RuntimePaths:
    return resolve_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=tmp_path / "storage",
        process_env={},
    )


def _source(scope: str = "shared_agent") -> UsageStorageSource:
    agent = None if scope == "team" else "code"
    return UsageStorageSource(
        path=Path("/not-read.db"),
        path_label=f"{scope}.db",
        scope=scope,  # type: ignore[arg-type]
        source_agent_id=agent,
        allowed_agent_ids=frozenset({"code"}),
        requester_isolated=False,
    )


def _provider(config: Config, tmp_path: Path, model_name: str) -> str:
    return build_model_provider(config, _paths(tmp_path), model_name).identity.provider


def _run(
    run_id: str,
    *,
    provider: str,
    model: str,
    created_at: datetime,
    requester_id: str | None = ALICE,
    input_tokens: int = 0,
    output_tokens: int = 0,
    parent_run_id: str | None = None,
    kind: str = "run",
) -> UsageRunNode:
    return UsageRunNode(
        team_id=None,
        requester_id=requester_id,
        run_id=run_id,
        model_provider=provider,
        model=model,
        metrics=MappingProxyType(
            {
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "total_tokens": input_tokens + output_tokens,
            },
        ),
        created_at=created_at.timestamp(),
        parent_run_id=parent_run_id,
        kind=kind,  # type: ignore[arg-type]
    )


def _wire(
    monkeypatch: pytest.MonkeyPatch,
    rows: dict[UsageStorageSource, tuple[UsageRunNode, ...]],
) -> list[float | None]:
    seen_since: list[float | None] = []
    monkeypatch.setattr("mindroom.usage.stats.discover_admin_usage_sources", lambda **_: tuple(rows))

    def iter_rows(
        source: UsageStorageSource,
        *,
        mode: str = "runs",
        since: float | None = None,
    ) -> Iterator[UsageSessionRow | UsageStorageDiagnostic]:
        del mode
        seen_since.append(since)
        is_team = source.scope == "team"
        yield UsageSessionRow(
            source=source,
            entity_id="engineering" if is_team else "code",
            entity_kind="team" if is_team else "agent",
            row_key=f"{source.path_label}-session",
            runs=rows[source],
        )

    monkeypatch.setattr("mindroom.usage.stats.iter_usage_storage_rows", iter_rows)
    return seen_since


def _spend(config: Config, tmp_path: Path) -> object:
    paths = _paths(tmp_path)
    return collect_monthly_spend(config, paths, NOW, model_prices(config))


def test_month_bounds_are_utc_calendar_months() -> None:
    assert month_bounds(NOW) == (date(2026, 10, 1), date(2026, 11, 1))
    assert month_bounds(datetime(2026, 12, 31, 23, tzinfo=UTC)) == (date(2026, 12, 1), date(2027, 1, 1))


def test_spend_prices_each_users_current_month_models(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    config = _config()
    openai = _provider(config, tmp_path, "astra")
    seen_since = _wire(
        monkeypatch,
        {
            _source(): (
                _run(
                    "a1",
                    provider=openai,
                    model="gpt-6-astra",
                    created_at=datetime(2026, 10, 2, tzinfo=UTC),
                    input_tokens=1_000_000,
                ),
                _run(
                    "a0",
                    provider=openai,
                    model="gpt-6-astra",
                    created_at=datetime(2026, 9, 30, 23, tzinfo=UTC),
                    input_tokens=1_000_000,
                ),
                _run(
                    "b1",
                    provider=openai,
                    model="gpt-6-luna",
                    created_at=datetime(2026, 10, 3, tzinfo=UTC),
                    requester_id=BOB,
                    output_tokens=1_000_000,
                ),
            ),
        },
    )

    snapshot = _spend(config, tmp_path)

    assert snapshot.spend_usd == {ALICE: pytest.approx(5.0), BOB: pytest.approx(1.25)}
    assert (snapshot.period_start, snapshot.period_end) == (date(2026, 10, 1), date(2026, 11, 1))
    assert snapshot.unpriced_models == ()
    assert seen_since == [datetime(2026, 9, 30, tzinfo=UTC).timestamp()]


def test_spend_reports_unpriced_models_without_charging(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    config = _config()
    ollama = _provider(config, tmp_path, "local")
    _wire(
        monkeypatch,
        {
            _source(): (
                _run("l1", provider=ollama, model="qwen3.8:27b", created_at=NOW, input_tokens=700, output_tokens=300),
            ),
        },
    )

    snapshot = _spend(config, tmp_path)

    assert snapshot.spend_usd == {}
    assert snapshot.unpriced_models == (_UnpricedModelUsage(provider=ollama, model="qwen3.8:27b", total_tokens=1000),)


def test_spend_ignores_unattributed_usage(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    config = _config()
    openai = _provider(config, tmp_path, "astra")
    _wire(
        monkeypatch,
        {
            _source(): (
                _run("x", provider=openai, model="gpt-6-astra", created_at=NOW, requester_id=None, input_tokens=10),
            ),
        },
    )

    assert _spend(config, tmp_path).spend_usd == {}


def test_spend_charges_team_members_and_helpers_to_the_requester(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _config()
    openai = _provider(config, tmp_path, "astra")
    _wire(
        monkeypatch,
        {
            _source("team"): (
                _run("team-run", provider=openai, model="gpt-6-astra", created_at=NOW, output_tokens=100_000),
                _run(
                    "member-run",
                    provider=openai,
                    model="gpt-6-astra",
                    created_at=NOW,
                    output_tokens=100_000,
                    parent_run_id="team-run",
                ),
            ),
            _source(): (
                _run(
                    "summary",
                    provider=openai,
                    model="gpt-6-luna",
                    created_at=NOW,
                    input_tokens=1_000_000,
                    kind="compaction_summary",
                ),
            ),
        },
    )

    snapshot = _spend(config, tmp_path)

    assert snapshot.spend_usd == {ALICE: pytest.approx(3.0 + 3.0 + 0.2)}


def test_spend_prices_usage_recorded_through_session_storage(tmp_path: Path) -> None:
    """Usage written by real session storage must match the price table's model identities."""
    config = _config()
    paths = _paths(tmp_path)
    model = build_model_provider(config, paths, "astra").identity
    storage = create_session_storage("code", config, paths, None)
    metrics = RunMetrics(
        tokens=TokenCounts(input_tokens=1_000_000, output_tokens=100_000, total_tokens=1_100_000),
        details={
            "model": [
                ModelMetrics(
                    tokens=TokenCounts(input_tokens=1_000_000, output_tokens=100_000, total_tokens=1_100_000),
                    id=model.id,
                    provider=model.provider,
                ),
            ],
        },
    )
    persist_session(
        storage,
        ConversationSession(
            kind="agent",
            session_id="session-1",
            owner_id="code",
            runs=[
                RunRecord(
                    run_id="run-1",
                    user_id=ALICE,
                    model_provider=model.provider,
                    model=model.id,
                    created_at=int(datetime(2026, 10, 3, tzinfo=UTC).timestamp()),
                    metrics=metrics,
                ),
            ],
        ),
    )

    snapshot = collect_monthly_spend(config, paths, NOW, model_prices(config))

    assert snapshot.spend_usd == {ALICE: pytest.approx(5.0 + 3.0)}
    assert snapshot.unpriced_models == ()


@pytest.mark.parametrize("evidence", ["partial-attempts", "complete", "partial-requests"])
def test_spend_charges_a_resumed_run_for_its_requests_this_month(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    evidence: str,
) -> None:
    """A run paused last month and resumed this month is charged for its requests made this month."""
    config = _config()
    paths = _paths(tmp_path)
    model = build_model_provider(config, paths, "astra").identity
    started = int(datetime(2026, 9, 24, tzinfo=UTC).timestamp())
    resumed = int(datetime(2026, 10, 1, tzinfo=UTC).timestamp())

    def request(created_at: int) -> Message:
        return Message(
            role="assistant",
            created_at=created_at,
            meta=MessageMeta(model=ModelProvenance(model.id, model.provider)),
            metrics=MessageMetrics(tokens=TokenCounts(input_tokens=1_000_000, total_tokens=1_000_000)),
        )

    def metrics(tokens: int) -> RunMetrics:
        model_metrics = ModelMetrics(
            tokens=TokenCounts(input_tokens=tokens, total_tokens=tokens),
            id=model.id,
            provider=model.provider,
        )
        return RunMetrics(
            tokens=TokenCounts(input_tokens=tokens, total_tokens=tokens),
            details={"model": [model_metrics]},
        )

    run = RunRecord(
        run_id="run-1",
        user_id=ALICE,
        model_provider=model.provider,
        model=model.id,
        created_at=started,
        status=RunStatus.paused,
        messages=[request(started)],
        metrics=metrics(1_000_000),
    )
    storage = create_session_storage("code", config, paths, None)
    with monkeypatch.context() as clock:
        clock.setattr("mindroom.session_storage.store.time", lambda: started)
        session = persist_session(
            storage,
            ConversationSession(kind="agent", session_id="session-1", owner_id="code", runs=[run]),
        )
        run.status = RunStatus.completed
        run.messages = [*run.messages, request(resumed)]
        if evidence == "partial-requests":
            run.messages.pop(0)
        run.metrics = metrics(2_000_000)
        # The resumed request answered this month, even though its dispatch was at the end of last month.
        dispatches = (resumed - 1,) if evidence == "partial-attempts" else (started - 1, resumed - 1)
        run.provider_calls = [
            ProviderCall(
                provider_attempt_id=f"attempt-{dispatch}",
                provider=model.provider,
                model_id=model.id,
                outcome="completed",
                started_at=dispatch,
                duration_ms=1000,
                tokens=TokenCounts(input_tokens=1_000_000, total_tokens=1_000_000),
            )
            for dispatch in dispatches
        ]
        clock.setattr("mindroom.session_storage.store.time", lambda: resumed)
        persist_runs(storage, session, run)

    snapshot = collect_monthly_spend(config, paths, NOW, model_prices(config))

    assert snapshot.spend_usd == {ALICE: pytest.approx(5.0)}


@pytest.mark.parametrize("follow_up", [False, True])
def test_spend_reconciles_a_legacy_pause_and_a_billed_retry_across_months(
    tmp_path: Path,
    *,
    follow_up: bool,
) -> None:
    """The old message and new attempts together account for the run, without double-counting the follow-up."""
    config = _config()
    claude = ModelConfig(
        provider="anthropic",
        id="claude-sonnet-5-5",
        pricing=ModelPricing(
            input=1,
            output=0,
            tiers=[ModelPricingTier(above_input_tokens=100_000, input=5, output=0)],
        ),
    )
    config.models["claude"] = claude
    model = model_identity(claude)
    started = int(datetime(2026, 9, 30, 23, tzinfo=UTC).timestamp())
    resumed = int(datetime(2026, 10, 1, tzinfo=UTC).timestamp())

    def tokens(count: int) -> TokenCounts:
        return TokenCounts(input_tokens=count).with_totals()

    def request(created_at: int, count: int, *, aggregate: bool = False) -> Message:
        return Message(
            role="assistant",
            created_at=created_at,
            meta=MessageMeta(model=ModelProvenance(model.id, model.provider), aggregate_usage=aggregate),
            metrics=MessageMetrics(tokens=tokens(count)),
        )

    def metrics(count: int) -> RunMetrics:
        billed = tokens(count)
        return RunMetrics(
            tokens=billed,
            details={"model": [ModelMetrics(tokens=billed, id=model.id, provider=model.provider)]},
        )

    paths = _paths(tmp_path)
    storage = create_session_storage("code", config, paths, None)
    run = RunRecord(
        run_id="run-1",
        user_id=ALICE,
        model_provider=model.provider,
        model=model.id,
        created_at=started,
        status=RunStatus.paused,
        messages=[request(started, 10_000)],
        metrics=metrics(10_000),
    )
    session = persist_session(
        storage,
        ConversationSession(kind="agent", session_id="session-1", owner_id="code", runs=[run]),
    )
    run.status = RunStatus.completed
    run.messages.append(request(resumed + 2, 140_000, aggregate=True))
    inputs = [110_000, 30_000]
    if follow_up:
        run.messages.append(request(resumed + 3, 30_000))
        inputs.append(30_000)
    run.metrics = metrics(10_000 + sum(inputs))
    run.provider_calls = [
        ProviderCall(
            provider_attempt_id=f"attempt-{index}",
            provider=model.provider,
            model_id=model.id,
            outcome="failed" if index == 0 else "completed",
            started_at=resumed + index,
            duration_ms=1_000,
            tokens=tokens(count),
            request_tokens=(tokens(count),),
        )
        for index, count in enumerate(inputs)
    ]
    persist_runs(storage, session, run)

    assert collect_monthly_spend(config, paths, NOW, model_prices(config)).spend_usd == {
        ALICE: pytest.approx(0.61 if follow_up else 0.58),
    }
    report = collect_admin_usage(config=config, runtime_paths=paths, include_requests=True, include_daily=True)
    assert [(day.date, day.totals.input_tokens, day.run_count) for day in report.daily_breakdown] == [
        ("2026-09-30", 10_000, 1),
        ("2026-10-01", sum(inputs), 0),
    ]
    assert [row.totals.input_tokens for row in report.request_breakdown] == [10_000, *inputs]
    assert [row.unsplit for row in report.request_breakdown] == [True, *([False] * len(inputs))]
    if follow_up:
        assert report.request_breakdown[-1].created_at == resumed + 3


@pytest.mark.asyncio
async def test_realtime_call_tokens_are_charged_at_the_openai_entry_of_the_speech_model(tmp_path: Path) -> None:
    """A realtime call records its speech model's tokens under the ``openai`` route's name, so that entry prices them."""
    paths = test_runtime_paths(tmp_path)
    config = Config(
        agents={"code": AgentConfig(display_name="Code")},
        models={
            "realtime": ModelConfig(provider="openai", id="gpt-realtime-2.1", pricing=ModelPricing(input=4, output=16)),
        },
    )
    caller = ToolExecutionIdentity(
        channel="matrix",
        agent_name="code",
        requester_id=ALICE,
        room_id="!room:example.test",
        thread_id=None,
        resolved_thread_id=None,
        session_id="call",
    )
    started = int(NOW.timestamp())
    response = _RealtimeResponseUsage(
        created_at=started,
        tokens=TokenCounts(input_tokens=1_000_000, output_tokens=100_000),
    )
    call = RealtimeCallUsage(usage_id="call-1", model="gpt-realtime-2.1", created_at=started, responses=(response,))
    await record_call_token_usage(call, config=config, runtime_paths=paths, execution_identity=caller)

    snapshot = collect_monthly_spend(config, paths, NOW, model_prices(config))

    assert snapshot.spend_usd == {ALICE: pytest.approx(4.0 + 1.6)}
    assert snapshot.unpriced_models == ()


def _spend_from_admin_report(
    config: Config,
    paths: RuntimePaths,
    now: datetime,
    prices: Mapping[tuple[str, str], PricedModel],
) -> SpendSnapshot:
    """Price the full admin report's per-user daily model rows the way monthly spend does."""
    start, end = month_bounds(now)
    since = datetime.combine(start - timedelta(days=1), time(), UTC).timestamp()
    report = collect_admin_usage(config=config, runtime_paths=paths, include_daily=True, since=since)
    spend: defaultdict[str, float] = defaultdict(float)
    unpriced: defaultdict[tuple[str, str], int] = defaultdict(int)
    for user in report.user_breakdown:
        for day in user.daily_breakdown or ():
            if not start <= date.fromisoformat(day.date) < end:
                continue
            for row in day.model_breakdown:
                priced = prices.get((row.model_provider, row.model))
                if priced is None:
                    unpriced[(row.model_provider, row.model)] += row.totals.total_tokens
                elif user.user_id is not None:
                    spend[user.user_id] += cost_usd(row.totals, priced)
    coverage = report.daily_coverage
    assert coverage is not None
    return SpendSnapshot(
        period_start=start,
        period_end=end,
        generated_at=now,
        spend_usd=dict(spend),
        unpriced_models=tuple(
            _UnpricedModelUsage(provider=provider, model=model, total_tokens=tokens)
            for (provider, model), tokens in sorted(unpriced.items())
        ),
        scanned_sources=coverage.scanned_sources,
        unavailable_sources=coverage.unavailable_sources,
    )


def _counters(input_tokens: int, *, cached: bool = False) -> dict[str, int]:
    output_tokens = input_tokens // 4
    return {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": input_tokens + output_tokens,
        "cache_read_tokens": input_tokens // 2 if cached else 0,
    }


def _requested_run(
    run_id: str,
    *requests: tuple[datetime, tuple[str, str], int],
    requester_id: str | None = ALICE,
    parent_run_id: str | None = None,
    kind: str = "run",
    cached: bool = False,
) -> UsageRunNode:
    """Return a run whose requests, each a time, a (provider, model) and input tokens, add up to its model totals."""
    by_model: dict[tuple[str, str], dict[str, int]] = {}
    for _, model, input_tokens in requests:
        counters = by_model.setdefault(model, {})
        for name, value in _counters(input_tokens, cached=cached).items():
            counters[name] = counters.get(name, 0) + value
    provider, model = requests[0][1]
    return UsageRunNode(
        team_id=None,
        requester_id=requester_id,
        run_id=run_id,
        model_provider=provider,
        model=model,
        metrics=MappingProxyType(
            {name: sum(counters[name] for counters in by_model.values()) for name in _counters(0)},
        ),
        parent_run_id=parent_run_id,
        created_at=requests[0][0].timestamp(),
        model_metrics=tuple(
            UsageModelMetrics(model_provider, model_id, MappingProxyType(counters))
            for (model_provider, model_id), counters in by_model.items()
        ),
        requests=tuple(
            UsageRequestMetrics(
                created_at.timestamp(),
                MappingProxyType(_counters(input_tokens, cached=cached)),
                model_provider=model_provider,
                model=model_id,
            )
            for created_at, (model_provider, model_id), input_tokens in requests
        ),
        kind=kind,  # type: ignore[arg-type]
    )


def _usage_row(
    source: UsageStorageSource,
    *runs: UsageRunNode,
    entity_id: str = "code",
    row_key: str = "session",
    runs_available: bool = True,
) -> UsageSessionRow:
    return UsageSessionRow(
        source=source,
        entity_id=entity_id,
        entity_kind="team" if source.scope == "team" else "agent",
        row_key=row_key,
        runs=runs,
        runs_available=runs_available,
    )


def test_monthly_spend_uses_supplied_rates_at_retained_request_boundaries(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _config()
    key = (_provider(config, tmp_path, "astra"), "gpt-6-astra")
    run = _requested_run("tiered", (NOW, key, 80_000), (NOW, key, 120_000))
    _wire(monkeypatch, {_source(): (run,)})
    supplied = PricedModel(
        ModelPricing(input=2, output=0, tiers=[ModelPricingTier(above_input_tokens=100_000, input=4, output=0)]),
        input_includes_cache=True,
    )

    assert collect_monthly_spend(config, _paths(tmp_path), NOW, {key: supplied}).spend_usd == {
        ALICE: pytest.approx(0.64),
    }


@pytest.mark.parametrize(
    ("older_input", "started_ago", "cost", "exported"),
    [
        pytest.param(10_000, 1, 0.61, True, id="resumed"),
        pytest.param(120_000, 1, 0.72, True, id="same-counters-distinct-times"),
        pytest.param(120_000, 20, 0.24, False, id="ambiguous-window"),
    ],
)
def test_resumed_dispatch_enriches_only_a_matched_retained_request(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    older_input: int,
    started_ago: int,
    cost: float,
    *,
    exported: bool,
) -> None:
    """A new attempt can supply boundaries even when only the retained requests cover the whole run."""
    config = _config()
    config.models["claude"] = ModelConfig(
        provider="anthropic",
        id="claude-sonnet-5-5",
        pricing=ModelPricing(
            input=1,
            output=0,
            tiers=[ModelPricingTier(above_input_tokens=100_000, input=5, output=0)],
        ),
    )
    identity = model_identity(config.models["claude"])
    key = (identity.provider, identity.id)
    older = NOW - timedelta(seconds=10)
    run = _requested_run("resumed", (older, key, older_input), (NOW, key, 120_000))
    tokens = TokenCounts(**_counters(120_000))
    resumed = ProviderCall(
        provider_attempt_id="after-resume",
        provider=key[0],
        model_id=key[1],
        outcome="completed",
        started_at=NOW.timestamp() - started_ago,
        duration_ms=1_000 * started_ago,
        tokens=tokens,
        request_tokens=(tokens,),
    )
    _wire(monkeypatch, {_source(): (replace(run, provider_calls=(resumed,)),)})
    paths = _paths(tmp_path)

    assert collect_monthly_spend(config, paths, NOW, model_prices(config)).spend_usd == {ALICE: pytest.approx(cost)}
    (day,), _ = collect_admin_daily_usage_with_entities(config=config, runtime_paths=paths)
    assert day.model_breakdown[0].cost_usd == pytest.approx(cost)
    report = collect_admin_usage(config=config, runtime_paths=paths, include_requests=True)
    assert [(row.created_at, row.totals) for row in report.request_breakdown if not row.unsplit] == (
        [(NOW.timestamp(), tokens)] if exported else []
    )
    assert sum(row.unsplit for row in report.request_breakdown) == (1 if exported else 2)
    assert report.request_coverage is not None
    assert report.request_coverage.unavailable_sources == 1


@pytest.mark.parametrize(
    ("provider", "total_input", "known_inputs", "cost", "partial"),
    [
        pytest.param("claude_code", 120_000, (60_000, 60_000), 0.12, False, id="claude-split"),
        pytest.param("claude_code", 180_000, (60_000,), 0.18, True, id="claude-unattributed-ledger"),
        pytest.param("claude_code", 240_000, (120_000,), 0.72, True, id="claude-known-tier-plus-ledger"),
        pytest.param("claude_code", 120_000, None, 0.12, True, id="claude-legacy"),
        pytest.param("github_copilot", 120_000, (60_000, 60_000), 0.12, False, id="copilot-split"),
        pytest.param("github_copilot", 120_000, None, 0.12, True, id="copilot-legacy"),
        pytest.param("anthropic", 120_000, None, 0.12, True, id="anthropic-legacy"),
        pytest.param("vertexai_claude", 120_000, None, 0.12, True, id="vertex-legacy"),
        pytest.param("anthropic", 120_000, (120_000,), 0.60, False, id="anthropic-single"),
        pytest.param("vertexai_claude", 120_000, (120_000,), 0.60, False, id="vertex-single"),
    ],
)
def test_retained_dispatch_keeps_billable_request_boundaries(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    provider: str,
    total_input: int,
    known_inputs: tuple[int, ...] | None,
    cost: float,
    *,
    partial: bool,
) -> None:
    config = _config()
    model_config = ModelConfig(
        provider=provider,
        id="test-model",
        pricing=ModelPricing(
            input=1,
            output=0,
            tiers=[ModelPricingTier(above_input_tokens=100_000, input=5, output=0)],
        ),
    )
    config.models["dispatch"] = model_config
    identity = model_identity(model_config)
    key = (identity.provider, identity.id)
    run = _requested_run("dispatch", (NOW, key, total_input))
    if known_inputs is None:
        # Older sessions may have a dated snapshot but no attempts at all.
        _wire(monkeypatch, {_source(): (run,)})
        assert collect_monthly_spend(config, _paths(tmp_path), NOW, model_prices(config)).spend_usd == {
            ALICE: pytest.approx(cost),
        }
    call = ProviderCall(
        provider_attempt_id="dispatch",
        provider=key[0],
        model_id=key[1],
        outcome="completed",
        # Matching retained counters keep the completion date even across a month boundary.
        started_at=datetime(2026, 9, 30, 23, tzinfo=UTC).timestamp(),
        duration_ms=1,
        tokens=TokenCounts(**_counters(total_input)),
        request_tokens=None if known_inputs is None else tuple(TokenCounts(**_counters(n)) for n in known_inputs),
    )
    retained = ProviderCall.from_dict(json.loads(json.dumps(call.to_dict())))
    assert retained == call
    _wire(monkeypatch, {_source(): (replace(run, provider_calls=(retained,)),)})
    paths = _paths(tmp_path)

    (day,), _ = collect_admin_daily_usage_with_entities(config=config, runtime_paths=paths)
    (model,) = day.model_breakdown
    assert model.cost_usd == pytest.approx(cost)
    assert collect_monthly_spend(config, paths, NOW, model_prices(config)).spend_usd == {ALICE: pytest.approx(cost)}
    report = collect_admin_usage(config=config, runtime_paths=paths, include_requests=True)
    assert [(row.totals.input_tokens, row.unsplit) for row in report.request_breakdown] == (
        [(total_input, True)] if known_inputs is None else [(count, False) for count in known_inputs]
    )
    assert report.request_coverage is not None
    assert report.request_coverage.unavailable_sources == int(partial)


def test_spend_matches_pricing_the_full_admin_report(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Collecting only per-requester daily usage prices exactly what the admin report's daily rows hold."""
    config = _config()
    paths = _paths(tmp_path)
    astra = (_provider(config, tmp_path, "astra"), "gpt-6-astra")
    luna = (_provider(config, tmp_path, "luna"), "gpt-6-luna")
    local = (_provider(config, tmp_path, "local"), "qwen3.8:27b")

    def at(day: int, hour: int = 12, minute: int = 0, month: int = 10) -> datetime:
        return datetime(2026, month, day, hour, minute, tzinfo=UTC)

    shared = _source()
    team = _source("team")
    private = replace(
        _source(),
        path_label="private_agent.db",
        scope="private_agent",
        requester_isolated=True,
        owner_id=ALICE_BRIDGE,
    )
    system = replace(_source(), path_label="system.db", scope="system", source_agent_id=None)
    damaged = replace(_source(), path_label="damaged.db")
    missing = UsageStorageDiagnostic("missing.db", "partial", "source discovery unavailable", "shared_agent")
    conversation = _usage_row(
        shared,
        _requested_run("first", (at(2, 9), astra, 1_000), (at(2, 9, 5), astra, 2_000)),
        _requested_run("bridged", (at(3), luna, 5_000), requester_id=ALICE_BRIDGE),
        _requested_run("straddling", (at(30, 23, 50, month=9), astra, 3_000), (at(1, 0, 10), luna, 4_000)),
        _requested_run("last-month", (at(30, 10, month=9), astra, 50_000)),
        _requested_run("summary", (at(4), luna, 700), requester_id=BOB, kind="compaction_summary"),
        _requested_run("local", (at(5), local, 900), requester_id=BOB),
        _requested_run("unattributed", (at(5), astra, 800), (at(5, 13), local, 600), requester_id=None),
        replace(_run("undated", provider=astra[0], model=astra[1], created_at=NOW, input_tokens=40), created_at=None),
        row_key="conversation",
    )
    rows: dict[str, tuple[UsageSessionRow | UsageStorageDiagnostic, ...]] = {
        shared.path_label: (
            conversation,
            # A session read twice counts its runs once.
            conversation,
        ),
        team.path_label: (
            _usage_row(
                team,
                _requested_run("leader", (at(7), astra, 1_500)),
                _requested_run(
                    "member",
                    (at(7, 12, 1), luna, 2_500),
                    requester_id=ALICE_BRIDGE,
                    parent_run_id="leader",
                ),
                _requested_run("other-member", (at(7, 12, 2), astra, 3_500), requester_id=BOB, parent_run_id="leader"),
                entity_id="engineering",
            ),
            _usage_row(
                team,
                replace(_requested_run("unusable-models", (at(6), astra, 600), requester_id=BOB), model_metrics=None),
                entity_id="engineering",
                row_key="unusable-models",
            ),
        ),
        private.path_label: (
            _usage_row(
                private,
                _requested_run("owner-run", (at(8), astra, 1_200), requester_id=None),
                _requested_run("guest-run", (at(8), astra, 400), requester_id=BOB),
                _requested_run("helper", (at(8), luna, 300), requester_id=None, kind="compaction_summary"),
            ),
        ),
        system.path_label: (
            _usage_row(
                system,
                _requested_run("routing", (at(9), luna, 1_100), requester_id=BOB, kind="routing"),
                entity_id=SYSTEM_USAGE_ENTITY,
            ),
        ),
        damaged.path_label: (
            _usage_row(damaged, _requested_run("readable", (at(2), astra, 10_000), requester_id=BOB)),
            UsageStorageDiagnostic("damaged.db", "partial", "malformed retained session"),
            _usage_row(damaged, _requested_run("partly-read", (at(3), luna, 20_000)), runs_available=False),
        ),
    }
    monkeypatch.setattr(
        "mindroom.usage.stats.discover_admin_usage_sources",
        lambda **_: (damaged, missing, private, shared, system, team),
    )

    def iter_rows(
        source: UsageStorageSource,
        *,
        since: float | None = None,
    ) -> Iterator[UsageSessionRow | UsageStorageDiagnostic]:
        del since
        yield from rows[source.path_label]

    monkeypatch.setattr("mindroom.usage.stats.iter_usage_storage_rows", iter_rows)
    prices = model_prices(config)

    snapshot = collect_monthly_spend(config, paths, NOW, prices)

    expected = _spend_from_admin_report(config, paths, NOW, prices)
    assert snapshot.spend_usd == pytest.approx(expected.spend_usd)
    assert replace(snapshot, spend_usd={}) == replace(expected, spend_usd={})
    assert set(snapshot.spend_usd) == {ALICE, BOB}
    assert {(model.provider, model.model) for model in snapshot.unpriced_models} == {local, ("unknown", "unknown")}
    assert (snapshot.scanned_sources, snapshot.unavailable_sources) == (5, 4)


@pytest.mark.parametrize(
    ("evidence", "expected", "savings"),
    [
        ("calls", 0.714, 0.306),
        ("requests", 0.714, 0.306),
        ("unreconciled", 0.21, 0.09),
    ],
)
def test_retained_tiers_price_requests_not_daily_totals(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    evidence: str,
    expected: float,
    savings: float,
) -> None:
    config = _config()
    config.models["astra"].pricing = ModelPricing(
        input=1,
        output=2,
        cache_read=0.1,
        tiers=[
            ModelPricingTier(above_input_tokens=100_000, input=5, output=10, cache_read=0.5),
        ],
    )
    key = (_provider(config, tmp_path, "astra"), "gpt-6-astra")
    run = _requested_run("tiered", (NOW, key, 80_000), (NOW, key, 120_000), cached=True)
    if evidence == "calls":
        calls = tuple(
            ProviderCall(
                provider_attempt_id=str(n),
                provider=key[0],
                model_id=key[1],
                outcome="completed",
                started_at=NOW.timestamp(),
                duration_ms=1,
                tokens=TokenCounts(**_counters(n, cached=True)),
            )
            for n in (80_000, 120_000)
        )
        run = replace(run, provider_calls=(*calls, calls[0]), requests=None)
    elif evidence == "unreconciled":
        run = replace(run, requests=run.requests[:1] if run.requests else None)
    source = _source()
    monkeypatch.setattr("mindroom.usage.stats.discover_admin_usage_sources", lambda **_: (source,))
    monkeypatch.setattr(
        "mindroom.usage.stats.iter_usage_storage_rows",
        lambda *_a, **_kw: iter([_usage_row(source, run)]),
    )
    paths = _paths(tmp_path)
    (day,), _ = collect_admin_daily_usage_with_entities(config=config, runtime_paths=paths)
    (model,) = day.model_breakdown
    assert model.cost_usd == pytest.approx(expected)
    assert model.cache_savings_usd == pytest.approx(savings)
    assert "cost_usd" not in model.to_dict()
    assert collect_monthly_spend(config, paths, NOW, model_prices(config)).spend_usd == {ALICE: pytest.approx(expected)}
