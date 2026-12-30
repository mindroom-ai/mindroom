"""Monthly per-user spend derived from retained usage."""
# ruff: noqa: D103

from __future__ import annotations

import asyncio
import json
import threading
from collections import defaultdict
from dataclasses import replace
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path
from types import MappingProxyType, SimpleNamespace
from typing import TYPE_CHECKING

import pytest
from anthropic.types import Usage

from mindroom.ai import ai_response
from mindroom.budgets.monitor import BudgetMonitor
from mindroom.budgets.pricing import PricedModel, cost_usd, is_priced_model, model_prices
from mindroom.budgets.spend import SpendSnapshot, _UnpricedModelUsage, collect_monthly_spend, month_bounds
from mindroom.config.agent import AgentConfig, TeamConfig
from mindroom.config.auth import AuthorizationConfig
from mindroom.config.main import Config
from mindroom.config.models import ModelConfig, ModelPricing, ModelPricingTier
from mindroom.helper_usage import HelperUsageOwner, record_helper_usage
from mindroom.history.session_context import create_scope_session_storage
from mindroom.history.types import HistoryScope
from mindroom.llm.message_meta import MessageMeta, ModelProvenance
from mindroom.llm.messages import Message
from mindroom.llm.runs import PROVIDER_CALLS_INCOMPLETE, RunRecord, RunStatus, TeamRunRecord
from mindroom.llm.usage import Decoded, MessageMetrics, ModelMetrics, ProviderCall, RunMetrics, TokenCounts
from mindroom.matrix_rtc.call_tools import record_call_token_usage
from mindroom.matrix_rtc.voice_agent import RealtimeCallUsage, _RealtimeResponseUsage
from mindroom.memory._mem0_usage import counted_mem0_usage, install_mem0_usage_capture, mem0_usage
from mindroom.providers.identity import model_identity
from mindroom.providers.registry import build_model_provider
from mindroom.response_turn import TurnSinks
from mindroom.run_metadata_keys import CONTINUED_RUNS_METADATA_KEY
from mindroom.session_storage.agent_storage import create_session_storage
from mindroom.session_storage.store import persist_to
from mindroom.session_storage.types import ConversationSession
from mindroom.tool_system.worker_routing import ToolExecutionIdentity
from mindroom.usage import stats
from mindroom.usage.evidence import BillableEvidence
from mindroom.usage.settlement import price_run_usage
from mindroom.usage.stats import UsageRequestBreakdownRow, collect_admin_usage
from mindroom.usage.stats_storage import (
    UsageModelMetrics,
    UsageRequestMetrics,
    UsageRunNode,
    UsageSessionRow,
    UsageStorageDiagnostic,
    UsageStorageSource,
    discover_admin_usage_sources,
    retained_evidence,
)
from mindroom.usage.storage import SYSTEM_USAGE_ENTITY
from mindroom.usage.turn import turn_budget_quote, with_prior_usage
from tests.fakes.scripted_model import ScriptedModel, answer, usage
from tests.identity_helpers import persist_entity_accounts
from tests.providers.golden_support import pipeline_provider
from tests.runtime_fixture_helpers import test_runtime_paths
from tests.support.sessions import persist_runs, persist_session
from tests.support.turn_mocks import install_model_providers, make_turn_context
from tests.support.usage import usage_paths

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping

    from mindroom.constants import RuntimePaths

ALICE = "@alice:example.test"
BOB = "@bob:example.test"
ALICE_BRIDGE = "@bridge-alice:example.test"
NOW = datetime(2026, 10, 9, 12, tzinfo=UTC)


def _daily_usage(
    config: Config,
    sources: tuple[UsageStorageSource | UsageStorageDiagnostic, ...],
) -> stats.DailyUsageScan:
    return stats.collect_admin_daily_usage_with_entities(
        prices=model_prices(config),
        sources=sources,
    )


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


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "ordering",
    ["member", "retry", "updated-row", "updated-attempt", "updated-counters", "incomplete", "settled"],
)
async def test_finish_debits_only_work_missing_from_the_last_successful_scan(  # noqa: C901, PLR0915
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    ordering: str,
) -> None:
    """Read actual ledger rows before an uncovered leg finishes, then fail the next scan."""
    config, paths = _config(), usage_paths(tmp_path)
    model = model_identity(config.models["astra"])
    is_team = ordering in {"member", "incomplete", "settled"}
    scope = (
        HistoryScope(kind="team", scope_id="engineering") if is_team else HistoryScope(kind="agent", scope_id="code")
    )
    store = create_scope_session_storage(scope=scope, config=config, runtime_paths=paths, execution_identity=None)
    session = ConversationSession(session_id="session", kind=scope.kind, owner_id=scope.scope_id)
    monitor = BudgetMonitor(runtime_paths=paths, config_provider=lambda: config, clock=lambda: NOW)
    monkeypatch.setattr("mindroom.session_storage.store.time", lambda: NOW.timestamp())

    def leg(run_id: str, count: int, *, parent: str | None = None) -> RunRecord:
        tokens = TokenCounts(input_tokens=count).with_totals()
        return RunRecord(
            run_id=run_id,
            session_id=session.session_id,
            parent_run_id=parent,
            user_id=ALICE_BRIDGE,
            model=model.id,
            model_provider=model.provider,
            created_at=int(NOW.timestamp()),
            status=RunStatus.completed,
            metrics=RunMetrics(tokens=tokens),
            provider_calls=[
                ProviderCall(
                    provider_attempt_id=f"{run_id}-attempt",
                    run_id=run_id,
                    parent_run_id=parent,
                    provider=model.provider,
                    model_id=model.id,
                    started_at=NOW.timestamp(),
                    duration_ms=1,
                    outcome="completed",
                    tokens=tokens,
                ),
            ],
        )

    first = leg("first", 2_000, parent="last" if is_team else None)
    if ordering == "updated-counters":
        first.provider_calls = []
    await persist_to(store, session, replays=lambda _: is_team)(first)
    if ordering == "retry":
        assert store.get_run(first.run_id) is None  # Ledger only, not visible to conversation replay.
    await monitor._scan(requested=True)
    assert monitor._spend_usd(ALICE) == pytest.approx(0.01)
    last = leg("last", 6_000)
    if ordering == "settled":
        last.provider_calls = [replace(last.provider_calls[0], cost_usd=0.25)]
    if is_team:
        record = TeamRunRecord(
            run_id=last.run_id,
            session_id=session.session_id,
            team_id=scope.scope_id,
            user_id=last.user_id,
            created_at=last.created_at,
            status=last.status,
            model=last.model,
            model_provider=last.model_provider,
            metrics=last.metrics,
            provider_calls=last.provider_calls,
            ended_member_runs=[first],
            metadata={PROVIDER_CALLS_INCOMPLETE: ordering == "incomplete"},
        )
    elif ordering == "retry":
        for leg_record, count in [(first, 2_000), (last, 6_000)]:
            leg_record.metrics = RunMetrics()
            leg_record.metrics.add(
                MessageMetrics(tokens=TokenCounts(input_tokens=count).with_totals()),
                model_id=model.id,
                provider=model.provider,
            )
        assert first.metrics is not None
        last.metadata = with_prior_usage(None, {first.run_id: first.metrics})
        last.prior_provider_calls = store.run_provider_calls(session.session_id, (first.run_id,), include_members=False)
        assert last.prior_provider_calls == Decoded(tuple(first.provider_calls))
        record = last
    else:
        record = leg(first.run_id, 8_000)
        if ordering == "updated-row":
            record.provider_calls = [*first.provider_calls, replace(last.provider_calls[0], run_id=record.run_id)]
        elif ordering == "updated-counters":
            record.provider_calls = []
    await persist_to(store, session)(record)
    successful = monitor._snapshot
    with monkeypatch.context() as failed:

        def unreadable(*_args: object) -> SpendSnapshot:
            raise OSError

        failed.setattr("mindroom.budgets.monitor.collect_monthly_spend", unreadable)
        await monitor._scan(requested=True)
    assert monitor._snapshot is successful

    quote = turn_budget_quote(record, config, completed=True)
    assert quote is not None
    total = 0.26 if ordering == "settled" else 0.04
    assert quote(config) == (None if ordering == "incomplete" else pytest.approx(total))
    monitor.response_finished(ALICE_BRIDGE, quote, NOW)
    assert monitor._wake.is_set() is (ordering == "incomplete")
    assert monitor._spend_usd(ALICE) == pytest.approx(0.01 if ordering == "incomplete" else total)
    await monitor._scan(requested=True)
    assert monitor._spend_usd(ALICE) == pytest.approx(0.04)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "covered",
    ["current", "mixed-month", "old-month", "unidentified", "settled-without-counters", "interrupted"],
)
async def test_dated_turn_replaces_only_covered_current_month_roots(tmp_path: Path, covered: str) -> None:
    config, paths = _config(), usage_paths(tmp_path)
    unpriced = covered in {"settled-without-counters", "interrupted"}
    if unpriced:
        config.models["astra"].pricing = None
    monitor = BudgetMonitor(runtime_paths=paths, config_provider=lambda: config, clock=lambda: NOW)
    await monitor._scan(requested=True)
    model = model_identity(config.models["astra"])
    tokens = TokenCounts(input_tokens=1_000).with_totals()
    metrics = RunMetrics(tokens=tokens)
    old = datetime(2026, 9, 28, 12, tzinfo=UTC).timestamp()
    first = ProviderCall(
        provider_attempt_id="first",
        run_id="first",
        provider=model.provider,
        model_id=model.id,
        started_at=old if covered in {"mixed-month", "old-month"} else NOW.timestamp(),
        duration_ms=100,
        outcome="completed",
        tokens=tokens,
        cost_usd=7.0,
    )
    last = replace(
        first,
        provider_attempt_id="last",
        run_id=None if covered == "unidentified" else "last",
        started_at=old if covered == "old-month" else NOW.timestamp(),
    )
    if covered == "settled-without-counters":
        # With no verified tariff or counters, even a currently unpriced model cannot clear this old quote.
        first = replace(first, outcome="failed", tokens=None)
    if covered == "interrupted":
        first = replace(first, outcome="interrupted", cost_usd=None)
    assert is_priced_model(config, "astra") is not unpriced
    record = RunRecord(
        run_id="last",
        session_id="session",
        model=model.id,
        model_provider=model.provider,
        metrics=metrics,
        provider_calls=[last],
        prior_provider_calls=Decoded((first,)),
        metadata=with_prior_usage(None, {"first": RunMetrics() if first.tokens is None else metrics}),
    )
    quote = turn_budget_quote(record, config, completed=True, require_dated=True)
    monitor.response_finished(ALICE, quote, NOW)
    assert monitor._spend_usd(ALICE) == pytest.approx(0.01 if covered == "current" else 0)
    assert monitor._wake.is_set() is (covered != "current")


@pytest.mark.asyncio
async def test_failed_retry_replaces_booked_predecessor_but_not_other_spend(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    generation, paths = _config(), usage_paths(tmp_path)
    generation.memory.backend = "none"
    generation.agents["code"].model = "astra"
    persist_entity_accounts(generation, paths)
    live = generation.model_copy(deep=True)
    live.models["astra"].pricing = ModelPricing(input=50, output=30)
    clock = datetime.now(UTC)
    current = generation
    monitor = BudgetMonitor(runtime_paths=paths, config_provider=lambda: current, clock=lambda: clock)
    model = model_identity(generation.models["astra"])
    store = create_session_storage("code", generation, paths, None)
    session = ConversationSession(session_id="session", kind="agent", owner_id="code")
    history = RunRecord(
        run_id="history-only",
        session_id=session.session_id,
        user_id=ALICE,
        created_at=int(clock.timestamp()),
        model=model.id,
        model_provider=model.provider,
        metrics=RunMetrics(tokens=TokenCounts(input_tokens=4_000).with_totals()),
    )
    await persist_to(store, session)(history)
    ids: list[str] = []

    async def fail_retry(run_id: str, _model_name: str) -> None:
        nonlocal current
        ids.append(run_id)
        if len(ids) == 2:
            # A helper may be attributed to the requester without belonging to the turn's own quote.
            await persist_to(store, session, replays=lambda _: False, usage_kind="routing")(
                replace(history, run_id="routing"),
            )
            await monitor._scan(requested=True)
            assert monitor._spend_usd(ALICE) == pytest.approx(0.05)
            current = live
            msg = "Retry could not start"
            raise RuntimeError(msg)

    install_model_providers(
        monkeypatch,
        {"astra": pipeline_provider(ScriptedModel([answer("", usage(2_000, 0))], identity=model))},
    )
    # The independent history link is not a carried spend leg.
    ctx = replace(make_turn_context("code", session_id=session.session_id, requester_id=ALICE), prompt="Retry this")
    result = await ai_response(ctx, paths, generation, sinks=TurnSinks(on_attempt_start=fail_retry))
    assert result.failed is not None
    assert result.failed.record is not None
    # Add the link on the terminal record only, to exercise ownership without initiating recovery.
    result.failed.record.metadata = {
        **(result.failed.record.metadata or {}),
        CONTINUED_RUNS_METADATA_KEY: [history.run_id],
    }
    quote = result.budget_quote(generation)
    assert quote is not None
    assert quote(live) == pytest.approx(0.10)
    monitor.response_finished(ALICE, quote, clock)
    assert not monitor._wake.is_set()
    assert monitor._spend_usd(ALICE) == pytest.approx(0.14)
    await monitor._scan(requested=True)
    assert monitor._spend_usd(ALICE) == pytest.approx(0.50)


@pytest.mark.asyncio
@pytest.mark.parametrize("ordering", ["unread", "read", "removed", "failed", "cancelled", "disabled", "rollover"])
async def test_finish_while_a_scan_is_waiting_to_publish(  # noqa: PLR0915
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    ordering: str,
) -> None:
    generation, paths = _config(), usage_paths(tmp_path)
    live = generation
    now = NOW
    monitor = BudgetMonitor(runtime_paths=paths, config_provider=lambda: live, clock=lambda: now)
    store = create_scope_session_storage(
        scope=HistoryScope(kind="agent", scope_id="code"),
        config=generation,
        runtime_paths=paths,
        execution_identity=None,
    )
    session = ConversationSession(session_id="session", kind="agent", owner_id="code")
    model = model_identity(generation.models["astra"])
    record = RunRecord(
        run_id="new",
        session_id=session.session_id,
        user_id=ALICE,
        created_at=int(NOW.timestamp()),
        model=model.id,
        model_provider=model.provider,
        status=RunStatus.completed,
        metrics=RunMetrics(tokens=TokenCounts(input_tokens=2_000).with_totals()),
    )
    monkeypatch.setattr("mindroom.session_storage.store.time", lambda: NOW.timestamp())
    await monitor._scan(requested=True)
    previous = monitor._snapshot
    persist = persist_to(store, session)
    if ordering != "unread":
        await persist(record)
    read, publish = asyncio.Event(), threading.Event()
    loop = asyncio.get_running_loop()

    def hold_publication(*_args: object) -> SpendSnapshot:
        snapshot = collect_monthly_spend(generation, paths, NOW, model_prices(generation))
        loop.call_soon_threadsafe(read.set)
        assert publish.wait(5)
        if ordering == "failed":
            raise OSError
        return snapshot

    with monkeypatch.context() as scan_patch:
        scan_patch.setattr("mindroom.budgets.monitor.collect_monthly_spend", hold_publication)
        task = asyncio.create_task(monitor._scan(requested=True))
        try:
            await asyncio.wait_for(read.wait(), 5)
            if ordering == "unread":
                await persist(record)
            if ordering == "removed":
                live = generation.model_copy(deep=True)
                live.models["astra"].pricing = None
            monitor.response_finished(ALICE, turn_budget_quote(record, generation, completed=True), NOW)
            expected = 0.0 if ordering == "removed" else 0.01
            assert monitor._spend_usd(ALICE) == pytest.approx(expected)
            if ordering == "disabled":
                live = generation.model_copy(update={"budgets": None})
                await monitor.sync(live)
                assert monitor._spend_usd(ALICE) == 0.0
            if ordering == "rollover":
                now = NOW.replace(month=11)
                monitor.response_finished(ALICE, turn_budget_quote(record, generation, completed=True), NOW)
                assert monitor._wake.is_set()
            if ordering == "cancelled":
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await task
        finally:
            publish.set()
        if ordering != "cancelled":
            await task
    assert monitor._during_scan is None
    assert (monitor._snapshot is previous) is (ordering in {"failed", "cancelled", "rollover"})
    assert monitor._spend_usd(ALICE) == pytest.approx(0.0 if ordering in {"disabled", "rollover"} else expected)
    live = generation if ordering == "disabled" else live
    await monitor._scan(requested=True)
    assert monitor._spend_usd(ALICE) == pytest.approx(0.0 if ordering == "rollover" else expected)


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
    return build_model_provider(config, usage_paths(tmp_path), model_name).identity.provider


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
    paths = usage_paths(tmp_path)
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
    paths = usage_paths(tmp_path)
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


@pytest.mark.parametrize(
    ("model_name", "evidence"),
    [
        ("astra", "partial-attempts"),
        ("astra", "complete"),
        ("astra", "partial-requests"),
        ("claude", "partial-attempts"),
    ],
)
def test_spend_charges_a_resumed_run_for_its_requests_this_month(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    model_name: str,
    evidence: str,
) -> None:
    """A run paused last month and resumed this month is charged for its requests made this month."""
    config = _config()
    config.models["claude"] = ModelConfig(
        provider="anthropic",
        id="claude-sonnet-5-6",
        pricing=ModelPricing(
            input=1,
            output=0,
            tiers=[ModelPricingTier(above_input_tokens=100_000, input=5, output=0)],
        ),
    )
    paths = usage_paths(tmp_path)
    model = model_identity(config.models[model_name])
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
                tokens=TokenCounts(input_tokens=1_000_000).with_totals(),
                request_tokens=(TokenCounts(input_tokens=1_000_000).with_totals(),),
            )
            for dispatch in dispatches
        ]
        clock.setattr("mindroom.session_storage.store.time", lambda: resumed)
        persist_runs(storage, session, run)

    snapshot = collect_monthly_spend(config, paths, NOW, model_prices(config))

    assert snapshot.spend_usd == {ALICE: pytest.approx(5.0)}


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

    assert collect_monthly_spend(config, usage_paths(tmp_path), NOW, {key: supplied}).spend_usd == {
        ALICE: pytest.approx(0.64),
    }


@pytest.mark.asyncio
async def test_anthropic_memory_extraction_charges_and_exports_one_request(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _config()
    paths = usage_paths(tmp_path)
    model = "claude-sonnet-5-6"
    config.models["extraction"] = ModelConfig(
        provider="anthropic",
        id=model,
        pricing=ModelPricing(
            input=1,
            output=0,
            tiers=[ModelPricingTier(above_input_tokens=100_000, input=5, output=0)],
        ),
    )
    reply = SimpleNamespace(usage=Usage(input_tokens=120_000, output_tokens=0))
    llm = SimpleNamespace(
        config=SimpleNamespace(model=model),
        client=SimpleNamespace(messages=SimpleNamespace(create=lambda: reply)),
    )
    monkeypatch.setattr("mindroom.memory._mem0_usage.time", NOW.timestamp)
    install_mem0_usage_capture(llm, "anthropic")
    with counted_mem0_usage() as calls:
        llm.client.messages.create()
    extraction = mem0_usage(calls)
    assert extraction is not None
    owner = HelperUsageOwner(
        storage_factory=lambda: create_session_storage("code", config, paths, None),
        session_id="session",
        initial_session=ConversationSession(kind="agent", session_id="session", owner_id="code"),
    )
    await record_helper_usage(extraction, owner=owner, kind="memory_extraction", requester_id=ALICE)

    assert collect_monthly_spend(config, paths, NOW, model_prices(config)).spend_usd == {ALICE: pytest.approx(0.60)}
    report = collect_admin_usage(config=config, runtime_paths=paths, include_requests=True)
    assert report.request_breakdown == (
        UsageRequestBreakdownRow(
            entity="code",
            user_id=ALICE,
            model_provider="Anthropic",
            model=model,
            kind="memory_extraction",
            created_at=NOW.timestamp(),
            totals=TokenCounts(input_tokens=120_000).with_totals(),
        ),
    )
    assert report.request_coverage is not None
    assert report.request_coverage.unavailable_sources == 0


@pytest.mark.parametrize(
    ("provider", "total_input", "known_inputs", "cost", "partial"),
    [
        pytest.param("claude_code", 120_000, (60_000, 60_000), 0.12, False, id="claude-split"),
        pytest.param("claude_code", 180_000, (60_000,), 0.18, True, id="claude-unattributed-ledger"),
        pytest.param("claude_code", 240_000, (120_000,), 0.72, True, id="claude-known-tier-plus-ledger"),
        pytest.param("claude_code", 120_000, None, 0.12, True, id="claude-legacy"),
        pytest.param("github_copilot", 120_000, (60_000, 60_000), 0.12, False, id="copilot-split"),
        pytest.param("github_copilot", 120_000, None, 0.12, True, id="copilot-legacy"),
        pytest.param("anthropic", 120_000, None, 0.12, True, id="anthropic-unproven"),
        pytest.param("anthropic", 120_000, (120_000,), 0.60, False, id="anthropic-singleton"),
        pytest.param("anthropic", 120_000, (60_000, 60_000), 0.12, False, id="anthropic-iterations"),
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
    sdk_model = ModelConfig(
        provider=provider,
        id="test-model",
        pricing=ModelPricing(
            input=1,
            output=0,
            tiers=[ModelPricingTier(above_input_tokens=100_000, input=5, output=0)],
        ),
    )
    config.models["sdk"] = sdk_model
    identity = model_identity(sdk_model)
    key = (identity.provider, identity.id)
    run = _requested_run("sdk", (NOW, key, total_input))
    paths = usage_paths(tmp_path)
    if known_inputs is None:
        # Older sessions may have a dated snapshot but no attempts at all.
        _wire(monkeypatch, {_source(): (run,)})
        assert collect_monthly_spend(config, paths, NOW, model_prices(config)).spend_usd == {ALICE: pytest.approx(cost)}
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
    source = _source()
    _wire(monkeypatch, {source: (replace(run, provider_calls=(retained,)),)})

    (day,), _ = _daily_usage(config, (source,))
    (model,) = day.model_breakdown
    assert model.cost_usd == pytest.approx(cost)
    assert collect_monthly_spend(config, paths, NOW, model_prices(config)).spend_usd == {ALICE: pytest.approx(cost)}
    report = collect_admin_usage(config=config, runtime_paths=paths, include_requests=True)
    assert tuple(request.totals.input_tokens for request in report.request_breakdown) == (known_inputs or ())
    live_cost, unknown, _ = price_run_usage(
        RunMetrics(tokens=TokenCounts(**_counters(total_input))),
        (call,),
        model_provider=key[0],
        model_id=key[1],
        prices=model_prices(config),
    )
    assert live_cost == pytest.approx(cost)
    assert unknown is partial
    assert report.request_coverage is not None
    assert report.request_coverage.unavailable_sources == int(partial)


def test_spend_matches_pricing_the_full_admin_report(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Collecting only per-requester daily usage prices exactly what the admin report's daily rows hold."""
    config = _config()
    paths = usage_paths(tmp_path)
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
    assert replace(snapshot, spend_usd={}, booked_usd={}) == replace(expected, spend_usd={})
    assert set(snapshot.spend_usd) == {ALICE, BOB}
    assert {(model.provider, model.model) for model in snapshot.unpriced_models} == {local, ("unknown", "unknown")}
    assert (snapshot.scanned_sources, snapshot.unavailable_sources) == (5, 4)


@pytest.mark.parametrize(
    ("evidence", "expected", "savings"),
    [
        ("calls", 0.714, 0.306),
        ("requests", 0.714, 0.306),
        ("unreconciled", 0.21, None),
    ],
)
def test_retained_tiers_price_requests_not_daily_totals(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    evidence: str,
    expected: float,
    savings: float | None,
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
    paths = usage_paths(tmp_path)
    (day,), _ = _daily_usage(config, (source,))
    (model,) = day.model_breakdown
    assert model.cost_usd == pytest.approx(expected)
    assert model.cache_savings_usd == (None if savings is None else pytest.approx(savings))
    if evidence == "requests":
        # Only the retained view has the old message snapshots; live totals do not prove those boundaries.
        live_cost, partial, _ = price_run_usage(
            RunMetrics(tokens=model.totals),
            (),
            model_provider=key[0],
            model_id=key[1],
            prices=model_prices(config),
        )
        assert (live_cost, partial) == (pytest.approx(0.21), True)
    assert "cost_usd" not in model.to_dict()
    assert collect_monthly_spend(config, paths, NOW, model_prices(config)).spend_usd == {ALICE: pytest.approx(expected)}


@pytest.mark.parametrize(
    ("logical_input", "calls_with_tokens", "expected", "exported_inputs"),
    [
        pytest.param(150, ((150, 10), (150, 0)), 0.0016, (), id="completed-plus-interrupted"),
        pytest.param(150, ((150, 10), (None, 0)), 0.00085, (150,), id="interrupted-without-tokens"),
        pytest.param(300, ((150, 10), (150, 0)), 0.00032, (150, 150), id="interrupted-with-reconciled-tokens"),
        pytest.param(200_000, ((120_000, 0),), 0.68, (120_000,), id="exact-call-plus-bounded-residual"),
        pytest.param(0, ((150, 0),), 0.00075, (), id="attempt-only"),
    ],
)
def test_live_and_scans_keep_attempts_alongside_logical_usage(
    tmp_path: Path,
    logical_input: int,
    calls_with_tokens: tuple[tuple[int | None, int], ...],
    expected: float,
    exported_inputs: tuple[int, ...],
) -> None:
    config = _config()
    config.models["astra"].pricing = ModelPricing(
        input=1,
        output=2,
        tiers=[ModelPricingTier(above_input_tokens=100 if logical_input < 200 else 100_000, input=5, output=10)],
    )
    paths = usage_paths(tmp_path)
    key = (_provider(config, tmp_path, "astra"), "gpt-6-astra")
    totals = TokenCounts(input_tokens=logical_input, output_tokens=calls_with_tokens[0][1]).with_totals()
    calls = [
        ProviderCall(
            provider_attempt_id=str(i),
            provider=key[0],
            model_id=key[1],
            outcome="completed" if i == 0 and logical_input else "interrupted",
            started_at=NOW.timestamp() + i,
            duration_ms=1000,
            tokens=(
                None
                if in_tokens is None
                else TokenCounts(input_tokens=in_tokens, output_tokens=out_tokens).with_totals()
            ),
        )
        for i, (in_tokens, out_tokens) in enumerate(calls_with_tokens)
    ]
    metrics = RunMetrics(tokens=totals)
    live, unknown, _ = price_run_usage(
        metrics,
        calls,
        model_provider=key[0],
        model_id=key[1],
        prices=model_prices(config),
    )
    assert live == pytest.approx(expected)
    assert unknown is (logical_input != 200_000)

    persist_runs(
        create_session_storage("code", config, paths, None),
        ConversationSession(kind="agent", session_id="session", owner_id="code"),
        RunRecord(
            run_id="mixed",
            status=RunStatus.completed,
            user_id=ALICE,
            model_provider=key[0],
            model=key[1],
            created_at=int(NOW.timestamp()),
            metrics=metrics,
            provider_calls=calls,
        ),
    )
    assert collect_monthly_spend(config, paths, NOW, model_prices(config)).spend_usd == {ALICE: pytest.approx(live)}
    (day,), _ = _daily_usage(config, discover_admin_usage_sources(config=config, runtime_paths=paths))
    assert day.totals == totals
    assert day.model_breakdown[0].cost_usd == pytest.approx(live)
    report = collect_admin_usage(config=config, runtime_paths=paths, include_requests=True)
    assert tuple(request.totals.input_tokens for request in report.request_breakdown) == exported_inputs
    assert report.request_coverage is not None
    assert report.request_coverage.unavailable_sources == 1


def test_reconciled_retained_request_exports_beside_extra_interrupted_spend(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _config()
    config.models["astra"].pricing = ModelPricing(input=1, output=2)
    paths = usage_paths(tmp_path)
    key = (_provider(config, tmp_path, "astra"), "gpt-6-astra")
    run = _requested_run("mixed", (NOW, key, 100))
    completed = ProviderCall(
        provider_attempt_id="first",
        provider=key[0],
        model_id=key[1],
        outcome="completed",
        started_at=NOW.timestamp() - 2,
        duration_ms=2_000,
        tokens=TokenCounts(**_counters(100)),
    )
    interrupted = replace(
        completed,
        provider_attempt_id="second",
        outcome="interrupted",
        started_at=NOW.timestamp() + 1,
        tokens=TokenCounts(**_counters(50)),
    )
    _wire(monkeypatch, {_source(): (replace(run, provider_calls=(completed, interrupted)),)})

    assert collect_monthly_spend(config, paths, NOW, model_prices(config)).spend_usd == {
        ALICE: pytest.approx(0.000224),
    }
    report = collect_admin_usage(config=config, runtime_paths=paths, include_requests=True)
    (request,) = report.request_breakdown
    assert (request.created_at, request.totals) == (NOW.timestamp(), completed.tokens)
    assert report.request_coverage is not None
    assert report.request_coverage.unavailable_sources == 1


def test_reconciled_interrupted_request_exports_with_incomplete_coverage() -> None:
    key = ("OpenAI", "gpt-6-astra")
    run = _requested_run("disconnected", (NOW, key, 100))
    tokens = TokenCounts(**_counters(100))
    call = ProviderCall(
        provider_attempt_id="disconnected-after-usage",
        provider=key[0],
        model_id=key[1],
        outcome="interrupted",
        started_at=NOW.timestamp() - 1,
        duration_ms=1_000,
        tokens=tokens,
    )
    evidence = retained_evidence(replace(run, provider_calls=(call,)), BillableEvidence(tokens, ((key, tokens),)))

    (request,), complete = evidence.exportable_requests()
    assert (request.created_at, request.tokens) == (call.started_at, tokens)
    assert not complete


def test_retained_fallback_exports_proven_request_but_not_its_dispatch_remainder() -> None:
    key = ("Anthropic", "claude-sonnet-5-6")
    run = _requested_run("partly-split", (NOW, key, 160))
    totals = TokenCounts(**_counters(160))
    proven = TokenCounts(**_counters(60))
    matched = ProviderCall(
        provider_attempt_id="partly-split",
        provider=key[0],
        model_id=key[1],
        outcome="completed",
        started_at=NOW.timestamp() - 1,
        duration_ms=1_000,
        tokens=totals,
        request_tokens=(proven,),
    )
    # Extra spend prevents reconciliation from the attempts alone, so exports fall back to the retained rows.
    extra = replace(matched, provider_attempt_id="extra", outcome="interrupted", tokens=proven, request_tokens=None)
    logical = BillableEvidence(totals, ((key, totals),))
    evidence = retained_evidence(replace(run, provider_calls=(matched, extra)), logical)

    (request,), complete = evidence.exportable_requests()
    assert (request.created_at, request.tokens) == (NOW.timestamp(), proven)
    assert not complete
    assert sum((piece.tokens for piece in evidence.dated_totals), TokenCounts()) == totals


@pytest.mark.parametrize("provider", ["Anthropic", "VertexAI", "AwsBedrock"])
def test_reconciled_retained_claude_requests_keep_matched_proof(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    provider: str,
) -> None:
    key = (provider, "claude-sonnet-5-6")
    split_at, singleton_at, legacy_at = (NOW + timedelta(seconds=offset) for offset in (0, 2, 4))
    run = _requested_run("claude-mixed", (split_at, key, 160), (singleton_at, key, 160), (legacy_at, key, 160))
    tokens = TokenCounts(**_counters(160))
    singleton = ProviderCall(
        provider_attempt_id="singleton",
        provider=key[0],
        model_id=key[1],
        outcome="completed",
        started_at=split_at.timestamp() - 1,
        duration_ms=3_000,
        tokens=tokens,
        request_tokens=(tokens,),
    )
    split = replace(
        singleton,
        provider_attempt_id="compaction",
        duration_ms=1_000,
        request_tokens=tuple(TokenCounts(**_counters(n)) for n in (60, 100)),
    )
    legacy = replace(singleton, provider_attempt_id="legacy", started_at=legacy_at.timestamp(), request_tokens=None)
    interrupted = replace(singleton, provider_attempt_id="extra-spend", outcome="interrupted")
    _wire(monkeypatch, {_source(): (replace(run, provider_calls=(singleton, split, legacy, interrupted)),)})

    report = collect_admin_usage(config=_config(), runtime_paths=usage_paths(tmp_path), include_requests=True)
    assert [(row.created_at, row.totals.input_tokens) for row in report.request_breakdown] == [
        (split_at.timestamp(), 60),
        (split_at.timestamp(), 100),
        (singleton_at.timestamp(), 160),
    ]
    assert report.request_coverage is not None
    assert report.request_coverage.unavailable_sources == 1


def test_equal_sized_dispatches_keep_their_own_completion_dates(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _config()
    config.models["astra"].pricing = ModelPricing(
        input=1,
        output=0,
        tiers=[ModelPricingTier(above_input_tokens=100_000, input=5, output=0)],
    )
    key = (_provider(config, tmp_path, "astra"), "gpt-6-astra")
    midnight = datetime(2026, 10, 1, tzinfo=UTC)
    before, after = (midnight + timedelta(seconds=offset) for offset in (-1, 1))
    run = _requested_run("two-attempts", (before, key, 120_000), (after, key, 120_000))
    tokens = TokenCounts(**_counters(120_000))
    long = ProviderCall(
        provider_attempt_id="in-flight-across-midnight",
        provider=key[0],
        model_id=key[1],
        outcome="completed",
        started_at=before.timestamp() - 2,
        duration_ms=5000,
        tokens=tokens,
    )
    short = replace(
        long,
        provider_attempt_id="finished-before-midnight",
        started_at=before.timestamp(),
        duration_ms=500,
        request_tokens=(TokenCounts(**_counters(60_000)),) * 2,
    )
    source = _source()
    _wire(monkeypatch, {source: (replace(run, provider_calls=(long, short)),)})
    paths = usage_paths(tmp_path)
    days, _ = _daily_usage(config, (source,))
    assert [day.date for day in days] == ["2026-09-30", "2026-10-01"]
    assert [day.model_breakdown[0].cost_usd for day in days] == pytest.approx([0.12, 0.60])
    assert collect_monthly_spend(config, paths, NOW, model_prices(config)).spend_usd == {ALICE: pytest.approx(0.60)}
    report = collect_admin_usage(config=config, runtime_paths=paths, include_requests=True)
    assert [(row.created_at, row.totals.input_tokens) for row in report.request_breakdown] == [
        (before.timestamp(), 60_000),
        (before.timestamp(), 60_000),
        (after.timestamp(), 120_000),
    ]


def test_retained_revalues_corrected_dispatch_but_live_honors_settled_quote(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _config()
    old_tier = ModelPricingTier(above_input_tokens=100_000, input=5, output=0)
    config.models["astra"].pricing = ModelPricing(input=1, output=0, tiers=[old_tier])
    old_prices = model_prices(config)
    config = config.model_copy(deep=True)
    config.models["astra"].pricing = ModelPricing(
        input=3,
        output=0,
        tiers=[ModelPricingTier(above_input_tokens=100_000, input=10, output=0)],
    )
    prices = model_prices(config)
    key = (_provider(config, tmp_path, "astra"), "gpt-6-astra")
    tokens = TokenCounts(**_counters(120_000))
    original = ProviderCall(
        provider_attempt_id="dispatch",
        provider=key[0],
        model_id=key[1],
        outcome="completed",
        started_at=NOW.timestamp(),
        duration_ms=2000,
        tokens=tokens,
        request_tokens=(tokens,),
        cost_usd=0.60,
    )
    correction = replace(original, request_tokens=(TokenCounts(**_counters(60_000)),) * 2, cost_usd=None)
    live, unknown, _ = price_run_usage(
        RunMetrics(tokens=tokens),
        (original, correction),
        model_provider=key[0],
        model_id=key[1],
        prices=prices,
    )
    assert (live, unknown) == (pytest.approx(0.36), False)
    # The changed split was also settled, but at a rate the current config no longer uses.
    settled, _, (checkpoint,) = price_run_usage(
        RunMetrics(tokens=tokens),
        (original, correction),
        model_provider=key[0],
        model_id=key[1],
        prices=old_prices,
    )
    assert settled == 0.12
    no_report = replace(checkpoint, cost_usd=None, tokens=None, request_tokens=None)
    calls = (original, checkpoint, no_report)
    assert price_run_usage(
        RunMetrics(tokens=tokens),
        calls,
        model_provider=key[0],
        model_id=key[1],
        prices=prices,
    ) == (0.12, False, (checkpoint,))
    run = replace(_requested_run("corrected", (NOW, key, 120_000)), provider_calls=calls)
    source = _source()
    _wire(monkeypatch, {source: (run,)})
    paths = usage_paths(tmp_path)
    assert collect_monthly_spend(config, paths, NOW, prices).spend_usd == {ALICE: pytest.approx(0.36)}
    (day,), _ = _daily_usage(config, (source,))
    assert day.model_breakdown[0].cost_usd == pytest.approx(0.36)


def test_all_admin_views_share_one_dated_interpretation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    config = _config()
    paths = usage_paths(tmp_path)
    run = _requested_run("only", (NOW, ("OpenAI", "gpt-6-astra"), 120_000))
    _wire(monkeypatch, {_source(): (run,)})
    seen = []

    def tracked(run: UsageRunNode, logical: BillableEvidence) -> BillableEvidence:
        seen.append(run.run_id)
        return retained_evidence(run, logical)

    monkeypatch.setattr(stats, "retained_evidence", tracked)
    collect_admin_usage(config=config, runtime_paths=paths)
    assert not seen
    report = collect_admin_usage(config=config, runtime_paths=paths, include_requests=True, include_daily=True)
    assert seen == ["only"]
    assert len(report.daily_breakdown) == len(report.request_breakdown) == 1
