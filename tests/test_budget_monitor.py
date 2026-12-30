"""Budget monitor: cached month-to-date spend and fallback model decisions."""
# ruff: noqa: D103

from __future__ import annotations

import asyncio
import sqlite3
import threading
import time
from dataclasses import replace
from datetime import UTC, date, datetime, timedelta
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import pytest
from structlog.testing import capture_logs

from mindroom.budgets import monitor as monitor_module
from mindroom.budgets.caps import BudgetCaps, UserCap, budget_caps_path
from mindroom.budgets.monitor import (
    BudgetMonitor,
    _budget_limit_usd,
    _BudgetUserStatus,
    _scan_fingerprint,
    budget_model,
    budget_user_id,
)
from mindroom.budgets.pricing import model_prices
from mindroom.budgets.spend import SpendSnapshot, _UnpricedModelUsage
from mindroom.config.agent import AgentConfig, AgentPrivateConfig, TeamConfig
from mindroom.config.auth import AuthorizationConfig
from mindroom.config.main import Config
from mindroom.config.matrix import MindRoomUserConfig
from mindroom.config.models import ModelConfig, ModelPricing
from mindroom.constants import ROUTER_AGENT_NAME, RuntimePaths, resolve_runtime_paths
from mindroom.llm.runs import RunRecord, RunStatus
from mindroom.llm.usage import ModelMetrics, ProviderCall, RunMetrics, TokenCounts
from mindroom.providers.identity import model_identity
from mindroom.providers.registry import build_model_provider
from mindroom.session_storage.agent_storage import create_session_storage
from mindroom.session_storage.types import ConversationSession
from mindroom.session_storage.usage_reader import read_stored_usage
from mindroom.usage import stats_storage
from mindroom.usage.settlement import price_run_usage
from tests.budget_helpers import set_month_spend
from tests.identity_helpers import fixture_entity_matrix_id
from tests.matrix_state_helpers import persist_owner_account
from tests.support.sessions import persist_runs, persist_session
from tests.support.usage import usage_paths

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping
    from pathlib import Path

    from mindroom.session_storage.schema import TableNames

ALICE = "@alice:example.test"
ALICE_BRIDGE = "@telegram-alice:example.test"
BOB = "@bob:example.test"
CAROL = "@carol:example.test"
BRIDGE_BOT = "@bridgebot:example.test"
OCTOBER = datetime(2026, 10, 9, 12, tzinfo=UTC)


def _config(**budgets: object) -> Config:
    return Config(
        models={
            "astra": ModelConfig(provider="openai", id="gpt-6-astra", pricing=ModelPricing(input=5, output=30)),
            "luna": ModelConfig(provider="openai", id="gpt-6-luna", pricing=ModelPricing(input=0.2, output=1.25)),
            "local": ModelConfig(provider="ollama", id="qwen3.8:27b"),
        },
        authorization=AuthorizationConfig(aliases={ALICE: [ALICE_BRIDGE]}),
        budgets={"fallback_model": "luna", "monthly_limit_usd": 10, **budgets},
    )


def _snapshot(spend: Mapping[str, float], *, start: date = date(2026, 10, 1), unavailable: int = 0) -> SpendSnapshot:
    end = date(start.year + (start.month == 12), start.month % 12 + 1, 1)
    return SpendSnapshot(
        period_start=start,
        period_end=end,
        generated_at=OCTOBER,
        spend_usd=dict(spend),
        unpriced_models=(_UnpricedModelUsage(provider="Ollama", model="qwen3.8:27b", total_tokens=5),),
        scanned_sources=2,
        unavailable_sources=unavailable,
    )


class _Clock:
    def __init__(self) -> None:
        self.now = OCTOBER

    def __call__(self) -> datetime:
        return self.now


class _Scans:
    """Fake spend scans that record each call and can hold one open."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, spend: Mapping[str, float]) -> None:
        self.spend = dict(spend)
        self.calls = 0
        self.release = threading.Event()
        self.release.set()
        self.error: Exception | None = None
        self.unavailable = 0
        monkeypatch.setattr(monitor_module, "collect_monthly_spend", self.collect)

    def collect(self, _config: Config, _paths: RuntimePaths, now: datetime, _prices: object) -> SpendSnapshot:
        self.calls += 1
        self.release.wait(5)
        if self.error is not None:
            raise self.error
        start = now.date().replace(day=1)
        return replace(_snapshot(self.spend, start=start, unavailable=self.unavailable), generated_at=now)


def _monitor(
    tmp_path: Path,
    config: Config,
    clock: _Clock | None = None,
    **timing: float,
) -> tuple[BudgetMonitor, list[Config]]:
    current = [config]
    monitor = BudgetMonitor(
        runtime_paths=usage_paths(tmp_path),
        config_provider=lambda: current[0],
        clock=clock or _Clock(),
        **{"min_scan_interval_seconds": 0, "scan_spacing_factor": 0, **timing},
    )
    return monitor, current


def _priced_store(monitor: BudgetMonitor, config: Config) -> Callable[[str, int, datetime], None]:
    config.agents.update(code=AgentConfig(display_name="Code"), unused=AgentConfig(display_name="Unused"))
    config.models["astra"].pricing = ModelPricing(input=1, output=0)
    model = model_identity(config.models["astra"])
    storage = create_session_storage("code", config, monitor.runtime_paths, None)
    session = ConversationSession(kind="agent", session_id="session-1", owner_id="code")

    def save(run_id: str, tokens: int, when: datetime) -> None:
        persist_runs(
            storage,
            session,
            RunRecord(
                run_id=run_id,
                user_id=ALICE,
                status=RunStatus.completed,
                model_provider=model.provider,
                model=model.id,
                created_at=int(when.timestamp()),
                metrics=RunMetrics(tokens=TokenCounts(input_tokens=tokens).with_totals()),
            ),
        )

    return save


def _decide(monitor: BudgetMonitor, requester_id: str | None, model_name: str) -> str:
    config = monitor.config_provider()
    assert config is not None
    return budget_model(config, monitor.runtime_paths, monitor, requester_id, model_name)


async def _until(predicate: Callable[[], bool]) -> None:
    for _ in range(500):
        if predicate():
            return
        await asyncio.sleep(0.01)
    msg = "condition not reached"
    raise AssertionError(msg)


async def _quiet() -> None:
    """Give the monitor loop time to start any further scan it would wrongly run."""
    await asyncio.sleep(0.1)


async def _started(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    spend: Mapping[str, float],
    config: Config | None = None,
) -> tuple[BudgetMonitor, _Scans, list[Config]]:
    scans = _Scans(monkeypatch, spend)
    monitor, current = _monitor(tmp_path, config or _config())
    await monitor.sync(current[0])
    await _until(lambda: monitor.status().snapshot is not None)
    return monitor, scans, current


@pytest.mark.asyncio
async def test_over_budget_requester_gets_fallback_for_priced_models_only(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monitor, _scans, _current = await _started(tmp_path, monkeypatch, {ALICE: 12.0, BOB: 3.0})

    assert _decide(monitor, ALICE, "astra") == "luna"
    assert _decide(monitor, ALICE_BRIDGE, "astra") == "luna"
    assert _decide(monitor, ALICE, "local") == "local"
    assert _decide(monitor, BOB, "astra") == "astra"
    assert _decide(monitor, None, "astra") == "astra"
    await monitor.stop()


@pytest.mark.asyncio
async def test_fallback_model_stays_usable_past_the_cap(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monitor, _scans, _current = await _started(tmp_path, monkeypatch, {ALICE: 500.0})

    assert _decide(monitor, ALICE, "luna") == "luna"
    await monitor.stop()


@pytest.mark.asyncio
async def test_reaching_the_cap_exactly_applies_the_fallback(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monitor, _scans, _current = await _started(tmp_path, monkeypatch, {ALICE: 10.0})

    assert _decide(monitor, ALICE, "astra") == "luna"
    await monitor.stop()


@pytest.mark.asyncio
async def test_startup_scan_enforces_exact_cap_on_summed_request_costs(tmp_path: Path) -> None:
    config = _config(monthly_limit_usd=0.90)
    config.agents["code"] = AgentConfig(display_name="Code")
    config.models["astra"].pricing = ModelPricing(input=3, output=0)
    monitor, _current = _monitor(tmp_path, config)
    paths = monitor.runtime_paths
    model = build_model_provider(config, paths, "astra").identity
    requests = [
        ProviderCall(
            provider_attempt_id=f"request-{n}",
            provider=model.provider,
            model_id=model.id,
            started_at=OCTOBER.timestamp(),
            duration_ms=1,
            outcome="completed",
            tokens=TokenCounts(input_tokens=n).with_totals(),
        )
        for n in (100_000, 200_000)
    ]
    persist_session(
        create_session_storage("code", config, paths, None),
        ConversationSession(
            kind="agent",
            session_id="session-1",
            owner_id="code",
            runs=[
                RunRecord(
                    run_id="run-1",
                    user_id=ALICE,
                    status=RunStatus.completed,
                    model_provider=model.provider,
                    model=model.id,
                    created_at=int(OCTOBER.timestamp()),
                    metrics=RunMetrics(tokens=TokenCounts(input_tokens=300_000).with_totals()),
                    provider_calls=requests,
                ),
            ],
        ),
    )

    await monitor.sync(config)
    try:
        await _until(lambda: monitor.spend_ready_for(config))

        (user,) = monitor.status().users
        assert user.spend_usd == pytest.approx(0.90)
        assert _decide(monitor, ALICE, "astra") == "luna"
        assert user.over_budget
    finally:
        await monitor.stop()


@pytest.mark.asyncio
async def test_stored_cap_beats_the_default_cap(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monitor, _scans, _current = await _started(tmp_path, monkeypatch, {ALICE: 12.0, BOB: 3.0})
    monitor.caps.set(ALICE, 100, updated_by="test", now=OCTOBER)
    monitor.caps.set(BOB, 1, updated_by="test", now=OCTOBER)

    assert _decide(monitor, ALICE, "astra") == "astra"
    assert _decide(monitor, ALICE_BRIDGE, "astra") == "astra"
    assert _decide(monitor, BOB, "astra") == "luna"
    await monitor.stop()


def test_budget_limit_uses_the_users_cap_then_the_default() -> None:
    cap = UserCap(limit_usd=100.0, updated_at=OCTOBER, updated_by="test")
    config = _config()

    assert config.budgets is not None
    assert _budget_limit_usd(config.budgets, cap) == 100.0
    assert _budget_limit_usd(config.budgets, None) == 10.0
    uncapped = _config(monthly_limit_usd=None).budgets
    assert uncapped is not None
    assert _budget_limit_usd(uncapped, None) is None


def test_monitor_loads_caps_stored_by_an_earlier_run(tmp_path: Path) -> None:
    BudgetCaps(budget_caps_path(usage_paths(tmp_path))).set(ALICE, 100, updated_by="test", now=OCTOBER)

    monitor, _current = _monitor(tmp_path, _config())

    assert monitor.caps.get(ALICE) == UserCap(limit_usd=100.0, updated_at=OCTOBER, updated_by="test")


def test_an_unpriced_alias_of_a_priced_model_is_swapped_too(tmp_path: Path) -> None:
    config = _config(monthly_limit_usd=0)
    config.models["astra_fast"] = ModelConfig(provider="openai", id="gpt-6-astra")

    assert budget_model(config, usage_paths(tmp_path), None, ALICE, "astra_fast") == "luna"


def test_no_snapshot_yet_means_zero_spend(tmp_path: Path) -> None:
    monitor, _current = _monitor(tmp_path, _config())

    assert monitor._spend_usd(ALICE) == 0.0
    assert _decide(monitor, ALICE, "astra") == "astra"


def test_without_a_monitor_only_zero_caps_apply(tmp_path: Path) -> None:
    paths = usage_paths(tmp_path)

    assert budget_model(_config(), paths, None, ALICE, "astra") == "astra"
    assert budget_model(_config(monthly_limit_usd=0), paths, None, ALICE, "astra") == "luna"


def test_disabled_budgets_ignore_spend(tmp_path: Path) -> None:
    config = _config().model_copy(update={"budgets": None})
    monitor, _current = _monitor(tmp_path, config)
    set_month_spend(monitor, {ALICE: 100.0})

    assert budget_model(config, monitor.runtime_paths, monitor, ALICE, "astra") == "astra"


@pytest.mark.asyncio
async def test_zero_cap_always_uses_the_fallback(tmp_path: Path) -> None:
    monitor, _current = _monitor(tmp_path, _config(monthly_limit_usd=0))

    assert _decide(monitor, ALICE, "astra") == "luna"


@pytest.mark.asyncio
async def test_previous_month_snapshot_counts_as_zero_after_rollover(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = _Clock()
    scans = _Scans(monkeypatch, {ALICE: 12.0})
    monitor, _current = _monitor(tmp_path, _config(), clock)
    await monitor.sync(_config())
    await _until(lambda: monitor.status().snapshot is not None)
    scans.release.clear()

    clock.now = datetime(2026, 11, 1, 0, 5, tzinfo=UTC)

    assert monitor._spend_usd(ALICE) == 0.0
    assert _decide(monitor, ALICE, "astra") == "astra"
    scans.release.set()
    await monitor.stop()


@pytest.mark.asyncio
async def test_refreshes_are_debounced_with_one_trailing_scan(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    scans = _Scans(monkeypatch, {})
    scans.release.clear()
    monitor, _current = _monitor(tmp_path, _config())
    await monitor.sync(_config())
    await _until(lambda: scans.calls == 1)

    for _ in range(5):
        monitor.response_finished(ALICE, None, OCTOBER)
    scans.release.set()
    await _until(lambda: scans.calls == 2)
    await _quiet()

    assert scans.calls == 2
    await monitor.stop()


def _pause_retry_after_third_scan_fails(
    monkeypatch: pytest.MonkeyPatch,
    scans: _Scans,
    *,
    fail_handoff: bool,
) -> tuple[list[float], asyncio.Event, asyncio.Event]:
    """Advance scan spacing on a fake clock, pausing at the retry so the test can inspect spend."""
    now = 0.0
    starts: list[float] = []
    retry_waiting, release_retry = asyncio.Event(), asyncio.Event()

    async def collect(func: Callable[..., object], *args: object) -> object:
        starts.append(now)
        if len(starts) != 3:
            return await asyncio.to_thread(func, *args)
        error = RuntimeError("database locked")
        if fail_handoff:
            raise error
        scans.error = error
        try:
            return await asyncio.to_thread(func, *args)
        finally:
            scans.error = None

    async def sleep(delay: float) -> None:
        nonlocal now
        if len(starts) == 3:
            retry_waiting.set()
            await release_retry.wait()
        now += delay

    monkeypatch.setattr(monitor_module, "time", SimpleNamespace(monotonic=lambda: now))
    monkeypatch.setattr(
        monitor_module,
        "asyncio",
        SimpleNamespace(to_thread=collect, wait_for=asyncio.wait_for, sleep=sleep),
    )
    return starts, retry_waiting, release_retry


@pytest.mark.asyncio
@pytest.mark.parametrize(("fail_handoff", "min_interval"), [(False, 2.0), (True, 0.0)], ids=["collection", "handoff"])
async def test_scan_failure_keeps_previous_snapshot_and_reply_costs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    fail_handoff: bool,
    min_interval: float,
) -> None:
    clock = _Clock()
    config = _config()
    scans = _Scans(monkeypatch, {ALICE: 12.0})
    starts, retry_waiting, release_retry = _pause_retry_after_third_scan_fails(
        monkeypatch,
        scans,
        fail_handoff=fail_handoff,
    )
    monitor, _current = _monitor(tmp_path, config, clock, min_scan_interval_seconds=min_interval)
    await monitor.sync(config)
    try:
        await _until(lambda: monitor.status().snapshot is not None)
        initial = monitor.status().snapshot
        monitor.response_finished(ALICE, 1.0, OCTOBER)
        clock.now += timedelta(seconds=1)
        scans.spend = {ALICE: 13.0}
        monitor.response_finished(BOB, None, None)
        await _until(lambda: monitor.status().snapshot is not initial)
        published = monitor.status().snapshot
        assert published is not None
        assert published.generated_at == clock.now
        monitor.response_finished(ALICE, 0.5, clock.now)
        clock.now += timedelta(seconds=1)

        # This turn started before publication and might already be partly counted.
        monitor.response_finished(ALICE, 0.25, OCTOBER)
        await _until(retry_waiting.is_set)
        assert monitor.status().snapshot is published
        assert monitor._spend_usd(ALICE) == 13.5
        monitor.response_finished(ALICE, 0.125, published.generated_at)
        assert monitor._spend_usd(ALICE) == 13.625

        scans.spend = {ALICE: 13.875}
        release_retry.set()
        await _until(lambda: monitor._spend_usd(ALICE) == 13.875)
        assert starts == [0, min_interval, 2 * min_interval, 2 * min_interval + max(1, min_interval)]
        assert not monitor._wake.is_set()
    finally:
        release_retry.set()
        await monitor.stop()


@pytest.mark.asyncio
@pytest.mark.parametrize("busy", [True, False], ids=["busy", "ordinary-partial"])
async def test_requested_recount_recovers_busy_storage_but_does_not_retry_ordinary_partial(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    busy: bool,
) -> None:
    clock, config = _Clock(), _config()
    monitor, _current = _monitor(tmp_path, config, clock)
    save = _priced_store(monitor, config)
    save("initial", 375_000, OCTOBER)
    attempts = 0
    retry_waiting, release_retry = asyncio.Event(), asyncio.Event()

    def read(path: Path, names: TableNames, *, since: float | None) -> object:
        nonlocal attempts
        attempts += 1
        if attempts == 2:
            message = "database is locked" if busy else "disk I/O error"
            raise sqlite3.OperationalError(message)
        return read_stored_usage(path, names, since=since)

    async def sleep(_delay: float) -> None:
        retry_waiting.set()
        await release_retry.wait()

    monkeypatch.setattr(stats_storage, "read_stored_usage", read)
    monkeypatch.setattr(monitor_module, "time", SimpleNamespace(monotonic=lambda: 0.0))
    monkeypatch.setattr(
        monitor_module,
        "asyncio",
        SimpleNamespace(to_thread=asyncio.to_thread, wait_for=asyncio.wait_for, sleep=sleep),
    )
    await monitor.sync(config)
    try:
        await _until(lambda: monitor.status().snapshot is not None)
        previous = monitor.status().snapshot
        assert previous is not None
        assert previous.unavailable_sources == 1  # An unused configured agent has not created a store.
        assert monitor._spend_usd(ALICE) == 0.375
        clock.now += timedelta(seconds=1)
        save("live", 125_000, clock.now)
        monitor.response_finished(ALICE, 0.125, clock.now)
        save("overlapping", 250_000, OCTOBER)
        monitor.response_finished(ALICE, 0.25, OCTOBER - timedelta(seconds=1))
        await _until(lambda: attempts == 2 and not monitor._scan_in_flight)
        if busy:
            assert monitor.status().snapshot is previous
            assert monitor._spend_usd(ALICE) == 0.50
            await _until(retry_waiting.is_set)
            release_retry.set()
            await _until(lambda: monitor._spend_usd(ALICE) == 0.75)
            assert attempts == 3
        else:
            snapshot = monitor.status().snapshot
            assert snapshot is not None
            assert snapshot.unavailable_sources > 0
            assert monitor._spend_usd(ALICE) == 0.0
            assert not retry_waiting.is_set()
        assert not monitor._wake.is_set()
    finally:
        release_retry.set()
        await monitor.stop()


@pytest.mark.asyncio
@pytest.mark.parametrize("case", ["startup", "repricing", "rollover", "scheduled"])
async def test_busy_recount_can_publish_partial_spend(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    case: str,
) -> None:
    clock, config = _Clock(), _config()
    monitor, current = _monitor(tmp_path, config, clock)
    save = _priced_store(monitor, config)
    save("initial", 375_000, OCTOBER)
    if case != "startup":
        await monitor._scan(requested=True)
        assert monitor._spend_usd(ALICE) == 0.375
    if case == "repricing":
        config = current[0] = config.model_copy(deep=True)
        config.models["astra"].pricing = ModelPricing(input=2, output=0)
    elif case == "rollover":
        clock.now = datetime(2026, 11, 1, tzinfo=UTC)

    def read(*_args: object, **_kwargs: object) -> object:
        message = "database is locked"
        raise sqlite3.OperationalError(message)

    monkeypatch.setattr(stats_storage, "read_stored_usage", read)
    timing = await monitor._scan(requested=case != "scheduled")
    assert timing is not None
    assert monitor.spend_ready_for(config)
    assert monitor._spend_usd(ALICE) == 0.0
    assert timing[2] is (case != "scheduled")


@pytest.mark.asyncio
async def test_disabled_budgets_never_scan_or_swap(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monitor, scans, current = await _started(tmp_path, monkeypatch, {ALICE: 12.0})
    current[0] = current[0].model_copy(update={"budgets": None})

    await monitor.sync(current[0])
    await _quiet()

    assert scans.calls == 1
    assert _decide(monitor, ALICE, "astra") == "astra"
    assert monitor.status().to_dict() == {"enabled": False}
    await monitor.stop()


@pytest.mark.asyncio
async def test_status_lists_spenders_and_users_with_stored_caps(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monitor, _scans, _current = await _started(tmp_path, monkeypatch, {ALICE: 12.0, BOB: 3.0})
    carol_cap = monitor.caps.set("@carol:example.test", 50, updated_by="budget-service", now=OCTOBER)

    status = monitor.status()

    assert status.users == (
        _BudgetUserStatus(user_id=ALICE, spend_usd=12.0, limit_usd=10.0, over_budget=True, cap=None),
        _BudgetUserStatus(user_id=BOB, spend_usd=3.0, limit_usd=10.0, over_budget=False, cap=None),
        _BudgetUserStatus(
            user_id="@carol:example.test",
            spend_usd=0.0,
            limit_usd=50.0,
            over_budget=False,
            cap=carol_cap,
        ),
    )
    payload = status.to_dict()
    assert payload["enabled"] is True
    assert payload["period_start"] == "2026-10-01"
    assert payload["period_end"] == "2026-11-01"
    assert payload["generated_at"] == "2026-10-09T12:00:00+00:00"
    assert payload["default_limit_usd"] == 10.0
    assert payload["fallback_model"] == "luna"
    assert payload["users"][0] == {
        "user_id": ALICE,
        "spend_usd": 12.0,
        "limit_usd": 10.0,
        "over_budget": True,
        "override_usd": None,
        "updated_at": None,
        "updated_by": None,
    }
    assert payload["users"][2] == {
        "user_id": "@carol:example.test",
        "spend_usd": 0.0,
        "limit_usd": 50.0,
        "over_budget": False,
        "override_usd": 50.0,
        "updated_at": "2026-10-09T12:00:00+00:00",
        "updated_by": "budget-service",
    }
    assert payload["unpriced_models"] == [{"provider": "Ollama", "model": "qwen3.8:27b", "total_tokens": 5}]
    assert payload["coverage"] == {"scanned_sources": 2, "unavailable_sources": 0}
    await monitor.stop()


def test_status_hides_a_stored_cap_whose_id_became_an_alias(tmp_path: Path) -> None:
    """A cap stored under an ID that is now a bridge alias no longer applies, so it is not listed."""
    monitor, _current = _monitor(tmp_path, _config())
    monitor.caps.set(ALICE_BRIDGE, 0, updated_by="test", now=OCTOBER)
    monitor.caps.set(ALICE, 100, updated_by="test", now=OCTOBER)

    assert [(user.user_id, user.limit_usd) for user in monitor.status().users] == [(ALICE, 100.0)]


def test_status_before_first_scan_reports_current_month_without_spend(tmp_path: Path) -> None:
    monitor, _current = _monitor(tmp_path, _config())

    payload = monitor.status().to_dict()

    assert payload["generated_at"] is None
    assert payload["period_start"] == "2026-10-01"
    assert payload["users"] == []


def test_budget_user_id_names_the_canonical_person_or_none_for_bots(tmp_path: Path) -> None:
    config = _config().model_copy(update={"bot_accounts": ["@bridgebot:example.test"]})
    paths = usage_paths(tmp_path)

    assert budget_user_id(ALICE, config, paths) == ALICE
    assert budget_user_id(ALICE_BRIDGE, config, paths) == ALICE
    assert budget_user_id("@bridgebot:example.test", config, paths) is None


def test_bridge_bot_requesters_are_never_budgeted(tmp_path: Path) -> None:
    config = _config(monthly_limit_usd=0).model_copy(update={"bot_accounts": ["@bridgebot:example.test"]})

    assert budget_model(config, usage_paths(tmp_path), None, "@bridgebot:example.test", "astra") == "astra"


@pytest.mark.asyncio
async def test_rescans_wait_for_the_minimum_interval(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    scans = _Scans(monkeypatch, {})
    started: list[float] = []

    def timed(*args: object) -> SpendSnapshot:
        started.append(time.monotonic())
        return scans.collect(*args)  # type: ignore[arg-type]

    monkeypatch.setattr(monitor_module, "collect_monthly_spend", timed)
    current = [_config()]
    monitor = BudgetMonitor(
        runtime_paths=usage_paths(tmp_path),
        config_provider=lambda: current[0],
        clock=_Clock(),
        min_scan_interval_seconds=0.3,
        scan_spacing_factor=0,
    )
    await monitor.sync(_config())
    await _until(lambda: scans.calls == 1)
    monitor.response_finished(ALICE, None, OCTOBER)
    await _until(lambda: scans.calls == 2)

    # Scans start in a worker thread after a dispatch delay that varies, so allow some slack below the interval.
    assert started[1] - started[0] >= 0.2
    await monitor.stop()


@pytest.mark.asyncio
@pytest.mark.parametrize("fails", [False, True], ids=["success", "failure"])
async def test_slow_scans_are_spaced_by_their_duration(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    fails: bool,
) -> None:
    """A scan holds the GIL the event loop needs, so a slow scan must not restart right after it ends."""
    scans = _Scans(monkeypatch, {})
    if fails:
        scans.error = RuntimeError("database locked")
    started: list[float] = []

    def slow(*args: object) -> SpendSnapshot:
        started.append(time.monotonic())
        time.sleep(0.1)
        return scans.collect(*args)  # type: ignore[arg-type]

    monkeypatch.setattr(monitor_module, "collect_monthly_spend", slow)
    monitor = BudgetMonitor(
        runtime_paths=usage_paths(tmp_path),
        config_provider=_config,
        clock=_Clock(),
        min_scan_interval_seconds=0,
        scan_spacing_factor=5,
    )
    await monitor.sync(_config())
    await _until(lambda: scans.calls == 1)
    monitor.response_finished(ALICE, None, OCTOBER)
    await _until(lambda: scans.calls == 2)

    # Five 0.1 s scan durations separate the two starts; allow slack for worker dispatch.
    assert started[1] - started[0] >= 0.4
    await monitor.stop()


@pytest.mark.asyncio
async def test_scan_spacing_excludes_worker_handoff_delays(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    scans = _Scans(monkeypatch, {ALICE: 1.0})
    monotonic_now = 0.0
    to_thread = asyncio.to_thread

    async def delayed_to_thread(func: Callable[..., object], *args: object) -> object:
        nonlocal monotonic_now
        monotonic_now += 1.0  # Wait for a worker thread.
        result = await to_thread(func, *args)
        monotonic_now += 1.0  # Wait for the event loop to resume.
        return result

    # Simulate the handoff delays without depending on host load or wall-clock sleeps.
    monkeypatch.setattr(monitor_module, "time", SimpleNamespace(monotonic=lambda: monotonic_now))
    monkeypatch.setattr(asyncio, "to_thread", delayed_to_thread)
    monitor, current = _monitor(tmp_path, _config(), scan_spacing_factor=10)
    try:
        await monitor.sync(current[0])
        await _until(lambda: monitor.status().snapshot is not None)

        scans.spend[ALICE] = 2.0
        monitor.response_finished(ALICE, None, OCTOBER)
        await _until(lambda: monitor._spend_usd(ALICE) == 2.0)
    finally:
        await monitor.stop()


@pytest.mark.asyncio
async def test_reconciliation_interval_schedules_scans_and_finished_replies_do_not(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Voice calls and helpers add spend no reply reports, so only the slow reconciliation rescans for them."""
    scans = _Scans(monkeypatch, {ALICE: 1.0})
    replies_only, _current = _monitor(tmp_path, _config(), tick_seconds=0.01)
    await replies_only.sync(_config())
    await _until(lambda: replies_only.status().snapshot is not None)

    for _ in range(5):
        replies_only.response_finished(ALICE, 1.0, OCTOBER)
    await _quiet()

    assert scans.calls == 1
    assert replies_only._spend_usd(ALICE) == 6.0
    await replies_only.stop()

    reconciling, _current = _monitor(tmp_path, _config(), tick_seconds=0.01, reconcile_seconds=0.05)
    await reconciling.sync(_config())
    await _until(lambda: scans.calls >= 4)
    await reconciling.stop()


@pytest.mark.asyncio
async def test_a_new_month_drops_last_months_spend_and_scans_again(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = _Clock()
    scans = _Scans(monkeypatch, {ALICE: 9.0})
    monitor, _current = _monitor(tmp_path, _config(), clock, tick_seconds=0.01)
    await monitor.sync(_config())
    await _until(lambda: monitor.status().snapshot is not None)
    monitor.response_finished(ALICE, 2.0, OCTOBER)
    assert _decide(monitor, ALICE, "astra") == "luna"
    scans.release.clear()
    scans.spend = {ALICE: 0.5}

    clock.now = datetime(2026, 11, 1, 0, 5, tzinfo=UTC)

    assert monitor._spend_usd(ALICE) == 0.0
    assert _decide(monitor, ALICE, "astra") == "astra"
    await _until(lambda: scans.calls == 2)
    scans.release.set()
    await _until(
        lambda: (snapshot := monitor.status().snapshot) is not None and snapshot.period_start == date(2026, 11, 1),
    )
    assert monitor._spend_usd(ALICE) == 0.5
    await monitor.stop()


@pytest.mark.asyncio
async def test_status_lists_only_people(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Replies for bridge bots are never swapped, so the budget list leaves them out."""
    config = _config().model_copy(update={"bot_accounts": ["@bridgebot:example.test"]})
    monitor, _scans, _current = await _started(
        tmp_path,
        monkeypatch,
        {"@bridgebot:example.test": 50.0, BOB: 3.0},
        config,
    )

    assert [user.user_id for user in monitor.status().users] == [BOB]
    await monitor.stop()


@pytest.mark.asyncio
async def test_a_reply_that_started_last_month_adds_nothing_and_requests_a_scan(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A scan dates usage by request, so the part of a reply spent before the month began belongs to the month before."""
    clock = _Clock()
    clock.now = datetime(2026, 11, 1, 0, 30, tzinfo=UTC)
    scans = _Scans(monkeypatch, {ALICE: 1.0})
    monitor, _current = _monitor(tmp_path, _config(), clock)
    await monitor.sync(_config())
    await _until(lambda: monitor.status().snapshot is not None)

    monitor.response_finished(ALICE, 6.0, datetime(2026, 10, 31, 23, 50, tzinfo=UTC))

    assert monitor._spend_usd(ALICE) == 1.0
    await _until(lambda: scans.calls == 2)
    await monitor.stop()


@pytest.mark.asyncio
async def test_lower_spend_applies_even_while_some_stores_are_unread(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Agents nobody has used yet have no store, so a price cut must still lower spend."""
    monitor, scans, current = await _started(tmp_path, monkeypatch, {ALICE: 12.0})
    scans.spend, scans.unavailable = {ALICE: 3.0}, 1
    current[0] = _config()
    current[0].models["astra"].pricing = ModelPricing(input=1, output=6)

    await monitor.sync(current[0])
    await _until(lambda: monitor._spend_usd(ALICE) == 3.0)
    await monitor.stop()


def test_unpriced_named_connection_does_not_take_an_unrelated_budget_fallback(tmp_path: Path) -> None:
    config = Config(
        models=_config().models
        | {
            "shared": ModelConfig(provider="codex", id="same-upstream"),
            "work": ModelConfig(
                provider="codex",
                id="same-upstream",
                extra_kwargs={"auth_scope": "user", "connection": "work"},
            ),
        },
        budgets={"monthly_limit_usd": 0, "fallback_model": "shared"},
    )
    paths = usage_paths(tmp_path)
    assert budget_model(config, paths, None, ALICE, "astra") == "shared"
    assert budget_model(config, paths, None, ALICE, "work") == "work"


@pytest.mark.parametrize(("priced", "unpriced"), [("google", "gemini"), ("codex", "openai_codex")])
def test_provider_aliases_of_a_priced_model_are_swapped_too(tmp_path: Path, priced: str, unpriced: str) -> None:
    config = _config(monthly_limit_usd=0)
    config.models["priced"] = ModelConfig(provider=priced, id="shared-model", pricing=ModelPricing(input=1, output=2))
    config.models["alias"] = ModelConfig(provider=unpriced, id="shared-model")

    assert budget_model(config, usage_paths(tmp_path), None, ALICE, "alias") == "luna"


@pytest.mark.parametrize(
    ("priced", "alias"),
    [
        ({"provider": "codex", "id": "openai-codex/gpt-6.1-sol"}, {"provider": "codex", "id": "gpt-6.1-sol"}),
        ({"provider": "kimi", "id": "k3"}, {"provider": "kimi_code", "id": "kimi-code/k3"}),
        (
            {"provider": "openai", "id": "gpt-6-astra", "api": "responses"},
            {"provider": "openai", "id": "gpt-6-astra", "api": "chat_completions"},
        ),
    ],
)
def test_an_entry_recorded_as_a_priced_model_is_swapped_too(
    tmp_path: Path,
    priced: dict[str, Any],
    alias: dict[str, Any],
) -> None:
    """An entry that differs from a priced one only in ID prefix or API transport records the same model's usage."""
    config = _config(monthly_limit_usd=0)
    config.models["priced"] = ModelConfig(**priced, pricing=ModelPricing(input=1, output=2))
    config.models["alias"] = ModelConfig(**alias)

    assert budget_model(config, usage_paths(tmp_path), None, ALICE, "alias") == "luna"


def test_checking_the_budget_quietly_logs_no_fallback(tmp_path: Path) -> None:
    config = _config(monthly_limit_usd=0)
    paths = usage_paths(tmp_path)

    with capture_logs() as logs:
        assert budget_model(config, paths, None, ALICE, "astra", log_fallback=False) == "luna"
        assert budget_model(config, paths, None, ALICE, "astra") == "luna"

    assert [entry["event"] for entry in logs if entry["event"] == "budget_fallback_applied"] == [
        "budget_fallback_applied",
    ]


@pytest.mark.asyncio
async def test_a_finished_replys_cost_can_apply_the_fallback_without_a_scan(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monitor, scans, _current = await _started(tmp_path, monkeypatch, {ALICE: 9.0})
    assert _decide(monitor, ALICE, "astra") == "astra"

    monitor.response_finished(ALICE, 1.5, OCTOBER)
    await _quiet()

    assert monitor._spend_usd(ALICE) == 10.5
    assert _decide(monitor, ALICE, "astra") == "luna"
    assert scans.calls == 1
    await monitor.stop()


@pytest.mark.asyncio
@pytest.mark.parametrize("in_flight", [False, True], ids=["published", "in-flight"])
@pytest.mark.parametrize("cost_usd", [0.50, 0.0], ids=["priced", "quoted-before-price-change"])
async def test_reply_overlapping_a_scan_recounts_without_double_booking(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    in_flight: bool,
    cost_usd: float,
) -> None:
    clock = _Clock()
    config = _config(monthly_limit_usd=0.75)
    scans = _Scans(monkeypatch, {})
    monitor, _current = _monitor(tmp_path, config, clock)
    await monitor.sync(config)
    try:
        await _until(lambda: monitor.status().snapshot is not None)
        monitor.response_finished(BOB, 0.25, OCTOBER)
        clock.now += timedelta(seconds=1)
        scans.spend = {ALICE: 0.375, BOB: 0.25}
        if in_flight:
            scans.release.clear()
        monitor.response_finished(BOB, None, None)
        await _until(lambda: scans.calls == 2)
        if not in_flight:
            await _until(lambda: monitor._spend_usd(ALICE) == 0.375)
            scans.release.clear()
        # Zero may be a quote under old pricing, not proof that the new scan will find no spend.
        monitor.response_finished(ALICE, cost_usd, clock.now if in_flight else OCTOBER)
        assert monitor._spend_usd(ALICE) == (0.0 if in_flight else 0.375)
        assert _decide(monitor, ALICE, "astra") == "astra"
        assert monitor._spend_usd(BOB) == 0.25
        scans.spend[ALICE] = 0.50
        scans.release.set()
        await _until(lambda: scans.calls == 3 and monitor._spend_usd(ALICE) == 0.50)
        await _quiet()
        assert scans.calls == 3
        # A new turn at the publication time can still book immediately.
        monitor.response_finished(ALICE, 0.25, clock.now)
        assert _decide(monitor, ALICE, "astra") == "luna"
    finally:
        scans.release.set()
        await monitor.stop()


@pytest.mark.asyncio
async def test_reply_started_during_scan_and_finished_after_publication_recounts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = _Clock()
    config = _config(monthly_limit_usd=0.75)
    scans = _Scans(monkeypatch, {ALICE: 0.375})
    monitor, _current = _monitor(tmp_path, config, clock)
    scans.release.clear()
    await monitor.sync(config)
    try:
        await _until(lambda: scans.calls == 1)
        started_during_scan = OCTOBER + timedelta(seconds=1)
        clock.now = started_during_scan + timedelta(seconds=1)
        scans.release.set()
        await _until(lambda: monitor.status().snapshot is not None)
        assert monitor.status().to_dict()["generated_at"] == OCTOBER.isoformat()

        clock.now += timedelta(seconds=1)
        monitor.response_finished(BOB, 0.25, clock.now)
        assert monitor._spend_usd(BOB) == 0.25
        assert not monitor._wake.is_set()

        scans.spend = {ALICE: 0.50, BOB: 0.25}
        monitor.response_finished(ALICE, 0.50, started_during_scan)
        assert monitor._spend_usd(ALICE) == 0.375  # Not 0.875: the published scan already counted part of the turn.
        assert _decide(monitor, ALICE, "astra") == "astra"
        await _until(lambda: scans.calls == 2 and monitor._spend_usd(ALICE) == 0.50)
        await _quiet()
        assert scans.calls == 2
    finally:
        scans.release.set()
        await monitor.stop()


@pytest.mark.asyncio
async def test_a_reply_counts_for_the_person_a_scan_charges(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """An alias counts for its canonical user, and a reply requested by an agent or a bot counts for nobody."""
    config = _config().model_copy(update={"bot_accounts": [BRIDGE_BOT]})
    monitor, scans, _current = await _started(tmp_path, monkeypatch, {}, config)
    paths = monitor.runtime_paths
    persist_owner_account(paths)
    router = fixture_entity_matrix_id(ROUTER_AGENT_NAME, config.get_domain(paths), paths).full_id
    assert budget_user_id(router, config, paths) is None

    monitor.response_finished(ALICE_BRIDGE, 2.0, OCTOBER)
    for requester_id in (BRIDGE_BOT, router, None):
        monitor.response_finished(requester_id, 4.0, OCTOBER)
        # Nobody is charged for such a reply, so not knowing its cost needs no scan.
        monitor.response_finished(requester_id, None, OCTOBER)
    await _quiet()

    assert scans.calls == 1
    assert monitor._spend_usd(ALICE) == 2.0
    assert monitor._spend_usd(BRIDGE_BOT) == 0.0
    assert monitor._spend_usd(router) == 0.0
    assert [(user.user_id, user.spend_usd) for user in monitor.status().users] == [(ALICE, 2.0)]
    await monitor.stop()


@pytest.mark.asyncio
async def test_a_completed_unpriced_reply_neither_adds_nor_scans(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monitor, scans, _current = await _started(tmp_path, monkeypatch, {ALICE: 3.0})

    monitor.response_finished(ALICE, 0.0, OCTOBER)
    monitor.response_finished(BOB, 0.0, OCTOBER)
    await _quiet()

    assert scans.calls == 1
    assert [(user.user_id, user.spend_usd) for user in monitor.status().users] == [(ALICE, 3.0)]
    await monitor.stop()


@pytest.mark.asyncio
async def test_each_scan_logs_its_duration_and_whether_something_requested_it(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A scan holds the GIL in a worker thread, so how long each one ran and what started it is logged."""
    _Scans(monkeypatch, {ALICE: 1.0})
    monitor, _current = _monitor(tmp_path, _config(), tick_seconds=0.01, reconcile_seconds=0.05)

    with capture_logs() as logs:
        await monitor.sync(_config())
        await _until(lambda: sum(entry["event"] == "budget_scan_completed" for entry in logs) >= 2)
        await monitor.stop()

    completed = [entry for entry in logs if entry["event"] == "budget_scan_completed"]
    assert [entry["requested"] for entry in completed[:2]] == [True, False]
    assert all(entry["duration_seconds"] >= 0 and entry["scanned_sources"] == 2 for entry in completed)


@pytest.mark.asyncio
async def test_a_stopped_reply_adds_nothing_and_requests_a_scan(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A stopped, failed, or resumed reply reports no exact cost, but its run's usage is stored, so a scan counts it."""
    monitor, scans, _current = await _started(tmp_path, monkeypatch, {ALICE: 5.0})
    scans.release.clear()
    scans.spend = {ALICE: 7.0}

    monitor.response_finished(ALICE, None, OCTOBER)

    assert monitor._spend_usd(ALICE) == 5.0
    await _until(lambda: scans.calls == 2)
    scans.release.set()
    await _until(lambda: monitor._spend_usd(ALICE) == 7.0)
    await monitor.stop()


@pytest.mark.asyncio
async def test_replies_before_the_first_scan_count_nothing_until_it_completes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The first scan covers replies that finished before it started, so they are not added on top of it."""
    scans = _Scans(monkeypatch, {ALICE: 3.0})
    monitor, _current = _monitor(tmp_path, _config())
    monitor.response_finished(ALICE, 20.0, OCTOBER)

    assert monitor._spend_usd(ALICE) == 0.0
    assert _decide(monitor, ALICE, "astra") == "astra"
    await monitor.sync(_config())
    await _until(lambda: scans.calls == 1 and monitor.status().snapshot is not None)
    assert monitor._spend_usd(ALICE) == 3.0
    await monitor.stop()


@pytest.mark.asyncio
async def test_status_shows_the_latest_scan_plus_finished_replies(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monitor, _scans, _current = await _started(tmp_path, monkeypatch, {ALICE: 12.0, BOB: 3.0})

    monitor.response_finished(BOB, 8.0, OCTOBER)
    monitor.response_finished(CAROL, 1.5, OCTOBER)
    status = monitor.status()

    assert [(user.user_id, user.spend_usd, user.over_budget) for user in status.users] == [
        (ALICE, 12.0, True),
        (BOB, 11.0, True),
        (CAROL, 1.5, False),
    ]
    assert status.to_dict()["generated_at"] == OCTOBER.isoformat()
    await monitor.stop()


@pytest.mark.asyncio
async def test_a_rescan_keeps_the_total_a_finished_reply_added(tmp_path: Path) -> None:
    """A reply's own cost and the scan of its stored run charge the same person the same amount."""
    config = _config()
    config.agents["code"] = AgentConfig(display_name="Code")
    paths = usage_paths(tmp_path)
    monitor = BudgetMonitor(
        runtime_paths=paths,
        config_provider=lambda: config,
        clock=_Clock(),
        min_scan_interval_seconds=0,
        scan_spacing_factor=0,
    )
    await monitor.sync(config)
    await _until(lambda: monitor.status().snapshot is not None)
    model = build_model_provider(config, paths, "astra").identity
    tokens = TokenCounts(input_tokens=1_000_000, output_tokens=100_000, total_tokens=1_100_000)
    metrics = RunMetrics(
        tokens=tokens,
        details={"model": [ModelMetrics(tokens=tokens, id=model.id, provider=model.provider)]},
    )
    persist_session(
        create_session_storage("code", config, paths, None),
        ConversationSession(
            kind="agent",
            session_id="session-1",
            owner_id="code",
            runs=[
                RunRecord(
                    run_id="run-1",
                    user_id=ALICE_BRIDGE,
                    model_provider=model.provider,
                    model=model.id,
                    created_at=int(datetime(2026, 10, 3, tzinfo=UTC).timestamp()),
                    metrics=metrics,
                ),
            ],
        ),
    )
    prices = model_prices(config)
    cost, unknown, _ = price_run_usage(metrics, (), model_provider=model.provider, model_id=model.id, prices=prices)
    assert not unknown
    monitor.response_finished(ALICE_BRIDGE, cost, OCTOBER)
    assert monitor._spend_usd(ALICE) == pytest.approx(8.0)
    first_scan = monitor.status().snapshot

    monitor.response_finished(ALICE, None, OCTOBER)
    await _until(lambda: monitor.status().snapshot is not first_scan)

    assert monitor._spend_usd(ALICE) == pytest.approx(8.0)
    await monitor.stop()


def _edited(edit: str) -> Config:
    """Return a config with one shared agent, changed as ``edit`` names."""
    config = _config(
        monthly_limit_usd=20 if edit == "limit" else 10,
        fallback_model="local" if edit == "fallback_model" else "luna",
    )
    config.agents["code"] = AgentConfig(
        display_name="Coder" if edit == "display_name" else "Code",
        instructions=["Review code."] if edit == "prompt" else ["Write code."],
        private=AgentPrivateConfig(per="user") if edit == "private_agent" else None,
    )
    if edit == "price":
        config.models["luna"].pricing = ModelPricing(input=0.1, output=1)
    elif edit == "agent_added":
        config.agents["docs"] = AgentConfig(display_name="Docs")
    elif edit == "team_added":
        config.teams["engineering"] = TeamConfig(display_name="Engineering", role="Team", agents=["code"])
    elif edit == "bot_account":
        config.bot_accounts = [BRIDGE_BOT]
    elif edit == "internal_user":
        config.mindroom_user = MindRoomUserConfig(username="internal")
    elif edit == "aliases":
        config.authorization = AuthorizationConfig(aliases={BOB: [ALICE_BRIDGE]})
    return config


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("edit", "rescans"),
    [
        ("unchanged", False),
        ("prompt", False),
        ("display_name", False),
        # Caps and the fallback model apply when spend is read, so they change nothing a scan counts.
        ("limit", False),
        ("fallback_model", False),
        ("price", True),
        ("agent_added", True),
        ("private_agent", True),
        ("team_added", True),
        ("bot_account", True),
        ("internal_user", True),
        ("aliases", True),
    ],
)
async def test_a_config_reload_rescans_only_when_it_changes_what_a_scan_counts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    edit: str,
    rescans: bool,
) -> None:
    monitor, scans, current = await _started(tmp_path, monkeypatch, {ALICE: 9.0}, _edited("unchanged"))
    assert scans.calls == 1
    current[0] = _edited(edit)

    await monitor.sync(current[0])
    if rescans:
        await _until(lambda: scans.calls == 2)
    await _quiet()

    assert scans.calls == 1 + rescans
    await monitor.stop()


@pytest.mark.asyncio
async def test_turning_budgets_off_and_on_again_rescans(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Replies add nothing while budgets are off, so the spend counted before them is stale once budgets are back on."""
    monitor, scans, current = await _started(tmp_path, monkeypatch, {ALICE: 9.0})
    enabled = current[0]
    assert monitor.spend_ready_for(enabled)
    current[0] = enabled.model_copy(update={"budgets": None})
    await monitor.sync(current[0])
    await _quiet()
    assert scans.calls == 1

    scans.release.clear()
    try:
        current[0] = enabled
        await monitor.sync(current[0])
        await _until(lambda: scans.calls == 2)
        assert not monitor.spend_ready_for(enabled)
        scans.release.set()
        await _until(lambda: monitor.spend_ready_for(enabled))
    finally:
        scans.release.set()
        await monitor.stop()


def test_the_scan_fingerprint_follows_what_a_scan_reads_not_how_the_config_is_written(tmp_path: Path) -> None:
    paths = usage_paths(tmp_path)
    config = _edited("team_added")
    config.agents["docs"] = AgentConfig(display_name="Docs")
    config.teams["research"] = TeamConfig(display_name="Research", role="Team", agents=["docs"])
    config.bot_accounts = [BRIDGE_BOT, "@otherbot:example.test"]
    config.authorization = AuthorizationConfig(
        aliases={ALICE: [ALICE_BRIDGE, "@slack-alice:example.test"], BOB: ["@telegram-bob:example.test"]},
    )
    reordered = config.model_copy(
        update={
            "models": dict(reversed(config.models.items())),
            "agents": dict(reversed(config.agents.items())),
            "teams": dict(reversed(config.teams.items())),
            "bot_accounts": list(reversed(config.bot_accounts)),
            "authorization": AuthorizationConfig(
                aliases={BOB: ["@telegram-bob:example.test"], ALICE: ["@slack-alice:example.test", ALICE_BRIDGE]},
            ),
        },
    )
    moved_sessions = resolve_runtime_paths(
        config_path=paths.config_path,
        storage_path=paths.storage_root,
        process_env={"MINDROOM_SESSION_STORAGE_PATH": str(tmp_path / "sessions")},
    )

    assert _scan_fingerprint(reordered, paths) == _scan_fingerprint(config, paths)
    # A scan reads the sessions where they are stored.
    assert _scan_fingerprint(config, moved_sessions) != _scan_fingerprint(config, paths)
