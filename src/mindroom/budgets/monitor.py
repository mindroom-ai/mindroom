"""Month-to-date spend per requester and the fallback model decision it drives.

A full scan of retained usage runs in a worker thread at start, after a config reload that changes what it counts, when
the UTC month changes, and on a slow reconciliation interval, which also picks up usage no reply reports, such as
helper calls, voice calls, and summaries.
A finished reply replaces any scanned spend for its own turn with the exact live quote.
A reply whose cost is unknown, such as a stopped or failed run or one resumed after an approval, requests a scan.
Spend is checked when a reply starts, so the reply that crosses a cap still finishes on its model, and the requester's
next reply uses the fallback model.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import json
import math
import time
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from typing import TYPE_CHECKING

from mindroom.background_tasks import SupervisedLoop
from mindroom.budgets.caps import BudgetCaps, UserCap, budget_caps_path
from mindroom.budgets.limits import limit_reached
from mindroom.budgets.pricing import is_priced_model, model_prices
from mindroom.budgets.spend import SpendSnapshot, collect_monthly_spend, month_bounds
from mindroom.config.models import split_model_reference
from mindroom.constants import resolve_session_state_root
from mindroom.logging_config import get_logger
from mindroom.providers.identity import model_identity
from mindroom.requester_identity import is_human_requester_id, resolve_human_requester_alias
from mindroom.session_storage.agent_storage import session_database_settings
from mindroom.usage.settlement import BudgetQuote

if TYPE_CHECKING:
    from collections.abc import Callable

    from mindroom.config.budgets import BudgetsConfig
    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths

__all__ = [
    "BudgetCost",
    "BudgetMonitor",
    "budget_allows_model_fallback",
    "budget_fallback_model",
    "budget_model",
    "budget_user_id",
]

# A fresh quote is evaluated synchronously and is never retained by the monitor.
type BudgetCost = float | Callable[[Config], float | None] | None

logger = get_logger(__name__)

_MIN_SCAN_INTERVAL_SECONDS = 30.0
# A scan is CPU-bound Python in a worker thread, so it holds the GIL the event loop needs.
# Spacing scan starts by ten scan durations keeps a slow scan from starving the loop.
_SCAN_SPACING_FACTOR = 10.0
# Replies add their own cost between scans; this rescan adds usage no reply reports and replaces their running totals.
_RECONCILE_SECONDS = 6 * 60 * 60.0
# How often the loop checks whether the month changed or reconciliation is due; a check that finds neither is free.
_TICK_SECONDS = 300.0


def _budget_limit_usd(budgets: BudgetsConfig, cap: UserCap | None) -> float | None:
    """Return the monthly cap in USD for a user with ``cap``, or None when the user is uncapped."""
    return cap.limit_usd if cap is not None else budgets.monthly_limit_usd


def budget_user_id(user_id: str, config: Config, runtime_paths: RuntimePaths) -> str | None:
    """Return the canonical person whose cap and spend ``user_id`` uses, or None for agents and bots."""
    if not is_human_requester_id(user_id, config, runtime_paths):
        return None
    # A bridge alias shares its canonical user's spend, so it shares one cap too.
    return resolve_human_requester_alias(user_id, config, runtime_paths)


def _scan_fingerprint(config: Config, runtime_paths: RuntimePaths) -> str:
    """Return a digest of whether budgets are on and of the settings that change what a scan counts.

    Those are prices, the session stores a scan reads, and the agents, teams, bot accounts, internal user, and aliases
    that decide whose spend a run is. Caps and the fallback model apply when spend is read, so they are left out.
    """
    prices = [
        [provider, model_id, priced.pricing.model_dump(mode="json"), priced.input_includes_cache]
        for (provider, model_id), priced in sorted(model_prices(config).items())
    ]
    settings = session_database_settings(runtime_paths, config)
    payload = [
        # Replies add nothing while budgets are off, so turning them back on must recount.
        config.budgets is not None,
        prices,
        (settings.backend, settings.postgres_schema, settings.database_url, str(settings.expected_generation)),
        str(resolve_session_state_root(runtime_paths.storage_root, runtime_paths).expanduser().resolve()),
        sorted((name, agent.private is not None) for name, agent in config.agents.items()),
        sorted(config.teams),
        sorted(config.bot_accounts),
        config.mindroom_user.username if config.mindroom_user is not None else None,
        {canonical: sorted(aliases) for canonical, aliases in config.authorization.aliases.items()},
    ]
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def _is_budget_fallback_ref(config: Config, ref: str, fallback_model: str) -> bool:
    """Return whether ``ref`` matches ``budgets.fallback_model``, respecting an explicit ``@level``."""
    if fallback_model in (ref, split_model_reference(ref)[0]):
        return True
    base, level = split_model_reference(ref)
    model_cfg = config.models.get(base)
    return (
        level is None
        and model_cfg is not None
        and model_cfg.reasoning is not None
        and fallback_model == f"{base}@{model_cfg.reasoning.default}"
    )


def _spend_at_cap(
    config: Config,
    runtime_paths: RuntimePaths,
    monitor: BudgetMonitor | None,
    requester_id: str,
) -> tuple[str, float, float] | None:
    """Return canonical requester, spend and limit if the cap has been reached."""
    if config.budgets is None or (user_id := budget_user_id(requester_id, config, runtime_paths)) is None:
        return None
    limit = _budget_limit_usd(config.budgets, monitor.caps.get(user_id) if monitor is not None else None)
    if limit is None:
        return None
    spend = monitor._spend_usd(user_id) if monitor is not None else 0.0
    return (user_id, spend, limit) if limit_reached(spend, limit) else None


def budget_model(
    config: Config,
    runtime_paths: RuntimePaths,
    monitor: BudgetMonitor | None,
    requester_id: str | None,
    model_name: str,
    *,
    log_fallback: bool = True,
) -> str:
    """Return the model a reply for this requester should use under their budget.

    ``config`` is the snapshot ``model_name`` was resolved from, so the fallback names a model it defines.
    Without a monitor neither spend nor per-user caps are known, so the default cap applies against zero spend.
    Callers that only check, without choosing a reply model, pass ``log_fallback=False``.
    """
    budgets = config.budgets
    if budgets is None or requester_id is None:
        return model_name
    # A fallback that names no level is that model at any level, so a reference to one keeps the level it names.
    # Unpriced models add no tracked spend, so swapping them could only raise cost.
    if _is_budget_fallback_ref(config, model_name, budgets.fallback_model) or not is_priced_model(config, model_name):
        return model_name
    cap = _spend_at_cap(config, runtime_paths, monitor, requester_id)
    if cap is None:
        return model_name
    if log_fallback:
        canonical_requester_id, spend, limit = cap
        logger.info(
            "budget_fallback_applied",
            requester_id=canonical_requester_id,
            model=model_name,
            fallback_model=budgets.fallback_model,
            spend_usd=round(spend, 4),
            limit_usd=limit,
        )
    return budgets.fallback_model


def budget_fallback_model(config: Config, monitor: BudgetMonitor | None, model_name: str) -> str | None:
    """Return the possible budget fallback before the requester and their spend are known."""
    budgets = config.budgets
    if budgets is None or (
        budgets.monthly_limit_usd != 0
        and (monitor is None or (budgets.monthly_limit_usd is None and not monitor.caps.entries()))
    ):
        return None
    return budgets.fallback_model if is_priced_model(config, model_name) else None


def budget_allows_model_fallback(
    config: Config,
    live: Config,
    runtime_paths: RuntimePaths,
    monitor: BudgetMonitor | None,
    requester_id: str | None,
    model_name: str,
) -> bool:
    """Check the live cap against the configured route actually serving the fallback."""
    if live.budgets is None or requester_id is None:
        return True
    if _spend_at_cap(live, runtime_paths, monitor, requester_id) is None:
        return True
    pinned, current = config.models.get(model_name), live.models.get(model_name)
    same_destination = config is live or (
        pinned is not None
        and current is not None
        and pinned.configured_destination() == current.configured_destination()
    )
    if same_destination:
        exempt = _is_budget_fallback_ref(config, model_name, live.budgets.fallback_model)
        return exempt or not is_priced_model(live, model_name)
    if pinned is None:
        return True
    # Either price table can price the retained identity; it cannot inherit the new destination's budget exemption.
    identity = model_identity(pinned)
    key = (identity.provider, identity.id)
    return key not in model_prices(config) and key not in model_prices(live)


@dataclass(frozen=True, slots=True)
class _BudgetUserStatus:
    """One requester's month-to-date spend against their cap."""

    user_id: str
    spend_usd: float
    limit_usd: float | None
    over_budget: bool
    cap: UserCap | None

    def to_dict(self) -> dict[str, object]:
        """Return the dashboard row."""
        cap = self.cap
        return {
            "user_id": self.user_id,
            "spend_usd": self.spend_usd,
            "limit_usd": self.limit_usd,
            "over_budget": self.over_budget,
            "override_usd": cap.limit_usd if cap is not None else None,
            "updated_at": cap.updated_at.isoformat() if cap is not None else None,
            "updated_by": cap.updated_by if cap is not None else None,
        }


@dataclass(frozen=True, slots=True)
class _BudgetStatus:
    """Budget settings and month-to-date spend for the dashboard."""

    enabled: bool
    period_start: date | None = None
    period_end: date | None = None
    snapshot: SpendSnapshot | None = None
    default_limit_usd: float | None = None
    fallback_model: str | None = None
    users: tuple[_BudgetUserStatus, ...] = ()

    def to_dict(self) -> dict[str, object]:
        """Return the dashboard payload."""
        if not self.enabled or self.period_start is None or self.period_end is None:
            return {"enabled": False}
        snapshot = self.snapshot
        return {
            "enabled": True,
            "period_start": self.period_start.isoformat(),
            "period_end": self.period_end.isoformat(),
            "generated_at": snapshot.generated_at.isoformat() if snapshot is not None else None,
            "default_limit_usd": self.default_limit_usd,
            "fallback_model": self.fallback_model,
            "users": [user.to_dict() for user in self.users],
            "unpriced_models": [
                {"provider": row.provider, "model": row.model, "total_tokens": row.total_tokens}
                for row in (snapshot.unpriced_models if snapshot is not None else ())
            ],
            "coverage": {
                "scanned_sources": snapshot.scanned_sources if snapshot is not None else 0,
                "unavailable_sources": snapshot.unavailable_sources if snapshot is not None else 0,
            },
        }


def _utc_now() -> datetime:
    return datetime.now(UTC)


@dataclass(frozen=True, slots=True)
class _FinishedTurn:
    user_id: str
    amount: float
    session_id: str | None = None
    run_ids: frozenset[str] = frozenset()

    def adjustment(self, snapshot: SpendSnapshot | None) -> float:
        """Replace the dollars this scan booked for the turn, not their value at today's rates."""
        if snapshot is None or self.session_id is None:
            return self.amount
        booked = snapshot.booked_usd.get(self.user_id, {})
        return self.amount - math.fsum(booked.get((self.session_id, run_id), 0.0) for run_id in self.run_ids)


@dataclass(slots=True)
class _ScanFinishes:
    month: date
    turns: list[_FinishedTurn] = field(default_factory=list)


@dataclass
class BudgetMonitor:
    """Keep month-to-date spend current off the event loop and decide when a reply uses the fallback model."""

    name = "budgets"
    runtime_paths: RuntimePaths
    config_provider: Callable[[], Config | None]
    clock: Callable[[], datetime] = _utc_now
    min_scan_interval_seconds: float = _MIN_SCAN_INTERVAL_SECONDS
    scan_spacing_factor: float = _SCAN_SPACING_FACTOR
    reconcile_seconds: float = _RECONCILE_SECONDS
    tick_seconds: float = _TICK_SECONDS
    caps: BudgetCaps = field(init=False)
    _snapshot: SpendSnapshot | None = field(default=None, init=False)
    _snapshot_fingerprint: str | None = field(default=None, init=False)
    # The scan fingerprint of the config the latest sync applied.
    _synced_fingerprint: str | None = field(default=None, init=False)
    _adjustment_month: date | None = field(default=None, init=False)
    _adjustments: dict[str, float] = field(default_factory=dict, init=False)
    # Only exact turn settlements need replay against a different base when an ongoing scan publishes.
    _during_scan: _ScanFinishes | None = field(default=None, init=False)
    _wake: asyncio.Event = field(default_factory=asyncio.Event, init=False)
    _loop: SupervisedLoop = field(init=False)

    def __post_init__(self) -> None:
        """Load the per-user caps a previous run stored."""
        self.caps = BudgetCaps(budget_caps_path(self.runtime_paths))
        self._loop = SupervisedLoop("budget_monitor", self._run)

    async def sync(self, config: Config) -> None:
        """Refresh when enabled and forget the last scan when budgets are disabled."""
        if config.budgets is None:
            self._snapshot = self._snapshot_fingerprint = self._synced_fingerprint = None
            self._adjustment_month = None
            self._adjustments.clear()
            self._during_scan = None
            self._wake.clear()
            # An in-flight scan predates usage recorded with budgets off and must not publish after re-enable.
            await self._loop.stop()
            return
        fingerprint = _scan_fingerprint(config, self.runtime_paths)
        previous, self._synced_fingerprint = self._synced_fingerprint, fingerprint
        self._loop.start()
        if fingerprint != previous:
            self._request_scan()

    def response_finished(
        self,
        requester_id: str | None,
        cost_usd: BudgetCost,
        started_at: datetime | None,
    ) -> None:
        """Add a finished reply's cost to its requester's spend until a scan covers the reply, or request a scan.

        ``requester_id`` is the requester the reply ran for, which its stored run names, so the cost counts for the
        person a scan charges: an alias's canonical user, and nobody for an agent or a bot. A private agent keeps one
        instance per requester, so that requester is also the owner a scan charges for a run that names none, and a
        team reply's cost covers its members' runs, which name the same requester.
        ``cost_usd`` is the exact cost of the reply's stored usage, zero when it used no priced model, or None when it
        is unknown; then a scan counts the usage instead. A callback quotes fresh usage using the live config.
        ``started_at`` is when the reply's turn was requested, None when its cost cannot be dated; a scan dates usage
        by request, so a reply that started in an earlier month has an unknown cost for this one.
        """
        if requester_id is None:
            return
        config = self.config_provider()
        if config is None or config.budgets is None:
            return
        user_id = budget_user_id(requester_id, config, self.runtime_paths)
        if user_id is None:
            return
        month = month_bounds(self.clock())[0]
        quote = cost_usd if isinstance(cost_usd, BudgetQuote) else None
        if (
            started_at is None
            or month_bounds(started_at)[0] != month
            or (quote is not None and quote.usage_month not in (None, month))
        ):
            self._request_scan()
            return
        amount = cost_usd(config) if callable(cost_usd) else cost_usd
        if not isinstance(amount, (int, float)) or (quote is not None and quote.session_id is None):
            self._request_scan()
            return
        if self._adjustment_month != month:
            self._adjustment_month = month
            self._adjustments.clear()
        # Scalar callers supply no run identity, so their amount passes through unchanged.
        finished = (
            _FinishedTurn(user_id, amount, quote.session_id, quote.run_ids) if quote else _FinishedTurn(user_id, amount)
        )
        if (scan := self._during_scan) is not None and scan.month == month:
            scan.turns.append(finished)
        self._add_adjustment(user_id, finished.adjustment(self._current_snapshot()))

    def _add_adjustment(self, user_id: str, amount: float) -> None:
        if amount:
            self._adjustments[user_id] = self._adjustments.get(user_id, 0.0) + amount

    async def stop(self) -> None:
        """Stop the refresh loop; the last snapshot stays readable."""
        await self._loop.stop()

    def spend_ready_for(self, config: Config) -> bool:
        """Whether the completed scan covers this UTC month and the caller's pricing and usage scope."""
        return self._current_snapshot() is not None and self._snapshot_fingerprint == _scan_fingerprint(
            config,
            self.runtime_paths,
        )

    def _spend_usd(self, user_id: str) -> float:
        """Return a canonical requester's month-to-date spend, or zero until a scan of this month completed."""
        snapshot = self._current_snapshot()
        return 0.0 if snapshot is None else self._spend_with_replies(snapshot, user_id)

    def _spend_with_replies(self, snapshot: SpendSnapshot, user_id: str) -> float:
        """Return scanned spend plus the signed adjustments for turns that finished since then."""
        adjusted = self._adjustments.get(user_id, 0.0) if self._adjustment_month == snapshot.period_start else 0.0
        return max(0.0, snapshot.spend_usd.get(user_id, 0.0) + adjusted)

    def status(self) -> _BudgetStatus:
        """Return budget settings with month-to-date spend for each spender and each user with a cap."""
        config = self.config_provider()
        if config is None or config.budgets is None:
            return _BudgetStatus(enabled=False)
        budgets = config.budgets
        period_start, period_end = month_bounds(self.clock())
        snapshot = self._current_snapshot()
        spenders = set(snapshot.spend_usd) if snapshot is not None else set()
        if snapshot is not None and self._adjustment_month == period_start:
            spenders.update(self._adjustments)
        caps = self.caps.entries()
        users = []
        for user_id in spenders | set(caps):
            # Agents and bridge bots are never budgeted, and a cap stored under an ID that is now a
            # bridge alias no longer applies, because replies resolve that ID to its canonical user.
            if budget_user_id(user_id, config, self.runtime_paths) != user_id:
                continue
            cap = caps.get(user_id)
            limit = _budget_limit_usd(budgets, cap)
            user_spend = self._spend_with_replies(snapshot, user_id) if snapshot is not None else 0.0
            users.append(
                _BudgetUserStatus(
                    user_id=user_id,
                    spend_usd=user_spend,
                    limit_usd=limit,
                    over_budget=limit is not None and limit_reached(user_spend, limit),
                    cap=cap,
                ),
            )
        return _BudgetStatus(
            enabled=True,
            period_start=period_start,
            period_end=period_end,
            snapshot=snapshot,
            default_limit_usd=budgets.monthly_limit_usd,
            fallback_model=budgets.fallback_model,
            users=tuple(sorted(users, key=lambda user: (-user.spend_usd, user.user_id))),
        )

    def _current_snapshot(self) -> SpendSnapshot | None:
        """Return the latest snapshot unless it belongs to an earlier month."""
        snapshot = self._snapshot
        if snapshot is None or snapshot.period_start != month_bounds(self.clock())[0]:
            return None
        return snapshot

    def _request_scan(self) -> None:
        self._wake.set()

    async def _run(self) -> None:
        last_scan_started: float | None = None
        last_scan_seconds = 0.0
        while True:
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(self._wake.wait(), timeout=self.tick_seconds)
            config = self.config_provider()
            if config is None or config.budgets is None:
                self._wake.clear()
                continue
            if not self._wake.is_set() and not self._scan_due(last_scan_started):
                continue
            if last_scan_started is not None:
                interval = max(self.min_scan_interval_seconds, self.scan_spacing_factor * last_scan_seconds)
                delay = last_scan_started + interval - time.monotonic()
                if delay > 0:
                    await asyncio.sleep(delay)
            # Requests made while waiting are covered by this scan; ones made during it earn one trailing scan.
            # Startup, a config change, or a reply of unknown cost asks for a scan; otherwise the schedule is due.
            requested = self._wake.is_set()
            self._wake.clear()
            timing = await self._scan(requested=requested)
            if timing is not None:
                last_scan_started, last_scan_seconds = timing

    def _scan_due(self, last_scan_started: float | None) -> bool:
        """Return whether no scan was attempted yet, none of this month completed, or reconciliation is due."""
        return (
            last_scan_started is None
            or self._current_snapshot() is None
            or time.monotonic() - last_scan_started >= self.reconcile_seconds
        )

    async def _scan(self, *, requested: bool) -> tuple[float, float] | None:
        """Refresh spend and return start and duration for spacing, or None if budgets are off."""
        config = self.config_provider()
        if config is None or config.budgets is None or self._during_scan is not None:
            return None
        now = self.clock()
        pending = self._during_scan = _ScanFinishes(month_bounds(now)[0])
        fallback_started = time.monotonic()
        try:
            fingerprint = _scan_fingerprint(config, self.runtime_paths)
            snapshot, (scan_started, scan_seconds) = await asyncio.to_thread(self._collect, config, now)
        except Exception:
            logger.warning("budget_scan_failed", exc_info=True)
            # No worker timing: enforce only the minimum interval.
            return fallback_started, 0.0
        finally:
            active = self._during_scan is pending
            if active:
                self._during_scan = None
        if isinstance(snapshot, Exception):
            logger.warning("budget_scan_failed", exc_info=snapshot)
            return scan_started, scan_seconds
        if not active or snapshot.period_start != month_bounds(self.clock())[0]:
            return scan_started, scan_seconds
        self._snapshot, self._snapshot_fingerprint = snapshot, fingerprint
        self._adjustment_month = snapshot.period_start
        self._adjustments.clear()
        for finished in pending.turns:
            self._add_adjustment(finished.user_id, finished.adjustment(snapshot))
        logger.info(
            "budget_scan_completed",
            requested=requested,
            duration_seconds=round(scan_seconds, 3),
            scanned_sources=snapshot.scanned_sources,
            unavailable_sources=snapshot.unavailable_sources,
        )
        return scan_started, scan_seconds

    def _collect(self, config: Config, now: datetime) -> tuple[SpendSnapshot | Exception, tuple[float, float]]:
        result: SpendSnapshot | Exception
        # Spacing and logging both use worker timing; waiting for a worker or for the loop to resume isn't scan work.
        started = time.monotonic()
        try:
            result = collect_monthly_spend(config, self.runtime_paths, now, model_prices(config))
        except Exception as exc:
            result = exc
        finally:
            scan_seconds = time.monotonic() - started
        return result, (started, scan_seconds)
