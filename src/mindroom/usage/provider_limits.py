"""Per-account provider usage limit aggregation, 7-day token/cost attribution, and caching."""

from __future__ import annotations

import asyncio
import copy
import hashlib
import json
import time
from collections import OrderedDict
from contextlib import suppress
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from datetime import time as dt_time
from typing import TYPE_CHECKING
from weakref import WeakKeyDictionary

from mindroom.ai_policy import is_model_allowed
from mindroom.credentials.manager import get_runtime_credentials_manager
from mindroom.logging_config import get_logger
from mindroom.model_defaults import CODEX_BASE_URL
from mindroom.providers.claude_code.settings import ClaudeCodeTarget
from mindroom.providers.key_checks import model_uses_probe_endpoint
from mindroom.providers.openai.codex_auth import codex_login_owner, codex_login_status, shared_codex_home
from mindroom.usage.limit_store import (
    CODEX_PASSIVE_FRESHNESS,
    PassiveWindow,
    format_utc_iso,
    get_passive_windows,
    normalize_codex_scope_key,
    record_codex_windows,
)
from mindroom.usage.provider_accounts import AccountSpec, discover_accounts
from mindroom.usage.provider_analytics import (
    AgentUsage7d,
    DailyAccountUsage,
    ModelUsage7d,
    TokenMix,
    UsageAttribution,
    attribute_7d_usage,
    opt_mix_dict,
    strip_rich_analytics,
)
from mindroom.usage.provider_probes import (
    ProbeResult,
    UnavailableReason,
    probe_claude_code,
    probe_codex,
    probe_openrouter,
)
from mindroom.usage.provider_usage_scan import USAGE_SCAN_TTL_SECONDS, put_bounded, scan_provider_usage, single_flight

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.credentials.manager import CredentialsManager
    from mindroom.usage.stats import DailyUsageScan

__all__ = [
    "ProviderLimitAccount",
    "ProviderUsageSnapshot",
    "fit_to_device_budget",
    "get_provider_usage_snapshot",
]

_CACHE_TTL_SECONDS = 60.0
_REFRESH_COOLDOWN_SECONDS = 10.0
_USAGE_REPORT_WAIT_SECONDS = 2.5
_MAX_CACHE_ENTRIES = 16
_MAX_LAST_GOOD_ENTRIES = 64
logger = get_logger(__name__)


@dataclass(frozen=True, slots=True)
class ProviderLimitAccount:
    """A billing account or usage-only provider group's 7-day token/cost summary and any quota windows.

    ``tokens_7d`` tracks ``TokenCounts.total_tokens``; ``token_mix_7d`` tracks processed tokens
    across all four mutually exclusive buckets, so its sum can exceed ``tokens_7d`` on
    Anthropic-style providers where ``total_tokens`` excludes cache reads and writes.
    """

    id: str
    provider: str
    display_name: str
    account_label: str | None
    plan: str | None
    model_keys: tuple[str, ...]
    windows: tuple[PassiveWindow, ...]
    unavailable_reason: UnavailableReason | None
    checked_at: str | None
    stale: bool
    tokens_7d: int
    cost_usd_7d: float | None
    cost_estimated: bool
    token_mix_7d: TokenMix | None = None

    def to_dict(self) -> dict[str, object]:
        """Serialize to the wire contract account shape."""
        out: dict[str, object] = {"id": self.id, "provider": self.provider, "display_name": self.display_name}
        for key in ("account_label", "plan", "unavailable_reason", "checked_at"):
            if (value := getattr(self, key)) is not None:
                out[key] = value
        return out | {
            "model_keys": list(self.model_keys),
            "windows": [window.to_dict() for window in self.windows],
            "stale": self.stale,
            "tokens_7d": self.tokens_7d,
            "cost_usd_7d": self.cost_usd_7d,
            "cost_estimated": self.cost_estimated,
            **opt_mix_dict(self.token_mix_7d),
        }


@dataclass(frozen=True, slots=True)
class ProviderUsageSnapshot:
    """Complete snapshot of provider limits and 7-day usage attribution.

    Optional additive rich analytics (``token_mix_7d``, ``cache_savings_usd_7d``, ``top_models_7d``,
    ``top_agents_7d``) reconcile on the same 7-day UTC window as ``accounts`` and ``daily_7d``.
    ``token_mix_7d`` sums all four processed token buckets (so its sum can exceed ``tokens_7d`` on
    Anthropic-style providers), ``cache_savings_usd_7d`` reports net USD savings after cache-write
    surcharges, and each rollup's ``daily_tokens_7d`` aligns 1:1 with ``daily_7d`` (1..7 active days).
    """

    checked_at: str
    partial: bool
    accounts: tuple[ProviderLimitAccount, ...]
    daily_7d: tuple[DailyAccountUsage, ...]
    unattributed_tokens_7d: int
    unattributed_cost_usd_7d: float | None
    token_mix_7d: TokenMix | None = None
    cache_savings_usd_7d: float | None = None
    top_models_7d: tuple[ModelUsage7d, ...] = ()
    top_agents_7d: tuple[AgentUsage7d, ...] = ()

    def to_dict(self, *, request_id: str | None = None) -> dict[str, object]:
        """Serialize to the locked ``version: 1`` wire contract."""
        head: dict[str, object] = {"version": 1, **({"request_id": request_id} if request_id is not None else {})}
        out: dict[str, object] = {
            **head,
            "checked_at": self.checked_at,
            "partial": self.partial,
            "accounts": [account.to_dict() for account in self.accounts],
            "daily_7d": [row.to_dict() for row in self.daily_7d],
            "unattributed_tokens_7d": self.unattributed_tokens_7d,
            "unattributed_cost_usd_7d": self.unattributed_cost_usd_7d,
            **opt_mix_dict(self.token_mix_7d),
        }
        if self.cache_savings_usd_7d is not None and self.cache_savings_usd_7d > 0:
            out["cache_savings_usd_7d"] = self.cache_savings_usd_7d
        if self.top_models_7d:
            out["top_models_7d"] = [model.to_dict() for model in self.top_models_7d]
        if self.top_agents_7d:
            out["top_agents_7d"] = [agent.to_dict() for agent in self.top_agents_7d]
        return out


type _CacheKey = tuple[Path, Path, str]
type _InFlight[K, T] = WeakKeyDictionary[asyncio.AbstractEventLoop, dict[K, asyncio.Task[T]]]

_CACHE: OrderedDict[_CacheKey, tuple[ProviderUsageSnapshot, float, bool]] = OrderedDict()
_LAST_GOOD: OrderedDict[tuple[tuple[Path, Path], str, str], ProbeResult] = OrderedDict()
_IN_FLIGHT: _InFlight[tuple[_CacheKey, bool], ProviderUsageSnapshot] = WeakKeyDictionary()
_USAGE_REPORT_CACHE: OrderedDict[_CacheKey, tuple[DailyUsageScan, float]] = OrderedDict()
_USAGE_REPORT_IN_FLIGHT: _InFlight[_CacheKey, DailyUsageScan] = WeakKeyDictionary()
_CACHE_EPOCH = [0]


def _monotonic() -> float:
    return time.monotonic()


def _clear_cache() -> None:
    """Clear cached snapshots, 7-day usage reports, and last-good probe readings (intended for tests)."""
    _CACHE_EPOCH[0] += 1
    _CACHE.clear()
    _LAST_GOOD.clear()
    _IN_FLIGHT.clear()
    _USAGE_REPORT_CACHE.clear()
    _USAGE_REPORT_IN_FLIGHT.clear()


def _passive_as_probe(spec: AccountSpec, *, fresh_only: bool = False) -> ProbeResult | None:
    if spec.probe_kind not in {"codex", "claude_code"}:
        return None
    if (passive := get_passive_windows(spec.probe_kind, spec.scope_key)) is None or (
        fresh_only and not passive.fresh_eligible
    ):
        return None
    return ProbeResult(
        windows=passive.windows,
        plan=passive.plan,
        account_label=passive.plan,
        observed_at=passive.observed_at,
        succeeded=True,
        passive=True,
    )


def _build_account(
    spec: AccountSpec,
    probe: ProbeResult,
    *,
    runtime_key: tuple[Path, Path],
    now: datetime,
    tokens_7d: int,
    cost_usd_7d: float | None,
    token_mix_7d: TokenMix | None = None,
    record_last_good: bool = True,
) -> ProviderLimitAccount:
    last_good_key = (runtime_key, spec.provider if spec.probe_kind == "claude_code" else spec.id, spec.scope_key)
    chosen: ProbeResult | None = None
    if probe.succeeded:
        if record_last_good:
            put_bounded(_LAST_GOOD, last_good_key, probe, max_entries=_MAX_LAST_GOOD_ENTRIES)
        chosen = probe
    elif probe.unavailable_reason in {"unsupported", "not_signed_in"}:
        if spec.probe_kind == "codex" and not spec.managed_credentials and probe.unavailable_reason == "not_signed_in":
            chosen = _passive_as_probe(spec)
        if chosen is None and record_last_good:
            _LAST_GOOD.pop(last_good_key, None)
    else:
        candidates = [c for c in (_LAST_GOOD.get(last_good_key), _passive_as_probe(spec)) if c is not None]
        if candidates:
            chosen = max(candidates, key=lambda item: item.observed_at or datetime.min.replace(tzinfo=UTC))
    return ProviderLimitAccount(
        id=spec.id,
        provider=spec.provider,
        display_name=spec.display_name,
        account_label=chosen.account_label if chosen else None,
        plan=chosen.plan if chosen else None,
        model_keys=spec.model_keys,
        windows=chosen.windows if chosen else (),
        unavailable_reason=None if chosen else (probe.unavailable_reason or "probe_failed"),
        checked_at=format_utc_iso((chosen.observed_at if chosen else None) or now),
        stale=not probe.succeeded and chosen is not None,
        tokens_7d=tokens_7d,
        cost_usd_7d=cost_usd_7d,
        cost_estimated=cost_usd_7d is not None,
        token_mix_7d=token_mix_7d,
    )


def _config_signature(config: Config) -> str:
    digest = hashlib.sha256()
    if config.ai_policy is not None:
        digest.update(f"ai_policy\x00{config.ai_policy.model_dump_json()}\n".encode())
    for name in sorted(config.models):
        digest.update(f"{name}\x00{config.models[name].model_dump_json()}\n".encode())
    return digest.hexdigest()


def _usage_sources_signature(config: Config) -> str:
    digest = hashlib.sha256()
    for section, entries in (("agents", config.agents), ("teams", config.teams)):
        for name in sorted(entries):
            digest.update(f"{section}\x00{name}\x00{entries[name].model_dump_json()}\n".encode())
    for name, model in sorted(config.models.items()):
        if model.pricing is not None:
            digest.update(
                f"pricing\x00{name}\x00{model.provider}\x00{model.id}\x00{model.pricing.model_dump_json()}\n".encode(),
            )
    return digest.hexdigest()


def _codex_login_matches(target: str, scope_key: str, manager: CredentialsManager) -> bool:
    if not codex_login_status(codex_home=target, credentials_manager=manager).signed_in:
        return False
    owner = codex_login_owner(codex_home=target, credentials_manager=manager)
    return normalize_codex_scope_key(target, owner) == scope_key


async def _probe_codex_account(
    account: AccountSpec,
    now: datetime,
    paths: RuntimePaths,
    *,
    force_refresh: bool,
) -> ProbeResult:
    target = account.target
    assert target is None or isinstance(target, str)
    if not account.managed_credentials:
        return await probe_codex(target, now)
    try:
        manager = get_runtime_credentials_manager(paths)
    except (OSError, ValueError):
        return ProbeResult(unavailable_reason="not_signed_in")
    current = format_utc_iso(now)
    if (
        not force_refresh
        and target is not None
        and (passive := _passive_as_probe(account, fresh_only=True)) is not None
        and passive.windows
        and passive.observed_at is not None
        and timedelta(0) <= now - passive.observed_at < CODEX_PASSIVE_FRESHNESS
        and all(w.resets_at is not None and w.resets_at > current for w in passive.windows)
    ):
        if await asyncio.to_thread(_codex_login_matches, target, account.scope_key, manager):
            return passive
        return ProbeResult(unavailable_reason="not_signed_in")
    result = await probe_codex(target, now, credentials_manager=manager, expected_scope=account.scope_key)
    if result.succeeded:
        record_codex_windows(
            account.scope_key,
            result.codex_windows or {},
            plan=result.plan,
            now=result.observed_at or now,
        )
    elif result.unavailable_reason == "not_signed_in":
        record_codex_windows(account.scope_key, {}, now=now)
    return result


async def _probe_account(
    account: AccountSpec,
    now: datetime,
    config: Config,
    paths: RuntimePaths,
    *,
    force_refresh: bool = False,
) -> ProbeResult:
    # Discovery binds each probe to its configured models; only official OpenRouter endpoints receive that probe kind.
    if account.probe_kind == "unsupported" or (
        config.ai_policy is not None
        and account.probe_kind in {"codex", "claude_code", "openrouter"}
        and not any(
            is_model_allowed(config.ai_policy, config.models, name, purpose="chat")
            and (account.probe_kind != "codex" or model_uses_probe_endpoint(config.models[name], CODEX_BASE_URL))
            for name in account.model_keys
        )
    ):
        return ProbeResult(unavailable_reason="unsupported")
    if account.probe_kind == "codex":
        return await _probe_codex_account(account, now, paths, force_refresh=force_refresh)
    if account.probe_kind == "claude_code":
        assert isinstance(account.target, ClaudeCodeTarget)
        return await probe_claude_code(account.target, now)
    if account.probe_kind == "openrouter":
        assert account.target is None or isinstance(account.target, str)
        return await probe_openrouter(account.target, now)
    return ProbeResult(plan="Pay-as-you-go", account_label="Pay-as-you-go", observed_at=now, succeeded=True)


def _get_cached_usage(usage_key: _CacheKey) -> DailyUsageScan | None:
    if (cached := _USAGE_REPORT_CACHE.get(usage_key)) is None:
        return None
    _USAGE_REPORT_CACHE.move_to_end(usage_key)
    return cached[0]


def _ensure_usage_refresh(
    config: Config,
    runtime_paths: RuntimePaths,
    usage_key: _CacheKey,
    since: float,
    epoch: int,
) -> asyncio.Task[DailyUsageScan]:
    async def _run() -> DailyUsageScan:
        try:
            usage_scan = await scan_provider_usage(config=config, runtime_paths=runtime_paths, since=since)
        except Exception as exc:
            logger.warning("provider_usage_7d_scan_failed", error_type=type(exc).__name__)
            raise
        if epoch == _CACHE_EPOCH[0]:
            put_bounded(_USAGE_REPORT_CACHE, usage_key, (usage_scan, _monotonic()), max_entries=_MAX_CACHE_ENTRIES)
            for key in [k for k, (snap, _, _) in _CACHE.items() if k[:2] == usage_key[:2] and snap.partial]:
                _CACHE.pop(key, None)
        return usage_scan

    return single_flight(_USAGE_REPORT_IN_FLIGHT, usage_key, _run)


async def _resolve_daily_usage(
    usage_key: _CacheKey,
    usage_task: asyncio.Task[DailyUsageScan] | None,
    fallback_usage: DailyUsageScan | None,
) -> DailyUsageScan | None:
    if (cached := _get_cached_usage(usage_key)) is not None:
        return cached
    if fallback_usage is not None or usage_task is None:
        return fallback_usage
    try:
        return await asyncio.wait_for(asyncio.shield(usage_task), timeout=_USAGE_REPORT_WAIT_SECONDS)
    except TimeoutError:
        return _get_cached_usage(usage_key)
    except Exception:
        return None


async def _compute_snapshot(
    config: Config,
    runtime_paths: RuntimePaths,
    cache_key: _CacheKey,
    force_refresh: bool,
    now: datetime | None,
    epoch: int,
) -> ProviderUsageSnapshot:
    started_at = _monotonic()
    current_utc = (datetime.now(UTC) if now is None else now).astimezone(UTC)
    # Include one extra UTC day before the 7-day window so sessions started the prior day with runs in range are read.
    since = datetime.combine(current_utc.date() - timedelta(days=7), dt_time(), UTC).timestamp()
    specs = await asyncio.to_thread(discover_accounts, config, runtime_paths)
    runtime_key = (cache_key[0], cache_key[1])
    usage_key: _CacheKey = (*runtime_key, _usage_sources_signature(config))
    cached_usage, cached_monotonic = _USAGE_REPORT_CACHE.get(usage_key, (None, None))
    usage_ttl = _REFRESH_COOLDOWN_SECONDS if force_refresh else USAGE_SCAN_TTL_SECONDS
    usage_task = (
        _ensure_usage_refresh(config, runtime_paths, usage_key, since, epoch)
        if cached_monotonic is None or (_monotonic() - cached_monotonic) >= usage_ttl
        else None
    )
    probe_results = await asyncio.gather(
        *(_probe_account(spec, current_utc, config, runtime_paths, force_refresh=force_refresh) for spec in specs),
    )
    usage_scan = await _resolve_daily_usage(usage_key, usage_task, cached_usage)
    attribution = (
        UsageAttribution() if usage_scan is None else attribute_7d_usage(specs, usage_scan, config, current_utc)
    )
    existing = _CACHE.get(cache_key)
    superseded = not force_refresh and existing is not None and not existing[2] and existing[1] >= started_at
    record_cache = epoch == _CACHE_EPOCH[0]
    if record_cache and superseded:
        return existing[0]
    accounts = tuple(
        _build_account(
            spec,
            probe,
            runtime_key=runtime_key,
            now=current_utc,
            tokens_7d=attribution.tokens_by_account.get(spec.id, 0),
            cost_usd_7d=attribution.cost_by_account.get(spec.id),
            token_mix_7d=attribution.mix_by_account.get(spec.id),
            record_last_good=record_cache,
        )
        for spec, probe in zip(specs, probe_results, strict=True)
    )
    # These rows reuse the v1 account shape but have no quota metadata or probe target.
    accounts += tuple(
        ProviderLimitAccount(
            id=account_id,
            provider=provider,
            display_name=provider,
            account_label=None,
            plan=None,
            model_keys=(),
            windows=(),
            unavailable_reason=None,
            checked_at=None,
            stale=False,
            tokens_7d=attribution.tokens_by_account[account_id],
            cost_usd_7d=(cost := attribution.cost_by_account[account_id]),
            cost_estimated=cost is not None,
            token_mix_7d=attribution.mix_by_account.get(account_id),
        )
        for account_id, provider in attribution.usage_only_providers.items()
    )
    snapshot = ProviderUsageSnapshot(
        checked_at=format_utc_iso(current_utc),
        partial=usage_scan is None,
        accounts=accounts,
        daily_7d=attribution.daily_7d,
        unattributed_tokens_7d=attribution.unattributed_tokens_7d,
        unattributed_cost_usd_7d=attribution.unattributed_cost_usd_7d,
        token_mix_7d=attribution.token_mix_7d,
        cache_savings_usd_7d=attribution.cache_savings_usd_7d,
        top_models_7d=attribution.top_models_7d,
        top_agents_7d=attribution.top_agents_7d,
    )
    if record_cache:
        served_passively = any(result.passive for result in probe_results)
        put_bounded(_CACHE, cache_key, (snapshot, _monotonic(), served_passively), max_entries=_MAX_CACHE_ENTRIES)
    return snapshot


def _shared_auth_stat(paths: RuntimePaths) -> tuple[bool, int, int]:
    home = shared_codex_home(paths.storage_root)
    try:
        stat = (home / "auth.json").stat()
    except FileNotFoundError:
        # An unlink must not reuse a host reading cached before the dashboard login was connected.
        with suppress(OSError):
            return False, home.stat().st_mtime_ns, 0
        return False, 0, 0
    except OSError:
        return True, 0, 0  # An unreadable dashboard login still shadows the host login.
    return True, stat.st_mtime_ns, stat.st_size


async def get_provider_usage_snapshot(
    *,
    config: Config,
    runtime_paths: RuntimePaths,
    force_refresh: bool = False,
    now: datetime | None = None,
) -> ProviderUsageSnapshot:
    """Return cached or freshly probed per-account limits and 7-day usage."""
    signature = f"{_config_signature(config)}:{_shared_auth_stat(runtime_paths)}"
    cache_key = (runtime_paths.config_path, runtime_paths.storage_root, signature)
    min_age = _REFRESH_COOLDOWN_SECONDS if force_refresh else _CACHE_TTL_SECONDS
    if (
        (cached := _CACHE.get(cache_key)) is not None
        and not (force_refresh and cached[2])
        and (_monotonic() - cached[1]) < min_age
    ):
        _CACHE.move_to_end(cache_key)
        return cached[0]
    epoch = _CACHE_EPOCH[0]
    task = single_flight(
        _IN_FLIGHT,
        (cache_key, force_refresh),
        lambda: _compute_snapshot(config, runtime_paths, cache_key, force_refresh, now, epoch),
    )
    return await asyncio.shield(task)


def _encoded_size(payload: Mapping[str, object]) -> int:
    return len(json.dumps(payload).encode("utf-8"))


def _fold_evicted_usage(payload: dict[str, object], account: object) -> None:
    if not isinstance(account, dict):
        return
    if isinstance(tokens := account.get("tokens_7d"), int) and tokens:
        base_tokens = payload.get("unattributed_tokens_7d")
        payload["unattributed_tokens_7d"] = (base_tokens if isinstance(base_tokens, int) else 0) + tokens
    if isinstance(cost := account.get("cost_usd_7d"), (int, float)):
        base_cost = payload.get("unattributed_cost_usd_7d")
        payload["unattributed_cost_usd_7d"] = round((base_cost if isinstance(base_cost, (int, float)) else 0) + cost, 4)


def fit_to_device_budget(payload: dict[str, object], max_bytes: int = 48_000) -> dict[str, object]:
    """Fit a serialized snapshot under ``max_bytes`` UTF-8 by shedding rich analytics, ``daily_7d``, then ``model_keys``.

    Stripping optional additive rich analytics (stage 1) leaves ``partial`` unchanged; ``partial`` flips to ``True``
    only once core payload fields (``daily_7d``, ``model_keys``, or ``accounts``) are dropped.
    Evicted accounts' seven-day totals are folded into Unattributed.
    """
    result = copy.deepcopy(payload)
    if _encoded_size(result) <= max_bytes:
        return result
    if strip_rich_analytics(result) and _encoded_size(result) <= max_bytes:
        return result
    result["daily_7d"] = []
    result["partial"] = True
    if _encoded_size(result) <= max_bytes:
        return result
    accounts = result.get("accounts")
    if isinstance(accounts, list):
        while _encoded_size(result) > max_bytes:
            longest = max(
                (
                    acct
                    for acct in accounts
                    if isinstance(acct, dict) and isinstance(acct.get("model_keys"), list) and acct["model_keys"]
                ),
                key=lambda acct: len(acct["model_keys"]),
                default=None,
            )
            if longest is None:
                break
            longest["model_keys"].pop()
        while _encoded_size(result) > max_bytes and accounts:
            _fold_evicted_usage(result, accounts.pop())
    return result
