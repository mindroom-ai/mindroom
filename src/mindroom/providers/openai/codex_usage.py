"""Fetch Codex usage and enforce the backend's ordinary included-usage decision."""

from __future__ import annotations

import asyncio
import hashlib
import threading
import time
from collections import OrderedDict
from contextlib import suppress
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from itertools import count
from typing import TYPE_CHECKING, Any, Literal
from weakref import WeakKeyDictionary, WeakValueDictionary

import httpx

from mindroom.llm.errors import (
    CODEX_INCLUDED_USAGE_BLOCKED,
    AuthenticationFailed,
    CodexIncludedUsageExhausted,
    ProviderError,
)
from mindroom.usage.limit_store import (
    finite_float,
    format_codex_plan,
    mark_codex_passive_stale,
    normalize_codex_scope_key,
    parse_codex_usage_windows,
    record_codex_windows,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping
    from pathlib import Path

    from mindroom.llm.provider import AttemptDeadlineError

__all__ = [
    "AllowanceRefresh",
    "CodexUsageUnauthorized",
    "codex_allowance_scope_key",
    "fetch_codex_usage",
    "fetch_usage_json",
    "invalidate_allowance_observations",
    "invalidate_included_usage",
    "observe_codex_response_headers",
    "require_included_usage",
]

_CODEX_USAGE_URL = "https://chatgpt.com/backend-api/wham/usage"
_USAGE_TIMEOUT_SECONDS = 10.0
_ALLOWANCE_CACHE_TTL_SECONDS = 900.0
_SAFE_REUSE_PERCENT = 90.0
_MAX_ALLOWANCE_CACHE_ENTRIES = 64
_RESET_DRIFT_TOLERANCE_SECONDS = 60
_ORDINARY_ACTIVE_LIMITS = frozenset({"codex", "premium"})
_UNVERIFIED = "Could not verify Codex included usage. This attempt was not sent."
_SIGNED_OUT = (
    "Could not verify Codex included usage. Check or reconnect your Codex sign-in in Connections. "
    "This attempt was not sent."
)
# Documented personal and fixed-seat Business plans, not a guess based on duration or credit metadata.
_INCLUDED_PLANS = {"free", "go", "plus", "pro", "prolite", "promax", "team", "business", "self_serve_business_prolite"}


type _UsageResult = dict[str, Any] | Literal["not_signed_in", "probe_failed"]
type _UsageAttempt = _UsageResult | Literal["transient", "unauthorized"]
type _Slot = Literal["primary", "secondary"]
type _ProbeKey = tuple[str, str | None, str, int]
type _UsageDecision = (
    tuple[Literal["allowed", "unauthorized"], None, None] | tuple[Literal["blocked", "exhausted"], str, float | None]
)
type _ProbeResult = tuple[_UsageDecision, _AllowanceObservation | None]
_SLOTS: tuple[_Slot, ...] = ("primary", "secondary")


class CodexUsageUnauthorized(AuthenticationFailed):
    """Codex rejected the access token during the included-usage check, before dispatch."""


@dataclass(frozen=True, slots=True)
class _WindowSnapshot:
    window_minutes: int
    reset_at: int


@dataclass(frozen=True, slots=True)
class _CachedGrant:
    plan_type: str
    expires_at: float
    expires_wall_at: float
    windows: dict[_Slot, _WindowSnapshot]

    @property
    def earliest_reset_at(self) -> int:
        return min(w.reset_at for w in self.windows.values())


@dataclass(slots=True)
class _ScopeEntry:
    probe_key: _ProbeKey
    grant: _CachedGrant | None = None


@dataclass(slots=True)
class _InFlightProbe:
    task: asyncio.Task[_ProbeResult]
    waiters: int = 0


@dataclass(slots=True, weakref_slot=True)
class _AllowanceLineage:
    latest: int = 0
    recovered_through: int = 0
    retired: bool = False


@dataclass(frozen=True, slots=True)
class _AllowanceObservation:
    lineage: _AllowanceLineage
    generation: int

    def activate(self) -> None:
        # The caller holds _LOCK. A late join must not move the check ahead of newer observations.
        self.lineage.latest = max(self.lineage.latest, self.generation)

    def recovered(self) -> bool:
        with _LOCK:
            return self.lineage.retired or self.generation < self.lineage.recovered_through

    def publish(self, *, allowed: bool) -> None:
        # The caller holds _LOCK. Do not let a superseded check alter route ordering.
        if allowed and not self.lineage.retired and self.generation == self.lineage.latest:
            self.lineage.recovered_through = self.generation


_LOCK = threading.Lock()
_SCOPES: OrderedDict[str, _ScopeEntry] = OrderedDict()
_NEXT_GENERATION = count(1)
# In-flight checks and recoverable cooldowns own the lineage; no history is kept for inactive logins.
_ALLOWANCE_LINEAGES: WeakValueDictionary[tuple[str, str | None], _AllowanceLineage] = WeakValueDictionary()
_IN_FLIGHT: WeakKeyDictionary[asyncio.AbstractEventLoop, dict[_ProbeKey, _InFlightProbe]] = WeakKeyDictionary()


def _begin_allowance_observation(
    scope: str,
    account_id: str | None,
    *,
    active: bool = True,
) -> _AllowanceObservation:
    with _LOCK:
        lineage = _ALLOWANCE_LINEAGES.setdefault((scope, account_id), _AllowanceLineage())
        observation = _AllowanceObservation(lineage, next(_NEXT_GENERATION))
        if active:
            observation.activate()
        return observation


def invalidate_allowance_observations(home: Path) -> None:
    """Retire cooldowns and already-running checks when the managed login is replaced or removed."""
    prefix = normalize_codex_scope_key(home) + "\0"
    with _LOCK:
        for key, lineage in list(_ALLOWANCE_LINEAGES.items()):
            if key[0].startswith(prefix):
                lineage.retired = True
                _ALLOWANCE_LINEAGES.pop(key, None)


class AllowanceRefresh:
    """Track manual recovery intent for one in-flight Connections check, never for a cached result."""

    def __init__(self, can_recover: Callable[[], bool] | None) -> None:
        self._can_recover = can_recover
        self._observation: _AllowanceObservation | None = None
        self._approved = False

    def request(self, can_recover: Callable[[], bool]) -> None:
        """Register a current manual caller, even if the check has already started."""
        if can_recover():
            with _LOCK:
                self._can_recover = can_recover
                if self._observation is not None:
                    self._observation.activate()

    def start(self, scope: str, account_id: str | None) -> None:
        """Reserve the actual fetch order without letting an automatic-only check supersede a guard."""
        self._observation = _begin_allowance_observation(scope, account_id, active=self._can_recover is not None)

    def record_result(self, payload: object, account_id: str | None) -> None:
        """Record strict raw approval without closing the flight to manual callers."""
        self._approved = _included_usage_decision(payload, account_id)[0] == "allowed"

    def publish(self) -> None:
        """Close registration and publish recovery after the managed login has been rechecked."""
        # Publication runs in a worker; joining callers can register on the event loop until this point.
        with _LOCK:
            observation, self._observation = self._observation, None
            can_recover = self._can_recover
        if self._approved and observation is not None and can_recover is not None and can_recover():
            with _LOCK:
                observation.publish(allowed=True)


async def _read_usage(url: str, headers: dict[str, str], *, overall_timeout: float | None = None) -> _UsageAttempt:
    interrupted: _UsageAttempt = "transient"
    try:
        async with (
            asyncio.timeout(overall_timeout),
            httpx.AsyncClient(timeout=_USAGE_TIMEOUT_SECONDS, follow_redirects=False) as client,
            client.stream("GET", url, headers=headers) as response,
        ):
            # Keep refusals and backoff even if reading or closing the response is interrupted.
            if response.status_code == 401:
                interrupted = "unauthorized"
            elif response.status_code == 403:
                interrupted = "not_signed_in"
            elif (
                response.status_code not in {200, 500, 502, 503, 504}
                or "retry-after" in response.headers
                or "retry-after-ms" in response.headers
            ):
                interrupted = "probe_failed"
            if response.status_code != 200:
                return interrupted
            await response.aread()
    except (TimeoutError, httpx.TimeoutException, httpx.NetworkError):
        return interrupted
    except Exception:
        return "probe_failed"
    try:
        data = response.json()
    except ValueError:
        return "probe_failed"
    return data if isinstance(data, dict) else "probe_failed"


async def fetch_usage_json(url: str, headers: dict[str, str]) -> _UsageResult:
    """Read a provider's usage object once without following redirects or surfacing upstream errors."""
    result = await _read_usage(url, headers)
    if result == "unauthorized":
        return "not_signed_in"
    return "probe_failed" if result == "transient" else result


def _codex_headers(token: str, account_id: str | None) -> dict[str, str]:
    headers = {"Authorization": f"Bearer {token}", "Accept": "application/json"}
    if account_id:
        headers["ChatGPT-Account-Id"] = account_id
    return headers


async def fetch_codex_usage(token: str, account_id: str | None) -> _UsageResult:
    """Read official Codex usage for the supplied login, without borrowing any credentials."""
    return await fetch_usage_json(_CODEX_USAGE_URL, _codex_headers(token, account_id))


def _reset_at(windows: list[dict[str, Any]]) -> str | None:
    """Report a future provider timestamp only when it unambiguously applies to these windows."""
    reset = windows[0]["reset_at"]
    if any(w["reset_at"] != reset for w in windows):
        return None
    with suppress(OverflowError, OSError, ValueError):
        target = datetime.fromtimestamp(reset, UTC)
        if target > datetime.now(UTC):
            return target.strftime("%Y-%m-%dT%H:%M:%SZ")
    return None


def _usage_window(window: object) -> dict[str, Any] | None:
    if (
        not isinstance(window, dict)
        or any(
            type(window.get(field)) is not int
            for field in ("used_percent", "limit_window_seconds", "reset_after_seconds", "reset_at")
        )
        or window["used_percent"] < 0
        or window["limit_window_seconds"] <= 0
        or window["reset_after_seconds"] < 0
        or window["reset_at"] < 0
    ):
        return None
    return window


def _limit_decision(limit: object) -> tuple[bool, list[dict[str, Any]]] | None:
    """Read strict decision flags and require evidence of at least one allowance window."""
    if not isinstance(limit, dict):
        return None
    allowed, reached = limit.get("allowed"), limit.get("limit_reached")
    if not isinstance(allowed, bool) or not isinstance(reached, bool) or allowed == reached:
        return None
    windows = []
    for slot in _SLOTS:
        if (raw := limit.get(f"{slot}_window")) is None:
            continue
        if (window := _usage_window(raw)) is None:
            return None
        windows.append(window)
    if not windows:
        return None
    return allowed, windows


def _retry_after_seconds(windows: list[dict[str, Any]]) -> float | None:
    exhausted = [window for window in windows if window["used_percent"] >= 100] or windows
    now = time.time()
    delays = []
    for window in exhausted:
        if window["reset_after_seconds"] > 0:
            delay = finite_float(window["reset_after_seconds"])
        else:
            reset = finite_float(window["reset_at"])
            delay = max(0.0, reset - now) if reset is not None else None
        if delay is not None and delay > 0:
            delays.append(delay)
    return min(delays, default=None)


def _included_usage_decision(payload: object, account_id: str | None) -> _UsageDecision:
    # The official usage payload does not require an account echo; the login and account header bind the GET.
    if (
        not isinstance(payload, dict)
        or ((account := payload.get("account_id")) is not None and account != account_id)
        or not isinstance(plan := payload.get("plan_type"), str)
        or plan not in _INCLUDED_PLANS
    ):
        return "blocked", _UNVERIFIED, None
    spend = payload.get("spend_control")
    denial = payload.get("rate_limit_reached_type")
    if (
        (spend is not None and (not isinstance(spend, dict) or spend.get("reached") is not False))
        or denial not in (None, {"type": "rate_limit_reached"}, {"type": "rate_limit_reached", "details": "default"})
        or payload.get("rate_limit_upsell") is not None
    ):
        return "blocked", _UNVERIFIED, None
    primary = _limit_decision(payload.get("rate_limit"))
    additional = payload.get("additional_rate_limits")
    if primary is None or (additional is not None and not isinstance(additional, list)):
        return "blocked", _UNVERIFIED, None
    primary_allowed, primary_windows = primary
    denied = [] if primary_allowed else [_reset_at(primary_windows)]
    for item in additional or ():
        if (
            not isinstance(item, dict)
            or not isinstance(item.get("limit_name"), str)
            or not isinstance(item.get("metered_feature"), str)
            or (decision := _limit_decision(item.get("rate_limit"))) is None
        ):
            return "blocked", _UNVERIFIED, None
        if not decision[0]:
            denied.append(_reset_at(decision[1]))
    if denied:
        reset = denied[0]
        note = f" Reported reset: {reset}." if reset is not None and all(value == reset for value in denied) else ""
        retry_after_seconds = None if primary_allowed else _retry_after_seconds(primary_windows)
        return (
            "blocked" if primary_allowed else "exhausted",
            f"Codex included usage is exhausted. This attempt was not sent.{note}",
            retry_after_seconds,
        )
    return ("blocked", _UNVERIFIED, None) if denial is not None else ("allowed", None, None)


def codex_allowance_scope_key(codex_home: str | Path | None, owner: str | None) -> str | None:
    """Key verified allowance only for an explicit home and managed login owner."""
    if codex_home is not None and str(codex_home).strip() and owner is not None and (owner := owner.strip()):
        return normalize_codex_scope_key(codex_home, owner)
    return None


def invalidate_included_usage(scope_key: str | None) -> None:
    """Discard the grant and prevent earlier probes from reinstating it."""
    if scope_key:
        with _LOCK:
            _SCOPES.pop(scope_key, None)


def _clear_allowance_cache() -> None:
    with _LOCK:
        _SCOPES.clear()


def _grant_or_probe_key(
    scope_key: str,
    account_id: str | None,
    token: str,
    *,
    force_fresh: bool,
) -> int | _ProbeKey:
    token_digest = hashlib.sha256(token.encode("utf-8")).hexdigest()
    with _LOCK:
        if (
            not force_fresh
            and (entry := _SCOPES.get(scope_key)) is not None
            and entry.probe_key[1:3] == (account_id, token_digest)
        ):
            _SCOPES.move_to_end(scope_key)
            if (grant := entry.grant) is None:
                return entry.probe_key
            now = time.time()
            if time.monotonic() < grant.expires_at and now < min(grant.expires_wall_at, grant.earliest_reset_at):
                return entry.probe_key[3]
        key = (scope_key, account_id, token_digest, next(_NEXT_GENERATION))
        _SCOPES[scope_key] = _ScopeEntry(key)
        _SCOPES.move_to_end(scope_key)
        if len(_SCOPES) > _MAX_ALLOWANCE_CACHE_ENTRIES:
            _SCOPES.popitem(last=False)
        return key


def _publish_probe(
    payload: _UsageAttempt,
    key: _ProbeKey,
    observation: _AllowanceObservation,
    *,
    allowed: bool,
) -> None:
    scope, account_id, _, _ = key
    readings = {}
    windows: dict[_Slot, _WindowSnapshot] = {}
    now = int(time.time())
    observed_at = datetime.now(UTC)
    reusable = False
    plan_type = None
    if isinstance(payload, dict) and payload.get("account_id") in (None, account_id):
        readings = parse_codex_usage_windows(payload, now=observed_at)
        plan_type = payload.get("plan_type")
        reusable = allowed and payload.get("additional_rate_limits") in (None, [])
        if isinstance(limit := payload.get("rate_limit"), dict):
            for slot in _SLOTS:
                if (raw := limit.get(f"{slot}_window")) is None:
                    continue
                window = _usage_window(raw)
                if window is None or (seconds := finite_float(window["limit_window_seconds"])) is None:
                    reusable = False
                    continue
                used, duration, reset = window["used_percent"], round(seconds / 60), window["reset_at"]
                reusable &= used < _SAFE_REUSE_PERCENT and window["reset_after_seconds"] > 0 and reset > now
                windows[slot] = _WindowSnapshot(duration, reset)
    with _LOCK:
        # Grant invalidation or eviction must not discard verified evidence for route priority.
        observation.publish(allowed=allowed)
        if (entry := _SCOPES.get(scope)) is None or entry.probe_key != key:
            return
        if readings:
            record_codex_windows(scope, readings, plan=format_codex_plan(plan_type), now=observed_at)
        elif payload in ("not_signed_in", "unauthorized"):
            mark_codex_passive_stale(scope)
        if not reusable or not windows:
            _SCOPES.pop(scope)
            return
        assert isinstance(plan_type, str)  # Strict admission accepted this plan.
        entry.grant = _CachedGrant(
            plan_type,
            time.monotonic() + _ALLOWANCE_CACHE_TTL_SECONDS,
            time.time() + _ALLOWANCE_CACHE_TTL_SECONDS,
            windows,
        )
        _SCOPES.move_to_end(scope)


async def _probe_allowance(token: str, account_id: str | None, key: _ProbeKey | None) -> _ProbeResult:
    observation = _begin_allowance_observation(key[0], account_id) if key is not None else None
    headers = _codex_headers(token, account_id)
    payload = await _read_usage(_CODEX_USAGE_URL, headers, overall_timeout=_USAGE_TIMEOUT_SECONDS)
    if payload == "transient":
        payload = await _read_usage(_CODEX_USAGE_URL, headers, overall_timeout=_USAGE_TIMEOUT_SECONDS)
    if payload == "unauthorized":
        decision = ("unauthorized", None, None)
    elif payload == "not_signed_in":
        decision = ("blocked", _SIGNED_OUT, None)
    else:
        decision = _included_usage_decision(payload, account_id)
    if key is not None and observation is not None:
        _publish_probe(payload, key, observation, allowed=decision[0] == "allowed")
    return decision, observation


async def _shared_probe(token: str, key: _ProbeKey) -> _ProbeResult:
    loop = asyncio.get_running_loop()
    with _LOCK:
        inflight = _IN_FLIGHT.setdefault(loop, {})
    if (probe := inflight.get(key)) is None or probe.task.done():
        probe = inflight[key] = _InFlightProbe(loop.create_task(_probe_allowance(token, key[1], key)))

        def done(task: asyncio.Task[_ProbeResult]) -> None:
            if inflight.get(key) is probe:
                inflight.pop(key, None)
            if not task.cancelled():
                task.exception()

        probe.task.add_done_callback(done)
    probe.waiters += 1
    try:
        return await asyncio.shield(probe.task)
    finally:
        probe.waiters -= 1
        if probe.waiters == 0 and not probe.task.done():
            if inflight.get(key) is probe:
                inflight.pop(key, None)
            probe.task.cancel()


async def require_included_usage(
    token: str,
    account_id: str | None,
    *,
    provider: str,
    deadline_error: AttemptDeadlineError | None,
    scope_key: str | None = None,
    force_fresh: bool = False,
) -> int:
    """Verify allowance for this exact login, reusing only a still-safe verified grant."""
    key = None
    if scope_key:
        admission = _grant_or_probe_key(scope_key, account_id, token, force_fresh=force_fresh)
        if isinstance(admission, int):
            return admission
        key = admission
    if deadline_error is not None:
        deadline_error.error = ProviderError(_UNVERIFIED, provider=provider, code=CODEX_INCLUDED_USAGE_BLOCKED)
    try:
        decision, observation = await (
            _probe_allowance(token, account_id, None) if key is None else _shared_probe(token, key)
        )
    except asyncio.CancelledError:
        deadline_error = None  # Leave the slot armed for the deadline owner without swallowing cancellation.
        raise
    finally:
        if deadline_error is not None:
            deadline_error.error = None
    if decision[0] == "unauthorized":
        raise CodexUsageUnauthorized(_SIGNED_OUT, provider=provider, status_code=401)
    if decision[0] == "exhausted":
        raise CodexIncludedUsageExhausted(
            decision[1],
            provider=provider,
            retry_after_seconds=decision[2],
            allowance_recovered=observation.recovered if observation is not None else None,
        )
    if decision[0] == "blocked":
        raise ProviderError(decision[1], provider=provider, code=CODEX_INCLUDED_USAGE_BLOCKED)
    return key[3] if key is not None else 0


def _header_windows(headers: Mapping[str, object], now: int) -> dict[_Slot, _WindowSnapshot]:
    windows: dict[_Slot, _WindowSnapshot] = {}
    for slot in _SLOTS:
        prefix = f"x-codex-{slot}-"
        used_key, mins_key = prefix + "used-percent", prefix + "window-minutes"
        used, mins = finite_float(headers.get(used_key)), finite_float(headers.get(mins_key))
        reset = finite_float(headers.get(prefix + "reset-at"))
        after = finite_float(headers.get(prefix + "reset-after-seconds"))
        if (reset is not None and reset < 0) or (after is not None and after < 0):
            return {}
        if mins_key in headers and (mins is None or mins <= 0):
            if used_key in headers and used != 0:
                return {}
            continue
        if used_key not in headers:
            continue
        if used is None or not 0 <= used < _SAFE_REUSE_PERCENT or mins is None or not mins.is_integer():
            return {}
        if reset is None or reset <= 0:
            reset = now + after if after is not None and after > 0 else 0
        if int(reset) <= now:
            return {}
        windows[slot] = _WindowSnapshot(int(mins), int(reset))
    return windows


def observe_codex_response_headers(scope_key: str | None, headers: Mapping[str, object], *, generation: int) -> None:
    """Use response headers to refine or discard an existing grant, never to authorize a send."""
    if not scope_key:
        return
    lowered = {k.lower(): v for k, v in headers.items() if isinstance(k, str)}
    limit_names = (
        str(lowered.get(k) or "").strip().lower().replace("_", "-")
        for k in ("x-codex-active-limit", "x-codex-limit-name")
    )
    with _LOCK:
        entry = _SCOPES.get(scope_key)
        if entry is None or entry.probe_key[3] != generation or (grant := entry.grant) is None:
            return
        if (
            str(lowered.get("x-codex-rate-limit-reached-type") or "").strip()
            or any(name and name not in _ORDINARY_ACTIVE_LIMITS for name in limit_names)
            or ("x-codex-plan-type" in lowered and str(lowered["x-codex-plan-type"]).strip().lower() != grant.plan_type)
            or any(
                k.startswith("x-")
                and k.endswith(("-primary-used-percent", "-secondary-used-percent", "-limit-name"))
                and k not in {"x-codex-primary-used-percent", "x-codex-secondary-used-percent", "x-codex-limit-name"}
                for k in lowered
            )
        ):
            _SCOPES.pop(scope_key)
        elif any(k.startswith(("x-codex-primary-", "x-codex-secondary-")) for k in lowered):
            now = int(time.time())
            windows = _header_windows(lowered, now)
            if (
                now >= grant.earliest_reset_at
                or windows.keys() != grant.windows.keys()
                or any(
                    w.window_minutes != grant.windows[slot].window_minutes
                    or abs(w.reset_at - grant.windows[slot].reset_at) > _RESET_DRIFT_TOLERANCE_SECONDS
                    for slot, w in windows.items()
                )
            ):
                _SCOPES.pop(scope_key)
            else:
                updated = {
                    slot: replace(w, reset_at=min(w.reset_at, grant.windows[slot].reset_at))
                    for slot, w in windows.items()
                }
                entry.grant = replace(grant, windows=updated)
