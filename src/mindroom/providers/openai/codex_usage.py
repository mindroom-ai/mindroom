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
from weakref import WeakKeyDictionary

import httpx

from mindroom.llm.errors import CODEX_INCLUDED_USAGE_BLOCKED, ProviderError
from mindroom.usage.limit_store import (
    build_window,
    codex_window_metadata,
    finite_float,
    format_codex_plan,
    normalize_codex_scope_key,
    parse_reset_timestamp,
    record_codex_windows,
)

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

    from mindroom.llm.provider import AttemptDeadlineError

__all__ = [
    "codex_allowance_scope_key",
    "fetch_codex_usage",
    "fetch_usage_json",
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
_UNVERIFIED = "Could not verify Codex included usage. This attempt was not sent."
# Documented personal and fixed-seat Business plans, not a guess based on duration or credit metadata.
_INCLUDED_PLANS = {"free", "go", "plus", "pro", "prolite", "promax", "team", "business", "self_serve_business_prolite"}


type _UsageResult = dict[str, Any] | Literal["not_signed_in", "probe_failed"]
type _UsageAttempt = _UsageResult | Literal["transient"]
type _Slot = Literal["primary", "secondary"]
type _ProbeKey = tuple[str, str | None, str, int]
_SLOTS: tuple[_Slot, ...] = ("primary", "secondary")


@dataclass(frozen=True, slots=True)
class _WindowSnapshot:
    window_minutes: int
    used_percent: float
    reset_at: int


@dataclass(frozen=True, slots=True)
class _CachedGrant:
    account_id: str | None
    token_digest: str
    plan_type: str
    expires_at: float
    earliest_reset_at: int
    windows: dict[_Slot, _WindowSnapshot]
    generation: int


@dataclass(frozen=True, slots=True)
class _ProbeOutcome:
    error_message: str | None
    generation: int


@dataclass(slots=True)
class _InFlightProbe:
    task: asyncio.Task[_ProbeOutcome]
    waiters: int = 0


_LOCK = threading.Lock()
_ALLOWANCE_CACHE: OrderedDict[str, _CachedGrant] = OrderedDict()
_GENERATIONS: OrderedDict[str, _ProbeKey] = OrderedDict()
_NEXT_GENERATION = count(1)
_IN_FLIGHT: WeakKeyDictionary[asyncio.AbstractEventLoop, dict[_ProbeKey, _InFlightProbe]] = WeakKeyDictionary()


async def _read_usage(url: str, headers: dict[str, str], *, overall_timeout: float | None = None) -> _UsageAttempt:
    interrupted: _UsageAttempt = "transient"
    try:
        async with (
            asyncio.timeout(overall_timeout),
            httpx.AsyncClient(timeout=_USAGE_TIMEOUT_SECONDS, follow_redirects=False) as client,
            client.stream("GET", url, headers=headers) as response,
        ):
            # Keep refusals and backoff even if reading or closing the response is interrupted.
            if response.status_code in {401, 403}:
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
    ):
        return None
    return window


def _limit_decision(limit: object) -> tuple[bool, str | None] | None:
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
    return (True, None) if allowed else (False, _reset_at(windows))


def _included_usage_block(payload: object, account_id: str | None) -> str | None:
    if (
        not isinstance(payload, dict)
        or ((account := payload.get("account_id")) is not None and account != account_id)
        or not isinstance(plan := payload.get("plan_type"), str)
        or plan not in _INCLUDED_PLANS
    ):
        return _UNVERIFIED
    additional = payload.get("additional_rate_limits")
    if additional is not None and (
        not isinstance(additional, list)
        or any(
            not isinstance(item, dict)
            or not isinstance(item.get("limit_name"), str)
            or not isinstance(item.get("metered_feature"), str)
            for item in additional
        )
    ):
        return _UNVERIFIED
    denied = []
    for limit in (payload.get("rate_limit"), *(item.get("rate_limit") for item in additional or ())):
        if (decision := _limit_decision(limit)) is None:
            return _UNVERIFIED
        if not decision[0]:
            denied.append(decision[1])
    if denied:
        reset = denied[0]
        note = f" Reported reset: {reset}." if reset is not None and all(value == reset for value in denied) else ""
        return f"Codex included usage is exhausted. This attempt was not sent.{note}"
    spend = payload.get("spend_control")
    if (
        payload.get("rate_limit_reached_type") is not None
        or payload.get("rate_limit_upsell") is not None
        or (spend is not None and (not isinstance(spend, dict) or spend.get("reached") is not False))
    ):
        return _UNVERIFIED
    return None


def codex_allowance_scope_key(codex_home: str | Path | None, owner: str | None) -> str | None:
    """Key verified allowance only for an explicit home and managed login owner."""
    if codex_home is not None and str(codex_home).strip() and owner is not None and (owner := owner.strip()):
        return normalize_codex_scope_key(codex_home, owner)
    return None


def _evict(scope_key: str) -> None:
    _ALLOWANCE_CACHE.pop(scope_key, None)
    _GENERATIONS.pop(scope_key, None)


def invalidate_included_usage(scope_key: str | None) -> None:
    """Discard the grant and prevent earlier probes from reinstating it."""
    if scope_key:
        with _LOCK:
            _evict(scope_key)


def _clear_allowance_cache() -> None:
    with _LOCK:
        _ALLOWANCE_CACHE.clear()
        _GENERATIONS.clear()


def _grant_or_probe_key(
    scope_key: str,
    account_id: str | None,
    token: str,
    *,
    force_fresh: bool,
) -> _CachedGrant | _ProbeKey:
    token_digest = hashlib.sha256(token.encode("utf-8")).hexdigest()
    with _LOCK:
        if (grant := _ALLOWANCE_CACHE.get(scope_key)) is not None:
            if (
                not force_fresh
                and grant.account_id == account_id
                and grant.token_digest == token_digest
                and time.monotonic() < grant.expires_at
                and int(time.time()) < grant.earliest_reset_at
                and all(w.used_percent < _SAFE_REUSE_PERCENT for w in grant.windows.values())
            ):
                _ALLOWANCE_CACHE.move_to_end(scope_key)
                _GENERATIONS.move_to_end(scope_key)
                return grant
            _evict(scope_key)
        key = _GENERATIONS.get(scope_key)
        if key is None or key[1:3] != (account_id, token_digest):
            key = (scope_key, account_id, token_digest, next(_NEXT_GENERATION))
            _GENERATIONS[scope_key] = key
        _GENERATIONS.move_to_end(scope_key)
        # Allow room for cold probes in addition to the cached grants. Evicted probes cannot publish.
        if len(_GENERATIONS) > 2 * _MAX_ALLOWANCE_CACHE_ENTRIES:
            evicted, _ = _GENERATIONS.popitem(last=False)
            _ALLOWANCE_CACHE.pop(evicted, None)
        return key


def _publish_probe(payload: _UsageAttempt, key: _ProbeKey, *, allowed: bool) -> None:
    scope, account_id, digest, generation = key
    readings = []
    windows: dict[_Slot, _WindowSnapshot] = {}
    now = int(time.time())
    reusable = False
    plan_type = None
    if isinstance(payload, dict) and payload.get("account_id") in (None, account_id):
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
                wid, kind, label = codex_window_metadata(slot, duration)
                readings.append(build_window(wid, kind, label, used, duration, parse_reset_timestamp(reset)))
                reusable &= used < _SAFE_REUSE_PERCENT and window["reset_after_seconds"] > 0 and reset > now
                windows[slot] = _WindowSnapshot(duration, used, reset)
    with _LOCK:
        if _GENERATIONS.get(scope) != key:
            return
        if readings:
            record_codex_windows(scope, readings, plan=format_codex_plan(plan_type))
        if not reusable or not windows:
            _evict(scope)
            return
        assert isinstance(plan_type, str)  # Strict admission accepted this plan.
        _ALLOWANCE_CACHE[scope] = _CachedGrant(
            account_id,
            digest,
            plan_type.strip().lower(),
            time.monotonic() + _ALLOWANCE_CACHE_TTL_SECONDS,
            min(w.reset_at for w in windows.values()),
            windows,
            generation,
        )
        _ALLOWANCE_CACHE.move_to_end(scope)
        if len(_ALLOWANCE_CACHE) > _MAX_ALLOWANCE_CACHE_ENTRIES:
            evicted, _ = _ALLOWANCE_CACHE.popitem(last=False)
            _GENERATIONS.pop(evicted, None)


async def _probe_allowance(token: str, account_id: str | None, key: _ProbeKey | None) -> _ProbeOutcome:
    headers = _codex_headers(token, account_id)
    payload = await _read_usage(_CODEX_USAGE_URL, headers, overall_timeout=_USAGE_TIMEOUT_SECONDS)
    if payload == "transient":
        payload = await _read_usage(_CODEX_USAGE_URL, headers, overall_timeout=_USAGE_TIMEOUT_SECONDS)
    message = (
        "Could not verify Codex included usage. Check or reconnect your Codex sign-in in Connections. "
        "This attempt was not sent."
        if payload == "not_signed_in"
        else _included_usage_block(payload, account_id)
    )
    if key is not None:
        _publish_probe(payload, key, allowed=message is None)
    return _ProbeOutcome(message, key[3] if key is not None else 0)


async def _shared_probe(token: str, key: _ProbeKey) -> _ProbeOutcome:
    loop = asyncio.get_running_loop()
    with _LOCK:
        inflight = _IN_FLIGHT.setdefault(loop, {})
    if (probe := inflight.get(key)) is None or probe.task.done():
        probe = inflight[key] = _InFlightProbe(loop.create_task(_probe_allowance(token, key[1], key)))

        def done(task: asyncio.Task[_ProbeOutcome]) -> None:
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
        if force_fresh:
            invalidate_included_usage(scope_key)
        admission = _grant_or_probe_key(scope_key, account_id, token, force_fresh=force_fresh)
        if isinstance(admission, _CachedGrant):
            return admission.generation
        key = admission
    if deadline_error is not None:
        deadline_error.error = ProviderError(_UNVERIFIED, provider=provider, code=CODEX_INCLUDED_USAGE_BLOCKED)
    try:
        outcome = await (_probe_allowance(token, account_id, None) if key is None else _shared_probe(token, key))
    except asyncio.CancelledError:
        deadline_error = None  # Leave the slot armed for the deadline owner without swallowing cancellation.
        raise
    finally:
        if deadline_error is not None:
            deadline_error.error = None
    if outcome.error_message is not None:
        raise ProviderError(outcome.error_message, provider=provider, code=CODEX_INCLUDED_USAGE_BLOCKED)
    return outcome.generation


def _header_windows(headers: Mapping[str, object], now: int) -> dict[_Slot, _WindowSnapshot]:
    windows: dict[_Slot, _WindowSnapshot] = {}
    for slot in _SLOTS:
        prefix = f"x-codex-{slot}-"
        used_key, mins_key = prefix + "used-percent", prefix + "window-minutes"
        used, mins = finite_float(headers.get(used_key)), finite_float(headers.get(mins_key))
        if mins_key in headers and (mins is None or mins <= 0):
            if used_key in headers and used != 0:
                return {}
            continue
        if used_key not in headers:
            continue
        if used is None or not 0 <= used < _SAFE_REUSE_PERCENT or mins is None or not mins.is_integer():
            return {}
        reset = finite_float(headers.get(prefix + "reset-at"))
        if reset is None or reset <= 0:
            after = finite_float(headers.get(prefix + "reset-after-seconds"))
            reset = now + after if after is not None and after > 0 else 0
        if int(reset) <= now:
            return {}
        windows[slot] = _WindowSnapshot(int(mins), used, int(reset))
    return windows


def observe_codex_response_headers(scope_key: str | None, headers: Mapping[str, object], *, generation: int) -> None:
    """Use response headers to refine or discard an existing grant, never to authorize a send."""
    if not scope_key:
        return
    lowered = {k.lower(): v for k, v in headers.items()}
    with _LOCK:
        if (grant := _ALLOWANCE_CACHE.get(scope_key)) is None or grant.generation != generation:
            return
        if (
            str(lowered.get("x-codex-rate-limit-reached-type") or "").strip()
            or ("x-codex-plan-type" in lowered and str(lowered["x-codex-plan-type"]).strip().lower() != grant.plan_type)
            or any(
                k.startswith("x-")
                and k.endswith(("-primary-used-percent", "-secondary-used-percent", "-limit-name"))
                and k not in {"x-codex-primary-used-percent", "x-codex-secondary-used-percent"}
                for k in lowered
            )
        ):
            _evict(scope_key)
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
                _evict(scope_key)
            else:
                _ALLOWANCE_CACHE[scope_key] = replace(
                    grant,
                    windows=windows,
                    earliest_reset_at=min(w.reset_at for w in windows.values()),
                )
