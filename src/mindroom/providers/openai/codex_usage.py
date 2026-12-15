"""Fetch Codex usage and enforce the backend's ordinary included-usage decision."""

from __future__ import annotations

import asyncio
from contextlib import suppress
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any, Literal

import httpx

from mindroom.llm.errors import CODEX_INCLUDED_USAGE_BLOCKED, CodexIncludedUsageExhausted, ProviderError

if TYPE_CHECKING:
    from mindroom.llm.provider import AttemptDeadlineError

__all__ = ["fetch_codex_usage", "fetch_usage_json", "require_included_usage"]

_CODEX_USAGE_URL = "https://chatgpt.com/backend-api/wham/usage"
_USAGE_TIMEOUT_SECONDS = 10.0
_UNVERIFIED = "Could not verify Codex included usage. This attempt was not sent."
# Documented personal and fixed-seat Business plans, not a guess based on duration or credit metadata.
_INCLUDED_PLANS = {"free", "go", "plus", "pro", "prolite", "promax", "team", "business", "self_serve_business_prolite"}


type _UsageResult = dict[str, Any] | Literal["not_signed_in", "probe_failed"]
type _UsageAttempt = _UsageResult | Literal["transient"]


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


def _limit_decision(limit: object) -> tuple[bool, str | None] | None:
    """Read strict decision flags and require evidence of at least one allowance window."""
    if not isinstance(limit, dict):
        return None
    allowed, reached = limit.get("allowed"), limit.get("limit_reached")
    if not isinstance(allowed, bool) or not isinstance(reached, bool) or allowed == reached:
        return None
    windows = []
    for key in ("primary_window", "secondary_window"):
        window = limit.get(key)
        if window is None:
            continue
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
        windows.append(window)
    if not windows:
        return None
    return (True, None) if allowed else (False, _reset_at(windows))


def _included_usage_block(payload: object, account_id: str | None) -> tuple[str | None, bool]:
    # The official usage payload does not require an account echo; the login and account header bind the GET.
    if (
        not isinstance(payload, dict)
        or ((account := payload.get("account_id")) is not None and account != account_id)
        or not isinstance(plan := payload.get("plan_type"), str)
        or plan not in _INCLUDED_PLANS
    ):
        return _UNVERIFIED, False
    spend = payload.get("spend_control")
    denial_type = payload.get("rate_limit_reached_type")
    if (
        (
            spend is not None
            and (not isinstance(spend, dict) or spend.keys() != {"reached"} or spend["reached"] is not False)
        )
        or (denial_type is not None and denial_type != {"type": "rate_limit_reached"})
        or payload.get("rate_limit_upsell") is not None
    ):
        return _UNVERIFIED, False
    primary = _limit_decision(payload.get("rate_limit"))
    additional = payload.get("additional_rate_limits")
    if primary is None or (
        additional is not None
        and (
            not isinstance(additional, list)
            or any(
                not isinstance(item, dict)
                or not isinstance(item.get("limit_name"), str)
                or not isinstance(item.get("metered_feature"), str)
                for item in additional
            )
        )
    ):
        return _UNVERIFIED, False
    denied = [] if primary[0] else [primary[1]]
    for item in additional or ():
        if (decision := _limit_decision(item.get("rate_limit"))) is None:
            return _UNVERIFIED, False
        if not decision[0]:
            denied.append(decision[1])
    if denied:
        reset = denied[0]
        note = f" Reported reset: {reset}." if reset is not None and all(value == reset for value in denied) else ""
        return f"Codex included usage is exhausted. This attempt was not sent.{note}", not primary[0]
    return (_UNVERIFIED if denial_type is not None else None), False


async def require_included_usage(
    token: str,
    account_id: str | None,
    *,
    provider: str,
    deadline_error: AttemptDeadlineError | None,
) -> None:
    """Require fresh allowance for this send, retrying only a transient read failure once."""
    headers = _codex_headers(token, account_id)
    if deadline_error is not None:
        deadline_error.error = ProviderError(_UNVERIFIED, provider=provider, code=CODEX_INCLUDED_USAGE_BLOCKED)
    try:
        payload = await _read_usage(_CODEX_USAGE_URL, headers, overall_timeout=_USAGE_TIMEOUT_SECONDS)
        if payload == "transient":
            payload = await _read_usage(_CODEX_USAGE_URL, headers, overall_timeout=_USAGE_TIMEOUT_SECONDS)
    except asyncio.CancelledError:
        deadline_error = None  # Leave the slot armed for the deadline owner without swallowing cancellation.
        raise
    finally:
        if deadline_error is not None:
            deadline_error.error = None
    if payload == "not_signed_in":
        msg = (
            "Could not verify Codex included usage. Check or reconnect your Codex sign-in in Connections. "
            "This attempt was not sent."
        )
        raise ProviderError(msg, provider=provider, code=CODEX_INCLUDED_USAGE_BLOCKED)
    message, verified_primary_exhaustion = _included_usage_block(payload, account_id)
    if message is not None:
        if verified_primary_exhaustion:
            raise CodexIncludedUsageExhausted(message, provider=provider)
        raise ProviderError(message, provider=provider, code=CODEX_INCLUDED_USAGE_BLOCKED)
