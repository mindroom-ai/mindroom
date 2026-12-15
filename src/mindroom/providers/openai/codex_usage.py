"""Fetch Codex usage and enforce the backend's ordinary included-usage decision."""

from __future__ import annotations

import asyncio
from contextlib import suppress
from datetime import UTC, datetime
from typing import Any, Literal

import httpx

from mindroom.llm.errors import CODEX_INCLUDED_USAGE_BLOCKED, ProviderError

__all__ = ["fetch_codex_usage", "fetch_usage_json", "require_included_usage"]

_CODEX_USAGE_URL = "https://chatgpt.com/backend-api/wham/usage"
_USAGE_TIMEOUT_SECONDS = 10.0
_UNVERIFIED = "Could not verify Codex included usage. This attempt was not sent."
# Documented personal and fixed-seat Business plans, not a guess based on duration or credit metadata.
_INCLUDED_PLANS = {"free", "go", "plus", "pro", "prolite", "promax", "team", "business", "self_serve_business_prolite"}


type _UsageResult = dict[str, Any] | Literal["not_signed_in", "probe_failed"]


async def fetch_usage_json(url: str, headers: dict[str, str]) -> _UsageResult:
    """Read a provider's usage object without following redirects or surfacing upstream errors."""
    try:
        async with httpx.AsyncClient(timeout=_USAGE_TIMEOUT_SECONDS, follow_redirects=False) as client:
            response = await client.get(url, headers=headers)
    except Exception:
        return "probe_failed"
    if response.status_code in {401, 403}:
        return "not_signed_in"
    if response.status_code != 200:
        return "probe_failed"
    try:
        data = response.json()
    except ValueError:
        return "probe_failed"
    return data if isinstance(data, dict) else "probe_failed"


async def fetch_codex_usage(token: str, account_id: str | None) -> _UsageResult:
    """Read official Codex usage for the supplied login, without borrowing any credentials."""
    headers = {"Authorization": f"Bearer {token}", "Accept": "application/json"}
    if account_id:
        headers["ChatGPT-Account-Id"] = account_id
    return await fetch_usage_json(_CODEX_USAGE_URL, headers)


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
        ):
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


async def require_included_usage(token: str, account_id: str | None, *, provider: str) -> None:
    """Check this send's login once; never authorize based on credits or retry a failed usage check."""
    payload = None
    with suppress(TimeoutError):
        async with asyncio.timeout(_USAGE_TIMEOUT_SECONDS):
            payload = await fetch_codex_usage(token, account_id)
    message = (
        "Could not verify Codex included usage. Check or reconnect your Codex sign-in in Connections. "
        "This attempt was not sent."
        if payload == "not_signed_in"
        else _included_usage_block(payload, account_id)
    )
    if message is not None:
        raise ProviderError(message, provider=provider, code=CODEX_INCLUDED_USAGE_BLOCKED)
