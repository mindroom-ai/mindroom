"""Read one human's configured Codex connections without borrowing their login."""

from __future__ import annotations

import asyncio
from collections import OrderedDict
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from time import monotonic
from typing import TYPE_CHECKING
from weakref import WeakKeyDictionary

from mindroom.logging_config import get_logger
from mindroom.providers.openai.codex_auth import is_user_scoped_codex_model, user_codex_usage_scope
from mindroom.requester_identity import equivalent_requester_ids
from mindroom.usage.codex_quota import CodexQuota, read_codex_quota
from mindroom.usage.codex_spend import CodexSlotSpend
from mindroom.usage.provider_usage_scan import (
    USAGE_SCAN_TTL_SECONDS,
    CodexUsageScan,
    put_bounded,
    scan_codex_usage,
    single_flight,
)

if TYPE_CHECKING:
    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths

__all__ = ["CodexConnectionUsage", "CodexReport", "configured_codex_connections", "read_codex_connection_usage"]

logger = get_logger(__name__)
_WAIT_SECONDS = 2.5
_MAX_SCANS = 2

type _ScanKey = tuple[int, int, str, frozenset[str]]


@dataclass(slots=True)
class _CompletedScan:
    # Retain identities with the result so a reclaimed Python object ID cannot hit it.
    config: Config
    paths: RuntimePaths
    scan: CodexUsageScan
    expires_at: float
    undelivered: bool


_IN_FLIGHT: WeakKeyDictionary[asyncio.AbstractEventLoop, dict[_ScanKey, asyncio.Task[_CompletedScan | None]]] = (
    WeakKeyDictionary()
)
_CACHE: OrderedDict[_ScanKey, _CompletedScan] = OrderedDict()


@dataclass(frozen=True, slots=True)
class CodexConnectionUsage:
    """Reported usage is distinct from the current login's plan allowance."""

    connection: str | None
    spend: CodexSlotSpend
    quota: CodexQuota


@dataclass(frozen=True, slots=True)
class CodexReport:
    """Private, internal read; account labels still need viewer discovery checks."""

    as_of: str | None
    pending: bool
    accounts: tuple[CodexConnectionUsage, ...]
    incomplete: bool = False


def configured_codex_connections(config: Config) -> dict[str | None, list[str]]:
    """Group the configured personal Codex models without reading login or usage storage."""
    grouped: dict[str | None, list[str]] = {}
    for name, model in config.models.items():
        if is_user_scoped_codex_model(model):
            grouped.setdefault(model.codex_connection, []).append(model.display_name or name)
    return grouped


async def _resolve_scan(
    config: Config,
    paths: RuntimePaths,
    owner: str,
    scopes: tuple[str, ...],
    *,
    wait: bool,
) -> tuple[CodexUsageScan | None, bool]:
    loop = asyncio.get_running_loop()
    key = (id(config), id(paths), owner, frozenset(equivalent_requester_ids(owner, config, paths)))
    flights = _IN_FLIGHT.setdefault(loop, {})
    flight = flights.get(key)
    entry = _CACHE.get(key)
    if entry is not None and monotonic() >= entry.expires_at:
        entry = None
    if not wait and entry is not None and entry.undelivered and (flight is None or flight.done()):
        # Deliver the last validated snapshot to Chat once without rediscovery.
        # Subsequent reads and portal reads recheck admission before reusing spend.
        entry.undelivered = False
        return entry.scan, False
    if key not in flights and len(flights) >= _MAX_SCANS:
        return None, True

    async def run() -> _CompletedScan | None:
        cached = entry.scan if entry is not None else None
        try:
            scan = await scan_codex_usage(config, paths, owner, scopes, cached)
        except Exception as error:
            _CACHE.pop(key, None)
            logger.warning("codex_private_usage_scan_failed", error_type=type(error).__name__)
            return None
        expires = (
            entry.expires_at
            if entry is not None and scan.report is entry.scan.report
            else monotonic() + USAGE_SCAN_TTL_SECONDS
        )
        result = _CompletedScan(config, paths, scan, expires, undelivered=not wait)
        put_bounded(_CACHE, key, result, max_entries=16)
        return result

    task = single_flight(_IN_FLIGHT, key, run)
    if wait:
        result = await asyncio.shield(task)
    else:
        await asyncio.wait((task,), timeout=_WAIT_SECONDS)
        if not task.done():
            return None, True
        result = task.result()
    if result is None:
        return None, False
    if not wait:
        result.undelivered = False
    return result.scan, False


async def read_codex_connection_usage(
    config: Config,
    paths: RuntimePaths,
    user_id: str,
    *,
    portal: bool = False,
) -> CodexReport:
    """Scan all configured slots together, independently of the current login observations."""
    slots = configured_codex_connections(config)
    if not slots:
        return CodexReport(None, False, ())
    ordered_slots = slots if portal else sorted(slots, key=lambda slot: (slot is None, slot or ""))
    scopes = {user_codex_usage_scope(user_id, slot): slot for slot in ordered_slots}
    scanned, pending = await _resolve_scan(config, paths, user_id, tuple(scopes), wait=portal)
    report = scanned.report if scanned is not None else None

    def read_accounts() -> tuple[CodexConnectionUsage, ...]:
        now = datetime.now(UTC)
        accounts = []
        for scope, slot in scopes.items():
            quota = read_codex_quota(paths, user_id, slot, now, checkpoint=not portal)
            if pending:
                quota = replace(quota, history=())
            spend = report.rows.get(scope, CodexSlotSpend()) if report is not None else CodexSlotSpend()
            accounts.append(CodexConnectionUsage(slot, spend, quota))
        return tuple(accounts)

    return CodexReport(
        report.as_of if report is not None else None,
        pending,
        await asyncio.to_thread(read_accounts),
        report is None or report.incomplete,
    )
