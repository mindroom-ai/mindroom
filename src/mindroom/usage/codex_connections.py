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
    from collections.abc import Collection

    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths

__all__ = ["CodexConnectionUsage", "CodexReport", "CodexUsageReader", "configured_codex_connections"]

logger = get_logger(__name__)
_WAIT_SECONDS = 2.5
_MAX_SCANS = 2

type _ScanKey = tuple[int, int, str, frozenset[str]]


@dataclass(slots=True)
class _CompletedScan:
    # Retain identities with the result so a reclaimed Python object ID cannot hit it.
    config: Config
    paths: RuntimePaths
    scan: CodexUsageScan | None  # None is a completed failure, not pending work.
    expires_at: float
    undelivered: bool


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


class CodexUsageReader:
    """Own the private accounting work and results of one serving runtime."""

    def __init__(self) -> None:
        self._in_flight: WeakKeyDictionary[asyncio.AbstractEventLoop, dict[_ScanKey, asyncio.Task[_CompletedScan]]] = (
            WeakKeyDictionary()
        )
        self._cache: OrderedDict[_ScanKey, _CompletedScan] = OrderedDict()
        self._quota_reads: set[asyncio.Task[dict[str | None, CodexQuota]]] = set()
        self._closed = False

    async def close(self) -> None:
        """Fence new work, cancel scans, and join accepted quota reads before storage shuts down."""
        self._closed = True
        scans = tuple(self._in_flight.get(asyncio.get_running_loop(), {}).values())
        for task in scans:
            task.cancel()
        await asyncio.gather(*scans, *self._quota_reads, return_exceptions=True)
        self._cache.clear()

    def _quota_finished(self, task: asyncio.Task[dict[str | None, CodexQuota]]) -> None:
        self._quota_reads.discard(task)
        if not task.cancelled():
            task.exception()

    async def read_quotas(
        self,
        paths: RuntimePaths,
        user_id: str,
        slots: Collection[str | None],
        *,
        checkpoint: bool,
    ) -> dict[str | None, CodexQuota]:
        """Read the selected slots' observed quota without scanning sessions."""
        if self._closed or not slots:
            return {}

        def read_all() -> dict[str | None, CodexQuota]:
            now = datetime.now(UTC)
            return {slot: read_codex_quota(paths, user_id, slot, now, checkpoint=checkpoint) for slot in slots}

        # HTTP cancellation cannot stop to_thread. Status and reports register here so close can join their workers.
        task = asyncio.create_task(asyncio.to_thread(read_all))
        self._quota_reads.add(task)
        task.add_done_callback(self._quota_finished)
        return await asyncio.shield(task)

    async def _resolve_scan(
        self,
        config: Config,
        paths: RuntimePaths,
        owner: str,
        scopes: tuple[str, ...],
        *,
        wait: bool,
    ) -> tuple[CodexUsageScan | None, bool]:
        key = (id(config), id(paths), owner, frozenset(equivalent_requester_ids(owner, config, paths)))
        flights = self._in_flight.setdefault(asyncio.get_running_loop(), {})
        flight = flights.get(key)
        entry = self._cache.get(key)
        if entry is not None and monotonic() >= entry.expires_at:
            entry = None
        if not wait and entry is not None and entry.undelivered and (flight is None or flight.done()):
            # Deliver the completed snapshot or failure to Chat once without rediscovery.
            # Subsequent reads and portal reads recheck admission before reusing spend.
            entry.undelivered = False
            return entry.scan, False
        if flight is None and len(flights) >= _MAX_SCANS:
            return None, True

        async def run() -> _CompletedScan:
            # The portal has no as_of field: start a fresh read unless there is already a flight to join.
            cached = entry.scan if entry is not None and not wait else None
            try:
                scan = await scan_codex_usage(config, paths, owner, scopes, cached)
            except Exception as error:
                logger.warning("codex_private_usage_scan_failed", error_type=type(error).__name__)
                scan = None
            expires = monotonic() + USAGE_SCAN_TTL_SECONDS
            if entry is not None and cached is not None and scan is not None and scan.report is cached.report:
                expires = entry.expires_at
            result = _CompletedScan(config, paths, scan, expires, undelivered=not wait)
            put_bounded(self._cache, key, result, max_entries=16)
            return result

        task = single_flight(self._in_flight, key, run)
        if wait:
            result = await asyncio.shield(task)
        else:
            await asyncio.wait((task,), timeout=_WAIT_SECONDS)
            if not task.done():
                return None, True
            result = task.result()
            result.undelivered = False
        return result.scan, False

    async def read(
        self,
        config: Config,
        paths: RuntimePaths,
        user_id: str,
        *,
        portal: bool = False,
    ) -> CodexReport:
        """Scan all configured slots together, independently of the current login observations."""
        if self._closed:
            return CodexReport(None, True, ())
        slots = configured_codex_connections(config)
        if not slots:
            return CodexReport(None, False, ())
        ordered_slots = slots if portal else sorted(slots, key=lambda slot: (slot is None, slot or ""))
        scopes = {user_codex_usage_scope(user_id, slot): slot for slot in ordered_slots}
        scanned, pending = await self._resolve_scan(config, paths, user_id, tuple(scopes), wait=portal)
        quotas = await self.read_quotas(paths, user_id, scopes.values(), checkpoint=not portal)
        if not quotas:
            return CodexReport(None, True, ())
        report = scanned.report if scanned is not None else None
        accounts = []
        for scope, slot in scopes.items():
            quota = quotas[slot]
            if pending:
                quota = replace(quota, history=())
            spend = report.rows.get(scope, CodexSlotSpend()) if report is not None else CodexSlotSpend()
            accounts.append(CodexConnectionUsage(slot, spend, quota))
        return CodexReport(
            report.as_of if report is not None else None,
            pending,
            tuple(accounts),
            report is None or report.incomplete,
        )
