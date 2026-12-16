"""Isolate provider-limit SQLite accounting from the reply loop's GIL."""

from __future__ import annotations

import asyncio
import os
import sys
from contextlib import suppress
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from threading import Event
from typing import TYPE_CHECKING

from pydantic import ConfigDict, TypeAdapter

from mindroom.background_tasks import run_coroutine_until_complete
from mindroom.budgets.pricing import PricedModel, model_prices
from mindroom.config.models import ModelPricing  # noqa: TC001 - used by the request adapter
from mindroom.usage.codex_spend import CodexSpend, collect_codex_spend
from mindroom.usage.evidence import ModelKey  # noqa: TC001 - used by the request adapter
from mindroom.usage.stats import DailyUsageScan, collect_admin_daily_usage_with_entities
from mindroom.usage.stats_storage import (
    UsageStorageDiagnostic,
    UsageStorageScope,
    UsageStorageSource,
    discover_admin_usage_sources,
    discover_requester_usage_sources,
)

if TYPE_CHECKING:
    from collections import OrderedDict
    from collections.abc import Callable, Coroutine, Mapping
    from weakref import WeakKeyDictionary

    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths

__all__ = [
    "USAGE_SCAN_TTL_SECONDS",
    "CodexUsageScan",
    "put_bounded",
    "scan_codex_usage",
    "scan_provider_usage",
    "single_flight",
]

USAGE_SCAN_TTL_SECONDS = 300.0


def put_bounded[K, V](store: OrderedDict[K, V], key: K, value: V, *, max_entries: int) -> None:
    """Remember the latest result while bounding retention."""
    store[key] = value
    store.move_to_end(key)
    if len(store) > max_entries:
        store.popitem(last=False)


def single_flight[K, T](
    registry: WeakKeyDictionary[asyncio.AbstractEventLoop, dict[K, asyncio.Task[T]]],
    key: K,
    factory: Callable[[], Coroutine[object, object, T]],
) -> asyncio.Task[T]:
    """Share a scan on this event loop, even if the first caller stops waiting."""
    inflight = registry.setdefault(asyncio.get_running_loop(), {})
    task = inflight.get(key)
    if task is None or task.done():

        def finished(done: asyncio.Task[T]) -> None:
            if inflight.get(key) is done:
                inflight.pop(key)
            if not done.cancelled():
                done.exception()

        task = asyncio.create_task(factory())
        inflight[key] = task
        task.add_done_callback(finished)
    return task


@dataclass(frozen=True, slots=True)
class _SQLiteSource:
    path: Path
    path_label: str
    scope: UsageStorageScope
    source_agent_id: str | None
    allowed_agent_ids: frozenset[str]
    requester_isolated: bool


@dataclass(frozen=True, slots=True)
class _SQLiteScan:
    sources: tuple[_SQLiteSource, ...]
    prices: tuple[tuple[ModelKey, ModelPricing, bool], ...]
    since: float
    scopes: tuple[str, ...] = ()
    until: float = 0
    diagnostics: tuple[UsageStorageDiagnostic, ...] = ()


_REQUEST = TypeAdapter(_SQLiteScan)
_RESULT = TypeAdapter(DailyUsageScan, config=ConfigDict(ser_json_inf_nan="constants"))
_CODEX_RESULT = TypeAdapter(CodexSpend)


def _prepare_scan(config: Config, runtime_paths: RuntimePaths, since: float) -> _SQLiteScan | DailyUsageScan:
    prices = model_prices(config)
    sources = tuple(
        source
        for source in discover_admin_usage_sources(config=config, runtime_paths=runtime_paths)
        if isinstance(source, UsageStorageSource)
    )
    if not sources:
        return (), {}
    if any(source.postgres is not None for source in sources):
        # Discovery uses the startup-pinned backend, including its parent-only credentials and connection pool.
        return collect_admin_daily_usage_with_entities(prices=prices, sources=sources, since=since)
    return _sqlite_plan(sources, prices, since)


def _sqlite_plan(
    sources: tuple[UsageStorageSource, ...],
    prices: Mapping[ModelKey, PricedModel],
    since: float,
    *,
    scopes: tuple[str, ...] = (),
    until: float = 0,
    diagnostics: tuple[UsageStorageDiagnostic, ...] = (),
) -> _SQLiteScan:
    return _SQLiteScan(
        tuple(
            _SQLiteSource(
                source.path,
                source.path_label,
                source.scope,
                source.source_agent_id,
                source.allowed_agent_ids,
                source.requester_isolated,
            )
            for source in sources
        ),
        tuple((key, price.pricing, price.input_includes_cache) for key, price in prices.items()),
        since,
        scopes,
        until,
        diagnostics,
    )


async def scan_provider_usage(*, config: Config, runtime_paths: RuntimePaths, since: float) -> DailyUsageScan:
    """Resolve storage in the parent and run only SQLite scanning in a one-shot child."""
    plan = await asyncio.to_thread(_prepare_scan, config, runtime_paths, since)
    return await _scan_sqlite(plan, _RESULT) if isinstance(plan, _SQLiteScan) else plan


@dataclass(frozen=True, slots=True)
class CodexUsageScan:
    """Internal result tied to the exact set of admitted sources."""

    sources: tuple[UsageStorageSource | UsageStorageDiagnostic, ...]
    report: CodexSpend


def _prepare_codex_scan(
    config: Config,
    paths: RuntimePaths,
    owner: str,
    scopes: tuple[str, ...],
    cached: CodexUsageScan | None,
    check_cancelled: Callable[[], None],
) -> tuple[tuple[UsageStorageSource | UsageStorageDiagnostic, ...], _SQLiteScan | CodexSpend]:
    check_cancelled()
    now = datetime.now(UTC)
    admitted = tuple(
        source
        for source in discover_requester_usage_sources(
            requester_id=owner,
            config=config,
            runtime_paths=paths,
            check_cancelled=check_cancelled,
        )
        if not isinstance(source, UsageStorageSource) or source.postgres is not None or source.path.is_file()
    )
    check_cancelled()
    # Keep incomplete snapshots available to a pending request, but give a new read a chance to recover.
    if cached is not None and not cached.report.incomplete and admitted == cached.sources:
        return admitted, cached.report
    prices = model_prices(config)
    since, until = (now - timedelta(days=7)).timestamp(), now.timestamp()
    sources = tuple(source for source in admitted if isinstance(source, UsageStorageSource))
    if not sources or any(source.postgres is not None for source in sources):
        return admitted, collect_codex_spend(admitted, prices, scopes, since, until, check_cancelled=check_cancelled)
    return admitted, _sqlite_plan(
        sources,
        prices,
        since,
        scopes=scopes,
        until=until,
        diagnostics=tuple(source for source in admitted if isinstance(source, UsageStorageDiagnostic)),
    )


async def scan_codex_usage(
    config: Config,
    paths: RuntimePaths,
    owner: str,
    scopes: tuple[str, ...],
    cached: CodexUsageScan | None,
) -> CodexUsageScan:
    """Resolve owner-admitted stores once, never sending PostgreSQL credentials to the child."""
    stopping = Event()

    def check_cancelled() -> None:
        if stopping.is_set():
            raise asyncio.CancelledError

    # Join the active storage operation with its existing timeouts, but stop before starting the next.
    sources, plan = await run_coroutine_until_complete(
        asyncio.to_thread(_prepare_codex_scan, config, paths, owner, scopes, cached, check_cancelled),
        on_cancelled=stopping.set,
    )
    return CodexUsageScan(sources, await _scan_sqlite(plan, _CODEX_RESULT) if isinstance(plan, _SQLiteScan) else plan)


async def _scan_sqlite[T](plan: _SQLiteScan, adapter: TypeAdapter[T]) -> T:
    payload = _REQUEST.dump_json(plan)
    process: asyncio.subprocess.Process | None = None

    async def spawn() -> None:
        nonlocal process
        # Preserve interpreter/library lookup on NixOS, not the application's environment.
        child_env = {
            key: os.environ[key] for key in ("LD_LIBRARY_PATH", "NIX_LD", "NIX_LD_LIBRARY_PATH") if key in os.environ
        }
        # Find the same installed package or source tree without admitting CWD imports.
        child_env["PYTHONPATH"] = str(Path(__file__).resolve().parents[2])
        process = await asyncio.create_subprocess_exec(
            sys.executable,
            "-PBs",
            "-m",
            "mindroom.usage.provider_usage_scan",
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
            env=child_env,
        )

    try:
        # Keep ownership if the task is cancelled while asyncio is still connecting the pipes.
        await run_coroutine_until_complete(spawn())
        assert process is not None
        output, _ = await process.communicate(payload)
    except BaseException:
        if process is not None:
            with suppress(ProcessLookupError):
                process.kill()
            await run_coroutine_until_complete(process.communicate())
        raise
    if process.returncode != 0:
        msg = "Provider usage scan child failed"
        raise RuntimeError(msg)
    return adapter.validate_json(output)


def _main() -> None:
    plan = _REQUEST.validate_json(sys.stdin.buffer.read())
    sources = (
        UsageStorageSource(
            source.path,
            source.path_label,
            source.scope,
            source.source_agent_id,
            source.allowed_agent_ids,
            source.requester_isolated,
        )
        for source in plan.sources
    )
    prices = {key: PricedModel(pricing, includes_cache) for key, pricing, includes_cache in plan.prices}
    if plan.scopes:
        spend = collect_codex_spend((*sources, *plan.diagnostics), prices, plan.scopes, plan.since, plan.until)
        sys.stdout.buffer.write(_CODEX_RESULT.dump_json(spend))
    else:
        result = collect_admin_daily_usage_with_entities(prices=prices, sources=sources, since=plan.since)
        sys.stdout.buffer.write(_RESULT.dump_json(result))


if __name__ == "__main__":
    _main()
