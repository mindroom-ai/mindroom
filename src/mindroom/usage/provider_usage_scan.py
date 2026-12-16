"""Isolate provider-limit SQLite accounting from the reply loop's GIL."""

from __future__ import annotations

import asyncio
import os
import sys
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from pydantic import ConfigDict, TypeAdapter

from mindroom.background_tasks import run_coroutine_until_complete
from mindroom.budgets.pricing import PricedModel, model_prices
from mindroom.config.models import ModelPricing  # noqa: TC001 - used by the request adapter
from mindroom.usage.evidence import ModelKey  # noqa: TC001 - used by the request adapter
from mindroom.usage.stats import DailyUsageScan, collect_admin_daily_usage_with_entities
from mindroom.usage.stats_storage import UsageStorageScope, UsageStorageSource, discover_admin_usage_sources

if TYPE_CHECKING:
    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths

__all__ = ["scan_provider_usage"]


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


_REQUEST = TypeAdapter(_SQLiteScan)
_RESULT = TypeAdapter(DailyUsageScan, config=ConfigDict(ser_json_inf_nan="constants"))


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
    )


async def scan_provider_usage(*, config: Config, runtime_paths: RuntimePaths, since: float) -> DailyUsageScan:
    """Resolve storage in the parent and run only SQLite scanning in a one-shot child."""
    plan = await asyncio.to_thread(_prepare_scan, config, runtime_paths, since)
    if not isinstance(plan, _SQLiteScan):
        return plan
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
    return _RESULT.validate_json(output)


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
    result = collect_admin_daily_usage_with_entities(prices=prices, sources=sources, since=plan.since)
    sys.stdout.buffer.write(_RESULT.dump_json(result))


if __name__ == "__main__":
    _main()
