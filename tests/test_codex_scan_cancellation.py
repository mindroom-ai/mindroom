"""Private parent scans stop admitting PostgreSQL work on cancellation."""

from __future__ import annotations

import asyncio
from contextlib import contextmanager
from threading import Event
from typing import TYPE_CHECKING
from unittest.mock import Mock

import pytest

from mindroom.config.main import Config
from mindroom.session_storage.postgres_backend import PostgresBackend
from mindroom.usage import provider_usage_scan, stats_storage
from mindroom.usage.provider_usage_scan import scan_codex_usage
from mindroom.usage.stats_storage import UsageStorageSource
from tests.runtime_fixture_helpers import test_runtime_paths

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path


@pytest.mark.asyncio
@pytest.mark.parametrize("blocked", ["discovery", "ledger"])
async def test_cancel_private_scan_drains_only_the_active_postgres_read(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    blocked: str,
) -> None:
    """An accepted read is joined, but cancellation stops later SELECTs and stores."""
    pytest.importorskip("psycopg")
    loop = asyncio.get_running_loop()
    started, release = asyncio.Event(), Event()
    operations: list[tuple[str, object]] = []
    closed = 0

    def block() -> None:
        loop.call_soon_threadsafe(started.set)
        assert release.wait(timeout=10)

    def execute(query: str, parameters: tuple[object, ...]) -> tuple[()] | Mock:
        if "u.usage_data" in query:
            operations.append(("ledger", parameters[0]))
            if blocked == "ledger" and parameters[0] == "first":
                block()
            return ()
        operations.append(("sessions", parameters[-1]))
        return Mock(fetchall=list)

    @contextmanager
    def transaction() -> Iterator[Mock]:
        nonlocal closed
        try:
            yield Mock(execute=execute)
        finally:
            closed += 1

    backend = Mock(spec=PostgresBackend, schema="fictional")
    backend.read_transaction.side_effect = transaction
    sources = tuple(
        UsageStorageSource(
            path=tmp_path / f"{key}.db",
            path_label=key,
            scope="shared_agent",
            source_agent_id=key,
            allowed_agent_ids=frozenset({key}),
            requester_isolated=False,
            postgres=backend,
            store_key=key,
        )
        for key in ("first", "second")
    )

    def discover(*_args: object, **_kwargs: object) -> tuple[UsageStorageSource, ...]:
        if blocked == "discovery":
            block()
        return sources

    private_discovery = Mock(return_value=())
    if blocked == "discovery":
        monkeypatch.setattr(stats_storage, "_discover_usage_sources", discover)
        monkeypatch.setattr(stats_storage, "discover_private_usage_sources", private_discovery)
    else:
        monkeypatch.setattr(provider_usage_scan, "discover_requester_usage_sources", discover)
    task = asyncio.create_task(
        scan_codex_usage(Config(), test_runtime_paths(tmp_path), "@fictional:example.org", ("fictional",), None),
    )
    try:
        await asyncio.wait_for(started.wait(), timeout=5)
        task.cancel()
        await asyncio.sleep(0)
        assert not task.done()
    finally:
        release.set()
        await asyncio.gather(task, return_exceptions=True)
    assert task.cancelled()
    private_discovery.assert_not_called()
    assert operations == ([("ledger", "first")] if blocked == "ledger" else [])
    assert closed == (1 if blocked == "ledger" else 0)
