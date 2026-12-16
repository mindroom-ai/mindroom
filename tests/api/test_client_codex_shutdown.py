"""Private accounting cannot outlive its serving runtime."""

from __future__ import annotations

import asyncio
from threading import Event
from typing import TYPE_CHECKING

import httpx
import pytest

from mindroom import orchestrator
from mindroom.api import main
from mindroom.usage import codex_connections, provider_usage_scan
from mindroom.usage.codex_quota import CodexQuota
from tests.api.conftest import publish_api_payload
from tests.api.test_client_codex_usage import _bearer, _retain_usage
from tests.api.test_connections_model_accounts import _ALICE, _CLIENT_PATH, _CODEX, _ORIGIN
from tests.api.test_connections_model_accounts import portal as portal  # noqa: PLC0414 - pytest fixture
from tests.test_orchestrator_runtime import _serving_runtime

if TYPE_CHECKING:
    from datetime import datetime

    from pydantic import TypeAdapter

    from mindroom.constants import RuntimePaths


@pytest.mark.asyncio
@pytest.mark.parametrize("blocked", ["scan", "quota"])
async def test_api_shutdown_joins_private_accounting(  # noqa: PLR0915 - exercise both drain paths through API shutdown
    portal: tuple[RuntimePaths, dict[str, dict[str, str]]],
    monkeypatch: pytest.MonkeyPatch,
    blocked: str,
) -> None:
    """Join a pending SQLite scan or an accepted checkpoint after a cancelled request."""
    paths, _ = portal
    publish_api_payload(main.app, {"models": {"default": _CODEX}, "agents": {"research": {"display_name": "Research"}}})
    _retain_usage(paths, "research", tokens=13)
    started, serving_done, scan_cancelled = asyncio.Event(), asyncio.Event(), asyncio.Event()
    release_scan, release_quota, quota_finished = asyncio.Event(), Event(), Event()
    scan_task: asyncio.Task[object] | None = None
    loop = asyncio.get_running_loop()
    shutdown = asyncio.Event()

    async def scan[T](_plan: provider_usage_scan._SQLiteScan, _adapter: TypeAdapter[T]) -> T:
        nonlocal scan_task
        scan_task = asyncio.current_task()
        started.set()
        try:
            await asyncio.Future()
        finally:
            scan_cancelled.set()
            await release_scan.wait()
        raise AssertionError  # pragma: no cover - the pending scan must be cancelled

    def read_quota(
        _paths: RuntimePaths, _user: str, _connection: str | None, _now: datetime, **_kwargs: bool
    ) -> CodexQuota:
        loop.call_soon_threadsafe(started.set)
        assert release_quota.wait(timeout=10)
        quota_finished.set()
        return CodexQuota()

    async def serve(_server: orchestrator._SignalAwareUvicornServer) -> None:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=main.app), base_url=_ORIGIN) as client:
            if blocked == "scan":
                response = await client.get(_CLIENT_PATH, headers=_bearer(_ALICE))
                assert response.json()["pending"] is True
                await asyncio.wait_for(started.wait(), timeout=5)
            else:
                task = asyncio.create_task(client.get(_CLIENT_PATH, headers=_bearer(_ALICE)))
                try:
                    await asyncio.wait_for(started.wait(), timeout=5)
                finally:
                    task.cancel()
                    await asyncio.gather(task, return_exceptions=True)
        shutdown.set()
        serving_done.set()

    if blocked == "scan":
        monkeypatch.setattr(provider_usage_scan, "_scan_sqlite", scan)
        monkeypatch.setattr(codex_connections, "_WAIT_SECONDS", 0)
    else:
        monkeypatch.setattr(codex_connections, "read_codex_quota", read_quota)
    monkeypatch.setattr(orchestrator._SignalAwareUvicornServer, "serve", serve)
    runtime = _serving_runtime(paths)
    api = asyncio.create_task(orchestrator._run_api_server("127.0.0.1", 0, "ERROR", runtime, shutdown))
    try:
        await asyncio.wait_for(serving_done.wait(), timeout=7)
        if blocked == "scan":
            await asyncio.wait_for(scan_cancelled.wait(), timeout=2)
            assert not api.done()
        else:
            done, _ = await asyncio.wait((api,), timeout=0.2)
            assert not done
    finally:
        release_scan.set()
        release_quota.set()
        await asyncio.wait_for(api, timeout=5)
        if scan_task is not None and not scan_task.done():
            scan_task.cancel()
            await asyncio.gather(scan_task, return_exceptions=True)
    assert scan_task.done() if scan_task is not None else quota_finished.is_set()
