"""Private accounting cannot outlive its serving runtime."""

from __future__ import annotations

import asyncio
from contextlib import suppress
from threading import Event
from typing import TYPE_CHECKING

import httpx
import pytest

from mindroom import orchestrator
from mindroom.api import main
from mindroom.api.app_state import app_state
from mindroom.config.main import Config
from mindroom.providers.openai.codex_auth import borrow_managed_codex_login
from mindroom.runtime_state import get_api_server_address, set_api_server_address
from mindroom.usage import codex_connections, codex_quota, provider_probes, provider_usage_scan
from mindroom.usage.codex_quota import CodexQuota
from tests.api.conftest import publish_api_payload
from tests.api.test_client_codex_usage import _bearer, _retain_usage, _sign_in
from tests.api.test_connections_model_accounts import _ALICE, _CLIENT_PATH, _CODEX, _ORIGIN, _PATH, _named
from tests.api.test_connections_model_accounts import portal as portal  # noqa: PLC0414 - pytest fixture
from tests.test_orchestrator_runtime import _serving_runtime

if TYPE_CHECKING:
    from datetime import datetime
    from pathlib import Path

    from pydantic import TypeAdapter

    from mindroom.constants import RuntimePaths
    from mindroom.credentials.manager import CredentialsManager
    from mindroom.providers.openai.codex_auth import BorrowedCodexLogin


def _allow_probe() -> bool:
    return True


@pytest.mark.asyncio
@pytest.mark.parametrize("blocked", ["borrow", "http"])
async def test_close_drains_quota_probe(
    portal: tuple[RuntimePaths, dict[str, dict[str, str]]],
    monkeypatch: pytest.MonkeyPatch,
    blocked: str,
) -> None:
    """Shutdown cancels HTTP I/O but joins the credential worker before returning."""
    paths, _ = portal
    _sign_in(paths, None)
    config = Config.model_validate({"models": {"personal": _CODEX}})
    reader = codex_connections.CodexUsageReader()
    started, http_cancelled = asyncio.Event(), asyncio.Event()
    release, borrowed = Event(), Event()
    loop = asyncio.get_running_loop()

    def borrow_login(
        home: str,
        *,
        credentials_manager: CredentialsManager | None,
        user_scoped: bool,
        expected_owner: str | None,
    ) -> BorrowedCodexLogin:
        loop.call_soon_threadsafe(started.set)
        assert release.wait(timeout=5)
        try:
            return borrow_managed_codex_login(
                home,
                credentials_manager=credentials_manager,
                user_scoped=user_scoped,
                expected_owner=expected_owner,
            )
        finally:
            borrowed.set()

    async def fetch(_token: str, _account_id: str | None) -> str:
        assert blocked == "http"
        started.set()
        try:
            await asyncio.Future()
        finally:
            http_cancelled.set()
        raise AssertionError  # pragma: no cover

    monkeypatch.setattr(provider_probes, "fetch_codex_usage", fetch)
    if blocked == "borrow":
        monkeypatch.setattr(provider_probes, "borrow_managed_codex_login", borrow_login)
    flight = asyncio.create_task(reader.probe_quota(config, paths, _ALICE, None, can_probe=_allow_probe))
    await asyncio.wait_for(started.wait(), timeout=5)
    flight.cancel()  # A tab closing does not make the runtime lose track of accepted work.
    await asyncio.gather(flight, return_exceptions=True)
    closing = asyncio.create_task(reader.close())
    try:
        if blocked == "borrow":
            await asyncio.wait((closing,), timeout=0.02)
            assert not closing.done()
            assert not borrowed.is_set()
    finally:
        release.set()
        await asyncio.wait_for(closing, timeout=5)
    assert borrowed.is_set() if blocked == "borrow" else http_cancelled.is_set()
    await reader.probe_quota(config, paths, _ALICE, None, can_probe=_allow_probe, force=True)


@pytest.mark.asyncio
async def test_probes_join_the_same_flight_and_bound_concurrent_upstream_calls(
    portal: tuple[RuntimePaths, dict[str, dict[str, str]]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cached and forced callers share work, and a fifth slot waits for capacity."""
    paths, _ = portal
    slots = [f"slot-{i}" for i in range(5)]
    config = Config.model_validate({"models": {slot: _named(slot) for slot in slots}})
    for slot in slots:
        _sign_in(paths, slot)
    reader = codex_connections.CodexUsageReader()
    four_started, release = asyncio.Event(), asyncio.Event()
    calls = 0

    async def fetch(_token: str, _account_id: str | None) -> dict[str, str]:
        nonlocal calls
        calls += 1
        if calls == 4:
            four_started.set()
        await release.wait()
        return {"plan_type": "pro"}

    monkeypatch.setattr(provider_probes, "fetch_codex_usage", fetch)
    tasks = [
        asyncio.create_task(reader.probe_quota(config, paths, _ALICE, slot, can_probe=_allow_probe)) for slot in slots
    ]
    duplicate = asyncio.create_task(
        reader.probe_quota(config, paths, _ALICE, slots[0], can_probe=_allow_probe, force=True),
    )
    try:
        await asyncio.wait_for(four_started.wait(), timeout=5)
        # Neither an extra slot nor the forced duplicate can finish while the first batch is held.
        done, _ = await asyncio.wait([*tasks, duplicate], timeout=0.05)
        assert not done
        assert calls == 4
    finally:
        release.set()
        await asyncio.wait_for(asyncio.gather(*tasks, duplicate), timeout=5)
        await reader.close()
    assert calls == 5


@pytest.mark.asyncio
@pytest.mark.parametrize("blocked", ["scan", "quota", "status"])
@pytest.mark.parametrize("cancel_during_drain", [False, True], ids=["graceful", "grace-expired"])
async def test_api_shutdown_joins_private_accounting(  # noqa: PLR0915 - exercise both drain paths through API shutdown
    portal: tuple[RuntimePaths, dict[str, dict[str, str]]],
    monkeypatch: pytest.MonkeyPatch,
    blocked: str,
    *,
    cancel_during_drain: bool,
) -> None:
    """Join accounting and withdraw the bindings even if cancellation interrupts shutdown."""
    paths, headers = portal
    publish_api_payload(main.app, {"models": {"default": _CODEX}, "agents": {"research": {"display_name": "Research"}}})
    _sign_in(paths, None)
    _retain_usage(paths, "research", tokens=13)
    started, draining, drained = asyncio.Event(), asyncio.Event(), asyncio.Event()
    scan_cancelled = asyncio.Event()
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
        _paths: RuntimePaths,
        _home: Path,
        _now: datetime,
        **_kwargs: bool,
    ) -> CodexQuota:
        loop.call_soon_threadsafe(started.set)
        assert release_quota.wait(timeout=10)
        quota_finished.set()
        return CodexQuota()

    async def serve(server: orchestrator._SignalAwareUvicornServer) -> None:
        set_api_server_address("127.0.0.1", 8765)
        assert server._on_started is not None
        await server._on_started("127.0.0.1", 8765)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=main.app), base_url=_ORIGIN) as client:
            if blocked == "scan":
                response = await client.get(_CLIENT_PATH, headers=_bearer(_ALICE))
                assert response.json()["pending"] is True
                await asyncio.wait_for(started.wait(), timeout=5)
            else:
                path, auth = (_PATH, headers["alice"]) if blocked == "status" else (_CLIENT_PATH, _bearer(_ALICE))
                task = asyncio.create_task(client.get(path, headers=auth))
                try:
                    await asyncio.wait_for(started.wait(), timeout=5)
                finally:
                    task.cancel()
                    await asyncio.gather(task, return_exceptions=True)
        shutdown.set()

    close = codex_connections.CodexUsageReader.close

    async def close_reader(reader: codex_connections.CodexUsageReader) -> None:
        draining.set()
        await close(reader)
        drained.set()

    if blocked == "scan":
        monkeypatch.setattr(provider_usage_scan, "_scan_sqlite", scan)
        monkeypatch.setattr(codex_connections, "_WAIT_SECONDS", 0)
    else:
        monkeypatch.setattr(codex_quota, "_read_quota", read_quota)
    monkeypatch.setattr(orchestrator._SignalAwareUvicornServer, "serve", serve)
    monkeypatch.setattr(codex_connections.CodexUsageReader, "close", close_reader)
    runtime = _serving_runtime(paths)
    state = app_state(main.app)
    api = asyncio.create_task(orchestrator._run_api_server("127.0.0.1", 0, "ERROR", runtime, shutdown))
    try:
        await asyncio.wait_for(draining.wait(), timeout=7)
        if blocked == "scan":
            await asyncio.wait_for(scan_cancelled.wait(), timeout=2)
        assert runtime.matrix_http_target is None
        if cancel_during_drain:
            api.cancel()  # The grace deadline cancels the API task, not the accepted storage work.
            await asyncio.sleep(0)
        assert not drained.is_set(), "reader closed before the accepted storage work finished"
        assert not api.done()
        assert state.embedded is not None
        assert state.room_members is not None
        assert runtime.script_runtime._api_ready.is_set()
        assert get_api_server_address() is not None
    finally:
        release_scan.set()
        release_quota.set()
        try:
            with suppress(asyncio.CancelledError):
                await asyncio.wait_for(api, timeout=5)
        finally:
            if scan_task is not None and not scan_task.done():
                scan_task.cancel()
                await asyncio.gather(scan_task, return_exceptions=True)
    assert api.cancelled() == cancel_during_drain
    assert scan_task.done() if scan_task is not None else quota_finished.is_set()
    assert not runtime.script_runtime._api_ready.is_set()
    assert state.room_members is None
    assert state.embedded is None
    assert state.codex_usage is None
    assert state.agent_cli_registry is None
    assert main.app.state.script_tool_broker is None
    assert main.app.state.workflow_engine is None
    assert get_api_server_address() is None


@pytest.mark.asyncio
@pytest.mark.parametrize("reader_missing", [False, True], ids=["closed", "absent"])
async def test_status_omits_allowance_when_quota_reader_is_unavailable(
    portal: tuple[RuntimePaths, dict[str, dict[str, str]]],
    monkeypatch: pytest.MonkeyPatch,
    *,
    reader_missing: bool,
) -> None:
    """Status still reports the login without claiming to have read its allowance."""
    paths, headers = portal
    publish_api_payload(main.app, {"models": {"default": _CODEX}})
    _sign_in(paths, None)
    state = app_state(main.app)
    assert state.codex_usage is not None
    await state.codex_usage.close()
    if reader_missing:
        monkeypatch.setattr(state, "codex_usage", None)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=main.app), base_url=_ORIGIN) as client:
        response = await client.get(_PATH, headers=headers["alice"])
    assert response.status_code == 200
    [account] = response.json()["accounts"]
    assert account["connected"]
    assert "allowance" not in account
