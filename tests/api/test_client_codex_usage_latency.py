"""Slow private accounting and optional label discovery must not block the usage panel."""
# ruff: noqa: D103

from __future__ import annotations

import asyncio
from threading import Event
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock

import httpx
import pytest

from mindroom.api import main
from mindroom.api.app_state import app_state
from mindroom.constants import agent_session_namespace
from mindroom.entity_resolution import persist_offline_entity_accounts
from mindroom.llm.runs import RunRecord, RunStatus
from mindroom.session_storage.agent_storage import create_agent_state_storage
from mindroom.session_storage.types import ConversationSession
from mindroom.usage import codex_connections, provider_usage_scan
from mindroom.usage.limit_store import record_codex_headers
from mindroom.usage.stats_storage import discover_requester_usage_sources
from tests.api.conftest import api_snapshot, publish_api_payload
from tests.api.test_client_codex_usage import _bearer, _retain_usage, _sign_in
from tests.api.test_connections_model_accounts import _ALICE, _BOB, _CLIENT_PATH, _CODEX, _ORIGIN, _PATH, _named
from tests.api.test_connections_model_accounts import portal as portal  # noqa: PLC0414 - pytest fixture
from tests.runtime_fakes import bind_test_embedded_runtime
from tests.support.sessions import persist_runs

if TYPE_CHECKING:
    from collections.abc import Callable

    from pydantic import TypeAdapter

    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.usage.stats_storage import UsageStorageDiagnostic, UsageStorageSource


@pytest.mark.asyncio
async def test_client_codex_usage_coalesces_pending_scan_and_rechecks_alias(  # noqa: PLR0915 - coupled flow
    portal: tuple[RuntimePaths, dict[str, dict[str, str]]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    paths, portal_headers = portal
    config = {
        "models": {"default": _CODEX, "work": _named("work")},
        "agents": {"research": {"display_name": "Research", "model": "work"}},
    }
    alias = "@alicealias:example.org"
    publish_api_payload(main.app, config | {"authorization": {"aliases": {_ALICE: [alias]}}})
    persist_runs(
        create_agent_state_storage("research", agent_session_namespace(paths) / "agents" / "research"),
        ConversationSession(kind="agent", session_id="retained", owner_id="research"),
        RunRecord(run_id="empty", status=RunStatus.completed),
    )
    setup = asyncio.Event()
    release = asyncio.Event()
    calls = 0
    scan = provider_usage_scan._scan_sqlite
    clock = 0.0
    monkeypatch.setattr(codex_connections, "monotonic", lambda: clock)

    async def slow_scan[T](plan: provider_usage_scan._SQLiteScan, adapter: TypeAdapter[T]) -> T:
        nonlocal calls
        calls += 1
        setup.set()
        await release.wait()
        return await scan(plan, adapter)

    monkeypatch.setattr(provider_usage_scan, "_scan_sqlite", slow_scan)
    wait = codex_connections._WAIT_SECONDS
    monkeypatch.setattr(codex_connections, "_WAIT_SECONDS", 0)
    scope = _sign_in(paths, "work")
    record_codex_headers(scope, {"x-codex-primary-used-percent": 12, "x-codex-primary-reset-after-seconds": 600})
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=main.app), base_url=_ORIGIN) as client:
        alice, aliased = _bearer(_ALICE), _bearer(alias)
        assert (await client.get(f"{_CLIENT_PATH}/available", headers=alice)).json() == {"available": True}
        assert calls == 0
        answers = await asyncio.gather(*(client.get(_CLIENT_PATH, headers=headers) for headers in (alice, aliased)))
        await setup.wait()
        assert calls == 1
        for answer in answers:
            report = answer.json()
            assert report["pending"] is True
            assert report["as_of"] is None
            work = report["accounts"][0]
            assert work["windows"][0]["used_percent"] == 12
            assert work["history"] == []
        reader = app_state(main.app).codex_usage
        assert reader is not None
        [flight] = reader._in_flight[asyncio.get_running_loop()].values()
        release.set()
        await flight
        monkeypatch.setattr(codex_connections, "_WAIT_SECONDS", wait)
        completed = (await client.get(_CLIENT_PATH, headers=aliased)).json()
        assert completed["pending"] is False
        assert completed["as_of"].endswith("Z")
        assert len(completed["accounts"][0]["history"]) == 1
        clock += provider_usage_scan.USAGE_SCAN_TTL_SECONDS - 1
        assert (await client.get(_CLIENT_PATH, headers=alice)).json() == completed
        assert (await client.get(f"{_PATH}/codex/usage", headers=portal_headers["alice"])).status_code == 200
        assert calls == 1

        clock += 1  # Neither a cache hit nor a late refresh extends the lifetime.
        setup.clear()
        release.clear()
        overtaken = asyncio.create_task(client.get(_CLIENT_PATH, headers=aliased))
        await asyncio.wait_for(setup.wait(), timeout=5)
        publish_api_payload(main.app, config | {"authorization": {"aliases": {_BOB: [alias]}}})
        release.set()
        response = await overtaken
        assert response.status_code == 409
        assert "accounts" not in response.json()
        assert response.headers["cache-control"] == "no-store"


@pytest.mark.asyncio
@pytest.mark.parametrize("fails", [False, True], ids=["success", "failure"])
async def test_client_codex_usage_delivers_completion_before_readmitting_sources(
    portal: tuple[RuntimePaths, dict[str, dict[str, str]]],
    monkeypatch: pytest.MonkeyPatch,
    *,
    fails: bool,
) -> None:
    paths, _ = portal
    publish_api_payload(main.app, {"models": {"default": _CODEX}, "agents": {"research": {"display_name": "Research"}}})
    _retain_usage(paths, "research", tokens=13)
    scope = _sign_in(paths, None)
    release = Event()
    admitted = True
    discoveries = 0

    def slow_discovery(
        *,
        requester_id: str,
        config: Config,
        runtime_paths: RuntimePaths,
        check_cancelled: Callable[[], None],
    ) -> tuple[UsageStorageSource | UsageStorageDiagnostic, ...]:
        nonlocal discoveries
        discoveries += 1
        assert release.wait(timeout=10)
        if fails and discoveries == 1:
            msg = "Simulated source read failure"
            raise OSError(msg)
        if not admitted:
            return ()
        return discover_requester_usage_sources(
            requester_id=requester_id,
            config=config,
            runtime_paths=runtime_paths,
            check_cancelled=check_cancelled,
        )

    monkeypatch.setattr(provider_usage_scan, "discover_requester_usage_sources", slow_discovery)
    monkeypatch.setattr(codex_connections, "_WAIT_SECONDS", 0)
    headers = _bearer(_ALICE)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=main.app), base_url=_ORIGIN) as client:
        pending = (await client.get(_CLIENT_PATH, headers=headers)).json()
        assert pending["pending"] is True
        reader = app_state(main.app).codex_usage
        assert reader is not None
        flights = reader._in_flight[asyncio.get_running_loop()]
        [flight] = flights.values()
        release.set()
        await asyncio.wait_for(asyncio.shield(flight), timeout=10)

        release.clear()
        record_codex_headers(scope, {"x-codex-primary-used-percent": 25, "x-codex-primary-reset-after-seconds": 600})
        try:
            completed = (await client.get(_CLIENT_PATH, headers=headers)).json()
            assert completed["pending"] is False
            assert (completed["as_of"] is None) == fails
            [account] = completed["accounts"]
            assert account["reported_tokens_7d"] == (None if fails else 13)
            assert account["windows"][0]["used_percent"] == 25
            assert discoveries == 1
        finally:
            release.set()
            await asyncio.gather(*flights.values())

        # A new read drops now-unadmitted rows, or retries successfully after a delivered failure.
        admitted = fails
        monkeypatch.setattr(codex_connections, "_WAIT_SECONDS", 5)
        current = (await client.get(_CLIENT_PATH, headers=headers)).json()
        assert current["pending"] is False
        assert current["accounts"][0]["reported_tokens_7d"] == (13 if fails else None)
        assert discoveries == 2


@pytest.mark.asyncio
@pytest.mark.usefixtures("enforce_turn_authorization")
async def test_client_codex_usage_omits_labels_when_membership_refresh_is_slow(
    portal: tuple[RuntimePaths, dict[str, dict[str, str]]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    paths, _ = portal
    publish_api_payload(
        main.app,
        {
            "models": {"default": {**_CODEX, "pricing": {"input": 2, "output": 10}}},
            "rooms": {"lobby": {}},
            "agents": {"research": {"display_name": "Research", "access": {"members_of_rooms": ["lobby"]}}},
        },
    )
    config = api_snapshot(main.app).runtime_config
    assert config is not None
    persist_offline_entity_accounts(config, paths)
    _retain_usage(paths, "research", tokens=13)
    scope = _sign_in(paths, None)
    record_codex_headers(scope, {"x-codex-primary-used-percent": 12, "x-codex-primary-reset-after-seconds": 600})
    refresh = AsyncMock(side_effect=asyncio.Event().wait)
    bind_test_embedded_runtime(main.app, refresh_agent_reply_memberships_when_needed=refresh)
    monkeypatch.setattr(codex_connections, "_WAIT_SECONDS", 5)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=main.app), base_url=_ORIGIN) as client:
        response = await asyncio.wait_for(client.get(_CLIENT_PATH, headers=_bearer(_ALICE)), timeout=7)
    refresh.assert_awaited_once_with()
    assert response.status_code == 200
    assert response.headers["cache-control"] == "no-store"
    report = response.json()
    assert report["pending"] is False
    assert report["as_of"] is not None
    [account] = report["accounts"]
    assert account["reported_tokens_7d"] == 13
    assert account["api_equivalent_usd_7d"] == pytest.approx(0.000026)
    [anonymous] = account["by_agent"]
    assert anonymous["label"] is None
    assert anonymous["tokens"] == 13
    assert account["windows"][0]["used_percent"] == 12
