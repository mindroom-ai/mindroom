"""Private Codex reports over the authenticated client API."""
# ruff: noqa: D103

from __future__ import annotations

import asyncio
import json
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from threading import Event
from typing import TYPE_CHECKING

import httpx
import pytest

from mindroom.api import main
from mindroom.api.client_sessions import client_session_store
from mindroom.constants import agent_session_namespace
from mindroom.credentials.manager import get_runtime_credentials_manager
from mindroom.entity_resolution import persist_offline_entity_accounts
from mindroom.llm.runs import RunRecord, RunStatus
from mindroom.llm.usage import ProviderCall, TokenCounts
from mindroom.providers.openai.codex_auth import (
    codex_login_owner,
    user_codex_home,
    user_codex_usage_scope,
    write_codex_auth,
)
from mindroom.session_storage.agent_storage import create_agent_state_storage
from mindroom.session_storage.types import ConversationSession
from mindroom.usage import codex_connections, limit_store, provider_usage_scan
from mindroom.usage.limit_store import format_utc_iso, normalize_codex_scope_key, record_codex_headers
from tests.api.conftest import api_snapshot, publish_api_payload
from tests.api.test_connections_model_accounts import (
    _ALICE,
    _BOB,
    _CLIENT_PATH,
    _CODEX,
    _ORIGIN,
    _PATH,
    _SHARED_CODEX,
    _named,
)
from tests.api.test_connections_model_accounts import portal as portal  # noqa: PLC0414 - pytest fixture
from tests.providers.openai_family_support import unsigned_jwt
from tests.runtime_fakes import bind_test_embedded_runtime
from tests.support.matrix_http import matrix_http_client, matrix_identity
from tests.support.sessions import persist_runs

if TYPE_CHECKING:
    from pydantic import TypeAdapter

    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.usage.stats_storage import UsageStorageDiagnostic, UsageStorageSource


def _bearer(user_id: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {client_session_store(main.app).create(user_id).token}"}


def _sign_in(paths: RuntimePaths, slot: str) -> str:
    home = user_codex_home(paths.storage_root, _ALICE, slot)
    manager = get_runtime_credentials_manager(paths)
    write_codex_auth(
        home,
        {"auth_mode": "chatgpt", "tokens": {"access_token": unsigned_jwt({"exp": 4102444800})}},
        credentials_manager=manager,
    )
    return normalize_codex_scope_key(home, codex_login_owner(codex_home=home, credentials_manager=manager))


def _retain_usage(paths: RuntimePaths, agent: str, *, tokens: int) -> None:
    call = ProviderCall(
        provider_attempt_id=agent,
        provider="OpenAI Codex",
        model_id="gpt-6.2-sol",
        started_at=datetime.now(UTC).timestamp(),
        duration_ms=1,
        outcome="completed",
        tokens=TokenCounts(input_tokens=tokens),
        codex_usage_scope=user_codex_usage_scope(_ALICE, None),
    )
    persist_runs(
        create_agent_state_storage(agent, agent_session_namespace(paths) / "agents" / agent),
        ConversationSession(kind="agent", session_id="usage", owner_id=agent),
        RunRecord(run_id="reported", status=RunStatus.completed, provider_calls=(call,)),
    )


@pytest.mark.usefixtures("enforce_turn_authorization")
def test_client_codex_usage_availability_requires_client_auth_on_both_transports(
    portal: tuple[RuntimePaths, dict[str, dict[str, str]]],
) -> None:
    _, portal_headers = portal
    alice = matrix_http_client(main.client_api_app, matrix_identity(_ALICE))
    endpoint = f"{_CLIENT_PATH}/available"
    publish_api_payload(main.app, {"models": {"default": _SHARED_CODEX}})
    assert matrix_http_client(main.client_api_app, None).get(endpoint).status_code == 401
    assert alice.get(endpoint).json() == {"available": False}
    publish_api_payload(main.app, {"models": {"default": _CODEX}})
    assert alice.get(endpoint).json() == {"available": True}
    assert alice.get(_CLIENT_PATH).json()["accounts"][0]["connection"] is None
    assert alice.get(endpoint, params={"connection": "work"}).status_code == 400
    assert alice.get(f"{_PATH}/codex/usage").status_code == 404
    direct = matrix_http_client(main.app, None)
    assert direct.get(endpoint, headers=portal_headers["alice"]).status_code == 401
    headers = _bearer(_ALICE)
    response = direct.get(endpoint, headers=headers)
    assert response.json() == {"available": True}
    assert response.headers["cache-control"] == "no-store"
    report = direct.get(_CLIENT_PATH, headers=headers)
    assert report.status_code == 200
    assert report.headers["cache-control"] == "no-store"
    assert report.json()["accounts"][0]["connection"] is None


@pytest.mark.usefixtures("enforce_turn_authorization")
@pytest.mark.asyncio
async def test_client_codex_usage_accounts_for_owned_attempts_and_keeps_quota_separate(  # noqa: PLR0915
    portal: tuple[RuntimePaths, dict[str, dict[str, str]]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    paths, portal_headers = portal
    clock = 0.0
    monkeypatch.setattr(codex_connections, "monotonic", lambda: clock)
    disabled = False
    bind_test_embedded_runtime(main.app, agent_is_disabled=lambda name: disabled and name == "research")
    expected = json.loads((Path(__file__).parents[1] / "fixtures" / "codex_account_usage.json").read_text())
    now = datetime.now(UTC).replace(microsecond=0)
    shift = now - datetime.fromisoformat(expected["as_of"])

    def shifted(value: str) -> datetime:
        return datetime.fromisoformat(value) + shift

    publish_api_payload(
        main.app,
        {
            "models": {
                "work": {
                    **_named("fictional-work"),
                    "id": "fictional-codex",
                    "pricing": {
                        "input": 2,
                        "cache_read": 0.1,
                        "output": 10,
                        "tiers": [{"above_input_tokens": 1000000, "input": 4, "cache_read": 0.2, "output": 20}],
                    },
                },
                "default": _CODEX,
            },
            "agents": {
                "research": {"display_name": "Research", "model": "work", "access": {"users": [_ALICE]}},
                "hidden": {"display_name": "Not Disclosed", "model": "work", "access": {"users": [_BOB]}},
            },
            "authorization": {"aliases": {_ALICE: ["@alicealias:example.org"]}},
        },
    )
    config = api_snapshot(main.app).runtime_config
    assert config is not None
    persist_offline_entity_accounts(config, paths)
    scope = user_codex_usage_scope(_ALICE, "fictional-work")
    attempt = ProviderCall(
        provider_attempt_id="dedup-id",
        provider="OpenAI Codex",
        model_id="fictional-codex",
        started_at=(now - timedelta(days=1)).timestamp(),
        duration_ms=10,
        outcome="completed",
        tokens=TokenCounts(input_tokens=1_000_000, cache_read_tokens=500_000, output_tokens=100_000),
        cost_usd=999,
        codex_usage_scope=scope,
    )

    def retain(agent: str, run: str, *calls: ProviderCall) -> None:
        persist_runs(
            create_agent_state_storage(agent, agent_session_namespace(paths) / "agents" / agent),
            ConversationSession(kind="agent", session_id=agent, owner_id=agent),
            RunRecord(run_id=run, status=RunStatus.completed, provider_calls=calls),
        )

    retain("research", "original", attempt, replace(attempt, provider_attempt_id="no-proof", codex_usage_scope=None))
    retain("research", "copy", attempt, replace(attempt, provider_attempt_id="api-fallback", provider="OpenAI"))
    home = user_codex_home(paths.storage_root, _ALICE, "fictional-work")
    manager = get_runtime_credentials_manager(paths)
    login = {"auth_mode": "chatgpt", "tokens": {"access_token": unsigned_jwt({"exp": 4102444800})}}
    write_codex_auth(home, login, credentials_manager=manager)
    key = normalize_codex_scope_key(home, codex_login_owner(codex_home=home, credentials_manager=manager))
    for point in expected["accounts"][0]["history"]:
        slot = "primary" if point["id"] == "five_hour" else "secondary"
        record_codex_headers(
            key,
            {
                f"x-codex-{slot}-used-percent": point["used_percent"],
                f"x-codex-{slot}-window-minutes": 300 if slot == "primary" else 10080,
                f"x-codex-{slot}-reset-at": shifted(point["resets_at"]).timestamp(),
            },
            now=shifted(point["observed_at"]),
        )
        point.update(
            observed_at=format_utc_iso(shifted(point["observed_at"])),
            resets_at=format_utc_iso(shifted(point["resets_at"])),
        )
    for window in expected["accounts"][0]["windows"]:
        window["resets_at"] = format_utc_iso(shifted(window["resets_at"]))
    expected["accounts"][0]["limits_observed_at"] = format_utc_iso(now)
    expected["accounts"][0]["by_day"][0]["label"] = (now - timedelta(days=1)).date().isoformat()

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=main.app), base_url=_ORIGIN) as client:
        headers = _bearer("@alicealias:example.org")
        response = await client.get(_CLIENT_PATH, headers=headers)
        assert response.status_code == 200
        assert not any(value in response.text for value in (str(home), scope, "dedup-id"))
        report = response.json()
        assert datetime.fromisoformat(report["as_of"]) >= now
        assert report["as_of"].endswith("Z")
        assert report["accounts"][0]["api_equivalent_usd_7d"] == pytest.approx(2.05)
        assert report == expected | {"as_of": report["as_of"]}
        disabled = True
        filtered = (await client.get(_CLIENT_PATH, headers=headers)).json()
        assert filtered["as_of"] == report["as_of"]
        [anonymous] = filtered["accounts"][0]["by_agent"]
        assert anonymous["label"] is None
        assert anonymous["tokens"] == 1_100_000
        disabled = False
        clock += provider_usage_scan.USAGE_SCAN_TTL_SECONDS

        retain(
            "hidden",
            "mixed",
            attempt,  # A copy in another source must not invent a responder attribution.
            replace(
                attempt,
                provider_attempt_id="unpriced",
                model_id="unpriced-codex",
                tokens=TokenCounts(input_tokens=8),
            ),
            replace(attempt, provider_attempt_id="no-report", tokens=None),
            replace(attempt, provider_attempt_id="tiered", tokens=TokenCounts(input_tokens=1_100_000)),
            replace(
                attempt,
                provider_attempt_id="zero",
                codex_usage_scope=user_codex_usage_scope(_ALICE, None),
                tokens=TokenCounts(),
            ),
        )
        partial = await client.get(_CLIENT_PATH, headers=headers)
        assert "Not Disclosed" not in partial.text
        assert "hidden" not in partial.text
        work, default = partial.json()["accounts"]
        assert work["api_equivalent_usd_7d"] == pytest.approx(6.45)
        assert work["incomplete"]
        assert work["reported_tokens_7d"] == 2_200_008
        assert next(entry for entry in work["by_model"] if entry["label"] == "unpriced-codex") == {
            "label": "unpriced-codex",
            "tokens": 8,
            "api_equivalent_usd": None,
            "incomplete": True,
        }
        [anonymous] = work["by_agent"]
        assert anonymous["label"] is None
        assert anonymous["tokens"] == 2_200_008
        assert default["reported_tokens_7d"] == 0
        assert default["api_equivalent_usd_7d"] == 0
        assert not default["incomplete"]
        bob = await client.get(_CLIENT_PATH, headers=_bearer(_BOB))
        assert all(row["reported_tokens_7d"] is None and not row["history"] for row in bob.json()["accounts"])
        legacy = await client.get(f"{_PATH}/codex/usage", headers=portal_headers["alice"])
        assert legacy.headers["cache-control"] == "private, no-store"
        assert set(legacy.json()[0]) == {
            "connection",
            "reported_tokens_7d",
            "windows",
            "limits_observed_at",
            "incomplete",
        }

        limit_store._clear()
        restarted = (await client.get(_CLIENT_PATH, headers=headers)).json()["accounts"][0]
        assert restarted["history"] == expected["accounts"][0]["history"]
        assert not restarted["windows"]
        assert restarted["limits_observed_at"] is None
        write_codex_auth(home, login, credentials_manager=manager)
        reconnected = (await client.get(_CLIENT_PATH, headers=headers)).json()["accounts"][0]
        assert reconnected["reported_tokens_7d"] == 2_200_008
        assert reconnected["history"] == []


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
        [flight] = codex_connections._IN_FLIGHT[asyncio.get_running_loop()].values()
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
async def test_client_codex_usage_delivers_completed_discovery_before_readmitting_sources(
    portal: tuple[RuntimePaths, dict[str, dict[str, str]]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    paths, _ = portal
    publish_api_payload(main.app, {"models": {"default": _CODEX}, "agents": {"research": {"display_name": "Research"}}})
    _retain_usage(paths, "research", tokens=13)
    release = Event()
    admitted = True
    discoveries = 0
    discover = provider_usage_scan.discover_requester_usage_sources

    def slow_discovery(
        *,
        requester_id: str,
        config: Config,
        runtime_paths: RuntimePaths,
    ) -> tuple[UsageStorageSource | UsageStorageDiagnostic, ...]:
        nonlocal discoveries
        discoveries += 1
        assert release.wait(timeout=10)
        return discover(requester_id=requester_id, config=config, runtime_paths=runtime_paths) if admitted else ()

    monkeypatch.setattr(provider_usage_scan, "discover_requester_usage_sources", slow_discovery)
    monkeypatch.setattr(codex_connections, "_WAIT_SECONDS", 0)
    headers = _bearer(_ALICE)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=main.app), base_url=_ORIGIN) as client:
        pending = (await client.get(_CLIENT_PATH, headers=headers)).json()
        assert pending["pending"] is True
        flights = codex_connections._IN_FLIGHT[asyncio.get_running_loop()]
        [flight] = flights.values()
        release.set()
        await asyncio.wait_for(asyncio.shield(flight), timeout=10)

        release.clear()
        try:
            completed = (await client.get(_CLIENT_PATH, headers=headers)).json()
            assert completed["pending"] is False
            assert completed["accounts"][0]["reported_tokens_7d"] == 13
            assert discoveries == 1
        finally:
            release.set()
            await asyncio.gather(*flights.values())

        # A new read validates admission again and drops the now-unadmitted cached rows.
        admitted = False
        monkeypatch.setattr(codex_connections, "_WAIT_SECONDS", 5)
        current = (await client.get(_CLIENT_PATH, headers=headers)).json()
        assert current["pending"] is False
        assert current["accounts"][0]["reported_tokens_7d"] is None
        assert discoveries == 2


@pytest.mark.asyncio
@pytest.mark.parametrize(("changed", "duration"), [("primary", 10080), ("secondary", 300)])
async def test_client_codex_usage_keeps_colliding_active_windows_and_history_separate(
    portal: tuple[RuntimePaths, dict[str, dict[str, str]]],
    changed: str,
    duration: int,
) -> None:
    paths, portal_headers = portal
    publish_api_payload(main.app, {"models": {"default": _CODEX, "work": _named("work")}})
    scope = _sign_in(paths, "work")
    hour = datetime.now(UTC).replace(minute=0, second=0, microsecond=0) - timedelta(hours=1)
    active = hour + timedelta(hours=3)
    kept, kept_id = ("secondary", "seven_day") if changed == "primary" else ("primary", "five_hour")
    for minute in range(2):
        seen = hour + timedelta(minutes=minute)
        record_codex_headers(
            scope,
            {f"x-codex-{kept}-used-percent": 20 + minute, f"x-codex-{kept}-reset-at": active.timestamp()},
            now=seen,
        )
        record_codex_headers(
            scope,
            {
                f"x-codex-{changed}-used-percent": 10 + minute,
                f"x-codex-{changed}-window-minutes": duration,
                f"x-codex-{changed}-reset-at": (active + timedelta(hours=1)).timestamp(),
            },
            now=seen,
        )
    headers = _bearer(_ALICE)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=main.app), base_url=_ORIGIN) as client:
        response = await client.get(_CLIENT_PATH, headers=headers)
        assert response.status_code == 200
        work, _ = response.json()["accounts"]
        assert {w["id"]: w["used_percent"] for w in work["windows"]} == {changed: 11, kept_id: 21}
        assert [p["used_percent"] for p in work["history"] if p["id"] == changed] == [10, 11]
        assert [p["used_percent"] for p in work["history"] if p["id"] == kept_id] == [20, 21]
        legacy = await client.get(f"{_PATH}/codex/usage", headers=portal_headers["alice"])
        legacy_work = next(row for row in legacy.json() if row["connection"] == "work")
        assert [w["id"] for w in legacy_work["windows"]] == [kept_id, kept_id]
        limit_store._clear()
        restarted = (await client.get(_CLIENT_PATH, headers=headers)).json()["accounts"][0]
        assert restarted["history"] == work["history"]
        assert restarted["windows"] == []


@pytest.mark.asyncio
@pytest.mark.usefixtures("enforce_turn_authorization")
async def test_client_codex_usage_does_not_group_responders_by_display_name(
    portal: tuple[RuntimePaths, dict[str, dict[str, str]]],
) -> None:
    paths, _ = portal
    visible = {"users": [_ALICE]}
    publish_api_payload(
        main.app,
        {
            "models": {"default": _CODEX},
            "agents": {
                "math": {"display_name": "Research", "access": visible},
                "science": {"display_name": "Research", "access": visible},
                "no_title": {"display_name": " ", "access": visible},
                "hidden": {"display_name": "Research", "access": {"users": [_BOB]}},
            },
        },
    )
    config = api_snapshot(main.app).runtime_config
    assert config is not None
    persist_offline_entity_accounts(config, paths)
    for agent, tokens in {"math": 10, "science": 20, "no_title": 30, "hidden": 40}.items():
        _retain_usage(paths, agent, tokens=tokens)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=main.app), base_url=_ORIGIN) as client:
        response = await client.get(_CLIENT_PATH, headers=_bearer(_ALICE))
    assert response.status_code == 200
    [account] = response.json()["accounts"]
    assert account["reported_tokens_7d"] == 100
    assert {row["label"]: row["tokens"] for row in account["by_agent"]} == {
        "Research (math)": 10,
        "Research (science)": 20,
        "no_title": 30,
        None: 40,
    }
