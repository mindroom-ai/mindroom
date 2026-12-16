"""The Connections portal authenticates each Codex model-account request and uses the canonical owner."""
# ruff: noqa: D103

from __future__ import annotations

import asyncio
import base64
import errno
import json
import time
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, Mock

import httpx
import pytest
from structlog.testing import capture_logs

from mindroom.api import config_lifecycle, main
from mindroom.api.client_sessions import client_session_store
from mindroom.config.main import Config
from mindroom.constants import agent_session_namespace
from mindroom.credentials.manager import get_runtime_credentials_manager
from mindroom.entity_resolution import persist_offline_entity_accounts
from mindroom.llm.messages import Message
from mindroom.llm.provider import ModelRequest, complete
from mindroom.llm.runs import RunRecord, RunStatus
from mindroom.llm.usage import ProviderCall, TokenCounts
from mindroom.providers.login_notices import disconnected_notice_sent, mark_disconnected_notice_sent
from mindroom.providers.openai.codex_auth import (
    codex_login_owner,
    shared_codex_home,
    user_codex_home,
    user_codex_usage_scope,
    write_codex_auth,
)
from mindroom.providers.openai.codex_login import CODEX_LOGINS
from mindroom.providers.pipeline import fallback, retry
from mindroom.providers.registry import _cooldown_key, build_model_provider
from mindroom.runtime_resolution import resolve_agent_storage
from mindroom.session_storage.agent_storage import create_agent_state_storage
from mindroom.session_storage.types import ConversationSession
from mindroom.tool_system.worker_routing import build_requester_execution_identity
from mindroom.usage import codex_connections, limit_store, provider_usage_scan
from mindroom.usage.limit_store import format_utc_iso, normalize_codex_scope_key, record_codex_headers
from tests.api.conftest import api_snapshot, publish_api_payload, trusted_upstream_env, trusted_upstream_headers
from tests.api.test_oauth_api import _runtime_paths
from tests.providers.openai_family_support import unsigned_jwt
from tests.runtime_fakes import bind_test_embedded_runtime
from tests.support.matrix_http import matrix_http_client, matrix_identity
from tests.support.sessions import persist_runs
from tests.test_codex_login import device_auth as device_auth  # noqa: PLC0414
from tests.test_codex_login import mock_auth as mock_auth  # noqa: PLC0414

if TYPE_CHECKING:
    from collections.abc import Iterator
    from os import stat_result

    from pydantic import TypeAdapter

    from mindroom.constants import RuntimePaths

_ORIGIN = "https://portal.example.org"
_PATH = "/api/connections/model-accounts"
_SHARED_PATH = "/api/model-accounts"
_CLIENT_PATH = "/api/client/codex-usage"
_ALICE = "@alice:example.org"
_BOB = "@bob:example.org"
_CAROL = "@carol:example.org"
_CODEX = {"provider": "codex", "id": "gpt-6.2-sol", "extra_kwargs": {"auth_scope": "user"}}
_SHARED_CODEX = {"provider": "codex", "id": "gpt-6.2-sol"}


def _named(slot: str) -> dict[str, object]:
    return {**_CODEX, "extra_kwargs": {"auth_scope": "user", "connection": slot}}


@pytest.fixture
def portal(tmp_path: Path) -> tuple[RuntimePaths, dict[str, dict[str, str]]]:
    """Publish a committed config for the mounted routes and mint signed upstream identities."""
    paths = _runtime_paths(
        tmp_path,
        {
            **trusted_upstream_env(),
            "MINDROOM_PUBLIC_URL": _ORIGIN,
            "CODEX_HOME": str(tmp_path / "host-codex"),
            "MINDROOM_CREDENTIALS_ENCRYPTION_KEY": base64.b64encode(b"p" * 32).decode(),
        },
    )
    main.initialize_api_app(main.app, paths)
    bind_test_embedded_runtime(main.app)
    headers = {
        name: trusted_upstream_headers(user_id=name, email=f"{name}@example.org", matrix_user_id=f"@{name}:example.org")
        | {"Origin": _ORIGIN}
        for name in ("alice", "alicealias", "bob", "carol")
    }
    return paths, headers


@pytest.mark.asyncio
async def test_shared_status_with_unresolvable_host_home(tmp_path: Path) -> None:
    paths = _runtime_paths(
        tmp_path,
        trusted_upstream_env() | {"CODEX_HOME": "~definitely_nonexistent_mindroom_user"},
    )
    main.initialize_api_app(main.app, paths)
    bind_test_embedded_runtime(main.app)
    publish_api_payload(main.app, {"administrators": [_ALICE]})
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=main.app), base_url=_ORIGIN) as client:
        response = await client.get(_SHARED_PATH, headers=trusted_upstream_headers())
    assert response.status_code == 200
    [account] = response.json()["accounts"]
    assert account["host_fallback_connected"] is False
    assert account["active_source"] == "none"


@pytest.mark.asyncio
async def test_broken_host_secret_file_does_not_hide_dashboard_status(tmp_path: Path) -> None:
    paths = _runtime_paths(
        tmp_path,
        trusted_upstream_env() | {"CODEX_HOME_FILE": "~definitely_nonexistent_mindroom_user/codex_home"},
    )
    write_codex_auth(
        shared_codex_home(paths.storage_root),
        {"auth_mode": "chatgpt", "tokens": {"access_token": unsigned_jwt({"exp": 4102444800})}},
        credentials_manager=get_runtime_credentials_manager(paths),
    )
    main.initialize_api_app(main.app, paths)
    bind_test_embedded_runtime(main.app)
    publish_api_payload(main.app, {"administrators": [_ALICE]})
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=main.app), base_url=_ORIGIN) as client:
        response = await client.get(_SHARED_PATH, headers=trusted_upstream_headers())
    assert response.status_code == 200
    [account] = response.json()["accounts"]
    assert account["connected"] is True
    assert account["active_source"] == "dashboard"
    assert account["host_fallback_connected"] is False


@pytest.mark.asyncio
async def test_personal_disconnect_reports_inaccessible_credentials(
    portal: tuple[RuntimePaths, dict[str, dict[str, str]]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    paths, headers = portal
    publish_api_payload(main.app, {"models": {"default": _CODEX}})
    disconnect = AsyncMock(side_effect=PermissionError(errno.EACCES, "Permission denied", "/private/auth.json"))
    monkeypatch.setattr(CODEX_LOGINS, "disconnect", disconnect)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=main.app), base_url=_ORIGIN) as client:
        response = await client.post(f"{_PATH}/codex/disconnect", headers=headers["alice"])
    disconnect.assert_awaited_once_with(paths, _ALICE, None)
    assert response.status_code == 503
    assert response.json() == {"detail": "Could not disconnect Codex."}
    assert response.headers["cache-control"] == "private, no-store"
    assert response.headers["referrer-policy"] == "no-referrer"


@pytest.mark.parametrize("deny_home", [True, False])
@pytest.mark.asyncio
async def test_shared_disconnect_reports_inaccessible_credentials(
    portal: tuple[RuntimePaths, dict[str, dict[str, str]]],
    monkeypatch: pytest.MonkeyPatch,
    *,
    deny_home: bool,
) -> None:
    paths, headers = portal
    publish_api_payload(main.app, {"administrators": [_ALICE]})
    home = shared_codex_home(paths.storage_root)
    auth_path = home / "auth.json"
    home.mkdir(parents=True)
    auth_path.write_bytes(b"stored credentials")
    denied = home if deny_home else auth_path
    original_stat = Path.stat

    def blocked_stat(path: Path, *, follow_symlinks: bool = True) -> stat_result:
        if path == denied:
            raise PermissionError(errno.EACCES, "Permission denied")
        return original_stat(path, follow_symlinks=follow_symlinks)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "stat", blocked_stat)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=main.app), base_url=_ORIGIN) as client:
            response = await client.post(f"{_SHARED_PATH}/codex/disconnect", headers=headers["alice"])
    assert response.status_code == 503
    assert auth_path.is_file()


@pytest.mark.asyncio
async def test_auth_and_no_configured_model_accounts(portal: tuple[RuntimePaths, dict[str, dict[str, str]]]) -> None:
    _, headers = portal
    publish_api_payload(main.app, {"models": {"default": {"provider": "codex", "id": "default"}}})
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=main.app), base_url=_ORIGIN) as client:
        unauthorized = await client.get(_PATH)
        assert unauthorized.status_code == 401
        assert "no-store" in unauthorized.headers["cache-control"]
        assert (await client.post(f"{_PATH}/codex/disconnect", json={})).status_code == 401
        response = await client.get(_PATH, headers=headers["alice"])
        assert response.json() == {"accounts": []}
        assert (await client.post(f"{_PATH}/codex/connect", headers=headers["alice"], json={})).status_code == 404


@pytest.mark.asyncio
@pytest.mark.usefixtures("device_auth")
async def test_real_portal_flow_keeps_challenges_and_credentials_on_the_canonical_owner(
    portal: tuple[RuntimePaths, dict[str, dict[str, str]]],
) -> None:
    paths, headers = portal
    root = paths.storage_root
    publish_api_payload(
        main.app,
        {
            "models": {"default": {**_CODEX, "display_name": "My Codex"}},
            "authorization": {"aliases": {_ALICE: ["@alicealias:example.org"]}},
        },
    )
    home = user_codex_home(root, _ALICE)
    tokens = {
        "access_token": unsigned_jwt({"exp": 4102444800}),
        "id_token": unsigned_jwt({"https://api.openai.com/auth": {"chatgpt_plan_type": "pro"}}),
    }
    write_codex_auth(
        home,
        {"auth_mode": "chatgpt", "tokens": tokens},
        credentials_manager=get_runtime_credentials_manager(paths),
    )
    auth_file = home / "auth.json"
    original = auth_file.read_bytes()
    mark_disconnected_notice_sent(root, _ALICE, "codex")
    mark_disconnected_notice_sent(root, _BOB, "codex")
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=main.app), base_url=_ORIGIN) as client:

        async def read(user: str) -> dict[str, object]:
            response = await client.get(_PATH, headers=headers[user])
            assert response.status_code == 200
            assert "no-store" in response.headers["cache-control"]
            return response.json()["accounts"][0]

        async def mutate(action: str, user: str, **updates: str) -> httpx.Response:
            return await client.post(f"{_PATH}/codex/{action}", headers=headers[user] | updates, json={})

        try:
            assert await read("alicealias") == {
                "provider": "codex",
                "display_name": "Codex (ChatGPT)",
                "models": ["My Codex"],
                "connected": True,
                "has_credentials": True,
                "plan_type": "pro",
                "challenge": None,
            }
            for action in ("connect", "cancel", "disconnect"):
                assert (await mutate(action, "alice", Origin="https://other.example.org")).status_code == 403
            started = await mutate("connect", "alicealias")
            assert started.status_code == 200
            assert "no-store" in started.headers["cache-control"]
            challenge = started.json()
            assert challenge["user_code"] == "TEST-CODE"
            assert "device_auth_id" not in challenge
            assert "test-device" not in started.text
            assert challenge["verification_url"] == "https://auth.openai.com/codex/device"
            assert (await read("alice"))["challenge"] == challenge
            bob = await read("bob")
            assert (bob["connected"], bob["challenge"]) == (False, None)
            assert not bob["has_credentials"]
            assert (await mutate("disconnect", "bob")).status_code == 204
            assert (await read("alice"))["challenge"] == challenge
            assert disconnected_notice_sent(root, _ALICE, "codex")
            assert (await mutate("cancel", "alice")).status_code == 204
            preserved = await read("alice")
            assert (preserved["connected"], preserved["challenge"]) == (True, None)
            assert auth_file.read_bytes() == original
            assert (await mutate("disconnect", "alicealias")).status_code == 204
            assert not (home / "auth.json").exists()
            assert not disconnected_notice_sent(root, _ALICE, "codex")
        finally:
            await CODEX_LOGINS.close_all()


@pytest.mark.asyncio
@pytest.mark.usefixtures("device_auth")
@pytest.mark.parametrize("pending", [False, True], ids=["stored-credentials", "pending-challenge"])
async def test_removing_last_user_model_keeps_account_cleanup_available(
    portal: tuple[RuntimePaths, dict[str, dict[str, str]]],
    *,
    pending: bool,
) -> None:
    paths, headers = portal
    publish_api_payload(main.app, {"models": {"default": _CODEX}})
    home = user_codex_home(paths.storage_root, _ALICE)
    auth_path = home / "auth.json"
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=main.app), base_url=_ORIGIN) as client:

        async def mutate(action: str) -> httpx.Response:
            return await client.post(f"{_PATH}/codex/{action}", headers=headers["alice"], json={})

        try:
            challenge = None
            if pending:
                started = await mutate("connect")
                assert started.status_code == 200
                challenge = started.json()
                assert challenge["status"] == "pending"
            else:
                write_codex_auth(
                    home,
                    {"auth_mode": "chatgpt", "tokens": {"access_token": unsigned_jwt({"exp": 4102444800})}},
                    credentials_manager=get_runtime_credentials_manager(paths),
                )

            publish_api_payload(main.app, {"models": {"default": _SHARED_CODEX}})
            status = await client.get(_PATH, headers=headers["alice"])
            assert status.status_code == 200
            [account] = status.json()["accounts"]
            assert account["models"] == []
            assert (account["connected"], account["has_credentials"]) == (not pending, not pending)
            assert account["challenge"] == challenge
            assert (await mutate("connect")).status_code == 404
            assert (await mutate("cancel" if pending else "disconnect")).status_code == 204
            assert not auth_path.exists()
            assert (await client.get(_PATH, headers=headers["alice"])).json() == {"accounts": []}
        finally:
            await CODEX_LOGINS.close_all()


@pytest.mark.asyncio
@pytest.mark.parametrize("rotated", [False, True], ids=["enabled", "rotated"])
async def test_disconnect_removes_an_unreadable_login(
    tmp_path: Path,
    portal: tuple[RuntimePaths, dict[str, dict[str, str]]],
    *,
    rotated: bool,
) -> None:
    paths, headers = portal
    publish_api_payload(main.app, {"models": {"default": _CODEX}})
    previous_paths = _runtime_paths(
        tmp_path,
        {"MINDROOM_CREDENTIALS_ENCRYPTION_KEY": base64.b64encode(b"o" * 32).decode()},
    )
    home = user_codex_home(paths.storage_root, _ALICE)
    write_codex_auth(
        home,
        {"auth_mode": "chatgpt", "tokens": {"access_token": unsigned_jwt({"exp": 4102444800})}},
        credentials_manager=get_runtime_credentials_manager(previous_paths) if rotated else None,
    )
    auth_path = home / "auth.json"
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=main.app), base_url=_ORIGIN) as client:
        status = await client.get(_PATH, headers=headers["alice"])
        assert status.status_code == 200
        [account] = status.json()["accounts"]
        assert (account["connected"], account["has_credentials"]) == (False, True)
        assert auth_path.is_file()
        assert (await client.post(f"{_PATH}/codex/disconnect", headers=headers["alice"], json={})).status_code == 204
        assert not auth_path.exists()
        status = await client.get(_PATH, headers=headers["alice"])
        assert not status.json()["accounts"][0]["has_credentials"]


@pytest.mark.asyncio
@pytest.mark.parametrize("slot", [None, "work"])
async def test_connect_replaces_unreadable_plaintext_with_encrypted_login(
    portal: tuple[RuntimePaths, dict[str, dict[str, str]]],
    device_auth: tuple[asyncio.Event, list[httpx.AsyncClient]],
    slot: str | None,
) -> None:
    paths, headers = portal
    root = paths.storage_root
    publish_api_payload(main.app, {"models": {"default": _CODEX if slot is None else _named(slot)}})
    home = user_codex_home(root, _ALICE, slot)
    endpoint = f"{_PATH}/codex/{slot}/connect" if slot else f"{_PATH}/codex/connect"
    write_codex_auth(home, {"auth_mode": "chatgpt", "tokens": {"access_token": unsigned_jwt({"exp": 4102444800})}})
    mark_disconnected_notice_sent(root, _ALICE, "codex", slot)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=main.app), base_url=_ORIGIN) as client:
        try:
            status = await client.get(_PATH, headers=headers["alice"])
            assert status.status_code == 200
            assert not status.json()["accounts"][0]["connected"]
            started = await client.post(endpoint, headers=headers["alice"], json={})
            assert started.status_code == 200
            device_auth[0].set()
            async with asyncio.timeout(5):
                while True:
                    status = await client.get(_PATH, headers=headers["alice"])
                    assert status.status_code == 200
                    account = status.json()["accounts"][0]
                    if account["challenge"]["status"] != "pending":
                        break
                    await asyncio.sleep(0.01)
            assert account["connected"]
            assert account["challenge"]["status"] == "completed"
            assert account["challenge"]["user_code"] == ""
            published = (home / "auth.json").read_bytes()
            assert published.startswith(b"MINDROOM-CREDENTIALS-V1\n")
            assert b"new-access" not in published
            assert b"new-refresh" not in published
            assert not disconnected_notice_sent(root, _ALICE, "codex", slot)
        finally:
            await CODEX_LOGINS.close_all()


@pytest.mark.asyncio
@pytest.mark.parametrize("new_owner", [None, _BOB], ids=["removed", "reassigned"])
async def test_alias_revoked_during_named_reconnect_leaves_saved_login(
    portal: tuple[RuntimePaths, dict[str, dict[str, str]]],
    device_auth: tuple[asyncio.Event, list[httpx.AsyncClient]],
    new_owner: str | None,
) -> None:
    paths, headers = portal
    alias = "@alicealias:example.org"
    models = {"default": _named("work")}
    publish_api_payload(main.app, {"models": models, "authorization": {"aliases": {_ALICE: [alias]}}})
    manager = get_runtime_credentials_manager(paths)
    home = user_codex_home(paths.storage_root, _ALICE, "work")
    write_codex_auth(
        home,
        {"auth_mode": "chatgpt", "tokens": {"access_token": unsigned_jwt({"exp": 4102444800})}},
        credentials_manager=manager,
    )
    original = codex_login_owner(codex_home=home, credentials_manager=manager)
    assert original is not None

    try:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=main.app), base_url=_ORIGIN) as client:
            started = await client.post(f"{_PATH}/codex/work/connect", headers=headers["alicealias"], json={})
            assert started.status_code == 200
            assert started.json()["status"] == "pending"
            aliases = {new_owner: [alias]} if new_owner is not None else {}
            publish_api_payload(main.app, {"models": models, "authorization": {"aliases": aliases}})
            device_auth[0].set()
            async with asyncio.timeout(5):
                while True:
                    status = await client.get(_PATH, headers=headers["alice"])
                    assert status.status_code == 200
                    [account] = status.json()["accounts"]
                    challenge = account["challenge"] or {}
                    if challenge.get("status") != "pending":
                        break
                    await asyncio.sleep(0.01)
            assert account["connected"]
            assert codex_login_owner(codex_home=home, credentials_manager=manager) == original
            assert challenge.get("status") != "completed"
    finally:
        await CODEX_LOGINS.close_all()


@pytest.mark.asyncio
@pytest.mark.parametrize("slot", [None, "work"])
@pytest.mark.parametrize(
    ("failure", "rejected"),
    [
        pytest.param(httpx.Response(400, json={"error": "invalid_grant"}), True, id="invalid-grant"),
        pytest.param(httpx.Response(400, json={"error": "invalid_request"}), False, id="invalid-request"),
        pytest.param(httpx.Response(401), True, id="unauthorized"),
        pytest.param(httpx.Response(503), False, id="unavailable"),
        pytest.param(httpx.ReadTimeout, False, id="timeout"),
        pytest.param(httpx.ConnectError, False, id="connect-error"),
    ],
)
async def test_portal_distinguishes_rejected_login_from_refresh_outage(
    portal: tuple[RuntimePaths, dict[str, dict[str, str]]],
    monkeypatch: pytest.MonkeyPatch,
    failure: httpx.Response | type[httpx.HTTPError],
    rejected: bool,
    slot: str | None,
) -> None:
    paths, headers = portal
    config = Config.model_validate(
        {
            "models": {
                "default": {**(_CODEX if slot is None else _named(slot)), "fallbacks": ["backup"]},
                "backup": {"provider": "synthetic", "id": "backup", "extra_kwargs": {"chars_per_second": 0}},
            },
        },
    )
    publish_api_payload(main.app, config.model_dump(mode="json"))
    home = user_codex_home(paths.storage_root, _ALICE, slot)
    write_codex_auth(
        home,
        {"auth_mode": "chatgpt", "tokens": {"access_token": unsigned_jwt({"exp": 1}), "refresh_token": "saved"}},
        credentials_manager=get_runtime_credentials_manager(paths),
    )
    auth_file = home / "auth.json"
    original = auth_file.read_bytes()

    # Every case must attempt the primary, even if another case left this account on cooldown.
    monkeypatch.setattr(fallback, "_COOLDOWN_UNTIL", {})
    # Exercise the normal retry path without waiting for backoff.
    monkeypatch.setattr(retry, "_retry_delay_seconds", lambda _attempt: 0.0)
    refresh = (
        Mock(return_value=failure)
        if isinstance(failure, httpx.Response)
        else Mock(side_effect=failure("refresh transport error"))
    )
    monkeypatch.setattr(httpx, "post", refresh)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=main.app), base_url=_ORIGIN) as client:

        async def connected() -> bool:
            response = await client.get(_PATH, headers=headers["alice"])
            assert response.status_code == 200
            return response.json()["accounts"][0]["connected"]

        assert await connected()
        identity = build_requester_execution_identity(agent_name="agent", runtime_paths=paths, requester_id=_ALICE)
        provider = build_model_provider(config, paths, execution_identity=identity)
        turn = await complete(provider, ModelRequest(messages=(Message(role="user", content="Hello"),)))
        assert turn.message.meta.fallback_model == "backup"
        assert refresh.call_count == (1 if rejected else 1 + retry._MAX_TRANSIENT_RETRIES)
        if rejected:
            assert not await connected()
            assert not auth_file.exists()
        else:
            assert await connected()
            assert auth_file.read_bytes() == original


@pytest.mark.asyncio
async def test_shared_accounts_require_dashboard_admin_and_reject_overrides(
    portal: tuple[RuntimePaths, dict[str, dict[str, str]]],
) -> None:
    _, headers = portal
    publish_api_payload(main.app, {"administrators": [_ALICE]})
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=main.app), base_url=_ORIGIN) as client:
        for method, path in [
            ("GET", _SHARED_PATH),
            *(("POST", f"{_SHARED_PATH}/codex/{action}") for action in ("connect", "cancel", "disconnect")),
        ]:
            for auth, suffix, code in (
                ({}, "", 401),
                (headers["bob"], "", 403),
                (headers["alice"], "?user_id=bob", 400),
            ):
                response = await client.request(method, path + suffix, headers=auth)
                assert response.status_code == code
                assert response.headers["cache-control"] == "private, no-store"
                assert response.headers["referrer-policy"] == "no-referrer"
            if method == "POST":
                invalid = await client.post(path, json={"codex_home": "/not-accepted"}, headers=headers["alice"])
                assert invalid.status_code == 422
                assert invalid.headers["cache-control"] == "private, no-store"
                wrong_origin = await client.post(path, headers=headers["alice"] | {"Origin": "https://other.example"})
                assert wrong_origin.status_code == 403


@pytest.mark.asyncio
async def test_shared_device_flow_preserves_host_and_personal_logins_and_cooldowns(  # noqa: PLR0915 - one end-to-end flow
    portal: tuple[RuntimePaths, dict[str, dict[str, str]]],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    device_auth: tuple[asyncio.Event, list[httpx.AsyncClient]],
) -> None:
    paths, headers = portal
    root = paths.storage_root
    publish_api_payload(main.app, {"administrators": [_ALICE]})
    host = tmp_path / "host-codex"
    personal = user_codex_home(root, _ALICE)
    dashboard = shared_codex_home(root)
    auth_file = dashboard / "auth.json"
    payload = {
        "auth_mode": "chatgpt",
        "tokens": {
            "access_token": unsigned_jwt({"exp": 4102444800}),
            "id_token": unsigned_jwt({"https://api.openai.com/auth": {"chatgpt_plan_type": "pro"}}),
        },
    }
    write_codex_auth(host, payload)
    write_codex_auth(personal, payload, credentials_manager=get_runtime_credentials_manager(paths))
    host_saved, personal_saved = (home.joinpath("auth.json").read_bytes() for home in (host, personal))
    mark_disconnected_notice_sent(root, _ALICE, "codex")
    models = {
        "default": _SHARED_CODEX | {"provider": "openai_codex", "display_name": "Shared Sol"},
        "personal": _CODEX,
        "override": _SHARED_CODEX | {"extra_kwargs": {"codex_home": str(host)}},
        "invalid": _SHARED_CODEX | {"extra_kwargs": {"codex_home": 123}},
        "proxy": _SHARED_CODEX | {"extra_kwargs": {"client_params": {"base_url": "https://proxy.example/codex"}}},
    }
    config = Config.model_validate({"models": models})
    scopes = {name: _cooldown_key(config, name, runtime_paths=paths) for name in models}
    assert scopes["default"].endswith(":codex:shared")
    assert not scopes["proxy"].endswith(":codex:shared")
    assert not scopes["invalid"].endswith(":codex:shared")
    for key in scopes.values():
        monkeypatch.setitem(fallback._COOLDOWN_UNTIL, key, 3.0)

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=main.app),
        base_url=_ORIGIN,
        headers=headers["alice"],
    ) as client:

        async def read() -> dict[str, object]:
            response = await client.get(_SHARED_PATH)
            assert response.status_code == 200
            assert response.headers["cache-control"] == "private, no-store"
            [entry] = response.json()["accounts"]
            return entry

        async def mutate(action: str) -> httpx.Response:
            return await client.post(f"{_SHARED_PATH}/codex/{action}")

        try:
            assert await read() == {
                "provider": "codex",
                "display_name": "Codex (ChatGPT)",
                "models": [],
                "connected": False,
                "has_credentials": False,
                "plan_type": None,
                "host_fallback_connected": True,
                "host_fallback_plan_type": "pro",
                "active_source": "host",
                "challenge": None,
            }
            started = await mutate("connect")  # Pre-connect with no model configured.
            assert started.status_code == 200
            challenge = started.json()
            assert set(challenge) == {"login_id", "verification_url", "user_code", "expires_at", "status", "error"}
            assert challenge["verification_url"] == "https://auth.openai.com/codex/device"
            assert (await mutate("connect")).json() == challenge
            assert (await read())["challenge"] == challenge
            assert (await mutate("cancel")).status_code == 204
            assert (await read())["challenge"] is None
            assert not auth_file.exists()

            dashboard.mkdir(parents=True, exist_ok=True)
            auth_file.write_bytes(b"corrupt")
            publish_api_payload(main.app, {"administrators": [_ALICE], "models": models})
            entry = await read()
            assert entry["models"] == ["Shared Sol"]
            assert (entry["active_source"], entry["has_credentials"], entry["connected"]) == ("dashboard", True, False)
            assert (await mutate("connect")).status_code == 200
            assert (await mutate("cancel")).status_code == 204
            assert auth_file.read_bytes() == b"corrupt"
            assert (await mutate("connect")).status_code == 200
            device_auth[0].set()
            async with asyncio.timeout(5):
                while not (entry := await read())["connected"]:
                    pass  # Each snapshot reads off-loop, and the device transport is controlled by the test.
            assert entry["active_source"] == "dashboard"
            assert auth_file.read_bytes().startswith(b"MINDROOM-CREDENTIALS-V1\n")
            assert scopes["default"] not in fallback._COOLDOWN_UNTIL
            assert scopes["proxy"] in fallback._COOLDOWN_UNTIL
            monkeypatch.setitem(fallback._COOLDOWN_UNTIL, scopes["default"], 3.0)
            assert (await mutate("disconnect")).status_code == 204
            assert scopes["default"] not in fallback._COOLDOWN_UNTIL
            assert all(
                scopes[name] in fallback._COOLDOWN_UNTIL for name in ("personal", "override", "invalid", "proxy")
            )
            assert (await read())["active_source"] == "host"
            assert not auth_file.exists()
            assert host.joinpath("auth.json").read_bytes() == host_saved
            assert personal.joinpath("auth.json").read_bytes() == personal_saved
            assert disconnected_notice_sent(root, _ALICE, "codex")
        finally:
            await CODEX_LOGINS.close_all()


@pytest.mark.parametrize("next_step", ["complete", "snapshot", "connect"])
@pytest.mark.asyncio
async def test_shared_challenge_is_invalidated_when_its_admin_is_revoked(
    portal: tuple[RuntimePaths, dict[str, dict[str, str]]],
    device_auth: tuple[asyncio.Event, list[httpx.AsyncClient]],
    next_step: str,
) -> None:
    paths, headers = portal
    root = paths.storage_root
    connect = f"{_SHARED_PATH}/codex/connect"
    publish_api_payload(main.app, {"administrators": [_ALICE, _CAROL]})
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=main.app), base_url=_ORIGIN) as client:
        try:
            old = await client.post(connect, headers=headers["alice"])
            assert old.status_code == 200
            [login] = CODEX_LOGINS._active.values()
            paths.config_path.write_text(f"administrators: ['{_CAROL}']\n", encoding="utf-8")
            assert config_lifecycle.load_config_into_app(paths, main.app).loaded
            assert (await client.get(_SHARED_PATH, headers=headers["alice"])).status_code == 403
            assert (await client.post(connect, headers=headers["alice"])).status_code == 403

            if next_step == "complete":
                # Let the exchange finish untouched, so a GET cannot hide a missing publication check.
                device_auth[0].set()
                assert await asyncio.wait_for(login.task, timeout=5) == "failed"
            if next_step != "connect":
                response = await client.get(_SHARED_PATH, headers=headers["carol"])
                assert response.status_code == 200
                assert response.json()["accounts"][0]["challenge"] is None
                assert not (shared_codex_home(root) / "auth.json").exists()

            fresh = await client.post(connect, headers=headers["carol"])
            assert fresh.status_code == 200
            assert fresh.json()["login_id"] != old.json()["login_id"]
            if next_step != "complete":
                assert login.task.cancelled()
                assert not (shared_codex_home(root) / "auth.json").exists()
        finally:
            await CODEX_LOGINS.close_all()


@pytest.mark.parametrize(
    ("connections_agent", "matrix_user_id", "expected"),
    [("", None, 200), ("personal", None, 403), ("", _BOB, 403), ("personal", _ALICE, 200)],
)
@pytest.mark.asyncio
async def test_trusted_upstream_dashboard_operator_policy(
    tmp_path: Path,
    connections_agent: str,
    matrix_user_id: str | None,
    expected: int,
) -> None:
    paths = _runtime_paths(
        tmp_path,
        {
            **trusted_upstream_env(
                matrix_user_id_claim="matrix_user_id" if matrix_user_id else None,
                user_id_claim=None,
            ),
            "MINDROOM_CONNECTIONS_AGENT": connections_agent,
            "CODEX_HOME": str(tmp_path / "host-codex"),
        },
    )
    main.initialize_api_app(main.app, paths)
    bind_test_embedded_runtime(main.app)
    publish_api_payload(main.app, {"administrators": [_ALICE]})
    headers = trusted_upstream_headers(email="operator@example.org", matrix_user_id=matrix_user_id)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=main.app), base_url=_ORIGIN) as client:
        assert (await client.get(_SHARED_PATH, headers=headers)).status_code == expected


@pytest.mark.asyncio
@pytest.mark.usefixtures("device_auth")
async def test_named_rows_and_removed_slots_are_isolated(
    portal: tuple[RuntimePaths, dict[str, dict[str, str]]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    paths, headers = portal
    work, personal = _named("work"), _named("personal")
    config = Config.model_validate({"models": {"default": work, "alias": work, "personal": personal}})
    publish_api_payload(main.app, config.model_dump(mode="json"))
    identity = build_requester_execution_identity(agent_name="agent", runtime_paths=paths, requester_id=_ALICE)
    keys = [
        _cooldown_key(config, name, runtime_paths=paths, execution_identity=identity)
        for name in ("default", "personal")
    ]
    for key, slot in zip(keys, ("work", "personal"), strict=True):
        monkeypatch.setitem(fallback._COOLDOWN_UNTIL, key, time.monotonic() + 60)
        mark_disconnected_notice_sent(paths.storage_root, _ALICE, "codex", slot)
    auth = {"auth_mode": "chatgpt", "tokens": {"access_token": unsigned_jwt({"exp": 4102444800})}}
    for user_id, slot in ((_ALICE, "work"), (_BOB, "personal")):
        write_codex_auth(
            user_codex_home(paths.storage_root, user_id, slot),
            auth,
            credentials_manager=get_runtime_credentials_manager(paths),
        )
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=main.app), base_url=_ORIGIN) as client:

        async def rows(who: str) -> dict[str, dict]:
            response = await client.get(_PATH, headers=headers[who])
            assert response.status_code == 200
            return {row["connection"]: row for row in response.json()["accounts"]}

        alice, bob = await rows("alice"), await rows("bob")
        assert alice["work"]["models"] == ["default", "alias"]
        assert alice["work"]["connected"]
        assert not alice["personal"]["connected"]
        assert bob["personal"]["connected"]
        assert not bob["work"]["connected"]
        for slot in ("work", "personal"):
            assert (await client.post(f"{_PATH}/codex/{slot}/connect", headers=headers["alice"])).status_code == 200
        assert (await client.post(f"{_PATH}/codex/work/cancel", headers=headers["alice"])).status_code == 204
        running = await rows("alice")
        assert running["work"]["challenge"] is None
        assert running["work"]["connected"]
        assert running["personal"]["challenge"]["status"] == "pending"
        publish_api_payload(main.app, {"models": {"default": personal}})
        stale = await rows("alice")
        assert stale["work"]["models"] == []
        assert stale["work"]["connected"]
        assert (await client.post(f"{_PATH}/codex/work/connect", headers=headers["alice"])).status_code == 404
        assert (await client.post(f"{_PATH}/codex/default/disconnect", headers=headers["alice"])).status_code == 404
        assert (await client.post(f"{_PATH}/codex/work/disconnect", headers=headers["alice"])).status_code == 204
        assert "work" not in await rows("alice")
        assert keys[0] not in fallback._COOLDOWN_UNTIL
        assert keys[1] in fallback._COOLDOWN_UNTIL
        assert not disconnected_notice_sent(paths.storage_root, _ALICE, "codex", "work")
        assert disconnected_notice_sent(paths.storage_root, _ALICE, "codex", "personal")
        assert (await rows("alice"))["personal"]["challenge"]["status"] == "pending"
        assert (await rows("bob"))["personal"]["connected"]
        assert (await client.post(f"{_PATH}/codex/personal/cancel", headers=headers["alice"])).status_code == 204


@pytest.mark.asyncio
@pytest.mark.usefixtures("device_auth")
async def test_connection_listing_failure_keeps_default_configured_and_pending_rows(
    portal: tuple[RuntimePaths, dict[str, dict[str, str]]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    paths, headers = portal
    models = {"default": _CODEX, "personal": _named("personal")}
    publish_api_payload(main.app, {"models": models | {"work": _named("work")}})
    default_home = user_codex_home(paths.storage_root, _ALICE)
    write_codex_auth(
        default_home,
        {"auth_mode": "chatgpt", "tokens": {"access_token": unsigned_jwt({"exp": 4102444800})}},
        credentials_manager=get_runtime_credentials_manager(paths),
    )
    iterdir = Path.iterdir

    def blocked(path: Path) -> Iterator[Path]:
        if path == default_home / "connections":
            raise PermissionError(errno.EACCES, "cannot list directory", str(path))
        return iterdir(path)

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=main.app), base_url=_ORIGIN) as client:
        started = await client.post(f"{_PATH}/codex/work/connect", headers=headers["alice"])
        assert started.status_code == 200
        try:
            monkeypatch.setattr(Path, "iterdir", blocked)
            with capture_logs() as logs:
                response = await client.get(_PATH, headers=headers["alice"])
            [warning] = [event for event in logs if event["event"] == "codex_connection_discovery_failed"]
            assert warning["error_type"] == "PermissionError"
            assert str(default_home) not in repr(warning)
            assert response.status_code == 200
            rows = {row.get("connection"): row for row in response.json()["accounts"]}
            assert rows[None]["connected"]
            assert rows["personal"]["models"] == ["personal"]
            assert rows["work"]["models"] == ["work"]
            assert rows["work"]["challenge"]["status"] == "pending"
        finally:
            await CODEX_LOGINS.close_all()


@pytest.mark.asyncio
async def test_model_usage_marks_unreadable_sources_without_disclosing_them(
    portal: tuple[RuntimePaths, dict[str, dict[str, str]]],
) -> None:
    paths, headers = portal
    publish_api_payload(
        main.app,
        {
            "models": {"default": _CODEX, "work": _named("work")},
            "agents": {name: {"display_name": name, "model": "work"} for name in ("ok", "broken")},
        },
    )
    now = time.time()
    root = agent_session_namespace(paths) / "agents"
    persist_runs(
        create_agent_state_storage("ok", root / "ok"),
        ConversationSession(kind="agent", session_id="usage", owner_id="ok"),
        RunRecord(
            run_id="reported",
            status=RunStatus.completed,
            provider_calls=(
                ProviderCall(
                    provider_attempt_id="attempt",
                    provider="OpenAI Codex",
                    model_id="gpt-6.2-sol",
                    started_at=now,
                    duration_ms=1,
                    outcome="completed",
                    tokens=TokenCounts(total_tokens=8),
                    codex_usage_scope=user_codex_usage_scope(_ALICE, "work"),
                ),
            ),
        ),
    )
    broken = root / "broken" / "sessions" / "broken.db"
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=main.app), base_url=_ORIGIN) as client:
        endpoint = f"{_PATH}/codex/usage"
        absent = await client.get(endpoint, headers=headers["alice"])
        assert absent.status_code == 200
        assert not any(row["incomplete"] for row in absent.json())

        broken.parent.mkdir(parents=True)
        broken.write_bytes(b"this is not a SQLite database")
        partial = await client.get(endpoint, headers=headers["alice"])
        assert partial.status_code == 200
        assert str(broken) not in partial.text
        assert "broken" not in partial.text
        assert {row["connection"]: (row["reported_tokens_7d"], row["incomplete"]) for row in partial.json()} == {
            None: (None, True),
            "work": (8, True),
        }
        override = await client.post(f"{_PATH}/codex/disconnect?connection=work", headers=headers["alice"])
        assert override.status_code == 400


@pytest.mark.asyncio
@pytest.mark.parametrize("secondary_reset", [None, -300], ids=["no-reset", "expired-reset"])
async def test_usage_only_reads_owned_attempt_proofs_and_current_limits(  # noqa: PLR0915 - exercise both private reads
    portal: tuple[RuntimePaths, dict[str, dict[str, str]]],
    secondary_reset: int | None,
) -> None:
    paths, headers = portal
    payload = {
        "models": {"default": _CODEX, "work": _named("work"), "personal": _named("personal")},
        "agents": {
            "code": {"display_name": "Code", "model": "work"},
            "private_code": {"display_name": "Private code", "model": "work", "private": {"per": "user"}},
        },
        "authorization": {"aliases": {_ALICE: ["@alicealias:example.org"]}},
    }
    publish_api_payload(main.app, payload)
    now = time.time()
    usage_scope = user_codex_usage_scope(_ALICE, "work")
    work = ProviderCall(
        provider_attempt_id="work-1",
        provider="OpenAI Codex",
        model_id="gpt-6.2-sol",
        started_at=now - 30,
        duration_ms=10,
        outcome="completed",
        tokens=TokenCounts(total_tokens=12),
        codex_usage_scope=usage_scope,
    )
    calls = (
        work,
        replace(
            work,
            provider_attempt_id="personal-1",
            codex_usage_scope=user_codex_usage_scope(_ALICE, "personal"),
            tokens=TokenCounts(total_tokens=3),
        ),
        replace(
            work,
            provider_attempt_id="bob-1",
            codex_usage_scope=user_codex_usage_scope(_BOB, "work"),
            tokens=TokenCounts(total_tokens=55),
        ),
        replace(work, provider_attempt_id="api-1", provider="OpenAI", tokens=TokenCounts(total_tokens=41)),
        replace(work, provider_attempt_id="aged-1", started_at=now - 8 * 86400),
        replace(work, provider_attempt_id="legacy-1", codex_usage_scope=None),
    )
    storage = create_agent_state_storage("code", agent_session_namespace(paths) / "agents" / "code")
    persist_runs(
        storage,
        ConversationSession(kind="agent", session_id="session-1", owner_id="code"),
        RunRecord(run_id="original", provider_calls=calls, status=RunStatus.completed),
        RunRecord(run_id="continued", provider_calls=(work,), status=RunStatus.completed),
    )
    config = api_snapshot(main.app).runtime_config
    assert config is not None
    alias_identity = build_requester_execution_identity(
        agent_name="private_code",
        runtime_paths=paths,
        requester_id="@alicealias:example.org",
    )
    private = resolve_agent_storage("private_code", config, paths, alias_identity)
    private_store = create_agent_state_storage("private_code", private.session_state_root)
    private_calls = (
        replace(work, provider_attempt_id="alias-private", tokens=TokenCounts(total_tokens=2)),
        # Even a mismatched record must not let Bob read a private store that belongs to Alice's alias.
        replace(calls[2], provider_attempt_id="wrong-private-owner"),
    )
    persist_runs(
        private_store,
        ConversationSession(kind="agent", session_id="private-session", owner_id="private_code"),
        RunRecord(run_id="alias-work", provider_calls=private_calls, status=RunStatus.completed),
    )
    manager = get_runtime_credentials_manager(paths)
    home = user_codex_home(paths.storage_root, _ALICE, "work")
    login = {"auth_mode": "chatgpt", "tokens": {"access_token": unsigned_jwt({"exp": 4102444800})}}
    write_codex_auth(home, login, credentials_manager=manager)
    key = normalize_codex_scope_key(home, codex_login_owner(codex_home=home, credentials_manager=manager))
    record_codex_headers(
        key,
        {
            "x-codex-primary-used-percent": "25",
            "x-codex-primary-reset-at": str(now + 300),
            "x-codex-secondary-used-percent": "80",
            **({"x-codex-secondary-reset-at": str(now + secondary_reset)} if secondary_reset is not None else {}),
        },
    )
    endpoint = f"{_PATH}/codex/usage"
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=main.app), base_url=_ORIGIN) as client:

        async def read(who: str) -> dict[str | None, dict]:
            response = await client.get(endpoint, headers=headers[who])
            assert response.status_code == 200
            assert response.headers["cache-control"] == "private, no-store"
            assert str(home) not in response.text
            assert usage_scope not in response.text
            return {entry["connection"]: entry for entry in response.json()}

        assert (await client.get(endpoint)).status_code == 401
        assert (await client.get(endpoint, params={"user_id": _BOB}, headers=headers["alice"])).status_code == 400
        alice, bob = await read("alicealias"), await read("bob")
        for owner, expected in (("@alicealias:example.org", alice), (_BOB, bob)):
            token = client_session_store(main.app).create(owner).token
            report = await client.get(_CLIENT_PATH, headers={"Authorization": f"Bearer {token}"})
            assert {row["connection"]: row["reported_tokens_7d"] for row in report.json()["accounts"]} == {
                slot: row["reported_tokens_7d"] for slot, row in expected.items()
            }
        assert {slot: row["reported_tokens_7d"] for slot, row in alice.items()} == {
            None: None,
            "work": 14,
            "personal": 3,
        }
        assert {slot: row["reported_tokens_7d"] for slot, row in bob.items()} == {
            None: None,
            "work": 55,
            "personal": None,
        }
        [window] = alice["work"]["windows"]
        assert window["used_percent"] == 25
        assert bob["work"]["windows"] == []
        assert alice["personal"]["windows"] == []
        write_codex_auth(home, login, credentials_manager=manager)
        assert (await read("alice"))["work"]["windows"] == []

        # Removing an agent hides its reports without deleting any retained sessions or changing the login.
        publish_api_payload(main.app, payload | {"agents": {"code": payload["agents"]["code"]}})
        assert (await read("alicealias"))["work"]["reported_tokens_7d"] == 12
        publish_api_payload(main.app, payload | {"agents": {}})
        assert (await read("alice"))["work"]["reported_tokens_7d"] is None
        assert (await read("bob"))["work"]["reported_tokens_7d"] is None
        publish_api_payload(main.app, payload)
        assert (await read("alicealias"))["work"]["reported_tokens_7d"] == 14
        assert (await read("bob"))["work"]["reported_tokens_7d"] == 55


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
    headers = {"Authorization": f"Bearer {client_session_store(main.app).create(_ALICE).token}"}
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

    def bearer(user_id: str) -> dict[str, str]:
        return {"Authorization": f"Bearer {client_session_store(main.app).create(user_id).token}"}

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=main.app), base_url=_ORIGIN) as client:
        headers = bearer("@alicealias:example.org")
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
        bob = await client.get(_CLIENT_PATH, headers=bearer(_BOB))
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
    home = user_codex_home(paths.storage_root, _ALICE, "work")
    manager = get_runtime_credentials_manager(paths)
    write_codex_auth(
        home,
        {"auth_mode": "chatgpt", "tokens": {"access_token": unsigned_jwt({"exp": 4102444800})}},
        credentials_manager=manager,
    )
    scope = normalize_codex_scope_key(home, codex_login_owner(codex_home=home, credentials_manager=manager))
    record_codex_headers(scope, {"x-codex-primary-used-percent": 12, "x-codex-primary-reset-after-seconds": 600})
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=main.app), base_url=_ORIGIN) as client:
        alice, aliased = [
            {"Authorization": f"Bearer {client_session_store(main.app).create(user_id).token}"}
            for user_id in (_ALICE, alias)
        ]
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
