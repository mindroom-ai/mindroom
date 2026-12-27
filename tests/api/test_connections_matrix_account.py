"""Personal Matrix sign-in against a fake homeserver, through the actual portal and tool."""
# ruff: noqa: D103, S105

from __future__ import annotations

import asyncio
import base64
import json
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
import pytest_asyncio
from aiohttp import web

from mindroom.agent_reply_membership import (
    AgentReplyMembershipIndex,
    _agent_reply_membership_policy_signature,
    _AgentReplyMembershipSnapshot,
    _GrantRoomMembership,
)
from mindroom.api import main
from mindroom.api.auth import CONNECTIONS_USER_HEADER
from mindroom.api.connections_session_cookie import connections_session_cookie, issue_connections_session
from mindroom.constants import AGENT_AUTHORED_KEY
from mindroom.custom_tools.matrix_user import MatrixUserTools
from mindroom.entity_resolution import current_entity_id
from mindroom.matrix import account_login, account_oauth
from mindroom.orchestrator import _finish_runtime_shutdown, _MultiAgentOrchestrator
from mindroom.runtime_shutdown import close_at_process_shutdown
from tests.api.conftest import api_snapshot, publish_api_payload, trusted_upstream_env, trusted_upstream_headers
from tests.api.test_oauth_api import _runtime_paths
from tests.identity_helpers import persist_entity_accounts
from tests.matrix_user_helpers import owner_turn, room_event
from tests.runtime_fakes import bind_test_embedded_runtime

if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from pathlib import Path

    from mindroom.constants import RuntimePaths

pytestmark = pytest.mark.usefixtures("enforce_turn_authorization")

_PATH = "/api/connections/matrix-account"
_ORIGIN = "https://portal.example.test"
_ALICE = "@alice:example.test"
_BOB = "@bob:example.test"
_AGENT = "helper"
_ROOM = "!garden:example.test"
_APP_TOKEN = "test-appservice"


def _identity(user_id: str, *, origin: str = _ORIGIN) -> dict[str, str]:
    localpart = user_id[1:].partition(":")[0]
    return {
        **trusted_upstream_headers(user_id=localpart, email=f"{localpart}@example.test", matrix_user_id=user_id),
        "Origin": origin,
    }


@dataclass
class _Homeserver:
    origin: str = ""
    account: str = _ALICE
    device_id: str = ""
    poll_error: str | None = None
    register_status: int = 201
    revoke_status: int = 200
    reject_access: bool = False
    reject_send: bool = False
    refresh_error: int | str | None = None
    whoami_calls: int = 0
    mismatch_device: bool = False
    foreign_endpoint: bool = False
    redirect_calls: int = 0
    refreshes: list[str] = field(default_factory=list)
    revocations: list[str] = field(default_factory=list)
    calls: list[tuple[str | None, str | None]] = field(default_factory=list)
    sends: list[dict] = field(default_factory=list)
    reading: asyncio.Event = field(default_factory=asyncio.Event)
    release: asyncio.Event | None = None
    verifying: asyncio.Event = field(default_factory=asyncio.Event)
    release_verify: asyncio.Event | None = None

    async def handle(self, request: web.Request) -> web.Response:  # noqa: C901, PLR0911, PLR0912, PLR0915
        match request.path:
            case "/_matrix/client/v1/auth_metadata":
                return web.json_response(
                    {
                        "issuer": self.origin,
                        "registration_endpoint": f"{self.origin}/register",
                        "device_authorization_endpoint": f"{self.origin}/device",
                        "token_endpoint": f"{self.origin}/token",
                        "revocation_endpoint": f"{self.origin}/revoke",
                        "jwks_uri": "https://elsewhere.example.test/keys"
                        if self.foreign_endpoint
                        else f"{self.origin}/keys",
                    },
                )
            case "/register":
                body = await request.json()
                assert body["redirect_uris"] == ["http://127.0.0.1/mindroom-device-login"]
                assert body["application_type"] == "native"
                assert body["token_endpoint_auth_method"] == "none"
                assert body["response_types"] == ["code"]
                assert set(body["grant_types"]) == {
                    "authorization_code",
                    "refresh_token",
                    "urn:ietf:params:oauth:grant-type:device_code",
                }
                return web.json_response({"client_id": "made-up-client"}, status=self.register_status)
            case "/device":
                body = await request.post()
                assert body["client_id"] == "made-up-client"
                scope = str(body["scope"]).split()
                assert scope[0] == "urn:matrix:client:api:*"
                self.device_id = scope[1].removeprefix("urn:matrix:client:device:")
                assert len(self.device_id) == 32
                return web.json_response(
                    {
                        "device_code": "private-device-code",
                        "user_code": "BCDFG-HJKLM",
                        "expires_in": 30,
                        "interval": 1,
                        "verification_uri": f"{self.origin}/verify",
                        "verification_uri_complete": f"{self.origin}/verify?user_code=BCDFG-HJKLM",
                    },
                )
            case "/token":
                form = await request.post()
                assert form["client_id"] == "made-up-client"
                if form["grant_type"] == "refresh_token":
                    self.refreshes.append(str(form["refresh_token"]))
                    if isinstance(self.refresh_error, str):
                        return web.json_response({"error": self.refresh_error}, status=400)
                    if self.refresh_error:
                        return web.Response(status=self.refresh_error)
                    return web.json_response(
                        {"access_token": "new-access", "refresh_token": "new-refresh", "expires_in": 3600},
                    )
                assert form["grant_type"] == "urn:ietf:params:oauth:grant-type:device_code"
                assert form["device_code"] == "private-device-code"
                if self.poll_error:
                    return web.json_response({"error": self.poll_error}, status=400)
                return web.json_response(
                    {"access_token": "old-access", "refresh_token": "old-refresh", "expires_in": 1},
                )
            case "/_matrix/client/v3/account/whoami":
                self.whoami_calls += 1
                self.verifying.set()
                if self.release_verify is not None:
                    await self.release_verify.wait()
                assert request.headers["Authorization"] in {"Bearer old-access", "Bearer new-access"}
                return web.json_response(
                    {
                        "user_id": self.account,
                        "device_id": self.device_id if not self.mismatch_device else "unexpected",
                    },
                )
            case "/revoke":
                form = await request.post()
                self.revocations.append(str(form["token"]))
                return web.Response(status=self.revoke_status)
            case "/redirected":
                self.redirect_calls += 1
                return web.json_response({})
            case _:
                if "/event/" in request.path:
                    return web.json_response(
                        room_event(
                            "$file",
                            "m.room.message",
                            {
                                "msgtype": "m.file",
                                "body": "example.txt",
                                "url": "mxc://example.test/file",
                            },
                        ),
                    )
                if "/download/" in request.path:
                    return web.json_response({"errcode": "M_UNKNOWN_TOKEN"}, status=401)
                if "/send/" in request.path:
                    if self.reject_send:
                        return web.json_response({"errcode": "M_UNKNOWN_TOKEN"}, status=401)
                    self.sends.append(await request.json())
                    return web.json_response({"event_id": "$sent"})
                if request.path.rstrip("/").endswith("/state/m.room.encryption"):
                    return web.json_response({"errcode": "M_NOT_FOUND", "error": "Not found"}, status=404)
                if request.path.endswith("/name"):
                    return web.Response(status=307, headers={"Location": f"{self.origin}/redirected"})
                if request.path.endswith("/sync"):
                    self.calls.append((request.headers.get("Authorization"), request.query.get("user_id")))
                    self.reading.set()
                    if self.release:
                        await self.release.wait()
                    if self.reject_access:
                        return web.json_response({"errcode": "M_UNKNOWN_TOKEN"}, status=401)
                    return web.json_response({"rooms": {}})
                if request.path.endswith("/state"):
                    return web.json_response([])
                return web.json_response({"errcode": "M_NOT_FOUND", "error": "Not found"}, status=404)


@pytest_asyncio.fixture
async def homeserver() -> AsyncIterator[_Homeserver]:
    fake = _Homeserver()
    app = web.Application()
    app.router.add_route("*", "/{path:.*}", fake.handle)
    runner = web.AppRunner(app)
    await runner.setup()
    try:
        await web.TCPSite(runner, "127.0.0.1", 0).start()
        host, port = runner.addresses[0][:2]
        fake.origin = f"http://{host}:{port}"
        yield fake
    finally:
        await runner.cleanup()


@pytest_asyncio.fixture
async def portal(
    homeserver: _Homeserver,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> AsyncIterator[tuple[httpx.AsyncClient, RuntimePaths]]:
    paths = _runtime_paths(
        tmp_path,
        {
            **trusted_upstream_env(),
            "MINDROOM_PUBLIC_URL": _ORIGIN,
            "MINDROOM_CONNECTIONS_ALLOWED_ORIGINS": json.dumps([_ORIGIN]),
            "MATRIX_HOMESERVER": homeserver.origin,
            "MATRIX_SERVER_NAME": "example.test",
            "MINDROOM_CREDENTIALS_ENCRYPTION_KEY": base64.urlsafe_b64encode(b"k" * 32).decode(),
            "MATRIX_USER_APPSERVICE_TOKEN": _APP_TOKEN,
        },
    )
    manager = type(account_login.MATRIX_LOGINS)()
    for module in (
        "matrix.account_login",
        "api.connections_matrix_account",
        "api.connections_session",
        "custom_tools.matrix_user",
    ):
        monkeypatch.setattr(f"mindroom.{module}.MATRIX_LOGINS", manager)
    main.initialize_api_app(main.app, paths)
    bind_test_embedded_runtime(main.app)
    _publish(paths, toolkit=True)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=main.app), base_url=_ORIGIN) as client:
        yield client, paths
    await manager.close_all()


def _publish(paths: RuntimePaths, *, toolkit: bool, access: dict | None = None) -> None:
    publish_api_payload(
        main.app,
        {
            "models": {"default": {"provider": "openai", "id": "invented"}},
            "agents": {
                _AGENT: {
                    "display_name": "Helper",
                    "model": "default",
                    "tools": ["matrix_user"] if toolkit else [],
                    "access": {"users": [_ALICE, _BOB]} if access is None else access,
                },
            },
        },
    )
    config = api_snapshot(main.app).runtime_config
    assert config is not None
    persist_entity_accounts(config, paths)


async def _get(client: httpx.AsyncClient, user: str = _ALICE) -> dict:
    response = await client.get(_PATH, headers=_identity(user))
    assert response.status_code == 200, response.text
    return response.json()


async def _login(client: httpx.AsyncClient, *, wait: bool = True) -> dict:
    response = await client.post(_PATH, headers=_identity(_ALICE), json={})
    assert response.status_code == 200, response.text
    pending = response.json()
    assert pending["state"] == "pending", pending
    assert pending["challenge"]["user_code"] == "BCDFG-HJKLM"
    assert "private-device-code" not in response.text
    if not wait:
        return pending
    async with asyncio.timeout(5):
        while (status := await _get(client))["state"] == "pending":  # noqa: ASYNC110 - polling the public endpoint
            await asyncio.sleep(0.02)
    return status


async def _tool(paths: RuntimePaths, user: str = _ALICE, *, send: bool = False, download: bool = False) -> dict:
    config = api_snapshot(main.app).runtime_config
    assert config is not None
    toolkit = MatrixUserTools(runtime_paths=paths, runtime_config=config, agent_name=_AGENT)
    with owner_turn(config, paths, user, _AGENT):
        if download:
            return json.loads(await toolkit.matrix_user_read(action="download", room_id=_ROOM, event_id="$file"))
        return json.loads(
            await toolkit.matrix_user_write(action="send", room_id=_ROOM, message="Hello")
            if send
            else await toolkit.matrix_user_read(action="rooms"),
        )


@pytest.mark.asyncio
async def test_connect_refresh_restart_and_disconnect(
    portal: tuple[httpx.AsyncClient, RuntimePaths],
    homeserver: _Homeserver,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, paths = portal
    assert (await _get(client))["state"] == "disconnected"
    status = await _login(client)
    assert status == {
        "available": True,
        "reason": None,
        "state": "connected",
        "user_id": _ALICE,
        "challenge": None,
        "error": None,
    }
    [file] = list((paths.storage_root / "matrix_account_logins").glob("*.json"))
    assert file.read_bytes().startswith(b"MINDROOM-CREDENTIALS-V1\n")
    assert b"old-refresh" not in file.read_bytes()
    for response in await asyncio.gather(_tool(paths), _tool(paths)):
        assert response["status"] == "ok", response
    assert homeserver.refreshes == ["old-refresh"]
    assert homeserver.calls == [("Bearer new-access", None)] * 2

    monkeypatch.setattr(account_login, "MATRIX_LOGINS", type(account_login.MATRIX_LOGINS)())
    monkeypatch.setattr("mindroom.api.connections_matrix_account.MATRIX_LOGINS", account_login.MATRIX_LOGINS)
    monkeypatch.setattr("mindroom.custom_tools.matrix_user.MATRIX_LOGINS", account_login.MATRIX_LOGINS)
    assert (await _get(client))["state"] == "connected"
    result = await _tool(paths, send=True)
    assert result["status"] == "ok", result
    assert AGENT_AUTHORED_KEY in homeserver.sends[-1]
    assert homeserver.refreshes == ["old-refresh"]

    homeserver.release = asyncio.Event()
    homeserver.reading.clear()
    use = asyncio.create_task(_tool(paths))
    await homeserver.reading.wait()
    delete = asyncio.create_task(client.delete(_PATH, headers=_identity(_ALICE)))
    await asyncio.sleep(0)
    assert not homeserver.revocations
    assert file.exists()
    homeserver.release.set()
    assert (await use)["status"] == "ok"
    assert (await delete).json()["state"] == "disconnected"
    assert not file.exists()
    assert homeserver.revocations == ["new-refresh", "new-access"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("mode", "error"),
    [
        ("account", f"Sign in as {_ALICE}"),
        ("device", f"Sign in as {_ALICE}"),
        ("access_denied", "denied"),
        ("expired_token", "expired"),
    ],
)
async def test_failed_approval_saves_nothing(
    portal: tuple[httpx.AsyncClient, RuntimePaths],
    homeserver: _Homeserver,
    mode: str,
    error: str,
) -> None:
    client, paths = portal
    if mode == "account":
        homeserver.account = _BOB
    elif mode == "device":
        homeserver.mismatch_device = True
    else:
        homeserver.poll_error = mode
    status = await _login(client)
    assert status["state"] == "disconnected"
    assert error in status["error"]
    assert not list((paths.storage_root / "matrix_account_logins").glob("*.json"))
    assert homeserver.revocations == (["old-refresh", "old-access"] if mode in {"account", "device"} else [])


@pytest.mark.asyncio
async def test_registration_refusal_and_unsafe_metadata(
    portal: tuple[httpx.AsyncClient, RuntimePaths],
    homeserver: _Homeserver,
) -> None:
    client, _ = portal
    homeserver.register_status = 403
    status = (await client.post(_PATH, headers=_identity(_ALICE), json={})).json()
    assert not status["available"]
    assert "HTTP 403" in status["reason"]
    assert "administrator" in status["error"]
    assert homeserver.device_id == ""
    homeserver.foreign_endpoint = True
    assert "issuer's origin" in (await _get(client))["reason"]


@pytest.mark.asyncio
async def test_isolation_no_fallback_for_rejected_login_and_failed_revoke(
    portal: tuple[httpx.AsyncClient, RuntimePaths],
    homeserver: _Homeserver,
) -> None:
    client, paths = portal
    await _login(client, wait=False)
    assert (await _get(client, _BOB))["challenge"] is None
    assert (await client.delete(_PATH, headers=_identity(_BOB))).json()["state"] == "disconnected"
    async with asyncio.timeout(5):
        while (await _get(client))["state"] == "pending":  # noqa: ASYNC110 - polling the public endpoint
            await asyncio.sleep(0.02)
    assert (await _get(client, _BOB))["state"] == "disconnected"
    assert (await _tool(paths, _BOB))["status"] == "ok"
    assert homeserver.calls == [(f"Bearer {_APP_TOKEN}", _BOB)]
    homeserver.reject_access = True
    assert "Reconnect" in (await _tool(paths))["message"]
    assert "Reconnect" in (await _tool(paths))["message"]
    assert homeserver.calls[1:] == [("Bearer new-access", None)]
    assert (await _get(client))["state"] == "reconnect"
    homeserver.revoke_status = 502
    status = (await client.delete(_PATH, headers=_identity(_ALICE))).json()
    assert status["state"] == "disconnected"
    assert "could not be revoked" in status["error"]


@pytest.mark.asyncio
async def test_gate_cancel_and_saved_entry(portal: tuple[httpx.AsyncClient, RuntimePaths]) -> None:
    client, paths = portal
    assert (await client.get(_PATH)).status_code == 401
    assert (await client.get(f"{_PATH}?user_id={_BOB}", headers=_identity(_ALICE))).status_code == 400
    assert (
        await client.post(_PATH, headers=_identity(_ALICE, origin="https://outside.example.test"), json={})
    ).status_code == 403
    assert (await client.post(_PATH, headers=_identity(_ALICE), json={"user_id": _BOB})).status_code == 422
    await _login(client, wait=False)
    assert (await client.delete(_PATH, headers=_identity(_ALICE))).json()["state"] == "disconnected"
    await _login(client)
    _publish(paths, toolkit=False)
    assert (await client.get(_PATH, headers=_identity(_BOB))).status_code == 404
    assert (await _get(client))["state"] == "connected"


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [401, "invalid_grant", "invalid_client", "unauthorized_client", 502, 429, 200])
async def test_refresh_refusal_vs_temporary_failure(
    portal: tuple[httpx.AsyncClient, RuntimePaths],
    homeserver: _Homeserver,
    status: int | str,
) -> None:
    client, paths = portal
    await _login(client)
    homeserver.refresh_error = status
    result = await _tool(paths)
    assert result["status"] == "error"
    assert homeserver.calls == []  # Never use the configured appservice.
    if isinstance(status, str) or status == 401:
        assert "Reconnect" in result["message"]
        assert (await _get(client))["state"] == "reconnect"
    else:
        assert "try again" in result["message"]
        assert (await _get(client))["state"] == "connected"
        homeserver.refresh_error = None
        assert (await _tool(paths))["status"] == "ok"
        assert homeserver.refreshes == ["old-refresh", "old-refresh"]
    assert homeserver.whoami_calls == 1
    assert not homeserver.revocations


@pytest.mark.asyncio
async def test_refresh_timeout_can_retry(
    portal: tuple[httpx.AsyncClient, RuntimePaths],
    homeserver: _Homeserver,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, paths = portal
    await _login(client)
    with monkeypatch.context() as outage:
        outage.setattr(account_oauth, "refresh", AsyncMock(side_effect=httpx.ReadTimeout("test timeout")))
        assert "try again" in (await _tool(paths))["message"]
        assert homeserver.calls == []
    assert (await _tool(paths))["status"] == "ok"
    assert homeserver.refreshes == ["old-refresh"]


@pytest.mark.asyncio
@pytest.mark.parametrize("download", [False, True], ids=["delivery", "media"])
async def test_helpers_cannot_swallow_revocation(
    portal: tuple[httpx.AsyncClient, RuntimePaths],
    homeserver: _Homeserver,
    download: bool,
) -> None:
    client, paths = portal
    await _login(client)
    homeserver.reject_send = True
    result = await _tool(paths, send=not download, download=download)
    assert result["status"] == "error"
    assert "Reconnect your Matrix account in Connections" in result["message"]
    assert (await _get(client))["state"] == "reconnect"


@pytest.mark.asyncio
async def test_saved_login_can_be_managed_without_agent_access(
    portal: tuple[httpx.AsyncClient, RuntimePaths],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, paths = portal
    await _login(client)
    _publish(paths, toolkit=True, access={"users": [_BOB]})
    monkeypatch.setattr(
        "mindroom.api.connections_api_session.verify_bound_matrix_openid",
        AsyncMock(return_value=_ALICE),
    )
    exchange = await client.post(
        "/api/connections/session/token",
        headers={"Origin": _ORIGIN},
        json={
            "openid_token": {
                "access_token": "invented-openid",
                "token_type": "Bearer",
                "matrix_server_name": "example.test",
                "expires_in": 60,
            },
        },
    )
    assert exchange.status_code == 200, exchange.text
    headers = {
        "Authorization": f"MindRoom-Connections {exchange.json()['token']}",
        CONNECTIONS_USER_HEADER: _ALICE,
        "Origin": _ORIGIN,
    }
    assert (await client.get("/api/connections/me", headers=headers)).json()["matrix_user_id"] == _ALICE
    status = await client.get(_PATH, headers=headers)
    assert status.status_code == 200, status.text
    assert status.json()["state"] == "connected"
    assert (await client.post(_PATH, headers=headers, json={})).status_code == 404
    assert (await client.delete(_PATH, headers={**headers, CONNECTIONS_USER_HEADER: _BOB})).status_code == 401
    assert (await client.delete(_PATH, headers={**headers, "Origin": "https://elsewhere.test"})).status_code == 403
    assert (await client.delete(_PATH, headers=headers)).json()["state"] == "disconnected"


@pytest.mark.asyncio
@pytest.mark.parametrize("eligible", [True, False], ids=["finishes", "releases-slot"])
async def test_reload_revalidates_pending_login(
    portal: tuple[httpx.AsyncClient, RuntimePaths],
    homeserver: _Homeserver,
    eligible: bool,
) -> None:
    client, paths = portal
    homeserver.poll_error = "authorization_pending"
    pending = await _login(client, wait=False)
    main.initialize_api_app(main.app, paths)  # Republish with a new snapshot object.
    _publish(paths, toolkit=True)
    assert (await _get(client))["challenge"] == pending["challenge"]
    _publish(paths, toolkit=eligible)
    if eligible:
        homeserver.poll_error = None
    async with asyncio.timeout(3):
        while account_login.MATRIX_LOGINS._active:  # noqa: ASYNC110 - prove release without another API request
            await asyncio.sleep(0.02)
    if eligible:
        assert (await _get(client))["state"] == "connected"
    else:
        assert (await client.get(_PATH, headers=_identity(_ALICE))).status_code == 404
    assert not homeserver.revocations


@pytest.mark.asyncio
async def test_disconnect_rechecks_homeserver_after_waiting(
    portal: tuple[httpx.AsyncClient, RuntimePaths],
    homeserver: _Homeserver,
) -> None:
    client, paths = portal
    await _login(client)
    homeserver.release = asyncio.Event()
    use = asyncio.create_task(_tool(paths))
    await homeserver.reading.wait()
    delete = asyncio.create_task(client.delete(_PATH, headers=_identity(_ALICE)))
    await asyncio.sleep(0.1)  # Let DELETE authenticate and reach the locked slot.
    changed = replace(paths, process_env={**paths.process_env, "MATRIX_HOMESERVER": "http://127.0.0.1:1"})
    main.initialize_api_app(main.app, changed)
    _publish(changed, toolkit=True)
    homeserver.release.set()
    assert (await use)["status"] == "ok"
    assert (await delete).status_code == 409
    assert not homeserver.revocations


@pytest.mark.asyncio
async def test_current_room_only_can_connect(portal: tuple[httpx.AsyncClient, RuntimePaths]) -> None:
    client, paths = portal
    _publish(paths, toolkit=True, access={"current_room_members": True})
    config = api_snapshot(main.app).runtime_config
    assert config is not None
    agent_id = current_entity_id(_AGENT, paths).full_id
    index = AgentReplyMembershipIndex()
    index._publish(
        _AgentReplyMembershipSnapshot(
            policy_signature=_agent_reply_membership_policy_signature(config),
            rooms=(_GrantRoomMembership(None, _ROOM, True, frozenset({_ALICE, agent_id})),),
        ),
    )
    bind_test_embedded_runtime(main.app, agent_reply_memberships=index)
    assert (await client.get(_PATH, headers=_identity(_BOB))).status_code == 404
    assert (await _login(client))["state"] == "connected"


@pytest.mark.asyncio
async def test_portal_cookie_expiry_releases_slot(
    portal: tuple[httpx.AsyncClient, RuntimePaths],
    homeserver: _Homeserver,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, _ = portal
    now = 100.0
    monkeypatch.setattr("mindroom.api.auth.time", MagicMock(time=lambda: now))
    client.cookies.set(connections_session_cookie(_ORIGIN), issue_connections_session(_ALICE, now=now, dashboard=False))
    homeserver.poll_error = "authorization_pending"
    pending = await client.post(_PATH, headers={"Origin": _ORIGIN}, json={})
    assert pending.json()["state"] == "pending"
    now += 3600
    async with asyncio.timeout(3):
        while account_login.MATRIX_LOGINS._active:  # noqa: ASYNC110 - prove release without another API request
            await asyncio.sleep(0.02)


@pytest.mark.asyncio
async def test_shutdown_prevents_token_publication(
    portal: tuple[httpx.AsyncClient, RuntimePaths],
    homeserver: _Homeserver,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, paths = portal
    homeserver.release_verify = asyncio.Event()
    await _login(client, wait=False)
    async with asyncio.timeout(5):
        await homeserver.verifying.wait()
    manager = account_login.MATRIX_LOGINS
    monkeypatch.setattr("mindroom.runtime_shutdown._FENCED_SHUTDOWN_CLOSERS", [])
    monkeypatch.setattr("mindroom.runtime_shutdown._PROCESS_SHUTDOWN_CLOSERS", [])
    close_at_process_shutdown(manager.close_all, begin=manager.begin_shutdown)
    runtime = MagicMock(agent_bots={})
    _MultiAgentOrchestrator.begin_shutdown(runtime)
    homeserver.release_verify.set()
    status = await client.post(_PATH, json={}, headers=_identity(_ALICE))
    assert not status.json()["available"]

    async def stop() -> None:
        assert not manager._active
        assert not await manager.has_saved(paths, _ALICE)
        assert homeserver.revocations == ["old-refresh", "old-access"]

    runtime.stop = AsyncMock(side_effect=stop)
    await _finish_runtime_shutdown(
        shutdown_wait_task=None,
        api_task=None,
        orchestrator_task=None,
        auxiliary_tasks=[],
        orchestrator=runtime,
        stall_detector=None,
    )
    runtime.stop.assert_awaited_once()
