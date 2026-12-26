"""Personal Matrix sign-in against a fake homeserver, through the actual portal and tool."""
# ruff: noqa: D103, S105

from __future__ import annotations

import asyncio
import base64
import json
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import httpx
import pytest
import pytest_asyncio
from aiohttp import web

from mindroom.api import main
from mindroom.constants import AGENT_AUTHORED_KEY
from mindroom.custom_tools.matrix_user import MatrixUserTools
from mindroom.matrix import account_login
from tests.api.conftest import api_snapshot, publish_api_payload, trusted_upstream_env, trusted_upstream_headers
from tests.api.test_oauth_api import _runtime_paths
from tests.identity_helpers import persist_entity_accounts
from tests.matrix_user_helpers import owner_turn
from tests.runtime_fakes import bind_test_embedded_runtime

if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from pathlib import Path

    from mindroom.constants import RuntimePaths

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
    mismatch_device: bool = False
    foreign_endpoint: bool = False
    redirect_calls: int = 0
    refreshes: list[str] = field(default_factory=list)
    revocations: list[str] = field(default_factory=list)
    calls: list[tuple[str | None, str | None]] = field(default_factory=list)
    sends: list[dict] = field(default_factory=list)
    reading: asyncio.Event = field(default_factory=asyncio.Event)
    release: asyncio.Event | None = None

    async def handle(self, request: web.Request) -> web.Response:  # noqa: C901, PLR0911, PLR0912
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
                assert body["redirect_uris"] == ["http://127.0.0.1/"]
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
                if "/send/" in request.path:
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
) -> AsyncIterator[tuple[httpx.AsyncClient, RuntimePaths]]:
    paths = _runtime_paths(
        tmp_path,
        {
            **trusted_upstream_env(),
            "MINDROOM_PUBLIC_URL": _ORIGIN,
            "MATRIX_HOMESERVER": homeserver.origin,
            "MATRIX_SERVER_NAME": "example.test",
            "MINDROOM_CREDENTIALS_ENCRYPTION_KEY": base64.urlsafe_b64encode(b"k" * 32).decode(),
            "MATRIX_USER_APPSERVICE_TOKEN": _APP_TOKEN,
        },
    )
    main.initialize_api_app(main.app, paths)
    bind_test_embedded_runtime(main.app)
    _publish(paths, toolkit=True)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=main.app), base_url=_ORIGIN) as client:
        yield client, paths
    await account_login.MATRIX_LOGINS.close_all()


def _publish(paths: RuntimePaths, *, toolkit: bool) -> None:
    publish_api_payload(
        main.app,
        {
            "models": {"default": {"provider": "openai", "id": "invented"}},
            "agents": {
                _AGENT: {
                    "display_name": "Helper",
                    "model": "default",
                    "tools": ["matrix_user"] if toolkit else [],
                    "access": {"users": [_ALICE, _BOB]},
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


async def _tool(paths: RuntimePaths, user: str = _ALICE, *, send: bool = False) -> dict:
    config = api_snapshot(main.app).runtime_config
    assert config is not None
    toolkit = MatrixUserTools(runtime_paths=paths, runtime_config=config, agent_name=_AGENT)
    with owner_turn(config, paths, user, _AGENT):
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
