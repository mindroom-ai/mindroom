"""Personal Matrix sign-in against a fake homeserver, through the actual portal and tool."""
# ruff: noqa: D103, S105

from __future__ import annotations

import asyncio
import base64
import json
import socket
import time
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Literal
from unittest.mock import AsyncMock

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
from mindroom.matrix import account_login, account_oauth
from mindroom.runtime_shutdown import close_at_process_shutdown, run_process_shutdown_closers
from tests.api.conftest import api_snapshot, publish_api_payload, trusted_upstream_env, trusted_upstream_headers
from tests.api.test_oauth_api import _runtime_paths
from tests.identity_helpers import persist_entity_accounts
from tests.matrix_user_helpers import owner_turn, room_event
from tests.runtime_fakes import bind_test_embedded_runtime

if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from pathlib import Path

    import nio

    from mindroom.constants import RuntimePaths
    from mindroom.custom_tools.matrix_user_authority import MatrixUserActor
    from mindroom.custom_tools.matrix_user_writes import MatrixUserWrite
    from mindroom.tool_system.runtime_context import ToolRuntimeContext

pytestmark = pytest.mark.usefixtures("enforce_turn_authorization")

_PATH = "/api/connections/matrix-account"
_PENDING = f"{_PATH}/pending"
_ORIGIN = "https://portal.example.test"
_ALICE = "@alice:example.test"
_BOB = "@bob:example.test"
_AGENT = "helper"
_ROOM = "!garden:example.test"
_APP_TOKEN = "test-appservice"
_INTERNAL_HOST = "tuwunel.localhost"  # Allowed by the test network guard, not a loopback OAuth origin.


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
    poll_failure: int | None = None
    register_status: int = 201
    revoke_status: int = 200
    sync_error: dict[str, object] | None = None
    operation_error: dict[str, object] | bytes | None = None
    release_operation_body: asyncio.Event | None = None
    operation_tokens: list[str] = field(default_factory=list)
    refresh_error: int | str | None = None
    whoami_calls: int = 0
    mismatch_device: bool = False
    foreign_endpoint: Literal["unused", "token"] | None = None
    redirect_calls: int = 0
    refreshes: list[str] = field(default_factory=list)
    revocations: list[str] = field(default_factory=list)
    login_tokens: tuple[str, str] = ("old-access", "old-refresh")
    revoking: asyncio.Event = field(default_factory=asyncio.Event)
    release_revoke: asyncio.Event | None = None
    calls: list[tuple[str | None, str | None]] = field(default_factory=list)
    requests: list[tuple[str, str]] = field(default_factory=list)
    sends: list[dict] = field(default_factory=list)
    reading: asyncio.Event = field(default_factory=asyncio.Event)
    release: asyncio.Event | None = None
    verifying: asyncio.Event = field(default_factory=asyncio.Event)
    release_verify: asyncio.Event | None = None

    async def handle(self, request: web.Request) -> web.Response:  # noqa: C901, PLR0911, PLR0912, PLR0915
        if request.path != "/_matrix/client/v1/auth_metadata":
            self.requests.append((request.path, request.host))
        match request.path:
            case "/_matrix/client/v1/auth_metadata":
                return web.json_response(
                    {
                        "issuer": self.origin,
                        "registration_endpoint": f"{self.origin}/register",
                        "device_authorization_endpoint": f"{self.origin}/device",
                        "token_endpoint": (
                            "https://elsewhere.example.test/token"
                            if self.foreign_endpoint == "token"
                            else f"{self.origin}/token?server=matrix"
                        ),
                        "revocation_endpoint": f"{self.origin}/revoke",
                        "jwks_uri": "https://elsewhere.example.test/keys"
                        if self.foreign_endpoint == "unused"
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
                assert request.query["server"] == "matrix"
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
                if (status := self.poll_failure) is not None:
                    self.poll_failure = None
                    if not status:
                        assert request.transport is not None
                        request.transport.abort()
                    return web.Response(status=status or 500)
                if self.poll_error:
                    return web.json_response({"error": self.poll_error}, status=400)
                access, refresh = self.login_tokens
                return web.json_response({"access_token": access, "refresh_token": refresh, "expires_in": 1})
            case "/_matrix/client/v3/account/whoami":
                self.whoami_calls += 1
                self.verifying.set()
                if self.release_verify is not None:
                    await self.release_verify.wait()
                assert request.headers["Authorization"] == f"Bearer {self.login_tokens[0]}"
                return web.json_response(
                    {
                        "user_id": self.account,
                        "device_id": self.device_id if not self.mismatch_device else "unexpected",
                    },
                )
            case "/revoke":
                form = await request.post()
                self.revocations.append(str(form["token"]))
                self.revoking.set()
                if self.release_revoke is not None:
                    await self.release_revoke.wait()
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
                if "/download/" in request.path or "/send/" in request.path:
                    self.operation_tokens.append(request.headers["Authorization"])
                    if self.release_operation_body is not None:
                        response = web.StreamResponse(status=401, headers={"Content-Type": "application/json"})
                        await response.prepare(request)
                        await response.write(b"{")
                        await self.release_operation_body.wait()
                        return response
                    if isinstance(self.operation_error, bytes):
                        return web.Response(status=401, body=self.operation_error, content_type="application/json")
                    if self.operation_error is not None:
                        return web.json_response(self.operation_error, status=401)
                if "/download/" in request.path:
                    return web.Response(body=b"sample", content_type="text/plain")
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
                    if self.sync_error is not None:
                        return web.json_response(self.sync_error, status=401)
                    return web.json_response({"rooms": {}})
                if request.path.endswith("/state"):
                    return web.json_response([])
                return web.json_response({"errcode": "M_NOT_FOUND", "error": "Not found"}, status=404)


@pytest_asyncio.fixture
async def homeserver(monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[_Homeserver]:
    getaddrinfo = socket.getaddrinfo
    monkeypatch.setattr(
        socket,
        "getaddrinfo",
        lambda host, *args, **kwargs: getaddrinfo("127.0.0.1" if host == _INTERNAL_HOST else host, *args, **kwargs),
    )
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
            "rooms": {"garden": {}},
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


def _matrix_env(paths: RuntimePaths, **settings: str) -> RuntimePaths:
    changed = replace(paths, process_env={**paths.process_env, **settings})
    main.initialize_api_app(main.app, changed)
    _publish(changed, toolkit=True)
    return changed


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
    return await _finish_pending(client)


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
@pytest.mark.parametrize(
    "route",
    ["direct", "split", "separate-issuer", "MATRIX_PUBLIC_HOMESERVER", "MINDROOM_DESKTOP_MATRIX_HOMESERVER"],
)
async def test_connect_refresh_restart_and_disconnect(
    portal: tuple[httpx.AsyncClient, RuntimePaths],
    homeserver: _Homeserver,
    monkeypatch: pytest.MonkeyPatch,
    route: str,
) -> None:
    client, paths = portal
    internal = homeserver.origin
    if route != "direct":
        homeserver.origin = homeserver.origin.replace("127.0.0.1", "localhost")
    if route in {"split", "separate-issuer"}:
        internal = internal.replace("127.0.0.1", _INTERNAL_HOST)
        public = homeserver.origin if route == "split" else "https://matrix.example.test"
        paths = _matrix_env(paths, MATRIX_HOMESERVER=internal, MATRIX_PUBLIC_HOMESERVER=public)
    assert (await _get(client))["state"] == "disconnected"
    challenge = (await _login(client, wait=False))["challenge"]
    assert challenge["verification_uri"] == f"{homeserver.origin}/verify"
    assert challenge["verification_uri_complete"] == f"{homeserver.origin}/verify?user_code=BCDFG-HJKLM"
    status = await _finish_pending(client)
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
    if route in {"MATRIX_PUBLIC_HOMESERVER", "MINDROOM_DESKTOP_MATRIX_HOMESERVER"}:
        paths = _matrix_env(paths, **{route: homeserver.origin})
        assert (await _get(client))["state"] == "connected"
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
    oauth_origin = internal if route == "split" else homeserver.origin
    for path, host in homeserver.requests:
        expected = oauth_origin if path in {"/register", "/device", "/token", "/revoke"} else internal
        assert host == httpx.URL(expected).netloc.decode()


@pytest.mark.asyncio
@pytest.mark.parametrize("desktop_url", ["http://192.168.1.23:8008", "http://[broken"], ids=["lan", "malformed"])
async def test_desktop_url_does_not_break_direct_matrix_login(
    portal: tuple[httpx.AsyncClient, RuntimePaths],
    desktop_url: str,
) -> None:
    client, paths = portal
    assert (await _login(client))["state"] == "connected"
    _matrix_env(paths, MINDROOM_DESKTOP_MATRIX_HOMESERVER=desktop_url)
    assert (await _get(client))["state"] == "connected"
    assert (await _login(client))["state"] == "connected"


@pytest.mark.asyncio
@pytest.mark.parametrize("action", ["disconnect", "reconnect"])
@pytest.mark.parametrize("change", ["MATRIX_PUBLIC_HOMESERVER", "MATRIX_HOMESERVER", "public-unset", "direct-home"])
async def test_changed_matrix_route_blocks_use_and_only_revokes_direct_grants(
    portal: tuple[httpx.AsyncClient, RuntimePaths],
    homeserver: _Homeserver,
    change: str,
    action: str,
) -> None:
    client, paths = portal
    direct = change == "direct-home"
    local = homeserver.origin.replace("127.0.0.1", "localhost")
    internal = homeserver.origin if change == "public-unset" else homeserver.origin.replace("127.0.0.1", _INTERNAL_HOST)
    if not direct:
        homeserver.origin = "https://matrix.example.test"
        paths = _matrix_env(paths, MATRIX_HOMESERVER=internal, MATRIX_PUBLIC_HOMESERVER=homeserver.origin)
    old_issuer = homeserver.origin
    assert (await _login(client))["state"] == "connected"
    homeserver.requests.clear()
    if change in {"MATRIX_HOMESERVER", "direct-home"}:
        paths = _matrix_env(paths, MATRIX_HOMESERVER=local)
    else:
        paths = _matrix_env(paths, MATRIX_PUBLIC_HOMESERVER="" if change == "public-unset" else local)
    assert (await _get(client))["state"] == "reconnect"
    assert "Reconnect" in (await _tool(paths))["message"]
    assert not homeserver.requests

    if action == "reconnect":
        homeserver.origin = local
        homeserver.login_tokens = ("replacement-access", "replacement-refresh")
        await _login(client, wait=False)
        [login] = account_login.MATRIX_LOGINS._active.values()
        async with asyncio.timeout(5):
            await asyncio.shield(login.task)
        status = await _get(client)
        assert status["state"] == "connected"
    else:
        status = (await client.delete(_PATH, headers=_identity(_ALICE))).json()
        assert status["state"] == "disconnected"
    if direct:
        assert status["error"] is None
        assert homeserver.revocations == ["old-refresh", "old-access"]
        assert [host for path, host in homeserver.requests if path == "/revoke"] == [
            httpx.URL(old_issuer).netloc.decode(),
        ] * 2
    else:
        assert "could not be revoked" in (status["error"] or "")
        assert not homeserver.revocations
        if action == "disconnect":
            assert not homeserver.requests


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("mode", "error"),
    [
        ("account", f"Sign in as {_ALICE}"),
        ("device", f"Sign in as {_ALICE}"),
        ("account-and-revoke", f"Sign in as {_ALICE}"),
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
    if mode.startswith("account"):
        homeserver.account = _BOB
        if mode == "account-and-revoke":
            homeserver.revoke_status = 502
    elif mode == "device":
        homeserver.mismatch_device = True
    else:
        homeserver.poll_error = mode
    status = await _login(client)
    assert status["state"] == "disconnected"
    assert error in status["error"]
    assert not list((paths.storage_root / "matrix_account_logins").glob("*.json"))
    if mode == "account-and-revoke":
        assert "could not be revoked" in status["error"]
    assert homeserver.revocations == (
        ["old-refresh", "old-access"] if mode.startswith("account") or mode == "device" else []
    )


@pytest.mark.asyncio
async def test_registration_refusal_and_unsafe_metadata(
    portal: tuple[httpx.AsyncClient, RuntimePaths],
    homeserver: _Homeserver,
) -> None:
    client, paths = portal
    internal = homeserver.origin.replace("127.0.0.1", _INTERNAL_HOST)
    paths = _matrix_env(paths, MATRIX_HOMESERVER=internal)
    assert "unsafe login URL" in (await _get(client))["reason"]
    _matrix_env(paths, MATRIX_PUBLIC_HOMESERVER=homeserver.origin)
    homeserver.foreign_endpoint = "unused"
    assert (await _get(client))["available"]
    homeserver.register_status = 403
    status = (await client.post(_PATH, headers=_identity(_ALICE), json={})).json()
    assert not status["available"]
    assert "HTTP 403" in status["reason"]
    assert "administrator" in status["error"]
    assert homeserver.device_id == ""
    homeserver.foreign_endpoint = "token"
    assert "issuer's origin" in (await _get(client))["reason"]
    homeserver.origin = internal
    _matrix_env(paths, MATRIX_PUBLIC_HOMESERVER=internal)
    assert "unsafe login URL" in (await _get(client))["reason"]


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", [0, 503], ids=["connection-lost", "server-restarting"])
async def test_poll_survives_transient_failure(
    portal: tuple[httpx.AsyncClient, RuntimePaths],
    homeserver: _Homeserver,
    failure: int,
) -> None:
    client, _ = portal
    homeserver.poll_failure = failure
    assert (await _login(client))["state"] == "connected"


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
    assert (await client.delete(_PATH, headers=_identity(_BOB))).json()["state"] == "disconnected"
    assert (await _get(client))["state"] == "connected"
    assert (await _tool(paths, _BOB))["status"] == "ok"
    assert homeserver.calls == [(f"Bearer {_APP_TOKEN}", _BOB)]
    homeserver.sync_error = {"errcode": "M_UNKNOWN_TOKEN", "soft_logout": False}
    assert "Reconnect" in (await _tool(paths))["message"]
    assert "Reconnect" in (await _tool(paths))["message"]
    assert homeserver.calls[1:] == [("Bearer new-access", None)]
    assert (await _get(client))["state"] == "reconnect"
    homeserver.revoke_status = 502
    status = (await client.delete(_PATH, headers=_identity(_ALICE))).json()
    assert status["state"] == "disconnected"
    assert "could not be revoked" in status["error"]


@pytest.mark.asyncio
async def test_gate_cancel_and_saved_entry(
    portal: tuple[httpx.AsyncClient, RuntimePaths],
    homeserver: _Homeserver,
) -> None:
    client, paths = portal
    assert (await client.get(_PATH)).status_code == 401
    assert (await client.get(f"{_PATH}?user_id={_BOB}", headers=_identity(_ALICE))).status_code == 400
    assert (
        await client.post(_PATH, headers=_identity(_ALICE, origin="https://outside.example.test"), json={})
    ).status_code == 403
    assert (await client.post(_PATH, headers=_identity(_ALICE), json={"user_id": _BOB})).status_code == 422
    await _login(client, wait=False)
    assert (
        await client.delete(_PENDING, headers=_identity(_ALICE, origin="https://outside.example.test"))
    ).status_code == 403
    assert (await client.delete(_PENDING, headers=_identity(_ALICE))).json()["state"] == "disconnected"
    await _login(client)
    assert (await client.delete(_PENDING, headers=_identity(_ALICE))).json()["state"] == "connected"
    homeserver.refresh_error = 401
    assert "Reconnect" in (await _tool(paths))["message"]
    _publish(paths, toolkit=False)
    assert (await client.get(_PATH, headers=_identity(_BOB))).status_code == 404
    status = await _get(client)
    assert status["state"] == "reconnect"
    assert not status["available"]
    assert (await client.post(_PATH, headers=_identity(_ALICE), json={})).status_code == 404
    cancelled = (await client.delete(_PENDING, headers=_identity(_ALICE))).json()
    assert cancelled["state"] == "reconnect"
    assert not cancelled["available"]
    status = (await client.delete(_PATH, headers=_identity(_ALICE))).json()
    assert status["state"] == "disconnected"
    assert not status["available"]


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
@pytest.mark.parametrize("kind", ["revoked", "soft-logout", "forbidden"])
async def test_matrix_401_errors(
    portal: tuple[httpx.AsyncClient, RuntimePaths],
    homeserver: _Homeserver,
    download: bool,
    kind: str,
) -> None:
    client, paths = portal
    await _login(client)
    homeserver.operation_error = {
        "revoked": {"errcode": "M_UNKNOWN_TOKEN"},
        "soft-logout": {"errcode": "M_UNKNOWN_TOKEN", "soft_logout": True},
        "forbidden": {"errcode": "M_FORBIDDEN", "error": "Not allowed to use this room"},
    }[kind]
    result = await _tool(paths, send=not download, download=download)
    assert result["status"] == "error"
    assert homeserver.operation_tokens == ["Bearer new-access"]  # Never replay an operation.
    assert homeserver.refreshes == ["old-refresh"]
    assert not homeserver.revocations
    if kind == "revoked":
        assert "Reconnect your Matrix account in Connections" in result["message"]
        assert (await _get(client))["state"] == "reconnect"
        return
    if kind == "soft-logout":
        assert "access token expired; try again" in result["message"]
    else:
        assert "Reconnect" not in result["message"]
        assert "access token expired" not in result["message"]
    assert (await _get(client))["state"] == "connected"
    homeserver.operation_error = None
    assert (await _tool(paths, send=not download, download=download))["status"] == "ok"
    assert homeserver.refreshes == (["old-refresh", "new-refresh"] if kind == "soft-logout" else ["old-refresh"])


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["trickling", "oversized", "invalid-encoding", "invalid-json"])
async def test_bad_401_does_not_retry_or_change_the_slot(
    portal: tuple[httpx.AsyncClient, RuntimePaths],
    homeserver: _Homeserver,
    mode: str,
) -> None:
    client, paths = portal
    await _login(client)
    assert (await _tool(paths))["status"] == "ok"  # Save the refreshed pair before comparing the slot.
    [slot] = (paths.storage_root / "matrix_account_logins").glob("*.json")
    saved = slot.read_bytes()
    download = mode == "trickling"
    if download:
        homeserver.release_operation_body = asyncio.Event()
    else:
        homeserver.operation_error = {
            "oversized": json.dumps({"errcode": "M_UNKNOWN_TOKEN", "error": "x" * 20_000}).encode(),
            "invalid-encoding": b"\xff",
            "invalid-json": b"not-json",
        }[mode]
    try:
        async with asyncio.timeout(3):
            result = await _tool(paths, send=not download, download=download)
    finally:
        if homeserver.release_operation_body is not None:
            homeserver.release_operation_body.set()
    assert result["status"] == "error"
    assert "try again" in result["message"]
    assert homeserver.operation_tokens == ["Bearer new-access"]
    assert slot.read_bytes() == saved


@pytest.mark.asyncio
async def test_soft_logout_after_success_does_not_mask_write(
    portal: tuple[httpx.AsyncClient, RuntimePaths],
    homeserver: _Homeserver,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, paths = portal
    await _login(client)
    homeserver.sync_error = {"errcode": "M_UNKNOWN_TOKEN", "soft_logout": True}
    write = MatrixUserTools._write

    async def write_then_check(
        self: MatrixUserTools,
        matrix: nio.AsyncClient,
        actor: MatrixUserActor,
        turn: ToolRuntimeContext,
        action: MatrixUserWrite,
    ) -> dict[str, object]:
        result = await write(self, matrix, actor, turn, action)
        await matrix.sync()
        return result

    monkeypatch.setattr(MatrixUserTools, "_write", write_then_check)
    result = await _tool(paths, send=True)
    assert len(homeserver.sends) == 1
    assert result["status"] == "ok"
    assert homeserver.refreshes == ["old-refresh"]
    homeserver.sync_error = None
    assert (await _tool(paths))["status"] == "ok"
    assert homeserver.refreshes == ["old-refresh", "new-refresh"]


@pytest.mark.asyncio
async def test_ordinary_401_preserves_the_error_body(
    portal: tuple[httpx.AsyncClient, RuntimePaths],
    homeserver: _Homeserver,
) -> None:
    client, paths = portal
    await _login(client)
    homeserver.sync_error = {"errcode": "M_FORBIDDEN", "error": "Not allowed to sync"}
    result = await _tool(paths)
    assert result["status"] == "error"
    assert "M_FORBIDDEN: Not allowed to sync" in result["message"]
    assert (await _get(client))["state"] == "connected"


@pytest.mark.asyncio
async def test_no_agent_owner_keeps_main_connections_policy(
    portal: tuple[httpx.AsyncClient, RuntimePaths],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, paths = portal
    await _login(client)
    monkeypatch.setattr(
        "mindroom.api.connections_api_session.verify_bound_matrix_openid",
        AsyncMock(return_value=_ALICE),
    )
    monkeypatch.setattr("mindroom.api.connections_session.verify_matrix_openid", AsyncMock(return_value=_ALICE))
    openid = {
        "access_token": "invented-openid",
        "token_type": "Bearer",
        "matrix_server_name": "example.test",
        "expires_in": 60,
    }
    origin = {"Origin": _ORIGIN}
    token_path = "/api/connections/session/token"
    exchange = await client.post(token_path, headers=origin, json={"openid_token": openid})
    assert exchange.status_code == 200, exchange.text
    bearer = {
        **origin,
        "Authorization": f"MindRoom-Connections {exchange.json()['token']}",
        CONNECTIONS_USER_HEADER: _ALICE,
    }
    _publish(paths, toolkit=True, access={"users": [_BOB]})
    denied = {"detail": "No connections are available for this account"}
    for method, path, body in (
        ("GET", "/api/connections/me", None),
        ("GET", "/api/connections", None),
        ("GET", f"/api/connections/agents/{_AGENT}/state", None),
        ("GET", "/api/connections/model-accounts", None),
        ("POST", "/api/connections/model-accounts/codex/connect", {}),
        ("GET", _PATH, None),
        ("POST", _PATH, {}),
        ("DELETE", _PATH, None),
        ("DELETE", _PENDING, None),
    ):
        response = await client.request(method, path, headers=bearer, json=body)
        assert response.status_code == 403, (path, response.text)
        assert response.json() == denied
    assert (await client.delete(token_path, headers=bearer)).status_code == 204

    session_path = "/api/connections/session"
    attempts = (
        await client.post(token_path, headers=origin, json={"openid_token": openid}),
        await client.post(session_path, headers=origin, json={"openid_token": openid, "client_origin": _ORIGIN}),
        await client.post(session_path + "/handoff", headers=origin, data={"openid_token": json.dumps(openid)}),
    )
    for response in attempts:
        assert response.status_code == 403, response.text
        assert response.json() == denied

    client.cookies.set(
        connections_session_cookie(_ORIGIN),
        issue_connections_session(_ALICE, now=time.time(), dashboard=False),
    )
    for path in (session_path, "/api/connections/me"):
        response = await client.get(path, headers=origin)
        assert response.status_code == 200, response.text  # Main still recognizes an already issued cookie.
        assert response.json()["matrix_user_id"] == _ALICE
    assert (await client.get("/api/connections", headers=origin)).json() == denied
    assert (await client.get(_PATH, headers=origin)).json() == denied
    assert (await client.post(_PATH, headers=origin, json={})).json() == denied
    assert (await client.delete(_PATH, headers=origin)).json() == denied
    assert await account_login.MATRIX_LOGINS.has_login(paths, _ALICE)


async def _finish_pending(client: httpx.AsyncClient) -> dict:
    async with asyncio.timeout(5):
        while (status := await _get(client))["state"] == "pending":  # noqa: ASYNC110 - polling the public endpoint
            await asyncio.sleep(0.02)
    return status


@pytest.mark.asyncio
async def test_reload_does_not_cancel_pending_login(
    portal: tuple[httpx.AsyncClient, RuntimePaths],
    homeserver: _Homeserver,
) -> None:
    client, paths = portal
    homeserver.poll_error = "authorization_pending"
    pending = await _login(client, wait=False)
    main.initialize_api_app(main.app, paths)  # Republish with a new snapshot object.
    _publish(paths, toolkit=True, access={"users": [_ALICE]})
    assert (await _get(client))["challenge"] == pending["challenge"]
    _publish(paths, toolkit=False)  # Losing the toolkit is not a second admission check.
    assert (await _get(client))["challenge"] == pending["challenge"]
    homeserver.poll_error = None
    assert (await _finish_pending(client))["state"] == "connected"
    assert not homeserver.revocations


@pytest.mark.asyncio
async def test_membership_rebuild_does_not_cancel_pending_login(
    portal: tuple[httpx.AsyncClient, RuntimePaths],
) -> None:
    client, paths = portal
    _publish(paths, toolkit=True, access={"members_of_rooms": ["garden"]})
    config = api_snapshot(main.app).runtime_config
    assert config is not None
    index = AgentReplyMembershipIndex()
    index.invalidate(config, reason="initial policy")
    ready = _AgentReplyMembershipSnapshot(
        policy_signature=_agent_reply_membership_policy_signature(config),
        rooms=(_GrantRoomMembership("garden", _ROOM, True, frozenset({_ALICE})),),
    )
    index._publish(ready)
    bind_test_embedded_runtime(main.app, agent_reply_memberships=index)
    await _login(client, wait=False)
    [login] = account_login.MATRIX_LOGINS._active.values()
    index.invalidate(config, reason="test membership rebuild")
    assert (await client.get(_PATH, headers=_identity(_ALICE))).status_code == 403
    async with asyncio.timeout(5):
        await asyncio.shield(login.task)  # The server approves while the room membership is unavailable.
    index._publish(ready)
    assert (await _get(client))["state"] == "connected"


@pytest.mark.asyncio
async def test_waiting_disconnect_deletes_after_reload(
    portal: tuple[httpx.AsyncClient, RuntimePaths],
    homeserver: _Homeserver,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, paths = portal
    await _login(client)
    manager = account_login.MATRIX_LOGINS
    disconnect = manager.disconnect
    started = asyncio.Event()

    async def deleting(runtime_paths: RuntimePaths, user_id: str) -> account_login.MatrixAccountStatus:
        started.set()
        return await disconnect(runtime_paths, user_id)

    monkeypatch.setattr(manager, "disconnect", deleting)
    homeserver.release = asyncio.Event()
    use = asyncio.create_task(_tool(paths))
    await homeserver.reading.wait()
    delete = asyncio.create_task(client.delete(_PATH, headers=_identity(_ALICE)))
    await started.wait()
    assert not delete.done()
    _matrix_env(paths, MATRIX_HOMESERVER="http://127.0.0.1:1")
    homeserver.release.set()
    assert (await use)["status"] == "ok"
    response = await delete
    assert response.status_code == 200, response.text
    assert response.json()["state"] == "disconnected"
    assert not await manager.has_login(paths, _ALICE)
    assert homeserver.revocations == ["new-refresh", "new-access"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("committed", "cancel"),
    [(True, True), (False, True), (False, False)],
    ids=["cancel-after-commit", "cancel-pending", "disconnect-pending"],
)
async def test_delete_during_reconnect(
    portal: tuple[httpx.AsyncClient, RuntimePaths],
    homeserver: _Homeserver,
    committed: bool,
    cancel: bool,
) -> None:
    client, paths = portal
    await _login(client)
    homeserver.login_tokens = ("replacement-access", "replacement-refresh")
    homeserver.release_revoke = asyncio.Event() if committed else None
    if not committed:
        homeserver.poll_error = "authorization_pending"
    await _login(client, wait=False)
    [login] = account_login.MATRIX_LOGINS._active.values()
    try:
        async with asyncio.timeout(5):
            if committed:
                await homeserver.revoking.wait()
            status = await _get(client)
            assert status["state"] == ("connected" if committed else "pending")
            assert (status["challenge"] is None) is committed
            response = await client.request("DELETE", _PENDING if cancel else _PATH, headers=_identity(_ALICE), json={})
            assert response.status_code == 200, response.text
            assert response.json()["state"] == ("connected" if cancel else "disconnected")
            assert login.cancelled.is_set() is not committed
    finally:
        if homeserver.release_revoke is not None:
            homeserver.release_revoke.set()
    async with asyncio.timeout(5):
        await asyncio.shield(login.task)
    assert await account_login.MATRIX_LOGINS.has_login(paths, _ALICE) is cancel
    assert homeserver.revocations == (["old-refresh", "old-access"] if committed or not cancel else [])


@pytest.mark.asyncio
async def test_shutdown_revokes_an_issued_unsaved_grant(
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
    [login] = manager._active.values()
    monkeypatch.setattr("mindroom.runtime_shutdown._PROCESS_SHUTDOWN_CLOSERS", [])
    close_at_process_shutdown(manager.close_all)
    closer = asyncio.create_task(run_process_shutdown_closers())
    await asyncio.sleep(0)
    homeserver.release_verify.set()
    await closer
    assert login.cancelled.is_set()
    assert not await manager.has_login(paths, _ALICE)
    assert homeserver.revocations == ["old-refresh", "old-access"]
