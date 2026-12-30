"""Exercise the Codex login manager at the OpenAI HTTP boundary."""
# ruff: noqa: D103

from __future__ import annotations

import asyncio
import json
import logging
import ssl
import stat
import time
from contextlib import contextmanager
from datetime import UTC, datetime
from threading import Event
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, Mock
from urllib.parse import parse_qs

import httpx
import pytest
import pytest_asyncio

from mindroom.constants import resolve_runtime_paths
from mindroom.file_locks import advisory_file_lock
from mindroom.providers.openai import codex_auth, codex_login
from mindroom.providers.openai.codex_auth import (
    CodexLoginStatus,
    codex_account_id,
    codex_login_status,
    shared_codex_home,
    user_codex_home,
    write_codex_auth,
)
from mindroom.providers.openai.codex_login import CodexLoginUnavailableError, _CodexLoginManager
from mindroom.providers.pipeline import fallback
from tests.providers.openai_family_support import unsigned_jwt

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable, Iterator
    from pathlib import Path

    from mindroom.constants import RuntimePaths
    from mindroom.credentials.manager import CredentialsManager

pytestmark = pytest.mark.asyncio

_USER, _OTHER = "@alice:example.org", "@bob:example.org"
_DEVICE = {"device_auth_id": "test-device", "user_code": "TEST-CODE"}
_GRANT = {"authorization_code": "test-authorization", "code_verifier": "test-verifier"}
_TOKENS = {"access_token": "new-access", "refresh_token": "new-refresh"}
_ORIGINAL = {
    "auth_mode": "chatgpt",
    "tokens": {"access_token": unsigned_jwt({"exp": 4102444800}), "refresh_token": "old-refresh"},
}
_LEAKED = " ".join([*_DEVICE.values(), *_GRANT.values(), *_TOKENS.values()])
_START, _POLL, _EXCHANGE = "/api/accounts/deviceauth/usercode", "/api/accounts/deviceauth/token", "/oauth/token"
type _MockAuth = Callable[[Callable[[httpx.Request], Awaitable[httpx.Response]]], list[httpx.AsyncClient]]
type _DeviceAuth = tuple[asyncio.Event, list[httpx.AsyncClient]]
type _TestLogin = tuple[_CodexLoginManager, RuntimePaths]


@pytest.fixture
def mock_auth(monkeypatch: pytest.MonkeyPatch) -> _MockAuth:
    """Install a transport without touching the portal's separate ASGI client."""

    def install(handler: Callable[[httpx.Request], Awaitable[httpx.Response]]) -> list[httpx.AsyncClient]:
        clients: list[httpx.AsyncClient] = []

        def client(_: RuntimePaths) -> httpx.AsyncClient:
            clients.append(httpx.AsyncClient(transport=httpx.MockTransport(handler)))
            return clients[-1]

        monkeypatch.setattr(codex_login, "_http_client", client)
        return clients

    return install


@pytest.fixture
def device_auth(mock_auth: _MockAuth) -> _DeviceAuth:
    """Hold a poll open until the user authorizes it or the client cancels."""
    authorized = asyncio.Event()
    tokens = {**_TOKENS, "id_token": unsigned_jwt({})}

    async def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == _POLL:
            await authorized.wait()
        return httpx.Response(200, json={_START: _DEVICE, _POLL: _GRANT, _EXCHANGE: tokens}[path])

    return authorized, mock_auth(handler)


@pytest_asyncio.fixture
async def login(tmp_path: Path) -> AsyncIterator[_TestLogin]:
    manager = _CodexLoginManager()
    yield manager, resolve_runtime_paths(storage_path=tmp_path, process_env={})
    await manager.close_all()


async def _settled(manager: _CodexLoginManager, paths: RuntimePaths) -> codex_login.CodexLoginChallenge:
    async with asyncio.timeout(5):
        while True:
            _, challenge = await manager.snapshot(paths, _USER)
            if challenge is not None and challenge.status != "pending":
                return challenge


async def test_http_client_uses_runtime_tls_trust(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    paths = resolve_runtime_paths(storage_path=tmp_path, process_env={"SSL_CERT_FILE": str(tmp_path / "ca.pem")})
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    trust = Mock(return_value=context)
    client = Mock(spec=httpx.AsyncClient)
    monkeypatch.setattr(codex_login, "verifying_ssl_context", trust)
    monkeypatch.setattr(httpx, "AsyncClient", client)

    assert codex_login._http_client(paths) is client.return_value
    trust.assert_called_once_with(paths.process_env, shared=False)
    assert client.call_args.kwargs["verify"] is context


@pytest.mark.parametrize(
    ("code_key", "interval", "delay"),
    [("usercode", "2", 2), ("user_code", 0, 1), ("user_code", None, 5)],
)
async def test_device_flow_exchanges_once_and_publishes_tokens(
    login: _TestLogin,
    monkeypatch: pytest.MonkeyPatch,
    mock_auth: _MockAuth,
    *,
    code_key: str,
    interval: int | str | None,
    delay: int,
) -> None:
    manager, paths = login
    sleep = AsyncMock()
    wall = Mock(return_value=1000.0)
    monkeypatch.setattr(codex_login, "time", Mock(time=wall, monotonic=lambda: 10.0))
    monkeypatch.setattr(codex_login, "asyncio", Mock(wraps=asyncio, sleep=sleep))
    monkeypatch.setenv("PATH", str(paths.storage_root))
    id_token = unsigned_jwt({"https://api.openai.com/auth": {"chatgpt_account_id": "fixture-account"}})
    calls = iter([_START, _POLL, _POLL, _POLL, _EXCHANGE])
    polls = iter([403, 404, 200])

    async def handler(request: httpx.Request) -> httpx.Response:
        path = next(calls)
        assert request.method == "POST"
        assert str(request.url) == f"https://auth.openai.com{path}"
        if path == _START:
            assert json.loads(request.content) == {"client_id": "app_EMoamEEZ73f0CkXaXp7hrann"}
            body = {"device_auth_id": _DEVICE["device_auth_id"], code_key: _DEVICE["user_code"]}
            return httpx.Response(201, json=body if interval is None else {**body, "interval": interval})
        if path == _POLL:
            assert json.loads(request.content) == _DEVICE
            status = next(polls)
            if status == 403:
                wall.return_value += 3600  # A wall-clock jump must not expire an in-flight poll.
            return httpx.Response(status, json=_GRANT)
        assert request.headers["content-type"] == "application/x-www-form-urlencoded"
        assert parse_qs(request.content.decode()) == {
            "grant_type": ["authorization_code"],
            "code": [_GRANT["authorization_code"]],
            "redirect_uri": ["https://auth.openai.com/deviceauth/callback"],
            "client_id": ["app_EMoamEEZ73f0CkXaXp7hrann"],
            "code_verifier": [_GRANT["code_verifier"]],
        }
        return httpx.Response(200, json={**_TOKENS, "id_token": id_token})

    clients = mock_auth(handler)
    key = f"model:codex:user:{user_codex_home(paths.storage_root, _USER).name}"
    monkeypatch.setitem(fallback._COOLDOWN_UNTIL, key, 3.0)
    first, second = await asyncio.gather(manager.start_login(paths, _USER), manager.start_login(paths, _USER))
    assert first is second
    assert len(bytes.fromhex(first.login_id)) == 16
    assert first.verification_url == "https://auth.openai.com/codex/device"
    assert (first.user_code, first.expires_at) == (_DEVICE["user_code"], 1900.0)
    assert _DEVICE["user_code"] not in repr(first)
    result = await _settled(manager, paths)
    assert (result.status, result.user_code, result.verification_url) == ("completed", "", "")
    assert [item.args for item in sleep.await_args_list] == [(delay,), (delay,)]
    assert list(calls) == []
    [client] = clients
    assert client.is_closed
    auth_file = user_codex_home(paths.storage_root, _USER) / "auth.json"
    saved = json.loads(auth_file.read_bytes())
    assert saved["auth_mode"] == "chatgpt"
    assert saved["tokens"] == {**_TOKENS, "id_token": id_token, "account_id": "fixture-account"}
    assert codex_account_id(codex_home=auth_file.parent) == "fixture-account"
    assert datetime.fromisoformat(saved["last_refresh"]).tzinfo == UTC
    assert saved["last_refresh"].endswith("Z")
    assert stat.S_IMODE(auth_file.stat().st_mode) == 0o600
    assert key not in fallback._COOLDOWN_UNTIL


@pytest.mark.parametrize(
    ("path", "fault"),
    [
        (_START, httpx.Response(404, text=_LEAKED)),
        (_START, httpx.Response(503, text=_LEAKED)),
        (_START, httpx.Response(200, text=f"invalid JSON: {_LEAKED}")),
        (_START, httpx.Response(200, json={})),
        (_START, httpx.Response(200, json={**_DEVICE, "interval": "invalid"})),
        (_START, httpx.ConnectError),
        (_POLL, httpx.Response(500, text=_LEAKED)),
        (_POLL, httpx.ReadError),
        (_POLL, httpx.Response(200, json={"authorization_code": "test-authorization"})),
        (_EXCHANGE, httpx.Response(401, text=_LEAKED)),
        (_EXCHANGE, httpx.Response(200, json={"access_token": "new-access"})),
        pytest.param(_EXCHANGE, httpx.Response(200, json=_TOKENS), id="missing-id"),
        pytest.param(_EXCHANGE, httpx.Response(200, json={**_TOKENS, "id_token": ""}), id="empty-id"),
        pytest.param(_EXCHANGE, httpx.Response(200, json={**_TOKENS, "id_token": "not-a-jwt"}), id="bad-jwt"),
        (_EXCHANGE, httpx.ReadTimeout),
    ],
)
async def test_failures_are_sanitized_and_never_replace_saved_credentials(
    login: _TestLogin,
    mock_auth: _MockAuth,
    caplog: pytest.LogCaptureFixture,
    path: str,
    fault: httpx.Response | type[httpx.HTTPError],
) -> None:
    manager, paths = login
    home = user_codex_home(paths.storage_root, _USER)
    write_codex_auth(home, _ORIGINAL)
    original = (home / "auth.json").read_bytes()
    assert codex_login_status(codex_home=home).signed_in
    attempts = 0
    caplog.set_level(logging.DEBUG)

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        if request.url.path != path:
            return httpx.Response(200, json={_START: _DEVICE, _POLL: _GRANT}[request.url.path])
        attempts += 1
        if isinstance(fault, httpx.Response):
            return fault
        raise fault(_LEAKED)

    clients = mock_auth(handler)
    if path == _START:
        with pytest.raises(CodexLoginUnavailableError) as unavailable:
            await manager.start_login(paths, _USER)
        (message,) = unavailable.value.args
        assert message == (
            "Device code sign-in is not enabled on the OpenAI auth server."
            if isinstance(fault, httpx.Response) and fault.status_code == 404
            else "Could not start Codex sign-in. Try again."
        )
        assert (await manager.snapshot(paths, _USER))[1] is None
    else:
        await manager.start_login(paths, _USER)
        result = await _settled(manager, paths)
        assert (result.status, result.user_code, result.verification_url) == ("failed", "", "")
        assert (message := result.error) == "Codex sign-in did not complete. Try again."
    assert all(secret not in f"{message} {caplog.text}" for secret in _LEAKED.split())
    assert attempts == 1
    [client] = clients
    assert client.is_closed
    assert (home / "auth.json").read_bytes() == original


async def test_usercode_timeout_settles_failed(
    login: _TestLogin,
    mock_auth: _MockAuth,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manager, paths = login
    attempt: asyncio.Task[object] | None = None

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempt
        assert request.url.path == _START
        attempt = asyncio.current_task()
        await asyncio.Event().wait()
        pytest.fail("The stalled usercode request was not canceled")

    clients = mock_auth(handler)
    monkeypatch.setattr(codex_login, "_START_TIMEOUT", 0)
    with pytest.raises(CodexLoginUnavailableError, match="Could not start Codex sign-in"):
        await manager.start_login(paths, _USER)
    assert attempt is not None
    assert attempt.result() == "failed"
    assert (await manager.snapshot(paths, _USER))[1] is None
    [client] = clients
    assert client.is_closed


@pytest.mark.parametrize("end", ["cancel", "shutdown", "disconnect", "expire"])
async def test_pending(login: _TestLogin, monkeypatch: pytest.MonkeyPatch, device_auth: _DeviceAuth, end: str) -> None:
    manager, paths = login
    home = user_codex_home(paths.storage_root, _USER)
    write_codex_auth(home, _ORIGINAL)
    auth_file = home / "auth.json"
    original = auth_file.read_bytes()
    _, clients = device_auth
    monkeypatch.setattr(codex_login, "_MAX_ACTIVE_LOGINS", 1)
    if end == "expire":
        monkeypatch.setattr(codex_login, "_LOGIN_TTL", 0.05)
    await manager.start_login(paths, _USER)
    if end == "expire":
        result = await _settled(manager, paths)
        assert (result.status, result.user_code, result.error) == ("expired", "", None)
    else:
        with pytest.raises(CodexLoginUnavailableError, match="Too many Codex sign-ins"):
            await manager.start_login(paths, _OTHER)
        if end == "cancel":
            await manager.cancel_login(paths, _USER)
        elif end == "shutdown":
            await manager.close_all()
        else:
            assert await manager.disconnect(paths, _USER)
        assert (await manager.snapshot(paths, _USER))[1] is None
    assert clients[0].is_closed
    assert auth_file.exists() == (end != "disconnect")
    if auth_file.exists():
        assert auth_file.read_bytes() == original
    await manager.start_login(paths, _OTHER)
    await manager.close_all()
    assert all(client.is_closed for client in clients)


async def test_snapshot_race(login: _TestLogin, device_auth: _DeviceAuth, monkeypatch: pytest.MonkeyPatch) -> None:
    manager, paths = login
    started, release = Event(), Event()
    clock = Mock(return_value=1000.0)
    monkeypatch.setattr(codex_login, "time", Mock(wraps=time, time=clock))

    def read(*, codex_home: Path, credentials_manager: CredentialsManager) -> CodexLoginStatus:
        status = codex_login_status(codex_home=codex_home, credentials_manager=credentials_manager)
        if not started.is_set():
            started.set()
            assert release.wait(5)
        return status

    monkeypatch.setattr(codex_login, "codex_login_status", read)
    await manager.start_login(paths, _USER)
    async with asyncio.TaskGroup() as tasks:
        stale = tasks.create_task(manager.snapshot(paths, _USER))
        try:
            assert await asyncio.to_thread(started.wait, 5)
            clock.return_value += 90
            device_auth[0].set()
            challenge = await _settled(manager, paths)
        finally:
            release.set()
    status, result = stale.result()
    assert status.signed_in
    assert result is challenge
    assert challenge.status == "completed"
    clock.return_value += 59
    assert (await manager.snapshot(paths, _USER))[1] is challenge
    clock.return_value += 1
    assert (await manager.snapshot(paths, _USER))[1] is None


async def test_shared_slot_bypasses_user_cap_and_disconnect_drains_publication(
    login: _TestLogin,
    device_auth: _DeviceAuth,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manager, paths = login
    monkeypatch.setattr(codex_login, "_MAX_ACTIVE_LOGINS", 1)
    started, release = Event(), Event()

    def blocked_write(
        home: Path,
        payload: dict[str, object],
        *,
        credentials_manager: CredentialsManager,
        before_write: Callable[[], bool] | None,
    ) -> str | None:
        if home == shared_codex_home(paths.storage_root):
            started.set()
            assert release.wait(5)
        return write_codex_auth(home, payload, credentials_manager=credentials_manager, before_write=before_write)

    monkeypatch.setattr(codex_login, "write_codex_auth", blocked_write)
    await manager.start_login(paths, _USER)
    with pytest.raises(CodexLoginUnavailableError, match="Too many Codex sign-ins"):
        await manager.start_login(paths, _OTHER)
    await manager.start_shared_login(paths)
    device_auth[0].set()
    try:
        assert await asyncio.to_thread(started.wait, 5)
        async with asyncio.TaskGroup() as tasks:
            disconnect = tasks.create_task(manager.disconnect_shared(paths))
            await asyncio.sleep(0)  # Let disconnect enter the drain before letting publication finish.
            assert not disconnect.done()
            release.set()
        assert disconnect.result()
    finally:
        release.set()
    assert (await manager.shared_snapshot(paths))[0].has_credentials is False
    assert (await _settled(manager, paths)).status == "completed"
    assert (await manager.snapshot(paths, _USER))[0].signed_in


async def test_shared_login_rechecks_authorization_after_waiting_for_refresh_lock(
    login: _TestLogin,
    device_auth: _DeviceAuth,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manager, paths = login
    home = shared_codex_home(paths.storage_root)
    lock = home / "auth.json.lock"
    authorized, waiting = Event(), Event()
    authorized.set()

    @contextmanager
    def tracked_lock(path: Path) -> Iterator[None]:
        assert path == lock
        waiting.set()
        with advisory_file_lock(path):
            yield

    monkeypatch.setattr(codex_auth, "advisory_file_lock", tracked_lock)
    changed = Mock()
    monkeypatch.setattr(codex_login, "_credentials_changed", changed)
    with advisory_file_lock(lock):
        await manager.start_shared_login(paths, can_publish=authorized.is_set)
        [attempt] = manager._active.values()
        device_auth[0].set()
        assert await asyncio.to_thread(waiting.wait, 5)
        assert not attempt.task.done()
        authorized.clear()

    assert await asyncio.wait_for(attempt.task, timeout=5) == "failed"
    assert not (home / "auth.json").exists()
    changed.assert_not_called()
