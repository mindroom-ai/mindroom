"""Public Computer routes deny unauthenticated callers independently of dashboard auth."""

import asyncio
import json
import threading
from collections.abc import AsyncIterator, Iterator
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from typing import Literal, Never, cast
from unittest.mock import AsyncMock, MagicMock

import aiohttp
import anyio
import httpx
import pytest
from fastapi import FastAPI, Request, WebSocket
from fastapi.testclient import TestClient
from nio.exceptions import LocalProtocolError, RemoteTransportError
from starlette.testclient import WebSocketDenialResponse
from starlette.websockets import WebSocketDisconnect
from structlog.testing import capture_logs

from mindroom.agent_reply_membership import AgentReplyMembershipIndex
from mindroom.api import computers, config_lifecycle
from mindroom.api import main as api_main
from mindroom.api import workers as workers_api
from mindroom.api.app_state import app_state, ensure_app_state
from mindroom.api.computers import router
from mindroom.constants import resolve_runtime_paths
from mindroom.orchestration.computer_runtime import ComputerRuntimeCoordinator
from mindroom.origins import allowed_client_origins
from mindroom.runtime_env_policy import COMPUTER_ALLOWED_ORIGINS_ENV
from mindroom.worker_computer.client import computer_request
from mindroom.worker_computer.protocol import BrowserSession, ComputerStatus
from mindroom.worker_computer.sessions import ComputerError, ComputerSession, ComputerSessionStore, ComputerTarget
from mindroom.workers.backend import WorkerBackend
from mindroom.workers.models import WorkerHandle, WorkerMaintenanceResult
from tests.computer_helpers import ComputerPeer, authorized_target, computer_app

type Gateway = tuple[TestClient, ComputerPeer, FastAPI]


def test_public_control_requires_session_bearer_and_returns_no_store() -> None:
    """Public control requires session bearer and returns no store."""
    app = FastAPI()
    ensure_app_state(app)
    app.include_router(router)
    with TestClient(app) as client:
        response = client.post("/api/computers/sessions/missing/control", json={"action": "take"})
        assert response.status_code == 401
        assert response.headers["cache-control"] == "no-store"


@pytest.fixture
def gateway(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Gateway]:
    """Gateway."""
    peer = ComputerPeer(expected_audience="http://localhost:8765")
    app = computer_app(peer, tmp_path)
    monkeypatch.setattr(computers, "_resolve_worker", lambda *_args, **_kwargs: peer.handle)
    with TestClient(app) as client:
        yield client, peer, app


def create(client: TestClient, headers: dict[str, str] | None = None) -> httpx.Response:
    """Create."""
    return client.post(
        "/api/computers/sessions",
        json={
            "openid_token": {
                "access_token": "openid-secret",
                "token_type": "Bearer",
                "matrix_server_name": "example.org",
                "expires_in": 60,
            },
            "room_id": "!room:example.org",
            "agent_user_id": "@agent:example.org",
        },
        headers=headers,
    )


def test_public_session_lifecycle_and_scope_revocation(gateway: Gateway) -> None:
    """Public session lifecycle and scope revocation."""
    client, peer, _app = gateway
    response = create(client)
    assert response.status_code == 200, response.text
    session = response.json()
    assert set(session) == {"session_id", "session_token", "state", "mode", "expires_at"}
    assert session["mode"] == "view"
    path = "/api/computers/sessions/" + session["session_id"]
    headers = {"Authorization": "Bearer " + session["session_token"]}
    assert client.get(path).status_code == 401
    assert client.post(path + "/control", headers=headers, json={"action": "take"}).status_code == 409
    status = client.get(path, headers=headers)
    assert "session_token" not in status.json()
    assert status.headers["cache-control"] == "no-store"
    assert "worker-secret" not in status.text
    assert create(client).status_code == 200
    assert create(client).status_code == 429
    peer.allowed = False
    assert client.get(path, headers=headers).status_code == 403
    assert client.get(path, headers=headers).status_code == 401
    assert all("secret" not in url for url, _ in peer.requests)
    assert all(header == "worker-secret" for _, header in peer.requests)


@pytest.mark.parametrize(
    "failure",
    [
        aiohttp.ClientConnectionError,
        aiohttp.ClientPayloadError,
        LocalProtocolError,
        RemoteTransportError,
        OSError,
        TimeoutError,
        None,
    ],
)
@pytest.mark.parametrize("phase", ["create", "status", "upgrade"])
def test_authorization_transport_failure_is_sanitized_and_revokes_session(
    gateway: Gateway,
    failure: type[Exception] | None,
    phase: str,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Expected transport outages never escape as framework errors or retain failed capabilities."""
    client, _, app = gateway
    session = create(client).json()
    path = "/api/computers/sessions/" + session["session_id"]
    headers = {"Authorization": "Bearer " + session["session_token"]}
    ticket = client.post(path + "/stream-ticket", headers=headers).json()["ticket"]
    state = app_state(app)
    assert state.computer_runtime is not None
    state.computer_runtime = (
        None
        if failure is None
        else replace(
            state.computer_runtime,
            authorize=AsyncMock(
                side_effect=failure("https://matrix.example.org/members?access_token=transport-secret"),
            ),
        )
    )
    if phase == "upgrade":
        with (
            pytest.raises(WebSocketDenialResponse) as denied,
            client.websocket_connect(
                path + "/stream",
                subprotocols=["binary", "mindroom-ticket." + ticket],
                headers={"Origin": "https://chat.example.org"},
            ),
        ):
            pass
        response = denied.value
    else:
        response = create(client) if phase == "create" else client.get(path, headers=headers)
    assert response.status_code == 503
    assert response.headers["cache-control"] == "no-store"
    assert set(response.json()) == {"detail"}
    assert len(response.json()["detail"]) < 200
    assert "transport-secret" not in response.text + caplog.text
    if phase != "create":
        assert client.get(path, headers=headers).status_code == 401


def test_active_stream_authorization_transport_failure_revokes_control(
    gateway: Gateway,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A later Matrix outage closes the active controller and revokes its bearer."""
    client, _, app = gateway
    monkeypatch.setattr(computers, "_STREAM_RECHECK_SECONDS", 0.01)
    session = create(client).json()
    path = "/api/computers/sessions/" + session["session_id"]
    headers = {"Authorization": "Bearer " + session["session_token"]}
    ticket = client.post(path + "/stream-ticket", headers=headers).json()["ticket"]
    with client.websocket_connect(
        path + "/stream",
        subprotocols=["binary", "mindroom-ticket." + ticket],
        headers={"Origin": "https://chat.example.org"},
    ) as websocket:
        assert websocket.receive_bytes() == b"screen"
        assert client.post(path + "/control", headers=headers, json={"action": "take"}).json()["mode"] == "control"
        state = app_state(app)
        assert state.computer_runtime is not None
        state.computer_runtime = replace(
            state.computer_runtime,
            authorize=AsyncMock(side_effect=aiohttp.ServerDisconnectedError("transport-secret")),
        )
        with pytest.raises(WebSocketDisconnect):
            websocket.receive_bytes()
    assert client.get(path, headers=headers).status_code == 401


@pytest.mark.parametrize("protocol_format", ["split", "combined", "combined_whitespace"])
@pytest.mark.parametrize("offer", ["valid", "duplicate", "missing_binary", "missing_ticket"])
def test_stream_ticket_scope_representations(gateway: Gateway, protocol_format: str, offer: str) -> None:
    """Raw header lines and normalized ASGI tokens enforce the same ticket contract, including replay rejection."""
    client, _, app = gateway
    session = create(client).json()
    path = "/api/computers/sessions/" + session["session_id"]
    headers = {"Authorization": "Bearer " + session["session_token"]}
    ticket = client.post(path + "/stream-ticket", headers=headers).json()["ticket"]
    protocols = ["binary", "mindroom-ticket." + ticket]
    if offer == "duplicate":
        protocols.append(protocols[-1])
    elif offer == "missing_binary":
        protocols.pop(0)
    elif offer == "missing_ticket":
        protocols.pop()
    if protocol_format == "combined":
        protocols = [", \t".join(protocols)]
    elif protocol_format == "combined_whitespace":
        protocols = [" " + " ,\t ".join(protocols) + " "]
    # TestClient splits the header itself, masking Uvicorn SansIO's raw scope.
    websocket = WebSocket(
        {
            "type": "websocket",
            "app": app,
            "headers": [(b"origin", b"https://chat.example.org")],
            "subprotocols": protocols,
        },
        receive=AsyncMock(),
        send=AsyncMock(),
    )
    if offer == "valid":
        assert computers._stream_session(websocket, session["session_id"]).session_id == session["session_id"]
        with pytest.raises(ComputerError) as replayed:
            computers._stream_session(websocket, session["session_id"])
        assert replayed.value.status_code == 401
    else:
        with pytest.raises(ComputerError, match="A computer stream ticket is required") as denied:
            computers._stream_session(websocket, session["session_id"])
        assert denied.value.status_code == 401


@pytest.mark.parametrize("combined_protocols", [False, True])
def test_stream_watch_take_release_reconnect_and_stop(gateway: Gateway, *, combined_protocols: bool) -> None:
    """Stream watch take release reconnect and stop."""
    client, _peer, _app = gateway
    session = create(client).json()
    path = "/api/computers/sessions/" + session["session_id"]
    headers = {"Authorization": "Bearer " + session["session_token"]}

    def protocols() -> list[str]:
        ticket = client.post(path + "/stream-ticket", headers=headers).json()["ticket"]
        values = ["binary", "mindroom-ticket." + ticket]
        return [", ".join(values)] if combined_protocols else values

    initial = protocols()
    with client.websocket_connect(
        path + "/stream",
        subprotocols=initial,
        headers={"Origin": "https://chat.example.org"},
    ) as ws:
        assert ws.accepted_subprotocol == "binary"
        assert ws.receive_bytes() == b"screen"
        ws.send_bytes(b"input")
        assert ws.receive_bytes() == b"view"
        assert client.post(path + "/control", headers=headers, json={"action": "take"}).json()["mode"] == "control"
        ws.send_bytes(b"input")
        assert ws.receive_bytes() == b"control"
        assert client.post(path + "/control", headers=headers, json={"action": "release"}).json()["mode"] == "view"
        with pytest.raises(WebSocketDisconnect):
            ws.receive_bytes()
    with (
        pytest.raises(WebSocketDenialResponse),
        client.websocket_connect(
            path + "/stream",
            subprotocols=initial,
            headers={"Origin": "https://chat.example.org"},
        ),
    ):
        pass
    with client.websocket_connect(
        path + "/stream",
        subprotocols=protocols(),
        headers={"Origin": "https://chat.example.org"},
    ) as ws:
        assert ws.receive_bytes() == b"screen"
        assert client.post(path + "/control", headers=headers, json={"action": "stop"}).json()["state"] == "stopped"
        with pytest.raises(WebSocketDisconnect):
            ws.receive_bytes()
    assert client.get(path, headers=headers).status_code == 401
    assert create(client).json()["state"] == "ready"


@pytest.mark.asyncio
async def test_worker_text_ends_the_desktop_stream() -> None:
    """The desktop stream is all RFB, so text from the worker ends it before anything after it reaches the viewer."""
    websocket = AsyncMock()

    async def worker() -> AsyncIterator[aiohttp.WSMessage]:
        yield aiohttp.WSMessage(aiohttp.WSMsgType.BINARY, b"screen", None)
        yield aiohttp.WSMessage(aiohttp.WSMsgType.TEXT, "status", None)
        yield aiohttp.WSMessage(aiohttp.WSMsgType.BINARY, b"frame", None)

    await computers._downstream(websocket, cast("aiohttp.ClientWebSocketResponse", worker()))
    websocket.send_bytes.assert_awaited_once_with(b"screen")
    websocket.send_text.assert_not_called()


@pytest.mark.parametrize("failure", ["origin", "missing", "expired", "generation", "config"])
def test_stream_fails_closed_before_upgrade(gateway: Gateway, failure: str) -> None:
    """Stream fails closed before upgrade."""
    client, peer, app = gateway
    session = create(client).json()
    path = "/api/computers/sessions/" + session["session_id"]
    headers = {"Authorization": "Bearer " + session["session_token"]}
    ticket = client.post(path + "/stream-ticket", headers=headers).json()["ticket"]
    protocols = ["binary", "mindroom-ticket." + ticket]
    origin = "https://chat.example.org"
    if failure == "origin":
        origin = "https://evil.example.org"
    elif failure == "missing":
        protocols = ["binary"]
    elif failure == "expired":
        peer.now += 31
    elif failure == "generation":
        state = app_state(app)
        state.computer_sessions.get(session["session_id"]).generation = "stale"
    else:
        config_lifecycle.require_api_state(app).snapshot.generation += 1
    with (
        pytest.raises(WebSocketDenialResponse),
        client.websocket_connect(path + "/stream", subprotocols=protocols, headers={"Origin": origin}),
    ):
        pass


def test_malformed_openid_does_not_echo_secret(gateway: Gateway) -> None:
    """Malformed openid does not echo secret."""
    client, _, _ = gateway
    response = client.post("/api/computers/sessions", json={"openid_token": {"access_token": "do-not-echo"}})
    assert response.status_code == 401
    assert "do-not-echo" not in response.text
    assert response.headers["cache-control"] == "no-store"


def test_computer_cors_uses_exact_origins_and_no_store(gateway: Gateway) -> None:
    """Dashboard wildcard CORS cannot grant a computer browser origin."""
    client, _, _ = gateway
    for origin, expected in [("https://chat.example.org", 200), ("https://evil.example.org", 400)]:
        response = client.options(
            "/api/computers/sessions",
            headers={"Origin": origin, "Access-Control-Request-Method": "POST"},
        )
        assert response.status_code == expected
        assert response.headers["cache-control"] == "no-store"
        assert response.headers.get("access-control-allow-origin") == (origin if expected == 200 else None)


def test_delete_and_expiry_close_controlling_stream(gateway: Gateway) -> None:
    """Capability revocation closes the worker connection and releases ownership."""
    client, peer, _ = gateway
    session = create(client).json()
    path = "/api/computers/sessions/" + session["session_id"]
    headers = {"Authorization": "Bearer " + session["session_token"]}
    ticket = client.post(path + "/stream-ticket", headers=headers).json()["ticket"]
    with client.websocket_connect(
        path + "/stream",
        subprotocols=["binary", "mindroom-ticket." + ticket],
        headers={"Origin": "https://chat.example.org"},
    ) as websocket:
        assert websocket.receive_bytes() == b"screen"
        assert client.post(path + "/control", headers=headers, json={"action": "take"}).json()["mode"] == "control"
        peer.now += 3600
        assert client.get(path, headers=headers).status_code == 401
        with pytest.raises(WebSocketDisconnect):
            websocket.receive_bytes()
    next_session = create(client).json()
    path = "/api/computers/sessions/" + next_session["session_id"]
    headers = {"Authorization": "Bearer " + next_session["session_token"]}
    assert client.delete(path, headers=headers).status_code == 204
    assert client.get(path, headers=headers).status_code == 401


@pytest.mark.parametrize(
    ("status", "subject", "expected"),
    [
        (401, "@alice:example.org", 401),
        (503, "@alice:example.org", 503),
        (302, "@alice:example.org", 401),
        (200, "@alice:other.org", 401),
        (200, "invalid", 401),
    ],
)
def test_openid_subject_server_and_verifier_failures(
    gateway: Gateway,
    status: int,
    subject: str,
    expected: int,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Reject invalid subjects, redirects and failures without logging verifier credentials."""
    client, peer, _ = gateway
    peer.openid_status = status
    peer.openid_subject = subject
    response = create(client)
    assert response.status_code == expected
    assert "openid-secret" not in response.text
    assert "openid-secret" not in caplog.text


def _set_public_url(app: FastAPI, public_url: str) -> None:
    state = config_lifecycle.require_api_state(app)
    paths = state.snapshot.runtime_paths
    state.snapshot = replace(
        state.snapshot,
        runtime_paths=replace(paths, process_env={**paths.process_env, "MINDROOM_PUBLIC_URL": public_url}),
    )


@pytest.mark.parametrize("token_audience", ["", "https://elsewhere.example.org"], ids=["unbound", "wrong-audience"])
def test_session_creation_binds_openid_to_the_configured_public_url(gateway: Gateway, token_audience: str) -> None:
    """Verify the deployment origin, rejecting unbound tokens and tokens minted for another origin."""
    client, peer, app = gateway
    _set_public_url(app, "https://Mindroom.Example.org:443/some/path")
    peer.expected_audience = token_audience
    response = create(client)
    assert response.status_code == 401
    assert response.json() == {"detail": "Matrix OpenID verification failed."}
    assert response.headers["cache-control"] == "no-store"
    assert not peer.requests
    peer.expected_audience = "https://mindroom.example.org"
    assert create(client).status_code == 200
    assert peer.userinfo_audiences == ["https://mindroom.example.org"] * 3


def test_session_creation_never_takes_the_audience_from_the_host_header(gateway: Gateway) -> None:
    """A replaying backend controls `Host`, so a binding homeserver still sees the configured origin."""
    client, peer, app = gateway
    _set_public_url(app, "https://mindroom.example.org")
    peer.expected_audience = "https://mindroom.example.org"
    assert create(client, headers={"Host": "evil.example.org"}).status_code == 200
    assert peer.userinfo_audiences == ["https://mindroom.example.org"] * 2


@pytest.mark.parametrize(
    ("versions_status", "expected_status", "detail"),
    [
        (200, 403, "Computer sessions need a homeserver that binds OpenID tokens to this deployment."),
        (502, 503, "Could not check whether the homeserver binds OpenID tokens."),
    ],
)
def test_session_creation_requires_confirmed_binding(
    gateway: Gateway,
    versions_status: int,
    expected_status: int,
    detail: str,
) -> None:
    """Successful userinfo is insufficient if binding is disabled or the capability probe fails."""
    client, peer, _ = gateway
    peer.expected_audience = None
    peer.versions_status = versions_status
    response = create(client)
    assert response.status_code == expected_status
    assert response.json() == {"detail": detail}
    assert not peer.requests


def test_session_creation_requires_a_usable_deployment_origin(gateway: Gateway) -> None:
    """Even a binding-capable server can accept an unbound token when no audience is supplied."""
    client, peer, app = gateway
    _set_public_url(app, "mindroom.example.org")
    peer.expected_audience = ""
    response = create(client)
    assert response.status_code == 403
    assert response.json() == {
        "detail": "Computer sessions need a homeserver that binds OpenID tokens to this deployment.",
    }
    assert peer.userinfo_audiences == [None]
    assert not peer.requests


def test_session_refused_at_another_address_names_the_public_url_setting(gateway: Gateway) -> None:
    """Chat binds the token to the address it opened, so a refusal there tells the operator to set MINDROOM_PUBLIC_URL."""
    client, peer, _ = gateway
    peer.expected_audience = "http://10.42.0.6:8765"
    response = create(client, headers={"Host": "10.42.0.6:8765"})
    assert response.status_code == 401
    assert "set MINDROOM_PUBLIC_URL to it." in response.text
    assert "if MindRoom is opened at http://10.42.0.6:8765," in response.text


def test_changed_config_conflicts_with_existing_session(gateway: Gateway) -> None:
    """An existing bearer cannot survive an API configuration generation change."""
    client, _, app = gateway
    session = create(client).json()
    config_lifecycle.require_api_state(app).snapshot.generation += 1
    response = client.get(
        "/api/computers/sessions/" + session["session_id"],
        headers={"Authorization": "Bearer " + session["session_token"]},
    )
    assert response.status_code == 409


def test_periodic_authorization_revocation_disconnects_controller(
    gateway: Gateway,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A stream rechecks policy even while no HTTP controls are requested."""
    client, peer, _ = gateway
    monkeypatch.setattr(computers, "_STREAM_RECHECK_SECONDS", 0.01)
    session = create(client).json()
    path = "/api/computers/sessions/" + session["session_id"]
    headers = {"Authorization": "Bearer " + session["session_token"]}
    ticket = client.post(path + "/stream-ticket", headers=headers).json()["ticket"]
    with client.websocket_connect(
        path + "/stream",
        subprotocols=["binary", "mindroom-ticket." + ticket],
        headers={"Origin": "https://chat.example.org"},
    ) as websocket:
        assert websocket.receive_bytes() == b"screen"
        assert client.post(path + "/control", headers=headers, json={"action": "take"}).json()["mode"] == "control"
        peer.allowed = False
        with pytest.raises(WebSocketDisconnect):
            websocket.receive_bytes()
    assert client.get(path, headers=headers).status_code == 401


def test_revoking_a_session_closes_its_stream_during_a_running_recheck(
    gateway: Gateway,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Deleting a viewer closes its stream at once, even while a periodic check is still running."""
    client, _peer, _app = gateway
    checked_status = computers._checked_status
    calls = 0

    async def hang_periodic_check(connection: WebSocket, session: ComputerSession) -> object:
        nonlocal calls
        calls += 1
        if calls <= 2:  # stream ticket and stream upgrade
            return await checked_status(connection, session)
        await asyncio.Event().wait()
        raise AssertionError

    monkeypatch.setattr(computers, "_checked_status", hang_periodic_check)
    monkeypatch.setattr(computers, "_STREAM_RECHECK_TIMEOUT_SECONDS", 3600.0)
    session = create(client).json()
    path = "/api/computers/sessions/" + session["session_id"]
    headers = {"Authorization": "Bearer " + session["session_token"]}
    ticket = client.post(path + "/stream-ticket", headers=headers).json()["ticket"]
    with client.websocket_connect(
        path + "/stream",
        subprotocols=["binary", "mindroom-ticket." + ticket],
        headers={"Origin": "https://chat.example.org"},
    ) as websocket:
        assert websocket.receive_bytes() == b"screen"
        assert client.delete(path, headers=headers).status_code == 204
        with pytest.raises(WebSocketDisconnect):
            websocket.receive_bytes()
    assert calls == 3


def test_missing_stream_ticket_denies_upgrade_with_401(gateway: Gateway) -> None:
    """Websocket authentication failures retain the public HTTP error contract."""
    client, _, _ = gateway
    with (
        pytest.raises(WebSocketDenialResponse) as error,
        client.websocket_connect(
            "/api/computers/sessions/missing/stream",
            subprotocols=["binary"],
            headers={"Origin": "https://chat.example.org"},
        ),
    ):
        pass
    assert error.value.status_code == 401
    assert error.value.headers["cache-control"] == "no-store"


def test_worker_maintenance_touches_computer_stream_before_cleanup(
    gateway: Gateway,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The existing cleanup seam protects workers with a live viewer stream."""
    client, _, app = gateway
    session = create(client).json()
    path = "/api/computers/sessions/" + session["session_id"]
    headers = {"Authorization": "Bearer " + session["session_token"]}
    ticket = client.post(path + "/stream-ticket", headers=headers).json()["ticket"]
    actions: list[str] = []
    manager = MagicMock(spec=WorkerBackend)
    manager.touch_worker.side_effect = lambda worker_key: actions.append("touch:" + worker_key)
    monkeypatch.setattr(
        api_main,
        "lease_configured_primary_worker_manager",
        lambda *_args, **_kwargs: nullcontext(manager),
    )
    monkeypatch.setattr(
        workers_api,
        "maintain_workers",
        lambda _manager: actions.append("maintain") or WorkerMaintenanceResult((), ()),
    )
    with client.websocket_connect(
        path + "/stream",
        subprotocols=["binary", "mindroom-ticket." + ticket],
        headers={"Origin": "https://chat.example.org"},
    ) as websocket:
        assert websocket.receive_bytes() == b"screen"
        api_main._cleanup_workers_once(
            config_lifecycle.require_api_state(app).snapshot.runtime_paths,
            touch_live_workers=lambda _manager: None,
            held_worker_keys=computers.active_computer_worker_keys(app),
        )
        assert actions == ["touch:worker", "maintain"]


@pytest.mark.asyncio
async def test_stream_disconnect_drains_and_releases_session_under_cancellation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cancel the handler only after a viewer disconnect has started draining its siblings."""
    peer = ComputerPeer()
    app = computer_app(peer, tmp_path)
    monkeypatch.setattr(computers, "_resolve_worker", lambda *_args, **_kwargs: peer.handle)
    started, draining, proceed, drained = (asyncio.Event() for _ in range(4))

    async def maintain(*_args: object) -> None:
        started.set()
        try:
            await asyncio.Future()
        finally:
            draining.set()
            await proceed.wait()
            drained.set()

    monkeypatch.setattr(computers, "_maintain", maintain)
    messages: asyncio.Queue[dict] = asyncio.Queue()
    messages.put_nowait({"type": "websocket.connect"})
    send = AsyncMock()
    scope = anyio.CancelScope()

    async def disconnect_and_cancel() -> None:
        release_scheduled = False
        try:
            await started.wait()
            assert computers.active_computer_worker_keys(app) == frozenset({"worker"})
            messages.put_nowait({"type": "websocket.disconnect", "code": 1000})
            await draining.wait()
            scope.cancel()
            # Leave the drain blocked for AnyIO's next cancellation delivery.
            asyncio.get_running_loop().call_soon(proceed.set)
            release_scheduled = True
        finally:
            if not release_scheduled:
                proceed.set()

    async with app.router.lifespan_context(app):
        store = app_state(app).computer_sessions
        assert store is not None
        session = store.create(authorized_target())
        session.handle = peer.handle
        session.generation = (await peer.runtime.ensure_started())["generation"]
        ticket = store.issue_stream_ticket(session.session_id).ticket
        websocket = WebSocket(
            {
                "type": "websocket",
                "app": app,
                "headers": [(b"origin", b"https://chat.example.org")],
                "subprotocols": ["binary", f"mindroom-ticket.{ticket}"],
            },
            messages.get,
            send,
        )
        async with asyncio.timeout(5), anyio.create_task_group() as group:
            group.start_soon(disconnect_and_cancel)
            with scope:
                await computers.stream(websocket, session.session_id)

            assert scope.cancelled_caught
            assert drained.is_set()
            assert session.stream is None
            assert computers.active_computer_worker_keys(app) == frozenset()
            send.assert_awaited_with({"type": "websocket.close", "code": 1008, "reason": ""})


def test_orchestrator_unbind_revokes_active_stream(gateway: Gateway, monkeypatch: pytest.MonkeyPatch) -> None:
    """Orchestrator shutdown and entity reload revoke viewer credentials immediately."""
    client, _, app = gateway
    monkeypatch.setattr(api_main, "app", app)
    session = create(client).json()
    path = "/api/computers/sessions/" + session["session_id"]
    headers = {"Authorization": "Bearer " + session["session_token"]}
    ticket = client.post(path + "/stream-ticket", headers=headers).json()["ticket"]
    paths = config_lifecycle.require_api_state(app).snapshot.runtime_paths
    coordinator = ComputerRuntimeCoordinator(paths, AgentReplyMembershipIndex(), AsyncMock())
    with client.websocket_connect(
        path + "/stream",
        subprotocols=["binary", "mindroom-ticket." + ticket],
        headers={"Origin": "https://chat.example.org"},
    ) as websocket:
        assert websocket.receive_bytes() == b"screen"
        assert client.portal is not None
        client.portal.call(coordinator.unbind)
        # The sessions close at once, not only once the stream's maintenance notices the runtime is gone.
        sessions = app_state(app).computer_sessions
        assert sessions is not None
        with pytest.raises(ComputerError):
            sessions.get(session["session_id"])
        with pytest.raises(WebSocketDisconnect):
            websocket.receive_bytes()
    assert client.get(path, headers=headers).status_code == 401


@pytest.mark.asyncio
@pytest.mark.parametrize("slow_phase", ["authorization", "manager", "status"])
async def test_stream_maintenance_bounds_complete_checks_with_virtual_time(
    monkeypatch: pytest.MonkeyPatch,
    slow_phase: str,
) -> None:
    """A nine-second check fits, but a later overdue phase revokes at 30 seconds."""
    loop = asyncio.get_running_loop()
    now = 0.0
    monkeypatch.setattr(loop, "time", lambda: now)
    app = FastAPI()
    store = ComputerSessionStore(clock=lambda: now)
    ensure_app_state(app).computer_sessions = store
    session = store.create(authorized_target())
    stream_closed = asyncio.Event()
    session.stream = stream_closed
    websocket = WebSocket({"type": "websocket", "app": app}, receive=AsyncMock(), send=AsyncMock())
    starts: list[float] = []
    completed: list[float] = []
    cancelled: list[str] = []

    async def checked_status(*_args: object) -> None:
        starts.append(now)
        for phase in ("authorization", "manager", "status"):
            if phase == slow_phase and len(starts) > 1:
                try:
                    await asyncio.sleep(9 if len(starts) == 2 else 18)
                except asyncio.CancelledError:
                    cancelled.append(phase)
                    raise
        completed.append(now)

    monkeypatch.setattr(computers, "_checked_status", checked_status)
    task = asyncio.create_task(computers._maintain(websocket, session, stream_closed))

    async def advance(value: float) -> None:
        nonlocal now
        now = value
        # Drain ready callbacks and timeout cancellation without wall-clock sleeps.
        for _ in range(10):
            await asyncio.sleep(0)

    try:
        await advance(0)
        await advance(15)
        assert starts == [0, 15]
        await advance(24)
        assert completed == [0, 24]
        assert not task.done()
        await advance(30)
        assert starts == [0, 15, 30]
        await advance(45)
        assert task.done(), "Overdue authorization/worker check must close within 30 seconds"
        await task
        assert cancelled == [slow_phase]
        assert session.closed.is_set()
        assert stream_closed.is_set()
        with pytest.raises(ComputerError, match="Invalid or expired"):
            store.authenticate(session.session_id, session.session_token)
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


@pytest.mark.parametrize(
    "origin",
    [
        "http://chat.example.org",
        "https://host:bad",
        "https://host:70000",
        "https://user:password@host",
        "https://host/path",
        "https://host\n",
        "https://",
        "null",
        "capacitor://other-host",
        "capacitor://localhost/",
        "capacitor://localhost:443",
        "capacitor://user@localhost",
        "capacitor://localhost?secret=value",
        "capacitor://localhost#fragment",
        "CAPACITOR://localhost",
    ],
)
def test_invalid_computer_origin_fails_closed(origin: str, tmp_path: Path) -> None:
    """Remote cleartext and malformed configured origins never grant browser authority."""
    paths = resolve_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=tmp_path,
        process_env={"MINDROOM_COMPUTER_ALLOWED_ORIGINS": json.dumps([origin])},
    )
    assert allowed_client_origins(paths, COMPUTER_ALLOWED_ORIGINS_ENV) == ()


@pytest.mark.parametrize(
    ("configured", "expected"),
    [
        ("https://chat.example.org", "https://chat.example.org"),
        ("http://localhost:4173", "http://localhost:4173"),
        ("http://127.0.0.2:4173", "http://127.0.0.2:4173"),
        ("http://[::1]:4173", "http://[::1]:4173"),
        ("capacitor://localhost", "capacitor://localhost"),
        ("https://Chat.Example.org", "https://chat.example.org"),
        ("HTTPS://chat.example.org:443", "https://chat.example.org"),
        ("https://chat.example.org/", "https://chat.example.org"),
        ("https://Chat.Example.org:443/", "https://chat.example.org"),
        ("http://LOCALHOST:80/", "http://localhost"),
    ],
)
def test_secure_and_loopback_computer_origins_are_normalized(configured: str, expected: str, tmp_path: Path) -> None:
    """Accepted origins are returned in the normalized form a browser sends."""
    paths = resolve_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=tmp_path,
        process_env={"MINDROOM_COMPUTER_ALLOWED_ORIGINS": json.dumps([configured])},
    )
    assert allowed_client_origins(paths, COMPUTER_ALLOWED_ORIGINS_ENV) == (expected,)


def test_native_origin_mixed_allowlist(tmp_path: Path) -> None:
    """The native literal coexists with exact HTTPS origins without granting other schemes."""
    origins = ["https://chat.example.org", "capacitor://localhost"]
    paths = resolve_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=tmp_path,
        process_env={"MINDROOM_COMPUTER_ALLOWED_ORIGINS": json.dumps(origins)},
    )
    assert allowed_client_origins(paths, COMPUTER_ALLOWED_ORIGINS_ENV) == tuple(origins)
    invalid = replace(paths, process_env={"MINDROOM_COMPUTER_ALLOWED_ORIGINS": json.dumps([*origins, "null"])})
    assert allowed_client_origins(invalid, COMPUTER_ALLOWED_ORIGINS_ENV) == ()


@pytest.mark.parametrize("allowed", [False, True])
def test_native_origin_cors_and_stream_require_explicit_allowlist(gateway: Gateway, allowed: bool) -> None:
    """Native transport uses the same OpenID, bearer and single-use ticket checks as web Chat."""
    client, _, app = gateway
    state = config_lifecycle.require_api_state(app)
    paths = state.snapshot.runtime_paths
    origins = ["https://chat.example.org"]
    if allowed:
        origins.append("capacitor://localhost")
    state.snapshot = replace(
        state.snapshot,
        runtime_paths=replace(
            paths,
            process_env={**paths.process_env, "MINDROOM_COMPUTER_ALLOWED_ORIGINS": json.dumps(origins)},
        ),
    )
    origin = "capacitor://localhost"
    response = client.options(
        "/api/computers/sessions",
        headers={
            "Origin": origin,
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "authorization,content-type",
        },
    )
    assert response.status_code == (200 if allowed else 400)
    assert response.headers.get("access-control-allow-origin") == (origin if allowed else None)
    client.headers["Origin"] = origin
    created = create(client)
    assert created.headers.get("access-control-allow-origin") == (origin if allowed else None)
    session = created.json()
    path = "/api/computers/sessions/" + session["session_id"]
    headers = {"Authorization": "Bearer " + session["session_token"]}
    ticket_response = client.post(path + "/stream-ticket", headers=headers)
    assert ticket_response.headers.get("access-control-allow-origin") == (origin if allowed else None)
    ticket = ticket_response.json()["ticket"]
    protocols = ["binary", "mindroom-ticket." + ticket]
    if not allowed:
        with (
            pytest.raises(WebSocketDenialResponse) as denied,
            client.websocket_connect(path + "/stream", subprotocols=protocols, headers={"Origin": origin}),
        ):
            pass
        assert denied.value.status_code == 403
        return
    with client.websocket_connect(path + "/stream", subprotocols=protocols, headers={"Origin": origin}) as websocket:
        assert websocket.receive_bytes() == b"screen"
        take = client.post(path + "/control", headers=headers, json={"action": "take"})
        assert take.headers["access-control-allow-origin"] == origin
        assert take.json()["mode"] == "control"
        websocket.send_bytes(b"input")
        assert websocket.receive_bytes() == b"control"
        assert client.post(path + "/control", headers=headers, json={"action": "release"}).json()["mode"] == "view"
        with pytest.raises(WebSocketDisconnect):
            websocket.receive_bytes()
    for hostile in ["null", "capacitor://other-host", "https://evil.example.org"]:
        next_ticket = client.post(path + "/stream-ticket", headers=headers).json()["ticket"]
        with (
            pytest.raises(WebSocketDenialResponse) as denied,
            client.websocket_connect(
                path + "/stream",
                subprotocols=["binary", "mindroom-ticket." + next_ticket],
                headers={"Origin": hostile},
            ),
        ):
            pass
        assert denied.value.status_code == 403


def test_configured_remote_http_denied_at_cors_and_stream(gateway: Gateway) -> None:
    """An explicitly configured insecure remote origin cannot pass either browser boundary."""
    client, _, app = gateway
    session = create(client).json()
    path = "/api/computers/sessions/" + session["session_id"]
    headers = {"Authorization": "Bearer " + session["session_token"]}
    ticket = client.post(path + "/stream-ticket", headers=headers).json()["ticket"]
    paths = config_lifecycle.require_api_state(app).snapshot.runtime_paths
    state = config_lifecycle.require_api_state(app)
    state.snapshot = replace(
        state.snapshot,
        runtime_paths=replace(
            paths,
            process_env={**paths.process_env, "MINDROOM_COMPUTER_ALLOWED_ORIGINS": '["http://chat.example.org"]'},
        ),
    )
    response = client.options(
        path,
        headers={"Origin": "http://chat.example.org", "Access-Control-Request-Method": "POST"},
    )
    assert response.status_code == 400
    assert "access-control-allow-origin" not in response.headers
    with (
        pytest.raises(WebSocketDenialResponse) as denied,
        client.websocket_connect(
            path + "/stream",
            subprotocols=["binary", "mindroom-ticket." + ticket],
            headers={"Origin": "http://chat.example.org"},
        ),
    ):
        pass
    assert denied.value.status_code == 403


@pytest.mark.asyncio
async def test_background_maintenance_snapshots_computers_on_owning_loop(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Mutable sessions stay on their event loop; maintenance receives only immutable live keys."""
    peer = ComputerPeer()
    app = computer_app(peer, tmp_path)
    loop = asyncio.get_running_loop()
    owner = threading.get_ident()
    collected: list[int] = []
    actions: list[str] = []
    stop = asyncio.Event()
    async with app.router.lifespan_context(app):
        store = app_state(app).computer_sessions
        assert store is not None
        session = store.create(authorized_target())
        session.stream = asyncio.Event()
        original = store.active_worker_keys

        def collect() -> frozenset[str]:
            collected.append(threading.get_ident())
            return original()

        manager = MagicMock(spec=WorkerBackend)
        manager.touch_worker.side_effect = lambda key: actions.append("touch:" + key)

        def maintain(_manager: WorkerBackend) -> WorkerMaintenanceResult:
            assert threading.get_ident() != owner
            actions.append("maintain")
            loop.call_soon_threadsafe(stop.set)
            return WorkerMaintenanceResult((), ())

        monkeypatch.setattr(store, "active_worker_keys", collect)
        monkeypatch.setattr(api_main, "worker_cleanup_interval_seconds", lambda _paths, **_kwargs: 0.001)
        monkeypatch.setattr(
            api_main,
            "lease_configured_primary_worker_manager",
            lambda *_args, **_kwargs: nullcontext(manager),
        )
        monkeypatch.setattr(workers_api, "maintain_workers", maintain)
        await asyncio.wait_for(
            api_main._worker_cleanup_loop(stop, app, touch_live_workers=lambda _manager: None),
            timeout=1,
        )
    assert collected == [owner]
    assert actions == ["touch:worker", "maintain"]


@pytest.mark.asyncio
@pytest.mark.parametrize("revocation", ["delete", "expiry", "unbind", "cancel"])
@pytest.mark.parametrize("cancel_compensation", [False, True])
async def test_delayed_take_revocation_drains_compensation(  # noqa: PLR0915 - deterministic revocation and cancellation ordering
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    revocation: str,
    *,
    cancel_compensation: bool,
) -> None:
    """A revoked delayed takeover never succeeds or owns input after its response settles."""
    peer = ComputerPeer()
    app = computer_app(peer, tmp_path)
    async with app.router.lifespan_context(app):
        store = app_state(app).computer_sessions
        assert store is not None
        session = store.create(authorized_target())
        session.handle = peer.handle
        session.generation = (await peer.runtime.ensure_started())["generation"]
        stream = await peer.runtime.attach_stream(session.session_id, session.generation)
        session.stream = asyncio.Event()
        request = Request(
            {"type": "http", "app": app, "headers": [(b"authorization", ("Bearer " + session.session_token).encode())]},
        )
        entered, proceed, releasing, finish = (asyncio.Event() for _ in range(4))
        original = computer_request

        async def delayed(
            handle: WorkerHandle,
            action: Literal["status", "start", "take", "release", "stop"],
            session_id: str,
            *,
            generation: str | None = None,
        ) -> ComputerStatus:
            if action == "take":
                entered.set()
                await proceed.wait()
            if action == "release" and proceed.is_set():
                releasing.set()
                await finish.wait()
            return await original(handle, action, session_id, generation=generation)

        monkeypatch.setattr(computers, "_resolve_worker", lambda *_args, **_kwargs: peer.handle)
        monkeypatch.setattr(computers, "computer_request", delayed)
        task = asyncio.create_task(computers.control(computers._Control(action="take"), request, session.session_id))
        await asyncio.wait_for(entered.wait(), timeout=1)
        if revocation == "delete":
            assert (await computers.delete_session(request, session.session_id)).status_code == 204
        elif revocation == "expiry":
            peer.now += 3600
        elif revocation == "cancel":
            task.cancel()
            await asyncio.wait_for(session.closed.wait(), timeout=1)
        else:
            store.close_all()
        proceed.set()
        release_waiter = asyncio.create_task(releasing.wait())
        try:
            await asyncio.wait([task, release_waiter], timeout=1, return_when=asyncio.FIRST_COMPLETED)
            assert not task.done(), "Revoked control returned before compensating release"
            assert releasing.is_set()
            if cancel_compensation:
                for _ in range(3):
                    task.cancel()
                    await asyncio.sleep(0)
                assert not task.done()
        finally:
            finish.set()
            results = await asyncio.gather(task, return_exceptions=True)
            release_waiter.cancel()
            await asyncio.gather(release_waiter, return_exceptions=True)
            controller = peer.runtime.status()["controller_session_id"]
            accepts_input = peer.runtime.allows_input(session.session_id, stream)
            await peer.runtime.detach_stream(session.session_id, stream)
        assert isinstance(
            results[0],
            asyncio.CancelledError if cancel_compensation or revocation == "cancel" else ComputerError,
        )
        assert controller is None
        assert not accepts_input


@pytest.mark.asyncio
async def test_rejected_old_take_preserves_replacement_stream_control(  # noqa: PLR0915 - exact runtime ordering and cleanup
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An old stream's definitive take rejection cannot release its live replacement's control."""
    peer = ComputerPeer()
    app = computer_app(peer, tmp_path)
    async with app.router.lifespan_context(app):
        store = app_state(app).computer_sessions
        assert store is not None
        session = store.create(authorized_target())
        session.handle = peer.handle
        session.generation = (await peer.runtime.ensure_started())["generation"]
        old_stream = await peer.runtime.attach_stream(session.session_id, session.generation)
        session.stream = asyncio.Event()
        request = Request(
            {"type": "http", "app": app, "headers": [(b"authorization", ("Bearer " + session.session_token).encode())]},
        )
        action_started, finish_action, attachment_queued, rejected, deliver_failure = (
            asyncio.Event() for _ in range(5)
        )

        async def browser_action() -> None:
            action_started.set()
            await finish_action.wait()

        async def close_browser() -> None:
            pass

        def browser_factory(_display: str) -> BrowserSession:
            return BrowserSession(browser_action, close_browser)

        async def replace_stream() -> asyncio.Event:
            attachment_queued.set()
            assert session.generation is not None
            return await peer.runtime.attach_stream(session.session_id, session.generation)

        original = computer_request

        async def hold_rejection(
            handle: WorkerHandle,
            action: Literal["status", "start", "take", "release", "stop"],
            session_id: str,
            *,
            generation: str | None = None,
        ) -> ComputerStatus:
            try:
                return await original(handle, action, session_id, generation=generation)
            except ComputerError as error:
                if action == "take" and error.status_code == 409:
                    rejected.set()
                    await deliver_failure.wait()
                raise

        monkeypatch.setattr(computers, "_resolve_worker", lambda *_args, **_kwargs: peer.handle)
        monkeypatch.setattr(computers, "computer_request", hold_rejection)
        browser_task = asyncio.create_task(peer.runtime.run_browser_call("fixture", browser_factory, [], {}))
        await asyncio.wait_for(action_started.wait(), timeout=1)
        attachment = asyncio.create_task(replace_stream())
        await asyncio.wait_for(attachment_queued.wait(), timeout=1)
        old_take = asyncio.create_task(
            computers.control(computers._Control(action="take"), request, session.session_id),
        )
        replacement = None
        try:
            async with asyncio.timeout(1):
                while peer.runtime._pending_controller != session.session_id:  # noqa: ASYNC110 - observe real worker take admission, without replacing its lock or control logic
                    await asyncio.sleep(0)
            finish_action.set()
            await browser_task
            replacement = await attachment
            await asyncio.wait_for(rejected.wait(), timeout=1)
            assert old_stream.is_set()
            assert (await computers.control(computers._Control(action="take"), request, session.session_id))[
                "mode"
            ] == "control"
            assert peer.runtime.allows_input(session.session_id, replacement)
            deliver_failure.set()
            with pytest.raises(ComputerError) as failed:
                await old_take
            assert failed.value.status_code == 409
            assert store.get(session.session_id) is session
            assert peer.runtime.allows_input(session.session_id, replacement)
            assert not replacement.is_set()
        finally:
            finish_action.set()
            deliver_failure.set()
            await asyncio.gather(browser_task, attachment, old_take, return_exceptions=True)
            if replacement is not None:
                await peer.runtime.detach_stream(session.session_id, replacement)


@pytest.mark.parametrize("termination", ["text", "bug"])
def test_public_stream_invalid_frames_close_and_unexpected_errors_are_sanitized(
    gateway: Gateway,
    monkeypatch: pytest.MonkeyPatch,
    termination: str,
) -> None:
    """Malformed traffic releases stream ownership; programmer failures leave only a safe type diagnostic."""
    client, peer, _ = gateway
    session = create(client).json()
    path = "/api/computers/sessions/" + session["session_id"]
    headers = {"Authorization": "Bearer " + session["session_token"]}
    ticket = client.post(path + "/stream-ticket", headers=headers).json()["ticket"]
    if termination == "bug":

        async def fail_after_input(websocket: WebSocket, _upstream: aiohttp.ClientWebSocketResponse) -> Never:
            await websocket.receive()
            message = "credential-bearing-secret"
            raise KeyError(message)

        monkeypatch.setattr(computers, "_upstream", fail_after_input)
    with (
        capture_logs() as logs,
        client.websocket_connect(
            path + "/stream",
            subprotocols=["binary", "mindroom-ticket." + ticket],
            headers={"Origin": "https://chat.example.org"},
        ) as websocket,
    ):
        assert websocket.receive_bytes() == b"screen"
        assert client.post(path + "/control", headers=headers, json={"action": "take"}).json()["mode"] == "control"
        websocket.send_text("credential-bearing-secret")
        with pytest.raises(WebSocketDisconnect):
            websocket.receive_bytes()
    assert peer.runtime.status()["controller_session_id"] is None
    assert [entry["ended_by"] for entry in logs if entry["event"] == "Computer stream ended"] == [["viewer"]]
    if termination == "bug":
        assert any(entry.get("error_type") == "KeyError" for entry in logs)
    assert "credential-bearing-secret" not in str(logs)
    assert all(not entry.get("exc_info") for entry in logs)


def test_requester_quota_rejects_before_allocating_worker(gateway: Gateway) -> None:
    """Verified requester admission protects other users without starting rejected resources."""
    client, peer, app = gateway
    state = app_state(app)
    state.computer_sessions = ComputerSessionStore(clock=lambda: peer.now)
    assert state.computer_runtime is not None

    async def authorize(requester: str, _room: str, _agent: str) -> ComputerTarget:
        return replace(authorized_target(), requester_id=requester)

    state.computer_runtime = replace(state.computer_runtime, authorize=authorize)
    sessions = [create(client).json() for _ in range(8)]
    before = len(peer.requests)
    assert create(client).status_code == 429
    assert len(peer.requests) == before
    peer.openid_subject = "@bob:example.org"
    assert create(client).status_code == 200
    session = sessions[0]
    path = "/api/computers/sessions/" + session["session_id"]
    headers = {"Authorization": "Bearer " + session["session_token"]}
    assert client.get(path, headers=headers).status_code == 200
    assert client.delete(path, headers=headers).status_code == 204
    peer.openid_subject = "@alice:example.org"
    assert create(client).status_code == 200


def test_abandoned_session_creation_does_not_hold_a_viewer_slot(
    gateway: Gateway,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A viewer that gives up while its worker starts does not count against the requester quota."""
    client, _peer, _app = gateway
    disconnected = True

    async def is_disconnected(_request: Request) -> bool:
        return disconnected

    monkeypatch.setattr(Request, "is_disconnected", is_disconnected)
    for _ in range(8):
        assert create(client).status_code == 409
    disconnected = False
    assert create(client).status_code == 200
