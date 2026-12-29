"""Direct HTTP Connections authority, with a real OpenID exchange against a local homeserver peer."""

from __future__ import annotations

import asyncio
import json
import re
import socket
import threading
import time
from contextlib import nullcontext
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import TYPE_CHECKING, Any
from unittest.mock import AsyncMock
from urllib.parse import parse_qs, urlencode, urlsplit

import httpx
import pytest
import uvicorn
from fastapi import HTTPException
from fastapi.testclient import TestClient

from mindroom.api import connections, main, oauth
from mindroom.api.app_state import app_state
from mindroom.api.client_api import create_client_api_app
from mindroom.api.egress_credentials import resolve_egress_oauth_start
from mindroom.egress_broker.oauth_source import separate_account_provider
from mindroom.oauth import registry as oauth_registry
from mindroom.oauth.credential_lifecycle import OAuthCredentialConflictError
from mindroom.oauth.credential_store import OAuthCredentialUnreadableError
from mindroom.oauth.providers import OAuthClientSetupUnavailableError, OAuthConsentGroup, OAuthProviderError
from tests.api.conftest import publish_api_payload, trusted_upstream_env, trusted_upstream_headers
from tests.api.test_connections_signin import (
    _DASHBOARD_ROUTE,
    CHAT_ORIGIN,
    PORTAL_ORIGIN,
    SIGN_IN_PAGE,
    _serve,
    sign_in,
)
from tests.api.test_connections_signin import binding_homeserver as binding_homeserver  # noqa: PLC0414
from tests.api.test_connections_signin import signin as signin  # noqa: PLC0414
from tests.api.test_oauth_api import _fake_provider, _stored_oauth_credentials
from tests.api.test_report_publishing_api import _publish_static_site

if TYPE_CHECKING:
    from collections.abc import Iterator

    from fastapi import Request
    from httpx import Response

    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.oauth.providers import OAuthProvider
    from mindroom.usage.codex_connections import CodexReport
    from tests.computer_helpers import ComputerPeer

_TOKEN = "/api/connections/session/token"  # noqa: S105
_ME = "/api/connections/me"
_COMPLETE = "/api/connections/oauth/complete"
_DRIVE = "/api/connections/agents/personal/google_drive"
_SELECTION = "/api/connections/mcp/selection"
_USER = "X-MindRoom-Connections-User"
_SCHEME = "MindRoom-Connections"
_NATIVE = "capacitor://localhost"
_GETADDRINFO = socket.getaddrinfo
_OPENID = {
    "access_token": "openid-secret",
    "token_type": "Bearer",
    "matrix_server_name": "example.org",
    "expires_in": 60,
}


def _exchange(client: TestClient, origin: str = CHAT_ORIGIN) -> Response:
    return client.post(_TOKEN, json={"openid_token": _OPENID}, headers={"Origin": origin})


def _bearer(client: TestClient, peer: ComputerPeer, origin: str = CHAT_ORIGIN) -> dict[str, str]:
    peer.expected_audience = PORTAL_ORIGIN
    return _bearer_headers(_exchange(client, origin), peer, origin)


def _bearer_headers(response: Response, peer: ComputerPeer, origin: str) -> dict[str, str]:
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["matrix_user_id"] == peer.openid_subject
    assert body["expires_in"] > 0
    assert "set-cookie" not in response.headers
    assert "no-store" in response.headers["cache-control"]
    assert response.headers["access-control-allow-origin"] == origin
    assert "access-control-allow-credentials" not in response.headers
    return {"Authorization": f"{_SCHEME} {body['token']}", _USER: body["matrix_user_id"], "Origin": origin}


@pytest.mark.asyncio
async def test_bearer_reads_personal_data_and_updates_mcp_selection(
    signin: dict[str, Any],
    binding_homeserver: ComputerPeer,
) -> None:
    """Exchange over a loopback HTTP listener, then read and write without a portal cookie."""
    agent = signin["payload"]["agents"]["personal"]
    _serve(
        signin,
        {
            **signin["payload"],
            "agents": {"personal": {**agent, "tools": [*agent["tools"], "shell", "egress_credentials"]}},
        },
        MINDROOM_MCP_GATEWAY_ENABLED="true",
        MINDROOM_EGRESS_BROKER_PORT="8768",
        MINDROOM_WORKER_BACKEND="docker",
    )
    server = uvicorn.Server(uvicorn.Config(main.app, log_level="error", ws="none"))
    binding_homeserver.expected_audience = PORTAL_ORIGIN
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        base_url = f"http://127.0.0.1:{listener.getsockname()[1]}"
        serving = asyncio.create_task(server.serve(sockets=[listener]))
        try:
            async with asyncio.timeout(10):
                while not server.started:
                    if serving.done():
                        await serving
                    await asyncio.sleep(0.01)
            async with httpx.AsyncClient(base_url=base_url, trust_env=False) as client:
                response = await client.post(_TOKEN, json={"openid_token": _OPENID}, headers={"Origin": CHAT_ORIGIN})
                headers = _bearer_headers(response, binding_homeserver, CHAT_ORIGIN)
                assert binding_homeserver.userinfo_audiences == [PORTAL_ORIGIN, PORTAL_ORIGIN]
                await _exercise_data_api(client, headers)
        finally:
            server.should_exit = True
            await asyncio.wait_for(serving, timeout=10)


def test_codex_usage_rechecks_connections_bearer_after_read(
    signin: dict[str, Any],
    binding_homeserver: ComputerPeer,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Revoking an in-flight Connections bearer suppresses the private usage response."""
    model = {"provider": "codex", "id": "gpt-6.2-sol", "extra_kwargs": {"auth_scope": "user"}}
    publish_api_payload(main.app, {**signin["payload"], "models": {"default": model}})
    client = signin["client"]
    headers = _bearer(client, binding_homeserver)
    path = "/api/connections/model-accounts/codex/usage"
    response = client.get(path, headers=headers)
    assert response.status_code == 200, response.text
    [row] = response.json()
    assert set(row) == {"connection", "reported_tokens_7d", "windows", "limits_observed_at", "incomplete", "stale"}

    assert sign_in(client, "openid-secret").status_code == 200
    state = app_state(main.app)
    reader, store = state.codex_usage, state.connections_sessions
    assert reader is not None
    assert store is not None
    read, token = reader.read, headers["Authorization"].split()[1]

    async def read_then_revoke(config: Config, paths: RuntimePaths, user_id: str, *, portal: bool) -> CodexReport:
        report = await read(config, paths, user_id, portal=portal)
        store.revoke(token)
        return report

    monkeypatch.setattr(reader, "read", read_then_revoke)
    response = client.get(path, headers=headers)
    assert response.status_code == 401
    assert response.headers["www-authenticate"] == _SCHEME
    assert response.headers["cache-control"] == "private, no-store"
    assert response.headers["referrer-policy"] == "no-referrer"


async def _exercise_data_api(client: httpx.AsyncClient, headers: dict[str, str]) -> None:
    assert not client.cookies
    for path in (
        _ME,
        "/api/connections",
        "/api/connections/agents/personal/state",
        "/api/connections/agents/personal/google_drive/status",
        "/api/connections/model-accounts",
        "/api/connections/egress",
        "/api/connections/egress/presets",
        "/api/connections/contacts",
    ):
        response = await client.get(path, headers=headers)
        assert response.status_code == 200, (path, response.text)
        assert response.headers["access-control-allow-origin"] == CHAT_ORIGIN
        assert "access-control-allow-credentials" not in response.headers
        if path == _ME:
            assert response.json()["matrix_user_id"] == "@alice:example.org"
    # The log route passes auth but requires a live broker, which this app does not start.
    assert (await client.get("/api/connections/egress/logs", headers=headers)).status_code == 409
    service = "/api/connections/egress/agents/personal/services/notes"
    preflight = await client.options(
        service,
        headers={
            "Origin": CHAT_ORIGIN,
            "Access-Control-Request-Method": "PUT",
            "Access-Control-Request-Headers": f"authorization, content-type, if-none-match, {_USER}",
        },
    )
    assert preflight.status_code == 200, preflight.text
    create = {**headers, "If-None-Match": "*"}
    body = {"description": "Demo notes", "rules": [{"host": "notes.example.test", "auth": {"type": "bearer"}}]}
    added = await client.put(service, headers=create, json=body)
    assert added.status_code == 204, added.text
    assert (await client.put(service, headers=create, json=body)).status_code == 412
    assert (await client.get(service, headers=headers)).json()["description"] == "Demo notes"
    assert (
        await client.post("/api/connections/model-accounts/codex/cancel", headers=headers, json={})
    ).status_code == 204
    assert (await client.get(_SELECTION, headers=headers)).json() == {"enabled": True, "agents": {"personal": None}}
    assert (await client.post(_SELECTION, headers=headers, json={"agents": {}})).status_code == 200
    assert (await client.get(_SELECTION, headers=headers)).json() == {"enabled": True, "agents": {}}
    clients = "/api/connections/mcp/clients"
    assert (await client.get(clients, headers=headers)).json()["enabled"] is True
    assert (await client.post(f"{clients}/revoke-all", headers=headers, json={})).json() == {"success": True}
    assert (await client.get("/connections/mcp/authorize", headers=headers)).status_code == 401
    missing = await client.post("/api/connections/contacts/missing/decline", headers=headers, json={})
    assert missing.status_code == 409, missing.text
    assert (await client.delete(_TOKEN, headers=headers)).status_code == 204
    assert (await client.get(_ME, headers=headers)).status_code == 401


@pytest.fixture
def invented_provider(signin: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> Iterator[list[dict[str, list[str]]]]:
    """Serve a separate local provider, using the real OAuth client, token parser and credential store."""
    exchanges: list[dict[str, list[str]]] = []
    # The shared sign-in fixture stubs public DNS. This provider uses a real loopback listener instead.
    monkeypatch.setattr(socket, "getaddrinfo", _GETADDRINFO)

    class Provider(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            query = parse_qs(urlsplit(self.path).query)
            response = urlencode({"code": "invented-provider-code", "state": query["state"][0]})
            self.send_response(302)
            self.send_header("Location", f"{query['redirect_uri'][0]}?{response}")
            self.end_headers()

        def do_POST(self) -> None:
            exchanges.append(parse_qs(self.rfile.read(int(self.headers["Content-Length"])).decode()))
            body = json.dumps({"access_token": "invented-access-token", "token_type": "Bearer", "scope": "scope.read"})
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(body.encode())

        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Provider) as server:
        origin = f"http://127.0.0.1:{server.server_port}"
        provider = replace(
            signin["provider"],
            authorization_url=f"{origin}/authorize",
            token_url=f"{origin}/token",
            token_exchanger=None,
            pkce_code_challenge_method="S256",
        )
        monkeypatch.setattr(oauth_registry, "_builtin_oauth_providers", lambda: (provider,))
        signin["provider"] = provider
        _serve(signin)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield exchanges
        finally:
            server.shutdown()
            thread.join(timeout=5)


def _callback_for(start: dict[str, str]) -> tuple[str, dict[str, str]]:
    return f"/api/oauth/{start['provider']}/callback", {
        "code": "test-code",
        "state": parse_qs(urlsplit(start["auth_url"]).query)["state"][0],
    }


def _completion(browser: Response, start: dict[str, str], *, automatic: bool = False) -> dict[str, str]:
    assert browser.status_code == 200, browser.text
    assert "no-store" in browser.headers["cache-control"]
    assert browser.headers["referrer-policy"] == "no-referrer"
    assert "window.opener" not in browser.text
    assert ("BroadcastChannel" in browser.text) is automatic
    assert ("postMessage" in browser.text) is automatic
    assert '<label for="oauth-receipt">Return code</label>' in browser.text
    match = re.search(
        r'<textarea id="oauth-receipt" readonly rows="2"[^>]*>([A-Za-z0-9_-]{43})</textarea>',
        browser.text,
    )
    assert match is not None
    return {key: start[key] for key in ("provider", "flow_id", "completion_secret")} | {"receipt": match[1]}


def test_provider_http_round_trip_requires_the_original_chat_authority(
    signin: dict[str, Any],
    binding_homeserver: ComputerPeer,
    invented_provider: list[dict[str, list[str]]],
) -> None:
    """The browser returns only a receipt; the original Chat authority exchanges and publishes exactly once."""
    client = signin["client"]
    alice = _bearer(client, binding_homeserver)
    started = client.post(f"{_DRIVE}/connect", headers=alice, json={})
    assert started.status_code == 200, started.text
    assert "no-store" in started.headers["cache-control"]
    start = started.json()
    secret = start["completion_secret"]
    assert len(secret) >= 43
    assert secret not in start["auth_url"]
    assert start["completion_origin"] == PORTAL_ORIGIN
    with httpx.Client(trust_env=False, timeout=5) as provider_client:
        authorized = provider_client.get(start["auth_url"])
    assert authorized.status_code == 302
    returned = client.get(authorized.headers["location"], follow_redirects=False)
    body = _completion(returned, start)
    assert all(value not in returned.text for value in (secret, "invented-provider-code", alice["Authorization"]))
    assert not client.cookies
    assert not invented_provider
    assert (client.get(authorized.headers["location"], follow_redirects=False)).status_code == 400
    assert client.get(f"{_DRIVE}/status", headers=alice).json()["connected"] is False

    assert sign_in(client, "openid-secret").status_code == 200
    assert client.post(_COMPLETE, headers={"Origin": PORTAL_ORIGIN}, json=body).status_code == 401

    other_origin = _bearer(client, binding_homeserver, _NATIVE)
    binding_homeserver.openid_subject = "@bob:example.org"
    bob = _bearer(client, binding_homeserver)
    for headers in (other_origin, bob):
        assert client.post(_COMPLETE, headers=headers, json=body).status_code == 403
    invalid = [
        client.post(_COMPLETE, headers=alice, json=body | wrong)
        for wrong in (
            {"receipt": "A" * 43},
            {"flow_id": "other-flow"},
            {"provider": "other-provider"},
            {"completion_secret": "A" * 43},
        )
    ]
    malformed = client.post(_COMPLETE, headers=alice, json={**body, secret: body["receipt"]})
    assert malformed.status_code == 422
    assert all(value not in malformed.text for value in (secret, body["receipt"]))
    assert not invented_provider

    completed = client.post(_COMPLETE, headers=alice, json=body)
    assert completed.status_code == 200, completed.text
    assert completed.json() == {"connected": ["google_drive"], "skipped": [], "missing_capabilities": []}
    assert completed.headers["access-control-allow-origin"] == CHAT_ORIGIN
    repeated = client.post(_COMPLETE, headers=alice, json=body)
    for unavailable in [repeated, *invalid]:
        assert unavailable.status_code == 404, unavailable.text
        assert unavailable.json() == {"detail": "OAuth return code is invalid or expired"}
    assert len(invented_provider) == 1
    assert invented_provider[0]["code"] == ["invented-provider-code"]
    assert invented_provider[0]["code_verifier"]
    assert client.get(f"{_DRIVE}/status", headers=alice).json()["connected"] is True


def test_standalone_oauth_completes_without_a_chat_receipt(
    signin: dict[str, Any],
    binding_homeserver: ComputerPeer,
    invented_provider: list[dict[str, list[str]]],
) -> None:
    """The standalone popup still exchanges directly and receives its existing success notice."""
    client = signin["client"]
    binding_homeserver.expected_audience = PORTAL_ORIGIN
    assert sign_in(client, "openid-secret").status_code == 200
    standalone = client.post(f"{_DRIVE}/connect", headers={"Origin": PORTAL_ORIGIN}, json={})
    assert standalone.status_code == 200
    assert "completion_secret" not in standalone.json()
    standalone_path, standalone_query = _callback_for(standalone.json())
    standalone_return = client.get(standalone_path, params=standalone_query, follow_redirects=False)
    assert standalone_return.is_redirect
    standalone_success = client.get(standalone_return.headers["location"])
    assert standalone_success.status_code == 200
    assert "mindroom-oauth" in standalone_success.text
    assert "mindroom-connections-oauth:" not in standalone_success.text
    assert 'id="oauth-receipt"' not in standalone_success.text
    assert len(invented_provider) == 1


def test_same_origin_browser_return_can_deliver_only_the_receipt(
    signin: dict[str, Any],
    binding_homeserver: ComputerPeer,
    invented_provider: list[dict[str, list[str]]],
) -> None:
    """A same-origin browser page offers the same code for automatic and manual redemption."""
    _serve(signin, MINDROOM_CONNECTIONS_ALLOWED_ORIGINS=f'["{PORTAL_ORIGIN}"]')
    client = signin["client"]
    headers = _bearer(client, binding_homeserver, PORTAL_ORIGIN)
    start = client.post(f"{_DRIVE}/connect", headers=headers, json={}).json()
    path, query = _callback_for(start)
    returned = client.get(path, params=query)
    body = _completion(returned, start, automatic=True)
    assert PORTAL_ORIGIN in returned.text
    assert body["flow_id"] in returned.text
    assert "mindroom-connections-oauth:" in returned.text
    assert all(
        value not in returned.text
        for value in (
            body["completion_secret"],
            query["code"],
            query["state"],
            headers["Authorization"],
            headers[_USER],
        )
    )
    assert not invented_provider
    assert _stored_oauth_credentials(signin["provider"], signin["paths"], agent_name="personal") is None
    assert client.post(_COMPLETE, headers=headers, json=body).status_code == 200
    assert len(invented_provider) == 1

    start = client.post(f"{_DRIVE}/connect", headers=headers, json={}).json()
    path, query = _callback_for(start)
    denied = client.get(path, params={**query, "error": "access_denied"})
    assert denied.status_code == 400
    assert 'id="oauth-receipt"' not in denied.text
    assert "BroadcastChannel" not in denied.text
    assert len(invented_provider) == 1


@pytest.mark.parametrize("change", ["expired", "deployment", "new-generation", "removed-tool", "denied"])
def test_chat_oauth_return_does_not_override_current_policy_or_provider_result(
    signin: dict[str, Any],
    binding_homeserver: ComputerPeer,
    monkeypatch: pytest.MonkeyPatch,
    change: str,
) -> None:
    """A provider callback does not supersede expiry, installation or target state, or a provider denial."""
    client = signin["client"]
    headers = _bearer(client, binding_homeserver)
    start = client.post(f"{_DRIVE}/connect", headers=headers, json={}).json()
    path, query = _callback_for(start)
    if change == "denied":
        denied = client.get(path, params={**query, "error": "access_denied", "error_description": "invented detail"})
        assert denied.status_code == 400
        assert "cancelled" in denied.text
        assert "invented detail" not in denied.text
        assert 'id="oauth-receipt"' not in denied.text
        assert client.get(path, params=query).status_code == 400
    else:
        body = _completion(client.get(path, params=query), start)
        expected = 409
        if change == "expired":
            now = time.time()
            monkeypatch.setattr("mindroom.oauth.state.time.time", lambda: now + 181)
            expected = 404
        elif change == "deployment":
            changed = "https://other-portal.example.org"
            _serve(signin, MINDROOM_PUBLIC_URL=changed)
            binding_homeserver.expected_audience = changed
            headers = _bearer_headers(_exchange(client), binding_homeserver, CHAT_ORIGIN)
            expected = 403
        elif change == "new-generation":
            fresh = client.post(f"{_DRIVE}/connect", headers=headers, json={}).json()
            fresh_path, fresh_query = _callback_for(fresh)
            fresh_body = _completion(client.get(fresh_path, params=fresh_query), fresh)
            assert client.post(_COMPLETE, headers=headers, json=fresh_body).status_code == 200
        else:
            agent = signin["payload"]["agents"]["personal"]
            _serve(signin, {**signin["payload"], "agents": {"personal": {**agent, "tools": ["calculator"]}}})
        assert client.post(_COMPLETE, headers=headers, json=body).status_code == expected
        if change == "removed-tool":
            assert client.post(_COMPLETE, headers=headers, json=body).status_code == 404
        if change == "new-generation":
            assert client.get(f"{_DRIVE}/status", headers=headers).json()["connected"] is True
            return
    assert _stored_oauth_credentials(signin["provider"], signin["paths"], agent_name="personal") is None


@pytest.mark.parametrize(
    ("failure", "status", "detail"),
    [
        (
            None,
            422,
            "The Test Drive account did not grant the required permissions. Reconnect and grant them to continue.",
        ),
        (
            OAuthClientSetupUnavailableError("invented dashboard-only detail"),
            422,
            "Automatic OAuth client setup is unavailable. "
            "An administrator can configure a custom OAuth client in the MindRoom dashboard.",
        ),
        (OAuthProviderError("invented provider detail"), 400, "Could not complete account connection"),
        (OAuthCredentialUnreadableError("invented credential detail"), 400, "Could not complete account connection"),
        (HTTPException(422, "invented HTTP detail"), 422, "Could not complete account connection"),
        (
            OAuthCredentialConflictError("invented conflict detail"),
            409,
            "This connection changed. Start the connection again.",
        ),
    ],
    ids=["missing-scope", "setup", "provider", "credentials", "http", "conflict"],
)
def test_chat_oauth_completion_exposes_only_safe_detail(
    signin: dict[str, Any],
    binding_homeserver: ComputerPeer,
    monkeypatch: pytest.MonkeyPatch,
    failure: Exception | None,
    status: int,
    detail: str,
) -> None:
    """A real insufficient grant explains what to do; private failures do not echo their messages."""
    provider = _fake_provider("google_drive", credential_service="google_drive_oauth", granted_scopes=("scope.other",))
    if failure is not None:
        provider = replace(provider, token_exchanger=AsyncMock(side_effect=failure))
    monkeypatch.setattr(oauth_registry, "_builtin_oauth_providers", lambda: (provider,))
    _serve(signin)
    client = signin["client"]
    headers = _bearer(client, binding_homeserver)
    started = client.post(f"{_DRIVE}/connect", headers=headers, json={})
    assert started.status_code == 200, started.text
    start = started.json()
    path, query = _callback_for(start)
    body = _completion(client.get(path, params=query), start)
    response = client.post(_COMPLETE, headers=headers, json=body)
    assert response.status_code == status, response.text
    assert response.json() == {"detail": detail}
    assert _stored_oauth_credentials(provider, signin["paths"], agent_name="personal") is None


@pytest.mark.parametrize("flow", ["group", "egress", "egress-cancelled"])
def test_bearer_completes_other_personal_consent_flows(
    signin: dict[str, Any],
    binding_homeserver: ComputerPeer,
    monkeypatch: pytest.MonkeyPatch,
    flow: str,
) -> None:
    """Publish in the intended scope and report partial group consent without silently connecting a member."""
    group = OAuthConsentGroup("workspace", "Workspace")
    shared_client = ("test_drive_oauth_client",)
    drive = replace(
        _fake_provider("google_drive", credential_service="google_drive_oauth", granted_scopes=("scope.read",)),
        consent_group=group,
        client_config_services=(),
        shared_client_config_services=shared_client,
    )
    calendar = replace(
        _fake_provider(
            "google_calendar",
            credential_service="test_calendar_oauth",
            consent_group=group,
            scopes=("scope.calendar",),
            client_config_services=(),
            shared_client_config_services=shared_client,
        ),
        authorization_url=drive.authorization_url,
        token_url=drive.token_url,
    )
    monkeypatch.setattr(oauth_registry, "_builtin_oauth_providers", lambda: (drive, calendar))
    agent = signin["payload"]["agents"]["personal"]
    _serve(
        signin,
        {
            **signin["payload"],
            "agents": {
                "personal": {**agent, "tools": [*agent["tools"], "google_calendar", "shell", "egress_credentials"]},
            },
        },
        MINDROOM_EGRESS_BROKER_PORT="8768",
        MINDROOM_WORKER_BACKEND="docker",
    )
    client = signin["client"]
    headers = _bearer(client, binding_homeserver)
    egress = flow != "group"
    if egress:
        created = client.put(
            "/api/connections/egress/agents/personal/services/drive",
            headers=headers,
            json={
                "oauth_provider": "google_drive",
                "oauth_separate_account": True,
                "rules": [{"host": "www.googleapis.com", "auth": {"type": "bearer"}}],
            },
        )
        assert created.status_code == 204, created.text
    path = (
        "/api/connections/egress/agents/personal/drive/connect"
        if egress
        else "/api/connections/agents/personal/consent-groups/workspace/connect"
    )
    response = client.post(path, headers=headers, json={})
    assert response.status_code == 200, response.text
    start = response.json()
    query = parse_qs(urlsplit(start["auth_url"]).query)
    assert ("scope.calendar" in query["scope"][0].split()) is (not egress)
    path, params = _callback_for(start)
    completion = _completion(client.get(path, params=params), start)
    if flow == "egress-cancelled":
        asyncio.run(_cancel_oauth_at_reauthorization(monkeypatch, headers, completion))
    else:
        connected = client.post(_COMPLETE, headers=headers, json=completion)
        assert connected.status_code == 200, connected.text
        assert connected.json() == {
            "connected": ["google_drive"],
            "skipped": [] if egress else [{"provider": "google_calendar", "reason": "access was not granted"}],
            "missing_capabilities": [],
        }
    target = separate_account_provider(drive, "drive") if egress else drive
    assert _stored_oauth_credentials(target, signin["paths"], agent_name="personal") is not None
    assert _stored_oauth_credentials(drive if egress else calendar, signin["paths"], agent_name="personal") is None


@pytest.fixture
def audience_session(
    signin: dict[str, Any],
    binding_homeserver: ComputerPeer,
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[TestClient, dict[str, str], dict[str, Any]]:
    """Give two agents the same providers: one follows the agent and the other belongs to the requester."""
    group = OAuthConsentGroup("workspace", "Workspace")
    shared_client = ("test_drive_oauth_client",)
    drive = replace(
        signin["provider"],
        consent_group=group,
        client_config_services=(),
        shared_client_config_services=shared_client,
    )
    calendar = replace(
        _fake_provider(
            "google_calendar",
            credential_service="test_calendar_oauth",
            consent_group=group,
            scopes=("scope.calendar",),
            requester_scoped_credentials=True,
            client_config_services=(),
            shared_client_config_services=shared_client,
        ),
        authorization_url=drive.authorization_url,
        token_url=drive.token_url,
    )
    monkeypatch.setattr(oauth_registry, "_builtin_oauth_providers", lambda: (drive, calendar))
    personal = signin["payload"]["agents"]["personal"]
    tools = [*personal["tools"], "google_calendar", "shell", "egress_credentials"]
    research = {"display_name": "Research", "role": "Research assistant", "worker_scope": "user", "tools": tools}
    payload = {
        **signin["payload"],
        "administrators": ["@alice:example.org"],
        "agents": {"personal": {**personal, "tools": tools}, "research": research},
        "egress_broker": {
            "services": {
                "calendar": {
                    "oauth_provider": calendar.id,
                    "oauth_on_shared_workers": True,
                    "rules": [{"host": "calendar.example.org", "auth": {"type": "bearer"}}],
                },
            },
        },
    }
    _serve(signin, payload, MINDROOM_EGRESS_BROKER_PORT="8768", MINDROOM_WORKER_BACKEND="docker")
    client = signin["client"]
    return client, _bearer(client, binding_homeserver), payload


@pytest.mark.parametrize(
    ("area", "action", "status"),
    [
        ("tool", "connect", 200),
        ("tool", "disconnect", 200),
        ("group", "connect", 200),
        ("egress", "connect", 200),
        ("egress", "disconnect", 200),
        ("egress", "oauth-reuse", 204),
    ],
)
def test_bearer_account_actions_require_the_reviewed_audience_after_reload(
    audience_session: tuple[TestClient, dict[str, str], dict[str, Any]],
    monkeypatch: pytest.MonkeyPatch,
    area: str,
    action: str,
    status: int,
) -> None:
    """The same authorized session and provider IDs must not act on a newly shared audience without review."""
    client, headers, payload = audience_session
    method = "POST"
    stale: dict[str, object]
    fresh: dict[str, object]
    if area == "egress":
        base = "/api/connections/egress/agents/research/calendar"
        # The calendar account remains per-user; what Agent Keys can do with it changes with the agent's scope.
        account = {"provider": "google_calendar", "scope": "user", "separate_account": False, "agent_scope": "user"}
        stale = {"expected_account": account}
        fresh = {"expected_account": {**account, "agent_scope": "shared"}}
        if action == "oauth-reuse":
            method = "PUT"
            stale["acknowledge_approval_bypass"] = fresh["acknowledge_approval_bypass"] = True
    elif area == "group":
        base = "/api/connections/agents/research/consent-groups/workspace"
        prepared = client.post(f"{base}/prepare", headers=headers, json={})
        assert prepared.status_code == 200, prepared.text
        scopes = {"google_drive": "user", "google_calendar": "user"}
        assert prepared.json() == {"providers": scopes}
        stale = {"expected_providers": list(scopes), "expected_account_scopes": scopes}
        fresh = {**stale, "expected_account_scopes": {"google_drive": "shared", "google_calendar": "user"}}
    else:
        base = "/api/connections/agents/research/google_drive"
        stale, fresh = {"expected_account_scope": "user"}, {"expected_account_scope": "shared"}

    # Republish only config, leaving the live bearer store and runtime paths untouched.
    payload["agents"]["research"]["worker_scope"] = "shared"
    publish_api_payload(main.app, payload)
    delegates = {
        "start_connect": AsyncMock(wraps=oauth.start_connect),
        "start_group_connect": AsyncMock(wraps=oauth.start_group_connect),
        "reset_connection": AsyncMock(wraps=oauth.reset_connection),
    }
    for name, spy in delegates.items():
        monkeypatch.setattr(oauth, name, spy)
    path = f"{base}/{action}"
    refused = client.request(method, path, headers=headers, json=stale)
    assert refused.status_code == 412, refused.text
    assert "Reopen Connections" in refused.json()["detail"]
    assert "no-store" in refused.headers["cache-control"]
    for spy in delegates.values():
        spy.assert_not_called()
    state_path = "/api/connections/agents/research/state"
    if action == "oauth-reuse":
        row = client.get(state_path, headers=headers).json()["egress_services"][0]
        assert row["account_scope"] == "user"
        assert row["oauth"]["reuse_enabled"] is False
    accepted = client.request(method, path, headers=headers, json=fresh)
    assert accepted.status_code == status, accepted.text
    if area == "group":
        query = parse_qs(urlsplit(accepted.json()["auth_url"]).query)
        assert set(query["scope"][0].split()) == {"scope.read", "scope.calendar"}
    if action == "oauth-reuse":
        assert client.get(state_path, headers=headers).json()["egress_services"][0]["oauth"]["reuse_enabled"] is True


def test_legacy_sign_in_started_before_scope_change_is_still_rechecked(
    audience_session: tuple[TestClient, dict[str, str], dict[str, Any]],
) -> None:
    """An audience expectation is not needed for the existing check when redeeming a grant."""
    client, headers, payload = audience_session
    started = client.post("/api/connections/agents/research/google_drive/connect", headers=headers, json={})
    assert started.status_code == 200, started.text
    start = started.json()
    callback, params = _callback_for(start)
    completion = _completion(client.get(callback, params=params), start)
    payload["agents"]["research"]["worker_scope"] = "shared"
    publish_api_payload(main.app, payload)
    assert client.post(_COMPLETE, headers=headers, json=completion).status_code == 409


async def _cancel_oauth_at_reauthorization(
    monkeypatch: pytest.MonkeyPatch,
    headers: dict[str, str],
    completion: dict[str, str],
) -> None:
    async def cancel_at_reauthorization(
        request: Request,
        user_id: str,
        agent: str,
        service: str,
    ) -> tuple[OAuthProvider, str | None]:
        completing.cancel()
        return await resolve_egress_oauth_start(request, user_id, agent, service)

    monkeypatch.setattr(connections, "resolve_egress_oauth_start", cancel_at_reauthorization)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=main.app), base_url=PORTAL_ORIGIN) as client:
        completing = asyncio.create_task(client.post(_COMPLETE, headers=headers, json=completion))
        with pytest.raises(asyncio.CancelledError):
            await completing
        assert (await client.post(_COMPLETE, headers=headers, json=completion)).status_code == 404


def test_bearer_scope_excludes_reports_dashboard_and_client_sessions(
    signin: dict[str, Any],
    binding_homeserver: ComputerPeer,
) -> None:
    """Even the bearer of an administrator is not a dashboard, report, or general client login."""
    _serve(
        signin,
        {**signin["payload"], "administrators": ["@alice:example.org"]},
        MINDROOM_PUBLISHED_REPORTS_ACCESS="signed_in",
    )
    client = signin["client"]
    slug, _ = _publish_static_site(client)
    headers = _bearer(client, binding_homeserver)
    assert client.get(_DASHBOARD_ROUTE, headers=headers).status_code == 401
    assert client.get("/api/connections/session", headers=headers).status_code == 401
    assert client.delete("/api/client-sessions", headers=headers).status_code == 401
    with TestClient(create_client_api_app(main.app), base_url=PORTAL_ORIGIN) as matrix_api:
        assert matrix_api.get(_ME, headers=headers).status_code == 404
        assert _exchange(matrix_api).status_code == 404
    report = client.get(f"/reports/public/{slug}/", headers=headers, follow_redirects=False)
    assert report.status_code == 303
    assert report.headers["location"] == SIGN_IN_PAGE
    generic = client.post("/api/client-sessions", json={"openid_token": _OPENID})
    assert generic.status_code == 200
    headers["Authorization"] = f"Bearer {generic.json()['session_token']}"
    assert client.get(_ME, headers=headers).status_code == 401


@pytest.mark.parametrize(
    ("origin", "allowed"),
    [
        (CHAT_ORIGIN, True),
        (_NATIVE, True),
        ("https://localhost", False),
        ("null", False),
        ("https://other.test", False),
    ],
)
def test_connections_cors_and_exchange_follow_the_same_policy(
    signin: dict[str, Any],
    binding_homeserver: ComputerPeer,
    origin: str,
    *,
    allowed: bool,
) -> None:
    """Preflights and the exchange enforce current Connections policy, not dashboard CORS."""
    _serve(signin, MINDROOM_DASHBOARD_CORS_ALLOW_ALL_ORIGINS="true")
    client = signin["client"]
    binding_homeserver.expected_audience = PORTAL_ORIGIN
    preflight = client.options(
        _SELECTION,
        headers={
            "Origin": origin,
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": f"authorization, content-type, {_USER}",
        },
    )
    assert preflight.status_code == (200 if allowed else 400)
    assert preflight.headers.get("access-control-allow-origin") == (origin if allowed else None)
    assert "access-control-allow-credentials" not in preflight.headers
    assert _exchange(client, origin).status_code == (200 if allowed else 403)


def test_android_http_origin_can_be_listed_but_policy_changes_apply_to_live_tokens(
    signin: dict[str, Any],
    binding_homeserver: ComputerPeer,
) -> None:
    """Android needs the configured web origin; removing it cuts off an existing bearer."""
    _serve(signin, MINDROOM_CONNECTIONS_ALLOWED_ORIGINS='["https://localhost"]')
    client = signin["client"]
    headers = _bearer(client, binding_homeserver, "https://localhost")
    assert client.get(_ME, headers=headers).status_code == 200
    _serve(signin)
    denied = client.get(_ME, headers=headers)
    assert denied.status_code == 401
    assert "access-control-allow-origin" not in denied.headers
    assert _exchange(client, "https://localhost").status_code == 403
    _serve(signin, MINDROOM_CONNECTIONS_ALLOWED_ORIGINS="[]")
    assert _exchange(client, _NATIVE).status_code == 403


@pytest.mark.parametrize("base_url", [PORTAL_ORIGIN, "http://backend.example.test"], ids=["direct", "tls-proxy"])
def test_same_origin_get_without_origin_header(
    signin: dict[str, Any],
    binding_homeserver: ComputerPeer,
    base_url: str,
) -> None:
    """A same-origin read uses the public deployment even behind a TLS-terminating proxy."""
    _serve(signin, MINDROOM_CONNECTIONS_ALLOWED_ORIGINS=json.dumps([PORTAL_ORIGIN, CHAT_ORIGIN]))
    client = TestClient(main.app, base_url=base_url)
    same = _bearer(client, binding_homeserver, PORTAL_ORIGIN)
    del same["Origin"]
    fetch_site = {**same, "Sec-Fetch-Site": "same-origin"}
    response = client.get(_ME, headers=fetch_site)
    assert response.status_code == 200, response.text
    assert client.get(_ME, headers=same).status_code == (200 if base_url == PORTAL_ORIGIN else 403)
    assert client.get(_ME, headers={**same, "Sec-Fetch-Site": "cross-site"}).status_code == 403
    duplicate = [*fetch_site.items(), ("Sec-Fetch-Site", "cross-site")]
    assert client.get(_ME, headers=duplicate).status_code == 403
    cross = _bearer(client, binding_homeserver)
    assert client.get(_ME, headers={**cross, "Origin": PORTAL_ORIGIN}).status_code == 403
    del cross["Origin"]
    assert client.get(_ME, headers=cross).status_code == 403
    assert client.get(_ME, headers={**cross, "Sec-Fetch-Site": "same-origin"}).status_code == 403
    assert client.delete(_TOKEN, headers=fetch_site).status_code == 403


def test_codex_refresh_requires_same_origin_or_origin_bound_bearer(
    signin: dict[str, Any],
    binding_homeserver: ComputerPeer,
) -> None:
    """The new mutation requires the same origin proof as Codex connect and disconnect."""
    path = "/api/connections/model-accounts/codex/refresh"
    client = signin["client"]
    assert sign_in(client, "openid-secret").status_code == 200
    assert client.post(path, json={}).status_code == 403
    assert client.post(path, headers={"Origin": CHAT_ORIGIN}, json={}).status_code == 403
    assert client.post(path, headers={"Origin": PORTAL_ORIGIN}, json={}).status_code == 204
    headers = _bearer(client, binding_homeserver)
    assert client.post(path, headers=headers, json={}).status_code == 204
    assert client.post(path, headers={**headers, "Origin": PORTAL_ORIGIN}, json={}).status_code == 403


def test_no_fallback_to_valid_cookie_and_no_stale_user_access(
    signin: dict[str, Any],
    binding_homeserver: ComputerPeer,
) -> None:
    """An authenticated bearer can revoke itself, but cannot borrow a browser login or stale grants."""
    client = signin["client"]
    headers = _bearer(client, binding_homeserver)
    sibling = _bearer(client, binding_homeserver)
    binding_homeserver.openid_subject = "@bob:example.org"
    assert sign_in(client, "openid-secret").status_code == 200
    binding_homeserver.openid_subject = "@alice:example.org"
    auth = headers["Authorization"]
    assert client.get(_ME, headers={"Authorization": auth.replace(_SCHEME, "Bearer", 1)}).json()["matrix_user_id"] == (
        "@bob:example.org"
    )
    assert client.get(_ME, headers={**headers, "Authorization": f"{auth}, Basic ZGVtbw=="}).status_code == 401
    assert client.get(_ME, headers={**headers, "Authorization": f"{_SCHEME} invalid"}).status_code == 401
    mismatched = client.get(_ME, headers={**headers, _USER: "@bob:example.org"})
    assert mismatched.status_code == 401
    assert "www-authenticate" not in mismatched.headers
    assert client.get(_ME, headers={key: value for key, value in headers.items() if key != _USER}).status_code == 401
    mixed_case = headers["Authorization"].replace(_SCHEME, _SCHEME.swapcase(), 1)
    assert client.get(_ME, headers={**headers, "Authorization": mixed_case}).json()["matrix_user_id"] == (
        "@alice:example.org"
    )
    personal = {**signin["payload"]["agents"]["personal"], "access": {"users": ["@bob:example.org"]}}
    _serve(signin, {**signin["payload"], "agents": {"personal": personal}})
    assert client.get(_ME, headers=headers).status_code == 403
    assert client.post(_COMPLETE, headers=headers, json={}).status_code == 403
    assert _exchange(client).status_code == 403
    assert client.delete(_TOKEN, headers={"Origin": CHAT_ORIGIN}).status_code == 401
    assert client.delete(_TOKEN, headers={**headers, _USER: "@bob:example.org"}).status_code == 401
    assert client.delete(_TOKEN, headers={**headers, "Origin": _NATIVE}).status_code == 403
    assert client.delete(_TOKEN, headers=headers).status_code == 204

    _serve(signin)
    assert client.get(_ME, headers=headers).status_code == 401
    assert client.get(_ME, headers=sibling).status_code == 200
    assert client.get(_ME).json()["matrix_user_id"] == "@bob:example.org"


@pytest.mark.parametrize(
    "authorization",
    ["Bearer proxy-token", "Basic ZXhhbXBsZTp0ZXN0", f'Digest username="demo, {_SCHEME} example"'],
)
def test_forwarded_authorization_preserves_browser_session(signin: dict[str, Any], authorization: str) -> None:
    """Keep the standalone session probe and its data routes on the same browser login."""
    client = signin["client"]
    headers = {"Authorization": authorization}
    assert client.get(_ME, headers=headers).status_code == 401
    assert sign_in(client, "alice", headers=headers).status_code == 200
    assert client.get("/api/connections/session", headers=headers).json()["matrix_user_id"] == "@alice:example.org"
    me = client.get(_ME, headers=headers)
    assert me.status_code == 200, me.text
    assert me.json()["matrix_user_id"] == "@alice:example.org"
    assert client.post(f"{_DRIVE}/connect", headers={**headers, "Origin": CHAT_ORIGIN}, json={}).status_code == 403


def test_forwarded_bearer_preserves_trusted_upstream_connections_auth(signin: dict[str, Any]) -> None:
    """A separate gateway assertion still signs in when the proxy forwards its own bearer."""
    _serve(signin, **trusted_upstream_env())
    client = signin["client"]
    headers = {**trusted_upstream_headers(), "Origin": PORTAL_ORIGIN, "Authorization": "Bearer proxy-token"}
    assert client.get("/api/connections/session", headers=headers).json()["matrix_user_id"] == "@alice:example.org"
    response = client.get(_ME, headers=headers)
    assert response.status_code == 200, response.text
    assert response.json()["matrix_user_id"] == "@alice:example.org"
    response = client.get(_ME, headers={**headers, "Authorization": f"Bearer proxy-token, {_SCHEME}"})
    assert response.status_code == 401
    assert response.headers["www-authenticate"] == _SCHEME


def test_raw_authorization_jwt_preserves_upstream_connections_auth(signin: dict[str, Any]) -> None:
    """Keep the configured raw JWT on browser routes without weakening bearer-only dispatch."""
    settings = trusted_upstream_env() | {
        "MINDROOM_TRUSTED_UPSTREAM_JWT_HEADER": "aUtHoRiZaTiOn",
        "MINDROOM_API_KEY": "",
    }
    _serve(signin, **settings)
    client = signin["client"]
    assert not client.cookies
    jwt = trusted_upstream_headers()["X-Trusted-Jwt"]
    headers = {"Authorization": jwt}
    assert client.get("/api/connections/session", headers=headers).json()["matrix_user_id"] == "@alice:example.org"
    response = client.get(_ME, headers=headers)
    assert response.status_code == 200, response.text
    assert response.json()["matrix_user_id"] == "@alice:example.org"
    assert client.get(_ME, headers={**headers, _USER: "@bob:example.org"}).status_code == 401
    assert client.get(_ME, headers={"Authorization": f"{jwt}broken"}).status_code == 401
    assert client.get(_DASHBOARD_ROUTE, headers=headers).status_code == 403

    connect = f"{_DRIVE}/connect"
    assert client.post(connect, headers={**headers, "Origin": CHAT_ORIGIN}, json={}).status_code == 403
    started = client.post(connect, headers={**headers, "Origin": PORTAL_ORIGIN}, json={})
    assert started.status_code == 200, started.text
    assert "completion_secret" not in started.json()
    assert client.post(_COMPLETE, headers={**headers, "Origin": PORTAL_ORIGIN}, json={}).status_code == 401

    assert sign_in(client, "bob").status_code == 200
    assert client.get(_ME).json()["matrix_user_id"] == "@bob:example.org"
    for authorization in (
        f"{_SCHEME.swapcase()} {jwt}",
        _SCHEME,
        f"{_SCHEME}=malformed",
        f"{jwt}, {_SCHEME} invalid",
        f"Basic dGVzdA==, {_SCHEME.lower()}\tinvalid",
    ):
        response = client.get(_ME, headers={"Authorization": authorization})
        assert response.status_code == 401
        assert response.headers.get("www-authenticate") == _SCHEME
    duplicate = client.get(_ME, headers=[("Authorization", jwt), ("authorization", f"{_SCHEME} invalid")])
    assert duplicate.status_code == 401


@pytest.mark.parametrize("boundary", ["lifespan", "unbind", "runtime-paths"])
def test_connections_bearer_expires_at_the_runtime_boundary(
    signin: dict[str, Any],
    binding_homeserver: ComputerPeer,
    boundary: str,
) -> None:
    """Reusing the app with the same origin and eligible user still requires a fresh token."""
    client = signin["client"]
    with client if boundary == "lifespan" else nullcontext():
        headers = _bearer(client, binding_homeserver)
        assert client.get(_ME, headers=headers).status_code == 200

    if boundary == "unbind":
        main.unbind_embedded_runtime(main.app)
        _serve(signin)
    elif boundary == "runtime-paths":
        _serve(signin, MINDROOM_NAMESPACE="replacement")

    with client if boundary == "lifespan" else nullcontext():
        expired = client.get(_ME, headers=headers)
        assert expired.status_code == 401, expired.text
        assert expired.headers.get("www-authenticate") == _SCHEME
        assert expired.headers.get("access-control-expose-headers") == "WWW-Authenticate"
        assert client.get(_ME, headers=_bearer(client, binding_homeserver)).status_code == 200


def test_expired_connections_token_does_not_fall_back_to_the_portal_session(
    signin: dict[str, Any],
    binding_homeserver: ComputerPeer,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Expiry cannot race between completion and data reads or fall back to the live cookie."""
    with signin["client"] as client:
        headers = _bearer(client, binding_homeserver)
        assert sign_in(client, "openid-secret").status_code == 200
        store = app_state(main.app).connections_sessions
        assert store is not None
        now = store.clock()

        def expired_clock() -> float:
            # If completion runs in a worker, finish an overlapping read on the API loop before it removes the entry.
            try:
                asyncio.get_running_loop()
            except RuntimeError:
                assert client.get(_ME, headers=headers).status_code == 401
            return now + 86_400

        monkeypatch.setattr(store, "clock", expired_clock)
        completion = client.post(_COMPLETE, headers=headers, json={})
        assert completion.status_code == 401
        assert completion.headers.get("www-authenticate") == _SCHEME
        assert client.get(_ME, headers=headers).status_code == 401
        selection = client.get(_SELECTION, headers=headers)
        assert selection.status_code == 401
        assert selection.headers.get("www-authenticate") == _SCHEME
        assert client.get(_ME).status_code == 200


@pytest.mark.parametrize("origin", [CHAT_ORIGIN, _NATIVE])
def test_exchange_refuses_missing_binding_and_wrong_audience(
    signin: dict[str, Any],
    binding_homeserver: ComputerPeer,
    origin: str,
) -> None:
    """All origins require proof bound by the homeserver to this deployment."""
    client = signin["client"]
    assert _exchange(client, origin).status_code == 403
    binding_homeserver.expected_audience = "https://wrong-backend.test"
    denied = _exchange(client, origin)
    assert denied.status_code == 401
    assert _OPENID["access_token"] not in denied.text
