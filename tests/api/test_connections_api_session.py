"""Direct HTTP Connections authority, with a real OpenID exchange against a local homeserver peer."""

from __future__ import annotations

import asyncio
import json
import socket
from dataclasses import replace
from typing import TYPE_CHECKING, Any
from urllib.parse import parse_qs, urlsplit

import httpx
import pytest
import uvicorn
from fastapi.testclient import TestClient

from mindroom.api import main
from mindroom.api.app_state import app_state
from mindroom.api.client_api import create_client_api_app
from mindroom.oauth import registry as oauth_registry
from mindroom.oauth.providers import OAuthConsentGroup
from tests.api.test_connections_signin import (
    _DASHBOARD_ROUTE,
    CHAT_ORIGIN,
    PORTAL_ORIGIN,
    _serve,
    sign_in,
)
from tests.api.test_connections_signin import binding_homeserver as binding_homeserver  # noqa: PLC0414
from tests.api.test_connections_signin import signin as signin  # noqa: PLC0414
from tests.api.test_oauth_api import _fake_provider
from tests.api.test_report_publishing_api import _publish_static_site

if TYPE_CHECKING:
    from httpx import Response

    from tests.computer_helpers import ComputerPeer

_TOKEN = "/api/connections/session/token"  # noqa: S105
_ME = "/api/connections/me"
_SELECTION = "/api/connections/mcp/selection"
_USER = "X-MindRoom-Connections-User"
_NATIVE = "capacitor://localhost"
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
    return {"Authorization": f"Bearer {body['token']}", _USER: body["matrix_user_id"], "Origin": origin}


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
    # The log route passes auth but requires a live broker, which this app does not start.
    assert (await client.get("/api/connections/egress/logs", headers=headers)).status_code == 409
    assert (await client.get(_ME, headers=headers)).json()["matrix_user_id"] == "@alice:example.org"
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


def test_provider_consent_starts_but_cannot_complete_with_a_portal_cookie(
    signin: dict[str, Any],
    binding_homeserver: ComputerPeer,
) -> None:
    """Starting OAuth returns a provider URL, not a broader browser session or callback grant."""
    client = signin["client"]
    headers = _bearer(client, binding_homeserver)
    base = "/api/connections/agents/personal/google_drive"
    started = client.post(f"{base}/connect", headers=headers, json={})
    assert started.status_code == 200, started.text
    body = started.json()
    assert body["flow_id"]
    url = urlsplit(body["auth_url"])
    assert url.hostname == "auth.example.test"
    state = parse_qs(url.query)["state"][0]
    assert sign_in(client, "openid-secret").status_code == 200
    refused = client.get("/api/oauth/google_drive/callback", params={"code": "test-code", "state": state})
    assert refused.status_code >= 400
    assert client.get(f"{base}/status", headers=headers).json()["connected"] is False


@pytest.mark.parametrize("egress", [False, True], ids=["group", "egress"])
def test_bearer_can_start_other_personal_consent_flows(
    signin: dict[str, Any],
    binding_homeserver: ComputerPeer,
    monkeypatch: pytest.MonkeyPatch,
    *,
    egress: bool,
) -> None:
    """The egress and grouped starts record authorized targets and the expected provider scopes."""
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
            client_config_services=(),
            shared_client_config_services=shared_client,
        ),
        authorization_url=drive.authorization_url,
        token_url=drive.token_url,
    )
    monkeypatch.setattr(oauth_registry, "_builtin_oauth_providers", lambda: (drive, calendar))
    agent = signin["payload"]["agents"]["personal"]
    services = {
        "drive": {
            "oauth_provider": "google_drive",
            "rules": [{"host": "www.googleapis.com", "auth": {"type": "bearer"}}],
        },
    }
    _serve(
        signin,
        {
            **signin["payload"],
            "agents": {
                "personal": {**agent, "tools": [*agent["tools"], "google_calendar", "shell", "egress_credentials"]},
            },
            "egress_broker": {"services": services},
        },
        MINDROOM_EGRESS_BROKER_PORT="8768",
        MINDROOM_WORKER_BACKEND="docker",
    )
    client = signin["client"]
    headers = _bearer(client, binding_homeserver)
    path = (
        "/api/connections/egress/agents/personal/drive/connect"
        if egress
        else "/api/connections/agents/personal/consent-groups/workspace/connect"
    )
    response = client.post(path, headers=headers, json={})
    assert response.status_code == 200, response.text
    query = parse_qs(urlsplit(response.json()["auth_url"]).query)
    assert "state" in query
    assert ("scope.calendar" in query["scope"][0].split()) is (not egress)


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
    assert report.headers["location"] == f"{CHAT_ORIGIN}/connections?intent=signin"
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
    assert denied.status_code == 403
    assert "access-control-allow-origin" not in denied.headers
    _serve(signin, MINDROOM_CONNECTIONS_ALLOWED_ORIGINS="[]")
    assert _exchange(client, _NATIVE).status_code == 403


def test_same_origin_get_without_origin_header(signin: dict[str, Any], binding_homeserver: ComputerPeer) -> None:
    """An omitted Origin works only for a read with a token bound to the deployment origin."""
    _serve(signin, MINDROOM_CONNECTIONS_ALLOWED_ORIGINS=json.dumps([PORTAL_ORIGIN, CHAT_ORIGIN]))
    client = signin["client"]
    same = _bearer(client, binding_homeserver, PORTAL_ORIGIN)
    del same["Origin"]
    assert client.get(_ME, headers={**same, "Sec-Fetch-Site": "same-origin"}).status_code == 200
    assert client.get(_ME, headers={**same, "Sec-Fetch-Site": "cross-site"}).status_code == 403
    cross = _bearer(client, binding_homeserver)
    assert client.get(_ME, headers={**cross, "Origin": PORTAL_ORIGIN}).status_code == 403
    del cross["Origin"]
    assert client.get(_ME, headers=cross).status_code == 403
    assert client.delete(_TOKEN, headers=same).status_code == 403


def test_no_fallback_to_valid_cookie_and_no_stale_user_access(
    signin: dict[str, Any],
    binding_homeserver: ComputerPeer,
) -> None:
    """Presented bearer credentials cannot borrow the browser cookie or stale user grants."""
    client = signin["client"]
    headers = _bearer(client, binding_homeserver)
    binding_homeserver.openid_subject = "@bob:example.org"
    assert sign_in(client, "openid-secret").status_code == 200
    binding_homeserver.openid_subject = "@alice:example.org"
    assert client.get(_ME).json()["matrix_user_id"] == "@bob:example.org"
    assert client.get(_ME, headers={**headers, "Authorization": "Bearer invalid"}).status_code == 401
    assert client.get(_ME, headers={**headers, _USER: "@bob:example.org"}).status_code == 401
    assert client.get(_ME, headers={key: value for key, value in headers.items() if key != _USER}).status_code == 401
    assert client.get(_ME, headers=headers).json()["matrix_user_id"] == "@alice:example.org"
    personal = {**signin["payload"]["agents"]["personal"], "access": {"users": ["@bob:example.org"]}}
    _serve(signin, {**signin["payload"], "agents": {"personal": personal}})
    assert client.get(_ME, headers=headers).status_code == 403
    assert _exchange(client).status_code == 403


def test_expired_connections_token_does_not_fall_back_to_the_portal_session(
    signin: dict[str, Any],
    binding_homeserver: ComputerPeer,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The store rejects an expired bearer even with an independently live cookie."""
    client = signin["client"]
    headers = _bearer(client, binding_homeserver)
    assert sign_in(client, "openid-secret").status_code == 200
    store = app_state(main.app).connections_sessions
    assert store is not None
    now = store.clock()
    monkeypatch.setattr(store, "clock", lambda: now + 86_400)
    assert client.get(_ME, headers=headers).status_code == 401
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
