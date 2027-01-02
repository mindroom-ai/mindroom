"""Personal portal API isolation and existing OAuth lifecycle integration."""

from __future__ import annotations

import re
import time
from dataclasses import replace
from typing import TYPE_CHECKING, Any, Literal
from unittest.mock import AsyncMock, Mock, patch
from urllib.parse import parse_qs, urlparse

import httpx
import jwt
import nio
import pytest
import yaml
from aiohttp import ClientConnectionError
from fastapi import HTTPException
from fastapi.testclient import TestClient
from structlog.testing import capture_logs

from mindroom.api import config_lifecycle, connections, main, oauth
from mindroom.api.app_state import app_state
from mindroom.credentials.manager import get_runtime_credentials_manager
from mindroom.matrix.state import MatrixState
from mindroom.oauth import credential_lifecycle
from mindroom.oauth import discovery as oauth_discovery
from mindroom.oauth import registry as oauth_registry
from mindroom.oauth import service as oauth_service
from mindroom.oauth.google import google_oauth_provider
from mindroom.oauth.providers import (
    OAuthAccessVerificationResult,
    OAuthConsentGroup,
    OAuthProviderError,
    OAuthRuntimeEndpoints,
)
from mindroom.personal_agents import _append_personal_agent_roster_entry
from mindroom.tool_system.worker_routing import ToolExecutionIdentity, resolve_worker_target
from tests.api.conftest import (
    publish_api_payload,
    trusted_upstream_env,
    trusted_upstream_jwks,
    trusted_upstream_jwt,
    trusted_upstream_jwt_key,
)
from tests.api.test_oauth_api import (
    _expect_opener_notice,
    _fail_connection_status,
    _fake_provider,
    _runtime_paths,
    _stored_oauth_credentials,
)
from tests.matrix_state_helpers import save_matrix_state
from tests.runtime_fakes import bind_test_embedded_runtime
from tests.test_personal_agents_config import _entry as personal_agent_entry

if TYPE_CHECKING:
    from pathlib import Path

    from aioresponses import aioresponses

    from mindroom.constants import RuntimePaths
    from mindroom.oauth.providers import OAuthAccessVerificationContext, OAuthProvider


@pytest.fixture
def portal(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, enforce_turn_authorization: None) -> dict[str, Any]:  # noqa: ARG001
    """Serve the real API with signed users and one private agent."""
    key = trusted_upstream_jwt_key()
    monkeypatch.setattr(jwt.PyJWKClient, "fetch_data", lambda _client: trusted_upstream_jwks(key))
    monkeypatch.setattr(
        "mindroom.outbound_http.server_fetch.socket.getaddrinfo",
        lambda *_args, **_kwargs: [(0, 0, 0, "", ("93.184.216.34", 0))],
    )
    env = {
        **trusted_upstream_env(),
        "MINDROOM_CONNECTIONS_AGENT": "personal",
        "MINDROOM_PUBLIC_URL": "https://portal.example.org",
        "MATRIX_HOMESERVER": "http://localhost:8008",
        "TEST_OAUTH_CLIENT_ID": "test-client",
        "TEST_OAUTH_CLIENT_SECRET": "test-secret",
        # Agent Keys starts off here; `_enable_egress_broker` turns it on.
        "MINDROOM_EGRESS_BROKER_PORT": "off",
    }
    paths = _runtime_paths(tmp_path, env)
    payload = {
        "administrators": ["@admin:example.org"],
        "models": {"default": {"provider": "ollama", "id": "test-model"}},
        "agents": {
            "personal": {
                "display_name": "Personal Mind",
                "role": "Personal assistant",
                "tools": ["calculator", {"name": "google_drive", "defer": True}],
                "private": {"per": "user_agent"},
                "access": {"users": ["@alice:example.org", "@bob:example.org"]},
            },
        },
    }
    main.initialize_api_app(main.app, paths)
    bind_test_embedded_runtime(main.app)
    publish_api_payload(main.app, payload)
    provider = _fake_provider(provider_id="google_drive", credential_service="google_drive_oauth")
    monkeypatch.setattr(
        oauth_registry,
        "_builtin_oauth_providers",
        lambda: (provider,),
    )
    headers = {
        name: {
            "X-Trusted-Jwt": trusted_upstream_jwt(
                key,
                user_id=name,
                email=f"{name}@example.org",
                matrix_user_id=f"@{name}:example.org",
            ),
            "Origin": "https://portal.example.org",
        }
        for name in ("alice", "bob", "mallory", "admin")
    }
    return {
        "client": TestClient(main.app, base_url="https://portal.example.org"),
        "headers": headers,
        "paths": paths,
        "payload": payload,
        "provider": provider,
    }


def _enable_egress_broker(portal: dict[str, Any]) -> None:
    """Restart the API with an egress broker port, which turns Agent Keys on, and republish the portal's config."""
    paths = replace(portal["paths"], process_env={**portal["paths"].process_env, "MINDROOM_EGRESS_BROKER_PORT": "8768"})
    portal["paths"] = paths
    main.initialize_api_app(main.app, paths)
    bind_test_embedded_runtime(main.app)
    publish_api_payload(main.app, portal["payload"])


def test_catalog_includes_deferred_oauth_tools_without_status_calls(
    portal: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A private agent exposes its allowed OAuth tools without dashboard internals."""
    status = AsyncMock(side_effect=AssertionError("Catalog must not load remote status"))
    monkeypatch.setattr(oauth, "connection_status", status)
    response = portal["client"].get("/api/connections", headers=portal["headers"]["alice"])
    assert response.status_code == 200, response.text
    assert response.json()["agents"][0]["agent_display_name"] == "Personal Mind"
    assert [item["provider"] for item in response.json()["agents"][0]["services"]] == ["google_drive"]
    assert response.json()["agents"][0]["services"][0]["tools"] == ["google_drive"]
    assert "credential_service" not in response.text
    assert "no-store" in response.headers["cache-control"]
    status.assert_not_called()


def test_catalog_lists_tools_without_browser_authentication(portal: dict[str, Any]) -> None:
    """Tool visibility does not depend on having an OAuth provider."""
    portal["payload"]["agents"]["personal"]["tools"].extend(["matrix_message", "claude_agent"])
    publish_api_payload(main.app, portal["payload"])
    response = portal["client"].get("/api/connections", headers=portal["headers"]["alice"])
    assert response.status_code == 200, response.text
    tools = {tool["name"]: tool for tool in response.json()["agents"][0]["tools"]}
    assert tools["calculator"]["provider"] is None
    assert tools["calculator"]["mcp_available"] is True
    assert tools["google_drive"]["provider"] == "google_drive"
    assert tools["matrix_message"]["mcp_available"] is False
    assert tools["claude_agent"]["mcp_available"] is False


@pytest.mark.parametrize(
    ("with_oauth", "provider_name", "expected_provider_name"),
    [(False, None, None), (True, "  Wiki sign-in  ", "Wiki sign-in"), (True, "   ", "MCP Wiki")],
)
def test_catalog_uses_mcp_display_metadata_without_exposing_model_instructions(
    portal: dict[str, Any],
    with_oauth: bool,
    provider_name: str | None,
    expected_provider_name: str | None,
) -> None:
    """Tool copy and connection summaries stay separate from OAuth labels and model instructions."""
    server: dict[str, Any] = {
        "transport": "streamable-http",
        "url": "https://mcp.example.test/mcp",
        "display_name": "  Team Wiki  ",
        "summary": "  Search and edit team documentation  ",
    }
    if with_oauth:
        server["description"] = "Model-only instructions for handling connection errors"
        server["auth"] = {
            "type": "oauth",
            "display_name": provider_name,
            "discovery": "manual",
            "authorization_url": "https://auth.example.test/authorize",
            "token_url": "https://auth.example.test/token",
        }
    portal["payload"]["mcp_servers"] = {"wiki": server}
    portal["payload"]["agents"]["personal"]["tools"] = ["mcp_wiki"]
    publish_api_payload(main.app, portal["payload"])

    response = portal["client"].get("/api/connections", headers=portal["headers"]["alice"])

    assert response.status_code == 200, response.text
    agent = response.json()["agents"][0]
    assert agent["tools"][0]["display_name"] == "Team Wiki"
    assert agent["tools"][0]["description"] == "Search and edit team documentation"
    assert "Model-only" not in response.text
    if with_oauth:
        assert agent["services"][0]["display_name"] == expected_provider_name
        assert agent["services"][0]["description"] == "Search and edit team documentation"
    else:
        assert agent["services"] == []


@pytest.mark.parametrize("agent_name", ["personal", "research"])
@pytest.mark.parametrize(
    ("content_type", "body", "expected"),
    [
        ("image/png", b"thumbnail", 200),
        ("image/svg+xml", b"thumbnail", 204),
        ("image/png", b"", 204),
        ("image/png", b"x" * (1024 * 1024 + 1), 204),
    ],
    ids=["raster", "svg", "empty", "oversized"],
)
def test_avatar_serves_current_matrix_thumbnail(
    shared_portal: dict[str, Any],
    agent_name: str,
    content_type: str,
    body: bytes,
    expected: int,
    aioresponse_factory: type[aioresponses],
) -> None:
    """Visible private and management-only shared agents use their saved Matrix identity."""
    state = MatrixState()
    state.add_account(f"agent_{agent_name}", "custom_bot", None, domain="example.org", access_token="avatar-token")  # noqa: S106
    save_matrix_state(state, shared_portal["paths"])
    with aioresponse_factory() as matrix:
        matrix.get(
            "http://localhost:8008/_matrix/client/v3/profile/@custom_bot:example.org",
            payload={"avatar_url": "mxc://example.org/current-avatar"},
        )
        matrix.get(
            "http://localhost:8008/_matrix/client/v1/media/thumbnail/example.org/current-avatar"
            "?width=96&height=96&method=scale&allow_remote=true",
            body=body,
            content_type=content_type,
        )
        response = shared_portal["client"].get(
            f"/api/connections/agents/{agent_name}/avatar",
            headers=shared_portal["headers"]["alice"],
        )
        assert response.status_code == expected, (response.text, list(matrix.requests))
        assert all(
            call.kwargs["headers"]["Authorization"] == "Bearer avatar-token"
            for calls in matrix.requests.values()
            for call in calls
        )
    if expected != 200:
        return
    assert response.content == b"thumbnail"
    assert response.headers["content-type"] == "image/png"
    assert response.headers["x-content-type-options"] == "nosniff"
    assert "no-store" in response.headers["cache-control"]
    assert "avatar-token" not in str(response.headers)


@pytest.mark.parametrize("avatar_url", [None, "https://example.org/picture.png", "mxc://example.org/"])
def test_avatar_without_image_is_204(
    portal: dict[str, Any],
    avatar_url: str | None,
    aioresponse_factory: type[aioresponses],
) -> None:
    """An absent or non-Matrix picture is "no avatar", never an arbitrary URL proxy, and never a 404 in the console."""
    state = MatrixState()
    state.add_account("agent_personal", "personal", None, domain="example.org", access_token="avatar-token")  # noqa: S106
    save_matrix_state(state, portal["paths"])
    with aioresponse_factory() as matrix:
        matrix.get(
            re.compile(r"http://localhost:8008/_matrix/client/v3/profile/.*"),
            payload={"avatar_url": avatar_url},
        )
        response = portal["client"].get("/api/connections/agents/personal/avatar", headers=portal["headers"]["alice"])
        assert not any("thumbnail" in str(key) for key in matrix.requests)
    assert response.status_code == 204
    assert response.content == b""
    assert "no-store" in response.headers["cache-control"]


def test_avatar_of_an_agent_without_a_matrix_account_is_204(portal: dict[str, Any]) -> None:
    """An agent that has not logged into Matrix yet has no avatar either."""
    response = portal["client"].get("/api/connections/agents/personal/avatar", headers=portal["headers"]["alice"])
    assert response.status_code == 204
    assert response.content == b""


@pytest.mark.parametrize("stage", ["profile", "thumbnail"])
def test_avatar_maps_matrix_response_errors_to_upstream_failure(portal: dict[str, Any], stage: str) -> None:
    """Connections preserves Matrix response failures while retaining its separate authorization."""
    matrix_client = AsyncMock()
    matrix_client.user_id = "@personal:example.org"
    matrix_client.get_profile.return_value = (
        nio.ProfileGetError("rate limited", status_code="M_LIMIT_EXCEEDED")
        if stage == "profile"
        else nio.ProfileGetResponse(avatar_url="mxc://example.org/current-avatar")
    )
    matrix_client.thumbnail.return_value = nio.ThumbnailError("server error", status_code="M_UNKNOWN")
    matrix_client.close = AsyncMock()

    with patch(
        "mindroom.api.connections.create_agent_http_client",
        return_value=matrix_client,
    ):
        response = portal["client"].get(
            "/api/connections/agents/personal/avatar",
            headers=portal["headers"]["alice"],
        )

    assert response.status_code == 502
    matrix_client.close.assert_awaited_once_with()


@pytest.mark.parametrize(
    ("user", "agent_name", "expected"),
    [("alice", "support", 404), ("bob", "other_private", 404), (None, "personal", 401)],
)
def test_avatar_requires_visible_agent(
    shared_portal: dict[str, Any],
    user: str | None,
    agent_name: str,
    expected: int,
    aioresponse_factory: type[aioresponses],
) -> None:
    """Signed-in access alone cannot reveal agents the user may not use, including private ones."""
    with aioresponse_factory() as matrix:
        response = shared_portal["client"].get(
            f"/api/connections/agents/{agent_name}/avatar",
            headers=shared_portal["headers"][user] if user else {},
        )
        assert not matrix.requests
    assert response.status_code == expected


@pytest.mark.parametrize(
    ("user", "is_administrator"),
    [("admin", True), ("bob", False), ("mallory", False)],
)
def test_me_returns_identity_and_admin_flag(portal: dict[str, Any], user: str, is_administrator: bool) -> None:
    """Every signed user, even one with no agents, learns who they are and whether the dashboard is open to them."""
    response = portal["client"].get("/api/connections/me", headers=portal["headers"][user])
    assert response.status_code == 200, response.text
    assert response.json() == {
        "matrix_user_id": f"@{user}:example.org",
        "display_name": user,
        "email": f"{user}@example.org",
        "is_administrator": is_administrator,
        "egress_enabled": False,
        "contacts_enabled": False,
        "dashboard_url": "/",
    }
    assert "no-store" in response.headers["cache-control"]


def test_me_links_the_dashboard_on_its_own_host(portal: dict[str, Any]) -> None:
    """With `MINDROOM_DASHBOARD_URL` set, the Connections pages send administrators to that host."""
    snapshot = config_lifecycle.require_api_state(main.app).snapshot
    snapshot.runtime_paths = replace(
        snapshot.runtime_paths,
        process_env={**snapshot.runtime_paths.process_env, "MINDROOM_DASHBOARD_URL": "https://Admin.example.org/"},
    )
    response = portal["client"].get("/api/connections/me", headers=portal["headers"]["admin"])
    assert response.status_code == 200, response.text
    assert response.json()["dashboard_url"] == "https://admin.example.org/"


def _read_profiles_as_running_agent(portal: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    state = MatrixState()
    state.add_account("agent_general", "mindroom_general", None, domain="example.org", access_token="agent-token")  # noqa: S106
    save_matrix_state(state, portal["paths"])
    monkeypatch.setattr(app_state(main.app), "room_bots", {"general": Mock(running=True)})


@pytest.mark.parametrize(
    ("status", "payload", "expected"),
    [(200, {"displayname": "Bob Builder"}, "Bob Builder"), (200, {}, "bob"), (404, {"errcode": "M_NOT_FOUND"}, "bob")],
)
def test_me_names_the_user_by_matrix_display_name(
    portal: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    status: int,
    payload: dict[str, str],
    expected: str,
    aioresponse_factory: type[aioresponses],
) -> None:
    """The header greets the user by their Matrix display name, and by their localpart when the profile has none.

    With no owner account, the profile is read as a running agent.
    """
    _read_profiles_as_running_agent(portal, monkeypatch)
    with aioresponse_factory() as matrix:
        matrix.get(
            "http://localhost:8008/_matrix/client/v3/profile/@bob:example.org/displayname",
            status=status,
            payload=payload,
        )
        response = portal["client"].get("/api/connections/me", headers=portal["headers"]["bob"])
        assert len(matrix.requests) == 1, list(matrix.requests)
        assert next(iter(matrix.requests.values()))[0].kwargs["headers"]["Authorization"] == "Bearer agent-token"
    assert response.status_code == 200, response.text
    assert response.json()["display_name"] == expected


@pytest.mark.parametrize(
    "failure",
    [
        {"exception": ClientConnectionError("refused")},
        {"status": 429, "payload": {"errcode": "M_LIMIT_EXCEEDED", "retry_after_ms": 5000}},
    ],
    ids=["unreachable", "rate-limited"],
)
def test_me_falls_back_at_once_when_the_homeserver_fails(
    portal: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    failure: dict[str, Any],
    aioresponse_factory: type[aioresponses],
) -> None:
    """A homeserver that is down or rate limiting gets one try, so the header links are not held up by retries."""
    _read_profiles_as_running_agent(portal, monkeypatch)
    with aioresponse_factory() as matrix:
        matrix.get(re.compile(r"http://localhost:8008/_matrix/client/v3/profile/.*"), repeat=True, **failure)
        started = time.monotonic()
        response = portal["client"].get("/api/connections/me", headers=portal["headers"]["bob"])
        elapsed = time.monotonic() - started
        assert sum(len(calls) for calls in matrix.requests.values()) == 1, list(matrix.requests)
    assert response.status_code == 200, response.text
    assert response.json()["display_name"] == "bob"
    assert elapsed < 1.5


@pytest.mark.parametrize("broker_on", [False, True])
def test_me_says_whether_agent_keys_are_enabled(portal: dict[str, Any], *, broker_on: bool) -> None:
    """The Connections header learns whether the egress broker is on, so it links the Agent Keys page only then."""
    if broker_on:
        _enable_egress_broker(portal)
    for user in ("admin", "bob", "mallory"):
        response = portal["client"].get("/api/connections/me", headers=portal["headers"][user])
        assert response.status_code == 200, response.text
        assert response.json()["egress_enabled"] is broker_on


def test_me_needs_a_signed_identity_and_takes_no_target(portal: dict[str, Any]) -> None:
    """The identity route is not an anonymous or target-selecting route."""
    client = portal["client"]
    assert client.get("/api/connections/me").status_code == 401
    assert client.get("/api/connections/me?agent_name=other", headers=portal["headers"]["alice"]).status_code == 400


@pytest.mark.parametrize("query", ["agent_name=other", "worker_key=other", "user_id=bob", "execution_scope=user"])
def test_target_overrides_rejected(portal: dict[str, Any], query: str) -> None:
    """The browser cannot choose a credential owner or scope."""
    response = portal["client"].get(f"/api/connections?{query}", headers=portal["headers"]["alice"])
    assert response.status_code == 400


def test_agent_and_provider_access_rechecked(portal: dict[str, Any]) -> None:
    """A signed identity alone grants no access to another agent's tools."""
    client = portal["client"]
    assert client.get("/api/connections", headers=portal["headers"]["mallory"]).status_code == 403
    assert (
        client.get("/api/connections/agents/personal/github/status", headers=portal["headers"]["alice"]).status_code
        == 404
    )


@pytest.mark.parametrize("action", ["connect", "disconnect"])
def test_mutations_require_same_origin_and_empty_body(portal: dict[str, Any], action: str) -> None:
    """Cross-site requests and hidden body selectors cannot mutate accounts."""
    url = f"/api/connections/agents/personal/google_drive/{action}"
    headers = portal["headers"]["alice"]
    client = portal["client"]
    assert client.post(url, headers={**headers, "Origin": "https://evil.example.org"}, json={}).status_code == 403
    assert (
        client.post(url, headers={key: value for key, value in headers.items() if key != "Origin"}, json={}).status_code
        == 403
    )
    assert client.post(url, headers=headers, json={"agent_name": "other"}).status_code == 422


@pytest.mark.parametrize("configured_public_url", [True, False])
@pytest.mark.parametrize("action", ["connect", "disconnect"])
def test_personal_mutations_reject_cleartext_public_origin(
    portal: dict[str, Any],
    configured_public_url: bool,
    action: str,
) -> None:
    """Same-origin alone must not authorize hosted account changes over HTTP."""
    env = dict(portal["paths"].process_env)
    if configured_public_url:
        env["MINDROOM_PUBLIC_URL"] = "http://portal.example.org"
    else:
        env.pop("MINDROOM_PUBLIC_URL")
    paths = replace(portal["paths"], process_env=env)
    main.initialize_api_app(main.app, paths)
    bind_test_embedded_runtime(main.app)
    publish_api_payload(main.app, portal["payload"])
    client = TestClient(main.app, base_url="http://portal.example.org")
    response = client.post(
        f"/api/connections/agents/personal/google_drive/{action}",
        headers={**portal["headers"]["alice"], "Origin": "http://portal.example.org"},
        json={},
    )
    assert response.status_code == 403


def test_private_conversation_link_requires_its_signed_requester(portal: dict[str, Any]) -> None:
    """A non-admin can redeem their own link, and other browsers cannot spend its token or state."""
    client, headers = portal["client"], portal["headers"]
    identity = ToolExecutionIdentity(
        channel="matrix",
        agent_name="personal",
        requester_id="@alice:example.org",
        room_id="!room:example.org",
        thread_id=None,
        resolved_thread_id=None,
        session_id=None,
    )
    target = resolve_worker_target("user_agent", "personal", execution_identity=identity)
    link = oauth_service.oauth_connect_url(portal["provider"], portal["paths"], worker_target=target)
    for user in ("bob", "admin"):
        assert client.get(link, headers=headers[user], follow_redirects=False).status_code == 403
    assert client.get(link, follow_redirects=False).status_code == 401
    response = client.get(link, headers=headers["alice"], follow_redirects=False)
    assert response.status_code == 307, response.text
    state = parse_qs(urlparse(response.headers["location"]).query)["state"][0]
    params = {"code": "test-code", "state": state}
    for user in ("bob", "admin"):
        response = client.get("/api/oauth/google_drive/callback", params=params, headers=headers[user])
        assert response.status_code == 403
    response = client.get("/api/oauth/google_drive/callback", params=params, headers=headers["alice"])
    assert response.status_code == 200, response.text
    status_url = "/api/connections/agents/personal/google_drive/status"
    assert client.get(status_url, headers=headers["alice"]).json()["connected"] is True
    assert client.get(status_url, headers=headers["bob"]).json()["connected"] is False
    assert client.get(link, headers=headers["alice"], follow_redirects=False).status_code == 400


def test_two_users_complete_and_disconnect_only_their_own_credentials(portal: dict[str, Any]) -> None:
    """Portal callbacks use the same private scope as tool execution."""
    client, headers = portal["client"], portal["headers"]
    status_url = "/api/connections/agents/personal/google_drive/status"
    for name in ("alice", "bob"):
        assert client.get(status_url, headers=headers[name]).json()["connected"] is False
    connect = client.post("/api/connections/agents/personal/google_drive/connect", headers=headers["alice"], json={})
    assert connect.status_code == 200
    state = parse_qs(urlparse(connect.json()["auth_url"]).query)["state"][0]
    wrong_user = client.get(
        "/api/oauth/google_drive/callback",
        params={"code": "test-code", "state": state},
        headers=headers["bob"],
        follow_redirects=False,
    )
    assert wrong_user.status_code in {400, 403}
    connect = client.post("/api/connections/agents/personal/google_drive/connect", headers=headers["alice"], json={})
    state = parse_qs(urlparse(connect.json()["auth_url"]).query)["state"][0]
    callback = client.get(
        "/api/oauth/google_drive/callback",
        params={"code": "test-code", "state": state},
        headers=headers["alice"],
        follow_redirects=False,
    )
    assert callback.status_code in {302, 303, 307}
    assert (
        client.get(
            "/api/oauth/google_drive/callback",
            params={"code": "test-code", "state": state},
            headers=headers["alice"],
            follow_redirects=False,
        ).status_code
        == 400
    )
    assert (
        _stored_oauth_credentials(
            portal["provider"],
            portal["paths"],
            requester_id="@alice:example.org",
            agent_name="personal",
        )
        is not None
    )
    assert (
        _stored_oauth_credentials(
            portal["provider"],
            portal["paths"],
            requester_id="@bob:example.org",
            agent_name="personal",
        )
        is None
    )
    assert client.get(status_url, headers=headers["alice"]).json()["connected"] is True
    assert client.get(status_url, headers=headers["bob"]).json()["connected"] is False
    assert (
        client.post(
            "/api/connections/agents/personal/google_drive/disconnect",
            headers=headers["bob"],
            json={},
        ).status_code
        == 200
    )
    assert client.get(status_url, headers=headers["alice"]).json()["connected"] is True
    assert (
        client.post(
            "/api/connections/agents/personal/google_drive/disconnect",
            headers=headers["alice"],
            json={},
        ).status_code
        == 200
    )
    assert client.get(status_url, headers=headers["alice"]).json()["connected"] is False


def test_provider_failure_does_not_block_catalog_or_leak_details(
    portal: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An unavailable backend affects only its status request."""
    monkeypatch.setattr(
        oauth,
        "connection_status",
        AsyncMock(side_effect=HTTPException(503, "internal-client-secret")),
    )
    response = portal["client"].get(
        "/api/connections/agents/personal/google_drive/status",
        headers=portal["headers"]["alice"],
    )
    assert response.status_code == 503
    assert "internal-client-secret" not in response.text
    assert "no-store" in response.headers["cache-control"]
    assert portal["client"].get("/api/connections", headers=portal["headers"]["alice"]).status_code == 200


def test_unavailable_optional_plugin_does_not_block_healthy_provider(portal: dict[str, Any]) -> None:
    """Mirror runtime degraded startup while retaining healthy account connections."""
    portal["payload"]["plugins"] = ["./plugins/missing"]
    portal["paths"].config_path.write_text(yaml.safe_dump(portal["payload"]))
    assert config_lifecycle.load_config_into_app(portal["paths"], main.app).loaded
    client = TestClient(main.app, base_url="https://portal.example.org", raise_server_exceptions=False)
    for url in ("/api/connections", "/api/connections/agents/personal/google_drive/status"):
        assert client.get(url, headers=portal["headers"]["alice"]).status_code == 200


def test_shared_service_account_is_not_a_personal_connection(portal: dict[str, Any]) -> None:
    """Global service configuration never appears as the user's account."""
    paths = replace(
        portal["paths"],
        process_env={**portal["paths"].process_env, "GOOGLE_SERVICE_ACCOUNT_FILE": "service-account.json"},
    )
    main.initialize_api_app(main.app, paths)
    bind_test_embedded_runtime(main.app)
    publish_api_payload(main.app, portal["payload"])
    response = portal["client"].get(
        "/api/connections/agents/personal/google_drive/status",
        headers=portal["headers"]["alice"],
    )
    assert response.status_code == 200
    assert response.json() == {
        "provider": "google_drive",
        "account_scope": "user_agent",
        "connected": False,
        "can_connect": False,
        "reset_required": False,
        "has_saved_grant": False,
        "issue": None,
        "issue_detail": None,
        "account_label": None,
        "service_account": True,
    }
    assert (
        portal["client"]
        .post("/api/connections/agents/personal/google_drive/connect", headers=portal["headers"]["alice"], json={})
        .status_code
        == 409
    )


def test_canonical_alias_uses_the_same_private_scope(portal: dict[str, Any]) -> None:
    """An alternate signed Matrix identity resolves to its configured canonical owner."""
    portal["payload"]["authorization"] = {"aliases": {"@alice:example.org": ["@bob:example.org"]}}
    publish_api_payload(main.app, portal["payload"])
    client, headers = portal["client"], portal["headers"]
    connect = client.post("/api/connections/agents/personal/google_drive/connect", headers=headers["bob"], json={})
    assert connect.status_code == 200
    state = parse_qs(urlparse(connect.json()["auth_url"]).query)["state"][0]
    assert (
        client.get(
            "/api/oauth/google_drive/callback",
            params={"code": "test-code", "state": state},
            headers=headers["bob"],
            follow_redirects=False,
        ).status_code
        == 307
    )
    assert (
        client.get("/api/connections/agents/personal/google_drive/status", headers=headers["alice"]).json()["connected"]
        is True
    )


def test_shared_agent_configuration_fails_closed(portal: dict[str, Any]) -> None:
    """Removing private ownership cannot silently turn the portal into shared credentials."""
    portal["payload"]["agents"]["personal"].pop("private")
    publish_api_payload(main.app, portal["payload"])
    assert portal["client"].get("/api/connections", headers=portal["headers"]["alice"]).status_code == 403


@pytest.fixture
def shared_portal(portal: dict[str, Any]) -> dict[str, Any]:
    """Add shared agents with distinct managers and an unrelated private agent."""
    portal["payload"]["agents"].update(
        {
            "research": {
                "display_name": "Research Team",
                "role": "Research assistant",
                "tools": ["google_drive"],
                "credential_managers": ["@alice:example.org", "@mallory:example.org"],
            },
            "support": {
                "display_name": "Support Team",
                "role": "Support assistant",
                "tools": ["google_drive"],
                "credential_managers": ["@bob:example.org"],
            },
            "other_private": {
                "display_name": "Other private agent",
                "role": "Private assistant",
                "tools": ["google_drive"],
                "private": {"per": "user_agent"},
                "credential_managers": ["@alice:example.org"],
            },
        },
    )
    publish_api_payload(main.app, portal["payload"])
    return portal


@pytest.mark.parametrize(
    ("user", "expected"),
    [
        ("alice", ["personal", "research"]),
        ("bob", ["personal", "support"]),
        ("mallory", ["research"]),
        # An administrator may use every agent, so every private agent is theirs to connect too.
        ("admin", ["personal", "research", "support", "other_private"]),
    ],
)
def test_catalog_lists_only_authorized_agents(shared_portal: dict[str, Any], user: str, expected: list[str]) -> None:
    """Managers can discover shared connections even without private-agent access."""
    response = shared_portal["client"].get("/api/connections", headers=shared_portal["headers"][user])
    assert response.status_code == 200, response.text
    agents = response.json()["agents"]
    assert [agent["agent_name"] for agent in agents] == expected
    private = {"personal", "other_private"}
    assert all(agent["is_shared"] == (agent["agent_name"] not in private) for agent in agents)
    # These shared agents have no per-user scope or MCP opt-in, so only the private agents reach the gateway.
    assert all(agent["mcp_available"] == (agent["agent_name"] in private) for agent in agents)


def test_catalog_lists_generated_personal_agent_as_personal(portal: dict[str, Any]) -> None:
    """An agent personal_agents generates for one person is personal, though it sets no `private`."""
    _append_personal_agent_roster_entry(portal["paths"], personal_agent_entry("@alice:example.org"))
    portal["payload"]["personal_agents"] = {
        "mind": {"agent": {"display_name": "{user_first_name}'s Mind", "role": "Assistant", "tools": ["google_drive"]}},
    }
    publish_api_payload(main.app, portal["payload"])
    response = portal["client"].get("/api/connections", headers=portal["headers"]["alice"])
    assert response.status_code == 200, response.text
    assert {agent["agent_name"]: agent["is_shared"] for agent in response.json()["agents"]} == {
        "personal": False,
        "mind_alice": False,
    }


def test_agent_user_sees_shared_connection_without_management(
    shared_portal: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Using a shared agent reveals the connected account without shared-account mutation authority."""
    shared_portal["payload"]["agents"]["research"]["access"] = {"users": ["@bob:example.org"]}
    publish_api_payload(main.app, shared_portal["payload"])
    client, headers = shared_portal["client"], shared_portal["headers"]
    response = client.get("/api/connections", headers=headers["bob"])
    research = next(agent for agent in response.json()["agents"] if agent["agent_name"] == "research")
    assert research["can_use"] is True
    assert research["mcp_available"] is False
    assert research["services"][0]["can_manage"] is False
    base = "/api/connections/agents/research/google_drive"
    connect = client.post(f"{base}/connect", headers=headers["alice"], json={})
    state = parse_qs(urlparse(connect.json()["auth_url"]).query)["state"][0]
    assert (
        client.get(
            "/api/oauth/google_drive/callback",
            params={"code": "test-code", "state": state},
            headers=headers["alice"],
            follow_redirects=False,
        ).status_code
        == 307
    )
    status = client.get(f"{base}/status", headers=headers["bob"])
    assert status.status_code == 200, status.text
    assert status.json()["connected"] is True
    assert status.json()["account_label"] == "alice@example.com"
    assert status.json()["can_connect"] is False
    assert status.json()["service_account"] is False
    for action in ("connect", "disconnect"):
        assert client.post(f"{base}/{action}", headers=headers["bob"], json={}).status_code == 403
        assert (
            client.post(f"/api/oauth/google_drive/{action}?agent_name=research", headers=headers["bob"]).status_code
            == 403
        )
    assert client.get(f"{base}/status", headers=headers["alice"]).json()["connected"] is True

    monkeypatch.setattr(oauth, "refresh_oauth_credentials", AsyncMock(side_effect=OAuthProviderError("provider error")))
    viewer = client.get(f"{base}/status", headers=headers["bob"]).json()
    assert viewer["connected"] is False
    assert viewer["issue"] is None
    assert viewer["issue_detail"] is None
    assert viewer["account_label"] is None
    assert viewer["has_saved_grant"] is False
    manager = client.get(f"{base}/status", headers=headers["alice"]).json()
    assert manager["connected"] is False
    assert manager["issue"] == "temporarily_unavailable"
    assert manager["issue_detail"]
    assert manager["account_label"] == "alice@example.com"
    assert manager["has_saved_grant"] is True


@pytest.mark.parametrize("requester_provider", [False, True])
def test_agent_user_can_manage_only_their_personal_connection(
    shared_portal: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    requester_provider: bool,
) -> None:
    """A shared agent's user credentials remain owned by each authorized requester."""
    agent = shared_portal["payload"]["agents"]["research"]
    agent["access"] = {"users": ["@alice:example.org", "@bob:example.org"]}
    agent["worker_scope"] = "shared" if requester_provider else "user_agent"
    provider = _fake_provider(
        provider_id="google_drive",
        credential_service="google_drive_oauth",
        requester_scoped_credentials=requester_provider,
    )
    monkeypatch.setattr(oauth_registry, "_builtin_oauth_providers", lambda: (provider,))
    publish_api_payload(main.app, shared_portal["payload"])
    client, headers = shared_portal["client"], shared_portal["headers"]
    base = "/api/connections/agents/research/google_drive"
    response = client.get("/api/connections", headers=headers["bob"])
    research = next(agent for agent in response.json()["agents"] if agent["agent_name"] == "research")
    assert research["services"][0]["can_manage"] is True
    connect = client.post(f"{base}/connect", headers=headers["bob"], json={})
    assert connect.status_code == 200, connect.text
    state = parse_qs(urlparse(connect.json()["auth_url"]).query)["state"][0]
    assert (
        client.get(
            "/api/oauth/google_drive/callback",
            params={"code": "test-code", "state": state},
            headers=headers["bob"],
            follow_redirects=False,
        ).status_code
        == 307
    )
    assert client.get(f"{base}/status", headers=headers["bob"]).json()["connected"] is True
    assert client.get(f"{base}/status", headers=headers["alice"]).json()["connected"] is False
    assert client.post(f"{base}/disconnect", headers=headers["alice"], json={}).status_code == 200
    assert client.get(f"{base}/status", headers=headers["bob"]).json()["connected"] is True
    assert client.post(f"{base}/disconnect", headers=headers["bob"], json={}).status_code == 200

    connect = client.post(f"{base}/connect", headers=headers["bob"], json={})
    state = parse_qs(urlparse(connect.json()["auth_url"]).query)["state"][0]
    agent["access"]["users"] = ["@alice:example.org"]
    publish_api_payload(main.app, shared_portal["payload"])
    callback = client.get(
        "/api/oauth/google_drive/callback",
        params={"code": "test-code", "state": state},
        headers=headers["bob"],
        follow_redirects=False,
    )
    assert callback.status_code == 403
    agent["access"]["users"].append("@bob:example.org")
    publish_api_payload(main.app, shared_portal["payload"])
    assert client.get(f"{base}/status", headers=headers["bob"]).json()["connected"] is False


@pytest.mark.parametrize(
    ("user", "agent"),
    [
        ("bob", "research"),
        ("bob", "other_private"),
        ("bob", "missing"),
        ("alice", "other_private"),
    ],
)
@pytest.mark.parametrize("action", ["status", "connect", "disconnect"])
def test_unlisted_agent_actions_are_denied(
    shared_portal: dict[str, Any],
    user: str,
    agent: str,
    action: str,
) -> None:
    """Direct URLs cannot bypass catalog authorization or reach a private agent the user may not use."""
    response = shared_portal["client"].request(
        "GET" if action == "status" else "POST",
        f"/api/connections/agents/{agent}/google_drive/{action}",
        headers=shared_portal["headers"][user],
        **({} if action == "status" else {"json": {}}),
    )
    assert response.status_code == 404


@pytest.mark.parametrize(("worker_scope", "shared_across_agents"), [(None, True), ("shared", False)])
def test_shared_connection_lifecycle_and_revoked_manager(
    shared_portal: dict[str, Any],
    worker_scope: str | None,
    shared_across_agents: bool,
) -> None:
    """Connections follow configured ownership, isolate private stores, and enforce revocation."""
    if worker_scope is not None:
        for agent_name in ("research", "support"):
            shared_portal["payload"]["agents"][agent_name]["worker_scope"] = worker_scope
        publish_api_payload(main.app, shared_portal["payload"])
    client, headers = shared_portal["client"], shared_portal["headers"]
    base = "/api/connections/agents/research/google_drive"
    connect = client.post(f"{base}/connect", headers=headers["alice"], json={})
    assert connect.status_code == 200, connect.text
    state = parse_qs(urlparse(connect.json()["auth_url"]).query)["state"][0]
    callback = client.get(
        "/api/oauth/google_drive/callback",
        params={"code": "test-code", "state": state},
        headers=headers["alice"],
        follow_redirects=False,
    )
    assert callback.status_code == 307, callback.text
    assert client.get(f"{base}/status", headers=headers["mallory"]).json()["connected"] is True
    assert (
        client.get("/api/connections/agents/support/google_drive/status", headers=headers["bob"]).json()["connected"]
        is shared_across_agents
    )
    assert (
        client.get(
            "/api/connections/agents/personal/google_drive/status",
            headers=headers["alice"],
        ).json()["connected"]
        is False
    )
    shared_portal["payload"]["agents"]["research"]["credential_managers"] = ["@mallory:example.org"]
    publish_api_payload(main.app, shared_portal["payload"])
    for action in ("status", "connect", "disconnect"):
        response = client.request(
            "GET" if action == "status" else "POST",
            f"{base}/{action}",
            headers=headers["alice"],
            **({} if action == "status" else {"json": {}}),
        )
        assert response.status_code == 404
    assert client.post(f"{base}/disconnect", headers=headers["mallory"], json={}).status_code == 200
    assert client.get(f"{base}/status", headers=headers["mallory"]).json()["connected"] is False
    assert (
        client.get("/api/connections/agents/support/google_drive/status", headers=headers["bob"]).json()["connected"]
        is False
    )


def test_shared_manager_alias_is_canonicalized(shared_portal: dict[str, Any]) -> None:
    """Catalog and actions use the same canonical identity as credential authorization."""
    shared_portal["payload"]["authorization"] = {"aliases": {"@alice:example.org": ["@bob:example.org"]}}
    publish_api_payload(main.app, shared_portal["payload"])
    response = shared_portal["client"].get("/api/connections", headers=shared_portal["headers"]["bob"])
    assert [agent["agent_name"] for agent in response.json()["agents"]] == ["personal", "research"]
    assert (
        shared_portal["client"]
        .get(
            "/api/connections/agents/research/google_drive/status",
            headers=shared_portal["headers"]["bob"],
        )
        .status_code
        == 200
    )


@pytest.mark.parametrize("action", ["status", "connect", "disconnect"])
def test_provider_must_belong_to_selected_agent(shared_portal: dict[str, Any], action: str) -> None:
    """A provider available to the personal agent cannot be used for an unrelated shared agent."""
    shared_portal["payload"]["agents"]["research"]["tools"] = ["calculator"]
    publish_api_payload(main.app, shared_portal["payload"])
    response = shared_portal["client"].request(
        "GET" if action == "status" else "POST",
        f"/api/connections/agents/research/google_drive/{action}",
        headers=shared_portal["headers"]["alice"],
        **({} if action == "status" else {"json": {}}),
    )
    assert response.status_code == 404


def test_shared_agent_requester_scoped_provider_stays_personal(
    shared_portal: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Requester-only providers never expose a manager's credentials to other managers."""
    provider = _fake_provider(
        provider_id="google_drive",
        credential_service="google_drive_oauth",
        requester_scoped_credentials=True,
    )
    monkeypatch.setattr(oauth_registry, "_builtin_oauth_providers", lambda: (provider,))
    client, headers = shared_portal["client"], shared_portal["headers"]
    base = "/api/connections/agents/research/google_drive"
    connect = client.post(f"{base}/connect", headers=headers["alice"], json={})
    assert connect.status_code == 200, connect.text
    state = parse_qs(urlparse(connect.json()["auth_url"]).query)["state"][0]
    callback = client.get(
        "/api/oauth/google_drive/callback",
        params={"code": "test-code", "state": state},
        headers=headers["alice"],
        follow_redirects=False,
    )
    assert callback.status_code == 307, callback.text
    assert client.get(f"{base}/status", headers=headers["alice"]).json()["connected"] is True
    assert client.get(f"{base}/status", headers=headers["mallory"]).json()["connected"] is False
    assert client.post(f"{base}/disconnect", headers=headers["mallory"], json={}).status_code == 200
    assert client.get(f"{base}/status", headers=headers["alice"]).json()["connected"] is True


@pytest.mark.parametrize("invalid_target", ["missing", "shared"])
@pytest.mark.parametrize("user", ["alice", "admin"])
def test_invalid_personal_target_disables_shared_connections(
    shared_portal: dict[str, Any],
    invalid_target: str,
    user: str,
) -> None:
    """A malformed portal configuration cannot become a shared credential portal."""
    if invalid_target == "missing":
        del shared_portal["payload"]["agents"]["personal"]
    else:
        shared_portal["payload"]["agents"]["personal"].pop("private")
        shared_portal["payload"]["agents"]["personal"]["credential_managers"] = ["@alice:example.org"]
    publish_api_payload(main.app, shared_portal["payload"])
    client, headers = shared_portal["client"], shared_portal["headers"][user]
    assert client.get("/api/connections", headers=headers).status_code == 403
    for action in ("status", "connect", "disconnect"):
        response = client.request(
            "GET" if action == "status" else "POST",
            f"/api/connections/agents/research/google_drive/{action}",
            headers=headers,
            **({} if action == "status" else {"json": {}}),
        )
        assert response.status_code == 403


@pytest.mark.parametrize(
    ("requester_scoped", "worker_scope", "expected_shared"),
    [
        (False, None, True),
        (False, "shared", True),
        (False, "user", False),
        (False, "user_agent", False),
        (True, None, False),
        (True, "shared", False),
        (True, "user", False),
        (True, "user_agent", False),
    ],
)
def test_catalog_reports_connection_sharing_by_provider_and_scope(
    shared_portal: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    requester_scoped: bool,
    worker_scope: str | None,
    expected_shared: bool,
) -> None:
    """Disconnect impact follows credential ownership rather than agent privacy."""
    shared_portal["payload"]["agents"]["research"]["worker_scope"] = worker_scope
    publish_api_payload(main.app, shared_portal["payload"])
    provider = _fake_provider(
        provider_id="google_drive",
        credential_service="google_drive_oauth",
        requester_scoped_credentials=requester_scoped,
    )
    monkeypatch.setattr(oauth_registry, "_builtin_oauth_providers", lambda: (provider,))
    response = shared_portal["client"].get("/api/connections", headers=shared_portal["headers"]["alice"])
    assert response.status_code == 200, response.text
    personal, research = response.json()["agents"]
    assert personal["services"][0]["is_shared"] is False
    assert research["is_shared"] is True
    assert research["services"][0]["is_shared"] is expected_shared
    assert personal["services"][0]["account_scope"] == ("user" if requester_scoped else "user_agent")
    expected_scope = "user" if requester_scoped else worker_scope or "unscoped"
    assert research["services"][0]["account_scope"] == expected_scope
    status = shared_portal["client"].get(
        "/api/connections/agents/research/google_drive/status",
        headers=shared_portal["headers"]["alice"],
    )
    assert status.status_code == 200, status.text
    assert status.json()["account_scope"] == expected_scope


def _connect_account(portal: dict[str, Any], user: str, agent: str) -> None:
    """Complete the OAuth flow for one user on one agent, as the browser popup does."""
    client, headers = portal["client"], portal["headers"]
    connect = client.post(f"/api/connections/agents/{agent}/google_drive/connect", headers=headers[user], json={})
    assert connect.status_code == 200, connect.text
    state = parse_qs(urlparse(connect.json()["auth_url"]).query)["state"][0]
    callback = client.get(
        "/api/oauth/google_drive/callback",
        params={"code": "test-code", "state": state},
        headers=headers[user],
        follow_redirects=False,
    )
    assert callback.status_code in {302, 303, 307}, callback.text


def _agent_state(portal: dict[str, Any], user: str, agent: str) -> dict[str, Any]:
    response = portal["client"].get(f"/api/connections/agents/{agent}/state", headers=portal["headers"][user])
    assert response.status_code == 200, response.text
    assert "no-store" in response.headers["cache-control"]
    return response.json()


def _connected(portal: dict[str, Any], user: str, agent: str, provider: str = "google_drive") -> bool:
    return _agent_state(portal, user, agent)["connected"][provider]


def _sqlite_stores(portal: dict[str, Any]) -> list[Path]:
    """Return the credential stores under the storage root, leaving out the runtime's own control state."""
    storage_root = portal["paths"].storage_root
    return sorted(
        path for path in storage_root.rglob("*.sqlite3") if not path.is_relative_to(storage_root / "control_state")
    )


def test_catalog_reads_no_connection_state(portal: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    """The catalog lists agents, services and tools without opening any credential store or Agent Keys state."""
    _enable_egress_broker(portal)
    _connect_account(portal, "alice", "personal")
    store_read = Mock(side_effect=AssertionError("The catalog must not open a credential store"))
    monkeypatch.setattr(credential_lifecycle, "oauth_credential_reader", store_read)
    monkeypatch.setattr(credential_lifecycle, "oauth_credential_transaction", store_read)
    egress_read = AsyncMock(side_effect=AssertionError("The catalog must not read Agent Keys rows"))
    monkeypatch.setattr(connections, "egress_services_for_agent", egress_read)

    response = portal["client"].get("/api/connections", headers=portal["headers"]["alice"])

    assert response.status_code == 200, response.text
    agent = response.json()["agents"][0]
    assert [service["provider"] for service in agent["services"]] == ["google_drive"]
    assert "connected" not in agent["services"][0]
    assert "egress_services" not in agent
    store_read.assert_not_called()
    egress_read.assert_not_called()


def test_state_says_whether_each_service_is_connected_for_the_viewer(portal: dict[str, Any]) -> None:
    """An agent's state carries the connected flag the expanded row would show, without refreshing any token."""
    refresh = AsyncMock(side_effect=AssertionError("The state must not refresh tokens"))
    with patch.object(oauth, "refresh_oauth_credentials", refresh):
        assert _agent_state(portal, "alice", "personal") == {
            "connected": {"google_drive": False},
            "egress_services": None,
        }
    _connect_account(portal, "alice", "personal")
    with patch.object(oauth, "refresh_oauth_credentials", refresh):
        assert _connected(portal, "alice", "personal") is True
        # A private agent's account belongs to the user who connected it.
        assert _connected(portal, "bob", "personal") is False
    refresh.assert_not_called()
    status = portal["client"].get(
        "/api/connections/agents/personal/google_drive/status",
        headers=portal["headers"]["alice"],
    )
    assert status.json()["connected"] is True


def test_state_never_bootstraps_an_oauth_client_to_read_connected_state(
    portal: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reading connected state is a local read: a provider with no stored client reads as not connected, offline."""
    bootstrapped: list[str] = []

    async def failing_bootstrapper(provider: OAuthProvider, _runtime_paths: RuntimePaths) -> OAuthRuntimeEndpoints:
        bootstrapped.append(provider.id)
        msg = "bootstrap unavailable"
        raise OAuthProviderError(msg)

    provider = replace(portal["provider"], runtime_bootstrapper=failing_bootstrapper)
    monkeypatch.setattr(oauth_registry, "_builtin_oauth_providers", lambda: (provider,))
    get_runtime_credentials_manager(portal["paths"]).delete_credentials("test_drive_oauth_client")

    for user in ("alice", "bob"):
        assert _connected(portal, user, "personal") is False

    assert bootstrapped == []


@pytest.mark.parametrize(
    ("client_registration", "registration_status", "expected_detail"),
    [
        pytest.param(
            "auto",
            403,
            "The authorization server refused automatic OAuth client registration. "
            "An administrator can configure a custom OAuth client in the MindRoom dashboard.",
            id="refused",
        ),
        pytest.param("auto", 408, "Could not start account connection", id="request-timeout"),
        pytest.param("auto", 429, "Could not start account connection", id="rate-limited"),
        pytest.param("auto", 502, "Could not start account connection", id="server-error"),
        pytest.param("auto", "network", "Could not start account connection", id="network-error"),
        pytest.param("auto", 201, None, id="registered"),
        pytest.param(
            "auto",
            None,
            "This service needs its OAuth client saved in the MindRoom dashboard before it can connect.",
            id="no-registration",
        ),
        *[
            pytest.param(
                mode,
                None,
                "Automatic OAuth client setup is unavailable. "
                "An administrator can configure a custom OAuth client in the MindRoom dashboard.",
                id=f"unsupported-{mode}",
            )
            for mode in ("dcr", "cimd")
        ],
    ],
)
def test_mcp_oauth_status_defers_registration_to_connect(
    portal: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    client_registration: Literal["auto", "dcr", "cimd"],
    registration_status: int | Literal["network"] | None,
    expected_detail: str | None,
) -> None:
    """Only Connect discovers setup options, then registers a client or explains why setup is needed."""
    origin = "https://portal.example.dev"
    issuer = f"https://auth-{client_registration}-{registration_status or 'manual'}.example.test"
    metadata_url = f"{issuer}/.well-known/oauth-authorization-server"
    registration_url = f"{issuer}/register"
    redirect_uri = f"{origin}/api/oauth/mcp_wiki/callback"
    paths = replace(portal["paths"], process_env={**portal["paths"].process_env, "MINDROOM_PUBLIC_URL": origin})
    main.initialize_api_app(main.app, paths)
    bind_test_embedded_runtime(main.app)
    portal["payload"]["mcp_servers"] = {
        "wiki": {
            "transport": "streamable-http",
            "url": "https://mcp.example.test/mcp",
            "auth": {
                "type": "oauth",
                "discovery": "auto",
                "authorization_server": issuer,
                "dynamic_client_registration": True,
                "client_registration": client_registration,
            },
        },
    }
    portal["payload"]["agents"]["personal"]["tools"].append("mcp_wiki")
    publish_api_payload(main.app, portal["payload"])
    requests: list[tuple[str, str]] = []

    def provider_response(request: httpx.Request) -> httpx.Response:
        operation = (request.method, str(request.url))
        requests.append(operation)
        if operation == ("GET", metadata_url):
            metadata = {"authorization_endpoint": f"{issuer}/authorize", "token_endpoint": f"{issuer}/token"}
            if registration_status is not None:
                metadata["registration_endpoint"] = registration_url
            return httpx.Response(200, json=metadata)
        assert operation == ("POST", registration_url)
        assert registration_status is not None
        if registration_status == "network":
            msg = "Private network error"
            raise httpx.ConnectError(msg, request=request)
        return httpx.Response(
            registration_status,
            json=(
                {"client_id": "registered-client", "redirect_uris": [redirect_uri]}
                if registration_status == 201
                else {"error_description": "Private provider detail"}
            ),
        )

    monkeypatch.setattr(
        oauth_discovery,
        "_http_client",
        lambda *_args: httpx.AsyncClient(transport=httpx.MockTransport(provider_response)),
    )
    client = TestClient(main.app, base_url=origin)
    headers = {**portal["headers"]["alice"], "Origin": origin}
    path = "/api/connections/agents/personal/mcp_wiki"
    status = client.get(f"{path}/status", headers=headers)
    assert status.status_code == 200, status.text
    assert status.json()["connected"] is False
    assert status.json()["can_connect"] is True
    dashboard = client.get("/api/oauth/mcp_wiki/status", headers=portal["headers"]["admin"])
    assert dashboard.status_code == 200, dashboard.text
    assert dashboard.json()["has_client_config"] is False
    assert dashboard.json()["can_provision_client"] is True
    assert dashboard.json()["client_config_secret_required"] is False
    assert not requests

    connect = client.post(f"{path}/connect", headers=headers, json={})
    assert requests == [("GET", metadata_url)] + ([("POST", registration_url)] if registration_status else [])
    if expected_detail is not None:
        assert connect.status_code == 503
        assert connect.json()["detail"] == expected_detail
        assert "no-store" in connect.headers["cache-control"]
    else:
        assert connect.status_code == 200, connect.text
        query = parse_qs(urlparse(connect.json()["auth_url"]).query)
        assert query["client_id"] == ["registered-client"]
        assert query["redirect_uri"] == [redirect_uri]


def test_state_shows_a_shared_account_as_connected_to_managers_and_to_users(shared_portal: dict[str, Any]) -> None:
    """Everyone who uses a shared agent sees its connection, whether or not they may change it."""
    shared_portal["payload"]["agents"]["research"]["access"] = {"users": ["@bob:example.org"]}
    publish_api_payload(main.app, shared_portal["payload"])
    for user in ("alice", "bob"):
        assert _connected(shared_portal, user, "research") is False
    _connect_account(shared_portal, "alice", "research")
    # Bob cannot change the account (the catalog says so), but he sees it connected.
    assert _connected(shared_portal, "alice", "research") is True
    assert _connected(shared_portal, "bob", "research") is True
    # Another shared agent has its own connection.
    assert _connected(shared_portal, "alice", "personal") is False


def test_state_survives_a_service_whose_state_cannot_be_read(
    portal: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One unreadable connection shows as not connected and fails neither the agent's other services nor its state."""
    portal["payload"]["mcp_servers"] = {
        "wiki": {
            "transport": "streamable-http",
            "url": "https://mcp.example.test/mcp",
            "auth": {
                "type": "oauth",
                "discovery": "manual",
                "authorization_url": "https://auth.example.test/authorize",
                "token_url": "https://auth.example.test/token",
            },
        },
    }
    portal["payload"]["agents"]["personal"]["tools"].append("mcp_wiki")
    publish_api_payload(main.app, portal["payload"])
    _connect_account(portal, "alice", "personal")
    _fail_connection_status(
        monkeypatch,
        HTTPException(503, "internal-client-secret"),
        lambda provider_id: provider_id != "google_drive",
    )
    response = portal["client"].get("/api/connections/agents/personal/state", headers=portal["headers"]["alice"])
    assert response.status_code == 200, response.text
    connected = response.json()["connected"]
    assert connected.pop("google_drive") is True
    assert list(connected.values()) == [False]
    assert "internal-client-secret" not in response.text


@pytest.mark.parametrize(("user", "agent"), [("bob", "research"), ("bob", "missing"), ("alice", "other_private")])
def test_state_of_an_unlisted_agent_is_denied(shared_portal: dict[str, Any], user: str, agent: str) -> None:
    """The state route lists only agents the catalog lists to the same user."""
    response = shared_portal["client"].get(
        f"/api/connections/agents/{agent}/state",
        headers=shared_portal["headers"][user],
    )
    assert response.status_code == 404


def test_reading_state_creates_no_credential_store(shared_portal: dict[str, Any]) -> None:
    """Listing a connection that was never made leaves no store behind, and a made one still reads as connected."""
    for user in ("alice", "bob", "admin"):
        for agent in ("personal", "research", "support", "other_private"):
            response = shared_portal["client"].get(
                f"/api/connections/agents/{agent}/state",
                headers=shared_portal["headers"][user],
            )
            assert response.status_code in {200, 404}, response.text
    assert _sqlite_stores(shared_portal) == []

    _connect_account(shared_portal, "alice", "research")
    stores = _sqlite_stores(shared_portal)
    assert len(stores) == 1
    assert _connected(shared_portal, "alice", "research") is True
    assert _connected(shared_portal, "alice", "personal") is False
    assert _sqlite_stores(shared_portal) == stores


def test_status_still_creates_the_store_it_reads(portal: dict[str, Any]) -> None:
    """A card's own status read keeps preparing the scope's store, as connect and refresh expect."""
    response = portal["client"].get(
        "/api/connections/agents/personal/google_drive/status",
        headers=portal["headers"]["alice"],
    )
    assert response.status_code == 200, response.text
    assert response.json()["connected"] is False
    assert len(_sqlite_stores(portal)) == 1


def _catalog_managers(portal: dict[str, Any], user: str) -> dict[str, list[str]]:
    response = portal["client"].get("/api/connections", headers=portal["headers"][user])
    assert response.status_code == 200, response.text
    return {agent["agent_name"]: agent["managers"] for agent in response.json()["agents"]}


def test_catalog_names_the_credential_managers_of_shared_agents(shared_portal: dict[str, Any]) -> None:
    """Shared and unscoped agents list their credential managers, as the egress listing does; private ones list none."""
    shared_portal["payload"]["agents"]["support"]["worker_scope"] = "user"
    # The Agent Keys section names them for every shared agent while the broker is on.
    _enable_egress_broker(shared_portal)
    agents = {
        agent["agent_name"]: agent["managers"]
        for agent in shared_portal["client"]
        .get("/api/connections", headers=shared_portal["headers"]["admin"])
        .json()["agents"]
    }
    assert agents == {
        "personal": [],
        "research": ["@alice:example.org", "@mallory:example.org"],
        # A shared agent that runs per user keeps its keys per requester, so nobody manages them together.
        "support": [],
        "other_private": [],
    }


def test_catalog_names_credential_managers_only_to_users_they_matter_to_while_the_broker_is_off(
    shared_portal: dict[str, Any],
) -> None:
    """Without Agent Keys, managers are named only to a user with a connection on the agent that only they can change."""
    research_managers = ["@alice:example.org", "@mallory:example.org"]
    shared_portal["payload"]["agents"]["research"]["access"] = {"users": ["@bob:example.org"]}
    publish_api_payload(main.app, shared_portal["payload"])
    # Bob uses Research and cannot change its shared Drive connection; Alice manages it herself.
    assert _catalog_managers(shared_portal, "bob")["research"] == research_managers
    assert _catalog_managers(shared_portal, "alice")["research"] == []

    shared_portal["payload"]["agents"]["research"]["tools"] = ["calculator"]
    publish_api_payload(main.app, shared_portal["payload"])
    assert _catalog_managers(shared_portal, "bob")["research"] == []

    _enable_egress_broker(shared_portal)
    assert _catalog_managers(shared_portal, "bob")["research"] == research_managers
    assert _catalog_managers(shared_portal, "alice")["research"] == research_managers


_GOOGLE_GROUP = OAuthConsentGroup("google", "Google")


def _google_member(provider_id: str, display_name: str, scope: str, **kwargs: Any) -> OAuthProvider:  # noqa: ANN401
    """Build a Google consent group member on the group's endpoints and shared OAuth client."""
    provider = _fake_provider(
        provider_id=provider_id,
        credential_service=f"{provider_id}_oauth",
        display_name=display_name,
        scopes=(scope,),
        consent_group=_GOOGLE_GROUP,
        client_config_services=(f"{provider_id}_oauth_client",),
        shared_client_config_services=("test_drive_oauth_client",),
        **kwargs,
    )
    return replace(
        provider,
        authorization_url="https://auth.example.test/google/authorize",
        token_url="https://auth.example.test/google/token",  # noqa: S106
    )


def _use_providers(portal: dict[str, Any], monkeypatch: pytest.MonkeyPatch, *providers: OAuthProvider) -> None:
    monkeypatch.setattr(oauth_registry, "_builtin_oauth_providers", lambda: providers)
    publish_api_payload(main.app, portal["payload"])


def _drive(**kwargs: Any) -> OAuthProvider:  # noqa: ANN401
    return _google_member("google_drive", "Test Drive", "drive.scope", **kwargs)


def _sheets(**kwargs: Any) -> OAuthProvider:  # noqa: ANN401
    return _google_member("google_sheets", "Test Sheets", "sheets.scope", **kwargs)


@pytest.fixture
def google_group_portal(portal: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Give the private agent Drive and Sheets, two Google consent group members that share one OAuth client."""
    portal["payload"]["agents"]["personal"]["tools"] = ["google_drive", "google_sheets"]
    _use_providers(portal, monkeypatch, _drive(), _sheets())
    return portal


def _group_connect(
    portal: dict[str, Any],
    user: str,
    *,
    agent: str = "personal",
    group: str = "google",
    expected_providers: list[str] | None = None,
) -> httpx.Response:
    return portal["client"].post(
        f"/api/connections/agents/{agent}/consent-groups/{group}/connect",
        headers=portal["headers"][user],
        json={}
        if expected_providers is None
        else {
            "expected_providers": expected_providers,
            "expected_account_scopes": dict.fromkeys(expected_providers, "user_agent"),
        },
    )


def _prepare_group(portal: dict[str, Any], user: str = "alice") -> httpx.Response:
    return portal["client"].post(
        "/api/connections/agents/personal/consent-groups/google/prepare",
        headers=portal["headers"][user],
        json={},
    )


def _auth_query(response: httpx.Response) -> dict[str, list[str]]:
    assert response.status_code == 200, response.text
    return parse_qs(urlparse(response.json()["auth_url"]).query)


def _requested_scopes(response: httpx.Response) -> set[str]:
    return set(_auth_query(response)["scope"][0].split())


def _oauth_callback(portal: dict[str, Any], user: str, state: str, provider: str = "google_drive") -> httpx.Response:
    return portal["client"].get(
        f"/api/oauth/{provider}/callback",
        params={"code": "test-code", "state": state},
        headers=portal["headers"][user],
        follow_redirects=False,
    )


def _finish_group_connect(portal: dict[str, Any], user: str, *, agent: str = "personal") -> tuple[httpx.Response, str]:
    """Start a group connect and complete its sign-in, as the popup does."""
    response = _group_connect(portal, user, agent=agent)
    state = _auth_query(response)["state"][0]
    flow_id = response.json()["flow_id"]
    assert isinstance(flow_id, str)
    assert flow_id
    assert flow_id != state
    return _oauth_callback(portal, user, state, response.json()["provider"]), flow_id


def _connect_one(portal: dict[str, Any], user: str, provider: str) -> None:
    """Connect one member with its own Connect button."""
    response = portal["client"].post(
        f"/api/connections/agents/personal/{provider}/connect",
        headers=portal["headers"][user],
        json={},
    )
    assert _oauth_callback(portal, user, _auth_query(response)["state"][0], provider).status_code == 307


def test_catalog_reports_each_service_consent_group(google_group_portal: dict[str, Any]) -> None:
    """The portal learns which services one sign-in can connect together."""
    response = google_group_portal["client"].get("/api/connections", headers=google_group_portal["headers"]["alice"])
    assert response.status_code == 200, response.text
    services = response.json()["agents"][0]["services"]
    assert {service["provider"]: service["consent_group"] for service in services} == {
        "google_drive": {"key": "google", "display_name": "Google"},
        "google_sheets": {"key": "google", "display_name": "Google"},
    }


def test_group_connect_asks_for_every_member_scope_in_one_sign_in(google_group_portal: dict[str, Any]) -> None:
    """The first service leads one authorization request for the union of the members' scopes."""
    response = _group_connect(google_group_portal, "alice")
    query = _auth_query(response)
    assert response.json()["provider"] == "google_drive"
    assert response.json()["auth_url"].startswith("https://auth.example.test/google/authorize?")
    assert query["scope"] == ["drive.scope sheets.scope"]
    assert query["redirect_uri"] == ["https://portal.example.org/api/oauth/google_drive/callback"]
    assert "no-store" in response.headers["cache-control"]


def test_group_connect_bootstraps_a_paired_google_client_before_any_live_status(
    google_group_portal: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Listing stays offline, but a group Connect may fetch and save the client needed for consent."""
    portal = google_group_portal
    origin = "http://localhost:8765"
    portal["client"] = TestClient(main.app, base_url=origin)
    portal["headers"]["alice"]["Origin"] = origin
    paths = replace(
        portal["paths"],
        process_env={
            **portal["paths"].process_env,
            "MINDROOM_PUBLIC_URL": origin,
            "MINDROOM_PROVISIONING_URL": "https://provisioning.example",
            "MINDROOM_LOCAL_CLIENT_ID": "test-local-client",
            "MINDROOM_LOCAL_CLIENT_SECRET": "test-local-secret",
        },
    )
    main.initialize_api_app(main.app, paths)
    bind_test_embedded_runtime(main.app)
    drive, sheets = (google_oauth_provider(name) for name in ("google_drive", "google_sheets"))
    _use_providers(portal, monkeypatch, drive, sheets)
    metadata = {"client_id": "paired-google-client", "client_secret": "paired-google-secret"}
    fetch_client = AsyncMock(return_value=metadata)
    monkeypatch.setattr("mindroom.oauth.google._fetch_paired_desktop_client", fetch_client)

    state = _agent_state(portal, "alice", "personal")
    assert state["connected"] == {drive.id: False, sheets.id: False}
    assert "consent_groups" not in state
    assert drive.client_config(paths) is None
    fetch_client.assert_not_awaited()
    prepared = _prepare_group(portal)
    assert prepared.status_code == 200, prepared.text
    assert prepared.json() == {"providers": {drive.id: "user_agent", sheets.id: "user_agent"}}

    query = _auth_query(_group_connect(portal, "alice"))
    assert query["client_id"] == ["paired-google-client"]
    assert set(query["scope"][0].split()) == set(drive.required_scopes) | set(sheets.required_scopes)
    assert sheets.client_config(paths) is not None
    fetch_client.assert_awaited_once()


def test_group_connect_requires_same_origin_and_rejects_unexpected_fields(google_group_portal: dict[str, Any]) -> None:
    """Cross-site requests and hidden body selectors cannot start a group connect."""
    client, headers = google_group_portal["client"], google_group_portal["headers"]["alice"]
    url = "/api/connections/agents/personal/consent-groups/google/connect"
    assert client.post(url, headers={**headers, "Origin": "https://evil.example.org"}, json={}).status_code == 403
    no_origin = {key: value for key, value in headers.items() if key != "Origin"}
    assert client.post(url, headers=no_origin, json={}).status_code == 403
    assert client.post(url, headers=headers, json={"provider": "google_sheets"}).status_code == 422
    prepare = url.removesuffix("connect") + "prepare"
    assert client.post(prepare, headers={**headers, "Origin": "https://evil.example.org"}, json={}).status_code == 403
    assert client.post(prepare, headers=no_origin, json={}).status_code == 403


def test_group_connect_checks_expected_providers_before_start(
    google_group_portal: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Matching sets can sign in; an extra eligible member must not be added silently."""
    start_group = AsyncMock(wraps=oauth.start_group_connect)
    monkeypatch.setattr(oauth, "start_group_connect", start_group)
    response = _group_connect(google_group_portal, "alice", expected_providers=["google_drive"])
    assert response.status_code == 409, response.text
    assert "Connect each service individually" in response.json()["detail"]
    start_group.assert_not_awaited()

    portal = google_group_portal
    missing = portal["client"].post(
        "/api/connections/agents/personal/consent-groups/google/connect",
        headers=portal["headers"]["alice"],
        json={"expected_providers": ["google_drive", "google_sheets"]},
    )
    assert missing.status_code == 412, missing.text
    start_group.assert_not_awaited()

    response = _group_connect(google_group_portal, "alice", expected_providers=["google_sheets", "google_drive"])
    assert response.json()["provider"] == "google_drive"
    assert _requested_scopes(response) == {"drive.scope", "sheets.scope"}


def test_group_scope_expectations_allow_compatible_subset_but_not_unreviewed_member(
    google_group_portal: dict[str, Any],
) -> None:
    """Standalone clients can offer more candidates but must know every member the server selects."""
    _connect_account(google_group_portal, "alice", "personal")
    client, headers = google_group_portal["client"], google_group_portal["headers"]["alice"]
    path = "/api/connections/agents/personal/consent-groups/google/connect"
    scopes = {"google_drive": "user_agent"}
    missing = client.post(path, headers=headers, json={"expected_account_scopes": scopes})
    assert missing.status_code == 412, missing.text
    scopes["google_sheets"] = "user_agent"
    exact = client.post(
        path,
        headers=headers,
        json={"expected_account_scopes": scopes, "expected_providers": list(scopes)},
    )
    assert exact.status_code == 409, exact.text
    compatible = client.post(path, headers=headers, json={"expected_account_scopes": scopes})
    assert _requested_scopes(compatible) == {"sheets.scope"}


def test_group_connect_connects_every_member(google_group_portal: dict[str, Any]) -> None:
    """One sign-in stores the account for every member, in the requester's own private scope."""
    page, flow_id = _finish_group_connect(google_group_portal, "alice")
    assert page.status_code == 200, page.text
    assert "<title>Google connected</title>" in page.text
    assert "Connected Test Drive, Test Sheets. You can close this window." in page.text
    _expect_opener_notice(
        page,
        provider_id="google_drive",
        status="connected",
        opener_origin="https://portal.example.org",
        flow_id=flow_id,
    )
    for provider in ("google_drive", "google_sheets"):
        assert _connected(google_group_portal, "alice", "personal", provider) is True
        assert _connected(google_group_portal, "bob", "personal", provider) is False


@pytest.mark.parametrize("group", [False, True], ids=["single", "group"])
@pytest.mark.parametrize(
    ("failure", "error_type"),
    [
        ("timeout", "TimeoutError"),
        ("exception", "RuntimeError"),
        ("wrong-type", "TypeError"),
        ("bad-status", "ValueError"),
    ],
)
def test_broken_access_verifier_keeps_the_grant_removable(
    google_group_portal: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    failure: str,
    error_type: str,
    *,
    group: bool,
) -> None:
    """A verifier failure after exchange keeps the grant and never blocks status or disconnect."""
    sensitive_detail = "private provider diagnostic"

    async def broken_verifier(_context: OAuthAccessVerificationContext) -> object:
        if failure == "timeout":
            raise TimeoutError(sensitive_detail)
        if failure == "exception":
            raise RuntimeError(sensitive_detail)
        if failure == "bad-status":
            return OAuthAccessVerificationResult(sensitive_detail)
        return {"status": "ok"}

    portal = google_group_portal
    verifier = AsyncMock(side_effect=broken_verifier)
    _use_providers(portal, monkeypatch, replace(_drive(), access_verifier=verifier), _sheets())
    client, headers = portal["client"], portal["headers"]["alice"]
    path = "/api/connections/agents/personal/google_drive"
    with capture_logs() as logs:
        if group:
            page, _ = _finish_group_connect(portal, "alice")
            assert page.status_code == 200, page.text
            assert "Connected Test Drive, Test Sheets." in page.text
            assert _connected(portal, "alice", "personal", "google_sheets")
        else:
            _connect_one(portal, "alice", "google_drive")
        response = client.get(f"{path}/status", headers=headers)

    assert [call.args[0].is_callback for call in verifier.await_args_list] == [True, False]
    failures = [log for log in logs if log["event"] == "oauth_access_verification_failed"]
    assert [log["error_type"] for log in failures] == [error_type, error_type]
    assert sensitive_detail not in repr(logs)
    assert response.status_code == 200, response.text
    status = response.json()
    assert status["connected"] is False
    assert status["has_saved_grant"] is True
    assert status["reset_required"] is False
    assert status["issue"] == "temporarily_unavailable"
    assert status["issue_detail"] == "MindRoom could not verify this connection. Try again shortly."
    assert client.post(f"{path}/disconnect", headers=headers, json={}).status_code == 200
    assert not _connected(portal, "alice", "personal", "google_drive")


def test_group_connect_names_a_service_the_user_did_not_grant(
    google_group_portal: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A member whose scope the user unticked stays unconnected, and the page stays open to say so."""
    # The lead's exchange answers for the whole sign-in.
    _use_providers(google_group_portal, monkeypatch, _drive(granted_scopes=("drive.scope",)), _sheets())
    page, flow_id = _finish_group_connect(google_group_portal, "alice")
    assert page.status_code == 200, page.text
    assert (
        "Connected Test Drive. Not connected: Test Sheets (access was not granted). You can close this window."
        in page.text
    )
    _expect_opener_notice(
        page,
        provider_id="google_drive",
        status="connected",
        opener_origin="https://portal.example.org",
        flow_id=flow_id,
        auto_close=False,
    )
    assert _connected(google_group_portal, "alice", "personal", "google_drive") is True
    assert _connected(google_group_portal, "alice", "personal", "google_sheets") is False


def test_group_connect_that_connects_nothing_is_an_error_page(
    google_group_portal: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When every member refuses the account, the page is an error that stays open, and its opener hears so."""
    refused = {"allowed_email_domains": ("other.example",)}
    _use_providers(google_group_portal, monkeypatch, _drive(**refused), _sheets(**refused))
    page, flow_id = _finish_group_connect(google_group_portal, "alice")
    assert page.status_code == 400, page.text
    assert "<title>Google not connected</title>" in page.text
    assert "Nothing was connected: Test Drive, Test Sheets (this account is not allowed)." in page.text
    _expect_opener_notice(
        page,
        provider_id="google_drive",
        status="error",
        opener_origin="https://portal.example.org",
        flow_id=flow_id,
        auto_close=False,
    )
    for provider in ("google_drive", "google_sheets"):
        assert _connected(google_group_portal, "alice", "personal", provider) is False


def test_group_connect_skips_a_member_connected_while_signing_in(google_group_portal: dict[str, Any]) -> None:
    """A member connected another way during the sign-in keeps that account, and the others still connect."""
    response = _group_connect(google_group_portal, "alice")
    state = _auth_query(response)["state"][0]
    _connect_one(google_group_portal, "alice", "google_drive")
    page = _oauth_callback(google_group_portal, "alice", state)
    assert page.status_code == 200, page.text
    assert "Connected Test Sheets. Not connected: Test Drive (changed while you were signing in)." in page.text
    assert _connected(google_group_portal, "alice", "personal", "google_sheets") is True
    # Drive keeps the grant of its own sign-in, not the group's.
    drive = _stored_oauth_credentials(
        _drive(),
        google_group_portal["paths"],
        requester_id="@alice:example.org",
        agent_name="personal",
    )
    assert drive is not None
    assert drive["scopes"] == ["drive.scope"]


def test_group_callback_refuses_a_member_whose_connection_moved(
    google_group_portal: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A member whose account would now be stored elsewhere refuses the sign-in, and no member is connected."""
    state = _auth_query(_group_connect(google_group_portal, "alice"))["state"][0]
    # Sheets now keeps one account per user instead of one per user and agent.
    _use_providers(google_group_portal, monkeypatch, _drive(), _sheets(requester_scoped_credentials=True))
    page = _oauth_callback(google_group_portal, "alice", state)
    assert page.status_code == 409, page.text
    assert "<title>OAuth connection changed</title>" in page.text
    assert '"status": "error", "provider": "google_drive"' in page.text
    for provider in ("google_drive", "google_sheets"):
        assert _connected(google_group_portal, "alice", "personal", provider) is False
    for worker_scope in ("user", "user_agent"):
        stored = _stored_oauth_credentials(
            _sheets(),
            google_group_portal["paths"],
            worker_scope=worker_scope,
            agent_name="personal",
        )
        assert stored is None


def test_group_connect_leaves_a_saved_grant_with_a_failed_refresh_alone(
    google_group_portal: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A live refresh failure does not make an otherwise usable grant a group sign-in candidate."""
    portal = google_group_portal
    _connect_one(portal, "alice", "google_drive")
    refresh = AsyncMock(side_effect=OAuthProviderError("transient failure"))
    monkeypatch.setattr(oauth, "refresh_oauth_credentials", refresh)
    status = portal["client"].get(
        "/api/connections/agents/personal/google_drive/status",
        headers=portal["headers"]["alice"],
    )
    assert status.json()["issue"] == "temporarily_unavailable"
    response = _group_connect(portal, "alice")
    assert response.json()["provider"] == "google_sheets"
    assert _requested_scopes(response) == {"sheets.scope"}
    refresh.assert_awaited_once()


def test_group_connect_leaves_a_saved_grant_that_failed_access_verification_alone(
    google_group_portal: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The live status flags a retained grant, but group selection skips it without a live check."""
    portal = google_group_portal
    _connect_one(portal, "alice", "google_drive")
    verify = AsyncMock(return_value=OAuthAccessVerificationResult("reauth_required"))
    _use_providers(portal, monkeypatch, replace(_drive(), access_verifier=verify), _sheets())

    response = portal["client"].get(
        "/api/connections/agents/personal/google_drive/status",
        headers=portal["headers"]["alice"],
    )
    assert response.status_code == 200, response.text
    assert response.json()["connected"] is False
    assert response.json()["issue"] == "reauth_required"
    assert response.json()["has_saved_grant"] is True
    assert _requested_scopes(_group_connect(portal, "alice")) == {"sheets.scope"}
    verify.assert_awaited_once()


@pytest.mark.parametrize("difference", ["oauth_client", "authorization_url", "token_url"])
def test_group_connect_skips_a_member_that_signs_in_elsewhere(
    google_group_portal: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    difference: str,
) -> None:
    """A member with another OAuth client or endpoint could not use the lead's token, so it is left out."""
    if difference == "oauth_client":
        get_runtime_credentials_manager(google_group_portal["paths"]).save_credentials(
            "google_sheets_oauth_client",
            {"client_id": "other-client", "client_secret": "other-secret", "_source": "ui"},
        )
    else:
        other = {difference: f"https://other.example.test/{difference}"}
        _use_providers(google_group_portal, monkeypatch, _drive(), replace(_sheets(), **other))
    response = _group_connect(google_group_portal, "alice")
    assert response.json()["provider"] == "google_drive"
    assert _requested_scopes(response) == {"drive.scope"}

    response = _group_connect(google_group_portal, "alice", expected_providers=["google_drive", "google_sheets"])
    assert response.status_code == 409, response.text
    assert "Connect each service individually" in response.json()["detail"]


def test_group_prepare_offers_the_compatible_pair_after_a_singleton_client(
    google_group_portal: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Review and start agree, regardless of a leading singleton; a changed bucket is refused."""
    portal = google_group_portal
    calendar = _google_member("google_calendar", "Test Calendar", "calendar.scope")
    portal["payload"]["agents"]["personal"]["tools"].insert(0, calendar.id)
    _use_providers(portal, monkeypatch, calendar, _drive(), _sheets())
    manager = get_runtime_credentials_manager(portal["paths"])
    manager.save_credentials(
        "google_calendar_oauth_client",
        {"client_id": "other-client", "client_secret": "other-secret"},
    )

    prepared = _prepare_group(portal)
    assert prepared.status_code == 200, prepared.text
    assert prepared.headers["cache-control"] == "private, no-store"
    assert prepared.json() == {"providers": {"google_drive": "user_agent", "google_sheets": "user_agent"}}
    offered = list(prepared.json()["providers"])
    assert _requested_scopes(_group_connect(portal, "alice", expected_providers=offered)) == {
        "drive.scope",
        "sheets.scope",
    }
    assert _requested_scopes(_group_connect(portal, "alice")) == {"calendar.scope"}

    manager.save_credentials(
        "google_sheets_oauth_client",
        {"client_id": "other-client", "client_secret": "other-secret"},
    )
    assert _group_connect(portal, "alice", expected_providers=offered).status_code == 409


def test_group_connect_masks_endpoint_errors_from_a_provider_with_a_stored_client(
    google_group_portal: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Endpoint resolution for a configured group member can still fail during Connect."""
    bootstrap = AsyncMock(side_effect=OAuthProviderError("Internal endpoint resolution failure"))
    _use_providers(google_group_portal, monkeypatch, _drive(), replace(_sheets(), runtime_bootstrapper=bootstrap))

    response = _group_connect(google_group_portal, "alice")

    assert response.status_code == 503, response.text
    assert response.json()["detail"] == "Could not start account connection"
    assert response.headers["cache-control"] == "private, no-store"
    assert response.headers["referrer-policy"] == "no-referrer"
    bootstrap.assert_awaited_once()


def test_group_connect_with_nothing_to_connect_is_409(google_group_portal: dict[str, Any]) -> None:
    """A group with no member left to connect, or an unknown group, is refused; an unlisted agent is not found."""
    page, _ = _finish_group_connect(google_group_portal, "alice")
    assert page.status_code == 200
    for response in (
        _group_connect(google_group_portal, "alice"),
        _group_connect(google_group_portal, "alice", group="microsoft"),
    ):
        assert response.status_code == 409
        assert response.json()["detail"] == "Nothing in this group can be connected here"
        assert "no-store" in response.headers["cache-control"]
    assert _group_connect(google_group_portal, "alice", agent="missing").status_code == 404


def test_group_connect_leaves_out_services_a_service_account_serves(google_group_portal: dict[str, Any]) -> None:
    """A shared service account is never replaced by a personal account."""
    paths = google_group_portal["paths"]
    paths = replace(paths, process_env={**paths.process_env, "GOOGLE_SERVICE_ACCOUNT_FILE": "service-account.json"})
    main.initialize_api_app(main.app, paths)
    bind_test_embedded_runtime(main.app)
    publish_api_payload(main.app, google_group_portal["payload"])
    assert _group_connect(google_group_portal, "alice").status_code == 409


def test_group_connect_on_a_shared_agent_needs_a_credential_manager(google_group_portal: dict[str, Any]) -> None:
    """A user of a shared agent cannot connect its group; an administrator connects it for everyone who uses it."""
    google_group_portal["payload"]["agents"]["research"] = {
        "display_name": "Research Team",
        "role": "Research assistant",
        "tools": ["google_drive", "google_sheets"],
        "access": {"users": ["@bob:example.org"]},
    }
    publish_api_payload(main.app, google_group_portal["payload"])
    assert _group_connect(google_group_portal, "bob", agent="research").status_code == 409
    page, _ = _finish_group_connect(google_group_portal, "admin", agent="research")
    assert page.status_code == 200
    for provider in ("google_drive", "google_sheets"):
        assert _connected(google_group_portal, "bob", "research", provider) is True


def test_group_callback_refuses_another_users_state(google_group_portal: dict[str, Any]) -> None:
    """The group's state finishes only for the user who started it."""
    state = _auth_query(_group_connect(google_group_portal, "alice"))["state"][0]
    assert _oauth_callback(google_group_portal, "bob", state).status_code == 403
    for provider in ("google_drive", "google_sheets"):
        assert _connected(google_group_portal, "bob", "personal", provider) is False
    assert _oauth_callback(google_group_portal, "alice", state).status_code == 200


def test_group_connect_separates_different_effective_token_endpoints(
    google_group_portal: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Two services sharing a client ID and static endpoints need not share their runtime endpoints."""

    async def separate_endpoint(provider: OAuthProvider, _paths: RuntimePaths) -> OAuthRuntimeEndpoints:
        return OAuthRuntimeEndpoints(provider.authorization_url, "https://relay.example.org/token")

    _use_providers(
        google_group_portal,
        monkeypatch,
        _drive(),
        replace(_sheets(), runtime_bootstrapper=separate_endpoint),
    )
    assert _requested_scopes(_group_connect(google_group_portal, "alice")) == {"drive.scope"}


@pytest.mark.parametrize("custom_docs_client", [False, True])
def test_relay_connect_all_requests_only_allowlisted_providers_using_the_relay(
    google_group_portal: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    *,
    custom_docs_client: bool,
) -> None:
    """Connect-all skips excluded providers and those with custom clients, even with the same client ID."""
    portal = google_group_portal
    paths = portal["paths"]
    relay = "https://api.mindroom.chat/oauth/google"
    origin = "https://12.mindroom.chat"
    paths = replace(
        paths,
        process_env={
            **paths.process_env,
            "CUSTOMER_ID": "12",
            "MINDROOM_PUBLIC_URL": origin,
            "MINDROOM_PLATFORM_SSO_SECRET": "test-tenant-key",
            "MINDROOM_PLATFORM_GOOGLE_OAUTH_URL": relay,
        },
    )
    main.initialize_api_app(main.app, paths)
    bind_test_embedded_runtime(main.app)
    tools = ("google_drive", "google_sheets", "google_docs")
    portal["payload"]["agents"]["personal"]["tools"] = list(tools)
    drive, sheets, docs = map(google_oauth_provider, tools)
    _use_providers(portal, monkeypatch, drive, sheets, docs)
    if custom_docs_client:
        get_runtime_credentials_manager(paths).save_credentials(
            "google_docs_oauth_client",
            {"client_id": "relay-client", "client_secret": "custom-secret"},
        )
    client_factory = httpx.AsyncClient
    metadata_reads = []

    def issue_metadata(request: httpx.Request) -> httpx.Response:
        metadata_reads.append(request.url)
        assert str(request.url) == f"{relay}/client"
        return httpx.Response(200, json={"client_id": "relay-client", "allowed_providers": [sheets.id, docs.id]})

    monkeypatch.setattr(
        "mindroom.oauth.google.httpx.AsyncClient",
        lambda **kwargs: client_factory(transport=httpx.MockTransport(issue_metadata), **kwargs),
    )
    portal["client"] = TestClient(main.app, base_url=origin)
    portal["headers"]["alice"]["Origin"] = origin
    start_group = AsyncMock(wraps=oauth.start_group_connect)
    monkeypatch.setattr(oauth, "start_group_connect", start_group)
    assert "consent_groups" not in _agent_state(portal, "alice", "personal")
    assert metadata_reads == []
    prepared = _prepare_group(portal)
    assert len(metadata_reads) == 1
    start_group.assert_not_awaited()
    if custom_docs_client:
        assert prepared.status_code == 409, prepared.text
        assert "individually" in prepared.json()["detail"]
        response = _group_connect(portal, "alice")
    else:
        assert prepared.status_code == 200, prepared.text
        scopes = {sheets.id: "user_agent", docs.id: "user_agent"}
        assert prepared.json() == {"providers": scopes}
        response = portal["client"].post(
            "/api/connections/agents/personal/consent-groups/google/connect",
            headers=portal["headers"]["alice"],
            json={"expected_providers": list(scopes), "expected_account_scopes": scopes},
        )
    assert _requested_scopes(response) == (
        set(sheets.scopes) if custom_docs_client else set(sheets.scopes + docs.scopes)
    )
    assert _auth_query(response)["redirect_uri"] == [f"{relay}/callback"]
