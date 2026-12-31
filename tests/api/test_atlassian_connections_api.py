"""Connections API behavior for the default Atlassian connection and an additional plugin connection."""

from __future__ import annotations

import json
from contextvars import Context
from typing import TYPE_CHECKING, Any
from urllib.parse import parse_qs, urlparse

import httpx
import httpx2
import jwt
import pytest
from authlib.integrations import httpx_client as authlib_httpx_client
from fastapi import Request
from fastapi.testclient import TestClient

from mindroom.api import main, oauth
from mindroom.credentials.manager import get_runtime_credentials_manager
from mindroom.egress_broker.oauth_source import separate_account_provider
from mindroom.egress_broker.secrets import SecretMissing
from mindroom.oauth import credential_store
from mindroom.oauth.credential_lifecycle import resolve_oauth_credential_context
from mindroom.oauth.registry import oauth_provider_registry
from mindroom.oauth.service import oauth_connection_required
from mindroom.tool_system.worker_routing import resolve_worker_target
from tests.api.conftest import (
    publish_api_payload,
    trusted_upstream_env,
    trusted_upstream_jwks,
    trusted_upstream_jwt,
    trusted_upstream_jwt_key,
)
from tests.api.test_connections_api import _enable_egress_broker
from tests.api.test_egress_credentials_api import _account_action, _allow_reuse, _broker_reads
from tests.api.test_oauth_api import (
    _expect_opener_notice,
    _oauth_credential_context,
    _publish_stored_oauth_credentials,
    _runtime_paths,
    _stored_oauth_credentials,
)
from tests.atlassian_test_support import (
    ALICE,
    CONFLUENCE_SCOPES,
    GATEWAY,
    JIRA_SCOPES,
    OTHER_CLOUD_ID,
    OTHER_SITE_URL,
    SITE_URL,
    FakeGateway,
    execution_identity,
    grant,
    save_client_config,
    site,
)
from tests.oauth_test_utils import corrupt_oauth_credential_payload
from tests.runtime_fakes import bind_test_embedded_runtime
from tests.support.plugins import publish_test_plugins

if TYPE_CHECKING:
    from pathlib import Path

    from mindroom.oauth.providers import OAuthProvider

_SITES = """
from mindroom.tool_system.atlassian_connections import (
    AtlassianConnectionConfig,
    atlassian_connection_oauth_provider,
    register_atlassian_connection_tools,
)

PARTNER = AtlassianConnectionConfig(
    name="partner",
    display_name="Partner Confluence",
    site_url="https://acme.atlassian.net",
    products=("confluence",),
    client_config_service="atlassian_oauth_client",
)
register_atlassian_connection_tools(PARTNER)
WORK = AtlassianConnectionConfig(
    name="work",
    display_name="Work Atlassian",
    site_url="https://acme.atlassian.net",
    requester_scoped=False,
    client_config_service="atlassian_oauth_client",
)
register_atlassian_connection_tools(WORK)


def register_oauth_providers(settings, runtime_paths):
    return [atlassian_connection_oauth_provider(connection) for connection in (PARTNER, WORK)]
"""


def _sites_plugin(tmp_path: Path) -> Path:
    plugin = tmp_path / "atlassian_sites"
    plugin.mkdir()
    (plugin / "mindroom.plugin.json").write_text(
        json.dumps({"name": "atlassian-sites", "tools_module": "sites.py", "oauth_module": "sites.py"}),
    )
    (plugin / "sites.py").write_text(_SITES)
    return plugin


@pytest.fixture
def atlassian_portal(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    enforce_turn_authorization: None,  # noqa: ARG001
) -> dict[str, Any]:
    """Serve the real signed Connections API with both Atlassian connections."""
    key = trusted_upstream_jwt_key()
    monkeypatch.setattr(jwt.PyJWKClient, "fetch_data", lambda _client: trusted_upstream_jwks(key))
    monkeypatch.setattr(
        "mindroom.outbound_http.server_fetch.socket.getaddrinfo",
        lambda *_args, **_kwargs: [(0, 0, 0, "", ("93.184.216.34", 0))],
    )
    env = {
        **trusted_upstream_env(),
        "MINDROOM_CONNECTIONS_AGENT": "personal",
        "MINDROOM_PUBLIC_URL": "https://chat.example.com",
    }
    paths = _runtime_paths(tmp_path, env)
    save_client_config(paths)
    payload = {
        "administrators": ["@admin:example.org"],
        "models": {"default": {"provider": "ollama", "id": "test-model"}},
        "plugins": [str(_sites_plugin(tmp_path))],
        "agents": {
            "personal": {
                "display_name": "Personal Mind",
                "role": "Personal assistant",
                "tools": ["atlassian", "partner_atlassian"],
                "private": {"per": "user_agent"},
                "access": {"users": ["@alice:example.org", "@bob:example.org"]},
            },
        },
    }
    main.initialize_api_app(main.app, paths)
    bind_test_embedded_runtime(main.app)
    publish_api_payload(main.app, payload)
    config = main._app_context(main.app).runtime_config
    assert config is not None
    headers = {
        name: {
            "X-Trusted-Jwt": trusted_upstream_jwt(
                key,
                user_id=name,
                email=f"{name}@example.org",
                matrix_user_id=f"@{name}:example.org",
            ),
            "Origin": "https://chat.example.com",
        }
        for name in ("alice", "bob")
    }
    return {
        "gateway": FakeGateway().install(monkeypatch),
        "payload": payload,
        "client": TestClient(main.app, base_url="https://chat.example.com"),
        "headers": headers,
        "paths": paths,
        "providers": oauth_provider_registry(publish_test_plugins(config, paths), skip_broken_plugins=False),
    }


@pytest.fixture
def pinned_dashboard_agent(atlassian_portal: dict[str, Any]) -> dict[str, Any]:
    """Save a destination from Dashboard Tools before assigning the toolkit."""
    portal = atlassian_portal
    portal["payload"]["administrators"].append(ALICE)
    portal["payload"]["agents"]["personal"]["tools"] = ["shell"]
    publish_api_payload(main.app, portal["payload"])
    saved = portal["client"].post(
        "/api/credentials/atlassian",
        params={"agent_name": "personal"},
        headers=portal["headers"]["alice"],
        json={"credentials": {"site_url": OTHER_SITE_URL}},
    )
    assert saved.status_code == 200, saved.text
    return portal


def test_connections_catalog_lists_each_atlassian_connection(atlassian_portal: dict[str, Any]) -> None:
    """Each connection is its own labeled service backed by its own tool."""
    response = atlassian_portal["client"].get("/api/connections", headers=atlassian_portal["headers"]["alice"])

    assert response.status_code == 200, response.text
    services = {service["provider"]: service for service in response.json()["agents"][0]["services"]}
    assert {provider: service["display_name"] for provider, service in services.items()} == {
        "atlassian": "Atlassian",
        "partner_atlassian": "Partner Confluence",
    }
    assert services["atlassian"]["tools"] == ["atlassian"]
    assert services["partner_atlassian"]["tools"] == ["partner_atlassian"]


@pytest.mark.parametrize(
    ("provider_id", "requests_jira"),
    [("atlassian", True), ("partner_atlassian", False)],
)
def test_connect_shares_the_app_but_not_the_callback_or_scopes(
    atlassian_portal: dict[str, Any],
    provider_id: str,
    requests_jira: bool,
) -> None:
    """Both connections authorize through the shared app with their own callback and scopes."""
    response = atlassian_portal["client"].post(
        f"/api/connections/agents/personal/{provider_id}/connect",
        headers=atlassian_portal["headers"]["alice"],
        json={},
    )

    assert response.status_code == 200, response.text
    query = parse_qs(urlparse(response.json()["auth_url"]).query)
    assert query["client_id"] == ["atlassian-client"]
    assert query["audience"] == ["api.atlassian.com"]
    assert query["redirect_uri"] == [f"https://chat.example.com/api/oauth/{provider_id}/callback"]
    assert ("read:jira-work" in query["scope"][0].split()) is requests_jira


def test_callback_stores_only_that_connection_for_that_requester(
    atlassian_portal: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Connecting the partner site leaves the default connection and other requesters untouched."""
    providers = atlassian_portal["providers"]
    paths = atlassian_portal["paths"]
    client = atlassian_portal["client"]
    headers = atlassian_portal["headers"]
    default_provider, partner_provider = providers["atlassian"], providers["partner_atlassian"]
    atlassian_portal["gateway"].sites_by_token.update(
        {"default-access": [site()], "partner-access": [site(OTHER_CLOUD_ID, OTHER_SITE_URL)]},
    )
    _publish_stored_oauth_credentials(
        default_provider,
        paths,
        grant("default-access", default_provider),
        requester_id="@alice:example.org",
        agent_name="personal",
    )
    default_before = _stored_oauth_credentials(
        default_provider,
        paths,
        requester_id="@alice:example.org",
        agent_name="personal",
    )
    token_requests = _mock_token_endpoint(monkeypatch, partner_provider, issued="partner-access")
    callback = _connect(atlassian_portal, partner_provider.id)

    assert callback.status_code == 307, callback.text
    assert token_requests[0]["redirect_uri"] == ["https://chat.example.com/api/oauth/partner_atlassian/callback"]
    partner_credentials = _stored_oauth_credentials(
        partner_provider,
        paths,
        requester_id="@alice:example.org",
        agent_name="personal",
    )
    assert partner_credentials is not None
    assert partner_credentials["token"] == "partner-access"  # noqa: S105
    assert (
        _stored_oauth_credentials(default_provider, paths, requester_id="@alice:example.org", agent_name="personal")
        == default_before
    )

    assert _status(atlassian_portal, "partner_atlassian")["connected"] is True
    assert _status(atlassian_portal, "atlassian")["connected"] is True
    assert _status(atlassian_portal, "partner_atlassian", user="bob")["connected"] is False

    disconnect = client.post(
        "/api/connections/agents/personal/partner_atlassian/disconnect",
        headers=headers["alice"],
        json={},
    )

    assert disconnect.status_code == 200, disconnect.text
    assert _status(atlassian_portal, "partner_atlassian")["connected"] is False
    assert (
        _stored_oauth_credentials(default_provider, paths, requester_id="@alice:example.org", agent_name="personal")
        == default_before
    )


def _mock_token_endpoint(
    monkeypatch: pytest.MonkeyPatch,
    provider: OAuthProvider,
    *,
    issued: str,
) -> list[dict[str, list[str]]]:
    token_requests: list[dict[str, list[str]]] = []

    def token_endpoint(request: httpx2.Request) -> httpx2.Response:
        token_requests.append(parse_qs(request.content.decode()))
        return httpx2.Response(
            200,
            json={
                "access_token": issued,
                "refresh_token": f"{issued}-refresh",
                "token_type": "Bearer",
                "expires_in": 3600,
                "scope": " ".join(provider.scopes),
            },
        )

    real_client = authlib_httpx_client.AsyncOAuth2Client
    monkeypatch.setattr(
        authlib_httpx_client,
        "AsyncOAuth2Client",
        lambda **kwargs: real_client(transport=httpx2.MockTransport(token_endpoint), **kwargs),
    )
    return token_requests


def _connect(portal: dict[str, Any], provider_id: str, *, conversation: bool = False) -> httpx.Response:
    client, headers = portal["client"], portal["headers"]["alice"]
    if conversation:
        provider, paths = portal["providers"][provider_id], portal["paths"]
        worker_target = resolve_worker_target("user_agent", "personal", execution_identity=execution_identity())
        manager = get_runtime_credentials_manager(paths)
        context = resolve_oauth_credential_context(provider, paths, manager, worker_target)
        url = oauth_connection_required(context).connect_url
        assert url is not None
        connect = client.get(url, headers=headers, follow_redirects=False)
        assert connect.status_code == 307, connect.text
        auth_url = connect.headers["location"]
    else:
        connect = client.post(f"/api/connections/agents/personal/{provider_id}/connect", headers=headers, json={})
        assert connect.status_code == 200, connect.text
        auth_url = connect.json()["auth_url"]
    return _callback(portal, provider_id, auth_url)


def _callback(portal: dict[str, Any], provider_id: str, auth_url: str) -> httpx.Response:
    return portal["client"].get(
        f"/api/oauth/{provider_id}/callback",
        params={"code": "test-code", "state": parse_qs(urlparse(auth_url).query)["state"][0]},
        headers=portal["headers"]["alice"],
        follow_redirects=False,
    )


def _status(portal: dict[str, Any], provider_id: str, user: str = "alice") -> dict[str, Any]:
    response = portal["client"].get(
        f"/api/connections/agents/personal/{provider_id}/status",
        headers=portal["headers"][user],
    )
    assert response.status_code == 200, response.text
    return response.json()


def test_dashboard_status_uses_atlassian_pin_before_tool_assignment(pinned_dashboard_agent: dict[str, Any]) -> None:
    """A grant covering two sites is usable when one matches the saved destination."""
    portal = pinned_dashboard_agent
    provider = portal["providers"]["atlassian"]
    portal["gateway"].sites_by_token["prior-access"] = [site(), site(OTHER_CLOUD_ID, OTHER_SITE_URL)]
    _publish_stored_oauth_credentials(provider, portal["paths"], grant("prior-access", provider), agent_name="personal")

    status = portal["client"].get(
        "/api/oauth/atlassian/status",
        params={"agent_name": "personal"},
        headers=portal["headers"]["alice"],
    )

    assert status.status_code == 200, status.text
    assert status.json()["connected"] is True, status.text
    assert status.json()["issue"] is None


def test_dashboard_callback_enforces_atlassian_pin_before_tool_assignment(
    pinned_dashboard_agent: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A first sign-in to the wrong site leaves the actionable refusal visible, even before tool assignment."""
    portal = pinned_dashboard_agent
    provider, paths = portal["providers"]["atlassian"], portal["paths"]
    portal["gateway"].sites_by_token["wrong-access"] = [site()]
    _mock_token_endpoint(monkeypatch, provider, issued="wrong-access")

    connect = portal["client"].post(
        "/api/oauth/atlassian/connect",
        params={"agent_name": "personal"},
        headers=portal["headers"]["alice"],
    )
    assert connect.status_code == 200, connect.text
    callback = _callback(portal, provider.id, connect.json()["auth_url"])

    assert callback.status_code == 400, callback.text
    assert "<title>Account connection failed</title>" in callback.text
    assert "cannot access the configured destination" in callback.text
    _expect_opener_notice(
        callback,
        provider_id=provider.id,
        status="error",
        opener_origin="https://chat.example.com",
        flow_id=connect.json()["flow_id"],
        auto_close=False,
    )
    assert _stored_oauth_credentials(provider, paths, agent_name="personal") is None


@pytest.mark.parametrize(
    ("provider_id", "conversation"),
    [("atlassian", False), ("atlassian", True), ("partner_atlassian", False)],
)
def test_wrong_site_callback_preserves_prior_grant(
    atlassian_portal: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    provider_id: str,
    *,
    conversation: bool,
) -> None:
    """Pins reject a new grant to the wrong site without replacing the usable one."""
    paths = atlassian_portal["paths"]
    provider = atlassian_portal["providers"][provider_id]
    manager = get_runtime_credentials_manager(paths)
    # The built-in tool follows the agent's scope for settings, but the token follows the requester.
    manager.for_primary_runtime_scope(ALICE, "personal").save_credentials("atlassian", {"site_url": OTHER_SITE_URL})
    manager.for_primary_runtime_scope(ALICE, None).save_credentials("atlassian", {"site_url": SITE_URL})
    gateway = atlassian_portal["gateway"]
    scopes = JIRA_SCOPES if provider_id == "atlassian" else None
    gateway.sites_by_token.update(
        {
            "prior-access": [site(OTHER_CLOUD_ID, OTHER_SITE_URL, scopes=scopes)],
            "wrong-access": [site()],
        },
    )
    _publish_stored_oauth_credentials(provider, paths, grant("prior-access", provider), agent_name="personal")
    prior = _stored_oauth_credentials(provider, paths, agent_name="personal")
    assert _status(atlassian_portal, provider_id)["connected"] is True
    _mock_token_endpoint(monkeypatch, provider, issued="wrong-access")

    callback = _connect(atlassian_portal, provider_id, conversation=conversation)

    assert callback.status_code == 400, callback.text
    assert "cannot access the configured destination" in callback.text
    assert SITE_URL not in callback.text
    assert _stored_oauth_credentials(provider, paths, agent_name="personal") == prior
    assert _status(atlassian_portal, provider_id)["connected"] is True


def test_atlassian_forbidden_callback_preserves_prior_grant(
    atlassian_portal: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An explicit gateway denial blocks a new grant rather than replacing a working connection."""
    portal = atlassian_portal
    provider = portal["providers"]["partner_atlassian"]
    paths = portal["paths"]
    gateway = portal["gateway"]
    gateway.sites_by_token["prior-access"] = [site(OTHER_CLOUD_ID, OTHER_SITE_URL)]
    _publish_stored_oauth_credentials(provider, paths, grant("prior-access", provider), agent_name="personal")
    prior = _stored_oauth_credentials(provider, paths, agent_name="personal")
    assert prior is not None

    def accessible_resources(request: httpx.Request) -> httpx.Response:
        if request.headers["authorization"] == "Bearer prior-access":
            return httpx.Response(200, json=gateway.sites_by_token["prior-access"])
        return httpx.Response(403, json={"message": f"provider denial for {OTHER_SITE_URL}"})

    gateway.route("GET", f"{GATEWAY}/oauth/token/accessible-resources", accessible_resources)
    _mock_token_endpoint(monkeypatch, provider, issued="forbidden-access")

    callback = _connect(portal, provider.id)

    assert callback.status_code == 400, callback.text
    assert "cannot access the configured destination" in callback.text
    assert "provider denial" not in callback.text
    assert OTHER_SITE_URL not in callback.text
    assert _stored_oauth_credentials(provider, paths, agent_name="personal") == prior
    assert _status(portal, provider.id)["connected"] is True


@pytest.mark.parametrize(
    ("provider_id", "tool_enabled", "dashboard_egress"),
    [
        ("atlassian", False, False),
        ("atlassian", True, False),
        ("atlassian", True, True),
        ("partner_atlassian", True, False),
    ],
    ids=["without-toolkit", "with-toolkit", "dashboard-egress", "named-toolkit"],
)
def test_agent_keys_ignores_unused_atlassian_tool_pin(
    atlassian_portal: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    provider_id: str,
    *,
    tool_enabled: bool,
    dashboard_egress: bool,
) -> None:
    """Egress verifies the grant without inheriting a toolkit pin, even when reusing the tool's account."""
    portal = atlassian_portal
    agent = portal["payload"]["agents"]["personal"]
    if dashboard_egress:
        portal["payload"]["administrators"].append(ALICE)
        del agent["private"]  # The Dashboard egress panel cannot manage private scopes.
    agent["tools"] = ["shell", "egress_credentials"] + ([provider_id] if tool_enabled else [])
    portal["payload"]["egress_broker"] = {
        "services": {
            "atlassian_cloud": {
                "oauth_provider": provider_id,
                "oauth_on_shared_workers": True,
                "rules": [{"host": "api.atlassian.com", "auth": {"type": "bearer"}}],
            },
        },
    }
    _enable_egress_broker(portal)
    provider = portal["providers"][provider_id]
    paths = portal["paths"]
    manager = get_runtime_credentials_manager(paths)
    if not dashboard_egress:
        manager = manager.for_primary_runtime_scope(ALICE, "personal")
    manager.save_credentials("atlassian", {"site_url": OTHER_SITE_URL})
    scopes = JIRA_SCOPES if provider_id == "atlassian" else CONFLUENCE_SCOPES
    portal["gateway"].sites_by_token["broker-access"] = [site(scopes=scopes)]
    _mock_token_endpoint(monkeypatch, provider, issued="broker-access")

    client, headers = portal["client"], portal["headers"]["alice"]
    url = (
        "/api/egress-broker/services/atlassian_cloud/connect?agent_name=personal"
        if dashboard_egress
        else "/api/connections/egress/agents/personal/atlassian_cloud/connect"
    )
    connect = client.post(url, headers=headers, json={})
    assert connect.status_code == 200, connect.text
    callback = _callback(portal, provider.id, connect.json()["auth_url"])

    assert callback.status_code == 307, callback.text
    assert len(portal["gateway"].requests) == 1
    stored = _stored_oauth_credentials(provider, paths, agent_name="personal")
    assert stored is not None


@pytest.mark.asyncio
async def test_live_status_ignores_tool_pin_for_a_separate_atlassian_account(atlassian_portal: dict[str, Any]) -> None:
    """An Agent Keys account under an overridden service can refresh and verify independently of the toolkit."""
    portal = atlassian_portal
    provider = separate_account_provider(portal["providers"]["work_atlassian"], "atlassian_cloud")
    paths = portal["paths"]
    _publish_stored_oauth_credentials(provider, paths, grant("broker-access", provider), agent_name="personal")
    sites = portal["gateway"].sites_by_token
    sites["broker-access"] = [site(scopes=JIRA_SCOPES)]
    request = Request({"type": "http", "app": main.app, "scheme": "https", "headers": [(b"host", b"chat.example.com")]})
    context = _oauth_credential_context(provider, paths, agent_name="personal")

    status = await oauth.connection_status(request, context, agent_name="personal")

    assert status.connected is True
    assert status.issue is None
    sites["broker-access"].append(site(OTHER_CLOUD_ID, OTHER_SITE_URL, scopes=JIRA_SCOPES))
    assert (await oauth.connection_status(request, context, agent_name="personal")).connected is True
    assert len(portal["gateway"].requests) == 2


def test_broker_link_ignores_the_atlassian_pin_that_toolkit_links_enforce(
    pinned_dashboard_agent: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The broker's conversation link connects an account even if it cannot reach the toolkit's pinned site."""
    portal = pinned_dashboard_agent
    portal["payload"]["agents"]["personal"]["tools"].extend(["atlassian", "egress_credentials"])
    portal["payload"]["egress_broker"] = {
        "services": {
            "jira": {
                "oauth_provider": "atlassian",
                "oauth_on_shared_workers": True,
                "rules": [{"host": "api.atlassian.com", "auth": {"type": "bearer"}}],
            },
        },
    }
    _enable_egress_broker(portal)
    provider, paths = portal["providers"]["atlassian"], portal["paths"]
    _publish_stored_oauth_credentials(provider, paths, grant("prior-access", provider), agent_name="personal")
    allowed = _allow_reuse(portal, "alice", "personal", "jira")
    assert allowed.status_code == 204, allowed.text
    assert _account_action(portal, "alice", "personal", "jira", "disconnect").status_code == 200
    portal["gateway"].sites_by_token["new-access"] = [site(scopes=JIRA_SCOPES)]
    _mock_token_endpoint(monkeypatch, provider, issued="new-access")

    toolkit_callback = _connect(portal, provider.id, conversation=True)
    assert toolkit_callback.status_code == 400, toolkit_callback.text
    assert "cannot access the configured destination" in toolkit_callback.text
    assert _stored_oauth_credentials(provider, paths, agent_name="personal") is None

    missing = _broker_reads(portal, ALICE, "personal", "jira", provider.id)
    assert isinstance(missing, SecretMissing)
    assert missing.connect_url is not None
    start = portal["client"].get(missing.connect_url, headers=portal["headers"]["alice"], follow_redirects=False)
    assert start.status_code == 307, start.text
    broker_callback = _callback(portal, provider.id, start.headers["location"])
    assert broker_callback.status_code == 200, broker_callback.text
    assert '"status": "connected", "provider": "atlassian"' in broker_callback.text
    stored = _stored_oauth_credentials(provider, paths, agent_name="personal")
    assert stored is not None
    assert stored["token"] == "new-access"  # noqa: S105


@pytest.mark.parametrize(
    ("confluence_enabled", "resources", "callback_code", "issue"),
    [
        (True, [], 400, "destination_mismatch"),
        (True, [site(scopes=JIRA_SCOPES)], 307, None),
        (True, [site(), site(OTHER_CLOUD_ID, OTHER_SITE_URL)], 307, "destination_mismatch"),
        (
            True,
            [site(), site(OTHER_CLOUD_ID, OTHER_SITE_URL, scopes=JIRA_SCOPES)],
            307,
            "destination_mismatch",
        ),
        (
            True,
            [site(scopes=JIRA_SCOPES), site(OTHER_CLOUD_ID, OTHER_SITE_URL, scopes=CONFLUENCE_SCOPES)],
            307,
            None,
        ),
        (
            False,
            [site(scopes=JIRA_SCOPES), site(OTHER_CLOUD_ID, OTHER_SITE_URL, scopes=CONFLUENCE_SCOPES)],
            307,
            None,
        ),
    ],
)
def test_unpinned_atlassian_callback_and_live_status(
    atlassian_portal: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    *,
    confluence_enabled: bool,
    resources: list[dict[str, object]],
    callback_code: int,
    issue: str | None,
) -> None:
    """Allow multi-site sign-in, but require a pin if an enabled product has several sites."""
    if not confluence_enabled:
        atlassian_portal["payload"]["agents"]["personal"]["tools"] = [{"atlassian": {"confluence_spaces": []}}]
        publish_api_payload(main.app, atlassian_portal["payload"])
    provider = atlassian_portal["providers"]["atlassian"]
    paths = atlassian_portal["paths"]
    _publish_stored_oauth_credentials(provider, paths, grant("prior-access", provider), agent_name="personal")
    gateway = atlassian_portal["gateway"]
    gateway.sites_by_token.update({"prior-access": resources, "new-access": resources})
    _mock_token_endpoint(monkeypatch, provider, issued="new-access")

    callback = _connect(atlassian_portal, provider.id)

    assert callback.status_code == callback_code, callback.text
    status = _status(atlassian_portal, provider.id)
    assert status["issue"] == issue
    assert status["connected"] is (issue is None)
    assert len(gateway.requests) == 2
    assert OTHER_SITE_URL not in (status["issue_detail"] or "")


def test_atlassian_checks_only_enabled_products(atlassian_portal: dict[str, Any]) -> None:
    """An authored empty space list removes that product from destination verification."""
    portal = atlassian_portal
    provider = portal["providers"]["atlassian"]
    portal["payload"]["agents"]["personal"]["tools"] = [{"atlassian": {"confluence_spaces": []}}]
    publish_api_payload(main.app, portal["payload"])
    manager = get_runtime_credentials_manager(portal["paths"])
    manager.for_primary_runtime_scope(ALICE, "personal").save_credentials("atlassian", {"site_url": SITE_URL})
    _publish_stored_oauth_credentials(provider, portal["paths"], grant("prior-access", provider), agent_name="personal")
    sites = portal["gateway"].sites_by_token
    sites["prior-access"] = [site(scopes=["search:confluence"])]
    assert _status(portal, provider.id)["issue"] == "destination_mismatch"
    sites["prior-access"] = [site(scopes=JIRA_SCOPES)]
    assert _status(portal, provider.id)["connected"] is True
    manager.for_primary_runtime_scope(ALICE, "personal").save_credentials("atlassian", {"cloud_id": "not-a-uuid"})
    assert _status(portal, provider.id)["issue"] == "destination_mismatch"
    assert len(portal["gateway"].requests) == 2  # An invalid pin needs no upstream request.


@pytest.mark.parametrize(
    ("settings", "unoffered_scopes"),
    [
        ({"include_tools": ["jira_read"]}, CONFLUENCE_SCOPES),
        ({"exclude_tools": ["jira_read", "jira_write"]}, JIRA_SCOPES),
        ({"write": False, "exclude_tools": ["confluence_read"]}, CONFLUENCE_SCOPES),
    ],
)
def test_atlassian_verifies_only_products_with_offered_functions(
    atlassian_portal: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    settings: dict[str, object],
    unoffered_scopes: list[str],
) -> None:
    """Access to a filtered-out product neither permits sign-in nor forces a site pin."""
    portal = atlassian_portal
    provider, paths = portal["providers"]["atlassian"], portal["paths"]
    portal["payload"]["agents"]["personal"]["tools"] = [{"atlassian": settings}]
    publish_api_payload(main.app, portal["payload"])
    _mock_token_endpoint(monkeypatch, provider, issued="new-access")
    sites = portal["gateway"].sites_by_token
    sites["new-access"] = [site(OTHER_CLOUD_ID, OTHER_SITE_URL, scopes=unoffered_scopes)]

    rejected = _connect(portal, provider.id)

    assert rejected.status_code == 400, rejected.text
    assert _stored_oauth_credentials(provider, paths, agent_name="personal") is None
    sites["new-access"].append(site())  # Only the filtered-out product now has two sites.
    accepted = _connect(portal, provider.id)
    assert accepted.status_code == 307, accepted.text
    status = _status(portal, provider.id)
    assert status["connected"] is True
    assert status["issue"] is None


@pytest.mark.parametrize(
    "settings",
    [
        {"confluence_spaces": []},
        {"include_tools": ["work_jira_read"]},
        {"write": False, "exclude_tools": ["work_confluence_read"]},
    ],
)
def test_named_atlassian_verifies_only_products_with_offered_functions(
    atlassian_portal: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    settings: dict[str, object],
) -> None:
    """A Confluence-only grant at the correct site cannot replace a named connection offering only Jira."""
    portal = atlassian_portal
    provider, paths = portal["providers"]["work_atlassian"], portal["paths"]
    portal["payload"]["agents"]["personal"]["tools"] = [{provider.id: settings}]
    publish_api_payload(main.app, portal["payload"])
    _mock_token_endpoint(monkeypatch, provider, issued="confluence-access")
    _publish_stored_oauth_credentials(provider, paths, grant("jira-access", provider), agent_name="personal")
    prior = _stored_oauth_credentials(provider, paths, agent_name="personal")
    jira_site = site(OTHER_CLOUD_ID, OTHER_SITE_URL, scopes=JIRA_SCOPES)
    confluence_site = site(OTHER_CLOUD_ID, OTHER_SITE_URL, scopes=CONFLUENCE_SCOPES)
    sites = portal["gateway"].sites_by_token
    sites.update({"jira-access": [jira_site], "confluence-access": [confluence_site]})
    assert _status(portal, provider.id)["connected"] is True

    rejected = _connect(portal, provider.id)

    assert rejected.status_code == 400, rejected.text
    assert _stored_oauth_credentials(provider, paths, agent_name="personal") == prior
    sites["jira-access"] = [confluence_site]
    assert _status(portal, provider.id)["issue"] == "destination_mismatch"


@pytest.mark.parametrize("include_tools", [["confluence_write"], True])
def test_atlassian_handles_invalid_runtime_filters(
    atlassian_portal: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    include_tools: object,
) -> None:
    """Persisted bad filter types and includes of disabled functions both surface as configuration errors."""
    portal = atlassian_portal
    provider, paths = portal["providers"]["atlassian"], portal["paths"]
    manager = get_runtime_credentials_manager(paths)
    manager.for_primary_runtime_scope(ALICE, "personal").save_credentials(
        "atlassian",
        {"write": False, "include_tools": include_tools},
    )
    _publish_stored_oauth_credentials(provider, paths, grant("prior-access", provider), agent_name="personal")
    portal["gateway"].sites_by_token.update({"prior-access": [site()], "new-access": [site()]})
    _mock_token_endpoint(monkeypatch, provider, issued="new-access")

    status = _status(portal, provider.id)
    assert status["issue"] == "destination_mismatch"
    assert status["issue_detail"] == "The Atlassian tool settings are invalid."
    rejected = _connect(portal, provider.id)
    assert rejected.status_code == 400, rejected.text
    assert "The Atlassian tool settings are invalid." in rejected.text
    assert not portal["gateway"].requests


@pytest.fixture
def retired_atlassian_settings(atlassian_portal: dict[str, Any]) -> dict[str, Any]:
    """Persist a tool filter from before the Jira verbs were consolidated."""
    manager = get_runtime_credentials_manager(atlassian_portal["paths"])
    manager.for_primary_runtime_scope(ALICE, "personal").save_credentials(
        "atlassian",
        {"exclude_tools": ["jira_search_issues"]},
    )
    return atlassian_portal


@pytest.mark.parametrize("grant_state", ["missing", "saved", "unreadable"])
def test_atlassian_status_with_retired_settings(retired_atlassian_settings: dict[str, Any], grant_state: str) -> None:
    """Invalid tool settings do not block clearing a saved or unreadable grant."""
    portal = retired_atlassian_settings
    provider, paths = portal["providers"]["atlassian"], portal["paths"]
    if grant_state != "missing":
        _publish_stored_oauth_credentials(provider, paths, grant("prior-access", provider), agent_name="personal")
    if grant_state == "unreadable":
        context = _oauth_credential_context(provider, paths, agent_name="personal")
        corrupt_oauth_credential_payload(credential_store._oauth_credential_database_path(context), b"unreadable")

    status = _status(portal, provider.id)

    assert status["connected"] is False
    assert status["reset_required"] is (grant_state == "unreadable")
    assert status["has_saved_grant"] is (grant_state == "saved")
    assert status["issue"] == ("destination_mismatch" if grant_state == "saved" else None)
    assert status["issue_detail"] == ("The Atlassian tool settings are invalid." if grant_state == "saved" else None)
    assert not portal["gateway"].requests

    if grant_state != "missing":
        disconnect = portal["client"].post(
            f"/api/connections/agents/personal/{provider.id}/disconnect",
            headers=portal["headers"]["alice"],
            json={},
        )
        assert disconnect.status_code == 200, disconnect.text
        status = _status(portal, provider.id)
        assert status["reset_required"] is False
        assert status["has_saved_grant"] is False
        assert status["issue"] is None


def test_atlassian_callback_reports_retired_settings(
    retired_atlassian_settings: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Return a user-facing configuration error instead of storing an unverifiable grant."""
    portal = retired_atlassian_settings
    provider = portal["providers"]["atlassian"]
    _mock_token_endpoint(monkeypatch, provider, issued="new-access")

    callback = _connect(portal, provider.id)

    assert callback.status_code == 400, callback.text
    assert "The Atlassian tool settings are invalid." in callback.text
    assert _stored_oauth_credentials(provider, portal["paths"], agent_name="personal") is None


@pytest.mark.parametrize(
    ("response_code", "message", "issue"),
    [
        (401, "authorization denied", "reauth_required"),
        (401, "scope does not match", "destination_mismatch"),
        (403, "provider denial", "destination_mismatch"),
        (500, "upstream unavailable", "temporarily_unavailable"),
        (None, "read timeout", "temporarily_unavailable"),
    ],
)
def test_atlassian_live_check_does_not_undo_token_rotation(
    atlassian_portal: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    *,
    response_code: int | None,
    message: str,
    issue: str,
) -> None:
    """Live checks classify upstream failures after the new grant has committed."""
    portal = atlassian_portal
    provider = portal["providers"]["partner_atlassian"]
    paths = portal["paths"]
    _publish_stored_oauth_credentials(
        provider,
        paths,
        grant("prior-access", provider, expires_at=1.0),
        agent_name="personal",
    )
    token_requests = _mock_token_endpoint(monkeypatch, provider, issued="new-access")
    gateway = portal["gateway"]

    def provider_response(_request: httpx.Request) -> httpx.Response:
        # Observe the committed token as an independent caller, not from inside the verifier's lifecycle guard.
        stored = Context().run(_stored_oauth_credentials, provider, paths, agent_name="personal")
        assert stored is not None
        assert stored["token"] == "new-access"  # noqa: S105
        if response_code is None:
            raise httpx.ReadTimeout(message)
        return httpx.Response(response_code, json={"message": f"{message}: {OTHER_SITE_URL}"})

    gateway.route("GET", f"{GATEWAY}/oauth/token/accessible-resources", provider_response)
    state = portal["client"].get("/api/connections/agents/personal/state", headers=portal["headers"]["alice"])
    assert state.status_code == 200, state.text
    assert state.json()["connected"][provider.id] is True
    assert not gateway.requests
    assert not token_requests

    status = _status(portal, provider.id)
    assert status["issue"] == issue
    assert status["connected"] is False
    assert status["reset_required"] is False
    assert status["has_saved_grant"] is True
    assert message not in status["issue_detail"]
    assert OTHER_SITE_URL not in status["issue_detail"]
    assert token_requests[0]["grant_type"] == ["refresh_token"]
    assert len(gateway.requests) == 1
    assert gateway.requests[0].headers["authorization"] == "Bearer new-access"


@pytest.mark.parametrize("timeout", [False, True])
def test_atlassian_callback_stores_grant_when_site_check_is_unavailable(
    atlassian_portal: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    *,
    timeout: bool,
) -> None:
    """Keep the new grant when a consumed code cannot be verified due to an outage."""
    portal = atlassian_portal
    provider = portal["providers"]["partner_atlassian"]
    _mock_token_endpoint(monkeypatch, provider, issued="new-access")

    def provider_response(_request: httpx.Request) -> httpx.Response:
        if timeout:
            msg = "Atlassian timed out"
            raise httpx.ReadTimeout(msg)
        return httpx.Response(503)

    portal["gateway"].route("GET", f"{GATEWAY}/oauth/token/accessible-resources", provider_response)
    callback = _connect(portal, provider.id)
    assert callback.status_code == 307, callback.text
    stored = _stored_oauth_credentials(provider, portal["paths"], agent_name="personal")
    assert stored is not None
    assert stored["token"] == "new-access"  # noqa: S105
    assert len(portal["gateway"].requests) == 1
