"""MCP OAuth registration preferences through discovery and the actual credential store."""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from mindroom.credentials.manager import get_runtime_credentials_manager
from mindroom.credentials.policy import OAUTH_DYNAMIC_CLIENT_REGISTERED_TOKEN_URL_KEY
from mindroom.mcp.config import MCPOAuthConfig, MCPServerConfig
from mindroom.mcp.oauth import mcp_oauth_provider
from mindroom.oauth.credential_lifecycle import refresh_oauth_credentials, resolve_oauth_credential_context
from mindroom.oauth.discovery import client_id_metadata_document
from mindroom.oauth.providers import OAuthClientSetupUnavailableError, OAuthProviderError, OAuthRuntimeBootstrapper
from tests.api.test_oauth_api import _make_test_app, _mcp_oauth_config_payload, login_with_api_key
from tests.api.test_oauth_api import _runtime_paths as _api_runtime_paths
from tests.oauth_test_utils import publish_oauth_credentials
from tests.test_mcp_oauth import (
    _ACME_DOCUMENT_URL,
    _LEGACY_REGISTRATION,
    _authorized_client_id,
    _expired_token,
    _MovableAuthorizationServerDiscoveryClient,
    _runtime_paths,
    _serve_movable_discovery,
    _serve_refresh,
    _stored_mcp_client,
)
from tests.test_mcp_oauth import (
    _allow_example_test_dns as _allow_example_test_dns,  # noqa: PLC0414 - pytest fixture
)
from tests.test_mcp_oauth import (
    _clear_discovery_cache as _clear_discovery_cache,  # noqa: PLC0414 - pytest fixture
)

if TYPE_CHECKING:
    from pathlib import Path

    from mindroom.oauth.providers import OAuthProvider


def _provider(mode: Literal["auto", "dcr", "cimd"]) -> OAuthProvider:
    return mcp_oauth_provider(
        "demo",
        MCPServerConfig(
            transport="streamable-http",
            url="https://mcp.example.test/mcp",
            auth=MCPOAuthConfig(type="oauth", client_registration=mode),
        ),
    )


@pytest.mark.parametrize(
    ("options", "error"),
    [
        ({"client_registration": "cimd", "discovery": "manual"}, "requires discovery: auto"),
        (
            {"client_registration": "cimd", "token_endpoint_auth_method": "client_secret_basic"},
            "token_endpoint_auth_method: none",
        ),
        (
            {"client_registration": "cimd", "dynamic_client_registration": False},
            "requires dynamic_client_registration: true",
        ),
        (
            {"client_registration": "dcr", "dynamic_client_registration": False},
            "requires dynamic_client_registration: true",
        ),
    ],
)
def test_registration_preference_rejects_incompatible_settings(options: dict[str, object], error: str) -> None:
    """Never accept a mode whose requirements contradict the server configuration."""
    with pytest.raises(ValidationError, match=error):
        MCPOAuthConfig.model_validate({"type": "oauth", **options})


@pytest.mark.asyncio
@pytest.mark.parametrize("legacy", [False, True], ids=["current-registration", "legacy-registration"])
async def test_switch_registration_between_dcr_and_cimd(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    legacy: bool,
) -> None:
    """The existing client changes modes on the same token endpoint, and CIMD never POSTs."""
    paths = _runtime_paths(tmp_path, MINDROOM_PUBLIC_URL="https://acme.mindroom.chat")
    _serve_movable_discovery(monkeypatch, supports_client_id_metadata_document=True)
    posts = _MovableAuthorizationServerDiscoveryClient.posts
    if legacy:
        get_runtime_credentials_manager(paths).save_credentials("mcp_demo_oauth_client", _LEGACY_REGISTRATION)
    else:
        assert await _authorized_client_id(_provider("auto"), paths) == "client-of-auth.example.test"
    post_count = len(posts)

    cimd = _provider("cimd")
    assert await _authorized_client_id(cimd, paths) == _ACME_DOCUMENT_URL
    assert await _authorized_client_id(cimd, paths) == _ACME_DOCUMENT_URL
    assert len(posts) == post_count
    document = client_id_metadata_document(cimd, paths)
    assert document is not None
    assert document["client_id"] == _ACME_DOCUMENT_URL
    assert await _authorized_client_id(_provider("dcr"), paths) == "client-of-auth.example.test"
    assert len(posts) == post_count + 1
    assert client_id_metadata_document(cimd, paths) is None


@pytest.mark.asyncio
async def test_auto_reuses_stored_cimd_client_on_unchanged_token_endpoint(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Returning to auto keeps the existing CIMD client even when DCR is available."""
    paths = _runtime_paths(tmp_path, MINDROOM_PUBLIC_URL="https://acme.mindroom.chat")
    _serve_movable_discovery(monkeypatch, supports_registration=True, supports_client_id_metadata_document=True)
    assert await _authorized_client_id(_provider("cimd"), paths) == _ACME_DOCUMENT_URL
    registration = _stored_mcp_client(paths)

    assert await _authorized_client_id(_provider("auto"), paths) == _ACME_DOCUMENT_URL
    assert _stored_mcp_client(paths) == registration
    assert _MovableAuthorizationServerDiscoveryClient.posts == []


@pytest.mark.asyncio
async def test_expiring_dcr_grant_keeps_its_client_until_cimd_connection_setup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A new registration preference cannot send an existing refresh grant under a different client ID."""
    paths = _runtime_paths(tmp_path, MINDROOM_PUBLIC_URL="https://acme.mindroom.chat")
    _serve_movable_discovery(monkeypatch, supports_client_id_metadata_document=True)
    dcr = _provider("auto")
    client_id = await _authorized_client_id(dcr, paths)
    assert client_id == "client-of-auth.example.test"
    credentials = _expired_token(client_id)
    manager = get_runtime_credentials_manager(paths)
    publish_oauth_credentials(dcr, credentials, credentials_manager=manager, worker_target=None)
    registration = _stored_mcp_client(paths)
    grants = _serve_refresh(monkeypatch)

    cimd = _provider("cimd")
    context = resolve_oauth_credential_context(cimd, paths, manager, None)
    refreshed = await refresh_oauth_credentials(context)
    assert refreshed is not None
    assert refreshed["token"] == "refreshed-token"  # noqa: S105
    assert grants == [client_id]
    assert _stored_mcp_client(paths) == registration

    assert await _authorized_client_id(cimd, paths) == _ACME_DOCUMENT_URL
    with pytest.raises(OAuthProviderError, match="OAuth refresh grant belongs to a different client") as exc_info:
        await cimd.refresh_token_data(credentials, paths)
    assert type(exc_info.value) is OAuthProviderError  # A local mismatch is not a terminal rejection by the server.
    assert grants == [client_id]
    assert len(_MovableAuthorizationServerDiscoveryClient.posts) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("mode", "public_url", "registration", "document", "error"),
    [
        ("cimd", "https://acme.mindroom.chat", True, False, "requires CIMD"),
        ("cimd", "", True, True, "requires CIMD"),
        ("cimd", "http://localhost:8765", True, True, "requires CIMD"),
        ("dcr", "https://acme.mindroom.chat", False, True, "no registration endpoint"),
    ],
)
async def test_required_mode_never_falls_back(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mode: Literal["cimd", "dcr"],
    public_url: str,
    *,
    registration: bool,
    document: bool,
    error: str,
) -> None:
    """Explain the missing registration capability and leave storage untouched."""
    paths = _runtime_paths(tmp_path, MINDROOM_PUBLIC_URL=public_url)
    _serve_movable_discovery(
        monkeypatch,
        supports_registration=registration,
        supports_client_id_metadata_document=document,
    )
    provider = _provider(mode)
    bootstrap = provider.runtime_bootstrapper
    assert isinstance(bootstrap, OAuthRuntimeBootstrapper)
    assert bootstrap.can_attempt_client_setup(paths, True) is public_url.startswith("https://")
    with pytest.raises(OAuthClientSetupUnavailableError, match=error) as failed:
        await _authorized_client_id(provider, paths)
    assert "configure a custom OAuth client" in str(failed.value)
    assert _MovableAuthorizationServerDiscoveryClient.posts == []
    assert provider.client_config_resolution(paths) is None


@pytest.mark.asyncio
async def test_required_dcr_without_endpoint_does_not_bind_legacy_client(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """New connections must reject missing DCR metadata without changing the existing registration."""
    paths = _runtime_paths(tmp_path)
    _serve_movable_discovery(monkeypatch, supports_registration=False)
    get_runtime_credentials_manager(paths).save_credentials("mcp_demo_oauth_client", _LEGACY_REGISTRATION)

    with pytest.raises(
        OAuthClientSetupUnavailableError,
        match=r"requires dynamic client registration \(DCR\), but no registration endpoint is available",
    ):
        await _authorized_client_id(_provider("dcr"), paths)

    assert _stored_mcp_client(paths) == _LEGACY_REGISTRATION
    assert _MovableAuthorizationServerDiscoveryClient.posts == []


@pytest.mark.asyncio
@pytest.mark.parametrize(("for_refresh", "has_endpoint"), [(True, False), (False, True)], ids=["refresh", "setup"])
async def test_required_dcr_binds_legacy_client_on_refresh_or_when_endpoint_exists(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    for_refresh: bool,
    has_endpoint: bool,
) -> None:
    """Refresh or valid setup binds the endpoint without re-registering the legacy client."""
    paths = _runtime_paths(tmp_path)
    _serve_movable_discovery(monkeypatch, supports_registration=has_endpoint)
    get_runtime_credentials_manager(paths).save_credentials("mcp_demo_oauth_client", _LEGACY_REGISTRATION)

    endpoints = await _provider("dcr").runtime_endpoints(paths, for_refresh=for_refresh)

    assert _stored_mcp_client(paths) == {
        **_LEGACY_REGISTRATION,
        OAUTH_DYNAMIC_CLIENT_REGISTERED_TOKEN_URL_KEY: endpoints.token_url,
    }
    assert _MovableAuthorizationServerDiscoveryClient.posts == []


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["cimd", "dcr"])
async def test_explicit_registration_mode_never_overwrites_an_operator_client(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mode: Literal["cimd", "dcr"],
) -> None:
    """Even unavailable automatic registration methods leave an operator client in charge."""
    paths = _runtime_paths(tmp_path)
    _serve_movable_discovery(monkeypatch, supports_registration=False)
    operator = {"client_id": "operator-client-id"}
    get_runtime_credentials_manager(paths).save_credentials("mcp_demo_oauth_client", operator)
    assert await _authorized_client_id(_provider(mode), paths) == operator["client_id"]
    assert _stored_mcp_client(paths) == operator
    assert _MovableAuthorizationServerDiscoveryClient.posts == []


@pytest.mark.parametrize("advertises_cimd", [False, True], ids=["unsupported", "no-public-url"])
def test_connect_explains_why_required_cimd_is_unavailable(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    advertises_cimd: bool,
) -> None:
    """Dashboard Connect explains why setup failed and how to configure a custom client."""
    public_url = "" if advertises_cimd else "https://acme.mindroom.chat"
    paths = _api_runtime_paths(tmp_path, {"MINDROOM_PUBLIC_URL": public_url})
    payload = _mcp_oauth_config_payload()
    payload["mcp_servers"]["demo"]["auth"] = {"type": "oauth", "client_registration": "cimd"}
    app = _make_test_app(paths, payload)
    _serve_movable_discovery(monkeypatch, supports_client_id_metadata_document=advertises_cimd)
    with TestClient(app, base_url=public_url or "http://localhost") as client:
        login_with_api_key(client)
        response = client.post("/api/oauth/mcp_demo/connect?agent_name=general")
    assert response.status_code == 503
    detail = response.json()["detail"]
    assert "requires CIMD" in detail
    assert "configure a custom OAuth client" in detail
    assert (
        "set MINDROOM_PUBLIC_URL" if advertises_cimd else "does not advertise client_id_metadata_document_supported"
    ) in detail
    assert _MovableAuthorizationServerDiscoveryClient.posts == []


def test_connect_explains_when_required_dcr_endpoint_is_missing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Dashboard Connect retains the reason explicit DCR could not set up a client."""
    public_url = "https://demo.mindroom.chat"
    paths = _api_runtime_paths(tmp_path, {"MINDROOM_PUBLIC_URL": public_url})
    payload = _mcp_oauth_config_payload()
    payload["mcp_servers"]["demo"]["auth"] = {"type": "oauth", "client_registration": "dcr"}
    app = _make_test_app(paths, payload)
    _serve_movable_discovery(monkeypatch, supports_registration=False)
    with TestClient(app, base_url=public_url) as client:
        login_with_api_key(client)
        response = client.post("/api/oauth/mcp_demo/connect?agent_name=general")
    assert response.status_code == 503
    detail = response.json()["detail"]
    assert "no registration endpoint is available" in detail
    assert "configure a custom OAuth client" in detail
    assert _MovableAuthorizationServerDiscoveryClient.posts == []
