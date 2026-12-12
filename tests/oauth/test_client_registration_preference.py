"""MCP OAuth registration preferences through discovery and the actual credential store."""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from mindroom.credentials.manager import get_runtime_credentials_manager
from mindroom.mcp.config import MCPOAuthConfig, MCPServerConfig
from mindroom.mcp.oauth import mcp_oauth_provider
from mindroom.oauth.discovery import client_id_metadata_document
from mindroom.oauth.providers import OAuthProviderError, OAuthRuntimeBootstrapper
from tests.api.test_oauth_api import _make_test_app, _mcp_oauth_config_payload, login_with_api_key
from tests.api.test_oauth_api import _runtime_paths as _api_runtime_paths
from tests.test_mcp_oauth import (
    _ACME_DOCUMENT_URL,
    _LEGACY_REGISTRATION,
    _authorized_client_id,
    _MovableAuthorizationServerDiscoveryClient,
    _runtime_paths,
    _serve_movable_discovery,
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
    with pytest.raises(OAuthProviderError, match=error):
        await _authorized_client_id(provider, paths)
    assert _MovableAuthorizationServerDiscoveryClient.posts == []
    assert provider.client_config_resolution(paths) is None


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
    """Connect surfaces an actionable 503 instead of turning it into a generic provider error."""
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
    assert (
        "set MINDROOM_PUBLIC_URL" if advertises_cimd else "does not advertise client_id_metadata_document_supported"
    ) in detail
    assert _MovableAuthorizationServerDiscoveryClient.posts == []
