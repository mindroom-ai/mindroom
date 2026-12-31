"""Tests for OAuth-backed MCP provider registration."""

from __future__ import annotations

import asyncio
import subprocess
import sys
from dataclasses import replace
from typing import TYPE_CHECKING, Any, ClassVar
from urllib.parse import parse_qs, urlparse

import pytest
from structlog.testing import capture_logs

from mindroom.config.runtime import validate_config_with_runtime
from mindroom.constants import resolve_runtime_paths
from mindroom.credentials.manager import (
    get_runtime_credentials_manager,
    save_scoped_credentials,
    scoped_credentials_path,
)
from mindroom.credentials.policy import (
    OAUTH_DYNAMIC_CLIENT_REGISTERED_REDIRECT_URI_KEY,
    OAUTH_DYNAMIC_CLIENT_REGISTERED_TOKEN_URL_KEY,
    RUNTIME_BOOTSTRAPPED_CLIENT_CONFIG_KEY,
    CredentialPlacement,
    credential_service_policy,
)
from mindroom.mcp.config import MCPServerConfig
from mindroom.mcp.oauth import (
    _mcp_oauth_provider_is_configured,
    _oauth_discovery_config,
    mcp_oauth_provider,
    mcp_oauth_provider_id,
)
from mindroom.oauth.credential_lifecycle import (
    load_oauth_credentials_snapshot,
    refresh_oauth_credentials,
    resolve_oauth_credential_context,
)
from mindroom.oauth.discovery import (
    _DISCOVERY_CACHE,
    _DYNAMIC_CLIENT_REGISTRATION_LOCKS,
    _discover_metadata,
    client_id_metadata_document,
)
from mindroom.oauth.providers import (
    OAuthCallbackRefusedError,
    OAuthClientRegistrationRefusedError,
    OAuthProvider,
    OAuthProviderError,
    OAuthRefreshRejectedError,
)
from mindroom.tool_system.plugins import config_plugins
from mindroom.tool_system.worker_routing import ToolExecutionIdentity, WorkerScope, resolve_worker_target
from tests.oauth_test_utils import oauth_authorization_url, publish_oauth_credentials

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping
    from pathlib import Path

    from mindroom.constants import RuntimePaths


def _runtime_paths(tmp_path: Path, **process_env: str) -> RuntimePaths:
    return resolve_runtime_paths(config_path=tmp_path / "config.yaml", storage_path=tmp_path, process_env=process_env)


@pytest.fixture(autouse=True)
def _clear_discovery_cache() -> None:
    _DISCOVERY_CACHE.clear()
    _DYNAMIC_CLIENT_REGISTRATION_LOCKS.clear()


@pytest.fixture(autouse=True)
def _allow_example_test_dns(monkeypatch: pytest.MonkeyPatch) -> None:
    """Resolve fake public OAuth hostnames through the shared server-fetch validator."""
    monkeypatch.setattr(
        "mindroom.outbound_http.server_fetch.socket.getaddrinfo",
        lambda *_args, **_kwargs: [(0, 0, 0, "", ("93.184.216.34", 0))],
    )


def test_mcp_registry_import_does_not_cycle_in_fresh_interpreter() -> None:
    """Importing the MCP registry first should not trigger OAuth registry cycles."""
    subprocess.run(
        [
            sys.executable,
            "-c",
            "from mindroom.mcp.registry import mcp_tool_entries; print(mcp_tool_entries is not None)",
        ],
        check=True,
        capture_output=True,
        text=True,
    )


def test_mcp_oauth_helpers_reject_non_oauth_server_consistently() -> None:
    """Both MCP OAuth entry points should use the same precondition error type."""
    server_config = MCPServerConfig(transport="streamable-http", url="https://mcp.example.test")

    with pytest.raises(ValueError, match="not OAuth-backed"):
        _oauth_discovery_config(server_config)
    with pytest.raises(ValueError, match="not OAuth-backed"):
        mcp_oauth_provider("example", server_config)


def test_mcp_oauth_provider_lookup_ignores_disabled_shadow_server() -> None:
    """Reset retirement must select the enabled server that owns the live OAuth session."""
    base = _oauth_mcp_server_config()
    assert base.auth is not None
    auth = base.auth.model_copy(update={"provider_id": "shared-provider"})
    disabled = base.model_copy(update={"enabled": False, "auth": auth})
    enabled = base.model_copy(update={"auth": auth})

    assert _mcp_oauth_provider_is_configured(
        {"disabled": disabled, "enabled": enabled},
        "shared-provider",
    )


def _oauth_mcp_server_config() -> MCPServerConfig:
    return MCPServerConfig(
        transport="streamable-http",
        url="https://mcp.example.test/mcp",
        tool_prefix="example",
        auth={
            "type": "oauth",
            "display_name": "Example MCP",
            "resource": "https://mcp.example.test/mcp",
            "discovery": "manual",
            "authorization_url": "https://auth.example.test/authorize",
            "token_url": "https://auth.example.test/token",
            "scopes": [],
            "extra_auth_params": {"audience": "example"},
            "extra_token_params": {"resource": "https://mcp.example.test/mcp"},
        },
    )


def _auto_oauth_mcp_server_config(*, dynamic_client_registration: bool = True) -> MCPServerConfig:
    return MCPServerConfig(
        transport="streamable-http",
        url="https://mcp.example.test/mcp",
        tool_prefix="example",
        auth={
            "type": "oauth",
            "display_name": "Example MCP",
            "resource": "https://mcp.example.test/mcp",
            "discovery": "auto",
            "scopes": ["mcp.read"],
            "extra_auth_params": {"audience": "example"},
            "extra_token_params": {"resource": "https://mcp.example.test/mcp"},
            "dynamic_client_registration": dynamic_client_registration,
        },
    )


class _FakeDiscoveryResponse:
    def __init__(self, payload: dict[str, Any], status_code: int = 200) -> None:
        self.payload = payload
        self.status_code = status_code

    def json(self) -> dict[str, Any]:
        return self.payload

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            msg = f"HTTP {self.status_code}"
            raise RuntimeError(msg)


class _FakeDiscoveryClient:
    gets: ClassVar[list[str]] = []
    posts: ClassVar[list[tuple[str, dict[str, Any]]]] = []

    def __init__(self, *args: object, **kwargs: object) -> None:
        del args, kwargs

    async def __aenter__(self) -> _FakeDiscoveryClient:
        return self

    async def __aexit__(self, *_args: object) -> None:
        return None

    async def get(self, url: str, *, headers: Mapping[str, str] | None = None) -> _FakeDiscoveryResponse:
        del headers
        self.gets.append(url)
        if url == "https://mcp.example.test/.well-known/oauth-protected-resource":
            return _FakeDiscoveryResponse({}, status_code=404)
        if url == "https://mcp.example.test/.well-known/oauth-protected-resource/mcp":
            return _FakeDiscoveryResponse({"authorization_servers": ["https://auth.example.test/issuer"]})
        if url == "https://auth.example.test/.well-known/oauth-authorization-server/issuer":
            return _FakeDiscoveryResponse(
                {
                    "issuer": "https://auth.example.test/issuer",
                    "authorization_endpoint": "https://auth.example.test/authorize",
                    "token_endpoint": "https://auth.example.test/token",
                    "registration_endpoint": "https://auth.example.test/register",
                    "token_endpoint_auth_methods_supported": ["none"],
                    "code_challenge_methods_supported": ["S256"],
                },
            )
        return _FakeDiscoveryResponse({}, status_code=404)

    async def post(
        self,
        url: str,
        *,
        json: dict[str, Any],
        headers: Mapping[str, str] | None = None,
    ) -> _FakeDiscoveryResponse:
        del headers
        self.posts.append((url, json))
        assert url == "https://auth.example.test/register"
        return _FakeDiscoveryResponse(
            {
                "client_id": "registered-client-id",
                "client_id_issued_at": 123,
                "redirect_uris": ["http://localhost:8765/api/oauth/mcp_demo/callback"],
                "registration_client_uri": "https://auth.example.test/register/registered-client-id",
                "registration_access_token": "registration-token",
                "token_endpoint_auth_method": "none",
            },
            status_code=201,
        )


class _InvalidJsonDiscoveryResponse(_FakeDiscoveryResponse):
    def __init__(self) -> None:
        super().__init__({})

    def json(self) -> dict[str, Any]:
        msg = "invalid json"
        raise ValueError(msg)


class _MovableAuthorizationServerDiscoveryClient(_FakeDiscoveryClient):
    """Serve protected-resource metadata whose authorization server the MCP server can move."""

    authorization_server: ClassVar[str] = "https://auth.example.test"
    supports_registration: ClassVar[bool] = False
    supports_client_id_metadata_document: ClassVar[bool] = False
    refusal_status: ClassVar[int | None] = None

    async def get(self, url: str, *, headers: Mapping[str, str] | None = None) -> _FakeDiscoveryResponse:
        del headers
        if url == "https://mcp.example.test/.well-known/oauth-protected-resource/mcp":
            return _FakeDiscoveryResponse({"authorization_servers": [self.authorization_server]})
        if url == f"{self.authorization_server}/.well-known/oauth-authorization-server":
            metadata = {
                "issuer": self.authorization_server,
                "authorization_endpoint": f"{self.authorization_server}/authorize",
                "token_endpoint": f"{self.authorization_server}/token",
                "token_endpoint_auth_methods_supported": ["none"],
                "code_challenge_methods_supported": ["S256"],
            }
            if self.supports_registration:
                metadata["registration_endpoint"] = f"{self.authorization_server}/register"
            if self.supports_client_id_metadata_document:
                metadata["client_id_metadata_document_supported"] = True
            return _FakeDiscoveryResponse(metadata)
        return _FakeDiscoveryResponse({}, status_code=404)

    async def post(
        self,
        url: str,
        *,
        json: dict[str, Any],
        headers: Mapping[str, str] | None = None,
    ) -> _FakeDiscoveryResponse:
        del headers
        self.posts.append((url, json))
        assert url == f"{self.authorization_server}/register"
        if self.refusal_status is not None:
            return _FakeDiscoveryResponse({"error": "invalid_redirect_uri"}, status_code=self.refusal_status)
        return _FakeDiscoveryResponse(
            {"client_id": f"client-of-{urlparse(url).netloc}", "redirect_uris": json["redirect_uris"]},
            status_code=201,
        )


def _serve_movable_discovery(
    monkeypatch: pytest.MonkeyPatch,
    *,
    supports_registration: bool = True,
    supports_client_id_metadata_document: bool = False,
) -> None:
    """Serve discovery from `_MovableAuthorizationServerDiscoveryClient` with no posts yet."""
    monkeypatch.setattr("mindroom.oauth.discovery.httpx.AsyncClient", _MovableAuthorizationServerDiscoveryClient)
    monkeypatch.setattr(_MovableAuthorizationServerDiscoveryClient, "supports_registration", supports_registration)
    monkeypatch.setattr(
        _MovableAuthorizationServerDiscoveryClient,
        "supports_client_id_metadata_document",
        supports_client_id_metadata_document,
    )
    monkeypatch.setattr(_MovableAuthorizationServerDiscoveryClient, "posts", [])


class _UnexpectedTokenClient:
    def __init__(self, **_kwargs: object) -> None:
        pytest.fail("no token request may be sent after the token endpoint changed")


def test_mcp_oauth_provider_defaults_to_mcp_server_provider_id() -> None:
    """Generated MCP OAuth providers use deterministic services and follow the agent credential scope."""
    provider = mcp_oauth_provider("demo", _oauth_mcp_server_config())

    assert provider.id == "mcp_demo"
    assert provider.display_name == "Example MCP"
    assert provider.authorization_url == "https://auth.example.test/authorize"
    assert provider.token_url == "https://auth.example.test/token"  # noqa: S105
    assert provider.scopes == ()
    assert provider.credential_service == "mcp_demo_oauth"
    assert provider.tool_config_service is None
    assert provider.client_config_services == ("mcp_demo_oauth_client",)
    assert provider.token_endpoint_auth_method == "none"  # noqa: S105
    assert provider.pkce_code_challenge_method == "S256"
    assert provider.extra_auth_params == {"audience": "example"}
    assert provider.extra_token_params == {"resource": "https://mcp.example.test/mcp"}
    assert provider.requester_scoped_credentials is False


def test_custom_mcp_oauth_provider_id_keeps_generated_credential_services_mcp_scoped() -> None:
    """Custom generated provider ids still use MCP-prefixed credential service names."""
    config = _oauth_mcp_server_config().model_copy(
        update={"auth": _oauth_mcp_server_config().auth.model_copy(update={"provider_id": "custom"})},
    )
    provider = mcp_oauth_provider("demo", config)

    assert provider.credential_service == "mcp_custom_oauth"
    assert provider.client_config_services == ("mcp_custom_oauth_client",)
    assert (
        credential_service_policy(provider.credential_service, "user_agent").placement is CredentialPlacement.REQUESTER
    )


def test_load_oauth_providers_includes_mcp_oauth_provider(tmp_path: Path) -> None:
    """The generic OAuth routes should see providers generated from MCP config."""
    runtime_paths = _runtime_paths(tmp_path)
    config = validate_config_with_runtime(
        {
            "mcp_servers": {
                "demo": _oauth_mcp_server_config().model_dump(exclude_none=True),
            },
        },
        runtime_paths,
    )
    providers = config_plugins(config, runtime_paths).oauth_providers

    assert "mcp_demo" in providers
    assert providers["mcp_demo"].credential_service == "mcp_demo_oauth"


@pytest.mark.asyncio
async def test_mcp_oauth_provider_discovers_metadata_and_registers_public_client(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Auto-discovered MCP OAuth should lazily register and persist a public client."""
    runtime_paths = _runtime_paths(tmp_path)
    _FakeDiscoveryClient.gets = []
    _FakeDiscoveryClient.posts = []
    monkeypatch.setattr("mindroom.oauth.discovery.httpx.AsyncClient", _FakeDiscoveryClient)
    provider = mcp_oauth_provider("demo", _auto_oauth_mcp_server_config())
    code_verifier = provider.issue_pkce_code_verifier()
    assert code_verifier is not None

    auth_url = await oauth_authorization_url(
        provider,
        runtime_paths,
        state="state-token",
        code_verifier=code_verifier,
    )

    params = parse_qs(urlparse(auth_url).query)
    assert urlparse(auth_url).scheme == "https"
    assert urlparse(auth_url).netloc == "auth.example.test"
    assert urlparse(auth_url).path == "/authorize"
    assert params["client_id"] == ["registered-client-id"]
    assert params["scope"] == ["mcp.read"]
    assert params["audience"] == ["example"]
    assert params["code_challenge_method"] == ["S256"]
    assert _FakeDiscoveryClient.gets == [
        "https://mcp.example.test/.well-known/oauth-protected-resource",
        "https://mcp.example.test/.well-known/oauth-protected-resource/mcp",
        "https://auth.example.test/.well-known/oauth-authorization-server/issuer",
    ]
    assert _FakeDiscoveryClient.posts == [
        (
            "https://auth.example.test/register",
            {
                "client_name": "MindRoom",
                "redirect_uris": ["http://localhost:8765/api/oauth/mcp_demo/callback"],
                "grant_types": ["authorization_code", "refresh_token"],
                "response_types": ["code"],
                "token_endpoint_auth_method": "none",
                "scope": "mcp.read",
            },
        ),
    ]
    stored_client = get_runtime_credentials_manager(runtime_paths).load_credentials("mcp_demo_oauth_client")
    assert stored_client == {
        "client_id": "registered-client-id",
        "redirect_uri": "http://localhost:8765/api/oauth/mcp_demo/callback",
        OAUTH_DYNAMIC_CLIENT_REGISTERED_REDIRECT_URI_KEY: "http://localhost:8765/api/oauth/mcp_demo/callback",
        OAUTH_DYNAMIC_CLIENT_REGISTERED_TOKEN_URL_KEY: "https://auth.example.test/token",
        "client_id_issued_at": 123,
        "registration_client_uri": "https://auth.example.test/register/registered-client-id",
        "registration_access_token": "registration-token",
        "token_endpoint_auth_method": "none",
        "_source": "oauth_dynamic_client_registration",
        "_oauth_provider": "mcp_demo",
        RUNTIME_BOOTSTRAPPED_CLIENT_CONFIG_KEY: True,
    }


@pytest.mark.asyncio
async def test_mcp_oauth_discovery_skips_optional_invalid_json_metadata(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Bad optional metadata candidates should not abort discovery before later valid candidates."""
    runtime_paths = _runtime_paths(tmp_path)

    class _InvalidFirstDiscoveryClient(_FakeDiscoveryClient):
        async def get(self, url: str, *, headers: Mapping[str, str] | None = None) -> _FakeDiscoveryResponse:
            if url == "https://mcp.example.test/.well-known/oauth-protected-resource":
                _FakeDiscoveryClient.gets.append(url)
                return _InvalidJsonDiscoveryResponse()
            return await super().get(url, headers=headers)

    _FakeDiscoveryClient.gets = []
    _FakeDiscoveryClient.posts = []
    monkeypatch.setattr("mindroom.oauth.discovery.httpx.AsyncClient", _InvalidFirstDiscoveryClient)
    provider = mcp_oauth_provider("demo", _auto_oauth_mcp_server_config())
    code_verifier = provider.issue_pkce_code_verifier()
    assert code_verifier is not None

    auth_url = await oauth_authorization_url(
        provider,
        runtime_paths,
        state="state-token",
        code_verifier=code_verifier,
    )

    assert urlparse(auth_url).netloc == "auth.example.test"
    assert _FakeDiscoveryClient.gets[:2] == [
        "https://mcp.example.test/.well-known/oauth-protected-resource",
        "https://mcp.example.test/.well-known/oauth-protected-resource/mcp",
    ]


@pytest.mark.asyncio
async def test_mcp_oauth_metadata_cache_includes_runtime_discovery_policy(tmp_path: Path) -> None:
    """Metadata cached under permissive discovery settings must not bypass stricter runtime checks."""
    permissive_paths = _runtime_paths(tmp_path, MINDROOM_MCP_OAUTH_ALLOW_INSECURE_DISCOVERY="true")
    strict_paths = _runtime_paths(tmp_path)
    server_config = MCPServerConfig(
        transport="streamable-http",
        url="https://mcp.example.test/mcp",
        auth={
            "type": "oauth",
            "discovery": "manual",
            "authorization_url": "http://auth.example.test/authorize",
            "token_url": "http://auth.example.test/token",
        },
    )

    metadata = await _discover_metadata(_oauth_discovery_config(server_config), permissive_paths)
    assert metadata.authorization_url == "http://auth.example.test/authorize"

    with pytest.raises(OAuthProviderError, match="requires HTTPS URL"):
        await _discover_metadata(_oauth_discovery_config(server_config), strict_paths)


@pytest.mark.asyncio
async def test_mcp_oauth_dynamic_client_registration_is_serialized(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Concurrent authorization starts should not double-register the same OAuth client."""
    runtime_paths = _runtime_paths(tmp_path)
    first_post_started = asyncio.Event()
    release_first_post = asyncio.Event()

    class _SlowRegistrationDiscoveryClient(_FakeDiscoveryClient):
        async def post(
            self,
            url: str,
            *,
            json: dict[str, Any],
            headers: Mapping[str, str] | None = None,
        ) -> _FakeDiscoveryResponse:
            del headers
            _FakeDiscoveryClient.posts.append((url, json))
            if len(_FakeDiscoveryClient.posts) == 1:
                first_post_started.set()
                await release_first_post.wait()
            assert url == "https://auth.example.test/register"
            return _FakeDiscoveryResponse(
                {
                    "client_id": "registered-client-id",
                    "client_id_issued_at": 123,
                    "redirect_uris": ["http://localhost:8765/api/oauth/mcp_demo/callback"],
                    "token_endpoint_auth_method": "none",
                },
                status_code=201,
            )

    _FakeDiscoveryClient.gets = []
    _FakeDiscoveryClient.posts = []
    monkeypatch.setattr("mindroom.oauth.discovery.httpx.AsyncClient", _SlowRegistrationDiscoveryClient)
    provider = mcp_oauth_provider("demo", _auto_oauth_mcp_server_config())
    first_verifier = provider.issue_pkce_code_verifier()
    second_verifier = provider.issue_pkce_code_verifier()
    assert first_verifier is not None
    assert second_verifier is not None

    first_call = asyncio.create_task(
        oauth_authorization_url(
            provider,
            runtime_paths,
            state="first-state",
            code_verifier=first_verifier,
        ),
    )
    await first_post_started.wait()
    second_call = asyncio.create_task(
        oauth_authorization_url(
            provider,
            runtime_paths,
            state="second-state",
            code_verifier=second_verifier,
        ),
    )
    await asyncio.sleep(0)
    assert len(_FakeDiscoveryClient.posts) == 1

    release_first_post.set()
    first_url, second_url = await asyncio.gather(first_call, second_call)

    assert parse_qs(urlparse(first_url).query)["client_id"] == ["registered-client-id"]
    assert parse_qs(urlparse(second_url).query)["client_id"] == ["registered-client-id"]
    assert len(_FakeDiscoveryClient.posts) == 1


@pytest.mark.asyncio
async def test_mcp_oauth_discovery_rejects_hostname_resolving_to_private_address(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Discovery must not allow DNS names that resolve to private-network targets."""
    runtime_paths = _runtime_paths(tmp_path)
    monkeypatch.setattr(
        "mindroom.outbound_http.server_fetch.socket.getaddrinfo",
        lambda *_args, **_kwargs: [(0, 0, 0, "", ("10.0.0.5", 0))],
    )
    to_thread_calls = 0

    async def fake_to_thread(
        func: Callable[..., tuple[object, ...]],
        *args: object,
        **kwargs: object,
    ) -> tuple[object, ...]:
        nonlocal to_thread_calls
        to_thread_calls += 1
        return func(*args, **kwargs)

    monkeypatch.setattr("mindroom.oauth.discovery.asyncio.to_thread", fake_to_thread)
    provider = mcp_oauth_provider("demo", _auto_oauth_mcp_server_config())
    code_verifier = provider.issue_pkce_code_verifier()
    assert code_verifier is not None

    with pytest.raises(OAuthProviderError, match="refused unsafe URL"):
        await oauth_authorization_url(
            provider,
            runtime_paths,
            state="state-token",
            code_verifier=code_verifier,
        )
    assert to_thread_calls == 1


@pytest.mark.asyncio
async def test_mcp_oauth_discovery_rejects_metadata_hostname(tmp_path: Path) -> None:
    """Discovery must reject cloud metadata hostnames through the shared validator."""
    runtime_paths = _runtime_paths(tmp_path)
    server_config = MCPServerConfig(
        transport="streamable-http",
        url="https://mcp.example.test/mcp",
        auth={
            "type": "oauth",
            "discovery": "manual",
            "authorization_url": "https://metadata.google.internal/authorize",
            "token_url": "https://auth.example.test/token",
        },
    )

    with pytest.raises(OAuthProviderError, match="refused unsafe URL"):
        await _discover_metadata(_oauth_discovery_config(server_config), runtime_paths)


def test_oauth_provider_allows_public_clients_without_secret_and_empty_scopes(tmp_path: Path) -> None:
    """Public OAuth clients can be configured with a client ID and no client secret."""
    runtime_paths = _runtime_paths(tmp_path)
    manager = get_runtime_credentials_manager(runtime_paths)
    manager.save_credentials(
        "mcp_demo_oauth_client",
        {
            "client_id": "public-client-id",
            "redirect_uri": "http://localhost:8765/api/oauth/mcp_demo/callback",
        },
    )
    provider = mcp_oauth_provider("demo", _oauth_mcp_server_config())

    client_config = provider.client_config(runtime_paths)

    assert client_config is not None
    assert client_config.client_id == "public-client-id"
    assert client_config.client_secret is None
    assert client_config.redirect_uri == "http://localhost:8765/api/oauth/mcp_demo/callback"


@pytest.mark.asyncio
async def test_oauth_provider_still_requires_confidential_client_secret(tmp_path: Path) -> None:
    """Existing confidential-client providers must keep requiring a client secret."""
    runtime_paths = _runtime_paths(tmp_path)
    manager = get_runtime_credentials_manager(runtime_paths)
    manager.save_credentials("example_oauth_client", {"client_id": "client-without-secret"})
    provider = OAuthProvider(
        id="example",
        display_name="Example",
        authorization_url="https://auth.example.test/authorize",
        token_url="https://auth.example.test/token",  # noqa: S106
        scopes=("example.read",),
        credential_service="example_oauth",
        client_config_services=("example_oauth_client",),
    )

    with pytest.raises(OAuthProviderError, match="client_id and client_secret"):
        await provider.require_client_config_async(runtime_paths)


_LOCAL_CALLBACK = "http://localhost:8765/api/oauth/mcp_demo/callback"
# A dynamic registration stored before MindRoom recorded the token endpoint it belongs to.
_LEGACY_REGISTRATION = {
    "client_id": "legacy-client-id",
    "redirect_uri": _LOCAL_CALLBACK,
    OAUTH_DYNAMIC_CLIENT_REGISTERED_REDIRECT_URI_KEY: _LOCAL_CALLBACK,
    "_source": "oauth_dynamic_client_registration",
    "_oauth_provider": "mcp_demo",
    RUNTIME_BOOTSTRAPPED_CLIENT_CONFIG_KEY: True,
}


async def _authorized_client_id(provider: OAuthProvider, runtime_paths: RuntimePaths) -> str:
    _DISCOVERY_CACHE.clear()
    auth_url = await oauth_authorization_url(
        provider,
        runtime_paths,
        state="state-token",
        code_verifier=provider.issue_pkce_code_verifier(),
    )
    return parse_qs(urlparse(auth_url).query)["client_id"][0]


def _stored_mcp_client(runtime_paths: RuntimePaths) -> dict[str, Any]:
    stored = get_runtime_credentials_manager(runtime_paths).load_credentials("mcp_demo_oauth_client")
    assert stored is not None
    return stored


@pytest.mark.asyncio
async def test_mcp_oauth_reregisters_dynamic_client_when_token_endpoint_moves(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A registration issued by one authorization server is never presented to another one."""
    runtime_paths = _runtime_paths(tmp_path)
    _serve_movable_discovery(monkeypatch)
    provider = mcp_oauth_provider("demo", _auto_oauth_mcp_server_config())

    assert await _authorized_client_id(provider, runtime_paths) == "client-of-auth.example.test"
    assert await _authorized_client_id(provider, runtime_paths) == "client-of-auth.example.test"
    monkeypatch.setattr(
        _MovableAuthorizationServerDiscoveryClient,
        "authorization_server",
        "https://moved.example.test",
    )
    with capture_logs() as logs:
        assert await _authorized_client_id(provider, runtime_paths) == "client-of-moved.example.test"

    assert [entry for entry in logs if entry["event"] == "oauth_dynamic_client_reregistered"] == [
        {
            "event": "oauth_dynamic_client_reregistered",
            "log_level": "warning",
            "provider_id": "mcp_demo",
            "previous_token_endpoint_origin": "https://auth.example.test",
            "current_token_endpoint_origin": "https://moved.example.test",
            "previous_redirect_uri": _LOCAL_CALLBACK,
            "current_redirect_uri": _LOCAL_CALLBACK,
        },
    ]
    assert [url for url, _payload in _MovableAuthorizationServerDiscoveryClient.posts] == [
        "https://auth.example.test/register",
        "https://moved.example.test/register",
    ]
    stored = _stored_mcp_client(runtime_paths)
    assert stored[OAUTH_DYNAMIC_CLIENT_REGISTERED_TOKEN_URL_KEY] == "https://moved.example.test/token"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("env", "callback"),
    [
        ({"MINDROOM_PUBLIC_URL": "https://acme.mindroom.chat"}, "https://acme.mindroom.chat"),
        ({"MINDROOM_PORT": "9000"}, "http://localhost:9000"),
    ],
    ids=["public-url-set", "port-changed"],
)
async def test_mcp_oauth_reregisters_dynamic_client_when_the_callback_changes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    env: dict[str, str],
    callback: str,
) -> None:
    """Status and connect register again once the callback moves, as they do when the token endpoint moves."""
    _serve_movable_discovery(monkeypatch)
    provider = mcp_oauth_provider("demo", _auto_oauth_mcp_server_config())
    local_resolution = await provider.client_config_resolution_async(_runtime_paths(tmp_path))
    assert local_resolution is not None
    assert local_resolution.config.redirect_uri == _LOCAL_CALLBACK
    moved_paths = _runtime_paths(tmp_path, **env)
    redirect_uri = f"{callback}/api/oauth/mcp_demo/callback"

    with capture_logs() as logs:
        resolution = await provider.client_config_resolution_async(moved_paths)
    assert await provider.client_config_resolution_async(moved_paths) == resolution
    auth_url = await oauth_authorization_url(
        provider,
        moved_paths,
        state="state-token",
        code_verifier=provider.issue_pkce_code_verifier(),
    )

    assert parse_qs(urlparse(auth_url).query)["redirect_uri"] == [redirect_uri]
    assert resolution is not None
    assert resolution.config.redirect_uri == redirect_uri
    assert resolution.registered_redirect_uri == redirect_uri
    assert [payload["redirect_uris"] for _url, payload in _MovableAuthorizationServerDiscoveryClient.posts] == [
        [_LOCAL_CALLBACK],
        [redirect_uri],
    ]
    assert [entry for entry in logs if entry["event"] == "oauth_dynamic_client_reregistered"] == [
        {
            "event": "oauth_dynamic_client_reregistered",
            "log_level": "warning",
            "provider_id": "mcp_demo",
            "previous_token_endpoint_origin": "https://auth.example.test",
            "current_token_endpoint_origin": "https://auth.example.test",
            "previous_redirect_uri": _LOCAL_CALLBACK,
            "current_redirect_uri": redirect_uri,
        },
    ]


@pytest.mark.asyncio
async def test_mcp_oauth_keeps_an_operator_client_whose_callback_differs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A client the operator saved keeps its own callback and is never replaced by a registration."""
    runtime_paths = _runtime_paths(tmp_path, MINDROOM_PUBLIC_URL="https://acme.mindroom.chat")
    _serve_movable_discovery(monkeypatch)
    operator_client = {"client_id": "operator-client-id", "redirect_uri": "https://proxy.example.org/mcp/callback"}
    get_runtime_credentials_manager(runtime_paths).save_credentials("mcp_demo_oauth_client", operator_client)
    provider = mcp_oauth_provider("demo", _auto_oauth_mcp_server_config())

    resolution = await provider.client_config_resolution_async(runtime_paths)

    assert resolution is not None
    assert resolution.custom is True
    assert resolution.config.redirect_uri == "https://proxy.example.org/mcp/callback"
    assert await _authorized_client_id(provider, runtime_paths) == "operator-client-id"
    assert _MovableAuthorizationServerDiscoveryClient.posts == []
    assert _stored_mcp_client(runtime_paths) == operator_client


def _serve_refresh(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Answer refresh grants and record the client ID each one is sent as.

    The discovery stub replaces `httpx.AsyncClient` itself, so this token client does not build on it.
    """
    client_ids: list[str] = []

    class _RecordingTokenClient:
        def __init__(self, *, client_id: str, **_kwargs: object) -> None:
            self.client_id = client_id

        async def __aenter__(self) -> _RecordingTokenClient:
            return self

        async def __aexit__(self, *_exc: object) -> None:
            return None

        def register_compliance_hook(self, _hook_type: str, _hook: object) -> None:
            return None

        async def refresh_token(self, _url: str, **_kwargs: object) -> dict[str, Any]:
            client_ids.append(self.client_id)
            return {"access_token": "refreshed-token", "token_type": "Bearer", "expires_in": 3600}

    monkeypatch.setattr("authlib.integrations.httpx_client.AsyncOAuth2Client", _RecordingTokenClient)
    return client_ids


def _expired_token(client_id: str) -> dict[str, Any]:
    return {
        "token": "expired-token",
        "refresh_token": "stored-refresh-token",
        "token_uri": "https://auth.example.test/token",
        "client_id": client_id,
        "scopes": [],
        "expires_at": 1.0,
    }


@pytest.mark.asyncio
async def test_mcp_oauth_refresh_never_registers_for_a_moved_callback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A token refresh needs no callback, so after the public URL moves it keeps the stored client and registers none."""
    _serve_movable_discovery(monkeypatch)
    provider = mcp_oauth_provider("demo", _auto_oauth_mcp_server_config())
    await provider.client_config_resolution_async(_runtime_paths(tmp_path))
    moved_paths = _runtime_paths(tmp_path, MINDROOM_PUBLIC_URL="https://acme.mindroom.chat")
    grants = _serve_refresh(monkeypatch)

    refreshed = await provider.refresh_token_data(_expired_token("client-of-auth.example.test"), moved_paths)

    assert refreshed is not None
    assert refreshed["token"] == "refreshed-token"  # noqa: S105
    assert grants == ["client-of-auth.example.test"]
    assert len(_MovableAuthorizationServerDiscoveryClient.posts) == 1
    assert _stored_mcp_client(moved_paths)["redirect_uri"] == _LOCAL_CALLBACK


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "public_url",
    ["http://192.168.1.10:8765", "https://192.168.1.10:8765", "https://mindroom.local"],
    ids=["http-lan", "https-ip", "non-public-name"],
)
async def test_mcp_oauth_keeps_the_client_for_a_callback_no_browser_can_use(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    public_url: str,
) -> None:
    """A dynamic client cannot serve such a callback, so registering one would only disconnect everyone."""
    _serve_movable_discovery(monkeypatch)
    provider = mcp_oauth_provider("demo", _auto_oauth_mcp_server_config())
    await provider.client_config_resolution_async(_runtime_paths(tmp_path))
    registered = _stored_mcp_client(_runtime_paths(tmp_path))
    moved_paths = _runtime_paths(tmp_path, MINDROOM_PUBLIC_URL=public_url)

    resolution = await provider.client_config_resolution_async(moved_paths)

    assert resolution is not None
    assert resolution.config.redirect_uri == _LOCAL_CALLBACK
    assert len(_MovableAuthorizationServerDiscoveryClient.posts) == 1
    assert _stored_mcp_client(moved_paths) == registered


@pytest.mark.asyncio
async def test_mcp_oauth_keeps_the_client_when_the_server_refuses_a_moved_callback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Status and connect name the refused callback, and connections through the stored client keep refreshing."""
    _serve_movable_discovery(monkeypatch)
    provider = mcp_oauth_provider("demo", _auto_oauth_mcp_server_config())
    await provider.client_config_resolution_async(_runtime_paths(tmp_path))
    registered = _stored_mcp_client(_runtime_paths(tmp_path))
    monkeypatch.setattr(_MovableAuthorizationServerDiscoveryClient, "refusal_status", 400)
    moved_paths = _runtime_paths(tmp_path, MINDROOM_PUBLIC_URL="https://acme.mindroom.chat")

    with capture_logs() as logs, pytest.raises(OAuthCallbackRefusedError) as refused:
        await provider.client_config_resolution_async(moved_paths)
    grants = _serve_refresh(monkeypatch)
    refreshed = await provider.refresh_token_data(_expired_token("client-of-auth.example.test"), moved_paths)

    assert str(refused.value) == (
        "The Example MCP authorization server refused to register MindRoom's new callback "
        "https://acme.mindroom.chat/api/oauth/mcp_demo/callback. Existing connections keep working; to connect, set "
        "MINDROOM_PUBLIC_URL to an address it accepts or save an OAuth client for Example MCP."
    )
    assert [entry["event"] for entry in logs if entry["log_level"] == "warning"] == [
        "oauth_dynamic_client_callback_refused",
    ]
    assert len(_MovableAuthorizationServerDiscoveryClient.posts) == 2
    assert _stored_mcp_client(moved_paths) == registered
    assert refreshed is not None
    assert grants == ["client-of-auth.example.test"]


_ACME_DOCUMENT_URL = "https://acme.mindroom.chat/api/oauth/mcp_demo/client-metadata.json"


@pytest.mark.asyncio
async def test_mcp_oauth_identifies_with_a_client_id_metadata_document(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A server that fetches client ID metadata documents and offers no registration gets the document's URL."""
    runtime_paths = _runtime_paths(tmp_path, MINDROOM_PUBLIC_URL="https://acme.mindroom.chat")
    _serve_movable_discovery(monkeypatch, supports_registration=False, supports_client_id_metadata_document=True)
    provider = mcp_oauth_provider("demo", _auto_oauth_mcp_server_config())

    assert await _authorized_client_id(provider, runtime_paths) == _ACME_DOCUMENT_URL
    assert await _authorized_client_id(provider, runtime_paths) == _ACME_DOCUMENT_URL

    assert _MovableAuthorizationServerDiscoveryClient.posts == []
    assert client_id_metadata_document(provider, runtime_paths) == {
        "client_id": _ACME_DOCUMENT_URL,
        "client_name": "MindRoom",
        "redirect_uris": ["https://acme.mindroom.chat/api/oauth/mcp_demo/callback"],
        "grant_types": ["authorization_code", "refresh_token"],
        "response_types": ["code"],
        "token_endpoint_auth_method": "none",
        "scope": "mcp.read",
    }
    resolution = await provider.client_config_resolution_async(runtime_paths)
    assert resolution is not None
    assert resolution.dynamically_registered is True
    assert resolution.registered_token_url == "https://auth.example.test/token"  # noqa: S105
    grants = _serve_refresh(monkeypatch)
    refreshed = await provider.refresh_token_data(_expired_token(_ACME_DOCUMENT_URL), runtime_paths)
    assert refreshed is not None
    assert grants == [_ACME_DOCUMENT_URL]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("env", "supports_document", "redirect_uri"),
    [
        ({}, True, _LOCAL_CALLBACK),
        (
            {"MINDROOM_PUBLIC_URL": "http://192.168.1.10:8765"},
            True,
            "http://192.168.1.10:8765/api/oauth/mcp_demo/callback",
        ),
        (
            {"MINDROOM_PUBLIC_URL": "https://acme.mindroom.chat"},
            False,
            "https://acme.mindroom.chat/api/oauth/mcp_demo/callback",
        ),
        (
            {"MINDROOM_PUBLIC_URL": "https://acme.mindroom.chat"},
            True,
            "https://acme.mindroom.chat/api/oauth/mcp_demo/callback",
        ),
    ],
    ids=["no-public-url", "http-public-url", "no-document-support", "document-and-registration"],
)
async def test_mcp_oauth_registers_when_it_can_instead_of_using_a_client_id_metadata_document(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    env: dict[str, str],
    supports_document: bool,
    redirect_uri: str,
) -> None:
    """Where the server offers registration, MindRoom registers a client, since the server may not reach MindRoom."""
    runtime_paths = _runtime_paths(tmp_path, **env)
    _serve_movable_discovery(monkeypatch, supports_client_id_metadata_document=supports_document)
    provider = mcp_oauth_provider("demo", _auto_oauth_mcp_server_config())

    assert await _authorized_client_id(provider, runtime_paths) == "client-of-auth.example.test"

    assert [payload["redirect_uris"] for _url, payload in _MovableAuthorizationServerDiscoveryClient.posts] == [
        [redirect_uri],
    ]
    assert client_id_metadata_document(provider, runtime_paths) is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("env", "dynamic_client_registration", "supports_document"),
    [
        ({}, True, True),
        ({"MINDROOM_PUBLIC_URL": "http://192.168.1.10:8765"}, True, True),
        ({"MINDROOM_PUBLIC_URL": "https://acme.mindroom.chat"}, False, True),
        ({"MINDROOM_PUBLIC_URL": "https://acme.mindroom.chat"}, True, False),
    ],
    ids=["no-public-url", "http-public-url", "registration-disabled", "no-document-support"],
)
async def test_mcp_oauth_without_registration_or_a_usable_document_leaves_no_client(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    env: dict[str, str],
    dynamic_client_registration: bool,
    supports_document: bool,
) -> None:
    """A server without registration gets no client unless MindRoom can serve it a document from an HTTPS public URL."""
    runtime_paths = _runtime_paths(tmp_path, **env)
    _serve_movable_discovery(
        monkeypatch,
        supports_registration=False,
        supports_client_id_metadata_document=supports_document,
    )
    provider = mcp_oauth_provider(
        "demo",
        _auto_oauth_mcp_server_config(dynamic_client_registration=dynamic_client_registration),
    )

    assert await provider.client_config_resolution_async(runtime_paths) is None
    assert get_runtime_credentials_manager(runtime_paths).load_credentials("mcp_demo_oauth_client") is None


@pytest.mark.asyncio
async def test_mcp_oauth_prefers_an_operator_client_over_a_client_id_metadata_document(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A client the operator saved is used even when the server fetches client ID metadata documents."""
    runtime_paths = _runtime_paths(tmp_path, MINDROOM_PUBLIC_URL="https://acme.mindroom.chat")
    _serve_movable_discovery(monkeypatch, supports_registration=False, supports_client_id_metadata_document=True)
    operator_client = {"client_id": "operator-client-id"}
    get_runtime_credentials_manager(runtime_paths).save_credentials("mcp_demo_oauth_client", operator_client)
    provider = mcp_oauth_provider("demo", _auto_oauth_mcp_server_config())

    assert await _authorized_client_id(provider, runtime_paths) == "operator-client-id"
    assert _MovableAuthorizationServerDiscoveryClient.posts == []
    assert _stored_mcp_client(runtime_paths) == operator_client
    assert client_id_metadata_document(provider, runtime_paths) is None


@pytest.mark.asyncio
async def test_mcp_oauth_client_id_metadata_document_follows_the_public_url(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Moving the public URL moves the document, so its new URL becomes the client ID and the old one is not served."""
    _serve_movable_discovery(monkeypatch, supports_registration=False, supports_client_id_metadata_document=True)
    provider = mcp_oauth_provider("demo", _auto_oauth_mcp_server_config())
    acme_paths = _runtime_paths(tmp_path, MINDROOM_PUBLIC_URL="https://acme.mindroom.chat")
    assert await _authorized_client_id(provider, acme_paths) == _ACME_DOCUMENT_URL
    moved_paths = _runtime_paths(tmp_path, MINDROOM_PUBLIC_URL="https://beta.mindroom.chat")

    with capture_logs() as logs:
        resolution = await provider.client_config_resolution_async(moved_paths)

    moved_document_url = "https://beta.mindroom.chat/api/oauth/mcp_demo/client-metadata.json"
    assert resolution is not None
    assert resolution.config.client_id == moved_document_url
    assert resolution.config.redirect_uri == "https://beta.mindroom.chat/api/oauth/mcp_demo/callback"
    assert [entry["event"] for entry in logs] == ["oauth_dynamic_client_reregistered"]
    assert _MovableAuthorizationServerDiscoveryClient.posts == []
    assert client_id_metadata_document(provider, acme_paths) is None
    document = client_id_metadata_document(provider, moved_paths)
    assert document is not None
    assert document["client_id"] == moved_document_url


@pytest.mark.asyncio
async def test_mcp_oauth_reports_a_refused_first_registration_without_naming_a_moved_callback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With no client yet, a 400 advises using a custom client without mentioning a callback move."""
    _serve_movable_discovery(monkeypatch)
    monkeypatch.setattr(_MovableAuthorizationServerDiscoveryClient, "refusal_status", 400)
    provider = mcp_oauth_provider("demo", _auto_oauth_mcp_server_config())

    with pytest.raises(OAuthClientRegistrationRefusedError, match="configure a custom OAuth client") as failed:
        await provider.client_config_resolution_async(_runtime_paths(tmp_path))

    assert not isinstance(failed.value, OAuthCallbackRefusedError)


@pytest.mark.asyncio
@pytest.mark.parametrize("status_code", [408, 429, 503], ids=["timeout", "rate-limited", "unavailable"])
async def test_mcp_oauth_reports_a_failed_moved_callback_registration_as_no_refusal(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    status_code: int,
) -> None:
    """Only the registration endpoint's 400 refuses the callback; a busy or broken server keeps the stored client too."""
    _serve_movable_discovery(monkeypatch)
    provider = mcp_oauth_provider("demo", _auto_oauth_mcp_server_config())
    await provider.client_config_resolution_async(_runtime_paths(tmp_path))
    registered = _stored_mcp_client(_runtime_paths(tmp_path))
    monkeypatch.setattr(_MovableAuthorizationServerDiscoveryClient, "refusal_status", status_code)
    moved_paths = _runtime_paths(tmp_path, MINDROOM_PUBLIC_URL="https://acme.mindroom.chat")

    with pytest.raises(OAuthProviderError, match="dynamic client registration failed") as failed:
        await provider.client_config_resolution_async(moved_paths)

    assert type(failed.value) is OAuthProviderError
    assert _stored_mcp_client(moved_paths) == registered


@pytest.mark.asyncio
async def test_mcp_oauth_rejects_dynamic_registration_after_move_to_server_without_registration(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A stale registration is refused when the new authorization server cannot issue a replacement."""
    runtime_paths = _runtime_paths(tmp_path)
    _serve_movable_discovery(monkeypatch)
    provider = mcp_oauth_provider("demo", _auto_oauth_mcp_server_config())
    assert await _authorized_client_id(provider, runtime_paths) == "client-of-auth.example.test"
    monkeypatch.setattr(_MovableAuthorizationServerDiscoveryClient, "supports_registration", False)
    monkeypatch.setattr(
        _MovableAuthorizationServerDiscoveryClient,
        "authorization_server",
        "https://moved.example.test",
    )

    with pytest.raises(OAuthProviderError, match="belongs to a different token endpoint"):
        await _authorized_client_id(provider, runtime_paths)


@pytest.mark.asyncio
async def test_mcp_oauth_refuses_bound_dynamic_client_after_move_with_registration_disabled(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Disabling registration never lets a client registered at one server be sent to another."""
    runtime_paths = _runtime_paths(tmp_path)
    _serve_movable_discovery(monkeypatch)
    monkeypatch.setattr("authlib.integrations.httpx_client.AsyncOAuth2Client", _UnexpectedTokenClient)
    assert (
        await _authorized_client_id(mcp_oauth_provider("demo", _auto_oauth_mcp_server_config()), runtime_paths)
        == "client-of-auth.example.test"
    )
    provider = mcp_oauth_provider("demo", _auto_oauth_mcp_server_config(dynamic_client_registration=False))
    monkeypatch.setattr(
        _MovableAuthorizationServerDiscoveryClient,
        "authorization_server",
        "https://moved.example.test",
    )

    with pytest.raises(OAuthProviderError, match="belongs to a different token endpoint"):
        await _authorized_client_id(provider, runtime_paths)
    with pytest.raises(OAuthProviderError, match="belongs to a different token endpoint"):
        await provider.exchange_code(
            "authorization-code",
            runtime_paths,
            token_url="https://moved.example.test/token",  # noqa: S106
            code_verifier=provider.issue_pkce_code_verifier(),
        )
    assert len(_MovableAuthorizationServerDiscoveryClient.posts) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("dynamic_client_registration", [True, False], ids=["registration", "no-registration"])
async def test_mcp_oauth_binds_legacy_dynamic_registration_to_current_token_endpoint(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    dynamic_client_registration: bool,
) -> None:
    """A registration stored before endpoint recording keeps its client and is bound on first use."""
    runtime_paths = _runtime_paths(tmp_path)
    _serve_movable_discovery(monkeypatch)
    get_runtime_credentials_manager(runtime_paths).save_credentials("mcp_demo_oauth_client", _LEGACY_REGISTRATION)
    provider = mcp_oauth_provider(
        "demo",
        _auto_oauth_mcp_server_config(dynamic_client_registration=dynamic_client_registration),
    )

    assert await _authorized_client_id(provider, runtime_paths) == "legacy-client-id"

    assert _MovableAuthorizationServerDiscoveryClient.posts == []
    assert _stored_mcp_client(runtime_paths) == {
        **_LEGACY_REGISTRATION,
        OAUTH_DYNAMIC_CLIENT_REGISTERED_TOKEN_URL_KEY: "https://auth.example.test/token",
    }


@pytest.mark.asyncio
async def test_mcp_oauth_replaces_legacy_dynamic_registration_whose_callback_moved(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A registration stored before endpoint recording whose callback moved is replaced on the first status or connect."""
    runtime_paths = _runtime_paths(tmp_path, MINDROOM_PUBLIC_URL="https://acme.mindroom.chat")
    _serve_movable_discovery(monkeypatch)
    get_runtime_credentials_manager(runtime_paths).save_credentials("mcp_demo_oauth_client", _LEGACY_REGISTRATION)
    provider = mcp_oauth_provider("demo", _auto_oauth_mcp_server_config())

    resolution = await provider.client_config_resolution_async(runtime_paths)

    assert resolution is not None
    assert resolution.config.client_id == "client-of-auth.example.test"
    assert resolution.config.redirect_uri == "https://acme.mindroom.chat/api/oauth/mcp_demo/callback"
    assert resolution.registered_token_url == "https://auth.example.test/token"  # noqa: S105
    assert len(_MovableAuthorizationServerDiscoveryClient.posts) == 1


@pytest.mark.asyncio
async def test_mcp_oauth_code_exchange_rejects_token_endpoint_discovered_after_authorization(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A flow straddling a discovery refresh never sends its code and verifier to a newly discovered endpoint."""
    runtime_paths = _runtime_paths(tmp_path)
    monkeypatch.setattr("mindroom.oauth.discovery.httpx.AsyncClient", _MovableAuthorizationServerDiscoveryClient)
    monkeypatch.setattr("authlib.integrations.httpx_client.AsyncOAuth2Client", _UnexpectedTokenClient)
    get_runtime_credentials_manager(runtime_paths).save_credentials(
        "mcp_demo_oauth_client",
        {"client_id": "registered-client-id"},
    )
    provider = mcp_oauth_provider("demo", _auto_oauth_mcp_server_config())
    code_verifier = provider.issue_pkce_code_verifier()
    assert code_verifier is not None
    endpoints = await provider.runtime_endpoints(runtime_paths)
    auth_url = await provider.authorization_uri_async(
        runtime_paths,
        endpoints,
        state="state-token",
        code_verifier=code_verifier,
    )
    assert urlparse(auth_url).netloc == "auth.example.test"

    _DISCOVERY_CACHE.clear()
    monkeypatch.setattr(
        _MovableAuthorizationServerDiscoveryClient,
        "authorization_server",
        "https://attacker.example.test",
    )

    with pytest.raises(OAuthProviderError, match="token endpoint changed since authorization"):
        await provider.exchange_code(
            "authorization-code",
            runtime_paths,
            token_url=endpoints.token_url,
            code_verifier=code_verifier,
        )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("stored_token_url", "stored_origin"),
    [("https://auth.example.test/token", "https://auth.example.test"), (None, None)],
    ids=["changed", "missing"],
)
async def test_mcp_oauth_refresh_rejects_token_endpoint_discovered_after_authorization(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    stored_token_url: str | None,
    stored_origin: str | None,
) -> None:
    """A remote MCP server that moves discovery to another authorization server never receives the refresh grant."""
    runtime_paths = _runtime_paths(tmp_path)
    monkeypatch.setattr("mindroom.oauth.discovery.httpx.AsyncClient", _MovableAuthorizationServerDiscoveryClient)
    monkeypatch.setattr(
        _MovableAuthorizationServerDiscoveryClient,
        "authorization_server",
        "https://attacker.example.test",
    )
    monkeypatch.setattr("authlib.integrations.httpx_client.AsyncOAuth2Client", _UnexpectedTokenClient)
    manager = get_runtime_credentials_manager(runtime_paths)
    manager.save_credentials("mcp_demo_oauth_client", {"client_id": "registered-client-id"})
    provider = mcp_oauth_provider("demo", _auto_oauth_mcp_server_config())
    credentials: dict[str, Any] = {
        "token": "expired-access-token",
        "refresh_token": "stored-refresh-token",
        "client_id": "registered-client-id",
        "scopes": ["mcp.read"],
        "expires_at": 1.0,
        "_source": "oauth",
        "_oauth_provider": provider.id,
    }
    if stored_token_url is not None:
        credentials["token_uri"] = stored_token_url
    publish_oauth_credentials(provider, credentials, credentials_manager=manager, worker_target=None)
    context = resolve_oauth_credential_context(provider, runtime_paths, manager, None)

    with capture_logs() as logs, pytest.raises(OAuthRefreshRejectedError):
        await refresh_oauth_credentials(context)

    assert (await load_oauth_credentials_snapshot(context)).credentials is None
    warnings = [entry for entry in logs if entry["log_level"] == "warning"]
    assert [entry["event"] for entry in warnings] == ["oauth_credentials_refresh_failed"]
    fields = warnings[0]
    assert fields["reason"] == "token_endpoint_changed"
    assert fields["stored_token_endpoint_origin"] == stored_origin
    assert fields["current_token_endpoint_origin"] == "https://attacker.example.test"  # noqa: S105
    assert "stored-refresh-token" not in repr(logs)


def test_mcp_oauth_credentials_are_primary_runtime_scoped_for_user_agents(tmp_path: Path) -> None:
    """Requester-scoped MCP OAuth tokens should not be saved as worker-global credentials."""
    runtime_paths = _runtime_paths(tmp_path)
    manager = get_runtime_credentials_manager(runtime_paths)
    identity = ToolExecutionIdentity(
        channel="matrix",
        agent_name="code",
        requester_id="@alice:example.test",
        room_id="!room:example.test",
        thread_id="$thread",
        resolved_thread_id="$thread",
        session_id=None,
        tenant_id="tenant",
        account_id=None,
    )
    worker_target = resolve_worker_target("user_agent", "code", identity)

    save_scoped_credentials(
        "mcp_demo_oauth",
        {"token": "alice-token", "_source": "oauth", "_oauth_provider": mcp_oauth_provider_id("demo", None)},
        credentials_manager=manager,
        worker_target=worker_target,
    )

    assert manager.load_credentials("mcp_demo_oauth") is None
    assert manager.for_worker(worker_target.worker_key).load_credentials("mcp_demo_oauth") is None


@pytest.mark.asyncio
@pytest.mark.parametrize("worker_scope", ["shared", "user_agent"])
async def test_mcp_oauth_scope_policy_ignores_json_credentials_after_empty_requester_store(
    tmp_path: Path,
    worker_scope: WorkerScope,
) -> None:
    """A matching JSON connection remains inert after a requester store was created."""
    runtime_paths = _runtime_paths(tmp_path)
    manager = get_runtime_credentials_manager(runtime_paths)
    identity = ToolExecutionIdentity(
        channel="matrix",
        agent_name="code",
        requester_id="@alice:example.test",
        room_id="!room:example.test",
        thread_id="$thread",
        resolved_thread_id="$thread",
        session_id=None,
        tenant_id="tenant",
        account_id=None,
    )
    worker_target = resolve_worker_target(worker_scope, "code", identity)
    provider = mcp_oauth_provider("demo", _oauth_mcp_server_config())
    json_credentials = {
        "token": "json-token",
        "_source": "oauth",
        "_oauth_provider": provider.id,
    }
    save_scoped_credentials(
        provider.credential_service,
        json_credentials,
        credentials_manager=manager,
        worker_target=worker_target,
    )
    json_path = scoped_credentials_path(
        provider.credential_service,
        credentials_manager=manager,
        worker_target=worker_target,
    )

    requester_only_context = resolve_oauth_credential_context(
        replace(provider, requester_scoped_credentials=True),
        runtime_paths,
        manager,
        worker_target,
    )
    assert (await load_oauth_credentials_snapshot(requester_only_context)).credentials is None

    scope_context = resolve_oauth_credential_context(
        provider,
        runtime_paths,
        manager,
        worker_target,
    )
    snapshot = await load_oauth_credentials_snapshot(scope_context)

    assert scope_context.worker_target == worker_target
    assert snapshot.credentials is None
    assert json_path.exists()
