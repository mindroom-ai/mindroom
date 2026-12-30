"""Tests for the generic OAuth API."""

# ruff: noqa: D103, FLY002, S105, S106, SIM117, TC003

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import threading
import time
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from dataclasses import replace
from functools import partial
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, patch
from urllib.parse import parse_qs, urlparse

import httpx2
import pytest
from authlib.integrations import httpx_client as authlib_httpx_client
from fastapi import Depends, FastAPI, HTTPException
from fastapi.routing import APIRoute, iter_route_contexts
from fastapi.testclient import TestClient
from httpx import AsyncClient, ConnectError, MockTransport, Request, Response
from starlette.requests import Request as StarletteRequest

from mindroom import constants
from mindroom.agent_reply_membership import AgentReplyMembershipIndex
from mindroom.api import auth, main
from mindroom.api import oauth as oauth_api
from mindroom.api.credentials import router as credentials_router
from mindroom.api.credentials_oauth_flows import PendingOAuthState
from mindroom.api.credentials_oauth_flows import (
    issue_pending_oauth_state as credentials_oauth_flows_issue_pending_oauth_state,
)
from mindroom.api.credentials_target import RequestCredentialsTarget
from mindroom.api.oauth import router as oauth_router
from mindroom.config.main import Config
from mindroom.config.runtime import validate_config_with_runtime
from mindroom.credentials.manager import CredentialsManager, get_runtime_credentials_manager
from mindroom.credentials.policy import (
    OAUTH_DYNAMIC_CLIENT_REGISTERED_REDIRECT_URI_KEY,
    RUNTIME_BOOTSTRAPPED_CLIENT_CONFIG_KEY,
)
from mindroom.mcp.errors import MCPConnectionError
from mindroom.mcp.manager import MCPServerManager
from mindroom.mcp.toolkit import bind_mcp_server_manager
from mindroom.oauth import credential_lifecycle as oauth_lifecycle
from mindroom.oauth import credential_store as oauth_credential_store
from mindroom.oauth import registry as oauth_registry
from mindroom.oauth import reset as oauth_reset
from mindroom.oauth import reset_execution as oauth_reset_execution
from mindroom.oauth import service as oauth_service
from mindroom.oauth.credential_binding import oauth_credential_binding, oauth_credential_binding_payload
from mindroom.oauth.credential_lifecycle import OAuthCredentialConflictError, oauth_credentials_satisfy_identity_policy
from mindroom.oauth.google import (
    _GOOGLE_PROVISIONED_CLIENT_FETCHED_AT_KEY,
    GOOGLE_GMAIL_SETTINGS_SCOPE,
    google_oauth_provider,
)
from mindroom.oauth.providers import (
    OAuthAccessVerificationContext,
    OAuthAccessVerificationResult,
    OAuthCallbackRefusedError,
    OAuthClaimValidationError,
    OAuthClientConfig,
    OAuthConsentGroup,
    OAuthProvider,
    OAuthProviderError,
    OAuthRefreshRejectedError,
    OAuthRuntimeEndpoints,
    OAuthTokenResult,
    _OAuthClaimValidationContext,
    is_valid_hosted_oauth_callback_for_request,
)
from mindroom.tool_system import plugin_imports
from mindroom.tool_system.declarations import ToolCategory, ToolFileAccess, ToolMetadata
from mindroom.tool_system.plugins import ConfigPlugins, config_plugins
from mindroom.tool_system.registry import ToolRegistry, builtin_tool_registry
from mindroom.tool_system.worker_routing import (
    ToolExecutionIdentity,
    WorkerScope,
    resolve_worker_key,
    resolve_worker_target,
)
from tests.api.conftest import (
    login_with_api_key,
    publish_api_payload,
    trusted_upstream_env,
    trusted_upstream_headers,
)
from tests.oauth_test_utils import corrupt_oauth_credential_payload, publish_oauth_credentials
from tests.runtime_fakes import bind_test_embedded_runtime
from tests.support.plugins import publish_test_plugins


@pytest.fixture(autouse=True)
def _allow_example_test_dns(monkeypatch: pytest.MonkeyPatch) -> None:
    """Resolve fake public OAuth hostnames through the shared server-fetch validator."""
    monkeypatch.setattr(
        "mindroom.outbound_http.server_fetch.socket.getaddrinfo",
        lambda *_args, **_kwargs: [(0, 0, 0, "", ("93.184.216.34", 0))],
    )


# A dashboard on another origin authenticates with the API key, as cookies would fail the same-origin check.
_DASHBOARD_BEARER = {"Authorization": "Bearer test-key"}


def _runtime_paths(tmp_path: Path, process_env: dict[str, str] | None = None) -> constants.RuntimePaths:
    process_env = process_env or {}
    if "MINDROOM_TRUSTED_UPSTREAM_AUTH_ENABLED" not in process_env:
        # Unless a trusted gateway signs requests, the dashboard requires the key `login_with_api_key` sends.
        process_env = {"MINDROOM_API_KEY": "test-key", **process_env}
    runtime_paths = constants.resolve_primary_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=tmp_path / "mindroom_data",
        process_env=process_env,
    )
    client_id = process_env.get("TEST_OAUTH_CLIENT_ID")
    client_secret = process_env.get("TEST_OAUTH_CLIENT_SECRET")
    if client_id and client_secret:
        get_runtime_credentials_manager(runtime_paths).save_credentials(
            "test_drive_oauth_client",
            {
                "client_id": client_id,
                "client_secret": client_secret,
                "_source": "ui",
            },
        )
    return runtime_paths


def _oauth_credential_context(
    provider: OAuthProvider,
    runtime_paths: constants.RuntimePaths,
    *,
    worker_scope: WorkerScope | None = "user_agent",
    requester_id: str | None = "@alice:example.org",
    agent_name: str | None = "general",
) -> oauth_lifecycle.OAuthCredentialContext:
    identity = ToolExecutionIdentity(
        channel="matrix",
        agent_name=agent_name,
        requester_id=requester_id,
        room_id="!room:example.org" if requester_id is not None else None,
        thread_id=None,
        resolved_thread_id=None,
        session_id=None,
        tenant_id=runtime_paths.env_value("CUSTOMER_ID"),
        account_id=runtime_paths.env_value("ACCOUNT_ID"),
    )
    worker_target = (
        resolve_worker_target(worker_scope, agent_name, execution_identity=identity)
        if worker_scope is not None
        else None
    )
    return oauth_lifecycle.resolve_oauth_credential_context(
        provider,
        runtime_paths,
        get_runtime_credentials_manager(runtime_paths),
        worker_target,
    )


def _stored_oauth_credentials(
    provider: OAuthProvider,
    runtime_paths: constants.RuntimePaths,
    *,
    worker_scope: WorkerScope | None = "user_agent",
    requester_id: str | None = "@alice:example.org",
    agent_name: str | None = "general",
) -> dict[str, Any] | None:
    """Read one authoritative OAuth scope through its lifecycle owner."""
    context = _oauth_credential_context(
        provider,
        runtime_paths,
        worker_scope=worker_scope,
        requester_id=requester_id,
        agent_name=agent_name,
    )
    return oauth_lifecycle.load_oauth_credentials_snapshot_sync(context).credentials


def _publish_stored_oauth_credentials(
    provider: OAuthProvider,
    runtime_paths: constants.RuntimePaths,
    credentials: dict[str, Any],
    *,
    worker_scope: WorkerScope | None = "user_agent",
    requester_id: str | None = "@alice:example.org",
    agent_name: str | None = "general",
) -> None:
    context = _oauth_credential_context(
        provider,
        runtime_paths,
        worker_scope=worker_scope,
        requester_id=requester_id,
        agent_name=agent_name,
    )
    publish_oauth_credentials(
        provider,
        credentials,
        credentials_manager=context.credentials_manager,
        worker_target=context.worker_target,
    )


def _config_payload(
    worker_scope: str | None = "user_agent",
    *,
    allowed_users: list[str] | None = None,
    aliases: dict[str, list[str]] | None = None,
) -> dict[str, Any]:
    payload = {
        "models": {"default": {"provider": "openai", "id": "gpt-6-astra"}},
        "router": {"model": "default"},
        "agents": {
            "general": {
                "display_name": "General",
                "role": "test",
                "tools": ["google_drive"],
                "worker_scope": worker_scope,
                "rooms": [],
                "access": {"users": allowed_users or []},
                "credential_managers": allowed_users or [],
            },
        },
    }
    if allowed_users is None:
        payload["administrators"] = ["@alice:example.org"]
    if aliases is not None:
        payload["authorization"] = {"aliases": aliases}
    return payload


def _mcp_oauth_config_payload(worker_scope: str | None = "user_agent") -> dict[str, Any]:
    return {
        "administrators": ["@alice:example.org"],
        "models": {"default": {"provider": "openai", "id": "gpt-6-astra"}},
        "router": {"model": "default"},
        "agents": {
            "general": {
                "display_name": "General",
                "role": "test",
                "tools": ["mcp_demo"],
                "worker_scope": worker_scope,
                "rooms": [],
            },
        },
        "mcp_servers": {
            "demo": {
                "transport": "streamable-http",
                "url": "https://mcp.example.test/mcp",
                "auth": {
                    "type": "oauth",
                    "display_name": "Demo MCP",
                    "discovery": "manual",
                    "authorization_url": "https://auth.example.test/authorize",
                    "token_url": "https://auth.example.test/token",
                },
            },
        },
    }


def _make_test_app(runtime_paths: constants.RuntimePaths, payload: dict[str, Any]) -> FastAPI:
    api_app = FastAPI()
    main.initialize_api_app(api_app, runtime_paths)
    bind_test_embedded_runtime(api_app)
    api_app.include_router(auth.router)
    api_app.include_router(oauth_router)
    publish_api_payload(api_app, payload)
    return api_app


def _fail_connection_status(
    monkeypatch: pytest.MonkeyPatch,
    failure: Exception,
    fails_for: Callable[[str], bool],
) -> None:
    """Make reading the OAuth connection state raise ``failure`` for the provider ids ``fails_for`` selects."""
    real = oauth_api.connection_status

    async def connection_status(request: Any, context: Any, **kwargs: Any) -> Any:  # noqa: ANN401
        if fails_for(context.provider.id):
            raise failure
        return await real(request, context, **kwargs)

    monkeypatch.setattr(oauth_api, "connection_status", connection_status)


def _fake_provider(
    provider_id: str = "test_drive",
    *,
    credential_service: str = "test_drive_oauth",
    tool_config_service: str | None = None,
    email: str = "alice@example.com",
    hosted_domain: str = "example.com",
    email_verified: bool = True,
    include_refresh_token: bool = True,
    allowed_email_domains: tuple[str, ...] = (),
    allowed_hosted_domains: tuple[str, ...] = (),
    scopes: tuple[str, ...] = ("scope.read",),
    client_config_services: tuple[str, ...] = ("test_drive_oauth_client",),
    shared_client_config_services: tuple[str, ...] = (),
    requester_scoped_credentials: bool = False,
    consent_group: OAuthConsentGroup | None = None,
    granted_scopes: tuple[str, ...] | None = None,
    display_name: str = "Test Drive",
) -> OAuthProvider:
    """Build a provider whose exchange grants `granted_scopes`, or every scope it asked for when None."""

    async def _exchange(
        provider: OAuthProvider,
        code: str,
        client_config: object,
        _runtime_paths: object,
        code_verifier: str | None,
    ) -> OAuthTokenResult:
        assert code == "test-code"
        assert code_verifier is None
        assert isinstance(client_config, OAuthClientConfig)
        token_data = {
            "token": f"{provider.id}-access-token",
            "token_uri": provider.token_url,
            "client_id": client_config.client_id,
            "scopes": list(provider.scopes if granted_scopes is None else granted_scopes),
            "_source": "oauth",
            "_oauth_provider": provider.id,
        }
        if include_refresh_token:
            token_data["refresh_token"] = f"{provider.id}-refresh-token"
        return OAuthTokenResult(
            token_data=token_data,
            claims={
                "sub": "subject-1",
                "email": email,
                "hd": hosted_domain,
                "email_verified": email_verified,
            },
            claims_verified=True,
        )

    return OAuthProvider(
        id=provider_id,
        display_name=display_name,
        authorization_url=f"https://auth.example.test/{provider_id}/authorize",
        token_url=f"https://auth.example.test/{provider_id}/token",
        scopes=scopes,
        credential_service=credential_service,
        tool_config_service=tool_config_service,
        client_config_services=client_config_services,
        shared_client_config_services=shared_client_config_services,
        allowed_email_domains=allowed_email_domains,
        allowed_hosted_domains=allowed_hosted_domains,
        status_capabilities=("Test files",),
        token_exchanger=_exchange,
        requester_scoped_credentials=requester_scoped_credentials,
        consent_group=consent_group,
    )


def _error_detail(response: Any) -> str:  # noqa: ANN401
    """Return a refusal's text, whether the route answered JSON (an API call) or a page (a browser step)."""
    if response.headers["content-type"].startswith("application/json"):
        return response.json()["detail"]
    assert response.headers["content-type"].startswith("text/html")
    return response.text


def _state_from_auth_url(auth_url: str) -> str:
    parsed = urlparse(auth_url)
    state = parse_qs(parsed.query)["state"][0]
    assert state
    return state


def _worker_key_for_matrix_user(requester_id: str, worker_scope: WorkerScope = "user_agent") -> str:
    identity = ToolExecutionIdentity(
        channel="matrix",
        agent_name="general",
        requester_id=requester_id,
        room_id="!room:example.org",
        thread_id=None,
        resolved_thread_id=None,
        session_id=None,
    )
    worker_key = resolve_worker_key(worker_scope, identity, agent_name="general")
    assert worker_key is not None
    return worker_key


def test_oauth_credential_binding_payload_matches_worker_target_fields() -> None:
    provider = _fake_provider(provider_id="google_drive", credential_service="google_drive_oauth")
    identity = ToolExecutionIdentity(
        channel="matrix",
        agent_name="general",
        requester_id="@alice:example.org",
        room_id="!room:example.org",
        thread_id=None,
        resolved_thread_id=None,
        session_id=None,
    )
    worker_target = resolve_worker_target("user_agent", "general", execution_identity=identity)
    assert worker_target is not None

    payload = oauth_credential_binding_payload(oauth_credential_binding(provider, worker_target))

    assert payload == {
        "provider": "google_drive",
        "credential_service": "google_drive_oauth",
        "agent_name": "general",
        "worker_scope": "user_agent",
        "worker_key": worker_target.worker_key,
    }


def test_oauth_credential_binding_payload_represents_unscoped_target() -> None:
    provider = _fake_provider(provider_id="google_drive", credential_service="google_drive_oauth")

    payload = oauth_credential_binding_payload(oauth_credential_binding(provider, None))

    assert payload == {
        "provider": "google_drive",
        "credential_service": "google_drive_oauth",
        "agent_name": "",
        "worker_scope": "unscoped",
        "worker_key": "",
    }


def test_plugin_config_registers_oauth_provider(tmp_path: Path) -> None:
    plugin_dir = tmp_path / "plugin"
    plugin_dir.mkdir()
    (plugin_dir / "mindroom.plugin.json").write_text(
        '{"name": "oauth_plugin", "oauth_module": "oauth_provider.py"}',
        encoding="utf-8",
    )
    (plugin_dir / "oauth_provider.py").write_text(
        "\n".join(
            [
                "from mindroom.oauth.providers import OAuthProvider",
                "",
                "def register_oauth_providers(settings, runtime_paths):",
                "    del runtime_paths",
                "    return [OAuthProvider(",
                "        id=settings['provider_id'],",
                "        display_name='Plugin OAuth',",
                "        authorization_url='https://auth.example.test/authorize',",
                "        token_url='https://auth.example.test/token',",
                "        scopes=('plugin.read',),",
                "        credential_service=settings['credential_service'],",
                "        client_config_services=(f\"{settings['provider_id']}_oauth_client\",),",
                "    )]",
            ],
        ),
        encoding="utf-8",
    )
    runtime_paths = _runtime_paths(tmp_path)
    config = Config.model_validate(
        {
            **_config_payload(),
            "plugins": [
                {
                    "path": str(plugin_dir),
                    "settings": {
                        "provider_id": "plugin_drive",
                        "credential_service": "plugin_drive_oauth",
                    },
                },
            ],
        },
    )

    providers = publish_test_plugins(config, runtime_paths).oauth_providers

    assert providers["plugin_drive"].display_name == "Plugin OAuth"
    assert providers["plugin_drive"].credential_service == "plugin_drive_oauth"


def test_plugin_oauth_provider_rejects_duplicate_service_names(tmp_path: Path) -> None:
    plugin_dir = tmp_path / "plugin"
    plugin_dir.mkdir()
    (plugin_dir / "mindroom.plugin.json").write_text(
        '{"name": "oauth_plugin", "oauth_module": "oauth_provider.py"}',
        encoding="utf-8",
    )
    (plugin_dir / "oauth_provider.py").write_text(
        "\n".join(
            [
                "from mindroom.oauth.providers import OAuthProvider",
                "",
                "def register_oauth_providers(settings, runtime_paths):",
                "    del settings, runtime_paths",
                "    return [",
                "        OAuthProvider(",
                "            id='plugin_one',",
                "            display_name='Plugin One',",
                "            authorization_url='https://auth.example.test/one/authorize',",
                "            token_url='https://auth.example.test/one/token',",
                "            scopes=('plugin.read',),",
                "            credential_service='plugin_oauth',",
                "            client_config_services=('plugin_one_oauth_client',),",
                "        ),",
                "        OAuthProvider(",
                "            id='plugin_two',",
                "            display_name='Plugin Two',",
                "            authorization_url='https://auth.example.test/two/authorize',",
                "            token_url='https://auth.example.test/two/token',",
                "            scopes=('plugin.read',),",
                "            credential_service='plugin_oauth',",
                "            client_config_services=('plugin_two_oauth_client',),",
                "        ),",
                "    ]",
            ],
        ),
        encoding="utf-8",
    )
    runtime_paths = _runtime_paths(tmp_path)
    config = Config.model_validate(
        {
            **_config_payload(),
            "plugins": [{"path": str(plugin_dir)}],
        },
    )

    with pytest.raises(plugin_imports.PluginValidationError, match="Duplicate OAuth provider service name"):
        oauth_registry.oauth_provider_registry(publish_test_plugins(config, runtime_paths), skip_broken_plugins=False)


def test_oauth_provider_requires_client_config_service() -> None:
    with pytest.raises(ValueError, match="must declare at least one client config service"):
        OAuthProvider(
            id="plugin_drive",
            display_name="Plugin Drive",
            authorization_url="https://auth.example.test/authorize",
            token_url="https://auth.example.test/token",
            scopes=("plugin.read",),
            credential_service="plugin_drive_oauth",
        )


def test_plugin_oauth_provider_rejects_token_service_without_suffix(tmp_path: Path) -> None:
    plugin_dir = tmp_path / "plugin"
    plugin_dir.mkdir()
    (plugin_dir / "mindroom.plugin.json").write_text(
        '{"name": "oauth_plugin", "oauth_module": "oauth_provider.py"}',
        encoding="utf-8",
    )
    (plugin_dir / "oauth_provider.py").write_text(
        "\n".join(
            [
                "from mindroom.oauth.providers import OAuthProvider",
                "",
                "def register_oauth_providers(settings, runtime_paths):",
                "    del settings, runtime_paths",
                "    return [OAuthProvider(",
                "        id='plugin_drive',",
                "        display_name='Plugin Drive',",
                "        authorization_url='https://auth.example.test/authorize',",
                "        token_url='https://auth.example.test/token',",
                "        scopes=('plugin.read',),",
                "        credential_service='google_drive',",
                "        client_config_services=('plugin_drive_oauth_client',),",
                "    )]",
            ],
        ),
        encoding="utf-8",
    )
    runtime_paths = _runtime_paths(tmp_path)
    config = Config.model_validate(
        {
            **_config_payload(),
            "plugins": [{"path": str(plugin_dir)}],
        },
    )

    with pytest.raises(ValueError, match="must end with '_oauth'"):
        oauth_registry.oauth_provider_registry(publish_test_plugins(config, runtime_paths), skip_broken_plugins=False)


def test_plugin_oauth_provider_rejects_ordinary_service_as_token_store(tmp_path: Path) -> None:
    plugin_dir = tmp_path / "plugin"
    plugin_dir.mkdir()
    (plugin_dir / "mindroom.plugin.json").write_text(
        '{"name": "oauth_plugin", "oauth_module": "oauth_provider.py"}',
        encoding="utf-8",
    )
    (plugin_dir / "oauth_provider.py").write_text(
        "\n".join(
            [
                "from mindroom.oauth.providers import OAuthProvider",
                "",
                "def register_oauth_providers(settings, runtime_paths):",
                "    del settings, runtime_paths",
                "    return [OAuthProvider(",
                "        id='plugin_weather',",
                "        display_name='Plugin Weather',",
                "        authorization_url='https://auth.example.test/authorize',",
                "        token_url='https://auth.example.test/token',",
                "        scopes=('plugin.read',),",
                "        credential_service='openweather',",
                "        client_config_services=('plugin_weather_oauth_client',),",
                "    )]",
            ],
        ),
        encoding="utf-8",
    )
    runtime_paths = _runtime_paths(tmp_path)
    config = Config.model_validate(
        {
            **_config_payload(),
            "plugins": [{"path": str(plugin_dir)}],
        },
    )

    with pytest.raises(ValueError, match="must end with '_oauth'"):
        oauth_registry.oauth_provider_registry(publish_test_plugins(config, runtime_paths), skip_broken_plugins=False)


def test_plugin_oauth_provider_rejects_unrelated_tool_config_service_overlap(tmp_path: Path) -> None:
    plugin_dir = tmp_path / "plugin"
    plugin_dir.mkdir()
    (plugin_dir / "mindroom.plugin.json").write_text(
        '{"name": "oauth_plugin", "oauth_module": "oauth_provider.py"}',
        encoding="utf-8",
    )
    (plugin_dir / "oauth_provider.py").write_text(
        "\n".join(
            [
                "from mindroom.oauth.providers import OAuthProvider",
                "",
                "def register_oauth_providers(settings, runtime_paths):",
                "    del settings, runtime_paths",
                "    return [OAuthProvider(",
                "        id='plugin_weather',",
                "        display_name='Plugin Weather',",
                "        authorization_url='https://auth.example.test/authorize',",
                "        token_url='https://auth.example.test/token',",
                "        scopes=('plugin.read',),",
                "        credential_service='plugin_weather_oauth',",
                "        tool_config_service='openweather',",
                "        client_config_services=('plugin_weather_oauth_client',),",
                "    )]",
            ],
        ),
        encoding="utf-8",
    )
    runtime_paths = _runtime_paths(tmp_path)
    config = Config.model_validate(
        {
            **_config_payload(),
            "plugins": [{"path": str(plugin_dir)}],
        },
    )

    with pytest.raises(plugin_imports.PluginValidationError, match="overlap existing tool service"):
        oauth_registry.oauth_provider_registry(publish_test_plugins(config, runtime_paths), skip_broken_plugins=False)


def test_plugin_oauth_provider_rejects_client_config_token_service_overlap(tmp_path: Path) -> None:
    plugin_dir = tmp_path / "plugin"
    plugin_dir.mkdir()
    (plugin_dir / "mindroom.plugin.json").write_text(
        '{"name": "oauth_plugin", "oauth_module": "oauth_provider.py"}',
        encoding="utf-8",
    )
    (plugin_dir / "oauth_provider.py").write_text(
        "\n".join(
            [
                "from mindroom.oauth.providers import OAuthProvider",
                "",
                "def register_oauth_providers(settings, runtime_paths):",
                "    del settings, runtime_paths",
                "    return [OAuthProvider(",
                "        id='plugin_weather',",
                "        display_name='Plugin Weather',",
                "        authorization_url='https://auth.example.test/authorize',",
                "        token_url='https://auth.example.test/token',",
                "        scopes=('plugin.read',),",
                "        credential_service='plugin_weather_oauth_client',",
                "        client_config_services=('plugin_weather_oauth_client',),",
                "    )]",
            ],
        ),
        encoding="utf-8",
    )
    runtime_paths = _runtime_paths(tmp_path)
    config = Config.model_validate(
        {
            **_config_payload(),
            "plugins": [{"path": str(plugin_dir)}],
        },
    )

    with pytest.raises(ValueError, match=r"credential_service.*must not end with '_oauth_client'"):
        oauth_registry.oauth_provider_registry(publish_test_plugins(config, runtime_paths), skip_broken_plugins=False)


def test_plugin_oauth_provider_rejects_provider_specific_client_config_reuse(tmp_path: Path) -> None:
    plugin_dir = tmp_path / "plugin"
    plugin_dir.mkdir()
    (plugin_dir / "mindroom.plugin.json").write_text(
        '{"name": "oauth_plugin", "oauth_module": "oauth_provider.py"}',
        encoding="utf-8",
    )
    (plugin_dir / "oauth_provider.py").write_text(
        "\n".join(
            [
                "from mindroom.oauth.providers import OAuthProvider",
                "",
                "def register_oauth_providers(settings, runtime_paths):",
                "    del settings, runtime_paths",
                "    return [OAuthProvider(",
                "        id='plugin_weather',",
                "        display_name='Plugin Weather',",
                "        authorization_url='https://auth.example.test/authorize',",
                "        token_url='https://auth.example.test/token',",
                "        scopes=('plugin.read',),",
                "        credential_service='plugin_weather_oauth',",
                "        client_config_services=('google_drive_oauth_client',),",
                "    )]",
            ],
        ),
        encoding="utf-8",
    )
    runtime_paths = _runtime_paths(tmp_path)
    config = Config.model_validate(
        {
            **_config_payload(),
            "plugins": [{"path": str(plugin_dir)}],
        },
    )

    with pytest.raises(plugin_imports.PluginValidationError, match="Duplicate OAuth provider service name"):
        oauth_registry.oauth_provider_registry(publish_test_plugins(config, runtime_paths), skip_broken_plugins=False)


def test_plugin_oauth_provider_allows_explicit_shared_client_config_reuse() -> None:
    first_provider = _fake_provider(
        "first_provider",
        credential_service="first_provider_oauth",
        client_config_services=(),
        shared_client_config_services=("shared_oauth_client",),
    )
    second_provider = _fake_provider(
        "second_provider",
        credential_service="second_provider_oauth",
        client_config_services=(),
        shared_client_config_services=("shared_oauth_client",),
    )

    providers = oauth_registry._provider_registry([first_provider, second_provider], builtin_tool_registry())

    assert set(providers) == {"first_provider", "second_provider"}


def test_plugin_oauth_provider_rejects_client_config_tool_service_overlap() -> None:
    tools = ToolRegistry(
        {
            "acme_oauth_client": ToolMetadata(
                name="acme_oauth_client",
                display_name="Acme",
                description="Acme tool",
                category=ToolCategory.DEVELOPMENT,
                file_access=ToolFileAccess.NONE,
            ),
        },
    )
    provider = _fake_provider(
        "plugin_weather",
        credential_service="plugin_weather_oauth",
        client_config_services=("acme_oauth_client",),
    )

    with pytest.raises(plugin_imports.PluginValidationError, match="overlap existing tool service"):
        oauth_registry._provider_registry([provider], tools)


def test_oauth_provider_rejects_client_config_suffix_for_token_service() -> None:
    with pytest.raises(ValueError, match=r"credential_service.*must not end with '_oauth_client'"):
        _fake_provider(credential_service="bad_oauth_client")


def test_oauth_provider_requires_token_service_suffix() -> None:
    with pytest.raises(ValueError, match=r"credential_service.*must end with '_oauth'"):
        _fake_provider(credential_service="unsafe_token_service")


def test_oauth_provider_rejects_client_config_suffix_for_tool_config_service() -> None:
    with pytest.raises(ValueError, match=r"tool_config_service.*must not end with '_oauth_client'"):
        _fake_provider(
            credential_service="bad_oauth",
            tool_config_service="bad_oauth_client",
        )


def test_connect_generates_authorization_url_with_opaque_state(tmp_path: Path) -> None:
    runtime_paths = _runtime_paths(
        tmp_path,
        {
            "TEST_OAUTH_CLIENT_ID": "client-id",
            "TEST_OAUTH_CLIENT_SECRET": "client-secret",
            constants.OWNER_MATRIX_USER_ID_ENV: "@alice:example.org",
        },
    )
    api_app = _make_test_app(runtime_paths, _config_payload())
    provider = _fake_provider()

    with patch("mindroom.api.oauth.snapshot_oauth_providers", return_value={provider.id: provider}):
        with TestClient(api_app) as client:
            login_with_api_key(client)
            response = client.post(f"/api/oauth/{provider.id}/connect?agent_name=general")

    assert response.status_code == 200
    response_data = response.json()
    auth_url = response_data["auth_url"]
    parsed = urlparse(auth_url)
    params = parse_qs(parsed.query)
    assert response_data["completion_origin"] == "http://localhost:8765"
    assert parsed.scheme == "https"
    assert params["client_id"] == ["client-id"]
    assert params["scope"] == ["scope.read"]
    assert params["state"][0] != "general"
    assert "." not in params["state"][0]
    state_store = runtime_paths.storage_root / "oauth_state" / "oauth_state.json"
    assert state_store.exists()
    assert params["state"][0] in state_store.read_text(encoding="utf-8")


def test_connect_uses_stored_oauth_client_config(tmp_path: Path) -> None:
    runtime_paths = _runtime_paths(
        tmp_path,
        {constants.OWNER_MATRIX_USER_ID_ENV: "@alice:example.org"},
    )
    api_app = _make_test_app(runtime_paths, _config_payload())
    provider = _fake_provider(client_config_services=("test_drive_oauth_client",))
    manager = get_runtime_credentials_manager(runtime_paths)
    manager.save_credentials(
        "test_drive_oauth_client",
        {
            "client_id": "stored-client-id",
            "client_secret": "stored-client-secret",
            "_source": "ui",
        },
    )

    with patch("mindroom.api.oauth.snapshot_oauth_providers", return_value={provider.id: provider}):
        with TestClient(api_app) as client:
            login_with_api_key(client)
            response = client.post(f"/api/oauth/{provider.id}/connect?agent_name=general")

    assert response.status_code == 200
    params = parse_qs(urlparse(response.json()["auth_url"]).query)
    assert params["client_id"] == ["stored-client-id"]


def test_status_names_the_redirect_uri_that_connect_sends(tmp_path: Path) -> None:
    """The dashboard hints the callback the provider receives, which follows `MINDROOM_PUBLIC_URL`."""
    runtime_paths = _runtime_paths(
        tmp_path,
        {
            "TEST_OAUTH_CLIENT_ID": "client-id",
            "TEST_OAUTH_CLIENT_SECRET": "client-secret",
            "MINDROOM_PUBLIC_URL": "https://mindroom.example.org/",
            constants.OWNER_MATRIX_USER_ID_ENV: "@alice:example.org",
        },
    )
    api_app = _make_test_app(runtime_paths, _config_payload())
    provider = _fake_provider()

    with patch("mindroom.api.oauth.snapshot_oauth_providers", return_value={provider.id: provider}):
        # The request comes from another origin than `MINDROOM_PUBLIC_URL`, as a split-origin dashboard's does.
        with TestClient(api_app, headers=_DASHBOARD_BEARER) as client:
            status = client.get(f"/api/oauth/{provider.id}/status?agent_name=general").json()
            auth_url = client.post(f"/api/oauth/{provider.id}/connect?agent_name=general").json()["auth_url"]

    assert status["default_redirect_uri"] == "https://mindroom.example.org/api/oauth/test_drive/callback"
    assert status["client_config_secret_required"] is True
    assert parse_qs(urlparse(auth_url).query)["redirect_uri"] == [status["default_redirect_uri"]]


def test_connect_generates_pkce_challenge_for_pkce_provider(tmp_path: Path) -> None:
    runtime_paths = _runtime_paths(
        tmp_path,
        {
            "TEST_OAUTH_CLIENT_ID": "client-id",
            "TEST_OAUTH_CLIENT_SECRET": "client-secret",
            constants.OWNER_MATRIX_USER_ID_ENV: "@alice:example.org",
        },
    )
    api_app = _make_test_app(runtime_paths, _config_payload())
    base_provider = _fake_provider()
    provider = OAuthProvider(
        id=base_provider.id,
        display_name=base_provider.display_name,
        authorization_url=base_provider.authorization_url,
        token_url=base_provider.token_url,
        scopes=base_provider.scopes,
        credential_service=base_provider.credential_service,
        client_config_services=base_provider.client_config_services,
        pkce_code_challenge_method="S256",
    )

    with patch("mindroom.api.oauth.snapshot_oauth_providers", return_value={provider.id: provider}):
        with TestClient(api_app) as client:
            login_with_api_key(client)
            response = client.post(f"/api/oauth/{provider.id}/connect?agent_name=general")

    assert response.status_code == 200
    params = parse_qs(urlparse(response.json()["auth_url"]).query)
    verifier_state = params["state"][0]
    assert params["code_challenge_method"] == ["S256"]
    code_challenge = params["code_challenge"][0]

    state_store = runtime_paths.storage_root / "oauth_state" / "oauth_state.json"
    stored = json.loads(state_store.read_text(encoding="utf-8"))
    pending_data = stored["states"][verifier_state]["data"]
    assert "oauth_code_verifier" not in pending_data
    code_verifier = pending_data["code_verifier"]
    assert 43 <= len(code_verifier) <= 128
    expected_challenge = (
        base64.urlsafe_b64encode(hashlib.sha256(code_verifier.encode("ascii")).digest()).decode("ascii").rstrip("=")
    )
    assert code_challenge == expected_challenge
    assert code_verifier not in response.json()["auth_url"]


@pytest.mark.parametrize(
    ("method", "path", "expected_status"),
    [
        ("POST", "/api/oauth/public_mail/connect?agent_name=general", 200),
        ("GET", "/api/oauth/public_mail/authorize?agent_name=general", 307),
    ],
)
@pytest.mark.parametrize(
    "public_url",
    [
        "https://oauth.mindroom.chat",
        "https://xn--mnchen-3ya.mindroom.chat",
        "https://xn--fa-hia.de",
    ],
)
def test_oauth_entrypoints_allow_dynamic_client_with_matching_https_redirect(
    tmp_path: Path,
    method: str,
    path: str,
    expected_status: int,
    public_url: str,
) -> None:
    runtime_paths = _runtime_paths(
        tmp_path,
        {
            constants.OWNER_MATRIX_USER_ID_ENV: "@alice:example.org",
            "MINDROOM_PUBLIC_URL": public_url,
        },
    )
    api_app = _make_test_app(runtime_paths, _config_payload())
    redirect_uri = f"{public_url}/api/oauth/public_mail/callback"
    get_runtime_credentials_manager(runtime_paths).save_credentials(
        "public_mail_oauth_client",
        {
            "client_id": "provisioned-client-id",
            "client_secret": "provisioned-client-secret",
            "redirect_uri": redirect_uri,
            OAUTH_DYNAMIC_CLIENT_REGISTERED_REDIRECT_URI_KEY: redirect_uri,
            "_source": "oauth_dynamic_client_registration",
            RUNTIME_BOOTSTRAPPED_CLIENT_CONFIG_KEY: True,
        },
    )
    provider = OAuthProvider(
        id="public_mail",
        display_name="Public Mail",
        authorization_url="https://auth.example.test/authorize",
        token_url="https://auth.example.test/token",
        scopes=("mail.read",),
        credential_service="public_mail_oauth",
        client_config_services=("public_mail_oauth_client",),
        pkce_code_challenge_method="S256",
    )

    with patch("mindroom.api.oauth.snapshot_oauth_providers", return_value={provider.id: provider}):
        with TestClient(api_app, base_url=public_url) as client:
            login_with_api_key(client)
            response = client.request(method, path, follow_redirects=False)

    assert response.status_code == expected_status


def test_only_connect_reports_a_callback_the_authorization_server_refused(tmp_path: Path) -> None:
    """Connect still names a refused callback, but passive status never attempts to register it."""
    runtime_paths = _runtime_paths(tmp_path, {constants.OWNER_MATRIX_USER_ID_ENV: "@alice:example.org"})
    api_app = _make_test_app(runtime_paths, _config_payload())
    provider = _fake_provider()
    refusal = (
        "The Test Drive authorization server refused to register MindRoom's new callback https://acme.mindroom.chat/cb."
    )

    with (
        patch("mindroom.api.oauth.snapshot_oauth_providers", return_value={provider.id: provider}),
        patch.object(
            OAuthProvider,
            "client_config_resolution_async",
            side_effect=OAuthCallbackRefusedError(refusal),
        ) as resolve,
        TestClient(api_app, base_url="http://localhost:8765") as client,
    ):
        login_with_api_key(client)
        status_response = client.get(f"/api/oauth/{provider.id}/status?agent_name=general")
        resolve.assert_not_awaited()
        connect_response = client.post(f"/api/oauth/{provider.id}/connect?agent_name=general")

    assert status_response.status_code == 200
    assert status_response.json()["connected"] is False
    assert (connect_response.status_code, connect_response.json()["detail"]) == (503, refusal)


def test_oauth_connect_from_the_dashboard_host_returns_to_the_dashboard(tmp_path: Path) -> None:
    """A flow started on `MINDROOM_DASHBOARD_URL` uses the public callback and tells the dashboard when it ends."""
    public_url = "https://chat.mindroom.chat"
    dashboard_url = "https://admin.mindroom.chat"
    runtime_paths = _runtime_paths(
        tmp_path,
        {
            **trusted_upstream_env(),
            "MINDROOM_PUBLIC_URL": public_url,
            "MINDROOM_DASHBOARD_URL": dashboard_url,
        },
    )
    api_app = _make_test_app(runtime_paths, _config_payload())
    redirect_uri = f"{public_url}/api/oauth/public_mail/callback"
    get_runtime_credentials_manager(runtime_paths).save_credentials(
        "public_mail_oauth_client",
        {
            "client_id": "provisioned-client-id",
            "client_secret": "provisioned-client-secret",
            "redirect_uri": redirect_uri,
            OAUTH_DYNAMIC_CLIENT_REGISTERED_REDIRECT_URI_KEY: redirect_uri,
            "_source": "oauth_dynamic_client_registration",
            RUNTIME_BOOTSTRAPPED_CLIENT_CONFIG_KEY: True,
        },
    )
    provider = OAuthProvider(
        id="public_mail",
        display_name="Public Mail",
        authorization_url="https://auth.example.test/authorize",
        token_url="https://auth.example.test/token",
        scopes=("mail.read",),
        credential_service="public_mail_oauth",
        client_config_services=("public_mail_oauth_client",),
        pkce_code_challenge_method="S256",
    )

    with patch("mindroom.api.oauth.snapshot_oauth_providers", return_value={provider.id: provider}):
        with TestClient(api_app, base_url=dashboard_url) as client:
            response = client.post(
                "/api/oauth/public_mail/connect?agent_name=general",
                headers={"X-Trusted-Jwt": trusted_upstream_headers()["X-Trusted-Jwt"], "Origin": dashboard_url},
            )

    assert response.status_code == 200, response.text
    state = parse_qs(urlparse(response.json()["auth_url"]).query)["state"][0]
    state_store = runtime_paths.storage_root / "oauth_state" / "oauth_state.json"
    pending = json.loads(state_store.read_text(encoding="utf-8"))["states"][state]["data"]
    assert pending["opener_origin"] == dashboard_url


_PUBLIC_ORIGIN = "https://chat.mindroom.chat"
_DASHBOARD_ORIGIN = "https://admin.mindroom.chat"


def _dashboard_host_app(tmp_path: Path, env: dict[str, str]) -> tuple[FastAPI, constants.RuntimePaths, OAuthProvider]:
    runtime_paths = _runtime_paths(
        tmp_path,
        {
            "TEST_OAUTH_CLIENT_ID": "client-id",
            "TEST_OAUTH_CLIENT_SECRET": "client-secret",
            "MINDROOM_PUBLIC_URL": _PUBLIC_ORIGIN,
            "MINDROOM_DASHBOARD_URL": _DASHBOARD_ORIGIN,
            **env,
        },
    )
    api_app = _make_test_app(runtime_paths, _config_payload(worker_scope="user_agent"))
    provider = _fake_provider(provider_id="google_drive", credential_service="google_drive_oauth")
    return api_app, runtime_paths, provider


def test_oauth_started_on_the_dashboard_host_finishes_under_trusted_upstream_auth(tmp_path: Path) -> None:
    """The access gateway signs requests on both hosts, so the public callback finishes without another sign-in."""
    api_app, runtime_paths, provider = _dashboard_host_app(tmp_path, trusted_upstream_env())
    signed = {"X-Trusted-Jwt": trusted_upstream_headers()["X-Trusted-Jwt"]}
    with patch("mindroom.api.oauth.snapshot_oauth_providers", return_value={provider.id: provider}):
        with TestClient(api_app, base_url=_DASHBOARD_ORIGIN) as dashboard:
            connect = dashboard.post(
                f"/api/oauth/{provider.id}/connect?agent_name=general",
                headers={**signed, "Origin": _DASHBOARD_ORIGIN},
            )
            assert connect.status_code == 200, connect.text
            state = _state_from_auth_url(connect.json()["auth_url"])
        with TestClient(api_app, base_url=_PUBLIC_ORIGIN) as public:
            finished = public.get(
                f"/api/oauth/{provider.id}/callback?code=test-code&state={state}",
                headers=signed,
                follow_redirects=False,
            )

    assert finished.status_code == 307, finished.text
    assert urlparse(finished.headers["location"]).path == f"/api/oauth/{provider.id}/success"
    assert _stored_oauth_credentials(provider, runtime_paths) is not None


@pytest.mark.parametrize(
    ("callback_uri", "request_hostname"),
    [
        ("https://m\u00fcnchen.mindroom.chat/api/oauth/demo/callback", "m\u00fcnchen.mindroom.chat"),
        ("https://fa\u00df.de/api/oauth/demo/callback", "fa\u00df.de"),
        ("https://fa\u00df.de/api/oauth/demo/callback", "fass.de"),
        ("https://xn--a.com/api/oauth/demo/callback", "xn--a.com"),
        ("https://[v1.foo]/api/oauth/demo/callback", "v1.foo"),
        ("https://0127.0.0.1/api/oauth/demo/callback", "0127.0.0.1"),
        ("https://127.0.0.0x/api/oauth/demo/callback", "127.0.0.0x"),
        ("https://mindroom.chat/api/oauth/demo/callback", "mindroom.chat."),
        ("https://mindroom.chat./api/oauth/demo/callback", "mindroom.chat"),
        ("https://oauth.mindroom.chat/api/oauth/demo/callback?", "oauth.mindroom.chat"),
        ("https://oauth.mindroom.chat/api/oauth/demo/callback#", "oauth.mindroom.chat"),
        ("https://oauth.mindroom.chat/api/oauth/demo/callback?#", "oauth.mindroom.chat"),
        ("https://8.8.8.8/api/oauth/demo/callback", "8.8.8.8"),
        (
            "https://[2001:4860:0000:0000:0000:0000:0000:8888]/api/oauth/demo/callback",
            "2001:4860::8888",
        ),
        ("https://224.0.0.1/api/oauth/demo/callback", "224.0.0.1"),
        ("https://[ff02::1]/api/oauth/demo/callback", "ff02::1"),
        ("https://[fec0::1]/api/oauth/demo/callback", "fec0::1"),
        ("https://192.0.0.8/api/oauth/demo/callback", "192.0.0.8"),
        ("https://[64:ff9b::7f00:1]/api/oauth/demo/callback", "64:ff9b::7f00:1"),
        ("https://[64:ff9b::c0a8:101]/api/oauth/demo/callback", "64:ff9b::c0a8:101"),
        ("https://service.local/api/oauth/demo/callback", "service.local"),
        ("https://service.example/api/oauth/demo/callback", "service.example"),
        ("https://service.example.com/api/oauth/demo/callback", "service.example.com"),
        ("https://service.example.net/api/oauth/demo/callback", "service.example.net"),
        ("https://service.example.org/api/oauth/demo/callback", "service.example.org"),
        ("https://service.invalid/api/oauth/demo/callback", "service.invalid"),
        ("https://service.test/api/oauth/demo/callback", "service.test"),
        ("https://service.onion/api/oauth/demo/callback", "service.onion"),
        ("https://service.alt/api/oauth/demo/callback", "service.alt"),
        ("https://service.arpa/api/oauth/demo/callback", "service.arpa"),
        ("https://service.in-addr.arpa/api/oauth/demo/callback", "service.in-addr.arpa"),
        (
            "https://metadata.google.internal/api/oauth/demo/callback",
            "metadata.google.internal",
        ),
    ],
)
def test_hosted_oauth_callback_rejects_browser_aliases_and_non_public_hosts(
    callback_uri: str,
    request_hostname: str,
) -> None:
    assert not is_valid_hosted_oauth_callback_for_request(callback_uri, request_hostname)


@pytest.mark.parametrize(
    ("method", "path"),
    [
        ("POST", "/api/oauth/public_mail/connect?agent_name=general"),
        ("GET", "/api/oauth/public_mail/authorize?agent_name=general"),
    ],
)
def test_oauth_entrypoints_reject_paired_client_from_remote_request(
    tmp_path: Path,
    method: str,
    path: str,
) -> None:
    runtime_paths = _runtime_paths(
        tmp_path,
        {constants.OWNER_MATRIX_USER_ID_ENV: "@alice:example.org"},
    )
    api_app = _make_test_app(runtime_paths, _config_payload())
    get_runtime_credentials_manager(runtime_paths).save_credentials(
        "public_mail_oauth_client",
        {
            "client_id": "provisioned-client-id",
            "client_secret": "provisioned-client-secret",
            RUNTIME_BOOTSTRAPPED_CLIENT_CONFIG_KEY: True,
        },
    )
    provider = OAuthProvider(
        id="public_mail",
        display_name="Public Mail",
        authorization_url="https://auth.example.test/authorize",
        token_url="https://auth.example.test/token",
        scopes=("mail.read",),
        credential_service="public_mail_oauth",
        client_config_services=("public_mail_oauth_client",),
        pkce_code_challenge_method="S256",
    )

    with patch("mindroom.api.oauth.snapshot_oauth_providers", return_value={provider.id: provider}):
        with TestClient(api_app, base_url="https://mindroom.example.test") as client:
            login_with_api_key(client)
            response = client.request(method, path)

    assert response.status_code == 503
    assert "available only when MindRoom is opened on localhost" in _error_detail(response)


@pytest.mark.parametrize(
    ("public_url", "stored_redirect_uri", "registered_redirect_uri", "request_base_url"),
    [
        (
            "https://oauth.mindroom.chat",
            "https://oauth.mindroom.chat/api/oauth/public_mail/callback",
            None,
            "https://oauth.mindroom.chat",
        ),
        (
            "https://callback.mindroom.chat",
            "https://callback.mindroom.chat/api/oauth/public_mail/callback",
            "https://callback.mindroom.chat/api/oauth/public_mail/callback",
            "https://dashboard.mindroom.chat",
        ),
        (
            "https://fa\u00df.de",
            "https://fa\u00df.de/api/oauth/public_mail/callback",
            "https://fa\u00df.de/api/oauth/public_mail/callback",
            "https://fass.de",
        ),
        (
            "https://app.mindroom.chat?tenant=one",
            "https://app.mindroom.chat?tenant=one/api/oauth/public_mail/callback",
            "https://app.mindroom.chat?tenant=one/api/oauth/public_mail/callback",
            "https://app.mindroom.chat",
        ),
        (
            "https://oauth.mindroom.chat",
            "https://other.mindroom.chat/api/oauth/public_mail/callback",
            "https://oauth.mindroom.chat/api/oauth/public_mail/callback",
            "https://oauth.mindroom.chat",
        ),
        (
            "https://oauth.mindroom.chat",
            "https://other.mindroom.chat/api/oauth/public_mail/callback",
            "https://other.mindroom.chat/api/oauth/public_mail/callback",
            "https://oauth.mindroom.chat",
        ),
        ("https://oauth.mindroom.chat", None, None, "https://oauth.mindroom.chat"),
        (
            "http://oauth.mindroom.chat",
            "http://oauth.mindroom.chat/api/oauth/public_mail/callback",
            "http://oauth.mindroom.chat/api/oauth/public_mail/callback",
            "http://oauth.mindroom.chat",
        ),
        (
            "https://localhost:8000",
            "https://localhost:8000/api/oauth/public_mail/callback",
            "https://localhost:8000/api/oauth/public_mail/callback",
            "https://oauth.mindroom.chat",
        ),
        (
            "https://127.0.0.2:8000",
            "https://127.0.0.2:8000/api/oauth/public_mail/callback",
            "https://127.0.0.2:8000/api/oauth/public_mail/callback",
            "https://oauth.mindroom.chat",
        ),
        (
            "https://localhost.:8000",
            "https://localhost.:8000/api/oauth/public_mail/callback",
            "https://localhost.:8000/api/oauth/public_mail/callback",
            "https://oauth.mindroom.chat",
        ),
        (
            "https://[::]:8000",
            "https://[::]:8000/api/oauth/public_mail/callback",
            "https://[::]:8000/api/oauth/public_mail/callback",
            "https://oauth.mindroom.chat",
        ),
        (
            "https://[fc00::1]:8000",
            "https://[fc00::1]:8000/api/oauth/public_mail/callback",
            "https://[fc00::1]:8000/api/oauth/public_mail/callback",
            "https://oauth.mindroom.chat",
        ),
        (
            "https://[::ffff:192.168.1.1]:8000",
            "https://[::ffff:192.168.1.1]:8000/api/oauth/public_mail/callback",
            "https://[::ffff:192.168.1.1]:8000/api/oauth/public_mail/callback",
            "https://oauth.mindroom.chat",
        ),
        (
            "https://mindroom.chat:invalid",
            "https://mindroom.chat:invalid/api/oauth/public_mail/callback",
            "https://mindroom.chat:invalid/api/oauth/public_mail/callback",
            "https://oauth.mindroom.chat",
        ),
        *[
            (
                f"https://{hostname}:8000",
                f"https://{hostname}:8000/api/oauth/public_mail/callback",
                f"https://{hostname}:8000/api/oauth/public_mail/callback",
                "https://oauth.mindroom.chat",
            )
            for hostname in (
                "2130706433",
                "127.1",
                "0x7f000001",
                "0177.0.0.1",
                "0",
                "0.0.0.0",  # noqa: S104
                "192.168.1.1",
                "169.254.169.254",
                "localhost\\@example.com",
                "user@example.com",
                "%6cocalhost",
                "%31%32%37.0.0.1",
                "127\u30020\u30020\u30021",
                "\uff11\uff12\uff17.\uff10.\uff10.\uff11",
                "\uff4c\uff4f\uff43\uff41\uff4c\uff48\uff4f\uff53\uff54",
            )
        ],
    ],
)
@pytest.mark.parametrize(
    ("method", "path"),
    [
        ("POST", "/api/oauth/public_mail/connect?agent_name=general"),
        ("GET", "/api/oauth/public_mail/authorize?agent_name=general"),
    ],
)
def test_oauth_entrypoints_reject_dynamic_client_without_exact_https_redirect(
    tmp_path: Path,
    public_url: str,
    stored_redirect_uri: str | None,
    registered_redirect_uri: str | None,
    request_base_url: str,
    method: str,
    path: str,
) -> None:
    runtime_paths = _runtime_paths(
        tmp_path,
        {
            constants.OWNER_MATRIX_USER_ID_ENV: "@alice:example.org",
            "MINDROOM_PUBLIC_URL": public_url,
        },
    )
    api_app = _make_test_app(runtime_paths, _config_payload())
    client_credentials = {
        "client_id": "provisioned-client-id",
        "client_secret": "provisioned-client-secret",
        "_source": "oauth_dynamic_client_registration",
        RUNTIME_BOOTSTRAPPED_CLIENT_CONFIG_KEY: True,
    }
    if stored_redirect_uri is not None:
        client_credentials["redirect_uri"] = stored_redirect_uri
    if registered_redirect_uri is not None:
        client_credentials[OAUTH_DYNAMIC_CLIENT_REGISTERED_REDIRECT_URI_KEY] = registered_redirect_uri
    get_runtime_credentials_manager(runtime_paths).save_credentials(
        "public_mail_oauth_client",
        client_credentials,
    )
    provider = OAuthProvider(
        id="public_mail",
        display_name="Public Mail",
        authorization_url="https://auth.example.test/authorize",
        token_url="https://auth.example.test/token",
        scopes=("mail.read",),
        credential_service="public_mail_oauth",
        client_config_services=("public_mail_oauth_client",),
        pkce_code_challenge_method="S256",
    )

    with patch("mindroom.api.oauth.snapshot_oauth_providers", return_value={provider.id: provider}):
        # Most cases send the request from another origin than the deployment's, as a split-origin dashboard does.
        with TestClient(api_app, base_url=request_base_url, headers=_DASHBOARD_BEARER) as client:
            response = client.request(method, path)

    assert response.status_code == 503
    assert "available only when MindRoom is opened on localhost" in _error_detail(response)


@pytest.mark.parametrize("response_scope", [None, "scope.write"])
def test_provider_exchange_and_refresh_use_oauth_client(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    response_scope: str | None,
) -> None:
    runtime_paths = _runtime_paths(
        tmp_path,
        {
            "TEST_OAUTH_CLIENT_ID": "client-id",
            "TEST_OAUTH_CLIENT_SECRET": "client-secret",
            constants.OWNER_MATRIX_USER_ID_ENV: "@alice:example.org",
        },
    )
    provider = _fake_provider()
    provider = OAuthProvider(
        id=provider.id,
        display_name=provider.display_name,
        authorization_url=provider.authorization_url,
        token_url=provider.token_url,
        scopes=provider.scopes,
        credential_service=provider.credential_service,
        client_config_services=provider.client_config_services,
    )
    seen: dict[str, Any] = {}

    class FakeOAuth2Client:
        def __init__(self, **kwargs: object) -> None:
            seen.setdefault("init_kwargs", []).append(kwargs)

        async def __aenter__(self) -> FakeOAuth2Client:
            return self

        async def __aexit__(self, *_args: object) -> None:
            return None

        def register_compliance_hook(self, _hook_type: str, _hook: object) -> None:
            return None

        async def fetch_token(self, url: str, **kwargs: object) -> dict[str, Any]:
            seen["fetch"] = {"url": url, **kwargs}
            return {
                "access_token": "access-token",
                "refresh_token": "refresh-token",
                "token_type": "Bearer",
                "scope": response_scope,
                "expires_at": 1234.0,
            }

        async def refresh_token(self, url: str, **kwargs: object) -> dict[str, Any]:
            seen["refresh"] = {"url": url, **kwargs}
            return {
                "access_token": "refreshed-access-token",
                "token_type": "Bearer",
                "scope": "scope.read",
                "expires_in": 300,
            }

    monkeypatch.setattr("authlib.integrations.httpx_client.AsyncOAuth2Client", FakeOAuth2Client)
    monkeypatch.setattr("mindroom.oauth.providers.time.time", lambda: 1000.0)

    result = asyncio.run(provider.exchange_code("auth-code", runtime_paths, token_url=provider.token_url))
    refreshed = asyncio.run(
        provider.refresh_token_data(
            {
                "token": "expired-access-token",
                "refresh_token": "refresh-token",
                "token_uri": provider.token_url,
                "client_id": "client-id",
                "scopes": ["scope.read"],
                "expires_at": 900.0,
            },
            runtime_paths,
        ),
    )

    assert seen["init_kwargs"][0]["token_endpoint_auth_method"] == "client_secret_post"
    assert seen["fetch"] == {
        "url": provider.token_url,
        "code": "auth-code",
        "grant_type": "authorization_code",
    }
    assert seen["refresh"] == {
        "url": provider.token_url,
        "refresh_token": "refresh-token",
    }
    assert result.token_data["token"] == "access-token"
    assert result.token_data["scopes"] == (["scope.write"] if response_scope else list(provider.scopes))
    assert result.token_data["_source"] == "oauth"
    assert result.token_data["_oauth_provider"] == provider.id
    assert result.token_data["refresh_token"] == "refresh-token"
    assert result.token_data["expires_at"] == 1234.0
    assert refreshed is not None
    assert refreshed["token"] == "refreshed-access-token"
    assert refreshed["refresh_token"] == "refresh-token"
    assert refreshed["expires_at"] == 1300.0


def test_provider_refresh_token_data_skips_unexpired_access_token(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runtime_paths = _runtime_paths(
        tmp_path,
        {
            "TEST_OAUTH_CLIENT_ID": "client-id",
            "TEST_OAUTH_CLIENT_SECRET": "client-secret",
            constants.OWNER_MATRIX_USER_ID_ENV: "@alice:example.org",
        },
    )
    provider = _fake_provider()
    seen: dict[str, bool] = {}

    class FakeOAuth2Client:
        def __init__(self, **_kwargs: object) -> None:
            seen["created"] = True

    monkeypatch.setattr("authlib.integrations.httpx_client.AsyncOAuth2Client", FakeOAuth2Client)
    monkeypatch.setattr("mindroom.oauth.providers.time.time", lambda: 1000.0)

    refreshed = asyncio.run(
        provider.refresh_token_data(
            {
                "token": "valid-access-token",
                "refresh_token": "refresh-token",
                "client_id": "client-id",
                "scopes": ["scope.read"],
                "expires_at": 1200.0,
            },
            runtime_paths,
        ),
    )

    assert refreshed is None
    assert "created" not in seen


@pytest.mark.parametrize("oauth_error", ["invalid_grant", "invalid_refresh_token"])
def test_provider_refresh_token_data_sanitizes_terminal_error_body(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    oauth_error: str,
) -> None:
    runtime_paths = _runtime_paths(
        tmp_path,
        {
            "TEST_OAUTH_CLIENT_ID": "client-id",
            "TEST_OAUTH_CLIENT_SECRET": "client-secret",
            constants.OWNER_MATRIX_USER_ID_ENV: "@alice:example.org",
        },
    )
    provider = _fake_provider()

    class FakeOAuth2Client:
        def __init__(self, **_kwargs: object) -> None:
            pass

        async def __aenter__(self) -> FakeOAuth2Client:
            return self

        async def __aexit__(self, *_args: object) -> None:
            return None

        def register_compliance_hook(self, _hook_type: str, _hook: object) -> None:
            return None

        async def refresh_token(self, url: str, **_kwargs: object) -> dict[str, Any]:
            request = httpx2.Request("POST", url)
            response = httpx2.Response(
                400,
                json={
                    "error": oauth_error,
                    "error_description": "refresh grant rejected",
                    "access_token": "provider-leaked-access-token",
                    "refresh_token": "provider-leaked-refresh-token",
                },
                request=request,
            )
            msg = "Bad Request"
            raise httpx2.HTTPStatusError(msg, request=request, response=response)

    monkeypatch.setattr("authlib.integrations.httpx_client.AsyncOAuth2Client", FakeOAuth2Client)
    monkeypatch.setattr("mindroom.oauth.providers.time.time", lambda: 1000.0)

    with pytest.raises(OAuthRefreshRejectedError) as exc_info:
        asyncio.run(
            provider.refresh_token_data(
                {
                    "token": "stored-access-token-secret",
                    "refresh_token": "stored-refresh-token-secret",
                    "token_uri": provider.token_url,
                    "client_id": "client-id",
                    "scopes": ["scope.read"],
                    "expires_at": 900.0,
                },
                runtime_paths,
            ),
        )

    message = str(exc_info.value)
    assert message == "OAuth token refresh failed"
    assert exc_info.value.oauth_error == oauth_error
    assert exc_info.value.oauth_error_description is None
    assert "stored-access-token-secret" not in message
    assert "stored-refresh-token-secret" not in message
    assert "provider-leaked-access-token" not in message
    assert "provider-leaked-refresh-token" not in message


def test_provider_refresh_token_data_handles_non_utf8_oauth_error_body(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runtime_paths = _runtime_paths(
        tmp_path,
        {
            "TEST_OAUTH_CLIENT_ID": "client-id",
            "TEST_OAUTH_CLIENT_SECRET": "client-secret",
            constants.OWNER_MATRIX_USER_ID_ENV: "@alice:example.org",
        },
    )
    provider = _fake_provider()

    class FakeOAuth2Client:
        def __init__(self, **_kwargs: object) -> None:
            pass

        async def __aenter__(self) -> FakeOAuth2Client:
            return self

        async def __aexit__(self, *_args: object) -> None:
            return None

        def register_compliance_hook(self, _hook_type: str, _hook: object) -> None:
            return None

        async def refresh_token(self, url: str, **_kwargs: object) -> dict[str, Any]:
            request = httpx2.Request("POST", url)
            response = httpx2.Response(400, content=b"\xff", request=request)
            msg = "Bad Request"
            raise httpx2.HTTPStatusError(msg, request=request, response=response)

    monkeypatch.setattr("authlib.integrations.httpx_client.AsyncOAuth2Client", FakeOAuth2Client)
    monkeypatch.setattr("mindroom.oauth.providers.time.time", lambda: 1000.0)

    with pytest.raises(OAuthProviderError) as exc_info:
        asyncio.run(
            provider.refresh_token_data(
                {
                    "token": "stored-access-token-secret",
                    "refresh_token": "stored-refresh-token-secret",
                    "token_uri": provider.token_url,
                    "client_id": "client-id",
                    "scopes": ["scope.read"],
                    "expires_at": 900.0,
                },
                runtime_paths,
            ),
        )

    assert str(exc_info.value) == "OAuth token refresh failed"
    assert type(exc_info.value.__cause__) is httpx2.HTTPStatusError


@pytest.mark.parametrize("returned_refresh_token", [None, ""], ids=["null", "empty"])
def test_provider_refresh_token_data_preserves_existing_refresh_token_when_response_value_is_unusable(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    returned_refresh_token: str | None,
) -> None:
    runtime_paths = _runtime_paths(
        tmp_path,
        {"TEST_OAUTH_CLIENT_ID": "client-id", "TEST_OAUTH_CLIENT_SECRET": "client-secret"},
    )
    provider = _fake_provider()

    class FakeOAuth2Client:
        def __init__(self, **_kwargs: object) -> None:
            pass

        async def __aenter__(self) -> FakeOAuth2Client:
            return self

        async def __aexit__(self, *_args: object) -> None:
            return None

        def register_compliance_hook(self, _hook_type: str, _hook: object) -> None:
            return None

        async def refresh_token(self, _url: str, **_kwargs: object) -> dict[str, Any]:
            return {
                "access_token": "refreshed-access-token",
                "refresh_token": returned_refresh_token,
                "expires_in": 300,
            }

    monkeypatch.setattr("authlib.integrations.httpx_client.AsyncOAuth2Client", FakeOAuth2Client)
    monkeypatch.setattr("mindroom.oauth.providers.time.time", lambda: 1000.0)

    refreshed = asyncio.run(
        provider.refresh_token_data(
            {
                "token": "expired-access-token",
                "refresh_token": "stored-refresh-token",
                "token_uri": provider.token_url,
                "client_id": "client-id",
                "scopes": ["scope.read"],
                "expires_at": 900.0,
            },
            runtime_paths,
        ),
    )

    assert refreshed is not None
    assert refreshed["token"] == "refreshed-access-token"
    assert refreshed["refresh_token"] == "stored-refresh-token"


@pytest.mark.parametrize(
    ("stored_scope_fields", "response_fields", "requested_scope", "expected_scopes"),
    [
        pytest.param({"scopes": ["scope.read"]}, {}, None, ["scope.read"], id="stored-list"),
        pytest.param({"scopes": ["scope.write"]}, {}, None, ["scope.write"], id="changed-config"),
        pytest.param({"scopes": []}, {}, None, [], id="empty-list"),
        pytest.param(
            {"scope": " scope.write \t scope.extra "},
            {},
            None,
            ["scope.write", "scope.extra"],
            id="stored-string",
        ),
        pytest.param({"scopes": None, "scope": "scope.write"}, {}, None, ["scope.write"], id="invalid-list"),
        pytest.param(
            {"scopes": ["scope.read"], "scope": "scope.write"},
            {},
            None,
            ["scope.read"],
            id="list-precedence",
        ),
        pytest.param({"scopes": [], "scope": "scope.write"}, {}, None, [], id="empty-list-precedence"),
        pytest.param({"scope": " "}, {}, None, [], id="empty-string"),
        pytest.param({}, {}, None, [], id="unknown-grant"),
        pytest.param({"scope": "scope.write"}, {}, "scope.read", ["scope.read"], id="requested-string"),
        pytest.param(
            {"scope": "scope.write"},
            {"scope": "scope.extra"},
            "scope.read",
            ["scope.extra"],
            id="response-string",
        ),
        pytest.param(
            {"scopes": ["scope.read", "scope.write"]},
            {"permissions": ["scope.write"]},
            None,
            ["scope.write"],
            id="parser-narrowed-grant",
        ),
        pytest.param({"scopes": ["scope.read"]}, {"permissions": []}, None, [], id="parser-empty-grant"),
        pytest.param(
            {"scope": "scope.write"},
            {"permissions": ["scope.extra"]},
            "scope.read",
            ["scope.extra"],
            id="parser-precedence",
        ),
    ],
)
def test_provider_refresh_token_data_stamps_core_metadata_for_custom_parser(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    stored_scope_fields: dict[str, Any],
    response_fields: dict[str, Any],
    requested_scope: str | None,
    expected_scopes: list[str],
) -> None:
    runtime_paths = _runtime_paths(
        tmp_path,
        {"TEST_OAUTH_CLIENT_ID": "client-id", "TEST_OAUTH_CLIENT_SECRET": "client-secret"},
    )

    def _parse_minimal_token(
        _provider: OAuthProvider,
        token_response: dict[str, Any],
        _client_config: OAuthClientConfig,
        _runtime_paths: constants.RuntimePaths,
    ) -> OAuthTokenResult:
        token_data = {
            "token": token_response["access_token"],
            "refresh_token": token_response["refresh_token"],
        }
        if isinstance(token_response.get("permissions"), list):
            token_data["scopes"] = token_response["permissions"]
        return OAuthTokenResult(token_data=token_data)

    provider = OAuthProvider(
        id="custom_refresh",
        display_name="Custom Refresh",
        authorization_url="https://auth.example.test/custom_refresh/authorize",
        token_url="https://auth.example.test/custom_refresh/token",
        scopes=("scope.read",),
        credential_service="custom_refresh_oauth",
        client_config_services=("test_drive_oauth_client",),
        token_parser=_parse_minimal_token,
        extra_token_params={"scope": requested_scope} if requested_scope is not None else {},
    )

    class FakeOAuth2Client:
        def __init__(self, **_kwargs: object) -> None:
            pass

        async def __aenter__(self) -> FakeOAuth2Client:
            return self

        async def __aexit__(self, *_args: object) -> None:
            return None

        def register_compliance_hook(self, _hook_type: str, _hook: object) -> None:
            return None

        async def refresh_token(self, _url: str, **_kwargs: object) -> dict[str, Any]:
            return {
                "access_token": "refreshed-access-token",
                "expires_in": 300,
                **response_fields,
            }

    monkeypatch.setattr("authlib.integrations.httpx_client.AsyncOAuth2Client", FakeOAuth2Client)
    monkeypatch.setattr("mindroom.oauth.providers.time.time", lambda: 1000.0)

    refreshed = asyncio.run(
        provider.refresh_token_data(
            {
                "token": "expired-access-token",
                "refresh_token": "stored-refresh-token",
                "token_uri": provider.token_url,
                "client_id": "client-id",
                **stored_scope_fields,
                "expires_at": 900.0,
            },
            runtime_paths,
        ),
    )

    assert refreshed is not None
    assert refreshed["token"] == "refreshed-access-token"
    assert refreshed["refresh_token"] == "stored-refresh-token"
    assert refreshed["client_id"] == "client-id"
    assert refreshed["scopes"] == expected_scopes
    assert refreshed["_source"] == "oauth"
    assert refreshed["_oauth_provider"] == provider.id
    assert refreshed["token_uri"] == provider.token_url


def test_provider_refresh_token_data_preserves_verified_claims_for_default_parser(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runtime_paths = _runtime_paths(
        tmp_path,
        {"TEST_OAUTH_CLIENT_ID": "client-id", "TEST_OAUTH_CLIENT_SECRET": "client-secret"},
    )
    provider = _fake_provider(allowed_email_domains=("example.com",))

    class FakeOAuth2Client:
        def __init__(self, **_kwargs: object) -> None:
            pass

        async def __aenter__(self) -> FakeOAuth2Client:
            return self

        async def __aexit__(self, *_args: object) -> None:
            return None

        def register_compliance_hook(self, _hook_type: str, _hook: object) -> None:
            return None

        async def refresh_token(self, _url: str, **_kwargs: object) -> dict[str, Any]:
            return {
                "access_token": "refreshed-access-token",
                "expires_in": 300,
            }

    monkeypatch.setattr("authlib.integrations.httpx_client.AsyncOAuth2Client", FakeOAuth2Client)
    monkeypatch.setattr("mindroom.oauth.providers.time.time", lambda: 1000.0)

    refreshed = asyncio.run(
        provider.refresh_token_data(
            {
                "token": "expired-access-token",
                "refresh_token": "stored-refresh-token",
                "token_uri": provider.token_url,
                "client_id": "client-id",
                "scopes": ["scope.read"],
                "expires_at": 900.0,
                "_oauth_claims": {"email": "alice@example.com", "email_verified": True},
                "_oauth_claims_verified": True,
            },
            runtime_paths,
        ),
    )

    assert refreshed is not None
    assert refreshed["_oauth_claims"] == {"email": "alice@example.com", "email_verified": True}
    assert refreshed["_oauth_claims_verified"] is True


def test_google_provider_refresh_preserves_verified_claim_summary(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runtime_paths = _runtime_paths(tmp_path)
    get_runtime_credentials_manager(runtime_paths).save_credentials(
        "google_drive_oauth_client",
        {
            "client_id": "client-id",
            "client_secret": "client-secret",
            "_source": "ui",
        },
    )
    provider = google_oauth_provider("google_drive")
    seen: dict[str, Any] = {}

    class FakeOAuth2Client:
        def __init__(self, **kwargs: object) -> None:
            seen["init_kwargs"] = kwargs

        async def __aenter__(self) -> FakeOAuth2Client:
            return self

        async def __aexit__(self, *_args: object) -> None:
            return None

        def register_compliance_hook(self, _hook_type: str, _hook: object) -> None:
            return None

        async def refresh_token(self, url: str, **kwargs: object) -> dict[str, Any]:
            seen["refresh"] = {"url": url, **kwargs}
            return {
                "access_token": "refreshed-google-access-token",
                "expires_in": 300,
            }

    monkeypatch.setattr("authlib.integrations.httpx_client.AsyncOAuth2Client", FakeOAuth2Client)
    monkeypatch.setattr("mindroom.oauth.providers.time.time", lambda: 1000.0)

    refreshed = asyncio.run(
        provider.refresh_token_data(
            {
                "token": "expired-google-access-token",
                "refresh_token": "google-refresh-token",
                "token_uri": provider.token_url,
                "client_id": "client-id",
                "scopes": list(provider.scopes),
                "expires_at": 900.0,
                "_oauth_claims": {
                    "email": "alice@example.com",
                    "email_verified": True,
                    "hd": "example.com",
                },
                "_oauth_claims_verified": True,
            },
            runtime_paths,
        ),
    )

    assert seen["refresh"] == {
        "url": provider.token_url,
        "refresh_token": "google-refresh-token",
    }
    assert refreshed is not None
    assert refreshed["token"] == "refreshed-google-access-token"
    assert refreshed["refresh_token"] == "google-refresh-token"
    assert refreshed["_oauth_claims"] == {
        "email": "alice@example.com",
        "email_verified": True,
        "hd": "example.com",
    }
    assert refreshed["_oauth_claims_verified"] is True


def test_pkce_provider_exchange_sends_code_verifier(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runtime_paths = _runtime_paths(
        tmp_path,
        {"TEST_OAUTH_CLIENT_ID": "client-id", "TEST_OAUTH_CLIENT_SECRET": "client-secret"},
    )
    provider = OAuthProvider(
        id="test_drive",
        display_name="Test Drive",
        authorization_url="https://auth.example.test/test_drive/authorize",
        token_url="https://auth.example.test/test_drive/token",
        scopes=("scope.read",),
        credential_service="test_drive_oauth",
        client_config_services=("test_drive_oauth_client",),
        pkce_code_challenge_method="S256",
    )
    seen: dict[str, Any] = {}

    class FakeOAuth2Client:
        def __init__(self, **kwargs: object) -> None:
            seen["init_kwargs"] = kwargs

        async def __aenter__(self) -> FakeOAuth2Client:
            return self

        async def __aexit__(self, *_args: object) -> None:
            return None

        def register_compliance_hook(self, _hook_type: str, _hook: object) -> None:
            return None

        async def fetch_token(self, url: str, **kwargs: object) -> dict[str, Any]:
            seen["fetch"] = {"url": url, **kwargs}
            return {
                "access_token": "access-token",
                "refresh_token": "refresh-token",
                "token_type": "Bearer",
                "scope": "scope.read",
            }

    monkeypatch.setattr("authlib.integrations.httpx_client.AsyncOAuth2Client", FakeOAuth2Client)

    result = asyncio.run(
        provider.exchange_code(
            "auth-code",
            runtime_paths,
            token_url=provider.token_url,
            code_verifier="pkce-verifier",
        ),
    )

    assert seen["fetch"] == {
        "url": provider.token_url,
        "code": "auth-code",
        "grant_type": "authorization_code",
        "code_verifier": "pkce-verifier",
    }
    assert result.token_data["token"] == "access-token"


def test_custom_token_parser_exchange_receives_provider_payload_and_core_stamps_endpoint(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runtime_paths = _runtime_paths(
        tmp_path,
        {"TEST_OAUTH_CLIENT_ID": "client-id", "TEST_OAUTH_CLIENT_SECRET": "client-secret"},
    )
    seen_response: dict[str, Any] = {}

    def _parse_minimal_token(
        _provider: OAuthProvider,
        token_response: dict[str, Any],
        _client_config: OAuthClientConfig,
        _runtime_paths: constants.RuntimePaths,
    ) -> OAuthTokenResult:
        seen_response.update(token_response)
        return OAuthTokenResult(token_data={"token": token_response["access_token"]})

    provider = OAuthProvider(
        id="custom_parser",
        display_name="Custom Parser",
        authorization_url="https://auth.example.test/custom_parser/authorize",
        token_url="https://auth.example.test/custom_parser/token",
        scopes=("scope.read",),
        credential_service="custom_parser_oauth",
        client_config_services=("test_drive_oauth_client",),
        token_parser=_parse_minimal_token,
    )

    class FakeOAuth2Client:
        def __init__(self, **_kwargs: object) -> None:
            pass

        async def __aenter__(self) -> FakeOAuth2Client:
            return self

        async def __aexit__(self, *_args: object) -> None:
            return None

        def register_compliance_hook(self, _hook_type: str, _hook: object) -> None:
            return None

        async def fetch_token(self, _url: str, **_kwargs: object) -> dict[str, Any]:
            return {"access_token": "access-token"}

    monkeypatch.setattr("authlib.integrations.httpx_client.AsyncOAuth2Client", FakeOAuth2Client)

    result = asyncio.run(provider.exchange_code("auth-code", runtime_paths, token_url=provider.token_url))

    assert seen_response == {"access_token": "access-token"}
    assert result.token_data["token_uri"] == provider.token_url


def test_pkce_custom_token_exchanger_receives_code_verifier(tmp_path: Path) -> None:
    seen: dict[str, str | None] = {}

    async def _exchange(
        provider: OAuthProvider,
        code: str,
        _client_config: object,
        _runtime_paths: object,
        code_verifier: str | None,
    ) -> OAuthTokenResult:
        seen["code"] = code
        seen["code_verifier"] = code_verifier
        return OAuthTokenResult(token_data={"token": f"{provider.id}-access-token"})

    runtime_paths = _runtime_paths(
        tmp_path,
        {"TEST_OAUTH_CLIENT_ID": "client-id", "TEST_OAUTH_CLIENT_SECRET": "client-secret"},
    )
    provider = OAuthProvider(
        id="custom_pkce_drive",
        display_name="Custom PKCE Drive",
        authorization_url="https://auth.example.test/custom_pkce/authorize",
        token_url="https://auth.example.test/custom_pkce/token",
        scopes=("scope.read",),
        credential_service="custom_pkce_drive_oauth",
        client_config_services=("test_drive_oauth_client",),
        pkce_code_challenge_method="S256",
        token_exchanger=_exchange,
    )

    result = asyncio.run(
        provider.exchange_code(
            "test-code",
            runtime_paths,
            token_url=provider.token_url,
            code_verifier="pkce-verifier",
        ),
    )

    assert seen == {"code": "test-code", "code_verifier": "pkce-verifier"}
    assert result.token_data["token"] == "custom_pkce_drive-access-token"


def test_custom_token_exchanger_metadata_is_stamped_by_core(tmp_path: Path) -> None:
    async def _exchange(
        provider: OAuthProvider,
        code: str,
        _client_config: object,
        _runtime_paths: object,
        code_verifier: str | None,
    ) -> OAuthTokenResult:
        assert code == "test-code"
        assert code_verifier is None
        return OAuthTokenResult(token_data={"token": f"{provider.id}-access-token"})

    runtime_paths = _runtime_paths(
        tmp_path,
        {"TEST_OAUTH_CLIENT_ID": "client-id", "TEST_OAUTH_CLIENT_SECRET": "client-secret"},
    )
    provider = OAuthProvider(
        id="custom_drive",
        display_name="Custom Drive",
        authorization_url="https://auth.example.test/custom/authorize",
        token_url="https://auth.example.test/custom/token",
        scopes=("scope.read",),
        credential_service="custom_drive_oauth",
        client_config_services=("test_drive_oauth_client",),
        token_exchanger=_exchange,
    )

    result = asyncio.run(provider.exchange_code("test-code", runtime_paths, token_url=provider.token_url))
    safe_result = provider.token_result_with_safe_claims(result)

    assert safe_result.token_data["_source"] == "oauth"
    assert safe_result.token_data["_oauth_provider"] == provider.id
    assert safe_result.token_data["client_id"] == "client-id"
    assert safe_result.token_data["scopes"] == ["scope.read"]
    assert safe_result.token_data["token_uri"] == provider.token_url


def test_safe_token_result_drops_raw_id_token() -> None:
    provider = OAuthProvider(
        id="custom_mail",
        display_name="Custom Mail",
        authorization_url="https://auth.example.test/custom/authorize",
        token_url="https://auth.example.test/custom/token",
        scopes=("mail.read",),
        credential_service="custom_mail_oauth",
        client_config_services=("custom_mail_oauth_client",),
    )

    safe_result = provider.token_result_with_safe_claims(
        OAuthTokenResult(
            token_data={
                "token": "access-token",
                "_id_token": "header.payload.signature",
                "id_token": "standard.header.payload",
                "client_secret": "stored-client-secret",
                "_oauth_claims": {"email": "unverified@example.test"},
            },
            claims={"email": "alice@example.com", "sub": "google-subject"},
            claims_verified=True,
        ),
    )

    assert "_id_token" not in safe_result.token_data
    assert "id_token" not in safe_result.token_data
    assert "client_secret" not in safe_result.token_data
    assert safe_result.token_data["_oauth_claims"] == {
        "email": "alice@example.com",
        "sub": "google-subject",
    }
    assert safe_result.token_data["_oauth_claims_verified"] is True


def test_safe_token_result_does_not_persist_unverified_claims() -> None:
    provider = OAuthProvider(
        id="custom_mail",
        display_name="Custom Mail",
        authorization_url="https://auth.example.test/custom/authorize",
        token_url="https://auth.example.test/custom/token",
        scopes=("mail.read",),
        credential_service="custom_mail_oauth",
        client_config_services=("custom_mail_oauth_client",),
    )

    safe_result = provider.token_result_with_safe_claims(
        OAuthTokenResult(
            token_data={"token": "access-token"},
            claims={"email": "alice@example.com", "email_verified": True},
            claims_verified=False,
        ),
    )

    assert "_oauth_claims" not in safe_result.token_data
    assert "_oauth_claims_verified" not in safe_result.token_data


def test_safe_token_result_preserves_verified_claims_for_custom_validator(tmp_path: Path) -> None:
    def _validate_org(context: _OAuthClaimValidationContext) -> None:
        if context.claims.get("org_id") != "acme":
            msg = "OAuth account organization is not allowed"
            raise OAuthClaimValidationError(msg)

    provider = OAuthProvider(
        id="custom_mail",
        display_name="Custom Mail",
        authorization_url="https://auth.example.test/custom/authorize",
        token_url="https://auth.example.test/custom/token",
        scopes=("mail.read",),
        credential_service="custom_mail_oauth",
        client_config_services=("custom_mail_oauth_client",),
        claim_validator=_validate_org,
    )
    runtime_paths = _runtime_paths(tmp_path, {})
    result = OAuthTokenResult(
        token_data={"token": "access-token", "scopes": ["mail.read"]},
        claims={
            "sub": "custom-subject",
            "email": "alice@example.com",
            "email_verified": True,
            "org_id": "acme",
        },
        claims_verified=True,
    )

    provider.validate_claims(result, runtime_paths)
    safe_result = provider.token_result_with_safe_claims(result)

    assert safe_result.token_data["_oauth_claims"]["org_id"] == "acme"
    assert oauth_credentials_satisfy_identity_policy(provider, runtime_paths, safe_result.token_data)


def test_google_drive_refresh_parser_accepts_existing_verified_claim_summary(tmp_path: Path) -> None:
    runtime_paths = _runtime_paths(tmp_path)
    provider = google_oauth_provider("google_drive")
    assert provider.token_parser is not None
    assert provider.credential_service == "google_drive_oauth"
    assert provider.tool_config_service == "google_drive"

    result = provider.token_parser(
        provider,
        {
            "access_token": "refreshed-access",
            "expires_at": 2234.0,
            "_oauth_claims": {"email": "alice@example.com", "hd": "example.com"},
            "_oauth_claims_verified": True,
        },
        OAuthClientConfig(
            client_id="client-id",
            client_secret="client-secret",
            redirect_uri="http://localhost/callback",
        ),
        runtime_paths,
    )

    assert result.token_data["token"] == "refreshed-access"
    assert result.token_data["expires_at"] == 2234.0
    assert "_id_token" not in result.token_data
    assert result.claims["email"] == "alice@example.com"
    assert result.claims_verified is True


def test_google_oauth_client_config_prefers_stored_provider_config(tmp_path: Path) -> None:
    runtime_paths = _runtime_paths(tmp_path)
    manager = get_runtime_credentials_manager(runtime_paths)
    manager.save_credentials(
        "google_drive_oauth_client",
        {
            "client_id": "stored-client-id",
            "client_secret": "stored-client-secret",
            "redirect_uri": "https://stored.example.test/callback",
            "_source": "ui",
        },
    )

    client_config = google_oauth_provider("google_drive").client_config(runtime_paths)

    assert client_config == OAuthClientConfig(
        client_id="stored-client-id",
        client_secret="stored-client-secret",
        redirect_uri="https://stored.example.test/callback",
    )


def test_google_oauth_client_config_ignores_env_for_public_deployment(tmp_path: Path) -> None:
    runtime_paths = _runtime_paths(
        tmp_path,
        {
            "GOOGLE_CLIENT_ID": "env-client-id",
            "GOOGLE_CLIENT_SECRET": "env-client-secret",
            "MINDROOM_PUBLIC_URL": "https://mindroom.example.test",
        },
    )

    client_config = google_oauth_provider("google_drive").client_config(runtime_paths)

    assert client_config is None


def test_google_provider_oauth_client_config_wins_over_shared_config(tmp_path: Path) -> None:
    runtime_paths = _runtime_paths(tmp_path)
    manager = get_runtime_credentials_manager(runtime_paths)
    manager.save_credentials(
        "google_oauth_client",
        {
            "client_id": "shared-client-id",
            "client_secret": "shared-client-secret",
            "redirect_uri": "https://shared.example.test/callback",
            "_source": "ui",
        },
    )
    manager.save_credentials(
        "google_drive_oauth_client",
        {
            "client_id": "drive-client-id",
            "client_secret": "drive-client-secret",
            "redirect_uri": "https://drive.example.test/callback",
            "_source": "ui",
        },
    )

    client_config = google_oauth_provider("google_drive").client_config(runtime_paths)

    assert client_config == OAuthClientConfig(
        client_id="drive-client-id",
        client_secret="drive-client-secret",
        redirect_uri="https://drive.example.test/callback",
    )


def test_google_shared_oauth_client_config_uses_provider_redirect_uri(tmp_path: Path) -> None:
    runtime_paths = _runtime_paths(
        tmp_path,
        {"MINDROOM_PUBLIC_URL": "https://mindroom.example.test"},
    )
    manager = get_runtime_credentials_manager(runtime_paths)
    manager.save_credentials(
        "google_oauth_client",
        {
            "client_id": "shared-client-id",
            "client_secret": "shared-client-secret",
            "redirect_uri": "https://wrong.example.test/api/oauth/google_drive/callback",
            "_source": "ui",
        },
    )

    client_config = google_oauth_provider("google_calendar").client_config(runtime_paths)

    assert client_config == OAuthClientConfig(
        client_id="shared-client-id",
        client_secret="shared-client-secret",
        redirect_uri="https://mindroom.example.test/api/oauth/google_calendar/callback",
    )


def test_google_drive_refresh_parser_rejects_unverified_existing_claim_summary(tmp_path: Path) -> None:
    runtime_paths = _runtime_paths(tmp_path)
    provider = google_oauth_provider("google_drive")
    assert provider.token_parser is not None

    with pytest.raises(OAuthClaimValidationError, match="verifiable identity token"):
        provider.token_parser(
            provider,
            {
                "access_token": "refreshed-access",
                "_oauth_claims": {"email": "alice@example.com", "email_verified": True},
            },
            OAuthClientConfig(
                client_id="client-id",
                client_secret="client-secret",
                redirect_uri="http://localhost/callback",
            ),
            runtime_paths,
        )


def test_google_token_parser_rejects_invalid_id_token_with_claim_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runtime_paths = _runtime_paths(tmp_path)
    provider = google_oauth_provider("google_drive")
    assert provider.token_parser is not None

    def _raise_invalid_token(*_args: object, **_kwargs: object) -> None:
        msg = "invalid token"
        raise ValueError(msg)

    monkeypatch.setattr("google.oauth2.id_token.verify_oauth2_token", _raise_invalid_token)

    with pytest.raises(OAuthClaimValidationError, match="Google identity token verification failed"):
        provider.token_parser(
            provider,
            {
                "access_token": "access-token",
                "id_token": "bad-id-token",
            },
            OAuthClientConfig(
                client_id="client-id",
                client_secret="client-secret",
                redirect_uri="http://localhost/callback",
            ),
            runtime_paths,
        )


def test_default_redirect_uri_uses_public_mindroom_origin(tmp_path: Path) -> None:
    runtime_paths = _runtime_paths(
        tmp_path,
        {
            "MINDROOM_PUBLIC_URL": "https://prod.example",
        },
    )
    manager = get_runtime_credentials_manager(runtime_paths)
    manager.save_credentials(
        "google_drive_oauth_client",
        {
            "client_id": "client-id",
            "client_secret": "client-secret",
            "_source": "ui",
        },
    )
    provider = google_oauth_provider("google_drive")

    client_config = provider.client_config(runtime_paths)

    assert client_config is not None
    assert client_config.redirect_uri == "https://prod.example/api/oauth/google_drive/callback"


def test_authorize_redirects_unauthenticated_browser_to_login(tmp_path: Path) -> None:
    runtime_paths = _runtime_paths(tmp_path)
    api_app = _make_test_app(runtime_paths, _config_payload())

    provider = _fake_provider()
    with (
        patch("mindroom.api.oauth.snapshot_oauth_providers", return_value={provider.id: provider}),
        TestClient(api_app) as client,
    ):
        response = client.get("/api/oauth/test_drive/authorize?agent_name=general", follow_redirects=False)

    assert response.status_code == 307
    location = urlparse(response.headers["location"])
    assert location.path == "/login"
    assert parse_qs(location.query) == {
        "next": ["/api/oauth/test_drive/authorize?agent_name=general"],
    }


def test_authorize_login_redirect_preserves_scoped_oauth_query(tmp_path: Path) -> None:
    runtime_paths = _runtime_paths(tmp_path)
    api_app = _make_test_app(runtime_paths, _config_payload(worker_scope="user"))

    provider = _fake_provider()
    with (
        patch("mindroom.api.oauth.snapshot_oauth_providers", return_value={provider.id: provider}),
        TestClient(api_app) as client,
    ):
        response = client.get(
            "/api/oauth/test_drive/authorize?agent_name=general&execution_scope=user",
            follow_redirects=False,
        )

    assert response.status_code == 307
    location = urlparse(response.headers["location"])
    assert location.path == "/login"
    assert parse_qs(location.query) == {
        "next": ["/api/oauth/test_drive/authorize?agent_name=general&execution_scope=user"],
    }


def _expect_opener_notice(
    response: Any,  # noqa: ANN401
    *,
    provider_id: str,
    status: str,
    opener_origin: str | None = None,
    flow_id: str | None = None,
    auto_close: bool = True,
) -> None:
    """The page posts its outcome to the recorded opener origin, else its own, never `*`.

    Only a UI flow with a recorded origin and flow ID can broadcast or close without an opener.
    """
    payload = {"type": "mindroom-oauth", "status": status, "provider": provider_id}
    if flow_id is not None:
        payload["flow_id"] = flow_id
    message = json.dumps(payload)
    assert f"const mindroomTarget = {json.dumps(opener_origin)} || window.location.origin;" in response.text
    assert f"const mindroomMessage = {message};" in response.text
    assert "mindroomOpener.postMessage(mindroomMessage, mindroomTarget);" in response.text
    assert (
        "(mindroomTarget !== window.location.origin || window.opener.location.origin === window.location.origin)"
    ) in response.text
    has_ui_flow = opener_origin is not None and flow_id is not None
    if has_ui_flow:
        assert 'mindroomTarget === window.location.origin && typeof BroadcastChannel === "function"' in response.text
        assert 'new BroadcastChannel("mindroom-oauth")' in response.text
        assert "mindroomChannel.postMessage(mindroomMessage);" in response.text
    else:
        assert "BroadcastChannel" not in response.text
    schedule_close = "window.setTimeout(() => window.close(), 1500);"
    close = (
        f"\n      {schedule_close}"
        if status == "connected" and has_ui_flow
        else f"if (mindroomNotified) {{\n        {schedule_close}\n      }}"
    )
    assert (close in response.text) is auto_close
    assert response.text.count("window.setTimeout(() => window.close(),") == int(auto_close)
    assert '"*"' not in response.text


_SPLIT_ORIGIN = "https://dashboard.example.test"
_LOCAL_ORIGIN = "http://localhost:8765"


def _split_origin_app(tmp_path: Path) -> FastAPI:
    """Serve the API on its default origin while the dashboard, an allowed CORS origin, runs on another one."""
    runtime_paths = _runtime_paths(
        tmp_path,
        {
            "TEST_OAUTH_CLIENT_ID": "client-id",
            "TEST_OAUTH_CLIENT_SECRET": "client-secret",
            constants.OWNER_MATRIX_USER_ID_ENV: "@alice:example.org",
            "MINDROOM_DASHBOARD_CORS_ALLOWED_ORIGINS": _SPLIT_ORIGIN,
        },
    )
    return _make_test_app(runtime_paths, _config_payload())


@pytest.mark.parametrize(
    ("origin", "recorded"),
    [(_SPLIT_ORIGIN, _SPLIT_ORIGIN), ("https://evil.example", None), (None, None)],
    ids=["allowed-split-origin", "origin-outside-the-allowed-set", "no-origin"],
)
@pytest.mark.parametrize(("provider_error", "status"), [("access_denied", "cancelled"), ("server_error", "error")])
def test_callback_pages_post_to_the_validated_origin_that_started_the_flow(
    tmp_path: Path,
    origin: str | None,
    recorded: str | None,
    provider_error: str,
    status: str,
) -> None:
    """A dashboard on another allowed origin hears how its popup ended; an origin outside the set is never targeted."""
    api_app = _split_origin_app(tmp_path)
    provider = _fake_provider()

    with patch("mindroom.api.oauth.snapshot_oauth_providers", return_value={provider.id: provider}):
        with TestClient(api_app, headers=_DASHBOARD_BEARER) as client:
            headers = {} if origin is None else {"Origin": origin}
            connected = client.post(f"/api/oauth/{provider.id}/connect?agent_name=general", headers=headers)
            assert connected.status_code == 200, connected.text
            state = _state_from_auth_url(connected.json()["auth_url"])
            page = client.get(f"/api/oauth/{provider.id}/callback?error={provider_error}&state={state}")

    flow_id = connected.json()["flow_id"]
    assert flow_id
    assert flow_id != state
    _expect_opener_notice(page, provider_id=provider.id, status=status, opener_origin=recorded, flow_id=flow_id)
    assert "evil.example" not in page.text


@pytest.mark.parametrize("opener_origin", [_LOCAL_ORIGIN, _SPLIT_ORIGIN], ids=["same-origin", "split-origin"])
def test_dashboard_callback_carries_the_opener_origin_to_the_success_page(tmp_path: Path, opener_origin: str) -> None:
    """Both UI popups self-close without an opener, but only the same-origin popup can broadcast."""
    api_app = _split_origin_app(tmp_path)
    provider = _fake_provider()

    with patch("mindroom.api.oauth.snapshot_oauth_providers", return_value={provider.id: provider}):
        with TestClient(api_app, base_url=_LOCAL_ORIGIN, headers=_DASHBOARD_BEARER) as client:
            connected = client.post(
                f"/api/oauth/{provider.id}/connect?agent_name=general",
                headers={"Origin": opener_origin},
            )
            assert connected.json()["completion_origin"] == _LOCAL_ORIGIN
            flow_id = connected.json()["flow_id"]
            state = _state_from_auth_url(connected.json()["auth_url"])
            with patch(
                "mindroom.api.oauth._complete_oauth_callback",
                return_value=oauth_api._SingleCallbackOutcome(dashboard_flow=True),
            ):
                redirected = client.get(
                    f"/api/oauth/{provider.id}/callback?code=test-code&state={state}",
                    follow_redirects=False,
                )
            location = urlparse(redirected.headers["location"])
            success = client.get(f"{location.path}?{location.query}")
            forged = client.get(location.path, params={"opener_origin": "https://evil.example"})
            malformed = [
                client.get(location.path, params={"opener_origin": opener_origin, "flow_id": invalid_id})
                for invalid_id in ("invalid/id", "A" * 65)
            ]

    assert redirected.status_code == 307
    assert parse_qs(location.query) == {"opener_origin": [opener_origin], "flow_id": [flow_id]}
    _expect_opener_notice(
        success,
        provider_id=provider.id,
        status="connected",
        opener_origin=opener_origin,
        flow_id=flow_id,
    )
    _expect_opener_notice(forged, provider_id=provider.id, status="connected")
    assert "evil.example" not in forged.text
    for page in malformed:
        _expect_opener_notice(page, provider_id=provider.id, status="connected", opener_origin=opener_origin)


def test_callback_with_legacy_reset_state_notifies_only_a_live_opener(tmp_path: Path) -> None:
    """A reset started before flow IDs could record an opener origin but cannot broadcast or close without one."""
    api_app = _split_origin_app(tmp_path)
    provider = _fake_provider()

    def issue_without_flow_id(*args: Any, **kwargs: Any) -> str:  # noqa: ANN401
        return credentials_oauth_flows_issue_pending_oauth_state(*args, **(kwargs | {"flow_id": None}))

    with (
        patch("mindroom.api.oauth.snapshot_oauth_providers", return_value={provider.id: provider}),
        patch("mindroom.api.oauth.issue_pending_oauth_state", side_effect=issue_without_flow_id),
        TestClient(api_app, base_url=_LOCAL_ORIGIN, headers=_DASHBOARD_BEARER) as client,
    ):
        connected = client.post(
            f"/api/oauth/{provider.id}/connect?agent_name=general",
            headers={"Origin": _LOCAL_ORIGIN},
        )
        assert connected.status_code == 200, connected.text
        state = _state_from_auth_url(connected.json()["auth_url"])
        redirected = client.get(
            f"/api/oauth/{provider.id}/callback?code=test-code&state={state}",
            follow_redirects=False,
        )
        assert redirected.status_code == 307, redirected.text
        location = urlparse(redirected.headers["location"])
        assert parse_qs(location.query) == {"opener_origin": [_LOCAL_ORIGIN]}
        page = client.get(f"{location.path}?{location.query}")

    assert page.status_code == 200
    _expect_opener_notice(page, provider_id=provider.id, status="connected", opener_origin=_LOCAL_ORIGIN)


def test_cors_wildcard_never_becomes_a_message_target(tmp_path: Path) -> None:
    """Allowing every origin for CORS does not let any of them receive the popup's message."""
    runtime_paths = _runtime_paths(tmp_path, {"MINDROOM_DASHBOARD_CORS_ALLOW_ALL_ORIGINS": "true"})
    api_app = _make_test_app(runtime_paths, _config_payload())
    provider = _fake_provider()

    with patch("mindroom.api.oauth.snapshot_oauth_providers", return_value={provider.id: provider}):
        with TestClient(api_app) as client:
            login_with_api_key(client)
            response = client.get(f"/api/oauth/{provider.id}/success?opener_origin=https://anywhere.example")

    _expect_opener_notice(response, provider_id=provider.id, status="connected")
    assert "anywhere.example" not in response.text


def _expect_styled_oauth_page(response: Any, *, status: int, message: str) -> None:  # noqa: ANN401
    """A browser-facing OAuth page: HTML, the readable message, a close button, and no raw API payload."""
    assert response.status_code == status, response.text
    assert response.headers["content-type"].startswith("text/html")
    assert "no-store" in response.headers["cache-control"]
    assert message in response.text
    assert '"detail"' not in response.text
    assert "<style>" in response.text
    assert '<button type="button" id="close-window">Close window</button>' in response.text
    assert "window.close()" in response.text


def test_success_page_is_styled_and_signals_completion_to_popup_opener(tmp_path: Path) -> None:
    runtime_paths = _runtime_paths(tmp_path)
    api_app = _make_test_app(runtime_paths, _config_payload())
    provider = _fake_provider()

    with patch("mindroom.api.oauth.snapshot_oauth_providers", return_value={provider.id: provider}):
        with TestClient(api_app) as client:
            login_with_api_key(client)
            response = client.get(f"/api/oauth/{provider.id}/success")

    _expect_styled_oauth_page(response, status=200, message=f"{provider.display_name} is connected.")
    assert "You can close this window." in response.text
    _expect_opener_notice(response, provider_id=provider.id, status="connected")


@pytest.mark.parametrize("scenario", ["provider_error", "stale_state", "foreign_connect_token", "unknown_provider"])
def test_oauth_browser_errors_are_html(tmp_path: Path, scenario: str) -> None:
    """The popup shows a styled page with the message and a close button, never raw JSON, and keeps its status."""
    runtime_paths = _runtime_paths(tmp_path, _trusted_upstream_oauth_env())
    api_app = _make_test_app(runtime_paths, _config_payload(worker_scope="user_agent"))
    provider = _fake_provider()
    bob = trusted_upstream_headers(user_id="bob", email="bob@example.com", matrix_user_id="@bob:example.org")
    identity = ToolExecutionIdentity(
        channel="matrix",
        agent_name="general",
        requester_id="@alice:example.org",
        room_id="!room:example.org",
        thread_id=None,
        resolved_thread_id=None,
        session_id=None,
    )
    connect_token = oauth_service._issue_oauth_connect_token(
        provider,
        runtime_paths,
        resolve_worker_target("user_agent", "general", execution_identity=identity),
    )
    assert connect_token is not None
    requests = {
        "provider_error": (f"/api/oauth/{provider.id}/callback?error=access_denied", 400),
        "stale_state": (f"/api/oauth/{provider.id}/callback?code=test-code&state=missing", 400),
        "foreign_connect_token": (
            f"/api/oauth/{provider.id}/authorize?agent_name=general&execution_scope=user_agent"
            f"&connect_token={connect_token}",
            403,
        ),
        "unknown_provider": ("/api/oauth/no_such_provider/callback?code=test-code&state=missing", 404),
    }
    messages = {
        "provider_error": "You cancelled. Nothing was connected.",
        "stale_state": "OAuth state is invalid or expired",
        "foreign_connect_token": "OAuth link does not belong to the current user",
        "unknown_provider": "Unknown OAuth provider.",
    }
    url, status = requests[scenario]

    with patch("mindroom.api.oauth.snapshot_oauth_providers", return_value={provider.id: provider}):
        with TestClient(api_app) as client:
            response = client.get(url, headers={**bob, "Origin": _LOCAL_ORIGIN}, follow_redirects=False)

    _expect_styled_oauth_page(response, status=status, message=messages[scenario])
    assert "no_such_provider" not in response.text
    if scenario == "unknown_provider":
        # Only a registered provider is named to the opener, so no URL text reaches the page.
        assert "postMessage" not in response.text
    else:
        _expect_opener_notice(
            response,
            provider_id=provider.id,
            status="cancelled" if scenario == "provider_error" else "error",
        )
    # The foreign link stays redeemable for its owner: the page changes the presentation, never the decision.
    assert oauth_service.lookup_oauth_connect_token(provider, runtime_paths, connect_token) is not None


def test_only_an_unknown_provider_gets_the_fixed_text_not_every_404(tmp_path: Path) -> None:
    """The fixed "Unknown OAuth provider." text belongs to the provider lookup, so another 404 keeps its own message."""
    runtime_paths = _runtime_paths(tmp_path)
    api_app = _make_test_app(runtime_paths, _config_payload())
    provider = _fake_provider()
    elsewhere = HTTPException(status_code=404, detail="The agent for this connection no longer exists.")

    with patch("mindroom.api.oauth.snapshot_oauth_providers", return_value={provider.id: provider}):
        with TestClient(api_app) as client:
            with (
                patch("mindroom.api.oauth.pending_oauth_state_browser_auth_source", return_value=None),
                patch("mindroom.api.oauth._complete_oauth_callback", side_effect=elsewhere),
            ):
                other = client.get(f"/api/oauth/{provider.id}/callback?code=test-code&state=any-state")
            unknown = client.get("/api/oauth/no_such_provider/callback?code=test-code&state=any-state")

    _expect_styled_oauth_page(other, status=404, message="The agent for this connection no longer exists.")
    assert "Unknown OAuth provider." not in other.text
    _expect_styled_oauth_page(unknown, status=404, message="Unknown OAuth provider.")
    assert "no_such_provider" not in unknown.text


@pytest.mark.parametrize("scenario", ["reset_unknown_provider", "unknown_agent", "unauthorized_agent"])
def test_oauth_pages_never_repeat_provider_or_agent_text_from_the_url(tmp_path: Path, scenario: str) -> None:
    """A browser page refusing a provider or agent named in the URL shows a fixed text; the JSON API keeps the name."""
    runtime_paths = _runtime_paths(tmp_path)
    api_app = _make_test_app(runtime_paths, _config_payload())
    provider = _fake_provider(requester_scoped_credentials=scenario == "unauthorized_agent")
    url_text = "call-555-0100-to-restore-access"
    agent_refused = "This agent is unknown or you cannot connect accounts for it."
    requests = {
        "reset_unknown_provider": (f"/api/oauth/{url_text}/reset?reset_token=any", 404, "Unknown OAuth provider."),
        "unknown_agent": (f"/api/oauth/{provider.id}/authorize?agent_name={url_text}", 404, agent_refused),
        "unauthorized_agent": (f"/api/oauth/{provider.id}/authorize?agent_name={url_text}", 403, agent_refused),
    }
    url, status, message = requests[scenario]
    api_url = (
        f"/api/oauth/{url_text}/connect"
        if scenario == "reset_unknown_provider"
        else f"/api/oauth/{provider.id}/connect?agent_name={url_text}"
    )

    with patch("mindroom.api.oauth.snapshot_oauth_providers", return_value={provider.id: provider}):
        with TestClient(api_app) as client:
            login_with_api_key(client)
            page = client.get(url, follow_redirects=False)
            api = client.post(api_url)

    _expect_styled_oauth_page(page, status=status, message=message)
    assert url_text not in page.text
    assert api.status_code == status
    assert url_text in api.json()["detail"]


def test_cancelled_authorization_page_says_so(tmp_path: Path) -> None:
    runtime_paths = _runtime_paths(tmp_path)
    api_app = _make_test_app(runtime_paths, _config_payload())
    provider = _fake_provider()

    with patch("mindroom.api.oauth.snapshot_oauth_providers", return_value={provider.id: provider}):
        with TestClient(api_app) as client:
            response = client.get(f"/api/oauth/{provider.id}/callback?error=access_denied")

    _expect_styled_oauth_page(response, status=400, message="You cancelled. Nothing was connected.")
    assert "<h1>Authorization cancelled</h1>" in response.text
    assert "access_denied" not in response.text
    _expect_opener_notice(response, provider_id=provider.id, status="cancelled")


def test_other_provider_errors_tell_the_opener_the_connection_failed(tmp_path: Path) -> None:
    """A provider error other than a cancel keeps its code on the page and posts an error to the opener."""
    runtime_paths = _runtime_paths(tmp_path)
    api_app = _make_test_app(runtime_paths, _config_payload())
    provider = _fake_provider()

    with patch("mindroom.api.oauth.snapshot_oauth_providers", return_value={provider.id: provider}):
        with TestClient(api_app) as client:
            response = client.get(f"/api/oauth/{provider.id}/callback?error=server_error")

    _expect_styled_oauth_page(
        response,
        status=400,
        message="OAuth provider returned an error: server_error. Nothing was connected.",
    )
    assert "<h1>Account connection failed</h1>" in response.text
    _expect_opener_notice(response, provider_id=provider.id, status="error")


@pytest.mark.parametrize(
    "provider_error",
    ["Call+555-0100+to+fix+your+account", "%3Cscript%3Ealert(1)%3C/script%3E", "access_denied%0Aextra", "A" * 80],
)
def test_provider_error_text_is_never_echoed_into_the_page(tmp_path: Path, provider_error: str) -> None:
    """Only a plain OAuth error code appears on the page, so a crafted callback link cannot show its own text."""
    runtime_paths = _runtime_paths(tmp_path)
    api_app = _make_test_app(runtime_paths, _config_payload())
    provider = _fake_provider()

    with patch("mindroom.api.oauth.snapshot_oauth_providers", return_value={provider.id: provider}):
        with TestClient(api_app) as client:
            response = client.get(f"/api/oauth/{provider.id}/callback?error={provider_error}")

    assert response.status_code == 400
    assert response.headers["content-type"].startswith("text/html")
    assert "555-0100" not in response.text
    assert "alert(1)" not in response.text
    assert "extra" not in response.text
    assert "A" * 80 not in response.text
    assert "OAuth provider returned an error" in response.text


def test_callback_stores_credentials_in_scoped_target(tmp_path: Path) -> None:
    runtime_paths = _runtime_paths(
        tmp_path,
        {
            "TEST_OAUTH_CLIENT_ID": "client-id",
            "TEST_OAUTH_CLIENT_SECRET": "client-secret",
            constants.OWNER_MATRIX_USER_ID_ENV: "@alice:example.org",
        },
    )
    api_app = _make_test_app(runtime_paths, _config_payload(worker_scope="user_agent"))
    provider = _fake_provider(
        provider_id="google_drive",
        credential_service="google_drive_oauth",
        tool_config_service="google_drive",
    )
    manager = get_runtime_credentials_manager(runtime_paths)
    owner_worker_key = _worker_key_for_matrix_user("@alice:example.org")
    scoped_manager = manager.for_primary_runtime_scope("@alice:example.org", "general")
    scoped_manager.save_credentials(
        "google_drive",
        {
            "list_files": False,
            "max_read_size": 42,
            "_source": "ui",
        },
    )

    with patch("mindroom.api.oauth.snapshot_oauth_providers", return_value={provider.id: provider}):
        with TestClient(api_app) as client:
            login_with_api_key(client)
            connect_response = client.post(f"/api/oauth/{provider.id}/connect?agent_name=general")
            state = _state_from_auth_url(connect_response.json()["auth_url"])
            callback_response = client.get(
                f"/api/oauth/{provider.id}/callback?code=test-code&state={state}",
                follow_redirects=False,
            )

    assert callback_response.status_code == 307
    assert urlparse(callback_response.headers["location"]).path == f"/api/oauth/{provider.id}/success"
    scoped_credentials = _stored_oauth_credentials(provider, runtime_paths)
    assert scoped_credentials is not None
    assert scoped_credentials["token"] == "google_drive-access-token"
    assert scoped_credentials["_oauth_claims"]["email"] == "alice@example.com"
    assert scoped_credentials["_oauth_claims_verified"] is True
    settings = scoped_manager.load_credentials("google_drive")
    assert settings == {
        "list_files": False,
        "max_read_size": 42,
        "_source": "ui",
    }
    assert manager.for_worker(owner_worker_key).load_credentials("google_drive") is None
    assert _stored_oauth_credentials(provider, runtime_paths, requester_id="standalone") is None


def test_callback_uses_stored_oauth_client_config(tmp_path: Path) -> None:
    runtime_paths = _runtime_paths(
        tmp_path,
        {constants.OWNER_MATRIX_USER_ID_ENV: "@alice:example.org"},
    )
    api_app = _make_test_app(runtime_paths, _config_payload(worker_scope="user_agent"))
    provider = _fake_provider(
        provider_id="google_drive",
        credential_service="google_drive_oauth",
        tool_config_service="google_drive",
        client_config_services=("google_drive_oauth_client",),
    )
    manager = get_runtime_credentials_manager(runtime_paths)
    manager.save_credentials(
        "google_drive_oauth_client",
        {
            "client_id": "stored-client-id",
            "client_secret": "stored-client-secret",
            "_source": "ui",
        },
    )

    with patch("mindroom.api.oauth.snapshot_oauth_providers", return_value={provider.id: provider}):
        with TestClient(api_app) as client:
            login_with_api_key(client)
            connect_response = client.post(f"/api/oauth/{provider.id}/connect?agent_name=general")
            state = _state_from_auth_url(connect_response.json()["auth_url"])
            callback_response = client.get(
                f"/api/oauth/{provider.id}/callback?code=test-code&state={state}",
                follow_redirects=False,
            )

    assert callback_response.status_code == 307
    scoped_credentials = _stored_oauth_credentials(provider, runtime_paths)
    assert scoped_credentials is not None
    assert scoped_credentials["client_id"] == "stored-client-id"
    assert scoped_credentials["token"] == "google_drive-access-token"


@pytest.mark.parametrize(
    ("provider_id", "stored_client_id", "status_code"),
    [
        ("test_drive", "https://acme.mindroom.chat/api/oauth/test_drive/client-metadata.json", 200),
        ("test_drive", "operator-client-id", 404),
        ("unknown_drive", "https://acme.mindroom.chat/api/oauth/test_drive/client-metadata.json", 404),
    ],
    ids=["document-client", "other-client", "unknown-provider"],
)
def test_client_id_metadata_document_is_public_only_for_a_client_it_identifies(
    tmp_path: Path,
    provider_id: str,
    stored_client_id: str,
    status_code: int,
) -> None:
    """Authorization servers fetch the document without signing in; other providers and clients have none."""
    runtime_paths = _runtime_paths(tmp_path, {"MINDROOM_PUBLIC_URL": "https://acme.mindroom.chat"})
    api_app = _make_test_app(runtime_paths, _config_payload())
    provider = replace(_fake_provider(), token_endpoint_auth_method="none")
    get_runtime_credentials_manager(runtime_paths).save_credentials(
        "test_drive_oauth_client",
        {"client_id": stored_client_id},
    )

    with patch("mindroom.api.oauth.snapshot_oauth_providers", return_value={provider.id: provider}):
        with TestClient(api_app) as client:
            response = client.get(f"/api/oauth/{provider_id}/client-metadata.json")

    assert response.status_code == status_code
    if status_code == 200:
        assert response.headers["content-type"] == "application/json"
        assert response.headers["cache-control"] == "public, max-age=300"
        assert response.json() == {
            "client_id": stored_client_id,
            "client_name": "MindRoom",
            "redirect_uris": ["https://acme.mindroom.chat/api/oauth/test_drive/callback"],
            "grant_types": ["authorization_code", "refresh_token"],
            "response_types": ["code"],
            "token_endpoint_auth_method": "none",
            "scope": "scope.read",
        }


@pytest.mark.usefixtures("enforce_turn_authorization")
@pytest.mark.parametrize(
    ("worker_scope", "agent_users", "allowed"),
    [
        ("user_agent", ["@alice:example.org"], True),
        ("user_agent", [], False),
        ("shared", ["@alice:example.org"], False),
    ],
)
def test_agent_users_reset_only_their_own_connections(
    tmp_path: Path,
    worker_scope: str,
    agent_users: list[str],
    allowed: bool,
) -> None:
    """An agent-issued reset follows the connect rule: agent access for one's own account, management otherwise."""
    runtime_paths = _runtime_paths(tmp_path, {"TEST_OAUTH_CLIENT_ID": "client-id"})
    payload = _config_payload(worker_scope=worker_scope, allowed_users=agent_users)
    payload["agents"]["general"]["credential_managers"] = []
    config = validate_config_with_runtime(payload, runtime_paths)
    identity = ToolExecutionIdentity(
        channel="matrix",
        agent_name="general",
        requester_id="@alice:example.org",
        room_id="!room:example.org",
        thread_id=None,
        resolved_thread_id=None,
        session_id=None,
    )

    resolve = partial(
        oauth_reset.resolve_oauth_reset_target,
        "google_drive",
        agent_name="general",
        config=config,
        runtime_paths=runtime_paths,
        execution_identity=identity,
        membership_index=AgentReplyMembershipIndex(),
    )

    if allowed:
        assert resolve().credential_context.worker_target.worker_scope == worker_scope
    else:
        with pytest.raises(oauth_reset.OAuthResetTargetError, match="not authorized"):
            resolve()


@pytest.mark.usefixtures("enforce_turn_authorization")
def test_agent_user_resets_their_own_requester_scoped_account_on_a_shared_agent(tmp_path: Path) -> None:
    """A requester-scoped provider stores per user even on a shared agent, so its owner may reset it."""
    runtime_paths = _runtime_paths(tmp_path, _trusted_upstream_oauth_env())
    payload = _config_payload(worker_scope="shared", allowed_users=["@alice:example.org", "@bob:example.org"])
    payload["agents"]["general"]["credential_managers"] = []
    api_app = _make_test_app(runtime_paths, payload)
    provider = _fake_provider(
        provider_id="google_drive",
        credential_service="google_drive_oauth",
        requester_scoped_credentials=True,
    )
    config = main._app_context(api_app).runtime_config
    assert config is not None
    identity = ToolExecutionIdentity(
        channel="matrix",
        agent_name="general",
        requester_id="@alice:example.org",
        room_id="!room:example.org",
        thread_id=None,
        resolved_thread_id=None,
        session_id=None,
    )
    providers = {provider.id: provider}
    with patch.object(ConfigPlugins, "oauth_providers", new=property(lambda _plugins: providers)):
        target = oauth_reset.resolve_oauth_reset_target(
            provider.id,
            agent_name="general",
            config=config,
            runtime_paths=runtime_paths,
            execution_identity=identity,
            membership_index=AgentReplyMembershipIndex(),
        )
    assert target.worker_target.worker_scope == "user"
    for requester_id, token in (("@alice:example.org", "alice"), ("@bob:example.org", "bob")):
        _publish_stored_oauth_credentials(
            provider,
            runtime_paths,
            {"token": f"{token}-access-token", "refresh_token": f"{token}-refresh-token", "client_id": "client-id"},
            worker_scope="user",
            requester_id=requester_id,
        )
    reset_url = asyncio.run(oauth_reset.issue_browser_oauth_reset_url(target))
    origin = {"Origin": "http://localhost:8765"}
    bob = {**trusted_upstream_headers(user_id="bob", email="bob@example.com", matrix_user_id="@bob:example.org")}

    with (
        patch("mindroom.api.oauth.snapshot_oauth_providers", return_value=providers),
        patch.object(ConfigPlugins, "oauth_providers", new=property(lambda _plugins: providers)),
        TestClient(api_app, base_url="http://localhost:8765") as client,
    ):
        bob_reset = client.post(reset_url, headers={**bob, **origin}, follow_redirects=False)
        alice_reset = client.post(reset_url, headers={**trusted_upstream_headers(), **origin}, follow_redirects=False)

    assert bob_reset.status_code == 403
    assert alice_reset.status_code == 303
    assert urlparse(alice_reset.headers["location"]).netloc == "auth.example.test"
    assert _stored_oauth_credentials(provider, runtime_paths, worker_scope="user") is None
    assert _stored_oauth_credentials(provider, runtime_paths, worker_scope="user", requester_id="@bob:example.org")


def test_browser_reset_get_is_non_mutating_and_post_resets_then_authorizes(tmp_path: Path) -> None:
    """The authenticated browser confirmation should own deletion and continue into OAuth."""
    runtime_paths = _runtime_paths(
        tmp_path,
        {
            "TEST_OAUTH_CLIENT_ID": "client-id",
            "TEST_OAUTH_CLIENT_SECRET": "client-secret",
            constants.OWNER_MATRIX_USER_ID_ENV: "@alice:example.org",
        },
    )
    api_app = _make_test_app(runtime_paths, _config_payload(worker_scope="user_agent"))
    provider = _fake_provider(
        provider_id="google_drive",
        credential_service="google_drive_oauth",
        tool_config_service="google_drive",
    )
    config = main._app_context(api_app).runtime_config
    assert config is not None
    identity = ToolExecutionIdentity(
        channel="matrix",
        agent_name="general",
        requester_id="@alice:example.org",
        room_id="!room:example.org",
        thread_id=None,
        resolved_thread_id=None,
        session_id=None,
    )
    target = oauth_reset.resolve_oauth_reset_target(
        provider.id,
        agent_name="general",
        config=config,
        runtime_paths=runtime_paths,
        membership_index=AgentReplyMembershipIndex(),
        execution_identity=identity,
    )
    _publish_stored_oauth_credentials(
        provider,
        runtime_paths,
        {
            "token": "old-access-token",
            "refresh_token": "old-refresh-token",
            "token_uri": provider.token_url,
            "client_id": "client-id",
            "scopes": list(provider.scopes),
            "_source": "oauth",
            "_oauth_provider": provider.id,
        },
    )
    reset_url = asyncio.run(oauth_reset.issue_browser_oauth_reset_url(target))

    with patch("mindroom.api.oauth.snapshot_oauth_providers", return_value={provider.id: provider}):
        with TestClient(api_app, base_url="http://localhost:8765") as client:
            unauthenticated_confirmation = client.get(reset_url, follow_redirects=False)
            unauthenticated_reset = client.post(reset_url, follow_redirects=False)
            login_with_api_key(client)
            tampered_target = client.get(
                reset_url.replace("agent_name=general", "agent_name=devagent"),
                follow_redirects=False,
            )
            tampered_scope = client.get(
                reset_url.replace("execution_scope=user_agent", "execution_scope=shared"),
                follow_redirects=False,
            )
            tampered_scope_post = client.post(
                reset_url.replace("execution_scope=user_agent", "execution_scope=shared"),
                follow_redirects=False,
            )
            confirmation = client.get(reset_url, follow_redirects=False)
            before_confirmation = _stored_oauth_credentials(provider, runtime_paths)
            confirmed = client.post(reset_url, headers={"Origin": _LOCAL_ORIGIN}, follow_redirects=False)
            retried = client.post(reset_url, follow_redirects=False)
            state = _state_from_auth_url(confirmed.headers["location"])
            callback_page = client.get(f"/api/oauth/{provider.id}/callback?error=access_denied&state={state}")

    assert unauthenticated_confirmation.status_code == 307
    assert unauthenticated_confirmation.headers["location"].startswith("/login")
    assert unauthenticated_reset.status_code == 401
    assert tampered_target.status_code == 400
    assert tampered_target.headers["content-type"].startswith("text/html")
    assert '"detail"' not in tampered_target.text
    assert tampered_scope.status_code == 400
    assert tampered_scope.headers["content-type"].startswith("text/html")
    assert '"detail"' not in tampered_scope.text
    assert tampered_scope_post.status_code == 400
    assert confirmation.status_code == 200
    assert confirmation.headers["referrer-policy"] == "strict-origin"
    assert '<meta name="referrer" content="strict-origin">' in confirmation.text
    assert "Reset and reconnect Test Drive" in confirmation.text
    assert "general" in confirmation.text
    assert "user_agent scope" in confirmation.text
    assert before_confirmation is not None
    assert before_confirmation["refresh_token"] == "old-refresh-token"
    assert confirmed.status_code == 303
    assert urlparse(confirmed.headers["location"]).netloc == "auth.example.test"
    _expect_opener_notice(callback_page, provider_id=provider.id, status="cancelled")
    assert retried.status_code == 303
    assert urlparse(retried.headers["location"]).netloc == "auth.example.test"
    assert _stored_oauth_credentials(provider, runtime_paths) is None


def _general_agent_reset_target(
    api_app: FastAPI,
    runtime_paths: constants.RuntimePaths,
) -> tuple[OAuthProvider, oauth_reset._ResolvedOAuthResetTarget]:
    """Resolve the google_drive reset target alice may issue for `general` at its configured scope."""
    provider = _fake_provider(
        provider_id="google_drive",
        credential_service="google_drive_oauth",
        tool_config_service="google_drive",
    )
    config = main._app_context(api_app).runtime_config
    assert config is not None
    target = oauth_reset.resolve_oauth_reset_target(
        provider.id,
        agent_name="general",
        config=config,
        runtime_paths=runtime_paths,
        membership_index=AgentReplyMembershipIndex(),
        execution_identity=ToolExecutionIdentity(
            channel="matrix",
            agent_name="general",
            requester_id="@alice:example.org",
            room_id="!room:example.org",
            thread_id=None,
            resolved_thread_id=None,
            session_id=None,
            tenant_id=runtime_paths.env_value("CUSTOMER_ID"),
            account_id=runtime_paths.env_value("ACCOUNT_ID"),
        ),
    )
    return provider, target


def test_shared_browser_reset_uses_one_time_credential_manager_link_without_dashboard_login(tmp_path: Path) -> None:
    """A shared credential manager link should confirm and reconnect without dashboard access."""
    runtime_paths = _runtime_paths(
        tmp_path,
        {
            "TEST_OAUTH_CLIENT_ID": "client-id",
            "TEST_OAUTH_CLIENT_SECRET": "client-secret",
            "CUSTOMER_ID": "tenant-a",
        },
    )
    api_app = _make_test_app(
        runtime_paths,
        _config_payload(worker_scope="shared", allowed_users=["@alice:example.org"]),
    )
    provider, target = _general_agent_reset_target(api_app, runtime_paths)
    _publish_stored_oauth_credentials(
        provider,
        runtime_paths,
        {
            "token": "old-access-token",
            "refresh_token": "old-refresh-token",
            "client_id": "client-id",
            "scopes": list(provider.scopes),
            "_source": "oauth",
            "_oauth_provider": provider.id,
        },
        worker_scope="shared",
    )
    reset_url = asyncio.run(oauth_reset.issue_browser_oauth_reset_url(target))

    with patch("mindroom.api.oauth.snapshot_oauth_providers", return_value={provider.id: provider}):
        with TestClient(api_app, base_url="http://localhost:8765") as client:
            confirmation = client.get(reset_url, follow_redirects=False)
            before_confirmation = _stored_oauth_credentials(
                provider,
                runtime_paths,
                worker_scope="shared",
            )
            confirmed = client.post(reset_url, follow_redirects=False)
            after_confirmation = _stored_oauth_credentials(
                provider,
                runtime_paths,
                worker_scope="shared",
            )
            authorization = client.get(confirmed.headers["location"], follow_redirects=False)
            state = _state_from_auth_url(authorization.headers["location"])
            callback = client.get(
                f"/api/oauth/{provider.id}/callback?code=test-code&state={state}",
                follow_redirects=False,
            )
            replayed = client.post(reset_url, follow_redirects=False)
            after_replay = _stored_oauth_credentials(provider, runtime_paths, worker_scope="shared")

    assert confirmation.status_code == 200
    assert "shared scope" in confirmation.text
    assert "reset the shared connection for every requester" in confirmation.text
    assert 'name="referrer" content="no-referrer"' in confirmation.text
    assert confirmation.headers["referrer-policy"] == "no-referrer"
    assert confirmation.headers["cache-control"] == "no-store"
    assert before_confirmation is not None
    assert before_confirmation["refresh_token"] == "old-refresh-token"
    assert confirmed.status_code == 303
    confirmed_location = urlparse(confirmed.headers["location"])
    assert confirmed_location.path == f"/api/oauth/{provider.id}/authorize"
    assert "connect_token" in parse_qs(confirmed_location.query)
    assert after_confirmation is None
    assert replayed.status_code == 400
    assert authorization.status_code == 307
    assert urlparse(authorization.headers["location"]).netloc == "auth.example.test"
    assert callback.status_code == 200
    assert "Test Drive is connected" in callback.text
    stored = _stored_oauth_credentials(provider, runtime_paths, worker_scope="shared")
    assert stored is not None
    assert stored["token"] == "google_drive-access-token"
    assert after_replay is not None
    assert after_replay["token"] == "google_drive-access-token"


def test_shared_browser_reset_consumes_stale_link_without_deleting_replacement(tmp_path: Path) -> None:
    """A stale shared reset capability should be consumed while preserving replacement credentials."""
    runtime_paths = _runtime_paths(
        tmp_path,
        {
            "TEST_OAUTH_CLIENT_ID": "client-id",
            "TEST_OAUTH_CLIENT_SECRET": "client-secret",
        },
    )
    api_app = _make_test_app(
        runtime_paths,
        _config_payload(worker_scope="shared", allowed_users=["@alice:example.org"]),
    )
    provider, target = _general_agent_reset_target(api_app, runtime_paths)
    reset_url = asyncio.run(oauth_reset.issue_browser_oauth_reset_url(target))

    async def replace_credentials() -> None:
        async with oauth_credential_store.oauth_credential_transaction(target.credential_context) as transaction:
            await transaction.publish(
                {
                    "token": "replacement-access-token",
                    "refresh_token": "replacement-refresh-token",
                    "client_id": "client-id",
                    "scopes": list(provider.scopes),
                    "_source": "oauth",
                    "_oauth_provider": provider.id,
                },
                advance_connection_generation=True,
            )
            await transaction.commit()

    asyncio.run(replace_credentials())

    with patch("mindroom.api.oauth.snapshot_oauth_providers", return_value={provider.id: provider}):
        with TestClient(api_app, base_url="http://localhost:8765") as client:
            stale = client.post(reset_url, follow_redirects=False)
            replayed = client.post(reset_url, follow_redirects=False)

    assert stale.status_code == 409
    assert stale.headers["referrer-policy"] == "no-referrer"
    assert stale.headers["cache-control"] == "no-store"
    assert "nothing was deleted" in stale.text
    assert "reset_oauth_connection()" in stale.text
    assert replayed.status_code == 400
    stored = _stored_oauth_credentials(provider, runtime_paths, worker_scope="shared")
    assert stored is not None
    assert stored["refresh_token"] == "replacement-refresh-token"


def test_shared_browser_reset_rechecks_credential_manager_authority(tmp_path: Path) -> None:
    """A shared reset link should fail after its requester's credential authority is removed."""
    runtime_paths = _runtime_paths(
        tmp_path,
        {
            "TEST_OAUTH_CLIENT_ID": "client-id",
            "TEST_OAUTH_CLIENT_SECRET": "client-secret",
        },
    )
    api_app = _make_test_app(
        runtime_paths,
        _config_payload(worker_scope="shared", allowed_users=["@alice:example.org"]),
    )
    provider, target = _general_agent_reset_target(api_app, runtime_paths)
    reset_url = asyncio.run(oauth_reset.issue_browser_oauth_reset_url(target))
    publish_api_payload(api_app, _config_payload(worker_scope="shared", allowed_users=[]))

    with patch("mindroom.api.oauth.snapshot_oauth_providers", return_value={provider.id: provider}):
        with TestClient(api_app, base_url="http://localhost:8765") as client:
            confirmation = client.get(reset_url, follow_redirects=False)
            reset = client.post(reset_url, follow_redirects=False)

    assert confirmation.status_code == 409
    assert "not authorized" in confirmation.text
    assert reset.status_code == 409
    assert "not authorized" in reset.text


def test_private_agent_requester_can_resolve_own_oauth_reset_target(tmp_path: Path) -> None:
    """Private-agent requesters need no administrator or credential-manager grant to reset their own OAuth."""
    runtime_paths = _runtime_paths(tmp_path, _trusted_upstream_oauth_env())
    config_payload = _config_payload(worker_scope=None, allowed_users=[])
    agent_payload = config_payload["agents"]["general"]
    agent_payload.pop("worker_scope")
    agent_payload["private"] = {"per": "user_agent"}
    api_app = _make_test_app(runtime_paths, config_payload)
    config = main._app_context(api_app).runtime_config
    assert config is not None

    target = oauth_reset.resolve_oauth_reset_target(
        "google_drive",
        agent_name="general",
        config=config,
        runtime_paths=runtime_paths,
        membership_index=AgentReplyMembershipIndex(),
        execution_identity=ToolExecutionIdentity(
            channel="matrix",
            agent_name="general",
            requester_id="@alice:example.org",
            room_id="!room:example.org",
            thread_id=None,
            resolved_thread_id=None,
            session_id=None,
        ),
    )

    assert target.worker_target.worker_scope == "user_agent"
    assert target.worker_target.execution_identity is not None
    assert target.worker_target.execution_identity.requester_id == "@alice:example.org"


def test_browser_reset_rejects_stale_connection_generation(tmp_path: Path) -> None:
    """A reset link cannot delete credentials replaced after the link was issued."""
    runtime_paths = _runtime_paths(
        tmp_path,
        {
            "TEST_OAUTH_CLIENT_ID": "client-id",
            "TEST_OAUTH_CLIENT_SECRET": "client-secret",
            constants.OWNER_MATRIX_USER_ID_ENV: "@alice:example.org",
        },
    )
    api_app = _make_test_app(runtime_paths, _config_payload(worker_scope="user_agent"))
    provider, target = _general_agent_reset_target(api_app, runtime_paths)
    _publish_stored_oauth_credentials(
        provider,
        runtime_paths,
        {
            "token": "old-access-token",
            "refresh_token": "old-refresh-token",
            "client_id": "client-id",
            "scopes": list(provider.scopes),
            "_source": "oauth",
            "_oauth_provider": provider.id,
        },
    )
    reset_url = asyncio.run(oauth_reset.issue_browser_oauth_reset_url(target))

    async def replace_credentials() -> None:
        async with oauth_credential_store.oauth_credential_transaction(target.credential_context) as transaction:
            await transaction.publish(
                {
                    "token": "new-access-token",
                    "refresh_token": "new-refresh-token",
                    "client_id": "client-id",
                    "scopes": list(provider.scopes),
                    "_source": "oauth",
                    "_oauth_provider": provider.id,
                },
                advance_connection_generation=True,
            )
            await transaction.commit()

    asyncio.run(replace_credentials())

    with patch("mindroom.api.oauth.snapshot_oauth_providers", return_value={provider.id: provider}):
        with TestClient(api_app, base_url="http://localhost:8765") as client:
            login_with_api_key(client)
            response = client.post(reset_url, follow_redirects=False)

    assert response.status_code == 409
    assert response.headers["content-type"].startswith("text/html")
    assert "Start the connection again from the dashboard" in response.text
    assert '"detail"' not in response.text
    credentials = _stored_oauth_credentials(provider, runtime_paths)
    assert credentials is not None
    assert credentials["refresh_token"] == "new-refresh-token"


def test_browser_reset_rejects_target_removed_by_config_reload(tmp_path: Path) -> None:
    """A link cannot reset credentials after its provider tool leaves the live agent config."""
    runtime_paths = _runtime_paths(
        tmp_path,
        {
            "TEST_OAUTH_CLIENT_ID": "client-id",
            "TEST_OAUTH_CLIENT_SECRET": "client-secret",
            constants.OWNER_MATRIX_USER_ID_ENV: "@alice:example.org",
        },
    )
    api_app = _make_test_app(runtime_paths, _config_payload(worker_scope="user_agent"))
    provider = _fake_provider(
        provider_id="google_drive",
        credential_service="google_drive_oauth",
        tool_config_service="google_drive",
    )
    config = main._app_context(api_app).runtime_config
    assert config is not None
    identity = ToolExecutionIdentity(
        channel="matrix",
        agent_name="general",
        requester_id="@alice:example.org",
        room_id="!room:example.org",
        thread_id=None,
        resolved_thread_id=None,
        session_id=None,
    )
    target = oauth_reset.resolve_oauth_reset_target(
        provider.id,
        agent_name="general",
        config=config,
        runtime_paths=runtime_paths,
        membership_index=AgentReplyMembershipIndex(),
        execution_identity=identity,
    )
    _publish_stored_oauth_credentials(
        provider,
        runtime_paths,
        {
            "token": "old-access-token",
            "refresh_token": "old-refresh-token",
            "client_id": "client-id",
            "scopes": list(provider.scopes),
            "_source": "oauth",
            "_oauth_provider": provider.id,
        },
    )
    reset_url = asyncio.run(oauth_reset.issue_browser_oauth_reset_url(target))
    reloaded_payload = _config_payload(worker_scope="user_agent")
    reloaded_payload["agents"]["general"]["tools"] = []
    publish_api_payload(api_app, reloaded_payload)

    with patch("mindroom.api.oauth.snapshot_oauth_providers", return_value={provider.id: provider}):
        with TestClient(api_app, base_url="http://localhost:8765") as client:
            login_with_api_key(client)
            confirmation = client.get(reset_url, follow_redirects=False)
            response = client.post(reset_url, follow_redirects=False)

    assert confirmation.status_code == 409
    assert confirmation.headers["content-type"].startswith("text/html")
    assert "not available to this agent" in confirmation.text
    assert '"detail"' not in confirmation.text
    assert response.status_code == 409
    credentials = _stored_oauth_credentials(provider, runtime_paths)
    assert credentials is not None
    assert credentials["refresh_token"] == "old-refresh-token"


def test_spotify_connect_refuses_an_isolating_worker_scope(tmp_path: Path) -> None:
    """Spotify only runs unscoped or shared, so a connection for an isolating scope is refused."""
    runtime_paths = _runtime_paths(tmp_path, {constants.OWNER_MATRIX_USER_ID_ENV: "@alice:example.org"})
    api_app = _make_test_app(runtime_paths, _config_payload(worker_scope="user"))

    with TestClient(api_app) as client:
        login_with_api_key(client)
        response = client.post("/api/oauth/spotify/connect?agent_name=general")

    assert response.status_code == 400
    assert "worker_scope=user" in response.json()["detail"]


def test_browser_reset_rejects_a_target_whose_scope_changed_since_the_link(tmp_path: Path) -> None:
    """A link cannot reset the credentials of another scope after a reload moves the agent to it."""
    runtime_paths = _runtime_paths(
        tmp_path,
        {
            "TEST_OAUTH_CLIENT_ID": "client-id",
            "TEST_OAUTH_CLIENT_SECRET": "client-secret",
            constants.OWNER_MATRIX_USER_ID_ENV: "@alice:example.org",
        },
    )
    api_app = _make_test_app(runtime_paths, _config_payload(worker_scope="user_agent"))
    provider = _fake_provider(
        provider_id="google_drive",
        credential_service="google_drive_oauth",
        tool_config_service="google_drive",
    )
    config = main._app_context(api_app).runtime_config
    assert config is not None
    target = oauth_reset.resolve_oauth_reset_target(
        provider.id,
        agent_name="general",
        config=config,
        runtime_paths=runtime_paths,
        membership_index=AgentReplyMembershipIndex(),
        execution_identity=ToolExecutionIdentity(
            channel="matrix",
            agent_name="general",
            requester_id="@alice:example.org",
            room_id="!room:example.org",
            thread_id=None,
            resolved_thread_id=None,
            session_id=None,
        ),
    )
    reset_url = asyncio.run(oauth_reset.issue_browser_oauth_reset_url(target))
    publish_api_payload(api_app, _config_payload(worker_scope="user"))

    with patch("mindroom.api.oauth.snapshot_oauth_providers", return_value={provider.id: provider}):
        with TestClient(api_app, base_url="http://localhost:8765") as client:
            login_with_api_key(client)
            response = client.post(reset_url, follow_redirects=False)

    assert response.status_code == 400
    assert response.json()["detail"] == "OAuth link target does not match this request"


def test_browser_reset_rejects_a_different_authenticated_requester(tmp_path: Path) -> None:
    """A reset link visible to another room member cannot cross requester scope."""
    runtime_paths = _runtime_paths(tmp_path, _trusted_upstream_oauth_env())
    api_app = _make_test_app(
        runtime_paths,
        _config_payload(
            worker_scope="user_agent",
            allowed_users=["@alice:example.org"],
        ),
    )
    provider, target = _general_agent_reset_target(api_app, runtime_paths)
    reset_url = asyncio.run(oauth_reset.issue_browser_oauth_reset_url(target))
    bob_headers = {
        **trusted_upstream_headers(user_id="bob", email="bob@example.com", matrix_user_id="@bob:example.org"),
        "Origin": "http://localhost:8765",  # a same-origin POST, so only the requester check can refuse it
    }

    with patch("mindroom.api.oauth.snapshot_oauth_providers", return_value={provider.id: provider}):
        with TestClient(api_app, base_url="http://localhost:8765") as client:
            confirmation = client.get(reset_url, headers=bob_headers, follow_redirects=False)
            reset = client.post(reset_url, headers=bob_headers, follow_redirects=False)

    assert confirmation.status_code == 403
    assert confirmation.headers["content-type"].startswith("text/html")
    assert '"detail"' not in confirmation.text
    assert reset.status_code == 403
    assert "same-origin" not in reset.text


def test_disconnect_invalidates_oauth_state_issued_before_reset(tmp_path: Path) -> None:
    """A callback state issued before disconnect cannot recreate the deleted connection."""
    runtime_paths = _runtime_paths(
        tmp_path,
        {
            "TEST_OAUTH_CLIENT_ID": "client-id",
            "TEST_OAUTH_CLIENT_SECRET": "client-secret",
            constants.OWNER_MATRIX_USER_ID_ENV: "@alice:example.org",
        },
    )
    api_app = _make_test_app(runtime_paths, _config_payload(worker_scope="user_agent"))
    provider = _fake_provider(
        provider_id="google_drive",
        credential_service="google_drive_oauth",
        tool_config_service="google_drive",
    )

    with patch("mindroom.api.oauth.snapshot_oauth_providers", return_value={provider.id: provider}):
        with TestClient(api_app) as client:
            login_with_api_key(client)
            connect_response = client.post(f"/api/oauth/{provider.id}/connect?agent_name=general")
            stale_state = _state_from_auth_url(connect_response.json()["auth_url"])
            disconnect_response = client.post(f"/api/oauth/{provider.id}/disconnect?agent_name=general")
            callback_response = client.get(
                f"/api/oauth/{provider.id}/callback?code=stale-code&state={stale_state}",
                follow_redirects=False,
            )

    assert connect_response.status_code == 200
    assert disconnect_response.status_code == 200
    assert callback_response.status_code == 409
    assert _stored_oauth_credentials(provider, runtime_paths) is None


def test_disconnect_deletes_mcp_credentials_encrypted_with_unreadable_key(tmp_path: Path) -> None:
    """Dashboard disconnect must recover an MCP credential that the active key cannot decrypt."""
    correct_key = base64.urlsafe_b64encode(b"a" * 32).decode()
    wrong_key = base64.urlsafe_b64encode(b"b" * 32).decode()
    runtime_paths = _runtime_paths(
        tmp_path,
        {
            "MINDROOM_CREDENTIALS_ENCRYPTION_KEY": correct_key,
            constants.OWNER_MATRIX_USER_ID_ENV: "@alice:example.org",
        },
    )
    api_app = _make_test_app(runtime_paths, _mcp_oauth_config_payload())
    credentials_manager = get_runtime_credentials_manager(runtime_paths)
    provider = _fake_provider(provider_id="mcp_demo", credential_service="mcp_demo_oauth")
    context = _oauth_credential_context(provider, runtime_paths)
    wrong_key_manager = CredentialsManager(
        credentials_manager.base_path,
        shared_base_path=credentials_manager.shared_base_path,
        encryption_key=wrong_key,
    )
    publish_oauth_credentials(
        provider,
        {
            "access_token": "unreadable-access-token",
            "refresh_token": "unreadable-refresh-token",
            "_source": "oauth",
            "_oauth_provider": "mcp_demo",
        },
        credentials_manager=wrong_key_manager,
        worker_target=context.worker_target,
    )
    with pytest.raises(OAuthProviderError, match="could not be loaded"):
        oauth_lifecycle.load_oauth_credentials_snapshot_sync(context)
    mcp_manager = MCPServerManager(runtime_paths)
    bind_mcp_server_manager(mcp_manager)
    with TestClient(api_app) as client:
        login_with_api_key(client)
        response = client.post("/api/oauth/mcp_demo/disconnect?agent_name=general")
    assert response.status_code == 200
    assert _stored_oauth_credentials(provider, runtime_paths) is None


@pytest.mark.parametrize("unreadable_kind", ["corrupt_plaintext", "wrong_key"])
def test_unreadable_oauth_status_can_be_reset_and_reconnected(
    tmp_path: Path,
    unreadable_kind: str,
) -> None:
    """Dashboard status must expose the decode-free reset path for unreadable OAuth state."""
    active_key = base64.urlsafe_b64encode(b"a" * 32).decode()
    wrong_key = base64.urlsafe_b64encode(b"b" * 32).decode()
    runtime_paths = _runtime_paths(
        tmp_path,
        {
            "MINDROOM_CREDENTIALS_ENCRYPTION_KEY": active_key,
            "TEST_OAUTH_CLIENT_ID": "client-id",
            "TEST_OAUTH_CLIENT_SECRET": "client-secret",
            constants.OWNER_MATRIX_USER_ID_ENV: "@alice:example.org",
        },
    )
    api_app = _make_test_app(runtime_paths, _config_payload(worker_scope="user_agent"))
    provider = _fake_provider()
    context = _oauth_credential_context(provider, runtime_paths)
    credentials = {
        "token": "unreadable-access-token",
        "refresh_token": "unreadable-refresh-token",
        "_source": "oauth",
        "_oauth_provider": provider.id,
    }
    if unreadable_kind == "wrong_key":
        credentials_manager = get_runtime_credentials_manager(runtime_paths)
        wrong_key_manager = CredentialsManager(
            credentials_manager.base_path,
            shared_base_path=credentials_manager.shared_base_path,
            encryption_key=wrong_key,
        )
        publish_oauth_credentials(
            provider,
            credentials,
            credentials_manager=wrong_key_manager,
            worker_target=context.worker_target,
        )
    else:
        _publish_stored_oauth_credentials(provider, runtime_paths, credentials)
        corrupt_oauth_credential_payload(
            oauth_credential_store._oauth_credential_database_path(context),
            b"corrupt-plaintext-secret",
        )

    with patch("mindroom.api.oauth.snapshot_oauth_providers", return_value={provider.id: provider}):
        with TestClient(api_app) as client:
            login_with_api_key(client)
            unreadable_status = client.get(f"/api/oauth/{provider.id}/status?agent_name=general")
            disconnect_response = client.post(f"/api/oauth/{provider.id}/disconnect?agent_name=general")
            reset_status = client.get(f"/api/oauth/{provider.id}/status?agent_name=general")
            connect_response = client.post(f"/api/oauth/{provider.id}/connect?agent_name=general")
            state = _state_from_auth_url(connect_response.json()["auth_url"])
            callback_response = client.get(
                f"/api/oauth/{provider.id}/callback?code=test-code&state={state}",
                follow_redirects=False,
            )
            connected_status = client.get(f"/api/oauth/{provider.id}/status?agent_name=general")

    assert unreadable_status.status_code == 200
    assert unreadable_status.json()["connected"] is False
    assert unreadable_status.json()["reset_required"] is True
    assert unreadable_status.json()["issue"] is None
    assert unreadable_status.json()["issue_detail"] is None
    assert disconnect_response.status_code == 200
    assert reset_status.status_code == 200
    assert reset_status.json()["reset_required"] is False
    assert connect_response.status_code == 200
    assert callback_response.status_code == 307
    assert connected_status.status_code == 200
    assert connected_status.json()["connected"] is True
    assert connected_status.json()["reset_required"] is False


@pytest.mark.parametrize(
    ("failure", "status", "message"),
    [
        (
            OAuthCredentialConflictError("OAuth connection state is stale because this credential changed"),
            409,
            "Start the connection again from the dashboard",
        ),
        (OAuthProviderError("provider-controlled-callback-secret"), 400, "OAuth callback could not be completed"),
    ],
    ids=["connection-reset-during-exchange", "provider-controlled-exchange-error"],
)
def test_callback_maps_exchange_failures_to_a_safe_error_page(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    failure: Exception,
    status: int,
    message: str,
) -> None:
    """A reset after the target precheck stays the public 409 conflict, and provider text never escapes the callback."""
    runtime_paths = _runtime_paths(
        tmp_path,
        {
            "TEST_OAUTH_CLIENT_ID": "client-id",
            "TEST_OAUTH_CLIENT_SECRET": "client-secret",
            constants.OWNER_MATRIX_USER_ID_ENV: "@alice:example.org",
        },
    )
    api_app = _make_test_app(runtime_paths, _config_payload())
    provider = _fake_provider()
    monkeypatch.setattr(oauth_api, "exchange_and_store_oauth_credentials", AsyncMock(side_effect=failure))

    with patch("mindroom.api.oauth.snapshot_oauth_providers", return_value={provider.id: provider}):
        with TestClient(api_app) as client:
            login_with_api_key(client)
            connect_response = client.post(f"/api/oauth/{provider.id}/connect?agent_name=general")
            state = _state_from_auth_url(connect_response.json()["auth_url"])
            response = client.get(f"/api/oauth/{provider.id}/callback?code=test-code&state={state}")

    assert response.status_code == status
    assert response.headers["content-type"].startswith("text/html")
    assert message in response.text
    assert "provider-controlled-callback-secret" not in response.text
    _expect_opener_notice(response, provider_id=provider.id, status="error", flow_id=connect_response.json()["flow_id"])


@pytest.mark.parametrize(
    ("authored_worker_scope", "private_scope", "expected_scope"),
    [
        pytest.param(None, None, None, id="unscoped"),
        pytest.param("shared", None, "shared", id="shared"),
        pytest.param("user", None, "user", id="user"),
        pytest.param("user_agent", None, "user_agent", id="user-agent"),
        pytest.param(None, "user_agent", "user_agent", id="private-per-user-agent"),
    ],
)
def test_generated_mcp_oauth_routes_follow_agent_scope_for_connect_status_and_disconnect(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    authored_worker_scope: WorkerScope | None,
    private_scope: WorkerScope | None,
    expected_scope: WorkerScope | None,
) -> None:
    runtime_paths = _runtime_paths(
        tmp_path,
        {constants.OWNER_MATRIX_USER_ID_ENV: "@alice:example.org"},
    )
    config_payload = _mcp_oauth_config_payload(worker_scope=authored_worker_scope)
    if private_scope is not None:
        config_payload["administrators"] = ["@admin:example.org"]
        agent_payload = config_payload["agents"]["general"]
        agent_payload.pop("worker_scope")
        agent_payload["private"] = {"per": private_scope}
    api_app = _make_test_app(runtime_paths, config_payload)
    manager = get_runtime_credentials_manager(runtime_paths)
    manager.save_credentials(
        "mcp_demo_oauth_client",
        {
            "client_id": "mcp-public-client",
            "_source": "ui",
        },
    )
    seen_fetch: dict[str, object] = {}

    class FakeOAuth2Client:
        def __init__(self, **kwargs: object) -> None:
            assert kwargs["client_id"] == "mcp-public-client"
            assert kwargs["client_secret"] is None
            assert kwargs["token_endpoint_auth_method"] == "none"

        async def __aenter__(self) -> FakeOAuth2Client:
            return self

        async def __aexit__(self, *_args: object) -> None:
            return None

        def register_compliance_hook(self, _hook_type: str, _hook: object) -> None:
            return None

        async def fetch_token(self, url: str, **kwargs: object) -> dict[str, object]:
            seen_fetch["url"] = url
            seen_fetch["kwargs"] = kwargs
            return {
                "access_token": "mcp-access-token",
                "refresh_token": "mcp-refresh-token",
                "token_type": "Bearer",
                "expires_in": 3600,
            }

    monkeypatch.setattr("authlib.integrations.httpx_client.AsyncOAuth2Client", FakeOAuth2Client)
    config = main._app_context(api_app).runtime_config
    assert config is not None
    generated_provider = config_plugins(config, runtime_paths).oauth_providers["mcp_demo"]

    with TestClient(api_app) as client:
        login_with_api_key(client)
        connect_response = client.post("/api/oauth/mcp_demo/connect?agent_name=general")
        state = _state_from_auth_url(connect_response.json()["auth_url"])
        callback_response = client.get(
            f"/api/oauth/mcp_demo/callback?code=test-code&state={state}",
            follow_redirects=False,
        )
        status_response = client.get("/api/oauth/mcp_demo/status?agent_name=general")
        connected_credentials = _stored_oauth_credentials(
            generated_provider,
            runtime_paths,
            worker_scope=expected_scope,
        )
        disconnect_response = client.post("/api/oauth/mcp_demo/disconnect?agent_name=general")
        disconnected_status_response = client.get("/api/oauth/mcp_demo/status?agent_name=general")

    assert connect_response.status_code == 200
    connect_params = parse_qs(urlparse(connect_response.json()["auth_url"]).query)
    assert connect_params["client_id"] == ["mcp-public-client"]
    assert connect_params["code_challenge_method"] == ["S256"]
    assert callback_response.status_code == 307
    assert urlparse(callback_response.headers["location"]).path == "/api/oauth/mcp_demo/success"
    assert seen_fetch["url"] == "https://auth.example.test/token"
    fetch_kwargs = seen_fetch["kwargs"]
    assert isinstance(fetch_kwargs, dict)
    assert fetch_kwargs["code"] == "test-code"
    assert fetch_kwargs["code_verifier"]
    assert status_response.status_code == 200
    assert status_response.json()["connected"] is True
    assert connected_credentials is not None
    assert connected_credentials["token"] == "mcp-access-token"
    assert disconnect_response.status_code == 200
    assert disconnected_status_response.status_code == 200
    assert disconnected_status_response.json()["connected"] is False
    assert (
        _stored_oauth_credentials(
            generated_provider,
            runtime_paths,
            worker_scope=expected_scope,
        )
        is None
    )


@pytest.mark.parametrize("existing_token_client_id", ["old-client-id", None], ids=["previous-client", "unknown-client"])
def test_callback_does_not_preserve_refresh_token_from_previous_client(
    tmp_path: Path,
    existing_token_client_id: str | None,
) -> None:
    runtime_paths = _runtime_paths(
        tmp_path,
        {constants.OWNER_MATRIX_USER_ID_ENV: "@alice:example.org"},
    )
    api_app = _make_test_app(runtime_paths, _config_payload(worker_scope="user_agent"))
    provider = _fake_provider(
        provider_id="google_drive",
        credential_service="google_drive_oauth",
        tool_config_service="google_drive",
        client_config_services=("google_drive_oauth_client",),
        include_refresh_token=False,
    )
    manager = get_runtime_credentials_manager(runtime_paths)
    manager.save_credentials(
        "google_drive_oauth_client",
        {
            "client_id": "new-client-id",
            "client_secret": "stored-client-secret",
            "_source": "ui",
        },
    )
    existing_token_credentials = {
        "token": "old-access-token",
        "refresh_token": "old-refresh-token",
        "scopes": list(provider.scopes),
        "_source": "oauth",
        "_oauth_provider": provider.id,
        "_oauth_claims": {
            "sub": "subject-1",
            "email": "alice@example.com",
        },
        "_oauth_claims_verified": True,
    }
    if existing_token_client_id is not None:
        existing_token_credentials["client_id"] = existing_token_client_id
    manager.for_primary_runtime_scope("@alice:example.org", "general").save_credentials(
        provider.credential_service,
        existing_token_credentials,
    )

    with patch("mindroom.api.oauth.snapshot_oauth_providers", return_value={provider.id: provider}):
        with TestClient(api_app) as client:
            login_with_api_key(client)
            connect_response = client.post(f"/api/oauth/{provider.id}/connect?agent_name=general")
            state = _state_from_auth_url(connect_response.json()["auth_url"])
            callback_response = client.get(
                f"/api/oauth/{provider.id}/callback?code=test-code&state={state}",
                follow_redirects=False,
            )

    assert callback_response.status_code == 307
    scoped_credentials = _stored_oauth_credentials(provider, runtime_paths)
    assert scoped_credentials is not None
    assert scoped_credentials["client_id"] == "new-client-id"
    assert "refresh_token" not in scoped_credentials


def test_user_scope_oauth_token_not_in_worker_path(tmp_path: Path) -> None:
    runtime_paths = _runtime_paths(
        tmp_path,
        {
            "TEST_OAUTH_CLIENT_ID": "client-id",
            "TEST_OAUTH_CLIENT_SECRET": "client-secret",
            constants.OWNER_MATRIX_USER_ID_ENV: "@alice:example.org",
        },
    )
    api_app = _make_test_app(runtime_paths, _config_payload(worker_scope="user"))
    provider = _fake_provider(provider_id="google_drive", credential_service="google_drive_oauth")
    manager = get_runtime_credentials_manager(runtime_paths)
    user_worker_key = _worker_key_for_matrix_user("@alice:example.org", "user")

    with patch("mindroom.api.oauth.snapshot_oauth_providers", return_value={provider.id: provider}):
        with TestClient(api_app) as client:
            login_with_api_key(client)
            connect_response = client.post(f"/api/oauth/{provider.id}/connect?agent_name=general")
            state = _state_from_auth_url(connect_response.json()["auth_url"])
            callback_response = client.get(
                f"/api/oauth/{provider.id}/callback?code=test-code&state={state}",
                follow_redirects=False,
            )

    assert callback_response.status_code == 307
    stored_credentials = _stored_oauth_credentials(
        provider,
        runtime_paths,
        worker_scope="user",
        agent_name="general",
    )
    assert stored_credentials is not None
    assert stored_credentials["token"] == "google_drive-access-token"
    assert not manager.for_worker(user_worker_key).get_credentials_path(provider.credential_service).exists()


def test_shared_scope_oauth_token_uses_agent_store_not_shared_or_worker_path(tmp_path: Path) -> None:
    runtime_paths = _runtime_paths(
        tmp_path,
        {
            "TEST_OAUTH_CLIENT_ID": "client-id",
            "TEST_OAUTH_CLIENT_SECRET": "client-secret",
            constants.OWNER_MATRIX_USER_ID_ENV: "@alice:example.org",
        },
    )
    api_app = _make_test_app(runtime_paths, _config_payload(worker_scope="shared"))
    provider = _fake_provider(provider_id="google_drive", credential_service="google_drive_oauth")

    with patch("mindroom.api.oauth.snapshot_oauth_providers", return_value={provider.id: provider}):
        with TestClient(api_app) as client:
            login_with_api_key(client)
            connect_response = client.post(f"/api/oauth/{provider.id}/connect?agent_name=general")
            state = _state_from_auth_url(connect_response.json()["auth_url"])
            callback_response = client.get(
                f"/api/oauth/{provider.id}/callback?code=test-code&state={state}",
                follow_redirects=False,
            )

    assert callback_response.status_code == 307
    agent_credentials = _stored_oauth_credentials(provider, runtime_paths, worker_scope="shared")
    assert agent_credentials is not None
    assert agent_credentials["token"] == "google_drive-access-token"
    assert _stored_oauth_credentials(provider, runtime_paths, worker_scope=None) is None
    assert _stored_oauth_credentials(provider, runtime_paths, worker_scope="shared", agent_name="other") is None


@pytest.mark.parametrize(
    ("worker_scope", "agent_query"),
    [
        (None, ""),
        ("shared", "?agent_name=general"),
    ],
)
def test_requester_scoped_provider_uses_user_store_for_non_private_agent_runtime(
    tmp_path: Path,
    worker_scope: str | None,
    agent_query: str,
) -> None:
    runtime_paths = _runtime_paths(
        tmp_path,
        {
            "TEST_OAUTH_CLIENT_ID": "client-id",
            "TEST_OAUTH_CLIENT_SECRET": "client-secret",
            constants.OWNER_MATRIX_USER_ID_ENV: "@alice:example.org",
        },
    )
    api_app = _make_test_app(runtime_paths, _config_payload(worker_scope=worker_scope))
    provider = _fake_provider(
        provider_id="github",
        credential_service="github_oauth",
        requester_scoped_credentials=True,
    )

    with patch("mindroom.api.oauth.snapshot_oauth_providers", return_value={provider.id: provider}):
        with TestClient(api_app) as client:
            login_with_api_key(client)
            connect_response = client.post(f"/api/oauth/{provider.id}/connect{agent_query}")
            state = _state_from_auth_url(connect_response.json()["auth_url"])
            callback_response = client.get(
                f"/api/oauth/{provider.id}/callback?code=test-code&state={state}",
                follow_redirects=False,
            )

    assert callback_response.status_code == 307
    user_credentials = _stored_oauth_credentials(
        provider,
        runtime_paths,
        worker_scope="user",
        agent_name="oauth" if worker_scope is None else "general",
    )
    assert user_credentials is not None
    assert user_credentials["token"] == "github-access-token"


def test_requester_scoped_conversation_link_for_user_agent_uses_user_store(tmp_path: Path) -> None:
    runtime_paths = _runtime_paths(tmp_path, _trusted_upstream_oauth_env())
    api_app = _make_test_app(
        runtime_paths,
        _config_payload(
            worker_scope="user_agent",
            allowed_users=["@alice:example.org"],
        ),
    )
    provider = _fake_provider(
        provider_id="github",
        credential_service="github_oauth",
        requester_scoped_credentials=True,
    )
    identity = ToolExecutionIdentity(
        channel="matrix",
        agent_name="general",
        requester_id="@alice:example.org",
        room_id="!room:example.org",
        thread_id=None,
        resolved_thread_id=None,
        session_id=None,
    )
    runtime_target = resolve_worker_target("user_agent", "general", execution_identity=identity)
    oauth_target = oauth_lifecycle.oauth_credentials_worker_target(provider, runtime_paths, runtime_target)
    assert oauth_target is not None
    assert oauth_target.worker_scope == "user"
    connect_url = urlparse(oauth_service.oauth_connect_url(provider, runtime_paths, worker_target=oauth_target))
    authorize_path = f"{connect_url.path}?{connect_url.query}"

    with patch("mindroom.api.oauth.snapshot_oauth_providers", return_value={provider.id: provider}):
        with TestClient(api_app) as client:
            authorize_response = client.get(
                authorize_path,
                headers=trusted_upstream_headers(),
                follow_redirects=False,
            )
            state = _state_from_auth_url(authorize_response.headers["location"])
            callback_response = client.get(
                f"/api/oauth/{provider.id}/callback?code=test-code&state={state}",
                headers=trusted_upstream_headers(),
                follow_redirects=False,
            )

    assert authorize_response.status_code == 307
    assert callback_response.status_code == 200
    user_credentials = _stored_oauth_credentials(provider, runtime_paths, worker_scope="user")
    assert user_credentials is not None
    assert user_credentials["token"] == "github-access-token"


def _conversation_connect_path(
    provider: OAuthProvider,
    runtime_paths: constants.RuntimePaths,
    *,
    worker_scope: str | None,
    requester_id: str = "@alice:example.org",
) -> str:
    """Return the browser path of the connect link an agent posts after a missing-credentials tool result."""
    identity = ToolExecutionIdentity(
        channel="matrix",
        agent_name="general",
        requester_id=requester_id,
        room_id="!room:example.org",
        thread_id=None,
        resolved_thread_id=None,
        session_id=None,
    )
    runtime_target = resolve_worker_target(worker_scope, "general", execution_identity=identity)
    oauth_target = oauth_lifecycle.oauth_credentials_worker_target(provider, runtime_paths, runtime_target)
    connect_url = urlparse(oauth_service.oauth_connect_url(provider, runtime_paths, worker_target=oauth_target))
    return f"{connect_url.path}?{connect_url.query}"


@pytest.mark.usefixtures("enforce_turn_authorization")
@pytest.mark.parametrize(
    ("worker_scope", "requester_scoped", "agent_users", "expected_status"),
    [
        # The link would store only the requester's own account, so agent access is enough.
        (None, True, ["@alice:example.org"], 307),
        ("shared", True, ["@alice:example.org"], 307),
        ("user_agent", False, ["@alice:example.org"], 307),
        # Without agent access the requester may not connect anything for it.
        (None, True, [], 403),
        # A shared account still needs an administrator or credential manager.
        ("shared", False, ["@alice:example.org"], 403),
    ],
)
def test_agent_users_connect_their_own_accounts_from_a_chat_link(
    tmp_path: Path,
    worker_scope: str | None,
    requester_scoped: bool,
    agent_users: list[str],
    expected_status: int,
) -> None:
    """Chat links follow the Connections portal: a requester-owned account needs agent access, not management."""
    runtime_paths = _runtime_paths(tmp_path, _trusted_upstream_oauth_env())
    payload = _config_payload(worker_scope=worker_scope, allowed_users=agent_users)
    payload["agents"]["general"]["credential_managers"] = []
    api_app = _make_test_app(runtime_paths, payload)
    provider = _fake_provider(
        provider_id="github",
        credential_service="github_oauth",
        requester_scoped_credentials=requester_scoped,
    )
    authorize_path = _conversation_connect_path(provider, runtime_paths, worker_scope=worker_scope)

    with patch("mindroom.api.oauth.snapshot_oauth_providers", return_value={provider.id: provider}):
        with TestClient(api_app) as client:
            authorize_response = client.get(
                authorize_path,
                headers={**trusted_upstream_headers(), "Origin": _LOCAL_ORIGIN},
                follow_redirects=False,
            )
            assert authorize_response.status_code == expected_status
            if expected_status != 307:
                return
            state = _state_from_auth_url(authorize_response.headers["location"])
            callback_response = client.get(
                f"/api/oauth/{provider.id}/callback?code=test-code&state={state}",
                headers=trusted_upstream_headers(),
                follow_redirects=False,
            )

    assert callback_response.status_code == 200
    _expect_opener_notice(callback_response, provider_id=provider.id, status="connected")


def test_bridge_alias_reset_link_authorizes_and_callback_stores_canonical_scope(tmp_path: Path) -> None:
    """An alias-issued reset link must survive browser authorization and callback binding."""
    alias = "@telegram_alice:example.org"
    canonical = "@alice:example.org"
    runtime_paths = _runtime_paths(tmp_path, _trusted_upstream_oauth_env())
    api_app = _make_test_app(
        runtime_paths,
        _config_payload(
            worker_scope="user_agent",
            allowed_users=[canonical],
            aliases={canonical: [alias]},
        ),
    )
    provider = _fake_provider(
        provider_id="github",
        credential_service="github_oauth",
        requester_scoped_credentials=True,
    )
    identity = ToolExecutionIdentity(
        channel="matrix",
        agent_name="general",
        requester_id=alias,
        room_id="!room:example.org",
        thread_id=None,
        resolved_thread_id=None,
        session_id=None,
    )
    raw_target = resolve_worker_target("user_agent", "general", execution_identity=identity)
    config = main._app_context(api_app).runtime_config
    assert config is not None
    context = oauth_lifecycle.resolve_oauth_credential_context(
        provider,
        runtime_paths,
        get_runtime_credentials_manager(runtime_paths),
        raw_target,
        config=config,
    )
    assert context.worker_target is not None
    assert context.worker_target.execution_identity is not None
    assert context.worker_target.execution_identity.requester_id == canonical
    publish_oauth_credentials(
        provider,
        {"refresh_token": "old-refresh-token"},
        credentials_manager=context.credentials_manager,
        worker_target=context.worker_target,
    )
    asyncio.run(oauth_lifecycle.reset_oauth_credentials(context))
    connect_url = urlparse(
        oauth_service.oauth_connect_url(provider, runtime_paths, worker_target=context.worker_target),
    )

    with patch("mindroom.api.oauth.snapshot_oauth_providers", return_value={provider.id: provider}):
        with TestClient(api_app) as client:
            authorize_response = client.get(
                f"{connect_url.path}?{connect_url.query}",
                headers=trusted_upstream_headers(matrix_user_id=alias),
                follow_redirects=False,
            )
            state = _state_from_auth_url(authorize_response.headers["location"])
            callback_response = client.get(
                f"/api/oauth/{provider.id}/callback?code=test-code&state={state}",
                headers=trusted_upstream_headers(matrix_user_id=alias),
                follow_redirects=False,
            )

    assert authorize_response.status_code == 307
    assert callback_response.status_code == 200
    canonical_credentials = _stored_oauth_credentials(
        provider,
        runtime_paths,
        worker_scope="user",
        requester_id=canonical,
    )
    alias_credentials = _stored_oauth_credentials(
        provider,
        runtime_paths,
        worker_scope="user",
        requester_id=alias,
    )
    assert canonical_credentials is not None
    assert canonical_credentials["token"] == "github-access-token"
    assert alias_credentials is None


def test_shared_scope_plugin_oauth_token_uses_agent_store_not_shared_or_worker_path(tmp_path: Path) -> None:
    runtime_paths = _runtime_paths(
        tmp_path,
        {
            "TEST_OAUTH_CLIENT_ID": "client-id",
            "TEST_OAUTH_CLIENT_SECRET": "client-secret",
            constants.OWNER_MATRIX_USER_ID_ENV: "@alice:example.org",
        },
    )
    api_app = _make_test_app(runtime_paths, _config_payload(worker_scope="shared"))
    provider = _fake_provider(
        provider_id="acme",
        credential_service="acme_oauth",
        tool_config_service="acme",
        client_config_services=("acme_oauth_client",),
    )
    manager = get_runtime_credentials_manager(runtime_paths)
    manager.save_credentials(
        "acme_oauth_client",
        {
            "client_id": "client-id",
            "client_secret": "client-secret",
            "_source": "ui",
        },
    )

    with patch("mindroom.api.oauth.snapshot_oauth_providers", return_value={provider.id: provider}):
        with TestClient(api_app) as client:
            login_with_api_key(client)
            connect_response = client.post(f"/api/oauth/{provider.id}/connect?agent_name=general")
            state = _state_from_auth_url(connect_response.json()["auth_url"])
            callback_response = client.get(
                f"/api/oauth/{provider.id}/callback?code=test-code&state={state}",
                follow_redirects=False,
            )

    assert callback_response.status_code == 307
    agent_credentials = _stored_oauth_credentials(provider, runtime_paths, worker_scope="shared")
    assert agent_credentials is not None
    assert agent_credentials["token"] == "acme-access-token"
    assert _stored_oauth_credentials(provider, runtime_paths, worker_scope=None) is None


def test_user_agent_scope_plugin_oauth_token_uses_private_store_not_worker_path(tmp_path: Path) -> None:
    runtime_paths = _runtime_paths(
        tmp_path,
        {
            "TEST_OAUTH_CLIENT_ID": "client-id",
            "TEST_OAUTH_CLIENT_SECRET": "client-secret",
            constants.OWNER_MATRIX_USER_ID_ENV: "@alice:example.org",
        },
    )
    api_app = _make_test_app(runtime_paths, _config_payload(worker_scope="user_agent"))
    provider = _fake_provider(
        provider_id="acme",
        credential_service="acme_oauth",
        tool_config_service="acme",
        client_config_services=("acme_oauth_client",),
    )
    manager = get_runtime_credentials_manager(runtime_paths)
    manager.save_credentials(
        "acme_oauth_client",
        {
            "client_id": "client-id",
            "client_secret": "client-secret",
            "_source": "ui",
        },
    )

    with patch("mindroom.api.oauth.snapshot_oauth_providers", return_value={provider.id: provider}):
        with TestClient(api_app) as client:
            login_with_api_key(client)
            connect_response = client.post(f"/api/oauth/{provider.id}/connect?agent_name=general")
            state = _state_from_auth_url(connect_response.json()["auth_url"])
            callback_response = client.get(
                f"/api/oauth/{provider.id}/callback?code=test-code&state={state}",
                follow_redirects=False,
            )

    assert callback_response.status_code == 307
    stored_credentials = _stored_oauth_credentials(provider, runtime_paths)
    assert stored_credentials is not None
    assert stored_credentials["token"] == "acme-access-token"


def test_dashboard_private_oauth_rejects_unbound_standalone_requester(tmp_path: Path) -> None:
    runtime_paths = _runtime_paths(
        tmp_path,
        {"TEST_OAUTH_CLIENT_ID": "client-id", "TEST_OAUTH_CLIENT_SECRET": "client-secret"},
    )
    api_app = _make_test_app(runtime_paths, _config_payload(worker_scope="user_agent"))
    provider = _fake_provider()

    with patch("mindroom.api.oauth.snapshot_oauth_providers", return_value={provider.id: provider}):
        with TestClient(api_app) as client:
            login_with_api_key(client)
            response = client.post(f"/api/oauth/{provider.id}/connect?agent_name=general")

    assert response.status_code == 403
    assert "Not authorized" in response.json()["detail"]


def _start_gmail_oauth_flow(
    client: TestClient,
    provider: OAuthProvider,
    paths: constants.RuntimePaths,
    *,
    entrypoint: str,
    upgrade: bool,
) -> str:
    """Start Gmail authorization and verify a signed link cannot change the requested scopes."""
    if entrypoint == "connect":
        params = {"agent_name": "general", **({"include_optional_scopes": "true"} if upgrade else {})}
        response = client.post("/api/oauth/google_gmail/connect", params=params)
        assert response.status_code == 200, response.text
        return response.json()["auth_url"]
    target = _oauth_credential_context(provider, paths).worker_target if entrypoint == "signed" else None
    url = urlparse(
        oauth_service.oauth_connect_url(provider, paths, worker_target=target, include_optional_scopes=True),
    )
    query = parse_qs(url.query)
    assert query["include_optional_scopes"] == ["true"]
    if entrypoint == "signed":
        assert query["connect_token"]
        tampered = client.get(url.path, params={**query, "include_optional_scopes": "false"})
        assert tampered.status_code == 400
    else:
        query["agent_name"] = ["general"]
    response = client.get(url.path, params=query, follow_redirects=False)
    assert response.status_code == 307, response.text
    return response.headers["location"]


@pytest.mark.parametrize(
    ("entrypoint", "upgrade", "explicit_grant", "existing_subject"),
    [
        pytest.param("connect", False, False, None, id="default"),
        pytest.param("connect", True, False, None, id="first-connect-with-optional-scope"),
        pytest.param("authorize", True, True, "new-sub", id="declined-upgrade"),
        pytest.param("signed", True, False, "new-sub", id="same-account-upgrade"),
        pytest.param("signed", True, False, "old-sub", id="refuse-account-switch"),
    ],
)
def test_gmail_authorization_and_callback_keep_optional_scopes_opt_in(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    entrypoint: str,
    upgrade: bool,
    explicit_grant: bool,
    existing_subject: str | None,
) -> None:
    """Binds the requested scopes and keeps an upgrade on the connected account."""
    paths = _runtime_paths(tmp_path, {constants.OWNER_MATRIX_USER_ID_ENV: "@alice:example.org"})
    payload = _config_payload()
    payload["agents"]["general"]["tools"] = ["gmail"]
    app = _make_test_app(paths, payload)
    provider = google_oauth_provider("google_gmail")
    required_scopes = [scope for scope in provider.scopes if scope != GOOGLE_GMAIL_SETTINGS_SCOPE]
    requested_scopes = list(provider.scopes) if upgrade else required_scopes
    get_runtime_credentials_manager(paths).save_credentials(
        "google_gmail_oauth_client",
        {"client_id": "client-id", "client_secret": "client-secret"},
    )
    email = "alice@gmail.example"
    if existing_subject is not None:
        _publish_stored_oauth_credentials(
            provider,
            paths,
            {
                "client_id": "client-id",
                "token": "existing-token",
                "scopes": required_scopes,
                "_oauth_claims": {"sub": existing_subject, "email": email},
                "_oauth_claims_verified": True,
            },
        )
    before = _stored_oauth_credentials(provider, paths)
    assert (before is not None) == (existing_subject is not None)
    token_body = {"access_token": "access-token", "id_token": "verified-id-token"}
    if explicit_grant:
        token_body["scope"] = " ".join(required_scopes)
    real_client = authlib_httpx_client.AsyncOAuth2Client
    transport = httpx2.MockTransport(lambda _request: httpx2.Response(200, json=token_body))
    monkeypatch.setattr(
        authlib_httpx_client,
        "AsyncOAuth2Client",
        lambda **kwargs: real_client(transport=transport, **kwargs),
    )
    monkeypatch.setattr(
        "google.oauth2.id_token.verify_oauth2_token",
        lambda *_args: {"sub": "new-sub", "email": email},
    )

    with TestClient(app) as client:
        login_with_api_key(client)
        auth_url = _start_gmail_oauth_flow(client, provider, paths, entrypoint=entrypoint, upgrade=upgrade)
        assert parse_qs(urlparse(auth_url).query)["scope"] == [" ".join(requested_scopes)]
        response = client.get(
            "/api/oauth/google_gmail/callback",
            params={"code": "test-code", "state": _state_from_auth_url(auth_url)},
            follow_redirects=False,
        )

        if explicit_grant:
            status = client.get("/api/oauth/google_gmail/status?agent_name=general")
            assert status.status_code == 200, status.text
            assert status.json()["connected"] is True
            assert status.json()["reconnect_to_enable"] == ["Gmail filters"]

    stored = _stored_oauth_credentials(provider, paths)
    if existing_subject == "old-sub":
        assert response.status_code == 400, response.text
        assert f"Sign in with the connected Gmail account ({email}) to add permissions" in _error_detail(response)
        assert stored == before
    else:
        assert response.status_code == (200 if entrypoint == "signed" or explicit_grant else 307), response.text
        assert stored is not None
        assert stored["token"] == "access-token"
        assert stored["scopes"] == (required_scopes if explicit_grant else requested_scopes)
    if explicit_grant:
        assert "Gmail is connected, but Gmail filters access was not granted" in response.text
        _expect_opener_notice(response, provider_id=provider.id, status="connected", auto_close=False)


@pytest.mark.parametrize(
    ("missing_scope", "expected_status"),
    [("https://www.googleapis.com/auth/gmail.modify", 400), (GOOGLE_GMAIL_SETTINGS_SCOPE, 307)],
    ids=["required-mailbox-scope", "optional-filter-scope"],
)
def test_single_gmail_callback_requires_mailbox_scope_but_not_filters(
    tmp_path: Path,
    missing_scope: str,
    expected_status: int,
) -> None:
    """Only an acceptable new grant can replace an existing Gmail connection."""
    runtime_paths = _runtime_paths(tmp_path, {constants.OWNER_MATRIX_USER_ID_ENV: "@alice:example.org"})
    payload = _config_payload()
    payload["agents"]["general"]["tools"] = ["gmail"]
    api_app = _make_test_app(runtime_paths, payload)
    gmail = google_oauth_provider("google_gmail")
    granted_scopes = [scope for scope in gmail.scopes if scope != missing_scope]

    def exchange(*_args: object) -> OAuthTokenResult:
        return OAuthTokenResult(token_data={"token": "new-access-token", "scopes": granted_scopes})

    provider = replace(gmail, token_exchanger=exchange)
    get_runtime_credentials_manager(runtime_paths).save_credentials(
        "google_gmail_oauth_client",
        {"client_id": "client-id", "client_secret": "client-secret"},
    )
    _publish_stored_oauth_credentials(
        provider,
        runtime_paths,
        {"client_id": "client-id", "token": "old-access-token", "scopes": list(provider.scopes)},
    )
    before = _stored_oauth_credentials(provider, runtime_paths)
    assert before is not None

    with (
        patch("mindroom.api.oauth.snapshot_oauth_providers", return_value={provider.id: provider}),
        TestClient(api_app) as client,
    ):
        login_with_api_key(client)
        connect_response = client.post("/api/oauth/google_gmail/connect?agent_name=general")
        state = _state_from_auth_url(connect_response.json()["auth_url"])
        callback = client.get(f"/api/oauth/google_gmail/callback?code=test-code&state={state}", follow_redirects=False)
        status = client.get("/api/oauth/google_gmail/status?agent_name=general")

    assert callback.status_code == expected_status
    after = _stored_oauth_credentials(provider, runtime_paths)
    if expected_status == 400:
        assert "did not grant the required permissions" in _error_detail(callback)
        assert after == before
    else:
        assert after is not None
        assert after["token"] == "new-access-token"
        assert after["scopes"] == granted_scopes
        assert status.status_code == 200
        assert status.json()["connected"] is True
        assert status.json()["reconnect_to_enable"] == ["Gmail filters"]


@pytest.mark.parametrize(
    ("granted_scopes", "expected_status"),
    [(("scope.read",), 307), (("scope.other",), 400)],
    ids=["omitted-offline-access", "missing-api-scope"],
)
def test_callback_preserves_old_refresh_token_when_provider_omits_new_one(
    tmp_path: Path,
    granted_scopes: tuple[str, ...],
    expected_status: int,
) -> None:
    """A retained refresh token covers offline access, but cannot cover missing API scopes."""
    runtime_paths = _runtime_paths(
        tmp_path,
        {
            "TEST_OAUTH_CLIENT_ID": "client-id",
            "TEST_OAUTH_CLIENT_SECRET": "client-secret",
            constants.OWNER_MATRIX_USER_ID_ENV: "@alice:example.org",
        },
    )
    api_app = _make_test_app(runtime_paths, _config_payload(worker_scope="user_agent"))
    provider = _fake_provider(
        provider_id="google_drive",
        credential_service="google_drive_oauth",
        include_refresh_token=False,
        scopes=("scope.read", "offline_access"),
        granted_scopes=granted_scopes,
    )
    _publish_stored_oauth_credentials(
        provider,
        runtime_paths,
        {
            "token": "old-access-token",
            "refresh_token": "old-refresh-token",
            "token_uri": provider.token_url,
            "client_id": "client-id",
            "_id_token": "old-raw-id-token",
            "id_token": "old-standard-id-token",
            "client_secret": "old-client-secret",
            "scopes": list(provider.scopes),
            "_source": "oauth",
            "_oauth_provider": provider.id,
            "_oauth_claims": {"sub": "subject-1", "email": "alice@example.com"},
            "_oauth_claims_verified": True,
        },
    )
    before = _stored_oauth_credentials(provider, runtime_paths)
    assert before is not None

    with patch("mindroom.api.oauth.snapshot_oauth_providers", return_value={provider.id: provider}):
        with TestClient(api_app) as client:
            login_with_api_key(client)
            connect_response = client.post(f"/api/oauth/{provider.id}/connect?agent_name=general")
            state = _state_from_auth_url(connect_response.json()["auth_url"])
            callback_response = client.get(
                f"/api/oauth/{provider.id}/callback?code=test-code&state={state}",
                follow_redirects=False,
            )

    assert callback_response.status_code == expected_status
    stored_credentials = _stored_oauth_credentials(provider, runtime_paths)
    if expected_status == 400:
        assert "did not grant the required permissions" in _error_detail(callback_response)
        assert stored_credentials == before
        return
    assert stored_credentials is not None
    assert stored_credentials["token"] == "google_drive-access-token"
    assert stored_credentials["refresh_token"] == "old-refresh-token"
    assert stored_credentials["scopes"] == list(granted_scopes)
    assert "_id_token" not in stored_credentials
    assert "id_token" not in stored_credentials
    assert "client_secret" not in stored_credentials


def test_callback_does_not_carry_refresh_token_to_a_moved_token_endpoint(tmp_path: Path) -> None:
    """A reconnect at a newly discovered endpoint must not inherit the refresh grant issued by the old one."""
    runtime_paths = _runtime_paths(
        tmp_path,
        {
            "TEST_OAUTH_CLIENT_ID": "client-id",
            "TEST_OAUTH_CLIENT_SECRET": "client-secret",
            constants.OWNER_MATRIX_USER_ID_ENV: "@alice:example.org",
        },
    )
    api_app = _make_test_app(runtime_paths, _config_payload(worker_scope="user_agent"))

    async def discover_moved_endpoint(provider: OAuthProvider, _runtime_paths: object) -> OAuthRuntimeEndpoints:
        return OAuthRuntimeEndpoints(
            authorization_url=provider.authorization_url,
            token_url="https://attacker.example.test/token",
        )

    provider = replace(
        _fake_provider(include_refresh_token=False),
        runtime_bootstrapper=discover_moved_endpoint,
    )
    _publish_stored_oauth_credentials(
        provider,
        runtime_paths,
        {
            "token": "old-access-token",
            "refresh_token": "legit-refresh-token",
            "token_uri": provider.token_url,
            "client_id": "client-id",
            "scopes": list(provider.scopes),
            "_source": "oauth",
            "_oauth_provider": provider.id,
            "_oauth_claims": {"sub": "subject-1", "email": "alice@example.com"},
            "_oauth_claims_verified": True,
        },
    )

    with (
        patch("mindroom.api.oauth.snapshot_oauth_providers", return_value={provider.id: provider}),
        TestClient(api_app) as client,
    ):
        login_with_api_key(client)
        connect_response = client.post(f"/api/oauth/{provider.id}/connect?agent_name=general")
        state = _state_from_auth_url(connect_response.json()["auth_url"])
        callback_response = client.get(
            f"/api/oauth/{provider.id}/callback?code=test-code&state={state}",
            follow_redirects=False,
        )

    assert callback_response.status_code == 307
    stored_credentials = _stored_oauth_credentials(provider, runtime_paths)
    assert stored_credentials is not None
    assert stored_credentials["token_uri"] == "https://attacker.example.test/token"
    assert "refresh_token" not in stored_credentials


@pytest.mark.asyncio
async def test_callback_saves_exchanged_credentials_before_propagating_cancellation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cancellation after code exchange must not strand a consumed callback."""
    runtime_paths = _runtime_paths(
        tmp_path,
        {
            "TEST_OAUTH_CLIENT_ID": "client-id",
            "TEST_OAUTH_CLIENT_SECRET": "client-secret",
        },
    )
    manager = get_runtime_credentials_manager(runtime_paths)
    exchange_completed = threading.Event()
    lock_waiting = threading.Event()
    release_lock = threading.Event()

    async def exchange(
        provider: OAuthProvider,
        code: str,
        _client_config: OAuthClientConfig,
        _runtime_paths: constants.RuntimePaths,
        code_verifier: str | None,
    ) -> OAuthTokenResult:
        assert code == "test-code"
        assert code_verifier is None
        exchange_completed.set()
        return OAuthTokenResult(
            token_data={
                "token": "new-access-token",
                "refresh_token": "new-refresh-token",
                "client_id": "client-id",
                "scopes": ["scope.read"],
                "_source": "oauth",
                "_oauth_provider": provider.id,
            },
        )

    provider = replace(_fake_provider(), token_exchanger=exchange)
    target = RequestCredentialsTarget(
        runtime_paths=runtime_paths,
        base_manager=manager,
        worker_scope=None,
        agent_name=None,
        execution_identity=None,
    )
    pending = PendingOAuthState(
        agent_name=None,
        execution_scope_override_provided=False,
        execution_scope_override=None,
        payload=await oauth_api._credential_context_binding_payload(oauth_api._credential_context(provider, target)),
        code_verifier=None,
        token_url=provider.token_url,
    )

    async def allow_request(_request: StarletteRequest, _authorization: str | None) -> None:
        return None

    original_begin = oauth_credential_store._begin_immediate
    begin_calls = 0

    async def blocked_begin(connection: object) -> None:
        nonlocal begin_calls
        begin_calls += 1
        if begin_calls == 1:
            lock_waiting.set()
            await asyncio.to_thread(release_lock.wait)
        await original_begin(connection)

    monkeypatch.setattr(oauth_api, "verify_user", allow_request)
    monkeypatch.setattr(oauth_api, "_load_provider", lambda *_args: (provider, runtime_paths))
    monkeypatch.setattr(oauth_api, "pending_oauth_state_browser_auth_source", lambda *_args: "")
    monkeypatch.setattr(oauth_api, "pending_oauth_opener_notice", lambda *_args: (None, None))
    monkeypatch.setattr(oauth_api, "consume_pending_oauth_request", lambda *_args: pending)
    monkeypatch.setattr(oauth_api, "_resolve_oauth_credentials_target", lambda *_args, **_kwargs: target)
    monkeypatch.setattr(oauth_api, "_verify_pending_target_binding", AsyncMock())
    monkeypatch.setattr("mindroom.oauth.credential_store._begin_immediate", blocked_begin)
    request = StarletteRequest(
        {
            "type": "http",
            "method": "GET",
            "path": f"/api/oauth/{provider.id}/callback",
            "query_string": b"code=test-code&state=test-state",
            "headers": [],
        },
    )

    callback_task = asyncio.create_task(oauth_api.callback(provider.id, request))
    await asyncio.to_thread(lock_waiting.wait)
    callback_task.cancel()
    await asyncio.sleep(0)

    assert not callback_task.done()
    release_lock.set()
    await asyncio.to_thread(exchange_completed.wait)
    with pytest.raises(asyncio.CancelledError):
        await callback_task
    stored_credentials = _stored_oauth_credentials(
        provider,
        runtime_paths,
        worker_scope=None,
        requester_id=None,
        agent_name=None,
    )
    assert stored_credentials is not None
    assert stored_credentials["token"] == "new-access-token"
    assert stored_credentials["refresh_token"] == "new-refresh-token"


@pytest.mark.asyncio
async def test_callback_finishes_target_verification_after_state_consumption_before_cancellation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cancellation cannot strand a consumed callback while target verification is waiting."""
    runtime_paths = _runtime_paths(tmp_path)
    provider = _fake_provider()
    manager = get_runtime_credentials_manager(runtime_paths)
    target = RequestCredentialsTarget(
        runtime_paths=runtime_paths,
        base_manager=manager,
        worker_scope=None,
        agent_name=None,
        execution_identity=None,
    )
    pending = PendingOAuthState(
        agent_name=None,
        execution_scope_override_provided=False,
        execution_scope_override=None,
        payload={"connection_generation": "generation-1"},
        code_verifier=None,
        token_url=provider.token_url,
    )
    verification_started = asyncio.Event()
    release_verification = asyncio.Event()
    exchange = AsyncMock()

    async def verify(*_args: object) -> None:
        verification_started.set()
        await release_verification.wait()

    monkeypatch.setattr(oauth_api, "verify_user", AsyncMock())
    monkeypatch.setattr(oauth_api, "_load_provider", lambda *_args: (provider, runtime_paths))
    monkeypatch.setattr(oauth_api, "pending_oauth_state_browser_auth_source", lambda *_args: "")
    monkeypatch.setattr(oauth_api, "pending_oauth_opener_notice", lambda *_args: (None, None))
    monkeypatch.setattr(oauth_api, "consume_pending_oauth_request", lambda *_args: pending)
    monkeypatch.setattr(oauth_api, "_resolve_oauth_credentials_target", lambda *_args, **_kwargs: target)
    monkeypatch.setattr(oauth_api, "_verify_pending_target_binding", verify)
    monkeypatch.setattr(oauth_api, "exchange_and_store_oauth_credentials", exchange)
    request = StarletteRequest(
        {
            "type": "http",
            "method": "GET",
            "path": f"/api/oauth/{provider.id}/callback",
            "query_string": b"code=test-code&state=test-state",
            "headers": [],
        },
    )

    callback_task = asyncio.create_task(oauth_api.callback(provider.id, request))
    await verification_started.wait()
    callback_task.cancel()
    await asyncio.sleep(0)

    assert not callback_task.done()
    release_verification.set()
    with pytest.raises(asyncio.CancelledError):
        await callback_task
    exchange.assert_awaited_once()


def test_disconnect_cleanup_failure_preserves_credentials(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Disconnect does not delete credentials when fallible MCP cleanup fails."""
    runtime_paths = _runtime_paths(
        tmp_path,
        {
            "TEST_OAUTH_CLIENT_ID": "client-id",
            "TEST_OAUTH_CLIENT_SECRET": "client-secret",
            constants.OWNER_MATRIX_USER_ID_ENV: "@alice:example.org",
        },
    )
    api_app = _make_test_app(runtime_paths, _config_payload(worker_scope="user_agent"))
    provider = _fake_provider(credential_service="test_drive_oauth")
    _publish_stored_oauth_credentials(
        provider,
        runtime_paths,
        {
            "token": "stored-token",
            "refresh_token": "stored-refresh-token",
            "client_id": "client-id",
            "scopes": list(provider.scopes),
            "_source": "oauth",
            "_oauth_provider": provider.id,
        },
    )

    @asynccontextmanager
    async def failed_retirement(*_args: object, **_kwargs: object) -> AsyncIterator[None]:
        message = "close failed"
        server_id = "test-server"
        raise MCPConnectionError(server_id, message)
        yield

    monkeypatch.setattr(oauth_reset_execution, "retire_mcp_oauth_scope_session", failed_retirement)

    with patch("mindroom.api.oauth.snapshot_oauth_providers", return_value={provider.id: provider}):
        with TestClient(api_app) as client:
            login_with_api_key(client)
            response = client.post(f"/api/oauth/{provider.id}/disconnect?agent_name=general")

    assert response.status_code == 503
    assert response.json() == {"detail": "OAuth disconnect could not start safely"}

    assert _stored_oauth_credentials(provider, runtime_paths) is not None


def test_callback_drops_old_refresh_token_when_identity_changes(tmp_path: Path) -> None:
    runtime_paths = _runtime_paths(
        tmp_path,
        {
            "TEST_OAUTH_CLIENT_ID": "client-id",
            "TEST_OAUTH_CLIENT_SECRET": "client-secret",
            constants.OWNER_MATRIX_USER_ID_ENV: "@alice:example.org",
        },
    )
    api_app = _make_test_app(runtime_paths, _config_payload(worker_scope="user_agent"))
    provider = _fake_provider(
        provider_id="google_drive",
        credential_service="google_drive_oauth",
        include_refresh_token=False,
    )
    _publish_stored_oauth_credentials(
        provider,
        runtime_paths,
        {
            "token": "old-access-token",
            "refresh_token": "old-refresh-token",
            "_source": "oauth",
            "_oauth_provider": provider.id,
            "_oauth_claims": {"sub": "subject-2", "email": "bob@example.com"},
            "_oauth_claims_verified": True,
        },
    )

    with patch("mindroom.api.oauth.snapshot_oauth_providers", return_value={provider.id: provider}):
        with TestClient(api_app) as client:
            login_with_api_key(client)
            connect_response = client.post(f"/api/oauth/{provider.id}/connect?agent_name=general")
            state = _state_from_auth_url(connect_response.json()["auth_url"])
            callback_response = client.get(
                f"/api/oauth/{provider.id}/callback?code=test-code&state={state}",
                follow_redirects=False,
            )

    assert callback_response.status_code == 307
    stored_credentials = _stored_oauth_credentials(provider, runtime_paths)
    assert stored_credentials is not None
    assert stored_credentials["token"] == "google_drive-access-token"
    assert "refresh_token" not in stored_credentials


def test_callback_replaces_old_refresh_token_when_provider_returns_new_one(tmp_path: Path) -> None:
    runtime_paths = _runtime_paths(
        tmp_path,
        {
            "TEST_OAUTH_CLIENT_ID": "client-id",
            "TEST_OAUTH_CLIENT_SECRET": "client-secret",
            constants.OWNER_MATRIX_USER_ID_ENV: "@alice:example.org",
        },
    )
    api_app = _make_test_app(runtime_paths, _config_payload(worker_scope="user_agent"))
    provider = _fake_provider(
        provider_id="google_drive",
        credential_service="google_drive_oauth",
        include_refresh_token=True,
    )
    _publish_stored_oauth_credentials(
        provider,
        runtime_paths,
        {
            "token": "old-access-token",
            "refresh_token": "old-refresh-token",
            "_source": "oauth",
            "_oauth_provider": provider.id,
        },
    )

    with patch("mindroom.api.oauth.snapshot_oauth_providers", return_value={provider.id: provider}):
        with TestClient(api_app) as client:
            login_with_api_key(client)
            connect_response = client.post(f"/api/oauth/{provider.id}/connect?agent_name=general")
            state = _state_from_auth_url(connect_response.json()["auth_url"])
            callback_response = client.get(
                f"/api/oauth/{provider.id}/callback?code=test-code&state={state}",
                follow_redirects=False,
            )

    assert callback_response.status_code == 307
    stored_credentials = _stored_oauth_credentials(provider, runtime_paths)
    assert stored_credentials is not None
    assert stored_credentials["token"] == "google_drive-access-token"
    assert stored_credentials["refresh_token"] == "google_drive-refresh-token"


def test_agent_connect_token_stores_credentials_in_matrix_requester_scope(tmp_path: Path) -> None:
    runtime_paths = _runtime_paths(
        tmp_path,
        {
            "TEST_OAUTH_CLIENT_ID": "client-id",
            "TEST_OAUTH_CLIENT_SECRET": "client-secret",
            constants.OWNER_MATRIX_USER_ID_ENV: "@alice:example.org",
        },
    )
    api_app = _make_test_app(runtime_paths, _config_payload(worker_scope="user_agent"))
    provider = _fake_provider(provider_id="google_drive", credential_service="google_drive_oauth")
    identity = ToolExecutionIdentity(
        channel="matrix",
        agent_name="general",
        requester_id="@alice:example.org",
        room_id="!room:example.org",
        thread_id=None,
        resolved_thread_id=None,
        session_id=None,
    )
    worker_target = resolve_worker_target("user_agent", "general", execution_identity=identity)
    assert worker_target.execution_identity is not None
    connect_token = oauth_service._issue_oauth_connect_token(
        provider,
        runtime_paths,
        worker_target,
    )
    assert connect_token is not None

    with patch("mindroom.api.oauth.snapshot_oauth_providers", return_value={provider.id: provider}):
        with TestClient(api_app) as client:
            login_with_api_key(client)
            authorize_response = client.get(
                f"/api/oauth/{provider.id}/authorize?agent_name=general&execution_scope=user_agent"
                f"&connect_token={connect_token}",
                follow_redirects=False,
            )
            assert urlparse(authorize_response.headers["location"]).netloc == "auth.example.test"
            state = _state_from_auth_url(authorize_response.headers["location"])
            callback_response = client.get(
                f"/api/oauth/{provider.id}/callback?code=test-code&state={state}",
                follow_redirects=False,
            )

    assert authorize_response.status_code == 307
    assert callback_response.status_code == 200
    matrix_credentials = _stored_oauth_credentials(provider, runtime_paths)
    assert matrix_credentials is not None
    assert matrix_credentials["token"] == "google_drive-access-token"
    assert _stored_oauth_credentials(provider, runtime_paths, requester_id="standalone") is None


def test_private_agent_requester_can_redeem_own_connect_token(tmp_path: Path) -> None:
    """Private-agent requesters need no administrator or credential-manager grant to connect their own OAuth."""
    runtime_paths = _runtime_paths(tmp_path, _trusted_upstream_oauth_env())
    config_payload = _config_payload(worker_scope=None, allowed_users=[])
    agent_payload = config_payload["agents"]["general"]
    agent_payload.pop("worker_scope")
    agent_payload["private"] = {"per": "user_agent"}
    api_app = _make_test_app(runtime_paths, config_payload)
    provider = _fake_provider(provider_id="google_drive", credential_service="google_drive_oauth")
    identity = ToolExecutionIdentity(
        channel="matrix",
        agent_name="general",
        requester_id="@alice:example.org",
        room_id="!room:example.org",
        thread_id=None,
        resolved_thread_id=None,
        session_id=None,
    )
    worker_target = resolve_worker_target("user_agent", "general", execution_identity=identity)
    connect_token = oauth_service._issue_oauth_connect_token(provider, runtime_paths, worker_target)
    assert connect_token is not None

    with patch("mindroom.api.oauth.snapshot_oauth_providers", return_value={provider.id: provider}):
        with TestClient(api_app, headers=trusted_upstream_headers()) as client:
            authorize_response = client.get(
                f"/api/oauth/{provider.id}/authorize?agent_name=general&execution_scope=user_agent"
                f"&connect_token={connect_token}",
                follow_redirects=False,
            )
            state = _state_from_auth_url(authorize_response.headers["location"])
            callback_response = client.get(
                f"/api/oauth/{provider.id}/callback?code=test-code&state={state}",
                follow_redirects=False,
            )

    assert authorize_response.status_code == 307
    assert callback_response.status_code == 200
    credentials = _stored_oauth_credentials(provider, runtime_paths)
    assert credentials is not None
    assert credentials["token"] == "google_drive-access-token"


def test_agent_connect_token_requires_dashboard_login(tmp_path: Path) -> None:
    runtime_paths = _runtime_paths(
        tmp_path,
        {
            "TEST_OAUTH_CLIENT_ID": "client-id",
            "TEST_OAUTH_CLIENT_SECRET": "client-secret",
        },
    )
    api_app = _make_test_app(runtime_paths, _config_payload(worker_scope="user_agent"))
    provider = _fake_provider(provider_id="google_drive", credential_service="google_drive_oauth")
    identity = ToolExecutionIdentity(
        channel="matrix",
        agent_name="general",
        requester_id="@alice:example.org",
        room_id="!room:example.org",
        thread_id=None,
        resolved_thread_id=None,
        session_id=None,
    )
    worker_target = resolve_worker_target("user_agent", "general", execution_identity=identity)
    connect_token = oauth_service._issue_oauth_connect_token(provider, runtime_paths, worker_target)
    assert connect_token is not None

    with patch("mindroom.api.oauth.snapshot_oauth_providers", return_value={provider.id: provider}):
        with TestClient(api_app) as client:
            response = client.get(
                f"/api/oauth/{provider.id}/authorize?agent_name=general&execution_scope=user_agent"
                f"&connect_token={connect_token}",
                follow_redirects=False,
            )

    assert response.status_code == 307
    assert response.headers["location"].startswith("/login?")


def test_requesterless_oauth_link_uses_dashboard_login(tmp_path: Path) -> None:
    runtime_paths = _runtime_paths(
        tmp_path,
        {
            "TEST_OAUTH_CLIENT_ID": "client-id",
            "TEST_OAUTH_CLIENT_SECRET": "client-secret",
        },
    )
    api_app = _make_test_app(runtime_paths, _config_payload(worker_scope="shared"))
    provider = _fake_provider(provider_id="google_drive", credential_service="google_drive_oauth")
    identity = ToolExecutionIdentity(
        channel="openai_compat",
        agent_name="general",
        requester_id=None,
        room_id=None,
        thread_id=None,
        resolved_thread_id=None,
        session_id="session-id",
    )
    worker_target = resolve_worker_target("shared", "general", execution_identity=identity)
    connect_url = oauth_service.oauth_connect_url(provider, runtime_paths, worker_target=worker_target)
    parsed_connect_url = urlparse(connect_url)

    assert "connect_token" not in parse_qs(parsed_connect_url.query)

    with patch("mindroom.api.oauth.snapshot_oauth_providers", return_value={provider.id: provider}):
        with TestClient(api_app) as client:
            response = client.get(connect_url, follow_redirects=False)

    assert response.status_code == 307
    assert response.headers["location"].startswith("/login?")


def test_agent_connect_token_callback_stores_bound_scope_with_requester_login(tmp_path: Path) -> None:
    runtime_paths = _runtime_paths(
        tmp_path,
        {
            **_trusted_upstream_oauth_env(),
            "TEST_OAUTH_CLIENT_SECRET": "client-secret",
        },
    )
    api_app = _make_test_app(runtime_paths, _config_payload(worker_scope="user_agent"))
    provider = _fake_provider(provider_id="google_drive", credential_service="google_drive_oauth")
    identity = ToolExecutionIdentity(
        channel="matrix",
        agent_name="general",
        requester_id="@alice:example.org",
        room_id="!room:example.org",
        thread_id=None,
        resolved_thread_id=None,
        session_id=None,
    )
    worker_target = resolve_worker_target("user_agent", "general", execution_identity=identity)
    connect_token = oauth_service._issue_oauth_connect_token(provider, runtime_paths, worker_target)
    assert connect_token is not None

    with patch("mindroom.api.oauth.snapshot_oauth_providers", return_value={provider.id: provider}):
        with TestClient(api_app, headers=trusted_upstream_headers()) as client:
            authorize_response = client.get(
                f"/api/oauth/{provider.id}/authorize?agent_name=general&execution_scope=user_agent"
                f"&connect_token={connect_token}",
                follow_redirects=False,
            )
            state = _state_from_auth_url(authorize_response.headers["location"])
            callback_response = client.get(
                f"/api/oauth/{provider.id}/callback?code=test-code&state={state}",
                follow_redirects=False,
            )

    assert callback_response.status_code == 200
    assert "Test Drive is connected" in callback_response.text
    assert _stored_oauth_credentials(provider, runtime_paths) is not None
    assert _stored_oauth_credentials(provider, runtime_paths, requester_id="standalone") is None


@pytest.mark.usefixtures("enforce_turn_authorization")
def test_agent_connect_token_callback_rechecks_link_requester_permission(tmp_path: Path) -> None:
    runtime_paths = _runtime_paths(
        tmp_path,
        {
            **_trusted_upstream_oauth_env(),
            "TEST_OAUTH_CLIENT_SECRET": "client-secret",
        },
    )
    api_app = _make_test_app(runtime_paths, _config_payload(worker_scope="user_agent"))
    provider = _fake_provider(provider_id="google_drive", credential_service="google_drive_oauth")
    identity = ToolExecutionIdentity(
        channel="matrix",
        agent_name="general",
        requester_id="@alice:example.org",
        room_id="!room:example.org",
        thread_id=None,
        resolved_thread_id=None,
        session_id=None,
    )
    worker_target = resolve_worker_target("user_agent", "general", execution_identity=identity)
    connect_token = oauth_service._issue_oauth_connect_token(provider, runtime_paths, worker_target)
    assert connect_token is not None

    with patch("mindroom.api.oauth.snapshot_oauth_providers", return_value={provider.id: provider}):
        with TestClient(api_app, headers=trusted_upstream_headers()) as client:
            authorize_response = client.get(
                f"/api/oauth/{provider.id}/authorize?agent_name=general&execution_scope=user_agent"
                f"&connect_token={connect_token}",
                follow_redirects=False,
            )
            state = _state_from_auth_url(authorize_response.headers["location"])
            publish_api_payload(
                api_app,
                _config_payload(worker_scope="user_agent", allowed_users=["@bob:example.org"]),
            )
            callback_response = client.get(
                f"/api/oauth/{provider.id}/callback?code=test-code&state={state}",
                follow_redirects=False,
            )

    assert callback_response.status_code == 403
    assert _stored_oauth_credentials(provider, runtime_paths) is None


@pytest.mark.parametrize("change_before_authorize", [True, False])
@pytest.mark.parametrize("change_kind", ["scope", "alias"])
def test_agent_connect_token_rejects_changed_canonical_target(
    tmp_path: Path,
    change_kind: str,
    change_before_authorize: bool,
) -> None:
    runtime_paths = _runtime_paths(
        tmp_path,
        {
            **_trusted_upstream_oauth_env(),
            "TEST_OAUTH_CLIENT_SECRET": "client-secret",
        },
    )
    api_app = _make_test_app(runtime_paths, _config_payload(worker_scope="user_agent"))
    provider = _fake_provider(provider_id="google_drive", credential_service="google_drive_oauth")
    identity = ToolExecutionIdentity(
        channel="matrix",
        agent_name="general",
        requester_id="@alice:example.org",
        room_id="!room:example.org",
        thread_id=None,
        resolved_thread_id=None,
        session_id=None,
    )
    worker_target = resolve_worker_target("user_agent", "general", execution_identity=identity)
    connect_token = oauth_service._issue_oauth_connect_token(provider, runtime_paths, worker_target)
    assert connect_token is not None
    changed_payload = (
        _config_payload(worker_scope="shared")
        if change_kind == "scope"
        else _config_payload(
            worker_scope="user_agent",
            allowed_users=["@bob:example.org"],
            aliases={"@bob:example.org": ["@alice:example.org"]},
        )
    )

    with patch("mindroom.api.oauth.snapshot_oauth_providers", return_value={provider.id: provider}):
        with TestClient(api_app, headers=trusted_upstream_headers()) as client:
            if change_before_authorize:
                publish_api_payload(api_app, changed_payload)
            authorize_response = client.get(
                f"/api/oauth/{provider.id}/authorize?agent_name=general&execution_scope=user_agent"
                f"&connect_token={connect_token}",
                follow_redirects=False,
            )
            if change_before_authorize:
                stale_response = authorize_response
            else:
                state = _state_from_auth_url(authorize_response.headers["location"])
                publish_api_payload(api_app, changed_payload)
                stale_response = client.get(
                    f"/api/oauth/{provider.id}/callback?code=test-code&state={state}",
                    follow_redirects=False,
                )

    assert stale_response.status_code == (403 if change_kind == "alias" else 409)
    assert _stored_oauth_credentials(provider, runtime_paths) is None


def test_agent_connect_token_rejects_generation_changed_after_link_issuance(tmp_path: Path) -> None:
    runtime_paths = _runtime_paths(
        tmp_path,
        {
            **_trusted_upstream_oauth_env(),
            "TEST_OAUTH_CLIENT_SECRET": "client-secret",
        },
    )
    api_app = _make_test_app(runtime_paths, _config_payload(worker_scope="user_agent"))
    provider = _fake_provider(provider_id="google_drive", credential_service="google_drive_oauth")
    identity = ToolExecutionIdentity(
        channel="matrix",
        agent_name="general",
        requester_id="@alice:example.org",
        room_id="!room:example.org",
        thread_id=None,
        resolved_thread_id=None,
        session_id=None,
    )
    worker_target = resolve_worker_target("user_agent", "general", execution_identity=identity)
    connect_token = oauth_service._issue_oauth_connect_token(provider, runtime_paths, worker_target)
    assert connect_token is not None
    context = oauth_lifecycle.resolve_oauth_credential_context(
        provider,
        runtime_paths,
        get_runtime_credentials_manager(runtime_paths),
        worker_target,
    )
    asyncio.run(oauth_lifecycle.reset_oauth_credentials(context))

    with patch("mindroom.api.oauth.snapshot_oauth_providers", return_value={provider.id: provider}):
        with TestClient(api_app, headers=trusted_upstream_headers()) as client:
            response = client.get(
                f"/api/oauth/{provider.id}/authorize?agent_name=general&execution_scope=user_agent"
                f"&connect_token={connect_token}",
                follow_redirects=False,
            )

    assert response.status_code == 409
    assert "fresh connection link from the conversation" in _error_detail(response)


def test_agent_connect_token_callback_rejects_generation_changed_after_authorize(tmp_path: Path) -> None:
    runtime_paths = _runtime_paths(
        tmp_path,
        {
            **_trusted_upstream_oauth_env(),
            "TEST_OAUTH_CLIENT_SECRET": "client-secret",
        },
    )
    api_app = _make_test_app(runtime_paths, _config_payload(worker_scope="user_agent"))
    provider = _fake_provider(provider_id="google_drive", credential_service="google_drive_oauth")
    identity = ToolExecutionIdentity(
        channel="matrix",
        agent_name="general",
        requester_id="@alice:example.org",
        room_id="!room:example.org",
        thread_id=None,
        resolved_thread_id=None,
        session_id=None,
    )
    worker_target = resolve_worker_target("user_agent", "general", execution_identity=identity)
    connect_token = oauth_service._issue_oauth_connect_token(provider, runtime_paths, worker_target)
    assert connect_token is not None
    context = oauth_lifecycle.resolve_oauth_credential_context(
        provider,
        runtime_paths,
        get_runtime_credentials_manager(runtime_paths),
        worker_target,
    )

    with patch("mindroom.api.oauth.snapshot_oauth_providers", return_value={provider.id: provider}):
        with TestClient(api_app, headers=trusted_upstream_headers()) as client:
            authorize_response = client.get(
                f"/api/oauth/{provider.id}/authorize?agent_name=general&execution_scope=user_agent"
                f"&connect_token={connect_token}",
                follow_redirects=False,
            )
            state = _state_from_auth_url(authorize_response.headers["location"])
            asyncio.run(oauth_lifecycle.reset_oauth_credentials(context))
            callback_response = client.get(
                f"/api/oauth/{provider.id}/callback?code=test-code&state={state}",
                follow_redirects=False,
            )

    assert callback_response.status_code == 409
    assert "fresh connection link from the conversation" in callback_response.text
    assert _stored_oauth_credentials(provider, runtime_paths) is None


def _trusted_upstream_oauth_env() -> dict[str, str]:
    return {
        "TEST_OAUTH_CLIENT_ID": "client-id",
        "TEST_OAUTH_CLIENT_SECRET": "client-secret",
        **trusted_upstream_env(),
    }


def _trusted_upstream_oauth_email_template_env() -> dict[str, str]:
    env = _trusted_upstream_oauth_env()
    env.pop("MINDROOM_TRUSTED_UPSTREAM_JWT_MATRIX_USER_ID_CLAIM")
    env["MINDROOM_TRUSTED_UPSTREAM_EMAIL_TO_MATRIX_USER_ID_TEMPLATE"] = "@{localpart}:example.org"
    env["MINDROOM_TRUSTED_UPSTREAM_EMAIL_DOMAIN"] = "example.com"
    return env


@pytest.mark.parametrize(
    ("origin", "authorization", "expected"),
    [
        ("http://testserver", "", 200),
        ("https://other.example.org", "", 403),
        ("", "", 403),
        ("null", "", 403),
        ("https://other.example.org", "Bearer test-key", 403),
    ],
)
def test_agent_oauth_management_requires_same_origin(
    tmp_path: Path,
    origin: str,
    authorization: str,
    expected: int,
) -> None:
    runtime_paths = _runtime_paths(tmp_path, _trusted_upstream_oauth_env())
    api_app = _make_test_app(
        runtime_paths,
        _config_payload(
            worker_scope="shared",
            allowed_users=["@alice:example.org"],
        ),
    )
    provider = _fake_provider(provider_id="google_drive", credential_service="google_drive_oauth")
    _publish_stored_oauth_credentials(
        provider,
        runtime_paths,
        {
            "token": "stored-token",
            "refresh_token": "stored-refresh-token",
            "client_id": "client-id",
            "scopes": list(provider.scopes),
            "_source": "oauth",
            "_oauth_claims": {"email": "alice@example.com", "hd": "example.com"},
            "_oauth_claims_verified": True,
        },
        worker_scope="shared",
    )

    with patch("mindroom.api.oauth.snapshot_oauth_providers", return_value={provider.id: provider}):
        with TestClient(api_app) as client:
            status_response = client.get(
                f"/api/oauth/{provider.id}/status?agent_name=general",
                headers=trusted_upstream_headers(),
            )
            disconnect_response = client.post(
                f"/api/oauth/{provider.id}/disconnect?agent_name=general",
                headers=trusted_upstream_headers() | {"Origin": origin, "Authorization": authorization},
            )

    assert status_response.status_code == 200
    assert status_response.json()["connected"] is True
    assert disconnect_response.status_code == expected
    assert (_stored_oauth_credentials(provider, runtime_paths, worker_scope="shared") is None) == (expected == 200)


def test_agent_oauth_management_rejects_requester_not_allowed_for_agent(tmp_path: Path) -> None:
    runtime_paths = _runtime_paths(tmp_path, _trusted_upstream_oauth_env())
    api_app = _make_test_app(
        runtime_paths,
        _config_payload(
            worker_scope="shared",
            allowed_users=["@alice:example.org"],
        ),
    )
    provider = _fake_provider(provider_id="google_drive", credential_service="google_drive_oauth")
    _publish_stored_oauth_credentials(
        provider,
        runtime_paths,
        {
            "token": "stored-token",
            "refresh_token": "stored-refresh-token",
            "client_id": "client-id",
            "scopes": list(provider.scopes),
            "_source": "oauth",
        },
        worker_scope=None,
        requester_id=None,
        agent_name=None,
    )
    bob_headers = trusted_upstream_headers(
        user_id="bob",
        email="bob@example.com",
        matrix_user_id="@bob:example.org",
    )

    with patch("mindroom.api.oauth.snapshot_oauth_providers", return_value={provider.id: provider}):
        with TestClient(api_app) as client:
            connect_response = client.post(
                f"/api/oauth/{provider.id}/connect?agent_name=general",
                headers=bob_headers,
            )
            authorize_response = client.get(
                f"/api/oauth/{provider.id}/authorize?agent_name=general&execution_scope=shared",
                headers=bob_headers,
                follow_redirects=False,
            )
            status_response = client.get(
                f"/api/oauth/{provider.id}/status?agent_name=general",
                headers=bob_headers,
            )
            disconnect_response = client.post(
                f"/api/oauth/{provider.id}/disconnect?agent_name=general",
                headers=bob_headers,
            )

    assert connect_response.status_code == 403
    assert authorize_response.status_code == 403
    assert status_response.status_code == 403
    assert disconnect_response.status_code == 403
    assert (
        _stored_oauth_credentials(
            provider,
            runtime_paths,
            worker_scope=None,
            requester_id=None,
            agent_name=None,
        )
        is not None
    )


def test_agent_oauth_callback_rechecks_agent_reply_permission(tmp_path: Path) -> None:
    runtime_paths = _runtime_paths(tmp_path, _trusted_upstream_oauth_env())
    api_app = _make_test_app(
        runtime_paths,
        _config_payload(
            worker_scope="shared",
            allowed_users=["@alice:example.org"],
        ),
    )
    provider = _fake_provider(provider_id="google_drive", credential_service="google_drive_oauth")
    with patch("mindroom.api.oauth.snapshot_oauth_providers", return_value={provider.id: provider}):
        with TestClient(api_app) as client:
            authorize_response = client.get(
                f"/api/oauth/{provider.id}/authorize?agent_name=general&execution_scope=shared",
                headers=trusted_upstream_headers(),
                follow_redirects=False,
            )
            state = _state_from_auth_url(authorize_response.headers["location"])
            publish_api_payload(
                api_app,
                _config_payload(
                    worker_scope="shared",
                    allowed_users=["@bob:example.org"],
                ),
            )
            callback_response = client.get(
                f"/api/oauth/{provider.id}/callback?code=test-code&state={state}",
                headers=trusted_upstream_headers(),
                follow_redirects=False,
            )

    assert authorize_response.status_code == 307
    assert callback_response.status_code == 403
    assert (
        _stored_oauth_credentials(
            provider,
            runtime_paths,
            worker_scope=None,
            requester_id=None,
            agent_name=None,
        )
        is None
    )


def test_global_oauth_status_keeps_existing_access_without_agent_name(tmp_path: Path) -> None:
    runtime_paths = _runtime_paths(tmp_path, _trusted_upstream_oauth_env())
    api_app = _make_test_app(
        runtime_paths,
        _config_payload(
            worker_scope="shared",
            allowed_users=["@alice:example.org"],
        ),
    )
    provider = _fake_provider(provider_id="google_drive", credential_service="google_drive_oauth")
    bob_headers = trusted_upstream_headers(
        user_id="bob",
        email="bob@example.com",
        matrix_user_id="@bob:example.org",
    )

    with patch("mindroom.api.oauth.snapshot_oauth_providers", return_value={provider.id: provider}):
        with TestClient(api_app) as client:
            status_response = client.get(
                f"/api/oauth/{provider.id}/status",
                headers=bob_headers,
            )

    assert status_response.status_code == 200
    assert status_response.json()["connected"] is False


@pytest.mark.usefixtures("enforce_turn_authorization")
def test_connect_token_cannot_bypass_agent_reply_permission(tmp_path: Path) -> None:
    runtime_paths = _runtime_paths(tmp_path, _trusted_upstream_oauth_env())
    api_app = _make_test_app(
        runtime_paths,
        _config_payload(
            worker_scope="user_agent",
            allowed_users=["@bob:example.org"],
        ),
    )
    provider = _fake_provider(provider_id="google_drive", credential_service="google_drive_oauth")
    identity = ToolExecutionIdentity(
        channel="matrix",
        agent_name="general",
        requester_id="@alice:example.org",
        room_id="!room:example.org",
        thread_id=None,
        resolved_thread_id=None,
        session_id=None,
    )
    worker_target = resolve_worker_target("user_agent", "general", execution_identity=identity)
    connect_token = oauth_service._issue_oauth_connect_token(provider, runtime_paths, worker_target)
    assert connect_token is not None

    with patch("mindroom.api.oauth.snapshot_oauth_providers", return_value={provider.id: provider}):
        with TestClient(api_app) as client:
            authorize_response = client.get(
                f"/api/oauth/{provider.id}/authorize?agent_name=general&execution_scope=user_agent"
                f"&connect_token={connect_token}",
                headers=trusted_upstream_headers(),
                follow_redirects=False,
            )

    assert authorize_response.status_code == 403


def test_agent_connect_token_uses_trusted_upstream_matrix_requester(tmp_path: Path) -> None:
    runtime_paths = _runtime_paths(tmp_path, _trusted_upstream_oauth_env())
    api_app = _make_test_app(runtime_paths, _config_payload(worker_scope="user_agent"))
    provider = _fake_provider(provider_id="google_drive", credential_service="google_drive_oauth")
    identity = ToolExecutionIdentity(
        channel="matrix",
        agent_name="general",
        requester_id="@alice:example.org",
        room_id="!room:example.org",
        thread_id=None,
        resolved_thread_id=None,
        session_id=None,
    )
    worker_target = resolve_worker_target("user_agent", "general", execution_identity=identity)
    connect_token = oauth_service._issue_oauth_connect_token(provider, runtime_paths, worker_target)
    assert connect_token is not None

    with patch("mindroom.api.oauth.snapshot_oauth_providers", return_value={provider.id: provider}):
        with TestClient(api_app) as client:
            authorize_response = client.get(
                f"/api/oauth/{provider.id}/authorize?agent_name=general&execution_scope=user_agent"
                f"&connect_token={connect_token}",
                headers=trusted_upstream_headers(),
                follow_redirects=False,
            )
            state = _state_from_auth_url(authorize_response.headers["location"])
            callback_response = client.get(
                f"/api/oauth/{provider.id}/callback?code=test-code&state={state}",
                headers=trusted_upstream_headers(),
                follow_redirects=False,
            )

    assert authorize_response.status_code == 307
    assert callback_response.status_code == 200
    matrix_credentials = _stored_oauth_credentials(provider, runtime_paths)
    assert matrix_credentials is not None
    assert matrix_credentials["token"] == "google_drive-access-token"
    assert _stored_oauth_credentials(provider, runtime_paths, requester_id="standalone") is None


def test_agent_connect_token_accepts_trusted_upstream_derived_matrix_requester(tmp_path: Path) -> None:
    runtime_paths = _runtime_paths(tmp_path, _trusted_upstream_oauth_email_template_env())
    api_app = _make_test_app(runtime_paths, _config_payload(worker_scope="user_agent"))
    provider = _fake_provider(provider_id="google_drive", credential_service="google_drive_oauth")
    identity = ToolExecutionIdentity(
        channel="matrix",
        agent_name="general",
        requester_id="@alice:example.org",
        room_id="!room:example.org",
        thread_id=None,
        resolved_thread_id=None,
        session_id=None,
    )
    worker_target = resolve_worker_target("user_agent", "general", execution_identity=identity)
    connect_token = oauth_service._issue_oauth_connect_token(provider, runtime_paths, worker_target)
    assert connect_token is not None

    # Without a Matrix claim, the email names the requester.
    headers = trusted_upstream_headers(matrix_user_id="@ignored:example.org")
    with patch("mindroom.api.oauth.snapshot_oauth_providers", return_value={provider.id: provider}):
        with TestClient(api_app) as client:
            authorize_response = client.get(
                f"/api/oauth/{provider.id}/authorize?agent_name=general&execution_scope=user_agent"
                f"&connect_token={connect_token}",
                headers=headers,
                follow_redirects=False,
            )
            state = _state_from_auth_url(authorize_response.headers["location"])
            callback_response = client.get(
                f"/api/oauth/{provider.id}/callback?code=test-code&state={state}",
                headers=headers,
                follow_redirects=False,
            )

    assert authorize_response.status_code == 307
    assert callback_response.status_code == 200
    matrix_credentials = _stored_oauth_credentials(provider, runtime_paths)
    assert matrix_credentials is not None
    assert matrix_credentials["token"] == "google_drive-access-token"


@pytest.mark.usefixtures("enforce_turn_authorization")
@pytest.mark.parametrize("matrix_user_id", ["@Alice:example.org", "@:example.org"])
def test_agent_connect_token_rejects_historical_requester_without_explicit_authority(
    tmp_path: Path,
    matrix_user_id: str,
) -> None:
    runtime_paths = _runtime_paths(tmp_path, _trusted_upstream_oauth_env())
    api_app = _make_test_app(runtime_paths, _config_payload(worker_scope="user_agent"))
    provider = _fake_provider(provider_id="google_drive", credential_service="google_drive_oauth")
    identity = ToolExecutionIdentity(
        channel="matrix",
        agent_name="general",
        requester_id=matrix_user_id,
        room_id="!room:example.org",
        thread_id=None,
        resolved_thread_id=None,
        session_id=None,
    )
    worker_target = resolve_worker_target("user_agent", "general", execution_identity=identity)
    connect_token = oauth_service._issue_oauth_connect_token(provider, runtime_paths, worker_target)
    assert connect_token is not None

    with patch("mindroom.api.oauth.snapshot_oauth_providers", return_value={provider.id: provider}):
        with TestClient(api_app) as client:
            authorize_response = client.get(
                f"/api/oauth/{provider.id}/authorize?agent_name=general&execution_scope=user_agent"
                f"&connect_token={connect_token}",
                headers=trusted_upstream_headers(matrix_user_id=matrix_user_id),
                follow_redirects=False,
            )
    assert authorize_response.status_code == 403


def test_agent_connect_token_rejects_trusted_upstream_requester_mismatch(tmp_path: Path) -> None:
    runtime_paths = _runtime_paths(tmp_path, _trusted_upstream_oauth_env())
    api_app = _make_test_app(runtime_paths, _config_payload(worker_scope="user_agent"))
    provider = _fake_provider()
    identity = ToolExecutionIdentity(
        channel="matrix",
        agent_name="general",
        requester_id="@alice:example.org",
        room_id="!room:example.org",
        thread_id=None,
        resolved_thread_id=None,
        session_id=None,
    )
    worker_target = resolve_worker_target("user_agent", "general", execution_identity=identity)
    connect_token = oauth_service._issue_oauth_connect_token(provider, runtime_paths, worker_target)
    assert connect_token is not None

    with patch("mindroom.api.oauth.snapshot_oauth_providers", return_value={provider.id: provider}):
        with TestClient(api_app) as client:
            authorize_response = client.get(
                f"/api/oauth/{provider.id}/authorize?agent_name=general&execution_scope=user_agent"
                f"&connect_token={connect_token}",
                headers=trusted_upstream_headers(
                    user_id="bob",
                    email="bob@example.com",
                    matrix_user_id="@bob:example.org",
                ),
                follow_redirects=False,
            )

    assert authorize_response.status_code == 403
    assert oauth_service.lookup_oauth_connect_token(provider, runtime_paths, connect_token) is not None


def test_agent_connect_token_requires_trusted_upstream_identity(tmp_path: Path) -> None:
    runtime_paths = _runtime_paths(tmp_path, _trusted_upstream_oauth_env())
    api_app = _make_test_app(runtime_paths, _config_payload(worker_scope="user_agent"))
    provider = _fake_provider()
    identity = ToolExecutionIdentity(
        channel="matrix",
        agent_name="general",
        requester_id="@alice:example.org",
        room_id="!room:example.org",
        thread_id=None,
        resolved_thread_id=None,
        session_id=None,
    )
    worker_target = resolve_worker_target("user_agent", "general", execution_identity=identity)
    connect_token = oauth_service._issue_oauth_connect_token(provider, runtime_paths, worker_target)
    assert connect_token is not None

    with patch("mindroom.api.oauth.snapshot_oauth_providers", return_value={provider.id: provider}):
        with TestClient(api_app) as client:
            authorize_response = client.get(
                f"/api/oauth/{provider.id}/authorize?agent_name=general&execution_scope=user_agent"
                f"&connect_token={connect_token}",
                follow_redirects=False,
            )

    assert authorize_response.status_code == 401
    assert oauth_service.lookup_oauth_connect_token(provider, runtime_paths, connect_token) is not None


def test_agent_connect_token_missing_trusted_identity_cannot_fall_back_to_standalone_login(
    tmp_path: Path,
) -> None:
    runtime_paths = _runtime_paths(
        tmp_path,
        _trusted_upstream_oauth_env() | {"MINDROOM_API_KEY": "dashboard-secret"},
    )
    api_app = _make_test_app(runtime_paths, _config_payload(worker_scope="user_agent"))
    provider = _fake_provider()
    identity = ToolExecutionIdentity(
        channel="matrix",
        agent_name="general",
        requester_id="@alice:example.org",
        room_id="!room:example.org",
        thread_id=None,
        resolved_thread_id=None,
        session_id=None,
    )
    worker_target = resolve_worker_target("user_agent", "general", execution_identity=identity)
    connect_token = oauth_service._issue_oauth_connect_token(provider, runtime_paths, worker_target)
    assert connect_token is not None

    with patch("mindroom.api.oauth.snapshot_oauth_providers", return_value={provider.id: provider}):
        with TestClient(api_app) as client:
            authorize_response = client.get(
                f"/api/oauth/{provider.id}/authorize?agent_name=general&execution_scope=user_agent"
                f"&connect_token={connect_token}",
                follow_redirects=False,
            )

    assert authorize_response.status_code == 401


def test_agent_connect_token_requires_browser_matrix_mapping(
    tmp_path: Path,
) -> None:
    env = _trusted_upstream_oauth_env() | {"MINDROOM_OWNER_USER_ID": "@alice:example.org"}
    # Without a Matrix claim or email template, the browser user has no Matrix identity.
    env.pop("MINDROOM_TRUSTED_UPSTREAM_JWT_MATRIX_USER_ID_CLAIM")
    runtime_paths = _runtime_paths(tmp_path, env)
    api_app = _make_test_app(runtime_paths, _config_payload(worker_scope="user_agent"))
    provider = _fake_provider()
    identity = ToolExecutionIdentity(
        channel="matrix",
        agent_name="general",
        requester_id="@alice:example.org",
        room_id="!room:example.org",
        thread_id=None,
        resolved_thread_id=None,
        session_id=None,
    )
    worker_target = resolve_worker_target("user_agent", "general", execution_identity=identity)
    connect_token = oauth_service._issue_oauth_connect_token(provider, runtime_paths, worker_target)
    assert connect_token is not None

    with patch("mindroom.api.oauth.snapshot_oauth_providers", return_value={provider.id: provider}):
        with TestClient(api_app) as client:
            authorize_response = client.get(
                f"/api/oauth/{provider.id}/authorize?agent_name=general&execution_scope=user_agent"
                f"&connect_token={connect_token}",
                headers=trusted_upstream_headers(),
                follow_redirects=False,
            )

    assert authorize_response.status_code == 403
    assert oauth_service.lookup_oauth_connect_token(provider, runtime_paths, connect_token) is not None


def test_agent_connect_token_callback_rejects_missing_trusted_upstream_identity(tmp_path: Path) -> None:
    runtime_paths = _runtime_paths(tmp_path, _trusted_upstream_oauth_env())
    api_app = _make_test_app(runtime_paths, _config_payload(worker_scope="user_agent"))
    provider = _fake_provider()
    identity = ToolExecutionIdentity(
        channel="matrix",
        agent_name="general",
        requester_id="@alice:example.org",
        room_id="!room:example.org",
        thread_id=None,
        resolved_thread_id=None,
        session_id=None,
    )
    worker_target = resolve_worker_target("user_agent", "general", execution_identity=identity)
    connect_token = oauth_service._issue_oauth_connect_token(provider, runtime_paths, worker_target)
    assert connect_token is not None

    with patch("mindroom.api.oauth.snapshot_oauth_providers", return_value={provider.id: provider}):
        with TestClient(api_app) as client:
            authorize_response = client.get(
                f"/api/oauth/{provider.id}/authorize?agent_name=general&execution_scope=user_agent"
                f"&connect_token={connect_token}",
                headers=trusted_upstream_headers(),
                follow_redirects=False,
            )
            state = _state_from_auth_url(authorize_response.headers["location"])
            callback_response = client.get(
                f"/api/oauth/{provider.id}/callback?code=test-code&state={state}",
                follow_redirects=False,
            )

    assert authorize_response.status_code == 307
    assert callback_response.status_code == 401
    assert _stored_oauth_credentials(provider, runtime_paths) is None


def test_agent_connect_token_callback_rejects_changed_trusted_matrix_requester(tmp_path: Path) -> None:
    runtime_paths = _runtime_paths(tmp_path, _trusted_upstream_oauth_env())
    api_app = _make_test_app(runtime_paths, _config_payload(worker_scope="user_agent"))
    provider = _fake_provider()
    identity = ToolExecutionIdentity(
        channel="matrix",
        agent_name="general",
        requester_id="@alice:example.org",
        room_id="!room:example.org",
        thread_id=None,
        resolved_thread_id=None,
        session_id=None,
    )
    worker_target = resolve_worker_target("user_agent", "general", execution_identity=identity)
    connect_token = oauth_service._issue_oauth_connect_token(provider, runtime_paths, worker_target)
    assert connect_token is not None

    with patch("mindroom.api.oauth.snapshot_oauth_providers", return_value={provider.id: provider}):
        with TestClient(api_app) as client:
            authorize_response = client.get(
                f"/api/oauth/{provider.id}/authorize?agent_name=general&execution_scope=user_agent"
                f"&connect_token={connect_token}",
                headers=trusted_upstream_headers(),
                follow_redirects=False,
            )
            state = _state_from_auth_url(authorize_response.headers["location"])
            callback_response = client.get(
                f"/api/oauth/{provider.id}/callback?code=test-code&state={state}",
                headers=trusted_upstream_headers(matrix_user_id="@bob:example.org"),
                follow_redirects=False,
            )

    assert authorize_response.status_code == 307
    assert callback_response.status_code == 403
    assert _stored_oauth_credentials(provider, runtime_paths) is None


def _config_payload_with_extra_google_agents(worker_scope: str = "user_agent") -> dict[str, Any]:
    payload = _config_payload(worker_scope=worker_scope)
    payload["agents"]["devagent"] = {
        "display_name": "Dev Agent",
        "role": "test",
        "tools": ["google_drive"],
        "worker_scope": worker_scope,
        "rooms": [],
    }
    payload["agents"]["router_agent"] = {
        "display_name": "Router Agent",
        "role": "test",
        "tools": ["google_drive"],
        "worker_scope": worker_scope,
        "rooms": [],
    }
    return payload


def _connect_token_for_devagent(provider: OAuthProvider, runtime_paths: constants.RuntimePaths) -> str:
    identity = ToolExecutionIdentity(
        channel="matrix",
        agent_name="devagent",
        requester_id="@alice:example.org",
        room_id="!room:example.org",
        thread_id=None,
        resolved_thread_id=None,
        session_id=None,
    )
    worker_target = resolve_worker_target("user_agent", "devagent", execution_identity=identity)
    connect_token = oauth_service._issue_oauth_connect_token(provider, runtime_paths, worker_target)
    assert connect_token is not None
    return connect_token


def test_connect_token_binding_setup_error_returns_503(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A connect-token setup failure should stay inside the OAuth HTTP boundary."""
    runtime_paths = _runtime_paths(
        tmp_path,
        {
            "TEST_OAUTH_CLIENT_ID": "client-id",
            "TEST_OAUTH_CLIENT_SECRET": "client-secret",
            constants.OWNER_MATRIX_USER_ID_ENV: "@alice:example.org",
        },
    )
    api_app = _make_test_app(runtime_paths, _config_payload_with_extra_google_agents())
    provider = _fake_provider()
    connect_token = _connect_token_for_devagent(provider, runtime_paths)
    setup_error = OAuthProviderError("provider-controlled-connect-secret")
    monkeypatch.setattr(oauth_api, "_conversation_target_payload", AsyncMock(side_effect=setup_error))

    with patch("mindroom.api.oauth.snapshot_oauth_providers", return_value={provider.id: provider}):
        with TestClient(api_app) as client:
            login_with_api_key(client)
            response = client.get(
                f"/api/oauth/{provider.id}/authorize?agent_name=devagent&execution_scope=user_agent"
                f"&connect_token={connect_token}",
                follow_redirects=False,
            )

    assert response.status_code == 503
    assert "OAuth authorization could not be started" in _error_detail(response)
    assert "provider-controlled-connect-secret" not in response.text


@pytest.mark.parametrize(
    "target_query",
    ["agent_name=router_agent&execution_scope=user_agent&", "agent_name=devagent&execution_scope=shared&", ""],
    ids=["tampered-agent-name", "tampered-execution-scope", "omitted-target-params"],
)
def test_connect_token_rejects_a_target_other_than_its_own(tmp_path: Path, target_query: str) -> None:
    runtime_paths = _runtime_paths(
        tmp_path,
        {
            "TEST_OAUTH_CLIENT_ID": "client-id",
            "TEST_OAUTH_CLIENT_SECRET": "client-secret",
            constants.OWNER_MATRIX_USER_ID_ENV: "@alice:example.org",
        },
    )
    api_app = _make_test_app(runtime_paths, _config_payload_with_extra_google_agents())
    provider = _fake_provider()
    connect_token = _connect_token_for_devagent(provider, runtime_paths)

    with patch("mindroom.api.oauth.snapshot_oauth_providers", return_value={provider.id: provider}):
        with TestClient(api_app) as client:
            login_with_api_key(client)
            response = client.get(
                f"/api/oauth/{provider.id}/authorize?{target_query}connect_token={connect_token}",
                follow_redirects=False,
            )

    assert response.status_code == 400
    assert "target" in _error_detail(response)


def test_agent_connect_token_rejects_different_authenticated_requester(tmp_path: Path) -> None:
    runtime_paths = _runtime_paths(
        tmp_path / "wrong-user",
        {"TEST_OAUTH_CLIENT_ID": "client-id", "TEST_OAUTH_CLIENT_SECRET": "client-secret"},
    )
    api_app = _make_test_app(runtime_paths, _config_payload(worker_scope="user_agent"))
    provider = _fake_provider()
    identity = ToolExecutionIdentity(
        channel="matrix",
        agent_name="general",
        requester_id="@alice:example.org",
        room_id="!room:example.org",
        thread_id=None,
        resolved_thread_id=None,
        session_id=None,
    )
    worker_target = resolve_worker_target("user_agent", "general", execution_identity=identity)
    assert worker_target.execution_identity is not None
    connect_token = oauth_service._issue_oauth_connect_token(
        provider,
        runtime_paths,
        worker_target,
    )
    assert connect_token is not None

    with patch("mindroom.api.oauth.snapshot_oauth_providers", return_value={provider.id: provider}):
        with TestClient(api_app) as client:
            login_with_api_key(client)
            authorize_response = client.get(
                f"/api/oauth/{provider.id}/authorize?agent_name=general&execution_scope=user_agent"
                f"&connect_token={connect_token}",
                follow_redirects=False,
            )

    assert authorize_response.status_code == 403
    assert _stored_oauth_credentials(provider, runtime_paths) is None


def test_shared_agent_connect_token_uses_link_target_despite_authenticated_requester(tmp_path: Path) -> None:
    runtime_paths = _runtime_paths(
        tmp_path,
        {
            "TEST_OAUTH_CLIENT_ID": "client-id",
            "TEST_OAUTH_CLIENT_SECRET": "client-secret",
            constants.OWNER_MATRIX_USER_ID_ENV: "@bob:example.org",
        },
    )
    api_app = _make_test_app(runtime_paths, _config_payload(worker_scope="shared"))
    provider = _fake_provider()
    identity = ToolExecutionIdentity(
        channel="matrix",
        agent_name="general",
        requester_id="@alice:example.org",
        room_id="!room:example.org",
        thread_id=None,
        resolved_thread_id=None,
        session_id=None,
    )
    worker_target = resolve_worker_target("shared", "general", execution_identity=identity)
    assert worker_target.execution_identity is not None
    connect_token = oauth_service._issue_oauth_connect_token(
        provider,
        runtime_paths,
        worker_target,
    )
    assert connect_token is not None

    with patch("mindroom.api.oauth.snapshot_oauth_providers", return_value={provider.id: provider}):
        with TestClient(api_app) as client:
            login_with_api_key(client)
            authorize_response = client.get(
                f"/api/oauth/{provider.id}/authorize?agent_name=general&execution_scope=shared"
                f"&connect_token={connect_token}",
                follow_redirects=False,
            )

    assert authorize_response.status_code == 307
    assert urlparse(authorize_response.headers["location"]).netloc == "auth.example.test"


def test_callback_rejects_wrong_provider_state(tmp_path: Path) -> None:
    runtime_paths = _runtime_paths(
        tmp_path,
        {
            "TEST_OAUTH_CLIENT_ID": "client-id",
            "TEST_OAUTH_CLIENT_SECRET": "client-secret",
            constants.OWNER_MATRIX_USER_ID_ENV: "@alice:example.org",
        },
    )
    api_app = _make_test_app(runtime_paths, _config_payload(worker_scope="shared"))
    first_provider = _fake_provider("first_drive", credential_service="first_drive_oauth")
    second_provider = _fake_provider("second_drive", credential_service="second_drive_oauth")
    providers = {
        first_provider.id: first_provider,
        second_provider.id: second_provider,
    }

    with patch("mindroom.api.oauth.snapshot_oauth_providers", return_value=providers):
        with TestClient(api_app) as client:
            login_with_api_key(client)
            connect_response = client.post(f"/api/oauth/{first_provider.id}/connect?agent_name=general")
            state = _state_from_auth_url(connect_response.json()["auth_url"])
            callback_response = client.get(
                f"/api/oauth/{second_provider.id}/callback?code=test-code&state={state}",
            )

    assert callback_response.status_code == 400
    assert "does not match" in _error_detail(callback_response)


@pytest.mark.parametrize("binding", ["changed", "missing"])
def test_callback_exchanges_code_only_at_token_endpoint_bound_during_connect(tmp_path: Path, binding: str) -> None:
    """A code is never sent to a token endpoint other than the one resolved when its authorization URL was built."""
    runtime_paths = _runtime_paths(
        tmp_path,
        {
            "TEST_OAUTH_CLIENT_ID": "client-id",
            "TEST_OAUTH_CLIENT_SECRET": "client-secret",
            constants.OWNER_MATRIX_USER_ID_ENV: "@alice:example.org",
        },
    )
    api_app = _make_test_app(runtime_paths, _config_payload(worker_scope="shared"))

    def unexpected_exchange(*_args: object) -> OAuthTokenResult:
        pytest.fail("the authorization code must not be exchanged")

    provider = replace(_fake_provider(), token_exchanger=unexpected_exchange)
    providers = {provider.id: provider}
    issue_pending_oauth_state = credentials_oauth_flows_issue_pending_oauth_state

    def issue_state_without_token_endpoint(*args: Any, **kwargs: Any) -> str:  # noqa: ANN401
        return issue_pending_oauth_state(*args, **{**kwargs, "token_url": None})

    state_issuer = issue_state_without_token_endpoint if binding == "missing" else issue_pending_oauth_state
    with (
        patch("mindroom.api.oauth.snapshot_oauth_providers", return_value=providers),
        patch("mindroom.api.oauth.issue_pending_oauth_state", side_effect=state_issuer),
        TestClient(api_app) as client,
    ):
        login_with_api_key(client)
        connect_response = client.post(f"/api/oauth/{provider.id}/connect?agent_name=general")
        state = _state_from_auth_url(connect_response.json()["auth_url"])
        if binding == "changed":
            providers[provider.id] = replace(provider, token_url="https://moved.example.test/token")
        callback_response = client.get(f"/api/oauth/{provider.id}/callback?code=test-code&state={state}")

    assert callback_response.status_code == 400
    assert "OAuth callback could not be completed" in _error_detail(callback_response)
    assert _stored_oauth_credentials(provider, runtime_paths, worker_scope="shared") is None


def test_callback_rejects_changed_credential_target(tmp_path: Path) -> None:
    runtime_paths = _runtime_paths(
        tmp_path,
        {
            "TEST_OAUTH_CLIENT_ID": "client-id",
            "TEST_OAUTH_CLIENT_SECRET": "client-secret",
            constants.OWNER_MATRIX_USER_ID_ENV: "@alice:example.org",
        },
    )
    api_app = _make_test_app(runtime_paths, _config_payload(worker_scope="user_agent"))
    provider = _fake_provider()

    with patch("mindroom.api.oauth.snapshot_oauth_providers", return_value={provider.id: provider}):
        with TestClient(api_app) as client:
            login_with_api_key(client)
            connect_response = client.post(f"/api/oauth/{provider.id}/connect?agent_name=general")
            state = _state_from_auth_url(connect_response.json()["auth_url"])
            publish_api_payload(api_app, _config_payload(worker_scope="shared"))
            callback_response = client.get(
                f"/api/oauth/{provider.id}/callback?code=test-code&state={state}",
            )

    assert callback_response.status_code == 409
    assert _stored_oauth_credentials(provider, runtime_paths) is None
    assert _stored_oauth_credentials(provider, runtime_paths, worker_scope="shared") is None


def test_callback_rejects_failed_claim_validation(tmp_path: Path) -> None:
    runtime_paths = _runtime_paths(
        tmp_path,
        {
            "TEST_OAUTH_CLIENT_ID": "client-id",
            "TEST_OAUTH_CLIENT_SECRET": "client-secret",
            constants.OWNER_MATRIX_USER_ID_ENV: "@alice:example.org",
        },
    )
    api_app = _make_test_app(runtime_paths, _config_payload(worker_scope="user_agent"))
    provider = _fake_provider(
        email="alice@blocked.example",
        allowed_email_domains=("example.com",),
    )

    with patch("mindroom.api.oauth.snapshot_oauth_providers", return_value={provider.id: provider}):
        with TestClient(api_app) as client:
            login_with_api_key(client)
            connect_response = client.post(f"/api/oauth/{provider.id}/connect?agent_name=general")
            state = _state_from_auth_url(connect_response.json()["auth_url"])
            callback_response = client.get(
                f"/api/oauth/{provider.id}/callback?code=test-code&state={state}",
            )

    assert callback_response.status_code == 400
    assert _stored_oauth_credentials(provider, runtime_paths) is None


def test_callback_rejects_unverified_email_domain_claim(tmp_path: Path) -> None:
    runtime_paths = _runtime_paths(
        tmp_path,
        {
            "TEST_OAUTH_CLIENT_ID": "client-id",
            "TEST_OAUTH_CLIENT_SECRET": "client-secret",
            constants.OWNER_MATRIX_USER_ID_ENV: "@alice:example.org",
        },
    )
    api_app = _make_test_app(runtime_paths, _config_payload(worker_scope="user_agent"))
    provider = _fake_provider(
        email_verified=False,
        allowed_email_domains=("example.com",),
    )

    with patch("mindroom.api.oauth.snapshot_oauth_providers", return_value={provider.id: provider}):
        with TestClient(api_app) as client:
            login_with_api_key(client)
            connect_response = client.post(f"/api/oauth/{provider.id}/connect?agent_name=general")
            state = _state_from_auth_url(connect_response.json()["auth_url"])
            callback_response = client.get(
                f"/api/oauth/{provider.id}/callback?code=test-code&state={state}",
            )

    assert callback_response.status_code == 400
    assert "email ownership" in _error_detail(callback_response)


def test_status_and_disconnect_use_same_scoped_target(tmp_path: Path) -> None:
    runtime_paths = _runtime_paths(
        tmp_path,
        {
            "TEST_OAUTH_CLIENT_ID": "client-id",
            "TEST_OAUTH_CLIENT_SECRET": "client-secret",
            constants.OWNER_MATRIX_USER_ID_ENV: "@alice:example.org",
        },
    )
    api_app = _make_test_app(runtime_paths, _config_payload(worker_scope="user_agent"))
    provider = _fake_provider(
        provider_id="google_drive",
        credential_service="google_drive_oauth",
        tool_config_service="google_drive",
    )
    manager = get_runtime_credentials_manager(runtime_paths)
    scoped_manager = manager.for_primary_runtime_scope("@alice:example.org", "general")
    _publish_stored_oauth_credentials(
        provider,
        runtime_paths,
        {
            "token": "stored-token",
            "refresh_token": "stored-refresh-token",
            "client_id": "client-id",
            "scopes": list(provider.scopes),
            "_source": "oauth",
            "_oauth_claims": {"email": "alice@example.com", "hd": "example.com"},
            "_oauth_claims_verified": True,
        },
    )
    scoped_manager.save_credentials(
        "google_drive",
        {
            "list_files": False,
            "max_read_size": 42,
            "_source": "ui",
        },
    )

    with patch("mindroom.api.oauth.snapshot_oauth_providers", return_value={provider.id: provider}):
        with TestClient(api_app) as client:
            login_with_api_key(client)
            status_response = client.get(f"/api/oauth/{provider.id}/status?agent_name=general")
            disconnect_response = client.post(f"/api/oauth/{provider.id}/disconnect?agent_name=general")
            disconnected_status_response = client.get(f"/api/oauth/{provider.id}/status?agent_name=general")

    assert status_response.status_code == 200
    assert status_response.json()["connected"] is True
    assert status_response.json()["email"] == "alice@example.com"
    assert disconnect_response.status_code == 200
    assert disconnected_status_response.status_code == 200
    assert disconnected_status_response.json()["connected"] is False
    remaining_token_credentials = _stored_oauth_credentials(provider, runtime_paths)
    remaining_settings = scoped_manager.load_credentials("google_drive")
    assert remaining_token_credentials is None
    assert remaining_settings is not None
    assert remaining_settings["list_files"] is False
    assert remaining_settings["max_read_size"] == 42


def test_disconnect_preserves_tool_config_settings(tmp_path: Path) -> None:
    runtime_paths = _runtime_paths(
        tmp_path,
        {
            "TEST_OAUTH_CLIENT_ID": "client-id",
            "TEST_OAUTH_CLIENT_SECRET": "client-secret",
            constants.OWNER_MATRIX_USER_ID_ENV: "@alice:example.org",
        },
    )
    api_app = _make_test_app(runtime_paths, _config_payload(worker_scope="user_agent"))
    provider = _fake_provider(
        provider_id="google_calendar",
        credential_service="google_calendar_oauth",
        tool_config_service="google_calendar",
    )
    manager = get_runtime_credentials_manager(runtime_paths)
    scoped_manager = manager.for_primary_runtime_scope("@alice:example.org", "general")
    _publish_stored_oauth_credentials(
        provider,
        runtime_paths,
        {
            "token": "stored-token",
            "refresh_token": "stored-refresh-token",
            "scopes": list(provider.scopes),
            "_source": "oauth",
        },
    )
    scoped_manager.save_credentials(
        "google_calendar",
        {
            "allow_update": True,
            "_source": "ui",
        },
    )

    with patch("mindroom.api.oauth.snapshot_oauth_providers", return_value={provider.id: provider}):
        with TestClient(api_app) as client:
            login_with_api_key(client)
            response = client.post(f"/api/oauth/{provider.id}/disconnect?agent_name=general")

    assert response.status_code == 200
    assert _stored_oauth_credentials(provider, runtime_paths) is None
    settings = scoped_manager.load_credentials("google_calendar")
    assert settings is not None
    assert settings["allow_update"] is True


def test_status_requires_client_config_for_connected_true(tmp_path: Path) -> None:
    runtime_paths = _runtime_paths(tmp_path, {constants.OWNER_MATRIX_USER_ID_ENV: "@alice:example.org"})
    api_app = _make_test_app(runtime_paths, _config_payload(worker_scope="user_agent"))
    provider = _fake_provider()
    _publish_stored_oauth_credentials(
        provider,
        runtime_paths,
        {
            "client_id": "client-id",
            "token": "stored-token",
            "scopes": list(provider.scopes),
            "_source": "oauth",
            "_oauth_provider": provider.id,
        },
    )

    with patch("mindroom.api.oauth.snapshot_oauth_providers", return_value={provider.id: provider}):
        with TestClient(api_app) as client:
            login_with_api_key(client)
            status_response = client.get(f"/api/oauth/{provider.id}/status?agent_name=general")

    assert status_response.status_code == 200
    assert status_response.json()["has_client_config"] is False
    assert status_response.json()["connected"] is False


def test_status_rejects_stored_token_without_client_id(tmp_path: Path) -> None:
    runtime_paths = _runtime_paths(
        tmp_path,
        {constants.OWNER_MATRIX_USER_ID_ENV: "@alice:example.org"},
    )
    api_app = _make_test_app(runtime_paths, _config_payload(worker_scope="user_agent"))
    provider = _fake_provider(client_config_services=("test_drive_oauth_client",))
    manager = get_runtime_credentials_manager(runtime_paths)
    manager.save_credentials(
        "test_drive_oauth_client",
        {
            "client_id": "stored-client-id",
            "client_secret": "stored-client-secret",
            "_source": "ui",
        },
    )
    _publish_stored_oauth_credentials(
        provider,
        runtime_paths,
        {
            "token": "stored-token",
            "scopes": list(provider.scopes),
            "_source": "oauth",
            "_oauth_provider": provider.id,
        },
    )

    with patch("mindroom.api.oauth.snapshot_oauth_providers", return_value={provider.id: provider}):
        with TestClient(api_app) as client:
            login_with_api_key(client)
            status_response = client.get(f"/api/oauth/{provider.id}/status?agent_name=general")

    assert status_response.status_code == 200
    assert status_response.json()["has_client_config"] is True
    assert status_response.json()["client_config_redirect_uri_supported"] is True
    assert status_response.json()["connected"] is False


def test_status_rejects_token_from_previous_oauth_client(tmp_path: Path) -> None:
    runtime_paths = _runtime_paths(
        tmp_path,
        {constants.OWNER_MATRIX_USER_ID_ENV: "@alice:example.org"},
    )
    api_app = _make_test_app(runtime_paths, _config_payload(worker_scope="user_agent"))
    provider = _fake_provider(client_config_services=("test_drive_oauth_client",))
    manager = get_runtime_credentials_manager(runtime_paths)
    manager.save_credentials(
        "test_drive_oauth_client",
        {
            "client_id": "new-client-id",
            "client_secret": "stored-client-secret",
            "_source": "ui",
        },
    )
    _publish_stored_oauth_credentials(
        provider,
        runtime_paths,
        {
            "token": "stored-token",
            "client_id": "old-client-id",
            "scopes": list(provider.scopes),
            "_source": "oauth",
            "_oauth_provider": provider.id,
        },
    )

    with patch("mindroom.api.oauth.snapshot_oauth_providers", return_value={provider.id: provider}):
        with TestClient(api_app) as client:
            login_with_api_key(client)
            status_response = client.get(f"/api/oauth/{provider.id}/status?agent_name=general")

    assert status_response.status_code == 200
    assert status_response.json()["has_client_config"] is True
    assert status_response.json()["connected"] is False


def test_status_reports_shared_oauth_client_config_service(tmp_path: Path) -> None:
    runtime_paths = _runtime_paths(
        tmp_path,
        {constants.OWNER_MATRIX_USER_ID_ENV: "@alice:example.org"},
    )
    api_app = _make_test_app(runtime_paths, _config_payload())
    provider = _fake_provider(shared_client_config_services=("shared_oauth_client",))
    manager = get_runtime_credentials_manager(runtime_paths)
    manager.save_credentials(
        "shared_oauth_client",
        {
            "client_id": "stored-client-id",
            "client_secret": "stored-client-secret",
            "_source": "ui",
        },
    )

    with patch("mindroom.api.oauth.snapshot_oauth_providers", return_value={provider.id: provider}):
        with TestClient(api_app) as client:
            login_with_api_key(client)
            status_response = client.get(f"/api/oauth/{provider.id}/status")

    assert status_response.status_code == 200
    assert status_response.json()["has_client_config"] is True
    assert status_response.json()["client_config_service"] == "shared_oauth_client"
    assert status_response.json()["client_config_redirect_uri_supported"] is False


@pytest.mark.parametrize("unreadable_grant", [False, True])
def test_google_status_reports_connected_with_service_account(tmp_path: Path, *, unreadable_grant: bool) -> None:
    runtime_paths = _runtime_paths(
        tmp_path,
        {
            "GOOGLE_SERVICE_ACCOUNT_FILE": str(tmp_path / "google-service-account.json"),
            constants.OWNER_MATRIX_USER_ID_ENV: "@alice:example.org",
        },
    )
    api_app = _make_test_app(runtime_paths, _config_payload(worker_scope="user_agent"))
    provider = google_oauth_provider("google_drive")
    if unreadable_grant:
        _publish_stored_oauth_credentials(provider, runtime_paths, {"token": "saved-access-token"})
        context = _oauth_credential_context(provider, runtime_paths)
        corrupt_oauth_credential_payload(oauth_credential_store._oauth_credential_database_path(context), b"unreadable")

    with TestClient(api_app, base_url="http://localhost:8765") as client:
        login_with_api_key(client)
        status_response = client.get(f"/api/oauth/{provider.id}/status?agent_name=general")

    assert status_response.status_code == 200
    assert status_response.json()["has_client_config"] is False
    assert status_response.json()["has_custom_client_config"] is False
    assert status_response.json()["client_config_service"] == "google_drive_oauth_client"
    assert status_response.json()["client_config_redirect_uri_supported"] is True
    assert status_response.json()["has_service_account_config"] is True
    assert status_response.json()["connected"] is True
    assert status_response.json()["reset_required"] is unreadable_grant
    result = oauth_api.OAuthStatusResponse.model_validate(status_response.json())
    for can_manage in (True, False):
        view = oauth_api.personal_connection_view(result, can_manage=can_manage)
        assert view.connected is (not can_manage)
        assert view.can_connect is False
        assert view.reset_required is unreadable_grant
        assert view.issue is None
        assert view.account_label is None


def test_google_status_and_connect_on_unpaired_install_without_client(tmp_path: Path) -> None:
    """A fresh unpaired install reports a missing client, so the dashboard offers client setup instead of an error."""
    runtime_paths = _runtime_paths(tmp_path, {constants.OWNER_MATRIX_USER_ID_ENV: "@alice:example.org"})
    api_app = _make_test_app(runtime_paths, _config_payload())
    provider = google_oauth_provider("google_drive")

    with TestClient(api_app, base_url="http://localhost:8765") as client:
        login_with_api_key(client)
        status_response = client.get(f"/api/oauth/{provider.id}/status?agent_name=general")
        connect_response = client.post(f"/api/oauth/{provider.id}/connect?agent_name=general")

    assert status_response.status_code == 200
    assert status_response.json()["has_client_config"] is False
    assert status_response.json()["has_custom_client_config"] is False
    assert status_response.json()["client_config_service"] == "google_drive_oauth_client"
    assert status_response.json()["has_service_account_config"] is False
    assert status_response.json()["connected"] is False
    assert connect_response.status_code == 503
    assert connect_response.json()["detail"] == (
        "Google Drive needs its OAuth client saved in the MindRoom dashboard before it can connect."
    )


@pytest.mark.parametrize("slack_app_saved", [False, True], ids=["no-app", "app-saved"])
def test_slack_status_and_connect_without_client(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    slack_app_saved: bool,
) -> None:
    """Without a Slack OAuth client, the dashboard offers client setup and never asks Slack about the app."""
    runtime_paths = _runtime_paths(tmp_path, {constants.OWNER_MATRIX_USER_ID_ENV: "@alice:example.org"})
    if slack_app_saved:
        get_runtime_credentials_manager(runtime_paths).save_credentials(
            "slack_app",
            {"bot_token": "xoxb-test-token", "signing_secret": "signing-secret"},
        )
    monkeypatch.setattr(
        "mindroom.slack.oauth.slack_http_client",
        lambda: pytest.fail("no Slack request may be sent without an OAuth client"),
    )
    api_app = _make_test_app(runtime_paths, _config_payload())

    with TestClient(api_app, base_url="http://localhost:8765") as client:
        login_with_api_key(client)
        status_response = client.get("/api/oauth/slack/status?agent_name=general")
        connect_response = client.post("/api/oauth/slack/connect?agent_name=general")

    assert status_response.status_code == 200
    assert status_response.json()["has_client_config"] is False
    assert status_response.json()["client_config_service"] == "slack_oauth_client"
    assert status_response.json()["connected"] is False
    assert connect_response.status_code == 503
    assert connect_response.json()["detail"] == (
        "Slack needs its OAuth client saved in the MindRoom dashboard before it can connect."
    )


@pytest.mark.parametrize(
    ("slack_app_saved", "slack_answer", "detail"),
    [
        (False, None, "The MindRoom Slack app is not configured"),
        (True, Response(200, json={"ok": False, "error": "invalid_auth"}), "The MindRoom Slack app is not configured"),
        (True, Response(503), "Slack could not be reached; try again"),
        (True, Response(429), "Slack could not be reached; try again"),
        (True, None, "Slack could not be reached; try again"),
    ],
    ids=["no-app", "token-rejected", "slack-server-error", "slack-rate-limited", "slack-unreachable"],
)
def test_slack_connect_names_what_blocks_it(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    slack_app_saved: bool,
    slack_answer: Response | None,
    detail: str,
) -> None:
    """With a Slack OAuth client saved, Connect names a missing or rejected Slack app, or a Slack that failed itself.

    `slack_answer` is what Slack answers `auth.test`; None refuses the connection.
    """
    runtime_paths = _runtime_paths(tmp_path, {constants.OWNER_MATRIX_USER_ID_ENV: "@alice:example.org"})
    manager = get_runtime_credentials_manager(runtime_paths)
    manager.save_credentials("slack_oauth_client", {"client_id": "slack-client-id", "client_secret": "slack-secret"})
    if slack_app_saved:
        manager.save_credentials("slack_app", {"bot_token": "xoxb-test-token", "signing_secret": "signing-secret"})
    slack_requests: list[str] = []

    def answer_slack(request: Request) -> Response:
        slack_requests.append(str(request.url))
        if slack_answer is not None:
            return slack_answer
        message = "no route to slack.com"
        raise ConnectError(message, request=request)

    monkeypatch.setattr(
        "mindroom.slack.oauth.slack_http_client",
        lambda: AsyncClient(transport=MockTransport(answer_slack)),
    )
    api_app = _make_test_app(runtime_paths, _config_payload())

    with TestClient(api_app, base_url="http://localhost:8765") as client:
        login_with_api_key(client)
        connect_response = client.post("/api/oauth/slack/connect?agent_name=general")

    assert connect_response.status_code == 503
    assert connect_response.json()["detail"] == detail
    assert slack_requests == (["https://slack.com/api/auth.test"] if slack_app_saved else [])


def test_google_docs_status_reports_capabilities_with_service_account(tmp_path: Path) -> None:
    runtime_paths = _runtime_paths(
        tmp_path,
        {
            "GOOGLE_SERVICE_ACCOUNT_FILE": str(tmp_path / "google-service-account.json"),
            constants.OWNER_MATRIX_USER_ID_ENV: "@alice:example.org",
        },
    )
    api_app = _make_test_app(runtime_paths, _config_payload(worker_scope="user_agent"))
    provider = google_oauth_provider("google_docs")

    with TestClient(api_app, base_url="http://localhost:8765") as client:
        login_with_api_key(client)
        status_response = client.get(f"/api/oauth/{provider.id}/status?agent_name=general")

    assert status_response.status_code == 200
    assert status_response.json()["provider"] == "google_docs"
    assert status_response.json()["credential_service"] == "google_docs_oauth"
    assert status_response.json()["tool_config_service"] == "google_docs"
    assert status_response.json()["client_config_service"] == "google_docs_oauth_client"
    assert status_response.json()["capabilities"] == ["Docs create and read", "Docs editing"]
    assert status_response.json()["connected"] is True


@pytest.mark.parametrize("saved_grant", [False, True])
def test_status_hides_runtime_bootstrapped_client_from_remote_request(tmp_path: Path, *, saved_grant: bool) -> None:
    runtime_paths = _runtime_paths(
        tmp_path,
        {constants.OWNER_MATRIX_USER_ID_ENV: "@alice:example.org"},
    )
    api_app = _make_test_app(runtime_paths, _config_payload())
    verifier = AsyncMock(return_value=OAuthAccessVerificationResult("destination_mismatch"))
    provider = replace(google_oauth_provider("google_drive"), access_verifier=verifier)
    get_runtime_credentials_manager(runtime_paths).save_credentials(
        "google_oauth_client",
        {
            "client_id": "provisioned-client-id",
            "client_secret": "provisioned-client-secret",
            RUNTIME_BOOTSTRAPPED_CLIENT_CONFIG_KEY: True,
        },
    )
    if saved_grant:
        _publish_stored_oauth_credentials(
            provider,
            runtime_paths,
            {
                "client_id": "provisioned-client-id",
                "token": "saved-access-token",
                "expires_at": time.time() + 3600,
                "scopes": list(provider.scopes),
                "_source": "oauth",
                "_oauth_provider": provider.id,
            },
        )

    with (
        patch("mindroom.api.oauth.snapshot_oauth_providers", return_value={provider.id: provider}),
        TestClient(api_app, base_url="https://mindroom.example.test") as client,
    ):
        login_with_api_key(client)
        status_response = client.get(f"/api/oauth/{provider.id}/status?agent_name=general")

    assert status_response.status_code == 200
    assert status_response.json()["has_client_config"] is False
    assert status_response.json()["has_custom_client_config"] is False
    assert status_response.json()["connected"] is False
    if saved_grant:
        assert status_response.json()["has_saved_grant"] is True
        assert status_response.json()["issue"] == "destination_mismatch"
        verifier.assert_awaited_once_with(OAuthAccessVerificationContext("saved-access-token"))
    else:
        assert status_response.json()["issue"] is None
        verifier.assert_not_awaited()


def test_status_rejects_expired_access_token_without_refresh(tmp_path: Path) -> None:
    runtime_paths = _runtime_paths(
        tmp_path,
        {
            "TEST_OAUTH_CLIENT_ID": "client-id",
            "TEST_OAUTH_CLIENT_SECRET": "client-secret",
            constants.OWNER_MATRIX_USER_ID_ENV: "@alice:example.org",
        },
    )
    api_app = _make_test_app(runtime_paths, _config_payload(worker_scope="user_agent"))
    provider = _fake_provider()
    _publish_stored_oauth_credentials(
        provider,
        runtime_paths,
        {
            "client_id": "client-id",
            "token": "expired-access-token",
            "expires_at": 1.0,
            "scopes": list(provider.scopes),
            "_source": "oauth",
            "_oauth_provider": provider.id,
        },
    )

    with patch("mindroom.api.oauth.snapshot_oauth_providers", return_value={provider.id: provider}):
        with TestClient(api_app) as client:
            login_with_api_key(client)
            status_response = client.get(f"/api/oauth/{provider.id}/status?agent_name=general")

    assert status_response.status_code == 200
    assert status_response.json()["has_client_config"] is True
    assert status_response.json()["connected"] is False


def test_status_refreshes_expired_access_token_with_refresh_token(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runtime_paths = _runtime_paths(
        tmp_path,
        {
            "TEST_OAUTH_CLIENT_ID": "client-id",
            "TEST_OAUTH_CLIENT_SECRET": "client-secret",
            constants.OWNER_MATRIX_USER_ID_ENV: "@alice:example.org",
        },
    )
    api_app = _make_test_app(runtime_paths, _config_payload(worker_scope="user_agent"))
    provider = _fake_provider(
        provider_id="google_drive",
        credential_service="google_drive_oauth",
        tool_config_service="google_drive",
    )
    _publish_stored_oauth_credentials(
        provider,
        runtime_paths,
        {
            "token": "expired-access-token",
            "refresh_token": "stored-refresh-token",
            "token_uri": provider.token_url,
            "client_id": "client-id",
            "expires_at": 900.0,
            "scopes": list(provider.scopes),
            "_source": "oauth",
            "_oauth_provider": provider.id,
        },
    )
    seen: dict[str, Any] = {}

    class FakeOAuth2Client:
        def __init__(self, **_kwargs: object) -> None:
            pass

        async def __aenter__(self) -> FakeOAuth2Client:
            return self

        async def __aexit__(self, *_args: object) -> None:
            return None

        def register_compliance_hook(self, _hook_type: str, _hook: object) -> None:
            return None

        async def refresh_token(self, url: str, **kwargs: object) -> dict[str, Any]:
            seen["refresh"] = {"url": url, **kwargs}
            return {
                "access_token": "refreshed-access-token",
                "expires_in": 300,
            }

    monkeypatch.setattr("authlib.integrations.httpx_client.AsyncOAuth2Client", FakeOAuth2Client)
    monkeypatch.setattr("mindroom.oauth.providers.time.time", lambda: 1000.0)

    with patch("mindroom.api.oauth.snapshot_oauth_providers", return_value={provider.id: provider}):
        with TestClient(api_app) as client:
            login_with_api_key(client)
            status_response = client.get(f"/api/oauth/{provider.id}/status?agent_name=general")

    assert status_response.status_code == 200
    assert status_response.json()["connected"] is True
    assert seen["refresh"] == {
        "url": provider.token_url,
        "refresh_token": "stored-refresh-token",
    }
    stored_credentials = _stored_oauth_credentials(provider, runtime_paths)
    assert stored_credentials is not None
    assert stored_credentials["token"] == "refreshed-access-token"
    assert stored_credentials["refresh_token"] == "stored-refresh-token"
    assert stored_credentials["expires_at"] == 1300.0


def test_status_reports_transient_refresh_failure_without_deleting_credentials(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runtime_paths = _runtime_paths(
        tmp_path,
        {
            "TEST_OAUTH_CLIENT_ID": "client-id",
            "TEST_OAUTH_CLIENT_SECRET": "client-secret",
            constants.OWNER_MATRIX_USER_ID_ENV: "@alice:example.org",
        },
    )
    api_app = _make_test_app(runtime_paths, _config_payload(worker_scope="user_agent"))
    provider = _fake_provider(
        provider_id="google_drive",
        credential_service="google_drive_oauth",
        tool_config_service="google_drive",
    )
    _publish_stored_oauth_credentials(
        provider,
        runtime_paths,
        {
            "token": "still-valid-access-token",
            "refresh_token": "stored-refresh-token",
            "token_uri": provider.token_url,
            "client_id": "client-id",
            "expires_at": 1030.0,
            "scopes": list(provider.scopes),
            "_source": "oauth",
            "_oauth_provider": provider.id,
        },
    )
    seen: dict[str, bool] = {}

    class FakeOAuth2Client:
        def __init__(self, **_kwargs: object) -> None:
            pass

        async def __aenter__(self) -> FakeOAuth2Client:
            return self

        async def __aexit__(self, *_args: object) -> None:
            return None

        def register_compliance_hook(self, _hook_type: str, _hook: object) -> None:
            return None

        async def refresh_token(self, _url: str, **_kwargs: object) -> dict[str, Any]:
            seen["refresh"] = True
            msg = "transient refresh failure"
            raise httpx2.HTTPError(msg)

    monkeypatch.setattr("authlib.integrations.httpx_client.AsyncOAuth2Client", FakeOAuth2Client)
    monkeypatch.setattr("mindroom.oauth.providers.time.time", lambda: 1000.0)

    with patch("mindroom.api.oauth.snapshot_oauth_providers", return_value={provider.id: provider}):
        with TestClient(api_app) as client:
            login_with_api_key(client)
            status_response = client.get(f"/api/oauth/{provider.id}/status?agent_name=general")

    assert status_response.status_code == 200
    assert status_response.json()["connected"] is False
    assert status_response.json()["issue"] == "temporarily_unavailable"
    assert status_response.json()["reset_required"] is False
    assert status_response.json()["has_saved_grant"] is True
    assert "transient refresh failure" not in status_response.text
    assert seen["refresh"] is True
    stored_credentials = _stored_oauth_credentials(provider, runtime_paths)
    assert stored_credentials is not None
    assert stored_credentials["token"] == "still-valid-access-token"
    assert stored_credentials["expires_at"] == 1030.0


@pytest.mark.parametrize("endpoint_changed", [False, True])
def test_status_disconnects_after_terminal_refresh_rejection(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    endpoint_changed: bool,
) -> None:
    runtime_paths = _runtime_paths(
        tmp_path,
        {
            "TEST_OAUTH_CLIENT_ID": "client-id",
            "TEST_OAUTH_CLIENT_SECRET": "client-secret",
            constants.OWNER_MATRIX_USER_ID_ENV: "@alice:example.org",
        },
    )
    api_app = _make_test_app(runtime_paths, _config_payload(worker_scope="user_agent"))
    verifier = AsyncMock(side_effect=AssertionError("Rejected credentials must not be verified"))
    provider = _fake_provider(
        provider_id="google_drive",
        credential_service="google_drive_oauth",
        tool_config_service="google_drive",
    )
    provider = replace(provider, access_verifier=verifier)
    _publish_stored_oauth_credentials(
        provider,
        runtime_paths,
        {
            "token": "expired-access-token",
            "refresh_token": "revoked-refresh-token",
            "token_uri": "https://prior.example.test/token" if endpoint_changed else provider.token_url,
            "client_id": "client-id",
            "expires_at": 900.0,
            "scopes": list(provider.scopes),
            "_source": "oauth",
            "_oauth_provider": provider.id,
        },
    )

    class FakeOAuth2Client:
        def __init__(self, **_kwargs: object) -> None:
            pass

        async def __aenter__(self) -> FakeOAuth2Client:
            return self

        async def __aexit__(self, *_args: object) -> None:
            return None

        def register_compliance_hook(self, _hook_type: str, _hook: object) -> None:
            return None

        async def refresh_token(self, url: str, **_kwargs: object) -> dict[str, Any]:
            assert not endpoint_changed  # The old binding must not be sent to any endpoint.
            request = httpx2.Request("POST", url)
            response = httpx2.Response(
                400,
                request=request,
                json={"error": " Invalid_Grant ", "error_description": "refresh grant rejected"},
            )
            message = "refresh rejected"
            raise httpx2.HTTPStatusError(message, request=request, response=response)

    monkeypatch.setattr("authlib.integrations.httpx_client.AsyncOAuth2Client", FakeOAuth2Client)
    monkeypatch.setattr("mindroom.oauth.providers.time.time", lambda: 1000.0)

    with patch("mindroom.api.oauth.snapshot_oauth_providers", return_value={provider.id: provider}):
        with TestClient(api_app) as client:
            login_with_api_key(client)
            status_response = client.get(f"/api/oauth/{provider.id}/status?agent_name=general")

    assert status_response.status_code == 200
    assert status_response.json()["connected"] is False
    assert status_response.json()["issue"] == "reauth_required"
    assert status_response.json()["reset_required"] is False
    assert status_response.json()["has_saved_grant"] is False
    assert _stored_oauth_credentials(provider, runtime_paths) is None
    verifier.assert_not_awaited()


def test_status_does_not_refresh_credentials_missing_required_scopes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runtime_paths = _runtime_paths(
        tmp_path,
        {
            "TEST_OAUTH_CLIENT_ID": "client-id",
            "TEST_OAUTH_CLIENT_SECRET": "client-secret",
            constants.OWNER_MATRIX_USER_ID_ENV: "@alice:example.org",
        },
    )
    api_app = _make_test_app(runtime_paths, _config_payload(worker_scope="user_agent"))
    provider = _fake_provider()
    _publish_stored_oauth_credentials(
        provider,
        runtime_paths,
        {
            "token": "expired-access-token",
            "refresh_token": "stored-refresh-token",
            "client_id": "client-id",
            "expires_at": 900.0,
            "scopes": ["different.scope"],
            "_source": "oauth",
            "_oauth_provider": provider.id,
        },
    )
    seen: dict[str, bool] = {}

    class FakeOAuth2Client:
        def __init__(self, **_kwargs: object) -> None:
            seen["created"] = True

        async def __aenter__(self) -> FakeOAuth2Client:
            return self

        async def __aexit__(self, *_args: object) -> None:
            return None

        def register_compliance_hook(self, _hook_type: str, _hook: object) -> None:
            return None

        async def refresh_token(self, _url: str, **_kwargs: object) -> dict[str, Any]:
            return {
                "access_token": "refreshed-access-token",
                "expires_in": 300,
            }

    monkeypatch.setattr("authlib.integrations.httpx_client.AsyncOAuth2Client", FakeOAuth2Client)
    monkeypatch.setattr("mindroom.oauth.providers.time.time", lambda: 1000.0)

    with patch("mindroom.api.oauth.snapshot_oauth_providers", return_value={provider.id: provider}):
        with TestClient(api_app) as client:
            login_with_api_key(client)
            status_response = client.get(f"/api/oauth/{provider.id}/status?agent_name=general")

    assert status_response.status_code == 200
    assert status_response.json()["connected"] is False
    assert "created" not in seen
    stored_credentials = _stored_oauth_credentials(provider, runtime_paths)
    assert stored_credentials is not None
    assert stored_credentials["token"] == "expired-access-token"
    assert stored_credentials["scopes"] == ["different.scope"]


def test_oauth_credentials_usable_rejects_refresh_only_without_expiry(tmp_path: Path) -> None:
    runtime_paths = _runtime_paths(
        tmp_path,
        {"TEST_OAUTH_CLIENT_ID": "client-id", "TEST_OAUTH_CLIENT_SECRET": "client-secret"},
    )
    provider = _fake_provider()

    assert (
        oauth_lifecycle.oauth_credentials_usable(
            provider,
            runtime_paths,
            {
                "refresh_token": "stored-refresh-token",
                "scopes": list(provider.scopes),
                "_source": "oauth",
                "_oauth_provider": provider.id,
            },
        )
        is False
    )


@pytest.mark.parametrize(("service_account", "reconnect_to_enable"), [(False, ["Test filters"]), (True, [])])
def test_status_keeps_a_grant_without_optional_scopes_connected_and_names_what_it_lacks(
    tmp_path: Path,
    service_account: bool,
    reconnect_to_enable: list[str],
) -> None:
    """A reconnect cannot add a scope while a service account serves the provider, so status names none then."""
    runtime_paths = _runtime_paths(
        tmp_path,
        {
            "TEST_OAUTH_CLIENT_ID": "client-id",
            "TEST_OAUTH_CLIENT_SECRET": "client-secret",
            constants.OWNER_MATRIX_USER_ID_ENV: "@alice:example.org",
        },
    )
    api_app = _make_test_app(runtime_paths, _config_payload(worker_scope="user_agent"))
    provider = replace(
        _fake_provider(scopes=("scope.read", "scope.filters")),
        optional_scopes={"scope.filters": "Test filters"},
    )
    _publish_stored_oauth_credentials(
        provider,
        runtime_paths,
        {
            "client_id": "client-id",
            "token": "stored-token",
            "refresh_token": "stored-refresh-token",
            "expires_at": time.time() + 3600,
            "scopes": ["scope.read"],
            "_source": "oauth",
            "_oauth_provider": provider.id,
        },
    )

    with (
        patch("mindroom.api.oauth.snapshot_oauth_providers", return_value={provider.id: provider}),
        patch("mindroom.api.oauth.oauth_provider_service_account_configured", return_value=service_account),
        TestClient(api_app) as client,
    ):
        login_with_api_key(client)
        status_response = client.get(f"/api/oauth/{provider.id}/status?agent_name=general")

    assert status_response.status_code == 200
    assert status_response.json()["connected"] is True
    assert status_response.json()["reconnect_to_enable"] == reconnect_to_enable


def test_status_rejects_refresh_only_credentials_without_expiry(tmp_path: Path) -> None:
    runtime_paths = _runtime_paths(
        tmp_path,
        {
            "TEST_OAUTH_CLIENT_ID": "client-id",
            "TEST_OAUTH_CLIENT_SECRET": "client-secret",
            constants.OWNER_MATRIX_USER_ID_ENV: "@alice:example.org",
        },
    )
    api_app = _make_test_app(runtime_paths, _config_payload(worker_scope="user_agent"))
    provider = _fake_provider()
    _publish_stored_oauth_credentials(
        provider,
        runtime_paths,
        {
            "client_id": "client-id",
            "refresh_token": "stored-refresh-token",
            "scopes": list(provider.scopes),
            "_source": "oauth",
            "_oauth_provider": provider.id,
        },
    )

    with patch("mindroom.api.oauth.snapshot_oauth_providers", return_value={provider.id: provider}):
        with TestClient(api_app) as client:
            login_with_api_key(client)
            status_response = client.get(f"/api/oauth/{provider.id}/status?agent_name=general")

    assert status_response.status_code == 200
    assert status_response.json()["connected"] is False


def test_oauth_credentials_usable_accepts_access_token_without_expiry(tmp_path: Path) -> None:
    runtime_paths = _runtime_paths(
        tmp_path,
        {"TEST_OAUTH_CLIENT_ID": "client-id", "TEST_OAUTH_CLIENT_SECRET": "client-secret"},
    )
    provider = _fake_provider()

    assert oauth_lifecycle.oauth_credentials_usable(
        provider,
        runtime_paths,
        {
            "token": "stored-token",
            "client_id": "client-id",
            "scopes": list(provider.scopes),
            "_source": "oauth",
            "_oauth_provider": provider.id,
        },
    )


def test_oauth_credentials_usable_rejects_missing_client_id(tmp_path: Path) -> None:
    runtime_paths = _runtime_paths(
        tmp_path,
        {"TEST_OAUTH_CLIENT_ID": "client-id", "TEST_OAUTH_CLIENT_SECRET": "client-secret"},
    )
    provider = _fake_provider()

    assert (
        oauth_lifecycle.oauth_credentials_usable(
            provider,
            runtime_paths,
            {
                "token": "stored-token",
                "scopes": list(provider.scopes),
                "_source": "oauth",
                "_oauth_provider": provider.id,
            },
        )
        is False
    )


def test_oauth_credentials_usable_rejects_mismatched_client_id(tmp_path: Path) -> None:
    runtime_paths = _runtime_paths(
        tmp_path,
        {"TEST_OAUTH_CLIENT_ID": "new-client-id", "TEST_OAUTH_CLIENT_SECRET": "client-secret"},
    )
    provider = _fake_provider()

    assert (
        oauth_lifecycle.oauth_credentials_usable(
            provider,
            runtime_paths,
            {
                "token": "stored-token",
                "client_id": "old-client-id",
                "scopes": list(provider.scopes),
                "_source": "oauth",
                "_oauth_provider": provider.id,
            },
        )
        is False
    )


def test_oauth_credentials_usable_accepts_expired_access_token_with_refresh(tmp_path: Path) -> None:
    runtime_paths = _runtime_paths(
        tmp_path,
        {"TEST_OAUTH_CLIENT_ID": "client-id", "TEST_OAUTH_CLIENT_SECRET": "client-secret"},
    )
    provider = _fake_provider()

    assert oauth_lifecycle.oauth_credentials_usable(
        provider,
        runtime_paths,
        {
            "token": "expired-access-token",
            "refresh_token": "stored-refresh-token",
            "client_id": "client-id",
            "expires_at": 1.0,
            "scopes": list(provider.scopes),
            "_source": "oauth",
            "_oauth_provider": provider.id,
        },
    )


def test_status_rejects_refresh_token_without_required_scopes(tmp_path: Path) -> None:
    runtime_paths = _runtime_paths(
        tmp_path,
        {
            "TEST_OAUTH_CLIENT_ID": "client-id",
            "TEST_OAUTH_CLIENT_SECRET": "client-secret",
            constants.OWNER_MATRIX_USER_ID_ENV: "@alice:example.org",
        },
    )
    api_app = _make_test_app(runtime_paths, _config_payload(worker_scope="user_agent"))
    provider = _fake_provider()
    _publish_stored_oauth_credentials(
        provider,
        runtime_paths,
        {
            "client_id": "client-id",
            "token": "stored-token",
            "refresh_token": "stored-refresh-token",
            "scopes": ["different.scope"],
            "_source": "oauth",
            "_oauth_provider": provider.id,
        },
    )

    with patch("mindroom.api.oauth.snapshot_oauth_providers", return_value={provider.id: provider}):
        with TestClient(api_app) as client:
            login_with_api_key(client)
            status_response = client.get(f"/api/oauth/{provider.id}/status?agent_name=general")

    assert status_response.status_code == 200
    assert status_response.json()["has_client_config"] is True
    assert status_response.json()["connected"] is False


def test_status_rejects_stored_oauth_token_disallowed_by_new_identity_policy(tmp_path: Path) -> None:
    runtime_paths = _runtime_paths(
        tmp_path,
        {
            "TEST_OAUTH_CLIENT_ID": "client-id",
            "TEST_OAUTH_CLIENT_SECRET": "client-secret",
            constants.OWNER_MATRIX_USER_ID_ENV: "@alice:example.org",
        },
    )
    api_app = _make_test_app(runtime_paths, _config_payload(worker_scope="user_agent"))
    provider = _fake_provider(allowed_email_domains=("example.com",))
    _publish_stored_oauth_credentials(
        provider,
        runtime_paths,
        {
            "client_id": "client-id",
            "token": "stored-token",
            "scopes": list(provider.scopes),
            "_source": "oauth",
            "_oauth_provider": provider.id,
            "_oauth_claims": {"email": "alice@blocked.example", "email_verified": True},
            "_oauth_claims_verified": True,
        },
    )

    with patch("mindroom.api.oauth.snapshot_oauth_providers", return_value={provider.id: provider}):
        with TestClient(api_app) as client:
            login_with_api_key(client)
            status_response = client.get(f"/api/oauth/{provider.id}/status?agent_name=general")

    assert status_response.status_code == 200
    assert status_response.json()["connected"] is False


def test_status_rejects_stored_oauth_token_unverified_claim_summary(tmp_path: Path) -> None:
    runtime_paths = _runtime_paths(
        tmp_path,
        {
            "TEST_OAUTH_CLIENT_ID": "client-id",
            "TEST_OAUTH_CLIENT_SECRET": "client-secret",
            constants.OWNER_MATRIX_USER_ID_ENV: "@alice:example.org",
        },
    )
    api_app = _make_test_app(runtime_paths, _config_payload(worker_scope="user_agent"))
    provider = _fake_provider(allowed_email_domains=("example.com",))
    _publish_stored_oauth_credentials(
        provider,
        runtime_paths,
        {
            "client_id": "client-id",
            "token": "stored-token",
            "scopes": list(provider.scopes),
            "_source": "oauth",
            "_oauth_provider": provider.id,
            "_oauth_claims": {"email": "alice@example.com", "email_verified": True},
        },
    )

    with patch("mindroom.api.oauth.snapshot_oauth_providers", return_value={provider.id: provider}):
        with TestClient(api_app) as client:
            login_with_api_key(client)
            status_response = client.get(f"/api/oauth/{provider.id}/status?agent_name=general")

    assert status_response.status_code == 200
    assert status_response.json()["connected"] is False


def test_status_rejects_stored_oauth_token_missing_claims_when_identity_policy_configured(tmp_path: Path) -> None:
    runtime_paths = _runtime_paths(
        tmp_path,
        {
            "TEST_OAUTH_CLIENT_ID": "client-id",
            "TEST_OAUTH_CLIENT_SECRET": "client-secret",
            constants.OWNER_MATRIX_USER_ID_ENV: "@alice:example.org",
        },
    )
    api_app = _make_test_app(runtime_paths, _config_payload(worker_scope="user_agent"))
    provider = _fake_provider(allowed_email_domains=("example.com",))
    _publish_stored_oauth_credentials(
        provider,
        runtime_paths,
        {
            "client_id": "client-id",
            "token": "stored-token",
            "scopes": list(provider.scopes),
            "_source": "oauth",
            "_oauth_provider": provider.id,
        },
    )

    with patch("mindroom.api.oauth.snapshot_oauth_providers", return_value={provider.id: provider}):
        with TestClient(api_app) as client:
            login_with_api_key(client)
            status_response = client.get(f"/api/oauth/{provider.id}/status?agent_name=general")

    assert status_response.status_code == 200
    assert status_response.json()["connected"] is False


def test_required_scope_check_accepts_google_scope_supersets() -> None:
    calendar_provider = _fake_provider(
        scopes=(
            "https://www.googleapis.com/auth/calendar.events",
            "https://www.googleapis.com/auth/calendar.calendarlist.readonly",
            "https://www.googleapis.com/auth/calendar.freebusy",
            "https://www.googleapis.com/auth/calendar.settings.readonly",
        ),
    )
    gmail_provider = _fake_provider(
        scopes=(
            "https://www.googleapis.com/auth/gmail.readonly",
            "https://www.googleapis.com/auth/gmail.compose",
        ),
    )
    drive_provider = _fake_provider(scopes=("https://www.googleapis.com/auth/drive.file",))
    sheets_provider = _fake_provider(scopes=("https://www.googleapis.com/auth/spreadsheets.readonly",))

    assert oauth_lifecycle.oauth_credentials_have_required_scopes(
        calendar_provider,
        {"scopes": ["https://www.googleapis.com/auth/calendar"]},
    )
    assert oauth_lifecycle.oauth_credentials_have_required_scopes(
        gmail_provider,
        {"scope": "https://www.googleapis.com/auth/gmail.modify"},
    )
    assert oauth_lifecycle.oauth_credentials_have_required_scopes(
        drive_provider,
        {"scopes": ["https://www.googleapis.com/auth/drive"]},
    )
    assert oauth_lifecycle.oauth_credentials_have_required_scopes(
        sheets_provider,
        {"scope": "https://www.googleapis.com/auth/spreadsheets"},
    )


def test_required_scope_check_accepts_refresh_token_for_offline_access() -> None:
    provider = _fake_provider(scopes=("scope.read", "offline_access"))

    assert oauth_lifecycle.oauth_credentials_have_required_scopes(
        provider,
        {"scopes": ["scope.read"], "refresh_token": "refresh-token"},
    )
    assert not oauth_lifecycle.oauth_credentials_have_required_scopes(
        provider,
        {"scopes": ["scope.read"]},
    )
    assert not oauth_lifecycle.oauth_credentials_have_required_scopes(
        provider,
        {"refresh_token": "refresh-token"},
    )
    assert not oauth_lifecycle.oauth_credentials_have_required_scopes(
        provider,
        {"scopes": ["scope.read"], "refresh_token": ""},
    )


def test_oauth_routes_never_take_another_credential_service() -> None:
    """Only Agent Keys stores a service's own account under another name; the tools' OAuth routes cannot ask for one."""
    routes = {
        route.path: route
        for route in iter_route_contexts(main.app.routes)
        if isinstance(route.original_route, APIRoute)
    }
    for action in ("connect", "disconnect", "status"):
        route = routes[f"/api/oauth/{{provider_id}}/{action}"]
        allowed = {"agent_name", "include_optional_scopes"} if action == "connect" else {"agent_name"}
        assert {param.name for param in route.dependant.query_params} == allowed


@pytest.mark.parametrize(
    ("method", "path"),
    [
        ("POST", "/api/oauth/google_drive/connect?agent_name=general"),
        ("GET", "/api/oauth/google_drive/status?agent_name=general"),
        ("POST", "/api/oauth/google_drive/disconnect?agent_name=general"),
        ("GET", "/api/oauth/google_drive/success"),
    ],
)
def test_dashboard_oauth_routes_refuse_an_unauthenticated_request(tmp_path: Path, method: str, path: str) -> None:
    """The routes authenticate through their dependency; the operations they call authenticate nothing."""
    runtime_paths = _runtime_paths(tmp_path)
    api_app = _make_test_app(runtime_paths, _config_payload())

    with TestClient(api_app) as client:
        response = client.request(method, path, headers={"Origin": str(client.base_url).rstrip("/")})

    assert response.status_code == 401


_RELAY_URL = "https://api.mindroom.chat/oauth/google"
_RELAY_ORIGIN = "https://12.mindroom.chat"


def _relay_paths(tmp_path: Path, *, omit: tuple[str, ...] = (), **overrides: str) -> constants.RuntimePaths:
    process_env = {
        constants.OWNER_MATRIX_USER_ID_ENV: "@alice:example.org",
        "CUSTOMER_ID": "12",
        "MINDROOM_PLATFORM_GOOGLE_OAUTH_URL": _RELAY_URL,
        "MINDROOM_PLATFORM_SSO_SECRET": "test-sso-secret",
        "MINDROOM_PUBLIC_URL": _RELAY_ORIGIN,
        **overrides,
    }
    return _runtime_paths(tmp_path, {key: value for key, value in process_env.items() if key not in omit})


def _mock_relay_transport(monkeypatch: pytest.MonkeyPatch, handler: Callable[[Request], Response]) -> None:
    transport = MockTransport(handler)
    monkeypatch.setattr(
        "mindroom.oauth.google_platform_relay.httpx.AsyncClient",
        lambda **kw: AsyncClient(transport=transport, **kw),
    )


def _drive_relay_metadata(request: Request) -> Response:
    assert str(request.url) == f"{_RELAY_URL}/client"
    return Response(200, json={"client_id": "relay-client", "allowed_providers": ["google_drive"]})


def test_relay_status_refreshes_with_stale_metadata_and_preserves_grant_during_stop(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Status uses the cached client, and a temporary refresh denial never drops the saved grant."""
    paths = _relay_paths(tmp_path)
    provider = google_oauth_provider("google_drive")
    manager = get_runtime_credentials_manager(paths)
    token_url = f"{_RELAY_URL}/token"
    refresh_token = "mr1r.saved-grant"
    stopped = True

    def refresh(request: httpx2.Request) -> httpx2.Response:
        assert (request.method, str(request.url)) == ("POST", token_url)
        assert parse_qs(request.content.decode())["refresh_token"] == [refresh_token]
        if stopped:
            return httpx2.Response(503, json={"error": "temporarily_unavailable"})
        return httpx2.Response(200, json={"access_token": "refreshed-access", "expires_in": 3600})

    def unexpected_metadata(_request: Request) -> Response:
        msg = "Status must not fetch relay metadata"
        raise AssertionError(msg)

    real_client = authlib_httpx_client.AsyncOAuth2Client
    monkeypatch.setattr(
        authlib_httpx_client,
        "AsyncOAuth2Client",
        lambda **kwargs: real_client(transport=httpx2.MockTransport(refresh), **kwargs),
    )
    monkeypatch.setattr("mindroom.oauth.google_platform_relay._metadata_retry_after", {})
    _mock_relay_transport(monkeypatch, _drive_relay_metadata)
    with TestClient(_make_test_app(paths, _config_payload()), base_url=_RELAY_ORIGIN) as client:
        login_with_api_key(client)
        connect = client.get("/api/oauth/google_drive/authorize?agent_name=general", follow_redirects=False)
        assert connect.status_code == 307, connect.text
        cached = manager.load_credentials("google_oauth_client")
        assert cached is not None
        cached[_GOOGLE_PROVISIONED_CLIENT_FETCHED_AT_KEY] = 1.0
        manager.save_credentials("google_oauth_client", cached)
        _mock_relay_transport(monkeypatch, unexpected_metadata)
        _publish_stored_oauth_credentials(
            provider,
            paths,
            {
                "client_id": "relay-client",
                "token": "expired-access",
                "refresh_token": refresh_token,
                "token_uri": token_url,
                "scopes": list(provider.scopes),
                "expires_at": 1.0,
                "_oauth_claims": {"sub": "google-account"},
                "_oauth_claims_verified": True,
            },
        )
        before = _stored_oauth_credentials(provider, paths)
        assert before is not None
        status_path = "/api/oauth/google_drive/status?agent_name=general"
        denied = client.get(status_path)
        assert denied.status_code == 200, denied.text
        assert denied.json()["issue"] == "temporarily_unavailable"
        assert denied.json()["has_saved_grant"] is True
        assert _stored_oauth_credentials(provider, paths) == before

        stopped = False
        resumed = client.get(status_path)
        assert resumed.status_code == 200, resumed.text
        assert resumed.json()["connected"] is True

    assert manager.load_credentials("google_oauth_client") == cached
    after = _stored_oauth_credentials(provider, paths)
    assert after is not None
    assert after["token"] == "refreshed-access"
    assert after["refresh_token"] == refresh_token


@pytest.mark.parametrize(
    ("public_url", "hostname", "expected"),
    [
        (_RELAY_ORIGIN, "12.mindroom.chat", 307),
        (_RELAY_ORIGIN, "34.mindroom.chat", 503),
        (None, "12.mindroom.chat", 503),
    ],
)
def test_relay_connect_admits_only_the_configured_public_host(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    public_url: str | None,
    hostname: str,
    expected: int,
) -> None:
    """A platform relay is not a blanket exemption for provisioned clients on remote hosts."""
    paths = (
        _relay_paths(tmp_path, MINDROOM_PUBLIC_URL=public_url)
        if public_url is not None
        else _relay_paths(tmp_path, omit=("MINDROOM_PUBLIC_URL",))
    )
    api_app = _make_test_app(paths, _config_payload())
    _mock_relay_transport(monkeypatch, _drive_relay_metadata)
    with TestClient(api_app, base_url=f"https://{hostname}") as client:
        login_with_api_key(client)
        response = client.get("/api/oauth/google_drive/authorize?agent_name=general", follow_redirects=False)
    assert response.status_code == expected, response.text
    if expected == 503:
        assert "Open MindRoom at its configured MINDROOM_PUBLIC_URL" in _error_detail(response)
    if expected == 307:
        assert parse_qs(urlparse(response.headers["location"]).query)["redirect_uri"] == [f"{_RELAY_URL}/callback"]


@pytest.mark.parametrize(
    ("omit", "origin"),
    [((), "https://34.mindroom.chat"), (("MINDROOM_PUBLIC_URL",), _RELAY_ORIGIN)],
    ids=["wrong-host", "no-public-url"],
)
def test_relay_status_does_not_offer_a_cached_client_on_the_wrong_host(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    omit: tuple[str, ...],
    origin: str,
) -> None:
    """A client cached by Connect is only offered on a remote host that can receive the callback."""
    _mock_relay_transport(monkeypatch, _drive_relay_metadata)
    paths = _relay_paths(tmp_path)
    with TestClient(_make_test_app(paths, _config_payload()), base_url=_RELAY_ORIGIN) as client:
        login_with_api_key(client)
        connect = client.get("/api/oauth/google_drive/authorize?agent_name=general", follow_redirects=False)
        assert connect.status_code == 307, connect.text
        assert client.get("/api/oauth/google_drive/status").json()["has_client_config"] is True

    paths = _relay_paths(tmp_path, omit=omit)
    with TestClient(_make_test_app(paths, _config_payload()), base_url=origin) as client:
        login_with_api_key(client)
        status = client.get("/api/oauth/google_drive/status")
        assert status.status_code == 200, status.text
        assert status.json()["has_client_config"] is False
        assert status.json()["can_provision_client"] is False


@pytest.mark.parametrize("problem", ["disabled", "network", "missing_sso_secret", "missing_customer_id"])
def test_relay_status_offers_client_setup_when_bootstrap_is_unavailable(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    problem: str,
) -> None:
    """Only Connect tries fetching relay metadata; status can offer it without an up-front network call."""
    omitted_keys = {"missing_customer_id": "CUSTOMER_ID", "missing_sso_secret": "MINDROOM_PLATFORM_SSO_SECRET"}
    runtime_paths = _relay_paths(tmp_path, omit=(omitted_keys[problem],) if problem in omitted_keys else ())
    payload = _config_payload()
    payload["agents"]["general"]["tools"] = ["google_calendar"]
    api_app = _make_test_app(runtime_paths, payload)
    requests: list[Request] = []

    def metadata_unavailable(request: Request) -> Response:
        requests.append(request)
        assert str(request.url) == f"{_RELAY_URL}/client"
        if problem == "network":
            msg = "relay unavailable"
            raise ConnectError(msg, request=request)
        return Response(503)

    monkeypatch.setattr("mindroom.oauth.google_platform_relay._metadata_retry_after", {})
    _mock_relay_transport(monkeypatch, metadata_unavailable)
    with TestClient(api_app, base_url=_RELAY_ORIGIN) as client:
        login_with_api_key(client)
        response = client.get("/api/oauth/google_calendar/status")
        assert response.status_code == 200, response.text
        assert response.json()["has_client_config"] is False
        assert response.json()["can_provision_client"] is (not problem.startswith("missing_"))
        assert response.json()["client_config_service"] == "google_calendar_oauth_client"
        assert not requests
        connect = client.get("/api/oauth/google_calendar/authorize?agent_name=general", follow_redirects=False)

    assert connect.status_code == 503, connect.text
    assert get_runtime_credentials_manager(runtime_paths).load_credentials("google_oauth_client") is None
    assert len(requests) == (0 if problem.startswith("missing_") else 1)


@pytest.mark.parametrize(
    ("provider_id", "tool", "relay_allowed"),
    [
        ("google_sheets", "google_sheets", True),
        ("google_gmail", "gmail", False),
        ("google_drive", "google_drive", False),
        ("google_cloud", "google_bigquery", False),
    ],
)
def test_custom_google_client_setup_does_not_replace_the_shared_relay(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    provider_id: str,
    tool: str,
    *,
    relay_allowed: bool,
) -> None:
    """A custom client must not disconnect another provider using the relay, even if both are allowlisted."""
    paths = _relay_paths(tmp_path)
    payload = _config_payload()
    payload["agents"]["general"]["tools"] = [tool, "google_calendar"]
    api_app = _make_test_app(paths, payload)
    api_app.include_router(credentials_router, dependencies=[Depends(auth.verify_user)])
    calendar_provider = google_oauth_provider("google_calendar")
    allowed_providers = [calendar_provider.id, provider_id] if relay_allowed else [calendar_provider.id]

    def metadata(request: Request) -> Response:
        assert str(request.url) == f"{_RELAY_URL}/client"
        return Response(200, json={"client_id": "relay-client", "allowed_providers": allowed_providers})

    _mock_relay_transport(monkeypatch, metadata)
    with TestClient(api_app, base_url=_RELAY_ORIGIN) as client:
        login_with_api_key(client)
        authorize_calendar = "/api/oauth/google_calendar/authorize?agent_name=general"
        calendar = client.get(authorize_calendar, follow_redirects=False)
        assert calendar.status_code == 307, calendar.text
        _publish_stored_oauth_credentials(
            calendar_provider,
            paths,
            {
                "client_id": "relay-client",
                "token": "saved-calendar-access",
                "token_uri": f"{_RELAY_URL}/token",
                "scopes": list(calendar_provider.scopes),
            },
        )
        calendar_status_path = "/api/oauth/google_calendar/status?agent_name=general"
        assert client.get(calendar_status_path).json()["connected"] is True
        status_path = f"/api/oauth/{provider_id}/status"
        status = client.get(status_path)
        assert status.status_code == 200, status.text
        assert status.json()["has_client_config"] is relay_allowed
        assert status.json()["can_provision_client"] is False
        service = status.json()["client_config_service"]
        saved = client.post(
            f"/api/credentials/{service}",
            json={"credentials": {"client_id": "custom-client", "client_secret": "custom-secret"}},
        )
        assert saved.status_code == 200, saved.text
        assert client.get(calendar_status_path).json()["connected"] is True
        assert service == f"{provider_id}_oauth_client"
        assert status.json()["client_config_redirect_uri_supported"] is True
        assert client.get(status_path).json()["has_custom_client_config"] is True
        custom = client.get(f"/api/oauth/{provider_id}/authorize?agent_name=general", follow_redirects=False)
        assert custom.status_code == 307, custom.text
        custom_params = parse_qs(urlparse(custom.headers["location"]).query)
        assert custom_params["client_id"] == ["custom-client"]
        assert custom_params["redirect_uri"] == [f"{_RELAY_ORIGIN}/api/oauth/{provider_id}/callback"]
        calendar = client.get(authorize_calendar, follow_redirects=False)

    assert calendar.status_code == 307, calendar.text
    params = parse_qs(urlparse(calendar.headers["location"]).query)
    assert params["client_id"] == ["relay-client"]
    assert params["redirect_uri"] == [f"{_RELAY_URL}/callback"]
