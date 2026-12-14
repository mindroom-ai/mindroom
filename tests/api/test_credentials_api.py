"""Tests for the credentials API endpoints."""

from collections.abc import Generator
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import Request
from fastapi.testclient import TestClient

import mindroom.credentials.manager as credential_runtime
from mindroom import constants
from mindroom.api import config_lifecycle, credentials, credentials_oauth_policy, credentials_target, main
from mindroom.api.auth_user import AuthSource, AuthUser, bind_request_auth_user
from mindroom.api.main import app, initialize_api_app
from mindroom.config.main import Config
from mindroom.credentials.manager import get_runtime_credentials_manager
from mindroom.credentials.policy import RUNTIME_BOOTSTRAPPED_CLIENT_CONFIG_KEY
from mindroom.credentials.sync import get_embedder_api_key
from mindroom.mcp.config import MCPServerConfig
from mindroom.mcp.oauth import mcp_oauth_provider
from mindroom.oauth.providers import OAuthProvider
from mindroom.tool_system.worker_routing import (
    ToolExecutionIdentity,
    WorkerScope,
    resolve_worker_key,
    resolve_worker_target,
)
from tests.api.conftest import publish_api_config, trusted_upstream_headers, use_trusted_upstream_runtime
from tests.desktop_roster_helpers import disconnect_test_computer, seed_desktop_document
from tests.runtime_fakes import bind_test_embedded_runtime


def _config_with_worker_scope(
    worker_scope: str | None,
    *,
    administrators: list[str] | None = None,
    credential_managers: list[str] | None = None,
    private_per: str | None = None,
    worker_grantable_credentials: list[str] | None = None,
) -> Config:
    payload: dict[str, object] = {
        "models": {"default": {"provider": "openai", "id": "gpt-5.6-luna"}},
        "administrators": administrators if administrators is not None else ["@alice:example.org"],
        "agents": {
            "general": {
                "display_name": "General",
                "role": "test",
                "tools": ["calculator"],
                "instructions": ["hi"],
                "rooms": ["lobby"],
                "credential_managers": (
                    credential_managers if credential_managers is not None else ["@alice:example.org"]
                ),
                **({"private": {"per": private_per}} if private_per is not None else {}),
            },
        },
        "defaults": {
            "markdown": True,
            "worker_grantable_credentials": worker_grantable_credentials,
        },
    }
    config = Config.model_validate(payload)
    if private_per is None:
        config.agents["general"].worker_scope = worker_scope
    return config


@pytest.fixture
def client(tmp_path: Path) -> TestClient:
    """Create a test client for the API."""
    initialize_api_app(
        app,
        constants.resolve_primary_runtime_paths(
            config_path=tmp_path / "config.yaml",
            storage_path=tmp_path / "mindroom_data",
            process_env={constants.OWNER_MATRIX_USER_ID_ENV: "@alice:example.org"},
        ),
    )
    bind_test_embedded_runtime(app)
    publish_api_config(app, _config_with_worker_scope(None))
    return TestClient(app, base_url="http://localhost")


@pytest.fixture
def mock_credentials_manager() -> Generator[MagicMock]:
    """Mock the credentials manager."""
    with patch("mindroom.api.credentials_target.get_runtime_credentials_manager") as mock:
        mock_manager = MagicMock()
        mock.return_value = mock_manager
        yield mock_manager


class TestCredentialsAPI:
    """Test the credentials API endpoints."""

    def test_set_credentials_endpoint(
        self,
        client: TestClient,
        mock_credentials_manager: MagicMock,
    ) -> None:
        """Test setting multiple credentials for a service."""
        response = client.post(
            "/api/credentials/email",
            json={
                "credentials": {
                    "SMTP_HOST": "smtp.example.com",
                    "SMTP_PORT": "587",
                    "SMTP_USERNAME": "user@example.com",
                    "SMTP_PASSWORD": "secret",
                },
            },
        )

        assert response.status_code == 200
        assert response.json() == {
            "status": "success",
            "service": "email",
            "message": "Credentials saved for email",
        }

        # Verify the manager was called correctly (includes _source: ui)
        mock_credentials_manager.save_credentials.assert_called_once_with(
            "email",
            {
                "SMTP_HOST": "smtp.example.com",
                "SMTP_PORT": "587",
                "SMTP_USERNAME": "user@example.com",
                "SMTP_PASSWORD": "secret",
                "_source": "ui",
            },
        )

    def test_set_api_key_endpoint(
        self,
        client: TestClient,
        mock_credentials_manager: MagicMock,
    ) -> None:
        """Test setting a single API key."""
        mock_credentials_manager.load_credentials.return_value = None

        response = client.post(
            "/api/credentials/openai/api-key",
            json={
                "service": "openai",
                "api_key": "sk-test123",
                "key_name": "api_key",
            },
        )

        assert response.status_code == 200
        assert response.json() == {
            "status": "success",
            "service": "openai",
            "message": "API key set for openai",
        }

        mock_credentials_manager.save_credentials.assert_called_once_with(
            "openai",
            {"api_key": "sk-test123", "_source": "ui"},
        )

    def test_set_credentials_returns_400_when_store_refuses_write(
        self,
        client: TestClient,
        mock_credentials_manager: MagicMock,
    ) -> None:
        """Credential store fail-closed write errors should be actionable dashboard errors."""
        mock_credentials_manager.load_credentials.return_value = None
        mock_credentials_manager.save_credentials.side_effect = ValueError(
            "Stored credentials for openai could not be loaded; refusing to overwrite",
        )

        response = client.post(
            "/api/credentials/openai",
            json={"credentials": {"api_key": "new-key"}},
        )

        assert response.status_code == 400
        assert response.json()["detail"] == "Stored credentials for openai could not be loaded; refusing to overwrite"

    def test_set_api_key_returns_400_when_store_refuses_write(
        self,
        client: TestClient,
        mock_credentials_manager: MagicMock,
    ) -> None:
        """API key helper should translate credential store write refusal to HTTP 400."""
        mock_credentials_manager.load_credentials.return_value = None
        mock_credentials_manager.save_credentials.side_effect = ValueError(
            "Stored credentials for openai could not be loaded; refusing to overwrite",
        )

        response = client.post(
            "/api/credentials/openai/api-key",
            json={
                "service": "openai",
                "api_key": "new-key",
                "key_name": "api_key",
            },
        )

        assert response.status_code == 400
        assert response.json()["detail"] == "Stored credentials for openai could not be loaded; refusing to overwrite"

    def test_copy_credentials_returns_400_when_store_refuses_write(
        self,
        client: TestClient,
        mock_credentials_manager: MagicMock,
    ) -> None:
        """Credential copy should use the same dashboard write error boundary."""
        mock_credentials_manager.load_credentials.side_effect = [
            {"api_key": "source-key", "_source": "ui"},
            None,
        ]
        mock_credentials_manager.save_credentials.side_effect = ValueError(
            "Stored credentials for destination could not be loaded; refusing to overwrite",
        )

        response = client.post("/api/credentials/destination/copy-from/source")

        assert response.status_code == 400
        assert (
            response.json()["detail"] == "Stored credentials for destination could not be loaded; refusing to overwrite"
        )

    def test_rejects_raw_worker_key_query_param(
        self,
        client: TestClient,
    ) -> None:
        """Dashboard credential API should not accept raw worker_key targeting."""
        response = client.post(
            "/api/credentials/openai/api-key?worker_key=worker-a",
            json={
                "service": "openai",
                "api_key": "sk-test123",
                "key_name": "api_key",
            },
        )

        assert response.status_code == 400
        assert "worker_key" in response.json()["detail"]

    def test_agent_name_rejects_user_scope(
        self,
        client: TestClient,
    ) -> None:
        """Dashboard credential management should reject user-scoped agents."""
        config = _config_with_worker_scope("user")
        publish_api_config(client.app, config)
        response = client.get("/api/credentials/openai/api-key?agent_name=general")

        assert response.status_code == 400
        assert "worker_scope=user" in response.json()["detail"]

    def test_agent_name_rejects_user_agent_scope(
        self,
        client: TestClient,
    ) -> None:
        """Dashboard credential management should reject user-agent scoped agents."""
        config = _config_with_worker_scope("user_agent")
        publish_api_config(client.app, config)
        response = client.get("/api/credentials/openai/api-key?agent_name=general")

        assert response.status_code == 400
        assert "worker_scope=user_agent" in response.json()["detail"]

    def test_shared_agent_name_uses_customer_id_for_worker_tenant(
        self,
        client: TestClient,
        mock_credentials_manager: MagicMock,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Dashboard worker targeting must use the same tenant identity as runtime routing."""
        config = _config_with_worker_scope("shared")
        worker_manager = MagicMock()
        worker_manager.load_credentials.return_value = {
            "api_key": "sk-worker-scope",
            "_source": "ui",
        }
        mock_credentials_manager.for_worker.return_value = worker_manager
        monkeypatch.setenv("CUSTOMER_ID", "tenant-123")
        monkeypatch.setenv("ACCOUNT_ID", "account-456")
        runtime_paths = main._app_runtime_paths(client.app)
        main.initialize_api_app(
            client.app,
            constants.resolve_primary_runtime_paths(
                config_path=runtime_paths.config_path,
                storage_path=runtime_paths.storage_root,
                process_env={
                    **dict(runtime_paths.process_env),
                    "CUSTOMER_ID": "tenant-123",
                    "ACCOUNT_ID": "account-456",
                },
            ),
        )
        bind_test_embedded_runtime(client.app)

        expected_worker_key = resolve_worker_key(
            "shared",
            ToolExecutionIdentity(
                channel="matrix",
                agent_name="general",
                requester_id=None,
                room_id=None,
                thread_id=None,
                resolved_thread_id=None,
                session_id=None,
                tenant_id="tenant-123",
                account_id="account-456",
            ),
            agent_name="general",
        )
        assert expected_worker_key is not None
        publish_api_config(client.app, config)
        response = client.get("/api/credentials/openai/api-key?agent_name=general")

        assert response.status_code == 200
        mock_credentials_manager.for_worker.assert_called_once_with(expected_worker_key)

    def test_credentials_target_worker_resolver_matches_worker_routing(
        self,
        client: TestClient,
    ) -> None:
        """Credentials and OAuth paths should share one target-to-worker conversion."""
        runtime_paths = main._app_runtime_paths(client.app)
        manager = get_runtime_credentials_manager(runtime_paths)
        identity = ToolExecutionIdentity(
            channel="matrix",
            agent_name="general",
            requester_id="@alice:example.org",
            room_id=None,
            thread_id=None,
            resolved_thread_id=None,
            session_id=None,
        )
        target = credentials_target.RequestCredentialsTarget(
            runtime_paths=runtime_paths,
            base_manager=manager,
            worker_scope="user_agent",
            agent_name="general",
            execution_identity=identity,
        )

        worker_target = credentials_target.worker_target_for_credentials_target(target)

        assert worker_target == resolve_worker_target(
            "user_agent",
            "general",
            execution_identity=identity,
        )

    def test_credentials_target_worker_resolver_returns_none_for_unscoped_target(
        self,
        client: TestClient,
    ) -> None:
        """Unscoped credential operations must keep using the primary credentials store."""
        runtime_paths = main._app_runtime_paths(client.app)
        manager = get_runtime_credentials_manager(runtime_paths)
        target = credentials_target.RequestCredentialsTarget(
            runtime_paths=runtime_paths,
            base_manager=manager,
            worker_scope=None,
            agent_name="general",
            execution_identity=None,
        )

        assert credentials_target.worker_target_for_credentials_target(target) is None

    def test_rejects_shared_only_integration_services_for_isolating_scope(
        self,
        client: TestClient,
    ) -> None:
        """Dashboard credential management should fail early for unsupported worker scopes."""
        config = _config_with_worker_scope("user")
        publish_api_config(client.app, config)
        response = client.get("/api/credentials/google?agent_name=general")

        assert response.status_code == 400
        assert "worker_scope=user" in response.json()["detail"]

    def test_list_services_allows_empty_isolating_scope(
        self,
        client: TestClient,
    ) -> None:
        """Dashboard service listing should support private scoped OAuth services."""
        config = _config_with_worker_scope("user")
        publish_api_config(client.app, config)
        response = client.get("/api/credentials/list?agent_name=general")

        assert response.status_code == 200
        assert response.json() == []

    def test_execution_scope_override_rejects_draft_isolating_scope(
        self,
        client: TestClient,
    ) -> None:
        """Credential management must reject draft-only execution-scope overrides."""
        config = _config_with_worker_scope(None)
        publish_api_config(client.app, config)
        response = client.get("/api/credentials/google?agent_name=general&execution_scope=user")

        assert response.status_code == 409
        assert "Save the configuration before managing credentials" in response.json()["detail"]
        assert "execution_scope=user" in response.json()["detail"]

    def test_execution_scope_override_rejects_draft_unscoped_scope(
        self,
        client: TestClient,
    ) -> None:
        """Credential management must reject draft unscoped overrides too."""
        config = _config_with_worker_scope("shared")
        publish_api_config(client.app, config)
        response = client.get(
            "/api/credentials/openai/api-key?agent_name=general&execution_scope=unscoped",
        )

        assert response.status_code == 409
        assert "execution_scope=unscoped" in response.json()["detail"]
        assert "Persisted scope is worker_scope=shared" in response.json()["detail"]

    def test_oauth_tool_settings_do_not_touch_global_token_service(
        self,
        client: TestClient,
    ) -> None:
        """Saving OAuth-backed tool options should not write or overwrite OAuth tokens."""
        runtime_paths = main._app_runtime_paths(client.app)
        manager = get_runtime_credentials_manager(runtime_paths)
        expected_access_value = "drive-access-value"
        expected_refresh_value = "drive-refresh-value"
        manager.save_credentials(
            "google_drive_oauth",
            {
                "token": expected_access_value,
                "refresh_token": expected_refresh_value,
                "_oauth_provider": "google_drive",
                "_source": "oauth",
            },
        )

        response = client.post(
            "/api/credentials/google_drive",
            json={
                "credentials": {
                    "token": "posted-token",
                    "list_files": False,
                    "max_read_size": 42,
                },
            },
        )

        assert response.status_code == 200
        saved_tokens = manager.load_credentials("google_drive_oauth")
        saved_settings = manager.load_credentials("google_drive")
        assert saved_tokens["token"] == expected_access_value
        assert saved_tokens["refresh_token"] == expected_refresh_value
        assert saved_tokens["_oauth_provider"] == "google_drive"
        assert saved_tokens["_source"] == "oauth"
        assert saved_settings == {
            "list_files": False,
            "max_read_size": 42,
            "_source": "ui",
        }

    def test_github_manual_access_token_round_trips_through_tool_config(
        self,
        client: TestClient,
    ) -> None:
        """The OAuth tool-config boundary must preserve declared manual fallbacks."""
        runtime_paths = main._app_runtime_paths(client.app)
        manager = get_runtime_credentials_manager(runtime_paths)

        response = client.post(
            "/api/credentials/github",
            json={
                "credentials": {
                    "access_token": "github-manual-token",
                    "base_url": "https://github.example.test/api/v3",
                },
            },
        )
        get_response = client.get("/api/credentials/github")

        assert response.status_code == 200
        assert manager.load_credentials("github") == {
            "access_token": "github-manual-token",
            "base_url": "https://github.example.test/api/v3",
            "_source": "ui",
        }
        assert get_response.status_code == 200
        assert get_response.json() == {
            "service": "github",
            "credentials": {
                "access_token": "github-manual-token",
                "base_url": "https://github.example.test/api/v3",
            },
        }

    def test_get_oauth_credentials_filters_token_fields(
        self,
        client: TestClient,
    ) -> None:
        """OAuth-backed config reads should expose editable tool settings only."""
        runtime_paths = main._app_runtime_paths(client.app)
        manager = get_runtime_credentials_manager(runtime_paths)
        manager.save_credentials(
            "google_drive_oauth",
            {
                "token": "drive-access-value",
                "refresh_token": "drive-refresh-value",
                "client_id": "client-id",
                "token_uri": "https://oauth2.googleapis.com/token",
                "scopes": ["https://www.googleapis.com/auth/drive.metadata.readonly"],
                "expires_at": 1234.0,
                "_oauth_provider": "google_drive",
                "_source": "oauth",
            },
        )
        manager.save_credentials(
            "google_drive",
            {
                "list_files": False,
                "max_read_size": 42,
                "_source": "ui",
            },
        )

        response = client.get("/api/credentials/google_drive")
        status_response = client.get("/api/credentials/google_drive/status")
        token_response = client.get("/api/credentials/google_drive_oauth")
        token_status_response = client.get("/api/credentials/google_drive_oauth/status")

        assert response.status_code == 200
        assert response.json() == {
            "service": "google_drive",
            "credentials": {
                "list_files": False,
                "max_read_size": 42,
            },
        }
        assert status_response.status_code == 200
        assert status_response.json()["has_credentials"] is True
        assert set(status_response.json()["key_names"]) == {"list_files", "max_read_size"}
        assert token_response.status_code == 400
        assert "OAuth token credentials" in token_response.json()["detail"]
        assert token_status_response.status_code == 400
        assert "OAuth token credentials" in token_status_response.json()["detail"]

    def test_oauth_client_config_service_redacts_secret_fields(
        self,
        client: TestClient,
    ) -> None:
        """OAuth app client config services should be editable without echoing secrets."""
        runtime_paths = main._app_runtime_paths(client.app)
        manager = get_runtime_credentials_manager(runtime_paths)

        response = client.post(
            "/api/credentials/google_drive_oauth_client",
            json={
                "credentials": {
                    "client_id": "stored-client-id",
                    "client_secret": "stored-client-secret",
                    "redirect_uri": "https://stored.example.test/callback",
                },
            },
        )
        get_response = client.get("/api/credentials/google_drive_oauth_client")
        status_response = client.get("/api/credentials/google_drive_oauth_client/status")

        assert response.status_code == 200
        assert manager.load_credentials("google_drive_oauth_client") == {
            "client_id": "stored-client-id",
            "client_secret": "stored-client-secret",
            "redirect_uri": "https://stored.example.test/callback",
            "_source": "ui",
        }
        assert get_response.status_code == 200
        assert get_response.json() == {
            "service": "google_drive_oauth_client",
            "credentials": {
                "client_id": "stored-client-id",
                "redirect_uri": "https://stored.example.test/callback",
            },
        }
        assert status_response.status_code == 200
        assert set(status_response.json()["key_names"]) == {"client_id", "redirect_uri"}

    def test_oauth_client_config_save_preserves_existing_secret_when_omitted(
        self,
        client: TestClient,
    ) -> None:
        """Editing redacted OAuth client config should not delete the existing secret."""
        runtime_paths = main._app_runtime_paths(client.app)
        manager = get_runtime_credentials_manager(runtime_paths)
        manager.save_credentials(
            "google_drive_oauth_client",
            {
                "client_id": "stored-client-id",
                "client_secret": "stored-client-secret",
                "redirect_uri": "https://old.example.test/callback",
                "_source": "ui",
            },
        )

        response = client.post(
            "/api/credentials/google_drive_oauth_client",
            json={
                "credentials": {
                    "client_id": "stored-client-id",
                    "redirect_uri": "https://new.example.test/callback",
                },
            },
        )

        assert response.status_code == 200
        assert manager.load_credentials("google_drive_oauth_client") == {
            "client_id": "stored-client-id",
            "client_secret": "stored-client-secret",
            "redirect_uri": "https://new.example.test/callback",
            "_source": "ui",
        }

        blank_response = client.post(
            "/api/credentials/google_drive_oauth_client",
            json={
                "credentials": {
                    "client_id": "stored-client-id",
                    "client_secret": "",
                    "redirect_uri": "https://blank.example.test/callback",
                },
            },
        )

        assert blank_response.status_code == 200
        assert manager.load_credentials("google_drive_oauth_client") == {
            "client_id": "stored-client-id",
            "client_secret": "stored-client-secret",
            "redirect_uri": "https://blank.example.test/callback",
            "_source": "ui",
        }

    def test_oauth_client_config_save_rejects_blank_secret_when_client_id_changes(
        self,
        client: TestClient,
    ) -> None:
        """Changing OAuth client IDs should require the matching new client secret."""
        runtime_paths = main._app_runtime_paths(client.app)
        manager = get_runtime_credentials_manager(runtime_paths)
        existing_credentials = {
            "client_id": "stored-client-id",
            "client_secret": "stored-client-secret",
            "redirect_uri": "https://old.example.test/callback",
            "_source": "ui",
        }
        manager.save_credentials("google_drive_oauth_client", existing_credentials)

        response = client.post(
            "/api/credentials/google_drive_oauth_client",
            json={
                "credentials": {
                    "client_id": "new-client-id",
                    "client_secret": "",
                    "redirect_uri": "https://new.example.test/callback",
                },
            },
        )

        assert response.status_code == 400
        assert "client_secret is required when client_id changes" in response.json()["detail"]
        assert manager.load_credentials("google_drive_oauth_client") == existing_credentials

    @pytest.mark.parametrize("marker", ["_oauth_platform_relay", "_oauth_client_runtime_bootstrap", "_source"])
    def test_caller_cannot_submit_bootstrap_markers(self, client: TestClient, marker: str) -> None:
        """Only the runtime may mark a saved Google client as provisioned."""
        response = client.post(
            "/api/credentials/google_oauth_client",
            json={"credentials": {"client_id": "custom", "client_secret": "custom-secret", marker: True}},
        )
        assert response.status_code == 400, response.text

    def test_provisioned_oauth_client_config_rejects_redacted_resave(
        self,
        client: TestClient,
    ) -> None:
        """Re-saving a provisioned client must not silently pin it as a custom client."""
        runtime_paths = main._app_runtime_paths(client.app)
        manager = get_runtime_credentials_manager(runtime_paths)
        existing_credentials = {
            "client_id": "provisioned-client-id",
            "client_secret": "provisioned-client-secret",
            RUNTIME_BOOTSTRAPPED_CLIENT_CONFIG_KEY: True,
        }
        manager.save_credentials("google_oauth_client", existing_credentials)

        response = client.post(
            "/api/credentials/google_oauth_client",
            json={"credentials": {"client_id": "provisioned-client-id"}},
        )

        assert response.status_code == 400
        assert "Provisioned OAuth client configuration does not need to be saved" in response.json()["detail"]
        assert manager.load_credentials("google_oauth_client") == existing_credentials

    def test_oauth_client_config_save_rejects_missing_first_time_secret(
        self,
        client: TestClient,
    ) -> None:
        """First-time OAuth client config saves should require usable client secret material."""
        runtime_paths = main._app_runtime_paths(client.app)
        manager = get_runtime_credentials_manager(runtime_paths)

        response = client.post(
            "/api/credentials/google_drive_oauth_client",
            json={
                "credentials": {
                    "client_id": "stored-client-id",
                    "client_secret": "",
                },
            },
        )

        assert response.status_code == 400
        assert "client_secret is required" in response.json()["detail"]
        assert manager.load_credentials("google_drive_oauth_client") is None

    def test_public_mcp_oauth_client_config_save_allows_missing_first_time_secret(
        self,
        client: TestClient,
    ) -> None:
        """Generated public MCP OAuth client config should allow client_id-only saves."""
        runtime_paths = main._app_runtime_paths(client.app)
        manager = get_runtime_credentials_manager(runtime_paths)
        provider = mcp_oauth_provider(
            "demo",
            MCPServerConfig(
                transport="streamable-http",
                url="https://mcp.example.test/mcp",
                auth={
                    "type": "oauth",
                    "discovery": "manual",
                    "authorization_url": "https://auth.example.test/authorize",
                    "token_url": "https://auth.example.test/token",
                },
            ),
        )

        with patch.object(
            credentials_oauth_policy,
            "snapshot_oauth_providers",
            return_value={provider.id: provider},
        ):
            response = client.post(
                "/api/credentials/mcp_demo_oauth_client",
                json={"credentials": {"client_id": "stored-client-id"}},
            )

        assert response.status_code == 200
        assert manager.load_credentials("mcp_demo_oauth_client") == {
            "client_id": "stored-client-id",
            "_source": "ui",
        }

    def test_oauth_client_config_save_rejects_missing_first_time_client_id(
        self,
        client: TestClient,
    ) -> None:
        """First-time OAuth client config saves should require usable client ID material."""
        runtime_paths = main._app_runtime_paths(client.app)
        manager = get_runtime_credentials_manager(runtime_paths)

        response = client.post(
            "/api/credentials/google_drive_oauth_client",
            json={
                "credentials": {
                    "client_secret": "stored-client-secret",
                },
            },
        )

        assert response.status_code == 400
        assert "client_id is required" in response.json()["detail"]
        assert manager.load_credentials("google_drive_oauth_client") is None

    def test_oauth_client_config_rejects_non_client_config_fields(
        self,
        client: TestClient,
    ) -> None:
        """OAuth client config services should not store token material."""
        runtime_paths = main._app_runtime_paths(client.app)
        manager = get_runtime_credentials_manager(runtime_paths)

        response = client.post(
            "/api/credentials/google_drive_oauth_client",
            json={
                "credentials": {
                    "client_id": "stored-client-id",
                    "client_secret": "stored-client-secret",
                    "refresh_token": "smuggled-refresh-token",
                },
            },
        )

        assert response.status_code == 400
        assert "refresh_token" in response.json()["detail"]
        assert manager.load_credentials("google_drive_oauth_client") is None

    def test_oauth_client_config_rejects_non_string_redirect_uri(
        self,
        client: TestClient,
    ) -> None:
        """OAuth client redirect URI should not store values the generic API-key route cannot mask."""
        runtime_paths = main._app_runtime_paths(client.app)
        manager = get_runtime_credentials_manager(runtime_paths)

        response = client.post(
            "/api/credentials/google_drive_oauth_client",
            json={
                "credentials": {
                    "client_id": "stored-client-id",
                    "client_secret": "stored-client-secret",
                    "redirect_uri": 123,
                },
            },
        )

        assert response.status_code == 400
        assert "redirect_uri must be a string" in response.json()["detail"]
        assert manager.load_credentials("google_drive_oauth_client") is None

    def test_oauth_client_config_api_key_read_rejects_legacy_non_string_field(
        self,
        client: TestClient,
    ) -> None:
        """Malformed legacy client config fields should fail as 400 instead of API-key masking errors."""
        runtime_paths = main._app_runtime_paths(client.app)
        manager = get_runtime_credentials_manager(runtime_paths)
        manager.save_credentials(
            "google_drive_oauth_client",
            {
                "client_id": "stored-client-id",
                "client_secret": "stored-client-secret",
                "redirect_uri": 123,
                "_source": "ui",
            },
        )

        response = client.get(
            "/api/credentials/google_drive_oauth_client/api-key?key_name=redirect_uri&include_value=true",
        )

        assert response.status_code == 400
        assert "not a readable string" in response.json()["detail"]

    def test_stored_oauth_client_config_token_fields_are_not_readable(
        self,
        client: TestClient,
    ) -> None:
        """Legacy malformed client config documents should not expose token material."""
        runtime_paths = main._app_runtime_paths(client.app)
        manager = get_runtime_credentials_manager(runtime_paths)
        manager.save_credentials(
            "google_drive_oauth_client",
            {
                "client_id": "stored-client-id",
                "client_secret": "stored-client-secret",
                "refresh_token": "smuggled-refresh-token",
                "_source": "ui",
            },
        )

        get_response = client.get("/api/credentials/google_drive_oauth_client")
        api_key_response = client.get(
            "/api/credentials/google_drive_oauth_client/api-key?key_name=refresh_token&include_value=true",
        )

        assert get_response.status_code == 200
        assert get_response.json() == {
            "service": "google_drive_oauth_client",
            "credentials": {
                "client_id": "stored-client-id",
            },
        }
        assert api_key_response.status_code == 400
        assert "OAuth client config field" in api_key_response.json()["detail"]

    def test_oauth_client_config_rejects_api_key_partial_writes(
        self,
        client: TestClient,
    ) -> None:
        """OAuth client config should not be created through single-field API key writes."""
        runtime_paths = main._app_runtime_paths(client.app)
        manager = get_runtime_credentials_manager(runtime_paths)

        response = client.post(
            "/api/credentials/google_drive_oauth_client/api-key",
            json={
                "service": "google_drive_oauth_client",
                "api_key": "stored-client-id",
                "key_name": "client_id",
            },
        )

        assert response.status_code == 400
        assert "OAuth client config credentials" in response.json()["detail"]
        assert manager.load_credentials("google_drive_oauth_client") is None

    def test_oauth_client_config_service_rejects_copy_to_regular_service(
        self,
        client: TestClient,
    ) -> None:
        """OAuth client secrets should not be copied into non-redacted services."""
        runtime_paths = main._app_runtime_paths(client.app)
        manager = get_runtime_credentials_manager(runtime_paths)
        manager.save_credentials(
            "google_drive_oauth_client",
            {
                "client_id": "stored-client-id",
                "client_secret": "stored-client-secret",
                "_source": "ui",
            },
        )

        response = client.post("/api/credentials/copied_service/copy-from/google_drive_oauth_client")

        assert response.status_code == 400
        assert "OAuth client config credentials cannot be copied" in response.json()["detail"]
        assert manager.load_credentials("copied_service") is None

    def test_regular_service_rejects_copy_into_oauth_client_config_service(self, client: TestClient) -> None:
        """A copy must not write unvalidated fields into an OAuth client config service."""
        manager = get_runtime_credentials_manager(main._app_runtime_paths(client.app))
        manager.save_credentials("weather", {"api_key": "weather-key", "_source": "ui"})

        response = client.post("/api/credentials/google_drive_oauth_client/copy-from/weather")

        assert response.status_code == 400
        assert "OAuth client config credentials cannot be copied" in response.json()["detail"]
        assert manager.load_credentials("google_drive_oauth_client") is None

    def test_orphaned_oauth_client_config_service_redacts_and_rejects_copy(
        self,
        client: TestClient,
    ) -> None:
        """OAuth client config suffix should protect secrets without a loaded provider."""
        runtime_paths = main._app_runtime_paths(client.app)
        manager = get_runtime_credentials_manager(runtime_paths)
        manager.save_credentials(
            "acme_oauth_client",
            {
                "client_id": "stored-client-id",
                "client_secret": "stored-client-secret",
                "_source": "ui",
            },
        )

        get_response = client.get("/api/credentials/acme_oauth_client")
        api_key_response = client.get(
            "/api/credentials/acme_oauth_client/api-key?key_name=client_secret&include_value=true",
        )
        copy_response = client.post("/api/credentials/copied_service/copy-from/acme_oauth_client")

        assert get_response.status_code == 200
        assert get_response.json() == {
            "service": "acme_oauth_client",
            "credentials": {
                "client_id": "stored-client-id",
            },
        }
        assert api_key_response.status_code == 400
        assert "OAuth client secret" in api_key_response.json()["detail"]
        assert copy_response.status_code == 400
        assert "OAuth client config credentials cannot be copied" in copy_response.json()["detail"]
        assert manager.load_credentials("copied_service") is None

    def test_oauth_client_config_agent_save_uses_primary_runtime_store(
        self,
        client: TestClient,
    ) -> None:
        """OAuth client config is deployment config even when edited from an agent-scoped view."""
        runtime_paths = main._app_runtime_paths(client.app)
        config = _config_with_worker_scope("shared")
        publish_api_config(client.app, config)
        manager = get_runtime_credentials_manager(runtime_paths)
        worker_key = resolve_worker_key(
            "shared",
            ToolExecutionIdentity(
                channel="matrix",
                agent_name="general",
                requester_id="@alice:example.org",
                room_id=None,
                thread_id=None,
                resolved_thread_id=None,
                session_id=None,
            ),
            agent_name="general",
        )
        assert worker_key is not None

        response = client.post(
            "/api/credentials/google_drive_oauth_client?agent_name=general",
            json={
                "credentials": {
                    "client_id": "stored-client-id",
                    "client_secret": "stored-client-secret",
                },
            },
        )

        assert response.status_code == 200
        assert manager.load_credentials("google_drive_oauth_client") == {
            "client_id": "stored-client-id",
            "client_secret": "stored-client-secret",
            "_source": "ui",
        }
        assert manager.for_worker(worker_key).load_credentials("google_drive_oauth_client") is None

        list_response = client.get("/api/credentials/list?agent_name=general")

        assert list_response.status_code == 200
        assert "google_drive_oauth_client" in list_response.json()

    def test_oauth_client_config_private_agent_save_uses_primary_runtime_store(
        self,
        client: TestClient,
    ) -> None:
        """OAuth client config may be edited from private agent scopes but stays global."""
        runtime_paths = main._app_runtime_paths(client.app)
        config = _config_with_worker_scope("user_agent")
        publish_api_config(client.app, config)
        manager = get_runtime_credentials_manager(runtime_paths)
        worker_key = resolve_worker_key(
            "user_agent",
            ToolExecutionIdentity(
                channel="matrix",
                agent_name="general",
                requester_id="@alice:example.org",
                room_id=None,
                thread_id=None,
                resolved_thread_id=None,
                session_id=None,
            ),
            agent_name="general",
        )
        assert worker_key is not None

        response = client.post(
            "/api/credentials/google_drive_oauth_client?agent_name=general",
            json={
                "credentials": {
                    "client_id": "stored-client-id",
                    "client_secret": "stored-client-secret",
                },
            },
        )

        assert response.status_code == 200
        assert manager.load_credentials("google_drive_oauth_client") == {
            "client_id": "stored-client-id",
            "client_secret": "stored-client-secret",
            "_source": "ui",
        }
        assert manager.for_worker(worker_key).load_credentials("google_drive_oauth_client") is None

    def test_plugin_oauth_client_config_agent_save_uses_primary_runtime_store(
        self,
        client: TestClient,
    ) -> None:
        """Plugin OAuth client config should not use worker credential storage."""
        runtime_paths = main._app_runtime_paths(client.app)
        config = _config_with_worker_scope("shared")
        publish_api_config(client.app, config)
        manager = get_runtime_credentials_manager(runtime_paths)
        provider = OAuthProvider(
            id="acme",
            display_name="Acme",
            authorization_url="https://auth.example.test/authorize",
            token_url="https://auth.example.test/token",  # noqa: S106
            scopes=("acme.read",),
            credential_service="acme_oauth",
            client_config_services=("acme_oauth_client",),
        )
        worker_key = resolve_worker_key(
            "shared",
            ToolExecutionIdentity(
                channel="matrix",
                agent_name="general",
                requester_id="@alice:example.org",
                room_id=None,
                thread_id=None,
                resolved_thread_id=None,
                session_id=None,
            ),
            agent_name="general",
        )
        assert worker_key is not None

        with patch.object(
            credentials_oauth_policy,
            "snapshot_oauth_providers",
            return_value={"acme": provider},
        ):
            response = client.post(
                "/api/credentials/acme_oauth_client?agent_name=general",
                json={
                    "credentials": {
                        "client_id": "stored-client-id",
                        "client_secret": "stored-client-secret",
                    },
                },
            )

        assert response.status_code == 200
        assert manager.load_credentials("acme_oauth_client") == {
            "client_id": "stored-client-id",
            "client_secret": "stored-client-secret",
            "_source": "ui",
        }
        assert manager.for_worker(worker_key).load_credentials("acme_oauth_client") is None

    def test_orphaned_oauth_credentials_reject_generic_routes(
        self,
        client: TestClient,
    ) -> None:
        """OAuth-shaped credentials should stay opaque even if their provider is no longer registered."""
        runtime_paths = main._app_runtime_paths(client.app)
        manager = get_runtime_credentials_manager(runtime_paths)
        manager.save_credentials(
            "removed_oauth_provider",
            {
                "access_token": "orphaned-access-token-value",
                "token": "orphaned-access-value",
                "refresh_token": "orphaned-refresh-value",
                "client_id": "client-id",
                "client_secret": "client-secret",
                "id_token": "id-token",
                "provider_session_secret": "provider-secret",
                "token_uri": "https://oauth.example.test/token",
                "scopes": ["drive.read"],
                "expires_at": 1234.0,
                "_oauth_provider": "removed_provider",
                "_source": "oauth",
            },
        )
        manager.save_credentials("normal_source", {"api_key": "normal-key", "_source": "ui"})
        manager.save_credentials(
            "removed_oauth_destination",
            {
                "token": "orphaned-destination-token",
                "_oauth_provider": "removed_provider",
                "_source": "oauth",
            },
        )

        response = client.get("/api/credentials/removed_oauth_provider")
        status_response = client.get("/api/credentials/removed_oauth_provider/status")
        set_response = client.post(
            "/api/credentials/removed_oauth_provider",
            json={"credentials": {"api_key": "replacement"}},
        )
        api_key_response = client.get(
            "/api/credentials/removed_oauth_provider/api-key?key_name=access_token&include_value=true",
        )
        delete_response = client.delete("/api/credentials/removed_oauth_provider")
        copy_response = client.post("/api/credentials/copied_service/copy-from/removed_oauth_provider")
        copy_destination_response = client.post(
            "/api/credentials/removed_oauth_destination/copy-from/normal_source",
        )
        test_response = client.post("/api/credentials/removed_oauth_provider/test")

        responses = [
            response,
            status_response,
            set_response,
            api_key_response,
            delete_response,
            copy_response,
            copy_destination_response,
            test_response,
        ]
        for route_response in responses:
            assert route_response.status_code == 400
            assert "OAuth token credentials" in route_response.json()["detail"]
        assert manager.load_credentials("removed_oauth_provider")["token"] == "orphaned-access-value"  # noqa: S105
        assert manager.load_credentials("removed_oauth_destination")["token"] == "orphaned-destination-token"  # noqa: S105

    def test_oauth_token_service_rejects_generic_credential_writes(
        self,
        client: TestClient,
    ) -> None:
        """OAuth token services should only be written by the OAuth callback path."""
        response = client.post(
            "/api/credentials/google_drive_oauth",
            json={"credentials": {"token": "posted-token"}},
        )

        assert response.status_code == 400
        assert "OAuth token credentials" in response.json()["detail"]

    def test_unregistered_oauth_token_service_rejects_generic_credential_writes(
        self,
        client: TestClient,
    ) -> None:
        """OAuth token service names stay reserved before their provider is registered."""
        runtime_paths = main._app_runtime_paths(client.app)
        manager = get_runtime_credentials_manager(runtime_paths)

        response = client.post(
            "/api/credentials/acme_oauth",
            json={"credentials": {"token": "posted-token"}},
        )

        assert response.status_code == 400
        assert "OAuth token credentials" in response.json()["detail"]
        assert manager.load_credentials("acme_oauth") is None
        manager.save_credentials("acme_oauth", {"token": "legacy-token"})

        list_response = client.get("/api/credentials/list")

        assert list_response.status_code == 200
        assert "acme_oauth" not in list_response.json()

    def test_oauth_token_service_rejects_legacy_credential_routes(
        self,
        client: TestClient,
    ) -> None:
        """OAuth token services should not be manageable through generic credential routes."""
        runtime_paths = main._app_runtime_paths(client.app)
        manager = get_runtime_credentials_manager(runtime_paths)
        manager.save_credentials("google_drive", {"list_files": True, "_source": "ui"})
        manager.save_credentials(
            "google_drive_oauth",
            {
                "token": "drive-access-value",
                "refresh_token": "drive-refresh-value",
                "_oauth_provider": "google_drive",
                "_source": "oauth",
            },
        )

        responses = [
            client.post(
                "/api/credentials/google_drive_oauth/api-key",
                json={"service": "google_drive_oauth", "api_key": "posted-token", "key_name": "token"},
            ),
            client.get("/api/credentials/google_drive_oauth/api-key?key_name=token&include_value=true"),
            client.delete("/api/credentials/google_drive_oauth"),
            client.post("/api/credentials/copied_service/copy-from/google_drive_oauth"),
            client.post("/api/credentials/google_drive_oauth/copy-from/google_drive"),
            client.post("/api/credentials/google_drive_oauth/test"),
        ]

        for response in responses:
            assert response.status_code == 400
            assert "OAuth token credentials" in response.json()["detail"]

    def test_oauth_tool_settings_reject_oauth_reserved_api_key_fields(
        self,
        client: TestClient,
    ) -> None:
        """OAuth tool settings should not accept token-shaped fields through the api-key helper."""
        post_response = client.post(
            "/api/credentials/google_drive/api-key",
            json={"service": "google_drive", "api_key": "drive-token", "key_name": "token"},
        )
        get_response = client.get("/api/credentials/google_drive/api-key?key_name=token&include_value=true")

        assert post_response.status_code == 400
        assert "OAuth field 'token'" in post_response.json()["detail"]
        assert get_response.status_code == 400
        assert "OAuth field 'token'" in get_response.json()["detail"]

    def test_non_oauth_services_can_use_access_token_api_key_field(
        self,
        client: TestClient,
    ) -> None:
        """Reserved OAuth field names remain valid for unrelated non-OAuth integrations."""
        post_response = client.post(
            "/api/credentials/homeassistant/api-key",
            json={"service": "homeassistant", "api_key": "ha-token", "key_name": "access_token"},
        )
        get_response = client.get(
            "/api/credentials/homeassistant/api-key?key_name=access_token&include_value=true",
        )
        status_response = client.get("/api/credentials/homeassistant/status")

        assert post_response.status_code == 200
        assert get_response.status_code == 200
        assert get_response.json()["api_key"] == "ha-token"
        assert status_response.status_code == 200
        assert status_response.json()["key_names"] == ["access_token"]

    def test_oauth_tool_settings_do_not_touch_private_token_service(
        self,
        client: TestClient,
    ) -> None:
        """OAuth-backed tool options may save in private scopes without replacing tokens."""
        config = _config_with_worker_scope("user_agent")
        publish_api_config(client.app, config)
        runtime_paths = main._app_runtime_paths(client.app)
        manager = get_runtime_credentials_manager(runtime_paths)
        identity = ToolExecutionIdentity(
            channel="matrix",
            agent_name="general",
            requester_id="@alice:example.org",
            room_id=None,
            thread_id=None,
            resolved_thread_id=None,
            session_id=None,
        )
        worker_key = resolve_worker_key("user_agent", identity, agent_name="general")
        assert worker_key is not None
        worker_manager = manager.for_worker(worker_key)
        scoped_manager = manager.for_primary_runtime_scope("@alice:example.org", "general")
        expected_access_value = "scoped-drive-access-value"
        expected_refresh_value = "scoped-drive-refresh-value"
        scoped_manager.save_credentials(
            "google_drive_oauth",
            {
                "token": expected_access_value,
                "refresh_token": expected_refresh_value,
                "_oauth_provider": "google_drive",
                "_source": "oauth",
            },
        )

        response = client.post(
            "/api/credentials/google_drive?agent_name=general",
            json={"credentials": {"list_files": False, "max_read_size": 42}},
        )

        assert response.status_code == 200
        saved_tokens = scoped_manager.load_credentials("google_drive_oauth")
        saved_settings = scoped_manager.load_credentials("google_drive")
        assert saved_tokens["token"] == expected_access_value
        assert saved_tokens["refresh_token"] == expected_refresh_value
        assert saved_tokens["_oauth_provider"] == "google_drive"
        assert saved_tokens["_source"] == "oauth"
        assert saved_settings == {
            "list_files": False,
            "max_read_size": 42,
            "_source": "ui",
        }
        assert worker_manager.load_credentials("google_drive_oauth") is None
        assert worker_manager.load_credentials("google_drive") is None

    def test_get_private_oauth_credentials_filters_token_fields(
        self,
        client: TestClient,
    ) -> None:
        """Private-scope OAuth config reads should not return stored OAuth tokens."""
        config = _config_with_worker_scope("user_agent")
        publish_api_config(client.app, config)
        runtime_paths = main._app_runtime_paths(client.app)
        manager = get_runtime_credentials_manager(runtime_paths)
        identity = ToolExecutionIdentity(
            channel="matrix",
            agent_name="general",
            requester_id="@alice:example.org",
            room_id=None,
            thread_id=None,
            resolved_thread_id=None,
            session_id=None,
        )
        worker_key = resolve_worker_key("user_agent", identity, agent_name="general")
        assert worker_key is not None
        worker_manager = manager.for_worker(worker_key)
        scoped_manager = manager.for_primary_runtime_scope("@alice:example.org", "general")
        scoped_manager.save_credentials(
            "google_drive_oauth",
            {
                "token": "scoped-drive-access-value",
                "refresh_token": "scoped-drive-refresh-value",
                "client_id": "client-id",
                "token_uri": "https://oauth2.googleapis.com/token",
                "scopes": ["https://www.googleapis.com/auth/drive.metadata.readonly"],
                "expires_at": 1234.0,
                "_oauth_provider": "google_drive",
                "_source": "oauth",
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

        response = client.get("/api/credentials/google_drive?agent_name=general")
        status_response = client.get("/api/credentials/google_drive/status?agent_name=general")
        token_response = client.get("/api/credentials/google_drive_oauth?agent_name=general")

        assert response.status_code == 200
        assert response.json()["credentials"] == {"list_files": False, "max_read_size": 42}
        assert status_response.status_code == 200
        assert status_response.json()["has_credentials"] is True
        assert set(status_response.json()["key_names"]) == {"list_files", "max_read_size"}
        assert token_response.status_code == 400
        assert "OAuth token credentials" in token_response.json()["detail"]
        assert worker_manager.load_credentials("google_drive_oauth") is None
        assert worker_manager.load_credentials("google_drive") is None

    def test_list_services_includes_private_oauth_tool_settings(
        self,
        client: TestClient,
    ) -> None:
        """Private-scope OAuth tool settings should appear in service listings."""
        config = _config_with_worker_scope("user_agent")
        publish_api_config(client.app, config)
        runtime_paths = main._app_runtime_paths(client.app)
        manager = get_runtime_credentials_manager(runtime_paths)
        scoped_manager = manager.for_primary_runtime_scope("@alice:example.org", "general")
        scoped_manager.save_credentials(
            "google_drive_oauth",
            {
                "token": "scoped-drive-access-value",
                "refresh_token": "scoped-drive-refresh-value",
                "_oauth_provider": "google_drive",
                "_source": "oauth",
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

        response = client.get("/api/credentials/list?agent_name=general")
        delete_response = client.delete("/api/credentials/google_drive?agent_name=general")
        deleted_list_response = client.get("/api/credentials/list?agent_name=general")

        assert response.status_code == 200
        assert response.json() == ["google_drive"]
        assert delete_response.status_code == 200
        assert scoped_manager.load_credentials("google_drive") is None
        assert scoped_manager.load_credentials("google_drive_oauth") is not None
        assert deleted_list_response.status_code == 200
        assert deleted_list_response.json() == []

    def test_list_services_hides_shared_agent_oauth_stores(
        self,
        client: TestClient,
    ) -> None:
        """Shared-scope listings must hide registered, orphaned, and stale OAuth token stores."""
        config = _config_with_worker_scope("shared")
        publish_api_config(client.app, config)
        runtime_paths = main._app_runtime_paths(client.app)
        manager = get_runtime_credentials_manager(runtime_paths)
        agent_store = manager.for_primary_runtime_agent_scope("general")
        agent_store.save_credentials(
            "google_drive_oauth",
            {
                "token": "agent-drive-access-value",
                "_oauth_provider": "google_drive",
                "_source": "oauth",
            },
        )
        agent_store.save_credentials(
            "acme_oauth",
            {
                "token": "agent-acme-access-value",
                "_oauth_provider": "acme",
                "_source": "oauth",
            },
        )
        manager.save_credentials(
            "legacy_oauth",
            {
                "token": "stale-global-access-value",
                "_source": "oauth",
            },
        )

        response = client.get("/api/credentials/list?agent_name=general")

        assert response.status_code == 200
        assert response.json() == []

    def test_non_oauth_tool_settings_still_reject_private_scopes(
        self,
        client: TestClient,
    ) -> None:
        """Private-agent self-service stays limited to registered connection credentials."""
        config = _config_with_worker_scope(
            None,
            administrators=[],
            credential_managers=[],
            private_per="user_agent",
        )
        publish_api_config(client.app, config)
        response = client.post(
            "/api/credentials/weather?agent_name=general",
            json={"credentials": {"api_key": "weather-key"}},
        )

        assert response.status_code == 403

    def test_private_agent_requester_cannot_edit_global_oauth_client_config(self, client: TestClient) -> None:
        """Private-agent ownership must not grant deployment-global OAuth client authority."""
        runtime_paths = main._app_runtime_paths(client.app)
        config = _config_with_worker_scope(
            None,
            administrators=["@admin:example.org"],
            credential_managers=[],
            private_per="user_agent",
        )
        publish_api_config(client.app, config)

        response = client.post(
            "/api/credentials/google_drive_oauth_client?agent_name=general",
            json={"credentials": {"client_id": "attacker", "client_secret": "secret"}},
        )

        assert response.status_code == 403
        assert get_runtime_credentials_manager(runtime_paths).load_credentials("google_drive_oauth_client") is None

    @pytest.mark.parametrize("agent_name", [None, "general"])
    @pytest.mark.parametrize("method", ["GET", "POST", "DELETE"])
    def test_non_admin_cannot_manage_global_oauth_client_config(
        self,
        client: TestClient,
        agent_name: str | None,
        method: str,
    ) -> None:
        """Neither global access nor agent-manager authority may edit deployment-global OAuth clients."""
        runtime_paths = main._app_runtime_paths(client.app)
        config = _config_with_worker_scope(
            "shared",
            administrators=["@admin:example.org"],
            credential_managers=["@alice:example.org"],
        )
        publish_api_config(client.app, config)
        manager = get_runtime_credentials_manager(runtime_paths)
        manager.save_credentials(
            "google_drive_oauth_client",
            {"client_id": "original", "client_secret": "original-secret", "_source": "ui"},
        )
        query = f"?agent_name={agent_name}" if agent_name is not None else ""

        response = client.request(
            method,
            f"/api/credentials/google_drive_oauth_client{query}",
            json={"credentials": {"client_id": "attacker", "client_secret": "secret"}},
        )

        assert response.status_code == 403
        assert manager.load_credentials("google_drive_oauth_client") == {
            "client_id": "original",
            "client_secret": "original-secret",
            "_source": "ui",
        }

    @pytest.mark.parametrize("agent_name", [None, "general"])
    def test_admin_can_manage_global_oauth_client_config(self, client: TestClient, agent_name: str | None) -> None:
        """Platform administrators retain global OAuth client configuration authority."""
        runtime_paths = main._app_runtime_paths(client.app)
        config = _config_with_worker_scope("shared")
        publish_api_config(client.app, config)
        query = f"?agent_name={agent_name}" if agent_name is not None else ""

        response = client.post(
            f"/api/credentials/google_drive_oauth_client{query}",
            json={"credentials": {"client_id": "admin-client", "client_secret": "admin-secret"}},
        )

        assert response.status_code == 200
        assert get_runtime_credentials_manager(runtime_paths).load_credentials("google_drive_oauth_client") == {
            "client_id": "admin-client",
            "client_secret": "admin-secret",
            "_source": "ui",
        }

    def test_resolve_request_credentials_target_keeps_one_runtime_for_identity(
        self,
        tmp_path: Path,
    ) -> None:
        """Credential targeting should derive worker identity from the same bound runtime it validated."""
        runtime_a = constants.resolve_primary_runtime_paths(
            config_path=tmp_path / "first.yaml",
            storage_path=tmp_path / "first-store",
            process_env={
                "CUSTOMER_ID": "tenant-a",
                "ACCOUNT_ID": "account-a",
                constants.OWNER_MATRIX_USER_ID_ENV: "@alice:example.org",
            },
        )
        runtime_b = constants.resolve_primary_runtime_paths(
            config_path=tmp_path / "second.yaml",
            storage_path=tmp_path / "second-store",
            process_env={
                "CUSTOMER_ID": "tenant-b",
                "ACCOUNT_ID": "account-b",
                constants.OWNER_MATRIX_USER_ID_ENV: "@alice:example.org",
            },
        )
        initialize_api_app(app, runtime_a)
        bind_test_embedded_runtime(app)
        request = Request(
            {
                "type": "http",
                "app": app,
                "headers": [],
                "query_string": b"",
            },
        )
        bind_request_auth_user(request, AuthUser(user_id="dashboard-user", email=None, source=AuthSource.PLATFORM))
        config = _config_with_worker_scope("shared", worker_grantable_credentials=["weather"])
        base_manager = credential_runtime.CredentialsManager(runtime_a.storage_root / "credentials")
        base_manager.save_credentials("weather", {"api_key": "original-shared-key"})
        publish_api_config(app, config)

        def _swap_runtime_on_manager_lookup(runtime_paths: object) -> credential_runtime.CredentialsManager:
            assert runtime_paths == runtime_a
            initialize_api_app(app, runtime_b)
            bind_test_embedded_runtime(app)
            publish_api_config(
                app,
                _config_with_worker_scope("shared", administrators=[], credential_managers=[]),
            )
            return base_manager

        with patch(
            "mindroom.api.credentials_target.get_runtime_credentials_manager",
            side_effect=_swap_runtime_on_manager_lookup,
        ):
            target = credentials_target.resolve_request_credentials_target(request, agent_name="general")

        assert target.runtime_paths == runtime_a
        assert target.execution_identity is not None
        assert target.execution_identity.tenant_id == "tenant-a"
        assert target.execution_identity.account_id == "account-a"
        assert credentials_target.load_credentials_for_target("weather", target) == {"api_key": "original-shared-key"}
        credentials_target.save_credentials_for_target("weather", {"api_key": "scoped-key"}, target)
        assert base_manager.for_worker("v1:tenant-a:shared:general").load_credentials("weather") == {
            "api_key": "scoped-key",
        }
        assert get_runtime_credentials_manager(runtime_b).list_services() == []

    def test_credentials_routes_use_committed_snapshot_until_reload(
        self,
        client: TestClient,
    ) -> None:
        """Credential routes should ignore newer on-disk edits until a snapshot reload is published."""
        config = _config_with_worker_scope("shared")
        publish_api_config(client.app, config)
        runtime_paths = main._app_runtime_paths(client.app)
        runtime_paths.config_path.write_text(
            (
                "models:\n  default:\n    provider: openai\n    id: gpt-5.6-luna\nrouter:\n  model: default\nagents: {}\n"
            ),
            encoding="utf-8",
        )

        response = client.get("/api/credentials/openai/api-key?agent_name=general")

        assert response.status_code == 200

    def test_unknown_agent_rejected_for_dashboard_credentials(self, client: TestClient) -> None:
        """Dashboard credentials must reject unknown agents instead of falling back to shared state."""
        config = _config_with_worker_scope("shared")
        publish_api_config(client.app, config)
        response = client.get("/api/credentials/openai/api-key?agent_name=missing")

        assert response.status_code == 404
        assert response.json()["detail"] == "Unknown agent: missing"

    @pytest.mark.parametrize("method", ["GET", "POST", "DELETE"])
    def test_agent_credentials_require_agent_reply_permission(self, client: TestClient, method: str) -> None:
        """Agent-scoped credential routes should reject requesters outside the agent allowlist."""
        runtime_paths = use_trusted_upstream_runtime(client.app)
        config = _config_with_worker_scope(
            "shared",
            credential_managers=["@alice:example.org"],
        )
        publish_api_config(client.app, config)
        bob_headers = trusted_upstream_headers(
            user_id="bob",
            email="bob@example.org",
            matrix_user_id="@bob:example.org",
        )
        manager = get_runtime_credentials_manager(runtime_paths)
        worker_manager = manager.for_worker("v1:default:shared:general")
        worker_manager.save_credentials("openai", {"api_key": "original-key"})

        agent_response = client.request(
            method,
            "/api/credentials/openai?agent_name=general",
            headers=bob_headers,
            json={"credentials": {"api_key": "replacement-key"}},
        )
        global_response = client.get(
            "/api/credentials/openai/api-key",
            headers=bob_headers,
        )

        assert agent_response.status_code == 403
        assert worker_manager.load_credentials("openai") == {"api_key": "original-key"}
        assert global_response.status_code == 200
        assert global_response.json()["has_key"] is False

    def test_agent_oauth_token_credentials_authorize_before_generic_rejection(self, client: TestClient) -> None:
        """Unauthorized agent-scoped OAuth token routes should return 403 before route-specific 400s."""
        use_trusted_upstream_runtime(client.app)
        config = _config_with_worker_scope(
            "shared",
            credential_managers=["@alice:example.org"],
        )
        publish_api_config(client.app, config)
        bob_headers = trusted_upstream_headers(
            user_id="bob",
            email="bob@example.org",
            matrix_user_id="@bob:example.org",
        )

        token_response = client.get(
            "/api/credentials/google_drive_oauth?agent_name=general",
            headers=bob_headers,
        )
        copy_response = client.post(
            "/api/credentials/copied_service/copy-from/google_drive_oauth?agent_name=general",
            headers=bob_headers,
        )

        assert token_response.status_code == 403
        assert copy_response.status_code == 403

    @pytest.mark.usefixtures("enforce_turn_authorization")
    def test_unregistered_agent_oauth_token_service_authorizes_before_generic_rejection(
        self,
        client: TestClient,
    ) -> None:
        """Reserved OAuth service names must retain agent authorization and private-scope ordering."""
        use_trusted_upstream_runtime(client.app)
        config = _config_with_worker_scope(
            "user_agent",
            credential_managers=["@alice:example.org"],
        )
        publish_api_config(client.app, config)
        bob_headers = trusted_upstream_headers(
            user_id="bob",
            email="bob@example.org",
            matrix_user_id="@bob:example.org",
        )
        alice_headers = trusted_upstream_headers(
            user_id="alice",
            email="alice@example.org",
            matrix_user_id="@alice:example.org",
        )

        unauthorized_response = client.get(
            "/api/credentials/acme_oauth?agent_name=general",
            headers=bob_headers,
        )
        authorized_response = client.get(
            "/api/credentials/acme_oauth?agent_name=general",
            headers=alice_headers,
        )
        authorized_test_response = client.post(
            "/api/credentials/acme_oauth/test?agent_name=general",
            headers={**alice_headers, "Origin": "http://localhost"},
        )

        assert unauthorized_response.status_code == 403
        assert authorized_response.status_code == 400
        assert "OAuth token credentials" in authorized_response.json()["detail"]
        assert authorized_test_response.status_code == 400
        assert "OAuth token credentials" in authorized_test_response.json()["detail"]

    def test_homeassistant_token_connect_authorizes_before_probe(self, client: TestClient) -> None:
        """Unauthorized agent-scoped Home Assistant connects should not contact the provider."""
        use_trusted_upstream_runtime(client.app)
        config = _config_with_worker_scope(
            "shared",
            credential_managers=["@alice:example.org"],
        )
        publish_api_config(client.app, config)
        bob_headers = trusted_upstream_headers(
            user_id="bob",
            email="bob@example.org",
            matrix_user_id="@bob:example.org",
        )

        with patch(
            "mindroom.api.homeassistant_integration._test_connection",
            new_callable=AsyncMock,
        ) as test_connection:
            response = client.post(
                "/api/homeassistant/connect/token?agent_name=general",
                headers=bob_headers,
                json={
                    "instance_url": "homeassistant.local:8123",
                    "long_lived_token": "ha-token",
                },
            )

        assert response.status_code == 403
        test_connection.assert_not_awaited()

    def test_shared_agent_name_hides_non_allowlisted_shared_credentials(
        self,
        client: TestClient,
    ) -> None:
        """Shared worker scope should not expose shared credentials outside the worker allowlist."""
        config = _config_with_worker_scope("shared")
        runtime_paths = main._app_runtime_paths(client.app)
        manager = get_runtime_credentials_manager(runtime_paths)
        manager.save_credentials("openai", {"api_key": "sk-global-ui", "_source": "ui"})

        publish_api_config(client.app, config)
        response = client.get("/api/credentials/openai/api-key?agent_name=general")

        assert response.status_code == 200
        assert response.json()["has_key"] is False

    def test_shared_agent_name_merges_allowlisted_shared_credentials(
        self,
        client: TestClient,
    ) -> None:
        """Shared worker scope should inherit allowlisted shared credentials regardless of source."""
        config = _config_with_worker_scope("shared", worker_grantable_credentials=["openai"])
        runtime_paths = main._app_runtime_paths(client.app)
        manager = get_runtime_credentials_manager(runtime_paths)
        manager.save_credentials("openai", {"api_key": "sk-global-ui", "_source": "ui"})

        publish_api_config(client.app, config)
        response = client.get("/api/credentials/openai/api-key?agent_name=general")

        assert response.status_code == 200
        assert response.json()["has_key"] is True
        assert response.json()["source"] == "ui"

    def test_shared_agent_name_local_shared_credentials_bypass_worker_allowlist(
        self,
        client: TestClient,
    ) -> None:
        """Shared-scope local integrations should stay visible without worker mirroring allowlists."""
        config = _config_with_worker_scope("shared")
        runtime_paths = main._app_runtime_paths(client.app)
        manager = get_runtime_credentials_manager(runtime_paths)
        manager.save_credentials(
            "homeassistant",
            {
                "instance_url": "http://homeassistant.local:8123",
                "access_token": "ha-token",
                "_source": "ui",
            },
        )

        publish_api_config(client.app, config)

        list_response = client.get("/api/credentials/list?agent_name=general")
        ha_status_response = client.get("/api/credentials/homeassistant/status?agent_name=general")

        assert list_response.status_code == 200
        assert "homeassistant" in list_response.json()

        assert ha_status_response.status_code == 200
        assert ha_status_response.json()["has_credentials"] is True
        assert set(ha_status_response.json()["key_names"]) == {"instance_url", "access_token"}

    def test_rejects_raw_source_worker_key_query_param(
        self,
        client: TestClient,
    ) -> None:
        """Credential copy API should not accept raw source_worker_key targeting."""
        response = client.post("/api/credentials/model:new/copy-from/model:old?source_worker_key=worker-a")

        assert response.status_code == 400
        assert "source_worker_key" in response.json()["detail"]

    def test_get_credentials(
        self,
        client: TestClient,
        mock_credentials_manager: MagicMock,
    ) -> None:
        """Test getting credentials for a service (for editing)."""
        mock_credentials_manager.load_credentials.return_value = {
            "TELEGRAM_TOKEN": "test-token-123",
        }

        response = client.get("/api/credentials/telegram")

        assert response.status_code == 200
        assert response.json() == {
            "service": "telegram",
            "credentials": {
                "TELEGRAM_TOKEN": "test-token-123",
            },
        }

    def test_get_credentials_empty(
        self,
        client: TestClient,
        mock_credentials_manager: MagicMock,
    ) -> None:
        """Test getting credentials when none exist."""
        mock_credentials_manager.load_credentials.return_value = None

        response = client.get("/api/credentials/telegram")

        assert response.status_code == 200
        assert response.json() == {
            "service": "telegram",
            "credentials": {},
        }

    def test_get_credential_status(
        self,
        client: TestClient,
        mock_credentials_manager: MagicMock,
    ) -> None:
        """Test getting credential status."""
        mock_credentials_manager.load_credentials.return_value = {
            "SMTP_HOST": "smtp.example.com",
            "SMTP_PORT": "587",
        }

        response = client.get("/api/credentials/email/status")

        assert response.status_code == 200
        data = response.json()
        assert data["service"] == "email"
        assert data["has_credentials"] is True
        assert set(data["key_names"]) == {"SMTP_HOST", "SMTP_PORT"}

    def test_delete_credentials(
        self,
        client: TestClient,
        mock_credentials_manager: MagicMock,
    ) -> None:
        """Test deleting credentials."""
        mock_credentials_manager.load_credentials.return_value = None

        response = client.delete("/api/credentials/email")

        assert response.status_code == 200
        assert response.json() == {
            "status": "success",
            "message": "Credentials deleted for email",
        }

        mock_credentials_manager.delete_credentials.assert_called_once_with("email")

    def test_delete_credentials_supplied_by_the_environment_names_the_variable(self, client: TestClient) -> None:
        """Deleting a credential the environment supplies says which variable to remove instead of reporting it gone."""
        runtime_paths = main._app_runtime_paths(client.app)
        main.initialize_api_app(
            client.app,
            constants.resolve_primary_runtime_paths(
                config_path=runtime_paths.config_path,
                storage_path=runtime_paths.storage_root,
                process_env={**runtime_paths.process_env, "OPENAI_API_KEY": "sk-env-dummy"},
            ),
        )
        bind_test_embedded_runtime(client.app)
        publish_api_config(client.app, _config_with_worker_scope(None))

        response = client.delete("/api/credentials/openai")

        assert response.status_code == 200
        assert response.json() == {
            "status": "success",
            "message": (
                "Credentials for openai now come from the OPENAI_API_KEY environment variable; "
                "to remove them, edit it in the environment or .env and restart MindRoom."
            ),
        }
        assert "openai" in client.get("/api/credentials/list").json()

    def test_delete_agent_credentials_reports_granted_shared_credentials_that_still_apply(
        self,
        client: TestClient,
    ) -> None:
        """Deleting from an agent's view says when the agent still reads a granted shared credential."""
        manager = get_runtime_credentials_manager(main._app_runtime_paths(client.app))
        manager.save_credentials("openai", {"api_key": "sk-shared-dummy", "_source": "ui"})
        publish_api_config(client.app, _config_with_worker_scope("shared", worker_grantable_credentials=["openai"]))

        response = client.delete("/api/credentials/openai?agent_name=general")

        assert response.status_code == 200
        assert response.json() == {
            "status": "success",
            "message": "Credentials for openai now come from the shared credentials granted to this agent.",
        }
        assert manager.load_credentials("openai") == {"api_key": "sk-shared-dummy", "_source": "ui"}

    def test_list_services(
        self,
        client: TestClient,
        mock_credentials_manager: MagicMock,
    ) -> None:
        """Test listing services with credentials."""
        mock_credentials_manager.list_services.return_value = ["email", "openai", "github"]

        response = client.get("/api/credentials/list")

        assert response.status_code == 200
        assert response.json() == ["email", "github", "openai"]

    def test_get_api_key_returns_source_ui(
        self,
        client: TestClient,
        mock_credentials_manager: MagicMock,
    ) -> None:
        """Test that get_api_key returns source field for UI-sourced keys."""
        mock_credentials_manager.load_credentials.return_value = {
            "api_key": "sk-test-long-key-value",
            "_source": "ui",
        }

        response = client.get("/api/credentials/openai/api-key")

        assert response.status_code == 200
        data = response.json()
        assert data["has_key"] is True
        assert data["source"] == "ui"

    def test_get_api_key_include_value(
        self,
        client: TestClient,
        mock_credentials_manager: MagicMock,
    ) -> None:
        """Test that get_api_key can return the full value when explicitly requested."""
        mock_credentials_manager.load_credentials.return_value = {
            "api_key": "sk-real-value",
            "_source": "ui",
        }

        response = client.get("/api/credentials/openai/api-key?include_value=true")

        assert response.status_code == 200
        data = response.json()
        assert data["has_key"] is True
        assert data["api_key"] == "sk-real-value"
        assert data["source"] == "ui"

    def test_get_api_key_returns_source_none_for_legacy(
        self,
        client: TestClient,
        mock_credentials_manager: MagicMock,
    ) -> None:
        """Test that get_api_key returns null source for a key saved without one or declared by the environment."""
        mock_credentials_manager.load_credentials.return_value = {
            "api_key": "sk-test-long-key-value",
        }

        response = client.get("/api/credentials/openai/api-key")

        assert response.status_code == 200
        data = response.json()
        assert data["has_key"] is True
        assert data["source"] is None
        assert data["masked_key"] == "sk-t...alue"

    def test_get_credentials_filters_internal_keys(
        self,
        client: TestClient,
        mock_credentials_manager: MagicMock,
    ) -> None:
        """Test that get_credentials filters out _source and other internal keys."""
        mock_credentials_manager.load_credentials.return_value = {
            "api_key": "sk-test123",
            "_source": "ui",
        }

        response = client.get("/api/credentials/openai")

        assert response.status_code == 200
        data = response.json()
        assert data["credentials"] == {"api_key": "sk-test123"}
        assert "_source" not in data["credentials"]

    def test_get_credential_status_filters_internal_keys(
        self,
        client: TestClient,
        mock_credentials_manager: MagicMock,
    ) -> None:
        """Test that credential status key_names excludes internal keys."""
        mock_credentials_manager.load_credentials.return_value = {
            "api_key": "sk-test123",
            "_source": "env",
        }

        response = client.get("/api/credentials/openai/status")

        assert response.status_code == 200
        data = response.json()
        assert data["has_credentials"] is True
        assert data["key_names"] == ["api_key"]

    def test_set_api_key_merges_with_existing(
        self,
        client: TestClient,
        mock_credentials_manager: MagicMock,
    ) -> None:
        """Test that set_api_key merges into existing credentials and flips source to ui."""
        mock_credentials_manager.load_credentials.return_value = {
            "api_key": "old-key",
            "_source": "env",
        }

        response = client.post(
            "/api/credentials/openai/api-key",
            json={
                "service": "openai",
                "api_key": "new-key-from-ui",
                "key_name": "api_key",
            },
        )

        assert response.status_code == 200
        mock_credentials_manager.save_credentials.assert_called_once_with(
            "openai",
            {"api_key": "new-key-from-ui", "_source": "ui"},
        )

    def test_get_api_key_reports_env_named_provider_twin(self, client: TestClient) -> None:
        """Provider key status must match runtime resolution for keys saved under the env var name."""
        manager = get_runtime_credentials_manager(main._app_runtime_paths(client.app))
        manager.save_credentials("ANTHROPIC_API_KEY", {"api_key": "sk-ant-env-named-key", "_source": "ui"})

        response = client.get("/api/credentials/anthropic/api-key?key_name=api_key&include_value=true")

        assert response.status_code == 200
        assert response.json() == {
            "service": "anthropic",
            "credential_service": "ANTHROPIC_API_KEY",
            "has_key": True,
            "key_name": "api_key",
            "masked_key": "sk-a...-key",
            "source": "ui",
            "api_key": "sk-ant-env-named-key",
        }

    def test_get_api_key_prefers_canonical_provider_service(self, client: TestClient) -> None:
        """The canonical provider service wins over its env-var-named twin, like at runtime."""
        manager = get_runtime_credentials_manager(main._app_runtime_paths(client.app))
        manager.save_credentials("openrouter", {"api_key": "sk-or-canonical", "_source": "env"})
        manager.save_credentials("OPENROUTER_API_KEY", {"api_key": "sk-or-env-named", "_source": "ui"})

        response = client.get("/api/credentials/openrouter/api-key?include_value=true")

        assert response.status_code == 200
        assert response.json()["credential_service"] == "openrouter"
        assert response.json()["source"] == "env"
        assert response.json()["api_key"] == "sk-or-canonical"

    def test_get_api_key_does_not_alias_non_api_key_fields(self, client: TestClient) -> None:
        """Only the ``api_key`` field follows runtime alias resolution."""
        manager = get_runtime_credentials_manager(main._app_runtime_paths(client.app))
        manager.save_credentials("OPENAI_API_KEY", {"api_key": "sk-env-named", "org": "org-env-named"})

        response = client.get("/api/credentials/openai/api-key?key_name=org")

        assert response.status_code == 200
        assert response.json() == {"service": "openai", "has_key": False, "key_name": "org"}

    def test_set_credentials_stores_env_named_provider_under_canonical_service(self, client: TestClient) -> None:
        """Saving ``ANTHROPIC_API_KEY`` stores the key under ``anthropic`` so all readers agree."""
        manager = get_runtime_credentials_manager(main._app_runtime_paths(client.app))

        response = client.post(
            "/api/credentials/ANTHROPIC_API_KEY",
            json={"credentials": {"api_key": "sk-ant-dashboard"}},
        )

        assert response.status_code == 200
        assert response.json()["service"] == "anthropic"
        assert manager.load_credentials("anthropic") == {"api_key": "sk-ant-dashboard", "_source": "ui"}
        assert manager.load_credentials("ANTHROPIC_API_KEY") is None

    def test_set_api_key_stores_env_named_provider_under_canonical_service(self, client: TestClient) -> None:
        """The api-key write route canonicalizes env-var-named provider services too."""
        manager = get_runtime_credentials_manager(main._app_runtime_paths(client.app))

        response = client.post(
            "/api/credentials/OPENAI_API_KEY/api-key",
            json={"service": "OPENAI_API_KEY", "api_key": "sk-openai-dashboard"},
        )

        assert response.status_code == 200
        assert response.json()["service"] == "openai"
        assert manager.load_credentials("openai") == {"api_key": "sk-openai-dashboard", "_source": "ui"}
        assert manager.load_credentials("OPENAI_API_KEY") is None

    def test_copy_credentials_stores_env_named_provider_destination_under_canonical_service(
        self,
        client: TestClient,
    ) -> None:
        """Copying into an env-var-named provider service writes the canonical service."""
        manager = get_runtime_credentials_manager(main._app_runtime_paths(client.app))
        manager.save_credentials("model:sonnet", {"api_key": "sk-ant-model", "_source": "ui"})

        response = client.post("/api/credentials/ANTHROPIC_API_KEY/copy-from/model:sonnet")

        assert response.status_code == 200
        assert response.json()["service"] == "anthropic"
        assert manager.load_credentials("anthropic") == {"api_key": "sk-ant-model", "_source": "ui"}
        assert manager.load_credentials("ANTHROPIC_API_KEY") is None

    @pytest.mark.parametrize("route", ["set", "api-key", "copy"])
    def test_rotating_existing_env_named_provider_service_updates_it_in_place(
        self,
        client: TestClient,
        route: str,
    ) -> None:
        """An existing env-var-named service may be bound by exact name, so rotation must keep writing it."""
        runtime_paths = main._app_runtime_paths(client.app)
        manager = get_runtime_credentials_manager(runtime_paths)
        manager.save_credentials("OPENROUTER_API_KEY", {"api_key": "sk-or-old", "_source": "ui"})
        manager.save_credentials("model:router", {"api_key": "sk-or-new", "_source": "ui"})

        if route == "set":
            response = client.post(
                "/api/credentials/OPENROUTER_API_KEY",
                json={"credentials": {"api_key": "sk-or-new"}},
            )
        elif route == "api-key":
            response = client.post(
                "/api/credentials/OPENROUTER_API_KEY/api-key",
                json={"service": "OPENROUTER_API_KEY", "api_key": "sk-or-new"},
            )
        else:
            response = client.post("/api/credentials/OPENROUTER_API_KEY/copy-from/model:router")

        assert response.status_code == 200
        assert response.json()["service"] == "OPENROUTER_API_KEY"
        assert manager.load_credentials("OPENROUTER_API_KEY") == {"api_key": "sk-or-new", "_source": "ui"}
        assert manager.load_credentials("openrouter") is None
        assert get_embedder_api_key(runtime_paths, credentials_service="OPENROUTER_API_KEY") == "sk-or-new"

    def test_env_named_provider_service_remains_readable_and_deletable(self, client: TestClient) -> None:
        """Already-stored env-var-named services stay visible so users can inspect and remove them."""
        manager = get_runtime_credentials_manager(main._app_runtime_paths(client.app))
        manager.save_credentials("OPENROUTER_API_KEY", {"api_key": "sk-or-legacy", "_source": "ui"})

        get_response = client.get("/api/credentials/OPENROUTER_API_KEY")
        delete_response = client.delete("/api/credentials/OPENROUTER_API_KEY")

        assert get_response.json() == {"service": "OPENROUTER_API_KEY", "credentials": {"api_key": "sk-or-legacy"}}
        assert delete_response.status_code == 200
        assert manager.load_credentials("OPENROUTER_API_KEY") is None

    def test_ollama_host_service_is_not_canonicalized(self, client: TestClient) -> None:
        """``OLLAMA_HOST`` is a host setting, not a provider API key, so it keeps its own service."""
        manager = get_runtime_credentials_manager(main._app_runtime_paths(client.app))

        response = client.post("/api/credentials/OLLAMA_HOST", json={"credentials": {"host": "http://ollama:11434"}})

        assert response.status_code == 200
        assert response.json()["service"] == "OLLAMA_HOST"
        assert manager.load_credentials("ollama") is None

    def test_rejects_invalid_service_name(
        self,
        client: TestClient,
        mock_credentials_manager: MagicMock,
    ) -> None:
        """Test that invalid service names are rejected server-side."""
        response = client.get("/api/credentials/bad!service/status")

        assert response.status_code == 400
        assert "Service name can only include" in response.json()["detail"]
        mock_credentials_manager.load_credentials.assert_not_called()


@pytest.mark.parametrize("allow_shared", [False, True])
@pytest.mark.parametrize(
    ("worker_scope", "service", "store"),
    [
        (None, "weather", "base"),
        ("shared", "weather", "worker"),
        ("shared", "google_drive", "base"),
        ("shared", "acme_oauth", "agent"),
        ("user", "weather", "worker"),
        ("user", "google_drive", "requester"),
        ("user", "acme_oauth", "requester"),
        ("user_agent", "weather", "worker"),
        ("user_agent", "google_drive", "requester_agent"),
        ("user_agent", "acme_oauth", "requester_agent"),
    ],
)
def test_credential_target_matches_runtime_storage(
    tmp_path: Path,
    worker_scope: WorkerScope | None,
    service: str,
    store: str,
    allow_shared: bool,
) -> None:
    """API and runtime operations must agree on storage, overlays, and deletion fallback."""
    runtime_paths = constants.resolve_primary_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=tmp_path,
    )
    manager = get_runtime_credentials_manager(runtime_paths)
    identity = ToolExecutionIdentity("matrix", "general", "@alice:example.org", None, None, None, None)
    worker_target = resolve_worker_target(worker_scope, "general", identity)
    worker_manager = manager.for_worker(worker_target.worker_key) if worker_target.worker_key else manager
    stores = {
        "base": manager,
        "worker": worker_manager,
        "agent": manager.for_primary_runtime_agent_scope("general"),
        "requester": manager.for_primary_runtime_scope("@alice:example.org", None),
        "requester_agent": manager.for_primary_runtime_scope("@alice:example.org", "general"),
    }
    allowed = frozenset({service}) if allow_shared else frozenset()
    target = credentials_target.RequestCredentialsTarget(
        runtime_paths=runtime_paths,
        base_manager=manager,
        worker_scope=worker_scope,
        agent_name="general",
        execution_identity=identity,
        allowed_shared_services=allowed,
    )
    shared_credentials = {"api_key": "shared-key", "shared_only": True}
    manager.save_credentials(service, shared_credentials)

    credentials_target.save_credentials_for_target(service, {"api_key": "api-key"}, target)
    assert stores[store].load_credentials(service) == {"api_key": "api-key"}
    expected = {"api_key": "api-key"}
    if store == "worker" and allow_shared:
        expected["shared_only"] = True
    assert (
        credential_runtime.load_scoped_credentials(
            service,
            credentials_manager=manager,
            worker_target=worker_target,
            allowed_shared_services=allowed,
        )
        == expected
    )
    assert credentials_target.load_credentials_for_target(service, target) == expected

    credential_runtime.save_scoped_credentials(
        service,
        {"api_key": "runtime-key"},
        credentials_manager=manager,
        worker_target=worker_target,
    )
    expected["api_key"] = "runtime-key"
    assert credentials_target.load_credentials_for_target(service, target) == expected
    credential_runtime.delete_scoped_credentials(service, credentials_manager=manager, worker_target=worker_target)
    fallback = shared_credentials if store == "worker" and allow_shared else None
    assert credentials_target.load_credentials_for_target(service, target) == fallback

    credentials_target.save_credentials_for_target(service, {"api_key": "api-key"}, target)
    credentials_target.delete_credentials_for_target(service, target)
    assert stores[store].load_credentials(service) is None
    assert (
        credential_runtime.load_scoped_credentials(
            service,
            credentials_manager=manager,
            worker_target=worker_target,
            allowed_shared_services=allowed,
        )
        == fallback
    )
    if store != "base":
        assert manager.load_credentials(service) == shared_credentials


@pytest.mark.parametrize("worker_scope", [None, "shared"])
def test_oauth_client_config_keeps_base_store_with_separate_shared_layer(
    tmp_path: Path,
    worker_scope: WorkerScope | None,
) -> None:
    """Global OAuth clients use the base store even when a shared mirror and worker both exist."""
    runtime_paths = constants.resolve_primary_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=tmp_path,
    )
    manager = credential_runtime.CredentialsManager(tmp_path / "credentials", shared_base_path=tmp_path / "shared")
    identity = ToolExecutionIdentity("matrix", "general", "@alice:example.org", None, None, None, None)
    worker_key = resolve_worker_target("shared", "general", identity).worker_key
    assert worker_key is not None
    worker_manager = manager.for_worker(worker_key)
    target = credentials_target.RequestCredentialsTarget(
        runtime_paths=runtime_paths,
        base_manager=manager,
        worker_scope=worker_scope,
        agent_name="general",
        execution_identity=identity,
    )
    service = "acme_oauth_client"
    manager.save_credentials(service, {"client_id": "base-client"})
    manager.shared_manager().save_credentials(service, {"client_id": "shared-client"})
    worker_manager.save_credentials(service, {"client_id": "worker-client"})

    assert credentials_target.load_credentials_for_target(service, target) == {"client_id": "base-client"}
    credentials_target.save_credentials_for_target(service, {"client_id": "updated-client"}, target)
    assert manager.load_credentials(service) == {"client_id": "updated-client"}
    credentials_target.delete_credentials_for_target(service, target)
    assert manager.load_credentials(service) is None
    assert manager.shared_manager().load_credentials(service) == {"client_id": "shared-client"}
    assert worker_manager.load_credentials(service) == {"client_id": "worker-client"}


def test_credential_edits_compare_the_embedder_of_the_last_config_that_loaded(client: TestClient) -> None:
    """While the file is broken the running embedder came from the last good config, so edits still compare to it."""
    runtime_paths = main._app_runtime_paths(client.app)
    running = main._app_context(client.app).runtime_config
    runtime_paths.config_path.write_text("agents: [broken\n", encoding="utf-8")
    assert not config_lifecycle.load_config_into_app(runtime_paths, client.app).loaded
    request = Request({"type": "http", "app": client.app, "headers": [], "query_string": b""})
    access = credentials._DashboardCredentialAccess.resolve(request, agent_name=None)

    embedder = credentials._active_embedder_runtime(request, access)

    assert embedder is not None
    assert embedder.config is running


@pytest.mark.parametrize(
    ("method", "path", "body"),
    [
        ("POST", "/Desktop", {"credentials": {"device_id": "example"}}),
        ("POST", "/desktop/api-key", {"service": "desktop", "api_key": "fixture"}),
        ("DELETE", "/desktop", None),
        ("POST", "/desktop/copy-from/email", None),
    ],
)
def test_dashboard_cannot_modify_managed_desktop_roster(
    client: TestClient,
    method: str,
    path: str,
    body: dict[str, object] | None,
) -> None:
    """Generic writes, API keys, deletions, and copy destinations cannot manage Desktop pairing."""
    response = client.request(method, f"/api/credentials{path}", json=body)
    assert response.status_code == 400
    assert "managed by Desktop pairing" in response.json()["detail"]
    assert client.get("/api/credentials/list").status_code == 200


def test_desktop_credentials_checks_require_a_ready_scoped_roster(client: TestClient) -> None:
    """Status checks stop reporting a pairing when the last computer is disconnected, without hiding the document."""
    runtime_paths = use_trusted_upstream_runtime(client.app)
    publish_api_config(client.app, _config_with_worker_scope("shared"))
    manager = get_runtime_credentials_manager(runtime_paths)
    requester_id = "@alice:example.org"
    scope = {"requester_id": requester_id, "agent_name": "general"}
    headers = {**trusted_upstream_headers(matrix_user_id=requester_id), "Origin": "http://localhost"}
    tombstone = {"v": 2, "legacy_untargeted_ok": False, "devices": []}

    def checks() -> tuple[bool, int]:
        status = client.get("/api/credentials/desktop/status?agent_name=general", headers=headers)
        assert status.status_code == 200
        tested = client.post("/api/credentials/desktop/test?agent_name=general", headers=headers)
        return status.json()["has_credentials"], tested.status_code

    seed_desktop_document(
        manager,
        {"device_user_id": requester_id, "device_id": "DESKTOP", "device_ed25519": "fixture"},
        **scope,
    )
    assert checks() == (True, 200)
    disconnect_test_computer(manager, **scope)
    assert checks() == (False, 404)

    raw = client.get("/api/credentials/desktop?agent_name=general", headers=headers)
    assert raw.status_code == 200
    assert raw.json()["credentials"] == tombstone
    listed = client.get("/api/credentials/list?agent_name=general", headers=headers)
    assert listed.status_code == 200
    assert "desktop" in listed.json()

    seed_desktop_document(manager, {**tombstone, "devices": [{}]}, **scope)
    assert checks() == (False, 404)
