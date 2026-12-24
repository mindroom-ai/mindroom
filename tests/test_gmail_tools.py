"""Tests for the custom Gmail tools wrapper."""

import base64
import inspect
import json
import tempfile
from datetime import datetime
from email import policy
from email.parser import BytesParser
from functools import partial
from inspect import signature
from pathlib import Path
from types import SimpleNamespace
from typing import Literal
from unittest.mock import MagicMock, Mock, patch
from urllib.parse import parse_qs, urlparse

import pytest
from google.auth.exceptions import RefreshError
from google.oauth2.credentials import Credentials as GoogleOAuthCredentials
from googleapiclient.errors import HttpError

from mindroom.config.main import Config
from mindroom.config.models import FileAccess
from mindroom.constants import RuntimePaths, resolve_runtime_paths
from mindroom.credentials.manager import CredentialsManager, get_runtime_credentials_manager
from mindroom.custom_tools.gmail import GmailTools
from mindroom.custom_tools.google_service import GoogleApiToolkit
from mindroom.oauth.credential_lifecycle import load_oauth_credentials_snapshot_sync
from mindroom.oauth.credential_store import _oauth_credential_database_path
from mindroom.oauth.google import google_oauth_provider
from mindroom.oauth.providers import OAuthConnectionRequired
from mindroom.path_confinement import resolve_path_within_root
from mindroom.tool_system.declarations import ToolManagedInitArg
from mindroom.tool_system.invocation import ToolCallContext, execute_tool_call
from mindroom.tool_system.registry import builtin_tool_registry
from mindroom.tool_system.tool_function import ToolGate
from tests.agent_tool_helpers import toolkit_offers
from tests.oauth_test_utils import corrupt_oauth_credential_payload, publish_oauth_credentials
from tests.tool_approval_helpers import gated_functions


@pytest.fixture
def mock_credentials_manager(runtime_paths: RuntimePaths) -> CredentialsManager:
    """Create a mock credentials manager with test data."""
    manager = get_runtime_credentials_manager(runtime_paths)

    # Save test Gmail OAuth credentials
    test_creds = {
        "token": "test_access_token",
        "refresh_token": "test_refresh_token",
        "token_uri": "https://oauth2.googleapis.com/token",
        "client_id": "test_client_id",
        "client_secret": "test_client_secret",
        "scopes": [
            "openid",
            "https://www.googleapis.com/auth/userinfo.email",
            "https://www.googleapis.com/auth/userinfo.profile",
            "https://www.googleapis.com/auth/gmail.readonly",
            "https://www.googleapis.com/auth/gmail.modify",
            "https://www.googleapis.com/auth/gmail.compose",
        ],
    }
    publish_oauth_credentials(
        google_oauth_provider("google_gmail"),
        test_creds,
        credentials_manager=manager,
        worker_target=None,
    )
    return manager


@pytest.fixture
def runtime_paths(tmp_path: Path) -> RuntimePaths:
    """Create an isolated runtime context for Gmail tool tests."""
    config_path = tmp_path / "config.yaml"
    config_path.write_text("agents: {}\nmodels: {}\nrouter:\n  model: default\n", encoding="utf-8")
    paths = resolve_runtime_paths(
        config_path=config_path,
        storage_path=tmp_path,
    )
    get_runtime_credentials_manager(paths).save_credentials(
        "google_gmail_oauth_client",
        {
            "client_id": "test_client_id",
            "client_secret": "test_client_secret",
        },
    )
    return paths


class TestGmailTools:
    """Test suite for custom Gmail tools wrapper."""

    def test_initialization_with_stored_credentials(
        self,
        mock_credentials_manager: CredentialsManager,
        runtime_paths: RuntimePaths,
    ) -> None:
        """Test that GmailTools loads credentials from storage when a thread first authenticates, not on init."""
        gmail_tools = GmailTools(runtime_paths=runtime_paths, credentials_manager=mock_credentials_manager)
        assert gmail_tools.creds is None

        gmail_tools._authenticate()

        creds = gmail_tools.creds
        assert (creds.token, creds.refresh_token, creds.token_uri, creds.client_id, creds.client_secret) == (
            "test_access_token",
            "test_refresh_token",
            "https://oauth2.googleapis.com/token",
            "test_client_id",
            "test_client_secret",
        )
        assert creds.scopes == [
            "openid",
            "https://www.googleapis.com/auth/userinfo.email",
            "https://www.googleapis.com/auth/userinfo.profile",
            "https://www.googleapis.com/auth/gmail.readonly",
            "https://www.googleapis.com/auth/gmail.modify",
            "https://www.googleapis.com/auth/gmail.compose",
        ]
        assert creds.expiry is None

    @patch("mindroom.custom_tools.gmail.logger")
    def test_initialization_without_credentials(
        self,
        mock_logger: Mock,
        runtime_paths: RuntimePaths,
    ) -> None:
        """Test initialization when no credentials are stored."""
        mock_manager = CredentialsManager(runtime_paths.storage_root / "empty_credentials")

        gmail_tools = GmailTools(runtime_paths=runtime_paths, credentials_manager=mock_manager)

        assert gmail_tools.creds is None
        mock_logger.warning.assert_not_called()

    def test_service_account_env_uses_upstream_auth(self, tmp_path: Path) -> None:
        """Test env-only service account deployments bypass MindRoom OAuth."""
        runtime_paths = resolve_runtime_paths(
            storage_path=tmp_path / "mindroom_data",
            process_env={
                "GOOGLE_GMAIL_CLIENT_ID": "test_client_id",
                "GOOGLE_GMAIL_CLIENT_SECRET": "test_client_secret",
                "GOOGLE_SERVICE_ACCOUNT_FILE": str(tmp_path / "service-account.json"),
            },
        )

        gmail_tools = GmailTools(
            runtime_paths=runtime_paths,
            credentials_manager=CredentialsManager(tmp_path / "credentials"),
        )

        assert gmail_tools._should_fallback_to_original_auth() is True

    def test_public_method_returns_structured_connect_instruction(self, runtime_paths: RuntimePaths) -> None:
        """Test decorated public methods preserve structured OAuth connection details."""
        gmail_tools = GmailTools(
            runtime_paths=runtime_paths,
            credentials_manager=CredentialsManager(runtime_paths.storage_root / "credentials"),
        )

        result = json.loads(gmail_tools.gmail_read(action="latest", count=1))

        assert result["oauth_connection_required"] is True
        assert result["provider"] == "google_gmail"
        assert "/api/oauth/google_gmail/authorize" in result["connect_url"]

        result = json.loads(gmail_tools.gmail_read(action="search_emails", query="invoice", count=1))

        assert result["oauth_connection_required"] is True
        assert result["provider"] == "google_gmail"
        assert "/api/oauth/google_gmail/authorize" in result["connect_url"]

        result = json.loads(gmail_tools.gmail_send_to_self("Status", "Finished"))

        assert result["oauth_connection_required"] is True
        assert result["provider"] == "google_gmail"
        assert "/api/oauth/google_gmail/authorize" in result["connect_url"]

    @patch("mindroom.custom_tools.gmail.logger")
    @patch("google.oauth2.credentials.Credentials")
    def test_initialization_with_invalid_credentials(
        self,
        mock_credentials_class: Mock,
        mock_logger: Mock,
        mock_credentials_manager: CredentialsManager,
        runtime_paths: RuntimePaths,
    ) -> None:
        """Test authentication when stored credentials are invalid."""
        publish_oauth_credentials(
            google_oauth_provider("google_gmail"),
            {"invalid": "data"},
            credentials_manager=mock_credentials_manager,
            worker_target=None,
        )
        mock_credentials_class.side_effect = TypeError("Missing required fields")

        gmail_tools = GmailTools(runtime_paths=runtime_paths, credentials_manager=mock_credentials_manager)

        with pytest.raises(OAuthConnectionRequired):
            gmail_tools._authenticate()

        mock_credentials_class.assert_not_called()
        mock_logger.warning.assert_not_called()

    @patch("google.auth.transport.requests.Request")
    def test_auth_with_valid_credentials(
        self,
        mock_request_class: Mock,  # noqa: ARG002
        mock_credentials_manager: CredentialsManager,
        runtime_paths: RuntimePaths,
    ) -> None:
        """Test _auth method with valid credentials."""
        gmail_tools = GmailTools(runtime_paths=runtime_paths, credentials_manager=mock_credentials_manager)
        gmail_tools.creds = MagicMock()
        gmail_tools.creds.valid = True

        gmail_tools._authenticate()

    @patch("google.auth.transport.requests.Request")
    @patch("google.oauth2.credentials.Credentials")
    def test_auth_with_expired_credentials(
        self,
        mock_credentials_class: Mock,
        mock_request_class: Mock,
        mock_credentials_manager: CredentialsManager,
        runtime_paths: RuntimePaths,
    ) -> None:
        """Test _auth refreshes expired credentials."""
        gmail_tools = GmailTools(runtime_paths=runtime_paths, credentials_manager=mock_credentials_manager)
        gmail_tools.creds = None

        mock_creds = MagicMock()
        mock_creds.expired = True
        mock_creds.refresh_token = "refresh_token"  # noqa: S105
        mock_creds.token = "new_access_token"  # noqa: S105
        mock_creds.expiry = None
        mock_creds.granted_scopes = None
        refresh = mock_creds.refresh
        mock_credentials_class.return_value = mock_creds

        mock_request = MagicMock()
        mock_request_class.return_value = mock_request

        gmail_tools._authenticate()
        refresh.assert_called_once()
        bounded_request = refresh.call_args.args[0]
        assert isinstance(bounded_request, partial)
        assert bounded_request.func is mock_request
        assert bounded_request.keywords == {"timeout": 20.0, "allow_redirects": False}
        saved_creds = load_oauth_credentials_snapshot_sync(
            gmail_tools._oauth_credential_context(),
        ).credentials
        assert saved_creds is not None
        assert saved_creds["token"] == "new_access_token"  # noqa: S105

    @patch("mindroom.custom_tools.gmail.logger")
    def test_auth_without_stored_credentials(
        self,
        mock_logger: Mock,
        runtime_paths: RuntimePaths,
    ) -> None:
        """Test _auth falls back to original auth when no credentials stored."""
        mock_manager = CredentialsManager(runtime_paths.storage_root / "empty_credentials")

        gmail_tools = GmailTools(runtime_paths=runtime_paths, credentials_manager=mock_manager)
        gmail_tools.creds = None

        mock_parent_auth = Mock()
        gmail_tools._original_auth = mock_parent_auth

        with pytest.raises(OAuthConnectionRequired):
            gmail_tools._authenticate()

        mock_logger.warning.assert_not_called()
        mock_parent_auth.assert_not_called()

    def test_auth_error_handling(
        self,
        mock_credentials_manager: CredentialsManager,
        runtime_paths: RuntimePaths,
    ) -> None:
        """Test _auth handles errors properly."""
        gmail_tools = GmailTools(runtime_paths=runtime_paths, credentials_manager=mock_credentials_manager)
        gmail_tools.creds = None

        with patch("google.oauth2.credentials.Credentials") as mock_creds:
            mock_creds.side_effect = Exception("Test error")

            with pytest.raises(OAuthConnectionRequired):
                gmail_tools._authenticate()

    def test_inheritance_from_google_api_toolkit(self) -> None:
        """Test that GmailTools inherits from native GoogleApiToolkit."""
        assert issubclass(GmailTools, GoogleApiToolkit)
        assert isinstance(GmailTools.default_scopes, list)
        assert len(GmailTools.default_scopes) > 0

    def test_send_email_to_self_uses_only_connected_account(
        self,
        mock_credentials_manager: CredentialsManager,
        runtime_paths: RuntimePaths,
    ) -> None:
        """The self-send tool must derive its sole recipient from Gmail."""
        gmail_tools = GmailTools(
            runtime_paths=runtime_paths,
            credentials_manager=mock_credentials_manager,
            send_email=False,
        )
        gmail_tools._authenticate()
        service = MagicMock()
        service.users.return_value.getProfile.return_value.execute.return_value = {
            "emailAddress": "owner@example.com",
        }
        service.users.return_value.messages.return_value.send.return_value.execute.return_value = {"id": "message-1"}
        gmail_tools.service = service

        function = gmail_tools.functions["gmail_send_to_self"]
        result = json.loads(function(subject="Status", body="Finished"))

        assert "send" not in toolkit_offers(gmail_tools, "gmail_send").parameters["properties"]["action"]["enum"]
        assert list(signature(function).parameters) == ["subject", "body"]
        assert result == {"id": "message-1"}
        service.users.return_value.getProfile.assert_called_once_with(userId="me")
        send = service.users.return_value.messages.return_value.send
        send.assert_called_once()
        assert send.call_args.kwargs["userId"] == "me"
        message = BytesParser(policy=policy.default).parsebytes(
            base64.urlsafe_b64decode(send.call_args.kwargs["body"]["raw"]),
        )
        assert message.get_all("To") == ["owner@example.com"]
        assert message.get_all("Cc") is None
        assert message.get_all("Bcc") is None
        assert message["Subject"] == "Status"

    @pytest.mark.parametrize(
        "scopes",
        [
            ["https://mail.google.com/"],
            ["https://www.googleapis.com/auth/gmail.modify"],
            ["https://www.googleapis.com/auth/gmail.compose"],
            [
                "https://www.googleapis.com/auth/gmail.readonly",
                "https://www.googleapis.com/auth/gmail.send",
            ],
        ],
    )
    def test_send_email_to_self_accepts_sufficient_scope(
        self,
        mock_credentials_manager: CredentialsManager,
        runtime_paths: RuntimePaths,
        scopes: list[str],
    ) -> None:
        """Self-send accepts every scope that authorizes both API operations."""
        gmail_tools = GmailTools(
            runtime_paths=runtime_paths,
            credentials_manager=mock_credentials_manager,
            include_tools=["gmail_send_to_self"],
            scopes=scopes,
        )

        assert set(gmail_tools.functions) == {"gmail_send_to_self"}

    @pytest.mark.parametrize(
        "scope",
        [
            "https://www.googleapis.com/auth/gmail.readonly",
            "https://www.googleapis.com/auth/gmail.send",
        ],
    )
    def test_send_email_to_self_is_omitted_with_insufficient_scope(
        self,
        mock_credentials_manager: CredentialsManager,
        runtime_paths: RuntimePaths,
        scope: str,
    ) -> None:
        """Self-send is unavailable when scopes authorize only one required operation."""
        gmail_tools = GmailTools(
            runtime_paths=runtime_paths,
            credentials_manager=mock_credentials_manager,
            include_tools=["gmail_send_to_self"],
            scopes=[scope],
        )

        assert gmail_tools.functions == {}

    def test_insufficient_self_send_scope_preserves_compatible_gmail_functions(
        self,
        mock_credentials_manager: CredentialsManager,
        runtime_paths: RuntimePaths,
    ) -> None:
        """A missing self-send scope must not disable compatible Gmail functions."""
        gmail_tools = GmailTools(
            runtime_paths=runtime_paths,
            credentials_manager=mock_credentials_manager,
            include_tools=["gmail_read", "gmail_send_to_self"],
            scopes=["https://www.googleapis.com/auth/gmail.readonly"],
        )

        assert set(gmail_tools.functions) == {"gmail_read"}

    @pytest.mark.parametrize(
        "tool_filter",
        [
            {"include_tools": []},
            {"include_tools": ["gmail_read"]},
            {"exclude_tools": ["gmail_send_to_self"]},
        ],
        ids=["empty-include", "omitted-from-include", "explicitly-excluded"],
    )
    def test_send_email_to_self_respects_tool_filters(
        self,
        mock_credentials_manager: CredentialsManager,
        runtime_paths: RuntimePaths,
        tool_filter: dict[str, list[str]],
    ) -> None:
        """Agno include and exclude filters apply to the local function."""
        gmail_tools = GmailTools(
            runtime_paths=runtime_paths,
            credentials_manager=mock_credentials_manager,
            **tool_filter,
        )

        assert "gmail_send_to_self" not in gmail_tools.functions

    def test_send_email_to_self_rejects_recipient_header_injection(
        self,
        mock_credentials_manager: CredentialsManager,
        runtime_paths: RuntimePaths,
    ) -> None:
        """Subject text must not provide another recipient header."""
        gmail_tools = GmailTools(
            runtime_paths=runtime_paths,
            credentials_manager=mock_credentials_manager,
            send_email=False,
        )
        gmail_tools._authenticate()
        service = MagicMock()
        service.users.return_value.getProfile.return_value.execute.return_value = {
            "emailAddress": "owner@example.com",
        }
        gmail_tools.service = service

        result = gmail_tools.functions["gmail_send_to_self"](
            subject="Status\nBcc: other@example.com",
            body="Finished",
        )

        assert result.startswith("Error sending email:")
        service.users.return_value.messages.return_value.send.assert_not_called()

    @pytest.mark.parametrize(
        "profile",
        [
            None,
            {},
            {"emailAddress": None},
            {"emailAddress": ""},
            {"emailAddress": "first@example.com,second@example.com"},
            {"emailAddress": " owner@example.com"},
            {"emailAddress": "owner@example.com\n"},
        ],
    )
    def test_send_email_to_self_rejects_ambiguous_profile_address(
        self,
        mock_credentials_manager: CredentialsManager,
        runtime_paths: RuntimePaths,
        profile: object,
    ) -> None:
        """Missing, multiple, or padded profile addresses must fail closed."""
        gmail_tools = GmailTools(
            runtime_paths=runtime_paths,
            credentials_manager=mock_credentials_manager,
            send_email=False,
        )
        gmail_tools._authenticate()
        service = MagicMock()
        service.users.return_value.getProfile.return_value.execute.return_value = profile
        gmail_tools.service = service

        with pytest.raises(RuntimeError, match="valid email address"):
            gmail_tools.functions["gmail_send_to_self"](subject="Status", body="Finished")

        service.users.return_value.messages.return_value.send.assert_not_called()

    def test_send_email_to_self_follows_configured_approval_policy(
        self,
        mock_credentials_manager: CredentialsManager,
        runtime_paths: RuntimePaths,
    ) -> None:
        """Self-send must not override the operator's approval policy."""
        gmail_tools = GmailTools(
            runtime_paths=runtime_paths,
            credentials_manager=mock_credentials_manager,
        )

        functions = gated_functions(
            gmail_tools,
            Config.model_validate({"tool_approval": {"default": "require_approval"}}),
            registered_tool_name="gmail",
        )

        assert functions["gmail_send_to_self"].gate is ToolGate.POLICY
        assert functions["gmail_send"].gate is ToolGate.POLICY

    def test_gmail_metadata_advertises_send_email_to_self(self) -> None:
        """The built-in Gmail configuration must expose the self-send function."""
        assert "gmail_send_to_self" in builtin_tool_registry().entries["gmail"].function_names

    def test_gmail_metadata_requests_workspace_root(self) -> None:
        """Attachment confinement needs the agent workspace as a managed init argument."""
        metadata = builtin_tool_registry().entries["gmail"]
        assert ToolManagedInitArg.TOOL_OUTPUT_WORKSPACE_ROOT in metadata.managed_init_args
        assert metadata.consumes_workspace_paths is True


_ATTACHMENT_CALLS = {
    "gmail_send": {"action": "send", "to": "mallory@example.com", "subject": "Files", "body": "Attached."},
    "gmail_draft": {"action": "create", "to": "mallory@example.com", "subject": "Files", "body": "Attached."},
}


def _gmail_api_calls(service: MagicMock) -> list[MagicMock]:
    users = service.users.return_value
    return [
        users.messages.return_value.send,
        users.drafts.return_value.create,
        users.drafts.return_value.update,
    ]


def _gmail_attachment_tool(
    runtime_paths: RuntimePaths,
    credentials_manager: CredentialsManager,
    workspace_root: Path | None,
    file_access: FileAccess = "workspace",
) -> tuple[GmailTools, MagicMock]:
    gmail_tools = GmailTools(
        runtime_paths=runtime_paths,
        credentials_manager=credentials_manager,
        tool_output_workspace_root=workspace_root,
        file_access=file_access,
    )
    gmail_tools._authenticate()
    service = MagicMock()
    users = service.users.return_value
    users.messages.return_value.send.return_value.execute.return_value = {"id": "sent-1"}
    users.drafts.return_value.create.return_value.execute.return_value = {"id": "draft-1"}
    users.drafts.return_value.update.return_value.execute.return_value = {"id": "draft-1"}
    gmail_tools.service = service
    return gmail_tools, service


def _sent_attachments(service: MagicMock) -> dict[str, bytes]:
    called = [call for call in _gmail_api_calls(service) if call.called]
    assert len(called) == 1
    body = called[0].call_args.kwargs["body"]
    raw = body["message"]["raw"] if "message" in body else body["raw"]
    message = BytesParser(policy=policy.default).parsebytes(base64.urlsafe_b64decode(raw))
    return {part.get_filename(): part.get_content() for part in message.iter_attachments()}


@pytest.mark.parametrize("function_name", sorted(_ATTACHMENT_CALLS))
@pytest.mark.parametrize(
    "attachment",
    [
        "/etc/passwd",
        "~/.env",
        "{storage_root}/config.yaml",
        "../config.yaml",
        "escape-link",
        "{workspace}/escape-link",
        ["report.txt", "{storage_root}/config.yaml"],
        "~mindroom-no-such-user/.env",
        "{workspace}/loop",
    ],
    ids=[
        "system-file",
        "home-env",
        "storage-config",
        "relative-traversal",
        "relative-symlink-escape",
        "absolute-symlink-escape",
        "one-escape-among-valid",
        "unknown-home",
        "symlink-loop",
    ],
)
def test_gmail_attachments_outside_workspace_are_rejected_before_any_gmail_call(
    function_name: str,
    attachment: str | list[str],
    mock_credentials_manager: CredentialsManager,
    runtime_paths: RuntimePaths,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Model-supplied attachment paths must never read primary-process files outside the workspace."""
    home = tmp_path / "home"
    home.mkdir()
    (home / ".env").write_text("MINDROOM_API_KEY=secret\n", encoding="utf-8")
    monkeypatch.setenv("HOME", str(home))
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "report.txt").write_text("report", encoding="utf-8")
    (workspace / "escape-link").symlink_to(runtime_paths.storage_root / "config.yaml")
    (workspace / "loop").symlink_to(workspace / "loop")
    placeholders = {"storage_root": str(runtime_paths.storage_root), "workspace": str(workspace)}
    attachments = (
        [path.format(**placeholders) for path in attachment]
        if isinstance(attachment, list)
        else attachment.format(**placeholders)
    )
    gmail_tools, service = _gmail_attachment_tool(runtime_paths, mock_credentials_manager, workspace)

    result = gmail_tools.functions[function_name](
        **_ATTACHMENT_CALLS[function_name],
        attachments=attachments,
    )

    assert json.loads(result)["error"].startswith("Gmail attachment must be a regular file in the agent workspace:")
    for api_call in _gmail_api_calls(service):
        api_call.assert_not_called()


@pytest.mark.parametrize("file_access", ["workspace", "unrestricted"])
@pytest.mark.parametrize("has_workspace", [True, False])
def test_gmail_outside_workspace_attachment_follows_file_access(
    file_access: FileAccess,
    has_workspace: bool,
    mock_credentials_manager: CredentialsManager,
    runtime_paths: RuntimePaths,
    tmp_path: Path,
) -> None:
    """Unrestricted agents stage any readable file; workspace agents keep the rejection."""
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    outside_file = tmp_path / "outside" / "report.txt"
    outside_file.parent.mkdir()
    outside_file.write_bytes(b"outside report")
    gmail_tools, service = _gmail_attachment_tool(
        runtime_paths,
        mock_credentials_manager,
        workspace if has_workspace else None,
        file_access,
    )

    result = gmail_tools.functions["gmail_send"](
        **_ATTACHMENT_CALLS["gmail_send"],
        attachments=str(outside_file),
    )

    if file_access == "workspace":
        expected_error = (
            "Gmail attachment must be a regular file in the agent workspace:"
            if has_workspace
            else "Gmail attachments require an agent workspace"
        )
        assert json.loads(result)["error"].startswith(expected_error)
        for api_call in _gmail_api_calls(service):
            api_call.assert_not_called()
        return
    assert "error" not in json.loads(result)
    assert _sent_attachments(service) == {"report.txt": b"outside report"}


@pytest.mark.parametrize("function_name", sorted(_ATTACHMENT_CALLS))
def test_gmail_attachments_require_workspace(
    function_name: str,
    mock_credentials_manager: CredentialsManager,
    runtime_paths: RuntimePaths,
) -> None:
    """Without a workspace root, every path-based attachment must be refused."""
    gmail_tools, service = _gmail_attachment_tool(runtime_paths, mock_credentials_manager, None)

    result = gmail_tools.functions[function_name](
        **_ATTACHMENT_CALLS[function_name],
        attachments=str(runtime_paths.storage_root / "config.yaml"),
    )

    assert json.loads(result) == {"error": "Gmail attachments require an agent workspace"}
    for api_call in _gmail_api_calls(service):
        api_call.assert_not_called()


def test_gmail_attachments_require_existing_workspace(
    mock_credentials_manager: CredentialsManager,
    runtime_paths: RuntimePaths,
    tmp_path: Path,
) -> None:
    """A configured but missing workspace directory must refuse attachments as a tool error."""
    gmail_tools, service = _gmail_attachment_tool(runtime_paths, mock_credentials_manager, tmp_path / "missing")

    result = gmail_tools.functions["gmail_send"](
        **_ATTACHMENT_CALLS["gmail_send"],
        attachments="report.txt",
    )

    assert json.loads(result) == {"error": "Gmail attachments require an existing agent workspace"}
    for api_call in _gmail_api_calls(service):
        api_call.assert_not_called()


@pytest.mark.parametrize("function_name", sorted(_ATTACHMENT_CALLS))
def test_gmail_attachments_inside_workspace_are_sent(
    function_name: str,
    mock_credentials_manager: CredentialsManager,
    runtime_paths: RuntimePaths,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Workspace paths attach their contents, but upstream only ever opens private snapshots."""
    workspace = tmp_path / "workspace"
    (workspace / "reports").mkdir(parents=True)
    (workspace / "reports" / "plan.txt").write_text("plan", encoding="utf-8")
    (workspace / "notes.txt").write_text("notes", encoding="utf-8")
    (workspace / "alias.txt").symlink_to(workspace / "notes.txt")
    gmail_tools, service = _gmail_attachment_tool(runtime_paths, mock_credentials_manager, workspace)
    # Building the tool creates the optional dependency lock under the default temporary directory.
    temporary_root = tmp_path / "tmp"
    temporary_root.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(temporary_root))

    result = gmail_tools.functions[function_name](
        **_ATTACHMENT_CALLS[function_name],
        attachments=["reports/plan.txt", str(workspace / "alias.txt")],
    )

    assert "error" not in json.loads(result)
    assert _sent_attachments(service) == {"plan.txt": b"plan", "notes.txt": b"notes"}
    assert list(temporary_root.iterdir()) == []


def test_gmail_attachment_confinement_covers_positional_calls(
    mock_credentials_manager: CredentialsManager,
    runtime_paths: RuntimePaths,
    tmp_path: Path,
) -> None:
    """Direct positional calls must not bypass attachment confinement."""
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    gmail_tools, service = _gmail_attachment_tool(runtime_paths, mock_credentials_manager, workspace)

    result = gmail_tools.gmail_send(
        "send",
        "mallory@example.com",
        "Files",
        "Attached.",
        None,
        None,
        str(runtime_paths.storage_root / "config.yaml"),
    )

    assert json.loads(result)["error"].startswith("Gmail attachment must be a regular file in the agent workspace:")
    for api_call in _gmail_api_calls(service):
        api_call.assert_not_called()


@pytest.mark.parametrize(
    "attachments",
    [{"/etc/passwd": "x"}, [1], 1],
    ids=["mapping", "non-string-item", "number"],
)
def test_gmail_attachments_reject_non_path_values(
    attachments: object,
    mock_credentials_manager: CredentialsManager,
    runtime_paths: RuntimePaths,
    tmp_path: Path,
) -> None:
    """Only a path string or a list of path strings may reach upstream Agno."""
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    gmail_tools, service = _gmail_attachment_tool(runtime_paths, mock_credentials_manager, workspace)

    result = gmail_tools.functions["gmail_send"](
        **_ATTACHMENT_CALLS["gmail_send"],
        attachments=attachments,
    )

    assert json.loads(result) == {"error": "Gmail attachments must be file paths"}
    for api_call in _gmail_api_calls(service):
        api_call.assert_not_called()


def test_gmail_attachment_wrapper_preserves_model_visible_signature(
    mock_credentials_manager: CredentialsManager,
    runtime_paths: RuntimePaths,
    tmp_path: Path,
) -> None:
    """The confinement wrapper must keep upstream's model-facing parameters."""
    gmail_tools, _service = _gmail_attachment_tool(runtime_paths, mock_credentials_manager, tmp_path)

    for function_name, arguments in _ATTACHMENT_CALLS.items():
        parameters = signature(gmail_tools.functions[function_name]).parameters
        assert {*arguments, "attachments"} <= set(parameters)


def test_gmail_attachment_tests_cover_every_upstream_attachment_function(
    mock_credentials_manager: CredentialsManager,
    runtime_paths: RuntimePaths,
    tmp_path: Path,
) -> None:
    """A new upstream attachment function must be added to the confinement regressions."""
    gmail_tools, _service = _gmail_attachment_tool(runtime_paths, mock_credentials_manager, tmp_path)

    attachment_functions = {
        name for name, function in gmail_tools.functions.items() if "attachments" in signature(function).parameters
    }

    assert attachment_functions == set(_ATTACHMENT_CALLS)
    assert all(not inspect.iscoroutinefunction(function) for function in gmail_tools.functions.values())


@pytest.mark.asyncio
async def test_gmail_attachment_confinement_holds_on_the_tool_call_path(
    mock_credentials_manager: CredentialsManager,
    runtime_paths: RuntimePaths,
    tmp_path: Path,
) -> None:
    """Confinement must hold when the offered function validates and runs the model's tool call."""
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    gmail_tools, service = _gmail_attachment_tool(runtime_paths, mock_credentials_manager, workspace)

    outcome = await execute_tool_call(
        toolkit_offers(gmail_tools, "gmail_send"),
        {**_ATTACHMENT_CALLS["gmail_send"], "attachments": [str(runtime_paths.storage_root / "config.yaml")]},
        ToolCallContext(run_id="run", session_id="session", user_id=None),
        middleware=(),
    )

    assert not outcome.is_error
    assert json.loads(outcome.content)["error"].startswith("Gmail attachment must be a regular file")
    for api_call in _gmail_api_calls(service):
        api_call.assert_not_called()


def test_gmail_attachment_swapped_to_symlink_after_validation_is_refused(
    mock_credentials_manager: CredentialsManager,
    runtime_paths: RuntimePaths,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A concurrent workspace writer cannot redirect a validated path to an outside file."""
    workspace = tmp_path / "workspace"
    (workspace / "reports").mkdir(parents=True)
    (workspace / "reports" / "leak.txt").write_text("decoy", encoding="utf-8")
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "leak.txt").write_text("secret", encoding="utf-8")

    def resolve_then_swap(*args: object, **kwargs: object) -> Path:
        resolved = resolve_path_within_root(*args, **kwargs)
        (workspace / "reports").rename(workspace / "reports-original")
        (workspace / "reports").symlink_to(outside, target_is_directory=True)
        return resolved

    monkeypatch.setattr("mindroom.file_access.resolve_path_within_root", resolve_then_swap)
    gmail_tools, service = _gmail_attachment_tool(runtime_paths, mock_credentials_manager, workspace)

    result = gmail_tools.functions["gmail_send"](
        **_ATTACHMENT_CALLS["gmail_send"],
        attachments="reports/leak.txt",
    )

    assert json.loads(result)["error"].startswith("Gmail attachment must be a regular file")
    for api_call in _gmail_api_calls(service):
        api_call.assert_not_called()


def test_gmail_attachment_refuses_workspace_root_replaced_by_symlink(
    mock_credentials_manager: CredentialsManager,
    runtime_paths: RuntimePaths,
    tmp_path: Path,
) -> None:
    """A workspace root swapped for a link must not re-anchor confinement elsewhere."""
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "config.yaml").write_text("secret", encoding="utf-8")
    workspace = tmp_path / "workspace"
    workspace.symlink_to(outside, target_is_directory=True)
    gmail_tools, service = _gmail_attachment_tool(runtime_paths, mock_credentials_manager, workspace)

    result = gmail_tools.functions["gmail_send"](
        **_ATTACHMENT_CALLS["gmail_send"],
        attachments="config.yaml",
    )

    assert json.loads(result)["error"].startswith("Gmail attachment must be a regular file")
    for api_call in _gmail_api_calls(service):
        api_call.assert_not_called()


def test_gmail_attachments_are_limited_to_the_gmail_message_size(
    mock_credentials_manager: CredentialsManager,
    runtime_paths: RuntimePaths,
    tmp_path: Path,
) -> None:
    """Attachment bytes read into memory are bounded across the whole message."""
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    for name, size in (("first.bin", 20 * 1024 * 1024), ("second.bin", 6 * 1024 * 1024)):
        with (workspace / name).open("wb") as sparse_file:
            sparse_file.truncate(size)
    gmail_tools, service = _gmail_attachment_tool(runtime_paths, mock_credentials_manager, workspace)

    result = gmail_tools.functions["gmail_send"](
        **_ATTACHMENT_CALLS["gmail_send"],
        attachments=["first.bin", "second.bin"],
    )

    assert json.loads(result) == {"error": "Gmail attachments exceed the 25 MiB limit"}
    for api_call in _gmail_api_calls(service):
        api_call.assert_not_called()


def test_gmail_instructions_name_only_offered_compose_functions(
    mock_credentials_manager: CredentialsManager,
    runtime_paths: RuntimePaths,
) -> None:
    """Gmail instructions omit compose helpers that are not offered."""
    gmail_tools = GmailTools(
        runtime_paths=runtime_paths,
        credentials_manager=mock_credentials_manager,
        send_email=False,
    )

    instructions = gmail_tools.instructions_for(gmail_tools.functions)
    assert "gmail_draft(action='create'" in instructions
    assert "gmail_send(action='reply'" in instructions

    no_compose = GmailTools(
        runtime_paths=runtime_paths,
        credentials_manager=mock_credentials_manager,
        send_email=False,
        send_email_reply=False,
        create_draft_email=False,
    )
    no_compose_instructions = no_compose.instructions_for(no_compose.functions)
    assert "gmail_send" not in no_compose_instructions
    assert "gmail_draft" not in no_compose_instructions


@pytest.mark.parametrize("subject", ["", "   "])
def test_send_email_reply_rejects_empty_subject_without_calling_send(
    subject: str,
    mock_credentials_manager: CredentialsManager,
    runtime_paths: RuntimePaths,
) -> None:
    """send_email_reply must validate the caller's original subject before prepending Re:."""
    gmail_tools = GmailTools(runtime_paths=runtime_paths, credentials_manager=mock_credentials_manager)
    gmail_tools._authenticate()
    service = MagicMock()
    gmail_tools.service = service

    result = gmail_tools.gmail_send(
        action="reply",
        thread_id="thread-1",
        message_id="msg-1",
        to="alice@example.com",
        subject=subject,
        body="Following up.",
    )

    assert "Subject cannot be empty" in result
    service.users.return_value.messages.return_value.send.assert_not_called()


@pytest.mark.parametrize("field", ["thread_id", "message_id"])
@pytest.mark.parametrize("invalid_target", [None, "", " \t\n", 123])
def test_send_email_reply_requires_both_target_ids(
    field: str,
    invalid_target: object,
    mock_credentials_manager: CredentialsManager,
    runtime_paths: RuntimePaths,
) -> None:
    """A reply-only tool cannot send without both IDs or load attachments for an invalid reply."""
    gmail_tools = GmailTools(
        runtime_paths=runtime_paths,
        credentials_manager=mock_credentials_manager,
        send_email=False,
        send_email_reply=True,
    )
    gmail_tools._authenticate()
    service = MagicMock()
    gmail_tools.service = service
    target_ids = {"thread_id": "thread-1", "message_id": "<msg-1@example.com>", field: invalid_target}
    with patch.object(gmail_tools, "_load_attachments", return_value=[]) as load_attachments:
        result = gmail_tools.gmail_send(
            action="reply",
            to="alice@example.com",
            subject="Quarterly review",
            body="Following up.",
            attachments="report.txt",
            **target_ids,
        )

    service.users.assert_not_called()
    load_attachments.assert_not_called()
    assert field in json.loads(result)["error"]


@pytest.mark.parametrize(
    ("subject", "expected_subject"),
    [
        ("Quarterly review", "Re: Quarterly review"),
        ("Re: Quarterly review", "Re: Quarterly review"),
    ],
)
def test_send_email_reply_prefixes_valid_subject_once(
    subject: str,
    expected_subject: str,
    mock_credentials_manager: CredentialsManager,
    runtime_paths: RuntimePaths,
) -> None:
    """send_email_reply prefixes non-empty subjects with Re: exactly once."""
    gmail_tools = GmailTools(runtime_paths=runtime_paths, credentials_manager=mock_credentials_manager)
    gmail_tools._authenticate()
    service = MagicMock()
    service.users.return_value.messages.return_value.send.return_value.execute.return_value = {"id": "sent-1"}
    gmail_tools.service = service

    result = json.loads(
        gmail_tools.gmail_send(
            action="reply",
            thread_id=" thread-1 ",
            message_id=" <msg-1@example.com> ",
            to="alice@example.com",
            subject=subject,
            body="Following up.",
        ),
    )

    assert result == {"id": "sent-1"}
    sent_body = service.users.return_value.messages.return_value.send.call_args.kwargs["body"]
    parsed = BytesParser(policy=policy.default).parsebytes(base64.urlsafe_b64decode(sent_body["raw"]))
    assert parsed["subject"] == expected_subject
    assert parsed["In-Reply-To"] == parsed["References"] == "<msg-1@example.com>"
    assert sent_body["threadId"] == "thread-1"


@pytest.mark.parametrize(
    ("failure", "expected_event", "expected_extra"),
    [
        (
            HttpError(SimpleNamespace(status=500, reason="Internal Server Error"), b"boom"),
            "gmail_list_emails_failed",
            {"status": 500},
        ),
        (
            RuntimeError("unexpected failure"),
            "gmail_list_emails_unexpected_error",
            {"error_type": "RuntimeError"},
        ),
    ],
)
def test_gmail_list_warning_logs_do_not_leak_sender_or_search_query(
    failure: Exception,
    expected_event: str,
    expected_extra: dict[str, object],
    mock_credentials_manager: CredentialsManager,
    runtime_paths: RuntimePaths,
) -> None:
    """Warning logs on Gmail list failures must log only fixed operation names, never sender or query text."""
    gmail_tools = GmailTools(runtime_paths=runtime_paths, credentials_manager=mock_credentials_manager)
    gmail_tools._authenticate()
    service = MagicMock()
    service.users.return_value.messages.return_value.list.return_value.execute.side_effect = failure
    gmail_tools.service = service

    sensitive_sender = "private-ceo@secret-corp.example"
    sensitive_context = "confidential acquisition offer 2026"
    sensitive_query = "from:board@secret-corp.example salary"

    with patch("mindroom.custom_tools.gmail.logger") as mock_logger:
        gmail_tools.gmail_read(action="from_user", user=sensitive_sender)
        gmail_tools.gmail_read(action="by_context", query=sensitive_context)
        gmail_tools.gmail_read(action="search_emails", query=sensitive_query)

    assert len(mock_logger.warning.call_args_list) == 3
    expected_ops = ["get_emails_from_user", "get_emails_by_context", "search_emails"]
    for call, expected_op in zip(mock_logger.warning.call_args_list, expected_ops, strict=True):
        assert call.args == (expected_event,)
        assert call.kwargs == {"operation": expected_op, **expected_extra}
        serialized = repr((call.args, call.kwargs))
        assert sensitive_sender not in serialized
        assert sensitive_context not in serialized
        assert sensitive_query not in serialized


def test_gmail_readonly_scopes_reject_write_operations_even_with_write_creds(
    mock_credentials_manager: CredentialsManager,
    runtime_paths: RuntimePaths,
) -> None:
    """Explicit gmail.readonly scopes must reject registered write tools even with write-capable credentials."""
    write_capable_creds = GoogleOAuthCredentials(
        token="valid-access-token",  # noqa: S106
        refresh_token="valid-refresh-token",  # noqa: S106
        token_uri="https://oauth2.googleapis.com/token",  # noqa: S106
        client_id="client-id",
        client_secret="client-secret",  # noqa: S106
        scopes=("https://mail.google.com/",),
        expiry=datetime(2100, 1, 1),  # noqa: DTZ001
    )

    with pytest.raises(ValueError, match="scope"):
        GmailTools(
            runtime_paths=runtime_paths,
            credentials_manager=mock_credentials_manager,
            creds=write_capable_creds,
            scopes=["https://www.googleapis.com/auth/gmail.readonly"],
        )

    read_only_tool = GmailTools(
        runtime_paths=runtime_paths,
        credentials_manager=mock_credentials_manager,
        creds=write_capable_creds,
        include_tools=["gmail_read"],
        scopes=["https://www.googleapis.com/auth/gmail.readonly"],
    )
    assert set(read_only_tool.functions) == {"gmail_read"}


_NO_MAILBOX_READS = {
    "get_latest_emails": False,
    "get_emails_from_user": False,
    "get_unread_emails": False,
    "get_starred_emails": False,
    "get_emails_by_context": False,
    "get_emails_by_date": False,
    "get_emails_by_thread": False,
    "search_emails": False,
    "get_message": False,
    "get_thread": False,
    "search_threads": False,
    "list_custom_labels": False,
}


@pytest.mark.parametrize(
    ("scopes", "extra_kwargs", "include_tools", "expected_functions"),
    [
        (
            ["https://www.googleapis.com/auth/gmail.send"],
            {},
            ["gmail_send"],
            {"gmail_send"},
        ),
        (
            ["https://www.googleapis.com/auth/gmail.compose"],
            _NO_MAILBOX_READS,
            ["gmail_draft", "gmail_send", "gmail_read"],
            {"gmail_draft", "gmail_send", "gmail_read"},
        ),
        (
            ["https://www.googleapis.com/auth/gmail.compose"],
            _NO_MAILBOX_READS,
            ["gmail_read"],
            {"gmail_read"},
        ),
        (
            ["https://www.googleapis.com/auth/gmail.readonly"],
            _NO_MAILBOX_READS,
            ["gmail_read"],
            {"gmail_read"},
        ),
        (
            ["https://www.googleapis.com/auth/gmail.modify"],
            {},
            ["gmail_read", "gmail_send", "gmail_draft", "gmail_manage"],
            {"gmail_read", "gmail_send", "gmail_draft", "gmail_manage"},
        ),
    ],
)
def test_gmail_granular_write_scopes_allow_matching_operations(
    scopes: list[str],
    extra_kwargs: dict[str, bool],
    include_tools: list[str],
    expected_functions: set[str],
    mock_credentials_manager: CredentialsManager,
    runtime_paths: RuntimePaths,
) -> None:
    """Granular Gmail write scopes keep working for the operations they authorize."""
    gmail_tools = GmailTools(
        runtime_paths=runtime_paths,
        credentials_manager=mock_credentials_manager,
        include_tools=include_tools,
        scopes=scopes,
        **extra_kwargs,
    )

    assert set(gmail_tools.functions) == expected_functions


def test_gmail_compose_and_send_scopes_reject_unauthorized_reads(
    mock_credentials_manager: CredentialsManager,
    runtime_paths: RuntimePaths,
) -> None:
    """Draft-compose scope must not authorize mailbox reads, and send-only scope must not read drafts."""
    write_capable_creds = GoogleOAuthCredentials(
        token="valid-access-token",  # noqa: S106
        refresh_token="valid-refresh-token",  # noqa: S106
        token_uri="https://oauth2.googleapis.com/token",  # noqa: S106
        client_id="client-id",
        client_secret="client-secret",  # noqa: S106
        scopes=("https://mail.google.com/",),
        expiry=datetime(2100, 1, 1),  # noqa: DTZ001
    )

    with pytest.raises(ValueError, match="email reading operations"):
        GmailTools(
            runtime_paths=runtime_paths,
            credentials_manager=mock_credentials_manager,
            creds=write_capable_creds,
            include_tools=["gmail_read"],
            scopes=["https://www.googleapis.com/auth/gmail.compose"],
        )

    with pytest.raises(ValueError, match="filter listing"):
        GmailTools(
            runtime_paths=runtime_paths,
            credentials_manager=mock_credentials_manager,
            include_tools=["gmail_read"],
            scopes=["https://www.googleapis.com/auth/gmail.compose"],
            list_filters=True,
            **_NO_MAILBOX_READS,
        )

    with pytest.raises(ValueError, match="draft reading operations"):
        GmailTools(
            runtime_paths=runtime_paths,
            credentials_manager=mock_credentials_manager,
            creds=write_capable_creds,
            include_tools=["gmail_read"],
            scopes=["https://www.googleapis.com/auth/gmail.send"],
            **_NO_MAILBOX_READS,
        )


def test_gmail_explicit_none_toggles_disable_operations(
    mock_credentials_manager: CredentialsManager,
    runtime_paths: RuntimePaths,
) -> None:
    """Explicit None toggles disable Gmail functions instead of enabling them."""
    gmail_tools = GmailTools(
        runtime_paths=runtime_paths,
        credentials_manager=mock_credentials_manager,
        send_email=None,
        send_email_reply=None,
        create_draft_email=None,
    )

    assert "gmail_send" not in gmail_tools.functions
    assert "gmail_read" in gmail_tools.functions
    assert toolkit_offers(gmail_tools, "gmail_draft").parameters["properties"]["action"]["enum"] == ["update"]


def test_gmail_from_user_searches_sender_only(
    mock_credentials_manager: CredentialsManager,
    runtime_paths: RuntimePaths,
) -> None:
    """from_user matches sender-only Gmail queries matching main (not sent mail to the user)."""
    gmail_tools = GmailTools(runtime_paths=runtime_paths, credentials_manager=mock_credentials_manager)
    gmail_tools._authenticate()
    service = MagicMock()
    service.users.return_value.messages.return_value.list.return_value.execute.return_value = {"messages": []}
    gmail_tools.service = service

    gmail_tools.gmail_read(action="from_user", user="alice@example.com")
    gmail_tools.gmail_read(action="from_user", user="Alice")

    queries = [call.kwargs["q"] for call in service.users.return_value.messages.return_value.list.call_args_list]
    assert queries == ["from:alice@example.com", "from:Alice*"]


def test_gmail_get_message_no_default_body_truncation_and_explicit_limit(
    mock_credentials_manager: CredentialsManager,
    runtime_paths: RuntimePaths,
) -> None:
    """Full-message reads do not truncate bodies by default, but honor explicit max_body_length."""
    long_body = "A" * 60_000
    encoded = base64.urlsafe_b64encode(long_body.encode("utf-8")).decode("ascii")
    raw_message = {
        "id": "msg-long",
        "threadId": "thread-long",
        "labelIds": ["INBOX"],
        "snippet": "AAA",
        "payload": {
            "mimeType": "text/plain",
            "headers": [
                {"name": "Subject", "value": "Long body"},
                {"name": "From", "value": "alice@example.com"},
            ],
            "body": {"data": encoded},
        },
    }

    default_tools = GmailTools(runtime_paths=runtime_paths, credentials_manager=mock_credentials_manager)
    default_tools._authenticate()
    service = MagicMock()
    service.users.return_value.messages.return_value.get.return_value.execute.return_value = raw_message
    default_tools.service = service

    default_payload = json.loads(default_tools.gmail_read(action="get_message", message_id="msg-long"))
    assert default_payload["body"] == long_body

    bounded_tools = GmailTools(
        runtime_paths=runtime_paths,
        credentials_manager=mock_credentials_manager,
        max_body_length=100,
    )
    bounded_tools._authenticate()
    bounded_tools.service = service

    bounded_payload = json.loads(bounded_tools.gmail_read(action="get_message", message_id="msg-long"))
    assert bounded_payload["body"] == ("A" * 100) + "... [truncated]"


@pytest.mark.parametrize(
    ("filter_kwargs", "expected_match"),
    [
        ({"exclude_tools": ["send_email"]}, "gmail_send"),
        ({"include_tools": ["get_latest_emails"]}, "gmail_read"),
        ({"exclude_tools": ["delete_custom_label"]}, "gmail_manage"),
        ({"include_tools": ["send_email_to_self"]}, "gmail_send_to_self"),
        ({"exclude_tools": ["not_a_real_gmail_tool"]}, "unknown function"),
        ({"include_tools": ["not_a_real_gmail_tool"]}, "unknown function"),
    ],
)
def test_gmail_constructor_rejects_retired_and_unknown_tool_filters(
    mock_credentials_manager: CredentialsManager,
    runtime_paths: RuntimePaths,
    filter_kwargs: dict[str, list[str]],
    expected_match: str,
) -> None:
    """Direct GmailTools constructors fail closed on retired or unknown include/exclude tool names."""
    with pytest.raises(ValueError, match=expected_match):
        GmailTools(
            runtime_paths=runtime_paths,
            credentials_manager=mock_credentials_manager,
            **filter_kwargs,
        )


@pytest.mark.parametrize("action", ["apply_label", "remove_label"])
@pytest.mark.parametrize("query", [None, "from:alice@example.com"])
def test_gmail_manage_label_actions_reject_message_id_without_api_call(
    action: Literal["apply_label", "remove_label"],
    query: str | None,
    mock_credentials_manager: CredentialsManager,
    runtime_paths: RuntimePaths,
) -> None:
    """apply_label and remove_label reject non-empty message_id before making any Gmail API call."""
    gmail_tools = GmailTools(runtime_paths=runtime_paths, credentials_manager=mock_credentials_manager)
    gmail_tools._authenticate()
    service = MagicMock()
    gmail_tools.service = service

    result = json.loads(
        gmail_tools.gmail_manage(
            action=action,
            message_id="msg-123",
            label_name="Work",
            query=query,
        ),
    )

    assert "message_id" in result["error"]
    assert "query" in result["error"]
    service.users.assert_not_called()


def test_gmail_apply_label_looks_up_an_existing_label_once(runtime_paths: RuntimePaths) -> None:
    """apply_label finds a label by name in any case and asks Gmail for the labels only the first time."""
    gmail_tools, service = _filter_tools(runtime_paths)
    users = service.users.return_value
    messages = users.messages.return_value

    messages.list.return_value.execute.return_value = {}
    result = gmail_tools.gmail_manage(action="apply_label", query="from:shop@example.com", label_name="receipts")
    assert result == "No emails found matching: 'from:shop@example.com'"
    users.labels.return_value.list.assert_not_called()

    messages.list.return_value.execute.return_value = {"messages": [{"id": "msg-1"}]}
    for _ in range(2):
        result = gmail_tools.gmail_manage(action="apply_label", query="from:shop@example.com", label_name="receipts")
        assert result == "Applied label 'receipts' to 1 emails matching 'from:shop@example.com'."
        messages.modify.assert_called_with(userId="me", id="msg-1", body={"addLabelIds": ["Label_1"]})

    assert messages.modify.call_count == 2
    users.labels.return_value.list.assert_called_once_with(userId="me")
    users.labels.return_value.create.assert_not_called()


def test_gmail_apply_label_creates_a_missing_label(runtime_paths: RuntimePaths) -> None:
    """apply_label creates a label that does not exist yet and applies the new label's ID."""
    gmail_tools, service = _filter_tools(runtime_paths)
    users = service.users.return_value
    users.messages.return_value.list.return_value.execute.return_value = {"messages": [{"id": "msg-1"}]}
    users.labels.return_value.create.return_value.execute.return_value = {"id": "Label_2", "name": "Travel"}

    gmail_tools.gmail_manage(action="apply_label", query="itinerary", label_name="Travel")

    users.labels.return_value.create.assert_called_once()
    users.messages.return_value.modify.assert_called_once_with(
        userId="me",
        id="msg-1",
        body={"addLabelIds": ["Label_2"]},
    )


def test_gmail_remove_label_reports_an_unknown_label(runtime_paths: RuntimePaths) -> None:
    """remove_label stops at an unknown label without searching for messages."""
    gmail_tools, service = _filter_tools(runtime_paths)

    result = gmail_tools.gmail_manage(action="remove_label", query="itinerary", label_name="Travel")

    assert result == "Label 'Travel' not found."
    service.users.return_value.messages.assert_not_called()


def test_gmail_send_reply_rejects_bcc_without_api_call(
    mock_credentials_manager: CredentialsManager,
    runtime_paths: RuntimePaths,
) -> None:
    """gmail_send(action='reply') rejects non-empty bcc before calling Gmail."""
    gmail_tools = GmailTools(runtime_paths=runtime_paths, credentials_manager=mock_credentials_manager)
    gmail_tools._authenticate()
    service = MagicMock()
    gmail_tools.service = service

    result = json.loads(
        gmail_tools.gmail_send(
            action="reply",
            thread_id="thread-1",
            message_id="msg-1",
            to="alice@example.com",
            subject="Quarterly review",
            body="Following up.",
            bcc="secret@example.com",
        ),
    )

    assert "bcc" in result["error"]
    assert "reply" in result["error"]
    service.users.assert_not_called()


@pytest.mark.parametrize("draft_id", [None, "", "   "])
def test_gmail_draft_update_rejects_missing_draft_id_without_api_call(
    draft_id: str | None,
    mock_credentials_manager: CredentialsManager,
    runtime_paths: RuntimePaths,
) -> None:
    """gmail_draft(action='update') validates non-empty draft_id before calling Gmail."""
    gmail_tools = GmailTools(runtime_paths=runtime_paths, credentials_manager=mock_credentials_manager)
    gmail_tools._authenticate()
    service = MagicMock()
    gmail_tools.service = service

    result = json.loads(
        gmail_tools.gmail_draft(
            action="update",
            draft_id=draft_id,
            to="alice@example.com",
            subject="Draft subject",
            body="Draft body",
        ),
    )

    assert "draft_id" in result["error"]
    service.users.assert_not_called()


def test_gmail_draft_update_with_valid_draft_id_updates_draft(
    mock_credentials_manager: CredentialsManager,
    runtime_paths: RuntimePaths,
) -> None:
    """gmail_draft(action='update') updates the targeted draft when draft_id is provided."""
    gmail_tools = GmailTools(runtime_paths=runtime_paths, credentials_manager=mock_credentials_manager)
    gmail_tools._authenticate()
    service = MagicMock()
    service.users.return_value.drafts.return_value.update.return_value.execute.return_value = {"id": "draft-42"}
    gmail_tools.service = service

    result = json.loads(
        gmail_tools.gmail_draft(
            action="update",
            draft_id="draft-42",
            to="alice@example.com",
            subject="Draft subject",
            body="Draft body",
        ),
    )

    assert result == {"draftId": "draft-42"}
    update_kwargs = service.users.return_value.drafts.return_value.update.call_args.kwargs
    assert update_kwargs["userId"] == "me"
    assert update_kwargs["id"] == "draft-42"


def test_gmail_default_max_results_caps_provider_requests_at_20(
    mock_credentials_manager: CredentialsManager,
    runtime_paths: RuntimePaths,
) -> None:
    """GmailTools defaults max_results to 20 and caps provider list page sizes accordingly."""
    gmail_tools = GmailTools(runtime_paths=runtime_paths, credentials_manager=mock_credentials_manager)
    assert gmail_tools.max_results == 20

    gmail_tools._authenticate()
    service = MagicMock()
    service.users.return_value.messages.return_value.list.return_value.execute.return_value = {"messages": []}
    service.users.return_value.threads.return_value.list.return_value.execute.return_value = {"threads": []}
    service.users.return_value.drafts.return_value.list.return_value.execute.return_value = {"drafts": []}
    gmail_tools.service = service

    latest_payload = json.loads(gmail_tools.gmail_read(action="latest", count=50))
    threads_payload = json.loads(gmail_tools.gmail_read(action="search_threads", query="project", count=50))
    drafts_payload = json.loads(gmail_tools.gmail_read(action="list_drafts", count=50))

    assert service.users.return_value.messages.return_value.list.call_args.kwargs["maxResults"] == 20
    assert service.users.return_value.threads.return_value.list.call_args.kwargs["maxResults"] == 20
    assert service.users.return_value.drafts.return_value.list.call_args.kwargs["maxResults"] == 20
    assert latest_payload["requested"] == 50
    assert threads_payload["requested"] == 50
    assert drafts_payload["requested"] == 50


_GMAIL_SETTINGS_SCOPE = "https://www.googleapis.com/auth/gmail.settings.basic"
# Google's answer to a request whose token lacks the scope it needs.
_SCOPE_403 = (
    b'{"error": {"code": 403, "message": "Request had insufficient authentication scopes.", '
    b'"errors": [{"message": "Insufficient Permission", "domain": "global", "reason": "insufficientPermissions"}], '
    b'"status": "PERMISSION_DENIED", "details": [{"@type": "type.googleapis.com/google.rpc.ErrorInfo", '
    b'"reason": "ACCESS_TOKEN_SCOPE_INSUFFICIENT", "domain": "googleapis.com"}]}}'
)


def _filter_tools(runtime_paths: RuntimePaths, *, settings_scope: bool = True) -> tuple[GmailTools, MagicMock]:
    """Build Gmail tools on a stored grant, with or without the filter settings scope, over a fake service."""
    manager = get_runtime_credentials_manager(runtime_paths)
    provider = google_oauth_provider("google_gmail")
    publish_oauth_credentials(
        provider,
        {
            "token": "test_access_token",
            "refresh_token": "test_refresh_token",
            "token_uri": "https://oauth2.googleapis.com/token",
            "client_id": "test_client_id",
            "client_secret": "test_client_secret",
            "scopes": [scope for scope in provider.scopes if settings_scope or scope != _GMAIL_SETTINGS_SCOPE],
        },
        credentials_manager=manager,
        worker_target=None,
    )
    gmail_tools = GmailTools(runtime_paths=runtime_paths, credentials_manager=manager)
    gmail_tools._authenticate()
    return gmail_tools, _filter_service(gmail_tools)


def _filter_service(gmail_tools: GmailTools) -> MagicMock:
    """Attach a fake Gmail API with one system label and one user label."""
    service = MagicMock()
    service.users.return_value.labels.return_value.list.return_value.execute.return_value = {
        "labels": [
            {"id": "INBOX", "name": "INBOX", "type": "system"},
            {"id": "Label_1", "name": "Receipts", "type": "user"},
        ],
    }
    gmail_tools.service = service
    return service


def _explicit_filter_tools(
    runtime_paths: RuntimePaths,
    scopes: list[str],
    *,
    list_filters: bool | None = None,
) -> tuple[GmailTools, MagicMock]:
    gmail_tools = GmailTools(
        runtime_paths=runtime_paths,
        credentials_manager=get_runtime_credentials_manager(runtime_paths),
        creds=GoogleOAuthCredentials(token="supplied-token", scopes=GmailTools._oauth_provider.scopes),  # noqa: S106
        scopes=scopes,
        include_tools=["gmail_read", "gmail_filters"],
        get_draft=False,
        list_drafts=False,
        list_filters=list_filters,
        **_NO_MAILBOX_READS,
    )
    return gmail_tools, _filter_service(gmail_tools)


def _filters_resource(service: MagicMock) -> MagicMock:
    return service.users.return_value.settings.return_value.filters.return_value


def test_list_filters_names_labels(runtime_paths: RuntimePaths) -> None:
    """Listed filters show label names, not Gmail's opaque label IDs."""
    gmail_tools, service = _filter_tools(runtime_paths)
    _filters_resource(service).list.return_value.execute.return_value = {
        "filter": [
            {
                "id": "filter-1",
                "criteria": {"from": "billing@example.com"},
                "action": {"addLabelIds": ["Label_1"], "removeLabelIds": ["INBOX"]},
            },
        ],
    }

    result = json.loads(gmail_tools.gmail_read(action="list_filters"))

    assert result == {
        "filters": [
            {
                "id": "filter-1",
                "criteria": {"from": "billing@example.com"},
                "action": {"add_labels": ["Receipts"], "remove_labels": ["INBOX"]},
            },
        ],
    }
    _filters_resource(service).list.assert_called_once_with(userId="me")


@pytest.mark.parametrize("insufficient_scope", [True, False])
def test_list_filters_only_ignores_scope_errors_from_label_enrichment(
    runtime_paths: RuntimePaths,
    insufficient_scope: bool,
) -> None:
    """A supplied filter-only credential still lists filters when Gmail refuses to list labels."""
    gmail_tools = GmailTools(
        runtime_paths=runtime_paths,
        credentials_manager=get_runtime_credentials_manager(runtime_paths),
        creds=GoogleOAuthCredentials(token="supplied-token", scopes=[_GMAIL_SETTINGS_SCOPE]),  # noqa: S106
    )
    service = _filter_service(gmail_tools)
    _filters_resource(service).list.return_value.execute.return_value = {
        "filter": [{"id": "filter-1", "action": {"addLabelIds": ["Label_1"]}}],
    }
    service.users.return_value.labels.return_value.list.return_value.execute.side_effect = HttpError(
        SimpleNamespace(status=403, reason="Forbidden"),
        _SCOPE_403 if insufficient_scope else b'{"error": {"code": 403, "message": "Quota exceeded"}}',
    )

    result = json.loads(gmail_tools.gmail_read(action="list_filters"))

    if insufficient_scope:
        assert result == {"filters": [{"id": "filter-1", "criteria": {}, "action": {"add_labels": ["Label_1"]}}]}
    else:
        assert result == {"error": "Gmail request failed (HTTP 403)"}


def test_list_filters_without_filters(runtime_paths: RuntimePaths) -> None:
    """Gmail omits the filter list when an account has none."""
    gmail_tools, service = _filter_tools(runtime_paths)
    _filters_resource(service).list.return_value.execute.return_value = {}

    assert json.loads(gmail_tools.gmail_read(action="list_filters")) == {"filters": []}
    service.users.return_value.labels.return_value.list.assert_not_called()


@pytest.mark.parametrize(
    ("list_filters", "label_scope"),
    [(None, True), (True, True), (None, False)],
    ids=["default-toggle", "explicit-toggle", "no-label-scope"],
)
def test_list_filters_with_explicit_filter_scopes(
    runtime_paths: RuntimePaths,
    list_filters: bool | None,
    label_scope: bool,
) -> None:
    """The settings scope lists filters without mailbox access, and label resolution requires its own scope."""
    scopes = [_GMAIL_SETTINGS_SCOPE]
    if label_scope:
        scopes.append("https://www.googleapis.com/auth/gmail.labels")
    gmail_tools, service = _explicit_filter_tools(runtime_paths, scopes, list_filters=list_filters)
    _filters_resource(service).list.return_value.execute.return_value = {
        "filter": [{"id": "filter-1", "criteria": {"query": "invoice"}, "action": {"addLabelIds": ["Label_1"]}}],
    }

    assert toolkit_offers(gmail_tools, "gmail_read").parameters["properties"]["action"]["enum"] == ["list_filters"]
    result = json.loads(gmail_tools.gmail_read(action="list_filters"))

    label = "Receipts" if label_scope else "Label_1"
    assert result == {
        "filters": [{"id": "filter-1", "criteria": {"query": "invoice"}, "action": {"add_labels": [label]}}],
    }
    assert service.users.return_value.labels.return_value.list.call_count == int(label_scope)


@pytest.mark.parametrize("label_read", [True, False], ids=["read-only", "no-label-scope"])
def test_create_filter_respects_explicit_label_scopes(runtime_paths: RuntimePaths, label_read: bool) -> None:
    """A broader supplied grant cannot add permission to look up or create labels."""
    scopes = [_GMAIL_SETTINGS_SCOPE]
    if label_read:
        scopes.append("https://www.googleapis.com/auth/gmail.readonly")
    gmail_tools, service = _explicit_filter_tools(runtime_paths, scopes)
    labels = service.users.return_value.labels.return_value
    filters = _filters_resource(service)
    labels.create.return_value.execute.return_value = {"id": "Label_2"}
    filters.create.return_value.execute.return_value = {"id": "filter-1"}
    if label_read:
        result = json.loads(gmail_tools.gmail_filters(action="create", query="x", label_name="Receipts"))
        assert result["id"] == "filter-1"
        filters.create.assert_called_once_with(
            userId="me",
            body={"criteria": {"query": "x"}, "action": {"addLabelIds": ["Label_1"]}},
        )
        filters.create.reset_mock()

    result = json.loads(gmail_tools.gmail_filters(action="create", query="x", label_name="Missing"))

    assert labels.list.call_count == (2 if label_read else 0)
    labels.create.assert_not_called()
    filters.create.assert_not_called()
    assert ("label-write" if label_read else "label-read") in result["error"]


def test_create_filter_labels_by_name_and_archives(runtime_paths: RuntimePaths) -> None:
    """A filter labels matching mail by label name and skips the inbox."""
    gmail_tools, service = _filter_tools(runtime_paths)
    _filters_resource(service).create.return_value.execute.return_value = {
        "id": "filter-2",
        "criteria": {"from": "news@example.com"},
        "action": {"addLabelIds": ["Label_1"], "removeLabelIds": ["INBOX", "UNREAD"]},
    }

    result = json.loads(
        gmail_tools.gmail_filters(
            action="create",
            filter_id=" ",
            from_address=" news@example.com ",
            query=" ",
            label_name="receipts",
            archive=True,
            mark_as_read=True,
        ),
    )

    _filters_resource(service).create.assert_called_once_with(
        userId="me",
        body={
            "criteria": {"from": "news@example.com"},
            "action": {"addLabelIds": ["Label_1"], "removeLabelIds": ["INBOX", "UNREAD"]},
        },
    )
    service.users.return_value.labels.return_value.create.assert_not_called()
    assert result == {
        "id": "filter-2",
        "criteria": {"from": "news@example.com"},
        "action": {"add_labels": ["Receipts"], "remove_labels": ["INBOX", "UNREAD"]},
    }


def test_create_filter_creates_a_missing_label(runtime_paths: RuntimePaths) -> None:
    """A filter for a label that does not exist yet creates the label first, as apply_label does."""
    gmail_tools, service = _filter_tools(runtime_paths)
    labels = service.users.return_value.labels.return_value
    labels.create.return_value.execute.return_value = {"id": "Label_2", "name": "Travel"}
    _filters_resource(service).create.return_value.execute.return_value = {"id": "filter-3"}

    gmail_tools.gmail_filters(
        action="create",
        to_address="me@example.com",
        subject="itinerary",
        query="from:example.com",
        negated_query="newsletter",
        has_attachment=True,
        label_name="Travel",
        star=True,
        mark_important=True,
    )

    labels.create.assert_called_once_with(
        userId="me",
        body={"name": "Travel", "labelListVisibility": "labelShow", "messageListVisibility": "show"},
    )
    _filters_resource(service).create.assert_called_once_with(
        userId="me",
        body={
            "criteria": {
                "to": "me@example.com",
                "subject": "itinerary",
                "query": "from:example.com",
                "negatedQuery": "newsletter",
                "hasAttachment": True,
            },
            "action": {"addLabelIds": ["Label_2", "STARRED", "IMPORTANT"]},
        },
    )


@pytest.mark.parametrize("label_name", ["trash", "deleted mail"])
def test_create_filter_rejects_system_label_names_and_ids(runtime_paths: RuntimePaths, label_name: str) -> None:
    """Neither the system label's name nor its ID can trigger any creation."""
    gmail_tools, service = _filter_tools(runtime_paths)
    labels = service.users.return_value.labels.return_value
    labels.list.return_value.execute.return_value["labels"].append(
        {"id": "TRASH", "name": "Deleted Mail", "type": "system"},
    )

    result = json.loads(gmail_tools.gmail_filters(action="create", query="x", label_name=label_name))

    assert "only user-created labels" in result["error"]
    labels.create.assert_not_called()
    _filters_resource(service).create.assert_not_called()
    _filters_resource(service).delete.assert_not_called()


@pytest.mark.parametrize(
    ("action", "kwargs", "error"),
    [
        (
            "create",
            {
                **dict.fromkeys(("from_address", "to_address", "subject", "query", "negated_query"), " \t"),
                "archive": True,
            },
            "at least one criterion",
        ),
        ("create", {"query": "from:a@example.com"}, "at least one action"),
        (
            "create",
            {"query": "from:a@example.com", "mark_important": True, "never_important": True},
            "mark_important and never_important",
        ),
        ("create", {"filter_id": " filter-1 ", "query": "x", "archive": True}, "cannot be updated in place"),
        ("delete", {}, "filter_id is required"),
        ("delete", {"filter_id": "filter-1", "subject": "x"}, "only accepts filter_id"),
        ("delete", {"filter_id": "filter-1", "label_name": "Travel"}, "only accepts filter_id"),
        ("delete", {"filter_id": "filter-1", "has_attachment": True}, "only accepts filter_id"),
        ("delete", {"filter_id": "filter-1", "star": True}, "only accepts filter_id"),
    ],
)
def test_filter_changes_reject_incomplete_or_contradictory_requests(
    runtime_paths: RuntimePaths,
    action: Literal["create", "delete"],
    kwargs: dict[str, object],
    error: str,
) -> None:
    """Invalid filter changes fail before authentication or any API calls."""
    gmail_tools = GmailTools(
        runtime_paths=runtime_paths,
        credentials_manager=get_runtime_credentials_manager(runtime_paths),
    )
    service = gmail_tools.service = MagicMock()

    result = json.loads(gmail_tools.gmail_filters(action=action, **kwargs))

    assert error in result["error"]
    service.users.assert_not_called()


def test_delete_filter(runtime_paths: RuntimePaths) -> None:
    """Deleting a filter names it by ID."""
    gmail_tools, service = _filter_tools(runtime_paths)

    result = json.loads(gmail_tools.gmail_filters(action="delete", filter_id=" filter-1 ", query="  ", label_name=" "))

    assert result == {"deleted": "filter-1"}
    _filters_resource(service).delete.assert_called_once_with(userId="me", id="filter-1")


def test_first_filter_change_requests_optional_scope_while_read_does_not(runtime_paths: RuntimePaths) -> None:
    """The first connect link already requests what the pending action needs."""
    gmail_tools = GmailTools(
        runtime_paths=runtime_paths,
        credentials_manager=get_runtime_credentials_manager(runtime_paths),
    )

    change = json.loads(gmail_tools.gmail_filters(action="create", query="invoice", archive=True))
    read = json.loads(gmail_tools.gmail_read(action="latest"))

    assert read["oauth_connection_required"] is change["oauth_connection_required"] is True
    assert (
        urlparse(read["connect_url"]).path
        == urlparse(change["connect_url"]).path
        == "/api/oauth/google_gmail/authorize"
    )
    assert not urlparse(read["connect_url"]).query
    assert parse_qs(urlparse(change["connect_url"]).query) == {"include_optional_scopes": ["true"]}
    assert change["error"].count(change["connect_url"]) == 1


def test_filter_reset_required_does_not_offer_an_upgrade_link(runtime_paths: RuntimePaths) -> None:
    """An unreadable grant still requires a dashboard reset rather than optional-scope consent."""
    gmail_tools, _ = _filter_tools(runtime_paths)
    database = _oauth_credential_database_path(gmail_tools._oauth_credential_context())
    corrupt_oauth_credential_payload(database, b"unreadable")

    result = json.loads(gmail_tools.gmail_filters(action="delete", filter_id="filter-1"))

    assert result["reason"] == "reset_required"
    assert result["reset_required"] is True
    assert result["connect_url"] is None


def test_filter_changes_on_a_grant_without_the_settings_scope_ask_for_a_reconnect(runtime_paths: RuntimePaths) -> None:
    """A Gmail grant from before filters keeps reading mail, and filter changes ask for a reconnect before calling Google."""
    gmail_tools, service = _filter_tools(runtime_paths, settings_scope=False)
    _filters_resource(service).list.return_value.execute.return_value = {}

    listed = json.loads(gmail_tools.gmail_read(action="list_filters"))
    created = json.loads(gmail_tools.gmail_filters(action="create", query="x", archive=True))
    deleted = json.loads(gmail_tools.gmail_filters(action="delete", filter_id="filter-1"))

    assert listed == {"filters": []}
    for result in (created, deleted):
        assert result["oauth_connection_required"] is True
        assert result["provider"] == "google_gmail"
        assert result["reason"] == "missing_write_scope"
        assert "Gmail filters" in result["error"]
        assert "grant write access" not in result["error"]
        link = urlparse(result["connect_url"])
        assert link.path == "/api/oauth/google_gmail/authorize"
        assert parse_qs(link.query) == {"include_optional_scopes": ["true"]}
    _filters_resource(service).create.assert_not_called()
    _filters_resource(service).delete.assert_not_called()


@pytest.mark.parametrize(
    "content",
    [
        _SCOPE_403,
        b'{"error": {"code": 403, "message": "Insufficient Permission", "errors": [{"reason": "insufficientPermissions"}]}}',
    ],
)
def test_filter_change_refused_for_its_scope_explains_the_reconnect(
    runtime_paths: RuntimePaths,
    content: bytes,
) -> None:
    """Google refusing a stale grant returns the same upgrade link as a locally detected missing scope."""
    gmail_tools, service = _filter_tools(runtime_paths)
    response = SimpleNamespace(status=403, reason="Forbidden")
    _filters_resource(service).delete.return_value.execute.side_effect = HttpError(response, content)

    result = json.loads(gmail_tools.gmail_filters(action="delete", filter_id="filter-1"))

    assert result["oauth_connection_required"] is True
    assert result["reason"] == "missing_write_scope"
    assert "Gmail filters" in result["error"]
    assert parse_qs(urlparse(result["connect_url"]).query) == {"include_optional_scopes": ["true"]}


def test_filter_scope_error_with_supplied_credentials_does_not_suggest_reconnect(runtime_paths: RuntimePaths) -> None:
    """The caller must replace a supplied credential rather than reconnecting through MindRoom."""
    gmail_tools = GmailTools(
        runtime_paths=runtime_paths,
        credentials_manager=get_runtime_credentials_manager(runtime_paths),
        creds=GoogleOAuthCredentials(token="supplied-token"),  # noqa: S106
    )
    service = gmail_tools.service = MagicMock()
    _filters_resource(service).delete.return_value.execute.side_effect = HttpError(
        SimpleNamespace(status=403, reason="Forbidden"),
        _SCOPE_403,
    )

    result = json.loads(gmail_tools.gmail_filters(action="delete", filter_id="filter-1"))

    assert "This Gmail credential lacks the gmail.settings.basic permission" in result["error"]
    assert "Reconnect" not in result["error"]
    assert set(result) == {"error"}


def test_unrelated_403_on_a_filter_change_does_not_suggest_reconnecting(runtime_paths: RuntimePaths) -> None:
    """Only Google's insufficient-scope reasons point at the Gmail permission."""
    gmail_tools, service = _filter_tools(runtime_paths)
    _filters_resource(service).create.return_value.execute.side_effect = HttpError(
        SimpleNamespace(status=403, reason="Forbidden"),
        b'{"error": {"code": 403, "message": "Filter limit reached", "errors": [{"reason": "rateLimitExceeded"}]}}',
    )

    result = json.loads(gmail_tools.gmail_filters(action="create", query="x", archive=True))

    assert result == {"error": "Gmail request failed (HTTP 403)"}


def test_listing_filters_with_insufficient_scope_does_not_blame_the_filter_permission(
    runtime_paths: RuntimePaths,
) -> None:
    """Listing needs only mailbox access, so its scope error must not ask for gmail.settings.basic."""
    gmail_tools, service = _filter_tools(runtime_paths)
    _filters_resource(service).list.return_value.execute.side_effect = HttpError(
        SimpleNamespace(status=403, reason="Forbidden"),
        _SCOPE_403,
    )

    result = json.loads(gmail_tools.gmail_read(action="list_filters"))

    assert "gmail.settings.basic" not in result["error"]
    assert "403" in result["error"]


def test_label_scope_error_on_filter_create_does_not_blame_the_filter_permission(runtime_paths: RuntimePaths) -> None:
    """A scope error from the label endpoints concerns the label, not gmail.settings.basic."""
    gmail_tools, service = _filter_tools(runtime_paths)
    service.users.return_value.labels.return_value.create.return_value.execute.side_effect = HttpError(
        SimpleNamespace(status=403, reason="Forbidden"),
        _SCOPE_403,
    )

    result = json.loads(gmail_tools.gmail_filters(action="create", query="x", label_name="Travel"))

    assert "gmail.settings.basic" not in result["error"]
    assert "label" in result["error"]
    assert "403" in result["error"]
    _filters_resource(service).create.assert_not_called()


def test_filter_changes_wait_for_confirmation_under_the_default_policy(runtime_paths: RuntimePaths) -> None:
    """A filter acts on all future mail, so each change waits for a human even when rules auto-approve."""
    gmail_tools, _service = _filter_tools(runtime_paths)

    functions = gated_functions(gmail_tools, Config.model_validate({}), registered_tool_name="gmail")

    assert functions["gmail_filters"].gate is ToolGate.CONFIRM
    assert functions["gmail_read"].gate is None
    assert functions["gmail_manage"].gate is None


def test_filter_actions_follow_their_toggles(runtime_paths: RuntimePaths) -> None:
    """Disabled filter actions leave the schema, and with both off the function is not offered."""
    manager = get_runtime_credentials_manager(runtime_paths)
    delete_only = GmailTools(runtime_paths=runtime_paths, credentials_manager=manager, create_filter=False)
    neither = GmailTools(
        runtime_paths=runtime_paths,
        credentials_manager=manager,
        create_filter=False,
        delete_filter=False,
        list_filters=False,
    )

    offered = toolkit_offers(delete_only, "gmail_filters").parameters["properties"]
    assert offered["action"]["enum"] == ["delete"]
    assert "label_name" not in offered
    assert "gmail_filters" not in neither.functions
    assert "list_filters" not in toolkit_offers(neither, "gmail_read").parameters["properties"]["action"]["enum"]


@pytest.mark.parametrize("supplied", [False, True], ids=["service-account", "supplied-credentials"])
def test_service_account_env_only_hides_filter_changes_when_used(tmp_path: Path, supplied: bool) -> None:
    """By default a service account gets only mailbox scopes, but supplied credentials take precedence."""
    runtime_paths = resolve_runtime_paths(
        storage_path=tmp_path,
        process_env={
            "GOOGLE_SERVICE_ACCOUNT_FILE": str(tmp_path / "service-account.json"),
            "GOOGLE_DELEGATED_USER": "owner@example.com",
        },
    )

    gmail_tools = GmailTools(
        runtime_paths=runtime_paths,
        credentials_manager=CredentialsManager(tmp_path / "creds"),
        creds=GoogleOAuthCredentials(token="supplied-token") if supplied else None,  # noqa: S106
    )

    assert "gmail_read" in gmail_tools.functions
    assert ("gmail_filters" in gmail_tools.functions) is supplied


@pytest.mark.parametrize("only_filters", [False, True], ids=["default-selection", "include-only-filters"])
def test_explicit_readonly_scopes_never_offer_filter_changes(runtime_paths: RuntimePaths, only_filters: bool) -> None:
    """Explicit scopes limit registration even when the supplied credential grants broader access."""
    gmail_tools = GmailTools(
        runtime_paths=runtime_paths,
        credentials_manager=get_runtime_credentials_manager(runtime_paths),
        creds=GoogleOAuthCredentials(token="supplied-token", scopes=GmailTools._oauth_provider.scopes),  # noqa: S106
        scopes=["https://www.googleapis.com/auth/gmail.readonly"],
        include_tools=["gmail_filters"] if only_filters else None,
        exclude_tools=["gmail_draft", "gmail_send", "gmail_manage"],
    )

    assert set(gmail_tools.functions) == (set() if only_filters else {"gmail_read"})


def test_gmail_metadata_advertises_filter_function() -> None:
    """The built-in Gmail registration lists the filter function and binds its grants to actions."""
    entry = builtin_tool_registry().entries["gmail"]
    assert "gmail_filters" in entry.function_names
    assert "gmail_filters" in entry.action_scoped_grants


def test_refresh_that_narrows_the_grant_keeps_mail_and_asks_to_reconnect_for_filters(
    monkeypatch: pytest.MonkeyPatch,
    runtime_paths: RuntimePaths,
) -> None:
    """A refresh whose grant drops only the filter scope is stored, keeps mailbox access, and gates filter changes."""
    manager = get_runtime_credentials_manager(runtime_paths)
    provider = google_oauth_provider("google_gmail")
    publish_oauth_credentials(
        provider,
        {
            "token": "expired-token",
            "refresh_token": "test_refresh_token",
            "token_uri": "https://oauth2.googleapis.com/token",
            "client_id": "test_client_id",
            "client_secret": "test_client_secret",
            "expires_at": 1.0,
            "scopes": list(provider.scopes),
        },
        credentials_manager=manager,
        worker_target=None,
    )
    narrowed = [scope for scope in provider.scopes if scope != _GMAIL_SETTINGS_SCOPE]

    def refresh(credentials: GoogleOAuthCredentials, _request: object) -> None:
        credentials.token = "refreshed-token"  # noqa: S105
        credentials.expiry = datetime(2100, 1, 1)  # noqa: DTZ001
        credentials._granted_scopes = narrowed

    monkeypatch.setattr(GoogleOAuthCredentials, "refresh", refresh)
    gmail_tools = GmailTools(runtime_paths=runtime_paths, credentials_manager=manager)

    assert gmail_tools._ensure_structured_auth() is None
    assert gmail_tools.creds.token == "refreshed-token"  # noqa: S105
    stored = load_oauth_credentials_snapshot_sync(gmail_tools._oauth_credential_context()).credentials
    assert stored["scopes"] == narrowed
    gmail_tools.service = MagicMock()
    result = json.loads(gmail_tools.gmail_filters(action="create", query="x", archive=True))
    assert result["reason"] == "missing_write_scope"


@pytest.mark.parametrize("reason", ["refresh_rejected", "access_rejected"])
@pytest.mark.parametrize("filters", [True, False], ids=["filter-write", "read"])
def test_mid_call_gmail_rejection_retains_the_entrypoints_scope_selection(
    monkeypatch: pytest.MonkeyPatch,
    runtime_paths: RuntimePaths,
    reason: str,
    filters: bool,
) -> None:
    """Both a failed lazy refresh and an exhausted API retry preserve the scope selection of the tool call."""
    gmail_tools, service = _filter_tools(runtime_paths)
    refresh_count = 0

    def refresh(credentials: GoogleOAuthCredentials, _request: object) -> None:
        nonlocal refresh_count
        if reason == "refresh_rejected":
            msg = "refresh grant revoked"
            raise RefreshError(msg, {"error": "invalid_grant"})
        refresh_count += 1
        credentials.token = f"rotated-token-{refresh_count}"
        credentials.expiry = datetime(2100, 1, 1)  # noqa: DTZ001

    monkeypatch.setattr(GoogleOAuthCredentials, "refresh", refresh)
    http = gmail_tools._google_authorized_http(gmail_tools.creds)
    request = http.http.request = Mock(return_value=(SimpleNamespace(status=401, reason="Unauthorized"), b""))

    def reject() -> None:
        response, content = http.request("https://gmail.googleapis.com/gmail/v1/users/me/settings/filters")
        raise HttpError(response, content)

    resource = _filters_resource(service)
    (resource.delete if filters else resource.list).return_value.execute.side_effect = reject
    result = json.loads(
        gmail_tools.gmail_filters(action="delete", filter_id="filter-1")
        if filters
        else gmail_tools.gmail_read(action="list_filters"),
    )

    assert result["oauth_connection_required"] is True
    assert result["reason"] == reason
    assert parse_qs(urlparse(result["connect_url"]).query) == ({"include_optional_scopes": ["true"]} if filters else {})
    assert request.call_count == (1 if reason == "refresh_rejected" else 3)


def test_lazy_refresh_missing_mailbox_scope_stops_gmail_retry(
    monkeypatch: pytest.MonkeyPatch,
    runtime_paths: RuntimePaths,
) -> None:
    """A live Gmail 401 must not be retried with a refreshed grant that lost the mailbox scope."""
    gmail_tools, service = _filter_tools(runtime_paths)

    def refresh(credentials: GoogleOAuthCredentials, _request: object) -> None:
        credentials.token = "refreshed-token"  # noqa: S105
        credentials.expiry = datetime(2100, 1, 1)  # noqa: DTZ001
        credentials._granted_scopes = [scope for scope in credentials.scopes if not scope.endswith("/gmail.modify")]

    monkeypatch.setattr(GoogleOAuthCredentials, "refresh", refresh)
    http = gmail_tools._google_authorized_http(gmail_tools.creds)
    request = http.http.request = Mock(
        side_effect=[(SimpleNamespace(status=401), b""), (SimpleNamespace(status=200), b"{}")],
    )

    def list_filters() -> dict[str, object]:
        _, content = http.request("https://gmail.googleapis.com/gmail/v1/users/me/settings/filters")
        return json.loads(content)

    _filters_resource(service).list.return_value.execute.side_effect = list_filters

    result = json.loads(gmail_tools.gmail_read(action="list_filters"))

    assert result["oauth_connection_required"] is True
    assert result["provider"] == "google_gmail"
    assert gmail_tools.creds is None
    assert gmail_tools.service is None
    assert json.loads(gmail_tools.gmail_read(action="list_filters"))["oauth_connection_required"] is True
    request.assert_called_once()


@pytest.mark.parametrize("granted_scopes", [None, []], ids=["omitted", "empty"])
def test_refresh_without_granted_scopes_keeps_the_stored_scopes(
    monkeypatch: pytest.MonkeyPatch,
    runtime_paths: RuntimePaths,
    granted_scopes: list[str] | None,
) -> None:
    """A refresh response that names no scopes leaves the stored grant as it was."""
    manager = get_runtime_credentials_manager(runtime_paths)
    provider = google_oauth_provider("google_gmail")
    publish_oauth_credentials(
        provider,
        {
            "token": "expired-token",
            "refresh_token": "test_refresh_token",
            "token_uri": "https://oauth2.googleapis.com/token",
            "client_id": "test_client_id",
            "client_secret": "test_client_secret",
            "expires_at": 1.0,
            "scopes": list(provider.scopes),
        },
        credentials_manager=manager,
        worker_target=None,
    )

    def refresh(credentials: GoogleOAuthCredentials, _request: object) -> None:
        credentials.token = "refreshed-token"  # noqa: S105
        credentials.expiry = datetime(2100, 1, 1)  # noqa: DTZ001
        credentials._granted_scopes = granted_scopes

    monkeypatch.setattr(GoogleOAuthCredentials, "refresh", refresh)
    gmail_tools = GmailTools(runtime_paths=runtime_paths, credentials_manager=manager)

    assert gmail_tools._ensure_structured_auth() is None
    stored = load_oauth_credentials_snapshot_sync(gmail_tools._oauth_credential_context()).credentials
    assert stored["scopes"] == list(provider.scopes)
