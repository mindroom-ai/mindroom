"""Tests for the Google Drive OAuth-backed tool."""

# ruff: noqa: D103, TC003

from __future__ import annotations

import hashlib
import inspect
import json
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING

import pytest
from google.oauth2.credentials import Credentials as GoogleOAuthCredentials

import mindroom.custom_tools.google_drive as google_drive_module
from mindroom import constants
from mindroom import tools as _mindroom_tools  # noqa: F401  # registers built-in tool metadata
from mindroom.approval.tool_approval import tool_may_require_approval
from mindroom.config.main import Config
from mindroom.credentials.manager import CredentialsManager, get_runtime_credentials_manager
from mindroom.custom_tools.google_drive import GoogleDriveTools
from mindroom.file_access import resolve_agent_file
from mindroom.oauth.google import GOOGLE_DRIVE_READ_OAUTH_SCOPES, google_oauth_provider
from mindroom.tool_system.metadata import get_tool_by_name
from mindroom.tool_system.registry import builtin_tool_registry
from mindroom.tool_system.toolkits import (
    adapt_toolkit,
    configure_toolkit_functions,
    rename_toolkit_functions,
    toolkit_function_names,
)
from mindroom.tool_system.worker_routing import ToolExecutionIdentity, resolve_worker_target
from tests.agent_tool_helpers import toolkit_offers
from tests.oauth_test_utils import publish_oauth_credentials

if TYPE_CHECKING:
    from typing import BinaryIO, Literal

    from mindroom.config.models import FileAccess


def _save_oauth_credentials(
    credentials_manager: CredentialsManager,
    credentials: Mapping[str, object],
) -> None:
    publish_oauth_credentials(
        GoogleDriveTools._oauth_provider,
        credentials,
        credentials_manager=credentials_manager,
        worker_target=None,
    )


_DOCX_MIME_TYPE = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
_M4A_HEADER = b"\x00\x00\x00\x20ftypM4A \x00\x00\x02\x00M4A isommp42\x00\x00\x00\x08free"
_MIB = 1024 * 1024


class _FakeDriveRequest:
    def __init__(self, response: dict[str, object], media_content: bytes = b"hello") -> None:
        self._response = response
        self.media_content = media_content

    def execute(self) -> dict[str, object]:
        return self._response


class _FakeDriveFilesResource:
    def __init__(self) -> None:
        self.list_kwargs: dict[str, object] | None = None
        self.get_kwargs: dict[str, object] | None = None
        self.get_media_kwargs: dict[str, object] | None = None
        self.export_media_kwargs: dict[str, object] | None = None
        self.media_content = b"hello"
        self.create_kwargs: dict[str, object] | None = None
        self.update_kwargs: dict[str, object] | None = None
        self.file_metadata: dict[str, object] = {
            "name": "Shared folder",
            "mimeType": "application/vnd.google-apps.folder",
            "webViewLink": "https://drive.google.com/drive/folders/example",
        }

    def list(self, **kwargs: object) -> _FakeDriveRequest:
        self.list_kwargs = kwargs
        return _FakeDriveRequest({"files": [], "nextPageToken": None, "incompleteSearch": True})

    def get(self, **kwargs: object) -> _FakeDriveRequest:
        self.get_kwargs = kwargs
        return _FakeDriveRequest(
            {
                "id": kwargs["fileId"],
                **self.file_metadata,
            },
        )

    def get_media(self, **kwargs: object) -> _FakeDriveRequest:
        self.get_media_kwargs = kwargs
        return _FakeDriveRequest({}, self.media_content)

    def export_media(self, **kwargs: object) -> _FakeDriveRequest:
        self.export_media_kwargs = kwargs
        return _FakeDriveRequest({}, self.media_content)

    def create(self, **kwargs: object) -> _FakeDriveRequest:
        self.create_kwargs = kwargs
        body = kwargs.get("body")
        response = {"id": "created-id", **body} if isinstance(body, dict) else {"id": "created-id"}
        return _FakeDriveRequest(response)

    def update(self, **kwargs: object) -> _FakeDriveRequest:
        self.update_kwargs = kwargs
        body = kwargs.get("body")
        response = {"id": kwargs["fileId"], **body} if isinstance(body, dict) else {"id": kwargs["fileId"]}
        return _FakeDriveRequest(response)


class _FakeDriveService:
    def __init__(self) -> None:
        self.files_resource = _FakeDriveFilesResource()

    def files(self) -> _FakeDriveFilesResource:
        return self.files_resource


def _valid_credentials() -> GoogleOAuthCredentials:
    return GoogleOAuthCredentials(
        token="valid-access-token",  # noqa: S106
        refresh_token="valid-refresh-token",  # noqa: S106
        token_uri="https://oauth2.googleapis.com/token",  # noqa: S106
        client_id="client-id",
        client_secret="client-secret",  # noqa: S106
        scopes=("scope",),
        expiry=datetime(2100, 1, 1),  # noqa: DTZ001
    )


class _FakeMediaIoBaseDownload:
    def __init__(self, file_handle: object, request: _FakeDriveRequest, chunksize: int) -> None:
        assert chunksize <= 8 * 1024 * 1024
        self._file_handle = file_handle
        self._media_content = request.media_content
        self._done = False

    def next_chunk(self) -> tuple[None, bool]:
        if not self._done:
            self._file_handle.write(self._media_content)
            self._done = True
        return None, self._done


class _FakeMediaIoBaseUpload:
    def __init__(self, file: BinaryIO, *, mimetype: str, resumable: bool = False) -> None:
        self.content = file.read()
        self.mimetype = mimetype
        self.resumable = resumable


def _google_drive_download_tool(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    download_dir: Path | None = None,
    **tool_kwargs: object,
) -> tuple[GoogleDriveTools, _FakeDriveService]:
    monkeypatch.setattr("mindroom.custom_tools.google_drive.MediaIoBaseDownload", _FakeMediaIoBaseDownload)
    runtime_paths = _runtime_paths_with_google_drive_client(tmp_path)
    tool = GoogleDriveTools(
        runtime_paths=runtime_paths,
        credentials_manager=CredentialsManager(tmp_path / "credentials"),
        creds=_valid_credentials(),
        download_file=True,
        tool_output_workspace_root=download_dir or tmp_path,
        **tool_kwargs,
    )
    service = _FakeDriveService()
    tool.service = service
    return tool, service


def _saved_path(root: Path, name: str, file_id: str = "shared-drive-file-id") -> Path:
    return root / "google-drive-downloads" / file_id / name


def _google_drive_write_tool(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    file_access: FileAccess = "workspace",
) -> tuple[GoogleDriveTools, _FakeDriveService, Path]:
    monkeypatch.setattr("mindroom.custom_tools.google_drive.MediaIoBaseUpload", _FakeMediaIoBaseUpload)
    workspace_root = tmp_path / "workspace"
    workspace_root.mkdir()
    tool = GoogleDriveTools(
        runtime_paths=_runtime_paths_with_google_drive_client(tmp_path),
        credentials_manager=CredentialsManager(tmp_path / "credentials"),
        creds=_valid_credentials(),
        tool_output_workspace_root=workspace_root,
        file_access=file_access,
    )
    service = _FakeDriveService()
    tool.service = service
    return tool, service, workspace_root


def _runtime_paths_with_google_drive_client(
    tmp_path: Path,
    process_env: dict[str, str] | None = None,
    *,
    redirect_uri: str | None = None,
) -> constants.RuntimePaths:
    runtime_paths = constants.resolve_runtime_paths(
        storage_path=tmp_path / "mindroom_data",
        process_env=process_env or {},
    )
    credentials = {
        "client_id": "client-id",
        "client_secret": "client-secret",
        "_source": "ui",
    }
    if redirect_uri is not None:
        credentials["redirect_uri"] = redirect_uri
    get_runtime_credentials_manager(runtime_paths).save_credentials("google_drive_oauth_client", credentials)
    return runtime_paths


def test_google_drive_missing_credentials_returns_connect_instruction(tmp_path: Path) -> None:
    runtime_paths = constants.resolve_runtime_paths(
        storage_path=tmp_path / "mindroom_data",
        process_env={"MINDROOM_PUBLIC_URL": "https://mindroom.example.test"},
    )
    credentials_manager = CredentialsManager(tmp_path / "credentials")
    execution_identity = ToolExecutionIdentity(
        channel="matrix",
        agent_name="general",
        requester_id="@alice:example.org",
        room_id="!room:example.org",
        thread_id=None,
        resolved_thread_id=None,
        session_id=None,
    )
    worker_target = resolve_worker_target(
        "user_agent",
        "general",
        execution_identity=execution_identity,
    )
    tool = GoogleDriveTools(
        runtime_paths=runtime_paths,
        credentials_manager=credentials_manager,
        worker_target=worker_target,
    )

    result = json.loads(tool.google_drive_read(action="search", query="name contains 'plan'", max_results=1))
    model_entrypoint = tool.functions["google_drive_read"]
    model_result = json.loads(model_entrypoint(action="search", query="name contains 'plan'", max_results=1))

    assert "Google Drive is not connected for this agent" in result["error"]
    assert "https://mindroom.example.test/api/oauth/google_drive/authorize?connect_token=" in result["error"]
    assert "@alice:example.org" not in result["error"]
    assert model_result["oauth_connection_required"] is True
    assert model_result["provider"] == "google_drive"


def test_google_drive_model_functions_do_not_collide_with_local_file_tools(tmp_path: Path) -> None:
    runtime_paths = constants.resolve_runtime_paths(
        storage_path=tmp_path / "mindroom_data",
        process_env={"MINDROOM_PUBLIC_URL": "https://mindroom.example.test"},
    )
    credentials_manager = CredentialsManager(tmp_path / "credentials")
    toolkits = [
        get_tool_by_name(
            tool_name,
            runtime_paths,
            credentials_manager=credentials_manager,
            worker_target=None,
            runs_in_worker=False,
            tools=builtin_tool_registry(),
        )
        for tool_name in ("filesystem", "google_drive")
    ]
    function_names = {function.name for toolkit in toolkits for function in adapt_toolkit(toolkit).functions}

    assert {"read_file", "ls", "find_files"} <= function_names
    assert {"google_drive_read", "google_drive_write"} <= function_names


def test_google_drive_write_config_defaults_enabled_and_can_disable(tmp_path: Path) -> None:
    runtime_paths = _runtime_paths_with_google_drive_client(tmp_path)
    credentials_manager = CredentialsManager(tmp_path / "credentials")
    enabled_tool = get_tool_by_name(
        "google_drive",
        runtime_paths,
        credentials_manager=credentials_manager,
        runs_in_worker=False,
        tool_output_workspace_root=tmp_path,
        worker_target=None,
        tools=builtin_tool_registry(),
    )
    disabled_tool = get_tool_by_name(
        "google_drive",
        runtime_paths,
        credentials_manager=credentials_manager,
        tool_config_overrides={"write": False},
        runs_in_worker=False,
        tool_output_workspace_root=tmp_path,
        worker_target=None,
        tools=builtin_tool_registry(),
    )
    assert "google_drive_write" in enabled_tool.functions
    assert all(not inspect.iscoroutinefunction(fn) for fn in enabled_tool.functions.values())
    assert "google_drive_write" not in disabled_tool.functions
    assert "google_drive_delete_file" not in enabled_tool.functions


def test_google_drive_write_functions_can_require_approval() -> None:
    write_functions = ("google_drive_write",)
    config = Config.model_validate(
        {
            "tool_approval": {
                "rules": [{"match": function_name, "action": "require_approval"} for function_name in write_functions],
            },
        },
    )

    assert all(tool_may_require_approval(config, name) for name in write_functions)


def test_google_drive_download_is_offered_by_default_under_its_namespaced_name(tmp_path: Path) -> None:
    runtime_paths = _runtime_paths_with_google_drive_client(tmp_path)
    tool = get_tool_by_name(
        "google_drive",
        runtime_paths,
        credentials_manager=CredentialsManager(tmp_path / "credentials"),
        runs_in_worker=False,
        tool_output_workspace_root=tmp_path,
        worker_target=None,
        tools=builtin_tool_registry(),
    )

    assert "google_drive_read" in tool.functions
    assert "download_file" not in tool.functions
    assert "download" in toolkit_offers(tool, "google_drive_read").parameters["properties"]["action"]["enum"]


@pytest.mark.parametrize("overrides", [pytest.param({}, id="default"), pytest.param({"download_file": True}, id="on")])
def test_google_drive_download_disabled_without_workspace(tmp_path: Path, overrides: dict[str, object]) -> None:
    runtime_paths = _runtime_paths_with_google_drive_client(tmp_path)
    tool = get_tool_by_name(
        "google_drive",
        runtime_paths,
        credentials_manager=CredentialsManager(tmp_path / "credentials"),
        tool_config_overrides=overrides,
        runs_in_worker=False,
        tool_output_workspace_root=None,
        worker_target=None,
        tools=builtin_tool_registry(),
    )

    assert "google_drive_read" in tool.functions
    assert "download" not in toolkit_offers(tool, "google_drive_read").parameters["properties"]["action"]["enum"]
    connected = GoogleDriveTools(
        runtime_paths=runtime_paths,
        credentials_manager=CredentialsManager(tmp_path / "credentials"),
        creds=_valid_credentials(),
        download_file=False,
        tool_output_workspace_root=tmp_path,
    )
    assert "disabled" in json.loads(connected.google_drive_read(action="download", file_id="f1"))["error"]


def test_google_drive_download_can_be_disabled(tmp_path: Path) -> None:
    runtime_paths = _runtime_paths_with_google_drive_client(tmp_path)
    tool = get_tool_by_name(
        "google_drive",
        runtime_paths,
        credentials_manager=CredentialsManager(tmp_path / "credentials"),
        tool_config_overrides={"download_file": False},
        runs_in_worker=False,
        tool_output_workspace_root=tmp_path,
        worker_target=None,
        tools=builtin_tool_registry(),
    )

    assert "google_drive_read" in tool.functions
    offered = toolkit_offers(tool, "google_drive_read")
    assert "download" not in offered.parameters["properties"]["action"]["enum"]
    assert "read" in offered.parameters["properties"]["action"]["enum"]
    assert "export_format" not in offered.parameters["properties"]
    connected = GoogleDriveTools(
        runtime_paths=runtime_paths,
        credentials_manager=CredentialsManager(tmp_path / "credentials"),
        creds=_valid_credentials(),
        download_file=False,
        tool_output_workspace_root=tmp_path,
    )
    assert "disabled" in json.loads(connected.google_drive_read(action="download", file_id="f1"))["error"]


def test_google_drive_download_confines_truthy_non_bool_flag(tmp_path: Path) -> None:
    runtime_paths = _runtime_paths_with_google_drive_client(tmp_path)
    tool = GoogleDriveTools(
        runtime_paths=runtime_paths,
        credentials_manager=CredentialsManager(tmp_path / "credentials"),
        creds=_valid_credentials(),
        download_file="true",
        tool_output_workspace_root=tmp_path,
    )

    assert "download" in toolkit_offers(tool, "google_drive_read").parameters["properties"]["action"]["enum"]


def test_google_drive_connect_instruction_uses_redirect_uri_public_origin(tmp_path: Path) -> None:
    runtime_paths = _runtime_paths_with_google_drive_client(
        tmp_path,
        redirect_uri="https://mindroom.example.test/api/oauth/google_drive/callback",
    )
    credentials_manager = CredentialsManager(tmp_path / "credentials")
    execution_identity = ToolExecutionIdentity(
        channel="matrix",
        agent_name="general",
        requester_id="@alice:example.org",
        room_id="!room:example.org",
        thread_id=None,
        resolved_thread_id=None,
        session_id=None,
    )
    worker_target = resolve_worker_target(
        "user_agent",
        "general",
        execution_identity=execution_identity,
    )
    tool = GoogleDriveTools(
        runtime_paths=runtime_paths,
        credentials_manager=credentials_manager,
        worker_target=worker_target,
    )

    result = json.loads(tool.google_drive_read(action="search", query="name contains 'plan'", max_results=1))

    assert "https://mindroom.example.test/api/oauth/google_drive/authorize?connect_token=" in result["error"]
    assert "http://localhost:8765" not in result["error"]


def test_google_drive_credentials_restore_stored_expiry(tmp_path: Path) -> None:
    runtime_paths = _runtime_paths_with_google_drive_client(tmp_path)
    tool = GoogleDriveTools(
        runtime_paths=runtime_paths,
        credentials_manager=CredentialsManager(tmp_path / "credentials"),
        worker_target=None,
    )
    expires_at = datetime(2030, 1, 1, tzinfo=UTC).timestamp()

    creds = tool._raw_credentials_from_token_data(
        {
            "token": "access-token",
            "refresh_token": "refresh-token",
            "client_id": "client-id",
            "token_uri": "https://oauth2.googleapis.com/token",
            "expires_at": expires_at,
        },
    )

    assert creds.expiry.replace(tzinfo=UTC) == datetime(2030, 1, 1, tzinfo=UTC)


def test_google_drive_service_account_env_uses_upstream_auth(tmp_path: Path) -> None:
    runtime_paths = _runtime_paths_with_google_drive_client(
        tmp_path,
        process_env={
            "GOOGLE_SERVICE_ACCOUNT_FILE": str(tmp_path / "service-account.json"),
        },
    )
    tool = GoogleDriveTools(
        runtime_paths=runtime_paths,
        credentials_manager=CredentialsManager(tmp_path / "credentials"),
        worker_target=None,
    )
    tool.service_account_path = None

    assert tool._should_fallback_to_original_auth() is True


def test_google_drive_loads_tokens_from_oauth_service(tmp_path: Path) -> None:
    runtime_paths = _runtime_paths_with_google_drive_client(tmp_path)
    credentials_manager = CredentialsManager(tmp_path / "credentials")
    expected_value = "access-token"
    credentials_manager.save_credentials(
        "google_drive",
        {
            "list_files": False,
            "_source": "ui",
        },
    )
    _save_oauth_credentials(
        credentials_manager,
        {
            "token": expected_value,
            "refresh_token": "refresh-token",
            "_source": "oauth",
        },
    )
    tool = GoogleDriveTools(
        runtime_paths=runtime_paths,
        credentials_manager=credentials_manager,
        worker_target=None,
    )

    token_data = tool._load_token_data()

    assert token_data is not None
    assert token_data["token"] == expected_value
    assert "list_files" not in token_data


def test_google_drive_rejects_stored_token_missing_required_scopes(tmp_path: Path) -> None:
    runtime_paths = _runtime_paths_with_google_drive_client(tmp_path)
    credentials_manager = CredentialsManager(tmp_path / "credentials")
    _save_oauth_credentials(
        credentials_manager,
        {
            "token": "access-token",
            "refresh_token": "refresh-token",
            "scopes": ["openid"],
            "_source": "oauth",
        },
    )
    tool = GoogleDriveTools(
        runtime_paths=runtime_paths,
        credentials_manager=credentials_manager,
        worker_target=None,
    )

    assert tool.creds is None
    result = json.loads(tool.google_drive_read(action="search", query="name contains 'plan'", max_results=1))

    assert "Google Drive is not connected for this agent" in result["error"]


def test_google_drive_readonly_grant_keeps_reads_and_requires_reconnect_for_writes(tmp_path: Path) -> None:
    runtime_paths = _runtime_paths_with_google_drive_client(
        tmp_path,
        {"MINDROOM_PUBLIC_URL": "https://mindroom.example.test"},
    )
    credentials_manager = CredentialsManager(tmp_path / "credentials")
    _save_oauth_credentials(
        credentials_manager,
        {
            "token": "access-token",
            "refresh_token": "refresh-token",
            "client_id": "client-id",
            "token_uri": "https://oauth2.googleapis.com/token",
            "scopes": list(GOOGLE_DRIVE_READ_OAUTH_SCOPES),
            "expires_at": datetime(2035, 1, 1, tzinfo=UTC).timestamp(),
            "_source": "oauth",
        },
    )
    tool = GoogleDriveTools(
        runtime_paths=runtime_paths,
        credentials_manager=credentials_manager,
        worker_target=None,
    )
    tool._authenticate()
    service = _FakeDriveService()
    tool.service = service

    read_result = json.loads(tool.google_drive_read(action="search", max_results=1))
    write_result = json.loads(tool.google_drive_write(action="create_folder", name="Plans"))

    assert read_result["count"] == 0
    assert write_result["oauth_connection_required"] is True
    assert write_result["provider"] == "google_drive"
    assert write_result["reason"] == "missing_write_scope"
    assert "reconnect required to grant write access" in write_result["error"]
    assert write_result["connect_url"].startswith("https://mindroom.example.test/api/oauth/google_drive/authorize")
    assert service.files_resource.create_kwargs is None


def test_google_drive_readonly_grant_blocks_direct_write_methods(tmp_path: Path) -> None:
    runtime_paths = _runtime_paths_with_google_drive_client(
        tmp_path,
        {"MINDROOM_PUBLIC_URL": "https://mindroom.example.test"},
    )
    credentials_manager = CredentialsManager(tmp_path / "credentials")
    _save_oauth_credentials(
        credentials_manager,
        {
            "token": "access-token",
            "refresh_token": "refresh-token",
            "client_id": "client-id",
            "scopes": list(GOOGLE_DRIVE_READ_OAUTH_SCOPES),
            "expires_at": datetime(2035, 1, 1, tzinfo=UTC).timestamp(),
            "_source": "oauth",
        },
    )
    tool = GoogleDriveTools(
        runtime_paths=runtime_paths,
        credentials_manager=credentials_manager,
        worker_target=None,
    )
    service = _FakeDriveService()
    tool.service = service

    results = (
        tool.google_drive_write(action="upload", local_path="plan.txt"),
        tool.google_drive_write(action="update", file_id="file-id", local_path="plan.txt"),
        tool.google_drive_write(action="create_folder", name="Plans"),
        tool.google_drive_write(action="move", file_id="file-id", parent_id="parent-id"),
        tool.google_drive_write(action="trash", file_id="file-id"),
    )

    assert all(json.loads(result)["reason"] == "missing_write_scope" for result in results)
    assert service.files_resource.create_kwargs is None
    assert service.files_resource.update_kwargs is None


def test_google_drive_rejects_stored_token_disallowed_by_new_identity_policy(tmp_path: Path) -> None:
    runtime_paths = _runtime_paths_with_google_drive_client(
        tmp_path,
        process_env={
            "GOOGLE_DRIVE_ALLOWED_EMAIL_DOMAINS": "example.com",
        },
    )
    credentials_manager = CredentialsManager(tmp_path / "credentials")
    _save_oauth_credentials(
        credentials_manager,
        {
            "token": "access-token",
            "refresh_token": "refresh-token",
            "scopes": list(google_oauth_provider("google_drive").scopes),
            "_source": "oauth",
            "_oauth_provider": "google_drive",
            "_oauth_claims": {"email": "alice@blocked.example", "email_verified": True},
            "_oauth_claims_verified": True,
        },
    )
    tool = GoogleDriveTools(
        runtime_paths=runtime_paths,
        credentials_manager=credentials_manager,
        worker_target=None,
    )

    assert tool.creds is None
    result = json.loads(tool.google_drive_read(action="search", query="name contains 'plan'", max_results=1))

    assert result["oauth_connection_required"] is True
    assert result["provider"] == "google_drive"


def test_google_drive_rejects_stored_token_missing_claims_when_identity_policy_configured(tmp_path: Path) -> None:
    runtime_paths = _runtime_paths_with_google_drive_client(
        tmp_path,
        process_env={
            "GOOGLE_DRIVE_ALLOWED_EMAIL_DOMAINS": "example.com",
        },
    )
    credentials_manager = CredentialsManager(tmp_path / "credentials")
    _save_oauth_credentials(
        credentials_manager,
        {
            "token": "access-token",
            "refresh_token": "refresh-token",
            "scopes": list(google_oauth_provider("google_drive").scopes),
            "_source": "oauth",
            "_oauth_provider": "google_drive",
        },
    )
    tool = GoogleDriveTools(
        runtime_paths=runtime_paths,
        credentials_manager=credentials_manager,
        worker_target=None,
    )

    assert tool.creds is None
    result = json.loads(tool.google_drive_read(action="search", query="name contains 'plan'", max_results=1))

    assert result["oauth_connection_required"] is True
    assert result["provider"] == "google_drive"


def test_google_drive_stored_token_without_client_config_connects_on_invocation(tmp_path: Path) -> None:
    runtime_paths = constants.resolve_runtime_paths(
        storage_path=tmp_path / "mindroom_data",
        process_env={"MINDROOM_PUBLIC_URL": "https://mindroom.example.test"},
    )
    credentials_manager = CredentialsManager(tmp_path / "credentials")
    _save_oauth_credentials(
        credentials_manager,
        {
            "token": "access-token",
            "refresh_token": "refresh-token",
            "scopes": list(google_oauth_provider("google_drive").scopes),
            "_source": "oauth",
        },
    )

    tool = get_tool_by_name(
        "google_drive",
        runtime_paths,
        credentials_manager=credentials_manager,
        worker_target=None,
        runs_in_worker=False,
        tools=builtin_tool_registry(),
    )
    assert isinstance(tool, GoogleDriveTools)

    result = json.loads(tool.google_drive_read(action="search", query="name contains 'plan'", max_results=1))

    assert result["oauth_connection_required"] is True
    assert result["provider"] == "google_drive"
    assert result["connect_url"].startswith("https://mindroom.example.test/api/oauth/google_drive/authorize")


def test_google_drive_mismatched_client_id_connects_on_invocation(tmp_path: Path) -> None:
    runtime_paths = _runtime_paths_with_google_drive_client(
        tmp_path,
        {"MINDROOM_PUBLIC_URL": "https://mindroom.example.test"},
    )
    credentials_manager = CredentialsManager(tmp_path / "credentials")
    _save_oauth_credentials(
        credentials_manager,
        {
            "token": "access-token",
            "refresh_token": "refresh-token",
            "client_id": "old-client-id",
            "scopes": list(google_oauth_provider("google_drive").scopes),
            "_source": "oauth",
        },
    )

    tool = get_tool_by_name(
        "google_drive",
        runtime_paths,
        credentials_manager=credentials_manager,
        worker_target=None,
        runs_in_worker=False,
        tools=builtin_tool_registry(),
    )
    assert isinstance(tool, GoogleDriveTools)

    result = json.loads(tool.google_drive_read(action="search", query="name contains 'plan'", max_results=1))

    assert result["oauth_connection_required"] is True
    assert result["provider"] == "google_drive"


def test_google_drive_saved_numeric_config_is_coerced_before_tool_init(tmp_path: Path) -> None:
    runtime_paths = _runtime_paths_with_google_drive_client(tmp_path)
    credentials_manager = CredentialsManager(tmp_path / "credentials")
    credentials_manager.save_credentials(
        "google_drive",
        {
            "max_read_size": "42",
            "_source": "ui",
        },
    )

    tool = get_tool_by_name(
        "google_drive",
        runtime_paths,
        credentials_manager=credentials_manager,
        worker_target=None,
        runs_in_worker=False,
        tools=builtin_tool_registry(),
    )

    assert isinstance(tool, GoogleDriveTools)
    assert tool.max_read_size == 42


def test_google_drive_blank_numeric_config_uses_tool_default(tmp_path: Path) -> None:
    runtime_paths = _runtime_paths_with_google_drive_client(tmp_path)
    credentials_manager = CredentialsManager(tmp_path / "credentials")
    credentials_manager.save_credentials(
        "google_drive",
        {
            "max_read_size": "",
            "_source": "ui",
        },
    )

    tool = get_tool_by_name(
        "google_drive",
        runtime_paths,
        credentials_manager=credentials_manager,
        worker_target=None,
        runs_in_worker=False,
        tools=builtin_tool_registry(),
    )

    assert isinstance(tool, GoogleDriveTools)
    assert tool.max_read_size == 10485760


def test_google_drive_search_includes_shared_drive_parameters(tmp_path: Path) -> None:
    runtime_paths = _runtime_paths_with_google_drive_client(tmp_path)
    cursor = "next-page"
    tool = GoogleDriveTools(
        runtime_paths=runtime_paths,
        credentials_manager=CredentialsManager(tmp_path / "credentials"),
        creds=_valid_credentials(),
    )
    service = _FakeDriveService()
    tool.service = service

    result = json.loads(
        tool.google_drive_read(
            action="search",
            query="'folder-id' in parents",
            max_results=3,
            page_token=cursor,
        ),
    )

    assert result["count"] == 0
    assert result["incompleteSearch"] is True
    assert service.files_resource.list_kwargs == {
        "q": "('folder-id' in parents) and trashed=false",
        "pageSize": 3,
        "orderBy": "modifiedTime desc",
        "fields": tool.SEARCH_FIELDS,
        "corpora": "allDrives",
        "supportsAllDrives": True,
        "includeItemsFromAllDrives": True,
        "pageToken": cursor,
    }


def test_google_drive_upload_resolves_workspace_path_and_sets_metadata(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tool, service, workspace_root = _google_drive_write_tool(tmp_path, monkeypatch)
    upload_path = workspace_root / "reports" / "plan.txt"
    upload_path.parent.mkdir()
    upload_path.write_text("ship it")

    result = json.loads(
        tool.google_drive_write(
            action="upload",
            local_path="reports/plan.txt",
            parent_id="folder-id",
            name="Launch plan.txt",
            mime_type="text/custom",
        ),
    )

    assert result["id"] == "created-id"
    assert service.files_resource.create_kwargs is not None
    media = service.files_resource.create_kwargs["media_body"]
    assert isinstance(media, _FakeMediaIoBaseUpload)
    assert media.content == upload_path.read_bytes()
    assert media.mimetype == "text/custom"
    assert media.resumable
    assert service.files_resource.create_kwargs == {
        "body": {"name": "Launch plan.txt", "parents": ["folder-id"]},
        "media_body": media,
        "fields": "id,name,mimeType,modifiedTime,size,parents,trashed,webViewLink",
        "supportsAllDrives": True,
    }


def test_google_drive_upload_rejects_workspace_escape(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tool, service, _workspace_root = _google_drive_write_tool(tmp_path, monkeypatch)
    outside_path = tmp_path / "outside.txt"
    outside_path.write_text("private")

    result = json.loads(tool.google_drive_write(action="upload", local_path="../outside.txt"))

    assert "inside the agent workspace" in result["error"]
    assert service.files_resource.create_kwargs is None


def test_google_drive_update_replaces_file_content(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tool, service, workspace_root = _google_drive_write_tool(tmp_path, monkeypatch)
    replacement = workspace_root / "reports" / "plan.md"
    replacement.parent.mkdir()
    replacement.write_text("revised plan")

    result = json.loads(tool.google_drive_write(action="update", file_id="file-id", local_path="reports/plan.md"))

    assert result == {"id": "file-id"}
    assert service.files_resource.update_kwargs is not None
    media = service.files_resource.update_kwargs["media_body"]
    assert isinstance(media, _FakeMediaIoBaseUpload)
    assert media.content == replacement.read_bytes()
    assert media.mimetype == "text/markdown"
    assert media.resumable
    assert service.files_resource.update_kwargs == {
        "fileId": "file-id",
        "media_body": media,
        "fields": "id,name,mimeType,modifiedTime,size,parents,trashed,webViewLink",
        "supportsAllDrives": True,
    }


@pytest.mark.parametrize(
    ("name", "mime_type"),
    [
        ("report.docx", "application/vnd.openxmlformats-officedocument.wordprocessingml.document"),
        ("rows.csv.gz", "application/octet-stream"),
    ],
)
def test_google_drive_upload_and_update_type_a_file_by_its_name(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    name: str,
    mime_type: str,
) -> None:
    """A Word file is typed as Word on every host, and a compressed file by no type its inner name names."""
    tool, service, workspace_root = _google_drive_write_tool(tmp_path, monkeypatch)
    (workspace_root / name).write_bytes(b"PK\x03\x04")
    service.files_resource.file_metadata = {"id": "file-id", "name": name, "mimeType": mime_type}

    tool.google_drive_write(action="upload", local_path=name)
    tool.google_drive_write(action="update", file_id="file-id", local_path=name)

    assert service.files_resource.create_kwargs is not None
    assert service.files_resource.update_kwargs is not None
    assert service.files_resource.create_kwargs["media_body"].mimetype == mime_type
    assert service.files_resource.update_kwargs["media_body"].mimetype == mime_type


@pytest.mark.parametrize(
    ("convert_to", "mime_type"),
    [
        ("document", "application/vnd.google-apps.document"),
        ("spreadsheet", "application/vnd.google-apps.spreadsheet"),
        ("presentation", "application/vnd.google-apps.presentation"),
    ],
)
def test_google_drive_upload_converts_a_file_to_a_google_workspace_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    convert_to: Literal["document", "spreadsheet", "presentation"],
    mime_type: str,
) -> None:
    """Drive converts the file it is sent into the Workspace type the upload names, under the file's name less its extension."""
    tool, service, workspace_root = _google_drive_write_tool(tmp_path, monkeypatch)
    (workspace_root / "launch.plan.html").write_text("<h1>Plan</h1><table><tr><td>cell</td></tr></table>")

    tool.google_drive_write(
        action="upload",
        local_path="launch.plan.html",
        parent_id="folder-id",
        convert_to=convert_to,
    )

    assert service.files_resource.create_kwargs is not None
    assert service.files_resource.create_kwargs["body"] == {
        "name": "launch.plan",
        "parents": ["folder-id"],
        "mimeType": mime_type,
    }
    assert service.files_resource.create_kwargs["media_body"].mimetype == "text/html"


def test_google_drive_converting_upload_keeps_a_given_name(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tool, service, workspace_root = _google_drive_write_tool(tmp_path, monkeypatch)
    (workspace_root / "plan.md").write_text("# Plan")

    tool.google_drive_write(action="upload", local_path="plan.md", name="Launch plan v1.2", convert_to="document")

    assert service.files_resource.create_kwargs is not None
    assert service.files_resource.create_kwargs["body"] == {
        "name": "Launch plan v1.2",
        "mimeType": "application/vnd.google-apps.document",
    }
    assert service.files_resource.create_kwargs["media_body"].mimetype == "text/markdown"


def test_google_drive_upload_schema_offers_only_the_workspace_types_drive_converts_to(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tool, _service, _workspace_root = _google_drive_write_tool(tmp_path, monkeypatch)

    parameters = dict(toolkit_offers(tool, "google_drive_write").parameters)

    assert parameters["properties"]["convert_to"]["enum"] == ["document", "spreadsheet", "presentation"]
    assert "convert_to" not in parameters["required"]


def test_google_drive_update_replaces_a_google_doc_with_the_converted_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A Google Doc is sent its new contents as any file is, without first asking Drive what kind of file it is."""
    tool, service, workspace_root = _google_drive_write_tool(tmp_path, monkeypatch)
    replacement = workspace_root / "plan.html"
    replacement.write_text("<h1>Revised plan</h1>")

    result = json.loads(tool.google_drive_write(action="update", file_id="file-id", local_path="plan.html"))

    assert result == {"id": "file-id"}
    assert service.files_resource.get_kwargs is None
    assert service.files_resource.update_kwargs is not None
    media = service.files_resource.update_kwargs["media_body"]
    assert media.content == replacement.read_bytes()
    assert media.mimetype == "text/html"
    assert service.files_resource.update_kwargs == {
        "fileId": "file-id",
        "media_body": media,
        "fields": "id,name,mimeType,modifiedTime,size,parents,trashed,webViewLink",
        "supportsAllDrives": True,
    }


def test_google_drive_upload_rejects_absolute_workspace_escape(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tool, service, _workspace_root = _google_drive_write_tool(tmp_path, monkeypatch)
    outside_path = tmp_path / "outside.txt"
    outside_path.write_text("private")

    result = json.loads(tool.google_drive_write(action="upload", local_path=str(outside_path)))

    assert "inside the agent workspace" in result["error"]
    assert service.files_resource.create_kwargs is None


@pytest.mark.parametrize("file_access", ["workspace", "unrestricted"])
def test_google_drive_upload_outside_workspace_follows_file_access(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    file_access: FileAccess,
) -> None:
    tool, service, _workspace_root = _google_drive_write_tool(tmp_path, monkeypatch, file_access)
    outside_path = tmp_path / "outside.txt"
    outside_path.write_text("private")

    result = json.loads(tool.google_drive_write(action="upload", local_path=str(outside_path)))

    if file_access == "workspace":
        assert "inside the agent workspace" in result["error"]
        assert service.files_resource.create_kwargs is None
        return
    assert result["id"] == "created-id"
    assert service.files_resource.create_kwargs is not None
    assert service.files_resource.create_kwargs["media_body"].content == b"private"


def test_google_drive_upload_requires_workspace(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("mindroom.custom_tools.google_drive.MediaIoBaseUpload", _FakeMediaIoBaseUpload)
    outside_path = tmp_path / "outside.txt"
    outside_path.write_text("private")
    tool = GoogleDriveTools(
        runtime_paths=_runtime_paths_with_google_drive_client(tmp_path),
        credentials_manager=CredentialsManager(tmp_path / "credentials"),
        creds=_valid_credentials(),
        tool_output_workspace_root=None,
    )
    service = _FakeDriveService()
    tool.service = service

    result = json.loads(tool.google_drive_write(action="upload", local_path=str(outside_path)))

    assert "Google Drive local_path" in result["error"]
    assert "requires an agent workspace" in result["error"]
    assert service.files_resource.create_kwargs is None


def test_google_drive_create_folder_uses_optional_parent(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tool, service, _workspace_root = _google_drive_write_tool(tmp_path, monkeypatch)

    result = json.loads(tool.google_drive_write(action="create_folder", name="Plans", parent_id="parent-id"))

    assert result["id"] == "created-id"
    assert service.files_resource.create_kwargs == {
        "body": {
            "name": "Plans",
            "mimeType": "application/vnd.google-apps.folder",
            "parents": ["parent-id"],
        },
        "fields": "id,name,mimeType,modifiedTime,size,parents,trashed,webViewLink",
        "supportsAllDrives": True,
    }


def test_google_drive_move_file_replaces_parents_and_optionally_renames(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tool, service, _workspace_root = _google_drive_write_tool(tmp_path, monkeypatch)
    service.files_resource.file_metadata = {"parents": ["old-parent", "new-parent"]}

    result = json.loads(
        tool.google_drive_write(action="move", file_id="file-id", parent_id="new-parent", name="Renamed.txt"),
    )

    assert result == {"id": "file-id", "name": "Renamed.txt"}
    assert service.files_resource.get_kwargs == {
        "fileId": "file-id",
        "fields": "parents",
        "supportsAllDrives": True,
    }
    assert service.files_resource.update_kwargs == {
        "fileId": "file-id",
        "body": {"name": "Renamed.txt"},
        "fields": "id,name,mimeType,modifiedTime,size,parents,trashed,webViewLink",
        "supportsAllDrives": True,
        "removeParents": "old-parent",
    }


def test_google_drive_trash_file_uses_soft_delete(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tool, service, _workspace_root = _google_drive_write_tool(tmp_path, monkeypatch)

    result = json.loads(tool.google_drive_write(action="trash", file_id="file-id"))

    assert result == {"id": "file-id", "trashed": True}
    assert service.files_resource.update_kwargs == {
        "fileId": "file-id",
        "body": {"trashed": True},
        "fields": "id,name,mimeType,modifiedTime,size,parents,trashed,webViewLink",
        "supportsAllDrives": True,
    }


def test_google_drive_read_metadata_supports_shared_drive_files(tmp_path: Path) -> None:
    runtime_paths = _runtime_paths_with_google_drive_client(tmp_path)
    tool = GoogleDriveTools(
        runtime_paths=runtime_paths,
        credentials_manager=CredentialsManager(tmp_path / "credentials"),
        creds=_valid_credentials(),
    )
    service = _FakeDriveService()
    tool.service = service

    result = json.loads(tool.google_drive_read(action="read", file_id="shared-drive-folder-id"))

    assert result["error"] == "Cannot read application/vnd.google-apps.folder as text."
    assert service.files_resource.get_kwargs == {
        "fileId": "shared-drive-folder-id",
        "fields": tool.READ_METADATA_FIELDS,
        "supportsAllDrives": True,
    }


def test_google_drive_read_media_supports_shared_drive_files(tmp_path: Path) -> None:
    runtime_paths = _runtime_paths_with_google_drive_client(tmp_path)
    tool = GoogleDriveTools(
        runtime_paths=runtime_paths,
        credentials_manager=CredentialsManager(tmp_path / "credentials"),
        creds=_valid_credentials(),
    )
    service = _FakeDriveService()
    service.files_resource.file_metadata = {
        "name": "notes.txt",
        "mimeType": "text/plain",
        "size": "5",
        "webViewLink": "https://drive.google.com/file/d/example",
    }
    tool.service = service
    tool._download_bytes = lambda _request: b"hello"

    result = json.loads(tool.google_drive_read(action="read", file_id="shared-drive-file-id"))

    assert result["content"] == "hello"
    assert service.files_resource.get_media_kwargs == {
        "fileId": "shared-drive-file-id",
        "supportsAllDrives": True,
    }
    assert service.files_resource.export_media_kwargs is None


@pytest.mark.parametrize(
    ("name", "mime_type", "content"),
    [
        ("report.pdf", "application/pdf", b"%PDF-1.7\n%\xe2\xe3\xcf\xd3\n1 0 obj\nstream\nx\x9c\x00\x01"),
        (
            "plain.pdf",
            "application/pdf",
            b"%PDF-1.4\n1 0 obj\n<< /Length 44 >>\nstream\nBT /F1 12 Tf (Hello) Tj ET\nendstream",
        ),
        ("report.docx", _DOCX_MIME_TYPE, b"PK\x03\x04\x14\x00\x06\x00\x08\x00[Content_Types].xml"),
        ("voice memo.m4a", "audio/mp4", _M4A_HEADER),
    ],
)
def test_google_drive_read_refuses_binary_content_and_names_enabled_download_function(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    name: str,
    mime_type: str,
    content: bytes,
) -> None:
    tool, service = _google_drive_download_tool(tmp_path, monkeypatch)
    service.files_resource.file_metadata = {"name": name, "mimeType": mime_type, "size": str(len(content))}
    tool._download_bytes = lambda _request: content

    result = json.loads(tool.google_drive_read(action="read", file_id="shared-drive-file-id"))

    assert result["error"] == f"Cannot read {mime_type} as text. Use google_drive_read(action='download') instead."
    assert "content" not in result


def test_google_drive_read_names_no_download_function_its_filters_leave_out(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A Drive toolkit whose function filters leave out the download function names none when it refuses a read."""
    tool, service = _google_drive_download_tool(tmp_path, monkeypatch)
    assert "google_drive_read" in toolkit_function_names(tool)
    offered = [name for name in toolkit_function_names(tool) if name != "google_drive_read"]
    configure_toolkit_functions(tool, offered=offered)
    content = b"%PDF-1.7\n%\xe2\xe3\xcf\xd3\n1 0 obj\nstream\nx\x9c\x00\x01"
    service.files_resource.file_metadata = {
        "name": "report.pdf",
        "mimeType": "application/pdf",
        "size": str(len(content)),
    }
    tool._download_bytes = lambda _request: content

    result = json.loads(tool.google_drive_read(action="read", file_id="shared-drive-file-id"))

    assert result["error"] == "Cannot read application/pdf as text."


@pytest.mark.parametrize(
    ("name", "mime_type", "content", "text"),
    [
        ("config.yaml", "application/octet-stream", "name: été".encode(), "name: été"),
        ("people.csv", "text/csv", "name\nMüller\n".encode("cp1252"), "name\nM\ufffdller\n"),
        ("people.xml", "application/xml", "<n>Müller</n>".encode("latin-1"), "<n>M\ufffdller</n>"),
        ("app.ts", "video/mp2t", b"export const x = 1;\n", "export const x = 1;\n"),
    ],
)
def test_google_drive_read_returns_text_without_nul_bytes(
    tmp_path: Path,
    name: str,
    mime_type: str,
    content: bytes,
    text: str,
) -> None:
    runtime_paths = _runtime_paths_with_google_drive_client(tmp_path)
    tool = GoogleDriveTools(
        runtime_paths=runtime_paths,
        credentials_manager=CredentialsManager(tmp_path / "credentials"),
        creds=_valid_credentials(),
    )
    service = _FakeDriveService()
    service.files_resource.file_metadata = {"name": name, "mimeType": mime_type, "size": str(len(content))}
    tool.service = service
    tool._download_bytes = lambda _request: content

    result = json.loads(tool.google_drive_read(action="read", file_id="shared-drive-file-id"))

    assert result["content"] == text


def test_google_drive_read_returns_markdown_file_as_text(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A small text file reads exactly as before downloads existed, whether or not the download function is offered."""
    tool, service = _google_drive_download_tool(tmp_path, monkeypatch)
    content = "# Notes\n\n- ship it\n"
    metadata = {
        "name": "notes.md",
        "mimeType": "text/markdown",
        "size": str(len(content)),
        "webViewLink": "https://drive.google.com/file/d/example",
    }
    service.files_resource.file_metadata = metadata
    tool._download_bytes = lambda _request: content.encode()

    result = tool.google_drive_read(action="read", file_id="notes-file-id")

    assert json.loads(result) == {
        "file": {"id": "notes-file-id", **metadata},
        "content": content,
        "contentLength": len(content),
        "exportMimeType": None,
    }
    assert list(tmp_path.glob("google-drive-downloads*")) == []


@pytest.mark.parametrize(
    ("name", "mime_type"),
    [
        ("voice memo.m4a", "audio/mp4"),
        ("demo.mp4", "video/mp4"),
        ("photo.png", "image/png"),
        ("backup.zip", "application/zip"),
        ("scan.pdf", "application/pdf"),
    ],
)
def test_google_drive_read_refuses_large_binary_type_as_binary_without_fetching_it(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    name: str,
    mime_type: str,
) -> None:
    """A binary type over max_read_size gets the advice to download it, not the size error, and nothing is fetched."""
    tool, service = _google_drive_download_tool(tmp_path, monkeypatch)
    service.files_resource.file_metadata = {"name": name, "mimeType": mime_type, "size": "15449105"}

    result = json.loads(tool.google_drive_read(action="read", file_id="binary-file-id"))

    assert result["error"] == f"Cannot read {mime_type} as text. Use google_drive_read(action='download') instead."
    assert service.files_resource.get_media_kwargs is None


def test_google_drive_large_file_error_names_no_download_function_when_none_is_offered(tmp_path: Path) -> None:
    runtime_paths = _runtime_paths_with_google_drive_client(tmp_path)
    tool = GoogleDriveTools(
        runtime_paths=runtime_paths,
        credentials_manager=CredentialsManager(tmp_path / "credentials"),
        creds=_valid_credentials(),
        max_read_size=4,
    )
    service = _FakeDriveService()
    service.files_resource.file_metadata = {
        "name": "notes.txt",
        "mimeType": "text/plain",
        "size": "5",
        "webViewLink": "https://drive.google.com/file/d/example",
    }
    tool.service = service

    result = json.loads(tool.google_drive_read(action="read", file_id="shared-drive-file-id"))

    assert result["error"] == "File is 5 bytes, exceeds max_read_size (4)."
    assert service.files_resource.get_media_kwargs is None


@pytest.mark.parametrize(
    ("metadata", "refusal", "download_error"),
    [
        pytest.param(
            {"name": "Architecture", "mimeType": "application/vnd.google-apps.drawing"},
            "Cannot read application/vnd.google-apps.drawing as text.",
            None,
            id="drawing",
        ),
        pytest.param(
            {"name": "Q3 plans", "mimeType": "application/vnd.google-apps.folder"},
            "Cannot read application/vnd.google-apps.folder as text.",
            "Unsupported Workspace file type for download: application/vnd.google-apps.folder",
            id="folder",
        ),
        pytest.param(
            {"name": "Launch video", "mimeType": "application/vnd.google-apps.vid"},
            "Cannot read application/vnd.google-apps.vid as text.",
            "Unsupported Workspace file type for download: application/vnd.google-apps.vid",
            id="vids",
        ),
        pytest.param(
            {"name": "Budget 2025/26.pdf", "mimeType": "application/pdf", "size": "9"},
            "Cannot read application/pdf as text.",
            None,
            id="slash-in-name",
        ),
        pytest.param(
            {"name": "export.csv", "mimeType": "text/csv", "size": str(50 * _MIB)},
            f"File is {50 * _MIB} bytes, exceeds max_read_size ({10 * _MIB}).",
            None,
            id="over-read-size",
        ),
        pytest.param(
            {"name": "diagram.svg", "mimeType": "image/svg+xml", "size": str(50 * _MIB)},
            f"File is {50 * _MIB} bytes, exceeds max_read_size ({10 * _MIB}).",
            None,
            id="over-read-size-svg",
        ),
        pytest.param(
            {"name": "recording.mp4", "mimeType": "video/mp4", "size": str(150 * _MIB)},
            "Cannot read video/mp4 as text.",
            f"File is {150 * _MIB} bytes, exceeds max_download_size ({100 * _MIB}). "
            "Raise the google_drive max_download_size setting to download it.",
            id="over-download-size",
        ),
    ],
)
@pytest.mark.parametrize("prefix", [pytest.param("", id="default"), pytest.param("work_", id="workspace")])
def test_google_drive_read_refusal_advises_download_only_for_files_the_download_saves(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    metadata: dict[str, object],
    refusal: str,
    download_error: str | None,
    prefix: str,
) -> None:
    """A refused read names the download function, as offered, only for a file it saves, else gives its refusal."""
    tool, service = _google_drive_download_tool(tmp_path, monkeypatch)
    if prefix:
        # An additional Google workspace's tool renames every function of its toolkit this way.
        rename_toolkit_functions(tool, {name: f"{prefix}{name}" for name in toolkit_function_names(tool)})
    service.files_resource.file_metadata = metadata
    tool._download_bytes = lambda _request: b"%PDF-1.7\n"

    result = json.loads(tool.google_drive_read(action="read", file_id="shared-drive-file-id"))

    download_function = f"{prefix}google_drive_read(action='download')"
    if download_error is None:
        assert result["error"] == f"{refusal} Use {download_function} instead."
    else:
        assert result["error"] == f"{refusal} {download_function} would refuse it too: {download_error}"
    assert (
        json.loads(tool.google_drive_read(action="download", file_id="shared-drive-file-id")).get("error")
        == download_error
    )


def test_google_drive_download_exports_a_workspace_type_without_a_default_export_to_a_requested_format(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An explicit export format reaches Drive for a Workspace type that has no default download export."""
    tool, service = _google_drive_download_tool(tmp_path, monkeypatch)
    service.files_resource.file_metadata = {"name": "Whiteboard", "mimeType": "application/vnd.google-apps.jam"}

    result = json.loads(
        tool.google_drive_read(action="download", file_id="shared-drive-file-id", export_format="application/pdf"),
    )

    assert result["status"] == "exported"
    assert result["mimeType"] == "application/pdf"
    assert result["originalMimeType"] == "application/vnd.google-apps.jam"
    assert Path(result["path"]) == _saved_path(tmp_path, "Whiteboard.pdf")
    assert service.files_resource.export_media_kwargs == {
        "fileId": "shared-drive-file-id",
        "mimeType": "application/pdf",
    }


def test_google_drive_download_media_supports_shared_drive_files(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tool, service = _google_drive_download_tool(tmp_path, monkeypatch)
    service.files_resource.file_metadata = {
        "name": "notes.txt",
        "mimeType": "text/plain",
        "webViewLink": "https://drive.google.com/file/d/example",
    }

    result = json.loads(tool.google_drive_read(action="download", file_id="shared-drive-file-id"))

    assert result["status"] == "downloaded"
    assert Path(result["path"]) == _saved_path(tmp_path, "notes.txt")
    assert _saved_path(tmp_path, "notes.txt").read_text() == "hello"
    assert service.files_resource.get_media_kwargs == {
        "fileId": "shared-drive-file-id",
        "supportsAllDrives": True,
    }
    assert service.files_resource.export_media_kwargs is None


def test_google_drive_download_saves_binary_file_and_reports_its_size_and_type(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A 15 MB recording, over max_read_size but within max_download_size, lands byte for byte in the workspace."""
    tool, service = _google_drive_download_tool(tmp_path, monkeypatch)
    content = (_M4A_HEADER + bytes(range(256)) * 60_350)[:15_449_105]
    service.files_resource.file_metadata = {
        "name": "voice memo.m4a",
        "mimeType": "audio/mp4",
        "size": str(len(content)),
    }
    service.files_resource.media_content = content

    result = json.loads(tool.google_drive_read(action="download", file_id="recording-file-id"))

    saved = _saved_path(tmp_path, "voice memo.m4a", "recording-file-id")
    assert result == {
        "fileId": "recording-file-id",
        "name": "voice memo.m4a",
        "path": str(saved),
        "size": 15_449_105,
        "mimeType": "audio/mp4",
        "status": "downloaded",
    }
    assert hashlib.sha256(saved.read_bytes()).hexdigest() == hashlib.sha256(content).hexdigest()


def test_google_drive_download_refuses_file_over_default_max_download_size(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tool, service = _google_drive_download_tool(tmp_path, monkeypatch)
    service.files_resource.file_metadata = {"name": "lecture.mp4", "mimeType": "video/mp4", "size": str(150 * _MIB)}

    result = json.loads(tool.google_drive_read(action="download", file_id="lecture-file-id"))

    assert result["error"] == (
        f"File is {150 * _MIB} bytes, exceeds max_download_size ({100 * _MIB}). "
        "Raise the google_drive max_download_size setting to download it."
    )
    assert service.files_resource.get_media_kwargs is None
    assert not (tmp_path / "google-drive-downloads").exists()


def test_google_drive_downloads_of_files_with_the_same_name_do_not_overwrite_each_other(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tool, service = _google_drive_download_tool(tmp_path, monkeypatch)
    service.files_resource.file_metadata = {"name": "recording.m4a", "mimeType": "audio/mp4"}
    paths = []
    for file_id, content in (("first-file-id", b"first"), ("second-file-id", b"second")):
        service.files_resource.media_content = content
        paths.append(Path(json.loads(tool.google_drive_read(action="download", file_id=file_id))["path"]))

    assert paths == [
        _saved_path(tmp_path, "recording.m4a", "first-file-id"),
        _saved_path(tmp_path, "recording.m4a", "second-file-id"),
    ]
    assert [path.read_bytes() for path in paths] == [b"first", b"second"]


def test_google_drive_download_of_the_same_file_again_replaces_its_copy(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tool, service = _google_drive_download_tool(tmp_path, monkeypatch)
    service.files_resource.file_metadata = {"name": "recording.m4a", "mimeType": "audio/mp4"}
    for content in (b"old", b"new"):
        service.files_resource.media_content = content
        result = json.loads(tool.google_drive_read(action="download", file_id="recording-file-id"))

    saved = _saved_path(tmp_path, "recording.m4a", "recording-file-id")
    assert Path(result["path"]) == saved
    assert saved.read_bytes() == b"new"
    assert list(saved.parent.iterdir()) == [saved]


@pytest.mark.parametrize(
    ("name", "mime_type", "extension"),
    [
        pytest.param("Weekly sync " + "x" * 300 + ".m4a", "audio/mp4", ".m4a", id="ascii"),
        pytest.param("会议记录" * 30 + ".m4a", "audio/mp4", ".m4a", id="cjk"),
        pytest.param("Plan v1.2 " + "x" * 300, "application/vnd.google-apps.document", ".docx", id="dot-in-title"),
    ],
)
def test_google_drive_download_shortens_a_name_too_long_for_the_file_system(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    name: str,
    mime_type: str,
    extension: str,
) -> None:
    tool, service = _google_drive_download_tool(tmp_path, monkeypatch)
    service.files_resource.file_metadata = {"name": name, "mimeType": mime_type}

    result = json.loads(tool.google_drive_read(action="download", file_id="recording-file-id"))

    saved = Path(result["path"])
    assert result["name"] == name
    assert saved.parent == tmp_path / "google-drive-downloads" / "recording-file-id"
    assert saved.name.endswith(extension)
    assert name.startswith(saved.name.removesuffix(extension))
    assert len(saved.name.encode()) <= 200 + len(extension)
    assert saved.read_bytes() == b"hello"


def test_google_drive_download_returns_absolute_path_for_relative_workspace(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    workspace = Path("workspace")
    workspace.mkdir()
    tool, service = _google_drive_download_tool(tmp_path, monkeypatch, download_dir=workspace)
    service.files_resource.file_metadata = {"name": "notes.txt", "mimeType": "text/plain"}

    result = json.loads(tool.google_drive_read(action="download", file_id="shared-drive-file-id"))

    assert result["status"] == "downloaded"
    assert Path(result["path"]) == _saved_path(tmp_path / "workspace", "notes.txt")
    assert Path(result["path"]).read_bytes() == b"hello"


@pytest.mark.parametrize(
    ("name", "saved_name"),
    [
        ("../../etc/passwd", ".._.._etc_passwd"),
        ("/etc/passwd", "_etc_passwd"),
        ("folder\\notes.txt", "folder_notes.txt"),
        ("C:\\notes.txt", "C:_notes.txt"),
        ("line\nbreak\x00.txt", "line_break_.txt"),
        ("..", "file"),
        (" ", "file"),
    ],
)
def test_google_drive_download_sanitizes_filename_into_its_download_directory(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    name: str,
    saved_name: str,
) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    tool, service = _google_drive_download_tool(tmp_path, monkeypatch, download_dir=workspace)
    service.files_resource.file_metadata = {"name": name, "mimeType": "text/plain"}

    result = json.loads(tool.google_drive_read(action="download", file_id="shared-drive-file-id"))

    assert Path(result["path"]) == _saved_path(workspace, saved_name)
    assert result["name"] == name
    assert _saved_path(workspace, saved_name).read_bytes() == b"hello"
    saved_files = [path for path in tmp_path.rglob("*") if path.is_file() and "credentials" not in path.parts]
    assert [path for path in saved_files if workspace not in path.parents] == []


def test_google_drive_download_rejects_missing_filename_metadata(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tool, service = _google_drive_download_tool(tmp_path, monkeypatch, download_dir=tmp_path / "downloads")
    service.files_resource.file_metadata = {
        "mimeType": "text/plain",
        "webViewLink": "https://drive.google.com/file/d/example",
    }

    result = json.loads(tool.google_drive_read(action="download", file_id="shared-drive-file-id"))

    assert result["error"] == "Google Drive file metadata is missing a filename"
    assert not (tmp_path / "downloads").exists()
    assert service.files_resource.get_media_kwargs is None
    assert service.files_resource.export_media_kwargs is None


@pytest.mark.parametrize("linked", ["file", "file-directory"])
def test_google_drive_download_rejects_symlink_escape(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    linked: str,
) -> None:
    download_dir = tmp_path / "downloads"
    target_dir = download_dir / "google-drive-downloads" / "shared-drive-file-id"
    outside_dir = tmp_path / "outside"
    outside_dir.mkdir()
    outside_path = outside_dir / "notes.txt"
    outside_path.write_text("outside")
    if linked == "file":
        target_dir.mkdir(parents=True)
        (target_dir / "notes.txt").symlink_to(outside_path)
    else:
        target_dir.parent.mkdir(parents=True)
        target_dir.symlink_to(outside_dir, target_is_directory=True)
    tool, service = _google_drive_download_tool(tmp_path, monkeypatch, download_dir=download_dir)
    service.files_resource.file_metadata = {
        "name": "notes.txt",
        "mimeType": "text/plain",
        "webViewLink": "https://drive.google.com/file/d/example",
    }

    result = json.loads(tool.google_drive_read(action="download", file_id="shared-drive-file-id"))

    assert result["error"] == "A link in the google-drive-downloads path blocks this download"
    assert outside_path.read_text() == "outside"
    assert service.files_resource.get_media_kwargs is None
    assert service.files_resource.export_media_kwargs is None


@pytest.mark.parametrize("before_construction", [True, False])
@pytest.mark.parametrize("mime_type", ["text/plain", "application/vnd.google-apps.document"])
def test_google_drive_download_rejects_symlinked_download_root(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    before_construction: bool,
    mime_type: str,
) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    outside_file = outside / "notes.txt"
    outside_file.write_bytes(b"outside")
    download_root = workspace / "google-drive-downloads"
    if before_construction:
        download_root.symlink_to(outside, target_is_directory=True)
    tool, service = _google_drive_download_tool(tmp_path, monkeypatch, download_dir=workspace)
    if not before_construction:
        download_root.symlink_to(outside, target_is_directory=True)
    service.files_resource.file_metadata = {"name": "notes.txt", "mimeType": mime_type}

    result = json.loads(tool.google_drive_read(action="download", file_id="shared-drive-file-id"))

    assert outside_file.read_bytes() == b"outside"
    assert "error" in result
    assert service.files_resource.get_media_kwargs is None
    assert service.files_resource.export_media_kwargs is None


@pytest.mark.parametrize("mime_type", ["text/plain", "application/vnd.google-apps.document"])
def test_google_drive_download_pins_directory_during_request_creation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mime_type: str,
) -> None:
    tool, service = _google_drive_download_tool(tmp_path, monkeypatch)
    service.files_resource.file_metadata = {"name": "notes.txt", "mimeType": mime_type}
    download_root = tmp_path / "google-drive-downloads"
    original_root = tmp_path / "original-downloads"
    outside = tmp_path / "outside"
    outside.mkdir()
    outside_file = outside / "notes.txt"
    outside_file.write_bytes(b"outside")

    def swap_download_root(**_kwargs: object) -> _FakeDriveRequest:
        download_root.rename(original_root)
        download_root.symlink_to(outside, target_is_directory=True)
        return _FakeDriveRequest({})

    method_name = "get_media" if mime_type == "text/plain" else "export_media"
    monkeypatch.setattr(service.files_resource, method_name, swap_download_root)

    result = json.loads(tool.google_drive_read(action="download", file_id="shared-drive-file-id"))

    saved_name = "notes.txt" if mime_type == "text/plain" else "notes.txt.docx"
    assert outside_file.read_bytes() == b"outside"
    assert "error" not in result
    assert (original_root / "shared-drive-file-id" / saved_name).read_bytes() == b"hello"


def test_google_drive_download_failure_preserves_existing_file_and_cleans_partial_download(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tool, service = _google_drive_download_tool(tmp_path, monkeypatch)
    service.files_resource.file_metadata = {"name": "notes.txt", "mimeType": "text/plain"}
    download_root = tmp_path / "google-drive-downloads" / "shared-drive-file-id"
    download_root.mkdir(parents=True)
    existing_file = download_root / "notes.txt"
    existing_file.write_bytes(b"original")

    class FailingDownload(_FakeMediaIoBaseDownload):
        def next_chunk(self) -> tuple[None, bool]:
            self._file_handle.write(b"partial")
            msg = "Download interrupted"
            raise RuntimeError(msg)

    monkeypatch.setattr("mindroom.custom_tools.google_drive.MediaIoBaseDownload", FailingDownload)

    result = json.loads(tool.google_drive_read(action="download", file_id="shared-drive-file-id"))

    assert "Download interrupted" in result["error"]
    assert existing_file.read_bytes() == b"original"
    assert list(download_root.iterdir()) == [existing_file]


def test_google_drive_download_refuses_file_larger_than_max_download_size(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tool, service = _google_drive_download_tool(tmp_path, monkeypatch, max_download_size="4")
    service.files_resource.file_metadata = {"name": "archive.bin", "mimeType": "application/zip", "size": "5"}

    result = json.loads(tool.google_drive_read(action="download", file_id="shared-drive-file-id"))

    assert result["error"] == (
        "File is 5 bytes, exceeds max_download_size (4). Raise the google_drive max_download_size setting to download it."
    )
    assert "size" in str(service.files_resource.get_kwargs["fields"]).split(",")
    assert service.files_resource.get_media_kwargs is None
    assert not (tmp_path / "google-drive-downloads").exists()


@pytest.mark.parametrize("mime_type", ["text/plain", "application/vnd.google-apps.document"])
def test_google_drive_download_stops_writing_past_max_download_size(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mime_type: str,
) -> None:
    """A stream longer than the limit is cut off and leaves no file, whatever the metadata said."""
    tool, service = _google_drive_download_tool(tmp_path, monkeypatch, max_download_size=8)
    service.files_resource.file_metadata = {"name": "notes.txt", "mimeType": mime_type}
    chunks_written: list[bytes] = []

    class OversizedDownload(_FakeMediaIoBaseDownload):
        def next_chunk(self) -> tuple[None, bool]:
            self._file_handle.write(b"hello")
            chunks_written.append(b"hello")
            return None, len(chunks_written) == 3

    monkeypatch.setattr("mindroom.custom_tools.google_drive.MediaIoBaseDownload", OversizedDownload)

    result = json.loads(tool.google_drive_read(action="download", file_id="shared-drive-file-id"))

    assert result["error"] == (
        "Google Drive download exceeds max_download_size (8 bytes). "
        "Raise the google_drive max_download_size setting to download it."
    )
    assert len(chunks_written) <= 1
    assert [path for path in (tmp_path / "google-drive-downloads").rglob("*") if not path.is_dir()] == []


@pytest.mark.parametrize(("name", "saved_name"), [("proposal", "proposal.docx"), ("Plan v1.2", "Plan v1.2.docx")])
def test_google_drive_download_adds_export_extension_inside_download_dir(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    name: str,
    saved_name: str,
) -> None:
    tool, service = _google_drive_download_tool(tmp_path, monkeypatch)
    service.files_resource.file_metadata = {
        "name": name,
        "mimeType": "application/vnd.google-apps.document",
        "webViewLink": "https://drive.google.com/document/d/example",
    }
    service.files_resource.media_content = b"docx"

    result = json.loads(tool.google_drive_read(action="download", file_id="shared-drive-file-id"))

    assert result["status"] == "exported"
    assert result["size"] == 4
    assert Path(result["path"]) == _saved_path(tmp_path, saved_name)
    assert _saved_path(tmp_path, saved_name).read_bytes() == b"docx"
    assert service.files_resource.export_media_kwargs == {
        "fileId": "shared-drive-file-id",
        "mimeType": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    }
    assert service.files_resource.get_media_kwargs is None


def test_google_drive_download_exports_complete_spreadsheet_as_xlsx(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tool, service = _google_drive_download_tool(tmp_path, monkeypatch)
    service.files_resource.file_metadata = {
        "name": "hardware-baseline",
        "mimeType": "application/vnd.google-apps.spreadsheet",
        "webViewLink": "https://drive.google.com/spreadsheets/d/example",
    }
    service.files_resource.media_content = b"xlsx workbook"

    result = json.loads(tool.google_drive_read(action="download", file_id="shared-drive-file-id"))

    assert result["status"] == "exported"
    assert Path(result["path"]) == _saved_path(tmp_path, "hardware-baseline.xlsx")
    assert _saved_path(tmp_path, "hardware-baseline.xlsx").read_bytes() == b"xlsx workbook"
    assert service.files_resource.export_media_kwargs == {
        "fileId": "shared-drive-file-id",
        "mimeType": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    }
    assert service.files_resource.get_media_kwargs is None


def test_google_drive_download_preserves_existing_export_extension(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tool, service = _google_drive_download_tool(tmp_path, monkeypatch)
    service.files_resource.file_metadata = {
        "name": "proposal.docx",
        "mimeType": "application/vnd.google-apps.document",
        "webViewLink": "https://drive.google.com/document/d/example",
    }
    service.files_resource.media_content = b"docx"

    result = json.loads(tool.google_drive_read(action="download", file_id="shared-drive-file-id"))

    assert result["status"] == "exported"
    assert Path(result["path"]) == _saved_path(tmp_path, "proposal.docx")
    assert _saved_path(tmp_path, "proposal.docx").read_bytes() == b"docx"
    assert not _saved_path(tmp_path, "proposal.docx.docx").exists()
    assert service.files_resource.export_media_kwargs == {
        "fileId": "shared-drive-file-id",
        "mimeType": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    }
    assert service.files_resource.get_media_kwargs is None


def test_google_drive_upload_refuses_file_swapped_for_link_after_check(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Worker code swapping the checked workspace file for a link must not redirect the upload."""
    tool, service, workspace_root = _google_drive_write_tool(tmp_path, monkeypatch)
    checked = workspace_root / "plan.txt"
    checked.write_text("plan")
    secret = tmp_path / "secret.txt"
    secret.write_text("private")
    resolve = resolve_agent_file

    def resolve_then_swap(*args: object, **kwargs: object) -> object:
        authorized = resolve(*args, **kwargs)
        checked.unlink()
        checked.symlink_to(secret)
        return authorized

    monkeypatch.setattr(google_drive_module, "resolve_agent_file", resolve_then_swap)

    result = json.loads(tool.google_drive_write(action="upload", local_path="plan.txt"))

    assert "error" in result
    assert service.files_resource.create_kwargs is None


def test_google_drive_explicit_scopes_enforce_read_and_write_operations(tmp_path: Path) -> None:
    write_capable_creds = _valid_credentials()

    with pytest.raises(ValueError, match="read scope"):
        GoogleDriveTools(
            runtime_paths=_runtime_paths_with_google_drive_client(tmp_path),
            credentials_manager=CredentialsManager(tmp_path / "credentials"),
            creds=write_capable_creds,
            write=False,
            scopes=["https://www.googleapis.com/auth/drive.file"],
        )

    with pytest.raises(ValueError, match="read scope"):
        GoogleDriveTools(
            runtime_paths=_runtime_paths_with_google_drive_client(tmp_path),
            credentials_manager=CredentialsManager(tmp_path / "credentials"),
            creds=write_capable_creds,
            tool_output_workspace_root=tmp_path,
            list_files=False,
            search_files=False,
            read_file=False,
            download_file=True,
            write=False,
            scopes=["https://www.googleapis.com/auth/drive.file"],
        )

    with pytest.raises(ValueError, match="write scope"):
        GoogleDriveTools(
            runtime_paths=_runtime_paths_with_google_drive_client(tmp_path),
            credentials_manager=CredentialsManager(tmp_path / "credentials"),
            creds=write_capable_creds,
            write=True,
            scopes=["https://www.googleapis.com/auth/drive.readonly"],
        )

    read_only_tool = GoogleDriveTools(
        runtime_paths=_runtime_paths_with_google_drive_client(tmp_path),
        credentials_manager=CredentialsManager(tmp_path / "credentials"),
        creds=write_capable_creds,
        tool_output_workspace_root=tmp_path,
        write=False,
        scopes=["https://www.googleapis.com/auth/drive.readonly"],
    )
    assert set(read_only_tool.functions) == {"google_drive_read"}
    assert toolkit_offers(read_only_tool, "google_drive_read").parameters["properties"]["action"]["enum"] == [
        "list",
        "search",
        "read",
        "download",
    ]

    write_only_tool = GoogleDriveTools(
        runtime_paths=_runtime_paths_with_google_drive_client(tmp_path),
        credentials_manager=CredentialsManager(tmp_path / "credentials"),
        creds=write_capable_creds,
        list_files=False,
        search_files=False,
        read_file=False,
        download_file=False,
        write=True,
        scopes=["https://www.googleapis.com/auth/drive.file"],
    )
    assert set(write_only_tool.functions) == {"google_drive_write"}

    full_drive_tool = GoogleDriveTools(
        runtime_paths=_runtime_paths_with_google_drive_client(tmp_path),
        credentials_manager=CredentialsManager(tmp_path / "credentials"),
        creds=write_capable_creds,
        tool_output_workspace_root=tmp_path,
        scopes=["https://www.googleapis.com/auth/drive"],
    )
    assert "google_drive_read" in full_drive_tool.functions
    assert "google_drive_write" in full_drive_tool.functions


def test_google_drive_explicit_none_toggles_disable_operations(tmp_path: Path) -> None:
    tool = get_tool_by_name(
        "google_drive",
        _runtime_paths_with_google_drive_client(tmp_path),
        credentials_manager=CredentialsManager(tmp_path / "credentials"),
        tool_config_overrides={"write": None, "download_file": None},
        tool_output_workspace_root=tmp_path,
        worker_target=None,
        runs_in_worker=False,
        tools=builtin_tool_registry(),
    )
    assert isinstance(tool, GoogleDriveTools)
    assert set(tool.functions) == {"google_drive_read"}
    assert toolkit_offers(tool, "google_drive_read").parameters["properties"]["action"]["enum"] == [
        "list",
        "search",
        "read",
    ]


@pytest.mark.parametrize(
    ("filter_kwargs", "expected_match"),
    [
        ({"exclude_tools": ["trash_file"]}, "google_drive_write"),
        ({"exclude_tools": ["google_drive_trash_file"]}, "google_drive_write"),
        ({"include_tools": ["list_files"]}, "google_drive_read"),
        ({"include_tools": ["google_drive_search_files"]}, "google_drive_read"),
        ({"exclude_tools": ["nonexistent_drive_fn"]}, "unknown function"),
        ({"include_tools": ["nonexistent_drive_fn"]}, "unknown function"),
    ],
)
def test_google_drive_constructor_rejects_retired_and_unknown_tool_filters(
    tmp_path: Path,
    filter_kwargs: dict[str, list[str]],
    expected_match: str,
) -> None:
    """Direct GoogleDriveTools constructors fail closed on retired or unknown include/exclude tool names."""
    with pytest.raises(ValueError, match=expected_match):
        GoogleDriveTools(
            runtime_paths=_runtime_paths_with_google_drive_client(tmp_path),
            credentials_manager=CredentialsManager(tmp_path / "credentials"),
            creds=_valid_credentials(),
            tool_output_workspace_root=tmp_path,
            **filter_kwargs,
        )


def test_google_drive_search_honors_limits_above_100_and_validates_positive_limit(tmp_path: Path) -> None:
    """Drive search passes caller/constructor limits above 100 directly and rejects non-positive limits."""
    tool = GoogleDriveTools(
        runtime_paths=_runtime_paths_with_google_drive_client(tmp_path),
        credentials_manager=CredentialsManager(tmp_path / "credentials"),
        creds=_valid_credentials(),
        tool_output_workspace_root=tmp_path,
        max_results=500,
    )
    service = _FakeDriveService()
    tool.service = service

    cursor = "cursor-2"
    result = json.loads(
        tool.google_drive_read(
            action="list",
            max_results=250,
            page_token=cursor,
        ),
    )
    assert result["count"] == 0
    assert service.files_resource.list_kwargs is not None
    assert service.files_resource.list_kwargs["pageSize"] == 250
    assert service.files_resource.list_kwargs["pageToken"] == "cursor-2"

    invalid = json.loads(tool.google_drive_read(action="list", max_results=0))
    assert invalid == {"error": "max_results must be greater than 0"}
