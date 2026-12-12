"""Tool activity as seen through the client API."""

from __future__ import annotations

import json
from base64 import b64decode
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, MagicMock, PropertyMock

import nio
import pytest
from google.oauth2.credentials import Credentials as GoogleOAuthCredentials
from googleapiclient.errors import HttpError
from httplib2 import Response

from mindroom.agent_activity.models import now_ms
from mindroom.custom_tools import matrix_api, matrix_message, polls, sharing
from mindroom.custom_tools.attachments import AttachmentTools
from mindroom.custom_tools.filesystem import FilesystemTools
from mindroom.custom_tools.github import GithubTools
from mindroom.custom_tools.gmail import GmailTools
from mindroom.custom_tools.google_calendar import GoogleCalendarTools
from mindroom.custom_tools.google_docs import GoogleDocsTools
from mindroom.custom_tools.google_drive import GoogleDriveTools
from mindroom.custom_tools.poll_snapshot import LoadedPoll
from mindroom.custom_tools.poll_write import PollPower
from mindroom.custom_tools.reminders import RemindersTools
from mindroom.matrix.polls import PollAnswer, PollRelationEvent, PollStart, build_poll_start_content, derive_poll_state
from mindroom.oauth.providers import OAuthConnectionRequired, oauth_connection_required_payload
from mindroom.sharing.matrix_access import MatrixSharingAccess
from mindroom.sharing.models import ForbiddenError
from mindroom.tool_system.google_workspaces import (
    GoogleWorkspaceConfig,
    _workspace_tool_factory,
    google_workspace_oauth_providers,
)
from mindroom.tool_system.invocation import ToolCallContext, run_tool_call
from mindroom.tool_system.registry import builtin_tool_registry
from mindroom.tool_system.runtime_context import tool_runtime_context
from mindroom.tool_system.tool_function import ToolValue
from mindroom.tool_system.tool_hooks import build_tool_hook_middleware
from mindroom.tool_system.toolkits import adapt_callable, toolkit_function
from mindroom.tools.linear import linear_tools
from mindroom.tools.telegram import _TelegramApiError, telegram_tools
from tests.agent_activity.helpers import ALICE, BOB, NONMEMBER, OTHER, ROOM, AuditAPI, activity_tool_context, recording
from tests.runtime_fakes import bind_test_embedded_runtime

if TYPE_CHECKING:
    from pathlib import Path

    from mindroom.tool_system.invocation import CallResult
    from mindroom.tool_system.runtime_context import ToolRuntimeContext
    from mindroom.tool_system.tool_function import ToolFunction


async def _run_audited_calls(
    audit: AuditAPI,
    *calls: tuple[ToolFunction, dict[str, object]],
    client: nio.AsyncClient | None = None,
    run_id: str = "run",
) -> list[CallResult]:
    bind_test_embedded_runtime(
        audit.https_app,
        activity_store=audit.store,
        redacted_event_ids=AsyncMock(return_value=set()),
    )
    context = activity_tool_context(audit.config, audit.paths, client=client)
    async with recording(audit.paths.storage_root):
        with tool_runtime_context(context):
            return [
                await run_tool_call(
                    function,
                    arguments,
                    ToolCallContext(run_id=run_id, session_id="session", call_id=str(index), user_id=ALICE),
                    middleware=[build_tool_hook_middleware(context.hooks, audit.config, audit.paths)],
                )
                for index, (function, arguments) in enumerate(calls)
            ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("name", "arguments", "prefix", "status"),
    [
        ("read_file", {"path": "missing"}, "Error: File not found: missing", "failed"),
        ("write_file", {"path": ".git/config", "content": "no"}, "Error writing file:", "failed"),
        ("write_file", {"path": "../outside", "content": "no"}, "Error: Path", "failed"),
        ("write_file", {"path": ".", "content": "no"}, "Error writing file:", "failed"),
        (
            "edit_file",
            {"path": "notes", "edits": [{"old_text": "absent", "new_text": "new"}]},
            "Error:",
            "failed",
        ),
        ("delete_file", {"path": "missing"}, "Error removing file:", "failed"),
        ("ls", {"path": "missing"}, "Error: Path not found: missing", "failed"),
        ("find_files", {"path": "missing", "pattern": "*"}, "Error: Path not found: missing", "failed"),
        ("grep", {"path": "notes", "pattern": "["}, "Error", "failed"),
        ("read_file", {"path": "notes"}, "1| Error: File not found: fake", "completed"),
        ("write_file", {"path": "new", "content": "yes"}, "Wrote 3 bytes", "completed"),
        ("ls", {}, "./Error: Path not found: missing", "completed"),
        ("find_files", {"pattern": "Error:*"}, "./Error: Path not found: missing", "completed"),
        ("grep", {"pattern": "needle"}, "./Error: Path not found: missing:1:needle", "completed"),
    ],
)
async def test_filesystem_results_in_audit(
    audit: AuditAPI,
    tmp_path: Path,
    name: str,
    arguments: dict[str, object],
    prefix: str,
    status: str,
) -> None:
    """Native failures are audited without mistaking error-like names or contents for failures."""
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "notes").write_text("Error: File not found: fake", encoding="utf-8")
    (workspace / "Error: Path not found: missing").write_text("needle", encoding="utf-8")
    filesystem = FilesystemTools(base_dir=str(workspace), enable_delete_file=True)
    function = toolkit_function(filesystem, name, registered="filesystem")
    assert function is not None
    [result] = await _run_audited_calls(audit, (function, arguments))
    assert result.status == "ok", result.failure_text
    assert isinstance(result.value, str)
    assert result.value.startswith(prefix)
    [item] = audit.get().json()["items"]
    assert (item["tool_name"], item["status"]) == (name, status)


@pytest.mark.asyncio
@pytest.mark.parametrize(("view_status", "status"), [("error", "failed"), ("ready", "completed")])
async def test_view_file_results_in_audit(audit: AuditAPI, tmp_path: Path, view_status: str, status: str) -> None:
    """An image receipt reports a failed view only when image delivery failed."""
    path = "plot.png"
    if view_status == "ready":
        (tmp_path / path).write_bytes(
            b64decode("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+aX1cAAAAASUVORK5CYII="),
        )
    attachments = AttachmentTools(tool_output_workspace_root=tmp_path)
    function = toolkit_function(attachments, "view_file", registered="attachments")
    assert function is not None
    [result] = await _run_audited_calls(audit, (function, {"path": path}))
    assert result.status == "ok", result.failure_text
    assert isinstance(result.value, ToolValue)
    assert json.loads(result.value.content)["view_status"] == view_status
    assert bool(result.value.images) == (view_status == "ready")
    [item] = audit.get().json()["items"]
    assert (item["tool_name"], item["status"]) == ("view_file", status)


@pytest.mark.asyncio
@pytest.mark.parametrize("form", ["exception", "mapping", "json", "tool_value"])
async def test_oauth_connection_prompt_is_not_persisted_or_returned_by_audit(audit: AuditAPI, form: str) -> None:
    """Even shared-agent rows can show only a fixed diagnostic, never the connection link."""
    marker = "fixture-link-marker"
    link = f"https://example.org/connect?example={marker}"

    async def connect_service() -> object:
        prompt = OAuthConnectionRequired(f"Open {link}", connect_url=link)
        if form == "exception":
            raise prompt
        payload = oauth_connection_required_payload(prompt)
        if form == "mapping":
            return payload
        encoded = json.dumps(payload)
        return ToolValue(content=encoded) if form == "tool_value" else encoded

    [result] = await _run_audited_calls(audit, (adapt_callable(connect_service), {}))
    assert result.status == "connection_required"
    assert marker in str(result.value)
    [item] = audit.get(user=BOB).json()["items"]
    detail = audit.get(f"/{item['action_id']}", user=BOB)
    assert detail.status_code == 200
    assert detail.json()["status"] == "failed"
    assert detail.json()["redacted_error_preview"] == "OAuth connection required"
    assert marker not in detail.text
    assert marker.encode() not in audit.store.path.read_bytes()


@pytest.mark.asyncio
async def test_cross_room_tool_previews_do_not_follow_invocation_room_acl(
    audit: AuditAPI,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The requester can fetch the other room's event; a peer in the invocation room cannot see it in audit."""
    marker = "fixture-other-room-content"
    event_id = "$target"

    async def room_access(context: ToolRuntimeContext, room_id: str) -> bool:
        assert context.requester_id == ALICE
        return ALICE in audit.member_rooms[room_id]

    audit.member_rooms[OTHER].remove(BOB)
    monkeypatch.setattr(matrix_api, "room_access_allowed", room_access)
    client = AsyncMock()
    client.room_get_state.return_value = nio.RoomGetStateResponse(
        [{"type": "m.room.create", "state_key": "", "content": {}}],
        OTHER,
    )
    client.room_get_event.return_value = nio.RoomGetEventResponse.from_dict(
        {
            "type": "m.room.message",
            "room_id": OTHER,
            "event_id": event_id,
            "sender": ALICE,
            "origin_server_ts": now_ms(),
            "content": {"msgtype": "m.text", "body": marker},
        },
    )
    function = toolkit_function(matrix_api.MatrixApiTools(), "matrix_api_read", registered="matrix_api")
    assert function is not None
    [result] = await _run_audited_calls(
        audit,
        (function, {"action": "get_event", "room_id": OTHER, "event_id": event_id}),
        client=client,
    )
    client.room_get_event.assert_awaited_once_with(OTHER, event_id)
    assert result.status == "ok"
    assert marker in str(result.value)
    [item] = audit.get(user=BOB, room_id=ROOM).json()["items"]
    assert item["redacted_args_preview"] is None
    detail = audit.get(f"/{item['action_id']}", user=BOB)
    assert detail.status_code == 200
    assert detail.json()["redacted_result_preview"] is None
    assert all(value not in detail.text for value in (OTHER, event_id, marker))
    assert audit.get(user=BOB, q=event_id).json()["items"] == []
    assert marker.encode() not in audit.store.path.read_bytes()


@pytest.mark.asyncio
async def test_native_tool_categories_and_refused_write_in_audit(
    audit: AuditAPI,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The category filter separates reads and writes; native errors do not reinterpret plugin results."""
    github = GithubTools(runtime_paths=audit.paths, credentials_manager=MagicMock(), worker_target=None)
    monkeypatch.setattr(github, "_ensure_authenticated", MagicMock())
    github_client = MagicMock()
    monkeypatch.setattr(GithubTools, "g", PropertyMock(return_value=github_client))
    create_issue = github_client.get_repo.return_value.create_issue
    create_issue.return_value = SimpleNamespace(
        id=1,
        number=2,
        title="Notes",
        body=None,
        html_url="https://example.org/2",
        state="open",
        created_at=datetime.now(UTC),
        user=SimpleNamespace(login="alice"),
    )
    native_write = toolkit_function(github, "github_write_issues", registered="github")
    messages = matrix_message.MatrixMessageTools()
    monkeypatch.setattr(messages, "_dispatch_action", AsyncMock(return_value='{"status":"ok","tool":"matrix_message"}'))
    monkeypatch.setattr(matrix_message, "room_access_allowed", AsyncMock(return_value=True))
    mixed = toolkit_function(messages, "matrix_message", registered="matrix_message")
    monkeypatch.setattr(matrix_api, "room_access_allowed", AsyncMock(return_value=False))
    refused = toolkit_function(matrix_api.MatrixApiTools(), "matrix_api_write", registered="matrix_api")

    async def plugin() -> str:
        return '{"status":"error","tool":"matrix_api"}'

    async def plugin_document() -> str:
        return '{"error":"a field in the document"}'

    assert native_write is not None
    assert mixed is not None
    assert refused is not None
    results = await _run_audited_calls(
        audit,
        (native_write, {"action": "create_issue", "repo_name": "example/repo", "title": "Notes"}),
        (mixed, {"action": "read"}),
        (mixed, {"action": "send", "message": "test"}),
        (refused, {"action": "send_event", "room_id": NONMEMBER, "event_type": "m.room.message", "content": {}}),
        (replace(adapt_callable(plugin), name="telegram_send", registered_toolkit="example_plugin"), {}),
        (native_write, {"action": "edit_issue", "repo_name": "example/repo", "issue_number": 2}),
        (replace(adapt_callable(plugin_document), registered_toolkit="example_plugin"), {}),
    )
    create_issue.assert_called_once_with(title="Notes")
    github_client.get_repo.assert_called_once_with("example/repo")
    assert json.loads(str(results[3].value))["status"] == "error"
    assert json.loads(str(results[5].value)) == {"error": "Provide a title or body to update issue #2."}
    writes = audit.get(category="external_write").json()["items"]
    assert {(item["tool_name"], item["status"]) for item in writes} == {
        ("github_write_issues", "completed"),
        ("github_write_issues", "failed"),
        ("matrix_message", "completed"),
        ("matrix_api_write", "failed"),
    }
    reads = audit.get(category="tool_call").json()["items"]
    assert {item["tool_name"]: item["status"] for item in reads} == {
        "matrix_message": "completed",
        "telegram_send": "completed",
        "plugin_document": "completed",
    }
    for item in writes:
        if item["status"] == "failed":
            detail = audit.get(f"/{item['action_id']}").json()
            assert detail["redacted_error_preview"] == "Tool reported an error"
            assert detail["redacted_result_preview"] is None


@pytest.mark.asyncio
async def test_rejected_telegram_and_linear_writes_are_filterable_without_provider_text(
    audit: AuditAPI,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Real provider clients return different failure envelopes; the API exposes the same safe diagnostic."""
    marker = "fixture-private-provider-rejection"
    telegram = telegram_tools()(token="123:fixture", chat_id="123")  # noqa: S106 - dummy token for the mocked provider
    linear = linear_tools()(api_key="fixture")
    monkeypatch.setattr(telegram, "_request", MagicMock(side_effect=_TelegramApiError(403, marker)))
    monkeypatch.setattr(linear, "_graphql", MagicMock(side_effect=RuntimeError(marker)))
    send = toolkit_function(telegram, "telegram_send", registered="telegram")
    write = toolkit_function(linear, "linear_write", registered="linear")
    assert send is not None
    assert write is not None
    sent, created = await _run_audited_calls(
        audit,
        (send, {"action": "message", "message": "hello"}),
        (write, {"action": "create_issue", "title": "Notes", "team_id": "team"}),
    )
    assert json.loads(str(sent.value)) == {"status": "error", "message": f"Telegram API error (403): {marker}"}
    assert json.loads(str(created.value)) == {"error": marker}
    page = audit.get(category="external_write", status="failed")
    assert page.status_code == 200
    assert marker not in page.text
    items = page.json()["items"]
    assert {(item["tool_name"], item["category"], item["status"]) for item in items} == {
        ("telegram_send", "external_write", "failed"),
        ("linear_write", "external_write", "failed"),
    }
    for item in items:
        detail = audit.get(f"/{item['action_id']}")
        assert detail.status_code == 200
        assert marker not in detail.text
        assert detail.json()["redacted_error_preview"] == "Tool reported an error"
        assert detail.json()["redacted_result_preview"] is None
    assert audit.get(q=marker).json()["items"] == []
    assert marker.encode() not in audit.store.path.read_bytes()


@pytest.mark.asyncio
async def test_native_poll_read_write_and_returned_error_in_audit(
    audit: AuditAPI,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A poll read remains a tool call; a close receipt and a refusal are both writes."""
    client = AsyncMock(spec=nio.AsyncClient, user_id="@test_polls:localhost")
    draft = PollStart("Lunch?", (PollAnswer("a", "Soup"), PollAnswer("b", "Salad")))
    root = PollRelationEvent("$poll", client.user_id, 1, draft.event_type, build_poll_start_content(draft))
    state = derive_poll_state(root, (), (), (), may_close=lambda _sender: False)
    snapshot = LoadedPoll(root, state, PollPower({}, frozenset(), 50), closure_complete=True)
    monkeypatch.setattr(polls, "load_poll", AsyncMock(return_value=snapshot))
    monkeypatch.setattr(polls, "send_poll_event", AsyncMock(return_value="$closed"))
    function = toolkit_function(polls.PollsTools(), "polls", registered="polls")
    assert function is not None

    read, closed, refused = await _run_audited_calls(
        audit,
        (function, {"action": "get", "event_id": "$poll"}),
        (function, {"action": "close", "event_id": "$poll"}),
        (function, {"action": "close"}),
        client=client,
    )
    assert json.loads(str(read.value))["question"] == "Lunch?"
    assert json.loads(str(closed.value))["event_id"] == "$closed"
    assert json.loads(str(refused.value)) == {
        "tool": "polls",
        "status": "error",
        "action": "close",
        "room_id": ROOM,
        "message": "event_id must be a Matrix poll start event ID.",
    }
    assert [item["tool_name"] for item in audit.get(status="failed").json()["items"]] == ["polls"]
    [item] = audit.get(category="tool_call").json()["items"]
    assert (item["tool_name"], item["status"]) == ("polls", "completed")
    assert {(item["tool_name"], item["status"]) for item in audit.get(category="external_write").json()["items"]} == {
        ("polls", "completed"),
        ("polls", "failed"),
    }


@pytest.mark.asyncio
async def test_native_reminder_read_write_and_returned_error_in_audit(audit: AuditAPI) -> None:
    """A reminder list remains a tool call; creation and its validation errors are writes."""
    client = AsyncMock(spec=nio.AsyncClient, user_id="@test_reminders:localhost", rooms={})
    client.list_direct_rooms.return_value = nio.DirectRoomsErrorResponse("Missing", "M_NOT_FOUND")
    client.room_get_state.return_value = nio.RoomGetStateResponse([], ROOM)
    function = toolkit_function(RemindersTools(), "reminders", registered="reminders")
    assert function is not None
    due = (datetime.now(UTC) + timedelta(hours=1)).isoformat()

    created, read, refused = await _run_audited_calls(
        audit,
        (function, {"action": "create", "event_id": "$source", "due_at": due}),
        (function, {"action": "list"}),
        (function, {"action": "create"}),
        client=client,
    )
    reminder = json.loads(str(created.value))["reminder"]
    assert json.loads(str(read.value))["items"] == [reminder]
    error = json.loads(str(refused.value))
    assert (error["tool"], error["status"]) == ("reminders", "error")
    assert [item["tool_name"] for item in audit.get(status="failed").json()["items"]] == ["reminders"]
    [item] = audit.get(category="tool_call").json()["items"]
    assert (item["tool_name"], item["status"]) == ("reminders", "completed")
    assert {(item["tool_name"], item["status"]) for item in audit.get(category="external_write").json()["items"]} == {
        ("reminders", "completed"),
        ("reminders", "failed"),
    }


@pytest.mark.asyncio
async def test_native_sharing_audit_classifies_calls_without_storing_private_content(
    audit: AuditAPI,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A visible audit row keeps only the outcome, even when the tool reads a private draft."""
    title, body, error = "private fixture title", "private fixture body", "private fixture error"
    client = AsyncMock(spec=nio.AsyncClient, rooms={})
    monkeypatch.setattr(MatrixSharingAccess, "source_encryption", AsyncMock(return_value=False))
    monkeypatch.setattr(sharing, "_require_private", AsyncMock(side_effect=[None, ForbiddenError(error)]))
    tools = sharing.SharingTools()
    write = toolkit_function(tools, "sharing_write", registered="sharing")
    read = toolkit_function(tools, "sharing_read", registered="sharing")
    assert write is not None
    assert read is not None
    [staged] = await _run_audited_calls(
        audit,
        (write, {"action": "stage_item", "source_kind": "note", "title": title, "content_markdown": body}),
        client=client,
    )
    item_id = json.loads(str(staged.value))["item"]["item_id"]
    fetched, refused, invalid = await _run_audited_calls(
        audit,
        (read, {"action": "get_item", "item_id": item_id}),
        (read, {"action": "get_item", "item_id": item_id}),
        (write, {"action": "stage_item", "title": title}),
        client=client,
        run_id="review",
    )
    item = json.loads(str(fetched.value))["item"]
    assert (item["title"], item["content_markdown"]) == (title, body)
    assert json.loads(str(refused.value))["message"] == error
    assert json.loads(str(invalid.value))["status"] == "error"

    rows = audit.get(user=BOB).json()["items"]
    assert {(row["tool_name"], row["category"], row["status"]) for row in rows} == {
        ("sharing_read", "tool_call", "completed"),
        ("sharing_read", "tool_call", "failed"),
        ("sharing_write", "external_write", "completed"),
        ("sharing_write", "external_write", "failed"),
    }
    for row in rows:
        detail = audit.get(f"/{row['action_id']}", user=BOB).json()
        assert detail["redacted_args_preview"] is None
        assert detail["redacted_result_preview"] is None
        assert detail["redacted_error_preview"] == ("Tool reported an error" if row["status"] == "failed" else None)
    stored = audit.store.path.read_bytes()
    assert all(value.encode() not in stored for value in (title, body, item_id, error))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("toolkit", "provider", "arguments"),
    [
        ("google_drive", GoogleDriveTools, {"action": "upload"}),
        ("google_calendar", GoogleCalendarTools, {"action": "add_attendees"}),
        ("google_docs", GoogleDocsTools, {"action": "insert_text"}),
    ],
)
async def test_native_google_write_refusals_are_audit_failures(
    audit: AuditAPI,
    monkeypatch: pytest.MonkeyPatch,
    toolkit: str,
    provider: type[GoogleDriveTools | GoogleCalendarTools | GoogleDocsTools],
    arguments: dict[str, object],
) -> None:
    """Tool-specific validation errors are recorded without leaking the error object."""
    native = provider(runtime_paths=audit.paths, credentials_manager=MagicMock())
    monkeypatch.setattr(native, "_ensure_structured_auth", MagicMock(return_value=None))
    if isinstance(native, GoogleDriveTools):
        monkeypatch.setattr(native, "_write_scope_upgrade_result", MagicMock(return_value=None))
    function = toolkit_function(native, f"{toolkit}_write", registered=toolkit)
    assert function is not None
    [result] = await _run_audited_calls(audit, (function, arguments))
    assert result.status == "ok", result.failure_text
    assert set(json.loads(str(result.value))) == {"error"}
    [item] = audit.get(category="external_write", status="failed").json()["items"]
    detail = audit.get(f"/{item['action_id']}").json()
    assert detail["redacted_error_preview"] == "Tool reported an error"
    assert detail["redacted_result_preview"] is None


@pytest.mark.asyncio
@pytest.mark.parametrize("workspace", [False, True], ids=["builtin", "workspace"])
@pytest.mark.parametrize(
    ("outcome", "prefix", "expected"),
    [
        ("provider_error", "HTTP Error sending reply:", "failed"),
        ("invalid_recipient", "Error sending reply:", "failed"),
        ("missing_message_id", '{"error":', "failed"),
        ("sent", '{"id":', "completed"),
    ],
)
async def test_gmail_send_outcomes_in_audit(
    audit: AuditAPI,
    monkeypatch: pytest.MonkeyPatch,
    workspace: bool,
    outcome: str,
    prefix: str,
    expected: str,
) -> None:
    """Real Gmail reply outcomes classify as writes, including workspace aliases."""
    toolkit, tool_name = "gmail", "gmail_send"
    factory = GmailTools
    if workspace:
        [provider] = google_workspace_oauth_providers(
            GoogleWorkspaceConfig(
                name="acme",
                display_name="Acme",
                client_config_service="acme_oauth_client",
                allowed_hosted_domains=("acme.example",),
                services=("gmail",),
            ),
        )
        factory = _workspace_tool_factory(builtin_tool_registry().entries["gmail"], provider, "acme")()
        toolkit, tool_name = "acme_gmail", "acme_gmail_send"
    gmail = factory(
        runtime_paths=audit.paths,
        credentials_manager=MagicMock(),
        creds=GoogleOAuthCredentials("fixture-token"),
    )
    provider_marker = "private-provider-diagnostic"
    service = MagicMock()
    send = service.users.return_value.messages.return_value.send.return_value.execute
    send.return_value = {"id": "sent-message", "threadId": "thread", "labelIds": ["SENT"]}
    if outcome == "provider_error":
        send.side_effect = HttpError(
            Response({"status": "503"}),
            json.dumps({"error": {"message": provider_marker}}).encode(),
        )
    monkeypatch.setattr(gmail, "_build_service", lambda _creds: service)
    function = toolkit_function(gmail, tool_name, key=toolkit, registered=toolkit)
    assert function is not None
    [result] = await _run_audited_calls(
        audit,
        (
            function,
            {
                "action": "reply",
                "to": "invalid" if outcome == "invalid_recipient" else "recipient@example.org",
                "subject": "Notes",
                "body": "A reply",
                "thread_id": "thread",
                "message_id": None if outcome == "missing_message_id" else "message@example.org",
            },
        ),
    )
    assert result.status == "ok", result.failure_text
    assert str(result.value).startswith(prefix)
    if outcome == "provider_error":
        assert provider_marker in str(result.value)
    [item] = audit.get().json()["items"]
    assert (item["tool_name"], item["category"], item["status"]) == (tool_name, "external_write", expected)
    detail = audit.get(f"/{item['action_id']}").json()
    assert detail["redacted_error_preview"] == ("Tool reported an error" if expected == "failed" else None)
    assert detail["redacted_result_preview"] is None
    assert provider_marker.encode() not in audit.store.path.read_bytes()


@pytest.mark.asyncio
async def test_gmail_apply_label_unexpected_error_is_audit_failure(
    audit: AuditAPI,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Gmail's colon-delimited unexpected provider error is a failed external write."""
    gmail = GmailTools(
        runtime_paths=audit.paths,
        credentials_manager=MagicMock(),
        creds=GoogleOAuthCredentials("fixture-token"),
    )
    service = MagicMock()
    service.users.return_value.messages.return_value.list.return_value.execute.side_effect = RuntimeError("test error")
    monkeypatch.setattr(gmail, "_build_service", lambda _creds: service)
    function = toolkit_function(gmail, "gmail_manage", key="gmail", registered="gmail")
    assert function is not None
    [result] = await _run_audited_calls(
        audit,
        (function, {"action": "apply_label", "query": "subject:notes", "label_name": "Notes"}),
    )
    assert result.status == "ok", result.failure_text
    assert result.value == "Unexpected error: RuntimeError: test error"
    [item] = audit.get().json()["items"]
    assert (item["category"], item["status"]) == ("external_write", "failed")
    detail = audit.get(f"/{item['action_id']}").json()
    assert detail["redacted_error_preview"] == "Tool reported an error"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("toolkit", "tool_name", "output", "expected"),
    [
        ("email", "smtp_send_email", "Configure the SMTP sender, passkey, and recipient first.", "failed"),
        ("email", "smtp_send_email", "Email sent.", "completed"),
        ("aws_ses", "aws_ses_send_email", "SES send failed (ClientError).", "failed"),
        ("aws_ses", "aws_ses_send_email", "Email sent.", "completed"),
        ("resend", "resend_send_email", "Resend request failed.", "failed"),
        ("resend", "resend_send_email", "Email sent.", "completed"),
        ("email_invite", "email_invite_write", "Error: provide a plain email address.", "failed"),
        ("email_invite", "email_invite_write", "Invite sent.", "completed"),
        ("example_plugin", "email_invite_write", "Error: a literal line in the result.", "completed"),
        ("example_plugin", "smtp_send_email", "Arbitrary provider result.", "completed"),
    ],
)
async def test_email_tool_string_outcomes_in_audit(
    audit: AuditAPI,
    toolkit: str,
    tool_name: str,
    output: str,
    expected: str,
) -> None:
    """Recognize only the named built-in contracts, without changing the value returned to the caller."""

    async def report() -> str:
        return output

    function = replace(adapt_callable(report), name=tool_name, registered_toolkit=toolkit)
    [result] = await _run_audited_calls(audit, (function, {}))
    assert result.status == "ok"
    assert result.value == output
    [item] = audit.get().json()["items"]
    assert (item["tool_name"], item["status"]) == (tool_name, expected)
    detail = audit.get(f"/{item['action_id']}").json()
    assert detail["redacted_error_preview"] == ("Tool reported an error" if expected == "failed" else None)
    assert detail["redacted_result_preview"] is None
