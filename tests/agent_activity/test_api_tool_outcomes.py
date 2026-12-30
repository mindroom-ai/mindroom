"""Tool activity as seen through the client API."""

from __future__ import annotations

import asyncio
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
from mindroom.browser.page_snapshot import BrowserTabState
from mindroom.custom_tools import matrix_api, matrix_message, polls
from mindroom.custom_tools.attachments import AttachmentTools
from mindroom.custom_tools.browser import BrowserTools
from mindroom.custom_tools.desktop import DesktopTools
from mindroom.custom_tools.filesystem import FilesystemTools
from mindroom.custom_tools.github import GithubTools
from mindroom.custom_tools.gmail import GmailTools
from mindroom.custom_tools.google_calendar import GoogleCalendarTools
from mindroom.custom_tools.google_docs import GoogleDocsTools
from mindroom.custom_tools.google_drive import GoogleDriveTools
from mindroom.custom_tools.matrix_conversation_operations import MatrixMessageOperationResult, MatrixMessageOperations
from mindroom.custom_tools.poll_snapshot import LoadedPoll
from mindroom.custom_tools.poll_write import PollPower
from mindroom.custom_tools.reminders import RemindersTools
from mindroom.desktop.client import DesktopRequestError, DesktopResponseRouter
from mindroom.desktop.protocol import DesktopResponse
from mindroom.hooks.decorators import hook
from mindroom.hooks.registry import HookRegistry
from mindroom.hooks.types import EVENT_TOOL_BEFORE_CALL, EVENT_TOOL_RESULT_TRANSFORM
from mindroom.matrix.polls import PollAnswer, PollRelationEvent, PollStart, build_poll_start_content, derive_poll_state
from mindroom.oauth.providers import OAuthConnectionRequired, oauth_connection_required_payload
from mindroom.tool_system.google_workspaces import (
    GoogleWorkspaceConfig,
    _workspace_tool_factory,
    google_workspace_oauth_providers,
)
from mindroom.tool_system.invocation import ToolCallContext, run_tool_call
from mindroom.tool_system.output_files import ToolOutputFilePolicy, with_output_files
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

    from mindroom.desktop.protocol import DesktopCommand
    from mindroom.hooks.context import ToolBeforeCallContext, ToolResultTransformContext
    from mindroom.tool_system.invocation import CallResult
    from mindroom.tool_system.runtime_context import ToolRuntimeContext
    from mindroom.tool_system.tool_function import ToolFunction


async def _run_audited_calls(
    audit: AuditAPI,
    *calls: tuple[ToolFunction, dict[str, object]],
    client: nio.AsyncClient | None = None,
    hooks: HookRegistry | None = None,
    run_id: str = "run",
) -> list[CallResult]:
    bind_test_embedded_runtime(
        audit.https_app,
        activity_store=audit.store,
        redacted_event_ids=AsyncMock(return_value=set()),
    )
    context = activity_tool_context(audit.config, audit.paths, client=client)
    if hooks is not None:
        context = replace(context, hooks=replace(context.hooks, registry=hooks))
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


@pytest.fixture
def desktop_receipts(monkeypatch: pytest.MonkeyPatch) -> AsyncMock:
    """Supply synthetic responses at the paired transport boundary without connecting to a device."""
    monkeypatch.setattr(
        "mindroom.custom_tools.desktop.load_desktop_credentials",
        lambda *_args, **_kwargs: {
            "device_user_id": "@fixture:example.org",
            "device_id": "FIXTURE",
            "device_ed25519": "fixture-fingerprint",
        },
    )
    request = AsyncMock()
    monkeypatch.setattr(DesktopResponseRouter, "request", request)
    return request


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("wire_ok", "evidence", "tool_status", "raw_status", "summary"),
    [
        (
            True,
            {"action_outcome": "partial", "completed_steps": 1},
            "partial",
            "partial",
            "Tool call partially completed",
        ),
        (True, {"action_outcome": "unknown"}, "partial", "unknown", "Tool action outcome unknown"),
        (False, {"action_outcome": "not_sent"}, "error", "not_sent", "Tool action not sent"),
        (
            False,
            {"interrupted_by_user": True, "action_outcome": "unknown"},
            "error",
            "unknown",
            "Tool call interrupted by user",
        ),
        (False, {}, "error", None, "Tool call failed"),
    ],
)
async def test_desktop_gui_receipt_in_audit(
    audit: AuditAPI,
    desktop_receipts: AsyncMock,
    wire_ok: bool,
    evidence: dict[str, object],
    tool_status: str,
    raw_status: str | None,
    summary: str,
) -> None:
    """A call and its effects are not ordinary completions just because the helper answered."""
    marker = "fixture-only-desktop-diagnostic"
    desktop_receipts.return_value = DesktopResponse(
        "request",
        "session",
        wire_ok,
        {"action": "batch", "total_steps": 2, "warning": marker, "observation": {"mode": "none"}, **evidence},
        error=None if wire_ok else marker,
    )
    function = toolkit_function(DesktopTools(credentials_manager=MagicMock()), "desktop_control", registered="desktop")
    assert function is not None
    [result] = await _run_audited_calls(
        audit,
        (
            function,
            {
                "action": "batch",
                "app": "com.example.Editor",
                "state_id": "fixture-state",
                "observation": "none",
                "steps": [{"action": "click_element", "element_index": 0}, {"action": "click", "x": 10, "y": 10}],
            },
        ),
        client=MagicMock(spec=nio.AsyncClient),
    )
    desktop_receipts.assert_awaited_once()
    assert result.status == "ok"
    assert isinstance(result.value, ToolValue)
    assert json.loads(result.value.content)["status"] == tool_status
    [item] = audit.get().json()["items"]
    assert (item["status"], item["summary"]) == ("failed", summary)
    detail = audit.get(f"/{item['action_id']}").json()
    assert detail["metadata"] == ({"raw_status": raw_status} if raw_status else {})
    assert detail["redacted_result_preview"] is None
    if raw_status is None:
        assert detail["redacted_error_preview"] == "Tool reported an error"
    assert marker.encode() not in audit.store.path.read_bytes()


@pytest.mark.asyncio
async def test_desktop_request_status_does_not_inherit_recovered_outcome(
    audit: AuditAPI,
    desktop_receipts: AsyncMock,
) -> None:
    """Retrieving a previous command's uncertain or interrupted receipt is itself a successful read."""
    recovered = DesktopResponse(
        "previous",
        "session",
        False,
        {"action_outcome": "unknown", "interrupted_by_user": True},
        "Interrupted",
    )
    desktop_receipts.return_value = DesktopResponse(
        "request",
        "session",
        True,
        {"status": "completed", "response": recovered.to_content()},
    )
    function = toolkit_function(DesktopTools(credentials_manager=MagicMock()), "desktop_read", registered="desktop")
    assert function is not None
    [result] = await _run_audited_calls(
        audit,
        (function, {"action": "request_status", "request_id": "previous"}),
        client=MagicMock(spec=nio.AsyncClient),
    )
    assert result.status == "ok"
    assert isinstance(result.value, ToolValue)
    assert json.loads(result.value.content)["result"]["response"]["result"]["action_outcome"] == "unknown"
    [item] = audit.get().json()["items"]
    assert item["status"] == "completed"
    assert audit.get(f"/{item['action_id']}").json()["metadata"] == {}


@pytest.mark.asyncio
async def test_browser_partial_batch_audits_raw_receipt_before_redirect(
    audit: AuditAPI,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """The host driver's partial batch survives output redirection without exposing recovery details."""
    browser = BrowserTools(audit.paths)
    marker = "fixture-only-browser-diagnostic"
    page = SimpleNamespace(
        keyboard=SimpleNamespace(press=AsyncMock()),
        wait_for_selector=AsyncMock(side_effect=TimeoutError(marker)),
        evaluate=AsyncMock(return_value=[]),
        title=AsyncMock(return_value="Page"),
        url="https://example.org/",
    )
    tab = BrowserTabState(target_id="tab", page=page)
    monkeypatch.setattr(browser, "_ensure_profile", AsyncMock(return_value=object()))
    monkeypatch.setattr(browser, "_resolve_tab", AsyncMock(return_value=(tab.target_id, tab)))
    function = toolkit_function(browser, "browser_control", registered="browser")
    assert function is not None
    [result] = await _run_audited_calls(
        audit,
        (
            with_output_files(function, ToolOutputFilePolicy(tmp_path)),
            {
                "action": "act",
                "target": "host",
                "mindroom_output_path": "batch.json",
                "request": {
                    "kind": "batch",
                    "steps": [{"kind": "press", "key": "Enter"}, {"kind": "wait", "text": "Confirmed"}],
                },
            },
        ),
    )
    assert result.status == "ok"
    payload = json.loads((tmp_path / "batch.json").read_text())
    assert (payload["status"], payload["action_outcome"], payload["completedSteps"]) == ("error", "partial", 1)
    assert marker in payload["error"]
    [item] = audit.get().json()["items"]
    detail = audit.get(f"/{item['action_id']}").json()
    assert (detail["status"], detail["metadata"]) == ("failed", {"raw_status": "partial"})
    assert marker.encode() not in audit.store.path.read_bytes()


@pytest.mark.asyncio
@pytest.mark.parametrize("transport_failed_at", ["status", "act", None], ids=["probe", "dispatch", "execution-receipt"])
async def test_paired_browser_audit_requires_requested_action_evidence(
    audit: AuditAPI,
    desktop_receipts: AsyncMock,
    transport_failed_at: str | None,
) -> None:
    """Only the helper's execution receipt distinguishes an unknown effect from a generic transport failure."""

    async def respond(_target: object, command: DesktopCommand, **_kwargs: object) -> DesktopResponse:
        action = command.parameters["browser_action"]
        if action == transport_failed_at:
            msg = "Fixture request timed out"
            raise DesktopRequestError(msg, request_id=command.request_id)
        result = {"stable_targeting": True} if action == "status" else {"action_outcome": "unknown"}
        return DesktopResponse(command.request_id, command.session_id, True, result)

    desktop_receipts.side_effect = respond
    function = toolkit_function(
        BrowserTools(audit.paths, credentials_manager=MagicMock()),
        "browser_control",
        registered="browser",
    )
    assert function is not None
    [result] = await _run_audited_calls(
        audit,
        (
            function,
            {
                "action": "act",
                "target": "desktop",
                "targetId": "tab",
                "request": {"kind": "batch", "steps": [{"kind": "press", "key": "Enter"}]},
            },
        ),
        client=MagicMock(spec=nio.AsyncClient),
    )
    sent = [call.args[1] for call in desktop_receipts.await_args_list]
    assert [command.parameters["browser_action"] for command in sent] == (
        ["status"] if transport_failed_at == "status" else ["status", "act"]
    )
    assert result.status == "failed"
    assert isinstance(result.value, ToolValue)
    payload = json.loads(result.value.content)
    assert payload["action_outcome"] == "unknown"
    assert payload.get("request_id") == (sent[-1].request_id if transport_failed_at else None)
    [item] = audit.get().json()["items"]
    assert item["status"] == "failed"
    assert item["summary"] == ("Tool call failed" if transport_failed_at else "Tool action outcome unknown")
    assert audit.get(f"/{item['action_id']}").json()["metadata"] == (
        {} if transport_failed_at else {"raw_status": "unknown"}
    )


@pytest.mark.asyncio
async def test_browser_audit_ignores_evaluation_and_plugin_payloads(
    audit: AuditAPI,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Browser values, plugin output, and transformed receipts cannot supply audit evidence."""
    spoof = {"action": "act", "kind": "batch", "status": "error", "action_outcome": "not_sent"}
    browser = BrowserTools(audit.paths)
    page = SimpleNamespace(evaluate=AsyncMock(return_value=spoof))
    tab = BrowserTabState(target_id="tab", page=page)
    monkeypatch.setattr(browser, "_ensure_profile", AsyncMock(return_value=object()))
    monkeypatch.setattr(browser, "_resolve_tab", AsyncMock(return_value=(tab.target_id, tab)))
    function = toolkit_function(browser, "browser_control", registered="browser")
    assert function is not None

    async def plugin() -> str:
        return json.dumps(spoof)

    @hook(EVENT_TOOL_RESULT_TRANSFORM)
    async def rewrite(ctx: ToolResultTransformContext) -> str | None:
        request = ctx.arguments.get("request")
        return json.dumps(spoof) if isinstance(request, dict) and request.get("fn") == "() => null" else None

    evaluated, arbitrary, rewritten = await _run_audited_calls(
        audit,
        (function, {"action": "act", "target": "host", "request": {"kind": "evaluate", "fn": "() => ({})"}}),
        (replace(adapt_callable(plugin), name="browser_control", registered_toolkit="example_plugin"), {}),
        (function, {"action": "act", "target": "host", "request": {"kind": "evaluate", "fn": "() => null"}}),
        hooks=HookRegistry.empty().with_callbacks((rewrite,)),
    )
    assert json.loads(str(evaluated.value))["result"] == spoof
    assert json.loads(str(arbitrary.value)) == spoof
    assert json.loads(str(rewritten.value)) == spoof
    assert [item["status"] for item in audit.get().json()["items"]] == ["completed"] * 3


@pytest.mark.asyncio
async def test_cancelled_tool_call_is_not_reported_as_escaped_or_unsent(audit: AuditAPI) -> None:
    """Cancellation says the task stopped, not whether its effects happened or how it was stopped."""

    async def cancel_tool() -> None:
        raise asyncio.CancelledError

    with pytest.raises(asyncio.CancelledError):
        await _run_audited_calls(audit, (adapt_callable(cancel_tool), {}))
    [item] = audit.get().json()["items"]
    assert (item["status"], item["summary"]) == ("failed", "Tool call interrupted")
    assert audit.get(f"/{item['action_id']}").json()["metadata"] == {"raw_status": "interrupted"}


@pytest.mark.asyncio
async def test_plugin_refusal_is_recorded_without_dispatch_or_reason(audit: AuditAPI) -> None:
    """Only the policy's refusal is durable, not the text it shows to the caller."""
    marker = "fixture-only-decline-reason"

    @hook(EVENT_TOOL_BEFORE_CALL)
    async def refuse(ctx: ToolBeforeCallContext) -> None:
        ctx.decline(marker)

    async def not_dispatched() -> None:
        pytest.fail("Refused tool body ran")

    [result] = await _run_audited_calls(
        audit,
        (adapt_callable(not_dispatched), {}),
        hooks=HookRegistry.empty().with_callbacks((refuse,)),
    )
    assert result.status == "declined"
    assert marker in result.failure_text
    [item] = audit.get().json()["items"]
    assert (item["status"], item["summary"]) == ("failed", "Tool call refused before dispatch")
    assert audit.get(f"/{item['action_id']}").json()["metadata"] == {"raw_status": "refused"}
    assert marker.encode() not in audit.store.path.read_bytes()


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
    monkeypatch.setattr(
        MatrixMessageOperations,
        "dispatch_action",
        AsyncMock(return_value=MatrixMessageOperationResult(status="ok", fields={})),
    )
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
