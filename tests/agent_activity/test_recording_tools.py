"""Audit tool invocations and writes at their actual execution boundaries."""

from __future__ import annotations

import asyncio
import json
import smtplib
from dataclasses import replace
from types import SimpleNamespace
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, MagicMock

import pytest
from google.oauth2.credentials import Credentials as GoogleOAuthCredentials

from mindroom.approval.tool_approval import BackgroundScriptToolOrigin, ToolApprovalDecision
from mindroom.config.generated_agents import GeneratedAgentInfo
from mindroom.custom_tools import matrix_user_writes
from mindroom.custom_tools.desktop import DesktopTools
from mindroom.custom_tools.e2b import MindRoomE2BTools
from mindroom.custom_tools.google_sheets import GoogleSheetsTools
from mindroom.custom_tools.matrix_user_authority import MatrixUserActor
from mindroom.entity_resolution import persist_offline_entity_accounts
from mindroom.matrix.client_delivery import DeliveredMatrixEvent
from mindroom.message_target import MessageTarget
from mindroom.tool_system import tool_hooks
from mindroom.tool_system.atlassian_connections import AtlassianConnectionConfig, register_atlassian_connection_tools
from mindroom.tool_system.google_workspaces import (
    GoogleWorkspaceConfig,
    _workspace_tool_factory,
    google_workspace_oauth_providers,
)
from mindroom.tool_system.invocation import ToolCallContext, run_tool_call
from mindroom.tool_system.metadata import get_tool_by_name
from mindroom.tool_system.output_files import ToolOutputFilePolicy, with_output_files
from mindroom.tool_system.registry import builtin_tool_registry, compose_tool_registry, plugin_module_registrations
from mindroom.tool_system.runtime_context import tool_runtime_context
from mindroom.tool_system.tool_hooks import build_tool_hook_middleware
from mindroom.tool_system.toolkits import adapt_callable, toolkit_function
from mindroom.tools import email
from mindroom.tools.daytona import _DaytonaTools
from tests.agent_activity.helpers import ALICE, ROOM, activity_config, activity_tool_context, recording
from tests.runtime_fixture_helpers import test_runtime_paths as runtime_paths_for

if TYPE_CHECKING:
    from pathlib import Path


@pytest.mark.asyncio
@pytest.mark.parametrize("auto_save", [False, True], ids=["inline", "auto-save"])
async def test_sandbox_audit_distinguishes_error_text_from_identical_file_content(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    auto_save: bool,
) -> None:
    """Only the native failure is audited as failed even if a sandbox file has exactly the same JSON."""
    paths, config = runtime_paths_for(tmp_path), activity_config()
    context = activity_tool_context(config, paths)
    daytona = _DaytonaTools(api_key="fixture")
    sandbox = MagicMock()
    diagnostic = "sandbox-private-fixture"
    content = json.dumps({"status": "error", "message": f"Error reading file: {diagnostic}"})
    sandbox.process.exec.side_effect = [
        MagicMock(exit_code=0, result=content),
        MagicMock(exit_code=1, result=diagnostic),
    ]
    monkeypatch.setattr(daytona, "_get_or_create_sandbox", lambda: sandbox)
    function = toolkit_function(daytona, "daytona_inspect", registered="daytona")
    assert function is not None
    if auto_save:
        function = with_output_files(function, ToolOutputFilePolicy(tmp_path, auto_save_threshold_bytes=1))
    async with recording(paths.storage_root) as recorder:
        with tool_runtime_context(context):
            for index in range(2):
                result = await run_tool_call(
                    function,
                    {"action": "read_file", "path": "result.json"},
                    ToolCallContext(run_id="run", session_id="session", call_id=str(index), user_id=ALICE),
                    middleware=[build_tool_hook_middleware(context.hooks, config, paths)],
                )
                assert result.status == "ok"
                if auto_save:
                    receipt = result.value["mindroom_tool_output"]
                    assert receipt["auto_saved"]
                    assert (tmp_path / receipt["path"]).read_text() == content
                else:
                    assert result.value == content
    rows = await recorder.store.read("1", (), 3)
    assert sorted((row.detail.status, row.detail.redacted_error_preview) for row in rows) == [
        ("completed", None),
        ("failed", "Tool reported an error"),
    ]
    assert diagnostic.encode() not in recorder.store.path.read_bytes()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("arguments", "expected"),
    [
        ({"action": "download_chart"}, "failed"),
        ({"action": "download_png", "local_path": "chart.png"}, "failed"),
        ({"action": "download_png"}, "completed"),
    ],
    ids=["missing-chart", "png-save-failed", "artifact-only"],
)
async def test_e2b_audit_records_artifact_failures(
    tmp_path: Path,
    arguments: dict[str, str],
    expected: str,
) -> None:
    """Artifact presentation stays unchanged, including media on a partial PNG save failure."""
    paths, config = runtime_paths_for(tmp_path), activity_config()
    context = activity_tool_context(config, paths)
    toolkit = MindRoomE2BTools(api_key="fixture")
    toolkit.last_execution = SimpleNamespace(results=[SimpleNamespace(png="aW1hZ2U=", chart=None)])
    function = toolkit_function(toolkit, "e2b_files", registered="e2b")
    assert function is not None
    async with recording(paths.storage_root) as recorder:
        with tool_runtime_context(context):
            result = await run_tool_call(
                function,
                arguments,
                ToolCallContext(run_id="run", session_id="session", call_id="artifact", user_id=ALICE),
                middleware=[build_tool_hook_middleware(context.hooks, config, paths)],
            )
    assert result.status == "ok"
    assert bool(result.value.images) == (arguments["action"] == "download_png")
    [row] = await recorder.store.read("1", (), 2)
    assert row.detail.status == expected
    assert row.detail.redacted_error_preview == ("Tool reported an error" if expected == "failed" else None)


@pytest.mark.asyncio
@pytest.mark.parametrize("redirect", [False, True], ids=["inline", "redirected"])
@pytest.mark.parametrize(
    ("arguments", "status"),
    [
        ({"action": "list_computers", "computer": "fixture"}, "error"),
        ({"action": "status"}, "setup_required"),
        ({"action": "list_computers"}, "ok"),
    ],
)
async def test_desktop_activity(tmp_path: Path, arguments: dict[str, str], status: str, *, redirect: bool) -> None:
    """The real desktop result distinguishes rejections from successful reads without storing its message."""
    paths, config = runtime_paths_for(tmp_path), activity_config()
    context = activity_tool_context(config, paths)
    function = toolkit_function(DesktopTools(), "desktop_read", registered="desktop")
    assert function is not None
    if redirect:
        function = with_output_files(function, ToolOutputFilePolicy(tmp_path))
        arguments = {**arguments, "mindroom_output_path": "desktop.txt"}
    async with recording(paths.storage_root) as recorder:
        with tool_runtime_context(context):
            result = await run_tool_call(
                function,
                arguments,
                ToolCallContext(run_id="run", session_id="session", call_id="desktop", user_id=ALICE),
                middleware=[build_tool_hook_middleware(context.hooks, config, paths)],
            )
    assert result.status == "ok"
    payload = json.loads((tmp_path / "desktop.txt").read_text() if redirect else result.value.content)
    [row] = await recorder.store.read("1", (), 2)
    assert payload["status"] == status
    assert row.detail.status == ("completed" if status == "ok" else "failed")
    if status != "ok":
        assert row.detail.redacted_error_preview == "Tool reported an error"
        assert payload["message"].encode() not in recorder.store.path.read_bytes()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("path", "limit", "send_fails", "delivered", "diagnostic"),
    [
        ("result.txt", 100, True, "saved_to_file", "Tool reported an error"),
        ("result.txt", 100, False, "saved_to_file", None),
        ("../outside.txt", 100, False, "error", "Tool output file error"),
        ("result.txt", 1, False, "error", "Tool output file error"),
    ],
    ids=["native-failure", "success", "invalid-path", "write-refused"],
)
async def test_smtp_activity_with_output_files(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    path: str,
    limit: int,
    *,
    send_fails: bool,
    delivered: str,
    diagnostic: str | None,
) -> None:
    """Redirected SMTP calls keep the send outcome and report independent output-file refusals."""
    paths, config = runtime_paths_for(tmp_path), activity_config()
    context = activity_tool_context(config, paths)
    smtp = MagicMock(side_effect=OSError("private SMTP failure") if send_fails else None)
    monkeypatch.setattr(smtplib, "SMTP_SSL", smtp)
    function = toolkit_function(
        email._EmailTools("recipient@example.org", "Fixture", "sender@example.org", "fixture"),
        "smtp_send_email",
        registered="email",
    )
    assert function is not None
    function = with_output_files(function, ToolOutputFilePolicy(tmp_path, max_bytes=limit))
    async with recording(paths.storage_root) as recorder:
        with tool_runtime_context(context):
            result = await run_tool_call(
                function,
                {"subject": "Fixture", "body": "Body", "mindroom_output_path": path},
                ToolCallContext(run_id="run", session_id="session", call_id="smtp", user_id=ALICE),
                middleware=[build_tool_hook_middleware(context.hooks, config, paths)],
            )
    receipt = result.value["mindroom_tool_output"]
    assert receipt["status"] == delivered
    assert smtp.call_count == (0 if path.startswith("../") else 1)
    if send_fails:
        assert (tmp_path / path).read_text() == "SMTP send failed (OSError)."
        assert b"SMTP send failed" not in recorder.store.path.read_bytes()
    if delivered == "error":
        assert receipt["error"].encode() not in recorder.store.path.read_bytes()
    [row] = await recorder.store.read("1", (), 2)
    assert row.detail.category == "external_write"
    assert (row.detail.status, row.detail.redacted_error_preview) == (
        "failed" if diagnostic else "completed",
        diagnostic,
    )


@pytest.mark.asyncio
async def test_named_atlassian_write_records_its_refusal(tmp_path: Path) -> None:
    """The real connection toolkit's prefixed Jira write is classified by its canonical origin."""
    paths, config = runtime_paths_for(tmp_path), activity_config()
    context = activity_tool_context(config, paths)
    connection = AtlassianConnectionConfig(name="acme", display_name="Acme", site_url="https://acme.atlassian.net")
    with plugin_module_registrations(__name__) as registered:
        register_atlassian_connection_tools(connection)
    jira = get_tool_by_name(
        connection.provider_id,
        paths,
        tools=compose_tool_registry(registered, {}),
        worker_target=None,
        runs_in_worker=False,
    )
    function = toolkit_function(jira, "acme_jira_write", registered=connection.provider_id)
    assert function is not None
    async with recording(paths.storage_root) as recorder:
        with tool_runtime_context(context):
            result = await run_tool_call(
                function,
                {"action": "comment", "issue_key": "PROJ-1"},
                ToolCallContext(run_id="run", session_id="session", call_id="jira", user_id=ALICE),
                middleware=[build_tool_hook_middleware(context.hooks, config, paths)],
            )
    assert result.status == "ok"  # The toolkit answered with a native refusal, not an exception.
    payload = json.loads(str(result.value))
    assert (payload["status"], payload["tool"]) == ("error", "acme_atlassian")
    [row] = await recorder.store.read("1", (), 2)
    assert (row.detail.tool_name, row.detail.category, row.detail.status) == (
        "acme_jira_write",
        "external_write",
        "failed",
    )
    assert row.detail.redacted_error_preview == "Tool reported an error"
    assert payload["message"].encode() not in recorder.store.path.read_bytes()


@pytest.mark.asyncio
@pytest.mark.parametrize("workspace", [False, True], ids=["builtin", "workspace"])
async def test_sheets_write_audits_validation_and_provider_failures(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    workspace: bool,
) -> None:
    """A Sheets write can return a failure string without raising; only the fixed diagnostic is indexed."""
    paths, config = runtime_paths_for(tmp_path), activity_config()
    context = activity_tool_context(config, paths)
    toolkit, name = "google_sheets", "google_sheets_write"
    factory = GoogleSheetsTools
    if workspace:
        [provider] = google_workspace_oauth_providers(
            GoogleWorkspaceConfig(
                name="example",
                display_name="Example",
                client_config_service="example_oauth_client",
                allowed_hosted_domains=("example.org",),
                services=(toolkit,),
            ),
        )
        factory = _workspace_tool_factory(builtin_tool_registry().entries[toolkit], provider, "example")()
        toolkit, name = f"example_{toolkit}", f"example_{name}"
    sheets = factory(runtime_paths=paths, credentials_manager=MagicMock(), creds=GoogleOAuthCredentials("fixture"))
    service = MagicMock()
    marker = "private-provider-diagnostic"
    execute = service.spreadsheets.return_value.values.return_value.update.return_value.execute
    execute.side_effect = [RuntimeError(marker), {}]
    monkeypatch.setattr(sheets, "_build_service", lambda _creds: service)
    function = toolkit_function(sheets, name, key=toolkit, registered=toolkit)
    assert function is not None
    update = {"action": "update", "spreadsheet_id": "sheet", "range_name": "A1"}
    middleware = [build_tool_hook_middleware(context.hooks, config, paths)]
    expected = (
        "data must be provided in update call",
        f"Error updating Google Sheet: {marker}",
        "Sheet updated successfully: sheet",
    )
    async with recording(paths.storage_root) as recorder:
        with tool_runtime_context(context):
            for index, output in enumerate(expected):
                args = update if index == 0 else update | {"data": [["value"]]}
                call = ToolCallContext(run_id="run", session_id="session", call_id=str(index), user_id=ALICE)
                result = await run_tool_call(function, args, call, middleware=middleware)
                assert (result.status, result.value) == ("ok", output)
    rows = [row.detail for row in await recorder.store.read("source_kind = 'tool'", (), 4)]
    assert len(rows) == 3
    assert {(row.tool_name, row.category) for row in rows} == {(name, "external_write")}
    assert sorted((row.status, row.redacted_error_preview) for row in rows) == [
        ("completed", None),
        ("failed", "Tool reported an error"),
        ("failed", "Tool reported an error"),
    ]
    assert marker.encode() not in recorder.store.path.read_bytes()


@pytest.mark.asyncio
@pytest.mark.parametrize("workspace", [False, True], ids=["builtin", "workspace"])
@pytest.mark.parametrize(
    ("toolkit", "success"),
    [
        ("google_sheets", '[["Error reading Google Sheet: a literal cell value"]]'),
        ("google_docs", '{"document":{"title":"error"},"documentUrl":"https://example.org"}'),
        ("google_drive", '{"file":{"id":"doc"},"content":"error","contentLength":5}'),
        ("google_calendar", '{"events":[],"message":"No upcoming events found."}'),
        ("google_tasks", '{"taskListId":"list","tasks":[]}'),
    ],
)
async def test_google_read_audits_error_envelopes_but_not_content(
    tmp_path: Path,
    workspace: bool,
    toolkit: str,
    success: str,
) -> None:
    """Canonical Google reads classify their reserved errors, not error words in otherwise successful data."""
    paths, config = runtime_paths_for(tmp_path), activity_config()
    context = activity_tool_context(config, paths)
    name = f"{toolkit}_read"
    output = success

    async def read() -> str:
        return output

    prefix = "example_" if workspace else ""
    function = replace(
        adapt_callable(read),
        name=f"{prefix}{name}",
        registered_toolkit=f"{prefix}{toolkit}",
        builtin_origin=(toolkit, name) if workspace else None,
    )
    errors = ['{"error":"private-provider-diagnostic"}']
    if toolkit == "google_drive":
        errors.append('{"error":"Cannot read as text.","file":{"id":"doc"}}')
    elif toolkit == "google_sheets":
        errors.append("Spreadsheet ID and range must be provided either in constructor or method call")
    middleware = [build_tool_hook_middleware(context.hooks, config, paths)]
    async with recording(paths.storage_root) as recorder:
        with tool_runtime_context(context):
            for index, output in enumerate((success, *errors)):
                call = ToolCallContext(run_id="run", session_id="session", call_id=str(index), user_id=ALICE)
                result = await run_tool_call(function, {}, call, middleware=middleware)
                assert (result.status, result.value) == ("ok", output)
    rows = [row.detail for row in await recorder.store.read("source_kind = 'tool'", (), 4)]
    assert {(row.tool_name, row.category) for row in rows} == {(function.name, "tool_call")}
    assert sorted(row.status for row in rows) == ["completed", *(["failed"] * len(errors))]
    assert b"private-provider-diagnostic" not in recorder.store.path.read_bytes()


@pytest.mark.asyncio
async def test_tool_bridge_records_actual_outcomes_and_deduplicates_matrix_user_writes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Actual tool middleware records without plugins or debug logs, and a Matrix write carries its sent event."""
    paths, config = runtime_paths_for(tmp_path), activity_config()
    config.record_generated_agents(
        {"helper": GeneratedAgentInfo(created=False, allowed_tools=(), owners=(ALICE,))},
        added_agents_section=False,
    )
    context = activity_tool_context(config, paths)
    middleware = [build_tool_hook_middleware(context.hooks, config, paths)]

    async def read_notes(path: str) -> dict[str, str]:
        return {"path": path, "authorization": "fixture-auth"}

    async def fail() -> str:
        msg = "not returned to the audit"
        raise ValueError(msg)

    async def fake_write(
        _client: object,
        _actor: object,
        _turn: object,
        _write: object,
        written: matrix_user_writes._Written,
    ) -> dict[str, object]:
        written.event_id = "$committed"
        return {"event_id": "$committed"}

    monkeypatch.setattr(matrix_user_writes, "_write", fake_write)

    async def matrix_user_write() -> dict[str, object]:
        return await matrix_user_writes.write_as_person(
            context.client,
            MatrixUserActor("helper", "@mindroom_helper:localhost", ALICE),
            context,
            matrix_user_writes.MatrixUserWrite(action="send", room_id="!destination:localhost", message="omitted"),
        )

    async with recording(paths.storage_root) as recorder:
        with tool_runtime_context(context):
            for entry, arguments, expected in (
                (read_notes, {"path": "notes"}, "ok"),
                (fail, {}, "failed"),
                (matrix_user_write, {}, "ok"),
            ):
                result = await run_tool_call(
                    adapt_callable(entry),
                    arguments,
                    ToolCallContext(run_id="run", session_id="session", call_id=entry.__name__, user_id=ALICE),
                    middleware=middleware,
                )
                assert result.status == expected
    records = await recorder.store.read("1", (), 20)
    assert len(records) == 3
    actions = {record.detail.tool_name: record.detail for record in records}
    assert actions["read_notes"].status == "completed"
    assert actions["read_notes"].redacted_args_preview is None
    assert actions["read_notes"].redacted_result_preview is None
    assert actions["fail"].status == "failed"
    assert actions["fail"].redacted_error_preview == "ValueError"
    sent = actions["matrix_user_write"]
    assert sent.category == "external_write"
    assert sent.status == "completed"
    assert (sent.room_id, sent.event_id) == ("!destination:localhost", "$committed")
    assert all(row.agent_scope == "personal" for row in records)
    assert not recorder.store.path.is_relative_to(paths.storage_root / "agents")


@pytest.mark.asyncio
async def test_tool_audit_records_authority_rejection_after_approval(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An approval does not override a lost grant, and the resulting refusal is audited exactly once."""
    paths, config = runtime_paths_for(tmp_path), activity_config()
    context = activity_tool_context(config, paths)
    origin = BackgroundScriptToolOrigin("run", "call", ALICE, "fixture", "read_notes")
    approve = AsyncMock(return_value=ToolApprovalDecision(approved=True))
    denied = PermissionError("fixture authority rejection")

    def check_authority(**_kwargs: object) -> None:
        approve.assert_awaited_once()
        raise denied

    async def read_notes() -> str:
        pytest.fail("The revoked tool must not execute")

    monkeypatch.setattr(tool_hooks, "check_current_execution_authority", check_authority)
    async with recording(paths.storage_root) as recorder:
        with tool_runtime_context(context):
            result = await run_tool_call(
                adapt_callable(read_notes),
                {},
                ToolCallContext(run_id="run", session_id="session", call_id="call", user_id=ALICE),
                middleware=[build_tool_hook_middleware(context.hooks, config, paths, origin, approve)],
            )
    assert result.error is denied
    [row] = await recorder.store.read("1", (), 2)
    assert (row.detail.tool_name, row.detail.status, row.detail.redacted_error_preview) == (
        "read_notes",
        "failed",
        "PermissionError",
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("room_id", "thread_id"),
    [(ROOM, "$same_room_thread"), ("!other:localhost", "$other_room_thread"), (ROOM, None)],
)
async def test_matrix_user_sends_record_destination_thread(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    room_id: str,
    thread_id: str | None,
) -> None:
    """Audit references the same destination as the emitted Matrix message, not the invocation thread."""
    paths, config = runtime_paths_for(tmp_path), activity_config()
    persist_offline_entity_accounts(config, paths)
    context = activity_tool_context(
        config,
        paths,
        target=MessageTarget(ROOM, "$invocation_thread", "$invocation_thread", "$request", "session"),
    )
    monkeypatch.setattr(matrix_user_writes, "_require_room_encryption", AsyncMock())
    monkeypatch.setattr(matrix_user_writes, "_newest_in_thread", AsyncMock(return_value="$latest"))
    sender = AsyncMock(return_value=DeliveredMatrixEvent("$sent", {}))
    monkeypatch.setattr(matrix_user_writes, "send_message_outcome", sender)
    async with recording(paths.storage_root) as recorder:
        await matrix_user_writes.write_as_person(
            context.client,
            MatrixUserActor("helper", "@mindroom_helper:localhost", ALICE),
            context,
            matrix_user_writes.MatrixUserWrite(action="send", room_id=room_id, thread_id=thread_id, message="Hello"),
        )
    _, sent_room, content = sender.await_args.args
    assert sent_room == room_id
    assert content.get("m.relates_to", {}).get("event_id") == thread_id
    [row] = await recorder.store.read("1", (), 2)
    assert (row.detail.room_id, row.detail.thread_id, row.detail.event_id) == (room_id, thread_id, "$sent")


@pytest.mark.asyncio
async def test_background_write_does_not_reuse_a_finished_tools_activity_key(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A write made after its spawning tool returns gets a row of its own."""
    paths, config = runtime_paths_for(tmp_path), activity_config()
    context = activity_tool_context(config, paths)
    monkeypatch.setattr(matrix_user_writes, "_require_room_encryption", AsyncMock())
    monkeypatch.setattr(
        matrix_user_writes,
        "send_message_outcome",
        AsyncMock(return_value=DeliveredMatrixEvent("$sent", {})),
    )
    tool_finished = asyncio.Event()

    async def send_later() -> None:
        await tool_finished.wait()
        await matrix_user_writes.write_as_person(
            context.client,
            MatrixUserActor("helper", "@mindroom_helper:localhost", ALICE),
            context,
            matrix_user_writes.MatrixUserWrite(action="send", room_id=ROOM, message="Hello"),
        )

    async with recording(paths.storage_root) as recorder, asyncio.TaskGroup() as tasks:

        async def spawn_write() -> str:
            tasks.create_task(send_later())
            return "queued"

        with tool_runtime_context(context):
            result = await run_tool_call(
                adapt_callable(spawn_write),
                {},
                ToolCallContext(run_id="run", session_id="session", call_id="spawn", user_id=ALICE),
                middleware=[build_tool_hook_middleware(context.hooks, config, paths)],
            )
        assert result.status == "ok"
        tool_finished.set()
    rows = await recorder.store.read("1", (), 3)
    assert {(row.detail.source_kind, row.detail.event_id) for row in rows} == {
        ("tool", "$request"),
        ("matrix_user_write", "$sent"),
    }
