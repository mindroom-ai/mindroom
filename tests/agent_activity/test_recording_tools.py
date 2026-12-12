"""Audit tool invocations and writes at their actual execution boundaries."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock

import pytest

from mindroom.config.generated_agents import GeneratedAgentInfo
from mindroom.custom_tools import matrix_user_writes
from mindroom.custom_tools.matrix_user_authority import MatrixUserActor
from mindroom.entity_resolution import persist_offline_entity_accounts
from mindroom.matrix.client_delivery import DeliveredMatrixEvent
from mindroom.message_target import MessageTarget
from mindroom.tool_system.invocation import ToolCallContext, run_tool_call
from mindroom.tool_system.runtime_context import tool_runtime_context
from mindroom.tool_system.tool_hooks import build_tool_hook_middleware
from mindroom.tool_system.toolkits import adapt_callable
from tests.agent_activity.helpers import ALICE, ROOM, activity_config, activity_tool_context, recording
from tests.runtime_fixture_helpers import test_runtime_paths as runtime_paths_for

if TYPE_CHECKING:
    from pathlib import Path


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
    monkeypatch.setattr(matrix_user_writes, "_require_unencrypted", AsyncMock())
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
    monkeypatch.setattr(matrix_user_writes, "_require_unencrypted", AsyncMock())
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
