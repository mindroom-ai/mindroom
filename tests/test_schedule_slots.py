"""A Matrix schedule slot's address outlives its successive logical tasks."""

from __future__ import annotations

import asyncio
import json
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any
from unittest.mock import AsyncMock, patch

import nio
import pytest

from mindroom.config.main import Config
from mindroom.message_target import MessageTarget
from mindroom.scheduling.errors import ScheduledTaskNotFoundError, ScheduledTaskStateReadError, SchedulingError
from mindroom.scheduling.tasks import (
    cancel_all_scheduled_tasks,
    cancel_scheduled_task,
    get_scheduled_task,
    get_scheduled_tasks_for_room,
    save_edited_scheduled_task,
    schedule_task,
    task_records,
)
from mindroom.tool_system.runtime_context import ToolRuntimeContext
from tests.authorization_helpers import make_test_tool_runtime_context
from tests.runtime_fixture_helpers import make_conversation_reader_mock, make_matrix_client_mock, make_relation_lookup
from tests.scheduling_helpers import SCHEDULE_WRITER_ID, schedule_runtime_paths, serve_task_state_events, task_runner

if TYPE_CHECKING:
    from mindroom.scheduling.tasks import ScheduledTaskRecord

_ROOM = "!schedule:server"
_SLOT = "com.mindroom.scheduled.slot"


@pytest.fixture
def slot_room(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[ToolRuntimeContext, dict[tuple[str, str], dict[str, Any]]]:
    """Read and replace fixtures the way Matrix current state does, by event type and state key."""
    client = make_matrix_client_mock(user_id=SCHEDULE_WRITER_ID)
    events: dict[tuple[str, str], dict[str, Any]] = {}

    async def snapshot(room_id: str) -> nio.RoomGetStateResponse:
        return nio.RoomGetStateResponse(list(events.values()), room_id)

    async def read(room_id: str, event_type: str, state_key: str) -> nio.Response:
        event = events.get((event_type, state_key))
        if event is None:
            return nio.RoomGetStateEventError("missing", "M_NOT_FOUND")
        return nio.RoomGetStateEventResponse(event["content"], event_type, state_key, room_id)

    async def write(room_id: str, event_type: str, state_key: str, content: dict[str, object]) -> nio.Response:
        events[event_type, state_key] = {
            "type": event_type,
            "state_key": state_key,
            "content": content,
            "sender": client.user_id,
        }
        return nio.RoomPutStateResponse("$written", room_id)

    client.room_get_state.side_effect = snapshot
    client.room_get_state_event.side_effect = read
    client.room_put_state.side_effect = write
    serve_task_state_events(client)
    context = make_test_tool_runtime_context(
        agent_name="router",
        conversation_reader=make_conversation_reader_mock(),
        relations=make_relation_lookup(),
        target=MessageTarget.resolve(room_id=_ROOM, thread_id="$thread", reply_to_event_id=None),
        requester_id="@alice:server",
        client=client,
        config=Config(),
        runtime_paths=schedule_runtime_paths(tmp_path),
        room=nio.MatrixRoom(_ROOM, client.user_id),
    )
    monkeypatch.setattr(ToolRuntimeContext, "responder_candidates_for_current_room", AsyncMock(return_value=[object()]))
    return context, events


async def _schedule(context: ToolRuntimeContext, message: str) -> str:
    result = await schedule_task(context, message=message, delay_seconds=60, new_thread=False)
    return result.split("**Task ID:** `")[1].removesuffix("`")


async def _record(context: ToolRuntimeContext, task_id: str) -> ScheduledTaskRecord:
    stored = await get_scheduled_task(context.client, _ROOM, task_id, context.runtime_paths)
    assert stored is not None
    return stored


@pytest.mark.asyncio
async def test_slot_reuse(slot_room: tuple[ToolRuntimeContext, dict[tuple[str, str], dict[str, Any]]]) -> None:
    """After settlement, stale exact and bulk mutations cannot touch the replacement in the same slot."""
    context, events = slot_room
    old_id = await _schedule(context, "First")
    (address,) = events
    assert address[0] == _SLOT
    assert address[1] == f"v1:{old_id[3:19]}"
    old_state = nio.RoomGetStateResponse(list(events.values()), _ROOM)
    old = await _record(context, old_id)
    client, paths = context.client, context.runtime_paths
    await cancel_scheduled_task(client, _ROOM, old_id, paths)

    new_id = await _schedule(context, "Second")
    assert new_id != old_id
    assert list(events) == [address]
    assert await get_scheduled_task(client, _ROOM, old_id, paths) is None
    assert await get_scheduled_task(client, _ROOM, address[1], paths) is None
    with pytest.raises(ScheduledTaskNotFoundError):
        await cancel_scheduled_task(client, _ROOM, old_id, paths)
    with pytest.raises(SchedulingError, match="no longer pending"):
        await save_edited_scheduled_task(client, old.workflow, old, paths, config=context.current_config)
    with patch.object(client, "room_get_state", AsyncMock(return_value=old_state)):
        assert await cancel_all_scheduled_tasks(client, _ROOM, paths) == "No scheduled tasks to cancel."
    runner = task_runner(client, old_id, _ROOM, context.current_config, paths)
    await runner._save_status(old, "completed")
    replacement = await _record(context, new_id)
    assert (replacement.status, replacement.workflow.message) == ("pending", "Second")


@pytest.mark.asyncio
async def test_concurrent_creators(slot_room: tuple[ToolRuntimeContext, dict[tuple[str, str], dict[str, Any]]]) -> None:
    """Two creators that see the same free slots make distinct live tasks without adding an address."""
    context, events = slot_room
    old_ids = [await _schedule(context, "Seed") for _ in range(2)]
    for task_id in old_ids:
        await cancel_scheduled_task(context.client, _ROOM, task_id, context.runtime_paths)
    old_addresses = set(events)
    old_state = nio.RoomGetStateResponse(list(events.values()), _ROOM)
    first_writing, finish_first = asyncio.Event(), asyncio.Event()
    write = context.client.room_put_state

    async def held_write(room_id: str, event_type: str, state_key: str, content: dict[str, object]) -> nio.Response:
        first_writing.set()
        await finish_first.wait()
        return await write(room_id=room_id, event_type=event_type, state_key=state_key, content=content)

    async def stale_snapshot(_room_id: str) -> nio.RoomGetStateResponse:
        await first_writing.wait()
        # The first PUT cannot resume until this creator yields, which the exact read mock won't do.
        finish_first.set()
        return old_state

    second = make_matrix_client_mock(user_id=context.client.user_id)
    second.room_get_state.side_effect = stale_snapshot
    second.room_get_state_event = context.client.room_get_state_event
    second.room_put_state = write
    serve_task_state_events(second)
    with patch.object(context.client, "room_put_state", AsyncMock(side_effect=held_write)):
        async with asyncio.timeout(3), asyncio.TaskGroup() as tasks:
            tasks.create_task(_schedule(context, "A"))
            tasks.create_task(_schedule(replace(context, client=second), "B"))
    assert set(events) == old_addresses
    pending = await get_scheduled_tasks_for_room(context.client, _ROOM, context.runtime_paths)
    assert {task.workflow.message for task in pending} == {"A", "B"}
    assert not set(old_ids) & {task.task_id for task in pending}


@pytest.mark.asyncio
async def test_schedule_does_not_claim_an_unreadable_address(
    slot_room: tuple[ToolRuntimeContext, dict[tuple[str, str], dict[str, Any]]],
) -> None:
    """Only a missing response can prove a freshly drawn address free."""
    context, events = slot_room
    refused = nio.RoomGetStateEventError("not in room", "M_FORBIDDEN", http_status=403)
    with (
        patch.object(context.client, "room_get_state_event", AsyncMock(return_value=refused)),
        pytest.raises(SchedulingError, match="M_FORBIDDEN") as error,
    ):
        await _schedule(context, "Should not publish")
    assert isinstance(error.value.__cause__, ScheduledTaskStateReadError)
    assert events == {}


@pytest.mark.parametrize(
    "bad_field",
    [None, "sender", "state_key", "owner", "status", "revision", "workflow", "blank_owner", "blank_revision"],
)
def test_slot_fixture_requires_explicit_trusted_identity(tmp_path: Path, bad_field: str | None) -> None:
    """Snapshots only read the current explicitly identified, managed occupant of the slot."""
    event = json.loads((Path(__file__).parent / "fixtures/schedule-slot.json").read_text())
    paths = schedule_runtime_paths(tmp_path, event["sender"])
    if bad_field in {"sender", "state_key"}:
        event[bad_field] = "untrusted"
    elif bad_field == "workflow":
        workflow = json.loads(event["content"]["workflow"])
        event["content"]["workflow"] = json.dumps({**workflow, "room_id": "!elsewhere:example.org"})
    elif bad_field is not None and bad_field.startswith("blank_"):
        event["content"][bad_field.removeprefix("blank_")] = " \t\n"
    elif bad_field is not None:
        del event["content"][bad_field]
    room_id = event["room_id"]
    tasks = task_records(room_id, nio.RoomGetStateResponse([event], room_id), paths)
    assert [task.task_id for task in tasks] == ([event["content"]["task_id"]] if bad_field is None else [])
