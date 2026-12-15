"""Tests for scheduling functionality that actually exercise the real code."""

from __future__ import annotations

import contextvars
import json
from datetime import UTC, datetime, timedelta
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast
from unittest.mock import AsyncMock, patch

import nio
import pytest

from mindroom.config.agent import AgentConfig
from mindroom.config.main import Config
from mindroom.config.models import ModelConfig
from mindroom.constants import resolve_runtime_paths
from mindroom.matrix_content_keys import SCHEDULED_SLOT_EVENT_TYPE
from mindroom.message_target import MessageTarget
from mindroom.scheduling import runtime as scheduling_runtime
from mindroom.scheduling import tasks as scheduling
from mindroom.scheduling.errors import ScheduledTaskStateReadError, ScheduledTaskStateRefusedError, SchedulingError
from mindroom.scheduling.executor import ScheduledWorkflowOutcome
from mindroom.scheduling.recurring_schedule import RecurringOccurrence, _RecurringCheckpoint
from mindroom.scheduling.runtime import ScheduledTaskRuntime, _TaskRunner
from mindroom.scheduling.slots import migrated_slot_id, schedule_address
from mindroom.scheduling.tasks import (
    CronSchedule,
    ScheduledTaskRecord,
    ScheduledWorkflow,
    _parse_cron_schedule,
    build_edited_scheduled_workflow,
    cancel_all_scheduled_tasks,
    cancel_scheduled_task,
    edit_scheduled_task,
    get_scheduled_task,
    get_scheduled_tasks_for_room,
    list_scheduled_tasks,
    pending_schedule_thread_ids_from_state,
    persist_scheduled_task_state,
    save_edited_scheduled_task,
    schedule_task,
    scheduled_task_timezone,
    task_records,
)
from tests.authorization_helpers import (
    make_test_tool_runtime_context,
)
from tests.identity_helpers import entity_ids, persist_entity_accounts
from tests.runtime_fixture_helpers import (
    bind_runtime_paths,
    make_conversation_reader_mock,
    make_matrix_client_mock,
    make_relation_lookup,
)
from tests.scheduling_helpers import (
    SCHEDULE_WRITER_ID,
    joined_member_state,
    mixed_schedule_observation_events,
    run_cron_task,
    run_once_task,
    schedule_runtime_paths,
    scheduled_task_runtime,
    scheduled_task_state_event,
    scheduling_bot,
    serve_empty_schedule_slots,
    serve_full_room_state,
    serve_room_schedule_state,
    serve_stored_task,
    serve_task_state_events,
    slot_content,
)

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from mindroom.constants import RuntimePaths
    from mindroom.matrix.identity import MatrixID
    from mindroom.runtime_protocols import OrchestratorRuntime
    from mindroom.tool_system.runtime_context import ToolRuntimeContext


def _runtime_paths() -> RuntimePaths:
    return resolve_runtime_paths(config_path=Path("config.yaml"), process_env={})


@pytest.mark.parametrize(
    ("new_thread", "delivery"),
    [(True, "Room-level roots for findings/failures"), (False, "Current room/thread scope")],
)
def test_silent_confirmation_describes_actual_visible_placement(new_thread: bool, delivery: str) -> None:
    """The confirmation must not promise a thread beneath a hidden trigger."""
    workflow = ScheduledWorkflow(
        schedule_type="once",
        execute_at=datetime.now(UTC) + timedelta(minutes=5),
        message="check the queue",
        description="queue check",
        new_thread=new_thread,
        silent=True,
    )

    response = scheduling._scheduled_task_response_text(
        workflow,
        task_id="s1_task123400000000_1f711f38dbc63dfb",
        config=Config(),
    )

    assert "**Mode:** Silent (hidden trigger; no-report final omitted)" in response
    assert f"**Delivery:** {delivery}\n" in response
    assert "New thread per fire" not in response


def test_recurring_confirmation_names_the_tasks_timezone() -> None:
    """The confirmation an edit or the scheduler tool posts says which zone its wall time is in."""
    workflow = ScheduledWorkflow(
        schedule_type="cron",
        cron_schedule=CronSchedule(minute="0", hour="0"),
        message="post the standup",
        description="Standup",
        timezone="Asia/Tokyo",
    )

    response = scheduling._scheduled_task_response_text(
        workflow,
        task_id="s1_task123400000000_1f711f38dbc63dfb",
        config=Config(timezone="UTC"),
    )

    assert "✅ Scheduled recurring task: **At 09:00 (Asia/Tokyo)**\n" in response


def _matrix_room(room_id: str, *, members_synced: bool = True) -> nio.MatrixRoom:
    room = nio.MatrixRoom(room_id=room_id, own_user_id="@mindroom_router:server")
    room.members_synced = members_synced
    return room


_NEW_TASK_ID = "s1_abc_defghijklmno_ABC_DEFGHIJKLMNO"


def _scheduling_context(
    *,
    client: AsyncMock | None = None,
    config: Config | None = None,
    runtime_paths: RuntimePaths | None = None,
    room: nio.MatrixRoom | None = None,
    room_id: str | None = None,
    thread_id: str | None = None,
    scheduled_by: str = "@user:server",
    task_runtime: ScheduledTaskRuntime | None = None,
    agent_name: str = "",
    source_event_id: str | None = None,
) -> ToolRuntimeContext:
    resolved_room_id = room_id or (room.room_id if room is not None else "!test:server")
    resolved_room = room or _matrix_room(resolved_room_id)
    return make_test_tool_runtime_context(
        agent_name=agent_name,
        target=MessageTarget.resolve(
            room_id=resolved_room_id,
            thread_id=thread_id,
            reply_to_event_id=source_event_id,
        ),
        requester_id=scheduled_by,
        client=client or AsyncMock(),
        config=config or Config(),
        runtime_paths=runtime_paths or _runtime_paths(),
        conversation_reader=make_conversation_reader_mock(),
        relations=make_relation_lookup(),
        room=resolved_room,
        orchestrator=(
            cast("OrchestratorRuntime", SimpleNamespace(scheduled_tasks=task_runtime))
            if task_runtime is not None
            else None
        ),
    )


def _record(task_id: str, workflow: ScheduledWorkflow, *, status: str = "pending") -> ScheduledTaskRecord:
    return ScheduledTaskRecord(
        task_id=task_id,
        room_id="!test:server",
        status=status,
        created_at=datetime.now(UTC),
        workflow=workflow,
    )


def _recording_state_writer(room_state: dict[str, dict[str, Any]]) -> tuple[ScheduledTaskRuntime, AsyncMock]:
    """Return a runtime whose ready router may write the room's schedule state, and the router's client.

    The router's writes land in the shared ``room_state`` store, so later reads see them.
    """
    router = make_matrix_client_mock(user_id=SCHEDULE_WRITER_ID)
    room = _matrix_room("!test:server")
    room.power_levels.users[SCHEDULE_WRITER_ID] = 100
    router.rooms = {"!test:server": room}

    async def put_room_state(
        *,
        room_id: str,
        event_type: str,
        content: dict[str, Any],
        state_key: str,
    ) -> nio.RoomPutStateResponse:
        room_state[content["task_id"]] = {
            "type": event_type,
            "state_key": state_key,
            "content": dict(content),
            "room_id": room_id,
            "event_id": f"$router_{state_key}",
            "sender": SCHEDULE_WRITER_ID,
            "origin_server_ts": 1234567890,
        }
        return nio.RoomPutStateResponse(f"$router_{state_key}", room_id)

    router.room_put_state = AsyncMock(side_effect=put_room_state)
    return scheduled_task_runtime(_runtime_paths(), scheduling_bot(router), config=Config()), router


def _room_state_response(room_id: str, room_state: dict[str, dict[str, Any]]) -> nio.RoomGetStateResponse:
    return nio.RoomGetStateResponse.from_dict(list(room_state.values()), room_id=room_id)


def _serve_task_reads(client: AsyncMock, room_state: dict[str, dict[str, Any]]) -> None:
    """Answer each task's own state read from the shared ``room_state`` store."""

    async def read(room_id: str, event_type: str, state_key: str) -> nio.Response:
        for event in room_state.values():
            if (event["type"], event["state_key"]) == (event_type, state_key):
                return nio.RoomGetStateEventResponse(event["content"], event_type, state_key, room_id)
        return nio.RoomGetStateEventError("missing", "M_NOT_FOUND")

    client.room_get_state_event = AsyncMock(side_effect=read)


async def _forbidden_state_write(*_args: object, **_kwargs: object) -> nio.RoomPutStateError:
    return nio.RoomPutStateError("forbidden", "M_FORBIDDEN")


def _assistant_config(runtime_paths: RuntimePaths) -> tuple[Config, dict[str, MatrixID]]:
    """A config with one agent, assistant, on a default model, and its entities' Matrix IDs."""
    config = bind_runtime_paths(
        Config(
            agents={"assistant": AgentConfig(display_name="Assistant", role="Test assistant")},
            models={"default": ModelConfig(provider="openai", id="test-model")},
        ),
        runtime_paths,
    )
    return config, entity_ids(config, runtime_paths)


def test_build_edited_scheduled_workflow_preserves_metadata_and_strips_text() -> None:
    """Patch-style edits should preserve ownership/thread metadata while normalizing text."""
    existing = ScheduledWorkflow(
        schedule_type="cron",
        is_conditional=True,
        cron_schedule=CronSchedule(minute="0", hour="9", day="*", month="*", weekday="*"),
        message="original message",
        description="Original description",
        history_limit=3,
        created_by="@user:server",
        thread_id="$thread1",
        room_id="!old:server",
        new_thread=True,
        timezone="Europe/Amsterdam",
    )

    updated = build_edited_scheduled_workflow(
        existing,
        room_id="!new:server",
        schedule_type="cron",
        cron_expression="30 8 * * 1-5",
        message="  updated message  ",
        description="   ",
    )

    assert updated == ScheduledWorkflow(
        schedule_type="cron",
        is_conditional=True,
        cron_schedule=CronSchedule(minute="30", hour="8", day="*", month="*", weekday="1-5"),
        execute_at=None,
        message="updated message",
        description="updated message",
        history_limit=3,
        created_by="@user:server",
        thread_id="$thread1",
        room_id="!new:server",
        new_thread=True,
        timezone="Europe/Amsterdam",
    )


def test_build_edited_scheduled_workflow_rejects_invalid_field_combinations() -> None:
    """Patch-style edits should keep existing API validation messages."""
    existing_once = ScheduledWorkflow(
        schedule_type="once",
        execute_at=datetime(2026, 1, 2, 9, 30, tzinfo=UTC),
        message="original message",
        description="Original description",
    )
    existing_cron = ScheduledWorkflow(
        schedule_type="cron",
        cron_schedule=CronSchedule(minute="0", hour="9", day="*", month="*", weekday="*"),
        message="original message",
        description="Original description",
    )

    with pytest.raises(SchedulingError, match="Changing schedule_type is not supported"):
        build_edited_scheduled_workflow(existing_once, room_id="!room:server", schedule_type="cron")

    with pytest.raises(SchedulingError, match="cron_expression is only valid for cron schedules"):
        build_edited_scheduled_workflow(existing_once, room_id="!room:server", cron_expression="0 9 * * *")

    with pytest.raises(SchedulingError, match="execute_at is only valid for one-time schedules"):
        build_edited_scheduled_workflow(
            existing_cron,
            room_id="!room:server",
            execute_at=datetime(2026, 1, 3, 9, 30, tzinfo=UTC),
        )

    with pytest.raises(SchedulingError, match="message cannot be empty"):
        build_edited_scheduled_workflow(existing_once, room_id="!room:server", message="   ")


def test_impossible_cron_rejected_on_create_and_edit_paths() -> None:
    """Syntactically valid but impossible crons (e.g. Feb 31) must be rejected, not persisted."""
    existing_cron = ScheduledWorkflow(
        schedule_type="cron",
        cron_schedule=CronSchedule(minute="0", hour="9", day="*", month="*", weekday="*"),
        message="original message",
        description="Original description",
    )

    with pytest.raises(SchedulingError, match="Invalid cron expression"):
        build_edited_scheduled_workflow(existing_cron, room_id="!room:server", cron_expression="0 0 31 2 *")

    with pytest.raises(SchedulingError, match="Invalid cron expression"):
        _parse_cron_schedule("0 0 31 2 *", cron_timezone="UTC")

    assert _parse_cron_schedule("0 9 * * *", cron_timezone="UTC") == existing_cron.cron_schedule


def _restoring_agent(client: AsyncMock, tmp_path: Path) -> tuple[ScheduledTaskRuntime, object]:
    """Return a runtime whose agent ``general`` restores the tasks it owns through ``client``, and that agent's bot."""
    runtime_paths = schedule_runtime_paths(tmp_path)
    config = Config(agents={"general": AgentConfig(display_name="General")})
    client.user_id = entity_ids(config, runtime_paths)["general"].full_id
    bot = scheduling_bot(client, agent_name="general")
    return scheduled_task_runtime(runtime_paths, bot, config=config), bot


@pytest.mark.asyncio
@pytest.mark.parametrize("schedule_type", ["once", "cron"])
async def test_restore_starts_overdue_and_recurring_runners_without_firing(
    tmp_path: Path,
    schedule_type: str,
) -> None:
    """Restore starts overdue and recurring runners without firing, and skips malformed and finished records."""
    client = AsyncMock()
    workflow = ScheduledWorkflow(
        created_by="@user:server",
        schedule_type=schedule_type,
        execute_at=datetime.now(UTC) - timedelta(minutes=5) if schedule_type == "once" else None,
        cron_schedule=CronSchedule(minute="0", hour="9") if schedule_type == "cron" else None,
        message="Send the overdue reminder",
        description="Overdue reminder",
        thread_id="$thread123",
        room_id="!test:server",
    )
    runtime, bot = _restoring_agent(client, tmp_path)
    content = {"workflow": workflow.model_dump_json(), "status": "pending", "owner": client.user_id}
    serve_full_room_state(
        client,
        "!test:server",
        [
            {**scheduled_task_state_event("s1_malformed_conten_32efae1917613f09", {}), "content": "not a dict"},
            scheduled_task_state_event("s1_old_cancelled000_ee6a45b5a5f87375", {"status": "cancelled"}),
            scheduled_task_state_event("s1_task_overdue0000_67075461869ad216", content),
            scheduled_task_state_event(_NEW_TASK_ID, {**content, "task_id": _NEW_TASK_ID, "revision": "r"}),
        ],
    )

    with (
        patch.object(runtime, "_start_runner", return_value=True) as start,
        patch("mindroom.scheduling.executor.execute_scheduled_workflow") as execute,
    ):
        restored = await runtime.restore_room(bot, "!test:server")

    assert restored == 2
    assert [call.args for call in start.call_args_list] == [
        ("general", "s1_task_overdue0000_67075461869ad216", workflow),
        ("general", _NEW_TASK_ID, workflow),
    ]
    execute.assert_not_called()
    client._send.assert_not_awaited()
    client.room_messages.assert_not_awaited()


_TURN_OWNER: contextvars.ContextVar[object | None] = contextvars.ContextVar("test_schedule_turn_owner", default=None)


@pytest.mark.asyncio
@pytest.mark.parametrize("schedule_type", ["once", "cron"])
async def test_task_scheduled_during_a_turn_does_not_inherit_the_turn_context(
    schedule_type: str,
    tmp_path: Path,
) -> None:
    """A schedule outlives the turn that creates it, whose contextvars hold the turn's Agent and tools."""
    workflow = ScheduledWorkflow(
        created_by="@user:server",
        schedule_type=schedule_type,
        execute_at=datetime.now(UTC) + timedelta(hours=1) if schedule_type == "once" else None,
        cron_schedule=CronSchedule(minute="0", hour="9", day="*", month="*", weekday="*")
        if schedule_type == "cron"
        else None,
        message="reminder",
        description="reminder",
        room_id="!test:server",
    )
    observed: list[object | None] = []

    async def runner(*_args: object, **_kwargs: object) -> None:
        observed.append(_TURN_OWNER.get())

    runtime = scheduled_task_runtime(schedule_runtime_paths(tmp_path), config=Config())
    token = _TURN_OWNER.set(object())
    try:
        with patch.object(_TaskRunner, "run_once", runner), patch.object(_TaskRunner, "run_cron", runner):
            assert runtime._start_runner("router", "task_from_turn", workflow)
    finally:
        _TURN_OWNER.reset(token)
    _runner, task = runtime._runners.pop("task_from_turn")
    await task

    assert observed == [None]


def _pending_once_workflow() -> ScheduledWorkflow:
    return ScheduledWorkflow(
        created_by="@user:server",
        schedule_type="once",
        execute_at=datetime.now(UTC) + timedelta(hours=1),
        message="reminder",
        description="reminder",
        room_id="!test:server",
    )


@pytest.mark.asyncio
async def test_list_scheduled_tasks_real_implementation(tmp_path: Path) -> None:
    """Test list_scheduled_tasks with real implementation, only mocking Matrix API."""
    # Create mock client
    client = AsyncMock()

    # Create workflows
    workflow1 = ScheduledWorkflow(
        created_by="@user:server",
        schedule_type="once",
        execute_at=datetime.now(UTC) + timedelta(minutes=5),
        message="Test message 1",
        description="Test task 1",
        thread_id="$thread123",
        room_id="!test:server",
    )

    workflow2 = ScheduledWorkflow(
        created_by="@user:server",
        schedule_type="once",
        execute_at=datetime.now(UTC) + timedelta(minutes=10),
        message="Test message 2",
        description="Test task 2",
        thread_id="$thread456",
        room_id="!test:server",
    )

    workflow3 = ScheduledWorkflow(
        created_by="@user:server",
        schedule_type="once",
        execute_at=datetime.now(UTC) + timedelta(hours=1),
        message="Test message 3",
        description="Test task 3",
        thread_id="$thread123",
        room_id="!test:server",
    )

    workflow4 = ScheduledWorkflow(
        created_by="@user:server",
        schedule_type="once",
        execute_at=datetime.now(UTC) + timedelta(hours=2),
        message="Room-level current-scope task",
        description="Room-level task",
        thread_id=None,
        room_id="!test:server",
    )

    workflow5 = ScheduledWorkflow(
        created_by="@user:server",
        schedule_type="once",
        execute_at=datetime.now(UTC) + timedelta(hours=3),
        message="Future room-level thread root",
        description="New thread task",
        thread_id=None,
        room_id="!test:server",
        new_thread=True,
    )

    pending_workflows = {
        "s1_task100000000000_943be81e20336c53": workflow1,
        "s1_task200000000000_8f0bb9074424c864": workflow2,
        "s1_task300000000000_8e959441330190e3": workflow3,
        "s1_task400000000000_5a5f490886bb10e0": workflow4,
        "s1_task500000000000_738ac35498fd05a9": workflow5,
    }
    serve_full_room_state(
        client,
        "!test:server",
        [
            *(
                scheduled_task_state_event(task_id, {"workflow": workflow.model_dump_json(), "status": "pending"})
                for task_id, workflow in pending_workflows.items()
            ),
            # This one is completed, should not appear
            scheduled_task_state_event("s1_task600000000000_d44fb53a70ef3828", {"status": "completed"}),
        ],
    )

    # Test listing tasks for thread123
    result = await list_scheduled_tasks(
        client=client,
        room_id="!test:server",
        runtime_paths=schedule_runtime_paths(tmp_path),
        thread_id="$thread123",
        config=Config(),
    )

    current_section, _, new_thread_section = result.partition("**New Room-Level Thread Roots:**")

    # Should show thread123 tasks plus room-level current-scope tasks, but not new_thread tasks in the main section.
    assert "**Scheduled Tasks:**" in result
    assert "s1_task100000000000_943be81e20336c53" in current_section
    assert "Test task 1" in current_section
    assert "Test message 1" in current_section
    assert "s1_task300000000000_8e959441330190e3" in current_section
    assert "Test task 3" in current_section
    assert "Test message 3" in current_section
    assert "s1_task400000000000_5a5f490886bb10e0" in current_section
    assert "Room-level task" in current_section
    assert "s1_task200000000000_8f0bb9074424c864" not in current_section  # Different thread
    assert "s1_task500000000000_738ac35498fd05a9" not in current_section  # New-thread task is listed separately
    assert "s1_task600000000000_d44fb53a70ef3828" not in result  # Completed
    assert "s1_task500000000000_738ac35498fd05a9" in new_thread_section
    assert "New thread task" in new_thread_section
    assert "1 task(s) scheduled in other threads" in result

    # Test listing tasks for thread456
    result2 = await list_scheduled_tasks(
        client=client,
        room_id="!test:server",
        runtime_paths=schedule_runtime_paths(tmp_path),
        thread_id="$thread456",
        config=Config(),
    )
    current_section2, _, new_thread_section2 = result2.partition("**New Room-Level Thread Roots:**")

    assert "**Scheduled Tasks:**" in result2
    assert "s1_task200000000000_8f0bb9074424c864" in current_section2
    assert "Test task 2" in current_section2
    assert "Test message 2" in current_section2
    assert "s1_task400000000000_5a5f490886bb10e0" in current_section2
    assert "s1_task100000000000_943be81e20336c53" not in current_section2
    assert "s1_task300000000000_8e959441330190e3" not in current_section2
    assert "s1_task500000000000_738ac35498fd05a9" in new_thread_section2


@pytest.mark.asyncio
async def test_list_scheduled_tasks_no_tasks(tmp_path: Path) -> None:
    """Test list_scheduled_tasks when there are no tasks."""
    client = AsyncMock()

    # Empty response
    mock_response = nio.RoomGetStateResponse.from_dict([], room_id="!test:server")
    client.room_get_state = AsyncMock(return_value=mock_response)

    result = await list_scheduled_tasks(
        client=client,
        room_id="!test:server",
        runtime_paths=schedule_runtime_paths(tmp_path),
        thread_id="$thread123",
        config=Config(),
    )

    assert result == "No scheduled tasks found."


@pytest.mark.asyncio
async def test_list_scheduled_tasks_tasks_in_other_threads(tmp_path: Path) -> None:
    """Test list_scheduled_tasks when all tasks are in other threads."""
    client = AsyncMock()

    workflow = ScheduledWorkflow(
        created_by="@user:server",
        schedule_type="once",
        execute_at=datetime.now(UTC) + timedelta(minutes=5),
        message="Test message",
        description="Test task",
        thread_id="$thread456",  # Different thread
        room_id="!test:server",
    )

    # Tasks only in other threads
    content = {"workflow": workflow.model_dump_json(), "status": "pending"}
    serve_full_room_state(
        client,
        "!test:server",
        [scheduled_task_state_event("s1_task100000000000_943be81e20336c53", content)],
    )

    result = await list_scheduled_tasks(
        client=client,
        room_id="!test:server",
        runtime_paths=schedule_runtime_paths(tmp_path),
        thread_id="$thread123",  # Looking for thread123, but task is in thread456
        config=Config(),
    )

    assert result == (
        "No scheduled tasks in this thread.\n\n"
        "📌 1 task(s) scheduled in other threads. Use /list_schedules in those threads to see details."
    )


@pytest.mark.asyncio
async def test_list_scheduled_tasks_invalid_task_data(tmp_path: Path) -> None:
    """Test list_scheduled_tasks handles invalid task data gracefully."""
    client = AsyncMock()

    valid_workflow = ScheduledWorkflow(
        created_by="@user:server",
        schedule_type="once",
        execute_at=datetime.now(UTC) + timedelta(minutes=5),
        message="Valid task",
        description="Valid task description",
        thread_id="$thread123",
        room_id="!test:server",
    )

    # Mix of valid and invalid tasks
    serve_full_room_state(
        client,
        "!test:server",
        [
            scheduled_task_state_event(
                "s1_task100000000000_943be81e20336c53",
                {"status": "pending"},
            ),  # Missing workflow
            scheduled_task_state_event(
                "s1_task200000000000_8f0bb9074424c864",
                {"workflow": "invalid-json", "status": "pending"},
            ),
            # A workflow object, not its JSON text
            scheduled_task_state_event(
                "s1_task400000000000_5a5f490886bb10e0",
                {"workflow": {"schedule_type": "once"}, "status": "pending"},
            ),
            scheduled_task_state_event(
                "s1_task300000000000_8e959441330190e3",
                {"workflow": valid_workflow.model_dump_json(), "status": "pending"},
            ),
        ],
    )

    result = await list_scheduled_tasks(
        client=client,
        room_id="!test:server",
        runtime_paths=schedule_runtime_paths(tmp_path),
        thread_id="$thread123",
        config=Config(),
    )

    # Should only show the valid task
    assert "**Scheduled Tasks:**" in result
    assert "s1_task300000000000_8e959441330190e3" in result
    assert "Valid task" in result
    assert "s1_task100000000000_943be81e20336c53" not in result  # Missing workflow
    assert "s1_task200000000000_8f0bb9074424c864" not in result  # Invalid workflow JSON
    assert "s1_task400000000000_5a5f490886bb10e0" not in result  # Workflow object instead of JSON text


@pytest.mark.asyncio
async def test_run_once_task_stops_when_cancelled_via_matrix_state() -> None:
    """One-time tasks should stop without executing once state is cancelled."""
    client = AsyncMock()
    client.room_get_state_event.side_effect = joined_member_state
    config = Config()
    workflow = ScheduledWorkflow(
        created_by="@user:server",
        schedule_type="once",
        execute_at=datetime.now(UTC) + timedelta(minutes=10),
        message="Original message",
        description="Original description",
        room_id="!test:server",
        thread_id="$thread123",
    )

    pending_record = _record("s1_task_once_cancel_10876a447f430a93", workflow)
    cancelled_record = _record("s1_task_once_cancel_10876a447f430a93", workflow, status="cancelled")
    fetch_count = 0

    async def _fetch_task(*_args: object, **_kwargs: object) -> ScheduledTaskRecord:
        nonlocal fetch_count
        fetch_count += 1
        return pending_record if fetch_count == 1 else cancelled_record

    with (
        patch("mindroom.scheduling.runtime.get_scheduled_task", side_effect=_fetch_task),
        patch(
            "mindroom.scheduling.executor.execute_scheduled_workflow",
            new=AsyncMock(return_value=ScheduledWorkflowOutcome(status="delivered")),
        ) as execute_mock,
        patch("mindroom.scheduling.runtime.asyncio.sleep", new=AsyncMock()),
    ):
        await run_once_task(
            client,
            "s1_task_once_cancel_10876a447f430a93",
            workflow,
            config,
            _runtime_paths(),
            make_conversation_reader_mock(),
        )

    execute_mock.assert_not_awaited()


@pytest.mark.asyncio
async def test_run_once_task_executes_latest_state_workflow_and_marks_it_completed() -> None:
    """One-time tasks run the latest persisted workflow and mark it completed on success."""
    client = make_matrix_client_mock()
    client.room_get_state_event.side_effect = joined_member_state
    client.room_put_state.return_value = nio.RoomPutStateResponse("$state", "!test:server")
    config = Config()
    initial_workflow = ScheduledWorkflow(
        created_by="@user:server",
        schedule_type="once",
        execute_at=datetime.now(UTC) - timedelta(seconds=1),
        message="Old message",
        description="Old description",
        room_id="!test:server",
        thread_id="$thread123",
    )
    updated_workflow = ScheduledWorkflow(
        created_by="@user:server",
        schedule_type="once",
        execute_at=datetime.now(UTC) - timedelta(seconds=1),
        message="Updated message",
        description="Updated description",
        room_id="!test:server",
        thread_id="$thread123",
    )

    record = _record("s1_task_once_update_807131ebc7dc0460", updated_workflow)

    with (
        patch("mindroom.scheduling.runtime.get_scheduled_task", new=AsyncMock(return_value=record)),
        patch(
            "mindroom.scheduling.executor.execute_scheduled_workflow",
            new=AsyncMock(return_value=ScheduledWorkflowOutcome(status="delivered")),
        ) as execute_mock,
    ):
        await run_once_task(
            client,
            "s1_task_once_update_807131ebc7dc0460",
            initial_workflow,
            config,
            _runtime_paths(),
            make_conversation_reader_mock(),
        )

    execute_mock.assert_awaited_once()
    executed_workflow = execute_mock.await_args.args[1]
    assert executed_workflow.message == "Updated message"
    assert executed_workflow.description == "Updated description"
    client.room_put_state.assert_awaited_once()
    put_kwargs = client.room_put_state.await_args.kwargs
    assert put_kwargs["room_id"] == "!test:server"
    assert put_kwargs["event_type"] == SCHEDULED_SLOT_EVENT_TYPE
    assert put_kwargs["state_key"] == schedule_address("s1_task_once_update_807131ebc7dc0460")[1]
    assert put_kwargs["content"]["status"] == "completed"
    assert put_kwargs["content"]["workflow"] == updated_workflow.model_dump_json()
    assert put_kwargs["content"]["created_at"] == record.created_at.isoformat()


@pytest.mark.asyncio
async def test_run_once_task_retries_transient_state_read_failure(tmp_path: Path) -> None:
    """An unreadable checkpoint must keep the in-memory schedule retry-owned."""
    client = AsyncMock()
    serve_task_state_events(client)
    config = Config()
    workflow = ScheduledWorkflow(
        created_by="@user:server",
        schedule_type="once",
        execute_at=datetime.now(UTC) - timedelta(seconds=1),
        message="Run after retry",
        description="Retry state read",
        room_id="!test:server",
        thread_id="$thread123",
    )
    state_response = nio.RoomGetStateEventResponse(
        content={
            "task_id": "s1_task_once_retry0_aef4b9d0bfa9b4e2",
            "workflow": workflow.model_dump_json(),
            "status": "pending",
            "owner": SCHEDULE_WRITER_ID,
            "revision": "r",
        },
        event_type=SCHEDULED_SLOT_EVENT_TYPE,
        state_key=schedule_address("s1_task_once_retry0_aef4b9d0bfa9b4e2")[1],
        room_id="!test:server",
    )
    task_reads = iter(
        [
            nio.RoomGetStateEventError(message="rate limited", status_code="M_LIMIT_EXCEEDED"),
            state_response,
        ],
    )

    async def read_state(room_id: str, event_type: str, state_key: str = "") -> object:
        if event_type == "m.room.member":
            return joined_member_state(room_id, event_type, state_key)
        return next(task_reads, state_response)

    client.room_get_state_event.side_effect = read_state
    # The bot is joined, so it is the room's steward and its final status write lands.
    client.rooms = {"!test:server": nio.MatrixRoom("!test:server", "@mindroom_router:server")}
    client.room_put_state.return_value = nio.RoomPutStateResponse.from_dict(
        {"event_id": "$completed"},
        room_id="!test:server",
    )

    with (
        patch("mindroom.scheduling.runtime.asyncio.sleep", new=AsyncMock()) as sleep,
        patch(
            "mindroom.scheduling.executor.execute_scheduled_workflow",
            new=AsyncMock(return_value=ScheduledWorkflowOutcome(status="delivered")),
        ) as execute,
        patch(
            "mindroom.scheduling.executor.send_scheduled_failure_notice",
            new=AsyncMock(),
        ) as failure_notice,
    ):
        await run_once_task(
            client,
            "s1_task_once_retry0_aef4b9d0bfa9b4e2",
            workflow,
            config,
            schedule_runtime_paths(tmp_path),
            make_conversation_reader_mock(),
        )

    sleep.assert_awaited_once()
    # Failed fetch, retry, post-readiness recheck, then settlement.
    assert sum(SCHEDULED_SLOT_EVENT_TYPE in call.args[2] for call in client._send.await_args_list) == 4
    execute.assert_awaited_once()
    failure_notice.assert_not_awaited()
    assert client.room_put_state.await_args.kwargs["content"]["status"] == "completed"


@pytest.mark.asyncio
async def test_run_once_task_marks_failed_after_execution_failure() -> None:
    """One-time tasks should overwrite pending state with failed when firing fails."""
    client = make_matrix_client_mock()
    client.room_get_state_event.side_effect = joined_member_state
    client.room_put_state.return_value = nio.RoomPutStateResponse("$state", "!test:server")
    config = Config()
    workflow = ScheduledWorkflow(
        created_by="@user:server",
        schedule_type="once",
        execute_at=datetime.now(UTC) - timedelta(seconds=1),
        message="Run once",
        description="One-time failure",
        room_id="!test:server",
        thread_id="$thread123",
    )
    pending_record = _record("s1_task_once_failed_9ace4ed63c1f83e9", workflow)

    with (
        patch(
            "mindroom.scheduling.runtime.get_scheduled_task",
            new=AsyncMock(return_value=pending_record),
        ),
        patch(
            "mindroom.scheduling.executor.execute_scheduled_workflow",
            new=AsyncMock(return_value=ScheduledWorkflowOutcome(status="failed", failure_reason="send failed")),
        ) as execute_mock,
    ):
        await run_once_task(
            client,
            "s1_task_once_failed_9ace4ed63c1f83e9",
            workflow,
            config,
            _runtime_paths(),
            make_conversation_reader_mock(),
        )

    execute_mock.assert_awaited_once()
    client.room_put_state.assert_awaited_once()
    put_kwargs = client.room_put_state.await_args.kwargs
    assert put_kwargs["state_key"] == schedule_address("s1_task_once_failed_9ace4ed63c1f83e9")[1]
    assert put_kwargs["content"]["status"] == "failed"
    assert put_kwargs["content"]["workflow"] == workflow.model_dump_json()


@pytest.mark.asyncio
async def test_run_cron_task_executes_latest_state_workflow(tmp_path: Path) -> None:
    """A recurring fire runs the latest persisted workflow and hands its hooks the owner bot's router-backed admin."""
    client = AsyncMock()
    client.room_get_state_event.side_effect = joined_member_state
    config = Config()
    client.homeserver = "https://example.org"
    client.user_id = "@router:example.org"
    client.device_id = "TEST_DEVICE"
    initial_workflow = ScheduledWorkflow(
        created_by="@user:server",
        schedule_type="cron",
        cron_schedule=CronSchedule(minute="0", hour="9", day="*", month="*", weekday="*"),
        message="Old recurring message",
        description="Old recurring description",
        room_id="!test:server",
        thread_id="$thread123",
    )
    updated_workflow = ScheduledWorkflow(
        created_by="@user:server",
        schedule_type="cron",
        cron_schedule=CronSchedule(minute="0", hour="9", day="*", month="*", weekday="*"),
        message="Updated recurring message",
        description="Updated recurring description",
        room_id="!test:server",
        thread_id="$thread123",
    )

    occurrence = RecurringOccurrence(
        tmp_path / "checkpoint.json",
        _RecurringCheckpoint("workflow", datetime.now(UTC) - timedelta(seconds=1)),
    )
    admin = object()

    record = _record("s1_task_cron_update_1dbfabce7f679503", updated_workflow)
    execute_mock = AsyncMock(return_value=ScheduledWorkflowOutcome(status="delivered"))

    with (
        patch(
            "mindroom.scheduling.runtime.get_scheduled_task",
            new=AsyncMock(side_effect=lambda **_kwargs: None if execute_mock.await_count else record),
        ),
        patch("mindroom.scheduling.executor.execute_scheduled_workflow", new=execute_mock),
        patch("mindroom.scheduling.runtime.plan_recurring_occurrence", return_value=occurrence),
    ):
        await run_cron_task(
            client,
            "s1_task_cron_update_1dbfabce7f679503",
            initial_workflow,
            config,
            schedule_runtime_paths(tmp_path),
            make_conversation_reader_mock(),
            admin,
        )

    execute_mock.assert_awaited_once()
    executed_workflow = execute_mock.await_args.args[1]
    assert executed_workflow.message == "Updated recurring message"
    assert executed_workflow.description == "Updated recurring description"
    assert execute_mock.await_args.args[7] is admin
    client.room_put_state.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("schedule", ["once", "cron"])
@pytest.mark.parametrize(
    ("error", "text"),
    [(RuntimeError("homeserver down"), "homeserver down"), (TimeoutError(), "TimeoutError")],
    ids=["with_text", "without_text"],
)
async def test_a_task_whose_run_raises_reports_why_it_failed(
    tmp_path: Path,
    schedule: str,
    error: Exception,
    text: str,
) -> None:
    """A task whose run raises posts a notice with the exception's text, or its type name when it has none.

    A one-time task is also stored as failed, so it does not run again.
    """
    client = make_matrix_client_mock(user_id="@router:example.org")
    client.room_get_state_event.side_effect = joined_member_state
    client.room_put_state.return_value = nio.RoomPutStateResponse("$state", "!test:server")
    workflow = ScheduledWorkflow(
        created_by="@user:server",
        schedule_type=schedule,
        execute_at=datetime.now(UTC) - timedelta(seconds=1) if schedule == "once" else None,
        cron_schedule=CronSchedule(minute="0", hour="9", day="*", month="*", weekday="*")
        if schedule == "cron"
        else None,
        message="Check the queue",
        description="Queue check",
        room_id="!test:server",
        thread_id="$thread123",
    )
    occurrence = RecurringOccurrence(
        tmp_path / "checkpoint.json",
        _RecurringCheckpoint("workflow", datetime.now(UTC) - timedelta(seconds=1)),
    )

    task_id = "s1_aaaaaaaaaaaaaaa-_123456789012345_"
    record = _record(task_id, workflow)
    run_task = run_once_task if schedule == "once" else run_cron_task
    with (
        patch("mindroom.scheduling.runtime.get_scheduled_task", return_value=record),
        patch("mindroom.scheduling.executor.execute_scheduled_workflow", new=AsyncMock(side_effect=error)),
        patch("mindroom.scheduling.runtime.plan_recurring_occurrence", return_value=occurrence),
        patch("mindroom.scheduling.executor.send_scheduled_failure_notice", new=AsyncMock()) as failure_notice,
    ):
        await run_task(
            client,
            task_id,
            workflow,
            Config(),
            schedule_runtime_paths(tmp_path),
            make_conversation_reader_mock(),
        )

    failure_notice.assert_awaited_once()
    assert failure_notice.await_args.args[2].endswith(f"\nTask ID: `{task_id}`\nError: {text}")
    if schedule == "once":
        assert client.room_put_state.await_args.kwargs["content"]["status"] == "failed"


@pytest.mark.asyncio
async def test_run_cron_task_stops_when_cancelled_via_matrix_state() -> None:
    """Recurring tasks should stop without executing once state is cancelled."""
    client = AsyncMock()
    config = AsyncMock()
    workflow = ScheduledWorkflow(
        schedule_type="cron",
        cron_schedule=CronSchedule(minute="0", hour="9", day="*", month="*", weekday="*"),
        message="Recurring message",
        description="Recurring description",
        room_id="!test:server",
        thread_id="$thread123",
    )

    async def _fetch_task(*_args: object, **_kwargs: object) -> ScheduledTaskRecord:
        return _record("s1_task_cron_cancel_771d66cc1df34a5d", workflow, status="cancelled")

    with (
        patch("mindroom.scheduling.runtime.get_scheduled_task", side_effect=_fetch_task),
        patch(
            "mindroom.scheduling.executor.execute_scheduled_workflow",
            new=AsyncMock(return_value=ScheduledWorkflowOutcome(status="delivered")),
        ) as execute_mock,
    ):
        await run_cron_task(
            client,
            "s1_task_cron_cancel_771d66cc1df34a5d",
            workflow,
            config,
            _runtime_paths(),
            make_conversation_reader_mock(),
        )

    execute_mock.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("cancel", "expected"),
    [
        (
            partial(cancel_scheduled_task, task_id="s1_task100000000000_943be81e20336c53"),
            "✅ Cancelled task `s1_task100000000000_943be81e20336c53`",
        ),
        (cancel_all_scheduled_tasks, "✅ Cancelled 1 scheduled task(s)"),
    ],
    ids=["single", "all"],
)
async def test_scheduled_task_cancellation_persists_through_the_room_steward(
    tmp_path: Path,
    cancel: Callable[..., Awaitable[str]],
    expected: str,
) -> None:
    """Cancellation writes through the room's steward, not the asking client."""
    client = AsyncMock()
    client.room_put_state = AsyncMock(side_effect=_forbidden_state_write)
    room_state: dict[str, dict[str, Any]] = {}
    state_writers, router = _recording_state_writer(room_state)
    workflow = ScheduledWorkflow(
        schedule_type="once",
        created_by="@user:server",
        execute_at=datetime.now(UTC) + timedelta(minutes=5),
        message="cancel all",
        description="cancel all",
        room_id="!test:server",
        thread_id="$thread",
    )
    content = {
        "task_id": "s1_task100000000000_943be81e20336c53",
        "workflow": workflow.model_dump_json(),
        "status": "pending",
    }
    serve_room_schedule_state(
        client,
        "!test:server",
        [scheduled_task_state_event("s1_task100000000000_943be81e20336c53", content)],
    )

    with patch.object(state_writers, "cancel_runner") as cancel_runner:
        result = await cancel(
            client=client,
            room_id="!test:server",
            runtime_paths=schedule_runtime_paths(tmp_path),
            task_runtime=state_writers,
        )

    assert result == expected
    cancel_runner.assert_called_once_with("s1_task100000000000_943be81e20336c53")
    client.room_put_state.assert_not_awaited()
    router.room_put_state.assert_awaited_once()
    assert room_state["s1_task100000000000_943be81e20336c53"]["content"]["status"] == "cancelled"
    assert room_state["s1_task100000000000_943be81e20336c53"]["content"]["workflow"] == workflow.model_dump_json()


@pytest.mark.asyncio
async def test_cancel_scheduled_task_keeps_transient_state_read_retryable(tmp_path: Path) -> None:
    """A transient Matrix read failure must not become a terminal not-found result."""
    client = AsyncMock()
    serve_task_state_events(client)
    client.room_get_state_event.return_value = nio.RoomGetStateEventError(
        message="rate limited",
        status_code="M_LIMIT_EXCEEDED",
    )

    with pytest.raises(ScheduledTaskStateReadError, match="Failed to get scheduled task"):
        await cancel_scheduled_task(
            client=client,
            room_id="!test:server",
            task_id="s1_taskcancel000000_281bee8032cb9b71",
            runtime_paths=schedule_runtime_paths(tmp_path),
        )

    client.room_put_state.assert_not_awaited()


@pytest.mark.asyncio
async def test_cancel_all_scheduled_tasks(tmp_path: Path) -> None:
    """Test cancel_all_scheduled_tasks functionality."""
    # Create mock client
    client = AsyncMock()

    # Create workflows for testing
    workflow1 = ScheduledWorkflow(
        schedule_type="once",
        created_by="@user:server",
        execute_at=datetime.now(UTC) + timedelta(minutes=5),
        message="Test message 1",
        description="Test task 1",
        thread_id="$thread123",
        room_id="!test:server",
    )

    workflow2 = ScheduledWorkflow(
        schedule_type="once",
        created_by="@user:server",
        execute_at=datetime.now(UTC) + timedelta(minutes=10),
        message="Test message 2",
        description="Test task 2",
        thread_id="$thread456",
        room_id="!test:server",
    )

    serve_room_schedule_state(
        client,
        "!test:server",
        [
            scheduled_task_state_event(
                task_id,
                {
                    "task_id": task_id,
                    "workflow": workflow.model_dump_json(),
                    "status": status,
                    "created_at": datetime.now(UTC).isoformat(),
                },
            )
            for task_id, workflow, status in [
                ("s1_task100000000000_943be81e20336c53", workflow1, "pending"),
                ("s1_task200000000000_8f0bb9074424c864", workflow2, "pending"),
                ("s1_task300000000000_8e959441330190e3", workflow1, "cancelled"),  # Already cancelled
            ]
        ],
    )
    client.room_put_state = AsyncMock(
        return_value=nio.RoomPutStateResponse.from_dict({"event_id": "$event123"}, room_id="!test:server"),
    )

    result = await cancel_all_scheduled_tasks(
        client=client,
        room_id="!test:server",
        runtime_paths=schedule_runtime_paths(tmp_path),
    )

    # Should cancel 2 pending tasks (task3 is already cancelled)
    assert "✅ Cancelled 2 scheduled task(s)" in result

    # Verify room_put_state was called twice (once for each pending task)
    assert client.room_put_state.call_count == 2

    # Verify the calls were made with correct parameters
    calls = client.room_put_state.call_args_list
    expected_workflows = {
        "s1_task100000000000_943be81e20336c53": workflow1.model_dump_json(),
        "s1_task200000000000_8f0bb9074424c864": workflow2.model_dump_json(),
    }
    for call in calls:
        task_id = call.kwargs["content"]["task_id"]
        assert call.kwargs["state_key"] == schedule_address(task_id)[1]
        assert call.kwargs["room_id"] == "!test:server"
        assert call.kwargs["event_type"] == SCHEDULED_SLOT_EVENT_TYPE
        assert task_id in ["s1_task100000000000_943be81e20336c53", "s1_task200000000000_8f0bb9074424c864"]
        assert call.kwargs["content"]["status"] == "cancelled"
        assert call.kwargs["content"]["workflow"] == expected_workflows[task_id]
        assert "created_at" in call.kwargs["content"]


@pytest.mark.asyncio
async def test_slot_without_status_is_ignored_by_listing_and_cancel_all(tmp_path: Path) -> None:
    """A slot does not inherit the historical default for missing status."""
    client = AsyncMock()
    workflow = _pending_once_workflow()
    serve_room_schedule_state(
        client,
        "!test:server",
        [
            scheduled_task_state_event(
                "s1_statusless000000_a88e6957a29abca3",
                {"task_id": "s1_statusless000000_a88e6957a29abca3", "workflow": workflow.model_dump_json()},
            ),
        ],
    )
    client.room_put_state = AsyncMock(
        return_value=nio.RoomPutStateResponse.from_dict({"event_id": "$event123"}, room_id="!test:server"),
    )
    runtime_paths = schedule_runtime_paths(tmp_path)

    listed = await get_scheduled_tasks_for_room(client, "!test:server", runtime_paths)
    result = await cancel_all_scheduled_tasks(client=client, room_id="!test:server", runtime_paths=runtime_paths)

    assert not listed
    assert result == "No scheduled tasks to cancel."
    client.room_put_state.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("sender", "status"),
    [(SCHEDULE_WRITER_ID, "completed"), ("@someone:server", "pending")],
    ids=["finished", "rewritten_by_a_non_mindroom_account"],
)
async def test_cancel_all_scheduled_tasks_rereads_each_task_before_cancelling(
    tmp_path: Path,
    sender: str,
    status: str,
) -> None:
    """A task that stopped being a pending MindRoom task after the room snapshot is left alone."""
    client = make_matrix_client_mock(user_id=SCHEDULE_WRITER_ID)
    task_id = "s1_task100000000000_943be81e20336c53"
    workflow = ScheduledWorkflow(
        created_by="@user:server",
        schedule_type="once",
        execute_at=datetime.now(UTC) + timedelta(minutes=5),
        message="cancel all",
        description="cancel all",
        room_id="!test:server",
        thread_id="$thread",
    )
    content = {
        "task_id": task_id,
        "workflow": workflow.model_dump_json(),
        "status": "pending",
    }
    serve_full_room_state(
        client,
        "!test:server",
        [scheduled_task_state_event(task_id, content)],
    )
    client.room_get_state_event = AsyncMock(
        return_value=nio.RoomGetStateEventResponse(
            slot_content(task_id, {**content, "status": status}),
            *schedule_address(task_id),
            "!test:server",
        ),
    )
    serve_task_state_events(client, sender=sender)

    result = await cancel_all_scheduled_tasks(
        client=client,
        room_id="!test:server",
        runtime_paths=schedule_runtime_paths(tmp_path),
    )

    assert result == "No scheduled tasks to cancel."
    event_type, state_key = schedule_address(task_id)
    client.room_get_state_event.assert_awaited_once_with(
        room_id="!test:server",
        event_type=event_type,
        state_key=state_key,
    )
    client.room_put_state.assert_not_awaited()


@pytest.mark.asyncio
async def test_cancel_all_scheduled_tasks_cancels_only_scheduled_task_state(tmp_path: Path) -> None:
    """Other room state a MindRoom account wrote is never read or cancelled as a task, even when it looks pending."""
    client = make_matrix_client_mock(user_id=SCHEDULE_WRITER_ID)
    client.room_put_state = AsyncMock(
        return_value=nio.RoomPutStateResponse(event_id="$cancelled", room_id="!test:server"),
    )
    workflow = ScheduledWorkflow(
        created_by="@user:server",
        schedule_type="once",
        execute_at=datetime.now(UTC) + timedelta(minutes=5),
        message="cancel all",
        description="cancel all",
        room_id="!test:server",
        thread_id="$thread",
    )
    task = scheduled_task_state_event(
        "s1_task100000000000_943be81e20336c53",
        {
            "task_id": "s1_task100000000000_943be81e20336c53",
            "workflow": workflow.model_dump_json(),
            "status": "pending",
        },
    )
    other = {
        **scheduled_task_state_event("s1_other10000000000_0ef821e6aa54508c", {"status": "pending"}),
        "type": "com.mindroom.other",
    }
    serve_room_schedule_state(client, "!test:server", [task, other])

    result = await cancel_all_scheduled_tasks(
        client=client,
        room_id="!test:server",
        runtime_paths=schedule_runtime_paths(tmp_path),
    )

    assert result == "✅ Cancelled 1 scheduled task(s)"
    assert (
        client.room_put_state.await_args.kwargs["state_key"]
        == schedule_address("s1_task100000000000_943be81e20336c53")[1]
    )


@pytest.mark.asyncio
async def test_get_scheduled_tasks_for_room_skips_cancelled_without_workflow(tmp_path: Path) -> None:
    """Cancelled tasks must carry the same workflow payload as active tasks."""
    client = AsyncMock()
    event = scheduled_task_state_event("s1_old_cancelled000_ee6a45b5a5f87375", {"status": "cancelled"})
    serve_full_room_state(client, "!test:server", [event])

    tasks = await get_scheduled_tasks_for_room(
        client=client,
        room_id="!test:server",
        runtime_paths=schedule_runtime_paths(tmp_path),
        include_non_pending=True,
    )

    assert tasks == []


@pytest.mark.asyncio
async def test_pending_task_reads_never_parse_finished_tasks(tmp_path: Path) -> None:
    """A room keeps every finished task's state, so reads of its pending tasks skip the others before parsing them."""
    client = AsyncMock()
    stored = {"workflow": _pending_once_workflow().model_dump_json()}
    serve_full_room_state(
        client,
        "!test:server",
        [
            scheduled_task_state_event("s1_done000000000000_a4c3ed04a95a3da1", {**stored, "status": "completed"}),
            scheduled_task_state_event("s1_broken0000000000_f526795c95399cea", {**stored, "status": "failed"}),
            scheduled_task_state_event("s1_stopped000000000_8322e87d24582952", {**stored, "status": "cancelled"}),
            scheduled_task_state_event("s1_next000000000000_c6c1c9a9c8543f1e", {**stored, "status": "pending"}),
        ],
    )

    with patch.object(
        scheduling,
        "_parse_scheduled_task_record",
        wraps=scheduling._parse_scheduled_task_record,
    ) as parse:
        tasks = await get_scheduled_tasks_for_room(
            client=client,
            room_id="!test:server",
            runtime_paths=schedule_runtime_paths(tmp_path),
        )

    assert [task.task_id for task in tasks] == ["s1_next000000000000_c6c1c9a9c8543f1e"]
    assert [call.args[1] for call in parse.call_args_list] == ["s1_next000000000000_c6c1c9a9c8543f1e"]


@pytest.mark.asyncio
async def test_list_unresolved_legacy_tasks_without_exposing_them_to_restore(tmp_path: Path) -> None:
    """Only observational listing exposes blocked work and explains why it cannot be changed."""
    room_id = "!test:server"
    paths = schedule_runtime_paths(tmp_path)
    client = AsyncMock()
    serve_full_room_state(client, room_id, mixed_schedule_observation_events(room_id))

    with patch.object(
        scheduling,
        "_parse_scheduled_task_record",
        wraps=scheduling._parse_scheduled_task_record,
    ) as parse:
        result = await list_scheduled_tasks(client, room_id, paths, Config())

    assert parse.call_count == 3
    assert {call.args[1] for call in parse.call_args_list} == {
        "old-open",
        migrated_slot_id(room_id, "old-moved"),
        migrated_slot_id(room_id, "old-done"),
    }
    assert "`old-open`" in result
    assert "Upgrade pending" in result
    assert f"`{migrated_slot_id(room_id, 'old-moved')}`" in result
    assert result.count("•") == 2
    assert {task.task_id for task in task_records(room_id, client.room_get_state.return_value, paths)} == {
        migrated_slot_id(room_id, "old-moved"),
    }


def test_pending_schedule_thread_ids_excludes_new_threads_and_non_pending(tmp_path: Path) -> None:
    """Only pending schedules targeting an existing scope should suppress todo pokes."""

    def event(task_id: str, workflow: ScheduledWorkflow, *, status: str = "pending") -> dict[str, Any]:
        content = {"task_id": task_id, "workflow": workflow.model_dump_json(), "status": status}
        return scheduled_task_state_event(task_id, content)

    workflow_fields = {
        "schedule_type": "once",
        "execute_at": datetime.now(UTC) + timedelta(minutes=5),
        "message": "Continue work",
        "description": "Continue work",
        "room_id": "!test:server",
        "created_by": "@user:server",
    }
    state = nio.RoomGetStateResponse(
        [
            event("s1_thread0000000000_39200d1e8a8dbbb6", ScheduledWorkflow(**workflow_fields, thread_id="$thread")),
            event("s1_main000000000000_0d6e4079e36703eb", ScheduledWorkflow(**workflow_fields, thread_id="main")),
            event("s1_new0000000000000_11507a0e2f5e69d5", ScheduledWorkflow(**workflow_fields, new_thread=True)),
            event(
                "s1_cancelled0000000_8b47045eb7b8ca42",
                ScheduledWorkflow(**workflow_fields, thread_id="$cancelled"),
                status="cancelled",
            ),
        ],
        room_id="!test:server",
    )

    thread_ids = pending_schedule_thread_ids_from_state("!test:server", state, schedule_runtime_paths(tmp_path))

    assert thread_ids == frozenset({"$thread", None})


@pytest.mark.asyncio
async def test_get_scheduled_tasks_for_room_raises_when_room_state_cannot_be_read(tmp_path: Path) -> None:
    """A room whose state cannot be read must not look like a room without tasks."""
    client = AsyncMock()
    client.room_get_state = AsyncMock(
        return_value=nio.RoomGetStateError.from_dict(
            {"errcode": "M_FORBIDDEN", "error": "You are not in the room"},
            room_id="!test:server",
        ),
    )

    with pytest.raises(ScheduledTaskStateReadError, match="M_FORBIDDEN You are not in the room"):
        await get_scheduled_tasks_for_room(client, "!test:server", schedule_runtime_paths(tmp_path))


@pytest.mark.asyncio
async def test_get_scheduled_task_raises_on_transient_matrix_error(tmp_path: Path) -> None:
    """A transient checkpoint read failure must not look like an absent task."""
    client = AsyncMock()
    client.room_get_state_event.return_value = nio.RoomGetStateEventError.from_dict(
        {"errcode": "M_LIMIT_EXCEEDED", "error": "Slow down"},
        "!test:server",
    )
    serve_task_state_events(client)

    with pytest.raises(ScheduledTaskStateReadError, match="M_LIMIT_EXCEEDED Slow down"):
        await get_scheduled_task(
            client,
            "!test:server",
            "s1_task123000000000_e2a1849abd734128",
            schedule_runtime_paths(tmp_path),
        )


@pytest.mark.asyncio
async def test_cancel_all_scheduled_tasks_no_tasks(tmp_path: Path) -> None:
    """Test cancel_all_scheduled_tasks when no tasks exist."""
    # Create mock client
    client = AsyncMock()

    # Create empty response
    mock_response = nio.RoomGetStateResponse.from_dict(
        [],
        room_id="!test:server",
    )

    client.room_get_state = AsyncMock(return_value=mock_response)

    result = await cancel_all_scheduled_tasks(
        client=client,
        room_id="!test:server",
        runtime_paths=schedule_runtime_paths(tmp_path),
    )

    # Should indicate no tasks to cancel
    assert result == "No scheduled tasks to cancel."

    # Verify room_put_state was never called
    client.room_put_state.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("original_thread", "new_thread"),
    [(None, False), ("$original_thread", False), (None, True)],
)
async def test_threaded_schedule_edit_preserves_persisted_placement(
    tmp_path: Path,
    original_thread: str | None,
    new_thread: bool,
) -> None:
    """Editing the description must not move a saved schedule to the editing thread."""
    client = AsyncMock()
    serve_task_state_events(client)
    room_state: dict[str, dict[str, Any]] = {}
    state_writers, _router = _recording_state_writer(room_state)
    _serve_task_reads(client, room_state)
    runtime_paths = schedule_runtime_paths(tmp_path)
    config, ids = _assistant_config(runtime_paths)
    workflow = ScheduledWorkflow(
        schedule_type="once",
        execute_at=datetime.now(UTC) + timedelta(minutes=5),
        message="check the queue",
        description="Original description",
        room_id="!test:server",
        thread_id=original_thread,
        new_thread=new_thread,
        created_by="@alice:server",
    )
    await persist_scheduled_task_state(
        client=client,
        owner_id=SCHEDULE_WRITER_ID,
        room_id="!test:server",
        task_id="s1_task123000000000_e2a1849abd734128",
        workflow=workflow,
        writers=state_writers,
        config=Config(),
    )
    with patch(
        "mindroom.authorization.responder_candidate_entities_with_membership_refresh",
        return_value=[ids["assistant"]],
    ):
        result = await edit_scheduled_task(
            _scheduling_context(
                client=client,
                config=config,
                runtime_paths=runtime_paths,
                room=_matrix_room("!test:server"),
                scheduled_by="@alice:server",
                task_runtime=state_writers,
            ),
            task_id="s1_task123000000000_e2a1849abd734128",
            description="Updated description",
        )

    assert "Updated task" in result
    saved = await get_scheduled_task(client, "!test:server", "s1_task123000000000_e2a1849abd734128", runtime_paths)
    assert saved is not None
    assert saved.workflow.description == "Updated description"
    assert saved.workflow.execute_at == workflow.execute_at
    assert saved.workflow.thread_id == original_thread
    assert saved.workflow.new_thread is new_thread


@pytest.mark.asyncio
async def test_edit_scheduled_task_persists_through_the_room_steward_and_preserves_omitted_silent_mode(
    tmp_path: Path,
) -> None:
    """Editing preserves omitted fields, updates created_by, keeps owner_id, and writes through the room's steward."""
    client = AsyncMock()
    serve_task_state_events(client)
    client.room_put_state = AsyncMock(side_effect=_forbidden_state_write)
    room_state: dict[str, dict[str, Any]] = {}
    client.room_get_state = AsyncMock(side_effect=lambda room_id: _room_state_response(room_id, room_state))
    state_writers, router = _recording_state_writer(room_state)
    room = _matrix_room("!test:server")
    runtime_paths = schedule_runtime_paths(tmp_path)
    config, ids = _assistant_config(runtime_paths)
    existing_workflow = ScheduledWorkflow(
        schedule_type="once",
        execute_at=datetime.now(UTC) + timedelta(minutes=5),
        message="old message",
        description="old task",
        created_by="@alice:server",
        thread_id="$thread",
        room_id="!test:server",
        silent=True,
    )
    client.room_get_state_event = AsyncMock(
        return_value=nio.RoomGetStateEventResponse(
            content={
                "task_id": "s1_taskedit00000000_5d3fa95965d743f1",
                "workflow": existing_workflow.model_dump_json(),
                "status": "pending",
                "owner": "@mindroom_assistant:server",
                "revision": "original",
                "created_at": datetime(2026, 1, 1, 12, 0, tzinfo=UTC).isoformat(),
            },
            event_type=SCHEDULED_SLOT_EVENT_TYPE,
            state_key=schedule_address("s1_taskedit00000000_5d3fa95965d743f1")[1],
            room_id="!test:server",
        ),
    )

    with patch(
        "mindroom.authorization.responder_candidate_entities_with_membership_refresh",
        return_value=[ids["assistant"]],
    ):
        result = await edit_scheduled_task(
            _scheduling_context(
                client=client,
                config=config,
                runtime_paths=runtime_paths,
                room=room,
                scheduled_by="@bob:server",
                task_runtime=state_writers,
            ),
            task_id="s1_taskedit00000000_5d3fa95965d743f1",
            message="updated message",
            description="updated task",
            delay_seconds=600,
        )

    assert "✅ Updated task `s1_taskedit00000000_5d3fa95965d743f1`." in result
    router.room_put_state.assert_awaited_once()
    tasks = await get_scheduled_tasks_for_room(client=client, room_id="!test:server", runtime_paths=runtime_paths)
    assert [task.task_id for task in tasks] == ["s1_taskedit00000000_5d3fa95965d743f1"]
    assert tasks[0].workflow.message == "updated message"
    assert tasks[0].workflow.silent is True
    assert tasks[0].workflow.created_by == "@bob:server"
    assert tasks[0].owner_id == "@mindroom_assistant:server"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("argument", "value"),
    [("history_limit", 5), ("silent", True), ("model", "default")],
)
async def test_an_explicit_argument_alone_makes_an_edit(tmp_path: Path, argument: str, value: object) -> None:
    """Changing a single patch field writes an edit; an unchanged edit is rejected without writing."""
    client = AsyncMock()
    client.room_put_state = AsyncMock(return_value=nio.RoomPutStateResponse("$edited", "!test:server"))
    runtime_paths = schedule_runtime_paths(tmp_path)
    config, ids = _assistant_config(runtime_paths)
    stored = ScheduledWorkflow(
        schedule_type="once",
        execute_at=datetime.now(UTC) + timedelta(minutes=5),
        message="check logs",
        description="check logs",
        created_by="@alice:server",
        thread_id="$thread",
        room_id="!test:server",
    )
    serve_stored_task(
        client,
        "!test:server",
        "s1_taskedit00000000_5d3fa95965d743f1",
        {"task_id": "s1_taskedit00000000_5d3fa95965d743f1", "status": "pending", "workflow": stored.model_dump_json()},
    )

    with patch(
        "mindroom.authorization.responder_candidate_entities_with_membership_refresh",
        return_value=[ids["assistant"]],
    ):
        with pytest.raises(SchedulingError, match="No changes specified"):
            await edit_scheduled_task(
                _scheduling_context(
                    client=client,
                    config=config,
                    runtime_paths=runtime_paths,
                    room=_matrix_room("!test:server"),
                    scheduled_by="@bob:server",
                ),
                task_id="s1_taskedit00000000_5d3fa95965d743f1",
            )
        client.room_put_state.assert_not_awaited()

        result = await edit_scheduled_task(
            _scheduling_context(
                client=client,
                config=config,
                runtime_paths=runtime_paths,
                room=_matrix_room("!test:server"),
                scheduled_by="@alice:server",
            ),
            task_id="s1_taskedit00000000_5d3fa95965d743f1",
            **{argument: value},
        )

    assert "✅ Updated task `s1_taskedit00000000_5d3fa95965d743f1`." in result
    assert json.loads(client.room_put_state.await_args.kwargs["content"]["workflow"])[argument] == value


@pytest.mark.asyncio
async def test_save_edited_scheduled_task_preserves_created_at(tmp_path: Path) -> None:
    """Editing should keep created_at metadata from the original task."""
    client = AsyncMock()
    serve_task_state_events(client)
    client.room_put_state.return_value = nio.RoomPutStateResponse.from_dict(
        {"event_id": "$state"},
        room_id="!test:server",
    )
    created_at = datetime(2026, 1, 1, 12, 0, tzinfo=UTC)
    existing_workflow = ScheduledWorkflow(
        created_by="@user:server",
        schedule_type="once",
        execute_at=datetime(2026, 2, 1, 10, 0, tzinfo=UTC),
        message="original message",
        description="original description",
        thread_id="$thread1",
        room_id="!test:server",
    )
    updated_workflow = ScheduledWorkflow(
        created_by="@user:server",
        schedule_type="once",
        execute_at=datetime(2026, 2, 1, 11, 0, tzinfo=UTC),
        message="updated message",
        description="updated description",
        thread_id="$thread1",
        room_id="!test:server",
    )
    existing_task = ScheduledTaskRecord(
        task_id="s1_task123000000000_e2a1849abd734128",
        room_id="!test:server",
        status="pending",
        created_at=created_at,
        workflow=existing_workflow,
        revision="original",
        owner_id=SCHEDULE_WRITER_ID,
    )

    client.room_get_state_event.return_value = nio.RoomGetStateEventResponse(
        content={
            "status": "pending",
            "workflow": existing_task.workflow.model_dump_json(),
            "created_at": created_at.isoformat(),
            "task_id": existing_task.task_id,
            "revision": existing_task.revision,
            "owner": SCHEDULE_WRITER_ID,
        },
        event_type=SCHEDULED_SLOT_EVENT_TYPE,
        state_key=schedule_address("s1_task123000000000_e2a1849abd734128")[1],
        room_id="!test:server",
    )
    updated_task = await save_edited_scheduled_task(
        client=client,
        workflow=updated_workflow,
        existing_task=existing_task,
        runtime_paths=schedule_runtime_paths(tmp_path),
        config=Config(),
    )

    assert updated_task.created_at == created_at
    assert updated_task.workflow == updated_workflow
    client.room_put_state.assert_awaited_once()
    assert client.room_put_state.await_args.kwargs["content"]["created_at"] == created_at.isoformat()


@pytest.mark.asyncio
async def test_save_edited_scheduled_task_rejects_schedule_type_change(tmp_path: Path) -> None:
    """Editing should reject switching between once and cron schedule types."""
    client = AsyncMock()
    serve_task_state_events(client)
    existing_task = ScheduledTaskRecord(
        task_id="s1_task123000000000_e2a1849abd734128",
        room_id="!test:server",
        status="pending",
        created_at=datetime(2026, 1, 1, 12, 0, tzinfo=UTC),
        workflow=ScheduledWorkflow(
            schedule_type="once",
            execute_at=datetime(2026, 2, 1, 10, 0, tzinfo=UTC),
            message="original message",
            description="original description",
            thread_id="$thread1",
            room_id="!test:server",
        ),
    )
    updated_workflow = ScheduledWorkflow(
        schedule_type="cron",
        cron_schedule=CronSchedule(minute="0", hour="9", day="*", month="*", weekday="*"),
        message="updated message",
        description="updated description",
        thread_id="$thread1",
        room_id="!test:server",
    )

    with pytest.raises(SchedulingError, match="Changing schedule_type is not supported"):
        await save_edited_scheduled_task(
            client=client,
            workflow=updated_workflow,
            existing_task=existing_task,
            runtime_paths=schedule_runtime_paths(tmp_path),
            config=Config(),
        )

    client.room_put_state.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("new_thread", [False, True], ids=["current_scope", "new_thread"])
async def test_schedule_task_fails_when_sender_blocked_from_all_agents(new_thread: bool) -> None:
    """Scheduling, in the current scope or a new thread, fails with a user-facing reason when no agents are visible."""
    with (
        patch(
            "mindroom.authorization.responder_candidate_entities_with_membership_refresh",
            return_value=[],
        ),
        patch(
            "mindroom.scheduling.tasks._extract_mentioned_agents_from_text",
            return_value=[],
        ),
        pytest.raises(SchedulingError) as exc_info,
    ):
        await schedule_task(
            _scheduling_context(config=Config(), room_id="!test:server", scheduled_by="@blocked:server"),
            message="check logs",
            delay_seconds=300,
            new_thread=new_thread,
        )

    assert str(exc_info.value) == "No agents or teams in this room are allowed to reply to you."


@pytest.mark.asyncio
async def test_persist_scheduled_task_state_raises_on_matrix_error() -> None:
    """Schedule persistence must fail when Matrix rejects the state write."""
    client = make_matrix_client_mock(user_id=SCHEDULE_WRITER_ID)
    client.room_put_state.return_value = nio.RoomPutStateError("forbidden", "M_FORBIDDEN")

    workflow = ScheduledWorkflow(
        schedule_type="once",
        execute_at=datetime.now(UTC) + timedelta(minutes=5),
        message="check logs",
        description="check logs",
        room_id="!test:server",
    )

    with pytest.raises(SchedulingError, match=r"^I need moderator rights in this room to save schedules\.$"):
        await persist_scheduled_task_state(
            client=client,
            owner_id=SCHEDULE_WRITER_ID,
            room_id="!test:server",
            task_id="s1_task123400000000_1f711f38dbc63dfb",
            workflow=workflow,
            config=Config(),
        )


@pytest.mark.asyncio
async def test_a_status_write_describes_a_task_without_a_timezone_in_the_current_global_one() -> None:
    """A runner's status write keeps a legacy task's recurring description in the timezone the config has now."""
    client = make_matrix_client_mock(user_id="@mindroom_router:server")
    client.room_put_state.return_value = nio.RoomPutStateResponse.from_dict(
        {"event_id": "$state"},
        room_id="!test:server",
    )
    workflow = ScheduledWorkflow(
        created_by="@user:server",
        schedule_type="cron",
        cron_schedule=CronSchedule(minute="0", hour="0", month="1"),
        message="check logs",
        description="check logs",
        room_id="!test:server",
    )
    writers = scheduled_task_runtime(_runtime_paths(), scheduling_bot(client), config=Config(timezone="Asia/Tokyo"))

    await scheduling_runtime._save_task_status(
        client,
        _record("s1_taskcron00000000_1ea24eb6a3e1ca3c", workflow),
        "failed",
        writers=writers,
    )

    content = client.room_put_state.await_args.kwargs["content"]
    assert (content["status"], content["cron_description"]) == ("failed", "At 09:00, only in January (Asia/Tokyo)")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("agent_level", "agent_writes"),
    [(100, True), (0, False), (None, False)],
    ids=["agent-may-write", "agent-under-powered", "agent-not-joined"],
)
async def test_task_state_is_written_by_the_room_steward_or_refused_for_lack_of_power(
    agent_level: int | None,
    agent_writes: bool,
) -> None:
    """A runner's status lands through the running bot with the most power, and its refusal asks for moderator rights."""
    router_client = make_matrix_client_mock(user_id="@mindroom_router:server")
    router_client.room_put_state = AsyncMock(side_effect=_forbidden_state_write)
    router_room = _matrix_room("!test:server")
    router_room.power_levels.defaults.state_default = 50
    router_client.rooms["!test:server"] = router_room
    agent_client = make_matrix_client_mock(user_id="@mindroom_general:server")
    agent_client.room_put_state.return_value = nio.RoomPutStateResponse.from_dict(
        {"event_id": "$state"},
        room_id="!test:server",
    )
    if not agent_writes:
        agent_client.room_put_state = AsyncMock(side_effect=_forbidden_state_write)
    agent_client.rooms = {}
    if agent_level is not None:
        agent_room = _matrix_room("!test:server")
        agent_room.power_levels.defaults.state_default = 50
        agent_room.power_levels.users[agent_client.user_id] = agent_level
        agent_client.rooms["!test:server"] = agent_room
    writers = scheduled_task_runtime(
        _runtime_paths(),
        scheduling_bot(router_client),
        scheduling_bot(agent_client, agent_name="general"),
        config=Config(),
    )
    record = _record("s1_taskdone00000000_d6245cc35dedd8bf", _pending_once_workflow())

    async def save() -> None:
        await scheduling_runtime._save_task_status(
            client=router_client,
            task=record,
            status="completed",
            writers=writers,
        )

    if agent_writes:
        await save()
        assert (
            agent_client.room_put_state.await_args.kwargs["state_key"]
            == schedule_address("s1_taskdone00000000_d6245cc35dedd8bf")[1]
        )
        assert agent_client.room_put_state.await_args.kwargs["content"]["status"] == "completed"
        router_client.room_put_state.assert_not_awaited()
    else:
        with pytest.raises(SchedulingError, match=r"^I need moderator rights in this room to save schedules\.$"):
            await save()
        # One account tries: the agent where it is joined, which outranks the router by Matrix ID at equal power.
        attempts = agent_client.room_put_state.await_count + router_client.room_put_state.await_count
        assert (attempts, agent_client.room_put_state.await_count) == (1, int(agent_level is not None))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("task_timezone", "expected"),
    [(None, "At 09:00, only in January (Asia/Tokyo)"), ("Europe/London", "At 00:00, only in January (Europe/London)")],
)
async def test_persist_scheduled_task_state_includes_cron_description(task_timezone: str | None, expected: str) -> None:
    """Matrix state describes a recurring schedule in the task's own timezone, else the global one."""
    client = AsyncMock()
    client.room_put_state.return_value = nio.RoomPutStateResponse.from_dict(
        {"event_id": "$state"},
        room_id="!test:server",
    )
    workflow = ScheduledWorkflow(
        schedule_type="cron",
        cron_schedule=CronSchedule(minute="0", hour="0", month="1"),
        message="check logs",
        description="check logs",
        room_id="!test:server",
        timezone=task_timezone,
    )

    await persist_scheduled_task_state(
        client=client,
        owner_id=SCHEDULE_WRITER_ID,
        room_id="!test:server",
        task_id="s1_task123400000000_1f711f38dbc63dfb",
        workflow=workflow,
        config=Config(timezone="Asia/Tokyo"),
    )

    content = client.room_put_state.await_args.kwargs["content"]
    assert content["cron_description"] == expected


@pytest.mark.asyncio
async def test_persist_scheduled_task_state_omits_cron_description_for_one_time_task() -> None:
    """One-time state must not expose a stale or contradictory cron description."""
    client = AsyncMock()
    client.room_put_state.return_value = nio.RoomPutStateResponse.from_dict(
        {"event_id": "$state"},
        room_id="!test:server",
    )
    workflow = ScheduledWorkflow(
        schedule_type="once",
        execute_at=datetime.now(UTC) + timedelta(minutes=5),
        cron_schedule=CronSchedule(minute="0", hour="9"),
        message="check logs",
        description="check logs",
        room_id="!test:server",
    )

    await persist_scheduled_task_state(
        client=client,
        owner_id=SCHEDULE_WRITER_ID,
        room_id="!test:server",
        task_id="s1_task123400000000_1f711f38dbc63dfb",
        workflow=workflow,
        config=Config(),
    )

    content = client.room_put_state.await_args.kwargs["content"]
    assert content["cron_description"] is None


@pytest.mark.asyncio
async def test_schedule_task_persists_through_the_room_steward(tmp_path: Path) -> None:
    """Scheduling persists through the room's steward while the asking bot remains the task's owner."""
    client = make_matrix_client_mock(user_id="@mindroom_assistant:server")
    serve_task_state_events(client)
    client.room_put_state = AsyncMock(side_effect=_forbidden_state_write)
    room_state: dict[str, dict[str, Any]] = {}
    client.room_get_state = AsyncMock(side_effect=lambda room_id: _room_state_response(room_id, room_state))
    _serve_task_reads(client, room_state)
    state_writers, router = _recording_state_writer(room_state)
    room = _matrix_room("!test:server")
    runtime_paths = schedule_runtime_paths(tmp_path)
    config, ids = _assistant_config(runtime_paths)

    with (
        patch(
            "mindroom.authorization.responder_candidate_entities_with_membership_refresh",
            return_value=[ids["assistant"]],
        ),
        patch("mindroom.scheduling.tasks._extract_mentioned_agents_from_text", return_value=[]),
        patch.object(ScheduledTaskRuntime, "start_new_task") as start,
    ):
        message = await schedule_task(
            _scheduling_context(
                client=client,
                config=config,
                runtime_paths=runtime_paths,
                room=room,
                thread_id="$thread",
                scheduled_by="@alice:server",
                task_runtime=state_writers,
            ),
            message="check logs",
            delay_seconds=300,
            new_thread=False,
        )

    assert "✅ Scheduled" in message
    assert "**Delivery:** Current room/thread scope" in message
    router.room_put_state.assert_awaited_once()
    [persisted] = await get_scheduled_tasks_for_room(client=client, room_id="!test:server", runtime_paths=runtime_paths)
    assert f"**Task ID:** `{persisted.task_id}`" in message
    assert persisted.workflow.created_by == "@alice:server"
    assert persisted.workflow.room_id == "!test:server"
    assert persisted.workflow.thread_id == "$thread"
    assert persisted.workflow.new_thread is False
    assert persisted.workflow.description == "check logs"
    assert persisted.owner_id == client.user_id
    assert start.call_args.kwargs["owner_id"] == client.user_id
    listed = await list_scheduled_tasks(
        client=client,
        room_id="!test:server",
        runtime_paths=runtime_paths,
        thread_id="$thread",
        config=config,
    )
    assert f"`{persisted.task_id}`" in listed


@pytest.mark.asyncio
async def test_schedule_task_persists_zero_history_limit(tmp_path: Path) -> None:
    """history_limit=0 persists and renders as History: none."""
    client = make_matrix_client_mock(user_id="@mindroom_assistant:server")
    serve_full_room_state(client, "!test:server")
    serve_empty_schedule_slots(client)
    client.room_put_state.return_value = nio.RoomPutStateResponse.from_dict(
        {"event_id": "$state"},
        room_id="!test:server",
    )
    room = _matrix_room("!test:server")
    runtime_paths = schedule_runtime_paths(tmp_path)
    config, ids = _assistant_config(runtime_paths)

    with (
        patch(
            "mindroom.authorization.responder_candidate_entities_with_membership_refresh",
            return_value=[ids["assistant"]],
        ),
        patch("mindroom.scheduling.tasks._extract_mentioned_agents_from_text", return_value=[]),
        patch.object(ScheduledTaskRuntime, "start_new_task"),
    ):
        message = await schedule_task(
            _scheduling_context(
                client=client,
                config=config,
                runtime_paths=runtime_paths,
                room=room,
                thread_id="$thread",
                scheduled_by="@alice:server",
            ),
            message="poll the queue",
            description="Queue poller",
            cron="*/25 * * * *",
            history_limit=0,
            new_thread=False,
        )

    content = client.room_put_state.await_args.kwargs["content"]
    task_id = content["task_id"]
    assert f"**Task ID:** `{task_id}`" in message
    assert "**History:** none" in message
    persisted = json.loads(content["workflow"])
    assert persisted["history_limit"] == 0
    assert persisted["cron_timezone"] == "UTC"


@pytest.mark.asyncio
@pytest.mark.parametrize("invalid_history_limit", [-1, True, 1.5, "5"])
async def test_schedule_task_rejects_invalid_history_limit(
    invalid_history_limit: object,
) -> None:
    """An invalid history_limit fails fast."""
    with pytest.raises(SchedulingError) as exc_info:
        await schedule_task(
            _scheduling_context(config=Config(), room_id="!test:server", scheduled_by="@user:server"),
            message="check logs",
            delay_seconds=300,
            new_thread=False,
            history_limit=cast("int", invalid_history_limit),
        )

    assert str(exc_info.value) == "history_limit must be a non-negative integer."


@pytest.mark.asyncio
async def test_schedule_task_where_the_runtime_names_no_steward_fails_without_writing(tmp_path: Path) -> None:
    """With no running bot joined to the room, scheduling fails unstarted, and the asking client does not write."""
    client = make_matrix_client_mock(user_id=SCHEDULE_WRITER_ID)
    serve_empty_schedule_slots(client)
    client.room_put_state.return_value = nio.RoomPutStateResponse("$state", "!test:server")
    room = _matrix_room("!test:server")
    runtime_paths = schedule_runtime_paths(tmp_path)
    config, ids = _assistant_config(runtime_paths)

    with (
        patch(
            "mindroom.authorization.responder_candidate_entities_with_membership_refresh",
            return_value=[ids["assistant"]],
        ),
        patch("mindroom.scheduling.tasks._extract_mentioned_agents_from_text", return_value=[]),
        patch.object(ScheduledTaskRuntime, "start_new_task") as start_task,
        pytest.raises(SchedulingError) as exc_info,
    ):
        await schedule_task(
            _scheduling_context(
                client=client,
                config=config,
                runtime_paths=runtime_paths,
                room=room,
                thread_id="$thread",
                scheduled_by="@alice:server",
                task_runtime=scheduled_task_runtime(runtime_paths, config=config),
            ),
            message="check logs",
            delay_seconds=300,
            new_thread=False,
        )

    message = str(exc_info.value)
    assert message == "Failed to schedule: I need moderator rights in this room to save schedules."
    assert isinstance(exc_info.value.__cause__, ScheduledTaskStateRefusedError)
    start_task.assert_not_called()
    client.room_put_state.assert_not_awaited()


@pytest.mark.asyncio
async def test_steward_write_failure_that_is_not_about_power_gives_no_moderator_advice() -> None:
    """A raised write by the room's steward is a failure to retry, not a lack of power."""
    client = make_matrix_client_mock(user_id=SCHEDULE_WRITER_ID)
    client.room_put_state = AsyncMock(side_effect=_forbidden_state_write)
    writer = make_matrix_client_mock(user_id="@mindroom_general:server")
    room = _matrix_room("!test:server")
    room.power_levels.users[writer.user_id] = 100
    writer.rooms = {"!test:server": room}
    writer.room_put_state = AsyncMock(side_effect=RuntimeError("writer unavailable"))
    writers = scheduled_task_runtime(_runtime_paths(), scheduling_bot(writer, agent_name="general"), config=Config())

    with pytest.raises(SchedulingError, match="Failed to persist") as exc_info:
        await scheduling.put_schedule_state(
            client=client,
            room_id="!test:server",
            address=schedule_address("s1_taskfail00000000_9275ceb352e369a8"),
            content={},
            writers=writers,
        )

    message = str(exc_info.value)
    assert message.endswith("RuntimeError: writer unavailable.")
    assert "moderator rights" not in message
    client.room_put_state.assert_not_awaited()


@pytest.mark.asyncio
async def test_schedule_task_fails_when_active_write_returns_unexpected_response(tmp_path: Path) -> None:
    """Scheduling must require a positive Matrix state-write response before returning success."""
    client = make_matrix_client_mock(user_id=SCHEDULE_WRITER_ID)
    serve_empty_schedule_slots(client)
    client.room_put_state = AsyncMock(return_value=None)
    room = _matrix_room("!test:server")
    runtime_paths = schedule_runtime_paths(tmp_path)
    config, ids = _assistant_config(runtime_paths)

    with (
        patch(
            "mindroom.authorization.responder_candidate_entities_with_membership_refresh",
            return_value=[ids["assistant"]],
        ),
        patch("mindroom.scheduling.tasks._extract_mentioned_agents_from_text", return_value=[]),
        patch.object(ScheduledTaskRuntime, "start_new_task") as start_task,
        pytest.raises(SchedulingError) as exc_info,
    ):
        await schedule_task(
            _scheduling_context(
                client=client,
                config=config,
                runtime_paths=runtime_paths,
                room=room,
                thread_id="$thread",
                scheduled_by="@alice:server",
                task_runtime=scheduled_task_runtime(runtime_paths, scheduling_bot(client), config=config),
            ),
            message="check logs",
            delay_seconds=300,
            new_thread=False,
        )

    message = str(exc_info.value)
    assert message.startswith("Failed to schedule: ")
    assert "Failed to persist schedule state" in message
    start_task.assert_not_called()


@pytest.mark.asyncio
async def test_schedule_task_uses_configured_room_boundary_without_membership_refresh(tmp_path: Path) -> None:
    """Configured schedule rooms should use the static responder boundary without membership refresh."""
    client = make_matrix_client_mock(user_id="@mindroom_assistant:server")
    serve_full_room_state(client, "!test:server")
    serve_empty_schedule_slots(client)
    room = _matrix_room("!test:server", members_synced=False)
    runtime_paths = schedule_runtime_paths(tmp_path)
    config = bind_runtime_paths(
        Config(
            agents={
                "assistant": AgentConfig(
                    display_name="Assistant",
                    role="Test assistant",
                    rooms=["!test:server"],
                ),
            },
            models={"default": ModelConfig(provider="openai", id="test-model")},
        ),
        runtime_paths,
    )
    persist_entity_accounts(
        config,
        runtime_paths,
        usernames={"router": "mindroom_router_oldns", "assistant": "mindroom_assistant_oldns"},
    )
    room.add_member(f"@mindroom_router_oldns:{config.get_domain(runtime_paths)}", "Router", None)
    context = _scheduling_context(
        client=client,
        config=config,
        runtime_paths=runtime_paths,
        room=room,
        scheduled_by=f"@alice:{config.get_domain(runtime_paths)}",
    )
    client.joined_members.return_value = nio.JoinedMembersResponse.from_dict(
        {
            "joined": {
                f"@mindroom_router_oldns:{config.get_domain(runtime_paths)}": {"display_name": "Router"},
                f"@mindroom_assistant_oldns:{config.get_domain(runtime_paths)}": {"display_name": "Assistant"},
            },
        },
        room_id="!test:server",
    )

    with (
        patch("mindroom.scheduling.tasks._extract_mentioned_agents_from_text", return_value=[]),
        patch("mindroom.scheduling.tasks.persist_scheduled_task_state", new=AsyncMock(return_value=None)) as persist,
    ):
        message = await schedule_task(
            context,
            message="check logs",
            delay_seconds=300,
            new_thread=False,
        )

    assert f"**Task ID:** `{persist.await_args.args[2]}`" in message
    assert "Scheduled" in message
    client.joined_members.assert_not_awaited()


@pytest.mark.asyncio
async def test_schedule_task_rejects_mentions_outside_room_responders_in_thread(tmp_path: Path) -> None:
    """Thread-scoped schedules reject mentioning a configured entity not permitted in the room."""
    client = AsyncMock()
    room = _matrix_room("!test:server")
    runtime_paths = schedule_runtime_paths(tmp_path)
    config = bind_runtime_paths(
        Config(
            agents={
                "assistant": AgentConfig(display_name="Assistant", role="Test assistant"),
                "writer": AgentConfig(display_name="Writer", role="Test writer"),
            },
            models={"default": ModelConfig(provider="openai", id="test-model")},
        ),
        runtime_paths,
    )
    ids = entity_ids(
        config,
        runtime_paths,
        usernames={"assistant": "actual_assistant", "writer": "actual_writer"},
    )

    with (
        patch(
            "mindroom.authorization.responder_candidate_entities_with_membership_refresh",
            new=AsyncMock(return_value=[ids["assistant"]]),
        ),
        patch("mindroom.scheduling.tasks.persist_scheduled_task_state", new=AsyncMock()) as save_task,
    ):
        context = _scheduling_context(
            client=client,
            config=config,
            runtime_paths=runtime_paths,
            room=room,
            thread_id="$thread",
            scheduled_by="@alice:localhost",
        )
        with pytest.raises(SchedulingError) as exc_info:
            await schedule_task(
                context,
                message="@writer check logs",
                delay_seconds=300,
                new_thread=False,
            )

    message = str(exc_info.value)
    assert message.startswith("Failed to schedule: ")
    assert "@writer is not available in this room" in message
    save_task.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("model_override", "history_limit"),
    [(None, 5), ("cheap", None), ("cheap", 5)],
    ids=["history-only", "model-only", "model-and-history"],
)
async def test_schedule_persists_model_and_history_limit_and_edits_model(
    tmp_path: Path,
    model_override: str | None,
    history_limit: int | None,
) -> None:
    """Per-schedule model and history limits persist on creation and edit cleanly (empty model clears)."""
    client = make_matrix_client_mock(user_id="@mindroom_assistant:server")
    serve_task_state_events(client)
    client.room_put_state = AsyncMock(side_effect=_forbidden_state_write)
    room_state: dict[str, dict[str, Any]] = {}
    client.room_get_state = AsyncMock(side_effect=lambda room_id: _room_state_response(room_id, room_state))
    _serve_task_reads(client, room_state)
    state_writers, _router = _recording_state_writer(room_state)
    room = _matrix_room("!test:server")
    runtime_paths = schedule_runtime_paths(tmp_path)
    config = bind_runtime_paths(
        Config(
            agents={"assistant": AgentConfig(display_name="Assistant", role="Test assistant")},
            models={name: ModelConfig(provider="openai", id=f"{name}-model") for name in ("default", "cheap")},
        ),
        runtime_paths,
    )
    ids = entity_ids(config, runtime_paths)

    with (
        patch(
            "mindroom.authorization.responder_candidate_entities_with_membership_refresh",
            return_value=[ids["assistant"]],
        ),
        patch("mindroom.scheduling.tasks._extract_mentioned_agents_from_text", return_value=[]),
        patch.object(ScheduledTaskRuntime, "start_new_task"),
    ):
        message = await schedule_task(
            _scheduling_context(
                client=client,
                config=config,
                runtime_paths=runtime_paths,
                room=room,
                thread_id="$thread",
                scheduled_by="@alice:server",
                task_runtime=state_writers,
            ),
            message="poll the queue",
            description="Queue poller",
            cron="*/25 * * * *",
            history_limit=history_limit,
            silent=True,
            model=model_override,
            new_thread=False,
        )

    assert ("**History:** last 5 messages" in message) is (history_limit is not None)
    assert "**Mode:** Silent" in message
    [task] = await get_scheduled_tasks_for_room(client=client, room_id="!test:server", runtime_paths=runtime_paths)
    assert f"**Task ID:** `{task.task_id}`" in message
    assert task.workflow.model == model_override
    assert task.workflow.history_limit == history_limit
    assert task.workflow.silent is True
    listed = await list_scheduled_tasks(
        client=client,
        room_id="!test:server",
        runtime_paths=runtime_paths,
        thread_id="$thread",
        config=config,
    )
    assert ("History: last 5 messages" in listed) is (history_limit is not None)
    assert "Mode: Silent" in listed
    if model_override is None:
        return

    assert f"**Model:** {model_override}" in message
    assert f"Model: {model_override}" in listed
    assert build_edited_scheduled_workflow(task.workflow, "!test:server", message="new task").model == model_override

    with (
        patch(
            "mindroom.authorization.responder_candidate_entities_with_membership_refresh",
            return_value=[ids["assistant"]],
        ),
        patch("mindroom.scheduling.tasks._extract_mentioned_agents_from_text", return_value=[]),
    ):
        for idx, (model, expected) in enumerate([(None, model_override), ("default", "default"), ("", None)]):
            result = await edit_scheduled_task(
                _scheduling_context(
                    client=client,
                    config=config,
                    runtime_paths=runtime_paths,
                    room=room,
                    scheduled_by="@alice:server",
                    task_runtime=state_writers,
                ),
                task_id=task.task_id,
                message=f"poll the queue {idx}",
                model=model,
            )
            assert "Updated task" in result
            stored = await get_scheduled_tasks_for_room(
                client=client,
                room_id="!test:server",
                runtime_paths=runtime_paths,
            )
            assert stored[0].workflow.model == expected


@pytest.mark.asyncio
async def test_schedule_rejects_unknown_model() -> None:
    """An unknown model must fail before writing schedule state."""
    with pytest.raises(SchedulingError) as exc_info:
        await schedule_task(
            _scheduling_context(config=Config(), room_id="!test:server", scheduled_by="@user:server"),
            message="check logs",
            cron="0 * * * *",
            new_thread=False,
            model="missing-model",
        )
    assert str(exc_info.value).startswith("Unknown model: missing-model.")


def _freeze_scheduling_clock(monkeypatch: pytest.MonkeyPatch, now: datetime) -> None:
    """Pin ``mindroom.scheduling.tasks.datetime.now`` to ``now`` so fixed-date tests never expire."""
    frozen = type(
        "_FrozenDateTime",
        (datetime,),
        {"now": staticmethod(lambda tz=None: now if tz is None else now.astimezone(tz))},
    )
    monkeypatch.setattr(scheduling, "datetime", frozen)


def _timezone_test_config(runtime_paths: RuntimePaths) -> Config:
    """An install in Los Angeles with one agent, atlas, set to Amsterdam."""
    return bind_runtime_paths(
        Config(
            timezone="America/Los_Angeles",
            agents={"atlas": AgentConfig(display_name="Atlas", role="Test assistant", timezone="Europe/Amsterdam")},
            models={"default": ModelConfig(provider="openai", id="test-model")},
        ),
        runtime_paths,
    )


@pytest.mark.asyncio
async def test_a_task_an_agent_schedules_is_parsed_stored_and_shown_in_its_timezone(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The agent's timezone interprets naive execute_at, is stored on the task, and describes the task afterwards."""
    _freeze_scheduling_clock(monkeypatch, datetime(2026, 11, 24, 12, 0, tzinfo=UTC))
    client = make_matrix_client_mock(user_id="@mindroom_assistant:server")
    serve_empty_schedule_slots(client)
    client.room_put_state = AsyncMock(side_effect=_forbidden_state_write)
    room_state: dict[str, dict[str, Any]] = {}
    client.room_get_state = AsyncMock(side_effect=lambda room_id: _room_state_response(room_id, room_state))
    runtime_paths = schedule_runtime_paths(tmp_path)
    config = _timezone_test_config(runtime_paths)
    ids = entity_ids(config, runtime_paths)

    with (
        patch(
            "mindroom.authorization.responder_candidate_entities_with_membership_refresh",
            return_value=[ids["atlas"]],
        ),
        patch("mindroom.scheduling.tasks._extract_mentioned_agents_from_text", return_value=[]),
        patch.object(ScheduledTaskRuntime, "start_new_task"),
    ):
        message = await schedule_task(
            _scheduling_context(
                client=client,
                config=config,
                runtime_paths=runtime_paths,
                room=_matrix_room("!test:server"),
                thread_id="$thread",
                scheduled_by="@alice:server",
                task_runtime=_recording_state_writer(room_state)[0],
                agent_name="atlas",
            ),
            message="@atlas check the deploy",
            description="Deploy check",
            execute_at="2027-01-15T09:00:00",
            new_thread=False,
        )

    assert "Scheduled for 2027-01-15 09:00 CET" in message
    [task] = await get_scheduled_tasks_for_room(client=client, room_id="!test:server", runtime_paths=runtime_paths)
    assert f"**Task ID:** `{task.task_id}`" in message
    assert task.workflow.execute_at == datetime(2027, 1, 15, 8, 0, tzinfo=UTC)
    assert task.workflow.timezone == "Europe/Amsterdam"
    assert scheduled_task_timezone(task.workflow, config) == "Europe/Amsterdam"
    listed = await list_scheduled_tasks(
        client=client,
        room_id="!test:server",
        runtime_paths=runtime_paths,
        thread_id="$thread",
        config=config,
    )
    assert "2027-01-15 09:00 CET" in listed


@pytest.mark.asyncio
async def test_a_stored_task_without_a_timezone_keeps_the_global_timezone(tmp_path: Path) -> None:
    """A task stored without a timezone is shown in the global timezone and keeps timezone=None on non-cron edits."""
    client = AsyncMock()
    serve_task_state_events(client)
    client.room_put_state = AsyncMock(side_effect=_forbidden_state_write)
    runtime_paths = schedule_runtime_paths(tmp_path)
    config = _timezone_test_config(runtime_paths)
    ids = entity_ids(config, runtime_paths)
    stored_workflow = ScheduledWorkflow(
        schedule_type="cron",
        cron_schedule=CronSchedule(minute="0", hour="17"),
        message="@atlas post the standup",
        description="Standup",
        created_by="@alice:server",
        thread_id="$thread",
        room_id="!test:server",
    ).model_dump(mode="json", exclude={"timezone"})
    content = {
        "task_id": "s1_task123400000000_1f711f38dbc63dfb",
        "status": "pending",
        "workflow": json.dumps(stored_workflow),
    }
    room_state: dict[str, dict[str, Any]] = {
        "s1_task123400000000_1f711f38dbc63dfb": scheduled_task_state_event(
            "s1_task123400000000_1f711f38dbc63dfb",
            content,
        ),
    }
    client.room_get_state = AsyncMock(side_effect=lambda room_id: _room_state_response(room_id, room_state))
    _serve_task_reads(client, room_state)
    [legacy_task] = await get_scheduled_tasks_for_room(
        client=client,
        room_id="!test:server",
        runtime_paths=runtime_paths,
    )

    assert legacy_task.workflow.timezone is None
    assert legacy_task.workflow.cron_timezone is None
    assert scheduled_task_timezone(legacy_task.workflow, config) == "America/Los_Angeles"
    # 17:00 UTC is 09:00 in Los Angeles in winter and 10:00 in summer, never the 18:00 or 19:00 of Amsterdam.
    assert (
        legacy_task.workflow.cron_description(
            scheduled_task_timezone(legacy_task.workflow, config),
            datetime(2027, 1, 15, tzinfo=UTC),
        )
        == "At 09:00 (America/Los_Angeles)"
    )

    with (
        patch(
            "mindroom.authorization.responder_candidate_entities_with_membership_refresh",
            return_value=[ids["atlas"]],
        ),
        patch("mindroom.scheduling.tasks._extract_mentioned_agents_from_text", return_value=[]),
    ):
        result = await edit_scheduled_task(
            _scheduling_context(
                client=client,
                config=config,
                runtime_paths=runtime_paths,
                room=_matrix_room("!test:server"),
                scheduled_by="@alice:server",
                task_runtime=_recording_state_writer(room_state)[0],
                agent_name="atlas",
            ),
            task_id="s1_task123400000000_1f711f38dbc63dfb",
            description="Standup at 9",
        )

    assert "Updated task" in result
    [edited_task] = await get_scheduled_tasks_for_room(
        client=client,
        room_id="!test:server",
        runtime_paths=runtime_paths,
    )
    assert edited_task.workflow.timezone is None
    assert edited_task.workflow.cron_timezone is None


@pytest.mark.asyncio
async def test_recurring_task_listing_names_each_tasks_timezone(tmp_path: Path) -> None:
    """Two daily 09:00 tasks in different zones fire hours apart, so every line names its zone, the global one too.

    An agent whose own timezone differs from the global one reads the same listing, so no zone goes unnamed.
    """
    kolkata_task = ScheduledWorkflow(
        schedule_type="cron",
        cron_schedule=CronSchedule(minute="30", hour="3"),
        message="Kolkata standup",
        description="Kolkata standup",
        created_by="@alice:server",
        room_id="!test:server",
        timezone="Asia/Kolkata",
    )
    global_task = ScheduledWorkflow(
        schedule_type="cron",
        cron_schedule=CronSchedule(minute="0", hour="0"),
        message="Global standup",
        description="Global standup",
        created_by="@alice:server",
        room_id="!test:server",
    )
    local_task = ScheduledWorkflow(
        schedule_type="cron",
        cron_schedule=CronSchedule(minute="0", hour="9"),
        message="LA standup",
        description="LA standup",
        created_by="@alice:server",
        room_id="!test:server",
        timezone="America/Los_Angeles",
        cron_timezone="America/Los_Angeles",
    )
    client = AsyncMock()
    serve_full_room_state(
        client,
        "!test:server",
        [
            scheduled_task_state_event(task_id, {"workflow": workflow.model_dump_json(), "status": "pending"})
            for task_id, workflow in [
                ("s1_kolkata000000000_6689106ca7922c30", kolkata_task),
                ("s1_global0000000000_8001c27439650c5c", global_task),
                ("s1_local_la00000000_de3a443e0adc8b5c", local_task),
            ]
        ],
    )

    listed = await list_scheduled_tasks(
        client=client,
        room_id="!test:server",
        runtime_paths=schedule_runtime_paths(tmp_path),
        config=Config(timezone="Asia/Tokyo"),
    )

    assert "• `s1_kolkata000000000_6689106ca7922c30` - At 09:00 (Asia/Kolkata)\n" in listed
    assert "• `s1_global0000000000_8001c27439650c5c` - At 09:00 (Asia/Tokyo)\n" in listed
    assert "• `s1_local_la00000000_de3a443e0adc8b5c` - At 09:00 (America/Los_Angeles)\n" in listed


@pytest.mark.asyncio
async def test_a_task_keeps_the_message_its_scheduling_reply_answered(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The answered message is stored on the task, kept out of the JSON schema, and kept when the task is edited."""
    _freeze_scheduling_clock(monkeypatch, datetime(2026, 11, 24, 12, 0, tzinfo=UTC))
    assert "source_event_id" not in ScheduledWorkflow.model_json_schema()["properties"]
    client = make_matrix_client_mock(user_id="@mindroom_assistant:server")
    serve_task_state_events(client)
    client.room_put_state = AsyncMock(side_effect=_forbidden_state_write)
    room_state: dict[str, dict[str, Any]] = {}
    client.room_get_state = AsyncMock(side_effect=lambda room_id: _room_state_response(room_id, room_state))
    _serve_task_reads(client, room_state)
    runtime_paths = schedule_runtime_paths(tmp_path)
    config = _timezone_test_config(runtime_paths)
    ids = entity_ids(config, runtime_paths)

    def make_context(*, thread_id: str | None = None, source_event_id: str | None = None) -> ToolRuntimeContext:
        return _scheduling_context(
            client=client,
            config=config,
            runtime_paths=runtime_paths,
            room=_matrix_room("!test:server"),
            thread_id=thread_id,
            scheduled_by="@alice:server",
            task_runtime=_recording_state_writer(room_state)[0],
            agent_name="atlas",
            source_event_id=source_event_id,
        )

    with (
        patch(
            "mindroom.authorization.responder_candidate_entities_with_membership_refresh",
            return_value=[ids["atlas"]],
        ),
        patch("mindroom.scheduling.tasks._extract_mentioned_agents_from_text", return_value=[]),
        patch.object(ScheduledTaskRuntime, "start_new_task"),
    ):
        await schedule_task(
            make_context(thread_id="$thread", source_event_id="$answered"),
            message="@atlas check the deploy",
            description="Deploy check",
            execute_at="2027-01-15T08:00:00Z",
            new_thread=False,
        )
        [task] = await get_scheduled_tasks_for_room(client=client, room_id="!test:server", runtime_paths=runtime_paths)
        assert task.workflow.source_event_id == "$answered"
        await edit_scheduled_task(
            make_context(),
            task_id=task.task_id,
            description="Deploy check at 10",
        )

    [edited] = await get_scheduled_tasks_for_room(client=client, room_id="!test:server", runtime_paths=runtime_paths)
    assert edited.workflow.description == "Deploy check at 10"
    assert edited.workflow.source_event_id == "$answered"


@pytest.mark.asyncio
async def test_schedule_task_validates_structured_timing_and_dst_inputs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Structured schedule_task validates message, mutual exclusion, ISO execute_at/DST, delay_seconds, cron, and tz."""
    _freeze_scheduling_clock(monkeypatch, datetime(2026, 11, 24, 12, 0, tzinfo=UTC))
    client = make_matrix_client_mock(user_id="@mindroom_assistant:server")
    serve_full_room_state(client, "!test:server")
    serve_empty_schedule_slots(client)
    client.room_put_state = AsyncMock(return_value=nio.RoomPutStateResponse("$state", "!test:server"))
    runtime_paths = schedule_runtime_paths(tmp_path)
    config, ids = _assistant_config(runtime_paths)
    ctx = _scheduling_context(
        client=client,
        config=config,
        runtime_paths=runtime_paths,
        room=_matrix_room("!test:server"),
        scheduled_by="@alice:server",
    )

    # Empty message
    with pytest.raises(SchedulingError, match="message cannot be empty"):
        await schedule_task(
            ctx,
            message="   ",
            delay_seconds=60,
            new_thread=False,
        )

    # Zero or multiple timing parameters
    for timing_kwargs in [
        {},
        {"execute_at": "2027-01-15T09:00:00Z", "delay_seconds": 60},
        {"delay_seconds": 60, "cron": "0 9 * * *"},
        {"execute_at": "2027-01-15T09:00:00Z", "cron": "0 9 * * *"},
    ]:
        with pytest.raises(SchedulingError, match="Provide exactly one of execute_at, delay_seconds, or cron"):
            await schedule_task(
                ctx,
                message="ping",
                new_thread=False,
                **timing_kwargs,
            )

    # Invalid timezone
    with pytest.raises(SchedulingError, match="Unknown timezone"):
        await schedule_task(
            ctx,
            message="ping",
            delay_seconds=60,
            timezone="Not/A_Zone",
            new_thread=False,
        )

    # execute_at rejections: date-only, past, DST spring-forward gap, DST fall-back fold
    for bad_execute_at, tz, match in [
        ("2027-01-15", "UTC", "time component"),
        ("2020-01-01T00:00:00Z", "UTC", "in the future"),
        ("2027-03-14T02:30:00", "America/Los_Angeles", "explicit UTC offset"),
        ("2027-11-07T01:30:00", "America/Los_Angeles", "explicit UTC offset"),
    ]:
        with pytest.raises(SchedulingError, match=match):
            await schedule_task(
                ctx,
                message="ping",
                execute_at=bad_execute_at,
                timezone=tz,
                new_thread=False,
            )

    # delay_seconds rejections: <= 0, bool, overflow
    for bad_delay, match in [
        (0, "positive integer"),
        (-10, "positive integer"),
        (True, "positive integer"),
        (10**20, "too large"),
    ]:
        with pytest.raises(SchedulingError, match=match):
            await schedule_task(
                ctx,
                message="ping",
                delay_seconds=bad_delay,
                new_thread=False,
            )

    # cron rejections: field count != 5 and unreachable date
    for bad_cron in ["0 9 * *", "0 0 9 * * *", "0 0 31 2 *"]:
        with pytest.raises(SchedulingError, match="Invalid cron expression"):
            await schedule_task(
                ctx,
                message="ping",
                cron=bad_cron,
                timezone="America/Los_Angeles",
                new_thread=False,
            )

    # Offset-aware DST fold timestamp succeeds and converts to UTC while keeping task_timezone.
    with patch(
        "mindroom.authorization.responder_candidate_entities_with_membership_refresh",
        return_value=[ids["assistant"]],
    ):
        await schedule_task(
            ctx,
            message="Fall-back ping",
            execute_at="2027-11-07T01:30:00-08:00",
            timezone="America/Los_Angeles",
            new_thread=False,
        )
    persisted = ScheduledWorkflow.model_validate_json(client.room_put_state.await_args.kwargs["content"]["workflow"])
    assert persisted.execute_at == datetime(2027, 11, 7, 9, 30, tzinfo=UTC)
    assert persisted.timezone == "America/Los_Angeles"
    assert persisted.cron_timezone is None

    # Space-separated ISO 8601 datetime with a time component is also accepted.
    with patch(
        "mindroom.authorization.responder_candidate_entities_with_membership_refresh",
        return_value=[ids["assistant"]],
    ):
        await schedule_task(
            ctx,
            message="Space ping",
            execute_at="2027-01-15 09:00:00",
            timezone="America/Los_Angeles",
            new_thread=False,
        )
    space_persisted = ScheduledWorkflow.model_validate_json(
        client.room_put_state.await_args.kwargs["content"]["workflow"],
    )
    assert space_persisted.execute_at == datetime(2027, 1, 15, 17, 0, tzinfo=UTC)


@pytest.mark.asyncio
async def test_edit_scheduled_task_enforces_cron_timezone_type_and_history_invariants(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Tool edits enforce cron timezone migration rules, type immutability, history clear conflicts, and mention checks."""
    _freeze_scheduling_clock(monkeypatch, datetime(2026, 11, 24, 12, 0, tzinfo=UTC))
    client = AsyncMock()
    serve_task_state_events(client)
    room_state: dict[str, dict[str, Any]] = {}
    state_writers, _router = _recording_state_writer(room_state)
    _serve_task_reads(client, room_state)
    runtime_paths = schedule_runtime_paths(tmp_path)
    config = bind_runtime_paths(
        Config(
            timezone="America/Los_Angeles",
            agents={
                "assistant": AgentConfig(display_name="Assistant", role="Assistant"),
                "other": AgentConfig(display_name="Other", role="Other"),
            },
            models={"default": ModelConfig(provider="openai", id="test-model")},
        ),
        runtime_paths,
    )
    ids = entity_ids(config, runtime_paths)

    ctx = _scheduling_context(
        client=client,
        config=config,
        runtime_paths=runtime_paths,
        room=_matrix_room("!test:server"),
        scheduled_by="@alice:server",
        task_runtime=state_writers,
    )

    legacy_cron = ScheduledWorkflow(
        schedule_type="cron",
        cron_schedule=CronSchedule(minute="0", hour="17"),
        message="standup",
        description="standup",
        created_by="@alice:server",
        room_id="!test:server",
        timezone="America/Los_Angeles",
        cron_timezone=None,
    )
    once_task = ScheduledWorkflow(
        schedule_type="once",
        execute_at=datetime(2027, 6, 1, 12, 0, tzinfo=UTC),
        message="once reminder",
        description="once reminder",
        created_by="@alice:server",
        room_id="!test:server",
        timezone="UTC",
        history_limit=3,
    )
    for task_id, wf in [
        ("s1_legacy1000000000_b54c8da7ba366af8", legacy_cron),
        ("s1_once100000000000_e129b7ef636b25a5", once_task),
    ]:
        await persist_scheduled_task_state(
            client=client,
            owner_id=SCHEDULE_WRITER_ID,
            room_id="!test:server",
            task_id=task_id,
            workflow=wf,
            writers=state_writers,
            config=config,
        )

    with patch(
        "mindroom.authorization.responder_candidate_entities_with_membership_refresh",
        return_value=[ids["assistant"]],
    ):
        # 1. history_limit + clear_history_limit conflict
        with pytest.raises(SchedulingError, match="Cannot set both history_limit and clear_history_limit"):
            await edit_scheduled_task(
                ctx,
                task_id="s1_once100000000000_e129b7ef636b25a5",
                history_limit=5,
                clear_history_limit=True,
            )

        # 2. Type immutability (cron on once, execute_at/delay_seconds on cron, >1 timing param)
        with pytest.raises(SchedulingError, match="cron_expression is only valid for cron schedules"):
            await edit_scheduled_task(
                ctx,
                task_id="s1_once100000000000_e129b7ef636b25a5",
                cron="0 9 * * *",
            )
        with pytest.raises(SchedulingError, match="Cannot set execute_at or delay_seconds on a cron schedule"):
            await edit_scheduled_task(
                ctx,
                task_id="s1_legacy1000000000_b54c8da7ba366af8",
                delay_seconds=60,
            )
        with pytest.raises(SchedulingError, match="Provide at most one"):
            await edit_scheduled_task(
                ctx,
                task_id="s1_once100000000000_e129b7ef636b25a5",
                execute_at="2027-06-02T12:00:00Z",
                delay_seconds=60,
            )

        # 3. Updating timezone on a legacy UTC cron without cron fails closed
        with pytest.raises(SchedulingError, match="legacy UTC cron schedule without also passing `cron`"):
            await edit_scheduled_task(
                ctx,
                task_id="s1_legacy1000000000_b54c8da7ba366af8",
                timezone="Europe/Berlin",
            )

        # 4. Passing cron upgrades legacy UTC cron to local-time cron in task timezone
        await edit_scheduled_task(
            ctx,
            task_id="s1_legacy1000000000_b54c8da7ba366af8",
            cron="0 9 * * *",
        )
        upgraded = await get_scheduled_task(
            client,
            "!test:server",
            "s1_legacy1000000000_b54c8da7ba366af8",
            runtime_paths,
        )
        assert upgraded is not None
        assert upgraded.workflow.timezone == "America/Los_Angeles"
        assert upgraded.workflow.cron_timezone == "America/Los_Angeles"

        # 5. Once local-time, updating timezone alone updates both timezone and cron_timezone
        await edit_scheduled_task(
            ctx,
            task_id="s1_legacy1000000000_b54c8da7ba366af8",
            timezone="Europe/Berlin",
        )
        moved = await get_scheduled_task(client, "!test:server", "s1_legacy1000000000_b54c8da7ba366af8", runtime_paths)
        assert moved is not None
        assert moved.workflow.timezone == "Europe/Berlin"
        assert moved.workflow.cron_timezone == "Europe/Berlin"

        # 6. Cron-only tool edit preserves an existing cron_timezone distinct from timezone and leaves timezone untouched
        split_tz_cron = ScheduledWorkflow(
            schedule_type="cron",
            cron_schedule=CronSchedule(minute="0", hour="9"),
            message="la standup",
            description="la standup",
            created_by="@alice:server",
            room_id="!test:server",
            timezone="America/Los_Angeles",
            cron_timezone="Europe/Berlin",
        )
        await persist_scheduled_task_state(
            client=client,
            owner_id=SCHEDULE_WRITER_ID,
            room_id="!test:server",
            task_id="s1_api_tz1000000000_631815d76e450c12",
            workflow=split_tz_cron,
            writers=state_writers,
            config=config,
        )
        await edit_scheduled_task(
            ctx,
            task_id="s1_api_tz1000000000_631815d76e450c12",
            cron="0 10 * * *",
        )
        after_tool_edit = await get_scheduled_task(
            client,
            "!test:server",
            "s1_api_tz1000000000_631815d76e450c12",
            runtime_paths,
        )
        assert after_tool_edit is not None
        assert after_tool_edit.workflow.cron_timezone == "Europe/Berlin"
        assert after_tool_edit.workflow.timezone == "America/Los_Angeles"
        assert after_tool_edit.workflow.cron_schedule == CronSchedule(minute="0", hour="10")

        # 7. Mention validation rejects mentioning an unavailable agent on edit
        with pytest.raises(SchedulingError, match="not available in this room"):
            await edit_scheduled_task(
                ctx,
                task_id="s1_once100000000000_e129b7ef636b25a5",
                message="@other do this",
            )
