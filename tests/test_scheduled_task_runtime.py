"""The scheduled-task runtime owns every runner and gates each runner's use of its owner's live bot."""

from __future__ import annotations

import asyncio
import json
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any
from unittest.mock import AsyncMock, patch

import nio
import pytest
from structlog.testing import capture_logs

from mindroom.config.agent import AgentConfig
from mindroom.config.main import Config
from mindroom.matrix_content_keys import (
    SCHEDULED_SLOT_EVENT_TYPE,
    SCHEDULED_TASK_EVENT_TYPE,
    SCHEDULED_TASK_EVENT_TYPES,
)
from mindroom.orchestration.entity_fleet import _FleetShutdown
from mindroom.orchestrator import _MultiAgentOrchestrator
from mindroom.scheduling import runtime as scheduling_runtime
from mindroom.scheduling.errors import ScheduledTaskStateRefusedError
from mindroom.scheduling.executor import ScheduledWorkflowOutcome
from mindroom.scheduling.slots import migrated_slot_id, schedule_address
from mindroom.scheduling.tasks import (
    ScheduledTaskRecord,
    ScheduledWorkflow,
    cancel_all_scheduled_tasks,
    cancel_scheduled_task,
    get_scheduled_task,
    persist_scheduled_task_state,
    save_edited_scheduled_task,
    scheduled_task_state_lock,
)
from tests.runtime_fixture_helpers import make_matrix_client_mock
from tests.scheduling_helpers import (
    LEGACY_TASK_ID,
    ROOM_ID,
    TASK_ID,
    SharedRoom,
    config_and_ids,
    delivered_workflow,
    fleet_runtime,
    hold_writes,
    make_workflow,
    persist_schedule_writer,
    restore_schedules,
    save_task,
    scheduling_bot,
)
from tests.support.config_reload import install_bots, orchestrator_runtime_paths

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Iterator
    from pathlib import Path

    from mindroom.bot import AgentBot
    from mindroom.scheduling.runtime import ScheduledTaskRuntime

_SLOT_ID = "s1_abc_defghijklmno_ABC_DEFGHIJKLMNO"


@pytest.fixture(autouse=True)
def _fast_owner_poll(monkeypatch: pytest.MonkeyPatch) -> None:
    """Let a waiting runner notice its owner again within one loop turn."""
    monkeypatch.setattr(scheduling_runtime, "_OWNER_POLL_INTERVAL_SECONDS", 0)


def _record(workflow: ScheduledWorkflow) -> ScheduledTaskRecord:
    return ScheduledTaskRecord(TASK_ID, ROOM_ID, "pending", None, workflow)


async def _wait_forever(*_args: object, **_kwargs: object) -> None:
    await asyncio.Event().wait()


@contextmanager
def _owner_polls(runtime: ScheduledTaskRuntime) -> Iterator[asyncio.Event]:
    """Yield an event that is set each time a runner looks for its owner's live bot."""
    polled = asyncio.Event()
    ready_bot = runtime._ready_bot

    def observed_ready_bot(entity_name: str) -> AgentBot | None:
        polled.set()
        return ready_bot(entity_name)

    with patch.object(runtime, "_ready_bot", side_effect=observed_ready_bot):
        yield polled


def _stopped(bot: AgentBot) -> AgentBot:
    bot.running = False
    bot.first_sync_complete = False
    return bot


@pytest.mark.asyncio
async def test_runner_waits_through_its_owners_restart_and_fires_once_on_the_new_client(tmp_path: Path) -> None:
    """A DM reminder whose agent restarts fires once, through the replacement's client, never the closed one."""
    config, runtime_paths, _ids = config_and_ids(tmp_path)
    old_bot = _stopped(scheduling_bot(make_matrix_client_mock(user_id="@general:localhost"), agent_name="general"))
    bots = {"general": old_bot}
    runtime = fleet_runtime(runtime_paths, config, bots)
    workflow = make_workflow()

    with (
        _owner_polls(runtime) as owner_polled,
        patch("mindroom.scheduling.runtime._get_pending_task_record", new=AsyncMock(return_value=_record(workflow))),
        patch("mindroom.scheduling.runtime._scheduled_task_creator_is_joined", new=AsyncMock(return_value=True)),
        patch(
            "mindroom.scheduling.executor.execute_scheduled_workflow",
            new=AsyncMock(return_value=ScheduledWorkflowOutcome(status="delivered")),
        ) as execute,
        patch("mindroom.scheduling.runtime._save_task_status", new=AsyncMock()) as save_status,
    ):
        assert runtime._start_runner("general", TASK_ID, workflow)
        _runner, task = runtime._runners[TASK_ID]
        await owner_polled.wait()
        execute.assert_not_awaited()
        new_bot = scheduling_bot(make_matrix_client_mock(user_id="@general:localhost"), agent_name="general")
        bots["general"] = new_bot
        await task

    execute.assert_awaited_once()
    assert execute.await_args.args[0] is new_bot.client
    assert save_status.await_args.args[0] is new_bot.client
    assert save_status.await_args.args[2] == "completed"


@pytest.mark.asyncio
@pytest.mark.parametrize("missing", ["first_sync_complete", "running"])
async def test_overdue_task_waits_until_its_owner_runs_and_finished_its_first_sync(
    tmp_path: Path,
    missing: str,
) -> None:
    """A task restored before its owner synced, or while it is not running, fires only once both hold."""
    config, runtime_paths, _ids = config_and_ids(tmp_path)
    bot = scheduling_bot(make_matrix_client_mock(user_id="@general:localhost"), agent_name="general")
    setattr(bot, missing, False)
    runtime = fleet_runtime(runtime_paths, config, {"general": bot})
    workflow = make_workflow()

    with (
        _owner_polls(runtime) as owner_polled,
        patch("mindroom.scheduling.runtime._get_pending_task_record", new=AsyncMock(return_value=_record(workflow))),
        patch("mindroom.scheduling.runtime._scheduled_task_creator_is_joined", new=AsyncMock(return_value=True)),
        patch(
            "mindroom.scheduling.executor.execute_scheduled_workflow",
            new=AsyncMock(return_value=ScheduledWorkflowOutcome(status="delivered")),
        ) as execute,
        patch("mindroom.scheduling.runtime._save_task_status", new=AsyncMock()),
    ):
        assert runtime._start_runner("general", TASK_ID, workflow)
        _runner, task = runtime._runners[TASK_ID]
        await owner_polled.wait()
        execute.assert_not_awaited()
        setattr(bot, missing, True)
        await task

    execute.assert_awaited_once()


@pytest.mark.asyncio
async def test_release_fences_the_owner_then_waits_for_its_in_flight_operation(tmp_path: Path) -> None:
    """A stopping owner admits no new operation, and its stop waits until the operation in flight ends."""
    config, runtime_paths, _ids = config_and_ids(tmp_path)
    bot = scheduling_bot(make_matrix_client_mock(user_id="@general:localhost"), agent_name="general")
    runtime = fleet_runtime(runtime_paths, config, {"general": bot})
    operation_started = asyncio.Event()
    finish_operation = asyncio.Event()

    async def in_flight_operation() -> None:
        async with runtime.operation("general"):
            operation_started.set()
            await finish_operation.wait()

    operation = asyncio.create_task(in_flight_operation())
    await operation_started.wait()
    release = asyncio.create_task(runtime.release({"general"}))
    await asyncio.sleep(0)

    assert runtime._ready_bot("general") is None
    assert bot in runtime._fenced
    assert not release.done()
    finish_operation.set()
    await release
    await operation


@pytest.mark.asyncio
async def test_release_stops_waiting_at_its_bound(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """An operation that outlives the stop budget does not hold the owner's stop."""
    config, runtime_paths, _ids = config_and_ids(tmp_path)
    monkeypatch.setattr(scheduling_runtime, "SYNC_SHUTDOWN_PREPARATION_TIMEOUT_SECONDS", 0.01)
    bot = scheduling_bot(make_matrix_client_mock(user_id="@general:localhost"), agent_name="general")
    runtime = fleet_runtime(runtime_paths, config, {"general": bot})
    operation_started = asyncio.Event()
    finish_operation = asyncio.Event()

    async def stuck_operation() -> None:
        async with runtime.operation("general"):
            operation_started.set()
            await finish_operation.wait()

    operation = asyncio.create_task(stuck_operation())
    await operation_started.wait()

    await runtime.release({"general"})

    assert not operation.done()
    finish_operation.set()
    await operation


@pytest.mark.asyncio
async def test_one_time_send_failed_during_its_owners_stop_is_saved_failed_and_never_resent(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A one-time trigger the executor failed while its owner stopped is marked failed once the owner runs again."""
    config, runtime_paths, _ids = config_and_ids(tmp_path)
    monkeypatch.setattr(scheduling_runtime, "SYNC_SHUTDOWN_PREPARATION_TIMEOUT_SECONDS", 0.01)
    old_bot = scheduling_bot(make_matrix_client_mock(user_id="@general:localhost"), agent_name="general")
    bots = {"general": old_bot}
    runtime = fleet_runtime(runtime_paths, config, bots)
    workflow = make_workflow()
    send_started = asyncio.Event()
    client_closed = asyncio.Event()

    async def send_cut_off(*_args: object, **_kwargs: object) -> ScheduledWorkflowOutcome:
        send_started.set()
        await client_closed.wait()
        return ScheduledWorkflowOutcome(status="failed", failure_reason="client closed")

    with (
        patch("mindroom.scheduling.runtime._get_pending_task_record", new=AsyncMock(return_value=_record(workflow))),
        patch("mindroom.scheduling.runtime._scheduled_task_creator_is_joined", new=AsyncMock(return_value=True)),
        patch(
            "mindroom.scheduling.executor.execute_scheduled_workflow",
            new=AsyncMock(side_effect=send_cut_off),
        ) as send,
        patch("mindroom.scheduling.runtime._save_task_status", new=AsyncMock()) as save_status,
    ):
        assert runtime._start_runner("general", TASK_ID, workflow)
        _runner, task = runtime._runners[TASK_ID]
        await send_started.wait()
        await runtime.release({"general"})
        bots["general"] = new_bot = scheduling_bot(
            make_matrix_client_mock(user_id="@general:localhost"),
            agent_name="general",
        )
        client_closed.set()
        await task

    send.assert_awaited_once()
    save_status.assert_awaited_once()
    assert save_status.await_args.args[0] is new_bot.client
    assert save_status.await_args.args[2] == "failed"


@pytest.mark.asyncio
async def test_one_time_retry_keeps_its_armed_approval_for_the_replacement_send(tmp_path: Path) -> None:
    """A one-time send its owner's stop cut off runs again with its approval still armed, then completes."""
    config, runtime_paths, _ids = config_and_ids(tmp_path)
    bot = scheduling_bot(make_matrix_client_mock(user_id="@general:localhost"), agent_name="general")
    runtime = fleet_runtime(runtime_paths, config, {"general": bot})
    workflow = make_workflow().model_copy(update={"pre_approved_call": True})
    outcomes = [ScheduledWorkflowOutcome(status="retry"), ScheduledWorkflowOutcome(status="delivered")]

    with (
        patch("mindroom.scheduling.runtime._get_pending_task_record", new=AsyncMock(return_value=_record(workflow))),
        patch("mindroom.scheduling.runtime._scheduled_task_creator_is_joined", new=AsyncMock(return_value=True)),
        patch("mindroom.scheduling.runtime._arm_scheduled_call", new=AsyncMock(return_value="armed")),
        patch("mindroom.scheduling.runtime._withdraw_unsent_scheduled_call", new=AsyncMock()) as withdraw,
        patch("mindroom.scheduling.executor.execute_scheduled_workflow", new=AsyncMock(side_effect=outcomes)) as send,
        patch("mindroom.scheduling.runtime._save_task_status", new=AsyncMock()) as save_status,
    ):
        await scheduling_runtime._TaskRunner(runtime, "general", ROOM_ID, TASK_ID).run_once(workflow)

    assert send.await_count == 2
    withdraw.assert_not_awaited()
    assert save_status.await_args.args[2] == "completed"


@pytest.mark.asyncio
async def test_status_write_cut_off_by_its_owners_stop_is_written_again_by_the_replacement(tmp_path: Path) -> None:
    """After a send, only the status write repeats when the owner's stop closed its client under it."""
    config, runtime_paths, _ids = config_and_ids(tmp_path)
    old_bot = scheduling_bot(make_matrix_client_mock(user_id="@general:localhost"), agent_name="general")
    bots = {"general": old_bot}
    runtime = fleet_runtime(runtime_paths, config, bots)
    new_bot = scheduling_bot(make_matrix_client_mock(user_id="@general:localhost"), agent_name="general")
    writers: list[object] = []

    async def write_status(client: object, *_args: object, **_kwargs: object) -> None:
        writers.append(client)
        if client is old_bot.client:
            runtime._fenced.add(old_bot)
            bots["general"] = new_bot
            msg = "client closed"
            raise RuntimeError(msg)

    record = _record(make_workflow())
    with (
        patch("mindroom.scheduling.runtime._save_task_status", new=AsyncMock(side_effect=write_status)),
        # The retry finds the task as the runner settled it.
        patch("mindroom.scheduling.runtime._get_pending_task_record", new=AsyncMock(return_value=record)),
    ):
        await scheduling_runtime._TaskRunner(runtime, "general", ROOM_ID, TASK_ID)._save_status(record, "completed")

    assert writers == [old_bot.client, new_bot.client]


def _pending_record(workflow: ScheduledWorkflow) -> Callable[..., Awaitable[ScheduledTaskRecord]]:
    async def read(_client: object, _room_id: str, task_id: str, _paths: object) -> ScheduledTaskRecord:
        return ScheduledTaskRecord(task_id, ROOM_ID, "pending", None, workflow)

    return read


@pytest.mark.asyncio
async def test_removed_agent_fails_each_task_it_runs_and_says_so_where_it_posts(tmp_path: Path) -> None:
    """A removed agent's tasks are never handed to another bot; each one it runs is failed with a notice."""
    config, runtime_paths, ids = config_and_ids(tmp_path)
    removed_bot = scheduling_bot(make_matrix_client_mock(user_id=ids["general"]), agent_name="general")
    router_bot = scheduling_bot(make_matrix_client_mock(user_id=ids["router"]))
    runtime = fleet_runtime(runtime_paths, config, {"general": removed_bot, "router": router_bot})
    workflow = make_workflow(due=False)

    with patch.object(scheduling_runtime._TaskRunner, "run_once", _wait_forever):
        assert runtime._start_runner("general", TASK_ID, workflow)
        assert runtime._start_runner("router", "router_task", workflow)
    _runner, removed_task = runtime._runners[TASK_ID]

    with (
        patch("mindroom.scheduling.runtime._get_pending_task_record", new=_pending_record(workflow)),
        patch("mindroom.scheduling.runtime._save_task_status", new=AsyncMock()) as save_status,
        patch("mindroom.scheduling.executor.send_scheduled_failure_notice", new=AsyncMock()) as notice,
    ):
        await runtime.fail_removed({"general"})

    assert removed_task.cancelled()
    assert list(runtime._runners) == ["router_task"]
    save_status.assert_awaited_once()
    assert save_status.await_args.args[0] is removed_bot.client
    assert save_status.await_args.args[1].task_id == TASK_ID
    assert save_status.await_args.args[2] == "failed"
    notice.assert_awaited_once()
    assert notice.await_args.args[0] is removed_bot.client
    assert notice.await_args.args[1].resolved_thread_id == "$thread"
    assert "❌ Schedule failed because its agent was removed: " in notice.await_args.args[2]
    await runtime.stop()


@pytest.mark.asyncio
async def test_removed_agent_alone_in_its_room_stores_its_own_tasks_failure_while_it_stops(tmp_path: Path) -> None:
    """A removed agent is fenced before its tasks are failed, and still writes that failure where it is the steward."""
    config, runtime_paths, ids = config_and_ids(tmp_path)
    room = SharedRoom({ids["general"]: 100})
    removed_bot = scheduling_bot(room.client(ids["general"]), agent_name="general")
    runtime = fleet_runtime(runtime_paths, config, {"general": removed_bot})
    workflow = make_workflow(due=False)
    await save_task(runtime, removed_bot.client, workflow)

    with (
        patch.object(scheduling_runtime._TaskRunner, "run_once", _wait_forever),
        patch("mindroom.scheduling.executor.send_scheduled_failure_notice", new=AsyncMock()) as notice,
    ):
        runtime.start_new_task(TASK_ID, workflow, owner_id=ids["general"])
        await runtime.release({"general"})
        await runtime.fail_removed({"general"})

    assert room.task()["content"]["status"] == "failed"
    notice.assert_awaited_once()


@pytest.mark.asyncio
async def test_removed_agent_can_settle_its_slot_through_a_steward_removed_in_the_same_batch(tmp_path: Path) -> None:
    """A departing steward can settle another departing bot's slot without taking over its task or notice."""
    config, runtime_paths, ids = config_and_ids(tmp_path, "general", "helper")
    room = SharedRoom({ids["general"]: 50, ids["helper"]: 100})
    room._put(
        "m.room.power_levels",
        "",
        {"users": room.members, "state_default": 50, "events": {SCHEDULED_SLOT_EVENT_TYPE: 100}},
        ids["helper"],
    )
    owner = scheduling_bot(room.client(ids["general"]), agent_name="general")
    steward = scheduling_bot(room.client(ids["helper"]), agent_name="helper")
    runtime = fleet_runtime(runtime_paths, config, {"general": owner, "helper": steward})
    await persist_scheduled_task_state(
        owner.client,
        ScheduledTaskRecord(_SLOT_ID, ROOM_ID, "pending", None, make_workflow(due=False), owner_id=ids["general"]),
        config=config,
        writers=runtime,
    )
    assert room.task(_SLOT_ID)["sender"] == ids["helper"]

    with patch("mindroom.scheduling.executor.send_scheduled_failure_notice", new=AsyncMock()) as notice:
        assert await restore_schedules(runtime, owner, ROOM_ID) == 1
        await runtime.release({"general", "helper"})
        await runtime.fail_removed({"general", "helper"})

    with runtime.lend_client(ROOM_ID) as writer:
        assert writer is None
    stored = room.task(_SLOT_ID)
    assert stored["content"]["status"] == "failed"
    assert stored["content"]["owner"] == ids["general"]
    assert stored["sender"] == ids["helper"]
    notice.assert_awaited_once()
    assert notice.await_args.args[0] is owner.client
    assert f"Task ID: `{_SLOT_ID}`" in notice.await_args.args[2]


@pytest.mark.asyncio
async def test_removal_settles_every_task_within_one_bound_however_many_the_agent_runs(tmp_path: Path) -> None:
    """Ordinary homeserver latency per task must not leave a removed agent's later tasks pending without a notice."""
    config, runtime_paths, ids = config_and_ids(tmp_path)
    removed_bot = scheduling_bot(make_matrix_client_mock(user_id=ids["general"]), agent_name="general")
    runtime = fleet_runtime(runtime_paths, config, {"general": removed_bot})
    workflow = make_workflow(due=False)
    task_ids = [f"s1_{index:016d}_default000000000" for index in range(4)]
    read = _pending_record(workflow)

    with patch.object(scheduling_runtime._TaskRunner, "run_once", _wait_forever):
        for task_id in task_ids:
            assert runtime._start_runner("general", task_id, workflow)

    async def slow_read(client: object, room_id: str, task_id: str, paths: object) -> ScheduledTaskRecord:
        # Each settlement takes well over a quarter of the bound, so settling one after another would overrun it.
        await asyncio.sleep(0.15)
        return await read(client, room_id, task_id, paths)

    with (
        patch.object(scheduling_runtime, "SYNC_SHUTDOWN_PREPARATION_TIMEOUT_SECONDS", 0.4),
        patch("mindroom.scheduling.runtime._get_pending_task_record", new=slow_read),
        patch("mindroom.scheduling.runtime._save_task_status", new=AsyncMock()) as save_status,
        patch("mindroom.scheduling.executor.send_scheduled_failure_notice", new=AsyncMock()) as notice,
    ):
        await asyncio.wait_for(runtime.fail_removed({"general"}), timeout=5)

    assert save_status.await_count == len(task_ids)
    assert notice.await_count == len(task_ids)
    await runtime.stop()


@pytest.mark.asyncio
async def test_removal_stops_waiting_for_a_stalled_homeserver_and_leaves_the_task_pending(tmp_path: Path) -> None:
    """A removal that cannot settle its tasks in time lets the reload go on and leaves the task pending."""
    config, runtime_paths, _ids = config_and_ids(tmp_path)
    removed_bot = scheduling_bot(make_matrix_client_mock(user_id="@general:localhost"), agent_name="general")
    runtime = fleet_runtime(runtime_paths, config, {"general": removed_bot})
    workflow = make_workflow(due=False)

    with patch.object(scheduling_runtime._TaskRunner, "run_once", _wait_forever):
        assert runtime._start_runner("general", TASK_ID, workflow)

    with (
        patch.object(scheduling_runtime, "SYNC_SHUTDOWN_PREPARATION_TIMEOUT_SECONDS", 0.05),
        patch("mindroom.scheduling.runtime._get_pending_task_record", new=_wait_forever),
        patch("mindroom.scheduling.executor.send_scheduled_failure_notice", new=AsyncMock()) as notice,
    ):
        await asyncio.wait_for(runtime.fail_removed({"general"}), timeout=5)

    assert runtime._runners == {}
    notice.assert_not_awaited()
    await runtime.stop()


@pytest.mark.asyncio
async def test_restore_names_a_room_whose_state_it_cannot_read(tmp_path: Path) -> None:
    """A room whose state a joining bot cannot read starts no runner, and the log says which room."""
    config, runtime_paths, ids = config_and_ids(tmp_path)
    bot = scheduling_bot(make_matrix_client_mock(user_id=ids["general"]), agent_name="general")
    bot.client.room_get_state = AsyncMock(return_value=nio.RoomGetStateError("unavailable", "M_UNKNOWN"))
    runtime = fleet_runtime(runtime_paths, config, {"general": bot})

    with capture_logs() as logs:
        restored = await restore_schedules(runtime, bot, ROOM_ID)

    assert restored == 0
    assert not runtime._runners
    assert [log["room_id"] for log in logs if log["event"] == "scheduled_task_room_state_unread"] == [ROOM_ID]


@pytest.mark.asyncio
@pytest.mark.parametrize("agent_may_write", [True, False])
@pytest.mark.parametrize("task_id", [LEGACY_TASK_ID, _SLOT_ID])
@pytest.mark.parametrize("cached", [True, False])
async def test_restore_fails_a_task_whose_owner_was_removed_while_mindroom_was_down(
    tmp_path: Path,
    agent_may_write: bool,
    task_id: str,
    cached: bool,
) -> None:
    """A restoring bot that may write schedule state fails a task whose owner is no longer configured."""
    config, runtime_paths, ids = config_and_ids(tmp_path)
    retired_id = "@mindroom_retired:localhost"
    persist_schedule_writer(runtime_paths, retired_id, entity_name="retired")
    workflow = make_workflow(due=False)
    content = {"task_id": task_id, "workflow": workflow.model_dump_json(), "status": "pending", "revision": "r"}
    if task_id == _SLOT_ID:
        content["owner"] = retired_id
    legacy = task_id == LEGACY_TASK_ID
    task_type, key = (SCHEDULED_TASK_EVENT_TYPE, task_id) if legacy else schedule_address(task_id)
    room = SharedRoom({ids["general"]: 60})
    # The two state types have opposite permissions, so looking up the legacy type for a slot is wrong.
    own_level, other_level = (50, 100) if agent_may_write else (100, 50)
    if legacy and agent_may_write:
        other_level = own_level
    room._put(
        "m.room.power_levels",
        "",
        {
            "users": room.members,
            "events": {
                event_type: own_level if event_type == task_type else other_level
                for event_type in SCHEDULED_TASK_EVENT_TYPES
            },
        },
        ids["general"],
    )
    if legacy and not agent_may_write:
        # No publication permission: leave the trusted source for a later recovery.
        room.events["m.room.power_levels", ""]["content"]["events"][SCHEDULED_SLOT_EVENT_TYPE] = 100
    room._put(task_type, key, content, retired_id)
    client = room.client(ids["general"])
    if not cached:
        client.rooms.clear()
    bot = scheduling_bot(client, agent_name="general")
    runtime = fleet_runtime(runtime_paths, config, {"general": bot})

    with patch("mindroom.scheduling.executor.send_scheduled_failure_notice", new=AsyncMock()) as notice:
        restored = await restore_schedules(runtime, bot, ROOM_ID)

    assert restored == 0
    assert not runtime._runners
    if agent_may_write:
        assert client.room_put_state.await_count == (3 if legacy else 1)
        slot_id = migrated_slot_id(ROOM_ID, task_id) if legacy else task_id
        assert room.task(slot_id)["content"]["status"] == "failed"
        if legacy:
            assert room.events[task_type, key]["content"] == {}
        notice.assert_awaited_once()
        assert "❌ Schedule failed because its agent was removed: " in notice.await_args.args[2]
    else:
        client.room_put_state.assert_not_awaited()
        notice.assert_not_awaited()


@pytest.mark.asyncio
async def test_restore_by_a_bot_that_does_not_own_the_task_starts_no_runner(tmp_path: Path) -> None:
    """Another bot restoring an ordinary slot cannot adopt its saved owner's runner."""
    config, runtime_paths, ids = config_and_ids(tmp_path)
    workflow = make_workflow(due=False)
    content = {
        "task_id": _SLOT_ID,
        "workflow": workflow.model_dump_json(),
        "status": "pending",
        "revision": "r",
        "owner": ids["general"],
    }
    room = SharedRoom({ids["general"]: 100})
    room._put(*schedule_address(_SLOT_ID), content, ids["general"])
    router = scheduling_bot(room.client(ids["router"]))
    agent = scheduling_bot(room.client(ids["general"]), agent_name="general")
    runtime = fleet_runtime(runtime_paths, config, {"router": router, "general": agent})

    with patch.object(runtime, "_start_runner", return_value=True) as start:
        assert await restore_schedules(runtime, router, ROOM_ID) == 0
        await restore_schedules(runtime, agent, ROOM_ID)

    start.assert_called_once_with("general", _SLOT_ID, workflow)


@pytest.mark.asyncio
async def test_a_task_is_written_by_the_room_steward_and_owned_by_the_bot_that_saved_it(tmp_path: Path) -> None:
    """The bot with the most power in the room writes a task's state, and the bot that saved the task runs it."""
    config, runtime_paths, ids = config_and_ids(tmp_path, "general", "helper")
    room = SharedRoom({ids["general"]: 0, ids["helper"]: 100})
    agent = scheduling_bot(room.client(ids["general"]), agent_name="general")
    steward = scheduling_bot(room.client(ids["helper"]), agent_name="helper")
    runtime = fleet_runtime(runtime_paths, config, {"general": agent, "helper": steward})
    workflow = make_workflow(due=False)

    with patch.object(runtime, "_start_runner", return_value=True) as start:
        await save_task(runtime, agent.client, workflow)
        runtime.start_new_task(TASK_ID, workflow, owner_id=ids["general"])
        for bot in (agent, steward):
            await restore_schedules(runtime, bot, ROOM_ID)

    assert room.task()["content"]["owner"] == ids["general"]
    assert room.task()["sender"] == ids["helper"]
    agent.client.room_put_state.assert_not_awaited()
    assert [call.args[0] for call in start.call_args_list] == ["general", "general"]


@pytest.mark.asyncio
async def test_an_edit_by_another_agent_keeps_the_owner_its_runner_and_who_fails_with_removal(tmp_path: Path) -> None:
    """Editing never moves a task: removing the editor leaves it running, and removing its owner fails it."""
    config, runtime_paths, ids = config_and_ids(tmp_path, "general", "helper")
    room = SharedRoom({ids["general"]: 50, ids["helper"]: 100})
    owner = scheduling_bot(room.client(ids["general"]), agent_name="general")
    editor = scheduling_bot(room.client(ids["helper"]), agent_name="helper")
    runtime = fleet_runtime(runtime_paths, config, {"general": owner, "helper": editor})
    workflow = make_workflow(due=False)

    with patch.object(scheduling_runtime._TaskRunner, "run_once", _wait_forever):
        await save_task(runtime, owner.client, workflow)
        runtime.start_new_task(TASK_ID, workflow, owner_id=ids["general"])
        existing = await get_scheduled_task(editor.client, ROOM_ID, TASK_ID, runtime_paths)
        assert existing is not None
        await save_edited_scheduled_task(
            editor.client,
            workflow.model_copy(update={"message": "Water the plants twice"}),
            existing,
            runtime_paths,
            config=config,
            writers=runtime,
        )
        assert await restore_schedules(runtime, editor, ROOM_ID) == 0
    runner, task = runtime._runners[TASK_ID]

    assert room.task()["sender"] == ids["helper"]
    assert room.task()["content"]["owner"] == ids["general"]
    assert runner.owner == "general"

    with patch("mindroom.scheduling.executor.send_scheduled_failure_notice", new=AsyncMock()) as notice:
        await runtime.fail_removed({"helper"})
        assert runtime._runners[TASK_ID][1] is task
        assert room.task()["content"]["status"] == "pending"
        notice.assert_not_awaited()

        await runtime.fail_removed({"general"})

    assert task.cancelled()
    assert room.task()["content"]["status"] == "failed"
    assert room.task()["content"]["owner"] == ids["general"]
    notice.assert_awaited_once()


@pytest.mark.asyncio
async def test_cancelling_a_task_through_another_agent_keeps_its_stored_owner(tmp_path: Path) -> None:
    """Every rewrite of a task keeps the owner it was saved with, whichever bot writes it."""
    config, runtime_paths, ids = config_and_ids(tmp_path, "general", "helper")
    room = SharedRoom({ids["general"]: 50, ids["helper"]: 100})
    owner = scheduling_bot(room.client(ids["general"]), agent_name="general")
    other = scheduling_bot(room.client(ids["helper"]), agent_name="helper")
    runtime = fleet_runtime(runtime_paths, config, {"general": owner, "helper": other})
    await save_task(runtime, owner.client, make_workflow(due=False))

    result = await cancel_scheduled_task(other.client, ROOM_ID, TASK_ID, runtime_paths, task_runtime=runtime)

    assert result == f"✅ Cancelled task `{TASK_ID}`"
    assert room.task()["sender"] == ids["helper"]
    assert room.task()["content"]["status"] == "cancelled"
    assert room.task()["content"]["owner"] == ids["general"]


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel_all", [False, True])
async def test_a_cancel_during_an_edit_leaves_the_task_cancelled(tmp_path: Path, cancel_all: bool) -> None:
    """A cancellation waits for an edit that is still writing, so the edit's write cannot bring the task back."""
    config, runtime_paths, ids = config_and_ids(tmp_path, "general", "helper")
    room = SharedRoom({ids["general"]: 50, ids["helper"]: 100})
    owner = scheduling_bot(room.client(ids["general"]), agent_name="general")
    editor = scheduling_bot(room.client(ids["helper"]), agent_name="helper")
    runtime = fleet_runtime(runtime_paths, config, {"general": owner, "helper": editor})
    workflow = make_workflow(due=False)
    await save_task(runtime, owner.client, workflow)
    existing = await get_scheduled_task(editor.client, ROOM_ID, TASK_ID, runtime_paths)
    assert existing is not None
    edit_writing, finish_edit = hold_writes(editor.client)
    cancel_started = asyncio.Event()

    async def cancel() -> str:
        cancel_started.set()
        if cancel_all:
            return await cancel_all_scheduled_tasks(owner.client, ROOM_ID, runtime_paths, task_runtime=runtime)
        return await cancel_scheduled_task(owner.client, ROOM_ID, TASK_ID, runtime_paths, task_runtime=runtime)

    async with asyncio.timeout(2), asyncio.TaskGroup() as tasks:
        tasks.create_task(
            save_edited_scheduled_task(
                editor.client,
                workflow.model_copy(update={"message": "Water the plants twice"}),
                existing,
                runtime_paths,
                config=config,
                writers=runtime,
            ),
        )
        await edit_writing.wait()
        cancelled = tasks.create_task(cancel())
        await cancel_started.wait()
        finish_edit.set()

    assert cancelled.result().startswith("✅ Cancelled")
    assert room.task()["content"]["status"] == "cancelled"
    assert ScheduledWorkflow.model_validate_json(room.task()["content"]["workflow"]).message == "Water the plants twice"


@pytest.mark.asyncio
async def test_restore_waits_for_an_edit_still_rescheduling_an_overdue_task(tmp_path: Path) -> None:
    """Restore fails an overdue task only under its lock, so an edit still writing a reschedule wins and gets a runner."""
    config, runtime_paths, ids = config_and_ids(tmp_path, "general", "helper")
    room = SharedRoom({ids["general"]: 50, ids["helper"]: 100})
    agent = scheduling_bot(room.client(ids["general"]), agent_name="general")
    editor = scheduling_bot(room.client(ids["helper"]), agent_name="helper")
    runtime = fleet_runtime(runtime_paths, config, {"general": agent, "helper": editor})
    overdue = make_workflow(due=False).model_copy(update={"execute_at": datetime.now(UTC) - timedelta(days=30)})
    await save_task(runtime, agent.client, overdue)
    existing = await get_scheduled_task(editor.client, ROOM_ID, TASK_ID, runtime_paths)
    assert existing is not None
    edit_writing, finish_edit = hold_writes(editor.client)
    restore_waiting = asyncio.Event()
    lock = scheduled_task_state_lock

    def observed_lock(client: object, room_id: str, task_id: str) -> asyncio.Lock:
        restore_waiting.set()
        return lock(client, room_id, task_id)

    with (
        patch.object(scheduling_runtime, "scheduled_task_state_lock", observed_lock),
        patch.object(runtime, "_start_runner", return_value=True) as start_runner,
    ):
        async with asyncio.timeout(2), asyncio.TaskGroup() as tasks:
            tasks.create_task(
                save_edited_scheduled_task(
                    editor.client,
                    overdue.model_copy(update={"execute_at": datetime.now(UTC) + timedelta(hours=1)}),
                    existing,
                    runtime_paths,
                    config=config,
                    writers=runtime,
                ),
            )
            await edit_writing.wait()
            restoring = runtime.queue_room_recovery(agent, {ROOM_ID})
            assert restoring is not None
            waiting = tasks.create_task(restore_waiting.wait())
            await asyncio.wait({restoring, waiting}, return_when=asyncio.FIRST_COMPLETED)
            waiting.cancel()
            finish_edit.set()

    await restoring
    start_runner.assert_called_once()
    assert room.task()["content"]["status"] == "pending"


@pytest.mark.asyncio
async def test_restore_keeps_the_stored_owner_when_the_room_would_now_pick_another(tmp_path: Path) -> None:
    """A task's owner is stored once: an owner account that gains power in the room later does not take it over."""
    config, runtime_paths, ids = config_and_ids(tmp_path, "general", "helper")
    room = SharedRoom({ids["router"]: 0, ids["general"]: 100})
    router = scheduling_bot(room.client(ids["router"]))
    agent = scheduling_bot(room.client(ids["general"]), agent_name="general")
    runtime = fleet_runtime(runtime_paths, config, {"router": router, "general": agent})
    workflow = make_workflow(due=False)
    await save_task(runtime, agent.client, workflow)
    room.events["m.room.power_levels", ""]["content"]["users"][ids["router"]] = 100

    with patch.object(runtime, "_start_runner", return_value=True) as start:
        assert await restore_schedules(runtime, router, ROOM_ID) == 0
        await restore_schedules(runtime, agent, ROOM_ID)

    assert room.task()["content"]["owner"] == ids["general"]
    start.assert_called_once_with("general", TASK_ID, workflow)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "stored_owner",
    [{}, {"owner": None}, {"owner": ""}, {"owner": 5}],
    ids=["absent", "null", "empty", "not a string"],
)
async def test_task_saved_without_an_owner_keeps_its_writer_as_owner_through_a_rewrite(
    tmp_path: Path,
    stored_owner: dict[str, object],
) -> None:
    """A task stored without an owner runs under the agent that last wrote it, also after the steward rewrites it."""
    config, runtime_paths, ids = config_and_ids(tmp_path, "general", "helper")
    room = SharedRoom({ids["router"]: 100, ids["general"]: 50, ids["helper"]: 100})
    workflow = make_workflow(due=False)
    room._put(
        SCHEDULED_TASK_EVENT_TYPE,
        LEGACY_TASK_ID,
        {"task_id": LEGACY_TASK_ID, "workflow": workflow.model_dump_json(), "status": "pending", **stored_owner},
        ids["general"],
    )

    def bots() -> dict[str, AgentBot]:
        names = {"router": "router", "general": "general", "helper": "helper"}
        return {name: scheduling_bot(room.client(ids[name]), agent_name=name) for name in names}

    async def restore(fleet: dict[str, AgentBot]) -> None:
        runtime = fleet_runtime(runtime_paths, config, fleet)
        assert sum([await restore_schedules(runtime, bot, ROOM_ID) for bot in fleet.values()]) == 1
        assert [runner.owner for runner, _ in runtime._runners.values()] == ["general"]
        await runtime.stop()

    fleet = bots()
    await restore(fleet)
    existing = await get_scheduled_task(fleet["general"].client, ROOM_ID, LEGACY_TASK_ID, runtime_paths)
    assert existing is not None
    edited = workflow.model_copy(update={"message": "Water the plants twice"})
    await save_edited_scheduled_task(
        fleet["general"].client,
        edited,
        existing,
        runtime_paths,
        config=config,
        writers=fleet_runtime(runtime_paths, config, fleet),
    )

    # The steward wrote the edit, and the agent that wrote the task before it stays its owner.
    assert room.task(existing.task_id)["sender"] == ids["helper"]
    assert room.task(existing.task_id)["content"]["owner"] == ids["general"]
    await restore(bots())


@pytest.mark.asyncio
@pytest.mark.parametrize("owner_stored", [True, False])
async def test_restore_reowns_router_task_and_fires_through_new_owner(tmp_path: Path, owner_stored: bool) -> None:
    """A task the router owned, as its stored owner or its last writer, fires through the agent its message mentions."""
    config, runtime_paths, ids = config_and_ids(tmp_path, "general", "helper")
    room = SharedRoom({ids["general"]: 100, ids["helper"]: 100})
    # Both agents are joined and mentioned; the first one the text names wins, not the lower Matrix ID.
    assert ids["general"] < ids["helper"]
    workflow = make_workflow().model_copy(update={"message": "@helper and @general water the plants"})
    content = {"task_id": LEGACY_TASK_ID, "workflow": workflow.model_dump_json(), "status": "pending"}
    if owner_stored:
        content["owner"] = ids["router"]
    room._put(SCHEDULED_TASK_EVENT_TYPE, LEGACY_TASK_ID, content, ids["general" if owner_stored else "router"])
    general = scheduling_bot(room.client(ids["general"]), agent_name="general")
    helper = scheduling_bot(room.client(ids["helper"]), agent_name="helper")
    for bot in (general, helper):
        bot.retains_joined_room.return_value = True
    runtime = fleet_runtime(runtime_paths, config, {"general": general, "helper": helper})

    with patch("mindroom.scheduling.executor.execute_scheduled_workflow", new=delivered_workflow()) as execute:
        await restore_schedules(runtime, general, ROOM_ID)
        if running := runtime._runners.get(migrated_slot_id(ROOM_ID, LEGACY_TASK_ID)):
            await asyncio.wait_for(running[1], timeout=2)
        # The first bot dispatched through the heir, before the heir's own recovery.
        execute.assert_awaited_once()
        await restore_schedules(runtime, helper, ROOM_ID)

    execute.assert_awaited_once()
    assert execute.await_args.args[0] is helper.client
    assert execute.await_args.args[6] == LEGACY_TASK_ID
    slot = room.task(migrated_slot_id(ROOM_ID, LEGACY_TASK_ID))["content"]
    assert (slot["status"], slot["owner"]) == ("completed", ids["helper"])


@pytest.mark.asyncio
async def test_restores_that_straddle_a_power_change_start_one_runner_for_a_router_task(tmp_path: Path) -> None:
    """Two bots whose restore reads elect each other still start one runner, under the first read's heir."""
    config, runtime_paths, ids = config_and_ids(tmp_path, "general", "helper")
    assert ids["general"] < ids["helper"]
    room = SharedRoom({ids["general"]: 0, ids["helper"]: 100})
    power = {"state_default": 50, "events_default": 50}
    # Only the helper may post when the first bot reads the room.
    room._put("m.room.power_levels", "", {"users": dict(room.members), **power}, ids["helper"])
    content = {"task_id": LEGACY_TASK_ID, "workflow": make_workflow(due=False).model_dump_json(), "status": "pending"}
    room._put(SCHEDULED_TASK_EVENT_TYPE, LEGACY_TASK_ID, {**content, "owner": ids["router"]}, ids["router"])
    general = scheduling_bot(room.client(ids["general"]), agent_name="general")
    helper = scheduling_bot(room.client(ids["helper"]), agent_name="helper")
    for bot in (general, helper):
        bot.retains_joined_room.return_value = True
    runtime = fleet_runtime(runtime_paths, config, {"general": general, "helper": helper})

    assert await restore_schedules(runtime, general, ROOM_ID) == 1
    # The lower Matrix ID may post by the time the helper reads the room, so that read elects it.
    room._put("m.room.power_levels", "", {"users": {ids["general"]: 100, ids["helper"]: 100}, **power}, ids["helper"])
    assert await restore_schedules(runtime, helper, ROOM_ID) == 0

    assert [(task_id, runner.owner) for task_id, (runner, _task) in runtime._runners.items()] == [
        (migrated_slot_id(ROOM_ID, LEGACY_TASK_ID), "helper"),
    ]
    await runtime.stop()


@pytest.mark.asyncio
async def test_schedule_in_one_agent_room_fires_without_owner_account(tmp_path: Path) -> None:
    """A schedule saved in a room with one agent and no owner account is stored and fired by that agent."""
    config, runtime_paths, ids = config_and_ids(tmp_path)
    room = SharedRoom({ids["general"]: 100})
    agent = scheduling_bot(room.client(ids["general"]), agent_name="general")
    runtime = fleet_runtime(runtime_paths, config, {"general": agent})
    workflow = make_workflow()

    with patch("mindroom.scheduling.executor.execute_scheduled_workflow", new=delivered_workflow()) as execute:
        await save_task(runtime, agent.client, workflow)
        runtime.start_new_task(TASK_ID, workflow, owner_id=ids["general"])
        await asyncio.wait_for(runtime._runners[TASK_ID][1], timeout=2)

    assert execute.await_args.args[0] is agent.client
    assert room.task()["sender"] == ids["general"]
    assert room.task()["content"]["owner"] == ids["general"]
    assert room.task()["content"]["status"] == "completed"


@pytest.mark.asyncio
async def test_unnamed_scheduled_prompt_is_routed_in_process(tmp_path: Path) -> None:
    """The agent that saved a prompt naming nobody posts its trigger itself, addressed to nobody, so routing picks.

    The owner account is joined with power, and neither owns the task nor relays its trigger.
    """
    config, runtime_paths, ids = config_and_ids(tmp_path, "general", "helper")
    room = SharedRoom({ids["router"]: 100, ids["general"]: 0, ids["helper"]: 0})
    agent = scheduling_bot(room.client(ids["general"]), agent_name="general")
    agent.conversation_reader.latest_thread_event_id.return_value = "$latest"
    router = scheduling_bot(room.client(ids["router"]))
    helper = scheduling_bot(room.client(ids["helper"]), agent_name="helper")
    runtime = fleet_runtime(runtime_paths, config, {"router": router, "general": agent, "helper": helper})
    workflow = make_workflow()

    with patch(
        "mindroom.scheduling.executor.client_delivery.send_message_outcome",
        new=AsyncMock(return_value=SimpleNamespace(event_id="$trigger")),
    ) as send:
        await save_task(runtime, agent.client, workflow)
        runtime.start_new_task(TASK_ID, workflow, owner_id=ids["general"])
        await asyncio.wait_for(runtime._runners[TASK_ID][1], timeout=2)

    send.assert_awaited_once()
    client, room_id, trigger = send.await_args.args
    assert (client, room_id) == (agent.client, ROOM_ID)
    assert trigger.get("m.mentions", {}).get("user_ids", []) == []
    assert trigger["com.mindroom.source_kind"] == "scheduled"
    # The owner account, the room's steward here, only stored the task's state.
    assert room.task()["sender"] == ids["router"]
    assert room.task()["content"]["owner"] == ids["general"]


def _due_task_under_a_steward(
    tmp_path: Path,
    task_id: str = TASK_ID,
) -> tuple[SharedRoom, ScheduledTaskRuntime, dict[str, AgentBot], dict[str, str]]:
    """Return a room where ``general`` owns a due task and ``helper``, with more power, is the steward."""
    config, runtime_paths, ids = config_and_ids(tmp_path, "general", "helper")
    room = SharedRoom({ids["general"]: 50, ids["helper"]: 100})
    bots = {name: scheduling_bot(room.client(ids[name]), agent_name=name) for name in ("general", "helper")}
    content = {"task_id": task_id, "workflow": make_workflow().model_dump_json(), "status": "pending", "revision": "r"}
    room._put(*schedule_address(task_id), {**content, "owner": ids["general"]}, ids["helper"])
    return room, fleet_runtime(runtime_paths, config, bots), bots, ids


@pytest.mark.asyncio
async def test_a_steward_stop_waits_for_the_final_status_write_it_is_lent_for(tmp_path: Path) -> None:
    """A steward that starts stopping while another bot's runner writes through it lets that write land first."""
    room, runtime, bots, ids = _due_task_under_a_steward(tmp_path)
    writing, finish = hold_writes(bots["helper"].client)

    with patch("mindroom.scheduling.executor.execute_scheduled_workflow", new=delivered_workflow()):
        runtime.start_new_task(TASK_ID, make_workflow(), owner_id=ids["general"])
        _runner, task = runtime._runners[TASK_ID]
        await asyncio.wait_for(writing.wait(), timeout=2)
        stopping = asyncio.create_task(runtime.release({"helper"}))
        await asyncio.sleep(0.01)
        stop_waited = not stopping.done()
        finish.set()
        await asyncio.wait_for(asyncio.gather(stopping, task), timeout=2)

    assert stop_waited
    assert (room.task()["sender"], room.task()["content"]["status"]) == (ids["helper"], "completed")


@pytest.mark.asyncio
async def test_a_final_status_write_refused_while_the_steward_restarts_lands_once_it_is_back(tmp_path: Path) -> None:
    """A stopping steward is never lent: the owner's refused write is retried, and lands through the replacement."""
    room, runtime, bots, ids = _due_task_under_a_steward(tmp_path)
    refused = asyncio.Event()

    async def refuse(**_kwargs: object) -> nio.RoomPutStateError:
        refused.set()
        return nio.RoomPutStateError("forbidden", "M_FORBIDDEN")

    bots["general"].client.room_put_state.side_effect = refuse
    await runtime.release({"helper"})
    bots["helper"].client.room_put_state.side_effect = RuntimeError("session closed")

    with patch("mindroom.scheduling.executor.execute_scheduled_workflow", new=delivered_workflow()) as execute:
        runtime.start_new_task(TASK_ID, make_workflow(), owner_id=ids["general"])
        _runner, task = runtime._runners[TASK_ID]
        await asyncio.wait_for(refused.wait(), timeout=2)
        assert room.task()["content"]["status"] == "pending"
        bots["helper"] = scheduling_bot(room.client(ids["helper"]), agent_name="helper")
        await asyncio.wait_for(task, timeout=2)

    execute.assert_awaited_once()
    assert (room.task()["sender"], room.task()["content"]["status"]) == (ids["helper"], "completed")


@pytest.mark.asyncio
@pytest.mark.parametrize("replacement_slot", ["absent", "not synced"])
async def test_a_final_status_write_refused_while_the_steward_is_replaced_lands_once_it_synced(
    tmp_path: Path,
    replacement_slot: str,
) -> None:
    """Between a steward's stop and its replacement's first sync nothing is fenced, and the write is still retried."""
    room, runtime, bots, ids = _due_task_under_a_steward(tmp_path)
    refusals: list[object] = []
    retried_in_the_gap = asyncio.Event()

    async def refuse(**_kwargs: object) -> nio.RoomPutStateError:
        refusals.append(None)
        if len(refusals) > 1:
            retried_in_the_gap.set()
        return nio.RoomPutStateError("forbidden", "M_FORBIDDEN")

    bots["general"].client.room_put_state.side_effect = refuse
    await runtime.release({"helper"})
    # The fleet drops the stopped steward's slot, then creates its replacement, which syncs later.
    replacement = _stopped(scheduling_bot(room.client(ids["helper"]), agent_name="helper"))
    del bots["helper"]
    if replacement_slot == "not synced":
        bots["helper"] = replacement

    with patch("mindroom.scheduling.executor.execute_scheduled_workflow", new=delivered_workflow()) as execute:
        runtime.start_new_task(TASK_ID, make_workflow(), owner_id=ids["general"])
        _runner, task = runtime._runners[TASK_ID]
        await asyncio.wait_for(retried_in_the_gap.wait(), timeout=2)
        assert not task.done()
        assert room.task()["content"]["status"] == "pending"
        replacement.running = replacement.first_sync_complete = True
        bots["helper"] = replacement
        await asyncio.wait_for(task, timeout=2)

    execute.assert_awaited_once()
    assert (room.task()["sender"], room.task()["content"]["status"]) == (ids["helper"], "completed")


@pytest.mark.asyncio
@pytest.mark.parametrize("retry", [False, True])
async def test_an_edit_saved_before_a_final_status_write_is_kept_and_fires(tmp_path: Path, retry: bool) -> None:
    """Neither the first finalizer nor a retry overwrites an edit; the replacement runner fires it."""
    room, runtime, bots, ids = _due_task_under_a_steward(tmp_path, _SLOT_ID)
    edited = make_workflow().model_copy(update={"message": "Water the plants twice"})
    write_state = bots["helper"].client.room_put_state.side_effect
    edits: list[asyncio.Task[object]] = []

    async def edit() -> object:
        client = bots["general"].client
        existing = await get_scheduled_task(client, ROOM_ID, _SLOT_ID, runtime.runtime_paths)
        assert existing is not None
        return await save_edited_scheduled_task(
            client,
            edited,
            existing,
            runtime.runtime_paths,
            config=runtime.config_provider(),
            writers=runtime,
        )

    async def fail_once(**kwargs: Any) -> object:  # noqa: ANN401
        if edits:
            return await write_state(**kwargs)
        # The edit waits for the task's state lock, which the failed attempt still holds, and lands before the retry.
        edits.append(asyncio.create_task(edit()))
        return nio.RoomPutStateError("slow down", "M_LIMIT_EXCEEDED")

    async def deliver(*_args: object, **_kwargs: object) -> ScheduledWorkflowOutcome:
        if not retry and not edits:
            edits.append(asyncio.create_task(edit()))
            await edits[0]
        return ScheduledWorkflowOutcome(status="delivered")

    if retry:
        bots["helper"].client.room_put_state.side_effect = fail_once
    with patch(
        "mindroom.scheduling.executor.execute_scheduled_workflow",
        new=AsyncMock(side_effect=deliver),
    ) as execute:
        runtime.start_new_task(_SLOT_ID, make_workflow(), owner_id=ids["general"])
        await asyncio.wait_for(runtime._runners[_SLOT_ID][1], timeout=2)
        await asyncio.wait_for(edits[0], timeout=2)
        if _SLOT_ID in runtime._runners:
            await asyncio.wait_for(runtime._runners[_SLOT_ID][1], timeout=2)

    assert [call.args[1].message for call in execute.await_args_list] == ["Water the plants", "Water the plants twice"]
    stored = room.task(_SLOT_ID)["content"]
    assert (json.loads(stored["workflow"])["message"], stored["status"]) == ("Water the plants twice", "completed")
    assert _SLOT_ID not in runtime._runners


@pytest.mark.asyncio
async def test_a_final_status_write_that_keeps_failing_is_given_up_at_its_bound(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A write no bot can make is not retried forever: the runner ends and the task stays as stored."""
    monkeypatch.setattr(scheduling_runtime, "_STATUS_WRITE_RETRY_SECONDS", 0.05)
    room, runtime, bots, ids = _due_task_under_a_steward(tmp_path)
    refusal = AsyncMock(return_value=nio.RoomPutStateError("forbidden", "M_FORBIDDEN"))
    bots["general"].client.room_put_state = bots["helper"].client.room_put_state = refusal

    with patch("mindroom.scheduling.executor.execute_scheduled_workflow", new=delivered_workflow()) as execute:
        runtime.start_new_task(TASK_ID, make_workflow(), owner_id=ids["general"])
        await asyncio.wait_for(runtime._runners[TASK_ID][1], timeout=2)

    execute.assert_awaited_once()
    assert refusal.await_count > 1
    assert room.task()["content"]["status"] == "pending"


@pytest.mark.asyncio
async def test_orchestrator_fences_changing_entities_and_fails_removed_entities_tasks(tmp_path: Path) -> None:
    """The fleet's change hook fences the stopping bots; its removal hook fails their tasks before approvals settle."""
    orchestrator = _MultiAgentOrchestrator(
        runtime_paths=orchestrator_runtime_paths(tmp_path),
        config=Config(agents={"general": AgentConfig(display_name="General")}),
    )
    bot = scheduling_bot(make_matrix_client_mock(user_id="@general:localhost"), agent_name="general")
    install_bots(orchestrator, {"general": bot})
    order: list[str] = []

    async def fail_removed(names: set[str]) -> None:
        order.append(f"scheduled tasks {sorted(names)}")

    async def reconcile_approvals(names: set[str]) -> set[str]:
        order.append(f"approvals {sorted(names)}")
        return set()

    await orchestrator._entities_changing({"general"})
    with (
        patch.object(orchestrator.scheduled_tasks, "fail_removed", side_effect=fail_removed),
        patch.object(orchestrator._approval_recovery, "reconcile_removed_entities", side_effect=reconcile_approvals),
    ):
        unresolved = await orchestrator._reconcile_removed_entities({"general"})

    assert bot in orchestrator.scheduled_tasks._fenced
    assert unresolved == set()
    assert order == ["scheduled tasks ['general']", "approvals ['general']"]


@pytest.mark.asyncio
async def test_process_shutdown_cancels_runners_before_any_bot_stops(tmp_path: Path) -> None:
    """Runners end before bots stop, so none uses a client process shutdown closes."""
    orchestrator = _MultiAgentOrchestrator(runtime_paths=orchestrator_runtime_paths(tmp_path), config=Config())
    order: list[str] = []
    runner_cancelled = asyncio.Event()

    async def wait_forever(*_args: object) -> None:
        try:
            await asyncio.Event().wait()
        finally:
            runner_cancelled.set()

    with patch.object(scheduling_runtime._TaskRunner, "run_once", wait_forever):
        assert orchestrator.scheduled_tasks._start_runner("router", TASK_ID, make_workflow(due=False))
    await asyncio.sleep(0)

    async def stop_all() -> _FleetShutdown:
        order.append(f"fleet stop, runner cancelled: {runner_cancelled.is_set()}")
        return _FleetShutdown(failures=[], owns_resources=False)

    with patch.object(orchestrator.fleet, "stop_all", side_effect=stop_all):
        await orchestrator.stop()

    assert order == ["fleet stop, runner cancelled: True"]
    assert not orchestrator.scheduled_tasks._runners
    assert not orchestrator.scheduled_tasks._start_runner("router", "late", make_workflow(due=False))


@pytest.mark.asyncio
async def test_uncached_native_slot_write_borrows_only_the_running_callers_client(tmp_path: Path) -> None:
    """An uncached slot write uses only its live caller, and a cached steward always takes precedence."""
    config, paths, ids = config_and_ids(tmp_path, "general", "helper")
    room = SharedRoom({ids["general"]: 50, ids["helper"]: 100})
    own, other = (room.client(ids[name]) for name in ("general", "helper"))
    own.rooms.clear()
    other.rooms.clear()
    caller = scheduling_bot(own, agent_name="general")
    steward = scheduling_bot(other, agent_name="helper")
    runtime = fleet_runtime(paths, config, {"general": caller, "helper": steward})
    workflow = make_workflow(due=False)

    async def write(client: nio.AsyncClient) -> None:
        await persist_scheduled_task_state(
            client,
            ScheduledTaskRecord(_SLOT_ID, ROOM_ID, "pending", None, workflow, owner_id=own.user_id),
            config=config,
            writers=runtime,
        )

    with pytest.raises(ScheduledTaskStateRefusedError):
        await write(room.client(own.user_id))  # Same account isn't the exact running client.
    await write(own)
    assert room.task(_SLOT_ID)["sender"] == own.user_id
    other.room_put_state.assert_not_awaited()
    caller.running = False
    with pytest.raises(ScheduledTaskStateRefusedError):
        await write(own)
    caller.running = True

    other.rooms[ROOM_ID] = nio.MatrixRoom(ROOM_ID, other.user_id)
    await write(own)
    assert room.task(_SLOT_ID)["sender"] == other.user_id

    other.room_put_state.side_effect = None
    other.room_put_state.return_value = nio.RoomPutStateError("forbidden", "M_FORBIDDEN")
    with pytest.raises(ScheduledTaskStateRefusedError):
        await write(own)
    own.room_put_state.assert_awaited_once()  # A refusal never retries as another account.
