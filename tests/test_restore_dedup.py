"""Test scheduled task restoration and deduplication."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, patch

import nio
import pytest

from mindroom.config.agent import AgentConfig
from mindroom.config.main import Config
from mindroom.scheduling.runtime import _MISSED_TASK_MAX_AGE_SECONDS, _TaskRunner
from mindroom.scheduling.slots import schedule_address
from mindroom.scheduling.tasks import ScheduledWorkflow
from tests.runtime_fixture_helpers import make_matrix_client_mock
from tests.scheduling_helpers import (
    persist_schedule_writer,
    schedule_runtime_paths,
    scheduled_task_runtime,
    scheduled_task_state_event,
    scheduling_bot,
    serve_room_schedule_state,
)

if TYPE_CHECKING:
    from pathlib import Path

    from mindroom.bot import AgentBot
    from mindroom.scheduling.runtime import ScheduledTaskRuntime

_SCHEDULE_WRITER_ID = "@s:server"
_TASK_IDS = tuple(f"s1_{idx:016d}_{idx:016d}" for idx in range(4))


def _make_state_event(workflow: ScheduledWorkflow, status: str = "pending", idx: int = 0) -> dict:
    return scheduled_task_state_event(
        _TASK_IDS[idx],
        {"workflow": workflow.model_dump_json(), "status": status, "owner": _SCHEDULE_WRITER_ID},
        room_id="!r:server",
        sender=_SCHEDULE_WRITER_ID,
    )


def _once(execute_at: datetime, description: str = "Task") -> ScheduledWorkflow:
    return ScheduledWorkflow(
        created_by="@user:server",
        schedule_type="once",
        execute_at=execute_at,
        message=description,
        description=description,
        room_id="!r:server",
        thread_id="$t",
    )


def _restoring_agent(tmp_path: Path, client: AsyncMock, *others: AgentBot) -> tuple[ScheduledTaskRuntime, AgentBot]:
    """Return a runtime over agent ``general`` on ``client`` and any other bots, and that agent's bot."""
    runtime_paths = schedule_runtime_paths(tmp_path)
    persist_schedule_writer(runtime_paths, _SCHEDULE_WRITER_ID, entity_name="general")
    bot = scheduling_bot(client, agent_name="general")
    config = Config(agents={"general": AgentConfig(display_name="General")})
    return scheduled_task_runtime(runtime_paths, bot, *others, config=config), bot


def _agent_client(*events: dict) -> AsyncMock:
    """Return the client of agent ``general``, the account that wrote every task in the room and so runs it."""
    client = make_matrix_client_mock(user_id=_SCHEDULE_WRITER_ID)
    serve_room_schedule_state(client, "!r:server", list(events), sender=_SCHEDULE_WRITER_ID)
    client.room_put_state.return_value = nio.RoomPutStateResponse.from_dict(
        {"event_id": "$failed"},
        room_id="!r:server",
    )
    return client


@pytest.mark.asyncio
async def test_restore_executes_recent_missed_once_and_skips_invalid_cron(tmp_path: Path) -> None:
    """Past once-tasks within the grace period should be restored; invalid cron skipped."""
    cron = ScheduledWorkflow(
        created_by="@user:server",
        schedule_type="cron",
        cron_schedule=None,  # invalid; should be skipped
        message="Cron",
        description="Cron",
        room_id="!r:server",
        thread_id="$t",
    )
    client = _agent_client(
        _make_state_event(_once(datetime.now(UTC) - timedelta(minutes=10)), idx=1),
        _make_state_event(cron, idx=2),
        _make_state_event(cron, status="cancelled", idx=3),
    )
    runtime, bot = _restoring_agent(tmp_path, client)

    with patch.object(runtime, "_start_runner", return_value=True) as start:
        restored = await runtime.restore_room(bot, "!r:server")

    # recent past once-task is restored; invalid cron and cancelled cron are skipped
    assert restored == 1
    start.assert_called_once()
    assert start.call_args.args[:2] == ("general", _TASK_IDS[1])


@pytest.mark.asyncio
async def test_restore_marks_ancient_missed_task_as_failed(tmp_path: Path) -> None:
    """One-time task older than the grace period should be marked as failed."""
    ancient_once = _once(datetime.now(UTC) - timedelta(seconds=_MISSED_TASK_MAX_AGE_SECONDS + 3600), "Ancient task")
    client = _agent_client(_make_state_event(ancient_once))
    runtime, bot = _restoring_agent(tmp_path, client)

    restored = await runtime.restore_room(bot, "!r:server")

    assert restored == 0
    assert not runtime._runners
    client.room_put_state.assert_awaited_once()
    call_kwargs = client.room_put_state.call_args
    assert call_kwargs.kwargs["content"]["task_id"] == _TASK_IDS[0]
    assert call_kwargs.kwargs["content"]["status"] == "failed"
    assert call_kwargs.kwargs["state_key"] == schedule_address(_TASK_IDS[0])[1]


@pytest.mark.asyncio
async def test_restore_marks_ancient_missed_task_failed_through_the_room_steward(tmp_path: Path) -> None:
    """The failure write goes through the room's steward, not through the restoring bot the room would refuse."""
    ancient_once = _once(datetime.now(UTC) - timedelta(seconds=_MISSED_TASK_MAX_AGE_SECONDS + 3600), "Ancient task")
    client = _agent_client(_make_state_event(ancient_once))
    client.room_put_state.return_value = nio.RoomPutStateError("forbidden", "M_FORBIDDEN")
    writer = make_matrix_client_mock(user_id="@mindroom_helper:server")
    room = nio.MatrixRoom("!r:server", writer.user_id)
    room.power_levels.users[writer.user_id] = 100
    writer.rooms = {"!r:server": room}
    writer.room_put_state.return_value = nio.RoomPutStateResponse.from_dict({"event_id": "$w"}, room_id="!r:server")
    runtime, bot = _restoring_agent(tmp_path, client, scheduling_bot(writer, agent_name="helper"))

    restored = await runtime.restore_room(bot, "!r:server")

    assert restored == 0
    client.room_put_state.assert_not_awaited()
    writer.room_put_state.assert_awaited_once()
    content = writer.room_put_state.call_args.kwargs["content"]
    assert content["task_id"] == _TASK_IDS[0]
    assert content["status"] == "failed"
    assert content["workflow"] == ancient_once.model_dump_json()


@pytest.mark.asyncio
async def test_restore_future_task_still_works(tmp_path: Path) -> None:
    """Future one-time tasks should be restored normally."""
    client = _agent_client(_make_state_event(_once(datetime.now(UTC) + timedelta(hours=2))))
    runtime, bot = _restoring_agent(tmp_path, client)

    with patch.object(runtime, "_start_runner", return_value=True) as start:
        restored = await runtime.restore_room(bot, "!r:server")

    assert restored == 1
    start.assert_called_once()


@pytest.mark.asyncio
async def test_restore_on_every_join_starts_each_task_once(tmp_path: Path) -> None:
    """Joining a room again, by any path, never starts a second runner for a task that already runs."""
    client = _agent_client(_make_state_event(_once(datetime.now(UTC) + timedelta(minutes=10)), idx=1))
    runtime, bot = _restoring_agent(tmp_path, client)
    started = asyncio.Event()

    async def wait_forever(_self: _TaskRunner, _workflow: ScheduledWorkflow) -> None:
        started.set()
        await asyncio.Event().wait()

    with patch.object(_TaskRunner, "run_once", wait_forever):
        first = await runtime.restore_room(bot, "!r:server")
        await asyncio.wait_for(started.wait(), timeout=2)
        second = await runtime.restore_room(bot, "!r:server")
        runners = dict(runtime._runners)
        await runtime.stop()

    assert (first, second) == (1, 0)
    assert list(runners) == [_TASK_IDS[1]]
