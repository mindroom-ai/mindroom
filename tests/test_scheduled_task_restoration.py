"""Every bot hands the rooms it joins to the scheduled-task runtime, which restores the schedules it owns."""

from __future__ import annotations

import asyncio
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, Mock, create_autospec, patch

import nio
import pytest
import pytest_asyncio
from nio.durable import DurableSync

from mindroom.background_tasks import wait_for_background_tasks
from mindroom.config.main import Config
from mindroom.config.matrix import MatrixSyncConfig
from mindroom.constants import ROUTER_AGENT_NAME
from mindroom.event_journal.models import (
    DepartureSource,
    IngestionRecordAdmission,
    IngestionRecordDisposition,
    RoomMembershipPosition,
)
from mindroom.matrix.client_room_admin import RoomJoinOutcome
from mindroom.matrix.users import AgentMatrixUser
from mindroom.scheduling import runtime as scheduling_runtime
from mindroom.scheduling.executor import ScheduledWorkflowOutcome
from mindroom.scheduling.tasks import ScheduledWorkflow
from tests.bot_helpers import make_test_agent_bot
from tests.identity_helpers import entity_ids
from tests.runtime_fixture_helpers import bind_runtime_paths, make_matrix_client_mock, runtime_paths_for
from tests.scheduling_helpers import (
    NATIVE_SLOT_ID,
    scheduled_task_state_event,
    serve_room_schedule_state,
)
from tests.support.config_reload import orchestrator_runtime_paths
from tests.support.turn_deps import install_runtime_journal_support

if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from pathlib import Path
    from typing import Any

    from mindroom.bot import AgentBot


def _bind_runtime(config: Config, tmp_path: Path) -> Config:
    return bind_runtime_paths(config, orchestrator_runtime_paths(tmp_path, config_path=tmp_path / "config.yaml"))


def _bot(agent_name: str, config: Config, joined_room_ids: tuple[str, ...], *, user_id: str | None = None) -> AgentBot:
    user = AgentMatrixUser(
        agent_name=agent_name,
        user_id=user_id or f"@{agent_name}:mindroom.com",
        password="test",  # noqa: S106
        display_name=agent_name,
    )
    bot = make_test_agent_bot(
        agent_user=user,
        config=config,
        runtime_paths=runtime_paths_for(config),
        rooms=["lobby"],
    )
    bot.client = make_matrix_client_mock(user_id=user.user_id)
    bot.client.rooms = {room_id: nio.MatrixRoom(room_id, user.user_id) for room_id in joined_room_ids}
    install_runtime_journal_support(bot)
    return bot


def _bot_with_scheduled_task_runtime(
    agent_name: str,
    config: Config,
    joined_room_ids: tuple[str, ...],
) -> tuple[AgentBot, AsyncMock]:
    bot = _bot(agent_name, config, joined_room_ids)
    restore_room = AsyncMock(return_value=2)
    bot.orchestrator.scheduled_tasks.restore_room = restore_room
    return bot, restore_room


@pytest.mark.asyncio
@pytest.mark.parametrize("agent_name", [ROUTER_AGENT_NAME, "general"])
async def test_configured_join_restores_schedules_for_every_bot(tmp_path: Path, agent_name: str) -> None:
    """Every bot restores the schedules it owns; only the owner account welcomes."""
    config = _bind_runtime(
        Config(
            agents={"general": {"display_name": "GeneralAgent", "role": "General assistant", "rooms": ["lobby"]}},
            models={"default": {"provider": "openai", "id": "test-model"}},
        ),
        tmp_path,
    )
    bot, restore_room = _bot_with_scheduled_task_runtime(agent_name, config, ())

    with (
        patch("mindroom.bot_room_lifecycle.get_joined_rooms", new_callable=AsyncMock, return_value=[]),
        patch(
            "mindroom.matrix.client_room_admin.join_room",
            new_callable=AsyncMock,
            return_value=RoomJoinOutcome.JOINED,
        ) as mock_join,
        patch(
            "mindroom.bot_room_lifecycle.BotRoomLifecycle.send_welcome_message_if_empty",
            new_callable=AsyncMock,
        ) as mock_welcome,
    ):
        await bot._room_lifecycle.join_configured_rooms()

    mock_join.assert_awaited_once_with(bot.client, "lobby")
    restore_room.assert_awaited_once_with(bot, "lobby")
    assert mock_welcome.await_count == int(agent_name == ROUTER_AGENT_NAME)


@pytest.mark.asyncio
async def test_router_restores_tasks_without_rejoining_existing_room(tmp_path: Path) -> None:
    """Restart setup runs even when the room is already joined."""
    config = _bind_runtime(Config(models={"default": {"provider": "openai", "id": "test-model"}}), tmp_path)
    bot, restore_room = _bot_with_scheduled_task_runtime(ROUTER_AGENT_NAME, config, ("lobby",))

    with (
        patch("mindroom.bot_room_lifecycle.get_joined_rooms", new_callable=AsyncMock, return_value=["lobby"]),
        patch("mindroom.matrix.client_room_admin.join_room", new_callable=AsyncMock) as mock_join,
        patch(
            "mindroom.bot_room_lifecycle.BotRoomLifecycle.send_welcome_message_if_empty",
            new_callable=AsyncMock,
        ) as mock_welcome,
    ):
        await bot._room_lifecycle.join_configured_rooms()

    mock_join.assert_not_awaited()
    restore_room.assert_awaited_once_with(bot, "lobby")
    mock_welcome.assert_awaited_once_with("lobby")


@pytest_asyncio.fixture
async def native_bot(tmp_path: Path) -> AsyncIterator[AgentBot]:
    """A running schedule owner with a real ephemeral runtime and fake Matrix transport."""
    config = _bind_runtime(Config(agents={"general": {"display_name": "General"}}), tmp_path)
    user_id = entity_ids(config, runtime_paths_for(config))["general"].full_id
    bot = _bot("general", config, (), user_id=user_id)
    bot.rooms = []
    bot.running = True
    bot._first_sync_done = True
    assert bot.client is not None
    runtime = bot.orchestrator
    try:
        yield bot
    finally:
        await runtime.scheduled_tasks.stop()
        await runtime._workflow_runtime.close_store()
        if runtime._open_journal is not None:
            await runtime._open_journal.close()


def _joined_member(*, direct: bool = False) -> dict[str, object]:
    return {
        "type": "m.room.member",
        "state_key": "@alice:localhost",
        "sender": "@alice:localhost",
        "event_id": "$alice_joined",
        "origin_server_ts": 1,
        "content": {"membership": "join", "is_direct": direct},
    }


def _native_reminder(room_id: str, owner: str, **workflow_updates: object) -> dict[str, Any]:
    workflow = ScheduledWorkflow(
        schedule_type="once",
        execute_at=datetime.now(UTC) + timedelta(hours=1),
        message="Water the plants",
        description="Plants",
        room_id=room_id,
        created_by="@alice:localhost",
    ).model_copy(update=workflow_updates)
    return scheduled_task_state_event(
        NATIVE_SLOT_ID,
        {
            "task_id": NATIVE_SLOT_ID,
            "owner": owner,
            "revision": "rev",
            "status": "pending",
            "workflow": workflow.model_dump_json(),
        },
        room_id=room_id,
        sender=owner,
    )


@pytest.mark.asyncio
async def test_startup_recovers_native_reminder_only_in_confirmed_leftover(native_bot: AgentBot) -> None:
    """Cleanup may leave a stale joined journal row, or skip a leave without proving retention."""
    bot = native_bot
    client = bot.client
    assert client is not None
    kept, outgoing, unknown, excluded = (f"!{name}:localhost" for name in ("dm", "outgoing", "unknown", "excluded"))
    joined = (outgoing, unknown, excluded, kept)
    client.rooms = {room_id: nio.MatrixRoom(room_id, client.user_id) for room_id in joined}
    client.joined_rooms = AsyncMock(return_value=nio.JoinedRoomsResponse(list(joined)))
    client.list_direct_rooms = AsyncMock(return_value=nio.DirectRoomsErrorResponse("No m.direct", "M_NOT_FOUND"))
    leaves = AsyncMock(return_value=True)
    release = asyncio.Event()
    kept_reads = 0
    bot._room_lifecycle.deps = replace(
        bot._room_lifecycle.deps,
        change_membership=leaves,
        get_cleanup_exclusions=AsyncMock(return_value={excluded}),
    )

    async def state(room_id: str) -> nio.RoomGetStateResponse | nio.RoomGetStateError:
        nonlocal kept_reads
        if room_id == unknown:
            return nio.RoomGetStateError("State unavailable", "M_UNKNOWN")
        if room_id == kept:
            kept_reads += 1
            if kept_reads == 2:
                await release.wait()  # Room setup must return before this read finishes.
        reminder = _native_reminder(room_id, client.user_id)
        legacy = scheduled_task_state_event("older", reminder["content"], room_id=room_id, sender=client.user_id)
        return nio.RoomGetStateResponse([_joined_member(direct=room_id == kept), reminder, legacy], room_id)

    client.room_get_state = AsyncMock(side_effect=state)
    position = AsyncMock(return_value=RoomMembershipPosition("join", 1))
    with patch.object(type(bot.journal_principal()), "ingestion_membership_position", position):
        async with asyncio.timeout(2):
            await bot.ensure_rooms()
            release.set()
            assert await wait_for_background_tasks(timeout=1, owner=bot._runtime_view)

    leaves.assert_awaited_once_with(outgoing, "leave")
    assert client.joined_rooms.await_count == 2  # No third inventory scan for recovery.
    scans = [call.args[0] for call in client.room_get_state.await_args_list]
    assert sorted(scans) == sorted([outgoing, unknown, kept, kept])  # DM probe, then the detached scan.
    runners = bot.orchestrator.scheduled_tasks._runners
    assert list(runners) == [NATIVE_SLOT_ID]  # The native sweep did not broaden legacy admission.
    runner, _ = runners[NATIVE_SLOT_ID]
    assert (runner.room_id, runner.owner) == (kept, "general")


@pytest.mark.asyncio
@pytest.mark.parametrize("interruption", ["shutdown", "new_epoch", "leave_during_read"])
async def test_reported_join_recovery_is_detached_and_epoch_bound(native_bot: AgentBot, interruption: str) -> None:
    """Admission need not wait on room reads; runtime shutdown cancels them before stopping the bot."""
    bot = native_bot
    client = bot.client
    assert client is not None
    room_id = "!reported:localhost"
    client.rooms[room_id] = nio.MatrixRoom(room_id, client.user_id)
    reading, release, finished = asyncio.Event(), asyncio.Event(), asyncio.Event()

    async def held_state(_room_id: str) -> nio.RoomGetStateResponse:
        reading.set()
        try:
            await release.wait()
        finally:
            finished.set()
        return nio.RoomGetStateResponse([_native_reminder(room_id, client.user_id)], room_id)

    client.room_get_state = AsyncMock(side_effect=held_state)
    admitted = RoomMembershipPosition("join", 7)
    first_check = RoomMembershipPosition("join", 8) if interruption == "new_epoch" else admitted
    position = AsyncMock(side_effect=[admitted, first_check, RoomMembershipPosition("leave", 8)])
    runtime = bot.orchestrator.scheduled_tasks
    with patch.object(type(bot.journal_principal()), "ingestion_membership_position", position):
        async with asyncio.timeout(2):
            await bot._apply_ingestion_membership(
                IngestionRecordAdmission(
                    IngestionRecordDisposition.ROOM_LIFECYCLE,
                    source=DepartureSource.REPORTED,
                    room_id=room_id,
                    previous_membership="leave",
                    membership="join",
                    membership_epoch=7,
                ),
            )
            if interruption == "new_epoch":
                assert await wait_for_background_tasks(timeout=1, owner=bot._runtime_view)
                client.room_get_state.assert_not_awaited()
            else:
                await reading.wait()
                if interruption == "shutdown":
                    await runtime.stop()
                    assert finished.is_set()
                else:
                    release.set()
                    assert await wait_for_background_tasks(timeout=1, owner=bot._runtime_view)
            assert not runtime._runners


@pytest.mark.asyncio
@pytest.mark.parametrize("scenario", ["plaintext", "encrypted", "expires", "edit", "classic"])
async def test_due_native_reminder_waits_for_sender_state_before_arming_or_sending(
    native_bot: AgentBot,
    monkeypatch: pytest.MonkeyPatch,
    scenario: str,
) -> None:
    """A due slot stays pending until the sender can fire it, and never fires a superseded revision."""
    bot = native_bot
    client = bot.client
    assert client is not None
    room_id = "!reminders:localhost"
    sliding = scenario != "classic"
    bot.config.matrix_sync = MatrixSyncConfig(mode="sliding" if sliding else "classic")
    now = datetime(2026, 4, 20, 9, tzinfo=UTC)
    clock = Mock(wraps=datetime)
    clock.now.side_effect = lambda _tz: now
    monkeypatch.setattr(scheduling_runtime, "datetime", clock)
    monkeypatch.setattr(scheduling_runtime, "_TASK_STATE_POLL_INTERVAL_SECONDS", 0.001)
    subscribed, ready = asyncio.Event(), asyncio.Event()
    _serve_due_slot(bot, room_id, now, scenario, subscribed, ready)
    room = nio.MatrixRoom(room_id, client.user_id, encrypted=scenario == "encrypted")
    if scenario in {"plaintext", "expires", "edit"}:
        client.rooms[room_id] = room
    runtime = bot.orchestrator.scheduled_tasks

    async def deliver(*_args: object, **_kwargs: object) -> ScheduledWorkflowOutcome:
        subscribed.set()  # On a regression, fail on the send, rather than timing out waiting for a subscription.
        if not sliding:
            assert room_id not in client.rooms
            client.rooms[room_id] = room  # Classic sync can observe the room after its already successful send.
        return ScheduledWorkflowOutcome(status="delivered")

    with (
        patch.object(scheduling_runtime, "_arm_scheduled_call", new=AsyncMock(return_value="armed")) as arm,
        patch("mindroom.scheduling.executor.execute_scheduled_workflow", new=AsyncMock(side_effect=deliver)) as send,
    ):
        async with asyncio.timeout(2):
            assert await runtime.restore_room(bot, room_id) == 1
            _, runner = runtime._runners[NATIVE_SLOT_ID]
            if scenario in {"plaintext", "encrypted", "expires"}:
                await subscribed.wait()
                arm.assert_not_awaited()
                send.assert_not_awaited()
                if scenario == "expires":
                    now += timedelta(seconds=86_401)
                else:
                    client.rooms[room_id] = room
                    ready.set()
            await runner

    if scenario == "expires":
        arm.assert_not_awaited()
        send.assert_not_awaited()
    else:
        send.assert_awaited_once()
        assert send.await_args.args[1].message == ("Feed the cat" if scenario == "edit" else "Water the plants")
        assert arm.await_count == int(scenario != "edit")
    assert client.room_put_state.await_args.kwargs["content"]["status"] == (
        "failed" if scenario == "expires" else "completed"
    )


def _serve_due_slot(
    bot: AgentBot,
    room_id: str,
    execute_at: datetime,
    scenario: str,
    subscribed: asyncio.Event,
    ready: asyncio.Event,
) -> None:
    client = bot.client
    assert client is not None
    slot = _native_reminder(room_id, client.user_id, execute_at=execute_at, pre_approved_call=scenario != "edit")
    serve_room_schedule_state(client, room_id, [slot, _joined_member()], sender=client.user_id)
    client.room_put_state = AsyncMock(return_value=nio.RoomPutStateResponse("$written", room_id))
    session = create_autospec(DurableSync, instance=True)
    session.client = client
    bot._ingestion_session = session

    async def subscribe(subscriptions: dict[str, object]) -> None:
        assert room_id in subscriptions
        subscribed.set()

    async def wait_for_room(_room: str) -> bool:
        if scenario == "edit":
            # The first successful probe can observe an edit between reads.
            edited = _native_reminder(room_id, client.user_id, execute_at=execute_at, message="Feed the cat")
            slot["content"].update(edited["content"], revision="edited")
        else:
            await ready.wait()
        return True

    session.update_sliding_subscriptions.side_effect = subscribe
    session.wait_for_room_ready.side_effect = wait_for_room
