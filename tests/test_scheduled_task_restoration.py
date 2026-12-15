"""Every bot hands the rooms it joins to the scheduled-task runtime, which restores the schedules it owns."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, cast
from unittest.mock import AsyncMock, patch

import nio
import pytest

from mindroom.config.main import Config
from mindroom.constants import ROUTER_AGENT_NAME
from mindroom.event_journal.models import (
    DepartureSource,
    IngestionRecordAdmission,
    IngestionRecordDisposition,
    RoomMembershipPosition,
)
from mindroom.matrix.client_room_admin import RoomJoinOutcome
from mindroom.matrix.users import AgentMatrixUser
from tests.bot_helpers import make_test_agent_bot
from tests.runtime_fixture_helpers import bind_runtime_paths, make_matrix_client_mock, runtime_paths_for
from tests.support.config_reload import orchestrator_runtime_paths
from tests.support.turn_deps import install_runtime_journal_support

if TYPE_CHECKING:
    from pathlib import Path

    from mindroom.bot import AgentBot
    from tests.runtime_fakes import ReadyRuntime


def _bind_runtime(config: Config, tmp_path: Path) -> Config:
    return bind_runtime_paths(config, orchestrator_runtime_paths(tmp_path, config_path=tmp_path / "config.yaml"))


def _bot_with_scheduled_task_runtime(
    agent_name: str,
    config: Config,
    joined_room_ids: tuple[str, ...],
) -> tuple[AgentBot, AsyncMock]:
    """Return a bot whose orchestrator's scheduled-task runtime records each restored room."""
    user = AgentMatrixUser(
        agent_name=agent_name,
        user_id=f"@{agent_name}:mindroom.com",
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
    restore_room.assert_not_awaited()
    with patch.object(bot, "current_joined_room_ids", new=AsyncMock(return_value=frozenset({"lobby"}))):
        await bot.restore_room_schedules()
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
    restore_room.assert_not_awaited()
    with patch.object(bot, "current_joined_room_ids", new=AsyncMock(return_value=frozenset({"lobby"}))):
        await bot.restore_room_schedules()
    restore_room.assert_awaited_once_with(bot, "lobby")
    mock_welcome.assert_awaited_once_with("lobby")


@pytest.mark.asyncio
async def test_reported_join_queues_schedule_recovery_without_waiting_for_it(tmp_path: Path) -> None:
    """A join reported by sync (not a local membership command) also recovers the room."""
    room_id = "!public:localhost"
    config = _bind_runtime(Config(), tmp_path)
    bot, restore_room = _bot_with_scheduled_task_runtime("general", config, (room_id,))
    # The recovery can wait behind setup, but admission is already complete.
    orchestrator = cast("ReadyRuntime", bot.orchestrator)
    orchestrator._rooms._memberships_ready.clear()
    called = asyncio.Event()
    restore_room.side_effect = lambda *_args: called.set()
    admission = IngestionRecordAdmission(
        IngestionRecordDisposition.ROOM_LIFECYCLE,
        source=DepartureSource.REPORTED,
        room_id=room_id,
        previous_membership="leave",
        membership="join",
        previous_membership_epoch=1,
        membership_epoch=1,
    )
    with (
        patch.object(
            type(bot.journal_principal()),
            "ingestion_membership_position",
            new=AsyncMock(
                return_value=RoomMembershipPosition("join", 1),
            ),
        ),
        patch.object(bot, "current_joined_room_ids", new=AsyncMock(return_value=frozenset({room_id}))),
    ):
        async with asyncio.timeout(2):
            await bot._apply_ingestion_membership(admission)
            restore_room.assert_not_awaited()
            orchestrator._rooms._memberships_ready.set()
            await called.wait()
    restore_room.assert_awaited_once_with(bot, room_id)


@pytest.mark.asyncio
async def test_setup_recovers_schedules_only_after_all_managed_memberships_are_reconciled(tmp_path: Path) -> None:
    """The router may join first, but must not elect a bot that the same pass is about to remove."""
    room_id = "!managed:localhost"
    config = _bind_runtime(Config(), tmp_path)
    router, restore_room = _bot_with_scheduled_task_runtime(ROUTER_AGENT_NAME, config, (room_id,))
    leaving, _ = _bot_with_scheduled_task_runtime("general", config, (room_id,))
    orchestrator = cast("ReadyRuntime", router.orchestrator)
    router.rooms = [room_id]

    async def join_router() -> None:
        await router._restore_joined_room(room_id)

    async def leave() -> None:
        assert leaving.client is not None
        leaving.client.rooms.clear()

    async def check_restored(bot: AgentBot, restored_room_id: str) -> int:
        assert bot is router
        assert restored_room_id == room_id
        assert leaving.client is not None
        assert room_id not in leaving.client.rooms
        return 0

    restore_room.side_effect = check_restored
    with (
        patch.object(orchestrator._rooms, "ensure_rooms_exist", new=AsyncMock(return_value={})),
        patch.object(orchestrator._rooms, "ensure_server_emoji_room", new=AsyncMock()),
        patch.object(orchestrator._rooms, "_ensure_room_invitations", new=AsyncMock()),
        patch.object(orchestrator._rooms, "resolve_aliases"),
        patch.object(orchestrator._rooms, "refresh_agent_reply_memberships", new=AsyncMock()),
        patch.object(orchestrator._rooms, "publish_room_state", new=AsyncMock()),
        patch.object(router._room_lifecycle, "join_configured_rooms", new=AsyncMock(side_effect=join_router)),
        patch.object(leaving._room_lifecycle, "join_configured_rooms", new=AsyncMock()),
        patch.object(leaving._room_lifecycle, "leave_unconfigured_rooms", new=AsyncMock(side_effect=leave)),
        patch.object(router, "current_joined_room_ids", new=AsyncMock(return_value=frozenset({room_id}))),
        patch.object(leaving, "current_joined_room_ids", new=AsyncMock(return_value=frozenset())),
    ):
        await orchestrator._rooms.setup([router, leaving])
    restore_room.assert_awaited_once_with(router, room_id)


@pytest.mark.asyncio
async def test_setup_also_restores_a_still_joined_unconfigured_room_once(tmp_path: Path) -> None:
    """A retained manual room has no configured join callback; a configured room must not be scanned twice."""
    config = _bind_runtime(Config(models={"default": {"provider": "openai", "id": "test-model"}}), tmp_path)
    room_id = "!manual-dm:localhost"
    bot, restore_room = _bot_with_scheduled_task_runtime(ROUTER_AGENT_NAME, config, ("lobby", room_id))
    with (
        patch("mindroom.bot_room_lifecycle.get_joined_rooms", new=AsyncMock(return_value=["lobby", room_id])),
        patch("mindroom.bot.get_joined_rooms", new=AsyncMock(return_value=["lobby", room_id])),
        patch("mindroom.matrix.client_room_admin.join_room", new=AsyncMock(return_value=RoomJoinOutcome.JOINED)),
        patch("mindroom.bot_room_lifecycle.BotRoomLifecycle.send_welcome_message_if_empty", new=AsyncMock()),
    ):
        await bot.ensure_rooms()
        await bot.restore_room_schedules()

    assert [call.args for call in restore_room.await_args_list] == [(bot, room_id), (bot, "lobby")]
