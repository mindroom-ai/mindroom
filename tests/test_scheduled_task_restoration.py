"""Every bot hands the rooms it joins to the scheduled-task runtime, which restores the schedules it owns."""

from __future__ import annotations

import asyncio
from functools import partial
from types import SimpleNamespace
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, patch

import nio
import pytest
import pytest_asyncio

from mindroom.background_tasks import wait_for_background_tasks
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
from mindroom.matrix_content_keys import SCHEDULED_TASK_EVENT_TYPE
from tests.bot_helpers import make_test_agent_bot
from tests.runtime_fixture_helpers import bind_runtime_paths, make_matrix_client_mock, runtime_paths_for
from tests.scheduling_helpers import persist_schedule_writer, scheduled_task_state_event, serve_task_state_events
from tests.support.config_reload import orchestrator_runtime_paths
from tests.support.turn_deps import install_runtime_journal_support
from tests.test_scheduled_task_runtime import TASK_ID, _SharedRoom, _workflow

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Callable
    from pathlib import Path

    from mindroom.bot import AgentBot


def _bind_runtime(config: Config, tmp_path: Path) -> Config:
    return bind_runtime_paths(config, orchestrator_runtime_paths(tmp_path, config_path=tmp_path / "config.yaml"))


type _BotFactory = Callable[[str, Config, tuple[str, ...]], tuple[AgentBot, AsyncMock]]


@pytest_asyncio.fixture
async def bot_factory() -> AsyncIterator[_BotFactory]:
    """Own the runtime resources that these lightweight, never-started bots borrow."""
    bots: list[AgentBot] = []

    def make_bot(agent_name: str, config: Config, joined_room_ids: tuple[str, ...]) -> tuple[AgentBot, AsyncMock]:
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
        bots.append(bot)
        return bot, restore_room

    try:
        yield make_bot
    finally:
        for bot in reversed(bots):
            runtime = bot.orchestrator
            try:
                await runtime._workflow_runtime.close_store()
            finally:
                if runtime._open_journal is not None:
                    await runtime._open_journal.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("agent_name", [ROUTER_AGENT_NAME, "general"])
async def test_configured_join_restores_schedules_for_every_bot(
    tmp_path: Path,
    agent_name: str,
    bot_factory: _BotFactory,
) -> None:
    """Every bot restores the schedules it owns; only the owner account welcomes."""
    config = _bind_runtime(
        Config(
            agents={"general": {"display_name": "GeneralAgent", "role": "General assistant", "rooms": ["lobby"]}},
            models={"default": {"provider": "openai", "id": "test-model"}},
        ),
        tmp_path,
    )
    bot, restore_room = bot_factory(agent_name, config, ())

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
async def test_router_restores_tasks_without_rejoining_existing_room(tmp_path: Path, bot_factory: _BotFactory) -> None:
    """Restart setup runs even when the room is already joined."""
    config = _bind_runtime(Config(models={"default": {"provider": "openai", "id": "test-model"}}), tmp_path)
    bot, restore_room = bot_factory(ROUTER_AGENT_NAME, config, ("lobby",))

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


@pytest.mark.asyncio
@pytest.mark.parametrize("state", ["first_sync", "current", "superseded"])
async def test_only_current_reported_join_after_first_sync_queues_recovery(
    tmp_path: Path,
    bot_factory: _BotFactory,
    state: str,
) -> None:
    """Recheck the epoch off-ingestion; do not sweep first-sync baselines or read /joined_rooms."""
    room_id = "!public:localhost"
    bot, restore_room = bot_factory("general", _bind_runtime(Config(), tmp_path), (room_id,))
    bot._first_sync_done = state != "first_sync"
    admission = IngestionRecordAdmission(
        IngestionRecordDisposition.ROOM_LIFECYCLE,
        source=DepartureSource.REPORTED,
        room_id=room_id,
        previous_membership="leave",
        membership="join",
        previous_membership_epoch=1,
        membership_epoch=2,
    )
    checking, release = asyncio.Event(), asyncio.Event()
    calls = 0

    async def position(_room_id: str) -> RoomMembershipPosition:
        nonlocal calls
        calls += 1
        if calls == 1:
            return RoomMembershipPosition("join", 2)
        checking.set()
        await release.wait()
        return RoomMembershipPosition("join", 3 if state == "superseded" else 2)

    with (
        patch.object(
            type(bot.journal_principal()),
            "ingestion_membership_position",
            new=AsyncMock(side_effect=position),
        ),
        patch.object(bot, "current_joined_room_ids", new=AsyncMock()) as joined_rooms,
    ):
        async with asyncio.timeout(3):
            await bot._apply_ingestion_membership(admission)
            restore_room.assert_not_awaited()
            if state != "first_sync":
                await checking.wait()
                release.set()
                await wait_for_background_tasks(timeout=2, owner=bot._runtime_view)
    joined_rooms.assert_not_awaited()
    if state == "current":
        restore_room.assert_awaited_once_with(bot, room_id)
    else:
        restore_room.assert_not_awaited()


@pytest.mark.asyncio
async def test_setup_refreshes_legacy_authority_after_a_responder_leaves(
    tmp_path: Path,
    bot_factory: _BotFactory,
) -> None:
    """An initially eligible responder who leaves during setup must not receive a router-owned legacy job."""
    room_id = "!managed:localhost"
    config = _bind_runtime(Config(), tmp_path)
    bot, restore = bot_factory(ROUTER_AGENT_NAME, config, (room_id,))
    assert bot.client is not None
    router_id = bot.client.user_id
    responder_id = "@mindroom_general:localhost"
    paths = runtime_paths_for(config)
    persist_schedule_writer(paths, router_id)
    room = _SharedRoom({router_id: 100, responder_id: 50}, room_id=room_id)
    room._put(
        SCHEDULED_TASK_EVENT_TYPE,
        "old",
        {
            "workflow": _workflow(due=False).model_copy(update={"room_id": room_id}).model_dump_json(),
        },
        router_id,
    )
    bot.client = room.client(router_id)
    setup = bot.orchestrator._rooms
    runtime = bot.orchestrator.scheduled_tasks
    restore.side_effect = partial(type(runtime).restore_room, runtime)

    async def join_router() -> set[str]:
        await bot._restore_joined_room(room_id)
        return set()

    async def leave_responder() -> None:
        bot.client.room_put_state.assert_not_awaited()
        room._put("m.room.member", responder_id, {"membership": "leave"}, responder_id)

    with (
        patch.object(setup, "ensure_rooms_exist", new=AsyncMock(return_value={})),
        patch.object(setup, "ensure_server_emoji_room", new=AsyncMock()),
        patch.object(setup, "_ensure_room_invitations", new=AsyncMock()),
        patch.object(setup, "resolve_aliases"),
        patch.object(setup, "refresh_agent_reply_memberships", new=AsyncMock()),
        patch.object(setup, "publish_room_state", new=AsyncMock()),
        patch.object(bot._room_lifecycle, "join_configured_rooms", new=AsyncMock(side_effect=join_router)),
        patch("mindroom.scheduling.legacy_upgrade._upgrade_legacy_event", new=AsyncMock()) as upgrade,
    ):
        upgrade.side_effect = lambda _client, fresh, *_args: _assert_departed(fresh, responder_id)
        await setup.setup([bot, SimpleNamespace(agent_name="general", ensure_rooms=leave_responder)])
        await wait_for_background_tasks(timeout=2, owner=bot._runtime_view)
    upgrade.assert_awaited_once()


def _assert_departed(room: nio.MatrixRoom, user_id: str) -> None:
    assert user_id not in room.users


@pytest.mark.asyncio
async def test_setup_also_restores_a_still_joined_unconfigured_room_once(
    tmp_path: Path,
    bot_factory: _BotFactory,
) -> None:
    """A retained manual room has no configured join callback; a configured room must not be scanned twice."""
    config = _bind_runtime(Config(models={"default": {"provider": "openai", "id": "test-model"}}), tmp_path)
    room_id = "!manual-dm:localhost"
    bot, restore_room = bot_factory(ROUTER_AGENT_NAME, config, ("lobby", room_id))
    with (
        patch("mindroom.bot_room_lifecycle.get_joined_rooms", new=AsyncMock(return_value=["lobby", room_id])),
        patch("mindroom.bot.get_joined_rooms", new=AsyncMock(return_value=["lobby", room_id])),
        patch("mindroom.matrix.client_room_admin.join_room", new=AsyncMock(return_value=RoomJoinOutcome.JOINED)),
        patch("mindroom.bot_room_lifecycle.BotRoomLifecycle.send_welcome_message_if_empty", new=AsyncMock()),
    ):
        await bot.ensure_rooms()

    assert [call.args for call in restore_room.await_args_list] == [(bot, "lobby"), (bot, room_id)]


@pytest.mark.asyncio
@pytest.mark.parametrize("blocked_by", ["another_bot", "another_rooms_legacy_state"])
async def test_room_setup_restores_native_schedule_before_unrelated_work(
    tmp_path: Path,
    blocked_by: str,
    bot_factory: _BotFactory,
) -> None:
    """An already joined room's native slot must be runnable before unrelated work completes."""
    room_id = "!native:localhost"
    legacy_room_id = "!a-legacy:localhost"  # Sorts before the native room in the old sweep.
    config = _bind_runtime(Config(), tmp_path)
    bot, restore = bot_factory(ROUTER_AGENT_NAME, config, (legacy_room_id, room_id))
    runtime = bot.orchestrator.scheduled_tasks
    restore.side_effect = partial(type(runtime).restore_room, runtime)
    entered, unblock = asyncio.Event(), asyncio.Event()
    assert bot.client is not None
    user_id = bot.client.user_id
    paths = runtime_paths_for(config)
    persist_schedule_writer(paths, user_id)
    workflow = _workflow(due=False).model_copy(update={"room_id": room_id})
    state = {
        room_id: [
            scheduled_task_state_event(
                TASK_ID,
                {"status": "pending", "owner": user_id, "workflow": workflow.model_dump_json()},
                room_id=room_id,
                sender=user_id,
            ),
        ],
        legacy_room_id: [
            {
                "type": "com.mindroom.scheduled.task",
                "state_key": "slow",
                "sender": user_id,
                "event_id": "$source",
                "content": {"workflow": workflow.model_copy(update={"room_id": legacy_room_id}).model_dump_json()},
            },
        ],
    }

    async def get_state(room_id: str) -> nio.RoomGetStateResponse:
        member = {
            "type": "m.room.member",
            "state_key": user_id,
            "sender": user_id,
            "content": {"membership": "join"},
            "event_id": "$joined",
            "origin_server_ts": 1,
        }
        return nio.RoomGetStateResponse([member, *state[room_id]], room_id)

    async def get_event(room_id: str, event_type: str, state_key: str = "") -> nio.Response:
        if (
            room_id == legacy_room_id
            and (event_type, state_key) == (SCHEDULED_TASK_EVENT_TYPE, "slow")
            and blocked_by == "another_rooms_legacy_state"
        ):
            entered.set()
            await unblock.wait()
        return nio.RoomGetStateEventError("missing", "M_NOT_FOUND")

    async def join_router() -> set[str]:
        if blocked_by == "another_rooms_legacy_state":
            await bot._restore_joined_room(legacy_room_id)
        await bot._restore_joined_room(room_id)
        return set()

    async def join_other_bot() -> None:
        entered.set()
        await unblock.wait()

    others = [SimpleNamespace(agent_name="other", ensure_rooms=join_other_bot)] if blocked_by == "another_bot" else []
    setup = bot.orchestrator._rooms
    serve_task_state_events(bot.client, sender=user_id)
    with (
        patch.object(bot.client, "room_get_state", new=AsyncMock(side_effect=get_state)),
        patch.object(bot.client, "room_get_state_event", new=AsyncMock(side_effect=get_event)),
        patch.object(setup, "ensure_rooms_exist", new=AsyncMock(return_value={})),
        patch.object(setup, "ensure_server_emoji_room", new=AsyncMock()),
        patch.object(setup, "_ensure_room_invitations", new=AsyncMock()),
        patch.object(setup, "resolve_aliases"),
        patch.object(setup, "refresh_agent_reply_memberships", new=AsyncMock()),
        patch.object(setup, "publish_room_state", new=AsyncMock()),
        patch.object(bot._room_lifecycle, "join_configured_rooms", new=AsyncMock(side_effect=join_router)),
        patch.object(bot, "current_joined_room_ids", new=AsyncMock(return_value=frozenset(state))),
    ):
        try:
            async with asyncio.timeout(4), asyncio.TaskGroup() as group:
                setup_task = group.create_task(setup.setup([bot, *others]))
                await entered.wait()
                try:
                    assert TASK_ID in runtime._runners
                    if blocked_by == "another_rooms_legacy_state":
                        await setup_task  # Publication is also independent of the upgrade read.
                finally:
                    unblock.set()
                    await wait_for_background_tasks(timeout=2, owner=bot._runtime_view)
        finally:
            await runtime.stop()
