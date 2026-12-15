"""Every bot hands the rooms it joins to the scheduled-task runtime, which restores the schedules it owns."""

from __future__ import annotations

import asyncio
from contextlib import nullcontext
from dataclasses import replace
from functools import partial
from types import SimpleNamespace
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, patch

import nio
import pytest
import pytest_asyncio
from aiohttp import ClientError
from structlog.testing import capture_logs

from mindroom.background_tasks import wait_for_background_tasks
from mindroom.config.agent import AgentConfig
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
from mindroom.scheduling.slots import migrated_slot_id, schedule_address
from tests.bot_helpers import make_test_agent_bot
from tests.runtime_fixture_helpers import bind_runtime_paths, make_matrix_client_mock, runtime_paths_for
from tests.scheduling_helpers import (
    TASK_ID,
    SharedRoom,
    delivered_workflow,
    make_workflow,
    persist_schedule_writer,
    scheduled_task_state_event,
    serve_task_state_events,
)
from tests.support.config_reload import orchestrator_runtime_paths
from tests.support.turn_deps import install_runtime_journal_support
from tests.test_room_invites import _cache_current_invite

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
        persist_schedule_writer(runtime_paths_for(config), user.user_id, entity_name=agent_name)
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
@pytest.mark.parametrize("state", ["first_sync", "current", "superseded", "stopping"])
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
    checking, release, finished = asyncio.Event(), asyncio.Event(), asyncio.Event()
    calls = 0

    async def position(_room_id: str) -> RoomMembershipPosition:
        nonlocal calls
        calls += 1
        if calls == 1:
            return RoomMembershipPosition("join", 2)
        checking.set()
        try:
            await release.wait()
        finally:
            finished.set()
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
                try:
                    if state == "stopping":
                        await bot.orchestrator.scheduled_tasks.stop()
                        assert finished.is_set(), "scheduler stop left the reported join recovery running"
                finally:
                    release.set()
                    assert await wait_for_background_tasks(timeout=2, owner=bot._runtime_view)
    joined_rooms.assert_not_awaited()
    if state == "current":
        restore_room.assert_awaited_once_with(bot, room_id)
    else:
        restore_room.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("abort_setup", [False, True])
async def test_sync_invite_does_not_give_a_router_schedule_to_an_outgoing_agent(
    tmp_path: Path,
    bot_factory: _BotFactory,
    abort_setup: bool,
) -> None:
    """Autoaccept runs outside room setup, while the mentioned agent still appears joined."""
    room_id = "!managed:localhost"
    config = _bind_runtime(
        Config(
            agents={
                "general": AgentConfig(display_name="General"),
                "helper": AgentConfig(display_name="Helper", rooms=[] if abort_setup else [room_id]),
            },
        ),
        tmp_path,
    )
    router, _ = bot_factory(ROUTER_AGENT_NAME, config, ())
    outgoing, _ = bot_factory("general", config, (room_id,))
    helper, restore = bot_factory("helper", config, ())
    bots = {bot.agent_name: bot for bot in (router, outgoing, helper)}
    router_id, outgoing_id, helper_id = (bot.agent_user.user_id for bot in (router, outgoing, helper))
    room = SharedRoom({router_id: 100, outgoing_id: 60, helper_id: 60}, room_id=room_id)
    room._put("m.room.member", helper_id, {"membership": "invite"}, router_id)
    workflow = make_workflow(due=False).model_copy(update={"room_id": room_id, "message": "@general water the plants"})
    source = SCHEDULED_TASK_EVENT_TYPE, "old"
    room._put(*source, {"workflow": workflow.model_dump_json()}, router_id)
    helper.client = client = room.client(helper_id)
    helper.running = True
    client.rooms = {}
    invitation = _cache_current_invite(helper, room_id, router_id)
    event = nio.InviteEvent.parse_event(
        {"type": "m.room.member", "sender": router_id, "state_key": helper_id, "content": {"membership": "invite"}},
    )
    assert isinstance(event, nio.InviteEvent)
    setup, runtime = helper.orchestrator._rooms, helper.orchestrator.scheduled_tasks
    runtime.bots = lambda: bots
    restore.side_effect = partial(type(runtime).restore_room, runtime)
    invited, finish = asyncio.Event(), asyncio.Event()

    async def hold_setup(*_args: object) -> None:
        invited.set()
        await finish.wait()
        if abort_setup:
            msg = "room setup failed"
            raise RuntimeError(msg)
        room._put("m.room.member", outgoing_id, {"membership": "leave"}, outgoing_id)

    async def join(_: str, __: str, **_kwargs: object) -> bool:
        room._put("m.room.member", helper_id, {"membership": "join"}, helper_id)
        return True

    with (
        patch.object(setup, "ensure_rooms_exist", new=AsyncMock(return_value={})),
        patch.object(setup, "ensure_server_emoji_room", new=AsyncMock()),
        patch.object(setup, "_ensure_room_invitations", side_effect=hold_setup),
        patch.object(setup, "refresh_agent_reply_memberships", new=AsyncMock()),
        patch.object(setup, "publish_room_state", new=AsyncMock()),
        patch.object(helper._room_lifecycle, "deps", replace(helper._room_lifecycle.deps, change_membership=join)),
        patch.object(helper._room_lifecycle, "_send_managed_room_notice", new=AsyncMock()),
        patch.object(helper, "ensure_rooms", new=AsyncMock()),
    ):
        setup_task = asyncio.create_task(setup.setup([helper]))
        try:
            async with asyncio.timeout(4):
                await invited.wait()
                await helper._room_lifecycle.on_invite(invitation, event)
                assert await wait_for_background_tasks(timeout=2, owner=helper._runtime_view)
            [slot] = runtime._runners
            assert room.task(slot)["content"]["owner"] == helper_id
        finally:
            finish.set()
            try:
                with pytest.raises(RuntimeError, match="room setup failed") if abort_setup else nullcontext():
                    await setup_task
            finally:
                await runtime.stop()


@pytest.mark.asyncio
async def test_router_schedule_retries_when_a_dm_responder_joins(tmp_path: Path, bot_factory: _BotFactory) -> None:
    """The room's direct marker, not stale configured rooms or an unknown read, proves DM retention."""
    room_id = "!direct:localhost"
    config = _bind_runtime(Config(agents={"general": AgentConfig(display_name="General")}), tmp_path)
    router, restore_router = bot_factory(ROUTER_AGENT_NAME, config, (room_id,))
    helper, restore_helper = bot_factory("general", config, ())
    router_id, helper_id = router.agent_user.user_id, helper.agent_user.user_id
    room = SharedRoom({router_id: 100, helper_id: 60}, room_id=room_id)
    router.client, helper.client = room.client(router_id), room.client(helper_id)
    helper.running = True
    room._put("m.room.member", helper_id, {"membership": "invite"}, router_id)
    source = SCHEDULED_TASK_EVENT_TYPE, "old"
    payload = {"workflow": make_workflow(due=False).model_copy(update={"room_id": room_id}).model_dump_json()}
    room._put(*source, payload, router_id)
    runtime = router.orchestrator.scheduled_tasks
    runtime.bots = lambda: {ROUTER_AGENT_NAME: router, "general": helper}
    restore_router.side_effect = restore_helper.side_effect = partial(type(runtime).restore_room, runtime)
    try:
        with capture_logs() as logs:
            await router._restore_joined_room(room_id)
            assert await wait_for_background_tasks(timeout=2, owner=router._runtime_view)
        assert any(log["event"] == "scheduled_task_upgrade_blocked" for log in logs)
        assert room.events[source]["content"] == payload

        room._put("m.room.member", helper_id, {"membership": "join", "is_direct": True}, helper_id)
        await helper._restore_joined_room(room_id)
        assert await wait_for_background_tasks(timeout=2, owner=helper._runtime_view)
        assert room.task(migrated_slot_id(room_id, "old"))["content"]["owner"] == helper_id
        assert room.events[source]["content"] == {}
    finally:
        await runtime.stop()


@pytest.mark.asyncio
@pytest.mark.parametrize("retained_alternate", [True, False])
@pytest.mark.parametrize("transport_error", [TimeoutError, ClientError, nio.LocalProtocolError])
async def test_failed_router_dm_probe_preserves_eligible_heir_and_independent_schedule(
    tmp_path: Path,
    bot_factory: _BotFactory,
    retained_alternate: bool,
    transport_error: type[Exception],
) -> None:
    """Skip the unproved candidate, and leave the router's source untouched only if no heir is proven."""
    room_id = "!mixed-legacy:localhost"
    config = _bind_runtime(
        Config(
            agents={
                "dm_candidate": AgentConfig(display_name="DM Candidate"),
                "owner": AgentConfig(display_name="Owner", rooms=[room_id] if retained_alternate else []),
            },
        ),
        tmp_path,
    )
    router, restore = bot_factory(ROUTER_AGENT_NAME, config, (room_id,))
    candidate, _ = bot_factory("dm_candidate", config, (room_id,))
    owner, _ = bot_factory("owner", config, (room_id,))
    bots = {bot.agent_name: bot for bot in (router, candidate, owner)}
    room = SharedRoom({bot.agent_user.user_id: 100 for bot in bots.values()}, room_id=room_id)
    for bot in bots.values():
        bot.client = room.client(bot.agent_user.user_id)
    candidate.running = owner.running = True
    assert candidate.client is not None
    payload = {"workflow": make_workflow(due=False).model_copy(update={"room_id": room_id}).model_dump_json()}
    source = SCHEDULED_TASK_EVENT_TYPE, "router-source"
    room._put(*source, payload, router.agent_user.user_id)
    independent = SCHEDULED_TASK_EVENT_TYPE, "agent-source"
    room._put(*independent, payload, owner.agent_user.user_id)
    runtime = router.orchestrator.scheduled_tasks
    runtime.bots = lambda: bots
    restore.side_effect = partial(type(runtime).restore_room, runtime)
    try:
        probe = AsyncMock(side_effect=transport_error)
        with patch.object(candidate.client, "list_direct_rooms", new=probe):
            await router._restore_joined_room(room_id)
            assert await wait_for_background_tasks(timeout=2, owner=router._runtime_view)
        probe.assert_awaited_once()
        agent_slot = migrated_slot_id(room_id, independent[1])
        router_slot = migrated_slot_id(room_id, source[1])
        if retained_alternate:
            assert room.task(router_slot)["content"]["owner"] == owner.agent_user.user_id
            assert set(runtime._runners) == {agent_slot, router_slot}
        else:
            assert schedule_address(router_slot) not in room.events
            assert not runtime._runners
        assert room.events[source]["content"] == ({} if retained_alternate else payload)
        assert room.events[independent]["content"] == {}
        content = room.task(agent_slot)["content"]
        assert (content["status"], content["owner"]) == ("pending", owner.agent_user.user_id)
    finally:
        await runtime.stop()


@pytest.mark.asyncio
@pytest.mark.parametrize("state", ["slot", "legacy", "partial"])
async def test_router_startup_leaves_the_outgoing_owners_overdue_schedule_pending(
    tmp_path: Path,
    bot_factory: _BotFactory,
    state: str,
) -> None:
    """The router's early join is not a validated restore for a responder awaiting cleanup."""
    room_id = "!outgoing:localhost"
    config = _bind_runtime(Config(agents={"owner": AgentConfig(display_name="Owner")}), tmp_path)
    router, restore_router = bot_factory(ROUTER_AGENT_NAME, config, ())
    owner, restore_owner = bot_factory("owner", config, (room_id,))
    router_id, owner_id = router.agent_user.user_id, owner.agent_user.user_id
    room = SharedRoom({router_id: 100, owner_id: 60}, room_id=room_id)
    router.client, owner.client = room.client(router_id), room.client(owner_id)
    owner.running = owner._first_sync_done = True
    source = SCHEDULED_TASK_EVENT_TYPE, "old"
    slot = migrated_slot_id(room_id, source[1])
    payload = {
        "workflow": make_workflow().model_copy(update={"room_id": room_id}).model_dump_json(),
        "status": "pending",
    }
    if state != "slot":
        room._put(*source, payload, owner_id)
    if state != "legacy":
        room._put(
            *schedule_address(slot),
            {**payload, "owner": owner_id, "task_id": slot, "legacy_id": source[1], "revision": "r"},
            router_id,
        )
    runtime = router.orchestrator.scheduled_tasks
    runtime.bots = lambda: {ROUTER_AGENT_NAME: router, "owner": owner}
    restore_router.side_effect = restore_owner.side_effect = partial(type(runtime).restore_room, runtime)
    try:
        with (
            patch("mindroom.scheduling.executor.execute_scheduled_workflow", new=delivered_workflow()) as execute,
            patch.object(owner, "retains_joined_room", wraps=owner.retains_joined_room) as retains,
            patch.object(owner, "awaiting_room_state", new=AsyncMock(return_value=False)),
        ):
            await router._restore_joined_room(room_id)
            assert await wait_for_background_tasks(timeout=2, owner=router._runtime_view)
            assert not runtime._runners
            execute.assert_not_awaited()
            content = room.task(slot)["content"]
            assert (content["status"], content["owner"]) == ("pending", owner_id)
            if state == "slot":
                retains.assert_not_awaited()
            else:
                retains.assert_awaited_once_with(room_id)
                assert room.events[source]["content"] == {}

            config.agents["owner"] = AgentConfig(display_name="Owner", rooms=[room_id])
            await owner._restore_joined_room(room_id)
            if runner := runtime._runners.get(slot):
                await asyncio.wait_for(runner[1], timeout=2)
            assert room.task(slot)["content"]["status"] == "completed"
            execute.assert_awaited_once()
            assert execute.await_args.args[0] is owner.client
            assert execute.await_args.args[6] == source[1]
    finally:
        await runtime.stop()


@pytest.mark.asyncio
async def test_managed_setup_and_responder_restore_do_not_wait_for_a_router_leftover(
    tmp_path: Path,
    bot_factory: _BotFactory,
) -> None:
    """Keep the router's existing inventory, but never put its leftover read on the managed setup path."""
    manual, later, native = "!manual:localhost", "!other-leftover:localhost", "!native:localhost"
    config = _bind_runtime(Config(agents={"helper": AgentConfig(display_name="Helper", rooms=[native])}), tmp_path)
    router, restore_router = bot_factory(ROUTER_AGENT_NAME, config, ("lobby", manual, later))
    helper, restore_helper = bot_factory("helper", config, (native,))
    helper.rooms = [native]
    helper_id = helper.agent_user.user_id
    room = SharedRoom({helper_id: 100}, room_id=native)
    helper.client = room.client(helper_id)
    workflow = make_workflow(due=False).model_copy(update={"room_id": native})
    room._put(
        *schedule_address(TASK_ID),
        {
            "task_id": TASK_ID,
            "owner": helper_id,
            "status": "pending",
            "revision": "r",
            "workflow": workflow.model_dump_json(),
        },
        helper_id,
    )
    runtime, setup = router.orchestrator.scheduled_tasks, router.orchestrator._rooms
    runtime.bots = lambda: {ROUTER_AGENT_NAME: router, "helper": helper}
    restore_router.side_effect = restore_helper.side_effect = partial(type(runtime).restore_room, runtime)
    entered, finished, release = asyncio.Event(), asyncio.Event(), asyncio.Event()
    assert router.client is not None
    router.client.joined_rooms.return_value = nio.JoinedRoomsResponse(["lobby", manual, later])
    helper.client.joined_rooms.return_value = nio.JoinedRoomsResponse([native])

    async def read_router(room_id: str) -> nio.RoomGetStateResponse:
        if room_id == manual:
            entered.set()
            try:
                await release.wait()
            finally:
                finished.set()
        return nio.RoomGetStateResponse([], room_id)

    router.client.room_get_state.side_effect = read_router
    with (
        patch.object(setup, "owner_client", return_value=router.client),
        patch("mindroom.orchestration.rooms.reconcile_managed_rooms", new=AsyncMock(return_value={})) as managed,
        patch.object(setup, "ensure_rooms_exist", new=AsyncMock(return_value={})),
        patch.object(setup, "ensure_server_emoji_room", new=AsyncMock()),
        patch.object(setup, "_ensure_room_invitations", new=AsyncMock()) as invitations,
        patch.object(setup, "resolve_aliases"),
        patch.object(setup, "refresh_agent_reply_memberships", new=AsyncMock()),
        patch.object(setup, "publish_room_state", new=AsyncMock()),
        patch("mindroom.bot_room_lifecycle.BotRoomLifecycle.send_welcome_message_if_empty", new=AsyncMock()),
    ):
        try:
            async with asyncio.timeout(4), asyncio.TaskGroup() as group:
                setup_task = group.create_task(setup.setup([router, helper]))
                await entered.wait()
                await setup_task
                managed.assert_awaited_once()
                invitations.assert_awaited_once()
                assert runtime._runners[TASK_ID][0].owner == "helper"
                assert not finished.is_set()
                await runtime.stop()
                assert finished.is_set(), "scheduler stop left the router scan running"
        finally:
            release.set()
            await runtime.stop()
            assert await wait_for_background_tasks(timeout=2, owner=router._runtime_view)

    assert [call.args for call in restore_router.await_args_list] == [(router, "lobby"), (router, manual)]
    router.client.joined_rooms.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("admitted", [None, RoomMembershipPosition("join", 1)], ids=["absent", "still-joined"])
async def test_setup_restores_only_confirmed_leftovers_after_cleanup(
    tmp_path: Path,
    bot_factory: _BotFactory,
    admitted: RoomMembershipPosition | None,
) -> None:
    """A successful leave need not be journaled yet; only the positively kept DM should restore."""
    agent_name = "outgoing"
    config = _bind_runtime(Config(agents={agent_name: AgentConfig(display_name="Outgoing")}), tmp_path)
    departed, failed, manual, unknown, excluded, journal_left = (
        f"!{name}:localhost" for name in ("departed", "failed", "manual", "unknown", "excluded", "journal-left")
    )
    joined = (departed, failed, manual, unknown, excluded, journal_left)
    bot, restore_room = bot_factory(agent_name, config, joined)
    bot.rooms = []
    assert bot.client is not None
    bot.client.joined_rooms.return_value = nio.JoinedRoomsResponse(list(joined))
    bot.client.list_direct_rooms.return_value = nio.DirectRoomsErrorResponse("No m.direct", "M_NOT_FOUND")

    async def room_state(room_id: str) -> nio.RoomGetStateResponse | nio.RoomGetStateError:
        if room_id == unknown:
            return nio.RoomGetStateError("State unavailable", "M_UNKNOWN")
        return nio.RoomGetStateResponse(
            [{"type": "m.room.member", "content": {"is_direct": room_id in {manual, journal_left}}}],
            room_id,
        )

    bot.client.room_get_state.side_effect = room_state
    leave = AsyncMock(side_effect=lambda room_id, _membership: room_id != failed)
    deps = replace(
        bot._room_lifecycle.deps,
        change_membership=leave,
        get_cleanup_exclusions=AsyncMock(return_value={excluded}),
    )
    position = AsyncMock(
        side_effect=lambda room_id: RoomMembershipPosition("leave", 2) if room_id == journal_left else admitted,
    )
    with (
        patch.object(bot._room_lifecycle, "deps", deps),
        patch.object(type(bot.journal_principal()), "ingestion_membership_position", position),
    ):
        await bot.ensure_rooms()
        assert await wait_for_background_tasks(timeout=2, owner=bot._runtime_view)

    assert {call.args for call in leave.await_args_list} == {(departed, "leave"), (failed, "leave")}
    restore_room.assert_awaited_once_with(bot, manual)
    assert bot.client.joined_rooms.await_count == 2  # Existing join and cleanup passes only.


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
    workflow = make_workflow(due=False).model_copy(update={"room_id": room_id})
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
                    if blocked_by == "another_rooms_legacy_state":
                        await setup_task  # Publication is also independent of the upgrade read.
                    assert TASK_ID in runtime._runners
                finally:
                    unblock.set()
                    recovered = await wait_for_background_tasks(timeout=2, owner=bot._runtime_view)
                assert recovered
        finally:
            await runtime.stop()
