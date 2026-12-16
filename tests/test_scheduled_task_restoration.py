"""Every bot hands the rooms it joins to the scheduled-task runtime, which restores the schedules it owns."""

from __future__ import annotations

import asyncio
from contextlib import AsyncExitStack, nullcontext
from dataclasses import replace
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, Mock, create_autospec, patch

import nio
import pytest
import pytest_asyncio
from aiohttp import ClientError
from nio.durable import (
    DurableSync,
    RecordKind,
    SyncBatch,
    SyncRecord,
)
from nio.durable.model import OwnMembership
from structlog.testing import capture_logs

from mindroom.background_tasks import wait_for_background_tasks
from mindroom.config.agent import AgentConfig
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
from mindroom.matrix.durable_ingestion import _consume_one_ingestion_batch
from mindroom.matrix_content_keys import SCHEDULED_SLOT_EVENT_TYPE, SCHEDULED_TASK_EVENT_TYPE
from mindroom.scheduling import executor as scheduling_executor
from mindroom.scheduling.slots import migrated_slot_id, schedule_address
from tests.journal_membership_helpers import admit_room_membership, room_membership_admission
from tests.runtime_fixture_helpers import runtime_paths_for
from tests.scheduled_task_room_fixtures import (
    bind_schedule_runtime,
    joined_member,
    make_schedule_bot,
    managed_schedule_bot,
    native_reminder,
)
from tests.scheduled_task_room_fixtures import native_bot as native_bot  # noqa: PLC0414 - pytest fixture
from tests.scheduling_helpers import (
    NATIVE_SLOT_ID,
    SharedRoom,
    delivered_workflow,
    make_workflow,
    persist_schedule_writer,
)
from tests.test_room_invites import _cache_current_invite

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Callable
    from pathlib import Path

    from mindroom.bot import AgentBot


type _BotFactory = Callable[[str, Config, tuple[str, ...]], AgentBot]


@pytest_asyncio.fixture
async def bot_factory() -> AsyncIterator[_BotFactory]:
    """Own the runtime resources that these lightweight, never-started bots borrow."""
    async with AsyncExitStack() as stack:
        bots: list[AgentBot] = []

        def make_bot(agent_name: str, config: Config, joined_room_ids: tuple[str, ...]) -> AgentBot:
            bot = make_schedule_bot(agent_name, config, joined_room_ids)
            bot.running = True
            persist_schedule_writer(runtime_paths_for(config), bot.agent_user.user_id, entity_name=agent_name)
            bots.append(bot)
            return bot

        try:
            yield make_bot
        finally:
            for bot in bots:
                await stack.enter_async_context(managed_schedule_bot(bot))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("agent_name", "already_joined"),
    [(ROUTER_AGENT_NAME, False), ("general", False), (ROUTER_AGENT_NAME, True)],
)
async def test_configured_join_restores_schedules_for_every_bot(
    tmp_path: Path,
    agent_name: str,
    already_joined: bool,
    bot_factory: _BotFactory,
) -> None:
    """Both bots restore confirmed rooms, including the router on cold restart without a new join."""
    config = bind_schedule_runtime(
        Config(
            agents={"general": {"display_name": "GeneralAgent", "rooms": ["lobby"]}},
            models={"default": {"provider": "openai", "id": "test-model"}},
        ),
        tmp_path,
    )
    unlisted = "!unlisted:localhost"
    joined = ("lobby", unlisted) if already_joined else ()
    bot = bot_factory(agent_name, config, joined)
    queue = Mock()
    bot.orchestrator.scheduled_tasks.queue_room_recovery = queue
    with (
        patch("mindroom.bot_room_lifecycle.get_joined_rooms", new=AsyncMock(return_value=list(joined))) as inventory,
        patch(
            "mindroom.matrix.client_room_admin.join_room",
            new=AsyncMock(return_value=RoomJoinOutcome.JOINED),
        ) as join,
        patch("mindroom.bot_room_lifecycle.BotRoomLifecycle.send_welcome_message_if_empty", new=AsyncMock()) as welcome,
    ):
        joined_at_setup, handled = await bot._room_lifecycle.join_configured_rooms()
        if already_joined:
            assert await bot._room_lifecycle.leave_unconfigured_rooms(
                joined_at_setup=joined_at_setup,
                handled=handled,
            ) == {unlisted}
    assert await wait_for_background_tasks(timeout=2, owner=bot._runtime_view)
    inventory.assert_awaited_once()
    if already_joined:
        join.assert_not_awaited()
    else:
        join.assert_awaited_once_with(bot.client, "lobby")
    queue.assert_called_once_with(bot, {"lobby"})
    assert welcome.await_count == int(agent_name == ROUTER_AGENT_NAME)


@pytest.mark.asyncio
@pytest.mark.parametrize("abort_setup", [False, True])
async def test_sync_invite_does_not_give_a_router_schedule_to_an_outgoing_agent(
    tmp_path: Path,
    bot_factory: _BotFactory,
    abort_setup: bool,
) -> None:
    """Autoaccept runs outside room setup, while the mentioned agent still appears joined."""
    room_id = "!managed:localhost"
    config = bind_schedule_runtime(
        Config(
            agents={
                "general": AgentConfig(display_name="General"),
                "helper": AgentConfig(display_name="Helper", rooms=[] if abort_setup else [room_id]),
            },
        ),
        tmp_path,
    )
    router = bot_factory(ROUTER_AGENT_NAME, config, ())
    outgoing = bot_factory("general", config, (room_id,))
    helper = bot_factory("helper", config, ())
    bots = {bot.agent_name: bot for bot in (router, outgoing, helper)}
    router_id, outgoing_id, helper_id = (bot.agent_user.user_id for bot in (router, outgoing, helper))
    room = SharedRoom({router_id: 100, outgoing_id: 60, helper_id: 60}, room_id=room_id)
    room._put("m.room.member", helper_id, {"membership": "invite"}, router_id)
    workflow = make_workflow(due=False).model_copy(update={"room_id": room_id, "message": "@general water the plants"})
    source = SCHEDULED_TASK_EVENT_TYPE, "old"
    room._put(*source, {"workflow": workflow.model_dump_json()}, router_id)
    router.client = room.client(router_id)
    helper.client = client = room.client(helper_id)
    outgoing.client = room.client(outgoing_id)
    client.rooms = {}
    invitation = _cache_current_invite(helper, room_id, router_id)
    event = nio.InviteEvent.parse_event(
        {"type": "m.room.member", "sender": router_id, "state_key": helper_id, "content": {"membership": "invite"}},
    )
    assert isinstance(event, nio.InviteEvent)
    setup, runtime = helper.orchestrator._rooms, helper.orchestrator.scheduled_tasks
    runtime.bots = lambda: bots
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
@pytest.mark.parametrize(
    "scenario",
    ["low-power-heir", "refused-writer", "remove-low-power", "remove-sole-writer", "remove-batch", "remove-unprepared"],
)
async def test_router_schedule_retries_when_a_dm_responder_joins(  # noqa: PLR0915 - share the late-join flow
    tmp_path: Path,
    bot_factory: _BotFactory,
    scenario: str,
) -> None:
    """A late heir can fire, and only the chosen authenticated writer can publish and settle."""
    refuse_publication = scenario == "refused-writer"
    removing = scenario.startswith("remove")
    room_id = "!direct:localhost"
    config = bind_schedule_runtime(
        Config(agents={"general": AgentConfig(display_name="General")}, matrix_sync=MatrixSyncConfig(mode="sliding")),
        tmp_path,
    )
    router = bot_factory(ROUTER_AGENT_NAME, config, (room_id,))
    helper = bot_factory("general", config, ())
    router_id, helper_id = router.agent_user.user_id, helper.agent_user.user_id
    helper_power = 60 if scenario in {"refused-writer", "remove-sole-writer"} else 0
    room = SharedRoom({router_id: 100, helper_id: helper_power}, room_id=room_id)
    room.events["m.room.power_levels", ""]["content"]["events"] = {
        SCHEDULED_TASK_EVENT_TYPE: 0 if scenario in {"remove-batch", "remove-unprepared"} else 50,
        SCHEDULED_SLOT_EVENT_TYPE: 50,
    }
    router_client, helper_client = room.client(router_id), room.client(helper_id)
    router.client, helper.client = router_client, helper_client
    router_client.rooms.clear()
    helper._first_sync_done = True
    room._put("m.room.member", helper_id, {"membership": "invite"}, router_id)
    source = SCHEDULED_TASK_EVENT_TYPE, "old"
    slot = migrated_slot_id(room_id, "old")
    workflow = make_workflow(due=not removing).model_copy(update={"room_id": room_id})
    payload = {"workflow": workflow.model_dump_json()}
    room._put(*source, payload, router_id)
    runtime = router.orchestrator.scheduled_tasks
    runtime.bots = lambda: {ROUTER_AGENT_NAME: router, "general": helper}
    helper.orchestrator.scheduled_tasks = runtime
    if refuse_publication:
        router_client.room_put_state.side_effect = None
        router_client.room_put_state.return_value = nio.RoomPutStateError("refused", "M_FORBIDDEN")
    release = asyncio.Event()
    send = delivered_workflow()

    async def deliver(*_args: object, **_kwargs: object) -> object:
        await release.wait()
        return send.return_value

    send.side_effect = deliver
    try:
        with capture_logs() as logs:
            await router._restore_joined_room(room_id)
            assert await wait_for_background_tasks(timeout=2, owner=router._runtime_view)
        assert any(log["event"] == "scheduled_task_upgrade_blocked" for log in logs)
        assert room.events[source]["content"] == payload
        router_client.room_put_state.assert_not_awaited()

        room._put("m.room.member", helper_id, {"membership": "join", "is_direct": True}, helper_id)
        with (
            patch.object(helper, "has_initial_room_state", new=AsyncMock(return_value=True)),
            patch.object(scheduling_executor, "execute_scheduled_workflow", new=send),
            patch.object(scheduling_executor, "send_scheduled_failure_notice", new_callable=AsyncMock) as notice,
        ):
            await helper._restore_joined_room(room_id)
            assert await wait_for_background_tasks(timeout=2, owner=helper._runtime_view)
            helper_client.room_put_state.assert_not_awaited()
            if refuse_publication:
                router_client.room_put_state.assert_awaited_once()
                assert schedule_address(slot) not in room.events
                assert room.events[source]["content"] == payload
                send.assert_not_awaited()
                return
            assert schedule_address(slot) in room.events
            assert room.task(slot)["content"]["owner"] == helper_id
            assert room.events[source]["content"] == {}
            runner = runtime._runners[slot][1]
            if removing:
                if scenario == "remove-sole-writer":
                    router.running = False
                removed = {helper.agent_name}
                if scenario in {"remove-batch", "remove-unprepared"}:
                    removed.add(router.agent_name)
                await runtime.release(removed)
                if scenario == "remove-unprepared":
                    removed.remove(router.agent_name)
                authority_reads = helper_client.room_get_state.await_count
                await runtime.fail_removed(removed)
                assert runner.cancelled()
                if scenario == "remove-unprepared":
                    assert room.task(slot)["content"]["status"] == "pending"
                    assert router_client.room_put_state.await_count == 2  # Only conversion and retirement.
                    notice.assert_not_awaited()
                    send.assert_not_awaited()
                    return
                assert room.task(slot)["content"]["status"] == "failed"
                assert room.task(slot)["sender"] == (router_id if router.running else helper_id)
                notice.assert_awaited_once()
                assert notice.await_args.args[0] is helper_client
                send.assert_not_awaited()
                if scenario == "remove-batch":
                    assert helper_client.room_get_state.await_count == authority_reads + 1
                    router = bot_factory(ROUTER_AGENT_NAME, config, (room_id,))
                    router.client = room.client(router_id)
                    router.client.rooms.clear()
                router.running = True
                async with asyncio.timeout(2):
                    batch = runtime.queue_room_recovery(router, {room_id})
                    assert batch is not None
                    await batch
                assert not runtime._runners
                assert not router_client.rooms
                notice.assert_awaited_once()
                send.assert_not_awaited()
                return
            release.set()
            await asyncio.wait_for(runner, timeout=3)
            assert not router_client.rooms
            assert room.task(slot)["sender"] == router_id
            assert room.task(slot)["content"]["status"] == "completed"
            await helper._restore_joined_room(room_id)
            assert await wait_for_background_tasks(timeout=2, owner=helper._runtime_view)
            assert not runtime._runners
            send.assert_awaited_once()
            assert send.await_args.args[0] is helper_client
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
    config = bind_schedule_runtime(
        Config(
            agents={
                "dm_candidate": AgentConfig(display_name="DM Candidate"),
                "owner": AgentConfig(display_name="Owner", rooms=[room_id] if retained_alternate else []),
            },
        ),
        tmp_path,
    )
    router = bot_factory(ROUTER_AGENT_NAME, config, (room_id,))
    candidate = bot_factory("dm_candidate", config, (room_id,))
    owner = bot_factory("owner", config, (room_id,))
    bots = {bot.agent_name: bot for bot in (router, candidate, owner)}
    room = SharedRoom({bot.agent_user.user_id: 100 for bot in bots.values()}, room_id=room_id)
    for bot in bots.values():
        bot.client = room.client(bot.agent_user.user_id)
    assert candidate.client is not None
    payload = {"workflow": make_workflow(due=False).model_copy(update={"room_id": room_id}).model_dump_json()}
    source = SCHEDULED_TASK_EVENT_TYPE, "router-source"
    room._put(*source, payload, router.agent_user.user_id)
    independent = SCHEDULED_TASK_EVENT_TYPE, "agent-source"
    room._put(*independent, payload, owner.agent_user.user_id)
    runtime = router.orchestrator.scheduled_tasks
    runtime.bots = lambda: bots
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
    config = bind_schedule_runtime(Config(agents={"owner": AgentConfig(display_name="Owner")}), tmp_path)
    router = bot_factory(ROUTER_AGENT_NAME, config, ())
    owner = bot_factory("owner", config, (room_id,))
    router_id, owner_id = router.agent_user.user_id, owner.agent_user.user_id
    room = SharedRoom({router_id: 100, owner_id: 60}, room_id=room_id)
    router.client, owner.client = room.client(router_id), room.client(owner_id)
    owner._first_sync_done = True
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
    owner.orchestrator.scheduled_tasks = runtime
    try:
        with (
            patch("mindroom.scheduling.executor.execute_scheduled_workflow", new=delivered_workflow()) as execute,
            patch.object(owner, "retains_joined_room", wraps=owner.retains_joined_room) as retains,
            patch.object(owner, "has_initial_room_state", new=AsyncMock(return_value=True)),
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
            assert await wait_for_background_tasks(timeout=2, owner=owner._runtime_view)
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
    config = bind_schedule_runtime(
        Config(agents={"helper": AgentConfig(display_name="Helper", rooms=[native])}),
        tmp_path,
    )
    router = bot_factory(ROUTER_AGENT_NAME, config, ("lobby", manual, later))
    helper = bot_factory("helper", config, (native,))
    helper.rooms = [native]
    assert helper.client is not None
    helper.client.room_get_state.return_value = nio.RoomGetStateResponse(
        [native_reminder(native, helper.agent_user.user_id)],
        native,
    )
    runtime, setup = router.orchestrator.scheduled_tasks, router.orchestrator._rooms
    runtime.bots = lambda: {ROUTER_AGENT_NAME: router, "helper": helper}
    helper.orchestrator.scheduled_tasks = runtime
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
                assert runtime._runners[NATIVE_SLOT_ID][0].owner == "helper"
                assert not finished.is_set()
                await runtime.stop()
                assert finished.is_set(), "scheduler stop left the router scan running"
        finally:
            release.set()
            await runtime.stop()
            assert await wait_for_background_tasks(timeout=2, owner=router._runtime_view)

    router.client.joined_rooms.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("first_inventory", ["complete", "unavailable", "newly_listed"])
async def test_startup_recovers_native_reminder_only_in_confirmed_leftover(
    native_bot: AgentBot,
    first_inventory: str,
) -> None:
    """Cleanup may leave a stale joined journal row, or skip a leave without proving retention."""
    bot = native_bot
    client = bot.client
    assert client is not None
    # Each inventory case needs independent DM probes; the classifier caches by user and room ID.
    kept, outgoing, unknown, excluded = (
        f"!{name}-{first_inventory}:localhost" for name in ("dm", "outgoing", "unknown", "excluded")
    )
    joined = (outgoing, unknown, excluded, kept)
    client.rooms = {room_id: nio.MatrixRoom(room_id, client.user_id) for room_id in joined}
    first = {
        "complete": nio.JoinedRoomsResponse(list(joined)),
        "unavailable": nio.JoinedRoomsError("Inventory unavailable", "M_UNKNOWN"),
        "newly_listed": nio.JoinedRoomsResponse(list(joined[:-1])),
    }
    client.joined_rooms = AsyncMock(side_effect=[first[first_inventory], nio.JoinedRoomsResponse(list(joined))])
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
        reminder = native_reminder(room_id, client.user_id)
        return nio.RoomGetStateResponse([joined_member(direct=room_id == kept), reminder], room_id)

    client.room_get_state = AsyncMock(side_effect=state)
    for room_id in joined:
        await admit_room_membership(bot.journal_principal(), room_id, "join")
    async with asyncio.timeout(2):
        await bot.ensure_rooms()
        release.set()
        assert await wait_for_background_tasks(timeout=1, owner=bot._runtime_view)

    leaves.assert_awaited_once_with(outgoing, "leave")
    assert client.joined_rooms.await_count == 2  # No third inventory scan for recovery.
    scans = [call.args[0] for call in client.room_get_state.await_args_list]
    assert sorted(scans) == sorted([outgoing, unknown, kept, kept])  # DM probe, then the detached scan.
    runners = bot.orchestrator.scheduled_tasks._runners
    assert list(runners) == [NATIVE_SLOT_ID]
    runner, _ = runners[NATIVE_SLOT_ID]
    assert (runner.room_id, runner.owner) == (kept, "general")


@pytest.mark.asyncio
async def test_first_frame_rejoin_recovers_only_positively_kept_native_reminder(
    native_bot: AgentBot,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cleanup finishes before the replacement admits the rejoin of a retained DM."""
    bot = native_bot
    bot._first_sync_done = False
    client = bot.client
    assert client is not None
    kept, unconfirmed = "!offline-rejoin:localhost", "!not-in-inventory:localhost"
    principal = bot.journal_principal()
    await admit_room_membership(principal, kept, "leave")
    rejoin = await room_membership_admission(principal, kept, "join")
    assert rejoin is not None
    client.joined_rooms = AsyncMock(return_value=nio.JoinedRoomsResponse([kept]))
    release = asyncio.Event()

    async def state(room_id: str) -> nio.RoomGetStateResponse:
        if client.room_get_state.await_count > 1:
            await release.wait()
        return nio.RoomGetStateResponse(
            [joined_member(direct=True), native_reminder(room_id, client.user_id)],
            room_id,
        )

    client.room_get_state = AsyncMock(side_effect=state)
    monkeypatch.setattr(bot, "_run_sync_response_side_effects", AsyncMock())
    batch = SyncBatch(
        rejoin.stream_id,
        rejoin.sequence,
        (
            SyncRecord(
                RecordKind.ROOM_LIFECYCLE,
                kept,
                {},
                membership=OwnMembership("leave", "join", 1, 1, "reported"),
            ),
            SyncRecord(
                RecordKind.ROOM_LIFECYCLE,
                unconfirmed,
                {},
                membership=OwnMembership(None, "join", 0, 0, "reported"),
            ),
        ),
        completes_sync=True,
    )
    source = create_autospec(DurableSync, instance=True)
    source.next_batch.return_value = batch
    async with asyncio.timeout(4):
        await bot.ensure_rooms()
        assert await wait_for_background_tasks(timeout=1, owner=bot._runtime_view)
        runtime = bot.orchestrator.scheduled_tasks
        assert not runtime._runners  # The stale leave cannot authorize a read or restoration.
        assert client.room_get_state.await_count == 1
        for room_id in (kept, unconfirmed):
            client.rooms[room_id] = nio.MatrixRoom(room_id, client.user_id)
        await _consume_one_ingestion_batch(
            source,
            principal,
            account_id=client.user_id,
            after_admission=bot._after_ingestion_admission,
            after_sync=bot._on_ingestion_frame_completion,
        )
        assert bot.first_sync_complete
        release.set()  # A blocked restore must not hold up the frame.
        assert await wait_for_background_tasks(timeout=1, owner=bot._runtime_view)
    assert [call.args[0] for call in client.room_get_state.await_args_list] == [kept, kept]
    assert runtime._runners[NATIVE_SLOT_ID][0].room_id == kept


@pytest.mark.asyncio
@pytest.mark.parametrize("change", ["no_position", "unchanged", "leave", "rejoin"])
async def test_kept_scan_does_not_restore_across_departure(native_bot: AgentBot, change: str) -> None:
    """A known join must stay current while the positive kept scan reads its room."""
    bot = native_bot
    client = bot.client
    assert client is not None
    room_id = "!kept:localhost"
    principal = bot.journal_principal()
    if change != "no_position":
        await admit_room_membership(principal, room_id, "join")
    snapshot = nio.RoomGetStateResponse([native_reminder(room_id, client.user_id)], room_id)

    async def read(_room_id: str) -> nio.RoomGetStateResponse:
        if change in {"leave", "rejoin"}:
            await admit_room_membership(principal, room_id, "leave")
            if change == "rejoin":
                await admit_room_membership(principal, room_id, "join")
        return snapshot

    client.room_get_state = AsyncMock(side_effect=read)
    runtime = bot.orchestrator.scheduled_tasks
    runtime.queue_room_recovery(bot, {room_id})
    assert await wait_for_background_tasks(timeout=2, owner=bot._runtime_view)
    client.room_get_state.assert_awaited_once_with(room_id)
    assert list(runtime._runners) == ([NATIVE_SLOT_ID] if change in {"no_position", "unchanged"} else [])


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
        return nio.RoomGetStateResponse([native_reminder(room_id, client.user_id)], room_id)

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
                receipt_new=True,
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
