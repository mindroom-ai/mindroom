"""Convergence is a state transfer, not a second execution or a cancellation."""

from __future__ import annotations

import asyncio
import hashlib
from contextlib import AsyncExitStack
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, MagicMock, patch

import nio
import pytest
import pytest_asyncio

from mindroom.approval import manager as approval_manager
from mindroom.config.main import Config
from mindroom.event_journal.models import RoomMembershipPosition
from mindroom.matrix_content_keys import SCHEDULED_SLOT_EVENT_TYPE, SCHEDULED_TASK_EVENT_TYPE, SCHEDULED_TASK_ID_KEY
from mindroom.message_target import MessageTarget
from mindroom.scheduling.errors import ScheduledTaskNotFoundError, SchedulingError
from mindroom.scheduling.executor import send_scheduled_failure_notice
from mindroom.scheduling.recurring_schedule import plan_recurring_occurrence, prepare_recurring_delivery
from mindroom.scheduling.slots import migrated_slot_id, schedule_address
from mindroom.scheduling.tasks import (
    CronSchedule,
    ScheduledWorkflow,
    cancel_all_scheduled_tasks,
    cancel_scheduled_task,
    get_scheduled_task,
    get_scheduled_tasks_for_room,
    pending_schedule_thread_ids_from_state,
    save_edited_scheduled_task,
    schedule_task,
    scheduled_call_workflow_digest,
    scheduled_task_state_lock,
)
from mindroom.tool_system.runtime_context import ToolRuntimeContext
from tests.authorization_helpers import make_test_tool_runtime_context
from tests.identity_helpers import entity_ids
from tests.runtime_fixture_helpers import make_conversation_reader_mock, make_relation_lookup
from tests.scheduled_task_room_fixtures import native_bot as native_bot  # noqa: PLC0414 - pytest fixture
from tests.scheduling_helpers import NATIVE_SLOT_ID, SharedScheduleRoom, scheduled_task_runtime, scheduling_bot
from tests.support.config_reload import orchestrator_runtime_paths

if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from pathlib import Path

    from mindroom.bot import AgentBot
    from mindroom.constants import RuntimePaths
    from mindroom.scheduling.runtime import ScheduledTaskRuntime
    from mindroom.scheduling.tasks import ScheduledTaskRecord

_ROOM = "!room:localhost"
_OLD = "legacy-nursery"
_SLOT = migrated_slot_id(_ROOM, _OLD)


@dataclass
class _ScheduleRoom:
    room: SharedScheduleRoom
    config: Config
    paths: RuntimePaths
    bots: dict[str, AgentBot]
    ids: dict[str, str]
    stack: AsyncExitStack

    def boot(self) -> ScheduledTaskRuntime:
        runtime = scheduled_task_runtime(self.paths, *self.bots.values(), config=self.config)
        self.stack.push_async_callback(runtime.stop)
        return runtime

    def seed(self, *, router_owned: bool = False, **updates: object) -> ScheduledWorkflow:
        workflow = ScheduledWorkflow(
            schedule_type="once",
            execute_at=datetime.now(UTC) + timedelta(hours=1),
            message="Drain the plant trays",
            description="Nursery check",
            room_id=_ROOM,
            thread_id="$tray",
            created_by="@alice:localhost",
        ).model_copy(update=updates)
        owner = self.ids["router"] if router_owned else self.ids["general"]
        self.room._put(
            SCHEDULED_TASK_EVENT_TYPE,
            _OLD,
            {
                "workflow": workflow.model_dump_json(),
                "status": "pending",
                "owner": owner,
                "revision": "original",
                "created_at": "2026-12-01T01:02:03+00:00",
            },
            self.ids["general"],
        )
        return workflow

    async def read(self, task_id: str = _OLD) -> ScheduledTaskRecord:
        task = await get_scheduled_task(self.bots["general"].client, _ROOM, task_id, self.paths)
        assert task is not None
        return task


@pytest_asyncio.fixture
async def fleet(tmp_path: Path) -> AsyncIterator[_ScheduleRoom]:
    """A low-power scheduler and its separate steward see the same room state."""
    config = Config(agents={name: {"display_name": name} for name in ("alpha", "general", "steward")})
    paths = orchestrator_runtime_paths(tmp_path)
    ids = {name: matrix_id.full_id for name, matrix_id in entity_ids(config, paths).items()}
    room = SharedScheduleRoom({ids["alpha"]: 0, ids["general"]: 0, ids["steward"]: 100})
    bots = {
        name: scheduling_bot(
            room.client(ids[name]),
            agent_name=name,
            conversation_reader=make_conversation_reader_mock(),
        )
        for name in ("alpha", "general", "steward")
    }
    bots["alpha"].running = False  # Joined and configured, but its startup failed.
    for bot in bots.values():
        bot.is_room_retained.return_value = True
    async with AsyncExitStack() as stack:
        yield _ScheduleRoom(room, config, paths, bots, ids, stack)


async def _reported_restore(runtime: ScheduledTaskRuntime, bot: AgentBot) -> None:
    bot.journal_principal.return_value.ingestion_membership_position = AsyncMock(
        return_value=RoomMembershipPosition("join", 1),
    )
    bot.create_owned_task.side_effect = asyncio.create_task
    runtime.queue_room_recovery(bot, {_ROOM}, epoch=1)
    await asyncio.gather(*runtime._recoveries)


def test_migrated_id_matches_chat_vector() -> None:
    """Both clients must derive the same complete generation."""
    # savedSyncScheduledTasks.test.ts at 5c9a789ef5; Python's default JSON escapes the non-BMP character.
    assert migrated_slot_id("!example:example.org", "legacy-🌱") == "s1_1753hxDAa4oSMUeD_uI5F7SITGCcz4s9p"


def _legacy_tx_id(workflow: ScheduledWorkflow) -> str:
    digest = hashlib.sha256(workflow.model_dump_json().encode()).hexdigest()[:16]
    return f"schedule_{_ROOM}_{_OLD}_{digest}"


@pytest.mark.parametrize("cut", ["refused", "not-confirmed", "accepted"])
@pytest.mark.asyncio
async def test_admitted_source_runner_follows_publication(fleet: _ScheduleRoom, cut: str) -> None:
    """The same source runner survives the move or its failure, resolving the slot when it exists."""
    fleet.seed()
    owner, steward = fleet.bots["general"], fleet.bots["steward"]
    write = steward.client.room_put_state.side_effect

    async def cut_publication(**kwargs: object) -> nio.Response:
        if kwargs["event_type"] == SCHEDULED_SLOT_EVENT_TYPE:
            if cut == "refused":
                return nio.RoomPutStateError("no write", "M_FORBIDDEN")
            if cut == "accepted":
                await write(**kwargs)
            raise TimeoutError
        return await write(**kwargs)

    runtime = fleet.boot()
    with patch.object(steward.client, "room_put_state", AsyncMock(side_effect=cut_publication)):
        await runtime.restore_room(owner, _ROOM)
    assert (await fleet.read()).task_id == (_SLOT if cut == "accepted" else _OLD)
    assert list(runtime._runners) == [_OLD]
    if cut != "accepted":
        # An already active fallback keeps running through a subsequent recovery, rather than being preempted.
        original = runtime._runners[_OLD]
        runnable = asyncio.Event()
        read = owner.client.room_get_state_event.side_effect

        async def observe_fallback(**kwargs: object) -> nio.Response:
            if kwargs["event_type"] == "m.room.member":
                runnable.set()
            return await read(**kwargs)

        with patch.object(owner.client, "room_get_state_event", AsyncMock(side_effect=observe_fallback)):
            await asyncio.wait_for(runnable.wait(), timeout=2)
        assert original[0].used_owner
        assert await runtime.restore_room(owner, _ROOM) == 0
        assert runtime._runners[_OLD] is original
        assert schedule_address(_SLOT) not in fleet.room.events
        await runtime.stop()
        runtime = fleet.boot()
        assert await runtime.restore_room(owner, _ROOM) == 1
    original = runtime._runners[_OLD]
    assert await runtime.restore_room(owner, _ROOM) == 0
    assert runtime._runners == {_OLD: original}
    assert fleet.room.task(_OLD)["content"] == {}
    assert (await fleet.read()).task_id == _SLOT


@pytest.mark.parametrize(
    "cut",
    [
        "acknowledged",
        "preflight-source",
        "preflight-slot",
        "lost-ack",
        "dropped",
        "delayed",
        "departed",
        "ancient",
        "ancient-moved",
        "ancient-unobserved",
    ],
)
@pytest.mark.asyncio
async def test_one_transient_read_does_not_strand_a_restore(fleet: _ScheduleRoom, cut: str) -> None:  # noqa: C901
    """A single configured bot can deliver once without waiting for another restore to finish the upgrade."""
    ancient, departed = cut.startswith("ancient"), cut == "departed"
    workflow = fleet.seed(
        execute_at=datetime.now(UTC) - timedelta(days=2 if ancient else 0),
        new_thread=True,
        thread_id=None,
    )
    owner = fleet.bots["general"]
    fleet.bots = {"general": owner}
    fleet.room.members[fleet.ids["general"]] = 100
    client = owner.client
    read, write = client.room_get_state_event.side_effect, client.room_put_state.side_effect
    runtime = fleet.boot()
    sending, finish = asyncio.Event(), asyncio.Event()
    publications: list[dict[str, object]] = []
    failure_at = schedule_address(_OLD if cut in {"preflight-source", "ancient"} else _SLOT)
    fail_read = cut in {
        "acknowledged",
        "preflight-source",
        "preflight-slot",
        "lost-ack",
        "ancient",
        "ancient-unobserved",
    }

    async def put(**kwargs: object) -> nio.Response:
        content = kwargs["content"]
        if (
            kwargs["event_type"] == SCHEDULED_SLOT_EVENT_TYPE
            and isinstance(content, dict)
            and content.get("status") == "pending"
        ):
            publications.append(kwargs)
            if cut in {"dropped", "delayed", "departed"}:
                return nio.RoomPutStateError("gateway dropped write", "M_UNKNOWN", http_status=503)
            response = await write(**kwargs)
            if cut == "lost-ack":
                raise TimeoutError
            return response
        return await write(**kwargs)

    async def get(**kwargs: object) -> nio.Response:
        nonlocal fail_read
        if departed and kwargs["event_type"] == "m.room.member" and schedule_address(_SLOT) not in fleet.room.events:
            await write(**publications[0])  # The delayed slot appears between membership proof and locked cancellation.
            return nio.RoomGetStateEventResponse({"membership": "leave"}, "m.room.member", workflow.created_by, _ROOM)
        if (
            fail_read
            and (kwargs["event_type"], kwargs["state_key"]) == failure_at
            and (publications or cut.startswith("preflight-") or cut == "ancient")
        ):
            fail_read = False
            return nio.RoomGetStateEventError("unavailable", "M_NOT_FOUND", room_id=_ROOM, http_status=503)
        return await read(**kwargs)

    async def send(**_kwargs: object) -> nio.RoomSendResponse:
        sending.set()
        if cut == "delayed":
            await finish.wait()
        return nio.RoomSendResponse("$nursery", _ROOM)

    with (
        patch.object(client, "room_put_state", AsyncMock(side_effect=put)),
        patch.object(client, "room_get_state_event", AsyncMock(side_effect=get)),
        patch.object(client, "room_send", AsyncMock(side_effect=send)) as delivery,
    ):
        assert await runtime.restore_room(owner, _ROOM) == int(not ancient)
        runners = [running for _, running in runtime._runners.values()]
        if cut == "delayed":
            await asyncio.wait_for(sending.wait(), timeout=2)
            await write(**publications[0])  # A delayed Matrix write becomes visible during the real send.
            assert await runtime.restore_room(owner, _ROOM) == 0
            assert [running for _, running in runtime._runners.values()] == runners
            assert fleet.room.task(_OLD)["content"] == {}
            finish.set()
        await asyncio.wait_for(asyncio.gather(*runners), timeout=2)
        assert len(publications) == int(not (cut.startswith("preflight-") or cut == "ancient"))
        expected_sends, sent = int(not (ancient or departed)), [call.kwargs for call in delivery.await_args_list]
        assert [message["content"][SCHEDULED_TASK_ID_KEY] for message in sent] == [_OLD] * expected_sends
        assert [message["tx_id"] for message in sent] == [_legacy_tx_id(workflow)] * expected_sends
    slot = fleet.room.events.get(schedule_address(_SLOT))
    settled = fleet.room.task(_OLD) if slot is None else slot
    assert settled["content"]["status"] == ("failed" if ancient else "cancelled" if departed else "completed")
    assert not runtime._runners


@pytest.mark.parametrize("handle", [_OLD, _SLOT], ids=["old-handle", "slot-handle"])
@pytest.mark.asyncio
async def test_late_pair_cancellation_stops_legacy_runner(fleet: _ScheduleRoom, handle: str) -> None:
    """Either address cancels the same runner before an initially unready owner can send."""
    fleet.seed(execute_at=datetime.now(UTC))
    owner, steward = fleet.bots["general"], fleet.bots["steward"]
    owner.first_sync_complete = False
    runtime = fleet.boot()
    write = steward.client.room_put_state.side_effect
    with patch.object(steward.client, "room_put_state", AsyncMock(side_effect=TimeoutError)) as attempt:
        assert await runtime.restore_room(owner, _ROOM) == 1
    ((_, runner),) = runtime._runners.values()
    await write(**attempt.await_args.kwargs)
    await cancel_scheduled_task(owner.client, _ROOM, handle, fleet.paths, runtime)
    await asyncio.wait_for(asyncio.gather(runner, return_exceptions=True), timeout=2)
    assert runner.cancelled()
    owner.first_sync_complete = True
    assert await runtime.restore_room(owner, _ROOM) == 0
    owner.client.room_send.assert_not_awaited()
    assert fleet.room.task(_OLD)["content"] == {}
    assert fleet.room.task(_SLOT)["content"]["status"] == "cancelled"


@pytest.mark.parametrize("cut", ["pinned-pair", "edited-source"])
@pytest.mark.asyncio
async def test_transient_preflight_uses_current_router_authority(fleet: _ScheduleRoom, cut: str) -> None:
    """A missing observation must not reserve the runner under a speculative heir."""
    workflow = fleet.seed(
        router_owned=True,
        message="@alpha check the trays",
        execute_at=datetime.now(UTC),
        new_thread=True,
        thread_id=None,
    )
    alpha, general = fleet.bots["alpha"], fleet.bots["general"]
    alpha.running = True
    source = fleet.room.task(_OLD)["content"]
    paired = cut == "pinned-pair"
    if paired:
        slot = source | {"task_id": _SLOT, "legacy_id": _OLD, "owner": fleet.ids["general"]}
        fleet.room._put(*schedule_address(_SLOT), slot, fleet.ids["steward"])
    delivery_workflow = workflow if paired else workflow.model_copy(update={"message": "@general use the new tray"})
    edited = source | {"workflow": delivery_workflow.model_dump_json(), "revision": "edited-after-scan"}
    client = general.client
    client.room_send.return_value = nio.RoomSendResponse("$nursery", _ROOM)
    read = client.room_get_state_event.side_effect
    outage_at = schedule_address(_SLOT if paired else _OLD)
    interrupted = False

    async def get(**kwargs: object) -> nio.Response:
        nonlocal interrupted
        if not interrupted and (kwargs["event_type"], kwargs["state_key"]) == outage_at:
            interrupted = True
            if not paired:  # The scan already saw the original workflow.
                fleet.room._put(*schedule_address(_OLD), edited, fleet.ids["general"])
            return nio.RoomGetStateEventError("gateway busy", "M_UNKNOWN", http_status=503)
        return await read(**kwargs)

    runtime = fleet.boot()
    with patch.object(client, "room_get_state_event", AsyncMock(side_effect=get)) as reads:
        assert await runtime.restore_room(general, _ROOM) == 1
        await asyncio.wait_for(asyncio.gather(*(task for _, task in runtime._runners.values())), timeout=2)
    assert interrupted
    if paired:
        assert sum(call.kwargs["event_type"] == SCHEDULED_TASK_EVENT_TYPE for call in reads.await_args_list) == 1
    alpha.client.room_send.assert_not_awaited()
    client.room_send.assert_awaited_once()
    assert client.room_send.await_args.kwargs["tx_id"] == _legacy_tx_id(delivery_workflow)
    settled = fleet.room.task(_SLOT if paired else _OLD)["content"]
    assert settled["status"] == "completed"
    steward_writes = fleet.bots["steward"].client.room_put_state.await_args_list
    assert [write.kwargs["content"]["status"] for write in steward_writes] == ["completed"]


@pytest.mark.parametrize("first", ["steward", "general"])
@pytest.mark.asyncio
async def test_only_live_retained_heir_is_pinned_regardless_of_restore_order(fleet: _ScheduleRoom, first: str) -> None:
    """The first live heir can execute even when a different client publishes the slot."""
    fleet.seed(router_owned=True, message="@alpha, then @general, please check the nursery")
    for bot in fleet.bots.values():
        bot.client.rooms.clear()  # Sliding has not admitted its room caches yet.
    runtime = fleet.boot()
    second = "general" if first == "steward" else "steward"
    assert await runtime.restore_room(fleet.bots[first], _ROOM) == 1
    assert await runtime.restore_room(fleet.bots[second], _ROOM) == 0
    assert (await fleet.read()).owner_id == fleet.ids["general"]
    assert fleet.room.task(_SLOT)["sender"] == fleet.ids["steward"]
    assert runtime._runners[_OLD][0].owner == "general"
    assert not fleet.bots["general"].client.room_put_state.await_count


@pytest.mark.parametrize("cut", ["ancient", "muted-observer", "encrypted-restorer"])
@pytest.mark.asyncio
async def test_cold_restore_separates_settlement_from_notice(fleet: _ScheduleRoom, cut: str) -> None:
    """Snapshot power suffices for ancient settlement; removed-owner notices belong to the restorer."""
    ancient, encrypted = cut == "ancient", cut == "encrypted-restorer"
    fleet.seed(execute_at=datetime.now(UTC) + timedelta(days=-2 if ancient else 1))
    reader, steward = (fleet.bots[name] for name in ("general", "steward"))
    steward.client.rooms.clear()
    if ancient:
        reader.client.rooms.clear()
    else:
        fleet.config.agents.pop("alpha")
        fleet.room.task(_OLD)["content"]["owner"] = fleet.ids["alpha"]
    levels = fleet.room.events["m.room.power_levels", ""]["content"]
    levels["events_default"] = 50
    if encrypted:
        levels["users"][reader.client.user_id] = 50
        fleet.room._put("m.room.encryption", "", {"algorithm": "m.megolm.v1.aes-sha2"}, steward.client.user_id)
        reader.client.rooms[_ROOM].encrypted = True
        reader.client.olm = steward.client.olm = MagicMock()
        reader.client.room_send.return_value = nio.RoomSendResponse("$notice", _ROOM)
        steward.client.room_send.side_effect = nio.LocalProtocolError("Room not in the nio cache")
        for bot in (reader, steward):
            bot.conversation_reader.latest_thread_event_id.return_value = "$tray"
    runtime = fleet.boot()
    notice = AsyncMock(wraps=send_scheduled_failure_notice if encrypted else None)
    with patch("mindroom.scheduling.executor.send_scheduled_failure_notice", notice):
        assert await runtime.restore_room(reader, _ROOM) == 0
        if cut == "muted-observer":
            assert (await fleet.read()).status == "pending"
            notice.assert_not_awaited()
            assert await runtime.restore_room(steward, _ROOM) == 0
        assert await runtime.restore_room(steward, _ROOM) == 0
    restorer = reader if encrypted else steward
    settled = fleet.room.task(_SLOT if ancient else _OLD)
    assert (settled["content"]["status"], settled["sender"]) == ("failed", restorer.client.user_id)
    assert not runtime._runners
    if ancient:
        notice.assert_not_awaited()
        assert fleet.room.task(_OLD)["content"] == {}
        reader.client.room_put_state.assert_not_awaited()
    else:
        notice.assert_awaited_once()
        assert notice.await_args.args[0] is restorer.client
        assert notice.await_args.args[3] is restorer.conversation_reader
        assert "Schedule failed because its agent was removed" in notice.await_args.args[2]
        restorer.client.room_put_state.assert_awaited_once()
    if encrypted:
        reader.client.room_send.assert_awaited_once()
        steward.client.room_send.assert_not_awaited()


@pytest.mark.parametrize("restore", ["other-inline", "same-inline", "same-reported"])
@pytest.mark.asyncio
async def test_router_handoff_drains_with_elected_executor(fleet: _ScheduleRoom, restore: str) -> None:
    """Removal must settle the elected heir's task even if its own restore cannot finish the move."""
    fleet.seed(router_owned=True, message="@general check the nursery", execute_at=datetime.now(UTC), new_thread=True)
    executor, steward = fleet.bots["general"], fleet.bots["steward"]
    same_bot = restore != "other-inline"
    restorer = executor if same_bot else steward
    executor.client.room_send.return_value = nio.RoomSendResponse("$notice", _ROOM)
    runtime = fleet.boot()
    writing, finish, releasing = asyncio.Event(), asyncio.Event(), asyncio.Event()
    write = steward.client.room_put_state.side_effect

    async def put(**kwargs: object) -> nio.Response:
        if kwargs["event_type"] != SCHEDULED_SLOT_EVENT_TYPE or writing.is_set():
            return await write(**kwargs)
        # For the same restorer, Matrix has accepted the slot but release can fence or cancel the caller before ACK.
        response = await write(**kwargs) if same_bot else None
        writing.set()
        await finish.wait()
        return response if response is not None else await write(**kwargs)

    async def remove() -> None:
        releasing.set()
        await runtime.release({"general"})
        await runtime.fail_removed({"general"})
        executor.running = executor.accepting_work = False

    with patch.object(steward.client, "room_put_state", AsyncMock(side_effect=put)) as writes:
        async with asyncio.timeout(2), asyncio.TaskGroup() as group:
            recovery = (
                _reported_restore(runtime, restorer)
                if restore == "same-reported"
                else runtime.restore_room(restorer, _ROOM)
            )
            restoring = group.create_task(recovery)
            await writing.wait()
            if same_bot:
                assert fleet.room.task(_SLOT)["content"]["status"] == "pending"
            group.create_task(remove())
            await releasing.wait()
            finish.set()
    assert restoring.cancelled() is (restore == "same-reported")
    assert fleet.room.task(_SLOT)["content"]["status"] == "failed"
    assert fleet.room.task(_SLOT)["content"]["owner"] == fleet.ids["general"]
    assert not runtime._runners
    assert not runtime._recoveries
    source = fleet.room.task(_OLD)["content"]
    assert source["status"] == "pending" if same_bot else not source
    assert [call.kwargs["content"].get("status") for call in writes.await_args_list] == (
        ["pending", "failed"] if same_bot else ["pending", None, "failed"]
    )
    executor.client.room_send.assert_awaited_once()
    assert (
        "Schedule failed because its agent was removed"
        in executor.client.room_send.await_args.kwargs["content"]["body"]
    )
    steward.client.room_send.assert_not_awaited()


@pytest.mark.parametrize(("membership", "paired"), [("leave", False), ("invite", True), ("join", True)])
@pytest.mark.asyncio
async def test_sibling_requires_join(fleet: _ScheduleRoom, native_bot: AgentBot, membership: str, paired: bool) -> None:
    """Configuration retains a room before it admits the owner to run work there."""
    fleet.seed(execute_at=datetime.now(UTC), new_thread=True, thread_id=None)
    owner, steward = fleet.bots["general"], fleet.bots["steward"]
    uid = owner.client.user_id
    native_bot.config.agents["general"].rooms = [_ROOM]
    owner.is_room_retained.side_effect = native_bot.is_room_retained
    assert await owner.is_room_retained(_ROOM)
    fleet.room._put("m.room.member", uid, {"membership": membership}, steward.client.user_id)
    if paired:
        content = fleet.room.task(_OLD)["content"] | {"task_id": _SLOT, "legacy_id": _OLD}
        fleet.room._put(*schedule_address(_SLOT), content, steward.client.user_id)
    owner.client.room_send.return_value = nio.RoomSendResponse("$nursery", _ROOM)
    runtime = fleet.boot()
    restored = await runtime.restore_room(steward, _ROOM)
    await asyncio.wait_for(asyncio.gather(*(run for _, run in runtime._runners.values())), timeout=2)
    if membership != "join":
        owner.client.room_send.assert_not_awaited()
        assert (await fleet.read()).task_id == (_SLOT if paired else _OLD)
        fleet.room._put("m.room.member", uid, {"membership": "join"}, uid)
        assert await runtime.restore_room(owner, _ROOM) == 1  # After the owner's validated join.
        await asyncio.wait_for(asyncio.gather(*(run for _, run in runtime._runners.values())), timeout=2)
    assert restored == int(membership == "join")
    owner.client.room_send.assert_awaited_once()
    settled = await fleet.read()
    assert (settled.task_id, settled.status, settled.owner_id) == (_SLOT, "completed", uid)


@pytest.mark.asyncio
async def test_joined_is_not_positive_retention(fleet: _ScheduleRoom) -> None:
    """Room membership alone cannot authorize durable succession."""
    fleet.seed(router_owned=True, message="@general check the nursery")
    runtime = fleet.boot()
    for bot in fleet.bots.values():
        bot.is_room_retained.return_value = False
    await _reported_restore(runtime, fleet.bots["steward"])
    assert not runtime._runners
    assert (await fleet.read()).task_id == _OLD
    assert schedule_address(_SLOT) not in fleet.room.events


@pytest.mark.parametrize("probe", ["history", "room", "candidate"])
@pytest.mark.parametrize("error", [OSError, TimeoutError])
@pytest.mark.asyncio
async def test_native_restore_does_not_depend_on_legacy_retention(
    fleet: _ScheduleRoom,
    probe: str,
    error: type[OSError],
) -> None:
    """Historic sources need no probe; a transport failure in either live probe only affects migration."""
    fleet.seed(router_owned=True, message="@general check the nursery")
    source = fleet.room.task(_OLD)["content"]
    steward, general = fleet.bots["steward"], fleet.bots["general"]
    fleet.room._put(
        *schedule_address(NATIVE_SLOT_ID),
        source | {"task_id": NATIVE_SLOT_ID, "owner": steward.client.user_id},
        steward.client.user_id,
    )
    if probe == "history":
        source["status"] = "completed"
    (general if probe == "candidate" else steward).is_room_retained.side_effect = error
    runtime = fleet.boot()
    await _reported_restore(runtime, steward)
    assert set(runtime._runners) == {NATIVE_SLOT_ID}
    assert schedule_address(_SLOT) not in fleet.room.events
    if probe == "history":
        steward.is_room_retained.assert_not_awaited()


@pytest.mark.parametrize("admitted", [False, True], ids=["denied-pending-successor", "admitted-terminal-successor"])
@pytest.mark.asyncio
async def test_restore_never_starts_source_from_stale_snapshot(fleet: _ScheduleRoom, admitted: bool) -> None:
    """The state scan is not authority to start a legacy runner over a settled successor."""
    fleet.seed()
    owner = fleet.bots["general"]
    snapshot = await owner.client.room_get_state(_ROOM)
    content = fleet.room.task(_OLD)["content"]
    fleet.room._put(
        *schedule_address(_SLOT),
        content | {"task_id": _SLOT, "legacy_id": _OLD, "status": "completed" if admitted else "pending"},
        owner.client.user_id,
    )
    owner.client.room_get_state.side_effect = None
    owner.client.room_get_state.return_value = snapshot
    runtime = fleet.boot()
    if admitted:
        assert await runtime.restore_room(owner, _ROOM) == 0
        assert fleet.room.task(_OLD)["content"] == {}
    else:
        owner.is_room_retained.return_value = False
        await _reported_restore(runtime, owner)
        assert fleet.room.task(_OLD)["content"] == content
        owner.client.room_put_state.assert_not_awaited()
    assert not runtime._runners


@pytest.mark.asyncio
async def test_due_router_once_waits_for_unavailable_prior_heir(fleet: _ScheduleRoom) -> None:
    """A due one-shot could already have sent in the first heir's transaction namespace."""
    fleet.seed(
        router_owned=True,
        message="@alpha then @general",
        execute_at=datetime.now(UTC) - timedelta(seconds=1),
        thread_id=None,
    )
    runtime = fleet.boot()
    assert await runtime.restore_room(fleet.bots["general"], _ROOM) == 0
    assert not runtime._runners
    assert schedule_address(_SLOT) not in fleet.room.events


@pytest.mark.parametrize("occupant", ["empty", "different-generation", "untrusted"])
@pytest.mark.parametrize("bulk", [False, True])
@pytest.mark.asyncio
async def test_occupied_destination_never_prevents_source_cancellation(
    fleet: _ScheduleRoom,
    occupant: str,
    bulk: bool,
) -> None:
    """Even a convincing but unpaired occupant is not authority over the dedicated task."""
    workflow = fleet.seed()
    address = schedule_address(_SLOT)
    author = "@someone:localhost" if occupant == "untrusted" else fleet.ids["general"]
    task_id = _SLOT if occupant != "different-generation" else f"{_SLOT[:-16]}ABC_DEFGHIJKLMNO"
    content = (
        {}
        if occupant == "empty"
        else {
            "task_id": task_id,
            "workflow": workflow.model_dump_json(),
            "status": "completed",
            "revision": "r",
            "owner": fleet.ids["general"],
            "legacy_id": _OLD,
        }
    )
    fleet.room._put(*address, content, author)
    before = fleet.room.events[address]
    owner = fleet.bots["general"]
    runtime = fleet.boot()
    await runtime.restore_room(owner, _ROOM)
    assert (await fleet.read()).task_id == _OLD
    if bulk:
        assert (
            await cancel_all_scheduled_tasks(owner.client, _ROOM, fleet.paths, runtime)
            == "✅ Cancelled 1 scheduled task(s)"
        )
    else:
        await cancel_scheduled_task(owner.client, _ROOM, _OLD, fleet.paths, runtime)
    assert fleet.room.task(_OLD)["content"]["status"] == "cancelled"
    assert fleet.room.events[address] is before


@pytest.mark.asyncio
async def test_interrupted_retirement_projects_edited_and_terminal_slot_and_guards_reuse(
    fleet: _ScheduleRoom,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An edited or settled pair is one task; reuse waits until the source cannot reappear."""
    workflow = fleet.seed()
    owner, steward = fleet.bots["general"], fleet.bots["steward"]
    client = owner.client
    runtime = fleet.boot()
    old_record = await fleet.read()
    assert scheduled_task_state_lock(client, _ROOM, _OLD) is scheduled_task_state_lock(steward.client, _ROOM, _SLOT)
    write = steward.client.room_put_state.side_effect

    async def refuse_retirement(**kwargs: object) -> nio.Response:
        if kwargs["event_type"] == SCHEDULED_TASK_EVENT_TYPE and kwargs["content"] == {}:
            return nio.RoomPutStateError("cleanup failed", "M_FORBIDDEN")
        return await write(**kwargs)

    with patch.object(steward.client, "room_put_state", AsyncMock(side_effect=refuse_retirement)):
        await runtime.restore_room(owner, _ROOM)
    current = await fleet.read()
    edited_workflow = workflow.model_copy(update={"thread_id": "$edited", "message": "Use the blue tray"})
    with pytest.raises(SchedulingError, match="changed while"):
        await save_edited_scheduled_task(
            client,
            edited_workflow,
            old_record,
            fleet.paths,
            config=fleet.config,
            writers=runtime,
        )
    edited = await save_edited_scheduled_task(
        client,
        edited_workflow,
        current,
        fleet.paths,
        config=fleet.config,
        writers=runtime,
    )
    assert await fleet.read(_SLOT) == edited == await fleet.read(_OLD)
    assert edited.execution_id == _OLD
    assert await get_scheduled_tasks_for_room(client, _ROOM, fleet.paths, True) == [edited]
    snapshot = await client.room_get_state(_ROOM)
    assert pending_schedule_thread_ids_from_state(_ROOM, snapshot, fleet.paths) == {"$edited"}
    # A retry tries only retirement, even though the slot no longer matches the source workflow.
    with patch.object(steward.client, "room_put_state", AsyncMock(side_effect=refuse_retirement)) as attempted:
        await runtime.restore_room(steward, _ROOM)
        assert [call.kwargs["content"] for call in attempted.await_args_list] == [{}]
    assert await cancel_all_scheduled_tasks(client, _ROOM, fleet.paths, runtime) == "✅ Cancelled 1 scheduled task(s)"
    assert fleet.room.task(_OLD)["content"]["status"] == "pending"
    terminal = fleet.room.task(_SLOT)["content"]
    assert (terminal["status"], terminal["legacy_id"]) == ("cancelled", _OLD)
    assert await get_scheduled_tasks_for_room(client, _ROOM, fleet.paths) == []
    assert [task.task_id for task in await get_scheduled_tasks_for_room(client, _ROOM, fleet.paths, True)] == [_SLOT]
    assert await cancel_all_scheduled_tasks(client, _ROOM, fleet.paths, runtime) == "No scheduled tasks to cancel."

    # Reuse is decided by the executor's ownership, but publication goes through the steward.
    context = make_test_tool_runtime_context(
        agent_name="general",
        conversation_reader=make_conversation_reader_mock(),
        relations=make_relation_lookup(),
        target=MessageTarget.resolve(room_id=_ROOM, thread_id="$tray", reply_to_event_id=None),
        requester_id="@alice:localhost",
        client=client,
        config=fleet.config,
        runtime_paths=fleet.paths,
        room=client.rooms[_ROOM],
    )
    monkeypatch.setattr(ToolRuntimeContext, "responder_candidates_for_current_room", AsyncMock(return_value=[object()]))
    # Grant write power just for these two native creations; the isolated tool context has no runtime loan.
    fleet.room.members[client.user_id] = 100
    await schedule_task(context, message="While cleanup is pending", delay_seconds=60, new_thread=False)
    assert fleet.room.task(_SLOT)["content"] is terminal
    await runtime.restore_room(owner, _ROOM)
    assert fleet.room.task(_OLD)["content"] == {}
    assert fleet.room.task(_SLOT)["content"] is terminal
    await schedule_task(context, message="After cleanup", delay_seconds=60, new_thread=False)
    replacement = fleet.room.task(_SLOT)["content"]
    assert replacement["task_id"] != _SLOT
    assert "legacy_id" not in replacement
    for stale in (_OLD, _SLOT):
        with pytest.raises(ScheduledTaskNotFoundError):
            await cancel_scheduled_task(client, _ROOM, stale, fleet.paths, runtime)


@pytest.mark.parametrize("cancel", [False, True])
@pytest.mark.asyncio
async def test_slot_only_restart_keeps_one_time_trigger_and_approval_identity(
    fleet: _ScheduleRoom,
    cancel: bool,
) -> None:
    """Neither firing nor withdrawal needs the original Matrix state event."""
    workflow = fleet.seed(
        execute_at=datetime.now(UTC) - timedelta(seconds=1),
        pre_approved_call=True,
        new_thread=True,
        thread_id=None,
    )
    owner = fleet.bots["general"]
    owner.first_sync_complete = False  # Stop the original process before its runner can send.
    runtime = fleet.boot()
    await runtime.restore_room(owner, _ROOM)
    await runtime.stop()
    assert fleet.room.task(_OLD)["content"] == {}
    del fleet.room.events[schedule_address(_OLD)]
    runtime = fleet.boot()
    owner.first_sync_complete = True
    owner.client.room_send.return_value = nio.RoomSendResponse("$nursery", _ROOM)
    approvals = AsyncMock()
    approvals.arm_scheduled_call_approval.return_value = "armed"
    with (
        patch.object(approval_manager, "get_approval_store", return_value=approvals),
        patch("mindroom.scheduling.runtime.upgrade_scheduled_task", side_effect=AssertionError("no bridge needed")),
    ):
        if cancel:
            await cancel_scheduled_task(owner.client, _ROOM, _SLOT, fleet.paths, runtime)
        else:
            assert await runtime.restore_room(owner, _ROOM) == 1
            await asyncio.wait_for(runtime._runners[_SLOT][1], timeout=2)
            assert await runtime.restore_room(owner, _ROOM) == 0
    if cancel:
        approvals.withdraw_scheduled_call_approval.assert_awaited_once_with(_OLD, reason="Schedule cancelled.")
        owner.client.room_send.assert_not_awaited()
    else:
        approvals.arm_scheduled_call_approval.assert_awaited_once_with(
            _OLD,
            scheduled_call_workflow_digest(_OLD, workflow),
            any_arguments_allowed=fleet.config.tool_approval.scheduled_any_arguments,
        )
        owner.client.room_send.assert_awaited_once()
        sent = owner.client.room_send.await_args.kwargs
        assert sent["content"][SCHEDULED_TASK_ID_KEY] == _OLD
        assert sent["tx_id"] == _legacy_tx_id(workflow)
    assert fleet.room.task(_SLOT)["content"]["status"] == ("cancelled" if cancel else "completed")


@pytest.mark.parametrize("router_owned", [False, True])
@pytest.mark.asyncio
async def test_slot_only_restart_delivers_prepared_utc_occurrence_on_same_device(
    fleet: _ScheduleRoom,
    router_owned: bool,
) -> None:
    """Replay a real prepared transaction even when a router task's prior executor is initially down."""
    workflow = fleet.seed(
        router_owned=router_owned,
        schedule_type="cron",
        execute_at=None,
        cron_schedule=CronSchedule(),
        message="@alpha then @general, drain the plant trays",
    )
    assert workflow.cron_timezone is None
    other = fleet.bots["general"]
    owner = fleet.bots["alpha"] if router_owned else other
    client = owner.client
    client.device_id = "NURSERY_TEST"
    seeded_at = datetime.now(UTC) - timedelta(minutes=2)
    occurrence = await plan_recurring_occurrence(
        fleet.paths,
        homeserver=client.homeserver,
        sender=client.user_id,
        room_id=_ROOM,
        task_id=_OLD,
        workflow_json=workflow.model_dump_json(),
        cron="* * * * *",
        now=seeded_at,
        grace_seconds=600,
    )
    frozen = {"msgtype": "m.text", "body": "Already prepared", SCHEDULED_TASK_ID_KEY: _OLD}
    await prepare_recurring_delivery(occurrence, frozen, client.device_id)
    before = occurrence.path.read_bytes()
    runtime = fleet.boot()
    if router_owned:
        assert await runtime.restore_room(other, _ROOM) == 0
        assert not runtime._runners
        assert (await fleet.read()).task_id == _OLD
        owner.running = True
    assert await runtime.restore_room(owner, _ROOM) == 1
    await runtime.stop()  # Cancel on return from the locked restore, before the source runner can send.
    client.room_send.assert_not_awaited()
    assert (await fleet.read()).owner_id == client.user_id
    assert occurrence.path.read_bytes() == before
    del fleet.room.events[schedule_address(_OLD)]
    delivered = asyncio.Event()

    async def send(**_kwargs: object) -> nio.RoomSendResponse:
        delivered.set()
        return nio.RoomSendResponse("$frozen", _ROOM)

    client.room_send.side_effect = send
    runtime = fleet.boot()
    assert await runtime.restore_room(owner, _ROOM) == 1
    await asyncio.wait_for(delivered.wait(), timeout=2)
    await runtime.stop()
    client.room_send.assert_awaited_once()
    assert client.room_send.await_args.kwargs["content"] == frozen
    assert client.room_send.await_args.kwargs["tx_id"] == occurrence.transaction_id
    assert list(occurrence.path.parent.glob("*.json")) == [occurrence.path]
    if router_owned:
        other.client.room_send.assert_not_awaited()
