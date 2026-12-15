"""Recover pending per-task Matrix state into reusable schedule slots."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Literal
from unittest.mock import AsyncMock, Mock, patch

import nio
import pytest
import pytest_asyncio
from aiohttp import ClientResponse

from mindroom.config.matrix import MatrixSyncConfig
from mindroom.matrix import client_delivery
from mindroom.matrix.client_session import MindRoomAsyncClient
from mindroom.matrix.invited_rooms_store import invited_rooms_path, remember_invited_room
from mindroom.matrix.users import AgentMatrixUser
from mindroom.matrix_content_keys import (
    SCHEDULED_SLOT_EVENT_TYPE,
    SCHEDULED_TASK_EVENT_TYPE,
    SCHEDULED_TASK_EVENT_TYPES,
)
from mindroom.message_target import MessageTarget
from mindroom.scheduling import executor as scheduling_executor
from mindroom.scheduling import runtime as scheduling_runtime
from mindroom.scheduling.errors import ScheduledTaskNotFoundError, SchedulingError
from mindroom.scheduling.recurring_schedule import (
    complete_recurring_occurrence,
    plan_recurring_occurrence,
    prepare_recurring_delivery,
)
from mindroom.scheduling.slots import migrated_slot_id, new_slot_task_id, schedule_address
from mindroom.scheduling.tasks import (
    CronSchedule,
    cancel_all_scheduled_tasks,
    cancel_scheduled_task,
    get_scheduled_task,
    get_scheduled_tasks_for_room,
    persist_scheduled_task_state,
    save_edited_scheduled_task,
    schedule_state_address_lock,
    schedule_task,
)
from mindroom.tool_system.runtime_context import ToolRuntimeContext
from tests.authorization_helpers import make_test_tool_runtime_context
from tests.bot_helpers import make_test_agent_bot
from tests.runtime_fixture_helpers import make_conversation_reader_mock, make_relation_lookup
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
    restore_schedules,
    save_task,
    scheduling_bot,
    slot_content,
)

if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from pathlib import Path

    from mindroom.bot import AgentBot
    from mindroom.scheduling.recurring_schedule import RecurringOccurrence
    from mindroom.scheduling.tasks import ScheduledTaskRecord

    type _LegacyHeir = tuple[AgentBot, AgentBot, SharedRoom, dict[str, str]]
    type _SoleOwner = tuple[SharedRoom, AgentBot, AsyncMock, scheduling_runtime.ScheduledTaskRuntime]


@pytest_asyncio.fixture
async def sole_owner(tmp_path: Path) -> AsyncIterator[_SoleOwner]:
    """One powered owner, with a fresh scheduler and a Matrix room independent of its cache."""
    config, paths, ids = config_and_ids(tmp_path)
    room = SharedRoom({ids["general"]: 100})
    client = room.client(ids["general"])
    bot = scheduling_bot(client, agent_name="general")
    runtime = fleet_runtime(paths, config, {"general": bot})
    try:
        yield room, bot, client, runtime
    finally:
        await runtime.stop()


@pytest.mark.asyncio
async def test_restore_moves_pending_legacy_task_once(tmp_path: Path) -> None:
    """Cold recovery moves one task without changing its workflow, and subsequent recovery writes nothing."""
    config, runtime_paths, ids = config_and_ids(tmp_path)
    room = SharedRoom({ids["general"]: 100})
    client = room.client(ids["general"])
    bot = scheduling_bot(client, agent_name="general")
    runtime = fleet_runtime(runtime_paths, config, {"general": bot})
    workflow = make_workflow(due=False).model_dump_json()
    room._put(
        "com.mindroom.scheduled.task",
        "old-reminder",
        {"status": "pending", "workflow": workflow, "revision": "original"},
        ids["general"],
    )

    assert await restore_schedules(runtime, bot, ROOM_ID) == 1
    await runtime.stop()
    pending_slots = [
        event["content"]
        for (kind, _key), event in room.events.items()
        if kind == SCHEDULED_SLOT_EVENT_TYPE and event["content"].get("status") == "pending"
    ]
    pending_sources = [
        event
        for (kind, _key), event in room.events.items()
        if kind == "com.mindroom.scheduled.task" and event["content"].get("status") == "pending"
    ]
    assert len(pending_slots) == 1
    assert pending_slots[0]["workflow"] == workflow
    assert pending_slots[0]["revision"] == "original"
    assert pending_slots[0]["owner"] == ids["general"]
    assert not pending_sources
    writes_after_upgrade = client.room_put_state.await_count

    restarted = fleet_runtime(runtime_paths, config, {"general": bot})
    assert await restore_schedules(restarted, bot, ROOM_ID) == 1
    await restarted.stop()
    assert client.room_put_state.await_count == writes_after_upgrade


@pytest.mark.asyncio
async def test_concurrent_legacy_recovery_with_stale_snapshots_publishes_and_starts_once(tmp_path: Path) -> None:
    """Two bots may nominate the same source before either sees the slot; only one writes and starts it."""
    config, paths, ids = config_and_ids(tmp_path, "general", "helper")
    room = SharedRoom({ids["general"]: 50, ids["helper"]: 100})
    owner = scheduling_bot(room.client(ids["general"]), agent_name="general")
    steward = scheduling_bot(room.client(ids["helper"]), agent_name="helper")
    runtime = fleet_runtime(paths, config, {"general": owner, "helper": steward})
    room._put(
        SCHEDULED_TASK_EVENT_TYPE,
        LEGACY_TASK_ID,
        {"workflow": make_workflow(due=False).model_dump_json()},
        ids["general"],
    )
    snapshot = nio.RoomGetStateResponse(list(room.events.values()), ROOM_ID)
    for bot in (owner, steward):
        bot.client.room_get_state.side_effect = None
        bot.client.room_get_state.return_value = snapshot
    writing, release = hold_writes(steward.client)
    slot = migrated_slot_id(ROOM_ID, LEGACY_TASK_ID)
    lock = schedule_state_address_lock(owner.client, ROOM_ID, schedule_address(slot))
    acquire = lock.acquire
    contending = asyncio.Event()

    async def observe_acquire() -> bool:
        if lock.locked():
            contending.set()
        return await acquire()

    try:
        with patch.object(lock, "acquire", new=observe_acquire):
            async with asyncio.timeout(2), asyncio.TaskGroup() as group:
                first = group.create_task(restore_schedules(runtime, owner, ROOM_ID))
                await writing.wait()
                second = group.create_task(restore_schedules(runtime, steward, ROOM_ID))
                await contending.wait()
                release.set()

        assert [first.result(), second.result()] == [1, 0]
        assert list(runtime._runners) == [slot]
        assert steward.client.room_put_state.await_count == 2
        assert room.events[SCHEDULED_TASK_EVENT_TYPE, LEGACY_TASK_ID]["content"] == {}
    finally:
        await runtime.stop()


@pytest.mark.asyncio
async def test_owners_join_snapshot_can_recover_a_slot_committed_during_the_join(tmp_path: Path) -> None:
    """A validated owner with an older snapshot must not miss a slot the steward couldn't admit for them."""
    config, paths, ids = config_and_ids(tmp_path, "general", "helper")
    room = SharedRoom({ids["general"]: 50, ids["helper"]: 100})
    owner = scheduling_bot(room.client(ids["general"]), agent_name="general")
    steward = scheduling_bot(room.client(ids["helper"]), agent_name="helper")
    runtime = fleet_runtime(paths, config, {"general": owner, "helper": steward})
    source = SCHEDULED_TASK_EVENT_TYPE, LEGACY_TASK_ID
    room._put(*source, {"workflow": make_workflow(due=False).model_dump_json()}, ids["general"])
    room._put("m.room.member", ids["general"], {"membership": "invite"}, ids["helper"])
    steward_snapshot = nio.RoomGetStateResponse(list(room.events.values()), ROOM_ID)
    steward.client.room_get_state = AsyncMock(return_value=steward_snapshot)
    room._put("m.room.member", ids["general"], {"membership": "join"}, ids["general"])
    owner_snapshot = nio.RoomGetStateResponse(list(room.events.values()), ROOM_ID)
    owner.client.room_get_state = AsyncMock(return_value=owner_snapshot)
    try:
        assert await restore_schedules(runtime, steward, ROOM_ID) == 0
        assert room.events[source]["content"] == {}
        assert await restore_schedules(runtime, owner, ROOM_ID) == 1
        assert list(runtime._runners) == [migrated_slot_id(ROOM_ID, LEGACY_TASK_ID)]
    finally:
        await runtime.stop()


@pytest.mark.asyncio
async def test_committed_legacy_schedules_finish_while_one_source_retirement_stalls(tmp_path: Path) -> None:
    """The old key's cleanup cannot delay admission or settlement, including of a sibling source."""
    config, paths, ids = config_and_ids(tmp_path)
    room = SharedRoom({ids["general"]: 100})
    bot = scheduling_bot(room.client(ids["general"]), agent_name="general")
    runtime = fleet_runtime(paths, config, {"general": bot})
    old_ids = (LEGACY_TASK_ID, "other-reminder")
    slots = {schedule_address(migrated_slot_id(ROOM_ID, old_id)): asyncio.Event() for old_id in old_ids}
    payload = {"workflow": make_workflow().model_dump_json()}
    for old_id in old_ids:
        room._put(SCHEDULED_TASK_EVENT_TYPE, old_id, payload, ids["general"])
    started, release = asyncio.Event(), asyncio.Event()
    write = bot.client.room_put_state.side_effect

    async def hold_retirement(**kwargs: Any) -> object:  # noqa: ANN401
        address = kwargs["event_type"], kwargs["state_key"]
        if address == (SCHEDULED_TASK_EVENT_TYPE, LEGACY_TASK_ID):
            started.set()
            await release.wait()
        outcome = await write(**kwargs)
        if address in slots and kwargs["content"]["status"] == "completed":
            slots[address].set()
        return outcome

    bot.client.room_put_state.side_effect = hold_retirement
    try:
        with patch("mindroom.scheduling.executor.execute_scheduled_workflow", new=delivered_workflow()) as execute:
            async with asyncio.timeout(3), asyncio.TaskGroup() as group:
                restored = group.create_task(restore_schedules(runtime, bot, ROOM_ID))
                await started.wait()
                try:
                    await asyncio.gather(*(completed.wait() for completed in slots.values()))
                    assert room.events[SCHEDULED_TASK_EVENT_TYPE, LEGACY_TASK_ID]["content"] == payload
                    assert sorted(call.args[6] for call in execute.await_args_list) == sorted(old_ids)
                finally:
                    release.set()
            assert restored.result() == 2
        assert room.events[SCHEDULED_TASK_EVENT_TYPE, LEGACY_TASK_ID]["content"] == {}
    finally:
        await runtime.stop()


@pytest.mark.asyncio
async def test_stop_cancels_and_joins_all_legacy_publications_before_restart(tmp_path: Path) -> None:
    """Scheduler shutdown owns detached recovery, even while one cancelled source is still unwinding."""
    config, paths, ids = config_and_ids(tmp_path)
    room = SharedRoom({ids["general"]: 100})
    client = room.client(ids["general"])
    bot = scheduling_bot(client, agent_name="general")
    runtime = fleet_runtime(paths, config, {"general": bot})
    sources = [(SCHEDULED_TASK_EVENT_TYPE, old_id) for old_id in (LEGACY_TASK_ID, "slower")]
    payload = {"workflow": make_workflow(due=False).model_dump_json()}
    for source in sources:
        room._put(*source, payload, ids["general"])
    held, cancelling, finish = asyncio.Event(), asyncio.Event(), asyncio.Event()
    slow = schedule_address(migrated_slot_id(ROOM_ID, "slower"))[1]
    write = client.room_put_state.side_effect

    async def hold_publication(**kwargs: Any) -> object:  # noqa: ANN401
        if client.room_put_state.await_count == len(sources):
            held.set()
        try:
            await asyncio.Future()
        finally:
            if kwargs["state_key"] == slow:
                cancelling.set()
                await finish.wait()
        return await write(**kwargs)

    client.room_put_state.side_effect = hold_publication
    async with asyncio.timeout(3), asyncio.TaskGroup() as group:
        try:
            with patch.object(bot, "create_owned_task", side_effect=group.create_task):
                assert await runtime.restore_room(bot, ROOM_ID) == 0
            await held.wait()
            stopping = group.create_task(runtime.stop())
            unwinding = group.create_task(cancelling.wait())
            done, _ = await asyncio.wait({stopping, unwinding}, return_when=asyncio.FIRST_COMPLETED)
            assert unwinding in done, "stop returned without cancelling the detached recovery"
            returned, _ = await asyncio.wait({stopping}, timeout=0.05)
            assert not returned, "stop returned before a cancelled source finished unwinding"
        finally:
            finish.set()
        await stopping

    assert client.room_put_state.await_count == len(sources)
    assert all(room.events[source]["content"] == payload for source in sources)
    assert not any(kind == SCHEDULED_SLOT_EVENT_TYPE for kind, _ in room.events)

    client.room_put_state.side_effect = write
    restarted = fleet_runtime(paths, config, {"general": bot})
    try:
        assert await restore_schedules(restarted, bot, ROOM_ID) == len(sources)
        assert set(restarted._runners) == {migrated_slot_id(ROOM_ID, key) for _, key in sources}
        assert all(room.events[source]["content"] == {} for source in sources)
    finally:
        await restarted.stop()


@pytest.mark.asyncio
@pytest.mark.parametrize("read_in_flight", [False, True])
async def test_stop_refuses_room_restore_before_or_after_the_snapshot(tmp_path: Path, read_in_flight: bool) -> None:
    """Neither a removed-owner settlement nor a legacy conversion should start after shutdown."""
    config, paths, ids = config_and_ids(tmp_path)
    room = SharedRoom({ids["general"]: 100})
    client = room.client(ids["general"])
    bot = scheduling_bot(client, agent_name="general")
    runtime = fleet_runtime(paths, config, {"general": bot})
    payload = {"workflow": make_workflow(due=False).model_dump_json(), "status": "pending"}
    room._put(
        *schedule_address(TASK_ID),
        {**payload, "owner": "@removed:localhost", "task_id": TASK_ID, "revision": "r"},
        ids["general"],
    )
    room._put(SCHEDULED_TASK_EVENT_TYPE, LEGACY_TASK_ID, payload, ids["general"])
    reading, release = asyncio.Event(), asyncio.Event()
    read = client.room_get_state.side_effect

    async def held_snapshot(room_id: str) -> nio.RoomGetStateResponse:
        reading.set()
        await release.wait()
        return await read(room_id)

    if read_in_flight:
        client.room_get_state.side_effect = held_snapshot
    async with asyncio.timeout(3), asyncio.TaskGroup() as group:
        with patch.object(bot, "create_owned_task", side_effect=group.create_task) as spawn:
            if read_in_flight:
                restoring = group.create_task(runtime.restore_room(bot, ROOM_ID))
                await reading.wait()
                await runtime.stop()
                release.set()
                assert await restoring == 0
            else:
                await runtime.stop()
                assert await runtime.restore_room(bot, ROOM_ID) == 0
                client.room_get_state.assert_not_awaited()
            client.room_put_state.assert_not_awaited()
            spawn.assert_not_called()

    assert room.task()["content"]["status"] == "pending"
    assert not runtime._runners


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["verification-delay", "lost-ack", "rate-limit"])
async def test_restore_recovers_a_committed_upgrade_after_a_transport_failure(
    sole_owner: _SoleOwner,
    failure: str,
) -> None:
    """Verify committed writes without repeating ambiguous PUTs, but honor a definite rate limit."""
    room, bot, client, runtime = sole_owner
    slot_id = migrated_slot_id(ROOM_ID, LEGACY_TASK_ID)
    room._put(
        SCHEDULED_TASK_EVENT_TYPE,
        LEGACY_TASK_ID,
        {"workflow": make_workflow(due=False).model_dump_json()},
        client.user_id,
    )
    read, write = client.room_get_state_event.side_effect, client.room_put_state.side_effect
    unavailable = 0
    transport = MindRoomAsyncClient(
        client.homeserver,
        client.user_id,
        config=nio.AsyncClientConfig(max_limit_exceeded=1, max_timeouts=1, backoff_factor=0),
    )
    transport.access_token = "test-token"  # noqa: S105
    response = Mock(spec=ClientResponse, status=200, content_type="application/json", content_disposition=None)
    response.json = AsyncMock(return_value={"event_id": "$published"})
    limited = Mock(spec=ClientResponse, status=429, content_type="application/json", content_disposition=None)
    limited.json = AsyncMock(return_value={"errcode": "M_LIMIT_EXCEEDED", "error": "Rate limited", "retry_after_ms": 1})
    attempts = {
        "verification-delay": [response],
        "lost-ack": [TimeoutError, response],
        "rate-limit": [limited, response],
    }
    wire = AsyncMock(side_effect=attempts[failure])

    async def publish(**kwargs: Any) -> object:  # noqa: ANN401
        nonlocal unavailable
        if kwargs["event_type"] != SCHEDULED_SLOT_EVENT_TYPE:
            return await write(**kwargs)
        try:
            result = await transport.room_put_state(**kwargs)
        except TimeoutError:
            await write(**kwargs)  # The server committed, but the response was lost.
            raise
        if isinstance(result, nio.RoomPutStateResponse):
            await write(**kwargs)
            unavailable = 2 if failure == "verification-delay" else 0
        return result

    async def verify(**kwargs: Any) -> object:  # noqa: ANN401
        nonlocal unavailable
        if unavailable and kwargs["event_type"] == SCHEDULED_SLOT_EVENT_TYPE:
            unavailable -= 1
            raise TimeoutError
        return await read(**kwargs)

    client.room_put_state.side_effect = publish
    client.room_get_state_event.side_effect = verify
    with patch.object(transport, "send", new=wire):
        assert await restore_schedules(runtime, bot, ROOM_ID) == 1
    assert wire.await_count == (2 if failure == "rate-limit" else 1)
    assert list(runtime._runners) == [slot_id]
    assert [call.kwargs["event_type"] for call in client.room_put_state.await_args_list] == [
        SCHEDULED_SLOT_EVENT_TYPE,
        SCHEDULED_TASK_EVENT_TYPE,
    ]


@pytest.mark.asyncio
async def test_restore_admits_native_and_migrated_slots_before_finishing_the_batch(tmp_path: Path) -> None:
    """An independent conversion waiting on Matrix cannot keep known pending slots from running."""
    config, paths, ids = config_and_ids(tmp_path)
    room = SharedRoom({ids["general"]: 100})
    client = room.client(ids["general"])
    bot = scheduling_bot(client, agent_name="general")
    runtime = fleet_runtime(paths, config, {"general": bot})
    workflow = make_workflow(due=False)
    await save_task(runtime, client, workflow)
    for old_id in (LEGACY_TASK_ID, "slow-legacy"):
        room._put(SCHEDULED_TASK_EVENT_TYPE, old_id, {"workflow": workflow.model_dump_json()}, ids["general"])
    slow_entered, release = asyncio.Event(), asyncio.Event()
    read = client.room_get_state_event.side_effect

    async def delay(**kwargs: Any) -> object:  # noqa: ANN401
        if kwargs["state_key"] == "slow-legacy":
            slow_entered.set()
            await release.wait()
        return await read(**kwargs)

    client.room_get_state_event.side_effect = delay
    try:
        async with asyncio.timeout(3), asyncio.TaskGroup() as group:
            restore = group.create_task(restore_schedules(runtime, bot, ROOM_ID))
            await slow_entered.wait()
            assert set(runtime._runners) == {TASK_ID, migrated_slot_id(ROOM_ID, LEGACY_TASK_ID)}
            release.set()
        assert restore.result() == 3
    finally:
        await runtime.stop()


@pytest.mark.asyncio
async def test_a_sole_uncached_owner_can_settle_an_ancient_migrated_schedule(sole_owner: _SoleOwner) -> None:
    """Cold startup settles an expired schedule without starting a runner or needing a cached steward."""
    room, bot, client, runtime = sole_owner
    runtime.config_provider().matrix_sync = MatrixSyncConfig(mode="sliding")
    client.rooms.clear()
    source = SCHEDULED_TASK_EVENT_TYPE, LEGACY_TASK_ID
    workflow = make_workflow().model_copy(update={"execute_at": datetime.now(UTC) - timedelta(days=2)})
    room._put(*source, {"workflow": workflow.model_dump_json()}, client.user_id)

    assert await restore_schedules(runtime, bot, ROOM_ID) == 0
    assert room.task(migrated_slot_id(ROOM_ID, LEGACY_TASK_ID))["content"]["status"] == "failed"
    assert room.events[source]["content"] == {}
    assert not runtime._runners


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "readiness",
    ["still_waiting", "returns_late", "retry_after_send", "ready_before_slow_read"],
)
async def test_one_shot_obeys_the_existing_age_limit_while_waiting_for_room_state(
    sole_owner: _SoleOwner,
    readiness: str,
) -> None:
    """Only an unsent one-shot expires, including when the first successful probe itself returns late."""
    room, bot, client, runtime = sole_owner
    now = datetime.now(UTC)
    workflow = make_workflow().model_copy(update={"execute_at": now - timedelta(hours=23), "pre_approved_call": True})
    await save_task(runtime, client, workflow)
    clock = Mock(wraps=datetime)
    clock.now.return_value = now
    retry = readiness == "retry_after_send"
    slow_read = readiness == "ready_before_slow_read"

    async def awaits_state(_room_id: str) -> bool:
        if slow_read or (retry and bot.awaiting_room_state.await_count == 1):
            return False
        await asyncio.sleep(0)
        clock.now.return_value = now + timedelta(hours=2)
        return readiness == "still_waiting"

    read = scheduling_runtime._get_pending_task_record

    async def read_pending(*args: Any, **kwargs: Any) -> ScheduledTaskRecord | None:  # noqa: ANN401
        record = await read(*args, **kwargs)
        if slow_read and bot.awaiting_room_state.await_count:
            clock.now.return_value = now + timedelta(hours=2)
        return record

    bot.awaiting_room_state.side_effect = awaits_state
    execute = delivered_workflow()
    if retry:
        execute.side_effect = [scheduling_executor.ScheduledWorkflowOutcome(status="retry"), execute.return_value]
    with (
        patch.object(scheduling_runtime, "datetime", clock),
        patch.object(scheduling_runtime, "_get_pending_task_record", side_effect=read_pending),
        patch.object(scheduling_runtime, "_TASK_STATE_POLL_INTERVAL_SECONDS", 0.01),
        patch.object(scheduling_runtime, "_arm_scheduled_call", new=AsyncMock(return_value="armed")) as arm,
        patch.object(scheduling_executor, "execute_scheduled_workflow", new=execute),
    ):
        assert await restore_schedules(runtime, bot, ROOM_ID) == 1
        if runner := runtime._runners.get(TASK_ID):
            await asyncio.wait_for(runner[1], timeout=2)
    if retry or slow_read:
        assert arm.await_count == execute.await_count == (2 if retry else 1)
        assert room.task()["content"]["status"] == "completed"
    else:
        arm.assert_not_awaited()
        execute.assert_not_awaited()
        assert room.task()["content"]["status"] == "failed"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("blocked", "error"),
    [
        ("malformed source", "invalid .*repair"),
        ("forged source", "not found"),
        ("malformed slot", "upgrade"),
        ("foreign slot", "upgrade"),
        ("reused slot", "not found"),
        ("refused", "moderator rights"),
    ],
)
async def test_legacy_cancellation_leaves_blocked_state_untouched(
    sole_owner: _SoleOwner,
    blocked: str,
    error: str,
) -> None:
    """An old handle can neither overwrite occupied state nor bypass trust or Matrix write power."""
    room, _, client, runtime = sole_owner
    payload = {"workflow": make_workflow(due=False).model_dump_json()}
    source = SCHEDULED_TASK_EVENT_TYPE, LEGACY_TASK_ID
    slot = migrated_slot_id(ROOM_ID, LEGACY_TASK_ID)
    if blocked == "malformed source":
        payload["workflow"] = "invalid JSON"
    room._put(*source, payload, "@other:localhost" if blocked == "forged source" else client.user_id)
    if blocked.endswith(" slot"):
        generation = new_slot_task_id(reuse=slot) if blocked == "reused slot" else slot
        content = slot_content(generation, {**payload, "status": "pending"}, owner=client.user_id)
        if blocked != "reused slot":
            content["legacy_id"] = LEGACY_TASK_ID
        author = "@other:localhost" if blocked == "foreign slot" else client.user_id
        room._put(*schedule_address(slot), {} if blocked == "malformed slot" else content, author)
    if blocked == "refused":
        room.events["m.room.power_levels", ""]["content"]["events"] = {SCHEDULED_SLOT_EVENT_TYPE: 101}

    before = dict(room.events)
    with pytest.raises(SchedulingError, match=error):
        await cancel_scheduled_task(client, ROOM_ID, LEGACY_TASK_ID, runtime.runtime_paths, runtime)
    assert room.events == before
    assert client.room_put_state.await_count == (1 if blocked == "refused" else 0)


@pytest.mark.asyncio
async def test_cancel_all_reports_partial_success_with_a_blocked_upgrade(sole_owner: _SoleOwner) -> None:
    """Settle native and usable old handles, report blocked ones, then retire the legacy source without a runner."""
    room, bot, client, runtime = sole_owner
    paths = runtime.runtime_paths
    workflow = make_workflow(due=False)
    await save_task(runtime, client, workflow)
    payload = {"workflow": workflow.model_dump_json()}
    room._put(SCHEDULED_TASK_EVENT_TYPE, LEGACY_TASK_ID, payload, client.user_id)
    room._put(SCHEDULED_TASK_EVENT_TYPE, "blocked", payload, client.user_id)
    room._put(*schedule_address(migrated_slot_id(ROOM_ID, "blocked")), {}, "@other:localhost")
    invalid = {"workflow": "invalid JSON", "status": "pending"}
    room._put(SCHEDULED_TASK_EVENT_TYPE, "malformed", invalid, client.user_id)
    room._put(SCHEDULED_TASK_EVENT_TYPE, "forged", invalid, "@unmanaged:localhost")
    room._put(SCHEDULED_TASK_EVENT_TYPE, "empty", {}, client.user_id)
    room._put(SCHEDULED_TASK_EVENT_TYPE, "redacted", invalid, client.user_id)
    room.events[SCHEDULED_TASK_EVENT_TYPE, "redacted"]["unsigned"] = {"redacted_because": {"event_id": "$redaction"}}
    room._put(SCHEDULED_TASK_EVENT_TYPE, "settled", invalid, client.user_id)
    slot = migrated_slot_id(ROOM_ID, "settled")
    room._put(
        *schedule_address(slot),
        {**payload, "task_id": slot, "owner": client.user_id, "legacy_id": "settled", "status": "completed"},
        client.user_id,
    )

    result = await cancel_all_scheduled_tasks(client, ROOM_ID, paths)

    assert result == (
        "✅ Cancelled 2 scheduled task(s)\n⚠️ 1 legacy task(s) not cancelled: schedule upgrade pending. Try again later."
        "\n⚠️ 1 legacy task(s) not cancelled: invalid legacy source; repair required."
    )
    assert room.task()["content"]["status"] == "cancelled"
    assert room.events[SCHEDULED_TASK_EVENT_TYPE, LEGACY_TASK_ID]["content"] == payload
    assert room.events[SCHEDULED_TASK_EVENT_TYPE, "malformed"]["content"] == invalid
    assert room.task(slot)["content"]["status"] == "completed"
    client.room_get_state.assert_awaited_once_with(ROOM_ID)
    assert [c.kwargs["event_type"] for c in client.room_put_state.await_args_list] == [SCHEDULED_SLOT_EVENT_TYPE] * 3
    assert [task.task_id for task in await get_scheduled_tasks_for_room(client, ROOM_ID, paths)] == ["blocked"]
    assert await restore_schedules(runtime, bot, ROOM_ID) == 0
    assert not runtime._runners
    assert room.events[SCHEDULED_TASK_EVENT_TYPE, LEGACY_TASK_ID]["content"] == {}
    recovered = await get_scheduled_task(client, ROOM_ID, LEGACY_TASK_ID, paths)
    assert recovered is not None
    assert (recovered.status, recovered.execution_id) == ("cancelled", LEGACY_TASK_ID)


@pytest.mark.asyncio
@pytest.mark.parametrize("failure_type", list(SCHEDULED_TASK_EVENT_TYPES))
async def test_interrupted_upgrade_keeps_other_work_and_does_not_republish_a_newer_edit(
    tmp_path: Path,
    failure_type: str,
) -> None:
    """A refused publication leaves the source; refused cleanup leaves the canonical slot usable and authoritative."""
    config, paths, ids = config_and_ids(tmp_path)
    room = SharedRoom({ids["general"]: 100})
    client = room.client(ids["general"])
    bot = scheduling_bot(client, agent_name="general")
    bots = {"general": bot}
    current = fleet_runtime(paths, config, bots)
    workflow = make_workflow(due=False)
    await save_task(current, client, workflow)
    room._put(SCHEDULED_TASK_EVENT_TYPE, LEGACY_TASK_ID, {"workflow": workflow.model_dump_json()}, ids["general"])
    write = client.room_put_state.side_effect

    async def fail(**kwargs: Any) -> object:  # noqa: ANN401
        if kwargs["event_type"] == failure_type:
            return nio.RoomPutStateError("refused", "M_FORBIDDEN")
        return await write(**kwargs)

    client.room_put_state.side_effect = fail
    try:
        assert await restore_schedules(current, bot, ROOM_ID) == (1 if failure_type == SCHEDULED_SLOT_EVENT_TYPE else 2)
        assert TASK_ID in current._runners
        client.room_put_state.side_effect = write
        existing = await get_scheduled_task(client, ROOM_ID, LEGACY_TASK_ID, paths)
        if failure_type == SCHEDULED_SLOT_EVENT_TYPE:
            assert existing is None
        else:
            assert existing is not None
            await save_edited_scheduled_task(
                client,
                workflow.model_copy(update={"message": "Newer edit"}),
                existing,
                paths,
                config=config,
            )
    finally:
        await current.stop()
    assert room.events[SCHEDULED_TASK_EVENT_TYPE, LEGACY_TASK_ID]["content"]["workflow"] == workflow.model_dump_json()
    restarted = fleet_runtime(paths, config, bots)
    assert await restore_schedules(restarted, bot, ROOM_ID) == 2
    recovered = await get_scheduled_task(client, ROOM_ID, LEGACY_TASK_ID, paths)
    assert recovered is not None
    assert recovered.workflow.message == (
        workflow.message if failure_type == SCHEDULED_SLOT_EVENT_TYPE else "Newer edit"
    )
    assert room.events[SCHEDULED_TASK_EVENT_TYPE, LEGACY_TASK_ID]["content"] == {}
    await restarted.stop()


@pytest.mark.asyncio
@pytest.mark.parametrize("source_read_fails", [False, True])
async def test_creation_reuses_a_settled_migrated_slot_only_after_source_cleanup(
    tmp_path: Path,
    source_read_fails: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A settled generation keeps its physical address until it has retired the old source."""
    config, paths, ids = config_and_ids(tmp_path)
    room = SharedRoom({ids["general"]: 60})
    client = room.client(ids["general"])
    bot = scheduling_bot(client, agent_name="general")
    runtime = fleet_runtime(paths, config, {"general": bot})
    source = SCHEDULED_TASK_EVENT_TYPE, LEGACY_TASK_ID
    powers = room.events["m.room.power_levels", ""]["content"]
    powers["events"] = {SCHEDULED_TASK_EVENT_TYPE: 100}
    room._put(*source, {"workflow": make_workflow(due=False).model_dump_json()}, ids["general"])
    context = make_test_tool_runtime_context(
        agent_name="general",
        conversation_reader=make_conversation_reader_mock(),
        relations=make_relation_lookup(),
        target=MessageTarget.resolve(room_id=ROOM_ID, thread_id="$thread", reply_to_event_id=None),
        requester_id="@alice:localhost",
        client=client,
        config=config,
        runtime_paths=paths,
        room=client.rooms[ROOM_ID],
    )
    monkeypatch.setattr(
        ToolRuntimeContext,
        "responder_candidates_for_current_room",
        AsyncMock(return_value=["general"]),
    )
    read = client.room_get_state_event.side_effect

    async def read_source_if_visible(room_id: str, event_type: str, state_key: str = "") -> nio.Response:
        if source_read_fails and (event_type, state_key) == source:
            return nio.RoomGetStateEventError("forbidden", "M_FORBIDDEN")
        return await read(room_id, event_type, state_key)

    try:
        assert await restore_schedules(runtime, bot, ROOM_ID) == 1
        [migrated_id] = runtime._runners
        await cancel_scheduled_task(client, ROOM_ID, LEGACY_TASK_ID, paths, runtime)
        client.room_get_state_event.side_effect = read_source_if_visible

        await schedule_task(context, message="Before cleanup", delay_seconds=60, new_thread=False)

        assert room.task(migrated_id)["content"]["task_id"] == migrated_id
        assert room.task(migrated_id)["content"]["status"] == "cancelled"
        assert room.events[source]["content"]
        assert len(await get_scheduled_tasks_for_room(client, ROOM_ID, paths)) == 1

        client.room_get_state_event.side_effect = read
        powers["events"] = {}
        assert await restore_schedules(runtime, bot, ROOM_ID) == 1
        assert room.events[source]["content"] == {}

        await schedule_task(context, message="After cleanup", delay_seconds=60, new_thread=False)

        replacement = room.task(migrated_id)["content"]
        assert replacement["status"] == "pending"
        assert replacement["task_id"] != migrated_id
        assert await get_scheduled_task(client, ROOM_ID, LEGACY_TASK_ID, paths) is None
    finally:
        await runtime.stop()


@pytest.mark.asyncio
@pytest.mark.parametrize("use_old_handle", [True, False])
async def test_cancelled_migration_cannot_reanimate_from_a_pending_source_after_slot_reuse(
    tmp_path: Path,
    use_old_handle: bool,
) -> None:
    """Cancellation uses either handle, but neither reaches the next occupant, even with cleanup still blocked."""
    config, paths, ids = config_and_ids(tmp_path)
    room = SharedRoom({ids["general"]: 60})
    bot = scheduling_bot(room.client(ids["general"]), agent_name="general")
    runtime = fleet_runtime(paths, config, {"general": bot})
    room.events["m.room.power_levels", ""]["content"]["events"] = {SCHEDULED_TASK_EVENT_TYPE: 100}
    workflow = make_workflow(due=False)
    room._put(SCHEDULED_TASK_EVENT_TYPE, LEGACY_TASK_ID, {"workflow": workflow.model_dump_json()}, ids["general"])
    assert await restore_schedules(runtime, bot, ROOM_ID) == 1
    [slot_id] = runtime._runners
    handle = LEGACY_TASK_ID if use_old_handle else slot_id
    assert await cancel_scheduled_task(bot.client, ROOM_ID, handle, paths, runtime) == f"✅ Cancelled task `{handle}`"
    assert not runtime._runners
    assert room.task(slot_id)["content"]["status"] == "cancelled"
    assert await restore_schedules(runtime, bot, ROOM_ID) == 0  # Source is still present, but the settlement wins.

    successor = new_slot_task_id(reuse=slot_id)
    await persist_scheduled_task_state(bot.client, ROOM_ID, successor, workflow, config=config, owner_id=ids["general"])
    room.events["m.room.power_levels", ""]["content"]["events"] = {}
    writes = bot.client.room_put_state.await_count
    assert await restore_schedules(runtime, bot, ROOM_ID) == 1
    assert list(runtime._runners) == [successor]
    with pytest.raises(ScheduledTaskNotFoundError):
        await cancel_scheduled_task(bot.client, ROOM_ID, handle, paths, runtime)
    assert bot.client.room_put_state.await_count == writes
    await runtime.stop()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "damage",
    [
        "changed",
        "redacted",
        "redacted during lookup",
        "foreign source",
        "other room",
        "foreign slot",
        "unknown slot",
        "blank owner",
    ],
)
async def test_unverified_handoff_never_becomes_pending_work(sole_owner: _SoleOwner, damage: str) -> None:
    """Neither a stale snapshot nor a foreign, missing-proof or redacted event authorizes publication."""
    room, bot, client, runtime = sole_owner
    source = SCHEDULED_TASK_EVENT_TYPE, LEGACY_TASK_ID
    payload = {"workflow": make_workflow(due=False).model_dump_json(), "status": "pending"}
    if damage == "blank owner":
        payload["owner"] = " \t "
    room._put(*source, payload, client.user_id)
    snapshot = nio.RoomGetStateResponse(list(room.events.values()), ROOM_ID)
    client.room_get_state.side_effect = None
    client.room_get_state.return_value = snapshot
    redaction = {"redacted_because": {"event_id": "$redact"}}
    if damage in {"changed", "foreign source"}:
        room._put(*source, payload, client.user_id if damage == "changed" else "@other:localhost")
    elif damage == "redacted":
        room.events[source] = {**room.events[source], "unsigned": redaction}
    elif damage == "other room":
        room.events[source] = {**room.events[source], "room_id": "!different:localhost"}
    elif damage == "foreign slot":
        slot = migrated_slot_id(ROOM_ID, LEGACY_TASK_ID)
        content = slot_content(slot, {**payload, "legacy_id": LEGACY_TASK_ID}, owner=client.user_id)
        room._put(*schedule_address(slot), content, "@other:localhost")
    elif damage in {"unknown slot", "redacted during lookup"}:
        read = client.room_get_state_event.side_effect

        async def read_destination(**kwargs: Any) -> nio.Response:  # noqa: ANN401
            if kwargs["event_type"] == SCHEDULED_SLOT_EVENT_TYPE:
                if damage == "unknown slot":
                    return nio.RoomGetStateEventError("unavailable", "M_NOT_FOUND", http_status=503)
                room.events[source] = {**room.events[source], "unsigned": redaction}
            return await read(**kwargs)

        client.room_get_state_event.side_effect = read_destination

    assert await restore_schedules(runtime, bot, ROOM_ID) == 0
    client.room_put_state.assert_not_awaited()
    assert not runtime._runners


@pytest.mark.asyncio
async def test_early_owner_restore_can_finish_through_a_stewards_later_join(tmp_path: Path) -> None:
    """An early, powerless owner need not wait on setup that starts or caches the steward's client later."""
    config, paths, ids = config_and_ids(tmp_path, "general", "helper")
    room = SharedRoom({ids["general"]: 0, ids["helper"]: 100})
    owner = scheduling_bot(room.client(ids["general"]), agent_name="general")
    steward = scheduling_bot(room.client(ids["helper"]), agent_name="helper")
    owner.retains_joined_room.return_value = True
    owner.first_sync_complete = False
    steward.running = steward.first_sync_complete = False
    steward.client.rooms = {}
    runtime = fleet_runtime(paths, config, {"general": owner, "helper": steward})
    room._put(
        SCHEDULED_TASK_EVENT_TYPE,
        LEGACY_TASK_ID,
        {"workflow": make_workflow(due=False).model_dump_json()},
        ids["general"],
    )

    assert await restore_schedules(runtime, owner, ROOM_ID) == 0
    [pending] = await get_scheduled_tasks_for_room(owner.client, ROOM_ID, paths)
    assert (pending.task_id, pending.status) == (LEGACY_TASK_ID, "pending")
    assert not runtime._runners
    owner.client.room_put_state.assert_not_awaited()
    steward.client.room_put_state.assert_not_awaited()
    assert await restore_schedules(runtime, steward, ROOM_ID) == 1
    [slot_id] = runtime._runners
    assert runtime._runners[slot_id][0].owner == "general"
    assert room.task(slot_id)["sender"] == ids["helper"]
    await runtime.stop()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("mode", "encrypted", "recurring", "partial_cache"),
    [
        ("sliding", True, False, False),
        ("sliding", False, False, False),
        ("sliding", True, True, False),
        ("sliding", True, False, True),
        ("classic", False, False, True),
        ("classic", False, False, False),
    ],
)
async def test_upgraded_schedule_waits_for_its_sending_owners_room_state(  # noqa: C901, PLR0915
    tmp_path: Path,
    mode: Literal["classic", "sliding"],
    encrypted: bool,
    recurring: bool,
    partial_cache: bool,
) -> None:
    """The sender must have its own baseline in Sliding; Classic still permits an uncached send."""
    config, paths, ids = config_and_ids(tmp_path, "general", "helper")
    config.matrix_sync = MatrixSyncConfig(mode=mode)
    config.scheduler_catch_up_grace_seconds = 0
    scheduled_at = datetime.now(UTC).replace(second=0, microsecond=0)
    clock = Mock(wraps=datetime)
    clock.now.return_value = scheduled_at
    room = SharedRoom({ids["general"]: 50, ids["helper"]: 100})
    client, steward_client = room.client(ids["general"]), room.client(ids["helper"])
    if not partial_cache:
        client.rooms.clear()
    client.olm = Mock()
    owner = scheduling_bot(client, agent_name="general")
    steward = scheduling_bot(steward_client, agent_name="helper")
    owner.retains_joined_room.return_value = True
    # In an uncached plaintext room no other bot can steward either publication or completion.
    bots = {"general": owner, "helper": steward} if encrypted or partial_cache else {"general": owner}
    restoring = steward if "helper" in bots else owner
    runtime = fleet_runtime(paths, config, bots)
    if encrypted:
        steward_client.rooms[ROOM_ID].encrypted = True
        room._put("m.room.encryption", "", {"algorithm": "m.megolm.v1.aes-sha2"}, ids["helper"])
    workflow = make_workflow().model_copy(
        update={"pre_approved_call": not recurring, "thread_id": None, "new_thread": True},
    )
    if recurring:
        workflow = workflow.model_copy(
            update={"schedule_type": "cron", "execute_at": None, "cron_schedule": CronSchedule()},
        )
        await plan_recurring_occurrence(
            paths,
            homeserver=client.homeserver,
            sender=client.user_id,
            room_id=ROOM_ID,
            task_id=LEGACY_TASK_ID,
            workflow_json=workflow.model_dump_json(),
            cron="* * * * *",
            now=scheduled_at - timedelta(minutes=1),
            grace_seconds=0,
        )
    room._put(SCHEDULED_TASK_EVENT_TYPE, LEGACY_TASK_ID, {"workflow": workflow.model_dump_json()}, ids["general"])
    activity, subscribed, waiting_for_baseline, settled = (asyncio.Event() for _ in range(4))
    baseline = False

    async def awaiting_room_state(room_id: str) -> bool:
        assert room_id == ROOM_ID
        if mode == "classic":
            activity.set()
        if not baseline:
            waiting_for_baseline.set()
        return not baseline

    async def subscribe(room_id: str) -> None:
        assert room_id == ROOM_ID
        activity.set()
        if owner.ensure_sliding_room_subscription.await_count == 1:
            clock.now.return_value = scheduled_at + timedelta(seconds=1)
            msg = "subscription transport unavailable"
            raise TimeoutError(msg)
        subscribed.set()

    async def send(
        sending_client: nio.AsyncClient,
        room_id: str,
        _content: object,
        *,
        cache_bypass: bool,
        **_kwargs: object,
    ) -> nio.RoomSendResponse | None:
        activity.set()
        assert sending_client is client
        cached = client.rooms.get(room_id)
        if not cache_bypass and (cached is None or not baseline):
            return None  # nio cannot send before the cached room has its state.
        assert cache_bypass is (mode == "classic" and not partial_cache)
        return nio.RoomSendResponse("$delivered", room_id)

    async def checkpoint(occurrence: RecurringOccurrence, cron: str, now: datetime, *, cron_timezone: str) -> None:
        assert occurrence.checkpoint.next_run_at == scheduled_at
        await complete_recurring_occurrence(occurrence, cron, now, cron_timezone=cron_timezone)
        settled.set()

    owner.awaiting_room_state.side_effect = awaiting_room_state
    owner.ensure_sliding_room_subscription.side_effect = subscribe
    try:
        with (
            patch("mindroom.scheduling.runtime._arm_scheduled_call", new=AsyncMock(return_value="armed")) as arm,
            patch.object(
                scheduling_executor,
                "_prepare_scheduled_trigger",
                wraps=scheduling_executor._prepare_scheduled_trigger,
            ) as trigger,
            patch.object(
                client_delivery,
                "_send_prepared_room_message",
                new=AsyncMock(side_effect=send),
            ) as wire,
            patch.object(
                scheduling_runtime,
                "complete_recurring_occurrence",
                new=AsyncMock(side_effect=checkpoint),
            ) as advance,
            patch.object(scheduling_runtime, "_TASK_STATE_POLL_INTERVAL_SECONDS", 0.05),
            patch.object(scheduling_runtime, "datetime", clock if recurring else datetime),
        ):
            assert await restore_schedules(runtime, restoring, ROOM_ID) == 1
            slot = migrated_slot_id(ROOM_ID, LEGACY_TASK_ID)
            async with asyncio.timeout(4):
                if mode == "sliding" or partial_cache:
                    await asyncio.wait_for(activity.wait(), timeout=2)
                    arm.assert_not_awaited()
                    wire.assert_not_awaited()
                    if mode == "sliding":
                        owner.ensure_sliding_room_subscription.assert_awaited()
                    else:
                        owner.awaiting_room_state.assert_awaited()
                    assert room.task(slot)["content"]["status"] == "pending"
                    trigger.assert_not_awaited()
                    advance.assert_not_awaited()
                    if mode == "sliding":
                        await subscribed.wait()
                    client.rooms[ROOM_ID] = nio.MatrixRoom(ROOM_ID, client.user_id, encrypted=encrypted)
                    await waiting_for_baseline.wait()
                    arm.assert_not_awaited()
                    wire.assert_not_awaited()
                    baseline = True
                if mode == "classic":
                    owner.ensure_sliding_room_subscription.assert_not_awaited()
                if recurring:
                    await settled.wait()
                    advance.assert_awaited_once()
                else:
                    if runner := runtime._runners.get(slot):
                        await runner[1]
                    assert room.task(slot)["content"]["status"] == "completed"
                    arm.assert_awaited_once_with(LEGACY_TASK_ID, workflow, config)
                wire.assert_awaited_once()
                trigger.assert_awaited_once()
                steward.ensure_sliding_room_subscription.assert_not_awaited()
    finally:
        await runtime.stop()


@pytest.mark.asyncio
@pytest.mark.parametrize("recurring", [False, True], ids=["once", "cron"])
async def test_first_successful_schedule_readiness_probe_observes_an_edit(
    sole_owner: _SoleOwner,
    recurring: bool,
) -> None:
    """A normal edit during the sender's first successful probe wins before arming or sending."""
    room, bot, client, runtime = sole_owner
    config, paths = runtime.config_provider(), runtime.runtime_paths
    config.matrix_sync = MatrixSyncConfig(mode="sliding")
    due = datetime.now(UTC).replace(second=0, microsecond=0)
    clock = Mock(wraps=datetime)
    clock.now.return_value = due
    workflow = make_workflow().model_copy(update={"execute_at": due})
    if recurring:
        workflow = workflow.model_copy(
            update={"schedule_type": "cron", "execute_at": None, "cron_schedule": CronSchedule()},
        )
        await plan_recurring_occurrence(
            paths,
            homeserver=client.homeserver,
            sender=client.user_id,
            room_id=ROOM_ID,
            task_id=TASK_ID,
            workflow_json=workflow.model_dump_json(),
            cron="* * * * *",
            now=due - timedelta(minutes=1),
            grace_seconds=0,
        )
    await save_task(runtime, client, workflow)
    probe_started, release, reread = asyncio.Event(), asyncio.Event(), asyncio.Event()

    async def awaiting_room_state(room_id: str) -> bool:
        assert room_id == ROOM_ID
        probe_started.set()
        await release.wait()
        return False

    read = scheduling_runtime._get_pending_task_record

    async def observe_read(*args: Any, **kwargs: Any) -> ScheduledTaskRecord | None:  # noqa: ANN401
        record = await read(*args, **kwargs)
        if release.is_set() and record is not None and record.workflow == edited:
            reread.set()
        return record

    edited = workflow.model_copy(
        update={"message": "Edited", "execute_at": None if recurring else due + timedelta(hours=1)},
    )
    bot.awaiting_room_state.side_effect = awaiting_room_state
    with (
        patch.object(scheduling_runtime, "datetime", clock),
        patch.object(scheduling_runtime, "_get_pending_task_record", side_effect=observe_read),
        patch.object(scheduling_executor, "execute_scheduled_workflow", delivered_workflow()) as execute,
    ):
        assert await restore_schedules(runtime, bot, ROOM_ID) == 1
        runner = runtime._runners[TASK_ID][1]
        await asyncio.wait_for(probe_started.wait(), timeout=2)
        existing = await get_scheduled_task(client, ROOM_ID, TASK_ID, paths)
        assert existing is not None
        saved = await save_edited_scheduled_task(client, edited, existing, paths, config=config, writers=runtime)
        assert saved.revision != existing.revision
        assert runtime._runners[TASK_ID][1] is runner
        assert not runner.done()
        release.set()
        await asyncio.wait_for(reread.wait(), timeout=2)
        execute.assert_not_awaited()
        assert room.task()["content"]["status"] == "pending"


@pytest_asyncio.fixture
async def legacy_heir(tmp_path: Path) -> AsyncIterator[_LegacyHeir]:
    """Build a clientless heir and a live steward in a real fleet, without starting either bot."""
    config, paths, ids = config_and_ids(tmp_path, "general", "helper")
    room = SharedRoom({ids["general"]: 100, ids["helper"]: 100})
    user = AgentMatrixUser(agent_name="helper", user_id=ids["helper"], password=None, display_name="Helper")
    bot = make_test_agent_bot(user, config=config, runtime_paths=paths)
    steward = scheduling_bot(room.client(ids["general"]), agent_name="general")
    orchestrator = bot.orchestrator
    orchestrator.fleet.add("general", steward)
    try:
        yield bot, steward, room, ids
    finally:
        await orchestrator.scheduled_tasks.stop()
        try:
            await orchestrator._workflow_runtime.close_store()
        finally:
            if orchestrator._open_journal is not None:
                await orchestrator._open_journal.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("startup", ["running", "retryable", "invited", "auth-failed"])
async def test_upgrade_resumes_the_prepared_legacy_checkpoint(legacy_heir: _LegacyHeir, startup: str) -> None:
    """Durable retention keeps the original sender through startup, even while waiting on repair."""
    bot, steward, room, ids = legacy_heir
    paths = bot.runtime_paths
    if startup in {"retryable", "auth-failed"}:
        bot.config.agents["helper"].rooms = [ROOM_ID]
    if startup == "invited":
        remember_invited_room(invited_rooms_path(paths, "helper"), ROOM_ID)
    steward.retains_joined_room.return_value = True
    # Reproduce the fleet flag set by a permanent startup failure, without starting a real client.
    fleet = bot.orchestrator.fleet
    fleet._slots["helper"].disabled = startup == "auth-failed"
    runtime = bot.orchestrator.scheduled_tasks
    client = room.client(ids["helper"])
    client.device_id = "TEST_DEVICE"
    workflow = make_workflow().model_copy(
        update={
            "schedule_type": "cron",
            "execute_at": None,
            "cron_schedule": CronSchedule(),
            "message": "@helper water the plants",
        },
    )
    source = SCHEDULED_TASK_EVENT_TYPE, LEGACY_TASK_ID
    room._put(
        *source,
        {"workflow": workflow.model_dump_json()},
        client.user_id if startup == "running" else ids["router"],
    )
    occurrence = await plan_recurring_occurrence(
        paths,
        homeserver=client.homeserver,
        sender=client.user_id,
        room_id=ROOM_ID,
        task_id=LEGACY_TASK_ID,
        workflow_json=workflow.model_dump_json(),
        cron="* * * * *",
        now=datetime.now(UTC) - timedelta(minutes=2),
        grace_seconds=3600,
    )
    await prepare_recurring_delivery(occurrence, {"msgtype": "m.text", "body": "Already prepared"}, client.device_id)
    settled = asyncio.Event()

    async def checkpoint(selected: RecurringOccurrence, cron: str, now: datetime, *, cron_timezone: str) -> None:
        assert selected.path == occurrence.path
        await complete_recurring_occurrence(selected, cron, now, cron_timezone=cron_timezone)
        settled.set()

    sent = AsyncMock(return_value=SimpleNamespace(event_id="$delivered"))
    slot = migrated_slot_id(ROOM_ID, LEGACY_TASK_ID)
    with (
        patch.object(bot, "awaiting_room_state", new=AsyncMock(return_value=False)),
        patch.object(client_delivery, "send_frozen_outcome", sent),
        patch.object(
            scheduling_runtime,
            "complete_recurring_occurrence",
            new=AsyncMock(side_effect=checkpoint),
        ) as advance,
    ):
        if startup != "running":
            restored = await restore_schedules(runtime, steward, ROOM_ID)
            pending = room.task(slot)["content"]
            assert (pending["owner"], pending["status"]) == (client.user_id, "pending")
            assert room.events[source]["content"] == {}
            assert restored == 0
            assert not runtime._runners
            sent.assert_not_awaited()
        fleet._slots["helper"].disabled = False
        bot.client = client
        bot.running = bot._first_sync_done = True
        assert await restore_schedules(runtime, bot, ROOM_ID) == 1
        await asyncio.wait_for(settled.wait(), timeout=2)
        sent.assert_awaited_once()
        advance.assert_awaited_once()
        assert sent.await_args.args[0] is client
        assert (sent.await_args.kwargs["transaction_id"], sent.await_args.args[2]["body"]) == (
            occurrence.transaction_id,
            "Already prepared",
        )


@pytest.mark.asyncio
async def test_upgrade_leaves_a_router_schedule_pending_without_dm_proof(legacy_heir: _LegacyHeir) -> None:
    """Membership alone cannot elect a clientless bot that has no durable retention proof."""
    bot, steward, room, ids = legacy_heir
    source = SCHEDULED_TASK_EVENT_TYPE, LEGACY_TASK_ID
    workflow = make_workflow(due=False).model_copy(update={"message": "@helper water the plants"})
    content = {"workflow": workflow.model_dump_json()}
    room._put(*source, content, ids["router"])

    assert await restore_schedules(bot.orchestrator.scheduled_tasks, steward, ROOM_ID) == 0
    assert schedule_address(migrated_slot_id(ROOM_ID, LEGACY_TASK_ID)) not in room.events
    assert room.events[source]["content"] == content
    assert not await bot.retains_joined_room(ROOM_ID)
