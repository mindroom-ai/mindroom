"""Recover pending per-task Matrix state into reusable schedule slots."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any
from unittest.mock import AsyncMock, Mock, patch

import nio
import pytest
import pytest_asyncio
from aiohttp import ClientResponse

from mindroom.config.agent import RoomConfig
from mindroom.config.matrix import MatrixSyncConfig
from mindroom.entity_resolution import owner_matrix_id
from mindroom.event_journal.models import RoomMembershipPosition
from mindroom.matrix import client_delivery
from mindroom.matrix.client_session import MindRoomAsyncClient
from mindroom.matrix.identity import managed_account_key
from mindroom.matrix.invited_rooms_store import invited_rooms_path, remember_invited_room
from mindroom.matrix.state import update_matrix_state
from mindroom.matrix.users import AgentMatrixUser
from mindroom.matrix_content_keys import (
    SCHEDULED_SLOT_EVENT_TYPE,
    SCHEDULED_TASK_EVENT_TYPE,
    SCHEDULED_TASK_EVENT_TYPES,
)
from mindroom.message_target import MessageTarget
from mindroom.scheduling import executor as scheduling_executor
from mindroom.scheduling import runtime as scheduling_runtime
from mindroom.scheduling.errors import ScheduledTaskNotFoundError, ScheduledTaskStorageError, SchedulingError
from mindroom.scheduling.recurring_schedule import (
    complete_recurring_occurrence,
    plan_recurring_occurrence,
    prepare_recurring_delivery,
)
from mindroom.scheduling.slots import migrated_slot_id, new_slot_task_id, schedule_address
from mindroom.scheduling.tasks import (
    SCHEDULE_CANCELLED_REASON,
    CronSchedule,
    ScheduledTaskRecord,
    ScheduledWorkflow,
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
    NATIVE_SLOT_ID,
    ROOM_ID,
    TASK_ID,
    SharedRoom,
    config_and_ids,
    delivered_workflow,
    hold_writes,
    make_workflow,
    restore_schedules,
    save_task,
    scheduled_task_runtime,
    scheduling_bot,
    slot_content,
)

if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from pathlib import Path

    from mindroom.bot import AgentBot
    from mindroom.matrix.state import MatrixState
    from mindroom.scheduling.recurring_schedule import RecurringOccurrence

    type _LegacyHeir = tuple[AgentBot, AgentBot, SharedRoom, dict[str, str]]
    type _OwnerAndSteward = tuple[SharedRoom, AgentBot, AgentBot, scheduling_runtime.ScheduledTaskRuntime]
    type _SoleOwner = tuple[SharedRoom, AgentBot, AsyncMock, scheduling_runtime.ScheduledTaskRuntime]

_SOURCE = SCHEDULED_TASK_EVENT_TYPE, LEGACY_TASK_ID
_MIGRATED_SLOT = migrated_slot_id(ROOM_ID, LEGACY_TASK_ID)


@pytest_asyncio.fixture
async def sole_owner(tmp_path: Path) -> AsyncIterator[_SoleOwner]:
    """One powered owner, with a fresh scheduler and a Matrix room independent of its cache."""
    config, paths, ids = config_and_ids(tmp_path)
    room = SharedRoom({ids["general"]: 100})
    client = room.client(ids["general"])
    bot = scheduling_bot(client, agent_name="general")
    runtime = scheduled_task_runtime(paths, bot, config=config)
    try:
        yield room, bot, client, runtime
    finally:
        await runtime.stop()


@pytest_asyncio.fixture
async def owner_and_steward(tmp_path: Path, request: pytest.FixtureRequest) -> AsyncIterator[_OwnerAndSteward]:
    """A pending legacy source owned by one bot in a room stewarded by another."""
    config, paths, ids = config_and_ids(tmp_path, "general", "helper")
    room = SharedRoom({ids["general"]: getattr(request, "param", 50), ids["helper"]: 100})
    owner = scheduling_bot(room.client(ids["general"]), agent_name="general")
    steward = scheduling_bot(room.client(ids["helper"]), agent_name="helper")
    payload = {"workflow": make_workflow(due=False).model_dump_json()}
    room._put(SCHEDULED_TASK_EVENT_TYPE, LEGACY_TASK_ID, payload, ids["general"])
    runtime = scheduled_task_runtime(paths, owner, steward, config=config)
    try:
        yield room, owner, steward, runtime
    finally:
        await runtime.stop()


@pytest.mark.asyncio
@pytest.mark.parametrize("boundary", ["heir", "verification", "retention", "kept-epoch", "kept-verification"])
async def test_conversion_rechecks_source_and_epoch_after_awaits(
    owner_and_steward: _OwnerAndSteward,
    boundary: str,
) -> None:
    """Awaited election and publication proof cannot carry stale conversion authority."""
    room, owner, steward, runtime = owner_and_steward
    client = steward.client
    slot = _MIGRATED_SLOT
    if boundary == "heir":
        room._put(
            *_SOURCE,
            {**room.events[_SOURCE]["content"], "owner": owner_matrix_id(runtime.runtime_paths)},
            owner.agent_user.user_id,
        )
    position = steward.journal_principal().ingestion_membership_position
    position.return_value = RoomMembershipPosition("join", 7)
    entered, release = asyncio.Event(), asyncio.Event()
    read = client.room_get_state_event.side_effect

    async def retains(_room_id: str) -> bool:
        if boundary in {"heir", "retention"}:
            entered.set()
            await release.wait()
        return True

    async def read_slot(**kwargs: Any) -> nio.Response:  # noqa: ANN401
        address = kwargs["event_type"], kwargs["state_key"]
        if (
            boundary in {"verification", "kept-verification"}
            and address == schedule_address(slot)
            and address in room.events
        ) or (boundary == "kept-epoch" and address == _SOURCE):
            entered.set()
            await release.wait()
        return await read(**kwargs)

    owner.retains_joined_room.side_effect = retains
    client.room_get_state_event.side_effect = read_slot
    async with asyncio.timeout(3):
        batch = runtime.queue_room_recovery(steward, {ROOM_ID})
        assert batch is not None
        await entered.wait()
        if boundary in {"kept-epoch", "kept-verification"}:
            position.return_value = RoomMembershipPosition("join", 8)
        else:
            room._put(*_SOURCE, {}, owner.agent_user.user_id)
        release.set()
        await batch
    assert not runtime._runners
    if boundary in {"heir", "kept-epoch"}:
        client.room_put_state.assert_not_awaited()
    else:
        client.room_put_state.assert_awaited_once()  # Verified slot is pending for its actual owner.
        assert room.task(slot)["content"]["status"] == "pending"
        assert bool(room.events[_SOURCE]["content"]) == (boundary == "kept-verification")
        await restore_schedules(runtime, owner, ROOM_ID)
        assert list(runtime._runners) == [slot]


@pytest.mark.asyncio
@pytest.mark.parametrize("departed", [False, True], ids=["joined", "departed-during-read"])
async def test_queued_epoch_applies_through_legacy_publication(sole_owner: _SoleOwner, departed: bool) -> None:
    """The ordinary detached join scan converts legacy schedules only within the reported join epoch."""
    room, bot, client, runtime = sole_owner
    slot_id = _MIGRATED_SLOT
    room._put(*_SOURCE, {"workflow": make_workflow(due=False).model_dump_json()}, client.user_id)
    position = bot.journal_principal().ingestion_membership_position
    position.return_value = RoomMembershipPosition("join", 7)
    entered, finish = asyncio.Event(), asyncio.Event()
    read = client.room_get_state_event.side_effect

    async def held_slot(*, room_id: str, event_type: str, state_key: str) -> nio.Response:
        if (event_type, state_key) == schedule_address(slot_id) and not entered.is_set():
            entered.set()
            await finish.wait()
        return await read(room_id=room_id, event_type=event_type, state_key=state_key)

    client.room_get_state_event.side_effect = held_slot
    async with asyncio.timeout(3):
        batch = runtime.queue_room_recovery(bot, {ROOM_ID}, epoch=7)
        assert batch is not None
        await entered.wait()
        if departed:
            position.return_value = RoomMembershipPosition("leave", 8)
        finish.set()
        await batch
    if departed:
        client.room_put_state.assert_not_awaited()
        assert room.events[_SOURCE]["content"]
        assert slot_id not in runtime._runners
    else:
        assert room.task(slot_id)["content"]["legacy_id"] == LEGACY_TASK_ID
        assert room.events[_SOURCE]["content"] == {}
        assert slot_id in runtime._runners


@pytest.mark.asyncio
async def test_restore_moves_pending_legacy_task_once(
    owner_and_steward: _OwnerAndSteward,
) -> None:
    """Concurrent stale nominations publish once; a cold owner restart reads the unchanged generation."""
    room, owner, steward, runtime = owner_and_steward
    workflow = make_workflow(due=False).model_dump_json(indent=2)
    owner_id = owner.agent_user.user_id
    room._put(*_SOURCE, {"workflow": workflow, "revision": "original", "legacy_id": "not-the-source-key"}, owner_id)
    [unresolved] = await get_scheduled_tasks_for_room(owner.client, ROOM_ID, runtime.runtime_paths)
    assert unresolved.execution_id == LEGACY_TASK_ID
    snapshot = nio.RoomGetStateResponse(list(room.events.values()), ROOM_ID)
    for bot in (owner, steward):
        bot.client.room_get_state.side_effect = None
        bot.client.room_get_state.return_value = snapshot
    writing, release = hold_writes(steward.client)
    # Pin the historical address and the generation independently of the migration helper.
    slot = "s1_hDkr-QLbK-FJxKcc_wwUqIrvik1ixKmva"
    lock = schedule_state_address_lock(owner.client, ROOM_ID, schedule_address(slot))
    acquire = lock.acquire
    contending = asyncio.Event()

    async def observe_acquire() -> bool:
        if lock.locked():
            contending.set()
        return await acquire()

    with patch.object(lock, "acquire", new=observe_acquire):
        async with asyncio.timeout(2), asyncio.TaskGroup() as group:
            group.create_task(restore_schedules(runtime, owner, ROOM_ID))
            await writing.wait()
            group.create_task(restore_schedules(runtime, steward, ROOM_ID))
            await contending.wait()
            release.set()

    assert list(runtime._runners) == [slot]
    assert steward.client.room_put_state.await_count == 2
    assert room.events[_SOURCE]["content"] == {}
    assert room.task(slot)["content"] == {
        "task_id": slot,
        "legacy_id": LEGACY_TASK_ID,
        "workflow": workflow,
        "revision": "original",
        "owner": owner_id,
        "status": "pending",
    }
    await runtime.stop()
    restarted_owner = scheduling_bot(room.client(owner_id), agent_name="general")
    restarted = scheduled_task_runtime(runtime.runtime_paths, restarted_owner, config=runtime.config_provider())
    try:
        assert await restore_schedules(restarted, restarted_owner, ROOM_ID) == 1
        restarted_owner.client.room_put_state.assert_not_awaited()
    finally:
        await restarted.stop()


@pytest.mark.asyncio
async def test_owners_join_snapshot_can_recover_a_slot_committed_during_the_join(
    owner_and_steward: _OwnerAndSteward,
) -> None:
    """A validated owner with an older snapshot must not miss a slot the steward couldn't admit for them."""
    room, owner, steward, runtime = owner_and_steward
    owner_id, steward_id = owner.agent_user.user_id, steward.agent_user.user_id
    room._put("m.room.member", owner_id, {"membership": "invite"}, steward_id)
    steward_snapshot = nio.RoomGetStateResponse(list(room.events.values()), ROOM_ID)
    steward.client.room_get_state = AsyncMock(return_value=steward_snapshot)
    room._put("m.room.member", owner_id, {"membership": "join"}, owner_id)
    owner_snapshot = nio.RoomGetStateResponse(list(room.events.values()), ROOM_ID)
    owner.client.room_get_state = AsyncMock(return_value=owner_snapshot)
    assert await restore_schedules(runtime, steward, ROOM_ID) == 0
    assert room.events[_SOURCE]["content"] == {}
    assert await restore_schedules(runtime, owner, ROOM_ID) == 1
    assert list(runtime._runners) == [_MIGRATED_SLOT]


@pytest.mark.asyncio
async def test_committed_legacy_schedules_finish_while_one_source_retirement_stalls(sole_owner: _SoleOwner) -> None:
    """The old key's cleanup cannot delay admission or settlement, including of a sibling source."""
    room, bot, client, runtime = sole_owner
    old_ids = (LEGACY_TASK_ID, "other-reminder")
    slots = {schedule_address(migrated_slot_id(ROOM_ID, old_id)): asyncio.Event() for old_id in old_ids}
    payload = {"workflow": make_workflow().model_dump_json()}
    for old_id in old_ids:
        room._put(SCHEDULED_TASK_EVENT_TYPE, old_id, payload, client.user_id)
    started, release = asyncio.Event(), asyncio.Event()
    write = client.room_put_state.side_effect

    async def hold_retirement(**kwargs: Any) -> object:  # noqa: ANN401
        address = kwargs["event_type"], kwargs["state_key"]
        if address == (SCHEDULED_TASK_EVENT_TYPE, LEGACY_TASK_ID):
            started.set()
            await release.wait()
        outcome = await write(**kwargs)
        if address in slots and kwargs["content"]["status"] == "completed":
            slots[address].set()
        return outcome

    client.room_put_state.side_effect = hold_retirement
    with patch("mindroom.scheduling.executor.execute_scheduled_workflow", new=delivered_workflow()) as execute:
        async with asyncio.timeout(3), asyncio.TaskGroup() as group:
            group.create_task(restore_schedules(runtime, bot, ROOM_ID))
            await started.wait()
            try:
                await asyncio.gather(*(completed.wait() for completed in slots.values()))
                assert room.events[SCHEDULED_TASK_EVENT_TYPE, LEGACY_TASK_ID]["content"] == payload
                assert sorted(call.args[6] for call in execute.await_args_list) == sorted(old_ids)
            finally:
                release.set()
    assert room.events[SCHEDULED_TASK_EVENT_TYPE, LEGACY_TASK_ID]["content"] == {}


@pytest.mark.asyncio
async def test_stop_cancels_and_joins_all_legacy_publications_before_restart(sole_owner: _SoleOwner) -> None:
    """Scheduler shutdown owns detached recovery, even while one cancelled source is still unwinding."""
    room, bot, client, runtime = sole_owner
    paths, config = runtime.runtime_paths, runtime.config_provider()
    sources = [(SCHEDULED_TASK_EVENT_TYPE, old_id) for old_id in (LEGACY_TASK_ID, "slower")]
    payload = {"workflow": make_workflow(due=False).model_dump_json()}
    for source in sources:
        room._put(*source, payload, client.user_id)
    held, cancelling, finish = asyncio.Event(), asyncio.Event(), asyncio.Event()
    slow = schedule_address(migrated_slot_id(ROOM_ID, "slower"))[1]
    write = client.room_put_state.side_effect

    async def hold_publication(**kwargs: Any) -> None:  # noqa: ANN401
        if client.room_put_state.await_count == len(sources):
            held.set()
        try:
            await asyncio.Future()
        finally:
            if kwargs["state_key"] == slow:
                cancelling.set()
                await finish.wait()

    client.room_put_state.side_effect = hold_publication
    async with asyncio.timeout(3), asyncio.TaskGroup() as group:
        try:
            batch = runtime.queue_room_recovery(bot, {ROOM_ID})
            assert batch is not None
            await held.wait()
            assert list(runtime._recoveries) == [batch]
            bot.create_owned_task.assert_called_once()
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
    restarted = scheduled_task_runtime(paths, bot, config=config)
    try:
        assert await restore_schedules(restarted, bot, ROOM_ID) == len(sources)
        assert set(restarted._runners) == {migrated_slot_id(ROOM_ID, key) for _, key in sources}
        assert all(room.events[source]["content"] == {} for source in sources)
    finally:
        await restarted.stop()


@pytest.mark.asyncio
@pytest.mark.parametrize("stage", ["before-queue", "room-read", "settlement"])
async def test_stop_joins_in_flight_batch_before_new_writes(sole_owner: _SoleOwner, stage: str) -> None:
    """Stop joins a held read or an ancient native settlement, and fences later conversion."""
    room, bot, client, runtime = sole_owner
    if stage == "before-queue":
        await runtime.stop()
        assert runtime.queue_room_recovery(bot, {ROOM_ID}) is None
        client.room_get_state.assert_not_awaited()
        bot.create_owned_task.assert_not_called()
        return

    old = make_workflow().model_copy(update={"execute_at": datetime.now(UTC) - timedelta(days=2)})
    await save_task(runtime, client, old)
    client.room_put_state.reset_mock()
    room._put(*_SOURCE, {"workflow": make_workflow(due=False).model_dump_json()}, client.user_id)
    entered, unwinding, release = asyncio.Event(), asyncio.Event(), asyncio.Event()

    async def hold(*_args: object, **_kwargs: object) -> None:
        entered.set()
        try:
            await asyncio.Future()
        finally:
            unwinding.set()
            await release.wait()

    mock = client.room_get_state if stage == "room-read" else client.room_put_state
    mock.side_effect = hold
    async with asyncio.timeout(3), asyncio.TaskGroup() as group:
        batch = runtime.queue_room_recovery(bot, {ROOM_ID})
        assert batch is not None
        try:
            await entered.wait()
            stop = group.create_task(runtime.stop())
            await unwinding.wait()
            assert not stop.done()
        finally:
            release.set()
    assert batch.cancelled()
    assert room.task()["content"]["status"] == "pending"
    assert room.events[_SOURCE]["content"]
    assert not runtime._runners


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["verification-delay", "lost-ack", "rate-limit"])
async def test_restore_recovers_a_committed_upgrade_after_a_transport_failure(
    sole_owner: _SoleOwner,
    failure: str,
) -> None:
    """Verify committed writes without repeating ambiguous PUTs, but honor a definite rate limit."""
    room, bot, client, runtime = sole_owner
    slot_id = _MIGRATED_SLOT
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
async def test_recovery_does_not_nominate_a_source_for_an_invited_reader(sole_owner: _SoleOwner) -> None:
    """A kept-room read alone must not grant conversion authority to an invited bot."""
    room, bot, client, runtime = sole_owner
    room._put("m.room.member", client.user_id, {"membership": "invite"}, client.user_id)
    room._put(*_SOURCE, {"workflow": make_workflow(due=False).model_dump_json()}, client.user_id)
    with patch("mindroom.scheduling.runtime.recover_source", new_callable=AsyncMock) as recover:
        await restore_schedules(runtime, bot, ROOM_ID)
    recover.assert_not_called()
    assert _SOURCE in room.events


@pytest.mark.asyncio
@pytest.mark.parametrize("block", ["publication", "retirement"])
async def test_queued_batch_admits_later_room_while_a_source_is_blocked(  # noqa: PLR0915 - shared publication/retirement oracle
    sole_owner: _SoleOwner,
    block: str,
) -> None:
    """One queue call returns immediately; it admits both rooms without joining unrelated conversion I/O."""
    room, bot, client, runtime = sole_owner
    other_id = "!z-later:localhost"
    later = SharedRoom({client.user_id: 100}, room_id=other_id).client(client.user_id)
    workflow = make_workflow(due=False)
    await save_task(runtime, client, workflow)
    await persist_scheduled_task_state(
        later,
        ScheduledTaskRecord(
            NATIVE_SLOT_ID,
            other_id,
            "pending",
            None,
            workflow.model_copy(update={"room_id": other_id}),
            owner_id=client.user_id,
        ),
        config=runtime.config_provider(),
    )
    room._put(*_SOURCE, {"workflow": workflow.model_dump_json()}, client.user_id)
    entered, release, later_admitted = asyncio.Event(), asyncio.Event(), asyncio.Event()
    snapshot, exact, write = (
        client.room_get_state.side_effect,
        client.room_get_state_event.side_effect,
        client.room_put_state.side_effect,
    )

    async def full(room_id: str) -> nio.RoomGetStateResponse:
        # Force the source to be active before the later room snapshot returns: no scheduling coincidence.
        if room_id == other_id:
            await entered.wait()
            return await later.room_get_state(room_id)
        return await snapshot(room_id)

    async def read(room_id: str, **address: str) -> nio.Response:
        if room_id == other_id:
            return await later.room_get_state_event(room_id=room_id, **address)
        return await exact(room_id=room_id, **address)

    original_send = client._send.side_effect

    async def send(*args: object, **kwargs: Any) -> object:  # noqa: ANN401
        _, _, request_room = kwargs.get("response_data", (None, None, None))
        target = later._send if request_room == other_id else original_send
        return await target(*args, **kwargs)

    async def put(**kwargs: Any) -> nio.Response:  # noqa: ANN401
        if (kwargs["event_type"] == SCHEDULED_TASK_EVENT_TYPE) == (block == "retirement"):
            entered.set()
            await release.wait()
        return await write(**kwargs)

    client._send.side_effect = send
    client.room_get_state.side_effect = full
    client.room_get_state_event.side_effect = read
    client.room_put_state.side_effect = put
    start = runtime._start_runner

    def observe(owner: str, task_id: str, admitted: ScheduledWorkflow) -> bool:
        result = start(owner, task_id, admitted)
        if admitted.room_id == other_id:
            later_admitted.set()
        return result

    with patch.object(runtime, "_start_runner", side_effect=observe):
        batch = runtime.queue_room_recovery(bot, {ROOM_ID, other_id})
        assert batch is not None
        # The callback itself must do no I/O, not merely exit before retirement.
        client.room_get_state.assert_not_awaited()
        async with asyncio.timeout(3):
            try:
                await later_admitted.wait()
                assert not batch.done()
                assert list(runtime._recoveries) == [batch]
                bot.create_owned_task.assert_called_once()
                assert {runner.room_id for runner, _ in runtime._runners.values()} == {ROOM_ID, other_id}
                pending = await get_scheduled_task(client, other_id, NATIVE_SLOT_ID, runtime.runtime_paths)
                assert pending is not None
                assert (pending.room_id, pending.task_id, pending.status) == (other_id, NATIVE_SLOT_ID, "pending")
                assert room.events[_SOURCE]["content"]
            finally:
                release.set()
            await batch
            assert len(runtime._runners) == 3
    assert room.events[_SOURCE]["content"] == {}


@pytest.mark.asyncio
async def test_a_sole_uncached_owner_can_settle_an_ancient_migrated_schedule(sole_owner: _SoleOwner) -> None:
    """Cold startup settles an expired schedule without starting a runner or needing a cached steward."""
    room, bot, client, runtime = sole_owner
    runtime.config_provider().matrix_sync = MatrixSyncConfig(mode="sliding")
    client.rooms.clear()
    workflow = make_workflow().model_copy(update={"execute_at": datetime.now(UTC) - timedelta(days=2)})
    room._put(*_SOURCE, {"workflow": workflow.model_dump_json()}, client.user_id)

    assert await restore_schedules(runtime, bot, ROOM_ID) == 0
    assert room.task(_MIGRATED_SLOT)["content"]["status"] == "failed"
    assert room.events[_SOURCE]["content"] == {}
    assert not runtime._runners


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("blocked", "error"),
    [
        ("wrong room", "invalid .*repair"),
        ("no event ID", "invalid .*repair"),
        ("settled source", "not found"),
        ("forged source", "not found"),
        ("malformed slot", "upgrade"),
        ("unreadable slot", "Failed to get scheduled task"),
        ("foreign slot", "upgrade"),
        ("reused slot", "not found"),
        ("no slot power", "moderator rights"),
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
    slot = _MIGRATED_SLOT
    if blocked in {"no event ID", "settled source", "forged source"}:
        payload["workflow"] = "invalid JSON"
    if blocked == "wrong room":
        payload["workflow"] = '{"room_id": "!foreign:localhost"}'
    if blocked == "settled source":
        payload["status"] = "cancelled"
    room._put(*_SOURCE, payload, "@other:localhost" if blocked == "forged source" else client.user_id)
    if blocked == "no event ID":
        del room.events[_SOURCE]["event_id"]
    if blocked == "unreadable slot":
        client.room_get_state_event.side_effect = None
        client.room_get_state_event.return_value = nio.RoomGetStateEventError(
            "unavailable",
            "M_NOT_FOUND",
            http_status=503,
        )
    elif blocked.endswith(" slot"):
        generation = new_slot_task_id(reuse=slot) if blocked == "reused slot" else slot
        content = slot_content(generation, {**payload, "status": "pending"}, owner=client.user_id)
        if blocked != "reused slot":
            content["legacy_id"] = LEGACY_TASK_ID
        author = "@other:localhost" if blocked == "foreign slot" else client.user_id
        room._put(*schedule_address(slot), {} if blocked == "malformed slot" else content, author)
    if blocked == "no slot power":
        room.events["m.room.power_levels", ""]["content"]["events"] = {SCHEDULED_SLOT_EVENT_TYPE: 101}
    elif blocked == "refused":
        client.room_put_state.side_effect = None
        client.room_put_state.return_value = nio.RoomPutStateError("refused", "M_FORBIDDEN")

    before = dict(room.events)
    with (
        patch("mindroom.scheduling.tasks.withdraw_scheduled_call", new_callable=AsyncMock) as withdraw,
        pytest.raises(SchedulingError, match=error),
    ):
        await cancel_scheduled_task(client, ROOM_ID, LEGACY_TASK_ID, runtime.runtime_paths, runtime)
    withdraw.assert_not_awaited()
    assert room.events == before
    assert client.room_put_state.await_count == (1 if blocked == "refused" else 0)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "interruption",
    ["none", "source replaced", "source redacted", "slot occupied", "withdrawal failed", "write refused"],
)
async def test_explicit_cancel_can_retire_only_the_exact_unusable_source(
    sole_owner: _SoleOwner,
    interruption: str,
) -> None:
    """Only a fresh, trusted old address can be retired, after withdrawal by its key."""
    room, _, client, runtime = sole_owner
    destination = schedule_address(_MIGRATED_SLOT)
    payload = {"workflow": "invalid JSON", "task_id": "not-the-key", "legacy_id": "not-the-key-either"}
    room._put(*_SOURCE, payload, client.user_id)
    if interruption == "write refused":
        room.events["m.room.power_levels", ""]["content"]["events"] = {SCHEDULED_TASK_EVENT_TYPE: 101}

    async def withdraw(task_id: str, *, reason: str) -> None:
        assert (task_id, reason) == (LEGACY_TASK_ID, SCHEDULE_CANCELLED_REASON)
        client.room_put_state.assert_not_awaited()
        if interruption == "source replaced":
            room._put(*_SOURCE, payload, client.user_id)  # Same bytes, different generation.
        if interruption == "source redacted":
            room.events[_SOURCE]["unsigned"] = {"redacted_because": {"event_id": "$redaction"}}
        if interruption == "slot occupied":
            room._put(*destination, {}, client.user_id)
        if interruption == "withdrawal failed":
            raise ScheduledTaskStorageError(interruption)

    cancel = cancel_scheduled_task(client, ROOM_ID, LEGACY_TASK_ID, runtime.runtime_paths, runtime)
    with patch("mindroom.scheduling.tasks.withdraw_scheduled_call", side_effect=withdraw) as withdrawal:
        if interruption == "none":
            assert "Cancelled" in await cancel
        else:
            with pytest.raises(
                SchedulingError,
                match={
                    "source replaced": "changed during cancellation",
                    "source redacted": "changed during cancellation",
                    "slot occupied": "pending a schedule upgrade",
                    "withdrawal failed": "withdrawal failed",
                    "write refused": "moderator rights",
                }[interruption],
            ):
                await cancel
    withdrawal.assert_awaited_once()
    if interruption in {"none", "write refused"}:
        client.room_put_state.assert_awaited_once_with(
            room_id=ROOM_ID,
            event_type=_SOURCE[0],
            state_key=_SOURCE[1],
            content={},
        )
    else:
        client.room_put_state.assert_not_awaited()
    assert room.events[_SOURCE]["content"] == ({} if interruption == "none" else payload)
    assert (destination in room.events) == (interruption == "slot occupied")


@pytest.mark.asyncio
async def test_cancel_all_reports_partial_success_with_a_blocked_upgrade(sole_owner: _SoleOwner) -> None:
    """Settle native and usable old handles, report blocked ones, then retire the legacy source without a runner."""
    room, bot, client, runtime = sole_owner
    paths = runtime.runtime_paths
    workflow = make_workflow(due=False)
    await save_task(runtime, client, workflow)
    payload = {"workflow": workflow.model_dump_json()}
    room._put(SCHEDULED_TASK_EVENT_TYPE, LEGACY_TASK_ID, payload, client.user_id)
    invalid = {"workflow": "invalid JSON", "status": "pending"}
    room._put(SCHEDULED_TASK_EVENT_TYPE, "blocked", invalid, client.user_id)
    room._put(*schedule_address(migrated_slot_id(ROOM_ID, "blocked")), {}, "@other:localhost")
    room._put(SCHEDULED_TASK_EVENT_TYPE, "foreign", {"workflow": '{"room_id": "!foreign:localhost"}'}, client.user_id)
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

    with patch("mindroom.scheduling.tasks.withdraw_scheduled_call", new_callable=AsyncMock) as withdraw:
        result = await cancel_all_scheduled_tasks(client, ROOM_ID, paths)
    withdraw.assert_awaited_once_with("malformed", reason=SCHEDULE_CANCELLED_REASON)

    assert result == (
        "✅ Cancelled 3 scheduled task(s)\n⚠️ 1 legacy task(s) not cancelled: schedule upgrade pending. Try again later."
        "\n⚠️ 1 legacy task(s) not cancelled: invalid legacy source; repair required."
    )
    assert room.task()["content"]["status"] == "cancelled"
    assert room.events[SCHEDULED_TASK_EVENT_TYPE, LEGACY_TASK_ID]["content"] == payload
    assert room.events[SCHEDULED_TASK_EVENT_TYPE, "malformed"]["content"] == {}
    assert room.events[SCHEDULED_TASK_EVENT_TYPE, "blocked"]["content"] == invalid
    assert room.task(slot)["content"]["status"] == "completed"
    client.room_get_state.assert_awaited_once_with(ROOM_ID)
    assert [c.kwargs["event_type"] for c in client.room_put_state.await_args_list] == [
        *[SCHEDULED_SLOT_EVENT_TYPE] * 3,
        SCHEDULED_TASK_EVENT_TYPE,
    ]
    assert not await get_scheduled_tasks_for_room(client, ROOM_ID, paths)
    assert await restore_schedules(runtime, bot, ROOM_ID) == 0
    assert not runtime._runners
    assert room.events[SCHEDULED_TASK_EVENT_TYPE, LEGACY_TASK_ID]["content"] == {}
    recovered = await get_scheduled_task(client, ROOM_ID, LEGACY_TASK_ID, paths)
    assert recovered is not None
    assert (recovered.status, recovered.execution_id) == ("cancelled", LEGACY_TASK_ID)


@pytest.mark.asyncio
@pytest.mark.parametrize("failure_type", list(SCHEDULED_TASK_EVENT_TYPES))
async def test_interrupted_upgrade_keeps_other_work_and_does_not_republish_a_newer_edit(
    sole_owner: _SoleOwner,
    failure_type: str,
) -> None:
    """A refused publication leaves the source; refused cleanup leaves the canonical slot usable and authoritative."""
    room, bot, client, current = sole_owner
    paths, config = current.runtime_paths, current.config_provider()
    workflow = make_workflow(due=False)
    await save_task(current, client, workflow)
    room._put(SCHEDULED_TASK_EVENT_TYPE, LEGACY_TASK_ID, {"workflow": workflow.model_dump_json()}, client.user_id)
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
    restarted = scheduled_task_runtime(paths, bot, config=config)
    try:
        assert await restore_schedules(restarted, bot, ROOM_ID) == 2
        recovered = await get_scheduled_task(client, ROOM_ID, LEGACY_TASK_ID, paths)
        assert recovered is not None
        assert recovered.workflow.message == (
            workflow.message if failure_type == SCHEDULED_SLOT_EVENT_TYPE else "Newer edit"
        )
        assert room.events[SCHEDULED_TASK_EVENT_TYPE, LEGACY_TASK_ID]["content"] == {}
    finally:
        await restarted.stop()


@pytest.mark.asyncio
@pytest.mark.parametrize("source_read_fails", [False, True])
async def test_creation_reuses_a_settled_migrated_slot_only_after_source_cleanup(
    sole_owner: _SoleOwner,
    source_read_fails: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A settled generation keeps its physical address until it has retired the old source."""
    room, bot, client, runtime = sole_owner
    config, paths = runtime.config_provider(), runtime.runtime_paths
    powers = room.events["m.room.power_levels", ""]["content"]
    powers["events"] = {SCHEDULED_TASK_EVENT_TYPE: 101}
    room._put(*_SOURCE, {"workflow": make_workflow(due=False).model_dump_json()}, client.user_id)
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
        if source_read_fails and (event_type, state_key) == _SOURCE:
            return nio.RoomGetStateEventError("forbidden", "M_FORBIDDEN")
        return await read(room_id, event_type, state_key)

    assert await restore_schedules(runtime, bot, ROOM_ID) == 1
    [migrated_id] = runtime._runners
    await cancel_scheduled_task(client, ROOM_ID, LEGACY_TASK_ID, paths, runtime)
    client.room_get_state_event.side_effect = read_source_if_visible

    await schedule_task(context, message="Before cleanup", delay_seconds=60, new_thread=False)

    assert room.task(migrated_id)["content"]["task_id"] == migrated_id
    assert room.task(migrated_id)["content"]["status"] == "cancelled"
    assert room.events[_SOURCE]["content"]
    assert len(await get_scheduled_tasks_for_room(client, ROOM_ID, paths)) == 1

    client.room_get_state_event.side_effect = read
    powers["events"] = {}
    assert await restore_schedules(runtime, bot, ROOM_ID) == 1
    assert room.events[_SOURCE]["content"] == {}

    await schedule_task(context, message="After cleanup", delay_seconds=60, new_thread=False)

    replacement = room.task(migrated_id)["content"]
    assert replacement["status"] == "pending"
    assert replacement["task_id"] != migrated_id
    assert await get_scheduled_task(client, ROOM_ID, LEGACY_TASK_ID, paths) is None


@pytest.mark.asyncio
@pytest.mark.parametrize("use_old_handle", [True, False])
async def test_cancelled_migration_cannot_reanimate_from_a_pending_source_after_slot_reuse(
    sole_owner: _SoleOwner,
    use_old_handle: bool,
) -> None:
    """Cancellation uses either handle, but neither reaches the next occupant, even with cleanup still blocked."""
    room, bot, client, runtime = sole_owner
    config, paths = runtime.config_provider(), runtime.runtime_paths
    room.events["m.room.power_levels", ""]["content"]["events"] = {SCHEDULED_TASK_EVENT_TYPE: 101}
    workflow = make_workflow(due=False)
    room._put(SCHEDULED_TASK_EVENT_TYPE, LEGACY_TASK_ID, {"workflow": workflow.model_dump_json()}, client.user_id)
    assert await restore_schedules(runtime, bot, ROOM_ID) == 1
    [slot_id] = runtime._runners
    handle = LEGACY_TASK_ID if use_old_handle else slot_id
    assert await cancel_scheduled_task(client, ROOM_ID, handle, paths, runtime) == f"✅ Cancelled task `{handle}`"
    assert not runtime._runners
    assert room.task(slot_id)["content"]["status"] == "cancelled"
    assert await restore_schedules(runtime, bot, ROOM_ID) == 0  # Source is still present, but the settlement wins.

    successor = new_slot_task_id(reuse=slot_id)
    await persist_scheduled_task_state(
        client,
        ScheduledTaskRecord(successor, ROOM_ID, "pending", None, workflow, owner_id=client.user_id),
        config=config,
    )
    room.events["m.room.power_levels", ""]["content"]["events"] = {}
    writes = client.room_put_state.await_count
    assert await restore_schedules(runtime, bot, ROOM_ID) == 1
    assert list(runtime._runners) == [successor]
    with pytest.raises(ScheduledTaskNotFoundError):
        await cancel_scheduled_task(client, ROOM_ID, handle, paths, runtime)
    assert client.room_put_state.await_count == writes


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
    payload = {"workflow": make_workflow(due=False).model_dump_json(), "status": "pending"}
    if damage == "blank owner":
        payload["owner"] = " \t "
    room._put(*_SOURCE, payload, client.user_id)
    snapshot = nio.RoomGetStateResponse(list(room.events.values()), ROOM_ID)
    client.room_get_state.side_effect = None
    client.room_get_state.return_value = snapshot
    redaction = {"redacted_because": {"event_id": "$redact"}}
    if damage in {"changed", "foreign source"}:
        room._put(*_SOURCE, payload, client.user_id if damage == "changed" else "@other:localhost")
    elif damage == "redacted":
        room.events[_SOURCE] = {**room.events[_SOURCE], "unsigned": redaction}
    elif damage == "other room":
        room.events[_SOURCE] = {**room.events[_SOURCE], "room_id": "!different:localhost"}
    elif damage == "foreign slot":
        slot = _MIGRATED_SLOT
        content = slot_content(slot, {**payload, "legacy_id": LEGACY_TASK_ID}, owner=client.user_id)
        room._put(*schedule_address(slot), content, "@other:localhost")
    elif damage in {"unknown slot", "redacted during lookup"}:
        read = client.room_get_state_event.side_effect

        async def read_destination(**kwargs: Any) -> nio.Response:  # noqa: ANN401
            if kwargs["event_type"] == SCHEDULED_SLOT_EVENT_TYPE:
                if damage == "unknown slot":
                    return nio.RoomGetStateEventError("unavailable", "M_NOT_FOUND", http_status=503)
                room.events[_SOURCE] = {**room.events[_SOURCE], "unsigned": redaction}
            return await read(**kwargs)

        client.room_get_state_event.side_effect = read_destination

    assert await restore_schedules(runtime, bot, ROOM_ID) == 0
    client.room_put_state.assert_not_awaited()
    assert not runtime._runners


@pytest.mark.asyncio
@pytest.mark.parametrize("owner_and_steward", [0], indirect=True)
async def test_early_owner_restore_can_finish_through_a_stewards_later_join(
    owner_and_steward: _OwnerAndSteward,
) -> None:
    """An early, powerless owner need not wait on setup that starts or caches the steward's client later."""
    room, owner, steward, runtime = owner_and_steward
    owner.retains_joined_room.return_value = True
    owner.first_sync_complete = False
    steward.running = steward.first_sync_complete = False
    steward.client.rooms = {}

    assert await restore_schedules(runtime, owner, ROOM_ID) == 0
    [pending] = await get_scheduled_tasks_for_room(owner.client, ROOM_ID, runtime.runtime_paths)
    assert (pending.task_id, pending.status) == (LEGACY_TASK_ID, "pending")
    assert not runtime._runners
    owner.client.room_put_state.assert_not_awaited()
    steward.client.room_put_state.assert_not_awaited()
    steward.running = steward.first_sync_complete = True
    assert await restore_schedules(runtime, steward, ROOM_ID) == 1
    [slot_id] = runtime._runners
    assert runtime._runners[slot_id][0].owner == "general"
    assert room.task(slot_id)["sender"] == steward.agent_user.user_id


@pytest.mark.asyncio
@pytest.mark.parametrize("exclusion", ["untrusted", "invited", "fenced", "unrelated", "other-homeserver"])
@pytest.mark.parametrize("owner_and_steward", [0], indirect=True)
async def test_snapshot_does_not_lend_an_ineligible_writer(owner_and_steward: _OwnerAndSteward, exclusion: str) -> None:
    """Only an authenticated, joined, active local peer may write from a room snapshot."""
    room, owner, steward, runtime = owner_and_steward
    writer = steward.client
    writer.rooms.clear()
    if exclusion == "untrusted":
        key = managed_account_key(steward.agent_name)
        update_matrix_state(runtime.runtime_paths, lambda state: state.accounts.pop(key))
    elif exclusion == "fenced":
        await runtime.release({steward.agent_name})
    elif exclusion == "other-homeserver":
        writer.homeserver = "https://other.example"
    else:
        membership = "invite" if exclusion == "invited" else "leave"
        room._put("m.room.member", writer.user_id, {"membership": membership}, writer.user_id)

    assert await restore_schedules(runtime, owner, ROOM_ID) == 0
    writer.room_put_state.assert_not_awaited()
    owner.client.room_put_state.assert_not_awaited()
    assert schedule_address(_MIGRATED_SLOT) not in room.events
    assert room.events[_SOURCE]["content"]


@pytest.mark.asyncio
@pytest.mark.parametrize("owner_and_steward", [0], indirect=True)
@pytest.mark.parametrize("unreadable_authority", [False, True])
async def test_unresolved_cancellation_uses_the_migrated_slots_writer(
    owner_and_steward: _OwnerAndSteward,
    unreadable_authority: bool,
) -> None:
    """A valid old handle cancels by writing a settled slot, not by erasing its source."""
    room, owner, steward, runtime = owner_and_steward
    steward.client.rooms.clear()
    if unreadable_authority:
        owner.client.room_get_state.side_effect = None
        owner.client.room_get_state.return_value = nio.RoomGetStateError("unavailable", "M_UNAVAILABLE")
        with pytest.raises(ScheduledTaskStorageError, match="Unable to read schedule writer authority"):
            await cancel_scheduled_task(owner.client, ROOM_ID, LEGACY_TASK_ID, runtime.runtime_paths, runtime)
        assert schedule_address(_MIGRATED_SLOT) not in room.events
        assert room.events[_SOURCE]["content"]
        steward.client.room_put_state.assert_not_awaited()
        return
    await cancel_scheduled_task(owner.client, ROOM_ID, LEGACY_TASK_ID, runtime.runtime_paths, runtime)
    assert room.task(_MIGRATED_SLOT)["content"]["status"] == "cancelled"
    assert room.task(_MIGRATED_SLOT)["sender"] == steward.client.user_id
    assert room.events[_SOURCE]["content"]
    owner.client.room_put_state.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("owner_and_steward", [0], indirect=True)
async def test_removed_migrated_owner_can_be_settled_by_uncached_steward(owner_and_steward: _OwnerAndSteward) -> None:
    """The fresh snapshot also admits settlement when the migrated slot's owner was removed."""
    room, owner, steward, runtime = owner_and_steward
    steward.client.rooms.clear()
    payload = {**room.events[_SOURCE]["content"], "legacy_id": LEGACY_TASK_ID, "status": "pending"}
    content = slot_content(_MIGRATED_SLOT, payload, owner="@removed:localhost")
    room._put(*schedule_address(_MIGRATED_SLOT), content, steward.client.user_id)
    room._put(*_SOURCE, {}, steward.client.user_id)
    with patch.object(scheduling_executor, "send_scheduled_failure_notice", new_callable=AsyncMock) as notice:
        assert await restore_schedules(runtime, owner, ROOM_ID) == 0
    notice.assert_awaited_once()
    assert room.task(_MIGRATED_SLOT)["content"]["status"] == "failed"
    assert room.task(_MIGRATED_SLOT)["sender"] == steward.client.user_id
    owner.client.room_put_state.assert_not_awaited()


@pytest.mark.asyncio
async def test_migrated_schedule_uses_its_actual_senders_ready_generation(owner_and_steward: _OwnerAndSteward) -> None:
    """A steward can convert/admit, but cannot make the owner's first due delivery ready or rename its approval."""
    room, owner, steward, runtime = owner_and_steward
    config = runtime.config_provider()
    config.matrix_sync = MatrixSyncConfig(mode="sliding")
    owner.retains_joined_room.return_value = True
    owner.has_initial_room_state.return_value = False
    client = owner.client
    slot_id = _MIGRATED_SLOT
    workflow = make_workflow().model_copy(update={"pre_approved_call": True})
    room._put(SCHEDULED_TASK_EVENT_TYPE, LEGACY_TASK_ID, {"workflow": workflow.model_dump_json()}, client.user_id)
    waiting = asyncio.Event()
    owner.ensure_sliding_room_subscription.side_effect = lambda _room_id: waiting.set()
    with (
        patch.object(scheduling_runtime, "_arm_scheduled_call", new=AsyncMock(return_value="armed")) as arm,
        patch.object(scheduling_executor, "execute_scheduled_workflow", delivered_workflow()) as send,
        patch.object(scheduling_runtime, "_TASK_STATE_POLL_INTERVAL_SECONDS", 0.01),
    ):
        assert await restore_schedules(runtime, steward, ROOM_ID) == 1
        async with asyncio.timeout(2):
            await waiting.wait()
            arm.assert_not_awaited()
            send.assert_not_awaited()
            assert room.task(slot_id)["content"]["status"] == "pending"
            owner.has_initial_room_state.return_value = True
            await runtime._runners[slot_id][1]
        arm.assert_awaited_once_with(LEGACY_TASK_ID, workflow, config)
        send.assert_awaited_once()
        assert send.await_args.args[0] is client
        assert send.await_args.args[6] == LEGACY_TASK_ID
        assert room.task(slot_id)["content"]["status"] == "completed"
        steward.ensure_sliding_room_subscription.assert_not_awaited()


@pytest.mark.asyncio
async def test_early_legacy_handoff_waits_for_sender_encryption(owner_and_steward: _OwnerAndSteward) -> None:
    """A steward can upgrade before policy reconciles, but the plaintext owner cannot arm or send."""
    room, owner, steward, runtime = owner_and_steward
    config = runtime.config_provider()
    config.matrix_sync = MatrixSyncConfig(mode="sliding")
    config.rooms.update(plain=RoomConfig(encrypted=False), managed=RoomConfig(encrypted=True))

    def map_rooms(state: MatrixState) -> None:
        for key in config.rooms:
            state.add_room(key, ROOM_ID, f"#{key}:localhost", key)

    update_matrix_state(runtime.runtime_paths, map_rooms)
    owner.retains_joined_room.return_value = True
    workflow = make_workflow().model_copy(update={"pre_approved_call": True})
    room._put(*_SOURCE, {"workflow": workflow.model_dump_json()}, owner.client.user_id)
    probes, retry = asyncio.Queue[str](), asyncio.Queue[None]()

    async def refresh(room_id: str) -> None:
        probes.put_nowait(room_id)
        await retry.get()

    async def arm_call(*_args: object) -> str:
        probes.put_nowait("armed")
        return "armed"

    owner.ensure_sliding_room_subscription.side_effect = refresh
    with (
        patch.object(scheduling_runtime, "_arm_scheduled_call", side_effect=arm_call) as arm,
        patch.object(scheduling_executor, "execute_scheduled_workflow", delivered_workflow()) as send,
        patch.object(scheduling_runtime, "_TASK_STATE_POLL_INTERVAL_SECONDS", 0.01),
    ):
        async with asyncio.timeout(2):
            batch = runtime.queue_room_recovery(steward, {ROOM_ID})
            assert batch is not None
            await batch
            assert not room.events[_SOURCE]["content"]
            assert room.task(_MIGRATED_SLOT)["sender"] == steward.client.user_id
            assert await probes.get() == ROOM_ID  # The policy PUT has not landed yet.
            runner = runtime._runners[_MIGRATED_SLOT][1]
            room._put("m.room.encryption", "", {"algorithm": "m.megolm.v1.aes-sha2"}, steward.client.user_id)
            steward.client.rooms[ROOM_ID].encrypted = True
            retry.put_nowait(None)
            assert await probes.get() == ROOM_ID  # The actual sender has not synced the writer's change.
            arm.assert_not_awaited()
            send.assert_not_awaited()
            assert room.task(_MIGRATED_SLOT)["content"]["status"] == "pending"
            owner.client.rooms[ROOM_ID].encrypted = True
            owner.has_initial_room_state.return_value = False
            retry.put_nowait(None)
            assert await probes.get() == ROOM_ID  # Encryption alone does not establish the baseline.
            owner.has_initial_room_state.return_value = True
            retry.put_nowait(None)
            await runner
    arm.assert_awaited_once_with(LEGACY_TASK_ID, workflow, config)
    send.assert_awaited_once()
    assert send.await_args.args[0] is owner.client
    assert room.task(_MIGRATED_SLOT)["content"]["status"] == "completed"


@pytest.mark.asyncio
@pytest.mark.parametrize("policy", ["inherited", "plaintext-override", "unmanaged-id"])
async def test_classic_uncached_shortcut_respects_managed_policy(sole_owner: _SoleOwner, policy: str) -> None:
    """Classic's uncached delivery applies only when this room has no managed encryption requirement."""
    _room, bot, client, runtime = sole_owner
    config = runtime.config_provider()
    config.matrix_sync = MatrixSyncConfig(mode="classic")
    config.room_defaults.encrypted = True
    if policy == "unmanaged-id":
        config.agents[bot.agent_name].rooms = [ROOM_ID]
    else:
        config.rooms["managed"] = RoomConfig(encrypted=False if policy == "plaintext-override" else None)
    update_matrix_state(
        runtime.runtime_paths,
        lambda state: state.add_room("managed", ROOM_ID, "#managed:localhost", "Room"),
    )
    client.rooms.clear()
    runner = scheduling_runtime._TaskRunner(runtime, bot.agent_name, ROOM_ID, TASK_ID)

    assert await runner._delivery_room_ready(bot, client) is (policy != "inherited")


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

    async def has_initial_room_state(room_id: str) -> bool:
        assert room_id == ROOM_ID
        probe_started.set()
        await release.wait()
        return True

    read = scheduling_runtime._get_pending_task_record

    async def observe_read(*args: Any, **kwargs: Any) -> ScheduledTaskRecord | None:  # noqa: ANN401
        record = await read(*args, **kwargs)
        if release.is_set() and record is not None and record.workflow == edited:
            reread.set()
        return record

    edited = workflow.model_copy(
        update={"message": "Edited", "execute_at": None if recurring else due + timedelta(hours=1)},
    )
    bot.has_initial_room_state.side_effect = has_initial_room_state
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
    room._put(
        *_SOURCE,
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
    slot = _MIGRATED_SLOT
    with (
        patch.object(bot, "has_initial_room_state", new=AsyncMock(return_value=True)),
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
            assert room.events[_SOURCE]["content"] == {}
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
    workflow = make_workflow(due=False).model_copy(update={"message": "@helper water the plants"})
    content = {"workflow": workflow.model_dump_json()}
    room._put(*_SOURCE, content, ids["router"])

    assert await restore_schedules(bot.orchestrator.scheduled_tasks, steward, ROOM_ID) == 0
    assert schedule_address(_MIGRATED_SLOT) not in room.events
    assert room.events[_SOURCE]["content"] == content
    assert not await bot.retains_joined_room(ROOM_ID)
