"""Scheduler wakeup, retry limits and clean cancellation at the durable boundary."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, Mock, call

import nio
import pytest
from aiohttp import ClientResponse

from mindroom.bot import AgentBot
from mindroom.config.main import Config
from mindroom.matrix.state import MatrixState
from mindroom.matrix.users import INTERNAL_USER_ACCOUNT_KEY
from mindroom.orchestration.rooms import RoomSetup
from mindroom.orchestrator import _MultiAgentOrchestrator, _send_reminder_message
from mindroom.reminders.models import DeliveryError
from mindroom.reminders.runtime import ReminderRuntimeService
from mindroom.reminders.store import RETENTION_MS
from tests.matrix_state_helpers import save_matrix_state
from tests.reminders.conftest import ALICE, BOT, ROOM, request_body

if TYPE_CHECKING:
    from mindroom.constants import RuntimePaths
    from mindroom.reminders.models import ReminderRecord
    from mindroom.reminders.store import ReminderStore
    from tests.reminders.conftest import Clock

pytestmark = pytest.mark.asyncio


@pytest.mark.parametrize("storage_available", [True, False], ids=["readable", "corrupt"])
async def test_room_setup_keeps_the_internal_user_out_of_unmanaged_reminder_dms(
    paths: RuntimePaths,
    store: ReminderStore,
    monkeypatch: pytest.MonkeyPatch,
    *,
    storage_available: bool,
) -> None:
    """Invite only to managed rooms or confirmed non-DMs when storage is readable."""
    config = Config(rooms={"project": {}}, mindroom_user={"username": "mindroom_user", "display_name": "MindRoomUser"})
    state = MatrixState.load(runtime_paths=paths)
    state.add_account(INTERNAL_USER_ACCOUNT_KEY, "mindroom_user", "internal-password")
    state.add_room("project", ROOM, "#project:localhost", "Project")
    save_matrix_state(state, paths)
    group, remembered_dm, marked_dm = "!group:localhost", "!remembered:localhost", "!marked:localhost"
    if storage_available:
        await store.remember_dm(BOT, ALICE, remembered_dm)
    else:
        store.path.parent.mkdir(parents=True, exist_ok=True)
        store.path.write_bytes(b"not a SQLite database")
    client = Mock(spec=nio.AsyncClient, user_id="@room_setup_owner:localhost", rooms={})
    unverified = "!unverified:localhost"
    client.joined_rooms.return_value = nio.JoinedRoomsResponse([ROOM, group, remembered_dm, marked_dm, unverified])
    client.joined_members.side_effect = lambda room: nio.JoinedMembersResponse([], room)
    client.room_invite.return_value = nio.RoomInviteResponse()
    direct_rooms = nio.DirectRoomsResponse({ALICE: [marked_dm]})
    direct_rooms.transport_response = Mock(spec=ClientResponse, status=200)
    client.list_direct_rooms.return_value = direct_rooms
    client.room_get_state.side_effect = lambda room: (
        nio.RoomGetStateError("Unavailable", "M_UNKNOWN", room_id=room)
        if room == unverified
        else nio.RoomGetStateResponse([], room)
    )
    orch = _MultiAgentOrchestrator(config=config, runtime_paths=paths)
    monkeypatch.setattr(orch._rooms, "owner_client", lambda: client)

    await orch._rooms._ensure_room_invitations({})

    expected_rooms = [ROOM, group] if storage_available else [ROOM]
    assert client.room_invite.await_args_list == [
        call(room, "@mindroom_user:localhost", reason=None) for room in expected_rooms
    ]


async def test_room_setup_skips_internal_user_invite_when_dm_check_is_inconclusive(
    paths: RuntimePaths,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An unmanaged room must be confirmed not to be a DM before inviting the internal user."""
    config = Config(mindroom_user={"username": "mindroom_user", "display_name": "MindRoomUser"})
    state = MatrixState.load(runtime_paths=paths)
    state.add_account(INTERNAL_USER_ACCOUNT_KEY, "mindroom_user", "internal-password")
    save_matrix_state(state, paths)
    client = Mock(spec=nio.AsyncClient)
    client.joined_rooms.return_value = nio.JoinedRoomsResponse([ROOM])
    client.joined_members.return_value = nio.JoinedMembersResponse([], ROOM)
    client.room_invite.return_value = nio.RoomInviteResponse()
    is_dm = AsyncMock(return_value=None)
    monkeypatch.setattr("mindroom.orchestration.rooms.is_dm_room", is_dm)
    setup = RoomSetup(paths, lambda: config, lambda: client, AsyncMock(), AsyncMock())

    await setup._ensure_room_invitations({})

    is_dm.assert_awaited_once_with(client, ROOM)
    client.room_invite.assert_not_awaited()


async def test_reading_reminder_dm_rooms_does_not_create_the_database(store: ReminderStore) -> None:
    """Room setup on a fresh installation can read its exclusions without initializing storage."""
    service = ReminderRuntimeService(store, dict, _send_reminder_message)
    assert await service.dm_room_ids() == set()
    assert not store.path.exists()


async def test_exponential_backoff_stops_after_twelve_attempts(store: ReminderStore, clock: Clock) -> None:
    """An unavailable sender is retried on the durable schedule, then leaves the active queue."""
    record = await store.create(ALICE, request_body(clock))
    service = ReminderRuntimeService(store, dict, _send_reminder_message)
    delays = (5_000, 10_000, 20_000, 40_000, 80_000, 160_000, *((300_000,) * 5), None)
    for attempt, delay in enumerate(delays, start=1):
        assert await service._deliver_due(clock())
        settled = await store.get(ALICE, record.reminder_id)
        assert settled.attempts == attempt
        assert settled.last_error_code == DeliveryError.NO_SENDER
        assert settled.lease_token is None
        if delay is None:
            assert settled.status == "failed"
            assert await store.next_due_ms() is None
        else:
            assert settled.status == "pending"
            assert await store.next_due_ms() == clock() + delay
            assert not await service._deliver_due(clock() + delay - 1)
            clock.now += delay


@pytest.mark.parametrize("phase", ["claim", "send"])
async def test_stop_releases_claim_without_burning_an_attempt(
    store: ReminderStore,
    clock: Clock,
    monkeypatch: pytest.MonkeyPatch,
    phase: str,
) -> None:
    """Stop during a disk claim or after pinning a send; both leave replayable work with unchanged attempts."""
    record = await store.create(ALICE, request_body(clock))
    service = ReminderRuntimeService(store, dict, _send_reminder_message)
    blocked = asyncio.Event()
    unblock = asyncio.Event()
    claim_due = store.claim_due

    async def block_claim(now_ms: int, owner: str) -> ReminderRecord | None:
        claim = await claim_due(now_ms, owner)
        blocked.set()
        await unblock.wait()
        return claim

    async def block_send(claim: ReminderRecord, _bots: object) -> None:
        assert claim.lease_token is not None
        assert await store.pin_delivery_attempt(claim.reminder_id, claim.lease_token, "!dm:localhost", BOT, "DEVICE")
        blocked.set()
        await asyncio.Future()

    if phase == "claim":
        monkeypatch.setattr(store, "claim_due", block_claim)
    else:
        monkeypatch.setattr(service._delivery, "send", block_send)
    await service.sync(Config())
    await asyncio.wait_for(blocked.wait(), timeout=5)
    stopping = asyncio.create_task(service.stop())
    await asyncio.sleep(0)  # Give stop() a turn to request cancellation while the claim result is still blocked.
    unblock.set()
    await stopping
    settled = await store.get(ALICE, record.reminder_id)
    assert settled.attempts == 0
    assert settled.lease_owner is None
    assert settled.lease_token is None
    assert settled.lease_expires_at_ms is None
    assert settled.last_error_code is None
    assert settled.delivery_room_id == ("!dm:localhost" if phase == "send" else None)
    assert settled.status == ("delivering" if phase == "send" else "pending")
    reclaimed = await claim_due(clock(), "new worker")
    assert reclaimed is not None
    assert reclaimed.attempts == 1


@pytest.mark.parametrize("api_enabled", [True, False])
async def test_overdue_reminder_delivers_while_startup_room_setup_is_blocked(
    paths: RuntimePaths,
    clock: Clock,
    monkeypatch: pytest.MonkeyPatch,
    *,
    api_enabled: bool,
) -> None:
    """Startup runs overdue work independently of room reconciliation and drains it before stopping bots."""
    orch = _MultiAgentOrchestrator(config=Config(), runtime_paths=paths, api_enabled=api_enabled)
    service = orch.reminders
    store = service._store
    store.clock = clock
    record = await store.create(ALICE, request_body(clock))
    clock.now += 1
    rooms_blocked, syncing, delivered = asyncio.Event(), asyncio.Event(), asyncio.Event()
    reminder_task: asyncio.Task[None] | None = None
    stopped_before_fleet_teardown = False
    mark_delivered = store.mark_delivered

    async def block_room_setup(_bots: list[AgentBot]) -> None:
        rooms_blocked.set()
        await asyncio.Future()

    async def sync_forever(_bot: AgentBot, **_kwargs: object) -> None:
        syncing.set()
        await asyncio.Future()

    async def mark(reminder_id: str, lease_token: str) -> bool:
        assert syncing.is_set()
        settled = await mark_delivered(reminder_id, lease_token)
        delivered.set()
        return settled

    async def quiesce() -> None:
        nonlocal stopped_before_fleet_teardown
        stopped_before_fleet_teardown = reminder_task is not None and reminder_task.done()

    bot = Mock(
        spec=AgentBot,
        agent_name="helper",
        running=True,
        first_sync_complete=True,
        client=None,
        deferred_stop_required=False,
        pending_response_owner_count=0,
    )
    bot.quiesce_matrix_ingestion.side_effect = quiesce
    orch.fleet.add("helper", bot)
    monkeypatch.setattr("mindroom.orchestrator.wait_for_matrix_homeserver", AsyncMock())
    monkeypatch.setattr("mindroom.orchestration.entity_fleet.sync_forever_with_restart", sync_forever)
    monkeypatch.setattr(orch._startup_maintenance, "setup_rooms_and_memberships", block_room_setup)
    monkeypatch.setattr(service._delivery, "send", AsyncMock(return_value=None))
    monkeypatch.setattr(store, "mark_delivered", mark)

    startup = asyncio.create_task(orch._start_runtime())
    try:
        await asyncio.wait_for(rooms_blocked.wait(), timeout=5)
        reminder_task = service._loop._task
        assert reminder_task is not None
        await asyncio.wait_for(delivered.wait(), timeout=5)
        assert (await store.get(ALICE, record.reminder_id)).status == "delivered"
    finally:
        await orch.stop()
        await asyncio.wait_for(startup, timeout=5)
    assert stopped_before_fleet_teardown


@pytest.mark.parametrize("api_enabled", [True, False])
async def test_orchestrator_starts_reloads_and_stops_the_same_service(
    paths: RuntimePaths,
    clock: Clock,
    monkeypatch: pytest.MonkeyPatch,
    api_enabled: bool,
) -> None:
    """The startup/reload hook runs one independent loop in either mode and shutdown joins it."""
    config = Config()
    orch = _MultiAgentOrchestrator(config=config, runtime_paths=paths, api_enabled=api_enabled)
    [service] = [candidate for candidate in orch._services if candidate.name == "reminders"]
    assert isinstance(service, ReminderRuntimeService)
    assert orch.reminders is service
    if api_enabled:
        assert orch.embedded_runtime().reminders is service
    orch._services = (service,)
    store = service._store
    store.clock = clock
    stale = await store.create(ALICE, request_body(clock))
    await store.cancel(ALICE, stale.reminder_id)
    clock.now += RETENTION_MS + 1
    done = asyncio.Event()
    mark_delivered = store.mark_delivered

    async def mark(reminder_id: str, lease_token: str) -> bool:
        settled = await mark_delivered(reminder_id, lease_token)
        done.set()
        return settled

    monkeypatch.setattr(store, "mark_delivered", mark)
    send = AsyncMock(return_value=None)
    monkeypatch.setattr(service._delivery, "send", send)
    monkeypatch.setattr(orch._tool_job_runtime, "sync", AsyncMock())
    try:
        await orch._sync_runtime_support_services(config)
        task = service._loop._task
        assert task is not None
        record = await store.create(ALICE, request_body(clock))
        await orch._sync_runtime_support_services(Config(), previous_config=config)
        assert service._loop._task is task
        await asyncio.wait_for(done.wait(), timeout=5)
        send.assert_awaited_once()
        records, _ = await store.list_paginated(ALICE)
        assert [item.reminder_id for item in records] == [record.reminder_id]
    finally:
        await orch.stop()
    assert task.done()
