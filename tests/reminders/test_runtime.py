"""Scheduler wakeup, retry limits and clean cancellation at the durable boundary."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, Mock

import nio
import pytest

from mindroom.config.main import Config
from mindroom.matrix.state import MatrixState
from mindroom.matrix.users import INTERNAL_USER_ACCOUNT_KEY
from mindroom.orchestration.rooms import RoomSetup
from mindroom.orchestrator import _MultiAgentOrchestrator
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


async def test_room_setup_keeps_the_internal_user_out_of_unmanaged_reminder_dms(paths: RuntimePaths) -> None:
    """Startup and reload may invite the internal user to managed rooms, never a private reminder DM."""
    config = Config(rooms={"project": {}}, mindroom_user={"username": "mindroom_user", "display_name": "MindRoomUser"})
    state = MatrixState.load(runtime_paths=paths)
    state.add_account(INTERNAL_USER_ACCOUNT_KEY, "mindroom_user", "internal-password")
    state.add_room("project", ROOM, "#project:localhost", "Project")
    save_matrix_state(state, paths)
    dm, router = "!reminder:localhost", "@mindroom_router:localhost"
    client = Mock(spec=nio.AsyncClient)
    client.joined_rooms.return_value = nio.JoinedRoomsResponse([ROOM, dm])
    client.joined_members.side_effect = [
        nio.JoinedMembersResponse([nio.RoomMember(router, "Router", "")], ROOM),
        nio.JoinedMembersResponse([nio.RoomMember(router, "Router", ""), nio.RoomMember(ALICE, "Alice", "")], dm),
    ]
    client.room_invite.return_value = nio.RoomInviteResponse()
    rooms = RoomSetup(paths, lambda: config, lambda: client, AsyncMock(), AsyncMock())

    await rooms._ensure_room_invitations({})

    client.room_invite.assert_awaited_once_with(ROOM, "@mindroom_user:localhost")


async def test_exponential_backoff_stops_after_twelve_attempts(store: ReminderStore, clock: Clock) -> None:
    """An unavailable sender is retried on the durable schedule, then leaves the active queue."""
    record = await store.create(ALICE, request_body(clock))
    service = ReminderRuntimeService(store, dict)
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
    service = ReminderRuntimeService(store, dict)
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
