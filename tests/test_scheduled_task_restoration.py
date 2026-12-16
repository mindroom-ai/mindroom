"""Every bot hands the rooms it joins to the scheduled-task runtime, which restores the schedules it owns."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from dataclasses import replace
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, create_autospec, patch

import nio
import pytest
from nio.durable import (
    DurableSync,
    RecordKind,
    SyncBatch,
    SyncRecord,
)
from nio.durable.model import OwnMembership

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
from mindroom.matrix.durable_ingestion import _consume_one_ingestion_batch
from mindroom.matrix_content_keys import SCHEDULED_SLOT_EVENT_TYPE, SCHEDULED_TASK_EVENT_TYPE
from mindroom.scheduling.slots import migrated_slot_id, schedule_address
from tests.journal_membership_helpers import admit_room_membership, room_membership_admission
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
    SharedScheduleRoom,
)

if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from pathlib import Path

    from mindroom.bot import AgentBot


@asynccontextmanager
async def _bot_with_scheduled_task_runtime(
    agent_name: str,
    config: Config,
    joined_room_ids: tuple[str, ...],
) -> AsyncIterator[tuple[AgentBot, AsyncMock]]:
    bot = make_schedule_bot(agent_name, config, joined_room_ids)
    restore_room = AsyncMock(return_value=2)
    bot.orchestrator.scheduled_tasks.restore_room = restore_room
    async with managed_schedule_bot(bot):
        yield bot, restore_room


@pytest.mark.asyncio
@pytest.mark.parametrize("agent_name", [ROUTER_AGENT_NAME, "general"])
async def test_configured_join_restores_schedules_for_every_bot(tmp_path: Path, agent_name: str) -> None:
    """Every bot restores the schedules it owns; only the owner account welcomes."""
    config = bind_schedule_runtime(
        Config(
            agents={"general": {"display_name": "GeneralAgent", "role": "General assistant", "rooms": ["lobby"]}},
            models={"default": {"provider": "openai", "id": "test-model"}},
        ),
        tmp_path,
    )
    async with _bot_with_scheduled_task_runtime(agent_name, config, ()) as (bot, restore_room):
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
        restore_room.assert_awaited_once_with(bot, "lobby", validated_join=True)
        assert mock_welcome.await_count == int(agent_name == ROUTER_AGENT_NAME)


@pytest.mark.asyncio
async def test_router_restores_tasks_without_rejoining_existing_room(tmp_path: Path) -> None:
    """Restart setup runs even when the room is already joined."""
    config = bind_schedule_runtime(Config(models={"default": {"provider": "openai", "id": "test-model"}}), tmp_path)
    async with _bot_with_scheduled_task_runtime(ROUTER_AGENT_NAME, config, ("lobby",)) as (bot, restore_room):
        joined_rooms = AsyncMock(return_value=["lobby", "!unlisted:localhost"])
        with (
            patch("mindroom.bot_room_lifecycle.get_joined_rooms", joined_rooms),
            patch("mindroom.matrix.client_room_admin.join_room", new_callable=AsyncMock) as mock_join,
            patch(
                "mindroom.bot_room_lifecycle.BotRoomLifecycle.send_welcome_message_if_empty",
                new_callable=AsyncMock,
            ) as mock_welcome,
        ):
            joined_at_setup, handled = await bot._room_lifecycle.join_configured_rooms()
            leftovers = await bot._room_lifecycle.leave_unconfigured_rooms(
                joined_at_setup=joined_at_setup,
                handled=handled,
            )

        assert leftovers == {"!unlisted:localhost"}
        joined_rooms.assert_awaited_once()
        mock_join.assert_not_awaited()
        restore_room.assert_awaited_once_with(bot, "lobby", validated_join=True)
        mock_welcome.assert_awaited_once_with("lobby")


def _serve_retained_legacy(client: nio.AsyncClient, room_id: str, *, refuse: bool = False) -> SharedScheduleRoom:
    """Share current state between the full restore read and the converter's exact reads and writes."""
    user_id = client.user_id
    room = SharedScheduleRoom({user_id: 100}, room_id=room_id)
    native = native_reminder(room_id, user_id)["content"]
    room._put(*schedule_address(NATIVE_SLOT_ID), native, user_id)
    room._put(SCHEDULED_TASK_EVENT_TYPE, "older", native | {"task_id": "older"}, user_id)
    wire = room.client(user_id)
    client._send = wire._send
    client.room_get_state_event = wire.room_get_state_event

    async def put(**kwargs: object) -> nio.Response:
        if refuse and kwargs["event_type"] == SCHEDULED_SLOT_EVENT_TYPE:
            return nio.RoomPutStateError("not permitted", "M_FORBIDDEN")
        return await wire.room_put_state(**kwargs)

    client.room_put_state = AsyncMock(side_effect=put)
    return room


@pytest.mark.asyncio
@pytest.mark.parametrize("canonical", [True, False])
async def test_listed_join_upgrades_only_after_canonical_validation(
    native_bot: AgentBot,
    monkeypatch: pytest.MonkeyPatch,
    canonical: bool,
) -> None:
    """Only the validated lifecycle callback may upgrade while the listed join still holds its lock."""
    bot = native_bot
    client = bot.client
    assert client is not None
    parent, child = "!parent:localhost", "!listed:localhost"
    client.rooms[parent] = nio.MatrixRoom(parent, client.user_id)
    client.rooms[parent].children.add(child)
    store = _serve_retained_legacy(client, child)
    del store.events[schedule_address(NATIVE_SLOT_ID)]
    client.room_get_state = store.client(client.user_id).room_get_state
    monkeypatch.setattr("mindroom.matrix.client_room_admin.join_room", AsyncMock(return_value=RoomJoinOutcome.JOINED))
    leave = AsyncMock(return_value=True)
    monkeypatch.setattr("mindroom.matrix.client_room_admin.leave_room", leave)
    read = client.room_get_state_event
    runtime = bot.orchestrator.scheduled_tasks
    converted = migrated_slot_id(child, "older")

    async def get_state_event(room_id: str, event_type: str, state_key: str = "") -> nio.Response:
        if event_type != "m.space.parent":
            return await read(room_id, event_type, state_key)
        assert (room_id, state_key) == (child, parent)
        assert not await bot.is_room_retained(child)
        principal = bot.journal_principal()
        await admit_room_membership(principal, child, "join")
        position = await principal.ingestion_membership_position(child)
        assert position is not None
        runtime.queue_room_recovery(bot, {child}, epoch=position.membership_epoch)
        assert await wait_for_background_tasks(timeout=1, owner=bot._runtime_view)
        assert not runtime._runners
        assert schedule_address(converted) not in store.events
        return nio.RoomGetStateEventResponse({"canonical": canonical, "via": ["localhost"]}, event_type, parent, child)

    client.room_get_state_event = AsyncMock(side_effect=get_state_event)
    await bot._room_lifecycle._join_listed_room(parent, child)
    if canonical:
        assert set(runtime._runners) == {converted}
        assert store.task("older")["content"] == {}
        leave.assert_not_awaited()
    else:
        assert not runtime._runners
        assert store.task("older")["content"]["status"] == "pending"
        leave.assert_awaited_once_with(client, child)


@pytest.mark.asyncio
@pytest.mark.parametrize("publication_refused", [False, True])
@pytest.mark.parametrize("first_inventory", ["complete", "unavailable", "newly_listed"])
async def test_startup_recovers_native_reminder_only_in_confirmed_leftover(
    native_bot: AgentBot,
    first_inventory: str,
    publication_refused: bool,
) -> None:
    """Cleanup may leave a stale joined journal row, or skip a leave without proving retention."""
    bot = native_bot
    client = bot.client
    assert client is not None
    # Each inventory case needs independent DM probes; the classifier caches by user and room ID.
    kept, outgoing, unknown, excluded = (
        f"!{name}-{first_inventory}-{publication_refused}:localhost"
        for name in ("dm", "outgoing", "unknown", "excluded")
    )
    joined = (outgoing, unknown, excluded, kept)
    store = _serve_retained_legacy(client, kept, refuse=publication_refused)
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
        current = list(store.events.values()) if room_id == kept else [native_reminder(room_id, client.user_id)]
        return nio.RoomGetStateResponse([joined_member(direct=room_id == kept), *current], room_id)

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
    converted = migrated_slot_id(kept, "older")
    assert set(runners) == {NATIVE_SLOT_ID, "older" if publication_refused else converted}
    assert {(runner.room_id, runner.owner) for runner, _ in runners.values()} == {(kept, "general")}
    if publication_refused:
        assert store.task("older")["content"]["status"] == "pending"
        assert schedule_address(converted) not in store.events
    else:
        assert store.task("older")["content"] == {}
        assert store.task(converted)["content"]["legacy_id"] == "older"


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
    store = _serve_retained_legacy(client, kept)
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
            [joined_member(direct=True), *store.events.values()],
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
    converted = migrated_slot_id(kept, "older")
    assert set(runtime._runners) == {NATIVE_SLOT_ID, converted}
    assert {runner.room_id for runner, _ in runtime._runners.values()} == {kept}
    assert store.task("older")["content"] == {}
    assert store.task(converted)["content"]["legacy_id"] == "older"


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
