"""Every bot hands the rooms it joins to the scheduled-task runtime, which restores the schedules it owns."""

from __future__ import annotations

import asyncio
import json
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
from tests.journal_membership_helpers import admit_room_membership, room_membership_admission
from tests.scheduled_task_room_fixtures import (
    bind_schedule_runtime,
    joined_member,
    make_schedule_bot,
    native_reminder,
    owned_schedule_source,
)
from tests.scheduled_task_room_fixtures import native_bot as native_bot  # noqa: PLC0414 - pytest fixture
from tests.scheduling_helpers import (
    NATIVE_SLOT_ID,
    scheduled_task_state_event,
    serve_room_schedule_state,
)

if TYPE_CHECKING:
    from pathlib import Path

    from mindroom.bot import AgentBot


def _bot_with_scheduled_task_runtime(
    agent_name: str,
    config: Config,
    joined_room_ids: tuple[str, ...],
) -> tuple[AgentBot, AsyncMock]:
    bot = make_schedule_bot(agent_name, config, joined_room_ids)
    restore_room = AsyncMock(return_value=2)
    bot.orchestrator.scheduled_tasks.restore_room = restore_room
    return bot, restore_room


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
    restore_room.assert_awaited_once_with(bot, "lobby")
    assert mock_welcome.await_count == int(agent_name == ROUTER_AGENT_NAME)


@pytest.mark.asyncio
async def test_router_restores_tasks_without_rejoining_existing_room(tmp_path: Path) -> None:
    """Restart setup runs even when the room is already joined."""
    config = bind_schedule_runtime(Config(models={"default": {"provider": "openai", "id": "test-model"}}), tmp_path)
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
    restore_room.assert_awaited_once_with(bot, "lobby")
    mock_welcome.assert_awaited_once_with("lobby")


@pytest.mark.asyncio
async def test_startup_recovers_native_reminder_only_in_confirmed_leftover(native_bot: AgentBot) -> None:
    """Cleanup may leave a stale joined journal row, or skip a leave without proving retention."""
    bot = native_bot
    client = bot.client
    assert client is not None
    kept, outgoing, unknown, excluded = (f"!{name}:localhost" for name in ("dm", "outgoing", "unknown", "excluded"))
    joined = (outgoing, unknown, excluded, kept)
    client.rooms = {room_id: nio.MatrixRoom(room_id, client.user_id) for room_id in joined}
    client.joined_rooms = AsyncMock(return_value=nio.JoinedRoomsResponse(list(joined)))
    client.list_direct_rooms = AsyncMock(return_value=nio.DirectRoomsErrorResponse("No m.direct", "M_NOT_FOUND"))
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
        legacy = scheduled_task_state_event("older", reminder["content"], room_id=room_id, sender=client.user_id)
        return nio.RoomGetStateResponse([joined_member(direct=room_id == kept), reminder, legacy], room_id)

    client.room_get_state = AsyncMock(side_effect=state)
    position = AsyncMock(return_value=RoomMembershipPosition("join", 1))
    with patch.object(type(bot.journal_principal()), "ingestion_membership_position", position):
        async with asyncio.timeout(2):
            await bot.ensure_rooms()
            release.set()
            assert await wait_for_background_tasks(timeout=1, owner=bot._runtime_view)

    leaves.assert_awaited_once_with(outgoing, "leave")
    assert client.joined_rooms.await_count == 2  # No third inventory scan for recovery.
    scans = [call.args[0] for call in client.room_get_state.await_args_list]
    assert sorted(scans) == sorted([outgoing, unknown, kept, kept])  # DM probe, then the detached scan.
    runners = bot.orchestrator.scheduled_tasks._runners
    assert list(runners) == [NATIVE_SLOT_ID]  # The native sweep did not broaden legacy admission.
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
    client.list_direct_rooms = AsyncMock(return_value=nio.DirectRoomsErrorResponse("No m.direct", "M_NOT_FOUND"))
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


def _serve_sliding_membership(session: DurableSync, room_id: str, pos: str, membership: str) -> None:
    user_id = session.client.user_id
    own_member = joined_member() | {
        "state_key": user_id,
        "sender": user_id,
        "event_id": f"${pos}",
        "content": {"membership": membership},
    }
    frame = json.dumps(
        {
            "pos": pos,
            "rooms": {room_id: {"initial": True, "membership": membership, "required_state": [own_member]}},
        },
    ).encode()

    async def request(_method: str, path: str, _body: str | None = None, **_kwargs: object) -> bytes:
        if f"pos={pos}" in path:
            await asyncio.Event().wait()
        return frame

    session._transport.request = request


async def _seed_reported_leave(bot: AgentBot, store: Path, room_id: str) -> RoomMembershipPosition:
    principal = bot.journal_principal()
    async with owned_schedule_source(bot, store) as previous, asyncio.timeout(5):
        user_id = previous.client.user_id

        _serve_sliding_membership(previous, room_id, "left", "leave")
        source = asyncio.create_task(previous.run())
        try:
            while True:
                await previous.wait_for_work()
                batch = await previous.next_batch()
                assert batch is not None
                await _consume_one_ingestion_batch(previous, principal, account_id=user_id)
                if batch.completes_sync:
                    break
        finally:
            source.cancel()
            await asyncio.gather(source, return_exceptions=True)
    left = await principal.ingestion_membership_position(room_id)
    assert left is not None
    assert left.membership == "leave"
    return left


@pytest.mark.asyncio
async def test_setup_between_sliding_capture_and_first_join_admission_recovers_reminder(
    native_bot: AgentBot,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A kept room that nio has observed still needs recovery when its journal admits the rejoin."""
    bot = native_bot
    bot._first_sync_done = False
    bot.config.matrix_sync = MatrixSyncConfig(mode="sliding")
    principal = bot.journal_principal()
    room_id, store = "!rejoined:localhost", tmp_path / "rejoin-source"
    left = await _seed_reported_leave(bot, store, room_id)

    captured, admit, completed = asyncio.Event(), asyncio.Event(), asyncio.Event()
    monkeypatch.setattr(bot, "_run_sync_response_side_effects", AsyncMock(side_effect=lambda **_: completed.set()))
    async with owned_schedule_source(bot, store) as session, asyncio.timeout(5):
        client = session.client
        user_id = client.user_id
        client.joined_rooms = AsyncMock(return_value=nio.JoinedRoomsResponse([room_id]))
        client.list_direct_rooms = AsyncMock(return_value=nio.DirectRoomsErrorResponse("No m.direct", "M_NOT_FOUND"))
        serve_room_schedule_state(
            client,
            room_id,
            [joined_member(direct=True), native_reminder(room_id, user_id)],
            sender=user_id,
        )

        next_batch = session.next_batch

        async def hold_join_admission() -> SyncBatch | None:
            batch = await next_batch()
            if batch is not None and any(record.membership is not None for record in batch.records):
                captured.set()
                await admit.wait()
            return batch

        _serve_sliding_membership(session, room_id, "rejoined", "join")
        monkeypatch.setattr(session, "next_batch", hold_join_admission)
        sync = asyncio.create_task(bot.sync_forever())
        try:
            await captured.wait()
            assert await session.wait_for_room_ready(room_id)
            assert await principal.ingestion_membership_position(room_id) == left
            await bot.ensure_rooms()
            assert await wait_for_background_tasks(timeout=1, owner=bot._runtime_view)
            runtime = bot.orchestrator.scheduled_tasks
            assert not runtime._runners
            assert not bot.first_sync_complete
            admit.set()
            await completed.wait()
            assert await wait_for_background_tasks(timeout=1, owner=bot._runtime_view)
            assert await principal.ingestion_membership_position(room_id) == RoomMembershipPosition(
                "join",
                left.membership_epoch,
            )
            assert runtime._runners[NATIVE_SLOT_ID][0].room_id == room_id
        finally:
            sync.cancel()
            await asyncio.gather(sync, return_exceptions=True)
            await bot.orchestrator.scheduled_tasks.stop()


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
