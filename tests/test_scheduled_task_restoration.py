"""Every bot hands the rooms it joins to the scheduled-task runtime, which restores the schedules it owns."""

from __future__ import annotations

import asyncio
import json
from contextlib import asynccontextmanager
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, Mock, create_autospec, patch
from uuid import uuid4

import nio
import pytest
import pytest_asyncio
from nio.durable import (
    DurableSync,
    DurableSyncConfig,
    RecordKind,
    SlidingSyncConfig,
    SyncBatch,
    SyncRecord,
    open_durable_sync,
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
from mindroom.matrix.users import AgentMatrixUser
from mindroom.scheduling import runtime as scheduling_runtime
from mindroom.scheduling.executor import ScheduledWorkflowOutcome
from mindroom.scheduling.tasks import ScheduledWorkflow
from tests.bot_helpers import make_test_agent_bot
from tests.durable_sync_helpers import skip_crypto_maintenance
from tests.identity_helpers import entity_ids
from tests.journal_membership_helpers import admit_room_membership, room_membership_admission
from tests.runtime_fixture_helpers import bind_runtime_paths, make_matrix_client_mock, runtime_paths_for
from tests.scheduling_helpers import (
    NATIVE_SLOT_ID,
    scheduled_task_state_event,
    serve_room_schedule_state,
)
from tests.support.config_reload import orchestrator_runtime_paths
from tests.support.turn_deps import install_runtime_journal_support

if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from pathlib import Path
    from typing import Any, Literal

    from mindroom.bot import AgentBot


def _bind_runtime(config: Config, tmp_path: Path) -> Config:
    return bind_runtime_paths(config, orchestrator_runtime_paths(tmp_path, config_path=tmp_path / "config.yaml"))


def _bot(agent_name: str, config: Config, joined_room_ids: tuple[str, ...], *, user_id: str | None = None) -> AgentBot:
    user = AgentMatrixUser(
        agent_name=agent_name,
        user_id=user_id or f"@{agent_name}:mindroom.com",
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
    return bot


def _bot_with_scheduled_task_runtime(
    agent_name: str,
    config: Config,
    joined_room_ids: tuple[str, ...],
) -> tuple[AgentBot, AsyncMock]:
    bot = _bot(agent_name, config, joined_room_ids)
    restore_room = AsyncMock(return_value=2)
    bot.orchestrator.scheduled_tasks.restore_room = restore_room
    return bot, restore_room


@pytest.mark.asyncio
@pytest.mark.parametrize("agent_name", [ROUTER_AGENT_NAME, "general"])
async def test_configured_join_restores_schedules_for_every_bot(tmp_path: Path, agent_name: str) -> None:
    """Every bot restores the schedules it owns; only the owner account welcomes."""
    config = _bind_runtime(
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
    config = _bind_runtime(Config(models={"default": {"provider": "openai", "id": "test-model"}}), tmp_path)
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


@pytest_asyncio.fixture
async def native_bot(tmp_path: Path) -> AsyncIterator[AgentBot]:
    """A running schedule owner with a real ephemeral runtime and fake Matrix transport."""
    config = _bind_runtime(Config(agents={"general": {"display_name": "General"}}), tmp_path)
    user_id = entity_ids(config, runtime_paths_for(config))["general"].full_id
    bot = _bot("general", config, (), user_id=user_id)
    bot.rooms = []
    bot.running = True
    bot._first_sync_done = True
    assert bot.client is not None
    runtime = bot.orchestrator
    try:
        yield bot
    finally:
        await runtime.scheduled_tasks.stop()
        await runtime._workflow_runtime.close_store()
        if runtime._open_journal is not None:
            await runtime._open_journal.close()


@asynccontextmanager
async def _owned_schedule_source(bot: AgentBot, store_path: Path) -> AsyncIterator[DurableSync]:
    principal = bot.journal_principal()
    consumer = await principal.load_or_create_ingestion_consumer(new_generation=uuid4())
    client = nio.AsyncClient("https://localhost", bot.agent_user.user_id, device_id="DEVICE")
    client.restore_login(bot.agent_user.user_id, "DEVICE", "token")
    session = open_durable_sync(
        client,
        consumer_id=consumer.generation,
        store_path=store_path,
        config=DurableSyncConfig(sliding=SlidingSyncConfig() if bot.config.matrix_sync.mode == "sliding" else None),
    )
    bot.client, bot._ingestion_session = client, session
    skip_crypto_maintenance(session)
    try:
        await principal.bind_ingestion_stream(generation=consumer.generation, stream_id=session.stream_id)
        yield session
    finally:
        await session.close()
        await client.close()


def _joined_member(*, direct: bool = False) -> dict[str, object]:
    return {
        "type": "m.room.member",
        "state_key": "@alice:localhost",
        "sender": "@alice:localhost",
        "event_id": "$alice_joined",
        "origin_server_ts": 1,
        "content": {"membership": "join", "is_direct": direct},
    }


def _native_reminder(room_id: str, owner: str, **workflow_updates: object) -> dict[str, Any]:
    workflow = ScheduledWorkflow(
        schedule_type="once",
        execute_at=datetime.now(UTC) + timedelta(hours=1),
        message="Water the plants",
        description="Plants",
        room_id=room_id,
        created_by="@alice:localhost",
    ).model_copy(update=workflow_updates)
    return scheduled_task_state_event(
        NATIVE_SLOT_ID,
        {
            "task_id": NATIVE_SLOT_ID,
            "owner": owner,
            "revision": "rev",
            "status": "pending",
            "workflow": workflow.model_dump_json(),
        },
        room_id=room_id,
        sender=owner,
    )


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
        reminder = _native_reminder(room_id, client.user_id)
        legacy = scheduled_task_state_event("older", reminder["content"], room_id=room_id, sender=client.user_id)
        return nio.RoomGetStateResponse([_joined_member(direct=room_id == kept), reminder, legacy], room_id)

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
            [_joined_member(direct=True), _native_reminder(room_id, client.user_id)],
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


def _serve_retained_rejoin(
    session: DurableSync,
    kept: str,
    excluded: str,
    requests: asyncio.Queue[set[str]],
    release: asyncio.Event,
) -> None:
    """Advertise an uncached DM in inventory but reveal its rejoin only through an explicit subscription."""
    client = session.client
    client.joined_rooms = AsyncMock(return_value=nio.JoinedRoomsResponse([kept, excluded]))
    client.list_direct_rooms = AsyncMock(return_value=nio.DirectRoomsErrorResponse("No m.direct", "M_NOT_FOUND"))
    serve_room_schedule_state(
        client,
        kept,
        [_joined_member(direct=True), _native_reminder(kept, client.user_id)],
        sender=client.user_id,
    )
    own_join = _joined_member() | {"state_key": client.user_id, "sender": client.user_id, "event_id": "$dm_rejoin"}

    first = True

    async def request(_method: str, path: str, body: str | None = None, **_kwargs: object) -> bytes:
        nonlocal first
        assert "/sync" in path
        if "pos=rejoin" in path:
            await asyncio.Event().wait()
        subscriptions = set(json.loads(body or "{}").get("room_subscriptions", {}))
        requests.put_nowait(subscriptions)
        if first:
            first = False
            return b'{"pos":"empty"}'
        await release.wait()
        assert kept in subscriptions
        return json.dumps(
            {"pos": "rejoin", "rooms": {kept: {"initial": True, "required_state": [own_join]}}},
        ).encode()

    session._transport.request = request


@pytest.mark.asyncio
async def test_retained_rejoin_outside_sliding_discovery_recovers_after_restart(
    native_bot: AgentBot,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A kept DM must still be subscribed after an unrelated frame and subscription refresh."""
    bot = native_bot
    bot._first_sync_done = False
    bot.config.matrix_sync = MatrixSyncConfig(mode="sliding")
    principal = bot.journal_principal()
    kept, other = "!uncached-dm:localhost", "!other:localhost"
    store = tmp_path / "retained-source"
    async with _owned_schedule_source(bot, store) as previous:
        previous._transport.request = AsyncMock(return_value=b"{}")
        assert await previous.change_membership(
            operation_id=uuid4(),
            room_id=kept,
            previous_membership="leave",
            previous_epoch=0,
            current_membership="leave",
        )
        assert await _consume_one_ingestion_batch(previous, principal, account_id=previous.client.user_id) is not None

    requests: asyncio.Queue[set[str]] = asyncio.Queue()
    frames: asyncio.Queue[None] = asyncio.Queue()
    release = asyncio.Event()
    effects = AsyncMock(side_effect=lambda **_kwargs: frames.put_nowait(None))
    monkeypatch.setattr(bot, "_run_sync_response_side_effects", effects)
    async with _owned_schedule_source(bot, store) as session:
        client = session.client
        assert await principal.ingestion_membership_position(kept) == RoomMembershipPosition("leave", 0)
        assert not client.rooms
        excluded = "!unconfirmed:localhost"
        bot._room_lifecycle.deps = replace(
            bot._room_lifecycle.deps,
            get_cleanup_exclusions=AsyncMock(return_value={excluded}),
        )
        _serve_retained_rejoin(session, kept, excluded, requests, release)
        runtime = bot.orchestrator.scheduled_tasks
        async with asyncio.timeout(5):
            await bot.ensure_rooms()
            assert await wait_for_background_tasks(timeout=1, owner=bot._runtime_view)
            assert not runtime._runners  # A stale leave cannot authorize restoration before sync.
            sync = asyncio.create_task(bot.sync_forever())
            try:
                assert await requests.get() == {kept}
                await frames.get()
                await bot.ensure_sliding_room_subscription(other)
                while other not in (subscriptions := await requests.get()):
                    assert kept in subscriptions
                assert subscriptions == {kept, other}
                release.set()
                await frames.get()
                assert await wait_for_background_tasks(timeout=1, owner=bot._runtime_view)
                assert runtime._runners[NATIVE_SLOT_ID][0].room_id == kept
            finally:
                sync.cancel()
                await asyncio.gather(sync, return_exceptions=True)
                await runtime.stop()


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
        return nio.RoomGetStateResponse([_native_reminder(room_id, client.user_id)], room_id)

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


@pytest.mark.asyncio
@pytest.mark.parametrize("scenario", ["plaintext", "uncached", "expires", "edit", "classic"])
async def test_due_native_reminder_waits_for_sender_state_before_arming_or_sending(
    native_bot: AgentBot,
    monkeypatch: pytest.MonkeyPatch,
    scenario: str,
) -> None:
    """A due slot stays pending until the sender can fire it, and never fires a superseded revision."""
    bot = native_bot
    client = bot.client
    assert client is not None
    room_id = "!reminders:localhost"
    sliding = scenario != "classic"
    bot.config.matrix_sync = MatrixSyncConfig(mode="sliding" if sliding else "classic")
    now = datetime(2026, 4, 20, 9, tzinfo=UTC)
    clock = Mock(wraps=datetime)
    clock.now.side_effect = lambda _tz: now
    monkeypatch.setattr(scheduling_runtime, "datetime", clock)
    monkeypatch.setattr(scheduling_runtime, "_TASK_STATE_POLL_INTERVAL_SECONDS", 0.001)
    subscribed, ready = asyncio.Event(), asyncio.Event()
    _serve_due_slot(bot, room_id, now, scenario, subscribed, ready)
    room = nio.MatrixRoom(room_id, client.user_id)
    if scenario in {"plaintext", "expires", "edit"}:
        client.rooms[room_id] = room
    runtime = bot.orchestrator.scheduled_tasks

    async def deliver(*_args: object, **_kwargs: object) -> ScheduledWorkflowOutcome:
        subscribed.set()  # On a regression, fail on the send, rather than timing out waiting for a subscription.
        if not sliding:
            assert room_id not in client.rooms
            client.rooms[room_id] = room  # Classic sync can observe the room after its already successful send.
        return ScheduledWorkflowOutcome(status="delivered")

    with (
        patch.object(scheduling_runtime, "_arm_scheduled_call", new=AsyncMock(return_value="armed")) as arm,
        patch("mindroom.scheduling.executor.execute_scheduled_workflow", new=AsyncMock(side_effect=deliver)) as send,
    ):
        async with asyncio.timeout(2):
            assert await runtime.restore_room(bot, room_id) == 1
            _, runner = runtime._runners[NATIVE_SLOT_ID]
            if scenario in {"plaintext", "uncached", "expires"}:
                await subscribed.wait()
                arm.assert_not_awaited()
                send.assert_not_awaited()
                if scenario == "expires":
                    now += timedelta(seconds=86_401)
                else:
                    client.rooms[room_id] = room
                    ready.set()
            await runner

    if scenario == "expires":
        arm.assert_not_awaited()
        send.assert_not_awaited()
    else:
        send.assert_awaited_once()
        assert send.await_args.args[1].message == ("Feed the cat" if scenario == "edit" else "Water the plants")
        assert arm.await_count == int(scenario != "edit")
    assert client.room_put_state.await_args.kwargs["content"]["status"] == (
        "failed" if scenario == "expires" else "completed"
    )


async def _rejoin_known_encrypted_room(
    session: DurableSync,
    room_id: str,
    subscribed: asyncio.Event,
    release: asyncio.Event,
) -> None:
    """Run nio's local rejoin against a server holding back the room's first frame."""
    client = session.client
    client.encrypted_rooms.add(room_id)  # nio remembers rooms whose encryption it has already seen.
    own_join = _joined_member() | {"state_key": client.user_id, "sender": client.user_id, "event_id": "$own_rejoin"}
    sliding = session.config.sliding is not None
    frame = json.dumps(
        {"pos": "initial", "rooms": {room_id: {"initial": True, "required_state": [own_join]}}}
        if sliding
        else {"next_batch": "initial", "rooms": {"join": {room_id: {"state": {"events": [own_join]}}}}},
    ).encode()

    async def request(_method: str, path: str, body: str | None = None, **_kwargs: object) -> bytes:
        if "/join/" in path:
            return b"{}"
        assert "/sync" in path
        if sliding:
            if room_id not in json.loads(body or "{}").get("room_subscriptions", {}):
                await release.wait()  # This long poll is cancelled when the room subscription is added.
                return b'{"pos":"unsubscribed"}'
            subscribed.set()
        await release.wait()
        return frame

    session._transport.request = request

    assert await session.change_membership(
        operation_id=uuid4(),
        room_id=room_id,
        previous_membership="leave",
        previous_epoch=0,
        current_membership="join",
    )
    joined = await session.next_batch()
    assert joined is not None
    await session.ack(joined)


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["sliding", "classic"])
async def test_due_native_reminder_waits_for_encrypted_rejoin_frame(
    native_bot: AgentBot,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mode: Literal["sliding", "classic"],
) -> None:
    """A known-encrypted join can already send, but a trigger sent before its first room frame becomes history."""
    bot = native_bot
    bot.config.matrix_sync = MatrixSyncConfig(mode=mode)
    async with _owned_schedule_source(bot, tmp_path / "encrypted-rejoin") as session:
        await _exercise_encrypted_rejoin(bot, session, monkeypatch)


async def _exercise_encrypted_rejoin(bot: AgentBot, session: DurableSync, monkeypatch: pytest.MonkeyPatch) -> None:
    client = session.client
    room_id = "!encrypted-rejoin:localhost"
    attempted, release = asyncio.Event(), asyncio.Event()
    probe = bot.has_initial_room_state

    async def observe_probe(room_id: str) -> bool:
        ready = await probe(room_id)
        if not ready and session.config.sliding is None:
            attempted.set()  # Classic has no subscription request marking the wait.
        return ready

    monkeypatch.setattr(bot, "has_initial_room_state", observe_probe)
    monkeypatch.setattr(scheduling_runtime, "_TASK_STATE_POLL_INTERVAL_SECONDS", 0.001)
    slot = _native_reminder(room_id, client.user_id, execute_at=datetime.now(UTC), pre_approved_call=True)
    serve_room_schedule_state(client, room_id, [slot, _joined_member()], sender=client.user_id)
    client.room_put_state = AsyncMock(return_value=nio.RoomPutStateResponse("$written", room_id))

    async def deliver(*_args: object, **_kwargs: object) -> ScheduledWorkflowOutcome:
        attempted.set()  # On red, report premature delivery without waiting for an absent subscription.
        return ScheduledWorkflowOutcome(status="delivered")

    runtime = bot.orchestrator.scheduled_tasks
    try:
        async with asyncio.timeout(4):
            await _rejoin_known_encrypted_room(session, room_id, attempted, release)
            assert client.rooms[room_id].encrypted
            assert await session.wait_for_room_ready(room_id)  # Not the receive baseline.
            source = asyncio.create_task(session.run())
            try:
                with (
                    patch.object(scheduling_runtime, "_arm_scheduled_call", new=AsyncMock(return_value="armed")) as arm,
                    patch(
                        "mindroom.scheduling.executor.execute_scheduled_workflow",
                        new=AsyncMock(side_effect=deliver),
                    ) as send,
                ):
                    assert await runtime.restore_room(bot, room_id) == 1
                    _, runner = runtime._runners[NATIVE_SLOT_ID]
                    await attempted.wait()
                    arm.assert_not_awaited()
                    send.assert_not_awaited()
                    release.set()
                    await runner
                send.assert_awaited_once()
                arm.assert_awaited_once()
                assert client.room_put_state.await_args.kwargs["content"]["status"] == "completed"
            finally:
                source.cancel()
                await asyncio.gather(source, return_exceptions=True)
    finally:
        await runtime.stop()


def _serve_due_slot(
    bot: AgentBot,
    room_id: str,
    execute_at: datetime,
    scenario: str,
    subscribed: asyncio.Event,
    ready: asyncio.Event,
) -> None:
    client = bot.client
    assert client is not None
    slot = _native_reminder(room_id, client.user_id, execute_at=execute_at, pre_approved_call=scenario != "edit")
    serve_room_schedule_state(client, room_id, [slot, _joined_member()], sender=client.user_id)
    client.room_put_state = AsyncMock(return_value=nio.RoomPutStateResponse("$written", room_id))
    session = create_autospec(DurableSync, instance=True)
    session.client = client
    bot._ingestion_session = session

    async def subscribe(subscriptions: dict[str, object]) -> None:
        assert room_id in subscriptions
        subscribed.set()

    async def wait_for_room(_room: str) -> bool:
        if scenario == "edit":
            # The first successful probe can observe an edit between reads.
            edited = _native_reminder(room_id, client.user_id, execute_at=execute_at, message="Feed the cat")
            slot["content"].update(edited["content"], revision="edited")
        else:
            await ready.wait()
        return True

    session.update_sliding_subscriptions.side_effect = subscribe
    session.wait_for_room_ready.side_effect = wait_for_room
