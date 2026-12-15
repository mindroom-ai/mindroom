"""Native reminders wait for their sending session to observe the room before arming or delivering."""

from __future__ import annotations

import asyncio
import json
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, Mock, create_autospec, patch
from uuid import uuid4

import nio
import pytest
from nio.durable import DurableSync

from mindroom.background_tasks import wait_for_background_tasks
from mindroom.config.matrix import MatrixSyncConfig
from mindroom.event_journal.models import RoomMembershipPosition
from mindroom.matrix.durable_ingestion import _consume_one_ingestion_batch, _validate_ingestion_batch
from mindroom.scheduling import executor as scheduling_executor
from mindroom.scheduling import runtime as scheduling_runtime
from mindroom.scheduling.executor import ScheduledWorkflowOutcome
from tests.scheduled_task_room_fixtures import (
    joined_member,
    native_reminder,
    owned_schedule_source,
)
from tests.scheduled_task_room_fixtures import native_bot as native_bot  # noqa: PLC0414 - pytest fixture
from tests.scheduling_helpers import (
    NATIVE_SLOT_ID,
    serve_room_schedule_state,
)

if TYPE_CHECKING:
    from pathlib import Path
    from typing import Any, Literal

    from mindroom.bot import AgentBot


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
        [joined_member(direct=True), native_reminder(kept, client.user_id)],
        sender=client.user_id,
    )
    own_join = joined_member() | {"state_key": client.user_id, "sender": client.user_id, "event_id": "$dm_rejoin"}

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


async def _leave_before_restart(bot: AgentBot, store: Path, room_id: str, *, replay_leave: bool) -> None:
    async with owned_schedule_source(bot, store) as previous:
        previous._transport.request = AsyncMock(return_value=b"{}")
        assert await previous.change_membership(
            operation_id=uuid4(),
            room_id=room_id,
            previous_membership="leave",
            previous_epoch=0,
            current_membership="leave",
        )
        leave = await previous.next_batch()
        assert leave is not None
        await bot.journal_principal().admit_ingestion_batch(
            _validate_ingestion_batch(leave, account_id=previous.client.user_id),
        )
        if not replay_leave:
            await previous.ack(leave)


@pytest.mark.asyncio
@pytest.mark.parametrize("replay_leave", [False, True], ids=["acked-leave", "replayed-leave"])
async def test_retained_rejoin_outside_sliding_discovery_recovers_after_restart(
    native_bot: AgentBot,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    replay_leave: bool,
) -> None:
    """A kept DM must still be subscribed after replay and an unrelated frame."""
    bot = native_bot
    bot._first_sync_done = False
    bot.config.matrix_sync = MatrixSyncConfig(mode="sliding")
    principal = bot.journal_principal()
    kept, other = "!uncached-dm:localhost", "!other:localhost"
    store = tmp_path / "retained-source"
    await _leave_before_restart(bot, store, kept, replay_leave=replay_leave)

    requests: asyncio.Queue[set[str]] = asyncio.Queue()
    frames: asyncio.Queue[None] = asyncio.Queue()
    release = asyncio.Event()
    effects = AsyncMock(side_effect=lambda **_kwargs: frames.put_nowait(None))
    monkeypatch.setattr(bot, "_run_sync_response_side_effects", effects)
    async with owned_schedule_source(bot, store) as session:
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
            if replay_leave:
                replay = await _consume_one_ingestion_batch(
                    session,
                    principal,
                    account_id=client.user_id,
                    after_admission=bot._after_ingestion_admission,
                )
                assert replay is not None
                assert not replay.receipt_new
                assert not bot.first_sync_complete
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


def _retained_room_frame(user_id: str, room_id: str, event_id: str, pos: str) -> bytes:
    own_join = joined_member() | {"state_key": user_id, "sender": user_id, "event_id": event_id}
    return json.dumps({"pos": pos, "rooms": {room_id: {"initial": True, "required_state": [own_join]}}}).encode()


async def _seed_retained_checkpoint(bot: AgentBot, store: Path, room_id: str) -> None:
    async with owned_schedule_source(bot, store) as previous:
        await previous._accept_response(_retained_room_frame(previous.client.user_id, room_id, "$old_join", "old"))
        while await _consume_one_ingestion_batch(previous, bot.journal_principal(), account_id=previous.client.user_id):
            pass
        assert await previous.wait_for_room_ready(room_id)


def _hold_retained_frame(
    session: DurableSync,
    room_id: str,
    new_join: str,
    release: asyncio.Event,
    attempted: asyncio.Event,
) -> AsyncMock:
    """Serve an unrelated frame before the room; echo the real trigger in the next live frame."""
    client = session.client
    client.joined_rooms = AsyncMock(return_value=nio.JoinedRoomsResponse([room_id]))
    client.list_direct_rooms = AsyncMock(return_value=nio.DirectRoomsErrorResponse("No m.direct", "M_NOT_FOUND"))
    slot = native_reminder(room_id, client.user_id, execute_at=datetime.now(UTC), pre_approved_call=True)
    serve_room_schedule_state(client, room_id, [slot, joined_member(direct=True)], sender=client.user_id)
    client.room_put_state = AsyncMock(return_value=nio.RoomPutStateResponse("$written", room_id))
    trigger: asyncio.Queue[dict[str, object]] = asyncio.Queue()

    async def send(
        room_id: str,
        message_type: str,
        content: dict[str, object],
        **_kwargs: object,
    ) -> nio.RoomSendResponse:
        event_id = "$native_trigger"
        trigger.put_nowait(
            {
                "event_id": event_id,
                "type": message_type,
                "sender": client.user_id,
                "origin_server_ts": 42,
                "content": content,
            },
        )
        attempted.set()
        return nio.RoomSendResponse(event_id, room_id)

    async def request(_method: str, path: str, body: str | None = None, **_kwargs: object) -> bytes:
        if "pos=live" in path:
            await asyncio.Event().wait()
        if "pos=retained" in path:
            return json.dumps(
                {"pos": "live", "rooms": {room_id: {"num_live": 1, "timeline": [await trigger.get()]}}},
            ).encode()
        if "pos=other" in path:
            await release.wait()
            assert room_id in json.loads(body or "{}")["room_subscriptions"]
            return _retained_room_frame(client.user_id, room_id, new_join, "retained")
        return _retained_room_frame(client.user_id, "!unrelated:localhost", "$unrelated", "other")

    session._transport.request = request
    client.room_send = AsyncMock(side_effect=send)
    return client.room_send


@pytest.mark.asyncio
@pytest.mark.parametrize("own_join", ["$new_join", "$old_join"])
async def test_cached_retained_room_waits_for_a_current_sliding_frame(
    native_bot: AgentBot,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    own_join: str,
) -> None:
    """An unrelated frame cannot make an old room baseline safe for a due native slot."""
    bot = native_bot
    bot._first_sync_done = False
    bot.config.matrix_sync = MatrixSyncConfig(mode="sliding")
    room_id = "!retained:localhost"
    store = tmp_path / "cached-room-source"
    await _seed_retained_checkpoint(bot, store, room_id)
    attempted, release, live = asyncio.Event(), asyncio.Event(), asyncio.Event()
    principal = bot.journal_principal()

    async def after_sync(**_kwargs: object) -> None:
        if await principal.is_pending("$native_trigger"):
            live.set()

    probe = bot.has_initial_room_state

    async def observe_probe(room_id: str) -> bool:
        ready = await probe(room_id)
        if not ready:
            attempted.set()
        return ready

    monkeypatch.setattr(bot, "has_initial_room_state", observe_probe)
    monkeypatch.setattr(bot, "_run_sync_response_side_effects", after_sync)
    monkeypatch.setattr(scheduling_runtime, "_TASK_STATE_POLL_INTERVAL_SECONDS", 0.001)
    async with owned_schedule_source(bot, store) as session, asyncio.timeout(6):
        client = session.client
        assert room_id in client.rooms
        assert await session.wait_for_room_ready(room_id)
        send = _hold_retained_frame(session, room_id, own_join, release, attempted)
        arm = AsyncMock(return_value="armed")
        monkeypatch.setattr(scheduling_runtime, "_arm_scheduled_call", arm)
        await bot.ensure_rooms()
        runtime = bot.orchestrator.scheduled_tasks
        assert await wait_for_background_tasks(timeout=1, owner=bot._runtime_view)
        _, runner = runtime._runners[NATIVE_SLOT_ID]
        sync = asyncio.create_task(bot.sync_forever())
        try:
            await attempted.wait()
            assert bot.first_sync_complete
            arm.assert_not_awaited()
            send.assert_not_awaited()
            release.set()
            await runner
            await live.wait()
            assert client.room_put_state.await_args.kwargs["content"]["status"] == "completed"
        finally:
            sync.cancel()
            await asyncio.gather(sync, return_exceptions=True)
            await runtime.stop()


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


@pytest.fixture
def due_clock(monkeypatch: pytest.MonkeyPatch) -> Mock:
    """Freeze the scheduler's wall clock independently of its real async polls."""
    clock = Mock(wraps=datetime)
    clock.now.return_value = datetime(2026, 4, 20, 9, tzinfo=UTC)
    monkeypatch.setattr(scheduling_runtime, "datetime", clock)
    monkeypatch.setattr(scheduling_runtime, "_TASK_STATE_POLL_INTERVAL_SECONDS", 0.001)
    return clock


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("scenario", "probes", "attempts", "status"),
    [
        ("ready_before_slow_read", 1, 1, "completed"),
        ("first_probe_returns_late", 1, 0, "failed"),
        ("still_waiting", 2, 0, "failed"),
        ("waited_before_slow_read", 2, 0, "failed"),
        ("already_overdue_at_entry", 1, 1, "completed"),
        ("retry_alone", 2, 2, "completed"),
        ("retry_through_native_scan", 2, 2, "completed"),
    ],
)
async def test_native_one_shot_age_limit(  # noqa: PLR0915 - one shared temporal oracle for the readiness and retry cases
    native_bot: AgentBot,
    monkeypatch: pytest.MonkeyPatch,
    due_clock: Mock,
    scenario: str,
    probes: int,
    attempts: int,
    status: str,
) -> None:
    """The cutoff depends on when readiness succeeds, and a retry is not a cold restore."""
    bot = native_bot
    client = bot.client
    assert client is not None
    room_id = "!age-limit:localhost"
    client.rooms[room_id] = nio.MatrixRoom(room_id, client.user_id)
    clock = due_clock
    now = clock.now.return_value
    late = now + timedelta(hours=2)
    slot = _serve_native_slot(client, room_id, now - timedelta(hours=23))
    read = client.room_get_state_event
    retry = scenario.startswith("retry_")
    waiting, release = asyncio.Event(), asyncio.Event()

    async def room_ready(_room_id: str) -> bool:
        if probe.await_count == 1 and scenario in {"still_waiting", "waited_before_slow_read"}:
            return False
        if retry and probe.await_count == 2:
            waiting.set()
            await release.wait()
        if scenario in {"first_probe_returns_late", "still_waiting"}:
            clock.now.return_value = late
        return scenario != "still_waiting"

    async def read_event(room_id: str, event_type: str, state_key: str = "") -> object:
        result = await read(room_id=room_id, event_type=event_type, state_key=state_key)
        if event_type == slot["type"] and scenario.endswith("before_slow_read") and probe.await_count == probes:
            clock.now.return_value = late
        return result

    probe = AsyncMock(side_effect=room_ready)
    client.room_get_state_event = AsyncMock(side_effect=read_event)
    arm, send = AsyncMock(return_value="armed"), AsyncMock(return_value=ScheduledWorkflowOutcome(status="delivered"))
    send.side_effect = [ScheduledWorkflowOutcome(status="retry"), send.return_value] if retry else None
    monkeypatch.setattr(bot, "has_initial_room_state", probe)
    monkeypatch.setattr(scheduling_runtime, "_arm_scheduled_call", arm)
    monkeypatch.setattr(scheduling_executor, "execute_scheduled_workflow", send)
    runtime = bot.orchestrator.scheduled_tasks
    async with asyncio.timeout(3):
        assert await runtime.restore_room(bot, room_id) == 1
        runner = runtime._runners[NATIVE_SLOT_ID][1]
        if scenario == "already_overdue_at_entry":
            clock.now.return_value = late
        if retry:
            await waiting.wait()
            assert arm.await_count == send.await_count == 1  # The first executor call actually happened.
            clock.now.return_value = late
            if scenario == "retry_through_native_scan":
                runtime.queue_room_recovery(bot, {room_id})
                assert await wait_for_background_tasks(timeout=1, owner=bot._runtime_view)
                assert runtime._runners[NATIVE_SLOT_ID][1] is runner
            release.set()
        await runner

    assert clock.now.return_value == late
    assert probe.await_count == probes  # No additional readiness/replan cycle.
    assert client.room_get_state.await_count == (2 if scenario == "retry_through_native_scan" else 1)
    client.room_put_state.assert_awaited_once()
    assert (slot["content"]["status"], arm.await_count, send.await_count) == (status, attempts, attempts)
    assert [(call.args[0], call.args[6]) for call in send.await_args_list] == [(client, NATIVE_SLOT_ID)] * attempts


async def _rejoin_known_encrypted_room(
    session: DurableSync,
    room_id: str,
    subscribed: asyncio.Event,
    release: asyncio.Event,
) -> None:
    """Run nio's local rejoin against a server holding back the room's first frame."""
    client = session.client
    client.encrypted_rooms.add(room_id)  # nio remembers rooms whose encryption it has already seen.
    own_join = joined_member() | {"state_key": client.user_id, "sender": client.user_id, "event_id": "$own_rejoin"}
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
    async with owned_schedule_source(bot, tmp_path / "encrypted-rejoin") as session:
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
    slot = native_reminder(room_id, client.user_id, execute_at=datetime.now(UTC), pre_approved_call=True)
    serve_room_schedule_state(client, room_id, [slot, joined_member()], sender=client.user_id)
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


def _serve_native_slot(
    client: nio.AsyncClient,
    room_id: str,
    execute_at: datetime,
    *,
    pre_approved_call: bool = True,
) -> dict[str, Any]:
    slot = native_reminder(room_id, client.user_id, execute_at=execute_at, pre_approved_call=pre_approved_call)
    serve_room_schedule_state(client, room_id, [slot, joined_member()], sender=client.user_id)

    async def write(*, content: dict[str, object], **_kwargs: object) -> nio.RoomPutStateResponse:
        slot["content"].update(content)
        return nio.RoomPutStateResponse("$written", room_id)

    client.room_put_state = AsyncMock(side_effect=write)
    return slot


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
    slot = _serve_native_slot(client, room_id, execute_at, pre_approved_call=scenario != "edit")
    session = create_autospec(DurableSync, instance=True)
    session.client = client
    bot._ingestion_session = session

    async def subscribe(subscriptions: dict[str, object]) -> None:
        assert room_id in subscriptions
        subscribed.set()

    async def wait_for_room(_room: str) -> bool:
        if scenario == "edit":
            # The first successful probe can observe an edit between reads.
            edited = native_reminder(room_id, client.user_id, execute_at=execute_at, message="Feed the cat")
            slot["content"].update(edited["content"], revision="edited")
        else:
            await ready.wait()
        return True

    session.update_sliding_subscriptions.side_effect = subscribe
    session.wait_for_room_ready.side_effect = wait_for_room
