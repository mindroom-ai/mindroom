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
from nio.durable import DurableSync, SyncBatch
from structlog.testing import capture_logs

from mindroom.background_tasks import wait_for_background_tasks
from mindroom.bot import AgentBot
from mindroom.config.matrix import MatrixSyncConfig
from mindroom.event_journal.models import AdmissionFacts, IngestionRecordAdmission, RoomMembershipPosition
from mindroom.matrix.durable_ingestion import _consume_one_ingestion_batch, _validate_ingestion_batch
from mindroom.matrix_filtered_state import read_filtered_room_state
from mindroom.scheduling import executor as scheduling_executor
from mindroom.scheduling import runtime as scheduling_runtime
from mindroom.scheduling.executor import ScheduledWorkflowOutcome
from tests.scheduled_task_room_fixtures import (
    joined_member,
    native_reminder,
    owned_schedule_source,
    running_schedule_sync,
)
from tests.scheduled_task_room_fixtures import native_bot as native_bot  # noqa: PLC0414 - pytest fixture
from tests.scheduling_helpers import (
    NATIVE_SLOT_ID,
    restore_schedules,
    serve_room_schedule_state,
)

if TYPE_CHECKING:
    from pathlib import Path
    from typing import Any, Literal

    from mindroom.scheduling.tasks import ScheduledWorkflow


def _serve_retained_rejoin(
    session: DurableSync,
    kept: str,
    other_joined: list[str],
    requests: asyncio.Queue[set[str]],
    release: asyncio.Event,
    *,
    capture_first: bool,
    empty_first: bool = True,
) -> None:
    """Serve an off-list rejoin or discover it while setup is still pending."""
    client = session.client
    client.joined_rooms = AsyncMock(return_value=nio.JoinedRoomsResponse([kept, *other_joined]))
    client.list_direct_rooms = AsyncMock(return_value=nio.DirectRoomsErrorResponse("No m.direct", "M_NOT_FOUND"))
    serve_room_schedule_state(
        client,
        kept,
        [joined_member(direct=True), native_reminder(kept, client.user_id)],
        sender=client.user_id,
    )
    first = empty_first and not capture_first

    async def request(_method: str, path: str, body: str | None = None, **_kwargs: object) -> bytes:
        nonlocal first
        assert "/sync" in path
        if "pos=rejoin" in path:
            await asyncio.Event().wait()
        payload = json.loads(body or "{}")
        subscriptions = set(payload.get("room_subscriptions", {}))
        requests.put_nowait(subscriptions)
        if first:
            first = False
            return b'{"pos":"empty"}'
        await release.wait()
        if capture_first:
            assert not subscriptions
            assert ["m.room.member", "$ME"] in payload["lists"]["mindroom"]["required_state"]
        else:
            assert kept in subscriptions
        return _retained_room_frame(client.user_id, kept, "$dm_rejoin", "rejoin")

    session._transport.request = request


async def _leave_before_restart(
    bot: AgentBot,
    store: Path,
    room_id: str,
    case: str,
    idle: list[str],
    *,
    previously_joined: tuple[str, ...] = (),
) -> RoomMembershipPosition:
    principal = bot.journal_principal()
    async with owned_schedule_source(bot, store) as previous:
        seed_rooms = (*previously_joined, *idle[: len(idle) // 2])
        if seed_rooms:
            known = {
                room: json.loads(_retained_room_frame(previous.client.user_id, room, f"$join-{idx}", "seed"))["rooms"][
                    room
                ]
                for idx, room in enumerate(seed_rooms)
            }
            await _seed_sliding_frame(bot, previous, json.dumps({"pos": "seed", "rooms": known}).encode())
        if case == "capture-first":
            await _seed_sliding_frame(
                bot,
                previous,
                _retained_room_frame(previous.client.user_id, room_id, "$reported_leave", "left", membership="leave"),
            )
        else:
            previous._transport.request = AsyncMock(return_value=b"{}")
            assert await previous.change_membership(
                operation_id=uuid4(),
                room_id=room_id,
                previous_membership="join" if room_id in previously_joined else "leave",
                previous_epoch=0,
                current_membership="leave",
            )
            leave = await previous.next_batch()
            assert leave is not None
            await principal.admit_ingestion_batch(_validate_ingestion_batch(leave, account_id=previous.client.user_id))
            if case == "acked-leave":
                await previous.ack(leave)
    left = await principal.ingestion_membership_position(room_id)
    assert left is not None
    assert left.membership == "leave"
    return left


def _serve_idle_inventory(session: DurableSync, rooms: list[str]) -> None:
    if not rooms:
        return
    client = session.client
    for room_id in rooms:
        client.rooms.setdefault(room_id, nio.MatrixRoom(room_id, client.user_id))
        session._metadata.setdefault(room_id, {"membership": "join", "baseline": True})
    read_kept = client.room_get_state

    async def read_state(room_id: str) -> nio.RoomGetStateResponse | nio.RoomGetStateError:
        if room_id in rooms:
            return nio.RoomGetStateResponse.from_dict([joined_member(direct=True)], room_id=room_id)
        return await read_kept(room_id)

    client.room_get_state = AsyncMock(side_effect=read_state)


@pytest.mark.asyncio
@pytest.mark.parametrize("case", ["acked-leave", "replayed-leave", "capture-first"])
async def test_retained_rejoin_outside_sliding_discovery_recovers_after_restart(  # noqa: PLR0915 - one rejoin fixture
    native_bot: AgentBot,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    case: str,
) -> None:
    """Keep positive cleanup inventory through replay, unrelated frames and capture before admission."""
    bot = native_bot
    bot._first_sync_done = False
    bot.config.matrix_sync = MatrixSyncConfig(mode="sliding")
    principal = bot.journal_principal()
    kept, other = "!uncached-dm:localhost", "!other:localhost"
    idle = [f"!idle-{index}:localhost" for index in range(60)] if case == "acked-leave" else []
    left = await _leave_before_restart(bot, tmp_path / "retained-source", kept, case, idle)
    captured, admit, release = (asyncio.Event() for _ in range(3))
    requests: asyncio.Queue[set[str]] = asyncio.Queue()
    frames: asyncio.Queue[None] = asyncio.Queue()
    monkeypatch.setattr(
        bot,
        "_run_sync_response_side_effects",
        AsyncMock(side_effect=lambda **_: frames.put_nowait(None)),
    )
    runtime = bot.orchestrator.scheduled_tasks
    capture_first = case == "capture-first"
    async with owned_schedule_source(bot, tmp_path / "retained-source") as session, asyncio.timeout(6):
        client = session.client
        assert set(client.rooms) <= set(idle)
        assert await principal.ingestion_membership_position(kept) == left
        excluded = "!unconfirmed:localhost"
        bot._room_lifecycle.deps = replace(
            bot._room_lifecycle.deps,
            get_cleanup_exclusions=AsyncMock(return_value={excluded}),
        )
        _serve_retained_rejoin(session, kept, [excluded, *idle], requests, release, capture_first=capture_first)
        _serve_idle_inventory(session, idle)
        next_batch = session.next_batch

        async def hold_join_admission() -> SyncBatch | None:
            batch = await next_batch()
            if batch is not None and any(record.membership is not None for record in batch.records):
                captured.set()
                await admit.wait()
            return batch

        async def setup() -> None:
            await bot.ensure_rooms()
            assert set(idle) <= bot._kept_rooms
            source = session._sliding
            assert source is not None
            assert set(idle).isdisjoint(source.config.room_subscriptions)
            assert await wait_for_background_tasks(timeout=1, owner=bot._runtime_view)
            assert set(idle).isdisjoint(source.config.room_subscriptions)
            assert not runtime._runners  # The stale leave cannot authorize the initial scan.
            assert not bot.first_sync_complete

        if capture_first:
            monkeypatch.setattr(session, "next_batch", hold_join_admission)
            release.set()
        else:
            await setup()
            if case == "replayed-leave":
                replay = await _consume_one_ingestion_batch(
                    session,
                    principal,
                    account_id=client.user_id,
                    after_admission=bot._after_ingestion_admission,
                )
                assert replay is not None
                assert not replay.receipt_new
                assert not bot.first_sync_complete

        async with running_schedule_sync(bot):
            if capture_first:
                await captured.wait()
                assert await session.wait_for_room_ready(kept)
                assert await principal.ingestion_membership_position(kept) == left
                await setup()
                admit.set()
            else:
                assert await requests.get() == {kept}
                await frames.get()
                await bot.ensure_sliding_room_subscription(other)
                while other not in (subscriptions := await requests.get()):
                    assert kept in subscriptions
                assert subscriptions == {kept, other}
                release.set()
            await frames.get()
            assert await wait_for_background_tasks(timeout=1, owner=bot._runtime_view)
            assert await principal.ingestion_membership_position(kept) == RoomMembershipPosition(
                "join",
                left.membership_epoch,
            )
            assert runtime._runners[NATIVE_SLOT_ID][0].room_id == kept


@pytest.mark.asyncio
async def test_configured_room_setup_observes_previous_off_list_leave(
    native_bot: AgentBot,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An acknowledged local leave still needs a network observation before later room commands."""
    bot = native_bot
    bot._first_sync_done = False
    bot.config.matrix_sync = MatrixSyncConfig(mode="sliding")
    configured, dm = "!configured:localhost", "!rejoined:localhost"
    bot.rooms = [configured]
    store = tmp_path / "restart-with-configured"
    left = await _leave_before_restart(bot, store, dm, "acked-leave", [], previously_joined=(configured, dm))
    principal = bot.journal_principal()
    idle_wait, release, completed = (asyncio.Event() for _ in range(3))
    requests: asyncio.Queue[set[str]] = asyncio.Queue()
    bot._room_lifecycle.deps = replace(
        bot._room_lifecycle.deps,
        # The lightweight fixture otherwise bypasses the durable membership wait.
        change_membership=AgentBot.change_local_membership.__get__(bot),
        on_room_joined=AsyncMock(),
    )
    monkeypatch.setattr(bot, "_publish_server_state", AsyncMock())
    monkeypatch.setattr(bot, "_run_sync_response_side_effects", AsyncMock(side_effect=lambda **_: completed.set()))
    async with owned_schedule_source(bot, store) as session, asyncio.timeout(6):
        assert set(session.client.rooms) == {configured}
        assert await principal.ingestion_membership_position(dm) == left
        assert await session.next_batch() is None  # Acked does not mean observed.
        _serve_retained_rejoin(session, dm, [configured], requests, release, capture_first=False, empty_first=False)
        wait_for_idle = session.wait_for_membership_idle

        async def track_idle_wait() -> None:
            idle_wait.set()
            await wait_for_idle()

        monkeypatch.setattr(session, "wait_for_membership_idle", track_idle_wait)
        runtime = bot.orchestrator.scheduled_tasks
        with capture_logs() as logs:
            async with asyncio.TaskGroup() as tasks:
                setup = tasks.create_task(bot.ensure_rooms())
                await idle_wait.wait()
                async with running_schedule_sync(bot):
                    assert not setup.done()
                    assert not bot._kept_rooms
                    assert not runtime._runners
                    assert await requests.get() == {configured, dm}
                    release.set()
                    await asyncio.gather(setup, completed.wait())
                    assert bot.first_sync_complete
                    assert bot._kept_rooms == {dm}
                    assert await principal.ingestion_membership_position(dm) == RoomMembershipPosition(
                        "join",
                        left.membership_epoch,
                    )
                    assert await wait_for_background_tasks(timeout=1, owner=bot._runtime_view)
                    assert set(runtime._runners) == {NATIVE_SLOT_ID}
                    assert runtime._runners[NATIVE_SLOT_ID][0].room_id == dm
        assert [entry["restored_task_count"] for entry in logs if entry["event"] == "restored_scheduled_tasks"] == [1]


def _retained_room_frame(
    user_id: str,
    room_id: str,
    event_id: str,
    pos: str,
    *,
    membership: str = "join",
    duplicate_own_join: bool = False,
) -> bytes:
    own_member = joined_member() | {
        "state_key": user_id,
        "sender": user_id,
        "event_id": event_id,
        "content": {"membership": membership},
    }
    room: dict[str, object] = {"initial": True, "required_state": [own_member]}
    if membership != "join":
        room["membership"] = membership
    if duplicate_own_join:
        room.update(timeline=[own_member], num_live=0, prev_batch="before-own-join")
    return json.dumps({"pos": pos, "rooms": {room_id: room}}).encode()


async def _seed_sliding_frame(
    bot: AgentBot,
    session: DurableSync,
    frame: bytes,
    *,
    pending: bytes | None = None,
    admit_to_bot: bool = False,
) -> None:
    """Settle one wire frame; optionally leave the next observation captured but unadmitted."""
    responses = iter((frame, pending))
    settled = asyncio.Event()

    async def request(_method: str, _path: str, _body: str | None = None, **_kwargs: object) -> bytes:
        if (response := next(responses, None)) is None:
            await asyncio.Event().wait()
            return b"{}"
        if response is pending:
            await settled.wait()
        return response

    session._transport.request = request
    source = asyncio.create_task(session.run())
    try:
        async with asyncio.timeout(5):
            while True:
                await session.wait_for_work()
                batch = await session.next_batch()
                assert batch is not None
                await _consume_one_ingestion_batch(
                    session,
                    bot.journal_principal(),
                    account_id=session.client.user_id,
                    after_admission=bot._after_ingestion_admission if admit_to_bot else None,
                )
                if batch.completes_sync:
                    break
            if pending is not None:
                settled.set()
                await session.wait_for_work()
                assert await session.next_batch() is not None
    finally:
        source.cancel()
        await asyncio.gather(source, return_exceptions=True)


@pytest.mark.asyncio
async def test_explicit_sliding_demand_survives_other_requests(native_bot: AgentBot, tmp_path: Path) -> None:
    """Only current own-join evidence releases an explicit request, not another caller's refresh."""
    bot = native_bot
    bot.config.matrix_sync = MatrixSyncConfig(mode="sliding")
    bot._first_sync_done = False  # Observe initial state without launching post-startup room recovery.
    first, second, configured = "!first:localhost", "!second:localhost", "!configured:localhost"
    async with owned_schedule_source(bot, tmp_path / "explicit") as session:
        source = session._sliding
        assert source is not None
        with (
            patch.object(session, "update_sliding_subscriptions", side_effect=nio.LocalProtocolError("uncertain")),
            pytest.raises(nio.LocalProtocolError, match="uncertain"),
        ):
            await bot.ensure_sliding_room_subscription(first)
        await asyncio.gather(*(bot.ensure_sliding_room_subscription(room) for room in (second, first)))
        assert set(source.config.room_subscriptions) == {first, second}
        generation = source.generation
        for room in (first, second, first):
            await bot.ensure_sliding_room_subscription(room)
        assert source.generation == generation
        bot.rooms = [configured]
        await bot._refresh_sliding_subscriptions(session)
        assert set(source.config.room_subscriptions) == {first, second, configured}
        await _seed_sliding_frame(
            bot,
            session,
            _retained_room_frame(session.client.user_id, first, "$join", "joined"),
            admit_to_bot=True,
        )
        assert set(source.config.room_subscriptions) == {first, second, configured}
        await bot._refresh_sliding_subscriptions(session)
        assert set(source.config.room_subscriptions) == {second, configured}


async def _seed_retained_checkpoint(bot: AgentBot, store: Path, room_id: str, *, recover: bool) -> None:
    async with owned_schedule_source(bot, store) as previous:
        user = previous.client.user_id
        pending = _retained_room_frame(user, room_id, "$before_restart", "pending") if recover else None
        await _seed_sliding_frame(
            bot,
            previous,
            _retained_room_frame(user, room_id, "$old_join", "old", duplicate_own_join=True),
            pending=pending,
        )
        assert await previous.wait_for_room_ready(room_id)
        if recover:
            _serve_cached_slot(previous.client, room_id)
            await bot.ensure_rooms()
            assert await wait_for_background_tasks(timeout=1, owner=bot._runtime_view)


def _serve_cached_slot(client: nio.AsyncClient, room_id: str) -> None:
    client.joined_rooms = AsyncMock(return_value=nio.JoinedRoomsResponse([room_id]))
    client.list_direct_rooms = AsyncMock(return_value=nio.DirectRoomsErrorResponse("No m.direct", "M_NOT_FOUND"))
    _serve_native_slot(client, room_id, datetime.now(UTC), direct=True)


def _hold_retained_frame(
    session: DurableSync,
    room_id: str,
    new_join: str,
    release: asyncio.Event,
    attempted: asyncio.Event,
    *,
    discovery: bool,
    duplicate_own_join: bool,
) -> AsyncMock:
    """Serve an unrelated frame before the room; echo the real trigger in the next live frame."""
    client = session.client
    _serve_cached_slot(client, room_id)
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

    first = True

    async def request(_method: str, path: str, body: str | None = None, **_kwargs: object) -> bytes:
        nonlocal first
        if "pos=live" in path:
            await asyncio.Event().wait()
        if "pos=retained" in path:
            return json.dumps(
                {"pos": "live", "rooms": {room_id: {"num_live": 1, "timeline": [await trigger.get()]}}},
            ).encode()
        if first:
            first = False
            return _retained_room_frame(client.user_id, "!unrelated:localhost", "$unrelated", "other")
        await release.wait()
        request = json.loads(body or "{}")
        subscriptions = request.get("room_subscriptions", {})
        if not discovery and room_id not in subscriptions:
            # A due subscription can restart Sliding while the old poll is in flight.
            return b'{"pos":"other"}'
        selection = request["lists"]["mindroom"] if discovery else subscriptions[room_id]
        assert ["m.room.member", "$ME"] in selection["required_state"]
        return _retained_room_frame(
            client.user_id,
            room_id,
            new_join,
            "retained",
            duplicate_own_join=duplicate_own_join,
        )

    session._transport.request = AsyncMock(side_effect=request)
    client.room_send = AsyncMock(side_effect=send)
    return client.room_send


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("order", "own_join"),
    [
        ("setup-first", "$new_join"),
        ("setup-first", "$old_join"),
        ("observation-first", "$old_join"),
        ("configured", "$old_join"),
        ("surviving-runner", "$before_restart"),
    ],
)
async def test_cached_retained_room_waits_for_a_current_sliding_frame(  # noqa: C901, PLR0915 - shared restart wire oracle
    native_bot: AgentBot,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    own_join: str,
    order: str,
) -> None:
    """A replacement may finish unrelated Sliding sync before it reconciles room inventory."""
    bot = native_bot
    bot._first_sync_done = False
    bot.config.matrix_sync = MatrixSyncConfig(mode="sliding")
    runtime = bot.orchestrator.scheduled_tasks
    room_id, store = "!retained:localhost", tmp_path / "cached-room-source"
    survives = order == "surviving-runner"
    await _seed_retained_checkpoint(bot, store, room_id, recover=survives)
    original = runtime._runners.get(NATIVE_SLOT_ID)
    if survives:
        assert original is not None
        await runtime.release({bot.agent_name})
        bot.running = False
        bot = AgentBot(bot.agent_user, rooms=[], orchestrator=bot.orchestrator)
        bot.running = True
        monkeypatch.setattr(runtime, "bots", lambda: {bot.agent_name: bot})

    attempted, release, observed, live, replayed = (asyncio.Event() for _ in range(5))
    principal = bot.journal_principal()
    discovery = order == "observation-first"
    apply = bot._after_ingestion_admission

    async def admit_record(
        admission: IngestionRecordAdmission,
        facts: AdmissionFacts,
        provenance: nio.TimelineEventProvenance | None,
    ) -> None:
        await apply(admission, facts, provenance)
        if not replayed.is_set() and admission.event is not None and admission.event.event_id == "$before_restart":
            session._transport.request.assert_not_awaited()
            replayed.set()

    async def after_sync(**_kwargs: object) -> None:
        if session.cursor == "retained":
            observed.set()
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
        assert room_id in session.client.rooms
        assert await session.wait_for_room_ready(room_id)  # Reopened cache, not a current receive checkpoint.
        send = _hold_retained_frame(
            session,
            room_id,
            own_join,
            release,
            attempted,
            discovery=discovery,
            duplicate_own_join=True,
        )
        arm = AsyncMock(return_value="armed")
        monkeypatch.setattr(scheduling_runtime, "_arm_scheduled_call", arm)
        if survives:
            monkeypatch.setattr(bot, "_after_ingestion_admission", admit_record)
        if order in {"setup-first", "configured"}:
            if order == "configured":
                bot.rooms = [room_id]
            await bot.ensure_rooms()
            assert await wait_for_background_tasks(timeout=1, owner=bot._runtime_view)
            assert NATIVE_SLOT_ID in runtime._runners
        if discovery:
            release.set()
        async with running_schedule_sync(bot):
            if survives:
                await replayed.wait()
            if discovery:
                await observed.wait()
                await bot.ensure_rooms()
            else:
                await attempted.wait()
                assert bot.first_sync_complete
                arm.assert_not_awaited()
                send.assert_not_awaited()
                if survives:
                    assert runtime._runners.get(NATIVE_SLOT_ID) is original
                release.set()
            await live.wait()
            if running := runtime._runners.get(NATIVE_SLOT_ID):
                await running[1]
            arm.assert_awaited_once()
            send.assert_awaited_once()
            assert session.client.room_put_state.await_args.kwargs["content"]["status"] == "completed"


@pytest.mark.asyncio
@pytest.mark.parametrize("scenario", ["plaintext", "uncached", "expires", "edit", "classic"])
async def test_due_native_reminder_waits_for_sender_state_before_arming_or_sending(
    native_bot: AgentBot,
    monkeypatch: pytest.MonkeyPatch,
    scenario: str,
) -> None:
    """A due slot stays pending until the sender can fire it, and never fires a superseded revision."""
    client = native_bot.client
    assert client is not None
    room_id = "!reminders:localhost"
    sliding = scenario != "classic"
    native_bot.config.matrix_sync = MatrixSyncConfig(mode="sliding" if sliding else "classic")
    now = datetime(2026, 4, 20, 9, tzinfo=UTC)
    clock = Mock(wraps=datetime)
    clock.now.side_effect = lambda _tz: now
    monkeypatch.setattr(scheduling_runtime, "datetime", clock)
    monkeypatch.setattr(scheduling_runtime, "_TASK_STATE_POLL_INTERVAL_SECONDS", 0.001)
    subscribed, ready = asyncio.Event(), asyncio.Event()
    _serve_due_slot(native_bot, room_id, now, scenario, subscribed, ready)
    room = nio.MatrixRoom(room_id, client.user_id)
    if scenario in {"plaintext", "expires", "edit"}:
        client.rooms[room_id] = room
    if scenario == "edit":
        native_bot._sliding_room_demand[room_id] = "observed"  # This synthetic probe edits after the room was observed.
    runtime = native_bot.orchestrator.scheduled_tasks

    runner_captured = asyncio.Event()

    async def deliver(*_args: object, **_kwargs: object) -> ScheduledWorkflowOutcome:
        await runner_captured.wait()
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
            await restore_schedules(runtime, native_bot, room_id)
            _, runner = runtime._runners[NATIVE_SLOT_ID]
            runner_captured.set()
            if scenario in {"plaintext", "uncached", "expires"}:
                await subscribed.wait()
                arm.assert_not_awaited()
                send.assert_not_awaited()
                if scenario == "expires":
                    now += timedelta(seconds=86_401)
                else:
                    client.rooms[room_id] = room
                    native_bot._sliding_room_demand[room_id] = "observed"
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
    start = runtime._start_runner
    runner: asyncio.Task[None] | None = None

    def observe_start(owner: str, task_id: str, workflow: ScheduledWorkflow) -> bool:
        nonlocal runner
        assert start(owner, task_id, workflow)
        assert task_id == NATIVE_SLOT_ID
        assert runner is None
        runner = runtime._runners[task_id][1]
        clock.now.return_value = late if scenario == "already_overdue_at_entry" else clock.now.return_value
        return True

    monkeypatch.setattr(runtime, "_start_runner", observe_start)
    async with asyncio.timeout(3):
        batch = runtime.queue_room_recovery(bot, {room_id})
        assert batch is not None
        await batch
        assert runner is not None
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


def _serve_known_encrypted_rejoin(
    session: DurableSync,
    room_id: str,
    subscribed: asyncio.Event,
    release: asyncio.Event,
) -> None:
    """Serve nio's local rejoin and hold back the room's first frame."""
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
    monkeypatch.setattr(bot, "_run_sync_response_side_effects", AsyncMock())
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
            _serve_known_encrypted_rejoin(session, room_id, attempted, release)
            assert await session.change_membership(
                operation_id=uuid4(),
                room_id=room_id,
                previous_membership="leave",
                previous_epoch=0,
                current_membership="join",
            )
            assert (
                await _consume_one_ingestion_batch(
                    session,
                    bot.journal_principal(),
                    account_id=client.user_id,
                    after_admission=bot._after_ingestion_admission,
                )
                is not None
            )
            assert client.rooms[room_id].encrypted
            assert await session.wait_for_room_ready(room_id)  # Not the receive baseline.
            source = asyncio.create_task(bot.sync_forever())
            try:
                with (
                    patch.object(scheduling_runtime, "_arm_scheduled_call", new=AsyncMock(return_value="armed")) as arm,
                    patch(
                        "mindroom.scheduling.executor.execute_scheduled_workflow",
                        new=AsyncMock(side_effect=deliver),
                    ) as send,
                ):
                    assert await restore_schedules(runtime, bot, room_id) == 1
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


@pytest.mark.asyncio
async def test_validated_encrypted_rejoin_recovers_after_local_membership_admission(
    native_bot: AgentBot,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The validated lifecycle callback can run before its local join has reached the journal."""
    bot = native_bot
    bot.config.matrix_sync = MatrixSyncConfig(mode="sliding")
    room_id = "!encrypted-rejoin:localhost"
    bot.rooms = [room_id]
    store = tmp_path / "validated-rejoin"
    left = await _leave_before_restart(bot, store, room_id, "capture-first", [], previously_joined=(room_id,))
    subscribed, release, observed, waiting = (asyncio.Event() for _ in range(4))
    principal = bot.journal_principal()
    runtime = bot.orchestrator.scheduled_tasks
    enqueue = runtime.queue_room_recovery
    batches: list[asyncio.Task[None]] = []

    def capture_batch(*args: Any, **kwargs: Any) -> asyncio.Task[None]:  # noqa: ANN401
        batch = enqueue(*args, **kwargs)
        assert batch is not None
        batches.append(batch)
        return batch

    queue, start = Mock(side_effect=capture_batch), Mock(wraps=runtime._start_runner)
    monkeypatch.setattr(runtime, "queue_room_recovery", queue)
    monkeypatch.setattr(runtime, "_start_runner", start)
    read = AsyncMock(wraps=read_filtered_room_state)
    monkeypatch.setattr(scheduling_runtime, "read_filtered_room_state", read)
    monkeypatch.setattr(bot, "_publish_server_state", AsyncMock())
    monkeypatch.setattr(bot, "_run_sync_response_side_effects", AsyncMock(side_effect=lambda **_: observed.set()))

    async with owned_schedule_source(bot, store) as session, asyncio.timeout(5):
        _serve_native_slot(session.client, room_id, datetime.now(UTC) + timedelta(hours=1))
        _serve_known_encrypted_rejoin(session, room_id, subscribed, release)
        assert await AgentBot.change_local_membership(bot, room_id, "join")
        assert session.client.rooms[room_id].encrypted  # Local command succeeded via SDK room readiness.
        assert await principal.ingestion_membership_position(room_id) == left
        wait_for_idle = session.wait_for_membership_idle

        async def observe_barrier() -> None:
            waiting.set()
            await wait_for_idle()

        monkeypatch.setattr(session, "wait_for_membership_idle", observe_barrier)
        await bot._restore_joined_room(room_id)
        (batch,) = batches
        batch.add_done_callback(lambda _task: waiting.set())  # Red finishes without joining the barrier.
        await waiting.wait()
        read.assert_not_awaited()
        start.assert_not_called()
        async with running_schedule_sync(bot):
            await subscribed.wait()
            release.set()
            await observed.wait()
            await batch
            assert await principal.ingestion_membership_position(room_id) == RoomMembershipPosition(
                "join",
                left.membership_epoch,
            )
            assert set(runtime._runners) == {NATIVE_SLOT_ID}
            queue.assert_called_once()  # The matching frame did not synthesize a reported join.
            start.assert_called_once()
            read.assert_awaited_once()


def _serve_native_slot(
    client: nio.AsyncClient,
    room_id: str,
    execute_at: datetime,
    *,
    pre_approved_call: bool = True,
    direct: bool = False,
) -> dict[str, Any]:
    slot = native_reminder(room_id, client.user_id, execute_at=execute_at, pre_approved_call=pre_approved_call)
    serve_room_schedule_state(client, room_id, [slot, joined_member(direct=direct)], sender=client.user_id)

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
