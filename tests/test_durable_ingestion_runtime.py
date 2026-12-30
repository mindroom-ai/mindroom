"""Runtime regressions across the real nio producer and MindRoom consumer."""

from __future__ import annotations

import asyncio
import json
import sqlite3
from contextlib import asynccontextmanager, closing
from dataclasses import replace
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, cast
from unittest.mock import AsyncMock, Mock
from urllib.parse import parse_qs, unquote, urlparse
from uuid import uuid4

import nio
import pytest
from nio.durable import DurableSync, DurableSyncConfig, RecordKind, SlidingSyncConfig, SyncBatch, SyncRecord
from nio.durable.transport import HttpError

from mindroom import bot as bot_module
from mindroom.background_tasks import run_coroutine_until_complete, wait_for_background_tasks
from mindroom.bot import AgentBot
from mindroom.bot_room_lifecycle import BotRoomLifecycle
from mindroom.config.access import ResponderAccessConfig
from mindroom.config.matrix import MatrixSyncConfig
from mindroom.config.personal_rooms import PersonalRoomsConfig
from mindroom.constants import ROUTER_AGENT_NAME
from mindroom.dispatch_callback_outcome import TurnDispatchOutcome
from mindroom.event_journal.models import EventClass, EventKind, IngestionRecordDisposition, RoomMembershipPosition
from mindroom.hooks.decorators import hook
from mindroom.hooks.registry import HookRegistry
from mindroom.hooks.types import EVENT_BOT_READY
from mindroom.matrix import decrypt_failure
from mindroom.matrix._owned_session import MatrixCredentials, open_owned_matrix_session
from mindroom.matrix.durable_ingestion import _consume_one_ingestion_batch
from mindroom.matrix.event_types import ROOM_SETTINGS_EVENT_TYPE
from mindroom.matrix.media import transport_closed_for_shutdown
from mindroom.matrix.personal_rooms import PersonalRoomService
from mindroom.matrix.room_membership import ensure_room_membership_synced, room_membership_snapshot
from mindroom.matrix.state import MatrixState
from mindroom.orchestration import entity_fleet
from mindroom.orchestration.thread_snooze_runtime import ThreadSnoozeRuntimeCoordinator
from mindroom.personal_room_lifecycle import PersonalRoomTarget
from mindroom.reply_lifecycle import WriteStage as DeliveryStage
from mindroom.room_settings import MODEL, resolve_room_setting
from mindroom.room_steward import membership_observers
from mindroom.runtime_shutdown import ShutdownBudget
from mindroom.scheduling.runtime import ScheduledTaskRuntime
from mindroom.startup_errors import PermanentStartupError
from tests.access_schema_support import (
    joined_members_response,
    member_event,
    refresh_memberships,
    with_responder_access,
)
from tests.bot_helpers import _hook_plugin, make_matrix_client_mock
from tests.durable_sync_helpers import skip_crypto_maintenance
from tests.journal_helpers import admit_dispatch_event, membership_position
from tests.matrix_state_helpers import save_matrix_state
from tests.room_settings_helpers import set_room_model_override
from tests.support.common import SETTLE_TIMEOUT_SECONDS
from tests.support.delivery import legacy_default_store_client, start_call_manager
from tests.test_bot_ready_hook import _agent_bot
from tests.test_durable_ingestion_admission import ROOM, Session, message
from tests.test_event_journal_store import admit, interactive_edit, interactive_prompt, projection
from tests.test_room_invites import _INVITEE, _handle_invite, _live_invite_scenario, _pending_room_invites

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable, Iterable

    from mindroom.event_journal.store import PrincipalStore
    from tests.runtime_fakes import ReadyRuntime


@pytest.fixture(autouse=True)
def _no_server_state_publication(monkeypatch: pytest.MonkeyPatch) -> None:
    """These bots join through real Matrix clients pointed at no homeserver; the published server is tested elsewhere."""
    monkeypatch.setattr(bot_module, "publish_server_state", AsyncMock())


@pytest.fixture(autouse=True)
def _no_scheduled_task_restore(monkeypatch: pytest.MonkeyPatch) -> None:
    """These rooms hold no scheduled tasks; restoring a joined room's schedules reads room state no homeserver serves."""
    monkeypatch.setattr(ScheduledTaskRuntime, "restore_room", AsyncMock(return_value=0))


@pytest.fixture(autouse=True)
def _no_thread_snooze_restore(monkeypatch: pytest.MonkeyPatch) -> None:
    """These rooms hold no snoozes; restoring a joined room's snoozes reads room state no homeserver serves."""
    monkeypatch.setattr(ThreadSnoozeRuntimeCoordinator, "restore_room", AsyncMock())


@pytest.mark.asyncio
@pytest.mark.parametrize("resists_cancellation", [False, True])
async def test_personal_room_reconciliation_does_not_delay_sync_ack(
    tmp_path: Path,
    resists_cancellation: bool,
) -> None:
    """Slow personal-room maintenance must not hold the durable ingestion checkpoint."""
    bot = _agent_bot(tmp_path, agent_name=ROUTER_AGENT_NAME)
    bot.config.personal_rooms = PersonalRoomsConfig(agent="code", onboarding_rooms=[ROOM], backfill=True)
    bot.client = make_matrix_client_mock(user_id=bot.agent_user.user_id)
    bot.client.joined_members.return_value = nio.JoinedMembersResponse(
        members=[nio.RoomMember("@alice:localhost", None, None)],
        room_id=ROOM,
    )
    entered = asyncio.Event()
    release = asyncio.Event()
    stopped = asyncio.Event()

    async def ensure(*_args: object, **_kwargs: object) -> None:
        entered.set()
        try:
            if resists_cancellation:
                await run_coroutine_until_complete(release.wait())
            else:
                await release.wait()
        finally:
            stopped.set()

    service = Mock(spec=PersonalRoomService)
    service.ensure.side_effect = ensure
    bot._personal_room_lifecycle.lookup_target = lambda _name: PersonalRoomTarget(service, first_sync_complete=True)
    batch = SyncBatch(uuid4(), 1, (), completes_sync=True)
    principal = bot.journal_principal()
    consumer = await principal.load_or_create_ingestion_consumer(new_generation=uuid4())
    await principal.bind_ingestion_stream(generation=consumer.generation, stream_id=batch.stream_id)
    session = Session(batch)
    preparation = None
    try:
        async with asyncio.timeout(SETTLE_TIMEOUT_SECONDS):
            await _consume_one_ingestion_batch(
                session,
                principal,
                account_id=bot.agent_user.user_id,
                after_sync=bot._on_ingestion_frame_completion,
            )
            await entered.wait()
        assert session.acked == [batch]
        assert not release.is_set()
        bot._sync_shutdown_budget = ShutdownBudget.start(0.01)
        preparation = asyncio.create_task(bot.prepare_for_sync_shutdown())
        # Finish on the injected 0.01s budget, not the 5s default.
        done, _ = await asyncio.wait((preparation,), timeout=2)
        assert preparation in done, "maintenance cancellation exceeded the shutdown budget"
        await preparation
        assert stopped.is_set() is not resists_cancellation
        assert not release.is_set()
    finally:
        release.set()
        if preparation is not None:
            await preparation
        await wait_for_background_tasks(timeout=SETTLE_TIMEOUT_SECONDS, owner=bot._runtime_view)


@pytest.mark.asyncio
@pytest.mark.parametrize("slow_side_effect", ["bot_ready_hook", "room_state_reconcile"])
@pytest.mark.parametrize("agent_name", [ROUTER_AGENT_NAME, "code"])
async def test_slow_first_frame_side_effect_does_not_delay_a_stewards_dispatch(  # noqa: PLR0915
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    slow_side_effect: str,
    agent_name: str,
) -> None:
    """While a bot:ready hook or a room state reconcile runs, a steward, the owner account or an agent, dispatches.

    It dispatches its waiting message and the next batch's.
    """
    bot = _agent_bot(tmp_path, agent_name=agent_name)
    cast("ReadyRuntime", bot.orchestrator).steward = agent_name
    # Access by listed users needs no grant refresh, so only the first frame's completion releases dispatch.
    listed_users = ResponderAccessConfig(current_room_members=False, members_of_rooms=[], users=["@alice:localhost"])
    bot.config.router.access = bot.config.agents["code"].access = listed_users
    assert not bot.orchestrator.agent_reply_memberships.needs_refresh(bot.config)
    bot.client = make_matrix_client_mock(user_id=bot.agent_user.user_id)
    entered = asyncio.Event()
    release = asyncio.Event()
    exited = asyncio.Event()
    dispatched = asyncio.Event()
    dispatched_ids: list[str] = []

    # A hook timeout must not unblock the pump before the test deadline.
    @hook(EVENT_BOT_READY, timeout_ms=int((SETTLE_TIMEOUT_SECONDS + 5) * 1000))
    async def slow_ready(_ctx: object) -> None:
        entered.set()
        try:
            await release.wait()
        finally:
            exited.set()

    async def slow_reconcile(_room_id: str, _only: set[str] | None) -> set[str]:
        entered.set()
        try:
            await release.wait()
        finally:
            exited.set()
        return set()

    if slow_side_effect == "bot_ready_hook":
        bot.orchestrator.hook_registry_state.registry = HookRegistry.from_plugins(
            [_hook_plugin("slow-ready", [slow_ready])],
        )
    else:
        bot.steward_duties.mark_joined_for_room_state(ROOM)
        monkeypatch.setattr(bot.steward_duties, "_reconcile_room_state", slow_reconcile)

    async def on_message(_room: nio.MatrixRoom, event: nio.RoomMessageFormatted) -> TurnDispatchOutcome:
        dispatched_ids.append(event.event_id)
        dispatched.set()
        return TurnDispatchOutcome.INTENTIONALLY_IGNORED

    bot._journal_dispatcher.callbacks = replace(bot._journal_dispatcher.callbacks, on_message=on_message)
    # A message an earlier batch of the first frame admitted waits for that frame to complete.
    waiting = nio.RoomMessageText.from_dict(
        {
            "type": "m.room.message",
            "event_id": "$voice:localhost",
            "sender": "@alice:localhost",
            "origin_server_ts": 1,
            "content": {"msgtype": "m.text", "body": "hello"},
        },
    )
    await admit_dispatch_event(
        bot._journal_dispatcher,
        nio.MatrixRoom(ROOM, bot.agent_user.user_id),
        waiting,
        EventKind.MESSAGE,
        EventClass.ACTIONABLE,
    )
    batch = SyncBatch(uuid4(), 1, (), completes_sync=True)
    next_batch = SyncBatch(batch.stream_id, 2, (message("$next:localhost"),), completes_sync=True)
    principal = bot.journal_principal()
    consumer = await principal.load_or_create_ingestion_consumer(new_generation=uuid4())
    await principal.bind_ingestion_stream(generation=consumer.generation, stream_id=batch.stream_id)
    session = Session(batch)

    async def pump() -> None:
        """Consume the first frame, then the batch behind it, waking the dispatcher as the pump does."""
        for following in (next_batch, None):
            await _consume_one_ingestion_batch(
                session,
                principal,
                account_id=bot.agent_user.user_id,
                after_sync=bot._on_ingestion_frame_completion,
            )
            bot._journal_dispatcher.wake()
            session.batch = following

    frames = asyncio.create_task(pump())
    try:
        async with asyncio.timeout(SETTLE_TIMEOUT_SECONDS):
            await entered.wait()
            await dispatched.wait()
            # Neither holds the frame's acknowledgement, so the batch behind it is admitted and dispatched as well.
            await frames
            while "$next:localhost" not in dispatched_ids:
                dispatched.clear()
                await dispatched.wait()
            assert session.acked == [batch, next_batch]
            assert not release.is_set()
            assert not exited.is_set()
    finally:
        release.set()
        await frames
        await bot._journal_dispatcher.stop()
        await wait_for_background_tasks(timeout=SETTLE_TIMEOUT_SECONDS, owner=bot._runtime_view)


@asynccontextmanager
async def _owned_session(bot: AgentBot, config: DurableSyncConfig | None = None) -> AsyncIterator[DurableSync]:
    opened = await open_owned_matrix_session(
        "https://localhost",
        MatrixCredentials(bot.agent_user.user_id, "DEVICE", "token"),
        bot.runtime_paths,
        consumer_store=bot.journal_principal(),
        new_consumer_generation=uuid4(),
        config=config or DurableSyncConfig(),
    )
    bot.client = opened.client
    bot._ingestion_session = opened.session
    try:
        yield opened.session
    finally:
        await opened.session.close()
        await opened.client.close()


@pytest.mark.asyncio
async def test_agent_start_rejects_a_session_poisoned_by_login(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A login that returns after a swallowed crypto write failure must release ownership for a startup retry."""
    bot = _agent_bot(tmp_path)
    client = make_matrix_client_mock(user_id=bot.agent_user.user_id)
    session = SimpleNamespace(poisoned=True, close=AsyncMock())
    opened = SimpleNamespace(client=client, session=session)
    monkeypatch.setattr(bot_module, "login_agent_owned_session", AsyncMock(return_value=opened))

    with pytest.raises(RuntimeError, match="was poisoned during startup") as failure:
        await bot.start()

    assert not isinstance(failure.value, PermanentStartupError)
    assert not bot.running
    assert bot.client is None
    assert bot._ingestion_session is None
    session.close.assert_awaited_once()
    client.close.assert_awaited_once()


@pytest.mark.asyncio
async def test_closing_durable_session_fences_delivery_and_watchdog(tmp_path: Path) -> None:
    """The closing session rejects operations even while the runner still holds its store lease."""
    bot = _agent_bot(tmp_path)
    entered = asyncio.Event()

    async def run() -> None:
        entered.set()
        try:
            await session.run()
        finally:
            assert session.closing
            assert not session.closed
            assert transport_closed_for_shutdown(session.client)
            assert bot.durable_ingestion_progress_generation() is None

    async with _owned_session(bot) as session, asyncio.timeout(SETTLE_TIMEOUT_SECONDS):
        await session._accept_response(b'{"next_batch":"unacknowledged"}')
        runner = asyncio.create_task(run())
        await entered.wait()
        await session.close()
        assert runner.cancelled()
        assert session.closed
        assert not session.poisoned


@pytest.mark.asyncio
async def test_real_poisoned_sync_recovers_on_the_same_store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A failed SQLite commit reports poison; a fresh runtime resumes from the same store after shutdown."""
    bot = _agent_bot(tmp_path)
    runtime = cast("ReadyRuntime", bot.orchestrator)
    notified = Mock()
    runtime.on_session_poisoned = notified
    bot.running = True

    def disk_full(_connection: sqlite3.Connection) -> None:
        msg = "disk full"
        raise sqlite3.OperationalError(msg)

    async with _owned_session(bot) as session:
        stream_id = session.stream_id
        skip_crypto_maintenance(session)
        session._transport.request = AsyncMock(return_value=b'{"next_batch":"retry-me"}')
        monkeypatch.setattr(session._store._writer, "_commit", disk_full)
        try:
            runtime.fleet.start_sync([bot])
            sync_task = runtime.fleet._slots[bot.agent_name].sync_task
            assert sync_task is not None
            await asyncio.wait_for(sync_task, SETTLE_TIMEOUT_SECONDS)
            notified.assert_called_once_with(bot.agent_name)
            assert session.poisoned
            assert not transport_closed_for_shutdown(session.client)
            assert bot.durable_ingestion_progress_generation() is None
            assert bot._ingestion_admission_progress.is_set()
        finally:
            await runtime.stop()
        assert transport_closed_for_shutdown(session.client)

    successor = _agent_bot(tmp_path)
    async with _owned_session(successor) as fresh:
        try:
            assert fresh.stream_id == stream_id
            assert fresh.cursor is None  # A failed commit must not advance the cursor.
            await _consume_frame(successor, fresh, b'{"next_batch":"recovered"}')
            assert fresh.cursor == "recovered"
            assert not successor.matrix_session_poisoned
        finally:
            await cast("ReadyRuntime", successor.orchestrator).stop()
        assert transport_closed_for_shutdown(fresh.client)
        assert successor.durable_ingestion_progress_generation() is None


def _joined_frame(events: list[dict[str, object]]) -> bytes:
    return json.dumps(
        {
            "next_batch": "next",
            "rooms": {"join": {ROOM: {"state": {"events": []}, "timeline": {"limited": False, "events": events}}}},
        },
    ).encode()


def _rooms_frame(next_batch: str, room_ids: Iterable[str]) -> bytes:
    room = {"state": {"events": []}, "timeline": {"limited": False, "events": []}}
    return json.dumps({"next_batch": next_batch, "rooms": {"join": dict.fromkeys(room_ids, room)}}).encode()


@asynccontextmanager
async def _syncing(
    bot: AgentBot,
    session: DurableSync,
    *frames: bytes,
    joined: Iterable[str] = (),
    complete_state: asyncio.Event | None = None,
) -> AsyncIterator[list[str]]:
    """Run the real source and pump, answering each join with a sync that observes it.

    Syncs answer with the given frames first, then each join's own frame. A
    full-state sync with nothing queued answers with every joined room, once
    `complete_state` is set. Yields the joins and leaves sent to Matrix, in order.
    """
    queued = list(frames)
    rooms = set(joined)
    memberships: list[str] = []

    async def request(_method: str, path: str, *_args: object, **_kwargs: object) -> bytes:
        if "/sync" in path:
            if queued:
                return queued.pop(0)
            if "full_state=true" not in path:
                await asyncio.Event().wait()
            if complete_state is not None:
                await complete_state.wait()
            return _rooms_frame(f"complete-{len(memberships)}", rooms)
        if "/join/" in path:
            memberships.append("join")
            room_id = unquote(path.partition("/join/")[2].partition("?")[0])
            rooms.add(room_id)
            queued.append(_rooms_frame(f"joined-{len(memberships)}", [room_id]))
            return json.dumps({"room_id": room_id}).encode()
        assert path.partition("?")[0].endswith("/leave")
        memberships.append("leave")
        rooms.discard(unquote(path.partition("/rooms/")[2].partition("/")[0]))
        return b"{}"

    session._transport.request = request
    skip_crypto_maintenance(session)
    sync = asyncio.create_task(bot.sync_forever())
    try:
        yield memberships
    finally:
        sync.cancel()
        await asyncio.gather(sync, return_exceptions=True)


async def _consume_frame(
    bot: AgentBot,
    session: DurableSync,
    frame: bytes,
    *,
    recovered: list[dict[str, object]] | None = None,
    history_unavailable: bool = False,
) -> list[SyncRecord]:
    """Consume one real nio frame, including any paginated recovery, and return its records in order."""
    frames: asyncio.Queue[bytes] = asyncio.Queue()
    frames.put_nowait(frame)

    async def request(_method: str, path: str, *_args: object, **_kwargs: object) -> bytes:
        if "/messages" in path:
            if history_unavailable:
                raise HttpError(403)
            assert recovered is not None, f"Unexpected pagination: {path}"
            return json.dumps({"start": "next", "end": "next2", "chunk": recovered}).encode()
        assert "/sync" in path
        return await frames.get()

    session._transport.request = request
    skip_crypto_maintenance(session)
    complete = False
    seen: list[SyncRecord] = []

    async def after_sync(_receipt_new: bool) -> None:
        nonlocal complete
        complete = True

    async def consume() -> None:
        while not complete:
            batch = await session.next_batch()
            if batch is not None:
                seen.extend(batch.records)
            facts = await _consume_one_ingestion_batch(
                session,
                bot.journal_principal(),
                account_id=bot.matrix_id.full_id,
                before_admission=bot._before_ingestion_admission,
                after_admission=bot._after_ingestion_admission,
                after_sync=after_sync,
            )
            if facts is None:
                await session.wait_for_work()

    consumer = asyncio.create_task(consume())
    runner = asyncio.create_task(session.run())
    try:
        async with asyncio.timeout(SETTLE_TIMEOUT_SECONDS):
            done, _ = await asyncio.wait((runner, consumer), return_when=asyncio.FIRST_COMPLETED)
            if runner in done:
                runner.result()
            await consumer
    finally:
        runner.cancel()
        consumer.cancel()
        await asyncio.gather(runner, consumer, return_exceptions=True)
    return seen


def _reply_grant_frame(
    mode: str,
    token: str,
    account: str,
    room_id: str | None,
    *,
    membership: str = "join",
    limited: bool = False,
    requester: str | None = None,
) -> bytes:
    """Describe a joined room, a limited window, or a server-reported departure in either wire format."""
    state = [member_event(account, membership, event_id=f"${membership}-{room_id}").source]
    if requester is not None:
        state.append(member_event(requester, "join").source)
    window = {"limited": limited, "prev_batch": f"window-{token}"}
    if mode == "sliding":
        room = {**window, "initial": not limited, "membership": membership, "required_state": state, "timeline": []}
        return json.dumps({"pos": token, "rooms": {} if room_id is None else {room_id: room}}).encode()
    room = {"state": {"events": state}, "timeline": {**window, "events": []}}
    return json.dumps({"next_batch": token, "rooms": {membership: {} if room_id is None else {room_id: room}}}).encode()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("mode", "change", "loss_reason"),
    [
        pytest.param("classic", "join", "unknown authorization baseline", id="classic-first-join"),
        pytest.param("sliding", "join", None, id="sliding-first-join"),
        pytest.param("sliding", "join-after-invite", "unknown authorization baseline", id="sliding-join-after-invite"),
        pytest.param("classic", "gap", "history unavailable or malformed", id="classic-unrecoverable-gap"),
        pytest.param("sliding", "gap", "history unavailable or malformed", id="sliding-unrecoverable-gap"),
        pytest.param("classic", "leave", None, id="reported-departure"),
        pytest.param("classic", "restart", None, id="observer-restart"),
        pytest.param("classic", "quiet", None, id="uninterrupted-refresh"),
    ],
)
async def test_durable_sync_reply_grant_fences(  # noqa: PLR0915 - one observer lifecycle through the held read
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
    change: str,
    loss_reason: str | None,
) -> None:
    """Characterize which frames from pinned nio revoke ready grants or discard another observer's read."""
    bot = _agent_bot(tmp_path, agent_name=ROUTER_AGENT_NAME)
    runtime = cast("ReadyRuntime", bot.orchestrator)
    other = _agent_bot(tmp_path, orchestrator=runtime)
    config, paths = bot.config, bot.runtime_paths
    config.agents["code"].access = ResponderAccessConfig(
        current_room_members=True,
        members_of_rooms=["primary", "other"],
    )
    other_room, new_room = "!other:localhost", "!new:localhost"
    state = MatrixState.load(runtime_paths=paths)
    state.add_room("primary", ROOM, "#primary:localhost", "Primary")
    state.add_room("other", other_room, "#other:localhost", "Other")
    save_matrix_state(state, paths)

    account, other_account = bot.matrix_id.full_id, other.matrix_id.full_id
    requester, new_member = "@requester:localhost", "@new-member:localhost"
    joining = change in {"join", "join-after-invite"}
    other_client = make_matrix_client_mock(user_id=other_account)
    other_client.joined_rooms.return_value = nio.JoinedRoomsResponse(rooms=[other_room])
    other_client.joined_members.return_value = joined_members_response(other_room, other_account, requester)
    other.client = other_client
    bot.running = other.running = True
    sync, index = runtime.agent_reply_membership_sync, runtime.agent_reply_memberships
    other.mark_sync_loop_started()
    assert sync.observer_frame_settled(other_account)
    refresh = partial(index.refresh, config, paths, partial(membership_observers, runtime.agent_bots))

    reading, release = asyncio.Event(), asyncio.Event()

    async def read_other(room_id: str) -> nio.JoinedMembersResponse:
        assert room_id == other_room
        reading.set()
        await release.wait()
        return joined_members_response(room_id, other_account, requester, new_member)

    durable = DurableSyncConfig(sliding=SlidingSyncConfig() if mode == "sliding" else None)
    call_manager = await start_call_manager(bot)
    async with _owned_session(bot, durable) as session:
        stream_id = session.stream_id
        monkeypatch.setattr(
            session.client,
            "joined_rooms",
            AsyncMock(return_value=nio.JoinedRoomsResponse(rooms=[ROOM])),
        )
        monkeypatch.setattr(
            session.client,
            "joined_members",
            AsyncMock(return_value=joined_members_response(ROOM, account, requester)),
        )
        bot.mark_sync_loop_started()
        await _consume_frame(bot, session, _reply_grant_frame(mode, "s1", account, ROOM))
        if change == "join-after-invite":
            invite = {
                "type": "m.room.member",
                "sender": requester,
                "state_key": account,
                "content": {"membership": "invite"},
            }
            frame = {"pos": "invited", "rooms": {new_room: {"membership": "invite", "invite_state": [invite]}}}
            invited = await _consume_frame(bot, session, json.dumps(frame).encode())
            assert [record.membership.current for record in invited if record.membership is not None] == ["invite"]
        assert sync.observer_frame_settled(account)
        assert await refresh() == "published"
        assert index.is_allowed(requester, ["primary"], config, paths)
        assert index.is_allowed(requester, ["other"], config, paths)
        call_manager.reset_mock()
        before_admission = Mock(wraps=bot._before_ingestion_admission)
        monkeypatch.setattr(bot, "_before_ingestion_admission", before_admission)

        other_client.joined_members.side_effect = read_other
        held = asyncio.create_task(refresh())
        try:
            await asyncio.wait_for(reading.wait(), SETTLE_TIMEOUT_SECONDS)
            if change == "restart":
                bot.invalidate_agent_reply_memberships(reason="receive_loop_ended")
                assert not bot.observes_room_members
            else:
                room_id = new_room if joining else None if change == "quiet" else ROOM
                seen = await _consume_frame(
                    bot,
                    session,
                    _reply_grant_frame(
                        mode,
                        "s2",
                        account,
                        room_id,
                        membership="leave" if change == "leave" else "join",
                        limited=change == "gap",
                        requester=requester if joining else None,
                    ),
                    history_unavailable=change == "gap",
                )
                assert [
                    (record.room_id, record.source["reason"]) for record in seen if record.kind is RecordKind.LOSS
                ] == ([] if loss_reason is None else [(room_id, loss_reason)])
                if joining:
                    assert (new_room, requester, {"membership": "join"}) in [
                        (record.room_id, record.source.get("state_key"), record.source.get("content"))
                        for record in seen
                        if record.kind is RecordKind.STATE and record.source.get("type") == "m.room.member"
                    ]
                membership = "join" if joining else "leave" if change == "leave" else None
                admissions = [call.args[0] for call in before_admission.call_args_list]
                assert [
                    (admission.room_id, admission.membership)
                    for admission in admissions
                    if admission.membership is not None
                    or admission.disposition is IngestionRecordDisposition.HISTORY_LOSS
                ] == [
                    *([(room_id, None)] if loss_reason else []),
                    *([(room_id, membership)] if membership else []),
                ]

            keeps_primary = loss_reason is None and change not in {"leave", "restart"}
            assert index.is_allowed(requester, ["primary"], config, paths) is keeps_primary
            assert index.is_allowed(requester, ["other"], config, paths)
            if joining:
                assert not index.is_current_room_member(requester, new_room, config, paths)
                assert index.grants_pending(config, joined_rooms=[], current_room_id=new_room)
            if loss_reason or change == "restart":
                call_manager.revoke_screens.assert_called_once_with(None)
            else:
                call_manager.revoke_screens.assert_not_called()
            if change == "leave":
                call_manager.on_sync_room_membership.assert_awaited_once_with(
                    joined_room_ids=set(),
                    left_room_ids={ROOM},
                )

            release.set()
            # A first Sliding window has no LOSS, but the new room still invalidates this read's old room inventory.
            assert await asyncio.wait_for(held, SETTLE_TIMEOUT_SECONDS) == (
                "published" if change == "quiet" else "voided"
            )
            assert index.is_allowed(requester, ["primary"], config, paths) is keeps_primary
            assert index.is_allowed(requester, ["other"], config, paths)
            assert index.is_allowed(new_member, ["other"], config, paths) is (change == "quiet")
        finally:
            held.cancel()
            await asyncio.gather(held, return_exceptions=True)
            await wait_for_background_tasks(timeout=SETTLE_TIMEOUT_SECONDS, owner=bot._runtime_view)

    if change == "restart":
        async with _owned_session(bot, durable) as successor:
            bot.mark_sync_loop_started()
            assert successor.stream_id == stream_id
            assert successor.cursor == "s1"
            assert not bot.observes_room_members
            seen = await _consume_frame(bot, successor, _reply_grant_frame(mode, "s2", account, None))
            assert not any(record.kind is RecordKind.LOSS for record in seen)
            assert sync.observer_frame_settled(account)
            assert not index.is_allowed(requester, ["primary"], config, paths)
            assert index.is_allowed(requester, ["other"], config, paths)


@pytest.mark.asyncio
async def test_replayed_completion_does_not_complete_the_first_sync(tmp_path: Path) -> None:
    """A restart replays a completion the stopped process admitted; only a new response proves the bot caught up.

    The same holds for a receive loop that restarts on a bot that already synced: its replay opens no observer.
    """
    bot = _agent_bot(tmp_path)
    bot.client = make_matrix_client_mock(user_id=bot.agent_user.user_id)
    handle_bot_ready = AsyncMock()
    bot.orchestrator.handle_bot_ready = handle_bot_ready
    membership_sync = bot.orchestrator.agent_reply_membership_sync
    membership_sync.observer_loop_started(bot.config, bot.matrix_id.full_id)
    marker = SyncBatch(uuid4(), 1, (), completes_sync=True)
    principal = bot.journal_principal()
    consumer = await principal.load_or_create_ingestion_consumer(new_generation=uuid4())
    await principal.bind_ingestion_stream(generation=consumer.generation, stream_id=marker.stream_id)
    account = bot.agent_user.user_id

    async def consume(session: Session) -> None:
        await _consume_one_ingestion_batch(
            session,
            principal,
            account_id=account,
            after_sync=bot._on_ingestion_frame_completion,
        )
        await wait_for_background_tasks(timeout=SETTLE_TIMEOUT_SECONDS, owner=bot._runtime_view)

    # The stopped process admitted the marker; its acknowledgement was not yet durable when it was killed.
    await _consume_one_ingestion_batch(Session(marker), principal, account_id=account)
    replayed = Session(marker)
    try:
        # The marker drains while the first new response is still outstanding.
        await consume(replayed)
        assert replayed.acked == [marker]
        assert bot.seconds_since_last_sync_activity() is not None
        assert not bot.first_sync_complete
        assert not membership_sync.observer_is_open(bot.matrix_id.full_id)
        handle_bot_ready.assert_not_awaited()

        await consume(Session(SyncBatch(marker.stream_id, 2, (), completes_sync=True)))
        assert bot.first_sync_complete
        assert membership_sync.observer_is_open(bot.matrix_id.full_id)
        handle_bot_ready.assert_awaited_once_with(bot)

        # The receive loop admitted one more completion and ended before acknowledging it; its successor replays it.
        unacknowledged = SyncBatch(marker.stream_id, 3, (), completes_sync=True)
        await _consume_one_ingestion_batch(Session(unacknowledged), principal, account_id=account)
        membership_sync.observer_loop_started(bot.config, bot.matrix_id.full_id)
        await consume(Session(unacknowledged))
        assert bot.first_sync_complete
        assert not membership_sync.observer_is_open(bot.matrix_id.full_id)

        await consume(Session(SyncBatch(marker.stream_id, 4, (), completes_sync=True)))
        assert membership_sync.observer_is_open(bot.matrix_id.full_id)
    finally:
        bot._sync_shutdown_budget = ShutdownBudget.start(0.01)
        await bot.prepare_for_sync_shutdown()
        await wait_for_background_tasks(timeout=SETTLE_TIMEOUT_SECONDS, owner=bot._runtime_view)


@pytest.mark.asyncio
@pytest.mark.parametrize("rejoined", [False, True])
async def test_repaired_gap_fences_grants_until_authoritative_refresh(
    tmp_path: Path,
    rejoined: bool,
) -> None:
    """Recovered membership closes stale grants without granting from historical joins."""
    bot = _agent_bot(tmp_path, agent_name=ROUTER_AGENT_NAME)
    bot.config.router.access = ResponderAccessConfig(members_of_rooms=["grant"])
    state = MatrixState.load(runtime_paths=bot.runtime_paths)
    state.add_room("grant", ROOM, "#grant:localhost", "Grant")
    save_matrix_state(state, bot.runtime_paths)
    sender = "@alice:localhost"
    join = {
        "type": "m.room.member",
        "event_id": "$join",
        "sender": sender,
        "state_key": sender,
        "origin_server_ts": 1,
        "content": {"membership": "join"},
    }
    leave = {**join, "event_id": "$leave", "origin_server_ts": 2, "content": {"membership": "leave"}}
    tail = {
        "type": "m.room.message",
        "event_id": "$tail",
        "sender": sender,
        "origin_server_ts": 4,
        "content": {"msgtype": "m.text", "body": "hello"},
    }
    recovered = [leave]
    if rejoined:
        recovered.append({**join, "event_id": "$rejoin", "origin_server_ts": 3})
    index = bot._runtime_view.agent_reply_memberships
    call_manager = await start_call_manager(bot)
    async with _owned_session(bot) as session:
        await _consume_frame(bot, session, _joined_frame([join]))
        client = make_matrix_client_mock(user_id=bot.agent_user.user_id)
        client.joined_rooms.return_value = nio.JoinedRoomsResponse(rooms=[ROOM])
        control = nio.RoomMember(bot.agent_user.user_id, None, None)
        member = nio.RoomMember(sender, None, None)
        client.joined_members.return_value = nio.JoinedMembersResponse(members=[control, member], room_id=ROOM)
        await refresh_memberships(index, bot.config, bot.runtime_paths, client)
        assert index.is_allowed(sender, ["grant"], bot.config, bot.runtime_paths)
        # Only an account whose receive loop has caught up observes rooms, so only its recovered events revoke.
        membership_sync = bot.orchestrator.agent_reply_membership_sync
        membership_sync.observer_loop_started(bot.config, bot.matrix_id.full_id)
        membership_sync.observer_frame_settled(bot.matrix_id.full_id)
        # Newly readable history, unlike a gap, leaves both the roster and reply grants in place.
        room = session.client.rooms[ROOM]
        assert await ensure_room_membership_synced(client, room, sender_id=sender)
        snapshot = room_membership_snapshot(room)
        assert snapshot is not None
        with session._outbound.transaction():
            session._publish_records((SyncRecord(RecordKind.ROOM_HISTORY, ROOM, {"sender": sender}),))
        await _consume_one_ingestion_batch(
            session,
            bot.journal_principal(),
            account_id=bot.matrix_id.full_id,
            before_admission=bot._before_ingestion_admission,
            after_admission=bot._after_ingestion_admission,
        )
        assert room_membership_snapshot(room) is snapshot
        assert index.is_allowed(sender, ["grant"], bot.config, bot.runtime_paths)
        client.joined_members.reset_mock()
        frame = {
            "next_batch": "next2",
            "rooms": {
                "join": {
                    ROOM: {
                        "state": {"events": []},
                        "timeline": {
                            "limited": True,
                            "prev_batch": "boundary",
                            "events": [tail],
                        },
                    },
                },
            },
        }
        seen = await _consume_frame(bot, session, json.dumps(frame).encode(), recovered=[*recovered, tail])
        assert not index.is_allowed(sender, ["grant"], bot.config, bot.runtime_paths)
        assert not any(record.kind is RecordKind.LOSS for record in seen)
        assert [record.provenance for record in seen if record.source.get("event_id") == "$leave"] == [
            nio.TimelineEventProvenance.RECOVERED,
        ]
        await wait_for_background_tasks(timeout=SETTLE_TIMEOUT_SECONDS, owner=bot._runtime_view)
        assert [call.args for call in call_manager.revoke_screens.call_args_list] == [(ROOM,)] * len(recovered)
        call_manager.revoke_reply_authorization.assert_awaited()
        client.joined_members.return_value = nio.JoinedMembersResponse(
            members=[control, member] if rejoined else [control],
            room_id=ROOM,
        )
        await bot.orchestrator.agent_reply_membership_sync.refresh_if_needed(
            bot.config,
            lambda: refresh_memberships(index, bot.config, bot.runtime_paths, client),
        )
        assert client.joined_members.await_count == 1
        assert index.is_allowed(sender, ["grant"], bot.config, bot.runtime_paths) is rejoined


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [403, 429, 503])
async def test_failed_durable_join_retains_pending_invitation(
    tmp_path: Path,
    status: int,
) -> None:
    """An ambiguous HTTP failure must retain the invitation."""
    config, bot, room, event = _live_invite_scenario(tmp_path)
    bot.change_local_membership = AgentBot.change_local_membership.__get__(bot)
    bot._room_lifecycle.deps = replace(bot._room_lifecycle.deps, change_membership=bot.change_local_membership)
    async with _owned_session(bot) as session:
        bot.client.invited_rooms[room.room_id] = room
        session._transport.request = AsyncMock(side_effect=HttpError(status))
        with pytest.raises(RuntimeError, match="Failed to join invited room"):
            await _handle_invite(bot, room, event)
        assert room.room_id in _pending_room_invites(config, _INVITEE)


@pytest.mark.asyncio
@pytest.mark.parametrize("wait_at", ["lock", "producer", "admission"])
@pytest.mark.parametrize("replacement", [None, "@disallowed:localhost"])
async def test_invite_authorization_is_rechecked_after_membership_waits(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    wait_at: str,
    replacement: str | None,
) -> None:
    """A queued join cannot use an invitation withdrawn or replaced while it waited."""
    config, bot, room, event = _live_invite_scenario(tmp_path)
    assert room.inviter is not None
    config.agents[_INVITEE].accept_invites = [room.inviter]
    reached = asyncio.Event()
    release = asyncio.Event()

    async def change(
        room_id: str,
        target: str,
        *,
        is_authorized: Callable[[], bool] | None = None,
        on_http_error: Callable[[HttpError], None] | None = None,
    ) -> bool:
        if wait_at == "lock":
            reached.set()
        return await AgentBot.change_local_membership(
            bot,
            room_id,
            target,
            is_authorized=is_authorized,
            on_http_error=on_http_error,
        )

    bot._room_lifecycle.deps = replace(bot._room_lifecycle.deps, change_membership=change)
    async with _owned_session(bot) as session:
        bot.client.invited_rooms[room.room_id] = room
        request = AsyncMock(return_value=b"{}")
        session._transport.request = request
        if wait_at == "lock":
            await bot._local_membership_lock.acquire()
        else:

            async def wait_for_release() -> None:
                reached.set()
                await release.wait()

            waiting = "wait_for_membership_idle" if wait_at == "producer" else "next_batch"
            monkeypatch.setattr(session, waiting, wait_for_release)
        task = asyncio.create_task(_handle_invite(bot, room, event))
        try:
            await asyncio.wait_for(reached.wait(), SETTLE_TIMEOUT_SECONDS)
            if replacement is None:
                bot.client.invited_rooms.pop(room.room_id)
            else:
                room.inviter = replacement
            if wait_at == "lock":
                bot._local_membership_lock.release()
            release.set()
            await asyncio.wait_for(task, SETTLE_TIMEOUT_SECONDS)
            request.assert_not_awaited()
            assert room.room_id not in bot._room_lifecycle.invited_room_ids()
        finally:
            release.set()
            if bot._local_membership_lock.locked():
                bot._local_membership_lock.release()
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
@pytest.mark.parametrize("failure_at", ["persistence", "room_setup"])
@pytest.mark.parametrize("policy_allows_recovery", [True, False])
async def test_joined_invitation_recovers_without_an_invite_cache(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    failure_at: str,
    policy_allows_recovery: bool,
) -> None:
    """An accepted join survives unfinished app work and startup room cleanup."""
    config, bot, room, event = _live_invite_scenario(tmp_path)
    bot._room_lifecycle.deps = replace(
        bot._room_lifecycle.deps,
        change_membership=AgentBot.change_local_membership.__get__(bot),
    )
    failure = OSError("interrupted invitation completion")
    if failure_at == "persistence":
        monkeypatch.setattr(bot._room_lifecycle, "_remember_invited_room", AsyncMock(side_effect=failure))
    else:
        monkeypatch.setattr(bot._room_lifecycle, "_room_joined", AsyncMock(side_effect=failure))
    monkeypatch.setattr(bot, "_on_ingestion_frame_completion", AsyncMock())
    async with _owned_session(bot) as session, _syncing(bot, session):
        bot.client.invited_rooms[room.room_id] = room
        with pytest.raises(OSError, match="interrupted invitation completion"):
            await _handle_invite(bot, room, event)
        assert room.room_id in bot.client.rooms
        assert room.room_id not in bot.client.invited_rooms

    config.agents[_INVITEE].accept_invites = policy_allows_recovery
    bot._room_lifecycle = BotRoomLifecycle(bot._room_lifecycle.deps)
    room_setup = AsyncMock()
    monkeypatch.setattr(bot._room_lifecycle, "_room_joined", room_setup)
    monkeypatch.setattr("mindroom.bot_room_lifecycle.get_joined_rooms", AsyncMock(return_value=[room.room_id]))
    async with _owned_session(bot) as session:
        request = AsyncMock()
        session._transport.request = request
        assert room.room_id in bot.client.rooms
        assert room.room_id not in bot.client.invited_rooms
        # Startup computes cleanup before the invitation's room setup runs.
        assert (await bot._room_lifecycle._room_cleanup_plan(None))[0] == (
            [] if policy_allows_recovery else [room.room_id]
        )
        room_setup.assert_not_awaited()
        await bot._room_lifecycle.reconcile_pending_invites()
        assert (room.room_id in bot._room_lifecycle.invited_room_ids()) is policy_allows_recovery
        assert room_setup.await_count == int(policy_allows_recovery)
        assert (room.room_id not in _pending_room_invites(config, _INVITEE)) is policy_allows_recovery
        request.assert_not_awaited()


@pytest.mark.asyncio
async def test_invite_completion_keeps_a_replacement_pending_inviter(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Finishing one invitation's room setup must not erase a later invitation's durable work."""
    config, bot, room, event = _live_invite_scenario(tmp_path)
    bot._room_lifecycle.deps = replace(
        bot._room_lifecycle.deps,
        change_membership=AgentBot.change_local_membership.__get__(bot),
    )
    replacement = "@replacement:localhost"

    async def room_setup(_room_id: str) -> None:
        await bot._room_lifecycle._record_pending_room_invite(room.room_id, replacement)

    monkeypatch.setattr(bot._room_lifecycle, "_room_joined", room_setup)
    monkeypatch.setattr(bot, "_on_ingestion_frame_completion", AsyncMock())
    async with _owned_session(bot) as session, _syncing(bot, session):
        bot.client.invited_rooms[room.room_id] = room
        await _handle_invite(bot, room, event)
        assert _pending_room_invites(config, _INVITEE) == {room.room_id: replacement}


@pytest.mark.asyncio
async def test_malformed_message_does_not_block_following_valid_message(tmp_path: Path) -> None:
    """An ordinary malformed payload must not poison durable batch replay."""
    bot = _agent_bot(tmp_path)
    async with _owned_session(bot) as session:
        await _consume_frame(
            bot,
            session,
            _joined_frame(
                [
                    {
                        "type": "m.room.message",
                        "event_id": "$bad",
                        "sender": "@alice:example.org",
                        "origin_server_ts": 100,
                        "content": {"msgtype": "m.image", "body": "missing URL"},
                    },
                    {
                        "type": "m.room.message",
                        "event_id": "$good",
                        "sender": "@alice:example.org",
                        "origin_server_ts": 101,
                        "content": {"msgtype": "m.text", "body": "hello"},
                    },
                ],
            ),
        )
        assert await bot.journal_principal().load_event("$bad") is None
        assert await bot.journal_principal().load_event("$good") is not None
    async with _owned_session(bot) as session:
        assert await session.next_batch() is None


@pytest.mark.asyncio
@pytest.mark.parametrize("process_shutdown", [False, True], ids=["source-quiesce", "process-shutdown"])
@pytest.mark.parametrize("projection_recovers", [False, True], ids=["unavailable", "recovered"])
async def test_quiesce_retains_projection_ownership_until_drain_or_timeout(  # noqa: PLR0915
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    process_shutdown: bool,
    projection_recovers: bool,
) -> None:
    """Projection shutdown retains the source until it drains or the bounded owner cancels it."""
    monkeypatch.setattr("mindroom.bot.SYNC_SHUTDOWN_PREPARATION_TIMEOUT_SECONDS", 0.05)
    bot = _agent_bot(tmp_path)
    principal = bot.journal_principal()
    account = bot.agent_user.user_id
    await admit(principal, "$turn", sender="@alice:example.org")
    await admit(
        principal,
        "$prompt",
        sender=account,
        content=interactive_prompt("Old?", "old", source_event_id="$turn"),
    )
    edit = interactive_edit("$prompt", "New?", "new", source_event_id="$turn")
    await principal.enqueue_matrix_delivery(
        delivery_id="$edit",
        stage=DeliveryStage.FINAL,
        room_id=ROOM,
        thread_id=None,
        payload=edit,
        edits_event_id="$prompt",
    )
    await principal.claim_matrix_delivery(delivery_id="$edit", stage=DeliveryStage.FINAL)
    async with _owned_session(bot) as session:
        with session._store.transaction():
            session._store.publish(
                (
                    SyncRecord(
                        RecordKind.TIMELINE,
                        ROOM,
                        {
                            "type": "m.reaction",
                            "event_id": "$reaction",
                            "sender": "@alice:example.org",
                            "origin_server_ts": 3000,
                            "content": {
                                "m.relates_to": {"rel_type": "m.annotation", "event_id": "$prompt", "key": "1"},
                            },
                        },
                        provenance=nio.TimelineEventProvenance.RECOVERED,
                    ),
                ),
            )
        recovery_attempted = asyncio.Event()
        release_recovery = asyncio.Event()
        skip_crypto_maintenance(session)

        async def recover_projection() -> bool:
            recovery_attempted.set()
            await release_recovery.wait()
            if projection_recovers:
                await principal.acknowledge_matrix_delivery(
                    delivery_id="$edit",
                    stage=DeliveryStage.FINAL,
                    event_id="$edit-event",
                    delivered_projections=(projection("$edit-event", sender=account, ts=2500, content=edit),),
                )
            return projection_recovers

        monkeypatch.setattr(bot, "_recover_unacknowledged_matrix_deliveries", recover_projection)
        sync = asyncio.create_task(bot.sync_forever())
        try:
            await asyncio.wait_for(recovery_attempted.wait(), timeout=SETTLE_TIMEOUT_SECONDS)
            source = session._running
            assert source is not None
            if process_shutdown:
                bot.begin_process_shutdown()
            quiescing = asyncio.create_task(bot.quiesce_matrix_ingestion())
            await asyncio.sleep(0)
            release_recovery.set()
            # With no recovery, quiesce must return on the patched budget, not the 5s default.
            await asyncio.wait_for(quiescing, timeout=1)
            if projection_recovers:
                await asyncio.wait_for(sync, timeout=SETTLE_TIMEOUT_SECONDS)
                assert not source.cancelled()
                assert await session.next_batch() is None
                assert await principal.load_event("$reaction") is not None
            else:
                assert not source.done()
                assert not sync.done()
        finally:
            release_recovery.set()
            bot._runtime_view.begin_draining()
            bot._delivery_recovery_wake.set()
            sync.cancel()
            await asyncio.gather(sync, return_exceptions=True)
            if bot._delivery_recovery_task is not None:
                await asyncio.gather(bot._delivery_recovery_task, return_exceptions=True)
    async with _owned_session(bot) as session:
        retained = await session.next_batch()
        if projection_recovers:
            assert retained is None
        else:
            assert retained is not None
            assert retained.records[0].source["event_id"] == "$reaction"
            assert await principal.load_event("$reaction") is None


@pytest.mark.asyncio
@pytest.mark.parametrize("saved_token", [None, "previous-sync"])
@pytest.mark.parametrize("legacy_journal", [False, True])
async def test_upgrade_keeps_old_history_silent_and_preserves_crypto(
    tmp_path: Path,
    saved_token: str | None,
    legacy_journal: bool,
) -> None:
    """Automatic upgrade preserves keys and never turns historical input into work."""
    if legacy_journal:
        tracking = tmp_path / "tracking"
        tracking.mkdir()
        with closing(sqlite3.connect(tracking / "event_journal.db")) as connection:
            connection.executescript((Path(__file__).parent / "fixtures" / "pre_nio1_journal.sql").read_text())
            connection.executescript("""
                INSERT INTO journal_identity VALUES (TRUE, 'old-journal');
                INSERT INTO journal_events (
                    principal_id, event_id, room_id, thread_id, kind, sender, origin_server_ts,
                    source_json, membership_epoch, state
                ) VALUES ('code@@mindroom_code:localhost', '$old-request', '!room:example.org', '',
                          'message', '@alice:example.org', 100, '{}', 9, 'pending');
                INSERT INTO room_membership VALUES ('code@@mindroom_code:localhost', '!room:example.org', 9, 0, 1);
            """)
        (tracking / "event_journal_binding.json").write_text(
            '{"generation":"old-journal","database":"sqlite tracking/event_journal.db"}',
        )
    bot = _agent_bot(tmp_path)
    principal = bot.journal_principal()
    legacy = legacy_default_store_client(
        "https://localhost",
        bot.agent_user.user_id,
        "DEVICE",
        "token",
        bot.runtime_paths,
    )
    assert legacy.olm is not None
    identity_keys = legacy.olm.account.identity_keys
    assert legacy.store is not None
    if saved_token is not None:
        legacy.store.save_sync_token(saved_token)
    await legacy.close()
    legacy.store.database.close()

    def frame(event_id: str, token: str) -> bytes:
        body = json.loads(
            _joined_frame(
                [
                    {
                        "type": "m.room.message",
                        "event_id": event_id,
                        "sender": "@alice:example.org",
                        "origin_server_ts": 100,
                        "content": {"msgtype": "m.text", "body": "Please answer this request"},
                    },
                ],
            ),
        )
        body["next_batch"] = token
        return json.dumps(body).encode()

    async with _owned_session(bot) as session:
        assert bot.client is not None
        assert bot.client.olm is not None
        assert bot.client.olm.account.identity_keys == identity_keys
        await _consume_frame(bot, session, frame("$old-request", "baseline"))
        assert await principal.load_event("$old-request") is not None
        assert not await principal.pending()
        await _consume_frame(bot, session, frame("$new-request", "live"))
        assert [event.event_id for event in await principal.pending()] == ["$new-request"]
        await principal.settle("$new-request")

    # The process restarts: its runtime closes the journal every bot borrowed, and the next runtime reopens it.
    opened_journal = cast("ReadyRuntime", bot.orchestrator)._open_journal
    assert opened_journal is not None
    await opened_journal.close()
    bot = _agent_bot(tmp_path)
    principal = bot.journal_principal()
    async with _owned_session(bot) as session:
        await _consume_frame(bot, session, frame("$old-request", "history-repeated"))
        assert not await principal.pending()
        await _consume_frame(bot, session, frame("$new-request", "duplicate"))
        assert not await principal.pending()
        await _consume_frame(bot, session, frame("$after-restart", "after-restart"))
        assert [event.event_id for event in await principal.pending()] == ["$after-restart"]
        assert await session.next_batch() is None


@pytest.mark.asyncio
async def test_startup_cleanup_leaves_room_before_first_membership_observation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Unknown producer state cannot certify that a server-joined room was left."""
    bot = _agent_bot(tmp_path)
    principal = bot.journal_principal()
    bot._room_lifecycle.deps = replace(
        bot._room_lifecycle.deps,
        change_membership=AgentBot.change_local_membership.__get__(bot),
    )
    monkeypatch.setattr("mindroom.matrix.rooms.is_dm_room", AsyncMock(return_value=False))
    first_poll = asyncio.Event()
    leave_requests: list[str] = []

    async def request(_method: str, path: str, *_args: object, **_kwargs: object) -> bytes:
        if "/sync" in path:
            first_poll.set()
            await asyncio.Event().wait()
        assert path.partition("?")[0].endswith("/leave")
        leave_requests.append(path)
        return b"{}"

    async with _owned_session(bot) as session:
        assert bot.client is not None
        monkeypatch.setattr(bot.client, "joined_rooms", AsyncMock(return_value=nio.JoinedRoomsResponse(rooms=[ROOM])))
        session._transport.request = request
        skip_crypto_maintenance(session)
        runner = asyncio.create_task(session.run())
        try:
            await asyncio.wait_for(first_poll.wait(), timeout=SETTLE_TIMEOUT_SECONDS)
            await asyncio.wait_for(bot._room_lifecycle.leave_unconfigured_rooms(), timeout=SETTLE_TIMEOUT_SECONDS)
            assert len(leave_requests) == 1
            facts = await _consume_one_ingestion_batch(session, principal, account_id=bot.agent_user.user_id)
            assert facts is not None
            assert await membership_position(principal, ROOM) == RoomMembershipPosition("leave", 0)
            assert await principal.ingestion_membership_position(ROOM) == RoomMembershipPosition("leave", 0)
        finally:
            runner.cancel()
            await asyncio.gather(runner, return_exceptions=True)


async def _retain_membership_before_admission(bot: AgentBot, retained: str) -> None:
    """Stop a real source after committing membership but before app admission."""
    principal = bot.journal_principal()
    async with _owned_session(bot) as session:
        frame = json.loads(_joined_frame([]))
        if retained == "leave":
            await _consume_frame(bot, session, _joined_frame([]))
            frame["rooms"]["leave"] = frame["rooms"].pop("join")
            frame["next_batch"] = "departed"
        session._transport.request = AsyncMock(return_value=json.dumps(frame).encode())
        skip_crypto_maintenance(session)
        runner = asyncio.create_task(session.run())
        try:
            await asyncio.wait_for(session.wait_for_work(), timeout=SETTLE_TIMEOUT_SECONDS)
            assert await principal.ingestion_membership_position(ROOM) == (
                RoomMembershipPosition("join", 0) if retained == "leave" else None
            )
        finally:
            runner.cancel()
            await asyncio.gather(runner, return_exceptions=True)


@pytest.mark.asyncio
async def test_entity_removal_leaves_with_retained_input_before_closing_stores(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Removal keeps the real source and pump available until the leave finishes."""
    bot = _agent_bot(tmp_path)
    await _retain_membership_before_admission(bot, "join")
    bot._room_lifecycle.deps = replace(
        bot._room_lifecycle.deps,
        change_membership=AgentBot.change_local_membership.__get__(bot),
    )
    monkeypatch.setattr("mindroom.matrix.rooms.is_dm_room", AsyncMock(return_value=False))
    monkeypatch.setattr(bot, "_on_ingestion_frame_completion", AsyncMock())
    leaves: list[str] = []

    async def request(_method: str, path: str, *_args: object, **_kwargs: object) -> bytes:
        if "/sync" in path:
            await asyncio.Event().wait()
        assert path.partition("?")[0].endswith("/leave")
        leaves.append(path)
        return b"{}"

    async with _owned_session(bot) as session:
        assert bot.client is not None
        monkeypatch.setattr(bot.client, "joined_rooms", AsyncMock(return_value=nio.JoinedRoomsResponse(rooms=[ROOM])))
        assert ROOM in bot.client.rooms
        # The room's settings are read as the client, not through the transport, before an event of it is handled.
        no_setting = nio.RoomGetStateEventError("Not found", "M_NOT_FOUND")
        monkeypatch.setattr(bot.client, "room_get_state_event", AsyncMock(return_value=no_setting))
        session._transport.request = request
        skip_crypto_maintenance(session)
        orchestrator = cast("ReadyRuntime", bot.orchestrator)
        monkeypatch.setattr(
            orchestrator._approval_recovery,
            "reconcile_removed_entities",
            AsyncMock(return_value=set()),
        )
        # Failing the removed agent's schedules reads room state this transport does not serve.
        monkeypatch.setattr(orchestrator.scheduled_tasks, "fail_removed", AsyncMock())
        sync_tasks: list[asyncio.Task[object]] = []

        async def run_source(source_bot: AgentBot, *, on_session_poisoned: object = None) -> None:
            del on_session_poisoned
            task = asyncio.current_task()
            assert task is not None
            sync_tasks.append(task)
            await source_bot.sync_forever()

        monkeypatch.setattr(entity_fleet, "sync_forever_with_restart", run_source)
        orchestrator.fleet.start_sync([bot])
        try:
            await asyncio.wait_for(orchestrator.fleet.remove({bot.agent_name}), timeout=SETTLE_TIMEOUT_SECONDS)
            assert len(leaves) == 1
            assert bot.agent_name not in orchestrator.agent_bots
            assert [task.done() for task in sync_tasks] == [True]
        finally:
            for task in sync_tasks:
                task.cancel()
            await asyncio.gather(*sync_tasks, return_exceptions=True)
    # Sending the request is not enough: the leave must settle before removal closes the store.
    async with _owned_session(bot) as session:
        assert ROOM not in session.client.rooms


@pytest.mark.asyncio
async def test_a_setting_event_in_the_sync_that_shows_the_bot_left_is_not_taken(tmp_path: Path) -> None:
    """A room's last sync can hold an older setting event before the bot's own leave.

    The source hands the setting on before the journal has the leave, when only its client knows the bot left. The
    bot takes no setting then and does not read the room, which it would see as it left it.
    """
    bot = _agent_bot(tmp_path)
    set_room_model_override(bot.runtime_paths, room_id=ROOM, model_name="new")
    user_id = bot.agent_user.user_id
    older = {
        "type": ROOM_SETTINGS_EVENT_TYPE,
        "state_key": "model",
        "event_id": "$older",
        "sender": "@admin:localhost",
        "origin_server_ts": 1,
        "content": {"value": "old"},
    }
    leave = {
        "type": "m.room.member",
        "state_key": user_id,
        "event_id": "$leave",
        "sender": user_id,
        "origin_server_ts": 2,
        "content": {"membership": "leave"},
    }
    left = {"state": {"events": []}, "timeline": {"limited": False, "events": [older, leave]}}
    last_sync = json.dumps({"next_batch": "left", "rooms": {"leave": {ROOM: left}}}).encode()
    async with _owned_session(bot) as session:
        assert bot.client is not None
        bot.client.add_event_callback(bot._on_room_state_event, nio.UnknownEvent)
        as_it_left = nio.RoomGetStateEventResponse({"value": "old"}, ROOM_SETTINGS_EVENT_TYPE, "model", ROOM)
        bot.client.room_get_state_event = AsyncMock(return_value=as_it_left)
        await _consume_frame(bot, session, _joined_frame([]))

        await _consume_frame(bot, session, last_sync)
        await wait_for_background_tasks(timeout=SETTLE_TIMEOUT_SECONDS, owner=bot._runtime_view)

        assert await bot.journal_principal().ingestion_membership_position(ROOM) == RoomMembershipPosition("leave", 1)
        bot.client.room_get_state_event.assert_not_awaited()
    assert resolve_room_setting(MODEL, bot.runtime_paths, ROOM) == "new"


@pytest.mark.asyncio
async def test_removal_cleanup_bounds_wait_for_stopped_ingestion(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Unrecoverable retained input must not leave removal waiting forever."""
    bot = _agent_bot(tmp_path)
    await _retain_membership_before_admission(bot, "join")
    bot.change_local_membership = AgentBot.change_local_membership.__get__(bot)
    bot._room_lifecycle.deps = replace(bot._room_lifecycle.deps, change_membership=bot.change_local_membership)
    monkeypatch.setattr("mindroom.matrix.rooms.is_dm_room", AsyncMock(return_value=False))
    async with _owned_session(bot) as session:
        assert bot.client is not None
        monkeypatch.setattr(bot.client, "joined_rooms", AsyncMock(return_value=nio.JoinedRoomsResponse(rooms=[ROOM])))
        session._transport.request = AsyncMock()
        cleanup = asyncio.create_task(bot.leave_rooms())
        try:
            done, _pending = await asyncio.wait([cleanup], timeout=5.5)
            assert cleanup in done, "room cleanup waited forever for a stopped admission pump"
            await cleanup
            session._transport.request.assert_not_awaited()
            assert await session.next_batch() is not None
        finally:
            for task in asyncio.all_tasks():
                if task.get_name() == "matrix_leave_room":
                    task.cancel()
            cleanup.cancel()
            await asyncio.gather(cleanup, return_exceptions=True)


@pytest.mark.asyncio
@pytest.mark.parametrize("target", ["join", "leave"])
@pytest.mark.parametrize("retained", ["join", "leave"])
async def test_startup_reconciles_membership_saved_before_application_admission(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    target: str,
    retained: str,
) -> None:
    """Restarted room maintenance must wait for retained producer membership."""
    bot = _agent_bot(tmp_path)
    principal = bot.journal_principal()
    await _retain_membership_before_admission(bot, retained)
    bot.rooms = [ROOM] if target == "join" else []
    configured_setup = AsyncMock()
    bot._room_lifecycle.deps = replace(
        bot._room_lifecycle.deps,
        change_membership=AgentBot.change_local_membership.__get__(bot),
        on_configured_room_joined=configured_setup,
    )
    monkeypatch.setattr("mindroom.matrix.rooms.is_dm_room", AsyncMock(return_value=False))
    monkeypatch.setattr(bot, "_on_ingestion_frame_completion", AsyncMock())
    position_read = asyncio.Event()
    read_position = type(principal).ingestion_membership_position

    async def observe_position(store: PrincipalStore, room_id: str) -> RoomMembershipPosition | None:
        position = await read_position(store, room_id)
        position_read.set()
        return position

    monkeypatch.setattr(type(principal), "ingestion_membership_position", observe_position)

    async with _owned_session(bot) as session:
        assert bot.client is not None
        monkeypatch.setattr(bot.client, "joined_rooms", AsyncMock(return_value=nio.JoinedRoomsResponse(rooms=[ROOM])))
        maintenance = asyncio.create_task(bot.ensure_rooms())
        try:
            await asyncio.wait_for(position_read.wait(), timeout=SETTLE_TIMEOUT_SECONDS)
            async with _syncing(bot, session) as membership_requests:
                await asyncio.wait_for(maintenance, timeout=SETTLE_TIMEOUT_SECONDS)
            if target == "join":
                configured_setup.assert_awaited_once_with(ROOM)
            else:
                configured_setup.assert_not_awaited()
            assert membership_requests == ([target] if target != retained else [])
        finally:
            maintenance.cancel()
            await asyncio.gather(maintenance, return_exceptions=True)


def _welcoming_router(tmp_path: Path) -> tuple[AgentBot, list[bool]]:
    """Build a router configured for `ROOM` whose real room-setup joins record each startup welcome's outcome."""
    bot = _agent_bot(tmp_path, agent_name=ROUTER_AGENT_NAME)
    bot.rooms = [ROOM]
    welcomed: list[bool] = []

    async def welcome(room_id: str) -> None:
        welcomed.append(await bot._room_lifecycle.send_welcome_message_if_empty(room_id))

    bot._room_lifecycle.deps = replace(
        bot._room_lifecycle.deps,
        change_membership=AgentBot.change_local_membership.__get__(bot),
        on_configured_room_joined=welcome,
    )
    return bot, welcomed


def _empty_listed_room(client: nio.AsyncClient, monkeypatch: pytest.MonkeyPatch) -> AsyncMock:
    """Let Matrix list `ROOM` as joined and empty, and return the HTTP send that records the welcome."""
    monkeypatch.setattr(client, "joined_rooms", AsyncMock(return_value=nio.JoinedRoomsResponse(rooms=[ROOM])))
    monkeypatch.setattr(
        client,
        "room_messages",
        AsyncMock(return_value=nio.RoomMessagesResponse(room_id=ROOM, chunk=[], start="", end=None)),
    )
    http_send = AsyncMock(return_value=nio.RoomSendResponse(event_id="$welcome", room_id=ROOM))
    monkeypatch.setattr(client, "_send", http_send)
    return http_send


@pytest.mark.asyncio
@pytest.mark.parametrize("ordering", ["join_after_first_sync", "join_before_first_sync", "joined_before_startup"])
async def test_startup_welcome_reaches_matrix_once_nio_accepts_sends_to_the_room(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    ordering: str,
) -> None:
    """Nio refuses plaintext into a joined room until a sync delivers its complete state, so the welcome waits for it.

    The router created the room, so Matrix lists it before the startup pass. The pass joins it after or before the
    router's first sync, or finds it already joined from an incremental sync. A first sync under the production filter
    and an incremental sync both leave the room's state incomplete until nio's next full-state sync.
    """
    bot, welcomed = _welcoming_router(tmp_path)
    frames = {
        "join_after_first_sync": [json.dumps({"next_batch": "initial"}).encode()],
        "join_before_first_sync": [],
        "joined_before_startup": [json.dumps({"next_batch": "initial"}).encode(), _rooms_frame("joined", [ROOM])],
    }[ordering]
    synced = asyncio.Semaphore(0)
    monkeypatch.setattr(bot, "_on_ingestion_frame_completion", AsyncMock(side_effect=lambda _new: synced.release()))
    config = DurableSyncConfig(sync_filter=bot_module._SYNC_FILTER) if ordering == "join_before_first_sync" else None
    async with _owned_session(bot, config) as session:
        assert bot.client is not None
        http_send = _empty_listed_room(bot.client, monkeypatch)
        # The room's complete state arrives only once the startup pass waits for it.
        waiting = asyncio.Event()
        wait_for_room_ready = session.wait_for_room_ready

        async def observe_wait(room_id: str) -> bool:
            waiting.set()
            return await wait_for_room_ready(room_id)

        monkeypatch.setattr(session, "wait_for_room_ready", observe_wait)
        async with _syncing(bot, session, *frames, joined=[ROOM], complete_state=waiting) as memberships:
            for _ in frames:
                await asyncio.wait_for(synced.acquire(), timeout=SETTLE_TIMEOUT_SECONDS)
            await asyncio.wait_for(bot._room_lifecycle.join_configured_rooms(), timeout=SETTLE_TIMEOUT_SECONDS)

    assert memberships == ([] if ordering == "joined_before_startup" else ["join"])
    assert welcomed == [True]
    response_class, _method, _path, content, response_data = http_send.await_args_list[0].args
    assert (response_class, response_data) == (nio.RoomSendResponse, (ROOM,))
    assert "Welcome to MindRoom" in content


def _sliding_homeserver(
    user_id: str,
    joined: list[str],
    *,
    listed_once: Iterable[str] = (),
    delivered_with: list[set[str]] | None = None,
    subscribed: asyncio.Event | None = None,
    release: asyncio.Event | None = None,
) -> Callable[..., Awaitable[bytes]]:
    """Answer Sliding Sync as a server whose room list reaches no room: only subscriptions deliver a room's state.

    A fresh connection answers with each subscribed room in `joined`, and `delivered_with` records the whole
    subscription set of each such answer. The first answer also reports the `listed_once` rooms joined in a window
    that is not initial, which leaves their state unestablished, as for a room leaving the list. Once `subscribed`
    is given, it is set when a request subscribes a joined room, and that answer waits for `release`.
    """
    positions = 0
    unlisted = list(listed_once)

    async def request(_method: str, path: str, body: str | None = None, *_args: object, **_kwargs: object) -> bytes:
        nonlocal positions
        if "/messages?" in path:
            query = parse_qs(urlparse(path).query)
            return json.dumps({"start": query["from"][0], "end": None, "chunk": []}).encode()
        if "/join/" in path:
            joined.append(unquote(path.partition("/join/")[2].partition("?")[0]))
            return json.dumps({"room_id": joined[-1]}).encode()
        assert "/sync" in path
        if "pos" in parse_qs(urlparse(path).query):
            await asyncio.Event().wait()
        subscriptions = set(json.loads(body or "{}").get("room_subscriptions", {}))
        room_ids = [room_id for room_id in subscriptions if room_id in joined]
        if room_ids and delivered_with is not None:
            delivered_with.append(subscriptions)
        if room_ids and subscribed is not None:
            subscribed.set()
            if release is not None:
                await release.wait()
        positions += 1
        own_join = {
            "type": "m.room.member",
            "event_id": "$own-join",
            "sender": user_id,
            "state_key": user_id,
            "origin_server_ts": 1,
            "content": {"membership": "join"},
        }
        rooms = {
            room_id: {
                "initial": True,
                "membership": "join",
                "prev_batch": f"start-{positions}",
                "timeline": [],
                "required_state": [own_join],
            }
            for room_id in room_ids
        }
        rooms.update(
            (room_id, {"initial": False, "membership": "join", "timeline": [], "required_state": [own_join]})
            for room_id in unlisted
        )
        unlisted.clear()
        return json.dumps({"pos": f"p{positions}", "rooms": rooms}).encode()

    return request


@asynccontextmanager
async def _sliding_bot_syncing(
    bot: AgentBot,
    monkeypatch: pytest.MonkeyPatch,
    request: Callable[..., Awaitable[bytes]],
) -> AsyncIterator[nio.AsyncClient]:
    """Run a Sliding source whose subscriptions start empty, as if every room were created after it opened."""
    bot.config.matrix_sync = MatrixSyncConfig.model_construct(mode="sliding", sliding_timeline_limit=5)
    synced = asyncio.Event()
    monkeypatch.setattr(bot, "_on_ingestion_frame_completion", AsyncMock(side_effect=lambda _new: synced.set()))
    async with _owned_session(bot, DurableSyncConfig(sliding=SlidingSyncConfig())) as session:
        client = bot.client
        assert client is not None
        session._transport.request = request
        skip_crypto_maintenance(session)
        sync = asyncio.create_task(bot.sync_forever())
        try:
            await asyncio.wait_for(synced.wait(), timeout=SETTLE_TIMEOUT_SECONDS)
            yield client
        finally:
            sync.cancel()
            await asyncio.gather(sync, return_exceptions=True)


@pytest.mark.asyncio
async def test_sliding_startup_welcome_reaches_a_joined_room_outside_discovery(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Sliding Sync sends a room's state only through its room list or a subscription, so a join subscribes the room.

    The router's room list never reaches the room it created, and its subscriptions were set before the room
    existed, so the room's state arrives only once the join subscribes it.
    """
    bot, welcomed = _welcoming_router(tmp_path)
    joined: list[str] = []
    async with _sliding_bot_syncing(bot, monkeypatch, _sliding_homeserver(bot.agent_user.user_id, joined)) as client:
        http_send = _empty_listed_room(client, monkeypatch)
        await asyncio.wait_for(bot._room_lifecycle.join_configured_rooms(), timeout=SETTLE_TIMEOUT_SECONDS)

    assert joined == [ROOM]
    assert welcomed == [True]
    assert "Welcome to MindRoom" in http_send.await_args_list[0].args[3]


@pytest.mark.asyncio
async def test_sliding_join_of_an_unconfigured_room_keeps_it_subscribed_until_nio_can_send(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An invited or personal room is not configured, and room setup's own subscription refresh must not drop it first."""
    bot = _agent_bot(tmp_path)
    configured = "!configured:localhost"
    bot.rooms = [configured]
    monkeypatch.setattr(bot._room_lifecycle, "join_configured_rooms", AsyncMock(return_value=(set(), set())))
    monkeypatch.setattr(bot._room_lifecycle, "leave_unconfigured_rooms", AsyncMock(return_value=set()))
    joined: list[str] = []
    delivered_with: list[set[str]] = []
    subscribed = asyncio.Event()
    release = asyncio.Event()
    request = _sliding_homeserver(
        bot.agent_user.user_id,
        joined,
        delivered_with=delivered_with,
        subscribed=subscribed,
        release=release,
    )
    async with _sliding_bot_syncing(bot, monkeypatch, request):
        join = asyncio.create_task(AgentBot.change_local_membership(bot, ROOM, "join"))
        try:
            await asyncio.wait_for(subscribed.wait(), timeout=SETTLE_TIMEOUT_SECONDS)
            # Room setup's refresh finishes while the join still waits for the room's state, and keeps the room.
            await asyncio.wait_for(bot.ensure_rooms(), timeout=SETTLE_TIMEOUT_SECONDS)
            release.set()
            assert await asyncio.wait_for(join, timeout=SETTLE_TIMEOUT_SECONDS) is True
            # Once nio can send to the joined room, room setup's refresh no longer subscribes it.
            await bot.ensure_rooms()
            session = bot._ingestion_session
            assert session is not None
            assert session._sliding is not None
            assert set(session._sliding.config.room_subscriptions) == {configured}
        finally:
            join.cancel()
            await asyncio.gather(join, return_exceptions=True)

    assert joined == [ROOM]
    # The configured room stays subscribed while the joined room's state is on its way.
    assert delivered_with == [{configured, ROOM}]


@pytest.mark.asyncio
async def test_sliding_reported_join_outside_the_list_subscribes_the_room_nio_cannot_send_to(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A room nio reports joined but without its state, outside the room list, gets its state through a subscription.

    That is a saved invited or personal room after a restart: no join is sent, and without the subscription its
    room setup would wait on every start.
    """
    bot = _agent_bot(tmp_path)
    bot.rooms = []
    joined = [ROOM]
    request = _sliding_homeserver(bot.agent_user.user_id, joined, listed_once=[ROOM])
    async with _sliding_bot_syncing(bot, monkeypatch, request):
        joining = AgentBot.change_local_membership(bot, ROOM, "join")
        assert await asyncio.wait_for(joining, timeout=SETTLE_TIMEOUT_SECONDS) is True

    assert joined == [ROOM]


@pytest.mark.asyncio
async def test_sliding_restart_after_an_interrupted_join_lets_later_membership_commands_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A join nio sent before a restart stays unobserved until a sync reports its room, which Sliding must subscribe.

    The process stopped right after nio's join of an unconfigured room outside the room list, before anything
    subscribed it. Every later membership command first waits for that join's observation.
    """
    bot = _agent_bot(tmp_path)
    bot.rooms = []
    joined: list[str] = []
    request = _sliding_homeserver(bot.agent_user.user_id, joined)
    async with _owned_session(bot, DurableSyncConfig(sliding=SlidingSyncConfig())) as session:
        session._transport.request = request
        assert await session.change_membership(
            operation_id=uuid4(),
            room_id=ROOM,
            previous_membership=None,
            previous_epoch=0,
            current_membership="join",
        )
    assert joined == [ROOM]

    other = "!other:example.org"
    async with _sliding_bot_syncing(bot, monkeypatch, request):
        joining = AgentBot.change_local_membership(bot, other, "join")
        assert await asyncio.wait_for(joining, timeout=SETTLE_TIMEOUT_SECONDS) is True

    assert joined == [ROOM, other]


def _undecryptable(name: str) -> dict[str, object]:
    """Return a message encrypted with a key the bot never received."""
    return {
        "type": "m.room.encrypted",
        "event_id": f"${name}",
        "sender": "@alice:example.org",
        "origin_server_ts": 100,
        "content": {
            "algorithm": "m.megolm.v1.aes-sha2",
            "sender_key": "sender-key",
            "device_id": "ALICE",
            "session_id": f"session-{name}",
            "ciphertext": "AgAAAA",
        },
    }


def _encrypted_room_sync(mode: str, user_id: str, position: int) -> dict[str, object]:
    """Return the rooms of the sync at a position: the invite to `ROOM`, an older message with the join, a new one."""
    member = {"type": "m.room.member", "sender": "@alice:example.org", "state_key": user_id, "origin_server_ts": 1}
    if position == 0:
        invite = [{**member, "content": {"membership": "invite"}}]
        if mode == "classic":
            return {"invite": {ROOM: {"invite_state": {"events": invite}}}}
        return {ROOM: {"initial": True, "membership": "invite", "stripped_state": invite}}
    join = {**member, "sender": user_id, "event_id": "$own-join", "content": {"membership": "join"}}
    encryption = {
        **member,
        "type": "m.room.encryption",
        "event_id": "$encryption",
        "state_key": "",
        "content": {"algorithm": "m.megolm.v1.aes-sha2"},
    }
    state = [join, encryption] if position == 1 else []
    timeline = [_undecryptable("before-join" if position == 1 else "after-join")]
    if mode == "classic":
        return {"join": {ROOM: {"state": {"events": state}, "timeline": {"limited": False, "events": timeline}}}}
    # The server counts even the older message as live: only the join itself makes it history.
    room = {"initial": position == 1, "membership": "join", "num_live": 1, "prev_batch": f"start-{position}"}
    return {ROOM: {**room, "required_state": state, "timeline": timeline}}


def _encrypted_room_homeserver(
    user_id: str,
    mode: str,
    *,
    unanswered: set[str],
    waiting: asyncio.Event,
) -> Callable[..., Awaitable[bytes]]:
    """Serve each sync of `ROOM` by its position, those after the invite only once the bot joined.

    The join, or every sync after it, gets no answer while `unanswered` names it, and `waiting` is set.
    """
    joined = False

    async def request(_method: str, path: str, *_args: object, **_kwargs: object) -> bytes:
        nonlocal joined
        is_join = "/join/" in path
        joined = joined or is_join
        if joined and ("join" if is_join else "sync") in unanswered:
            waiting.set()
            await asyncio.Event().wait()
        if is_join:
            return json.dumps({"room_id": ROOM}).encode()
        query = parse_qs(urlparse(path).query)
        token = query.get("since" if mode == "classic" else "pos", ["0"])[0]
        position = max(int(token), int(joined))
        if position > 2 * joined:
            await asyncio.Event().wait()
        next_token = "next_batch" if mode == "classic" else "pos"
        rooms = _encrypted_room_sync(mode, user_id, position)
        return json.dumps({next_token: str(position + 1), "rooms": rooms}).encode()

    return request


@pytest.mark.asyncio
@pytest.mark.parametrize("restart_before", [None, "join", "sync"])
@pytest.mark.parametrize("mode", ["classic", "sliding"])
async def test_a_message_from_before_the_join_gets_no_decrypt_notice(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
    restart_before: str | None,
) -> None:
    """The sync that reports a join delivers history, also when the bot restarts before the join or that sync answers."""
    bot = _agent_bot(tmp_path)
    bot.rooms = []
    with_responder_access(bot.config, bot.agent_name, users=["@alice:example.org"])
    if mode == "sliding":
        bot.config.matrix_sync = MatrixSyncConfig.model_construct(mode="sliding", sliding_timeline_limit=5)
    config = DurableSyncConfig(sliding=SlidingSyncConfig() if mode == "sliding" else None)
    invited = asyncio.Event()
    monkeypatch.setattr(bot, "_on_ingestion_frame_completion", AsyncMock(side_effect=lambda _new: invited.set()))
    undecrypted: asyncio.Queue[SyncRecord] = asyncio.Queue()
    schedule = bot._decryption_diagnostics.schedule

    def observe(record: SyncRecord) -> None:
        schedule(record)
        undecrypted.put_nowait(record)

    monkeypatch.setattr(bot._decryption_diagnostics, "schedule", observe)
    notify = AsyncMock(return_value=True)
    monkeypatch.setattr(decrypt_failure, "_send_decrypt_failure_notice", notify)
    unanswered = set() if restart_before is None else {restart_before}
    waiting = asyncio.Event()
    request = _encrypted_room_homeserver(bot.agent_user.user_id, mode, unanswered=unanswered, waiting=waiting)

    @asynccontextmanager
    async def joining() -> AsyncIterator[asyncio.Task[bool]]:
        async with _owned_session(bot, config) as session:
            assert bot.client is not None
            monkeypatch.setattr(bot.client, "request_room_key", AsyncMock())
            session._transport.request = request
            skip_crypto_maintenance(session)
            sync = asyncio.create_task(bot.sync_forever())
            await invited.wait()
            join = asyncio.create_task(AgentBot.change_local_membership(bot, ROOM, "join"))
            try:
                yield join
            finally:
                join.cancel()
                sync.cancel()
                await asyncio.gather(join, sync, return_exceptions=True)

    async with asyncio.timeout(SETTLE_TIMEOUT_SECONDS):
        if restart_before is not None:
            async with joining():
                await waiting.wait()
            unanswered.clear()
        async with joining() as join:
            assert await join is True
            before, after = await undecrypted.get(), await undecrypted.get()
            assert await wait_for_background_tasks(timeout=SETTLE_TIMEOUT_SECONDS, owner=bot._runtime_view)

    assert (before.source["event_id"], before.provenance) == ("$before-join", nio.TimelineEventProvenance.HISTORY)
    assert (after.source["event_id"], after.provenance) == ("$after-join", nio.TimelineEventProvenance.LIVE)
    assert [call.args[2].event_id for call in notify.await_args_list] == ["$after-join"]
