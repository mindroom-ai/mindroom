"""Check durable queue delivery and activation fences."""

from __future__ import annotations

import asyncio
from contextlib import closing, contextmanager
from threading import Event
from typing import TYPE_CHECKING, Literal

import pytest

from mindroom.coordination.models import CoordEventKind, ScopeClosedError, StaleActivationError
from mindroom.coordination.store import CoordinationStore
from mindroom.coordination.wake import WakeEngine
from mindroom.tool_jobs.conversation_key import ConversationKey
from tests.support.postgres import postgres_schema_target
from tests.test_coordination_kernel import activation_of, new_scope, worker
from tests.test_coordination_kernel import database as database  # noqa: PLC0414 - Register the fixture.
from tests.test_coordination_kernel import store as store  # noqa: PLC0414 - Register the fixture.
from tests.test_coordination_wake import running_engine

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

    from psycopg import Connection

    from mindroom.config.database import ResolvedStoreDatabase
    from mindroom.coordination.models import WakeClaim


class _Poll:
    """Let a test advance a poll without waiting for the wall clock."""

    def __init__(self) -> None:
        self.delays: asyncio.Queue[float] = asyncio.Queue()
        self.tick = asyncio.Event()

    async def wait(self, changed: asyncio.Event, seconds: float) -> None:
        await self.delays.put(seconds)
        async with asyncio.TaskGroup() as group:
            tasks = (group.create_task(changed.wait()), group.create_task(self.tick.wait()))
            await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            for task in tasks:
                task.cancel()
        self.tick.clear()

    async def ready(self) -> float:
        return await asyncio.wait_for(self.delays.get(), 5)


async def _ignore_owner() -> None:
    pass


@pytest.mark.asyncio
async def test_lost_notification_and_accepted_claim(database: Path | ResolvedStoreDatabase) -> None:
    """The 30 second poll finds work, but does not re-offer an accepted queued claim."""
    with closing(CoordinationStore(database)) as store:
        scope = new_scope(store)
        queue: asyncio.Queue[WakeClaim] = asyncio.Queue()
        poll = _Poll()
        engine = WakeEngine(store, queue.put, _ignore_owner, wait=poll.wait)
        async with running_engine(engine):
            assert await poll.ready() == 30
            store.add_member(scope, "worker", "helper", request={})
            assert queue.empty()
            poll.tick.set()
            claim = await asyncio.wait_for(queue.get(), 5)
            assert claim.member_name == "worker"
            await poll.ready()
            engine.notify()
            await poll.ready()
            assert queue.empty()


@pytest.mark.asyncio
async def test_cancelled_dispatch_is_offered_again(database: Path | ResolvedStoreDatabase) -> None:
    """If the callback cancels itself, the next pass still sees the claim."""
    with closing(CoordinationStore(database)) as store:
        scope = new_scope(store)
        queue: asyncio.Queue[WakeClaim] = asyncio.Queue()
        poll = _Poll()
        cancelled = asyncio.Event()

        async def dispatch(claim: WakeClaim) -> None:
            if not cancelled.is_set():
                cancelled.set()
                raise asyncio.CancelledError
            await queue.put(claim)

        engine = WakeEngine(store, dispatch, _ignore_owner, wait=poll.wait)
        async with running_engine(engine):
            store.add_member(scope, "w", "helper", request={})
            engine.notify()
            await asyncio.wait_for(cancelled.wait(), 5)
            poll.tick.set()
            assert (await asyncio.wait_for(queue.get(), 5)).member_name == "w"


@pytest.mark.asyncio
async def test_settlement_after_cancelled_caller_is_found(database: Path | ResolvedStoreDatabase) -> None:
    """The poll sees a wake released by a settlement whose caller never notified."""
    with closing(CoordinationStore(database)) as store:
        scope = new_scope(store)
        old = worker(store, scope, "w")
        queue: asyncio.Queue[WakeClaim] = asyncio.Queue()
        committed, entered, release = asyncio.Event(), asyncio.Event(), Event()
        poll = _Poll()
        loop = asyncio.get_running_loop()

        def settle() -> None:
            loop.call_soon_threadsafe(entered.set)
            assert release.wait(5)
            store.settle_activation(scope, "w", old, outcome="completed")
            loop.call_soon_threadsafe(committed.set)

        engine = WakeEngine(store, queue.put, _ignore_owner, wait=poll.wait)
        await engine.start({old})
        try:
            await poll.ready()
            store.check_and_park(scope, "w", ("direct",), activation_id=old)
            store.send(scope, "owner", ("w",), "wake")
            engine.notify()
            await poll.ready()
            assert queue.empty(), "dispatched before the parked turn settled"

            async def caller() -> None:
                await asyncio.to_thread(settle)
                engine.notify()

            task = asyncio.create_task(caller())
            await asyncio.wait_for(entered.wait(), 5)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            release.set()
            await asyncio.wait_for(committed.wait(), 5)
            poll.tick.set()
            assert (await asyncio.wait_for(queue.get(), 5)).member_name == "w"
        finally:
            release.set()
            await engine.stop()


@pytest.mark.asyncio
async def test_stop_and_restart_during_timer_write(
    database: Path | ResolvedStoreDatabase,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A timer committed by the old loop's thread is picked up by the new loop."""
    now = 1000
    with closing(CoordinationStore(database, clock_ms=lambda: now)) as store:
        scope = new_scope(store)
        old = worker(store, scope, "w")
        store.check_and_park(scope, "w", (), activation_id=old, deadline_ms=1001)
        store.settle_activation(scope, "w", old, outcome="completed")
        now += 1
        loop = asyncio.get_running_loop()
        entered, committed = asyncio.Event(), asyncio.Event()
        release = Event()
        fire = store.fire_timers
        queue: asyncio.Queue[WakeClaim] = asyncio.Queue()
        poll = _Poll()

        def blocked_fire(scope_id: str) -> None:
            loop.call_soon_threadsafe(entered.set)
            assert release.wait(5)
            fire(scope_id)
            loop.call_soon_threadsafe(committed.set)

        monkeypatch.setattr(store, "fire_timers", blocked_fire)
        engine = WakeEngine(store, queue.put, _ignore_owner, wait=poll.wait)
        await engine.start(set())
        try:
            await asyncio.wait_for(entered.wait(), 5)
            await engine.stop()
            monkeypatch.setattr(store, "due_scopes", lambda: ())
            monkeypatch.setattr(store, "earliest_deadline_ms", lambda: None)
            await engine.start(set())
            await poll.ready()
            assert queue.empty()
            release.set()
            await asyncio.wait_for(committed.wait(), 5)
            poll.tick.set()
            assert (await asyncio.wait_for(queue.get(), 5)).member_name == "w"
        finally:
            release.set()
            await engine.stop()


@pytest.mark.asyncio
async def test_postgres_timer_commit_survives_broken_connection(
    postgres_journal_url: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The queue remains readable when the PostgreSQL timer connection breaks after commit."""
    from psycopg import OperationalError  # noqa: PLC0415 - Optional PostgreSQL extra.

    target = postgres_schema_target(postgres_journal_url, prefix="coord_timer_error")
    now = 1000
    with closing(CoordinationStore(target.store_database(), clock_ms=lambda: now)) as store:
        scope = new_scope(store)
        old = worker(store, scope, "w")
        store.check_and_park(scope, "w", (), activation_id=old, deadline_ms=1001)
        store.settle_activation(scope, "w", old, outcome="completed")
        now += 1
        queue: asyncio.Queue[WakeClaim] = asyncio.Queue()
        pool = store._db.pool
        assert pool is not None
        connection = pool.connection
        disconnect = False

        @contextmanager
        def connection_then_break() -> Iterator[Connection]:
            nonlocal disconnect
            breaking = disconnect
            with connection() as raw:
                yield raw
                if breaking:
                    disconnect = False
                    raw.close()
                    msg = "connection failed after commit"
                    raise OperationalError(msg)

        fire = store.fire_timers

        def disconnect_after_timer(scope_id: str) -> None:
            nonlocal disconnect
            disconnect = True
            fire(scope_id)

        monkeypatch.setattr(pool, "connection", connection_then_break)
        monkeypatch.setattr(store, "fire_timers", disconnect_after_timer)
        engine = WakeEngine(store, queue.put, _ignore_owner)
        async with running_engine(engine):
            assert (await asyncio.wait_for(queue.get(), 5)).member_name == "w"
            assert not disconnect


@pytest.mark.parametrize(("outcome", "target"), [("failed", "w"), ("completed", "*")])
def test_settlement_does_not_repeat_failures_or_broadcasts(
    store: CoordinationStore,
    outcome: Literal["failed", "completed"],
    target: str,
) -> None:
    """Only a successful turn with unread direct mail earns a successor."""
    scope = new_scope(store)
    turn = worker(store, scope, "w")
    mail = store.send(scope, "owner", (target,), "late").event
    store.settle_activation(scope, "w", turn, outcome=outcome)
    assert not store.queued_claims()
    assert store.get_member(scope, "w").status == outcome
    assert store.read_inbox(scope, "w", stage=False) == (mail,)


@pytest.mark.parametrize("close_scope", [False, True])
def test_ending_work_removes_its_deadline(store: CoordinationStore, *, close_scope: bool) -> None:
    """Cancelling a parked worker or closing its scope removes its timer."""
    scope = new_scope(store)
    turn = worker(store, scope, "w")
    assert store.check_and_park(scope, "w", (), activation_id=turn, deadline_ms=123)
    assert store.earliest_deadline_ms() == 123
    if close_scope:
        store.close_scope(scope)
    else:
        store.cancel_member(scope, "w")
    assert store.earliest_deadline_ms() is None
    assert not store.due_scopes()


@pytest.mark.asyncio
async def test_dispatch_rechecks_blocked_activation(
    database: Path | ResolvedStoreDatabase,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A stale queue read cannot start a worker whose previous turn still settles."""
    with closing(CoordinationStore(database)) as store:
        scope = new_scope(store)
        old = worker(store, scope, "w")
        store.check_and_park(scope, "w", ("direct",), activation_id=old)
        store.send(scope, "owner", ("w",), "wake")
        claim = activation_of(store, scope, "w")
        monkeypatch.setattr(store, "queued_claims", lambda: (claim,))
        queue: asyncio.Queue[WakeClaim] = asyncio.Queue()
        poll = _Poll()
        engine = WakeEngine(store, queue.put, _ignore_owner, wait=poll.wait)
        async with running_engine(engine, {old}):
            await poll.ready()
            await asyncio.wait_for(engine._dispatches[claim.activation_id], 5)
            assert queue.empty()
            store.settle_activation(scope, "w", old, outcome="completed")
            engine.notify()
            assert await asyncio.wait_for(queue.get(), 5) == claim


@pytest.mark.asyncio
async def test_continuing_activation_stays_accepted_while_blocked(database: Path | ResolvedStoreDatabase) -> None:
    """Polling while a continuing activation is blocked cannot cause a second dispatch."""
    with closing(CoordinationStore(database)) as store:
        scope = new_scope(store)
        old = worker(store, scope, "w")
        store.check_and_park(scope, "w", ("direct",), activation_id=old)
        store.send(scope, "owner", ("w",), "wake")
        claim = activation_of(store, scope, "w")
        queue: asyncio.Queue[WakeClaim] = asyncio.Queue()
        poll = _Poll()
        engine = WakeEngine(store, queue.put, _ignore_owner, wait=poll.wait)
        async with running_engine(engine, {old, claim.activation_id}):
            await poll.ready()
            store.settle_activation(scope, "w", old, outcome="completed")
            (ready,) = store.queued_claims()
            assert ready == claim
            engine.notify()
            await poll.ready()
            assert claim.activation_id not in engine._dispatches


def test_cancel_fences_every_write(store: CoordinationStore) -> None:
    """A cancelled activation cannot act; a closed scope still permits reads."""
    scope = new_scope(store)
    turn = worker(store, scope, "w")
    store.cancel_member(scope, "w")
    before = store.read_history(scope)
    for call in (
        lambda: store.send(scope, "w", ("*",), "stale", activation_id=turn, op_id="new"),
        lambda: store.set_state(scope, "w", "key", 1, activation_id=turn),
        lambda: store.commit_cursor(scope, "w", 0, activation_id=turn),
        lambda: store.check_and_park(scope, "w", ("direct",), activation_id=turn),
        lambda: store.settle_activation(scope, "w", turn, outcome="completed"),
    ):
        with pytest.raises(StaleActivationError):
            call()
    assert store.read_history(scope) == before
    store.close_scope(scope)
    with pytest.raises(StaleActivationError):
        store.send(scope, "w", ("*",), "stale", activation_id=turn)
    with pytest.raises(ScopeClosedError):
        store.send(scope, "owner", ("*",), "closed")


def test_worker_cannot_write_without_activation(store: CoordinationStore) -> None:
    """A worker must present its running activation for every turn write."""
    scope = new_scope(store)
    worker(store, scope, "w")
    for operation in (
        lambda: store.send(scope, "w", ("owner",), "mail"),
        lambda: store.set_state(scope, "w", "key", 1),
        lambda: store.commit_cursor(scope, "w", 0),
    ):
        with pytest.raises(StaleActivationError):
            operation()
    assert not store.read_history(scope)


@pytest.mark.asyncio
async def test_notification_interrupts_failed_timer_backoff(
    database: Path | ResolvedStoreDatabase,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A failing timer cannot delay a notified wake for a different scope."""
    with closing(CoordinationStore(database, clock_ms=lambda: 1_000)) as store:
        bad, good = new_scope(store), new_scope(store)
        turn = worker(store, bad, "w")
        store.check_and_park(bad, "w", (), activation_id=turn, deadline_ms=1_000)
        store.settle_activation(bad, "w", turn, outcome="completed")
        poll = _Poll()
        queue: asyncio.Queue[WakeClaim] = asyncio.Queue()

        def fail_timer(scope_id: str) -> None:
            assert scope_id == bad
            msg = "persistent timer error"
            raise OSError(msg)

        async def sleep(seconds: float) -> None:
            # A timer retry must use the interruptible wait, not the dispatch sleep.
            await poll.wait(asyncio.Event(), -seconds)

        monkeypatch.setattr(store, "fire_timers", fail_timer)
        engine = WakeEngine(store, queue.put, _ignore_owner, wait=poll.wait, sleep=sleep)
        async with running_engine(engine):
            assert await poll.ready() == 1
            store.add_member(good, "w", "helper", request={})
            assert queue.empty()
            engine.notify()
            assert (await asyncio.wait_for(queue.get(), 5)).scope_id == good
            assert await poll.ready() == 2


def test_scope_waits_until_its_last_worker_ends(store: CoordinationStore) -> None:
    """The conversation stays waiting from admission through wake and job startup."""
    key = ConversationKey("team", "room", None, "user", False)
    scope = new_scope(store)
    assert not store.has_waiting_scope(key)
    store.add_member(scope, "w", "helper", request={})
    assert store.has_waiting_scope(key)
    (claim,) = store.queued_claims()
    store.mark_running(scope, "w", claim.activation_id, subagent_id="w")
    assert store.has_waiting_scope(key)
    store.mark_awaiting_approval(scope, "w", claim.activation_id)
    assert store.has_waiting_scope(key)
    store.resume_from_approval(scope, "w", claim.activation_id)
    assert store.check_and_park(scope, "w", ("direct",), activation_id=claim.activation_id)
    store.settle_activation(scope, "w", claim.activation_id, outcome="completed")
    assert store.has_waiting_scope(key)
    store.send(scope, "owner", ("w",), "wake")
    assert store.has_waiting_scope(key)
    store.cancel_member(scope, "w")
    assert not store.has_waiting_scope(key)


def test_late_mail_denial_still_calls_owner(store: CoordinationStore) -> None:
    """A completed worker denied a new turn leaves both a denial and a quiet scope."""
    scope = new_scope(store, max_total_wakes=1)
    active = worker(store, scope, "w")
    store.send(scope, "owner", ("w",), "late")
    store.settle_activation(scope, "w", active, outcome="completed")
    assert not store.queued_claims()
    history = store.read_history(scope)
    assert [event.event_kind for event in history][-3:] == [
        CoordEventKind.MEMBER_FINISHED,
        CoordEventKind.BUDGET_EXHAUSTED,
        CoordEventKind.SCOPE_QUIESCENT,
    ]
    assert store.owner_calls() == ((scope, history[-1].seq),)
