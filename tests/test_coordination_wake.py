"""Wake dispatch, retry, and restart behavior."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager, closing, suppress
from sqlite3 import OperationalError
from typing import TYPE_CHECKING

import pytest

from mindroom.coordination.models import (
    CoordEventKind,
    DispatchNotReadyError,
    MemberStatus,
    StaleActivationError,
    WakeClaim,
)
from mindroom.coordination.store import CoordinationStore
from mindroom.coordination.wake import WakeEngine
from tests.test_coordination_kernel import activation_of, new_scope, worker
from tests.test_coordination_kernel import database as database  # noqa: PLC0414 - Register the shared fixture.

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Callable, Collection
    from pathlib import Path

    from mindroom.config.database import ResolvedStoreDatabase


@asynccontextmanager
async def running_engine(engine: WakeEngine, continuing: Collection[str] = ()) -> AsyncIterator[None]:
    """Run a wake engine for the duration of a test."""
    await engine.start(continuing)
    try:
        yield
    finally:
        await engine.stop()


@pytest.mark.parametrize("continue_work", [False, True])
def test_recover_continuing(database: Path | ResolvedStoreDatabase, *, continue_work: bool) -> None:
    """Only abandoned activations are failed, released, or redispatched."""
    with closing(CoordinationStore(database)) as store:
        scope = new_scope(store)
        live = worker(store, scope, "live")
        approval = worker(store, scope, "approval")
        store.mark_awaiting_approval(scope, "approval", approval)
        settling = worker(store, scope, "settling")
        store.check_and_park(scope, "settling", ("direct",), activation_id=settling)
        store.send(scope, "owner", ("settling",), "wake")
        behind = activation_of(store, scope, "settling")
        store.add_member(scope, "queued", "helper", request={})
        queued = activation_of(store, scope, "queued")
        prior = store.list_members(scope)
    with closing(CoordinationStore(database)) as reopened:
        continuing = {live, approval, queued.activation_id, settling} if continue_work else set()
        reopened.recover(continuing)
        assert not reopened.owner_calls()
        if continue_work:
            assert reopened.queued_claims() == (queued,)
            assert reopened.list_members(scope) == prior
            reopened.send(scope, "live", ("*",), "still active", activation_id=live)
            assert reopened.check_and_park(scope, "live", ("direct",), activation_id=live)
            reopened.settle_activation(scope, "live", live, outcome="completed")
            with pytest.raises(StaleActivationError):
                reopened.mark_running(scope, "settling", behind.activation_id, subagent_id="id")
            reopened.settle_activation(scope, "settling", settling, outcome="completed")
            assert behind in reopened.queued_claims()
        else:
            assert reopened.queued_claims() == (queued, behind)
            assert reopened.get_member(scope, "settling").settling_activation_id is None
            assert reopened.get_member(scope, "live").last_error == "interrupted by a restart"
            assert reopened.get_member(scope, "approval").status == MemberStatus.FAILED


@pytest.mark.asyncio
async def test_start_recovers_queue_and_deadline(database: Path | ResolvedStoreDatabase) -> None:
    """A timer that became due while the process was down dispatches after startup."""
    now = 1_000
    with closing(CoordinationStore(database, clock_ms=lambda: now)) as store:
        scope = new_scope(store)
        old = worker(store, scope, "timer")
        store.check_and_park(scope, "timer", ("direct",), activation_id=old, deadline_ms=1_001)
        store.add_member(scope, "queued", "helper", request={})
        queued = activation_of(store, scope, "queued")
        store.add_member(scope, "continuing", "helper", request={})
        retained = activation_of(store, scope, "continuing")
    now += 1
    dispatched: asyncio.Queue[WakeClaim] = asyncio.Queue()
    with closing(CoordinationStore(database, clock_ms=lambda: now)) as reopened:
        engine = WakeEngine(reopened, dispatched.put, _ignore_owner)
        async with running_engine(engine, {retained.activation_id}):
            claims = [await asyncio.wait_for(dispatched.get(), 10) for _ in range(2)]
            assert {claim.member_name for claim in claims} == {"queued", "timer"}
            assert queued in claims
            assert [event.event_kind for event in reopened.read_history(scope)] == [CoordEventKind.TIMER_FIRED]
    assert dispatched.empty()


@pytest.mark.asyncio
async def test_worker_retries_and_not_ready_does_not_count(tmp_path: Path) -> None:
    """An unavailable host can retry indefinitely; six real dispatch failures end the turn."""
    delays: list[float] = []
    attempts = 0
    called = asyncio.Event()

    async def delay(seconds: float) -> None:
        delays.append(seconds)

    with closing(CoordinationStore(tmp_path / "coord.sqlite3")) as store:
        scope = new_scope(store)
        store.add_member(scope, "worker", "helper", request={})
        claim = activation_of(store, scope, "worker")

        async def dispatch(wake: WakeClaim) -> None:
            nonlocal attempts
            assert wake == claim
            attempts += 1
            msg = "dispatch failed"
            if attempts <= 8:
                raise DispatchNotReadyError(msg)
            raise RuntimeError(msg)

        async def owner_called() -> None:
            called.set()

        engine = WakeEngine(store, dispatch, owner_called, sleep=delay)
        async with running_engine(engine):
            engine.notify()
            await asyncio.wait_for(called.wait(), 10)
            assert attempts == 14
            assert delays == [1, 2, 4, 8, 16, 32, *([60] * 7)]
            assert store.get_member(scope, "worker").status == MemberStatus.FAILED
            assert store.owner_calls() == ((scope, 2),)


async def _retry_poll(changed: asyncio.Event, _seconds: float) -> None:
    with suppress(TimeoutError):
        await asyncio.wait_for(changed.wait(), 0.01)


def _fail_once[T, **P](operation: Callable[P, T]) -> Callable[P, T]:
    failed = False

    def call(*args: P.args, **kwargs: P.kwargs) -> T:
        nonlocal failed
        if not failed:
            failed = True
            msg = "transient database error"
            raise OperationalError(msg)
        return operation(*args, **kwargs)

    return call


async def _ignore_owner() -> None:
    pass


@pytest.mark.asyncio
async def test_timer_loop_survives_one_database_error(
    database: Path | ResolvedStoreDatabase,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A timer installed after the engine goes idle fires despite a transient store error."""
    now = 1_000
    scanned = asyncio.Event()
    queue: asyncio.Queue[WakeClaim] = asyncio.Queue()
    delays: list[float] = []
    with closing(CoordinationStore(database, clock_ms=lambda: now)) as store:
        loop = asyncio.get_running_loop()
        earliest = store.earliest_deadline_ms

        def read_deadline() -> int | None:
            deadline = earliest()
            loop.call_soon_threadsafe(scanned.set)
            return deadline

        async def wait(changed: asyncio.Event, seconds: float) -> None:
            if seconds == 1:
                delays.append(seconds)
            else:
                await changed.wait()

        monkeypatch.setattr(store, "earliest_deadline_ms", read_deadline)
        engine = WakeEngine(store, queue.put, _ignore_owner, wait=wait)
        async with running_engine(engine):
            await asyncio.wait_for(scanned.wait(), 5)
            scope = new_scope(store)
            turn = worker(store, scope, "w")
            store.check_and_park(scope, "w", (), activation_id=turn, deadline_ms=1_001)
            store.settle_activation(scope, "w", turn, outcome="completed")
            now += 1
            monkeypatch.setattr(store, "fire_timers", _fail_once(store.fire_timers))
            engine.notify()
            assert (await asyncio.wait_for(queue.get(), 5)).member_name == "w"
            assert delays == [1]


@pytest.mark.asyncio
@pytest.mark.parametrize("fail_settlement", [False, True], ids=["get-member", "settle"])
async def test_claim_survives_one_database_error(
    database: Path | ResolvedStoreDatabase,
    monkeypatch: pytest.MonkeyPatch,
    *,
    fail_settlement: bool,
) -> None:
    """A failed read or settlement neither spends a dispatch attempt nor strands the claim."""
    queue: asyncio.Queue[WakeClaim] = asyncio.Queue()
    called = asyncio.Event()
    delays: list[float] = []
    attempts = 0
    with closing(CoordinationStore(database)) as store:
        scope = new_scope(store)

        async def delay(seconds: float) -> None:
            delays.append(seconds)

        async def dispatch(claim: WakeClaim) -> None:
            nonlocal attempts
            attempts += 1
            if fail_settlement:
                msg = "dispatch rejected"
                raise RuntimeError(msg)
            await queue.put(claim)

        async def owner_called() -> None:
            called.set()

        engine = WakeEngine(store, dispatch, owner_called, sleep=delay, wait=_retry_poll)
        async with running_engine(engine):
            store.add_member(scope, "w", "helper", request={})
            claim = activation_of(store, scope, "w")
            if fail_settlement:
                monkeypatch.setattr(store, "settle_activation", _fail_once(store.settle_activation))
            else:
                monkeypatch.setattr(store, "get_member", _fail_once(store.get_member))
            engine.notify()
            if fail_settlement:
                await asyncio.wait_for(called.wait(), 5)
                assert attempts >= 6
                assert delays[:5] == [1, 2, 4, 8, 16]
                assert store.get_member(scope, "w").status == MemberStatus.FAILED
            else:
                assert await asyncio.wait_for(queue.get(), 5) == claim
                assert attempts == 1
                assert not delays


@pytest.mark.asyncio
async def test_nothing_is_dispatched_after_stop(database: Path | ResolvedStoreDatabase) -> None:
    """Notifications do not schedule tasks after shutdown, but the next start sees them."""
    queue: asyncio.Queue[WakeClaim] = asyncio.Queue()
    called = asyncio.Queue[None]()

    async def owner_called() -> None:
        await called.put(None)

    with closing(CoordinationStore(database)) as store:
        scope = new_scope(store)
        engine = WakeEngine(store, queue.put, owner_called)
        await engine.start(set())
        store.add_member(scope, "w", "helper", request={})
        claim = activation_of(store, scope, "w")
        engine.notify()
        await engine.stop()
        try:
            store.send(scope, "system", ("owner",), "question")
            before = asyncio.all_tasks()
            engine.notify()
            engine.notify()
            assert asyncio.all_tasks() == before
            assert store.get_member(scope, "w").status == MemberStatus.QUEUED
            await engine.start(set())
            assert await asyncio.wait_for(queue.get(), 5) == claim
            await asyncio.wait_for(called.get(), 5)
        finally:
            await engine.stop()


@pytest.mark.asyncio
async def test_timer_notifies_before_next_scope_can_fail(
    database: Path | ResolvedStoreDatabase,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A retry in a later scope cannot swallow a wake already committed in another."""
    now = 1_000
    retry = asyncio.Event()
    queue: asyncio.Queue[WakeClaim] = asyncio.Queue()
    with closing(CoordinationStore(database, clock_ms=lambda: now)) as store:
        first, second = sorted((new_scope(store), new_scope(store)))
        for scope in (first, second):
            turn = worker(store, scope, "w")
            store.check_and_park(scope, "w", (), activation_id=turn, deadline_ms=1_001)
            store.settle_activation(scope, "w", turn, outcome="completed")
        now += 1
        fire = store.fire_timers
        fail_once = _fail_once(fire)

        def fire_timers(scope: str) -> None:
            (fail_once if scope == first else fire)(scope)

        async def wait(changed: asyncio.Event, seconds: float) -> None:
            await (retry if seconds == 1 else changed).wait()

        monkeypatch.setattr(store, "fire_timers", fire_timers)
        engine = WakeEngine(store, queue.put, _ignore_owner, wait=wait)
        async with running_engine(engine):
            assert (await asyncio.wait_for(queue.get(), 5)).scope_id == second
            assert store.get_member(first, "w").status == MemberStatus.PARKED
            retry.set()
            assert (await asyncio.wait_for(queue.get(), 5)).scope_id == first


@pytest.mark.asyncio
async def test_start_failure_allows_retry(
    database: Path | ResolvedStoreDatabase,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A startup read failure leaves notifications disabled until recovery succeeds."""
    queue: asyncio.Queue[WakeClaim] = asyncio.Queue()
    with closing(CoordinationStore(database)) as store:
        scope = new_scope(store)
        store.add_member(scope, "w", "helper", request={})
        claim = activation_of(store, scope, "w")
        monkeypatch.setattr(store, "recover", _fail_once(store.recover))
        engine = WakeEngine(store, queue.put, _ignore_owner)
        try:
            with pytest.raises(OperationalError, match="transient database error"):
                await engine.start(set())
            before = asyncio.all_tasks()
            engine.notify()
            assert asyncio.all_tasks() == before
            await engine.start(set())
            assert await asyncio.wait_for(queue.get(), 5) == claim
        finally:
            await engine.stop()
