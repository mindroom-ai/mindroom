"""Wake dispatch, retry, and restart behavior."""

from __future__ import annotations

import asyncio
from contextlib import closing
from sqlite3 import OperationalError
from threading import Event
from typing import TYPE_CHECKING

import pytest

from mindroom.coordination.models import (
    CoordEventKind,
    DispatchNotReadyError,
    Effects,
    MemberStatus,
    StaleActivationError,
    WakeClaim,
)
from mindroom.coordination.store import CoordinationStore
from mindroom.coordination.wake import WakeEngine
from tests.test_coordination_kernel import database as database  # noqa: PLC0414 - Register the shared fixture.
from tests.test_coordination_kernel import new_scope, worker

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from mindroom.config.database import ResolvedStoreDatabase
    from mindroom.coordination.models import CoordMember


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
        (behind,) = store.send(scope, "owner", ("settling",), "wake").wakes
        (queued,) = store.add_member(scope, "queued", "helper", request={}).wakes
        prior = store.list_members(scope)
    with closing(CoordinationStore(database)) as reopened:
        continuing = {live, approval, queued.activation_id, settling} if continue_work else set()
        (result,) = reopened.recover(continuing)
        assert not result.calls_owner
        if continue_work:
            assert result.wakes == ()
            assert reopened.list_members(scope) == prior
            reopened.send(scope, "live", ("*",), "still active", activation_id=live)
            assert reopened.check_and_park(scope, "live", ("direct",), activation_id=live).parked
            reopened.settle_activation(scope, "live", live, outcome="completed")
            with pytest.raises(StaleActivationError):
                reopened.mark_running(scope, "settling", behind.activation_id, subagent_id="id")
            assert reopened.settle_activation(scope, "settling", settling, outcome="completed").wakes == (behind,)
        else:
            assert result.wakes == (queued, behind)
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
        (queued,) = store.add_member(scope, "queued", "helper", request={}).wakes
        (retained,) = store.add_member(scope, "continuing", "helper", request={}).wakes
    now += 1
    dispatched: asyncio.Queue[WakeClaim] = asyncio.Queue()
    with closing(CoordinationStore(database, clock_ms=lambda: now)) as reopened:
        engine = WakeEngine(reopened, dispatched.put, _ignore_owner)
        await engine.start({retained.activation_id})
        try:
            claims = [await asyncio.wait_for(dispatched.get(), 10) for _ in range(2)]
            assert {claim.member_name for claim in claims} == {"queued", "timer"}
            assert queued in claims
            assert [event.event_kind for event in reopened.read_history(scope)] == [CoordEventKind.TIMER_FIRED]
        finally:
            await engine.stop()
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
        (claim,) = store.add_member(scope, "worker", "helper", request={}).wakes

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
        await engine.start(set())
        try:
            engine.notify(Effects(wakes=(claim, claim)))
            await asyncio.wait_for(called.wait(), 10)
            assert attempts == 14
            assert delays == [1, 2, 4, 8, 16, 32, *([60] * 7)]
            assert store.get_member(scope, "worker").status == MemberStatus.FAILED
            assert store.owner_calls() == ((scope, 2),)
        finally:
            await engine.stop()


@pytest.mark.asyncio
async def test_settle_notification_during_dispatch_read(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A settle notification cannot be swallowed by a dispatch already checking the old state."""
    started = asyncio.Event()
    release = Event()
    dispatched: asyncio.Queue[WakeClaim] = asyncio.Queue()
    with closing(CoordinationStore(tmp_path / "coord.sqlite3")) as store:
        scope = new_scope(store)
        turn = worker(store, scope, "w")
        engine = WakeEngine(store, dispatched.put, _ignore_owner)
        await engine.start({turn})
        loop = asyncio.get_running_loop()
        original = store.get_member

        def get_member(scope_id: str, name: str) -> CoordMember:
            member = original(scope_id, name)
            if member.settling_activation_id is not None:
                loop.call_soon_threadsafe(started.set)
                assert release.wait(10)
            return member

        monkeypatch.setattr(store, "get_member", get_member)
        try:
            store.check_and_park(scope, "w", ("direct",), activation_id=turn)
            sent = store.send(scope, "owner", ("w",), "wake")
            (claim,) = sent.wakes
            engine.notify(sent)
            await asyncio.wait_for(started.wait(), 10)
            effect = store.settle_activation(scope, "w", turn, outcome="completed")
            engine.notify(effect)
            release.set()
            assert await asyncio.wait_for(dispatched.get(), 10) == claim
        finally:
            release.set()
            await engine.stop()
    assert dispatched.empty()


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

        async def delay(seconds: float) -> None:
            delays.append(seconds)

        monkeypatch.setattr(store, "earliest_deadline_ms", read_deadline)
        engine = WakeEngine(store, queue.put, _ignore_owner, sleep=delay)
        await engine.start(set())
        try:
            await asyncio.wait_for(scanned.wait(), 5)
            scope = new_scope(store)
            turn = worker(store, scope, "w")
            parked = store.check_and_park(scope, "w", (), activation_id=turn, deadline_ms=1_001)
            store.settle_activation(scope, "w", turn, outcome="completed")
            now += 1
            monkeypatch.setattr(store, "fire_timers", _fail_once(store.fire_timers))
            engine.notify(parked)
            assert (await asyncio.wait_for(queue.get(), 5)).member_name == "w"
            assert delays == [1]
        finally:
            await engine.stop()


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

        engine = WakeEngine(store, dispatch, owner_called, sleep=delay)
        await engine.start(set())
        try:
            effects = store.add_member(scope, "w", "helper", request={})
            if fail_settlement:
                monkeypatch.setattr(store, "settle_activation", _fail_once(store.settle_activation))
            else:
                monkeypatch.setattr(store, "get_member", _fail_once(store.get_member))
            engine.notify(effects)
            if fail_settlement:
                await asyncio.wait_for(called.wait(), 5)
                assert attempts == 6
                assert delays == [1, 2, 4, 8, 16, 32]
                assert store.get_member(scope, "w").status == MemberStatus.FAILED
            else:
                assert (await asyncio.wait_for(queue.get(), 5),) == effects.wakes
                assert attempts == 1
                assert delays == [1]
        finally:
            await engine.stop()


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
        effects = store.add_member(scope, "w", "helper", request={})
        engine.notify(effects)
        await engine.stop()
        try:
            message = store.send(scope, "system", ("owner",), "question")
            before = asyncio.all_tasks()
            engine.notify(effects)
            engine.notify(message)
            assert asyncio.all_tasks() == before
            assert store.get_member(scope, "w").status == MemberStatus.QUEUED
            await engine.start(set())
            assert (await asyncio.wait_for(queue.get(), 5),) == effects.wakes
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

        def fire_timers(scope: str) -> Effects:
            return fail_once(scope) if scope == second else fire(scope)

        async def delay(seconds: float) -> None:
            assert seconds == 1
            await retry.wait()

        monkeypatch.setattr(store, "fire_timers", fire_timers)
        engine = WakeEngine(store, queue.put, _ignore_owner, sleep=delay)
        await engine.start(set())
        try:
            assert (await asyncio.wait_for(queue.get(), 5)).scope_id == first
            assert store.get_member(second, "w").status == MemberStatus.PARKED
            retry.set()
            assert (await asyncio.wait_for(queue.get(), 5)).scope_id == second
        finally:
            await engine.stop()


@pytest.mark.asyncio
async def test_start_failure_allows_retry(
    database: Path | ResolvedStoreDatabase,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A startup read failure leaves notifications disabled until recovery succeeds."""
    queue: asyncio.Queue[WakeClaim] = asyncio.Queue()
    with closing(CoordinationStore(database)) as store:
        effects = store.add_member(new_scope(store), "w", "helper", request={})
        monkeypatch.setattr(store, "owner_calls", _fail_once(store.owner_calls))
        engine = WakeEngine(store, queue.put, _ignore_owner)
        try:
            with pytest.raises(OperationalError, match="transient database error"):
                await engine.start(set())
            before = asyncio.all_tasks()
            engine.notify(effects)
            assert asyncio.all_tasks() == before
            await engine.start(set())
            assert (await asyncio.wait_for(queue.get(), 5),) == effects.wakes
        finally:
            await engine.stop()
