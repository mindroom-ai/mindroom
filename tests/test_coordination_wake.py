"""Wake dispatch, retry, and restart behavior."""

from __future__ import annotations

import asyncio
from contextlib import closing
from typing import TYPE_CHECKING, Any

import pytest

from mindroom.coordination.models import DispatchNotReadyError, MemberStatus, StaleActivationError
from mindroom.coordination.store import CoordinationStore
from mindroom.coordination.wake import WakeDispatcher
from tests.test_coordination_kernel import activation_of, new_scope, worker
from tests.test_coordination_kernel import database as database  # noqa: PLC0414 - Register the shared fixture.

if TYPE_CHECKING:
    from pathlib import Path

    from mindroom.config.database import ResolvedStoreDatabase
    from mindroom.coordination.models import WakeClaim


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
async def test_acceptance_and_continuing_ids(database: Path | ResolvedStoreDatabase) -> None:
    """An accepted activation belongs to its host job even while still queued."""
    with closing(CoordinationStore(database)) as store:
        scope = new_scope(store)
        old = worker(store, scope, "blocked")
        assert store.check_and_park(scope, "blocked", (), activation_id=old, deadline_ms=0)
        store.send(scope, "owner", ("blocked",), "unmatched")
        store.fire_timers(scope)
        retained = activation_of(store, scope, "blocked")
        store.add_member(scope, "new", "helper", request={})
        new = activation_of(store, scope, "new")
        store.recover({old, retained.activation_id})
        offered: list[WakeClaim] = []

        async def dispatch(claim: WakeClaim) -> None:
            offered.append(claim)

        dispatcher = WakeDispatcher(store, dispatch, {old, retained.activation_id})
        await dispatcher.run()
        store.settle_activation(scope, "blocked", old, outcome="completed")
        await dispatcher.run()
        assert offered == [new]
        assert store.queued_claims() == (retained, new)


@pytest.mark.asyncio
async def test_cancelled_dispatch_does_not_block_healthy_offer(database: Path | ResolvedStoreDatabase) -> None:
    """A cancelled host offer doesn't stop peers and leaves its claim for a later pass."""
    with closing(CoordinationStore(database)) as store:
        scope = new_scope(store)
        for name in ("a", "b"):
            store.add_member(scope, name, "helper", request={})
        b_dispatched = asyncio.Event()
        attempts: list[str] = []

        async def dispatch(claim: WakeClaim) -> None:
            attempts.append(claim.member_name)
            if claim.member_name == "b":
                b_dispatched.set()
            elif attempts.count("a") == 1:
                await asyncio.wait_for(b_dispatched.wait(), 5)
                raise asyncio.CancelledError

        dispatcher = WakeDispatcher(store, dispatch)
        await dispatcher.run()
        assert sorted(attempts) == ["a", "b"]
        await dispatcher.run()
        assert attempts[-1] == "a"
        assert attempts.count("a") == 2


@pytest.mark.asyncio
async def test_dispatch_six_failures_back_off_using_store_clock(
    database: Path | ResolvedStoreDatabase,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Not-ready offers do not spend an attempt; six actual failures end the activation."""
    now = 1_000
    with closing(CoordinationStore(database, clock_ms=lambda: now)) as store:
        scope = new_scope(store)
        store.add_member(scope, "w", "helper", request={})
        attempts = 0

        async def dispatch(_claim: WakeClaim) -> None:
            nonlocal attempts
            attempts += 1
            msg = "worker unavailable"
            if attempts <= 8:
                raise DispatchNotReadyError(msg)
            raise RuntimeError(msg)

        settle = store.settle_activation
        settlement_attempts = 0

        def fail_settlement_once(*args: Any, **kwargs: Any) -> None:  # noqa: ANN401 - Forward the settlement parameters.
            nonlocal settlement_attempts
            settlement_attempts += 1
            if settlement_attempts == 1:
                msg = "settlement unavailable"
                raise OSError(msg)
            settle(*args, **kwargs)

        monkeypatch.setattr(store, "settle_activation", fail_settlement_once)
        dispatcher = WakeDispatcher(store, dispatch)
        for _ in range(9):
            await dispatcher.run()
        assert attempts == 9
        for extra, delay_ms in enumerate((1_000, 2_000, 4_000, 8_000, 16_000)):
            now += delay_ms - 1
            await dispatcher.run()
            assert attempts == 9 + extra
            now += 1
            await dispatcher.run()
            assert attempts == 10 + extra
        assert settlement_attempts == 1
        assert store.get_member(scope, "w").status == MemberStatus.QUEUED
        await dispatcher.run()
        assert attempts == 14
        assert settlement_attempts == 2
        assert store.get_member(scope, "w").status == MemberStatus.FAILED
        assert store.owner_calls() == ((scope, 2),)
        assert not store.queued_claims()


@pytest.mark.asyncio
async def test_a_failing_timer_does_not_stop_other_scopes(
    database: Path | ResolvedStoreDatabase,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One timer failure cannot hide a healthy timer or an existing queued claim."""
    with closing(CoordinationStore(database, clock_ms=lambda: 1_000)) as store:
        bad, good = sorted((new_scope(store), new_scope(store)))
        for scope in (bad, good):
            turn = worker(store, scope, "w")
            assert store.check_and_park(scope, "w", (), activation_id=turn, deadline_ms=1_000)
            store.settle_activation(scope, "w", turn, outcome="completed")
        store.add_member(good, "queued", "helper", request={})
        fire = store.fire_timers

        def fire_timers(scope: str) -> None:
            if scope == bad:
                msg = "persistent timer error"
                raise OSError(msg)
            fire(scope)

        monkeypatch.setattr(store, "fire_timers", fire_timers)
        offered: asyncio.Queue[WakeClaim] = asyncio.Queue()
        await WakeDispatcher(store, offered.put).run()
        assert {offered.get_nowait().member_name for _ in range(2)} == {"w", "queued"}
        assert store.due_scopes() == (bad,)


@pytest.mark.asyncio
async def test_failed_read_goes_to_host(
    database: Path | ResolvedStoreDatabase,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The job coordinator, not the dispatcher, retries a failed queue read."""
    with closing(CoordinationStore(database)) as store:
        scope = new_scope(store)
        store.add_member(scope, "w", "helper", request={})
        queue = store.queued_claims

        def unavailable() -> tuple[WakeClaim, ...]:
            msg = "queue unavailable"
            raise OSError(msg)

        offered: asyncio.Queue[WakeClaim] = asyncio.Queue()
        dispatcher = WakeDispatcher(store, offered.put)
        with monkeypatch.context() as patch:
            patch.setattr(store, "queued_claims", unavailable)
            with pytest.raises(OSError, match="queue unavailable"):
                await dispatcher.run()
        await dispatcher.run()
        assert (offered.get_nowait(),) == queue()


@pytest.mark.asyncio
async def test_dispatchable_after_settling_without_a_notification(database: Path | ResolvedStoreDatabase) -> None:
    """The next pass finds a wake that could not start while the previous turn settled."""
    with closing(CoordinationStore(database)) as store:
        scope = new_scope(store)
        old = worker(store, scope, "w")
        assert store.check_and_park(scope, "w", ("direct",), activation_id=old)
        store.send(scope, "owner", ("w",), "wake")
        claim = activation_of(store, scope, "w")
        offered: asyncio.Queue[WakeClaim] = asyncio.Queue()
        dispatcher = WakeDispatcher(store, offered.put)
        await dispatcher.run()
        assert offered.empty()
        await asyncio.to_thread(store.settle_activation, scope, "w", old, outcome="completed")
        await dispatcher.run()
        assert offered.get_nowait() == claim
