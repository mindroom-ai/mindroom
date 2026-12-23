"""Check durable queue delivery and activation fences."""

from __future__ import annotations

import asyncio
from contextlib import closing, contextmanager
from typing import TYPE_CHECKING, Literal

import pytest

from mindroom.coordination.models import (
    CoordEventKind,
    CoordinationError,
    MemberStatus,
    ScopeClosedError,
    StaleActivationError,
)
from mindroom.coordination.store import CoordinationStore
from mindroom.coordination.wake import WakeDispatcher
from mindroom.tool_jobs.conversation_key import ConversationKey
from tests.support.postgres import postgres_schema_target
from tests.test_coordination_kernel import database as database  # noqa: PLC0414 - Register the fixture.
from tests.test_coordination_kernel import new_scope, worker
from tests.test_coordination_kernel import store as store  # noqa: PLC0414 - Register the fixture.

if TYPE_CHECKING:
    from collections.abc import Iterator

    from psycopg import Connection

    from mindroom.coordination.models import WakeClaim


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
        await WakeDispatcher(store, queue.put).run()
        assert queue.get_nowait().member_name == "w"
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
    assert store.due_scopes() == (scope,)
    if close_scope:
        store.close_scope(scope)
    else:
        store.cancel_member(scope, "w")
    assert not store.due_scopes()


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
    with pytest.raises(StaleActivationError):
        store.send(scope, "system", ("owner",), "not a writer")
    assert not store.read_history(scope)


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


def test_owner_can_wake_a_worker_twice_after_its_wait_target_ended(store: CoordinationStore) -> None:
    """A direct owner message can break a wait that a broadcast cannot."""
    scope = new_scope(store)
    b = worker(store, scope, "b")
    a = worker(store, scope, "a")
    store.settle_activation(scope, "b", b, outcome="completed")
    for cycle in range(2):
        events = store.read_inbox(scope, "a", activation_id=a)
        store.commit_cursor(scope, "a", events[-1].seq, activation_id=a)
        assert store.check_and_park(scope, "a", ("finished:b",), activation_id=a)
        store.settle_activation(scope, "a", a, outcome="completed")
        store.send(scope, "owner", ("*",), "broadcast")
        assert not store.queued_claims()
        store.send(scope, "owner", ("a",), f"wake {cycle}")
        (claim,) = store.queued_claims()
        a = claim.activation_id
        store.mark_running(scope, "a", a, subagent_id="a")
        assert not store.check_and_park(scope, "a", ("finished:b",), activation_id=a)


def test_only_current_running_worker_can_stage(store: CoordinationStore) -> None:
    """A worker cannot stage without a fence or on behalf of its successor."""
    scope = new_scope(store)
    old = worker(store, scope, "w")
    with pytest.raises(StaleActivationError):
        store.read_inbox(scope, "w")
    assert store.check_and_park(scope, "w", ("direct",), activation_id=old)
    mail = store.send(scope, "owner", ("w",), "wake").event
    assert store.read_inbox(scope, "w", stage=False) == (mail,)
    with pytest.raises(StaleActivationError):
        store.read_inbox(scope, "w", activation_id=old)
    store.settle_activation(scope, "w", old, outcome="completed")
    (claim,) = store.queued_claims()
    store.mark_running(scope, "w", claim.activation_id, subagent_id="w")
    with pytest.raises(CoordinationError, match="staged cursor"):
        store.commit_cursor(scope, "w", mail.seq, activation_id=claim.activation_id)
    assert store.read_inbox(scope, "w", activation_id=claim.activation_id) == (mail,)
    store.close_scope(scope)
    with pytest.raises(ScopeClosedError):
        store.read_inbox(scope, "owner")
    assert store.read_inbox(scope, "w", stage=False)[0] == mail


@pytest.mark.parametrize("cost", [float("nan"), float("inf"), -1.0])
def test_costs_must_be_finite_and_nonnegative(store: CoordinationStore, cost: float) -> None:
    """Every entry point rejects malformed costs before writing."""
    scope = new_scope(store)
    activation = worker(store, scope, "w")
    with pytest.raises(CoordinationError, match="cost"):
        new_scope(store, max_cost_usd=cost)
    with pytest.raises(CoordinationError, match="cost"):
        store.add_member(scope, "bad", "helper", request={}, max_cost_usd=cost)
    with pytest.raises(CoordinationError, match="cost"):
        store.settle_activation(scope, "w", activation, outcome="completed", cost_usd=cost)
    assert store.get_member(scope, "w").active_activation_id == activation
    assert not store.read_history(scope)


def test_cancelling_one_of_two_quiet_workers_does_not_repeat_quiescence(store: CoordinationStore) -> None:
    """A quiet scope is not reported again merely because one waiter is cancelled."""
    scope = new_scope(store)
    a = worker(store, scope, "a")
    b = worker(store, scope, "b")
    assert store.check_and_park(scope, "a", ("direct",), activation_id=a)
    assert store.check_and_park(scope, "b", ("direct",), activation_id=b)
    ((_, told),) = store.owner_calls()
    store.read_inbox(scope, "owner")
    store.commit_cursor(scope, "owner", told)
    store.cancel_member(scope, "a")
    assert store.get_member(scope, "b").status == MemberStatus.PARKED
    assert not store.owner_calls()


def test_cancelling_last_live_worker_without_waiters_does_not_call_owner(store: CoordinationStore) -> None:
    """The owner already knows why there is no work after explicitly stopping it."""
    scope = new_scope(store)
    worker(store, scope, "w")
    store.cancel_member(scope, "w")
    assert not store.owner_calls()
    assert store.read_history(scope)[-1].event_kind == CoordEventKind.MEMBER_CANCELLED


def test_completed_worker_does_not_keep_scope_waiting(store: CoordinationStore) -> None:
    """A completed worker may be reopened but does not keep the conversation waiting."""
    scope = new_scope(store)
    activation = worker(store, scope, "w")
    store.settle_activation(scope, "w", activation, outcome="completed")
    assert not store.has_waiting_scope(ConversationKey("team", "room", None, "user", False))


@pytest.mark.parametrize("work", ["timer", "queue", "running"])
def test_closed_scope_has_no_work(store: CoordinationStore, work: str) -> None:
    """Closed scopes do not leave a timer, a queued activation, or interrupted work."""
    scope = new_scope(store)
    if work == "queue":
        store.add_member(scope, "w", "helper", request={})
    else:
        turn = worker(store, scope, "w")
        if work == "timer":
            store.check_and_park(scope, "w", (), activation_id=turn, deadline_ms=0)
    store.close_scope(scope)
    before = store.read_history(scope)
    if work == "queue":
        assert not store.queued_claims()
    elif work == "timer":
        assert not store.due_scopes()
        store.fire_timers(scope)
    else:
        store.recover(set())
        assert store.get_member(scope, "w").status == MemberStatus.CANCELLED
    assert store.read_history(scope) == before


def test_owner_calls_only_match_exact_recipient_names(store: CoordinationStore) -> None:
    """The owner is not called by a broadcast, self mail, or a similarly named worker."""
    scope = new_scope(store)
    active = worker(store, scope, "w")
    for name in ("Owner", "co-owner"):
        store.add_member(scope, name, "helper", request={})
        store.send(scope, "w", (name,), "not for the owner", activation_id=active)
    store.send(scope, "owner", ("owner",), "self mail")
    assert not store.owner_calls()
    note = store.send(scope, "w", ("Owner", "owner"), "for both", activation_id=active).event
    assert store.owner_calls() == ((scope, note.seq),)


def test_direct_peer_mail_still_needs_a_matching_condition(store: CoordinationStore) -> None:
    """Only direct mail from the owner can bypass a worker's wake condition."""
    scope = new_scope(store)
    sender = worker(store, scope, "sender")
    waiter = worker(store, scope, "waiter")
    assert store.check_and_park(scope, "waiter", ("topic:ready",), activation_id=waiter)
    store.send(scope, "sender", ("waiter",), "not ready", activation_id=sender)
    assert store.get_member(scope, "waiter").status == MemberStatus.PARKED


def test_budget_denial_calls_owner_while_another_worker_runs(store: CoordinationStore) -> None:
    """A budget denial calls the owner without a quiescence event."""
    scope = new_scope(store, max_total_wakes=2)
    worker(store, scope, "busy")
    turn = worker(store, scope, "w")
    store.settle_activation(scope, "w", turn, outcome="completed")
    assert not store.owner_calls()
    store.send(scope, "owner", ("w",), "restart")
    denial = store.read_history(scope)[-1]
    assert denial.event_kind == CoordEventKind.BUDGET_EXHAUSTED
    assert store.owner_calls() == ((scope, denial.seq),)
