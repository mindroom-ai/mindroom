"""Check durable queue delivery and activation fences."""

from __future__ import annotations

import asyncio
from contextlib import closing, contextmanager
from typing import TYPE_CHECKING, Literal

import pytest

from mindroom.coordination.models import CoordEventKind, ScopeClosedError, StaleActivationError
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
