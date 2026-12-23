"""Follow coordination invariants across interleaved lifecycle operations."""

from __future__ import annotations

import random
from contextlib import closing
from typing import TYPE_CHECKING

import pytest

from mindroom.coordination.models import CoordEventKind, MemberRole, MemberStatus, WakeCondition, calls_owner, wakes
from mindroom.coordination.store import CoordinationStore
from tests.test_coordination_kernel import database as database  # noqa: PLC0414 - Register the shared fixture.
from tests.test_coordination_kernel import new_scope

if TYPE_CHECKING:
    from pathlib import Path

    from mindroom.config.database import ResolvedStoreDatabase
    from mindroom.coordination.models import CoordEvent, CoordMember, Effects

_ACTIVE = {MemberStatus.QUEUED, MemberStatus.RUNNING, MemberStatus.AWAITING_APPROVAL}


def _step(store: CoordinationStore, scope: str, member: CoordMember, rng: random.Random, now: int) -> Effects:  # noqa: C901, PLR0911 - One branch per action.
    name, activation = member.member_name, member.active_activation_id
    if member.settling_activation_id is not None and rng.randrange(2):
        return store.settle_activation(scope, name, member.settling_activation_id, outcome="completed", cost_usd=0.01)
    if activation is not None and member.status == MemberStatus.QUEUED and member.settling_activation_id is None:
        return store.mark_running(scope, name, activation, subagent_id=name)
    if activation is not None and member.status == MemberStatus.AWAITING_APPROVAL:
        return store.resume_from_approval(scope, name, activation)
    action = rng.randrange(8)
    if activation is not None and member.status == MemberStatus.RUNNING:
        match action:
            case 0:
                return store.mark_awaiting_approval(scope, name, activation)
            case 1:
                return store.settle_activation(scope, name, activation, outcome="completed")
            case 2:
                return store.set_state(scope, name, "k", action, activation_id=activation)
            case 3 | 4:
                if inbox := store.read_inbox(scope, name):
                    store.commit_cursor(scope, name, inbox[-1].seq, activation_id=activation)
                deadline = now + 2 if action == 3 else None
                return store.check_and_park(scope, name, ("any",), activation_id=activation, deadline_ms=deadline)
            case 5:
                return store.send(scope, name, ("owner",), "question", activation_id=activation)
            case 6:
                return store.cancel_member(scope, name)
    return store.send(scope, "owner", ("*",) if member.status == MemberStatus.CANCELLED else (name,), "mail")


def _check_parked(
    store: CoordinationStore,
    scope: str,
    current: list[CoordMember],
    history: tuple[CoordEvent, ...],
) -> None:
    for member in current:
        if member.status == MemberStatus.PARKED:
            unread = store.read_inbox(scope, member.member_name, stage=False, limit=500)
            if any(wakes((WakeCondition.parse("any"),), event, member.member_name) for event in unread):
                assert any(
                    event.event_kind == CoordEventKind.BUDGET_EXHAUSTED
                    and event.payload.get("generation") == member.generation
                    and event.payload.get("member") == member.member_name
                    for event in history
                )


@pytest.mark.parametrize("seed", [19, 73, 530])
def test_random_walk(database: Path | ResolvedStoreDatabase, seed: int) -> None:
    """Every live claim is unique, waiters can be reached, and owner calls are durable."""
    rng = random.Random(seed)  # noqa: S311 - Fixed seed for a reproducible test.
    now = 50
    with closing(CoordinationStore(database, clock_ms=lambda: now)) as store:
        scope = new_scope(store, max_total_wakes=44, max_wakes_per_member=12)
        for name in ("a", "b", "c"):
            store.add_member(scope, name, "helper", request={})
        last_seq = committed = 0
        for step in range(60):
            now += 1
            before = [member for member in store.list_members(scope) if member.role == MemberRole.WORKER]
            chosen = rng.choice(before)
            if step % 5 == 0:
                results = tuple(map(store.fire_timers, store.due_scopes()))
            elif step % 19 == 0:
                results = store.recover(
                    {member.active_activation_id for member in before if member.active_activation_id},
                )
            else:
                results = (_step(store, scope, chosen, rng, now),)
            history = store.read_history(scope, limit=500)
            current = [member for member in store.list_members(scope) if member.role == MemberRole.WORKER]
            assert len({m.active_activation_id for m in current if m.active_activation_id}) == sum(
                m.status in _ACTIVE for m in current
            )
            _check_parked(store, scope, current, history)
            calls = [event.seq for event in history if calls_owner(event)]
            assert any(result.calls_owner for result in results) == any(seq > last_seq for seq in calls)
            assert store.owner_calls() == (((scope, calls[-1]),) if calls and calls[-1] > committed else ())
            quiet = not any(m.status in _ACTIVE for m in current) and store.earliest_deadline_ms() is None
            if quiet and (
                any(m.status == MemberStatus.PARKED for m in current)
                or history[-1].event_kind != CoordEventKind.MEMBER_CANCELLED
            ):
                assert calls
            if step % 7 == 0 and (inbox := store.read_inbox(scope, "owner")):
                committed = inbox[-1].seq
                store.commit_cursor(scope, "owner", committed)
            if history:
                last_seq = history[-1].seq
        store.close_scope(scope)
        assert not store.owner_calls()
