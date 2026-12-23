"""Check the coordination invariants after each step of a random walk."""

from __future__ import annotations

import random
from contextlib import closing, suppress
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal

import pytest

from mindroom.coordination.models import (
    OWNER,
    BudgetExhaustedError,
    CoordEventKind,
    MemberStatus,
    StaleActivationError,
    WakeClaim,
    WakeCondition,
    addressed_to,
    visible,
    wakes,
)
from mindroom.coordination.store import CoordinationStore
from tests.test_coordination_kernel import database as database  # noqa: PLC0414 - Register the shared fixture.
from tests.test_coordination_kernel import new_scope

if TYPE_CHECKING:
    from pathlib import Path

    from mindroom.config.database import ResolvedStoreDatabase
    from mindroom.coordination.models import CoordEvent, CoordMember

_ACTIVE = {MemberStatus.QUEUED, MemberStatus.RUNNING, MemberStatus.AWAITING_APPROVAL}
_ENDED = {MemberStatus.COMPLETED, MemberStatus.FAILED, MemberStatus.CANCELLED}
_CONDITIONS = ("any", "direct", "message", "topic:t", "finished:*", "finished:a", "finished:b", "state:k", "state:*")


@dataclass
class _Walk:
    store: CoordinationStore
    scope: str
    rng: random.Random
    conditions: dict[str, tuple[WakeCondition, ...]] = field(default_factory=dict)
    committed: dict[str, int] = field(default_factory=dict)
    member_costs: dict[str, float] = field(default_factory=dict)
    scope_cost: float = 0.0
    last_seq: int = 0
    was_quiet: bool = True

    def history(self) -> tuple[CoordEvent, ...]:
        return self.store.read_history(self.scope, limit=5_000)

    def unread(self, name: str, history: tuple[CoordEvent, ...]) -> tuple[CoordEvent, ...]:
        return tuple(event for event in history if event.seq > self.committed.get(name, 0) and visible(event, name))

    def acknowledge(self, name: str, page: tuple[CoordEvent, ...], activation: str | None = None) -> None:
        if not page:
            return
        self.store.commit_cursor(self.scope, name, page[-1].seq, activation_id=activation)
        self.committed[name] = page[-1].seq

    def read_mail(self, name: str, activation: str, limit: int) -> None:
        page = self.store.read_inbox(self.scope, name, limit=limit, activation_id=activation)
        assert page == self.unread(name, self.history())[:limit]
        self.acknowledge(name, page, activation)

    def park(self, name: str, activation: str, now: int) -> None:
        if self.rng.random() < 0.8:
            self.read_mail(name, activation, 50)
        choices = self.rng.sample(_CONDITIONS, self.rng.randint(1, 2))
        conditions = tuple(map(WakeCondition.parse, choices))
        unread = self.unread(name, self.history())
        result = self.store.check_and_park(
            self.scope,
            name,
            choices,
            activation_id=activation,
            deadline_ms=self.rng.choice((None, None, now + 4)),
        )
        assert result == (not any(wakes(conditions, event, name) for event in unread))
        if result:
            self.conditions[name] = conditions
        else:
            self.read_mail(name, activation, self.rng.choice((1, 3, 50)))

    def settle(
        self,
        name: str,
        activation: str,
        outcome: Literal["completed", "failed", "cancelled"],
        cost: float = 0,
    ) -> None:
        self.store.settle_activation(self.scope, name, activation, outcome=outcome, cost_usd=cost)
        self.scope_cost += cost
        self.member_costs[name] = self.member_costs.get(name, 0) + cost

    def run_turn(self, name: str, activation: str, recipients: list[str], now: int) -> None:
        match self.rng.randrange(18):
            case action if action < 12:
                self.park(name, activation, now)
            case 12:
                self.read_mail(name, activation, self.rng.choice((1, 50)))
            case 13:
                self.store.set_state(self.scope, name, self.rng.choice("kj"), 1, activation_id=activation)
            case 14:
                self.store.mark_awaiting_approval(self.scope, name, activation)
            case 15 | 16:
                self.store.send(
                    self.scope,
                    name,
                    self.rng.choice((("*",), (self.rng.choice(recipients),))),
                    "peer mail",
                    topic=self.rng.choice((None, "t")),
                    activation_id=activation,
                )
            case _:
                outcome = self.rng.choice(("completed", "completed", "failed", "cancelled"))
                self.settle(name, activation, outcome, self.rng.choice((0.0, 0.02)))

    def act(self, member: CoordMember, recipients: list[str], now: int) -> None:
        name = member.member_name
        settling = member.settling_activation_id
        activation = member.active_activation_id
        if settling is not None and self.rng.random() < 0.85:
            self.settle(name, settling, self.rng.choice(("completed", "failed")), self.rng.choice((0.0, 0.01)))
            return
        if activation is None:
            if member.status != MemberStatus.CANCELLED:
                self.store.send(self.scope, OWNER, (name,), "nudge")
            return
        match member.status:
            case MemberStatus.QUEUED if settling is not None:
                with pytest.raises(StaleActivationError, match="still settling"):
                    self.store.mark_running(self.scope, name, activation, subagent_id=name)
            case MemberStatus.QUEUED:
                if self.rng.random() < 0.04:
                    self.settle(name, activation, "failed")
                else:
                    self.store.mark_running(self.scope, name, activation, subagent_id=name)
            case MemberStatus.AWAITING_APPROVAL:
                if self.rng.random() < 0.7:
                    self.store.resume_from_approval(self.scope, name, activation)
                else:
                    self.settle(name, activation, "failed")
            case MemberStatus.RUNNING:
                self.run_turn(name, activation, recipients, now)

    def step(self, now: int) -> bool:
        workers = self.workers()
        roll = self.rng.random()
        if len(workers) < 4 and (not workers or roll < 0.09):
            with suppress(BudgetExhaustedError):
                self.store.add_member(self.scope, "abcd"[len(workers)], "helper", request={})
        elif roll < 0.13:
            for scope in self.store.due_scopes():
                self.store.fire_timers(scope)
        elif roll < 0.16:
            self.store.recover(
                {
                    activation
                    for member in workers
                    for activation in (member.active_activation_id, member.settling_activation_id)
                    if activation is not None and self.rng.random() < 0.8
                },
            )
        else:
            live = [member.member_name for member in workers if member.status != MemberStatus.CANCELLED]
            if roll < 0.22 and live:
                targets = (
                    ("*",) if self.rng.random() < 0.4 else tuple(self.rng.sample(live, self.rng.randint(1, len(live))))
                )
                self.store.send(self.scope, "owner", targets, "mail", topic=self.rng.choice((None, "t")))
            else:
                busy = [member for member in workers if member.status not in _ENDED]
                member = self.rng.choice(busy or list(workers))
                if roll < 0.235:
                    self.store.cancel_member(self.scope, member.member_name)
                    return member.status not in _ENDED
                self.act(member, ["owner", *live], now)
        return False

    def workers(self) -> tuple[CoordMember, ...]:
        return tuple(member for member in self.store.list_members(self.scope) if member.member_name != OWNER)

    def check_workers(self, workers: tuple[CoordMember, ...], history: tuple[CoordEvent, ...]) -> None:
        expected = set()
        denials = {
            (event.payload["member"], event.payload["wake_count"])
            for event in history
            if event.event_kind == CoordEventKind.BUDGET_EXHAUSTED
        }
        active = set()
        for member in workers:
            name = member.member_name
            activation = member.active_activation_id
            assert (member.status in _ACTIVE) == (activation is not None)
            if activation is not None:
                assert activation not in active
                active.add(activation)
            assert member.spent_cost_usd == self.member_costs.get(name, 0)
            unread = self.unread(name, history)
            if member.status == MemberStatus.PARKED and any(
                wakes(self.conditions[name], event, name) for event in unread
            ):
                assert (name, member.wake_count) in denials, "lost wake"
            if member.status == MemberStatus.COMPLETED and any(addressed_to(event, name) for event in unread):
                assert (name, member.wake_count) in denials, "lost mail"
            if member.status == MemberStatus.QUEUED and member.settling_activation_id is None:
                assert activation is not None
                expected.add(WakeClaim(self.scope, name, activation))
        assert set(self.store.queued_claims()) == expected, "dispatchable queue differs from the member rows"

    def check(self, cancelled: bool) -> None:
        history = self.history()
        new = history[self.last_seq :]
        assert [event.seq for event in history] == list(range(1, len(history) + 1))
        workers = self.workers()
        assert sum(member.spent_cost_usd for member in workers) == pytest.approx(self.scope_cost, abs=1e-12)
        self.check_workers(workers, history)
        has_deadline = self.store._db.rows(
            "SELECT 1 FROM coord_subscriptions WHERE scope_id = ? AND deadline_ms IS NOT NULL LIMIT 1",
            self.scope,
        )
        quiet = not any(member.status in _ACTIVE for member in workers) and not has_deadline
        cancelled_last = cancelled and not any(member.status == MemberStatus.PARKED for member in workers)
        if workers and quiet and not self.was_quiet and not cancelled_last:
            assert any(event.event_kind == CoordEventKind.SCOPE_QUIESCENT for event in new), "owner not told"
        calls = [
            event.seq
            for event in self.unread("owner", history)
            if event.event_kind in (CoordEventKind.SCOPE_QUIESCENT, CoordEventKind.BUDGET_EXHAUSTED)
            or (event.event_kind == CoordEventKind.MESSAGE and "owner" in event.recipients)
        ]
        assert self.store.owner_calls() == (((self.scope, calls[-1]),) if calls else ())
        if self.rng.random() < 0.2:
            self.acknowledge("owner", self.store.read_inbox(self.scope, "owner"))
        self.was_quiet, self.last_seq = quiet, len(history)


@pytest.mark.parametrize("seed", range(10))
def test_random_walk(database: Path | ResolvedStoreDatabase, seed: int) -> None:
    """Compare claims, mail, owner calls and costs after each committed operation."""
    rng = random.Random(seed)  # noqa: S311 - A fixed seed makes each walk reproducible.
    now = 1_000
    with closing(CoordinationStore(database, clock_ms=lambda: now)) as store:
        scope = new_scope(
            store,
            max_total_wakes=rng.choice((24, 60, 500)),
            max_wakes_per_member=rng.choice((12, 25, 200)),
            max_ping_pong_turns=rng.choice((1, 3, 50)),
            max_cost_usd=rng.choice((None, 0.5)),
        )
        walk = _Walk(store, scope, rng)
        for _ in range(90):
            now += 1
            walk.check(walk.step(now))
        store.close_scope(scope)
        assert not store.owner_calls()
