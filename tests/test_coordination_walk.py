"""Check the coordination invariants after each step of a random walk."""

from __future__ import annotations

import random
from contextlib import closing, suppress
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal

import pytest

from mindroom.coordination.models import (
    BudgetExhaustedError,
    CoordEventKind,
    Effects,
    MemberRole,
    MemberStatus,
    StaleActivationError,
    WakeCondition,
    addressed_to,
    calls_owner,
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


@dataclass(frozen=True)
class _Step:
    effects: tuple[Effects, ...] = ()
    cancelled: bool = False
    continuing: set[str] | None = None


@dataclass
class _Walk:
    store: CoordinationStore
    scope: str
    rng: random.Random
    conditions: dict[str, tuple[WakeCondition, ...]] = field(default_factory=dict)
    committed: dict[str, int] = field(default_factory=dict)
    offered_claims: set[str] = field(default_factory=set)
    member_costs: dict[str, float] = field(default_factory=dict)
    scope_cost: float = 0.0
    last_seq: int = 0
    was_quiet: bool = True

    def history(self) -> tuple[CoordEvent, ...]:
        return self.store.read_history(self.scope, limit=5_000)

    def unread(self, name: str, history: tuple[CoordEvent, ...]) -> tuple[CoordEvent, ...]:
        return tuple(event for event in history if event.seq > self.committed.get(name, 0) and visible(event, name))

    def acknowledge(self, name: str, page: tuple[CoordEvent, ...], activation: str | None = None) -> Effects:
        if not page:
            return Effects()
        effect = self.store.commit_cursor(self.scope, name, page[-1].seq, activation_id=activation)
        self.committed[name] = page[-1].seq
        return effect

    def read_mail(self, name: str, activation: str, limit: int) -> Effects:
        page = self.store.read_inbox(self.scope, name, limit=limit)
        assert page == self.unread(name, self.history())[:limit]
        return self.acknowledge(name, page, activation)

    def park(self, name: str, activation: str, now: int) -> Effects:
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
        assert result.parked == (not any(wakes(conditions, event, name) for event in unread))
        if result.parked:
            self.conditions[name] = conditions
        else:
            self.read_mail(name, activation, self.rng.choice((1, 3, 50)))
        return result

    def settle(
        self,
        name: str,
        activation: str,
        outcome: Literal["completed", "failed", "cancelled"],
        cost: float = 0,
    ) -> Effects:
        result = self.store.settle_activation(self.scope, name, activation, outcome=outcome, cost_usd=cost)
        self.scope_cost += cost
        self.member_costs[name] = self.member_costs.get(name, 0) + cost
        return result

    def run_turn(self, name: str, activation: str, recipients: list[str], now: int) -> Effects:
        match self.rng.randrange(9):
            case 0 | 1 | 2:
                return self.park(name, activation, now)
            case 3:
                return self.read_mail(name, activation, self.rng.choice((1, 50)))
            case 4:
                return self.store.set_state(self.scope, name, self.rng.choice("kj"), 1, activation_id=activation)
            case 5:
                return self.store.mark_awaiting_approval(self.scope, name, activation)
            case 6:
                return self.store.send(
                    self.scope,
                    name,
                    self.rng.choice((("*",), (self.rng.choice(recipients),))),
                    "peer mail",
                    topic=self.rng.choice((None, "t")),
                    activation_id=activation,
                )
            case _:
                outcome = self.rng.choice(("completed", "completed", "failed", "cancelled"))
                return self.settle(name, activation, outcome, self.rng.choice((0.0, 0.02)))

    def act(self, member: CoordMember, recipients: list[str], now: int) -> tuple[Effects, ...]:
        name = member.member_name
        if (settling := member.settling_activation_id) is not None and self.rng.random() < 0.6:
            outcome = self.rng.choice(("completed", "failed"))
            return (self.settle(name, settling, outcome, self.rng.choice((0.0, 0.01))),)
        activation = member.active_activation_id
        if activation is None:
            return ()
        match member.status:
            case MemberStatus.QUEUED if settling is not None:
                with pytest.raises(StaleActivationError, match="still settling"):
                    self.store.mark_running(self.scope, name, activation, subagent_id=name)
            case MemberStatus.QUEUED:
                effect = (
                    self.settle(name, activation, "failed")
                    if self.rng.random() < 0.1
                    else self.store.mark_running(self.scope, name, activation, subagent_id=name)
                )
                return (effect,)
            case MemberStatus.AWAITING_APPROVAL:
                effect = (
                    self.store.resume_from_approval(self.scope, name, activation)
                    if self.rng.random() < 0.7
                    else self.settle(name, activation, "failed")
                )
                return (effect,)
            case MemberStatus.RUNNING:
                return (self.run_turn(name, activation, recipients, now),)
        return ()

    def add_worker(self, count: int) -> _Step:
        with suppress(BudgetExhaustedError):
            return _Step((self.store.add_member(self.scope, "abcd"[count], "helper", request={}),))
        return _Step()

    def step(self, now: int) -> _Step:
        workers = self.workers()
        roll = self.rng.random()
        if len(workers) < 4 and (not workers or roll < 0.06):
            return self.add_worker(len(workers))
        if roll < 0.18:
            return _Step(tuple(map(self.store.fire_timers, self.store.due_scopes())))
        if roll < 0.22:
            continuing = {
                activation
                for member in workers
                for activation in (member.active_activation_id, member.settling_activation_id)
                if activation is not None and self.rng.random() < 0.5
            }
            return _Step(self.store.recover(continuing), continuing=continuing)
        live = [member.member_name for member in workers if member.status != MemberStatus.CANCELLED]
        if roll < 0.34 and live:
            targets = (
                ("*",) if self.rng.random() < 0.4 else tuple(self.rng.sample(live, self.rng.randint(1, len(live))))
            )
            return _Step((self.store.send(self.scope, "owner", targets, "mail", topic=self.rng.choice((None, "t"))),))
        member = self.rng.choice(workers)
        if roll < 0.37:
            return _Step(
                (self.store.cancel_member(self.scope, member.member_name),),
                cancelled=member.status not in _ENDED,
            )
        return _Step(self.act(member, ["owner", *live], now))

    def workers(self) -> tuple[CoordMember, ...]:
        return tuple(member for member in self.store.list_members(self.scope) if member.role == MemberRole.WORKER)

    def check_workers(self, workers: tuple[CoordMember, ...], history: tuple[CoordEvent, ...], step: _Step) -> None:
        members = {member.member_name: member for member in workers}
        if step.continuing is not None:
            self.offered_claims = set(step.continuing)
        for result in step.effects:
            for claim in result.wakes:
                member = members[claim.member_name]
                assert (member.status, member.active_activation_id) == (MemberStatus.QUEUED, claim.activation_id)
                if member.settling_activation_id is None:
                    self.offered_claims.add(claim.activation_id)
        denials = {
            (event.payload["member"], event.payload["wake_count"])
            for event in history
            if event.event_kind == CoordEventKind.BUDGET_EXHAUSTED
        }
        active = set()
        for name, member in members.items():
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
                assert activation in self.offered_claims, "host never told"

    def check(self, step: _Step) -> None:
        history = self.history()
        new = history[self.last_seq :]
        assert [event.seq for event in history] == list(range(1, len(history) + 1))
        assert self.store.get_scope(self.scope).spent_cost_usd == self.scope_cost
        workers = self.workers()
        self.check_workers(workers, history, step)
        quiet = not any(member.status in _ACTIVE for member in workers) and self.store.earliest_deadline_ms() is None
        cancelled_last = step.cancelled and not any(member.status == MemberStatus.PARKED for member in workers)
        if workers and quiet and not self.was_quiet and not cancelled_last:
            assert any(event.event_kind == CoordEventKind.SCOPE_QUIESCENT for event in new), "owner not told"
        assert any(effect.calls_owner for effect in step.effects) == any(map(calls_owner, new))
        calls = [event.seq for event in self.unread("owner", history) if calls_owner(event)]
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
            max_total_wakes=rng.choice((12, 40, 500)),
            max_wakes_per_member=rng.choice((4, 12, 200)),
            max_ping_pong_turns=rng.choice((1, 3, 50)),
            max_cost_usd=rng.choice((None, 0.5)),
        )
        walk = _Walk(store, scope, rng)
        for _ in range(90):
            now += 1
            walk.check(walk.step(now))
        store.close_scope(scope)
        assert not store.owner_calls()
