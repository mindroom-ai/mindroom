"""Changes made while the scope is locked."""

from __future__ import annotations

import json
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, LiteralString

from mindroom.coordination.models import (
    OWNER,
    SYSTEM,
    CoordEvent,
    CoordEventKind,
    CoordinationError,
    CoordMember,
    CoordScope,
    Effects,
    MemberNotFoundError,
    MemberRole,
    MemberStatus,
    ScopeClosedError,
    ScopeStatus,
    StaleActivationError,
    StateEntry,
    StateWriteResult,
    WakeClaim,
    WakeCondition,
    WakeDenied,
    addressed_to,
    calls_owner,
    clean_text,
    wakes,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

    from pydantic import JsonValue, TypeAdapter

    from mindroom.coordination.db import Execute, Rows

TERMINAL = (MemberStatus.COMPLETED, MemberStatus.FAILED, MemberStatus.CANCELLED)
ACTIVE = (MemberStatus.QUEUED, MemberStatus.RUNNING, MemberStatus.AWAITING_APPROVAL)


def member_from_row(row: dict[str, Any]) -> CoordMember:
    """Read the member record with typed status and role."""
    row.update(
        status=MemberStatus(row["status"]),
        role=MemberRole(row["role"]),
        request=json.loads(row.pop("request_json")),
    )
    return CoordMember(**row)


def event_from_row(row: dict[str, Any]) -> CoordEvent:
    """Decode a stored event."""
    row.update(
        event_kind=CoordEventKind(row["event_kind"]),
        recipients=tuple(json.loads(row.pop("recipients_json"))),
        payload=json.loads(row.pop("payload_json")),
    )
    return CoordEvent(**row)


@dataclass
class Transaction:
    """Read and change one scope and collect work for the caller."""

    execute: Execute
    scope_id: str
    now: str
    new_id: Callable[[], str]
    claims: list[WakeClaim] = field(default_factory=list, init=False)
    denials: list[WakeDenied] = field(default_factory=list, init=False)
    owner_called: bool = field(default=False, init=False)

    def sql(self, statement: str, *params: object) -> Rows:
        """Bind the scope as the first parameter."""
        return self.execute(statement, (self.scope_id, *params))

    def scope(self) -> CoordScope:
        """Read the current scope."""
        row = self.sql("SELECT * FROM coord_scopes WHERE scope_id = ?").fetchone()
        if row is None:
            msg = f"Unknown coordination scope: {self.scope_id}"
            raise CoordinationError(msg)
        row.update(
            status=ScopeStatus(row["status"]),
            silent=bool(row["silent"]),
            authority=json.loads(row.pop("authority_json")),
        )
        return CoordScope(**row)

    def member(self, name: str) -> CoordMember:
        """Read the current member."""
        row = self.sql("SELECT * FROM coord_members WHERE scope_id = ? AND member_name = ?", name).fetchone()
        if row is None:
            msg = f"Unknown coordination member: {name}"
            raise MemberNotFoundError(msg)
        return member_from_row(row)

    def members(self) -> tuple[CoordMember, ...]:
        """Read members in name order."""
        return tuple(
            member_from_row(row)
            for row in self.sql(
                "SELECT * FROM coord_members WHERE scope_id = ? ORDER BY member_name",
            ).fetchall()
        )

    def require_open(self, activation_id: str | None = None) -> None:
        """Distinguish closed scopes from expired activations."""
        if self.scope().status != ScopeStatus.OPEN:
            msg = f"Coordination scope is closed: {self.scope_id}"
            raise ScopeClosedError(msg) if activation_id is None else StaleActivationError(msg)

    def fence(self, name: str, activation_id: str, *allowed: MemberStatus, settling: bool = False) -> CoordMember:
        """Require the current activation in one of the given states."""
        self.require_open(activation_id)
        try:
            member = self.member(name)
        except MemberNotFoundError as exc:
            raise StaleActivationError(str(exc)) from exc
        if settling and member.settling_activation_id == activation_id:
            return member
        if member.active_activation_id != activation_id or member.status not in allowed:
            msg = f"Stale activation for {name}"
            raise StaleActivationError(msg)
        return member

    def require_writer(self, name: str, activation_id: str | None) -> None:
        """Require an open scope and, for a worker turn, a running activation."""
        if activation_id is not None:
            self.fence(name, activation_id, MemberStatus.RUNNING)
            return
        self.require_open()
        if name not in (OWNER, SYSTEM):
            msg = f"Missing activation for {name}"
            raise StaleActivationError(msg)

    def add(
        self,
        name: str,
        agent: str,
        role: MemberRole,
        max_cost: float | None,
        request_json: str,
    ) -> CoordMember:
        """Insert an idle member and its cursor together."""
        self.sql(
            """INSERT INTO coord_members (scope_id, member_name, agent_name, role, max_cost_usd,
               request_json, status, created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?, 'idle', ?, ?)""",
            name,
            agent,
            role,
            max_cost,
            request_json,
            self.now,
            self.now,
        )
        self.sql("INSERT INTO coord_cursors (scope_id, member_name, updated_at) VALUES (?, ?, ?)", name, self.now)
        return self.member(name)

    def update_member(self, name: str, assignments: LiteralString, *values: object) -> None:
        """Update member fields and the modification time."""
        self.execute(
            f"UPDATE coord_members SET {assignments}, updated_at = ? WHERE scope_id = ? AND member_name = ?",  # noqa: S608
            (*values, self.now, self.scope_id, name),
        )

    def update_scope(self, assignments: LiteralString, *values: object) -> None:
        """Update scope fields and the modification time."""
        self.execute(
            f"UPDATE coord_scopes SET {assignments}, updated_at = ? WHERE scope_id = ?",  # noqa: S608
            (*values, self.now, self.scope_id),
        )

    def claim(self, member: CoordMember, sender: str) -> None:
        """Enforce ceilings and queue one activation."""
        name = member.member_name
        assert member.role == MemberRole.WORKER
        streak = 0
        if sender not in (SYSTEM, OWNER):
            source = self.member(sender)
            streak = (source.ping_pong_streak if source.last_wake_sender == name else 0) + 1
        scope = self.scope()
        reason = _denial(scope, member, streak)
        if reason is not None:
            denial = WakeDenied(name, reason)
            if denial not in self.denials:
                self.denials.append(denial)
            payload: dict[str, JsonValue] = {"member": name, "reason": reason, "wake_count": member.wake_count}
            if not any(event.payload == payload for event in self.events(kind=CoordEventKind.BUDGET_EXHAUSTED)):
                self.emit(CoordEventKind.BUDGET_EXHAUSTED, SYSTEM, (OWNER,), body=reason, payload=payload)
            return
        activation = self.new_id()
        self.update_member(
            name,
            "status = 'queued', active_activation_id = ?, wake_count = wake_count + 1, last_wake_sender = ?, ping_pong_streak = ?",
            activation,
            sender,
            streak,
        )
        self.update_scope("total_wakes = total_wakes + 1, quiescence_notified_seq = 0")
        self.execute(
            "UPDATE coord_cursors SET staged_seq = last_read_seq, updated_at = ? WHERE scope_id = ? AND member_name = ?",
            (self.now, self.scope_id, name),
        )
        self.unsubscribe(name)
        self.claims.append(WakeClaim(self.scope_id, name, activation))

    def unsubscribe(self, name: str) -> None:
        """Remove the member's wait, if any."""
        self.sql("DELETE FROM coord_subscriptions WHERE scope_id = ? AND member_name = ?", name)

    def events(self, after: int = 0, *, kind: CoordEventKind | None = None) -> Iterator[CoordEvent]:
        """Read scope events in sequence order."""
        query = "SELECT * FROM coord_events WHERE scope_id = ? AND seq > ?"
        rows = (
            self.sql(query + " ORDER BY seq", after)
            if kind is None
            else self.sql(query + " AND event_kind = ? ORDER BY seq", after, kind)
        )
        yield from map(event_from_row, rows.fetchall())

    def emit(
        self,
        kind: CoordEventKind,
        sender: str,
        recipients: tuple[str, ...] = (),
        *,
        body: str = "",
        topic: str | None = None,
        payload: dict[str, JsonValue] | None = None,
        activation_id: str | None = None,
    ) -> CoordEvent:
        """Append one event and claim matching waits in name order."""
        seq = self.latest_seq() + 1
        event = CoordEvent(
            self.scope_id,
            seq,
            kind,
            sender,
            recipients,
            topic,
            body,
            payload or {},
            activation_id,
            self.now,
        )
        self.sql(
            """INSERT INTO coord_events (scope_id, seq, event_kind, sender, recipients_json, topic, body, payload_json,
               activation_id, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            seq,
            kind,
            sender,
            json.dumps(recipients),
            topic,
            body,
            json.dumps(event.payload),
            activation_id,
            self.now,
        )
        self.update_scope("quiescence_notified_seq = 0")
        self.owner_called |= calls_owner(event)
        if kind not in (CoordEventKind.SCOPE_CLOSED, CoordEventKind.BUDGET_EXHAUSTED, CoordEventKind.SCOPE_QUIESCENT):
            for member in self.members():
                if member.role != MemberRole.WORKER:
                    continue
                if (member.status == MemberStatus.PARKED and self._matches(event, member.member_name)) or (
                    member.status in (MemberStatus.COMPLETED, MemberStatus.FAILED)
                    and addressed_to(event, member.member_name)
                ):
                    self.claim(member, sender)
        return event

    def latest_seq(self) -> int:
        """Read the newest sequence number, or zero for an empty scope."""
        row = self.sql("SELECT COALESCE(MAX(seq), 0) AS seq FROM coord_events WHERE scope_id = ?").fetchone()
        assert row is not None
        return row["seq"]

    def _matches(self, event: CoordEvent, name: str) -> bool:
        row = self.sql(
            "SELECT conditions_json FROM coord_subscriptions WHERE scope_id = ? AND member_name = ? AND after_seq < ?",
            name,
            event.seq,
        ).fetchone()
        return row is not None and wakes(
            tuple(map(WakeCondition.parse, json.loads(row["conditions_json"]))),
            event,
            name,
        )

    def check_quiescence(self) -> None:
        """Tell the owner once when there is no turn or timer that can make progress."""
        if self.scope().quiescence_notified_seq:
            return
        workers = tuple(member for member in self.members() if member.role == MemberRole.WORKER)
        if not workers or any(member.status in ACTIVE for member in workers):
            return
        if self.sql(
            "SELECT 1 FROM coord_subscriptions WHERE scope_id = ? AND deadline_ms IS NOT NULL LIMIT 1",
        ).fetchone():
            return
        event = self.emit(CoordEventKind.SCOPE_QUIESCENT, SYSTEM, (OWNER,))
        self.update_scope("quiescence_notified_seq = ?", event.seq)

    def cursor(self, member: str) -> tuple[int, int]:
        """Read the committed and staged positions."""
        row = self.sql(
            "SELECT last_read_seq, staged_seq FROM coord_cursors WHERE scope_id = ? AND member_name = ?",
            member,
        ).fetchone()
        if row is None:
            msg = f"Unknown coordination member: {member}"
            raise MemberNotFoundError(msg)
        return row["last_read_seq"], row["staged_seq"]

    def stage(self, member: str, events: tuple[CoordEvent, ...]) -> None:
        """Remember the newest item actually shown to the member."""
        if events:
            seq = events[-1].seq
            self.execute(
                "UPDATE coord_cursors SET staged_seq = CASE WHEN staged_seq < ? THEN ? ELSE staged_seq END, updated_at = ? WHERE scope_id = ? AND member_name = ?",
                (seq, seq, self.now, self.scope_id, member),
            )

    def result[T: Effects](self, result: T) -> T:
        """Attach the work from this transaction to its result."""
        return replace(
            result,
            wakes=tuple(self.claims),
            denied_wakes=tuple(self.denials),
            calls_owner=self.owner_called,
        )

    def state(self, key: str) -> StateEntry | None:
        """Read the current version of one value."""
        row = self.sql("SELECT * FROM coord_state WHERE scope_id = ? AND state_key = ?", key).fetchone()
        return _state_entry(row) if row is not None else None

    def list_state(self) -> tuple[StateEntry, ...]:
        """Read shared values in key order."""
        return tuple(
            map(_state_entry, self.sql("SELECT * FROM coord_state WHERE scope_id = ? ORDER BY state_key").fetchall()),
        )

    def set_state(
        self,
        member: str,
        key: str,
        value_json: str,
        expected: int | None,
        activation_id: str | None,
    ) -> StateWriteResult:
        """Write a matching version and notify interested members."""
        self.member(member)
        entry = self.state(key)
        version = entry.version if entry else 0
        if expected is not None and expected != version:
            return StateWriteResult(False, True, version)
        version += 1
        self.sql(
            """INSERT INTO coord_state (scope_id, state_key, value_json, version, updated_by, updated_at)
               VALUES (?, ?, ?, ?, ?, ?) ON CONFLICT (scope_id, state_key) DO UPDATE SET value_json = excluded.value_json,
               version = excluded.version, updated_by = excluded.updated_by, updated_at = excluded.updated_at""",
            key,
            value_json,
            version,
            member,
            self.now,
        )
        self.emit(
            CoordEventKind.STATE_CHANGED,
            member,
            payload={"key": key, "version": version},
            activation_id=activation_id,
        )
        return StateWriteResult(True, False, version)

    def close_scope(self, status: ScopeStatus) -> Effects:
        """Close the scope and fence all its turns."""
        self.require_open()
        self.update_scope("status = ?, closed_at = ?", status, self.now)
        self.execute(
            """UPDATE coord_members SET status = CASE WHEN status IN ('completed', 'failed', 'cancelled') THEN status
               ELSE 'cancelled' END, active_activation_id = NULL,
               settling_activation_id = NULL, updated_at = ? WHERE scope_id = ?""",
            (self.now, self.scope_id),
        )
        self.sql("DELETE FROM coord_subscriptions WHERE scope_id = ?")
        self.emit(CoordEventKind.SCOPE_CLOSED, SYSTEM, ("*",))
        return self.result(Effects())

    def fire_timers(self, now_ms: int) -> Effects:
        """Fire deadlines still due under the scope lock."""
        if self.scope().status != ScopeStatus.OPEN:
            return Effects()
        while row := self.sql(
            "SELECT member_name FROM coord_subscriptions WHERE scope_id = ? AND deadline_ms <= ? ORDER BY member_name LIMIT 1",
            now_ms,
        ).fetchone():
            name = row["member_name"]
            self.sql("UPDATE coord_subscriptions SET deadline_ms = NULL WHERE scope_id = ? AND member_name = ?", name)
            self.emit(CoordEventKind.TIMER_FIRED, SYSTEM, (name,))
        if self.denials:
            self.check_quiescence()
        return self.result(Effects())

    def operation[T: Effects](
        self,
        member: str,
        activation_id: str | None,
        kind: str,
        op_id: str | None,
        adapter: TypeAdapter[T],
        action: Callable[[Transaction], T],
    ) -> T:
        """Replay a recorded result before looking at the activation fence."""
        if op_id is not None:
            op_id = clean_text(op_id)
            row = self.sql("SELECT * FROM coord_ops WHERE scope_id = ? AND op_id = ?", op_id).fetchone()
            if row is not None:
                if (row["member_name"], row["op_kind"], row["activation_id"]) != (member, kind, activation_id):
                    msg = f"Coordination op_id is already used: {op_id}"
                    raise CoordinationError(msg)
                return adapter.validate_json(row["result_json"])
        self.require_writer(member, activation_id)
        result = self.result(action(self))
        if op_id is not None:
            self.sql(
                "INSERT INTO coord_ops (scope_id, op_id, member_name, op_kind, activation_id, result_json, created_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
                op_id,
                member,
                kind,
                activation_id,
                adapter.dump_json(result).decode(),
                self.now,
            )
        return result


def _state_entry(row: dict[str, Any]) -> StateEntry:
    row["value"] = json.loads(row.pop("value_json"))
    return StateEntry(**row)


def _denial(scope: CoordScope, member: CoordMember, streak: int) -> str | None:
    for hit, reason in (
        (scope.max_cost_usd is not None and scope.spent_cost_usd >= scope.max_cost_usd, "scope_cost_exhausted"),
        (member.max_cost_usd is not None and member.spent_cost_usd >= member.max_cost_usd, "member_cost_exhausted"),
        (scope.total_wakes >= scope.max_total_wakes, "scope_wake_limit"),
        (member.wake_count >= scope.max_wakes_per_member, "member_wake_limit"),
        (streak > scope.max_ping_pong_turns, "ping_pong_limit"),
    ):
        if hit:
            return reason
    return None
