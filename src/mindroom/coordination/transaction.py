"""Changes made while the scope is locked."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from mindroom.coordination.models import (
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
    WakeClaim,
    WakeDenied,
)

if TYPE_CHECKING:
    from collections.abc import Callable

    from mindroom.coordination.db import Execute, Rows

TERMINAL = (MemberStatus.COMPLETED, MemberStatus.FAILED, MemberStatus.CANCELLED)
ACTIVE = (MemberStatus.QUEUED, MemberStatus.RUNNING, MemberStatus.AWAITING_APPROVAL)


def member_from_row(row: dict[str, Any]) -> CoordMember:
    """Read the member record with typed status and role."""
    row.update(status=MemberStatus(row["status"]), role=MemberRole(row["role"]))
    return CoordMember(**row)


@dataclass
class Transaction:
    """Read and change one scope and collect work for the caller."""

    execute: Execute
    scope_id: str
    now: str
    new_id: Callable[[], str]
    claims: list[WakeClaim] = field(default_factory=list, init=False)
    denials: list[WakeDenied] = field(default_factory=list, init=False)

    def sql(self, statement: str, *params: object) -> Rows:
        """Bind the scope as the first parameter."""
        return self.execute(statement, (self.scope_id, *params))

    def scope(self) -> CoordScope:
        """Read the current scope."""
        row = self.sql("SELECT * FROM coord_scopes WHERE scope_id = ?").fetchone()
        if row is None:
            msg = f"Unknown coordination scope: {self.scope_id}"
            raise CoordinationError(msg)
        row.update(status=ScopeStatus(row["status"]), silent=bool(row["silent"]))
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

    def fence(self, name: str, activation_id: str, *allowed: MemberStatus) -> CoordMember:
        """Require the current activation in one of the given states."""
        self.require_open(activation_id)
        try:
            member = self.member(name)
        except MemberNotFoundError as exc:
            raise StaleActivationError(str(exc)) from exc
        if member.active_activation_id != activation_id or member.status not in allowed:
            msg = f"Stale activation for {name}"
            raise StaleActivationError(msg)
        return member

    def add(
        self,
        name: str,
        agent: str,
        role: MemberRole,
        subagent_id: str | None,
        max_cost: float | None,
    ) -> CoordMember:
        """Insert an idle member and its cursor together."""
        self.sql(
            """INSERT INTO coord_members (scope_id, member_name, agent_name, role, subagent_id, max_cost_usd,
               status, created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?, 'idle', ?, ?)""",
            name,
            agent,
            role,
            subagent_id,
            max_cost,
            self.now,
            self.now,
        )
        self.sql("INSERT INTO coord_cursors (scope_id, member_name, updated_at) VALUES (?, ?, ?)", name, self.now)
        return self.member(name)

    def claim(self, member: CoordMember, sender: str) -> None:
        """Queue one activation and consume its subscription and wake budget."""
        name = member.member_name
        activation = self.new_id()
        self.execute(
            """UPDATE coord_members SET status = 'queued', active_activation_id = ?, generation = generation + 1,
               wake_count = wake_count + 1, last_wake_sender = ?, updated_at = ? WHERE scope_id = ? AND member_name = ?""",
            (activation, sender, self.now, self.scope_id, name),
        )
        self.execute(
            "UPDATE coord_scopes SET total_wakes = total_wakes + 1, updated_at = ? WHERE scope_id = ?",
            (self.now, self.scope_id),
        )
        self.execute(
            "UPDATE coord_cursors SET staged_seq = last_read_seq, updated_at = ? WHERE scope_id = ? AND member_name = ?",
            (self.now, self.scope_id, name),
        )
        self.sql("DELETE FROM coord_subscriptions WHERE scope_id = ? AND member_name = ?", name)
        self.claims.append(WakeClaim(self.scope_id, name, activation, member.generation + 1))

    def effects(self) -> Effects:
        """Return the committed work in deterministic order."""
        return Effects(wakes=tuple(self.claims), denied_wakes=tuple(self.denials))
