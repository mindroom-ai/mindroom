"""Public operations on durable coordination scopes."""

from __future__ import annotations

import re
import time
from datetime import UTC, datetime
from typing import TYPE_CHECKING
from uuid import uuid4

from mindroom.coordination.db import Database
from mindroom.coordination.models import (
    MEMBER_NAME,
    OWNER,
    SYSTEM,
    CoordinationError,
    CoordMember,
    CoordScope,
    Created,
    Effects,
    MemberRole,
    MemberStatus,
    StaleActivationError,
)
from mindroom.coordination.transaction import Transaction
from mindroom.database_runtime import effective_store_database

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from mindroom.config.database import ResolvedStoreDatabase
    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths

_BAD_TEXT = re.compile(r"[\x00\ud800-\udfff]")


def _clean[T: (str, str | None)](value: T) -> T:
    return value if value is None else _BAD_TEXT.sub("\ufffd", value)


class CoordinationStore:
    """Keep coordination state across turns and process restarts."""

    def __init__(
        self,
        database: Path | ResolvedStoreDatabase,
        *,
        clock_ms: Callable[[], int] = lambda: time.time_ns() // 1_000_000,
        new_id: Callable[[], str] = lambda: uuid4().hex,
    ) -> None:
        self._db = Database(database)
        self.clock_ms = clock_ms
        self._new_id = new_id

    @classmethod
    def open(cls, runtime_paths: RuntimePaths, config: Config | None = None) -> CoordinationStore:
        """Use the workflow store's database settings and a separate SQLite file."""
        settings = effective_store_database(runtime_paths, "workflow_runs", config)
        if settings.backend == "postgres":
            return cls(settings)
        root = runtime_paths.control_state_root
        if root is None:
            msg = "Coordination requires a control state directory"
            raise CoordinationError(msg)
        return cls(root / "coordination" / "coordination.sqlite3")

    def _write[T](self, scope_id: str, action: Callable[[Transaction], T]) -> T:
        now = datetime.fromtimestamp(self.clock_ms() / 1000, UTC).isoformat(timespec="milliseconds")
        return self._db.transaction(scope_id, lambda execute: action(Transaction(execute, scope_id, now, self._new_id)))

    def _read[T](self, scope_id: str, action: Callable[[Transaction], T]) -> T:
        with self._db.read() as execute:
            return action(Transaction(execute, scope_id, "", self._new_id))

    def open_scope(
        self,
        owner_agent: str,
        room_id: str,
        requester_user_id: str,
        *,
        thread_id: str | None = None,
        silent: bool = False,
        title: str = "",
        max_cost_usd: float | None = None,
        max_total_wakes: int = 40,
        max_wakes_per_member: int = 12,
        max_ping_pong_turns: int = 6,
    ) -> Created[CoordScope]:
        """Create an empty scope with an idle owner."""
        scope_id = self._new_id()

        def create(tx: Transaction) -> Created[CoordScope]:
            tx.sql(
                """INSERT INTO coord_scopes (scope_id, owner_agent, room_id, requester_user_id, thread_id, silent,
                   title, status, max_cost_usd, max_total_wakes, max_wakes_per_member, max_ping_pong_turns,
                   created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?, 'open', ?, ?, ?, ?, ?, ?)""",
                _clean(owner_agent),
                _clean(room_id),
                _clean(requester_user_id),
                _clean(thread_id),
                int(silent),
                _clean(title),
                max_cost_usd,
                max_total_wakes,
                max_wakes_per_member,
                max_ping_pong_turns,
                tx.now,
                tx.now,
            )
            tx.add(OWNER, _clean(owner_agent), MemberRole.OWNER, None, None)
            return Created(tx.scope())

        return self._write(scope_id, create)

    def get_scope(self, scope_id: str) -> CoordScope:
        """Read a scope, including a closed one."""
        return self._read(scope_id, Transaction.scope)

    def add_member(
        self,
        scope_id: str,
        name: str,
        agent_name: str,
        *,
        subagent_id: str | None = None,
        max_cost_usd: float | None = None,
    ) -> Created[CoordMember]:
        """Register an idle worker."""
        if name in (OWNER, SYSTEM) or not MEMBER_NAME.fullmatch(name):
            msg = f"Invalid worker name: {name}"
            raise CoordinationError(msg)

        def add(tx: Transaction) -> Created[CoordMember]:
            tx.require_open()
            if tx.sql("SELECT 1 FROM coord_members WHERE scope_id = ? AND member_name = ?", name).fetchone():
                msg = f"Member already exists: {name}"
                raise CoordinationError(msg)
            return Created(tx.add(name, _clean(agent_name), MemberRole.WORKER, _clean(subagent_id), max_cost_usd))

        return self._write(scope_id, add)

    def get_member(self, scope_id: str, member_name: str) -> CoordMember:
        """Read a member without changing its activation."""
        return self._read(scope_id, lambda tx: tx.member(member_name))

    def list_members(self, scope_id: str) -> tuple[CoordMember, ...]:
        """Read the scope's members in name order."""
        return self._read(scope_id, Transaction.members)

    def claim_activation(
        self,
        scope_id: str,
        member_name: str,
        *,
        reason: str,  # noqa: ARG002 - Host reason for the claim.
        allow_from: tuple[MemberStatus, ...] = (MemberStatus.PARKED, MemberStatus.IDLE),
    ) -> Effects:
        """Queue a turn if the member is available and within its ceilings."""

        def claim(tx: Transaction) -> Effects:
            tx.require_open()
            member = tx.member(member_name)
            if (
                member.status in allow_from
                and member.active_activation_id is None
                and member.status != MemberStatus.CANCELLED
            ):
                tx.claim(member, SYSTEM)
            return tx.effects()

        return self._write(scope_id, claim)

    def mark_running(self, scope_id: str, member_name: str, activation_id: str) -> Effects:
        """Start a queued activation after the previous turn has settled."""

        def start(tx: Transaction) -> Effects:
            member = tx.fence(member_name, activation_id, MemberStatus.QUEUED)
            if member.settling_activation_id is not None:
                msg = f"Previous activation is still settling for {member_name}"
                raise StaleActivationError(msg)
            tx.execute(
                "UPDATE coord_members SET status = 'running', updated_at = ? WHERE scope_id = ? AND member_name = ?",
                (tx.now, scope_id, member_name),
            )
            return tx.effects()

        return self._write(scope_id, start)

    def close(self) -> None:
        """Release the database reference."""
        self._db.close()
