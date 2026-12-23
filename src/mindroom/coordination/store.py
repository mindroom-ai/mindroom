"""Public operations on durable coordination scopes."""

from __future__ import annotations

import json
import math
import time
from datetime import UTC, datetime
from itertools import islice
from typing import TYPE_CHECKING, Concatenate, Literal
from uuid import uuid4

from pydantic import TypeAdapter

from mindroom.coordination.activation import cancel, recover, settle, transition
from mindroom.coordination.db import Database
from mindroom.coordination.models import (
    MEMBER_NAME,
    OWNER,
    SYSTEM,
    BudgetExhaustedError,
    CoordEvent,
    CoordEventKind,
    CoordinationError,
    CoordMember,
    CoordScope,
    EventAddress,
    ScopeStatus,
    SendResult,
    StateEntry,
    StateWriteResult,
    WakeClaim,
    WakeCondition,
    calls_owner,
    clean_json,
    clean_text,
    visible,
    wakes,
)
from mindroom.coordination.models import MemberStatus as Status
from mindroom.coordination.transaction import TERMINAL, Transaction
from mindroom.database_runtime import effective_store_database

if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Mapping
    from pathlib import Path

    from pydantic import JsonValue

    from mindroom.config.database import ResolvedStoreDatabase
    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.coordination.db import Execute
    from mindroom.tool_jobs.conversation_key import ConversationKey

_SEND = TypeAdapter(SendResult)
_PARK = TypeAdapter(bool)
_STATE = TypeAdapter(StateWriteResult)


class CoordinationStore:
    """Keep coordination state across turns and process restarts."""

    def __init__(
        self,
        database: Path | ResolvedStoreDatabase,
        *,
        clock_ms: Callable[[], int] = lambda: time.time_ns() // 1_000_000,
    ) -> None:
        self._db = Database(database)
        self.clock_ms = clock_ms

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

    def _write[T, **P](
        self,
        scope_id: str,
        action: Callable[Concatenate[Transaction, P], T],
        /,
        *args: P.args,
        **kwargs: P.kwargs,
    ) -> T:
        now = datetime.fromtimestamp(self.clock_ms() / 1000, UTC).isoformat(timespec="milliseconds")

        def mutate(execute: Execute) -> T:
            return action(Transaction(execute, scope_id, now), *args, **kwargs)

        return self._db.transaction(scope_id, mutate)

    def _read[T, **P](
        self,
        scope_id: str,
        action: Callable[Concatenate[Transaction, P], T],
        /,
        *args: P.args,
        **kwargs: P.kwargs,
    ) -> T:
        with self._db.connection() as run:
            return action(Transaction(run, scope_id, ""), *args, **kwargs)

    def open_scope(
        self,
        owner_agent: str,
        room_id: str,
        requester_user_id: str,
        *,
        recipient: str,
        authority: Mapping[str, JsonValue],
        thread_id: str | None = None,
        source_event_id: str | None = None,
        silent: bool = False,
        title: str = "",
        max_cost_usd: float | None = None,
        max_total_wakes: int = 40,
        max_wakes_per_member: int = 12,
        max_ping_pong_turns: int = 6,
    ) -> CoordScope:
        """Create an empty scope with an idle owner."""
        scope_id = uuid4().hex

        def create(tx: Transaction) -> CoordScope:
            tx.sql(
                """INSERT INTO coord_scopes (scope_id, room_id, requester_user_id, thread_id, silent, recipient, authority_json,
                   title, source_event_id, status, max_cost_usd, max_total_wakes, max_wakes_per_member, max_ping_pong_turns,
                   created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'open', ?, ?, ?, ?, ?, ?)""",
                clean_text(room_id),
                clean_text(requester_user_id),
                clean_text(thread_id),
                int(silent),
                clean_text(recipient),
                json.dumps(clean_json(dict(authority)), allow_nan=False),
                clean_text(title),
                clean_text(source_event_id),
                max_cost_usd,
                max_total_wakes,
                max_wakes_per_member,
                max_ping_pong_turns,
                tx.now,
                tx.now,
            )
            tx.add(OWNER, clean_text(owner_agent), None, "{}")
            return tx.scope()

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
        request: Mapping[str, JsonValue],
        source_event_id: str | None = None,
        max_cost_usd: float | None = None,
    ) -> None:
        """Register a worker and claim its first turn in the same transaction."""
        if name in (OWNER, SYSTEM) or not MEMBER_NAME.fullmatch(name):
            msg = f"Invalid worker name: {name}"
            raise CoordinationError(msg)

        def add(tx: Transaction) -> None:
            tx.require_open()
            if tx.sql("SELECT 1 FROM coord_members WHERE scope_id = ? AND member_name = ?", name).fetchone():
                msg = f"Member already exists: {name}"
                raise CoordinationError(msg)
            member = tx.add(
                name,
                clean_text(agent_name),
                max_cost_usd,
                json.dumps(clean_json(dict(request)), allow_nan=False),
            )
            tx.claim(member, OWNER)
            if tx.denials:
                raise BudgetExhaustedError(tx.denials[0].reason)
            if source_event_id is not None:
                tx.update_scope("source_event_id = ?", clean_text(source_event_id))

        return self._write(scope_id, add)

    def get_member(self, scope_id: str, member_name: str) -> CoordMember:
        """Read a member without changing its activation."""
        return self._read(scope_id, Transaction.member, member_name)

    def list_members(self, scope_id: str) -> tuple[CoordMember, ...]:
        """Read the scope's members in name order."""
        return self._read(scope_id, Transaction.members)

    def mark_running(self, scope_id: str, member_name: str, activation_id: str, *, subagent_id: str) -> None:
        """Start a queued activation or acknowledge an already running turn."""
        return self._write(
            scope_id,
            transition,
            member_name,
            activation_id,
            Status.QUEUED,
            Status.RUNNING,
            subagent_id=subagent_id,
        )

    def mark_awaiting_approval(self, scope_id: str, member_name: str, activation_id: str) -> None:
        """Pause a running activation for approval and notify the owner."""
        return self._write(scope_id, transition, member_name, activation_id, Status.RUNNING, Status.AWAITING_APPROVAL)

    def resume_from_approval(self, scope_id: str, member_name: str, activation_id: str) -> None:
        """Resume the same activation after approval."""
        return self._write(scope_id, transition, member_name, activation_id, Status.AWAITING_APPROVAL, Status.RUNNING)

    def settle_activation(
        self,
        scope_id: str,
        member_name: str,
        activation_id: str,
        *,
        outcome: Literal["completed", "failed", "cancelled"],
        cost_usd: float = 0.0,
        summary: str | None = None,
        error: str | None = None,
    ) -> None:
        """Record turn cost once and release a parked or terminal activation."""
        if not math.isfinite(cost_usd) or cost_usd < 0 or outcome not in TERMINAL:
            msg = "Invalid activation settlement"
            raise CoordinationError(msg)

        return self._write(scope_id, settle, member_name, activation_id, outcome, cost_usd, summary, error)

    def cancel_member(self, scope_id: str, member_name: str, *, reason: str = "cancelled") -> None:
        """Cancel a live member and notify waiters."""
        return self._write(scope_id, cancel, member_name, reason)

    def close_scope(self, scope_id: str, *, status: ScopeStatus = ScopeStatus.CLOSED) -> None:
        """Close the scope and fence all its turns."""
        if status not in (ScopeStatus.CLOSED, ScopeStatus.CANCELLED):
            msg = "A scope must close as closed or cancelled"
            raise CoordinationError(msg)

        return self._write(scope_id, Transaction.close_scope, status)

    def send(
        self,
        scope_id: str,
        sender: str,
        recipients: Collection[str],
        body: str,
        *,
        topic: str | None = None,
        source_event_id: str | None = None,
        activation_id: str | None = None,
        op_id: str | None = None,
    ) -> SendResult:
        """Write a message and claim any wakes it triggers."""

        def append(tx: Transaction) -> SendResult:
            targets = tuple(dict.fromkeys(map(clean_text, recipients)))
            if not targets:
                msg = "A message needs a recipient"
                raise CoordinationError(msg)
            for target in targets:
                if target != "*" and tx.member(target).status == Status.CANCELLED:
                    msg = f"Member is cancelled: {target}"
                    raise CoordinationError(msg)
            if sender == OWNER and source_event_id is not None:
                tx.update_scope("source_event_id = ?", clean_text(source_event_id))
            event = tx.emit(
                CoordEventKind.MESSAGE,
                sender,
                targets,
                body=clean_text(body),
                topic=clean_text(topic),
                activation_id=activation_id,
            )
            return SendResult(event, tuple(tx.denials))

        return self._write(scope_id, Transaction.operation, sender, activation_id, "send", op_id, _SEND, append)

    def check_and_park(
        self,
        scope_id: str,
        member_name: str,
        conditions: Collection[str],
        *,
        activation_id: str,
        deadline_ms: int | None = None,
        op_id: str | None = None,
    ) -> bool:
        """Install a wait only when no visible unread event matches it."""

        def park(tx: Transaction) -> bool:
            parsed = tuple(WakeCondition.parse(clean_text(condition)) for condition in conditions)
            if not parsed and deadline_ms is None:
                msg = "A park needs a condition or deadline"
                raise CoordinationError(msg)
            member = tx.member(member_name)
            if any(wakes(parsed, event, member_name) for event in tx.events(member.last_read_seq)):
                return False
            tx.update_member(
                member_name,
                "status = 'parked', active_activation_id = NULL, settling_activation_id = ?",
                activation_id,
            )
            tx.sql(
                """INSERT INTO coord_subscriptions (scope_id, member_name, conditions_json,
                   deadline_ms, created_at) VALUES (?, ?, ?, ?, ?)""",
                member_name,
                json.dumps(list(map(str, parsed))),
                deadline_ms,
                tx.now,
            )
            tx.check_quiescence()
            return True

        if member_name == OWNER:
            msg = "The owner cannot park"
            raise CoordinationError(msg)
        return self._write(scope_id, Transaction.operation, member_name, activation_id, "park", op_id, _PARK, park)

    def read_inbox(
        self,
        scope_id: str,
        member_name: str,
        *,
        limit: int = 50,
        stage: bool = True,
    ) -> tuple[CoordEvent, ...]:
        """Read the oldest unread messages and optionally stage their cursor."""

        def read(tx: Transaction) -> tuple[CoordEvent, ...]:
            member = tx.member(member_name)
            events = tuple(
                islice((event for event in tx.events(member.last_read_seq) if visible(event, member_name)), limit),
            )
            if stage and tx.scope().status == ScopeStatus.OPEN:
                tx.stage(member, events)
            return events

        return (self._write if stage else self._read)(scope_id, read)

    def commit_cursor(
        self,
        scope_id: str,
        member_name: str,
        up_to_seq: int,
        *,
        activation_id: str | None = None,
    ) -> None:
        """Commit only a cursor that was staged in this activation."""

        def commit(tx: Transaction) -> None:
            tx.require_writer(member_name, activation_id)
            member = tx.member(member_name)
            if up_to_seq > member.staged_seq:
                msg = "Cannot commit past the staged cursor"
                raise CoordinationError(msg)
            if up_to_seq > member.last_read_seq:
                tx.update_member(member_name, "last_read_seq = ?", up_to_seq)

        return self._write(scope_id, commit)

    def read_history(
        self,
        scope_id: str,
        *,
        since_seq: int = 0,
        limit: int = 50,
        topic: str | None = None,
    ) -> tuple[CoordEvent, ...]:
        """Read the scope log without touching member cursors."""
        topic = clean_text(topic)
        return self._read(
            scope_id,
            lambda tx: tuple(
                islice((event for event in tx.events(since_seq) if topic is None or event.topic == topic), limit),
            ),
        )

    def get_state(self, scope_id: str, key: str) -> StateEntry | None:
        """Read one shared value and its version."""
        return self._read(scope_id, Transaction.state, clean_text(key))

    def list_state(self, scope_id: str) -> tuple[StateEntry, ...]:
        """Read the shared values in key order."""
        return self._read(scope_id, Transaction.list_state)

    def set_state(
        self,
        scope_id: str,
        member_name: str,
        key: str,
        value: JsonValue,
        *,
        expected_version: int | None = None,
        activation_id: str | None = None,
        op_id: str | None = None,
    ) -> StateWriteResult:
        """Update a shared value if its version still matches."""

        def save(tx: Transaction) -> StateWriteResult:
            tx.member(member_name)
            state_key = clean_text(key)
            entry = tx.state(state_key)
            version = entry.version if entry else 0
            if expected_version is not None and expected_version != version:
                return StateWriteResult(False, True, version)
            version += 1
            tx.sql(
                """INSERT INTO coord_state (scope_id, state_key, value_json, version, updated_by, updated_at)
                   VALUES (?, ?, ?, ?, ?, ?) ON CONFLICT (scope_id, state_key) DO UPDATE SET value_json = excluded.value_json,
                   version = excluded.version, updated_by = excluded.updated_by, updated_at = excluded.updated_at""",
                state_key,
                json.dumps(clean_json(value), allow_nan=False),
                version,
                member_name,
                tx.now,
            )
            tx.emit(
                CoordEventKind.STATE_CHANGED,
                member_name,
                payload={"key": state_key, "version": version},
                activation_id=activation_id,
            )
            return StateWriteResult(True, False, version)

        return self._write(scope_id, Transaction.operation, member_name, activation_id, "state", op_id, _STATE, save)

    def due_scopes(self) -> tuple[str, ...]:
        """Find scopes with a deadline to check under their write lock."""
        rows = self._db.rows(
            "SELECT DISTINCT scope_id FROM coord_subscriptions WHERE deadline_ms <= ? ORDER BY scope_id",
            self.clock_ms(),
        )
        return tuple(row["scope_id"] for row in rows)

    def fire_timers(self, scope_id: str) -> None:
        """Fire timers still due in this scope under the scope lock."""
        return self._write(scope_id, Transaction.fire_timers, self.clock_ms())

    def earliest_deadline_ms(self) -> int | None:
        """Read the next persisted deadline, if any."""
        (row,) = self._db.rows("SELECT MIN(deadline_ms) AS deadline FROM coord_subscriptions")
        return row["deadline"]

    def recover(self, continuing: Collection[str]) -> None:
        """Recover open scopes once the host knows which jobs will continue."""
        rows = self._db.rows("SELECT scope_id FROM coord_scopes WHERE status = 'open' ORDER BY scope_id")
        for row in rows:
            self._write(row["scope_id"], recover, continuing)

    def queued_claims(self) -> tuple[WakeClaim, ...]:
        """Read the activations that can start now."""
        rows = self._db.rows(
            """SELECT m.scope_id, m.member_name, m.active_activation_id AS activation_id
               FROM coord_members m JOIN coord_scopes s ON m.scope_id = s.scope_id
               WHERE s.status = 'open' AND m.status = 'queued' AND m.settling_activation_id IS NULL
               ORDER BY m.scope_id, m.member_name""",
        )
        return tuple(WakeClaim(**row) for row in rows)

    def owner_calls(self) -> tuple[tuple[str, int], ...]:
        """Read the newest pending owner call in each open scope."""
        rows = self._db.rows(
            """SELECT e.scope_id, e.seq, e.event_kind, e.sender, e.recipients_json
               FROM coord_events e JOIN coord_scopes s ON e.scope_id = s.scope_id
               JOIN coord_members c ON c.scope_id = e.scope_id AND c.member_name = 'owner'
               WHERE s.status = 'open' AND e.seq > c.last_read_seq ORDER BY e.scope_id, e.seq""",
        )
        pending: dict[str, int] = {}
        for row in rows:
            address = EventAddress(row["event_kind"], row["sender"], tuple(json.loads(row["recipients_json"])))
            if calls_owner(address):
                pending[row["scope_id"]] = row["seq"]
        return tuple(pending.items())

    def has_waiting_scope(self, key: ConversationKey) -> bool:
        """Look up an unfinished worker in the given conversation."""
        thread = "s.thread_id IS NULL" if key.thread_id is None else "s.thread_id = ?"
        params = () if key.thread_id is None else (clean_text(key.thread_id),)
        return bool(
            self._db.rows(
                f"""SELECT 1 FROM coord_scopes s JOIN coord_members m ON s.scope_id = m.scope_id
                WHERE s.recipient = ? AND s.room_id = ? AND s.requester_user_id = ? AND s.silent = ?
                AND s.status = 'open' AND m.status IN ('queued', 'running', 'awaiting_approval', 'parked')
                AND {thread} LIMIT 1""",  # noqa: S608
                clean_text(key.recipient),
                clean_text(key.room_id),
                clean_text(key.requester_id),
                int(key.silent),
                *params,
            ),
        )

    def close(self) -> None:
        """Release the database reference."""
        self._db.close()
