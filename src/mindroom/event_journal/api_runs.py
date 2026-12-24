"""Durable runs and their ordered public events, fenced by the current server's ownership."""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Literal
from uuid import uuid4

if TYPE_CHECKING:
    from collections.abc import Sequence

    from .backend import Transaction, TransactionBackend

__all__ = ["ApiRun", "ApiRunEvent", "ApiRunStore", "EndState", "recorded_calls", "storable_run_text"]

_RETENTION = timedelta(days=30)

type EndState = Literal["completed", "failed", "cancelled"]


@dataclass(frozen=True, slots=True)
class ApiRun:
    """A snapshot of the run row; it confers no right to update it."""

    id: str
    caller: str
    idempotency_key: str
    requester_id: str | None
    agent: str
    input: str
    session_id: str
    state: str
    cancel_requested: bool
    owner: str
    restarts: int
    idle_restarts: int
    last_event: int
    output: str | None
    error: str | None
    cost_usd: float | None
    created_at: str
    ended_at: str | None


@dataclass(frozen=True, slots=True)
class ApiRunEvent:
    """One durable SSE frame, excluding the run ID which the URL supplies."""

    number: int
    kind: str
    data: dict


def recorded_calls(events: Sequence[ApiRunEvent], *, before: int | None = None) -> list[tuple[dict, dict | None]]:
    """Pair each started call with its result, optionally selecting starts before a cursor."""
    results = {e.data["call_id"]: e.data for e in events if e.kind == "tool_finished"}
    return [
        (e.data, results.get(e.data["call_id"]))
        for e in events
        if e.kind == "tool_started" and (before is None or e.number < before)
    ]


def storable_run_text(text: str) -> str:
    """Replace characters that cannot round-trip through both journal databases."""
    return text.replace("\x00", "�").encode("utf-8", "replace").decode()


def _insert_event(tx: Transaction, run_id: str, number: int, kind: str, data: dict) -> None:
    data = {key: storable_run_text(value) if isinstance(value, str) else value for key, value in data.items()}
    tx.execute(
        "INSERT INTO api_run_events (run_id, number, kind, data) VALUES (?, ?, ?, ?)",
        (run_id, number, kind, json.dumps(data)),
    )


@dataclass(frozen=True, slots=True)
class ApiRunStore:
    """The API's slice of the shared journal."""

    backend: TransactionBackend

    async def submit(
        self,
        owner: str,
        caller: str,
        requester_id: str | None,
        key: str | None,
        agent: str,
        prompt: str,
    ) -> tuple[ApiRun, bool]:
        """Create a run, or return the row already associated with the caller's key."""
        now, run_id = datetime.now(UTC), uuid4().hex
        key = run_id if key is None else key

        def write(tx: Transaction) -> tuple[ApiRun, bool]:
            tx.execute("DELETE FROM api_runs WHERE ended_at < ?", ((now - _RETENTION).isoformat(),))
            row = tx.fetchone(
                """INSERT INTO api_runs (id, caller, idempotency_key, requester_id, agent, input,
                   session_id, owner, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                   ON CONFLICT (caller, idempotency_key) DO NOTHING RETURNING *""",
                (run_id, caller, key, requester_id, agent, prompt, f"api-run:{run_id}", owner, now.isoformat()),
            )
            if row is not None:
                return ApiRun(**row), True
            row = tx.fetchone("SELECT * FROM api_runs WHERE caller=? AND idempotency_key=?", (caller, key))
            assert row is not None
            return ApiRun(**row), False

        return await self.backend.write(write)

    async def get(self, run_id: str, caller: str) -> ApiRun | None:
        """Read this caller's run without disclosing another caller's IDs."""
        row = await self.backend.read(
            lambda tx: tx.fetchone("SELECT * FROM api_runs WHERE id=? AND caller=?", (run_id, caller)),
        )
        return ApiRun(**row) if row is not None else None

    async def replay(self, caller: str, key: str) -> ApiRun | None:
        """Read a retained idempotency key before checking access for a new turn."""
        cutoff = (datetime.now(UTC) - _RETENTION).isoformat()
        sql = "SELECT * FROM api_runs WHERE caller=? AND idempotency_key=? AND (ended_at IS NULL OR ended_at>=?)"
        row = await self.backend.read(lambda tx: tx.fetchone(sql, (caller, key, cutoff)))
        return ApiRun(**row) if row is not None else None

    async def take_over(self, owner: str) -> tuple[ApiRun, ...]:
        """Claim interrupted runs after the runtime acquired the journal."""
        rows = await self.backend.write(
            lambda tx: tx.fetchall(
                """UPDATE api_runs SET owner=?, restarts=restarts+1, idle_restarts=idle_restarts+1
               WHERE state='running' RETURNING *""",
                (owner,),
            ),
        )
        return tuple(ApiRun(**row) for row in rows)

    async def events(self, run_id: str, after: int, through: int | None = None) -> tuple[ApiRunEvent, ...]:
        """Read durable frames in order up to the follower's snapshot."""
        rows = await self.backend.read(
            lambda tx: tx.fetchall(
                """SELECT number, kind, data FROM api_run_events
                   WHERE run_id=? AND number>? AND number<=COALESCE(?, number) ORDER BY number""",
                (run_id, after, through),
            ),
        )
        return tuple(ApiRunEvent(row["number"], row["kind"], json.loads(row["data"])) for row in rows)

    async def unknown_calls(self, row: ApiRun) -> list[dict[str, str]]:
        """Report unmatched starts, excluding calls that may still be running on this server."""
        if row.ended_at is None and not row.restarts:
            return []
        events = await self.events(row.id, 0, row.last_event)
        before = max((e.number for e in events if e.kind == "restarted"), default=0) if row.ended_at is None else None
        return [
            {"call_id": start["call_id"], "tool": start["tool"]}
            for start, result in recorded_calls(events, before=before)
            if result is None
        ]

    async def append(self, run_id: str, owner: str, kind: str, data: dict) -> int | None:
        """Allocate a number and commit its frame; a refused start must not run a tool."""

        def write(tx: Transaction) -> int | None:
            row = tx.fetchone(
                """UPDATE api_runs SET last_event=last_event+1,
                   idle_restarts=CASE WHEN ? THEN 0 ELSE idle_restarts END
                   WHERE id=? AND owner=? AND state='running' AND (NOT ? OR NOT cancel_requested)
                   RETURNING last_event""",
                (kind == "tool_finished", run_id, owner, kind == "tool_started"),
            )
            if row is None:
                return None
            _insert_event(tx, run_id, row["last_event"], kind, data)
            return row["last_event"]

        written = await self.backend.write(write)
        if written is None and kind == "tool_started":
            raise asyncio.CancelledError
        return written

    async def cancel(self, run_id: str, owner: str, caller: str) -> ApiRun | None:
        """Commit a cancel before interrupting the task; leave an ended row unchanged."""

        def write(tx: Transaction) -> ApiRun | None:
            row = tx.fetchone(
                """UPDATE api_runs SET cancel_requested=TRUE WHERE id=? AND owner=? AND caller=?
                   AND state='running' RETURNING *""",
                (run_id, owner, caller),
            )
            if row is None:
                row = tx.fetchone(
                    "SELECT * FROM api_runs WHERE id=? AND caller=? AND ended_at IS NOT NULL",
                    (run_id, caller),
                )
            return ApiRun(**row) if row is not None else None

        return await self.backend.write(write)

    async def end(
        self,
        run_id: str,
        owner: str,
        state: EndState,
        *,
        output: str | None = None,
        error: str | None = None,
        cost_usd: float | None = None,
    ) -> int | None:
        """End once, in the same transaction as the final event, without overriding a saved cancel."""
        output = storable_run_text(output) if output is not None else None
        error = storable_run_text(error) if error is not None else None

        def write(tx: Transaction) -> int | None:
            row = tx.fetchone(
                """UPDATE api_runs SET state=CASE WHEN cancel_requested THEN 'cancelled' ELSE ? END,
                   output=CASE WHEN cancel_requested THEN NULL ELSE ? END,
                   error=CASE WHEN cancel_requested THEN NULL ELSE ? END,
                   cost_usd=?, ended_at=?, last_event=last_event+1
                   WHERE id=? AND owner=? AND state='running' RETURNING state, output, error, last_event""",
                (state, output, error, cost_usd, datetime.now(UTC).isoformat(), run_id, owner),
            )
            if row is None:
                return None
            _insert_event(
                tx,
                run_id,
                row["last_event"],
                "ended",
                {key: row[key] for key in ("state", "output", "error")},
            )
            return row["last_event"]

        return await self.backend.write(write)
