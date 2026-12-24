"""Durable runs and their ordered public events, fenced by the current server's ownership."""

from __future__ import annotations

import asyncio
import json
import time
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Literal
from uuid import uuid4

from . import approval_calls
from .approval_cards import ApprovalDecisionMetadata

if TYPE_CHECKING:
    from collections.abc import Sequence

    from .approval_calls import ApprovalCall, DecisionStatus
    from .backend import Transaction, TransactionBackend

__all__ = ["ApiRun", "ApiRunEvent", "ApiRunStore", "ApprovalAnswer", "EndState", "recorded_calls", "storable_run_text"]

_RETENTION = timedelta(days=30)

type ApprovalAnswer = Literal["accepted", "missing", "conflict", "unowned"]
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


def _open_approvals(tx: Transaction, run_id: str) -> list[dict]:
    pending = set(approval_calls.undecided_tool_call_ids(tx, approval_id=run_id, generation=0))
    if not pending:
        return []
    rows = tx.fetchall(
        "SELECT data FROM api_run_events WHERE run_id=? AND kind='approval_requested' ORDER BY number",
        (run_id,),
    )
    return [data for row in rows if (data := json.loads(row["data"]))["approval_id"] in pending]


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
            cutoff = ((now - _RETENTION).isoformat(),)
            tx.execute(
                "DELETE FROM approval_calls WHERE owner_id IN (SELECT id FROM api_runs WHERE ended_at<?)",
                cutoff,
            )
            tx.execute("DELETE FROM api_runs WHERE ended_at<?", cutoff)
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
                """UPDATE api_runs SET owner=?,
                   restarts=restarts+CASE WHEN state='running' THEN 1 ELSE 0 END,
                   idle_restarts=idle_restarts+CASE WHEN state='running' THEN 1 ELSE 0 END
                   WHERE state IN ('running', 'waiting') RETURNING *""",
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

    async def ask(
        self,
        run_id: str,
        owner: str,
        approver: str,
        calls: Sequence[tuple[ApprovalCall, dict | None]],
    ) -> int:
        """Commit an entire pause, publishing only the calls that policy left undecided."""
        count = sum(call.decision is None for call, _ in calls)

        def write(tx: Transaction) -> int:
            row = tx.fetchone(
                """UPDATE api_runs SET state=?, last_event=last_event+?
                   WHERE id=? AND owner=? AND state='running' AND NOT cancel_requested RETURNING last_event""",
                ("waiting" if count else "running", count, run_id, owner),
            )
            if row is None:
                raise asyncio.CancelledError
            number = row["last_event"] - count
            for call, arguments in calls:
                key = approval_calls.CallKey.detached(run_id, call.tool_call_id)
                # The table's CHECK uses 'job' for detached runs of this kind; actual tool jobs use prefixed IDs.
                inserted = approval_calls.insert_detached(
                    tx,
                    approver,
                    call=key,
                    owner_kind="job",
                    tool_name=call.tool_name,
                    invoking_agent=call.invoking_agent,
                    toolkit_name=call.toolkit_name,
                    approver_user_id=approver,
                    expires_at_ns=call.expires_at_ns,
                    arguments_digest=call.arguments_digest,
                )
                assert inserted, "an API pause ID must be new"
                if call.decision is None:
                    number += 1
                    _insert_event(
                        tx,
                        run_id,
                        number,
                        "approval_requested",
                        {
                            "approval_id": call.tool_call_id,
                            "tool": call.tool_name,
                            "agent": call.invoking_agent,
                            "arguments": arguments,
                            "expires_at": datetime.fromtimestamp(call.expires_at_ns / 1e9, UTC).isoformat(),
                        },
                    )
                else:
                    tx.execute(
                        "UPDATE approval_calls SET decision=?, reason=? WHERE owner_id=? AND generation=0 AND tool_call_id=?",
                        (call.decision.value, call.reason, run_id, call.tool_call_id),
                    )
            return number

        return await self.backend.write(write)

    async def decide(
        self,
        run_id: str,
        owner: str,
        approval_id: str,
        status: DecisionStatus,
        reason: str | None,
        resolved_by: str | None,
    ) -> tuple[ApprovalAnswer, int | None]:
        """Save one decision and its event, or accept a retry of an authenticated answer."""

        def write(tx: Transaction) -> tuple[ApprovalAnswer, int | None]:
            row = tx.fetchone(
                """SELECT calls.*, runs.cancel_requested FROM approval_calls AS calls
                   JOIN api_runs AS runs ON runs.id=calls.owner_id WHERE runs.id=? AND generation=0 AND tool_call_id=?""",
                (run_id, approval_id),
            )
            if row is None or (resolved_by is not None and row["approver_user_id"] != resolved_by):
                return "missing", None
            if row["cancel_requested"]:
                return "conflict", None
            if row["decision"] is not None:
                return (
                    "accepted" if row["decision"] == status and row["resolved_by"] is not None else "conflict"
                ), None
            now = time.time_ns()
            if (
                status == "approved"
                and now < row["expires_at_ns"]
                and not any(
                    item["approval_id"] == approval_id and item["arguments"] is not None
                    for item in _open_approvals(tx, run_id)
                )
            ):
                return "conflict", None
            fenced = tx.fetchone(
                """UPDATE api_runs SET last_event=last_event+1
                   WHERE id=? AND owner=? AND state='waiting' AND NOT cancel_requested RETURNING last_event""",
                (run_id, owner),
            )
            if fenced is None:
                return "unowned", None
            key = approval_calls.CallKey.detached(run_id, approval_id)
            approval_calls.resolve_call(
                tx,
                key,
                requested=status,
                now_ns=now,
                reason=storable_run_text(reason) if reason is not None else None,
                metadata=ApprovalDecisionMetadata(resolved_by=resolved_by),
            )
            saved = approval_calls.detached_decision(tx, row["principal_id"], key)
            assert saved is not None
            number = fenced["last_event"]
            if not approval_calls.undecided_tool_call_ids(tx, approval_id=run_id, generation=0):
                tx.execute("UPDATE api_runs SET state='running' WHERE id=?", (run_id,))
            _insert_event(
                tx,
                run_id,
                number,
                "approval_decided",
                {
                    "approval_id": approval_id,
                    "decision": saved.status,
                    "reason": saved.reason,
                },
            )
            return ("accepted" if saved.status == status else "conflict"), number

        return await self.backend.write(write)

    async def open_approvals(self, run_id: str) -> list[dict]:
        """Return the public requests that have not been answered yet."""
        return await self.backend.read(lambda tx: _open_approvals(tx, run_id))

    async def approval_answers(self, run_id: str, pause_ids: tuple[str, ...]) -> tuple[ApprovalCall, ...]:
        """Read the matching calls of a persisted pause, including ones still open."""
        rows = await self.backend.read(
            lambda tx: tx.fetchall(
                "SELECT * FROM approval_calls WHERE owner_id=? AND generation=0 ORDER BY call_ordinal",
                (run_id,),
            ),
        )
        return tuple(
            approval_calls.reply_call({**row, "human_approval_required": row["resolved_by"] is not None})
            for row in rows
            if row["tool_call_id"] in pause_ids
        )

    async def cancel(self, run_id: str, owner: str, caller: str) -> ApiRun | None:
        """Commit a cancel before interrupting the task; leave an ended row unchanged."""

        def write(tx: Transaction) -> ApiRun | None:
            row = tx.fetchone(
                """UPDATE api_runs SET cancel_requested=TRUE WHERE id=? AND owner=? AND caller=?
                   AND state IN ('running', 'waiting') RETURNING *""",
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
                   WHERE id=? AND owner=? AND state IN ('running', 'waiting') RETURNING state, output, error, last_event""",
                (state, output, error, cost_usd, datetime.now(UTC).isoformat(), run_id, owner),
            )
            if row is None:
                return None
            approval_calls.deny_pending(tx, owner_id=run_id, reason="The run ended before an approval decision.")
            _insert_event(
                tx,
                run_id,
                row["last_event"],
                "ended",
                {key: row[key] for key in ("state", "output", "error")},
            )
            return row["last_event"]

        return await self.backend.write(write)
