"""Durable workflow state on SQLite or PostgreSQL."""

from __future__ import annotations

import json
import math
import shutil
import sqlite3
from collections import OrderedDict, defaultdict
from contextlib import contextmanager, suppress
from dataclasses import asdict, dataclass, fields, replace
from datetime import datetime
from os import fstat
from threading import Condition, Lock, local
from typing import TYPE_CHECKING, Any, cast

from mindroom.database_runtime import effective_store_database
from mindroom.durable_write import create_directory_durable, write_json_file_durable
from mindroom.postgres_utils import release_postgres_pool, run_with_retry
from mindroom.redaction import redact_sensitive_data, redact_sensitive_text
from mindroom.script_runs.models import utc_timestamp
from mindroom.sqlite_utils import enter_wal
from mindroom.tool_system.worker_routing import durable_conversation_scope, serialize_tool_execution_identity
from mindroom.turn_restrictions import (
    TurnRestrictions,
    decode_stored_turn_restrictions,
    encode_stored_turn_restrictions,
)
from mindroom.workflow_constants import workflow_agent_scratch_dir, workflow_runs_dir
from mindroom.workflow_runs.models import (
    LIVE_NODE_STATES,
    LIVE_RUN_STATES,
    NESTED_CALLER_OWNER_PREFIX,
    SERVED_RUN_STATES,
    TERMINAL_RUN_STATES,
    Amendment,
    ControlDecision,
    DispatchHandle,
    NodeProtection,
    WorkflowNode,
    WorkflowNodeState,
    WorkflowRun,
    WorkflowRunState,
    nested_owner_parent,
    validated_workflow_run_id,
)
from mindroom.workflow_runs.postgres_backend import (
    AMENDMENT_SCHEMA,
    CONTROL_FEEDBACK_SCHEMA,
    PostgresBackend,
    PostgresConnection,
    PostgresSchemaError,
)
from mindroom.workflow_runs.replay import (
    DIRTY_AGENT_PREFIX,
    DIRTY_DIGEST,
    has_amendment_proof,
    mandatory_history,
    owns_child_group,
    parent_group,
    result_digest,
    sdk_transcript,
    split_key,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Generator, Iterable, Iterator, Mapping, Sequence
    from pathlib import Path

    from mindroom.budgets.run_budget import BudgetStatus
    from mindroom.config.database import ResolvedStoreDatabase
    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.tool_system.worker_routing import ToolExecutionIdentity

__all__ = [
    "SCHEMA_VERSION",
    "InvocationCost",
    "PrepareNode",
    "SupersededAttemptError",
    "UsageSummary",
    "UsageTotals",
    "WorkflowConnection",
    "WorkflowRow",
    "WorkflowRunConflictError",
    "WorkflowRunNotFoundError",
    "WorkflowRunStore",
    "WorkflowRunStoreError",
    "WorkflowRunWorker",
    "is_sandboxed_workflow_request",
    "matches_detached_owner",
    "open_workflow_run_store",
    "owned_run",
    "redact_json_text",
    "require_live_control",
    "sum_usage",
    "withdraw_unread",
    "workflow_store_read_errors",
]

_BUSY_TIMEOUT_SECONDS = 10
# The first SQLite release with a built-in ``octet_length``.
_OCTET_LENGTH_VERSION = (3, 43, 0)
_MAX_INLINE_RESULT_BYTES = 8 * 1024 * 1024
_RESULT_CHUNK_BYTES = 1024 * 1024
_RESULT_READ_BATCH_PARTS = 4
_MAX_LIGHT_MEMBERS_BYTES = 512 * 1024
_RESULT_PREVIEW_BYTES = 64 * 1024
_MAX_PREVIEW_JSON_BYTES = 16 * 1024
_PREVIEW_CHARS = 200
# The longest report a run keeps for the call it was taken from; a longer one is not kept.
_MAX_KEPT_REPORT_CHARS = 64 * 1024
_MAX_KEPT_DELIVERY_METADATA_CHARS = 64 * 1024
# Cap cached serialized sizes because decoded JSON can be much larger.
_MAX_CACHED_RUNS = 16
_MAX_CACHED_RUN_CHARS = 64 * 1024
_MAX_CACHED_NODES = 64
_MAX_CACHED_NODE_CHARS = 64 * 1024
_MAX_CACHED_NODE_LISTS = 16
_MAX_CACHED_NODE_LIST_CHARS = 256 * 1024
# Arbitrary text sent by a script can contain NUL, which PostgreSQL TEXT cannot store.
_RUN_UTF8_FIELDS = ("status_text", "error")
_RUN_JSON_FIELDS = frozenset(
    {"execution_identity", "persona", "args", "result", "claims", "turn_restrictions", "budget_stop"},
)
_NODE_JSON_FIELDS = frozenset({"request", "handle", "members", "result", "error", "links"})
_SCRATCH_RESERVATION = "scratch:"
# A run keeps the owner and the origin key it was reserved with; a redelivered start is checked against both.
_OWNER_COLUMNS = ("agent_name", "owner_user_id", "room_id", "thread_root_event_id")
_RUN_UPDATE_FIELDS = frozenset(field.name for field in fields(WorkflowRun)) - {
    "run_id",
    "origin_job_id",
    "epoch",
    "depth",
    "turn_restrictions",
    "scratch_workers",
    *_OWNER_COLUMNS,
}
_ENDED_NODE_STATES = frozenset(WorkflowNodeState) - LIVE_NODE_STATES
_WITHDRAWS_MAIL = frozenset({"agent", "turn", "send"})
type _SettlementListener = Callable[[], object]

_NOT_FAN_OUT = "members_json = 'null'"
# What a stamp may change on a node: never its identity, its generation, or its outcome.
_NODE_STAMP_FIELDS = frozenset(
    {"state", "waiting_on", "handle", "attempt", "stale", "label", "name", "phase", "members"}
    | {"session_key", "cached", "started_at", "links", "wire_digest", "protected"},
)
_HEADLESS_ROOMS = "headless:%"
_TERMINAL_STATE_VALUES = tuple(sorted(TERMINAL_RUN_STATES))
_TERMINAL_STATE_PLACEHOLDERS = ", ".join("?" * len(_TERMINAL_STATE_VALUES))
_RUN_TREE = (
    "WITH RECURSIVE runs(id) AS (SELECT run_id FROM workflow_runs WHERE run_id = ? "
    "UNION SELECT r.run_id FROM workflow_runs r JOIN runs ON r.parent_run_id = id) "
)

type WorkflowConnection = sqlite3.Connection | PostgresConnection
type WorkflowRow = sqlite3.Row | dict[str, Any]
type UsageTotals = dict[str, float | bool]


@dataclass(frozen=True, slots=True)
class InvocationCost:
    """Known spend for one invocation, possibly a lower bound."""

    usd: float | None
    unknown: bool


@dataclass(frozen=True, slots=True)
class UsageSummary:
    """One read of a run's usage ledger, including sums by node and generation."""

    totals: UsageTotals
    attempt_cost_usd: float
    by_node: dict[str, UsageTotals]
    by_generation: dict[tuple[str, int], UsageTotals]
    turn_costs: list[float]
    turn_keys: dict[tuple[str, int], set[str]]
    inclusive_turn_keys: set[tuple[str, int, str]]
    has_unreadable_usage: bool = False


# LEGACY_COMPAT: Unreadable agent-turn fallbacks; last legacy release v2026.12.374.
# Legacy format: Numbered cost_usd/cost_unknown rows held either a null cost or spend including receipts;
# earlier turns added mutation_unknown.
# Handling: Preserve unreadability (now explicit in cost_unreadable); do not rebill inclusive receipts.
# Coverage: tests/test_workflow_budget.py::test_recovery_does_not_rebill_receipts_in_posted_snapshot
# and tests/test_workflow_approval_budget.py::test_restarted_approval_preserves_legacy_unreadable_spend.
def _inclusive_turn_usage(usage: dict[str, object]) -> bool:
    return (
        usage.keys() == {"cost_usd", "cost_unknown"} and usage["cost_unknown"] is True and usage["cost_usd"] is not None
    )


def _legacy_unreadable_turn_usage(turn: str, usage: dict[str, object]) -> bool:
    if usage.get("cost_unknown") is not True:
        return False
    if turn.isdecimal():
        return usage.keys() == {"cost_usd", "cost_unknown"}
    return usage.keys() == {"cost_usd", "cost_unknown", "mutation_unknown"}


@dataclass(frozen=True, slots=True)
class WorkflowRunWorker:
    """Immutable persisted spec of one named shell worker admitted for a workflow run."""

    owner_scope: str
    workspace_root: str
    resource_profile: str | None
    sandbox_json: str | None
    created_at: str


type PrepareNode = Callable[[WorkflowConnection, WorkflowNode], WorkflowNode]


class WorkflowRunStoreError(ValueError):
    """Raised when durable workflow state cannot be used safely."""


class WorkflowRunNotFoundError(WorkflowRunStoreError):
    """Raised for a run ID that is unknown, or that the caller does not own."""

    def __init__(self, run_id: str) -> None:
        super().__init__(f"No workflow run {run_id} in your runs.")


class WorkflowRunConflictError(WorkflowRunStoreError):
    """Raised when a reserve would reuse a run ID, or hits a run of another owner, script or arguments."""


def workflow_store_read_errors() -> tuple[type[Exception], ...]:
    """Errors that make a best-effort workflow store read unavailable."""
    errors = (WorkflowRunStoreError, sqlite3.Error, OSError)
    try:
        from psycopg import Error  # noqa: PLC0415 - optional postgres extra
    except ImportError:
        return errors
    # psycopg_pool acquisition errors (including PoolTimeout and PoolClosed) inherit from psycopg.Error.
    return (*errors, Error)


class SupersededAttemptError(RuntimeError):
    """Raised for a write of an attempt, or of a decision about one, that its run has moved on from."""


class _ThreadConnection(local):
    connection: sqlite3.Connection | None = None


class WorkflowRunStore:
    """Persist runs and their nodes with the same transaction contract on either backend."""

    def __init__(self, path: Path, *, postgres: PostgresBackend | None = None) -> None:
        self.database_path = path
        self.directory = path.parent
        self._postgres = postgres
        self._is_postgres = postgres is not None
        # Told the run of each write that changed what the run shows, after the write is saved, on the writer's thread.
        self.on_change: Callable[[str], None] | None = None
        self.on_control_decision: Callable[[], None] | None = None
        self._settlement_lock = Lock()
        self._settlement_listeners: dict[str, _SettlementListener] = {}
        # On the writer's thread, just before committing a new reservation or change of owner.
        self.before_admission_commit: Callable[[], None] | None = None
        self._local = _ThreadConnection()
        self._connections: set[sqlite3.Connection] = set()
        self._connection_use = Condition()
        self._run_cache: OrderedDict[tuple[str, sqlite3.Connection, int, int], WorkflowRun] = OrderedDict()
        self._node_cache: OrderedDict[tuple[str, int, sqlite3.Connection, int, int], WorkflowNode] = OrderedDict()
        self._nodes_cache: OrderedDict[
            tuple[str, bool, bool, sqlite3.Connection, int, int],
            tuple[WorkflowNode, ...],
        ] = OrderedDict()
        self._active = 0
        self._closed = False
        if postgres is None:
            self.directory.mkdir(parents=True, exist_ok=True)
            try:
                with self._sqlite_connection() as connection:
                    enter_wal(connection, timeout_seconds=_BUSY_TIMEOUT_SECONDS)
                self._migrate()
            except BaseException:
                self.close()
                raise

    @classmethod
    def from_database(cls, settings: ResolvedStoreDatabase, *, sqlite_path: Path) -> WorkflowRunStore:
        """Open the resolved backend. PostgreSQL does not use or create *sqlite_path*."""
        if settings.backend == "sqlite":
            return cls(sqlite_path)
        try:
            backend = PostgresBackend.open(settings)
        except PostgresSchemaError as exc:
            raise WorkflowRunStoreError(str(exc)) from exc
        return cls(sqlite_path, postgres=backend)

    @property
    def is_postgres(self) -> bool:
        """Whether durable state (including spills) lives in PostgreSQL."""
        return self._is_postgres

    def close(self) -> None:
        """Wait for active operations, then release our connections. Call outside any transaction."""
        with self._connection_use:
            self._closed = True
            self._connection_use.wait_for(lambda: not self._active)
            self._clear_read_caches()
            for connection in self._connections:
                connection.close()
            self._connections.clear()
            postgres, self._postgres = self._postgres, None
        if postgres is not None:
            release_postgres_pool(postgres.pool)

    def bind_maintenance_to_journal(self, generation: str) -> bool:
        """Bind shared runs to the one exclusively held event journal that owns their jobs and replies."""
        if not self.is_postgres:
            return True
        return self.write(
            lambda db: (
                db.execute(
                    "UPDATE workflow_schema SET journal_generation = ? WHERE singleton = 1 "
                    "AND (journal_generation IS NULL OR journal_generation = ?)",
                    (generation, generation),
                ).rowcount
                == 1
            ),
        )

    def reserve_run(
        self,
        run: WorkflowRun,
        *,
        max_active: int | None = None,
    ) -> tuple[WorkflowRun, bool]:
        """Store *run*, or return the run its `origin_job_id` already reserved and `False`.

        A new top-level run is refused once its agent and owner have *max_active* live ones, counted in the write
        that would store it, so racing starts never exceed the limit and a refused one leaves no row.
        """
        validated_workflow_run_id(run.run_id)
        run = replace(run, turn_restrictions=run.turn_restrictions.derived())
        values = _run_values(run, postgres=self.is_postgres)

        def reserve(connection: WorkflowConnection) -> tuple[WorkflowRun, bool]:
            if isinstance(connection, PostgresConnection):
                # Total lock order: origin, quota, then run.
                if run.origin_job_id is not None:
                    connection.advisory_lock("wf_origin", run.origin_job_id)
                if run.parent_run_id is None:
                    connection.advisory_lock("wf_quota", run.agent_name, run.owner_user_id)
                connection.advisory_lock("wf_run", run.run_id)
            row = None
            if run.origin_job_id is not None:
                row = connection.execute(
                    "SELECT * FROM workflow_runs WHERE origin_job_id = ?",
                    (run.origin_job_id,),
                ).fetchone()
            if row is not None:
                same_owner = all(row[column] == values[column] for column in _OWNER_COLUMNS)
                if not same_owner or row["reservation_digest"] != values["reservation_digest"]:
                    # Nothing of the run it hit, its ID included, is told to a caller that may not own it.
                    msg = "This call already started a workflow run with another owner, script or arguments."
                    raise WorkflowRunConflictError(msg)
                return _run_from_row(row), False
            _require_slot(connection, run, max_active)
            msg = f"Workflow run {run.run_id} already exists."
            suffix = "ON CONFLICT DO NOTHING" if isinstance(connection, PostgresConnection) else ""
            try:
                if not _insert(connection, "INSERT INTO workflow_runs", values, suffix=suffix):
                    raise WorkflowRunConflictError(msg)
            except sqlite3.IntegrityError as exc:
                raise WorkflowRunConflictError(msg) from exc
            return self._committing_admission((run, True))

        return self.write(reserve)

    def delete_intent(self, run_id: str, owner: str | None, epoch: int) -> bool:
        """Delete a run that never got an attempt and is still *owner*'s at *epoch*; return whether one was deleted."""

        def delete(connection: WorkflowConnection) -> bool:
            deleted = connection.execute(
                "DELETE FROM workflow_runs WHERE run_id = ? AND state = ? AND attempt = 0 AND (owner = ? OR (owner IS NULL AND CAST(? AS TEXT) IS NULL)) AND epoch = ?",
                (run_id, WorkflowRunState.STARTING, owner, owner, epoch),
            )
            return deleted.rowcount == 1

        return self.write(delete, run_id=run_id)

    def get_run(self, run_id: str) -> WorkflowRun:
        """Return one run, or raise `WorkflowRunNotFoundError`."""
        with self.read_connection() as connection:
            stamp = _read_cache_stamp(connection)
            key = (run_id, *stamp) if stamp is not None else None
            run = self._cache_get(self._run_cache, key)
            if run is None:
                row = _select_run_row(connection, run_id)
                run = _run_from_row(row)
                if key is None or _row_chars(row) > _MAX_CACHED_RUN_CHARS:
                    return run
                self._cache_put(self._run_cache, key, run, _MAX_CACHED_RUNS)
            # The record is frozen, but its decoded JSON can contain mutable containers.
            return replace(
                run,
                execution_identity=_copy_decoded_json(run.execution_identity),
                persona=_copy_decoded_json(run.persona),
                args=_copy_decoded_json(run.args),
                claims=_copy_decoded_json(run.claims),
                result=_copy_decoded_json(run.result),
                budget_stop=_copy_decoded_json(run.budget_stop),
            )

    def run_at_origin(self, origin: str) -> WorkflowRun | None:
        """Read the reservation for a durable invocation without checking its source or arguments again."""
        return next(iter(self._select_runs("origin_job_id = ?", (origin,), limit=1)), None)

    def update_run(  # noqa: C901 - Keep the quota lock, epoch check and updates in one retryable operation.
        self,
        run_id: str,
        epoch: int,
        *,
        when: Collection[WorkflowRunState] = LIVE_RUN_STATES,
        rerun: Iterable[str] = (),
        max_active: int | None = None,
        turn_restrictions: TurnRestrictions | None = None,
        kept_delivery: dict[str, object] | None = None,
        clear_prefix: bool = False,
        **changes: object,
    ) -> WorkflowRun:
        """Write the named fields of one run for the holder of *epoch*, and return the stored run.

        The write is refused (`SupersededAttemptError`) unless the run still has that epoch and is in one of the
        states *when*. A write that takes the run, begins an attempt or ends one raises the epoch, so whoever held
        the old one writes nothing more; an attempt that waits for a person and goes on stays the same attempt. A
        write that takes an ended run counts its owner's live runs against *max_active* first, and only when it
        lands are the calls at the keys *rerun* marked. It names the new owner, which the run then remembers
        (`claims`): an invocation takes a run once, so a call delivered again never takes it a second time.
        Supplied *turn_restrictions* can only tighten the persisted denials.
        """
        unknown = changes.keys() - _RUN_UPDATE_FIELDS
        if unknown:
            msg = f"Workflow runs have no field to update named {', '.join(sorted(unknown))}."
            raise WorkflowRunStoreError(msg)
        rerun_keys = list(rerun)
        quota_for_run = max_active is not None or changes.get("state") in LIVE_RUN_STATES or "parent_run_id" in changes

        def update(connection: WorkflowConnection) -> WorkflowRun:
            if isinstance(connection, PostgresConnection):
                if quota_for_run:
                    # The quota identity is immutable; read it without locking the run before its quota.
                    identity = connection.execute(
                        "SELECT agent_name, owner_user_id FROM workflow_runs WHERE run_id = ?",
                        (run_id,),
                    ).fetchone()
                    if identity is None:
                        raise WorkflowRunNotFoundError(run_id)
                    connection.advisory_lock("wf_quota", identity["agent_name"], identity["owner_user_id"])
                connection.lock_run(run_id)
            edits = changes.copy()  # A retry must compute policy and claims from the newly locked row.
            run = _select_run(connection, run_id)
            _check_fence(run_id, epoch, run.epoch, run.state, when)
            if turn_restrictions is not None:
                restrictions = TurnRestrictions.combine((run.turn_restrictions, turn_restrictions)).derived()
                if restrictions != run.turn_restrictions:
                    edits["turn_restrictions"] = restrictions
            if (taker := edits.get("owner")) is not None:
                if taker in run.claims:
                    msg = f"Run {run_id} was taken by this invocation before."
                    raise SupersededAttemptError(msg)
                # The owner it is taken from is remembered too: a run from before runs kept their takers names
                # nobody else. If that owner waited for the run itself, no job keeps its report, so the run does,
                # for that one owner and while the report is small: the run's own result is the next attempt's.
                kept = None if run.job_id else _retained_claim(kept_delivery or run.outcome_text())
                edits["claims"] = dict.fromkeys(run.claims) | {run.owner: kept, taker: None}
            _require_slot(connection, run, max_active)
            _update_amendments(connection, run, edits, clear_prefix=clear_prefix)
            if rerun_keys:
                if isinstance(connection, PostgresConnection):
                    connection.execute(
                        "UPDATE workflow_nodes SET digest = '' WHERE run_id = ? AND key IN (SELECT unnest(?::text[]))",
                        (run_id, rerun_keys),
                    )
                else:
                    connection.executemany(
                        "UPDATE workflow_nodes SET digest = '' WHERE run_id = ? AND key = ?",
                        [(run_id, key) for key in rerun_keys],
                    )
            moves = "state" in edits and not {run.state, edits["state"]} <= SERVED_RUN_STATES
            updated = _write_run(connection, run, edits | ({"epoch": epoch + 1} if moves else {}))
            return self._committing_admission(updated, changed_owner=taker is not None)

        return self.write(
            update,
            changed=run_id,
            control_may_settle=(
                changes.get("finished_at") is not None
                or changes.get("state") in TERMINAL_RUN_STATES | {WorkflowRunState.STARTING}
            ),
        )

    def amendments(self, run_id: str, limit: int = 10) -> list[Amendment]:
        """Read the most recent proposal receipts without loading source."""
        # Sort the UTC second and its zero-padded microseconds before the stable tie-break.
        with self.read_connection() as connection:
            rows = connection.execute(
                f"SELECT {_AMENDMENT_FIELDS} FROM workflow_amendments WHERE run_id = ? "  # noqa: S608
                "ORDER BY substr(created_at, 1, 19) DESC, "
                "substr(replace(substr(created_at, 21), 'Z', '') || '000000', 1, 6) DESC, id DESC LIMIT ?",
                (run_id, limit),
            ).fetchall()
        return [_amendment(row) for row in rows]

    def amendment(self, run_id: str, proposal_id: str) -> Amendment | None:
        """Read a single deduplicated receipt without reopening its source file."""
        with self.read_connection() as connection:
            return _select_amendment(connection, run_id, proposal_id)

    def propose_amendment(
        self,
        run_id: str,
        proposal: Amendment,
        source: str,
        *,
        available: bool,
        refusal: Callable[[], str | None] | None = None,
    ) -> Amendment:
        """Queue one candidate, or return the original receipt of a redelivered call."""

        def queue(connection: WorkflowConnection) -> Amendment:
            if (prior := _select_amendment(connection, run_id, proposal.id)) is not None:
                return prior
            require_live_control(connection, run_id, proposal.epoch if available else None, refusal=refusal)
            if _pending_amendment(connection, run_id, "id") is not None:
                msg = "An amendment is already queued for this run."
                raise WorkflowRunStoreError(msg)
            _insert(
                connection,
                "INSERT INTO workflow_amendments",
                asdict(proposal) | {"run_id": run_id, "source": source, "created_at": utc_timestamp()},
            )
            _append_log(connection, run_id, "Workflow amendment queued.")
            return proposal

        return self.write(queue, run_id=run_id, changed=run_id)

    def pending_amendment(self, run_id: str) -> str | None:
        """Read whether a cut needs a transaction without loading a candidate's source."""
        with self.read_connection() as connection:
            row = _pending_amendment(connection, run_id, "id")
        return None if row is None else row["id"]

    def decide_amendment(
        self,
        run: WorkflowRun,
        proposal_id: str,
        status: str,
        admit: Callable[[], str | None],
        *,
        offered: Sequence[WorkflowNode] = (),
        skipped_group: str | None = None,
    ) -> tuple[str, list[WorkflowNode]] | str | None:
        """Persist an exact cut or settle its proposal under the same run fence."""

        def decide(connection: WorkflowConnection) -> tuple[str, list[WorkflowNode]] | str | None:
            require_live_control(connection, run.run_id, run.epoch)
            pending = _pending_amendment(connection, run.run_id, "*")
            if pending is None or pending["id"] != proposal_id:
                prior = _select_amendment(connection, run.run_id, proposal_id)
                if prior is not None and prior.status in (status, "rejected"):
                    return prior.status  # A decision can outlive its acknowledgement.
                raise SupersededAttemptError(run.run_id)
            if status == "applied" and (pending["status"] != "validating" or pending["epoch"] != run.epoch):
                raise SupersededAttemptError(run.run_id)
            refusal = admit()  # Re-admit on each transaction retry, including interrupted offers.
            if status == pending["status"] == "validating":
                refusal = _VALIDATION_INTERRUPTED
            if status == "validating" and refusal is None:
                return _offer_cut(connection, run, pending, skipped_group=skipped_group)
            decision = "rejected" if refusal is not None else status
            if decision == "applied":
                _write_run(
                    connection,
                    run,
                    {
                        "revision": proposal_id,
                        "source": pending["source"],
                        "source_digest": pending["to_digest"],
                        "previous_source_digest": run.source_digest,
                    },
                )
            elif decision == "rejected":
                for protection in (NodeProtection.NONE, NodeProtection.RECOVERING):
                    seqs = [n.seq for n in offered if n.protected is protection]
                    _set_protection(connection, run.run_id, seqs, protection)
            _close_amendments(connection, run.run_id, decision, refusal)
            return decision

        return self.write(decide, run_id=run.run_id, changed=run.run_id, control_may_settle=True)

    def pending_control_decisions(self) -> list[ControlDecision]:
        """Read the outbox, not the workflow history or any freeform data from its decisions."""
        with self.read_connection() as connection:
            rows = connection.execute(
                "SELECT f.run_id, f.op_id, f.node_seq, f.attempt, "
                "coalesce(f.outcome, a.status) AS outcome "
                "FROM workflow_control_feedback f LEFT JOIN workflow_amendments a ON a.run_id = f.run_id AND a.id = f.op_id "
                "ORDER BY f.run_id, f.op_id",
            ).fetchall()
        return [ControlDecision(r["run_id"], r["op_id"], r["outcome"], r["node_seq"], r["attempt"]) for r in rows]

    def retire_control_decision(self, decision: ControlDecision) -> None:
        """Remove the pending reference after durable handoff or confirmed loss of access."""
        self.write(
            lambda db: db.execute(
                "DELETE FROM workflow_control_feedback WHERE run_id = ? AND op_id = ?",
                (decision.run_id, decision.op_id),
            ),
        )

    def protected_nodes(self, run_id: str) -> list[WorkflowNode]:
        """Read the durable recovery prefix without loading request and result payloads."""
        return self._select_nodes("run_id = ? AND protected != 0", (run_id,), light=True)

    def note_budget_stop(
        self,
        run_id: str,
        epoch: int,
        owner: str | None,
        facts: BudgetStatus,
        *,
        terminal: bool,
    ) -> None:
        """Keep the first node-level stop, or its superseding admission refusal, for this invocation only."""
        self.write(
            lambda connection: connection.execute(
                f"UPDATE workflow_runs SET budget_stop_json = ? WHERE run_id = ? AND epoch = ? "  # noqa: S608 - Fixed placeholders.
                "AND (owner = ? OR (owner IS NULL AND CAST(? AS TEXT) IS NULL)) "
                f"AND state NOT IN ({_TERMINAL_STATE_PLACEHOLDERS}) AND (? OR budget_stop_json = 'null')",
                (_dumps(facts), run_id, epoch, owner, owner, *_TERMINAL_STATE_VALUES, terminal),
            ),
            changed=run_id,
        )

    def _committing_admission[T](self, result: T, *, changed_owner: bool = True) -> T:
        """Notify the owner before the transaction commits, not on a definite pre-commit refusal."""
        if changed_owner and self.before_admission_commit is not None:
            self.before_admission_commit()
        return result

    def list_runs(
        self,
        *,
        agent_name: str | None = None,
        owner_user_id: str | None = None,
        room_id: str | None = None,
        thread_root_event_id: str | None = None,
        top_level_only: bool = False,
        include_finished: bool = True,
        limit: int | None = None,
    ) -> list[WorkflowRun]:
        """List runs, newest first, narrowed by each filter that is given."""
        filters = {
            "agent_name": agent_name,
            "owner_user_id": owner_user_id,
            "room_id": room_id,
            "thread_root_event_id": thread_root_event_id,
        }
        clauses = [f"{column} = ?" for column, value in filters.items() if value is not None]
        params: list[object] = [value for value in filters.values() if value is not None]
        if top_level_only:
            clauses.append("parent_run_id IS NULL")
        if not include_finished:
            clauses.append(f"state NOT IN ({_TERMINAL_STATE_PLACEHOLDERS})")
            params.extend(_TERMINAL_STATE_VALUES)
        return self._select_runs(" AND ".join(clauses) or "TRUE", params, limit=limit)

    def unshown_runs(self) -> list[str]:
        """Return the runs with a card of their own whose card does not say how they ended: all that have not, too."""
        where = "parent_run_id IS NULL AND attempt > 0 AND (card_epoch IS NULL OR card_epoch != epoch)"
        if self.is_postgres:
            # Headless roots in the shared store have no Matrix card.
            where += " AND room_id NOT LIKE ?"
        return [run.run_id for run in self._select_runs(where, (_HEADLESS_ROOMS,) if self.is_postgres else ())]

    def child_runs(self, run_id: str) -> list[WorkflowRun]:
        """Return the runs that nodes of *run_id* started."""
        return self._select_runs("parent_run_id = ?", [run_id])

    def owner_chain(self, run: WorkflowRun) -> list[WorkflowRun] | None:
        """Return the current nested owners from nearest to root, or None for a cycle."""
        owners = []
        seen = {run.run_id}
        while (parent := nested_owner_parent(run.owner, run.parent_run_id)) is not None:
            if parent in seen:
                return None
            seen.add(parent)
            run = self.get_run(parent)
            owners.append(run)
        return owners

    def live_owned_runs(self, run_id: str) -> list[tuple[str, str]]:
        """Return IDs and current owners of live runs started or resumed inline by *run_id*."""
        prefix = f"{NESTED_CALLER_OWNER_PREFIX}{run_id}:"
        sql = (
            "SELECT run_id, owner, parent_run_id FROM workflow_runs "  # noqa: S608
            f"WHERE state NOT IN ({_TERMINAL_STATE_PLACEHOLDERS}) AND (parent_run_id = ? OR substr(owner, 1, ?) = ?)"
        )
        with self.read_connection() as connection:
            rows = connection.execute(sql, (*_TERMINAL_STATE_VALUES, run_id, len(prefix), prefix))
            return [
                (row["run_id"], owner)
                for row in rows
                if (owner := row["owner"]) is not None and nested_owner_parent(owner, row["parent_run_id"]) == run_id
            ]

    @contextmanager
    def observe_node_settlements(self, run_id: str, settled: _SettlementListener) -> Iterator[None]:
        """Observe commits for an owned run. A resumed run may take over before its old job finishes delivery."""
        with self._settlement_lock:
            self._settlement_listeners[run_id] = settled
        try:
            yield
        finally:
            with self._settlement_lock:
                if self._settlement_listeners.get(run_id) is settled:
                    del self._settlement_listeners[run_id]

    def _settlement_listener(self, run_id: str) -> _SettlementListener | None:
        with self._settlement_lock:
            return self._settlement_listeners.get(run_id)

    def _write_notifying[T](
        self,
        run_id: str,
        write: Callable[[WorkflowConnection], tuple[T, _SettlementListener | None]],
        *,
        control_may_settle: bool = False,
    ) -> T:
        """Fire the listener captured by the fenced write only after commit."""
        result, settled = self.write(write, run_id=run_id, control_may_settle=control_may_settle)
        if result and self.on_change is not None:
            self.on_change(run_id)
        if settled is not None:
            settled()
        return result

    def put_node(
        self,
        node: WorkflowNode,
        epoch: int,
        *,
        dirty_after: bool = False,
        prepare: PrepareNode | None = None,
        withdraw_old_mail: bool = True,
    ) -> WorkflowNode:
        """Claim a new key, or the next generation of a saved one, for the holder of *epoch*; return the node as stored.

        A new key gets the run's next sequence number and a saved one keeps its own.
        Any other generation is refused, so a writer that read an older row cannot replace a newer one.
        A result over the inline limit moves to a file. With *dirty_after*, here and where a node is stamped or
        settled, the same write makes what earlier attempts left after the node run again (`_forget_after`).
        """

        def save(connection: WorkflowConnection) -> tuple[WorkflowNode, _SettlementListener | None]:
            _fenced(connection, node.run_id, epoch)
            saved = connection.execute(
                "SELECT seq, generation FROM workflow_nodes WHERE run_id = ? AND key = ?",
                (node.run_id, node.key),
            ).fetchone()
            if saved is None:
                next_row = connection.execute(
                    "SELECT COALESCE(MAX(seq), 0) + 1 AS seq FROM workflow_nodes WHERE run_id = ?",
                    (node.run_id,),
                ).fetchone()
                assert next_row is not None
                seq = next_row["seq"]
            else:
                if node.generation != saved["generation"] + 1:
                    msg = f"Node {node.key} is at generation {saved['generation']}; generation {node.generation} cannot replace it."
                    raise WorkflowRunConflictError(msg)
                seq = saved["seq"]
                if withdraw_old_mail and node.kind in _WITHDRAWS_MAIL:
                    # An admitted replacement supersedes unread mail even if dispatch later refuses it.
                    withdraw_unread(connection, node.run_id, node.key, saved["generation"])
            prepared = node if prepare is None else prepare(connection, node)
            preview, result_file, spill = self._prepare_result(node.run_id, seq, node.generation, prepared.result)
            stored = replace(
                prepared,
                seq=seq,
                result=preview,
                result_file=result_file,
                result_size_bytes=_spill_size(spill),
            )
            _put_node(connection, stored)
            _write_spill(connection, stored.run_id, stored.seq, stored.generation, spill)
            settled = stored.state in _ENDED_NODE_STATES and stored.members is None
            _count_progress(connection, node.run_id, stored.state, settled=settled)
            if dirty_after:
                _forget_after(connection, node.run_id, node.key, node.attempt)
            return stored, self._settlement_listener(node.run_id) if settled else None

        return self._write_notifying(node.run_id, save)

    def save_dispatched(self, node: WorkflowNode, epoch: int, *, dirty_after: bool = True) -> WorkflowNode | None:
        """Persist a dispatched *node*: insert when unsaved (`seq == 0`), or update an already-saved generation."""
        if node.seq == 0:
            return self.put_node(node, epoch, dirty_after=dirty_after)
        n = node
        ok = self.update_node(n.run_id, n.key, n.generation, epoch, state=n.state, handle=n.handle, links=n.links)
        return n if ok else None

    def update_node(
        self,
        run_id: str,
        key: str,
        generation: int,
        epoch: int,
        *,
        dirty_after: bool = False,
        display_owner: WorkflowNode | None = None,
        **changes: object,
    ) -> bool:
        """Stamp fields on *generation* of a node for the holder of *epoch*; false when the node has moved on.

        A stamp never writes an outcome, and it cannot change the state of a node that has ended.
        """
        if not changes or changes.keys() - _NODE_STAMP_FIELDS or changes.get("state") in _ENDED_NODE_STATES:
            msg = f"A node stamp cannot set {sorted(changes)}; outcomes go through settle_node."
            raise WorkflowRunStoreError(msg)
        values = _node_row_values(changes, postgres=self.is_postgres)
        if self.is_postgres and "links" in changes:
            values["has_event_link"] = _has_event_link(changes["links"])
        unsettled = " AND state IN ('queued', 'running', 'waiting')" if "state" in changes else ""

        def stamp(connection: WorkflowConnection) -> bool:
            _fenced(connection, run_id, epoch)
            updated = connection.execute(
                f"UPDATE workflow_nodes SET {', '.join(f'{column} = ?' for column in values)} "  # noqa: S608
                f"WHERE run_id = ? AND key = ? AND generation = ?{unsettled}"
                + (" RETURNING attempt" if dirty_after else ""),
                (*values.values(), run_id, key, generation),
            )
            if dirty_after:
                row = updated.fetchone()
                updated.close()
                if row is None:
                    return False
                _forget_after(connection, run_id, key, row["attempt"])
            elif updated.rowcount != 1:
                return False
            if display_owner is not None and display_owner.kind != "group":
                _adopt_display_groups(connection, display_owner, changes["attempt"])
            return True

        return self.write(stamp, run_id=run_id, changed=run_id)

    def update_session_links(
        self,
        run_id: str,
        key: str,
        generation: int,
        epoch: int,
        links: Mapping[str, str],
    ) -> bool:
        """Refresh a registration's child links without overwriting its settled replay evidence."""

        def stamp(connection: WorkflowConnection) -> bool:
            _fenced(connection, run_id, epoch)
            return _merge_registration_links(connection, run_id, key, generation, links)

        return self.write(stamp, run_id=run_id, changed=run_id)

    def get_node(self, run_id: str, key: str) -> WorkflowNode | None:
        """Return the node at *key*, if the run has one."""
        nodes = self._select_nodes("run_id = ? AND key = ?", (run_id, key))
        return nodes[0] if nodes else None

    def node_by_id(self, run_id: str, node_id: str) -> WorkflowNode | None:
        """Return the node with canonical display ID `n<seq>` in *run_id*, if one exists."""
        seq = int(node_id[1:]) if len(node_id) < 20 and node_id[1:].isdecimal() else 0
        if not (0 < seq < 2**63 and node_id == f"n{seq}"):
            return None
        with self.read_connection() as connection:
            stamp = _read_cache_stamp(connection)
            key = (run_id, seq, *stamp) if stamp is not None else None
            node = self._cache_get(self._node_cache, key)
            if node is None:
                rows = _select_node_rows(connection, "run_id = ? AND seq = ?", (run_id, seq))
                if not rows:
                    return None
                node = _node_from_row(rows[0])
                if key is None or _row_chars(rows[0]) > _MAX_CACHED_NODE_CHARS:
                    return node
                self._cache_put(self._node_cache, key, node, _MAX_CACHED_NODES)
            return _copy_node(node)

    def nodes(self, run_id: str, *, include_stale: bool = False, light: bool = False) -> list[WorkflowNode]:
        """Return a run's nodes in the order they were first submitted.

        A *light* node is what a view of the run shows: its request holds only the operation of a group, and it has
        no result. Only groups retain members, and only when their member list is small enough for a light read.
        """
        with self.read_connection() as connection:
            stamp = _read_cache_stamp(connection)
            key = (run_id, include_stale, light, *stamp) if stamp is not None else None
            cached = self._cache_get(self._nodes_cache, key)
            if cached is None:
                where = "run_id = ?" if include_stale else "run_id = ? AND stale = 0"
                rows = _select_node_rows(connection, where, (run_id,), light=light)
                nodes = [_node_from_row(row) for row in rows]
                if key is None or sum(map(_row_chars, rows)) > _MAX_CACHED_NODE_LIST_CHARS:
                    return nodes
                cached = tuple(nodes)
                self._cache_put(self._nodes_cache, key, cached, _MAX_CACHED_NODE_LISTS)
            return [_copy_node(node) for node in cached]

    def settlement_revision(self, run_id: str) -> int:
        """Read the durable progress cursor, independent of which node rows the run retains."""
        with self.read_connection() as connection:
            row = connection.execute(
                "SELECT settlement_revision FROM workflow_runs WHERE run_id = ?",
                (run_id,),
            ).fetchone()
            return 0 if row is None else int(row["settlement_revision"])

    def unposted_questions(self, run_id: str) -> list[WorkflowNode]:
        """Return every waiting, non-stale question of *run_id* whose card has no `event_id` yet."""
        if self.is_postgres:
            where = (
                "run_id = ? AND state = 'waiting' AND stale = 0 AND NOT has_event_link "
                "AND (run_id, key) IN (SELECT run_id, key FROM workflow_questions WHERE run_id = ?)"
            )
            return self._select_nodes(where, (run_id, run_id))
        where = (
            "run_id = ? AND kind = 'ask' AND state = 'waiting' AND stale = 0 "
            "AND json_type(links_json, '$.event_id') IS NULL"
        )
        return self._select_nodes(where, (run_id,))

    def session_turns(self, run_id: str, session_key: str) -> list[WorkflowNode]:
        """Return every `turn` node of *session_key* in *run_id* (stale included), in submission order."""
        return self._select_nodes("run_id = ? AND kind = 'turn' AND session_key = ?", (run_id, session_key))

    def node_states(self, run_id: str, attempt: int) -> frozenset[WorkflowNodeState]:
        """Return states for the work clock, excluding peer waits and passive orphans."""
        with self.read_connection() as connection:
            rows = connection.execute(
                "SELECT DISTINCT state FROM workflow_nodes "  # noqa: S608 - fixed orphan predicate
                "WHERE run_id = ? AND stale = 0 AND NOT (state = 'waiting' AND COALESCE(waiting_on, '') = 'peer') "
                f"AND NOT ({_passive_orphan(connection)})",
                (run_id, attempt),
            ).fetchall()
        return frozenset(WorkflowNodeState(row["state"]) for row in rows)

    def settle_node(  # noqa: C901 - settlement and its registration update share the same fence
        self,
        run_id: str,
        key: str,
        generation: int,
        epoch: int,
        *,
        state: WorkflowNodeState,
        result: object | None = None,
        error: dict[str, object] | None = None,
        links: Mapping[str, str] | None = None,
        session_links: tuple[int, Mapping[str, str]] | None = None,
        dirty_after: bool = False,
        waiting_result: Callable[[WorkflowConnection], object | None] | None = None,
        abandoned: bool = False,
        skip: tuple[str, int] | None = None,
    ) -> bool:
        """Record how *generation* of a node ended, for the holder of *epoch*; false when it moved on or has an outcome.

        An unsettled node takes any end, and an `indeterminate` one takes the proven outcome of a late receipt.
        Nonempty *links* augment the saved links, taking precedence on shared keys.
        A successful turn can atomically augment the links of its session's matching registration generation.
        A waiting result may consume local mail and must return None if there is nothing to settle yet.
        A safe abandoned generation is historical position only, unless its claim or job already affected the mailbox.
        """
        if state not in _ENDED_NODE_STATES:
            msg = f"A node settles into an ended state, not {state}."
            raise WorkflowRunStoreError(msg)

        def settle(connection: WorkflowConnection) -> tuple[bool, _SettlementListener | None]:
            _fenced(connection, run_id, epoch)
            pg = isinstance(connection, PostgresConnection)
            claim = (
                "kind, protected, CASE WHEN kind = 'turn' THEN request_json END AS request_json, " if abandoned else ""
            )
            saved = connection.execute(
                f"SELECT {claim}seq, state, result_file, attempt, links_json, session_key, "  # noqa: S608
                f"{_NOT_FAN_OUT} AS counts_settlement "
                "FROM workflow_nodes WHERE run_id = ? AND key = ? AND generation = ?",
                (run_id, key, generation),
            ).fetchone()
            if saved is None or saved["result_file"] is not None:
                return False, None
            proven = saved["state"] == WorkflowNodeState.INDETERMINATE and state is not WorkflowNodeState.INDETERMINATE
            if saved["state"] in _ENDED_NODE_STATES and not proven:
                return False, None
            value = result
            if waiting_result is not None and (
                saved["state"] != WorkflowNodeState.WAITING or (value := waiting_result(connection)) is None
            ):
                return False, None
            preview, result_file, spill = self._prepare_result(run_id, saved["seq"], generation, value)
            projection = ""
            if pg:
                merged = json.loads(saved["links_json"]) if links else None
                if merged is not None and links is not None:
                    merged.update(links)
                link_sql = "coalesce(?, links_json)"
                projection = ", result_size_bytes = ?, has_event_link = coalesce(?, has_event_link)"
                extra = (_spill_size(spill), _has_event_link(merged) if merged is not None else None)
                links_json = _dumps(merged) if merged is not None else None
            else:
                link_sql = "coalesce(json_patch(links_json, ?), links_json)"
                extra = ()
                links_json = _dumps(dict(links)) if links else None
            disposable = abandoned and _may_abandon_claim(connection, run_id, key, generation, saved)
            connection.execute(
                "UPDATE workflow_nodes "  # noqa: S608 - fixed backend-specific SET clauses
                "SET state = ?, result_json = ?, result_file = ?, error_json = ?, ended_at = ?, waiting_on = NULL, "
                f"abandoned = ?, links_json = {link_sql}{projection} WHERE run_id = ? AND key = ?",
                (
                    state,
                    _dumps(preview),
                    result_file,
                    _dumps(error),
                    utc_timestamp(),
                    int(disposable),
                    links_json,
                    *extra,
                    run_id,
                    key,
                ),
            )
            if session_links is not None and state is WorkflowNodeState.COMPLETED:
                _merge_registration_links(connection, run_id, saved["session_key"], *session_links)
            if skip is not None and not proven:
                op_id, attempt = skip
                kind = (error or {}).get("kind")
                _insert(
                    connection,
                    "INSERT INTO workflow_control_feedback",
                    {
                        "run_id": run_id,
                        "op_id": op_id,
                        "node_seq": saved["seq"],
                        "attempt": attempt,
                        "outcome": "skipped" if kind == "skipped" else state,
                    },
                    suffix="ON CONFLICT DO NOTHING",
                )
            _write_spill(connection, run_id, saved["seq"], generation, spill)
            _count_progress(connection, run_id, state, settled=bool(saved["counts_settlement"]))
            if dirty_after:
                _forget_after(connection, run_id, key, saved["attempt"])
            # Capture the listener while fenced, not later when a new job could already own this run.
            return True, self._settlement_listener(run_id) if saved["counts_settlement"] else None

        return self._write_notifying(run_id, settle, control_may_settle=skip is not None)

    def result_size(self, node: WorkflowNode) -> int:
        """Return the encoded size for ordinary bounded reads, not as amendment evidence."""
        if node.result_file is None:
            return len(_dumps(node.result))
        if self.is_postgres:
            if node.result_size_bytes is None:
                raise FileNotFoundError(node.result_file)
            return node.result_size_bytes
        return (self.directory / node.result_file).stat().st_size

    def iter_result_bytes(self, node: WorkflowNode) -> Generator[bytes]:
        """Yield one complete spill in bounded chunks, or fail instead of reporting EOF."""
        if node.result_file is None:
            yield _dumps(node.result).encode()
            return
        if self.is_postgres:
            remaining, part = self.result_size(node), 0
            while remaining > 0:
                # Release the pool slot before yielding to the caller (which may be a slow HTTP client).
                with self.read_connection() as connection:
                    rows = connection.execute(
                        "SELECT part, payload FROM workflow_result_chunks "
                        "WHERE run_id = ? AND seq = ? AND generation = ? AND part >= ? ORDER BY part LIMIT ?",
                        (node.run_id, node.seq, node.generation, part, _RESULT_READ_BATCH_PARTS),
                    ).fetchall()
                if not rows:
                    raise FileNotFoundError(node.result_file)
                for row in rows:
                    remaining -= len(row["payload"])
                    if row["part"] != part or remaining < 0:
                        raise FileNotFoundError(node.result_file)
                    part += 1
                    yield row["payload"]
        else:
            with (self.directory / node.result_file).open("rb") as file:
                remaining = fstat(file.fileno()).st_size
                while chunk := file.read(_RESULT_CHUNK_BYTES):
                    remaining -= len(chunk)
                    yield chunk
        if remaining != 0:
            raise FileNotFoundError(node.result_file)

    def whole_result(self, node: WorkflowNode) -> object:
        """Return the whole result, fetching the spill when the row only keeps a preview."""
        if node.result_file is None:
            return node.result
        if not self.is_postgres:
            return json.loads((self.directory / node.result_file).read_bytes())
        return json.loads(b"".join(self.iter_result_bytes(node)))

    def mark_stale(self, run_id: str, epoch: int) -> None:
        """Take nodes not reached by *run_id*'s current attempt out of its current view, for the holder of *epoch*."""

        def mark(connection: WorkflowConnection) -> None:
            _fenced(connection, run_id, epoch)
            connection.execute(
                "UPDATE workflow_nodes SET stale = 1 WHERE run_id = ? AND stale = 0 "
                "AND attempt != (SELECT attempt FROM workflow_runs WHERE run_id = ?)",
                (run_id, run_id),
            )

        self.write(mark, run_id=run_id, changed=run_id)

    def add_usage(
        self,
        run_id: str,
        key: str,
        generation: int,
        turn: int | str,
        attempt: int,
        usage: dict[str, object],
        *,
        epoch: int | None = None,
        receipt_for: int | None = None,
    ) -> bool:
        """Append one model turn's usage; a repeat of the same turn changes nothing and returns false.

        *turn* is a number for a turn of the node's own agent, and `sub:<delegation id>` for what the subagents of
        that agent's turn cost. With *epoch*, a write from a superseded attempt is refused.
        With *receipt_for*, skip a receipt already covered by that numbered turn's inclusive fallback row.
        """

        def add(connection: WorkflowConnection) -> bool:
            if epoch is not None:
                _fenced(connection, run_id, epoch)
            if receipt_for is not None:
                # This lookup is only for legacy inclusive fallback rows.
                own = connection.execute(
                    "SELECT usage_json FROM workflow_usage WHERE run_id = ? AND key = ? AND generation = ? AND turn = ?",
                    (run_id, key, generation, str(receipt_for)),
                ).fetchone()
                if own is not None and _inclusive_turn_usage(json.loads(own["usage_json"])):
                    return False
            inserted = connection.execute(
                "INSERT INTO workflow_usage (run_id, key, generation, turn, attempt, usage_json) "
                "VALUES (?, ?, ?, ?, ?, ?) ON CONFLICT DO NOTHING",
                (run_id, key, generation, str(turn), attempt, _dumps(usage)),
            )
            if inserted.rowcount == 1 and (invocation := _usage_owner(connection, run_id)) is not None:
                connection.execute(
                    "INSERT INTO workflow_usage_owners (run_id, key, generation, turn, owner_run_id, owner) "
                    "VALUES (?, ?, ?, ?, ?, ?)",
                    (run_id, key, generation, str(turn), *invocation),
                )
            return inserted.rowcount == 1

        return self.write(add, run_id=run_id, changed=run_id)

    def invocation_usage_entries(self, run_id: str, owner: str) -> tuple[list[dict[str, Any]], bool]:
        """Read one invocation's usage and whether older usage cannot safely be attributed."""
        with self._read_snapshot() as connection:
            row = connection.execute(
                "SELECT origin_job_id, owner, claims_json FROM workflow_runs WHERE run_id = ?",
                (run_id,),
            ).fetchone()
            if row is None:
                return [], True  # The job still has an outcome, but its workflow ledger is gone.
            entries = [
                json.loads(usage["usage_json"])
                for usage in connection.execute(
                    "SELECT usage_json FROM workflow_usage_owners JOIN workflow_usage USING (run_id, key, generation, turn) "
                    "WHERE owner_run_id = ? AND owner = ?",
                    (run_id, owner),
                )
            ]
            # LEGACY_COMPAT: Usage written without invocation links.
            # Legacy format: workflow_usage rows with no workflow_usage_owners link.
            # Last legacy release: v2026.12.287; this writer adds the link to each entry.
            # Handling: include only provably attached usage for a sole original owner, else report a lower bound.
            # Coverage: tests/test_workflow_run_store.py::test_legacy_spend_is_charged_only_to_the_sole_original_owner.
            unowned = connection.execute(
                _RUN_TREE + "SELECT u.run_id, u.usage_json "
                "FROM runs JOIN workflow_usage u ON u.run_id = id "
                "LEFT JOIN workflow_usage_owners o "
                "ON (o.run_id, o.key, o.generation, o.turn) = (u.run_id, u.key, u.generation, u.turn) "
                "WHERE o.run_id IS NULL",
                (run_id,),
            ).fetchall()
            if not unowned:
                return entries, False
            origin, current = row["origin_job_id"], row["owner"]
            claim_keys = set(json.loads(row["claims_json"])) - {"null"}
            if owner not in {origin, current, *claim_keys}:
                return entries, False  # A refused job never owned any of this older spend.
            if origin != owner or current not in (None, owner) or claim_keys - {owner}:
                return entries, True
            attached = _legacy_attached_runs(connection, run_id)
        entries.extend(json.loads(usage["usage_json"]) for usage in unowned if usage["run_id"] in attached)
        return entries, any(usage["run_id"] not in attached for usage in unowned)

    def invocation_cost(self, run_id: str, owner: str) -> InvocationCost | None:
        """Return the known subtotal and completeness for this invocation, if any spend was recorded."""
        entries, legacy_unknown = self.invocation_usage_entries(run_id, owner)
        if not entries and not legacy_unknown:
            return None
        costs = [entry["cost_usd"] for entry in entries if entry.get("cost_usd") is not None]
        unknown = (
            legacy_unknown or len(costs) != len(entries) or any(_usage_cost_incomplete(entry) for entry in entries)
        )
        return InvocationCost(math.fsum(costs) if costs else None, unknown)

    def node_usage(self, run_id: str, key: str, generation: int) -> dict[str, Any]:
        """Sum the recorded usage of just this node generation's turns."""
        with self.read_connection() as connection:
            rows = connection.execute(
                "SELECT usage_json FROM workflow_usage WHERE run_id = ? AND key = ? AND generation = ? ORDER BY turn",
                (run_id, key, generation),
            ).fetchall()
        return sum_usage([json.loads(row["usage_json"]) for row in rows]) if rows else {}

    def usage_summary(
        self,
        run_id: str,
        *,
        attempt: int | None = None,
        current_generations: Mapping[str, int] | None = None,
    ) -> UsageSummary:
        """Read *run_id*'s ledger once; *current_generations* scopes only the per-node sums."""
        with self.read_connection() as connection:
            rows = connection.execute(
                "SELECT key, generation, turn, attempt, usage_json FROM workflow_usage WHERE run_id = ? ORDER BY key, generation, turn",
                (run_id,),
            ).fetchall()
        all_entries: list[dict[str, Any]] = []
        attempt_entries: list[dict[str, Any]] = []
        by_key: dict[str, list[dict[str, Any]]] = {}
        by_generation: dict[tuple[str, int], list[dict[str, Any]]] = {}
        turn_costs: list[float] = []
        turn_keys: dict[tuple[str, int], set[str]] = defaultdict(set)
        inclusive_turn_keys = set()
        has_unreadable_usage = False
        for row in rows:
            used = json.loads(row["usage_json"])
            all_entries.append(used)
            if attempt is None or row["attempt"] == attempt:
                attempt_entries.append(used)
            if current_generations is None or current_generations.get(row["key"]) == row["generation"]:
                by_key.setdefault(row["key"], []).append(used)
            by_generation.setdefault((row["key"], row["generation"]), []).append(used)
            turn = str(row["turn"])
            has_unreadable_usage |= used.get("cost_unreadable") is True or _legacy_unreadable_turn_usage(turn, used)
            turn_keys[row["key"], row["generation"]].add(turn)
            if turn.isdecimal() and _inclusive_turn_usage(used):
                inclusive_turn_keys.add((row["key"], row["generation"], turn))
            if "sub:" not in turn and (cost := used.get("cost_usd")) is not None:
                turn_costs.append(cost)
        totals = sum_usage(all_entries)
        attempt_cost = float(totals["cost_usd"]) if attempt is None else float(sum_usage(attempt_entries)["cost_usd"])
        return UsageSummary(
            totals=totals,
            attempt_cost_usd=attempt_cost,
            by_node={key: sum_usage(entries) for key, entries in by_key.items()},
            by_generation={key: sum_usage(entries) for key, entries in by_generation.items()},
            turn_costs=turn_costs,
            turn_keys=dict(turn_keys),
            inclusive_turn_keys=inclusive_turn_keys,
            has_unreadable_usage=has_unreadable_usage,
        )

    def node_previews(self, run_id: str, *, max_chars: int = _PREVIEW_CHARS) -> dict[str, str]:
        """Return bounded, redacted result previews for completed non-stale agent, turn and tool nodes."""
        if max_chars <= 0:
            return {}
        size = _byte_len_sql("result_json", postgres=self.is_postgres)
        payload = "result_json" if self.is_postgres else "CAST(result_json AS BLOB)"
        sql = (
            f"SELECT key, {payload} AS result_blob "  # noqa: S608 - fixed column expression
            "FROM workflow_nodes "
            "WHERE run_id = ? AND stale = 0 AND state = 'completed' "
            "AND kind IN ('agent', 'turn', 'tool') AND result_file IS NULL "
            f"AND {size} <= ? AND result_json != 'null' "
            "ORDER BY seq"
        )
        with self.read_connection() as connection:
            rows = connection.execute(sql, (run_id, _MAX_PREVIEW_JSON_BYTES)).fetchall()
        previews: dict[str, str] = {}
        for row in rows:
            with suppress(Exception):
                if (preview := _format_node_preview(row["result_blob"], max_chars)) is not None:
                    previews[row["key"]] = preview
        return previews

    def append_log(self, run_id: str, epoch: int, text: str) -> None:
        """Append one line to a run's log, for the holder of *epoch*."""

        def append(connection: WorkflowConnection) -> None:
            _fenced(connection, run_id, epoch)
            _append_log(connection, run_id, text)

        self.write(append, run_id=run_id, changed=run_id)

    def set_status(self, run_id: str, epoch: int, text: str | None) -> None:
        """Replace the live progress text for the holder of *epoch*."""

        def stamp(connection: WorkflowConnection) -> None:
            _fenced(connection, run_id, epoch)
            status = _run_row_values({"status_text": text}, postgres=self.is_postgres)["status_text"]
            connection.execute("UPDATE workflow_runs SET status_text = ? WHERE run_id = ?", (status, run_id))

        self.write(stamp, run_id=run_id, changed=run_id)

    def log(self, run_id: str, limit: int = 50, *, attempt: int | None = None) -> list[str]:
        """Return the newest *limit* lines of a run's log, oldest first; optional *attempt* narrows to one attempt."""
        query = "SELECT text FROM workflow_log WHERE run_id = ?"
        params: tuple[object, ...] = (run_id,)
        if attempt is not None:
            query += " AND attempt = ?"
            params = (*params, attempt)
        query += " ORDER BY id DESC"
        if limit >= 0:
            query += " LIMIT ?"
            params = (*params, limit)
        with self.read_connection() as connection:
            rows = connection.execute(query, params).fetchall()
        return [row["text"].decode() if self.is_postgres else row["text"] for row in reversed(rows)]

    def get_source(self, run_id: str, attempt: int, name: str) -> tuple[bytes, str] | None:
        """Return the saved workflow bytes and SHA-256 snapshotted for *name* in *attempt*, if any."""
        with self.read_connection() as connection:
            row = connection.execute(
                "SELECT source, sha256 FROM workflow_sources WHERE run_id = ? AND attempt = ? AND name = ?",
                (run_id, attempt, name),
            ).fetchone()
        return None if row is None else (bytes(row["source"]), str(row["sha256"]))

    def get_pinned_source(
        self,
        run_id: str,
        name: str,
        *,
        up_to_attempt: int,
        sha256: str | None = None,
    ) -> tuple[bytes, str] | None:
        """Return the latest snapshot matching *sha256*, or the latest through *up_to_attempt* if no hash is given."""
        with self.read_connection() as connection:
            if sha256 is not None:
                row = connection.execute(
                    "SELECT source, sha256 FROM workflow_sources WHERE run_id = ? AND name = ? AND sha256 = ? "
                    "ORDER BY attempt DESC LIMIT 1",
                    (run_id, name, sha256),
                ).fetchone()
            else:
                row = connection.execute(
                    "SELECT source, sha256 FROM workflow_sources WHERE run_id = ? AND name = ? AND attempt <= ? "
                    "ORDER BY attempt DESC LIMIT 1",
                    (run_id, name, up_to_attempt),
                ).fetchone()
        return None if row is None else (bytes(row["source"]), str(row["sha256"]))

    def put_source(
        self,
        run_id: str,
        attempt: int,
        epoch: int,
        name: str,
        source: bytes,
        sha256: str,
    ) -> tuple[bytes, str]:
        """Snapshot *source* for *name* in *attempt* once, returning the winning bytes and SHA-256."""

        def save(connection: WorkflowConnection) -> tuple[bytes, str]:
            _fenced(connection, run_id, epoch)
            connection.execute(
                "INSERT INTO workflow_sources (run_id, attempt, name, source, sha256) VALUES (?, ?, ?, ?, ?) "
                "ON CONFLICT DO NOTHING",
                (run_id, attempt, name, source, sha256),
            )
            row = connection.execute(
                "SELECT source, sha256 FROM workflow_sources WHERE run_id = ? AND attempt = ? AND name = ?",
                (run_id, attempt, name),
            ).fetchone()
            assert row is not None
            return bytes(row["source"]), str(row["sha256"])

        return self.write(save, run_id=run_id)

    def admit_run_worker(
        self,
        run_id: str,
        worker_name: str,
        epoch: int,
        *,
        owner_scope: str,
        workspace_root: str,
        resource_profile: str | None,
        sandbox_json: str | None,
        commit: bool = True,
    ) -> WorkflowRunWorker | None:
        """Read *worker_name*'s persisted lock, or atomically insert it if absent and *commit* is True."""
        if not commit:
            with self.read_connection() as connection:
                return _select_run_worker(connection, run_id, worker_name)

        def admit(connection: WorkflowConnection) -> WorkflowRunWorker:
            _fenced(connection, run_id, epoch)
            existing = _select_run_worker(connection, run_id, worker_name)
            if existing is not None:
                return existing
            created = WorkflowRunWorker(
                owner_scope,
                workspace_root,
                resource_profile,
                sandbox_json,
                utc_timestamp(),
            )
            connection.execute(
                "INSERT INTO workflow_run_workers "
                "(run_id, worker_name, owner_scope, workspace_root, resource_profile, sandbox_json, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (run_id, worker_name, owner_scope, workspace_root, resource_profile, sandbox_json, created.created_at),
            )
            return created

        return self.write(admit, run_id=run_id)

    def prune(  # noqa: C901 - Keep the transactional recheck and deletion together.
        self,
        finished_before: str,
        held: Collection[str] | None = (),
        *,
        keep_headless: bool = False,
    ) -> int:
        """Delete finished runs that ended before *finished_before*, with all they own; return how many.

        A run of one of the jobs *held* stays: that job has not saved the run's report as its own end yet.
        So does every run of a job while nobody can say which those are (None). A run inside a run stays for as
        long as the run around it: what it spent is part of that run's totals, and its report is its call's.
        An unrelated run resumed by another script also stays while its usage is billed to a kept run.
        With *keep_headless*, a shared PostgreSQL store keeps detached headless runs and their descendants.
        The timestamps are compared as instants, because their text leaves out a zero fraction of a second.
        """
        cutoff = datetime.fromisoformat(finished_before)
        with self.read_connection() as connection:
            if not _prune_candidates(connection, cutoff, held, keep_headless=keep_headless, lock=False):
                return 0

        def delete(connection: WorkflowConnection) -> list[str]:
            deps = _prune_candidates(connection, cutoff, held, keep_headless=keep_headless, lock=True)
            if not deps:
                return []
            for link in connection.execute(
                "SELECT DISTINCT run_id, owner_run_id FROM workflow_usage_owners WHERE run_id != owner_run_id",
            ):
                if link["run_id"] in deps:
                    deps[link["run_id"]].add(link["owner_run_id"])
            kept = {row["run_id"] for row in connection.execute("SELECT run_id FROM workflow_runs")} - deps.keys()
            # Retain usage and results as long as the parent or billed owner stays.
            while staying := {run_id for run_id, owners in deps.items() if owners & kept}:
                kept |= staying
                deps = {run_id: owners for run_id, owners in deps.items() if run_id not in staying}
            run_ids = list(deps)
            if isinstance(connection, PostgresConnection):
                if run_ids:
                    connection.execute("DELETE FROM workflow_runs WHERE run_id = ANY(?::text[])", (run_ids,))
            else:
                connection.executemany("DELETE FROM workflow_runs WHERE run_id = ?", [(run_id,) for run_id in run_ids])
            return run_ids

        run_ids = self.write(delete)
        for run_id in run_ids:
            shutil.rmtree(workflow_agent_scratch_dir(self.directory, run_id), ignore_errors=True)
            if not self.is_postgres:
                shutil.rmtree(self.directory / "results" / run_id, ignore_errors=True)
        return len(run_ids)

    def _prepare_result(
        self,
        run_id: str,
        seq: int,
        generation: int,
        result: object,
    ) -> tuple[object, str | None, str | None]:
        """Inline a small result; prepare transactional chunks or publish a whole durable file for a large one."""
        encoded = _dumps(result)  # ASCII, so its length is its size in bytes.
        if len(encoded) <= _MAX_INLINE_RESULT_BYTES:
            return result, None, None
        result_file = f"results/{run_id}/{seq}-{generation}.json"
        preview = encoded[:_RESULT_PREVIEW_BYTES]
        if self.is_postgres:
            return preview, result_file, encoded
        path = self.directory / result_file
        for directory in (path.parent.parent, path.parent):
            create_directory_durable(directory, mode=0o700)
        write_json_file_durable(path, result, strict_atomic_replace=True)
        return preview, result_file, None

    def _select_runs(
        self,
        where: str,
        params: Iterable[object],
        *,
        limit: int | None = None,
    ) -> list[WorkflowRun]:
        query = f"SELECT * FROM workflow_runs WHERE {where} ORDER BY created_at DESC, run_id DESC"  # noqa: S608
        bound = tuple(params)
        if limit is not None and limit >= 0:
            query += " LIMIT ?"
            bound = (*bound, limit)
        with self.read_connection() as connection:
            rows = connection.execute(query, bound).fetchall()
        return [_run_from_row(row) for row in rows]

    def _select_nodes(self, where: str, params: tuple[object, ...], *, light: bool = False) -> list[WorkflowNode]:
        with self.read_connection() as connection:
            rows = _select_node_rows(connection, where, params, light=light)
        return [_node_from_row(row) for row in rows]

    def _cache_get[K, V](self, cache: OrderedDict[K, V], key: K | None) -> V | None:
        if key is None:
            return None
        with self._connection_use:
            value = cache.get(key)
            if value is not None:
                cache.move_to_end(key)
            return value

    def _cache_put[K, V](self, cache: OrderedDict[K, V], key: K, value: V, limit: int) -> None:
        with self._connection_use:
            cache[key] = value
            if len(cache) > limit:
                cache.popitem(last=False)

    def _clear_read_caches(self) -> None:
        """Drop cached reads while holding the connection-use lock."""
        self._run_cache.clear()
        self._node_cache.clear()
        self._nodes_cache.clear()

    def _migrate(self) -> None:
        with self._sqlite_transaction() as connection:
            connection.execute("CREATE TABLE IF NOT EXISTS workflow_schema (version INTEGER NOT NULL)")
            row = connection.execute("SELECT version FROM workflow_schema").fetchone()
            version = 0 if row is None else int(row["version"])
            if version > len(_MIGRATIONS):
                msg = f"Workflow store is from a newer MindRoom (schema {version})."
                raise WorkflowRunStoreError(msg)
            # Always apply the folded CREATE IF NOT EXISTS statements so a v1 store from an earlier branch build
            # picks up newly added tables without migration numbering, then run any later migrations in order.
            _create_schema(connection)
            for migration in _MIGRATIONS[max(version, 1) :]:
                if migration is not None:
                    migration(connection)
            if version < len(_MIGRATIONS):
                connection.execute("DELETE FROM workflow_schema")
                connection.execute("INSERT INTO workflow_schema (version) VALUES (?)", (len(_MIGRATIONS),))

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(
            self.database_path,
            isolation_level=None,
            timeout=_BUSY_TIMEOUT_SECONDS,
            check_same_thread=False,
        )
        try:
            connection.row_factory = sqlite3.Row
            if sqlite3.sqlite_version_info < _OCTET_LENGTH_VERSION:
                connection.create_function("octet_length", 1, _octet_length, deterministic=True)
            connection.execute("PRAGMA synchronous = FULL")
            connection.execute("PRAGMA foreign_keys = ON")
        except BaseException:
            connection.close()
            raise
        return connection

    @contextmanager
    def _using_store(self) -> Iterator[None]:
        with self._connection_use:
            if self._closed:
                msg = "Workflow run store is closed."
                raise WorkflowRunStoreError(msg)
            self._active += 1
        try:
            yield
        finally:
            with self._connection_use:
                self._active -= 1
                if not self._active:
                    self._connection_use.notify_all()

    @contextmanager
    def _sqlite_connection(self) -> Iterator[sqlite3.Connection]:
        with self._using_store():
            connection = self._local.connection
            if connection is None:
                connection = self._local.connection = self._connect()
                with self._connection_use:
                    self._connections.add(connection)
            yield connection

    @contextmanager
    def read_connection(self) -> Iterator[WorkflowConnection]:
        """Borrow a connection for a read or stream."""
        if (postgres := self._postgres) is not None:
            with self._using_store(), postgres.read_connection() as connection:
                yield connection
        else:
            with self._sqlite_connection() as connection:
                yield connection

    @contextmanager
    def _read_snapshot(self) -> Iterator[WorkflowConnection]:
        if (postgres := self._postgres) is not None:
            with self._using_store(), postgres.read_connection(snapshot=True) as connection:
                yield connection
        else:
            with self._sqlite_connection() as connection, connection:
                connection.execute("BEGIN")
                yield connection

    @contextmanager
    def _sqlite_transaction(self) -> Iterator[sqlite3.Connection]:
        with self._sqlite_connection() as connection:
            connection.execute("BEGIN IMMEDIATE")
            try:
                with connection:
                    yield connection
            finally:
                with self._connection_use:
                    self._clear_read_caches()

    @contextmanager
    def write_transaction(self, *, run_id: str | None = None) -> Iterator[WorkflowConnection]:
        """Borrow a write transaction, optionally locking one run before mutations."""
        if (postgres := self._postgres) is not None:
            with self._using_store(), postgres.transaction() as connection:
                if run_id is not None:
                    connection.lock_run(run_id)
                yield connection
        else:
            with self._sqlite_transaction() as connection:
                yield connection

    def write[T](
        self,
        operation: Callable[[WorkflowConnection], T],
        *,
        run_id: str | None = None,
        changed: str | None = None,
        control_may_settle: bool = False,
    ) -> T:
        """Run a retry-safe DB operation, publishing a local change only after the successful commit."""

        def transact() -> T:
            with self.write_transaction(run_id=run_id) as connection:
                return operation(connection)

        result = run_with_retry(transact) if self.is_postgres else transact()
        if changed is not None and self.on_change is not None:
            self.on_change(changed)
        if control_may_settle and (wake := self.on_control_decision) is not None:
            wake()
        return result


def open_workflow_run_store(
    runtime_paths: RuntimePaths,
    *,
    config: Config | None = None,
    require_existing: bool = False,
) -> WorkflowRunStore:
    """Use in-force settings if pinned, otherwise resolve the standalone config (defaulting to SQLite)."""
    settings = effective_store_database(runtime_paths, "workflow_runs", config)
    sqlite_path = workflow_runs_dir(runtime_paths) / "workflow_runs.sqlite3"
    if require_existing and settings.backend == "sqlite" and not sqlite_path.is_file():
        raise FileNotFoundError(sqlite_path)
    return WorkflowRunStore.from_database(settings, sqlite_path=sqlite_path)


def _prune_candidates(
    connection: WorkflowConnection,
    cutoff: datetime,
    held: Collection[str] | None,
    *,
    keep_headless: bool,
    lock: bool,
) -> dict[str, set[str]]:
    """Find expired terminal runs and their parents, locking the candidates only in the write transaction."""
    pg = isinstance(connection, PostgresConnection)
    scope = " AND room_id NOT LIKE ?" if pg and keep_headless else ""
    params = (*_TERMINAL_STATE_VALUES, _HEADLESS_ROOMS) if scope else _TERMINAL_STATE_VALUES
    # Ordered row locks keep the candidate states/timestamps stable against a concurrent reopen.
    locking = " ORDER BY run_id FOR NO KEY UPDATE" if pg and lock else ""
    rows = connection.execute(
        f"SELECT run_id, job_id, finished_at, parent_run_id FROM workflow_runs "  # noqa: S608
        f"WHERE state IN ({_TERMINAL_STATE_PLACEHOLDERS}) AND finished_at IS NOT NULL{scope} "
        "AND NOT EXISTS (SELECT 1 FROM workflow_control_feedback f WHERE f.run_id = workflow_runs.run_id)"
        f"{locking}",
        params,
    )
    return {
        row["run_id"]: {row["parent_run_id"]} if row["parent_run_id"] is not None else set()
        for row in rows
        if (row["job_id"] is None or (held is not None and row["job_id"] not in held))
        and datetime.fromisoformat(row["finished_at"]) < cutoff
    }


def _usage_owner(connection: WorkflowConnection, run_id: str) -> tuple[str, str] | None:
    """Follow nested ownership, not just the ancestry of a run resumed independently."""
    seen: set[str] = set()
    while run_id not in seen:
        seen.add(run_id)
        sql = "SELECT owner, parent_run_id FROM workflow_runs WHERE run_id = ?"
        row = connection.execute(sql, (run_id,)).fetchone()
        if row is None or (owner := row["owner"]) is None:
            break
        if (parent := nested_owner_parent(owner, row["parent_run_id"])) is None:
            return run_id, owner
        run_id = parent
    return None


def _legacy_attached_runs(connection: WorkflowConnection, run_id: str) -> set[str]:
    """Find descendants that never changed owner along any link to the original invocation."""
    children: dict[str, list[str]] = defaultdict(list)
    rows = connection.execute(
        _RUN_TREE + "SELECT run_id, parent_run_id, owner, claims_json "
        "FROM workflow_runs JOIN runs ON run_id = id "
        "WHERE substr(owner, 1, 7) = 'nested:' AND (origin_job_id IS NULL OR origin_job_id = owner)",
        (run_id,),
    )
    for row in rows:
        # Stored reports can contain escaped NULs, which PostgreSQL's JSON key reader rejects.
        if row["parent_run_id"] is not None and not (set(json.loads(row["claims_json"])) - {"null", row["owner"]}):
            children[row["parent_run_id"]].append(row["run_id"])
    attached, pending = {run_id}, [run_id]
    while pending:
        for child in children.get(pending.pop(), []):
            if child not in attached:
                attached.add(child)
                pending.append(child)
    return attached


def _usage_cost_incomplete(entry: dict[str, Any]) -> bool:
    if "cost_unknown" in entry:
        return entry["cost_unknown"] is True
    # Older writers did not persist settlement completeness alongside provider calls.
    return any(
        isinstance(call, dict) and (call.get("cost_usd") is None or call.get("cost_unknown") is True)
        for call in entry.get("provider_calls") or ()
    )


def _read_cache_stamp(connection: WorkflowConnection) -> tuple[sqlite3.Connection, int, int] | None:
    if not isinstance(connection, sqlite3.Connection) or connection.in_transaction:
        return None
    # data_version tracks other connections' commits, and is only comparable on the same connection.
    version = connection.execute("PRAGMA data_version").fetchone()[0]
    return connection, version, connection.total_changes


def _row_chars(row: WorkflowRow) -> int:
    return sum(len(value) for column in row.keys() if isinstance(value := row[column], (str, bytes)))  # noqa: SIM118


def _retained_claim(claim: str | dict[str, object]) -> str | dict[str, object] | None:
    """Bound envelope metadata independently of the original report character allowance."""
    report = claim["report"] if isinstance(claim, dict) else claim
    assert isinstance(report, str)
    if len(report) > _MAX_KEPT_REPORT_CHARS:
        return None
    if isinstance(claim, dict):
        metadata = {key: value for key, value in claim.items() if key != "report"}
        if len(_dumps(metadata)) <= _MAX_KEPT_DELIVERY_METADATA_CHARS:
            return claim
    # Even oversized metadata must not evict a report that fits.
    return report


def _dumps(value: object) -> str:
    return json.dumps(value, separators=(",", ":"))


def _copy_decoded_json[T](value: T) -> T:
    """Copy a JSON tree's containers, reusing its immutable keys and scalars."""
    if not isinstance(value, (dict, list)):
        return value

    stack: list[dict[str, object] | list[object]] = []

    def copy_container(item: dict[str, object] | list[object]) -> dict[str, object] | list[object]:
        copied = item.copy()
        stack.append(copied)
        return copied

    root = copy_container(value)
    while stack:
        container = stack.pop()
        if isinstance(container, dict):
            for key, item in container.items():
                if isinstance(item, (dict, list)):
                    container[key] = copy_container(item)
        else:
            for index, item in enumerate(container):
                if isinstance(item, (dict, list)):
                    container[index] = copy_container(item)
    return cast("T", root)


def _column(field_name: str, json_fields: frozenset[str]) -> str:
    return f"{field_name}_json" if field_name in json_fields else field_name


def _json_value(value: object) -> str | None:
    if isinstance(value, TurnRestrictions):
        return encode_stored_turn_restrictions(value)
    return _dumps(asdict(value) if isinstance(value, DispatchHandle) else value)


def _row_values(values: Mapping[str, object], json_fields: frozenset[str]) -> dict[str, object]:
    """Return column values for *values*; fields in *json_fields* are stored as JSON text."""
    return {
        _column(name, json_fields): _json_value(value)
        if name in json_fields
        else int(value)
        if isinstance(value, bool)
        else value
        for name, value in values.items()
    }


def _run_row_values(fields: Mapping[str, object], *, postgres: bool) -> dict[str, object]:
    values = _row_values(fields, _RUN_JSON_FIELDS)
    if postgres:
        for field in _RUN_UTF8_FIELDS:
            if isinstance(text := values.get(field), str):
                values[field] = text.encode()
    return values


def _run_values(run: WorkflowRun, *, postgres: bool) -> dict[str, object]:
    values = _run_row_values({**asdict(run), "turn_restrictions": run.turn_restrictions}, postgres=postgres)
    values.pop("scratch_workers")
    values["reservation_digest"] = _reservation_digest(run)
    return values


def _insert(
    connection: WorkflowConnection,
    insert_into: str,
    values: dict[str, object],
    *,
    suffix: str = "",
) -> int:
    return connection.execute(
        f"{insert_into} ({', '.join(values)}) VALUES ({', '.join('?' * len(values))}) {suffix}",
        tuple(values.values()),
    ).rowcount


def is_sandboxed_workflow_request(request: Mapping[str, object]) -> bool:
    """Whether an agent or session runs in a sandbox and cannot receive peer messages."""
    return request.get("sandbox") is True or request.get("mount_dir") is not None


def _merge_registration_links(
    connection: WorkflowConnection,
    run_id: str,
    key: str,
    generation: int,
    links: Mapping[str, str],
) -> bool:
    # These patches only carry child display metadata or private replay evidence, not event IDs.
    row = connection.execute(
        "SELECT links_json FROM workflow_nodes WHERE run_id = ? AND key = ? AND generation = ? AND kind = 'session'",
        (run_id, key, generation),
    ).fetchone()
    if row is None:
        return False
    connection.execute(
        "UPDATE workflow_nodes SET links_json = ? WHERE run_id = ? AND key = ? AND generation = ?",
        (_dumps(json.loads(row["links_json"]) | links), run_id, key, generation),
    )
    return True


def _has_event_link(links: object) -> bool:
    return isinstance(links, dict) and "event_id" in links


_PG_NODE_PROJECTIONS = """
    RETURNING run_id, key, kind
    ), peer AS (
        INSERT INTO workflow_peer_names SELECT run_id, key FROM saved WHERE kind IN ('agent', 'session')
        ON CONFLICT DO NOTHING
    ), unpeer AS (
        DELETE FROM workflow_peer_names p USING saved s
        WHERE (p.run_id, p.key) = (s.run_id, s.key) AND s.kind NOT IN ('agent', 'session')
    ), question AS (
        INSERT INTO workflow_questions SELECT run_id, key FROM saved WHERE kind = 'ask' ON CONFLICT DO NOTHING
    )
    DELETE FROM workflow_questions q USING saved s
    WHERE (q.run_id, q.key) = (s.run_id, s.key) AND s.kind != 'ask'
"""


def _node_row_values(fields: Mapping[str, object], *, postgres: bool) -> dict[str, object]:
    values = _row_values(fields, _NODE_JSON_FIELDS)
    if postgres and isinstance(label := values.get("label"), str):
        # Labels can contain NULs copied from a question, prompt or caller-supplied label.
        values["label"] = label.encode()
    return values


def _put_node(connection: WorkflowConnection, node: WorkflowNode) -> None:
    postgres = isinstance(connection, PostgresConnection)
    values = _node_row_values(asdict(node), postgres=postgres)
    if not postgres:
        del values["result_size_bytes"]
        _insert(connection, "INSERT OR REPLACE INTO workflow_nodes", values)
        return
    values.update(
        light_request_json=_dumps({"op": node.request.get("op")}),
        sandboxed=is_sandboxed_workflow_request(node.request),
        has_event_link=_has_event_link(node.links),
    )
    updates = ", ".join(f"{column} = excluded.{column}" for column in values if column not in {"run_id", "key", "seq"})
    _insert(
        connection,
        "WITH saved AS (INSERT INTO workflow_nodes",
        values,
        suffix=f"ON CONFLICT (run_id, key) DO UPDATE SET {updates} {_PG_NODE_PROJECTIONS}",
    )


def _spill_size(encoded: str | None) -> int | None:
    return None if encoded is None else len(encoded)


def _write_spill(
    connection: WorkflowConnection,
    run_id: str,
    seq: int,
    generation: int,
    encoded: str | None,
) -> None:
    if encoded is not None:
        assert isinstance(connection, PostgresConnection)
        chunks = (
            encoded[start : start + _RESULT_CHUNK_BYTES].encode()
            for start in range(0, len(encoded), _RESULT_CHUNK_BYTES)
        )
        connection.write_chunks(run_id, seq, generation, chunks)


def _record_fields(row: WorkflowRow, *, skip: Collection[str] = ()) -> dict[str, Any]:
    return {
        column.removesuffix("_json"): json.loads(row[column]) if column.endswith("_json") else row[column]
        for column in row.keys()  # noqa: SIM118
        if column not in skip
    }


def _run_from_row(row: WorkflowRow) -> WorkflowRun:
    values = _record_fields(
        row,
        skip={"reservation_digest", "hook_source", "turn_restrictions_json", "settlement_revision"},
    )
    for field in _RUN_UTF8_FIELDS:
        if isinstance(text := values.get(field), bytes):
            values[field] = text.decode()
    values.update(
        state=WorkflowRunState(values["state"]),
        scratch_workers=row["reservation_digest"].startswith(_SCRATCH_RESERVATION),
        large=bool(values["large"]),
        turn_restrictions=decode_stored_turn_restrictions(row),
    )
    return WorkflowRun(**values)


def _node_from_row(row: WorkflowRow) -> WorkflowNode:
    values = _record_fields(row, skip={"light_request_json", "has_event_link", "sandboxed"})
    if isinstance(label := values["label"], bytes):
        values["label"] = label.decode()
    values.update(
        state=WorkflowNodeState(values["state"]),
        stale=bool(values["stale"]),
        cached=bool(values["cached"]),
        protected=NodeProtection(values["protected"]),
        abandoned=bool(values["abandoned"]),
    )
    if values["handle"] is not None:
        values["handle"] = DispatchHandle(**values["handle"])
    if values["members"] is not None:
        values["members"] = tuple(values["members"])
    return WorkflowNode(**values)


def _copy_node(node: WorkflowNode) -> WorkflowNode:
    return replace(
        node,
        request=_copy_decoded_json(node.request),
        result=_copy_decoded_json(node.result),
        error=_copy_decoded_json(node.error),
        links=_copy_decoded_json(node.links),
    )


def _select_node_rows(
    connection: WorkflowConnection,
    where: str,
    params: tuple[object, ...],
    *,
    light: bool = False,
) -> Sequence[WorkflowRow]:
    columns = (_PG_LIGHT_COLUMNS if isinstance(connection, PostgresConnection) else _LIGHT_COLUMNS) if light else "*"
    return connection.execute(
        f"SELECT {columns} FROM workflow_nodes WHERE {where} ORDER BY seq",  # noqa: S608
        params,
    ).fetchall()


def _select_run_row(connection: WorkflowConnection, run_id: str) -> WorkflowRow:
    row = connection.execute("SELECT * FROM workflow_runs WHERE run_id = ?", (run_id,)).fetchone()
    if row is None:
        raise WorkflowRunNotFoundError(run_id)
    return row


def _select_run(connection: WorkflowConnection, run_id: str) -> WorkflowRun:
    return _run_from_row(_select_run_row(connection, run_id))


def _write_run(connection: WorkflowConnection, run: WorkflowRun, changes: dict[str, object]) -> WorkflowRun:
    """Write *changes* to the row of *run* and return the run as stored."""
    run = replace(run, **changes)
    values = _run_row_values(changes, postgres=isinstance(connection, PostgresConnection))
    if values:
        connection.execute(
            f"UPDATE workflow_runs SET {', '.join(f'{column} = ?' for column in values)} WHERE run_id = ?",  # noqa: S608
            (*values.values(), run.run_id),
        )
    return run


_AMENDMENT_COLUMNS = tuple(field.name for field in fields(Amendment))
_AMENDMENT_FIELDS = ", ".join(_AMENDMENT_COLUMNS)
_VALIDATION_INTERRUPTED = "Validation was interrupted; resubmit the amendment."


def _pending_amendment(connection: WorkflowConnection, run_id: str, columns: str) -> WorkflowRow | None:
    return connection.execute(
        f"SELECT {columns} FROM workflow_amendments WHERE run_id = ? AND source IS NOT NULL",  # noqa: S608 - Fixed columns.
        (run_id,),
    ).fetchone()


def _amendment(row: WorkflowRow) -> Amendment:
    return Amendment(**{key: row[key] for key in _AMENDMENT_COLUMNS})


def _select_amendment(connection: WorkflowConnection, run_id: str, proposal_id: str) -> Amendment | None:
    row = connection.execute(
        f"SELECT {_AMENDMENT_FIELDS} FROM workflow_amendments WHERE run_id = ? AND id = ?",  # noqa: S608
        (run_id, proposal_id),
    ).fetchone()
    return None if row is None else _amendment(row)


def _update_amendments(
    connection: WorkflowConnection,
    run: WorkflowRun,
    edits: dict[str, object],
    *,
    clear_prefix: bool,
) -> None:
    if clear_prefix:
        connection.execute("UPDATE workflow_nodes SET protected = 0 WHERE run_id = ? AND protected != 0", (run.run_id,))
        edits["revision"] = None
    if edits.get("finished_at") is not None or edits.get("state") in TERMINAL_RUN_STATES:
        _close_amendments(
            connection,
            run.run_id,
            "overtaken",
            "The run stopped or reported before the amendment could apply.",
        )
    elif edits.get("state") is WorkflowRunState.STARTING and not clear_prefix:
        pending = _pending_amendment(connection, run.run_id, "status")
        if pending is not None and pending["status"] == "validating":
            # The offer already sealed its cut; rows outside it are ordinary recovery work.
            _close_amendments(connection, run.run_id, "rejected", _VALIDATION_INTERRUPTED)
        elif pending is not None:
            where = "run_id = ? AND attempt = ? AND stale = 0"
            rows = _select_node_rows(connection, where, (run.run_id, run.attempt), light=True)
            seqs = [n.seq for n in sdk_transcript(map(_node_from_row, rows), run.attempt) if not n.protected]
            _set_protection(connection, run.run_id, seqs, NodeProtection.RECOVERING)


def _adopt_display_groups(connection: WorkflowConnection, node: WorkflowNode, attempt: object) -> None:
    where = "run_id = ? AND lane = ? AND kind = 'group'"
    rows = _select_node_rows(connection, where, (node.run_id, node.key), light=True)
    for group in map(_node_from_row, rows):
        if "child_run_id" in group.links and owns_child_group(node, group):
            connection.execute(
                "UPDATE workflow_nodes SET attempt = ?, stale = 0, cached = 1 WHERE run_id = ? AND key = ?",
                (attempt, node.run_id, group.key),
            )


def _passive_orphan(connection: WorkflowConnection) -> str:
    """A prior unprotected passive wait has no live caller; a queued question must also be unposted."""
    unposted = (
        "NOT has_event_link"
        if isinstance(connection, PostgresConnection)
        else "json_type(links_json, '$.event_id') IS NULL"
    )
    return (
        "attempt < ? AND protected = 0 AND handle_json = 'null' AND kind IN ('ask', 'sleep', 'inbox') "
        f"AND (state = 'waiting' OR (state = 'queued' AND kind != 'inbox' AND {unposted}))"
    )


def _offer_cut(
    connection: WorkflowConnection,
    run: WorkflowRun,
    pending: WorkflowRow,
    *,
    skipped_group: str | None,
) -> tuple[str, list[WorkflowNode]] | None:
    blocker = connection.execute(
        "SELECT 1 FROM workflow_nodes WHERE run_id = ? AND state IN ('queued', 'running', 'waiting') "  # noqa: S608
        f"AND NOT ({_passive_orphan(connection)}) LIMIT 1",
        (run.run_id, run.attempt),
    ).fetchone()
    if blocker is not None:
        return None
    rows = list(map(_node_from_row, _select_node_rows(connection, "run_id = ?", (run.run_id,), light=True)))
    cut = [row for row in sdk_transcript(rows, run.attempt) if mandatory_history(row)]
    if skipped_group is not None and not _proved_skip_cut(cut, skipped_group):
        return None
    if (missing := next((row for row in cut if not has_amendment_proof(row)), None)) is not None:
        _close_amendments(
            connection,
            run.run_id,
            "rejected",
            f"Cannot verify the original request of {missing.public_id}.",
        )
        return None
    seqs = [n.seq for n in cut if n.protected is not NodeProtection.SEALED]
    _set_protection(connection, run.run_id, seqs, NodeProtection.SEALED)
    connection.execute(
        "UPDATE workflow_amendments SET status = 'validating', epoch = ? WHERE run_id = ? AND id = ?",
        (run.epoch, run.run_id, pending["id"]),
    )
    return pending["source"], cut


def _proved_skip_cut(cut: list[WorkflowNode], group_key: str) -> bool:
    """Prove a recorded skip in the reported fan-out at a root or inline saved run() boundary."""
    groups = {node.key: node for node in cut if node.kind == "group" and node.state is WorkflowNodeState.COMPLETED}
    fanout = groups.get(group_key)
    if fanout is None or fanout.request.get("op") not in {"parallel", "foreach"}:
        return False
    anchor = fanout
    while (parent_key := parent_group(anchor.lane)) is not None:
        parent = groups.get(parent_key)
        if parent is None or parent.request.get("op") != "run" or parent.members != (anchor.lane,):
            return False
        # Strict candidate replay already checks the exact saved-source pin for every enclosing run().
        anchor = parent
    if any(not node.lane and node.idx > anchor.idx for node in cut):
        return False
    fanout_prefix = f"{fanout.lane}/{fanout.idx}:"
    # Only the SDK sees which errors escaped; every row, even a handled failure, still needs exact replay.
    return any(
        node.lane.startswith(fanout_prefix)
        and node.kind == "agent"
        and node.state is WorkflowNodeState.FAILED
        and (node.error or {}).get("kind") == "skipped"
        for node in cut
    )


def _set_protection(
    connection: WorkflowConnection,
    run_id: str,
    seqs: list[int],
    protection: NodeProtection,
) -> None:
    if seqs:
        if isinstance(connection, PostgresConnection):
            selection, ids = "SELECT unnest(?::bigint[])", seqs
        else:
            selection, ids = "SELECT value FROM json_each(?)", _dumps(seqs)
        connection.execute(
            "UPDATE workflow_nodes SET protected = ? WHERE run_id = ? "  # noqa: S608 - Fixed selectors.
            f"AND seq IN ({selection})",
            (int(protection), run_id, ids),
        )


def _close_amendments(connection: WorkflowConnection, run_id: str, status: str, detail: str | None) -> None:
    saved = connection.execute(
        "UPDATE workflow_amendments SET status = ?, detail = ?, source = NULL WHERE run_id = ? AND source IS NOT NULL "
        "RETURNING id",
        (status, detail, run_id),
    ).fetchone()
    if saved is not None:
        connection.execute(
            "INSERT INTO workflow_control_feedback (run_id, op_id) VALUES (?, ?)",
            (run_id, saved["id"]),
        )
        _append_log(connection, run_id, f"Workflow amendment {status}.")


def _may_abandon_claim(
    connection: WorkflowConnection,
    run_id: str,
    key: str,
    generation: int,
    saved: WorkflowRow,
) -> bool:
    """Do not abandon a prior seal or a claim that already affected the mailbox."""
    if saved["protected"] == NodeProtection.SEALED:
        return False
    kind = saved["kind"]
    if kind == "turn":
        # A queued turn may inherit a positive cursor; only a drain changes its effective message.
        request = json.loads(saved["request_json"])
        message = request.get("message")
        if not isinstance(message, str) or request.get("effective_message") != message:
            return False
    elif (
        connection.execute(
            "SELECT 1 FROM workflow_cursors WHERE run_id = ? AND reader_key = ? AND reader_generation = ? AND seq > 0",
            (run_id, key, generation),
        ).fetchone()
        is not None
    ):
        return False
    # Only admission of this successor could have withdrawn its immediate predecessor's unread mail.
    return (
        generation == 1
        or kind not in _WITHDRAWS_MAIL
        or connection.execute(
            "SELECT 1 FROM workflow_messages WHERE run_id = ? AND sender_key = ? AND sender_generation = ? "
            "AND withdrawn = 1 LIMIT 1",
            (run_id, key, generation - 1),
        ).fetchone()
        is None
    )


def withdraw_unread(connection: WorkflowConnection, run_id: str, sender_key: str, generation: int) -> int:
    """Withdraw an old generation's unread mail when its replacement is recorded."""
    return connection.execute(
        "UPDATE workflow_messages SET withdrawn = 1 "
        "WHERE run_id = ? AND sender_key = ? AND sender_generation = ? AND withdrawn = 0 AND was_read = 0",
        (run_id, sender_key, generation),
    ).rowcount


def require_live_control(
    connection: WorkflowConnection,
    run_id: str,
    epoch: int | None,
    *,
    refusal: Callable[[], str | None] | None = None,
) -> None:
    """Check liveness, report and current access under the run lock, after deduplication."""
    row = connection.execute(
        "SELECT epoch, state, finished_at, parent_run_id FROM workflow_runs WHERE run_id = ?",
        (run_id,),
    ).fetchone()
    if (
        row is None
        or row["epoch"] != epoch
        or row["state"] not in SERVED_RUN_STATES
        or (row["finished_at"] is not None or row["parent_run_id"] is not None)
    ):
        msg = "This workflow is no longer accepting live controls."
        raise WorkflowRunStoreError(msg)
    if refusal is not None and (detail := refusal()) is not None:
        raise WorkflowRunStoreError(detail)


def _append_log(connection: WorkflowConnection, run_id: str, text: str) -> None:
    connection.execute(
        "INSERT INTO workflow_log (run_id, attempt, created_at, text) "
        "SELECT run_id, attempt, ?, ? FROM workflow_runs WHERE run_id = ?",
        (utc_timestamp(), text.encode() if isinstance(connection, PostgresConnection) else text, run_id),
    )


def _fenced(connection: WorkflowConnection, run_id: str, epoch: int) -> None:
    """Refuse a write outside the live run's epoch without loading its payload."""
    row = (
        connection.locked_run
        if isinstance(connection, PostgresConnection)
        else connection.execute("SELECT epoch, state FROM workflow_runs WHERE run_id = ?", (run_id,)).fetchone()
    )
    if row is None:
        raise WorkflowRunNotFoundError(run_id)
    _check_fence(run_id, epoch, row["epoch"], row["state"], LIVE_RUN_STATES)


def _check_fence(run_id: str, epoch: int, current: int, state: str, when: Collection[WorkflowRunState]) -> None:
    if current != epoch or state not in when:
        msg = f"Run {run_id} has moved on from what this write was decided on."
        raise SupersededAttemptError(msg)


def _require_slot(connection: WorkflowConnection, run: WorkflowRun, max_active: int | None) -> None:
    """Refuse a top-level run that would become live once its agent and owner have *max_active* live ones."""
    if max_active is None or run.parent_run_id is not None:
        return
    counts = connection.execute(
        "SELECT COUNT(*) AS active FROM workflow_runs WHERE agent_name = ? AND owner_user_id = ? "  # noqa: S608
        f"AND parent_run_id IS NULL AND state NOT IN ({_TERMINAL_STATE_PLACEHOLDERS})",
        (run.agent_name, run.owner_user_id, *_TERMINAL_STATE_VALUES),
    ).fetchone()
    assert counts is not None
    if counts["active"] >= max_active:
        msg = f"You have {max_active} workflow runs in progress, the limit. Wait for one to end or cancel one."
        raise WorkflowRunStoreError(msg)


def _forget_after(connection: WorkflowConnection, run_id: str, key: str, attempt: int) -> None:
    """Mark each earlier-attempt call after *key* dirty so it runs again when reached.

    What follows the node in its lane or in a lane opened there, and the same after each group around it, gets
    a dirty marker (including live rows from earlier attempts). Agents keep their original identity in the marker
    so a clean skip can still be replayed after its job settles. Explicit reruns (`digest = ''`) and indeterminate
    rows keep their own digests and rules.
    No row of the node's own attempt or a later one is touched.
    """
    # A reservation is attempt zero; the engine creates nodes only after the first attempt starts.
    if attempt <= 1:
        return
    if isinstance(connection, PostgresConnection):
        lanes: list[str] = []
        indices: list[int] = []
        group: str | None = key
        while group is not None:
            lane, index = split_key(group)
            lanes.append(lane)
            indices.append(index)
            group = parent_group(lane)
        connection.execute(
            """
            UPDATE workflow_nodes n SET digest = CASE WHEN kind = 'agent' THEN ? || digest ELSE ? END
            WHERE run_id = ? AND state != 'indeterminate' AND attempt < ? AND protected = 0
            AND digest NOT IN ('', ?) AND substr(digest, 1, ?) != ?
            AND EXISTS (
                SELECT 1 FROM unnest(?::text[], ?::bigint[]) AS g(lane, idx)
                WHERE (n.lane = g.lane AND n.idx > g.idx)
                  OR (substr(n.lane, 1, char_length(g.lane) + 1) = g.lane || '/'
                      AND COALESCE(substring(substr(n.lane, char_length(g.lane) + 2) FROM '^[+-]{0,1}[0-9]+')::bigint, 0) > g.idx)
            )
            """,
            (
                DIRTY_AGENT_PREFIX,
                DIRTY_DIGEST,
                run_id,
                attempt,
                DIRTY_DIGEST,
                len(DIRTY_AGENT_PREFIX),
                DIRTY_AGENT_PREFIX,
                lanes,
                indices,
            ),
        )
        return
    group = key
    while group is not None:
        lane, index = split_key(group)
        connection.execute(
            "UPDATE workflow_nodes SET digest = CASE WHEN kind = 'agent' THEN :prefix || digest ELSE :dirty END "
            "WHERE run_id = :run AND state != 'indeterminate' "
            "AND digest NOT IN ('', :dirty) AND substr(digest, 1, :prefix_size) != :prefix "
            "AND attempt < :attempt AND protected = 0 "
            "AND ((lane = :lane AND idx > :idx) "
            "OR (substr(lane, 1, :size + 1) = :lane || '/' AND CAST(substr(lane, :size + 2) AS INTEGER) > :idx))",
            {
                "dirty": DIRTY_DIGEST,
                "run": run_id,
                "attempt": attempt,
                "lane": lane,
                "idx": index,
                "size": len(lane),
                "prefix_size": len(DIRTY_AGENT_PREFIX),
                "prefix": DIRTY_AGENT_PREFIX,
            },
        )
        group = parent_group(lane)


def matches_detached_owner(run: WorkflowRun, identity: ToolExecutionIdentity) -> bool:
    """Require the exact authenticated identity and durable conversation of a detached run."""
    return run.execution_identity == serialize_tool_execution_identity(identity) and (
        run.agent_name,
        run.owner_user_id,
        run.room_id,
        run.thread_root_event_id,
    ) == (identity.agent_name, identity.requester_id, durable_conversation_scope(identity), identity.resolved_thread_id)


def owned_run(store: WorkflowRunStore, run_id: str, *, agent_name: str, requester_id: str) -> WorkflowRun:
    """Return the run *run_id* for its owner; another owner's ID raises exactly as an unknown one does.

    Every lookup of a run for a caller goes through here.
    """
    run = store.get_run(run_id)
    if run.agent_name != agent_name or run.owner_user_id != requester_id:
        raise WorkflowRunNotFoundError(run_id)
    return run


def _reservation_digest(run: WorkflowRun) -> str:
    """Return the digest of what a redelivered start must share with the run it hits.

    It is taken once, when the run is reserved: the owner, the script as first submitted, and the
    arguments in canonical JSON, in which key order does not matter and `true` is not `1`. The scratch
    prefix binds the immutable mode without changing the historical ordinary reservation bytes.
    """
    digest = result_digest(
        [run.agent_name, run.owner_user_id, run.room_id, run.thread_root_event_id, run.source_digest, run.args],
    )
    return f"{_SCRATCH_RESERVATION}{digest}" if run.scratch_workers else digest


def sum_usage(entries: Iterable[dict[str, Any]]) -> UsageTotals:
    """Sum usage entries; an entry without a price makes the cost a lower bound."""
    totals: UsageTotals = {
        "input_tokens": 0,
        "output_tokens": 0,
        "tool_calls": 0,
    }
    costs: list[float] = []
    cost_unknown = False
    for entry in entries:
        for name in ("input_tokens", "output_tokens", "tool_calls"):
            totals[name] += entry.get(name) or 0
        if (steps := entry.get("steps")) is not None:
            totals["steps"] = totals.get("steps", 0) + steps
        if (peak := entry.get("ctx_peak_tokens")) is not None:
            totals["ctx_peak_tokens"] = max(totals.get("ctx_peak_tokens", 0), peak)
        if (cost := entry.get("cost_usd")) is not None:
            costs.append(cost)
        cost_unknown |= cost is None or entry.get("cost_unknown") is True
    totals["cost_unknown"] = cost_unknown
    totals["cost_usd"] = math.fsum(costs)
    return totals


def _count_progress(connection: WorkflowConnection, run_id: str, state: WorkflowNodeState, *, settled: bool) -> None:
    """Record a settlement and reset idle attempts on completion in the node's own transaction."""
    completed = state is WorkflowNodeState.COMPLETED
    if completed or settled:
        connection.execute(
            "UPDATE workflow_runs SET idle_resumes = CASE WHEN ? THEN 0 ELSE idle_resumes END, "
            "settlement_revision = settlement_revision + ? WHERE run_id = ?",
            (completed, int(settled), run_id),
        )


def _create_schema(connection: sqlite3.Connection) -> None:
    for statement in _SCHEMA_STATEMENTS:
        connection.execute(statement)


_SCHEMA_STATEMENTS = (
    """
    CREATE TABLE IF NOT EXISTS workflow_runs (
        run_id TEXT PRIMARY KEY, origin_job_id TEXT UNIQUE, reservation_digest TEXT NOT NULL,
        parent_run_id TEXT, parent_node_key TEXT, depth INTEGER NOT NULL,
        epoch INTEGER NOT NULL, owner TEXT, claims_json TEXT NOT NULL,
        agent_name TEXT NOT NULL, owner_user_id TEXT NOT NULL, room_id TEXT NOT NULL, thread_root_event_id TEXT,
        execution_identity_json TEXT NOT NULL, persona_json TEXT NOT NULL, title TEXT, description TEXT, status_text TEXT,
        source TEXT NOT NULL, source_digest TEXT NOT NULL, previous_source_digest TEXT, args_json TEXT NOT NULL,
        max_concurrent INTEGER NOT NULL, max_cost_usd REAL, large INTEGER NOT NULL, resource_profile TEXT,
        runtime_seconds_left REAL, state TEXT NOT NULL, attempt INTEGER NOT NULL, idle_resumes INTEGER NOT NULL,
        script_run_id TEXT, job_id TEXT, card_event_id TEXT, card_epoch INTEGER, result_json TEXT NOT NULL, error TEXT,
        created_at TEXT NOT NULL, finished_at TEXT, turn_restrictions_json TEXT,
        budget_stop_json TEXT NOT NULL DEFAULT 'null', settlement_revision INTEGER NOT NULL DEFAULT 0
    )
    """,
    "CREATE INDEX IF NOT EXISTS workflow_runs_script_run_idx ON workflow_runs(script_run_id)",
    "CREATE INDEX IF NOT EXISTS workflow_runs_parent_run_idx ON workflow_runs(parent_run_id)",
    "CREATE INDEX IF NOT EXISTS workflow_runs_owner_state_idx "
    "ON workflow_runs(agent_name, owner_user_id, parent_run_id, state)",
    "CREATE INDEX IF NOT EXISTS workflow_runs_maintenance_idx "
    "ON workflow_runs(created_at DESC, run_id DESC, state, finished_at, job_id, parent_run_id, owner)",
    """
    CREATE TABLE IF NOT EXISTS workflow_nodes (
        run_id TEXT NOT NULL REFERENCES workflow_runs(run_id) ON DELETE CASCADE,
        key TEXT NOT NULL, seq INTEGER NOT NULL, kind TEXT NOT NULL, lane TEXT NOT NULL, idx INTEGER NOT NULL,
        digest TEXT NOT NULL, request_json TEXT NOT NULL, generation INTEGER NOT NULL, attempt INTEGER NOT NULL,
        state TEXT NOT NULL, waiting_on TEXT, handle_json TEXT NOT NULL, stale INTEGER NOT NULL,
        label TEXT NOT NULL, name TEXT, phase TEXT, members_json TEXT NOT NULL, session_key TEXT,
        cached INTEGER NOT NULL, started_at TEXT, ended_at TEXT,
        result_json TEXT NOT NULL, result_file TEXT, error_json TEXT NOT NULL, links_json TEXT NOT NULL,
        PRIMARY KEY (run_id, key), UNIQUE (run_id, seq)
    )
    """,
    "CREATE INDEX IF NOT EXISTS workflow_nodes_stale_state_idx ON workflow_nodes(run_id, stale, state)",
    "CREATE INDEX IF NOT EXISTS workflow_nodes_lane_idx ON workflow_nodes(run_id, lane, idx)",
    "CREATE INDEX IF NOT EXISTS workflow_nodes_session_idx ON workflow_nodes(run_id, kind, session_key)",
    """
    CREATE TABLE IF NOT EXISTS workflow_usage (
        run_id TEXT NOT NULL REFERENCES workflow_runs(run_id) ON DELETE CASCADE,
        key TEXT NOT NULL, generation INTEGER NOT NULL, turn TEXT NOT NULL, attempt INTEGER NOT NULL,
        usage_json TEXT NOT NULL,
        PRIMARY KEY (run_id, key, generation, turn)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS workflow_usage_owners (
        run_id TEXT NOT NULL, key TEXT NOT NULL, generation INTEGER NOT NULL, turn TEXT NOT NULL,
        owner_run_id TEXT NOT NULL, owner TEXT NOT NULL,
        PRIMARY KEY (run_id, key, generation, turn),
        FOREIGN KEY (run_id, key, generation, turn)
            REFERENCES workflow_usage(run_id, key, generation, turn) ON DELETE CASCADE
    )
    """,
    "CREATE INDEX IF NOT EXISTS workflow_usage_owners_owner_idx ON workflow_usage_owners(owner_run_id, owner)",
    """
    CREATE TABLE IF NOT EXISTS workflow_log (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        run_id TEXT NOT NULL REFERENCES workflow_runs(run_id) ON DELETE CASCADE,
        created_at TEXT NOT NULL, text TEXT NOT NULL
    )
    """,
    "CREATE INDEX IF NOT EXISTS workflow_log_run_idx ON workflow_log(run_id, id)",
    # Saved workflow files snapshotted once per attempt for SDK run(name).
    """
    CREATE TABLE IF NOT EXISTS workflow_sources (
        run_id TEXT NOT NULL REFERENCES workflow_runs(run_id) ON DELETE CASCADE,
        attempt INTEGER NOT NULL,
        name TEXT NOT NULL,
        source BLOB NOT NULL,
        sha256 TEXT NOT NULL,
        PRIMARY KEY (run_id, attempt, name)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS workflow_messages (
        run_id TEXT NOT NULL REFERENCES workflow_runs(run_id) ON DELETE CASCADE,
        seq INTEGER NOT NULL,
        sender_key TEXT NOT NULL,
        sender_generation INTEGER NOT NULL,
        sender_name TEXT NOT NULL,
        recipient_name TEXT NOT NULL,
        recipient_keys_json TEXT,
        text TEXT NOT NULL,
        withdrawn INTEGER NOT NULL,
        was_read INTEGER NOT NULL DEFAULT 0,
        created_at TEXT NOT NULL,
        PRIMARY KEY (run_id, seq)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS workflow_cursors (
        run_id TEXT NOT NULL REFERENCES workflow_runs(run_id) ON DELETE CASCADE,
        reader_key TEXT NOT NULL,
        reader_generation INTEGER NOT NULL,
        seq INTEGER NOT NULL,
        PRIMARY KEY (run_id, reader_key, reader_generation)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS workflow_state (
        run_id TEXT NOT NULL REFERENCES workflow_runs(run_id) ON DELETE CASCADE,
        key TEXT NOT NULL,
        value_json TEXT NOT NULL,
        version INTEGER NOT NULL DEFAULT 1,
        PRIMARY KEY (run_id, key)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS workflow_peer_calls (
        run_id TEXT NOT NULL REFERENCES workflow_runs(run_id) ON DELETE CASCADE,
        op_id TEXT NOT NULL,
        result_json TEXT NOT NULL,
        PRIMARY KEY (run_id, op_id)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS workflow_run_workers (
        run_id TEXT NOT NULL REFERENCES workflow_runs(run_id) ON DELETE CASCADE,
        worker_name TEXT NOT NULL,
        owner_scope TEXT NOT NULL,
        workspace_root TEXT NOT NULL,
        resource_profile TEXT,
        sandbox_json TEXT,
        created_at TEXT NOT NULL,
        PRIMARY KEY (run_id, worker_name)
    )
    """,
)


def _select_run_worker(connection: WorkflowConnection, run_id: str, worker_name: str) -> WorkflowRunWorker | None:
    row = connection.execute(
        "SELECT owner_scope, workspace_root, resource_profile, sandbox_json, created_at "
        "FROM workflow_run_workers WHERE run_id = ? AND worker_name = ?",
        (run_id, worker_name),
    ).fetchone()
    return None if row is None else WorkflowRunWorker(**dict(row))


def _byte_len_sql(column: str, *, postgres: bool = False) -> str:
    """Return a native byte count for a fixed column name."""
    if postgres or sqlite3.sqlite_version_info >= _OCTET_LENGTH_VERSION:
        return f"octet_length({column})"
    return f"length(CAST({column} AS BLOB))"


_NODE_COLUMNS = tuple(
    _column(field.name, _NODE_JSON_FIELDS) for field in fields(WorkflowNode) if field.name != "result_size_bytes"
)


def _light_columns(*, postgres: bool) -> str:
    """Keep just the group's operation and a bounded member list from potentially large inputs/results."""
    light = {
        "request_json": "light_request_json" if postgres else "json_object('op', json_extract(request_json, '$.op'))",
        "result_json": "'null'",
        "members_json": (
            f"CASE WHEN kind = 'group' AND {_byte_len_sql('members_json', postgres=postgres)} <= {_MAX_LIGHT_MEMBERS_BYTES} "
            "THEN members_json ELSE 'null' END"
        ),
    }
    columns = (*_NODE_COLUMNS, "result_size_bytes") if postgres else _NODE_COLUMNS
    return ", ".join(f"{light[column]} AS {column}" if column in light else column for column in columns)


_LIGHT_COLUMNS = _light_columns(postgres=False)
_PG_LIGHT_COLUMNS = _light_columns(postgres=True)


def _octet_length(value: object) -> int | None:
    """Return a stored value's size in bytes, as SQLite 3.43's ``octet_length`` does."""
    if value is None:
        return None
    if isinstance(value, bytes):
        return len(value)
    return len(str(value).encode("utf-8", errors="surrogatepass"))


def redact_json_text(text: str) -> str:
    """If *text* parses as a JSON object or array, redact structured secret fields before re-serializing."""
    stripped = text.strip()
    if stripped and stripped[0] in "{[":
        with suppress(json.JSONDecodeError):
            parsed = json.loads(stripped)
            if isinstance(parsed, dict | list):
                return json.dumps(redact_sensitive_data(parsed), ensure_ascii=False, separators=(",", ":"))
    return text


def _format_node_preview(blob: bytes | str, max_chars: int) -> str | None:
    """Decode, redact, and bound one node's JSON result for room display without crashing on bad UTF-8."""
    raw = blob.decode("utf-8", errors="replace") if isinstance(blob, bytes) else blob
    obj = json.loads(raw)
    if obj is None:
        return None
    if isinstance(obj, str):
        text = redact_json_text(obj)
    elif isinstance(obj, dict) and isinstance(obj.get("output"), str):
        text = redact_json_text(obj["output"])
    elif isinstance(obj, dict | list):
        text = json.dumps(redact_sensitive_data(obj), ensure_ascii=False, separators=(",", ":"))
    else:
        text = json.dumps(obj, ensure_ascii=False, separators=(",", ":"))
    trimmed = text.encode("utf-8", errors="replace").decode("utf-8").strip()
    return redact_sensitive_text(trimmed, max_length=max_chars) if trimmed else None


def _add_log_attempt(connection: sqlite3.Connection) -> None:
    columns = {row[1] for row in connection.execute("PRAGMA table_info(workflow_log)")}
    if "attempt" not in columns:
        connection.execute("ALTER TABLE workflow_log ADD COLUMN attempt INTEGER NOT NULL DEFAULT 0")
        connection.execute(
            "UPDATE workflow_log SET attempt = 1 "
            "WHERE EXISTS (SELECT 1 FROM workflow_runs r WHERE r.run_id = workflow_log.run_id AND r.attempt = 1)",
        )
    connection.execute("CREATE INDEX IF NOT EXISTS workflow_log_run_attempt_idx ON workflow_log(run_id, attempt, id)")


# LEGACY_COMPAT: Workflow schema v3 and earlier before durable turn restrictions.
# Legacy format: No turn_restrictions_json; v3 watch runs may carry a hook_source string.
# Last legacy release: v2026.12.83; unreleased schema v4 writes turn_restrictions_json.
# Handling: Add a nullable column in place; when null, recover legacy denials without granting a scope.
# Coverage: tests/test_workflow_run_store.py::test_migration_preserves_run_turn_restrictions.
def _add_run_turn_restrictions(connection: sqlite3.Connection) -> None:
    columns = {row[1] for row in connection.execute("PRAGMA table_info(workflow_runs)")}
    if "turn_restrictions_json" not in columns:
        connection.execute("ALTER TABLE workflow_runs ADD COLUMN turn_restrictions_json TEXT")


# LEGACY_COMPAT: Workflow schema v4 and earlier before run descriptions and live progress text.
# Legacy format: No description or status_text columns.
# Last legacy release: v2026.12.222; unreleased schema v5 writes both columns.
# Handling: Add nullable columns in place, leaving existing runs without a description or live progress text.
# Coverage: tests/test_workflow_run_store.py::test_v4_migration_adds_run_description_and_status.
def _add_run_description_and_status(connection: sqlite3.Connection) -> None:
    columns = {row[1] for row in connection.execute("PRAGMA table_info(workflow_runs)")}
    if "description" not in columns:
        connection.execute("ALTER TABLE workflow_runs ADD COLUMN description TEXT")
    if "status_text" not in columns:
        connection.execute("ALTER TABLE workflow_runs ADD COLUMN status_text TEXT")


# LEGACY_COMPAT: Workflow schema v5 and earlier stored unversioned shared state.
# Legacy format: workflow_state has no version column; recorded peer results have no version.
# Last legacy release: v2026.12.223; unreleased schema v6 versions shared state.
# Handling: Start existing keys at version 1 without changing values or inventing versions for historical results.
# Coverage: tests/test_workflow_run_store.py::test_migration_adds_state_versions_without_changing_recorded_results.
def _add_state_version(connection: sqlite3.Connection) -> None:
    columns = {row[1] for row in connection.execute("PRAGMA table_info(workflow_state)")}
    if "version" not in columns:
        connection.execute("ALTER TABLE workflow_state ADD COLUMN version INTEGER NOT NULL DEFAULT 1")


def _add_run_budget_stop(connection: sqlite3.Connection) -> None:
    columns = {row[1] for row in connection.execute("PRAGMA table_info(workflow_runs)")}
    if "budget_stop_json" not in columns:
        connection.execute("ALTER TABLE workflow_runs ADD COLUMN budget_stop_json TEXT NOT NULL DEFAULT 'null'")


def _add_run_settlement_revision(connection: sqlite3.Connection) -> None:
    columns = {row[1] for row in connection.execute("PRAGMA table_info(workflow_runs)")}
    if "settlement_revision" not in columns:
        connection.execute("ALTER TABLE workflow_runs ADD COLUMN settlement_revision INTEGER NOT NULL DEFAULT 0")
        connection.execute(
            """
            UPDATE workflow_runs AS r SET settlement_revision = coalesce((
                SELECT sum(CASE WHEN state NOT IN ('queued', 'running', 'waiting')
                                THEN generation ELSE generation - 1 END)
                FROM workflow_nodes WHERE run_id = r.run_id AND members_json = 'null'
            ), 0)
            """,
        )


# LEGACY_COMPAT: Requests written before the independent replay identity.
# Legacy format: No revision fence, protected prefix, or raw SDK request digest in SQLite v8 or PostgreSQL v3.
# Last legacy release: v2026.12.550; the new writer records evidence on SDK admission.
# Handling: Migrate eagerly; leave past digests absent so amendments fail closed without request evidence.
# Coverage: tests/test_workflow_run_store.py::test_v7_migration_backfills_workflow_settlement_revision
# and tests/test_workflow_postgres.py::test_workflow_store_upgrades_and_backfills_settlement_revision.
def _add_amendments(connection: sqlite3.Connection) -> None:
    runs = {row["name"] for row in connection.execute("PRAGMA table_info(workflow_runs)")}
    nodes = {row["name"] for row in connection.execute("PRAGMA table_info(workflow_nodes)")}
    if "revision" not in runs:
        connection.execute("ALTER TABLE workflow_runs ADD COLUMN revision TEXT")
    if "wire_digest" not in nodes:
        connection.execute("ALTER TABLE workflow_nodes ADD COLUMN wire_digest TEXT")
    if "protected" not in nodes:
        connection.execute("ALTER TABLE workflow_nodes ADD COLUMN protected INTEGER NOT NULL DEFAULT 0")
    for statement in AMENDMENT_SCHEMA:
        connection.execute(statement)


def _add_abandoned_generation(connection: sqlite3.Connection) -> None:
    if not any(row["name"] == "abandoned" for row in connection.execute("PRAGMA table_info(workflow_nodes)")):
        connection.execute("ALTER TABLE workflow_nodes ADD COLUMN abandoned INTEGER NOT NULL DEFAULT 0")


def _add_control_feedback(connection: sqlite3.Connection) -> None:
    connection.execute(CONTROL_FEEDBACK_SCHEMA)


# Each entry upgrades the database by one schema version; the stored version is how many have run.
_MIGRATIONS: tuple[Callable[[sqlite3.Connection], None] | None, ...] = (
    _create_schema,
    _add_log_attempt,
    None,  # v3 added hook_source; v4 can read it when already present but no longer creates it.
    _add_run_turn_restrictions,
    _add_run_description_and_status,
    _add_state_version,
    _add_run_budget_stop,
    _add_run_settlement_revision,
    _add_amendments,
    _add_abandoned_generation,
    _add_control_feedback,
)
SCHEMA_VERSION = len(_MIGRATIONS)
