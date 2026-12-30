"""Background tool-job snapshots, indexed metadata, and single-runtime ownership in the event journal."""

from __future__ import annotations

import json
from collections.abc import Mapping
from contextlib import suppress
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any, Literal

from mindroom.tool_system.worker_routing import parse_tool_execution_identity_payload

from . import approval_calls, approval_decisions
from .schema import SQLITE_DIALECT, TOOL_JOB_COLD, TOOL_JOB_HOT, TOOL_JOB_METADATA_COLUMNS
from .turn_rows import fetch_in

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence

    from mindroom.tool_system.worker_routing import ToolExecutionIdentity

    from .backend import Row, Transaction
    from .upgrades import SchemaInspector

__all__ = [
    "SOURCE_TURN_FIELDS",
    "SOURCE_TURN_KEY",
    "TERMINAL_STATUSES",
    "ListableToolJob",
    "SavedToolJob",
    "ToolJobExistsError",
    "ToolJobOutcomeStatus",
    "ToolJobSnapshot",
    "ToolJobSnapshotUpdate",
    "accept",
    "delete",
    "is_workflow_node_payload",
    "job_delegation_id_from_payload",
    "load_all",
    "load_by_delegation_ids",
    "load_by_id",
    "load_by_prefix",
    "load_cold_ids",
    "load_ended_rooms",
    "load_expirable",
    "load_listable",
    "load_payload",
    "load_startup",
    "parse_tool_job_snapshot",
    "require_ownership",
    "save_many",
    "take_ownership",
    "tool_job_updated_at_us",
    "upgrade_tool_jobs_metadata",
    "validate_source_turn",
]

_EPOCH = datetime(1970, 1, 1, tzinfo=UTC)
# Statuses after which execution has ended for good, with an outcome a reply can retrieve.
TERMINAL_STATUSES = frozenset({"completed", "failed", "cancelled", "denied", "interrupted"})
type ToolJobOutcomeStatus = Literal["completed", "failed", "cancelled", "denied", "interrupted"]
# A running job that waits for a human decision is `awaiting_approval`.
type _BackgroundStatus = Literal["running", "awaiting_approval", "cancel_requested"] | ToolJobOutcomeStatus
SOURCE_TURN_KEY = "source_turn"
_SOURCE_TURN_TEXT = ("automation_origin", "hook_source", "correlation_id", "turn_id")
SOURCE_TURN_FIELDS = (*_SOURCE_TURN_TEXT, "message_received_depth")
_BACKFILL_BATCH_SIZE = 1000
_LOAD_ALL_SQL = "SELECT job_id, job_json FROM tool_jobs"
_BACKFILL_FIRST_PAGE_SQL = "SELECT job_id, job_json FROM tool_jobs WHERE {predicate} ORDER BY {key} LIMIT ?"
_BACKFILL_NEXT_PAGE_SQL = (
    "SELECT job_id, job_json FROM tool_jobs WHERE {predicate} AND {key} > ? ORDER BY {key} LIMIT ?"
)
_OBSOLETE_INDEXES = (
    "tool_jobs_list",
    "tool_jobs_startup",
    "tool_jobs_ended_rooms",
    "tool_jobs_expiry",
    "tool_jobs_prefix",
)

# LEGACY_COMPAT: tool_jobs rows stored before session-indexed list metadata.
# Legacy format: three snapshot columns alone, or six additional metadata columns plus a room-wide list index.
# Rollback recreates that index and leaves session_id NULL on new rows even when the column already exists.
# Last legacy release: v2026.11.671 for the three-column schema; the six metadata columns shipped in v2026.11.689
# and are replaced by the session-indexed schema (#4591). Recovery is schema-based.
# Handling: add missing columns, backfill NULL session metadata in bounded batches, and drop the old index.
# Unindexable session IDs stay NULL without sending already consumed jobs through recovery.
# Coverage: tests/test_event_journal_tool_jobs.py::test_legacy_tool_jobs_table_upgrades_and_backfills_metadata,
# tests/test_event_journal_tool_jobs.py::test_tool_jobs_reupgrade_backfills_rows_written_after_rollback,
# tests/test_event_journal_tool_jobs.py::test_recover_ignores_cold_legacy_job_with_unindexable_session.
_METADATA_COLUMN_NAMES = tuple(name for name, _ddl in TOOL_JOB_METADATA_COLUMNS)
_METADATA_COLUMNS = frozenset(_METADATA_COLUMN_NAMES)
_METADATA_SET_SQL = ", ".join(f"{name} = ?" for name in _METADATA_COLUMN_NAMES)
_ACCEPT_COLUMNS_SQL = ", ".join(("job_id", "job_json", *_METADATA_COLUMN_NAMES))
_ACCEPT_PLACEHOLDERS_SQL = ", ".join("?" for _ in range(2 + len(_METADATA_COLUMN_NAMES)))


class ToolJobExistsError(ValueError):
    """A job with this ID was already accepted."""


class _ToolJobOwnershipLostError(RuntimeError):
    """A newer runtime took over the tool jobs, so this one may no longer change them."""


@dataclass(frozen=True, slots=True)
class SavedToolJob:
    """One job's saved JSON snapshot."""

    job_id: str
    job_json: str


@dataclass(frozen=True, slots=True)
class ListableToolJob(SavedToolJob):
    """A cold snapshot with its indexed timestamp for advancing the list cursor."""

    updated_at_us: int


@dataclass(frozen=True)
class ToolJobSnapshot:
    """Persistent fields of a job, shared by journal validation and the execution runtime."""

    job_id: str
    owner: ToolExecutionIdentity
    tool_name: str
    depth: int
    kind: str = "tool"
    toolkit_name: str | None = None
    # The admitted turn whose run started this job, and that turn's ingress source kind; None outside a turn.
    source_event_id: str | None = None
    source_kind: str | None = None
    silent: bool = False
    adapter: dict[str, Any] = field(default_factory=dict)
    created_at: str = field(default_factory=lambda: datetime.now(UTC).isoformat())
    updated_at: str = field(default_factory=lambda: datetime.now(UTC).isoformat())
    status: _BackgroundStatus = "running"
    # At most _JOB_SUMMARY_MAX_CHARS of the outcome text; an adapter's payload keeps its full result.
    result: str | None = None
    summary_truncated: bool = False
    # Whether the outcome saved a payload; an outcome the runtime authored has only its summary.
    has_result_payload: bool = False
    # Whether a parent run saved the outcome as its tool result.
    consumed: bool = False
    # Whether the call that started it saved the outcome as its own result, so it never became a job to list.
    returned_inline: bool = False
    # The reply whose call started it, whose Stop refuses the job every later approval, and the Stop that reply had
    # recorded by then (its receipt order), so a later one is told apart; None outside a reply.
    reply_id: str | None = None
    reply_stop_order: int | None = None
    # The latest progress its running tool reported, as of this snapshot; live state that is never saved.
    progress: str | None = None
    # Workflow settlement cursor; persisted so recovery continues from the last issued revision.
    progress_revision: int | None = None


def parse_tool_job_snapshot[T: ToolJobSnapshot](
    saved: SavedToolJob,
    snapshot_type: type[T],
    *,
    raw: dict[str, Any] | None = None,
) -> T:
    """Validate the snapshot before relying on it for recovery or cold storage."""
    msg = f"Invalid tool job snapshot {saved.job_id!r}."
    try:
        payload = json.loads(saved.job_json) if raw is None else raw.copy()
        payload["owner"] = parse_tool_execution_identity_payload(payload["owner"])
        job = snapshot_type(**payload)
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(msg) from error
    sources = (job.source_event_id, job.source_kind)
    if (
        job.job_id != saved.job_id
        or "adapter" not in payload
        or not isinstance(job.adapter, dict)
        or not all(isinstance(value, str | None) for value in sources)
        or not isinstance(payload.get("silent", False), bool)
        or (job.progress_revision is not None and (type(job.progress_revision) is not int or job.progress_revision < 0))
    ):
        raise ValueError(msg)
    if SOURCE_TURN_KEY in job.adapter:
        try:
            validate_source_turn(job.adapter[SOURCE_TURN_KEY])
        except ValueError as error:
            raise ValueError(msg) from error
    return job


def validate_source_turn(payload: object, *, allow_missing: bool = False) -> dict[str, Any]:
    """Validate a saved or legacy source-turn provenance payload."""
    if not isinstance(payload, Mapping):
        msg = "Saved source turn must be an object"
        raise ValueError(msg)  # noqa: TRY004 - malformed saved fields share one error contract.
    if not allow_missing:
        missing = [name for name in SOURCE_TURN_FIELDS if name not in payload]
        if missing:
            msg = f"Saved source turn is missing {', '.join(missing)}"
            raise ValueError(msg)

    fields: dict[str, Any] = {}
    for name in _SOURCE_TURN_TEXT:
        value = payload.get(name) if allow_missing else payload[name]
        if not isinstance(value, str | None):
            msg = f"Saved source turn {name} must be a string or null"
            raise ValueError(msg)  # noqa: TRY004 - malformed saved fields share one error contract.
        fields[name] = value

    depth = payload.get("message_received_depth", 0) if allow_missing else payload["message_received_depth"]
    if isinstance(depth, bool) or not isinstance(depth, int) or depth < 0:
        msg = "Saved source turn message_received_depth must be a non-negative integer"
        raise ValueError(msg)
    fields["message_received_depth"] = depth
    return fields


@dataclass(frozen=True, slots=True)
class ToolJobSnapshotUpdate:
    """One accepted job's snapshot and optional payload update to write in a transaction."""

    job_id: str
    job_json: str
    result_payload_json: str | None
    approval_end_reason: str | None


def _delegation_child(kind: object, adapter: object) -> dict[object, object] | None:
    child = adapter.get("child") if kind == "delegation" and isinstance(adapter, dict) else None
    return child if isinstance(child, dict) else None


def is_workflow_node_payload(kind: object, adapter: object) -> bool:
    """Return whether a tool-job payload represents one call of a workflow run."""
    child = _delegation_child(kind, adapter)
    return child is not None and bool(child.get("workflow_run_id"))


def job_delegation_id_from_payload(kind: object, adapter: object) -> str | None:
    """Return the delegation ID stored in a delegation job payload, or ``None``."""
    child = _delegation_child(kind, adapter)
    raw = None if child is None else child.get("delegation_id")
    return raw if isinstance(raw, str) else None


def _datetime_to_epoch_us(dt: datetime) -> int:
    """Convert a datetime to exact UTC epoch microseconds without float rounding or 64-bit overflow."""
    delta = (dt.replace(tzinfo=UTC) if dt.tzinfo is None else dt) - _EPOCH
    return (delta.days * 86_400 + delta.seconds) * 1_000_000 + delta.microseconds


def tool_job_updated_at_us(value: object) -> int:
    """Order job timestamps by their UTC instant, using the epoch for unreadable timestamps."""
    if not isinstance(value, str):
        return 0
    try:
        return _datetime_to_epoch_us(datetime.fromisoformat(value))
    except ValueError:
        return 0


def _safe_text(value: object) -> tuple[str | None, bool]:
    if not isinstance(value, str):
        return None, True
    if "\x00" in value:
        return None, False
    try:
        value.encode("utf-8")
    except UnicodeEncodeError:
        return None, False
    return value, True


def _extract_metadata(job_id: str, job_json: str) -> tuple[object, ...]:
    """Return the indexed metadata column values from *job_json*, tolerating legacy or corrupt payloads."""
    try:
        raw = json.loads(job_json)
    except ValueError:
        raw = None
    if not isinstance(raw, dict):
        # Keep corrupt rows hot so startup validation still sees them.
        return (False, False, 0, None, None, None, None, False)
    kind = raw.get("kind") if isinstance(raw.get("kind"), str) else "tool"
    adapter, owner = raw.get("adapter"), raw.get("owner")
    raw_recipient = raw_room_id = raw_session_id = None
    if isinstance(owner, dict):
        transport, agent = owner.get("transport_agent_name"), owner.get("agent_name")
        raw_recipient = (
            transport
            if isinstance(transport, str) and transport
            else (agent if isinstance(agent, str) and agent else None)
        )
        raw_room_id = owner.get("room_id")
        raw_session_id = owner.get("session_id")
    recipient, ok_recipient = _safe_text(raw_recipient)
    room_id, ok_room = _safe_text(raw_room_id)
    session_id, ok_session = _safe_text(raw_session_id)
    delegation_id, ok_deleg = _safe_text(job_delegation_id_from_payload(kind, adapter))
    status = raw.get("status")
    cold = (
        isinstance(raw.get("job_id"), str)
        and isinstance(owner, dict)
        and ok_recipient
        and ok_room
        and ok_deleg
        and isinstance(status, str)
        and status in TERMINAL_STATUSES
        and raw.get("consumed") is True
        and kind != "workflow"
    )
    node = is_workflow_node_payload(kind, adapter)
    cold_node = False
    if cold and node and ok_session:
        child = _delegation_child(kind, adapter)
        assert child is not None
        workflow_run_id, _ = _safe_text(child["workflow_run_id"])
        if workflow_run_id is not None:
            # Do not hide a node that startup's snapshot validation would reject.
            with suppress(ValueError):
                parse_tool_job_snapshot(SavedToolJob(job_id, job_json), ToolJobSnapshot, raw=raw)
                cold_node = True
    return (
        cold and not node,
        raw.get("returned_inline") is True,
        tool_job_updated_at_us(raw.get("updated_at")),
        recipient,
        room_id,
        delegation_id,
        session_id,
        cold_node,
    )


def _saved_jobs(rows: Sequence[Row]) -> tuple[SavedToolJob, ...]:
    return tuple(SavedToolJob(str(row["job_id"]), str(row["job_json"])) for row in rows)


def _backfill_rows(transaction: Transaction, predicate: str, key: str) -> Iterator[tuple[str, str]]:
    """Read old snapshots using bounded pages so large histories do not buffer all of their JSON."""
    rows = transaction.fetchall(_BACKFILL_FIRST_PAGE_SQL.format(predicate=predicate, key=key), (_BACKFILL_BATCH_SIZE,))
    next_page = _BACKFILL_NEXT_PAGE_SQL.format(predicate=predicate, key=key)
    while rows:
        for row in rows:
            yield str(row["job_id"]), str(row["job_json"])
        rows = transaction.fetchall(next_page, (str(rows[-1]["job_id"]), _BACKFILL_BATCH_SIZE))


def _backfill_cold_nodes(transaction: Transaction) -> None:
    for job_id, job_json in _backfill_rows(transaction, TOOL_JOB_HOT, "job_id/*bytes*/"):
        if _extract_metadata(job_id, job_json)[-1]:
            transaction.execute("UPDATE tool_jobs SET cold_node = TRUE WHERE job_id = ?", (job_id,))


# LEGACY_COMPAT: consumed terminal workflow nodes indexed as hot.
# Legacy format: the startup index includes every workflow node, even consumed and terminal.
# Last legacy release: v2026.12.792 (pinned base); the cold_node projection is unreleased.
# Handling: visit only old hot rows and keep cold_node separate so rollback sees nodes as hot.
# The old startup index is recreated on rollback and triggers a resweep for any newly saved nodes.
# Coverage: tests/test_event_journal_tool_jobs.py::test_tool_jobs_upgrades_session_indexed_hot_nodes_once.
def upgrade_tool_jobs_metadata(transaction: Transaction, inspector: SchemaInspector) -> None:
    """Add indexed metadata to an existing tool_jobs table and backfill the affected subsets."""
    columns = inspector.columns("tool_jobs")
    if not columns:
        return
    index_query = (
        "SELECT name FROM sqlite_schema WHERE type = 'index' AND tbl_name = 'tool_jobs' AND name"
        if inspector.dialect is SQLITE_DIALECT
        else "SELECT indexname FROM pg_indexes WHERE schemaname = current_schema() AND tablename = 'tool_jobs' "
        "AND indexname"
    )
    placeholders = ", ".join("?" for _ in _OBSOLETE_INDEXES)
    indexes = transaction.fetchset(f"{index_query} IN ({placeholders})", _OBSOLETE_INDEXES)
    if columns >= _METADATA_COLUMNS and not indexes:
        return
    for name, ddl in TOOL_JOB_METADATA_COLUMNS:
        if name not in columns:
            transaction.execute(f"ALTER TABLE tool_jobs ADD COLUMN {name} {ddl}")
    if "session_id" not in columns or ("tool_jobs_list",) in indexes:
        for job_id, job_json in _backfill_rows(transaction, "session_id IS NULL", "job_id"):
            transaction.execute(
                f"UPDATE tool_jobs SET {_METADATA_SET_SQL} WHERE job_id = ?",  # noqa: S608 - fixed columns
                (*_extract_metadata(job_id, job_json), job_id),
            )
    if "session_id" in columns and ("cold_node" not in columns or ("tool_jobs_startup",) in indexes):
        _backfill_cold_nodes(transaction)
    # An unqualified PostgreSQL name can otherwise resolve to an index in a fallback schema.
    for name in _OBSOLETE_INDEXES:
        if (name,) in indexes:
            transaction.execute(f"DROP INDEX {name}")


def take_ownership(transaction: Transaction, runtime_generation: str) -> None:
    """Make one runtime generation the only writer of every tool job."""
    transaction.execute(
        """
        INSERT INTO tool_job_owner (singleton, runtime_generation)
        VALUES (?, ?)
        ON CONFLICT (singleton) DO UPDATE SET runtime_generation = excluded.runtime_generation
        """,
        (True, runtime_generation),
    )


def require_ownership(transaction: Transaction, runtime_generation: str) -> None:
    """Refuse unless this generation owns the jobs, holding the owner row until the transaction ends.

    The no-op update locks that row, so on PostgreSQL a takeover from another process cannot commit between this
    check and the write that follows it; SQLite's single writer already orders them.
    """
    row = transaction.fetchone(
        """
        UPDATE tool_job_owner SET runtime_generation = runtime_generation
        WHERE singleton = ? AND runtime_generation = ?
        RETURNING runtime_generation
        """,
        (True, runtime_generation),
    )
    if row is None:
        msg = "Another tool job runtime took over this journal."
        raise _ToolJobOwnershipLostError(msg)


def accept(transaction: Transaction, runtime_generation: str, job_id: str, job_json: str) -> None:
    """Save a newly accepted job, refusing an ID that is still saved."""
    require_ownership(transaction, runtime_generation)
    sql = f"INSERT INTO tool_jobs ({_ACCEPT_COLUMNS_SQL}) VALUES ({_ACCEPT_PLACEHOLDERS_SQL}) ON CONFLICT (job_id) DO NOTHING RETURNING job_id"  # noqa: S608 - fixed columns
    if transaction.fetchone(sql, (job_id, job_json, *_extract_metadata(job_id, job_json))) is None:
        msg = "Tool job already exists."
        raise ToolJobExistsError(msg)


def save_many(
    transaction: Transaction,
    runtime_generation: str,
    updates: Sequence[ToolJobSnapshotUpdate],
) -> None:
    """Replace accepted jobs' snapshots in one owned transaction, denying pending cards for any that end."""
    if not updates:
        return
    require_ownership(transaction, runtime_generation)
    sql = (
        f"UPDATE tool_jobs SET job_json = ?, result_payload_json = COALESCE(?, result_payload_json), "  # noqa: S608 - fixed columns
        f"{_METADATA_SET_SQL} WHERE job_id = ?"
    )
    for update in updates:
        transaction.execute(
            sql,
            (
                update.job_json,
                update.result_payload_json,
                *_extract_metadata(update.job_id, update.job_json),
                update.job_id,
            ),
        )
        if update.approval_end_reason is not None:
            approval_decisions.deny_pending(
                transaction,
                owner_id=approval_calls.tool_job_run_id(update.job_id),
                reason=update.approval_end_reason,
            )


def delete(transaction: Transaction, runtime_generation: str, job_id: str) -> None:
    """Forget one job together with its payload."""
    require_ownership(transaction, runtime_generation)
    transaction.execute("DELETE FROM tool_jobs WHERE job_id = ?", (job_id,))


def load_all(transaction: Transaction) -> tuple[SavedToolJob, ...]:
    """Return every saved job in ID order."""
    # Scan sequentially and sort in Python instead of forcing secondary-index random seeks on large tables.
    jobs = list(_saved_jobs(transaction.fetchall(_LOAD_ALL_SQL)))
    jobs.sort(key=lambda job: job.job_id)
    return tuple(jobs)


def load_startup(transaction: Transaction) -> tuple[SavedToolJob, ...]:
    """Return jobs that need startup recovery in ID order."""
    return _saved_jobs(
        transaction.fetchall(
            f"SELECT job_id, job_json FROM tool_jobs WHERE {TOOL_JOB_HOT} ORDER BY job_id/*bytes*/",  # noqa: S608 - fixed predicate
        ),
    )


def load_cold_ids(transaction: Transaction, *, length: int) -> set[str]:
    """Return cold job IDs of the requested length without reading their snapshots."""
    rows = transaction.fetchall(
        f"SELECT job_id FROM tool_jobs WHERE {TOOL_JOB_COLD} AND length(job_id) = ?",  # noqa: S608 - fixed predicate
        (length,),
    )
    return {str(row["job_id"]) for row in rows}


def load_ended_rooms(transaction: Transaction) -> frozenset[tuple[str, str]]:
    """Return distinct (recipient, room_id) pairs retaining at least one cold terminal job."""
    rows = transaction.fetchall(
        "SELECT DISTINCT recipient, room_id FROM tool_jobs "  # noqa: S608 - fixed predicate
        f"WHERE {TOOL_JOB_COLD} AND recipient IS NOT NULL AND room_id IS NOT NULL",
    )
    return frozenset((str(row["recipient"]), str(row["room_id"])) for row in rows)


def load_by_id(transaction: Transaction, job_id: str, *, cold_only: bool = False) -> SavedToolJob | None:
    """Return one saved job by its exact primary key, or None."""
    sql = (
        f"SELECT job_id, job_json FROM tool_jobs WHERE job_id = ? AND {TOOL_JOB_COLD}"  # noqa: S608 - fixed predicate
        if cold_only
        else "SELECT job_id, job_json FROM tool_jobs WHERE job_id = ?"
    )
    row = transaction.fetchone(sql, (job_id,))
    return None if row is None else SavedToolJob(str(row["job_id"]), str(row["job_json"]))


def _prefix_upper_bound(prefix: str) -> str | None:
    trimmed = prefix.rstrip("\U0010ffff")
    if not trimmed:
        return None
    last = ord(trimmed[-1])
    return trimmed[:-1] + chr(0xE000 if last == 0xD7FF else last + 1)


def load_by_prefix(transaction: Transaction, prefix: str) -> tuple[SavedToolJob, ...]:
    """Return cold non-inline saved jobs whose ID starts with *prefix*, in byte order."""
    if not prefix:
        return ()
    upper = _prefix_upper_bound(prefix)
    upper_clause, params = (" AND job_id/*bytes*/ < ?", (prefix, upper)) if upper is not None else ("", (prefix,))
    sql = (
        "SELECT job_id, job_json FROM tool_jobs "  # noqa: S608 - fixed upper bound clause
        f"WHERE {TOOL_JOB_COLD} AND NOT returned_inline AND job_id/*bytes*/ >= ?{upper_clause} ORDER BY job_id/*bytes*/"
    )
    return _saved_jobs(transaction.fetchall(sql, params))


def load_listable(
    transaction: Transaction,
    *,
    recipient: str,
    room_id: str | None,
    session_id: str,
    limit: int | None = None,
    after_updated_at_us: int | None = None,
    after_job_id: str | None = None,
) -> tuple[ListableToolJob, ...]:
    """Return cold non-inline jobs for one session, newest first, optionally after a page cursor."""
    if (after_updated_at_us is None) != (after_job_id is None):
        msg = "A list cursor requires both updated_at_us and job_id."
        raise ValueError(msg)
    if limit is not None and limit <= 0:
        msg = "A list limit must be positive."
        raise ValueError(msg)
    params: tuple[str | int, ...] = (recipient, session_id)
    room_clause = " AND room_id IS NULL" if room_id is None else " AND room_id = ?"
    if room_id is not None:
        params += (room_id,)
    cursor_clause = ""
    if after_updated_at_us is not None and after_job_id is not None:
        # The redundant upper bound lets the index seek past newer timestamps instead of scanning them again.
        cursor_clause = " AND updated_at_us <= ? AND (updated_at_us < ? OR (updated_at_us = ? AND job_id/*bytes*/ > ?))"
        params += (after_updated_at_us, after_updated_at_us, after_updated_at_us, after_job_id)
    limit_clause = " LIMIT ?" if limit is not None else ""
    if limit is not None:
        params += (limit,)
    sql = (
        "SELECT job_id, job_json, updated_at_us FROM tool_jobs "  # noqa: S608 - fixed filter and limit clauses
        f"WHERE cold AND NOT returned_inline AND recipient = ? AND session_id = ?{room_clause}{cursor_clause} "
        f"ORDER BY updated_at_us DESC, job_id/*bytes*/{limit_clause}"
    )
    return tuple(
        ListableToolJob(str(row["job_id"]), str(row["job_json"]), int(row["updated_at_us"]))
        for row in transaction.fetchall(sql, params)
    )


def load_expirable(
    transaction: Transaction,
    *,
    inline_before: datetime,
    ended_before: datetime,
) -> tuple[SavedToolJob, ...]:
    """Return cold terminal saved jobs older than the inline or non-inline retention cutoff."""
    sql = (
        "SELECT job_id, job_json FROM tool_jobs "  # noqa: S608 - fixed predicate
        f"WHERE {TOOL_JOB_COLD} AND returned_inline = ? AND updated_at_us < ? ORDER BY updated_at_us, job_id/*bytes*/"
    )
    return _saved_jobs(
        [
            *transaction.fetchall(sql, (True, _datetime_to_epoch_us(inline_before))),
            *transaction.fetchall(sql, (False, _datetime_to_epoch_us(ended_before))),
        ],
    )


def load_by_delegation_ids(transaction: Transaction, delegation_ids: Sequence[str]) -> tuple[SavedToolJob, ...]:
    """Return saved delegation jobs matching any ID in *delegation_ids*."""
    sql = "SELECT job_id, job_json FROM tool_jobs WHERE delegation_id IS NOT NULL AND delegation_id IN ({in})"
    return _saved_jobs(fetch_in(transaction, sql, (), delegation_ids))


def load_payload(transaction: Transaction, job_id: str) -> str | None:
    """Return one job's outcome payload, or ``None`` when it has none or no longer exists."""
    row = transaction.fetchone("SELECT result_payload_json FROM tool_jobs WHERE job_id = ?", (job_id,))
    return None if row is None or row["result_payload_json"] is None else str(row["result_payload_json"])
