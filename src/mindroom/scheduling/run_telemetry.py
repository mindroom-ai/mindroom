"""Best-effort local telemetry for Matrix schedules, independent of their task state and run receipts."""

from __future__ import annotations

import asyncio
import sqlite3
from contextlib import closing, contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from functools import partial
from typing import TYPE_CHECKING, Literal
from weakref import WeakValueDictionary

from mindroom.background_tasks import run_blocking_until_complete
from mindroom.durable_write import create_directory_durable
from mindroom.logging_config import get_logger
from mindroom.redaction import redact_sensitive_text

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

    from mindroom.constants import RuntimePaths

logger = get_logger(__name__)

type ScheduleRunOutcome = Literal["delivered", "running", "cancelled", "no_report", "suppressed", "reported", "failed"]
type ScheduleReplyOutcome = Literal["reported", "no_report", "failed"]
_PRECEDENCE = {
    "delivered": 1,
    "running": 2,
    "cancelled": 3,
    "no_report": 4,
    "suppressed": 5,
    "reported": 6,
    "failed": 7,
}
_UNFINISHED = {"delivered", "running"}
_RECENT_EVENT_LIMIT = 32
MODEL_RUN_FAILED = "Model run failed"
_NEXT_RUN_LOCKS: WeakValueDictionary[tuple[Path, str, str], asyncio.Lock] = WeakValueDictionary()

_SCHEMA = """
CREATE TABLE IF NOT EXISTS schedule_run_telemetry (
    room_id TEXT NOT NULL,
    task_id TEXT NOT NULL,
    run_count INTEGER NOT NULL DEFAULT 0,
    last_source_event_id TEXT,
    last_fired_at TEXT,
    last_completed_at TEXT,
    last_outcome TEXT,
    last_error TEXT,
    next_run_at TEXT,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (room_id, task_id)
)
"""
_EVENT_SCHEMA = """
CREATE TABLE IF NOT EXISTS schedule_run_events (
    room_id TEXT NOT NULL,
    task_id TEXT NOT NULL,
    source_event_id TEXT NOT NULL,
    seen_seq INTEGER NOT NULL,
    PRIMARY KEY (room_id, task_id, source_event_id)
)
"""


@dataclass(frozen=True, slots=True)
class ScheduleRunTelemetry:
    """The latest local observation of one schedule and its total observed runs."""

    room_id: str
    task_id: str
    run_count: int
    last_fired_at: datetime | None
    last_completed_at: datetime | None
    last_outcome: ScheduleRunOutcome | None
    last_error: str | None
    next_run_at: datetime | None
    updated_at: datetime


@dataclass(frozen=True, slots=True)
class ScheduledReplyEnded:
    """A journal-owned reply ending with no live turn left to record it."""

    room_id: str
    task_id: str
    source_event_id: str
    outcome: Literal["cancelled", "reported", "failed"]
    error: str | None = None

    async def record(self, runtime_paths: RuntimePaths) -> None:
        """Project the committed ending onto an already tracked run, never counting a new fire."""
        await run_blocking_until_complete(
            partial(
                record_schedule_outcome,
                runtime_paths,
                self.room_id,
                self.task_id,
                source_event_id=self.source_event_id,
                outcome=self.outcome,
                error=self.error,
                only_if_latest=True,
            ),
        )


def _path(runtime_paths: RuntimePaths) -> Path:
    return runtime_paths.storage_root / "tracking" / "schedule_telemetry.db"


@contextmanager
def _database(path: Path, *, write: bool = False) -> Iterator[sqlite3.Connection]:
    if write:
        create_directory_durable(path.parent, mode=0o700)
    # sqlite3 installs a busy timeout from `timeout`. Bound contention and leave readers read-only.
    uri = f"{path.absolute().as_uri()}?mode={'rwc' if write else 'ro'}"
    with closing(sqlite3.connect(uri, uri=True, timeout=0.1)) as db, db:
        db.row_factory = sqlite3.Row
        if write:
            db.execute("PRAGMA journal_mode=WAL")
            db.execute(_SCHEMA)
            db.execute(_EVENT_SCHEMA)
        yield db


def _read(runtime_paths: RuntimePaths, room_id: str, task_id: str | None = None) -> dict[str, ScheduleRunTelemetry]:
    path = _path(runtime_paths)
    try:
        if not path.exists():
            return {}
        query = """SELECT room_id, task_id, run_count, last_fired_at, last_completed_at,
            last_outcome, last_error, next_run_at, updated_at FROM schedule_run_telemetry WHERE room_id = ?"""
        with _database(path) as db:
            rows = (
                db.execute(query, (room_id,))
                if task_id is None
                else db.execute(
                    query + " AND task_id = ?",
                    (room_id, task_id),
                )
            )
            result = {}
            for row in rows:
                values = dict(row)
                for key in ("last_fired_at", "last_completed_at", "next_run_at", "updated_at"):
                    if values[key] is not None:
                        values[key] = datetime.fromisoformat(values[key])
                result[row["task_id"]] = ScheduleRunTelemetry(**values)
            return result
    except (OSError, sqlite3.Error, TypeError, ValueError):
        logger.warning("schedule_telemetry_read_failed", room_id=room_id, exc_info=True)
        return {}


def get_room_schedule_telemetry(runtime_paths: RuntimePaths, room_id: str) -> dict[str, ScheduleRunTelemetry]:
    """Read local observations for a room without creating a database."""
    return _read(runtime_paths, room_id)


def get_schedule_telemetry(runtime_paths: RuntimePaths, room_id: str, task_id: str) -> ScheduleRunTelemetry | None:
    """Read one task's local observation, if any."""
    return _read(runtime_paths, room_id, task_id).get(task_id)


def set_schedule_next_run(
    runtime_paths: RuntimePaths,
    room_id: str,
    task_id: str,
    next_run_at: datetime | None,
) -> bool:
    """Publish the planned occurrence; return whether the ETA was set or already current."""
    path = _path(runtime_paths)
    try:
        if next_run_at is None and not path.exists():
            return True
        with _database(path, write=True) as db:
            if next_run_at is None:
                db.execute(
                    """UPDATE schedule_run_telemetry SET next_run_at = NULL, updated_at = ?
                    WHERE room_id = ? AND task_id = ? AND next_run_at IS NOT NULL""",
                    (_iso(datetime.now(UTC)), room_id, task_id),
                )
            else:
                db.execute(
                    """
                INSERT INTO schedule_run_telemetry (room_id, task_id, next_run_at, updated_at) VALUES (?, ?, ?, ?)
                ON CONFLICT (room_id, task_id) DO UPDATE SET
                    next_run_at = excluded.next_run_at, updated_at = excluded.updated_at
                WHERE next_run_at IS NOT excluded.next_run_at
                """,
                    (room_id, task_id, _iso(next_run_at), _iso(datetime.now(UTC))),
                )
    except (OSError, sqlite3.Error):
        logger.warning("schedule_telemetry_write_failed", room_id=room_id, task_id=task_id, exc_info=True)
        return False
    else:
        return True


async def publish_schedule_next_run(
    runtime_paths: RuntimePaths,
    room_id: str,
    task_id: str,
    next_run_at: datetime | None,
) -> bool:
    """Write an ETA off-loop, draining a cancelled write before a follow-up clear can commit."""
    key = (runtime_paths.storage_root, room_id, task_id)
    lock = _NEXT_RUN_LOCKS.get(key)
    if lock is None:
        lock = asyncio.Lock()
        _NEXT_RUN_LOCKS[key] = lock
    async with lock:
        return await run_blocking_until_complete(set_schedule_next_run, runtime_paths, room_id, task_id, next_run_at)


def _iso(value: datetime | None) -> str | None:
    return value.astimezone(UTC).isoformat() if value is not None else None


def _safe_error(error: str | None) -> str | None:
    if error is None:
        return None
    printable = "".join(char if char.isprintable() else " " for char in redact_sensitive_text(error))
    return " ".join(printable.split())[:240].rstrip() or None


def _remember_event(db: sqlite3.Connection, room_id: str, task_id: str, event_id: str, count: int) -> bool:
    return bool(
        db.execute(
            "INSERT OR IGNORE INTO schedule_run_events (room_id, task_id, source_event_id, seen_seq) VALUES (?, ?, ?, ?)",
            (room_id, task_id, event_id, count),
        ).rowcount,
    )


def record_schedule_outcome(
    runtime_paths: RuntimePaths,
    room_id: str,
    task_id: str,
    *,
    outcome: ScheduleRunOutcome,
    source_event_id: str | None = None,
    completed_at: datetime | None = None,
    fired_at: datetime | None = None,
    error: str | None = None,
    only_if_latest: bool = False,
) -> None:
    """Merge an observation atomically, counting each new trigger or eventless occurrence once."""
    now = datetime.now(UTC)
    fired = _iso(fired_at or completed_at or now)
    completed = None if outcome in _UNFINISHED else _iso(completed_at or now)
    safe_error = _safe_error(error) if outcome == "failed" else None
    try:
        path = _path(runtime_paths)
        if only_if_latest and not path.exists():
            return
        with _database(path, write=True) as db:
            db.execute("BEGIN IMMEDIATE")
            last = db.execute(
                """SELECT run_count, last_source_event_id, last_fired_at, last_completed_at, last_outcome, last_error
                FROM schedule_run_telemetry WHERE room_id = ? AND task_id = ?""",
                (room_id, task_id),
            ).fetchone()
            count = last["run_count"] if last is not None else 0
            previous_event = last["last_source_event_id"] if last is not None else None
            same_run = source_event_id is not None and source_event_id == previous_event
            if only_if_latest and not same_run:
                return
            if source_event_id is not None and not same_run:
                if not _remember_event(db, room_id, task_id, source_event_id, count + 1):
                    return  # A responder for an earlier run must not replace the latest one.
                db.execute(
                    """DELETE FROM schedule_run_events WHERE room_id = ? AND task_id = ? AND source_event_id IN (
                        SELECT source_event_id FROM schedule_run_events WHERE room_id = ? AND task_id = ?
                        ORDER BY seen_seq DESC LIMIT -1 OFFSET ?
                    )""",
                    (room_id, task_id, room_id, task_id, _RECENT_EVENT_LIMIT),
                )
            if same_run and last is not None:
                fired = last["last_fired_at"] or fired
                if _PRECEDENCE[outcome] < _PRECEDENCE.get(last["last_outcome"], 0):
                    outcome, completed, safe_error = last["last_outcome"], last["last_completed_at"], last["last_error"]
                if (fired, outcome, completed, safe_error) == (
                    last["last_fired_at"],
                    last["last_outcome"],
                    last["last_completed_at"],
                    last["last_error"],
                ):
                    return
            db.execute(
                """
                INSERT INTO schedule_run_telemetry (
                    room_id, task_id, run_count, last_source_event_id, last_fired_at,
                    last_completed_at, last_outcome, last_error, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT (room_id, task_id) DO UPDATE SET
                    run_count = excluded.run_count, last_source_event_id = excluded.last_source_event_id,
                    last_fired_at = excluded.last_fired_at, last_completed_at = excluded.last_completed_at,
                    last_outcome = excluded.last_outcome, last_error = excluded.last_error, updated_at = excluded.updated_at
                """,
                (
                    room_id,
                    task_id,
                    count + (not same_run),
                    source_event_id,
                    fired,
                    completed,
                    outcome,
                    safe_error,
                    _iso(now),
                ),
            )
    except (OSError, sqlite3.Error):
        logger.warning("schedule_telemetry_write_failed", room_id=room_id, task_id=task_id, exc_info=True)


def record_schedule_fired(
    runtime_paths: RuntimePaths,
    room_id: str,
    task_id: str,
    *,
    source_event_id: str | None,
    fired_at: datetime | None = None,
) -> None:
    """Record Matrix delivery, without overwriting an agent's already observed result."""
    record_schedule_outcome(
        runtime_paths,
        room_id,
        task_id,
        outcome="delivered",
        source_event_id=source_event_id,
        fired_at=fired_at,
    )


def record_schedule_run_started(
    runtime_paths: RuntimePaths,
    room_id: str,
    task_id: str,
    *,
    source_event_id: str | None,
    started_at: datetime | None = None,
) -> None:
    """Record admission of a responder for the trigger."""
    record_schedule_outcome(
        runtime_paths,
        room_id,
        task_id,
        outcome="running",
        source_event_id=source_event_id,
        fired_at=started_at,
    )
