"""A separate, primary-only WAL index; no connections survive a read or batch."""

from __future__ import annotations

import asyncio
import json
import os
import sqlite3
from contextlib import closing
from dataclasses import dataclass
from itertools import groupby
from typing import TYPE_CHECKING

from .legacy_approval_status import migrate_expired_approvals
from .models import (
    AUTOMATION_RUN_FALLBACK_MS,
    RETENTION_MS,
    ActivityRecord,
    ActivitySettlement,
    AgentActionDetail,
    now_ms,
)

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

__all__ = ["ActivityStore"]

_COLUMNS = """action_id, timestamp_ms, updated_at_ms, agent_scope, personal_agents_json, agent_name, room_id,
thread_id, event_id, requester_user_id, category, tool_name, status, summary, redacted_args_preview,
source_kind, redacted_result_preview, redacted_error_preview, duration_ms, metadata_json"""
_SCHEMA = """
CREATE TABLE IF NOT EXISTS agent_actions (
    action_id TEXT PRIMARY KEY, timestamp_ms INTEGER NOT NULL, updated_at_ms INTEGER NOT NULL,
    agent_scope TEXT NOT NULL, personal_agents_json TEXT NOT NULL, agent_name TEXT NOT NULL,
    room_id TEXT, thread_id TEXT, event_id TEXT, requester_user_id TEXT, category TEXT NOT NULL, tool_name TEXT,
    status TEXT NOT NULL, summary TEXT NOT NULL, redacted_args_preview TEXT, source_kind TEXT NOT NULL,
    redacted_result_preview TEXT, redacted_error_preview TEXT, duration_ms INTEGER, metadata_json TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS actions_time ON agent_actions (timestamp_ms DESC, action_id DESC);
CREATE INDEX IF NOT EXISTS actions_room ON agent_actions (room_id, timestamp_ms DESC, action_id DESC);
CREATE INDEX IF NOT EXISTS actions_agent ON agent_actions (agent_name, timestamp_ms DESC, action_id DESC);
CREATE INDEX IF NOT EXISTS actions_event ON agent_actions (event_id);
CREATE INDEX IF NOT EXISTS actions_running_automation ON agent_actions (timestamp_ms)
    WHERE source_kind = 'automation' AND status = 'running';
CREATE INDEX IF NOT EXISTS idx_agent_actions_approval_cleanup ON agent_actions (source_kind, status)
    WHERE source_kind = 'approval' AND (redacted_args_preview IS NOT NULL OR status = 'denied');
"""
_INSERT = f"INSERT INTO agent_actions ({_COLUMNS}) VALUES ({', '.join('?' for _ in _COLUMNS.split(','))})"  # noqa: S608
_UPSERT = f"""{_INSERT}
ON CONFLICT (action_id) DO UPDATE SET updated_at_ms = max(agent_actions.updated_at_ms, excluded.updated_at_ms),
    status = excluded.status, summary = excluded.summary, redacted_args_preview = excluded.redacted_args_preview,
    redacted_result_preview = excluded.redacted_result_preview, redacted_error_preview = excluded.redacted_error_preview,
    duration_ms = excluded.duration_ms, metadata_json = excluded.metadata_json
WHERE agent_actions.status = 'running'
    AND (excluded.status != 'running' OR excluded.updated_at_ms > agent_actions.updated_at_ms)
    AND agent_actions.agent_name = excluded.agent_name AND agent_actions.room_id IS excluded.room_id
    AND agent_actions.requester_user_id IS excluded.requester_user_id
    AND agent_actions.agent_scope = excluded.agent_scope
    AND agent_actions.personal_agents_json = excluded.personal_agents_json
    AND agent_actions.event_id IS excluded.event_id AND agent_actions.thread_id IS excluded.thread_id
"""
# Committed approval and delegation outcomes settle by stable ID, keeping the original attribution and previews.
_SETTLE_ACTIVITY = f"""{_INSERT}
ON CONFLICT (action_id) DO UPDATE SET updated_at_ms = max(agent_actions.updated_at_ms, excluded.updated_at_ms),
    status = excluded.status, summary = excluded.summary, metadata_json = excluded.metadata_json
WHERE agent_actions.source_kind = excluded.source_kind AND agent_actions.status = 'running'
"""
_EXPIRED_AUTOMATION_METADATA = json.dumps({"raw_status": "expired"})
# Only unattended expiry lacks a measured duration. Delivery or a measured live timeout
# can refine that provisional result, but neither may overwrite a real terminal outcome.
_AUTOMATION_UNCONFIRMED = "(status = 'running' OR (status = 'failed' AND metadata_json = ? AND duration_ms IS NULL))"
_UPDATE_ACTIVITY = f"""
UPDATE agent_actions SET updated_at_ms = max(updated_at_ms, ?), status = ?, summary = ?, metadata_json = ?,
    duration_ms = COALESCE(?, duration_ms)
WHERE action_id = ? AND source_kind = ? AND {_AUTOMATION_UNCONFIRMED}
"""  # noqa: S608 - fixed SQL predicate and bound values
_EXPIRE_AUTOMATIONS = """
UPDATE agent_actions SET updated_at_ms = max(updated_at_ms, ?), status = 'failed', metadata_json = ?
WHERE source_kind = 'automation' AND status = 'running' AND timestamp_ms <= ?
"""


def _write_statement(record: ActivityRecord | ActivitySettlement) -> str:
    if isinstance(record, ActivitySettlement):
        return _UPDATE_ACTIVITY
    action = record.detail
    if (action.source_kind == "approval" and action.status in ("approved", "denied", "expired")) or (
        action.source_kind == "delegation" and action.status in ("completed", "failed")
    ):
        return _SETTLE_ACTIVITY
    return _UPSERT


def _values(record: ActivityRecord | ActivitySettlement) -> tuple[object, ...]:
    if isinstance(record, ActivitySettlement):
        metadata = json.dumps(record.metadata)
        measured_timeout = (
            record.source_kind == "automation"
            and record.status == "failed"
            and record.duration_ms is not None
            and metadata == _EXPIRED_AUTOMATION_METADATA
        )
        return (
            record.updated_at_ms,
            record.status,
            record.summary,
            metadata,
            record.duration_ms,
            record.action_id,
            record.source_kind,
            _EXPIRED_AUTOMATION_METADATA if measured_timeout else None,
        )
    action = record.detail
    return (
        action.action_id,
        record.timestamp_ms,
        record.updated_at_ms,
        record.agent_scope,
        json.dumps(record.personal_agents),
        action.agent_name,
        action.room_id,
        action.thread_id,
        action.event_id,
        action.requester_user_id,
        action.category,
        action.tool_name,
        action.status,
        action.summary,
        action.redacted_args_preview,
        action.source_kind,
        action.redacted_result_preview,
        action.redacted_error_preview,
        action.duration_ms,
        json.dumps(action.metadata),
    )


def _record(row: sqlite3.Row) -> ActivityRecord:
    fields = dict(row)
    timestamp = fields.pop("timestamp_ms")
    return ActivityRecord(
        timestamp_ms=timestamp,
        updated_at_ms=fields.pop("updated_at_ms"),
        agent_scope=fields.pop("agent_scope"),
        personal_agents=tuple(json.loads(fields.pop("personal_agents_json"))),
        detail=AgentActionDetail.model_validate(
            {
                **fields,
                "timestamp": ActivityRecord.timestamp_at(timestamp),
                "metadata": json.loads(fields["metadata_json"]),
            },
        ),
    )


@dataclass(frozen=True, slots=True)
class ActivityStore:
    """Read-only connections for queries, and synchronous writes for the recorder's worker thread."""

    path: Path
    max_rows: int = 250_000
    prune_batch: int = 2000

    def initialize(self) -> dict[str, tuple[str, str, bool]]:
        """Create a private WAL database and find automations that may still owe an answer."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(self.path, os.O_CREAT | os.O_NOFOLLOW | os.O_WRONLY, 0o600)
        try:
            os.fchmod(fd, 0o600)
        finally:
            os.close(fd)
        with closing(self._writer()) as db, db:
            if db.execute("PRAGMA journal_mode=WAL").fetchone()[0] != "wal":
                msg = "Agent activity storage requires SQLite WAL support"
                raise RuntimeError(msg)
            db.executescript(_SCHEMA)
            # Clear previews if this index was written by a build that copied approval card arguments.
            db.execute("PRAGMA secure_delete=ON")
            db.execute(
                "UPDATE agent_actions SET redacted_args_preview = NULL "
                "WHERE source_kind = 'approval' AND redacted_args_preview IS NOT NULL",
            )
            migrate_expired_approvals(db)
        self.prune(expire_automations=True)
        with closing(self._writer()) as db:
            return {
                action_id: (agent, event_id, bool(running))
                for action_id, agent, event_id, running in db.execute(
                    f"""SELECT action_id, agent_name, event_id, status = 'running' FROM agent_actions
                    WHERE source_kind = 'automation' AND event_id IS NOT NULL AND {_AUTOMATION_UNCONFIRMED}""",  # noqa: S608
                    (_EXPIRED_AUTOMATION_METADATA,),
                )
            }

    def _writer(self) -> sqlite3.Connection:
        db = sqlite3.connect(self.path, timeout=5)
        db.execute("PRAGMA synchronous=NORMAL")
        return db

    def write(self, records: Sequence[ActivityRecord | ActivitySettlement]) -> None:
        """Commit one batch in order, without running retention maintenance."""
        with closing(self._writer()) as db, db:
            for statement, group in groupby(records, _write_statement):
                db.executemany(statement, map(_values, group))

    def expire_running_automations(self, now_ms: int, cutoff_ms: int) -> None:
        """Fail unattended runs without replacing attribution or a terminal outcome."""
        with closing(self._writer()) as db, db:
            db.execute(_EXPIRE_AUTOMATIONS, (now_ms, _EXPIRED_AUTOMATION_METADATA, cutoff_ms))

    def settle_delivered_automations(self, observed_at_ms: int, outcomes: dict[str, bool]) -> None:
        """Trust an acknowledged final answer over the unattended-run expiry heuristic."""
        with closing(self._writer()) as db, db:
            db.executemany(
                f"""UPDATE agent_actions SET updated_at_ms = max(updated_at_ms, ?), status = ?, metadata_json = '{{}}'
                WHERE action_id = ? AND source_kind = 'automation' AND {_AUTOMATION_UNCONFIRMED}""",  # noqa: S608
                (
                    (observed_at_ms, "completed" if succeeded else "failed", action_id, _EXPIRED_AUTOMATION_METADATA)
                    for action_id, succeeded in outcomes.items()
                ),
            )

    def prune(self, *, expire_automations: bool = True) -> None:
        """Expire unfinished automations and remove old or excess rows in bounded chunks."""
        now = now_ms()
        if expire_automations:
            self.expire_running_automations(now, now - AUTOMATION_RUN_FALLBACK_MS)
        cutoff = now - RETENTION_MS
        with closing(self._writer()) as db:
            while True:
                with db:
                    count = db.execute(
                        """DELETE FROM agent_actions WHERE action_id IN (
                            SELECT action_id FROM agent_actions WHERE timestamp_ms < ?
                            ORDER BY timestamp_ms, action_id LIMIT ?)""",
                        (cutoff, self.prune_batch),
                    ).rowcount
                if count < self.prune_batch:
                    break
            excess = db.execute("SELECT count(*) FROM agent_actions").fetchone()[0] - self.max_rows
            while excess > 0:
                chunk = min(excess, self.prune_batch)
                with db:
                    db.execute(
                        """DELETE FROM agent_actions WHERE action_id IN (
                            SELECT action_id FROM agent_actions ORDER BY timestamp_ms, action_id LIMIT ?)""",
                        (chunk,),
                    )
                excess -= chunk

    def _read(self, where: str, params: Sequence[object], limit: int) -> list[ActivityRecord]:
        with closing(sqlite3.connect(f"{self.path.as_uri()}?mode=ro", uri=True, timeout=5)) as db:
            db.row_factory = sqlite3.Row
            rows = db.execute(
                f"""SELECT {_COLUMNS} FROM agent_actions WHERE timestamp_ms >= ? AND ({where})
                ORDER BY timestamp_ms DESC, action_id DESC LIMIT ?""",  # noqa: S608 - internal SQL fragments, bound values
                (now_ms() - RETENTION_MS, *params, limit),
            ).fetchall()
        return [_record(row) for row in rows]

    async def read(self, where: str, params: Sequence[object], limit: int) -> list[ActivityRecord]:
        """Execute one bounded query off-loop, closing SQLite before returning any rows."""
        return await asyncio.to_thread(self._read, where, params, limit)
