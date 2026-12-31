"""Primary-runtime SQLite store for reactive triggers, cursors, checkpoints, and firings."""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from contextlib import closing, contextmanager
from typing import TYPE_CHECKING, Literal
from uuid import uuid4

from pydantic import ValidationError

from mindroom.file_locks import advisory_file_lock
from mindroom.logging_config import get_logger
from mindroom.matrix.state import resolve_room_id
from mindroom.reactive_triggers.event_sources import EventSourceDeliveryReceipt, EventSourceReceiptReadError
from mindroom.reactive_triggers.models import (
    DisabledReason,
    ExternalEventSourceSpec,
    FiringRecord,
    GitHubPRCheckpoint,
    GitHubPRSourceSpec,
    ReactiveTriggerRecord,
    RoomCursor,
    RoomMessageSourceSpec,
    ScriptCheckCheckpoint,
    ScriptCheckSourceSpec,
    SourceType,
    ThreadCheckpoint,
    ThreadTagSourceSpec,
    TriggerEvent,
    TriggerHealthNoticeRecord,
    TriggerSourceSpec,
)
from mindroom.reactive_triggers.script_check_health import (
    SCRIPT_CHECK_AUTO_WAKE_LIMIT,
    is_deterministic_script_check_failure,
    script_check_health_wake_eligible,
)
from mindroom.sqlite_utils import begun, ensure_delete_journal

if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Iterator, Sequence
    from pathlib import Path

    from mindroom.constants import RuntimePaths
    from mindroom.reactive_triggers.event_sources import EventSourceDeliveryState

__all__ = [
    "FIRING_RETENTION_SECONDS",
    "THREAD_KEY_TTL_SECONDS",
    "ClaimCheckResult",
    "ClaimResult",
    "EventSourceNoticeKey",
    "ReactiveTriggerDuplicateError",
    "ReactiveTriggerLimitError",
    "ReactiveTriggerStore",
    "ReactiveTriggerStoreError",
    "RetryResult",
    "active_triage_judgments",
    "list_active_reactive_triggers_readonly",
    "reactive_trigger_db_path",
    "trigger_id_creation_lock",
]

logger = get_logger(__name__)

_SCHEMA_VERSION = 9
_DB_FILENAME = "reactive_triggers.db"
_TRIGGER_ID_LOCK_FILENAME = ".trigger_id_creation.lock"
_FINISHED_FIRING_STATUSES = ("triaged_no", "delivered", "failed", "skipped")
_FIRING_EVENT_ID_SQL = "CASE WHEN json_valid(event_json) THEN json_extract(event_json, '$.event_id') END"
_RETIRED_TRIGGER = """(
    (enabled = 0 AND disabled_reason IN ('once_consumed', 'pr_closed'))
    OR (enabled = 1 AND expires_at IS NOT NULL AND expires_at <= ?)
)"""
_RETIRED_AT = "CASE WHEN enabled = 1 THEN expires_at ELSE updated_at END"
# Deleting a trigger cascades to its firings and notices; preserve retained history and outstanding notices.
_SAFE_TO_PRUNE_TRIGGER = """
    NOT EXISTS (SELECT 1 FROM trigger_firings WHERE trigger_id = reactive_triggers.trigger_id)
    AND NOT EXISTS (SELECT 1 FROM trigger_health_notices WHERE trigger_id = reactive_triggers.trigger_id
                    AND (failure_sent_at IS NULL OR recovered_at IS NOT NULL))
"""
# Source, canonical owner, room, and plugin-supplied event ID.
type EventSourceNoticeKey = tuple[str, str, str, str]
type _PrDue = tuple[ReactiveTriggerRecord, GitHubPRCheckpoint | None]
type _ScriptCheckDue = tuple[ReactiveTriggerRecord, ScriptCheckCheckpoint]
_ONE_HOUR_SECONDS = 3600.0
_MAX_BACKOFF_SECONDS = 300.0
_BASE_BACKOFF_SECONDS = 5.0
FIRING_RETENTION_SECONDS: int = 30 * 86400
THREAD_KEY_TTL_SECONDS = 7 * 86400

ClaimResult = Literal["claimed", "disabled", "expired", "cooldown", "rate_limited", "missing", "rule_replaced"]
ClaimCheckResult = Literal["ok", "disabled", "expired", "cooldown", "rate_limited", "missing", "rule_replaced"]
RetryResult = Literal["retrying", "failed"]

_CREATION_THREAD_LOCKS_GUARD = threading.Lock()
_CREATION_THREAD_LOCKS: dict[Path, threading.Lock] = {}


class ReactiveTriggerStoreError(RuntimeError):
    """Base error raised when the reactive trigger store cannot read or persist state."""


class ReactiveTriggerDuplicateError(ReactiveTriggerStoreError):
    """Raised when creating a trigger whose trigger_id already exists."""


class ReactiveTriggerLimitError(ReactiveTriggerStoreError):
    """Raised when adding an active trigger would exceed the owner's configured quota."""


@contextmanager
def trigger_id_creation_lock(runtime_paths: RuntimePaths) -> Iterator[None]:
    """Serialize cross-store trigger_id reservation across direct and reactive trigger stores."""
    control_root = runtime_paths.control_state_root
    if control_root is None:
        msg = "Trigger ID creation lock requires primary control state"
        raise ReactiveTriggerStoreError(msg)
    lock_path = (control_root / _TRIGGER_ID_LOCK_FILENAME).resolve()
    with _CREATION_THREAD_LOCKS_GUARD:
        thread_lock = _CREATION_THREAD_LOCKS.setdefault(lock_path, threading.Lock())
    with thread_lock, advisory_file_lock(lock_path, exclusive=True):
        yield


# Adding tables or indexes requires bumping _SCHEMA_VERSION because current-version DBs skip schema writes on init.
_SCHEMA_STATEMENTS: tuple[str, ...] = (
    """
    CREATE TABLE IF NOT EXISTS schema_version (
        version INTEGER PRIMARY KEY
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS reactive_triggers (
        trigger_id TEXT PRIMARY KEY,
        rule_uid TEXT NOT NULL,
        owner_user_id TEXT NOT NULL,
        source_type TEXT NOT NULL,
        source_room_id TEXT,
        source_id TEXT,
        enabled INTEGER NOT NULL DEFAULT 1,
        disabled_reason TEXT,
        once INTEGER NOT NULL DEFAULT 0,
        expires_at REAL,
        max_fires_per_hour INTEGER NOT NULL,
        cooldown_seconds INTEGER NOT NULL DEFAULT 0,
        fire_count INTEGER NOT NULL DEFAULT 0,
        last_fired_at REAL,
        spec_json TEXT NOT NULL,
        created_at REAL NOT NULL,
        updated_at REAL NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS room_cursors (
        trigger_id TEXT PRIMARY KEY REFERENCES reactive_triggers(trigger_id) ON DELETE CASCADE,
        created_ts INTEGER NOT NULL,
        logical_event_id TEXT NOT NULL,
        updated_at REAL NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS thread_checkpoints (
        trigger_id TEXT PRIMARY KEY REFERENCES reactive_triggers(trigger_id) ON DELETE CASCADE,
        tag_present INTEGER NOT NULL,
        state_event_id TEXT,
        updated_at REAL NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS trigger_firings (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        trigger_id TEXT NOT NULL REFERENCES reactive_triggers(trigger_id) ON DELETE CASCADE,
        rule_uid TEXT NOT NULL,
        dedupe_key TEXT NOT NULL,
        status TEXT NOT NULL,
        event_json TEXT NOT NULL,
        triage_reason TEXT,
        matrix_event_id TEXT,
        attempt_count INTEGER NOT NULL DEFAULT 0,
        next_retry_at REAL,
        error_message TEXT,
        claimed_at REAL,
        created_at REAL NOT NULL,
        updated_at REAL NOT NULL,
        UNIQUE(trigger_id, dedupe_key)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS trigger_thread_keys (
        trigger_id TEXT NOT NULL REFERENCES reactive_triggers(trigger_id) ON DELETE CASCADE,
        thread_key TEXT NOT NULL,
        thread_root_id TEXT NOT NULL,
        updated_at REAL NOT NULL,
        PRIMARY KEY (trigger_id, thread_key)
    )
    """,
    "CREATE TABLE IF NOT EXISTS github_pr_checkpoints (trigger_id TEXT PRIMARY KEY "
    "REFERENCES reactive_triggers(trigger_id) ON DELETE CASCADE, pr_state TEXT NOT NULL DEFAULT 'open', "
    "seeded INTEGER NOT NULL DEFAULT 0, next_poll_at REAL, checkpoint_json TEXT NOT NULL, updated_at REAL NOT NULL)",
    "CREATE TABLE IF NOT EXISTS script_check_checkpoints (trigger_id TEXT PRIMARY KEY "
    "REFERENCES reactive_triggers(trigger_id) ON DELETE CASCADE, revision INTEGER NOT NULL DEFAULT 1, "
    "source_utf8 TEXT NOT NULL, identity_json TEXT NOT NULL, state_json TEXT NOT NULL, next_poll_at REAL, "
    "consecutive_errors INTEGER NOT NULL DEFAULT 0, auto_wake_count INTEGER NOT NULL DEFAULT 0, "
    "last_error_code TEXT, last_error_message TEXT, "
    "active_error_streak_id TEXT, last_run_at REAL, updated_at REAL NOT NULL)",
    """
    CREATE TABLE IF NOT EXISTS trigger_health_notices (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        trigger_id TEXT NOT NULL REFERENCES reactive_triggers(trigger_id) ON DELETE CASCADE,
        rule_uid TEXT NOT NULL,
        streak_id TEXT NOT NULL,
        error_code TEXT NOT NULL,
        error_message TEXT,
        delivery_mode TEXT NOT NULL DEFAULT 'passive',
        failure_sent_at REAL,
        recovered_at REAL,
        attempt_count INTEGER NOT NULL DEFAULT 0,
        next_retry_at REAL,
        created_at REAL NOT NULL,
        updated_at REAL NOT NULL,
        UNIQUE(trigger_id, streak_id)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS event_source_notices (
        source_id TEXT NOT NULL,
        owner_user_id TEXT NOT NULL,
        room_id TEXT NOT NULL,
        event_id TEXT NOT NULL,
        owner_plugin TEXT NOT NULL DEFAULT '',
        status TEXT NOT NULL,
        payload_digest TEXT NOT NULL,
        sender_user_id TEXT NOT NULL,
        device_id TEXT NOT NULL,
        transaction_id TEXT NOT NULL,
        frozen_content_json TEXT,
        matrix_event_id TEXT,
        created_at REAL NOT NULL,
        updated_at REAL NOT NULL,
        PRIMARY KEY (source_id, owner_plugin, owner_user_id, room_id, event_id),
        CHECK (
            (status = 'pending' AND frozen_content_json IS NOT NULL AND matrix_event_id IS NULL)
            OR (status = 'delivered' AND frozen_content_json IS NULL AND matrix_event_id IS NOT NULL)
        )
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_event_source_notices_prune ON event_source_notices(status, updated_at)",
    "CREATE INDEX IF NOT EXISTS idx_trigger_health_notices_due ON trigger_health_notices(next_retry_at, id)",
    "CREATE INDEX IF NOT EXISTS idx_reactive_triggers_owner ON reactive_triggers(owner_user_id)",
    "CREATE INDEX IF NOT EXISTS idx_reactive_triggers_source_type ON reactive_triggers(source_type, enabled)",
    "CREATE INDEX IF NOT EXISTS idx_reactive_triggers_source_room ON reactive_triggers(source_room_id)",
    "CREATE INDEX IF NOT EXISTS idx_reactive_triggers_source_id ON reactive_triggers(source_id)",
    (
        "CREATE INDEX IF NOT EXISTS idx_reactive_triggers_source_owner "
        "ON reactive_triggers(source_type, source_id, owner_user_id)"
    ),
    "CREATE INDEX IF NOT EXISTS idx_trigger_firings_due ON trigger_firings(status, next_retry_at, id)",
    (
        "CREATE INDEX IF NOT EXISTS idx_trigger_firings_receipt_event "
        f"ON trigger_firings(trigger_id, {_FIRING_EVENT_ID_SQL})"
    ),
    (
        "CREATE INDEX IF NOT EXISTS idx_trigger_firings_hourly "
        "ON trigger_firings(trigger_id, status, claimed_at, updated_at)"
    ),
    """
    CREATE TABLE IF NOT EXISTS applied_migrations (
        name TEXT PRIMARY KEY,
        applied_at REAL NOT NULL
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_trigger_firings_updated ON trigger_firings(updated_at)",
    "CREATE INDEX IF NOT EXISTS idx_trigger_thread_keys_updated ON trigger_thread_keys(updated_at)",
    "CREATE INDEX IF NOT EXISTS idx_github_pr_checkpoints_due ON github_pr_checkpoints(next_poll_at)",
    "CREATE INDEX IF NOT EXISTS idx_script_check_checkpoints_due ON script_check_checkpoints(next_poll_at)",
)


class ReactiveTriggerStore:
    """SQLite-backed store for reactive triggers under primary control state."""

    def __init__(self, runtime_paths: RuntimePaths) -> None:
        """Bind the store to primary control state and initialize the SQLite schema."""
        control_root = runtime_paths.control_state_root
        if control_root is None:
            msg = "Reactive trigger store requires primary control state"
            raise ReactiveTriggerStoreError(msg)
        self._db_path = reactive_trigger_db_path(control_root)
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize_database()

    @property
    def db_path(self) -> Path:
        """Return the on-disk SQLite database path."""
        return self._db_path

    def create_trigger(
        self,
        record: ReactiveTriggerRecord,
        *,
        initial_cursor: RoomCursor | None = None,
        initial_checkpoint: ThreadCheckpoint | None = None,
        initial_github_pr_checkpoint: GitHubPRCheckpoint | None = None,
        initial_script_check_checkpoint: ScriptCheckCheckpoint | None = None,
        max_per_owner: int | None = None,
        max_github_pr_per_owner: int | None = None,
        max_script_check_per_owner: int | None = None,
    ) -> ReactiveTriggerRecord:
        """Atomically enforce quota, insert a trigger, and optionally initialize cursor or checkpoint."""
        with self._write_transaction() as conn:
            existing = conn.execute(
                "SELECT 1 FROM reactive_triggers WHERE trigger_id = ?",
                (record.trigger_id,),
            ).fetchone()
            if existing is not None:
                msg = f"Reactive trigger already exists: {record.trigger_id}"
                raise ReactiveTriggerDuplicateError(msg)

            owner, now = record.owner_user_id, record.created_at
            is_active = record.enabled and (record.expires_at is None or record.expires_at > now)
            if is_active:
                _check_owner_quota(conn, owner, max_per_owner, now)
                if record.source.source_type == "github_pr":
                    _check_pr_quota(conn, owner, max_github_pr_per_owner, now)
                if record.source.source_type == "script_check":
                    _check_script_check_quota(conn, owner, max_script_check_per_owner, now)

            _insert_trigger_row(conn, record)

            if initial_cursor is not None:
                _upsert_room_cursor(conn, record.trigger_id, initial_cursor, updated_at=record.updated_at)

            if initial_checkpoint is not None:
                _upsert_thread_checkpoint(
                    conn,
                    record.trigger_id,
                    tag_present=initial_checkpoint.tag_present,
                    state_event_id=initial_checkpoint.state_event_id,
                    updated_at=initial_checkpoint.updated_at,
                )
            if initial_github_pr_checkpoint is not None:
                _upsert_github_pr_checkpoint(conn, record.trigger_id, initial_github_pr_checkpoint)
            if initial_script_check_checkpoint is not None:
                _upsert_script_check_checkpoint(conn, record.trigger_id, initial_script_check_checkpoint)
        return record

    def get_trigger(self, trigger_id: str) -> ReactiveTriggerRecord | None:
        """Return one reactive trigger by ID, or None if not found."""
        with self._read_connection() as conn:
            row = conn.execute(
                "SELECT * FROM reactive_triggers WHERE trigger_id = ?",
                (trigger_id,),
            ).fetchone()
        return _try_record_from_row(row) if row is not None else None

    def get_trigger_row_identity(self, trigger_id: str) -> tuple[str, str] | None:
        """Return the rule UID and owner even if the stored spec cannot be read."""
        with self._read_connection() as conn:
            row = conn.execute(
                "SELECT rule_uid, owner_user_id FROM reactive_triggers WHERE trigger_id = ?",
                (trigger_id,),
            ).fetchone()
        return (str(row["rule_uid"]), str(row["owner_user_id"])) if row is not None else None

    def list_unreadable_trigger_ids(self, *, owner_user_ids: Collection[str]) -> list[str]:
        """Return unreadable trigger IDs only for the specified owners."""
        if not owner_user_ids:
            return []
        owners = sorted(set(owner_user_ids))
        placeholders = ", ".join("?" for _ in owners)
        query = f"SELECT * FROM reactive_triggers WHERE owner_user_id IN ({placeholders}) ORDER BY trigger_id"  # noqa: S608
        with self._read_connection() as conn:
            rows = conn.execute(query, owners).fetchall()
        unreadable: list[str] = []
        for row in rows:
            try:
                _record_from_row(row)
            except (ValidationError, ValueError, KeyError, TypeError):
                unreadable.append(str(row["trigger_id"]))
        return unreadable

    def list_triggers(
        self,
        *,
        owner_user_id: str | None = None,
        include_disabled: bool = True,
        source_type: SourceType | None = None,
        source_room_id: str | None = None,
        source_id: str | None = None,
    ) -> list[ReactiveTriggerRecord]:
        """List reactive triggers matching optional filters."""
        clauses: list[str] = []
        params: list[object] = []

        if owner_user_id is not None:
            clauses.append("owner_user_id = ?")
            params.append(owner_user_id)
        if not include_disabled:
            clauses.append("enabled = 1")
        if source_type is not None:
            clauses.append("source_type = ?")
            params.append(source_type)
        if source_room_id is not None:
            clauses.append("source_room_id = ?")
            params.append(source_room_id)
        if source_id is not None:
            clauses.append("source_id = ?")
            params.append(source_id)

        where_sql = f" WHERE {' AND '.join(clauses)}" if clauses else ""
        query = (
            "SELECT trigger_id, rule_uid, enabled, disabled_reason, fire_count, last_fired_at, updated_at, spec_json "  # noqa: S608
            f"FROM reactive_triggers{where_sql} ORDER BY created_at ASC, trigger_id ASC"
        )

        with self._read_connection() as conn:
            rows = conn.execute(query, params).fetchall()
        return [record for row in rows if (record := _try_record_from_row(row)) is not None]

    def watched_thread_tags(self, room_id: str, *, now: float) -> set[tuple[str, str]]:
        """Read this room's enabled thread watches, raising if any candidate is unreadable."""
        with self._read_connection() as conn:
            rows = conn.execute(
                "SELECT * FROM reactive_triggers WHERE source_type = 'thread_tag' AND source_room_id = ? "
                "AND enabled = 1 AND (expires_at IS NULL OR expires_at > ?)",
                (room_id, now),
            ).fetchall()
        pairs = set()
        for row in rows:
            source = _record_from_row(row).source
            if not isinstance(source, ThreadTagSourceSpec) or source.room_id != room_id:
                msg = "Thread watch does not match its stored room and source type."
                raise ValueError(msg)
            pairs.add((source.thread_id, source.tag.lower()))
        return pairs

    def list_active_external_rules(
        self,
        source_id: str,
        now: float,
        *,
        registered: bool | None = None,
    ) -> list[ReactiveTriggerRecord]:
        """Return enabled, unexpired external_event rules subscribed to source_id."""
        return [
            rule
            for rule in self.list_triggers(include_disabled=False, source_type="external_event", source_id=source_id)
            if isinstance(rule.source, ExternalEventSourceSpec)
            and (rule.expires_at is None or rule.expires_at > now)
            and (registered is None or rule.source.is_registered is registered)
        ]

    def update_trigger(
        self,
        record: ReactiveTriggerRecord,
        *,
        expected_rule_uid: str | None = None,
        authorize: Callable[[ReactiveTriggerRecord], None] | None = None,
        update_enabled: bool = False,
        script_check_source_utf8: str | None = None,
        refresh_state_on_reenable: bool = False,
        refreshed_tag_present: bool | None = None,
        max_per_owner: int | None = None,
        max_github_pr_per_owner: int | None = None,
        max_script_check_per_owner: int | None = None,
    ) -> ReactiveTriggerRecord | None:
        """Atomically update mutable rule fields, preserving rule_uid and stats.

        When ``update_enabled`` is False (default), the live row's ``enabled`` and ``disabled_reason`` are
        preserved inside the SQLite transaction (and synced into ``spec_json``) so concurrent disablement
        such as a ``once=True`` firing cannot be accidentally overwritten.
        When requested, refresh the source cursor or checkpoint in the same transaction as reactivation.
        Replacing a script check snapshot invalidates ticks for its previous checkpoint revision.
        """
        with self._write_transaction() as conn:
            existing = conn.execute(
                "SELECT * FROM reactive_triggers WHERE trigger_id = ?",
                (record.trigger_id,),
            ).fetchone()
            if existing is None or (expected_rule_uid is not None and str(existing["rule_uid"]) != expected_rule_uid):
                return None
            live_uid = str(existing["rule_uid"])
            live = _authorized_record_from_row(existing, authorize)
            if live is None:
                return None
            effective_enabled = record.enabled if update_enabled else live.enabled
            pause_reason = "pr_closed" if live.disabled_reason == "pr_closed" else "manual"
            requested_reason = record.disabled_reason if record.enabled else pause_reason
            effective_disabled_reason = requested_reason if update_enabled else live.disabled_reason
            old = live.source
            new = _merge_updated_source(old, record.source, replace_code=script_check_source_utf8 is not None)
            persisted = record.model_copy(
                update={
                    "rule_uid": live_uid,
                    "enabled": effective_enabled,
                    "disabled_reason": effective_disabled_reason,
                    "fire_count": live.fire_count,
                    "last_fired_at": live.last_fired_at,
                    "source": new,
                },
            )
            script_check = isinstance(old, ScriptCheckSourceSpec) and isinstance(new, ScriptCheckSourceSpec)
            ts, ex_exp, owner = persisted.updated_at, existing["expires_at"], str(existing["owner_user_id"])
            was_on = live.enabled and (ex_exp is None or float(ex_exp) > ts)
            now_on = persisted.enabled and (persisted.expires_at is None or persisted.expires_at > ts)
            reenabling = not was_on and now_on
            if reenabling:
                _check_owner_quota(conn, owner, max_per_owner, ts, persisted.trigger_id)
                if existing["source_type"] == "github_pr":
                    _check_pr_quota(conn, owner, max_github_pr_per_owner, ts, persisted.trigger_id)
                if existing["source_type"] == "script_check":
                    _check_script_check_quota(conn, owner, max_script_check_per_owner, ts, persisted.trigger_id)
            cursor = conn.execute(
                """
                UPDATE reactive_triggers
                SET enabled = ?,
                    disabled_reason = ?,
                    once = ?,
                    expires_at = ?,
                    max_fires_per_hour = ?,
                    cooldown_seconds = ?,
                    spec_json = ?,
                    updated_at = ?
                WHERE trigger_id = ? AND rule_uid = ?
                """,
                (
                    1 if persisted.enabled else 0,
                    persisted.disabled_reason,
                    1 if persisted.once else 0,
                    persisted.expires_at,
                    persisted.max_fires_per_hour,
                    persisted.cooldown_seconds,
                    persisted.model_dump_json(),
                    persisted.updated_at,
                    persisted.trigger_id,
                    live_uid,
                ),
            )
            if cursor.rowcount == 0:
                return None
            refreshing_state = refresh_state_on_reenable and reenabling
            if refreshing_state:
                _refresh_state_on_reenable(
                    conn,
                    old.source_type,
                    persisted.trigger_id,
                    now=ts,
                    refreshed_tag_present=refreshed_tag_present,
                )
            manually_disabling = update_enabled and not persisted.enabled and persisted.disabled_reason == "manual"
            if manually_disabling or (live.enabled and not persisted.enabled) or (reenabling and not script_check):
                _clear_trigger_health(
                    conn,
                    persisted.trigger_id,
                    reset_github_pr=reenabling and not refreshing_state and isinstance(old, GitHubPRSourceSpec),
                )
            if isinstance(old, ScriptCheckSourceSpec) and isinstance(new, ScriptCheckSourceSpec):
                _sync_script_check_checkpoint_on_update(
                    conn,
                    trigger_id=persisted.trigger_id,
                    old_poll_interval_seconds=old.poll_interval_seconds,
                    new_poll_interval_seconds=new.poll_interval_seconds,
                    reenabling=reenabling,
                    now=ts,
                    rule_uid=live_uid,
                    source_utf8=script_check_source_utf8,
                )
            row = conn.execute(
                "SELECT * FROM reactive_triggers WHERE trigger_id = ?",
                (persisted.trigger_id,),
            ).fetchone()
        return _try_record_from_row(row) if row is not None else None

    def set_enabled(
        self,
        trigger_id: str,
        enabled: bool,
        *,
        expected_rule_uid: str | None = None,
        authorize: Callable[[ReactiveTriggerRecord], None] | None = None,
        refresh_state_on_reenable: bool = False,
        refreshed_tag_present: bool | None = None,
        max_per_owner: int | None = None,
        max_github_pr_per_owner: int | None = None,
        max_script_check_per_owner: int | None = None,
    ) -> ReactiveTriggerRecord | None:
        """Enable or disable a trigger, optionally refreshing source state in the activation transaction."""
        now = time.time()
        with self._write_transaction() as conn:
            ex_q = "SELECT * FROM reactive_triggers WHERE trigger_id = ?"
            ex = conn.execute(ex_q, (trigger_id,)).fetchone()
            if ex is None or (expected_rule_uid is not None and str(ex["rule_uid"]) != expected_rule_uid):
                return None
            live = _authorized_record_from_row(ex, authorize)
            if live is None:
                return None
            owner = str(ex["owner_user_id"])
            source_type = live.source.source_type
            reason = None if enabled else ("pr_closed" if ex["disabled_reason"] == "pr_closed" else "manual")
            unexp = ex["expires_at"] is None or float(ex["expires_at"]) > now
            reenabling = enabled and not live.enabled
            if reenabling and unexp:
                _check_owner_quota(conn, owner, max_per_owner, now, trigger_id)
                if source_type == "github_pr":
                    _check_pr_quota(conn, owner, max_github_pr_per_owner, now, trigger_id)
                if source_type == "script_check":
                    _check_script_check_quota(conn, owner, max_script_check_per_owner, now, trigger_id)
            u_q = "UPDATE reactive_triggers SET enabled=?,disabled_reason=?,updated_at=? WHERE trigger_id=? AND rule_uid=?"
            cursor = conn.execute(u_q, (int(enabled), reason, now, trigger_id, str(ex["rule_uid"])))
            if cursor.rowcount == 0:
                return None
            refreshing_state = refresh_state_on_reenable and reenabling and unexp
            if refreshing_state:
                _refresh_state_on_reenable(
                    conn,
                    source_type,
                    trigger_id,
                    now=now,
                    refreshed_tag_present=refreshed_tag_present,
                )
            if reenabling and source_type == "script_check":
                _reset_script_check_checkpoint(conn, trigger_id=trigger_id, now=now)
                _clear_trigger_health(conn, trigger_id, reset_github_pr=False)
            elif live.enabled != enabled or (not enabled and reason == "manual"):
                _clear_trigger_health(
                    conn,
                    trigger_id,
                    reset_github_pr=reenabling and not refreshing_state and source_type == "github_pr",
                )
            row = conn.execute(
                "SELECT * FROM reactive_triggers WHERE trigger_id = ?",
                (trigger_id,),
            ).fetchone()
        return _try_record_from_row(row) if row is not None else None

    def delete_trigger(
        self,
        trigger_id: str,
        *,
        expected_rule_uid: str | None = None,
        authorize: Callable[[ReactiveTriggerRecord], None] | None = None,
    ) -> bool:
        """Delete a reactive trigger and cascade-delete its cursors, checkpoints, firings, and thread keys."""
        with self._write_transaction() as conn:
            if authorize is not None:
                row = conn.execute("SELECT * FROM reactive_triggers WHERE trigger_id = ?", (trigger_id,)).fetchone()
                if row is None or (expected_rule_uid is not None and row["rule_uid"] != expected_rule_uid):
                    return False
                if _authorized_record_from_row(row, authorize) is None:
                    return False
            if expected_rule_uid is not None:
                cursor = conn.execute(
                    "DELETE FROM reactive_triggers WHERE trigger_id = ? AND rule_uid = ?",
                    (trigger_id, expected_rule_uid),
                )
            else:
                cursor = conn.execute(
                    "DELETE FROM reactive_triggers WHERE trigger_id = ?",
                    (trigger_id,),
                )
            return cursor.rowcount > 0

    def get_room_cursor(self, trigger_id: str) -> RoomCursor | None:
        """Return the persisted room journal cursor for a trigger, or None."""
        with self._read_connection() as conn:
            row = conn.execute(
                "SELECT created_ts, logical_event_id FROM room_cursors WHERE trigger_id = ?",
                (trigger_id,),
            ).fetchone()
        if row is None:
            return None
        return RoomCursor(created_ts=int(row["created_ts"]), logical_event_id=str(row["logical_event_id"]))

    def advance_room_cursor(
        self,
        trigger_id: str,
        cursor: RoomCursor,
        *,
        expected_rule_uid: str | None = None,
    ) -> bool:
        """Upsert the room journal cursor for an existing trigger; return False if expected_rule_uid mismatches."""
        now = time.time()
        with self._write_transaction() as conn:
            if expected_rule_uid is not None:
                live_uid = _live_rule_uid(conn, trigger_id)
                if live_uid != expected_rule_uid:
                    return False
            try:
                _upsert_room_cursor(conn, trigger_id, cursor, updated_at=now)
            except sqlite3.IntegrityError as exc:
                msg = f"Cannot advance cursor for unknown trigger: {trigger_id}"
                raise ReactiveTriggerStoreError(msg) from exc
            return True

    def get_thread_checkpoint(self, trigger_id: str) -> ThreadCheckpoint | None:
        """Return the persisted thread tag checkpoint for a trigger, or None."""
        with self._read_connection() as conn:
            row = conn.execute(
                "SELECT tag_present, state_event_id, updated_at FROM thread_checkpoints WHERE trigger_id = ?",
                (trigger_id,),
            ).fetchone()
        if row is None:
            return None
        return ThreadCheckpoint(
            tag_present=bool(row["tag_present"]),
            state_event_id=row["state_event_id"],
            updated_at=float(row["updated_at"]),
        )

    def update_thread_checkpoint_and_enqueue(
        self,
        trigger_id: str,
        *,
        tag_present: bool,
        state_event_id: str | None,
        firing_dedupe_key: str | None = None,
        event: TriggerEvent | None = None,
        expected_rule_uid: str | None = None,
    ) -> bool:
        """Atomically update a thread checkpoint and optionally enqueue a deduplicated firing."""
        if (firing_dedupe_key is None) != (event is None):
            msg = "firing_dedupe_key and event must either both be provided or both be None"
            raise ValueError(msg)

        now = time.time()
        with self._write_transaction() as conn:
            live_uid = _live_rule_uid(conn, trigger_id)
            if expected_rule_uid is not None:
                if live_uid != expected_rule_uid:
                    return False
            elif live_uid is None:
                msg = f"Cannot update checkpoint for unknown trigger: {trigger_id}"
                raise ReactiveTriggerStoreError(msg)
            assert live_uid is not None

            try:
                _upsert_thread_checkpoint(
                    conn,
                    trigger_id,
                    tag_present=tag_present,
                    state_event_id=state_event_id,
                    updated_at=now,
                )
                if firing_dedupe_key is None or event is None:
                    return False
                return _insert_pending_firing(
                    conn,
                    trigger_id=trigger_id,
                    rule_uid=live_uid,
                    dedupe_key=firing_dedupe_key,
                    event=event,
                    now=now,
                )
            except sqlite3.IntegrityError as exc:
                msg = f"Cannot update checkpoint for unknown trigger: {trigger_id}"
                raise ReactiveTriggerStoreError(msg) from exc

    def _get_github_pr_checkpoint(self, trigger_id: str) -> GitHubPRCheckpoint | None:
        """Return the persisted GitHub PR checkpoint for a trigger, or None."""
        with self._read_connection() as conn:
            return _get_github_pr_checkpoint(conn, trigger_id)

    def upsert_github_pr_checkpoint(
        self,
        trigger_id: str,
        checkpoint: GitHubPRCheckpoint,
        *,
        expected_rule_uid: str | None = None,
    ) -> bool:
        """Upsert a GitHub PR checkpoint; return False if expected_rule_uid mismatches."""
        with self._write_transaction() as conn:
            if expected_rule_uid is not None and _live_rule_uid(conn, trigger_id) != expected_rule_uid:
                return False
            try:
                _upsert_github_pr_checkpoint(conn, trigger_id, checkpoint)
            except sqlite3.IntegrityError as exc:
                msg = f"Cannot update GitHub PR checkpoint for unknown trigger: {trigger_id}"
                raise ReactiveTriggerStoreError(msg) from exc
            return True

    def nudge_github_pr_checkpoints(self, trigger_ids: Collection[str], *, now: float) -> int:
        """Set next_poll_at=now on checkpoints for ``trigger_ids`` and return updated row count."""
        if not (ids := list(dict.fromkeys(trigger_ids))):
            return 0
        q = ",".join("?" for _ in ids)
        with self._write_transaction() as conn:
            sql = f"UPDATE github_pr_checkpoints SET next_poll_at = ?, updated_at = ? WHERE trigger_id IN ({q})"  # noqa: S608
            return int(conn.execute(sql, (now, now, *ids)).rowcount)

    def nudge_idle_webhook_github_pr_checkpoints(self, *, now: float) -> int:
        """Catch up idle webhook watches or healthy CI follow-ups marked by ``github_pr._next_poll_at``."""
        with self._write_transaction() as conn:
            cursor = conn.execute(
                """
                UPDATE github_pr_checkpoints AS cp SET next_poll_at = ?, updated_at = ?
                WHERE cp.seeded = 1 AND CASE WHEN json_valid(cp.checkpoint_json) THEN
                    cp.next_poll_at IS NULL OR (
                        cp.next_poll_at > ?
                        AND COALESCE(json_extract(cp.checkpoint_json, '$.consecutive_errors'), 0) = 0
                        AND json_extract(cp.checkpoint_json, '$.state.ci_suite_gate_poll_at') IS NOT NULL
                        AND ABS(cp.next_poll_at -
                                CAST(json_extract(cp.checkpoint_json, '$.state.ci_suite_gate_poll_at') AS REAL)) < 1e-6
                    )
                END AND EXISTS (
                    SELECT 1 FROM reactive_triggers rt WHERE rt.trigger_id = cp.trigger_id
                    AND rt.source_type = 'github_pr' AND rt.enabled = 1
                    AND (rt.expires_at IS NULL OR rt.expires_at > ?)
                    AND CASE WHEN json_valid(rt.spec_json) THEN
                        json_extract(rt.spec_json, '$.source.webhook_source_id') IS NOT NULL
                        AND (cp.pr_state IS NULL OR cp.pr_state = 'open'
                             OR json_extract(rt.spec_json, '$.source.auto_disable_on_close') = 0)
                    END
                )
                """,
                (now, now, now, now),
            )
            return int(cursor.rowcount)

    def record_github_pr_error(
        self,
        trigger_id: str,
        checkpoint: GitHubPRCheckpoint,
        *,
        error_code: str,
        error_message: str | None,
        expected_rule_uid: str,
        poll_started_at: float | None = None,
        open_streak: bool = True,
    ) -> bool:
        """Save a PR poll error and return whether it opened a new notice streak."""
        ts = checkpoint.updated_at
        with self._write_transaction() as conn:
            if _active_rule_row(conn, trigger_id, expected_rule_uid, ts) is None:
                return False
            live = _get_github_pr_checkpoint(conn, trigger_id)
            live_next_poll_at = live.next_poll_at if live is not None else None
            next_poll_at = checkpoint.next_poll_at
            if (
                poll_started_at is not None
                and live_next_poll_at is not None
                and live_next_poll_at > poll_started_at
                and next_poll_at is not None
            ):
                next_poll_at = min(next_poll_at, live_next_poll_at)
            streak_id = live.active_error_streak_id if live is not None else None
            opened_streak = streak_id is None and open_streak
            if opened_streak:
                streak_id = _queue_health_notice(conn, trigger_id, expected_rule_uid, error_code, error_message, ts)
            cp = checkpoint.model_copy(update={"active_error_streak_id": streak_id, "next_poll_at": next_poll_at})
            _upsert_github_pr_checkpoint(conn, trigger_id, cp)
            return opened_streak

    def update_github_pr_checkpoint_and_enqueue(
        self,
        trigger_id: str,
        checkpoint: GitHubPRCheckpoint,
        *,
        event: TriggerEvent | None = None,
        disable_reason: DisabledReason | None = None,
        expected_rule_uid: str | None = None,
        poll_started_at: float | None = None,
    ) -> bool:
        """Atomically upsert a PR checkpoint (preserving concurrent nudges) and enqueue or disable."""
        ts = checkpoint.updated_at
        if disable_reason is not None and event is not None:
            msg = "Invalid checkpoint update: provide event or disable_reason alone"
            raise ValueError(msg)
        with self._write_transaction() as conn:
            uid = _live_rule_uid(conn, trigger_id)
            if expected_rule_uid is not None and uid != expected_rule_uid:
                return False
            if uid is None:
                msg = f"Cannot update GitHub PR checkpoint for unknown trigger: {trigger_id}"
                raise ReactiveTriggerStoreError(msg)
            live = _get_github_pr_checkpoint(conn, trigger_id)
            cp = checkpoint.model_copy(update={"active_error_streak_id": None})
            if (
                live is not None
                and live.next_poll_at is not None
                and poll_started_at is not None
                and live.next_poll_at > poll_started_at
                and (cp.next_poll_at is None or live.next_poll_at < cp.next_poll_at)
            ):
                cp.next_poll_at = live.next_poll_at
            _upsert_github_pr_checkpoint(conn, trigger_id, cp)
            if live is not None and live.active_error_streak_id is not None:
                _recover_health_notice(conn, trigger_id, uid, live.active_error_streak_id, ts)
            if event is not None:
                fn = _insert_pending_firing
                return fn(conn, trigger_id=trigger_id, rule_uid=uid, dedupe_key=event.event_id, event=event, now=ts)
            if disable_reason is not None:
                u = "UPDATE reactive_triggers SET enabled=0,disabled_reason=?,updated_at=? WHERE trigger_id=? AND rule_uid=? AND enabled=1"
                conn.execute(u, (disable_reason, ts, trigger_id, uid))
            return False

    def list_due_github_pr_triggers(
        self,
        *,
        now: float | None = None,
        limit: int = 50,
        include_poll_only: bool = True,
    ) -> list[_PrDue]:
        """Return enabled, unexpired github_pr triggers due for scheduled or webhook-nudged polling."""
        if limit <= 0:
            return []
        ts = time.time() if now is None else now
        # SQLite's JSON functions reject malformed text before Python can skip the row; guard each extraction.
        spec = "CASE WHEN json_valid(rt.spec_json) THEN rt.spec_json END"
        sql = (
            "SELECT rt.*, cp.checkpoint_json AS cp_checkpoint_json, cp.next_poll_at AS cp_next_poll_at, "  # noqa: S608
            "cp.updated_at AS cp_updated_at FROM reactive_triggers rt "
            "LEFT JOIN github_pr_checkpoints cp ON cp.trigger_id = rt.trigger_id "
            "WHERE rt.source_type='github_pr' AND rt.enabled=1 AND (rt.expires_at IS NULL OR rt.expires_at>?) "
            f"AND (?=1 OR json_extract({spec},'$.source.webhook_source_id') IS NOT NULL) "
            "AND ((cp.next_poll_at IS NOT NULL AND cp.next_poll_at<=?) OR (cp.trigger_id IS NULL AND "
            f"json_extract({spec},'$.source.webhook_source_id') IS NULL)) AND (cp.pr_state IS NULL OR "
            f"cp.pr_state='open' OR cp.seeded=0 OR json_extract({spec},'$.source.auto_disable_on_close')=0) "
            "ORDER BY COALESCE(cp.next_poll_at,0.0) ASC, rt.trigger_id ASC"
        )
        due: list[_PrDue] = []
        with self._read_connection() as conn, closing(conn.execute(sql, (ts, int(include_poll_only), ts))) as cursor:
            for row in cursor:
                record = _try_record_from_row(row)
                if record is None or not isinstance(record.source, GitHubPRSourceSpec):
                    continue
                checkpoint = (
                    None if row["cp_checkpoint_json"] is None else _github_pr_checkpoint_from_row(row, prefix="cp_")
                )
                due.append((record, checkpoint))
                if len(due) == limit:
                    break
        return due

    def get_script_check_checkpoint(
        self,
        trigger_id: str,
        *,
        expected_rule_uid: str | None = None,
    ) -> ScriptCheckCheckpoint | None:
        """Return the checkpoint only for the requested rule (if supplied), not a replacement with the same ID."""
        with self._read_connection() as conn:
            row = conn.execute(
                """
                SELECT cp.* FROM script_check_checkpoints cp JOIN reactive_triggers rt USING (trigger_id)
                WHERE cp.trigger_id = ? AND (? IS NULL OR rt.rule_uid = ?)
                """,
                (trigger_id, expected_rule_uid, expected_rule_uid),
            ).fetchone()
        return _script_check_checkpoint_from_row(row) if row is not None else None

    def get_script_check_checkpoints(self, rule_uids: dict[str, str]) -> dict[str, ScriptCheckCheckpoint]:
        """Read the listed trigger IDs in one query, excluding rules replaced since listing."""
        with self._read_connection() as conn:
            rows = conn.execute(
                """
                SELECT cp.* FROM json_each(?) requested
                JOIN reactive_triggers rt ON rt.trigger_id = requested.key AND rt.rule_uid = requested.value
                JOIN script_check_checkpoints cp ON cp.trigger_id = rt.trigger_id
                """,
                (json.dumps(rule_uids),),
            ).fetchall()
        return {row["trigger_id"]: _script_check_checkpoint_from_row(row) for row in rows}

    def upsert_script_check_checkpoint(
        self,
        trigger_id: str,
        checkpoint: ScriptCheckCheckpoint,
        *,
        expected_rule_uid: str | None = None,
        expected_revision: int | None = None,
        require_enabled: bool = False,
    ) -> bool:
        """Upsert a script_check checkpoint; return False if rule_uid, enabled, or revision guards fail."""
        with self._write_transaction() as conn:
            if expected_rule_uid is not None or require_enabled:
                row = conn.execute(
                    "SELECT rule_uid, enabled FROM reactive_triggers WHERE trigger_id=?",
                    (trigger_id,),
                ).fetchone()
                uid_bad = expected_rule_uid is not None and str(row["rule_uid"]) != expected_rule_uid if row else True
                if row is None or uid_bad or (require_enabled and not bool(row["enabled"])):
                    return False
            if expected_revision is not None:
                cp = conn.execute(
                    "SELECT revision FROM script_check_checkpoints WHERE trigger_id=?",
                    (trigger_id,),
                ).fetchone()
                if cp is None or int(cp["revision"]) != expected_revision:
                    return False
            try:
                _upsert_script_check_checkpoint(conn, trigger_id, checkpoint)
            except sqlite3.IntegrityError as exc:
                msg = f"Cannot update script_check checkpoint for unknown trigger: {trigger_id}"
                raise ReactiveTriggerStoreError(msg) from exc
            return True

    def list_due_script_check_triggers(
        self,
        *,
        now: float | None = None,
        limit: int = 20,
        exclude_owners: Collection[str] = (),
    ) -> list[_ScriptCheckDue]:
        """Return at most one earliest due enabled, unexpired script_check trigger per eligible owner."""
        if limit <= 0:
            return []
        ts = time.time() if now is None else now
        excluded_json = json.dumps(sorted(set(exclude_owners)))
        sql = (
            "SELECT rt.*, cp.revision AS cp_revision, cp.source_utf8 AS cp_source_utf8, "
            "cp.identity_json AS cp_identity_json, cp.state_json AS cp_state_json, "
            "cp.next_poll_at AS cp_next_poll_at, cp.consecutive_errors AS cp_consecutive_errors, "
            "cp.last_error_code AS cp_last_error_code, cp.last_error_message AS cp_last_error_message, "
            "cp.active_error_streak_id AS cp_active_error_streak_id, cp.auto_wake_count AS cp_auto_wake_count, "
            "cp.last_run_at AS cp_last_run_at, cp.updated_at AS cp_updated_at "
            "FROM reactive_triggers rt "
            "JOIN script_check_checkpoints cp ON cp.trigger_id = rt.trigger_id "
            "WHERE rt.source_type='script_check' AND rt.enabled=1 AND (rt.expires_at IS NULL OR rt.expires_at>?) "
            "AND cp.next_poll_at IS NOT NULL AND cp.next_poll_at<=? "
            "AND rt.owner_user_id NOT IN (SELECT value FROM json_each(?)) "
            "ORDER BY cp_next_poll_at ASC, rt.created_at ASC, rt.trigger_id ASC"
        )
        due: list[_ScriptCheckDue] = []
        owners: set[str] = set()
        with self._read_connection() as conn, closing(conn.execute(sql, (ts, ts, excluded_json))) as cursor:
            for row in cursor:
                owner = str(row["owner_user_id"])
                if owner in owners:
                    continue
                record = _try_record_from_row(row)
                if record is None or not isinstance(record.source, ScriptCheckSourceSpec):
                    continue
                # Count an owner only after finding a readable rule, so a bad earlier row cannot block it.
                due.append((record, _script_check_checkpoint_from_row(row, prefix="cp_")))
                owners.add(owner)
                if len(due) == limit:
                    break
        return due

    def record_script_check_error(
        self,
        trigger_id: str,
        checkpoint: ScriptCheckCheckpoint,
        *,
        error_code: str,
        error_message: str | None,
        expected_rule_uid: str,
        expected_revision: int,
        open_streak: bool = True,
    ) -> bool:
        """Save a script tick error and return whether it opened a new notice streak."""
        ts = checkpoint.updated_at
        with self._write_transaction() as conn:
            if (row := _active_rule_row(conn, trigger_id, expected_rule_uid, ts)) is None:
                return False
            live = conn.execute(
                "SELECT revision, active_error_streak_id, auto_wake_count FROM script_check_checkpoints WHERE trigger_id=?",
                (trigger_id,),
            ).fetchone()
            if live is None or int(live["revision"]) != expected_revision:
                return False
            streak_id = live["active_error_streak_id"]
            opened_streak = streak_id is None and open_streak
            wake_count = int(live["auto_wake_count"])
            if opened_streak:
                mode = "passive"
                if (
                    is_deterministic_script_check_failure(error_code, error_message)
                    and (rule := _try_record_from_row(row)) is not None
                    and script_check_health_wake_eligible(rule)
                ):
                    mode = "auto_wake" if wake_count < SCRIPT_CHECK_AUTO_WAKE_LIMIT else "passive_capped"
                    wake_count += int(mode == "auto_wake")
                streak_id = _queue_health_notice(
                    conn,
                    trigger_id,
                    expected_rule_uid,
                    error_code,
                    error_message,
                    ts,
                    delivery_mode=mode,
                )
            cp = checkpoint.model_copy(update={"active_error_streak_id": streak_id, "auto_wake_count": wake_count})
            _upsert_script_check_checkpoint(conn, trigger_id, cp)
            return opened_streak

    def update_script_check_checkpoint_and_enqueue(
        self,
        trigger_id: str,
        checkpoint: ScriptCheckCheckpoint,
        *,
        event: TriggerEvent | None = None,
        expected_rule_uid: str | None = None,
        expected_revision: int | None = None,
    ) -> bool:
        """Atomically verify active/uid/revision, increment revision, upsert checkpoint, and optionally enqueue."""
        ts = checkpoint.updated_at
        with self._write_transaction() as conn:
            tr = conn.execute(
                "SELECT rule_uid, enabled, expires_at FROM reactive_triggers WHERE trigger_id=?",
                (trigger_id,),
            ).fetchone()
            if tr is None:
                if expected_rule_uid is not None:
                    return False
                msg = f"Cannot update script_check checkpoint for unknown trigger: {trigger_id}"
                raise ReactiveTriggerStoreError(msg)
            uid, exp = str(tr["rule_uid"]), tr["expires_at"]
            cp = conn.execute(
                "SELECT revision, active_error_streak_id FROM script_check_checkpoints WHERE trigger_id=?",
                (trigger_id,),
            ).fetchone()
            ok = (
                bool(tr["enabled"])
                and (exp is None or float(exp) > ts)
                and (expected_rule_uid is None or uid == expected_rule_uid)
                and (expected_revision is None or (cp is not None and int(cp["revision"]) == expected_revision))
            )
            if not ok:
                return False
            next_rev = (int(cp["revision"]) + 1) if cp is not None else max(1, checkpoint.revision)
            healthy = checkpoint.model_copy(update={"revision": next_rev, "active_error_streak_id": None})
            _upsert_script_check_checkpoint(conn, trigger_id, healthy)
            if cp is not None and (streak_id := cp["active_error_streak_id"]) is not None:
                _recover_health_notice(conn, trigger_id, uid, streak_id, ts)
            if event is None:
                return False
            return _insert_pending_firing(
                conn,
                trigger_id=trigger_id,
                rule_uid=uid,
                dedupe_key=event.event_id,
                event=event,
                now=ts,
            )

    def list_due_health_notices(self, *, now: float | None = None, limit: int = 50) -> list[TriggerHealthNoticeRecord]:
        """Return each trigger's oldest outstanding notice if due; retries block newer streaks."""
        if limit <= 0:
            return []
        ts = time.time() if now is None else now
        with self._read_connection() as conn:
            rows = conn.execute(
                """
                SELECT n.* FROM trigger_health_notices AS n
                JOIN (
                    SELECT MIN(id) AS id FROM trigger_health_notices
                    WHERE failure_sent_at IS NULL OR recovered_at IS NOT NULL
                    GROUP BY trigger_id
                ) AS head ON n.id = head.id
                WHERE n.next_retry_at IS NULL OR n.next_retry_at <= ?
                ORDER BY n.id ASC LIMIT ?
                """,
                (ts, limit),
            )
            return [TriggerHealthNoticeRecord.model_validate(dict(row)) for row in rows]

    def get_open_health_notice_rule(self, notice_id: int, *, rule_uid: str) -> ReactiveTriggerRecord | None:
        """Recheck the rule and undelivered, unrecovered failure together immediately before an auto-wake."""
        with self._read_connection() as conn:
            row = conn.execute(
                "SELECT rt.* FROM trigger_health_notices AS n JOIN reactive_triggers AS rt USING (trigger_id) "
                "WHERE n.id=? AND n.rule_uid=? AND rt.rule_uid=n.rule_uid "
                "AND rt.enabled=1 AND (rt.expires_at IS NULL OR rt.expires_at>?) "
                "AND n.failure_sent_at IS NULL AND n.recovered_at IS NULL",
                (notice_id, rule_uid, time.time()),
            ).fetchone()
            return _try_record_from_row(row) if row is not None else None

    def mark_health_notice_failure_sent(self, notice_id: int, *, now: float | None = None) -> bool:
        """Acknowledge delivery and reset the retry backoff."""
        ts = time.time() if now is None else now
        with self._write_transaction() as conn:
            return (
                conn.execute(
                    "UPDATE trigger_health_notices SET failure_sent_at=?, attempt_count=0, next_retry_at=NULL, updated_at=? "
                    "WHERE id=? AND failure_sent_at IS NULL",
                    (ts, ts, notice_id),
                ).rowcount
                > 0
            )

    def delete_health_notice(self, notice_id: int, *, unless_recovered: bool = False) -> bool:
        """Remove a completed, stale, or undeliverable notice."""
        with self._write_transaction() as conn:
            return (
                conn.execute(
                    "DELETE FROM trigger_health_notices WHERE id=? AND (? OR recovered_at IS NULL)",
                    (notice_id, not unless_recovered),
                ).rowcount
                > 0
            )

    def defer_health_notice(self, notice_id: int, *, now: float | None = None) -> None:
        """Back off a failed notice delivery without discarding it."""
        ts = time.time() if now is None else now
        with self._write_transaction() as conn:
            row = conn.execute("SELECT attempt_count FROM trigger_health_notices WHERE id=?", (notice_id,)).fetchone()
            if row is None:
                return
            attempt = int(row["attempt_count"]) + 1
            conn.execute(
                "UPDATE trigger_health_notices SET attempt_count=?, next_retry_at=?, updated_at=? WHERE id=?",
                (attempt, ts + _retry_backoff_seconds(attempt), ts, notice_id),
            )

    def enqueue_firing(
        self,
        trigger_id: str,
        dedupe_key: str,
        event: TriggerEvent,
        *,
        advance_cursor: RoomCursor | None = None,
        expected_rule_uid: str | None = None,
    ) -> bool:
        """Enqueue a pending firing with idempotent (trigger_id, dedupe_key) deduplication."""
        now = time.time()
        with self._write_transaction() as conn:
            live_uid = _live_rule_uid(conn, trigger_id)
            if expected_rule_uid is not None:
                if live_uid != expected_rule_uid:
                    return False
            elif live_uid is None:
                msg = f"Cannot enqueue firing for unknown trigger: {trigger_id}"
                raise ReactiveTriggerStoreError(msg)
            assert live_uid is not None

            try:
                inserted = _insert_pending_firing(
                    conn,
                    trigger_id=trigger_id,
                    rule_uid=live_uid,
                    dedupe_key=dedupe_key,
                    event=event,
                    now=now,
                )
                if advance_cursor is not None:
                    _upsert_room_cursor(conn, trigger_id, advance_cursor, updated_at=now)
            except sqlite3.IntegrityError as exc:
                msg = f"Cannot enqueue firing for unknown trigger: {trigger_id}"
                raise ReactiveTriggerStoreError(msg) from exc
            else:
                return inserted

    def _get_firing(self, firing_id: int) -> FiringRecord | None:
        """Return one firing record by ID, or None if not found."""
        with self._read_connection() as conn:
            row = conn.execute(
                "SELECT * FROM trigger_firings WHERE id = ?",
                (firing_id,),
            ).fetchone()
        return _firing_from_row(row) if row is not None else None

    def list_triggers_with_firings(self, *, owner_user_ids: Collection[str]) -> list[ReactiveTriggerRecord]:
        """Return reactive triggers owned by ``owner_user_ids`` that have at least one firing row."""
        unique_owners = sorted(set(owner_user_ids))
        if not unique_owners:
            return []
        placeholders = ", ".join("?" for _ in unique_owners)
        query = (
            "SELECT rt.* FROM reactive_triggers rt "  # noqa: S608
            f"WHERE rt.owner_user_id IN ({placeholders}) "
            "AND EXISTS (SELECT 1 FROM trigger_firings f WHERE f.trigger_id = rt.trigger_id) "
            "ORDER BY rt.created_at ASC, rt.trigger_id ASC"
        )
        with self._read_connection() as conn:
            rows = conn.execute(query, unique_owners).fetchall()
        return [record for row in rows if (record := _try_record_from_row(row)) is not None]

    def list_firings(
        self,
        *,
        trigger_id: str | None = None,
        trigger_ids: Collection[str] | None = None,
        owner_user_id: str | None = None,
        owner_user_ids: Collection[str] | None = None,
        before_id: int | None = None,
        limit: int = 20,
    ) -> list[FiringRecord]:
        """Return recent firing ledger rows ordered by id DESC, optionally scoped by trigger or owner."""
        clamped_limit = max(1, min(limit, 100))
        clauses: list[str] = []
        params: list[object] = []
        join_sql = ""

        if owner_user_ids is not None:
            unique_owners = sorted(set(owner_user_ids))
            if not unique_owners:
                return []
            join_sql = " JOIN reactive_triggers rt ON rt.trigger_id = f.trigger_id"
            placeholders = ", ".join("?" for _ in unique_owners)
            clauses.append(f"rt.owner_user_id IN ({placeholders})")
            params.extend(unique_owners)
        elif owner_user_id is not None:
            join_sql = " JOIN reactive_triggers rt ON rt.trigger_id = f.trigger_id"
            clauses.append("rt.owner_user_id = ?")
            params.append(owner_user_id)

        if trigger_id is not None:
            clauses.append("f.trigger_id = ?")
            params.append(trigger_id)
        elif trigger_ids is not None:
            unique_trigger_ids = sorted(set(trigger_ids))
            if not unique_trigger_ids:
                return []
            placeholders = ", ".join("?" for _ in unique_trigger_ids)
            clauses.append(f"f.trigger_id IN ({placeholders})")
            params.extend(unique_trigger_ids)

        if before_id is not None:
            clauses.append("f.id < ?")
            params.append(before_id)

        where_sql = f" WHERE {' AND '.join(clauses)}" if clauses else ""
        query = f"SELECT f.* FROM trigger_firings f{join_sql}{where_sql} ORDER BY f.id DESC LIMIT ?"  # noqa: S608
        params.append(clamped_limit)

        with self._read_connection() as conn:
            rows = conn.execute(query, params).fetchall()

        firings: list[FiringRecord] = []
        for row in rows:
            try:
                firings.append(_firing_from_row(row))
            except (ValidationError, ValueError, KeyError, TypeError):
                logger.warning(
                    "Skipping corrupt reactive trigger firing row in history",
                    firing_id=row["id"],
                    trigger_id=row["trigger_id"],
                )
        return firings

    def delivery_receipts(
        self,
        *,
        source_id: str,
        owner_user_ids: Collection[str],
        runtime_paths: RuntimePaths,
        event_id: str | None = None,
        dedupe_key: str | None = None,
        trigger_id: str | None = None,
        room_id: str | None = None,
    ) -> tuple[EventSourceDeliveryReceipt, ...]:
        """Read matching retained firings for registered rules, including disabled and retired rules."""
        owners = sorted(set(owner_user_ids))
        if not owners:
            return ()
        placeholders = ", ".join("?" for _ in owners)
        clauses = ["rt.source_type = 'external_event'", "rt.source_id = ?", f"rt.owner_user_id IN ({placeholders})"]
        params = [source_id, *owners]
        for column, value in (
            ("rt.trigger_id", trigger_id),
            (_FIRING_EVENT_ID_SQL, event_id),
            ("f.dedupe_key", dedupe_key),
        ):
            if value is not None:
                clauses.append(f"{column} = ?")
                params.append(value)
        query = (
            f"SELECT rt.*, {_FIRING_EVENT_ID_SQL} AS event_id, f.dedupe_key, f.status, f.matrix_event_id, "  # noqa: S608
            "f.created_at AS firing_created_at, f.updated_at AS firing_updated_at "
            "FROM reactive_triggers rt "
            "JOIN trigger_firings f ON f.trigger_id = rt.trigger_id AND f.rule_uid = rt.rule_uid "
            f"WHERE {' AND '.join(clauses)} ORDER BY f.id ASC"
        )
        with self._read_connection() as conn:
            rows = conn.execute(query, params).fetchall()

        target_room = resolve_room_id(room_id, runtime_paths) if room_id is not None else None
        receipts: list[EventSourceDeliveryReceipt] = []
        for row in rows:
            rule = _try_record_from_row(row)
            if rule is None or not isinstance(rule.source, ExternalEventSourceSpec) or not rule.source.is_registered:
                continue
            resolved_room = resolve_room_id(rule.target.room_id, runtime_paths)
            if target_room is None or target_room == resolved_room:
                receipts.append(_delivery_receipt_from_row(row, resolved_room))
        return tuple(receipts)

    def get_event_source_notice(
        self,
        key: EventSourceNoticeKey,
        owner_user_ids: Collection[str],
        owner_plugin: str | None,
        *,
        receipt_only: bool = False,
    ) -> sqlite3.Row | None:
        """Read the unique notice in this source, equivalent owner IDs, room, event and plugin scope."""
        with self._read_connection() as conn:
            return _find_event_source_notice(conn, key, owner_user_ids, owner_plugin, receipt_only=receipt_only)

    def reserve_event_source_notice(
        self,
        key: EventSourceNoticeKey,
        owner_user_ids: Collection[str],
        owner_plugin: str | None,
        *,
        payload_digest: str,
        sender_user_id: str,
        device_id: str,
        transaction_id: str,
        frozen_content_json: str,
    ) -> tuple[sqlite3.Row, bool]:
        """Atomically reuse the existing alias row or reserve the first frozen payload and sender."""
        with self._write_transaction() as conn:
            if (existing := _find_event_source_notice(conn, key, owner_user_ids, owner_plugin)) is not None:
                return existing, False
            now = time.time()
            row = conn.execute(
                """
                INSERT INTO event_source_notices (
                    source_id, owner_user_id, room_id, event_id, owner_plugin, status, payload_digest,
                    sender_user_id, device_id, transaction_id, frozen_content_json, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, 'pending', ?, ?, ?, ?, ?, ?, ?) RETURNING *
                """,
                (
                    *key,
                    _owner_plugin_scope(owner_plugin),
                    payload_digest,
                    sender_user_id,
                    device_id,
                    transaction_id,
                    frozen_content_json,
                    now,
                    now,
                ),
            ).fetchone()
            assert row is not None
            return row, True

    def mark_event_source_notice_delivered(
        self,
        key: EventSourceNoticeKey,
        owner_plugin: str | None,
        transaction_id: str,
        matrix_event_id: str,
    ) -> None:
        """Record the Matrix acceptance and discard the frozen payload, without changing a settled receipt."""
        with self._write_transaction() as conn:
            cursor = conn.execute(
                """
                UPDATE event_source_notices SET status = 'delivered', matrix_event_id = ?, frozen_content_json = NULL,
                    updated_at = CASE WHEN status = 'pending' THEN ? ELSE updated_at END
                WHERE source_id = ? AND owner_user_id = ? AND room_id = ? AND event_id = ?
                    AND owner_plugin = ? AND transaction_id = ? AND (status = 'pending' OR matrix_event_id = ?)
                """,
                (
                    matrix_event_id,
                    time.time(),
                    *key,
                    _owner_plugin_scope(owner_plugin),
                    transaction_id,
                    matrix_event_id,
                ),
            )
            if cursor.rowcount != 1:
                msg = "Event source notice no longer matches its reserved delivery"
                raise ReactiveTriggerStoreError(msg)

    def mark_triaged_no(self, firing_id: int, reason: str | None = None) -> bool:
        """Mark a pending firing as rejected by triage without consuming once=True or rate limits."""
        now = time.time()
        with self._write_transaction() as conn:
            cursor = conn.execute(
                """
                UPDATE trigger_firings
                SET status = 'triaged_no',
                    triage_reason = ?,
                    error_message = NULL,
                    next_retry_at = NULL,
                    updated_at = ?
                WHERE id = ? AND status = 'pending'
                """,
                (reason, now, firing_id),
            )
            if cursor.rowcount > 0:
                _disable_rule_if_pr_closed(conn, firing_id=firing_id, now=now)
            return cursor.rowcount > 0

    def can_claim_now(
        self,
        firing_id: int,
        *,
        now: float | None = None,
        policy_max_fires_per_hour: int | None = None,
    ) -> ClaimCheckResult:
        """Read-only check of whether a pending firing currently passes claim guards."""
        current_time = time.time() if now is None else now
        with self._read_connection() as conn:
            firing = conn.execute(
                "SELECT id, trigger_id, rule_uid, status FROM trigger_firings WHERE id = ?",
                (firing_id,),
            ).fetchone()
            if firing is None or str(firing["status"]) != "pending":
                return "missing"

            trigger_id = str(firing["trigger_id"])
            trigger = conn.execute(
                """
                SELECT rule_uid, enabled, once, expires_at, max_fires_per_hour, cooldown_seconds, last_fired_at
                FROM reactive_triggers
                WHERE trigger_id = ?
                """,
                (trigger_id,),
            ).fetchone()
            if trigger is None:
                return "missing"
            if str(trigger["rule_uid"]) != str(firing["rule_uid"]):
                return "rule_replaced"

            blocked_reason = _evaluate_claim_guards(
                conn,
                trigger_id,
                trigger,
                current_time=current_time,
                policy_max_fires_per_hour=policy_max_fires_per_hour,
            )
            return blocked_reason if blocked_reason is not None else "ok"

    def claim_firing(
        self,
        firing_id: int,
        *,
        now: float | None = None,
        triage_reason: str | None = None,
        policy_max_fires_per_hour: int | None = None,
    ) -> ClaimResult:
        """Atomically verify trigger guards and claim a pending firing for delivery."""
        current_time = time.time() if now is None else now
        with self._write_transaction() as conn:
            firing = conn.execute(
                "SELECT id, trigger_id, rule_uid, status FROM trigger_firings WHERE id = ?",
                (firing_id,),
            ).fetchone()
            if firing is None or str(firing["status"]) != "pending":
                return "missing"

            trigger_id = str(firing["trigger_id"])
            trigger = conn.execute("SELECT * FROM reactive_triggers WHERE trigger_id = ?", (trigger_id,)).fetchone()
            if trigger is None:
                return "missing"

            if str(trigger["rule_uid"]) != str(firing["rule_uid"]):
                conn.execute(
                    """
                    UPDATE trigger_firings
                    SET status = 'skipped',
                        triage_reason = COALESCE(?, triage_reason),
                        error_message = 'rule_replaced',
                        next_retry_at = NULL,
                        updated_at = ?
                    WHERE id = ?
                    """,
                    (triage_reason, current_time, firing_id),
                )
                return "rule_replaced"

            blocked_reason = _evaluate_claim_guards(
                conn,
                trigger_id,
                trigger,
                current_time=current_time,
                policy_max_fires_per_hour=policy_max_fires_per_hour,
            )
            if blocked_reason is not None:
                conn.execute(
                    """
                    UPDATE trigger_firings
                    SET status = 'skipped',
                        triage_reason = COALESCE(?, triage_reason),
                        error_message = ?,
                        next_retry_at = NULL,
                        updated_at = ?
                    WHERE id = ?
                    """,
                    (triage_reason, blocked_reason, current_time, firing_id),
                )
                _disable_rule_if_pr_closed(conn, firing_id=firing_id, now=current_time)
                return blocked_reason

            conn.execute(
                """
                UPDATE trigger_firings
                SET status = 'claimed',
                    triage_reason = COALESCE(?, triage_reason),
                    claimed_at = ?,
                    attempt_count = 0,
                    next_retry_at = NULL,
                    error_message = NULL,
                    updated_at = ?
                WHERE id = ?
                """,
                (triage_reason, current_time, current_time, firing_id),
            )
            if bool(trigger["once"]):
                new_enabled = 0
                new_disabled_reason: str | None = "once_consumed"
            else:
                new_enabled = int(trigger["enabled"])
                new_disabled_reason = trigger["disabled_reason"]
            conn.execute(
                """
                UPDATE reactive_triggers
                SET fire_count = fire_count + 1,
                    last_fired_at = ?,
                    enabled = ?,
                    disabled_reason = ?,
                    updated_at = ?
                WHERE trigger_id = ?
                """,
                (current_time, new_enabled, new_disabled_reason, current_time, trigger_id),
            )
            if not bool(trigger["once"]) and str(trigger["source_type"]) == "github_pr":
                _disable_rule_if_pr_closed(conn, firing_id=firing_id, now=current_time)
            return "claimed"

    def _retry_firing(
        self,
        firing_id: int,
        error: str,
        *,
        expected_status: Literal["pending", "claimed"],
        verb: str,
        now: float | None = None,
        max_attempts: int = 5,
        retire_pr_closed_on_fail: bool = False,
    ) -> RetryResult:
        current_time = time.time() if now is None else now
        with self._write_transaction() as conn:
            row = conn.execute(
                "SELECT status, attempt_count FROM trigger_firings WHERE id = ?",
                (firing_id,),
            ).fetchone()
            if row is None:
                msg = f"Reactive trigger firing not found: {firing_id}"
                raise ReactiveTriggerStoreError(msg)
            status = str(row["status"])
            if status != expected_status:
                msg = f"Cannot {verb} firing {firing_id} in status {status!r}; expected {expected_status!r}"
                raise ReactiveTriggerStoreError(msg)

            attempt = int(row["attempt_count"]) + 1
            result: RetryResult
            if attempt >= max_attempts:
                next_status, next_retry_at, result = "failed", None, "failed"
            else:
                backoff_seconds = _retry_backoff_seconds(attempt)
                next_status, next_retry_at, result = expected_status, current_time + backoff_seconds, "retrying"

            cursor = conn.execute(
                """
                UPDATE trigger_firings
                SET status = ?,
                    attempt_count = ?,
                    next_retry_at = ?,
                    error_message = ?,
                    updated_at = ?
                WHERE id = ? AND status = ?
                """,
                (next_status, attempt, next_retry_at, error, current_time, firing_id, expected_status),
            )
            if cursor.rowcount > 0 and retire_pr_closed_on_fail and result == "failed":
                _disable_rule_if_pr_closed(conn, firing_id=firing_id, now=current_time)
            return result

    def defer_pending_firing(
        self,
        firing_id: int,
        error: str,
        *,
        now: float | None = None,
        max_attempts: int = 5,
    ) -> RetryResult:
        """Back off a pending firing before claim without consuming once=True or rate limits."""
        return self._retry_firing(
            firing_id,
            error,
            expected_status="pending",
            verb="defer",
            now=now,
            max_attempts=max_attempts,
            retire_pr_closed_on_fail=True,
        )

    def mark_delivered(
        self,
        firing_id: int,
        matrix_event_id: str,
        *,
        now: float | None = None,
    ) -> bool:
        """Mark a claimed firing as delivered with the posted Matrix event ID."""
        current_time = time.time() if now is None else now
        with self._write_transaction() as conn:
            cursor = conn.execute(
                """
                UPDATE trigger_firings
                SET status = 'delivered',
                    matrix_event_id = ?,
                    next_retry_at = NULL,
                    error_message = NULL,
                    updated_at = ?
                WHERE id = ? AND status = 'claimed'
                """,
                (matrix_event_id, current_time, firing_id),
            )
            return cursor.rowcount > 0

    def mark_delivery_retry(
        self,
        firing_id: int,
        error: str,
        *,
        now: float | None = None,
        max_attempts: int = 5,
    ) -> RetryResult:
        """Record a transient delivery error with exponential backoff, or mark failed once exhausted."""
        return self._retry_firing(
            firing_id,
            error,
            expected_status="claimed",
            verb="retry",
            now=now,
            max_attempts=max_attempts,
        )

    def mark_skipped(self, firing_id: int, reason: str, *, now: float | None = None) -> bool:
        """Mark a pending or claimed firing as skipped with an explanatory reason."""
        current_time = time.time() if now is None else now
        with self._write_transaction() as conn:
            cursor = conn.execute(
                """
                UPDATE trigger_firings
                SET status = 'skipped',
                    error_message = ?,
                    next_retry_at = NULL,
                    updated_at = ?
                WHERE id = ? AND status IN ('pending', 'claimed')
                """,
                (reason, current_time, firing_id),
            )
            if cursor.rowcount > 0:
                _disable_rule_if_pr_closed(conn, firing_id=firing_id, now=current_time)
            return cursor.rowcount > 0

    def list_due_firings(self, *, now: float | None = None, limit: int = 50) -> list[FiringRecord]:
        """Return due pending and claimed firings ordered by id ASC, isolating corrupt rows."""
        current_time = time.time() if now is None else now
        with self._read_connection() as conn:
            rows = conn.execute(
                """
                SELECT * FROM trigger_firings
                WHERE status IN ('pending', 'claimed')
                  AND (next_retry_at IS NULL OR next_retry_at <= ?)
                ORDER BY id ASC
                LIMIT ?
                """,
                (current_time, limit),
            ).fetchall()

        firings: list[FiringRecord] = []
        corrupt_ids: list[int] = []
        for row in rows:
            try:
                firings.append(_firing_from_row(row))
            except (ValidationError, ValueError, KeyError, TypeError):
                firing_id = int(row["id"])
                logger.exception(
                    "Corrupt reactive trigger firing row; marking failed",
                    firing_id=firing_id,
                    trigger_id=row["trigger_id"],
                )
                corrupt_ids.append(firing_id)

        if corrupt_ids:
            with self._write_transaction() as conn:
                for firing_id in corrupt_ids:
                    conn.execute(
                        """
                        UPDATE trigger_firings
                        SET status = 'failed',
                            error_message = 'corrupt_event_json',
                            next_retry_at = NULL,
                            updated_at = ?
                        WHERE id = ? AND status IN ('pending', 'claimed')
                        """,
                        (current_time, firing_id),
                    )
        return firings

    def _active_thread_key_bindings(
        self,
        trigger_ids: Collection[str],
        thread_key: str,
        *,
        ttl_seconds: float,
        now: float | None,
    ) -> dict[str, str]:
        if not trigger_ids or not thread_key:
            return {}
        cutoff = (time.time() if now is None else now) - ttl_seconds
        with self._read_connection() as conn:
            rows = conn.execute(
                "SELECT trigger_id, thread_root_id FROM trigger_thread_keys "
                "WHERE thread_key = ? AND updated_at > ? AND trigger_id IN (SELECT value FROM json_each(?))",
                (thread_key, cutoff, json.dumps(list(dict.fromkeys(trigger_ids)))),
            ).fetchall()
        return {str(row["trigger_id"]): str(row["thread_root_id"]) for row in rows}

    def get_thread_key_binding(
        self,
        trigger_id: str,
        thread_key: str,
        *,
        ttl_seconds: float = THREAD_KEY_TTL_SECONDS,
        now: float | None = None,
    ) -> str | None:
        """Return the bound Matrix thread root ID for a thread_key if present and unexpired."""
        return self._active_thread_key_bindings((trigger_id,), thread_key, ttl_seconds=ttl_seconds, now=now).get(
            trigger_id,
        )

    def save_thread_key_binding(
        self,
        trigger_id: str,
        thread_key: str,
        thread_root_id: str,
        *,
        now: float | None = None,
        expected_rule_uid: str | None = None,
    ) -> bool:
        """Persist or refresh the Matrix thread root ID bound to (trigger_id, thread_key)."""
        current_time = time.time() if now is None else now
        with self._write_transaction() as conn:
            if expected_rule_uid is not None and _live_rule_uid(conn, trigger_id) != expected_rule_uid:
                return False
            try:
                _upsert_thread_key(conn, trigger_id, thread_key, thread_root_id, current_time)
            except sqlite3.IntegrityError as exc:
                msg = f"Cannot save thread key binding for unknown trigger: {trigger_id}"
                raise ReactiveTriggerStoreError(msg) from exc
            return True

    def get_bound_thread_keys(
        self,
        trigger_ids: Collection[str],
        thread_key: str,
        *,
        ttl_seconds: float = THREAD_KEY_TTL_SECONDS,
        now: float | None = None,
    ) -> frozenset[str]:
        """Return the subset of trigger_ids with an unexpired binding for thread_key."""
        return frozenset(self._active_thread_key_bindings(trigger_ids, thread_key, ttl_seconds=ttl_seconds, now=now))

    def has_migration(self, name: str) -> bool:
        """Return whether a one-time store migration has already been applied."""
        with self._read_connection() as conn:
            return _has_migration(conn, name)

    def import_triggers_once(
        self,
        migration_name: str,
        triggers: Sequence[ReactiveTriggerRecord],
        thread_keys: Sequence[tuple[str, str, str, float]] = (),
        *,
        now: float | None = None,
    ) -> int:
        """Idempotently import migrated triggers and thread keys in one atomic transaction."""
        stripped_name = migration_name.strip()
        if not stripped_name:
            msg = "migration_name must be a non-empty string"
            raise ValueError(msg)
        current_time = time.time() if now is None else now
        with self._write_transaction() as conn:
            claimed = conn.execute(
                "INSERT INTO applied_migrations (name, applied_at) VALUES (?, ?) ON CONFLICT(name) DO NOTHING",
                (stripped_name, current_time),
            )
            if claimed.rowcount == 0:
                return 0
            inserted_ids: set[str] = set()
            skipped_ids: list[str] = []
            for record in triggers:
                if _insert_trigger_row(conn, record, or_ignore=True):
                    inserted_ids.add(record.trigger_id)
                else:
                    skipped_ids.append(record.trigger_id)
            for trigger_id, thread_key, thread_root_id, updated_at in thread_keys:
                if trigger_id in inserted_ids:
                    _upsert_thread_key(conn, trigger_id, thread_key, thread_root_id, updated_at, only_if_newer=True)
            if skipped_ids:
                logger.warning(
                    "Skipped colliding trigger IDs during migration import",
                    migration_name=stripped_name,
                    skipped_trigger_ids=skipped_ids,
                )
            return len(inserted_ids)

    def prune_old_firings(
        self,
        *,
        retention_seconds: float = FIRING_RETENTION_SECONDS,
        thread_key_ttl_seconds: float = THREAD_KEY_TTL_SECONDS,
        now: float | None = None,
    ) -> int:
        """Prune old firings and retired rules, stale bindings and notices; return the deleted firing count."""
        current_time = time.time() if now is None else now
        cutoff = current_time - retention_seconds
        thread_key_cutoff = current_time - thread_key_ttl_seconds
        with self._write_transaction() as conn:
            cursor = conn.execute(
                """
                DELETE FROM trigger_firings
                WHERE status IN (?, ?, ?, ?)
                  AND updated_at < ?
                """,
                (*_FINISHED_FIRING_STATUSES, cutoff),
            )
            conn.execute("DELETE FROM event_source_notices WHERE status = 'delivered' AND updated_at < ?", (cutoff,))
            conn.execute("DELETE FROM trigger_thread_keys WHERE updated_at < ?", (thread_key_cutoff,))
            # As in the delivery service, discard expired notices; only unexpired retired rules can be pinned.
            conn.execute(
                "DELETE FROM trigger_health_notices WHERE trigger_id IN ("
                "SELECT trigger_id FROM reactive_triggers WHERE expires_at IS NOT NULL AND expires_at <= ?)",
                (current_time,),
            )
            conn.execute(
                f"DELETE FROM reactive_triggers WHERE {_RETIRED_TRIGGER} AND {_RETIRED_AT} < ? "  # noqa: S608
                f"AND {_SAFE_TO_PRUNE_TRIGGER}",
                (current_time, cutoff),
            )
            return cursor.rowcount

    def _initialize_database(self) -> None:
        with closing(_connect(self._db_path)) as conn:
            try:
                ensure_delete_journal(conn, timeout_seconds=10.0)
            except sqlite3.OperationalError as exc:
                msg = (
                    f"Could not open {self._db_path} in DELETE journal mode. "
                    "Stop older processes still holding the database open in WAL mode and retry; "
                    "do not manually delete the -wal or -shm files."
                )
                raise ReactiveTriggerStoreError(msg) from exc
            if _read_schema_version(conn) == _SCHEMA_VERSION:
                return

        with self._write_transaction() as conn:
            version = _read_schema_version(conn)
            if version == _SCHEMA_VERSION:
                return
            for statement in _SCHEMA_STATEMENTS:
                conn.execute(statement)
            # LEGACY_COMPAT: v4 script check checkpoints have no error message column.
            # Legacy format: script_check_checkpoints without last_error_message (detected by column name).
            # Last legacy release: v2026.12.42 as of this change; replaced by schema v5.
            # Handling: add a nullable column in place without rewriting existing checkpoint data.
            # Coverage: tests/test_script_check_store_and_poller.py::test_sqlite_migration_to_v6_preserves_existing_data
            columns = {row["name"] for row in conn.execute("PRAGMA table_info(script_check_checkpoints)")}
            if "last_error_message" not in columns:
                conn.execute("ALTER TABLE script_check_checkpoints ADD COLUMN last_error_message TEXT")
            # LEGACY_COMPAT: v5 script check checkpoints have no notice streak ID column.
            # Legacy format: script_check_checkpoints without active_error_streak_id (detected by column name).
            # Last legacy release: v2026.12.83 as of this change; replaced by schema v6.
            # Handling: add a nullable column; a streak opens once the poller reaches its failure threshold.
            # Coverage: tests/test_script_check_store_and_poller.py::test_sqlite_migration_to_v6_preserves_existing_data
            if "active_error_streak_id" not in columns:
                conn.execute("ALTER TABLE script_check_checkpoints ADD COLUMN active_error_streak_id TEXT")
            # LEGACY_COMPAT: v8 has no auto-wake budget or delivery mode.
            # Legacy format: columns absent (v8 and older); v9 supersedes v8.
            # Handling: count starts at zero and existing notices stay passive.
            # Coverage: tests/test_script_check_store_and_poller.py::test_schema_v8_migration_preserves_passive_notices
            if "auto_wake_count" not in columns:
                conn.execute(
                    "ALTER TABLE script_check_checkpoints ADD COLUMN auto_wake_count INTEGER NOT NULL DEFAULT 0",
                )
            notice_columns = {row["name"] for row in conn.execute("PRAGMA table_info(trigger_health_notices)")}
            if "delivery_mode" not in notice_columns:
                conn.execute(
                    "ALTER TABLE trigger_health_notices ADD COLUMN delivery_mode TEXT NOT NULL DEFAULT 'passive'",
                )
            if version is None:
                conn.execute("INSERT INTO schema_version (version) VALUES (?)", (_SCHEMA_VERSION,))
            else:
                conn.execute("UPDATE schema_version SET version = ?", (_SCHEMA_VERSION,))

    @contextmanager
    def _read_connection(self) -> Iterator[sqlite3.Connection]:
        with closing(_connect(self._db_path)) as conn:
            yield conn

    @contextmanager
    def _write_transaction(self) -> Iterator[sqlite3.Connection]:
        with closing(_connect(self._db_path)) as conn, begun(conn, write=True):
            yield conn


def reactive_trigger_db_path(control_state_root: Path) -> Path:
    """Return the reactive trigger database path without opening it."""
    return control_state_root / _DB_FILENAME


def list_active_reactive_triggers_readonly(runtime_paths: RuntimePaths, *, now: float) -> list[ReactiveTriggerRecord]:
    """Read active rules without creating or migrating the database."""
    if runtime_paths.control_state_root is None:
        return []
    path = reactive_trigger_db_path(runtime_paths.control_state_root)
    try:
        if not path.is_file():
            return []
        with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True, timeout=5.0)) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                "SELECT * FROM reactive_triggers "
                "WHERE enabled = 1 AND disabled_reason IS NULL AND (expires_at IS NULL OR expires_at > ?)",
                (now,),
            ).fetchall()
    except (sqlite3.Error, OSError) as exc:
        msg = "Could not read active reactive triggers"
        raise ReactiveTriggerStoreError(msg) from exc
    return [record for row in rows if (record := _try_record_from_row(row)) is not None]


def active_triage_judgments(control_state_root: Path) -> dict[str, tuple[str | None, str | None]] | None:
    """Read active triage aliases and target agents without creating or migrating a database; None means unreadable."""
    path = reactive_trigger_db_path(control_state_root)
    try:
        if not path.is_file():
            return {}
        with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True, timeout=0)) as conn:
            rows = conn.execute(
                "SELECT trigger_id, json_extract(spec_json, '$.triage.judgment'), "
                "json_extract(spec_json, '$.target.agent') FROM reactive_triggers "
                "WHERE enabled = 1 AND (expires_at IS NULL OR expires_at > ?) "
                "AND json_type(spec_json, '$.triage') = 'object' ORDER BY trigger_id",
                (time.time(),),
            )
            return {
                str(trigger_id): (
                    alias if isinstance(alias, str) else None,
                    target if isinstance(target, str) and target else None,
                )
                for trigger_id, alias, target in rows
            }
    except (sqlite3.Error, OSError):
        return None


def _read_schema_version(conn: sqlite3.Connection) -> int | None:
    if conn.execute("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'schema_version'").fetchone() is None:
        return None
    row = conn.execute("SELECT version FROM schema_version LIMIT 1").fetchone()
    if row is None:
        return None
    version = int(row["version"])
    if not 1 <= version <= _SCHEMA_VERSION:
        msg = f"Unsupported reactive triggers schema version: {row['version']}"
        raise ReactiveTriggerStoreError(msg)
    return version


def _connect(db_path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(db_path, isolation_level=None, timeout=10.0)
    try:
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
    except BaseException:
        conn.close()
        raise
    return conn


def _owner_plugin_scope(owner_plugin: str | None) -> str:
    """Use the empty string, which the registry disallows for plugins, for built-in sources."""
    return "" if owner_plugin is None else owner_plugin


def _find_event_source_notice(
    conn: sqlite3.Connection,
    key: EventSourceNoticeKey,
    owner_user_ids: Collection[str],
    owner_plugin: str | None,
    *,
    receipt_only: bool = False,
) -> sqlite3.Row | None:
    source_id, canonical_owner, room_id, event_id = key
    owners = sorted({canonical_owner, *owner_user_ids})
    placeholders = ", ".join("?" for _ in owners)
    columns = "status, matrix_event_id, created_at, updated_at" if receipt_only else "*"
    rows = conn.execute(
        f"SELECT {columns} FROM event_source_notices WHERE source_id = ? AND room_id = ? AND event_id = ? "  # noqa: S608
        f"AND owner_plugin = ? AND owner_user_id IN ({placeholders}) LIMIT 2",
        (source_id, room_id, event_id, _owner_plugin_scope(owner_plugin), *owners),
    ).fetchall()
    if len(rows) > 1:
        msg = "Ambiguous event source notice across equivalent owner IDs"
        raise ReactiveTriggerStoreError(msg)
    return rows[0] if rows else None


def _live_rule_uid(conn: sqlite3.Connection, trigger_id: str) -> str | None:
    row = conn.execute(
        "SELECT rule_uid FROM reactive_triggers WHERE trigger_id = ?",
        (trigger_id,),
    ).fetchone()
    return str(row["rule_uid"]) if row is not None else None


def _has_migration(conn: sqlite3.Connection, name: str) -> bool:
    return (
        bool(s := name.strip())
        and conn.execute("SELECT 1 FROM applied_migrations WHERE name = ?", (s,)).fetchone() is not None
    )


def _upsert_thread_key(
    conn: sqlite3.Connection,
    trigger_id: str,
    thread_key: str,
    thread_root_id: str,
    updated_at: float,
    *,
    only_if_newer: bool = False,
) -> None:
    conn.execute(
        "INSERT INTO trigger_thread_keys (trigger_id, thread_key, thread_root_id, updated_at) VALUES (?, ?, ?, ?) "
        "ON CONFLICT(trigger_id, thread_key) DO UPDATE SET "
        "thread_root_id = excluded.thread_root_id, updated_at = excluded.updated_at "
        "WHERE ? OR excluded.updated_at > trigger_thread_keys.updated_at",
        (trigger_id, thread_key, thread_root_id, updated_at, 0 if only_if_newer else 1),
    )


def _insert_trigger_row(
    conn: sqlite3.Connection,
    record: ReactiveTriggerRecord,
    *,
    or_ignore: bool = False,
) -> bool:
    source_room_id, source_id = _source_index_fields(record)
    verb = "INSERT OR IGNORE" if or_ignore else "INSERT"
    cursor = conn.execute(
        f"""
        {verb} INTO reactive_triggers (
            trigger_id, rule_uid, owner_user_id, source_type, source_room_id, source_id,
            enabled, disabled_reason, once, expires_at, max_fires_per_hour, cooldown_seconds,
            fire_count, last_fired_at, spec_json, created_at, updated_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            record.trigger_id,
            record.rule_uid,
            record.owner_user_id,
            record.source.source_type,
            source_room_id,
            source_id,
            1 if record.enabled else 0,
            record.disabled_reason,
            1 if record.once else 0,
            record.expires_at,
            record.max_fires_per_hour,
            record.cooldown_seconds,
            record.fire_count,
            record.last_fired_at,
            record.model_dump_json(),
            record.created_at,
            record.updated_at,
        ),
    )
    return cursor.rowcount == 1


def _source_index_fields(record: ReactiveTriggerRecord) -> tuple[str | None, str | None]:
    source = record.source
    if isinstance(source, (RoomMessageSourceSpec, ThreadTagSourceSpec)):
        return source.room_id, None
    if isinstance(source, ExternalEventSourceSpec):
        return None, source.source_id
    if isinstance(source, GitHubPRSourceSpec):
        return None, source.repo.lower()
    if isinstance(source, ScriptCheckSourceSpec):
        return None, source.agent
    return None, None


def _refresh_state_on_reenable(
    conn: sqlite3.Connection,
    source_type: SourceType,
    trigger_id: str,
    *,
    now: float,
    refreshed_tag_present: bool | None,
) -> None:
    if source_type == "room_message":
        cursor = RoomCursor(created_ts=int(now * 1000), logical_event_id="")
        _upsert_room_cursor(conn, trigger_id, cursor, updated_at=now)
    elif source_type == "thread_tag" and refreshed_tag_present is not None:
        _upsert_thread_checkpoint(
            conn,
            trigger_id,
            tag_present=refreshed_tag_present,
            state_event_id=None,
            updated_at=now,
        )
    elif source_type == "github_pr":
        _upsert_github_pr_checkpoint(conn, trigger_id, GitHubPRCheckpoint(next_poll_at=now, updated_at=now))


def _upsert_room_cursor(
    conn: sqlite3.Connection,
    trigger_id: str,
    cursor: RoomCursor,
    *,
    updated_at: float,
) -> None:
    conn.execute(
        """
        INSERT INTO room_cursors (trigger_id, created_ts, logical_event_id, updated_at)
        VALUES (?, ?, ?, ?)
        ON CONFLICT(trigger_id) DO UPDATE SET
            created_ts = excluded.created_ts,
            logical_event_id = excluded.logical_event_id,
            updated_at = excluded.updated_at
        WHERE excluded.created_ts > room_cursors.created_ts
           OR (
               excluded.created_ts = room_cursors.created_ts
               AND excluded.logical_event_id > room_cursors.logical_event_id
           )
        """,
        (trigger_id, cursor.created_ts, cursor.logical_event_id, updated_at),
    )


def _upsert_thread_checkpoint(
    conn: sqlite3.Connection,
    trigger_id: str,
    *,
    tag_present: bool,
    state_event_id: str | None,
    updated_at: float,
) -> None:
    conn.execute(
        """
        INSERT INTO thread_checkpoints (trigger_id, tag_present, state_event_id, updated_at)
        VALUES (?, ?, ?, ?)
        ON CONFLICT(trigger_id) DO UPDATE SET
            tag_present = excluded.tag_present,
            state_event_id = excluded.state_event_id,
            updated_at = excluded.updated_at
        """,
        (trigger_id, 1 if tag_present else 0, state_event_id, updated_at),
    )


def _insert_pending_firing(
    conn: sqlite3.Connection,
    *,
    trigger_id: str,
    rule_uid: str,
    dedupe_key: str,
    event: TriggerEvent,
    now: float,
) -> bool:
    cursor = conn.execute(
        """
        INSERT INTO trigger_firings (
            trigger_id, rule_uid, dedupe_key, status, event_json, attempt_count, created_at, updated_at
        ) VALUES (?, ?, ?, 'pending', ?, 0, ?, ?)
        ON CONFLICT(trigger_id, dedupe_key) DO NOTHING
        """,
        (trigger_id, rule_uid, dedupe_key, event.model_dump_json(), now, now),
    )
    return cursor.rowcount > 0


def _evaluate_claim_guards(
    conn: sqlite3.Connection,
    trigger_id: str,
    trigger: sqlite3.Row,
    *,
    current_time: float,
    policy_max_fires_per_hour: int | None = None,
) -> Literal["disabled", "expired", "cooldown", "rate_limited"] | None:
    if not bool(trigger["enabled"]):
        return "disabled"

    expires_at = trigger["expires_at"]
    if expires_at is not None and current_time >= float(expires_at):
        return "expired"

    cooldown_seconds = int(trigger["cooldown_seconds"])
    last_fired_at = trigger["last_fired_at"]
    if cooldown_seconds > 0 and last_fired_at is not None and current_time - float(last_fired_at) < cooldown_seconds:
        return "cooldown"

    window_start = current_time - _ONE_HOUR_SECONDS
    hourly_count = int(
        conn.execute(
            """
            SELECT COUNT(*) FROM trigger_firings
            WHERE trigger_id = ?
              AND status IN ('claimed', 'delivered')
              AND COALESCE(claimed_at, updated_at) > ?
            """,
            (trigger_id, window_start),
        ).fetchone()[0],
    )
    effective_cap = int(trigger["max_fires_per_hour"])
    if policy_max_fires_per_hour is not None:
        effective_cap = min(effective_cap, policy_max_fires_per_hour)
    if hourly_count >= effective_cap:
        return "rate_limited"

    return None


def _authorized_record_from_row(
    row: sqlite3.Row,
    authorize: Callable[[ReactiveTriggerRecord], None] | None,
) -> ReactiveTriggerRecord | None:
    record = _try_record_from_row(row)
    if record is not None and authorize is not None:
        authorize(record)
    return record


def _try_record_from_row(row: sqlite3.Row) -> ReactiveTriggerRecord | None:
    try:
        return _record_from_row(row)
    except (ValidationError, ValueError, KeyError, TypeError):
        logger.warning("Skipping unreadable reactive trigger row", trigger_id=row["trigger_id"])
        return None


def _record_from_row(row: sqlite3.Row) -> ReactiveTriggerRecord:
    record = ReactiveTriggerRecord.model_validate_json(str(row["spec_json"]))
    return record.model_copy(
        update={
            "rule_uid": str(row["rule_uid"]),
            "enabled": bool(row["enabled"]),
            "disabled_reason": row["disabled_reason"],
            "fire_count": int(row["fire_count"]),
            "last_fired_at": float(row["last_fired_at"]) if row["last_fired_at"] is not None else None,
            "updated_at": float(row["updated_at"]),
        },
    )


def _firing_from_row(row: sqlite3.Row) -> FiringRecord:
    return FiringRecord(
        id=int(row["id"]),
        trigger_id=str(row["trigger_id"]),
        rule_uid=str(row["rule_uid"]),
        dedupe_key=str(row["dedupe_key"]),
        status=row["status"],
        event=TriggerEvent.model_validate_json(str(row["event_json"])),
        triage_reason=row["triage_reason"],
        matrix_event_id=row["matrix_event_id"],
        attempt_count=int(row["attempt_count"]),
        next_retry_at=float(row["next_retry_at"]) if row["next_retry_at"] is not None else None,
        error_message=row["error_message"],
        created_at=float(row["created_at"]),
        updated_at=float(row["updated_at"]),
    )


def _delivery_receipt_from_row(row: sqlite3.Row, room_id: str) -> EventSourceDeliveryReceipt:
    status = row["status"]
    state: EventSourceDeliveryState
    matrix_event_id = None
    match status:
        case "pending" | "claimed":
            state = "pending"
        case "delivered":
            state = "delivered"
            matrix_event_id = row["matrix_event_id"]
            if not isinstance(matrix_event_id, str) or not matrix_event_id.strip():
                msg = "Delivered firing is missing its Matrix event ID"
                raise EventSourceReceiptReadError(msg)
        case "triaged_no" | "failed" | "skipped":
            state = "not_delivered"
        case _:
            msg = "Unrecognized delivery receipt firing status"
            raise EventSourceReceiptReadError(msg)
    event_id = row["event_id"]
    if not isinstance(event_id, str) or not event_id:
        msg = "Firing is missing its source event ID"
        raise EventSourceReceiptReadError(msg)
    return EventSourceDeliveryReceipt(
        trigger_id=row["trigger_id"],
        room_id=room_id,
        event_id=event_id,
        dedupe_key=row["dedupe_key"],
        state=state,
        firing_status=status,
        matrix_event_id=matrix_event_id,
        created_at=float(row["firing_created_at"]),
        updated_at=float(row["firing_updated_at"]),
    )


def _active_quota_reached(
    conn: sqlite3.Connection,
    owner: str,
    limit: int | None,
    now: float,
    skip: str,
    *,
    source_type: SourceType | None = None,
) -> bool:
    sql = (
        "SELECT COUNT(*) FROM reactive_triggers WHERE owner_user_id=? AND enabled=1 "
        "AND (expires_at IS NULL OR expires_at>?) AND trigger_id!=? AND (? IS NULL OR source_type=?)"
    )
    return (
        limit is not None
        and int(conn.execute(sql, (owner, now, skip, source_type, source_type)).fetchone()[0]) >= limit
    )


def _check_owner_quota(conn: sqlite3.Connection, owner: str, limit: int | None, now: float, skip: str = "") -> None:
    if _active_quota_reached(conn, owner, limit, now, skip):
        msg = f"Owner {owner} reached reactive trigger limit ({limit})"
        raise ReactiveTriggerLimitError(msg)


def _check_pr_quota(conn: sqlite3.Connection, owner: str, limit: int | None, now: float, skip: str = "") -> None:
    if _active_quota_reached(conn, owner, limit, now, skip, source_type="github_pr"):
        msg = f"Owner {owner} reached GitHub PR watch limit ({limit})"
        raise ReactiveTriggerLimitError(msg)


def _check_script_check_quota(
    conn: sqlite3.Connection,
    owner: str,
    limit: int | None,
    now: float,
    skip: str = "",
) -> None:
    if _active_quota_reached(conn, owner, limit, now, skip, source_type="script_check"):
        msg = f"Owner {owner} reached script_check trigger limit ({limit})"
        raise ReactiveTriggerLimitError(msg)


def _active_rule_row(conn: sqlite3.Connection, trigger_id: str, rule_uid: str, now: float) -> sqlite3.Row | None:
    return conn.execute(
        "SELECT * FROM reactive_triggers WHERE trigger_id=? AND rule_uid=? "
        "AND enabled=1 AND (expires_at IS NULL OR expires_at>?)",
        (trigger_id, rule_uid, now),
    ).fetchone()


def _queue_health_notice(
    conn: sqlite3.Connection,
    trigger_id: str,
    rule_uid: str,
    error_code: str,
    error_message: str | None,
    now: float,
    *,
    delivery_mode: str = "passive",
) -> str:
    streak_id = uuid4().hex[:16]
    conn.execute(
        "INSERT INTO trigger_health_notices "
        "(trigger_id, rule_uid, streak_id, error_code, error_message, delivery_mode, created_at, updated_at) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        (trigger_id, rule_uid, streak_id, error_code, error_message, delivery_mode, now, now),
    )
    return streak_id


def _recover_health_notice(
    conn: sqlite3.Connection,
    trigger_id: str,
    rule_uid: str,
    streak_id: str,
    now: float,
) -> None:
    conn.execute(
        "UPDATE trigger_health_notices SET recovered_at=?, next_retry_at=NULL, attempt_count=0, updated_at=? "
        "WHERE trigger_id=? AND rule_uid=? AND streak_id=? AND recovered_at IS NULL",
        (now, now, trigger_id, rule_uid, streak_id),
    )


def _retry_backoff_seconds(attempt: int) -> float:
    return min(_MAX_BACKOFF_SECONDS, _BASE_BACKOFF_SECONDS * (2 ** min(attempt - 1, 6)))


def _merge_updated_source(old: TriggerSourceSpec, new: TriggerSourceSpec, *, replace_code: bool) -> TriggerSourceSpec:
    if isinstance(old, ScriptCheckSourceSpec) and isinstance(new, ScriptCheckSourceSpec):
        # Metadata edits may have read the rule before another turn replaced the script.
        return old.model_copy(
            update={
                "poll_interval_seconds": new.poll_interval_seconds,
                "source_digest": new.source_digest if replace_code else old.source_digest,
                "runtime": new.runtime if replace_code else old.runtime,
            },
        )
    if replace_code:
        msg = "Only script_check triggers can replace their source."
        raise ReactiveTriggerStoreError(msg)
    return new


def _require_script_check_checkpoint(conn: sqlite3.Connection, trigger_id: str) -> ScriptCheckCheckpoint:
    row = conn.execute("SELECT * FROM script_check_checkpoints WHERE trigger_id = ?", (trigger_id,)).fetchone()
    if row is None:
        msg = f"Script check checkpoint not found: {trigger_id}"
        raise ReactiveTriggerStoreError(msg)
    return _script_check_checkpoint_from_row(row)


def _reset_script_check_checkpoint(
    conn: sqlite3.Connection,
    *,
    trigger_id: str,
    now: float,
    source_utf8: str | None = None,
) -> None:
    live_cp = _require_script_check_checkpoint(conn, trigger_id)
    updated_cp = live_cp.model_copy(
        update={
            "revision": live_cp.revision + 1,
            "source_utf8": live_cp.source_utf8 if source_utf8 is None else source_utf8,
            "consecutive_errors": 0,
            "last_error_code": None,
            "last_error_message": None,
            "active_error_streak_id": None,
            "next_poll_at": now,
            "updated_at": now,
        },
    )
    _upsert_script_check_checkpoint(conn, trigger_id, updated_cp)


def _sync_script_check_checkpoint_on_update(
    conn: sqlite3.Connection,
    *,
    trigger_id: str,
    old_poll_interval_seconds: int,
    new_poll_interval_seconds: int,
    reenabling: bool,
    now: float,
    rule_uid: str,
    source_utf8: str | None,
) -> None:
    if reenabling or source_utf8 is not None:
        _reset_script_check_checkpoint(conn, trigger_id=trigger_id, now=now, source_utf8=source_utf8)
        if reenabling:
            _clear_trigger_health(conn, trigger_id, reset_github_pr=False)
        else:
            conn.execute(
                "DELETE FROM trigger_health_notices WHERE trigger_id=? AND rule_uid=? AND recovered_at IS NULL",
                (trigger_id, rule_uid),
            )
        return
    if new_poll_interval_seconds == old_poll_interval_seconds:
        return
    live_cp = _require_script_check_checkpoint(conn, trigger_id)
    interval = float(new_poll_interval_seconds)
    next_poll_at = max(
        now,
        (live_cp.last_run_at + interval) if live_cp.last_run_at is not None else (now + interval),
    )
    updated_cp = live_cp.model_copy(
        update={
            "revision": live_cp.revision + 1,
            "next_poll_at": next_poll_at,
            "updated_at": now,
        },
    )
    _upsert_script_check_checkpoint(conn, trigger_id, updated_cp)


def _upsert_script_check_checkpoint(conn: sqlite3.Connection, trigger_id: str, cp: ScriptCheckCheckpoint) -> None:
    sql = (
        "INSERT OR REPLACE INTO script_check_checkpoints "
        "(trigger_id, revision, source_utf8, identity_json, state_json, next_poll_at, consecutive_errors, "
        "last_error_code, last_error_message, active_error_streak_id, auto_wake_count, last_run_at, updated_at) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)"
    )
    vals = (
        trigger_id,
        cp.revision,
        cp.source_utf8,
        json.dumps(cp.identity_json, allow_nan=False),
        json.dumps(cp.state, allow_nan=False),
        cp.next_poll_at,
        cp.consecutive_errors,
        cp.last_error_code,
        cp.last_error_message,
        cp.active_error_streak_id,
        cp.auto_wake_count,
        cp.last_run_at,
        cp.updated_at,
    )
    conn.execute(sql, vals)


def _script_check_checkpoint_from_row(row: sqlite3.Row, *, prefix: str = "") -> ScriptCheckCheckpoint:
    nxt = row[f"{prefix}next_poll_at"]
    last_run = row[f"{prefix}last_run_at"]
    return ScriptCheckCheckpoint(
        revision=int(row[f"{prefix}revision"]),
        source_utf8=str(row[f"{prefix}source_utf8"]),
        identity_json=json.loads(str(row[f"{prefix}identity_json"])),
        state=json.loads(str(row[f"{prefix}state_json"])),
        next_poll_at=None if nxt is None else float(nxt),
        consecutive_errors=int(row[f"{prefix}consecutive_errors"]),
        auto_wake_count=int(row[f"{prefix}auto_wake_count"]),
        last_error_code=row[f"{prefix}last_error_code"],
        last_error_message=row[f"{prefix}last_error_message"],
        active_error_streak_id=row[f"{prefix}active_error_streak_id"],
        last_run_at=None if last_run is None else float(last_run),
        updated_at=float(row[f"{prefix}updated_at"]),
    )


def _clear_trigger_health(conn: sqlite3.Connection, trigger_id: str, *, reset_github_pr: bool) -> None:
    conn.execute("DELETE FROM trigger_health_notices WHERE trigger_id = ?", (trigger_id,))
    if reset_github_pr and (cp := _get_github_pr_checkpoint(conn, trigger_id)) is not None:
        healthy = cp.model_copy(update={"consecutive_errors": 0, "active_error_streak_id": None})
        _upsert_github_pr_checkpoint(conn, trigger_id, healthy)


def _get_github_pr_checkpoint(conn: sqlite3.Connection, trigger_id: str) -> GitHubPRCheckpoint | None:
    row = conn.execute("SELECT * FROM github_pr_checkpoints WHERE trigger_id = ?", (trigger_id,)).fetchone()
    return _github_pr_checkpoint_from_row(row) if row is not None else None


def _upsert_github_pr_checkpoint(conn: sqlite3.Connection, trigger_id: str, cp: GitHubPRCheckpoint) -> None:
    sql = "INSERT OR REPLACE INTO github_pr_checkpoints VALUES (?, ?, ?, ?, ?, ?)"
    conn.execute(sql, (trigger_id, cp.pr_state, int(cp.seeded), cp.next_poll_at, cp.model_dump_json(), cp.updated_at))


def _github_pr_checkpoint_from_row(row: sqlite3.Row, *, prefix: str = "") -> GitHubPRCheckpoint:
    cp = GitHubPRCheckpoint.model_validate_json(str(row[f"{prefix}checkpoint_json"]))
    nxt = row[f"{prefix}next_poll_at"]
    upd = {"next_poll_at": None if nxt is None else float(nxt), "updated_at": float(row[f"{prefix}updated_at"])}
    return cp.model_copy(update=upd)


def _disable_rule_if_pr_closed(conn: sqlite3.Connection, *, firing_id: int, now: float) -> None:
    sql = (
        "UPDATE reactive_triggers SET enabled=0,disabled_reason='pr_closed',updated_at=? WHERE enabled=1 AND "
        "source_type='github_pr' AND "
        "json_extract(CASE WHEN json_valid(spec_json) THEN spec_json END,'$.source.auto_disable_on_close')=1 AND EXISTS ("
        "SELECT 1 FROM trigger_firings f WHERE f.id=? AND f.trigger_id=reactive_triggers.trigger_id AND "
        "f.rule_uid=reactive_triggers.rule_uid AND json_valid(f.event_json) AND json_extract(f.event_json,'$.data.terminal')=1)"
    )
    conn.execute(sql, (now, firing_id))
