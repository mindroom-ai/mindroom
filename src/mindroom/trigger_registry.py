"""Shared SQLite trigger registry (schema v7) and one-time legacy direct-trigger JSON importer."""

from __future__ import annotations

import json
import os
import sqlite3
import stat
import time
from contextlib import closing
from typing import TYPE_CHECKING, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from mindroom.delivery_replay import DeliveryReplayStore, DeliveryReplayStoreError
from mindroom.external_triggers.models import (
    ExternalTriggerRecord,
    direct_replay_scope,
    is_expired_single_use_direct_trigger,
)
from mindroom.logging_config import get_logger
from mindroom.sqlite_utils import begun, ensure_delete_journal

if TYPE_CHECKING:
    from collections.abc import Collection, Iterable
    from pathlib import Path

    from mindroom.constants import RuntimePaths

logger = get_logger(__name__)

_TRIGGER_REGISTRY_SCHEMA_VERSION = 7
_TRIGGER_REGISTRY_DB_FILENAME = "reactive_triggers.db"
_LEGACY_EXTERNAL_TRIGGERS_DIR = "external_triggers"
_LEGACY_EXTERNAL_TRIGGERS_FILENAME = "triggers.json"
_LEGACY_EXTERNAL_TRIGGERS_MIGRATED_FILENAME = "triggers.json.migrated"
LEGACY_EXTERNAL_TRIGGERS_MIGRATION_NAME = "external_triggers_json_v1"
_LEGACY_EXTERNAL_TRIGGER_RECORDS_VERSION = 1
_MAX_TRIGGER_ID_LENGTH = 64
_PRIVATE_DB_FILE_MODE = 0o600

type _TriggerKind = Literal["direct", "reactive"]

# Only reactive source types whose dedupe keys do NOT hash trigger_id can be safely re-keyed on legacy collision.
_REKEYABLE_REACTIVE_SOURCE_TYPES = frozenset({"external_event", "room_message", "thread_tag"})
_REACTIVE_CHILD_TABLES = (
    "room_cursors",
    "thread_checkpoints",
    "trigger_firings",
    "trigger_thread_keys",
    "github_pr_checkpoints",
    "script_check_checkpoints",
    "trigger_health_notices",
)


class TriggerRegistryError(RuntimeError):
    """Base error raised when the shared SQLite trigger registry cannot be read or updated."""


class _SerializedLegacyTriggerRecords(BaseModel):
    """Legacy JSON on-disk direct trigger records payload."""

    model_config = ConfigDict(extra="forbid")

    version: int = _LEGACY_EXTERNAL_TRIGGER_RECORDS_VERSION
    triggers: dict[str, ExternalTriggerRecord] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_record_keys(self) -> _SerializedLegacyTriggerRecords:
        """Keep map keys and embedded trigger IDs aligned."""
        if self.version != _LEGACY_EXTERNAL_TRIGGER_RECORDS_VERSION:
            msg = "unsupported external trigger store version"
            raise ValueError(msg)
        for trigger_id, record in self.triggers.items():
            if trigger_id != record.trigger_id:
                msg = "external trigger record key does not match trigger_id"
                raise ValueError(msg)
        return self


# Adding tables, triggers, or indexes requires bumping _TRIGGER_REGISTRY_SCHEMA_VERSION.
_SCHEMA_STATEMENTS: tuple[str, ...] = (
    "CREATE TABLE IF NOT EXISTS schema_version (version INTEGER PRIMARY KEY)",
    "CREATE TABLE IF NOT EXISTS trigger_ids ("
    "trigger_id TEXT PRIMARY KEY, kind TEXT NOT NULL CHECK (kind IN ('direct', 'reactive')))",
    "CREATE TABLE IF NOT EXISTS direct_triggers ("
    "trigger_id TEXT PRIMARY KEY REFERENCES trigger_ids(trigger_id) ON DELETE CASCADE, "
    "owner_user_id TEXT NOT NULL, delivery_mode TEXT NOT NULL, enabled INTEGER NOT NULL, "
    "expires_at INTEGER, record_json TEXT NOT NULL)",
    "CREATE TABLE IF NOT EXISTS retired_replay_scopes (replay_scope TEXT PRIMARY KEY)",
    "CREATE TABLE IF NOT EXISTS reactive_triggers ("
    "trigger_id TEXT PRIMARY KEY, rule_uid TEXT NOT NULL, owner_user_id TEXT NOT NULL, "
    "source_type TEXT NOT NULL, source_room_id TEXT, source_id TEXT, "
    "enabled INTEGER NOT NULL DEFAULT 1, disabled_reason TEXT, once INTEGER NOT NULL DEFAULT 0, "
    "expires_at REAL, max_fires_per_hour INTEGER NOT NULL, cooldown_seconds INTEGER NOT NULL DEFAULT 0, "
    "fire_count INTEGER NOT NULL DEFAULT 0, last_fired_at REAL, spec_json TEXT NOT NULL, "
    "created_at REAL NOT NULL, updated_at REAL NOT NULL)",
    "CREATE TRIGGER IF NOT EXISTS trg_reactive_triggers_delete_id AFTER DELETE ON reactive_triggers "
    "BEGIN DELETE FROM trigger_ids WHERE trigger_id = OLD.trigger_id AND kind = 'reactive'; END",
    "CREATE TABLE IF NOT EXISTS room_cursors ("
    "trigger_id TEXT PRIMARY KEY REFERENCES reactive_triggers(trigger_id) ON DELETE CASCADE, "
    "created_ts INTEGER NOT NULL, logical_event_id TEXT NOT NULL, updated_at REAL NOT NULL)",
    "CREATE TABLE IF NOT EXISTS thread_checkpoints ("
    "trigger_id TEXT PRIMARY KEY REFERENCES reactive_triggers(trigger_id) ON DELETE CASCADE, "
    "tag_present INTEGER NOT NULL, state_event_id TEXT, updated_at REAL NOT NULL)",
    "CREATE TABLE IF NOT EXISTS trigger_firings ("
    "id INTEGER PRIMARY KEY AUTOINCREMENT, "
    "trigger_id TEXT NOT NULL REFERENCES reactive_triggers(trigger_id) ON DELETE CASCADE, "
    "rule_uid TEXT NOT NULL, dedupe_key TEXT NOT NULL, status TEXT NOT NULL, event_json TEXT NOT NULL, "
    "triage_reason TEXT, matrix_event_id TEXT, attempt_count INTEGER NOT NULL DEFAULT 0, "
    "next_retry_at REAL, error_message TEXT, claimed_at REAL, created_at REAL NOT NULL, "
    "updated_at REAL NOT NULL, UNIQUE(trigger_id, dedupe_key))",
    "CREATE TABLE IF NOT EXISTS trigger_thread_keys ("
    "trigger_id TEXT NOT NULL REFERENCES reactive_triggers(trigger_id) ON DELETE CASCADE, "
    "thread_key TEXT NOT NULL, thread_root_id TEXT NOT NULL, updated_at REAL NOT NULL, "
    "PRIMARY KEY (trigger_id, thread_key))",
    "CREATE TABLE IF NOT EXISTS github_pr_checkpoints (trigger_id TEXT PRIMARY KEY "
    "REFERENCES reactive_triggers(trigger_id) ON DELETE CASCADE, pr_state TEXT NOT NULL DEFAULT 'open', "
    "seeded INTEGER NOT NULL DEFAULT 0, next_poll_at REAL, checkpoint_json TEXT NOT NULL, updated_at REAL NOT NULL)",
    "CREATE TABLE IF NOT EXISTS script_check_checkpoints (trigger_id TEXT PRIMARY KEY "
    "REFERENCES reactive_triggers(trigger_id) ON DELETE CASCADE, revision INTEGER NOT NULL DEFAULT 1, "
    "source_utf8 TEXT NOT NULL, identity_json TEXT NOT NULL, state_json TEXT NOT NULL, next_poll_at REAL, "
    "consecutive_errors INTEGER NOT NULL DEFAULT 0, last_error_code TEXT, last_error_message TEXT, "
    "active_error_streak_id TEXT, last_run_at REAL, updated_at REAL NOT NULL)",
    "CREATE TABLE IF NOT EXISTS trigger_health_notices ("
    "id INTEGER PRIMARY KEY AUTOINCREMENT, "
    "trigger_id TEXT NOT NULL REFERENCES reactive_triggers(trigger_id) ON DELETE CASCADE, "
    "rule_uid TEXT NOT NULL, streak_id TEXT NOT NULL, error_code TEXT NOT NULL, error_message TEXT, "
    "failure_sent_at REAL, recovered_at REAL, attempt_count INTEGER NOT NULL DEFAULT 0, next_retry_at REAL, "
    "created_at REAL NOT NULL, updated_at REAL NOT NULL, UNIQUE(trigger_id, streak_id))",
    "CREATE TABLE IF NOT EXISTS applied_migrations (name TEXT PRIMARY KEY, applied_at REAL NOT NULL)",
    "CREATE INDEX IF NOT EXISTS idx_direct_triggers_owner ON direct_triggers(owner_user_id)",
    "CREATE INDEX IF NOT EXISTS idx_direct_triggers_expires "
    "ON direct_triggers(expires_at) WHERE expires_at IS NOT NULL",
    "CREATE INDEX IF NOT EXISTS idx_trigger_health_notices_due ON trigger_health_notices(next_retry_at, id)",
    "CREATE INDEX IF NOT EXISTS idx_reactive_triggers_owner ON reactive_triggers(owner_user_id)",
    "CREATE INDEX IF NOT EXISTS idx_reactive_triggers_source_type ON reactive_triggers(source_type, enabled)",
    "CREATE INDEX IF NOT EXISTS idx_reactive_triggers_source_room ON reactive_triggers(source_room_id)",
    "CREATE INDEX IF NOT EXISTS idx_reactive_triggers_source_id ON reactive_triggers(source_id)",
    "CREATE INDEX IF NOT EXISTS idx_trigger_firings_due ON trigger_firings(status, next_retry_at, id)",
    "CREATE INDEX IF NOT EXISTS idx_trigger_firings_hourly "
    "ON trigger_firings(trigger_id, status, claimed_at, updated_at)",
    "CREATE INDEX IF NOT EXISTS idx_trigger_firings_updated ON trigger_firings(updated_at)",
    "CREATE INDEX IF NOT EXISTS idx_trigger_thread_keys_updated ON trigger_thread_keys(updated_at)",
    "CREATE INDEX IF NOT EXISTS idx_github_pr_checkpoints_due ON github_pr_checkpoints(next_poll_at)",
    "CREATE INDEX IF NOT EXISTS idx_script_check_checkpoints_due ON script_check_checkpoints(next_poll_at)",
)


def trigger_registry_db_path(control_state_root: Path) -> Path:
    """Return the shared trigger registry SQLite path without opening it."""
    return control_state_root / _TRIGGER_REGISTRY_DB_FILENAME


def legacy_external_triggers_path(control_state_root: Path) -> Path:
    """Return the legacy JSON direct-trigger store path."""
    return control_state_root / _LEGACY_EXTERNAL_TRIGGERS_DIR / _LEGACY_EXTERNAL_TRIGGERS_FILENAME


def external_trigger_replay_store(control_state_root: Path) -> DeliveryReplayStore:
    """Return the replay store for external trigger deliveries, including the shared file older releases wrote."""
    state_dir = control_state_root / _LEGACY_EXTERNAL_TRIGGERS_DIR
    return DeliveryReplayStore(root=state_dir / "replay", legacy_shared_file=state_dir / "replay.json")


def _legacy_file_present(path: Path) -> bool:
    """Return whether ``path`` exists, treating only ``FileNotFoundError`` as absent."""
    try:
        path.stat()
    except FileNotFoundError:
        return False
    return True


def _tighten_private_file_mode(path: Path) -> bool:
    """Restrict an existing regular file to ``0o600`` without touching ``0o600`` files; return whether it existed."""
    try:
        file_stat = path.stat()
    except FileNotFoundError:
        return False
    if stat.S_ISREG(file_stat.st_mode) and stat.S_IMODE(file_stat.st_mode) != _PRIVATE_DB_FILE_MODE:
        path.chmod(_PRIVATE_DB_FILE_MODE)
    return True


def _ensure_private_db_file(db_path: Path) -> None:
    """Ensure ``db_path`` exists with mode ``0o600`` before SQLite opens it, tightening permissive files/sidecars."""
    if os.name == "nt":
        return
    if not _tighten_private_file_mode(db_path):
        flags = os.O_CREAT | os.O_RDWR | getattr(os, "O_NOFOLLOW", 0)
        fd = os.open(db_path, flags, _PRIVATE_DB_FILE_MODE)
        try:
            if stat.S_IMODE(os.fstat(fd).st_mode) != _PRIVATE_DB_FILE_MODE:
                os.fchmod(fd, _PRIVATE_DB_FILE_MODE)
        finally:
            os.close(fd)
    for suffix in ("-wal", "-shm", "-journal"):
        _tighten_private_file_mode(db_path.with_name(f"{db_path.name}{suffix}"))


def connect_trigger_registry(db_path: Path) -> sqlite3.Connection:
    """Open one configured SQLite connection to the shared trigger registry."""
    _ensure_private_db_file(db_path)
    conn = sqlite3.connect(db_path, timeout=10.0, isolation_level=None)
    try:
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA busy_timeout = 10000")
        conn.execute("PRAGMA foreign_keys = ON")
    except BaseException:
        conn.close()
        raise
    return conn


def connect_trigger_registry_readonly(db_path: Path, *, timeout: float = 5.0) -> sqlite3.Connection:
    """Open one read-only SQLite connection to the shared trigger registry."""
    conn = sqlite3.connect(f"{db_path.resolve().as_uri()}?mode=ro", uri=True, timeout=timeout)
    try:
        conn.row_factory = sqlite3.Row
        conn.execute(f"PRAGMA busy_timeout = {int(timeout * 1000)}")
    except BaseException:
        conn.close()
        raise
    return conn


def table_exists(conn: sqlite3.Connection, table_name: str) -> bool:
    """Return whether ``table_name`` exists in the connected SQLite database."""
    return (
        conn.execute("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?", (table_name,)).fetchone()
        is not None
    )


def has_applied_migration(conn: sqlite3.Connection, name: str) -> bool:
    """Return whether ``applied_migrations`` exists and contains ``name``."""
    stripped = name.strip()
    return (
        bool(stripped)
        and table_exists(conn, "applied_migrations")
        and conn.execute("SELECT 1 FROM applied_migrations WHERE name = ?", (stripped,)).fetchone() is not None
    )


def _read_schema_version(conn: sqlite3.Connection) -> int | None:
    if not table_exists(conn, "schema_version"):
        return None
    row = conn.execute("SELECT version FROM schema_version LIMIT 1").fetchone()
    if row is None:
        return None
    version = int(row["version"])
    if version < 1 or version > _TRIGGER_REGISTRY_SCHEMA_VERSION:
        msg = f"Unsupported reactive triggers schema version: {row['version']}"
        raise TriggerRegistryError(msg)
    return version


def _apply_schema_upgrade(conn: sqlite3.Connection) -> None:
    version = _read_schema_version(conn)
    if version == _TRIGGER_REGISTRY_SCHEMA_VERSION:
        return
    if version in (4, 5):
        cols = {row["name"] for row in conn.execute("PRAGMA table_info(script_check_checkpoints)").fetchall()}
        if version == 4 and "last_error_message" not in cols:
            conn.execute("ALTER TABLE script_check_checkpoints ADD COLUMN last_error_message TEXT")
        if "active_error_streak_id" not in cols:
            conn.execute("ALTER TABLE script_check_checkpoints ADD COLUMN active_error_streak_id TEXT")
    for stmt in _SCHEMA_STATEMENTS:
        conn.execute(stmt)
    if version is not None and version < _TRIGGER_REGISTRY_SCHEMA_VERSION:
        # LEGACY_COMPAT: Backfill pre-v7 reactive_triggers IDs into trigger_ids.
        # Legacy format: reactive_triggers.db schema v1..v6 without trigger_ids / direct_triggers tables.
        # Last legacy release: pre-unification release; replacement: schema v7 trigger_ids reservation table.
        # Handling: Idempotently reserve existing reactive trigger_ids during v1..v6 -> v7 upgrade.
        # Coverage: tests/test_reactive_triggers_store.py::test_schema_v1_migrates_to_v2_preserving_rows_and_rejects_unknown_version.
        conn.execute(
            "INSERT OR IGNORE INTO trigger_ids (trigger_id, kind) SELECT trigger_id, 'reactive' FROM reactive_triggers",
        )
    conn.execute("DELETE FROM schema_version")
    conn.execute("INSERT INTO schema_version (version) VALUES (?)", (_TRIGGER_REGISTRY_SCHEMA_VERSION,))


def ensure_trigger_registry_schema(control_state_root: Path) -> Path:
    """Initialize or upgrade the SQLite trigger registry schema without reading legacy direct JSON."""
    db_path = trigger_registry_db_path(control_state_root)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with closing(connect_trigger_registry(db_path)) as conn:
            try:
                ensure_delete_journal(conn, timeout_seconds=10.0)
            except sqlite3.OperationalError as exc:
                msg = (
                    f"Could not open {db_path} in DELETE journal mode. "
                    "Stop older processes still holding the database open in WAL mode and retry; "
                    "do not manually delete the -wal or -shm files."
                )
                raise TriggerRegistryError(msg) from exc
            needs_upgrade = _read_schema_version(conn) != _TRIGGER_REGISTRY_SCHEMA_VERSION
        if needs_upgrade:
            with closing(connect_trigger_registry(db_path)) as conn, begun(conn, write=True):
                _apply_schema_upgrade(conn)
    except TriggerRegistryError:
        raise
    except (sqlite3.Error, OSError) as exc:
        msg = f"Failed to initialize reactive triggers database at {db_path}: {exc}"
        raise TriggerRegistryError(msg) from exc
    return db_path


def ensure_direct_trigger_store_ready(control_state_root: Path) -> Path:
    """Ensure schema v7 and strictly import any legacy direct-trigger JSON file."""
    db_path = ensure_trigger_registry_schema(control_state_root)
    import_legacy_external_triggers(control_state_root, db_path)
    return db_path


def migrate_legacy_external_triggers_if_present(runtime_paths: RuntimePaths, *, best_effort: bool = False) -> int:
    """Run the one-time legacy ``external_triggers/triggers.json`` import if present."""
    root = runtime_paths.control_state_root
    if root is None:
        return 0
    legacy_path = legacy_external_triggers_path(root)
    try:
        if not _legacy_file_present(legacy_path):
            return 0
    except OSError as exc:
        if best_effort:
            logger.exception(
                "Failed to inspect legacy external triggers JSON; direct triggers will fail closed until repaired",
                legacy_path=str(legacy_path),
            )
            return 0
        msg = "invalid external trigger store"
        raise TriggerRegistryError(msg) from exc
    return import_legacy_external_triggers(root, ensure_trigger_registry_schema(root), best_effort=best_effort)


def read_legacy_external_triggers_readonly(path: Path) -> list[ExternalTriggerRecord]:
    """Read and validate records from a legacy ``triggers.json`` file without mutating disk."""
    try:
        parsed = _SerializedLegacyTriggerRecords.model_validate(json.loads(path.read_text(encoding="utf-8")))
    except FileNotFoundError:
        return []
    except (OSError, json.JSONDecodeError, ValidationError, ValueError) as exc:
        msg = "invalid external trigger store"
        raise TriggerRegistryError(msg) from exc
    return list(parsed.triggers.values())


def allocate_non_colliding_reactive_id(
    conn: sqlite3.Connection,
    base_id: str,
    *,
    reserved_ids: Collection[str] = (),
) -> str:
    """Return a deterministic reactive trigger ID free in ``trigger_ids`` and ``reserved_ids``."""
    for idx in range(1, 10_000):
        suffix = "_reactive" if idx == 1 else f"_reactive_{idx}"
        candidate = f"{base_id[: _MAX_TRIGGER_ID_LENGTH - len(suffix)]}{suffix}"
        if (
            candidate not in reserved_ids
            and conn.execute("SELECT 1 FROM trigger_ids WHERE trigger_id = ?", (candidate,)).fetchone() is None
        ):
            return candidate
    msg = f"Could not allocate non-colliding reactive trigger ID for {base_id}"
    raise TriggerRegistryError(msg)


def _rekey_reactive_trigger(conn: sqlite3.Connection, old_id: str, spec_json: str, new_id: str) -> None:
    try:
        spec = json.loads(spec_json)
    except json.JSONDecodeError as exc:
        msg = f"Cannot re-key colliding reactive trigger '{old_id}' with unreadable spec_json"
        raise TriggerRegistryError(msg) from exc
    if not isinstance(spec, dict):
        msg = f"Cannot re-key colliding reactive trigger '{old_id}' with invalid spec_json"
        raise TriggerRegistryError(msg)
    spec["trigger_id"] = new_id
    reserve_trigger_id(conn, new_id, kind="reactive")
    conn.execute(
        "INSERT INTO reactive_triggers "
        "(trigger_id, rule_uid, owner_user_id, source_type, source_room_id, source_id, enabled, disabled_reason, "
        "once, expires_at, max_fires_per_hour, cooldown_seconds, fire_count, last_fired_at, spec_json, created_at, updated_at) "
        "SELECT ?, rule_uid, owner_user_id, source_type, source_room_id, source_id, enabled, disabled_reason, "
        "once, expires_at, max_fires_per_hour, cooldown_seconds, fire_count, last_fired_at, ?, created_at, updated_at "
        "FROM reactive_triggers WHERE trigger_id = ?",
        (new_id, json.dumps(spec), old_id),
    )
    for table in _REACTIVE_CHILD_TABLES:
        conn.execute(f"UPDATE {table} SET trigger_id = ? WHERE trigger_id = ?", (new_id, old_id))  # noqa: S608
    # Removing the old parent fires trg_reactive_triggers_delete_id to release old_id in trigger_ids.
    conn.execute("DELETE FROM reactive_triggers WHERE trigger_id = ?", (old_id,))


def _insert_legacy_external_triggers(
    conn: sqlite3.Connection,
    records: list[ExternalTriggerRecord],
    *,
    now: float,
) -> tuple[bool, int, frozenset[str], list[str]]:
    claimed = conn.execute(
        "INSERT INTO applied_migrations (name, applied_at) VALUES (?, ?) ON CONFLICT(name) DO NOTHING",
        (LEGACY_EXTERNAL_TRIGGERS_MIGRATION_NAME, now),
    )
    if claimed.rowcount == 0:
        return False, 0, frozenset(), []
    now_sec = int(now)
    active_records: list[ExternalTriggerRecord] = []
    expired_scopes: list[str] = []
    for record in records:
        if is_expired_single_use_direct_trigger(record, now=now_sec):
            expired_scopes.append(direct_replay_scope(record))
        else:
            active_records.append(record)
    if expired_scopes:
        queue_retired_replay_scopes(conn, expired_scopes)
    incoming_ids = {r.trigger_id for r in active_records}
    for record in active_records:
        existing = conn.execute("SELECT kind FROM trigger_ids WHERE trigger_id = ?", (record.trigger_id,)).fetchone()
        if existing is not None:
            if str(existing["kind"]) != "reactive":
                msg = f"Legacy external trigger '{record.trigger_id}' collides with existing direct trigger"
                raise TriggerRegistryError(msg)
            row = conn.execute(
                "SELECT source_type, spec_json FROM reactive_triggers WHERE trigger_id = ?",
                (record.trigger_id,),
            ).fetchone()
            if row is None or str(row["source_type"]) not in _REKEYABLE_REACTIVE_SOURCE_TYPES:
                source_type = "unknown" if row is None else str(row["source_type"])
                msg = (
                    f"Legacy external trigger '{record.trigger_id}' collides with existing {source_type} "
                    "reactive trigger whose dedupe keys depend on trigger_id"
                )
                raise TriggerRegistryError(msg)
            new_reactive_id = allocate_non_colliding_reactive_id(conn, record.trigger_id, reserved_ids=incoming_ids)
            _rekey_reactive_trigger(conn, record.trigger_id, str(row["spec_json"]), new_reactive_id)
            logger.warning(
                "Re-keyed colliding reactive trigger during legacy external trigger JSON import",
                old_trigger_id=record.trigger_id,
                new_trigger_id=new_reactive_id,
                source_type=str(row["source_type"]),
            )
        insert_direct_trigger_row(conn, record)
    live_scopes = frozenset(direct_replay_scope(record) for record in active_records)
    return True, len(active_records), live_scopes, expired_scopes


# LEGACY_COMPAT: One-time migration of `<control_state>/external_triggers/triggers.json` into SQLite.
# Legacy format: `triggers.json` with `{"version": 1, "triggers": {<id>: ExternalTriggerRecord}}`.
# Last legacy release: pre-unification release; replacement: `reactive_triggers.db` (`trigger_ids` + `direct_triggers`).
# Handling: Atomically import into SQLite once under marker `external_triggers_json_v1`, re-keying safe colliding
#   reactive rules (such as legacy Slack watches) to preserve webhook URLs and reactive history, failing closed on
#   corrupt JSON or un-rekeyable collisions, reconciling orphaned pre-upgrade replay files, and archiving
#   `triggers.json` -> `triggers.json.migrated` only after commit.
# Coverage: tests/test_external_trigger_store.py::test_legacy_json_import_preserves_state_and_is_idempotent.
def import_legacy_external_triggers(
    control_state_root: Path,
    db_path: Path,
    *,
    best_effort: bool = False,
) -> int:
    """Import ``triggers.json`` into SQLite once; when ``best_effort=True`` log errors instead of raising."""
    legacy_path = legacy_external_triggers_path(control_state_root)
    replay_store = external_trigger_replay_store(control_state_root)
    try:
        if not _legacy_file_present(legacy_path):
            return 0
        with closing(connect_trigger_registry(db_path)) as conn:
            already_migrated = has_applied_migration(conn, LEGACY_EXTERNAL_TRIGGERS_MIGRATION_NAME)
        if already_migrated:
            _archive_legacy_external_triggers_file(legacy_path)
            return 0
        records = read_legacy_external_triggers_readonly(legacy_path)
        if not _legacy_file_present(legacy_path):
            return 0
        # Snapshot pre-migration replay stems before committing so post-commit pruning can never delete
        # scopes created by triggers inserted concurrently after this migration commits.
        try:
            candidate_stems: set[str] | None = replay_store.snapshot_scope_stems()
        except (DeliveryReplayStoreError, OSError):
            logger.warning(
                "Could not inspect legacy replay store before triggers.json migration; skipping orphan replay cleanup",
                legacy_path=str(legacy_path),
                exc_info=True,
            )
            candidate_stems = None
        with closing(connect_trigger_registry(db_path)) as conn, begun(conn, write=True):
            claimed, imported, live_scopes, expired_scopes = _insert_legacy_external_triggers(
                conn,
                records,
                now=time.time(),
            )
    except (TriggerRegistryError, sqlite3.Error, OSError) as exc:
        if best_effort:
            logger.exception(
                "Failed to migrate legacy external triggers JSON; direct triggers will fail closed until repaired",
                legacy_path=str(legacy_path),
            )
            return 0
        if isinstance(exc, TriggerRegistryError):
            raise
        msg = "invalid external trigger store"
        raise TriggerRegistryError(msg) from exc
    if claimed and candidate_stems is not None:
        _reconcile_legacy_replay_scopes(
            replay_store,
            db_path=db_path,
            legacy_path=legacy_path,
            live_scopes=live_scopes,
            candidate_stems=candidate_stems,
            expired_scopes=expired_scopes,
        )
    _archive_legacy_external_triggers_file(legacy_path)
    return imported


def _reconcile_legacy_replay_scopes(
    replay_store: DeliveryReplayStore,
    *,
    db_path: Path,
    legacy_path: Path,
    live_scopes: frozenset[str],
    candidate_stems: set[str],
    expired_scopes: list[str],
) -> None:
    try:
        replay_store.prune_unreferenced_scopes(live_scopes, candidate_stems=candidate_stems)
    except DeliveryReplayStoreError:
        logger.warning(
            "Migrated legacy external triggers JSON into SQLite, but pruning orphaned replay scopes failed",
            legacy_path=str(legacy_path),
            exc_info=True,
        )
        return
    if expired_scopes:
        try:
            with closing(connect_trigger_registry(db_path)) as conn, begun(conn, write=True):
                ack_retired_replay_scopes(conn, expired_scopes)
        except (TriggerRegistryError, sqlite3.Error, OSError):
            logger.warning(
                "Pruned expired legacy replay scopes, but acknowledging queue rows failed; will retry on next write",
                legacy_path=str(legacy_path),
                exc_info=True,
            )


def _archive_legacy_external_triggers_file(legacy_path: Path) -> None:
    try:
        legacy_path.replace(legacy_path.with_name(_LEGACY_EXTERNAL_TRIGGERS_MIGRATED_FILENAME))
    except FileNotFoundError:
        return
    except OSError:
        logger.warning(
            "Migrated legacy external triggers JSON into SQLite, but archiving failed; will retry on next startup",
            legacy_path=str(legacy_path),
            exc_info=True,
        )


def reserve_trigger_id(
    conn: sqlite3.Connection,
    trigger_id: str,
    *,
    kind: _TriggerKind,
    or_ignore: bool = False,
) -> bool:
    """Reserve one trigger ID in ``trigger_ids`` for ``kind``."""
    verb = "INSERT OR IGNORE" if or_ignore else "INSERT"
    return conn.execute(f"{verb} INTO trigger_ids (trigger_id, kind) VALUES (?, ?)", (trigger_id, kind)).rowcount == 1


def _direct_trigger_values(record: ExternalTriggerRecord) -> tuple[object, ...]:
    return (
        record.owner_user_id,
        record.delivery_mode,
        int(record.enabled),
        record.expires_at,
        record.model_dump_json(),
    )


def insert_direct_trigger_row(conn: sqlite3.Connection, record: ExternalTriggerRecord) -> None:
    """Reserve ``record.trigger_id`` and insert one row into ``direct_triggers``."""
    reserve_trigger_id(conn, record.trigger_id, kind="direct")
    conn.execute(
        "INSERT INTO direct_triggers "
        "(trigger_id, owner_user_id, delivery_mode, enabled, expires_at, record_json) "
        "VALUES (?, ?, ?, ?, ?, ?)",
        (record.trigger_id, *_direct_trigger_values(record)),
    )


def update_direct_trigger_row(conn: sqlite3.Connection, record: ExternalTriggerRecord) -> bool:
    """Update an existing direct trigger row in ``direct_triggers``."""
    return (
        conn.execute(
            "UPDATE direct_triggers SET owner_user_id=?, delivery_mode=?, enabled=?, expires_at=?, record_json=? "
            "WHERE trigger_id=?",
            (*_direct_trigger_values(record), record.trigger_id),
        ).rowcount
        > 0
    )


def delete_direct_trigger_row(conn: sqlite3.Connection, trigger_id: str) -> bool:
    """Delete one direct trigger from ``trigger_ids`` (cascading into ``direct_triggers``)."""
    return conn.execute("DELETE FROM trigger_ids WHERE trigger_id = ? AND kind = 'direct'", (trigger_id,)).rowcount > 0


def _direct_trigger_from_row(row: sqlite3.Row) -> ExternalTriggerRecord:
    try:
        record = ExternalTriggerRecord.model_validate_json(row["record_json"])
    except (TypeError, ValueError, ValidationError) as exc:
        msg = "invalid external trigger store"
        raise TriggerRegistryError(msg) from exc
    if record.trigger_id != str(row["trigger_id"]):
        msg = "invalid external trigger store"
        raise TriggerRegistryError(msg)
    return record


def select_direct_trigger_row(conn: sqlite3.Connection, trigger_id: str) -> ExternalTriggerRecord | None:
    """Fetch one direct trigger record by ID."""
    row = conn.execute(
        "SELECT trigger_id, record_json FROM direct_triggers WHERE trigger_id = ?",
        (trigger_id,),
    ).fetchone()
    return None if row is None else _direct_trigger_from_row(row)


def list_direct_trigger_rows(
    conn: sqlite3.Connection,
    *,
    owner_user_id: str | None = None,
    only_active_at: int | None = None,
) -> list[ExternalTriggerRecord]:
    """List direct trigger records, optionally filtered by owner or active status at ``only_active_at``."""
    clauses: list[str] = []
    params: list[object] = []
    if owner_user_id is not None:
        clauses.append("owner_user_id = ?")
        params.append(owner_user_id)
    if only_active_at is not None:
        clauses.append("enabled = 1 AND (expires_at IS NULL OR expires_at > ?)")
        params.append(only_active_at)
    where = f" WHERE {' AND '.join(clauses)}" if clauses else ""
    rows = conn.execute(
        f"SELECT trigger_id, record_json FROM direct_triggers{where} ORDER BY trigger_id",  # noqa: S608
        params,
    ).fetchall()
    return [_direct_trigger_from_row(row) for row in rows]


def delete_expired_single_use_direct_triggers(
    conn: sqlite3.Connection,
    *,
    now: int,
    trigger_id: str | None = None,
) -> None:
    """Delete expired single-use direct trigger(s) and durably queue their obsolete replay scopes."""
    sql = (
        "SELECT trigger_id, record_json FROM direct_triggers "
        "WHERE delivery_mode = 'single_use' AND expires_at IS NOT NULL AND expires_at <= ?"
    )
    params: tuple[object, ...] = (now,)
    if trigger_id is not None:
        sql += " AND trigger_id = ?"
        params = (now, trigger_id)
    rows = conn.execute(sql, params).fetchall()
    if not rows:
        return
    scopes = [direct_replay_scope(_direct_trigger_from_row(row)) for row in rows]
    conn.executemany(
        "DELETE FROM trigger_ids WHERE trigger_id = ? AND kind = 'direct'",
        [(str(row["trigger_id"]),) for row in rows],
    )
    queue_retired_replay_scopes(conn, scopes)


def queue_retired_replay_scopes(conn: sqlite3.Connection, scopes: Iterable[str]) -> None:
    """Persist retired direct-trigger replay scopes for restart-safe post-commit file cleanup."""
    conn.executemany("INSERT OR IGNORE INTO retired_replay_scopes (replay_scope) VALUES (?)", [(s,) for s in scopes])


def list_retired_replay_scopes(conn: sqlite3.Connection) -> list[str]:
    """Return all queued retired direct-trigger replay scopes awaiting file deletion."""
    rows = conn.execute("SELECT replay_scope FROM retired_replay_scopes ORDER BY replay_scope").fetchall()
    return [str(row["replay_scope"]) for row in rows]


def ack_retired_replay_scopes(conn: sqlite3.Connection, scopes: Iterable[str]) -> None:
    """Remove retired replay scopes after their on-disk replay files have been deleted."""
    conn.executemany("DELETE FROM retired_replay_scopes WHERE replay_scope = ?", [(s,) for s in scopes])
