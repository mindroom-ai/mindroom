"""Shared SQLite trigger registry for direct (external) and reactive triggers."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import time
from collections.abc import Iterable
from contextlib import closing
from typing import TYPE_CHECKING, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, ValidationError, ValidationInfo, field_validator, model_validator

from mindroom.config.triggers import normalize_ed25519_public_key
from mindroom.config.validation import non_empty_stripped
from mindroom.logging_config import get_logger
from mindroom.matrix.identity import MatrixID
from mindroom.sqlite_utils import begun, ensure_delete_journal

if TYPE_CHECKING:
    from pathlib import Path

    from mindroom.constants import RuntimePaths

logger = get_logger(__name__)

__TRIGGER_REGISTRY_SCHEMA_VERSION = 7
_TRIGGER_REGISTRY_DB_FILENAME = "reactive_triggers.db"
LEGACY_EXTERNAL_TRIGGERS_DIR = "external_triggers"
_LEGACY_EXTERNAL_TRIGGERS_FILENAME = "triggers.json"
_LEGACY_EXTERNAL_TRIGGERS_MIGRATED_FILENAME = "triggers.json.migrated"
LEGACY_EXTERNAL_TRIGGERS_MIGRATION_NAME = "external_triggers_json_v1"
_LEGACY_EXTERNAL_TRIGGER_RECORDS_VERSION = 1

TRIGGER_ID_PATTERN = r"^[a-zA-Z0-9_-]+$"
MIN_HEARTBEAT_INTERVAL_SECONDS = 30
MAX_HEARTBEAT_INTERVAL_SECONDS = 7 * 86400

type _TriggerKind = Literal["direct", "reactive"]


class TriggerRegistryError(RuntimeError):
    """Base error raised when the shared SQLite trigger registry cannot be read or updated."""


class TriggerTargetPlacement(BaseModel):
    """Shared Matrix room, thread, and entity target placement for direct and reactive triggers."""

    model_config = ConfigDict(extra="forbid")

    room_id: str = Field(description="Configured room key, that room's full alias, or Matrix room ID")
    thread_id: str | None = Field(default=None, description="Optional Matrix thread event ID")
    agent: str = Field(description="Agent or team name to mention")
    new_thread: bool = Field(default=False, description="Whether the trigger starts a new thread")
    reopen_on_fire: bool = Field(
        default=False,
        description="Whether to clear the resolved tag on the targeted thread before delivery",
    )

    @field_validator("room_id", "agent")
    @classmethod
    def validate_required_text(cls, value: str, info: ValidationInfo) -> str:
        """Reject empty room_id or agent values."""
        return non_empty_stripped(value, field_name=str(info.field_name))

    @field_validator("thread_id")
    @classmethod
    def validate_thread_id(cls, value: str | None) -> str | None:
        """Reject empty thread IDs."""
        if value is None:
            return None
        return non_empty_stripped(value, field_name="thread_id")

    @model_validator(mode="after")
    def validate_thread_placement(self) -> Self:
        """Reject conflicting thread placement modes."""
        if self.new_thread and self.thread_id is not None:
            msg = "thread_id and new_thread are mutually exclusive"
            raise ValueError(msg)
        return self


class ExternalTriggerTarget(TriggerTargetPlacement):
    """Immutable target placement for one direct external trigger."""

    model_config = ConfigDict(extra="forbid", frozen=True)


def public_key_fingerprint_from_bytes(public_key_bytes: bytes) -> str:
    """Return the stable SHA-256 fingerprint for raw 32-byte Ed25519 key material."""
    return f"sha256:{hashlib.sha256(public_key_bytes).hexdigest()}"


def normalize_trigger_public_key(public_key: str) -> tuple[str, bytes]:
    """Normalize one Ed25519 public key to canonical base64 and raw 32 bytes."""
    normalized_input = non_empty_stripped(public_key, field_name="public_key")
    return normalize_ed25519_public_key(normalized_input)


def _public_key_fingerprint(public_key: str) -> str:
    _normalized, public_key_bytes = normalize_trigger_public_key(public_key)
    return public_key_fingerprint_from_bytes(public_key_bytes)


class ExternalTriggerRecord(BaseModel):
    """Durable direct trigger record owned by one Matrix user."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    trigger_id: str = Field(pattern=TRIGGER_ID_PATTERN)
    uid: str
    version: int = Field(ge=1)
    auth_epoch: int = Field(ge=1)
    enabled: bool
    description: str = ""
    owner_user_id: str
    created_by_agent_name: str
    created_in_room_id: str
    created_in_thread_id: str | None = None
    target: ExternalTriggerTarget
    auth: Literal["ed25519", "capability"] = "ed25519"
    key_id: str | None = None
    public_key: str | None = None
    public_key_fingerprint: str | None = None
    capability_token_hash: str | None = Field(default=None, pattern=r"^[a-f0-9]{64}$")
    delivery_mode: Literal["reusable", "single_use"] = "reusable"
    allowed_kinds: tuple[str, ...] = ()
    replay_window_seconds: int = Field(ge=30, le=3600)
    max_body_bytes: int = Field(ge=1024, le=262144)
    created_at: int
    updated_at: int
    last_fired_at: int | None = None
    # LEGACY_COMPAT: Callback records without expiry.
    # Legacy format: triggers.json callback records omit expires_at.
    # Last legacy release: v2026.11.785 at implementation; the TTL release first writes expires_at.
    # Handling: Missing expiry defaults to None, leaving legacy callbacks usable until consumed or deleted.
    # Coverage: tests/test_external_trigger_store.py::test_legacy_record_without_activity_fields_loads
    expires_at: int | None = Field(default=None, strict=True, gt=0)
    # LEGACY_COMPAT: Trigger records without heartbeat fields.
    # Legacy format: triggers.json records omit the interval and both heartbeat timestamps.
    # Last legacy release: v2026.11.720 at implementation; the heartbeat release first writes the added fields.
    # Handling: Missing fields default to None, leaving existing triggers unarmed.
    # Coverage: tests/test_external_trigger_store.py::test_legacy_record_without_activity_fields_loads
    heartbeat_interval_seconds: int | None = Field(
        default=None,
        strict=True,
        ge=MIN_HEARTBEAT_INTERVAL_SECONDS,
        le=MAX_HEARTBEAT_INTERVAL_SECONDS,
    )
    last_heartbeat_at: int | None = None
    heartbeat_alerted_at: int | None = None

    @field_validator("owner_user_id")
    @classmethod
    def validate_owner_user_id(cls, value: str) -> str:
        """Require a valid Matrix user ID."""
        owner_user_id = non_empty_stripped(value, field_name="owner_user_id")
        MatrixID.parse(owner_user_id)
        return owner_user_id

    @field_validator("uid", "created_by_agent_name", "created_in_room_id")
    @classmethod
    def validate_required_record_text(cls, value: str) -> str:
        """Reject empty required record fields."""
        return non_empty_stripped(value, field_name="record")

    @field_validator("allowed_kinds", mode="before")
    @classmethod
    def normalize_allowed_kinds(cls, value: object) -> tuple[str, ...]:
        """Normalize allowed kinds to a duplicate-free tuple."""
        if value is None:
            return ()
        if not isinstance(value, Iterable) or isinstance(value, str):
            msg = "allowed_kinds must be a list of strings"
            raise ValueError(msg)  # noqa: TRY004 - keep Pydantic validation errors structured
        kinds: list[str] = []
        for item in value:
            if not isinstance(item, str):
                msg = "allowed_kinds must be a list of strings"
                raise ValueError(msg)  # noqa: TRY004 - keep Pydantic validation errors structured
            kind = non_empty_stripped(item, field_name="allowed_kinds")
            if kind not in kinds:
                kinds.append(kind)
        return tuple(kinds)

    @model_validator(mode="after")
    def validate_auth(self) -> ExternalTriggerRecord:
        """Require valid key material and reusable delivery for heartbeat monitoring."""
        if self.heartbeat_interval_seconds is not None and self.delivery_mode != "reusable":
            msg = "Heartbeat monitoring is only supported for reusable triggers."
            raise ValueError(msg)
        if self.auth == "ed25519":
            if not self.key_id or not self.public_key or not self.public_key_fingerprint:
                msg = "ed25519 triggers require key id, public key, and fingerprint"
                raise ValueError(msg)
            if self.capability_token_hash is not None:
                msg = "ed25519 triggers must not contain a capability hash"
                raise ValueError(msg)
            fingerprint = _public_key_fingerprint(self.public_key)
            if self.public_key_fingerprint != fingerprint:
                msg = "public_key_fingerprint does not match public_key"
                raise ValueError(msg)
            return self
        if self.capability_token_hash is None:
            msg = "capability triggers require a token hash"
            raise ValueError(msg)
        if self.key_id is not None or self.public_key is not None or self.public_key_fingerprint is not None:
            msg = "capability triggers must not contain signing key material"
            raise ValueError(msg)
        if self.delivery_mode != "single_use":
            msg = "capability triggers must be single use"
            raise ValueError(msg)
        return self


def is_expired_single_use_direct_trigger(record: ExternalTriggerRecord, *, now: int) -> bool:
    """Return whether one direct trigger is a single-use callback whose expiry deadline has passed."""
    return record.delivery_mode == "single_use" and record.expires_at is not None and now >= record.expires_at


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


# Adding tables or indexes requires bumping _TRIGGER_REGISTRY_SCHEMA_VERSION because current-version DBs skip schema writes on init.
_SCHEMA_STATEMENTS: tuple[str, ...] = (
    """
    CREATE TABLE IF NOT EXISTS schema_version (
        version INTEGER PRIMARY KEY
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS applied_migrations (
        name TEXT PRIMARY KEY,
        applied_at REAL NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS triggers (
        trigger_id TEXT PRIMARY KEY,
        kind TEXT NOT NULL CHECK (kind IN ('direct', 'reactive')),
        uid TEXT NOT NULL,
        owner_user_id TEXT NOT NULL,
        description TEXT NOT NULL DEFAULT '',
        target_room_id TEXT NOT NULL,
        target_thread_id TEXT,
        target_agent TEXT NOT NULL,
        target_new_thread INTEGER NOT NULL DEFAULT 0,
        target_reopen_on_fire INTEGER NOT NULL DEFAULT 0,
        enabled INTEGER NOT NULL DEFAULT 1,
        disabled_reason TEXT,
        expires_at REAL,
        last_fired_at REAL,
        health_alerted_at REAL,
        created_at REAL NOT NULL,
        updated_at REAL NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS direct_triggers (
        trigger_id TEXT PRIMARY KEY REFERENCES triggers(trigger_id) ON DELETE CASCADE,
        version INTEGER NOT NULL DEFAULT 1,
        auth_epoch INTEGER NOT NULL DEFAULT 1,
        created_by_agent_name TEXT NOT NULL,
        created_in_room_id TEXT NOT NULL,
        created_in_thread_id TEXT,
        auth TEXT NOT NULL,
        key_id TEXT,
        public_key TEXT,
        public_key_fingerprint TEXT,
        capability_token_hash TEXT,
        delivery_mode TEXT NOT NULL,
        allowed_kinds_json TEXT NOT NULL,
        replay_window_seconds INTEGER NOT NULL,
        max_body_bytes INTEGER NOT NULL,
        heartbeat_interval_seconds INTEGER,
        last_heartbeat_at REAL,
        heartbeat_alerted_at REAL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS reactive_triggers (
        trigger_id TEXT PRIMARY KEY REFERENCES triggers(trigger_id) ON DELETE CASCADE,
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
    CREATE TRIGGER IF NOT EXISTS trg_triggers_delete_reactive
    AFTER DELETE ON triggers
    WHEN OLD.kind = 'reactive'
    BEGIN
        DELETE FROM reactive_triggers WHERE trigger_id = OLD.trigger_id;
    END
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
    "consecutive_errors INTEGER NOT NULL DEFAULT 0, last_error_code TEXT, last_error_message TEXT, "
    "active_error_streak_id TEXT, last_run_at REAL, updated_at REAL NOT NULL)",
    """
    CREATE TABLE IF NOT EXISTS trigger_health_notices (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        trigger_id TEXT NOT NULL REFERENCES reactive_triggers(trigger_id) ON DELETE CASCADE,
        rule_uid TEXT NOT NULL,
        streak_id TEXT NOT NULL,
        error_code TEXT NOT NULL,
        error_message TEXT,
        failure_sent_at REAL,
        recovered_at REAL,
        attempt_count INTEGER NOT NULL DEFAULT 0,
        next_retry_at REAL,
        created_at REAL NOT NULL,
        updated_at REAL NOT NULL,
        UNIQUE(trigger_id, streak_id)
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_triggers_kind_owner ON triggers(kind, owner_user_id)",
    "CREATE INDEX IF NOT EXISTS idx_triggers_owner ON triggers(owner_user_id)",
    "CREATE INDEX IF NOT EXISTS idx_triggers_target_room ON triggers(target_room_id)",
    "CREATE INDEX IF NOT EXISTS idx_triggers_active ON triggers(kind, enabled, expires_at)",
    "CREATE INDEX IF NOT EXISTS idx_trigger_health_notices_due ON trigger_health_notices(next_retry_at, id)",
    "CREATE INDEX IF NOT EXISTS idx_reactive_triggers_owner ON reactive_triggers(owner_user_id)",
    "CREATE INDEX IF NOT EXISTS idx_reactive_triggers_source_type ON reactive_triggers(source_type, enabled)",
    "CREATE INDEX IF NOT EXISTS idx_reactive_triggers_source_room ON reactive_triggers(source_room_id)",
    "CREATE INDEX IF NOT EXISTS idx_reactive_triggers_source_id ON reactive_triggers(source_id)",
    "CREATE INDEX IF NOT EXISTS idx_trigger_firings_due ON trigger_firings(status, next_retry_at, id)",
    (
        "CREATE INDEX IF NOT EXISTS idx_trigger_firings_hourly "
        "ON trigger_firings(trigger_id, status, claimed_at, updated_at)"
    ),
    "CREATE INDEX IF NOT EXISTS idx_trigger_firings_updated ON trigger_firings(updated_at)",
    "CREATE INDEX IF NOT EXISTS idx_trigger_thread_keys_updated ON trigger_thread_keys(updated_at)",
    "CREATE INDEX IF NOT EXISTS idx_github_pr_checkpoints_due ON github_pr_checkpoints(next_poll_at)",
    "CREATE INDEX IF NOT EXISTS idx_script_check_checkpoints_due ON script_check_checkpoints(next_poll_at)",
)

_DIRECT_TRIGGER_SELECT = """
SELECT
    t.trigger_id,
    t.uid,
    t.owner_user_id,
    t.description,
    t.target_room_id,
    t.target_thread_id,
    t.target_agent,
    t.target_new_thread,
    t.target_reopen_on_fire,
    t.enabled,
    t.expires_at,
    t.last_fired_at,
    t.created_at,
    t.updated_at,
    d.version,
    d.auth_epoch,
    d.created_by_agent_name,
    d.created_in_room_id,
    d.created_in_thread_id,
    d.auth,
    d.key_id,
    d.public_key,
    d.public_key_fingerprint,
    d.capability_token_hash,
    d.delivery_mode,
    d.allowed_kinds_json,
    d.replay_window_seconds,
    d.max_body_bytes,
    d.heartbeat_interval_seconds,
    d.last_heartbeat_at,
    d.heartbeat_alerted_at
FROM triggers t
JOIN direct_triggers d ON d.trigger_id = t.trigger_id
"""


def trigger_registry_db_path(control_state_root: Path) -> Path:
    """Return the shared trigger registry SQLite database path without opening it."""
    return control_state_root / _TRIGGER_REGISTRY_DB_FILENAME


def legacy_external_triggers_path(control_state_root: Path) -> Path:
    """Return the legacy direct-trigger JSON store path without opening it."""
    return control_state_root / LEGACY_EXTERNAL_TRIGGERS_DIR / _LEGACY_EXTERNAL_TRIGGERS_FILENAME


def connect_trigger_registry(db_path: Path) -> sqlite3.Connection:
    """Open a read/write SQLite connection to the shared trigger registry with foreign keys enabled."""
    conn = sqlite3.connect(db_path, isolation_level=None, timeout=10.0)
    try:
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
    except BaseException:
        conn.close()
        raise
    return conn


def connect_trigger_registry_readonly(db_path: Path, *, timeout: float = 5.0) -> sqlite3.Connection:
    """Open a strictly read-only SQLite connection without creating or mutating files."""
    conn = sqlite3.connect(db_path.resolve().as_uri() + "?mode=ro", uri=True, timeout=timeout)
    try:
        conn.row_factory = sqlite3.Row
    except BaseException:
        conn.close()
        raise
    return conn


def has_applied_migration(conn: sqlite3.Connection, name: str) -> bool:
    """Return whether ``name`` has been recorded in ``applied_migrations``."""
    stripped = name.strip()
    if not stripped:
        return False
    if (
        conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'applied_migrations'",
        ).fetchone()
        is None
    ):
        return False
    return conn.execute("SELECT 1 FROM applied_migrations WHERE name = ?", (stripped,)).fetchone() is not None


def _read_schema_version(conn: sqlite3.Connection) -> int | None:
    if conn.execute("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'schema_version'").fetchone() is None:
        return None
    row = conn.execute("SELECT version FROM schema_version LIMIT 1").fetchone()
    if row is None:
        return None
    version = int(row["version"])
    if version not in (1, 2, 3, 4, 5, 6, __TRIGGER_REGISTRY_SCHEMA_VERSION):
        msg = f"Unsupported reactive triggers schema version: {row['version']}"
        raise TriggerRegistryError(msg)
    return version


def _backfill_reactive_triggers_into_registry(conn: sqlite3.Connection) -> None:
    """Backfill pre-v7 reactive_triggers rows into the shared triggers table."""
    # LEGACY_COMPAT: Pre-v7 databases stored reactive triggers only in reactive_triggers without a shared triggers row.
    # Legacy format: reactive_triggers.db schema v1..v6 without triggers / direct_triggers tables.
    # Last legacy release: v2026.12.83 at implementation; replaced by schema v7 unified triggers registry.
    # Handling: Insert missing shared registry rows in place, guarding malformed spec_json with json_valid().
    # Coverage: tests/test_script_check_store_and_poller.py::test_sqlite_migration_to_v7_preserves_existing_data
    conn.execute(
        """
        INSERT OR IGNORE INTO triggers (
            trigger_id,
            kind,
            uid,
            owner_user_id,
            description,
            target_room_id,
            target_thread_id,
            target_agent,
            target_new_thread,
            target_reopen_on_fire,
            enabled,
            disabled_reason,
            expires_at,
            last_fired_at,
            health_alerted_at,
            created_at,
            updated_at
        )
        SELECT
            rt.trigger_id,
            'reactive',
            rt.rule_uid,
            rt.owner_user_id,
            COALESCE(CASE WHEN json_valid(rt.spec_json) THEN json_extract(rt.spec_json, '$.description') END, ''),
            COALESCE(CASE WHEN json_valid(rt.spec_json) THEN json_extract(rt.spec_json, '$.target.room_id') END, ''),
            CASE WHEN json_valid(rt.spec_json) THEN json_extract(rt.spec_json, '$.target.thread_id') END,
            COALESCE(CASE WHEN json_valid(rt.spec_json) THEN json_extract(rt.spec_json, '$.target.agent') END, ''),
            COALESCE(CASE WHEN json_valid(rt.spec_json) THEN json_extract(rt.spec_json, '$.target.new_thread') END, 0),
            COALESCE(
                CASE WHEN json_valid(rt.spec_json) THEN json_extract(rt.spec_json, '$.target.reopen_on_fire') END,
                0
            ),
            rt.enabled,
            rt.disabled_reason,
            rt.expires_at,
            rt.last_fired_at,
            (
                SELECT MAX(h.created_at)
                FROM trigger_health_notices h
                WHERE h.trigger_id = rt.trigger_id AND h.recovered_at IS NULL
            ),
            rt.created_at,
            rt.updated_at
        FROM reactive_triggers rt
        """,
    )


def _apply_trigger_registry_schema_upgrade(conn: sqlite3.Connection) -> None:
    version = _read_schema_version(conn)
    if version == __TRIGGER_REGISTRY_SCHEMA_VERSION:
        return
    for statement in _SCHEMA_STATEMENTS:
        conn.execute(statement)
    # LEGACY_COMPAT: v4 script check checkpoints have no error message column.
    # Legacy format: script_check_checkpoints without last_error_message (detected by column name).
    # Last legacy release: v2026.12.42 as of this change; replaced by schema v5.
    # Handling: add a nullable column in place without rewriting existing checkpoint data.
    # Coverage: tests/test_script_check_store_and_poller.py::test_sqlite_migration_to_v7_preserves_existing_data
    columns = {row["name"] for row in conn.execute("PRAGMA table_info(script_check_checkpoints)")}
    if "last_error_message" not in columns:
        conn.execute("ALTER TABLE script_check_checkpoints ADD COLUMN last_error_message TEXT")
    # LEGACY_COMPAT: v5 script check checkpoints have no notice streak ID column.
    # Legacy format: script_check_checkpoints without active_error_streak_id (detected by column name).
    # Last legacy release: v2026.12.83 as of this change; replaced by schema v6.
    # Handling: add a nullable column; the next failed poll opens a streak if no ID is present.
    # Coverage: tests/test_script_check_store_and_poller.py::test_sqlite_migration_to_v7_preserves_existing_data
    if "active_error_streak_id" not in columns:
        conn.execute("ALTER TABLE script_check_checkpoints ADD COLUMN active_error_streak_id TEXT")
    _backfill_reactive_triggers_into_registry(conn)
    if version is None:
        conn.execute("INSERT INTO schema_version (version) VALUES (?)", (__TRIGGER_REGISTRY_SCHEMA_VERSION,))
    else:
        conn.execute("UPDATE schema_version SET version = ?", (__TRIGGER_REGISTRY_SCHEMA_VERSION,))


def _ensure_trigger_registry_schema(control_state_root: Path) -> Path:
    """Initialize or upgrade the shared SQLite trigger registry schema to v7."""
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
            needs_schema_upgrade = _read_schema_version(conn) != __TRIGGER_REGISTRY_SCHEMA_VERSION

        if needs_schema_upgrade:
            with closing(connect_trigger_registry(db_path)) as conn, begun(conn, write=True):
                _apply_trigger_registry_schema_upgrade(conn)
    except TriggerRegistryError:
        raise
    except (sqlite3.OperationalError, OSError) as exc:
        msg = "external trigger store is unavailable"
        raise TriggerRegistryError(msg) from exc
    except sqlite3.Error as exc:
        msg = "invalid external trigger store"
        raise TriggerRegistryError(msg) from exc

    return db_path


def ensure_trigger_registry_database(control_state_root: Path) -> Path:
    """Initialize or migrate the shared SQLite trigger registry and import legacy triggers.json once."""
    db_path = _ensure_trigger_registry_schema(control_state_root)
    _import_legacy_external_triggers_if_present(control_state_root, db_path)
    return db_path


def migrate_legacy_external_triggers_if_present(runtime_paths: RuntimePaths) -> int:
    """Import `<control_state>/external_triggers/triggers.json` into SQLite during startup if present."""
    root = runtime_paths.control_state_root
    if root is None or not legacy_external_triggers_path(root).exists():
        return 0
    db_path = _ensure_trigger_registry_schema(root)
    return _import_legacy_external_triggers_if_present(root, db_path)


def read_legacy_external_triggers_readonly(path: Path) -> list[ExternalTriggerRecord]:
    """Parse one legacy triggers.json file strictly without mutating disk state."""
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        serialized = _SerializedLegacyTriggerRecords.model_validate(raw)
    except FileNotFoundError:
        return []
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        msg = "invalid external trigger store"
        raise TriggerRegistryError(msg) from exc
    return list(serialized.triggers.values())


# LEGACY_COMPAT: One-time import of `<control_state>/external_triggers/triggers.json` into the unified SQLite registry.
# Legacy format: JSON file `{"version": 1, "triggers": {<trigger_id>: ExternalTriggerRecord}}`.
# Last legacy release: pre-unification release; replacement: `reactive_triggers.db` (`triggers` + `direct_triggers`).
# Handling: Validate strictly, import atomically into SQLite once behind `applied_migrations`, then archive
#   `triggers.json` to `triggers.json.migrated`; reject corrupt JSON without archiving or recording migration.
# Coverage: tests/test_external_trigger_store.py::test_legacy_json_import_preserves_state_and_is_idempotent
def _insert_legacy_external_triggers(
    conn: sqlite3.Connection,
    records: list[ExternalTriggerRecord],
    *,
    now: float,
) -> int:
    claimed = conn.execute(
        "INSERT INTO applied_migrations (name, applied_at) VALUES (?, ?) ON CONFLICT(name) DO NOTHING",
        (LEGACY_EXTERNAL_TRIGGERS_MIGRATION_NAME, now),
    )
    if claimed.rowcount == 0:
        return 0
    imported = 0
    skipped_ids: list[str] = []
    for record in records:
        if insert_direct_trigger_row(conn, record, or_ignore=True):
            imported += 1
        else:
            skipped_ids.append(record.trigger_id)
    if skipped_ids:
        logger.warning(
            "legacy_external_trigger_id_collision",
            migration_name=LEGACY_EXTERNAL_TRIGGERS_MIGRATION_NAME,
            skipped_trigger_ids=skipped_ids,
        )
    return imported


def _import_legacy_external_triggers_if_present(control_state_root: Path, db_path: Path) -> int:
    legacy_path = legacy_external_triggers_path(control_state_root)
    if not legacy_path.exists():
        return 0
    try:
        with closing(connect_trigger_registry(db_path)) as conn:
            if has_applied_migration(conn, LEGACY_EXTERNAL_TRIGGERS_MIGRATION_NAME):
                _archive_legacy_external_triggers_file(legacy_path)
                return 0
    except (sqlite3.Error, OSError) as exc:
        msg = "invalid external trigger store"
        raise TriggerRegistryError(msg) from exc

    records = read_legacy_external_triggers_readonly(legacy_path)
    now = time.time()
    try:
        with closing(connect_trigger_registry(db_path)) as conn, begun(conn, write=True):
            imported = _insert_legacy_external_triggers(conn, records, now=now)
    except (sqlite3.Error, OSError) as exc:
        msg = "external trigger store is unavailable"
        raise TriggerRegistryError(msg) from exc

    _archive_legacy_external_triggers_file(legacy_path)
    return imported


def _archive_legacy_external_triggers_file(legacy_path: Path) -> None:
    archived = legacy_path.with_name(_LEGACY_EXTERNAL_TRIGGERS_MIGRATED_FILENAME)
    try:
        legacy_path.replace(archived)
    except FileNotFoundError:
        return
    except OSError:
        logger.warning(
            "Legacy external trigger JSON imported into SQLite but could not be archived",
            legacy_path=str(legacy_path),
            archived_path=str(archived),
            exc_info=True,
        )


def insert_direct_trigger_row(
    conn: sqlite3.Connection,
    record: ExternalTriggerRecord,
    *,
    or_ignore: bool = False,
) -> bool:
    """Insert one direct trigger across ``triggers`` and ``direct_triggers``."""
    verb = "INSERT OR IGNORE" if or_ignore else "INSERT"
    cursor = conn.execute(
        f"""
        {verb} INTO triggers (
            trigger_id,
            kind,
            uid,
            owner_user_id,
            description,
            target_room_id,
            target_thread_id,
            target_agent,
            target_new_thread,
            target_reopen_on_fire,
            enabled,
            disabled_reason,
            expires_at,
            last_fired_at,
            health_alerted_at,
            created_at,
            updated_at
        ) VALUES (?, 'direct', ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, ?, ?, ?, ?, ?)
        """,
        (
            record.trigger_id,
            record.uid,
            record.owner_user_id,
            record.description,
            record.target.room_id,
            record.target.thread_id,
            record.target.agent,
            1 if record.target.new_thread else 0,
            1 if record.target.reopen_on_fire else 0,
            1 if record.enabled else 0,
            record.expires_at,
            record.last_fired_at,
            record.heartbeat_alerted_at,
            record.created_at,
            record.updated_at,
        ),
    )
    if cursor.rowcount == 0:
        return False
    conn.execute(
        """
        INSERT INTO direct_triggers (
            trigger_id,
            version,
            auth_epoch,
            created_by_agent_name,
            created_in_room_id,
            created_in_thread_id,
            auth,
            key_id,
            public_key,
            public_key_fingerprint,
            capability_token_hash,
            delivery_mode,
            allowed_kinds_json,
            replay_window_seconds,
            max_body_bytes,
            heartbeat_interval_seconds,
            last_heartbeat_at,
            heartbeat_alerted_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            record.trigger_id,
            record.version,
            record.auth_epoch,
            record.created_by_agent_name,
            record.created_in_room_id,
            record.created_in_thread_id,
            record.auth,
            record.key_id,
            record.public_key,
            record.public_key_fingerprint,
            record.capability_token_hash,
            record.delivery_mode,
            json.dumps(list(record.allowed_kinds)),
            record.replay_window_seconds,
            record.max_body_bytes,
            record.heartbeat_interval_seconds,
            record.last_heartbeat_at,
            record.heartbeat_alerted_at,
        ),
    )
    return True


def update_direct_trigger_row(conn: sqlite3.Connection, record: ExternalTriggerRecord) -> bool:
    """Update an existing direct trigger row across ``triggers`` and ``direct_triggers``."""
    cursor = conn.execute(
        """
        UPDATE triggers
        SET description = ?,
            target_room_id = ?,
            target_thread_id = ?,
            target_agent = ?,
            target_new_thread = ?,
            target_reopen_on_fire = ?,
            enabled = ?,
            expires_at = ?,
            last_fired_at = ?,
            health_alerted_at = ?,
            updated_at = ?
        WHERE trigger_id = ? AND kind = 'direct' AND uid = ?
        """,
        (
            record.description,
            record.target.room_id,
            record.target.thread_id,
            record.target.agent,
            1 if record.target.new_thread else 0,
            1 if record.target.reopen_on_fire else 0,
            1 if record.enabled else 0,
            record.expires_at,
            record.last_fired_at,
            record.heartbeat_alerted_at,
            record.updated_at,
            record.trigger_id,
            record.uid,
        ),
    )
    if cursor.rowcount == 0:
        return False
    conn.execute(
        """
        UPDATE direct_triggers
        SET version = ?,
            auth_epoch = ?,
            auth = ?,
            key_id = ?,
            public_key = ?,
            public_key_fingerprint = ?,
            capability_token_hash = ?,
            delivery_mode = ?,
            allowed_kinds_json = ?,
            replay_window_seconds = ?,
            max_body_bytes = ?,
            heartbeat_interval_seconds = ?,
            last_heartbeat_at = ?,
            heartbeat_alerted_at = ?
        WHERE trigger_id = ?
        """,
        (
            record.version,
            record.auth_epoch,
            record.auth,
            record.key_id,
            record.public_key,
            record.public_key_fingerprint,
            record.capability_token_hash,
            record.delivery_mode,
            json.dumps(list(record.allowed_kinds)),
            record.replay_window_seconds,
            record.max_body_bytes,
            record.heartbeat_interval_seconds,
            record.last_heartbeat_at,
            record.heartbeat_alerted_at,
            record.trigger_id,
        ),
    )
    return True


def _row_int(value: object, *, field_name: str) -> int:
    if isinstance(value, bool):
        msg = f"{field_name} must be an integer"
        raise TypeError(msg)
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    msg = f"{field_name} must be an integer"
    raise ValueError(msg)


def _row_optional_int(value: object, *, field_name: str) -> int | None:
    if value is None:
        return None
    return _row_int(value, field_name=field_name)


def _direct_trigger_from_row(row: sqlite3.Row) -> ExternalTriggerRecord:
    """Hydrate and strictly validate one direct trigger record from a joined SQLite row."""
    try:
        raw_allowed_kinds = json.loads(str(row["allowed_kinds_json"]))
        return ExternalTriggerRecord(
            trigger_id=str(row["trigger_id"]),
            uid=str(row["uid"]),
            version=_row_int(row["version"], field_name="version"),
            auth_epoch=_row_int(row["auth_epoch"], field_name="auth_epoch"),
            enabled=bool(row["enabled"]),
            description=str(row["description"]),
            owner_user_id=str(row["owner_user_id"]),
            created_by_agent_name=str(row["created_by_agent_name"]),
            created_in_room_id=str(row["created_in_room_id"]),
            created_in_thread_id=row["created_in_thread_id"],
            target=ExternalTriggerTarget(
                room_id=str(row["target_room_id"]),
                thread_id=row["target_thread_id"],
                agent=str(row["target_agent"]),
                new_thread=bool(row["target_new_thread"]),
                reopen_on_fire=bool(row["target_reopen_on_fire"]),
            ),
            auth=row["auth"],
            key_id=row["key_id"],
            public_key=row["public_key"],
            public_key_fingerprint=row["public_key_fingerprint"],
            capability_token_hash=row["capability_token_hash"],
            delivery_mode=row["delivery_mode"],
            allowed_kinds=raw_allowed_kinds,
            replay_window_seconds=_row_int(row["replay_window_seconds"], field_name="replay_window_seconds"),
            max_body_bytes=_row_int(row["max_body_bytes"], field_name="max_body_bytes"),
            created_at=_row_int(row["created_at"], field_name="created_at"),
            updated_at=_row_int(row["updated_at"], field_name="updated_at"),
            last_fired_at=_row_optional_int(row["last_fired_at"], field_name="last_fired_at"),
            expires_at=_row_optional_int(row["expires_at"], field_name="expires_at"),
            heartbeat_interval_seconds=_row_optional_int(
                row["heartbeat_interval_seconds"],
                field_name="heartbeat_interval_seconds",
            ),
            last_heartbeat_at=_row_optional_int(row["last_heartbeat_at"], field_name="last_heartbeat_at"),
            heartbeat_alerted_at=_row_optional_int(row["heartbeat_alerted_at"], field_name="heartbeat_alerted_at"),
        )
    except (ValidationError, json.JSONDecodeError, ValueError, TypeError, KeyError) as exc:
        msg = "invalid external trigger store"
        raise TriggerRegistryError(msg) from exc


def select_direct_trigger_row(conn: sqlite3.Connection, trigger_id: str) -> ExternalTriggerRecord | None:
    """Fetch one direct trigger record by ID from an open connection."""
    row = conn.execute(
        f"{_DIRECT_TRIGGER_SELECT} WHERE t.trigger_id = ? AND t.kind = 'direct'",
        (trigger_id,),
    ).fetchone()
    return _direct_trigger_from_row(row) if row is not None else None


def list_direct_trigger_rows(
    conn: sqlite3.Connection,
    *,
    owner_user_id: str | None = None,
    only_active_at: int | None = None,
) -> list[ExternalTriggerRecord]:
    """Fetch direct trigger records from an open connection."""
    clauses = ["t.kind = 'direct'"]
    params: list[object] = []
    if owner_user_id is not None:
        clauses.append("t.owner_user_id = ?")
        params.append(owner_user_id)
    if only_active_at is not None:
        clauses.append("t.enabled = 1 AND (t.expires_at IS NULL OR t.expires_at > ?)")
        params.append(only_active_at)
    where_sql = " AND ".join(clauses)
    query = f"{_DIRECT_TRIGGER_SELECT} WHERE {where_sql} ORDER BY t.created_at ASC, t.trigger_id ASC"
    rows = conn.execute(query, params).fetchall()
    return [_direct_trigger_from_row(row) for row in rows]


def list_direct_replay_scopes(conn: sqlite3.Connection) -> set[str]:
    """Return every live direct trigger replay scope ``{uid}:{auth_epoch}``."""
    rows = conn.execute(
        """
        SELECT t.uid, d.auth_epoch
        FROM triggers t
        JOIN direct_triggers d ON d.trigger_id = t.trigger_id
        WHERE t.kind = 'direct'
        """,
    ).fetchall()
    return {f"{row['uid']}:{_row_int(row['auth_epoch'], field_name='auth_epoch')}" for row in rows}


def delete_expired_single_use_direct_triggers(conn: sqlite3.Connection, *, now: int) -> int:
    """Delete all expired single-use direct triggers and return the deleted count."""
    cursor = conn.execute(
        """
        DELETE FROM triggers
        WHERE kind = 'direct'
          AND expires_at IS NOT NULL
          AND expires_at <= ?
          AND trigger_id IN (
              SELECT trigger_id FROM direct_triggers WHERE delivery_mode = 'single_use'
          )
        """,
        (now,),
    )
    return int(cursor.rowcount)


def delete_expired_single_use_direct_trigger(conn: sqlite3.Connection, trigger_id: str, *, now: int) -> bool:
    """Delete one expired single-use direct trigger if it occupies ``trigger_id``."""
    cursor = conn.execute(
        """
        DELETE FROM triggers
        WHERE trigger_id = ?
          AND kind = 'direct'
          AND expires_at IS NOT NULL
          AND expires_at <= ?
          AND trigger_id IN (
              SELECT trigger_id FROM direct_triggers WHERE delivery_mode = 'single_use'
          )
        """,
        (trigger_id, now),
    )
    return cursor.rowcount > 0


def insert_reactive_registry_row(
    conn: sqlite3.Connection,
    *,
    trigger_id: str,
    rule_uid: str,
    owner_user_id: str,
    description: str,
    target_room_id: str,
    target_thread_id: str | None,
    target_agent: str,
    target_new_thread: bool,
    target_reopen_on_fire: bool,
    enabled: bool,
    disabled_reason: str | None,
    expires_at: float | None,
    last_fired_at: float | None,
    created_at: float,
    updated_at: float,
    or_ignore: bool = False,
) -> bool:
    """Insert the shared registry row for a reactive trigger."""
    verb = "INSERT OR IGNORE" if or_ignore else "INSERT"
    cursor = conn.execute(
        f"""
        {verb} INTO triggers (
            trigger_id,
            kind,
            uid,
            owner_user_id,
            description,
            target_room_id,
            target_thread_id,
            target_agent,
            target_new_thread,
            target_reopen_on_fire,
            enabled,
            disabled_reason,
            expires_at,
            last_fired_at,
            health_alerted_at,
            created_at,
            updated_at
        ) VALUES (?, 'reactive', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, ?, ?)
        """,
        (
            trigger_id,
            rule_uid,
            owner_user_id,
            description,
            target_room_id,
            target_thread_id,
            target_agent,
            1 if target_new_thread else 0,
            1 if target_reopen_on_fire else 0,
            1 if enabled else 0,
            disabled_reason,
            expires_at,
            last_fired_at,
            created_at,
            updated_at,
        ),
    )
    return cursor.rowcount == 1


def update_reactive_registry_row(
    conn: sqlite3.Connection,
    *,
    trigger_id: str,
    rule_uid: str,
    description: str,
    target_room_id: str,
    target_thread_id: str | None,
    target_agent: str,
    target_new_thread: bool,
    target_reopen_on_fire: bool,
    enabled: bool,
    disabled_reason: str | None,
    expires_at: float | None,
    updated_at: float,
) -> None:
    """Sync mutable shared metadata for a reactive trigger row."""
    conn.execute(
        """
        UPDATE triggers
        SET description = ?,
            target_room_id = ?,
            target_thread_id = ?,
            target_agent = ?,
            target_new_thread = ?,
            target_reopen_on_fire = ?,
            enabled = ?,
            disabled_reason = ?,
            expires_at = ?,
            updated_at = ?
        WHERE trigger_id = ? AND kind = 'reactive' AND uid = ?
        """,
        (
            description,
            target_room_id,
            target_thread_id,
            target_agent,
            1 if target_new_thread else 0,
            1 if target_reopen_on_fire else 0,
            1 if enabled else 0,
            disabled_reason,
            expires_at,
            updated_at,
            trigger_id,
            rule_uid,
        ),
    )


def update_reactive_registry_state(
    conn: sqlite3.Connection,
    *,
    trigger_id: str,
    rule_uid: str | None = None,
    enabled: bool,
    disabled_reason: str | None,
    updated_at: float,
    last_fired_at: float | None = None,
    update_last_fired_at: bool = False,
) -> None:
    """Sync reactive trigger enabled/disabled/last_fired state into the shared registry table."""
    if update_last_fired_at:
        if rule_uid is None:
            conn.execute(
                """
                UPDATE triggers
                SET enabled = ?, disabled_reason = ?, last_fired_at = ?, updated_at = ?
                WHERE trigger_id = ? AND kind = 'reactive'
                """,
                (1 if enabled else 0, disabled_reason, last_fired_at, updated_at, trigger_id),
            )
        else:
            conn.execute(
                """
                UPDATE triggers
                SET enabled = ?, disabled_reason = ?, last_fired_at = ?, updated_at = ?
                WHERE trigger_id = ? AND kind = 'reactive' AND uid = ?
                """,
                (1 if enabled else 0, disabled_reason, last_fired_at, updated_at, trigger_id, rule_uid),
            )
        return

    if rule_uid is None:
        conn.execute(
            """
            UPDATE triggers
            SET enabled = ?, disabled_reason = ?, updated_at = ?
            WHERE trigger_id = ? AND kind = 'reactive'
            """,
            (1 if enabled else 0, disabled_reason, updated_at, trigger_id),
        )
    else:
        conn.execute(
            """
            UPDATE triggers
            SET enabled = ?, disabled_reason = ?, updated_at = ?
            WHERE trigger_id = ? AND kind = 'reactive' AND uid = ?
            """,
            (1 if enabled else 0, disabled_reason, updated_at, trigger_id, rule_uid),
        )


def set_registry_health_alerted_at(
    conn: sqlite3.Connection,
    *,
    trigger_id: str,
    kind: _TriggerKind,
    alerted_at: float | None,
    uid: str | None = None,
) -> None:
    """Update the shared health alert timestamp on one registry row."""
    if uid is None:
        conn.execute(
            "UPDATE triggers SET health_alerted_at = ? WHERE trigger_id = ? AND kind = ?",
            (alerted_at, trigger_id, kind),
        )
    else:
        conn.execute(
            "UPDATE triggers SET health_alerted_at = ? WHERE trigger_id = ? AND kind = ? AND uid = ?",
            (alerted_at, trigger_id, kind, uid),
        )


def delete_registry_row(conn: sqlite3.Connection, trigger_id: str, *, kind: _TriggerKind) -> bool:
    """Delete one row from the shared registry table (cascading kind-specific data)."""
    cursor = conn.execute(
        "DELETE FROM triggers WHERE trigger_id = ? AND kind = ?",
        (trigger_id, kind),
    )
    return cursor.rowcount > 0


def table_exists(conn: sqlite3.Connection, table_name: str) -> bool:
    """Return whether ``table_name`` exists in the connected SQLite database."""
    return (
        conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?",
            (table_name,),
        ).fetchone()
        is not None
    )
