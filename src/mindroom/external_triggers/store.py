"""Primary-runtime SQLite store for tool-managed direct (external) triggers."""

from __future__ import annotations

import re
import sqlite3
import time
import uuid
from contextlib import closing, contextmanager
from typing import TYPE_CHECKING, Literal

from pydantic import BaseModel, ConfigDict

from mindroom import trigger_registry
from mindroom.authorization import administrators_pass_access
from mindroom.config.validation import non_empty_stripped
from mindroom.delivery_replay import DeliveryReplayStore
from mindroom.entity_resolution import configured_routable_entity_names_for_room, names_room
from mindroom.entity_rooms import get_rooms_for_entity
from mindroom.external_triggers.policy import is_external_trigger_administrator
from mindroom.matrix.identity import MatrixID
from mindroom.matrix.state import resolve_room_id
from mindroom.requester_identity import (
    equivalent_requester_ids,
    is_human_requester_id,
    resolve_human_requester_alias,
)
from mindroom.sqlite_utils import begun
from mindroom.trigger_registry import (
    LEGACY_EXTERNAL_TRIGGERS_DIR,
    LEGACY_EXTERNAL_TRIGGERS_MIGRATION_NAME,
    MAX_HEARTBEAT_INTERVAL_SECONDS,
    MIN_HEARTBEAT_INTERVAL_SECONDS,
    TRIGGER_ID_PATTERN,
    ExternalTriggerRecord,
    ExternalTriggerTarget,
    TriggerRegistryError,
    delete_expired_single_use_direct_triggers,
    delete_registry_row,
    ensure_trigger_registry_database,
    has_applied_migration,
    insert_direct_trigger_row,
    legacy_external_triggers_path,
    list_direct_replay_scopes,
    list_direct_trigger_rows,
    normalize_trigger_public_key,
    public_key_fingerprint_from_bytes,
    read_legacy_external_triggers_readonly,
    select_direct_trigger_row,
    table_exists,
    trigger_registry_db_path,
    update_direct_trigger_row,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Iterator
    from pathlib import Path

    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths

__all__ = (
    "MAX_HEARTBEAT_INTERVAL_SECONDS",
    "MIN_HEARTBEAT_INTERVAL_SECONDS",
    "ExternalTriggerDuplicateError",
    "ExternalTriggerRecord",
    "ExternalTriggerRecordNotDeliverableError",
    "ExternalTriggerStore",
    "ExternalTriggerStoreError",
    "ExternalTriggerTarget",
    "TriggerDeliverySnapshot",
    "external_trigger_replay_store",
    "heartbeat_activity_anchor",
    "heartbeat_grace_seconds",
    "last_heartbeat_or_delivery_at",
    "list_active_external_triggers_readonly",
    "public_key_fingerprint",
    "require_human_owner",
)


class ExternalTriggerStoreError(TriggerRegistryError):
    """Raised when trigger records cannot be read or trusted."""


class ExternalTriggerDuplicateError(ExternalTriggerStoreError):
    """Raised when creating a direct trigger whose trigger_id already exists."""


class ExternalTriggerRecordNotDeliverableError(ExternalTriggerStoreError):
    """Raised when a stored trigger is no longer deliverable under current config."""


def _is_external_trigger_expired(record: ExternalTriggerRecord, *, now: int | None = None) -> bool:
    """Return whether the trigger's expiry deadline has passed."""
    return record.expires_at is not None and (int(time.time()) if now is None else now) >= record.expires_at


def _is_expired_single_use(record: ExternalTriggerRecord, *, now: int | None = None) -> bool:
    return record.delivery_mode == "single_use" and _is_external_trigger_expired(record, now=now)


def heartbeat_grace_seconds(interval_seconds: int) -> int:
    """Return the additional time to allow before declaring a trigger quiet."""
    return min(max(30, interval_seconds // 4), 300)


def last_heartbeat_or_delivery_at(record: ExternalTriggerRecord) -> int | None:
    """Return the last activity timestamp, excluding trigger management changes."""
    return max((ts for ts in (record.last_fired_at, record.last_heartbeat_at) if ts is not None), default=None)


def heartbeat_activity_anchor(record: ExternalTriggerRecord) -> int:
    """Return the start of the current heartbeat monitoring window."""
    last_activity = last_heartbeat_or_delivery_at(record)
    return record.updated_at if last_activity is None else max(record.updated_at, last_activity)


class TriggerDeliverySnapshot(BaseModel):
    """Immutable delivery inputs for one accepted trigger request."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    trigger_id: str
    uid: str
    version: int
    auth_epoch: int
    config_generation: int
    enabled: bool
    description: str
    owner_user_id: str
    created_by_agent_name: str
    created_in_room_id: str
    created_in_thread_id: str | None = None
    target: ExternalTriggerTarget
    resolved_room_id: str
    auth: Literal["ed25519", "capability"]
    key_id: str | None
    public_key: str | None
    public_key_fingerprint: str | None
    capability_token_hash: str | None
    delivery_mode: Literal["reusable", "single_use"]
    allowed_kinds: tuple[str, ...]
    replay_window_seconds: int
    max_body_bytes: int
    replay_scope: str


class ExternalTriggerStore:
    """SQLite-backed direct trigger store sharing the primary trigger registry."""

    def __init__(self, runtime_paths: RuntimePaths) -> None:
        """Bind the store to one primary runtime path set without performing blocking I/O."""
        if runtime_paths.control_state_root is None:
            msg = "External trigger store requires primary control state"
            raise ExternalTriggerStoreError(msg)
        self._runtime_paths = runtime_paths
        self._control_state_root = runtime_paths.control_state_root
        self._db_path = trigger_registry_db_path(self._control_state_root)
        self._legacy_path = legacy_external_triggers_path(self._control_state_root)
        self._replay_store = external_trigger_replay_store(self._control_state_root)

    @property
    def db_path(self) -> Path:
        """Return the shared on-disk SQLite database path."""
        return self._db_path

    def get_record(self, trigger_id: str, *, now: int | None = None) -> ExternalTriggerRecord | None:
        """Return one trigger record by ID, treating expired callbacks as absent."""
        if not self._ensure_ready_for_read():
            return None
        with self._read_connection() as conn:
            record = select_direct_trigger_row(conn, trigger_id)
        return None if record is None or _is_expired_single_use(record, now=now) else record

    def list_records(self, *, owner_user_id: str | None = None, now: int | None = None) -> list[ExternalTriggerRecord]:
        """Return trigger records except expired callbacks, optionally filtered by owner."""
        if not self._ensure_ready_for_read():
            return []
        current_time = int(time.time()) if now is None else now
        with self._read_connection() as conn:
            records = list_direct_trigger_rows(conn, owner_user_id=owner_user_id)
        return [record for record in records if not _is_expired_single_use(record, now=current_time)]

    def prune_expired_single_use_and_list(self, *, now: int | None = None) -> list[ExternalTriggerRecord]:
        """Prune expired callbacks and avoid writes that would needlessly drop retained replay scopes."""
        if not self._ensure_ready_for_read():
            return []
        current_time = int(time.time()) if now is None else now
        with self._read_connection() as conn:
            records = list_direct_trigger_rows(conn)
            if not any(_is_expired_single_use(record, now=current_time) for record in records):
                return records

        live_scopes: set[str] | None = None
        with self._write_transaction() as conn:
            deleted = delete_expired_single_use_direct_triggers(conn, now=current_time)
            remaining = list_direct_trigger_rows(conn)
            if deleted > 0:
                live_scopes = list_direct_replay_scopes(conn)
        if live_scopes is not None:
            self._retain_replay_scopes(live_scopes)
        return remaining

    def create_record(
        self,
        *,
        trigger_id: str,
        owner_user_id: str,
        created_by_agent_name: str,
        created_in_room_id: str,
        created_in_thread_id: str | None,
        target: ExternalTriggerTarget,
        public_key: str,
        key_id: str = "default",
        description: str = "",
        allowed_kinds: Iterable[str] = (),
        replay_window_seconds: int | None = None,
        max_body_bytes: int | None = None,
        enabled: bool = True,
        heartbeat_interval_seconds: int | None = None,
        config: Config,
    ) -> ExternalTriggerRecord:
        """Create one trigger record after validating current config policy."""
        _validate_trigger_id(trigger_id)
        policy = config.triggers
        now = int(time.time())
        normalized_public_key, public_key_bytes = _normalize_public_key(public_key)
        record = ExternalTriggerRecord(
            trigger_id=trigger_id,
            uid=uuid.uuid4().hex,
            version=1,
            auth_epoch=1,
            enabled=enabled,
            description=description,
            owner_user_id=owner_user_id,
            created_by_agent_name=created_by_agent_name,
            created_in_room_id=created_in_room_id,
            created_in_thread_id=created_in_thread_id,
            target=target,
            key_id=key_id,
            public_key=normalized_public_key,
            public_key_fingerprint=public_key_fingerprint_from_bytes(public_key_bytes),
            allowed_kinds=tuple(allowed_kinds),
            replay_window_seconds=min(
                replay_window_seconds or policy.default_replay_window_seconds,
                policy.max_replay_window_seconds,
            ),
            max_body_bytes=min(max_body_bytes or policy.default_max_body_bytes, policy.max_body_bytes),
            created_at=now,
            updated_at=now,
            heartbeat_interval_seconds=heartbeat_interval_seconds,
        )
        return self._insert_record(record, config=config)

    def create_single_use_capability_record(
        self,
        *,
        trigger_id: str,
        owner_user_id: str,
        created_by_agent_name: str,
        created_in_room_id: str,
        created_in_thread_id: str | None,
        target: ExternalTriggerTarget,
        capability_token_hash: str,
        description: str = "",
        allowed_kinds: Iterable[str] = (),
        config: Config,
    ) -> ExternalTriggerRecord:
        """Create one bearer-authenticated trigger consumed after successful delivery."""
        _validate_trigger_id(trigger_id)
        policy = config.triggers
        now = int(time.time())
        record = ExternalTriggerRecord(
            trigger_id=trigger_id,
            uid=uuid.uuid4().hex,
            version=1,
            auth_epoch=1,
            enabled=True,
            description=description,
            owner_user_id=owner_user_id,
            created_by_agent_name=created_by_agent_name,
            created_in_room_id=created_in_room_id,
            created_in_thread_id=created_in_thread_id,
            target=target,
            auth="capability",
            capability_token_hash=capability_token_hash,
            delivery_mode="single_use",
            allowed_kinds=tuple(allowed_kinds),
            replay_window_seconds=policy.default_replay_window_seconds,
            max_body_bytes=policy.default_max_body_bytes,
            created_at=now,
            updated_at=now,
            expires_at=now + policy.callback_ttl_seconds,
        )
        return self._insert_record(record, config=config)

    def _insert_record(self, record: ExternalTriggerRecord, *, config: Config) -> ExternalTriggerRecord:
        """Validate and durably insert one new direct trigger record in the shared registry."""
        self._validate_record_against_config(record, config)
        now = int(time.time())
        with self._write_transaction() as conn:
            delete_expired_single_use_direct_triggers(conn, now=now)
            existing = conn.execute(
                "SELECT 1 FROM triggers WHERE trigger_id = ?",
                (record.trigger_id,),
            ).fetchone()
            if existing is not None:
                msg = f"external trigger already exists: {record.trigger_id}"
                raise ExternalTriggerDuplicateError(msg)
            owner_count = int(
                conn.execute(
                    "SELECT COUNT(*) FROM triggers WHERE kind = 'direct' AND owner_user_id = ?",
                    (record.owner_user_id,),
                ).fetchone()[0],
            )
            if owner_count >= config.triggers.max_triggers_per_owner:
                msg = "external trigger owner quota exceeded"
                raise ExternalTriggerStoreError(msg)
            insert_direct_trigger_row(conn, record)
            live_scopes = list_direct_replay_scopes(conn)
        self._retain_replay_scopes(live_scopes)
        return record

    def update_heartbeat(
        self,
        trigger_id: str,
        *,
        heartbeat_interval_seconds: int | None,
        actor_user_id: str,
        config: Config,
        authorize: Callable[[ExternalTriggerRecord], None] | None = None,
    ) -> ExternalTriggerRecord:
        """Set or clear a heartbeat interval as the trigger owner."""
        if not self._has_any_store_file():
            msg = f"external trigger not found: {trigger_id}"
            raise ExternalTriggerStoreError(msg)
        now = int(time.time())
        with self._write_transaction() as conn:
            record = self._require_owned_record(
                conn,
                trigger_id,
                actor_user_id,
                config,
                now=now,
                allow_admin=False,
                authorize=authorize,
            )
            if record.delivery_mode != "reusable":
                msg = "Heartbeat monitoring is only supported for reusable triggers."
                raise ExternalTriggerStoreError(msg)
            updated = _validate_record_update(
                record,
                heartbeat_interval_seconds=heartbeat_interval_seconds,
                heartbeat_alerted_at=None if heartbeat_interval_seconds is None else record.heartbeat_alerted_at,
                version=record.version + 1,
                updated_at=now,
            )
            update_direct_trigger_row(conn, updated)
            live_scopes = list_direct_replay_scopes(conn)
        self._retain_replay_scopes(live_scopes)
        return updated

    def set_enabled(
        self,
        trigger_id: str,
        *,
        enabled: bool,
        actor_user_id: str,
        config: Config,
        authorize: Callable[[ExternalTriggerRecord], None] | None = None,
    ) -> ExternalTriggerRecord:
        """Enable or disable one trigger record."""
        if not self._has_any_store_file():
            msg = f"external trigger not found: {trigger_id}"
            raise ExternalTriggerStoreError(msg)
        now = int(time.time())
        with self._write_transaction() as conn:
            record = self._require_owned_record(
                conn,
                trigger_id,
                actor_user_id,
                config,
                now=now,
                authorize=authorize,
            )
            updated = _validate_record_update(
                record,
                enabled=enabled,
                heartbeat_alerted_at=record.heartbeat_alerted_at if enabled else None,
                version=record.version + 1,
                updated_at=now,
            )
            update_direct_trigger_row(conn, updated)
            live_scopes = list_direct_replay_scopes(conn)
        self._retain_replay_scopes(live_scopes)
        return updated

    def rotate_key(
        self,
        trigger_id: str,
        *,
        public_key: str,
        key_id: str,
        actor_user_id: str,
        config: Config,
        authorize: Callable[[ExternalTriggerRecord], None] | None = None,
    ) -> ExternalTriggerRecord:
        """Rotate one trigger public key and advance the replay scope."""
        normalized_public_key, public_key_bytes = _normalize_public_key(public_key)
        if not self._has_any_store_file():
            msg = f"external trigger not found: {trigger_id}"
            raise ExternalTriggerStoreError(msg)
        now = int(time.time())
        with self._write_transaction() as conn:
            record = self._require_owned_record(
                conn,
                trigger_id,
                actor_user_id,
                config,
                now=now,
                authorize=authorize,
            )
            # A new key signs deliveries that run as the trigger's owner, which administrators may not do here.
            actor = resolve_human_requester_alias(actor_user_id, config, self._runtime_paths)
            owner = resolve_human_requester_alias(record.owner_user_id, config, self._runtime_paths)
            if actor != owner and not administrators_pass_access(config, record.target.agent):
                msg = (
                    "only its owner can rotate the key of a trigger for a personal or created agent, or a team with one"
                )
                raise ExternalTriggerStoreError(msg)
            if record.auth != "ed25519":
                msg = "only ed25519 trigger keys can be rotated"
                raise ExternalTriggerStoreError(msg)
            updated = _validate_record_update(
                record,
                auth_epoch=record.auth_epoch + 1,
                key_id=non_empty_stripped(key_id, field_name="key_id"),
                public_key=normalized_public_key,
                public_key_fingerprint=public_key_fingerprint_from_bytes(public_key_bytes),
                version=record.version + 1,
                updated_at=now,
            )
            update_direct_trigger_row(conn, updated)
            live_scopes = list_direct_replay_scopes(conn)
        self._retain_replay_scopes(live_scopes)
        return updated

    def delete_record(
        self,
        trigger_id: str,
        *,
        actor_user_id: str,
        config: Config,
        authorize: Callable[[ExternalTriggerRecord], None] | None = None,
    ) -> None:
        """Delete one trigger record."""
        if not self._has_any_store_file():
            msg = f"external trigger not found: {trigger_id}"
            raise ExternalTriggerStoreError(msg)
        now = int(time.time())
        with self._write_transaction() as conn:
            self._require_owned_record(conn, trigger_id, actor_user_id, config, now=now, authorize=authorize)
            delete_registry_row(conn, trigger_id, kind="direct")
            live_scopes = list_direct_replay_scopes(conn)
        self._retain_replay_scopes(live_scopes)

    def record_fired(self, trigger_id: str, *, expected_uid: str, fired_at: int) -> bool:
        """Record successful delivery if the trigger still exists, returning whether it was quiet."""
        return self._record_activity(trigger_id, expected_uid=expected_uid, timestamp=fired_at, heartbeat=False)

    def record_heartbeat(self, trigger_id: str, *, expected_uid: str, heartbeat_at: int) -> bool:
        """Record an authenticated heartbeat, returning whether the trigger was quiet."""
        return self._record_activity(trigger_id, expected_uid=expected_uid, timestamp=heartbeat_at, heartbeat=True)

    def _record_activity(self, trigger_id: str, *, expected_uid: str, timestamp: int, heartbeat: bool) -> bool:
        if not self._has_any_store_file():
            return False
        live_scopes: set[str] | None = None
        was_quiet = False
        with self._write_transaction() as conn:
            record = select_direct_trigger_row(conn, trigger_id)
            if record is None or record.uid != expected_uid:
                return False
            if heartbeat and (not record.enabled or record.delivery_mode != "reusable"):
                return False
            updated = _validate_record_update(
                record,
                last_fired_at=record.last_fired_at if heartbeat else timestamp,
                last_heartbeat_at=timestamp if heartbeat else record.last_heartbeat_at,
                heartbeat_alerted_at=None,
            )
            update_direct_trigger_row(conn, updated)
            live_scopes = list_direct_replay_scopes(conn)
            was_quiet = record.heartbeat_alerted_at is not None
        self._retain_replay_scopes(live_scopes)
        return was_quiet

    def mark_heartbeat_alerted(
        self,
        trigger_id: str,
        *,
        expected_uid: str,
        expected_anchor: int,
        alerted_at: int,
    ) -> bool:
        """Mark a quiet period alerted only if the enabled, armed trigger is unchanged."""
        if not self._has_any_store_file():
            return False
        live_scopes: set[str] | None = None
        with self._write_transaction() as conn:
            record = select_direct_trigger_row(conn, trigger_id)
            if (
                record is None
                or record.uid != expected_uid
                or not record.enabled
                or record.delivery_mode != "reusable"
                or record.heartbeat_interval_seconds is None
                or record.heartbeat_alerted_at is not None
                or heartbeat_activity_anchor(record) != expected_anchor
            ):
                return False
            updated = _validate_record_update(record, heartbeat_alerted_at=alerted_at)
            update_direct_trigger_row(conn, updated)
            live_scopes = list_direct_replay_scopes(conn)
        self._retain_replay_scopes(live_scopes)
        return True

    def consume_single_use(self, trigger_id: str, *, expected_uid: str) -> None:
        """Delete the same single-use trigger that produced a delivery snapshot."""
        if not self._has_any_store_file():
            return
        live_scopes: set[str] | None = None
        with self._write_transaction() as conn:
            record = select_direct_trigger_row(conn, trigger_id)
            if record is None:
                return
            if record.uid != expected_uid or record.delivery_mode != "single_use":
                msg = "single-use trigger changed before it could be consumed"
                raise ExternalTriggerStoreError(msg)
            delete_registry_row(conn, trigger_id, kind="direct")
            # Lets a concurrent duplicate get a duplicate answer until the next trigger write; the delivery path's current-scope check is what refuses it.
            live_scopes = list_direct_replay_scopes(conn)
            live_scopes.add(_replay_scope(record))
        self._retain_replay_scopes(live_scopes)

    def is_current_replay_scope(self, trigger_id: str, replay_scope: str) -> bool:
        """Return whether ``replay_scope`` still authenticates deliveries for ``trigger_id``."""
        record = self.get_record(trigger_id)
        return record is not None and not _is_external_trigger_expired(record) and _replay_scope(record) == replay_scope

    def delivery_snapshot(
        self,
        trigger_id: str,
        *,
        config: Config,
        config_generation: int,
    ) -> TriggerDeliverySnapshot | None:
        """Return one delivery snapshot after revalidating against current config."""
        record = self.get_record(trigger_id)
        if record is None or _is_external_trigger_expired(record):
            return None
        try:
            self._validate_record_against_config(record, config)
        except ExternalTriggerStoreError as exc:
            raise ExternalTriggerRecordNotDeliverableError(str(exc)) from exc
        policy = config.triggers
        resolved_room_id = resolve_room_id(record.target.room_id, self._runtime_paths)
        return TriggerDeliverySnapshot(
            trigger_id=record.trigger_id,
            uid=record.uid,
            version=record.version,
            auth_epoch=record.auth_epoch,
            config_generation=config_generation,
            enabled=record.enabled,
            description=record.description,
            owner_user_id=record.owner_user_id,
            created_by_agent_name=record.created_by_agent_name,
            created_in_room_id=record.created_in_room_id,
            created_in_thread_id=record.created_in_thread_id,
            target=record.target,
            resolved_room_id=resolved_room_id,
            auth=record.auth,
            key_id=record.key_id,
            public_key=record.public_key,
            public_key_fingerprint=record.public_key_fingerprint,
            capability_token_hash=record.capability_token_hash,
            delivery_mode=record.delivery_mode,
            allowed_kinds=record.allowed_kinds,
            replay_window_seconds=min(record.replay_window_seconds, policy.max_replay_window_seconds),
            max_body_bytes=min(record.max_body_bytes, policy.max_body_bytes),
            replay_scope=_replay_scope(record),
        )

    def _require_owned_record(
        self,
        conn: sqlite3.Connection,
        trigger_id: str,
        actor_user_id: str,
        config: Config,
        *,
        now: int,
        allow_admin: bool = True,
        authorize: Callable[[ExternalTriggerRecord], None] | None = None,
    ) -> ExternalTriggerRecord:
        record = select_direct_trigger_row(conn, trigger_id)
        if record is None or _is_expired_single_use(record, now=now):
            msg = f"external trigger not found: {trigger_id}"
            raise ExternalTriggerStoreError(msg)
        if authorize is not None:
            authorize(record)
        actor_ids = equivalent_requester_ids(actor_user_id, config, self._runtime_paths)
        if record.owner_user_id in actor_ids or (
            allow_admin and is_external_trigger_administrator(config, self._runtime_paths, actor_user_id)
        ):
            return record
        msg = "external trigger can only be changed by its owner"
        if allow_admin:
            msg += " or an external trigger admin"
        raise ExternalTriggerStoreError(msg)

    def _validate_record_against_config(self, record: ExternalTriggerRecord, config: Config) -> None:
        require_human_owner(record.owner_user_id, config, self._runtime_paths)
        _validate_target(record, config, self._runtime_paths)

    def _has_any_store_file(self) -> bool:
        try:
            return self._db_path.exists() or self._legacy_path.exists()
        except OSError as exc:
            msg = "invalid external trigger store"
            raise ExternalTriggerStoreError(msg) from exc

    def _ensure_ready_for_read(self) -> bool:
        if not self._has_any_store_file():
            return False
        try:
            ensure_trigger_registry_database(self._control_state_root)
        except TriggerRegistryError as exc:
            msg = str(exc) if "invalid" in str(exc) else "invalid external trigger store"
            raise ExternalTriggerStoreError(msg) from exc
        return True

    def _ensure_ready_for_write(self) -> None:
        try:
            ensure_trigger_registry_database(self._control_state_root)
        except TriggerRegistryError as exc:
            raise ExternalTriggerStoreError(str(exc)) from exc

    @contextmanager
    def _read_connection(self) -> Iterator[sqlite3.Connection]:
        try:
            with closing(trigger_registry.connect_trigger_registry(self._db_path)) as conn:
                yield conn
        except ExternalTriggerStoreError:
            raise
        except TriggerRegistryError as exc:
            raise ExternalTriggerStoreError(str(exc)) from exc
        except (sqlite3.Error, OSError) as exc:
            msg = "invalid external trigger store"
            raise ExternalTriggerStoreError(msg) from exc

    @contextmanager
    def _write_transaction(self) -> Iterator[sqlite3.Connection]:
        self._ensure_ready_for_write()
        try:
            with closing(trigger_registry.connect_trigger_registry(self._db_path)) as conn, begun(conn, write=True):
                yield conn
        except ExternalTriggerStoreError:
            raise
        except TriggerRegistryError as exc:
            raise ExternalTriggerStoreError(str(exc)) from exc
        except (sqlite3.Error, OSError) as exc:
            msg = "external trigger store is unavailable"
            raise ExternalTriggerStoreError(msg) from exc

    def _retain_replay_scopes(self, live_scopes: set[str]) -> None:
        try:
            self._replay_store.retain_scopes(live_scopes)
        except OSError as exc:
            msg = "external trigger store is unavailable"
            raise ExternalTriggerStoreError(msg) from exc


def _read_sqlite_active_direct_triggers_readonly(
    db_path: Path,
    *,
    now: int,
) -> tuple[dict[str, ExternalTriggerRecord], bool]:
    if not db_path.is_file():
        return {}, False
    with closing(trigger_registry.connect_trigger_registry_readonly(db_path)) as conn:
        records = (
            {record.trigger_id: record for record in list_direct_trigger_rows(conn, only_active_at=now)}
            if table_exists(conn, "direct_triggers")
            else {}
        )
        legacy_migrated = has_applied_migration(conn, LEGACY_EXTERNAL_TRIGGERS_MIGRATION_NAME)
    return records, legacy_migrated


def list_active_external_triggers_readonly(runtime_paths: RuntimePaths, *, now: int) -> list[ExternalTriggerRecord]:
    """Read active direct triggers without creating files, taking write locks, or pruning records."""
    root = runtime_paths.control_state_root
    if root is None:
        return []
    db_path = trigger_registry_db_path(root)
    legacy_path = legacy_external_triggers_path(root)
    try:
        records_by_id, legacy_migrated = _read_sqlite_active_direct_triggers_readonly(db_path, now=now)
        if not legacy_migrated and legacy_path.is_file():
            for record in read_legacy_external_triggers_readonly(legacy_path):
                if (
                    record.trigger_id not in records_by_id
                    and record.enabled
                    and not _is_external_trigger_expired(record, now=now)
                ):
                    records_by_id[record.trigger_id] = record
    except ExternalTriggerStoreError:
        raise
    except TriggerRegistryError as exc:
        raise ExternalTriggerStoreError(str(exc)) from exc
    except (sqlite3.Error, OSError) as exc:
        msg = "invalid external trigger store"
        raise ExternalTriggerStoreError(msg) from exc
    return list(records_by_id.values())


def external_trigger_replay_store(control_state_root: Path) -> DeliveryReplayStore:
    """Return the replay store for external trigger deliveries, including the shared file older releases wrote."""
    state_dir = control_state_root / LEGACY_EXTERNAL_TRIGGERS_DIR
    return DeliveryReplayStore(root=state_dir / "replay", legacy_shared_file=state_dir / "replay.json")


def _replay_scope(record: ExternalTriggerRecord) -> str:
    """Return the replay scope that one trigger's current signing key authenticates."""
    return f"{record.uid}:{record.auth_epoch}"


def _validate_trigger_id(trigger_id: str) -> None:
    """Validate one route-safe trigger id."""
    normalized = non_empty_stripped(trigger_id, field_name="trigger_id")
    if re.fullmatch(TRIGGER_ID_PATTERN, normalized) is None:
        msg = "trigger_id must contain only ASCII letters, digits, underscore, or hyphen"
        raise ExternalTriggerStoreError(msg)


def _normalize_public_key(public_key: str) -> tuple[str, bytes]:
    """Normalize one Ed25519 public key to canonical base64 of its raw 32 bytes."""
    try:
        return normalize_trigger_public_key(public_key)
    except ValueError as exc:
        raise ExternalTriggerStoreError(str(exc)) from exc


def public_key_fingerprint(public_key: str) -> str:
    """Return the stable fingerprint for one Ed25519 public key in any accepted format."""
    _normalized, public_key_bytes = _normalize_public_key(public_key)
    return public_key_fingerprint_from_bytes(public_key_bytes)


def require_human_owner(owner_user_id: str, config: Config, runtime_paths: RuntimePaths) -> None:
    """Require an external human owner, not a managed bot identity."""
    MatrixID.parse(owner_user_id)
    if not is_human_requester_id(owner_user_id, config, runtime_paths):
        msg = "external trigger owner must be a human requester"
        raise ExternalTriggerStoreError(msg)


def _validate_target(record: ExternalTriggerRecord, config: Config, runtime_paths: RuntimePaths) -> None:
    """Require a configured entity and a deliverable room target."""
    target = record.target
    if target.agent not in config.agents and target.agent not in config.teams:
        msg = f"external trigger target references unknown agent or team: {target.agent}"
        raise ExternalTriggerStoreError(msg)
    # Delivery reads the room through MindRoom's record, so an alias it cannot map would never deliver.
    if not names_room(config, target.room_id, runtime_paths):
        msg = "external trigger target room must be a room key MindRoom manages, that room's full alias, or a ! room ID"
        raise ExternalTriggerStoreError(msg)
    if target.room_id in get_rooms_for_entity(target.agent, config):
        return
    resolved_room_id = resolve_room_id(target.room_id, runtime_paths)
    configured_entities = configured_routable_entity_names_for_room(
        config,
        resolved_room_id,
        runtime_paths,
        room_aliases=(target.room_id,),
    )
    if target.agent in configured_entities:
        return
    # A room with configured responders answers only them, so another agent's trigger there would never be answered.
    if not configured_entities and _targets_own_current_room(record, config, runtime_paths):
        return
    msg = "external trigger target room must already be configured for the target entity"
    raise ExternalTriggerStoreError(msg)


def _targets_own_current_room(
    record: ExternalTriggerRecord,
    config: Config,
    runtime_paths: RuntimePaths,
) -> bool:
    """Allow a private, personal, or created agent's own trigger for the dynamic room it was created in."""
    target = record.target
    if target.agent != record.created_by_agent_name:
        return False
    agent_config = config.agents.get(target.agent)
    if agent_config is None or (agent_config.private is None and config.generated_agent(target.agent) is None):
        return False
    return _room_ids_match(target.room_id, record.created_in_room_id, runtime_paths)


def _room_ids_match(left: str, right: str, runtime_paths: RuntimePaths) -> bool:
    """Return whether two room references match after best-effort alias resolution."""
    if left == right:
        return True
    return resolve_room_id(left, runtime_paths) == resolve_room_id(right, runtime_paths)


def _validate_record_update(record: ExternalTriggerRecord, **updates: object) -> ExternalTriggerRecord:
    """Build a new record, validating every changed field."""
    return ExternalTriggerRecord.model_validate(record.model_dump() | updates)
