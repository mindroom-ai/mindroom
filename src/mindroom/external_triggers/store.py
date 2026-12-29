"""Primary-runtime store for tool-managed external triggers."""

from __future__ import annotations

import hashlib
import json
import re
import time
import uuid
from collections.abc import Iterable
from types import EllipsisType
from typing import TYPE_CHECKING, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from mindroom.authorization import administrators_pass_access
from mindroom.config.triggers import normalize_ed25519_public_key
from mindroom.config.validation import non_empty_stripped
from mindroom.delivery_replay import DeliveryReplayStore
from mindroom.durable_write import write_json_file_durable
from mindroom.entity_resolution import configured_routable_entity_names_for_room, names_room
from mindroom.entity_rooms import get_rooms_for_entity
from mindroom.external_triggers.policy import is_external_trigger_administrator
from mindroom.file_locks import advisory_file_lock
from mindroom.matrix.identity import MatrixID
from mindroom.matrix.state import resolve_room_id
from mindroom.requester_identity import (
    equivalent_requester_ids,
    is_human_requester_id,
    resolve_human_requester_alias,
)

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths

__all__ = [
    "MAX_HEARTBEAT_INTERVAL_SECONDS",
    "MIN_HEARTBEAT_INTERVAL_SECONDS",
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
]

_TRIGGER_ID_PATTERN = r"^[a-zA-Z0-9_-]+$"
_TRIGGER_RECORDS_VERSION = 1
_EXTERNAL_TRIGGER_STATE_DIR = "external_triggers"
_TRIGGER_RECORDS_FILENAME = "triggers.json"
MIN_HEARTBEAT_INTERVAL_SECONDS = 30
MAX_HEARTBEAT_INTERVAL_SECONDS = 7 * 86400


class ExternalTriggerStoreError(RuntimeError):
    """Raised when trigger records cannot be read or trusted."""


class ExternalTriggerRecordNotDeliverableError(ExternalTriggerStoreError):
    """Raised when a stored trigger is no longer deliverable under current config."""


class ExternalTriggerTarget(BaseModel):
    """Resolved target for one external trigger."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    room_id: str = Field(description="Configured room key, that room's full alias, or Matrix room ID")
    thread_id: str | None = Field(default=None, description="Optional Matrix thread event ID")
    agent: str = Field(description="Agent or team name to mention")
    new_thread: bool = Field(default=False, description="Whether the trigger starts a new thread")
    reopen_on_fire: bool = Field(
        default=False,
        description="Whether to clear the resolved tag on the targeted thread before delivery",
    )
    silent: bool = False
    draft_only: bool = False

    @field_validator("room_id", "agent")
    @classmethod
    def validate_required_text(cls, value: str) -> str:
        """Reject empty target fields."""
        return non_empty_stripped(value, field_name="target")

    @field_validator("thread_id")
    @classmethod
    def validate_thread_id(cls, value: str | None) -> str | None:
        """Reject empty thread IDs."""
        if value is None:
            return None
        return non_empty_stripped(value, field_name="thread_id")

    @model_validator(mode="after")
    def validate_thread_placement(self) -> ExternalTriggerTarget:
        """Reject conflicting thread placement modes."""
        if self.draft_only and (self.silent or not self.reopen_on_fire):
            msg = "Draft-only triggers require silent=False and reopen_on_fire=True."
            raise ValueError(msg)
        if self.silent and self.new_thread:
            msg = "Silent triggers cannot use new_thread=True; target a fixed thread or the room timeline instead."
            raise ValueError(msg)
        if self.new_thread and self.thread_id is not None:
            msg = "thread_id and new_thread are mutually exclusive"
            raise ValueError(msg)
        return self


class ExternalTriggerRecord(BaseModel):
    """Durable trigger record owned by one Matrix user."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    trigger_id: str = Field(pattern=_TRIGGER_ID_PATTERN)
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
            fingerprint = public_key_fingerprint(self.public_key)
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


class _SerializedTriggerRecords(BaseModel):
    """On-disk trigger records payload."""

    model_config = ConfigDict(extra="forbid")

    version: int = _TRIGGER_RECORDS_VERSION
    triggers: dict[str, ExternalTriggerRecord] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_record_keys(self) -> _SerializedTriggerRecords:
        """Keep map keys and embedded trigger IDs aligned."""
        if self.version != _TRIGGER_RECORDS_VERSION:
            msg = "unsupported external trigger store version"
            raise ValueError(msg)
        for trigger_id, record in self.triggers.items():
            if trigger_id != record.trigger_id:
                msg = "external trigger record key does not match trigger_id"
                raise ValueError(msg)
        return self

    def drop_expired_single_use(self, *, now: int) -> bool:
        """Remove expired callbacks in memory and report whether anything changed."""
        expired = [
            trigger_id for trigger_id, record in self.triggers.items() if _is_expired_single_use(record, now=now)
        ]
        for trigger_id in expired:
            del self.triggers[trigger_id]
        return bool(expired)


def _read_trigger_records(path: Path) -> _SerializedTriggerRecords:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        return _SerializedTriggerRecords.model_validate(raw)
    except FileNotFoundError:
        return _SerializedTriggerRecords()
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        msg = "invalid external trigger store"
        raise ExternalTriggerStoreError(msg) from exc


class ExternalTriggerStore:
    """JSON-backed trigger record store under primary control state."""

    def __init__(self, runtime_paths: RuntimePaths) -> None:
        """Bind the store to one primary runtime path set."""
        if runtime_paths.control_state_root is None:
            msg = "External trigger store requires primary control state"
            raise ExternalTriggerStoreError(msg)
        self._runtime_paths = runtime_paths
        self._root = runtime_paths.control_state_root / _EXTERNAL_TRIGGER_STATE_DIR
        self._store_path = self._root / _TRIGGER_RECORDS_FILENAME
        self._lock_path = self._root / f"{_TRIGGER_RECORDS_FILENAME}.lock"
        self._replay_store = external_trigger_replay_store(runtime_paths.control_state_root)

    @property
    def store_path(self) -> Path:
        """Return the on-disk trigger store path."""
        return self._store_path

    def get_record(self, trigger_id: str, *, now: int | None = None) -> ExternalTriggerRecord | None:
        """Return one trigger record by ID, treating expired callbacks as absent."""
        with advisory_file_lock(self._lock_path, exclusive=False):
            record = self._read_records().triggers.get(trigger_id)
            return None if record is None or _is_expired_single_use(record, now=now) else record

    def list_records(self, *, owner_user_id: str | None = None, now: int | None = None) -> list[ExternalTriggerRecord]:
        """Return trigger records except expired callbacks, optionally filtered by owner."""
        with advisory_file_lock(self._lock_path, exclusive=False):
            records = self._read_records()
        current_time = int(time.time()) if now is None else now
        return [
            record
            for record in records.triggers.values()
            if (owner_user_id is None or record.owner_user_id == owner_user_id)
            and not _is_expired_single_use(record, now=current_time)
        ]

    def prune_expired_single_use_and_list(self, *, now: int | None = None) -> list[ExternalTriggerRecord]:
        """Prune expired callbacks and avoid writes that would needlessly drop retained replay scopes."""
        with advisory_file_lock(self._lock_path, exclusive=False):
            records = self._read_records()
            current_time = int(time.time()) if now is None else now
            if not any(_is_expired_single_use(record, now=current_time) for record in records.triggers.values()):
                return list(records.triggers.values())
        with advisory_file_lock(self._lock_path):
            records = self._read_records()
            if records.drop_expired_single_use(now=current_time):
                self._write_records(records)
            return list(records.triggers.values())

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
            public_key_fingerprint=_public_key_fingerprint_from_bytes(public_key_bytes),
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
        """Validate and durably insert one new trigger record."""
        self._validate_record_against_config(record, config)
        with advisory_file_lock(self._lock_path):
            records = self._read_records()
            records.drop_expired_single_use(now=int(time.time()))
            if record.trigger_id in records.triggers:
                msg = f"external trigger already exists: {record.trigger_id}"
                raise ExternalTriggerStoreError(msg)
            owner_count = sum(
                1 for existing in records.triggers.values() if existing.owner_user_id == record.owner_user_id
            )
            if owner_count >= config.triggers.max_triggers_per_owner:
                msg = "external trigger owner quota exceeded"
                raise ExternalTriggerStoreError(msg)
            records.triggers[record.trigger_id] = record
            self._write_records(records)
        return record

    def update_settings(
        self,
        trigger_id: str,
        *,
        heartbeat_interval_seconds: int | None | EllipsisType = ...,
        silent: bool | None = None,
        draft_only: bool | None = None,
        reopen_on_fire: bool | None = None,
        actor_user_id: str,
        config: Config,
        authorize: Callable[[ExternalTriggerRecord], None] | None = None,
    ) -> ExternalTriggerRecord:
        """Patch delivery or heartbeat settings as the trigger owner."""
        with advisory_file_lock(self._lock_path):
            records = self._read_records()
            record = self._require_owned_record(
                records,
                trigger_id,
                actor_user_id,
                config,
                allow_admin=False,
                authorize=authorize,
            )
            updates: dict[str, object] = {}
            if not isinstance(heartbeat_interval_seconds, EllipsisType):
                if record.delivery_mode != "reusable":
                    msg = "Heartbeat monitoring is only supported for reusable triggers."
                    raise ExternalTriggerStoreError(msg)
                updates["heartbeat_interval_seconds"] = heartbeat_interval_seconds
                if heartbeat_interval_seconds is None:
                    updates["heartbeat_alerted_at"] = None
            target_updates = {
                key: value
                for key, value in {"silent": silent, "draft_only": draft_only, "reopen_on_fire": reopen_on_fire}.items()
                if value is not None
            }
            if draft_only is True:
                target_updates.setdefault("reopen_on_fire", True)
            if target_updates:
                updates["target"] = record.target.model_dump() | target_updates
            updated = _validate_record_update(
                record,
                **updates,
                version=record.version + 1,
                updated_at=int(time.time()),
            )
            records.triggers[trigger_id] = updated
            self._write_records(records)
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
        with advisory_file_lock(self._lock_path):
            records = self._read_records()
            record = self._require_owned_record(records, trigger_id, actor_user_id, config, authorize=authorize)
            updated = _validate_record_update(
                record,
                enabled=enabled,
                heartbeat_alerted_at=record.heartbeat_alerted_at if enabled else None,
                version=record.version + 1,
                updated_at=int(time.time()),
            )
            records.triggers[trigger_id] = updated
            self._write_records(records)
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
        with advisory_file_lock(self._lock_path):
            records = self._read_records()
            record = self._require_owned_record(records, trigger_id, actor_user_id, config, authorize=authorize)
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
                public_key_fingerprint=_public_key_fingerprint_from_bytes(public_key_bytes),
                version=record.version + 1,
                updated_at=int(time.time()),
            )
            records.triggers[trigger_id] = updated
            self._write_records(records)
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
        with advisory_file_lock(self._lock_path):
            records = self._read_records()
            self._require_owned_record(records, trigger_id, actor_user_id, config, authorize=authorize)
            records.triggers.pop(trigger_id)
            self._write_records(records)

    def record_fired(self, trigger_id: str, *, expected_uid: str, fired_at: int) -> bool:
        """Record successful delivery if the trigger still exists, returning whether it was quiet."""
        return self._record_activity(trigger_id, expected_uid=expected_uid, timestamp=fired_at, heartbeat=False)

    def record_heartbeat(self, trigger_id: str, *, expected_uid: str, heartbeat_at: int) -> bool:
        """Record an authenticated heartbeat, returning whether the trigger was quiet."""
        return self._record_activity(trigger_id, expected_uid=expected_uid, timestamp=heartbeat_at, heartbeat=True)

    def _record_activity(self, trigger_id: str, *, expected_uid: str, timestamp: int, heartbeat: bool) -> bool:
        with advisory_file_lock(self._lock_path):
            records = self._read_records()
            record = records.triggers.get(trigger_id)
            if record is None or record.uid != expected_uid:
                return False
            if heartbeat and (not record.enabled or record.delivery_mode != "reusable"):
                return False
            records.triggers[trigger_id] = _validate_record_update(
                record,
                last_fired_at=record.last_fired_at if heartbeat else timestamp,
                last_heartbeat_at=timestamp if heartbeat else record.last_heartbeat_at,
                heartbeat_alerted_at=None,
            )
            self._write_records(records)
            return record.heartbeat_alerted_at is not None

    def mark_heartbeat_alerted(
        self,
        trigger_id: str,
        *,
        expected_uid: str,
        expected_anchor: int,
        alerted_at: int,
    ) -> bool:
        """Mark a quiet period alerted only if the enabled, armed trigger is unchanged."""
        with advisory_file_lock(self._lock_path):
            records = self._read_records()
            record = records.triggers.get(trigger_id)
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
            records.triggers[trigger_id] = _validate_record_update(record, heartbeat_alerted_at=alerted_at)
            self._write_records(records)
            return True

    def consume_single_use(self, trigger_id: str, *, expected_uid: str) -> None:
        """Delete the same single-use trigger that produced a delivery snapshot."""
        with advisory_file_lock(self._lock_path):
            records = self._read_records()
            record = records.triggers.get(trigger_id)
            if record is None:
                return
            if record.uid != expected_uid or record.delivery_mode != "single_use":
                msg = "single-use trigger changed before it could be consumed"
                raise ExternalTriggerStoreError(msg)
            records.triggers.pop(trigger_id)
            # Lets a concurrent duplicate get a duplicate answer until the next trigger write; the delivery path's current-scope check is what refuses it.
            self._write_records(records, retained_scope=_replay_scope(record))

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
        records: _SerializedTriggerRecords,
        trigger_id: str,
        actor_user_id: str,
        config: Config,
        *,
        allow_admin: bool = True,
        authorize: Callable[[ExternalTriggerRecord], None] | None = None,
    ) -> ExternalTriggerRecord:
        record = records.triggers.get(trigger_id)
        if record is None or _is_expired_single_use(record):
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

    def _read_records(self) -> _SerializedTriggerRecords:
        return _read_trigger_records(self._store_path)

    def _write_records(self, records: _SerializedTriggerRecords, *, retained_scope: str | None = None) -> None:
        """Publish ``records``, then drop the replay records of every scope but theirs and ``retained_scope``."""
        live_scopes = {_replay_scope(record) for record in records.triggers.values()}
        if retained_scope is not None:
            live_scopes.add(retained_scope)
        try:
            write_json_file_durable(
                self._store_path,
                records.model_dump(mode="json"),
                temp_dir=self._root,
                indent=2,
                sort_keys=True,
            )
            self._replay_store.retain_scopes(live_scopes)
        except OSError as exc:
            msg = "external trigger store is unavailable"
            raise ExternalTriggerStoreError(msg) from exc


def list_active_external_triggers_readonly(runtime_paths: RuntimePaths, *, now: int) -> list[ExternalTriggerRecord]:
    """Read active triggers from the atomically published snapshot, without taking a lock or pruning records."""
    root = runtime_paths.control_state_root
    if root is None:
        return []
    store_path = root / _EXTERNAL_TRIGGER_STATE_DIR / _TRIGGER_RECORDS_FILENAME
    records = _read_trigger_records(store_path).triggers.values()
    return [record for record in records if record.enabled and not _is_external_trigger_expired(record, now=now)]


def external_trigger_replay_store(control_state_root: Path) -> DeliveryReplayStore:
    """Return the replay store for external trigger deliveries, including the shared file older releases wrote."""
    state_dir = control_state_root / _EXTERNAL_TRIGGER_STATE_DIR
    return DeliveryReplayStore(root=state_dir / "replay", legacy_shared_file=state_dir / "replay.json")


def _replay_scope(record: ExternalTriggerRecord) -> str:
    """Return the replay scope that one trigger's current signing key authenticates."""
    return f"{record.uid}:{record.auth_epoch}"


def _validate_trigger_id(trigger_id: str) -> None:
    """Validate one route-safe trigger id."""
    normalized = non_empty_stripped(trigger_id, field_name="trigger_id")
    if re.fullmatch(_TRIGGER_ID_PATTERN, normalized) is None:
        msg = "trigger_id must contain only ASCII letters, digits, underscore, or hyphen"
        raise ExternalTriggerStoreError(msg)


def _normalize_public_key(public_key: str) -> tuple[str, bytes]:
    """Normalize one Ed25519 public key to canonical base64 of its raw 32 bytes."""
    normalized_input = non_empty_stripped(public_key, field_name="public_key")
    try:
        return normalize_ed25519_public_key(normalized_input)
    except ValueError as exc:
        raise ExternalTriggerStoreError(str(exc)) from exc


def public_key_fingerprint(public_key: str) -> str:
    """Return the stable fingerprint for one Ed25519 public key in any accepted format."""
    _normalized, public_key_bytes = _normalize_public_key(public_key)
    return _public_key_fingerprint_from_bytes(public_key_bytes)


def _public_key_fingerprint_from_bytes(public_key_bytes: bytes) -> str:
    return f"sha256:{hashlib.sha256(public_key_bytes).hexdigest()}"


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
