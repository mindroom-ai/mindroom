"""Models for direct (external) triggers and shared Matrix target placement."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable
from typing import Any, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, ValidationInfo, field_validator, model_validator

from mindroom.config.triggers import normalize_ed25519_public_key
from mindroom.config.validation import non_empty_stripped
from mindroom.matrix.identity import MatrixID

HEARTBEAT_TRIGGER_KIND = "trigger.heartbeat"
TRIGGER_ID_PATTERN = r"^[a-zA-Z0-9_-]+$"
MIN_HEARTBEAT_INTERVAL_SECONDS = 30
MAX_HEARTBEAT_INTERVAL_SECONDS = 7 * 86400

# Event ids, thread keys, and signature nonces are retained in a shared JSON store
# that escapes every non-ASCII character, so limit them by their stored size.
MAX_REPLAY_KEY_BYTES = 256


def replay_key_too_large(value: str) -> bool:
    """Return whether one replay key would occupy more than the limit in the replay store."""
    return len(json.dumps(value)) - 2 > MAX_REPLAY_KEY_BYTES


def public_key_fingerprint_from_bytes(public_key_bytes: bytes) -> str:
    """Return the stable SHA-256 fingerprint for raw 32-byte Ed25519 key material."""
    return f"sha256:{hashlib.sha256(public_key_bytes).hexdigest()}"


def normalize_trigger_public_key(public_key: str) -> tuple[str, bytes]:
    """Normalize one Ed25519 public key to canonical base64 and raw 32 bytes."""
    return normalize_ed25519_public_key(non_empty_stripped(public_key, field_name="public_key"))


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
        return None if value is None else non_empty_stripped(value, field_name="thread_id")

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
            _, public_key_bytes = normalize_trigger_public_key(self.public_key)
            if self.public_key_fingerprint != public_key_fingerprint_from_bytes(public_key_bytes):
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


def direct_replay_scope(record: ExternalTriggerRecord) -> str:
    """Return the replay scope identifier for one direct trigger record."""
    return f"{record.uid}:{record.auth_epoch}"


def is_expired_single_use_direct_trigger(record: ExternalTriggerRecord, *, now: int) -> bool:
    """Return whether one direct trigger is a single-use callback whose expiry deadline has passed."""
    return record.delivery_mode == "single_use" and record.expires_at is not None and now >= record.expires_at


class ExternalTriggerPayload(BaseModel):
    """External trigger request body."""

    model_config = ConfigDict(extra="forbid")

    kind: str
    message: str = Field(default="", validate_default=True)
    event_id: str | None = None
    title: str | None = None
    thread_key: str | None = None
    data: dict[str, Any] = Field(default_factory=dict)

    @field_validator("kind")
    @classmethod
    def validate_kind(cls, value: str) -> str:
        """Reject empty trigger kinds."""
        return non_empty_stripped(value, field_name="kind")

    @field_validator("message")
    @classmethod
    def validate_message(cls, value: str, info: ValidationInfo) -> str:
        """Reject empty messages except for heartbeat deliveries."""
        if (info.data or {}).get("kind") == HEARTBEAT_TRIGGER_KIND:
            return value.strip()
        return non_empty_stripped(value, field_name="message")

    @field_validator("event_id")
    @classmethod
    def validate_event_id(cls, value: str | None) -> str | None:
        """Reject event ids too large to retain in the replay store."""
        if value is not None and replay_key_too_large(value):
            msg = f"event_id must be at most {MAX_REPLAY_KEY_BYTES} bytes once JSON-escaped"
            raise ValueError(msg)
        return value

    @field_validator("thread_key")
    @classmethod
    def validate_thread_key(cls, value: str | None) -> str | None:
        """Reject empty or oversized thread routing keys."""
        if value is None:
            return None
        stripped = non_empty_stripped(value, field_name="thread_key")
        if replay_key_too_large(stripped):
            msg = f"thread_key must be at most {MAX_REPLAY_KEY_BYTES} bytes once JSON-escaped"
            raise ValueError(msg)
        return stripped


class ExternalTriggerAcceptedResponse(BaseModel):
    """API response for an accepted external trigger."""

    accepted: bool
    duplicate: bool = False
    trigger_id: str
    event_id: str
    matrix_event_id: str | None = None
