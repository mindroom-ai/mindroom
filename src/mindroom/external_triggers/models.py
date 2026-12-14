"""Request and response models for external triggers."""

from __future__ import annotations

import json
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationInfo, field_validator

from mindroom.config.validation import non_empty_stripped

__all__ = [
    "HEARTBEAT_TRIGGER_KIND",
    "MAX_REPLAY_KEY_BYTES",
    "ExternalTriggerAcceptedResponse",
    "ExternalTriggerPayload",
    "replay_key_too_large",
]

HEARTBEAT_TRIGGER_KIND = "trigger.heartbeat"

# Event ids, thread keys, and signature nonces are retained in a shared JSON store
# that escapes every non-ASCII character, so limit them by their stored size.
MAX_REPLAY_KEY_BYTES = 256


def replay_key_too_large(value: str) -> bool:
    """Return whether one replay key would occupy more than the limit in the replay store."""
    return len(json.dumps(value)) - 2 > MAX_REPLAY_KEY_BYTES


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
        """Reject blank or oversized thread keys; ``None`` keeps per-delivery threads."""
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
