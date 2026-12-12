"""Reminder records and the shared validation for HTTP and agent tools."""

from __future__ import annotations

import ipaddress
import re
import time
from datetime import UTC, datetime, timedelta
from enum import StrEnum
from typing import Annotated, Literal, Self

from pydantic import (
    AfterValidator,
    AwareDatetime,
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    StrictStr,
    model_validator,
)

from mindroom.matrix_identifiers import is_concrete_matrix_user_id

__all__ = [
    "DeliveryError",
    "EventID",
    "PublicStatus",
    "ReminderCreateRequest",
    "ReminderListResponse",
    "ReminderPublic",
    "ReminderRecord",
    "ReminderUpdateRequest",
    "RoomID",
    "due_at_ms",
    "room_id",
    "user_id",
    "utc_now_ms",
]

_EPOCH = datetime(1970, 1, 1, tzinfo=UTC)
_PAST_GRACE_MS = 60_000
_SERVER_NAME_PATTERN = re.compile(
    r"(?:\[([0-9A-Fa-f:.]{2,45})\]|([A-Za-z0-9-]{1,63}(?:\.[A-Za-z0-9-]{1,63})*))(?::(\d{1,5}))?",
)


def _valid_matrix_server_name(server_name: str) -> bool:
    """Check the Matrix server_name grammar without depending on the Matrix runtime."""
    match = _SERVER_NAME_PATTERN.fullmatch(server_name)
    if match is None:
        return False
    ipv6, dns, port = match.groups("")
    if port and int(port) > 65535:
        return False
    if not ipv6:
        return len(dns) <= 255
    try:
        ipaddress.IPv6Address(ipv6)
    except ValueError:
        return False
    return True


def _matrix_id(value: str, sigil: str) -> str:
    localpart, separator, server = value[1:].partition(":")
    has_server = _valid_matrix_server_name(server) if separator else sigil != "@"
    if sigil == "!" and not separator:
        # Room versions starting with v12 use the URL-safe hash of the create event.
        pattern = r"[A-Za-z0-9_-]{43}"
    elif sigil == "@":
        pattern = r"[!-9;-~]+"  # Historical localparts, excluding colon and whitespace.
    else:
        pattern = r"[A-Za-z0-9._+/=-]+"
    if (
        not value.isascii()
        or len(value) > 255
        or not value.startswith(sigil)
        or not has_server
        or not re.fullmatch(pattern, localpart)
        or (sigil == "@" and not is_concrete_matrix_user_id(value))
    ):
        msg = "Invalid Matrix ID."
        raise ValueError(msg)
    return value


def room_id(value: str) -> str:
    """Validate a concrete Matrix room ID, not an alias."""
    return _matrix_id(value, "!")


def _event_id(value: str) -> str:
    """Validate a concrete Matrix event ID (including legacy server-qualified IDs)."""
    return _matrix_id(value, "$")


def user_id(value: str) -> str:
    """Validate a concrete Matrix user ID at the storage boundary."""
    return _matrix_id(value, "@")


def _datetime_input(value: object) -> object:
    if not isinstance(value, datetime) and (not isinstance(value, str) or "T" not in value.upper()):
        msg = "due_at must be an ISO-8601 datetime with a time zone."
        raise ValueError(msg)
    return value


def _utc(value: datetime) -> datetime:
    try:
        return value.astimezone(UTC)
    except OverflowError as exc:
        msg = "due_at is outside the supported UTC range."
        raise ValueError(msg) from exc


def utc_now_ms() -> int:
    """Return wall-clock UTC milliseconds for durable timestamps."""
    return time.time_ns() // 1_000_000


def due_at_ms(value: datetime, now_ms: int) -> int:
    """Convert a validated datetime, accepting a small clock-skew grace period."""
    millis = (value - _EPOCH) // timedelta(milliseconds=1)
    if millis < now_ms - _PAST_GRACE_MS:
        msg = "due_at must not be more than 60 seconds in the past."
        raise ValueError(msg)
    return millis


RoomID = Annotated[StrictStr, AfterValidator(room_id)]
EventID = Annotated[StrictStr, AfterValidator(_event_id)]
_DueAt = Annotated[AwareDatetime, BeforeValidator(_datetime_input), AfterValidator(_utc)]
_Note = Annotated[StrictStr, Field(max_length=500)]
PublicStatus = Literal["pending", "delivered", "cancelled", "failed"]


class ReminderCreateRequest(BaseModel):
    """Source references only, with an optional user-entered note."""

    model_config = ConfigDict(extra="forbid")

    room_id: RoomID
    event_id: EventID
    thread_root_id: EventID | None = None
    due_at: _DueAt
    note: _Note | None = None


def _require_due_at(value: datetime | None) -> datetime:
    if value is None:
        msg = "due_at cannot be null."
        raise ValueError(msg)
    return value


class ReminderUpdateRequest(BaseModel):
    """A partial update: omitted note is unchanged, explicit null clears it."""

    model_config = ConfigDict(extra="forbid")

    due_at: Annotated[_DueAt | None, AfterValidator(_require_due_at)] = None
    note: _Note | None = None

    @model_validator(mode="after")
    def _require_update(self) -> Self:
        if not self.model_fields_set:
            msg = "Specify due_at or note to update."
            raise ValueError(msg)
        return self


class ReminderPublic(BaseModel):
    """The owner-facing record; no lease, delivery identity or transport errors."""

    reminder_id: str
    room_id: str
    event_id: str
    thread_root_id: str | None
    due_at: datetime
    note: str | None
    status: PublicStatus


class ReminderListResponse(BaseModel):
    """A page of reminders, ordered by due time then ID."""

    items: list[ReminderPublic]
    next_cursor: str | None


class ReminderRecord(BaseModel):
    """One durable row, including the state the scheduler needs to replay safely."""

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    reminder_id: str
    user_id: str
    room_id: str
    event_id: str
    thread_root_id: str | None
    due_at_ms: int
    updated_at_ms: int
    next_attempt_at_ms: int
    note: str | None
    status: Literal["delivering"] | PublicStatus
    revision: int
    attempts: int
    lease_owner: str | None
    lease_token: str | None
    lease_expires_at_ms: int | None
    delivery_room_id: str | None
    delivery_sender_id: str | None
    delivery_device_id: str | None
    last_error_code: str | None

    def public(self) -> ReminderPublic:
        """Project a row without exposing scheduler state."""
        return ReminderPublic(
            reminder_id=self.reminder_id,
            room_id=self.room_id,
            event_id=self.event_id,
            thread_root_id=self.thread_root_id,
            due_at=_EPOCH + timedelta(milliseconds=self.due_at_ms),
            note=self.note,
            status="pending" if self.status == "delivering" else self.status,
        )


class DeliveryError(StrEnum):
    """Bounded codes; never persist details from a transport response or exception."""

    NO_SENDER = "no_sender"
    DM_UNAVAILABLE = "dm_unavailable"
    SEND_FAILED = "send_failed"
    REPLAY_UNSAFE = "replay_unsafe"
    LEASE_EXPIRED = "lease_expired"
