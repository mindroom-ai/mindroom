"""Thread tag state management via Matrix room state events."""

from __future__ import annotations

import asyncio
import json
import math
import re
from collections.abc import Callable, Mapping, Sequence
from contextlib import asynccontextmanager, nullcontext
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any, Protocol, cast
from weakref import WeakValueDictionary

import nio
from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, ValidationError, field_validator

from mindroom.background_tasks import run_coroutine_until_complete
from mindroom.constants import THREAD_TAGS_EVENT_TYPE
from mindroom.logging_config import get_logger
from mindroom.matrix.joined_members import read_joined_members
from mindroom.matrix.room_history_reads import enumerate_room_thread_root_ids, room_thread_mode_from_state_events
from mindroom.matrix.room_power import user_power_level
from mindroom.matrix.room_reconciliation import read_room_creators
from mindroom.matrix.state_failures import StateFailure, state_failure
from mindroom.turn_restrictions import (
    UNRESTRICTED,
    TurnRestrictions,
    has_derived_turn_restrictions_stamp,
    restamp_derived_turn_restrictions,
)

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable
    from contextlib import AbstractAsyncContextManager

logger = get_logger(__name__)

RESOLVED_THREAD_TAG = "resolved"
SNOOZED_THREAD_TAG = "snoozed"
AUTOMATIC_THREAD_TAG_EXCLUSIONS = frozenset({RESOLVED_THREAD_TAG, SNOOZED_THREAD_TAG})
_POWER_LEVELS_EVENT_TYPE = "m.room.power_levels"
_DEFAULT_STATE_EVENT_POWER_LEVEL = 50
_MAX_THREAD_TAG_WRITE_ATTEMPTS = 3
_TAG_NAME_RE = re.compile(r"^[a-z0-9-]{1,50}$")
_PRIORITY_LEVELS = frozenset({"high", "medium", "low"})
_COERCE_SEPARATOR_RE = re.compile(r"[\s_]+")
_COERCE_INVALID_CHARS_RE = re.compile(r"[^a-z0-9-]")
_COERCE_HYPHEN_RUN_RE = re.compile(r"-{2,}")
COERCED_TAG_MAX_LENGTH = 25

__all__ = [
    "AUTOMATIC_THREAD_TAG_EXCLUSIONS",
    "COERCED_TAG_MAX_LENGTH",
    "RESOLVED_THREAD_TAG",
    "SNOOZED_THREAD_TAG",
    "THREAD_TAGS_EVENT_TYPE",
    "SetThreadTagsIfEmptyResult",
    "TagRemovalCallback",
    "TagRemovalTracker",
    "ThreadTagRecord",
    "ThreadTagsError",
    "ThreadTagsListing",
    "ThreadTagsPermissionError",
    "ThreadTagsState",
    "coerce_tag_name",
    "get_thread_tag_content",
    "get_thread_tags",
    "list_tagged_threads",
    "normalize_tag_name",
    "parse_thread_tag_record",
    "parse_thread_tag_state_key",
    "remove_thread_tag",
    "reopen_thread_if_resolved",
    "set_thread_tag",
    "set_thread_tags_if_empty",
    "snooze_until",
    "track_thread_tag_removal",
]

type _ThreadTagMutationKey = tuple[str, str]
type TagRemovalCallback = Callable[[str, str, str], Awaitable[None]]  # event ID, normalized thread root, normalized tag

_thread_tag_mutation_locks: WeakValueDictionary[_ThreadTagMutationKey, asyncio.Lock] = WeakValueDictionary()


class TagRemovalTracker(Protocol):
    """Coordinate observing an empty tombstone with saving its event-ID receipt."""

    def track_tag_removal(
        self,
        room_id: str,
        restrictions: TurnRestrictions,
    ) -> AbstractAsyncContextManager[TagRemovalCallback | None]:
        """Hold observation until the write and receipt have finished."""
        ...


# ARCHITECTURE DECISION: One State Event Per Thread Tag
#
# Each `(thread_root_id, tag)` pair is stored as its own
# `com.mindroom.thread.tags` state event.
# The state key is a JSON array `[thread_root_id, tag]`.
#
# This avoids sibling-tag clobbering under Matrix's last-writer-wins state
# semantics because updating `resolved` no longer rewrites `blocked`,
# `priority`, or any other sibling tag state keys.
#
# Readers accept only this per-tag representation.


class ThreadTagsError(RuntimeError):
    """Raised when thread tag state cannot be read or written."""


class ThreadTagsPermissionError(ThreadTagsError):
    """Raised when a Matrix account lacks the power level to write thread tags."""


class ThreadTagRecord(BaseModel):
    """One tag payload stored for one thread."""

    model_config = ConfigDict(extra="ignore")

    set_by: str
    set_at: datetime
    note: str | None = None
    data: dict[str, Any] = Field(default_factory=dict)
    _state_event: Mapping[str, object] | None = PrivateAttr(default=None)

    @property
    def state_event(self) -> Mapping[str, object] | None:
        """Return the authenticated Matrix wrapper, kept out of serialized tag payloads."""
        return self._state_event

    @field_validator("set_by")
    @classmethod
    def _validate_set_by(cls, value: str) -> str:
        normalized_value = value.strip()
        if not normalized_value:
            msg = "set_by must be a non-empty string."
            raise ValueError(msg)
        return normalized_value

    @field_validator("set_at")
    @classmethod
    def _normalize_set_at(cls, value: datetime) -> datetime:
        if value.tzinfo is None:
            return value.replace(tzinfo=UTC)
        return value

    @field_validator("note", mode="before")
    @classmethod
    def _normalize_note(cls, value: object) -> str | None:
        if value is None:
            return None
        if not isinstance(value, str):
            msg = "note must be a string."
            raise TypeError(msg)

        normalized_value = value.strip()
        if not normalized_value:
            return None
        return normalized_value

    @field_validator("data", mode="before")
    @classmethod
    def _normalize_data(cls, value: object) -> dict[str, Any]:
        if value is None:
            return {}
        return _normalize_object_mapping(value, error_type=TypeError)


class ThreadTagsState(BaseModel):
    """All valid tags stored for one thread root."""

    model_config = ConfigDict(extra="ignore")

    room_id: str
    thread_root_id: str
    tags: dict[str, ThreadTagRecord] = Field(default_factory=dict)


@dataclass(slots=True)
class ThreadTagsListing:
    """Room-wide thread tag listing with optional untagged enumeration metadata."""

    tag_state: dict[str, ThreadTagsState]
    include_untagged: bool
    truncated: bool


@dataclass(frozen=True, slots=True)
class _RoomThreadTagsSnapshot:
    """Current tags plus thread roots with durable tag-state history."""

    tag_state: dict[str, ThreadTagsState]
    observed_thread_root_ids: frozenset[str]
    room_thread_mode: str | None


@dataclass(frozen=True, slots=True)
class SetThreadTagsIfEmptyResult:
    """Outcome of one conditional automatic-tag batch."""

    had_existing_tags: bool
    applied_tags: tuple[str, ...]
    skipped_due_to_prior_mutation: bool = False


def _thread_tag_mutation_lock(room_id: str, thread_root_id: str) -> asyncio.Lock:
    """Return the process-local mutation lock shared by all clients for one thread."""
    key = room_id, thread_root_id
    lock = _thread_tag_mutation_locks.get(key)
    if lock is None:
        lock = asyncio.Lock()
        _thread_tag_mutation_locks[key] = lock
    return lock


def _parse_timestamp(value: object) -> datetime | None:
    """Parse an ISO-8601 timestamp into an aware datetime."""
    if not isinstance(value, str) or not value:
        return None

    try:
        parsed = datetime.fromisoformat(value)
    except ValueError:
        return None

    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=UTC)
    return parsed


def _parse_utc_timestamp(value: object) -> datetime | None:
    """Parse an ISO-8601 timestamp into UTC, or None when it is invalid or falls outside the UTC range."""
    parsed = _parse_timestamp(value)
    if parsed is None:
        return None
    try:
        return parsed.astimezone(UTC)
    except OverflowError:
        return None


def _parse_power_level(value: object) -> int | None:
    """Return one Matrix power level value when it is a real integer."""
    if type(value) is not int:
        return None
    return value


def _normalize_non_empty_string(value: object) -> str | None:
    """Return a stripped non-empty string."""
    if not isinstance(value, str):
        return None

    normalized_value = value.strip()
    if not normalized_value:
        return None
    return normalized_value


def _require_non_empty_string(value: object, *, field_name: str) -> str:
    """Require a stripped non-empty string value."""
    normalized_value = _normalize_non_empty_string(value)
    if normalized_value is None:
        msg = f"{field_name} must be a non-empty string."
        raise ThreadTagsError(msg)
    return normalized_value


def normalize_tag_name(tag: object) -> str:
    """Normalize and validate one thread tag name."""
    normalized_tag = _normalize_non_empty_string(tag)
    if normalized_tag is None:
        msg = "tag must be a non-empty string."
        raise ThreadTagsError(msg)

    normalized_tag = normalized_tag.lower()
    if not _TAG_NAME_RE.fullmatch(normalized_tag):
        msg = "tag must be 1-50 chars of lowercase letters, digits, or hyphens."
        raise ThreadTagsError(msg)
    return normalized_tag


def coerce_tag_name(tag: object) -> str | None:
    """Coerce free-form tag input into a valid canonical tag name.

    Lowercases, converts whitespace and underscore runs to hyphens, drops other
    invalid characters, collapses hyphen runs, and truncates to
    ``COERCED_TAG_MAX_LENGTH``. Returns None when nothing valid survives.
    """
    normalized_tag = _normalize_non_empty_string(tag)
    if normalized_tag is None:
        return None

    normalized_tag = _COERCE_SEPARATOR_RE.sub("-", normalized_tag.lower())
    normalized_tag = _COERCE_INVALID_CHARS_RE.sub("", normalized_tag)
    normalized_tag = _COERCE_HYPHEN_RUN_RE.sub("-", normalized_tag)
    normalized_tag = normalized_tag[:COERCED_TAG_MAX_LENGTH].strip("-")
    if not normalized_tag:
        return None
    return normalize_tag_name(normalized_tag)


def _normalize_blocked_by(value: object) -> list[str]:
    """Validate a blocked-by list."""
    if not isinstance(value, list):
        msg = "blocked.data.blocked_by must be a list of strings."
        raise ThreadTagsError(msg)

    normalized_values: list[str] = []
    for item in value:
        normalized_item = _normalize_non_empty_string(item)
        if normalized_item is None:
            msg = "blocked.data.blocked_by must be a list of strings."
            raise ThreadTagsError(msg)
        normalized_values.append(normalized_item)
    return normalized_values


def _normalize_object_mapping(
    value: object,
    *,
    error_type: type[Exception],
) -> dict[str, Any]:
    """Validate one JSON-like object payload with string keys."""
    if not isinstance(value, Mapping):
        msg = "data must be an object."
        raise error_type(msg)

    normalized_data: dict[str, Any] = {}
    for key, item in value.items():
        if not isinstance(key, str):
            msg = "data must be an object."
            raise error_type(msg)
        normalized_data[key] = _normalize_json_compatible_value(item, error_type=error_type)
    return normalized_data


def _normalize_json_compatible_value(
    value: object,
    *,
    error_type: type[Exception],
) -> object:
    """Validate one JSON-compatible nested value."""
    if value is None or isinstance(value, str | bool | int):
        return value
    if isinstance(value, float):
        if math.isfinite(value):
            return value
        msg = "data values must be finite JSON-compatible numbers."
        raise error_type(msg)
    if isinstance(value, list):
        return [_normalize_json_compatible_value(item, error_type=error_type) for item in value]
    if isinstance(value, Mapping):
        return _normalize_object_mapping(value, error_type=error_type)

    msg = "data values must be JSON-compatible."
    raise error_type(msg)


def _normalize_blocked_tag_data(normalized_data: dict[str, Any]) -> None:
    """Normalize the predefined blocked-tag schema."""
    if "blocked_by" not in normalized_data:
        return
    normalized_data["blocked_by"] = _normalize_blocked_by(normalized_data["blocked_by"])


def _normalize_waiting_tag_data(normalized_data: dict[str, Any]) -> None:
    """Normalize the predefined waiting-tag schema."""
    if "waiting_on" not in normalized_data:
        return

    waiting_on = _normalize_non_empty_string(normalized_data["waiting_on"])
    if waiting_on is None:
        msg = "waiting.data.waiting_on must be a non-empty string."
        raise ThreadTagsError(msg)
    normalized_data["waiting_on"] = waiting_on


def _normalize_priority_tag_data(normalized_data: dict[str, Any]) -> None:
    """Normalize the predefined priority-tag schema."""
    if "level" not in normalized_data:
        return

    priority_level = _normalize_non_empty_string(normalized_data["level"])
    if priority_level is None:
        msg = "priority.data.level must be one of: high, medium, low."
        raise ThreadTagsError(msg)
    normalized_level = priority_level.lower()
    if normalized_level not in _PRIORITY_LEVELS:
        msg = "priority.data.level must be one of: high, medium, low."
        raise ThreadTagsError(msg)
    normalized_data["level"] = normalized_level


def _normalize_due_tag_data(normalized_data: dict[str, Any]) -> None:
    """Normalize the predefined due-tag schema."""
    if "deadline" not in normalized_data:
        return

    deadline = _parse_timestamp(normalized_data["deadline"])
    if deadline is None:
        msg = "due.data.deadline must be an ISO-8601 timestamp."
        raise ThreadTagsError(msg)
    normalized_data["deadline"] = deadline.isoformat()


def _normalize_snoozed_tag_data(normalized_data: dict[str, Any]) -> None:
    """Normalize the snoozed-tag schema, which requires its wake time."""
    until = _parse_utc_timestamp(normalized_data.get("until"))
    if until is None:
        msg = "snoozed.data.until must be an ISO-8601 timestamp."
        raise ThreadTagsError(msg)
    normalized_data["until"] = until.isoformat()


_PREDEFINED_TAG_DATA_NORMALIZERS: dict[str, Callable[[dict[str, Any]], None]] = {
    "blocked": _normalize_blocked_tag_data,
    "waiting": _normalize_waiting_tag_data,
    "priority": _normalize_priority_tag_data,
    "due": _normalize_due_tag_data,
    SNOOZED_THREAD_TAG: _normalize_snoozed_tag_data,
}


def _normalize_tag_data(
    tag: str,
    data: Mapping[str, Any] | object | None,
) -> dict[str, Any]:
    """Normalize predefined tag payloads and validate their schema."""
    if data is None:
        normalized_data: dict[str, Any] = {}
    else:
        normalized_data = _normalize_object_mapping(data, error_type=ThreadTagsError)

    normalizer = _PREDEFINED_TAG_DATA_NORMALIZERS.get(tag)
    if normalizer is not None:
        normalizer(normalized_data)

    return normalized_data


def parse_thread_tag_record(
    tag: str,
    value: object,
) -> ThreadTagRecord | None:
    """Parse one persisted tag payload and drop malformed entries."""
    try:
        normalized_tag = normalize_tag_name(tag)
    except ThreadTagsError:
        return None

    try:
        record = ThreadTagRecord.model_validate(value)
        normalized_data = _normalize_tag_data(normalized_tag, record.data)
    except (ThreadTagsError, ValidationError, TypeError, ValueError):
        return None

    return record.model_copy(update={"data": normalized_data})


def _thread_tag_state_key(thread_root_id: str, tag: str) -> str:
    """Build one canonical per-tag state key."""
    return json.dumps([thread_root_id, tag], separators=(",", ":"))


def parse_thread_tag_state_key(state_key: object) -> tuple[str, str] | None:
    """Parse one per-tag state key into its thread root and tag name."""
    if not isinstance(state_key, str):
        return None

    try:
        parsed = json.loads(state_key)
    except (json.JSONDecodeError, TypeError):
        return None

    if not isinstance(parsed, list) or len(parsed) != 2:
        return None

    thread_root_id = _normalize_non_empty_string(parsed[0])
    if thread_root_id is None:
        return None

    try:
        tag = normalize_tag_name(parsed[1])
    except ThreadTagsError:
        return None
    return thread_root_id, tag


def _thread_tags_state_from_tags(
    room_id: str,
    thread_root_id: str,
    tags: Mapping[str, ThreadTagRecord],
) -> ThreadTagsState | None:
    """Build one parsed state result when at least one tag survives."""
    if not tags:
        return None
    return ThreadTagsState(
        room_id=room_id,
        thread_root_id=thread_root_id,
        tags=dict(sorted(tags.items())),
    )


def _thread_tag_record_content(record: ThreadTagRecord) -> dict[str, object]:
    """Build one canonical serialized tag payload for equality checks."""
    return cast("dict[str, object]", record.model_dump(mode="json", exclude_none=True))


def _thread_tag_records_match(
    expected_record: ThreadTagRecord,
    actual_record: ThreadTagRecord | None,
) -> bool:
    """Return whether one persisted tag payload matches the expected write exactly."""
    if actual_record is None:
        return False
    if expected_record.state_event is not None and actual_record.state_event is not None:
        fields = ("event_id", "sender", "content")
        if any(expected_record.state_event.get(field) != actual_record.state_event.get(field) for field in fields):
            return False
    return _thread_tag_record_content(expected_record) == _thread_tag_record_content(actual_record)


def _verified_state_contains_expected_tag(
    verified_state: ThreadTagsState | None,
    *,
    tag: str,
    expected_record: ThreadTagRecord,
    turn_restrictions: TurnRestrictions,
) -> bool:
    """Require the verification read to preserve one exact tag payload."""
    actual_record = verified_state.tags.get(tag) if verified_state is not None else None
    if actual_record is None or not _thread_tag_records_match(expected_record, actual_record):
        return False
    content = (actual_record.state_event or {}).get("content")
    return has_derived_turn_restrictions_stamp(content, turn_restrictions)


def _verified_remove_state_matches(
    verified_state: ThreadTagsState | None,
    *,
    removed_tag: str,
) -> bool:
    """Require a remove verification read to keep the removed tag absent."""
    if verified_state is None:
        return True
    return removed_tag not in verified_state.tags


def _empty_thread_tags_state(room_id: str, thread_root_id: str) -> ThreadTagsState:
    """Build one empty parsed state value for callers that need a concrete result."""
    return ThreadTagsState(
        room_id=room_id,
        thread_root_id=thread_root_id,
        tags={},
    )


def _thread_tags_match_filters(
    tags: Mapping[str, ThreadTagRecord],
    *,
    tag: str | None,
    include_tag: str | None,
    exclude_tag: str | None,
) -> bool:
    """Return whether one thread tag map matches list filters."""
    if tag is not None and tag not in tags:
        return False
    if include_tag is not None and include_tag not in tags:
        return False
    return exclude_tag is None or exclude_tag not in tags


@asynccontextmanager
async def track_thread_tag_removal(
    room_id: str,
    event_type: str,
    state_key: str,
    content: Mapping[str, object],
    *,
    tag_removal_tracker: TagRemovalTracker | None,
    turn_restrictions: TurnRestrictions,
) -> AsyncIterator[Callable[[nio.RoomPutStateResponse | nio.RoomPutStateError], Awaitable[None]]]:
    """Hold the room observation lock across a tombstone write and its removal receipt."""
    tag_key = parse_thread_tag_state_key(state_key) if event_type == THREAD_TAGS_EVENT_TYPE and not content else None
    tracker = (
        tag_removal_tracker.track_tag_removal(room_id, turn_restrictions.derived())
        if tag_removal_tracker is not None and tag_key is not None
        else nullcontext()
    )
    async with tracker as on_removed:

        async def receipt(response: nio.RoomPutStateResponse | nio.RoomPutStateError) -> None:
            if (
                on_removed is not None
                and tag_key is not None
                and isinstance(response, nio.RoomPutStateResponse)
                and response.event_id
            ):

                async def persist() -> None:
                    await on_removed(response.event_id, *tag_key)

                await run_coroutine_until_complete(persist())

        yield receipt


async def _put_thread_tag_state(
    client: nio.AsyncClient,
    room_id: str,
    thread_root_id: str,
    tag: str,
    record: ThreadTagRecord | None,
    *,
    error_prefix: str,
    turn_restrictions: TurnRestrictions = UNRESTRICTED,
    tag_removal_tracker: TagRemovalTracker | None = None,
) -> None:
    """Write one tag state event and fail on Matrix errors."""
    state_key = _thread_tag_state_key(thread_root_id, tag)
    content = (
        {}
        if record is None
        else restamp_derived_turn_restrictions(turn_restrictions, _thread_tag_record_content(record))[0]
    )
    async with track_thread_tag_removal(
        room_id,
        THREAD_TAGS_EVENT_TYPE,
        state_key,
        content,
        tag_removal_tracker=tag_removal_tracker,
        turn_restrictions=turn_restrictions,
    ) as receipt:
        response = await client.room_put_state(
            room_id=room_id,
            event_type=THREAD_TAGS_EVENT_TYPE,
            content=content,
            state_key=state_key,
        )
        await receipt(response)
    if isinstance(response, nio.RoomPutStateResponse):
        return

    msg = f"{error_prefix} for {thread_root_id} tag {tag!r} in {room_id}: {response}"
    raise ThreadTagsError(msg)


def _required_state_event_power_level(
    power_levels_content: Mapping[str, object],
    *,
    event_type: str,
) -> int:
    """Return the power level required to send one state event type."""
    events = power_levels_content.get("events")
    if isinstance(events, Mapping):
        typed_events = cast("Mapping[str, object]", events)
        event_level = _parse_power_level(typed_events.get(event_type))
        if event_level is not None:
            return event_level

    state_default = _parse_power_level(power_levels_content.get("state_default"))
    if state_default is not None:
        return state_default
    return _DEFAULT_STATE_EVENT_POWER_LEVEL


def _raise_insufficient_power_level(
    room_id: str,
    *,
    subject_label: str,
    user_id: str,
    user_power_level: float,
    required_power_level: int,
) -> None:
    """Raise one consistent insufficient-power error."""
    msg = (
        f"Insufficient Matrix power level for {subject_label} to send {THREAD_TAGS_EVENT_TYPE} "
        f"state events in {room_id}: {user_id} has {user_power_level}, requires {required_power_level}."
    )
    raise ThreadTagsPermissionError(msg)


async def _assert_requester_joined_room(
    client: nio.AsyncClient,
    room_id: str,
    *,
    requester_user_id: str,
) -> None:
    """Require the requester to be a joined member of the target room."""
    try:
        response = await read_joined_members(client, room_id)
    except nio.LocalProtocolError as exc:
        msg = f"Failed to verify requester membership for {requester_user_id} in {room_id}: {exc}"
        raise ThreadTagsError(msg) from exc
    if not isinstance(response, nio.JoinedMembersResponse):
        msg = f"Failed to verify requester membership for {requester_user_id} in {room_id}: {response}"
        raise ThreadTagsError(msg)

    joined_member_ids = {member.user_id for member in response.members}
    if requester_user_id in joined_member_ids:
        return

    msg = f"Requester is not joined to the target room: {requester_user_id} is not joined to {room_id}."
    raise ThreadTagsError(msg)


async def _assert_user_can_write_thread_tags(
    client: nio.AsyncClient,
    power_levels_content: Mapping[str, object],
    room_id: str,
    *,
    subject_label: str,
    user_id: str,
) -> None:
    """Assert one Matrix user can send the thread-tags state event."""
    required_power_level = _required_state_event_power_level(
        power_levels_content,
        event_type=THREAD_TAGS_EVENT_TYPE,
    )
    level = user_power_level(power_levels_content, user_id)
    if level >= required_power_level:
        return
    # Room version 12 never lists its creators, whose power is unlimited, so they matter only on a shortfall.
    creators = await read_room_creators(client, room_id)
    if creators is None:
        msg = f"Failed to read the creators of {room_id}"
        raise ThreadTagsError(msg)
    if user_id in creators:
        return
    _raise_insufficient_power_level(
        room_id,
        subject_label=subject_label,
        user_id=user_id,
        user_power_level=level,
        required_power_level=required_power_level,
    )


def _observed_root_ids(thread_root_id: str, tag: str) -> set[str]:
    """Return the root a tag event marks as manually tagged; a snooze marks none."""
    return set() if tag == SNOOZED_THREAD_TAG else {thread_root_id}


async def _get_room_thread_tags_snapshot(
    client: nio.AsyncClient,
    room_id: str,
) -> _RoomThreadTagsSnapshot:
    """Fetch current thread tags and durable tag-state history for one room."""
    response = await client.room_get_state(room_id)
    if not isinstance(response, nio.RoomGetStateResponse):
        msg = f"Failed to fetch room state for thread tags in {room_id}: {response}"
        raise ThreadTagsError(msg)

    per_tag_records_by_thread: dict[str, dict[str, ThreadTagRecord]] = {}
    per_tag_tombstones_by_thread: dict[str, set[str]] = {}
    observed_thread_root_ids: set[str] = set()
    for event in response.events:
        if event.get("type") != THREAD_TAGS_EVENT_TYPE:
            continue

        content = event.get("content")
        if not isinstance(content, Mapping):
            continue
        parsed_state_key = parse_thread_tag_state_key(event.get("state_key"))
        if parsed_state_key is None:
            continue

        thread_root_id, tag = parsed_state_key
        observed_thread_root_ids.update(_observed_root_ids(thread_root_id, tag))
        if not content:
            per_tag_tombstones_by_thread.setdefault(thread_root_id, set()).add(tag)
            continue

        record = parse_thread_tag_record(tag, content)
        if record is not None:
            record._state_event = event
            per_tag_records_by_thread.setdefault(thread_root_id, {})[tag] = record

    tag_state: dict[str, ThreadTagsState] = {}
    for thread_root_id, records in sorted(per_tag_records_by_thread.items()):
        live_records = {
            tag: record
            for tag, record in records.items()
            if tag not in per_tag_tombstones_by_thread.get(thread_root_id, set())
        }
        state = _thread_tags_state_from_tags(room_id, thread_root_id, live_records)
        if state is not None:
            tag_state[thread_root_id] = state

    return _RoomThreadTagsSnapshot(
        tag_state=tag_state,
        observed_thread_root_ids=frozenset(observed_thread_root_ids),
        room_thread_mode=room_thread_mode_from_state_events(response.events),
    )


async def _assert_thread_tags_write_allowed(
    client: nio.AsyncClient,
    room_id: str,
    *,
    requester_user_id: str | None = None,
) -> None:
    """Fail fast when the current Matrix account lacks state-event power."""
    actor_user_id = _require_non_empty_string(client.user_id, field_name="client.user_id")
    response = await client.room_get_state_event(
        room_id=room_id,
        event_type=_POWER_LEVELS_EVENT_TYPE,
    )
    if not isinstance(response, nio.RoomGetStateEventResponse):
        msg = f"Failed to fetch Matrix power levels for {room_id}: {response}"
        raise ThreadTagsError(msg)
    if not isinstance(response.content, dict):
        msg = f"Failed to parse Matrix power levels for {room_id}: {response.content!r}"
        raise ThreadTagsError(msg)
    power_levels_content = response.content

    await _assert_user_can_write_thread_tags(
        client,
        power_levels_content,
        room_id,
        subject_label="the Matrix client",
        user_id=actor_user_id,
    )
    if requester_user_id is None:
        return

    normalized_requester_user_id = _require_non_empty_string(
        requester_user_id,
        field_name="requester_user_id",
    )
    if normalized_requester_user_id == actor_user_id:
        return

    await _assert_requester_joined_room(
        client,
        room_id,
        requester_user_id=normalized_requester_user_id,
    )
    await _assert_user_can_write_thread_tags(
        client,
        power_levels_content,
        room_id,
        subject_label="the requester",
        user_id=normalized_requester_user_id,
    )


def snooze_until(record: ThreadTagRecord | None) -> datetime | None:
    """Return the wake time of a snoozed record in UTC, or None when absent or invalid."""
    if record is None:
        return None
    return _parse_utc_timestamp(record.data.get("until"))


async def get_thread_tag_content(
    client: nio.AsyncClient,
    room_id: str,
    thread_root_id: str,
    tag: str,
) -> dict[str, Any] | None:
    """Read one tag's state event content, or None when the tag is not set."""
    response = await client.room_get_state_event(
        room_id,
        THREAD_TAGS_EVENT_TYPE,
        _thread_tag_state_key(thread_root_id, tag),
    )
    if isinstance(response, nio.RoomGetStateEventError) and state_failure(response) is StateFailure.MISSING:
        return None
    failure = f"Failed to read thread tag {tag!r} for {thread_root_id} in {room_id}"
    if not isinstance(response, nio.RoomGetStateEventResponse):
        msg = f"{failure}: {response}"
        raise ThreadTagsError(msg)
    content = response.content
    if not isinstance(content, dict) or not content:
        return None
    return cast("dict[str, Any]", content)


async def get_thread_tags(
    client: nio.AsyncClient,
    room_id: str,
    thread_root_id: str,
) -> ThreadTagsState | None:
    """Fetch all valid tags for one thread root from Matrix state."""
    normalized_thread_root_id = _normalize_non_empty_string(thread_root_id)
    if normalized_thread_root_id is None:
        return None

    return (await _get_room_thread_tags_snapshot(client, room_id)).tag_state.get(normalized_thread_root_id)


async def set_thread_tag(
    client: nio.AsyncClient,
    room_id: str,
    thread_root_id: str,
    tag: str,
    *,
    set_by: str,
    note: str | None = None,
    data: Mapping[str, Any] | None = None,
    turn_restrictions: TurnRestrictions = UNRESTRICTED,
) -> ThreadTagsState:
    """Persist one thread tag on a thread root."""
    normalized_thread_root_id = _require_non_empty_string(
        thread_root_id,
        field_name="thread_root_id",
    )
    async with _thread_tag_mutation_lock(room_id, normalized_thread_root_id):
        return await _set_thread_tag_under_lock(
            client,
            room_id,
            normalized_thread_root_id,
            tag,
            set_by=set_by,
            note=note,
            data=data,
            turn_restrictions=turn_restrictions,
        )


async def _set_thread_tag_under_lock(
    client: nio.AsyncClient,
    room_id: str,
    thread_root_id: str,
    tag: str,
    *,
    set_by: str,
    note: str | None = None,
    data: Mapping[str, Any] | None = None,
    turn_restrictions: TurnRestrictions = UNRESTRICTED,
) -> ThreadTagsState:
    """Persist one thread tag while the caller holds the thread mutation lock."""
    normalized_thread_root_id = _require_non_empty_string(
        thread_root_id,
        field_name="thread_root_id",
    )
    normalized_tag = normalize_tag_name(tag)
    normalized_set_by = _require_non_empty_string(
        set_by,
        field_name="set_by",
    )
    if note is None:
        normalized_note = None
    elif isinstance(note, str):
        normalized_note = _normalize_non_empty_string(note)
    else:
        msg = "note must be a string."
        raise ThreadTagsError(msg)
    normalized_data = _normalize_tag_data(normalized_tag, data)

    await _assert_thread_tags_write_allowed(
        client,
        room_id,
        requester_user_id=normalized_set_by,
    )

    for _ in range(_MAX_THREAD_TAG_WRITE_ATTEMPTS):
        expected_record = ThreadTagRecord(
            set_by=normalized_set_by,
            set_at=datetime.now(UTC),
            note=normalized_note,
            data=normalized_data,
        )

        await _put_thread_tag_state(
            client,
            room_id,
            normalized_thread_root_id,
            normalized_tag,
            expected_record,
            error_prefix="Failed to write thread tags state",
            turn_restrictions=turn_restrictions,
        )

        verified_state = await get_thread_tags(
            client,
            room_id,
            normalized_thread_root_id,
        )
        if _verified_state_contains_expected_tag(
            verified_state,
            tag=normalized_tag,
            expected_record=expected_record,
            turn_restrictions=turn_restrictions,
        ):
            assert verified_state is not None
            return verified_state

    msg = (
        f"Failed to preserve thread tag {normalized_tag!r} for {normalized_thread_root_id} in {room_id} "
        f"after {_MAX_THREAD_TAG_WRITE_ATTEMPTS} concurrent-write attempts."
    )
    raise ThreadTagsError(msg)


async def set_thread_tags_if_empty(
    client: nio.AsyncClient,
    room_id: str,
    thread_root_id: str,
    tags: Sequence[str],
    *,
    set_by: str,
    turn_restrictions: TurnRestrictions = UNRESTRICTED,
) -> SetThreadTagsIfEmptyResult:
    """Set a batch of tags only when the thread has no tags at mutation time."""
    normalized_thread_root_id = _require_non_empty_string(
        thread_root_id,
        field_name="thread_root_id",
    )
    normalized_set_by = _require_non_empty_string(set_by, field_name="set_by")

    async with _thread_tag_mutation_lock(room_id, normalized_thread_root_id):
        snapshot = await _get_room_thread_tags_snapshot(client, room_id)
        existing_state = snapshot.tag_state.get(normalized_thread_root_id)
        if existing_state is not None and any(tag != SNOOZED_THREAD_TAG for tag in existing_state.tags):
            return SetThreadTagsIfEmptyResult(
                had_existing_tags=True,
                applied_tags=(),
            )
        if normalized_thread_root_id in snapshot.observed_thread_root_ids:
            return SetThreadTagsIfEmptyResult(
                had_existing_tags=False,
                applied_tags=(),
                skipped_due_to_prior_mutation=True,
            )

        applied_tags: list[str] = []
        failed_tags: list[str] = []
        first_failure: Exception | None = None
        refusal: ThreadTagsPermissionError | None = None
        for tag in tags:
            try:
                await _set_thread_tag_under_lock(
                    client,
                    room_id,
                    normalized_thread_root_id,
                    tag,
                    set_by=normalized_set_by,
                    turn_restrictions=turn_restrictions,
                )
            except ThreadTagsPermissionError as exc:
                # Power levels that refuse the write refuse every tag, checked before a tag is written; the caller decides.
                refusal = exc
                break
            except Exception as exc:
                first_failure = first_failure or exc
                failed_tags.append(tag)
            else:
                applied_tags.append(tag)
        if first_failure is not None:
            logger.error(
                "Failed to write automatic thread tags",
                room_id=room_id,
                thread_root_id=normalized_thread_root_id,
                tags=failed_tags,
                exc_info=first_failure,
            )
        if refusal is not None:
            raise refusal

        return SetThreadTagsIfEmptyResult(
            had_existing_tags=False,
            applied_tags=tuple(applied_tags),
        )


async def remove_thread_tag(
    client: nio.AsyncClient,
    room_id: str,
    thread_root_id: str,
    tag: str,
    *,
    requester_user_id: str | None = None,
    expected_record: ThreadTagRecord | None = None,
    tag_removal_tracker: TagRemovalTracker | None = None,
    turn_restrictions: TurnRestrictions = UNRESTRICTED,
) -> ThreadTagsState:
    """Remove one tag from the persisted thread state.

    With ``expected_record``, remove the tag only while it holds that exact value; otherwise return the state unchanged.
    """
    normalized_thread_root_id = _require_non_empty_string(
        thread_root_id,
        field_name="thread_root_id",
    )
    async with _thread_tag_mutation_lock(room_id, normalized_thread_root_id):
        normalized_tag = normalize_tag_name(tag)

        await _assert_thread_tags_write_allowed(
            client,
            room_id,
            requester_user_id=requester_user_id,
        )

        # The state right after our last accepted removal; once set, a failed read no longer undoes the removal.
        removed_state: ThreadTagsState | None = None
        for _ in range(_MAX_THREAD_TAG_WRITE_ATTEMPTS):
            existing_state = await _get_thread_tags_after_removal(
                client,
                room_id,
                normalized_thread_root_id,
                normalized_tag,
                removed_state,
            )
            if existing_state is None:
                if removed_state is not None or expected_record is not None:
                    return _empty_thread_tags_state(room_id, normalized_thread_root_id)
                msg = f"No thread tags state exists for {normalized_thread_root_id} in {room_id}."
                raise ThreadTagsError(msg)
            current_record = existing_state.tags.get(normalized_tag)
            if current_record is None:
                # Gone after our removal, or before a conditional removal that then has nothing left to do.
                if removed_state is not None or expected_record is not None:
                    return existing_state
                msg = f"Thread tag {normalized_tag!r} is not set for {normalized_thread_root_id} in {room_id}."
                raise ThreadTagsError(msg)
            if expected_record is None:
                expected_record = current_record
            elif not _thread_tag_records_match(expected_record, current_record):
                # Someone wrote a new value for the tag; removing it would erase their write.
                return existing_state

            await _put_thread_tag_state(
                client,
                room_id,
                normalized_thread_root_id,
                normalized_tag,
                None,
                error_prefix="Failed to update thread tags state",
                tag_removal_tracker=tag_removal_tracker,
                turn_restrictions=turn_restrictions,
            )
            removed_state = existing_state.model_copy(
                update={
                    "tags": {name: record for name, record in existing_state.tags.items() if name != normalized_tag},
                },
            )

            verified_state = await _get_thread_tags_after_removal(
                client,
                room_id,
                normalized_thread_root_id,
                normalized_tag,
                removed_state,
            )
            if _verified_remove_state_matches(
                verified_state,
                removed_tag=normalized_tag,
            ):
                if verified_state is None:
                    return _empty_thread_tags_state(room_id, normalized_thread_root_id)
                return verified_state

        msg = (
            f"Failed to remove thread tag {normalized_tag!r} for {normalized_thread_root_id} in {room_id} "
            f"after {_MAX_THREAD_TAG_WRITE_ATTEMPTS} concurrent-write attempts."
        )
        raise ThreadTagsError(msg)


async def _get_thread_tags_after_removal(
    client: nio.AsyncClient,
    room_id: str,
    thread_root_id: str,
    tag: str,
    removed_state: ThreadTagsState | None,
) -> ThreadTagsState | None:
    """Read one thread's tags; once Matrix accepted a removal, a failed read answers with the state it left."""
    try:
        return await get_thread_tags(client, room_id, thread_root_id)
    except Exception:
        # Any failure, a transport one included, leaves an accepted removal in place; cancellation still propagates.
        if removed_state is None:
            raise
        logger.warning("Thread tag removal accepted but not verified", room_id=room_id, tag=tag)
        return removed_state


async def reopen_thread_if_resolved(
    client: nio.AsyncClient,
    room_id: str,
    thread_root_id: str,
    *,
    requester_user_id: str | None = None,
    tag_removal_tracker: TagRemovalTracker | None = None,
    turn_restrictions: TurnRestrictions = UNRESTRICTED,
) -> bool:
    """Remove the ``resolved`` tag from a thread if currently set.

    Fast-paths with one state GET so open threads incur zero extra reads or writes.
    """
    normalized_thread_root_id = _require_non_empty_string(
        thread_root_id,
        field_name="thread_root_id",
    )
    content = await get_thread_tag_content(
        client,
        room_id,
        normalized_thread_root_id,
        RESOLVED_THREAD_TAG,
    )
    if content is None:
        return False
    record = parse_thread_tag_record(RESOLVED_THREAD_TAG, content)
    if record is None:
        return False
    state = await remove_thread_tag(
        client,
        room_id,
        normalized_thread_root_id,
        RESOLVED_THREAD_TAG,
        requester_user_id=requester_user_id,
        expected_record=record,
        tag_removal_tracker=tag_removal_tracker,
        turn_restrictions=turn_restrictions,
    )
    return RESOLVED_THREAD_TAG not in state.tags


async def list_tagged_threads(
    client: nio.AsyncClient,
    room_id: str,
    *,
    tag: str | None = None,
    include_tag: str | None = None,
    exclude_tag: str | None = None,
    include_untagged: bool = False,
) -> ThreadTagsListing:
    """Return all currently tagged thread markers for a room."""
    normalized_tag = normalize_tag_name(tag) if tag is not None else None
    normalized_include_tag = normalize_tag_name(include_tag) if include_tag is not None else None
    normalized_exclude_tag = normalize_tag_name(exclude_tag) if exclude_tag is not None else None

    snapshot = await _get_room_thread_tags_snapshot(client, room_id)
    candidates = snapshot.tag_state
    truncated = False
    if include_untagged and normalized_tag is None and normalized_include_tag is None:
        thread_root_ids, truncated = await enumerate_room_thread_root_ids(
            client,
            room_id,
            include_standalone_roots=snapshot.room_thread_mode != "room",
        )
        candidates = {root_id: _empty_thread_tags_state(room_id, root_id) for root_id in thread_root_ids} | candidates

    return ThreadTagsListing(
        tag_state={
            thread_root_id: state
            for thread_root_id, state in candidates.items()
            if _thread_tags_match_filters(
                state.tags,
                tag=normalized_tag,
                include_tag=normalized_include_tag,
                exclude_tag=normalized_exclude_tag,
            )
        },
        include_untagged=include_untagged,
        truncated=truncated,
    )
