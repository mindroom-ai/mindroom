"""Where a joined member's view of a room's history begins, under the room's history visibility."""

from __future__ import annotations

import asyncio
from collections import OrderedDict
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, TypeGuard
from weakref import WeakKeyDictionary

import nio

from mindroom.matrix.identity import try_parse_historical_matrix_user_id
from mindroom.matrix_filtered_state import AUTHORIZATION_STATE_TYPES, read_filtered_room_state

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Iterable

__all__ = [
    "AUTHORIZATION_STATE_TYPES",
    "RoomHistory",
    "RoomHistoryState",
    "filter_event_ids",
    "is_valid_history_state",
    "is_valid_history_timestamp",
    "read_authorization_room_state",
    "read_event_timestamp",
    "read_event_timestamp_result",
    "read_room_history",
    "room_state_encrypted",
]

# Matrix's history visibilities from the least strict; a value Matrix does not define counts as `joined`.
_STRICTNESS = {"world_readable": 0, "shared": 1, "invited": 2, "joined": 3}
# Reads of earlier member events the walk back to a join makes, over profile changes and repeated invites, before the
# earliest event reached counts, which starts the view later, never earlier.
_WALK_STEPS = 20
# What a homeserver answers for an event its user may not see, as one from before the bot joined under `joined`.
_HIDDEN_EVENT_ERRCODES = frozenset({"M_NOT_FOUND", "M_FORBIDDEN"})


# Reuse only immutable timestamps, scoped to the Matrix client that fetched them.
_MAX_CACHED_EVENT_TIMESTAMPS = 4096
_EVENT_LOOKUP_CONCURRENCY = 8
_event_timestamps: WeakKeyDictionary[object, OrderedDict[tuple[str, str], int]] = WeakKeyDictionary()
_HISTORY_STATE_TYPES = {"m.room.member", "m.room.create", "m.room.tombstone", "m.room.history_visibility"}


def is_valid_history_timestamp(value: object) -> TypeGuard[int]:
    """Require an integer Matrix timestamp, not a boolean, for history authorization."""
    return isinstance(value, int) and not isinstance(value, bool)


def room_state_encrypted(response: nio.RoomGetStateResponse) -> bool | None:
    """Read the room-wide encryption flag, or None if its state is invalid or was dropped."""
    if getattr(response, "has_invalid_encryption_state", False) is True:
        return None
    encrypted = False
    for event in response.events:
        if event["type"] != "m.room.encryption":
            continue
        state_key = event.get("state_key")
        if not isinstance(state_key, str) or not isinstance(event.get("content"), Mapping):
            return None
        if state_key == "":
            encrypted = True
    return encrypted


def is_valid_history_state(event: object, *, has_wire_fields: bool = True) -> bool:
    """Check policy semantics, or accept state unrelated to history authorization."""
    if not isinstance(event, Mapping) or not isinstance(event_type := event.get("type"), str):
        return False
    if event_type not in _HISTORY_STATE_TYPES:
        return True
    state_key = event.get("state_key")
    if isinstance(state_key, str) and state_key and event_type != "m.room.member":
        return True  # Only the empty state key sets room policy.
    content = event.get("content")
    if not has_wire_fields or not isinstance(state_key, str) or not isinstance(content, Mapping):
        return False
    return _valid_room_policy(event_type, state_key, content, event.get("origin_server_ts"))


def _valid_room_policy(event_type: str, state_key: str, content: Mapping[str, Any], timestamp: object) -> bool:
    match event_type:
        case "m.room.member":
            return (
                try_parse_historical_matrix_user_id(state_key) is not None
                and content.get("membership") in ("join", "invite", "leave", "ban", "knock")
                and is_valid_history_timestamp(timestamp)
            )
        case "m.room.create" if "predecessor" in content:
            predecessor = content["predecessor"]
            return (
                isinstance(predecessor, Mapping)
                and isinstance(room_id := predecessor.get("room_id"), str)
                and bool(room_id)
                and (
                    "event_id" not in predecessor
                    or (isinstance(event_id := predecessor["event_id"], str) and bool(event_id))
                )
            )
        case "m.room.tombstone":
            return not content or (
                isinstance(replacement := content.get("replacement_room"), str) and bool(replacement)
            )
        case "m.room.history_visibility":
            return (
                isinstance(visibility := content.get("history_visibility"), str)
                and bool(visibility)
                and is_valid_history_timestamp(timestamp)
            )
        case _:
            return True


async def read_event_timestamp(client: nio.AsyncClient, room_id: str, event_id: str) -> int | None:
    """Fetch or reuse an immutable event timestamp, never caching a failed lookup."""
    result = await read_event_timestamp_result(client, room_id, event_id)
    return result if isinstance(result, int) else None


async def read_event_timestamp_result(
    client: nio.AsyncClient,
    room_id: str,
    event_id: str,
) -> int | nio.RoomGetEventError | Exception | None:
    """Read a timestamp, distinguishing unavailable events from retryable lookup failures."""
    key = (room_id, event_id)
    try:
        cache = _event_timestamps.get(client)
        if cache is None:
            cache = _event_timestamps[client] = OrderedDict()
    except TypeError:
        cache = None  # Some client doubles cannot be weakly referenced or hashed.
    if cache is not None and key in cache:
        cache.move_to_end(key)
        return cache[key]

    timestamp = await _fetch_event_timestamp(client, room_id, event_id)
    if cache is not None and isinstance(timestamp, int):
        cache[key] = timestamp
        cache.move_to_end(key)
        if len(cache) > _MAX_CACHED_EVENT_TIMESTAMPS:
            cache.popitem(last=False)
    return timestamp


async def _fetch_event_timestamp(
    client: nio.AsyncClient,
    room_id: str,
    event_id: str,
) -> int | nio.RoomGetEventError | Exception | None:
    try:
        response = await client.room_get_event(room_id, event_id)
    except Exception as exc:
        return exc
    if isinstance(response, nio.RoomGetEventError):
        return None if response.status_code in _HIDDEN_EVENT_ERRCODES else response
    if not isinstance(response, nio.RoomGetEventResponse):
        return None
    source = getattr(response.event, "source", None)
    if not isinstance(source, Mapping) or ("room_id" in source and source["room_id"] != room_id):
        return None
    timestamp = source.get("origin_server_ts")
    return timestamp if is_valid_history_timestamp(timestamp) else None


async def filter_event_ids(
    event_ids: Iterable[str],
    allows_event: Callable[[str], Awaitable[bool]],
) -> set[str]:
    """Check each distinct event once, limiting in-flight lookups per batch."""
    semaphore = asyncio.Semaphore(_EVENT_LOOKUP_CONCURRENCY)

    async def check(event_id: str) -> bool:
        async with semaphore:
            return await allows_event(event_id)

    candidates = dict.fromkeys(event_ids)
    allowed = await asyncio.gather(*(check(event_id) for event_id in candidates))
    return {event_id for event_id, visible in zip(candidates, allowed, strict=True) if visible}


@dataclass(frozen=True)
class RoomHistory:
    """A room's history visibility, and where a joined member's view of its history begins under it."""

    visibility: str
    """The room's ``m.room.history_visibility``, ``shared`` when it has none."""
    _joined_at: int
    _invited_at: int
    _policy_timestamp_ms: int | None = None

    def since(self, recorded_under: str | None = None) -> int | None:
        """Return where the member's view begins, in milliseconds since the epoch, or None for the whole history.

        It applies the stricter of the visibility now and ``recorded_under``, the one a record was kept under: None
        under ``shared`` or ``world_readable``; under ``invited`` the invite their current membership came from, else
        their join; under ``joined`` or any other value their join.
        """
        strictness = _strictness(self.visibility)
        if recorded_under is not None:
            strictness = max(strictness, _strictness(recorded_under))
        if strictness <= _STRICTNESS["shared"]:
            return None
        return self._invited_at if strictness == _STRICTNESS["invited"] else self._joined_at

    def allows_timestamp(self, timestamp_ms: int) -> bool:
        """Conservatively apply joined-only history at or before the current policy event."""
        policy = self._policy_timestamp_ms
        floor = self.since("joined" if policy is not None and timestamp_ms <= policy else None)
        return floor is None or timestamp_ms >= floor


def _strictness(visibility: str) -> int:
    return _STRICTNESS.get(visibility, _STRICTNESS["joined"])


@dataclass(frozen=True)
class RoomHistoryState:
    """History visibility and current joined members from an authoritative room-state snapshot."""

    visibility: str
    visibility_event: Mapping[str, Any] | None
    joined_members: Mapping[str, Mapping[str, Any]]
    create_event: Mapping[str, Any] | None = None

    @property
    def has_initial_visibility(self) -> bool:
        """Whether state proves that default shared history has applied since creation."""
        return self.create_event is not None and self.visibility_event is None

    @property
    def has_visibility_policy(self) -> bool:
        """Whether state establishes an explicit policy or the default shared policy."""
        return self.visibility_event is not None or self.has_initial_visibility

    @property
    def has_predecessor(self) -> bool:
        """Whether a homeserver may expand searches into an earlier room version."""
        content = self.create_event.get("content") if self.create_event is not None else None
        return isinstance(content, Mapping) and "predecessor" in content

    @classmethod
    def from_response(cls, response: nio.RoomGetStateResponse) -> RoomHistoryState:
        """Reject snapshots whose decoder dropped or flagged a history-state entry."""
        if getattr(response, "has_invalid_history_state", False) is True:
            msg = "Room state contains invalid history authorization entries."
            raise ValueError(msg)
        return cls.from_events(response.events)

    @classmethod
    def from_events(cls, state_events: Iterable[Mapping[str, Any]]) -> RoomHistoryState:
        """Index the state once for any number of membership walks."""
        create_event = visibility_event = None
        joined: dict[str, Mapping[str, Any]] = {}
        for event in state_events:
            if not is_valid_history_state(event):
                msg = "Room state contains invalid history authorization entries."
                raise ValueError(msg)
            state_key = event.get("state_key")
            match event.get("type"):
                case "m.room.history_visibility" if state_key == "":
                    visibility_event = event
                case "m.room.create" if state_key == "":
                    create_event = event
                case "m.room.member" if isinstance(state_key, str):
                    if event["content"].get("membership") == "join":
                        joined[state_key] = event
                    else:
                        joined.pop(state_key, None)
        visibility = "shared" if visibility_event is None else visibility_event["content"].get("history_visibility")
        return cls(visibility if isinstance(visibility, str) else "joined", visibility_event, joined, create_event)

    async def history_for(
        self,
        client: nio.AsyncClient,
        room_id: str,
        user_id: str,
        *,
        _verified_histories: dict[str, RoomHistory] | None = None,
    ) -> RoomHistory | None:
        """Read where the member's current view starts; None unless they are joined."""
        member = self.joined_members.get(user_id)
        if member is None:
            return None
        if _verified_histories is not None and (cached := _verified_histories.get(user_id)) is not None:
            return cached
        joined_at, invited_at, succeeded = await _membership_start(client, room_id, member)
        policy_timestamp = None if self.visibility_event is None else self.visibility_event["origin_server_ts"]
        history = RoomHistory(self.visibility, joined_at, invited_at, policy_timestamp)
        if succeeded and _verified_histories is not None:
            _verified_histories[user_id] = history
        return history


async def read_authorization_room_state(
    client: nio.AsyncClient,
    room_id: str,
) -> nio.RoomGetStateResponse | nio.RoomGetStateError:
    """Fetch authorization state using the client's strict reader, when implemented."""
    # Instance attribute lookup can manufacture this method on unspecced mocks.
    reader = getattr(type(client), "room_get_authorization_state", None)
    if callable(reader):
        return await reader(client, room_id)
    return await read_filtered_room_state(client, room_id, AUTHORIZATION_STATE_TYPES)


async def read_room_history(client: nio.AsyncClient, room_id: str, user_id: str) -> RoomHistory | None:
    """Read the room's history visibility and where ``user_id``'s view of it begins; None unless they are joined.

    One read of the room's state, then back along ``replaces_state`` to the event that began their membership. It
    raises when the homeserver answers either read with an error, except for an earlier event it hides from the bot,
    where the walk stops.
    """
    response = await read_authorization_room_state(client, room_id)
    if not isinstance(response, nio.RoomGetStateResponse):
        msg = f"Room state read failed: {response}"
        raise RuntimeError(msg)  # noqa: TRY004
    return await RoomHistoryState.from_response(response).history_for(client, room_id, user_id)


def _member_timestamp(event: Mapping[str, Any]) -> int:
    timestamp = event.get("origin_server_ts")
    if not is_valid_history_timestamp(timestamp):
        msg = "Membership event has no valid origin_server_ts."
        raise TypeError(msg)
    return timestamp


async def _membership_start(client: nio.AsyncClient, room_id: str, member: Mapping[str, Any]) -> tuple[int, int, bool]:
    """Return when the member's current join began, and the invite it came from, else that join.

    Walk back through profile changes and invites. An unavailable predecessor still gives a conservative cutoff,
    but it is not a reusable proof.
    """
    # The homeserver that sends an event sets its time, so only times the member's own homeserver set count.
    home = member["state_key"].partition(":")[2]
    joined_at = invited_at = _member_timestamp(member)
    event = member
    for _ in range(_WALK_STEPS):
        replaced = event.get("unsigned", {}).get("replaces_state")
        if not isinstance(replaced, str):
            break
        response = await client.room_get_event(room_id, replaced)
        if isinstance(response, nio.RoomGetEventError) and response.status_code in _HIDDEN_EVENT_ERRCODES:
            return joined_at, invited_at, False
        if not isinstance(response, nio.RoomGetEventResponse):
            msg = f"Membership event read failed: {response}"
            raise RuntimeError(msg)  # noqa: TRY004
        event = response.event.source
        membership = event["content"].get("membership")
        # Matrix lets no one be invited while joined, so the joins come first and the invites before them.
        if membership not in {"join", "invite"} or event["sender"].partition(":")[2] != home:
            break
        invited_at = _member_timestamp(event)
        if membership == "join":
            joined_at = invited_at
    return joined_at, invited_at, True
