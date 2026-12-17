"""Pass-local authoritative room state for administration and invitations."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import aiohttp
import nio

from mindroom.logging_config import get_logger
from mindroom.matrix.room_power import (
    create_content_room_version,
    has_privileged_creators,
    privileged_creators,
    valid_power_levels,
)
from mindroom.matrix.state_failures import StateFailure, state_failure
from mindroom.matrix_filtered_state import read_filtered_room_state

if TYPE_CHECKING:
    from collections.abc import Collection, Iterable, Sequence

__all__ = [
    "RoomStateSnapshot",
    "read_room_creators",
    "read_room_member_joined",
    "read_room_send_state",
    "read_room_state",
    "read_state_event",
    "room_state_snapshot_from_events",
]

logger = get_logger(__name__)

_VALID_MEMBERSHIPS = frozenset({"join", "invite", "leave", "ban", "knock"})


@dataclass(frozen=True)
class RoomStateSnapshot:
    """One remote state read with explicit type coverage; never persisted or inferred from sync defaults."""

    room_id: str
    events: dict[tuple[str, str], dict[str, Any]]
    # Users the room version gives unlimited power: room version 12 creators, which power levels never list.
    creators: frozenset[str]
    fetched_types: frozenset[str] | None = None  # None means full coverage.

    def require_fetched(self, *event_types: str) -> None:
        """Raise when this snapshot cannot attest presence or absence of a requested type."""
        if self.fetched_types is not None and (missing := set(event_types) - self.fetched_types):
            msg = f"Room state snapshot did not fetch event types: {', '.join(sorted(missing))}"
            raise ValueError(msg)

    def present_user_ids(self) -> set[str]:
        """Return joined or invited users, both of which already satisfy invitation."""
        self.require_fetched("m.room.member")
        return {
            state_key
            for (event_type, state_key), content in self.events.items()
            if event_type == "m.room.member" and content.get("membership") in {"join", "invite"}
        }


async def read_room_state(
    client: nio.AsyncClient,
    room_id: str,
    event_types: Collection[str] | None = None,
) -> RoomStateSnapshot | None:
    """Fetch full state or state for the specified types; unreadable state is not an empty room."""
    fetched_types = None if event_types is None else frozenset(event_types)
    try:
        response = await read_filtered_room_state(client, room_id, event_types)
    except (aiohttp.ClientError, TimeoutError, ValueError):
        logger.warning("room_reconciliation_state_read_failed", room_id=room_id, exc_info=True)
        return None
    if not isinstance(response, nio.RoomGetStateResponse) or response.room_id != room_id:
        logger.warning("room_reconciliation_state_unavailable", room_id=room_id, error=str(response))
        return None
    if not _state_response_is_complete(response, fetched_types):
        logger.warning("room_reconciliation_state_incomplete", room_id=room_id)
        return None
    return room_state_snapshot_from_events(room_id, response.events, fetched_types=fetched_types)


def _state_response_is_complete(response: nio.RoomGetStateResponse, fetched_types: frozenset[str] | None) -> bool:
    """A decoder other than stock nio must report which malformed events it dropped."""
    stock = type(response) is nio.RoomGetStateResponse
    untyped = getattr(response, "has_dropped_untyped_state_event", False if stock else None)
    dropped = getattr(response, "dropped_state_event_types", frozenset() if stock else None)
    if (
        untyped
        or (not stock and untyped is not False)
        or not isinstance(dropped, frozenset)
        or any(not isinstance(kind, str) or not kind for kind in dropped)
    ):
        return False
    return not dropped if fetched_types is None else fetched_types.isdisjoint(dropped)


async def read_room_send_state(client: nio.AsyncClient, room_id: str) -> RoomStateSnapshot:
    """Read live state needed for event power, refusing an unavailable or incomplete room."""
    event_types = ("m.room.create", "m.room.power_levels", "m.room.encryption")
    snapshot = await read_room_state(client, room_id, event_types)
    msg = "Unable to read live room send state"
    if snapshot is None or (create := snapshot.events.get(("m.room.create", ""))) is None:
        raise RuntimeError(msg)
    snapshot.require_fetched(*event_types)
    version = create.get("room_version", "1")
    levels = snapshot.events.get(("m.room.power_levels", ""))
    if not isinstance(version, str) or (levels is not None and not valid_power_levels(levels, room_version=version)):
        logger.warning("room_reconciliation_invalid_send_state", room_id=room_id)
        raise RuntimeError(msg)
    return snapshot


async def read_room_member_joined(client: nio.AsyncClient, room_id: str, user_ids: Iterable[str]) -> bool | None:
    """Return whether any of the IDs is joined, or None if a required membership read is unreadable."""
    for user_id in user_ids:
        try:
            response = await client.room_get_state_event(room_id, "m.room.member", user_id)
        except (aiohttp.ClientError, TimeoutError, ValueError):
            logger.warning("room_reconciliation_membership_read_failed", room_id=room_id, exc_info=True)
            return None
        if isinstance(response, nio.RoomGetStateEventResponse):
            content = response.content
            if (
                not isinstance(content, dict)
                or not isinstance(membership := content.get("membership"), str)
                or membership not in _VALID_MEMBERSHIPS
            ):
                logger.warning("room_reconciliation_membership_content_invalid", room_id=room_id)
                return None
            if membership == "join":
                return True
        elif not (isinstance(response, nio.RoomGetStateEventError) and state_failure(response) is StateFailure.MISSING):
            logger.warning("room_reconciliation_membership_unavailable", room_id=room_id, error=str(response))
            return None
    return False


def room_state_snapshot_from_events(
    room_id: str,
    events: Sequence[Mapping[str, Any]],
    fetched_types: frozenset[str] | None = None,
) -> RoomStateSnapshot | None:
    """Build a snapshot from state events, rejecting malformed entries."""
    state: dict[tuple[str, str], dict[str, Any]] = {}
    create_event: Mapping[str, Any] = {}
    for event in events:
        if (
            not isinstance(event, Mapping)
            or not isinstance(event_type := event.get("type"), str)
            or not isinstance(state_key := event.get("state_key"), str)
            or not isinstance(content := event.get("content"), dict)
        ):
            logger.warning("room_reconciliation_state_content_invalid", room_id=room_id)
            return None
        key = (event_type, state_key)
        if key in state and (fetched_types is None or event_type in fetched_types):
            logger.warning("room_reconciliation_duplicate_state", room_id=room_id, event_type=event_type)
            return None
        state[key] = dict(content)
        if key == ("m.room.create", ""):
            create_event = event
    return RoomStateSnapshot(room_id, state, privileged_creators(create_event), fetched_types)


async def read_room_creators(
    client: nio.AsyncClient,
    room_id: str,
    *,
    snapshot: RoomStateSnapshot | None = None,
) -> frozenset[str] | None:
    """Return the users the room's version gives unlimited power, or None when the room state is unreadable.

    Only the full create event names its sender, so a standalone read of a version 12 room fetches that event.
    """
    if snapshot is None:
        try:
            create = await client.room_get_state_event(room_id, "m.room.create")
        except (aiohttp.ClientError, TimeoutError, ValueError):
            logger.warning("room_creators_unreadable", room_id=room_id, exc_info=True)
            return None
        if not isinstance(create, nio.RoomGetStateEventResponse) or not isinstance(create.content, dict):
            logger.warning("room_creators_unreadable", room_id=room_id, error=str(create))
            return None
        if not has_privileged_creators(create_content_room_version(create.content)):
            return frozenset()
        snapshot = await read_room_state(client, room_id, event_types=("m.room.create",))
        if snapshot is None:
            return None
    snapshot.require_fetched("m.room.create")
    return snapshot.creators


async def read_state_event(
    client: nio.AsyncClient,
    room_id: str,
    event_type: str,
    state_key: str = "",
    *,
    snapshot: RoomStateSnapshot | None = None,
) -> nio.RoomGetStateEventResponse | nio.RoomGetStateEventError:
    """Read from an explicit snapshot or fetch for a standalone caller."""
    if snapshot is None:
        return await client.room_get_state_event(room_id, event_type, state_key)
    if snapshot.room_id != room_id:
        message = "Room state snapshot belongs to another room"
        raise ValueError(message)
    snapshot.require_fetched(event_type)
    content = snapshot.events.get((event_type, state_key))
    if content is None:
        return nio.RoomGetStateEventError("State event absent", "M_NOT_FOUND", room_id=room_id)
    return nio.RoomGetStateEventResponse(dict(content), event_type, state_key, room_id)
