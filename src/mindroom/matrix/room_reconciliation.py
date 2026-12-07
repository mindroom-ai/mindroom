"""Pass-local authoritative room state for administration and invitations."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import aiohttp
import nio

from mindroom.logging_config import get_logger
from mindroom.matrix.room_power import create_content_room_version, has_privileged_creators, privileged_creators
from mindroom.matrix.state_failures import StateFailure, state_failure

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

__all__ = [
    "RoomStateSnapshot",
    "read_room_creators",
    "read_room_member_joined",
    "read_room_state",
    "read_state_event",
    "room_state_snapshot_from_events",
]

logger = get_logger(__name__)

_VALID_MEMBERSHIPS = frozenset({"join", "invite", "leave", "ban", "knock"})


@dataclass(frozen=True)
class RoomStateSnapshot:
    """One complete remote state read; never persisted or inferred from sync defaults."""

    room_id: str
    events: dict[tuple[str, str], dict[str, Any]]
    # Users the room version gives unlimited power: room version 12 creators, which power levels never list.
    creators: frozenset[str]

    def present_user_ids(self) -> set[str]:
        """Return joined or invited users, both of which already satisfy invitation."""
        return {
            state_key
            for (event_type, state_key), content in self.events.items()
            if event_type == "m.room.member" and content.get("membership") in {"join", "invite"}
        }


async def read_room_state(client: nio.AsyncClient, room_id: str) -> RoomStateSnapshot | None:
    """Fetch complete state; unreadable state is not an empty room."""
    try:
        response = await client.room_get_state(room_id)
    except (aiohttp.ClientError, TimeoutError, ValueError):
        logger.warning("room_reconciliation_state_read_failed", room_id=room_id, exc_info=True)
        return None
    if not isinstance(response, nio.RoomGetStateResponse) or response.room_id != room_id:
        logger.warning("room_reconciliation_state_unavailable", room_id=room_id, error=str(response))
        return None
    return room_state_snapshot_from_events(room_id, response.events)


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


def room_state_snapshot_from_events(room_id: str, events: Sequence[Mapping[str, Any]]) -> RoomStateSnapshot | None:
    """Build a snapshot from a complete state response, rejecting malformed events."""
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
        state[event_type, state_key] = dict(content)
        if event_type == "m.room.create" and not create_event:
            create_event = event
    return RoomStateSnapshot(room_id, state, privileged_creators(create_event))


async def read_room_creators(
    client: nio.AsyncClient,
    room_id: str,
    *,
    snapshot: RoomStateSnapshot | None = None,
) -> frozenset[str] | None:
    """Return the users the room's version gives unlimited power, or None when the room state is unreadable.

    Only the full create event names its sender, so a standalone read of a version 12 room reads full state.
    """
    if snapshot is not None:
        return snapshot.creators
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
    full_state = await read_room_state(client, room_id)
    return None if full_state is None else full_state.creators


async def read_state_event(
    client: nio.AsyncClient,
    room_id: str,
    event_type: str,
    state_key: str = "",
    *,
    snapshot: RoomStateSnapshot | None = None,
) -> nio.RoomGetStateEventResponse | nio.RoomGetStateEventError:
    """Read from an explicit complete snapshot or fetch for a standalone caller."""
    if snapshot is None:
        return await client.room_get_state_event(room_id, event_type, state_key)
    if snapshot.room_id != room_id:
        message = "Room state snapshot belongs to another room"
        raise ValueError(message)
    content = snapshot.events.get((event_type, state_key))
    if content is None:
        return nio.RoomGetStateEventError("State event absent", "M_NOT_FOUND", room_id=room_id)
    return nio.RoomGetStateEventResponse(dict(content), event_type, state_key, room_id)
