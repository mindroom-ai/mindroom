"""Shared dispatch for exact-type Matrix room state reads."""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol, runtime_checkable

if TYPE_CHECKING:
    from collections.abc import Collection

    import nio

__all__ = ["AUTHORIZATION_STATE_TYPES", "read_filtered_room_state", "room_state_complete"]

AUTHORIZATION_STATE_TYPES: tuple[str, ...] = (
    "m.room.create",
    "m.room.encryption",
    "m.room.history_visibility",
    "m.room.tombstone",
    "m.room.member",
)


@runtime_checkable
class _RoomStateDropReport(Protocol):
    """The completeness metadata present when the Matrix decoder filters invalid events."""

    has_dropped_untyped_state_event: bool
    dropped_state_event_types: frozenset[str]


def room_state_complete(response: nio.RoomGetStateResponse, room_id: str, relevant_types: Collection[str]) -> bool:
    """Require the requested room and no dropped events of any type used to authorize access."""
    import nio  # noqa: PLC0415

    if (
        response.room_id != room_id
        or not isinstance(response.events, list)
        or any(isinstance(event, dict) and event.get("room_id", room_id) != room_id for event in response.events)
    ):
        return False
    # Nio's base response does not drop events; a filtering response must attest completeness.
    return type(response) is nio.RoomGetStateResponse or (
        isinstance(response, _RoomStateDropReport)
        and response.has_dropped_untyped_state_event is False
        and isinstance(response.dropped_state_event_types, frozenset)
        and all(
            isinstance(kind, str) and kind and kind not in relevant_types for kind in response.dropped_state_event_types
        )
    )


async def read_filtered_room_state(
    client: nio.AsyncClient,
    room_id: str,
    event_types: Collection[str] | None,
) -> nio.RoomGetStateResponse | nio.RoomGetStateError:
    """Read full state unless types are specified and the client has a strict reader."""
    if event_types is None:
        return await client.room_get_state(room_id)
    # Instance attribute lookup can manufacture this method on unspecced mocks.
    reader = getattr(type(client), "room_get_filtered_state", None)
    if callable(reader):
        return await reader(client, room_id, event_types)
    return await client.room_get_state(room_id)
