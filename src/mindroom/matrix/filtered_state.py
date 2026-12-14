"""Shared dispatch for exact-type Matrix room state reads."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Collection

    import nio

__all__ = ["AUTHORIZATION_STATE_TYPES", "read_filtered_room_state"]

AUTHORIZATION_STATE_TYPES: tuple[str, ...] = (
    "m.room.create",
    "m.room.encryption",
    "m.room.history_visibility",
    "m.room.tombstone",
    "m.room.member",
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
