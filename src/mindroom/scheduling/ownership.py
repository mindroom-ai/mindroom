"""Read the joined-room membership and power view used during schedule recovery."""

from __future__ import annotations

from typing import TYPE_CHECKING

import nio

if TYPE_CHECKING:
    from collections.abc import Iterable

__all__ = ["ROOM_AUTH_STATE", "room_from_state"]

ROOM_AUTH_STATE = ("m.room.create", "m.room.member", "m.room.power_levels", "m.room.encryption")


def room_from_state(room_id: str, own_user_id: str, events: Iterable[dict[str, object]]) -> nio.MatrixRoom:
    """Build the membership and power view of a room from its full state, as Matrix sync would."""
    room = nio.MatrixRoom(room_id, own_user_id)
    for source in events:
        # nio's room view acts only on `m.` events, so MindRoom's own state, such as every finished task, is skipped.
        if (
            not isinstance(source, dict)
            or source.get("room_id", room_id) != room_id
            or not str(source.get("type")).startswith("m.")
        ):
            continue
        event = nio.Event.parse_event(dict(source))
        if isinstance(event, nio.RoomMemberEvent):
            room.handle_membership(event)
        elif isinstance(event, nio.Event):
            room.handle_event(event)
    return room
