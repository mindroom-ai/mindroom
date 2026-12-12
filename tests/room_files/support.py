"""Matrix fixtures shared by room-file surface and authorization tests."""

from __future__ import annotations

from typing import TYPE_CHECKING

from mindroom.matrix.client_session import _RoomStateResponse

if TYPE_CHECKING:
    import nio

ROOM = "!files:example.org"
OTHER_ROOM = "!other:example.org"
ALICE = "@alice:example.org"
BOB = "@bob:example.org"
BOT = "@mindroom_helper:example.org"


def event(event_type: str, content: object, key: str = "", *, sender: str = ALICE) -> dict[str, object]:
    """Build the state event shape seen by the wire decoder."""
    return {
        "type": event_type,
        "state_key": key,
        "content": content,
        "event_id": f"${event_type}-{key}",
        "sender": sender,
        "origin_server_ts": 1,
    }


def plaintext(room_id: str = ROOM, *, power: dict[str, object] | None = None) -> nio.RoomGetStateResponse:
    """Build complete plaintext state from the normal wire decoder."""
    response = _RoomStateResponse.from_dict(
        [event("m.room.create", {}), event("m.room.power_levels", power or {})],
        room_id,
    )
    assert isinstance(response, _RoomStateResponse)
    return response
