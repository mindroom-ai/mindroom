"""Matrix fixtures shared by room-file surface and authorization tests."""

from __future__ import annotations

import hashlib
from typing import TYPE_CHECKING

from mindroom.matrix.client_session import _RoomStateResponse
from mindroom.room_files import operations, trash
from mindroom.room_files.models import RoomAccess

if TYPE_CHECKING:
    from pathlib import Path

    import nio

    from mindroom.room_files.models import EntryInfo, TrashedEntryInfo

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


ALICE_WRITER = RoomAccess(ROOM, ALICE, True, False)
BOB_WRITER = RoomAccess(ROOM, BOB, True, False)
OTHER_WRITER = RoomAccess(OTHER_ROOM, ALICE, True, False)


def blob_path(root: Path, data: bytes) -> Path:
    """Locate the immutable storage object for a payload."""
    digest = hashlib.sha256(data).hexdigest()
    return root / "tracking/room_files/blobs" / digest[:2] / digest


def trash_latest(root: Path, entry: EntryInfo, access: RoomAccess = ALICE_WRITER) -> TrashedEntryInfo:
    """Trash an entry using its current ETag after any setup changes."""
    latest = operations.get_entry(root, access.room_id, entry.entry_id)
    return trash.trash_entry(root, access, entry_id=entry.entry_id, expected_etag=latest.etag)
