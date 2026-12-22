"""The v2 Matrix thread-link wire format: reciprocal peer selectors."""

from __future__ import annotations

import re
from dataclasses import dataclass
from secrets import token_hex
from typing import TYPE_CHECKING, Literal, TypeIs

from mindroom.matrix.provenance import is_restriction_stamp_key
from mindroom.matrix_content_keys import SUPPRESS_PUSH_KEY
from mindroom.matrix_identifiers import storable_matrix_id

if TYPE_CHECKING:
    from collections.abc import Mapping

__all__ = [
    "LINK_EVENT_TYPE",
    "Endpoint",
    "LinkMarker",
    "is_event_id",
    "is_room_id",
    "link_content",
    "new_link_id",
    "parse_link_marker",
]

LINK_EVENT_TYPE = "io.mindroom.thread.link"
_ID = re.compile("[0-9a-f]{64}")
_FIELDS = {"v", "op", "id", "m.relates_to"}
_LINK_FIELDS = _FIELDS | {"peer_room_id", "peer_thread_id"}


def _matrix_id(value: object, prefix: str) -> TypeIs[str]:
    return (
        isinstance(value, str)
        and value.startswith(prefix)
        and len(value) > 1
        and storable_matrix_id(value) is not None
        and not any(char.isspace() or ord(char) < 32 or ord(char) == 127 or char in "?#\\" for char in value[1:])
    )


def is_event_id(value: object) -> TypeIs[str]:
    """Recognize a concrete Matrix event ID, including legacy IDs with a server suffix."""
    return _matrix_id(value, "$")  # Room v3's standard-base64 hashes can contain a slash.


def is_room_id(value: object) -> TypeIs[str]:
    """Recognize a concrete Matrix room ID."""
    return _matrix_id(value, "!") and "/" not in value


def new_link_id() -> str:
    """Return a fresh, semantically opaque 256-bit pairing ID."""
    return token_hex(32)


@dataclass(frozen=True, order=True, slots=True)
class Endpoint:
    """A thread root scoped to a Matrix room."""

    room_id: str
    thread_id: str


@dataclass(frozen=True, slots=True)
class LinkMarker:
    """One local half or cancellation of a thread pair."""

    op: Literal["link", "unlink"]
    id: str
    root_id: str
    peer: Endpoint | None = None


def link_content(marker: LinkMarker) -> dict[str, object]:
    """Serialize a link with its peer or an unlink with no peer selectors."""
    content: dict[str, object] = {
        "v": 2,
        "op": marker.op,
        "id": marker.id,
        "m.relates_to": {"rel_type": "m.reference", "event_id": marker.root_id},
    }
    if marker.op == "link":
        assert marker.peer is not None
        content.update(peer_room_id=marker.peer.room_id, peer_thread_id=marker.peer.thread_id)
    return content


def parse_link_marker(content: Mapping[str, object]) -> LinkMarker | None:
    """Accept only v2 link/unlink markers and the delivery stamps."""
    fields = {key for key in content if key != SUPPRESS_PUSH_KEY and not is_restriction_stamp_key(key)}
    version, op, opaque, relation = (content.get(key) for key in ("v", "op", "id", "m.relates_to"))
    if (
        type(version) is not int
        or version != 2
        or not isinstance(opaque, str)
        or _ID.fullmatch(opaque) is None
        or not isinstance(relation, dict)
        or relation.keys() != {"rel_type", "event_id"}
        or relation.get("rel_type") != "m.reference"
        or not is_event_id(root := relation.get("event_id"))
    ):
        return None
    if op == "unlink" and fields == _FIELDS:
        return LinkMarker("unlink", opaque, root)
    if (
        op == "link"
        and fields == _LINK_FIELDS
        and is_room_id(peer_room_id := content.get("peer_room_id"))
        and is_event_id(peer_thread_id := content.get("peer_thread_id"))
    ):
        return LinkMarker("link", opaque, root, Endpoint(peer_room_id, peer_thread_id))
    return None
