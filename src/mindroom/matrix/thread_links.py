"""The v1 thread-link wire and reference parsing, independent of tool authority."""

from __future__ import annotations

import re
from contextlib import suppress
from dataclasses import dataclass
from html.parser import HTMLParser
from secrets import token_hex
from typing import TYPE_CHECKING, Literal, TypeIs
from urllib.parse import parse_qs, unquote, urlsplit

from mindroom.matrix_identifiers import storable_matrix_id

if TYPE_CHECKING:
    from collections.abc import Mapping

__all__ = [
    "LINK_EVENT_TYPE",
    "ORIGIN_KEY",
    "Endpoint",
    "LinkMarker",
    "LocalOrigin",
    "is_event_id",
    "is_room_id",
    "link_content",
    "linked_permalinks",
    "new_link_id",
    "parse_link_marker",
    "parse_origin",
]

LINK_EVENT_TYPE = "io.mindroom.thread.link"
ORIGIN_KEY = "io.mindroom.origin"
_ID = re.compile("[0-9a-f]{64}")
_URL = re.compile(r"(?<![\w@/])https://[^\s<>\[\]()\"']+")
_REPLY_PREFIX = re.compile(r"\A(?:>[^\n]*\n)+\n")
_CHAT_SECTIONS = frozenset({"home", "direct", "activity", "threads"})


def _matrix_id(value: object, prefix: str) -> TypeIs[str]:
    return (
        isinstance(value, str)
        and value.startswith(prefix)
        and len(value) > 1
        and storable_matrix_id(value) is not None
        and not any(char.isspace() or ord(char) < 32 or ord(char) == 127 or char in "/?#\\" for char in value[1:])
    )


def is_event_id(value: object) -> TypeIs[str]:
    """Recognize a concrete Matrix event ID, including legacy IDs with a server suffix."""
    return _matrix_id(value, "$")


def is_room_id(value: object) -> TypeIs[str]:
    """Recognize a concrete Matrix room ID."""
    return _matrix_id(value, "!")


def new_link_id() -> str:
    """Return a fresh, semantically opaque 256-bit pairing ID."""
    return token_hex(32)


@dataclass(frozen=True, order=True, slots=True)
class Endpoint:
    """A thread root scoped to a Matrix room."""

    room_id: str
    thread_id: str


@dataclass(frozen=True, slots=True)
class LocalOrigin:
    """Origin within the same room as its message."""

    thread_id: str
    event_id: str


@dataclass(frozen=True, slots=True)
class LinkMarker:
    """One sender's local half of a pair, a cancellation, or a source anchor."""

    op: Literal["link", "unlink", "origin"]
    id: str
    root_id: str
    anchor_id: str | None = None


def link_content(marker: LinkMarker) -> dict[str, object]:
    """Serialize one local marker without any counterpart information."""
    return {
        "v": 1,
        "op": marker.op,
        "id": marker.id,
        "m.relates_to": {"rel_type": "m.reference", "event_id": marker.root_id},
        **({"event_id": marker.anchor_id} if marker.anchor_id is not None else {}),
    }


def _opaque_id(value: object) -> TypeIs[str]:
    return isinstance(value, str) and _ID.fullmatch(value) is not None


def _v1(value: Mapping[str, object]) -> bool:
    version = value.get("v")
    return type(version) is int and version == 1


def parse_origin(content: Mapping[str, object]) -> LocalOrigin | str | None:
    """Read original message content as a local origin or an opaque cross-room ID."""
    origin = content.get(ORIGIN_KEY)
    if not isinstance(origin, dict) or not _v1(origin):
        return None
    if origin.keys() == {"v", "id"} and _opaque_id(opaque := origin.get("id")):
        return opaque
    if (
        origin.keys() == {"v", "thread_id", "event_id"}
        and is_event_id(root := origin.get("thread_id"))
        and is_event_id(anchor := origin.get("event_id"))
    ):
        return LocalOrigin(root, anchor)
    return None


def parse_link_marker(content: Mapping[str, object]) -> LinkMarker | None:
    """Accept only the identifiers and relation allowed for a v1 local marker."""
    relation = content.get("m.relates_to")
    op = content.get("op")
    if (
        not _v1(content)
        or not _opaque_id(opaque := content.get("id"))
        or not isinstance(relation, dict)
        or relation.keys() != {"rel_type", "event_id"}
        or relation.get("rel_type") != "m.reference"
        or not is_event_id(root := relation.get("event_id"))
    ):
        return None
    # Delivery stamps restricted-turn provenance outside the wire fields.
    if op == "origin" and is_event_id(anchor := content.get("event_id")):
        return LinkMarker("origin", opaque, root, anchor)
    if op in ("link", "unlink") and "event_id" not in content:
        return LinkMarker("link" if op == "link" else "unlink", opaque, root)
    return None


class _Anchors(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.urls: list[str] = []
        self._reply_depth = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "mx-reply":
            self._reply_depth += 1
        if tag == "a" and not self._reply_depth and (href := dict(attrs).get("href")):
            self.urls.append(href)

    def handle_endtag(self, tag: str) -> None:
        if tag == "mx-reply" and self._reply_depth:
            self._reply_depth -= 1

    def handle_data(self, data: str) -> None:
        if not self._reply_depth:
            self.urls.extend(_URL.findall(data))


def _room_selector(value: str) -> bool:
    return is_room_id(value) or (_matrix_id(value, "#") and ":" in value)


def _permalink(url: str) -> tuple[str, str, str | None] | None:
    """Decode the room selector, event, and optional Chat thread hint from a real permalink."""
    try:
        parts = urlsplit(url.rstrip(".,;"))
    except ValueError:
        return None
    if parts.scheme != "https":
        return None
    hint = None
    if parts.netloc == "matrix.to" and parts.path in ("", "/") and parts.fragment.startswith("/"):
        segments = [unquote(part) for part in parts.fragment[1:].split("?", 1)[0].split("/")]
    elif parts.netloc == "chat.mindroom.chat" and not parts.fragment and parts.path.startswith("/"):
        segments = [unquote(part) for part in parts.path[1:].removesuffix("/").split("/")]
        if segments[0] in _CHAT_SECTIONS or (
            len(segments) > 1 and _room_selector(segments[0]) and _room_selector(segments[1])
        ):
            segments = segments[1:]
        hint = parse_qs(parts.query).get("threadId", [None])[0]
        if len(segments) == 1 and hint is not None:
            segments.append(hint)
    else:
        return None
    if len(segments) != 2 or not _room_selector(segments[0]):
        return None
    return (segments[0], segments[1], hint) if is_event_id(segments[1]) else None


def linked_permalinks(content: Mapping[str, object]) -> tuple[tuple[str, str, str | None], ...]:
    """Read visible URL or anchor targets without following quote fallback or arbitrary URLs."""
    body = content.get("body")
    urls = _URL.findall(_REPLY_PREFIX.sub("", body)) if isinstance(body, str) else []
    if content.get("format") == "org.matrix.custom.html" and isinstance(html := content.get("formatted_body"), str):
        parser = _Anchors()
        # Malformed HTML (such as an oversized numeric character reference) must not lose the plain-text links.
        with suppress(ValueError):
            parser.feed(html)
            urls.extend(parser.urls)
    # Bound work and point lookups even for a message full of links.
    return tuple(dict.fromkeys(parsed for url in urls[:32] if (parsed := _permalink(url)) is not None))
