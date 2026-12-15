"""The v1 thread-link wire and reference parsing, independent of tool authority."""

from __future__ import annotations

import re
from collections import Counter
from contextlib import suppress
from dataclasses import dataclass
from html.parser import HTMLParser
from secrets import token_hex
from typing import TYPE_CHECKING, Literal, TypeIs
from urllib.parse import parse_qs, unquote, urlsplit

from mindroom.matrix.visible_body import strip_matrix_rich_reply_fallback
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
    "origin_content",
    "parse_link_marker",
    "parse_origin",
]

LINK_EVENT_TYPE = "io.mindroom.thread.link"
ORIGIN_KEY = "io.mindroom.origin"
_ID = re.compile("[0-9a-f]{64}")
_URL = re.compile(r"(?:(?<![\w@/])https://|(?<![^\s(<])matrix:(?:roomid|r)/)[^\s<>\[\]()\"']+")
_CHAT_SECTIONS = frozenset({"home", "direct", "room", "activity", "threads"})
_HIDDEN_HTML = (
    frozenset(["code", "pre", "mx-reply", "style", "script", "textarea", "option", "noscript", "iframe", "template"])
    # Chat renders these custom HTML blocks collapsed by default.
    | frozenset({"think", "debug", "system", "plan", "analysis", "research"})
)
_VOID_HTML = frozenset(
    ["area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "param", "source", "track", "wbr"],
)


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


def origin_content(origin: LocalOrigin | str) -> dict[str, object]:
    """Serialize only the optional v1 origin field of a message."""
    value = {"id": origin} if isinstance(origin, str) else {"thread_id": origin.thread_id, "event_id": origin.event_id}
    return {ORIGIN_KEY: {"v": 1, **value}}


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
        # Track subtree boundaries only inside hidden content or a closed disclosure.
        self._scopes: list[tuple[str, bool, bool]] = []  # tag, hidden, awaiting first direct summary
        self._scope_tags: Counter[str] = Counter()
        self._href: str | None = None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attributes = dict(attrs)
        spoiled = "data-mx-spoiler" in attributes
        if spoiled and self._href is not None:
            self._href = ""  # Chat also hides the target of an anchor with a spoiled label.
        hidden = self._scopes[-1][1] if self._scopes else False
        if tag == "summary" and self._scopes and self._scopes[-1][2]:
            self._scopes[-1] = ("details", True, False)
            hidden = False
        hidden = hidden or spoiled or tag in _HIDDEN_HTML or (tag in ("div", "span") and "data-mx-maths" in attributes)
        closed = tag == "details" and "open" not in attributes
        if tag not in _VOID_HTML and (self._scopes or hidden or closed):
            self._scopes.append((tag, hidden or closed, closed and not hidden))
            self._scope_tags[tag] += 1
        if not hidden and tag == "a" and (href := attributes.get("href")):
            self._href = href.strip()

    def handle_endtag(self, tag: str) -> None:
        if self._scopes:
            # Do not unwind for unmatched tags. A matching close can end implicitly closed children.
            if tag not in self._scope_tags:
                return
            while True:
                owner, hidden, _ = self._scopes.pop()
                self._scope_tags[owner] -= 1
                if not self._scope_tags[owner]:
                    del self._scope_tags[owner]
                if owner == tag:
                    break
                if owner == "a" and not hidden:
                    self._href = None
            if hidden:
                return
        if tag == "a":
            if self._href:
                self.urls.append(self._href)
            self._href = None

    def handle_data(self, data: str) -> None:
        if (not self._scopes or not self._scopes[-1][1]) and self._href is None:
            self.urls.extend(_URL.findall(data))


def _room_selector(value: str) -> bool:
    return is_room_id(value) or (_matrix_id(value, "#") and ":" in value)


def _permalink(url: str) -> tuple[str, str, str | None] | None:
    """Decode the room selector, event, and optional Chat thread hint from a real permalink."""
    try:
        parts = urlsplit(url.rstrip(".,;"))
    except ValueError:
        return None
    hint = None
    if parts.scheme == "matrix" and not (parts.netloc or parts.fragment):
        kind, *path = (unquote(part) for part in parts.path.split("/"))
        if kind not in ("roomid", "r") or len(path) != 3 or path[1] != "e":
            return None
        segments = [("!" if kind == "roomid" else "#") + path[0], "$" + path[2]]
    elif parts.scheme != "https":
        return None
    elif parts.netloc == "matrix.to" and parts.path in ("", "/") and parts.fragment.startswith("/"):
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


def linked_permalinks(
    content: Mapping[str, object],
    *,
    original_content: Mapping[str, object] | None = None,
) -> tuple[tuple[str, str, str | None], ...]:
    """Read visible URL or anchor targets without following quote fallback or arbitrary URLs."""
    urls = None
    if (
        content.get("format") == "org.matrix.custom.html"
        and isinstance(html := content.get("formatted_body"), str)
        and html
    ):
        parser = _Anchors()
        # Malformed HTML (such as an oversized numeric character reference) must not lose the plain-text links.
        with suppress(ValueError):
            parser.feed(html)
            parser.close()
            urls = parser.urls
    if urls is None:
        body = content.get("body")
        if not isinstance(body, str):
            return ()
        # Edits replace the body, not the original's reply relation. A thread alone is not a quoted reply.
        relation = (content if original_content is None else original_content).get("m.relates_to")
        reply = (
            relation.get("m.in_reply_to")
            if isinstance(relation, dict) and relation.get("is_falling_back") is not True
            else None
        )
        legacy_reply = isinstance(reply, dict) and is_event_id(reply.get("event_id"))
        urls = _URL.findall(
            strip_matrix_rich_reply_fallback(body, require_sender=True, allow_bare_quote=legacy_reply),
        )
    # Bound work and point lookups even for a message full of links.
    return tuple(dict.fromkeys(parsed for url in urls[:32] if (parsed := _permalink(url)) is not None))
