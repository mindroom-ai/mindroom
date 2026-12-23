"""Verify and write reciprocal Matrix thread-link markers."""

from __future__ import annotations

import asyncio
from contextlib import aclosing, suppress
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, Literal

from nio.api import RelationshipType

from mindroom.custom_tools.thread_link_access import LINK_READ_ERRORS
from mindroom.matrix.client_delivery import send_message_result
from mindroom.matrix.history_visibility import is_valid_history_timestamp
from mindroom.matrix.provenance import TurnOutput
from mindroom.matrix.thread_links import (
    LINK_EVENT_TYPE,
    Endpoint,
    LinkMarker,
    is_event_id,
    link_content,
    new_link_id,
    parse_link_marker,
)
from mindroom.matrix_content_keys import SUPPRESS_PUSH_KEY
from mindroom.matrix_identifiers import is_concrete_matrix_user_id

if TYPE_CHECKING:
    from mindroom.custom_tools.thread_link_access import LinkAccess
    from mindroom.turn_restrictions import TurnRestrictions

__all__ = [
    "ThreadLinkError",
    "collect_thread_links",
    "mutate_pair",
]

_RELATION_LIMIT = 100
_ENCRYPTED_SCAN_LIMIT = 3 * _RELATION_LIMIT
_RELATION_DEADLINE = 10.0


class ThreadLinkError(ValueError):
    """A link pair could not be authorized, verified, or written."""


def _marker_write_allowed(access: LinkAccess, room_id: str, *, encrypted: bool) -> bool:
    """Require nio's current cache to support the intended wire encryption."""
    if not encrypted:
        return not access.cached_encrypted(room_id)
    client = access.context.client
    cached = client.rooms.get(room_id)
    return cached is not None and cached.encrypted and client.olm is not None


async def _writable_encryption(access: LinkAccess, room_id: str) -> bool | None:
    if (room := await access.room(room_id)) is None:
        return None
    encrypted = room[0].encrypted or access.cached_encrypted(room_id)
    return encrypted if _marker_write_allowed(access, room_id, encrypted=encrypted) else None


async def _write_marker(
    access: LinkAccess,
    endpoint: Endpoint,
    op: Literal["link", "unlink"],
    link_id: str,
    restrictions: TurnRestrictions,
    *,
    peer: Endpoint | None = None,
) -> bool:
    room_id = endpoint.room_id
    encrypted = await _writable_encryption(access, room_id)
    if encrypted is None:
        return False

    try:
        async with asyncio.timeout(_RELATION_DEADLINE):
            delivered = await send_message_result(
                access.context.client,
                room_id,
                {**link_content(LinkMarker(op, link_id, endpoint.thread_id, peer)), SUPPRESS_PUSH_KEY: True},
                provenance=TurnOutput(restrictions),
                message_type=LINK_EVENT_TYPE,
                wire_event_type="m.room.encrypted" if encrypted else LINK_EVENT_TYPE,
                write_allowed=lambda: _marker_write_allowed(access, room_id, encrypted=encrypted),
            )
    except (*LINK_READ_ERRORS, TimeoutError):
        return False
    return delivered is not None


@dataclass(frozen=True, slots=True)
class _LinkRecord:
    """One parsed local marker and its audience visibility."""

    event_id: str
    sender: str
    marker: LinkMarker
    timestamp: int
    visible: bool = True


def _marker(endpoint: Endpoint, source: dict[str, Any]) -> _LinkRecord | None:
    content = source.get("content")
    if (
        not isinstance(content, dict)
        or (marker := parse_link_marker(content)) is None
        or not is_event_id(event_id := source.get("event_id"))
        or not isinstance(sender := source.get("sender"), str)
        or not is_concrete_matrix_user_id(sender)
        or not is_valid_history_timestamp(timestamp := source.get("origin_server_ts"))
        or marker.root_id != endpoint.thread_id
        or marker.peer == endpoint
    ):
        return None
    return _LinkRecord(event_id, sender, marker, timestamp)


async def _read_local_markers(access: LinkAccess, endpoint: Endpoint) -> tuple[set[_LinkRecord], int | None]:
    """Read root markers and their capacity count, or None for an unverified snapshot."""
    records: set[_LinkRecord] = set()
    try:
        if (room := await access.room(endpoint.room_id)) is None:
            return set(), None
        # Encrypted markers only expose the relation on the wire, not their custom event type.
        encrypted = room[0].encrypted or access.cached_encrypted(endpoint.room_id)
        scan_limit = _ENCRYPTED_SCAN_LIMIT if encrypted else _RELATION_LIMIT
        marker_count = 0
        async with (
            asyncio.timeout(_RELATION_DEADLINE),
            aclosing(
                access.context.client.room_get_event_relations(
                    endpoint.room_id,
                    endpoint.thread_id,
                    rel_type=RelationshipType.reference,
                    limit=_RELATION_LIMIT,
                    event_type=None if encrypted else LINK_EVENT_TYPE,
                ),
            ) as events,
        ):
            for count in range(scan_limit):
                event = await anext(events, None)
                if event is None:
                    return records, marker_count if encrypted else count
                readable = access.timeline_event(endpoint.room_id, event)
                if readable is None or readable.source.get("type") != LINK_EVENT_TYPE:
                    continue
                marker_count += 1
                if (record := _marker(endpoint, readable.source)) is None:
                    continue
                # An older, invisible marker must not invalidate unrelated fresh pairs. A
                # known invisible unlink can still suppress its own ID without exposing it.
                records.add(replace(record, visible=await access.visible(endpoint.room_id, record.timestamp)))
            if encrypted:
                # Newest first: the window cannot omit a newer unlink for a link we read.
                return records, marker_count
    except (*LINK_READ_ERRORS, TimeoutError):
        pass
    return set(), None


def _visible_reciprocal_keys(records: set[_LinkRecord], peer: Endpoint) -> set[tuple[str, str]]:
    visible: set[tuple[str, str]] = set()
    conflicting: set[tuple[str, str]] = set()
    for record in records:
        if record.marker.op != "link":
            continue
        key = (record.sender, record.marker.id)
        if record.marker.peer != peer:
            conflicting.add(key)
        elif record.visible:
            visible.add(key)
    return visible - conflicting


def _canceled_ids(records: set[_LinkRecord]) -> set[str]:
    return {record.marker.id for record in records if record.marker.op == "unlink"}


def _active_link_ids(
    focus: Endpoint,
    focus_markers: set[_LinkRecord],
    other: Endpoint,
    other_markers: set[_LinkRecord],
) -> list[str]:
    """Return IDs with reciprocal visible halves, no conflicts, and no unlink at either end."""
    if focus == other:
        return []
    reciprocal = _visible_reciprocal_keys(focus_markers, other) & _visible_reciprocal_keys(other_markers, focus)
    return sorted({opaque for _, opaque in reciprocal} - _canceled_ids(focus_markers) - _canceled_ids(other_markers))


async def collect_thread_links(access: LinkAccess, focus: Endpoint, other: Endpoint | None) -> list[dict[str, str]]:
    """List only peers proven by direct reads of both roots and their markers."""
    local, local_count = await _read_local_markers(access, focus)
    if local_count is None:
        msg = "Could not verify this thread's link records."
        raise ThreadLinkError(msg)

    async def verify(peer: Endpoint) -> bool:
        if await access.root(peer) is not None:
            remote, count = await _read_local_markers(access, peer)
            if count is not None:
                return bool(_active_link_ids(focus, local, peer, remote))
        msg = "Could not verify the counterpart's link records."
        raise ThreadLinkError(msg)

    verified: list[Endpoint] = []
    if other is not None:
        async with asyncio.timeout(20):
            if await verify(other):
                verified.append(other)
    else:
        canceled = _canceled_ids(local)
        candidates = sorted(
            {
                peer
                for record in local
                if record.visible and (peer := record.marker.peer) is not None and record.marker.id not in canceled
            },
        )
        slots = asyncio.Semaphore(8)

        async def try_peer(peer: Endpoint) -> None:
            async with slots:
                with suppress(*LINK_READ_ERRORS, TimeoutError):
                    async with asyncio.timeout(5):
                        if await verify(peer):
                            verified.append(peer)

        with suppress(TimeoutError):
            async with asyncio.timeout(20):
                await asyncio.gather(*(try_peer(peer) for peer in candidates))
    return [{"room_id": peer.room_id, "thread_id": peer.thread_id} for peer in sorted(verified)]


def _has_link_capacity(records: set[_LinkRecord], marker_count: int) -> bool:
    # Reserve a future unlink per uncanceled ID, even for invisible or incomplete halves.
    linked = {record.marker.id for record in records if record.marker.op == "link"}
    return marker_count + len(linked - _canceled_ids(records)) + 2 < _RELATION_LIMIT


async def _write_link_pair(
    access: LinkAccess,
    focus: Endpoint,
    other: Endpoint,
    restrictions: TurnRestrictions,
) -> None:
    for room_id in dict.fromkeys((focus.room_id, other.room_id)):
        if await _writable_encryption(access, room_id) is None:
            msg = "Could not confirm both halves of the link."
            raise ThreadLinkError(msg)
    link_id = new_link_id()
    if not (
        await _write_marker(access, focus, "link", link_id, restrictions, peer=other)
        and await _write_marker(access, other, "link", link_id, restrictions, peer=focus)
    ):
        msg = "Could not confirm both halves of the link."
        raise ThreadLinkError(msg)


async def mutate_pair(
    access: LinkAccess,
    action: Literal["link", "unlink"],
    focus: Endpoint,
    other: Endpoint,
    restrictions: TurnRestrictions,
) -> bool:
    """Authorize and idempotently add or cancel the ordinary pair, independent of the caller."""
    if focus == other or await access.root(focus) is None or await access.root(other) is None:
        msg = "No accessible current thread or distinct counterpart."
        raise ThreadLinkError(msg)
    can_write_other = await access.root(other, output_room_id=other.room_id) is not None
    if action == "link" and (not can_write_other or await access.root(focus, output_room_id=other.room_id) is None):
        msg = "No accessible current thread or distinct counterpart."
        raise ThreadLinkError(msg)
    (local, local_count), (counterpart, counterpart_count) = await asyncio.gather(
        _read_local_markers(access, focus),
        _read_local_markers(access, other),
    )
    if local_count is None or counterpart_count is None:
        msg = "Could not verify both endpoints' link records."
        raise ThreadLinkError(msg)
    existing = _active_link_ids(focus, local, other, counterpart)
    if action == "link" and existing:
        return False
    # Agent-created links reserve the unlink slots; externally written markers may fill them.
    has_capacity = (
        _has_link_capacity(local, local_count) and _has_link_capacity(counterpart, counterpart_count)
        if action == "link"
        else local_count + len(existing) < _RELATION_LIMIT
    )
    if not has_capacity:
        msg = "A thread has reached its link marker limit."
        raise ThreadLinkError(msg)
    if action == "link":
        await _write_link_pair(access, focus, other, restrictions)
        return True

    # Suppress at the focus. Mirror only when the other audience can read its prior marker and has space.
    mirror = {
        record.marker.id
        for record in counterpart
        if can_write_other
        and counterpart_count + len(existing) < _RELATION_LIMIT
        and record.marker.op == "link"
        and record.marker.id in existing
        and await access.visible(other.room_id, record.timestamp, output_room_id=other.room_id)
    }
    for link_id in existing:
        writable = (focus, other) if link_id in mirror else (focus,)
        if not any(
            await asyncio.gather(*(_write_marker(access, ep, action, link_id, restrictions) for ep in writable)),
        ):
            msg = "Could not confirm removal of the link."
            raise ThreadLinkError(msg)
    return bool(existing)
