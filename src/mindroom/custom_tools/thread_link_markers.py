"""Scoped Matrix discovery and endpoint verification for local link markers."""

from __future__ import annotations

import asyncio
from collections import defaultdict
from contextlib import aclosing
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
    from collections.abc import Iterable

    from mindroom.custom_tools.thread_link_access import LinkAccess
    from mindroom.turn_restrictions import TurnRestrictions

__all__ = [
    "LinkRecord",
    "ThreadLinkError",
    "active_link_ids",
    "marker_pairs",
    "mutate_pair",
    "read_local_markers",
    "room_markers",
]

_RELATION_PAGE_SIZE = 100
_RELATION_DEADLINE = 10.0


class ThreadLinkError(ValueError):
    """A link pair could not be authorized, verified, or written."""


async def _write_marker(
    access: LinkAccess,
    endpoint: Endpoint,
    op: Literal["link", "unlink"],
    link_id: str,
    restrictions: TurnRestrictions,
) -> bool:
    try:
        async with asyncio.timeout(_RELATION_DEADLINE):
            delivered = await send_message_result(
                access.context.client,
                endpoint.room_id,
                {**link_content(LinkMarker(op, link_id, endpoint.thread_id)), SUPPRESS_PUSH_KEY: True},
                provenance=TurnOutput(restrictions),
                message_type=LINK_EVENT_TYPE,
                write_allowed=lambda: not access.cached_encrypted(endpoint.room_id),
            )
    except (*LINK_READ_ERRORS, TimeoutError):
        return False
    return delivered is not None


@dataclass(frozen=True, slots=True)
class LinkRecord:
    """One parsed marker bound to its local endpoint and audience visibility."""

    endpoint: Endpoint
    event_id: str
    sender: str
    marker: LinkMarker
    timestamp: int
    visible: bool = True


def _marker(room_id: str, source: dict[str, Any] | None) -> LinkRecord | None:
    if source is None or source.get("type") != LINK_EVENT_TYPE:
        return None
    content = source.get("content")
    if (
        not isinstance(content, dict)
        or (marker := parse_link_marker(content)) is None
        or not is_event_id(event_id := source.get("event_id"))
        or not isinstance(sender := source.get("sender"), str)
        or not is_concrete_matrix_user_id(sender)
        or not is_valid_history_timestamp(timestamp := source.get("origin_server_ts"))
    ):
        return None
    return LinkRecord(Endpoint(room_id, marker.root_id), event_id, sender, marker, timestamp)


async def read_local_markers(access: LinkAccess, endpoint: Endpoint) -> tuple[set[LinkRecord], bool]:
    """Read reference relations for a specific root, marking unverified/truncated snapshots."""
    if await access.room(endpoint.room_id) is None:
        return set(), False
    records: set[LinkRecord] = set()
    try:
        async with (
            asyncio.timeout(_RELATION_DEADLINE),
            aclosing(
                access.context.client.room_get_event_relations(
                    endpoint.room_id,
                    endpoint.thread_id,
                    rel_type=RelationshipType.reference,
                    limit=_RELATION_PAGE_SIZE,
                    event_type=LINK_EVENT_TYPE,
                ),
            ) as events,
        ):
            # The SDK limit is per page. A truncated snapshot cannot prove a pair is active.
            for _ in range(_RELATION_PAGE_SIZE):
                event = await anext(events, None)
                if event is None:
                    return records, True
                source = access.event_source(endpoint.room_id, event)
                if (record := _marker(endpoint.room_id, source)) is None or record.endpoint != endpoint:
                    continue
                # An older, invisible marker must not invalidate unrelated fresh pairs. A
                # known invisible unlink can still suppress its own ID without exposing it.
                records.add(replace(record, visible=await access.visible(endpoint.room_id, record.timestamp)))
            return records, await anext(events, None) is None
    except (*LINK_READ_ERRORS, TimeoutError):
        return records, False


def marker_pairs(records: Iterable[LinkRecord]) -> Iterable[tuple[str, Endpoint, Endpoint]]:
    """Yield visible, distinct pairs with no known cancellation at either end."""
    halves: dict[tuple[str, str], dict[Endpoint, bool]] = defaultdict(dict)
    canceled: dict[str, set[Endpoint]] = defaultdict(set)
    for record in records:
        if record.marker.op == "link":
            endpoints = halves[record.sender, record.marker.id]
            endpoints[record.endpoint] = record.visible or endpoints.get(record.endpoint, False)
        elif record.marker.op == "unlink":
            canceled[record.marker.id].add(record.endpoint)
    for (_, opaque), endpoints in halves.items():
        if len(endpoints) == 2 and all(endpoints.values()) and not endpoints.keys() & canceled[opaque]:
            a, b = sorted(endpoints)
            yield opaque, a, b


def active_link_ids(records: Iterable[LinkRecord], first: Endpoint, second: Endpoint) -> list[str]:
    """Return every active ID for the exact pair, irrespective of direction."""
    return sorted({opaque for opaque, a, b in marker_pairs(records) if {a, b} == {first, second}})


async def room_markers(access: LinkAccess, room_id: str) -> set[LinkRecord]:
    """Read candidate halves; callers must verify relations and visibility before using them."""
    return {
        record for source in await access.recent_markers(room_id) if (record := _marker(room_id, source)) is not None
    }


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
    (local, local_ok), (counterpart, counterpart_ok) = await asyncio.gather(
        read_local_markers(access, focus),
        read_local_markers(access, other),
    )
    if not local_ok or not counterpart_ok:
        msg = "Could not verify both endpoints' link records."
        raise ThreadLinkError(msg)
    existing = active_link_ids(local | counterpart, focus, other)
    if action == "link":
        if existing:
            return False
        link_id = new_link_id()
        for endpoint in (focus, other):
            if not await _write_marker(access, endpoint, action, link_id, restrictions):
                msg = "Could not confirm both halves of the link."
                raise ThreadLinkError(msg)
        return True

    # Suppress at the focus. Mirror only when the other audience can read its prior marker.
    mirror = {
        record.marker.id
        for record in counterpart
        if can_write_other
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
