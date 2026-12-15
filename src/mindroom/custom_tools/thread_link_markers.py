"""Scoped Matrix discovery and endpoint verification for local link markers."""

from __future__ import annotations

import asyncio
from collections import defaultdict
from contextlib import aclosing
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

import nio
from nio.api import RelationshipType

from mindroom.custom_tools.thread_link_access import LINK_READ_ERRORS, LinkAccess, link_event_source
from mindroom.matrix.room_thread_pages import RoomThreadsPageError, raw_room_messages_page
from mindroom.matrix.thread_links import LINK_EVENT_TYPE, Endpoint, LinkMarker, parse_link_marker
from mindroom.matrix_identifiers import is_concrete_matrix_user_id

if TYPE_CHECKING:
    from collections.abc import Iterable

__all__ = ["LinkRecord", "active_manual_ids", "manual_pairs", "read_local_markers", "room_markers"]

_RELATION_PAGE_SIZE = 100
_RELATION_DEADLINE = 10.0


@dataclass(frozen=True, slots=True)
class LinkRecord:
    """One parsed marker bound to its local endpoint and audience visibility."""

    endpoint: Endpoint
    sender: str
    marker: LinkMarker
    visible: bool = True


def _marker(room_id: str, source: dict[str, Any] | None) -> LinkRecord | None:
    if source is None or "state_key" in source or source.get("type") != LINK_EVENT_TYPE:
        return None
    content = source.get("content")
    if (
        not isinstance(content, dict)
        or (marker := parse_link_marker(content)) is None
        or not isinstance(sender := source.get("sender"), str)
        or not is_concrete_matrix_user_id(sender)
    ):
        return None
    return LinkRecord(Endpoint(room_id, marker.root_id), sender, marker)


async def read_local_markers(access: LinkAccess, endpoint: Endpoint) -> tuple[set[LinkRecord], bool]:
    """Read reference relations for a specific root, marking unverified/truncated snapshots."""
    room = await access.room(endpoint.room_id)
    if room is None:
        return set(), False
    records: set[LinkRecord] = set()
    complete = True
    try:
        async with (
            asyncio.timeout(_RELATION_DEADLINE),
            aclosing(
                access.context.client.room_get_event_relations(
                    endpoint.room_id,
                    endpoint.thread_id,
                    rel_type=RelationshipType.reference,
                    limit=_RELATION_PAGE_SIZE,
                    event_type=None if room[0].encrypted else LINK_EVENT_TYPE,
                ),
            ) as events,
        ):
            async for event in events:
                source = link_event_source(access.context.client, endpoint.room_id, event)
                if source is None and isinstance(event, nio.MegolmEvent):
                    complete = False
                    continue
                if (
                    source is None
                    or (record := _marker(endpoint.room_id, source)) is None
                    or record.endpoint != endpoint
                ):
                    continue
                # An older, invisible marker must not invalidate unrelated fresh pairs. A
                # known invisible unlink can still suppress its own ID without exposing it.
                records.add(
                    replace(record, visible=await access.visible(endpoint.room_id, source.get("origin_server_ts"))),
                )
    except (*LINK_READ_ERRORS, TimeoutError):
        return records, False
    return records, complete


def manual_pairs(records: Iterable[LinkRecord]) -> Iterable[tuple[str, Endpoint, Endpoint]]:
    """Yield visible, distinct pairs with no known cancellation at either end."""
    halves: dict[tuple[str, str], set[Endpoint]] = defaultdict(set)
    canceled: dict[str, set[Endpoint]] = defaultdict(set)
    visible: dict[tuple[str, str], set[Endpoint]] = defaultdict(set)
    for record in records:
        if record.marker.op == "link":
            key = (record.sender, record.marker.id)
            halves[key].add(record.endpoint)
            if record.visible:
                visible[key].add(record.endpoint)
        elif record.marker.op == "unlink":
            canceled[record.marker.id].add(record.endpoint)
    for key, endpoints in halves.items():
        _, opaque = key
        if len(endpoints) == 2 and endpoints == visible[key] and not endpoints & canceled[opaque]:
            a, b = sorted(endpoints)
            yield opaque, a, b


def active_manual_ids(records: Iterable[LinkRecord], first: Endpoint, second: Endpoint) -> list[str]:
    """Return every active manual ID for the exact pair, irrespective of direction."""
    return sorted({opaque for opaque, a, b in manual_pairs(records) if {a, b} == {first, second}})


async def room_markers(access: LinkAccess, room_id: str) -> set[LinkRecord]:
    """Find candidate pairs using one scoped history page, including encrypted markers."""
    room = await access.room(room_id)
    if room is None:
        return set()
    try:
        page = await raw_room_messages_page(
            access.context.client,
            room_id,
            start=None,
            event_types=(LINK_EVENT_TYPE, "m.room.encrypted") if room[0].encrypted else (LINK_EVENT_TYPE,),
        )
    except RoomThreadsPageError:
        return set()
    records = set()
    for event in page.chunk[:_RELATION_PAGE_SIZE]:
        if not isinstance(event, nio.Event):
            continue
        source = link_event_source(access.context.client, room_id, event)
        if source is not None and (record := _marker(room_id, source)) is not None:
            records.add(replace(record, visible=await access.visible(room_id, source.get("origin_server_ts"))))
    return records
