"""Scoped Matrix discovery and endpoint verification for local link markers."""

from __future__ import annotations

import asyncio
from collections import defaultdict
from contextlib import aclosing
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

from nio.api import RelationshipType

from mindroom.custom_tools.thread_link_access import LINK_READ_ERRORS, LinkAccess
from mindroom.matrix.client_delivery import send_message_result
from mindroom.matrix.history_visibility import is_valid_history_timestamp
from mindroom.matrix.provenance import TurnOutput
from mindroom.matrix.thread_links import LINK_EVENT_TYPE, Endpoint, is_event_id, link_content, parse_link_marker
from mindroom.matrix_content_keys import SUPPRESS_PUSH_KEY
from mindroom.matrix_identifiers import is_concrete_matrix_user_id

if TYPE_CHECKING:
    from collections.abc import Iterable

    import nio

    from mindroom.matrix.thread_links import LinkMarker
    from mindroom.turn_restrictions import TurnRestrictions

__all__ = ["LinkRecord", "active_manual_ids", "manual_pairs", "read_local_markers", "room_markers", "send_link_marker"]

_RELATION_PAGE_SIZE = 100
_RELATION_DEADLINE = 10.0


async def send_link_marker(
    client: nio.AsyncClient,
    room_id: str,
    marker: LinkMarker,
    restrictions: TurnRestrictions,
) -> bool:
    """Send a silent v1 marker; the caller owns its authorization and deadline."""
    delivered = await send_message_result(
        client,
        room_id,
        {**link_content(marker), SUPPRESS_PUSH_KEY: True},
        provenance=TurnOutput(restrictions),
        message_type=LINK_EVENT_TYPE,
    )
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
            async for event in events:
                source = access.event_source(endpoint.room_id, event)
                if (record := _marker(endpoint.room_id, source)) is None or record.endpoint != endpoint:
                    continue
                # An older, invisible marker must not invalidate unrelated fresh pairs. A
                # known invisible unlink can still suppress its own ID without exposing it.
                records.add(replace(record, visible=await access.visible(endpoint.room_id, record.timestamp)))
    except (*LINK_READ_ERRORS, TimeoutError):
        return records, False
    return records, True


def manual_pairs(records: Iterable[LinkRecord]) -> Iterable[tuple[str, Endpoint, Endpoint]]:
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


def active_manual_ids(records: Iterable[LinkRecord], first: Endpoint, second: Endpoint) -> list[str]:
    """Return every active manual ID for the exact pair, irrespective of direction."""
    return sorted({opaque for opaque, a, b in manual_pairs(records) if {a, b} == {first, second}})


async def room_markers(access: LinkAccess, room_id: str) -> set[LinkRecord]:
    """Find candidate pairs for shared output using one scoped history page."""
    records = set()
    for _, source in await access.recent_sources(room_id, event_types=(LINK_EVENT_TYPE,), limit=_RELATION_PAGE_SIZE):
        if (record := _marker(room_id, source)) is not None:
            records.add(replace(record, visible=await access.visible(room_id, record.timestamp)))
    return records
