"""Bounded, per-call projection of Matrix thread evidence; no second store."""

from __future__ import annotations

import asyncio
from collections import defaultdict
from contextlib import aclosing, suppress
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

import nio
from nio.api import RelationshipType

from mindroom.custom_tools.thread_link_access import LINK_READ_ERRORS, LinkAccess, link_event_source
from mindroom.matrix.client_room_admin import resolve_room_reference
from mindroom.matrix.event_types import VISIBLE_MESSAGE_EVENT_TYPES
from mindroom.matrix.room_thread_pages import RoomThreadsPageError, raw_room_messages_page
from mindroom.matrix.thread_forks import thread_fork_reference
from mindroom.matrix.thread_links import (
    LINK_EVENT_TYPE,
    Endpoint,
    LinkMarker,
    LocalOrigin,
    linked_permalinks,
    parse_link_marker,
    parse_origin,
)
from mindroom.matrix_identifiers import is_concrete_matrix_user_id

if TYPE_CHECKING:
    from collections.abc import Iterable

    from mindroom.event_journal.models import VisibleMessage

__all__ = ["active_manual_ids", "collect_thread_links", "read_local_markers"]

# Work budgets, not promises about how many previous events a room has.
_ROOM_LIMIT = 8
_MESSAGE_LIMIT = 40
_RELATION_LIMIT = 100
_LINK_LIMIT = 40
_REASONS_PER_LINK = 16
_KIND_ORDER = ("manual", "started", "sent", "fork", "reference")
_READ_DEADLINE = 20.0


@dataclass(frozen=True, slots=True)
class _Record:
    endpoint: Endpoint
    sender: str
    marker: LinkMarker


@dataclass(frozen=True, slots=True)
class _Evidence:
    kind: Literal["manual", "started", "sent", "fork", "reference"]
    source_endpoint: Endpoint
    target_endpoint: Endpoint
    source_anchor: str
    target_anchor: str


def _marker(room_id: str, source: dict[str, Any] | None) -> _Record | None:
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
    return _Record(Endpoint(room_id, marker.root_id), sender, marker)


async def read_local_markers(access: LinkAccess, endpoint: Endpoint) -> tuple[set[_Record], bool]:
    """Read reference relations for a specific root, marking unverified/truncated snapshots."""
    room = await access.room(endpoint.room_id)
    if room is None:
        return set(), False
    records: set[_Record] = set()
    complete = True
    try:
        async with (
            asyncio.timeout(_READ_DEADLINE),
            aclosing(
                access.context.client.room_get_event_relations(
                    endpoint.room_id,
                    endpoint.thread_id,
                    rel_type=RelationshipType.reference,
                    limit=_RELATION_LIMIT,
                    event_type=None if room[0].encrypted else LINK_EVENT_TYPE,
                ),
            ) as events,
        ):
            count = 0
            async for event in events:
                count += 1
                if count > _RELATION_LIMIT:
                    return records, False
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
                if await access.visible(endpoint.room_id, source.get("origin_server_ts")):
                    records.add(record)
                else:
                    complete = False
    except (*LINK_READ_ERRORS, TimeoutError):
        return records, False
    return records, complete


def _manual_pairs(records: Iterable[_Record]) -> Iterable[tuple[str, Endpoint, Endpoint]]:
    halves: dict[tuple[str, str], set[Endpoint]] = defaultdict(set)
    canceled: dict[str, set[Endpoint]] = defaultdict(set)
    for record in records:
        if record.marker.op == "link":
            halves[(record.sender, record.marker.id)].add(record.endpoint)
        elif record.marker.op == "unlink":
            canceled[record.marker.id].add(record.endpoint)
    for (_, opaque), endpoints in halves.items():
        if len(endpoints) == 2 and not endpoints & canceled[opaque]:
            a, b = sorted(endpoints)
            yield opaque, a, b


def active_manual_ids(records: Iterable[_Record], first: Endpoint, second: Endpoint) -> list[str]:
    """Return every active manual ID for the exact pair, irrespective of direction."""
    return sorted({opaque for opaque, a, b in _manual_pairs(records) if {a, b} == {first, second}})


async def _room_markers(access: LinkAccess, room_id: str) -> set[_Record]:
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
    for event in page.chunk[:_RELATION_LIMIT]:
        if not isinstance(event, nio.Event):
            continue
        source = link_event_source(access.context.client, room_id, event)
        if (
            source is not None
            and (record := _marker(room_id, source)) is not None
            and await access.visible(room_id, source.get("origin_server_ts"))
        ):
            records.add(record)
    return records


def _concerns(focus: Endpoint, other: Endpoint | None, a: Endpoint, b: Endpoint) -> bool:
    return a != b and focus in (a, b) and (other is None or other in (a, b))


async def _automatic_edges(
    access: LinkAccess,
    focus: Endpoint,
    other: Endpoint | None,
    room_id: str,
    message: VisibleMessage,
    opaque: dict[tuple[str, str], set[tuple[Endpoint, str]]],
) -> set[_Evidence]:
    event_id = message.logical_event_id
    edited = message.revision_event_id != event_id
    if message.event_type not in VISIBLE_MESSAGE_EVENT_TYPES:
        return set()
    original = await access.event(room_id, event_id) if edited else None
    original_content = (original or {}).get("content", {}) if edited else message.content
    origin = parse_origin(original_content)
    fork = thread_fork_reference(original_content) if message.thread_id is None else None
    urls = linked_permalinks(message.content)
    if not (origin or fork or urls) or not await access.visible(room_id, message.created_ts):
        return set()
    selection = await access.endpoint(room_id, event_id)
    if selection is None or selection[1] != event_id:
        return set()
    endpoint = selection[0]
    is_reply = endpoint.thread_id != event_id
    edges = set()
    if (
        urls
        and await access.visible(room_id, message.revision_ts)
        and (not edited or await access.event(room_id, message.revision_event_id))
    ):
        edges.update(await _reference_edges(access, focus, other, endpoint, event_id, urls))
    if isinstance(origin, str):
        opaque[(message.sender, origin)].add((endpoint, event_id))
    elif isinstance(origin, LocalOrigin):
        src = Endpoint(room_id, origin.thread_id)
        if _concerns(focus, other, src, endpoint) and await _has_anchor(access, src, origin.event_id):
            edges.add(_Evidence("sent" if is_reply else "started", src, endpoint, origin.event_id, event_id))
    if fork is not None and not is_reply:
        src = Endpoint(fork.resolved_room_id(room_id), fork.thread_id)
        if _concerns(focus, other, src, endpoint) and await _has_anchor(access, src, fork.event_id):
            edges.add(_Evidence("fork", src, endpoint, fork.event_id, event_id))
    return edges


async def _has_anchor(access: LinkAccess, endpoint: Endpoint, event_id: str) -> bool:
    return bool(await access.anchor(endpoint, endpoint.thread_id) and await access.anchor(endpoint, event_id))


async def _reference_edges(
    access: LinkAccess,
    focus: Endpoint,
    other: Endpoint | None,
    source: Endpoint,
    event_id: str,
    urls: tuple[tuple[str, str, str | None], ...],
) -> set[_Evidence]:
    edges = set()
    for room_selector, anchor, hint in urls:
        room_ref = room_selector
        if room_ref.startswith("#"):
            with suppress(*LINK_READ_ERRORS):
                resolved = await resolve_room_reference(access.context.client, room_ref, access.context.runtime_paths)
                if isinstance(resolved, str):
                    room_ref = resolved
        if source != focus and room_ref != focus.room_id:
            continue
        target = await access.endpoint(room_ref, anchor)
        if (
            target is not None
            and (hint is None or hint == target[0].thread_id)
            and _concerns(focus, other, source, target[0])
        ):
            edges.add(_Evidence("reference", source, target[0], event_id, target[1]))
    return edges


async def _remote_edges(
    access: LinkAccess,
    focus: Endpoint,
    other: Endpoint | None,
    records: set[_Record],
    opaque: dict[tuple[str, str], set[tuple[Endpoint, str]]],
) -> set[_Evidence]:
    markers: dict[tuple[str, str], set[_Record]] = defaultdict(set)
    for record in records:
        if record.marker.op == "origin":
            markers[(record.sender, record.marker.id)].add(record)
    edges = set()
    for key, destinations in opaque.items():
        sources = markers.get(key, set())
        if len(sources) != 1 or len(destinations) != 1:
            continue
        (source,) = sources
        ((dest, dest_anchor),) = destinations
        if (
            (anchor := source.marker.anchor_id) is not None
            and source.endpoint.room_id != dest.room_id
            and _concerns(focus, other, source.endpoint, dest)
            and await _has_anchor(access, source.endpoint, anchor)
        ):
            kind = "started" if dest_anchor == dest.thread_id else "sent"
            edges.add(_Evidence(kind, source.endpoint, dest, anchor, dest_anchor))
    return edges


def _group(focus: Endpoint, evidence: set[_Evidence]) -> list[dict[str, Any]]:
    groups: dict[Endpoint, list[dict[str, str]]] = defaultdict(list)

    def order(edge: _Evidence) -> tuple[int, Endpoint, Endpoint, str, str]:
        return (
            _KIND_ORDER.index(edge.kind),
            edge.source_endpoint,
            edge.target_endpoint,
            edge.source_anchor,
            edge.target_anchor,
        )

    for edge in sorted(evidence, key=order):
        outgoing = edge.source_endpoint == focus
        groups[edge.target_endpoint if outgoing else edge.source_endpoint].append(
            {
                "kind": edge.kind,
                "direction": "both" if edge.kind == "manual" else "out" if outgoing else "in",
                "here_event_id": edge.source_anchor if outgoing else edge.target_anchor,
                "there_event_id": edge.target_anchor if outgoing else edge.source_anchor,
            },
        )
    return [
        {"room_id": ep.room_id, "thread_id": ep.thread_id, "evidence": why[:_REASONS_PER_LINK]}
        for ep, why in sorted(groups.items())[:_LINK_LIMIT]
    ]


async def collect_thread_links(access: LinkAccess, focus: Endpoint, other: Endpoint | None) -> list[dict[str, Any]]:
    """Project evidence around the requested endpoint from recent, authorized reads only."""
    ctx = access.context
    endpoints = (focus,) if other is None else (focus, other)
    rooms = tuple(dict.fromkeys((*[ep.room_id for ep in endpoints], *sorted(ctx.client.rooms))))[:_ROOM_LIMIT]
    records: set[_Record] = set()
    evidence: set[_Evidence] = set()
    opaque: dict[tuple[str, str], set[tuple[Endpoint, str]]] = defaultdict(set)
    with suppress(TimeoutError):
        async with asyncio.timeout(_READ_DEADLINE):
            snapshots = {ep: await read_local_markers(access, ep) for ep in endpoints}
            for local, _ in snapshots.values():
                records.update(local)
            for room_id in rooms:
                if await access.room(room_id) is None:
                    continue
                records.update(await _room_markers(access, room_id))
                recent = (
                    await ctx.conversation_reader.recent_room_messages(room_id=room_id, limit=_MESSAGE_LIMIT)
                ).messages
                messages = {m.logical_event_id: m for m in recent}
                for ep in endpoints:
                    if ep.room_id == room_id:
                        page = await ctx.conversation_reader.read(
                            room_id=room_id,
                            thread_id=ep.thread_id,
                            limit=_MESSAGE_LIMIT,
                        )
                        messages.update((m.logical_event_id, m) for m in page.messages)
                for message in messages.values():
                    evidence.update(await _automatic_edges(access, focus, other, room_id, message, opaque))
            evidence.update(await _remote_edges(access, focus, other, records, opaque))
            evidence.update(await _manual_edges(access, focus, other, records, snapshots))
    return _group(focus, evidence)


async def _manual_edges(
    access: LinkAccess,
    focus: Endpoint,
    other: Endpoint | None,
    records: set[_Record],
    snapshots: dict[Endpoint, tuple[set[_Record], bool]],
) -> set[_Evidence]:
    # History pages discover peers, but may not contain the unlink (e.g. in busy encrypted rooms).
    # Recheck each discovered peer by local root, and keep only complete snapshots for the pair.
    candidates = {(a, b) for _, a, b in _manual_pairs(records) if _concerns(focus, other, a, b)}
    for endpoint in sorted({ep for pair in candidates for ep in pair} - snapshots.keys()):
        snapshots[endpoint] = await read_local_markers(access, endpoint)
    verified = {record for record in records if record.endpoint not in snapshots}
    for local, _ in snapshots.values():
        verified.update(local)
    return {
        _Evidence("manual", a, b, a.thread_id, b.thread_id)
        for _, a, b in _manual_pairs(verified)
        if (a, b) in candidates
        and snapshots[a][1]
        and snapshots[b][1]
        and await _has_anchor(access, a, a.thread_id)
        and await _has_anchor(access, b, b.thread_id)
    }
