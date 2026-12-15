"""Bounded, per-call projection of Matrix thread evidence; no second store."""

from __future__ import annotations

import asyncio
from collections import defaultdict
from contextlib import suppress
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

import nio

from mindroom.custom_tools.thread_link_access import LINK_READ_ERRORS, LinkAccess
from mindroom.custom_tools.thread_link_markers import LinkRecord, manual_pairs, read_local_markers, room_markers
from mindroom.matrix.client_room_admin import resolve_room_reference
from mindroom.matrix.client_visible_messages import bundled_replacement_candidates, has_redaction_marker
from mindroom.matrix.event_info import EventInfo
from mindroom.matrix.event_types import VISIBLE_MESSAGE_EVENT_TYPES
from mindroom.matrix.history_visibility import is_valid_history_timestamp
from mindroom.matrix.room_thread_pages import RoomThreadsPageError, raw_room_messages_page
from mindroom.matrix.thread_forks import thread_fork_reference
from mindroom.matrix.thread_links import (
    Endpoint,
    LocalOrigin,
    is_event_id,
    linked_permalinks,
    parse_origin,
)

if TYPE_CHECKING:
    from mindroom.event_journal.models import VisibleMessage

__all__ = ["collect_thread_links"]

# Work budgets, not promises about how many previous events a room has.
_ROOM_LIMIT = 8
_MESSAGE_LIMIT = 40
_ROOM_READ_DEADLINE = 2.0
_LINK_LIMIT = 40
_REASONS_PER_LINK = 16
_KIND_ORDER = ("manual", "started", "sent", "fork", "reference")
_READ_DEADLINE = 20.0


@dataclass(frozen=True, slots=True)
class _Evidence:
    kind: Literal["manual", "started", "sent", "fork", "reference"]
    source_endpoint: Endpoint
    target_endpoint: Endpoint
    source_anchor: str
    target_anchor: str


def _concerns(focus: Endpoint, other: Endpoint | None, a: Endpoint, b: Endpoint) -> bool:
    return a != b and focus in (a, b) and (other is None or other in (a, b))


async def _automatic_edges(
    access: LinkAccess,
    focus: Endpoint,
    other: Endpoint | None,
    room_id: str,
    event_id: str,
    message: VisibleMessage | None,
    opaque: dict[tuple[str, str], set[tuple[Endpoint, str]]],
) -> set[_Evidence]:
    urls = linked_permalinks(message.content) if message is not None else ()
    edited = message is not None and message.revision_event_id != event_id
    if (
        message is not None
        and not edited
        and not (urls or parse_origin(message.content) or thread_fork_reference(message.content))
    ):
        return set()
    original = await access.event(room_id, event_id)
    if original is None:
        return set()
    origin = parse_origin(original["content"])
    fork = thread_fork_reference(original["content"])
    if (
        not (origin or fork or urls)
        or (selection := await access.endpoint(room_id, event_id)) is None
        or selection[1] != event_id
    ):
        return set()
    endpoint = selection[0]
    is_reply = endpoint.thread_id != event_id
    edges = set()
    if urls and message is not None and await _revision_visible(access, message, original):
        edges.update(await _reference_edges(access, focus, other, endpoint, event_id, urls))
    if isinstance(origin, str):
        opaque[(original["sender"], origin)].add((endpoint, event_id))
    elif isinstance(origin, LocalOrigin):
        src = Endpoint(room_id, origin.thread_id)
        if _concerns(focus, other, src, endpoint) and await _has_anchor(access, src, origin.event_id):
            edges.add(_Evidence("sent" if is_reply else "started", src, endpoint, origin.event_id, event_id))
    if fork is not None and not is_reply:
        src = Endpoint(fork.resolved_room_id(room_id), fork.thread_id)
        if _concerns(focus, other, src, endpoint) and await _has_anchor(access, src, fork.event_id):
            edges.add(_Evidence("fork", src, endpoint, fork.event_id, event_id))
    return edges


async def _revision_visible(access: LinkAccess, message: VisibleMessage, original: dict[str, Any]) -> bool:
    # The live event may already advertise an edit the journal has not seen. Do not use its text
    # or decrypt it here; suppress stale URLs until a current revision is in the projection.
    for candidate in bundled_replacement_candidates(original):
        if (
            candidate.get("sender") != original.get("sender")
            or candidate.get("room_id", message.room_id) != message.room_id
            or candidate.get("type") not in (None, original.get("type"), "m.room.encrypted")
            or has_redaction_marker(candidate)
            or not is_event_id(event_id := candidate.get("event_id"))
            or event_id == message.revision_event_id
            or not is_valid_history_timestamp(timestamp := candidate.get("origin_server_ts"))
        ):
            continue
        content = candidate.get("content")
        if (
            isinstance(content, dict)
            and "m.relates_to" in content
            and EventInfo.from_event(candidate).original_event_id != message.logical_event_id
        ):
            continue
        if message.revision_event_id == message.logical_event_id or (
            timestamp,
            event_id,
        ) > (message.revision_ts, message.revision_event_id):
            return False
    return await access.visible(message.room_id, message.revision_ts) and (
        message.revision_event_id == message.logical_event_id
        or await access.event(message.room_id, message.revision_event_id) is not None
    )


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
    records: set[LinkRecord],
    opaque: dict[tuple[str, str], set[tuple[Endpoint, str]]],
) -> set[_Evidence]:
    markers: dict[tuple[str, str], set[LinkRecord]] = defaultdict(set)
    for record in records:
        if record.marker.op == "origin" and record.visible:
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


def _group(
    focus: Endpoint,
    evidence: set[_Evidence],
    hint: Endpoint | None,
    result_page: int,
) -> tuple[list[dict[str, Any]], int | None]:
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
    start = result_page * _LINK_LIMIT
    end = start + _LINK_LIMIT
    page = [
        {"room_id": ep.room_id, "thread_id": ep.thread_id, "evidence": groups[ep][:_REASONS_PER_LINK]}
        for ep in sorted(groups, key=lambda ep: (ep != hint, ep))[start:end]
    ]
    return page, result_page + 1 if len(groups) > end else None


async def _recent_originals(access: LinkAccess, room_id: str) -> set[str]:
    """Discover newly acknowledged messages without waiting for a sync echo."""
    try:
        page = await raw_room_messages_page(
            access.context.client,
            room_id,
            start=None,
            event_types=sorted(VISIBLE_MESSAGE_EVENT_TYPES),
        )
    except RoomThreadsPageError:
        return set()
    ids = set()
    for event in page.chunk[:_MESSAGE_LIMIT]:
        if not isinstance(event, nio.Event):
            continue
        source = access.event_source(room_id, event)
        content = source.get("content") if source is not None else None
        if isinstance(content, dict) and (parse_origin(content) or thread_fork_reference(content)):
            ids.add(event.event_id)
    return ids


async def _projected_candidates(
    access: LinkAccess,
    room_id: str,
    roots: tuple[str, ...],
) -> dict[str, VisibleMessage | None]:
    reader = access.context.conversation_reader

    recent = await reader.recent_room_messages(room_id=room_id, limit=_MESSAGE_LIMIT)
    threads = [await reader.read(room_id=room_id, thread_id=root, limit=_MESSAGE_LIMIT) for root in roots]
    pages = (recent, *threads)
    # The original's immutable metadata is still usable, but repair can decrypt history.
    return {
        **{message.logical_event_id: message for page in pages for message in page.messages},
        **dict.fromkeys(debt.logical_event_id for page in pages for debt in page.refresh_pending),
    }


async def collect_thread_links(
    access: LinkAccess,
    focus: Endpoint,
    other_selection: tuple[Endpoint, str] | None,
    *,
    room_page: int,
    result_page: int,
) -> tuple[list[dict[str, Any]], int | None, int | None]:
    """Project one room batch of recent evidence, or target a specific counterpart."""
    ctx = access.context
    other = other_selection[0] if other_selection is not None else None
    hint = ctx.recent_thread_counterpart(focus) if room_page == 0 and other is None else None
    selected = other or hint
    endpoints = (focus,) if selected is None else (focus, selected)
    always = tuple(dict.fromkeys(ep.room_id for ep in endpoints))
    offset = room_page * _ROOM_LIMIT
    candidates = [] if other is not None else sorted(ctx.client.rooms.keys() - {focus.room_id})
    rooms = tuple(dict.fromkeys((*always, *candidates[offset : offset + _ROOM_LIMIT])))
    next_page = room_page + 1 if len(candidates) > offset + _ROOM_LIMIT else None
    records: set[LinkRecord] = set()
    evidence: set[_Evidence] = set()
    opaque: dict[tuple[str, str], set[tuple[Endpoint, str]]] = defaultdict(set)
    with suppress(TimeoutError):
        async with asyncio.timeout(_READ_DEADLINE):
            # A targeted read should work even when no page contains the new original yet.
            selected_anchors = {(ep.room_id, ep.thread_id) for ep in endpoints}
            if other_selection is not None:
                selected_anchors.add((other_selection[0].room_id, other_selection[1]))
            for room_id, event_id in sorted(selected_anchors):
                evidence.update(await _automatic_edges(access, focus, other, room_id, event_id, None, opaque))
            snapshots = dict(
                zip(
                    endpoints,
                    await asyncio.gather(*(read_local_markers(access, ep) for ep in endpoints)),
                    strict=True,
                ),
            )
            for local, _ in snapshots.values():
                records.update(local)

            async def scan_room(room_id: str) -> None:
                with suppress(*LINK_READ_ERRORS, TimeoutError):
                    async with asyncio.timeout(_ROOM_READ_DEADLINE):
                        if await access.room(room_id) is None:
                            return
                        # See acknowledged sends before serial history validation spends the room budget.
                        for event_id in sorted(await _recent_originals(access, room_id)):
                            edges = await _automatic_edges(access, focus, other, room_id, event_id, None, opaque)
                            evidence.update(edges)
                        records.update(await room_markers(access, room_id))
                        roots = tuple(ep.thread_id for ep in endpoints if ep.room_id == room_id)
                        messages = await _projected_candidates(access, room_id, roots)
                        for event_id, message in messages.items():
                            evidence.update(
                                await _automatic_edges(access, focus, other, room_id, event_id, message, opaque),
                            )

            await asyncio.gather(*(scan_room(room_id) for room_id in rooms))
            evidence.update(await _remote_edges(access, focus, other, records, opaque))
            evidence.update(await _manual_edges(access, focus, other, records, snapshots))
    grouped, next_result = _group(focus, evidence, hint, result_page)
    return grouped, next_result, next_page


async def _manual_edges(
    access: LinkAccess,
    focus: Endpoint,
    other: Endpoint | None,
    records: set[LinkRecord],
    snapshots: dict[Endpoint, tuple[set[LinkRecord], bool]],
) -> set[_Evidence]:
    # History pages discover peers, but may not contain the unlink.
    # Recheck each discovered peer by local root, and keep only complete snapshots for the pair.
    candidates = {(a, b) for _, a, b in manual_pairs(records) if _concerns(focus, other, a, b)}
    for endpoint in sorted({ep for pair in candidates for ep in pair} - snapshots.keys()):
        snapshots[endpoint] = await read_local_markers(access, endpoint)
    verified = {record for record in records if record.endpoint not in snapshots}
    for local, _ in snapshots.values():
        verified.update(local)
    return {
        _Evidence("manual", a, b, a.thread_id, b.thread_id)
        for _, a, b in manual_pairs(verified)
        if (a, b) in candidates
        and snapshots[a][1]
        and snapshots[b][1]
        and await _has_anchor(access, a, a.thread_id)
        and await _has_anchor(access, b, b.thread_id)
    }
