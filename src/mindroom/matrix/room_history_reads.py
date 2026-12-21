"""Bounded room history scans that locate outgoing deliveries on the homeserver."""

from __future__ import annotations

import json
from collections import Counter
from typing import TYPE_CHECKING, Any

import nio

from mindroom.matrix.event_info import EventInfo
from mindroom.matrix.room_thread_pages import (
    ROOM_HISTORY_MESSAGE_TYPES,
)
from mindroom.matrix_content_keys import ROUTE_EVENT_TYPE, SILENT_SCHEDULE_EVENT_TYPE
from mindroom.tool_system.events import tool_markers_in_text

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Callable, Collection, Mapping, Sequence

_MAX_EXACT_DELIVERY_SCAN_PAGES = 10


class UnresolvedOpaqueRoomHistoryError(RuntimeError):
    """Raised when undecryptable events from a delivery's sender could hide the exact delivery a scan must prove."""


def _finish_exact_delivery_scan_at_bound(
    *,
    room_id: str,
    pages_fetched: int,
    delivery_found: bool,
) -> bool:
    """Finish with a bounded match, or raise when its absence remains unproven."""
    if pages_fetched < _MAX_EXACT_DELIVERY_SCAN_PAGES:
        return False
    if delivery_found:
        return True
    msg = (
        f"exact delivery room scan in {room_id} reached its "
        f"{_MAX_EXACT_DELIVERY_SCAN_PAGES}-page bound with history left, so the delivery's absence is unproven"
    )
    raise RuntimeError(msg)


async def _backward_page(
    client: nio.AsyncClient,
    room_id: str,
    start: str | None,
    event_types: Collection[str],
    scan_name: str,
) -> nio.RoomMessagesResponse:
    """Read one page of a room's history, newest first, or raise for a scan that could not read it."""
    response = await client.room_messages(
        room_id,
        start=start,
        limit=100,
        message_filter={"types": list(event_types)},
        direction=nio.MessageDirection.back,
    )
    if not isinstance(response, nio.RoomMessagesResponse):
        msg = f"{scan_name} room scan failed for {room_id}: {response}"
        raise RuntimeError(msg)  # noqa: TRY004
    return response


async def recent_sender_messages(
    client: nio.AsyncClient,
    room_id: str,
    *,
    sender: str,
    after_event_id: str | None,
) -> AsyncIterator[nio.Event]:
    """Read a bounded window of one sender's readable messages, stopping at a known root if supplied."""
    token = None
    seen_tokens: set[str] = set()
    for _ in range(_MAX_EXACT_DELIVERY_SCAN_PAGES):
        page = await _backward_page(client, room_id, token, ROOM_HISTORY_MESSAGE_TYPES, "sender history")
        for event in page.chunk:
            if not isinstance(event, (nio.Event, nio.BadEvent)):
                continue
            if event.event_id == after_event_id:
                return
            if not isinstance(event, nio.Event) or isinstance(event, nio.RedactedEvent) or event.sender != sender:
                continue
            source = event.source
            if source.get("room_id") in (None, room_id) and source.get("type") == "m.room.message":
                yield event
        if not page.end:
            return
        if page.end in seen_tokens:
            msg = f"sender history room scan repeated pagination token for {room_id}"
            raise RuntimeError(msg)
        token = page.end
        seen_tokens.add(token)


async def find_response_event_ids_via_room_messages(
    client: nio.AsyncClient,
    room_id: str,
    *,
    response_sender: str,
    source_event_ids: Collection[str],
    response_source_filter: Callable[[Mapping[str, Any]], bool] | None = None,
    response_content: Mapping[str, Any] | None = None,
    event_types: Collection[str] = ROOM_HISTORY_MESSAGE_TYPES,
) -> frozenset[str]:
    """Find responses by source relation or exact frozen content."""
    sources = set(source_event_ids)
    remaining_sources = set(sources)
    response_event_ids: set[str] = set()
    from_token: str | None = None
    seen_pagination_tokens: set[str] = set()
    pages_fetched = 0

    while remaining_sources or (not sources and response_content is not None and not response_event_ids):
        response = await _backward_page(client, room_id, from_token, event_types, "response recovery")
        pages_fetched += 1
        for event in response.chunk:
            if not isinstance(event, nio.Event):
                continue
            remaining_sources.discard(event.event_id)
            event_source = event.source if isinstance(event.source, dict) else {}
            _refuse_opaque_exact_delivery_candidate(
                room_id=room_id,
                event_source=event_source,
                response_sender=response_sender,
                exact_content_required=response_content is not None,
            )
            event_info = EventInfo.from_event(event_source)
            # This sender's reply reached Matrix without its tool markers, and its outbox row holds it with them.
            own = response_content is not None and event_source.get("sender") == response_sender
            content = event_source.get("content") if own else None
            exact_content = isinstance(content, dict) and tool_markers_in_text(content) == response_content
            replies_to_source = (
                not event_info.is_edit and not event_info.is_thread_fallback and event_info.reply_to_event_id in sources
            )
            if (
                event_source.get("sender") == response_sender
                and (exact_content if response_content is not None else replies_to_source)
                and (response_source_filter is None or response_source_filter(event_source))
            ):
                response_event_ids.add(event.event_id)
        # A standalone frozen delivery has no source event to bound the walk,
        # so its exact content ends the scan as soon as it is found.
        if (not sources and response_event_ids) or (sources and not remaining_sources):
            break
        if not response.end:
            break
        if response.end in seen_pagination_tokens:
            msg = f"response recovery room scan repeated pagination token for {room_id}"
            raise RuntimeError(msg)
        if response_content is not None and _finish_exact_delivery_scan_at_bound(
            room_id=room_id,
            pages_fetched=pages_fetched,
            delivery_found=bool(response_event_ids),
        ):
            break
        seen_pagination_tokens.add(response.end)
        from_token = response.end

    return frozenset(response_event_ids)


async def find_route_event_id_via_room_messages(
    client: nio.AsyncClient,
    room_id: str,
    *,
    source_event_ids: Collection[str],
) -> str | None:
    """Return the hidden route this client's account sent for exactly these messages, None when history holds none.

    The walk starts at the room's newest event and ends at the route, at the newest of the messages, which every route
    of them follows, or at the scan's page bound: a route older than that was lost long ago.
    Raises ``UnresolvedOpaqueRoomHistoryError`` when it finds no route and passed an event of the account, newer than
    those messages, that this device cannot read: it may be that route.
    """
    sources = sorted(source_event_ids)
    opaque = False
    from_token: str | None = None
    for _page in range(_MAX_EXACT_DELIVERY_SCAN_PAGES):
        response = await _backward_page(
            client,
            room_id,
            from_token,
            (*ROOM_HISTORY_MESSAGE_TYPES, ROUTE_EVENT_TYPE, SILENT_SCHEDULE_EVENT_TYPE),
            "route recovery",
        )
        for event in response.chunk:
            if not isinstance(event, nio.Event):
                continue
            event_source = event.source if isinstance(event.source, dict) else {}
            content = event_source.get("content")
            route = content.get(ROUTE_EVENT_TYPE) if isinstance(content, dict) else None
            routed = route.get("event_ids") if isinstance(route, dict) else None
            own_type = event_source.get("type") if event_source.get("sender") == client.user_id else None
            if own_type == ROUTE_EVENT_TYPE and isinstance(routed, list) and sorted(map(str, routed)) == sources:
                return event.event_id
            if event_source.get("event_id") in sources:
                break
            opaque = opaque or own_type == "m.room.encrypted"
        else:
            from_token = response.end
            if from_token:
                continue
        break
    if opaque:
        msg = f"route recovery room scan for {room_id} passed events of its sender that this device cannot read"
        raise UnresolvedOpaqueRoomHistoryError(msg)
    return None


def _refuse_opaque_exact_delivery_candidate(
    *,
    room_id: str,
    event_source: Mapping[str, Any],
    response_sender: str,
    exact_content_required: bool,
) -> None:
    """Fail closed when ciphertext may hide the exact delivery marker."""
    if not exact_content_required or event_source.get("sender") != response_sender:
        return
    if event_source.get("type") == "m.room.encrypted":
        msg = f"exact delivery room scan for {room_id} contains undecryptable events from its sender"
        raise UnresolvedOpaqueRoomHistoryError(msg)


async def find_outbox_delivery_event_id_via_room_messages(
    client: nio.AsyncClient,
    room_id: str,
    *,
    delivery_sender: str,
    source_event_ids: Collection[str],
    delivery_content: Mapping[str, Any],
    delivery_event_type: str,
) -> str | None:
    """Find the one event carrying a frozen outbox payload."""
    delivered = await find_response_event_ids_via_room_messages(
        client,
        room_id,
        response_sender=delivery_sender,
        source_event_ids=source_event_ids,
        response_source_filter=lambda source: source.get("type") == delivery_event_type,
        response_content=delivery_content,
        event_types=(delivery_event_type, "m.room.encrypted"),
    )
    if len(delivered) > 1:
        msg = f"Matrix delivery has {len(delivered)} exact copies in {room_id}"
        raise RuntimeError(msg)
    return next(iter(delivered), None)


def _canonical_content_key(content: Mapping[str, Any]) -> str:
    """Return the canonical form exact-content matching groups payloads by."""
    return json.dumps(dict(content), sort_keys=True, separators=(",", ":"))


def _matched_delivery_copy_key(
    event: object,
    *,
    room_id: str,
    delivery_sender: str,
    delivery_event_type: str,
    expected: Mapping[str, int],
) -> str | None:
    """Return the expected key one scanned event is an exact copy of, if any."""
    if not isinstance(event, nio.Event):
        return None
    event_source = event.source if isinstance(event.source, dict) else {}
    _refuse_opaque_exact_delivery_candidate(
        room_id=room_id,
        event_source=event_source,
        response_sender=delivery_sender,
        exact_content_required=True,
    )
    if event_source.get("sender") != delivery_sender or event_source.get("type") != delivery_event_type:
        return None
    content = event_source.get("content")
    if not isinstance(content, dict):
        return None
    key = _canonical_content_key(tool_markers_in_text(content))
    return key if key in expected else None


async def _count_delivery_copies_via_room_messages(
    client: nio.AsyncClient,
    room_id: str,
    *,
    delivery_sender: str,
    expected: Mapping[str, int],
    delivery_event_type: str,
) -> Counter[str]:
    """Count exact-content copies per canonical key, stopping when all are found."""
    found: Counter[str] = Counter()
    from_token: str | None = None
    seen_pagination_tokens: set[str] = set()
    pages_fetched = 0

    def all_found() -> bool:
        return all(found[key] >= count for key, count in expected.items())

    while not all_found():
        response = await _backward_page(
            client,
            room_id,
            from_token,
            (delivery_event_type, "m.room.encrypted"),
            "delivery copy count",
        )
        pages_fetched += 1
        for event in response.chunk:
            key = _matched_delivery_copy_key(
                event,
                room_id=room_id,
                delivery_sender=delivery_sender,
                delivery_event_type=delivery_event_type,
                expected=expected,
            )
            if key is not None:
                found[key] += 1
        if all_found() or not response.end:
            break
        if response.end in seen_pagination_tokens:
            msg = f"delivery copy count room scan repeated pagination token for {room_id}"
            raise RuntimeError(msg)
        # A copy is still missing, so the bound can only raise.
        _finish_exact_delivery_scan_at_bound(room_id=room_id, pages_fetched=pages_fetched, delivery_found=False)
        seen_pagination_tokens.add(response.end)
        from_token = response.end

    return found


async def missing_outbox_delivery_copy_indices_via_room_messages(
    client: nio.AsyncClient,
    room_id: str,
    *,
    delivery_sender: str,
    delivery_contents: Sequence[Mapping[str, Any]],
    delivery_event_type: str,
) -> list[int]:
    """Return which expected payloads the room does not hold enough copies of.

    One frozen payload can legitimately appear several times -- segmented
    responses repeat byte-identical continuation events -- so reconciliation
    needs multiplicities, not existence. Each room copy satisfies exactly one
    expected position, consumed in order; the result lists the indices left
    unsatisfied. The scan stops as soon as every position is accounted for,
    and fails closed at the page bound while an absence stays unproven.
    """
    keys = [_canonical_content_key(content) for content in delivery_contents]
    found = await _count_delivery_copies_via_room_messages(
        client,
        room_id,
        delivery_sender=delivery_sender,
        expected=Counter(keys),
        delivery_event_type=delivery_event_type,
    )
    missing: list[int] = []
    for index, key in enumerate(keys):
        if found[key] > 0:
            found[key] -= 1
        else:
            missing.append(index)
    return missing


__all__ = [
    "UnresolvedOpaqueRoomHistoryError",
    "find_outbox_delivery_event_id_via_room_messages",
    "find_response_event_ids_via_room_messages",
    "find_route_event_id_via_room_messages",
    "missing_outbox_delivery_copy_indices_via_room_messages",
    "recent_sender_messages",
]
