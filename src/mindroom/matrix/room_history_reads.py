"""Delivery recovery scans and thread enumeration straight from the homeserver.

Everything here answers a question by paginating `/messages` or `/threads`
and reading what comes back, without consulting a local store: whether a
delivery already reached a room, and which threads a room has. What a thread
contains is not answered here; the conversation projection reads that.
"""

from __future__ import annotations

import base64
import contextlib
import json
from collections import Counter, deque
from collections.abc import Mapping
from dataclasses import asdict, dataclass, replace
from typing import TYPE_CHECKING, Any

import nio
from aiohttp import ClientError
from nio.api import RelationshipType
from nio.responses import Response, RoomThreadsError, RoomThreadsResponse, verify
from nio.schemas import Schemas

from mindroom.constants import (
    CALL_CONTENT_KEY,
    CONVERSATION_CONTENT_KEY,
    ROOM_THREAD_MODE_EVENT_TYPE,
    ROUTE_EVENT_TYPE,
    SILENT_SCHEDULE_EVENT_TYPE,
)
from mindroom.logging_config import get_logger
from mindroom.matrix.client_visible_messages import bundled_replacement_candidates
from mindroom.matrix.event_info import EventInfo
from mindroom.matrix.state_failures import StateFailure, state_failure
from mindroom.matrix_identifiers import is_concrete_matrix_user_id
from mindroom.tool_system.events import tool_markers_in_text

if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Iterable, Sequence

    from nio.events import BadEventType

logger = get_logger(__name__)

_ROOM_HISTORY_MESSAGE_TYPES = ("m.room.message", "m.room.encrypted")
_MAX_EXACT_DELIVERY_SCAN_PAGES = 10
_MAX_ENUMERATED_THREAD_ROOTS = 2000
_MAX_THREAD_ENUMERATION_PAGES = 100
_MAX_STANDALONE_ROOT_SCAN_PAGES = 20
_MAX_THREADS_PAGES_PER_CALL = 5
_MAX_STANDALONE_SCAN_PAGES_PER_CALL = 5
_THREADS_CURSOR_PREFIX = "mr_threads_v1:"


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


class RoomThreadsPageError(ValueError):
    """Raised when a Matrix read needed for a thread listing fails."""

    def __init__(
        self,
        *,
        response: str,
        errcode: str | None = None,
        retry_after_ms: int | None = None,
    ) -> None:
        super().__init__(response)
        self.response = response
        self.errcode = errcode
        self.retry_after_ms = retry_after_ms


def _room_threads_page_error_from_response(response: object) -> RoomThreadsPageError:
    """Preserve nio response details for /threads pagination failures."""
    if isinstance(response, nio.ErrorResponse):
        return RoomThreadsPageError(
            response=str(response),
            errcode=response.status_code,
            retry_after_ms=response.retry_after_ms,
        )
    return RoomThreadsPageError(response=str(response))


def _room_threads_page_error_from_exception(exc: BaseException) -> RoomThreadsPageError:
    """Normalize transport failures into the same structured /threads error."""
    detail = str(exc)
    response = f"{type(exc).__name__}: {detail}" if detail else type(exc).__name__
    return RoomThreadsPageError(response=response)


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


async def find_response_event_ids_via_room_messages(
    client: nio.AsyncClient,
    room_id: str,
    *,
    response_sender: str,
    source_event_ids: Collection[str],
    response_source_filter: Callable[[Mapping[str, Any]], bool] | None = None,
    response_content: Mapping[str, Any] | None = None,
    event_types: Collection[str] = _ROOM_HISTORY_MESSAGE_TYPES,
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
            (*_ROOM_HISTORY_MESSAGE_TYPES, ROUTE_EVENT_TYPE, SILENT_SCHEDULE_EVENT_TYPE),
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


def _object(value: object) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _matrix_int(value: object) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _bundled_thread(source: dict[str, Any]) -> dict[str, Any]:
    return _object(_object(_object(source.get("unsigned")).get("m.relations")).get("m.thread"))


def _activity_ts(source: dict[str, Any], root_ts: object) -> int:
    latest_ts = _matrix_int(_object(_bundled_thread(source).get("latest_event")).get("origin_server_ts"))
    return latest_ts if latest_ts is not None else _matrix_int(root_ts) or 0


def _event_activity_ts(event: nio.Event) -> int:
    return _activity_ts(event.source, event.server_timestamp)


def _oldest_message_ts(chunk: Iterable[nio.Event | BadEventType]) -> int | float:
    return min(
        (ts for event in chunk if (ts := _matrix_int(_object(event.source).get("origin_server_ts"))) is not None),
        default=float("inf"),
    )


def _room_mode(content: object) -> str | None:
    mode = _object(content).get("mode")
    return mode if isinstance(mode, str) else None


def room_thread_mode_from_state_events(events: Iterable[Mapping[str, Any]]) -> str | None:
    """Read the room's published thread mode from an already-fetched room state snapshot."""
    for event in events:
        if (
            isinstance(event, Mapping)
            and event.get("type") == ROOM_THREAD_MODE_EVENT_TYPE
            and event.get("state_key") == ""
        ):
            return _room_mode(event.get("content"))
    return None


async def _read_room_thread_mode(client: nio.AsyncClient, room_id: str) -> str | None:
    try:
        response = await client.room_get_state_event(room_id, ROOM_THREAD_MODE_EVENT_TYPE, state_key="")
    except (ClientError, TimeoutError) as exc:
        raise _room_threads_page_error_from_exception(exc) from exc
    if isinstance(response, nio.RoomGetStateEventResponse):
        return _room_mode(response.content)
    if isinstance(response, nio.RoomGetStateEventError) and state_failure(response) is StateFailure.MISSING:
        return None
    raise _room_threads_page_error_from_response(response)


@dataclass
class _RawRoomMessagesResponse(Response):
    """A /messages page kept out of nio's automatic decryption response handler."""

    chunk: list[nio.Event | BadEventType]
    start: str
    end: str | None

    @classmethod
    @verify(Schemas.room_messages, nio.RoomMessagesError)
    def from_dict(cls, parsed_dict: dict[str, Any], room_id: str) -> _RawRoomMessagesResponse | nio.RoomMessagesError:
        """Parse without replacing wire Megolm events or losing their unsigned relation bundles."""
        chunk = nio.SyncResponse._get_room_events(parsed_dict["chunk"])
        for event in chunk:
            if isinstance(event, nio.MegolmEvent):
                event.room_id = room_id  # The room ID may be absent from a room-scoped wire event.
        return cls(chunk, parsed_dict["start"], parsed_dict.get("end"))


async def _raw_room_messages_page(
    client: nio.AsyncClient,
    room_id: str,
    *,
    start: str | None,
) -> _RawRoomMessagesResponse:
    method, path = nio.Api.room_messages(
        client.access_token,
        room_id,
        start=start,
        limit=100,
        direction=nio.MessageDirection.back,
        message_filter={"types": list(_ROOM_HISTORY_MESSAGE_TYPES)},
    )
    return await _send_thread_page(client, _RawRoomMessagesResponse, method, path, room_id)


def _clear_root_candidate(client: nio.AsyncClient, event: nio.Event | BadEventType) -> nio.Event | None:
    if isinstance(event, nio.MegolmEvent):
        if getattr(client, "olm", None) is None:
            return None
        with contextlib.suppress(nio.EncryptionError):
            decrypted = client.decrypt_event(event)
            if isinstance(decrypted, nio.Event) and not isinstance(decrypted, nio.RedactedEvent):
                return decrypted
        return None
    return event if isinstance(event, nio.Event) and not isinstance(event, nio.RedactedEvent) else None


def _notice_content(client: nio.AsyncClient, room_id: str, event: nio.Event, content: dict[str, Any]) -> dict[str, Any]:
    for raw_edit in bundled_replacement_candidates(event.source):
        edit = raw_edit
        if edit.get("sender") != event.sender or edit.get("room_id", room_id) != room_id:
            continue
        if edit.get("type") == "m.room.encrypted":
            candidate = _clear_root_candidate(client, nio.Event.parse_event({**edit, "room_id": room_id}))
            if candidate is None:
                break
            edit = candidate.source
        unsigned = _object(edit.get("unsigned"))
        if "redacted_because" in edit or "redacted_because" in unsigned:
            continue
        edit_content = _object(edit.get("content"))
        relation = edit_content.get("m.relates_to")
        if isinstance(relation, dict) and (relation.get("rel_type"), relation.get("event_id")) != (
            "m.replace",
            event.event_id,
        ):
            continue
        if isinstance(new_content := edit_content.get("m.new_content"), dict):
            return new_content
    return content


def _is_standalone_thread_root(client: nio.AsyncClient, room_id: str, event: nio.Event | BadEventType) -> bool:
    if (
        not isinstance(event, nio.Event)
        or isinstance(event, nio.RedactedEvent)
        or not isinstance(event.event_id, str)
        or not event.event_id
        or not isinstance(event.sender, str)
        or (_matrix_int(event.server_timestamp) or 0) <= 0
        or not isinstance(source := event.source, dict)
        or not _object(source.get("content"))
        or "redacted_because" in source
        or "redacted_because" in _object(source.get("unsigned"))
        or not EventInfo.from_event(source).can_be_thread_root
    ):
        return False
    bundle = _bundled_thread(source)
    if (_matrix_int(bundle.get("count")) or 0) > 0 or isinstance(bundle.get("latest_event"), dict):
        return False
    clear = _clear_root_candidate(client, event)
    if (
        clear is None
        or clear.source.get("type") != "m.room.message"
        or not EventInfo.from_event(clear.source).can_be_thread_root
    ):
        return False
    content = _object(clear.source.get("content"))
    if content.get("msgtype") != "m.notice":
        return True
    user_id = getattr(client, "user_id", None)
    if (
        not event.sender.startswith("@mindroom_")
        or not isinstance(user_id, str)
        or not is_concrete_matrix_user_id(user_id)
        or event.sender.partition(":")[2] != user_id.partition(":")[2]
    ):
        return False
    effective = _notice_content(client, room_id, event, content)
    call_id = _object(effective.get(CALL_CONTENT_KEY)).get("call_id")
    return effective.get(CONVERSATION_CONTENT_KEY) is True or (isinstance(call_id, str) and bool(call_id))


@dataclass
class _RoomThreadRootIds(Response):
    """One /threads page without parsing its roots into events."""

    entries: list[tuple[str, int]]
    next_batch: str | None

    @property
    def root_ids(self) -> list[str]:
        return [event_id for event_id, _ in self.entries]

    @classmethod
    @verify(Schemas.room_get_chunked_messages, RoomThreadsError, pass_arguments=False)
    def from_dict(cls, parsed_dict: dict[str, Any], room_id: str) -> _RoomThreadRootIds | RoomThreadsError:
        """Return IDs and activity times, or nio's error for a page that fails its schema."""
        del room_id
        entries = [
            (root["event_id"], _activity_ts(root, root.get("origin_server_ts"))) for root in parsed_dict["chunk"]
        ]
        return cls(entries, parsed_dict.get("next_batch"))


async def _thread_root_ids_page(
    client: nio.AsyncClient,
    room_id: str,
    *,
    limit: int,
    page_token: str | None = None,
) -> tuple[list[tuple[str, int]], str | None]:
    response = await _room_threads_page(client, room_id, _RoomThreadRootIds, limit=limit, page_token=page_token)
    return response.entries, response.next_batch


async def _room_threads_page[R: (RoomThreadsResponse, _RoomThreadRootIds)](
    client: nio.AsyncClient,
    room_id: str,
    response_class: type[R],
    *,
    limit: int,
    page_token: str | None,
) -> R:
    """Fetch a single /threads page for a room as ``response_class``."""
    if not client.access_token:
        raise RoomThreadsPageError(
            response="Matrix client access token is required for room thread pagination.",
        )

    method, path = nio.Api.room_get_threads(
        client.access_token,
        room_id,
        paginate_from=page_token,
        limit=limit,
    )
    return await _send_thread_page(client, response_class, method, path, room_id)


async def _send_thread_page[R: Response](
    client: nio.AsyncClient,
    response_class: type[R],
    method: str,
    path: str,
    room_id: str,
) -> R:
    try:
        response = await client._send(response_class, method, path, response_data=(room_id,))
    except (ClientError, TimeoutError) as exc:
        raise _room_threads_page_error_from_exception(exc) from exc
    if not isinstance(response, response_class):
        raise _room_threads_page_error_from_response(response)
    return response


async def _enumerate_native_roots(
    client: nio.AsyncClient,
    room_id: str,
    max_thread_roots: int,
    page_size: int,
) -> tuple[dict[str, int], bool]:
    roots: dict[str, int] = {}
    seen_tokens: set[str] = set()
    token = None
    for page_count in range(1, _MAX_THREAD_ENUMERATION_PAGES + 1):
        page, next_token = await _thread_root_ids_page(client, room_id, limit=page_size, page_token=token)
        before = len(roots)
        for root_id, ts in page:
            if not root_id or root_id in roots:
                continue
            if len(roots) >= max_thread_roots:
                return roots, True
            roots[root_id] = ts
        if next_token is None:
            return roots, False
        if not page or next_token in seen_tokens or page_count == _MAX_THREAD_ENUMERATION_PAGES:
            logger.warning(
                "Room thread enumeration stopped before exhaustion",
                room_id=room_id,
                page_count=page_count,
                thread_root_count=len(roots),
                reason="empty_page" if not page else "repeated_token" if next_token in seen_tokens else "page_cap",
            )
            break
        if len(roots) in (before, max_thread_roots):
            break
        seen_tokens.add(next_token)
        token = next_token
    return roots, True


async def _enumerate_standalone_roots(
    client: nio.AsyncClient,
    room_id: str,
    native: dict[str, int],
    max_thread_roots: int,
) -> tuple[dict[str, int], bool]:
    cutoff = native[next(reversed(native))] if len(native) >= max_thread_roots else None
    standalone: dict[str, int] = {}
    seen_tokens: set[str] = set()
    token = None
    for _ in range(_MAX_STANDALONE_ROOT_SCAN_PAGES):
        page = await _raw_room_messages_page(client, room_id, start=token)
        for event in page.chunk:
            if (
                isinstance(event, nio.Event)
                and event.event_id not in native
                and event.event_id not in standalone
                and _is_standalone_thread_root(client, room_id, event)
            ):
                if len(standalone) >= max_thread_roots:
                    return standalone, True
                standalone[event.event_id] = event.server_timestamp
        if not page.end or (cutoff is not None and _oldest_message_ts(page.chunk) < cutoff):
            return standalone, False
        if page.end in seen_tokens or len(standalone) >= max_thread_roots:
            break
        seen_tokens.add(page.end)
        token = page.end
    return standalone, True


async def enumerate_room_thread_root_ids(
    client: nio.AsyncClient,
    room_id: str,
    *,
    max_thread_roots: int = _MAX_ENUMERATED_THREAD_ROOTS,
    page_size: int = 100,
    include_standalone_roots: bool = False,
) -> tuple[list[str], bool]:
    """Enumerate native /threads IDs, optionally merging recent standalone roots by activity."""
    if max_thread_roots <= 0:
        return [], True
    native, truncated = await _enumerate_native_roots(client, room_id, max_thread_roots, page_size)
    if not include_standalone_roots:
        return list(native), truncated
    standalone, messages_truncated = await _enumerate_standalone_roots(client, room_id, native, max_thread_roots)
    merged = native | standalone
    ordered = sorted(merged, key=merged.__getitem__, reverse=True)
    return ordered[:max_thread_roots], truncated or messages_truncated or len(merged) > max_thread_roots


@dataclass(frozen=True, slots=True)
class _StreamPosition:
    token: str | None = None
    done: bool = False
    anchor: str | None = None
    anchor_ts: int | None = None
    limit: int | None = None  # Only /threads pages can be fetched with different limits.


@dataclass(frozen=True, slots=True)
class _ThreadsCursor:
    t: str | None
    td: bool
    ta: str | None
    ts: int | None
    tl: int | None
    m: str | None
    md: bool
    ma: str | None
    ms: int | None

    def encode(self) -> str:
        return _THREADS_CURSOR_PREFIX + base64.urlsafe_b64encode(
            json.dumps(asdict(self), separators=(",", ":")).encode(),
        ).decode().rstrip("=")

    @classmethod
    def decode(cls, token: str) -> _ThreadsCursor:
        try:
            payload = token.removeprefix(_THREADS_CURSOR_PREFIX)
            raw = base64.b64decode(payload + "=" * (-len(payload) % 4), altchars=b"-_", validate=True)
            if base64.urlsafe_b64encode(raw).decode().rstrip("=") == payload:
                values = json.loads(
                    raw.decode(),
                    object_pairs_hook=lambda pairs: data if len(data := dict(pairs)) == len(pairs) else None,
                )
                if isinstance(values, dict) and values.keys() == cls.__annotations__.keys():
                    cursor = cls(**values)
                    if cursor._valid():
                        return cursor
        except (ValueError, RecursionError):
            pass
        raise RoomThreadsPageError(response="Invalid threads page_token.", errcode="M_INVALID_PARAM")

    def _valid(self) -> bool:
        return (
            all(v is None or isinstance(v, str) for v in (self.t, self.ta, self.m, self.ma))
            and isinstance(self.td, bool)
            and isinstance(self.md, bool)
            and all(v is None or _matrix_int(v) is not None for v in (self.ts, self.tl, self.ms))
            and (self.tl is None or self.tl > 0)
            and (self.ta is None) == (self.ts is None)
            and (self.ma is None) == (self.ms is None)
            and (self.ta is None or (bool(self.ta) and not self.td and self.tl is not None))
            and (self.ma is None or (bool(self.ma) and not self.md and self.m is not None))
        )


type _PageRoot = tuple[nio.Event, _StreamPosition]


def _resume_root_page[E: nio.Event | BadEventType](
    chunk: list[E],
    position: _StreamPosition,
    *,
    by_activity: bool = False,
) -> tuple[list[E], bool]:
    """Resume by exact wire index, falling back to a timestamp and ID when the anchor moved."""
    if position.anchor is None or position.anchor_ts is None:
        return chunk, True
    for index, event in enumerate(chunk):
        if _object(event.source).get("event_id") == position.anchor:
            return chunk[index + 1 :], True
    return [
        event
        for event in chunk
        if isinstance(event, nio.Event)
        and (_event_activity_ts(event) if by_activity else event.server_timestamp, event.event_id)
        < (position.anchor_ts, position.anchor)
    ], False


async def _scan_thread_pages(
    client: nio.AsyncClient,
    room_id: str,
    limit: int,
    start: _StreamPosition,
) -> tuple[deque[_PageRoot], _StreamPosition]:
    roots: deque[_PageRoot] = deque()
    position = start
    seen_tokens = {start.token}
    for index in range(_MAX_THREADS_PAGES_PER_CALL):
        if position.done:
            break
        page_limit = start.limit if index == 0 and start.anchor is not None and start.limit is not None else limit
        page = await _room_threads_page(
            client,
            room_id,
            RoomThreadsResponse,
            limit=page_limit,
            page_token=position.token,
        )
        chunk, found = _resume_root_page(page.thread_roots, position, by_activity=True)
        origin = replace(position, limit=page_limit)
        roots.extend((event, origin) for event in chunk if isinstance(event, nio.Event))
        token = page.next_batch
        position = _StreamPosition(
            token,
            token is None or token in seen_tokens,
            position.anchor if not found else None,
            position.anchor_ts if not found else None,
            position.limit,
        )
        if not page.thread_roots or len(roots) >= limit:
            break
        seen_tokens.add(token)
    return roots, position


async def _scan_standalone_pages(
    client: nio.AsyncClient,
    room_id: str,
    limit: int,
    start: _StreamPosition,
    native: deque[_PageRoot],
) -> tuple[deque[_PageRoot], _StreamPosition]:
    roots: deque[_PageRoot] = deque()
    floor = _event_activity_ts(native[limit - 1][0]) if len(native) >= limit else None
    seen_ids = {event.event_id for event, _ in native}
    seen_tokens = {start.token}
    position = start
    for _ in range(_MAX_STANDALONE_SCAN_PAGES_PER_CALL):
        if position.done:
            break
        page = await _raw_room_messages_page(client, room_id, start=position.token)
        chunk, found = _resume_root_page(page.chunk, position)
        origin = replace(position, token=page.start if position.token is None else position.token)
        for event in chunk:
            if (
                isinstance(event, nio.Event)
                and event.event_id not in seen_ids
                and _is_standalone_thread_root(client, room_id, event)
            ):
                roots.append((event, origin))
                seen_ids.add(event.event_id)
        token = page.end
        position = _StreamPosition(
            token,
            not token or token in seen_tokens,
            position.anchor if not found else None,
            position.anchor_ts if not found else None,
        )
        if _oldest_message_ts(page.chunk) < floor if floor is not None else len(native) + len(roots) >= limit:
            break
        seen_tokens.add(token)
    return roots, position


def _next_root_position(
    remaining: deque[_PageRoot],
    scanned: _StreamPosition,
    last: _PageRoot | None,
) -> _StreamPosition:
    if not remaining:
        return _StreamPosition(scanned.token, scanned.done)
    _, page = remaining[0]
    if last is not None and last[1] is page:
        event = last[0]
        return replace(page, anchor=event.event_id, anchor_ts=_event_activity_ts(event))
    return page


def _merge_root_pages(
    limit: int,
    threads: tuple[deque[_PageRoot], _StreamPosition],
    messages: tuple[deque[_PageRoot], _StreamPosition],
) -> tuple[list[nio.Event], str | None]:
    native, t_scanned = threads
    standalone, m_scanned = messages
    last_t = last_m = None
    roots: dict[str, nio.Event] = {}
    while len(roots) < limit and (native or standalone):
        if native and (not standalone or _event_activity_ts(native[0][0]) >= _event_activity_ts(standalone[0][0])):
            last_t = native.popleft()
            event = last_t[0]
        else:
            last_m = standalone.popleft()
            event = last_m[0]
        roots.setdefault(event.event_id, event)

    t = _next_root_position(native, t_scanned, last_t)
    m = _next_root_position(standalone, m_scanned, last_m)
    if t.done and m.done:
        token = None
    elif m.done and t.anchor is None and t.token is not None:  # None could mean an unread /threads head.
        token = t.token
    else:
        token = _ThreadsCursor(
            t.token,
            t.done,
            t.anchor,
            t.anchor_ts,
            t.limit,
            m.token,
            m.done,
            m.anchor,
            m.anchor_ts,
        ).encode()
    return list(roots.values()), token


async def get_room_threads_page(
    client: nio.AsyncClient,
    room_id: str,
    *,
    limit: int,
    page_token: str | None = None,
    include_standalone_roots: bool | None = None,
) -> tuple[list[nio.Event], str | None]:
    """Fetch one page of native roots and, outside room mode, reply-less top-level messages."""
    if page_token is not None and page_token.startswith(_THREADS_CURSOR_PREFIX):
        cursor = _ThreadsCursor.decode(page_token)
        t = _StreamPosition(cursor.t, cursor.td, cursor.ta, cursor.ts, cursor.tl)
        m = _StreamPosition(cursor.m, cursor.md or include_standalone_roots is False, cursor.ma, cursor.ms)
    else:
        if (
            page_token is not None
            or include_standalone_roots is False
            or (include_standalone_roots is None and await _read_room_thread_mode(client, room_id) == "room")
        ):
            response = await _room_threads_page(
                client,
                room_id,
                RoomThreadsResponse,
                limit=limit,
                page_token=page_token,
            )
            return response.thread_roots, response.next_batch
        t = m = _StreamPosition()
    if limit <= 0:
        return [], None
    threads = await _scan_thread_pages(client, room_id, limit, t)
    messages = await _scan_standalone_pages(client, room_id, limit, m, threads[0])
    return _merge_root_pages(limit, threads, messages)


async def recent_thread_reply_sources(
    client: nio.AsyncClient,
    room_id: str,
    thread_id: str,
    *,
    limit: int = 5,
) -> list[dict[str, Any]] | None:
    """Return up to ``limit`` newest-first raw thread reply sources from one ``/relations`` page.

    Callers read only structured metadata keys (``io.mindroom.interactive``,
    ``io.mindroom.thread_summary``, ``m.new_content``), never agent tool-marker text.
    """
    if limit <= 0:
        return []
    sources: list[dict[str, Any]] = []
    try:
        # Bounds backwalk to one small relations page past trailing title notices/redactions.
        relations = client.room_get_event_relations(
            room_id,
            thread_id,
            RelationshipType.thread,
            direction=nio.MessageDirection.back,
            limit=limit,
        )
        async with contextlib.aclosing(relations):
            scanned = 0
            async for related in relations:
                scanned += 1
                if not isinstance(related, nio.RedactedEvent):
                    if not isinstance(related.source, dict):
                        break
                    sources.append(related.source)
                if scanned >= limit:
                    break
    except (nio.ProtocolError, ClientError, TimeoutError):
        logger.debug(
            "recent_thread_reply_sources_failed",
            room_id=room_id,
            thread_id=thread_id,
            exc_info=True,
        )
        return None
    return sources
