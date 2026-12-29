"""Matrix page reads and wire-event classification for room thread listings."""

from __future__ import annotations

import asyncio
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, TypeGuard

import nio
from aiohttp import ClientError
from nio.responses import Response, RoomThreadsError, RoomThreadsResponse, verify
from nio.schemas import Schemas

from mindroom.matrix.client_visible_messages import (
    RawRoomEventResponse,
    decrypt_bundled_replacement,
    has_redaction_marker,
    is_visible_poll_start_event,
)
from mindroom.matrix.conversation_hydration import readable_event
from mindroom.matrix.event_info import EventInfo
from mindroom.matrix.event_types import POLL_START_EVENT_TYPES
from mindroom.matrix.state_failures import StateFailure, state_failure
from mindroom.matrix_content_keys import CALL_CONTENT_KEY, CONVERSATION_CONTENT_KEY, ROOM_THREAD_MODE_EVENT_TYPE
from mindroom.matrix_identifiers import is_concrete_matrix_user_id

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

    from nio.events import BadEventType

__all__ = [
    "MAX_FILTERED_THREADS_PAGES",
    "ROOM_HISTORY_MESSAGE_TYPES",
    "RoomThreadsPageError",
    "ThreadRootEvent",
    "bundled_thread_metadata",
    "event_activity_ts",
    "is_standalone_thread_root",
    "is_thread_root_event",
    "message_tail_ts",
    "raw_room_event",
    "raw_room_messages_page",
    "read_room_thread_mode",
    "refresh_buffered_standalone_roots",
    "room_thread_mode_from_state_events",
    "room_threads_page",
    "thread_root_ids_page",
]

MAX_FILTERED_THREADS_PAGES = 10
ROOM_HISTORY_MESSAGE_TYPES = ("m.room.message", "m.room.encrypted")

type ThreadRootEvent = nio.Event | nio.BadEvent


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


def _object(value: object) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _matrix_int(value: object) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def bundled_thread_metadata(source: Mapping[str, Any]) -> dict[str, Any]:
    """Return the event's bundled `m.thread` aggregation, empty for malformed metadata."""
    return _object(_object(_object(source.get("unsigned")).get("m.relations")).get("m.thread"))


def _has_bundled_thread_replies(source: Mapping[str, Any]) -> bool:
    """Report whether the server bundled replies to this root."""
    bundle = bundled_thread_metadata(source)
    return (_matrix_int(bundle.get("count")) or 0) > 0 or isinstance(bundle.get("latest_event"), dict)


def is_thread_root_event(event: object) -> TypeGuard[ThreadRootEvent]:
    """Accept identifiable native roots, including stripped bodies nio parses as BadEvent."""
    return isinstance(event, (nio.Event, nio.BadEvent)) and isinstance(event.event_id, str) and bool(event.event_id)


def _activity_ts(source: dict[str, Any], root_ts: object) -> int:
    latest_ts = _matrix_int(_object(bundled_thread_metadata(source).get("latest_event")).get("origin_server_ts"))
    return latest_ts if latest_ts is not None else _matrix_int(root_ts) or 0


def event_activity_ts(event: ThreadRootEvent) -> int:
    """Return bundled reply activity, falling back to the original event time."""
    return _activity_ts(event.source, event.server_timestamp)


def message_tail_ts(chunk: Sequence[nio.Event | BadEventType]) -> int | None:
    """Return the last valid origin timestamp in timeline order, even for a non-root event."""
    return next(
        (
            ts
            for event in reversed(chunk)
            if (ts := _matrix_int(_object(event.source).get("origin_server_ts"))) is not None
        ),
        None,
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


async def read_room_thread_mode(client: nio.AsyncClient, room_id: str) -> str | None:
    """Read just the room mode; only M_NOT_FOUND means it is absent."""
    if not client.access_token:
        raise RoomThreadsPageError(response="Matrix client access token is required for room thread pagination.")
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


async def raw_room_messages_page(
    client: nio.AsyncClient,
    room_id: str,
    *,
    start: str | None,
    event_types: Sequence[str] = (*ROOM_HISTORY_MESSAGE_TYPES, *POLL_START_EVENT_TYPES),
) -> _RawRoomMessagesResponse:
    """Fetch one backward, type-filtered history page without automatic Megolm decryption."""
    method, path = nio.Api.room_messages(
        client.access_token,
        room_id,
        start=start,
        limit=100,
        direction=nio.MessageDirection.back,
        message_filter={"types": list(event_types)},
    )
    return await _send_thread_page(client, _RawRoomMessagesResponse, method, path, room_id)


async def raw_room_event(client: nio.AsyncClient, room_id: str, event_id: str) -> nio.Event | BadEventType | None:
    """Fetch an event with current redactions, edits, and reply metadata; skip missing or ignored events."""
    method, path = nio.Api.room_get_event(client.access_token, room_id, event_id)
    try:
        response = await _send_thread_page(client, RawRoomEventResponse, method, path, room_id)
    except RoomThreadsPageError as exc:
        if exc.errcode in ("M_NOT_FOUND", "M_SENDER_IGNORED"):
            return None
        raise
    return response.event


async def refresh_buffered_standalone_roots(
    client: nio.AsyncClient,
    room_id: str,
    event_ids: Sequence[str],
) -> dict[str, ThreadRootEvent]:
    """Refresh selected carried-over standalone roots before exposing their bodies or metadata."""
    reads = asyncio.Semaphore(6)

    async def read(event_id: str) -> ThreadRootEvent | None:
        async with reads:
            event = await raw_room_event(client, room_id, event_id)
        if not is_thread_root_event(event) or event.event_id != event_id:
            return None
        if (
            not isinstance(event, nio.RedactedEvent)
            and not has_redaction_marker(event.source)
            and (_has_bundled_thread_replies(event.source) or is_standalone_thread_root(client, room_id, event))
        ):
            return event
        return None

    results = await asyncio.gather(
        *(read(event_id) for event_id in event_ids),
        return_exceptions=True,
    )
    refreshed: dict[str, ThreadRootEvent] = {}
    for event_id, outcome in zip(event_ids, results, strict=True):
        if isinstance(outcome, BaseException):
            raise outcome
        if outcome is not None:
            refreshed[event_id] = outcome
    return refreshed


def is_standalone_thread_root(client: nio.AsyncClient, room_id: str, event: nio.Event | BadEventType) -> bool:
    """Classify a wire event without replacing its original envelope."""
    if (
        not isinstance(event, nio.Event)
        or isinstance(event, nio.RedactedEvent)
        or not isinstance(event.event_id, str)
        or not event.event_id
        or not isinstance(event.sender, str)
        or (_matrix_int(event.server_timestamp) or 0) <= 0
        or not isinstance(source := event.source, dict)
        or not _object(source.get("content"))
        or has_redaction_marker(source)
        or not EventInfo.from_event(source).can_be_thread_root
        or _has_bundled_thread_replies(source)
    ):
        return False
    clear = readable_event(client, event)
    if (
        clear is None
        or isinstance(clear, nio.RedactedEvent)
        or not EventInfo.from_event(clear.source).can_be_thread_root
    ):
        return False
    if clear.source.get("type") != "m.room.message":
        return is_visible_poll_start_event(clear)
    edit, _unreadable = decrypt_bundled_replacement(
        client,
        source,
        sender=event.sender,
        event_type="m.room.message",
        event_id=event.event_id,
        room_id=room_id,
    )
    new_content = _object(_object(edit).get("content")).get("m.new_content")
    effective = new_content if isinstance(new_content, dict) else _object(clear.source.get("content"))
    if effective.get("msgtype") != "m.notice":
        return True
    user_id = getattr(client, "user_id", None)
    if (
        not isinstance(user_id, str)
        or not is_concrete_matrix_user_id(user_id)
        or event.sender.partition(":")[2] != user_id.partition(":")[2]
    ):
        return False
    call_id = _object(effective.get(CALL_CONTENT_KEY)).get("call_id")
    return effective.get(CONVERSATION_CONTENT_KEY) is True or (isinstance(call_id, str) and bool(call_id))


@dataclass
class _RoomThreadRootIds(Response):
    """One /threads page without parsing its roots into events."""

    entries: list[tuple[str, int, int | None]]
    next_batch: str | None

    @classmethod
    @verify(Schemas.room_get_chunked_messages, RoomThreadsError, pass_arguments=False)
    def from_dict(cls, parsed_dict: dict[str, Any], room_id: str) -> _RoomThreadRootIds | RoomThreadsError:
        """Return IDs and activity times, or nio's error for a page that fails its schema."""
        del room_id
        entries = [
            (
                root["event_id"],
                _activity_ts(root, root.get("origin_server_ts")),
                _matrix_int(root.get("origin_server_ts")),
            )
            for root in parsed_dict["chunk"]
        ]
        return cls(entries, parsed_dict.get("next_batch"))


async def thread_root_ids_page(
    client: nio.AsyncClient,
    room_id: str,
    *,
    limit: int,
    page_token: str | None = None,
) -> tuple[list[tuple[str, int, int | None]], str | None]:
    """Fetch root IDs, activity times, and origin timestamps without building events."""
    response = await room_threads_page(client, room_id, _RoomThreadRootIds, limit=limit, page_token=page_token)
    return response.entries, response.next_batch


async def room_threads_page[R: (RoomThreadsResponse, _RoomThreadRootIds)](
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
