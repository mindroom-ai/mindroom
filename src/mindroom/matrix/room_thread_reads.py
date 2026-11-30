"""List and paginate native and reply-less thread roots, and read recent thread replies."""

from __future__ import annotations

import base64
import contextlib
import json
from collections import deque
from dataclasses import asdict, dataclass, replace
from heapq import nlargest
from itertools import chain
from typing import Any, TypeGuard

import nio
from aiohttp import ClientError
from nio.api import RelationshipType
from nio.responses import RoomThreadsResponse

from mindroom.logging_config import get_logger
from mindroom.matrix.room_thread_pages import (
    RoomThreadsPageError,
    ThreadRootEvent,
    event_activity_ts,
    is_standalone_thread_root,
    message_tail_ts,
    raw_room_messages_page,
    read_room_thread_mode,
    room_thread_mode_from_state_events,
    room_threads_page,
    thread_root_ids_page,
)

logger = get_logger(__name__)

_MAX_ENUMERATED_THREAD_ROOTS = 2000
_MAX_THREAD_ENUMERATION_PAGES = 100
_MAX_STANDALONE_ROOT_SCAN_PAGES = 20
_MAX_THREADS_PAGES_PER_CALL = 5
_MAX_STANDALONE_SCAN_PAGES_PER_CALL = 5
_THREADS_CURSOR_PREFIX = "mr_threads_v1:"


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
        page, next_token = await thread_root_ids_page(client, room_id, limit=page_size, page_token=token)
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
        page = await raw_room_messages_page(client, room_id, start=token)
        for event in page.chunk:
            if (
                isinstance(event, nio.Event)
                and event.event_id not in native
                and event.event_id not in standalone
                and is_standalone_thread_root(client, room_id, event)
            ):
                if len(standalone) >= max_thread_roots:
                    return standalone, True
                standalone[event.event_id] = event.server_timestamp
        if not page.end:
            return standalone, False
        tail_ts = message_tail_ts(page.chunk)
        if (cutoff is not None and tail_ts is not None and tail_ts < cutoff) or (
            page.end in seen_tokens or len(standalone) >= max_thread_roots
        ):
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
    anchor: str | None = None  # Inclusive first unread ID on this page.
    anchor_ts: int | None = None
    limit: int | None = None  # Only /threads pages can be fetched with different limits.

    @classmethod
    def from_cursor(cls, value: object) -> _StreamPosition | None:
        if not isinstance(value, dict) or value.keys() != cls.__annotations__.keys():
            return None
        position = cls(**value)
        if (
            (position.token is None or isinstance(position.token, str))
            and isinstance(position.done, bool)
            and (position.limit is None or (type(position.limit) is int and position.limit > 0))
            and (
                (position.anchor is None and position.anchor_ts is None)
                or (
                    not position.done
                    and isinstance(position.anchor, str)
                    and position.anchor
                    and type(position.anchor_ts) is int
                )
            )
        ):
            return position
        return None


@dataclass(frozen=True, slots=True)
class _ThreadsCursor:
    threads: _StreamPosition
    messages: _StreamPosition

    def encode(self) -> str:
        payload = json.dumps(asdict(self), separators=(",", ":")).encode()
        return _THREADS_CURSOR_PREFIX + base64.urlsafe_b64encode(payload).decode().rstrip("=")

    @classmethod
    def decode(cls, token: str) -> _ThreadsCursor:
        try:
            payload = token.removeprefix(_THREADS_CURSOR_PREFIX)
            raw = base64.b64decode(payload + "=" * (-len(payload) % 4), altchars=b"-_", validate=True)
            value = json.loads(raw)
        except ValueError:
            value = None
        if isinstance(value, dict) and value.keys() == {"threads", "messages"}:
            threads = _StreamPosition.from_cursor(value["threads"])
            messages = _StreamPosition.from_cursor(value["messages"])
            if (
                threads is not None
                and (threads.anchor is None or threads.limit is not None)
                and messages is not None
                and (messages.anchor is None or messages.token is not None)
            ):
                return cls(threads, messages)
        raise RoomThreadsPageError(response="Invalid threads page_token.", errcode="M_INVALID_PARAM")


type _PageRoot = tuple[ThreadRootEvent, _StreamPosition]


def _is_thread_root_event(event: object) -> TypeGuard[ThreadRootEvent]:
    # Nio annotates RoomThreadsResponse as Event-only, but its parser can also return BadEvent or UnknownBadEvent.
    return isinstance(event, (nio.Event, nio.BadEvent)) and isinstance(event.event_id, str) and bool(event.event_id)


def _resume_root_page[E: ThreadRootEvent](
    chunk: list[E],
    position: _StreamPosition,
    *,
    by_activity: bool = False,
) -> tuple[list[E], bool]:
    """Start at the first unread root, falling back to its timestamp and ID if it has moved or disappeared."""
    if position.anchor is None or position.anchor_ts is None:
        return chunk, True
    for index, event in enumerate(chunk):
        if position.anchor in (event.event_id, event.source.get("event_id")):
            return chunk[index:], True
    return [
        event
        for event in chunk
        if (event_activity_ts(event) if by_activity else event.server_timestamp, event.event_id)
        <= (position.anchor_ts, position.anchor)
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
        page_limit = (
            max(start.limit, limit) if index == 0 and start.anchor is not None and start.limit is not None else limit
        )
        page = await room_threads_page(
            client,
            room_id,
            RoomThreadsResponse,
            limit=page_limit,
            page_token=position.token,
        )
        native = [event for event in page.thread_roots if _is_thread_root_event(event)]
        chunk, found = _resume_root_page(native, position, by_activity=True)
        origin = _StreamPosition(token=position.token, limit=page_limit)
        roots.extend((event, origin) for event in chunk)
        token = page.next_batch
        position = _StreamPosition(
            token,
            token is None or token in seen_tokens,
            position.anchor if not found else None,
            position.anchor_ts if not found else None,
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
    seen_ids = {event.event_id for event, _ in native}
    seen_tokens = {start.token}
    position = start
    for _ in range(_MAX_STANDALONE_SCAN_PAGES_PER_CALL):
        if position.done:
            break
        page = await raw_room_messages_page(client, room_id, start=position.token)
        candidates = sorted(
            (
                event
                for event in page.chunk
                if isinstance(event, nio.Event)
                and event.event_id not in seen_ids
                and is_standalone_thread_root(client, room_id, event)
            ),
            key=lambda event: (event.server_timestamp, event.event_id),
            reverse=True,
        )
        chunk, _found = _resume_root_page(candidates, position)
        origin = _StreamPosition(token=page.start if position.token is None else position.token)
        for event in chunk:
            if event.event_id not in seen_ids:
                roots.append((event, origin))
                seen_ids.add(event.event_id)
        token = page.end
        position = _StreamPosition(token, not token or token in seen_tokens)
        if (
            position.done
            or len(roots) >= limit
            or _reached_merge_floor(limit, native, roots, message_tail_ts(page.chunk))
        ):
            break
        seen_tokens.add(token)
    return roots, position


def _reached_merge_floor(
    limit: int,
    native: deque[_PageRoot],
    standalone: deque[_PageRoot],
    tail_ts: int | None,
) -> bool:
    """Only skip another history page when its events cannot beat the last slot in the merge."""
    if tail_ts is None or len(native) + len(standalone) < limit:
        return False
    top = nlargest(limit, (event_activity_ts(event) for event, _ in chain(native, standalone)))
    return tail_ts < top[-1]


def _next_root_position(remaining: deque[_PageRoot], scanned: _StreamPosition) -> _StreamPosition:
    if not remaining:
        return _StreamPosition(scanned.token, scanned.done)
    event, page = remaining[0]
    return replace(page, anchor=event.event_id, anchor_ts=event_activity_ts(event))


def _merge_root_pages(
    limit: int,
    threads: tuple[deque[_PageRoot], _StreamPosition],
    messages: tuple[deque[_PageRoot], _StreamPosition],
) -> tuple[list[ThreadRootEvent], str | None]:
    native, t_scanned = threads
    standalone, m_scanned = messages
    roots: dict[str, ThreadRootEvent] = {}
    while len(roots) < limit and (native or standalone):
        if native and (not standalone or event_activity_ts(native[0][0]) >= event_activity_ts(standalone[0][0])):
            event, _page = native.popleft()
        else:
            event, _page = standalone.popleft()
        roots.setdefault(event.event_id, event)

    t = _next_root_position(native, t_scanned)
    m = _next_root_position(standalone, m_scanned)
    if t.done and m.done:
        token = None
    elif m.done and t.anchor is None and t.token is not None:  # None could mean an unread /threads head.
        token = t.token
    else:
        token = _ThreadsCursor(t, m).encode()
    return list(roots.values()), token


async def get_room_threads_page(
    client: nio.AsyncClient,
    room_id: str,
    *,
    limit: int,
    page_token: str | None = None,
    include_standalone_roots: bool | None = None,
) -> tuple[list[ThreadRootEvent], str | None]:
    """Fetch one page of native roots and, outside room mode, reply-less top-level messages."""
    if page_token is not None and page_token.startswith(_THREADS_CURSOR_PREFIX):
        cursor = _ThreadsCursor.decode(page_token)
        t = cursor.threads
        m = cursor.messages if include_standalone_roots is not False else _StreamPosition(done=True)
    else:
        if (
            page_token is not None
            or include_standalone_roots is False
            or (include_standalone_roots is None and await read_room_thread_mode(client, room_id) == "room")
        ):
            response = await room_threads_page(
                client,
                room_id,
                RoomThreadsResponse,
                limit=limit,
                page_token=page_token,
            )
            return [event for event in response.thread_roots if _is_thread_root_event(event)], response.next_batch
        t = m = _StreamPosition()
    if limit <= 0:
        return [], None
    threads = await _scan_thread_pages(client, room_id, limit, t)
    messages = await _scan_standalone_pages(client, room_id, limit, m, threads[0])
    return _merge_root_pages(limit, threads, messages)


async def _fetch_room_state(client: nio.AsyncClient, room_id: str) -> nio.RoomGetStateResponse:
    """Read room state once for the listing and its workflow labels."""
    try:
        state = await client.room_get_state(room_id)
    except (ClientError, TimeoutError) as exc:
        raise RoomThreadsPageError(response=f"{type(exc).__name__}: {exc}") from exc
    if not isinstance(state, nio.RoomGetStateResponse):
        raise RoomThreadsPageError(
            response=f"Failed to fetch room state: {state}",
            errcode=getattr(state, "status_code", None),
            retry_after_ms=getattr(state, "retry_after_ms", None),
        )
    return state


async def get_room_threads_page_with_state(
    client: nio.AsyncClient,
    room_id: str,
    *,
    limit: int,
    page_token: str | None = None,
    workflow: str | None,
) -> tuple[list[ThreadRootEvent], str | None, nio.RoomGetStateResponse | None]:
    """Reuse workflow state for mode gating; unlabelled listings only read the mode when needed."""
    state = await _fetch_room_state(client, room_id) if workflow is not None else None
    options = (
        {}
        if state is None
        else {"include_standalone_roots": room_thread_mode_from_state_events(state.events) != "room"}
    )
    roots, next_token = await get_room_threads_page(client, room_id, limit=limit, page_token=page_token, **options)
    return roots, next_token, state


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
