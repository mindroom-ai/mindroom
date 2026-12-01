"""List and paginate native and reply-less thread roots, and read recent thread replies."""

from __future__ import annotations

import contextlib
import secrets
from collections import OrderedDict
from dataclasses import dataclass, replace
from heapq import nlargest
from itertools import chain
from threading import Lock
from time import monotonic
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
from mindroom.matrix_identifiers import is_concrete_matrix_user_id

logger = get_logger(__name__)

_MAX_ENUMERATED_THREAD_ROOTS = 2000
_MAX_THREAD_ENUMERATION_PAGES = 100
_MAX_STANDALONE_ROOT_SCAN_PAGES = 20
_MAX_THREADS_PAGES_PER_CALL = 5
_MAX_STANDALONE_SCAN_PAGES_PER_CALL = 5
_THREADS_CURSOR_PREFIX = "mr_threads_v1:"
_MAX_THREAD_CURSORS = 256
_THREAD_CURSOR_TTL_SECONDS = 600.0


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
class _ThreadCursorState:
    room_id: str
    client_scope: str | int
    expires_at: float = 0.0
    native: tuple[ThreadRootEvent, ...] = ()
    standalone: tuple[nio.Event, ...] = ()
    emitted_ids: frozenset[str] = frozenset()
    threads_token: str | None = None
    threads_done: bool = False
    messages_token: str | None = None
    messages_done: bool = False
    messages_tail_ts: int | None = None


_THREAD_CURSORS: OrderedDict[str, _ThreadCursorState] = OrderedDict()
_THREAD_CURSOR_LOCK = Lock()


def _client_scope(client: nio.AsyncClient) -> str | int:
    user_id = getattr(client, "user_id", None)
    return user_id if isinstance(user_id, str) and is_concrete_matrix_user_id(user_id) else id(client)


def _prune_expired_cursors(now: float) -> None:
    # Called under the lock. FIFO insertion order is also expiration order.
    while _THREAD_CURSORS and next(iter(_THREAD_CURSORS.values())).expires_at <= now:
        _THREAD_CURSORS.popitem(last=False)


def _load_thread_cursor(token: str | None, room_id: str, client: nio.AsyncClient) -> _ThreadCursorState | None:
    if token is None or not token.startswith(_THREADS_CURSOR_PREFIX):
        return None
    with _THREAD_CURSOR_LOCK:
        now = monotonic()
        _prune_expired_cursors(now)
        state = _THREAD_CURSORS.get(token)
    if (
        state is None
        or state.expires_at <= now
        or state.room_id != room_id
        or state.client_scope != _client_scope(client)
    ):
        raise RoomThreadsPageError(
            response="Invalid or expired threads page_token; restart pagination from page 1.",
            errcode="M_INVALID_PARAM",
        )
    return state


def _store_thread_cursor(state: _ThreadCursorState) -> str:
    token = f"{_THREADS_CURSOR_PREFIX}{secrets.token_urlsafe(16)}"
    with _THREAD_CURSOR_LOCK:
        now = monotonic()
        _prune_expired_cursors(now)
        _THREAD_CURSORS[token] = replace(state, expires_at=now + _THREAD_CURSOR_TTL_SECONDS)
        while len(_THREAD_CURSORS) > _MAX_THREAD_CURSORS:
            _THREAD_CURSORS.popitem(last=False)
    return token


def _is_thread_root_event(event: object) -> TypeGuard[ThreadRootEvent]:
    # Nio's /threads parser can return BadEvent or UnknownBadEvent despite its Event-only annotation.
    return isinstance(event, (nio.Event, nio.BadEvent)) and isinstance(event.event_id, str) and bool(event.event_id)


async def _top_up_native(
    client: nio.AsyncClient,
    state: _ThreadCursorState,
    limit: int,
    native: dict[str, ThreadRootEvent],
    standalone: dict[str, nio.Event],
) -> tuple[str | None, bool]:
    token, done = state.threads_token, state.threads_done
    seen_tokens = {token}
    for _ in range(_MAX_THREADS_PAGES_PER_CALL):
        if done or len(native) >= limit:
            break
        page = await room_threads_page(client, state.room_id, RoomThreadsResponse, limit=limit, page_token=token)
        for event in page.thread_roots:
            if (
                _is_thread_root_event(event)
                and event.event_id not in state.emitted_ids
                and event.event_id not in native
            ):
                native[event.event_id] = event
                standalone.pop(event.event_id, None)
        token = page.next_batch if page.next_batch not in seen_tokens else None
        done = token is None
        if not page.thread_roots:
            break
        seen_tokens.add(token)
    return token, done


def _reached_merge_floor(
    limit: int,
    native: dict[str, ThreadRootEvent],
    standalone: dict[str, nio.Event],
    tail_ts: int | None,
) -> bool:
    if tail_ts is None or len(native) + len(standalone) < limit:
        return False
    top = nlargest(limit, (event_activity_ts(event) for event in chain(native.values(), standalone.values())))
    return tail_ts < top[-1]


async def _top_up_standalone(
    client: nio.AsyncClient,
    state: _ThreadCursorState,
    limit: int,
    native: dict[str, ThreadRootEvent],
    standalone: dict[str, nio.Event],
) -> tuple[str | None, bool, int | None]:
    token, done, tail_ts = state.messages_token, state.messages_done, state.messages_tail_ts
    seen_tokens = {token}
    for _ in range(_MAX_STANDALONE_SCAN_PAGES_PER_CALL):
        if done or _reached_merge_floor(limit, native, standalone, tail_ts):
            break
        page = await raw_room_messages_page(client, state.room_id, start=token)
        for event in page.chunk:
            if (
                isinstance(event, nio.Event)
                and event.event_id not in state.emitted_ids
                and event.event_id not in native
                and event.event_id not in standalone
                and is_standalone_thread_root(client, state.room_id, event)
            ):
                standalone[event.event_id] = event
        if (page_tail := message_tail_ts(page.chunk)) is not None:
            tail_ts = page_tail
        token = page.end if page.end and page.end not in seen_tokens else None
        done = token is None
        if not page.chunk:
            break
        seen_tokens.add(token)
    return token, done, tail_ts


async def _read_buffered_page(
    client: nio.AsyncClient,
    state: _ThreadCursorState,
    limit: int,
) -> tuple[list[ThreadRootEvent], str | None]:
    # Only mutate local buffers: a failed read or a retry leaves the input cursor unchanged.
    native = {event.event_id: event for event in state.native}
    standalone = {event.event_id: event for event in state.standalone}
    threads_token, threads_done = await _top_up_native(client, state, limit, native, standalone)
    messages_token, messages_done, tail_ts = await _top_up_standalone(client, state, limit, native, standalone)
    candidates = list(native.values()) + sorted(standalone.values(), key=lambda event: event.event_id, reverse=True)
    candidates.sort(key=lambda event: (event_activity_ts(event), event.event_id in native), reverse=True)
    emitted = candidates[:limit]
    emitted_now = {event.event_id for event in emitted}
    next_native = tuple(event for event in native.values() if event.event_id not in emitted_now)
    next_standalone = tuple(event for event in standalone.values() if event.event_id not in emitted_now)
    if not next_native and not next_standalone and messages_done:
        if threads_done:
            return emitted, None
        if threads_token is not None:
            return emitted, threads_token
    return emitted, _store_thread_cursor(
        replace(
            state,
            native=next_native,
            standalone=next_standalone,
            emitted_ids=state.emitted_ids | emitted_now,
            threads_token=threads_token,
            threads_done=threads_done,
            messages_token=messages_token,
            messages_done=messages_done,
            messages_tail_ts=tail_ts,
        ),
    )


async def get_room_threads_page(
    client: nio.AsyncClient,
    room_id: str,
    *,
    limit: int,
    page_token: str | None = None,
    include_standalone_roots: bool | None = None,
) -> tuple[list[ThreadRootEvent], str | None]:
    """List native and eligible reply-less roots without refetching buffered pages."""
    state = _load_thread_cursor(page_token, room_id, client)
    if limit <= 0:
        return [], None
    if state is not None:
        if include_standalone_roots is False:
            state = replace(state, standalone=(), messages_done=True, messages_token=None)
        return await _read_buffered_page(client, state, limit)
    if (
        page_token is not None
        or include_standalone_roots is False
        or (include_standalone_roots is None and await read_room_thread_mode(client, room_id) == "room")
    ):
        response = await room_threads_page(client, room_id, RoomThreadsResponse, limit=limit, page_token=page_token)
        return [event for event in response.thread_roots if _is_thread_root_event(event)], response.next_batch
    return await _read_buffered_page(client, _ThreadCursorState(room_id, _client_scope(client)), limit)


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
    if workflow is not None:
        _load_thread_cursor(page_token, room_id, client)  # Reject invalid cursors before reading workflow state.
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
