"""List and paginate native and reply-less thread roots, and read recent thread replies."""

from __future__ import annotations

import contextlib
import secrets
from collections import OrderedDict
from dataclasses import dataclass, field, replace
from heapq import nlargest
from itertools import chain
from threading import Lock
from time import monotonic
from typing import TYPE_CHECKING, Any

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
    is_thread_root_event,
    message_tail_ts,
    raw_room_messages_page,
    read_room_thread_mode,
    refresh_buffered_standalone_roots,
    room_thread_mode_from_state_events,
    room_threads_page,
    thread_root_ids_page,
)
from mindroom.matrix_identifiers import is_concrete_matrix_user_id

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Collection, Sequence

__all__ = [
    "MAX_FILTERED_THREADS_PAGES",
    "FilteredThreadPage",
    "enumerate_room_thread_root_ids",
    "fetch_room_thread_state",
    "get_filtered_room_threads_page",
    "get_room_threads_page",
    "get_room_threads_page_with_state",
    "recent_thread_reply_sources",
]

logger = get_logger(__name__)

_MAX_ENUMERATED_THREAD_ROOTS = 2000
_MAX_THREAD_ENUMERATION_PAGES = 100
_MAX_STANDALONE_ROOT_SCAN_PAGES = 20
_MAX_THREADS_PAGES_PER_CALL = 5
MAX_FILTERED_THREADS_PAGES = 10
_MAX_STANDALONE_SCAN_PAGES_PER_CALL = 5
_THREADS_CURSOR_PREFIX = "mr_threads_v1:"
_MAX_THREAD_CURSORS = 256
_THREAD_CURSOR_TTL_SECONDS = 600.0


async def _enumerate_native_roots(
    client: nio.AsyncClient,
    room_id: str,
    max_thread_roots: int,
    page_size: int,
    allows_timestamp: Callable[[object], Awaitable[bool]] | None,
) -> tuple[dict[str, int], bool]:
    roots: dict[str, int] = {}
    seen_tokens: set[str] = set()
    seen_roots: set[str] = set()
    token = None
    for page_count in range(1, _MAX_THREAD_ENUMERATION_PAGES + 1):
        page, next_token = await thread_root_ids_page(client, room_id, limit=page_size, page_token=token)
        before = len(seen_roots)
        for root_id, ts, origin_ts in page:
            if not root_id or root_id in seen_roots:
                continue
            seen_roots.add(root_id)
            if allows_timestamp is not None and not await allows_timestamp(origin_ts):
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
        if len(seen_roots) == before or len(roots) >= max_thread_roots:
            break
        seen_tokens.add(next_token)
        token = next_token
    return roots, True


async def _enumerate_standalone_roots(
    client: nio.AsyncClient,
    room_id: str,
    native: dict[str, int],
    max_thread_roots: int,
    allows_timestamp: Callable[[object], Awaitable[bool]] | None,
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
                and (allows_timestamp is None or await allows_timestamp(event.server_timestamp))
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
    allows_timestamp: Callable[[object], Awaitable[bool]] | None = None,
) -> tuple[list[str], bool]:
    """Enumerate native /threads IDs, optionally merging recent standalone roots by activity."""
    if max_thread_roots <= 0:
        return [], True
    native, truncated = await _enumerate_native_roots(client, room_id, max_thread_roots, page_size, allows_timestamp)
    if not include_standalone_roots:
        return list(native), truncated
    standalone, messages_truncated = await _enumerate_standalone_roots(
        client,
        room_id,
        native,
        max_thread_roots,
        allows_timestamp,
    )
    merged = native | standalone
    ordered = sorted(merged, key=merged.__getitem__, reverse=True)
    return ordered[:max_thread_roots], truncated or messages_truncated or len(merged) > max_thread_roots


@dataclass(frozen=True, slots=True)
class _ThreadCursorState:
    room_id: str
    client_scope: str | int
    workflow: str | None = None
    expires_at: float = 0.0
    standalone: tuple[tuple[str, int], ...] = ()
    emitted_ids: frozenset[str] = frozenset()
    threads_token: str | None = None
    threads_limit: int | None = None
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


def _load_thread_cursor(
    token: str | None,
    room_id: str,
    client: nio.AsyncClient,
    workflow: str | None,
) -> _ThreadCursorState | None:
    if token is None or (workflow in (None, "all") and not token.startswith(_THREADS_CURSOR_PREFIX)):
        return None
    with _THREAD_CURSOR_LOCK:
        now = monotonic()
        _prune_expired_cursors(now)
        state = _THREAD_CURSORS.get(token)
    if (
        state is None
        or state.expires_at <= now
        or state.workflow != workflow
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


@dataclass(slots=True)
class _ForwardScan:
    """A page budget and token guard shared by every top-up of one endpoint during this call."""

    token: str | None
    done: bool
    remaining: int
    seen: set[str | None] = field(default_factory=set)

    def advance(self, next_token: str | None) -> None:
        self.remaining -= 1
        self.seen.add(self.token)
        self.done = next_token is None or next_token in self.seen
        self.token = None if self.done else next_token

    @property
    def can_read(self) -> bool:
        return not self.done and self.remaining > 0


type _AcceptEvents = Callable[[Sequence[ThreadRootEvent]], Awaitable[set[str]]]


@dataclass(slots=True)
class _PageCandidates:
    native: dict[str, int]
    standalone: dict[str, int]
    accounted_for: set[str]
    match_ids: Collection[str] | None
    accept_events: _AcceptEvents | None
    fetched_events: dict[str, ThreadRootEvent] = field(default_factory=dict)
    unseen_matches: set[str] | None = field(init=False)

    def __post_init__(self) -> None:
        self.unseen_matches = None if self.match_ids is None else set(self.match_ids) - self.accounted_for

    def wanted(self, event_id: str) -> bool:
        return event_id not in self.accounted_for and (self.match_ids is None or event_id in self.match_ids)

    @property
    def all_matches_seen(self) -> bool:
        return self.unseen_matches is not None and not self.unseen_matches

    async def accept[EventT: ThreadRootEvent](self, events: Sequence[EventT]) -> list[EventT]:
        wanted = [event for event in events if self.wanted(event.event_id)]
        accepted = (
            {event.event_id for event in wanted}
            if self.accept_events is None or not wanted
            else await self.accept_events(wanted)
        )
        if self.unseen_matches is not None:
            self.unseen_matches.difference_update(event.event_id for event in events)
        self.account_for({event.event_id for event in events} - accepted - self.accounted_for)
        return [event for event in wanted if event.event_id in accepted]

    def ordered_ids(self, limit: int) -> list[str]:
        # Stable timestamp sort preserves native wire order and descending event ID for standalone ties.
        candidates = [*self.native.items(), *sorted(self.standalone.items(), reverse=True)]
        candidates.sort(key=lambda item: (item[1], item[0] in self.native), reverse=True)
        return [event_id for event_id, _ in candidates[:limit]]

    def account_for(self, event_ids: Collection[str]) -> None:
        self.accounted_for.update(event_ids)
        for event_id in event_ids:
            self.native.pop(event_id, None)
            self.standalone.pop(event_id, None)


type _NativePage = tuple[str | None, int, tuple[str, ...]]


async def _top_up_native(
    client: nio.AsyncClient,
    room_id: str,
    limit: int,
    candidates: _PageCandidates,
    scan: _ForwardScan,
    pages: list[_NativePage],
    resume_limit: int | None,
    batch_size: int | None,
) -> None:
    while scan.can_read and len(candidates.native) < limit and not candidates.all_matches_seen:
        page_limit = batch_size or limit
        if not pages:
            page_limit = max(resume_limit or 0, page_limit)
        page = await room_threads_page(client, room_id, RoomThreadsResponse, limit=page_limit, page_token=scan.token)
        roots = [event for event in page.thread_roots if is_thread_root_event(event)]
        pages.append((scan.token, page_limit, tuple(event.event_id for event in roots)))
        for event in await candidates.accept(roots):
            candidates.native.setdefault(event.event_id, event_activity_ts(event))
            candidates.standalone.pop(event.event_id, None)
            candidates.fetched_events[event.event_id] = event
        scan.advance(page.next_batch)
        if batch_size is None and not page.thread_roots:
            scan.remaining = 0


def _reached_merge_floor(limit: int, candidates: _PageCandidates, tail_ts: int | None) -> bool:
    if tail_ts is None or len(candidates.native) + len(candidates.standalone) < limit:
        return False
    return tail_ts < nlargest(limit, chain(candidates.native.values(), candidates.standalone.values()))[-1]


async def _top_up_standalone(
    client: nio.AsyncClient,
    room_id: str,
    limit: int,
    candidates: _PageCandidates,
    scan: _ForwardScan,
    tail_ts: int | None,
) -> int | None:
    while scan.can_read and not candidates.all_matches_seen and not _reached_merge_floor(limit, candidates, tail_ts):
        page = await raw_room_messages_page(client, room_id, start=scan.token)
        roots = [
            event
            for event in page.chunk
            if isinstance(event, nio.Event)
            and candidates.wanted(event.event_id)
            and event.event_id not in candidates.fetched_events
            and is_standalone_thread_root(client, room_id, event)
        ]
        for event in await candidates.accept(roots):
            candidates.standalone.setdefault(event.event_id, event.server_timestamp)
            candidates.fetched_events[event.event_id] = event
        if (page_tail := message_tail_ts(page.chunk)) is not None:
            tail_ts = page_tail
        scan.advance(page.end or None)
    return tail_ts


type _ThreadListing = tuple[list[ThreadRootEvent], str | None, bool]


async def _read_buffered_page(
    client: nio.AsyncClient,
    state: _ThreadCursorState,
    limit: int,
    *,
    native_batch_size: int | None = None,
    max_threads_pages: int = _MAX_THREADS_PAGES_PER_CALL,
    max_standalone_pages: int = _MAX_STANDALONE_SCAN_PAGES_PER_CALL,
    match_ids: Collection[str] | None = None,
    accept_events: _AcceptEvents | None = None,
) -> tuple[list[ThreadRootEvent], _ThreadCursorState | None]:
    candidates = _PageCandidates({}, {}, set(state.emitted_ids), match_ids, accept_events)
    candidates.standalone.update((eid, ts) for eid, ts in state.standalone if candidates.wanted(eid))
    native_pages: list[_NativePage] = []
    threads = _ForwardScan(state.threads_token, state.threads_done, max_threads_pages)
    messages = _ForwardScan(state.messages_token, state.messages_done, max_standalone_pages)
    tail_ts = state.messages_tail_ts
    while True:
        await _top_up_native(
            client,
            state.room_id,
            limit,
            candidates,
            threads,
            native_pages,
            state.threads_limit,
            native_batch_size,
        )
        tail_ts = await _top_up_standalone(client, state.room_id, limit, candidates, messages, tail_ts)
        selected = candidates.ordered_ids(limit)
        carried = [event_id for event_id in selected if event_id not in candidates.fetched_events]
        if not carried:
            break
        refreshed = await refresh_buffered_standalone_roots(client, state.room_id, carried)
        accepted = await candidates.accept(list(refreshed.values()))
        candidates.fetched_events.update((event.event_id, event) for event in accepted)
        candidates.account_for(set(carried) - refreshed.keys())
        if len(accepted) == len(carried):
            break
        # Re-select the entire page after refilling; new candidates can outrank even valid roots in this selection.

    roots = [candidates.fetched_events[event_id] for event_id in selected]
    candidates.account_for(selected)
    # Only /threads applies the same ignore filtering to roots and bundled replies. Resume its first unread page.
    threads_token, threads_limit, threads_done = threads.token, None, threads.done
    for token, page_limit, root_ids in native_pages:
        if any(event_id not in candidates.accounted_for for event_id in root_ids):
            threads_token, threads_limit, threads_done = token, page_limit, False
            break
    buffered = bool(candidates.native or candidates.standalone)
    if not buffered and (candidates.all_matches_seen or (threads_done and messages.done)):
        return roots, None
    return roots, replace(
        state,
        standalone=tuple(candidates.standalone.items()),
        emitted_ids=state.emitted_ids.union(selected),
        threads_token=threads_token,
        threads_limit=threads_limit,
        threads_done=threads_done,
        messages_token=messages.token,
        messages_done=messages.done,
        messages_tail_ts=tail_ts,
    )


async def _get_room_threads_listing(
    client: nio.AsyncClient,
    room_id: str,
    *,
    limit: int,
    page_token: str | None = None,
    include_standalone_roots: bool | None = None,
    paginate: bool,
    workflow: str | None = None,
) -> _ThreadListing:
    state = _load_thread_cursor(page_token, room_id, client, workflow)
    if limit <= 0:
        return [], None, False
    if state is not None:
        if include_standalone_roots is False:
            state = replace(state, standalone=(), messages_done=True, messages_token=None)
    elif (
        page_token is not None
        or include_standalone_roots is False
        or (include_standalone_roots is None and await read_room_thread_mode(client, room_id) == "room")
    ):
        response = await room_threads_page(client, room_id, RoomThreadsResponse, limit=limit, page_token=page_token)
        roots = [event for event in response.thread_roots if is_thread_root_event(event)]
        return roots, response.next_batch if paginate else None, response.next_batch is not None
    else:
        state = _ThreadCursorState(room_id, _client_scope(client), workflow=workflow)
    roots, cursor = await _read_buffered_page(client, state, limit)
    return roots, _store_thread_cursor(cursor) if paginate and cursor is not None else None, cursor is not None


async def get_room_threads_page(
    client: nio.AsyncClient,
    room_id: str,
    *,
    limit: int,
    page_token: str | None = None,
    include_standalone_roots: bool | None = None,
    workflow: str | None = None,
) -> tuple[list[ThreadRootEvent], str | None]:
    """List native and eligible reply-less roots, re-reading unread native pages with /threads."""
    roots, next_token, _ = await _get_room_threads_listing(
        client,
        room_id,
        limit=limit,
        page_token=page_token,
        include_standalone_roots=include_standalone_roots,
        paginate=True,
        workflow=workflow,
    )
    return roots, next_token


async def fetch_room_thread_state(
    client: nio.AsyncClient,
    room_id: str,
    *,
    workflow: str | None,
    page_token: str | None = None,
) -> nio.RoomGetStateResponse:
    """Validate the listing cursor, then read room state for the mode and workflow labels."""
    _load_thread_cursor(page_token, room_id, client, workflow)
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
    paginate: bool = True,
    state: nio.RoomGetStateResponse | None = None,
) -> tuple[list[ThreadRootEvent], str | None, bool, nio.RoomGetStateResponse]:
    """Reuse the room state for mode gating and the caller's history policy."""
    if state is None:
        state = await fetch_room_thread_state(client, room_id, workflow=workflow, page_token=page_token)
    standalone = room_thread_mode_from_state_events(state.events) != "room"
    if paginate:
        roots, next_token = await get_room_threads_page(
            client,
            room_id,
            limit=limit,
            page_token=page_token,
            include_standalone_roots=standalone,
            workflow=workflow,
        )
        return roots, next_token, next_token is not None, state
    roots, _, has_more = await _get_room_threads_listing(
        client,
        room_id,
        limit=limit,
        page_token=page_token,
        include_standalone_roots=standalone,
        paginate=False,
        workflow=workflow,
    )
    return roots, None, has_more, state


@dataclass(frozen=True, slots=True)
class FilteredThreadPage:
    """One filtered page and an in-memory continuation for a bounded cross-room search."""

    roots: list[ThreadRootEvent]
    next_token: str | None = None
    continuation: _ThreadCursorState | None = None

    @property
    def has_more(self) -> bool:
        """Return whether history or buffered matches remain in the search."""
        return self.continuation is not None

    @property
    def has_native_more(self) -> bool:
        """Return whether another native page could contribute more rows."""
        return self.continuation is not None and not self.continuation.threads_done


async def get_filtered_room_threads_page(
    client: nio.AsyncClient,
    room_id: str,
    *,
    limit: int,
    workflow: str | None,
    include_standalone_roots: bool,
    page_token: str | None = None,
    paginate: bool = True,
    resume: FilteredThreadPage | None = None,
    max_threads_pages: int = MAX_FILTERED_THREADS_PAGES,
    match_ids: Collection[str] | None = None,
    accept_events: _AcceptEvents | None = None,
) -> FilteredThreadPage:
    """Scan for one page of matching visible roots, without storing internal-only continuations."""
    state = _load_thread_cursor(page_token, room_id, client, workflow) if resume is None else resume.continuation
    if limit <= 0 or (match_ids is not None and not match_ids) or (resume is not None and state is None):
        return FilteredThreadPage([])
    if state is None:
        # A room may become restricted between an unfiltered native page and its continuation.
        state = _ThreadCursorState(
            room_id,
            _client_scope(client),
            workflow=workflow,
            threads_token=page_token,
            messages_done=page_token is not None,
        )
    if not include_standalone_roots:
        state = replace(state, standalone=(), messages_done=True, messages_token=None)
    roots, cursor = await _read_buffered_page(
        client,
        state,
        limit,
        native_batch_size=100,
        max_threads_pages=max_threads_pages,
        max_standalone_pages=_MAX_STANDALONE_SCAN_PAGES_PER_CALL if resume is None else 0,
        match_ids=match_ids,
        accept_events=accept_events,
    )
    return FilteredThreadPage(roots, _store_thread_cursor(cursor) if paginate and cursor is not None else None, cursor)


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
