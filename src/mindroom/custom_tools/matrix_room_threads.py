"""List visible Matrix thread roots with workflow labels and a bounded cross-room scan."""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field, replace
from functools import partial
from typing import TYPE_CHECKING, Any, cast

import nio

from mindroom.approval.manager import get_approval_store
from mindroom.custom_tools.matrix_agent_discovery import CONTACT_STATUS_UNAVAILABLE
from mindroom.custom_tools.room_read_history import (
    HISTORY_SCOPED_STATE_TYPES,
    RoomReadHistoryWindow,
    read_room_history_window,
)
from mindroom.custom_tools.tool_payloads import custom_tool_payload
from mindroom.entity_resolution import persisted_bot_user_ids
from mindroom.logging_config import get_logger
from mindroom.matrix.client_visible_messages import (
    decrypt_event_with_edit,
    thread_root_body_preview,
    trusted_visible_sender_ids,
)
from mindroom.matrix.event_types import BACKGROUND_JOBS_EVENT_TYPE
from mindroom.matrix.room_thread_pages import (
    MAX_FILTERED_THREADS_PAGES,
    RoomThreadsPageError,
    bundled_thread_metadata,
    room_thread_mode_from_state_events,
)
from mindroom.matrix.room_thread_reads import (
    fetch_room_thread_state,
    get_filtered_room_threads_page,
    get_room_threads_listing,
    recent_thread_reply_sources,
)
from mindroom.matrix_content_keys import (
    ROOM_THREAD_MODE_EVENT_TYPE,
    SCHEDULED_TASK_EVENT_TYPES,
    THREAD_SUMMARY_CONTENT_KEY,
)
from mindroom.matrix_filtered_state import AUTHORIZATION_STATE_TYPES
from mindroom.reactive_triggers.event_sources import EventSourceRegistry
from mindroom.requester_identity import equivalent_requester_ids
from mindroom.thread_summary.state import current_thread_summary
from mindroom.thread_tags import (
    RESOLVED_THREAD_TAG,
    SNOOZED_THREAD_TAG,
    THREAD_TAGS_EVENT_TYPE,
    parse_thread_tag_state_key,
)
from mindroom.thread_workflow import (
    QUESTION_WAITS_MS,
    active_room_thread_trigger_counts,
    latest_reply_question_ts,
    room_thread_facts,
    thread_workflow,
)
from mindroom.tool_system.plugin_room_access import shared_room_ids

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    from mindroom.matrix.room_thread_pages import ThreadRootEvent
    from mindroom.matrix.room_thread_reads import FilteredThreadPage
    from mindroom.tool_system.runtime_context import ToolRuntimeContext

    type _Identities = tuple[int, frozenset[str], set[str]]
    type _ThreadRows = list[tuple[dict[str, object], ThreadRootEvent]]

__all__ = ["list_all_rooms_threads", "list_room_threads"]

logger = get_logger(__name__)
_payload = partial(custom_tool_payload, "matrix_room", action="threads")

_THREAD_LIST_STATE_TYPES = (*AUTHORIZATION_STATE_TYPES, ROOM_THREAD_MODE_EVENT_TYPE)
_THREAD_WORKFLOW_STATE_TYPES = (
    *_THREAD_LIST_STATE_TYPES,
    "m.room.pinned_events",
    THREAD_TAGS_EVENT_TYPE,
    BACKGROUND_JOBS_EVENT_TYPE,
    *SCHEDULED_TASK_EVENT_TYPES,
)
_SHARED_EXTRA_THREADS_PAGES = 20
# Each summary reads a whole thread; a few at once keep a full page fast.
_SUMMARY_READ_CONCURRENCY = 6
# Bounds backwalk to one small relations page past trailing title notices/redactions.
_TITLE_NOTICE_BACKWALK_LIMIT = 5


@dataclass(slots=True)
class _RoomWorkflow:
    room_id: str
    identities: _Identities
    labels: dict[str, dict[str, object]]
    resting_later: set[str]
    classify: Callable[[str, int | None], dict[str, object]]
    checked_questions: set[str] = field(default_factory=set)

    def label(self, thread_id: str) -> dict[str, object]:
        return self.labels.get(thread_id) or self.classify(thread_id, None)

    def match_ids(self, workflow: str) -> set[str] | None:
        if workflow == "needs_you":
            return None
        return {tid for tid, label in self.labels.items() if label["workflow"] == workflow}


@dataclass(slots=True)
class _RoomThreads:
    rows: _ThreadRows
    has_more: bool = False
    next_token: str | None = None
    error: Exception | None = None
    snapshot: _RoomWorkflow | None = None
    page: FilteredThreadPage | None = None
    window: RoomReadHistoryWindow | None = None
    include_standalone_roots: bool = True


def _thread_row(room_id: str, event: ThreadRootEvent) -> dict[str, object] | None:
    """Return a well-formed root's row from its bundled metadata; its `body_preview` is read later."""
    event_id, sender, timestamp, source = event.event_id, event.sender, event.server_timestamp, event.source
    if (
        not isinstance(event_id, str)
        or not isinstance(sender, str)
        or not isinstance(timestamp, int)
        or isinstance(timestamp, bool)
        or not isinstance(source, dict)
    ):
        logger.warning("Skipping malformed room thread root", room_id=room_id, event_type=type(event).__name__)
        return None
    thread_metadata = bundled_thread_metadata(source)
    reply_count = thread_metadata.get("count")
    latest_event = thread_metadata.get("latest_event")
    latest_activity_ts = latest_event.get("origin_server_ts") if isinstance(latest_event, dict) else None
    payload: dict[str, object] = {
        "thread_id": event_id,
        "sender": sender,
        "timestamp": timestamp,
        "body_preview": "",
        "reply_count": reply_count if isinstance(reply_count, int) and not isinstance(reply_count, bool) else 0,
    }
    if isinstance(latest_activity_ts, int) and not isinstance(latest_activity_ts, bool):
        payload["latest_activity_ts"] = latest_activity_ts
    return payload


async def _add_current_summaries(
    context: ToolRuntimeContext,
    room_id: str,
    threads: list[dict[str, object]],
    trusted_sender_ids: frozenset[str],
    windows: Mapping[str, RoomReadHistoryWindow],
) -> None:
    membership_index = context.require_agent_reply_memberships()
    reads = asyncio.Semaphore(_SUMMARY_READ_CONCURRENCY)

    async def add_current_summary(thread: dict[str, object]) -> None:
        source_room_id = cast("str", thread.get("room_id", room_id))
        async with reads:
            try:
                current_summary = await current_thread_summary(
                    context.client,
                    source_room_id,
                    cast("str", thread["thread_id"]),
                    config=context.config,
                    runtime_paths=context.runtime_paths,
                    conversation_reader=context.conversation_reader,
                    entity_name=context.agent_name,
                    membership_index=membership_index,
                    trusted_sender_ids=trusted_sender_ids,
                    allows_history=windows[source_room_id].allows_thread,
                )
            except Exception:
                if "room_id" not in thread:  # A named listing fails as it always has.
                    raise
                logger.warning("matrix_room_threads_summary_unreadable", room_id=thread["room_id"], exc_info=True)
                return
        if current_summary is not None:
            thread["summary"] = current_summary.summary
            thread["summary_pinned"] = current_summary.pinned

    await asyncio.gather(*(add_current_summary(thread) for thread in threads))


def _labelling_identities(context: ToolRuntimeContext) -> _Identities:
    """Return the clock, this runtime's configured bot accounts and the requester's own IDs, read once per call."""
    config, paths = context.config, context.runtime_paths
    bot_ids = persisted_bot_user_ids(paths) & trusted_visible_sender_ids(config, paths)
    return int(time.time() * 1000), bot_ids, equivalent_requester_ids(context.requester_id, config, paths)


def _is_lifecycle_tag_event(event: Mapping[str, Any]) -> bool:
    if event.get("type") != THREAD_TAGS_EVENT_TYPE:
        return False
    lifecycle = {RESOLVED_THREAD_TAG, SNOOZED_THREAD_TAG}
    if (key := parse_thread_tag_state_key(event.get("state_key"))) is not None:
        return key[1] in lifecycle
    content = event.get("content")
    tags = content.get("tags") if isinstance(content, dict) else None
    return isinstance(tags, dict) and bool(lifecycle & tags.keys())


async def _workflow_snapshot(
    context: ToolRuntimeContext,
    room_id: str,
    state: nio.RoomGetStateResponse,
    identities: _Identities,
    window: RoomReadHistoryWindow,
    *,
    event_sources: EventSourceRegistry | None,
) -> _RoomWorkflow:
    """Read the room's classifier inputs once, before searching for matching visible roots."""
    now, bot_ids, requester_ids = identities
    paths = context.runtime_paths
    orchestrator = context.orchestrator
    tally = await active_room_thread_trigger_counts(
        room_id,
        state,
        context.config,
        paths,
        now,
        requester_ids=requester_ids,
        event_sources=event_sources,
    )
    visible_state = replace(
        state,
        events=await window.filter_state_events(
            event
            for event in state.events
            if isinstance(event, dict)
            and (event.get("type") not in HISTORY_SCOPED_STATE_TYPES or _is_lifecycle_tag_event(event))
        ),
    )
    facts = await asyncio.to_thread(
        room_thread_facts,
        room_id,
        visible_state,
        paths,
        bot_ids,
        now,
        active_trigger_counts=tally,
    )
    bots = orchestrator.agent_bots.values() if orchestrator is not None else ()
    replying = set[str | None]().union(*(bot.active_working_thread_ids_for_room(room_id) for bot in bots))
    manager = get_approval_store()
    approvals = {}
    if manager is not None:
        try:
            approvals = await manager.pending_approval_threads(room_id=room_id, approver_user_ids=requester_ids)
        except Exception as exc:
            raise RoomThreadsPageError(response=f"Failed to read pending approvals: {exc}") from exc

    def classify(tid: str, question_ts: int | None = None) -> dict[str, object]:
        return thread_workflow(
            facts.get(tid, {}),
            now=now,
            replying=tid in replying,
            pending_approval=tid in approvals,
            question_ts=question_ts,
        )

    labels = {tid: classify(tid) for tid in facts.keys() | replying | approvals.keys() if isinstance(tid, str)}
    # A question can displace a resting automation, but not an active snooze.
    resting = {
        tid
        for tid, label in labels.items()
        if label["workflow"] == "later" and (facts[tid].get("snoozed_until_ts") or 0) <= now
    }
    return _RoomWorkflow(room_id, identities, labels, resting, classify)


async def _check_questions(  # noqa: C901
    client: nio.AsyncClient,
    roots: Sequence[ThreadRootEvent],
    snapshot: _RoomWorkflow,
    window: RoomReadHistoryWindow,
    *,
    include_idle: bool = False,
) -> None:
    room_id = snapshot.room_id
    now, bot_ids, requester_ids = snapshot.identities

    def is_summary(source: Mapping[str, Any]) -> bool:
        content = source.get("content")
        return (
            isinstance(content, dict)
            and content.get("msgtype") == "m.notice"
            and isinstance(content.get(THREAD_SUMMARY_CONTENT_KEY), dict)
        )

    async def reply_question_ts(reply: dict[str, Any]) -> int | None:
        ts = latest_reply_question_ts({"io.mindroom.latest_reply": reply}, bot_ids, requester_ids)
        if await window.allows_timestamp(reply.get("origin_server_ts")) and await window.allows_timestamp(ts):
            return ts
        return None

    def decrypt_bot_reply(raw: Mapping[str, Any]) -> dict[str, Any] | None:
        sender = raw.get("sender")
        if not isinstance(sender, str) or sender not in bot_ids:
            return None
        decrypted = decrypt_event_with_edit(client, raw, room_id=room_id)
        if decrypted is None:
            return None
        reply, edit = decrypted
        if reply.get("type") != "m.room.message":
            return None
        return {**reply, "unsigned": {"m.relations": {"m.replace": edit}}} if edit is not None else reply

    async def backwalk(thread_id: str) -> tuple[str, int | None]:
        async with reads:
            sources = await recent_thread_reply_sources(client, room_id, thread_id, limit=_TITLE_NOTICE_BACKWALK_LIMIT)
        for raw in sources or ():
            if (
                not await window.allows_timestamp(raw.get("origin_server_ts"))
                or (reply := decrypt_bot_reply(raw)) is None
            ):
                return thread_id, None
            if not is_summary(reply):
                return thread_id, await reply_question_ts(reply)
        return thread_id, None

    question_times: dict[str, int | None] = {}
    backwalk_ids: list[str] = []
    for event in roots:
        tid = event.event_id
        if tid in snapshot.checked_questions:
            continue
        if tid not in snapshot.resting_later and (not include_idle or snapshot.label(tid).get("why") != "your_turn"):
            continue
        snapshot.checked_questions.add(tid)
        # A question counts only in a thread the requester started.
        if event.sender not in requester_ids or not isinstance(event.source, dict):
            continue
        meta = bundled_thread_metadata(event.source)
        if isinstance(latest_reply := meta.get("io.mindroom.latest_reply"), dict):
            question_times[tid] = await reply_question_ts(latest_reply)
        elif (
            isinstance(raw := meta.get("latest_event"), dict)
            and raw.get("type") == "m.room.encrypted"
            and await window.allows_timestamp(raw.get("origin_server_ts"))
            and (reply := decrypt_bot_reply(raw)) is not None
        ):
            if is_summary(reply):
                ts = raw.get("origin_server_ts")
                if not isinstance(ts, int) or isinstance(ts, bool) or ts > now - QUESTION_WAITS_MS:
                    backwalk_ids.append(tid)
            else:
                question_times[tid] = await reply_question_ts(reply)

    if backwalk_ids:
        reads = asyncio.Semaphore(_SUMMARY_READ_CONCURRENCY)
        question_times.update(await asyncio.gather(*(backwalk(tid) for tid in backwalk_ids)))
    snapshot.labels.update((tid, snapshot.classify(tid, ts)) for tid, ts in question_times.items() if ts is not None)


async def _thread_rows(
    client: nio.AsyncClient,
    room_id: str,
    roots: list[ThreadRootEvent],
    snapshot: _RoomWorkflow | None,
    window: RoomReadHistoryWindow,
) -> _ThreadRows:
    """Return well-formed roots with labels, resolving questions only for the rows being returned."""
    roots = [event for event in roots if await window.allows_timestamp(event.server_timestamp)]
    if snapshot is not None:
        await _check_questions(client, roots, snapshot, window, include_idle=True)
    rows: _ThreadRows = []
    for event in roots:
        if (row := _thread_row(room_id, event)) is not None:
            if not await window.allows_timestamp(row.get("latest_activity_ts")):
                row.pop("latest_activity_ts", None)
            if snapshot is not None:
                row.update(snapshot.label(event.event_id))
            rows.append((row, event))
    return rows


async def _threads_payload(
    context: ToolRuntimeContext,
    room_id: str,
    rows: _ThreadRows,
    include_summaries: bool,
    windows: Mapping[str, RoomReadHistoryWindow],
    **listing: object,
) -> str:
    """Read the previews, and with `include_summaries` the summaries, of the rows to return, and list them."""
    trusted_sender_ids = trusted_visible_sender_ids(context.config, context.runtime_paths)
    for row, event in rows:
        source_room_id = cast("str", row.get("room_id", room_id))
        if isinstance(event, nio.MegolmEvent) and source_room_id != context.room_id:
            row["body_preview"] = "[encrypted]"
            continue
        try:
            row["body_preview"] = await thread_root_body_preview(
                event,
                client=context.client,
                config=context.config,
                runtime_paths=context.runtime_paths,
                trusted_sender_ids=trusted_sender_ids,
                room_id=source_room_id,
                allows_timestamp=windows[source_room_id].allows_timestamp,
            )
        except Exception:
            if "room_id" not in row:  # A named listing fails as it always has.
                raise
            logger.warning("matrix_room_threads_preview_unreadable", room_id=row["room_id"], exc_info=True)
    threads = [row for row, _event in rows]
    if include_summaries:
        await _add_current_summaries(context, room_id, threads, trusted_sender_ids, windows)
    return _payload("ok", room_id=room_id, count=len(threads), threads=threads, **listing)


async def _read_thread_page(
    context: ToolRuntimeContext,
    room_id: str,
    limit: int,
    workflow: str | None,
    identities: _Identities | None,
    *,
    page_token: str | None = None,
    paginate: bool = True,
    previous: _RoomThreads | None = None,
    max_threads_pages: int = MAX_FILTERED_THREADS_PAGES,
) -> _RoomThreads:
    client = context.client
    workflow_filter = None if workflow == "all" else workflow
    if previous is not None and previous.window is not None:
        scan, window, standalone = previous.snapshot, previous.window, previous.include_standalone_roots
    else:
        event_sources = None
        event_types: tuple[str, ...] | None = _THREAD_LIST_STATE_TYPES
        if identities is not None:
            event_types = _THREAD_WORKFLOW_STATE_TYPES
            orchestrator = context.orchestrator
            candidate = orchestrator.reactive_triggers.event_sources if orchestrator is not None else None
            if isinstance(candidate, EventSourceRegistry) and candidate.all():
                # Only consult registered sources when this read can supply arbitrary state to them.
                event_sources = candidate
                event_types = None
        state = await fetch_room_thread_state(
            client,
            room_id,
            workflow=workflow,
            page_token=page_token,
            event_types=event_types,
        )
        window = await read_room_history_window(context, room_id, state_response=state)
        scan = (
            None
            if identities is None
            else await _workflow_snapshot(context, room_id, state, identities, window, event_sources=event_sources)
        )
        standalone = room_thread_mode_from_state_events(state.events) != "room"
        if workflow_filter is None and window.is_unrestricted:
            roots, next_token, has_more = await get_room_threads_listing(
                client,
                room_id,
                limit=limit,
                page_token=page_token,
                workflow=workflow,
                paginate=paginate,
                include_standalone_roots=standalone,
            )
            rows = await _thread_rows(client, room_id, roots, scan, window)
            return _RoomThreads(rows, has_more, next_token, snapshot=scan, window=window)

    async def accept(events: Sequence[ThreadRootEvent]) -> set[str]:
        valid = [
            event
            for event in events
            if _thread_row(room_id, event) is not None and await window.allows_timestamp(event.server_timestamp)
        ]
        if workflow_filter is not None and scan is not None:
            # Only resting automations can change buckets in the scan; idle rows stay in needs_you.
            await _check_questions(client, valid, scan, window)
            return {event.event_id for event in valid if scan.label(event.event_id)["workflow"] == workflow_filter}
        return {event.event_id for event in valid}

    page = await get_filtered_room_threads_page(
        client,
        room_id,
        limit=limit,
        workflow=workflow,
        include_standalone_roots=standalone,
        page_token=page_token,
        paginate=paginate,
        resume=previous.page if previous else None,
        max_threads_pages=max_threads_pages,
        match_ids=scan.match_ids(workflow_filter) if scan is not None and workflow_filter is not None else None,
        accept_events=accept,
    )
    rows = await _thread_rows(client, room_id, page.roots, scan, window)
    return _RoomThreads(
        rows,
        page.has_more,
        page.next_token,
        snapshot=scan,
        page=page,
        window=window,
        include_standalone_roots=standalone,
    )


async def list_room_threads(
    context: ToolRuntimeContext,
    *,
    room_id: str,
    limit: int,
    page_token: str | None,
    include_summaries: bool,
    workflow: str | None,
) -> str:
    """List threads from one authorized room, preserving the homeserver's pagination and retry hints."""
    try:
        identities = _labelling_identities(context) if workflow is not None else None
        page = await _read_thread_page(context, room_id, limit, workflow, identities, page_token=page_token)
    except RoomThreadsPageError as exc:
        hints = {k: v for k, v in (("errcode", exc.errcode), ("retry_after_ms", exc.retry_after_ms)) if v is not None}
        return _payload("error", response=exc.response, room_id=room_id, **hints)
    listing = {"next_token": page.next_token, "has_more": page.has_more}
    assert page.window is not None
    return await _threads_payload(context, room_id, page.rows, include_summaries, {room_id: page.window}, **listing)


def _extra_page_budgets(unfinished: int) -> list[int]:
    """Share extra native pages in room order, capped at the remaining pages per room."""
    if not unfinished:
        return []
    share, remainder = divmod(_SHARED_EXTRA_THREADS_PAGES, unfinished)
    cap = MAX_FILTERED_THREADS_PAGES - 1
    return [min(cap, share + (rank < remainder)) for rank in range(min(unfinished, _SHARED_EXTRA_THREADS_PAGES))]


async def list_all_rooms_threads(
    context: ToolRuntimeContext,
    *,
    limit: int,
    include_summaries: bool,
    workflow: str | None,
) -> str:
    """Search shared rooms within a bounded budget, returning waiting rows first."""
    identities = _labelling_identities(context) if workflow is not None else None
    # Privacy boundary: a room is read only once the requester is proven joined to it now.
    try:
        room_ids = await shared_room_ids(context, contact_room_ok=True)
    except (OSError, ValueError):
        return _payload("error", room_id="all", message=CONTACT_STATUS_UNAVAILABLE)
    reads = asyncio.Semaphore(_SUMMARY_READ_CONCURRENCY)
    read_page = partial(_read_thread_page, context, limit=limit, workflow=workflow, identities=identities)

    async def read_room(room_id: str, previous: _RoomThreads | None = None, budget: int = 1) -> _RoomThreads:
        previous = previous or _RoomThreads([])
        async with reads:
            try:
                page = await read_page(room_id, paginate=False, previous=previous, max_threads_pages=budget)
            except Exception as exc:  # One unreadable room must not hide the others.
                logger.warning("matrix_room_threads_room_unreadable", room_id=room_id, exc_info=True)
                return replace(previous, error=exc)
        tagged = [({"room_id": room_id, **row}, event) for row, event in page.rows]
        return replace(page, rows=previous.rows + tagged)

    # Keep each room's first page even if a later request for that room fails.
    results = await asyncio.gather(*(read_room(room_id) for room_id in room_ids))
    unfinished = [
        i
        for i, result in enumerate(results)
        if result.page
        and result.page.has_native_more
        and (len(result.rows) < limit or any(row["reply_count"] == 0 for row, _event in result.rows))
    ]

    async def extend(i: int, budget: int) -> None:
        results[i] = await read_room(room_ids[i], results[i], budget)

    budgets = _extra_page_budgets(len(unfinished))
    await asyncio.gather(*(extend(i, budget) for i, budget in zip(unfinished, budgets, strict=False)))
    rows = sorted(
        (row for result in results for row in result.rows),
        key=lambda row: (
            row[0].get("why") not in ("approval", "question"),
            -cast("int", row[0].get("latest_activity_ts", row[0]["timestamp"])),
        ),
    )
    failed = [(room_id, result.error) for room_id, result in zip(room_ids, results, strict=True) if result.error]
    hints = [e.retry_after_ms for _id, e in failed if isinstance(e, RoomThreadsPageError) and e.retry_after_ms]
    return await _threads_payload(
        context,
        "all",
        rows[:limit],
        include_summaries,
        {
            room_id: result.window
            for room_id, result in zip(room_ids, results, strict=True)
            if result.window is not None
        },
        next_token=None,
        has_more=len(rows) > limit or any(result.has_more for result in results),
        **({"failed_room_ids": sorted(room_id for room_id, _exc in failed)} if failed else {}),
        **({"retry_after_ms": max(hints)} if hints else {}),
    )
