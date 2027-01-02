"""A thread's workflow group as MindRoom Chat's Threads page computes it (`threadWorkflow.ts`).

Both repositories run `tests/fixtures/thread-workflow-cases.json` against their implementation.
The resolution receipt also uses the room-visible automation selectors.
"""

from __future__ import annotations

import asyncio
import re
import time
from collections import Counter, defaultdict
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, cast

from mindroom.constants import ACTING_REQUESTER_KEY
from mindroom.credentials.manager import get_runtime_credentials_manager
from mindroom.external_triggers.store import ExternalTriggerStoreError, list_active_external_triggers_readonly
from mindroom.logging_config import get_logger
from mindroom.matrix.client_visible_messages import bundled_replacement_candidates
from mindroom.matrix.event_types import BACKGROUND_JOBS_EVENT_TYPE
from mindroom.matrix.room_reconciliation import room_state_snapshot_from_events
from mindroom.matrix.state import resolve_room_id
from mindroom.reactive_triggers.event_sources import EventSourceContext, delivery_pause_reason
from mindroom.reactive_triggers.management import can_view_reactive_trigger
from mindroom.reactive_triggers.models import ReactiveTriggerRecord
from mindroom.reactive_triggers.store import ReactiveTriggerStoreError, list_active_reactive_triggers_readonly
from mindroom.scheduling.tasks import get_scheduled_tasks_for_room, task_records
from mindroom.thread_tags import (
    RESOLVED_THREAD_TAG,
    SNOOZED_THREAD_TAG,
    THREAD_TAGS_EVENT_TYPE,
    is_thread_tag_tombstone,
    parse_thread_tag_record,
    parse_thread_tag_state_key,
    snooze_until,
)

if TYPE_CHECKING:
    from collections.abc import Awaitable, Collection, Sequence
    from datetime import datetime

    import nio

    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.reactive_triggers.event_sources import EventSourceRegistry
    from mindroom.reactive_triggers.management import TriggerRecord
    from mindroom.thread_tags import ThreadTagRecord

__all__ = [
    "QUESTION_WAITS_MS",
    "active_room_thread_trigger_counts",
    "configured_thread_automations",
    "latest_reply_question_ts",
    "room_thread_facts",
    "suppressed_lifecycle_thread_ids",
    "thread_workflow",
]

logger = get_logger(__name__)

# The client's QUESTION_WAITS_MS: an unanswered question stops counting after seven days.
QUESTION_WAITS_MS = 7 * 24 * 60 * 60 * 1000
_JOB_FIELDS = ("job_id", "kind", "tool", "status", "started_at")


def _classify_thread_workflow(status: Mapping[str, Any], now: int) -> dict[str, object]:
    """Group a thread by the case file's status keys (absent: false, 0 or unknown), with `why` or known `back_at`."""
    if status.get("is_resolved"):
        return {"workflow": "done"}
    if status.get("has_background_approval"):
        return {"workflow": "needs_you", "why": "approval"}
    if status.get("is_streaming") or status.get("has_background_job"):
        return {"workflow": "working"}
    if (snoozed_until_ts := status.get("snoozed_until_ts")) is not None and snoozed_until_ts > now:
        return {"workflow": "later", "back_at": snoozed_until_ts}
    if (
        not status.get("is_unread")
        and not status.get("pending_approval")
        and not status.get("pending_question")
        and (status.get("scheduled_task_count", 0) > 0 or status.get("active_trigger_count", 0) > 0)
    ):
        next_ts = status.get("next_scheduled_ts")
        return {"workflow": "later"} if next_ts is None else {"workflow": "later", "back_at": next_ts}
    why = (
        "approval" if status.get("pending_approval") else "question" if status.get("pending_question") else "your_turn"
    )
    return {"workflow": "needs_you", "why": why}


def _lifecycle_tags(events: Sequence[Mapping[str, Any]]) -> dict[tuple[str, str], ThreadTagRecord]:
    """Read thread tags; per-tag records and tombstones override legacy state."""
    legacy: dict[tuple[str, str], ThreadTagRecord] = {}
    per_tag: dict[tuple[str, str], ThreadTagRecord | None] = {}
    for event in events:
        if not isinstance(event, Mapping):
            continue
        content, state_key = event.get("content"), event.get("state_key")
        if event.get("type") != THREAD_TAGS_EVENT_TYPE or not isinstance(content, dict):
            continue
        if (key := parse_thread_tag_state_key(state_key)) is not None:
            if (record := parse_thread_tag_record(key[1], content)) is not None or is_thread_tag_tombstone(content):
                per_tag[key] = record
        elif isinstance(state_key, str) and isinstance(tags := content.get("tags"), dict):
            for tag, value in tags.items():
                if isinstance(tag, str) and (record := parse_thread_tag_record(tag, value)) is not None:
                    legacy[state_key, tag] = record
    return {key: record for key, record in (legacy | per_tag).items() if record is not None}


def suppressed_lifecycle_thread_ids(events: Sequence[Mapping[str, Any]], now: datetime) -> frozenset[str]:
    """Suppress automated wakes in resolved or still-snoozed threads, even when pinned."""
    return frozenset(
        thread_id
        for (thread_id, tag), record in _lifecycle_tags(events).items()
        if tag == RESOLVED_THREAD_TAG
        or (tag == SNOOZED_THREAD_TAG and (until := snooze_until(record)) is not None and until > now)
    )


def _published_jobs(events: list[dict[str, Any]], bot_ids: Collection[str]) -> list[dict[str, Any]]:
    """The well-formed jobs that a bot still joined published about itself, as the client's `agentRoomState` reads."""
    joined = {
        event.get("state_key")
        for event in events
        if event.get("type") == "m.room.member"
        and isinstance(event.get("state_key"), str)
        and isinstance(event.get("content"), dict)
        and event["content"].get("membership") == "join"
    }
    return [
        job
        for event in events
        if event.get("type") == BACKGROUND_JOBS_EVENT_TYPE
        and isinstance(publisher := event.get("state_key"), str)
        and publisher == event.get("sender")
        and publisher in bot_ids
        and publisher in joined
        and isinstance(content := event.get("content"), dict)
        and isinstance(jobs := content.get("jobs"), list)
        for job in jobs
        if isinstance(job, dict)
        and all(isinstance(job.get(field), str) for field in _JOB_FIELDS)
        and isinstance(job.get("thread_id"), str)
    ]


def _add_thread_job_facts(facts: defaultdict[str, dict[str, Any]], jobs: list[dict[str, Any]]) -> None:
    for job in jobs:
        if job["status"] == "awaiting_approval":
            facts[job["thread_id"]]["has_background_approval"] = True
        elif job.get("service") is not True:
            facts[job["thread_id"]]["has_background_job"] = True


def _visible_active_room_triggers(
    room_id: str,
    runtime_paths: RuntimePaths,
    now: int,
    *,
    requester_ids: Collection[str] = (),
    event_sources: EventSourceRegistry | None = None,
    reactive_enabled: bool = True,
    external_enabled: bool = True,
) -> list[tuple[str, TriggerRecord]]:
    """Find visible, active delivery targets, not the threads a trigger watches."""
    # Reactive deadlines can be fractional seconds; external ones are always integers.
    try:
        reactive = list_active_reactive_triggers_readonly(runtime_paths, now=now / 1000.0) if reactive_enabled else []
    except (ReactiveTriggerStoreError, OSError):
        logger.warning("thread_workflow_reactive_triggers_unreadable", room_id=room_id, exc_info=True)
        reactive = []
    try:
        external = list_active_external_triggers_readonly(runtime_paths, now=now // 1000) if external_enabled else []
    except (ExternalTriggerStoreError, OSError):
        logger.warning("thread_workflow_external_triggers_unreadable", room_id=room_id, exc_info=True)
        external = []
    records: list[TriggerRecord] = [
        record for record in reactive if can_view_reactive_trigger(record, requester_ids, event_sources=event_sources)
    ]
    records.extend(external)
    return [
        (thread_id, record)
        for record in records
        if not (target := record.target).new_thread
        and isinstance(thread_id := target.thread_id, str)
        and thread_id
        and thread_id != "origin"
        and resolve_room_id(target.room_id, runtime_paths) == room_id
    ]


async def active_room_thread_trigger_counts(
    room_id: str,
    state: nio.RoomGetStateResponse,
    config: Config,
    runtime_paths: RuntimePaths,
    now: int,
    *,
    requester_ids: Collection[str] = (),
    event_sources: EventSourceRegistry | None = None,
) -> Counter[str]:
    """Count visible triggers, checking registered sources for pauses only for their owners."""
    triggers = await asyncio.to_thread(
        _visible_active_room_triggers,
        room_id,
        runtime_paths,
        now,
        requester_ids=requester_ids,
        event_sources=event_sources,
    )
    if event_sources is None:
        return Counter(thread_id for thread_id, _record in triggers)

    counts: Counter[str] = Counter()
    credentials_manager = None
    target_room_state = None
    for thread_id, record in triggers:
        if (
            isinstance(record, ReactiveTriggerRecord)
            and record.owner_user_id in requester_ids
            and (registered := event_sources.for_rule(record)) is not None
        ):
            if credentials_manager is None:
                target_room_state = room_state_snapshot_from_events(room_id, state.events)
                credentials_manager = await asyncio.to_thread(get_runtime_credentials_manager, runtime_paths)
            ctx = EventSourceContext(
                owner_user_id=record.owner_user_id,
                config=config,
                runtime_paths=runtime_paths,
                target_room_id=room_id,
                target_agent=record.target.agent,
                target_room_state=target_room_state,
                credentials_manager=credentials_manager,
            )
            if await delivery_pause_reason(registered, ctx, record) is not None:
                continue
        counts[thread_id] += 1
    return counts


async def _configured_triggers(
    room_id: str,
    thread_id: str,
    config: Config,
    runtime_paths: RuntimePaths,
) -> dict[str, object]:
    # This receipt is shared, so do not use requester or registry visibility.
    records = await asyncio.to_thread(
        _visible_active_room_triggers,
        room_id,
        runtime_paths,
        int(time.time() * 1000),
        reactive_enabled=config.triggers.is_reactive_active,
        external_enabled=config.triggers.enabled,
    )
    counts: defaultdict[str, Counter[str]] = defaultdict(Counter)
    for root_id, record in records:
        if root_id != thread_id:
            continue
        is_github_pr = isinstance(record, ReactiveTriggerRecord) and record.source.source_type == "github_pr"
        target = record.target
        mode = "silent" if target.silent else "reopen_on_fire" if target.reopen_on_fire else "ordinary"
        counts["github_pr" if is_github_pr else "other"][mode] += 1
    return dict(counts)


async def _configured_schedules(
    client: nio.AsyncClient,
    room_id: str,
    thread_id: str,
    runtime_paths: RuntimePaths,
) -> dict[str, object]:
    counts: defaultdict[str, Counter[str]] = defaultdict(Counter)
    earliest: datetime | None = None
    for task in await get_scheduled_tasks_for_room(client, room_id, runtime_paths):
        workflow = task.workflow
        if workflow.thread_id != thread_id or workflow.new_thread or workflow.room_id != room_id:
            continue
        kind = "one_off" if workflow.schedule_type == "once" else "recurring"
        counts[kind]["silent" if workflow.silent else "ordinary"] += 1
        if kind == "one_off" and (at := workflow.execute_at) is not None and (earliest is None or at < earliest):
            earliest = at
    return {**counts, **({"earliest_one_off_at": earliest.isoformat()} if earliest is not None else {})}


async def _optional_automation_read(kind: str, read: Awaitable[dict[str, object]]) -> dict[str, object]:
    """A failed or slow optional lookup must not turn a successful resolve into an error."""
    try:
        return await asyncio.wait_for(read, timeout=2.0)
    except Exception:
        logger.warning("thread_resolution_automation_lookup_failed", kind=kind)
        return {}


async def configured_thread_automations(
    client: nio.AsyncClient,
    room_id: str,
    thread_id: str,
    config: Config,
    runtime_paths: RuntimePaths,
) -> dict[str, object]:
    """Report room-safe configured targets, without checking whether anything can deliver."""
    triggers, schedules = await asyncio.gather(
        _optional_automation_read("triggers", _configured_triggers(room_id, thread_id, config, runtime_paths)),
        _optional_automation_read("schedules", _configured_schedules(client, room_id, thread_id, runtime_paths)),
    )
    return {kind: facts for kind, facts in (("triggers", triggers), ("schedules", schedules)) if facts}


def room_thread_facts(
    room_id: str,
    state: nio.RoomGetStateResponse,
    runtime_paths: RuntimePaths,
    bot_ids: Collection[str],
    now: int,
    *,
    active_trigger_counts: Mapping[str, int] | None = None,
) -> dict[str, dict[str, Any]]:
    """Read room-state facts and apply any precomputed active trigger counts."""
    events = [event for event in state.events if isinstance(event, dict)]
    facts: defaultdict[str, dict[str, Any]] = defaultdict(dict)
    # As the client: a pinned root is not resolved, whatever its tag says.
    pinned = {
        root
        for event in events
        if event.get("type") == "m.room.pinned_events"
        and event.get("state_key") == ""
        and isinstance(content := event.get("content"), dict)
        and isinstance(roots := content.get("pinned"), list)
        for root in roots
        if isinstance(root, str)
    }
    for (thread_id, tag), record in _lifecycle_tags(events).items():
        if tag == RESOLVED_THREAD_TAG and thread_id not in pinned:
            facts[thread_id]["is_resolved"] = True
        elif tag == SNOOZED_THREAD_TAG and (until := snooze_until(record)) is not None:
            facts[thread_id]["snoozed_until_ts"] = int(until.timestamp() * 1000)
    _add_thread_job_facts(facts, _published_jobs(events, bot_ids))
    runs: defaultdict[str, list[int | None]] = defaultdict(list)
    for task in task_records(room_id, state, runtime_paths):
        workflow = task.workflow
        execute_at = None if workflow.execute_at is None else int(workflow.execute_at.timestamp() * 1000)
        if workflow.thread_id and not workflow.new_thread and (execute_at is None or execute_at > now):
            runs[workflow.thread_id].append(execute_at)
    for thread_id, times in runs.items():
        facts[thread_id]["scheduled_task_count"] = len(times)
        if None not in times:
            facts[thread_id]["next_scheduled_ts"] = min(time for time in times if time is not None)
    counts = ((thread_id, count) for thread_id, count in (active_trigger_counts or {}).items() if count > 0)
    for thread_id, count in counts:
        facts[thread_id]["active_trigger_count"] = count
    return dict(facts)


def thread_workflow(
    facts: Mapping[str, Any],
    *,
    now: int,
    replying: bool,
    pending_approval: bool = False,
    question_ts: int | None = None,
) -> dict[str, object]:
    """Label one thread from its `room_thread_facts` entry."""
    status = {
        **facts,
        "is_streaming": replying,
        "pending_approval": pending_approval,
        "pending_question": question_ts is not None and question_ts > now - QUESTION_WAITS_MS,
    }
    return _classify_thread_workflow(status, now)


def latest_reply_question_ts(
    thread_metadata: Mapping[str, Any],
    bot_ids: Collection[str],
    requester_ids: Collection[str] = (),
) -> int | None:
    """Return when the root's bundled newest reply, as its newest own edit shows it, asked the requester a question.

    A reply that names another person as its acting requester asks that person, as the client skips it.
    """
    reply = thread_metadata.get("io.mindroom.latest_reply")
    sender = reply.get("sender") if isinstance(reply, dict) else None
    if not isinstance(reply, dict) or not isinstance(sender, str) or sender not in bot_ids:
        return None
    # A malformed edit is ignored, so the original's question and time stand.
    edits = [c for c in bundled_replacement_candidates(reply) if c.get("sender") == sender]
    ok = [
        c for c in edits if isinstance(c.get("content"), dict) and isinstance(c["content"].get("m.new_content"), dict)
    ]
    edit = ok[0] if ok else None
    shown = edit["content"]["m.new_content"] if edit is not None else None
    # As the client's readInteractiveQuestion: the shown content's prompt, else the original's.
    payloads = [c.get("io.mindroom.interactive") for c in (shown, reply.get("content")) if isinstance(c, dict)]
    prompt = next((payload for payload in payloads if payload is not None), None)
    # A streamed reply names its acting requester in the edit that replaces its placeholder.
    askers = [c.get(ACTING_REQUESTER_KEY) for c in (shown, reply.get("content")) if isinstance(c, dict)]
    asker = next((a for a in askers if a is not None), None)
    if requester_ids and isinstance(asker, str) and asker not in requester_ids and asker not in bot_ids:
        return None
    options = prompt.get("options") if isinstance(prompt, dict) else None
    # A question the client shows: text, and an option keyed by the reaction that picks it, not only by number.
    if not (
        isinstance(options, dict)
        and isinstance(text := cast("dict[str, object]", prompt).get("question_text"), str)
        and text
        and any(isinstance(value, str) and not re.fullmatch("[0-9]+", str(key)) for key, value in options.items())
    ):
        return None
    ts = (edit or reply).get("origin_server_ts")
    return ts if isinstance(ts, int) and not isinstance(ts, bool) else None
