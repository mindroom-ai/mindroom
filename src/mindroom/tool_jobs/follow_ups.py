"""A follow-up turn: background jobs no reply collected start a new reply of their own, as a scheduled turn does."""

from __future__ import annotations

import hashlib
import re
from typing import TYPE_CHECKING

from mindroom.delegation.parent_updates import latest_blocker_seq
from mindroom.dispatch_source import MESSAGE_SOURCE_KIND
from mindroom.event_journal.models import (
    FOLLOW_UP_ID_PREFIX,
    WORKFLOW_CONTROL_FOLLOW_UP_ID_PREFIX,
    EventClass,
    EventKind,
    InboundEvent,
)
from mindroom.hooks.context import MessageEnvelope
from mindroom.message_target import MessageTarget
from mindroom.tool_jobs.conversation_key import ConversationKey
from mindroom.tool_jobs.runtime import job_turn_restrictions, parent_channel
from mindroom.turn_origin import SenderKind, TurnIntent, TurnOrigin, TurnTrust
from mindroom.turn_restrictions import UNATTENDED_TURN_RESTRICTIONS, TurnRestrictions

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Sequence

    from mindroom.event_journal.models import JournalEvent
    from mindroom.tool_jobs.runtime import BackgroundJob, ToolJobRuntime

__all__ = [
    "follow_up_envelope",
    "follow_up_event",
    "follow_up_jobs",
    "follow_up_key",
    "follow_up_turn_restrictions",
    "has_working_jobs_for_reply",
    "held_jobs",
    "held_notice",
    "next_blocker_follow_up_id",
    "next_follow_up_id",
    "workflow_control_follow_up_id",
]

# How many follow-ups run in a row in a conversation without a human message; after that, results wait for one.
_FOLLOW_UP_LIMIT = 20


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def _follow_up_event_id(
    key: ConversationKey,
    jobs: Sequence[BackgroundJob],
    streak: int,
    *,
    blockers: bool = False,
) -> str:
    """Name the follow-up for one set of ended jobs, so admitting it again changes nothing.

    The name ends with ``streak``, how many follow-ups in a row it is, so a job its turn starts can count it from the
    job's own source after the follow-up settled.
    """
    parts = (key.recipient, key.room_id, key.thread_id or "", key.requester_id)
    conversation = "\n".join((*parts, "silent") if key.silent else parts)
    ids = (f"{job.job_id}/{latest_blocker_seq(parent_channel(job))}" if blockers else job.job_id for job in jobs)
    jobs_digest = _digest(",".join(sorted(ids))) + (":blocker" if blockers else "")
    return f"{FOLLOW_UP_ID_PREFIX}{_digest(conversation)}:{jobs_digest}:{streak}"


def next_follow_up_id(key: ConversationKey, jobs: Sequence[BackgroundJob]) -> str:
    """Name the follow-up that reports ``jobs``, one more in a row than the longest chain that started them."""
    return _follow_up_event_id(key, jobs, 1 + max(_follow_up_streak(job.source_event_id) for job in jobs))


def workflow_control_follow_up_id(run_id: str, op_id: str) -> str:
    """Name the one reply source for a live control, regardless of when its handoff is retried."""
    digest = hashlib.sha256(f"{run_id}\n{op_id}".encode()).hexdigest()
    return f"{WORKFLOW_CONTROL_FOLLOW_UP_ID_PREFIX}{digest}:1"


def next_blocker_follow_up_id(key: ConversationKey, jobs: Sequence[BackgroundJob]) -> str:
    """Name the follow-up for these jobs' latest blocker sequences."""
    return _follow_up_event_id(
        key,
        jobs,
        1 + max(_follow_up_streak(job.source_event_id) for job in jobs),
        blockers=True,
    )


def follow_up_turn_restrictions(jobs: Sequence[BackgroundJob]) -> TurnRestrictions:
    """Combine the denials of all jobs a follow-up can report."""
    return TurnRestrictions.combine(job_turn_restrictions(job) for job in jobs)


def follow_up_event(
    key: ConversationKey,
    follow_up_id: str,
    *,
    sender_id: str,
    now_ms: int,
    subagent_update: bool = False,
    workflow_control: str | None = None,
    turn_restrictions: TurnRestrictions | None = None,
) -> InboundEvent:
    """Return a follow-up's journal source, which is not a Matrix event."""
    source: dict[str, object] = {"requester_id": key.requester_id}
    if key.silent:
        source["silent"] = True
    if subagent_update:
        source["subagent_update"] = True
    if workflow_control is not None:
        source["workflow_control"] = workflow_control
    if turn_restrictions is not None and (payload := turn_restrictions.derived().to_dict()) is not None:
        source["turn_restrictions"] = payload
    return InboundEvent(
        event_id=follow_up_id,
        room_id=key.room_id,
        thread_id=key.thread_id,
        kind=EventKind.JOB_FOLLOW_UP,
        event_class=EventClass.ACTIONABLE,
        sender=sender_id,
        origin_server_ts=now_ms,
        source=source,
    )


def follow_up_key(event: JournalEvent, recipient: str) -> ConversationKey:
    """Return the conversation a follow-up admitted for ``recipient`` answers in; only `follow_up_event` writes them."""
    return ConversationKey(
        recipient=recipient,
        room_id=event.room_id,
        thread_id=event.thread_id,
        requester_id=str(event.source["requester_id"]),
        silent=event.source.get("silent") is True,
    )


def _follow_up_streak(source_event_id: str | None) -> int:
    """Return how many follow-ups in a row the turn that started a job ends, which is none for a human message."""
    if source_event_id is None or not source_event_id.startswith(FOLLOW_UP_ID_PREFIX):
        return 0
    return int(source_event_id.rsplit(":", 1)[1])


def follow_up_envelope(
    key: ConversationKey,
    *,
    follow_up_id: str,
    sender_id: str,
    prompt: str,
    requester_entity_name: str | None = None,
) -> MessageEnvelope:
    """Address a follow-up to its conversation, as runtime work on behalf of the jobs' requester."""
    return MessageEnvelope(
        source_event_id=follow_up_id,
        # The follow-up is not a Matrix event, so its new reply replies to nothing.
        target=MessageTarget.resolve(key.room_id, key.thread_id, None),
        body=prompt,
        attachment_ids=(),
        mentioned_agents=(),
        agent_name=key.recipient,
        origin=TurnOrigin(
            transport_sender_id=sender_id,
            requester_id=key.requester_id,
            sender_entity_name=key.recipient,
            requester_entity_name=requester_entity_name,
            sender_kind=SenderKind.MANAGED_ENTITY,
            requester_kind=SenderKind.MANAGED_ENTITY if requester_entity_name is not None else SenderKind.USER,
            intent=TurnIntent.JOB_FOLLOW_UP,
            # A follow-up can collect jobs from different wakes; silence is a property of the bucket.
            source_kind=MESSAGE_SOURCE_KIND,
            silent=key.silent,
            trust=TurnTrust.TRUSTED_INTERNAL,
            automation_origin=TurnIntent.JOB_FOLLOW_UP.value,
            # The runner adds the admitted and live jobs' denials before the turn can read those jobs.
            restrictions=UNATTENDED_TURN_RESTRICTIONS,
        ),
    )


def follow_up_jobs(jobs: Sequence[BackgroundJob]) -> tuple[BackgroundJob, ...]:
    """Return the ended jobs a follow-up reports.

    A cancellation needs no message of its own, and a job a chain of follow-ups at the limit started waits for a
    human message, without holding back the others.
    """
    return tuple(
        job for job in jobs if job.status != "cancelled" and _follow_up_streak(job.source_event_id) < _FOLLOW_UP_LIMIT
    )


async def _has_working_jobs_for_conversation(
    runtime: ToolJobRuntime,
    key: ConversationKey,
    *,
    current_follow_up_id: str | None = None,
    is_follow_up_settled: Callable[[str], Awaitable[bool]] | None = None,
) -> bool:
    """Return whether the conversation stays in Working due to active or pending follow-up jobs.

    Returns False immediately when any matching conversation job awaits human approval so the
    conversation surfaces in Needs You. Returns True when any other non-terminal depth-0 job
    is active, or when unconsumed ended jobs will trigger a new follow-up turn.
    """
    state = await runtime.conversation_working_state(key)
    if state.awaiting_approval:
        return False
    if state.has_active:
        return True
    pending = follow_up_jobs(state.ended_jobs)
    if not pending:
        return False
    follow_up_id = next_follow_up_id(key, pending)
    if follow_up_id == current_follow_up_id:
        return False
    return not (is_follow_up_settled is not None and await is_follow_up_settled(follow_up_id))


async def has_working_jobs_for_reply(
    runtime: ToolJobRuntime | None,
    *,
    agent_name: str,
    target: MessageTarget,
    envelope: MessageEnvelope,
    is_follow_up_settled: Callable[[str], Awaitable[bool]] | None = None,
) -> bool:
    """Return whether a reply's conversation stays in Working due to active or pending follow-up jobs."""
    if runtime is None:
        return False
    key = ConversationKey(
        recipient=agent_name,
        room_id=target.room_id,
        thread_id=target.resolved_thread_id,
        requester_id=envelope.requester_id,
        silent=envelope.origin.silent,
    )
    current_follow_up_id = envelope.source_event_id if envelope.origin.intent is TurnIntent.JOB_FOLLOW_UP else None
    return await _has_working_jobs_for_conversation(
        runtime,
        key,
        current_follow_up_id=current_follow_up_id,
        is_follow_up_settled=is_follow_up_settled,
    )


def held_jobs(jobs: Sequence[BackgroundJob]) -> tuple[BackgroundJob, ...]:
    """Return the ended jobs the limit holds for a human message, which `follow_up_jobs` leaves out."""
    return tuple(
        job for job in jobs if job.status != "cancelled" and _follow_up_streak(job.source_event_id) >= _FOLLOW_UP_LIMIT
    )


_MAX_HELD_NOTICE_JOBS = 5
_SHORT_JOB_ID_LENGTH = 8


def _held_job_label(job: BackgroundJob) -> str:
    child = job.adapter.get("child") if job.kind == "delegation" and isinstance(job.adapter, dict) else None
    title = child.get("title") if isinstance(child, dict) else None
    name = title.strip() if isinstance(title, str) and title.strip() else job.tool_name
    fence = "`" * (max((len(match.group(0)) for match in re.finditer(r"`+", name)), default=0) + 1)
    padded = f" {name} " if name.startswith("`") or name.endswith("`") else name
    return f"{fence}{padded}{fence} ({job.job_id[:_SHORT_JOB_ID_LENGTH]})"


def held_notice(key: ConversationKey, jobs: Sequence[BackgroundJob]) -> tuple[str, str]:
    """Return the transaction ID and markdown of the notice that the limit holds ``jobs``; follow-ups start at streak 1."""
    noun = "job" if len(jobs) == 1 else "jobs"
    labels = ", ".join(_held_job_label(job) for job in jobs[:_MAX_HELD_NOTICE_JOBS])
    if (remaining := len(jobs) - _MAX_HELD_NOTICE_JOBS) > 0:
        labels = f"{labels}, and {remaining} more"
    text = (
        f"⏸️ {len(jobs)} background {noun} finished while I was paused after "
        f"{_FOLLOW_UP_LIMIT} automatic follow-ups in a row without a message from you: "
        f"{labels}. Reply here to let me continue."
    )
    return _follow_up_event_id(key, jobs, 0), text
