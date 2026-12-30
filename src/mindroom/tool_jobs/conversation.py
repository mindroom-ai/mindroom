"""How a reply finds its jobs, waits for approvals, and carries its turn into a continuation."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from typing import TYPE_CHECKING, Any

from mindroom.delegation.lifecycle import running_child_job_turn
from mindroom.delegation.state import child_execution_identity
from mindroom.dispatch_source import is_automation_source_kind
from mindroom.event_journal.tool_jobs import SOURCE_TURN_FIELDS, SOURCE_TURN_KEY, validate_source_turn
from mindroom.reply_lifecycle import SOURCES_PENDING_OUTCOMES, ReplyState
from mindroom.reply_scope import current_span
from mindroom.tool_jobs.control import job_owns_execution
from mindroom.tool_jobs.conversation_key import ConversationKey
from mindroom.tool_jobs.detached import current_detached_job_turn
from mindroom.tool_jobs.instances import get_background_runtime
from mindroom.tool_jobs.legacy_source_turn import legacy_source_turn
from mindroom.tool_jobs.runtime import (
    job_turn_restrictions,
    job_visible_to_current_follow_up,
)
from mindroom.tool_system.context_scope import get_detached_requester_context, get_tool_runtime_context
from mindroom.tool_system.runtime_context import current_execution_identity, with_derived_turn_restrictions
from mindroom.turn_origin import TurnIntent
from mindroom.turn_restrictions import UNATTENDED_TURN_RESTRICTIONS, TurnRestrictions

if TYPE_CHECKING:
    from mindroom.event_journal.replies import ReplyStore
    from mindroom.tool_jobs.runtime import BackgroundJob, ToolJobRuntime
    from mindroom.tool_system.runtime_context import ToolRuntimeContext

__all__ = [
    "current_approval_wait_timeout",
    "current_conversation",
    "current_ended_jobs",
    "current_source_turn",
    "restored_job_context",
    "unheld_jobs",
]


def current_source_turn() -> dict[str, Any] | None:
    """Snapshot the bound turn's provenance for job continuations and follow-ups."""
    context = get_tool_runtime_context()
    return None if context is None else {name: getattr(context, name) for name in SOURCE_TURN_FIELDS}


def restored_job_context(context: ToolRuntimeContext, job: BackgroundJob) -> ToolRuntimeContext:
    """Rebind a rebuilt conversation to the source turn the job continues under."""
    if not isinstance(job.adapter, Mapping):
        msg = "Saved source turn adapter must be an object"
        raise ValueError(msg)  # noqa: TRY004 - malformed saved fields share one error contract.
    fields = (
        validate_source_turn(job.adapter[SOURCE_TURN_KEY])
        if SOURCE_TURN_KEY in job.adapter
        else validate_source_turn(legacy_source_turn(job), allow_missing=True)
    )
    restrictions = job_turn_restrictions(job)
    automation_origin = fields["automation_origin"]
    if (
        is_automation_source_kind(job.source_kind)
        or is_automation_source_kind(automation_origin)
        or automation_origin == TurnIntent.JOB_FOLLOW_UP.value
    ):
        restrictions = TurnRestrictions.combine((restrictions, UNATTENDED_TURN_RESTRICTIONS))
    return with_derived_turn_restrictions(
        replace(
            context,
            membership_turn_id=job.source_event_id,
            source_kind=job.source_kind,
            silent=job.silent,
            **fields,
        ),
        restrictions,
    )


def current_approval_wait_timeout() -> float | None:
    """Return how long the reply running now waits for a job's human decision before it goes on without it."""
    context = get_tool_runtime_context()
    return None if context is None else context.current_config.background_tool_jobs.approval_wait_timeout


def current_conversation() -> tuple[ToolJobRuntime, ConversationKey] | None:
    """Return the runtime and key of the reply running now; a job's own run has no conversation here."""
    context = get_tool_runtime_context()
    if context is None or job_owns_execution():
        return None
    runtime = get_background_runtime(context.runtime_paths)
    if runtime is None:
        return None
    return runtime, ConversationKey(
        recipient=context.recipient,
        room_id=context.room_id,
        thread_id=context.resolved_thread_id,
        requester_id=context.requester_id,
        silent=context.silent,
    )


async def _reply_holds_jobs(replies: ReplyStore, reply_id: str) -> bool:
    reply = await replies.load(reply_id)
    if reply is None or reply.state is not ReplyState.ACTIVE:
        return False
    if reply.current_span_id is not None:
        return True
    last = await replies.span(reply.last_span_id)
    return last is not None and last.outcome in SOURCES_PENDING_OUTCOMES


async def unheld_jobs(
    jobs: tuple[BackgroundJob, ...],
    replies: ReplyStore | None,
    *,
    current_reply_id: str | None = None,
    holds: dict[str, bool] | None = None,
) -> tuple[BackgroundJob, ...]:
    """Leave ended jobs with their open reply, reading each parent once per pass (or conversation)."""
    if replies is None:
        return jobs
    holds = {} if holds is None else holds
    visible = []
    for job in jobs:
        if (reply_id := job.reply_id) is not None and reply_id != current_reply_id:
            if reply_id not in holds:
                holds[reply_id] = await _reply_holds_jobs(replies, reply_id)
            if holds[reply_id]:
                continue
        visible.append(job)
    return tuple(visible)


async def current_ended_jobs() -> tuple[BackgroundJob, ...]:
    """Return ended jobs this turn can announce or batch-collect, including its own."""
    if (lead := running_child_job_turn()) is not None:
        return await lead.runtime.ended_for_owner(child_execution_identity(lead.child), lead.child.depth)
    if (authority := get_detached_requester_context()) is not None and (
        turn := current_detached_job_turn(authority.runtime_paths, current_execution_identity(), depth=0)
    ) is not None:
        runtime = turn.session.runtime
        return () if runtime is None else await runtime.ended_for_owner(turn.session.lead)
    context = get_tool_runtime_context()
    current = current_conversation()
    if context is None or current is None:
        return ()
    jobs = tuple(job for job in await current[0].ended_jobs(current[1]) if job_visible_to_current_follow_up(job))
    span = current_span()
    if span is not None:
        return await unheld_jobs(jobs, span.runtime.store.replies, current_reply_id=span.reply_id)
    return await unheld_jobs(jobs, None if context.membership is None else context.membership.replies)
