"""How a reply finds its jobs, waits for approvals, and carries its turn into a continuation."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from typing import TYPE_CHECKING, Any

from mindroom.dispatch_source import SILENT_SCHEDULE_SOURCE_KIND
from mindroom.reply_lifecycle import SOURCES_PENDING_OUTCOMES, ReplyState
from mindroom.reply_scope import current_span
from mindroom.tool_jobs.control import job_owns_execution
from mindroom.tool_jobs.conversation_key import ConversationKey
from mindroom.tool_jobs.legacy_source_turn import legacy_source_turn
from mindroom.tool_jobs.runtime import SOURCE_TURN_KEY, get_background_runtime
from mindroom.tool_system.runtime_context import get_tool_runtime_context

if TYPE_CHECKING:
    from mindroom.event_journal.replies import ReplyStore
    from mindroom.tool_jobs.runtime import BackgroundJob, ToolJobRuntime
    from mindroom.tool_system.runtime_context import ToolRuntimeContext


_SOURCE_TURN_TEXT = ("automation_origin", "hook_source", "correlation_id", "turn_id")
_SOURCE_TURN_FIELDS = (*_SOURCE_TURN_TEXT, "message_received_depth")
_SOURCE_TURN_DEFAULTS: dict[str, Any] = {**dict.fromkeys(_SOURCE_TURN_TEXT), "message_received_depth": 0}


def _validate_source_turn(payload: object) -> dict[str, Any]:
    if not isinstance(payload, Mapping):
        msg = "Saved source turn must be an object"
        raise ValueError(msg)  # noqa: TRY004 - malformed saved fields share one error contract.
    missing = [name for name in _SOURCE_TURN_FIELDS if name not in payload]
    if missing:
        msg = f"Saved source turn is missing {', '.join(missing)}"
        raise ValueError(msg)

    fields: dict[str, Any] = {}
    for name in _SOURCE_TURN_TEXT:
        value = payload[name]
        if not isinstance(value, str | None):
            msg = f"Saved source turn {name} must be a string or null"
            raise ValueError(msg)  # noqa: TRY004 - malformed saved fields share one error contract.
        fields[name] = value

    depth = payload["message_received_depth"]
    if isinstance(depth, bool) or not isinstance(depth, int) or depth < 0:
        msg = "Saved source turn message_received_depth must be a non-negative integer"
        raise ValueError(msg)
    fields["message_received_depth"] = depth
    return fields


def current_source_turn() -> dict[str, Any] | None:
    """Snapshot the bound turn's provenance for a job that might continue after restart."""
    context = get_tool_runtime_context()
    return None if context is None else {name: getattr(context, name) for name in _SOURCE_TURN_FIELDS}


def restored_job_context(context: ToolRuntimeContext, job: BackgroundJob) -> ToolRuntimeContext:
    """Rebind a rebuilt conversation to the source turn the job continues under."""
    if not isinstance(job.adapter, Mapping):
        msg = "Saved source turn adapter must be an object"
        raise ValueError(msg)  # noqa: TRY004 - malformed saved fields share one error contract.
    fields = (
        _validate_source_turn(job.adapter[SOURCE_TURN_KEY])
        if SOURCE_TURN_KEY in job.adapter
        else _validate_source_turn(_SOURCE_TURN_DEFAULTS | legacy_source_turn(job))
    )
    return replace(context, membership_turn_id=job.source_event_id, source_kind=job.source_kind, **fields)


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
        silent=context.source_kind == SILENT_SCHEDULE_SOURCE_KIND,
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
    context = get_tool_runtime_context()
    current = current_conversation()
    if context is None or current is None:
        return ()
    jobs = await current[0].ended_jobs(current[1])
    span = current_span()
    if span is not None:
        return await unheld_jobs(jobs, span.runtime.store.replies, current_reply_id=span.reply_id)
    return await unheld_jobs(jobs, None if context.membership is None else context.membership.replies)
