"""The conversation a reply's background jobs belong to: the key a reply finds them by, and how long it waits for them."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from typing import TYPE_CHECKING, Any

from mindroom.dispatch_source import SILENT_SCHEDULE_SOURCE_KIND
from mindroom.reply_lifecycle import SOURCES_PENDING_OUTCOMES, ReplyState
from mindroom.reply_scope import current_span
from mindroom.tool_jobs.control import job_owns_execution
from mindroom.tool_jobs.legacy_source_turn import legacy_source_turn
from mindroom.tool_jobs.runtime import SOURCE_TURN_KEY, get_background_runtime
from mindroom.tool_system.runtime_context import get_tool_runtime_context

if TYPE_CHECKING:
    from mindroom.event_journal.replies import ReplyStore
    from mindroom.tool_jobs.runtime import BackgroundJob, ToolJobRuntime
    from mindroom.tool_system.runtime_context import ToolRuntimeContext


@dataclass(frozen=True)
class ConversationKey:
    """The background work of one requester in one conversation, owned by the entity that answers there.

    That entity is an agent, or a team, which owns the work its members started.
    """

    recipient: str
    room_id: str
    thread_id: str | None
    requester_id: str
    # Work a silent schedule started is reported silently, so visible replies never hear of it, and the reverse.
    silent: bool


@dataclass(frozen=True)
class _SourceTurnProvenance:
    automation_origin: str | None = None
    hook_source: str | None = None
    correlation_id: str | None = None
    turn_id: str | None = None
    message_received_depth: int = 0

    def to_payload(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_payload(cls, payload: object) -> _SourceTurnProvenance:
        if not isinstance(payload, dict):
            msg = "Saved source turn must be an object."
            raise ValueError(msg)  # noqa: TRY004 - malformed saved fields share one error contract.

        def text(field: str) -> str | None:
            value = payload.get(field)
            if value is None or isinstance(value, str):
                return value
            msg = f"Saved source turn {field} must be text or null."
            raise ValueError(msg)

        depth = payload.get("message_received_depth", 0)
        if isinstance(depth, bool) or not isinstance(depth, int) or depth < 0:
            msg = "Saved source turn message_received_depth must be a non-negative integer."
            raise ValueError(msg)
        return cls(text("automation_origin"), text("hook_source"), text("correlation_id"), text("turn_id"), depth)


def current_source_turn() -> dict[str, Any] | None:
    """Snapshot the bound turn's provenance for a job that might continue after restart."""
    context = get_tool_runtime_context()
    if context is None:
        return None
    return _SourceTurnProvenance(
        context.automation_origin,
        context.hook_source,
        context.correlation_id,
        context.turn_id,
        context.message_received_depth,
    ).to_payload()


def restored_job_context(context: ToolRuntimeContext, job: BackgroundJob) -> ToolRuntimeContext:
    """Rebind a rebuilt conversation to the source turn the job continues under."""
    payload = job.adapter[SOURCE_TURN_KEY] if SOURCE_TURN_KEY in job.adapter else legacy_source_turn(job)
    turn = _SourceTurnProvenance.from_payload(payload)
    return replace(
        context,
        membership_turn_id=job.source_event_id,
        source_kind=job.source_kind,
        automation_origin=turn.automation_origin,
        hook_source=turn.hook_source,
        correlation_id=turn.correlation_id,
        turn_id=turn.turn_id,
        message_received_depth=turn.message_received_depth,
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
