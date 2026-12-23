"""A person's cancel of background jobs from a client or a reply's Stop, and the jobs a bot leaves in a room it left."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

from mindroom.event_journal.tool_jobs import TERMINAL_STATUSES
from mindroom.requester_identity import is_managed_entity_id
from mindroom.tool_jobs.instances import get_background_runtime
from mindroom.tool_jobs.runtime import describe_job, is_scope_member_job, is_scope_owned_job, is_workflow_node_job

if TYPE_CHECKING:
    from collections.abc import Callable

    import nio

    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.runtime_protocols import SupportsConfig
    from mindroom.tool_jobs.runtime import BackgroundJob, ToolJobRuntime

__all__ = [
    "JobCancelRequest",
    "cancel_jobs_command",
    "cancel_room_jobs",
    "cancel_stopped_reply_jobs",
    "conversation_jobs",
    "handle_job_cancel_event",
    "jobs_listing",
    "person_may_cancel",
]


@dataclass(frozen=True)
class JobCancelRequest:
    """One job to cancel, or, with no ``job_id``, every job of the thread it was sent in, or of the room outside any."""

    job_id: str | None
    thread_id: str | None


def _parse_job_cancel(content: Mapping[str, object]) -> JobCancelRequest | None:
    """Read a cancel event's content: ``{"job_id": ...}`` or ``{"all": true}``, in the thread it relates to."""
    relation = content.get("m.relates_to")
    thread_id = None
    if isinstance(relation, Mapping) and cast("Mapping[str, object]", relation).get("rel_type") == "m.thread":
        event_id = cast("Mapping[str, object]", relation).get("event_id")
        thread_id = event_id if isinstance(event_id, str) else None
    job_id = content.get("job_id")
    if isinstance(job_id, str) and job_id:
        return JobCancelRequest(job_id=job_id, thread_id=thread_id)
    if content.get("all") is True:
        return JobCancelRequest(job_id=None, thread_id=thread_id)
    return None


def person_may_cancel(
    sender_id: str,
    *,
    config: Config,
    runtime_paths: RuntimePaths,
    may_talk: Callable[[str], bool],
) -> bool:
    """Return whether a sender may stop an entity's work here: a person who may talk to it, as with 🛑, never an agent."""
    return not is_managed_entity_id(sender_id, config, runtime_paths) and may_talk(sender_id)


def _live_jobs(runtime: ToolJobRuntime, *, agent_name: str, room_id: str) -> list[BackgroundJob]:
    return [
        job
        for job in runtime.retained_jobs()
        if job.status not in TERMINAL_STATUSES and job.owner.recipient == agent_name and job.owner.room_id == room_id
    ]


async def handle_job_cancel_event(
    room: nio.MatrixRoom,
    event: nio.UnknownEvent,
    *,
    agent_name: str,
    runtime: SupportsConfig,
    runtime_paths: RuntimePaths,
    may_talk: Callable[[str, str], bool],
) -> None:
    """Cancel the agent's live jobs a client's cancel event names in a room, when its sender may talk to the agent.

    ``may_talk(sender_id, room_id)`` is the agent's reply policy, read with the live config like the sender check.
    """
    jobs = get_background_runtime(runtime_paths)
    sender = event.source.get("sender")
    content = event.source.get("content")
    if jobs is None or not isinstance(sender, str) or not isinstance(content, Mapping):
        return
    request = _parse_job_cancel(cast("Mapping[str, object]", content))
    if request is None or not person_may_cancel(
        sender,
        config=runtime.config,
        runtime_paths=runtime_paths,
        may_talk=lambda sender_id: may_talk(sender_id, room.room_id),
    ):
        return
    live = _live_jobs(jobs, agent_name=agent_name, room_id=room.room_id)
    if request.job_id is None:
        targets = [job for job in live if request.thread_id in {None, job.owner.resolved_thread_id}]
    else:
        targets = [job for job in live if job.job_id == request.job_id]
    for job in targets:
        await jobs.request_cancel(job.job_id)


async def cancel_room_jobs(runtime: ToolJobRuntime, *, agent_name: str, room_id: str) -> None:
    """Cancel every live job of an agent in a room it left, where nobody can see or cancel them any more."""
    for job in _live_jobs(runtime, agent_name=agent_name, room_id=room_id):
        await runtime.request_cancel(job.job_id)


async def cancel_stopped_reply_jobs(runtime_paths: RuntimePaths, reply_id: str) -> None:
    """Cancel the jobs a stopped reply started that still await approval, so a later approval runs nothing."""
    runtime = get_background_runtime(runtime_paths)
    if runtime is not None:
        await runtime.cancel_stopped_reply(reply_id)


def conversation_jobs(runtime: ToolJobRuntime, *, room_id: str, thread_id: str | None) -> list[BackgroundJob]:
    """List the live public jobs in one thread, or the whole room for ``None``, oldest first."""
    return _conversation_jobs(runtime, room_id=room_id, thread_id=thread_id, include_members=False)


def _conversation_jobs(
    runtime: ToolJobRuntime,
    *,
    room_id: str,
    thread_id: str | None,
    include_members: bool,
) -> list[BackgroundJob]:
    return sorted(
        (
            job
            for job in runtime.retained_jobs()
            if job.status not in TERMINAL_STATUSES
            and not (is_workflow_node_job(job) if include_members else is_scope_owned_job(job))
            and job.owner.room_id == room_id
            and thread_id in {None, job.owner.resolved_thread_id}
        ),
        key=lambda job: (job.created_at, job.job_id),
    )


# How a person reads each state of a live job.
_LIVE_STATUS_TEXT = {"running": "running", "awaiting_approval": "waiting for approval", "cancel_requested": "stopping"}


def jobs_listing(jobs: list[BackgroundJob]) -> str:
    """Describe a conversation's live jobs for a chat reply."""
    if not jobs:
        return "No background jobs are running here."
    lines = [
        f"- {describe_job(job, short=True)} {_LIVE_STATUS_TEXT[job.status]}"
        f"{' [service]' if job.is_service else ''}, by {job.owner.recipient}"
        for job in jobs
    ]
    stop = "Stop one with `/cancel_job <id>`, or all of them with `/cancel_job all`."
    return "Background jobs running here:\n" + "\n".join(lines) + "\n\n" + stop


async def cancel_jobs_command(
    runtime: ToolJobRuntime,
    *,
    room_id: str,
    request: JobCancelRequest,
    may_cancel: Callable[[BackgroundJob], bool],
) -> str:
    """Cancel the jobs a chat command names that its sender may stop, and describe what it cancelled."""
    prefix = request.job_id
    if prefix is None:
        targets = _conversation_jobs(runtime, room_id=room_id, thread_id=request.thread_id, include_members=True)
    else:
        # A job ID, or any start of one, names one job, wherever in the room it runs.
        targets = [
            job for job in conversation_jobs(runtime, room_id=room_id, thread_id=None) if job.job_id.startswith(prefix)
        ]
        if len(targets) > 1:
            return "That ID matches several background jobs here; use more of it."
    allowed = [job for job in targets if may_cancel(job)]
    if not allowed:
        if prefix is None:
            return "No background jobs to cancel here."
        return "No running background job here has that ID; `/jobs` lists them."
    for job in allowed:
        await runtime.request_cancel(job.job_id)
    described = [describe_job(job, short=True) for job in allowed if not is_scope_member_job(job)]
    if len(described) != len(allowed):
        described.append("coordination work")
    return "Cancelling " + ", ".join(described) + "."
