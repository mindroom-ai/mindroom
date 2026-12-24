"""Tell a running reply, once each, about its conversation's background jobs that ended, and ask it to collect them."""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from itertools import groupby
from typing import TYPE_CHECKING

from mindroom.delegation.lifecycle import running_child_job_turn, running_child_run
from mindroom.delegation.parent_updates import append_result_note, render_parent_handoff, undelivered_updates
from mindroom.delegation.state import child_execution_identity
from mindroom.hooks.enrichment import runtime_enrichment_message
from mindroom.tool_jobs.conversation import current_conversation, current_ended_jobs
from mindroom.tool_jobs.runtime import describe_job, job_visible_to_current_follow_up, parent_channel
from mindroom.tool_system.context_scope import get_tool_runtime_context

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence

    from mindroom.agent_loop.model_loop import AfterToolBatchHook
    from mindroom.llm.messages import Message
    from mindroom.tool_jobs.runtime import BackgroundJob

__all__ = [
    "JobNotices",
    "clear_turn_start_job_notes",
    "has_unnoticed_endings",
    "job_notice_context",
    "job_notice_hook",
    "turn_start_job_context_messages",
    "unnoticed_ended_jobs",
]


def _noticed_jobs() -> set[str]:
    lead = running_child_job_turn()
    return set() if lead is None else lead.noticed_jobs


@dataclass
class JobNotices:
    """The job notices one reply has told its model about, across all of its attempts."""

    noticed: set[str] = field(default_factory=_noticed_jobs)
    # The notes each attempt opens with until a compaction folds them.
    start_notes: tuple[str, ...] = ()
    started: bool = False


_NOTICES: ContextVar[JobNotices | None] = ContextVar("tool_job_notices", default=None)


@contextmanager
def job_notice_context(notices: JobNotices) -> Iterator[None]:
    """Bind one reply's notices for one call or stream pull."""
    token = _NOTICES.set(notices)
    try:
        yield
    finally:
        _NOTICES.reset(token)


def _job_notice_text(jobs: Sequence[BackgroundJob], notice: str) -> str:
    """List each ended job on its own line, followed by what to do about them."""
    lines = []
    for job in jobs:
        # A restart stopped an interrupted job at an unknown point, and it is never run again on its own.
        partly = "; it may have partly run" if job.status == "interrupted" else ""
        child = f" (subagent `{job.adapter['child']['subagent_id']}`)" if job.depth and job.kind == "delegation" else ""
        lines.append(f"{describe_job(job)}{child} {job.status}{partly}")
    return "\n".join([*lines, notice])


def has_unnoticed_endings(jobs: tuple[BackgroundJob, ...]) -> bool:
    """Check whether this model still needs to hear about any of these endings."""
    return (notices := _NOTICES.get()) is not None and any(job.job_id not in notices.noticed for job in jobs)


async def unnoticed_ended_jobs() -> tuple[BackgroundJob, ...]:
    """Return the ended jobs that this reply has yet to tell its model about."""
    if (notices := _NOTICES.get()) is None:
        return ()
    return tuple(job for job in await current_ended_jobs() if job.job_id not in notices.noticed)


async def _unnoticed_notice(notices: JobNotices, *, split_blockers: bool = False) -> list[str]:
    """Describe newly ended jobs and unread child updates, and count both as told."""
    context = get_tool_runtime_context()
    if context is None:
        return []
    jobs = await unnoticed_ended_jobs()
    notes: list[str] = []
    if jobs:
        notices.noticed.update(job.job_id for job in jobs)
        notes.append(_job_notice_text(jobs, context.current_config.get_prompt("BACKGROUND_JOBS_ENDED_NOTICE")))
    if (lead := running_child_job_turn()) is not None:
        runtime = lead.runtime
        active = await runtime.owned_parent_update_jobs(child_execution_identity(lead.child), lead.child.depth)
    elif (current := current_conversation()) is not None:
        runtime, key = current
        active = await runtime.active_parent_update_jobs(key)
    else:
        return notes
    for job in active:
        if not job_visible_to_current_follow_up(job):
            continue
        if updates := undelivered_updates(parent_channel(job)):
            await runtime.acknowledge_parent_updates(job.job_id, updates[-1].seq)
            subagent_id = job.adapter["child"]["subagent_id"]
            heading = f"Running subagent `{subagent_id}`, job {describe_job(job)}:"
            # Give each blocker its own summary unit only for turn-start handoffs.
            for _, group in groupby(
                updates,
                key=lambda note: note.seq if split_blockers and note.kind == "blocker" else None,
            ):
                chunk = tuple(group)
                attachment_ids = [aid for note in chunk for aid in note.attachment_ids]
                notes.append(render_parent_handoff(chunk, attachment_ids, heading=heading))
    return notes


def _continued_jobs() -> list[BackgroundJob]:
    """Return the jobs this turn started that a restart stopped and that MindRoom continues on its own.

    A turn the same restart cut short while its call waited for such a job holds no handle of it: its recovered run
    only says the call was interrupted, so without a note of them the model would start the job's work again.
    """
    current = current_conversation()
    context = get_tool_runtime_context()
    if current is None or context is None or context.membership_turn_id is None:
        return []
    runtime, key = current
    return [
        job
        for job in runtime.stopped_by_restart(key)
        if job.source_event_id == context.membership_turn_id and job_visible_to_current_follow_up(job)
    ]


def clear_turn_start_job_notes() -> None:
    """Drop only the current reply's cached handoffs once their scope fold commits."""
    if (notices := _NOTICES.get()) is not None:
        notices.start_notes = ()


async def turn_start_job_context_messages() -> tuple[Message, ...]:
    """Return separate turn-start handoffs, kept across attempts until folded into history."""
    notices = _NOTICES.get()
    if notices is None:
        return ()
    if not notices.started:
        notices.started = True
        # Read before the ended jobs, so a job that ends between the two reads is in one of them.
        continued = _continued_jobs()
        notes = await _unnoticed_notice(notices, split_blockers=True)
        continued = [job for job in continued if job.job_id not in notices.noticed]
        context = get_tool_runtime_context()
        if continued and context is not None:
            notice = context.current_config.get_prompt("BACKGROUND_JOBS_CONTINUED_NOTICE")
            notes.append(_job_notice_text(continued, notice))
        notices.start_notes = tuple(notes)
    return tuple(runtime_enrichment_message("background_jobs", note, event="handoff") for note in notices.start_notes)


def job_notice_hook(entity_name: str) -> AfterToolBatchHook:
    """Return the loop hook that appends, after each tool batch, the notice of jobs that ended meanwhile.

    The notice goes on the batch's last tool result, and only the answering entity ``entity_name`` hears it: an
    agent, or a configured team's leader, never a member it delegated to; an ad hoc team answers as the agent whose
    account posts its replies, so that member hears it.
    """

    async def after_tool_batch(messages: list[Message], _results: Sequence[Message]) -> None:
        notices = _NOTICES.get()
        context = get_tool_runtime_context()
        if notices is None or context is None:
            return
        if running_child_run() is not None and running_child_job_turn() is None:
            return
        recipient = context.agent_name if running_child_job_turn() is not None else context.recipient
        if recipient != entity_name:
            return
        result = next((message for message in reversed(messages) if message.role == "tool"), None)
        if result is None or not isinstance(result.content, str | None):
            return
        if text := "\n\n".join(await _unnoticed_notice(notices)):
            appended = (
                append_result_note(
                    result.content,
                    text,
                    field="notices",
                    tool_name=result.tool_name,
                    saved_output=result.saved_tool_output,
                )
                if result.content
                else None
            )
            if appended:
                result.content = appended
            else:
                result.append_tool_notice(text)

    return after_tool_batch
