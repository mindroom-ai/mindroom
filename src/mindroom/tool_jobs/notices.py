"""Tell a running reply, once each, about its conversation's background jobs that ended, and ask it to collect them."""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from itertools import groupby
from typing import TYPE_CHECKING

from mindroom.delegation.parent_updates import render_parent_handoff, undelivered_updates
from mindroom.hooks.enrichment import render_enrichment_block, render_transient_context
from mindroom.hooks.types import EnrichmentItem
from mindroom.llm.messages import Message, MessageMeta
from mindroom.tool_jobs.conversation import current_conversation, current_ended_jobs
from mindroom.tool_jobs.runtime import describe_job, parent_channel
from mindroom.tool_system.runtime_context import get_tool_runtime_context

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence

    from mindroom.agent_loop.model_loop import AfterToolBatchHook
    from mindroom.tool_jobs.runtime import BackgroundJob


@dataclass
class JobNotices:
    """The job notices one reply has told its model about, across all of its attempts."""

    noticed: set[str] = field(default_factory=set)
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
        lines.append(f"{describe_job(job)} {job.status}{partly}")
    return "\n".join([*lines, notice])


async def _unnoticed_notice(notices: JobNotices) -> list[str]:
    """Describe newly ended jobs and unread child updates, and count both as told."""
    context = get_tool_runtime_context()
    if context is None:
        return []
    jobs = [job for job in await current_ended_jobs() if job.job_id not in notices.noticed]
    notes: list[str] = []
    if jobs:
        notices.noticed.update(job.job_id for job in jobs)
        notes.append(_job_notice_text(jobs, context.current_config.get_prompt("BACKGROUND_JOBS_ENDED_NOTICE")))
    if (current := current_conversation()) is not None:
        runtime, key = current
        for job in await runtime.active_parent_update_jobs(key):
            if updates := undelivered_updates(parent_channel(job)):
                await runtime.acknowledge_parent_updates(job.job_id, updates[-1].seq)
                subagent_id = job.adapter["child"]["subagent_id"]
                heading = f"Running subagent `{subagent_id}`, job {describe_job(job)}:"
                # Keep routine updates together, but give each blocker its own summary unit.
                for _, group in groupby(updates, key=lambda note: note.seq if note.kind == "blocker" else None):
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
    return [job for job in runtime.stopped_by_restart(key) if job.source_event_id == context.membership_turn_id]


async def _turn_start_job_notes(*, skip_cached: bool = False) -> tuple[str, ...]:
    """Describe the conversation's background work as the reply starts, once per reply.

    A later attempt still needs the same notes unless compaction has folded them into history.
    """
    notices = _NOTICES.get()
    if notices is None:
        return ()
    if not notices.started:
        notices.started = True
        # Read before the ended jobs, so a job that ends between the two reads is in one of them.
        continued = _continued_jobs()
        notes = await _unnoticed_notice(notices)
        continued = [job for job in continued if job.job_id not in notices.noticed]
        context = get_tool_runtime_context()
        if continued and context is not None:
            notice = context.current_config.get_prompt("BACKGROUND_JOBS_CONTINUED_NOTICE")
            notes.append(_job_notice_text(continued, notice))
        notices.start_notes = tuple(notes)
        return notices.start_notes
    return () if skip_cached else notices.start_notes


async def turn_start_job_context_messages(*, skip_cached: bool = False) -> tuple[Message, ...]:
    """Return separate turn-start handoffs for background work the reply can pick up."""
    messages = []
    for note in await _turn_start_job_notes(skip_cached=skip_cached):
        item = EnrichmentItem(key="background_jobs", text=note, cache_policy="volatile", persist=False)
        messages.append(
            Message(
                role="user",
                content=render_transient_context((render_enrichment_block([item]),)),
                is_turn_context=True,
                meta=MessageMeta(runtime_event="handoff"),
            ),
        )
    return tuple(messages)


def job_notice_hook(entity_name: str) -> AfterToolBatchHook:
    """Return the loop hook that appends, after each tool batch, the notice of jobs that ended meanwhile.

    The notice goes on the batch's last tool result, and only the answering entity ``entity_name`` hears it: an
    agent, or a configured team's leader, never a member it delegated to; an ad hoc team answers as the agent whose
    account posts its replies, so that member hears it.
    """

    async def after_tool_batch(messages: list[Message], _results: Sequence[Message]) -> None:
        notices = _NOTICES.get()
        context = get_tool_runtime_context()
        if notices is None or context is None or context.recipient != entity_name:
            return
        result = next((message for message in reversed(messages) if message.role == "tool"), None)
        if result is None or not isinstance(result.content, str | None):
            return
        if text := "\n\n".join(await _unnoticed_notice(notices)):
            result.content = f"{result.content}\n\n{text}" if result.content else text

    return after_tool_batch
