"""Tell a reply about ended jobs during its work and offer one chance to wait for running jobs before it ends."""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from itertools import groupby
from typing import TYPE_CHECKING

from mindroom.agent_loop.model_loop import ContinueText, PassText
from mindroom.ai_runtime import has_waiting_human_messages
from mindroom.custom_tools.job import is_job_function
from mindroom.delegation.parent_updates import render_parent_handoff, undelivered_updates
from mindroom.hooks.enrichment import continuation_notice_message, runtime_enrichment_message
from mindroom.reply_scope import current_span
from mindroom.tool_jobs.conversation import current_conversation, current_ended_jobs, unheld_jobs
from mindroom.tool_jobs.runtime import describe_job, job_visible_to_current_follow_up, parent_channel
from mindroom.tool_system.context_scope import get_tool_runtime_context
from mindroom.turn_origin import TurnIntent

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence

    from mindroom.agent_loop.model_loop import AfterToolBatchHook, ContinueAfterTextHook, LoopState, TextContinuation
    from mindroom.llm.messages import Message
    from mindroom.llm.provider import TurnCompleted
    from mindroom.tool_jobs.runtime import BackgroundJob

__all__ = [
    "JobNotices",
    "clear_turn_start_job_notes",
    "job_notice_context",
    "job_notice_hook",
    "running_job_continuation_hook",
    "turn_start_job_context_messages",
]


@dataclass
class JobNotices:
    """The job notices one reply has told its model about, across all of its attempts."""

    noticed: set[str] = field(default_factory=set)
    # The notes each attempt opens with until a compaction folds them.
    start_notes: tuple[str, ...] = ()
    started: bool = False
    nudged_to_wait: bool = False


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


async def _unnoticed_notice(notices: JobNotices, *, split_blockers: bool = False) -> list[str]:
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


def running_job_continuation_hook(entity_name: str) -> ContinueAfterTextHook:
    """Let the answering model wait for its jobs instead of ending, once per reply."""

    async def continue_after_text(state: LoopState, turn: TurnCompleted) -> TextContinuation:
        notices, context = _NOTICES.get(), get_tool_runtime_context()
        if (
            notices is None
            or notices.nudged_to_wait
            or context is None
            or context.silent
            or context.recipient != entity_name
            or not state.can_fit_requests(2)  # One request to call job(wait), one to read its result.
            or not state.has_tool_budget
            or turn.stop_reason not in (None, "end")
            or not turn.message.get_content_string().strip()
        ):
            return PassText()
        function = state.offered.functions.get("job")
        if function is None or not is_job_function(function) or (current := current_conversation()) is None:
            return PassText()
        follow_up = context.automation_origin == TurnIntent.JOB_FOLLOW_UP.value
        span = current_span()
        if span is None:
            return PassText()
        runtime, key = current
        reply_id = None if follow_up else span.reply_id
        jobs = await runtime.waitable_running_jobs(key, context.execution_identity, reply_id=reply_id)
        if follow_up:
            jobs = await unheld_jobs(jobs, span.runtime.store.replies, current_reply_id=span.reply_id)
        # A new wait misses blockers already present when it starts. Let the normal follow-up deliver them instead.
        if not jobs or any(job_visible_to_current_follow_up(job) for job in await runtime.active_blocker_jobs(key)):
            return PassText()
        # Even messages that the queue policy lets wait should take precedence over this optional continuation.
        if has_waiting_human_messages():
            return PassText()
        text = context.current_config.render_prompt(
            "BACKGROUND_JOBS_STILL_RUNNING_NOTICE",
            count=len(jobs),
            jobs="\n".join(map(describe_job, jobs)),
        )
        notices.nudged_to_wait = True
        return ContinueText(continuation_notice_message(text))

    return continue_after_text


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
