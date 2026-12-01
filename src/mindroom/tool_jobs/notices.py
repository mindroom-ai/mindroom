"""Tell a running reply, once each, about its conversation's background jobs that ended, and ask it to collect them."""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from mindroom.agent_loop.model_loop import SendRequest
from mindroom.delegation.parent_updates import render_parent_handoff, undelivered_updates
from mindroom.history.summary_message import is_compaction_summary
from mindroom.hooks.enrichment import render_turn_context_blocks
from mindroom.hooks.types import EnrichmentItem
from mindroom.llm.messages import Message, is_queued_notice_message
from mindroom.tool_jobs.conversation import current_conversation, current_ended_jobs
from mindroom.tool_jobs.runtime import describe_job, parent_channel
from mindroom.tool_system.runtime_context import get_tool_runtime_context

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence

    from mindroom.agent_loop.model_loop import BeforeRequestHook, LoopState
    from mindroom.tool_jobs.runtime import BackgroundJob


@dataclass
class JobNotices:
    """The ended jobs one reply has told its model about, across all of its attempts."""

    noticed: set[str] = field(default_factory=set)
    # The note every attempt of the reply opens with, once the first attempt has looked.
    start_note: str | None = None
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


async def _unnoticed_notice(notices: JobNotices) -> str | None:
    """Describe this reply's ended jobs it was not told about yet, and count them as told."""
    context = get_tool_runtime_context()
    if context is None:
        return None
    jobs = [job for job in await current_ended_jobs() if job.job_id not in notices.noticed]
    notes = []
    if jobs:
        notices.noticed.update(job.job_id for job in jobs)
        notes.append(_job_notice_text(jobs, context.current_config.get_prompt("BACKGROUND_JOBS_ENDED_NOTICE")))
    if (current := current_conversation()) is not None:
        runtime, key = current
        for job in await runtime.active_parent_update_jobs(key):
            if updates := undelivered_updates(parent_channel(job)):
                await runtime.acknowledge_parent_updates(job.job_id, updates[-1].seq)
                subagent_id = job.adapter["child"]["subagent_id"]
                notes.append(
                    render_parent_handoff(
                        updates,
                        [aid for note in updates for aid in note.attachment_ids],
                        heading=f"Running subagent `{subagent_id}`, job {describe_job(job)}:",
                    ),
                )
    return "\n\n".join(notes) or None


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


async def _turn_start_job_note() -> str | None:
    """Describe the conversation's jobs that ended before this reply, once per reply.

    Every attempt of the reply asks again and gets the same note, since no later attempt replays an earlier one's
    turn context.
    """
    notices = _NOTICES.get()
    if notices is None:
        return None
    if not notices.started:
        notices.started = True
        # Read before the ended jobs, so a job that ends between the two reads is in one of them.
        continued = _continued_jobs()
        notes = [await _unnoticed_notice(notices)]
        continued = [job for job in continued if job.job_id not in notices.noticed]
        context = get_tool_runtime_context()
        if continued and context is not None:
            notice = context.current_config.get_prompt("BACKGROUND_JOBS_CONTINUED_NOTICE")
            notes.append(_job_notice_text(continued, notice))
        notices.start_note = "\n\n".join(note for note in notes if note is not None) or None
    return notices.start_note


async def append_turn_start_job_note(items: Sequence[EnrichmentItem]) -> tuple[EnrichmentItem, ...]:
    """Add the turn-start job note to the reply's turn context, when jobs ended before it."""
    note = await _turn_start_job_note()
    if note is None:
        return tuple(items)
    return (*items, EnrichmentItem(key="background_jobs", text=note, cache_policy="volatile", persist=False))


def _trailing_tool_result(messages: Sequence[Message]) -> Message | None:
    """Find the last text result still available for continuing the current tool batch."""
    for message in reversed(messages):
        if message.role == "assistant" or message.from_history or is_compaction_summary(message):
            break
        if message.role == "tool" and isinstance(message.content, str | None):
            return message
    return None


def job_notice_hook(entity_name: str) -> BeforeRequestHook:
    """Deliver new job notices after compaction so an unseen notice cannot be folded with its tool batch.

    Only the answering entity hears the notice: an agent, a configured team's leader, or the member whose
    account posts an ad hoc team's replies. Prefer a trailing tool result to preserve provider continuations.
    """

    async def before_request(state: LoopState) -> SendRequest:
        if state.request_index == 0 and not state.record.tools:
            return SendRequest()  # The turn-start enrichment owns fresh turns' opening notices.
        notices = _NOTICES.get()
        context = get_tool_runtime_context()
        if notices is None or context is None or context.recipient != entity_name:
            return SendRequest()
        text = await _unnoticed_notice(notices)
        if text is None:
            return SendRequest()
        messages = state.messages
        if (result := _trailing_tool_result(messages)) is not None:
            result.content = f"{result.content}\n\n{text}" if result.content else text
        else:
            _, volatile = render_turn_context_blocks(
                (EnrichmentItem(key="background_jobs", text=text, cache_policy="volatile", persist=False),),
            )
            index = len(messages)
            while index and is_queued_notice_message(messages[index - 1]):
                index -= 1
            messages.insert(index, Message(role="user", content=volatile, is_turn_context=True))
        return SendRequest()

    return before_request
