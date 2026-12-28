"""The in-memory side of one span: its handle, its presentation, and its claim and exits.

A span is one executor's claim on a durable reply. The handle
lives in a context variable for the task that runs the span, so the attempt
task, the streamer's tasks, and the delivery gateway all see the same span
without threading it through every call. The reply record is the durable
owner; the handle only caches what the span last committed, so it can render
payloads for the revision it knows and learn when a Stop changed it.
"""

from __future__ import annotations

import asyncio
import json
import time
from contextlib import asynccontextmanager, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from enum import Enum
from typing import TYPE_CHECKING, Literal
from uuid import uuid4

from mindroom import reply_lifecycle as rl
from mindroom.background_tasks import run_coroutine_until_complete
from mindroom.constants import DEFAULT_TOOL_TRACE_PREVIEW_LIMITS
from mindroom.event_journal.replies import (
    AppliedTransition,
    ApprovalEnded,
    Decide,
    ReplyCreation,
    ReplyStopped,
    SourcesSettled,
    WakeApproval,
)
from mindroom.final_delivery import Cancelled, Completed, Failed, FailureCause
from mindroom.history.reply_compactions import ReplyCompactions
from mindroom.logging_config import get_logger
from mindroom.redaction import redact_sensitive_text
from mindroom.reply_ai_run_progress import ReplyAiRunProgress
from mindroom.reply_lifecycle import NoteKind
from mindroom.reply_presentation import (
    AGENT_PLACEHOLDER,
    Presentation,
    ProgressPermission,
    Segment,
    after_restart,
    continued_by,
    decode_presentation,
    encode_presentation,
    format_error_note,
    note_segment,
    pending_span_ids,
    render_body,
    with_answer,
)
from mindroom.response_sources import ResponseSources
from mindroom.stop import SpanRegistry
from mindroom.tool_system.call_record import format_recorded_tool_call, recording_tool_calls, tool_call_summary_only
from mindroom.tool_system.context_scope import current_tool_call
from mindroom.tool_system.events import (
    ToolTraceEntry,
    deserialize_tool_trace,
    serialize_tool_trace,
)
from mindroom.turn_restrictions import UNRESTRICTED

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable, Iterable, Iterator, Mapping, Sequence

    from mindroom.cancellation import CancelSource
    from mindroom.constants import ToolTracePreviewLimits
    from mindroom.event_journal.approval_continuations import ApprovalContinuation
    from mindroom.event_journal.matrix_delivery import ReplyRowEnqueuer
    from mindroom.event_journal.replies import PostCommitEffect, ReplyStore
    from mindroom.event_journal.store import PrincipalStore
    from mindroom.final_delivery import TurnEnding
    from mindroom.llm.events import ToolCompleted
    from mindroom.message_target import ResponseLifecycleKey
    from mindroom.turn_restrictions import TurnRestrictions

__all__ = [
    "ClaimRefused",
    "ReplyRuntime",
    "ReplyWrite",
    "ReplyWriteRefusedError",
    "SpanHandle",
    "SpanSlot",
    "approval_note_write",
    "current_reply_event_id",
    "current_slot",
    "current_span",
    "current_span_stopped",
    "initial_write",
    "interrupted_end",
    "owed_note_write",
    "pause_decision",
    "pause_write",
    "recorded_pending_tool_calls",
    "release_decision",
    "replaced_for_config_change",
    "suppress_decision",
    "terminal_source_decision",
    "terminal_write",
]


@dataclass
class SpanHandle:
    """One running span, as the task that executes it knows it."""

    runtime: ReplyRuntime
    span: rl.Span
    # The reply as this span last committed or read it.
    reply: rl.Reply
    # What earlier spans left above this span's answer.
    base: Presentation
    # The span's last direct progress edit that Matrix accepted and no durable
    # write has recorded yet.
    unconfirmed_progress: rl.ProgressConfirmation | None = None
    # Set once the reply shows an event in the room, which the span's Stop button goes on.
    reply_shown: asyncio.Event = field(default_factory=asyncio.Event, repr=False, compare=False)
    # Whether a background task is currently deciding and showing this span's Stop button.
    stop_button_in_flight: bool = False
    # The automatic compactions this span's answer ran, which every write of it carries, its terminal note included.
    compactions: ReplyCompactions = field(default_factory=ReplyCompactions, repr=False, compare=False)
    # The active model payload this span's writes carry until settled run metadata replaces it.
    reply_model: dict[str, str] | None = None
    # Live provisional, status-less io.mindroom.ai_run progress for this span's writes.
    ai_run_progress: ReplyAiRunProgress = field(default_factory=ReplyAiRunProgress, repr=False, compare=False)

    silent_schedule: dict[str, str] | None = None
    goal_effect: Callable[[TurnEnding], rl.SettleGoal | None] | None = None
    replayed_approval: bool = False

    def __post_init__(self) -> None:
        """Know from the start whether the claimed reply already shows an event."""
        self.note_reply(self.reply)
        if self.reply_model is not None:
            self.ai_run_progress.set_model(self.reply_model)

    async def record_shell_handoffs(self, handoffs: Sequence[ToolCompleted]) -> None:
        """Save presentation-only closures before a shell's foreground call returns its handle."""
        # The pending snapshot owns the arguments and position. Older readers must see an interrupted call,
        # not a successful execution, so only this journal record carries the handoff on a started entry.
        entries = tuple(
            ToolTraceEntry(
                "tool_call_started",
                event.call.tool_name,
                tool_call_id=event.call.tool_call_id,
                background_job_id=event.call.background_job_id,
                parent_bash_call_id=None if event.origin is None else event.origin.parent_bash_call_id,
                toolkit_name=None if event.origin is None else event.origin.toolkit_name,
            )
            for event in handoffs
        )
        try:
            await self.runtime.store.replies.record_tool_calls(
                span_id=self.span_id,
                calls=tuple(
                    (_new_id(), json.dumps(entry)) for entry in serialize_tool_trace(entries, include_internal=True)
                ),
                now_ns=time.time_ns(),
            )
        except Exception:
            # A journal failure must not turn a live shell job into an apparent execution failure.
            logger.warning("shell_handoff_not_recorded", span_id=self.span_id, exc_info=True)

    def with_goal(self, decide: Decide, ending: TurnEnding) -> Decide:
        """Snapshot the turn before crossing into the journal worker, and settle only on a winning exit."""
        if self.goal_effect is None or (effect := self.goal_effect(ending)) is None:
            return decide

        def settle(reply: rl.Reply, span: rl.Span) -> rl.Transition:
            transition = decide(reply, span)
            if not transition.applied or reply.unapplied_stop:
                return transition
            return replace(transition, effects=(*transition.effects, effect))

        return settle

    def set_reply_model(self, model: Mapping[str, str] | None) -> None:
        """Record the active model payload on this span and its provisional progress."""
        self.reply_model = dict(model) if model is not None else None
        self.ai_run_progress.set_model(self.reply_model)

    @property
    def exited(self) -> bool:
        """Return whether a committed transition ended the span, as this task knows it."""
        return self.span.ended

    @property
    def span_id(self) -> str:
        """Return the span's identity."""
        return self.span.span_id

    @property
    def reply_id(self) -> str:
        """Return the reply this span writes."""
        return self.reply.reply_id

    def stopped(self) -> bool:
        """Return whether a Stop reached this span, whose calls then start no background job."""
        return self.runtime.spans.stopped(self.span_id)

    def register(self, task: asyncio.Task[object]) -> None:
        """Register the active task executing this reply span."""
        self.runtime.spans.register(self.span_id, task)

    def note_reply(self, reply: rl.Reply) -> None:
        """Remember the reply as last committed or read."""
        self.reply = reply
        if reply.event_id is not None:
            self.reply_shown.set()

    def note(self, applied: AppliedTransition) -> None:
        """Remember what a committed transition left, for later renders."""
        transition = applied.transition
        if transition.reply is not None and transition.reply.reply_id == self.reply.reply_id:
            self.note_reply(transition.reply)
        for span in transition.spans:
            if span.span_id == self.span.span_id:
                self.span = span
        if transition.applied and (transition.row is not None or self.span.ended):
            # A durable write recorded the last progress edit's confirmation.
            self.unconfirmed_progress = None

    def can_retire_progress(self, reply: rl.Reply | None = None) -> bool:
        """Whether this span can retire the recorded display without removing an answer or approval."""
        reply = self.reply if reply is None else reply
        if (
            self.replayed_approval
            or reply.approval_id is not None
            or self.span.kind not in {rl.SpanKind.TURN, rl.SpanKind.REPLAY}
        ):
            return False
        canonical = decode_presentation(reply.presentation)
        shown = decode_presentation(reply.possibly_shown) if reply.possibly_shown is not None else canonical
        if canonical.trailing_note is not None or shown.trailing_note is not None:
            return False
        return all(segment.kind == "progress" or segment.note is rl.NoteKind.RESTART for segment in shown.segments)

    def stopped_work(self) -> tuple[Segment, ...]:
        """Return the retained answers a replay continues below, not its restart notes."""
        if self.span.kind is not rl.SpanKind.REPLAY:
            return ()
        return tuple(segment for segment in self.base.segments if segment.kind != "note")

    def presentation(
        self,
        text: str,
        tool_trace: tuple[ToolTraceEntry, ...],
        *,
        team_state: Mapping[str, object] | None = None,
        trailing_note: Segment | None = None,
    ) -> Presentation:
        """Return the whole reply as it would show with this span's answer so far."""
        answer = Segment(kind="answer", text=text, span_id=self.span_id, tool_trace=tool_trace, team_state=team_state)
        presentation = with_answer(self.base, answer)
        return self.with_live_ai_run(replace(presentation, trailing_note=trailing_note))

    def with_live_ai_run(self, presentation: Presentation) -> Presentation:
        """Overlay the active span's run metadata, or keep what's already shown."""
        ai_run = self.ai_run_progress.payload(fallback_model=self.reply_model)
        return replace(presentation, ai_run=ai_run) if ai_run is not None else presentation


@dataclass
class SpanSlot:
    """The scope's holder for the span its claim opens; shared with child tasks."""

    handle: SpanHandle | None = None


_current_slot: ContextVar[SpanSlot | None] = ContextVar("mindroom_reply_span", default=None)


def current_span() -> SpanHandle | None:
    """Return the span the current task executes, if any."""
    slot = _current_slot.get()
    return None if slot is None else slot.handle


def current_reply_event_id() -> str | None:
    """Return the event the current span's reply shows, if any."""
    handle = current_span()
    return None if handle is None else handle.reply.event_id


def current_span_stopped() -> bool:
    """Return whether a Stop of its user reached the span the current task executes."""
    handle = current_span()
    return handle is not None and handle.stopped()


def current_slot() -> SpanSlot | None:
    """Return the slot of the span scope the current task runs in, if any."""
    return _current_slot.get()


logger = get_logger(__name__)

# A span that ended this way left its turn to a later span, which its tool calls may already have served.
_INTERRUPTED_OUTCOMES = rl.RESTART_INTERRUPTED_OUTCOMES | {rl.SpanOutcome.PAUSED, rl.SpanOutcome.SUPERSEDED}


def _entry_json(entry: ToolTraceEntry) -> str:
    """Return one tool call as the reply records store it, with whether it failed."""
    call = current_tool_call()
    if call is not None and call.function.name == entry.tool_name and not tool_call_summary_only():
        # Keep the presentation identity in the payload, independently of the unique journal row ID.
        entry = replace(entry, tool_call_id=call.context.call_id)
    (encoded,) = serialize_tool_trace((entry,), include_internal=True)
    return json.dumps(encoded)


def _deserialize_recorded_calls(entries: Sequence[str]) -> list[ToolTraceEntry]:
    """Restore journal-only handoffs as neutral closures without relaxing the public trace format."""
    events = [json.loads(entry) for entry in entries]
    for event in events:
        if event.get("type") == "tool_call_started" and event.get("background_job_id") is not None:
            event["type"] = "tool_call_completed"
    return deserialize_tool_trace(events)


async def recorded_pending_tool_calls(
    store: ReplyStore,
    reply_id: str,
    shown: Presentation,
    *,
    spans: Sequence[rl.Span] | None = None,
    unapproved: Mapping[tuple[str, str], str] | None = None,
) -> dict[str, tuple[ToolTraceEntry, ...]]:
    """Read pending cards' outcomes across the spans that share each shown segment."""
    span_ids = pending_span_ids(shown)
    if not span_ids:
        return {}
    reply_spans = tuple(spans) if spans is not None else await store.spans(reply_id)
    groups = _attempt_span_groups(reply_spans)
    pending_groups = {span_id: tuple(groups[span_id]) if span_id in groups else (span_id,) for span_id in span_ids}
    query_span_ids = tuple(dict.fromkeys(member for group_ids in pending_groups.values() for member in group_ids))
    recorded = {
        span_id: _deserialize_recorded_calls(entries)
        for span_id, entries in (await store.tool_calls_by_span(query_span_ids)).items()
    }
    refusals = tuple(
        ToolTraceEntry("tool_call_completed", name, result_preview=reason, tool_call_id=call_id, is_error=True)
        for (call_id, name), reason in (unapproved or {}).items()
    )
    return {
        span_id: (*refusals, *(entry for member in group_ids for entry in recorded.get(member, ())))
        for span_id, group_ids in pending_groups.items()
    }


def _attempt_span_groups(spans: Sequence[rl.Span]) -> dict[str, list[str]]:
    """Index each span by its attempt: an approval resume continues it, but a replay or edit starts a new one."""
    groups: dict[str, list[str]] = {}
    group: list[str] = []
    for span in spans:
        if span.kind is not rl.SpanKind.APPROVAL_RESUME:
            group = []
        group.append(span.span_id)
        groups[span.span_id] = group
    return groups


@dataclass(frozen=True)
class _SpanToolCalls:
    """Records each tool call on the span the calling task runs, before the tool runs."""

    runtime: ReplyRuntime
    preview_limits: ToolTracePreviewLimits

    async def started(self, tool_name: str, args: Mapping[str, object]) -> str | None:
        handle = current_span()
        if handle is None:
            return None
        call_id = _new_id()
        entry = format_recorded_tool_call(tool_name, args, None, self.preview_limits)
        if not await self.runtime.store.replies.start_tool_call(
            span_id=handle.span_id,
            call_id=call_id,
            entry_json=_entry_json(replace(entry, type="tool_call_started")),
            now_ns=time.time_ns(),
        ):
            # A Stop committed before this start, or the span ended: the tool must not run. A synchronous tool's
            # hooks run on a thread the Stop's cancellation never reaches, so this refusal is what stops it.
            raise asyncio.CancelledError
        return call_id

    async def finished(self, call_id: str, tool_name: str, args: Mapping[str, object], result: object) -> None:
        handle = current_span()
        if handle is None:
            return
        entry = format_recorded_tool_call(tool_name, args, result, self.preview_limits)
        try:
            await self.runtime.store.replies.record_tool_call(
                span_id=handle.span_id,
                call_id=call_id,
                entry_json=_entry_json(entry),
                now_ns=time.time_ns(),
            )
        except Exception:
            # The tool already ran, so its outcome stands: the call stays recorded as started, which a replay is
            # told to check before repeating it.
            logger.warning("tool_call_finish_not_recorded", tool_name=tool_name, call_id=call_id, exc_info=True)


class ClaimRefused(Enum):
    """Why a claim opened no span."""

    # The reply cannot be claimed yet; what blocks it retries the sources once it resolves.
    DEFERRED = "deferred"
    # Nothing runs for these sources: the reply already answered the edit, or a
    # Stop, deletion, or departure ended the reply.
    NOTHING_TO_RUN = "nothing_to_run"
    # Another bot instance took this principal's replies over; it replays the sources.
    RETIRED = "retired"


# As long as turn retention keeps a turn: nothing reaches a finished reply after
# its turn is forgotten.
_FINISHED_REPLY_RETENTION_NS = 30 * 24 * 60 * 60 * 1_000_000_000

# Bot instances this process replaced to apply a config change. The process
# kept running, so the notes of the replies they left name the config change.
_REPLACED_FOR_CONFIG_CHANGE: set[str] = set()


def replaced_for_config_change(generation: str | None) -> bool:
    """Return whether this process replaced the bot instance ``generation`` to apply a config change."""
    return generation in _REPLACED_FOR_CONFIG_CHANGE


def _no_release_sources(_event_ids: tuple[str, ...]) -> None:
    """Default no-op source release when no journal worker tracks deferred sources."""


@dataclass
class ReplyRuntime:
    """One bot instance's owner of its replies' claims and span exits."""

    store: PrincipalStore
    entity_name: str
    generation: str
    retry_sources: Callable[[str, tuple[str, ...]], None]
    # Settles what the reply of an ended approval owes, given the reply's id.
    approval_ended: Callable[[str], None]
    # Refuses approvals to the jobs a stopped reply's calls started, given the reply's id.
    reply_stopped: Callable[[str], Awaitable[None]]
    # Forgets settled journal sources in memory once their reply transition commits.
    release_sources: Callable[[tuple[str, ...]], None] = _no_release_sources
    # The task of each span this bot instance executes, which a Stop cancels.
    spans: SpanRegistry = field(default_factory=SpanRegistry)
    tool_trace_preview_limits: Callable[[], ToolTracePreviewLimits] = field(
        default=lambda: DEFAULT_TOOL_TRACE_PREVIEW_LIMITS,
    )
    # Sources whose claim waited until the reply could be claimed, by reply.
    _waiting_claims: dict[str, list[tuple[str, tuple[str, ...]]]] = field(
        default_factory=dict,
        init=False,
        repr=False,
    )

    def _run_sync_effects(self, effects: tuple[PostCommitEffect, ...]) -> None:
        """Run in-memory post-commit effects after awaited ones, with span cancels last."""
        for effect in effects:
            if isinstance(effect, SourcesSettled):
                self.release_sources(effect.event_ids)
            elif isinstance(effect, ApprovalEnded):
                self.claim_may_proceed(effect.reply_id)
                self.approval_ended(effect.reply_id)
        for effect in effects:
            if isinstance(effect, rl.CancelSpan):
                self.spans.cancel(effect.span_id, cancel_source="user_stop" if effect.by_stop else None)

    async def run_effects(self, effects: tuple[PostCommitEffect, ...]) -> None:
        """Run what committed reply transitions left for after their commit.

        Span cancels run last: a Stop acknowledgement can run in its own span, whose next await cancellation interrupts.
        Run in-memory effects even when an awaited effect fails, so spans stop and waiting claims wake.
        A Stop first marks its span so pending admissions cannot launch after awaited effects.
        """
        for effect in effects:
            if isinstance(effect, rl.CancelSpan) and effect.by_stop:
                self.spans.stop(effect.span_id)
        try:
            for effect in effects:
                if isinstance(effect, WakeApproval):
                    await self._wake_fenced_approval(effect.approval_id)
                elif isinstance(effect, ReplyStopped):
                    await self.reply_stopped(effect.reply_id)
        finally:
            self._run_sync_effects(effects)

    async def _span_tool_calls(self, span_ids: tuple[str, ...]) -> tuple[ToolTraceEntry, ...]:
        """Return the tool calls these spans recorded, in the order they started."""
        stored = await self.store.replies.tool_calls(span_ids)
        return tuple(_deserialize_recorded_calls(stored))

    async def reply_tool_calls(self, reply_id: str) -> tuple[ToolTraceEntry, ...]:
        """Read the reply's call records, including earlier attempts and presentation-only handoffs."""
        spans = await self.store.replies.spans(reply_id)
        return await self._span_tool_calls(tuple(span.span_id for span in spans))

    async def reply_tool_call_attempts(self, reply_id: str) -> dict[tuple[str, ...], list[ToolTraceEntry]]:
        """Read each attempt's call records, including the spans of any approval continuations."""
        store = self.store.replies
        groups = _attempt_span_groups(await store.spans(reply_id))
        recorded = await store.tool_calls_by_span(tuple(groups))
        attempts: dict[tuple[str, ...], list[ToolTraceEntry]] = {}
        for span_id, group in groups.items():
            attempts.setdefault(tuple(group), []).extend(_deserialize_recorded_calls(recorded.get(span_id, ())))
        return attempts

    async def _interrupted(self, handle: SpanHandle) -> list[rl.Span]:
        """Return the attempts this span takes over, oldest first: the latest spans that left its turn unanswered.

        A regeneration redoes its edit's turn, so it takes over only the earlier attempts of the same edit.
        """
        regeneration = handle.span.kind is rl.SpanKind.REGENERATION
        interrupted: list[rl.Span] = []
        for span in reversed(await self.store.replies.spans(handle.reply_id)):
            if span.span_id == handle.span_id:
                continue
            if span.outcome not in _INTERRUPTED_OUTCOMES or (
                regeneration and span.delivery_id != handle.span.delivery_id
            ):
                break
            interrupted.append(span)
        return interrupted[::-1]

    async def interrupted_tool_calls(self, handle: SpanHandle) -> tuple[ToolTraceEntry, ...]:
        """Return the tool calls of the attempts this span takes over (``_interrupted``)."""
        return await self._span_tool_calls(tuple(span.span_id for span in await self._interrupted(handle)))

    async def restart_interruptions(self, handle: SpanHandle) -> int:
        """Return how many of the attempts this span takes over a restart cut short.

        An attempt that paused for an approval, or that a newer one superseded, ended on its own.
        """
        return sum(span.outcome in rl.RESTART_INTERRUPTED_OUTCOMES for span in await self._interrupted(handle))

    async def finish_approval(self, approval_id: str) -> bool:
        """Finish a paused run once its FINAL is terminal, settling its turn; return whether it finished."""
        return await run_coroutine_until_complete(
            self._ran(self.store.approvals.finish_approval_continuation(approval_id)),
        )

    async def release_approval(self, approval_id: str, expected_generation: int) -> bool:
        """Release an interrupted run's approval as ``rl.approval_released`` decides; return whether it was released."""
        return await run_coroutine_until_complete(
            self._ran(
                self.store.approvals.release_approval_continuation(
                    approval_id,
                    expected_generation=expected_generation,
                ),
            ),
        )

    async def _ran(self, ending: Awaitable[tuple[PostCommitEffect, ...] | None]) -> bool:
        """Run what an ended approval's commit left, returning whether it ended.

        Callers run it to completion even when they are cancelled, so a
        committed end always retries the claims that waited for it and settles what its reply owes.
        """
        effects = await ending
        if effects is None:
            return False
        await self.run_effects(effects)
        return True

    async def _wake_fenced_approval(self, approval_id: str) -> None:
        """Run a fenced approval's failure settlement."""
        continuation = await self.store.approvals.approval_continuation(approval_id)
        if continuation is None:
            return
        # Its source worker settles it once whatever owns the source lets go of it.
        self.retry_sources(continuation.room_id, continuation.source_event_ids)

    async def _wait_to_claim(
        self,
        reply_id: str,
        room_id: str,
        sources: tuple[str, ...],
    ) -> None:
        """Retry sources once what blocked their claim on the reply is gone, instead of retrying at once.

        The wait registers first and then rechecks, so a resolution that landed
        in between still retries them. A retry claims again and may wait again.
        """
        waiting = self._waiting_claims.setdefault(reply_id, [])
        if (room_id, sources) not in waiting:
            waiting.append((room_id, sources))
        reply = await self.store.replies.load(reply_id)
        if reply is None or not rl.claim_blocked(
            reply,
            durable_write_debt=await self.store.replies.has_unresolved_rows(reply_id),
        ):
            # A note still owed and not yet enqueued wakes it when its row resolves.
            self.claim_may_proceed(reply_id)

    def waits_to_claim(self, sources: Iterable[str]) -> bool:
        """Return whether a deferred claim of any of these sources waits for what blocks it, which retries them."""
        wanted = frozenset(sources)
        return any(
            wanted.intersection(waiting) for claims in self._waiting_claims.values() for _room, waiting in claims
        )

    def claim_may_proceed(self, reply_id: str) -> None:
        """Retry the claims that waited on this reply."""
        for room_id, sources in self._waiting_claims.pop(reply_id, ()):
            self.retry_sources(room_id, sources)

    async def committed(self, applied: AppliedTransition, handle: SpanHandle | None = None) -> AppliedTransition:
        """Remember what a committed transition left on the span, then run its post-commit effects."""
        if handle is not None:
            handle.note(applied)
        await self.run_effects(applied.post_commit)
        return applied

    async def live_event_ids(self, room_id: str) -> frozenset[str]:
        """Return the events of a room's replies whose span runs in this bot instance."""
        return await self.store.replies.event_ids_of_spans(room_id, self.spans.live_span_ids())

    async def departed(self, room_id: str) -> None:
        """Cancel the spans this instance runs or starts in a room the bot left; the departure ended their replies."""
        for span_id in await self.store.replies.spans_in_room(room_id, self.spans.claimed_span_ids()):
            self.spans.cancel(span_id, cancel_source=None)

    async def deletions_ended(self) -> tuple[str, ...]:
        """Cancel the spans source deletions ended and wake the approvals they cancelled; return the replies they ended.

        Projecting each deletion -- a redaction, or an event that arrived
        already redacted -- ended its replies, and fenced the approval
        that held one, in its own commit and recorded the span it cancelled.
        The debt of the replies it ended is now due.
        """
        endings = await self.store.replies.take_deletion_endings()
        # Every cancel lands before an awaited wake can fail.
        for ending in endings:
            if ending.span_id is not None:
                self.spans.cancel(ending.span_id, cancel_source=None)
        for ending in endings:
            reply = await self.store.replies.load(ending.reply_id)
            if reply is not None and reply.approval_id is not None:
                # Its settlement expires the cards and settles the sources the approval holds.
                await self._wake_fenced_approval(reply.approval_id)
        return tuple(ending.reply_id for ending in endings)

    async def forget_finished(self) -> None:
        """Drop the records of replies finished as long ago as turn retention forgets their turns."""
        await self.store.replies.forget_finished(before_ns=time.time_ns() - _FINISHED_REPLY_RETENTION_NS)

    async def take_ownership(self) -> None:
        """Make this bot instance the owner of its principal's replies, before it writes any of them."""
        await self.store.replies.write_generation(self.generation)

    def retire_for_config_change(self) -> None:
        """Record that a config reload replaces this instance, for the one taking over its replies."""
        _REPLACED_FOR_CONFIG_CHANGE.add(self.generation)

    async def start(self) -> dict[str, ResponseLifecycleKey | None]:
        """Make this bot instance the owner of its principal's replies, then end what older instances left running.

        Runs before journal replay: replay claims continue the replies whose
        sources are still pending, and the notes this owes are delivered by the
        outbox recovery after each room syncs. Returns the sources left to
        continue, along with the targets of replies interrupted by replacement.
        """
        await self.take_ownership()
        # No span a deletion ended before this start survived it; recovery delivers what their replies owe.
        await self.store.replies.take_deletion_endings()
        for applied in await self.store.replies.owner_lost(self.generation, now_ns=time.time_ns()):
            await self.run_effects(applied.post_commit)
        return await self.store.replies.continued_replies()

    @asynccontextmanager
    async def span_scope(self) -> AsyncIterator[SpanSlot]:
        """Open the slot a claim inside fills, so child tasks share the span."""
        slot = SpanSlot()
        token = _current_slot.set(slot)
        try:
            with recording_tool_calls(_SpanToolCalls(self, self.tool_trace_preview_limits())):
                yield slot
        finally:
            _current_slot.reset(token)
            if slot.handle is not None:
                self.spans.forget(slot.handle.span_id)

    async def claim(
        self,
        *,
        sources: ResponseSources,
        room_id: str,
        thread_id: str | None,
        placeholder: str = AGENT_PLACEHOLDER,
        show_tool_calls: bool = True,
        turn_restrictions: TurnRestrictions = UNRESTRICTED,
        driving_edit_id: str | None = None,
        existing_event_id: str | None = None,
        interactive_span_id: str | None = None,
    ) -> SpanHandle | ClaimRefused:
        """Claim the reply one span answers, its rows named by its sources, or say why no span opened."""
        empty = Presentation(
            placeholder=placeholder,
            show_tool_calls=show_tool_calls,
            turn_restrictions=turn_restrictions,
        )
        request = await self._new_request(
            sources=sources,
            room_id=room_id,
            thread_id=thread_id,
            empty=empty,
            driving_edit_id=driving_edit_id,
            interactive_span_id=interactive_span_id,
        )
        # The claim may continue the span a selection's acknowledgement created instead of opening its own.
        candidates = (request.span_id,) if interactive_span_id is None else (request.span_id, interactive_span_id)
        with self._expecting(candidates):
            applied = await self.committed(
                await self.store.replies.claim(request, existing_event_id=existing_event_id),
            )
        return await self._opened(
            applied.transition,
            candidates,
            room_id=room_id,
            pending=sources.pending_event_ids,
            empty=empty,
        )

    @contextmanager
    def _expecting(self, span_ids: tuple[str, ...]) -> Iterator[None]:
        """Expect these spans while their claim commits; a Stop can reach a span before its task registers."""
        for span_id in span_ids:
            self.spans.expect(span_id)
        try:
            yield
        except BaseException:
            for span_id in span_ids:
                self.spans.forget(span_id)
            raise

    async def _opened(
        self,
        transition: rl.Transition,
        candidates: tuple[str, ...],
        *,
        room_id: str,
        pending: tuple[str, ...],
        empty: Presentation,
    ) -> SpanHandle | ClaimRefused:
        """Return the span a committed claim opened, or say why it opened none, forgetting the spans it did not take."""
        claimed_span_id = None if transition.claimed is None else transition.claimed.span_id
        for span_id in candidates:
            if span_id != claimed_span_id:
                self.spans.forget(span_id)
        if transition.outcome is rl.Outcome.STALE:
            return ClaimRefused.RETIRED
        if transition.outcome is rl.Outcome.DUPLICATE or transition.unmodeled is not None:
            # An unmodeled claim already ended the reply and settled its sources, or failed the approval that holds them.
            return ClaimRefused.NOTHING_TO_RUN
        if transition.claimed is None or transition.reply is None:
            # Earlier writes of this reply are unresolved; their resolution
            # wakes these sources instead of waiting under the conversation lock.
            assert transition.reply is not None, "only a reply with earlier writes defers a claim"
            await self._wait_to_claim(transition.reply.reply_id, room_id, pending)
            return ClaimRefused.DEFERRED
        claimed = transition.claimed
        # A replay's note names why the span it continues stopped: the one claimed before it.
        spans = await self.store.replies.spans(claimed.reply_id) if claimed.kind is rl.SpanKind.REPLAY else ()
        stopped = [span.bot_generation for span in spans if span.span_id != claimed.span_id]
        config_change = bool(stopped) and replaced_for_config_change(stopped[-1])
        handle = await _handle_for(self, transition.reply, claimed, empty, spans=spans, config_change=config_change)
        # Approval history outlives the continuation that held this reply, including in-place resumes.
        handle.replayed_approval = any(
            span.outcome is rl.SpanOutcome.PAUSED or span.approval_id is not None for span in spans
        )
        return handle

    async def _new_request(
        self,
        *,
        sources: ResponseSources,
        room_id: str,
        thread_id: str | None,
        empty: Presentation,
        driving_edit_id: str | None = None,
        interactive_span_id: str | None = None,
    ) -> rl.ClaimRequest:
        return rl.ClaimRequest(
            span_id=_new_id(),
            delivery_id=sources.delivery_id,
            sources=sources,
            bot_generation=self.generation,
            now_ns=time.time_ns(),
            new_reply_id=_new_id(),
            entity_name=self.entity_name,
            room_id=room_id,
            thread_id=thread_id,
            membership_epoch=await self.store.membership_epoch(room_id),
            empty_presentation=encode_presentation(empty),
            driving_edit_id=driving_edit_id,
            interactive_span_id=interactive_span_id,
        )

    async def claim_approval_resume(
        self,
        continuation: ApprovalContinuation,
        *,
        placeholder: str,
    ) -> tuple[ApprovalContinuation | None, SpanHandle | None]:
        """Claim a ready continuation with its paused reply's resume span.

        Returns neither when the continuation is not ready, or when the reply's
        earlier writes are unresolved, which retry the sources once they resolve.
        """
        empty = Presentation(
            placeholder=placeholder,
            show_tool_calls=continuation.show_tool_calls,
            turn_restrictions=continuation.origin.restrictions,
        )
        # A resume writes the run's final answer under its paused span's name, where the continuation looks for it.
        claim = replace(
            await self._new_request(
                sources=continuation.sources,
                room_id=continuation.room_id,
                thread_id=continuation.thread_id,
                empty=empty,
            ),
            delivery_id=continuation.final_delivery_id,
        )
        with self._expecting((claim.span_id,)):
            claimed, applied = await self.store.approvals.claim_approval_resume(continuation.approval_id, claim=claim)
            if applied is not None:
                applied = await self.committed(applied)
        if applied is None:
            self.spans.forget(claim.span_id)
            return None, None
        # A retired claim leaves the resume to the instance that took the replies over, whose approval recovery runs
        # it; an unmodeled one ended the reply and failed the approval, whose settlement ends it.
        opened = await self._opened(
            applied.transition,
            (claim.span_id,),
            room_id=continuation.room_id,
            pending=continuation.source_event_ids,
            empty=empty,
        )
        if isinstance(opened, ClaimRefused):
            return None, None
        assert claimed is not None, "a resume span claims its continuation in the same transaction"
        return claimed, opened

    async def acknowledgement(
        self,
        *,
        pending: tuple[str, ...],
        logical: tuple[str, ...],
        discovery: tuple[str, ...],
        room_id: str,
        thread_id: str | None,
        text: str,
        turn_restrictions: TurnRestrictions,
    ) -> ReplyWrite:
        """Return an interactive selection's acknowledgement, the row that creates its reply.

        No task runs for its span until the selection's answer claims it, which a Stop or departure before then refuses.
        """
        empty = Presentation(turn_restrictions=turn_restrictions)
        claim = await self._new_request(
            sources=ResponseSources(pending, logical, discovery),
            room_id=room_id,
            thread_id=thread_id,
            empty=empty,
        )
        return _acknowledgement_write(claim, replace(empty, placeholder=text))

    async def decide(self, handle: SpanHandle, decide: Decide) -> AppliedTransition:
        """Apply one span exit in its own transaction and remember what it left."""
        return await self.committed(
            await self.store.replies.decide(
                reply_id=handle.reply_id,
                span_id=handle.span_id,
                decide=decide,
                author_generation=self.generation,
            ),
            handle,
        )

    async def write_ahead(
        self,
        handle: SpanHandle,
        presentation: Presentation,
        *,
        shown_live: bool = False,
    ) -> ProgressPermission:
        """Record the presentation of the next direct progress edit, and say whether to send it."""
        applied = await self.store.replies.write_ahead(
            reply_id=handle.reply_id,
            span_id=handle.span_id,
            shown=encode_presentation(presentation),
            previous=handle.unconfirmed_progress,
            active_generation=self.generation,
            now_ns=time.time_ns(),
            shown_live=shown_live,
        )
        if applied.transition.outcome in {rl.Outcome.DEFERRED, rl.Outcome.STOPPED}:
            return ProgressPermission.DEFER
        if not applied.transition.applied:
            await self.run_effects(applied.post_commit)
            return ProgressPermission.REFUSE
        await self.committed(applied, handle)
        handle.unconfirmed_progress = None
        return ProgressPermission.SEND


def _new_id() -> str:
    return uuid4().hex


async def _handle_for(
    runtime: ReplyRuntime,
    reply: rl.Reply,
    span: rl.Span,
    empty: Presentation,
    *,
    spans: Sequence[rl.Span],
    config_change: bool = False,
) -> SpanHandle:
    """Build the handle a claimed span runs with, from the records alone."""
    canonical = decode_presentation(reply.presentation)
    shown = decode_presentation(reply.possibly_shown) if reply.possibly_shown is not None else canonical
    empty = empty.with_turn_restrictions(canonical.turn_restrictions, shown.turn_restrictions)
    if span.kind in {rl.SpanKind.TURN, rl.SpanKind.REGENERATION}:
        # A first answer starts empty; a regeneration replaces the answer with a fresh body.
        return SpanHandle(runtime=runtime, span=span, reply=reply, base=empty)
    if span.kind is rl.SpanKind.APPROVAL_RESUME:
        base = continued_by(canonical, span.span_id).with_turn_restrictions(empty.turn_restrictions)
        return SpanHandle(runtime=runtime, span=span, reply=reply, base=base)
    # A replay continues below what the stopped attempt may have shown: its work, then the restart note.
    recorded = await recorded_pending_tool_calls(runtime.store.replies, reply.reply_id, shown, spans=spans)
    restarted = after_restart(shown, config_change=config_change, recorded_by_span=recorded)
    base = replace(empty, segments=restarted.segments, ai_run=restarted.ai_run)
    return SpanHandle(runtime=runtime, span=span, reply=reply, base=base)


# ---------------------------------------------------------------------------
# Durable writes


class ReplyWriteRefusedError(Exception):
    """A reply write's rule recorded no row for the prepared payload, so nothing is sent.

    ``Recompute`` means a Stop, deletion, or departure committed after the
    payload was rendered; ``Stale`` means the span no longer owns the reply;
    an applied transition ended the span without a row, as a restore does.
    """

    def __init__(self, transition: rl.Transition) -> None:
        super().__init__(transition.outcome.value)
        self.transition = transition


@dataclass(frozen=True)
class ReplyWrite:
    """One durable write of a reply, rendered for the revision it names."""

    # The span the row is written for; its delivery id keys the row.
    span: rl.Span
    stage: rl.WriteStage
    shown: Presentation
    # Applied inside the enqueue transaction against the reply as it is then;
    # ``None`` for a row that creates its reply.
    decide: Callable[[rl.Reply, rl.Span], rl.Transition] | None
    placeholder_only: bool = False
    # The running span that renders this write, which learns what it committed.
    handle: SpanHandle | None = None
    silent_schedule: Mapping[str, str] | None = None
    create: ReplyCreation | None = None
    # Records the row coupled to another durable step instead of on its own.
    enqueue: ReplyRowEnqueuer | None = None

    @property
    def reply_id(self) -> str:
        """Return the reply the row belongs to."""
        return self.span.reply_id


def _acknowledgement_write(claim: rl.ClaimRequest, shown: Presentation) -> ReplyWrite:
    """Return an interactive selection's acknowledgement, the row that creates its reply."""
    encoded = encode_presentation(shown)
    # Pure: names the reply and the not-yet-current span the row creates.
    created = rl.interactive_acknowledgement(claim, shown=encoded)
    return ReplyWrite(
        span=created.spans[0],
        stage=rl.WriteStage.INITIAL,
        shown=shown,
        decide=None,
        placeholder_only=True,
        create=ReplyCreation(claim=claim, shown=encoded),
    )


def pause_decision(
    handle: SpanHandle,
    shown: Presentation,
    *,
    in_place: bool,
    stage: rl.WriteStage | None,
    frozen_display: Presentation | None = None,
) -> Decide:
    """Return the rule that pauses a span's reply for approval."""
    write = rl.PauseWrite(
        shown=encode_presentation(shown),
        prepared_revision=handle.reply.revision,
        stage=stage,
        confirms=handle.unconfirmed_progress,
        frozen_display=None if frozen_display is None else encode_presentation(frozen_display),
    )
    return lambda reply, span: rl.pause(
        reply,
        span,
        write,
        in_place=in_place,
        now_ns=time.time_ns(),
    )


def release_decision(
    handle: SpanHandle,
    *,
    outcome: Literal[rl.SpanOutcome.RELEASED, rl.SpanOutcome.SUPERSEDED] = rl.SpanOutcome.RELEASED,
) -> Decide:
    """Return the rule that ends a span with its sources pending for a retry or replay."""
    confirms = handle.unconfirmed_progress
    return lambda reply, span: rl.release(reply, span, now_ns=time.time_ns(), outcome=outcome, confirms=confirms)


def terminal_source_decision(*, source_deleted: bool) -> Decide:
    """Return the rule that ends a reply whose sources a deletion or another settlement made terminal before it ran."""
    if source_deleted:
        return lambda reply, span: rl.sources_deleted(reply, span, now_ns=time.time_ns())
    return lambda reply, span: rl.sources_settled_without_reply(reply, span, now_ns=time.time_ns())


def suppress_decision(
    handle: SpanHandle,
    *,
    reason: Literal["suppressed", "hook_failed"] = "suppressed",
    retire_progress: bool = False,
) -> Decide:
    """Return the rule that ends a span whose answer must not be shown."""
    confirms = handle.unconfirmed_progress
    return lambda reply, span: rl.suppress(
        reply,
        span,
        reason=reason,
        confirms=confirms,
        now_ns=time.time_ns(),
        retire_progress=retire_progress and handle.can_retire_progress(reply),
    )


def pause_write(
    handle: SpanHandle,
    shown: Presentation,
    *,
    in_place: bool,
    enqueue: ReplyRowEnqueuer,
    frozen_display: Presentation | None = None,
) -> ReplyWrite:
    """Return a reply's pause row, recorded with the continuation that holds the paused run."""
    return ReplyWrite(
        span=handle.span,
        handle=handle,
        stage=rl.WriteStage.EDIT,
        shown=shown,
        decide=pause_decision(
            handle,
            shown,
            in_place=in_place,
            stage=rl.WriteStage.EDIT,
            frozen_display=frozen_display,
        ),
        enqueue=enqueue,
    )


def initial_write(handle: SpanHandle, shown: Presentation, *, placeholder_only: bool) -> ReplyWrite:
    """Return the reply's first visible create as the span's ``INITIAL`` row."""
    encoded = encode_presentation(shown)
    revision = handle.reply.revision
    return ReplyWrite(
        span=handle.span,
        handle=handle,
        stage=rl.WriteStage.INITIAL,
        shown=shown,
        placeholder_only=placeholder_only,
        decide=lambda reply, span: rl.enqueue_initial(
            reply,
            span,
            shown=encoded,
            placeholder_only=placeholder_only,
            prepared_revision=revision,
            now_ns=time.time_ns(),
        ),
    )


def terminal_write(
    handle: SpanHandle,
    shown: Presentation,
    *,
    state: rl.ReplyState,
    ending: Cancelled | Failed | None = None,
    frozen_display: Presentation | None = None,
) -> ReplyWrite:
    """Return the span's terminal row for one reply state, as finish, stopped, or a delivery failure decides it.

    An answer counts as completed at enqueue, even if delivery remains owed.
    ``ACTIVE`` is the note an interruption shows before delivery started: an
    edit that keeps the reply's sources pending.
    """
    write = rl.TerminalWrite(
        shown=encode_presentation(shown),
        prepared_revision=handle.reply.revision,
        state=state,
        frozen_display=None if frozen_display is None else encode_presentation(frozen_display),
        confirms=handle.unconfirmed_progress,
    )

    def decide(reply: rl.Reply, span: rl.Span) -> rl.Transition:
        now_ns = time.time_ns()
        if write.state is rl.ReplyState.COMPLETED:
            return rl.finish(reply, span, write, now_ns=now_ns)
        if write.state is rl.ReplyState.CANCELLED:
            return rl.stopped(reply, span, write, now_ns=now_ns)
        return rl.fail(reply, span, write, now_ns=now_ns)

    return ReplyWrite(
        span=handle.span,
        handle=handle,
        stage=rl.WriteStage.EDIT if state is rl.ReplyState.ACTIVE else rl.WriteStage.FINAL,
        shown=shown,
        # A note is not a placeholder: a later suppression must not redact it.
        placeholder_only=render_body(shown)[0] == shown.placeholder,
        decide=handle.with_goal(decide, ending or Completed()),
    )


def owed_note_write(reply: rl.Reply, span: rl.Span, shown: Presentation, *, span_has_final: bool) -> ReplyWrite:
    """Return the row that delivers a note a reply-authored transition owed."""
    encoded = encode_presentation(shown)
    revision = reply.revision
    return ReplyWrite(
        span=span,
        stage=rl.WriteStage.EDIT if span_has_final else rl.WriteStage.FINAL,
        shown=shown,
        silent_schedule=None if reply.owed_write is None else reply.owed_write.silent_schedule,
        decide=lambda current, owner: rl.flush_owed_write(
            current,
            owner,
            shown=encoded,
            prepared_revision=revision,
            span_has_final=span_has_final,
            now_ns=time.time_ns(),
        ),
    )


def approval_note_write(
    reply: rl.Reply,
    span: rl.Span,
    shown: Presentation,
    *,
    approval_id: str,
    state: rl.ReplyState,
    silent_schedule: Mapping[str, str] | None = None,
) -> ReplyWrite:
    """Return the terminal note a failed approval shows on the reply it paused, before its finish ends the reply."""
    encoded = encode_presentation(shown)
    revision = reply.revision
    return ReplyWrite(
        span=span,
        stage=rl.WriteStage.FINAL,
        shown=shown,
        silent_schedule=silent_schedule,
        decide=lambda current, owner: rl.approval_failure_note(
            current,
            owner,
            approval_id=approval_id,
            shown=encoded,
            state=state,
            prepared_revision=revision,
            now_ns=time.time_ns(),
        ),
    )


@dataclass(frozen=True, slots=True)
class _NotedEnd:
    """A span end that writes its terminal row: what the reply showed, plus one note."""

    state: rl.ReplyState
    note: Segment


# The note of each failure whose kind, not an error text, says what failed.
_FAILURE_NOTES = {
    FailureCause.APPROVAL_NOT_STARTED: NoteKind.APPROVAL_FAILED,
    FailureCause.DELIVERY_FAILED: NoteKind.DELIVERY_FAILED,
    FailureCause.NOTHING_TO_SHOW: NoteKind.NOTHING_TO_SHOW,
}


def _interruption_note(cancel_source: CancelSource) -> NoteKind:
    """Return the note a reply shows below what it showed when a restart or another cancellation cut it short."""
    return NoteKind.RESTART if cancel_source == "sync_restart" else NoteKind.INTERRUPTED


def interrupted_end(
    reply: rl.Reply,
    ending: Cancelled | Failed,
    *,
    delivery_started: bool,
) -> _NotedEnd | None:
    """Return the noted end of a span whose response was cancelled or failed with a settled outcome.

    ``None`` means the span is released, so its sources retry. A recorded Stop
    ends the reply cancelled, as the rules decide for every exit. A failure ends
    the reply failed with its note, and its turn is not retried; an error's note
    shows its detail redacted, and never an internal code. An interruption of a
    reply with no event yet leaves Matrix untouched and its sources retry;
    before delivery starts, the reply shows the interruption's note while its
    sources retry, and once delivery started, it ends failed with that note.
    """
    if reply.unapplied_stop:
        return _NotedEnd(rl.ReplyState.CANCELLED, note_segment(NoteKind.CANCELLED))
    if isinstance(ending, Failed):
        if (kind := _FAILURE_NOTES.get(ending.cause)) is not None:
            return _NotedEnd(rl.ReplyState.FAILED, note_segment(kind))
        detail = "" if ending.detail is None else redact_sensitive_text(ending.detail)
        return _NotedEnd(rl.ReplyState.FAILED, note_segment(NoteKind.ERROR, format_error_note(detail)))
    if reply.event_id is None:
        return None
    note = note_segment(_interruption_note(ending.source))
    return _NotedEnd(rl.ReplyState.FAILED if delivery_started else rl.ReplyState.ACTIVE, note)
