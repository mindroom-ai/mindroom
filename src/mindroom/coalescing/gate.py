"""Live message coalescing gate."""

from __future__ import annotations

import asyncio
import enum
import time
from collections import deque
from dataclasses import dataclass, field, replace
from functools import partial
from itertools import dropwhile, groupby, islice, takewhile
from typing import TYPE_CHECKING, Any

from mindroom.cancellation import request_task_cancel
from mindroom.constants import MID_TURN_MODE_KEY, SUBMISSION_CONTENT_KEY, VOICE_RAW_AUDIO_FALLBACK_KEY
from mindroom.dispatch_recovery_context import turn_dispatch_recovery_scope
from mindroom.dispatch_source import VOICE_SOURCE_KIND, source_kind_bypasses_coalescing
from mindroom.logging_config import get_logger
from mindroom.model_selection import THREAD_MODEL_CONTENT_KEY
from mindroom.response_admission import ResponseAdmissionRefusedError
from mindroom.runtime_shutdown import (
    GENERIC_SHUTDOWN,
    ORDERLY_SHUTDOWN,
    RuntimeShutdownIntent,
    ShutdownBudget,
)
from mindroom.timing import (
    elapsed_ms_since,
    emit_elapsed_timing,
    event_timing_scope,
    get_dispatch_pipeline_timing,
    mark_pipeline_timing,
)

from .batch import (
    CoalescingKey,
    PendingEvent,
    PreparedTurn,
    TimestampFormatter,
    active_follow_up_coalescing_key,
    build_prepared_turn,
    coalescing_owner_log_label,
    is_active_follow_up_coalescing_key,
    pending_event_addressing,
    split_reply_segment,
)
from .cleanup import (
    ClaimedSegmentOwner,
    ReadyPendingEvent,
    close_pending_events,
)
from .ingress_lanes import IngressLanes, LaneSlot, ReceiptLaneKey
from .policy import (
    QueueKind,
    pending_event_allows_room_scope_batching,
    pending_event_is_text,
    pending_events_sent_together,
    queue_kind,
    submission_address,
    submission_groups,
    submission_key,
    submission_marker,
)

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Collection, Iterable, Iterator, Mapping

    from mindroom.turn_store import TurnClaim
    from mindroom.turns.facts import RunIdentity

    from .ingress_lanes import LaneDelivery
    from .policy import SubmissionMarker

__all__ = [
    "CoalescingDrainResult",
    "CoalescingGate",
]

_COALESCING_FLUSH_WARNING_SECONDS = 5.0
_MAX_ROOT_PREPARATIONS = 8
# A split reply's first segment waits at most this long for its continuations, so a lost one cannot hold the sender.
_SPLIT_REPLY_WAIT_SECONDS = 10.0
# A composer submission whose latest event says more is coming waits at most this long after it for the next one, in
# place of the debounce window, so a lost final event cannot hold the sender.
_SUBMISSION_WAIT_SECONDS = 10.0
# How long a flush may wait on the rest of a sender's burst before the wait is
# reported. Voice readiness legitimately takes seconds, so this is set well
# past any real burst: reaching it means the lane is not going to settle, and
# the batch would otherwise sit admitted and undispatched with nothing logged.
_LANE_WAIT_STALL_SECONDS = 60.0
logger = get_logger(__name__)


class _GatePhase(enum.Enum):
    """Lifecycle phases for one coalescing gate."""

    DEBOUNCE = "debounce"
    IN_FLIGHT = "in_flight"


@dataclass
class _QueuedEvent:
    received_at: float
    receipt_time: float
    source_event_id: str | None
    ready_result: ReadyPendingEvent
    lane_slot: LaneSlot | None = None
    # Fresh automation yields to people still waiting in the queue.
    yields: bool = False

    @property
    def pending_event(self) -> PendingEvent:
        """Return the resolved pending event."""
        return self.ready_result.pending_event


@dataclass(frozen=True)
class CoalescingDrainResult:
    """Outcome from flushing coalescing work during shutdown."""

    completed: bool
    released_reservation_count: int = 0
    cancelled_unready_count: int = 0
    failed_ready_count: int = 0
    dropped_ready_count: int = 0
    dispatch_failure_count: int = 0
    dispatch_cancelled_count: int = 0
    admission_deferred_count: int = 0


@dataclass
class _MutableDrainResult:
    released_reservation_count: int = 0
    cancelled_unready_count: int = 0
    failed_ready_count: int = 0
    dropped_ready_count: int = 0
    dispatch_failure_count: int = 0
    dispatch_cancelled_count: int = 0
    admission_deferred_count: int = 0

    def freeze(self) -> CoalescingDrainResult:
        completed = not any(
            (
                self.released_reservation_count,
                self.cancelled_unready_count,
                self.failed_ready_count,
                self.dropped_ready_count,
                self.dispatch_failure_count,
                self.dispatch_cancelled_count,
            ),
        )
        return CoalescingDrainResult(
            completed=completed,
            released_reservation_count=self.released_reservation_count,
            cancelled_unready_count=self.cancelled_unready_count,
            failed_ready_count=self.failed_ready_count,
            dropped_ready_count=self.dropped_ready_count,
            dispatch_failure_count=self.dispatch_failure_count,
            dispatch_cancelled_count=self.dispatch_cancelled_count,
            admission_deferred_count=self.admission_deferred_count,
        )


@dataclass
class _DrainContext:
    shutdown_budget: ShutdownBudget | None
    result: _MutableDrainResult
    shutdown_intent: RuntimeShutdownIntent = GENERIC_SHUTDOWN
    cancelled_initial_drain_tasks: bool = False

    def remaining_seconds(self) -> float | None:
        """Return the remaining total bounded-drain time, if bounded."""
        if self.shutdown_budget is None:
            return None
        return self.shutdown_budget.remaining_seconds()


@dataclass
class _GateEntry:
    phase: _GatePhase = _GatePhase.DEBOUNCE
    queue: deque[_QueuedEvent] = field(default_factory=deque)
    claimed_admissions: list[_QueuedEvent] = field(default_factory=list)
    drain_task: asyncio.Task[None] | None = None
    wake_event: asyncio.Event = field(default_factory=asyncio.Event)
    wake_generation: int = 0
    deadline: float | None = None
    drain_all_requested: bool = False
    drain_context: _DrainContext | None = None


@dataclass(frozen=True)
class _FlushDiagnostics:
    """Stable metadata for one flush attempt."""

    turn: PreparedTurn
    pending_count: int
    timing_scope: str
    log_context: dict[str, object]


@dataclass(frozen=True)
class _FrontSplitReply:
    """A split reply led by the queue's front: its queued segments, whether it still waits, and until when."""

    length: int
    waits: bool
    until: float


@dataclass(frozen=True)
class _DebounceWaitResult:
    """Boundary discovered during one debounce wait."""

    quiet_deadline: float
    # The wait ended at the submission bound with the front turn still saying more is coming.
    submission_timed_out: bool = False


class CoalescingGate:
    """Debounce state machine for live inbound message batching.

    Ingress enters a per-(room, sender) lane in receipt order; lanes deliver
    only ready, conversation-assigned events to this gate. State machine per
    (room, thread, sender) key:
    IDLE (absent) -> DEBOUNCE -> flush -> IN_FLIGHT.
    Waiting automation yields to people, preserving receipt order within each group and the place of interrupted replays.
    Ordinary text completes a live utterance and flushes immediately; adaptive text waits its configured quiet period.
    A live batch ending in media waits the debounce window for more attachments or a trailing
    caption (a continuous attachment stream extends the window without
    bound). A composer submission marks its events instead: one that says
    more is coming holds the batch up to a bound in place of the debounce
    window, and the submission's last event completes it. Follow-up backlogs queued behind an active response otherwise
    flush as soon as the conversation idles. Each consecutive same-requester run flushes as its own turn, but another
    requester's message need not split a composer submission: the whole send takes its first part's place in the backlog.
    No sender's messages execute under another sender's identity. At the top
    level of a thread-mode room, where each message starts its own
    conversation, only a burst whose messages were each sent within the
    debounce window of the previous one and that holds voice or media shares
    a turn, even when a backlog is delivered at once.
    """

    def __init__(
        self,
        *,
        dispatch_turn: Callable[[PreparedTurn], Awaitable[None]],
        debounce_seconds: Callable[[], float],
        is_shutting_down: Callable[[], bool],
        wait_for_thread_response_idle: Callable[[str, str | None], Awaitable[None]] | None = None,
        room_scope_is_single_conversation: Callable[[str], bool] | None = None,
        active_thread_ids_for_room: Callable[[str], Collection[str | None]] | None = None,
        is_preparing_replay: Callable[[str, str | None], bool] | None = None,
        hold_interrupted_replay: Callable[[TurnClaim, str, str | None], None] | None = None,
        timestamp_formatter: TimestampFormatter | None = None,
        on_dispatch_failure: Callable[[str, tuple[str, ...]], None] | None = None,
        on_undelivered_source: Callable[[str, str], None] | None = None,
        on_intentionally_ignored_sources: Callable[[tuple[str, ...]], Awaitable[None]] | None = None,
    ) -> None:
        """Build the gate on the response owner's conversation state and the journal's source handoffs.

        ``is_preparing_replay`` and ``active_thread_ids_for_room`` distinguish preparing
        work from a running response, while ``wait_for_thread_response_idle`` waits for both.
        ``on_dispatch_failure``, ``on_undelivered_source``, and ``on_intentionally_ignored_sources`` hand
        sources the gate no longer owns back to the journal.
        """
        self._dispatch_turn = dispatch_turn
        self._debounce_seconds = debounce_seconds
        self._is_shutting_down = is_shutting_down
        self._wait_for_thread_response_idle = wait_for_thread_response_idle
        self._room_scope_is_single_conversation = room_scope_is_single_conversation
        self._active_thread_ids_for_room = active_thread_ids_for_room
        self._is_preparing_replay = is_preparing_replay
        self._hold_interrupted_replay = hold_interrupted_replay
        self._timestamp_formatter = timestamp_formatter
        self._on_dispatch_failure = on_dispatch_failure
        self._on_undelivered_source = on_undelivered_source
        self._on_intentionally_ignored_sources = on_intentionally_ignored_sources
        self._gates: dict[CoalescingKey, _GateEntry] = {}
        self._root_dispatches: dict[asyncio.Task[None], tuple[CoalescingKey, _GateEntry]] = {}
        self._lanes = IngressLanes(
            deliver=self._admit_from_lane,
            on_undelivered_source=self._handle_undelivered_lane_source,
            on_intentionally_ignored_source=self._handle_intentionally_ignored_lane_source,
        )
        self._active_drain_context: _DrainContext | None = None

    @property
    def lanes(self) -> IngressLanes:
        """Return the per-(room, sender) ingress lanes feeding this gate."""
        return self._lanes

    def has_pending_source_event(self, source_event_id: str) -> bool:
        """Return whether a lane or coalescing gate still owns one exact source."""
        return self._lanes.has_pending_source_event(source_event_id) or self._gate_owns_source_event(source_event_id)

    def has_pending_for_conversation(self, room_id: str, thread_id: str | None) -> bool:
        """Return whether ingress or a prepared dispatch could still reach this conversation."""
        return (
            self._lanes.has_pending_for_room(room_id)
            or any(key.room_id == room_id for key, _ in self._root_dispatches.values())
            or any(
                key.room_id == room_id
                and (thread_id is None or key.thread_id == thread_id)
                and (gate.queue or gate.claimed_admissions)
                for key, gate in self._gates.items()
            )
        )

    def apply_pending_edit(
        self,
        *,
        room_id: str,
        source_event_id: str,
        sender: str,
        body: str,
        new_content: Mapping[str, Any],
        for_another_participant: bool | None,
    ) -> tuple[CoalescingKey, PendingEvent, dict[str, PendingEvent]] | None:
        """Apply an edit and return the queue key, edited event, and pre-edit send addresses.

        A message a flush already claimed answers the text it had then.
        """
        for key, gate in self._gates.items():
            for queued in gate.queue:
                pending_event = queued.pending_event
                event = pending_event.event
                if (
                    queued.source_event_id != source_event_id
                    or pending_event.room.room_id != room_id
                    or event.sender != sender
                    or event.raw_event is not None
                ):
                    continue
                content = dict(new_content)
                # An edit changes neither the original send choices nor whether audio was transcribed.
                original_content = event.source.get("content", {})
                composer_keys = ("m.relates_to", MID_TURN_MODE_KEY, SUBMISSION_CONTENT_KEY, THREAD_MODEL_CONTENT_KEY)
                for kept_key in (*composer_keys, VOICE_RAW_AUDIO_FALLBACK_KEY):
                    content.pop(kept_key, None)
                    if kept_key in original_content:
                        content[kept_key] = original_content[kept_key]
                previous_addresses = self._queued_notice_addresses(gate)
                pending_event.event = replace(
                    event,
                    body=body,
                    source={**event.source, "content": content},
                    for_another_participant=for_another_participant,
                )
                return key, pending_event, previous_addresses
        return None

    def _queued_pending_events(self, key: CoalescingKey) -> tuple[PendingEvent, ...]:
        """Return the unclaimed events still queued under one coalescing key."""
        gate = self._gates.get(key)
        return tuple(queued.pending_event for queued in gate.queue) if gate is not None else ()

    def queues_other_run(
        self,
        key: CoalescingKey,
        run_identity: RunIdentity,
        *,
        follows_open_send: bool = False,
    ) -> bool:
        """Protect an earlier turn from supersession across a queued run, address, or unfinished send."""
        # The journal's newer caption may already belong to a different send this gate dispatched.
        if follows_open_send:
            return True
        if (gate := self._gates.get(key)) is None:
            return False
        return any(
            group[0].pending_event.facts.run_identity != run_identity
            or self._submission_for_another(group)
            or ((marker := submission_marker(group[-1].pending_event)) is not None and marker.more)
            for window in self._queued_windows(gate)
            for group in window
        )

    def _gate_owns_source_event(self, source_event_id: str) -> bool:
        """Return whether one live coalescing gate owns this exact source."""
        return any(
            queued.source_event_id == source_event_id
            for gate in self._owned_gates()
            for queued in (*gate.claimed_admissions, *gate.queue)
        )

    def _owned_gates(self) -> list[_GateEntry]:
        return [*self._gates.values(), *(gate for _, gate in self._root_dispatches.values())]

    def enter_lane(
        self,
        lane_key: ReceiptLaneKey,
        *,
        receipt_time: float | None = None,
        submission_id: str | None = None,
    ) -> LaneSlot:
        """Reserve receipt order in one sender lane before resolution can finish."""
        drain_context = self._active_drain_context
        if self._is_bounded_drain(drain_context):
            assert drain_context is not None
            drain_context.result.released_reservation_count += 1
            return IngressLanes.closed_slot(lane_key, receipt_time=receipt_time, submission_id=submission_id)
        return self._lanes.enter(lane_key, receipt_time=receipt_time, submission_id=submission_id)

    def submit_lane_slot(
        self,
        slot: LaneSlot,
        *,
        key: CoalescingKey,
        source_event_id: str | None,
        ready_result: ReadyPendingEvent | None = None,
        ready_task: asyncio.Task[ReadyPendingEvent | None] | None = None,
        claim: TurnClaim | None = None,
        submission_id: str | None = None,
    ) -> None:
        """Load one lane slot with its resolved conversation key and ready payload."""
        if submission_id is None and ready_result is not None:
            marker = submission_marker(ready_result.pending_event)
            submission_id = marker.submission_id if marker is not None else None
        owner = ready_result.pending_event.claim if ready_result is not None else claim
        if owner is not None and self._hold_interrupted_replay is not None and self._key_is_single_conversation(key):
            self._hold_interrupted_replay(owner, key.room_id, key.thread_id)
        self._lanes.submit(
            slot,
            key=key,
            source_event_id=source_event_id,
            ready_result=ready_result,
            ready_task=ready_task,
            claim=claim,
            busy_at_submit=self._conversation_is_busy(key),
            submission_id=submission_id,
        )
        if ready_result is not None:
            timing = get_dispatch_pipeline_timing(ready_result.pending_event.event.source)
            mark_pipeline_timing(timing, "gate_submitted")

    def release_lane_slot(self, slot: LaneSlot) -> None:
        """Release one lane slot that will not be admitted."""
        self._lanes.release(slot)

    def _handle_undelivered_lane_source(self, room_id: str, source_event_id: str) -> None:
        """Return a source that left its lane without another live gate owner."""
        if self.has_pending_source_event(source_event_id):
            return
        if self._on_undelivered_source is not None:
            self._on_undelivered_source(room_id, source_event_id)

    async def _handle_intentionally_ignored_lane_source(self, source_event_id: str) -> None:
        """Settle a source whose asynchronous readiness completed with no payload."""
        if self._gate_owns_source_event(source_event_id):
            return
        if self._on_intentionally_ignored_sources is not None:
            await self._on_intentionally_ignored_sources((source_event_id,))

    def _conversation_is_busy(self, key: CoalescingKey) -> bool:
        """Return whether a response is running in this key's conversation right now."""
        return self._active_thread_ids_for_room is not None and key.thread_id in self._active_thread_ids_for_room(
            key.room_id,
        )

    async def _admit_from_lane(
        self,
        slot: LaneSlot,
        delivery: LaneDelivery,
        ready: ReadyPendingEvent,
    ) -> None:
        if delivery.busy_at_submit and not self._conversation_is_busy(delivery.key):
            logger.info(
                "follow_up_missed_combined_turn",
                room_id=delivery.key.room_id,
                thread_id=delivery.key.thread_id,
                source_event_id=delivery.source_event_id,
            )
        await self.admit(
            delivery.key,
            ready_result=ready,
            received_at=delivery.received_at,
            receipt_time=slot.receipt_time,
            source_event_id=delivery.source_event_id,
            lane_slot=slot,
        )

    def _remove_gate(self, key: CoalescingKey) -> None:
        self._gates.pop(key, None)

    def _get_or_create_gate(self, key: CoalescingKey) -> _GateEntry:
        gate = self._gates.get(key)
        if gate is None:
            gate = _GateEntry()
            gate.drain_context = self._active_drain_context
            self._gates[key] = gate
        return gate

    @staticmethod
    def _queued_event_allows_room_scope_batching(queued: _QueuedEvent) -> bool:
        return pending_event_allows_room_scope_batching(queued.pending_event)

    @staticmethod
    def _queued_event_is_voice(queued: _QueuedEvent) -> bool:
        return queued.pending_event.facts.source_kind == VOICE_SOURCE_KIND

    @staticmethod
    def _queued_event_is_thread_root_media(queued: _QueuedEvent, thread_id: str) -> bool:
        return queued.source_event_id == thread_id and CoalescingGate._queued_event_allows_room_scope_batching(queued)

    def _find_promotable_room_media_burst(  # noqa: C901 - scan ordered turns without rescanning each burst
        self,
        room_key: CoalescingKey,
        queued: Iterable[_QueuedEvent],
        groups: list[list[_QueuedEvent]],
        thread_id: str,
    ) -> list[_QueuedEvent]:
        burst_end = 0
        last_batchable = -1

        def send_burst_at(offset: int) -> tuple[int, int]:
            # The search only moves forward. A suffix keeps the same end but may no longer contain media.
            nonlocal burst_end, last_batchable
            if offset >= burst_end:
                burst_end, last_batchable = self._room_send_burst(groups, offset)
            return burst_end, last_batchable

        start = 0
        while start < len(groups):
            limit = self._run_limit(room_key, groups, start, send_burst_at=send_burst_at)
            end = len(groups) if limit is None else start + limit
            run = groups[start:end]
            first = run[0]
            marker = submission_marker(first[-1].pending_event)
            if marker is not None:
                if not any(self._queued_event_is_thread_root_media(item, thread_id) for item in first):
                    start += 1  # An unmarked root cannot move its marked neighbor.
                    continue
                if not marker.more:
                    return []  # A later reply cannot move a closed room send.
            count = self._turn_group_count(run, backlog=False, promoting=True)
            candidates = run[:count]
            if not any(
                self._queued_event_is_thread_root_media(item, thread_id) for group in candidates for item in group
            ):
                start += count
                continue
            if marker is not None:
                if count > 1 and count < len(run) and self._legacy_room_caption(candidates[-1], run[count]):
                    candidates = [first]
                if candidates[-1] is first:
                    return self._events_in_queue_order(queued, candidates)  # Keep every open part, including voice.
            last = candidates[-1][-1]
            if self._queued_event_is_voice(last) and not self._queued_event_is_thread_root_media(last, thread_id):
                return []
            if not self._queued_event_allows_room_scope_batching(last):
                return []
            return self._events_in_queue_order(queued, candidates)
        return []

    def _legacy_room_caption(self, upload: list[_QueuedEvent], following: list[_QueuedEvent]) -> bool:
        """Keep a legacy upload with its own adjacent room caption instead of borrowing it for a marked root."""
        caption = following[0].pending_event
        return (
            submission_marker(caption) is None
            and pending_event_is_text(caption)
            and self._caption_can_follow(upload[-1].pending_event, caption)
        )

    def _promote_pending_room_media(self, key: CoalescingKey) -> _GateEntry | None:
        """Move one pending room media burst to the thread started on its upload."""
        if key.thread_id is None:
            return None
        room_key = CoalescingKey(key.room_id, None, key.owner)
        room_gate = self._gates.get(room_key)
        if room_gate is None:
            return None
        burst = next(
            (
                self._find_promotable_room_media_burst(room_key, room_gate.queue, groups, key.thread_id)
                for groups in self._queued_windows(room_gate, include_barriers=False)
                if any(
                    self._queued_event_is_thread_root_media(item, key.thread_id) for group in groups for item in group
                )
            ),
            [],
        )
        if not burst:
            return None

        self._remove_admissions(room_gate, burst)
        thread_gate = self._get_or_create_gate(key)
        for item in burst:
            self._insert_queued_event(thread_gate, item)
        self._schedule_drain(room_key, room_gate)
        return thread_gate

    def _gate_for_admission(self, key: CoalescingKey) -> _GateEntry:
        """Return the gate that owns an admission, promoting a pending media root when needed."""
        if (gate := self._gates.get(key)) is not None:
            return gate
        return self._promote_pending_room_media(key) or self._get_or_create_gate(key)

    def _current_drain_context(self, gate: _GateEntry | None = None) -> _DrainContext | None:
        if gate is not None and gate.drain_context is not None:
            return gate.drain_context
        return self._active_drain_context

    @staticmethod
    def _is_bounded_drain(context: _DrainContext | None) -> bool:
        return context is not None and context.shutdown_budget is not None

    @staticmethod
    def _gate_work_count(gate: _GateEntry) -> int:
        return len(gate.queue) + len(gate.claimed_admissions)

    async def _wait_for_lane_slots(self, gate: _GateEntry, slots: list[LaneSlot]) -> None:
        """Wait for undelivered same-sender ingress, releasing it on bounded drains."""
        reported_stall = False
        while True:
            unsettled = [slot for slot in slots if not slot.settled.is_set()]
            if not unsettled:
                return
            drain_context = self._current_drain_context(gate)
            if not self._is_bounded_drain(drain_context):
                reported_stall = await self._await_lane_settlement(
                    unsettled,
                    reported_stall=reported_stall,
                )
                continue
            assert drain_context is not None
            try:
                await asyncio.wait_for(
                    asyncio.gather(*(slot.settled.wait() for slot in unsettled)),
                    timeout=drain_context.remaining_seconds(),
                )
            except TimeoutError:
                await self._abandon_lane_slots(unsettled, drain_context)
                return

    @staticmethod
    async def _await_lane_settlement(slots: list[LaneSlot], *, reported_stall: bool) -> bool:
        """Await undelivered slots, reporting once when the wait stops looking live.

        The wait itself stays unbounded: a burst that is still resolving must
        still be coalesced with. Only its silence is bounded, so a lane that
        will never settle leaves a record instead of an admitted batch that
        nothing ever dispatches.
        """
        settled = asyncio.gather(*(slot.settled.wait() for slot in slots))
        if reported_stall:
            await settled
            return True
        try:
            async with asyncio.timeout(_LANE_WAIT_STALL_SECONDS):
                await settled
        except TimeoutError:
            logger.warning(
                "coalescing_gate_lane_wait_stalled",
                room_id=slots[0].room_id,
                sender_id=slots[0].sender_id,
                unsettled_slot_count=len(slots),
                waited_seconds=_LANE_WAIT_STALL_SECONDS,
            )
            return True
        return False

    async def _abandon_lane_slots(self, slots: list[LaneSlot], drain_context: _DrainContext) -> None:
        for slot in slots:
            if slot.settled.is_set():
                continue
            outcome = await self._lanes.abandon_slot(
                slot,
                ready_timeout_seconds=drain_context.remaining_seconds(),
            )
            drain_context.result.released_reservation_count += 1
            drain_context.result.cancelled_unready_count += outcome.cancelled_unready_count
            drain_context.result.dropped_ready_count += outcome.dropped_ready_count

    @staticmethod
    def _oldest_pending_age_ms(gate: _GateEntry) -> float | None:
        pending = [*gate.claimed_admissions, *gate.queue]
        if not pending:
            return None
        oldest_enqueue_time = min(queued.received_at for queued in pending)
        return elapsed_ms_since(oldest_enqueue_time, clock=time.time)

    @staticmethod
    def _oldest_pending_events_age_ms(pending_events: list[PendingEvent]) -> float:
        oldest_enqueue_time = min(pending_event.enqueue_time for pending_event in pending_events)
        return elapsed_ms_since(oldest_enqueue_time, clock=time.time)

    @staticmethod
    def _source_event_ids(pending_events: list[PendingEvent]) -> list[str]:
        return [pending_event.event.event_id for pending_event in pending_events]

    @staticmethod
    def _queued_kind(queued: _QueuedEvent) -> QueueKind:
        return queue_kind(queued.ready_result.pending_event)

    @staticmethod
    def _claim_front_events(gate: _GateEntry, count: int) -> list[_QueuedEvent]:
        gate.claimed_admissions = [gate.queue.popleft() for _ in range(count)]
        return gate.claimed_admissions

    @staticmethod
    def _claim_turn(gate: _GateEntry, turn: list[_QueuedEvent]) -> list[_QueuedEvent]:
        if all(queued is item for queued, item in zip(gate.queue, turn, strict=False)):
            return CoalescingGate._claim_front_events(gate, len(turn))
        CoalescingGate._remove_admissions(gate, turn)
        gate.claimed_admissions = turn
        return turn

    @staticmethod
    def _remove_admissions(gate: _GateEntry, admissions: list[_QueuedEvent]) -> None:
        # A send may surround unselected events; leave those in receipt order.
        removed = {id(item) for item in admissions}
        remaining = [item for item in gate.queue if id(item) not in removed]
        gate.queue.clear()
        gate.queue.extend(remaining)

    @staticmethod
    def _clear_claimed_admissions(gate: _GateEntry, admissions: list[_QueuedEvent]) -> None:
        if gate.claimed_admissions is admissions:
            gate.claimed_admissions = []

    @staticmethod
    def _insert_queued_event(gate: _GateEntry, admission: _QueuedEvent) -> None:
        order = (admission.yields, admission.receipt_time)
        for index, queued in enumerate(gate.queue):
            if order < (queued.yields, queued.receipt_time):
                gate.queue.insert(index, admission)
                return
        gate.queue.append(admission)

    @staticmethod
    def _group_submissions(window: Iterable[_QueuedEvent]) -> list[list[_QueuedEvent]]:
        return submission_groups(
            window,
            pending_event=lambda item: item.pending_event,
        )

    @staticmethod
    def _submission_address(group: list[_QueuedEvent]) -> PendingEvent:
        return submission_address([item.pending_event for item in group])

    def _queued_windows(self, gate: _GateEntry, *, include_barriers: bool = True) -> Iterator[list[list[_QueuedEvent]]]:
        # A bypass separates independent sends, not the parts of one send.
        for _, entries in groupby(gate.queue, key=lambda item: item.yields):
            groups = self._group_submissions(entries)
            for kind, window in groupby(groups, key=lambda group: self._queued_kind(group[0])):
                if kind is QueueKind.NORMAL:
                    yield list(window)
                elif include_barriers:
                    yield from ([group] for group in window)

    @staticmethod
    def _events_in_queue_order(
        queued: Iterable[_QueuedEvent],
        groups: list[list[_QueuedEvent]],
    ) -> list[_QueuedEvent]:
        selected = {id(item) for group in groups for item in group}
        return list(islice((item for item in queued if id(item) in selected), len(selected)))

    def _front_run(
        self,
        key: CoalescingKey,
        gate: _GateEntry,
        *,
        max_receipt_time: float | None = None,
    ) -> list[list[_QueuedEvent]]:
        """Return the eligible front run in logical send order."""
        groups = next(self._queued_windows(gate))
        # The window admits independent sends by their opener; it never cuts off a ready part of one.
        if max_receipt_time is not None:
            groups = list(takewhile(lambda group: group[0].receipt_time <= max_receipt_time, groups))
        if not is_active_follow_up_coalescing_key(key):
            groups = groups[: self._run_limit(key, groups)]
        return groups

    @staticmethod
    def _turn_group_count(
        groups: list[list[_QueuedEvent]],
        *,
        backlog: bool,
        promoting: bool = False,
        submission_timed_out: bool = False,
    ) -> int:
        """Apply the existing live and requester/address boundaries to whole sends, not their individual parts."""
        identity = groups[0][0].pending_event.facts.run_identity
        front_marker = submission_marker(groups[0][-1].pending_event)
        open_front = front_marker is not None and front_marker.more
        expired_open = open_front and submission_timed_out
        addressing: bool | None = None
        captions = CoalescingGate._legacy_captions(groups)
        immediate_count = 0
        for index, group in enumerate(groups):
            pending = group[-1].pending_event
            marker = submission_marker(pending) if index else front_marker
            if pending.facts.run_identity != identity:
                return index
            text = pending_event_is_text(pending)
            if index and (
                (marker is not None and marker.more)
                # At expiry take ready text, but don't cut off another upload's own window.
                or (open_front and not (backlog or promoting or (expired_open and len(group) == 1 and text)))
            ):
                return index
            ordinary_address = pending_event_addressing(pending)
            if promoting and index and (marker is not None or (open_front and ordinary_address is not None)):
                return index
            if not (backlog or expired_open) and text and pending.text_debounce_seconds > 0 and marker is None:
                if immediate_count:
                    return immediate_count
            elif text:
                immediate_count = index + 1
            if marker is not None:
                event_addressing = None if promoting and marker.more else CoalescingGate._submission_for_another(group)
            else:
                event_addressing = ordinary_address if ordinary_address is not None else id(group[0]) in captions
            if addressing is not None and event_addressing != addressing:
                return index
            addressing = event_addressing
        return len(groups)

    @staticmethod
    def _submission_for_another(group: list[_QueuedEvent]) -> bool:
        return bool(CoalescingGate._submission_address(group).event.for_another_participant)

    def _enqueue_path(self, kind: QueueKind, pending_event: PendingEvent) -> str:
        if kind is QueueKind.BYPASS:
            return "bypass"
        if (submission := submission_marker(pending_event)) is not None:
            return "submission_hold" if submission.more else "submission_complete"
        if self._debounce_seconds() <= 0:
            return "zero_debounce"
        if pending_event_is_text(pending_event):
            return "text_immediate"
        return "debounce_schedule"

    def _log_enqueue(
        self,
        key: CoalescingKey,
        gate: _GateEntry,
        *,
        enqueue_start: float,
        path: str,
        source_kind: str | None,
    ) -> None:
        logger.debug(
            "coalescing_gate_enqueue",
            room_id=key.room_id,
            thread_id=key.thread_id,
            requester_user_id=coalescing_owner_log_label(key.owner),
            path=path,
            source_kind=source_kind,
            pending_count=self._gate_work_count(gate),
            oldest_pending_age_ms=self._oldest_pending_age_ms(gate),
            duration_ms=elapsed_ms_since(enqueue_start),
        )

    def _log_enqueued_event(
        self,
        key: CoalescingKey,
        pending_event: PendingEvent,
        *,
        pending_count: int,
    ) -> None:
        logger.info(
            "coalescing_gate_message_enqueued",
            room_id=key.room_id,
            thread_id=key.thread_id,
            requester_user_id=coalescing_owner_log_label(key.owner),
            event_id=pending_event.event.event_id,
            pending_count=pending_count,
            source_kind=pending_event.facts.source_kind,
            timing_scope=event_timing_scope(pending_event.event.event_id),
        )

    def _flush_diagnostics(
        self,
        key: CoalescingKey,
        pending_events: list[PendingEvent],
    ) -> _FlushDiagnostics:
        marker = submission_marker(pending_events[0])
        if marker is not None and marker.more:
            front_group = submission_groups(pending_events, pending_event=lambda pending: pending)[0]
            marker = submission_marker(front_group[-1])
        turn = build_prepared_turn(
            key,
            pending_events,
            queues_other_run=partial(
                self.queues_other_run,
                key,
                follows_open_send=marker is not None and marker.more,
            ),
            queued_close_blocks_supersession=partial(
                self.queued_close_blocks_supersession,
                key.room_id,
                protect_media=any(pending.event.raw_event is not None for pending in pending_events),
            ),
            # Follow-ups held back by a requester split waited on the response that just
            # finished; left pending, their notices would cut this turn short and hand its
            # unfinished work to the next requester's turn.
            queued_follow_up_notices=(
                tuple(
                    pending_event.notice
                    for pending_event in self._queued_pending_events(key)
                    if pending_event.notice is not None
                )
                if is_active_follow_up_coalescing_key(key)
                else ()
            ),
            timestamp_formatter=self._timestamp_formatter,
        )
        pending_count = len(pending_events)
        timing_scope = event_timing_scope(turn.event.event_id)
        return _FlushDiagnostics(
            turn=turn,
            pending_count=pending_count,
            timing_scope=timing_scope,
            log_context={
                "room_id": key.room_id,
                "thread_id": key.thread_id,
                "requester_user_id": coalescing_owner_log_label(key.owner),
                "pending_count": pending_count,
                "oldest_pending_age_ms": self._oldest_pending_events_age_ms(pending_events),
                "source_event_ids": self._source_event_ids(pending_events),
                "timing_scope": timing_scope,
            },
        )

    @staticmethod
    def _log_flush_finished(
        flush_context: dict[str, object],
        *,
        flush_start: float,
        outcome: str,
    ) -> None:
        duration_ms = elapsed_ms_since(flush_start)
        log_context = {
            **flush_context,
            "duration_ms": duration_ms,
            "outcome": outcome,
        }
        if duration_ms >= _COALESCING_FLUSH_WARNING_SECONDS * 1000:
            logger.warning("coalescing_gate_flush_slow", **log_context)
            return
        logger.info("coalescing_gate_flush_finished", **log_context)

    def _ensure_drain_task(self, key: CoalescingKey, gate: _GateEntry) -> None:
        if gate.drain_task is not None and not gate.drain_task.done():
            return
        gate.drain_task = asyncio.create_task(
            self._drain_gate(key, gate),
            name=f"coalescing_drain:{key.room_id}:{key.thread_id or 'room'}:{coalescing_owner_log_label(key.owner)}",
        )

    def _schedule_drain(self, key: CoalescingKey, gate: _GateEntry) -> None:
        self._ensure_drain_task(key, gate)
        self._wake(gate)

    @staticmethod
    def _wake(gate: _GateEntry) -> None:
        gate.wake_generation += 1
        gate.wake_event.set()

    def _record_enqueue(
        self,
        key: CoalescingKey,
        gate: _GateEntry,
        pending_event: PendingEvent,
        enqueue_start: float,
        *,
        path: str,
        flush_outcome: str | None = None,
    ) -> None:
        self._log_enqueued_event(
            key,
            pending_event,
            pending_count=self._gate_work_count(gate),
        )
        self._log_enqueue(
            key,
            gate,
            enqueue_start=enqueue_start,
            path=path,
            source_kind=pending_event.facts.source_kind,
        )
        emit_elapsed_timing(
            "coalescing_gate.enqueue",
            enqueue_start,
            path=path,
            source_kind=pending_event.facts.source_kind,
            pending_count=self._gate_work_count(gate),
            flush_outcome=flush_outcome,
            oldest_pending_age_ms=self._oldest_pending_age_ms(gate),
            timing_scope=event_timing_scope(pending_event.event.event_id),
        )

    @staticmethod
    def _matching_submission_markers(anchor: _QueuedEvent, queue: Iterable[_QueuedEvent]) -> Iterator[SubmissionMarker]:
        if (marker := submission_marker(anchor.pending_event)) is None:
            return
        identity = submission_key(anchor.pending_event, marker)
        for item in queue:
            if (
                item.yields == anchor.yields
                and (part := submission_marker(item.pending_event)) is not None
                and submission_key(item.pending_event, part) == identity
            ):
                yield part

    def _joins_queued_submission(self, key: CoalescingKey, admission: _QueuedEvent) -> bool:
        if (gate := self._gates.get(key)) is None:
            return False
        earlier = (item for item in reversed(gate.queue) if item.receipt_time <= admission.receipt_time)
        previous = next(self._matching_submission_markers(admission, earlier), None)
        return previous is not None and previous.more

    def _open_submission(self, gate: _GateEntry, tail: _QueuedEvent) -> SubmissionMarker | None:
        marker = submission_marker(tail.pending_event)
        if marker is not None and marker.more:
            following = dropwhile(lambda item: item is not tail, gate.queue)
            # A standalone closer ends the hold without joining the turn.
            if all(part.more for part in self._matching_submission_markers(tail, following)):
                return marker
        return None

    @staticmethod
    def _caption_can_follow(upload: PendingEvent, caption: PendingEvent) -> bool:
        return upload.event.sender == caption.event.sender and upload.facts.run_identity == caption.facts.run_identity

    @staticmethod
    def _legacy_captions(groups: list[list[_QueuedEvent]]) -> set[int]:
        """Find unmarked uploads followed by an adjacent caption for another participant."""
        captions: set[int] = set()
        caption = None
        for group in reversed(groups):
            item = group[-1]
            pending = item.pending_event
            addressing = pending_event_addressing(pending)
            if submission_marker(pending) is not None or addressing is False:
                caption = None
            elif addressing is True:
                caption = pending
            elif caption is not None and CoalescingGate._caption_can_follow(pending, caption):
                captions.add(id(item))
            else:
                caption = None
        return captions

    def _queued_notice_addresses(self, gate: _GateEntry) -> dict[str, PendingEvent]:
        return {
            group[-1].pending_event.event.event_id: self._submission_address(group)
            for window in self._queued_windows(gate)
            for group in window
            if group[-1].pending_event.refresh_submission_notice is not None
        }

    def refresh_queued_notices(
        self,
        key: CoalescingKey,
        revised_source_id: str,
        *,
        previous_addresses: dict[str, PendingEvent] | None = None,
    ) -> None:
        """Signal completed sends at their projected address, including a close split out by an edit."""
        if (gate := self._gates.get(key)) is None:
            return
        for groups in self._queued_windows(gate):
            captions = self._legacy_captions(groups)
            for group in groups:
                if (notice := group[0].pending_event.notice) is not None:
                    notice.set_other_agent_caption(id(group[0]) in captions)
                closer = group[-1].pending_event
                if (refresh := closer.refresh_submission_notice) is None:
                    continue
                address = self._submission_address(group)
                source = closer.event.event_id
                if revised_source_id in (source, address.event.event_id) or (
                    previous_addresses is not None and previous_addresses.get(source, address) is not address
                ):
                    refresh(closer, address)

    def queued_close_blocks_supersession(
        self,
        room_id: str,
        source_event_id: str,
        *,
        protect_media: bool,
    ) -> bool | None:
        """Return whether a queued close can be ruled out as a replacement for the current turn."""
        for key, gate in self._gates.items():
            if key.room_id == room_id:
                for window in self._queued_windows(gate):
                    for group in window:
                        if group[-1].source_event_id == source_event_id:
                            # A multipart close is not a standalone request that can replace this turn's attachments.
                            if protect_media and len(group) > 1:
                                return True
                            return pending_event_addressing(self._submission_address(group))
        return None

    def _busy_conversation_key(self, key: CoalescingKey, admission: _QueuedEvent) -> CoalescingKey:
        """Keep queued submissions together; otherwise route busy ingress to the follow-up queue."""
        if is_active_follow_up_coalescing_key(key):
            return key
        pending_event = admission.pending_event
        event = pending_event.event
        if self._joins_queued_submission(key, admission):
            return key
        if pending_event.claim is not None and pending_event.claim.prepares_replay(key.room_id, key.thread_id):
            return key
        active_response = self._conversation_is_busy(key)
        preparing = (
            self._is_preparing_replay is not None
            and self._key_is_single_conversation(key)
            and self._is_preparing_replay(key.room_id, key.thread_id)
        )
        follow_up_key = active_follow_up_coalescing_key(key.room_id, key.thread_id)
        # An idle notification wakes the follow-up drain, but it may not have claimed its queue yet.
        backlog = (
            bool(self._queued_pending_events(follow_up_key))
            if self._queued_kind(admission) is QueueKind.NORMAL
            else self._joins_queued_submission(follow_up_key, admission)
        )
        if not (active_response or preparing or backlog):
            return key
        if (
            pending_event.facts.origin.blocks_unmentioned_managed_sender
            and event.raw_event is None
            and event.for_another_participant is not False
            and not any(queued.event.sender == event.sender for queued in self._queued_pending_events(follow_up_key))
        ):
            # An agent's text that does not mention this agent is settled as chatter when dispatched, so it does not
            # wait for the response. An upload still waits, since a caption that mentions this agent may follow, and so
            # does a message from a sender already waiting here, such as the next segment of a split reply.
            return key
        if (active_response or backlog) and not source_kind_bypasses_coalescing(pending_event.facts.source_kind):
            pending_event.event = replace(pending_event.event, active_follow_up=True)
        return follow_up_key

    async def admit(
        self,
        key: CoalescingKey,
        *,
        ready_result: ReadyPendingEvent,
        received_at: float | None = None,
        receipt_time: float | None = None,
        source_event_id: str | None = None,
        lane_slot: LaneSlot | None = None,
    ) -> None:
        """Admit one ready, conversation-assigned event under its coalescing key.

        The busy-conversation check and the enqueue happen synchronously on the
        event loop, so an admission can never race a response start or finish.
        """
        enqueue_start = time.monotonic()
        pending_event = ready_result.pending_event
        claim = pending_event.claim
        admission = _QueuedEvent(
            received_at=received_at if received_at is not None else time.time(),
            receipt_time=receipt_time if receipt_time is not None else time.monotonic(),
            source_event_id=source_event_id,
            ready_result=ready_result,
            lane_slot=lane_slot,
            yields=pending_event.facts.origin.automation_origin is not None
            and (claim is None or not claim.prepares_replay(key.room_id, key.thread_id)),
        )
        key = self._busy_conversation_key(key, admission)
        gate = self._gate_for_admission(key)
        self._insert_queued_event(gate, admission)
        mark_pipeline_timing(get_dispatch_pipeline_timing(pending_event.event.source), "gate_admitted")
        self._schedule_drain(key, gate)
        kind = self._queued_kind(admission)
        self.refresh_queued_notices(key, pending_event.event.event_id)
        path = self._enqueue_path(kind, pending_event)
        self._record_enqueue(
            key,
            gate,
            pending_event,
            enqueue_start,
            path=path,
            flush_outcome="scheduled_drain" if path == "zero_debounce" else None,
        )

    async def drain_all(
        self,
        *,
        ready_timeout_seconds: float | None = None,
        shutdown_budget: ShutdownBudget | None = None,
        shutdown_intent: RuntimeShutdownIntent = GENERIC_SHUTDOWN,
    ) -> CoalescingDrainResult:
        """Flush every active gate and await owned drain tasks."""
        if ready_timeout_seconds is not None and shutdown_budget is not None:
            message = "provide either a ready timeout or a shutdown budget, not both"
            raise ValueError(message)
        if shutdown_budget is None and ready_timeout_seconds is not None:
            shutdown_budget = ShutdownBudget.start(ready_timeout_seconds)
        drain_context = _DrainContext(
            shutdown_budget=shutdown_budget,
            result=_MutableDrainResult(),
            shutdown_intent=shutdown_intent,
        )
        return await _CoalescingDrainCoordinator(self, drain_context).run()

    async def _wait_for_deadline(self, gate: _GateEntry, deadline: float) -> bool:
        """Return True when ingress woke the drain before the deadline."""
        while True:
            delay = deadline - time.monotonic()
            if delay <= 0:
                return False
            wake_generation = gate.wake_generation
            gate.wake_event.clear()
            if gate.deadline != deadline or gate.wake_generation != wake_generation:
                return True
            try:
                await asyncio.wait_for(gate.wake_event.wait(), timeout=delay)
            except TimeoutError:
                return False
            else:
                return True

    def _normal_front(self, gate: _GateEntry) -> _QueuedEvent | None:
        if gate.queue and self._queued_kind(gate.queue[0]) is QueueKind.NORMAL:
            return gate.queue[0]
        return None

    def _open_successor_can_join_upload(
        self,
        gate: _GateEntry,
        upload: PendingEvent,
        successor: list[_QueuedEvent],
    ) -> bool:
        """An open send may still close into the unmarked upload's live turn."""
        return (
            not pending_event_is_text(upload)
            and pending_event_addressing(upload) is not True
            and self._caption_can_follow(upload, successor[0].pending_event)
            and not self._submission_for_another(successor)
            and self._open_submission(gate, successor[-1]) is not None
        )

    async def _wait_for_debounce(self, key: CoalescingKey, gate: _GateEntry) -> _DebounceWaitResult:
        """Use one submission hold in both live and follow-up queues; other busy follow-ups are ready at idle."""
        gate.phase = _GatePhase.DEBOUNCE
        front = self._normal_front(gate)
        backlog = is_active_follow_up_coalescing_key(key)
        split_reply_led = not backlog and front is not None and await self._wait_for_front_split_reply(gate)
        while front is not None and self._normal_front(gate) is front:
            if split_reply_led or self._is_shutting_down() or gate.drain_all_requested:
                break
            groups = self._front_run(key, gate)
            tail = groups[0][-1]
            submission = self._open_submission(gate, tail)
            if submission is not None:
                quiet_deadline = tail.receipt_time + _SUBMISSION_WAIT_SECONDS
            else:
                count = self._turn_group_count(groups, backlog=backlog)
                tail = groups[count - 1][-1]
                submission = submission_marker(tail.pending_event)
                if (
                    backlog
                    or submission is not None
                    or (
                        count < len(groups)
                        and not self._open_successor_can_join_upload(gate, tail.pending_event, groups[count])
                    )
                ):
                    break
                debounce_seconds = (
                    tail.pending_event.text_debounce_seconds
                    if pending_event_is_text(tail.pending_event)
                    else self._debounce_seconds()
                )
                if debounce_seconds <= 0:
                    break
                selected = {id(item) for group in groups for item in group}
                boundary = next((item for item in gate.queue if id(item) not in selected), None)
                latest = front.receipt_time
                # An open successor can close into this turn, but cannot extend the preceding upload's window.
                for item in self._events_in_queue_order(gate.queue, groups[:count])[1:]:
                    if item.receipt_time > latest + debounce_seconds:
                        break
                    latest = item.receipt_time
                quiet_deadline = latest + debounce_seconds
                if boundary is not None and not boundary.yields:
                    return _DebounceWaitResult(quiet_deadline=quiet_deadline)
            gate.deadline = quiet_deadline
            if not await self._wait_for_deadline(gate, quiet_deadline):
                return _DebounceWaitResult(
                    quiet_deadline=quiet_deadline,
                    submission_timed_out=submission is not None,
                )
        gate.deadline = time.monotonic()
        return _DebounceWaitResult(quiet_deadline=gate.deadline)

    async def _wait_for_front_split_reply(self, gate: _GateEntry) -> bool:
        """Wait while the split reply leading the queue misses segments, and return whether one leads it."""
        split = self._split_reply(gate.queue)
        if split is None:
            return False
        front = gate.queue[0]
        while split is not None and split.waits and not (self._is_shutting_down() or gate.drain_all_requested):
            gate.deadline = split.until
            await self._wait_for_deadline(gate, split.until)
            if self._normal_front(gate) is not front:
                break
            split = self._split_reply(gate.queue)
        return True

    @staticmethod
    def _split_reply(queued: Iterable[_QueuedEvent]) -> _FrontSplitReply | None:
        """Return the split reply whose first segment leads the queue, with the continuations queued behind it."""
        following = iter(queued)
        if (front := next(following, None)) is None:
            return None
        first = split_reply_segment(front.pending_event)
        if first is None or first.count is None:
            return None
        continuations = [
            (segment := split_reply_segment(item.pending_event)) is not None
            and segment.count is None
            and segment.delivery == first.delivery
            for item in following
        ]
        # The turn takes the segments right behind the first; one whose segments interleave with another reply's waits
        # no longer once all have arrived, and its segments then answer as they come.
        length = 1 + next((index for index, joins in enumerate(continuations) if not joins), len(continuations))
        until = front.receipt_time + _SPLIT_REPLY_WAIT_SECONDS
        arrived = 1 + sum(continuations)
        return _FrontSplitReply(length=length, waits=arrived < first.count and time.monotonic() < until, until=until)

    def _run_limit(
        self,
        key: CoalescingKey,
        groups: list[list[_QueuedEvent]],
        start: int = 0,
        *,
        send_burst_at: Callable[[int], tuple[int, int]] | None = None,
    ) -> int | None:
        """Return how many front sends may share one turn, or None for the whole front run.

        A split reply's segments share one turn, wherever it was sent.
        A thread, or a room treated as one conversation, batches its whole front run.
        Otherwise each room-level message starts its own conversation, so only a
        burst whose messages were each sent within the debounce window of the
        previous one, and that holds voice or media, shares a turn.
        """
        if (split := self._split_reply(groups[index][0] for index in range(start, len(groups)))) is not None:
            return split.length
        if self._key_is_single_conversation(key):
            return None
        end, last_batchable = self._room_send_burst(groups, start) if send_burst_at is None else send_burst_at(start)
        return end - start if last_batchable >= start else 1

    def _room_send_burst(self, groups: list[list[_QueuedEvent]], start: int) -> tuple[int, int]:
        """Return the exclusive send-burst end and the last batchable send index (-1 if none)."""
        window_seconds = max(self._debounce_seconds(), 0.0)
        last_batchable = -1
        previous = None
        for index in range(start, len(groups)):
            group = groups[index]
            pending = group[0].pending_event
            if previous is not None and not pending_events_sent_together(
                previous,
                pending,
                window_seconds=window_seconds,
            ):
                return index, last_batchable
            if any(self._queued_event_allows_room_scope_batching(item) for item in group):
                last_batchable = index
            previous = group[-1].pending_event
        return len(groups), last_batchable

    def _log_dispatch_failure(
        self,
        key: CoalescingKey,
        gate: _GateEntry,
        error: BaseException,
    ) -> None:
        logger.exception(
            "Coalescing drain failed",
            room_id=key.room_id,
            thread_id=key.thread_id,
            requester_user_id=coalescing_owner_log_label(key.owner),
            pending_count=self._gate_work_count(gate),
            oldest_pending_age_ms=self._oldest_pending_age_ms(gate),
            exception_type=error.__class__.__name__,
            error_message="Coalesced dispatch failed.",
        )

    async def _dispatch_events(
        self,
        key: CoalescingKey,
        gate: _GateEntry,
        pending_events: list[PendingEvent],
    ) -> str:
        """Dispatch a claimed batch."""
        flush_start = time.monotonic()
        gate.phase = _GatePhase.IN_FLIGHT
        gate.deadline = None
        pending_count = len(pending_events)
        timing_scope = event_timing_scope(pending_events[-1].event.event_id)
        log_context: dict[str, object] = {
            "room_id": key.room_id,
            "thread_id": key.thread_id,
            "requester_user_id": coalescing_owner_log_label(key.owner),
            "pending_count": pending_count,
            "oldest_pending_age_ms": self._oldest_pending_events_age_ms(pending_events),
            "source_event_ids": self._source_event_ids(pending_events),
            "timing_scope": timing_scope,
        }
        dispatched = False
        try:
            diagnostics = self._flush_diagnostics(key, pending_events)
            pending_count = diagnostics.pending_count
            timing_scope = diagnostics.timing_scope
            log_context = diagnostics.log_context
            logger.info("coalescing_gate_flush_started", **log_context)
            dispatch_turn_start = time.monotonic()
            await self._dispatch_turn(diagnostics.turn)
            dispatched = True
            emit_elapsed_timing(
                "coalescing_gate.flush.dispatch_batch",
                dispatch_turn_start,
                pending_count=pending_count,
                timing_scope=timing_scope,
            )
            return "dispatched"
        finally:
            outcome = "dispatched" if dispatched else "failed"
            emit_elapsed_timing(
                "coalescing_gate.flush",
                flush_start,
                outcome=outcome,
                pending_count=pending_count,
                timing_scope=timing_scope,
            )
            self._log_flush_finished(
                log_context,
                flush_start=flush_start,
                outcome=outcome,
            )
            gate.phase = _GatePhase.DEBOUNCE
            gate.deadline = None

    async def _dispatch_claimed_events(
        self,
        key: CoalescingKey,
        gate: _GateEntry,
        segment_owner: ClaimedSegmentOwner,
    ) -> bool:
        try:
            with turn_dispatch_recovery_scope(
                active=any(
                    pending_event.event.turn_dispatch_recovery for pending_event in segment_owner.pending_events
                ),
            ):
                await self._dispatch_events(key, gate, segment_owner.pending_events)
        except asyncio.CancelledError:
            segment_owner.close_once()
            # Bounded abandonment clears drain_task after accounting for cancellation.
            if gate.drain_task is not None and (drain_context := self._current_drain_context(gate)) is not None:
                drain_context.result.dispatch_cancelled_count += 1
            raise
        except Exception as error:
            segment_owner.close_once()
            drain_context = self._current_drain_context(gate)
            if type(error) is ResponseAdmissionRefusedError and (
                self._is_shutting_down()
                or (drain_context is not None and drain_context.shutdown_intent == ORDERLY_SHUTDOWN)
            ):
                if drain_context is not None:
                    drain_context.result.admission_deferred_count += 1
            else:
                if drain_context is not None:
                    drain_context.result.dispatch_failure_count += 1
                self._log_dispatch_failure(key, gate, error)
            return False
        else:
            return True

    async def _dispatch_claim(
        self,
        key: CoalescingKey,
        gate: _GateEntry,
        admissions: list[_QueuedEvent],
    ) -> None:
        """Dispatch one claimed admission set with one cleanup owner."""
        pending_events = [admission.pending_event for admission in admissions]
        segment_owner: ClaimedSegmentOwner | None = None
        dispatched = False
        try:
            segment_owner = ClaimedSegmentOwner(pending_events=pending_events)
            dispatched = await self._dispatch_claimed_events(key, gate, segment_owner)
        except BaseException:
            if segment_owner is not None:
                closed_before = segment_owner.closed
                segment_owner.close_once()
                if not closed_before and (drain_context := self._current_drain_context(gate)) is not None:
                    drain_context.result.dropped_ready_count += len(segment_owner.pending_events)
            raise
        finally:
            self._clear_claimed_admissions(gate, admissions)
        if not dispatched and self._on_dispatch_failure is not None:
            self._on_dispatch_failure(key.room_id, tuple(pending.event.event_id for pending in pending_events))

    async def _dispatch_front_barrier(
        self,
        key: CoalescingKey,
        gate: _GateEntry,
        front: _QueuedEvent,
    ) -> bool:
        if self._queued_kind(front) is not QueueKind.BYPASS:
            return False
        # A silent wake with no thread targets the shared room timeline, not a new thread.
        parallel_root = self._allows_parallel_root_preparation(key) and not front.pending_event.facts.silent
        if parallel_root:
            if not await self._wait_for_root_preparation_capacity(gate, front):
                return True
        else:
            earlier = [task for task, (root_key, _) in self._root_dispatches.items() if root_key == key]
            if earlier:
                await asyncio.wait(earlier)
        # A lane can insert an earlier event, or an edit can change the front's kind.
        if not gate.queue or gate.queue[0] is not front or self._queued_kind(front) is not QueueKind.BYPASS:
            return True
        claimed_admissions = self._claim_front_events(gate, 1)
        if parallel_root:
            self._start_root_dispatch(key, gate, claimed_admissions)
        else:
            await self._dispatch_claim(key, gate, claimed_admissions)
        return True

    def _key_is_single_conversation(self, key: CoalescingKey) -> bool:
        # A top-level lane in a threaded room can collect unrelated roots.
        return key.thread_id is not None or (
            self._room_scope_is_single_conversation is not None and self._room_scope_is_single_conversation(key.room_id)
        )

    def _allows_parallel_root_preparation(self, key: CoalescingKey) -> bool:
        return not is_active_follow_up_coalescing_key(key) and not self._key_is_single_conversation(key)

    def _finish_root_dispatch(self, task: asyncio.Task[None]) -> None:
        key, gate = self._root_dispatches.pop(task)
        # A task cancelled before its first step never enters _dispatch_claim.
        if gate.claimed_admissions:
            close_pending_events([queued.pending_event for queued in gate.claimed_admissions])
        if not task.cancelled() and (error := task.exception()) is not None:
            if (context := self._current_drain_context(gate)) is not None:
                context.result.dispatch_failure_count += 1
            self._log_dispatch_failure(key, gate, error)

    def _start_root_dispatch(
        self,
        key: CoalescingKey,
        gate: _GateEntry,
        admissions: list[_QueuedEvent],
    ) -> None:
        root = _GateEntry(
            phase=_GatePhase.IN_FLIGHT,
            claimed_admissions=admissions,
            drain_context=self._current_drain_context(gate),
        )
        self._clear_claimed_admissions(gate, admissions)
        task = asyncio.create_task(
            self._dispatch_claim(key, root, admissions),
            name=f"root_preparation:{key.room_id}:{admissions[-1].source_event_id}",
        )
        root.drain_task = task
        self._root_dispatches[task] = (key, root)
        task.add_done_callback(self._finish_root_dispatch)

    async def _wait_for_root_preparation_capacity(self, gate: _GateEntry, front_before_wait: _QueuedEvent) -> bool:
        """Wait for capacity only while the same front still leads the queue."""
        while len(self._root_dispatches) >= _MAX_ROOT_PREPARATIONS:
            await asyncio.wait(self._root_dispatches, return_when=asyncio.FIRST_COMPLETED)
            if not gate.queue or gate.queue[0] is not front_before_wait:
                return False
        return True

    async def _dispatch_normal_after_debounce(  # noqa: C901 - selection and rechecks must precede the same claim
        self,
        key: CoalescingKey,
        gate: _GateEntry,
        debounce_result: _DebounceWaitResult,
    ) -> None:
        front = self._normal_front(gate)
        parallel_root = self._allows_parallel_root_preparation(key)
        if front is None or (parallel_root and not await self._wait_for_root_preparation_capacity(gate, front)):
            return
        await self._wait_for_follow_up_idle(key, gate)
        if self._normal_front(gate) is not front:
            return
        backlog = is_active_follow_up_coalescing_key(key)
        # The hold bounds waiting for a missing part, not which already-queued follow-ups may batch.
        cutoff = None if backlog else debounce_result.quiet_deadline
        groups = self._front_run(key, gate, max_receipt_time=cutoff)
        if not groups:
            return
        count = self._turn_group_count(
            groups,
            backlog=backlog,
            submission_timed_out=debounce_result.submission_timed_out,
        )
        front_tail = groups[0][-1]
        submission = self._open_submission(gate, front_tail)
        deadline = debounce_result.quiet_deadline
        lane_key = ReceiptLaneKey.for_coalescing_owner(key.room_id, key.owner)
        open_id = None
        if submission is not None:
            deadline = front_tail.receipt_time + _SUBMISSION_WAIT_SECONDS
            if (
                debounce_result.submission_timed_out
                and deadline > time.monotonic()
                and not (self._is_shutting_down() or gate.drain_all_requested)
            ):
                return  # The open tail advanced while waiting for capacity or conversation idle.
            # Even a bypass behind this turn cannot cut off its in-window, still preparing closer.
            open_id = submission.submission_id
            lane_key = ReceiptLaneKey(key.room_id, front_tail.pending_event.facts.lane_requester_id)
        elif submission_marker(groups[count - 1][-1].pending_event) is not None:
            lane_key = None  # A completed send does not hold the lane for another send.
        if lane_key is not None and await self._wait_for_unsettled_window(gate, lane_key, deadline, open_id):
            return

        turn = self._events_in_queue_order(gate.queue, groups[:count])
        if debounce_result.submission_timed_out and open_id is not None and deadline <= time.monotonic():
            logger.warning(
                "coalescing_gate_submission_timed_out",
                room_id=key.room_id,
                thread_id=key.thread_id,
                requester_user_id=front_tail.pending_event.facts.lane_requester_id,
                submission_id=open_id,
                pending_count=len(groups[0]),
                wait_seconds=_SUBMISSION_WAIT_SECONDS,
            )
        claimed_admissions = self._claim_turn(gate, turn)
        if parallel_root:
            self._start_root_dispatch(key, gate, claimed_admissions)
        else:
            await self._dispatch_claim(key, gate, claimed_admissions)
        if not gate.queue:
            gate.drain_all_requested = False

    async def _wait_for_unsettled_window(
        self,
        gate: _GateEntry,
        lane_key: ReceiptLaneKey,
        deadline: float,
        submission_id: str | None,
    ) -> bool:
        slots = self._lanes.undelivered_in_window(
            lane_key,
            before_or_at_receipt_time=deadline,
            exclude_slot_ids={id(item.lane_slot) for item in gate.queue if item.lane_slot is not None},
            submission_id=submission_id,
        )
        if not slots:
            return False
        await self._wait_for_lane_slots(gate, slots)
        return True

    async def _wait_for_follow_up_idle(self, key: CoalescingKey, gate: _GateEntry) -> None:
        drain_context = self._current_drain_context(gate)
        if (
            self._wait_for_thread_response_idle is not None
            # Only a follow-up backlog waits: it was queued behind the response that holds its conversation.
            and is_active_follow_up_coalescing_key(key)
            and not (self._is_shutting_down() or self._is_bounded_drain(drain_context))
        ):
            await self._wait_for_thread_response_idle(key.room_id, key.thread_id)

    async def _drain_gate_iteration(self, key: CoalescingKey, gate: _GateEntry) -> None:
        await self._wait_for_follow_up_idle(key, gate)
        if not gate.queue:
            return

        front = gate.queue[0]
        if await self._dispatch_front_barrier(key, gate, front):
            return

        debounce_result = await self._wait_for_debounce(key, gate)
        # A promotion can replace the front while either debounce wait is suspended.
        if not gate.queue or gate.queue[0] is not front:
            return
        await self._dispatch_normal_after_debounce(key, gate, debounce_result)

    async def _drain_gate_loop(self, key: CoalescingKey, gate: _GateEntry) -> None:
        while True:
            if not gate.queue:
                self._remove_gate(key)
                return
            await self._drain_gate_iteration(key, gate)

    def _finish_gate_drain(
        self,
        key: CoalescingKey,
        *,
        outcome: str,
        drain_start: float,
    ) -> None:
        current_gate = self._gates.get(key)
        if current_gate is not None:
            try:
                current_task = asyncio.current_task()
            except RuntimeError:
                current_task = None
            if current_gate.drain_task is current_task:
                current_gate.drain_task = None
            if self._gate_work_count(current_gate) == 0:
                self._remove_gate(key)
            elif outcome in {"failed", "cancelled"} and not self._is_shutting_down():
                self._ensure_drain_task(key, current_gate)
                self._wake(current_gate)
        logger.debug(
            "coalescing_drain_finish",
            room_id=key.room_id,
            thread_id=key.thread_id,
            requester_user_id=coalescing_owner_log_label(key.owner),
            outcome=outcome,
            pending_count=self._gate_work_count(current_gate) if current_gate is not None else 0,
            oldest_pending_age_ms=self._oldest_pending_age_ms(current_gate) if current_gate is not None else None,
            duration_ms=elapsed_ms_since(drain_start),
        )

    async def _drain_gate(self, key: CoalescingKey, gate: _GateEntry) -> None:
        """Own debounce and dispatch for one coalescing key."""
        drain_start = time.monotonic()
        outcome = "finished"
        logger.debug(
            "coalescing_drain_start",
            room_id=key.room_id,
            thread_id=key.thread_id,
            requester_user_id=coalescing_owner_log_label(key.owner),
            pending_count=self._gate_work_count(gate),
            oldest_pending_age_ms=self._oldest_pending_age_ms(gate),
        )
        try:
            await self._drain_gate_loop(key, gate)
        except asyncio.CancelledError:
            outcome = "cancelled"
            raise
        except Exception as error:
            outcome = "failed"
            if (drain_context := self._current_drain_context(gate)) is not None:
                drain_context.result.dispatch_failure_count += 1
            self._log_dispatch_failure(key, gate, error)
        finally:
            self._finish_gate_drain(key, outcome=outcome, drain_start=drain_start)


@dataclass
class _CoalescingDrainCoordinator:
    """Own one drain_all run across lanes and active gate drains."""

    gate: CoalescingGate
    context: _DrainContext

    def _prepare_gate(self, gate: _GateEntry) -> None:
        gate.drain_context = self.context
        gate.drain_all_requested = True
        gate.deadline = time.monotonic()

    def _cancel_non_in_flight_drain_tasks(self) -> list[asyncio.Task[None]]:
        if not self.gate._is_bounded_drain(self.context):
            return []
        cancelled_tasks: list[asyncio.Task[None]] = []
        for gate in self.gate._owned_gates():
            task = gate.drain_task
            if task is None or task.done() or gate.phase is _GatePhase.IN_FLIGHT:
                continue
            task.cancel()
            cancelled_tasks.append(task)
        return cancelled_tasks

    def _active_drain_tasks(self) -> list[asyncio.Task[None]]:
        return [
            gate.drain_task
            for gate in self.gate._owned_gates()
            if gate.drain_task is not None
            and (not gate.drain_task.done() or gate.drain_task in self.gate._root_dispatches)
        ]

    async def _abandon_gate_work_for_bounded_shutdown(self) -> None:
        if not self.gate._is_bounded_drain(self.context):
            return
        dropped_ready_count = 0
        cancelled_tasks = []
        for gate in self.gate._owned_gates():
            if gate.drain_task is not None and not gate.drain_task.done():
                request_task_cancel(gate.drain_task, cancel_source=self.context.shutdown_intent.cancel_source)
                cancelled_tasks.append(gate.drain_task)
                self.context.result.dispatch_cancelled_count += 1
                gate.drain_task = None
            admissions = [*gate.claimed_admissions, *gate.queue]
            for queued in admissions:
                queued.pending_event.close()
                dropped_ready_count += 1
            gate.claimed_admissions = []
            gate.queue.clear()
            gate.drain_all_requested = False
        if dropped_ready_count:
            self.context.result.dropped_ready_count += dropped_ready_count
        if cancelled_tasks:
            await asyncio.wait(cancelled_tasks, timeout=0)

    async def _drain_lanes(self) -> None:
        while True:
            slots = self.gate.lanes.unsettled_slots()
            if not slots:
                return
            if not self.gate._is_bounded_drain(self.context):
                await asyncio.gather(*(slot.settled.wait() for slot in slots))
                continue
            try:
                await asyncio.wait_for(
                    asyncio.gather(*(slot.settled.wait() for slot in slots)),
                    timeout=self.context.remaining_seconds(),
                )
            except TimeoutError:
                await self.gate._abandon_lane_slots(slots, self.context)
                return

    async def _await_active_drain_tasks(self) -> tuple[bool, bool]:
        """Await active drains; return (abandoned, still_pending)."""
        tasks_to_await = self._active_drain_tasks()
        if not tasks_to_await:
            return False, False
        if not self.gate._is_bounded_drain(self.context):
            await asyncio.gather(*tasks_to_await, return_exceptions=True)
            pending: set[asyncio.Task[None]] = set()
        else:
            done, pending = await asyncio.wait(tasks_to_await, timeout=self.context.remaining_seconds())
            if done:
                await asyncio.gather(*done, return_exceptions=True)
        if any(task.done() for task in self.gate._root_dispatches):
            # A terminal root's done callback may still own its claimed admissions.
            await asyncio.sleep(0)
        if not pending:
            return False, False
        if not any(
            gate.drain_task in pending and gate.phase is _GatePhase.IN_FLIGHT for gate in self.gate._owned_gates()
        ):
            return False, True
        await self._abandon_gate_work_for_bounded_shutdown()
        return True, False

    async def _drain_once(self) -> bool:
        await self._drain_lanes()
        for gate in self.gate._owned_gates():
            self._prepare_gate(gate)

        cancelled_tasks = [] if self.context.cancelled_initial_drain_tasks else self._cancel_non_in_flight_drain_tasks()
        self.context.cancelled_initial_drain_tasks = True
        if cancelled_tasks:
            await asyncio.gather(*cancelled_tasks, return_exceptions=True)

        for key, gate in list(self.gate._gates.items()):
            self._prepare_gate(gate)
            self.gate._ensure_drain_task(key, gate)
            self.gate._wake(gate)

        abandoned, active_pending = await self._await_active_drain_tasks()
        if abandoned:
            return True
        if active_pending:
            return False
        return self.gate.lanes.all_settled() and not self._active_drain_tasks()

    def _clear_context(self) -> None:
        for gate in self.gate._owned_gates():
            if gate.drain_context is self.context:
                gate.drain_context = None
        if self.gate._active_drain_context is self.context:
            self.gate._active_drain_context = None

    async def run(self) -> CoalescingDrainResult:
        self.gate._active_drain_context = self.context
        drain_completed = False
        try:
            while True:
                if await self._drain_once():
                    break
            await self._abandon_gate_work_for_bounded_shutdown()
            drain_completed = True
            return self.context.result.freeze()
        finally:
            self._clear_context()
            if drain_completed:
                self.gate._gates.clear()
