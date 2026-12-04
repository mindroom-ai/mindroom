"""Shared response lifecycle helpers."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager, contextmanager
from contextvars import Context, ContextVar
from copy import deepcopy
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, Literal, TypeVar

from mindroom import constants
from mindroom.ai_runtime import bind_mid_turn_gate, queued_message_signal_context
from mindroom.background_tasks import create_background_task
from mindroom.bot_runtime_view import RunPhase
from mindroom.cancellation import current_task_is_process_shutdown
from mindroom.dispatch_source import SILENT_SCHEDULE_SOURCE_KIND
from mindroom.final_delivery import (
    AwaitingApproval,
    Cancelled,
    Completed,
    Failed,
    Owed,
    Suppressed,
    Suppression,
    TurnEnd,
    hook_failure_reason,
    outcome_label,
)
from mindroom.hooks import (
    EVENT_MESSAGE_AFTER_RESPONSE,
    EVENT_MESSAGE_BEFORE_RESPONSE,
    EVENT_MESSAGE_CANCELLED,
    EVENT_MESSAGE_FINAL_RESPONSE_TRANSFORM,
    EVENT_TURN_ENDED,
    EVENT_TURN_PAUSED,
    EVENT_TURN_RESUMED,
    EVENT_TURN_STARTED,
    AfterResponseContext,
    BeforeResponseContext,
    CancelledResponseContext,
    CancelledResponseInfo,
    FinalResponseDraft,
    FinalResponseTransformContext,
    ResponseDraft,
    ResponseResult,
    TurnLifecycleContext,
    TurnOutcome,
    emit,
    emit_final_response_transform,
    emit_transform,
)
from mindroom.logging_config import get_logger
from mindroom.message_target import ResponseLifecycleKey
from mindroom.mid_turn import MidTurnMode, MidTurnOutcome, QueuedMessage, message_text_for_judgment
from mindroom.post_response_effects import apply_post_response_effects
from mindroom.response_admission import ResponseAdmissionRefusedError
from mindroom.scheduling.run_telemetry import MODEL_RUN_FAILED, record_schedule_outcome
from mindroom.scheduling.scheduled_run_records import record_silent_schedule_result_if_needed
from mindroom.streaming import is_error_ai_run, strip_matching_visible_tool_markers
from mindroom.tool_jobs.control import ReplyToolCalls, pending_human_messages_context

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable, Coroutine, Iterator, Mapping, Sequence

    from structlog.stdlib import BoundLogger

    from mindroom.bot_runtime_view import BotRuntimeView
    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.delivery_gateway import ResponseIdentity
    from mindroom.event_journal.approval_signals import ApprovalSignals, PausedReply
    from mindroom.final_delivery import FinalDeliveryOutcome, TurnEnding
    from mindroom.hooks import HookContextSupport, MessageEnvelope
    from mindroom.message_target import MessageTarget
    from mindroom.mid_turn import MidTurnGate
    from mindroom.post_response_effects import PostResponseEffectsDeps, ResponseOutcome
    from mindroom.run_telemetry import RunTelemetry, TurnTelemetry
    from mindroom.scheduling.run_telemetry import ScheduleReplyOutcome, ScheduleRunOutcome
    from mindroom.timing import DispatchPipelineTiming
    from mindroom.tool_system.events import ToolTraceEntry

logger = get_logger(__name__)

_LockedResponseResult = TypeVar("_LockedResponseResult")


@dataclass(slots=True)
class _ResponseLifecycleReservation:
    """One reply's place in its conversation: a begun turn, its notice to the running reply, and then the lock.

    A reply that reserves its place before it prepares queues for the lock in a task of its own; any other reply
    waits for the lock where it runs.
    """

    _coordinator: ResponseLifecycleCoordinator
    _lifecycle_key: ResponseLifecycleKey
    _conversation: _Conversation
    _notice: str | None
    _ready: asyncio.Event = field(default_factory=asyncio.Event)
    _acquire_task: asyncio.Task[None] | None = None
    _release_task: asyncio.Task[None] | None = None
    _owns_lock: bool = False
    _consumed: bool = False
    # False for work that is no reply: it takes this place with a pin on the conversation instead of a begun turn.
    _turn: bool = True

    def __post_init__(self) -> None:
        if not self._turn:
            self._conversation.pins += 1

    async def _acquire(self) -> None:
        try:
            if self._conversation.lock.locked():
                self._ready.set()
            await self._conversation.lock.acquire()
            self._owns_lock = True
        finally:
            self._ready.set()

    async def _wait_until_reserved(self) -> None:
        """Wait until this owner has acquired or queued on its lifecycle lock."""
        if self._acquire_task is None:
            self._acquire_task = asyncio.create_task(self._acquire())
        await self._ready.wait()

    def _consume(self, coordinator: ResponseLifecycleCoordinator, target: MessageTarget) -> None:
        """Transfer this reservation to its exact response lifecycle."""
        if self._coordinator is not coordinator:
            msg = "Response lifecycle reservation belongs to a different coordinator"
            raise ValueError(msg)
        if self._lifecycle_key != target.lifecycle_key:
            msg = "Response lifecycle reservation target does not match the response target"
            raise ValueError(msg)
        if self._consumed:
            msg = "Response lifecycle reservation was already consumed"
            raise RuntimeError(msg)
        self._consumed = True

    async def wait_until_acquired(self) -> None:
        """Wait until this place owns its lifecycle lock: in the queue it reserved early, or else right here."""
        await (self._acquire_task or self._acquire())

    def _consume_notice(self) -> None:
        if self._notice is None:
            return
        self._conversation.consume_waiting_human_message(self._notice)
        # A place taken where the reply runs withdraws the notice again as it ends: its source may be dispatched
        # a second time while it is answered, and that is no news to the next reply.
        if self._acquire_task is not None:
            self._notice = None

    async def _release(self) -> None:
        acquire_task = self._acquire_task
        if acquire_task is not None and not acquire_task.done():
            acquire_task.cancel()
            await asyncio.gather(acquire_task, return_exceptions=True)
        elif acquire_task is not None and not acquire_task.cancelled():
            # Nothing may have waited for the lock; a failure to queue for it is collected here instead.
            acquire_task.exception()
        if self._owns_lock:
            self._owns_lock = False
            self._conversation.lock.release()
        self._consume_notice()
        if self._turn:
            self._conversation.finish_response_turn()
        else:
            self._conversation.pins -= 1

    async def release(self) -> None:
        """Release or cancel this place exactly once.

        A place taken where the reply runs is free before this first suspends, so a cancelled reply never returns
        while it holds the lock. A place reserved early is freed a loop turn later, so ingress already due to run
        still finds the conversation busy.
        """
        if self._release_task is None:
            release = self._release()
            if self._acquire_task is None:
                self._release_task = asyncio.eager_task_factory(asyncio.get_running_loop(), release)
            else:
                self._release_task = asyncio.create_task(release)
        await asyncio.shield(self._release_task)


_current_response_lifecycle_reservation: ContextVar[_ResponseLifecycleReservation | None] = ContextVar(
    "current_response_lifecycle_reservation",
    default=None,
)


@contextmanager
def response_lifecycle_reservation_context(
    reservation: _ResponseLifecycleReservation,
) -> Iterator[None]:
    """Carry one detached response's lifecycle reservation into execution."""
    token = _current_response_lifecycle_reservation.set(reservation)
    try:
        yield
    finally:
        _current_response_lifecycle_reservation.reset(token)


async def _first_of(task: asyncio.Task[bool], event: asyncio.Event) -> None:
    """Wait until ``task`` finishes or ``event`` is set."""
    setting = asyncio.ensure_future(event.wait())
    try:
        await asyncio.wait({task, setting}, return_when=asyncio.FIRST_COMPLETED)
    finally:
        setting.cancel()
        await asyncio.gather(setting, return_exceptions=True)


@dataclass(slots=True)
class _WaitingEntry:
    message: QueuedMessage
    signaling: bool = True
    stopped_reply: bool = False  # Judge verdict on this text, not the composer's Steer.
    retained_stop: bool = False  # Earlier signaling cycles affect the follow-up, not the live steering badge.
    admitted_for_active_requester: bool = False
    explicit_steer: bool = False  # Latched even if an edit clears the badge's requester admission.
    hidden: bool = False

    @property
    def has_stopped_reply(self) -> bool:
        return self.stopped_reply or self.explicit_steer or self.retained_stop


@dataclass
class _Conversation:
    """One conversation: the lock its replies take in turn, the turns begun on it, and the human messages that wait.

    A begun turn that has not finished, which includes a pending approval, is what makes the conversation busy;
    the lock only serializes the replies.
    """

    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    _waiting_entries: dict[str, _WaitingEntry] = field(default_factory=dict)
    mid_turn_gate: MidTurnGate | None = None
    _active_response_turns: int = 0
    # Replaced on every change to signaling messages, so each waiter wakes once per change.
    _changed: asyncio.Event = field(default_factory=asyncio.Event)
    _idle_event: asyncio.Event = field(default_factory=asyncio.Event)
    active_requester_id: str | None = None
    # Work that is no reply and waits here without a begun turn; the record, and so its one lock, stays while any does.
    pins: int = 0
    calls: ReplyToolCalls = field(init=False)
    _activity_watchers: set[Callable[[], None]] = field(default_factory=set)

    def __post_init__(self) -> None:
        self._idle_event.set()
        self.calls = ReplyToolCalls(on_change=self._calls_changed)

    def _calls_changed(self) -> None:
        # A call that ends can leave the reply only waiting, which releases its waits for a message already queued.
        if self.has_pending_human_messages():
            self._notify_changed()

    def _signaling_messages(self) -> Iterator[QueuedMessage]:
        return (entry.message for entry in self._waiting_entries.values() if entry.signaling)

    def pending_message_snapshot(self) -> tuple[QueuedMessage, ...]:
        """Snapshot queued text in admission order without consuming any event."""
        return tuple(self._signaling_messages())

    def pending_mid_turn_snapshot(self) -> tuple[dict[str, str], ...]:
        """Return pending indicators in admission order, excluding ordinary Auto remarks between people."""
        gate = self.mid_turn_gate
        entries: dict[str, str] = {}
        for entry in self._waiting_entries.values():
            if entry.hidden:
                continue
            message = entry.message
            steering = entry.signaling and (
                self._steers_directly(message)
                or entry.stopped_reply
                or (gate is not None and gate.is_stopping_message(message))
            )
            kept = entry.has_stopped_reply or entry.admitted_for_active_requester
            if message.is_ambient_for(self.active_requester_id) and not (steering or kept):
                continue
            for display_id in message.display_event_ids:
                if steering:
                    entries[display_id] = "steering"
                else:
                    entries.setdefault(display_id, "queued")
        return tuple({"event_id": event_id, "state": state} for event_id, state in entries.items())

    def interrupting_snapshot(self) -> tuple[QueuedMessage, ...]:
        """Snapshot the waiting messages that may interrupt the running reply: all but Queue ones."""
        return tuple(message for message in self._signaling_messages() if message.mode is not MidTurnMode.QUEUE)

    def queued_snapshot(self) -> tuple[QueuedMessage, ...]:
        """Snapshot the waiting Queue messages, which never interrupt the running reply."""
        return tuple(message for message in self._signaling_messages() if message.mode is MidTurnMode.QUEUE)

    def requester_steer_snapshot(self) -> tuple[QueuedMessage, ...]:
        """Snapshot the waiting Steer messages of the person the running reply answers now."""
        return tuple(message for message in self._signaling_messages() if self._steers_directly(message))

    def has_interrupting_messages(self) -> bool:
        return any(message.mode is not MidTurnMode.QUEUE for message in self._signaling_messages())

    def _steers_directly(self, message: QueuedMessage) -> bool:
        return (
            message.mode is MidTurnMode.STEER
            and self.active_requester_id is not None
            and message.requester_id == self.active_requester_id
        )

    def bind_active_requester(self, requester_id: str | None) -> None:
        """Bind the reply's requester and remember which of their messages were already waiting."""
        self.active_requester_id = requester_id
        if requester_id is not None:
            for entry in self._waiting_entries.values():
                self._remember_requester_message(entry)

    def _remember_requester_message(self, entry: _WaitingEntry) -> None:
        requester = self.active_requester_id
        if entry.signaling and requester is not None and entry.message.requester_id == requester:
            entry.admitted_for_active_requester = True
            entry.explicit_steer = entry.message.mode is MidTurnMode.STEER

    @property
    def pending_human_messages(self) -> int:
        """Return the number of distinct queued human events."""
        return sum(entry.signaling for entry in self._waiting_entries.values())

    def begin_response_turn(self) -> bool:
        existing_turn = self._active_response_turns > 0
        self._active_response_turns += 1
        self._idle_event.clear()
        self._notify_activity()
        return existing_turn

    def finish_response_turn(self) -> None:
        if self._active_response_turns == 0:
            return
        self._active_response_turns -= 1
        if self._active_response_turns == 0:
            self._idle_event.set()

    def add_waiting_human_message(
        self,
        source_event_id: str,
        *,
        text: str | None = None,
        requester_id: str | None = None,
        mentions_nobody: bool = False,
        mode: MidTurnMode = MidTurnMode.AUTO,
        visible_event_ids: tuple[str, ...] | None = None,
        rearm_held: bool = False,
    ) -> bool:
        entry = self._waiting_entries.get(source_event_id)
        if entry is not None and (entry.signaling or not rearm_held):
            return False
        message = QueuedMessage(
            event_id=source_event_id,
            text=text,
            visible_response=self.mid_turn_gate.visible_response_text if self.mid_turn_gate is not None else "",
            requester_id=requester_id,
            mentions_nobody=mentions_nobody,
            mode=mode,
            visible_event_ids=visible_event_ids,
        )
        # Re-arming keeps the admission slot and any earlier stop, but starts a fresh live judgment.
        retained_stop = entry is not None and entry.has_stopped_reply
        entry = self._waiting_entries[source_event_id] = _WaitingEntry(message, retained_stop=retained_stop)
        self._remember_requester_message(entry)
        self._notify_changed()
        self._notify_activity()
        return True

    def update_waiting_human_message(
        self,
        source_event_id: str,
        *,
        text: str | None,
        mentions_nobody: bool,
    ) -> None:
        """Give a waiting message its edited text and mentions, keeping its place and the progress it arrived to."""
        if (entry := self._waiting_entries.get(source_event_id)) is None:
            return
        entry.message = replace(entry.message, text=text, mentions_nobody=mentions_nobody)
        # A verdict covered the text the judge read, not the edit; the mode chosen for the message still stands.
        entry.stopped_reply = entry.hidden = False
        if entry.signaling:
            self._notify_changed()

    def mark_stopped_reply(self, judged: tuple[QueuedMessage, ...]) -> None:
        """Mark the judged messages that still wait as the judge read them."""
        for message in judged:
            entry = self._waiting_entries.get(message.event_id)
            if entry is not None and entry.signaling and entry.message == message:
                entry.stopped_reply = True

    def consume_waiting_human_message(self, source_event_id: str) -> None:
        if (entry := self._waiting_entries.pop(source_event_id, None)) is not None and entry.signaling:
            self._notify_changed()

    def _notify_changed(self) -> None:
        self._changed.set()
        self._changed = asyncio.Event()

    def _notify_activity(self) -> None:
        for on_active in tuple(self._activity_watchers):
            on_active()

    def has_pending_human_messages(self) -> bool:
        return self.pending_human_messages > 0

    def has_active_response_turn(self) -> bool:
        return self._active_response_turns > 0

    async def wait_for_requester_steer(self) -> None:
        """Wait for the reply's requester to steer, without acknowledging or judging the queue."""
        while True:
            changed = self._changed
            if self.requester_steer_snapshot():
                return
            await changed.wait()

    async def wait(self) -> None:
        """Return once a queued message needs the reply's attention; the mid-turn judge can let messages wait.

        The requester's Steer does not wait for a judgment still weighing the messages before it.
        """
        decision: asyncio.Task[bool] | None = None
        judged = self._changed
        try:
            while True:
                changed = self._changed
                if decision is None:
                    judged, decision = changed, asyncio.create_task(self._interrupts())
                await _first_of(decision, changed)
                if not decision.done():
                    # The queue changed during the judgment; only the requester's Steer does not wait for it to finish.
                    if self.requester_steer_snapshot():
                        return
                    continue
                interrupts, decision = decision.result(), None
                if interrupts:
                    return
                # A queue that changed while it was judged or acknowledged is judged again at once.
                await judged.wait()
        finally:
            # An obsolete or cancelled judgment ends here, so it can never publish a decision for this wait.
            if decision is not None:
                decision.cancel()
                await asyncio.gather(decision, return_exceptions=True)

    async def _interrupts(self) -> bool:
        gate = self.mid_turn_gate
        if gate is not None:
            for message in self.queued_snapshot():
                await gate.acknowledge_queued(message)
        if self.requester_steer_snapshot():
            return True
        pending = self.interrupting_snapshot()
        if not pending:
            return False
        if gate is None:
            return True

        def still_queued() -> bool:
            return pending == self.interrupting_snapshot()

        # A decision counts only for the queue it judged. A reply that does nothing but wait on jobs answers at once.
        # The wait ends for a "cannot wait" and a pause alike; only the reply's wrap-up publishes the judge's marks.
        outcome = await gate.decide(pending, current=still_queued, judge=not self.calls.only_waiting())
        return outcome is not MidTurnOutcome.WAIT and still_queued()

    async def wait_until_idle(self) -> None:
        await self._idle_event.wait()


@dataclass(slots=True)
class QueuedHumanNoticeReservation:
    """Owned reservation for a queued-human notice created before dispatch starts."""

    _state: _Conversation
    _source_event_id: str
    # ResponseRunner reads the final stop result after acquiring the lock and closing its own notices.
    _closed_stop: bool | None = field(default=None, init=False)

    @property
    def _entry(self) -> _WaitingEntry | None:
        return self._state._waiting_entries.get(self._source_event_id) if self._closed_stop is None else None

    @property
    def active(self) -> bool:
        """Return whether this message still counts as waiting for the running response."""
        return (entry := self._entry) is not None and entry.signaling

    @property
    def stopped_reply(self) -> bool:
        """Return whether this message steered or was judged unable to wait, even after lock acquisition."""
        if self._closed_stop is not None:
            return self._closed_stop
        return (entry := self._entry) is not None and entry.has_stopped_reply

    def update(self, response_envelope: MessageEnvelope, *, mentions_nobody: bool) -> None:
        """Update the waiting entry and show its badge again without re-arming a held notice."""
        if self._closed_stop is None:
            self._state.update_waiting_human_message(
                self._source_event_id,
                text=message_text_for_judgment(response_envelope),
                mentions_nobody=mentions_nobody,
            )

    def disarm(self) -> None:
        """Hold a split-off follow-up in admission order without signaling the next reply."""
        if (entry := self._entry) is not None and entry.signaling:
            entry.signaling = False
            self._state._notify_changed()

    def hide_for_other_agent(self) -> None:
        """Hide a held follow-up's badge after an edit addresses another agent."""
        if (entry := self._entry) is not None:
            entry.hidden = True
            entry.admitted_for_active_requester = False

    def release(self) -> None:
        """Close the waiting entry whether or not it is still signaling; idempotent."""
        if self._closed_stop is None:
            self._closed_stop = self.stopped_reply
            self._state.consume_waiting_human_message(self._source_event_id)


@dataclass
class ResponseLifecycleCoordinator:
    """Serialize response turns and signal active turns about queued human ingress."""

    _conversations: dict[ResponseLifecycleKey, _Conversation] = field(default_factory=dict)
    # A pending approval counts as an active response turn of its conversation, by approval,
    # for each paused reply the journal's approval signals report.
    _approval_holds: dict[str, ResponseLifecycleKey] = field(default_factory=dict)
    _approval_released: asyncio.Event = field(default_factory=asyncio.Event)
    _stop_following_approvals: Callable[[], None] | None = None
    # The sources of the replies a restart cut short. Their replay resumes an answer that began before any turn of
    # this instance, so it never tells the turn it waits behind, such as a job follow-up, that a newer message arrived.
    continued_sources: frozenset[str] = frozenset()
    on_response_finished: Callable[[MessageTarget, str | None], None] | None = field(default=None, repr=False)

    def follow_approval_holds(self, signals: ApprovalSignals, principal_id: str, freed: Callable[[str], None]) -> None:
        """Hold the conversation of each paused reply of ``principal_id``, from the ones paused now, until it ends.

        Later messages wait as they wait behind a running response. The hold
        does not take the lifecycle lock, so the approval's own resume and
        settlement still run.
        """
        self.stop_following_approval_holds()
        self._stop_following_approvals = signals.follow_paused_replies(
            principal_id,
            paused=self._hold_for_approval,
            ended=self._release_approval_hold,
            freed=freed,
        )

    def stop_following_approval_holds(self) -> None:
        """Stop learning of paused replies, as a stopping bot does before its replacement follows them."""
        stop, self._stop_following_approvals = self._stop_following_approvals, None
        if stop is not None:
            stop()

    def _hold_for_approval(self, paused: PausedReply) -> None:
        if paused.approval_id in self._approval_holds:
            return
        lifecycle_key = ResponseLifecycleKey(room_id=paused.room_id, thread_id=paused.thread_id)
        self._approval_holds[paused.approval_id] = lifecycle_key
        self._conversation_for_key(lifecycle_key).begin_response_turn()

    def _release_approval_hold(self, approval_id: str) -> None:
        lifecycle_key = self._approval_holds.pop(approval_id, None)
        if lifecycle_key is not None:
            self._conversations[lifecycle_key].finish_response_turn()
            self._approval_released.set()
            self._approval_released = asyncio.Event()

    def approval_holds(self, room_id: str, thread_id: str | None) -> tuple[str, ...]:
        """Return the approvals that hold one conversation."""
        lifecycle_key = ResponseLifecycleKey(room_id=room_id, thread_id=thread_id)
        return tuple(approval_id for approval_id, key in self._approval_holds.items() if key == lifecycle_key)

    def is_conversation_busy(self, room_id: str, thread_id: str | None) -> bool:
        """Return whether a turn, approval, queued message or locked op owns the conversation."""
        conversation = self._conversations.get(ResponseLifecycleKey(room_id, thread_id))
        return bool(self.approval_holds(room_id, thread_id)) or (
            conversation is not None
            and (
                conversation.has_active_response_turn()
                or conversation.has_pending_human_messages()
                or conversation.lock.locked()
                or conversation.pins > 0
            )
        )

    @contextmanager
    def watch_conversation_activity(
        self,
        room_id: str,
        thread_id: str | None,
        on_active: Callable[[], None],
    ) -> Iterator[None]:
        """Notify synchronously when a turn or other foreground operation claims the conversation."""
        conversation = self._conversation_for_key(ResponseLifecycleKey(room_id, thread_id))
        conversation._activity_watchers.add(on_active)
        try:
            if self.is_conversation_busy(room_id, thread_id):
                on_active()
            yield
        finally:
            conversation._activity_watchers.discard(on_active)

    async def run_idle_commit(
        self,
        room_id: str,
        thread_id: str | None,
        *,
        is_still_idle: Callable[[], bool],
        operation: Callable[[], Awaitable[bool]],
    ) -> bool:
        """Commit only if the conversation is idle now, without waiting behind foreground work."""
        if self.is_conversation_busy(room_id, thread_id) or not is_still_idle():
            return False
        conversation = self._conversation_for_key(ResponseLifecycleKey(room_id, thread_id))
        # No turn or pin means no lock waiter, so acquisition cannot suspend after the checks above.
        async with conversation.lock:
            conversation.pins += 1
            try:
                # The storage operation drains an accepted write even if its caller is cancelled.
                return await operation()
            finally:
                conversation.pins -= 1

    def note_edited_source(self, source_event_id: str) -> None:
        """Count a continued reply's source as news again once its sender edits it."""
        self.continued_sources -= {source_event_id}

    def _has_active_response_for_thread_key(self, lifecycle_key: ResponseLifecycleKey) -> bool:
        conversation = self._conversations.get(lifecycle_key)
        return conversation is not None and conversation.has_active_response_turn()

    def has_active_response_for_target(self, target: MessageTarget) -> bool:
        """Return whether one canonical conversation target already has an active turn."""
        return self._has_active_response_for_thread_key(target.lifecycle_key)

    def has_waiting_messages_from(self, target: MessageTarget, requester_id: str) -> bool:
        """Return whether one requester's messages wait for one canonical conversation's next turn."""
        conversation = self._conversations.get(target.lifecycle_key)
        return conversation is not None and any(
            message.requester_id == requester_id for message in conversation.pending_message_snapshot()
        )

    def active_thread_ids_for_room(self, room_id: str) -> frozenset[str | None]:
        """Return canonical thread IDs with active response lifecycles in one room."""
        return frozenset(
            lifecycle_key.thread_id
            for lifecycle_key, conversation in self._conversations.items()
            if lifecycle_key.room_id == room_id and conversation.has_active_response_turn()
        )

    async def wait_for_thread_idle(self, room_id: str, thread_id: str | None) -> None:
        """Wait until no response turn is active for one room/thread key."""
        lifecycle_key = ResponseLifecycleKey(room_id=room_id, thread_id=thread_id)
        # Rechecked by key: before this waiter resumes, another turn may begin or the entry may be evicted.
        while self._has_active_response_for_thread_key(lifecycle_key):
            await self._conversations[lifecycle_key].wait_until_idle()

    async def reserve_response_lifecycle(self, response_envelope: MessageEnvelope) -> _ResponseLifecycleReservation:
        """Reserve FIFO admission on one canonical lifecycle before response preparation."""
        reservation = self._begin_response_turn(response_envelope, signal_queued_message=True)
        try:
            await reservation._wait_until_reserved()
        except BaseException:
            await reservation.release()
            raise
        return reservation

    def _begin_response_turn(
        self,
        response_envelope: MessageEnvelope,
        *,
        signal_queued_message: bool,
        mid_turn_mode: MidTurnMode = MidTurnMode.AUTO,
        visible_event_ids: tuple[str, ...] | None = None,
    ) -> _ResponseLifecycleReservation:
        """Begin one reply's turn on its conversation; a newer human message tells the running reply it waits."""
        conversation = self._conversation_for(response_envelope.target)
        return _ResponseLifecycleReservation(
            _coordinator=self,
            _lifecycle_key=response_envelope.target.lifecycle_key,
            _conversation=conversation,
            _notice=self._begin_response_turn_notice(
                conversation=conversation,
                response_envelope=response_envelope,
                signal_queued_message=signal_queued_message,
                mid_turn_mode=mid_turn_mode,
                visible_event_ids=visible_event_ids,
            ),
        )

    def _conversation_for(self, target: MessageTarget) -> _Conversation:
        """Return the record of one canonical conversation thread, made on first use."""
        return self._conversation_for_key(target.lifecycle_key)

    def _conversation_for_key(self, lifecycle_key: ResponseLifecycleKey) -> _Conversation:
        conversation = self._conversations.get(lifecycle_key)
        if conversation is not None:
            return conversation
        # The table is capped softly: an entry stays while there is unfinished work or a watcher on it.
        # A held lock always has a begun turn or a pin; checking it too keeps a mistake from making a second lock.
        if len(self._conversations) >= 100:
            for key, candidate in list(self._conversations.items()):
                if not (
                    candidate._waiting_entries
                    or candidate.has_active_response_turn()
                    or candidate.lock.locked()
                    or candidate.pins
                    or candidate._activity_watchers
                ):
                    del self._conversations[key]
                    if len(self._conversations) < 100:
                        break
        conversation = _Conversation()
        self._conversations[lifecycle_key] = conversation
        return conversation

    def visible_progress_callback(
        self,
        target: MessageTarget,
    ) -> Callable[[str, Sequence[ToolTraceEntry]], None] | None:
        """Bind acknowledged Matrix text to the active response's opted-in judge."""
        conversation = self._conversations.get(target.lifecycle_key)
        if conversation is None or conversation.mid_turn_gate is None:
            return None
        return conversation.mid_turn_gate.record_visible_response

    def install_mid_turn_gate(self, target: MessageTarget, gate: MidTurnGate | None) -> None:
        """Bind the judge to the locked conversation and to the response's model loop."""
        conversation = self._conversation_for(target)
        bind_mid_turn_gate(conversation, gate)
        conversation.mid_turn_gate = gate
        if gate is not None:
            gate.on_stop = conversation.mark_stopped_reply

    def pending_mid_turn_callback(self, target: MessageTarget) -> Callable[[], tuple[dict[str, str], ...]] | None:
        """Read live indicators for all messages still waiting in this conversation."""
        conversation = self._conversations.get(target.lifecycle_key)
        return conversation.pending_mid_turn_snapshot if conversation is not None else None

    @staticmethod
    def _should_signal_queued_message(
        response_envelope: MessageEnvelope,
    ) -> bool:
        """Return whether one queued ingress should interrupt the active turn."""
        return response_envelope.origin.may_answer_interactive_prompt

    def _is_news(self, response_envelope: MessageEnvelope) -> bool:
        """Return whether a waiting message may tell the active turn that a newer message arrived."""
        return (
            self._should_signal_queued_message(response_envelope)
            and response_envelope.source_event_id not in self.continued_sources
        )

    def _assert_target_matches_envelope(self, target: MessageTarget, response_envelope: MessageEnvelope) -> None:
        """Require lifecycle callers to use the envelope's canonical response target."""
        if target.lifecycle_key == response_envelope.target.lifecycle_key:
            return
        msg = "Response lifecycle target must match MessageEnvelope.target"
        raise ValueError(msg)

    def reserve_waiting_human_message(
        self,
        *,
        target: MessageTarget,
        response_envelope: MessageEnvelope,
        mentions_nobody: bool = False,
        transcript: str | None = None,
        mode: MidTurnMode = MidTurnMode.AUTO,
        visible_event_ids: tuple[str, ...] | None = None,
    ) -> QueuedHumanNoticeReservation | None:
        """Reserve an active-turn notice before queued dispatch owns the follow-up; a voice transcript is judged as text."""
        self._assert_target_matches_envelope(target, response_envelope)
        if not self._is_news(response_envelope):
            return None
        if not self._has_active_response_for_thread_key(target.lifecycle_key):
            return None
        conversation = self._conversation_for(target)
        if not conversation.add_waiting_human_message(
            response_envelope.source_event_id,
            text=transcript if transcript is not None else message_text_for_judgment(response_envelope),
            requester_id=response_envelope.requester_id,
            mentions_nobody=mentions_nobody,
            mode=mode,
            visible_event_ids=visible_event_ids,
        ):
            return None
        return QueuedHumanNoticeReservation(conversation, response_envelope.source_event_id)

    def _begin_response_turn_notice(
        self,
        *,
        conversation: _Conversation,
        response_envelope: MessageEnvelope,
        signal_queued_message: bool,
        mid_turn_mode: MidTurnMode = MidTurnMode.AUTO,
        visible_event_ids: tuple[str, ...] | None = None,
    ) -> str | None:
        existing_turn = conversation.begin_response_turn()
        if not (signal_queued_message and existing_turn):
            return None
        if not self._is_news(response_envelope):
            return None
        if not conversation.add_waiting_human_message(
            response_envelope.source_event_id,
            text=message_text_for_judgment(response_envelope),
            requester_id=response_envelope.requester_id,
            mode=mid_turn_mode,
            visible_event_ids=visible_event_ids,
            rearm_held=True,
        ):
            return None
        return response_envelope.source_event_id

    async def run_locked[T](self, target: MessageTarget, runtime: BotRuntimeView, op: Callable[[], Awaitable[T]]) -> T:
        """Run work that is no reply under one conversation's lock, in turn with its replies, through a reply's claim.

        It begins no response turn, and it waits out a pending approval without holding
        admission. ``op`` starts only while ``runtime`` accepts work, checked under the lock; only an approval that
        appears while this waits for the lock makes it wait and admit again.
        """
        key = target.lifecycle_key
        while True:
            conversation = self._conversation_for(target)
            claim = _ResponseLifecycleReservation(self, key, conversation, None, _turn=False)
            paused = False
            try:
                conversation._notify_activity()
                while key in self._approval_holds.values():
                    if not await runtime.wait_for_admission_or_shutdown(self._approval_released.wait()):
                        raise ResponseAdmissionRefusedError
                async with runtime.admission_fence():
                    await claim.wait_until_acquired()
                    paused = key in self._approval_holds.values()
                    if not paused and runtime.phase is RunPhase.ACCEPTING:
                        return await op()
            finally:
                await claim.release()
            if not paused:  # The runtime stopped accepting, or its admission swallowed what ended this: admit once.
                raise ResponseAdmissionRefusedError
            await asyncio.sleep(0)  # Others run before this waits for the approval that appeared.

    async def run_locked_response(
        self,
        *,
        target: MessageTarget,
        response_envelope: MessageEnvelope,
        pipeline_timing: DispatchPipelineTiming | None,
        locked_operation: Callable[[], Awaitable[_LockedResponseResult]],
        signal_queued_message: bool = True,
        mid_turn_gate: MidTurnGate | None = None,
        notices: Sequence[QueuedHumanNoticeReservation] = (),
        mid_turn_mode: MidTurnMode = MidTurnMode.AUTO,
        visible_event_ids: tuple[str, ...] | None = None,
        notify_response_finished: bool = True,
    ) -> _LockedResponseResult:
        """Run one locked response operation with shared queued-message bookkeeping.

        ``notices`` are this turn's own waiting-message reservations. Close
        them on lock acquisition, or before releasing the reservation if
        lock acquisition never completes.
        """
        reservation: _ResponseLifecycleReservation | None = None
        try:
            self._assert_target_matches_envelope(target, response_envelope)
            inherited = _current_response_lifecycle_reservation.get()
            if inherited is None:
                reservation = self._begin_response_turn(
                    response_envelope,
                    signal_queued_message=signal_queued_message,
                    mid_turn_mode=mid_turn_mode,
                    visible_event_ids=visible_event_ids,
                )
            else:
                inherited._consume(self, target)
                # This response now owns the reservation locally. Descendant tasks
                # must acquire their own lifecycle instead of inheriting this one-shot claim.
                _current_response_lifecycle_reservation.set(None)
                reservation = inherited
            conversation = reservation._conversation
            if pipeline_timing is not None:
                pipeline_timing.mark("lock_wait_start")
            await reservation.wait_until_acquired()
            if pipeline_timing is not None:
                pipeline_timing.mark("lock_acquired")
            # Keep any stop on an ingress notice that shares the re-armed lock-wait entry.
            for notice in notices:
                notice.release()
            reservation._consume_notice()
            conversation.bind_active_requester(response_envelope.origin.active_human_requester_id)
            with (
                # A newer human message also releases the reply's tool waits; other queued turns wait for it.
                pending_human_messages_context(conversation, calls=conversation.calls),
                queued_message_signal_context(conversation),
            ):
                try:
                    self.install_mid_turn_gate(target, mid_turn_gate)
                    return await locked_operation()
                finally:
                    conversation.mid_turn_gate = None
                    # Waiting messages keep their marks when they hand off to a follow-up.
                    conversation.bind_active_requester(None)
        finally:
            for notice in notices:
                notice.release()
            if reservation is not None:
                await reservation.release()
                # Different requesters can have separate histories under the same lifecycle key.
                if notify_response_finished and self.on_response_finished is not None:
                    try:
                        self.on_response_finished(target, response_envelope.requester_id)
                    except Exception:
                        logger.exception("Response-finished callback failed", **target.log_context)


@dataclass
class ResponseHookService:
    """Own response hook execution around final delivery."""

    hook_context: HookContextSupport
    # Passes each final agent reply on to another surface, or returns None when the reply goes nowhere else, so no
    # task starts for it. It runs in the background, so a slow surface never holds the response lock that
    # `_emit_after_response` runs under.
    reply_mirror: Callable[[MessageEnvelope, str], Coroutine[Any, Any, None] | None] | None = None

    async def apply_before_response(
        self,
        *,
        identity: ResponseIdentity,
        response_text: str,
        tool_trace: list[ToolTraceEntry] | None,
        extra_content: dict[str, Any] | None,
    ) -> ResponseDraft:
        """Return a whole answer as the ``message:before_response`` hooks leave it; raises what a hook raises."""
        draft = ResponseDraft(
            response_text=response_text,
            response_kind=identity.response_kind,
            tool_trace=deepcopy(tool_trace) if tool_trace is not None else None,
            extra_content=deepcopy(extra_content) if extra_content is not None else None,
            envelope=identity.response_envelope,
        )
        if not self.hook_context.registry.has_hooks(EVENT_MESSAGE_BEFORE_RESPONSE):
            return draft
        context = BeforeResponseContext(
            **self.hook_context.base_kwargs(EVENT_MESSAGE_BEFORE_RESPONSE, identity.correlation_id),
            turn_id=identity.turn_id,
            draft=draft,
        )
        return await emit_transform(self.hook_context.registry, EVENT_MESSAGE_BEFORE_RESPONSE, context)

    async def apply_final_response_transform(
        self,
        *,
        identity: ResponseIdentity,
        response_text: str,
    ) -> FinalResponseDraft:
        """Return a streamed answer's final text as the ``message:final_response_transform`` hooks leave it."""
        if current_task_is_process_shutdown():
            raise asyncio.CancelledError
        draft = FinalResponseDraft(
            response_text=response_text,
            response_kind=identity.response_kind,
            envelope=identity.response_envelope,
        )
        if not self.hook_context.registry.has_hooks(EVENT_MESSAGE_FINAL_RESPONSE_TRANSFORM):
            return draft
        context = FinalResponseTransformContext(
            **self.hook_context.base_kwargs(EVENT_MESSAGE_FINAL_RESPONSE_TRANSFORM, identity.correlation_id),
            turn_id=identity.turn_id,
            draft=draft,
        )
        draft = await emit_final_response_transform(
            self.hook_context.registry,
            EVENT_MESSAGE_FINAL_RESPONSE_TRANSFORM,
            context,
        )
        if current_task_is_process_shutdown():
            raise asyncio.CancelledError
        return draft

    async def _emit_after_response(
        self,
        *,
        identity: ResponseIdentity,
        response_text: str,
        response_event_id: str,
        delivery_kind: Literal["sent", "edited"],
        run: RunTelemetry | None = None,
    ) -> None:
        if identity.response_kind == "ai" and self.reply_mirror is not None:
            try:
                mirror = self.reply_mirror(identity.response_envelope, response_text)
                if mirror is not None:
                    create_background_task(
                        mirror,
                        name="reply_mirror",
                        owner=self.hook_context.runtime,
                        # Outside the reply's span and context: the mirror is no part of the reply.
                        context=Context(),
                    )
            except Exception:
                logger.exception(
                    "Reply mirror failed",
                    agent=self.hook_context.agent_name,
                    correlation_id=identity.correlation_id,
                )
        if not self.hook_context.registry.has_hooks(EVENT_MESSAGE_AFTER_RESPONSE):
            return
        context = AfterResponseContext(
            **self.hook_context.base_kwargs(EVENT_MESSAGE_AFTER_RESPONSE, identity.correlation_id),
            turn_id=identity.turn_id,
            result=ResponseResult(
                response_text=response_text,
                response_event_id=response_event_id,
                delivery_kind=delivery_kind,
                response_kind=identity.response_kind,
                envelope=identity.response_envelope,
            ),
            run=run,
        )
        await emit(
            self.hook_context.registry,
            EVENT_MESSAGE_AFTER_RESPONSE,
            context,
            # The answer is delivered: one cancelled observer does not keep the rest from seeing it.
            continue_on_cancelled=True,
        )

    async def _emit_cancelled_response(
        self,
        *,
        identity: ResponseIdentity,
        visible_response_event_id: str | None = None,
        failure_reason: str | None = None,
        run: RunTelemetry | None = None,
    ) -> None:
        if not self.hook_context.registry.has_hooks(EVENT_MESSAGE_CANCELLED):
            return
        context = CancelledResponseContext(
            **self.hook_context.base_kwargs(EVENT_MESSAGE_CANCELLED, identity.correlation_id),
            turn_id=identity.turn_id,
            info=CancelledResponseInfo(
                envelope=identity.response_envelope,
                visible_response_event_id=visible_response_event_id,
                response_kind=identity.response_kind,
                failure_reason=failure_reason,
            ),
            run=run,
        )
        await emit(self.hook_context.registry, EVENT_MESSAGE_CANCELLED, context)

    async def _emit_turn_event(
        self,
        event_name: str,
        identity: ResponseIdentity,
        outcome: TurnOutcome | None = None,
        *,
        run: RunTelemetry | None = None,
        routing_metadata: dict[str, object] | None = None,
    ) -> None:
        """Run one turn lifecycle event's hooks for the turn ``identity`` names."""
        if not self.hook_context.registry.has_hooks(event_name):
            return
        context = TurnLifecycleContext(
            **self.hook_context.base_kwargs(event_name, identity.correlation_id),
            turn_id=identity.turn_id,
            envelope=identity.response_envelope,
            outcome=outcome,
            run=run,
            routing_metadata=routing_metadata,
        )
        # How the turn settled is decided: one cancelled observer of its pause or end does not keep the rest from it.
        await emit(
            self.hook_context.registry,
            event_name,
            context,
            continue_on_cancelled=event_name in {EVENT_TURN_PAUSED, EVENT_TURN_ENDED},
        )


def _turn_end_for(ending: TurnEnding, *, run_succeeded: bool) -> TurnOutcome | Literal["paused"]:
    """Return how a settled turn ends for its hooks: paused for approval, or the outcome ``turn:ended`` reports.

    A run that failed but answered with its error completed its reply, not its turn; an answer withheld on purpose, or
    one the outbox still owes, completed it. A failed participation check answers nothing and fails it.
    """
    match ending:
        case AwaitingApproval():
            return "paused"
        case Cancelled():
            return TurnOutcome.CANCELLED
        case Failed() | Suppressed(reason=Suppression.PARTICIPATION_FAILED):
            return TurnOutcome.FAILED
        case Completed() if not run_succeeded:
            return TurnOutcome.FAILED
        case _:
            return TurnOutcome.COMPLETED


def classify_schedule_reply(
    content: Mapping[str, Any] | None,
    *,
    no_report: bool,
    run_failed: bool = False,
) -> ScheduleReplyOutcome:
    """Classify a finished answer identically in the live turn and its frozen delivery."""
    if run_failed or is_error_ai_run(content):
        return "failed"
    return "no_report" if no_report else "reported"


async def answer_suppression(
    draft: ResponseDraft,
    identity: ResponseIdentity,
    *,
    entity_name: str,
    config: Config,
    runtime_paths: RuntimePaths,
) -> Suppression | None:
    """Return why a whole answer the hooks left must not be shown, and record a silent schedule's result.

    A hook can suppress it, and neither a silent schedule's no-report answer nor a contact turn's answer is ever shown.
    """
    suppression = Suppression.HOOK if draft.suppress else None
    if suppression is None and draft.envelope.source_kind == SILENT_SCHEDULE_SOURCE_KIND:
        no_report_text = draft.response_text
        if draft.tool_trace:
            no_report_text = strip_matching_visible_tool_markers(no_report_text, draft.tool_trace)
        if constants.is_silent_schedule_no_report_response(no_report_text):
            suppression = Suppression.SILENT_NO_REPORT
    if suppression is None and identity.contact_turn:
        suppression = Suppression.CONTACT_TURN
    await record_silent_schedule_result_if_needed(
        entity_name=entity_name,
        agent_names=identity.participating_agent_names or (entity_name,),
        envelope=identity.response_envelope,
        config=config,
        runtime_paths=runtime_paths,
        suppression_reason=None if suppression is None else suppression.value,
        response_text=draft.response_text,
    )
    return suppression


@dataclass(frozen=True)
class ResponseLifecycleDeps:
    """Dependencies owned by the response lifecycle boundary."""

    response_hooks: ResponseHookService
    logger: BoundLogger
    process_shutdown_requested: Callable[[], bool]


class ResponseLifecycle:
    """Consolidate lifecycle helpers shared across response paths."""

    def __init__(
        self,
        deps: ResponseLifecycleDeps,
        *,
        identity: ResponseIdentity,
        pipeline_timing: DispatchPipelineTiming | None,
        telemetry: TurnTelemetry | None = None,
    ) -> None:
        self.deps = deps
        self.identity = identity
        self.pipeline_timing = pipeline_timing
        # How the last finalization settled the turn; None until one ran.
        self._turn_end: TurnOutcome | Literal["paused"] | None = None
        self._telemetry = telemetry

    async def start_turn(self, *, resumed: bool) -> None:
        """Emit ``turn:started``, or ``turn:resumed`` when the turn's approval resumes it."""
        await self.deps.response_hooks._emit_turn_event(
            EVENT_TURN_RESUMED if resumed else EVENT_TURN_STARTED,
            self.identity,
        )

    @asynccontextmanager
    async def turn(self, *, approval_owns_end: Callable[[TurnEnd], Awaitable[bool]]) -> AsyncIterator[None]:
        """Run one settlement of the turn, then emit its ``turn:paused``, or its ``turn:ended`` unless an approval owns it.

        How the block's finalization settled the turn decides the event; a block that raised before any finalization
        ends the turn cancelled for a cancellation and failed for an error. A turn with an approval, paused or resumed,
        ends when that approval ends, whose settlement emits ``turn:ended``.
        """
        cancelled = False
        try:
            yield
        except asyncio.CancelledError:
            cancelled = True
            raise
        finally:
            end = self._turn_end or (TurnOutcome.CANCELLED if cancelled else TurnOutcome.FAILED)
            hooks = self.deps.response_hooks
            if end == "paused":
                await hooks._emit_turn_event(EVENT_TURN_PAUSED, self.identity)
            # With no turn:ended hook there is no end to emit, so no journal read decides who owns it.
            elif hooks.hook_context.registry.has_hooks(EVENT_TURN_ENDED):
                telemetry = self._telemetry
                settled = TurnEnd(
                    end,
                    telemetry.run if telemetry is not None else None,
                    telemetry.routing_metadata if telemetry is not None else None,
                )
                if not await approval_owns_end(settled):
                    await self.end_turn(settled)

    async def end_turn(self, end: TurnEnd) -> None:
        """Emit the turn's ``turn:ended``."""
        await self.deps.response_hooks._emit_turn_event(
            EVENT_TURN_ENDED,
            self.identity,
            end.outcome,
            run=end.run,
            routing_metadata=end.routing_metadata,
        )

    def _raise_if_process_shutdown(self) -> None:
        """Stop best-effort lifecycle work once orderly process shutdown owns cancellation."""
        if self.deps.process_shutdown_requested():
            raise asyncio.CancelledError

    def _log_effects_failure_after_visible_delivery(
        self,
        *,
        response_event_id: str,
        error: BaseException,
    ) -> None:
        """Log one non-fatal post-response failure after visible delivery succeeded."""
        self.deps.logger.error(
            "Post-response effects failed after visible delivery",
            response_kind=self.identity.response_kind,
            response_event_id=response_event_id,
            failure_reason=str(error),
            error_type=error.__class__.__name__,
        )

    async def finalize(
        self,
        final_delivery_outcome: FinalDeliveryOutcome,
        *,
        build_post_response_outcome: Callable[[FinalDeliveryOutcome], ResponseOutcome],
        post_response_deps: Callable[[], PostResponseEffectsDeps],
        run: RunTelemetry | None = None,
    ) -> FinalDeliveryOutcome:
        """Run outer lifecycle finalization and return the canonical terminal outcome."""
        post_response_outcome = build_post_response_outcome(final_delivery_outcome)
        if run is None and self._telemetry is not None:
            run = self._telemetry.run
        self._turn_end = _turn_end_for(final_delivery_outcome.ending, run_succeeded=post_response_outcome.run_succeeded)
        if isinstance(final_delivery_outcome.ending, AwaitingApproval | Owed):
            await self._finalize_suspended(
                final_delivery_outcome,
                post_response_outcome=post_response_outcome,
                post_response_deps=post_response_deps,
            )
            return final_delivery_outcome
        self._raise_if_process_shutdown()
        response_event_id = final_delivery_outcome.final_visible_event_id
        with self._tolerated_after_visible_delivery(response_event_id):
            await self._record_scheduled_ending(final_delivery_outcome)
            if final_delivery_outcome.completed:
                if (
                    response_event_id is not None
                    and final_delivery_outcome.final_visible_body is not None
                    and final_delivery_outcome.delivery_kind is not None
                ):
                    await self.deps.response_hooks._emit_after_response(
                        identity=self.identity,
                        response_text=final_delivery_outcome.final_visible_body,
                        response_event_id=response_event_id,
                        delivery_kind=final_delivery_outcome.delivery_kind,
                        run=run,
                    )
            elif (failure_reason := hook_failure_reason(final_delivery_outcome.ending)) is not None:
                await self.deps.response_hooks._emit_cancelled_response(
                    identity=self.identity,
                    visible_response_event_id=response_event_id,
                    failure_reason=failure_reason,
                    run=run,
                )
            self._raise_if_process_shutdown()
        await self._apply_effects_safely(
            final_delivery_outcome=final_delivery_outcome,
            post_response_outcome=post_response_outcome,
            post_response_deps=post_response_deps,
        )
        if self.pipeline_timing is not None:
            self.pipeline_timing.emit_summary(self.deps.logger, outcome=outcome_label(final_delivery_outcome))
        return final_delivery_outcome

    async def _record_scheduled_ending(self, delivery: FinalDeliveryOutcome) -> None:
        envelope = self.identity.response_envelope
        if envelope.scheduled_task_id is None:
            return
        ending = delivery.ending
        outcome: ScheduleRunOutcome
        error = None
        match ending:
            case Cancelled():
                outcome = "cancelled"
            case Failed(cause=cause, detail=detail):
                outcome, error = "failed", detail or cause.value
            case Suppressed(reason=Suppression.PARTICIPATION_FAILED):
                outcome, error = "failed", Suppression.PARTICIPATION_FAILED.value
            case Suppressed(reason=Suppression.SILENT_NO_REPORT):
                outcome = "no_report"
            case Suppressed():
                outcome = "suppressed"
            case Completed():
                outcome = classify_schedule_reply(
                    delivery.extra_content,
                    no_report=delivery.silent_no_report or not delivery.is_visible_response,
                    run_failed=self._turn_end is TurnOutcome.FAILED and self.identity.response_kind in {"ai", "team"},
                )
                error = MODEL_RUN_FAILED if outcome == "failed" else None
            case _:
                return
        await asyncio.to_thread(
            record_schedule_outcome,
            self.deps.response_hooks.hook_context.runtime_paths,
            envelope.room_id,
            envelope.scheduled_task_id,
            outcome=outcome,
            source_event_id=envelope.scheduled_source_event_id or envelope.source_event_id,
            error=error,
        )

    async def _finalize_suspended(
        self,
        final_delivery_outcome: FinalDeliveryOutcome,
        *,
        post_response_outcome: ResponseOutcome,
        post_response_deps: Callable[[], PostResponseEffectsDeps],
    ) -> None:
        """Finalize a reply whose run waits for approval, or whose answer is recorded but not yet acknowledged.

        A run paused for approval has not finished, so nothing applies. An owed answer's run finished, so its run's
        effects apply unless the process is stopping; effects and hooks that need a delivered completed answer skip.
        The outbox owns the answer by then, so an effect that fails or is cancelled must not settle it again.
        """
        if post_response_outcome.run_succeeded and not self.deps.process_shutdown_requested():
            try:
                await apply_post_response_effects(final_delivery_outcome, post_response_outcome, post_response_deps())
            except asyncio.CancelledError:
                if self.deps.process_shutdown_requested():
                    raise
                self.deps.logger.warning("Post-response effects cancelled for an answer the outbox owes")
            except Exception:
                self.deps.logger.exception("Post-response effects failed for an answer the outbox owes")
        if self.pipeline_timing is not None:
            self.pipeline_timing.emit_summary(self.deps.logger, outcome=outcome_label(final_delivery_outcome))

    async def _apply_effects_safely(
        self,
        *,
        final_delivery_outcome: FinalDeliveryOutcome,
        post_response_outcome: ResponseOutcome,
        post_response_deps: Callable[[], PostResponseEffectsDeps],
    ) -> None:
        """Apply post-response effects without masking failures before visible delivery."""
        self._raise_if_process_shutdown()
        with self._tolerated_after_visible_delivery(final_delivery_outcome.final_visible_event_id):
            await apply_post_response_effects(final_delivery_outcome, post_response_outcome, post_response_deps())
            self._raise_if_process_shutdown()

    @contextmanager
    def _tolerated_after_visible_delivery(self, response_event_id: str | None) -> Iterator[None]:
        """Log a hook or effect failure once the answer is visible; before that, or at process shutdown, it raises."""
        try:
            yield
        except asyncio.CancelledError as error:
            if self.deps.process_shutdown_requested() or response_event_id is None:
                raise
            self._log_effects_failure_after_visible_delivery(response_event_id=response_event_id, error=error)
        except Exception as error:
            if response_event_id is None:
                raise
            self._log_effects_failure_after_visible_delivery(response_event_id=response_event_id, error=error)
