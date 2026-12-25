"""The notice a reply's loop gives its model when a newer message waits, and the empty-response notice."""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal, Protocol
from uuid import uuid4

from mindroom.agent_loop.model_loop import ContinueText, StopText
from mindroom.llm.message_meta import MessageMeta
from mindroom.llm.messages import Message, is_queued_notice_message
from mindroom.logging_config import get_logger
from mindroom.mid_turn import MidTurnOutcome

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Generator, Sequence

    from mindroom.agent_loop.model_loop import AfterToolBatchHook, ContinueAfterTextHook, LoopState, TextContinuation
    from mindroom.judgment.state import JudgmentMessage
    from mindroom.llm.provider import TurnCompleted
    from mindroom.mid_turn import MidTurnGate, QueuedMessage

__all__ = [
    "EMPTY_RESPONSE_NOTICE",
    "accept_pre_output_steer",
    "bind_mid_turn_conversation_context",
    "bind_mid_turn_gate",
    "follow_up_sources",
    "queued_message_signal_context",
    "queued_notice_after_tool_batch",
    "queued_notice_on_resume_entry",
    "queued_notice_on_text_continuation",
    "reply_ended_for_follow_up",
    "requester_steer_waiter",
    "told_to_pause",
]

logger = get_logger(__name__)


EMPTY_RESPONSE_NOTICE = "The model returned an empty response — please try again."


class _SupportsQueuedMessageState(Protocol):
    """The messages waiting for a reply; Queue ones never interrupt it, so they get no notice and no judgment."""

    def has_interrupting_messages(self) -> bool: ...

    def interrupting_snapshot(self) -> tuple[QueuedMessage, ...]: ...

    def queued_snapshot(self) -> tuple[QueuedMessage, ...]: ...

    def requester_steer_snapshot(self) -> tuple[QueuedMessage, ...]: ...

    def bind_unmentioned_steer(self, allowed: bool | Callable[[], bool]) -> None: ...

    async def wait_for_requester_steer(self) -> None: ...


@dataclass
class _QueuedMessageNoticeContext:
    state: _SupportsQueuedMessageState | None
    mid_turn_gate: MidTurnGate | None = None
    response_turn_id: str = field(default_factory=lambda: str(uuid4()))
    notice_fired: bool = False
    # Canonical requester and original event ID pairs, or None if the run has not yielded.
    follow_up_sources: tuple[tuple[str | None, str], ...] | None = None


_queued_message_notice_context: ContextVar[_QueuedMessageNoticeContext | None] = ContextVar(
    "queued_message_notice_context",
    default=None,
)


@contextmanager
def queued_message_signal_context(
    signal: _SupportsQueuedMessageState | None,
    *,
    mid_turn_gate: MidTurnGate | None = None,
) -> Generator[_QueuedMessageNoticeContext]:
    """Bind one queued-message signal to the current async task."""
    notice_context = _QueuedMessageNoticeContext(state=signal, mid_turn_gate=mid_turn_gate)
    token = _queued_message_notice_context.set(notice_context)
    try:
        yield notice_context
    finally:
        _queued_message_notice_context.reset(token)


def bind_mid_turn_gate(state: _SupportsQueuedMessageState, gate: MidTurnGate | None) -> None:
    """Bind the active judge after the locked turn has selected its response path."""
    notice_context = _queued_message_notice_context.get()
    assert notice_context is not None
    assert notice_context.state is state
    notice_context.mid_turn_gate = gate


def bind_mid_turn_conversation_context(
    context_factory: Callable[[], tuple[JudgmentMessage, ...] | None],
    *,
    unmentioned_steer: bool | Callable[[], bool],
) -> None:
    """Bind addressing and build refreshed public context for an active judge."""
    notice = _queued_message_notice_context.get()
    if notice is not None and notice.state is not None:
        notice.state.bind_unmentioned_steer(unmentioned_steer)
    if notice is not None and notice.mid_turn_gate is not None:
        notice.mid_turn_gate.bind_conversation_context(context_factory())


def _is_response_notice(message: Message, response_turn_id: str) -> bool:
    """Return whether one message is the queued-message notice that response ``response_turn_id`` appended."""
    return is_queued_notice_message(message) and message.meta.queued_notice_turn_id == response_turn_id


def _append_queued_notice_if_needed(
    notice_context: _QueuedMessageNoticeContext,
    messages: list[Message],
    notice_text: str,
) -> None:
    response_turn_id = notice_context.response_turn_id
    waiting = notice_context.state is not None and notice_context.state.has_interrupting_messages()
    stored = next(
        (
            index
            for index, message in enumerate(messages)
            if message.from_history and _is_response_notice(message, response_turn_id)
        ),
        None,
    )
    if stored is not None:
        # This request replays a copy of this response's notice that an earlier run under the same notice context
        # stored, such as the run a model switch stopped or a subagent's earlier turn that a follow-up delegation in the
        # same reply replays. That copy stands for the notice: it moves last while a newer message waits and stays
        # history, so it is stored once.
        if waiting:
            messages.append(messages.pop(stored))
        return
    messages[:] = [message for message in messages if not _is_response_notice(message, response_turn_id)]
    if not waiting:
        return
    messages.append(
        Message(
            role="user",
            content=notice_text,
            meta=MessageMeta(queued_message_notice=True, queued_notice_turn_id=response_turn_id),
        ),
    )
    if not notice_context.notice_fired:
        notice_context.notice_fired = True
        logger.info("queued_message_notice_injected", response_turn_id=response_turn_id)


def told_to_pause(request_messages: Sequence[Message]) -> bool:
    """Return whether the request carried this reply's notice and its newer message still waits.

    Exclude the response to this request. Only a notice after the request's last assistant message counts, so a run
    that never read the notice, such as a subagent of a paused batch, is not told to pause by another run's notice.
    """
    context = _queued_message_notice_context.get()
    if context is None or context.state is None or not context.state.has_interrupting_messages():
        return False
    for message in reversed(request_messages):
        if message.role == "assistant":
            return False
        if _is_response_notice(message, context.response_turn_id):
            return True
    return False


def _ends_with_completed_tool_batch(
    messages: list[Message],
    response_turn_id: str,
    *,
    after_tool_batch: bool = False,
) -> bool:
    """Return whether the messages end with a complete tool batch, found without crossing a real user message."""
    results: list[Message] = []
    for message in reversed(messages):
        if _is_response_notice(message, response_turn_id):
            continue
        # Formatting may append user-role media after a just-completed batch, and a paused call's
        # result follows that media when the run resumes. Only a trailing user message is real input,
        # so at response entry it still stops this scan.
        if message.role == "user" and (after_tool_batch or results):
            continue
        if message.role == "tool":
            results.append(message)
            continue
        if message.role == "assistant" and message.tool_calls:
            call_ids = {call.get("id") for call in message.tool_calls}
            result_ids = {result.tool_call_id for result in results}
            return None not in call_ids and call_ids <= result_ids
        return False
    return False


def _requester_steers(context: _QueuedMessageNoticeContext) -> bool:
    return context.state is not None and bool(context.state.requester_steer_snapshot())


def requester_steer_waiter() -> Callable[[], Awaitable[None]] | None:
    """Look up the running reply's side-effect-free Steer waiter, if this run has one bound."""
    context = _queued_message_notice_context.get()
    return context.state.wait_for_requester_steer if context is not None and context.state is not None else None


def accept_pre_output_steer() -> bool:
    """End the owning reply for a Steer that still waits at the model stream's arbitration point."""
    context = _queued_message_notice_context.get()
    if context is None or not _requester_steers(context):
        return False
    if context.mid_turn_gate is not None:
        context.mid_turn_gate.report_stop()
    _end_for_follow_up(context)
    return True


type _WaitingDecision = Literal["continue", "pause", "end"]


def _end_for_follow_up(context: _QueuedMessageNoticeContext) -> Literal["end"]:
    """Record that the owning reply yielded to a waiting message."""
    pending = () if context.state is None else context.state.interrupting_snapshot()
    context.follow_up_sources = tuple(
        (message.requester_id, event_id)
        for message in pending
        if message.requester_reply_candidate
        for event_id in message.visible_event_ids or (message.event_id,)
    )
    return "end"


def reply_ended_for_follow_up() -> bool:
    """Return whether the current reply yielded so a waiting message carries on its work."""
    return follow_up_sources() is not None


def follow_up_sources() -> tuple[tuple[str | None, str], ...] | None:
    """Return the interrupting sources and their requesters at yield, or None before yield."""
    context = _queued_message_notice_context.get()
    return None if context is None else context.follow_up_sources


async def _waiting_decision(context: _QueuedMessageNoticeContext, *, steering: bool) -> _WaitingDecision:
    """Decide whether a run can continue past a completed batch or a proposed prose continuation."""
    state, gate = context.state, context.mid_turn_gate
    if state is not None and gate is not None:
        return await _judge_waiting(context, state, gate, steering=steering)
    if steering and _requester_steers(context):
        return _end_for_follow_up(context)
    return "pause" if state is not None and state.has_interrupting_messages() else "continue"


async def _judge_waiting(
    context: _QueuedMessageNoticeContext,
    state: _SupportsQueuedMessageState,
    gate: MidTurnGate,
    *,
    steering: bool,
) -> _WaitingDecision:
    """Judge whether waiting messages can wait for the owning reply to finish.

    A ``steering`` run owns its reply: the requester's Steer ends it unannounced and unjudged, and so does the judge's
    "cannot wait" on the queue as it still waits, so the message runs next as its own turn. Any other wrap-up gets the
    pause notice. Each look follows the awaited reactions and judgment, so an edited or removed message ends nothing
    for the verdict on its old text, while a message appended meanwhile leaves the judged queue's verdict standing.
    """
    for message in state.queued_snapshot():
        await gate.acknowledge_queued(message)
    pending = state.interrupting_snapshot()
    if not pending:
        return "continue"
    if steering:
        # The requester's Steer needs no verdict, and a verdict that still stands, such as one a delegated child was
        # told to pause for, is not asked again. An owner is judged even after a notice, which told only that child.
        ends = _requester_steers(context) or gate.cannot_wait_stands(pending)
        if not ends:
            outcome = await gate.decide(pending, current=lambda: pending == state.interrupting_snapshot())
            # A Steer or an edit can arrive during the judgment, so both are read again after it.
            steers = _requester_steers(context)
            if outcome is MidTurnOutcome.WAIT and not steers:
                return "continue"
            ends = steers or gate.cannot_wait_stands(state.interrupting_snapshot())
        # The reply wraps up here, for a "cannot wait" and a pause alike, also when a newer message arrived during the
        # judgment, so a later verdict on a reply that kept waiting cannot leave a mark behind.
        gate.report_stop()
        if ends:
            return _end_for_follow_up(context)
    elif not context.notice_fired:
        # A run told to pause is not judged again.
        outcome = await gate.decide(
            pending,
            current=lambda: not context.notice_fired and pending == state.interrupting_snapshot(),
        )
        if outcome is MidTurnOutcome.WAIT:
            return "continue"
        gate.report_stop()
    return "pause" if state.has_interrupting_messages() else "continue"


async def _notice_at_batch(messages: list[Message], *, notice_text: str, steering: bool, resumed: bool) -> bool | None:
    """Give a run its queued-message notice at a tool batch, or end it after a completed batch."""
    context = _queued_message_notice_context.get()
    if context is None:
        return None
    completed = _ends_with_completed_tool_batch(messages, context.response_turn_id, after_tool_batch=not resumed)
    decision = await _waiting_decision(context, steering=steering) if completed else "continue"
    if decision == "end":
        return True
    # Without a judge, a regular batch also moves or clears any old notice, even if it paused or the queue emptied.
    if decision == "pause" or (context.mid_turn_gate is None and not resumed):
        _append_queued_notice_if_needed(context, messages, notice_text)
    return None


def queued_notice_on_text_continuation(
    hook: ContinueAfterTextHook,
    notice_text: str,
    *,
    steering: bool,
) -> ContinueAfterTextHook:
    """Check the queue only if the hook proposes another request; a wrap-up replaces that request's notice."""

    async def continue_after_text(state: LoopState, turn: TurnCompleted) -> TextContinuation:
        decision = await hook(state, turn)
        context = _queued_message_notice_context.get()
        if not isinstance(decision, ContinueText) or context is None:
            return decision
        if told_to_pause(state.messages[:-1]):
            return StopText()
        if not state.can_request:
            return decision
        # Without a judge an owning reply yields at the accepted answer, rather than requesting another wrap-up.
        if (
            steering
            and context.mid_turn_gate is None
            and context.state is not None
            and context.state.has_interrupting_messages()
        ):
            _end_for_follow_up(context)
            return StopText()
        waiting = await _waiting_decision(context, steering=steering)
        if waiting == "pause":
            _append_queued_notice_if_needed(context, state.messages, notice_text)
            return ContinueText()
        return StopText() if waiting == "end" else decision

    return continue_after_text


def queued_notice_after_tool_batch(notice_text: str, *, steering: bool = False) -> AfterToolBatchHook:
    """Return the loop hook that appends the queued-message notice after a tool batch when a newer message waits.

    Without a mid-turn judge the notice follows every batch while messages are queued; with one, the judge decides
    after each completed batch. Calls paused for approval or delegation leave the batch unresolved; the response that
    resumes it judges the completed batch, reusing this turn's decision for an unchanged queue. A ``steering`` run,
    one that owns its reply, ends at a completed batch instead of being told to pause when its requester steers or the
    judge says the queue cannot wait; a delegated child or a team member does not, so it leaves that to its owner.
    """

    async def after_tool_batch(messages: list[Message], _results: Sequence[Message]) -> bool | None:
        return await _notice_at_batch(messages, notice_text=notice_text, steering=steering, resumed=False)

    return after_tool_batch


def queued_notice_on_resume_entry(notice_text: str, *, steering: bool = False) -> AfterToolBatchHook:
    """Return the loop hook that notifies a resumed run of a queued message after its completed tool batch.

    A ``steering`` run ends at that batch for its requester's Steer or the judge's "cannot wait" instead.
    """

    async def on_resume_entry(messages: list[Message], _results: Sequence[Message]) -> bool | None:
        return await _notice_at_batch(messages, notice_text=notice_text, steering=steering, resumed=True)

    return on_resume_entry
