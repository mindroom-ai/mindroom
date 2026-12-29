"""What adapters share to build a turn: its timings and stream progress, the events that end it, and inline reasoning.

Every assistant message a model answered is stored with its provenance (``MessageMeta.model``),
which usage accounting and a run's own model messages read; ``stamp_finished_turn`` records it on the turn an adapter
finishes.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, Literal

from mindroom.llm.errors import WarmCacheUnavailableError
from mindroom.llm.message_meta import EMPTY_META, MessageMeta, ModelProvenance
from mindroom.llm.messages import Message
from mindroom.llm.provider import ReasoningDelta, StreamProgress, TextDelta, ToolCallReady, TurnCompleted, UsageReported

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence

    from mindroom.llm.provider import ModelIdentity, StopReason, StreamEvent
    from mindroom.llm.usage import MessageMetrics, TokenCounts

__all__ = [
    "ABNORMAL_STOP_REASONS",
    "ThinkTagSplitter",
    "TurnTimer",
    "cache_route_stamp",
    "finished_turn",
    "stamp_finished_turn",
    "turn_end",
]

ABNORMAL_STOP_REASONS: frozenset[StopReason] = frozenset({"content_filter", "incomplete", "output_limit", "refusal"})

# Ignore short bursts that can share one network packet.
_MIN_DECODE_DURATION_SECONDS = 0.05

_THINK_OPEN = "<think>"
_THINK_CLOSE = "</think>"


def cache_route_stamp(static: str, dispatched: str, *, warm_only: bool) -> str | None:
    """Record a changed dispatch route, or reject it before a warm-only request can leave."""
    if dispatched == static:
        return None
    if warm_only:
        reason = "routing_key_mismatch"
        raise WarmCacheUnavailableError(reason)
    return dispatched


def _stamp_model(message: Message, identity: ModelIdentity) -> None:
    """Record on ``message`` which model answered it (``ModelProvenance``), keeping the rest of its metadata."""
    message.meta = replace(message.meta, model=ModelProvenance(identity.id, identity.provider))


@dataclass(slots=True)
class TurnTimer:
    """When one turn's request started and when its output arrived, as monotonic times.

    Non-empty text and reasoning deltas and complete tool calls are output; usage reports and stream progress are not.
    An adapter passes every output event it yields through ``output`` or ``chunk``, including tool calls it completes
    only after its stream ends. ``text_decode_only`` measures visible text on routes that stream reasoning summaries.
    """

    started: float = field(default_factory=time.monotonic)
    first_output_at: float | None = None
    first_decode_at: float | None = None
    last_decode_at: float | None = None
    decode_chunks: int = 0
    saw_reasoning: bool = False
    text_decode_only: bool = False
    decode_unreliable: bool = False
    native_decode_duration: float | None = None

    def output(self, event: StreamEvent) -> StreamEvent:
        """Track and return an event that arrived on its own."""
        if self._note_output(event):
            self.decode_chunks += 1
        return event

    def _note_output(self, event: StreamEvent, *, now: float | None = None) -> bool:
        """Record the event's timing and return whether it carries decode output."""
        if isinstance(event, StreamProgress) and event.hosted_tool:
            # Hosted tool output can be billed without appearing in the decode window.
            self.decode_unreliable = True
        if not isinstance(event, TextDelta | ReasoningDelta | ToolCallReady):
            return False
        if not isinstance(event, ToolCallReady) and not event.text:
            return False
        if now is None:
            now = time.monotonic()
        if self.first_output_at is None:
            self.first_output_at = now
        if isinstance(event, ToolCallReady):
            return False
        if isinstance(event, ReasoningDelta):
            self.saw_reasoning = True
            if self.text_decode_only:
                self.decode_unreliable |= self.first_decode_at is not None
                return False
        if self.first_decode_at is None:
            self.first_decode_at = now
        self.last_decode_at = now
        return True

    def chunk(self, events: Sequence[StreamEvent]) -> Iterator[StreamEvent]:
        """Yield the events one provider chunk carried, noting its output, or progress when it carried none.

        A chunk without events, such as a tool-call argument piece or a hosted tool's progress, still shows that
        the provider is working.
        """
        now = time.monotonic()
        counted = False
        for event in events or [StreamProgress()]:
            if self._note_output(event, now=now) and not counted:
                self.decode_chunks += 1
                counted = True
            yield event


def stamp_finished_turn(message: Message, identity: ModelIdentity, timer: TurnTimer) -> None:
    """Record which model answered ``message`` and how long the request and decode took."""
    _stamp_model(message, identity)
    metrics = message.metrics
    metrics.duration = time.monotonic() - timer.started
    if timer.first_output_at is None:
        return
    metrics.time_to_first_token = timer.first_output_at - timer.started
    if (
        timer.decode_unreliable
        or timer.decode_chunks < 2
        or timer.first_decode_at is None
        or timer.last_decode_at is None
    ):
        return
    decode_duration = timer.native_decode_duration
    decode_tokens = metrics.tokens.output_tokens
    if decode_duration is None:
        # The streamed text/reasoning window does not account for function-call arguments or audio.
        if message.tool_calls or metrics.tokens.audio_output_tokens > 0:
            return
        reasoning_tokens = metrics.tokens.reasoning_tokens
        if timer.text_decode_only and timer.saw_reasoning and reasoning_tokens == 0:
            return  # The provider did not separate hidden reasoning from visible tokens.
        decode_duration = timer.last_decode_at - timer.first_decode_at
        if (timer.text_decode_only or not timer.saw_reasoning) and reasoning_tokens > 0:
            decode_tokens = max(0, decode_tokens - reasoning_tokens)
    if decode_duration >= _MIN_DECODE_DURATION_SECONDS and decode_tokens >= 2:
        metrics.decode_duration = decode_duration
        metrics.decode_output_tokens = decode_tokens


def finished_turn(
    identity: ModelIdentity,
    timer: TurnTimer,
    *,
    content: str | None,
    reasoning: str | None = None,
    tool_calls: Sequence[dict[str, Any]],
    provider_data: dict[str, Any] | None = None,
    meta: MessageMeta = EMPTY_META,
    usage: MessageMetrics | None,
    stop_reason: StopReason | None,
    raw_stop_reason: str | None = None,
    request_tokens: tuple[TokenCounts, ...] | None = None,
) -> list[StreamEvent]:
    """Return the events that end one finished turn, its assistant message stamped with its provenance and timings."""
    message = Message(
        role="assistant",
        content=content,
        reasoning_content=reasoning,
        tool_calls=list(tool_calls) or None,
        provider_data=provider_data or None,
        meta=meta,
    )
    if usage is not None:
        message.metrics = usage
    stamp_finished_turn(message, identity, timer)
    return turn_end(message, stop_reason, raw_stop_reason=raw_stop_reason, request_tokens=request_tokens)


def turn_end(
    message: Message,
    stop_reason: StopReason | None,
    *,
    raw_stop_reason: str | None = None,
    request_tokens: tuple[TokenCounts, ...] | None = None,
) -> list[StreamEvent]:
    """Return a finished turn's last events: its final usage report, when the provider reported usage, then completion.

    The final report carries the message's metrics, timings included.
    """
    completed = TurnCompleted(message=message, stop_reason=stop_reason, raw_stop_reason=raw_stop_reason)
    if not message.metrics.reported:
        return [completed]
    return [UsageReported(message.metrics, request_tokens=request_tokens), completed]


@dataclass(slots=True)
class ThinkTagSplitter:
    """Split the reasoning a model writes inline, as a leading ``<think>`` block, from its reply text as it streams.

    A reply that opens with ``<think>``, after any whitespace, streams everything before ``</think>`` as reasoning,
    and a block the reply never closes is all reasoning; whitespace that starts the reasoning or the answer after it
    is dropped. Any other reply streams as it came. Text that could still open or close the block is held until a
    later piece, or the reply's end, decides it.
    """

    _state: Literal["opening", "reasoning", "answer"] = "opening"
    _held: str = ""
    # Whether whitespace that starts the reasoning or the answer is still being dropped.
    _trim: bool = False

    def add(self, text: str) -> list[TextDelta | ReasoningDelta]:
        """Return the reasoning and answer text that one piece of the reply's text decides."""
        if self._state == "answer" and not self._trim:
            return [TextDelta(text)] if text else []
        self._held += text
        return self._release(ended=False)

    def finish(self) -> list[TextDelta | ReasoningDelta]:
        """Return the text still held when the reply ends."""
        return self._release(ended=True)

    def _release(self, *, ended: bool) -> list[TextDelta | ReasoningDelta]:
        if self._state == "opening":
            opening = self._held.lstrip()
            if not opening.startswith(_THINK_OPEN):
                if _THINK_OPEN.startswith(opening) and not ended:
                    return []
                self._state = "answer"
                text = self._take(len(self._held))
                return [TextDelta(text)] if text else []
            self._state, self._held, self._trim = "reasoning", opening.removeprefix(_THINK_OPEN), True
        events: list[TextDelta | ReasoningDelta] = []
        if self._state == "reasoning":
            end = self._held.find(_THINK_CLOSE)
            closed = end != -1
            if not closed:
                end = len(self._held) - (0 if ended else _tag_prefix_length(self._held, _THINK_CLOSE))
            if reasoning := self._trimmed(self._take(end)):
                events.append(ReasoningDelta(reasoning))
            if not closed:
                return events
            self._take(len(_THINK_CLOSE))
            self._state, self._trim = "answer", True
        if answer := self._trimmed(self._take(len(self._held))):
            events.append(TextDelta(answer))
        return events

    def _take(self, length: int) -> str:
        taken, self._held = self._held[:length], self._held[length:]
        return taken

    def _trimmed(self, text: str) -> str:
        if self._trim:
            text = text.lstrip()
            self._trim = not text
        return text


def _tag_prefix_length(text: str, tag: str) -> int:
    """Return the length of the longest end of ``text`` that ``tag`` could continue."""
    for length in range(min(len(text), len(tag) - 1), 0, -1):
        if tag.startswith(text[-length:]):
            return length
    return 0
