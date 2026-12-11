"""Turn Copilot SDK events into one MindRoom answer or an ordered batch of external tool calls."""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING

from copilot.session_events import (
    AssistantMessageData,
    AssistantMessageDeltaData,
    AssistantReasoningData,
    AssistantReasoningDeltaData,
    AssistantUsageData,
    ExternalToolRequestedData,
    SessionErrorData,
    SessionIdleData,
)

from mindroom.llm.errors import ProviderError, ProviderUnavailable
from mindroom.llm.messages import stored_tool_call
from mindroom.llm.provider import ReasoningDelta, StreamProgress, TextDelta, ToolCallReady, UsageReported
from mindroom.llm.usage import MessageMetrics, TokenCounts
from mindroom.providers.assistant_turn import finished_turn
from mindroom.providers.github_copilot.errors import classify_copilot_error
from mindroom.providers.session_prompt import answer_of, canonical_arguments

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from copilot.session_events import AssistantMessageToolRequest, SessionEvent

    from mindroom.llm.provider import ModelIdentity, StopReason, StreamEvent
    from mindroom.providers.assistant_turn import TurnTimer
    from mindroom.providers.github_copilot.session import LiveSession

__all__ = ["read_step"]

_TOOL_USAGE_GRACE = 0.1
_MAX_UNOFFERED_ROUNDS = 3
_STOP_REASONS: dict[str, StopReason] = {
    "stop": "end",
    "end_turn": "end",
    "stop_sequence": "end",
    "length": "output_limit",
    "max_tokens": "output_limit",
    "tool_calls": "tool_use",
    "function_call": "tool_use",
    "tool_use": "tool_use",
    "content_filter": "content_filter",
    "refusal": "refusal",
}


@dataclass(slots=True)
class _Text:
    by_id: dict[str, str] = field(default_factory=dict)
    parts: list[str] = field(default_factory=list)
    last_id: str | None = None

    def add(self, key: str, text: str, *, complete: bool = False) -> str:
        old = self.by_id.get(key, "")
        if complete:
            # A complete event is the full snapshot; never re-emit what a delta already showed.
            text = text[len(old) :] if text.startswith(old) else ""
        if not text:
            return ""
        self.by_id[key] = old + text
        chunk = "\n\n" + text if self.parts and key != self.last_id else text
        self.last_id = key
        self.parts.append(chunk)
        return chunk


@dataclass(slots=True)
class _Turn:
    provider: str
    names: dict[str, str]
    text: _Text = field(default_factory=_Text)
    reasoning: _Text = field(default_factory=_Text)
    expected: dict[str, AssistantMessageToolRequest] = field(default_factory=dict)
    external: dict[str, ExternalToolRequestedData] = field(default_factory=dict)
    unoffered_rounds: int = 0
    unoffered_batch: bool = False
    usage: MessageMetrics | None = None
    request_tokens: list[TokenCounts] = field(default_factory=list)
    finish_reason: str | None = None
    message_ids: set[str] = field(default_factory=set)
    decode_unreliable: bool = False

    def announce(self, data: AssistantMessageData) -> None:
        requests = data.tool_requests or ()
        if any(call.name not in self.names for call in requests):
            # An unoffered tool may be rejected by Copilot before any external request. Never hand off
            # part of such a batch, and stop if the runtime keeps repeating it instead of answering.
            self.unoffered_rounds += 1
            self.unoffered_batch = True
            if self.external or self.expected or self.unoffered_rounds >= _MAX_UNOFFERED_ROUNDS:
                msg = "Copilot requested tools that MindRoom did not offer."
                raise ProviderError(msg, provider=self.provider)
            return
        self.unoffered_batch = False
        for call in requests:
            call_id = call.tool_call_id
            if not call_id or call_id in self.expected:
                msg = "Copilot announced an empty or duplicate tool call ID."
                raise ProviderError(msg, provider=self.provider)
            self.expected[call_id] = call
        if requests:
            for external in self.external.values():
                self.check_match(external)

    def check_match(self, external: ExternalToolRequestedData) -> None:
        if not self.expected:
            return
        announced = self.expected.get(external.tool_call_id)
        if (
            announced is None
            or announced.name != external.tool_name
            or canonical_arguments({} if announced.arguments is None else announced.arguments)
            != canonical_arguments({} if external.arguments is None else external.arguments)
        ):
            msg = "Copilot's external tool request did not match its announced tool call."
            raise ProviderError(msg, provider=self.provider)

    def external_request(self, data: ExternalToolRequestedData) -> None:
        if data.tool_name not in self.names or self.unoffered_batch:
            msg = "Copilot requested a tool outside the offered batch."
            raise ProviderError(msg, provider=self.provider)
        if (
            not data.tool_call_id
            or data.tool_call_id in self.external
            or not data.request_id
            or any(other.request_id == data.request_id for other in self.external.values())
        ):
            msg = "Copilot sent an empty or duplicate external tool request or call ID."
            raise ProviderError(msg, provider=self.provider)
        self.check_match(data)
        self.external[data.tool_call_id] = data

    def measure(self, data: AssistantUsageData) -> UsageReported:
        # Copilot already includes cache reads and writes in input_tokens. Its cost is not US dollars.
        counts = TokenCounts(
            input_tokens=data.input_tokens or 0,
            output_tokens=data.output_tokens or 0,
            cache_read_tokens=data.cache_read_tokens or 0,
            cache_write_tokens=data.cache_write_tokens or 0,
            reasoning_tokens=data.reasoning_tokens or 0,
        ).with_totals()
        report = MessageMetrics(tokens=counts, context=counts)
        self.usage = report if self.usage is None else self.usage + report
        self.request_tokens.append(counts)
        self.finish_reason = "content_filter" if data.content_filter_triggered else data.finish_reason
        return UsageReported(self.usage, final=False, request_tokens=tuple(self.request_tokens))

    def read(self, event: SessionEvent) -> StreamEvent:
        data = event.data
        if isinstance(data, AssistantMessageData | AssistantMessageDeltaData):
            self.message_ids.add(data.message_id)
        match data:
            case SessionErrorData():
                raise classify_copilot_error(
                    data.message,
                    provider=self.provider,
                    status_code=data.status_code,
                    code=data.error_code,
                    error_type=data.error_type,
                    provider_code=data.provider_error_code,
                    provider_error_type=data.provider_error_type,
                    dlp_block=data.dlp_block is not None,
                )
            case AssistantUsageData():
                self.decode_unreliable |= self.usage is not None
                return self.measure(data)
            case ExternalToolRequestedData():
                self.external_request(data)
            case AssistantMessageData():
                self.announce(data)
                if chunk := self.text.add(data.message_id, data.content, complete=True):
                    self.decode_unreliable = True
                    return TextDelta(chunk)
            case AssistantMessageDeltaData() if chunk := self.text.add(data.message_id, data.delta_content):
                return TextDelta(chunk)
            case AssistantReasoningData() if chunk := self.reasoning.add(
                data.reasoning_id,
                data.content,
                complete=True,
            ):
                return ReasoningDelta(chunk)
            case AssistantReasoningDeltaData() if chunk := self.reasoning.add(data.reasoning_id, data.delta_content):
                return ReasoningDelta(chunk)
        return StreamProgress()

    def check_idle(self, data: SessionIdleData) -> None:
        if data.aborted:
            msg = "Copilot aborted the turn."
            raise ProviderUnavailable(msg, provider=self.provider)
        if self.expected or self.external or self.unoffered_batch:
            msg = "Copilot went idle before handing off a valid tool call batch."
            raise ProviderError(msg, provider=self.provider)


async def read_step(session: LiveSession, identity: ModelIdentity, timer: TurnTimer) -> AsyncIterator[StreamEvent]:
    """Read until idle or until every ordered call is backed by a pending Copilot request."""
    turn = _Turn(session.provider, session.names)
    loop = asyncio.get_running_loop()
    deadline: float | None = None
    while True:
        ready = bool(turn.expected) and turn.expected.keys() == turn.external.keys()
        if not ready:
            deadline = None
            event = await session.queue.get()
        else:
            deadline = loop.time() + _TOOL_USAGE_GRACE if deadline is None else deadline
            try:
                if turn.usage is not None:
                    event = session.queue.get_nowait()
                else:
                    async with asyncio.timeout_at(deadline):
                        event = await session.queue.get()
            except (asyncio.QueueEmpty, TimeoutError):
                break
        if isinstance(event, Exception):
            raise event
        if event.agent_id is not None:
            continue
        if isinstance(data := event.data, SessionIdleData):
            turn.check_idle(data)
            break
        yield timer.output(turn.read(event))

    calls = [
        stored_tool_call(
            call_id,
            session.names[call.name],
            call.arguments
            if isinstance(call.arguments, str)
            else json.dumps({} if call.arguments is None else call.arguments),
        )
        for call_id, call in turn.expected.items()
    ]
    session.requests = {call_id: turn.external[call_id].request_id for call_id in turn.expected}
    content = "".join(turn.text.parts) or None
    session.answer = answer_of(content, calls)
    for call in calls:
        yield timer.output(ToolCallReady(call))
    timer.decode_unreliable |= turn.decode_unreliable or len(turn.message_ids) > 1
    stop = (
        "tool_use"
        if calls
        else _STOP_REASONS.get(turn.finish_reason or "", "incomplete" if turn.finish_reason else "end")
    )
    request_tokens = tuple(turn.request_tokens)
    for output in finished_turn(
        identity,
        timer,
        content=content,
        reasoning="".join(turn.reasoning.parts) or None,
        tool_calls=calls,
        usage=turn.usage,
        stop_reason=stop,
        raw_stop_reason=turn.finish_reason,
    ):
        yield replace(output, request_tokens=request_tokens) if isinstance(output, UsageReported) else output
