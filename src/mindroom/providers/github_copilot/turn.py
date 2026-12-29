"""Turn Copilot SDK events into one MindRoom answer or an ordered batch of external tool calls."""

from __future__ import annotations

import asyncio
import json
import re
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from copilot.session_events import (
    AssistantMessageData,
    AssistantMessageDeltaData,
    AssistantReasoningData,
    AssistantReasoningDeltaData,
    AssistantUsageData,
    AttachmentBlob,
    AttachmentFile,
    ExternalToolRequestedData,
    SessionErrorData,
    SessionIdleData,
    UserMessageData,
)

from mindroom.llm.errors import InlineFileRejection, InvalidRequest, ProviderError, ProviderUnavailable
from mindroom.llm.media import canonical_mime_type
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
    from mindroom.providers.github_copilot.prompt import Documents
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
    documents: Documents
    client_turn_id: str | None
    route: str | None
    undelivered: frozenset[str] | None = None  # None until a matching user.message event arrives.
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

    @property
    def documents_ready(self) -> bool:
        return not self.documents or (self.undelivered is not None and not self.undelivered)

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

    def read(self, event: SessionEvent) -> StreamEvent:  # noqa: C901 - one branch per SDK event
        data = event.data
        if isinstance(data, AssistantMessageData | AssistantMessageDeltaData):
            self.message_ids.add(data.message_id)
        match data:
            case SessionErrorData():
                raise _session_error(data, self.provider, self.documents, self.route, self.undelivered)
            case UserMessageData() if self.documents and data.client_turn_id == self.client_turn_id:
                self.undelivered = _undelivered_documents(data, self.documents)
            case AssistantUsageData():
                self.decode_unreliable |= self.usage is not None
                return self.measure(data)
            case ExternalToolRequestedData():
                self.external_request(data)
            case AssistantMessageData():
                self.announce(data)
                if self.documents_ready and (chunk := self.text.add(data.message_id, data.content, complete=True)):
                    self.decode_unreliable = True
                    return TextDelta(chunk)
            case AssistantMessageDeltaData() if self.documents_ready and (
                chunk := self.text.add(data.message_id, data.delta_content)
            ):
                return TextDelta(chunk)
            case AssistantReasoningData() if self.documents_ready and (
                chunk := self.reasoning.add(data.reasoning_id, data.content, complete=True)
            ):
                return ReasoningDelta(chunk)
            case AssistantReasoningDeltaData() if self.documents_ready and (
                chunk := self.reasoning.add(data.reasoning_id, data.delta_content)
            ):
                return ReasoningDelta(chunk)
        return StreamProgress()

    def check_idle(self, data: SessionIdleData) -> None:
        if data.aborted:
            msg = "Copilot aborted the turn."
            raise ProviderUnavailable(msg, provider=self.provider)
        if self.documents_ready and (self.expected or self.external or self.unoffered_batch):
            msg = "Copilot went idle before handing off a valid tool call batch."
            raise ProviderError(msg, provider=self.provider)


def _undelivered_documents(data: UserMessageData, documents: Documents) -> frozenset[str]:
    supported = {canonical_mime_type(mime) for mime in data.supported_native_document_mime_types or ()}
    paths = set(data.native_document_path_fallback_paths or ())
    rejected_names = set()
    for item in data.attachments or ():
        if isinstance(item, AttachmentFile) and item.display_name in documents:
            rejected_names.add(item.display_name)
            paths.discard(item.path)
        elif isinstance(item, AttachmentBlob) and item.omitted_reason is not None:
            rejected_names.add(item.display_name)
    # An uncorrelated path cannot be assigned to any one blob. An echo of its bytes is not evidence of delivery.
    return frozenset(
        mid for name, (mid, mime) in documents.items() if paths or name in rejected_names or mime not in supported
    )


def _document_rejection(error: InvalidRequest, ids: frozenset[str], route: str | None) -> InvalidRequest:
    error.rejected_media = ids
    error.inline_file_rejection = InlineFileRejection(ids, route)
    return error


def _session_error(
    data: SessionErrorData,
    provider: str,
    documents: Documents,
    route: str | None,
    undelivered: frozenset[str] | None,
) -> ProviderError:
    error = classify_copilot_error(
        data.message,
        provider=provider,
        status_code=data.status_code,
        code=data.error_code,
        error_type=data.error_type,
        provider_code=data.provider_error_code,
        provider_error_type=data.provider_error_type,
        dlp_block=data.dlp_block is not None,
    )
    if not documents or not isinstance(error, InvalidRequest):
        return error
    codes = {value.casefold() for value in (data.error_code, data.provider_error_code) if value}
    detail = re.search(r"\b(?:invalid|malformed|corrupt(?:ed)?) (pdf|document)\b", data.message[:2000], re.IGNORECASE)
    if detail or codes & {"invalid_document", "invalid_pdf"}:
        pdf_only = "invalid_pdf" in codes or (detail is not None and detail[1].casefold() == "pdf")
        ids = frozenset(mid for mid, mime in documents.values() if not pdf_only or mime == "application/pdf")
        if rejected := ids.union(undelivered or ()):
            return _document_rejection(error, rejected, route)
    return error


async def read_step(  # noqa: C901, PLR0912 - keep the event drain and completion boundary together
    session: LiveSession,
    identity: ModelIdentity,
    timer: TurnTimer,
    *,
    documents: Documents | None = None,
    turn_id: str | None = None,
    route: str | None = None,
) -> AsyncIterator[StreamEvent]:
    """Read until idle or until every ordered call is backed by a pending Copilot request."""
    turn = _Turn(session.provider, session.names, documents or {}, turn_id, route)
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

    # Suppress unverified output, but drain to the normal boundary so usage and policy errors still take precedence.
    stop = _STOP_REASONS.get(turn.finish_reason or "", "incomplete" if turn.finish_reason else "end")
    if not turn.documents_ready:
        if stop not in {"content_filter", "refusal"}:
            error = InvalidRequest("GitHub Copilot did not accept these native documents.", provider=session.provider)
            ids = turn.undelivered or frozenset(mid for mid, _ in turn.documents.values())
            raise _document_rejection(error, ids, route)
        turn.expected.clear()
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
    session.answer = answer_of(content, calls) if turn.documents_ready else None
    for call in calls:
        yield timer.output(ToolCallReady(call))
    timer.decode_unreliable |= turn.decode_unreliable or len(turn.message_ids) > 1
    for event in finished_turn(
        identity,
        timer,
        content=content,
        reasoning="".join(turn.reasoning.parts) or None,
        tool_calls=calls,
        usage=turn.usage,
        stop_reason="tool_use" if calls else stop,
        raw_stop_reason=turn.finish_reason,
        request_tokens=tuple(turn.request_tokens),
    ):
        yield event
