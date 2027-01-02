"""Read one model step, through its final answer or the tool calls Claude Code has parked on."""

from __future__ import annotations

import json
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

from anthropic.types.beta import BetaUsage
from claude_agent_sdk import (
    AssistantMessage,
    RateLimitEvent,
    ResultMessage,
    StreamEvent,
    SystemMessage,
    TextBlock,
    ThinkingBlock,
    ToolResultBlock,
    ToolUseBlock,
    UserMessage,
)

from mindroom.llm.errors import QUOTA_EXHAUSTED, AuthenticationFailed, ProviderError, ProviderUnavailable
from mindroom.llm.messages import stored_tool_call
from mindroom.llm.provider import ReasoningDelta, StreamProgress, TextDelta, ToolCallReady, UsageReported
from mindroom.llm.usage import add_usage
from mindroom.logging_config import get_logger
from mindroom.providers.anthropic.wire import parse_claude_usage, stop_reason_of
from mindroom.providers.assistant_turn import finished_turn
from mindroom.providers.claude_code.tool_naming import TOOL_PREFIX
from mindroom.providers.errors import classify_provider_error
from mindroom.providers.session_prompt import answer_of

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from claude_agent_sdk import Message as ClaudeMessage

    from mindroom.llm.provider import ModelIdentity, StopReason
    from mindroom.llm.provider import StreamEvent as ModelEvent
    from mindroom.llm.usage import MessageMetrics, TokenCounts
    from mindroom.providers.assistant_turn import TurnTimer
    from mindroom.providers.claude_code.session import LiveSession

__all__ = ["ResultsOutrun", "read_step"]

logger = get_logger(__name__)

# This route counts stream deltas and the process-wide ledger. The claude_agent tool instead attributes each
# completed turn's result usage across its models; a shared reader would conflate the two accounting rules.
_COUNTERS = {
    "input_tokens": "inputTokens",
    "cache_creation_input_tokens": "cacheCreationInputTokens",
    "cache_read_input_tokens": "cacheReadInputTokens",
    "output_tokens": "outputTokens",
}
# How many consecutive model messages in one step may call unoffered tools before MindRoom stops the turn.
_MAX_UNOFFERED_ROUNDS = 3


class ResultsOutrun(ProviderUnavailable):
    """Claude Code's model went on before the results MindRoom gave it had reached it; none of that answer counts."""


def _metrics(usage: dict[str, Any]) -> MessageMetrics:
    return parse_claude_usage(BetaUsage.model_construct(**usage))


@dataclass
class _Step:
    """What one step produced so far.

    ``usage`` sums the model messages that ended and ``current`` is the usage of the one still streaming. ``seen``
    holds each model message's id with whether it streams, ``streaming`` the id of the one that streams now, ``ended``
    why it ended, and ``spoke`` the id of the one whose text came last. ``tool_ids`` maps the current message's block
    indexes to tool-use IDs. ``error`` is a failed request's kind, and
    ``unoffered_rounds`` counts model messages with unoffered tool calls, grouped by ``unoffered_message``.
    """

    fork: bool = False
    text: list[str] = field(default_factory=list)
    reasoning: list[str] = field(default_factory=list)
    calls: list[dict[str, Any]] = field(default_factory=list)
    usage: MessageMetrics | None = None
    request_tokens: list[TokenCounts] = field(default_factory=list)
    current: dict[str, Any] | None = None
    seen: dict[str | None, bool] = field(default_factory=dict)
    streaming: str | None = None
    tool_ids: dict[int, str] = field(default_factory=dict)
    ended: str | None = None
    spoke: str | None = None
    error: str | None = None
    stop_reason: StopReason | None = None
    raw_stop_reason: str | None = None
    reusable: bool = False
    unoffered_rounds: int = 0
    unoffered_message: str | None = None
    has_ledger_output: bool = False
    saw_thinking: bool = False

    def _reported(self) -> list[ModelEvent]:
        current = None if self.current is None else _metrics(self.current)
        partial = add_usage(self.usage, current)
        if partial is None:
            return []
        requests = tuple(self.request_tokens) if current is None else (*self.request_tokens, current.tokens)
        return [UsageReported(partial, final=False, request_tokens=requests)]

    def _say(self, text: str, message_id: str | None) -> list[ModelEvent]:
        """Keep a piece of the answer's text, a blank line after the text of an earlier model message."""
        if self.text and message_id != self.spoke:
            text = f"\n\n{text}"
        self.spoke = message_id
        self.text.append(text)
        return [TextDelta(text)]

    def _think(self, thinking: str) -> list[ModelEvent]:
        self.reasoning.append(thinking)
        return [ReasoningDelta(thinking)]

    def _count(self, usage: dict[str, Any], session: LiveSession) -> None:
        """Add the usage of a model message that ended."""
        metrics = _metrics(usage)
        self.usage = add_usage(self.usage, metrics)
        self.request_tokens.append(metrics.tokens)
        for counter in _COUNTERS:
            session.counted[counter] = session.counted.get(counter, 0) + (usage.get(counter) or 0)

    def accept(self, message: ClaudeMessage, session: LiveSession) -> list[ModelEvent]:
        """Return the events of one message of the process, raising for a turn that failed or lost its isolation."""
        if isinstance(message, SystemMessage):
            if message.subtype == "init":
                session.inventoried = _only_mindrooms_tools(message.data, session)
        elif isinstance(message, RateLimitEvent):
            session.record_rate_limit(message.rate_limit_info)
        elif isinstance(message, UserMessage):
            self._accept_user(message, session)
        elif not session.inventoried:
            # Nothing a process says counts before it said that it runs with exactly MindRoom's tools.
            msg = "Claude Code did not start its turn with exactly MindRoom's tools, so the turn was stopped."
            raise ProviderError(msg, provider=session.provider)
        elif isinstance(message, StreamEvent | AssistantMessage | ResultMessage) and (
            session.bridge.undelivered or (self.fork and session.user_echo)
        ):
            msg = (
                "Claude Code went on without the tool results MindRoom gave it."
                if session.bridge.undelivered
                else "Claude Code went on without reading the compaction directive."
            )
            raise ResultsOutrun(msg, provider=session.provider)
        elif isinstance(message, StreamEvent) and message.parent_tool_use_id is None:
            return self._stream_event(message.event, session)
        elif isinstance(message, AssistantMessage) and message.parent_tool_use_id is None:
            return self._assistant(message, session)
        elif isinstance(message, ResultMessage):
            self._end(message, session)
        return []

    def _accept_user(self, message: UserMessage, session: LiveSession) -> None:
        if session.accept_user_echo(message):
            return
        # Claude Code says which tool results it took before its model goes on with them.
        blocks = message.content if isinstance(message.content, list) else []
        confirmed = {block.tool_use_id for block in blocks if isinstance(block, ToolResultBlock)}
        session.bridge.unconfirmed -= confirmed
        session.bridge.ignored -= confirmed

    def _end(self, result: ResultMessage, session: LiveSession) -> None:
        """End the step with the result of Claude Code's turn, raising for a turn that failed."""
        failure = _turn_failure(result, error=self.error, session=session)
        if failure is None and self.calls:
            # Without the end of the model message that made them, the process never waited on these calls.
            msg = "Claude Code ended its turn without waiting for MindRoom's tool results."
            failure = ProviderError(msg, provider=session.provider)
        if failure is not None:
            raise failure
        # What the turn used beyond its model messages, such as a request Claude Code made for itself with another
        # model: the ledger grew by more than the messages counted.
        models = (result.model_usage or {}).values()
        ledger = {counter: sum(model.get(key) or 0 for model in models) for counter, key in _COUNTERS.items()}
        before, counted = session.ledger, session.counted
        extra = {key: max(0, used - before.get(key, 0) - counted.get(key, 0)) for key, used in ledger.items()}
        session.ledger = ledger
        self.has_ledger_output = extra["output_tokens"] > 0
        if any(extra.values()):
            self.usage = add_usage(replace(_metrics(extra), context=None), self.usage)
        self.raw_stop_reason = result.stop_reason
        self.stop_reason = stop_reason_of(self.raw_stop_reason) or "end"
        self.reusable = True

    def _stream_event(self, event: dict[str, Any], session: LiveSession) -> list[ModelEvent]:
        """Return the events of one piece of a model message as it streams."""
        kind = event.get("type")
        if kind == "message_start":
            message = event["message"]
            self.streaming = message["id"]
            self.tool_ids.clear()
            self.seen[self.streaming] = True
            self.current, self.error, self.ended = dict(message["usage"]), None, None
            return self._reported()
        if kind == "message_delta":
            reported = {key: value for key, value in event["usage"].items() if value is not None}
            self.current = {**(self.current or {}), **reported}
            self.ended = (event.get("delta") or {}).get("stop_reason") or self.ended
            return self._reported()
        if kind == "message_stop":
            self._stop_message(session)
        # A block can start with its first piece, and its deltas bring the rest.
        piece = event.get("content_block" if kind == "content_block_start" else "delta") or {}
        if kind in {"content_block_start", "content_block_delta"}:
            piece_type = piece.get("type")
            if piece_type in {"text", "text_delta"} and piece.get("text"):
                return self._say(piece["text"], self.streaming)
            if piece_type == "tool_use" and (tool_id := piece.get("id")):
                self.tool_ids[event["index"]] = tool_id
            if piece_type == "input_json_delta" and (partial_json := piece.get("partial_json")):
                index = event["index"]
                # A rejected call has no ToolCallReady, so a bare index could mix it with the next message's call.
                key = self.tool_ids.get(index) or f"{self.streaming}:{index}"
                return [StreamProgress(produced_work=True, tool_args=partial_json, tool_call_key=key)]
            if piece_type in {"thinking", "thinking_delta", "redacted_thinking"}:
                self.saw_thinking = True
                if piece_type != "redacted_thinking" and piece.get("thinking"):
                    return self._think(piece["thinking"])
        return []

    def _stop_message(self, session: LiveSession) -> None:
        if self.current is not None:
            self._count(self.current, session)
        self.current = self.streaming = None
        if self.calls and self.ended != "tool_use":
            # Claude Code ends a model message it gave up without that reason, and its calls are not made.
            msg = "Claude Code gave up the model message that called MindRoom's tools."
            raise ProviderUnavailable(msg, provider=session.provider)
        if self.calls:
            # The model message that called MindRoom's tools has ended: MindRoom's loop runs them now.
            self.stop_reason = "tool_use"
            self.reusable = True
        elif self.ended == "max_tokens":
            # Don't wait for Claude Code's internal output-token recovery attempts.
            self.stop_reason = "output_limit"
            self.raw_stop_reason = self.ended

    def _keep_call(self, block: ToolUseBlock, session: LiveSession) -> bool:
        if (call := _tool_call(block, session)) is None:
            if self.fork:
                msg = "Claude Code called an unoffered tool instead of writing a compaction summary."
                raise ProviderError(msg, provider=session.provider)
            return False
        self.calls.append(call)
        return True

    def _unstreamed_block(self, block: object, message_id: str | None) -> list[ModelEvent]:
        if isinstance(block, TextBlock) and block.text:
            return self._say(block.text, message_id)
        if isinstance(block, ThinkingBlock) and block.thinking:
            return self._think(block.thinking)
        return []

    def _assistant(self, message: AssistantMessage, session: LiveSession) -> list[ModelEvent]:
        """Keep a complete block's tool call; a message that did not stream also gives its text and its usage."""
        if message.error is not None:
            # The text of a request that failed is Claude Code's diagnostic, not an answer.
            self.error = message.error
            return []
        events: list[ModelEvent] = []
        if message.message_id not in self.seen:
            self.seen[message.message_id] = False
            if message.usage is not None:
                self._count(message.usage, session)
                events = self._reported()
        unoffered = False
        for block in message.content:
            self.saw_thinking |= isinstance(block, ThinkingBlock)
            if isinstance(block, ToolUseBlock):
                unoffered |= not self._keep_call(block, session)
            elif not self.seen[message.message_id]:
                events += self._unstreamed_block(block, message.message_id)
        if unoffered and (message.message_id is None or message.message_id != self.unoffered_message):
            self.unoffered_message = message.message_id
            self.unoffered_rounds += 1
            if self.unoffered_rounds > _MAX_UNOFFERED_ROUNDS:
                msg = "Claude repeatedly called tools MindRoom did not offer."
                raise ProviderError(msg, provider=session.provider)
        if self.calls and self.streaming is None:
            # No end of a model message follows calls that did not stream, so which call is its last is not known.
            msg = "Claude Code did not stream the model message that called MindRoom's tools."
            raise ProviderUnavailable(msg, provider=session.provider)
        return events


def _tool_call(block: ToolUseBlock, session: LiveSession) -> dict[str, Any] | None:
    """Return the call of a MindRoom tool the model wrote, which the process then waits on; None for any other."""
    short = block.name.removeprefix(TOOL_PREFIX)
    name = session.bridge.names.get(short) if block.name.startswith(TOOL_PREFIX) else None
    if name is None:
        # The process has only MindRoom's tools, so Claude Code answers this call with an error the model can correct.
        session.bridge.ignore(block.id)
        logger.warning("claude_code_unoffered_tool_called", tool=block.name)
        return None
    if not session.bridge.made(block.id, short, block.input):
        msg = f"Claude wrote the tool call {block.id} twice."
        raise ProviderError(msg, provider=session.provider)
    return stored_tool_call(block.id, name, json.dumps(block.input))


def _turn_failure(
    result: ResultMessage,
    *,
    error: str | None,
    session: LiveSession,
) -> ProviderError | None:
    """Return the error of a Claude Code turn that ``result`` ended in failure, or None for one that succeeded.

    ``error`` is the kind Claude Code gave the failed request and ``rejected`` the plan limit it reported. Claude
    Code retries a request itself before it gives up, so no failure here is retryable.
    """
    status = result.api_error_status
    if not result.is_error and (status is None or status < 400):
        return None
    provider, rejected = session.provider, session.rejected
    text = result.result or "\n".join(result.errors or ()) or "Claude Code could not finish its reply"
    text = session.target.redact(text)
    if error == "authentication_failed" or "/login" in text:
        return AuthenticationFailed(
            f"Claude Code is not signed in. {session.target.sign_in_hint}",
            provider=provider,
            status_code=401,
        )
    rejected = rejected if rejected is not None and rejected.status == "rejected" else None
    if error == "rate_limit" or (rejected is not None and status == 429):
        window = session.target.redact(rejected.rate_limit_type or "").replace("_", " ") if rejected is not None else ""
        message = f"Claude subscription limit reached ({window})." if window else "Claude subscription limit reached."
        reset_in: float | None = None
        if rejected is not None and rejected.resets_at:
            resets_at = datetime.fromtimestamp(rejected.resets_at, UTC)
            message += f" Resets at {resets_at.isoformat()}."
            reset_in = max((resets_at - datetime.now(UTC)).total_seconds(), 0.0) or None
        return ProviderError(
            message,
            provider=provider,
            status_code=429,
            code=QUOTA_EXHAUSTED,
            retry_after_seconds=reset_in,
        )
    classified = classify_provider_error(text, provider=provider, status_code=status)
    if not classified.retryable:
        return classified
    return ProviderError(
        f"{text} (Claude Code already retried the request.)",
        provider=provider,
        status_code=status,
        already_retried=True,
    )


def _only_mindrooms_tools(init: dict[str, Any], session: LiveSession) -> bool:
    """Return whether the message that starts a turn lists exactly the offered tools and their server, connected."""
    tools, servers = init.get("tools"), init.get("mcp_servers")
    if not isinstance(tools, list) or not isinstance(servers, list):
        return False
    inventory = session.bridge.expected_inventory()
    connected = [(server.get("name"), server.get("status")) for server in servers]
    return sorted(map(str, tools)) == session.bridge.offered_names() and connected == [
        (name, status) for name, (status, _) in inventory.items()
    ]


async def read_step(
    session: LiveSession,
    identity: ModelIdentity,
    timer: TurnTimer,
    *,
    fork: bool = False,
) -> AsyncIterator[ModelEvent]:
    """Yield the events of the next model step of ``session``; the finished turn is the last one.

    ``session.answer`` holds the step's answer if the process can be reused, otherwise None.
    """
    step = _Step(fork=fork)
    while step.stop_reason is None:
        message = await session.process.messages.get()
        if isinstance(message, Exception):
            msg = f"Claude Code stopped: {session.target.redact(str(message))}"
            raise ProviderUnavailable(msg, provider=identity.provider) from (
                None if session.target.profile else message
            )
        for event in timer.chunk(step.accept(message, session)):
            yield event
    if (failure := session.bridge.failure) is not None:
        raise ProviderUnavailable(failure, provider=identity.provider)
    for call in step.calls:
        yield timer.output(ToolCallReady(call))
    timer.decode_unreliable |= (
        step.has_ledger_output or step.saw_thinking or len(step.seen) != 1 or not all(step.seen.values())
    )
    content = "".join(step.text) or None
    session.answer = answer_of(content, step.calls) if step.reusable else None
    if step.stop_reason == "output_limit":
        logger.warning(
            "claude_output_limit_reached",
            model_id=identity.id,
            stop_reason=step.raw_stop_reason,
            tool_calls=len(step.calls),
        )
    for event in finished_turn(
        identity,
        timer,
        content=content,
        reasoning="".join(step.reasoning) or None,
        tool_calls=step.calls,
        usage=step.usage,
        stop_reason=step.stop_reason,
        raw_stop_reason=step.raw_stop_reason,
        request_tokens=tuple(step.request_tokens),
    ):
        yield event
