"""Stop model streams that stall or whose recent output repeats exactly.

The guard sees only emitted deltas: Chat Completions can hold leading whitespace while looking for an inline thinking
block, so a whitespace-only stream in that state is not checked in flight.

The idle limit ends attempts with no provider activity for too long. Adapters report semantic provider data
without output as ``StreamProgress``, so long tool-call arguments or hosted-tool work keep an attempt alive.
HTTP read timeouts cannot catch a stall when a proxy sends keepalives while an upstream hangs. SDKs may drop
SSE comments but decode named heartbeat frames (such as ``event: keepalive``), which the wire adapters filter.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Literal

from mindroom.llm.errors import STREAM_DEGENERATE, STREAM_STALLED, ProviderUnavailable
from mindroom.llm.provider import AttemptDeadlineError, ReasoningDelta, StreamProgress, TextDelta, ToolCallReady
from mindroom.logging_config import get_logger
from mindroom.tool_system.context_bound_streams import closing_async_stream

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from mindroom.llm.provider import ModelProvider, ModelRequest, StreamEvent

__all__ = ["stream_guard_stream"]

logger = get_logger(__name__)

_WINDOW_CHARS = 16_384
_MAX_PERIOD = 1_024
_CHECK_INTERVAL = 2_048
_PROBE_LEN = 32

type _Channel = Literal["text", "reasoning"] | tuple[Literal["tool_args"], int | str | None]


def _detect_period(tail: str) -> int | None:
    n = len(tail)
    if n < _WINDOW_CHARS:
        return None
    probe = tail[-_PROBE_LEN:]
    for p in range(1, _MAX_PERIOD + 1):
        if tail.endswith(probe, 0, n - p) and tail.startswith(tail[p:]):
            return p
    return None


@dataclass(slots=True)
class _Tail:
    chunks: list[str] = field(default_factory=list)
    buffered_chars: int = 0
    chars_since_check: int = 0
    chars_streamed: int = 0

    def add(self, chunk: str) -> int | None:
        """Keep only the recent tail, checking periodically once it fills a window."""
        size = len(chunk)
        self.chars_streamed += size
        self.chars_since_check += size
        self.chunks.append(chunk)
        self.buffered_chars += size
        check = self.buffered_chars >= _WINDOW_CHARS and self.chars_since_check >= _CHECK_INTERVAL
        if check or self.buffered_chars > 2 * _WINDOW_CHARS:
            recent = chunk if size >= _WINDOW_CHARS else "".join(self.chunks)
            self.chunks = [recent[-_WINDOW_CHARS:]]
            self.buffered_chars = _WINDOW_CHARS
        if check:
            self.chars_since_check = 0
            return _detect_period(self.chunks[0])
        return None


async def _next_event(
    stream: AsyncIterator[StreamEvent],
    *,
    idle_timeout_seconds: float | None,
    provider: str,
    deadline_error: AttemptDeadlineError | None,
) -> StreamEvent | None:
    """Return the next event, raising once the provider stays silent past the idle limit."""
    if idle_timeout_seconds is None:
        return await anext(stream, None)
    deadline = asyncio.timeout(idle_timeout_seconds)
    try:
        async with deadline:
            return await anext(stream, None)
    except TimeoutError:
        if not deadline.expired():
            raise
        if deadline_error is not None and deadline_error.error is not None:
            raise deadline_error.error from None
        msg = f"Model stream stalled: no provider event for {idle_timeout_seconds:g}s"
        raise ProviderUnavailable(msg, provider=provider, status_code=504, code=STREAM_STALLED) from None


async def stream_guard_stream(
    inner: ModelProvider,
    request: ModelRequest,
    *,
    idle_timeout_seconds: float | None = None,
) -> AsyncIterator[StreamEvent]:
    """Raise before forwarding the delta that reveals a repeating output tail."""
    tails: dict[_Channel, _Tail] = {}
    timeout = idle_timeout_seconds if request.overrides.transient_retries == "pipeline" else None
    deadline_error = AttemptDeadlineError() if timeout is not None else None
    if deadline_error is not None:
        request = replace(request, deadline_error=deadline_error)
    events = inner.stream(request)
    async with closing_async_stream(events):
        # Once an event arrives, its processing and any resulting stream close are outside the read deadline.
        while (
            event := await _next_event(
                events,
                idle_timeout_seconds=timeout,
                provider=inner.identity.provider,
                deadline_error=deadline_error,
            )
        ) is not None:
            channel: _Channel | None = None
            chunk = ""
            match event:
                case TextDelta(text=chunk):
                    channel = "text"
                case ReasoningDelta(text=chunk):
                    channel = "reasoning"
                case StreamProgress(tool_args=chunk, tool_call_key=key):
                    channel = ("tool_args", key)
                case ToolCallReady(call=call):
                    tails.pop(("tool_args", call.get("id")), None)
                    tails.pop(("tool_args", None), None)
            if channel is not None and chunk:
                if (tail := tails.get(channel)) is None:
                    tails[channel] = tail = _Tail()
                if (period := tail.add(chunk)) is not None:
                    channel_name = channel[0] if isinstance(channel, tuple) else channel
                    logger.warning(
                        "stream_repetition_detected",
                        provider=inner.identity.provider,
                        model_id=inner.identity.id,
                        channel=channel_name,
                        period=period,
                        chars_streamed=tail.chars_streamed,
                        window_chars=_WINDOW_CHARS,
                    )
                    msg = f"Model stream repeated in {channel_name}: period {period}, {tail.chars_streamed} chars streamed"
                    raise ProviderUnavailable(msg, provider=inner.identity.provider, code=STREAM_DEGENERATE)
            yield event
