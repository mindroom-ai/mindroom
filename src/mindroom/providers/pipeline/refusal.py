"""End a request the model's safeguards refused with a typed error instead of a finished turn.

A safety filter's stop counts as a refusal: OpenRouter, for one, reports Claude's ``refusal`` as ``content_filter``.
Adapters report a turn's usage before completing it, so the refused request's usage reaches the caller and the
request log first; the error carries it too, for a caller that reads only the finished turn. A fallback route may answer, but no
stage retries the same model or resends the request without its media.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from mindroom.llm.errors import ModelSafeguardRefusal
from mindroom.llm.provider import ReportedUsage, TurnCompleted, UsageReported
from mindroom.tool_system.context_bound_streams import closing_async_stream

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from mindroom.llm.provider import ModelProvider, ModelRequest, StreamEvent

__all__ = ["refusal_stream"]


async def refusal_stream(inner: ModelProvider, request: ModelRequest) -> AsyncIterator[StreamEvent]:
    """Stream ``request``, raising ``ModelSafeguardRefusal`` in place of a turn a refusal or safety filter ended."""
    usage = ReportedUsage()
    events = inner.stream(request)
    try:
        async with closing_async_stream(events):
            async for event in events:
                usage.observe(event)
                if isinstance(event, TurnCompleted) and event.stop_reason in {"refusal", "content_filter"}:
                    raise ModelSafeguardRefusal(  # noqa: TRY301 - normalize completion and raised refusals together
                        provider=inner.identity.provider,
                        usage=event.message.metrics,
                        provider_code=event.raw_stop_reason,
                    )
                yield event
    except ModelSafeguardRefusal as error:
        error.model_id = error.model_id or inner.identity.id
        received = usage.received
        if error.usage.reported and (received is None or not received.reported):
            yield UsageReported(error.usage)
        elif not error.usage.reported and received is not None:
            error.usage = received
        raise
