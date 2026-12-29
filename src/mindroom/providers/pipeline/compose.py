"""Compose the request pipeline around one provider adapter.

Outermost first: the conversation's held system prompt, portable deferred tool search, media fallback, remote media
downloads, the selected plugin stage, the malformed tool-call guidance retry, stream retry, the safeguard refusal, the stream
guard for repetition and idle reads, and request logging. Stages close their inner streams so request logging sees each dispatch end even on
early close, repetition, or cancellation.
Refused attempts are logged too. A URL that cannot be downloaded fails inside the media fallback, which sends its
note instead. Retries never resend media a route rejected or download media again, since the guidance retry resends
the request the downloads produced. Every attempt sends the system prompt its conversation held when the request began.
"""

from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING

from mindroom.llm.tool_search import portable_tool_search_request, portable_tool_search_stream
from mindroom.providers.pipeline.guidance_retry import guidance_retry_stream
from mindroom.providers.pipeline.media import media_fallback_projection, media_fallback_stream
from mindroom.providers.pipeline.prompt_hold import held_request, prompt_hold_stream
from mindroom.providers.pipeline.refusal import refusal_stream
from mindroom.providers.pipeline.remote_media import remote_media_stream
from mindroom.providers.pipeline.request_log import RequestLog, logged_stream
from mindroom.providers.pipeline.retry import retrying_stream
from mindroom.providers.pipeline.stream_guard import stream_guard_stream
from mindroom.providers.pipeline.wrapped import RequestProjection, WrappedProvider

if TYPE_CHECKING:
    from collections.abc import Callable

    from mindroom.llm.provider import ModelProvider
    from mindroom.providers.pipeline.wrapped import ModelStage

__all__ = ["wrap_provider"]


def wrap_provider(
    adapter: ModelProvider,
    *,
    idle_timeout_seconds: float | None,
    media_fallback_prompt: str,
    request_log: RequestLog,
    warning_payload_vetoed: Callable[[], bool] | None = None,
    model_stage: ModelStage | None = None,
) -> ModelProvider:
    """Return ``adapter`` with the full request pipeline around its ``stream``."""
    warning_payload_vetoed = warning_payload_vetoed or request_log.payload_vetoed
    provider = WrappedProvider(adapter, partial(logged_stream, log=request_log))
    provider = WrappedProvider(provider, partial(stream_guard_stream, idle_timeout_seconds=idle_timeout_seconds))
    provider = WrappedProvider(provider, refusal_stream)
    provider = WrappedProvider(provider, partial(retrying_stream, payload_vetoed=warning_payload_vetoed))
    provider = WrappedProvider(provider, guidance_retry_stream)
    if model_stage is not None:
        provider = WrappedProvider(provider, *model_stage, portable_history=True)
    provider = WrappedProvider(provider, partial(remote_media_stream, payload_vetoed=warning_payload_vetoed))
    provider = WrappedProvider(
        provider,
        partial(
            media_fallback_stream,
            fallback_prompt=media_fallback_prompt,
            payload_vetoed=warning_payload_vetoed,
        ),
        media_fallback_projection(media_fallback_prompt),
    )
    provider = WrappedProvider(
        provider,
        portable_tool_search_stream,
        RequestProjection(lambda _inner, request: portable_tool_search_request(request)),
    )
    return WrappedProvider(provider, prompt_hold_stream, RequestProjection(held_request))
