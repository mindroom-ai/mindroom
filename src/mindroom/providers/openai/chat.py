"""The Chat Completions adapter shared by every OpenAI-compatible route.

A route fixes the endpoint, identity strings, wire rules, and capabilities (see ``build``); the per-model
settings come from ``extra_kwargs``.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, ClassVar, cast

import httpx2

from mindroom.llm.errors import WarmCacheUnavailableError
from mindroom.llm.message_meta import MessageMeta
from mindroom.llm.messages import system_texts
from mindroom.llm.provider import ToolCallReady, UsageReported
from mindroom.llm.request_context import apply_request_headers
from mindroom.llm.request_identity import v2_digest, wire_context_key
from mindroom.logging_config import get_logger
from mindroom.model_defaults import AZURE_OPENAI_API_VERSION_DEFAULT
from mindroom.providers.assistant_turn import ABNORMAL_STOP_REASONS, TurnTimer, cache_route_stamp, finished_turn
from mindroom.providers.extra_kwargs import force_prewarm_kwargs, sdk_request_body, settings_params
from mindroom.providers.names import is_openrouter_anthropic_upstream_only
from mindroom.providers.openai.adapter_common import (
    SDKClients,
    dynamic_routing_headers,
    is_openrouter_endpoint,
    native_tool_kind,
    raw_stream,
    reject_native_tools,
    request_settings,
    uses_openai_local_tokenizer,
    with_large_fields_untyped,
)
from mindroom.providers.openai.chat_wire import (
    SDK_OPTION_KEYS,
    ChatStream,
    ChatWire,
    chat_body_parts,
    chat_completion_parts,
    chat_request_kwargs,
    chat_stop_reason,
    chat_turn_error,
    folds_chat_tool_context_gauge,
    is_empty_keepalive_chunk,
    wraps_openrouter_gemini_tool_results,
)
from mindroom.providers.openai.errors import (
    attribute_openrouter_file_rejection,
    provider_error,
    rejected_download_media,
    rejected_media,
    sdk_failures,
)
from mindroom.providers.openai.openrouter_cache import (
    openrouter_prompt_cache_control,
    request_kwargs_with_prompt_cache,
    takes_automatic_markers,
)
from mindroom.token_counting.families import counter_for_model
from mindroom.token_counting.requests import RequestParts, route_request_tokens

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Mapping

    from mindroom.llm.errors import ProviderError
    from mindroom.llm.provider import Capabilities, ModelIdentity, ModelRequest, StopReason, StreamEvent, TokenCounter
    from mindroom.providers.openai.chat_wire import ChatTurnParts
    from mindroom.providers.openai.settings import ChatSettings

__all__ = ["ChatAdapter"]

logger = get_logger(__name__)

# These fields carry the history itself, control decoding, or attribute a request; none identify its fixed prefix.
_NON_CONTEXT_FIELDS = frozenset(
    {
        "messages",
        "stream",
        "prompt_cache_options",  # The cache route already identifies these, excluding diagnostic comparisons.
        "stream_options",
        "max_tokens",
        "max_completion_tokens",
        "temperature",
        "top_p",
        "top_k",
        "frequency_penalty",
        "presence_penalty",
        "repetition_penalty",
        "seed",
        "stop",
        "logit_bias",
        "logprobs",
        "top_logprobs",
        "n",
        "user",
        "metadata",
    },
)


@dataclass
class _WatchedBody(httpx2.AsyncByteStream):
    """A response body that records whether the SDK decoded it to its end.

    The SDK decodes the events through its first read of the body. After ``[DONE]`` it drains the rest of an HTTP/1.1
    body through a second read, so the connection returns to the pool, and that read's end says nothing.
    """

    body: httpx2.AsyncByteStream
    reads: int = 0
    decoded_to_end: bool = False

    async def __aiter__(self) -> AsyncIterator[bytes]:
        """Pass the body through, then record whether the decoding read ended it."""
        self.reads += 1
        decoding = self.reads == 1
        async for chunk in self.body:
            yield chunk
        if decoding:
            self.decoded_to_end = True

    async def aclose(self) -> None:
        """Close the body."""
        await self.body.aclose()


@dataclass(frozen=True, slots=True, kw_only=True)
class ChatAdapter:
    """One model behind a Chat Completions route."""

    identity: ModelIdentity
    capabilities: Capabilities
    wire: ChatWire
    settings: ChatSettings
    clients: SDKClients
    # Chat Completions keeps no history of its own.
    native_history_route: ClassVar[None] = None

    @property
    def model_params(self) -> dict[str, Any]:
        """The route's JSON-safe, non-secret settings."""
        return settings_params(self.settings)

    @property
    def token_counter(self) -> TokenCounter:
        """OpenAI's models count locally on routes that serve only them.

        Any other route may serve another model under an OpenAI name, so the name only picks its estimate.
        """
        return counter_for_model(
            self.identity,
            local_encoder=uses_openai_local_tokenizer(
                self.wire.route,
                self.identity.id,
                self.identity.endpoint,
                chat=True,
            ),
        )

    def request_tokens(self, request: ModelRequest, *, start: int = 0) -> int:
        """Estimate what ``request`` gives the model, from the body ``stream`` sends for it."""
        if self.settings.has_body_overrides(("messages",)):
            # Raw messages replace the typed history and have no matching media or reported reasoning usage.
            body = sdk_request_body(self._request_kwargs(replace(request, messages=())), SDK_OPTION_KEYS)
            parts = RequestParts(self.token_counter)
            parts.value(body.get("messages"))
            if not start:
                parts.value(body.get("tools"))
            return parts.counted()
        return route_request_tokens(self.token_counter, request, start, self._parts)

    @property
    def cache_route_key(self) -> str:
        """Fingerprint the configured Chat route and its effective cache partition."""
        return self._cache_route_key()

    def _cache_route_key(self, injected: Mapping[str, str] | None = None) -> str:
        settings = self.settings
        client = settings.client_params or {}
        azure_routing = (
            (
                client.get("azure_deployment", settings.azure_deployment),
                client.get("api_version", settings.api_version or AZURE_OPENAI_API_VERSION_DEFAULT),
            )
            if self.wire.route == "azure"
            else None
        )
        openrouter = self.wire.route == "openrouter"
        cache_key = settings.prompt_cache_key if self.wire.route == "kimi" else None
        # Keep the persisted route key where the replay format did not change.
        new_reasoning_replay = self.wire.route in {"openai", "llama_cpp"} and self.wire.replays_reasoning_content
        return v2_digest(
            (
                self.identity.id,
                self.identity.provider,
                self.identity.endpoint,
                self.wire.route,
                self.wire.system_role,
                *(("replay_reasoning_content",) if new_reasoning_replay else ()),
                azure_routing,
                *settings.routing_parts(
                    self.identity.id,
                    {**settings.routing_headers(), **(injected or {})},
                    cache_key=cache_key,
                    # OpenRouter puts a configured nonempty model list over even an authored extra body.
                    models=settings.models if openrouter else None,
                ),
                (settings.cache_system_prompt, settings.extended_cache_time) if openrouter else None,
            ),
        )

    def context_key(self, request: ModelRequest) -> str | None:
        """Identify the tool definitions and settings the body ``stream`` sends for ``request``."""
        if self.settings.has_body_overrides(("messages",)):
            return None
        # Claude upstreams can read the same prefix across write TTLs, including the marked tools.
        probe = replace(
            request,
            messages=(),
            prewarm=False,
            overrides=replace(request.overrides, prompt_cache_ttl=None),
        )
        body = sdk_request_body(self._request_kwargs(probe), SDK_OPTION_KEYS)
        # Wrapping changes the tokens Gemini sees compared with unwrapped requests.
        wrapping = (
            ("openrouter_gemini_tool_results",)
            if wraps_openrouter_gemini_tool_results(self.wire, body, self.identity.id)
            else ()
        )
        # Folding changes the wire prefix of stored meters without changing the canonical history.
        folding = (
            ("fold_tool_context_gauge",) if folds_chat_tool_context_gauge(self.wire, body, self.identity.id) else ()
        )
        return wire_context_key(
            cache_route_key=self.cache_route_key,
            body={key: value for key, value in body.items() if key not in _NON_CONTEXT_FIELDS},
            request=request,
            flags=(*wrapping, *folding, self._cache_control(probe)),
        )

    def _parts(self, request: ModelRequest, start: int, parts: RequestParts) -> None:
        # A suffix starts at an assistant, so it renders in isolation. Count tool definitions only for the full request.
        rendered = replace(request, messages=request.messages[start:]) if start else request
        body = sdk_request_body(self._request_kwargs(rendered), SDK_OPTION_KEYS)
        chat_body_parts(body, rendered.messages, parts, static=not start)

    def takes_system_update(self, request: ModelRequest) -> bool:
        """Return whether the body ``stream`` sends for ``request`` caches the system prompt, which an update keeps.

        ``Capabilities.system_updates`` of a route proven to take an update; anything the request authors turns the
        automatic markers off (``takes_automatic_markers``). The attachments are left out of the body it checks: their
        parts carry no marker, and reading them belongs to the send, whose pipeline stands in for one it cannot read.
        """
        if self._cache_control(request) is None:
            return False
        bare = [replace(message, images=None, audio=None, videos=None, files=None) for message in request.messages]
        return takes_automatic_markers(self._chat_kwargs(replace(request, messages=bare)))

    def _cache_control(self, request: ModelRequest) -> dict[str, str] | None:
        if self.wire.route != "openrouter":
            return None
        # OpenRouter forwards Claude cache breakpoints to Anthropic upstreams.
        ttl = request.overrides.prompt_cache_ttl
        return openrouter_prompt_cache_control(
            self.identity.id,
            cache_system_prompt=self.settings.cache_system_prompt and request.overrides.prompt_cache,
            extended_cache_time=self.settings.extended_cache_time if ttl is None else ttl == "1h",
        )

    def _chat_kwargs(self, request: ModelRequest, inline_file_ids: dict[int, str] | None = None) -> dict[str, Any]:
        return chat_request_kwargs(
            model_id=self.identity.id,
            messages=request.messages,
            tools=request.tools,
            tool_choice=request.tool_choice,
            output_schema=request.output_schema,
            structured_output=self.capabilities.structured_output,
            settings=request_settings(self.settings, request.overrides, self.capabilities),
            wire=self.wire,
            provider=self.identity.provider,
            fallback_model=request.fallback_model,
            plain_text=request.overrides.plain_text,
            inline_file_ids=inline_file_ids,
        )

    def _request_kwargs(
        self,
        request: ModelRequest,
        *,
        for_dispatch: bool = False,
        inline_file_ids: dict[int, str] | None = None,
    ) -> dict[str, Any]:
        kwargs = self._chat_kwargs(request, inline_file_ids)
        # The cache ladder runs on the final body.
        cache_control = self._cache_control(request)
        if for_dispatch and (request.prewarm or (cache_control is not None and request.overrides.warm_cache_only)):
            if not takes_automatic_markers(kwargs):
                reason = "authored_cache_markers"
                raise WarmCacheUnavailableError(reason)
            if request.prewarm and (
                not self.capabilities.prompt_cache_prewarm
                or cache_control is None
                or not is_openrouter_anthropic_upstream_only(sdk_request_body(kwargs, SDK_OPTION_KEYS).get("provider"))
            ):
                reason = "prewarm_unsupported"
                raise WarmCacheUnavailableError(reason)
        if request.prewarm:
            force_prewarm_kwargs(kwargs)
        if cache_control is None:
            return kwargs
        return request_kwargs_with_prompt_cache(kwargs, cache_control, system_texts(request.messages))

    def _attribute_rejected_media(
        self,
        failure: ProviderError,
        error: Exception,
        kwargs: Mapping[str, Any],
        request: ModelRequest,
        inline_file_ids: Mapping[int, str] | None,
        dispatched: str | None,
    ) -> None:
        if inline_file_ids is not None and attribute_openrouter_file_rejection(
            failure,
            sdk_request_body(kwargs, SDK_OPTION_KEYS),
            inline_file_ids,
            identity=self.identity,
            learning_route=dispatched if request.rejected_inline_files is not None else None,
        ):
            return
        if self.wire.route != "openrouter":
            failure.rejected_media = rejected_media(
                error,
                kwargs,
                request.messages,
                chat=True,
                provider=self.identity.provider,
                endpoint=self.identity.endpoint,
            )
        else:
            # A download code can still name a kind, even though the upstream path was rewritten.
            failure.rejected_media = rejected_download_media(failure, request.messages, openrouter_error=error)

    async def stream(self, request: ModelRequest) -> AsyncIterator[StreamEvent]:  # noqa: C901, PLR0912
        """Send one Chat Completions request and yield its deltas, usage, and finished turn."""
        timer = TurnTimer(text_decode_only=self.wire.route == "openrouter")
        openrouter = is_openrouter_endpoint(self.wire.route, self.wire.endpoint)
        inline_file_ids: dict[int, str] | None = {} if openrouter else None
        # Reading and encoding attachments can be slow, so the body is built off the event loop.
        kwargs, injected = apply_request_headers(
            await asyncio.to_thread(self._request_kwargs, request, for_dispatch=True, inline_file_ids=inline_file_ids),
        )
        native = native_tool_kind(
            kwargs,
            self.identity.id,
            chat_completions=True,
            openrouter=openrouter,
        )
        reject_native_tools(request.tool_choice, native, provider=self.identity.provider)
        timer.decode_unreliable = native is not None
        dynamic = dynamic_routing_headers(kwargs, injected, tracked=self.settings.routing_headers()) if injected else {}
        track_route = bool(inline_file_ids) and request.rejected_inline_files is not None
        static = self.cache_route_key if dynamic or track_route or request.stamp_inline_retry_route else None
        dispatched = self._cache_route_key(dynamic) if dynamic else static
        cache_routing = (
            cache_route_stamp(static, dispatched, warm_only=request.overrides.warm_cache_only)
            if static is not None and dispatched is not None
            else None
        )
        if request.stamp_inline_retry_route:
            cache_routing = dispatched
        accumulator = None
        try:
            client = await self.clients.client()
            await request.on_send(sdk_request_body(kwargs, SDK_OPTION_KEYS))
            sdk_kwargs = with_large_fields_untyped(kwargs, ("messages", "tools"))
            if request.prewarm:
                reply = await client.chat.completions.create(**sdk_kwargs)
                parts = chat_completion_parts(reply.model_dump(exclude_unset=True))
            else:
                # Made as the request goes out: its reasoning's start is the send.
                accumulator = ChatStream(self.wire, breakpoint_cache=self._cache_control(request) is not None)
                sdk_stream = await client.chat.completions.create(**sdk_kwargs)
                # The SDK's chunks end alike at the ``[DONE]`` sentinel and where the body just ends, but the SDK
                # stops decoding at the sentinel, so a body decoded to its end never sent one.
                body = _WatchedBody(cast("httpx2.AsyncByteStream", sdk_stream.response.stream))
                sdk_stream.response.stream = body
                try:
                    async for chunk in raw_stream(sdk_stream):
                        # A chunk can update replay metadata without showing model progress.
                        events = accumulator.add(chunk)
                        if not events and is_empty_keepalive_chunk(chunk):
                            continue
                        for event in timer.chunk(events):
                            yield event
                finally:
                    await sdk_stream.close()
                if body.decoded_to_end and accumulator.parts.finish_reason is None:
                    # Servers may omit a finish reason or ``[DONE]``, but a stream with neither was cut off.
                    return
                parts = accumulator.parts
        except sdk_failures() as error:
            failure = provider_error(error, provider=self.identity.provider, endpoint=self.identity.endpoint)
            self._attribute_rejected_media(failure, error, kwargs, request, inline_file_ids, dispatched)
            raise failure from error
        final_deltas = accumulator.finish() if accumulator is not None else ()
        if request.prewarm and parts.usage is not None:
            yield UsageReported(parts.usage, final=False)
        stop_reason = self._resolve_terminal_stop(parts, prewarm=request.prewarm)
        for event in final_deltas:
            yield timer.output(event)
        # A stream assembles its tool calls from their pieces, so each is complete only now.
        for call in parts.tool_calls:
            yield timer.output(ToolCallReady(call))
        timer.saw_reasoning |= bool(parts.provider_data.get("reasoning_details"))
        for event in finished_turn(
            self.identity,
            timer,
            content=parts.content,
            reasoning=parts.reasoning,
            tool_calls=parts.tool_calls,
            provider_data=parts.provider_data,
            meta=MessageMeta(cache_routing=cache_routing),
            usage=parts.usage,
            stop_reason=stop_reason,
            raw_stop_reason=(
                (parts.native_finish_reason or ("refusal" if stop_reason == "refusal" else parts.finish_reason))
                if stop_reason in ABNORMAL_STOP_REASONS
                else None
            ),
        ):
            yield event

    def _resolve_terminal_stop(self, parts: ChatTurnParts, *, prewarm: bool) -> StopReason | None:
        """Log abnormal finishes, raise provider turn errors, and return the normalized stop reason."""
        stop_reason = chat_stop_reason(parts.finish_reason, parts.native_finish_reason, refused=parts.refused)
        turn_error = chat_turn_error(parts, provider=self.identity.provider)
        abnormal = stop_reason in ABNORMAL_STOP_REASONS and not (prewarm and stop_reason == "output_limit")
        if turn_error is not None or parts.finish_reason == "error" or abnormal:
            logger.warning(
                "chat_abnormal_finish",
                provider=self.identity.provider,
                model_id=self.identity.id,
                finish_reason=parts.finish_reason,
                native_finish_reason=parts.native_finish_reason,
                stop_reason=stop_reason,
            )
        if turn_error is not None:
            raise turn_error
        return stop_reason
