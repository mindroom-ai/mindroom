# Adapted from Agno (https://github.com/agno-agi/agno), Copyright 2025-2026 Agno Inc., Apache License 2.0; modified by MindRoom.
"""Gemini provider adapter over google-genai, for the Gemini API and Vertex AI (``vertexai: true``).

The provider registry imports this module, and with it the SDK, when it builds a Gemini model.
The Gemini API authenticates with the configured or shared Google key. Vertex AI takes its project, location, and
credentials file from the config, else ``GOOGLE_CLOUD_PROJECT``, ``GOOGLE_CLOUD_LOCATION``, and
``GOOGLE_APPLICATION_CREDENTIALS`` in the runtime env, else the SDK's application default credentials.
"""

from __future__ import annotations

import asyncio
import threading
from collections.abc import Mapping
from contextlib import aclosing
from dataclasses import dataclass, field, replace
from functools import partial
from typing import TYPE_CHECKING, Any, ClassVar, cast

from google import genai
from google.genai.errors import APIError
from pydantic import ValidationError
from pydantic.alias_generators import to_camel

from mindroom.constants import PROVIDER_ENV_KEYS
from mindroom.credentials.environment import get_secret_from_env
from mindroom.llm.errors import InvalidRequest, ProviderError, ToolFreeRequestUnsupported
from mindroom.llm.message_meta import MessageMeta
from mindroom.llm.messages import system_text
from mindroom.llm.provider import Capabilities, ModelIdentity
from mindroom.llm.request_context import apply_request_headers
from mindroom.llm.request_identity import v2_digest, wire_context_key
from mindroom.providers.assistant_turn import ABNORMAL_STOP_REASONS, TurnTimer, cache_route_stamp, finished_turn
from mindroom.providers.credentials import gemini_uses_vertexai, model_api_key
from mindroom.providers.errors import (
    classify_provider_error,
    missing_api_key_error,
    provider_failure,
    quota_display_error,
)
from mindroom.providers.extra_kwargs import settings_from_extra_kwargs, settings_params
from mindroom.providers.gemini.files import uploaded_file_uri
from mindroom.providers.gemini.settings import GeminiSettings, merge_gemini_headers
from mindroom.providers.gemini.wire import (
    GeminiReply,
    MediaRoute,
    format_contents,
    function_declarations,
    gemini_request_parts,
    malformed_tool_call_error,
    read_chunk,
    rejected_media,
    reply_provider_data,
    stop_reason,
    without_tool_selection,
)
from mindroom.providers.google_adc import with_runtime_application_credentials
from mindroom.providers.identity import model_identity
from mindroom.providers.model_families import parse_gemini_version
from mindroom.providers.prompt_cache_policy import configured_prompt_cache_policy
from mindroom.providers.tool_policy import disables_tools
from mindroom.providers.wire_options import non_secret_routing_headers
from mindroom.token_counting.families import counter_for_model
from mindroom.token_counting.requests import RequestParts, route_request_tokens

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, AsyncIterator

    from google.genai import Client
    from google.genai.types import GenerateContentConfig, GenerateContentResponse

    from mindroom.config.models import ModelConfig
    from mindroom.constants import RuntimePaths
    from mindroom.llm.provider import ModelRequest, StreamEvent, TokenCounter

_SAMPLING_CONTROL_NAMES = frozenset({"temperature", "top_p", "top_k"})
_DECODING_CONFIG_FIELDS = _SAMPLING_CONTROL_NAMES | {
    "max_output_tokens",
    "stop_sequences",
    "seed",
    "presence_penalty",
    "frequency_penalty",
    "logprobs",
    "response_logprobs",
    "candidate_count",
}
_REST_DECODING_CONFIG_FIELDS = frozenset(map(to_camel, _DECODING_CONFIG_FIELDS))
_NON_CONTEXT_CONFIG_FIELDS = (
    _DECODING_CONFIG_FIELDS
    | _REST_DECODING_CONFIG_FIELDS
    | {
        "http_options",
        "system_instruction",
        "systemInstruction",
    }
)
# How the SDK's ``ValueError`` begins when a Gemini API client has no API key at all.
_NO_API_KEY_ERROR = "No API key was provided."


def _provider_default_sampling(model_id: str) -> bool:
    version = parse_gemini_version(model_id)
    if version is None:
        return False
    if version >= (3, 6):
        return True
    # Gemini 3.5 Flash-Lite also requires default sampling, including its dated and preview variants.
    name = model_id.lower().rsplit("/", 1)[-1]
    return name == "gemini-3.5-flash-lite" or name.startswith("gemini-3.5-flash-lite-")


@dataclass(slots=True, kw_only=True)
class GeminiProvider:
    """One Gemini model; the SDK client is built on the first request and reused."""

    identity: ModelIdentity
    capabilities: Capabilities
    settings: GeminiSettings
    _client: Client | None = field(default=None, init=False, repr=False)
    _client_lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False, compare=False)
    # Gemini keeps no history of its own; every request replays it.
    native_history_route: ClassVar[None] = None

    @property
    def model_params(self) -> dict[str, Any]:
        """The route's JSON-safe, non-secret settings."""
        return settings_params(self.settings)

    @property
    def token_counter(self) -> TokenCounter:
        """Gemini's tokenizer does not run locally, so the route estimates; a tuned model's id need not name Gemini."""
        return counter_for_model(self.identity, family="gemini")

    def request_tokens(self, request: ModelRequest, *, start: int = 0) -> int:
        """Estimate what ``request`` gives the model, from the parts and declarations ``stream`` sends for it."""
        extra_body = self.settings.effective_http_extra_body()
        if "contents" in extra_body:
            # Raw history has no matching typed suffix or media costs.
            parts = RequestParts(self.token_counter)
            tools = ()
            if not start:
                config = self._generation_config(request, system_text(request.messages) or None)
                instruction = config.get("system_instruction", config.get("systemInstruction"))
                _raw_content_parts(extra_body.get("systemInstruction", instruction), parts)
                tools = extra_body.get("tools", config.get("tools"))
            contents = extra_body["contents"]
            if isinstance(contents, (list, tuple)):
                for content in contents:
                    _raw_content_parts(content, parts)
            else:
                parts.value(contents)
            for tool in tools if isinstance(tools, (list, tuple)) else (tools,):
                parts.value(tool)
            return parts.counted()
        return route_request_tokens(self.token_counter, request, start, self._parts)

    @property
    def cache_route_key(self) -> str:
        """Identify the Gemini route without constructing a client or reading credentials."""
        return self._cache_route_key()

    def _cache_route_key(self, injected: Mapping[str, str] | None = None) -> str:
        identity, settings = self.identity, self.settings
        client = self._client_params()
        client_http = client["http_options"]
        gen_http = settings.resolved_generation_config()["http_options"]
        headers = non_secret_routing_headers(merge_gemini_headers(client_http.get("headers"), gen_http.get("headers")))
        headers |= non_secret_routing_headers(injected, dynamic=True, tracked=headers)
        client_url = settings.effective_client_base_url
        gen_url = gen_http.get("base_url")
        scope = gen_http.get("base_url_resource_scope", client_http.get("base_url_resource_scope"))
        collection = isinstance(scope, str) and scope.upper() == "COLLECTION"
        # With explicit Vertex auth, a shadowed client URL matters only for a COLLECTION path.
        explicit_auth = (client.get("project") and client.get("location")) or client.get("api_key")
        url_kind = None
        if client["vertexai"] and client_url and (not gen_url or collection or not explicit_auth):
            url_kind = "googleapis" if client_url.endswith(".googleapis.com") else "custom"
        return v2_digest(
            (
                identity.id,
                identity.provider,
                identity.endpoint,
                client["vertexai"],
                client.get("project"),
                client.get("location"),
                gen_http.get("api_version", settings.effective_client_api_version),
                (gen_url or client_url, url_kind),
                "COLLECTION" if collection else scope,
                settings.cached_content,
                settings.cache_system_prompt,
                headers,
            ),
        )

    def context_key(self, request: ModelRequest) -> str | None:
        """Fingerprint the effective generation config and body overrides that can change cache accounting."""
        extra_body = self.settings.effective_http_extra_body()
        if "contents" in extra_body:
            return None
        try:
            config = self._request_config(replace(request, messages=()), None)
        except ToolFreeRequestUnsupported:
            # Sizing this history must not reject a request that could answer on a different route.
            return None
        if not isinstance(config, dict):
            config = config.model_dump(mode="json", exclude_none=True, exclude={"http_options"})
        # Typed system text takes precedence; it already contributes through the message prefixes.
        authored_system = None
        if not any(message.role == "system" and message.get_content_string() for message in request.messages):
            authored_system = config.get("system_instruction", config.get("systemInstruction"))
        return wire_context_key(
            cache_route_key=self.cache_route_key,
            body={
                "config": {key: value for key, value in config.items() if key not in _NON_CONTEXT_CONFIG_FIELDS},
                "system_instruction": authored_system,
                "extra_body": _cache_body_overrides(extra_body),
            },
            request=request,
            flags=(self._sends_server_tool_parts(request), request.tool_choice, request.overrides.prompt_cache),
        )

    def _parts(self, request: ModelRequest, start: int, parts: RequestParts) -> None:
        gemini_request_parts(
            request.messages[start:],
            parts,
            tools=() if request.tool_free_text else self._generation_config(request, None).get("tools", ()),
            server_tool_parts=self._sends_server_tool_parts(request),
            media_model=None if self._client_params()["vertexai"] else self.identity,
            static=not start,
            fallback_model=request.fallback_model,
        )

    async def stream(self, request: ModelRequest) -> AsyncIterator[StreamEvent]:
        """Send one streamed ``generateContent`` request and yield its events.

        Validate the config before uploading media; normalize SDK and transport errors from both calls.
        """
        timer = TurnTimer(text_decode_only=True)
        reply = GeminiReply()
        provider = self.identity.provider
        # Client construction reads credentials from disk; its failures are configuration errors, not transient.
        try:
            client = self._client if self._client is not None else await asyncio.to_thread(self._sdk_client)
        except ValueError as error:
            # A Gemini API client finds no key in the config, the dashboard, or the variables the SDK reads.
            if not str(error).startswith(_NO_API_KEY_ERROR):
                raise
            raise missing_api_key_error(PROVIDER_ENV_KEYS["google"], provider=provider) from error
        # The client, which ``client_params`` can switch to Vertex AI, names the route; Vertex AI has no Files API.
        upload = None if client.vertexai else partial(uploaded_file_uri, client, provider=provider)
        try:
            config = self._request_config(request, system_text(request.messages) or None)
            contents = await format_contents(
                request.messages,
                MediaRoute(provider, upload),
                # A decision request asks for no server-side tool parts (``without_tool_selection``).
                server_tool_parts=self._sends_server_tool_parts(request),
                media_model=None if client.vertexai else self.identity,
                fallback_model=request.fallback_model,
            )
            routing = self._dispatch_routing(config, warm_only=request.overrides.warm_cache_only)
            # The request dicts use google-genai's field names; the SDK validates them into its types.
            call = {"model": self.identity.id, "contents": cast("Any", contents), "config": cast("Any", config or None)}
            await request.on_send(_sent_body(call))
            chunks = await client.aio.models.generate_content_stream(**call)
            async with aclosing(cast("AsyncGenerator[GenerateContentResponse]", chunks)) as responses:
                async for chunk in responses:
                    for event in timer.chunk(read_chunk(reply, chunk)):
                        yield event
        except ProviderError:
            # Media and chunk failures arrive normalized.
            raise
        except Exception as error:
            failure = _provider_error(error, provider=provider)
            if isinstance(error, APIError):
                failure.rejected_media = rejected_media(error.message, request.messages)
            raise failure from error
        if not reply.finished:
            # The stream ended before Gemini ended the reply, so the turn did not finish.
            return
        for event in self._finished_turn(reply, timer, routing):
            yield event

    def _finished_turn(self, reply: GeminiReply, timer: TurnTimer, cache_routing: str | None) -> list[StreamEvent]:
        """Return the events that end a reply Gemini ended, or raise its malformed call."""
        if (malformed := malformed_tool_call_error(reply, provider=self.identity.provider)) is not None:
            raise malformed
        resolved_stop = stop_reason(reply)
        return finished_turn(
            self.identity,
            timer,
            content=reply.content or None,
            reasoning=reply.reasoning or None,
            tool_calls=reply.tool_calls,
            provider_data=reply_provider_data(reply),
            meta=MessageMeta(cache_routing=cache_routing),
            usage=reply.usage,
            stop_reason=resolved_stop,
            raw_stop_reason=(
                (reply.prompt_block_reason or reply.finish_reason) if resolved_stop in ABNORMAL_STOP_REASONS else None
            ),
        )

    def _dispatch_routing(
        self,
        config: dict[str, Any] | GenerateContentConfig,
        *,
        warm_only: bool,
    ) -> str | None:
        """Apply dynamic headers after media is ready and report any routing change."""
        _, injected = apply_request_headers({})
        if not injected:
            return None
        if isinstance(config, dict):
            options = config["http_options"]
            options["headers"] = merge_gemini_headers(options.get("headers"), injected)
        elif (http_options := config.http_options) is not None:
            http_options.headers = merge_gemini_headers(http_options.headers, injected)
        return cache_route_stamp(self.cache_route_key, self._cache_route_key(injected), warm_only=warm_only)

    def _request_config(
        self,
        request: ModelRequest,
        system_instruction: str | list[Any] | None,
    ) -> dict[str, Any] | GenerateContentConfig:
        """Return the generation config, suppressing tools and rejecting opaque settings when tools are disabled."""
        config = self._generation_config(request, system_instruction)
        if disables_tools(request.tool_choice):
            if self.settings.effective_http_extra_body():
                msg = "Cannot disable tools with Gemini body overrides. Configure a tool-free model or fallback."
                raise ToolFreeRequestUnsupported(msg, provider=self.identity.provider)
            return without_tool_selection(
                config,
                vertexai=self._client_params()["vertexai"],
                provider=self.identity.provider,
                text_reply=request.tool_free_text,
                plain_text=request.overrides.plain_text,
            )
        return config

    def _generation_config(
        self,
        request: ModelRequest,
        system_instruction: str | list[Any] | None,
    ) -> dict[str, Any]:
        """Return the authored and generated generation config of one request, its tools as it sends them."""
        settings = self.settings
        overrides = request.overrides
        dedicated = {
            "safety_settings": settings.safety_settings,
            "temperature": settings.temperature if overrides.temperature is None else overrides.temperature,
            "top_p": settings.top_p,
            "top_k": settings.top_k,
            "max_output_tokens": settings.max_output_tokens,
            "stop_sequences": settings.stop_sequences,
            "logprobs": settings.logprobs,
            "presence_penalty": settings.presence_penalty,
            "frequency_penalty": settings.frequency_penalty,
            "seed": settings.seed,
            "cached_content": settings.cached_content,
        }
        # A dedicated setting replaces the authored ``generation_config`` key of the same name only when it is set.
        config: dict[str, Any] = {
            **settings.resolved_generation_config(),
            **{key: value for key, value in dedicated.items() if value is not None},
        }
        if system_instruction is not None:
            config["system_instruction"] = system_instruction
        if request.output_schema is not None:
            config["response_mime_type"] = "application/json"
            # The output schema goes as authored, as JSON Schema.
            config["response_json_schema"] = request.output_schema.model_json_schema()
        thinking = {
            "thinking_budget": settings.thinking_budget,
            "include_thoughts": settings.include_thoughts,
            "thinking_level": settings.thinking_level,
        }
        # Gemini ignores ``overrides.omit_thinking_setting`` and keeps the authored thinking config: Gemini 2.5 and 3
        # think by default, so dropping a ``thinking_budget: 0`` would turn thinking on, and the Pro models cannot turn
        # it off.
        if thinking := {key: value for key, value in thinking.items() if value is not None}:
            config["thinking_config"] = thinking
        config.update(self._tool_settings(request, authored_tool_config=config.get("tool_config")))
        config = {key: value for key, value in config.items() if value is not None}
        if self.capabilities.provider_default_sampling:
            config = {key: value for key, value in config.items() if key not in _SAMPLING_CONTROL_NAMES}
        return config

    def _sends_server_tool_parts(self, request: ModelRequest) -> bool:
        """Return whether ``request`` asks for server-side tool invocations, independent of video navigation."""
        return self._sends_search_beside_tools(request) and not disables_tools(request.tool_choice)

    def _sends_search_beside_tools(self, request: ModelRequest) -> bool:
        """Return whether ``request`` sends Google Search beside its function tools, as Gemini 3 and later take it.

        Such a request asks for the server-side search parts, as the Gemini API requires for that combination, which it
        supports on Gemini 3 and later models only (https://ai.google.dev/gemini-api/docs/generate-content/tool-combination).
        A model whose id names no such generation, an older model or an alias that may point at one, sends search in
        place of the function tools, which every model accepts. Vertex AI takes no search tool beside function calling
        (https://docs.cloud.google.com/vertex-ai/generative-ai/docs/grounding/grounding-with-google-search), so there
        search replaces the function tools too.
        """
        if not self.settings.search or not request.tools or self._client_params()["vertexai"]:
            return False
        version = parse_gemini_version(self.identity.id)
        return version is not None and version >= (3, 0)

    def _tool_settings(
        self,
        request: ModelRequest,
        *,
        authored_tool_config: Mapping[str, Any] | None,
    ) -> dict[str, Any]:
        """Return the request's ``tools`` and ``tool_config``; one it leaves out keeps the authored generation config's.

        Search beside the function tools adds its flag to the authored ``tool_config``, so authored settings such as
        the search's ``retrieval_config`` stay.
        """
        chosen: dict[str, Any] = {}
        declarations = function_declarations(request.tools)
        if self._sends_search_beside_tools(request):
            chosen["tools"] = [{"google_search": {}}, declarations]
            chosen["tool_config"] = {**(authored_tool_config or {}), "include_server_side_tool_invocations": True}
        elif self.settings.search:
            chosen["tools"] = [{"google_search": {}}]
        elif declarations is not None:
            chosen["tools"] = [declarations]
        return chosen

    def _sdk_client(self) -> Client:
        if self._client is None:
            with self._client_lock:
                if self._client is None:
                    self._client = genai.Client(**self._client_params())
        return self._client

    def _client_params(self) -> dict[str, Any]:
        return self.settings.client_options


def _api_error_names(error: APIError) -> tuple[str | None, str | None]:
    """Read a Google RPC ErrorInfo reason as well as the enclosing status or code."""
    body = error.details if isinstance(error.details, Mapping) else {}
    fields = nested if isinstance(nested := body.get("error"), Mapping) else body
    details = fields.get("details")
    reason = fields.get("reason")
    if not isinstance(reason, str) and isinstance(details, list):
        reason = next(
            (
                name
                for item in details
                if isinstance(item, Mapping)
                for name in (item.get("reason"), item.get("code"))
                if isinstance(name, str)
            ),
            None,
        )
    code = fields.get("code")
    status = error.status if isinstance(error.status, str) else None
    symbolic_code = code if isinstance(code, str) and not code.isdecimal() else None
    return (reason if isinstance(reason, str) else symbolic_code), status


def _provider_error(error: Exception, *, provider: str) -> ProviderError:
    """Return the normalized error for one failed request; any other exception propagates as it is.

    Vertex AI mints its Google access token inside the request, so its failures arrive here too. A request the
    account's billing stops is final and keeps the provider's message or raw body without the SDK wrapper.
    """
    if (failure := provider_failure(error, provider=provider)) is not None:
        return failure
    if isinstance(error, APIError):
        code, error_type = _api_error_names(error)
        failure = classify_provider_error(
            str(error),
            provider=provider,
            status_code=error.code,
            code=code,
            error_type=error_type,
        )
        return quota_display_error(failure, message=error.message, body=error.details)
    if isinstance(error, ValidationError):
        # The SDK rejected an authored generation setting; the same request cannot succeed.
        return InvalidRequest(str(error), provider=provider)
    raise error


def _raw_content_parts(content: object, parts: RequestParts) -> None:
    """Count raw Gemini text unescaped and conservatively size other parts as JSON."""
    if isinstance(content, Mapping) and isinstance(items := content.get("parts"), (list, tuple)):
        for item in items:
            parts.value(item["text"] if isinstance(item, Mapping) and isinstance(item.get("text"), str) else item)
    else:
        parts.value(content)


def _cache_body_overrides(extra_body: Mapping[str, Any]) -> dict[str, Any]:
    """Keep raw REST overrides except known decoding settings nested in ``generationConfig``."""
    body = dict(extra_body)
    if isinstance(config := body.get("generationConfig"), Mapping):
        context = {key: value for key, value in config.items() if key not in _REST_DECODING_CONFIG_FIELDS}
        if context:
            body["generationConfig"] = context
        else:
            body.pop("generationConfig")
    return body


def _sent_body(call: Mapping[str, Any]) -> dict[str, Any]:
    """Return the request as the adapter hands it to the SDK, in google-genai's field names.

    The config's ``http_options`` are request options, so they stay out. The SDK builds the REST body from the rest:
    camelCase names, with the system instruction, tools, and tool config at its top level and the other settings
    under ``generationConfig``.
    """
    config = call["config"] or {}
    if not isinstance(config, dict):
        config = cast("GenerateContentConfig", config).model_dump(
            mode="json",
            exclude_none=True,
            exclude={"http_options"},
        )
    return {**call, "config": {key: value for key, value in config.items() if key != "http_options"}}


def _vertex_kwargs(authored: dict[str, Any], runtime_paths: RuntimePaths) -> dict[str, Any]:
    """Fill a Vertex AI model's project, location, and Google credentials from the runtime env where it sets none.

    A model in express mode, with an ``api_key`` in ``client_params``, gets none of them, since google-genai refuses a
    key beside a project, a location, or credentials.
    """
    kwargs = dict(authored)
    if (kwargs.get("client_params") or {}).get("api_key"):
        return kwargs
    for key, variable in (("project_id", "GOOGLE_CLOUD_PROJECT"), ("location", "GOOGLE_CLOUD_LOCATION")):
        if not kwargs.get(key) and (value := get_secret_from_env(variable, runtime_paths=runtime_paths)):
            kwargs[key] = value
    return with_runtime_application_credentials(kwargs, runtime_paths)


def build_provider(model_config: ModelConfig, runtime_paths: RuntimePaths) -> GeminiProvider:
    """Build the adapter for a ``google`` or ``gemini`` model config; its settings record the resolved route."""
    vertexai = gemini_uses_vertexai(model_config, runtime_paths)
    # Vertex AI authenticates with Google Cloud credentials, so it never takes the shared key.
    extra_kwargs = {
        **(model_config.extra_kwargs or {}),
        "vertexai": vertexai,
        "api_key": model_api_key(model_config, runtime_paths),
    }
    if vertexai:
        extra_kwargs = _vertex_kwargs(extra_kwargs, runtime_paths)
    settings = settings_from_extra_kwargs(GeminiSettings, extra_kwargs, provider=model_config.provider)
    return GeminiProvider(
        identity=model_identity(model_config),
        capabilities=Capabilities(
            prompt_cache=configured_prompt_cache_policy(model_config),
            structured_output="native",
            # Gemini fetches Cloud Storage and HTTPS files and video links itself.
            url_media=frozenset({"file", "video"}),
            provider_default_sampling=_provider_default_sampling(model_config.id),
        ),
        settings=settings,
    )


__all__ = [
    "GeminiProvider",
    "build_provider",
]
