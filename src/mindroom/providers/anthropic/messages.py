"""The Claude adapter over the Anthropic Messages API, on the direct API, Vertex AI, and Bedrock Mantle.

One frozen adapter serves all three routes; per-request state travels in ``ModelRequest``. Each request builds
its SDK client and wire body off the event loop (Bedrock credential resolution and attachment encoding block),
streams the reply through the SDK's message stream, and parses the finished message once; the pipeline already
downloaded its URL media. The only state an adapter keeps is the ambient Google credentials a Vertex route
discovers once.
"""

from __future__ import annotations

import asyncio
import functools
import os
import re
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, cast

import anthropic
from anthropic import NOT_GIVEN, AsyncAnthropic, AsyncAnthropicVertex
from anthropic._constants import ANTHROPIC_API_VERSION
from anthropic.lib.streaming import (
    ParsedBetaContentBlockStopEvent,
    ParsedBetaMessageStopEvent,
    ParsedContentBlockStopEvent,
    ParsedMessageStopEvent,
)
from anthropic.types import RawContentBlockDeltaEvent, ToolUseBlock
from anthropic.types import TextDelta as AnthropicTextDelta
from anthropic.types import ThinkingDelta as AnthropicThinkingDelta
from anthropic.types.beta import (
    BetaMessage,
    BetaRawContentBlockDeltaEvent,
    BetaTextDelta,
    BetaThinkingDelta,
    BetaToolUseBlock,
)

from mindroom.constants import PROVIDER_ENV_KEYS
from mindroom.credentials.environment import get_secret_from_env
from mindroom.llm.errors import ProviderError, WarmCacheUnavailableError
from mindroom.llm.provider import (
    STRUCTURED_OUTPUT_TOOL,
    Capabilities,
    ModelIdentity,
    ModelRequest,
    NativeCompactionReplay,
    ReasoningDelta,
    StreamEvent,
    StreamProgress,
    TextDelta,
    ToolCallReady,
    UsageReported,
    hosted_tool_started,
    structured_output_tools,
)
from mindroom.llm.request_context import apply_request_headers
from mindroom.llm.request_identity import v2_digest, wire_context_key
from mindroom.logging_config import get_logger
from mindroom.model_defaults import ANTHROPIC_BASE_URL_DEFAULT
from mindroom.native_compaction import native_compaction_route
from mindroom.providers.anthropic.native_compaction import (
    COMPACTION_BETA,
    MIN_COMPACTION_THRESHOLD,
    ON_DEMAND_COMPACTION_BETA,
    authored_native_compaction_supported,
    compaction_context_management,
    managed_native_compaction_protocol,
    native_replay_messages_for_route,
    on_demand_compaction,
    record_native_checkpoint_on,
    uses_compaction_edit,
)
from mindroom.providers.anthropic.prompt_cache import (
    claude_loaded_tool_names,
    native_tool_search_supported,
    prepare_request_body,
)
from mindroom.providers.anthropic.settings import (
    ENDPOINT_VARIABLES,
    ClaudeRouteKind,
    ClaudeSettings,
    parse_claude_settings,
)
from mindroom.providers.anthropic.wire import (
    assistant_message_from_response,
    checks_thinking_prefix,
    claude_body_parts,
    format_claude_messages,
    format_claude_tools,
    parse_claude_usage,
    stop_reason_of,
    supports_forced_tool_use,
    supports_prefill,
    supports_structured_outputs,
    tool_call_from_block,
)
from mindroom.providers.assistant_turn import (
    ABNORMAL_STOP_REASONS,
    TurnTimer,
    cache_route_stamp,
    stamp_finished_turn,
    turn_end,
)
from mindroom.providers.claude_wire_blocks import SERVER_TOOL_USE_BLOCK_TYPE, as_dict
from mindroom.providers.credentials import model_api_key
from mindroom.providers.errors import (
    classify_provider_error,
    media_ids,
    missing_api_key_error,
    path_tokens,
    provider_failure,
    retry_after_seconds,
)
from mindroom.providers.extra_kwargs import sdk_request_body, settings_params
from mindroom.providers.google_adc import load_ambient_google_credentials, with_runtime_application_credentials
from mindroom.providers.identity import model_identity
from mindroom.providers.model_http_client import MODEL_HTTP_CLIENT
from mindroom.providers.names import provider_route
from mindroom.providers.prompt_cache_policy import configured_prompt_cache_policy
from mindroom.providers.wire_options import (
    merge_body_layers,
    merge_headers,
    non_secret_routing_headers,
    non_secret_routing_query,
    split_comma_header,
)
from mindroom.runtime_env_policy import AWS_ENV_BY_KEY, VERTEXAI_CLAUDE_ENV_BY_KEY
from mindroom.token_counting.families import counter_for_model
from mindroom.token_counting.requests import route_request_tokens
from mindroom.tool_system.dependencies import ensure_optional_deps, optional_dependency_environment

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Collection, Mapping, Sequence

    import httpx2
    from anthropic.lib.bedrock import AsyncAnthropicBedrockMantle
    from anthropic.types import Message as AnthropicMessage
    from google.auth.credentials import Credentials as GoogleCredentials
    from pydantic import BaseModel

    from mindroom.config.models import ModelConfig
    from mindroom.constants import RuntimePaths
    from mindroom.llm.messages import Message
    from mindroom.llm.provider import MediaKind, NativeHistoryRoute, StructuredOutput, TokenCounter
    from mindroom.token_counting.requests import RequestParts

    type _AsyncClaudeClient = AsyncAnthropic | AsyncAnthropicVertex | AsyncAnthropicBedrockMantle

logger = get_logger(__name__)

_STRUCTURED_OUTPUTS_BETA = "structured-outputs-2025-11-13"
# Replayed thinking whose earlier context changed is dropped instead of failing the request. The system prompt carries
# the date and the turn's memory and enrichment, and compaction and replay limits rewrite earlier turns, so a request
# regularly replays thinking produced after a different prefix; the API rejects such a request by default on accounts
# created from 2026-08-31. The default binding goes only on the routes shown to accept the beta, because a platform
# rejects a beta it does not take, so not on Bedrock; a request without a binding leaves out earlier turns' thinking
# instead (``_replays_earlier_thinking``).
_THINKING_BINDING_BETA = "thinking-binding-controls-2026-08-01"
_THINKING_BINDING_ROUTES: frozenset[ClaudeRouteKind] = frozenset({"anthropic", "vertexai_claude"})
_VERTEX_ENDPOINTS = {
    "global": "https://aiplatform.googleapis.com/v1",
    "us": "https://aiplatform.us.rep.googleapis.com/v1",
    "eu": "https://aiplatform.eu.rep.googleapis.com/v1",
}
# API version 2026-10-21, which every route of the SDK sends, rejects these on every model, even at their defaults.
_SAMPLING_CONTROL_NAMES = ("temperature", "top_p", "top_k")
# Bedrock serves 2026-10-21 for Claude 4.7 and later only
# (https://platform.claude.com/docs/en/api/migration-2026-10-21#upgrade), so an older model there keeps 2023-06-01,
# which takes sampling controls. A model id's first one or two short numbers after ``claude-`` are its version.
_BEDROCK_LEGACY_API_VERSION = "2023-06-01"
_FIRST_API_2026_BEDROCK_VERSION = (4, 7)
_CLAUDE_VERSION_NUMBERS = re.compile(r"(?<![0-9])[0-9]{1,2}(?![0-9])")
# The models whose dropped sampling controls were already logged, once each.
_SAMPLING_WARNED: set[tuple[str, str]] = set()
# The SDK's ``messages.stream`` arguments that are request options or headers, not body fields. The SDK adds its own
# ``stream`` flag to the body, and its Vertex AI and Bedrock clients rewrite the body for their platform.
_SDK_OPTION_KEYS = ("extra_headers", "extra_query", "extra_body", "timeout", "betas")
_NON_CONTEXT_FIELDS = frozenset(
    {"messages", "stream", "max_tokens", "stop_sequences", "metadata", *_SAMPLING_CONTROL_NAMES},
)


def vertex_project_and_region(settings: ClaudeSettings) -> tuple[str | None, str | None]:
    """Return the project and region a Vertex AI Claude client gets from its settings, None for one they leave unset.

    ``client_params`` win over the values the builder filled from the model's settings and the runtime env, as the
    client takes them.
    """
    client_params = settings.client_params or {}
    return client_params.get("project_id") or settings.project_id, client_params.get("region") or settings.region


def _route_endpoint(route: ClaudeRouteKind, settings: ClaudeSettings) -> str | None:
    """Return the endpoint identity of one Claude route, or None on Bedrock, which has none.

    Stored native-compaction checkpoints and the media limits learned from provider errors are keyed by it.

    It reads the route's values, which the builder filled from the runtime env, with ``client_params`` over them,
    as the client does.
    """
    base_url = (settings.client_params or {}).get("base_url") or settings.base_url
    if route == "anthropic":
        return str(base_url or ANTHROPIC_BASE_URL_DEFAULT).rstrip("/")
    if route == "vertexai_claude":
        project, region = vertex_project_and_region(settings)
        base_url = base_url or _VERTEX_ENDPOINTS.get(region or "", f"https://{region}-aiplatform.googleapis.com/v1")
        return f"{str(base_url).rstrip('/')}|{project}|{region}"
    return None


def _route_client_kwargs(route: ClaudeRouteKind, settings: ClaudeSettings) -> dict[str, Any]:
    """Return the credentials and endpoint of one route, before ``client_params`` and the HTTP client."""
    if route == "anthropic":
        return {"api_key": settings.api_key, "auth_token": settings.auth_token, "base_url": settings.base_url}
    if route == "vertexai_claude":
        # Unset values stay unset so the SDK reads CLOUD_ML_REGION, ANTHROPIC_VERTEX_PROJECT_ID, and
        # ANTHROPIC_VERTEX_BASE_URL itself.
        return {
            "region": NOT_GIVEN if settings.region is None else settings.region,
            "project_id": NOT_GIVEN if settings.project_id is None else settings.project_id,
            "base_url": settings.base_url,
        }
    return _bedrock_credentials(settings)


@dataclass(frozen=True, slots=True)
class _RequestBody:
    """One request's wire body, the messages it rendered after native projection, and how it rendered them."""

    kwargs: dict[str, Any]
    messages: Sequence[Message]
    beta: bool
    checkpoint_prefix: bool
    # The settings that change how messages render: native route, manual thinking, trailing user turn, earlier thinking.
    flags: tuple[object, ...]


@dataclass(slots=True)
class _AmbientGoogleCredentials:
    """Application Default Credentials a Vertex adapter discovers on first use and shares across its clients.

    The SDK refreshes the shared credentials' token only when it expires, so discovery and token minting
    happen once per adapter instead of on every request of a tool loop.
    """

    credentials: GoogleCredentials | None = None
    project_id: str | None = None

    def load(self) -> tuple[GoogleCredentials, str | None]:
        """Return the discovered credentials and the project they name, discovering them on the first call."""
        if self.credentials is None:
            self.credentials, self.project_id = load_ambient_google_credentials()
        return self.credentials, self.project_id


@dataclass(frozen=True, slots=True, kw_only=True)
class ClaudeProvider:
    """A Claude model behind one of the Anthropic Messages routes."""

    identity: ModelIdentity
    capabilities: Capabilities
    route: ClaudeRouteKind
    settings: ClaudeSettings
    http_client: httpx2.AsyncClient = MODEL_HTTP_CLIENT
    google_credentials: _AmbientGoogleCredentials = field(default_factory=_AmbientGoogleCredentials, compare=False)

    @property
    def native_history_route(self) -> NativeHistoryRoute:
        """Claude compacts history on the provider side where the route supports it or the model config authored it."""
        return self

    @property
    def keeps_legacy_api_version(self) -> bool:
        """Return whether the model is a Claude older than 4.7 on Bedrock, which sends API version 2023-06-01."""
        return _keeps_legacy_api_version(self.route, self.identity.id, self.settings)

    @property
    def model_params(self) -> dict[str, Any]:
        """The route's JSON-safe, non-secret settings."""
        return settings_params(self.settings)

    @property
    def cache_route_key(self) -> str:
        """Fingerprint the static, non-secret routing and cache policy of this Messages endpoint."""
        return self._cache_route_key()

    def _routing_headers(self, extra_headers: Mapping[str, Any] | None) -> dict[str, str]:
        version = _BEDROCK_LEGACY_API_VERSION if self.keeps_legacy_api_version else ANTHROPIC_API_VERSION
        return non_secret_routing_headers(
            merge_headers({"anthropic-version": version}, self.settings.authored_default_headers(), extra_headers),
        )

    def _cache_route_key(
        self,
        headers: Mapping[str, str] | None = None,
        added_betas: Collection[str] = (),
    ) -> str:
        settings = self.settings
        client_params = settings.client_params or {}
        extra_headers, authored_betas = settings.authored_beta_options()
        legacy_version = self.keeps_legacy_api_version
        routing_headers = {**self._routing_headers(extra_headers), **(headers or {})}
        routing_headers.pop("anthropic-beta", None)
        query = non_secret_routing_query(
            merge_body_layers(client_params.get("default_query"), (settings.request_params or {}).get("extra_query")),
        )
        endpoint, region = self.identity.endpoint, None
        if self.route == "bedrock_claude":
            region = client_params["aws_region"] if "aws_region" in client_params else _bedrock_region(settings)
            # Bedrock has no native-history endpoint identity, but the SDK can send to a configured gateway.
            if (base_url := client_params.get("base_url")) is not None:
                endpoint = str(base_url).rstrip("/")
        return v2_digest(
            (
                self.identity.id,
                self.identity.provider,
                endpoint,
                self.route,
                settings.sent_model_id(self.identity.id),
                region,
                settings.cache_system_prompt,
                settings.effective_cache_ttl(),
                settings.effective_cache_control(),
                legacy_version,
                routing_headers,
                sorted(set(authored_betas).union(added_betas)),
                query,
                # OpenRouter can change the upstream behind the same Messages URL based on these fields.
                tuple(settings.effective_body_field(name) for name in ("provider", "models", "fallbacks")),
            ),
        )

    @property
    def token_counter(self) -> TokenCounter:
        """Claude's tokenizer does not run locally, so the route estimates; a Bedrock profile ARN need not name Claude."""
        return counter_for_model(self.identity, family="claude")

    def native_compaction_settings(
        self,
        *,
        threshold: int | None,
        history_generation: str,
        allow_authored: bool,
    ) -> NativeCompactionReplay | None:
        """Return the replay settings of a request that wants compaction at ``threshold`` input tokens.

        A threshold under Claude's minimum, or one on a route without MindRoom-managed compaction, falls back
        to the authored provider policy when ``allow_authored`` and the model authored a compaction edit;
        otherwise the request runs without native compaction.
        """
        client_triggered = self.capabilities.native_compaction_client_triggered
        if not client_triggered and threshold is not None and threshold < MIN_COMPACTION_THRESHOLD:
            threshold = None
        if threshold is None or not self.capabilities.native_compaction:
            if not allow_authored or not authored_native_compaction_supported(route=self.route, settings=self.settings):
                return None
            threshold = None
        # Only Bedrock has no endpoint identity, and it compacts neither way.
        assert self.identity.endpoint is not None
        route = native_compaction_route(
            provider=self.identity.provider,
            model_id=self.identity.id,
            endpoint=self.identity.endpoint,
            history_generation=history_generation,
            protocol=ON_DEMAND_COMPACTION_BETA if client_triggered else None,
        )
        return NativeCompactionReplay(route=route, threshold=threshold)

    async def stream(self, request: ModelRequest) -> AsyncIterator[StreamEvent]:
        """Send one request and yield its events; the SDK's message stream accumulates the final message.

        ``message_start`` and ``message_delta`` report the usage so far, as a partial ``UsageReported``, so a stream
        that stops early still settles what Anthropic bills.
        """
        timer = TurnTimer()
        client, body = await asyncio.to_thread(self._prepare, request)
        kwargs, routing = self._dispatch_kwargs(body.kwargs, warm_cache_only=request.overrides.warm_cache_only)
        try:
            await request.on_send(sdk_request_body(kwargs, _SDK_OPTION_KEYS))
            if request.compact_on_demand:
                # The SDK's streamed accumulator drops signature_delta on compaction blocks. An explicit
                # timeout also bypasses the SDK's high-max_tokens check for non-streaming requests.
                assert isinstance(client, AsyncAnthropic)
                timeout = client.timeout
                kwargs.setdefault("timeout", 600.0 if timeout is None else timeout)
                response = await client.beta.messages.create(**kwargs)
                for ending in self._finished_turn(response, request, body, timer, cache_routing=routing):
                    yield ending
                return
            beta = body.beta or bool(kwargs.get("betas"))
            manager = client.beta.messages.stream(**kwargs) if beta else client.messages.stream(**kwargs)
            async with manager as events:
                async for event in events:
                    if event.type in _USAGE_EVENT_TYPES:
                        # The SDK has already added the event's usage to its accumulated message.
                        yield UsageReported(parse_claude_usage(events.current_message_snapshot.usage), final=False)
                    elif isinstance(event, (ParsedMessageStopEvent, ParsedBetaMessageStopEvent)):
                        for ending in self._finished_turn(event.message, request, body, timer, cache_routing=routing):
                            yield ending
                    elif (output := _output_event(event)) is not None:
                        yield timer.output(output)
                    elif event.type in _PROVIDER_EVENT_TYPES:
                        # Block starts, tool-call argument pieces, and server-tool blocks carry no output but
                        # show the provider is still working; the SDK's own convenience events repeat them.
                        yield _progress(event)
        except Exception as error:
            failure = _provider_error(error, provider=self.identity.provider)
            failure.rejected_media = _rejected_media(error, request.messages)
            raise failure from error

    def _dispatch_kwargs(
        self,
        static: dict[str, Any],
        *,
        warm_cache_only: bool,
    ) -> tuple[dict[str, Any], str | None]:
        """Overlay the bound headers once and verify their effective routing before the request goes out."""
        effective, injected = apply_request_headers(static)
        effective = _with_injected_betas(effective)
        if not injected:
            return effective, None
        headers = non_secret_routing_headers(
            injected,
            dynamic=True,
            tracked=self._routing_headers(static.get("extra_headers")),
        )
        headers.pop("anthropic-beta", None)  # The final beta list already includes the bound header.
        added_betas = set(effective.get("betas") or ()).difference(static.get("betas") or ())
        if not (headers or added_betas):
            return effective, None
        actual = self._cache_route_key(headers, added_betas)
        return effective, cache_route_stamp(self.cache_route_key, actual, warm_only=warm_cache_only)

    def _finished_turn(
        self,
        response: AnthropicMessage | BetaMessage,
        request: ModelRequest,
        body: _RequestBody,
        timer: TurnTimer,
        *,
        cache_routing: str | None,
    ) -> list[StreamEvent]:
        """Return the events that end a finished response, its message stamped with provenance and timings."""
        message = assistant_message_from_response(
            response,
            record_context_management=self.settings.context_management is not None,
        )
        stamp_finished_turn(message, self.identity, timer)
        if cache_routing is not None:
            message.meta = replace(message.meta, cache_routing=cache_routing)
        record_native_checkpoint_on(
            message,
            request.native_compaction,
            checkpoint_prefix=body.checkpoint_prefix,
            on_demand=request.compact_on_demand,
        )
        raw_stop_reason = response.stop_reason
        stop_reason = stop_reason_of(raw_stop_reason)
        if stop_reason == "output_limit":
            logger.warning(
                "claude_output_limit_reached",
                model_id=self.identity.id,
                stop_reason=raw_stop_reason,
                tool_calls=len(message.tool_calls or []),
            )
        elif stop_reason == "refusal":
            logger.warning("claude_safeguard_refusal", model_id=self.identity.id, stop_reason=raw_stop_reason)
        transformations = response.input_transformations if isinstance(response, BetaMessage) else None
        dropped = [entry for entry in transformations or () if entry.type == "thinking_dropped"]
        if dropped:
            # The model answered without that earlier reasoning; ``reasons`` says why: the context before it changed, or
            # another model, organization, or end user produced it.
            logger.info(
                "claude_replayed_thinking_dropped",
                model_id=self.identity.id,
                blocks=len(dropped),
                reasons=sorted({entry.reason for entry in dropped}),
            )
        return turn_end(
            message,
            stop_reason,
            raw_stop_reason=raw_stop_reason if stop_reason in ABNORMAL_STOP_REASONS else None,
        )

    def _output_format(self, schema: type[BaseModel] | None) -> dict[str, Any] | None:
        """Return the ``output_config.format`` value, or None on every route but ``native``.

        A ``forced_tool`` route answers through the forced ``structured_output`` call, and a JSON-mode route relies on
        the prompt asking for JSON.
        """
        if schema is None or self.capabilities.structured_output != "native":
            return None
        return {"type": "json_schema", "schema": anthropic.transform_schema(schema.model_json_schema())}

    def _authored_params(self, request: ModelRequest) -> dict[str, Any]:
        """Return the model's authored request parameters with the request's overrides applied."""
        settings, overrides = self.settings, request.overrides
        params: dict[str, Any] = {}
        if settings.max_tokens:
            params["max_tokens"] = settings.max_tokens
        if settings.thinking and not overrides.omit_thinking_setting:
            # A null field is unset, so an authored null ``block_binding`` is no binding on every route.
            params["thinking"] = {key: value for key, value in settings.thinking.items() if value is not None}
        if settings.output_config:
            params["output_config"] = dict(settings.output_config)
        if settings.stop_sequences:
            params["stop_sequences"] = list(settings.stop_sequences)
        if self.keeps_legacy_api_version:
            temperature = settings.temperature if overrides.temperature is None else overrides.temperature
            sampling = {"temperature": temperature, "top_p": settings.top_p, "top_k": settings.top_k}
            params.update({name: value for name, value in sampling.items() if value is not None})
        if settings.context_management is not None:
            params["context_management"] = dict(settings.context_management)
        replay = request.native_compaction
        if (
            replay is not None
            and replay.threshold is not None
            and not self.capabilities.native_compaction_client_triggered
        ):
            params["context_management"] = compaction_context_management(replay.threshold)
        # The raw request overrides merge last, as the SDK merges a raw body.
        params.update(_raw_request_params(settings, omit_thinking_setting=overrides.omit_thinking_setting))
        return params

    def _with_thinking_binding(self, params: dict[str, Any], request: ModelRequest) -> dict[str, Any]:
        """Return the params with stale replayed thinking set to be dropped (``_THINKING_BINDING_BETA``).

        The default ``drop_block`` binding goes only on the routes that take the beta, and rides on adaptive
        thinking, which these models run when the request sends no thinking setting; the API rejects it beside any
        other thinking type. An authored ``block_binding`` is kept, a null one counts as none, and a request that
        omits the thinking setting gets none.
        """
        if (
            self.route not in _THINKING_BINDING_ROUTES
            or request.overrides.omit_thinking_setting
            or not checks_thinking_prefix(self.identity.id, self.route)
        ):
            return params
        owner = _thinking_owner(params)
        thinking: dict[str, object] = dict(owner.get("thinking") or {"type": "adaptive"})
        if thinking.get("type") == "adaptive" and thinking.get("block_binding") is None:
            thinking["block_binding"] = {"prefix_mismatch_behavior": "drop_block"}
            owner["thinking"] = thinking
        return params

    def has_strict_thinking_prefix(self, request: ModelRequest) -> bool:
        """Return whether rewriting earlier in-turn messages would invalidate active signed thinking blocks."""
        sent_model_id = self.settings.sent_model_id(self.identity.id)
        if not checks_thinking_prefix(sent_model_id, self.route):
            return False
        params = self._with_thinking_binding(self._authored_params(request), request)
        thinking = _thinking_owner(params).get("thinking")
        return not (
            isinstance(thinking, dict)
            and (
                thinking.get("type") == "disabled"
                or thinking.get("block_binding") == {"prefix_mismatch_behavior": "drop_block"}
            )
        )

    def _replays_earlier_thinking(self, params: dict[str, Any]) -> bool:
        """Return whether earlier turns' thinking replays: always, unless the API checks it and nothing binds it.

        Where no ``block_binding`` is sent (Bedrock, ``between_tools``, disabled thinking), a stale earlier block
        fails the request, so earlier turns replay without thinking, which is always valid. An authored binding,
        ``"error"`` included, is the operator's choice and keeps every block.
        """
        return not checks_thinking_prefix(self.identity.id, self.route) or _sends_thinking_binding(params)

    def _request_params(
        self,
        request: ModelRequest,
        output_format: dict[str, Any] | None,
        *,
        strict_tools: bool,
    ) -> dict[str, Any]:
        """Return the request parameters beside ``messages``, ``system``, and ``tools``, with the betas they need.

        Only the direct API gets the structured-outputs beta header; Bedrock sends strict tools without it.
        """
        params = _sampling_in_extra_body(self._authored_params(request), keep=self.keeps_legacy_api_version)
        params = self._with_thinking_binding(params, request)
        extra_body = params.get("extra_body") or {}
        compaction_edit = uses_compaction_edit(extra_body.get("context_management", params.get("context_management")))
        extra_headers, betas = self.settings.authored_beta_options()
        params.pop("extra_headers", None)
        if extra_headers:
            params["extra_headers"] = extra_headers
        if output_format is not None or (strict_tools and self.route == "anthropic"):
            betas.append(_STRUCTURED_OUTPUTS_BETA)
        if request.compact_on_demand or (
            request.native_compaction is not None and self.capabilities.native_compaction_client_triggered
        ):
            betas.append(ON_DEMAND_COMPACTION_BETA)
        elif request.native_compaction is not None or compaction_edit:
            betas.append(COMPACTION_BETA)
        # The API rejects a binding without its beta, so an authored one gets it on every route.
        if _sends_thinking_binding(params):
            betas.append(_THINKING_BINDING_BETA)
        if betas:
            params["betas"] = list(dict.fromkeys(betas))
        if output_format is not None:
            params["output_config"] = {**(params.get("output_config") or {}), "format": output_format}
        return params

    def request_tokens(self, request: ModelRequest, *, start: int = 0) -> int:
        """Estimate what ``request`` gives the model, from the body ``stream`` sends for it."""
        if self.settings.has_body_overrides(("messages",)):
            # Raw messages replace the typed turns, but not the separately rendered system prompt.
            system = tuple(message for message in request.messages if message.role == "system")
            request = replace(request, messages=system)
        return route_request_tokens(self.token_counter, request, start, self._parts)

    def context_key(self, request: ModelRequest) -> str | None:
        """Fingerprint the wire context apart from its messages, or None when raw messages replace them."""
        if self.settings.has_body_overrides(("messages",)):
            return None
        body = self._request_body(replace(request, messages=(), compact_on_demand=False))
        effective = sdk_request_body(body.kwargs, _SDK_OPTION_KEYS)
        effective = {key: value for key, value in effective.items() if key not in _NON_CONTEXT_FIELDS}
        replay = request.native_compaction
        if (
            replay is not None
            and replay.threshold is not None
            and not self.capabilities.native_compaction_client_triggered
            and not self.settings.has_body_overrides(("context_management",))
        ):
            # The automatic limit can move without invalidating replay of the same native history route.
            if (authored := self.settings.effective_context_management()) is None:
                effective.pop("context_management", None)
            else:
                effective["context_management"] = authored
        return wire_context_key(
            cache_route_key=self.cache_route_key,
            body=effective,
            request=request,
            flags=(*body.flags, *sorted(set(body.kwargs.get("betas") or ()))),
        )

    def _parts(self, request: ModelRequest, start: int, parts: RequestParts) -> None:
        """Add what the body for ``request`` gives the model, its messages from ``start`` on.

        The body renders as sent. The answer at ``start`` and what follows it render without the messages before them,
        which merges no turn across them and moves the earlier-thinking boundary no earlier, and count only themselves
        and the deferred tools their own searches load first: everything else the body sends, such as the system prompt
        and tools, authored ones included, went with the request before the answer too.
        """
        body = self._request_body(replace(request, messages=request.messages[start:]) if start else request)
        loaded = claude_loaded_tool_names(body.messages)
        # A checkpoint inside the tail discards the whole prefix; otherwise only searches that survive there count.
        if start and loaded and not body.checkpoint_prefix:
            prefix = request.messages[:start]
            if replay := request.native_compaction:
                # Only tool-search results matter here, so the thinking mode does not affect the count.
                prefix, _ = native_replay_messages_for_route(prefix, route=replay.route, manual_thinking=False)
            loaded -= claude_loaded_tool_names(prefix)
        effective = sdk_request_body(body.kwargs, _SDK_OPTION_KEYS)
        claude_body_parts(
            effective,
            body.messages,
            parts,
            loaded=loaded,
            static=not start,
        )

    def _request_body(self, request: ModelRequest) -> _RequestBody:
        """Build the wire body of one request, without its client."""
        settings, overrides = self.settings, request.overrides
        if request.compact_on_demand and not self.capabilities.native_compaction_on_demand:
            msg = "This Claude route does not support on-demand compaction."
            raise ValueError(msg)
        replay = request.native_compaction
        route = replay.route if replay is not None else None
        manual_thinking = (settings.effective_thinking() or {}).get("type") == "enabled"
        projected, replays_checkpoint = native_replay_messages_for_route(
            request.messages,
            route=route,
            manual_thinking=manual_thinking,
        )
        output_format = self._output_format(request.output_schema)
        output_tool = structured_output_tools(self.capabilities.structured_output, request.output_schema)
        # Vertex rejects the tool-level strict field.
        strict_allowed = self.route != "vertexai_claude"
        tools = format_claude_tools((*request.tools, *output_tool), strict_allowed=strict_allowed)
        strict_tools = strict_allowed and any(tool.strict for tool in request.tools)
        params = self._request_params(request, output_format, strict_tools=strict_tools)
        authors_thinking = settings.authors_thinking() and not overrides.omit_thinking_setting
        trailing_user = not request.compact_on_demand and (not supports_prefill(self.identity.id) or authors_thinking)
        earlier_thinking = self._replays_earlier_thinking(params)
        conversation = format_claude_messages(
            projected,
            append_trailing_user_message=trailing_user,
            earlier_thinking=earlier_thinking,
            provider=self.identity.provider,
        )
        body: dict[str, Any] = {"model": self.identity.id, "messages": conversation.messages, **params}
        if tools:
            body["tools"] = tools
        body = prepare_request_body(
            body,
            system=conversation.system,
            route=self.route,
            endpoint=self.identity.endpoint,
            deferred_tool_names=request.deferred_tools.names,
            tool_choice=request.tool_choice,
            extended_cache_time=settings.effective_cache_ttl() == "1h",
            cache_system_prompt=settings.cache_system_prompt and overrides.prompt_cache,
            automatic_breakpoint=settings.effective_cache_control() is not None,
        )
        if output_tool:
            body = {**body, "tool_choice": {"type": "tool", "name": STRUCTURED_OUTPUT_TOOL}}
        if request.compact_on_demand:
            body = _with_on_demand_compaction(body, warm_cache_only=overrides.warm_cache_only)
        return _RequestBody(
            kwargs=body,
            messages=projected,
            # A strict tool uses the SDK's beta method, whose params take ``strict``; on the wire, Bedrock sends no beta
            # marker for it.
            beta=bool(body.get("betas")) or "context_management" in body or strict_tools,
            checkpoint_prefix=replays_checkpoint,
            flags=(route, manual_thinking, trailing_user, earlier_thinking),
        )

    def _prepare(self, request: ModelRequest) -> tuple[_AsyncClaudeClient, _RequestBody]:
        """Build the wire body and the SDK client of one request."""
        body = self._request_body(request)
        return self._client(), body

    def _client(self) -> _AsyncClaudeClient:
        """Build this request's SDK client over the shared HTTP client.

        The route's own credentials and endpoint come first and ``client_params`` may override any of them;
        ``default_headers``, the shared HTTP client, and no SDK retries then win over ``client_params``, since the
        request pipeline alone retries a failed request.
        """
        settings = self.settings
        kwargs = _route_client_kwargs(self.route, settings)
        if settings.timeout is not None:
            kwargs["timeout"] = settings.timeout
        kwargs.update(settings.client_params or {})
        # The winning map replaces the one in ``client_params``, an explicit empty one included.
        default_headers = dict(settings.authored_default_headers() or {})
        if self.keeps_legacy_api_version:
            default_headers = {"anthropic-version": _BEDROCK_LEGACY_API_VERSION, **default_headers}
        kwargs["default_headers"] = default_headers
        kwargs["http_client"] = self.http_client
        kwargs["max_retries"] = 0
        if self.route == "anthropic":
            return _with_key_header(kwargs)
        if self.route == "vertexai_claude":
            client = self._vertex_client(kwargs)
        else:
            from anthropic.lib.bedrock import AsyncAnthropicBedrockMantle  # noqa: PLC0415 - optional aws_bedrock extra

            client = AsyncAnthropicBedrockMantle(**kwargs)
        # SDK 2.7 adds ANTHROPIC_CUSTOM_HEADERS, meant for the direct API, to the platform clients, with no opt-out.
        client._custom_headers = dict(default_headers)
        return client

    def _vertex_client(self, kwargs: dict[str, Any]) -> AsyncAnthropicVertex:
        """Build a Vertex client; without configured credentials it shares the adapter's ambient ones.

        Handing the SDK the credentials keeps it from running Application Default Credentials discovery and
        minting a token for every client; the project they name fills in when nothing else set one, as the
        SDK's own lookup would.
        """
        if "credentials" in kwargs or "access_token" in kwargs:
            return AsyncAnthropicVertex(**kwargs)
        credentials, project_id = self.google_credentials.load()
        client = AsyncAnthropicVertex(credentials=credentials, **kwargs)
        if client.project_id is None:
            client.project_id = project_id
        return client


# The raw API events that report the request's usage so far.
_USAGE_EVENT_TYPES = frozenset({"message_start", "message_delta"})
# Raw API events the SDK forwards; its convenience events (text, thinking, input_json, ...) repeat them.
_PROVIDER_EVENT_TYPES = frozenset({"content_block_start", "content_block_delta", "content_block_stop"})
# The HTTP status the SDK reports for an ``error`` event that arrives after the stream started.
_COMMITTED_STREAM_STATUS = 200
# How the SDK's ``TypeError`` begins when a direct-API client has no credential at all: no key or token in the config,
# the dashboard, or the variables the SDK reads, and no other credential source it discovers.
_NO_CREDENTIALS_ERROR = '"Could not resolve authentication method.'
# The blocks the model writes itself; every other block is a server tool's call or result.
_MODEL_BLOCK_TYPES = frozenset({"text", "thinking", "redacted_thinking", "tool_use"})


def _progress(event: Any) -> StreamProgress:  # noqa: ANN401 - SDK stream event
    """Return the progress event of a raw stream event, which commits the attempt when a server tool's block opens.

    A server tool is named by its ``server_tool_use`` block, and any other server block, such as a tool search
    result or a compaction, by its type.
    """
    if event.type != "content_block_start":
        return StreamProgress(produced_work=event.type == "content_block_delta")
    block = event.content_block
    if block.type in _MODEL_BLOCK_TYPES:
        return StreamProgress(produced_work=block.type in {"tool_use", "redacted_thinking"})
    return hosted_tool_started(block.name if block.type == SERVER_TOOL_USE_BLOCK_TYPE else block.type)


def _provider_error(error: Exception, *, provider: str) -> ProviderError:
    """Return the shared error for an SDK, transport, or Google token failure; any other exception propagates.

    The Vertex client mints its Google access token inside the request. An ``error`` event inside the stream arrives
    with the stream's committed 200 status, so it is classified without a status. The body's error type and
    ``details.error_code`` name the failure for the classifier, and the error keeps the SDK's text, which repeats the
    whole body. The SDK finds a client's credentials only when it sends, so a client without any fails then, as the
    missing key it is.
    """
    if isinstance(error, TypeError) and str(error).startswith(_NO_CREDENTIALS_ERROR):
        return missing_api_key_error(PROVIDER_ENV_KEYS["anthropic"], provider=provider)
    if (failure := provider_failure(error, provider=provider)) is not None:
        return failure
    if isinstance(error, anthropic.APIStatusError):
        body = _ErrorBody.of(error.body)
        return classify_provider_error(
            error.message,
            provider=provider,
            status_code=None if error.status_code == _COMMITTED_STREAM_STATUS else error.status_code,
            code=body.code,
            error_type=body.type,
            retry_after_seconds=retry_after_seconds(error.response.headers),
        )
    if isinstance(error, anthropic.APIError):
        return ProviderError(str(error), provider=provider)
    raise error


@dataclass(frozen=True, slots=True)
class _ErrorBody:
    """The names and message of an error response's or a stream ``error`` event's ``error`` object.

    The body is ``{"type": "error", "error": {...}}``, and ``code`` is the ``details.error_code`` that tells apart
    failures sharing a type.
    """

    type: str | None
    code: str | None
    message: str | None

    @classmethod
    def of(cls, body: object) -> _ErrorBody:
        error = as_dict((as_dict(body) or {}).get("error")) or {}
        details = as_dict(error.get("details")) or {}
        error_type, code, message = error.get("type"), details.get("error_code"), error.get("message")
        return cls(
            type=error_type if isinstance(error_type, str) else None,
            code=code if isinstance(code, str) else None,
            message=message if isinstance(message, str) else None,
        )


# The media kind of each content block a rejection's body path names: Claude names a document by its source's type.
_BLOCK_KINDS: dict[str, MediaKind] = {"image": "image", "document": "file", "pdf": "file"}
# A reported rejection of an image Claude could not read, which names no path.
_UNPROCESSED_IMAGE = "could not process image"


def _rejected_media(error: Exception, messages: Sequence[Message]) -> frozenset[str]:
    """Return the ids of the attachments in ``messages`` of the kind a rejection names, or none when it names none.

    Claude starts the message with the body path of the block it rejects, as reported in
    ``messages.2.content.0.image.source.base64: image exceeds 5 MB maximum`` and
    ``messages.8.content.0.pdf.source.base64.data: The PDF specified was not valid.``; the block's name is its kind.
    The path indexes the request body rather than the conversation, so only the block's kind is read.
    """
    if not isinstance(error, anthropic.APIStatusError):
        return frozenset()
    text = _ErrorBody.of(error.body).message or ""
    path, separator, _detail = text.partition(": ")
    steps = path_tokens(path) if separator else []
    blocks = [
        name
        for step, index, name in zip(steps, steps[1:], steps[2:], strict=False)
        if step == "content" and isinstance(index, int) and isinstance(name, str)
    ]
    kind = _BLOCK_KINDS.get(blocks[-1]) if blocks else None
    if kind is None and _UNPROCESSED_IMAGE in text.casefold():
        kind = "image"
    return frozenset() if kind is None else media_ids(messages, kind)


def _output_event(event: object) -> TextDelta | ReasoningDelta | ToolCallReady | None:
    """Return the output a stream event carries: a text or thinking delta, or a tool call whose block closed.

    The SDK builds a delta or block of a type it does not know as the first model of its union, keeping the
    unknown ``type``, so the type decides.
    """
    if isinstance(event, (RawContentBlockDeltaEvent, BetaRawContentBlockDeltaEvent)):
        delta = event.delta
        if delta.type == "text_delta" and isinstance(delta, (AnthropicTextDelta, BetaTextDelta)):
            return TextDelta(delta.text)
        if delta.type == "thinking_delta" and isinstance(delta, (AnthropicThinkingDelta, BetaThinkingDelta)):
            return ReasoningDelta(delta.thinking)
    elif isinstance(event, (ParsedContentBlockStopEvent, ParsedBetaContentBlockStopEvent)):
        block = event.content_block
        if block.type == "tool_use" and isinstance(block, (ToolUseBlock, BetaToolUseBlock)):
            return ToolCallReady(tool_call_from_block(block))
    return None


def _thinking_owner(params: dict[str, Any]) -> dict[str, Any]:
    """Return the dict whose ``thinking`` the request sends: the SDK sends ``extra_body`` over the body's own fields."""
    extra_body = params.get("extra_body") or {}
    return extra_body if "thinking" in extra_body else params


def _sends_thinking_binding(params: dict[str, Any]) -> bool:
    """Return whether the thinking the request sends carries a ``block_binding``, which needs the binding beta."""
    thinking = _thinking_owner(params).get("thinking")
    return isinstance(thinking, dict) and thinking.get("block_binding") is not None


def _with_key_header(kwargs: dict[str, Any]) -> AsyncAnthropic:
    """Build a direct client that sends its key in ``X-Api-Key`` (``send_key_as_x_api_key``), else as SDK 1 would.

    The SDK takes one credential. A resolved key alone becomes an empty one, which keeps the SDK off the process env; an
    ``auth_token`` beside a ``credentials``, ``config``, or ``profile`` provider goes on the client after it, so the
    token wins at the request, as in SDK 1. Without either, the SDK discovers a credential itself.
    """
    key = kwargs.pop("api_key", None)
    token = kwargs.get("auth_token")
    if provider := any(kwargs.get(name) is not None for name in ("credentials", "config", "profile")):
        kwargs.pop("auth_token", None)
    elif key is not None and token is None:
        kwargs["api_key"] = ""
    client = AsyncAnthropic(**kwargs)
    if provider and token is not None:
        _warn_token_shadows_provider()
        client.auth_token = token
    elif key is None and token is None and client.api_key and client.auth_token is None:
        # SDK 2 keeps only ANTHROPIC_API_KEY when both env credentials are set; SDK 1 sent the token beside it.
        client.auth_token = os.environ.get("ANTHROPIC_AUTH_TOKEN") or None
    return send_key_as_x_api_key(client, client.api_key if key is None else key)


@functools.cache
def _warn_token_shadows_provider() -> None:
    """Warn once, as SDK 1 did, that an ``auth_token`` disables the client's credentials provider."""
    logger.warning("claude_auth_token_shadows_credentials_provider")


def send_key_as_x_api_key[ClientT: anthropic.Anthropic | AsyncAnthropic](client: ClientT, key: str | None) -> ClientT:
    """Make a direct client send ``key`` in ``X-Api-Key``, as SDK 1 did, where SDK 2 sends its ``api_key`` as a bearer.

    An ``X-Api-Key`` from the config, ``ANTHROPIC_CUSTOM_HEADERS``, or the request then replaces the key, and an
    ``auth_token`` still goes out as ``Authorization`` beside it. Never copy the result with ``with_options()``: the
    copy would keep the key header and rediscover the SDK's own credential.
    """
    client.api_key = None
    if key:
        client._custom_headers = {"X-Api-Key": key, **client._custom_headers}
    return client


def predates_bedrock_api_2026(model_id: str) -> bool:
    """Return whether a Claude model id names a model older than 4.7, which Bedrock serves on API version 2023-06-01.

    The version is the first one or two short numbers after ``claude-``, as in ``anthropic.claude-haiku-4-5`` or
    ``claude-3-5-sonnet-20240620``; a date, an ARN, or an id without a version counts as current.
    """
    _, found, name = model_id.casefold().partition("claude-")
    numbers = [int(number) for number in _CLAUDE_VERSION_NUMBERS.findall(name.split(":")[0])[:2]] if found else []
    return bool(numbers) and (numbers[0], numbers[1] if len(numbers) > 1 else 0) < _FIRST_API_2026_BEDROCK_VERSION


def _with_injected_betas(kwargs: dict[str, Any]) -> dict[str, Any]:
    """Append injected beta flags; a raw header would replace the betas required by the request."""
    if "extra_headers" not in kwargs:
        return kwargs
    headers, betas = split_comma_header(kwargs["extra_headers"], "anthropic-beta")
    result = {**kwargs, "extra_headers": headers}
    if betas:
        result["betas"] = list(dict.fromkeys([*(kwargs.get("betas") or ()), *betas]))
    return result


def _keeps_legacy_api_version(route: ClaudeRouteKind, model_id: str, settings: ClaudeSettings) -> bool:
    """Return whether the request goes to a Claude older than 4.7 on Bedrock, which sends API version 2023-06-01."""
    return route == "bedrock_claude" and predates_bedrock_api_2026(settings.sent_model_id(model_id))


def _sampling_in_extra_body(params: dict[str, Any], *, keep: bool) -> dict[str, Any]:
    """Move sampling controls into ``extra_body``, which the SDK's methods have no argument for, or drop them all.

    Only a model on API version 2023-06-01 keeps them (``keep``); 2026-10-21 rejects them (``_SAMPLING_CONTROL_NAMES``).
    """
    moved = {name: params.pop(name) for name in _SAMPLING_CONTROL_NAMES if name in params}
    extra_body: dict[str, Any] = {**moved, **(params.get("extra_body") or {})}
    if not keep:
        extra_body = {key: value for key, value in extra_body.items() if key not in _SAMPLING_CONTROL_NAMES}
    if extra_body:
        params["extra_body"] = extra_body
    else:
        params.pop("extra_body", None)
    return params


def _raw_request_params(settings: ClaudeSettings, *, omit_thinking_setting: bool) -> dict[str, Any]:
    """Return a copy of the authored raw request overrides, without thinking when the request omits the setting."""
    request_params = {
        key: dict(value) if isinstance(value, dict) else value for key, value in (settings.request_params or {}).items()
    }
    if omit_thinking_setting:
        request_params.pop("thinking", None)
        if isinstance(request_params.get("extra_body"), dict):
            request_params["extra_body"].pop("thinking", None)
    return request_params


def _bedrock_region(settings: ClaudeSettings) -> str | None:
    """Return the region the Bedrock client gets before any client-parameter override."""
    return settings.aws_region if settings.session is None else settings.aws_region or settings.session.region_name


def _bedrock_credentials(settings: ClaudeSettings) -> dict[str, Any]:
    """Return this request's AWS credentials; a boto3 session resolves rotating credentials every time."""
    if settings.session is None:
        return {
            "aws_access_key": settings.aws_access_key,
            "aws_secret_key": settings.aws_secret_key,
            "aws_session_token": settings.aws_session_token,
            "aws_region": settings.aws_region,
        }
    resolved = settings.session.get_credentials()
    if resolved is None:
        msg = (
            "boto3 session has no credentials. Check your AWS configuration "
            "(environment variables, config files, IAM role, etc.)."
        )
        raise ValueError(msg)
    credentials = resolved.get_frozen_credentials()
    return {
        "aws_access_key": credentials.access_key,
        "aws_secret_key": credentials.secret_key,
        "aws_session_token": credentials.token,
        "aws_region": _bedrock_region(settings),
    }


def _structured_output(route: ClaudeRouteKind, model_id: str, settings: ClaudeSettings) -> StructuredOutput:
    """Return how the route answers an output schema.

    The direct API answers natively where the model offers it; otherwise a forced tool call answers where the model
    accepts one, and JSON mode where it does not.
    """
    if route == "anthropic" and supports_structured_outputs(model_id):
        return "native"
    manual_thinking = (settings.effective_thinking() or {}).get("type") == "enabled"
    return "forced_tool" if supports_forced_tool_use(model_id, manual_thinking=manual_thinking) else "json_mode"


def _with_on_demand_compaction(body: dict[str, Any], *, warm_cache_only: bool) -> dict[str, Any]:
    """Drop reply-shaping parameters, including raw overrides, without rebuilding the cache ladder."""
    extra = dict(body.pop("extra_body", None) or {})
    effective = {**body, **extra}
    output = effective.get("output_config") or {}
    forced_tool = (effective.get("tool_choice") or {}).get("type") in {"any", "tool"}
    if warm_cache_only and (output.get("format") is not None or forced_tool):
        reason = "reply_shaping_changes_cache"
        raise WarmCacheUnavailableError(reason)
    for params in (body, extra):
        params.pop("stop_sequences", None)
        params.pop("stream", None)
        params.pop("output_config", None)
        if forced_tool:
            params.pop("tool_choice", None)
    if shaping := {key: value for key, value in output.items() if key != "format"}:
        body["output_config"] = shaping
    extra.pop("compaction", None)
    if extra:
        body["extra_body"] = extra
    return {**body, "compaction": on_demand_compaction()}


def _claude_capabilities(
    route: ClaudeRouteKind,
    model_config: ModelConfig,
    settings: ClaudeSettings,
    endpoint: str | None,
) -> Capabilities:
    """Return what one Claude route offers for this model."""
    model_id = model_config.id
    protocol = managed_native_compaction_protocol(
        route=route,
        model_id=settings.sent_model_id(model_id),
        settings=settings,
        endpoint=endpoint,
    )
    on_demand = protocol == ON_DEMAND_COMPACTION_BETA
    return Capabilities(
        structured_output=_structured_output(route, model_id, settings),
        omitted_media=frozenset({"audio", "video"}),
        native_tool_search=native_tool_search_supported(route, model_id),
        native_compaction=protocol is not None,
        native_compaction_on_demand=on_demand,
        native_compaction_client_triggered=on_demand,
        # Only a model that keeps API version 2023-06-01 sends sampling controls (``_SAMPLING_CONTROL_NAMES``).
        provider_default_sampling=not _keeps_legacy_api_version(route, model_id, settings),
        prompt_cache=configured_prompt_cache_policy(model_config),
    )


def _anthropic_kwargs(authored: dict[str, Any], api_key: str | None, runtime_paths: RuntimePaths) -> dict[str, Any]:
    """Fill the direct route's key and, unless ``base_url`` or ``client_params`` sets one, its endpoint from the runtime env."""
    kwargs: dict[str, Any] = {**authored, "api_key": api_key} if api_key else dict(authored)
    client_params = kwargs.get("client_params") or {}
    if "base_url" in kwargs or "base_url" in client_params:
        return kwargs
    name = ENDPOINT_VARIABLES["anthropic"]
    base_url = get_secret_from_env(name, runtime_paths=runtime_paths)
    # Given no endpoint, the SDK reads the variable itself and would take an exported blank as one.
    if base_url is None and name in runtime_paths.process_env:
        base_url = ANTHROPIC_BASE_URL_DEFAULT
    if base_url is not None:
        kwargs["client_params"] = {**client_params, "base_url": base_url}
    return kwargs


def _vertex_kwargs(authored: dict[str, Any], runtime_paths: RuntimePaths) -> dict[str, Any]:
    """Fill Vertex project, region, endpoint, and Google credentials from the runtime env; a key is ignored."""
    kwargs = {key: value for key, value in authored.items() if key != "api_key"}
    client_params = kwargs.get("client_params") or {}
    for config_key, env_key in (
        ("project_id", VERTEXAI_CLAUDE_ENV_BY_KEY["project_id"]),
        ("region", VERTEXAI_CLAUDE_ENV_BY_KEY["region"]),
        ("base_url", ENDPOINT_VARIABLES["vertexai_claude"]),
    ):
        if config_key in kwargs:
            continue
        if value := get_secret_from_env(env_key, runtime_paths=runtime_paths):
            kwargs[config_key] = value
        # Given no value, the SDK reads the variable itself: an exported blank project counts as unset there, but a
        # blank region or endpoint would build every request URL.
        elif config_key != "project_id" and config_key not in client_params and env_key in runtime_paths.process_env:
            fix = "set a region" if config_key == "region" else "unset it for the region's endpoint, or set one"
            msg = f"{env_key} is exported blank, which the Vertex AI SDK would use as is; {fix}."
            raise ValueError(msg)
    return with_runtime_application_credentials(kwargs, runtime_paths)


def _bedrock_static_credentials(kwargs: dict[str, Any], runtime_paths: RuntimePaths) -> None:
    for config_key, env_key in (
        ("aws_access_key", AWS_ENV_BY_KEY["access_key"]),
        ("aws_secret_key", AWS_ENV_BY_KEY["secret_key"]),
        ("aws_session_token", AWS_ENV_BY_KEY["session_token"]),
    ):
        if config_key not in kwargs and (value := get_secret_from_env(env_key, runtime_paths=runtime_paths)):
            kwargs[config_key] = value


def _bedrock_session(kwargs: dict[str, Any], aws_profile: str | None) -> None:
    """Attach a boto3 session for profile or ambient IAM-role credential resolution."""
    with optional_dependency_environment():
        import boto3.session  # noqa: PLC0415 - optional aws_bedrock extra

    session_kwargs: dict[str, str] = {}
    if aws_profile:
        session_kwargs["profile_name"] = aws_profile
    if aws_region := kwargs.get("aws_region"):
        session_kwargs["region_name"] = str(aws_region)
    kwargs["session"] = boto3.session.Session(**session_kwargs)


def _bedrock_kwargs(authored: dict[str, Any], runtime_paths: RuntimePaths) -> dict[str, Any]:
    """Resolve Bedrock credentials: an explicit session, static keys, a profile, or the ambient AWS chain."""
    ensure_optional_deps(
        ["boto3"],
        "aws_bedrock",
        runtime_paths,
        missing_message="Missing AWS Bedrock dependencies. Install with: pip install 'mindroom[aws_bedrock]'",
    )
    kwargs = {key: value for key, value in authored.items() if key not in {"api_key", "aws_profile"}}
    explicit_profile = authored.get("aws_profile")
    if "session" in kwargs:
        return kwargs
    if "aws_region" not in kwargs and (
        found := runtime_paths.first_env_value((AWS_ENV_BY_KEY["region"], AWS_ENV_BY_KEY["default_region"]))
    ):
        kwargs["aws_region"] = found[0]
    if "aws_access_key" in kwargs or "aws_secret_key" in kwargs:
        _bedrock_static_credentials(kwargs, runtime_paths)
        if explicit_profile:
            logger.debug("bedrock_claude_profile_ignored_with_static_credentials")
        return kwargs
    if explicit_profile:
        _bedrock_session(kwargs, str(explicit_profile))
        return kwargs
    _bedrock_static_credentials(kwargs, runtime_paths)
    if kwargs.get("aws_access_key") or kwargs.get("aws_secret_key"):
        return kwargs
    _bedrock_session(kwargs, get_secret_from_env(AWS_ENV_BY_KEY["profile"], runtime_paths=runtime_paths))
    return kwargs


def build_provider(model_config: ModelConfig, runtime_paths: RuntimePaths) -> ClaudeProvider:
    """Build the adapter for one ``anthropic``, ``vertexai_claude``, or ``bedrock_claude`` model config.

    The direct route takes the model's own key, else the shared Anthropic key, unless the model authenticates
    with ``auth_token``; Vertex and Bedrock resolve their project, region, and credentials from the runtime
    env. A key the dashboard saved for the model arrives as ``model_config.api_key``.
    """
    route = cast("ClaudeRouteKind", provider_route(model_config.provider))
    authored = dict(model_config.extra_kwargs or {})
    if route == "anthropic":
        authored = _anthropic_kwargs(authored, model_api_key(model_config, runtime_paths), runtime_paths)
    elif route == "vertexai_claude":
        authored = _vertex_kwargs(authored, runtime_paths)
    else:
        authored = _bedrock_kwargs(authored, runtime_paths)
    settings = parse_claude_settings(route, model_config.id, authored)
    endpoint = _route_endpoint(route, settings)
    identity = model_identity(model_config, endpoint=endpoint)
    capabilities = _claude_capabilities(route, model_config, settings, endpoint)
    if capabilities.provider_default_sampling:
        _warn_dropped_sampling(route, model_config.id, settings)
    provider = ClaudeProvider(identity=identity, capabilities=capabilities, route=route, settings=settings)
    if not checks_thinking_prefix(settings.sent_model_id(model_config.id), route):
        return provider
    return replace(
        provider,
        capabilities=replace(provider.capabilities, strict_thinking_prefix=provider.has_strict_thinking_prefix),
    )


def _warn_dropped_sampling(route: ClaudeRouteKind, model_id: str, settings: ClaudeSettings) -> None:
    """Warn once per model whose config sets sampling controls that API version 2026-10-21 makes MindRoom drop."""
    authored = {"temperature": settings.temperature, "top_p": settings.top_p, "top_k": settings.top_k}
    names = sorted(name for name, value in authored.items() if settings.effective_body_field(name, value) is not None)
    if names and (route, model_id) not in _SAMPLING_WARNED:
        _SAMPLING_WARNED.add((route, model_id))
        logger.warning("claude_sampling_controls_dropped", model=model_id, route=route, names=names)


__all__ = [
    "ClaudeProvider",
    "build_provider",
    "predates_bedrock_api_2026",
    "send_key_as_x_api_key",
    "vertex_project_and_region",
]
