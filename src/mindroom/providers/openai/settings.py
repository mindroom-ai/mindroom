"""Typed ``extra_kwargs`` for the OpenAI wire family, under the field names Agno's model classes used.

Each route accepts the keys its API and SDK client take. Keys a route does not accept fail with the list of valid
keys, and a retired key with what to do instead (``config/legacy_fields.py``).
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

from mindroom.model_defaults import OPENAI_BASE_URL_DEFAULT, OPENROUTER_BASE_URL_DEFAULT
from mindroom.providers.extra_kwargs import SECRET
from mindroom.providers.names import provider_route
from mindroom.providers.wire_options import (
    merge_headers,
    non_secret_routing_headers,
    non_secret_routing_query,
    parse_custom_headers_env,
)

if TYPE_CHECKING:
    from collections.abc import Collection, Sequence

    from mindroom.config.models import ModelConfig

__all__ = [
    "CEREBRAS_FIELDS",
    "CHAT_FIELDS",
    "CODEX_FIELDS",
    "CODEX_REJECTED_FIELDS",
    "GROQ_FIELDS",
    "OPENROUTER_DYNAMIC_ROUTING_KEYS",
    "RESPONSES_FIELDS",
    "ChatSettings",
    "CodexAuthScope",
    "ResponsesSettings",
    "paid_usage_requested",
    "validate_paid_destination",
    "validate_paid_model_overrides",
]

type CodexAuthScope = Literal["shared", "user"]

OPENROUTER_DYNAMIC_ROUTING_KEYS = frozenset({"models", "route", "preset"})

_CLIENT_FIELDS = frozenset(
    {
        "api_key",
        "organization",
        "base_url",
        "timeout",
        "default_headers",
        "default_query",
        "client_params",
    },
)


_PAID_ENDPOINTS = {"openai": OPENAI_BASE_URL_DEFAULT, "openrouter": OPENROUTER_BASE_URL_DEFAULT}


def validate_paid_model_overrides(model: ModelConfig, field: str) -> None:
    """Keep authored request options from changing the selected wire model or routing it dynamically."""
    extra = model.extra_kwargs or {}
    params = extra.get("request_params")
    if params is not None and not isinstance(params, Mapping):
        msg = f"{field} requires extra_kwargs.request_params to be a mapping"
        raise ValueError(msg)
    bodies = (extra.get("extra_body"), params.get("extra_body") if params is not None else None)
    if any(body is not None and not isinstance(body, Mapping) for body in bodies):
        msg = f"{field} requires extra_body to be a mapping"
        raise ValueError(msg)
    forbidden = {"model"}
    if provider_route(model.provider) == "openrouter":
        forbidden |= OPENROUTER_DYNAMIC_ROUTING_KEYS | {"fallbacks", "provider"}
    if any(layer is not None and forbidden.intersection(layer) for layer in (extra, params, *bodies)):
        msg = f"{field} cannot override the configured model or use dynamic routing"
        raise ValueError(msg)


def validate_paid_destination(
    model: ModelConfig,
    field: str,
    *,
    codex_model_id: str | None = None,
    endpoint: str | None = None,
) -> None:
    """Require a matching wire model on an official paid endpoint, including the resolved endpoint when built."""
    route = provider_route(model.provider)
    official = _PAID_ENDPOINTS.get(route)
    extra = model.extra_kwargs or {}
    client_params = extra.get("client_params")
    if client_params is not None and not isinstance(client_params, dict):
        msg = f"{field} requires extra_kwargs.client_params to be a mapping"
        raise ValueError(msg)
    if (
        official is None
        or model.host is not None
        or any((client_params or {}).get(key) is not None for key in ("provider", "data_residency"))
        or any(
            value is not None and (not isinstance(value, str) or value.rstrip("/") != official)
            for value in (extra.get("base_url"), (client_params or {}).get("base_url"), endpoint)
        )
    ):
        msg = f"{field} must use the official OpenAI or OpenRouter endpoint"
        raise ValueError(msg)
    prefix = "openai/" if route == "openrouter" else ""
    if (codex_model_id is not None and model.id != f"{prefix}{codex_model_id}") or (
        route == "openrouter" and "@preset/" in model.id.casefold()
    ):
        msg = f"{field} requires the same model as Codex for the {route} route"
        raise ValueError(msg)
    validate_paid_model_overrides(model, field)


def paid_usage_requested(body: Mapping[str, Any], *, chat: bool) -> bool:
    """Check the final SDK body, after all overrides, for streaming and (on Chat) the usage chunk."""
    options = body.get("stream_options")
    return body.get("stream") is True and (
        not chat or (isinstance(options, Mapping) and options.get("include_usage") is True)
    )


@dataclass(frozen=True, slots=True, kw_only=True)
class _WireSettings:
    """Authored options shared by both OpenAI SDK request shapes."""

    extra_body: dict[str, Any] | None = None
    prompt_cache_options: dict[str, Any] | None = None
    prompt_cache_retention: str | None = None
    extra_headers: dict[str, Any] | None = field(default=None, metadata=SECRET)
    default_headers: dict[str, Any] | None = field(default=None, metadata=SECRET)
    organization: str | None = None
    request_params: dict[str, Any] | None = None
    client_params: dict[str, Any] | None = field(default=None, metadata=SECRET)
    extra_query: dict[str, Any] | None = field(default=None, metadata=SECRET)
    default_query: dict[str, Any] | None = field(default=None, metadata=SECRET)
    metadata: dict[str, Any] | None = None
    temperature: float | None = None
    top_p: float | None = None
    user: str | None = None
    service_tier: str | None = None

    def _shared_request_fields(self) -> dict[str, Any]:
        return {
            "temperature": self.temperature,
            "top_p": self.top_p,
            "user": self.user,
            "metadata": self.metadata,
            "service_tier": self.service_tier,
            "extra_headers": self.extra_headers,
            "extra_query": self.extra_query,
            "extra_body": self.extra_body,
            "prompt_cache_retention": self.prompt_cache_retention,
            "prompt_cache_options": self.prompt_cache_options,
        }

    def _body_request_params(self) -> Mapping[str, Any]:
        return self.request_params if isinstance(self.request_params, Mapping) else {}

    def effective_extra_body(self) -> Mapping[str, Any]:
        """Return the one extra body the SDK merges, even if the raw option clears the configured one."""
        body = self._body_request_params().get("extra_body", self.extra_body)
        return body if isinstance(body, Mapping) else {}

    def effective_body_field(self, name: str, authored: Any = None) -> Any:  # noqa: ANN401 - raw request body values
        """Return a body field after raw request parameters and the SDK's extra body override it."""
        return self.effective_extra_body().get(name, self._body_request_params().get(name, authored))

    def sent_model_id(
        self,
        configured: str,
        *,
        openrouter: bool = False,
        models: Sequence[str] | None = None,
    ) -> str | None:
        """Return the effective body model, or None when OpenRouter can choose another."""
        if openrouter and (models or self.has_body_overrides(OPENROUTER_DYNAMIC_ROUTING_KEYS)):
            return None
        sent = self.effective_body_field("model", configured)
        if not isinstance(sent, str) or (openrouter and "@preset/" in sent.lower()):
            return None
        return sent

    def effective_prompt_cache_options(self) -> Mapping[str, Any] | None:
        """Resolve SDK cache defaults without counting diagnostic comparisons as routing."""
        raw = self.effective_body_field("prompt_cache_options", self.prompt_cache_options)
        if isinstance(raw, Mapping):
            options = {key: value for key, value in raw.items() if key != "comparison_response_id"}
            options["mode"] = options.get("mode") or "implicit"
            return options if options["mode"] == "explicit" else options | {"ttl": options.get("ttl") or "30m"}
        return None

    def has_body_overrides(self, names: Collection[str]) -> bool:
        """Return whether any of these body fields is overridden, including a null override."""
        body, params = self.effective_extra_body(), self._body_request_params()
        return any(name in body or name in params for name in names)

    def merged_client_default_headers(self) -> dict[str, Any]:
        """Merge both authored layers for managed Codex, whose auth headers are set separately."""
        return merge_headers(self.default_headers, (self.client_params or {}).get("default_headers"))

    def routing_headers(
        self,
        *,
        defaults: Mapping[str, Any] | None = None,
        session: Mapping[str, str] | None = None,
        merge_authored_defaults: bool = False,
    ) -> dict[str, str]:
        """Return routing headers before callback overlays, using the SDK client's defaults if already built."""
        if defaults is None:
            options = self.client_params or {}
            org, project = options.get("organization", self.organization), options.get("project")
            use_env = options.get("provider") is None
            defaults = merge_headers(
                {
                    "OpenAI-Organization": os.getenv("OPENAI_ORG_ID") if use_env and org is None else org,
                    "OpenAI-Project": os.getenv("OPENAI_PROJECT_ID") if use_env and project is None else project,
                },
                parse_custom_headers_env("OPENAI_CUSTOM_HEADERS") if use_env else None,
                self.merged_client_default_headers()
                if merge_authored_defaults
                else options.get("default_headers", self.default_headers),
            )
        extra = (self.request_params or {}).get("extra_headers", self.extra_headers)
        return non_secret_routing_headers(merge_headers(defaults, session, extra))

    def routing_parts(
        self,
        model_id: str,
        headers: Mapping[str, str],
        *,
        cache_key: str | None,
        models: Sequence[str] | None = None,
    ) -> tuple[object, ...]:
        """Return the cache partition's common wire facts for Chat and Responses."""
        field = self.effective_body_field
        default_query = (self.client_params or {}).get("default_query", self.default_query)
        extra_query = (self.request_params or {}).get("extra_query", self.extra_query)
        effective_cache_key = field("prompt_cache_key", cache_key or None)
        return (
            field("model", model_id),
            headers,
            non_secret_routing_query(default_query, extra_query),
            (effective_cache_key, None if effective_cache_key else field("user", self.user)),
            field("prompt_cache_retention", self.prompt_cache_retention),
            self.effective_prompt_cache_options(),
            field("provider"),
            models or field("models"),
            field("route"),
            field("preset"),
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class ChatSettings(_WireSettings):
    """Settings for every Chat Completions route; each route accepts its own subset of these keys."""

    store: bool | None = None
    reasoning_effort: str | None = None
    replay_reasoning_content: bool | None = None
    verbosity: str | None = None
    frequency_penalty: float | None = None
    logit_bias: Any = None
    logprobs: bool | None = None
    top_logprobs: int | None = None
    max_tokens: int | None = None
    max_completion_tokens: int | None = None
    presence_penalty: float | None = None
    seed: int | None = None
    stop: str | list[str] | None = None
    strict_output: bool = True
    # Client parameters.
    api_key: str | None = field(default=None, metadata=SECRET)
    base_url: str | None = None
    timeout: float | None = None
    # Cerebras.
    top_k: int | None = None
    repetition_penalty: float | None = None
    parallel_tool_calls: bool | None = None
    # Azure.
    api_version: str | None = None
    azure_endpoint: str | None = None
    azure_deployment: str | None = None
    azure_ad_token: str | None = field(default=None, metadata=SECRET)
    azure_ad_token_provider: Any = field(default=None, metadata=SECRET)
    # OpenRouter: model routing and the Claude prompt-cache ladder for Anthropic-routed ids.
    models: list[str] | None = None
    cache_system_prompt: bool = True
    extended_cache_time: bool = True
    # DeepSeek thinking mode.
    use_thinking: bool = True
    # Kimi Code login.
    kimi_home: str | None = None
    prompt_cache_key: str | None = None

    def request_fields(self) -> dict[str, Any]:
        """Return the request fields a Chat request sends from these settings, unset ones as None.

        Each route accepts only the settings its API takes, so the others stay unset.
        """
        return {
            **self._shared_request_fields(),
            "store": self.store,
            "reasoning_effort": self.reasoning_effort,
            "verbosity": self.verbosity,
            "frequency_penalty": self.frequency_penalty,
            "logit_bias": self.logit_bias,
            "logprobs": self.logprobs,
            "top_logprobs": self.top_logprobs,
            "max_tokens": self.max_tokens,
            "max_completion_tokens": self.max_completion_tokens,
            "presence_penalty": self.presence_penalty,
            "seed": self.seed,
            "stop": self.stop,
            "repetition_penalty": self.repetition_penalty,
            "top_k": self.top_k,
        }


@dataclass(frozen=True, slots=True, kw_only=True)
class ResponsesSettings(_WireSettings):
    """Settings for the Responses routes; Codex adds its CLI login and session keys."""

    include: list[str] | None = None
    max_output_tokens: int | None = None
    max_tool_calls: int | None = None
    parallel_tool_calls: bool | None = None
    reasoning: dict[str, Any] | None = None
    verbosity: str | None = None
    reasoning_effort: str | None = None
    reasoning_summary: str | None = None
    store: bool | None = None
    truncation: str | None = None
    strict_output: bool = True
    # Mark the stable system message, the first, with an explicit prompt-cache breakpoint where the route takes one.
    cache_system_prompt: bool = True
    # Client parameters.
    api_key: str | None = field(default=None, metadata=SECRET)
    base_url: str | None = None
    timeout: float | None = None
    # Codex CLI login.
    auth_scope: CodexAuthScope = "shared"
    codex_home: str | None = field(default=None, metadata=SECRET)
    connection: str | None = field(default=None, metadata=SECRET)
    require_included_usage: bool = False
    paid_overflow: list[str] | None = None
    prompt_cache_key: str | None = None
    session_id: str | None = None
    default_instructions: str | None = None

    def request_fields(self) -> dict[str, Any]:
        """Return the request fields the Responses wire sends as configured, unset ones as None.

        ``store``, ``reasoning``, and the text settings are combined into the request by the wire itself.
        """
        return {
            **self._shared_request_fields(),
            "include": self.include,
            "max_output_tokens": self.max_output_tokens,
            "max_tool_calls": self.max_tool_calls,
            "parallel_tool_calls": self.parallel_tool_calls,
            "truncation": self.truncation,
        }


# Each route accepts the request fields its API takes and the settings the wire or client reads otherwise.
CHAT_FIELDS = _CLIENT_FIELDS | {
    *ChatSettings().request_fields(),
    "strict_output",
    "request_params",
    "cache_system_prompt",
} - {
    "prompt_cache_retention",
    "prompt_cache_options",
    "repetition_penalty",
    "top_k",
}
GROQ_FIELDS = _CLIENT_FIELDS - {"organization"} | {
    "cache_system_prompt",
    "frequency_penalty",
    "logit_bias",
    "logprobs",
    "max_tokens",
    "presence_penalty",
    "seed",
    "stop",
    "temperature",
    "top_logprobs",
    "top_p",
    "user",
    "extra_headers",
    "extra_query",
    "request_params",
}
CEREBRAS_FIELDS = _CLIENT_FIELDS - {"organization"} | {
    "cache_system_prompt",
    "max_completion_tokens",
    "repetition_penalty",
    "temperature",
    "top_p",
    "top_k",
    "extra_headers",
    "extra_query",
    "extra_body",
    "parallel_tool_calls",
    "strict_output",
    "request_params",
}
RESPONSES_FIELDS = _CLIENT_FIELDS | {
    *ResponsesSettings().request_fields(),
    "reasoning",
    "verbosity",
    "reasoning_effort",
    "reasoning_summary",
    "store",
    "strict_output",
    "request_params",
    "cache_system_prompt",
}
# The Responses fields the Codex endpoint rejects; Codex ``extra_kwargs`` do not accept them, and every Codex request
# drops them.
CODEX_REJECTED_FIELDS = frozenset({"max_output_tokens", "temperature"})
CODEX_FIELDS = RESPONSES_FIELDS - CODEX_REJECTED_FIELDS | {
    "auth_scope",
    "codex_home",
    "connection",
    "require_included_usage",
    "paid_overflow",
    "prompt_cache_key",
    "session_id",
    "default_instructions",
}
