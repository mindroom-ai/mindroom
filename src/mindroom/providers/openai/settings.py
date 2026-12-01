"""Typed ``extra_kwargs`` for the OpenAI wire family, under the field names Agno's model classes used.

Each route accepts the keys its API and SDK client take. Keys a route does not accept fail with the list of valid
keys, and a retired key with what to do instead (``config/legacy_fields.py``).
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from mindroom.providers.extra_kwargs import SECRET
from mindroom.providers.wire_options import (
    canonicalize_headers,
    merge_headers,
    non_secret_routing_headers,
    non_secret_routing_query,
)

if TYPE_CHECKING:
    from collections.abc import Collection, Sequence

__all__ = [
    "CEREBRAS_FIELDS",
    "CHAT_FIELDS",
    "CODEX_FIELDS",
    "CODEX_REJECTED_FIELDS",
    "GROQ_FIELDS",
    "RESPONSES_FIELDS",
    "ChatSettings",
    "ResponsesSettings",
]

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

    def effective_extra_body(self) -> Mapping[str, Any]:
        """Return the one extra body the SDK merges, even if the raw option clears the configured one."""
        body = (self.request_params or {}).get("extra_body", self.extra_body)
        return body if isinstance(body, Mapping) else {}

    def effective_body_field(self, name: str, authored: Any = None) -> Any:  # noqa: ANN401 - raw request body values
        """Return a body field after raw request parameters and the SDK's extra body override it."""
        return self.effective_extra_body().get(name, (self.request_params or {}).get(name, authored))

    def has_body_overrides(self, names: Collection[str]) -> bool:
        """Return whether any of these body fields is overridden, including a null override."""
        body, params = self.effective_extra_body(), self.request_params or {}
        return any(name in body or name in params for name in names)

    def effective_default_headers(self) -> dict[str, str]:
        """Return the configured client header map, with the raw client option taking precedence."""
        return canonicalize_headers((self.client_params or {}).get("default_headers", self.default_headers))

    def _effective_tenant(self, name: str, configured: str | None, variable: str) -> str | None:
        options = self.client_params or {}
        value = options.get(name, configured)
        # AsyncOpenAI (also the Azure base class) infers env defaults only for unset options without an SDK provider.
        return os.getenv(variable) if value is None and options.get("provider") is None else value

    def routing_headers(
        self,
        *,
        defaults: Mapping[str, Any] | None = None,
        session: Mapping[str, str] | None = None,
    ) -> dict[str, str]:
        """Return the effective static routing headers before a bound callback overlays them."""
        return non_secret_routing_headers(
            merge_headers(
                {
                    "OpenAI-Organization": self._effective_tenant("organization", self.organization, "OPENAI_ORG_ID"),
                    "OpenAI-Project": self._effective_tenant("project", None, "OPENAI_PROJECT_ID"),
                },
                self.effective_default_headers() if defaults is None else defaults,
                session,
                (self.request_params or {}).get("extra_headers", self.extra_headers),
            ),
        )

    def routing_parts(
        self,
        model_id: str,
        injected: Mapping[str, str] | None,
        *,
        cache_key: str | None,
        defaults: Mapping[str, Any] | None = None,
        session: Mapping[str, str] | None = None,
        models: Sequence[str] | None = None,
    ) -> tuple[object, ...]:
        """Return the cache partition's common wire facts for Chat and Responses."""
        field = self.effective_body_field
        default_query = (self.client_params or {}).get("default_query", self.default_query)
        extra_query = (self.request_params or {}).get("extra_query", self.extra_query)
        return (
            field("model", model_id),
            {**self.routing_headers(defaults=defaults, session=session), **(injected or {})},
            non_secret_routing_query(default_query) | non_secret_routing_query(extra_query),
            field("prompt_cache_key", cache_key or None),
            field("prompt_cache_retention", self.prompt_cache_retention),
            field("prompt_cache_options", self.prompt_cache_options),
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
    verbosity: str | None = None
    metadata: dict[str, Any] | None = None
    frequency_penalty: float | None = None
    logit_bias: Any = None
    logprobs: bool | None = None
    top_logprobs: int | None = None
    max_tokens: int | None = None
    max_completion_tokens: int | None = None
    presence_penalty: float | None = None
    seed: int | None = None
    stop: str | list[str] | None = None
    temperature: float | None = None
    user: str | None = None
    top_p: float | None = None
    service_tier: str | None = None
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
            "temperature": self.temperature,
            "user": self.user,
            "top_p": self.top_p,
            "extra_headers": self.extra_headers,
            "extra_query": self.extra_query,
            "extra_body": self.extra_body,
            "metadata": self.metadata,
            "service_tier": self.service_tier,
            "repetition_penalty": self.repetition_penalty,
            "top_k": self.top_k,
            "prompt_cache_retention": self.prompt_cache_retention,
            "prompt_cache_options": self.prompt_cache_options,
        }


@dataclass(frozen=True, slots=True, kw_only=True)
class ResponsesSettings(_WireSettings):
    """Settings for the Responses routes; Codex adds its CLI login and session keys."""

    include: list[str] | None = None
    max_output_tokens: int | None = None
    max_tool_calls: int | None = None
    metadata: dict[str, Any] | None = None
    parallel_tool_calls: bool | None = None
    reasoning: dict[str, Any] | None = None
    verbosity: str | None = None
    reasoning_effort: str | None = None
    reasoning_summary: str | None = None
    store: bool | None = None
    temperature: float | None = None
    top_p: float | None = None
    truncation: str | None = None
    user: str | None = None
    service_tier: str | None = None
    strict_output: bool = True
    # Mark the stable system message, the first, with an explicit prompt-cache breakpoint where the route takes one.
    cache_system_prompt: bool = True
    # Client parameters.
    api_key: str | None = field(default=None, metadata=SECRET)
    base_url: str | None = None
    timeout: float | None = None
    # Codex CLI login.
    codex_home: str | None = None
    prompt_cache_key: str | None = None
    session_id: str | None = None
    default_instructions: str | None = None

    def request_fields(self) -> dict[str, Any]:
        """Return the request fields the Responses wire sends as configured, unset ones as None.

        ``store``, ``reasoning``, and the text settings are combined into the request by the wire itself.
        """
        return {
            "include": self.include,
            "max_output_tokens": self.max_output_tokens,
            "prompt_cache_retention": self.prompt_cache_retention,
            "prompt_cache_options": self.prompt_cache_options,
            "max_tool_calls": self.max_tool_calls,
            "metadata": self.metadata,
            "parallel_tool_calls": self.parallel_tool_calls,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "truncation": self.truncation,
            "user": self.user,
            "service_tier": self.service_tier,
            "extra_headers": self.extra_headers,
            "extra_query": self.extra_query,
            "extra_body": self.extra_body,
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
    "codex_home",
    "prompt_cache_key",
    "session_id",
    "default_instructions",
}
