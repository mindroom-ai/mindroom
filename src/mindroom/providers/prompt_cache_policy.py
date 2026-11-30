"""Resolve a configured route's cache lifetime without creating a provider client."""

from __future__ import annotations

import re
from collections.abc import Mapping
from math import isfinite
from typing import TYPE_CHECKING

from mindroom.llm.prompt_cache import (
    ELASTIC_PROMPT_CACHE,
    EXTENDED_PROMPT_CACHE,
    FIXED_5M_PROMPT_CACHE,
    FIXED_24H_PROMPT_CACHE,
    PromptCachePolicy,
)
from mindroom.providers.names import is_openrouter_gemini_model, provider_route
from mindroom.providers.openai.openrouter_cache import openrouter_prompt_cache_control

if TYPE_CHECKING:
    from mindroom.config.models import ModelConfig

# Leave margin below the observed 120s hit-rate cliff and above the 900s tail.
_GEMINI_IMPLICIT_PROMPT_CACHE = PromptCachePolicy(warm_ttl_seconds=96.0, cold_ttl_seconds=1200.0)

_CLAUDE_ROUTES = frozenset({"anthropic", "bedrock_claude", "vertexai_claude"})
_DURATION_PART = re.compile(r"(\d+(?:\.\d*)?|\.\d+)(ns|[uµμ]s|ms|s|m|h)")
_SECONDS_PER_UNIT = {"ns": 1e-9, "us": 1e-6, "µs": 1e-6, "μs": 1e-6, "ms": 1e-3, "s": 1, "m": 60, "h": 3600}


def _ollama_prompt_cache(keep_alive: object) -> PromptCachePolicy | None:
    """Read Ollama's seconds or Go duration string; a negative value keeps the model loaded until evicted."""
    if keep_alive is None:
        return FIXED_5M_PROMPT_CACHE
    if isinstance(keep_alive, bool):
        return None
    seconds = -1.0
    if keep_alive in ("0", "+0", "-0"):
        return None
    if isinstance(keep_alive, (int, float)):
        seconds = float(keep_alive)
    elif isinstance(keep_alive, str):
        duration = keep_alive[1:] if keep_alive.startswith(("+", "-")) else keep_alive
        parts = list(_DURATION_PART.finditer(duration))
        if parts and "".join(part[0] for part in parts) == duration:
            sign = -1 if keep_alive.startswith("-") else 1
            seconds = sign * sum(float(part[1]) * _SECONDS_PER_UNIT[part[2]] for part in parts)
    if seconds == 0:
        return None
    return PromptCachePolicy.fixed(seconds) if seconds > 0 and isfinite(seconds) else ELASTIC_PROMPT_CACHE


def _openrouter_requests_gemini(model_id: str, extra: Mapping[str, object]) -> bool:
    """Match the model precedence used for Gemini tool results on the OpenRouter wire."""
    request_params = extra.get("request_params") or {}
    if not isinstance(request_params, Mapping):
        request_params = {}
    extra_body = request_params.get("extra_body", extra.get("extra_body"))
    if isinstance(extra_body, Mapping) and "model" in extra_body:
        effective_model = extra_body["model"]
    else:
        effective_model = request_params.get("model", model_id)
    return isinstance(effective_model, str) and is_openrouter_gemini_model(effective_model)


def configured_prompt_cache_policy(model_config: ModelConfig) -> PromptCachePolicy | None:  # noqa: PLR0911
    """Return the same conservative policy used by the runtime provider for this config."""
    route = provider_route(model_config.provider)
    extra = model_config.extra_kwargs or {}
    if route == "ollama":
        params = extra.get("request_params") or {}
        return _ollama_prompt_cache(params.get("keep_alive", extra.get("keep_alive")))
    if route in {"claude_code", "github_copilot", "synthetic"} or not extra.get("cache_system_prompt", True):
        return None
    if route == "google" or (route == "openrouter" and _openrouter_requests_gemini(model_config.id, extra)):
        return _GEMINI_IMPLICIT_PROMPT_CACHE
    if route == "openrouter" and model_config.api == "responses":
        # Responses uses provider-managed caching, not OpenRouter's Chat Completions cache controls.
        route = "openai"
    extended = extra.get("extended_cache_time", True)
    if route in _CLAUDE_ROUTES:
        return EXTENDED_PROMPT_CACHE if extended else FIXED_5M_PROMPT_CACHE
    if route == "openrouter":
        control = openrouter_prompt_cache_control(
            model_config.id,
            cache_system_prompt=True,
            extended_cache_time=extended,
        )
        if control is not None:
            # An ephemeral marker without a ttl is Anthropic's default five minutes.
            return EXTENDED_PROMPT_CACHE if control.get("ttl") == "1h" else FIXED_5M_PROMPT_CACHE
    if route in {"openai", "codex"}:
        params = extra.get("request_params") or {}
        body = params.get("extra_body", extra.get("extra_body")) or {}
        if (
            body.get(
                "prompt_cache_retention",
                params.get("prompt_cache_retention", extra.get("prompt_cache_retention")),
            )
            == "24h"
        ):
            return FIXED_24H_PROMPT_CACHE
    return ELASTIC_PROMPT_CACHE
