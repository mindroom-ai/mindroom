"""Resolve a configured route's cache lifetime without creating a provider client."""

from __future__ import annotations

import re
from math import isfinite
from typing import TYPE_CHECKING

from mindroom.constants import CLAUDE_CODE_PARKED_TTL_SECONDS
from mindroom.llm.prompt_cache import (
    ELASTIC_PROMPT_CACHE,
    EXTENDED_PROMPT_CACHE,
    FIXED_5M_PROMPT_CACHE,
    FIXED_24H_PROMPT_CACHE,
    PromptCachePolicy,
)
from mindroom.providers.anthropic.settings import ClaudeSettings
from mindroom.providers.names import provider_route
from mindroom.providers.ollama.settings import OllamaSettings
from mindroom.providers.openai.openrouter_cache import openrouter_prompt_cache_control
from mindroom.providers.openai.settings import ChatSettings, ResponsesSettings

if TYPE_CHECKING:
    from mindroom.config.models import ModelConfig

__all__ = ["configured_prompt_cache_policy"]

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


def _openai_prompt_cache(settings: ChatSettings | ResponsesSettings, *, auto_api: bool) -> PromptCachePolicy | None:
    retention = settings.effective_body_field("prompt_cache_retention", settings.prompt_cache_retention)
    options = settings.effective_prompt_cache_options()
    if options is None:
        if retention != "24h":
            return ELASTIC_PROMPT_CACHE
        # The retention ceiling only changes when the cache can be assumed cold.
        return PromptCachePolicy(
            warm_ttl_seconds=ELASTIC_PROMPT_CACHE.warm_ttl_seconds,
            cold_ttl_seconds=FIXED_24H_PROMPT_CACHE.cold_ttl_seconds,
        )
    if options.get("mode") == "explicit":
        # Chat has no authored breakpoints; Responses marks only the first system block, not the conversation.
        return None
    if retention == "in_memory":
        return ELASTIC_PROMPT_CACHE

    # Only an explicit Responses API can guarantee the 12h minimum.
    ttl = options.get("ttl")
    if ttl == "30m":
        warm = 30 * 60
    elif ttl == "12h" and not auto_api and isinstance(settings, ResponsesSettings):
        warm = 12 * 3600
    elif retention == "24h" or (ttl == "12h" and auto_api):
        warm = ELASTIC_PROMPT_CACHE.warm_ttl_seconds
    else:
        return ELASTIC_PROMPT_CACHE
    return PromptCachePolicy(warm_ttl_seconds=warm, cold_ttl_seconds=FIXED_24H_PROMPT_CACHE.cold_ttl_seconds)


def configured_prompt_cache_policy(model_config: ModelConfig) -> PromptCachePolicy | None:  # noqa: PLR0911
    """Return the same conservative policy used by the runtime provider for this config."""
    route = provider_route(model_config.provider)
    extra = model_config.extra_kwargs or {}
    cache_system_prompt = extra.get("cache_system_prompt", True)
    extended_cache_time = extra.get("extended_cache_time", True)
    request_params = extra.get("request_params")
    if route == "ollama":
        settings = OllamaSettings(keep_alive=extra.get("keep_alive"), request_params=request_params)
        return _ollama_prompt_cache(settings.effective_keep_alive())
    if route in _CLAUDE_ROUTES:
        claude = ClaudeSettings(
            max_tokens=None,
            cache_system_prompt=cache_system_prompt,
            extended_cache_time=extended_cache_time,
            request_params=request_params,
        )
        ttl = claude.effective_cache_ttl()
        return {"1h": EXTENDED_PROMPT_CACHE, "5m": FIXED_5M_PROMPT_CACHE, None: None}[ttl]
    if route == "claude_code":
        return PromptCachePolicy(
            warm_ttl_seconds=CLAUDE_CODE_PARKED_TTL_SECONDS,
            cold_ttl_seconds=CLAUDE_CODE_PARKED_TTL_SECONDS,
            live_session_only=True,
        )
    if route in {"github_copilot", "synthetic"} or not cache_system_prompt:
        return None
    if route == "openrouter" and model_config.api != "responses":
        chat = ChatSettings(cache_system_prompt=cache_system_prompt, extended_cache_time=extended_cache_time)
        control = openrouter_prompt_cache_control(
            model_config.id,
            cache_system_prompt=chat.cache_system_prompt,
            extended_cache_time=chat.extended_cache_time,
        )
        if control is not None:
            # An ephemeral marker without a ttl is Anthropic's default five minutes.
            return EXTENDED_PROMPT_CACHE if control.get("ttl") == "1h" else FIXED_5M_PROMPT_CACHE
    elif route in {"openai", "codex", "openrouter"}:
        # Auto selection also depends on the runtime endpoint, which this config-only view does not have.
        settings_type = ResponsesSettings if model_config.api == "responses" or route == "codex" else ChatSettings
        return _openai_prompt_cache(
            settings_type(
                prompt_cache_retention=extra.get("prompt_cache_retention"),
                prompt_cache_options=extra.get("prompt_cache_options"),
                extra_body=extra.get("extra_body"),
                request_params=request_params,
            ),
            auto_api=route == "openai" and model_config.api is None,
        )
    return ELASTIC_PROMPT_CACHE
