"""Provider and model naming shared by config validation, model dispatch, pricing, and the wire adapters."""

from __future__ import annotations

from collections.abc import Mapping

__all__ = [
    "ENDPOINT_VARIABLES",
    "PROVIDER_ROUTES",
    "ROUTE_PROVIDERS",
    "display_provider_name",
    "is_openrouter_anthropic_model",
    "is_openrouter_anthropic_upstream_only",
    "is_openrouter_gemini_model",
    "is_unpinned_openrouter_route",
    "normalized_provider_name",
    "provider_route",
    "serving_model_key",
]

# ``provider`` values that select the same route as the value they map to.
_PROVIDER_ALIASES = {"copilot": "github_copilot", "gemini": "google", "openai_codex": "codex", "kimi_code": "kimi"}

# The provider name of each route the provider registry builds a model for, as ``provider_route`` names it: runs
# store it as their ``model_provider``, usage rows and prices key by it with the model ID, and errors name it.
ROUTE_PROVIDERS = {
    "anthropic": "Anthropic",
    "azure": "Azure",
    "bedrock_claude": "AwsBedrock",
    "cerebras": "Cerebras",
    "claude_code": "Anthropic (Claude Code)",
    "codex": "OpenAI Codex",
    "deepseek": "DeepSeek",
    "github_copilot": "GitHub Copilot",
    "google": "Google",
    "groq": "Groq",
    "kimi": "Kimi",
    "llama_cpp": "LlamaCpp",
    "ollama": "Ollama",
    "openai": "OpenAI",
    "openrouter": "OpenRouter",
    "synthetic": "Synthetic",
    "vertexai_claude": "VertexAI",
    "zai": "ZAI",
}
PROVIDER_ROUTES = frozenset(ROUTE_PROVIDERS)

# Endpoint overrides the wire builders read from the runtime when the config sets none.
ENDPOINT_VARIABLES = {
    "anthropic": "ANTHROPIC_BASE_URL",
    "vertexai_claude": "ANTHROPIC_VERTEX_BASE_URL",
    "openai": "OPENAI_BASE_URL",
    "groq": "GROQ_BASE_URL",
    "cerebras": "CEREBRAS_BASE_URL",
}

# OpenRouter model ID prefixes routed through its Gemini request translator, whose ``role: "tool"`` parser
# extracts ``{...}`` substrings out of non-JSON text into ``functionResponse.response`` and drops surrounding text.
_OPENROUTER_GEMINI_MODEL_PREFIXES = ("google/gemini-", "~google/gemini-")


def normalized_provider_name(provider: str) -> str:
    """Return a configured ``provider`` value stripped, lowercased, and with ``-`` spelled ``_``."""
    return provider.strip().lower().replace("-", "_")


def provider_route(provider: str) -> str:
    """Return the route a configured ``provider`` value selects, which model dispatch and the wire adapters compare.

    It is the value's normalized spelling with aliases resolved, so ``gemini`` selects ``google``.
    """
    canonical = normalized_provider_name(provider)
    return _PROVIDER_ALIASES.get(canonical, canonical)


_ROUTES_BY_LABEL = {provider_route(label): route for route, label in ROUTE_PROVIDERS.items()}


def serving_model_key(provider: str, model_id: str) -> tuple[str, str]:
    """Key a serving model by route and effective ID, accepting provider labels and configured route names."""
    route = provider_route(provider)
    return _ROUTES_BY_LABEL.get(route, route), model_id


def display_provider_name(provider: str | None) -> str | None:
    """Return a provider's display name, preserving the spelling of unknown providers."""
    stripped = (provider or "").strip()
    return ROUTE_PROVIDERS.get(provider_route(stripped), stripped) if stripped else None


def is_openrouter_anthropic_model(model: str) -> bool:
    """Return whether the model ID names an Anthropic route on OpenRouter."""
    return model.startswith(("anthropic/", "~anthropic/"))


def is_openrouter_gemini_model(model: str) -> bool:
    """Return whether OpenRouter routes the ``model`` a request names through its Gemini request translator."""
    return model.casefold().startswith(_OPENROUTER_GEMINI_MODEL_PREFIXES)


def is_unpinned_openrouter_route(model: str, body: Mapping[str, object]) -> bool:
    """Return whether the model ID or authored routing fields leave the OpenRouter model selection unpinned."""
    normalized = model.casefold()
    return (
        normalized.startswith("openrouter/")
        or "@preset/" in normalized
        or any(key in body for key in ("models", "fallbacks", "route", "preset"))
    )


def is_openrouter_anthropic_upstream_only(preferences: object) -> bool:
    """Require the merged body's explicit Anthropic-only allowlist, not a routing preference."""
    return isinstance(preferences, Mapping) and preferences.get("only") == ["anthropic"]
