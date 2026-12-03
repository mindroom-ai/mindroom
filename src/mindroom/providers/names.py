"""Provider name spelling shared by config validation, model dispatch, pricing, and the wire adapters; imports nothing."""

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


def is_openrouter_anthropic_model(model_id: str) -> bool:
    """Whether OpenRouter routes the named model to an Anthropic-family upstream."""
    return model_id.startswith(("anthropic/", "~anthropic/"))


def is_openrouter_gemini_model(model: str) -> bool:
    """Return whether OpenRouter routes the ``model`` a request names through its Gemini request translator."""
    return model.casefold().startswith(_OPENROUTER_GEMINI_MODEL_PREFIXES)
