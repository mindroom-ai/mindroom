"""Runtime settings for the built-in vector memory."""

from __future__ import annotations

import asyncio
import hashlib
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from functools import partial
from typing import TYPE_CHECKING, Any

from mindroom.background_tasks import run_blocking_until_complete, run_coroutine_until_complete
from mindroom.config.models import ModelConfig
from mindroom.config.schema_hints import ENV_PLACEHOLDER_PATTERN
from mindroom.credentials.environment import get_secret_from_env
from mindroom.credentials.sync import get_ollama_host, get_openai_base_url, provider_key_with_source
from mindroom.embeddings.factory import create_configured_embedder
from mindroom.embeddings.health_state import INERT_EMBEDDER_HEALTH_RECORDER
from mindroom.embeddings.signatures import effective_mem0_embedder_signature
from mindroom.model_defaults import (
    ANTHROPIC_BASE_URL_DEFAULT,
    MEMORY_OLLAMA_LLM,
    OPENAI_BASE_URL_DEFAULT,
    OPENROUTER_BASE_URL_DEFAULT,
    openai_rejects_sampling_controls,
)

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Callable

    from mindroom.config.main import Config
    from mindroom.config.memory import _MemoryLLMConfig
    from mindroom.constants import RuntimePaths
    from mindroom.embeddings.base import Embedder

__all__ = [
    "MEM0_COLLECTION_PREFIX",
    "LegacyMemoryLLMBindingError",
    "memory_model_config",
    "open_memory_embedder",
    "resolve_memory_llm_binding",
    "vector_collection_name",
]

MEM0_COLLECTION_PREFIX = "mindroom_memories"


def vector_collection_name(config: Config) -> str:
    """Return a legacy-compatible collection key for the active embedder settings."""
    embedder = config.memory.embedder
    embedder_config = embedder.config
    signature = "|".join(
        effective_mem0_embedder_signature(
            embedder.provider,
            embedder_config.model,
            host=embedder_config.host,
            dimensions=embedder_config.dimensions,
            query_prefix=embedder_config.query_prefix,
            document_prefix=embedder_config.document_prefix,
        ),
    )
    digest = hashlib.sha256(signature.encode("utf-8")).hexdigest()[:8]
    return f"{MEM0_COLLECTION_PREFIX}_{digest}"


class LegacyMemoryLLMBindingError(ValueError):
    """A released memory credential or destination needs an explicit binding."""


@dataclass(frozen=True)
class _MemoryLLMBinding:
    """The extraction endpoint and credential, with safe labels for doctor."""

    endpoint: str = field(repr=False)
    endpoint_override: str | None
    api_key: str | None = field(repr=False)
    key_source: str


def _exported_openrouter_key(runtime_paths: RuntimePaths) -> str | None:
    """Only a process export selected Mem0's OpenRouter request branch."""
    return runtime_paths.process_env.get("OPENROUTER_API_KEY")


def resolve_memory_llm_binding(llm: _MemoryLLMConfig, runtime_paths: RuntimePaths) -> _MemoryLLMBinding:
    """Resolve the same cloud endpoint and key for extraction and doctor."""
    provider, settings = llm.provider, llm.config
    process = runtime_paths.process_env
    exported = _exported_openrouter_key(runtime_paths)
    if provider == "openai" and exported:
        msg = (
            "An exported OpenRouter credential redirected this memory configuration in earlier releases. "
            "Review the endpoint, model, and API key before setting memory.llm.provider: openrouter to keep using "
            "OpenRouter, or stop exporting the OpenRouter credential to use OpenAI for memory extraction."
        )
        raise LegacyMemoryLLMBindingError(msg)

    endpoint, override = _memory_llm_endpoint(llm, runtime_paths, exported=bool(exported))

    if provider == "openrouter" and exported:
        if settings.get("models"):
            msg = (
                "Vector memory does not support legacy OpenRouter fallback routing. "
                "Replace memory.llm.config.models with a single memory.llm.config.model before extraction."
            )
            raise LegacyMemoryLLMBindingError(msg)
        if exported != exported.strip() or ENV_PLACEHOLDER_PATTERN.fullmatch(exported):
            msg = "Set OPENROUTER_API_KEY to a non-blank literal key without surrounding whitespace."
            raise LegacyMemoryLLMBindingError(msg)
        return _MemoryLLMBinding(endpoint, override, exported, "OPENROUTER_API_KEY")
    if api_key := settings.get("api_key"):
        if reference := ENV_PLACEHOLDER_PATTERN.fullmatch(api_key):
            variable = reference[1]
            if (api_key := get_secret_from_env(variable, runtime_paths)) is None:
                msg = f"API key variable {variable} for memory.llm.config.api_key is not set."
                raise LegacyMemoryLLMBindingError(msg)
            return _MemoryLLMBinding(endpoint, override, api_key, variable)
        return _MemoryLLMBinding(endpoint, override, api_key, "memory.llm.config.api_key")
    api_key, variable = provider_key_with_source(provider, runtime_paths)
    if provider == "openrouter" and not api_key and process.get("OPENAI_API_KEY"):
        msg = (
            "This OpenRouter memory configuration would have fallen back to an exported OpenAI credential. "
            "Verify the intended endpoint and set memory.llm.config.api_key or a shared OpenRouter key before extraction."
        )
        raise LegacyMemoryLLMBindingError(msg)
    return _MemoryLLMBinding(endpoint, override, api_key, variable or "key saved in the dashboard")


def _memory_llm_endpoint(
    llm: _MemoryLLMConfig,
    runtime_paths: RuntimePaths,
    *,
    exported: bool,
) -> tuple[str, str | None]:
    # LEGACY_COMPAT: Keep the released OpenRouter endpoint/credential pairs, not two independent fallbacks.
    # Legacy format: explicit OpenRouter routed through the embedded OpenAI client, with a process-only key switch.
    # Last legacy release: v2026.12.828 at the pinned base; replacement: native extraction.
    # Handling: keep the selected endpoint and credential together, and refuse ambiguous cross-provider fallback.
    # Coverage: tests/test_memory_config.py::test_extraction_chat_wire_preserves_endpoint_auth_and_parameters.
    provider, settings = llm.provider, llm.config
    endpoint_field = f"{provider}_base_url"
    if provider == "openrouter":
        default = OPENROUTER_BASE_URL_DEFAULT
        endpoint_field = "openrouter_base_url" if exported else "openai_base_url"
        endpoint_env = "OPENROUTER_API_BASE" if exported else "OPENAI_BASE_URL"
        # MindRoom supplied the OpenRouter default only when the field was omitted, not when it was explicitly empty.
        configured = settings.get(endpoint_field, default)
        endpoint = (
            configured
            or runtime_paths.process_env.get(endpoint_env)
            or (default if exported else OPENAI_BASE_URL_DEFAULT)
        )
    elif provider == "openai":
        default, endpoint_env = OPENAI_BASE_URL_DEFAULT, "OPENAI_BASE_URL"
        configured = settings.get(endpoint_field)
        endpoint = configured or get_openai_base_url(runtime_paths)
    else:
        default, endpoint_env = ANTHROPIC_BASE_URL_DEFAULT, "ANTHROPIC_BASE_URL"
        configured = settings.get(endpoint_field)
        endpoint = configured or get_secret_from_env(endpoint_env, runtime_paths) or default
    endpoint_source = f"memory.llm.config.{endpoint_field}" if configured else endpoint_env
    if not isinstance(endpoint, str) or not endpoint.strip():
        msg = f"Set {endpoint_source} to a non-blank memory extraction URL."
        raise LegacyMemoryLLMBindingError(msg)
    return endpoint, endpoint_source if endpoint.rstrip("/") != default else None


def memory_model_config(config: Config, runtime_paths: RuntimePaths) -> ModelConfig:
    """Translate the documented memory settings to the existing provider settings."""
    llm = config.memory.llm
    provider = llm.provider if llm is not None else "ollama"
    settings = llm.config if llm is not None else {}
    if provider == "ollama":
        options = {
            "temperature": settings.get("temperature", 0.1),
            "top_p": settings.get("top_p", 1.0 if llm is None else 0.1),
            "num_predict": settings.get("max_tokens", 2000),
        }
        return ModelConfig(
            provider=provider,
            id=settings.get("model") or (MEMORY_OLLAMA_LLM if llm is None else "llama3.1:70b"),
            # The released SDK client took only the host; only its process export supplies auth.
            host=settings.get("ollama_base_url")
            or get_ollama_host(runtime_paths=runtime_paths, configured_host=settings.get("host"), saved_first=True),
            extra_kwargs={"options": options},
        )
    if provider not in {"openai", "openrouter", "anthropic"}:
        msg = f"Unsupported memory extraction provider: {provider}"
        raise ValueError(msg)
    assert llm is not None
    binding = resolve_memory_llm_binding(llm, runtime_paths)
    anthropic = provider == "anthropic"
    model = settings.get("model") or ("claude-sonnet-4-6" if anthropic else "gpt-5-mini")
    if anthropic:
        wire = {"cache_system_prompt": False, "max_tokens": settings.get("max_tokens", 2000)}
    else:
        wire = _chat_extraction_parameters(model, settings)
        if provider == "openrouter":
            wire["cache_system_prompt"] = False
        if _exported_openrouter_key(runtime_paths):
            if (site_url := settings.get("site_url")) and (app_name := settings.get("app_name")):
                wire["extra_headers"] = {"HTTP-Referer": site_url, "X-Title": app_name}
        elif (store := settings.get("store")) is not None:
            wire["store"] = store
    return ModelConfig(
        provider=provider,
        id=model,
        api=None if anthropic else "chat_completions",
        extra_kwargs={"base_url": binding.endpoint, **wire},
    ).model_copy(update={"api_key": binding.api_key})


def _chat_extraction_parameters(model: str, settings: dict[str, Any]) -> dict[str, Any]:
    base_model = model.lower().rsplit("/", 1)[-1]
    reasoning = settings.get("is_reasoning_model")
    if reasoning is None:
        reasoning = (
            openai_rejects_sampling_controls(model)
            or base_model in {"o1", "o3", "gpt-5o", "gpt-5o-mini", "gpt-5o-micro"}
            or base_model.startswith(("o1-", "o1.", "o3-", "o3."))
        )
    if reasoning:
        return {"reasoning_effort": effort} if (effort := settings.get("reasoning_effort")) else {}
    token_field = "max_completion_tokens" if base_model.startswith("gpt-5") else "max_tokens"
    return {
        "temperature": settings.get("temperature", 0.1),
        "top_p": settings.get("top_p", 0.1),
        token_field: settings.get("max_tokens", 2000),
    }


@asynccontextmanager
async def open_memory_embedder(
    config: Config,
    runtime_paths: RuntimePaths,
    *,
    before_request: Callable[[], None] | None = None,
) -> AsyncIterator[Embedder]:
    """Use shared model transports or close the Ollama SDK transport before returning."""
    build = partial(
        create_configured_embedder,
        config,
        runtime_paths,
        health_recorder=INERT_EMBEDDER_HEALTH_RECORDER,
        vector_memory=True,
        before_memory_request=before_request,
    )
    # Local model/cache setup owns no client to close if the caller is cancelled.
    if config.memory.embedder.provider in {"sentence_transformers", "huggingface"}:
        embedder = await asyncio.to_thread(build)
    else:
        embedder = await run_blocking_until_complete(build)
    try:
        yield embedder
    finally:
        if (close := getattr(embedder, "aclose", None)) is not None:
            await run_coroutine_until_complete(close())
