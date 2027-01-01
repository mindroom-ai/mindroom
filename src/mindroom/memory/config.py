"""Runtime settings for the built-in vector memory."""

from __future__ import annotations

import hashlib
from contextlib import asynccontextmanager
from functools import partial
from typing import TYPE_CHECKING

from mindroom.background_tasks import run_blocking_until_complete, run_coroutine_until_complete
from mindroom.config.models import ModelConfig
from mindroom.constants import env_key_for_provider
from mindroom.credentials.sync import get_ollama_host, get_openai_base_url
from mindroom.embeddings.factory import create_configured_embedder
from mindroom.embeddings.health_state import INERT_EMBEDDER_HEALTH_RECORDER
from mindroom.embeddings.signatures import effective_mem0_embedder_signature
from mindroom.model_defaults import MEMORY_OLLAMA_LLM, openai_rejects_sampling_controls

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Callable

    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.embeddings.base import Embedder

__all__ = [
    "MEM0_COLLECTION_PREFIX",
    "LegacyMemoryLLMBindingError",
    "check_legacy_memory_llm_binding",
    "memory_model_config",
    "open_memory_embedder",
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


def _memory_ollama_host(config: Config, runtime_paths: RuntimePaths) -> str:
    """Keep the explicit legacy endpoint, else the saved-first Ollama host resolution."""
    settings = config.memory.llm.config if config.memory.llm is not None else {}
    return settings.get("ollama_base_url") or get_ollama_host(
        runtime_paths=runtime_paths,
        configured_host=settings.get("host"),
        saved_first=True,
    )


class LegacyMemoryLLMBindingError(ValueError):
    """An implicit legacy OpenRouter redirect needs an explicit extraction destination."""


def check_legacy_memory_llm_binding(config: Config, runtime_paths: RuntimePaths) -> None:
    """Refuse to reinterpret a released implicit OpenRouter binding as an OpenAI destination."""
    llm = config.memory.llm
    exported_key = env_key_for_provider("openrouter")
    # The embedded SDK redirected on any nonempty process value, even with an explicit OpenAI key or endpoint.
    if llm is not None and llm.provider == "openai" and exported_key and runtime_paths.process_env.get(exported_key):
        msg = (
            "An exported OpenRouter credential redirected this memory configuration in earlier releases. "
            "Set memory.llm.provider: openrouter to keep using OpenRouter, or stop exporting the OpenRouter "
            "credential to use OpenAI for memory extraction."
        )
        raise LegacyMemoryLLMBindingError(msg)


def memory_model_config(config: Config, runtime_paths: RuntimePaths) -> ModelConfig:
    """Translate the documented memory settings to the existing provider settings."""
    check_legacy_memory_llm_binding(config, runtime_paths)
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
            api_key=settings.get("api_key"),
            host=_memory_ollama_host(config, runtime_paths),
            extra_kwargs={"options": options},
        )
    if provider not in {"openai", "openrouter", "anthropic"}:
        msg = f"Unsupported memory extraction provider: {provider}"
        raise ValueError(msg)
    model = settings.get("model") or ("claude-sonnet-4-6" if provider == "anthropic" else "gpt-5-mini")
    if provider == "anthropic":
        authored = {"cache_system_prompt": False, "max_tokens": settings.get("max_tokens", 2000)}
        if endpoint := settings.get("anthropic_base_url"):
            authored["base_url"] = endpoint
        return ModelConfig(provider=provider, id=model, api_key=settings.get("api_key"), extra_kwargs=authored)

    reasoning = settings.get("is_reasoning_model")
    if reasoning is None:
        reasoning = openai_rejects_sampling_controls(model)
    extra = (
        {"reasoning_effort": settings.get("reasoning_effort")}
        if reasoning
        else {
            name: settings.get(name, default)
            for name, default in (("temperature", 0.1), ("top_p", 0.1), ("max_tokens", 2000))
        }
    )
    host = settings.get(f"{provider}_base_url") or settings.get("openai_base_url")
    if host or provider == "openai":
        extra["base_url"] = host or get_openai_base_url(runtime_paths)
    return ModelConfig(
        provider=provider,
        id=model,
        api="chat_completions",
        api_key=settings.get("api_key"),
        extra_kwargs=extra,
    )


@asynccontextmanager
async def open_memory_embedder(
    config: Config,
    runtime_paths: RuntimePaths,
    *,
    before_request: Callable[[], None] | None = None,
) -> AsyncIterator[Embedder]:
    """Use shared model transports or close the Ollama SDK transport before returning."""
    embedder = await run_blocking_until_complete(
        partial(
            create_configured_embedder,
            config,
            runtime_paths,
            health_recorder=INERT_EMBEDDER_HEALTH_RECORDER,
            vector_memory=True,
            before_memory_request=before_request,
        ),
    )
    try:
        yield embedder
    finally:
        if (close := getattr(embedder, "aclose", None)) is not None:
            await run_coroutine_until_complete(close())
