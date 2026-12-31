"""Memory configuration and setup."""

from __future__ import annotations

import asyncio
import hashlib
import threading
from contextlib import ExitStack, asynccontextmanager, contextmanager, nullcontext
from contextvars import Context, ContextVar
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Literal, TypeVar, cast

from mindroom.ai_policy import require_embedder_allowed, require_mem0_llm_allowed
from mindroom.background_tasks import wait_for_future_until_complete
from mindroom.credentials.environment import get_secret_from_env
from mindroom.credentials.sync import get_api_key_for_provider, get_ollama_host, get_openai_base_url
from mindroom.embeddings.errors import EmbedderRequestError, embedder_request_error, openai_embedder_error
from mindroom.embeddings.factory import resolve_embedder_settings
from mindroom.embeddings.health_state import capture_embedder_health_recorder
from mindroom.embeddings.sentence_transformers_embedder import LOCAL_EMBEDDING_LOCK
from mindroom.embeddings.signatures import effective_mem0_embedder_signature, ensure_sentence_transformers_dependencies
from mindroom.logging_config import get_logger
from mindroom.memory._mem0_usage import install_mem0_usage_capture
from mindroom.model_defaults import (
    ANTHROPIC_BASE_URL_DEFAULT,
    MEMORY_OLLAMA_LLM,
    OPENROUTER_BASE_URL_DEFAULT,
    openai_rejects_sampling_controls,
)
from mindroom.timing import timed_block
from mindroom.tool_system.dependencies import ensure_optional_deps, optional_dependency_environment

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Callable, Iterator

    from chromadb.api.client import Client
    from mem0 import AsyncMemory
    from mem0.configs.base import MemoryConfig as Mem0MemoryConfig
    from mem0.configs.embeddings.base import BaseEmbedderConfig
    from mem0.configs.vector_stores.chroma import ChromaDbConfig

    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.embeddings.base import Embedder, EmbeddingPurpose
    from mindroom.embeddings.health_state import EmbedderHealthRecorder
    from mindroom.llm.errors import ProviderError

__all__ = [
    "MEM0_COLLECTION_PREFIX",
    "create_memory_instance",
    "drain_retired_mem0_stores",
    "mem0_chroma_client",
    "mem0_chroma_path",
    "mem0_collection_name",
    "mem0_ollama_host",
    "mem0_store_exists",
    "recorded_embedder_failures",
]

_T = TypeVar("_T")

logger = get_logger(__name__)
MEM0_COLLECTION_PREFIX = "mindroom_memories"
_CHROMA_DIRNAME = "chroma"
# The calls into one Chroma store take turns, from building a memory on. Chroma publishes each store's shared system
# before starting it, so a build that overlaps the first build of the same store can reach the unstarted system, and
# both builds fail. A query that overlaps a new collection's first write can fail with "Error creating hnsw segment
# reader: Nothing found on disk", as a first memory search beside the first save into a store did. Chroma keys that
# shared state by store path, so different stores still work in parallel.
_STORE_LOCKS: dict[str, threading.Lock] = {}
_RETIRED_CLOSES: dict[tuple[asyncio.AbstractEventLoop, Path], set[asyncio.Future[None]]] = {}
_MEM0_PREBUILT = "mindroom-prebuilt"


class _Mem0NoLLM:
    """An inert Mem0 LLM slot for operations that never extract facts."""


@dataclass(frozen=True)
class _Mem0LLMSlot:
    instance: object


def _reuse_mem0_llm(config: _Mem0LLMSlot) -> object:
    return config.instance


def _reuse_mem0_embedder(config: BaseEmbedderConfig) -> object:
    return config.model_kwargs["instance"]


@dataclass(frozen=True)
class _Mem0StrictOpenAIEmbedder:
    """Adapt MindRoom's strict OpenAI embedder, which raises typed embedder errors, to Mem0's embedding interface."""

    embedder: Embedder

    def embed(
        self,
        text: str,
        memory_action: Literal["add", "search", "update"] | None = None,
    ) -> list[float]:
        return self.embed_batch([text], memory_action)[0]

    def embed_batch(
        self,
        texts: list[str],
        memory_action: Literal["add", "search", "update"] | None = "add",
    ) -> list[list[float]]:
        # Stored memories are documents; anything else, including the entities of a search query, is a query.
        purpose: EmbeddingPurpose = "document" if memory_action in {"add", "update"} else "query"
        return self.embedder.embed([text.replace("\n", " ") for text in texts], purpose=purpose)


def _ollama_failure(error: Exception) -> ProviderError | None:
    """Return the typed provider error of an Ollama SDK or transport failure, as MindRoom's Ollama embedder maps it."""
    from mindroom.providers.ollama.errors import provider_error  # noqa: PLC0415 - loads the Ollama SDK

    return provider_error(error, provider="ollama")


def _ollama_embedder_error(error: Exception) -> EmbedderRequestError:
    """Return the typed embedder error of a failure of Mem0's own Ollama embedder."""
    return embedder_request_error(error, _ollama_failure(error))


# The embedder failures of the Mem0 operation in progress, including those Mem0 catches: it drops the extracted facts
# it could not embed and reports the add as done. Mem0 embeds in worker threads, which inherit this context.
_operation_failures: ContextVar[list[EmbedderRequestError] | None] = ContextVar("mem0_embedder_failures", default=None)


@contextmanager
def recorded_embedder_failures() -> Iterator[list[EmbedderRequestError]]:
    """Collect every embedder failure of the Mem0 operation run inside, in order."""
    failures: list[EmbedderRequestError] = []
    token = _operation_failures.set(failures)
    try:
        yield failures
    finally:
        _operation_failures.reset(token)


def _recorded(error: EmbedderRequestError) -> EmbedderRequestError:
    if (failures := _operation_failures.get()) is not None:
        failures.append(error)
    return error


@dataclass(frozen=True)
class _Mem0Embedder:
    """The embedder every Mem0 memory calls, which raises typed embedder errors and records each failure.

    ``embedder`` is Mem0's own embedder, whose requests go out unchanged so stored memories keep matching their
    searches, or MindRoom's strict OpenAI embedder; ``classify`` returns the typed error of one failure of its SDK.
    """

    embedder: Any
    classify: Callable[[Exception], EmbedderRequestError]

    def embed(self, text: str, memory_action: Literal["add", "search", "update"] | None = None) -> list[float]:
        return self._send(self.embedder.embed, text, memory_action)

    def embed_batch(
        self,
        texts: list[str],
        memory_action: Literal["add", "search", "update"] | None = "add",
    ) -> list[list[float]]:
        return self._send(self.embedder.embed_batch, texts, memory_action)

    def _send(self, call: Callable[..., _T], *args: object) -> _T:
        try:
            return call(*args)
        except EmbedderRequestError as error:
            _recorded(error)
            raise
        except Exception as exc:
            raise _recorded(self.classify(exc)) from exc


def mem0_collection_name(config: Config) -> str:
    """Return a stable Chroma collection name for the active embedder settings."""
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


def mem0_chroma_path(store_root: Path) -> Path:
    """Return the Chroma directory of the Mem0 store under ``store_root``."""
    return store_root / _CHROMA_DIRNAME


def mem0_chroma_client(path: Path) -> Client:
    """Open an owned client with the local Chroma settings Mem0 uses."""
    with optional_dependency_environment():
        from chromadb.api.client import Client  # noqa: PLC0415
        from chromadb.config import Settings  # noqa: PLC0415

        return Client(settings=Settings(anonymized_telemetry=False, persist_directory=str(path), is_persistent=True))


def mem0_store_exists(store_root: Path) -> bool:
    """Return whether a Mem0 store was ever built under ``store_root``, without building one."""
    return mem0_chroma_path(store_root).is_dir()


def mem0_ollama_host(config: Config, runtime_paths: RuntimePaths) -> str:
    """Return the server the Ollama memory LLM, configured or default, reaches.

    Mem0's own ``ollama_base_url`` goes as written; otherwise the saved Ollama host wins over ``memory.llm.config.host``.
    """
    llm_config = {} if config.memory.llm is None else config.memory.llm.config
    if base_url := llm_config.get("ollama_base_url"):
        return base_url
    return get_ollama_host(runtime_paths=runtime_paths, configured_host=llm_config.get("host"), saved_first=True)


def _mem0_llm_config(config: Config, runtime_paths: RuntimePaths) -> dict[str, Any]:
    """Build the Mem0 LLM config from ``memory.llm``, defaulting to local Ollama."""
    memory_llm = config.memory.llm
    if memory_llm is None:
        logger.warning(f"No memory LLM configured, using default ollama/{MEMORY_OLLAMA_LLM}")
        return {
            "provider": "ollama",
            "config": {
                "model": MEMORY_OLLAMA_LLM,
                "ollama_base_url": mem0_ollama_host(config, runtime_paths),
                "temperature": 0.1,
                "top_p": 1,
            },
        }

    llm_provider = memory_llm.provider
    # Mem0 names the Ollama server ``ollama_base_url``, and its other LLMs read no ``host``.
    llm_provider_config = {key: value for key, value in memory_llm.config.items() if key != "host"}
    if llm_provider == "ollama":
        llm_provider_config["ollama_base_url"] = mem0_ollama_host(config, runtime_paths)
    elif llm_provider == "openai" and not llm_provider_config.get("openai_base_url"):
        llm_provider_config["openai_base_url"] = get_openai_base_url(runtime_paths)
    elif llm_provider == "anthropic" and not llm_provider_config.get("anthropic_base_url"):
        # Mem0's client would read ANTHROPIC_BASE_URL from the process env alone.
        llm_provider_config["anthropic_base_url"] = (
            get_secret_from_env("ANTHROPIC_BASE_URL", runtime_paths=runtime_paths) or ANTHROPIC_BASE_URL_DEFAULT
        )

    if memory_llm.uses_shared_provider_key and not llm_provider_config.get("api_key"):
        api_key = get_api_key_for_provider(llm_provider, runtime_paths=runtime_paths)
        if api_key:
            llm_provider_config["api_key"] = api_key

    model = llm_provider_config.get("model")
    if llm_provider == "anthropic":
        # Mem0's Anthropic LLM sends its default temperature of 0.1, else a set top_p, and never top_k, and sends
        # neither when both are None; the SDK takes no sampling argument, and API version 2026-10-21 none on any model.
        llm_provider_config["temperature"] = None
        llm_provider_config["top_p"] = None

    if llm_provider == "openrouter":
        # Mem0's OpenAI LLM reads openrouter_base_url instead when OPENROUTER_API_KEY is exported.
        llm_provider_config.setdefault("openai_base_url", OPENROUTER_BASE_URL_DEFAULT)
        llm_provider_config.setdefault("openrouter_base_url", OPENROUTER_BASE_URL_DEFAULT)

    logger.info("Configured memory LLM", provider=llm_provider, model=model)
    return {
        # Mem0 has no OpenRouter provider; its OpenAI LLM speaks the same API.
        "provider": "openai" if llm_provider == "openrouter" else llm_provider,
        "config": llm_provider_config,
    }


def _get_memory_config(
    store_root: Path,
    config: Config,
    runtime_paths: RuntimePaths,
    *,
    needs_llm: bool = True,
) -> dict:
    """Get Mem0 configuration with a ChromaDB backend and history database under ``store_root``.

    Args:
        store_root: The root of one Mem0 store: an agent's state root or the team memory root
        config: Application configuration
        runtime_paths: Explicit runtime context for credential-backed provider settings.
        needs_llm: Include settings for the memory extraction model.

    Returns:
        Configuration dictionary for Mem0

    """
    # Canonicalize once so Chroma path is independent of runtime cwd changes.
    resolved_store_root = store_root.expanduser().resolve()

    # Ensure storage directories exist
    chroma_path = mem0_chroma_path(resolved_store_root)
    chroma_path.mkdir(parents=True, exist_ok=True)
    # Mem0's history database keeps the text of changed and deleted memories, and the latest messages it adds to the
    # next extraction prompt under keys that do not name the requester, so each store root needs its own.
    history_dir = resolved_store_root / "mem0"
    history_dir.mkdir(exist_ok=True)
    resolved_embedder = resolve_embedder_settings(config, runtime_paths)
    embedder_provider = resolved_embedder.provider

    # Build embedder config from config.yaml
    embedder_provider_config: dict[str, Any] = {
        "model": resolved_embedder.model,
    }
    embedder_config: dict[str, Any] = {
        "provider": "huggingface" if embedder_provider == "sentence_transformers" else embedder_provider,
        "config": embedder_provider_config,
    }

    # Add provider-specific configuration
    if embedder_provider == "openai":
        embedder_provider_config["api_key"] = resolved_embedder.api_key
        embedder_provider_config["openai_base_url"] = resolved_embedder.host
        if resolved_embedder.dimensions is not None:
            embedder_provider_config["embedding_dims"] = resolved_embedder.dimensions
    elif embedder_provider == "ollama":
        embedder_provider_config["ollama_base_url"] = resolved_embedder.host

    return {
        "embedder": embedder_config,
        **({"llm": _mem0_llm_config(config, runtime_paths)} if needs_llm else {}),
        "vector_store": {
            "provider": "chroma",
            "config": {
                "collection_name": mem0_collection_name(config),
                "path": str(chroma_path),
            },
        },
        "history_db_path": str(history_dir / "history.db"),
    }


@dataclass
class _OwnedMem0Store:
    """One instance's databases, guarded against off-loop work surviving its cancelled await."""

    lock: threading.Lock
    owned: ExitStack = field(default_factory=ExitStack)
    retired: threading.Event = field(default_factory=threading.Event)

    def check_open(self) -> None:
        if self.retired.is_set():
            raise asyncio.CancelledError

    def guarded(self, call: Callable[..., _T]) -> Callable[..., _T]:
        def use_store(*args: object, **kwargs: object) -> _T:
            with self.lock:
                self.check_open()
                return call(*args, **kwargs)

        return use_store

    def build(self, config: dict, runtime_paths: RuntimePaths, *, needs_llm: bool) -> AsyncMemory:
        """Install and import optional dependencies and open the databases off the event loop."""
        ensure_optional_deps(["mem0ai"], "mem0", runtime_paths)
        ensure_optional_deps(["chromadb"], "chromadb", runtime_paths)
        if config["embedder"]["provider"] == "huggingface":
            ensure_sentence_transformers_dependencies(runtime_paths)
        # Enter before the store lock so an in-flight install cannot delay a database close.
        with optional_dependency_environment():
            self.check_open()
            return _mem0_memory_type(self, needs_llm=needs_llm).from_config(config)

    def close(self) -> None:
        with self.lock:
            self.owned.close()

    async def retire(self, storage_root: Path, *, cancelled: bool) -> None:
        # Retire before submitting close so even a queued worker cannot use the store after close wins the lock.
        self.retired.set()
        closing = asyncio.get_running_loop().run_in_executor(None, self.close)
        try:
            if not cancelled:
                await asyncio.shield(closing)
        except asyncio.CancelledError:
            cancelled = True
            raise
        finally:
            if cancelled:
                _track_retired_close(storage_root, closing)


def _track_retired_close(storage_root: Path, closing: asyncio.Future[None]) -> None:
    key = (closing.get_loop(), storage_root)
    pending = _RETIRED_CLOSES.setdefault(key, set())
    pending.add(closing)

    def finished(future: asyncio.Future[None]) -> None:
        pending.remove(future)
        if not pending:
            del _RETIRED_CLOSES[key]
        if not future.cancelled() and (error := future.exception()) is not None:
            logger.error("Closing a cancelled Mem0 store failed", error_type=type(error).__name__)

    closing.add_done_callback(finished, context=Context())


async def drain_retired_mem0_stores(storage_root: Path) -> None:
    """Wait for abandoned database closes on this loop before releasing the runtime's storage root."""
    if pending := _RETIRED_CLOSES.get((asyncio.get_running_loop(), storage_root)):
        await wait_for_future_until_complete(asyncio.gather(*pending, return_exceptions=True))


def _mem0_memory_type(store: _OwnedMem0Store, *, needs_llm: bool) -> type[AsyncMemory]:
    from mem0 import AsyncMemory  # noqa: PLC0415

    class LockedMemory(AsyncMemory):
        def __init__(self, config: Mem0MemoryConfig) -> None:
            from mem0.utils.factory import EmbedderFactory, LlmFactory  # noqa: PLC0415

            # A provider may block listing or downloading a model. Build both before admitting any database work.
            store.check_open()
            provider = config.embedder.provider
            try:
                with LOCAL_EMBEDDING_LOCK if provider == "huggingface" else nullcontext():
                    store.check_open()
                    embedder = EmbedderFactory.create(provider, config.embedder.config, config.vector_store.config)
            except Exception as exc:
                if provider != "ollama" or (failure := _ollama_failure(exc)) is None:
                    raise
                raise embedder_request_error(exc, failure) from exc
            store.check_open()
            llm = LlmFactory.create(config.llm.provider, config.llm.config) if needs_llm else _Mem0NoLLM()

            # Mem0's constructor calls both factories; give it the already built providers without revalidating names.
            EmbedderFactory.provider_to_class.setdefault(_MEM0_PREBUILT, f"{__name__}.{_reuse_mem0_embedder.__name__}")
            LlmFactory.register_provider(_MEM0_PREBUILT, f"{__name__}.{_reuse_mem0_llm.__name__}", _Mem0LLMSlot)
            storage_config = config.model_copy()
            storage_config.embedder = config.embedder.model_copy(
                update={"provider": _MEM0_PREBUILT, "config": {"model_kwargs": {"instance": embedder}}},
            )
            storage_config.llm = config.llm.model_copy(
                update={"provider": _MEM0_PREBUILT, "config": {"instance": llm}},
            )
            # Mem0's validator replaces the declared dict with a Chroma config model.
            vector_config: ChromaDbConfig = cast("Any", config.vector_store.config)
            path = Path(cast("str", vector_config.path))
            with store.lock:
                store.check_open()
                # Mem0 shares this client with its entity and telemetry stores; AsyncMemory.close() only closes history.
                vector_config.client = store.owned.enter_context(mem0_chroma_client(path))
                store.check_open()
                super().__init__(storage_config)
                store.owned.callback(self.close)
                self.config = config
                for name in ("search", "insert", "update", "delete", "get", "list", "col_info"):
                    setattr(self.vector_store, name, store.guarded(getattr(self.vector_store, name)))
                for name in ("get_last_messages", "save_messages", "add_history", "batch_add_history", "get_history"):
                    setattr(self.db, name, store.guarded(getattr(self.db, name)))

        @property
        def entity_store(self) -> SimpleNamespace:
            # Mem0 resolves methods on the event loop before sending them to a worker.
            # Defer the vendor's lazy collection creation to the guarded worker call as well.
            def operation(name: str) -> Callable[..., object]:
                def call(*args: object, **kwargs: object) -> object:
                    return getattr(super(LockedMemory, self).entity_store, name)(*args, **kwargs)

                return store.guarded(call)

            methods = ("search", "search_batch", "list", "insert", "update", "delete")
            return SimpleNamespace(**{name: operation(name) for name in methods})

    return LockedMemory


@asynccontextmanager
async def create_memory_instance(
    store_root: Path,
    config: Config,
    runtime_paths: RuntimePaths,
    *,
    needs_llm: bool = True,
) -> AsyncIterator[AsyncMemory]:
    """Open a Mem0 memory instance and release its owned databases at the end of the operation.

    Args:
        store_root: The root of one Mem0 store: an agent's state root or the team memory root
        config: Application configuration
        runtime_paths: Explicit runtime context for credential-backed provider settings.
        needs_llm: Enable the configured extraction model. Reads, deletes, and direct text edits do not need it.

    Yields:
        Configured AsyncMemory instance

    """
    require_embedder_allowed(config)
    if needs_llm:
        require_mem0_llm_allowed(config)
    health_recorder = capture_embedder_health_recorder(config)
    config_dict = _get_memory_config(store_root, config, runtime_paths, needs_llm=needs_llm)
    store_path = config_dict["vector_store"]["config"]["path"]
    store = _OwnedMem0Store(_STORE_LOCKS.setdefault(store_path, threading.Lock()))
    cancelled = False
    try:
        with timed_block("system_prompt_assembly.memory_search.mem0.async_memory_from_config"):
            memory = await asyncio.to_thread(store.build, config_dict, runtime_paths, needs_llm=needs_llm)
            if needs_llm:
                _configure_mem0_llm(memory, config)
            _configure_mem0_embedder(memory, config, runtime_paths, health_recorder)
            logger.info("created_memory_instance", path=store_path)
        yield memory
    except asyncio.CancelledError:
        cancelled = True
        raise
    finally:
        await store.retire(runtime_paths.storage_root, cancelled=cancelled)


def _configure_mem0_embedder(
    memory: AsyncMemory,
    config: Config,
    runtime_paths: RuntimePaths,
    health_recorder: EmbedderHealthRecorder,
) -> None:
    embedder_provider = config.memory.embedder.provider
    if embedder_provider == "openai":
        # Mem0's own OpenAI embedder indexes response.data[0] without validation
        # and can expose raw provider errors. Reuse MindRoom's strict boundary.
        from mindroom.embeddings.factory import create_configured_embedder  # noqa: PLC0415

        mem0_embedder = _Mem0StrictOpenAIEmbedder(
            create_configured_embedder(config, runtime_paths, health_recorder=health_recorder),
        )
    else:
        mem0_embedder = memory.embedding_model
    # Mem0's Ollama embedder fails through the Ollama SDK, and the embedders only Mem0 provides mostly use the OpenAI SDK;
    # MindRoom's strict embedder raises typed errors itself.
    classify = _ollama_embedder_error if embedder_provider == "ollama" else openai_embedder_error
    cast("Any", memory).embedding_model = _Mem0Embedder(mem0_embedder, classify)


def _configure_mem0_llm(memory: AsyncMemory, config: Config) -> None:
    memory_llm = config.memory.llm
    provider = memory_llm.provider if memory_llm else "ollama"
    llm_config = memory.llm.config
    if (
        provider in {"openai", "openrouter"}
        and llm_config.is_reasoning_model is None
        and openai_rejects_sampling_controls(str(llm_config.model))
    ):
        # Mem0 knows only a few GPT-5 IDs as reasoning models and sends every other model temperature, top_p, and a
        # token cap. GPT-5 and GPT-6 models, directly or through OpenRouter, reject max_tokens and most of them those
        # sampling values, and their max_completion_tokens cap would also count reasoning, so they get Mem0's
        # reasoning-model request instead, unless the config sets ``is_reasoning_model`` itself.
        llm_config.is_reasoning_model = True
    if provider == "anthropic":
        # Mem0 builds its own Claude client, whose key SDK 2 would send as a bearer; it goes in X-Api-Key as on the chat route.
        from mindroom.providers.anthropic.messages import send_key_as_x_api_key  # noqa: PLC0415

        client = cast("Any", memory.llm).client
        send_key_as_x_api_key(client, client.api_key)
    install_mem0_usage_capture(memory.llm, provider)
