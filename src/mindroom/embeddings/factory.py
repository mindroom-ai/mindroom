"""Embedder construction shared by knowledge and memory semantic indexes."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING

from mindroom.ai_policy import allowed_tags, require_embedder_allowed
from mindroom.constants import runtime_env_path
from mindroom.credentials.environment import get_secret_from_env
from mindroom.credentials.sync import get_embedder_api_key, get_ollama_api_key, get_ollama_host, get_openai_base_url
from mindroom.embeddings.errors import EmbedderRequestError
from mindroom.embeddings.health_state import INERT_EMBEDDER_HEALTH_RECORDER, capture_embedder_health_recorder
from mindroom.embeddings.sentence_transformers_embedder import create_sentence_transformers_embedder
from mindroom.embeddings.signatures import effective_knowledge_embedder_signature
from mindroom.model_defaults import OPENAI_EMBEDDING_DIMENSIONS
from mindroom.providers.google_adc import load_google_application_credentials

if TYPE_CHECKING:
    from collections.abc import Callable

    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.embeddings.base import Embedder
    from mindroom.embeddings.health_state import EmbedderHealthRecorder

__all__ = [
    "UNSUPPORTED_EMBEDDER_PROVIDER_DETAIL",
    "PreparedRecallEmbedder",
    "create_configured_embedder",
    "embedder_client_signature",
    "prepare_recall_embedder",
    "resolve_embedder_settings",
]

UNSUPPORTED_EMBEDDER_PROVIDER_DETAIL = (
    "Unsupported memory.embedder.provider. Choose a supported embedding provider, such as openai."
)


@dataclass(frozen=True, slots=True)
class _ResolvedEmbedderSettings:
    """Credential-resolved settings for one semantic embedder client."""

    provider: str
    model: str
    host: str | None
    dimensions: int | None
    query_prefix: str | None = None
    document_prefix: str | None = None
    api_key: str | None = field(default=None, repr=False)

    @property
    def client_signature(self) -> str:
        """Return the internal cache identity, which includes the credential."""
        payload = json.dumps(
            {
                "provider": self.provider,
                "model": self.model,
                "host": self.host,
                "dimensions": self.dimensions,
                "query_prefix": self.query_prefix,
                "document_prefix": self.document_prefix,
                "api_key": self.api_key,
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        return hashlib.sha256(payload.encode()).hexdigest()


def resolve_embedder_settings(
    config: Config,
    runtime_paths: RuntimePaths,
    *,
    explicit_destination: bool = False,
    vector_memory: bool = False,
) -> _ResolvedEmbedderSettings:
    """Resolve provider settings and credentials through one runtime boundary."""
    provider = config.memory.embedder.provider
    embedder_config = config.memory.embedder.config
    if provider == "openai":
        host = embedder_config.host
        if host is None:
            host = (
                get_secret_from_env("OPENAI_BASE_URL", runtime_paths=runtime_paths)
                if explicit_destination
                else get_openai_base_url(runtime_paths)
            )
        return _ResolvedEmbedderSettings(
            provider=provider,
            model=embedder_config.model,
            host=host,
            dimensions=embedder_config.dimensions,
            query_prefix=embedder_config.query_prefix,
            document_prefix=embedder_config.document_prefix,
            api_key=get_embedder_api_key(
                runtime_paths,
                explicit_api_key=embedder_config.api_key,
                credentials_service=embedder_config.credentials_service,
                explicit_only=explicit_destination,
            ),
        )
    if provider == "ollama":
        return _ResolvedEmbedderSettings(
            provider=provider,
            model=embedder_config.model,
            host=get_ollama_host(runtime_paths=runtime_paths, configured_host=embedder_config.host, saved_first=True),
            dimensions=None,
            api_key=None if vector_memory else get_ollama_api_key(runtime_paths),
        )
    if provider == "vertex_ai":
        return _ResolvedEmbedderSettings(
            provider=provider,
            model=embedder_config.model,
            host=None,
            dimensions=embedder_config.dimensions,
            query_prefix=embedder_config.query_prefix,
            document_prefix=embedder_config.document_prefix,
        )
    return _ResolvedEmbedderSettings(
        provider=provider,
        model=embedder_config.model,
        host=None,
        dimensions=embedder_config.dimensions,
    )


def create_configured_embedder(
    config: Config,
    runtime_paths: RuntimePaths,
    *,
    health_recorder: EmbedderHealthRecorder | None = None,
    caller_retries: bool = False,
    vector_memory: bool = False,
    before_memory_request: Callable[[], None] | None = None,
) -> Embedder:
    """Create the configured embedding provider used for semantic indexes.

    ``caller_retries`` turns off the OpenAI embedder's own retries for a caller that retries failed requests itself, as
    a knowledge refresh does, so its classified failures alone decide what is sent again. Vector memory retries each
    transiently failed batch above its live policy check. Other callers keep SDK retries; the knowledge graph retries
    only a whole episode minutes later. The Vertex AI embedder keeps its retries for every caller: it sends one request per text, and a refresh
    retries a whole file. The Ollama and local embedders do not retry on their own.
    """
    require_embedder_allowed(config)
    health_recorder = health_recorder or capture_embedder_health_recorder(config)
    settings = resolve_embedder_settings(config, runtime_paths, vector_memory=vector_memory)

    if settings.provider == "openai":
        return _create_openai_embedder(
            settings,
            health_recorder=health_recorder,
            caller_retries=caller_retries or vector_memory,
            before_memory_request=before_memory_request,
        )

    # Provider SDK modules are imported at first construction so only the configured provider's SDK loads (#1436).
    if settings.provider == "ollama":
        from mindroom.embeddings.ollama_embedder import OllamaEmbedder  # noqa: PLC0415

        # The resolver always resolves an Ollama host, as it does an OpenAI endpoint.
        assert settings.host is not None
        return OllamaEmbedder(
            model=settings.model,
            host=settings.host,
            api_key=settings.api_key,
            before_memory_request=before_memory_request,
            sends_batches=vector_memory,
        )

    if settings.provider == "vertex_ai":
        from mindroom.embeddings.vertex_ai_embedder import VertexAIEmbedder  # noqa: PLC0415

        credentials_path = runtime_env_path(runtime_paths, "GOOGLE_APPLICATION_CREDENTIALS")
        # Without the variable, google-genai finds Application Default Credentials, such as Workload Identity, and
        # their project itself.
        credentials = load_google_application_credentials(str(credentials_path)) if credentials_path else None
        return VertexAIEmbedder(
            model=settings.model,
            health_recorder=health_recorder,
            # A service account key names its own project; user credentials name none.
            project=get_secret_from_env("GOOGLE_CLOUD_PROJECT", runtime_paths=runtime_paths)
            or getattr(credentials, "project_id", None),
            # Gemini embedding models serve at global. A location also keeps google-genai from signing requests with
            # a Gemini API key from the environment instead of these credentials.
            location=get_secret_from_env("GOOGLE_CLOUD_LOCATION", runtime_paths=runtime_paths) or "global",
            credentials=credentials,
            dimensions=settings.dimensions,
            query_prefix=settings.query_prefix,
            document_prefix=settings.document_prefix,
        )

    if settings.provider == "sentence_transformers" or (vector_memory and settings.provider == "huggingface"):
        return create_sentence_transformers_embedder(runtime_paths, settings.model, unprompted=vector_memory)

    if vector_memory:
        raise EmbedderRequestError(UNSUPPORTED_EMBEDDER_PROVIDER_DETAIL)
    raise ValueError(UNSUPPORTED_EMBEDDER_PROVIDER_DETAIL)


def _create_openai_embedder(
    settings: _ResolvedEmbedderSettings,
    *,
    health_recorder: EmbedderHealthRecorder,
    caller_retries: bool = False,
    pinned_destination: bool = False,
    before_memory_request: Callable[[], None] | None = None,
) -> Embedder:
    from mindroom.embeddings.openai_embedder import OpenAIEmbedder  # noqa: PLC0415

    return OpenAIEmbedder(
        model=settings.model,
        api_key=settings.api_key,
        base_url=settings.host,
        dimensions=settings.dimensions,
        query_prefix=settings.query_prefix,
        document_prefix=settings.document_prefix,
        max_retries=0 if caller_retries else None,
        health_recorder=health_recorder,
        pinned_destination=pinned_destination,
        before_memory_request=before_memory_request,
    )


@dataclass(frozen=True, slots=True)
class PreparedRecallEmbedder:
    """Credential-free public identity and a private, deferred client bound to the same resolution."""

    provider: str
    model: str
    dimensions: int | None
    tags: tuple[str, ...]
    signature: str
    _settings: _ResolvedEmbedderSettings = field(repr=False)

    def create_embedder(self) -> Embedder:
        """Construct the embedder without consulting runtime settings again."""
        return _create_openai_embedder(
            self._settings,
            health_recorder=INERT_EMBEDDER_HEALTH_RECORDER,
            pinned_destination=True,
        )


def _recall_base_url(host: str) -> str | None:
    import httpx2  # noqa: PLC0415 - Keep the HTTP client out of slim CLI imports.

    try:
        url = httpx2.URL(host)
    except (httpx2.InvalidURL, ValueError):
        return None
    if url.scheme not in {"https", "http"} or not url.host or url.userinfo or "?" in host or "#" in host:
        return None
    base = str(url)
    return base if base.endswith("/") else f"{base}/"


def prepare_recall_embedder(config: Config, runtime_paths: RuntimePaths) -> PreparedRecallEmbedder | None:
    """Inspect the permitted explicit OpenAI-compatible destination without initializing a client."""
    require_embedder_allowed(config)
    embedder = config.memory.embedder
    if embedder.provider != "openai" or "model" not in embedder.config.model_fields_set:
        return None
    settings = resolve_embedder_settings(config, runtime_paths, explicit_destination=True)
    host = _recall_base_url(settings.host) if settings.host else None
    if host is None or not settings.model.strip() or (embedder.config.credentials_service and not settings.api_key):
        return None

    settings = replace(settings, host=host)
    tags = tuple(sorted(embedder.tags))
    accepted = allowed_tags(config.ai_policy, "embedding")
    dimensions = settings.dimensions or OPENAI_EMBEDDING_DIMENSIONS.get(settings.model)
    identity = effective_knowledge_embedder_signature(
        settings.provider,
        settings.model,
        host=host,
        dimensions=settings.dimensions,
        query_prefix=settings.query_prefix,
        document_prefix=settings.document_prefix,
    )
    # Keep exact settings as well as the effective vector identity (e.g. explicit versus default dimensions).
    payload = (
        "recall-v1",
        identity,
        settings.model,
        settings.dimensions,
        settings.query_prefix,
        settings.document_prefix,
        tags,
        None if accepted is None else sorted(accepted),
    )
    signature = hashlib.sha256(json.dumps(payload, separators=(",", ":")).encode()).hexdigest()
    return PreparedRecallEmbedder(settings.provider, settings.model, dimensions, tags, signature, settings)


def embedder_client_signature(config: Config, runtime_paths: RuntimePaths) -> str:
    """Fingerprint the runtime client and its embedding permissions without exposing credentials."""
    accepted = allowed_tags(config.ai_policy, "embedding", include_active_scope=False)
    payload = (
        resolve_embedder_settings(config, runtime_paths).client_signature,
        sorted(config.memory.embedder.tags),
        None if accepted is None else sorted(accepted),
    )
    return hashlib.sha256(json.dumps(payload).encode()).hexdigest()
