"""Memory-related configuration models."""

from __future__ import annotations

from typing import Annotated, Any, Literal, Self

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, field_validator, model_validator

from mindroom.config.ai_policy import AITags  # noqa: TC001 - Pydantic needs the runtime type
from mindroom.config.legacy_fields import (
    RETIRED_AUTO_FLUSH_FIELDS,
    RETIRED_MEMORY_FIELDS,
    drop_retired_fields,
)
from mindroom.config.models import EmbedderConfig, normalize_api_key_setting
from mindroom.config.schema_hints import dashboard_hint
from mindroom.path_globs import validate_safe_relative_pattern
from mindroom.providers.names import normalized_provider_name
from mindroom.tool_system.plugin_identity import LOCAL_HOOK_PLUGIN_NAME

__all__ = [
    "AgentMemorySearchConfig",
    "MemoryAutoFlushConfig",
    "MemoryBackend",
    "MemoryConfig",
    "MemoryReader",
    "MemorySearchConfig",
    "validate_memory_recall",
]


def _validate_plugin_selector(selector: str) -> str:
    if selector == f"plugin:{LOCAL_HOOK_PLUGIN_NAME}":
        msg = f"{selector} is reserved for local hooks"
        raise ValueError(msg)
    return selector


MemoryBackend = (
    Literal["mem0", "file", "none"]
    | Annotated[
        str,
        Field(
            pattern=r"^plugin:[a-z0-9_-]+$",
            json_schema_extra={"not": {"const": f"plugin:{LOCAL_HOOK_PLUGIN_NAME}"}},
        ),
        AfterValidator(_validate_plugin_selector),
    ]
)
MemoryReader = Literal["file", "mem0", "knowledge_graph"]


def validate_memory_recall(backend: MemoryBackend, recall: list[MemoryReader] | None, path: str) -> None:
    """An explicit list can add readers, not select alternative memory storage."""
    if recall is None:
        return
    if backend.startswith("plugin:"):
        msg = f"{path} is not supported with a plugin memory backend"
        raise ValueError(msg)
    if len(set(recall)) != len(recall):
        msg = f"{path} cannot repeat a source"
        raise ValueError(msg)
    if set(recall) - {"knowledge_graph"} != ({backend} if backend != "none" else set()):
        msg = f"{path} must include the selected writer (if any) and no other memory backend"
        raise ValueError(msg)


_MemorySearchMode = Literal["keyword", "semantic"]

# Rerankers that passed the file-memory recall benchmark and are used when ``memory.search.rerank`` is unset.
_RERANK_BY_DEFAULT_PROVIDERS = frozenset({"openai_decisions", "typesafe"})

# The memory.embedder.config fields each provider other than openai, which reads them all, may set.
_EMBEDDER_FIELDS_BY_PROVIDER = {
    "ollama": frozenset({"model", "host"}),
    "sentence_transformers": frozenset({"model"}),
    "vertex_ai": frozenset({"model", "dimensions", "query_prefix", "document_prefix"}),
}
# Nothing reads dimensions for a huggingface or other Mem0-only embedder, but its Mem0 collection name includes it,
# so rejecting it would cut such a deployment off from its stored memories.
_MEM0_ONLY_EMBEDDER_FIELDS = frozenset({"model", "dimensions"})


def _sets_a_value(value: object) -> bool:
    """Return whether a config value sets anything: null and blank strings do not, matching credential resolution."""
    return bool(value.strip()) if isinstance(value, str) else value is not None


def _validate_memory_search_includes(value: list[str]) -> list[str]:
    """Validate include patterns stay inside the memory root."""
    normalized = [validate_safe_relative_pattern(pattern, field_name="memory.search.include") for pattern in value]
    if not normalized:
        msg = "memory.search.include must contain at least one pattern"
        raise ValueError(msg)
    return normalized


def _validate_memory_search_excludes(value: list[str]) -> list[str]:
    """Validate exclude patterns stay inside the memory root."""
    return [validate_safe_relative_pattern(pattern, field_name="memory.search.exclude") for pattern in value]


_MemorySearchIncludes = Annotated[list[str], AfterValidator(_validate_memory_search_includes)]
_MemorySearchExcludes = Annotated[list[str], AfterValidator(_validate_memory_search_excludes)]


class MemorySearchConfig(BaseModel):
    """Search behavior for file-backed memory."""

    model_config = ConfigDict(extra="forbid")

    mode: _MemorySearchMode = Field(
        default="keyword",
        description="Search mode for file-backed memory: keyword or semantic",
    )
    include: _MemorySearchIncludes = Field(
        default_factory=lambda: ["memory/**/*.md"],
        description="Root-relative glob patterns included in file-memory semantic search",
    )
    exclude: _MemorySearchExcludes = Field(
        default_factory=list,
        description="Root-relative glob patterns left out of file-memory semantic search after include filtering",
    )
    include_entrypoint: bool = Field(
        default=False,
        description="When true, include MEMORY.md in file-memory semantic search",
    )
    rerank: bool | None = Field(
        default=None,
        description=(
            "When true, semantic file-memory searches rerank their hits with the root reranker, and recall keeps "
            "only hits that score at least its threshold; unset reranks with an openai_decisions or typesafe reranker"
        ),
    )

    def uses_reranker(self, provider: str) -> bool:
        """Return whether semantic file-memory search uses the configured reranker."""
        return self.mode == "semantic" and (
            self.rerank if self.rerank is not None else provider in _RERANK_BY_DEFAULT_PROVIDERS
        )


class AgentMemorySearchConfig(BaseModel):
    """Optional per-agent override for file-backed memory search."""

    model_config = ConfigDict(extra="forbid")

    mode: _MemorySearchMode | None = Field(default=None, description="Per-agent memory search mode override")
    include: _MemorySearchIncludes | None = Field(
        default=None,
        description="Per-agent included memory-search glob patterns",
    )
    exclude: _MemorySearchExcludes | None = Field(
        default=None,
        description="Per-agent excluded memory-search glob patterns",
    )
    include_entrypoint: bool | None = Field(default=None, description="Per-agent MEMORY.md indexing override")
    rerank: bool | None = Field(default=None, description="Per-agent memory reranking override")


class _MemoryEmbedderConfig(BaseModel):
    """Memory embedder configuration."""

    model_config = ConfigDict(extra="forbid")

    tags: AITags = Field(default_factory=list, description="AI policy tags for this embedding backend")
    provider: str = Field(
        default="openai",
        description="Embedder provider (openai, ollama, huggingface, sentence_transformers, vertex_ai, etc)",
    )
    config: EmbedderConfig = Field(default_factory=EmbedderConfig, description="Provider-specific config")

    @field_validator("provider")
    @classmethod
    def _canonical_provider(cls, value: str) -> str:
        """Spell the provider as every embedder consumer compares it, so `OpenAI` selects openai."""
        return normalized_provider_name(value)

    @model_validator(mode="after")
    def _reject_fields_the_provider_never_reads(self) -> Self:
        """Reject a set field that the provider never reads, except a Mem0-only provider's dimensions."""
        if self.provider == "openai":
            return self
        accepted = _EMBEDDER_FIELDS_BY_PROVIDER.get(self.provider, _MEM0_ONLY_EMBEDDER_FIELDS)
        ignored = [
            f"memory.embedder.config.{name}"
            for name, value in self.config
            if name not in accepted and _sets_a_value(value)
        ]
        if ignored:
            listed = ignored[0] if len(ignored) == 1 else f"{', '.join(ignored[:-1])} and {ignored[-1]}"
            verb, pronoun = ("does", "it") if len(ignored) == 1 else ("do", "them")
            msg = f"{listed} {verb} not apply to the {self.provider} provider; remove {pronoun}"
            raise ValueError(msg)
        return self


class _MemoryLLMConfig(BaseModel):
    """Memory LLM configuration."""

    model_config = ConfigDict(extra="forbid")

    tags: AITags = Field(default_factory=list, description="AI policy tags for this memory extraction model")
    provider: str = Field(default="ollama", description="LLM provider (ollama, openai, openrouter, anthropic)")
    config: dict[str, Any] = Field(
        default_factory=dict,
        description="Provider-specific LLM config; may include credentials",
        json_schema_extra=dashboard_hint(secret=True),
    )

    @property
    def uses_shared_provider_key(self) -> bool:
        """Whether MindRoom supplies the provider's shared credential to Mem0."""
        return self.provider in {"openai", "openrouter", "anthropic"}

    @field_validator("provider")
    @classmethod
    def _canonical_provider(cls, value: str) -> str:
        """Spell the provider as Mem0 and every memory LLM consumer compare it, so `OpenRouter` selects openrouter."""
        return normalized_provider_name(value)

    @field_validator("config")
    @classmethod
    def _normalize_api_key(cls, value: dict[str, Any]) -> dict[str, Any]:
        """Trim ``api_key`` like model keys so a blank one counts as unset."""
        return normalize_api_key_setting(value, "memory.llm.config.api_key")


class _MemoryAutoFlushBatchConfig(BaseModel):
    """Batching controls for background memory auto-flush."""

    model_config = ConfigDict(extra="forbid")

    max_sessions_per_cycle: int = Field(
        default=10,
        ge=1,
        description="Maximum conversations flushed in one auto-flush pass, across all agents",
    )
    max_sessions_per_agent_per_cycle: int = Field(
        default=3,
        ge=1,
        description="Maximum conversations of one agent or private instance flushed in one auto-flush pass",
    )


class _MemoryAutoFlushContextConfig(BaseModel):
    """Existing-memory context limits injected into extraction runs."""

    model_config = ConfigDict(extra="forbid")

    memory_snippets: int = Field(
        default=5,
        ge=0,
        description="Maximum number of MEMORY.md snippets included for extraction dedupe context",
    )
    snippet_max_chars: int = Field(
        default=400,
        ge=1,
        description="Maximum characters per included memory snippet",
    )


class _MemoryAutoFlushExtractorConfig(BaseModel):
    """Extraction limits for one background memory flush job."""

    model_config = ConfigDict(extra="forbid")

    model: str | None = Field(
        default=None,
        description="Model config that runs extraction instead of the agent's own model",
        json_schema_extra=dashboard_hint(reference="model"),
    )
    no_reply_token: str = Field(
        default="NO_REPLY",
        description="Token indicating no durable memory should be written",
    )
    max_messages_per_flush: int = Field(
        default=20,
        ge=1,
        description="Maximum new messages read by one extraction job; a longer backlog is read over later passes",
    )
    max_chars_per_flush: int = Field(
        default=12000,
        ge=1,
        description="Maximum message characters read by one extraction job",
    )
    max_extraction_seconds: int = Field(
        default=30,
        ge=1,
        description="Timeout for one extraction job before retrying in a later pass",
    )
    include_memory_context: _MemoryAutoFlushContextConfig = Field(
        default_factory=_MemoryAutoFlushContextConfig,
        description="Bounds for existing memory context included during extraction",
    )


class MemoryAutoFlushConfig(BaseModel):
    """Background memory auto-flush configuration."""

    model_config = ConfigDict(extra="forbid")

    @model_validator(mode="before")
    @classmethod
    def drop_retired_auto_flush_fields(cls, data: object) -> object:
        """Drop the retired dirty-queue fields older dashboards saved, before unknown keys are rejected."""
        return drop_retired_fields(data, RETIRED_AUTO_FLUSH_FIELDS)

    enabled: bool = Field(default=False, description="Enable background file-memory auto-flush worker")
    flush_interval_seconds: int = Field(
        default=300,
        ge=5,
        description="Time between auto-flush passes",
    )
    idle_seconds: int = Field(
        default=120,
        ge=0,
        description="How long a conversation must be quiet before its new turns are flushed",
    )
    stale_ttl_seconds: int = Field(
        default=86400,
        ge=60,
        description="Give up on turns whose flush has kept failing for this long",
    )
    retry_cooldown_seconds: int = Field(
        default=30,
        ge=1,
        description="Cooldown before retrying a failed flush",
    )
    max_retry_cooldown_seconds: int = Field(
        default=300,
        ge=1,
        description="Upper bound for retry cooldown backoff",
    )
    batch: _MemoryAutoFlushBatchConfig = Field(
        default_factory=_MemoryAutoFlushBatchConfig,
        description="Batch sizing controls for each auto-flush cycle",
    )
    extractor: _MemoryAutoFlushExtractorConfig = Field(
        default_factory=_MemoryAutoFlushExtractorConfig,
        description="Extraction-window and timeout controls for auto-flush",
    )


class MemoryConfig(BaseModel):
    """Memory system configuration."""

    model_config = ConfigDict(extra="forbid")

    @model_validator(mode="before")
    @classmethod
    def normalize_shorthand(cls, data: object) -> object:
        """Normalize memory: none shorthand into the structured config shape, without retired fields."""
        if data == "none":
            return {"backend": "none"}
        return drop_retired_fields(data, RETIRED_MEMORY_FIELDS)

    backend: MemoryBackend = Field(
        default="mem0",
        description=(
            "Memory writer: 'mem0' (vector memory), 'file' (markdown memory files), 'none' (no writer), "
            "or 'plugin:<name>' (enabled memory plugin)"
        ),
    )
    recall: list[MemoryReader] | None = Field(
        default=None,
        description=(
            "Ordered automatic recall sources; defaults to the writer. An explicit list includes the built-in writer "
            "if present and can add 'knowledge_graph' for graph-enabled agents; not supported with a plugin writer"
        ),
    )
    embedder: _MemoryEmbedderConfig = Field(
        default_factory=_MemoryEmbedderConfig,
        description="Embedder configuration for memory",
    )
    llm: _MemoryLLMConfig | None = Field(default=None, description="LLM configuration for memory")
    search: MemorySearchConfig = Field(
        default_factory=MemorySearchConfig,
        description="Search behavior for file-backed memory",
    )
    auto_flush: MemoryAutoFlushConfig = Field(
        default_factory=MemoryAutoFlushConfig,
        description="Background auto-flush behavior for file-backed memory",
    )
