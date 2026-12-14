"""Knowledge base configuration models."""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationInfo, field_validator, model_validator

from mindroom.config.ai_policy import AITags  # noqa: TC001 - Pydantic needs the runtime type
from mindroom.config.judgment import OpenAIDecisionsJudgmentConfig, TypeSafeJudgmentConfig
from mindroom.config.schema_hints import dashboard_hint
from mindroom.config.validation import CredentialServiceName  # noqa: TC001
from mindroom.path_globs import validate_safe_relative_pattern

__all__ = [
    "KnowledgeBaseConfig",
    "KnowledgeBaseMode",
    "KnowledgeGitConfig",
    "KnowledgeRerankerConfig",
    "ProbabilityRerankerConfig",
    "RerankerConfig",
]

KnowledgeBaseMode = Literal["semantic", "files"]


def _validate_relative_patterns(value: list[str], *, field_name: str) -> list[str]:
    return [validate_safe_relative_pattern(pattern, field_name=field_name) for pattern in value]


class KnowledgeRerankerConfig(BaseModel):
    """Reranker that reorders search results by how well each one answers the query."""

    # The dashboard names this variant by its title, since its provider is one of several.
    model_config = ConfigDict(extra="forbid", title="Cohere, Sentence Transformers or Vertex AI")

    tags: AITags = Field(default_factory=list, description="AI policy tags for this reranker")
    provider: Literal["cohere", "sentence_transformers", "vertex_ai"] = Field(
        description=(
            "'cohere' calls a Cohere-compatible rerank API (Cohere, Jina, vLLM, Infinity); "
            "'sentence_transformers' runs a cross-encoder locally; "
            "'vertex_ai' calls Google's Vertex AI ranking API with Application Default Credentials"
        ),
    )
    model: str = Field(
        description=(
            "Rerank model, such as 'rerank-v5.0-pro', 'BAAI/bge-reranker-v2-m3' or 'semantic-ranker-default@latest'"
        ),
    )
    url: str | None = Field(
        default=None,
        description="Rerank endpoint for the 'cohere' provider; defaults to https://api.cohere.com/v2/rerank",
    )
    api_key: str | None = Field(
        default=None,
        description="API key for the 'cohere' provider; above credentials_service",
        json_schema_extra=dashboard_hint(secret=True),
    )
    credentials_service: CredentialServiceName | None = Field(
        default=None,
        description="Credential service holding the 'cohere' provider's API key; defaults to 'cohere'",
    )
    threshold: float = Field(
        default=0.5,
        ge=0.0,
        le=1.0,
        allow_inf_nan=False,
        description="Minimum score, from 0 to 1, of a memory recalled without being asked for (memory.search.rerank)",
    )


#: A judgment reranker's recall threshold: 0.3, the value the recall benchmark picked.
_RecallThreshold = Annotated[
    float,
    Field(
        ge=0.0,
        le=1.0,
        allow_inf_nan=False,
        description=(
            "Minimum probability, from 0 to 1, of a memory recalled without being asked for; "
            "0.3 is the value the recall benchmark picked"
        ),
    ),
]


class _TypeSafeRerankerConfig(TypeSafeJudgmentConfig):
    """System One as the reranker: one probability per candidate, and recall keeps those at its threshold."""

    threshold: _RecallThreshold = 0.3


class _OpenAIDecisionsRerankerConfig(OpenAIDecisionsJudgmentConfig):
    """OpenAI Decisions as the reranker: one probability per candidate, and recall keeps those at its threshold."""

    threshold: _RecallThreshold = 0.3


type ProbabilityRerankerConfig = _TypeSafeRerankerConfig | _OpenAIDecisionsRerankerConfig


#: A judgment provider scores each candidate with its probability. The reranker has its own recall threshold.
type RerankerConfig = Annotated[
    KnowledgeRerankerConfig | _TypeSafeRerankerConfig | _OpenAIDecisionsRerankerConfig,
    Field(discriminator="provider"),
]


class KnowledgeGitConfig(BaseModel):
    """Git repository synchronization settings for a knowledge base."""

    model_config = ConfigDict(extra="forbid")

    repo_url: str = Field(
        description="Git repository URL used as the knowledge source; may embed HTTPS credentials",
        json_schema_extra=dashboard_hint(secret=True),
    )
    branch: str = Field(default="main", description="Git branch to track")
    poll_interval_seconds: int = Field(
        default=300,
        ge=5,
        description="How often to schedule a background refresh for a Git-backed knowledge base",
    )
    credentials_service: str | None = Field(
        default=None,
        description="Optional CredentialsManager service name used for private HTTPS repos",
    )
    lfs: bool = Field(
        default=False,
        description="Enable Git LFS support for repositories that require large-file downloads",
    )
    sync_timeout_seconds: int = Field(
        default=3600,
        ge=5,
        description="Maximum time allowed for one Git sync command before it is aborted",
    )
    skip_hidden: bool = Field(
        default=True,
        description="Skip hidden files/folders (paths with components starting with '.') during indexing",
    )
    include_patterns: list[str] = Field(
        default_factory=list,
        description="Optional root-anchored glob patterns to include (e.g. 'content/post/*/index.md')",
    )
    exclude_patterns: list[str] = Field(
        default_factory=list,
        description="Optional root-anchored glob patterns to exclude after include filtering",
    )

    @field_validator("include_patterns", "exclude_patterns")
    @classmethod
    def validate_include_patterns(cls, value: list[str], info: ValidationInfo) -> list[str]:
        """Validate include and exclude patterns stay inside the knowledge root."""
        return _validate_relative_patterns(value, field_name=f"knowledge_bases.git.{info.field_name}")


class KnowledgeBaseConfig(BaseModel):
    """Knowledge base configuration."""

    model_config = ConfigDict(extra="forbid")

    mode: KnowledgeBaseMode = Field(
        default="semantic",
        description=(
            "Knowledge access mode. 'semantic' builds an embedding-backed search index; "
            "'files' skips embeddings and exposes source files for agentic file-tool search."
        ),
    )
    description: str = Field(
        default="",
        description="Short description of what this knowledge base contains, shown to agents in knowledge-search tool metadata",
    )
    path: str = Field(default="./knowledge_docs", description="Path to knowledge documents folder")
    watch: bool = Field(
        default=True,
        description="When true, shared local folders watch filesystem changes and schedule background published-index refresh without blocking reads; when false, direct external file edits require explicit reindex or dashboard/API mutations unless poll_interval_seconds is set",
    )
    poll_interval_seconds: int | None = Field(
        default=None,
        ge=5,
        description=(
            "How often to schedule a background refresh for a local knowledge folder that another host writes to, "
            "such as an NFS share, where filesystem watching never sees the writes; "
            "unset means no polling; only for semantic mode, and Git-backed bases use git.poll_interval_seconds instead"
        ),
    )
    require_content_before_publish: bool = Field(
        default=False,
        description="Keep a cold semantic index initializing until at least one managed source file exists",
    )
    chunk_size: int = Field(
        default=5000,
        ge=128,
        description="Maximum number of characters per indexed chunk for text-like knowledge files",
    )
    chunk_overlap: int = Field(
        default=0,
        ge=0,
        description="Number of overlapping characters between adjacent chunks",
    )
    chunk_context_model: str | None = Field(
        default=None,
        description=(
            "Model that writes a short context for each chunk of a multi-chunk file before it is indexed "
            "(contextual retrieval); costs one model call per chunk of each changed file"
        ),
        json_schema_extra=dashboard_hint(reference="model"),
    )
    chunk_strategy: Literal["fixed", "memory_entries"] = Field(
        default="fixed",
        description=(
            "How text-like files are split into chunks: fixed splits at chunk_size characters, "
            "memory_entries makes each memory entry or Markdown section its own chunk of at most chunk_size characters"
        ),
    )
    include_extensions: list[str] | None = Field(
        default=None,
        description="Optional file extensions to index instead of the default text-like set, for example ['.md', '.py']",
    )
    extra_extensions: list[str] = Field(
        default_factory=list,
        description=(
            "Optional file extensions to index in addition to the default text-like set, "
            "for example ['.pdf', '.docx']; the matching reader package must be installed"
        ),
    )
    exclude_extensions: list[str] = Field(
        default_factory=list,
        description="Optional file extensions to exclude from indexing after include filtering",
    )
    include_patterns: list[str] = Field(
        default_factory=list,
        description="Optional root-anchored glob patterns to include before extension filtering",
    )
    exclude_patterns: list[str] = Field(
        default_factory=list,
        description="Optional root-anchored glob patterns to exclude after include filtering",
    )
    skip_hidden: bool = Field(
        default=True,
        description=(
            "Skip hidden files/folders (paths with components starting with '.') during indexing; "
            "writers that update knowledge folders in place use dot-prefixed temp files. "
            "Git-backed bases ignore this field and use git.skip_hidden instead"
        ),
    )
    git: KnowledgeGitConfig | None = Field(
        default=None,
        description="Optional Git sync configuration for this knowledge base",
    )

    @field_validator("include_patterns", "exclude_patterns")
    @classmethod
    def validate_include_patterns(cls, value: list[str], info: ValidationInfo) -> list[str]:
        """Validate include and exclude patterns stay inside the knowledge root."""
        return _validate_relative_patterns(value, field_name=f"knowledge_bases.{info.field_name}")

    @field_validator("include_extensions", "extra_extensions", "exclude_extensions")
    @classmethod
    def normalize_extensions(cls, value: list[str] | None) -> list[str] | None:
        """Normalize configured extensions to lowercase dotted suffixes."""
        if value is None:
            return None
        normalized: list[str] = []
        for extension in value:
            stripped = extension.strip().lower()
            if not stripped:
                continue
            normalized.append(stripped if stripped.startswith(".") else f".{stripped}")
        return normalized

    @model_validator(mode="after")
    def validate_chunking(self) -> KnowledgeBaseConfig:
        """Ensure chunk overlap is always smaller than chunk size."""
        if self.chunk_overlap >= self.chunk_size:
            msg = "chunk_overlap must be smaller than chunk_size"
            raise ValueError(msg)
        return self

    @property
    def effective_poll_interval_seconds(self) -> int | None:
        """Return how often this base is polled in the background, or None when it is not polled."""
        return self.poll_interval_seconds if self.git is None else self.git.poll_interval_seconds

    @model_validator(mode="after")
    def validate_poll_interval_is_local(self) -> KnowledgeBaseConfig:
        """Reject the local poll interval on Git-backed bases, which have their own, and on files-mode bases, which have no index."""
        if self.poll_interval_seconds is None:
            return self
        if self.git is not None:
            msg = "poll_interval_seconds applies to local knowledge bases; use git.poll_interval_seconds for Git-backed bases"
            raise ValueError(msg)
        if self.mode == "files":
            msg = "poll_interval_seconds applies to semantic local knowledge bases"
            raise ValueError(msg)
        return self
