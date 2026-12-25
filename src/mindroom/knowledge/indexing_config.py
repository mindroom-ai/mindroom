"""Indexing settings and storage-key identity for knowledge indexes.

The values produced here are persisted in index metadata and embedded in
on-disk storage paths and collection names, so they must stay byte-identical
across refactors.
"""

from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass, fields, replace
from typing import TYPE_CHECKING, Any, cast

from mindroom.embeddings.signatures import effective_knowledge_embedder_signature
from mindroom.knowledge.legacy_metadata import normalize_legacy_indexing_settings
from mindroom.knowledge.memory_entries import MEMORY_ENTRIES_STRATEGY_ID
from mindroom.knowledge.redaction import credential_free_url_identity

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping
    from pathlib import Path

    from mindroom.config.knowledge import KnowledgeBaseMode
    from mindroom.config.main import Config

__all__ = [
    "IndexingSettings",
    "indexing_settings_key",
    "knowledge_git_dir",
    "published_index_settings_compatible",
    "storage_key_for_base",
]

_INDEXING_MODES: set[str] = {"semantic", "files"}
#: Storage format semantic indexes are written in; a change rebuilds every semantic index.
_VECTOR_STORE_FORMAT = "sqlite-1"
#: Settings that stored metadata may lack; ``normalize_legacy_indexing_settings`` fills each of them.
_OPTIONAL_METADATA_KEYS = {
    "include_patterns",
    "exclude_patterns",
    "extra_extensions",
    "skip_hidden",
    "require_content_before_publish",
    "vector_store",
    "chunk_context_model",
    "chunk_strategy",
}


@dataclass(frozen=True)
class IndexingSettings:
    """Typed schema for settings that determine knowledge index compatibility."""

    base_id: str
    storage_root: str
    knowledge_path: str
    mode: KnowledgeBaseMode
    embedder_provider: str
    embedder_model: str
    embedder_host: str
    embedder_dimensions: str
    chunk_size: str
    chunk_overlap: str
    repo_identity: str
    git_branch: str
    git_lfs: str
    git_skip_hidden: str
    git_include_patterns: str
    git_exclude_patterns: str
    include_patterns: str
    exclude_patterns: str
    include_extensions: str
    exclude_extensions: str
    extra_extensions: str = ""
    #: Effective hidden-path filtering for non-Git bases; "" for Git bases,
    #: whose filtering is already identified by git_skip_hidden. Optional in
    #: persisted metadata so pre-existing indexes (built while hidden paths
    #: were still indexed) parse but are no longer compatible.
    skip_hidden: str = ""
    #: Runtime file-memory bases use this to invalidate cold empty indexes
    #: created before content-aware publication existed. False stays empty so
    #: ordinary authored knowledge indexes retain their existing identity.
    require_content_before_publish: str = ""
    #: Storage format of a semantic index's vectors; "" for indexes Chroma held, which the owned store cannot read.
    vector_store: str = ""
    #: Model that writes each chunk's context before indexing; "" when chunks are indexed as read.
    chunk_context_model: str = ""
    #: How text files are split into chunks; "" for fixed-size chunks.
    chunk_strategy: str = ""

    @classmethod
    def from_metadata(cls, settings: Mapping[str, str]) -> IndexingSettings | None:
        """Build typed settings from the persisted JSON object."""
        known_keys = {field.name for field in fields(cls)}
        required_keys = known_keys - _OPTIONAL_METADATA_KEYS
        if not required_keys.issubset(settings) or set(settings) - known_keys:
            return None
        if settings["mode"] not in _INDEXING_MODES:
            return None
        normalized = normalize_legacy_indexing_settings(settings, empty_filter_key=_EMPTY_FILTER_KEY)
        return cls(**cast("dict[str, Any]", normalized))

    def to_metadata(self) -> dict[str, str]:
        """Return the JSON object persisted in index metadata."""
        return asdict(self)


def published_index_settings_compatible(
    published_settings: IndexingSettings,
    current_settings: IndexingSettings,
) -> bool:
    """Return whether a published index can be queried under the current config.

    An index stays searchable when only the chunk size, overlap, strategy or context model changed.
    Any other difference makes it unusable.
    """
    published_with_current_chunking = replace(
        published_settings,
        chunk_size=current_settings.chunk_size,
        chunk_overlap=current_settings.chunk_overlap,
        chunk_context_model=current_settings.chunk_context_model,
        chunk_strategy=current_settings.chunk_strategy,
    )
    return published_with_current_chunking == current_settings


def _safe_identifier(value: str) -> str:
    sanitized = "".join(char if char.isalnum() or char in {"_", "-"} else "_" for char in value)
    return sanitized or "default"


def storage_key_for_base(base_id: str, knowledge_path: Path) -> str:
    """Return the persisted storage-directory key for one knowledge base binding.

    ``knowledge_path`` is the binding's already-canonical path and is hashed as given: resolving it again would follow
    a link swapped onto it since.
    """
    digest_source = f"{base_id}:{knowledge_path}"
    digest = hashlib.sha256(digest_source.encode("utf-8")).hexdigest()[:8]
    return f"{_safe_identifier(base_id)}_{digest}"


#: Primary-owned directory holding the Git directory of every Git-backed base.
#: It sits beside the ``agents/`` and private-instance state roots that workers
#: mount, never inside one, because a Git directory chooses the programs Git runs.
_KNOWLEDGE_GIT_DIRNAME = "knowledge_git"


def knowledge_git_dir(storage_root: Path, knowledge_path: Path) -> Path:
    """Return the MindRoom-owned Git directory behind one knowledge checkout.

    Keyed by the resolved checkout path rather than by base: bases that share a
    folder share its worktree and source lock, so they share one repository.
    Changing a base's path therefore starts a new repository, and the old one
    is left behind holding repository content but no credentials.
    """
    resolved = knowledge_path.resolve()
    digest = hashlib.sha256(str(resolved).encode("utf-8")).hexdigest()[:16]
    return storage_root.resolve() / _KNOWLEDGE_GIT_DIRNAME / f"{_safe_identifier(resolved.name)}_{digest}"


def _filter_settings_key(values: Iterable[str]) -> str:
    return str(tuple(sorted(values)))


_EMPTY_FILTER_KEY = _filter_settings_key(())


def indexing_settings_key(config: Config, storage_path: Path, base_id: str, knowledge_path: Path) -> IndexingSettings:
    """Derive the indexing-compatibility settings for one knowledge base binding."""
    base_config = config.get_knowledge_base_config(base_id)
    git_config = base_config.git
    if base_config.mode == "semantic":
        embedder_config = config.memory.embedder.config
        embedder_provider, embedder_model, embedder_host, embedder_dimensions = effective_knowledge_embedder_signature(
            config.memory.embedder.provider,
            embedder_config.model,
            host=embedder_config.host,
            dimensions=embedder_config.dimensions,
            query_prefix=embedder_config.query_prefix,
            document_prefix=embedder_config.document_prefix,
        )
        chunk_size = str(base_config.chunk_size)
        chunk_overlap = str(base_config.chunk_overlap)
        include_extensions = (
            _filter_settings_key(base_config.include_extensions) if base_config.include_extensions is not None else ""
        )
        exclude_extensions = _filter_settings_key(base_config.exclude_extensions)
        extra_extensions = _filter_settings_key(base_config.extra_extensions)
        vector_store = _VECTOR_STORE_FORMAT
        chunk_context_model = base_config.chunk_context_model or ""
        chunk_strategy = MEMORY_ENTRIES_STRATEGY_ID if base_config.chunk_strategy == "memory_entries" else ""
    else:
        embedder_provider = ""
        embedder_model = ""
        embedder_host = ""
        embedder_dimensions = ""
        chunk_size = ""
        chunk_overlap = ""
        include_extensions = ""
        exclude_extensions = ""
        extra_extensions = ""
        vector_store = ""
        chunk_context_model = ""
        chunk_strategy = ""
    return IndexingSettings(
        base_id=base_id,
        storage_root=str(storage_path.resolve()),
        knowledge_path=str(knowledge_path.resolve()),
        mode=base_config.mode,
        embedder_provider=embedder_provider,
        embedder_model=embedder_model,
        embedder_host=embedder_host,
        embedder_dimensions=embedder_dimensions,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        repo_identity=credential_free_url_identity(git_config.repo_url) if git_config is not None else "",
        git_branch=git_config.branch if git_config is not None else "",
        git_lfs=str(git_config.lfs) if git_config is not None else "",
        git_skip_hidden=str(git_config.skip_hidden) if git_config is not None else "",
        git_include_patterns=_filter_settings_key(git_config.include_patterns) if git_config is not None else "",
        git_exclude_patterns=_filter_settings_key(git_config.exclude_patterns) if git_config is not None else "",
        include_patterns=_filter_settings_key(base_config.include_patterns),
        exclude_patterns=_filter_settings_key(base_config.exclude_patterns),
        include_extensions=include_extensions,
        exclude_extensions=exclude_extensions,
        extra_extensions=extra_extensions,
        skip_hidden=str(base_config.skip_hidden) if git_config is None else "",
        require_content_before_publish="True" if base_config.require_content_before_publish else "",
        vector_store=vector_store,
        chunk_context_model=chunk_context_model,
        chunk_strategy=chunk_strategy,
    )
