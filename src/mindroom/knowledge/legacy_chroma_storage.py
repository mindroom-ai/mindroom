"""Removal of the Chroma files knowledge bases kept before MindRoom owned its vector store."""

from __future__ import annotations

import errno
import shutil
import uuid
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

from mindroom.knowledge.file_memory_knowledge import resolve_agent_file_memory_knowledge
from mindroom.knowledge.index_metadata import load_publication
from mindroom.knowledge.indexing_config import storage_key_for_base
from mindroom.knowledge.refresh_policy import agent_knowledge_refresh_allowed
from mindroom.knowledge.registry import (
    configured_knowledge_instances,
    published_index_storage_path,
    refresh_target_for_published_index_key,
    resolve_published_index_key,
)
from mindroom.knowledge.vector_store import StoredRow
from mindroom.logging_config import get_logger
from mindroom.path_confinement import open_regular_file_within_root
from mindroom.requester_identity import agent_execution_instances
from mindroom.runtime_resolution import resolve_agent_storage
from mindroom.tool_system.dependencies import ensure_optional_deps, optional_dependency_environment

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence

    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.knowledge.indexing_config import IndexingSettings
    from mindroom.knowledge.registry import KnowledgeRefreshTarget
    from mindroom.tool_system.worker_routing import ToolExecutionIdentity

__all__ = [
    "ChromaEraDiscovery",
    "ChromaEraRefresh",
    "chroma_era_publication",
    "chroma_era_refreshes",
    "legacy_chroma_rows",
    "legacy_chroma_store_exists",
    "remove_legacy_chroma_storage",
    "retry_chroma_era_refreshes",
]

logger = get_logger(__name__)


# LEGACY_COMPAT: Knowledge publications made by the Chroma-backed store.
# Legacy format: Published indexing settings without vector_store; the base's vectors are in its Chroma database.
# Last legacy release: v2026.10.568; replacement: v2026.10.569 stores semantic indexes in owned SQLite files.
# Handling: Such a publication stays reusable, its rows copied out of Chroma. Startup schedules copies for configured
# shared, verified private, and file-memory bases, smallest first, so conversion does not have to wait for first use.
# Coverage: tests/test_knowledge_collection_cleanup.py::test_a_chroma_era_index_is_copied_without_embedding_again,
# tests/test_knowledge_manager.py::test_source_watcher_sync_converts_chroma_era_bases_once.
def chroma_era_publication(settings: IndexingSettings) -> bool:
    """Return whether published settings come from the Chroma-backed store."""
    return settings.mode == "semantic" and not settings.vector_store


@dataclass(frozen=True, slots=True)
class ChromaEraRefresh:
    """The exact binding and overlay a legacy publication needs to be refreshed with."""

    target: KnowledgeRefreshTarget
    config: Config
    execution_identity: ToolExecutionIdentity | None
    indexed_count: int | None
    policy_agent: str | None = None


@dataclass(frozen=True, slots=True)
class ChromaEraDiscovery:
    """Found refreshes and whether discovery can be reused at watcher startup."""

    refreshes: list[ChromaEraRefresh]
    complete: bool


# LEGACY_COMPAT: Private semantic knowledge before primary-owned index storage.
# Legacy format: v2026.10.568 resolved a configured private base's index under its agent's state root,
# `knowledge_db/<storage_key_for_base>/`, with `indexing_settings.json` and `chroma.sqlite3`.
# Private file-memory overlays resolved as shared bases even then; their source path makes the shared key unique.
# Last legacy release: v2026.10.568; v2026.10.569 uses the primary-owned private namespace and owned SQLite.
# Handling: Probe only the expected paths, without following links or opening Chroma. Rebuild from the configured
# source; a current primary-owned publication supersedes the old files, which are not changed here.
# Coverage: tests/test_knowledge_manager.py::test_startup_rebuilds_released_private_chroma_storage.
def _has_released_private_chroma(
    base_id: str,
    source_path: Path,
    config: Config,
    runtime_paths: RuntimePaths,
    identity: ToolExecutionIdentity,
) -> bool:
    agent_name = config.get_private_knowledge_base_agent(base_id)
    if agent_name is None:
        return False
    state_root = resolve_agent_storage(agent_name, config, runtime_paths, identity).state_root
    root = Path(state_root.anchor)
    index = state_root.relative_to(root) / "knowledge_db" / storage_key_for_base(base_id, source_path)
    probe_error: OSError | None = None
    for filename in ("chroma.sqlite3", "indexing_settings.json"):
        try:
            with open_regular_file_within_root(root, index / filename):
                return True
        except ValueError:
            continue
        except OSError as exc:
            if exc.errno not in {errno.ENOENT, errno.ENOTDIR, errno.ELOOP}:
                probe_error = exc
    if probe_error is not None:
        raise probe_error
    return False


def _published_chroma_refreshes(  # noqa: C901 - publication I/O can still fall back to a private marker.
    candidates: Iterator[_ChromaCandidate],
    runtime_paths: RuntimePaths,
    *,
    on_incomplete: Callable[[], None] | None = None,
) -> list[ChromaEraRefresh]:
    found: dict[KnowledgeRefreshTarget, ChromaEraRefresh] = {}
    for base_id, config, identity, agent in candidates:
        try:
            key = resolve_published_index_key(
                base_id,
                config=config,
                runtime_paths=runtime_paths,
                execution_identity=identity,
            )
            target = refresh_target_for_published_index_key(key)
            if target in found:
                continue
            try:
                publication = load_publication(published_index_storage_path(key), strict_io=True)
            except OSError as exc:
                if on_incomplete is not None:
                    on_incomplete()
                logger.warning("Could not read a legacy knowledge publication", base_id=base_id, error=str(exc))
                # An unreadable publication doesn't rule out rebuilding from a released private index marker.
                publication = None
            if publication is not None:
                if not chroma_era_publication(publication.settings):
                    continue
            elif identity is None or not _has_released_private_chroma(
                base_id,
                Path(key.knowledge_path),
                config,
                runtime_paths,
                identity,
            ):
                continue
            if agent is not None and not agent_knowledge_refresh_allowed(agent, config, base_id):
                logger.warning(
                    "Legacy Chroma refresh blocked by the agent's AI destination policy",
                    base_id=base_id,
                    agent=agent,
                )
                continue
            found[target] = ChromaEraRefresh(
                target,
                config,
                identity,
                None if publication is None else publication.indexed_count,
                policy_agent=agent,
            )
        except (OSError, ValueError, RuntimeError) as exc:
            if on_incomplete is not None:
                on_incomplete()
            logger.warning("Could not inspect a legacy knowledge publication", base_id=base_id, error=str(exc))
    return sorted(
        found.values(),
        key=lambda refresh: (
            refresh.indexed_count is None,
            refresh.indexed_count or 0,
            refresh.target.base_id,
        ),
    )


type _ChromaCandidate = tuple[str, Config, ToolExecutionIdentity | None, str | None]


def _chroma_candidates(
    config: Config,
    runtime_paths: RuntimePaths,
    *,
    on_incomplete: Callable[[], None],
) -> Iterator[_ChromaCandidate]:
    for base_id, identity in configured_knowledge_instances(
        config,
        runtime_paths,
        include=lambda base: base.mode == "semantic",
        on_incomplete=on_incomplete,
    ):
        yield base_id, config, identity, identity.agent_name if identity is not None else None
    for agent, identity in agent_execution_instances(
        config,
        runtime_paths,
        config.agents,
        on_incomplete=on_incomplete,
    ):
        try:
            file_memory = resolve_agent_file_memory_knowledge(agent, config, runtime_paths, identity)
            if file_memory is not None:
                yield file_memory.base_id, file_memory.config, identity, agent
        except (OSError, ValueError, RuntimeError) as exc:
            logger.warning("Could not inspect a file-memory knowledge publication", agent=agent, error=str(exc))
            on_incomplete()


def chroma_era_refreshes(config: Config, runtime_paths: RuntimePaths) -> ChromaEraDiscovery:
    """Find every configured binding still published from Chroma, without inspecting orphaned indexes."""
    complete = True

    def mark_incomplete() -> None:
        nonlocal complete
        complete = False

    refreshes = _published_chroma_refreshes(
        _chroma_candidates(config, runtime_paths, on_incomplete=mark_incomplete),
        runtime_paths,
        on_incomplete=mark_incomplete,
    )
    return ChromaEraDiscovery(refreshes, complete=complete)


def retry_chroma_era_refreshes(
    refreshes: Iterable[ChromaEraRefresh],
    runtime_paths: RuntimePaths,
) -> list[ChromaEraRefresh]:
    """Recheck only known legacy bindings, in case an early startup conversion failed to publish."""
    return _published_chroma_refreshes(
        (
            (refresh.target.base_id, refresh.config, refresh.execution_identity, refresh.policy_agent)
            for refresh in refreshes
        ),
        runtime_paths,
    )


# LEGACY_COMPAT: Chroma-era knowledge index files.
# Legacy format: A base's index directory held chroma.sqlite3 (with its journal, WAL, and shared-memory files) and
# UUID-named HNSW segment directories.
# Last legacy release: v2026.10.568; replacement: v2026.10.569 stores semantic indexes in owned SQLite files.
# Handling: The first owned candidate copies the published Chroma collection's rows verbatim, so upgrading re-embeds
# nothing; the sweep after that candidate is published removes the Chroma files.
# Coverage: tests/test_knowledge_collection_cleanup.py::test_a_chroma_era_index_is_copied_without_embedding_again.
_CHROMA_FILE = "chroma.sqlite3"
_CHROMA_FILES = frozenset({_CHROMA_FILE, f"{_CHROMA_FILE}-journal", f"{_CHROMA_FILE}-wal", f"{_CHROMA_FILE}-shm"})
#: Chroma rows read per page while copying a Chroma-era collection.
_COPY_PAGE_ROWS = 500


def legacy_chroma_store_exists(storage: Path) -> bool:
    """Return whether one base's index directory still holds a Chroma database."""
    return (storage / _CHROMA_FILE).is_file()


@contextmanager
def legacy_chroma_rows(
    storage: Path,
    collection_name: str,
    *,
    runtime_paths: RuntimePaths,
) -> Iterator[Iterator[Sequence[StoredRow]]]:
    """Yield the rows of one Chroma-era collection, verbatim, a page at a time, for an owned collection to import.

    Needs the ``chromadb`` extra, installed on first use like the Mem0 backend's; when it cannot be installed the
    caller re-embeds instead.
    """
    ensure_optional_deps(["chromadb"], "chromadb", runtime_paths)
    with optional_dependency_environment():
        import chromadb  # noqa: PLC0415

    client = chromadb.PersistentClient(path=str(storage), settings=chromadb.Settings(anonymized_telemetry=False))
    try:
        collection = client.get_collection(collection_name)

        def pages() -> Iterator[Sequence[StoredRow]]:
            offset = 0
            while True:
                page = collection.get(
                    limit=_COPY_PAGE_ROWS,
                    offset=offset,
                    include=["embeddings", "documents", "metadatas"],
                )
                if not page["ids"]:
                    return
                offset += len(page["ids"])
                # Chroma types every field optional; this page asked for all three.
                documents = cast("list[str | None]", page["documents"])
                metadatas = cast("list[Mapping[str, Any]]", page["metadatas"])
                embeddings = cast("list[Any]", page["embeddings"])
                yield [
                    StoredRow(
                        id=row_id,
                        document=document or "",
                        metadata=metadata,
                        embedding=embedding.astype("<f4").tobytes(),
                    )
                    for row_id, document, metadata, embedding in zip(
                        page["ids"],
                        documents,
                        metadatas,
                        embeddings,
                        strict=True,
                    )
                ]

        yield pages()
    finally:
        client.close()  # ty: ignore[missing-attribute] - `PersistentClient` returns a closable `Client` typed as `ClientAPI`


def remove_legacy_chroma_storage(storage: Path, *, base_id: str) -> None:
    """Remove the Chroma database and segment directories one base's index directory still holds."""
    removed = 0
    try:
        entries = tuple(storage.iterdir())
    except OSError:
        return
    for path in entries:
        try:
            if path.name in _CHROMA_FILES:
                path.unlink()
            elif not path.is_symlink() and path.is_dir() and str(uuid.UUID(path.name)) == path.name:
                shutil.rmtree(path)
            else:
                continue
        except (OSError, ValueError):
            continue
        removed += 1
    if removed:
        logger.info("Removed legacy Chroma knowledge storage", base_id=base_id, entries=removed)
