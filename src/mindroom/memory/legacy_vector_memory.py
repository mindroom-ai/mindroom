"""One-time startup import of released Mem0 facts into native vector memory."""

from __future__ import annotations

import json
import os
import re
import stat
from functools import partial
from typing import TYPE_CHECKING, Any, cast

from mindroom.background_tasks import run_blocking_until_complete
from mindroom.constants import AGENT_NAME_PATTERN, normalize_worker_dir_part, tracking_dir
from mindroom.durable_write import write_json_file_durable
from mindroom.knowledge.legacy_chroma import (
    CHROMA_FILE,
    legacy_chroma_pages,
    legacy_chroma_store_exists,
    open_legacy_chroma,
)
from mindroom.path_confinement import open_directory_within_root
from mindroom.private_storage.private_instance_identity_store import (
    PrivateInstanceIdentityError,
    load_private_instance_identity,
)
from mindroom.storage_format import StorageFormatError
from mindroom.tool_system.dependencies import ensure_optional_deps
from mindroom.tool_system.worker_routing import normalize_worker_key_part, worker_key_agent_name

from ._policy import team_memory_root
from .config import MEM0_COLLECTION_PREFIX
from .legacy_team_memory import (
    confined_subdirectories,
    legacy_chroma_tree_is_safe,
    legacy_team_members,
    legacy_team_memory_converged,
    mem0_chroma_path,
    migrate_team_memory,
)
from .vector_store import VectorFact, encode_vector, insert_facts, open_vector_memory, vector_memory_path

if TYPE_CHECKING:
    import sqlite3
    from collections.abc import Callable, Iterable, Iterator, Sequence
    from pathlib import Path

    from chromadb.api.client import Client
    from chromadb.api.models.Collection import Collection

    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths

__all__ = ["prepare_vector_memory", "vector_memory_converged"]

_RECEIPT = "vector_memory_imported.json"
_COLLECTION = re.compile(rf"{MEM0_COLLECTION_PREFIX}_[0-9a-f]{{8}}")
_ROW_FIELDS = frozenset({"data", "hash", "created_at", "updated_at", "user_id", "text_lemmatized"})


# LEGACY_COMPAT: Embedded Mem0 Chroma facts and the mem0 selector.
# Legacy format: Chroma collections named mindroom_memories_<embedder digest>, with fact data and scope in metadata.
# Last legacy release: v2026.12.828 is the last tagged writer at the pinned base; replacement: unreleased native SQLite.
# Handling: run after the team merge, import owned scopes and all compatible collection identities once, with original
#   record IDs and vectors; retain Chroma and omit entity indexes and old history, which may include removed facts.
# Coverage: tests/test_legacy_vector_memory.py and tests/test_memory_backend_contract.py.
def vector_memory_converged(runtime_paths: RuntimePaths) -> bool:
    """Check one durable receipt without touching state directories, providers or Chroma."""
    try:
        with (tracking_dir(runtime_paths) / _RECEIPT).open("rb") as receipt:
            return json.loads(receipt.read(4096)) == {"version": 1}
    except (FileNotFoundError, ValueError):
        return False


async def prepare_vector_memory(runtime_paths: RuntimePaths, config: Config, *, headless: bool = False) -> None:
    """Complete the bridge before serving, while the startup owner holds the runtime storage lock."""
    if await run_blocking_until_complete(vector_memory_converged, runtime_paths):
        return
    if headless and not await run_blocking_until_complete(legacy_team_memory_converged, runtime_paths):
        await run_blocking_until_complete(_require_team_merge_authority, runtime_paths)
    if pending := await migrate_team_memory(runtime_paths, config):
        msg = "Vector memory import cannot proceed until legacy team memory has merged: " + "; ".join(pending)
        raise StorageFormatError(msg)
    await run_blocking_until_complete(_import_memory, runtime_paths)


def _chroma_candidate(base: Path, source: Path, *, require_marker: bool = False) -> bool:
    """Inspect only confined directory entries; a symlink is evidence to validate, never a source to follow."""
    relative = source.relative_to(base)
    try:
        with open_directory_within_root(base, relative.parent) as parent:
            mode = os.stat(relative.name, dir_fd=parent, follow_symlinks=False).st_mode
        if not require_marker or stat.S_ISLNK(mode):
            return True
        if stat.S_ISDIR(mode):
            with open_directory_within_root(base, relative) as directory:
                os.stat(CHROMA_FILE, dir_fd=directory, follow_symlinks=False)
            return True
    except FileNotFoundError:
        pass
    return False


def _owns_agent_scope(directory: str, scope: object, *, private: bool = False) -> bool:
    if not isinstance(scope, str) or not scope.startswith("agent_"):
        return False
    name = scope.removeprefix("agent_")
    return (
        bool(AGENT_NAME_PATTERN.fullmatch(name)) and (name if private else normalize_worker_dir_part(name)) == directory
    )


def _owns_team_scope(scope: object) -> bool:
    return bool(legacy_team_members(scope))


def _roots(runtime_paths: RuntimePaths) -> Iterator[tuple[Path, Callable[[object], bool]]]:
    # The supplied config can be incomplete (including in headless mode). Seal the volume, not a config snapshot.
    base = runtime_paths.storage_root
    shared = base / "agent_state" / "agents"
    for name in confined_subdirectories(base, shared.relative_to(base)):
        yield shared / name, partial(_owns_agent_scope, name)
    private = base / "agent_state" / "private_instances"
    for instance in confined_subdirectories(base, private.relative_to(base)):
        instance_root = private / instance
        # Ownership is required for actual import sources, not unrelated private state such as session storage.
        candidates = [
            name
            for name in confined_subdirectories(base, instance_root.relative_to(base))
            if AGENT_NAME_PATTERN.fullmatch(name)
            and _chroma_candidate(base, mem0_chroma_path(instance_root / name), require_marker=True)
        ]
        if not candidates:
            continue
        try:
            owner = load_private_instance_identity(base, base / "private_instances" / instance)
        except PrivateInstanceIdentityError as exc:
            if isinstance(exc.__cause__, OSError):
                raise
            continue  # Invalid or unverified roots are not migration sources.
        if owner is None:
            continue
        encoded = worker_key_agent_name(owner.worker_key)
        for name in candidates:
            if encoded is None or normalize_worker_key_part(name) == encoded:
                yield instance_root / name, partial(_owns_agent_scope, name, private=True)
    yield team_memory_root(runtime_paths), _owns_team_scope


def _chroma_source(runtime_paths: RuntimePaths, root: Path) -> Path | None:
    source = mem0_chroma_path(root)
    if not _chroma_candidate(runtime_paths.storage_root, source):
        return None
    relative = source.relative_to(runtime_paths.storage_root)
    if not legacy_chroma_tree_is_safe(runtime_paths.storage_root, relative, []):
        msg = f"Cannot safely read legacy vector memory at {relative}"
        raise StorageFormatError(msg)
    return source if legacy_chroma_store_exists(source) else None


def _fact_collections(client: Client) -> Iterator[Collection]:
    for collection in client.list_collections():
        if _COLLECTION.fullmatch(collection.name):
            yield client.get_collection(collection.name, embedding_function=None)


def _require_team_merge_authority(runtime_paths: RuntimePaths) -> None:
    # Standalone headless was released after the last per-member team writer.
    # Only configured startup can seal a pre-merge server's member copies using its agent and embedder settings.
    base = runtime_paths.storage_root
    shared = base / "agent_state" / "agents"
    for directory in confined_subdirectories(base, shared.relative_to(base)):
        if (source := _chroma_source(runtime_paths, shared / directory)) is None:
            continue
        ensure_optional_deps(["chromadb"], "chromadb", runtime_paths)
        with open_legacy_chroma(source) as client:
            for collection in _fact_collections(client):
                for page in legacy_chroma_pages(collection, ["metadatas"]):
                    if any(
                        normalize_worker_dir_part(member) == directory
                        for metadata in page["metadatas"] or ()
                        if metadata is not None
                        for member in legacy_team_members(metadata.get("user_id"))
                    ):
                        msg = "Legacy per-member team memory needs a configured MindRoom startup before headless use"
                        raise StorageFormatError(msg)


def _import_memory(runtime_paths: RuntimePaths) -> None:
    installed = False
    for root, owns_scope in _roots(runtime_paths):
        if (source := _chroma_source(runtime_paths, root)) is None:
            continue
        try:
            if not installed:
                ensure_optional_deps(["chromadb"], "chromadb", runtime_paths)
                installed = True
            _import_root(root, source, owns_scope)
        except Exception as exc:
            relative = source.relative_to(runtime_paths.storage_root)
            msg = (
                f"Legacy vector memory import failed at {relative} ({type(exc).__name__}); the source was retained. "
                "Check the Chroma installation and source, or restore a known-good pre-upgrade backup before restarting."
            )
            raise StorageFormatError(msg) from None
    write_json_file_durable(tracking_dir(runtime_paths) / _RECEIPT, {"version": 1}, strict_atomic_replace=True)


def _import_root(root: Path, source: Path, owns_scope: Callable[[object], bool]) -> None:
    # The completion bit and every page for this root commit together. A second boot must not replay this source.
    with open_vector_memory(vector_memory_path(root), write=True) as db:
        assert db is not None
        if db.execute("SELECT 1 FROM sqlite_schema WHERE name = 'legacy_imported'").fetchone():
            return
        with open_legacy_chroma(source) as client:
            for collection in _fact_collections(client):
                _import_collection(db, collection, owns_scope)
        db.execute("CREATE TABLE legacy_imported (done INTEGER)")


def _import_collection(
    db: sqlite3.Connection,
    collection: Collection,
    owns_scope: Callable[[object], bool],
) -> None:
    for page in legacy_chroma_pages(collection, ["embeddings", "metadatas"]):
        # Chroma types the included fields as optional even when explicitly requested.
        meta = cast("list[dict[str, Any] | None]", page["metadatas"])
        vectors = cast("Iterable[Sequence[float]]", page["embeddings"])
        insert_facts(
            db,
            collection.name,
            (
                _fact(record_id, metadata, vector)
                for record_id, metadata, vector in zip(page["ids"], meta, vectors, strict=True)
                if metadata is not None and owns_scope(metadata.get("user_id"))
            ),
        )


def _fact(record_id: str, metadata: dict[str, Any], vector: Sequence[float]) -> VectorFact:
    text = metadata.get("data")
    if not isinstance(text, str) or not text.strip():
        msg = "Legacy memory in an owned scope does not have fact text"
        raise ValueError(msg)
    return VectorFact(
        record_id,
        metadata["user_id"],
        text,
        {k: v for k, v in metadata.items() if k not in _ROW_FIELDS},
        _optional_text(metadata, "hash"),
        _optional_text(metadata, "created_at"),
        _optional_text(metadata, "updated_at"),
        encode_vector(vector),
    )


def _optional_text(metadata: dict[str, Any], key: str) -> str | None:
    value = metadata.get(key)
    if value is not None and not isinstance(value, str):
        msg = f"Legacy memory has an invalid {key}"
        raise ValueError(msg)
    return value
