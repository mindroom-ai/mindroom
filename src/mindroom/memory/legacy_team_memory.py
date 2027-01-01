"""One-time merge of the team memory copies kept in every member's storage into team memory."""

# LEGACY_COMPAT: Team memory copied into every member's storage root.
# Legacy format: each team turn's memories in every member's `agents/<member>/chroma` Mem0 store, one Mem0 extraction
#   per member under user_id `team_<sorted members>` with metadata `mindroom_replica_key` naming the turn, and in every
#   member's `agents/<member>/memory_files/team_<sorted members>/MEMORY.md`, each entry under one shared `[id=...]`.
#   v2026.3.72 started both the copies and the replica key, so every native copy carries the key; only a planted
#   record lacks one, and it counts as a turn of its own.
# Last legacy release: v2026.10.732; replacement: v2026.10.733; writes each team scope once, below `team_memory/`: every
#   team's Mem0 records in one store, each team's file entries in its own directory.
# Handling: before serving, once per storage root, each member's copies merge into team memory and leave the member:
#   file entries by id, Mem0 copies as one extraction per turn, moved with their ids and embeddings. A copy the
#   merge cannot safely read, or whose embedding size nothing trusted vouches for, stays, with a warning starting with
#   "Left"; a start interrupted anywhere finishes on the next. docs/dev/2026-10-29-team-memory-store.md records each
#   rule's reason.
# Coverage: tests/test_legacy_team_memory.py.

from __future__ import annotations

import errno
import os
import stat
from contextlib import ExitStack, suppress
from dataclasses import dataclass, replace
from functools import partial
from itertools import batched
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

from mindroom.ai_policy import require_embedder_allowed
from mindroom.background_tasks import run_blocking_until_complete
from mindroom.config.resolution import memory_backend
from mindroom.constants import AGENT_NAME_PATTERN, tracking_dir
from mindroom.durable_write import write_json_file_durable
from mindroom.embeddings.factory import resolve_embedder_settings
from mindroom.legacy_chroma import legacy_chroma_store_exists, open_legacy_chroma
from mindroom.logging_config import get_logger
from mindroom.model_defaults import OPENAI_BASE_URL_DEFAULT, OPENAI_EMBEDDING_DIMENSIONS
from mindroom.path_confinement import OS_NOISE_ENTRY_NAMES, open_directory_within_root, read_regular_file_within_root
from mindroom.tool_system.dependencies import ensure_optional_deps, optional_dependency_environment
from mindroom.tool_system.worker_routing import agent_scope_root_path

from ._policy import TEAM_SCOPE_PREFIX, team_memory_root, team_scope
from .config import MEM0_COLLECTION_PREFIX, open_memory_embedder, vector_collection_name
from .file_backend import write_scope_markdown_file
from .shared import FILE_MEMORY_ENTRY_PATTERN, FILE_MEMORY_ENTRYPOINT, FILE_MEMORY_ENTRYPOINT_HEADER

if TYPE_CHECKING:
    from collections.abc import Sequence

    from chromadb.api.client import Client

    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths

__all__ = [
    "legacy_chroma_tree_is_safe",
    "legacy_team_members",
    "legacy_team_memory_converged",
    "mem0_chroma_path",
    "migrate_team_memory",
]

logger = get_logger(__name__)

_RECEIPT = "team_memory_merged.json"
_REPLICA_KEY = "mindroom_replica_key"
_MEM0_ENTITY_SUFFIX = "_entities"
_MAX_COPY_BYTES = 64 << 20


def legacy_team_memory_converged(runtime_paths: RuntimePaths) -> bool:
    """Return whether the release-era team merge has written its receipt."""
    return (tracking_dir(runtime_paths) / _RECEIPT).exists()


async def migrate_team_memory(
    runtime_paths: RuntimePaths,
    config: Config,
    *,
    blockers: list[str] | None = None,
) -> None:
    """Finish the one-time merge before any reply reads or writes team memory.

    ``config`` names the agents whose Mem0 stores hold copies anyone read and the embedder that wrote them.
    """
    pending: list[str] = []
    await _migrate_team_memory(runtime_paths, config, pending)
    if blockers is not None:
        blockers.extend(pending)


async def _migrate_team_memory(runtime_paths: RuntimePaths, config: Config, pending: list[str]) -> None:
    receipt = tracking_dir(runtime_paths) / _RECEIPT
    if legacy_team_memory_converged(runtime_paths):
        return
    await run_blocking_until_complete(_merge_file_copies, runtime_paths, pending)
    file_blockers = len(pending)
    owned = ExitStack()
    try:
        copies = await run_blocking_until_complete(_read_mem0_copies, runtime_paths, config, pending, owned)
        if copies is None:
            pending.append("legacy_team_memory: Chroma not installed")
            return
        # Do not choose which extraction to keep from an incomplete set of member stores.
        if len(pending) != file_blockers:
            return
        size = await _trusted_embedding_size(runtime_paths, config) if copies else 0
        if size is None:
            pending.append("legacy_team_memory: configured embedder unavailable")
            return
        await run_blocking_until_complete(_merge_mem0_copies, runtime_paths, config, copies, size, owned)
    finally:
        await run_blocking_until_complete(owned.close)
    if not pending:
        await run_blocking_until_complete(_write_receipt, receipt)


def mem0_chroma_path(store_root: Path) -> Path:
    """Return the released Mem0 store's Chroma path under a state root."""
    return store_root / "chroma"


def _write_receipt(receipt: Path) -> None:
    write_json_file_durable(receipt, {"version": 1}, strict_atomic_replace=True)


def _record_filesystem_failure(pending: list[str], path: Path, error: BaseException) -> None:
    if isinstance(error, OSError) and error.errno not in {errno.ENOENT, errno.ENOTDIR, errno.ELOOP}:
        pending.append(f"legacy_team_memory: filesystem error at {path}")


def _read_mem0_copies(
    runtime_paths: RuntimePaths,
    config: Config,
    pending: list[str],
    owned: ExitStack,
) -> list[_MemberCopy] | None:
    """Return the Mem0 copies to merge; None while Chroma cannot be installed."""
    storage_root = runtime_paths.storage_root
    stores = [
        (member, storage_root / store)
        for member, store in _mem0_member_stores(config, runtime_paths)
        if legacy_chroma_tree_is_safe(storage_root, store, pending)
    ]
    if not stores:
        return []
    try:
        # Mem0's first use would install it too; installing now keeps old team memories visible from the first reply.
        ensure_optional_deps(["chromadb"], "chromadb", runtime_paths)
    except ImportError as error:
        logger.warning("Left Mem0 team memory in member stores until Chroma is installed", error=str(error))
        return None
    collection_name = vector_collection_name(config)
    return [
        copy
        for member, store in stores
        if (copy := _member_copy(member, store, collection_name, pending, owned)) is not None
    ]


def _subdirectories(storage_root: Path, relative: Path, pending: list[str]) -> list[str]:
    """Return the sorted names of the directories in one directory below the storage root, reached without links."""
    try:
        with open_directory_within_root(storage_root, relative) as directory, os.scandir(directory) as entries:
            return sorted(
                entry.name
                for entry in entries
                if entry.name not in OS_NOISE_ENTRY_NAMES and entry.is_dir(follow_symlinks=False)
            )
    except FileNotFoundError:
        return []
    except (OSError, ValueError) as error:
        _record_filesystem_failure(pending, relative, error)
        logger.warning("Left team memory in a directory that is not usable", path=str(relative), error=str(error))
        return []


def _merge_file_copies(runtime_paths: RuntimePaths, pending: list[str]) -> None:
    storage_root = runtime_paths.storage_root
    copies: dict[str, list[tuple[Path, str]]] = {}
    for member in _subdirectories(storage_root, Path("agent_state", "agents"), pending):
        member_files = Path("agent_state", "agents", member, "memory_files")
        for name in _subdirectories(storage_root, member_files, pending):
            if not _names_member(storage_root, name, member):
                continue
            copy = member_files / name
            if (text := _recognized_copy(storage_root, copy, pending)) is not None:
                copies.setdefault(name, []).append((copy, text))
    for scope_dir, team_copies in copies.items():
        target = team_scope(scope_dir, runtime_paths).root
        target.mkdir(parents=True, exist_ok=True)
        merged = _merged_entrypoint(_existing_entrypoint(target), [text for _, text in team_copies])
        write_scope_markdown_file(target, Path(FILE_MEMORY_ENTRYPOINT), merged.encode())
        for copy, _ in team_copies:
            try:
                _remove_copy(storage_root, copy)
            except OSError as error:
                # The runtime no longer reads member copies. Until the receipt is written, each start merges one left
                # behind again, so an entry deleted from the team's file meanwhile would come back.
                logger.warning(
                    "Left a merged team memory copy MindRoom could not remove",
                    path=str(copy),
                    error=str(error),
                )


def _recognized_copy(storage_root: Path, copy: Path, pending: list[str]) -> str | None:
    """Return a copy's `MEMORY.md` when the copy holds only what the runtime wrote there, else leave it with a warning."""
    try:
        with open_directory_within_root(storage_root, copy) as directory:
            text = _read_lone_entrypoint(directory)
    except (OSError, ValueError) as error:
        _record_filesystem_failure(pending, copy, error)
        logger.warning("Left a team memory copy that MindRoom cannot merge", path=str(copy), error=str(error))
        return None
    if not all(_is_runtime_line(line) for line in text.splitlines()):
        logger.warning("Left a team memory copy with lines MindRoom did not write", path=str(copy))
        return None
    return text


def _read_lone_entrypoint(directory: int) -> str:
    """Read the `MEMORY.md` of a directory that holds nothing else."""
    with os.scandir(directory) as entries:
        if sorted(entry.name for entry in entries) != [FILE_MEMORY_ENTRYPOINT]:
            msg = "it holds more than MEMORY.md"
            raise ValueError(msg)
    status = os.stat(FILE_MEMORY_ENTRYPOINT, dir_fd=directory, follow_symlinks=False)
    if not stat.S_ISREG(status.st_mode):
        msg = "MEMORY.md is not a regular file."
        raise ValueError(msg)
    return _read_entrypoint(directory)


def _read_entrypoint(directory: Path | int) -> str:
    return read_regular_file_within_root(directory, FILE_MEMORY_ENTRYPOINT, max_bytes=_MAX_COPY_BYTES).decode()


def _is_runtime_line(line: str) -> bool:
    return (
        not line.strip() or line == FILE_MEMORY_ENTRYPOINT_HEADER or FILE_MEMORY_ENTRY_PATTERN.match(line) is not None
    )


def _existing_entrypoint(target: Path) -> str | None:
    """Return the team's `MEMORY.md` an interrupted earlier start published, if any."""
    try:
        return _read_entrypoint(target)
    except FileNotFoundError:
        return None


def _merged_entrypoint(existing: str | None, copies: list[str]) -> str:
    """Return the first text plus, in order, every entry of the later ones whose id it lacks."""
    first, *rest = copies if existing is None else [existing, *copies]
    lines = first.splitlines()
    ids = {match.group("id") for line in lines if (match := FILE_MEMORY_ENTRY_PATTERN.match(line))}
    for copy in rest:
        for line in copy.splitlines():
            if (match := FILE_MEMORY_ENTRY_PATTERN.match(line)) is not None and match.group("id") not in ids:
                ids.add(match.group("id"))
                lines.append(line)
    return "\n".join(lines) + "\n"


def _remove_copy(storage_root: Path, copy: Path) -> None:
    with open_directory_within_root(storage_root, copy.parent) as parent:
        with open_directory_within_root(parent, copy.name) as directory:
            os.unlink(FILE_MEMORY_ENTRYPOINT, dir_fd=directory)
        os.rmdir(copy.name, dir_fd=parent)
    # The member's `memory_files/` held only team copies, so it goes once it is empty.
    with suppress(OSError), open_directory_within_root(storage_root, copy.parent.parent) as member:
        os.rmdir(copy.parent.name, dir_fd=member)


@dataclass(frozen=True)
class _Record:
    """One Mem0 record as Chroma stores it."""

    id: str
    metadata: dict[str, Any]
    embedding: Any

    @property
    def team(self) -> str:
        return self.metadata["user_id"]

    @property
    def turn(self) -> str:
        """Return the team turn the record came from; a record without a text replica key is a turn of its own."""
        replica_key = self.metadata.get(_REPLICA_KEY)
        return replica_key if isinstance(replica_key, str) and replica_key else self.id

    @property
    def key(self) -> tuple[str, str, str]:
        """Return what tells one source record from another, as only a planted record shares another's ID."""
        return (self.team, self.id, self.fact)

    @property
    def fact(self) -> str:
        """Return what tells the record's fact from another's: Mem0's hash of its text, else the record itself."""
        text_hash = self.metadata.get("hash")
        return text_hash if isinstance(text_hash, str) and text_hash else self.id


@dataclass(frozen=True)
class _MemberCopy:
    """One member store's team records in one Mem0 fact collection."""

    store: Path
    client: Client
    collection: Any
    records: list[_Record]


def _mem0_member_stores(config: Config, runtime_paths: RuntimePaths) -> list[tuple[str, Path]]:
    """Return the Mem0 stores the runtime itself opens below `agent_state/agents/`: those of configured shared agents on Mem0.

    Earlier releases read team copies only from these, so a copy anywhere else was already unread, and the merge opens
    no store the runtime would not open anyway.
    """
    storage_root = runtime_paths.storage_root.resolve()
    return [
        (
            agent_name,
            mem0_chroma_path(
                Path("agent_state") / agent_scope_root_path(storage_root, agent_name).relative_to(storage_root),
            ),
        )
        for agent_name, agent in sorted(config.agents.items())
        if memory_backend(config, agent_name) == "vector" and agent.private is None
    ]


def legacy_team_members(scope_user_id: object) -> tuple[str, ...]:
    """Return the exact member names held in a canonical released team scope."""
    if not isinstance(scope_user_id, str) or not scope_user_id.startswith(TEAM_SCOPE_PREFIX):
        return ()
    members = tuple(scope_user_id.removeprefix(TEAM_SCOPE_PREFIX).split("+"))
    return (
        members
        if all(AGENT_NAME_PATTERN.fullmatch(member) for member in members) and tuple(sorted(members)) == members
        else ()
    )


def _names_member(storage_root: Path, scope_user_id: object, agent_dir: str) -> bool:
    """Return whether a team scope names the agent whose directory is ``agent_dir``, the only ones earlier releases read.

    The scope ID may be a file copy's directory name, which lost a trailing underscore, as an agent's directory name
    loses its leading and trailing ones, so the two compare as directory names.
    """
    if not isinstance(scope_user_id, str) or not scope_user_id.startswith(TEAM_SCOPE_PREFIX):
        return False
    members = scope_user_id.removeprefix(TEAM_SCOPE_PREFIX).split("+")
    return agent_dir in {agent_scope_root_path(storage_root, member).name for member in members}


async def _trusted_embedding_size(runtime_paths: RuntimePaths, config: Config) -> int | None:
    """Return the size the configured embedder gives its embeddings; None, with a warning, while it cannot answer.

    Every team's records share the one team store, so a record of another size would make it refuse the rest. Member
    stores are worker-writable, so the size comes from records the team store already holds, else from the settings of
    an embedder at OpenAI's own API, else from asking it once; settings that fix it keep an embedder outage from holding
    the merge back. Asking has no deadline, because building the embedder can install packages or download its model.
    """
    team_root = team_memory_root(runtime_paths)
    destination = mem0_chroma_path(team_root)
    if (destination.exists() or destination.is_symlink()) and not await run_blocking_until_complete(
        legacy_chroma_tree_is_safe,
        runtime_paths.storage_root,
        destination.relative_to(runtime_paths.storage_root),
        [],
    ):
        return None
    if (
        held := await run_blocking_until_complete(_held_embedding_size, team_root, vector_collection_name(config))
    ) is not None:
        return held
    if (configured := _configured_embedding_size(config, runtime_paths)) is not None:
        return configured
    try:
        check_policy = partial(require_embedder_allowed, config)
        async with open_memory_embedder(config, runtime_paths, before_request=check_policy) as embedder:
            (embedding,) = await embedder.aembed(["team memory"], purpose="query")
    except Exception as error:
        logger.warning(
            "Left Mem0 team memory in member stores until the configured embedder answers",
            error_type=type(error).__name__,
            error=str(error),
        )
        return None
    return len(embedding)


def _configured_embedding_size(config: Config, runtime_paths: RuntimePaths) -> int | None:
    """Return the size OpenAI's own API gives the configured embeddings: their `dimensions`, or the model's own size."""
    settings = resolve_embedder_settings(config, runtime_paths)
    # Only OpenAI's own API applies `dimensions` for certain: other providers never receive it, and an OpenAI-compatible
    # server, set as `host` or through `OPENAI_BASE_URL`, may ignore it or serve another model under the same name.
    if settings.provider != "openai" or settings.host != OPENAI_BASE_URL_DEFAULT:
        return None
    if settings.dimensions is not None:
        return settings.dimensions
    return OPENAI_EMBEDDING_DIMENSIONS.get(settings.model)


def _held_embedding_size(team_root: Path, collection_name: str) -> int | None:
    """Return the size of the embeddings the team store holds for the configured embedder, if it holds any."""
    if not legacy_chroma_store_exists(mem0_chroma_path(team_root)):
        return None
    with open_legacy_chroma(mem0_chroma_path(team_root)) as client:
        if collection_name not in {collection.name for collection in client.list_collections()}:
            return None
        payload = client.get_collection(collection_name, embedding_function=None).get(limit=1, include=["embeddings"])
        embeddings = cast("Sequence[Sequence[float]]", payload["embeddings"])
        return len(embeddings[0]) if payload["ids"] else None


def _merge_mem0_copies(
    runtime_paths: RuntimePaths,
    config: Config,
    copies: list[_MemberCopy],
    size: int,
    owned: ExitStack,
) -> None:
    """Merge Mem0 records of the trusted size and remove the superseded member copies."""
    copies = [_sized(copy, size) for copy in copies]
    kept = _kept_records(copies)
    target_path = mem0_chroma_path(team_memory_root(runtime_paths))
    target = None
    collection_name = vector_collection_name(config)
    rejected: set[str] = set()
    merged: set[tuple[str, str, str]] = set()
    for scope, records in sorted(kept.items()):
        try:
            if target is None:
                target = owned.enter_context(open_legacy_chroma(target_path))
            merged |= _write_team_records(target, collection_name, records)
        except _rejected_record_errors() as error:
            # A planted record can make the team store reject a batch, such as one with malformed metadata. The copies
            # stay, and no later start writes them again, so none undoes an edit made since. Any other failure, such as
            # a storage error, stops the start before a Mem0 copy goes, and the next start merges again.
            logger.warning("Left a team's Mem0 copies its store rejected", team=scope, error=str(error))
            rejected.add(scope)
    # Only after the team store holds every team's records do the member copies go, the dropped extractions first, and the
    # kept ones only once every dropped one went: a start interrupted meanwhile still finds each kept extraction beside
    # any dropped one, so it keeps the same one.
    # A kept record goes only once team memory holds its fact, so one a planted record kept out stays where it was;
    # records are told apart by scope, ID, and fact, as only a planted record shares another's ID.
    kept_keys = {record.key for records in kept.values() for record in records}
    for keep in (False, True):
        all_removed = True
        for copy in copies:
            removed = [
                record.id
                for record in copy.records
                if record.team not in rejected and (record.key in merged if keep else record.key not in kept_keys)
            ]
            try:
                for batch in batched(removed, copy.client.get_max_batch_size(), strict=False):
                    copy.collection.delete(ids=list(batch))
            except Exception as error:
                # The runtime no longer reads these copies. Do not retry a published merge after a user may edit it.
                logger.warning(
                    "Left Mem0 team copies a member store refused to delete",
                    path=str(copy.store),
                    error=str(error),
                )
                all_removed = False
        if not all_removed:
            break


def _sized(copy: _MemberCopy, size: int) -> _MemberCopy:
    """Return a copy without its records of another embedding size, which stay where they are."""
    sized = [record for record in copy.records if len(record.embedding) == size]
    if len(sized) < len(copy.records):
        logger.warning(
            "Left Mem0 team copies of another embedding size",
            path=str(copy.store),
            count=len(copy.records) - len(sized),
        )
    return replace(copy, records=sized)


def _rejected_record_errors() -> tuple[type[Exception], ...]:
    """Return the errors Chroma raises for a record it rejects, such as one of another dimension or a malformed one."""
    with optional_dependency_environment():
        from chromadb.errors import InvalidArgumentError  # noqa: PLC0415

    return (InvalidArgumentError, ValueError)


def _retryable_chroma_error(error: Exception) -> bool:
    with optional_dependency_environment():
        from chromadb.errors import InternalError  # noqa: PLC0415

    if isinstance(error, (*_rejected_record_errors(), TypeError, KeyError, IndexError)):
        return False
    # Chroma's Rust client wraps SQLite errors without a cause. CORRUPT and NOTADB are terminal;
    # unknown errors (including SQLite read-only, busy, and I/O failures) must allow a retry.
    return not (
        isinstance(error, InternalError)
        and str(error).startswith(
            ("error returned from database: (code: 11)", "error returned from database: (code: 26)"),
        )
    )


def _write_team_records(target: Client, collection_name: str, records: list[_Record]) -> set[tuple[str, str, str]]:
    """Write the records whose fact the team store does not hold yet; return the keys of those whose fact it then holds.

    Mem0 keeps one record per fact in a scope, so a fact two turns' kept extractions share, or one an interrupted
    earlier start already wrote, is written once per scope; every scope in the team store keeps its own. Only a planted
    record shares another's ID, which Chroma refuses within one write, so a record whose ID the store already gave to
    another stays in its member's store.
    """
    collection = target.get_or_create_collection(collection_name, embedding_function=None)
    payload = collection.get(include=["metadatas"])
    # Chroma types included fields as optional even when requested.
    metadatas = cast("list[dict[str, Any] | None]", payload["metadatas"])
    held_ids = set(payload["ids"])
    held_facts = {
        (stored.team, stored.fact)
        for stored in (
            _Record(record_id, metadata or {}, None)
            for record_id, metadata in zip(payload["ids"], metadatas, strict=True)
        )
    }
    written: list[_Record] = []
    merged: set[tuple[str, str, str]] = set()
    for record in records:
        if (record.team, record.fact) in held_facts:
            merged.add(record.key)
        elif record.id in held_ids:
            logger.warning("Left a Mem0 team copy whose ID another team record holds", team=record.team, id=record.id)
        else:
            held_ids.add(record.id)
            held_facts.add((record.team, record.fact))
            written.append(record)
            merged.add(record.key)
    for batch in batched(written, target.get_max_batch_size(), strict=False):
        collection.upsert(
            ids=[record.id for record in batch],
            embeddings=[record.embedding for record in batch],
            metadatas=[record.metadata for record in batch],
        )
    return merged


def legacy_chroma_tree_is_safe(storage_root: Path, store: Path, pending: list[str]) -> bool:
    """Return whether a member's Chroma store is a directory tree of directories and regular files, without links.

    Chroma opens a store's files by path, so a link planted in the store could send its reads and writes elsewhere.
    """
    try:
        with open_directory_within_root(storage_root, store) as directory:
            if _plain_tree(directory):
                return True
    except FileNotFoundError:
        return False
    except (OSError, RecursionError, ValueError) as error:
        _record_filesystem_failure(pending, store, error)
        logger.warning("Left a Mem0 store that is not a usable directory", path=str(store), error=str(error))
        return False
    logger.warning("Left a Mem0 store holding links or special files", path=str(store))
    return False


def _plain_tree(directory: int) -> bool:
    with os.scandir(directory) as entries:
        for entry in entries:
            status = entry.stat(follow_symlinks=False)
            if stat.S_ISDIR(status.st_mode):
                with open_directory_within_root(directory, entry.name) as child:
                    if not _plain_tree(child):
                        return False
            elif not stat.S_ISREG(status.st_mode):
                return False
    return True


def _member_copy(
    member: str,
    store: Path,
    collection_name: str,
    pending: list[str],
    owned: ExitStack,
) -> _MemberCopy | None:
    """Return an agent store's records of its teams written by the configured embedder; none when Chroma cannot read it.

    The store is worker-writable in some deployments, so one Chroma cannot open leaves its copies where they are
    instead of stopping startup. Copies of another embedder stay too: nothing read them, and nothing vouches for their
    size.
    """
    try:
        client = owned.enter_context(open_legacy_chroma(store))
        copy = None
        for collection in client.list_collections():
            if not collection.name.startswith(f"{MEM0_COLLECTION_PREFIX}_") or collection.name.endswith(
                _MEM0_ENTITY_SUFFIX,
            ):
                continue
            current = collection.name == collection_name
            payload = collection.get(include=["embeddings", "metadatas"] if current else ["metadatas"])
            metadatas = cast("list[dict[str, Any] | None]", payload["metadatas"])
            embeddings = cast("Sequence[Any]", payload["embeddings"])
            records = [
                _Record(record_id, metadata or {}, embeddings[index] if current else None)
                for index, (record_id, metadata) in enumerate(zip(payload["ids"], metadatas, strict=True))
                if member in legacy_team_members((metadata or {}).get("user_id"))
            ]
            if current and records:
                copy = _MemberCopy(store, client, collection, records)
            elif records:
                logger.warning("Left Mem0 team copies of another embedder", path=str(store), count=len(records))
    except Exception as error:
        if _retryable_chroma_error(error):
            pending.append(f"legacy_team_memory: Chroma could not read {store}")
        logger.warning("Left a Mem0 store Chroma cannot read", path=str(store), error=str(error))
        return None
    return copy


def _kept_records(copies: list[_MemberCopy]) -> dict[str, list[_Record]]:
    """Return the records each team keeps, by team scope.

    Each member extracted a team turn on its own, so a turn several members hold keeps one extraction, as if the team
    had extracted it once, as it now does: the one holding the most distinct facts, the first member's by name among
    equals. An edit or delete through another member rewrote or removed every fact of that turn in the other copies,
    so a copy it damaged holds fewer.
    """
    extractions: dict[tuple[str, str], list[list[_Record]]] = {}
    for copy in copies:
        by_turn: dict[tuple[str, str], list[_Record]] = {}
        for record in copy.records:
            by_turn.setdefault((record.team, record.turn), []).append(record)
        for key, records in by_turn.items():
            extractions.setdefault(key, []).append(records)
    kept: dict[str, list[_Record]] = {}
    for (scope, _turn), candidates in extractions.items():
        best = max(candidates, key=lambda records: len({record.fact for record in records}))
        kept.setdefault(scope, []).extend(best)
    return kept
