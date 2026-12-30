"""Small read-only adapter for retained conversation sessions."""

from __future__ import annotations

import json
import math
import re
import sqlite3
import sys
from dataclasses import dataclass, field, replace
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Literal, TypeGuard, cast

from mindroom.constants import (
    RuntimePaths,
    agent_session_namespace,
    normalize_worker_dir_part,
    resolve_session_state_root,
)
from mindroom.llm.runs import decode_provider_calls
from mindroom.llm.usage import TOKEN_FIELDS, TokenCounts
from mindroom.private_storage.legacy_private_storage_aliases import is_verified_private_instance_alias
from mindroom.private_storage.private_instance_identity_store import (
    PrivateInstanceIdentityError,
    load_private_instance_identity,
)
from mindroom.requester_identity import equivalent_requester_ids
from mindroom.runtime_resolution import resolve_agent_storage
from mindroom.session_storage.agent_storage import agent_store_key, session_database_settings
from mindroom.session_storage.postgres_backend import get_postgres_backend
from mindroom.session_storage.schema import LEDGER_TOTALS_VERSION, TableNames
from mindroom.session_storage.usage_reader import read_postgres_usage, read_stored_usage
from mindroom.tool_system.worker_routing import build_requester_execution_identity, worker_dir_name
from mindroom.usage.evidence import (
    interpret_evidence,
    model_totals,
    retained_requests,
    stored_token_counts,
    usage_model_key,
)
from mindroom.usage.storage import (
    SYSTEM_USAGE_ENTITY,
    SYSTEM_USAGE_STORAGE_NAME,
    USAGE_KINDS,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Iterator, Mapping, Sequence

    from mindroom.config.main import Config
    from mindroom.llm.usage import ProviderCall
    from mindroom.session_storage.postgres_backend import PostgresBackend, StoreKey
    from mindroom.session_storage.usage_reader import RecordedMeta, StoredSession, StoredUsageRead
    from mindroom.tool_system.worker_routing import ToolExecutionIdentity
    from mindroom.usage.evidence import BillableEvidence, ModelKey
    from mindroom.usage.storage import UsageKind

__all__ = [
    "UsageModelMetrics",
    "UsageRequestMetrics",
    "UsageRunNode",
    "UsageSessionRow",
    "UsageStorageDiagnostic",
    "UsageStorageScope",
    "UsageStorageSource",
    "discover_admin_usage_sources",
    "discover_private_usage_sources",
    "discover_requester_usage_sources",
    "discover_self_usage_sources",
    "iter_usage_storage_rows",
    "retained_evidence",
    "retained_model_totals",
]

type UsageStorageScope = Literal["shared_agent", "private_agent", "team", "system"]
type _MetricValue = int | float | str | None

_MAX_STRING_LENGTH = 512
_IDENTIFIER = re.compile(r"[A-Za-z0-9_]+\Z")
_WORKER_DIRECTORY = re.compile(r"[A-Za-z0-9._@+-]+-[0-9a-f]{16}\Z")


@dataclass(frozen=True, slots=True)
class UsageStorageSource:
    """One fixed-layout conversation database."""

    path: Path
    path_label: str
    scope: UsageStorageScope
    source_agent_id: str | None
    allowed_agent_ids: frozenset[str]
    requester_isolated: bool
    owner_id: str | None = None
    postgres: PostgresBackend | None = field(default=None, repr=False, compare=False)
    store_key: str | None = None

    @property
    def names(self) -> TableNames:
        """The names of the database ``path`` holds."""
        return TableNames.of_database(self.path)


@dataclass(frozen=True, slots=True)
class UsageModelMetrics:
    """Content-free token counters attributed to one stored model."""

    model_provider: str | None
    model: str | None
    metrics: Mapping[str, _MetricValue]


@dataclass(frozen=True, slots=True)
class UsageRequestMetrics:
    """Content-free counters, timestamp and optional model for one provider request."""

    created_at: int | float
    metrics: Mapping[str, _MetricValue]
    model_provider: str | None = None
    model: str | None = None


@dataclass(frozen=True, slots=True)
class UsageRunNode:
    """Usage fields from one retained run, team member, or independent helper."""

    team_id: str | None
    requester_id: str | None
    run_id: str | None
    model_provider: str | None
    model: str | None
    metrics: Mapping[str, _MetricValue]
    parent_run_id: str | None = None
    created_at: int | float | None = None
    # Empty means no detailed attribution was stored; None means it was unusable.
    model_metrics: tuple[UsageModelMetrics, ...] | None = ()
    # None means request detail was absent or unusable, without discarding run totals.
    requests: tuple[UsageRequestMetrics, ...] | None = None
    kind: UsageKind = "run"
    voice_seconds: float | None = None
    voice_finalized: bool = False
    # Keep usable attempts and distinguish a damaged list from an absent one.
    provider_calls: tuple[ProviderCall, ...] | None = field(default=None, kw_only=True)
    provider_calls_complete: bool = field(default=True, kw_only=True)

    @property
    def run_count(self) -> int:
        """Members and helpers incur tokens without adding top-level AI replies."""
        return int(self.kind == "run" and self.parent_run_id is None)


@dataclass(frozen=True, slots=True)
class UsageSessionRow:
    """The usage ledger rows of one retained session, whose sum is its totals."""

    source: UsageStorageSource
    entity_id: str
    entity_kind: Literal["agent", "team"]
    row_key: str
    runs: tuple[UsageRunNode, ...]
    requester_id: str | None = None
    runs_available: bool = True
    # False when the rows may not sum to the totals: a whole-history read of a database whose conversion to the layout
    # version that keeps pre-ledger usage as a row (``LEDGER_TOTALS_VERSION``) has not run yet.
    totals_available: bool = True


@dataclass(frozen=True, slots=True)
class UsageStorageDiagnostic:
    """Content-free outcome for a source that could not be read."""

    path_label: str
    status: Literal["absent", "busy", "corrupt", "unsupported_schema", "partial"]
    detail: str
    scope: UsageStorageScope | None = None


def discover_self_usage_sources(
    *,
    agent_name: str,
    config: Config,
    runtime_paths: RuntimePaths,
    execution_identity: ToolExecutionIdentity,
) -> tuple[UsageStorageSource | UsageStorageDiagnostic, ...]:
    """Return only the current execution's resolved agent database."""
    session_root = _session_root(runtime_paths)
    resolved = resolve_agent_storage(
        agent_name,
        config,
        runtime_paths,
        execution_identity=execution_identity,
    )
    names = TableNames(agent_name)
    database = names.database_path(resolved.session_state_root)
    logical_relative = names.database_path(resolved.scope_path)
    scope: UsageStorageScope = "private_agent" if resolved.execution.is_private else "shared_agent"
    settings = session_database_settings(runtime_paths, config)
    if settings.backend == "postgres":
        from psycopg import Error  # noqa: PLC0415 - optional postgres extra

        try:
            backend = get_postgres_backend(settings, initialize=False)
        except (Error, OSError):
            return (_discovery_unavailable(logical_relative.as_posix(), scope),)
        if backend is None:
            return (UsageStorageDiagnostic(logical_relative.as_posix(), "absent", "database absent", scope),)
        key = agent_store_key(agent_name, resolved.execution)
        return (_postgres_source(backend, key, session_root, logical_relative, config),)
    namespace = agent_session_namespace(runtime_paths).relative_to(session_root)
    candidate = _safe_candidate(session_root, namespace / logical_relative)
    if candidate is None or candidate != database.expanduser().resolve():
        return (_discovery_unavailable("self"),)
    return (
        _source(
            path=candidate,
            root=session_root,
            scope=scope,
            agent_name=agent_name,
            config=config,
            owner_id=execution_identity.requester_id if resolved.execution.is_private else None,
        ),
    )


def discover_private_usage_sources(
    *,
    requester_id: str,
    config: Config,
    runtime_paths: RuntimePaths,
    check_cancelled: Callable[[], None] = lambda: None,
) -> tuple[UsageStorageSource | UsageStorageDiagnostic, ...]:
    """Resolve existing private databases for this canonical requester and known aliases only."""
    requester_ids = equivalent_requester_ids(requester_id, config, runtime_paths)
    sources: dict[str, UsageStorageSource | UsageStorageDiagnostic] = {}
    for agent_name, agent_config in config.agents.items():
        if agent_config.private is None:
            continue
        for user_id in sorted(requester_ids):
            check_cancelled()
            identity = build_requester_execution_identity(
                agent_name=agent_name,
                runtime_paths=runtime_paths,
                requester_id=user_id,
            )
            try:
                agent_sources = discover_self_usage_sources(
                    agent_name=agent_name,
                    config=config,
                    runtime_paths=runtime_paths,
                    execution_identity=identity,
                )
            except (OSError, ValueError):
                agent_sources = (_discovery_unavailable("self"),)
            for source in agent_sources:
                if isinstance(source, UsageStorageDiagnostic):
                    if source.status == "absent":
                        continue
                    diagnostic = replace(
                        source,
                        path_label=f"private discovery:{agent_name}:{user_id}",
                        scope="private_agent",
                    )
                    sources[diagnostic.path_label] = diagnostic
                elif source.postgres is not None or source.path.is_file():
                    sources[source.path_label] = source
    check_cancelled()
    _discard_unowned_postgres_sources(sources, requester_ids)
    return tuple(sources[key] for key in sorted(sources))


def _discard_unowned_postgres_sources(
    sources: dict[str, UsageStorageSource | UsageStorageDiagnostic],
    requester_ids: Collection[str],
) -> None:
    pg_sources = [s for s in sources.values() if isinstance(s, UsageStorageSource) and s.postgres is not None]
    if not pg_sources:
        return
    backend = pg_sources[0].postgres
    assert backend is not None
    from psycopg import Error  # noqa: PLC0415 - optional postgres extra

    try:
        allowed = {
            key.store_key
            for key in backend.stores(keys=[s.store_key for s in pg_sources if s.store_key is not None])
            if key.source_class == "private_agent" and key.private_requester in requester_ids
        }
    except (Error, OSError):
        allowed = set()
        diagnostic = _discovery_unavailable("private discovery", "private_agent")
        sources[diagnostic.path_label] = diagnostic
    for source in pg_sources:
        if source.store_key not in allowed:
            del sources[source.path_label]


def discover_admin_usage_sources(
    *,
    config: Config,
    runtime_paths: RuntimePaths,
) -> tuple[UsageStorageSource | UsageStorageDiagnostic, ...]:
    """Find configured shared agents plus existing private and team databases."""
    return _discover_usage_sources(config, runtime_paths, include_private=True)


def discover_requester_usage_sources(
    *,
    requester_id: str,
    config: Config,
    runtime_paths: RuntimePaths,
    check_cancelled: Callable[[], None] = lambda: None,
) -> tuple[UsageStorageSource | UsageStorageDiagnostic, ...]:
    """Find shared, team and system databases plus only this requester's private stores and aliases."""
    shared = _discover_usage_sources(config, runtime_paths, include_private=False, check_cancelled=check_cancelled)
    check_cancelled()
    return (
        *shared,
        *discover_private_usage_sources(
            requester_id=requester_id,
            config=config,
            runtime_paths=runtime_paths,
            check_cancelled=check_cancelled,
        ),
    )


def _discover_usage_sources(
    config: Config,
    runtime_paths: RuntimePaths,
    *,
    include_private: bool,
    check_cancelled: Callable[[], None] | None = None,
) -> tuple[UsageStorageSource | UsageStorageDiagnostic, ...]:
    root = _session_root(runtime_paths)
    settings = session_database_settings(runtime_paths, config)
    if settings.backend == "postgres":
        from psycopg import Error  # noqa: PLC0415 - optional postgres extra

        try:
            backend = get_postgres_backend(settings, initialize=False)
            if backend is None:
                return ()
            if check_cancelled is not None:
                check_cancelled()
            postgres_sources = _postgres_sources(backend, root, config, include_private=include_private)
            return tuple(sorted(postgres_sources, key=lambda item: item.path_label))
        except (Error, OSError):
            return (_discovery_unavailable("admin"),)
    namespace = agent_session_namespace(runtime_paths).relative_to(root)
    sources = _shared_agent_sources(root, namespace, config)
    if include_private:
        sources.extend(_private_agent_sources(root, namespace, config, runtime_paths.storage_root))
    sources.extend(_team_sources(root, config))
    system_path = _safe_candidate(
        root,
        TableNames(SYSTEM_USAGE_STORAGE_NAME).database_path(Path(SYSTEM_USAGE_STORAGE_NAME)),
    )
    if system_path is not None and system_path.is_file():
        sources.append(
            _source(
                path=system_path,
                root=root,
                scope="system",
                agent_name=None,
                config=config,
            ),
        )
    return tuple(sorted(sources, key=lambda item: item.path_label))


def _postgres_sources(
    backend: PostgresBackend,
    root: Path,
    config: Config,
    *,
    include_private: bool,
) -> Iterator[UsageStorageSource]:
    """Use catalog ownership, with the same configured-agent filter as SQLite discovery."""
    for key in backend.stores(include_private=include_private):
        scope, name = key.source_class, key.storage_name
        if not _IDENTIFIER.fullmatch(name):
            continue
        if scope in {"shared_agent", "private_agent"} and not _configured_postgres_agent(key, config):
            continue
        if scope == "private_agent":
            worker = key.store_key.removeprefix("private_agent:").removesuffix(f":{name}")
            if not worker or not key.private_requester or key.store_key != f"private_agent:{worker}:{name}":
                continue
            state = Path("private_instances") / worker_dir_name(worker) / name
        elif scope == "shared_agent":
            state = Path("agents") / name
        elif scope == "team":
            state = Path("teams") / name
        elif scope == "system" and name == SYSTEM_USAGE_STORAGE_NAME:
            state = Path(name)
        else:
            continue
        yield _postgres_source(backend, key, root, TableNames(name).database_path(state), config)


def _configured_postgres_agent(key: StoreKey, config: Config) -> bool:
    agent = config.agents.get(key.storage_name)
    return (
        agent is not None
        and (agent.private is not None) == (key.source_class == "private_agent")
        and key.owner_kind == "agent"
        and key.owner_id == key.storage_name
    )


def _postgres_source(
    backend: PostgresBackend,
    key: StoreKey,
    root: Path,
    relative: Path,
    config: Config,
) -> UsageStorageSource:
    return replace(
        _source(
            path=root / relative,
            root=root,
            scope=key.source_class,
            config=config,
            agent_name=key.storage_name if key.source_class in {"shared_agent", "private_agent"} else None,
            owner_id=key.private_requester,
        ),
        postgres=backend,
        store_key=key.store_key,
    )


def _session_root(runtime_paths: RuntimePaths) -> Path:
    return resolve_session_state_root(runtime_paths.storage_root, runtime_paths).expanduser().resolve()


def _shared_agent_sources(
    root: Path,
    namespace: Path,
    config: Config,
) -> list[UsageStorageSource | UsageStorageDiagnostic]:
    sources: list[UsageStorageSource | UsageStorageDiagnostic] = []
    for agent_name, agent_config in config.agents.items():
        if agent_config.private is not None:
            continue
        relative = TableNames(agent_name).database_path(namespace / "agents" / normalize_worker_dir_part(agent_name))
        candidate = _safe_candidate(root, relative)
        if candidate is None:
            sources.append(_discovery_unavailable(relative.as_posix(), "shared_agent"))
            continue
        sources.append(
            _source(
                path=candidate,
                root=root,
                scope="shared_agent",
                agent_name=agent_name,
                config=config,
            ),
        )
    return sources


def _private_agent_sources(
    root: Path,
    namespace: Path,
    config: Config,
    storage_root: Path,
) -> list[UsageStorageSource | UsageStorageDiagnostic]:
    entries = _directory_entries(root / namespace / "private_instances")
    if isinstance(entries, UsageStorageDiagnostic):
        return [replace(entries, scope="private_agent")]
    private_agents = tuple(name for name, agent in config.agents.items() if agent.private is not None)
    sources: list[UsageStorageSource | UsageStorageDiagnostic] = []
    for worker_directory in entries:
        if _WORKER_DIRECTORY.fullmatch(worker_directory.name) is None:
            continue
        if worker_directory.is_symlink() and is_verified_private_instance_alias(storage_root, worker_directory):
            continue  # Its canonical directory is scanned separately.
        if worker_directory.is_symlink() or not worker_directory.is_dir():
            sources.append(_discovery_unavailable(worker_directory.relative_to(root).as_posix(), "private_agent"))
            continue
        # Ownership lives in primary tracking, even when sessions use a separate volume.
        try:
            owner = load_private_instance_identity(
                storage_root,
                storage_root / "private_instances" / worker_directory.name,
            )
        except (PrivateInstanceIdentityError, OSError):
            owner = None
        for agent_name in private_agents:
            relative = TableNames(agent_name).database_path(
                namespace / "private_instances" / worker_directory.name / agent_name,
            )
            candidate = _safe_candidate(root, relative)
            if candidate is None:
                sources.append(_discovery_unavailable(relative.as_posix(), "private_agent"))
                continue
            if not candidate.is_file():
                continue
            sources.append(
                _source(
                    path=candidate,
                    root=root,
                    scope="private_agent",
                    agent_name=agent_name,
                    config=config,
                    owner_id=owner.requester_id if owner is not None else None,
                ),
            )
    return sources


def _team_sources(
    root: Path,
    config: Config,
) -> list[UsageStorageSource | UsageStorageDiagnostic]:
    entries = _directory_entries(root / "teams")
    if isinstance(entries, UsageStorageDiagnostic):
        return [entries]
    sources: list[UsageStorageSource | UsageStorageDiagnostic] = []
    for directory in entries:
        storage_name = directory.name
        if _IDENTIFIER.fullmatch(storage_name) is None:
            continue
        relative = TableNames(storage_name).database_path(Path("teams") / storage_name)
        candidate = _safe_candidate(root, relative)
        if candidate is None:
            sources.append(_discovery_unavailable(relative.as_posix(), "team"))
            continue
        if not directory.is_dir() or not candidate.is_file():
            continue
        sources.append(
            _source(
                path=candidate,
                root=root,
                scope="team",
                agent_name=None,
                config=config,
            ),
        )
    return sources


def _directory_entries(path: Path) -> tuple[Path, ...] | UsageStorageDiagnostic:
    try:
        path.lstat()
    except FileNotFoundError:
        return ()
    except OSError:
        return _discovery_unavailable("admin discovery")
    if path.is_symlink() or not path.is_dir():
        return _discovery_unavailable("admin discovery")
    try:
        entries = tuple(path.iterdir())
    except OSError:
        return _discovery_unavailable("admin discovery")
    return tuple(sorted(entries, key=lambda entry: entry.name))


def _safe_candidate(root: Path, relative: Path) -> Path | None:
    current = root
    candidate = root / relative
    try:
        for part in relative.parts[:-1]:
            current /= part
            if current.is_symlink():
                return None
        if candidate.is_symlink():
            return None
        resolved = candidate.resolve()
    except OSError:
        return None  # An unsearchable directory is reported like a rejected path, not as a failed discovery.
    return resolved if resolved.is_relative_to(root) else None


def _source(
    *,
    path: Path,
    root: Path,
    scope: UsageStorageScope,
    agent_name: str | None,
    config: Config,
    owner_id: str | None = None,
) -> UsageStorageSource:
    return UsageStorageSource(
        path=path,
        path_label=path.relative_to(root).as_posix(),
        scope=scope,
        source_agent_id=agent_name,
        allowed_agent_ids=frozenset(config.agents),
        requester_isolated=scope == "private_agent",
        owner_id=owner_id,
    )


def iter_usage_storage_rows(
    source: UsageStorageSource,
    *,
    since: float | None = None,
    check_cancelled: Callable[[], None] | None = None,
) -> Iterator[UsageSessionRow | UsageStorageDiagnostic]:
    """Read each session's usage snapshots without writes.

    ``since`` reads only snapshots last updated at or after that epoch time, which leaves out the undated usage a
    session had before the ledger.

    All SQLite reads finish in bounded chunked read transactions and close the database before any row is decoded or
    yielded, so writers in ``DELETE`` journal mode can commit between chunks and caller work never holds a read lock.
    """
    stored = _load_stored_usage(source, since=since, check_cancelled=check_cancelled)
    if isinstance(stored, UsageStorageDiagnostic):
        yield stored
        return
    # A dated read visits the sessions with a usage snapshot in range, or every one when there is no ledger.
    rows = (
        [row for row in stored.sessions if row.session_id in stored.usage_by_session]
        if since is not None and stored.has_usage
        else stored.sessions
    )
    if not rows:
        return
    # Check only once a row needs it, so a database without emitted sessions reads alike in every layout.
    if stored.meta is None:
        yield _source_diagnostic(source, "unsupported_schema", "session owner unavailable")
        return
    for row in rows:
        if check_cancelled is not None:
            check_cancelled()
        try:
            yield _extract_row(
                source,
                row,
                stored.meta,
                payloads=stored.usage_by_session.get(row.session_id, ()),
                has_usage=stored.has_usage,
                since=since,
            )
        except (RecursionError, TypeError, ValueError):
            yield _source_diagnostic(source, "partial", "malformed retained session")


def _load_stored_usage(
    source: UsageStorageSource,
    *,
    since: float | None,
    check_cancelled: Callable[[], None] | None,
) -> StoredUsageRead | UsageStorageDiagnostic:
    """Finish one source read before returning rows or a content-free diagnostic."""
    if source.postgres is not None:
        return _load_postgres_usage(source, since=since, check_cancelled=check_cancelled)
    if not source.path.is_file():
        return _source_diagnostic(source, "absent", "database absent")
    if _IDENTIFIER.fullmatch(source.names.sessions) is None:
        return _source_diagnostic(source, "unsupported_schema", "session table unavailable")
    try:
        stored = read_stored_usage(source.path, source.names, since=since)
    except sqlite3.Error as error:
        return _sqlite_diagnostic(source, error)
    except OSError:
        return _source_diagnostic(source, "partial", "database unavailable")
    return _source_diagnostic(source, "unsupported_schema", stored) if isinstance(stored, str) else stored


def _load_postgres_usage(
    source: UsageStorageSource,
    *,
    since: float | None,
    check_cancelled: Callable[[], None] | None,
) -> StoredUsageRead | UsageStorageDiagnostic:
    from psycopg import Error  # noqa: PLC0415 - optional postgres extra

    assert source.store_key is not None
    assert source.postgres is not None
    try:
        read = read_postgres_usage(source.postgres, source.store_key, since=since, check_cancelled=check_cancelled)
    except (Error, OSError):
        return _source_diagnostic(source, "partial", "database unavailable")
    return read if read is not None else _source_diagnostic(source, "absent", "database absent")


def _extract_row(
    source: UsageStorageSource,
    row: StoredSession,
    meta: RecordedMeta,
    *,
    payloads: Sequence[object],
    has_usage: bool,
    since: float | None,
) -> UsageSessionRow:
    entity_kind, entity_id, version = meta
    if entity_kind not in {"agent", "team"}:
        raise ValueError
    if source.scope == "system" and (entity_kind != "agent" or entity_id != SYSTEM_USAGE_ENTITY):
        raise ValueError
    row_key = row.session_id
    row_requester = _optional_string(row.user_id)
    if not isinstance(entity_id, str) or not entity_id or not isinstance(row_key, str) or not row_key:
        raise ValueError
    runs, runs_available = (
        _read_runs(
            payloads,
            row_requester=row_requester,
            include_team_members=source.scope == "team" and entity_kind == "team",
        )
        if has_usage
        else ([], False)
    )
    return UsageSessionRow(
        source=source,
        entity_id=_bounded_string(entity_id),
        entity_kind=cast("Literal['agent', 'team']", entity_kind),
        row_key=_bounded_string(row_key),
        runs=tuple(runs),
        requester_id=row_requester,
        runs_available=runs_available,
        totals_available=since is not None or (isinstance(version, int) and version >= LEDGER_TOTALS_VERSION),
    )


def _read_runs(
    payloads: Sequence[object],
    *,
    row_requester: str | None,
    include_team_members: bool,
) -> tuple[list[UsageRunNode], bool]:
    """Decode one session's usage snapshots, reporting whether every snapshot was usable."""
    runs: list[UsageRunNode] = []
    runs_available = True
    for payload in payloads:
        try:
            run = _extract_run(
                _decoded_snapshot(payload),
                row_requester=row_requester,
                include_team_members=include_team_members,
            )
            if run is not None:
                runs.append(run)
        except (RecursionError, TypeError, ValueError):
            runs_available = False
    return runs, runs_available


def _decoded_snapshot(payload: object) -> object:
    """Decode one stored usage snapshot; a value that is not text raises as text that is not JSON does."""
    if not isinstance(payload, (str, bytes)):
        raise TypeError
    return json.loads(payload)


def _extract_run(
    raw_run: object,
    *,
    row_requester: str | None,
    include_team_members: bool,
) -> UsageRunNode | None:
    if not isinstance(raw_run, dict):
        raise TypeError
    run = cast("dict[str, object]", raw_run)
    kind = run.get("kind", "run")
    if kind not in USAGE_KINDS:
        raise ValueError
    parent_run_id = run.get("parent_run_id")
    if parent_run_id is not None:
        if not isinstance(parent_run_id, str) or not parent_run_id:
            raise TypeError
        parent_run_id = _bounded_string(parent_run_id)
        if not include_team_members:
            return None
    metadata = run.get("metadata")
    metadata_requester = (
        _optional_string(cast("dict[str, object]", metadata).get("requester_id"))
        if isinstance(metadata, dict)
        else None
    )
    metrics = run.get("metrics", {})
    if not isinstance(metrics, dict):
        raise TypeError
    run_metrics = cast("dict[str, object]", metrics)
    selected_metrics = _select_metrics(run_metrics)
    created_at = run.get("created_at")
    voice_seconds = run.get("voice_seconds") if kind == "live_voice" else None
    voice_finalized = run.get("voice_finalized", False)
    if kind == "live_voice" and (
        isinstance(voice_seconds, bool)
        or not isinstance(voice_seconds, (int, float))
        or not 0 <= voice_seconds <= sys.float_info.max
        or not isinstance(voice_finalized, bool)
    ):
        raise ValueError
    attempts = decode_provider_calls(run)
    return UsageRunNode(
        team_id=_optional_string(run.get("team_id")),
        requester_id=(
            _optional_string(run.get("user_id"))
            if kind != "run"
            else metadata_requester
            or _optional_string(run.get("user_id"))
            or (row_requester if parent_run_id is None else None)
        ),
        run_id=_optional_string(run.get("run_id")),
        parent_run_id=parent_run_id,
        model_provider=_stored_provider(run.get("model_provider")),
        model=_optional_string(run.get("model")),
        metrics=selected_metrics,
        created_at=created_at if _is_timestamp(created_at) else None,
        model_metrics=_extract_model_metrics(run_metrics.get("details")),
        requests=_extract_request_metrics(run.get("requests")),
        kind=cast("UsageKind", kind),
        voice_seconds=float(voice_seconds) if isinstance(voice_seconds, (int, float)) else None,
        voice_finalized=voice_finalized is True,
        provider_calls=attempts.value or None,
        provider_calls_complete=attempts.complete,
    )


def _extract_request_metrics(requests: object) -> tuple[UsageRequestMetrics, ...] | None:
    """Reject malformed request details independently from usable aggregate counters."""
    if not isinstance(requests, list) or not requests:
        return None
    selected: list[UsageRequestMetrics] = []
    try:
        for raw_request in requests:
            if not isinstance(raw_request, dict):
                return None
            request = cast("dict[str, object]", raw_request)
            created_at = request.get("created_at")
            metrics = request.get("metrics")
            if not _is_timestamp(created_at) or not isinstance(metrics, dict):
                return None
            if any(key in request and not _optional_string(request[key]) for key in ("model_provider", "model")):
                return None
            selected.append(
                UsageRequestMetrics(
                    created_at,
                    _select_metrics(cast("dict[str, object]", metrics)),
                    model_provider=_stored_provider(request.get("model_provider")),
                    model=_optional_string(request.get("model")),
                ),
            )
    except (TypeError, ValueError):
        return None
    return tuple(selected)


def _extract_model_metrics(details: object) -> tuple[UsageModelMetrics, ...] | None:
    """Read the per-role model lists of stored metrics details without discarding usable run totals."""
    if details is None:
        return ()
    if not isinstance(details, dict):
        return None
    models: list[UsageModelMetrics] = []
    try:
        for entries in details.values():
            if not isinstance(entries, list):
                return None
            for entry in entries:
                if not isinstance(entry, dict):
                    return None
                model_metrics = cast("dict[str, object]", entry)
                models.append(
                    UsageModelMetrics(
                        model_provider=_stored_provider(model_metrics.get("provider")),
                        model=_optional_string(model_metrics.get("id")),
                        metrics=_select_metrics(model_metrics),
                    ),
                )
    except (TypeError, ValueError):
        return None
    return tuple(models) if models else None


def _select_metrics(metrics: Mapping[str, object]) -> Mapping[str, _MetricValue]:
    selected_metrics: dict[str, _MetricValue] = {}
    for metric_name in TOKEN_FIELDS:
        value = metrics.get(metric_name)
        if isinstance(value, bool) or not isinstance(value, (int, float, str, type(None))):
            raise TypeError
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError
        if value is not None:
            selected_metrics[metric_name] = value
    return MappingProxyType(selected_metrics)


def _is_timestamp(value: object) -> TypeGuard[int | float]:
    if isinstance(value, float):
        return math.isfinite(value)
    return isinstance(value, int) and not isinstance(value, bool)


def _optional_string(value: object) -> str | None:
    return _bounded_string(value) if isinstance(value, str) and value else None


def _stored_provider(value: object) -> str | None:
    provider = _optional_string(value)
    return usage_model_key(provider, None)[0] if provider is not None else None


def _bounded_string(value: str) -> str:
    if len(value) > _MAX_STRING_LENGTH:
        raise ValueError
    return value


def _discovery_unavailable(path_label: str, scope: UsageStorageScope | None = None) -> UsageStorageDiagnostic:
    return UsageStorageDiagnostic(path_label, "partial", "source discovery unavailable", scope)


def _source_diagnostic(
    source: UsageStorageSource,
    status: Literal["absent", "busy", "corrupt", "unsupported_schema", "partial"],
    detail: str,
) -> UsageStorageDiagnostic:
    return UsageStorageDiagnostic(path_label=source.path_label, status=status, detail=detail)


def _sqlite_diagnostic(source: UsageStorageSource, error: sqlite3.Error) -> UsageStorageDiagnostic:
    message = str(error).lower()
    if "locked" in message or "busy" in message:
        return _source_diagnostic(source, "busy", "database busy")
    if "malformed" in message or "not a database" in message:
        return _source_diagnostic(source, "corrupt", "database corrupt")
    return _source_diagnostic(source, "partial", "database unavailable")


def retained_model_totals(run: UsageRunNode, totals: TokenCounts) -> dict[ModelKey, TokenCounts] | None:
    """Use detailed attribution only when it accounts for the run's token counters."""
    if run.model_metrics is None:
        return None
    if not run.model_metrics:
        return {usage_model_key(run.model_provider, run.model): totals}
    try:
        models = model_totals(
            (usage_model_key(entry.model_provider, entry.model), stored_token_counts(entry.metrics))
            for entry in run.model_metrics
        )
    except ValueError:
        return None
    return models if models and sum(models.values(), TokenCounts()) == totals else None


def retained_evidence(run: UsageRunNode, logical: BillableEvidence) -> BillableEvidence:
    """Reconcile the dates and billable counters of one admitted retained run."""
    try:
        rows = ((r.model_provider, r.model, stored_token_counts(r.metrics), r.created_at) for r in run.requests or ())
        retained = retained_requests(rows, dict(logical.models), independent=run.kind == "memory_extraction")
    except ValueError:
        retained = ()
    return interpret_evidence(logical, run.provider_calls or (), retained)
