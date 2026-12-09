"""Open the conversation store of an agent, a team scope, or the system usage ledger, converting its database once."""

from __future__ import annotations

import sqlite3
import stat
from contextlib import ExitStack, closing, suppress
from dataclasses import dataclass, replace
from functools import partial
from typing import TYPE_CHECKING

from mindroom.background_tasks import run_blocking_until_complete
from mindroom.constants import AGENT_NAME_PATTERN, resolve_session_state_root
from mindroom.database_runtime import effective_store_database
from mindroom.history.types import HistoryScope
from mindroom.logging_config import get_logger
from mindroom.requester_identity import discover_agent_instances
from mindroom.runtime_resolution import (
    record_private_instance_owner,
    resolve_agent_storage,
    resolve_recorded_private_storage,
    resolve_shared_agent_state_root,
)
from mindroom.session_storage.activity import SessionActivityScope
from mindroom.session_storage.legacy_agno3_conversion import (
    convert_conversation_database,
    migrate_configured_conversation_storage,
)
from mindroom.session_storage.legacy_session_columns import upgrade_layout
from mindroom.session_storage.postgres_backend import StoreKey, get_postgres_backend
from mindroom.session_storage.preflight import session_storage_preflight
from mindroom.session_storage.schema import (
    LOG_VERSION,
    TableNames,
    create_log_schema,
    is_current_layout,
    layout_version,
    table_names,
)
from mindroom.session_storage.store import (
    BUSY_TIMEOUT_SECONDS,
    ConversationStore,
    connect_by_name,
    connect_read_only_by_name,
    open_prepared_conversation_store,
)
from mindroom.sqlite_utils import begun
from mindroom.usage.storage import SYSTEM_USAGE_OWNER

if TYPE_CHECKING:
    from pathlib import Path

    from mindroom.config.database import ResolvedStoreDatabase
    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.runtime_resolution import ResolvedAgentExecution
    from mindroom.tool_system.worker_routing import ToolExecutionIdentity

logger = get_logger(__name__)

# The database files this process prepared, each with the device and inode it had then. A file replaced, put behind a
# link, or deleted and not yet recreated no longer matches and is prepared again at its next open. A file rewritten in
# place keeps both, and so can one deleted and recreated at its path before the next open, even by an open store's
# next operation, since SQLite creates a missing file and the filesystem may reuse the freed inode. Either then fails
# that store's operations until the next start instead of being converted, archived, or given its tables at the next
# open. Only a foreign writer such as worker code rewrites a prepared file in place, and every documented restore stops
# MindRoom first.
_PREPARED: dict[Path, tuple[int, int] | None] = {}


def session_database_settings(runtime_paths: RuntimePaths, config: Config | None = None) -> ResolvedStoreDatabase:
    """Use startup's backend even when a caller only knows the runtime paths or has reloaded config."""
    return effective_store_database(runtime_paths, "session_storage", config)


def state_store_key(storage_name: str, owner: HistoryScope) -> StoreKey:
    """Resolve the key of a non-private store."""
    source = "system" if owner == SYSTEM_USAGE_OWNER else "team" if owner.kind == "team" else "shared_agent"
    return StoreKey(f"{source}:{storage_name}", storage_name, source, owner.kind, owner.scope_id)


def agent_store_key(agent_name: str, execution: ResolvedAgentExecution) -> StoreKey:
    """Use the actual worker key, not the agent or requester alone, for a private execution."""
    if not execution.is_private:
        return state_store_key(agent_name, HistoryScope(kind="agent", scope_id=agent_name))
    identity, worker = execution.execution_identity, execution.worker_key
    if identity is None or identity.requester_id is None or worker is None:
        msg = "Private conversation storage requires a resolved worker and requester"
        raise ValueError(msg)
    return StoreKey(
        f"private_agent:{worker}:{agent_name}",
        agent_name,
        "private_agent",
        "agent",
        agent_name,
        identity.requester_id,
    )


def create_state_storage(
    storage_name: str,
    state_root: Path,
    owner: HistoryScope,
    *,
    runtime_paths: RuntimePaths | None = None,
    config: Config | None = None,
) -> ConversationStore:
    """Open the conversation database ``<state_root>/sessions/<storage_name>.db`` that ``owner`` owns, converted first.

    ``owner`` is the agent, team scope, or system usage ledger every session in it belongs to. The first open of the
    file in this process prepares it under the recovery lock, in order: a database missing required session columns
    is archived, a database in an older layout converts, a new one gets every table with ``owner`` recorded, and only
    then does the conversation store open it. A later open that finds the same file, a regular file in a real sessions
    directory, returns its store at once.
    """
    names = TableNames(storage_name)
    db_path = names.database_path(state_root)
    if (
        runtime_paths is not None
        and (settings := session_database_settings(runtime_paths, config)).backend == "postgres"
    ):
        return ConversationStore.from_database(db_path, settings, state_store_key(storage_name, owner))
    if (identity := _file_identity(db_path)) is not None and _PREPARED.get(db_path) == identity:
        return ConversationStore(db_path)
    with session_storage_preflight(state_root, names, timeout_seconds=BUSY_TIMEOUT_SECONDS):
        db_path.parent.mkdir(parents=True, exist_ok=True)
        prepare_conversation_database(db_path, names, owner)
        _PREPARED[db_path] = _file_identity(db_path)
        return ConversationStore(db_path)


def _file_identity(path: Path) -> tuple[int, int] | None:
    """Return the device and inode of ``path`` when it is a regular file in a directory, neither a link; else None."""
    try:
        directory, database = path.parent.lstat(), path.lstat()
    except OSError:
        return None
    if not (stat.S_ISDIR(directory.st_mode) and stat.S_ISREG(database.st_mode)):
        return None
    return database.st_dev, database.st_ino


def create_agent_state_storage(agent_name: str, state_root: Path) -> ConversationStore:
    """Open a shared agent's local conversation store."""
    return create_state_storage(agent_name, state_root, HistoryScope(kind="agent", scope_id=agent_name))


def prepare_conversation_database(path: Path, names: TableNames, owner: HistoryScope) -> None:
    """Bring the database at ``path``, which ``owner`` owns, to the current layout before a store opens it.

    The connection follows no link to the file (``connect_by_name``). A database in the current layout costs reading
    its layout version, and converts once when that is an older one (``upgrade_layout``); a new or empty one gets every
    table, and one that holds older tables is handed to the one-way conversion.
    """
    with ExitStack() as descriptors, closing(connect_by_name(path)) as connection:
        if (version := layout_version(connection, names)) is not None:
            if version < LOG_VERSION:
                upgrade_layout(connection, path, names, descriptors, owner)
            return
        if not table_names(connection):
            _create_tables(connection, names, owner)
        if not is_current_layout(connection, names):
            convert_conversation_database(connection, path, names, descriptors, owner=owner)


def _create_tables(connection: sqlite3.Connection, names: TableNames, owner: HistoryScope) -> None:
    # Asked again under the lock: another opener may have created or converted the file meanwhile.
    with begun(connection, write=True):
        if not table_names(connection):
            create_log_schema(connection, names, owner)


def create_session_storage(
    agent_name: str,
    config: Config,
    runtime_paths: RuntimePaths,
    execution_identity: ToolExecutionIdentity | None,
) -> ConversationStore:
    """Open one agent's conversation store in its resolved shared or private scope."""
    resolved = resolve_agent_storage(agent_name, config, runtime_paths, execution_identity=execution_identity)
    settings = session_database_settings(runtime_paths, config)
    # Local owner records are also needed for workspace/worker discovery; read-only probes skip this path.
    record_private_instance_owner(agent_name, resolved.execution, runtime_paths)
    identity = resolved.execution.execution_identity
    scope = SessionActivityScope(
        storage_root=runtime_paths.storage_root.expanduser().resolve(),
        owner=HistoryScope(kind="agent", scope_id=agent_name),
        requester_id=identity.requester_id if resolved.execution.is_private and identity is not None else None,
    )
    if resolved.execution.policy.private_workspace_enabled:
        # Discovery must find the instance even when its sessions are stored off-volume or in PostgreSQL.
        resolved.state_root.mkdir(mode=0o700, parents=True, exist_ok=True)
    if settings.backend == "postgres":
        store = ConversationStore.from_database(
            TableNames(agent_name).database_path(resolved.session_state_root),
            settings,
            agent_store_key(agent_name, resolved.execution),
        )
    else:
        store = create_agent_state_storage(agent_name, resolved.session_state_root)
    return replace(store, activity_scope=scope)


def probe_agent_postgres_storage(
    agent_name: str,
    config: Config,
    runtime_paths: RuntimePaths,
    execution_identity: ToolExecutionIdentity | None,
) -> ConversationStore | None:
    """Resolve a private or shared store without registering its owner in the catalog or on disk."""
    resolved = resolve_agent_storage(agent_name, config, runtime_paths, execution_identity=execution_identity)
    return postgres_state_storage(
        TableNames(agent_name).database_path(resolved.session_state_root),
        session_database_settings(runtime_paths, config),
        agent_store_key(agent_name, resolved.execution),
    )


def probe_agent_storage(
    agent_name: str,
    config: Config,
    runtime_paths: RuntimePaths,
    execution_identity: ToolExecutionIdentity,
) -> ConversationStore | None:
    """Find existing session storage without preparing the store or registering its owner."""
    if not AGENT_NAME_PATTERN.fullmatch(agent_name):
        msg = "Invalid agent name for session storage inspection"
        raise ValueError(msg)
    resolved = resolve_agent_storage(
        agent_name,
        config,
        runtime_paths,
        execution_identity=execution_identity,
    )
    names = TableNames(agent_name)
    path = names.database_path(resolved.session_state_root)
    settings = session_database_settings(runtime_paths, config)
    if settings.backend == "postgres":
        return postgres_state_storage(path, settings, agent_store_key(agent_name, resolved.execution))
    connection = connect_read_only_by_name(path)
    if connection is None:
        return None
    with closing(connection):
        try:
            version = layout_version(connection, names)
        except ValueError:
            # A missing or malformed singleton layout marker is not a prepared store.
            return None
    if version != LOG_VERSION:
        return None
    return ConversationStore(path, read_only=True, read_timeout=BUSY_TIMEOUT_SECONDS)


def postgres_state_storage(
    path: Path,
    settings: ResolvedStoreDatabase,
    key: StoreKey,
) -> ConversationStore | None:
    """Open a read-only PostgreSQL store without creating its schema."""
    backend = get_postgres_backend(settings, initialize=False)
    return None if backend is None else ConversationStore(path, read_only=True, postgres=backend, store_key=key)


def agent_session_database_path(
    agent_name: str,
    config: Config,
    runtime_paths: RuntimePaths,
    execution_identity: ToolExecutionIdentity | None,
) -> Path:
    """Return the database file ``create_session_storage`` opens for this agent, resolved without creating anything."""
    resolved_storage = resolve_agent_storage(agent_name, config, runtime_paths, execution_identity=execution_identity)
    return TableNames(agent_name).database_path(resolved_storage.session_state_root)


@dataclass(frozen=True)
class _ProgressDatabases:
    paths: dict[str, Path | None]  # Canonical storage-relative keys; None means ownership is blocked.
    unlisted_private_agents: set[str]
    unresolved_shared_root: bool

    def unlisted_private_key(self, key: str) -> bool:
        parts = key.split("/")
        return (
            len(parts) == 3
            and parts[0] == "private_instances"
            and parts[1] not in {"", ".", ".."}
            and parts[2] in self.unlisted_private_agents
        )

    @property
    def opaque_uncertainty(self) -> bool:
        return bool(self.unlisted_private_agents) or self.unresolved_shared_root


def configured_progress_databases(config: Config, runtime_paths: RuntimePaths) -> _ProgressDatabases:
    """Index all potential owners of history cursors, including disabled agents and peers without a DB."""
    root = runtime_paths.storage_root
    agent_state = root / "agent_state"
    listing = discover_agent_instances(config, runtime_paths, config.agents)
    uncertain = set(listing.uncertain_scopes)
    paths: dict[str, Path | None] = {}
    verified_private: set[str] = set()
    unresolved_shared_root = False
    for agent, requester in listing.instances:
        if requester is None:
            session_root = None
            try:
                state_root = resolve_shared_agent_state_root(agent, runtime_paths)
                if not state_root.is_relative_to(agent_state):
                    continue  # An external target cannot own a storage-relative cursor.
                # Non-strict resolution allows missing roots, but must not hide EACCES or a link loop.
                with suppress(FileNotFoundError):
                    state_root.stat()
            except (OSError, ValueError, RuntimeError) as exc:
                logger.warning("Could not resolve a shared progress owner", agent=agent, error=str(exc))
                unresolved_shared_root = True
                continue
        else:
            resolved, failed_owner = resolve_recorded_private_storage(agent, requester, config, runtime_paths)
            if failed_owner is not None:
                uncertain.add(failed_owner)
            if resolved is None:
                continue
            state_root, session_root = resolved.state_root, resolved.session_state_root
        key = state_root.relative_to(agent_state).as_posix()  # Legacy cursors name logical scopes.
        if requester is not None:
            verified_private.add(key)
        try:
            session_root = session_root or resolve_session_state_root(state_root, runtime_paths)
            database = TableNames(agent).database_path(session_root)
        except (OSError, ValueError, RuntimeError) as exc:
            logger.warning("Could not resolve a progress owner's session database path", agent=agent, error=str(exc))
            database = None
        # A known but inaccessible owner still counts as an owner when detecting collisions.
        paths[key] = None if key in paths else database

    databases = _ProgressDatabases(
        paths,
        {agent for agent, scope in uncertain if scope is None or not scope.is_relative_to(root)},
        unresolved_shared_root,
    )
    # A shared link can point into an unreadable private scope. An exact, unique private proof wins over
    # incidental discovery failures (e.g. stat of a normalized alias), but never over another verified owner.
    localized = {
        (scope / agent).relative_to(root).as_posix()
        for agent, scope in uncertain
        if scope is not None and scope.is_relative_to(root)
    }
    unlisted = {key for key in paths if databases.unlisted_private_key(key)}
    paths.update(dict.fromkeys((localized | unlisted) - verified_private))
    return databases


def open_progress_database(path: Path, blocker: str, blockers: list[str] | None) -> ConversationStore | None:
    """Open a prepared DB; a proof failure for a configured owner must withhold the format stamp."""
    try:
        return open_prepared_conversation_store(path)
    except (OSError, sqlite3.Error, ValueError) as exc:
        if blockers is not None:
            blockers.append(blocker)
        logger.warning(blocker, error=str(exc))
        return None


async def prepare_configured_conversation_storage(
    runtime_paths: RuntimePaths,
    config: Config,
    *,
    blockers: list[str] | None = None,
) -> None:
    """Prepare existing configured agent and team databases before translating older progress cursors."""
    settings = session_database_settings(runtime_paths, config)
    if settings.backend == "postgres":
        await run_blocking_until_complete(partial(get_postgres_backend, settings, verify=True))
    await migrate_configured_conversation_storage(
        runtime_paths,
        config,
        agent_session_database_path,
        blockers=blockers,
        defer=settings.backend == "postgres",
    )


__all__ = [
    "agent_session_database_path",
    "agent_store_key",
    "configured_progress_databases",
    "create_agent_state_storage",
    "create_session_storage",
    "create_state_storage",
    "open_progress_database",
    "postgres_state_storage",
    "prepare_configured_conversation_storage",
    "prepare_conversation_database",
    "probe_agent_postgres_storage",
    "probe_agent_storage",
    "session_database_settings",
    "state_store_key",
]
