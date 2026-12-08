"""Open the conversation store of an agent, a team scope, or the system usage ledger, converting its database once."""

from __future__ import annotations

import stat
from contextlib import ExitStack, closing
from dataclasses import replace
from typing import TYPE_CHECKING

from mindroom.history.types import HistoryScope
from mindroom.requester_identity import agent_execution_instances
from mindroom.runtime_resolution import record_private_instance_owner, resolve_agent_storage
from mindroom.session_storage.activity import SessionActivityScope
from mindroom.session_storage.legacy_agno3_conversion import (
    convert_conversation_database,
    migrate_configured_conversation_storage,
)
from mindroom.session_storage.legacy_session_columns import upgrade_layout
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
    AmbiguousConversationDatabaseError,
    ConversationStore,
    connect_by_name,
)
from mindroom.sqlite_utils import begun
from mindroom.tool_system.worker_routing import private_instances_root_path

if TYPE_CHECKING:
    import sqlite3
    from pathlib import Path

    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.tool_system.worker_routing import ToolExecutionIdentity


# The database files this process prepared, each with the device and inode it had then. A file replaced, put behind a
# link, or deleted and not yet recreated no longer matches and is prepared again at its next open. A file rewritten in
# place keeps both, and so can one deleted and recreated at its path before the next open, even by an open store's
# next operation, since SQLite creates a missing file and the filesystem may reuse the freed inode. Either then fails
# that store's operations until the next start instead of being converted, archived, or given its tables at the next
# open. Only a foreign writer such as worker code rewrites a prepared file in place, and every documented restore stops
# MindRoom first.
_PREPARED: dict[Path, tuple[int, int] | None] = {}


def create_state_storage(storage_name: str, state_root: Path, owner: HistoryScope) -> ConversationStore:
    """Open the conversation database ``<state_root>/sessions/<storage_name>.db`` that ``owner`` owns, converted first.

    ``owner`` is the agent, team scope, or system usage ledger every session in it belongs to. The first open of the
    file in this process prepares it under the recovery lock, in order: a database missing required session columns
    is archived, a database in an older layout converts, a new one gets every table with ``owner`` recorded, and only
    then does the conversation store open it. A later open that finds the same file, a regular file in a real sessions
    directory, returns its store at once.
    """
    names = TableNames(storage_name)
    db_path = names.database_path(state_root)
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
    """Open agent ``agent_name``'s conversation database as ``create_state_storage`` does."""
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
    """Open one agent's conversation store, in the private state root its execution identity resolves to."""
    resolved_storage = resolve_agent_storage(agent_name, config, runtime_paths, execution_identity=execution_identity)
    # A turn can read its session before it builds the agent, which is the other place this record is written.
    record_private_instance_owner(agent_name, resolved_storage.execution, runtime_paths)
    identity = resolved_storage.execution.execution_identity
    scope = SessionActivityScope(
        storage_root=runtime_paths.storage_root.expanduser().resolve(),
        owner=HistoryScope(kind="agent", scope_id=agent_name),
        requester_id=identity.requester_id if resolved_storage.execution.is_private and identity is not None else None,
    )
    return replace(create_agent_state_storage(agent_name, resolved_storage.session_state_root), activity_scope=scope)


def agent_session_database_path(
    agent_name: str,
    config: Config,
    runtime_paths: RuntimePaths,
    execution_identity: ToolExecutionIdentity | None,
) -> Path:
    """Return the database file ``create_session_storage`` opens for this agent, resolved without creating anything."""
    resolved_storage = resolve_agent_storage(agent_name, config, runtime_paths, execution_identity=execution_identity)
    return TableNames(agent_name).database_path(resolved_storage.session_state_root)


def require_unambiguous_agent_progress_owner(
    agent_name: str,
    config: Config,
    runtime_paths: RuntimePaths,
    execution_identity: ToolExecutionIdentity | None,
) -> None:
    """Refuse legacy progress translation when another configured agent shares its canonical state root."""
    state_root = resolve_agent_storage(agent_name, config, runtime_paths, execution_identity).state_root
    # Like startup's progress scopes, use the primary state root, not the (possibly relocated) session DB path.
    # A shared agent's state path can resolve through a link to a private root. Only the exact leaf can be its
    # private peer: private state roots themselves reject links.
    private_root = state_root.parent.parent == private_instances_root_path(runtime_paths.storage_root)
    candidates = (
        name
        for name, agent in config.agents.items()
        if name != agent_name and (agent.private is None or (private_root and name == state_root.name))
    )
    for name, identity in agent_execution_instances(config, runtime_paths, candidates):
        try:
            other = resolve_agent_storage(name, config, runtime_paths, identity)
        except ValueError:
            # An invalid scope cannot establish ownership, just as in configured startup discovery.
            continue
        if other.state_root == state_root:
            msg = f"Ambiguous conversation database: {agent_name!r} and {name!r} share state root {state_root}"
            raise AmbiguousConversationDatabaseError(msg)


async def prepare_configured_conversation_storage(
    runtime_paths: RuntimePaths,
    config: Config,
    *,
    blockers: list[str] | None = None,
) -> None:
    """Prepare existing configured agent and team databases before translating older progress cursors."""
    await migrate_configured_conversation_storage(runtime_paths, config, agent_session_database_path, blockers=blockers)


__all__ = [
    "agent_session_database_path",
    "create_agent_state_storage",
    "create_session_storage",
    "create_state_storage",
    "prepare_configured_conversation_storage",
    "prepare_conversation_database",
    "require_unambiguous_agent_progress_owner",
]
