"""The one-way conversion of a conversation database from the Agno layout to the current layout.

A store's open (``agent_storage.prepare_conversation_database``) hands this module a database that holds tables but not
the current layout, and the startup sweep hands it every such database under the session state root. Each converts in
one write transaction, after the byte-for-byte backup beside it (``legacy_conversion_backup``), so a crash or an error
leaves the file as it was and the next open converts it again.

Legacy databases from earlier releases are untrusted input. Startup discovery follows no links to sessions directories
or database files. Conversion reads non-UTF-8 text with replacement characters, decodes each run row on its own, and
leaves out rows it cannot read, which the backup keeps.
"""

from __future__ import annotations

import json
import math
import os
import sqlite3
import stat
import sys
import time
from bisect import bisect_right
from contextlib import ExitStack, closing
from dataclasses import dataclass, field
from functools import partial
from itertools import count
from typing import TYPE_CHECKING, Any, Literal, cast

from mindroom.background_tasks import run_blocking_until_complete
from mindroom.constants import (
    AGENT_NAME_PATTERN,
    agent_session_namespace_for_roots,
    normalize_worker_dir_part,
    resolve_session_state_root,
)
from mindroom.history.legacy_stored_tool_calls import repair_legacy_tool_calls
from mindroom.history.types import HistoryScope, with_force_compaction
from mindroom.llm.messages import Message
from mindroom.llm.runs import RunRecord, RunStatus, TeamRunRecord
from mindroom.logging_config import get_logger
from mindroom.path_confinement import OS_NOISE_ENTRY_NAMES
from mindroom.requester_identity import agent_execution_instances
from mindroom.session_storage.codec import decode_json, decoded_mapping, run_kind, seen_event_ids, source_event_ids
from mindroom.session_storage.legacy_agent_session_owners import adopt_agent_session_owners
from mindroom.session_storage.legacy_agno2_runs import stored_timestamp
from mindroom.session_storage.legacy_agno3_schema import (
    AGNO_SCHEMA_VERSIONS_TABLE,
    READ_SESSION_COLUMNS,
    AgnoTableNames,
    agno_schema_sql,
    run_from_row,
)
from mindroom.session_storage.legacy_compaction_state import adopt_summary_rows, adoption_copy_bytes
from mindroom.session_storage.legacy_conversion_backup import leave_write_ahead_log, write_conversion_backup
from mindroom.session_storage.legacy_session_columns import (
    convert_session_columns,
    finish_layout,
    stored_counts,
    team_owner,
    upgrade_layout,
)
from mindroom.session_storage.legacy_usage_ledger import seed_usage_ledger
from mindroom.session_storage.schema import (
    LOG_VERSION,
    OWNER_VERSION,
    TableNames,
    create_log_schema,
    folded_messages_index_sql,
    is_current_layout,
    layout_version,
    quote_identifier,
    table_columns,
    table_names,
)
from mindroom.session_storage.store import (
    connect_conversation_database,
    connect_read_only_conversation_database,
    database_owner,
    flag_folded,
    set_visible_messages,
    upsert_run,
)
from mindroom.sqlite_utils import begun
from mindroom.usage.storage import SYSTEM_USAGE_OWNER, SYSTEM_USAGE_STORAGE_NAME

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Iterator, Mapping
    from pathlib import Path

    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.llm.runs import AnyRunRecord, ToolExecution
    from mindroom.tool_system.worker_routing import ToolExecutionIdentity

logger = get_logger(__name__)

# The suffix of the backup a database in the Agno layout gets before its conversion.
_BACKUP_SUFFIX = ".pre-storage-v2"
# Startup skips a locked database at once; its owner converts it with the full timeout when it next opens it.
_STARTUP_LOCK_TIMEOUT_SECONDS = 0.0
# The dropped Agno tables leave their pages free; compacting the file pays off once they are a quarter of it.
_COMPACT_FREE_SHARE = 0.25

# Only the startup sweeps share this cache. An ordinary store open still runs its own preflight.
type StartupConversationPreparations = set[tuple[Path, bool]]


def should_sweep_startup_sqlite(backend: Literal["sqlite", "postgres"], *, session_v2_converged: bool) -> bool:
    """Sweep live SQLite stores and check retained SQLite on PostgreSQL only until the session volume reaches v2."""
    return backend == "sqlite" or not session_v2_converged


def convert_conversation_database(
    connection: sqlite3.Connection,
    path: Path,
    names: TableNames,
    descriptors: ExitStack,
    *,
    owner: HistoryScope,
) -> None:
    """Convert the database ``connection`` holds open at ``path``, in an older layout, to the current layout.

    In one ``BEGIN IMMEDIATE``: the backup, the Agno-era steps (usage ledger seeding, summary-row adoption with Agno 2
    blob runs and positions), the conversion, the drop of the Agno tables, the log tables and the meta row, which
    records the current version and ``owner``, once an agent ``owner``'s session rows name it
    (``adopt_agent_session_owners``), the sessions table's conversion (``convert_session_columns``), and the steps
    from version 4 to the current one (``finish_layout``). A file in write-ahead-log mode returns to the rollback
    journal first, which checkpoints its log. The file is then compacted when that pays off (``_compact``), and
    its conversion is logged.
    ``descriptors`` takes the backup's descriptor of the file, which the caller closes after ``connection``.
    """
    leave_write_ahead_log(connection, path)
    started = time.monotonic()
    with begun(connection, write=True):
        # Asked again under the lock: another opener may have converted the file while this one waited, and backing up
        # the converted file would replace the original's backup.
        if is_current_layout(connection, names):
            return
        # SQLite can store invalid UTF-8 as text; the conversion's own connection reads it.
        connection.text_factory = _TEXT_WITH_REPLACEMENT_CHARACTERS
        held_sessions = names.sessions in table_names(connection)
        _convert(connection, AgnoTableNames(names.storage_name), path, descriptors, owner)
        if held_sessions:
            if owner.kind == "agent":
                adopt_agent_session_owners(connection, names, owner.scope_id)
            convert_session_columns(connection, names)
        finish_layout(connection, names, OWNER_VERSION)
        runs, messages = stored_counts(connection, names)
    compacted = _compact(connection, path)
    logger.info(
        "conversation_converted",
        path=str(path),
        runs=runs,
        messages=messages,
        compacted=compacted,
        duration_seconds=round(time.monotonic() - started, 3),
    )


def _compact(connection: sqlite3.Connection, path: Path) -> bool:
    """``VACUUM`` the converted file once the dropped tables left a quarter of it free and its directory has room.

    ``VACUUM`` writes a rollback journal of the compacted size beside the file and a temporary copy of the same size,
    which shares the directory's filesystem unless SQLite's temporary directory lies elsewhere, so it needs twice the
    live pages free beyond what the conversion's own check covered. Without that room the file keeps its free pages,
    which later writes reuse. Returns whether the file was compacted.
    """
    page_size, pages, free = (
        connection.execute(f"PRAGMA {pragma}").fetchone()[0] for pragma in ("page_size", "page_count", "freelist_count")
    )
    if free < pages * _COMPACT_FREE_SHARE:
        return False
    status = os.statvfs(path.parent)
    if status.f_bavail * status.f_frsize < 2 * (pages - free) * page_size:
        return False
    try:
        connection.execute("VACUUM")
    except sqlite3.Error as error:
        # The conversion is committed, and a failed VACUUM leaves the file as it was, so the open goes on.
        logger.warning("conversation_compaction_failed", path=str(path), error=str(error))
        return False
    return True


async def migrate_conversation_storage(
    runtime_paths: RuntimePaths,
    *,
    blockers: list[str] | None = None,
    defer: bool = False,
    completed: StartupConversationPreparations | None = None,
) -> None:
    """Convert conversation databases under the session root, or report pending conversions without writing."""
    await run_blocking_until_complete(
        partial(_migrate_databases, defer=defer, completed=completed),
        runtime_paths,
        blockers,
    )


async def migrate_configured_conversation_storage(
    runtime_paths: RuntimePaths,
    config: Config,
    database_path: Callable[[str, Config, RuntimePaths, ToolExecutionIdentity | None], Path],
    *,
    blockers: list[str] | None = None,
    defer: bool = False,
    completed: StartupConversationPreparations | None = None,
) -> None:
    """Prepare existing configured databases the directory-based sweep could not identify."""
    await run_blocking_until_complete(
        partial(_migrate_configured_databases, defer=defer, completed=completed),
        runtime_paths,
        config,
        database_path,
        blockers,
    )


def _path_mode(path: Path) -> int:
    """Probe a startup path without following links or mistaking an I/O error for absence."""
    try:
        return path.lstat().st_mode
    except (FileNotFoundError, NotADirectoryError):
        return 0


def _prepare_discovered_database(
    path: Path,
    names: TableNames,
    owner: HistoryScope | None,
    blockers: list[str] | None,
    *,
    defer: bool,
    completed: StartupConversationPreparations | None,
) -> None:
    """Prepare an existing database at most once per startup for the same read/write mode."""
    if not _is_startup_database(path):
        return
    key = (path.resolve(), defer)
    if completed is not None and key in completed:
        return
    if _prepare_at_startup(path, names, owner, blockers, defer=defer) and completed is not None:
        completed.add(key)


def _is_startup_database(path: Path) -> bool:
    """Check for a regular database without following links; malformed paths block the stamp."""
    parent_mode = _path_mode(path.parent)
    if not parent_mode:
        return False
    if not stat.S_ISDIR(parent_mode):
        msg = f"Refusing to open non-directory sessions path: {path.parent}"
        raise ValueError(msg)
    mode = _path_mode(path)
    if not mode:
        return False
    if not stat.S_ISREG(mode):
        msg = f"Refusing to open non-regular conversation database: {path}"
        raise ValueError(msg)
    return True


# LEGACY_COMPAT: Released conversation DBs whose names or owners the directory sweep cannot infer.
# Legacy format and last releases: Agno 3 until v2026.10.608 and older owned layouts through v2026.10.725.
# Handling: After config loads, resolve each verified agent instance's or configured team's canonical DB path.
# Convert existing regular DBs; do not create a DB or follow a linked DB or sessions dir.
# Coverage: tests/test_startup_convergence.py::test_post_config_sweep_upgrades_a_released_sibling_database and
# tests/test_startup_convergence.py::test_post_config_sweep_upgrades_an_empty_configured_team_database.
def _migrate_configured_databases(
    runtime_paths: RuntimePaths,
    config: Config,
    database_path: Callable[[str, Config, RuntimePaths, ToolExecutionIdentity | None], Path],
    blockers: list[str] | None,
    *,
    defer: bool,
    completed: StartupConversationPreparations | None,
) -> None:
    for agent, identity in agent_execution_instances(config, runtime_paths, config.agents):
        try:
            path = database_path(agent, config, runtime_paths, identity)
            _prepare_discovered_database(
                path,
                TableNames(agent),
                HistoryScope(kind="agent", scope_id=agent),
                blockers,
                defer=defer,
                completed=completed,
            )
        except Exception as exc:
            if blockers is not None:
                blockers.append(f"conversation_storage: skipped agent {agent}: {type(exc).__name__}")
            logger.warning("Configured conversation database conversion skipped", agent=agent, error=str(exc))
    for team_name in config.teams:
        try:
            scope = HistoryScope(kind="team", scope_id=team_name)
            names = TableNames.of_team(scope)
            state_root = resolve_session_state_root(
                runtime_paths.storage_root / "teams" / names.storage_name,
                runtime_paths,
            )
            path = names.database_path(state_root)
            _prepare_discovered_database(path, names, scope, blockers, defer=defer, completed=completed)
        except Exception as exc:
            if blockers is not None:
                blockers.append(f"conversation_storage: skipped team {team_name}: {type(exc).__name__}")
            logger.warning("Configured conversation database conversion skipped", team=team_name, error=str(exc))


def _migrate_databases(
    runtime_paths: RuntimePaths,
    blockers: list[str] | None,
    *,
    defer: bool,
    completed: StartupConversationPreparations | None,
) -> None:
    root = resolve_session_state_root(runtime_paths.storage_root, runtime_paths)
    agent_root = agent_session_namespace_for_roots(runtime_paths.storage_root, root)
    stores: list[tuple[Path, TableNames, HistoryScope | None]] = [
        (directory, names, HistoryScope(kind="agent", scope_id=names.storage_name))
        for directory in _directories(agent_root / "agents", blockers)
        for names in _shared_agent_databases(directory, blockers)
    ]
    for scope in _directories(agent_root / "private_instances", blockers):
        stores.extend(
            (directory, TableNames(directory.name), HistoryScope(kind="agent", scope_id=directory.name))
            for directory in _directories(scope, blockers)
        )
    # A team scope's directory is named after a digest of its scope, so its rows name the owner.
    stores.extend((directory, TableNames(directory.name), None) for directory in _directories(root / "teams", blockers))
    # The system usage store, which records internal provider calls, is a conversation database of its own.
    system = root / SYSTEM_USAGE_STORAGE_NAME
    try:
        if stat.S_ISDIR(_path_mode(system)):
            stores.append((system, TableNames(system.name), SYSTEM_USAGE_OWNER))
    except OSError as error:
        if blockers is not None:
            blockers.append(f"conversation_storage: cannot inspect {system}")
        logger.warning("conversation_conversion_skipped_store", path=str(system), error=str(error))
    for directory, names, owner in stores:
        path = names.database_path(directory)
        try:
            # A store that never wrote has no database to convert; its first open creates one.
            _prepare_discovered_database(path, names, owner, blockers, defer=defer, completed=completed)
        except Exception as error:
            # An unreadable, locked, or malformed store should fail on its own, not stop all of startup.
            if blockers is not None:
                blockers.append(f"conversation_storage: skipped {path}")
            logger.warning("conversation_conversion_skipped_store", path=str(path), error=str(error))


def _shared_agent_databases(directory: Path, blockers: list[str] | None) -> list[TableNames]:
    """Shared state directories normalize agent names, but their database names keep the original spelling."""
    names = {directory.name}
    sessions = TableNames(directory.name).database_path(directory).parent
    try:
        if stat.S_ISDIR(_path_mode(sessions)):
            for candidate in sessions.iterdir():
                if candidate.suffix != ".db":
                    continue
                name = TableNames.of_database(candidate).storage_name
                if AGENT_NAME_PATTERN.fullmatch(name) and normalize_worker_dir_part(name) == directory.name:
                    names.add(name)
    except OSError as error:
        if blockers is not None:
            blockers.append(f"conversation_storage: cannot list {sessions}")
        logger.warning("Could not list shared agent session databases", path=str(sessions), error=str(error))
    return [TableNames(name) for name in sorted(names)]


def _prepare_at_startup(
    path: Path,
    names: TableNames,
    owner: HistoryScope | None,
    blockers: list[str] | None,
    *,
    defer: bool,
) -> bool:
    """Return whether preparation finished without a deferred conversion or stamp blocker."""
    connection = (
        connect_read_only_conversation_database(path, timeout=_STARTUP_LOCK_TIMEOUT_SECONDS)
        if defer
        else connect_conversation_database(path, timeout=_STARTUP_LOCK_TIMEOUT_SECONDS, create=False)
    )
    if connection is None:
        return False
    with ExitStack() as descriptors, closing(connection):
        version = layout_version(connection, names)
        if version == LOG_VERSION and not defer:
            connection.execute(folded_messages_index_sql(names))
        if (version is not None and version >= LOG_VERSION) or not table_names(connection):
            return True
        if defer:
            if blockers is not None:
                blockers.append(f"conversation_storage: start with session_storage.backend=sqlite to convert {path}")
            return False
        if version is not None and version >= OWNER_VERSION:
            # The meta row names the owner from version 4 on, and a team's rows no longer do.
            owner = database_owner(connection, names)
        owner = owner or team_owner(connection, names)
        if owner is None:
            # An unnamed team DB needs the configured sweep or that scope's next store open.
            return False
        if version is not None:
            upgrade_layout(connection, path, names, descriptors, owner)
        else:
            convert_conversation_database(connection, path, names, descriptors, owner=owner)
    return True


def _directories(root: Path, blockers: list[str] | None) -> list[Path]:
    try:
        if not stat.S_ISDIR(_path_mode(root)):
            return []
        return [
            child
            for child in sorted(root.iterdir())
            if child.name not in OS_NOISE_ENTRY_NAMES and stat.S_ISDIR(_path_mode(child))
        ]
    except OSError as error:
        # Skip stores beneath an unlistable directory instead of stopping startup.
        if blockers is not None:
            blockers.append(f"conversation_storage: cannot list {root}")
        logger.warning("conversation_conversion_skipped_store", path=str(root), error=str(error))
        return []


# Decodes non-UTF-8 text from legacy databases with replacement characters instead of failing the read.
_TEXT_WITH_REPLACEMENT_CHARACTERS = partial(str, encoding="utf-8", errors="replace")


def _convert(
    connection: sqlite3.Connection,
    names: AgnoTableNames,
    path: Path,
    descriptors: ExitStack,
    owner: HistoryScope,
) -> None:
    """Convert the runs in the caller's write transaction; one without a sessions table only gets the current tables."""
    tables = table_names(connection)
    # The backup takes the file's size and the converted file grows by about as much again before compaction:
    # measured at up to 2.2 times the size in all (a 391 MB database's backup and an 860 MB converted file), so two and a
    # half times leaves a margin. Copying Agno 2 blobs or archived runs first journals about their size again: measured
    # at 2.94 times with 80% of the runs archived and 3.16 times with every run in blobs.
    write_conversion_backup(
        path,
        descriptors,
        suffix=_BACKUP_SUFFIX,
        size_factor=2.5,
        copied_bytes=adoption_copy_bytes(connection, names),
    )
    if names.sessions in tables:
        _session_text_as_utf8(connection, names)
        _session_json_encoded_once(connection, names)
        seed_usage_ledger(connection, names)
        adopt_summary_rows(connection, names)
        _fold_force_requests(connection, names, owner)
        # Every Agno table then exists, so each step reads its rows from it.
        for statement in agno_schema_sql(names):
            connection.execute(statement)
    create_log_schema(connection, names, owner)
    if names.sessions not in tables:
        return
    seqs = count(1)
    for (session_id,) in connection.execute(
        f"SELECT session_id FROM {quote_identifier(names.sessions)} ORDER BY session_id",  # noqa: S608
    ).fetchall():
        places = _convert_runs(connection, names, session_id, seqs, path)
        for row in _summary_rows(connection, names, session_id):
            _convert_summary(connection, names, session_id, row, places)
            _convert_segment(connection, names, session_id, row, places)
    _copy_removed(connection, names)
    _drop_agno_tables(connection, names)
    _write_meta(connection, names, next(seqs))


# LEGACY_COMPAT: Agno 2 session columns encoded twice, as the storage v2 conversion finds them.
# Legacy format: `session_data`, `metadata`, or `summary` holding the JSON text of their JSON (a JSON string holding
# the value), which Agno 2 wrote and a row kept until a later release rewrote the column.
# Last legacy release: v2026.9.11 (agno 2.6.12); replacement: v2026.9.12 (agno 3.0.5) wrote each column's JSON once.
# Handling: Before any other step reads them, each such column is stored encoded once, so the conversion's steps and
# every later load decode it once; a column that does not decode stays as stored, which a load reads as unreadable.
# Coverage: tests/session_storage/test_legacy_agno3_conversion.py::test_session_columns_encoded_twice_are_stored_once
# and tests/session_storage/test_legacy_compaction_state.py::test_opening_storage_reads_double_encoded_legacy_metadata.
def _session_json_encoded_once(connection: sqlite3.Connection, names: AgnoTableNames) -> None:
    sessions = quote_identifier(names.sessions)
    present = table_columns(connection, names.sessions)
    columns = [column for column in ("session_data", "metadata", "summary") if column in present]
    rows = connection.execute(f"SELECT session_id, {', '.join(columns)} FROM {sessions}").fetchall()  # noqa: S608
    for session_id, *values in rows:
        for column, raw in zip(columns, values, strict=True):
            if (encoded := _encoded_once(raw)) is not None:
                connection.execute(
                    f"UPDATE {sessions} SET {column} = ? WHERE session_id = ?",  # noqa: S608
                    (encoded, session_id),
                )


def _encoded_once(raw: object) -> str | None:
    """Return the value a column encoded twice holds, encoded once, or None for any other column value."""
    try:
        inner = decode_json(raw) if isinstance(raw, str) else None
        return json.dumps(decode_json(inner)) if isinstance(inner, str) else None
    except (RecursionError, ValueError):
        return None


def _session_text_as_utf8(connection: sqlite3.Connection, names: AgnoTableNames) -> None:
    """Store each session column's text that is not UTF-8 as the conversion reads it, so every later read decodes it.

    A session whose id is not UTF-8, which no read could name, is left out; the backup keeps it.
    """
    sessions = quote_identifier(names.sessions)
    rows = connection.execute(
        f"SELECT CAST(session_id AS BLOB), {', '.join(READ_SESSION_COLUMNS)} FROM {sessions}",  # noqa: S608
    ).fetchall()
    for key, *values in rows:
        for column, value in zip(READ_SESSION_COLUMNS, values, strict=True):
            # Only a value read with a replacement character can differ from what is stored.
            if not (isinstance(value, str) and "\ufffd" in value):
                continue
            where = f"WHERE CAST(session_id AS BLOB) IS ? AND {column} IS NOT ?"
            if column == "session_id":
                connection.execute(f"DELETE FROM {sessions} {where}", (key, value))  # noqa: S608
            else:
                connection.execute(f"UPDATE {sessions} SET {column} = ? {where}", (value, key, value))  # noqa: S608


@dataclass(frozen=True, slots=True)
class _SummaryRow:
    """One Agno-layout summary row, its segment decoded, or None when it has none or it does not decode."""

    id: int
    scope_key: str
    after_run_index: float
    summary: str | None
    legacy: int
    event_ids: str
    seen_event_ids: str
    created_at: int
    segment_run_id: str | None
    segment: dict[str, Any] | None

    def segment_list(self, key: str) -> list[dict[str, Any]]:
        """Return the segment's ``key`` entries that are objects."""
        entries = (self.segment or {}).get(key)
        return [entry for entry in entries if isinstance(entry, dict)] if isinstance(entries, list) else []


@dataclass(slots=True)
class _Run:
    """One run row to write: its record, the Agno ``run_index`` it sorts by, and its row's timestamps."""

    record: AnyRunRecord
    index: float
    created_at: int
    updated_at: int


@dataclass(slots=True)
class _Places:
    """The session's written runs in ``seq`` order: each one's ``seq`` and the ``run_index`` it sorted by."""

    indexes: list[float] = field(default_factory=list)
    seqs: list[int] = field(default_factory=list)
    run_ids: set[str] = field(default_factory=set)

    def add(self, run: _Run, seq: int) -> None:
        """Record that ``run`` went to ``seq``, the next one."""
        self.indexes.append(run.index)
        self.seqs.append(seq)
        self.run_ids.add(run.record.run_id)

    def through(self, after_run_index: float) -> int:
        """Return the largest ``seq`` of a run sorted at or before ``after_run_index``, else 0."""
        position = bisect_right(self.indexes, after_run_index)
        return self.seqs[position - 1] if position else 0


def _summary_rows(
    connection: sqlite3.Connection,
    names: AgnoTableNames,
    session_id: str,
    condition: str = "",
) -> Iterator[_SummaryRow]:
    """Read session ``session_id``'s summary rows that meet ``condition`` in ``id`` order, one segment at a time.

    Worker code can write the table, so a value no reader of the converted row could use is replaced: a row whose scope
    key is not text, which no read names, is left out; a position that is not a number sorts after every numbered run
    and before every run without one, where SQLite sorted it for a load; a fold's run id that is not text names no run;
    event ids keep only their text entries; and a creation time that is not whole seconds a datetime holds becomes the
    conversion's.
    """
    rows = connection.execute(
        "SELECT id, scope_key, after_run_index, summary, legacy, event_ids, seen_event_ids, created_at, "  # noqa: S608
        f"segment_run_id, CAST(segment AS TEXT) FROM {quote_identifier(names.summaries)} WHERE session_id = ? "
        f"AND typeof(scope_key) = 'text' {condition} ORDER BY id",
        (session_id,),
    )
    now = int(time.time())
    for row_id, scope_key, after_run_index, summary, legacy, event_ids, seen, created_at, run_id, segment in rows:
        decoded = _decoded(decode_json, segment) if segment is not None else None
        yield _SummaryRow(
            row_id,
            scope_key,
            after_run_index if isinstance(after_run_index, int | float) else sys.float_info.max,
            summary,
            legacy,
            _text_event_ids(event_ids),
            _text_event_ids(seen),
            stored_timestamp(created_at, now),
            run_id if isinstance(run_id, str) else None,
            cast("dict[str, Any]", decoded) if isinstance(decoded, dict) else None,
        )


def _text_event_ids(raw: object) -> str:
    """Return a summary row's stored event ids as a JSON array of their text entries, the only ones MindRoom wrote."""
    decoded = _decoded(decode_json, raw) if isinstance(raw, str) else None
    event_ids = decoded if isinstance(decoded, list) else []
    return json.dumps([event_id for event_id in event_ids if isinstance(event_id, str)])


def _has_row(connection: sqlite3.Connection, names: AgnoTableNames, run_id: str) -> bool:
    query = f"SELECT 1 FROM {quote_identifier(names.runs)} WHERE run_id = ?"  # noqa: S608
    return connection.execute(query, (run_id,)).fetchone() is not None


# LEGACY_COMPAT: Agno 3 run rows, one `run_data` JSON document per run.
# Legacy format: `<s>_runs` (`agno_runs` for the storage name `agno`) rows ordered by `run_index`, each run's messages,
# tools, and a paused team run's embedded `member_responses` inside `run_data`; workflow rows and members of members.
# Last legacy release: run rows, v2026.10.608; replacement: the next release, `<s>_log_runs` rows with their
# `<s>_log_tools` rows.
# Workflow rows and members of members have no known MindRoom writer (unversioned external input).
# Handling: Per session, each agent or team row becomes a `<s>_log_runs` row with the next `seq` in the order a load
# read them, decoded through `run_from_row`, the row's ids winning, with a `<s>_log_tools` row per tool execution in
# order; a row without a position goes last rather than first, so no summary row covers it, as none did; a member of a
# member is re-parented to its team run. A paused team run's embedded members replace or create their member rows, since
# a resume read them; a fold whose run has no row and was not removed gets a cancelled one right after its latest
# summary row, with the fold's metadata and members. Workflow rows and rows that do not decode are left out, the latter
# logged by id; the backup keeps both. Worker code can write the run data, so a row whose run id is not text is left out
# too, with what a paused team row embeds, as is an embedded or folded member whose run id is not text; a position that
# is not a number goes last, as SQLite sorted it; a member's creation time that is not whole seconds a datetime holds
# becomes its team run row's or its fold's; and each message keeps only its tool calls that are objects, their ids and
# its result id read as non-empty text or none (`Message.from_dict`), and each tool keeps its call id only as text or
# none (`_use_object_calls_and_text_tool_ids`).
# Coverage: tests/session_storage/test_legacy_agno3_conversion.py::test_runs_convert_in_load_order_with_their_row_ids,
# ::test_members_of_members_join_their_team_run, ::test_a_paused_team_runs_embedded_members_become_its_member_rows,
# ::test_a_fold_whose_run_has_no_row_gets_a_cancelled_row_after_its_summary,
# ::test_fold_runs_without_a_row_sort_by_their_latest_fold,
# ::test_workflow_rows_and_rows_that_do_not_decode_are_left_out,
# ::test_rows_worker_code_wrote_in_odd_shapes_convert_alone, ::test_members_with_unusable_values_convert_alone,
# ::test_converted_call_ids_are_text_or_none_so_folded_calls_read, ::test_a_run_row_whose_id_is_not_text_is_left_out,
# ::test_a_run_whose_position_is_not_a_number_goes_last_as_a_load_read_it,
# tests/storage_oracle/test_migrated.py::test_a_converted_input_shows_its_recording_but_for_named_masks, and
# tests/storage_oracle/test_migrated.py::test_a_fold_run_a_retirement_removed_converts_without_a_row.
def _convert_runs(
    connection: sqlite3.Connection,
    names: AgnoTableNames,
    session_id: str,
    seqs: Iterator[int],
    path: Path,
) -> _Places:
    """Write session ``session_id``'s run rows in load order, each with the next ``seq``, and return where each went.

    One run row is decoded at a time, besides the members paused team runs embed and the folds of runs without a row,
    so a long session converts in bounded memory.
    """
    runs = quote_identifier(names.runs)
    parents = dict(connection.execute(f"SELECT run_id, parent_run_id FROM {runs} WHERE session_id = ?", (session_id,)))  # noqa: S608
    embedded = _embedded_members(connection, names, session_id)
    pending = _fold_owners_without_rows(connection, names, session_id)
    places = _Places()

    def write(run: _Run) -> None:
        seq = next(seqs)
        places.add(run, seq)
        _write_run(connection, names, session_id, run, seq)

    # A load read a row without a position first, but no summary row ever covered it, so it always loaded; first here,
    # it would sort under every summary's ``through``, so it goes last, where none covers it.
    for run_id, parent_run_id, kind, run_data, run_index, created_at, updated_at in connection.execute(
        f"SELECT run_id, parent_run_id, run_type, CAST(run_data AS TEXT), run_index, created_at, "  # noqa: S608
        f"COALESCE(updated_at, created_at) FROM {runs} WHERE session_id = ? AND typeof(run_id) = 'text' "
        "ORDER BY run_index IS NULL, run_index, created_at, run_id",
        (session_id,),
    ):
        index = run_index if isinstance(run_index, int | float) else math.inf
        # A fold's run without a row sorts after every run at or before its summary row, before every later one.
        while pending and pending[0].index < index:
            write(pending.pop(0))
        # A resume read the copy a paused team run embedded, not the member's own row, even one that does not decode.
        record = embedded.get(run_id)
        if record is None:
            record = _decoded_run(path, run_id, kind, run_data)
            if record is None:
                continue
            record.run_id, record.parent_run_id = run_id, _team_run(parents, parent_run_id)
        write(_Run(record, index, created_at, updated_at))
        if isinstance(record, TeamRunRecord) and record.status is RunStatus.paused:
            for member in _addressable_members(record):
                if not _has_row(connection, names, member.run_id):
                    member.parent_run_id, member.created_at = run_id, stored_timestamp(member.created_at, created_at)
                    write(_Run(member, index, member.created_at, updated_at))
    for run in pending:
        write(run)
    return places


def _decoded_run(path: Path, run_id: str, kind: str, run_data: str) -> AnyRunRecord | None:
    """Decode one Agno run row, or None for a workflow row or one that does not decode, which is logged."""
    try:
        return run_from_row(kind, run_data)
    except Exception as error:
        # Worker code can write any row; one this release cannot read is left to the backup.
        logger.warning("conversation_run_left_out", path=str(path), run_id=run_id, error=str(error))
        return None


def _team_run(parents: Mapping[str, str | None], parent_run_id: str | None) -> str | None:
    """Return the top-level run above ``parent_run_id``: team members are agents, so a member of a member joins its team.

    Parents that form a cycle, which no writer stores, stop where the cycle closes.
    """
    seen: set[str] = set()
    while parent_run_id is not None and parents.get(parent_run_id) is not None and parent_run_id not in seen:
        seen.add(parent_run_id)
        parent_run_id = parents[parent_run_id]
    return parent_run_id


def _embedded_members(connection: sqlite3.Connection, names: AgnoTableNames, session_id: str) -> dict[str, RunRecord]:
    """Return the member runs session ``session_id``'s paused team runs embed, by id, as members of their team run."""
    embedded: dict[str, RunRecord] = {}
    for run_id, run_data in connection.execute(
        f"SELECT run_id, CAST(run_data AS TEXT) FROM {quote_identifier(names.runs)} WHERE session_id = ? "  # noqa: S608
        "AND typeof(run_id) = 'text' AND run_type = 'team' AND status = ?",
        (session_id, RunStatus.paused.value),
    ):
        team = _decoded(partial(run_from_row, "team"), run_data)
        for member in _addressable_members(team) if isinstance(team, TeamRunRecord) else ():
            member.parent_run_id = run_id
            embedded[member.run_id] = member
    return embedded


def _addressable_members(team: TeamRunRecord) -> list[RunRecord]:
    """Return the members a paused team run embeds that a resume can address: those whose run id is text."""
    return [member for member in team.member_responses if isinstance(member.run_id, str)]


def _fold_owners_without_rows(connection: sqlite3.Connection, names: AgnoTableNames, session_id: str) -> list[_Run]:
    """Return a cancelled run for each fold whose running run has no row, each followed by its segments' new members.

    Each takes the place right after the latest summary row of its folds, as a fold stores a run without a row now. A
    run a retirement removed gets none, as in a store that never converted: it never writes a row again, and the
    barrier keeps its folds out of replay and out of what a redaction matches.
    """
    folds: dict[str, list[_SummaryRow]] = {}
    without_row = (
        f"AND segment_run_id IS NOT NULL AND segment_run_id NOT IN (SELECT run_id FROM {quote_identifier(names.runs)}) "  # noqa: S608
        f"AND segment_run_id NOT IN (SELECT run_id FROM {quote_identifier(names.removed_runs)})"
    )
    for row in _summary_rows(connection, names, session_id, without_row):
        if row.segment_run_id is not None:
            folds.setdefault(row.segment_run_id, []).append(row)
    runs: list[_Run] = []
    for run_id, owned in folds.items():
        latest = owned[-1]
        kind, _, owner = latest.scope_key.partition(":")
        metadata = (latest.segment or {}).get("metadata")
        decode = TeamRunRecord.from_dict if kind == "team" else RunRecord.from_dict
        record = decode(
            {
                "run_id": run_id,
                f"{kind}_id": owner,
                "status": RunStatus.cancelled.value,
                "created_at": latest.created_at,
                "metadata": metadata if isinstance(metadata, dict) else None,
            },
        )
        index = latest.after_run_index + 0.5
        runs.append(_Run(record, index, latest.created_at, latest.created_at))
        members = {
            member_id: member
            for row in owned
            for member in row.segment_list("member_responses")
            if isinstance(member_id := member.get("run_id"), str)
        }
        for member_id, data in members.items():
            if not _has_row(connection, names, member_id):
                member = _decoded(RunRecord.from_dict, {**data, "parent_run_id": run_id})
                if member is not None:
                    member.created_at = stored_timestamp(member.created_at, latest.created_at)
                    runs.append(_Run(member, index, member.created_at, latest.created_at))
    # Stable, so each run's new members stay right after it.
    return sorted(runs, key=lambda run: run.index)


# LEGACY_COMPAT: Agno 3 run dicts carry keys the owned run records dropped.
# Legacy format: `run_data` rows, a paused team run's embedded `member_responses`, and a fold segment's
# `member_responses` written by the Agno-backed runtime may hold `input`, `content_type`, `session_state`, `events`,
# `images`/`videos`/`audio`/`files`, `response_audio`, `citations`, `references`, `reasoning_*`, `followups`,
# `model_provider_data`, fork and queue lineage fields, and per-tool `requires_user_input`, `user_input_schema`,
# `user_feedback_schema`, `answered`, `approval_id`.
# Last legacy release: v2026.10.498; replacement: v2026.10.499 (#3022) writes only the keys the owned records model.
# Handling: Every run the conversion writes is stored as its decoded record's `to_dict`, so the keys are dropped and
# every key MindRoom reads survives; no runtime reader decodes an Agno-written run dict.
# Coverage: tests/session_storage/test_legacy_agno3_conversion.py::test_converted_runs_keep_only_the_keys_records_model,
# tests/llm/test_codecs.py::test_run_record_round_trips_agno_dict_minus_dropped_keys, and
# tests/llm/test_codecs.py::test_stored_fixture_dicts_round_trip_minus_dropped_keys.
def _write_run(
    connection: sqlite3.Connection,
    names: TableNames,
    session_id: str,
    run: _Run,
    seq: int,
) -> None:
    # The repair reads the calls and their ids, so it runs on messages whose calls are objects with text or None ids.
    _use_object_calls_and_text_tool_ids(run.record.messages, run.record.tools or ())
    run.record.messages = repair_legacy_tool_calls(run.record.messages)
    data = run.record.to_dict()
    kind = run_kind(run.record)
    upsert_run(connection, names, session_id, data, kind, seq=seq, created_at=run.created_at, updated_at=run.updated_at)
    _convert_messages(connection, names, data)


# LEGACY_COMPAT: Run messages stored as a list inside an Agno 3 run row.
# Legacy format: `run_data.messages`, which may hold history copies (CLI checkpoints), system messages of runs that
# are not paused, and one message id twice.
# Last legacy release: history copies, v2026.10.608; replacement: the next release, one
# `<s>_log_messages` row each. System messages of runs that are not paused: no single verified cutoff. v2026.5.250
# (#1013) stopped the reply path's agent and team-scope stores writing them, but through v2026.10.498 an agent built
# without such a store opened an unstripped one (`agents.py` `_open_agent_session_storage`), and v2026.10.499 (#3022)
# is the first release where every save drops them. One message id twice: no known writer (unversioned external input).
# Handling: The list becomes message rows in its order under the save's rule: history copies are dropped, and system
# messages unless the run is paused; a repeated id gets one derived from its run and place, so no row is lost.
# Coverage: tests/session_storage/test_legacy_agno3_conversion.py::test_messages_convert_under_the_saves_rule and
# ::test_a_repeated_message_id_gets_a_derived_one.
def _convert_messages(connection: sqlite3.Connection, names: TableNames, data: dict[str, Any]) -> None:
    messages: list[dict[str, Any]] = data["messages"]
    taken = {message["id"] for message in messages}
    seen: set[str] = set()
    for position, message in enumerate(messages):
        if message["id"] in seen:
            derived = f"{data['run_id']}:{position}"
            while derived in taken:
                derived += "+"
            taken.add(derived)
            message["id"] = derived
        seen.add(message["id"])
    set_visible_messages(connection, names, data["run_id"], messages, data["status"])


# LEGACY_COMPAT: Agno-layout summary rows positioned by `after_run_index`.
# Legacy format: `<s>_summaries` rows keyed `(after_run_index, id)` against the runs' `run_index`, with `summary_model`,
# `segment_run_id`, and a mid-turn fold's `segment` payload; legacy rows at -1 and barriers without text.
# Last legacy release: v2026.10.608; replacement: the next release, `<s>_log_summaries` rows.
# Handling: Each row keeps its id, text, legacy flag, event sets, and time; `through` is the largest `seq` of a run
# sorted at or before its `after_run_index`, else 0, which keeps every run-to-row and row-to-row order; a fold's row
# names its run in `fold_run_id` and keeps the answered and seen ids of the segment's metadata as its provenance.
# Inserting the ids sets the id sequence past the largest; `summary_model` is dropped. Worker code can write the table,
# so a row whose scope key is not text, which no read names, is left out; a position that is not a number sorts after
# every numbered run and before every run without one, as SQLite sorted it for a load; a fold's run id that is not text
# names no run; event ids keep only their text entries; and a creation time that is not whole seconds a datetime holds
# becomes the conversion's.
# Coverage: tests/session_storage/test_legacy_agno3_conversion.py::test_summary_rows_keep_their_order_against_the_runs,
# ::test_summary_ids_are_never_handed_out_again, ::test_a_fold_row_keeps_its_runs_provenance,
# ::test_a_summary_row_whose_position_is_not_a_number_covers_every_numbered_run_as_a_load_read_it,
# ::test_a_summary_row_whose_scope_key_is_not_text_is_left_out, ::test_a_fold_whose_run_id_is_not_text_names_no_run,
# ::test_summary_event_ids_keep_only_their_text_entries, and
# ::test_a_summary_rows_unusable_creation_time_becomes_the_conversions.
def _convert_summary(
    connection: sqlite3.Connection,
    names: TableNames,
    session_id: str,
    row: _SummaryRow,
    places: _Places,
) -> None:
    metadata = (row.segment or {}).get("metadata")
    answered, seen = (
        (None, None)
        if row.segment_run_id is None
        else (json.dumps(sorted(source_event_ids(metadata))), json.dumps(sorted(seen_event_ids(metadata))))
    )
    connection.execute(
        f"INSERT INTO {quote_identifier(names.log_summaries)} (id, session_id, scope_key, through, summary, legacy, "  # noqa: S608
        "created_at, fold_run_id, event_ids, seen_event_ids, fold_event_ids, fold_seen_event_ids) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (
            row.id,
            session_id,
            row.scope_key,
            places.through(row.after_run_index),
            row.summary,
            row.legacy,
            row.created_at,
            row.segment_run_id,
            row.event_ids,
            row.seen_event_ids,
            answered,
            seen,
        ),
    )


# LEGACY_COMPAT: Mid-turn fold segments on Agno-layout summary rows.
# Legacy format: A fold row's `segment`: the running run's metadata, the folded message dicts, its tool executions, and
# the member runs ended so far; a load stripped the folded messages from the run's stored copy.
# Last legacy release: v2026.10.608; replacement: the next release, `folded_by` on message and run rows.
# Handling: In row order, each segment message the run's row lacks becomes a message row folded by that row, and one it
# holds gains the flag; a tool execution no folded message names becomes a folded tool-result message with its call
# id; the segment's members gain the flag on their rows, so the run's folded tool calls stay what they were. A segment
# whose run is not this session's converted row, or that does not decode, flags nothing; its messages keep call ids
# only as text or none, as run messages do.
# Coverage: tests/session_storage/test_legacy_agno3_conversion.py::test_a_segment_flags_what_its_fold_took,
# ::test_a_segment_tool_no_folded_message_names_stays_folded, ::test_a_segment_whose_run_is_not_converted_flags_nothing,
# ::test_rows_worker_code_wrote_in_odd_shapes_convert_alone, ::test_segment_messages_name_only_text_call_ids, and
# ::test_converted_call_ids_are_text_or_none_so_folded_calls_read.
def _convert_segment(
    connection: sqlite3.Connection,
    names: TableNames,
    session_id: str,
    row: _SummaryRow,
    places: _Places,
) -> None:
    run_id = row.segment_run_id
    if run_id is None or run_id not in places.run_ids:
        return
    decoded = (_decoded(Message.from_dict, message) for message in row.segment_list("messages"))
    folded = [message for message in decoded if message is not None]
    _use_object_calls_and_text_tool_ids(folded)
    named = {call.get("id") for message in folded for call in message.tool_calls or ()}
    named |= {message.tool_call_id for message in folded}
    messages = [message.to_dict() for message in folded]
    for tool in row.segment_list("tools"):
        call_id = tool.get("tool_call_id")
        if isinstance(call_id, str) and call_id not in named:
            result = Message(
                role="tool",
                id=f"{run_id}:{row.id}:{call_id}",
                tool_call_id=call_id,
                tool_name=tool.get("tool_name"),
                created_at=row.created_at,
            )
            messages.append(result.to_dict())
    members = [member.get("run_id") for member in row.segment_list("member_responses")]
    member_ids = [member_id for member_id in members if isinstance(member_id, str)]
    flag_folded(connection, names, session_id, run_id, messages, member_ids, row.id)


def _use_object_calls_and_text_tool_ids(messages: Iterable[Message], tools: Iterable[ToolExecution] = ()) -> None:
    """Keep the decoded messages' tool calls only as objects and the tools' call ids only as text or None.

    Worker code can write run data, so this is what lets every reader iterate the calls and hash and compare the ids;
    decoding a message already reads its own call ids as non-empty text or None (``Message.from_dict``).
    """
    for message in messages:
        calls = message.tool_calls if isinstance(message.tool_calls, list) else []
        message.tool_calls = [call for call in calls if isinstance(call, dict)]
    for tool in tools:
        tool.tool_call_id = tool.tool_call_id if isinstance(tool.tool_call_id, str) else None


def _decoded[Value, Record](decode: Callable[[Value], Record], data: Value) -> Record | None:
    """Return ``decode(data)`` of a value worker code may have written, or None when it does not decode."""
    try:
        return decode(data)
    except Exception:
        return None


# LEGACY_COMPAT: Manual compaction requests mirrored into the tools' shared session state.
# Legacy format: `mindroom_pending_compaction_scope_keys` in a session row's `session_data.session_state`: the keys of
# the scopes a `compact_context` call asked to compact, written beside the metadata force flag, which each scope's next
# run read into that flag.
# Last legacy release: v2026.10.608; replacement: the next release, the metadata force flag alone.
# Handling: When the list names the database's owner, the session's metadata gets the owner's force flag, as its next
# run would have set it; no run of the database reads another scope's flag, so other entries request nothing. The key
# leaves the session state, and the row's update time stays.
# Coverage: tests/session_storage/test_legacy_agno3_conversion.py::test_a_queued_compaction_request_becomes_the_metadata_flag,
# ::test_a_request_queued_before_the_summary_rows_existed_leaves_the_scopes_tombstones_to_their_step,
# ::test_a_queued_request_that_names_no_scope_requests_nothing, ::test_session_data_that_holds_no_state_object_converts_as_stored,
# and tests/storage_oracle/test_migrated.py::test_a_converted_end_state_shows_its_last_recorded_observables_but_for_named_masks.
_PENDING_FORCE_KEY = "mindroom_pending_compaction_scope_keys"


def _fold_force_requests(connection: sqlite3.Connection, names: AgnoTableNames, owner: HistoryScope) -> None:
    sessions = quote_identifier(names.sessions)
    for session_id, raw_data, raw_metadata in connection.execute(
        f"SELECT session_id, session_data, metadata FROM {sessions}",  # noqa: S608
    ).fetchall():
        data = decoded_mapping(raw_data)
        state = data.get("session_state") if data is not None else None
        if not isinstance(state, dict) or _PENDING_FORCE_KEY not in state:
            continue
        scope_keys = state.pop(_PENDING_FORCE_KEY)
        requested = isinstance(scope_keys, list) and owner.key in scope_keys
        connection.execute(
            f"UPDATE {sessions} SET session_data = ?, metadata = ? WHERE session_id = ?",  # noqa: S608
            (
                json.dumps(data),
                json.dumps(with_force_compaction(decoded_mapping(raw_metadata))) if requested else raw_metadata,
                session_id,
            ),
        )


# LEGACY_COMPAT: The Agno-layout removed-run table.
# Legacy format: `<s>_removed_runs`, the ids of runs a cut removed, which a late save must not write again.
# Last legacy release: v2026.10.608; replacement: the next release, `<s>_log_removed`.
# Handling: Every row of a stored session is copied, so a late save of a removed run still writes nothing; an id that is
# not UTF-8 is copied as the conversion reads it, with replacement characters, and two such ids can read alike.
# Coverage: tests/session_storage/test_legacy_agno3_conversion.py::test_removed_runs_stay_removed and
# ::test_a_removed_run_whose_id_is_not_utf8_is_stored_as_the_conversion_reads_it.
def _copy_removed(connection: sqlite3.Connection, names: AgnoTableNames) -> None:
    rows = connection.execute(
        f"SELECT run_id, session_id FROM {quote_identifier(names.removed_runs)} "  # noqa: S608
        f"WHERE session_id IN (SELECT session_id FROM {quote_identifier(names.sessions)})",
    ).fetchall()
    connection.executemany(
        f"INSERT OR IGNORE INTO {quote_identifier(names.log_removed)} (run_id, session_id) VALUES (?, ?)",  # noqa: S608
        rows,
    )


# LEGACY_COMPAT: The Agno-layout run, summary-row, and removed-run tables.
# Legacy format: `<s>_runs` (or `agno_runs`), `<s>_summaries`, and `<s>_removed_runs` with their indexes.
# Last legacy release: v2026.10.608; replacement: the next release, the `<s>_log_*` tables.
# Handling: Dropped once copied, in the conversion's transaction; the backup keeps them.
# Coverage: tests/session_storage/test_legacy_agno3_conversion.py::test_a_converted_database_holds_only_the_v2_layout.
def _drop_agno_tables(connection: sqlite3.Connection, names: AgnoTableNames) -> None:
    for table in (names.runs, names.summaries, names.removed_runs):
        connection.execute(f"DROP TABLE {quote_identifier(table)}")
    # LEGACY_COMPAT: Agno's own version table.
    # Legacy format: `agno_schema_versions`, where Agno's `SqliteDb` recorded the layout version it created each table
    # with.
    # Last legacy release: v2026.10.498; replacement: v2026.10.499 (#3022) stopped opening stores through Agno.
    # Handling: Dropped in the conversion's transaction when present; the backup keeps it.
    # Coverage: tests/session_storage/test_legacy_agno3_conversion.py::test_a_converted_database_holds_only_the_v2_layout.
    connection.execute(f"DROP TABLE IF EXISTS {quote_identifier(AGNO_SCHEMA_VERSIONS_TABLE)}")


def _write_meta(connection: sqlite3.Connection, names: TableNames, next_seq: int) -> None:
    """Set the run counter one past the largest ``seq`` the conversion handed out."""
    connection.execute(f"UPDATE {quote_identifier(names.log_meta)} SET next_seq = ? WHERE id = 1", (next_seq,))  # noqa: S608


__all__ = [
    "StartupConversationPreparations",
    "convert_conversation_database",
    "migrate_configured_conversation_storage",
    "migrate_conversation_storage",
    "should_sweep_startup_sqlite",
]
