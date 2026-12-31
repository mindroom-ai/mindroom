"""The conversation store: sessions, runs and messages, summary rows, and usage.

Each operation runs in one transaction. SQLite uses a short-lived connection and leaves the journal mode alone, so
its databases keep SQLite's default rollback journal. A write takes the write lock before it reads anything its rules
depend on, and a load reads from one snapshot. Opening a database (``create_state_storage``) converts it and creates
every table it lacks, so no operation runs DDL.

A run is a ``*_log_runs`` row plus a ``*_log_messages`` row per stored message and a ``*_log_tools`` row per tool
execution, so a save rewrites only the rows that changed, and every reader gets its replay view: the message rows no
mid-turn fold took, in order. ``seq`` places a run in the log; the meta row's counter hands it out and never goes
back, so a deleted run's number is never reused.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import re
import sqlite3
import stat
import threading
from collections import defaultdict, deque
from contextlib import closing, contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import astuple, dataclass, field, fields, replace
from datetime import UTC, datetime
from itertools import chain, islice
from sys import getsizeof
from time import time
from typing import TYPE_CHECKING, Any, Literal, NamedTuple, cast
from urllib.parse import quote
from uuid import uuid4

from mindroom.delegation.cost import receipts_metadata, received_delegation_ids, stored_receipts, subagent_cost_metadata
from mindroom.history.types import HistoryScope, ScopeSummary, history_scope_state_from_metadata, owner_scope
from mindroom.llm.media import INLINE_TOOL_VIDEO_VIEW_KEY
from mindroom.llm.message_meta import ModelProvenance
from mindroom.llm.messages import (
    MEDIA_FOLLOW_UP_TEXT,
    PRUNED_MEDIA_FOLLOW_UP_TEXT,
    Message,
    is_media_follow_up,
)
from mindroom.llm.runs import RunRecord, RunStatus, SettledTool, TeamRunRecord, ToolExecution, decode_provider_calls
from mindroom.llm.usage import Decoded, HelperUsage, ModelMetrics, RequestUsage, RunMetrics, TokenCounts
from mindroom.native_compaction import AFTER_CHECKPOINT_KEY
from mindroom.path_confinement import OS_NOISE_ENTRY_NAMES, read_regular_file_within_root
from mindroom.postgres_utils import run_with_retry
from mindroom.run_metadata_keys import RECEIVED_DELEGATIONS_KEY
from mindroom.session_storage.activity import SessionActivity, notify_session_activity
from mindroom.session_storage.codec import (
    RunColumns,
    decode_json,
    decoded_mapping,
    run_columns,
    run_kind,
    run_record,
    summary_event_sets,
)
from mindroom.session_storage.dialect import Connection, array, matching, relation, stamp, table
from mindroom.session_storage.dialect import scope as store_scope
from mindroom.session_storage.lanes import run_session_storage_operation
from mindroom.session_storage.postgres_backend import PostgresBackend, PostgresSession, get_postgres_backend
from mindroom.session_storage.redaction import read_redaction_basis
from mindroom.session_storage.schema import (
    LOG_VERSION,
    NON_VISIBLE_RUN_STATUS_SQL,
    NON_VISIBLE_RUN_STATUS_VALUES,
    TableNames,
    layout_version,
    usage_upsert_sql,
)
from mindroom.session_storage.types import ConversationSession, session_state_snapshot
from mindroom.sqlite_utils import begun
from mindroom.usage.evidence import stored_token_counts
from mindroom.usage.storage import helper_usage_snapshot, run_usage_snapshot

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Collection, Iterable, Iterator, Mapping, Sequence
    from pathlib import Path

    from psycopg import Cursor

    from mindroom.config.database import ResolvedStoreDatabase
    from mindroom.llm.provider import ModelIdentity
    from mindroom.llm.runs import AnyRunRecord, ProviderCalls
    from mindroom.llm.usage import MessageMetrics, ProviderCall
    from mindroom.session_storage.activity import SessionActivityScope
    from mindroom.session_storage.postgres_backend import StoreKey
    from mindroom.session_storage.redaction import RedactionBasis
    from mindroom.session_storage.types import SessionKind
    from mindroom.usage.storage import IndependentUsageKind

# How long an operation waits for another connection's write lock on the database, its conversion included.
BUSY_TIMEOUT_SECONDS = 30.0
_PREPARED_READ_TIMEOUT_SECONDS = 1.0
_SQLITE_HEADER_BYTES = 100  # https://sqlite.org/fileformat.html#the_database_header
_NON_VISIBLE = frozenset(NON_VISIBLE_RUN_STATUS_VALUES)
_RUN_ID_CONFLICT = "Run ID already belongs to another session in this conversation store"
# The run-row columns a run's stored dict fills: ``RunColumns``' fields, in their order.
_RECORD_COLUMNS = tuple(field.name for field in fields(RunColumns))

# What a full save did: wrote the run, wrote nothing because a cut removed it, or wrote nothing because it is final.
type SaveOutcome = Literal["written", "removed", "final"]
# What the latest save in this process of each unfinished run left in its rows, by database and run id (``_Rows``),
# with the lock each save of the database holds from reading its entry until it commits or rolls back.
_WRITTEN: dict[Path, tuple[threading.Lock, dict[str, _Rows]]] = {}
_WRITTEN_PER_DATABASE = 64
_PG_WRITTEN: dict[tuple[str, str], _Rows] = {}
_PG_WRITTEN_LOCK = threading.Lock()
_PG_WRITTEN_LIMIT = 1024


def connect_conversation_database(
    path: Path,
    *,
    timeout: float = BUSY_TIMEOUT_SECONDS,
    create: bool = True,
) -> sqlite3.Connection:
    """Open a connection to the conversation database at ``path``, for the store and the conversion that opens it.

    ``timeout`` is how long a statement waits for another connection's lock; a caller that would rather skip a
    locked database than wait passes less. Pass ``create=False`` to open an existing database only.
    """
    # No implicit transactions: every operation begins its own, so its reads cannot straddle a commit.
    database = path if create else f"file:{quote(str(path), safe='/')}?mode=rw"
    connection = sqlite3.connect(database, uri=not create, timeout=timeout, isolation_level=None)
    # Deleting a session row cascades to its runs, summary rows, and usage, and deleting a run to its message and tool
    # rows.
    connection.execute("PRAGMA foreign_keys = ON")
    return connection


def connect_read_only_conversation_database(
    path: Path,
    *,
    timeout: float = BUSY_TIMEOUT_SECONDS,
) -> sqlite3.Connection | None:
    """Open an existing database read-only, allowing SQLite to attach WAL sidecars."""
    try:
        file_stat = path.stat()
    except FileNotFoundError:
        return None
    if not stat.S_ISREG(file_stat.st_mode):
        msg = f"Refusing to open non-regular conversation database: {path}"
        raise ValueError(msg)
    if file_stat.st_size < _SQLITE_HEADER_BYTES:
        # SQLite can treat a one-byte file as empty and unlink its WAL on the first schema read.
        if file_stat.st_size == 0:
            return None
        msg = "file is not a database"
        raise sqlite3.DatabaseError(msg)
    uri = f"file:{quote(str(path), safe='/')}?mode=ro"
    try:
        connection = sqlite3.connect(uri, uri=True, timeout=timeout, isolation_level=None)
    except sqlite3.OperationalError:
        if not path.exists():
            return None
        raise
    try:
        connection.execute("PRAGMA temp_store = MEMORY")
    except BaseException:
        connection.close()
        raise
    return connection


def _could_be_conversation_database(path: Path) -> bool:
    if path.suffix != ".db":
        return False
    if path.name not in OS_NOISE_ENTRY_NAMES:
        return True
    # Thumbs.db can be a real conversation DB. Only ignore it when we can rule out SQLite safely.
    magic = b"SQLite format 3\x00"
    return read_regular_file_within_root(path.parent, path.name, max_bytes=len(magic), truncate=True) == magic


def open_prepared_conversation_store(path: Path) -> ConversationStore | None:
    """Read a current, unambiguous progress scope without creating, archiving or upgrading files."""
    try:
        mode = path.parent.lstat().st_mode
    except FileNotFoundError:
        return None
    if not stat.S_ISDIR(mode):
        msg = f"Not a real sessions directory: {path.parent}"
        raise ValueError(msg)
    # Legacy progress identifies the scope directory, not the DB name. Another agent's DB can remain after removal.
    if any(sibling.name != path.name and _could_be_conversation_database(sibling) for sibling in path.parent.iterdir()):
        msg = f"Ambiguous conversation database: {path.parent} contains a sibling .db entry"
        raise ValueError(msg)
    try:
        db_mode = path.lstat().st_mode
    except FileNotFoundError:
        return None
    if not stat.S_ISREG(db_mode):
        msg = f"Not a regular conversation database: {path}"
        raise ValueError(msg)
    connection = connect_read_only_conversation_database(path, timeout=_PREPARED_READ_TIMEOUT_SECONDS)
    if connection is None:
        # Read-only probes also return None for empty files; startup can only ignore missing files.
        if not path.exists():
            return None
    else:
        with closing(connection):
            if layout_version(connection, TableNames.of_database(path)) == LOG_VERSION:
                return ConversationStore(path, read_only=True)
    msg = f"Conversation database is not yet in the current layout: {path}"
    raise ValueError(msg)


@dataclass(frozen=True, slots=True)
class ConversationStore:
    """One logical conversation store, using short-lived SQLite or borrowed PostgreSQL connections.

    Stored runs never hold a message replayed from history, and leave out their system messages unless they are paused.
    """

    path: Path
    read_only: bool = field(default=False, kw_only=True)
    read_timeout: float = field(default=_PREPARED_READ_TIMEOUT_SECONDS, kw_only=True, repr=False)
    activity_scope: SessionActivityScope | None = field(default=None, kw_only=True, compare=False, repr=False)

    postgres: PostgresBackend | None = field(default=None, kw_only=True, repr=False)
    store_key: StoreKey | None = field(default=None, kw_only=True, repr=False)
    _resolved_path: Path | None = field(default=None, init=False, compare=False, repr=False)
    _payload_digests: _PayloadDigests | None = field(default=None, kw_only=True, compare=False, repr=False)

    def __post_init__(self) -> None:
        """Resolve the SQLite identity once at handle creation, assuming the path is not retargeted live."""
        if self.postgres is None:
            object.__setattr__(self, "_resolved_path", self.path.resolve())

    def for_checkpoints(self) -> ConversationStore:
        """Return a handle for one turn's checkpoints, with bounded, private SQLite payload digest reuse."""
        if self.is_postgres:
            return self
        # Hook construction runs on the event loop; preserve the identity resolved when the store was opened.
        store = copy.copy(self)
        object.__setattr__(store, "_payload_digests", _PayloadDigests())
        return store

    def settle_tool(self, tool: ToolExecution) -> SettledTool | None:
        """Encode a finished version off-loop, or keep it live if decoding would change its arguments or options."""
        if not (_is_plain_json(tool.tool_args) and _is_plain_json(tool.worker_approval_options)):
            return None
        data = tool.to_dict()
        prepared = _split_row(data, "result", payload_digests=self._payload_digests)
        checkpoint_row = None
        if prepared is None:
            row = json.dumps(data)
            digest = _digest(row)
        elif self.is_postgres:
            row, checkpoint_row = prepared[0], json.dumps(data)
            digest = _digest(checkpoint_row)
        else:
            row, digest, _ = prepared
        return SettledTool(
            row=row,
            digest=digest,
            external_result=prepared is not None,
            tool_call_id=tool.tool_call_id,
            result=tool.result,
            is_error=tool.is_error,
            stop_after_call=tool.stop_after_call,
            owner_run_option=tool.owner_run_option,
            counts_as_tool_failure=tool.counts_as_tool_failure,
            human_approved=tool.human_approved,
            approved_worker_digest=tool.approved_worker_digest,
            checkpoint_row=checkpoint_row,
        )

    @classmethod
    def open_postgres(cls, path: Path, settings: ResolvedStoreDatabase, key: StoreKey) -> ConversationStore:
        """Open a PostgreSQL handle with an explicit lifetime and a local path for ephemeral state."""
        return cls(path, postgres=PostgresBackend.open(settings), store_key=key)

    @classmethod
    def from_database(cls, path: Path, settings: ResolvedStoreDatabase, key: StoreKey) -> ConversationStore:
        """Return a handle on the process-owned PostgreSQL backend."""
        backend = get_postgres_backend(settings)
        assert backend is not None
        return cls(path, postgres=backend, store_key=key)

    def close(self) -> None:
        """Release an explicitly owned handle; transient handles have no resources of their own."""
        if self.postgres is not None:
            self.postgres.close()

    @property
    def is_postgres(self) -> bool:
        """Whether the local path is only a namespace for ephemeral state."""
        return self.postgres is not None

    @property
    def identity_key(self) -> Path | str:
        """Canonical process identity, independent of the local root on PostgreSQL."""
        if self.postgres is None:
            assert self._resolved_path is not None
            return self._resolved_path
        assert self.store_key is not None
        return f"postgres:{self.postgres.schema}:{self.postgres.generation}:{self.store_key.store_key}"

    @property
    def sequence_namespace(self) -> str | None:
        """A stable namespace for PostgreSQL log cursors; unqualified progress belongs to SQLite."""
        identity = self.identity_key if self.is_postgres else None
        return f"postgres-{hashlib.sha256(identity.encode()).hexdigest()}" if isinstance(identity, str) else None

    @property
    def names(self) -> TableNames:
        """The names of the database ``path`` holds."""
        return TableNames.of_database(self.path)

    @contextmanager
    def transaction(self, *, write: bool, session_id: str | None = None) -> Iterator[Connection]:
        """Run one transaction on its own connection, committing when the block exits normally.

        A write takes the write lock first, so rules that read the log before writing see what they change. A read
        is one snapshot.
        """
        if self.postgres is not None:
            assert self.store_key is not None
            if write and (session_id is None or self.read_only):
                msg = "PostgreSQL writes require a writable store and a session id"
                raise ValueError(msg)
            with self.postgres.transaction(self.names, self.store_key, write=write, session_id=session_id) as postgres:
                yield postgres
            return
        connection: sqlite3.Connection | None
        if not self.read_only:
            connection = connect_conversation_database(self.path)
        else:
            if write:
                msg = "Cannot write through a read-only conversation store"
                raise ValueError(msg)
            try:
                connection = connect_read_only_conversation_database(self.path, timeout=self.read_timeout)
            except ValueError as exc:
                # A refused reopen is an access failure, not a bad session payload.
                raise OSError(str(exc)) from exc
            if connection is None:
                raise FileNotFoundError(self.path)
        with closing(connection), begun(connection, write=write):
            yield connection

    @contextmanager
    def _read_connection(self) -> Iterator[Connection]:
        """Borrow for independent reads; PostgreSQL resolves the catalog key in each statement's snapshot."""
        if self.postgres is None:
            with self.transaction(write=False) as connection:
                yield connection
        else:
            assert self.store_key is not None
            with self.postgres.read_connection(self.names, self.store_key) as connection:
                yield connection

    def read_session_metadata(self, session_id: str) -> dict[str, Any] | None:
        """Read one session row's metadata without its state or runs, or None when the row is missing or holds none."""
        with self._read_connection() as connection:
            return _read_session_metadata(connection, self.names, session_id)

    @contextmanager
    def _recall_snapshot(self) -> Iterator[Connection | None]:
        if self.is_postgres:
            with self.transaction(write=False) as connection:
                yield connection
            return
        sqlite = connect_read_only_conversation_database(
            self.path,
            timeout=self.read_timeout if self.read_only else BUSY_TIMEOUT_SECONDS,
        )
        if sqlite is None:
            yield None
            return
        with closing(sqlite), begun(sqlite, write=False):
            yield sqlite

    def recall_tool_outputs(
        self,
        session_id: str,
        scope: HistoryScope,
        tool_call_id: str | None,
        *,
        message_id: str | None,
        supported_versions: Collection[int],
        include_folded: bool,
        accepts: Callable[[Message, bool], bool],
        limit: int,
    ) -> list[Message]:
        """Read eligible tool results newest first in one owner-checked, barrier-bounded snapshot."""
        names = self.names
        with self._recall_snapshot() as connection:
            if connection is None or (isinstance(connection, PostgresSession) and connection.store_id is None):
                return []
            if database_owner(connection, names) != scope:
                return []
            metadata = _read_session_metadata(connection, names, session_id)
            pruned = history_scope_state_from_metadata(metadata).pruned_tool_output_map()
            marked = [id_ for id_, version in pruned.items() if version in supported_versions]
            if not (marked or include_folded):
                return []
            summaries = relation(connection, names.log_summaries)
            folded = (
                "(run.folded_by IS NOT NULL OR msg.folded_by IS NOT NULL "
                f"OR NOT ({_after_latest_summary_sql('run', summaries)}))"
            )
            message_filter = matching(connection, "msg.message_id")
            pg = isinstance(connection, PostgresSession)
            role = "msg.role" if pg else "json_extract(msg.data, '$.role')"
            call = "msg.tool_call_id" if pg else "json_extract(msg.data, '$.tool_call_id')"
            text = "msg.content_is_text" if pg else "json_type(msg.data, '$.content') = 'text'"
            filters, filter_params = [], []
            for expression, value in (("msg.message_id", message_id), (call, tool_call_id)):
                if value is not None:
                    filters.append(f"AND {expression} = ? ")
                    filter_params.append(value)
            rows = connection.execute(
                f"SELECT msg.data, {folded} FROM {relation(connection, names.log_messages)} AS msg "  # noqa: S608
                f"JOIN {relation(connection, names.log_runs)} AS run ON run.run_id = msg.run_id "
                "WHERE run.session_id = ? AND run.scope_key = ? AND run.kind = ? "
                f"AND run.parent_run_id IS NULL AND run.status NOT IN ({NON_VISIBLE_RUN_STATUS_SQL}) "
                f"AND {_after_latest_summary_sql('run', summaries, barrier_only=True)} "
                f"AND CASE WHEN {folded} THEN ? ELSE {message_filter} END "
                f"AND {role} = 'tool' AND {text} "
                f"{''.join(filters)}"
                "ORDER BY run.seq DESC, COALESCE(msg.folded_by, run.folded_by) DESC NULLS FIRST, msg.ord DESC",
                (
                    session_id,
                    scope.key,
                    scope.kind,
                    include_folded,
                    array(connection, marked),
                    *filter_params,
                ),
            )
            matches = (
                message
                for data, is_folded in rows
                if accepts(message := Message.from_dict(cast("dict[str, Any]", decode_json(data))), bool(is_folded))
            )
            return list(islice(matches, limit))

    def has_session(self, session_id: str) -> bool:
        """Return whether session ``session_id`` has a stored row, without reading its state or runs."""
        with self._read_connection() as connection:
            row = connection.execute(
                f"SELECT 1 FROM {relation(connection, self.names.sessions)} WHERE session_id = ?",  # noqa: S608
                (session_id,),
            ).fetchone()
        return row is not None

    def load_session(self, session_id: str) -> ConversationSession | None:
        """Load one session with the runs a reply reasons over, or None when it is missing.

        The session's kind and owner are the database's owner. The runs are every top-level run its scope's latest
        summary row does not cover, every paused, cancelled, or errored one wherever it sits, and the member runs of
        those, in ``seq`` order, each in its replay view.
        """
        loaded = self._load_log(session_id)
        if loaded is None:
            return None
        session_state, metadata, created_at, updated_at = loaded.row
        state = _session_state(session_state)
        return ConversationSession(
            session_id=session_id,
            kind=loaded.owner.kind,
            owner_id=loaded.owner.scope_id,
            metadata=decoded_mapping(metadata),
            session_state=state,
            stored_session_state=copy.deepcopy(state),
            runs=loaded.runs,
            summary=loaded.summary,
            created_at=created_at,
            updated_at=updated_at,
        )

    def _load_log(self, session_id: str) -> _Load | None:
        if self.postgres is not None and self.postgres.pipeline_supported():
            assert self.store_key is not None
            with self.postgres.read_connection(self.names, self.store_key) as connection:
                with connection.commit_pipeline():
                    connection.raw.execute("BEGIN ISOLATION LEVEL REPEATABLE READ READ ONLY", prepare=False)
                    header, entries = _select_pg_log(connection, self.names, session_id)
                return _decode_pg_log(header, entries)
        with self.transaction(write=False) as connection:
            if isinstance(connection, PostgresSession):
                return self.read_log(connection, session_id)
            rows = _select_sqlite_log(connection, self.names, session_id)
        # A rollback-journal reader blocks commits until its transaction ends, not just until its queries finish.
        return _decode_log(rows)

    def read_log(self, connection: Connection, session_id: str) -> _Load | None:
        """Read what a load of session ``session_id`` returns, in the caller's transaction."""
        names = self.names
        if isinstance(connection, PostgresSession):
            with connection.raw.pipeline() if PostgresBackend.pipeline_supported() else nullcontext():
                header, entries = _select_pg_log(connection, names, session_id)
            return _decode_pg_log(header, entries)
        return _decode_log(_select_sqlite_log(connection, names, session_id))

    def write_transaction[T](
        self,
        session_id: str,
        write: Callable[[Connection], T],
        *,
        session: ConversationSession | None = None,
    ) -> T:
        """Run a retry-safe write, optionally adopting its replay view after commit."""

        def attempt() -> T:
            with self.transaction(write=True, session_id=session_id) as connection:
                result = write(connection)
                loaded = self.read_log(connection, session_id) if session is not None else None
            if session is not None:
                _adopt_log(session, loaded)
            return result

        return run_with_retry(attempt) if self.is_postgres else attempt()

    def read_runs_and_redaction_basis(self, session_id: str, scope_key: str) -> tuple[list[LoggedRun], RedactionBasis]:
        """Read the run log and cut candidates from one snapshot."""
        with self.transaction(write=False) as connection:
            return (
                logged_runs(connection, self.names, session_id),
                read_redaction_basis(connection, self.names, session_id=session_id, scope_key=scope_key),
            )

    def reload_log(self, session: ConversationSession) -> None:
        """Make ``session``'s runs and summary what a load returns now, after another writer changed its log."""
        _adopt_log(session, self._load_log(session.session_id))

    def save_run(
        self,
        session: ConversationSession,
        run: AnyRunRecord,
        *,
        record_usage: bool,
        state: dict[str, Any] | None = None,
    ) -> SaveOutcome:
        """Save ``run`` of ``session`` whole, creating the session row if needed, unless it is removed or final.

        A run a cut removed, or a member of one, writes nothing (``"removed"``). A run whose stored status is visible,
        or a member whose team run's is, writes nothing (``"final"``), so a stale copy never makes a finished run
        pending again. Otherwise the run's row and replay view become the record's (``"written"``): a new run, or a
        top-level run saved visible over its paused, cancelled, or errored row, takes the next ``seq``, so it replays
        after the turns it waited for, and the first requester a written run names goes on a row that has none.

        ``record_usage`` replaces the run's usage snapshot in the ledger, which outlives removed runs, and moves the
        session's update time; a final run's usage is not recorded. ``state``, a ``session_state_snapshot`` of the
        state the run ran with, commits with the run when the row does not hold it. ``session.runs`` then holds the run
        as the store does (``_mirror``).
        """
        usage = run_usage_snapshot(run) if record_usage else None
        return self._save(session, _stored_dict(run), run_kind(run), usage=usage, state=state)

    def save_replay_seed(self, session: ConversationSession, runs: Sequence[RunRecord]) -> None:
        """Insert fresh completed replay runs together, without copying usage or mirroring the session."""
        if not runs:
            return

        def write(connection: Connection) -> bool:
            created = ensure_session_row(connection, self.names, session) is not None
            for run in runs:
                saved = _write_run(connection, self.names, session.session_id, _stored_dict(run), "agent", False, {})
                if saved.outcome != "written":
                    msg = "A replay seed run was refused by conversation storage."
                    raise ValueError(msg)
            _move_update_time(connection, self.names, session.session_id, int(time()))
            return created

        if self.write_transaction(session.session_id, write):
            report_created_row(session)
        if self.activity_scope is not None:
            notify_session_activity(SessionActivity(self.activity_scope, session.session_id))

    def save_interrupted_record(
        self,
        session: ConversationSession,
        record: AnyRunRecord,
        *,
        state: dict[str, Any] | None = None,
    ) -> Literal["written", "removed"]:
        """Save an interrupted turn's record as ``save_run`` does, over a final run too, without its usage.

        It is what the user saw or heard of a turn whose failure followed its terminal save, so it replaces the stored
        answer. A finished run whose deleted messages go blank is saved through it too. A visible run keeps its ``seq``
        and replay order.
        """
        kind = run_kind(record)
        outcome = self._save(session, _stored_dict(record), kind, usage=None, state=state, interrupted=True)
        return cast("Literal['written', 'removed']", outcome)

    def _save(
        self,
        session: ConversationSession,
        data: dict[str, Any],
        kind: SessionKind,
        *,
        usage: dict[str, object] | None,
        state: dict[str, Any] | None,
        interrupted: bool = False,
    ) -> SaveOutcome:
        """Save one run from its stored dict, its ``usage`` snapshot when given, and ``state`` in one transaction.

        The run is then mirrored in ``session``.
        """

        def write(
            connection: Connection,
            written: dict[str, _Rows],
        ) -> tuple[dict[str, Any] | None, _Saved, dict[str, Any] | None]:
            created = ensure_session_row(connection, self.names, session)
            saved = _write_run(
                connection,
                self.names,
                session.session_id,
                data,
                kind,
                interrupted,
                written,
                payload_digests=self._payload_digests,
            )
            snapshot, updated_at = saved.session_updates(usage, data["status"])
            if snapshot is not None:
                _upsert_usage(connection, self.names, session.session_id, saved.run_id, snapshot)
            if updated_at is not None:
                _move_update_time(connection, self.names, session.session_id, updated_at)
            return created, saved, self._write_state(connection, session, created, state)

        run_id = data["run_id"]
        if self.is_postgres:
            key = (str(self.identity_key), run_id)
            with _PG_WRITTEN_LOCK:
                known = _PG_WRITTEN.get(key)

            def attempt() -> tuple[bool, _Saved, dict[str, Any] | None, _Rows | None]:
                if (
                    not self.read_only
                    and (
                        fast := self._save_pipelined(
                            session,
                            data,
                            kind,
                            usage,
                            state,
                            interrupted=interrupted,
                            known=known,
                        )
                    )
                    is not None
                ):
                    return fast
                written = {run_id: known} if known is not None else {}
                with self.transaction(write=True, session_id=session.session_id) as connection:
                    created, saved, stored = write(connection, written)
                return created is not None, saved, stored, written.get(run_id)

            made_row, saved, stored, current = run_with_retry(attempt)
            _cache_postgres_rows(key, current)
        else:
            lock, written = _WRITTEN.setdefault(self.path.resolve(), (threading.Lock(), {}))
            with lock:
                try:
                    created, saved, stored = self.write_transaction(session.session_id, lambda db: write(db, written))
                except BaseException:
                    written.pop(run_id, None)
                    raise
            made_row = created is not None
        if self.activity_scope is not None and saved.outcome == "written":
            notify_session_activity(SessionActivity(self.activity_scope, session.session_id))
        _record_stored_state(session, stored)
        _mirror(session, saved)
        if made_row:
            report_created_row(session)
        return saved.outcome

    def _save_pipelined(
        self,
        session: ConversationSession,
        data: dict[str, Any],
        kind: SessionKind,
        usage: dict[str, object] | None,
        state: dict[str, Any] | None,
        *,
        interrupted: bool,
        known: _Rows | None,
    ) -> tuple[bool, _Saved, dict[str, Any] | None, _Rows | None] | None:
        from psycopg.errors import NotNullViolation, UniqueViolation  # noqa: PLC0415 - optional postgres extra

        postgres, key, names = self.postgres, self.store_key, self.names
        assert postgres is not None
        assert key is not None
        session_id, run_id, parent = session.session_id, data["run_id"], data.get("parent_run_id")
        paused_team = kind == "team" and data["status"] == RunStatus.paused.value

        with postgres.pipelined_write(
            names,
            key,
            session_id,
            lambda db: _select_pg_save(
                db,
                session_id,
                run_id,
                parent,
                interrupted=interrupted,
                paused_team=paused_team,
            ),
        ) as locked:
            if locked is None:
                return None
            db, (exists, records, folded, members) = locked
            flags = exists.fetchone()
            assert flags is not None
            session_exists, removed, has_requester = flags
            now, stored = int(time()), None
            if removed:
                saved = _Saved(run_id, "removed", data.get("created_at") or now, now)
            else:
                seen = records.fetchall()
                rows = {row_id: _StoredRow(*row) for row_id, sid, *row in seen if sid == session_id}
                stored = rows.get(run_id)
                saved, data, known = _prepare_run(data, stored, rows.get(parent), known, now, interrupted=interrupted)
                if saved.outcome == "written" and any(
                    row_id == run_id and sid != session_id for row_id, sid, *_ in seen
                ):
                    raise ValueError(_RUN_ID_CONFLICT)
            snapshot, updated_at = saved.session_updates(usage, data["status"])
            requester = (data.get("user_id") or None) if saved.outcome == "written" and not has_requester else None

            def write_session() -> dict[str, Any] | None:
                mirrored = _save_pg_session(db, session, session_exists, requester, state, updated_at)
                if snapshot is not None:
                    _upsert_usage(db, names, session_id, run_id, snapshot)
                return mirrored

            try:
                saved, mirrored, current = _commit_pg_save(
                    db,
                    session_id,
                    data,
                    kind,
                    saved,
                    stored,
                    known,
                    folded,
                    members,
                    write_session,
                )
            except UniqueViolation as exc:
                if exc.diag.constraint_name == "ss_runs_pkey":
                    raise ValueError(_RUN_ID_CONFLICT) from exc
                raise
            except NotNullViolation as exc:
                if exc.diag.table_name == "ss_runs" and exc.diag.column_name == "seq":
                    assert db.store_id is not None
                    postgres._forget_store_id(key, db.store_id)
                    return None
                raise
            return not session_exists, saved, mirrored, current

    def _save_usage(
        self,
        session: ConversationSession,
        data: dict[str, Any],
        usage: dict[str, object],
        *,
        state: dict[str, Any] | None,
    ) -> None:
        """Record the ``usage`` snapshot of the run whose stored dict is ``data`` and commit ``state``, but no run.

        The run is no turn of the conversation, so no load ever replays it: any row it already holds, such as the
        cancelled one a mid-turn fold wrote, goes with its member runs and messages, while every summary row stays.
        Its usage counts as a stored run's does, the session row is created if needed, and the first requester the
        run names goes on a row that has none. ``session.runs`` then holds none of the run.
        """
        session_id, run_id, now = session.session_id, data["run_id"], int(time())

        def write(connection: Connection) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
            created = ensure_session_row(connection, self.names, session)
            delete_runs_in_transaction(connection, self.names, [run_id], session_id=session_id)
            _adopt_requester(connection, self.names, session_id, data.get("user_id"))
            snapshot = {**usage, "created_at": data.get("created_at") or now, "updated_at": now}
            _upsert_usage(connection, self.names, session_id, run_id, snapshot)
            _move_update_time(connection, self.names, session_id, now)
            return created, self._write_state(connection, session, created, state)

        created, stored = self.write_transaction(session_id, write)
        _record_stored_state(session, stored)
        session.runs = runs_without(session.runs, [run_id])
        if created is not None:
            report_created_row(session)

    def patch_run_metadata(
        self,
        session_id: str,
        run_id: str,
        changes: Mapping[str, Any],
    ) -> bool:
        """Set ``changes``' top-level keys in stored run ``run_id``'s metadata and keep the rest, a final run's too.

        A visible top-level run's event ids also join the event sets of the summary row that covers it, so redacting a
        reply linked after that summary still cuts it. Returns whether the run is stored.
        """

        def write(connection: Connection) -> bool:
            runs = table(connection, self.names.log_runs)
            where = store_scope(connection)
            row = connection.execute(
                f"SELECT parent_run_id, scope_key, status, seq, metadata FROM {runs} "  # noqa: S608
                f"WHERE {where}session_id = ? AND run_id = ?",
                (session_id, run_id),
            ).fetchone()
            if row is None:
                return False
            parent_run_id, scope_key, status, seq, stored = row
            # Merge receipt updates with any already saved on the run.
            saved_metadata = decoded_mapping(stored)
            metadata = {**(saved_metadata or {}), **changes}
            if patched := stored_receipts(changes):
                metadata.update(receipts_metadata(stored_receipts(saved_metadata), patched))
            if received := received_delegation_ids(changes):
                metadata[RECEIVED_DELEGATIONS_KEY] = sorted(received_delegation_ids(saved_metadata) | received)
            rev = ", rev = rev + 1" if isinstance(connection, PostgresSession) else ""
            connection.execute(
                f"UPDATE {runs} SET metadata = ?{rev} WHERE {where}run_id = ?",  # noqa: S608
                (json.dumps(metadata), run_id),
            )
            if parent_run_id is None and status not in _NON_VISIBLE:
                _join_covering_row(connection, self.names, session_id, scope_key, seq, metadata)
            return True

        return self.write_transaction(session_id, write)

    def get_run(self, run_id: str) -> AnyRunRecord | None:
        """Return one stored run, in whatever session, in its replay view; a paused team run comes with its members."""
        with self._read_connection() as connection:
            if isinstance(connection, PostgresSession):
                entries = _decoded_runs(
                    connection,
                    self.names,
                    "run.run_id = ? OR (run.parent_run_id = ? AND run.status = ?) ORDER BY run.seq",
                    (run_id, run_id, RunStatus.paused.value),
                )
                selected, extra = [], []
                for decoded in entries:
                    entry = decoded.value
                    (selected if entry.run.run_id == run_id else extra).append(entry)
                return _with_members(selected, extra)[0].run if selected else None
            return next(iter(_read_runs(connection, self.names, "run.run_id = ?", (run_id,))), None)

    def get_run_checkpoint(self, run_id: str) -> Decoded[AnyRunRecord | None]:
        """Read the exact replay row and its billing integrity, without requiring a usage snapshot."""
        with self._read_connection() as connection:
            entries = _decoded_runs(connection, self.names, "run.run_id = ?", (run_id,))
        return Decoded(entries[0].value.run, entries[0].complete) if entries else Decoded(None)

    def agent_run_with_predecessor(self, session_id: str, agent_id: str, run_id: str) -> list[RunRecord]:
        """Read a top-level agent run and at most one preceding non-paused run, newest first.

        Cancelled and errored predecessors can supply retry evidence, even when they do not replay as model history.
        The caller checks evidence against the full replay only if this pair makes it worth loading.
        """
        agent_scope = HistoryScope(kind="agent", scope_id=agent_id)
        with self._read_connection() as connection:
            runs = relation(connection, self.names.log_runs)
            records = _decoded_runs(
                connection,
                self.names,
                "run.session_id = ? AND run.scope_key = ? AND run.kind = 'agent' AND run.parent_run_id IS NULL "  # noqa: S608
                f"AND run.status != ? AND run.seq <= (SELECT seq FROM {runs} WHERE run_id = ?) "
                "ORDER BY run.seq DESC LIMIT 2",
                (session_id, agent_scope.key, RunStatus.paused.value, run_id),
            )
        if not records or records[0].value.run.run_id != run_id:
            return []
        return [cast("RunRecord", entry.value.run) for entry in records]

    def run_provider_calls(
        self,
        session_id: str,
        run_ids: Sequence[str],
        *,
        include_members: bool,
    ) -> Decoded[tuple[ProviderCall, ...]]:
        """Read named runs' attempts and note any missing or malformed usage snapshots."""
        by_run: dict[str, list[ProviderCall]] = {run_id: [] for run_id in run_ids}
        missing = set(run_ids)
        complete = True
        with self._read_connection() as connection:
            owner = "run_id"
            if include_members:
                # A team member's usage is stored separately, naming its root in its snapshot.
                owner = (
                    "COALESCE(parent_run_id, run_id)"
                    if isinstance(connection, PostgresSession)
                    else "CASE WHEN json_valid(usage_data) THEN COALESCE(json_extract(usage_data, '$.parent_run_id'), run_id) END"
                )
            predicate = matching(connection, owner)
            rows = connection.execute(
                f"SELECT {owner}, usage_data FROM {relation(connection, self.names.usage)} WHERE session_id = ? "  # noqa: S608
                f"AND {predicate} ORDER BY id",
                (session_id, array(connection, run_ids)),
            )
            for run_id, raw in rows:
                missing.discard(run_id)
                data = decoded_mapping(raw)
                decoded = decode_provider_calls(data) if data is not None else Decoded((), False)
                complete &= decoded.complete
                by_run[run_id].extend(decoded.value)
        if include_members:
            for calls in by_run.values():
                calls.sort(key=lambda call: call.started_at)
        return Decoded(tuple(call for calls in by_run.values() for call in calls), complete and not missing)

    def ledger_only_run_usage(self, session_id: str) -> Decoded[tuple[dict[str, RunMetrics], ProviderCalls]]:
        """Read ordinary top-level billing evidence with no corresponding replay row in this session."""
        usage: dict[str, RunMetrics] = {}
        calls: list[ProviderCall] = []
        complete = True
        with self._read_connection() as connection:
            runs = relation(connection, self.names.log_runs)
            rows = connection.execute(
                f"SELECT usage.run_id, usage.usage_data FROM {relation(connection, self.names.usage)} AS usage "  # noqa: S608
                f"WHERE usage.session_id = ? AND NOT EXISTS (SELECT 1 FROM {runs} AS run "
                "WHERE run.run_id = usage.run_id AND run.session_id = usage.session_id) ORDER BY usage.id",
                (session_id,),
            )
            for run_id, raw in rows:
                data = decoded_mapping(raw)
                parent = data.get("parent_run_id") if data else None
                if not data or not run_id or not isinstance(parent, str | None):
                    complete = False
                elif parent is None and data.get("kind", "run") == "run":
                    evidence = decode_provider_calls(data)
                    calls.extend(evidence.value)
                    complete &= evidence.complete
                    try:
                        usage[run_id] = _ledger_metrics(data.get("metrics"))
                    except (AttributeError, TypeError, ValueError):
                        complete = False
        return Decoded((usage, tuple(calls)), complete)

    def list_runs(self, session_id: str) -> list[AnyRunRecord]:
        """Return every stored run of the session, member runs included, in ``seq`` order, each in its replay view."""
        with self._read_connection() as connection:
            return _read_runs(connection, self.names, "run.session_id = ?", (session_id,), members_in_result=True)

    def logged_runs(self, session_id: str) -> list[LoggedRun]:
        """Return the session's top-level runs with their places in its log, as ``logged_runs`` reads them."""
        with self.transaction(write=False) as connection:
            return logged_runs(connection, self.names, session_id)

    def log_end(self) -> int:
        """Return the last place the database's log handed out, or 0 before its first run; later saves place after it."""
        with self._read_connection() as connection:
            singleton = "" if isinstance(connection, PostgresSession) else " WHERE id = 1"
            row = connection.execute(
                f"SELECT next_seq FROM {relation(connection, self.names.log_meta)}{singleton}",  # noqa: S608
            ).fetchone()
        return row[0] - 1 if row is not None else 0

    def _write_state(
        self,
        connection: Connection,
        session: ConversationSession,
        created: dict[str, Any] | None,
        state: dict[str, Any] | None,
    ) -> dict[str, Any] | None:
        """Write ``state`` into ``session``'s row in the caller's write transaction unless the row already holds it.

        The row holds ``created`` when this transaction created it, and otherwise what ``session`` last knew it to
        hold, which every committed write of the field records. Returns the state this transaction left in the row,
        for the caller to record once it commits, or None when it left the row's state alone.
        """
        if state is None:
            return created
        held = session.stored_session_state if created is None else created
        if state == held:
            return created
        _write_session_state(connection, self.names, session.session_id, state)
        return state

    def update_metadata(
        self,
        session: ConversationSession,
        update: Callable[[dict[str, Any] | None], dict[str, Any] | None],
    ) -> None:
        """Apply ``update`` to the metadata ``session``'s row holds, under the write lock.

        ``update`` receives a private copy of the stored metadata, or of the session's own when no row exists yet,
        and returns the metadata to store, so a change never restores what another writer dropped. Only a change
        writes, creating the row if needed. Once it commits, ``session.metadata`` is what the row holds.
        """
        names, session_id = self.names, session.session_id

        def read(connection: Connection) -> sqlite3.Cursor | _PgRows:
            return connection.execute(
                f"SELECT metadata FROM {table(connection, names.sessions)} "  # noqa: S608
                f"WHERE {store_scope(connection)}session_id = ?",
                (session_id,),
            )

        def decide(row: tuple[Any, ...] | None) -> tuple[dict[str, Any] | None, bool]:
            current = decoded_mapping(row[0]) if row is not None else session.metadata
            updated = update(copy.deepcopy(current))
            return updated, updated != current

        def attempt() -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
            if self.postgres is not None and not self.read_only:
                assert self.store_key is not None
                with self.postgres.pipelined_write(names, self.store_key, session_id, read) as locked:
                    if locked is not None:
                        db, cursor = locked
                        row = cursor.fetchone()
                        updated, changed = decide(row)
                        created = None
                        with db.commit_pipeline():
                            if changed and row is None:
                                created = _insert_pg_session(db, session, updated, session.session_state, int(time()))
                            elif changed:
                                _set_metadata(db, names, session_id, updated)
                        return created, updated
            with self.transaction(write=True, session_id=session_id) as connection:
                updated, changed = decide(read(connection).fetchone())
                if not changed:
                    return None, updated
                created = ensure_session_row(connection, names, session)
                _set_metadata(connection, names, session_id, updated)
                return created, updated

        created, updated = run_with_retry(attempt) if self.is_postgres else attempt()
        _record_stored_state(session, created)
        session.metadata = updated
        if created is not None:
            report_created_row(session)

    def list_updated_sessions(self, *, since: int) -> list[tuple[str, int]]:
        """Return ``(session_id, updated_at)`` of the sessions updated after ``since``, oldest first.

        A session's update time moves when its row is written: a changed state a run save carries, a metadata change,
        a run save that records its usage, as a run's terminal save through ``persist_to`` does, and a save that places
        a visible run at the log's end (a new one, or one saved visible over its paused, cancelled, or errored row), so a
        reader following ``seq`` learns of every run that finished, however it was saved.
        """
        with self._read_connection() as connection:
            return connection.execute(
                "SELECT session_id, COALESCE(updated_at, created_at) AS updated "  # noqa: S608
                f"FROM {relation(connection, self.names.sessions)} WHERE COALESCE(updated_at, created_at) > ? "
                "ORDER BY updated, session_id",
                (since,),
            ).fetchall()

    def save_independent_usage(
        self,
        *,
        session_id: str,
        usage_id: str,
        kind: IndependentUsageKind,
        requester_id: str | None,
        usage: HelperUsage | RunRecord,
        initial_session: ConversationSession | None = None,
    ) -> None:
        """Upsert helper usage as ``usage_id``, owned by a conversation and a requester, beside the run log.

        ``initial_session`` creates the conversation's row when no run has yet.
        """
        snapshot = helper_usage_snapshot(usage, usage_id=usage_id, kind=kind, requester_id=requester_id)

        def write(connection: Connection) -> bool:
            created = (
                initial_session is not None and ensure_session_row(connection, self.names, initial_session) is not None
            )
            _upsert_usage(connection, self.names, session_id, usage_id, snapshot)
            return created

        if initial_session is not None and initial_session.session_id != session_id:
            msg = "Usage owner must be in the same session"
            raise ValueError(msg)
        if self.write_transaction(session_id, write) and initial_session is not None:
            report_created_row(initial_session)


def save_compaction_usage(
    store: ConversationStore,
    *,
    session_id: str,
    requester_id: str | None,
    model: ModelIdentity,
    usage: MessageMetrics,
    initial_session: ConversationSession | None,
    provider_calls: tuple[ProviderCall, ...] = (),
) -> None:
    """Persist one summary usage entry and its optional provider attempts, apart from the conversation."""
    created_at = time()
    summary = HelperUsage(
        run_id=str(uuid4()),
        model=model.id,
        provider=model.provider,
        metrics=RunMetrics(tokens=usage.tokens),
        requests=(
            (RequestUsage(created_at=created_at, metrics=usage, model=ModelProvenance(model.id, model.provider)),)
            if usage.reported
            else ()
        ),
        created_at=created_at,
        provider_calls=provider_calls,
    )
    store.save_independent_usage(
        session_id=session_id,
        usage_id=f"compaction:{summary.run_id}",
        kind="compaction_summary",
        requester_id=requester_id,
        initial_session=initial_session,
        usage=summary,
    )


class LoggedRun(NamedTuple):
    """A stored run and its place in its session's log."""

    seq: int
    run: AnyRunRecord


@dataclass(frozen=True, slots=True)
class _Load:
    """What one load of a session read: the database's owner, the session's row, its runs, and its summary."""

    owner: HistoryScope
    row: tuple[Any, ...]
    runs: list[AnyRunRecord]
    summary: ScopeSummary | None


class _LogRows(NamedTuple):
    """One session's replay rows, before JSON decoding and paused member copies."""

    owner: HistoryScope
    row: tuple[Any, ...]
    entries: Iterable[tuple[Any, ...]]
    latest: tuple[Any, ...] | None


type _PgRows = Cursor[tuple[Any, ...]]


def _load_condition(connection: Connection, names: TableNames) -> str:
    runs, summaries = relation(connection, names.log_runs), relation(connection, names.log_summaries)
    return (
        f"run.session_id = ? AND ({_loads_sql('run', summaries)} OR run.parent_run_id IN "  # noqa: S608
        f"(SELECT top.run_id FROM {runs} AS top WHERE top.session_id = ? AND {_loads_sql('top', summaries)}))"
    )


def _select_sqlite_log(connection: sqlite3.Connection, names: TableNames, session_id: str) -> _LogRows | None:
    row = connection.execute(
        "SELECT session_state, metadata, created_at, COALESCE(updated_at, created_at) "  # noqa: S608
        f"FROM {relation(connection, names.sessions)} WHERE session_id = ?",
        (session_id,),
    ).fetchone()
    if row is None:
        return None
    owner = database_owner(connection, names)
    condition = _load_condition(connection, names)
    entries = _select_sqlite_runs(connection, names, f"{condition} ORDER BY run.seq", (session_id, session_id))
    latest = connection.execute(
        f"SELECT summary, created_at, id FROM {relation(connection, names.log_summaries)} "  # noqa: S608
        "WHERE session_id = ? AND scope_key = ? ORDER BY id DESC LIMIT 1",
        (session_id, owner.key),
    ).fetchone()
    return _LogRows(owner, row, entries, latest)


def _select_pg_log(
    connection: PostgresSession,
    names: TableNames,
    session_id: str,
) -> tuple[_PgRows, _PgRows]:
    header = connection.execute(
        "SELECT s.session_state, s.metadata, s.created_at, COALESCE(s.updated_at, s.created_at), "  # noqa: S608
        "owner_kind, owner_id, latest.summary, latest.created_at, latest.id "
        f"FROM {relation(connection, names.sessions)} AS s CROSS JOIN {relation(connection, names.log_meta)} AS owner "
        f"LEFT JOIN LATERAL (SELECT summary, created_at, id FROM {relation(connection, names.log_summaries)} "
        "WHERE session_id = s.session_id AND scope_key = owner_kind || ':' || owner_id "
        "ORDER BY id DESC LIMIT 1) AS latest ON TRUE WHERE s.session_id = ?",
        (session_id,),
    )
    condition = _load_condition(connection, names)
    entries = _select_pg_runs(connection, names, f"{condition} ORDER BY run.seq", (session_id, session_id))
    return header, entries


def _decode_pg_log(header: _PgRows, entries: _PgRows) -> _Load | None:
    row = header.fetchone()
    if row is None:
        return None
    kind, owner_id = row[4:6]
    return _decode_log(_LogRows(HistoryScope(kind=kind, scope_id=owner_id), row[:4], entries, row[6:]))


def _decode_log(rows: _LogRows | None) -> _Load | None:
    if rows is None:
        return None
    summary = None
    if rows.latest is not None:
        text, at, row_id = rows.latest
        if text is not None:
            summary = ScopeSummary(text=text, updated_at=datetime.fromtimestamp(at, UTC), row_id=row_id)
    records = _with_members([entry.value for entry in _decode_runs(rows.entries)], [])
    return _Load(rows.owner, rows.row, [entry.run for entry in records], summary)


def _adopt_log(session: ConversationSession, loaded: _Load | None) -> None:
    """Make ``session``'s runs and summary those of ``loaded``, or none when the session is no longer stored."""
    session.runs = loaded.runs if loaded is not None else []
    session.summary = loaded.summary if loaded is not None else None


@dataclass(frozen=True, slots=True)
class _Saved:
    """One full save: its outcome, its timestamps, and a written run's move and read-back copy.

    The usage it records takes both timestamps, and the session's update time moves to ``updated_at``.
    """

    run_id: str
    outcome: SaveOutcome
    created_at: int = 0
    updated_at: int = 0
    moved: bool = False
    stored: AnyRunRecord | None = None

    def session_updates(
        self,
        usage: dict[str, object] | None,
        status: str,
    ) -> tuple[dict[str, object] | None, int | None]:
        """Return the usage snapshot and session update time due to this run save, if any."""
        if usage is not None and self.outcome != "final":
            return {**usage, "created_at": self.created_at, "updated_at": self.updated_at}, self.updated_at
        return None, self.updated_at if self.moved and status not in _NON_VISIBLE else None


@dataclass(frozen=True, slots=True)
class _Rows:
    """An unfinished run's last known sequence, message positions and digests, and tool digests.

    A matching hint lets the next save send only changes. SQLite protects hints with its per-database save lock.
    PostgreSQL publishes them after commit and uses them only if the run's ``seq`` and ``rev`` still match.
    """

    seq: int
    messages: dict[str, tuple[int, bytes]]
    tools: list[bytes]
    rev: int | None


def _saved_rows(seq: int, messages: _MessageRows, tools: list[_EncodedRow], rev: int | None) -> _Rows:
    return _Rows(
        seq,
        {key: (place, digest) for key, (place, _, digest) in messages.items()},
        [digest for _, digest in tools],
        rev,
    )


def _digest(text: str) -> bytes:
    return hashlib.blake2b(text.encode(), digest_size=16).digest()


_PAYLOAD_DIGEST_BUDGET = 16 * 1024**2


class _PayloadDigests:
    """Exact large strings and their digests, shared by one turn's sealing and SQLite saves.

    No entries depend on a previous row or transaction outcome, and none are stored in global row hints.
    """

    __slots__ = ("_digests", "_lock", "_remaining")

    def __init__(self) -> None:
        self._digests: dict[str, bytes] = {}
        self._lock = threading.Lock()
        self._remaining = _PAYLOAD_DIGEST_BUDGET

    def digest(self, text: str) -> bytes:
        if len(text) > _PAYLOAD_DIGEST_BUDGET:
            return _digest(text)
        with self._lock:
            if (digest := self._digests.get(text)) is not None:
                return digest
            digest = _digest(text)
            cost = getsizeof(text) + 256  # Include the digest and conservative dictionary overhead.
            if cost <= self._remaining:
                self._digests[text] = digest
                self._remaining -= cost
            return digest


type _RowValue = str | dict[str, Any]
type _EncodedRow = tuple[_RowValue, bytes]


def _encode_row(
    data: Mapping[str, Any],
    split_key: str | None,
    known: bytes | None,
    payload_digests: _PayloadDigests | None = None,
) -> _EncodedRow:
    """Return SQL JSON, or a private decoded row when a split SQLite hint matches."""
    if (prepared := _split_row(data, split_key, known=known, payload_digests=payload_digests)) is not None:
        _, digest, decoded = prepared
        return (decoded if known == digest else json.dumps(decoded)), digest
    text = json.dumps(data)
    return text, _digest(text)


def _split_row(
    data: Mapping[str, Any],
    key: str | None,
    *,
    known: bytes | None = None,
    payload_digests: _PayloadDigests | None = None,
) -> tuple[str, bytes, dict[str, Any]] | None:
    """Prepare a splittable row without serializing its large payload."""
    if key is None or type(data) is not dict:
        return None
    payload = data.get(key)
    if type(payload) is not str or len(payload) < 4096 or any(type(name) is not str for name in data):
        return None
    try:
        payload_digest = _digest(payload) if payload_digests is None else payload_digests.digest(payload)
    except UnicodeEncodeError:
        return None  # JSON accepts unpaired surrogates and can combine pairs on decoding.
    # Keep the payload's key in place. Split digests have a different width from full row digests.
    metadata = json.dumps({**data, key: None})
    digest = _digest(metadata) + payload_digest
    decoded = json.loads(metadata)
    # A changed row must be encoded from the same snapshot as its hint. Fall back if normalization
    # changed the bytes (e.g. two nested keys encoded to the same JSON key).
    if known != digest and json.dumps(decoded) != metadata:
        return None
    decoded[key] = payload
    return metadata, digest, decoded


_SURROGATE = re.compile(r"[\ud800-\udfff]")


def _is_plain_json(value: object) -> bool:
    """Recognize values the durable JSON can restore without coercing their live types or contents."""
    if type(value) is dict:
        return all(type(key) is str and _is_plain_json(key) and _is_plain_json(item) for key, item in value.items())
    if type(value) is list:
        return all(map(_is_plain_json, value))
    if type(value) is str:
        # JSON decoding can combine two surrogate code points into one character.
        return value.isascii() or not _SURROGATE.search(value)
    if type(value) is float:
        return math.isfinite(value)
    return value is None or type(value) in (bool, int)


def _without_inline_video_views(message: Message) -> Message:
    if not message.videos:
        return message
    follow_up = is_media_follow_up(message)
    if not follow_up and message.role != "tool":
        return message
    videos = [
        video
        for video in message.videos
        if video.content is None or (video.metadata or {}).get(INLINE_TOOL_VIDEO_VIEW_KEY) is not True
    ]
    if len(videos) == len(message.videos):
        return message
    content = message.content
    if (
        follow_up
        and isinstance(content, str)
        and content.startswith(MEDIA_FOLLOW_UP_TEXT)
        and not (videos or message.images or message.audio or message.files)
    ):
        content = PRUNED_MEDIA_FOLLOW_UP_TEXT + content[len(MEDIA_FOLLOW_UP_TEXT) :]
    return replace(message, videos=videos or None, content=content)


def stored_replay_messages(run: AnyRunRecord) -> list[Message]:
    """Return the unfolded messages a save writes, preserving exact media in recovery checkpoints."""
    paused = run.status is RunStatus.paused
    completed = run.status is RunStatus.completed
    return [
        _without_inline_video_views(message) if completed else message
        for message in run.messages
        if not message.from_history and (paused or message.role != "system")
    ]


def _stored_dict(run: AnyRunRecord) -> dict[str, Any]:
    """Encode replay without transient completed video views or re-encoding settled tools."""
    data = replace(run, messages=stored_replay_messages(run), tools=None).to_dict()
    if run.tools is not None:
        data["tools"] = [tool if isinstance(tool, SettledTool) else tool.to_dict() for tool in run.tools]
    return data


class _StoredRow(NamedTuple):
    """What a save reads of a run's stored row, or of its team run's."""

    parent_run_id: str | None
    status: str
    seq: int
    created_at: int
    metadata: str | None
    interrupted_record: str | None
    rev: int | None


def _next_rev(stored: _StoredRow | None) -> int:
    return (stored.rev or 0) + 1 if stored is not None else 1


def _mirror(session: ConversationSession, saved: _Saved) -> None:
    """Make ``session``'s copy of a saved run what the store holds, in a new list.

    A removed run leaves with its member runs. A written run's copy is its row read back, never the record handed
    over: it replaces the session's copy, or goes last when the run took the next ``seq`` or the session held no copy.
    A final run's copy, or its absence, stays.
    """
    runs = list(session.runs)
    if saved.outcome == "removed":
        runs = runs_without(runs, [saved.run_id])
    elif saved.stored is not None:
        place = next((index for index, run in enumerate(runs) if run.run_id == saved.run_id), None)
        if place is None or saved.moved:
            runs = [*(run for run in runs if run.run_id != saved.run_id), saved.stored]
        else:
            runs[place] = saved.stored
    # A new list, so a reader of the old one is unaffected. Only the store assigns a session's runs and summary, and
    # async callers run its writes in the database's lane one at a time, so no write's assignment overtakes another's.
    session.runs = runs


def _ledger_metrics(data: Any) -> RunMetrics:  # noqa: ANN401 - a damaged row can hold any shape
    """Decode projected counters, raising on an invalid shape instead of treating it as zero."""
    metrics = RunMetrics.from_dict({"details": data.get("details")})
    metrics.tokens = stored_token_counts(data) or TokenCounts()
    for entry in chain.from_iterable((metrics.details or {}).values()):
        if not (isinstance(entry, ModelMetrics) and isinstance(entry.id, str) and isinstance(entry.provider, str)):
            raise TypeError
        entry.tokens = stored_token_counts(entry.tokens.to_dict()) or TokenCounts()
    return metrics


def _upsert_usage(
    connection: Connection,
    names: TableNames,
    session_id: str,
    usage_id: str,
    snapshot: dict[str, object],
) -> None:
    if not isinstance(connection, PostgresSession):
        connection.execute(usage_upsert_sql(names), (session_id, usage_id, json.dumps(snapshot)))
        return
    effective = snapshot.get("updated_at")
    if effective is None:
        effective = snapshot.get("created_at")
    # SQLite treats tokens like NaN as invalid JSON; retain malformed payloads for the reporter even in dated scans.
    try:
        encoded = json.dumps(snapshot, allow_nan=False)
    except ValueError:
        malformed = True
        encoded = json.dumps(snapshot)
    else:
        malformed = False
    metadata = snapshot.get("metadata")
    requester = metadata.get("requester_id") if isinstance(metadata, dict) else snapshot.get("user_id")
    connection.execute(
        f"INSERT INTO {connection.table(names.usage)} "  # noqa: S608
        "(store_id, session_id, run_id, usage_data, effective_at, malformed, kind, requester_id, parent_run_id) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?) ON CONFLICT(store_id, session_id, run_id) DO UPDATE SET "
        "usage_data = excluded.usage_data, effective_at = excluded.effective_at, malformed = excluded.malformed, "
        "kind = excluded.kind, requester_id = excluded.requester_id, parent_run_id = excluded.parent_run_id",
        (
            connection.store_id,
            session_id,
            usage_id,
            encoded,
            effective if isinstance(effective, (int, float)) and math.isfinite(effective) else None,
            malformed,
            snapshot.get("kind", "run"),
            requester,
            parent if isinstance(parent := snapshot.get("parent_run_id"), str) else None,
        ),
    )


def _move_update_time(connection: Connection, names: TableNames, session_id: str, updated_at: int) -> None:
    """Set the session row's update time, through which background readers learn of news (``list_updated_sessions``)."""
    connection.execute(
        f"UPDATE {table(connection, names.sessions)} SET updated_at = ? WHERE {store_scope(connection)}session_id = ?",  # noqa: S608
        (updated_at, session_id),
    )


def logged_runs(connection: Connection, names: TableNames, session_id: str) -> list[LoggedRun]:
    """Return every top-level run of the session with its ``seq``, in ``seq`` order, each in its replay view.

    A run that finishes after the turns it waited for takes the next ``seq``, so it sorts after them.
    """
    return _read_run_entries(connection, names, "run.session_id = ? AND run.parent_run_id IS NULL", (session_id,))


def runs_without(runs: Iterable[AnyRunRecord], run_ids: Iterable[str]) -> list[AnyRunRecord]:
    """Return ``runs`` minus ``run_ids`` and their member runs; team members are agents, so none has members."""
    removed = set(run_ids)
    return [run for run in runs if run.run_id not in removed and run.parent_run_id not in removed]


def persist_to(
    store: ConversationStore,
    session: ConversationSession,
    *,
    replays: Callable[[AnyRunRecord], bool] | None = None,
    usage_kind: IndependentUsageKind | None = None,
    on_saved: Callable[[AnyRunRecord], Awaitable[None]] | None = None,
) -> Callable[[AnyRunRecord], Awaitable[None]]:
    """Return the callback a run hands its terminal record to: save it to ``store`` with its usage, in the database's lane.

    A record saves as ``ConversationStore.save_run`` saves it with ``record_usage``, a turn later loads replay, unless
    ``replays`` rejects it: such a record is no turn, and only its usage is recorded (``_save_usage``). ``usage_kind``
    records that usage as the helper it names (``run_usage_snapshot``).
    The record, with its usage snapshot, and ``session.session_state``, which the run's tools change in place, are
    copied on the caller's task before the lane is awaited, so what lands is what was handed over. The state is written
    back, in the record's own transaction, when it differs from ``session.stored_session_state``, which every write of
    the field records, so a turn whose runs or checkpoints change the state and restore it stores it restored.
    The save mirrors itself in ``session.runs`` in the lane, where the session's saves run one at a time; it completes
    even when the caller is cancelled, as the lane's operations do. ``on_saved``, when given, runs after each record
    whose turn row is written.
    """

    async def persist(record: AnyRunRecord) -> None:
        data, kind, usage = _stored_dict(record), run_kind(record), run_usage_snapshot(record, kind=usage_kind)
        turn = replays is None or replays(record)

        def save(opened: ConversationStore, state: dict[str, Any]) -> SaveOutcome | None:
            if turn:
                return opened._save(session, data, kind, usage=usage, state=state)
            opened._save_usage(session, data, usage, state=state)
            return None

        outcome = await write_with_session_state(store, session, save)
        if outcome == "written" and on_saved is not None:
            await on_saved(record)

    return persist


async def write_with_session_state[Result](
    store: ConversationStore,
    session: ConversationSession,
    write: Callable[[ConversationStore, dict[str, Any]], Result],
) -> Result:
    """Run ``write`` in ``store``'s lane with a copy of ``session``'s state taken now, on the caller's task.

    The run's tools change the live state in place while the lane is busy, so the copy is taken before the lane is
    awaited. ``write`` hands it to the run save it makes (``state=``), which commits it with the run.
    """
    state = session_state_snapshot(session.session_state)
    return await run_session_storage_operation(
        lambda: store,
        lambda opened: write(opened, state),
        session_id=session.session_id,
    )


def _read_session_metadata(connection: Connection, names: TableNames, session_id: str) -> dict[str, Any] | None:
    row = connection.execute(
        f"SELECT metadata FROM {relation(connection, names.sessions)} WHERE session_id = ?",  # noqa: S608
        (session_id,),
    ).fetchone()
    return None if row is None else decoded_mapping(row[0])


def _session_state(raw_session_state: object) -> dict[str, Any]:
    """Return a row's ``session_state`` object, or an empty one when it holds none or no object."""
    return decoded_mapping(raw_session_state) or {}


def database_owner(connection: Connection, names: TableNames) -> HistoryScope:
    """Return the agent, team scope, or system usage ledger that owns the database, as its meta row records it."""
    singleton = "" if isinstance(connection, PostgresSession) else " WHERE id = 1"
    row = connection.execute(
        f"SELECT owner_kind, owner_id FROM {relation(connection, names.log_meta)}{singleton}",  # noqa: S608
    ).fetchone()
    assert row is not None
    return HistoryScope(kind=row[0], scope_id=row[1])


def ensure_session_row(
    connection: Connection,
    names: TableNames,
    session: ConversationSession,
) -> dict[str, Any] | None:
    """Create ``session``'s row in the caller's write transaction unless one exists, keeping one another writer made.

    The row names no owner, since the database's owner owns every session in it. Returns the copy of
    ``session.session_state`` a created row holds, for the caller to record as ``session.stored_session_state`` once
    its transaction commits, or None when the row existed. A caller whose write created the row reports it once the
    write commits (``report_created_row``).
    """
    # One encode reads the live state, as ``session_state_snapshot`` does, and the created row's copy decodes from it.
    session_state = json.dumps(session.session_state)
    column, value = stamp(connection)
    cursor = connection.execute(
        f"INSERT INTO {table(connection, names.sessions)} ({column}session_id, session_state, metadata, created_at, "  # noqa: S608
        f"updated_at) VALUES ({value}?, ?, ?, ?, ?) ON CONFLICT({column}session_id) DO NOTHING",
        (
            session.session_id,
            session_state,
            # No metadata is stored as the JSON text ``null``, never SQL NULL.
            json.dumps(session.metadata),
            session.created_at,
            session.created_at,
        ),
    )
    return json.loads(session_state) if cursor.rowcount else None


def _set_metadata(
    connection: Connection,
    names: TableNames,
    session_id: str,
    metadata: dict[str, Any] | None,
) -> None:
    connection.execute(
        f"UPDATE {table(connection, names.sessions)} SET metadata = ?, updated_at = ? "  # noqa: S608
        f"WHERE {store_scope(connection)}session_id = ?",
        (json.dumps(metadata), int(time()), session_id),
    )


def _insert_pg_session(
    db: PostgresSession,
    session: ConversationSession,
    metadata: dict[str, Any] | None,
    state: dict[str, Any],
    updated_at: int,
    *,
    requester: str | None = None,
    state_rev: int = 0,
) -> dict[str, Any]:
    # The caller holds the session advisory lock, so no other writer can insert this row.
    encoded = json.dumps(state)
    db.execute(
        f"INSERT INTO {db.table(db.names.sessions)} "  # noqa: S608
        "(store_id, session_id, user_id, session_state, metadata, created_at, updated_at, state_rev) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        (
            db.store_id,
            session.session_id,
            requester,
            encoded,
            json.dumps(metadata),
            session.created_at,
            updated_at,
            state_rev,
        ),
    )
    return json.loads(encoded)


def _save_pg_session(
    db: PostgresSession,
    session: ConversationSession,
    exists: bool,
    requester: str | None,
    state: dict[str, Any] | None,
    updated_at: int | None,
) -> dict[str, Any] | None:
    held = session.stored_session_state if exists else session.session_state
    override = state is not None and state != held
    now = int(time()) if override else None
    if not exists:
        return _insert_pg_session(
            db,
            session,
            session.metadata,
            state if state is not None else session.session_state,
            now if now is not None else (updated_at if updated_at is not None else session.created_at),
            requester=requester,
            state_rev=int(override),
        )
    if requester or override or updated_at is not None:
        changed = "(edits.state IS NOT NULL AND s.session_state IS DISTINCT FROM edits.state)"
        db.execute(
            f"WITH edits AS (SELECT ?::text AS requester, ?::text AS state, ?::bigint AS state_at, ?::bigint AS at) "  # noqa: S608
            f"UPDATE {db.table(db.names.sessions)} AS s SET user_id = COALESCE(s.user_id, edits.requester), "
            f"session_state = COALESCE(edits.state, s.session_state), state_rev = s.state_rev + {changed}::int, "
            f"updated_at = CASE WHEN {changed} THEN edits.state_at ELSE COALESCE(edits.at, s.updated_at) END "
            f"FROM edits WHERE {store_scope(db)}session_id = ? "
            f"AND (edits.at IS NOT NULL OR (s.user_id IS NULL AND edits.requester IS NOT NULL) OR {changed})",
            (requester, json.dumps(state) if override else None, now, updated_at, session.session_id),
        )
    return state if override else None


@dataclass(slots=True)
class _SessionRowWatch:
    """Whether a write ``watch_session_row`` watched created the row of session ``session_id`` in ``scope``."""

    scope: HistoryScope
    session_id: str
    created: bool = False


_SESSION_ROW_WATCH: ContextVar[_SessionRowWatch | None] = ContextVar("session_row_watch", default=None)


@contextmanager
def watch_session_row(scope: HistoryScope, session_id: str) -> Iterator[_SessionRowWatch]:
    """Watch the writes made in this block, and in the tasks and threads it starts, for one creating a session's row.

    The watch's ``created`` turns true once a write that created session ``session_id``'s row in ``scope`` commits.
    A write to a row that exists, one that rolls back, and one for another session or scope leave it alone.
    """
    watch = _SessionRowWatch(scope, session_id)
    token = _SESSION_ROW_WATCH.set(watch)
    try:
        yield watch
    finally:
        _SESSION_ROW_WATCH.reset(token)


def report_created_row(session: ConversationSession) -> None:
    """Tell the block watching this write that the write, now committed, created ``session``'s row."""
    watch = _SESSION_ROW_WATCH.get()
    if watch is not None and (watch.session_id, watch.scope) == (session.session_id, owner_scope(session)):
        watch.created = True


def _adopt_requester(
    connection: Connection,
    names: TableNames,
    session_id: str,
    requester_id: str | None,
) -> None:
    """Give a session row that has no requester the requester of a run saved into it; no other write names one.

    A conversation's first run names its requester, but the row is often created before that run is saved, by a
    write that knows no requester, such as a fold or a helper's usage, so a created row has none. The first requester
    a run names stays.
    """
    if requester_id:
        connection.execute(
            f"UPDATE {table(connection, names.sessions)} SET user_id = ? WHERE {store_scope(connection)}session_id = ? AND user_id IS NULL",  # noqa: S608
            (requester_id, session_id),
        )


def _cache_postgres_rows(key: tuple[str, str], rows: _Rows | None) -> None:
    # Another writer may commit before this publication. Its new rev always makes an old entry miss.
    if rows is None:
        return
    with _PG_WRITTEN_LOCK:
        if len(_PG_WRITTEN) >= _PG_WRITTEN_LIMIT:
            _PG_WRITTEN.pop(next(iter(_PG_WRITTEN)))
        _PG_WRITTEN[key] = rows


def _record_stored_state(session: ConversationSession, state: dict[str, Any] | None) -> None:
    """Record ``state``, the session state a committed write left in the row, as ``session.stored_session_state``."""
    if state is not None:
        session.stored_session_state = state


def _write_session_state(
    connection: Connection,
    names: TableNames,
    session_id: str,
    state: dict[str, Any],
) -> None:
    """Replace the ``session_state`` of an existing session row."""
    encoded = json.dumps(state)
    rev = ", state_rev = state_rev + 1" if isinstance(connection, PostgresSession) else ""
    distinct = " AND session_state IS DISTINCT FROM ?" if rev else ""
    connection.execute(
        f"UPDATE {table(connection, names.sessions)} SET session_state = ?, updated_at = ?{rev} "  # noqa: S608
        f"WHERE {store_scope(connection)}session_id = ?{distinct}",
        (encoded, int(time()), session_id, *((encoded,) if rev else ())),
    )


def _next_seq(connection: Connection, names: TableNames) -> int:
    """Hand out the database's next run ``seq`` in the caller's write transaction; the counter never goes back."""
    singleton = "TRUE" if isinstance(connection, PostgresSession) else "id = 1"
    row = connection.execute(
        f"UPDATE {table(connection, names.log_meta)} SET next_seq = next_seq + 1 "  # noqa: S608
        f"WHERE {store_scope(connection)}{singleton} RETURNING next_seq - 1",
    ).fetchone()
    assert row is not None
    return row[0]


def is_removed(
    connection: Connection,
    names: TableNames,
    session_id: str,
    run_id: str,
    parent_run_id: str | None,
) -> bool:
    """Return whether a cut removed run ``run_id``, or its team run ``parent_run_id``, from session ``session_id``."""
    removed = f"SELECT 1 FROM {relation(connection, names.log_removed)} WHERE session_id = ? AND run_id IN (?, ?)"  # noqa: S608
    return connection.execute(removed, (session_id, run_id, parent_run_id)).fetchone() is not None


def _write_run(
    connection: Connection,
    names: TableNames,
    session_id: str,
    data: dict[str, Any],
    kind: SessionKind,
    interrupted: bool,
    written: dict[str, _Rows],
    *,
    payload_digests: _PayloadDigests | None = None,
) -> _Saved:
    """Write one run from its stored dict by ``ConversationStore.save_run``'s rules; an interrupted one is not final.

    ``written`` holds what this process's latest saves of the database's unfinished runs left in their rows
    (``_Rows``); only rows that differ from the run's entry are written, and the entry is replaced by this save's.
    """
    run_id, parent_run_id, now = data["run_id"], data.get("parent_run_id"), int(time())
    known = written.pop(run_id, None)
    if is_removed(connection, names, session_id, run_id, parent_run_id):
        return _Saved(run_id, "removed", data.get("created_at") or now, now)
    rev = "rev" if isinstance(connection, PostgresSession) else "NULL"
    rows = {
        row[0]: _StoredRow(*row[1:])
        for row in connection.execute(
            f"SELECT run_id, parent_run_id, status, seq, created_at, metadata, CASE WHEN ? THEN record END, {rev} "  # noqa: S608
            f"FROM {relation(connection, names.log_runs)} WHERE session_id = ? AND run_id IN (?, ?)",
            (interrupted, session_id, run_id, parent_run_id),
        )
    }
    stored = rows.get(run_id)
    saved, data, known = _prepare_run(data, stored, rows.get(parent_run_id), known, now, interrupted=interrupted)
    if saved.outcome != "written":
        return saved
    if saved.moved:
        seq = _next_seq(connection, names)
    else:
        assert stored is not None
        seq = stored.seq
    columns, tools = upsert_run(
        connection,
        names,
        session_id,
        data,
        kind,
        seq=seq,
        created_at=saved.created_at,
        updated_at=now,
        known=known,
        payload_digests=payload_digests,
    )
    messages = set_visible_messages(
        connection,
        names,
        run_id,
        data["messages"],
        data["status"],
        known=known,
        payload_digests=payload_digests,
    )
    _adopt_requester(connection, names, session_id, data.get("user_id"))
    if stored is None or (kind == "team" and data["status"] == RunStatus.paused.value):
        # A new row can be another session's that holds the id, and a paused team run's copy holds its paused member
        # runs, which only a read of the log finds.
        [copied] = _read_runs(connection, names, "run.run_id = ?", (run_id,))
    else:
        copied = _written_copy(connection, names, session_id, data, columns, messages, tools)
    if data["status"] in _NON_VISIBLE:
        if len(written) >= _WRITTEN_PER_DATABASE:
            written.pop(next(iter(written)))
        rev_number = _next_rev(stored) if rev == "rev" else None
        written[run_id] = _saved_rows(seq, messages, tools, rev_number)
    return replace(saved, stored=copied)


def _prepare_run(
    data: dict[str, Any],
    stored: _StoredRow | None,
    team_run: _StoredRow | None,
    known: _Rows | None,
    now: int,
    *,
    interrupted: bool,
) -> tuple[_Saved, dict[str, Any], _Rows | None]:
    run_id, parent_run_id = data["run_id"], data.get("parent_run_id")
    if team_run is not None and team_run.parent_run_id is not None:
        msg = f"Run {run_id!r} names member run {parent_run_id!r} as its team run; team members have no members"
        raise ValueError(msg)
    # A top-level run, or a member's team run, whose stored status is visible is final; a member's own is not.
    judged = team_run if parent_run_id is not None else stored
    if not interrupted and judged is not None and judged.status not in _NON_VISIBLE:
        return _Saved(run_id, "final"), data, None
    if stored is None:
        moved, created_at = True, data.get("created_at") or now
    else:
        # A top-level run saved visible over its paused, cancelled, or errored row finished after the turns it awaited.
        moved = parent_run_id is None and stored.status in _NON_VISIBLE and data["status"] not in _NON_VISIBLE
        created_at = stored.created_at
        # An interrupted replay replaces the presentation, not the same run's provider attempts.
        calls = (decoded_mapping(stored.interrupted_record) or {}).get("provider_calls")
        data = {"provider_calls": calls, **data} if calls else data
    # Every save of a run stores what its turn's subagents cost so far: the record's, its stored row's, the context's.
    kept = decoded_mapping(stored.metadata) if stored is not None else None
    if cost := subagent_cost_metadata(data.get("metadata"), kept):
        data = {**data, "metadata": {**(data.get("metadata") or {}), **cost}}
    if stored is None or known is None or known.seq != stored.seq or known.rev != stored.rev:
        known = None
    return _Saved(run_id, "written", created_at, now, moved), data, known


def _select_pg_save(
    db: PostgresSession,
    session_id: str,
    run_id: str,
    parent: str | None,
    *,
    interrupted: bool,
    paused_team: bool,
) -> tuple[_PgRows, _PgRows, _PgRows, Iterable[tuple[Any, ...]]]:
    names = db.names
    scope = store_scope(db)
    sessions = db.table(names.sessions)
    exists = db.execute(
        f"SELECT EXISTS(SELECT 1 FROM {sessions} WHERE {scope}session_id = ?), "  # noqa: S608
        f"EXISTS(SELECT 1 FROM {db.table(names.log_removed)} WHERE {scope}session_id = ? AND run_id IN (?, ?)), "
        f"EXISTS(SELECT 1 FROM {sessions} WHERE {scope}session_id = ? AND user_id IS NOT NULL)",
        (session_id, session_id, run_id, parent, session_id),
    )
    records = db.execute(
        "SELECT run_id, session_id, parent_run_id, status, seq, created_at, metadata, CASE WHEN ? THEN record END, rev "  # noqa: S608
        f"FROM {db.table(names.log_runs)} WHERE {scope}run_id IN (?, ?)",
        (interrupted, run_id, parent),
    )
    folded = db.execute(
        f"SELECT message_id FROM {db.table(names.log_messages)} WHERE {scope}run_id = ? AND folded_by IS NOT NULL",  # noqa: S608
        (run_id,),
    )
    members = (
        _select_pg_runs(
            db,
            names,
            "run.parent_run_id = ? AND run.status = ? ORDER BY run.seq",
            (run_id, RunStatus.paused.value),
        )
        if paused_team
        else ()
    )
    return exists, records, folded, members


def _commit_pg_save(
    db: PostgresSession,
    session_id: str,
    data: dict[str, Any],
    kind: SessionKind,
    saved: _Saved,
    stored: _StoredRow | None,
    known: _Rows | None,
    folded: Iterable[tuple[Any, ...]],
    members: Iterable[tuple[Any, ...]],
    write_session: Callable[[], dict[str, Any] | None],
) -> tuple[_Saved, dict[str, Any] | None, _Rows | None]:
    if saved.outcome != "written":
        with db.commit_pipeline():
            mirrored = write_session()
        return saved, mirrored, None

    run_id, columns = saved.run_id, run_columns(data, kind)
    raw_tools = data.get("tools") or []
    tools, changed_tools, trim_tools = _encode_tools(raw_tools, known)
    messages, changed_messages, trim_messages = _encode_messages(run_id, data["messages"], data["status"], known)
    copied = _run_copy(session_id, data, columns, messages, tools, {row[0] for row in folded})
    _with_members([LoggedRun(0, copied)], [entry.value for entry in _decode_runs(members)])
    run_args = (data.get("parent_run_id"), *astuple(columns), saved.updated_at, _digest(columns.record))

    with db.commit_pipeline():
        # Lock or insert the session before touching the store's sequence counter. Existing children go first too.
        mirrored = write_session()
        if stored is None:
            sequence = _queue_pg_run(db, session_id, saved, run_args, new=True)
        _write_tools(db, db.names, run_id, raw_tools, changed_tools, trim=stored is not None and trim_tools)
        _write_messages(db, db.names, run_id, messages, changed_messages, trim=stored is not None and trim_messages)
        if stored is not None:
            sequence = _queue_pg_run(db, session_id, saved, run_args, new=False)

    row = sequence.fetchone()
    assert row is not None
    cached = _saved_rows(row[0], messages, tools, _next_rev(stored)) if data["status"] in _NON_VISIBLE else None
    return replace(saved, stored=copied), mirrored, cached


def _queue_pg_run(
    db: PostgresSession,
    session_id: str,
    saved: _Saved,
    run_args: tuple[object, ...],
    *,
    new: bool,
) -> _PgRows:
    runs = db.table(db.names.log_runs)
    columns = ("parent_run_id", *_RECORD_COLUMNS, "updated_at", "data_hash")
    alloc, alloc_args = "", ()
    if saved.moved:
        alloc = (
            f"WITH alloc AS (UPDATE {db.table(db.names.log_meta)} SET next_seq = next_seq + 1 "  # noqa: S608
            "WHERE store_id = ? RETURNING next_seq - 1 AS seq) "
        )
        alloc_args = (db.store_id,)
    if new:
        # Do not upsert: another session can race this run ID. The PK error aborts the batch and rolls back alloc.
        return db.execute(
            f"{alloc}INSERT INTO {runs} (store_id, run_id, session_id, created_at, {', '.join(columns)}, seq) "  # noqa: S608
            f"VALUES (?, ?, ?, ?, {', '.join('?' * len(columns))}, (SELECT seq FROM alloc)) RETURNING seq",
            (*alloc_args, db.store_id, saved.run_id, session_id, saved.created_at, *run_args),
        )
    assignments = ", ".join(f"{column} = ?" for column in columns)
    seq = ", seq = (SELECT seq FROM alloc)" if saved.moved else ""
    return db.execute(
        f"{alloc}UPDATE {runs} SET {assignments}, rev = rev + 1{seq} "  # noqa: S608
        f"WHERE {store_scope(db)}run_id = ? AND session_id = ? RETURNING seq",
        (*alloc_args, *run_args, saved.run_id, session_id),
    )


def _written_copy(
    connection: Connection,
    names: TableNames,
    session_id: str,
    data: Mapping[str, Any],
    columns: RunColumns,
    messages: _MessageRows,
    tools: list[_EncodedRow],
) -> AnyRunRecord:
    """Return the run just written to its stored row as a read of it returns it.

    Its message rows are ``messages`` less the ones a fold flagged, and its tool rows are ``tools``.
    """
    run_id, messages_table = data["run_id"], relation(connection, names.log_messages)
    folded_sql = f"SELECT message_id FROM {messages_table} WHERE run_id = ? AND folded_by IS NOT NULL"  # noqa: S608
    folded = {message_id for (message_id,) in connection.execute(folded_sql, (run_id,))}
    return _run_copy(session_id, data, columns, messages, tools, folded)


def _run_copy(
    session_id: str,
    data: Mapping[str, Any],
    columns: RunColumns,
    messages: _MessageRows,
    tools: list[_EncodedRow],
    folded: set[str],
) -> AnyRunRecord:
    record = run_record(data["run_id"], session_id, data.get("parent_run_id"), columns, [], []).value
    record.messages = [
        Message.from_dict(json.loads(value) if isinstance(value, str) else value)
        for message_id, (_, value, _) in messages.items()
        if message_id not in folded
    ]
    record.tools = (
        [ToolExecution.from_dict(json.loads(value) if isinstance(value, str) else value) for value, _ in tools]
        if columns.has_tools
        else None
    )
    return record


def upsert_run(
    connection: Connection,
    names: TableNames,
    session_id: str,
    data: Mapping[str, Any],
    kind: SessionKind,
    *,
    seq: int,
    created_at: int,
    updated_at: int,
    known: _Rows | None = None,
    payload_digests: _PayloadDigests | None = None,
) -> tuple[RunColumns, list[_EncodedRow]]:
    """Upsert the row and the tool rows of the run whose stored dict is ``data``; return its columns and tool rows.

    A stored row keeps its ``session_id`` and ``created_at``. An update rather than a replace, which would cascade the
    run's message rows away. Tool rows are keyed by their place in the list, so a save that appends a tool execution
    writes that one row; changed rows are rewritten and rows past the list's end deleted. A tool row whose data digest
    ``known``, what the run's previous save left, holds at its place is not sent.
    """
    written = ("parent_run_id", *_RECORD_COLUMNS, "seq", "updated_at")
    run_id, parent_run_id, columns = data["run_id"], data.get("parent_run_id"), run_columns(data, kind)
    column, value = stamp(connection)
    pg = isinstance(connection, PostgresSession)
    extra: tuple[bytes, ...] = (_digest(columns.record),) if pg else ()
    if pg:
        written += ("data_hash",)
    fence = ", rev = target.rev + 1 WHERE target.session_id = excluded.session_id" if pg else ""
    cursor = connection.execute(
        f"INSERT INTO {table(connection, names.log_runs)} AS target "  # noqa: S608
        f"({column}run_id, session_id, created_at, {', '.join(written)}) "
        f"VALUES ({value}{', '.join('?' * (len(written) + 3))}) "
        f"ON CONFLICT({column}run_id) DO UPDATE SET {', '.join(f'{c} = excluded.{c}' for c in written)}{fence}",
        (run_id, session_id, created_at, parent_run_id, *astuple(columns), seq, updated_at, *extra),
    )
    if not cursor.rowcount:
        raise ValueError(_RUN_ID_CONFLICT)
    raw_tools = data.get("tools") or []
    split = not pg and (known is not None or columns.status in _NON_VISIBLE)
    tools, changed, trim = _encode_tools(raw_tools, known, split=split, payload_digests=payload_digests)
    _write_tools(connection, names, run_id, raw_tools, changed, trim=trim)
    return columns, tools


def _encode_tools(
    raw_tools: Sequence[Mapping[str, Any] | SettledTool],
    known: _Rows | None,
    *,
    split: bool = False,
    payload_digests: _PayloadDigests | None = None,
) -> tuple[list[_EncodedRow], list[tuple[int, str, bytes]], bool]:
    stored = known.tools if known is not None else []
    key = "result" if split else None
    tools: list[_EncodedRow] = []
    changed = []
    for i, tool in enumerate(raw_tools):
        prior = stored[i] if i < len(stored) else None
        if isinstance(tool, SettledTool):
            value = tool.to_dict() if tool.external_result else tool.row
            tools.append((value, tool.digest))
            if prior != tool.digest:
                text = tool.checkpoint_row or (value if isinstance(value, str) else json.dumps(value))
                changed.append((i, text, tool.digest))
            continue
        value, digest = _encode_row(tool, key, prior, payload_digests)
        tools.append((value, digest))
        if prior != digest:
            assert isinstance(value, str)
            changed.append((i, value, digest))
    return tools, changed, known is None or len(tools) < len(stored)


def _write_tools(
    connection: Connection,
    names: TableNames,
    run_id: str,
    raw_tools: Sequence[Mapping[str, Any] | SettledTool],
    changed: list[tuple[int, str, bytes]],
    *,
    trim: bool,
) -> None:
    target = table(connection, names.log_tools)
    if not isinstance(connection, PostgresSession):
        connection.executemany(
            f"INSERT INTO {target} (run_id, ord, data) VALUES (?, ?, ?) ON CONFLICT(run_id, ord) "  # noqa: S608
            "DO UPDATE SET data = excluded.data WHERE data IS NOT excluded.data",
            [(run_id, i, text) for i, text, _ in changed],
        )
    elif changed:
        connection.execute(
            f"INSERT INTO {target} AS target (store_id, run_id, ord, data, data_hash, tool_call_id) "  # noqa: S608
            "SELECT ?, ?, batch.* FROM unnest(?::int[], ?::text[], ?::bytea[], ?::text[]) AS batch "
            "ON CONFLICT(store_id, run_id, ord) DO UPDATE SET data = excluded.data, data_hash = excluded.data_hash, "
            "tool_call_id = excluded.tool_call_id WHERE target.data_hash <> excluded.data_hash",
            (
                connection.store_id,
                run_id,
                *map(list, zip(*changed, strict=True)),
                [
                    tool.tool_call_id if isinstance(tool, SettledTool) else tool.get("tool_call_id")
                    for tool in (raw_tools[i] for i, *_ in changed)
                ],
            ),
        )
    if trim:
        connection.execute(
            f"DELETE FROM {target} WHERE {store_scope(connection)}run_id = ? AND ord >= ?",  # noqa: S608
            (run_id, len(raw_tools)),
        )


def _join_covering_row(
    connection: Connection,
    names: TableNames,
    session_id: str,
    scope_key: str,
    seq: int,
    metadata: Mapping[str, Any],
) -> None:
    """Add a visible run's event ids to the summary row that covers it, so redacting a reply linked later still cuts it.

    The covering row is the scope's first row by ``id`` whose ``through`` reaches the run's ``seq``. A run at or behind
    the latest barrier's ``through`` is retired and joins none; for any other run, since ``through`` never decreases in
    ``id`` order, that row comes after the latest barrier and has text.
    """
    summaries = relation(connection, names.log_summaries)
    covering = connection.execute(
        f"SELECT id, event_ids, seen_event_ids FROM {summaries} WHERE session_id = ? AND scope_key = ? "  # noqa: S608
        f"AND through >= ? AND ? > COALESCE((SELECT through FROM {summaries} WHERE session_id = ? "
        "AND scope_key = ? AND summary IS NULL ORDER BY id DESC LIMIT 1), 0) ORDER BY id LIMIT 1",
        (session_id, scope_key, seq, seq, session_id, scope_key),
    ).fetchone()
    if covering is not None:
        summary_id, stored_event_ids, stored_seen = covering
        event_ids, seen = summary_event_sets([metadata])
        if not isinstance(connection, PostgresSession):
            stored_event_ids, stored_seen = json.loads(stored_event_ids), json.loads(stored_seen)
        connection.execute(
            f"UPDATE {table(connection, names.log_summaries)} SET event_ids = ?, seen_event_ids = ? "  # noqa: S608
            f"WHERE {store_scope(connection)}id = ?",
            (
                array(connection, sorted({*stored_event_ids, *event_ids})),
                array(connection, sorted({*stored_seen, *seen})),
                summary_id,
            ),
        )


def set_visible_messages(
    connection: Connection,
    names: TableNames,
    run_id: str,
    messages: Sequence[Mapping[str, Any]],
    status: str,
    known: _Rows | None = None,
    *,
    payload_digests: _PayloadDigests | None = None,
) -> _MessageRows:
    """Make the replay view of run ``run_id``, saved with ``status``, its message dicts, rewriting changed rows only.

    History copies are never stored, and system messages only while the run is paused, for its continuation. A row a
    fold took stays as it is, so it never replays again, and an unfolded row the list no longer holds is deleted. A
    list holding one message id twice raises rather than keeping one copy. A row whose place and data digest ``known``,
    what the run's previous save left, holds is not sent. Returns each row's place, JSON or decoded value, and digest.
    """
    split = not isinstance(connection, PostgresSession) and (known is not None or status in _NON_VISIBLE)
    rows, changed, trim = _encode_messages(
        run_id,
        messages,
        status,
        known,
        split=split,
        payload_digests=payload_digests,
    )
    _write_messages(connection, names, run_id, rows, changed, trim=trim)
    return rows


type _MessageRows = dict[str, tuple[int, _RowValue, bytes]]
type _MessageChange = tuple[Mapping[str, Any], int, str, bytes]


def _encode_messages(
    run_id: str,
    messages: Sequence[Mapping[str, Any]],
    status: str,
    known: _Rows | None,
    *,
    split: bool = False,
    payload_digests: _PayloadDigests | None = None,
) -> tuple[_MessageRows, list[_MessageChange], bool]:
    paused = status == RunStatus.paused.value
    kept = [
        message for message in messages if not message.get("from_history") and (paused or message["role"] != "system")
    ]
    ids = [message["id"] for message in kept]
    if len(set(ids)) < len(ids):
        msg = f"Run {run_id!r} holds a message id twice"
        raise ValueError(msg)
    stored = known.messages if known is not None else {}
    key = "content" if split else None
    rows: _MessageRows = {}
    changed = []
    for position, message in enumerate(kept):
        message_id = message["id"]
        old = stored.get(message_id)
        prior = old[1] if old is not None and old[0] == position else None
        value, digest = _encode_row(message, key, prior, payload_digests)
        rows[message_id] = (position, value, digest)
        if prior != digest:
            assert isinstance(value, str)
            changed.append((message, position, value, digest))
    # The previous save's unfolded rows are all the run's unfolded rows; when the list still holds each, none goes.
    return rows, changed, known is None or not stored.keys() <= rows.keys()


def _write_messages(
    connection: Connection,
    names: TableNames,
    run_id: str,
    rows: _MessageRows,
    changed: list[_MessageChange],
    *,
    trim: bool,
) -> None:
    target = table(connection, names.log_messages)
    if isinstance(connection, PostgresSession):
        _pg_messages(connection, target, run_id, changed)
    else:
        connection.executemany(
            f"INSERT INTO {target} (run_id, message_id, ord, data) VALUES (?, ?, ?, ?) ON CONFLICT(run_id, message_id) "  # noqa: S608
            "DO UPDATE SET ord = excluded.ord, data = excluded.data "
            "WHERE folded_by IS NULL AND (ord, data) IS NOT (excluded.ord, excluded.data)",
            [(run_id, m["id"], position, text) for m, position, text, _ in changed],
        )
    if trim:
        predicate = matching(connection, "message_id", negate=True)
        connection.execute(
            f"DELETE FROM {target} WHERE {store_scope(connection)}run_id = ? AND folded_by IS NULL AND {predicate}",  # noqa: S608
            (run_id, array(connection, list(rows))),
        )


def save_native_after_checkpoint(
    connection: Connection,
    names: TableNames,
    session_id: str,
    run_id: str,
    message_id: str,
    checkpoint: dict[str, Any],
) -> bool:
    """Stamp a visible message without changing its replay position or other provider data."""
    target = table(connection, names.log_messages)
    if not isinstance(connection, PostgresSession):
        path = f"$.provider_data.{AFTER_CHECKPOINT_KEY}"
        return bool(
            connection.execute(
                f"UPDATE {target} SET data = json_set(data, ?, json(?)) "  # noqa: S608
                "WHERE run_id = ? AND message_id = ? AND folded_by IS NULL AND json_extract(data, ?) IS NOT ?",
                (path, json.dumps(checkpoint), run_id, message_id, f"{path}.route", checkpoint["route"]),
            ).rowcount,
        )
    where = f"{store_scope(connection)}run_id = ? AND message_id = ? AND folded_by IS NULL"
    row = connection.execute(f"SELECT data FROM {target} WHERE {where}", (run_id, message_id)).fetchone()  # noqa: S608
    if row is None:
        return False
    message = json.loads(row[0])
    provider_data = message.get("provider_data") or {}
    current = provider_data.get(AFTER_CHECKPOINT_KEY)
    if isinstance(current, dict) and current.get("route") == checkpoint["route"]:
        return False
    message["provider_data"] = {**provider_data, AFTER_CHECKPOINT_KEY: checkpoint}
    data = json.dumps(message)
    connection.execute(
        f"UPDATE {target} SET data = ?, data_hash = ? WHERE {where}",  # noqa: S608
        (data, _digest(data), run_id, message_id),
    )
    connection.execute(
        f"UPDATE {table(connection, names.log_runs)} SET rev = rev + 1 "  # noqa: S608
        f"WHERE {store_scope(connection)}session_id = ? AND run_id = ?",
        (session_id, run_id),
    )
    return True


def _pg_messages(
    connection: PostgresSession,
    target: str,
    run_id: str,
    rows: Sequence[tuple[Mapping[str, Any], int, str, bytes]],
    *,
    folded_by: int | None = None,
) -> None:
    if not rows:
        return
    update = (
        "folded_by = excluded.folded_by, ord = excluded.ord"
        if folded_by is not None
        else (
            "ord = excluded.ord, data = excluded.data, data_hash = excluded.data_hash, role = excluded.role, "
            "tool_call_id = excluded.tool_call_id, content_is_text = excluded.content_is_text, is_wake = excluded.is_wake"
        )
    )
    changed = (
        "" if folded_by is not None else "AND (target.ord, target.data_hash) <> (excluded.ord, excluded.data_hash)"
    )
    projections = [
        (
            m["id"],
            position,
            text,
            digest,
            m.get("role"),
            m.get("tool_call_id"),
            isinstance(m.get("content"), str),
            isinstance(provider_data := m.get("provider_data"), dict)
            and provider_data.get("mindroom_runtime_event") == "wake",
        )
        for m, position, text, digest in rows
    ]
    connection.execute(
        f"INSERT INTO {target} AS target (store_id, run_id, folded_by, message_id, ord, data, data_hash, "  # noqa: S608
        "role, tool_call_id, content_is_text, is_wake) SELECT ?, ?, ?, batch.* FROM "
        "unnest(?::text[], ?::int[], ?::text[], ?::bytea[], ?::text[], ?::text[], ?::bool[], ?::bool[]) AS batch "
        f"ON CONFLICT(store_id, run_id, message_id) DO UPDATE SET {update} WHERE target.folded_by IS NULL {changed}",
        (connection.store_id, run_id, folded_by, *map(list, zip(*projections, strict=True))),
    )


def _read_runs(
    connection: Connection,
    names: TableNames,
    condition: str,
    parameters: tuple[object, ...],
    *,
    members_in_result: bool = False,
) -> list[AnyRunRecord]:
    return [
        entry.run
        for entry in _read_run_entries(connection, names, condition, parameters, members_in_result=members_in_result)
    ]


def _read_run_entries(
    connection: Connection,
    names: TableNames,
    condition: str,
    parameters: tuple[object, ...],
    *,
    members_in_result: bool = False,
) -> list[LoggedRun]:
    entries = _decoded_runs(connection, names, f"{condition} ORDER BY run.seq", parameters)
    teams = [
        run.run_id
        for entry in entries
        if isinstance(run := entry.value.run, TeamRunRecord) and run.status is RunStatus.paused
    ]
    extra = []
    if teams and not members_in_result:
        predicate = matching(connection, "run.parent_run_id")
        extra = _decoded_runs(
            connection,
            names,
            f"{predicate} AND run.status = ? ORDER BY run.seq",
            (array(connection, teams), RunStatus.paused.value),
        )
    return _with_members([entry.value for entry in entries], [entry.value for entry in extra])


def _with_members(entries: list[LoggedRun], extra: list[LoggedRun]) -> list[LoggedRun]:
    members: defaultdict[str, list[RunRecord]] = defaultdict(list)
    for _, member in extra or entries:
        if isinstance(member, RunRecord) and member.parent_run_id is not None and member.status is RunStatus.paused:
            members[member.parent_run_id].append(member)
    for _, run in entries:
        if isinstance(run, TeamRunRecord) and run.status is RunStatus.paused:
            # Extra rows belong only to this continuation. Rows also returned in entries need an independent copy.
            paused = members[run.run_id]
            run.member_responses = paused if extra else copy.deepcopy(paused)
    return entries


def _select_pg_runs(
    connection: PostgresSession,
    names: TableNames,
    condition: str,
    parameters: tuple[object, ...],
) -> _PgRows:
    """Fetch each record and its ordered replay rows in one query without a message/tool cross product."""
    messages, tools = connection.table(names.log_messages), connection.table(names.log_tools)
    return connection.execute(
        f"SELECT seq, run_id, session_id, parent_run_id, {', '.join(_RECORD_COLUMNS)}, "  # noqa: S608
        f"ARRAY(SELECT msg.data FROM {messages} AS msg WHERE msg.store_id = run.store_id "
        "AND msg.run_id = run.run_id AND msg.folded_by IS NULL ORDER BY msg.ord), "
        f"ARRAY(SELECT tool.data FROM {tools} AS tool WHERE tool.store_id = run.store_id "
        "AND tool.run_id = run.run_id ORDER BY tool.ord) "
        f"FROM {relation(connection, names.log_runs)} AS run WHERE {condition}",
        parameters,
    )


def _logged_run(seq: int, decoded: Decoded[AnyRunRecord]) -> Decoded[LoggedRun]:
    return Decoded(LoggedRun(seq, decoded.value), decoded.complete)


def _decode_runs(rows: Iterable[tuple[Any, ...]]) -> list[Decoded[LoggedRun]]:
    return [
        _logged_run(
            seq,
            run_record(
                run_id,
                session_id,
                parent,
                RunColumns(*columns),
                list(map(json.loads, messages)),
                list(map(json.loads, tools)),
            ),
        )
        for seq, run_id, session_id, parent, *columns, messages, tools in rows
    ]


def _decoded_runs(
    connection: Connection,
    names: TableNames,
    condition: str,
    parameters: tuple[object, ...],
) -> list[Decoded[LoggedRun]]:
    """Decode runs in their replay view; each call parses its own copy of the JSON."""
    rows = (
        _select_pg_runs(connection, names, condition, parameters)
        if isinstance(connection, PostgresSession)
        else _select_sqlite_runs(connection, names, condition, parameters)
    )
    return _decode_runs(rows)


def _select_sqlite_runs(
    connection: sqlite3.Connection,
    names: TableNames,
    condition: str,
    parameters: tuple[object, ...],
) -> Iterator[tuple[Any, ...]]:
    rows = deque(
        connection.execute(
            f"SELECT seq, run_id, session_id, parent_run_id, {', '.join(_RECORD_COLUMNS)} "  # noqa: S608
            f"FROM {relation(connection, names.log_runs)} AS run WHERE {condition}",
            parameters,
        ),
    )
    run_ids = [row[1] for row in rows]
    messages = _collect_rows_by_run(connection, names.log_messages, run_ids, "folded_by IS NULL")
    tools = _collect_rows_by_run(connection, names.log_tools, run_ids)

    def consume() -> Iterator[tuple[Any, ...]]:
        # All SQL has completed; drop each run's raw payloads as decoding advances.
        while rows:
            row = rows.popleft()
            run_id = row[1]
            yield (*row, messages.pop(run_id, ()), tools.pop(run_id, ()))

    return consume()


def _collect_rows_by_run(
    connection: Connection,
    table: str,
    run_ids: list[str],
    condition: str = "TRUE",
) -> dict[str, list[str]]:
    rows: defaultdict[str, list[str]] = defaultdict(list)
    for run_id, data in _select_rows_by_run(connection, table, run_ids, condition):
        rows[run_id].append(data)
    return rows


def _select_rows_by_run(
    connection: Connection,
    table: str,
    run_ids: Sequence[str],
    condition: str,
) -> Iterable[tuple[Any, ...]]:
    """Select raw JSON rows grouped by run and ordered by ``ord``."""
    predicate = matching(connection, "run_id")
    return connection.execute(
        f"SELECT run_id, data FROM {relation(connection, table)} WHERE {condition} "  # noqa: S608
        f"AND {predicate} ORDER BY run_id, ord",
        (array(connection, run_ids),),
    )


def read_run_messages(
    connection: Connection,
    names: TableNames,
    run_ids: Sequence[str],
) -> dict[str, list[Message]]:
    """Decode the unfolded stored messages of ``run_ids`` in ``ord`` order using the store's message codec."""
    if not run_ids:
        return {}
    messages: dict[str, list[Message]] = {}
    for run_id, data in _select_rows_by_run(connection, names.log_messages, run_ids, "folded_by IS NULL"):
        messages.setdefault(run_id, []).append(Message.from_dict(json.loads(data)))
    return messages


def _loads_sql(alias: str, summaries: str) -> str:
    """Return the SQL condition under which run ``alias`` loads as a top-level run.

    A paused, cancelled, or errored run loads wherever it sits; any other loads unless its scope's latest summary
    row, a barrier included, covers it. Every run of a scope without summary rows loads.
    """
    return (
        f"({alias}.parent_run_id IS NULL AND ({alias}.status IN ({NON_VISIBLE_RUN_STATUS_SQL}) OR "
        f"{_after_latest_summary_sql(alias, summaries)}))"
    )


def _after_latest_summary_sql(alias: str, summaries: str, *, barrier_only: bool = False) -> str:
    """Match runs past the latest summary row, or just past the latest barrier when recalling folded results."""
    barrier = " AND row.summary IS NULL" if barrier_only else ""
    return (
        f"{alias}.seq > COALESCE("  # noqa: S608
        f"(SELECT row.through FROM {summaries} AS row WHERE row.session_id = {alias}.session_id "
        f"AND row.scope_key = {alias}.scope_key{barrier} ORDER BY row.id DESC LIMIT 1), 0)"
    )


def store_fold(
    connection: Connection,
    names: TableNames,
    session_id: str,
    run: AnyRunRecord,
    messages: Sequence[Message],
    member_run_ids: Collection[str],
    summary_id: int,
) -> None:
    """Store what fold summary ``summary_id`` took out of ``run``, the live running record, in the caller's transaction.

    The run takes the next ``seq``, so it sorts after the summary; one without a row gets a cancelled one with its live
    scalars and metadata, which a crash leaves as a run that does not replay. The folded ``messages``, and the run's
    member runs that ``member_run_ids`` names, are flagged with the summary, a stored message keeping its data, so none
    replays again. The caller creates the session row (``ensure_session_row``) before it inserts the summary row.
    """
    runs, now, seq = table(connection, names.log_runs), int(time()), _next_seq(connection, names)
    move = f"UPDATE {runs} SET seq = ? WHERE {store_scope(connection)}session_id = ? AND run_id = ?"  # noqa: S608
    if not connection.execute(move, (seq, session_id, run.run_id)).rowcount:
        data = {**run.to_dict(), "status": RunStatus.cancelled.value, "tools": None}
        created_at, kind = run.created_at or now, run_kind(run)
        upsert_run(connection, names, session_id, data, kind, seq=seq, created_at=created_at, updated_at=now)
    folded = [message.to_dict() for message in messages]
    flag_folded(connection, names, session_id, run.run_id, folded, member_run_ids, summary_id)


def flag_folded(
    connection: Connection,
    names: TableNames,
    session_id: str,
    run_id: str,
    messages: Sequence[Mapping[str, Any]],
    member_run_ids: Collection[str],
    summary_id: int,
) -> None:
    """Flag the message dicts ``messages`` of stored run ``run_id`` and its member runs ``member_run_ids`` as folded.

    Summary ``summary_id`` took them, in the caller's transaction. A message the run does not hold yet is stored
    folded; one it holds keeps its data and gains the flag. Either way it takes its place in ``messages`` as its
    ``ord``, so each fold's messages read in the fold's order. A message or member run keeps the flag and place of the
    first fold that took it, and none replays again.
    """
    target = table(connection, names.log_messages)
    runs = table(connection, names.log_runs)
    where = store_scope(connection)
    if isinstance(connection, PostgresSession):
        # A fold changes the replay view even if the record's scalar fields are untouched.
        connection.execute(
            f"UPDATE {runs} SET rev = rev + 1 WHERE {where}session_id = ? AND run_id = ?",  # noqa: S608
            (session_id, run_id),
        )
        _pg_messages(
            connection,
            target,
            run_id,
            [
                (message, i, text, _digest(text))
                for i, (message, text) in enumerate(zip(messages, map(json.dumps, messages), strict=True))
            ],
            folded_by=summary_id,
        )
    else:
        connection.executemany(
            f"INSERT INTO {target} (run_id, message_id, ord, folded_by, data) "  # noqa: S608
            "VALUES (?, ?, ?, ?, ?) ON CONFLICT(run_id, message_id) DO UPDATE SET folded_by = excluded.folded_by, "
            "ord = excluded.ord WHERE folded_by IS NULL",
            [(run_id, message["id"], i, summary_id, json.dumps(message)) for i, message in enumerate(messages)],
        )
    predicate = matching(connection, "run_id")
    connection.execute(
        f"UPDATE {runs} SET folded_by = ? WHERE {where}session_id = ? AND parent_run_id = ? "  # noqa: S608
        f"AND folded_by IS NULL AND {predicate}",
        (summary_id, session_id, run_id, array(connection, sorted(member_run_ids))),
    )


def delete_runs_in_transaction(
    connection: Connection,
    names: TableNames,
    run_ids: Collection[str],
    *,
    session_id: str,
) -> set[str]:
    """Delete session ``session_id``'s runs ``run_ids`` with their members and messages; return the deleted ids.

    It records no removed run and keeps every summary row; a caller that cuts or retires history records the removed
    runs itself.
    """
    if not run_ids:
        return set()
    selected = array(connection, sorted(run_ids))
    direct, member = matching(connection, "run_id"), matching(connection, "parent_run_id")
    return {
        run_id
        for (run_id,) in connection.execute(
            f"DELETE FROM {table(connection, names.log_runs)} WHERE {store_scope(connection)}session_id = ? "  # noqa: S608
            f"AND ({direct} OR {member}) RETURNING run_id",
            (session_id, selected, selected),
        )
    }


__all__ = [
    "BUSY_TIMEOUT_SECONDS",
    "ConversationStore",
    "LoggedRun",
    "SaveOutcome",
    "connect_conversation_database",
    "connect_read_only_conversation_database",
    "database_owner",
    "delete_runs_in_transaction",
    "ensure_session_row",
    "flag_folded",
    "is_removed",
    "logged_runs",
    "open_prepared_conversation_store",
    "persist_to",
    "read_run_messages",
    "report_created_row",
    "runs_without",
    "save_compaction_usage",
    "save_native_after_checkpoint",
    "set_visible_messages",
    "store_fold",
    "stored_replay_messages",
    "upsert_run",
    "watch_session_row",
    "write_with_session_state",
]
