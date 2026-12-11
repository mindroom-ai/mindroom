"""SQLite journals: WAL readers and a queued writer on disk, one serial connection in memory.

The Matrix runtime shares its disk backend across bots and thread exports, so their writes
are serialized by one writer task, which commits the writes queued at once in
one transaction. ``mindroom threads export`` calls the running API and uses
that same writer. Separate processes have separate queues and rely on SQLite's
busy timeout to wait for the database write lock.

If batch admission fails, its writes roll back and the Nio batch remains
unacknowledged for retry. A successful application commit must reach disk before
Nio is told it can release the batch.
"""

from __future__ import annotations

import asyncio
import sqlite3
import threading
from dataclasses import dataclass, field
from functools import partial
from typing import TYPE_CHECKING, Any

from mindroom.file_locks import release_file_lock, try_exclusive_file_lock
from mindroom.sqlite_utils import enter_wal

from .offloading import ThreadOffload, settled
from .schema import SQLITE_DIALECT, SchemaDialect, render, schema_statements
from .upgrades import upgrade_schema
from .write_queue import CLOSED_MESSAGE, WriteOutcome, WriteQueue

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path
    from typing import TextIO

    from .backend import Operation, PublishSignals, Row

__all__ = ["MemorySqliteBackend", "SqliteBackend"]

_BUSY_TIMEOUT_MILLISECONDS = 10_000
# The first SQLite release with a built-in ``octet_length``.
_OCTET_LENGTH_VERSION = (3, 43, 0)


@dataclass(frozen=True, slots=True)
class _SqliteTransaction:
    """Statement execution against one open SQLite connection."""

    connection: sqlite3.Connection
    signals: list[object] = field(default_factory=list)

    def execute(self, sql: str, params: Sequence[Any] = ()) -> None:
        """Run one statement."""
        self.connection.execute(render(sql, SQLITE_DIALECT), tuple(params))

    def fetchone(self, sql: str, params: Sequence[Any] = ()) -> Row | None:
        """Run one query and return its first row, if any."""
        return self.connection.execute(render(sql, SQLITE_DIALECT), tuple(params)).fetchone()

    def fetchall(self, sql: str, params: Sequence[Any] = ()) -> tuple[Row, ...]:
        """Run one query and return every row."""
        return tuple(self.connection.execute(render(sql, SQLITE_DIALECT), tuple(params)).fetchall())

    def signal(self, value: object) -> None:
        """Record what this operation's commit tells in-process listeners."""
        self.signals.append(value)


@dataclass(frozen=True, slots=True)
class _SqliteSchemaInspector:
    """What the SQLite schema transaction currently holds."""

    connection: sqlite3.Connection
    dialect: SchemaDialect = SQLITE_DIALECT

    def tables(self) -> frozenset[str]:
        """Return the names of every table."""
        return frozenset(
            str(row[0]) for row in self.connection.execute("SELECT name FROM sqlite_master WHERE type = 'table'")
        )

    def columns(self, table: str) -> frozenset[str]:
        """Return the column names of one table, empty when it does not exist."""
        return frozenset(
            str(row[0]) for row in self.connection.execute("SELECT name FROM pragma_table_info(?)", (table,))
        )


def _octet_length(value: str | bytes | None) -> int | None:
    """Return a stored value's size in bytes, as SQLite 3.43's ``octet_length`` does."""
    if value is None:
        return None
    return len(value.encode() if isinstance(value, str) else value)


def _configure_connection(connection: sqlite3.Connection) -> None:
    connection.row_factory = sqlite3.Row
    if sqlite3.sqlite_version_info < _OCTET_LENGTH_VERSION:
        # Reads size rows with ``octet_length``, which older libraries lack.
        # This stand-in loads each value to measure it, as ``length`` would.
        connection.create_function("octet_length", 1, _octet_length, deterministic=True)
    connection.execute("PRAGMA foreign_keys = ON")


def _configure(connection: sqlite3.Connection, *, writer: bool) -> None:
    """Open one connection onto the journal, durable as far as its role needs.

    ``busy_timeout`` is set before anything that can meet another process, so
    every statement below it waits rather than failing on the spot.
    """
    connection.execute(f"PRAGMA busy_timeout = {_BUSY_TIMEOUT_MILLISECONDS}")
    _configure_connection(connection)
    enter_wal(connection, timeout_seconds=_BUSY_TIMEOUT_MILLISECONDS / 1000)
    synchronous = "FULL" if writer else "NORMAL"
    connection.execute(f"PRAGMA synchronous = {synchronous}")
    # Negative sizes are in KiB. Readers get a smaller budget because each worker can open one.
    cache_size = -65_536 if writer else -16_384
    connection.execute(f"PRAGMA cache_size = {cache_size}")


@dataclass
class SqliteBackend:
    """A single-writer SQLite store."""

    database_path: Path
    _writer: sqlite3.Connection = field(init=False, repr=False)
    _readers: threading.local = field(init=False, repr=False)
    _writes: WriteQueue = field(init=False, repr=False)
    _close_task: asyncio.Task[None] | None = field(default=None, init=False, repr=False)
    _open_readers: list[sqlite3.Connection] = field(default_factory=list, init=False, repr=False)
    # The claim of one runtime on this database file, held by an open descriptor.
    _hold: TextIO | None = field(default=None, init=False, repr=False)
    _reader_lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False)
    _offload: ThreadOffload = field(default_factory=ThreadOffload, init=False, repr=False)
    _recovery_offload: ThreadOffload = field(
        default_factory=lambda: ThreadOffload.serial(
            thread_name_prefix="mindroom-event-journal-recovery",
        ),
        init=False,
        repr=False,
    )

    @classmethod
    def open(cls, database_path: Path, *, publish: PublishSignals) -> SqliteBackend:
        """Create the schema and connect; ``publish`` receives what each committed write signalled.

        Synchronous, because a bot builds its collaborators before it has an
        event loop. The writer task is created on the first write instead, so
        the store can be constructed anywhere and still own a single writer.
        """
        backend = cls(database_path=database_path)
        backend.database_path.parent.mkdir(parents=True, exist_ok=True)
        backend._readers = threading.local()
        backend._writer = backend._connect_writer()
        backend._writes = WriteQueue(
            apply=backend._apply,
            offload=ThreadOffload.serial(thread_name_prefix="mindroom-event-journal-writer"),
            task_name=f"event_journal_sqlite_writer_{database_path.name}",
            publish=publish,
        )
        return backend

    def _connect_writer(self) -> sqlite3.Connection:
        upgrading = self._writer_connection()
        try:
            upgrading.execute("BEGIN IMMEDIATE")
            upgrade_schema(_SqliteTransaction(upgrading), _SqliteSchemaInspector(upgrading))
            upgrading.execute("COMMIT")
        finally:
            upgrading.close()
        # An upgrade can leave planner state on its connection, such as the row counts a conversion's statistics
        # recorded, so the runtime writes through a connection that loads the committed schema afresh.
        return self._writer_connection()

    def _writer_connection(self) -> sqlite3.Connection:
        # The writer connection opens before the worker starts, so the write
        # queue uses it serially from a different thread.
        connection = sqlite3.connect(
            self.database_path,
            isolation_level=None,
            check_same_thread=False,
        )
        # Application effects must reach disk before the ingestion pump
        # acknowledges their Nio batch. Under synchronous=NORMAL, a host reset
        # could lose committed WAL frames after Nio has released that batch.
        # FULL makes the application commit durable before acknowledgement.
        # Readers commit nothing, so this is the writer's cost alone.
        _configure(connection, writer=True)
        return connection

    def _reader(self) -> sqlite3.Connection:
        connection = getattr(self._readers, "connection", None)
        if connection is None:
            # Used only by its owning pool thread while open. `close()` drains
            # every offloaded read before closing these, so no statement is
            # ever executing on one when the closing thread reaches it.
            connection = sqlite3.connect(
                self.database_path,
                isolation_level=None,
                check_same_thread=False,
            )
            _configure(connection, writer=False)
            self._readers.connection = connection
            with self._reader_lock:
                self._open_readers.append(connection)
        return connection

    def _apply(self, operations: list[Operation[Any]]) -> list[WriteOutcome]:
        """Commit queued writes in one transaction, each in a savepoint so one that fails rolls back alone."""
        self._writer.execute("BEGIN IMMEDIATE")
        try:
            outcomes = [self._apply_one(operation) for operation in operations]
            self._writer.execute("COMMIT")
        except BaseException:
            # SQLite rolls the whole transaction back itself on some errors.
            if self._writer.in_transaction:
                self._writer.execute("ROLLBACK")
            raise
        return outcomes

    def _apply_one(self, operation: Operation[Any]) -> WriteOutcome:
        self._writer.execute("SAVEPOINT journal_write")
        transaction = _SqliteTransaction(self._writer)
        try:
            result = operation(transaction)
        except Exception as error:
            if not self._writer.in_transaction:
                # The error took the whole transaction, and the batch with it.
                raise
            self._writer.execute("ROLLBACK TO journal_write")
            self._writer.execute("RELEASE journal_write")
            return WriteOutcome(error=error)
        self._writer.execute("RELEASE journal_write")
        return WriteOutcome(result=result, signals=tuple(transaction.signals))

    async def write[T](self, operation: Operation[T]) -> T:
        """Queue one operation for the writer task and await its commit."""
        return await self._writes.write(operation)

    async def read[T](self, operation: Operation[T]) -> T:
        """Run one read on a WAL reader, concurrently with the writer."""
        if self._writes.closed:
            raise RuntimeError(CLOSED_MESSAGE)

        def apply() -> T:
            return self._apply_read(operation)

        return await self._offload.run(apply)

    async def recovery_read[T](self, operation: Operation[T]) -> T:
        """Run a committed-state handoff proof on its reserved WAL reader."""
        if self._writes.closed:
            raise RuntimeError(CLOSED_MESSAGE)

        def apply() -> T:
            return self._apply_read(operation)

        return await self._recovery_offload.run(apply)

    def _apply_read[T](self, operation: Operation[T]) -> T:
        """Run one read in a transaction, so all its statements see the snapshot its first one took."""
        connection = self._reader()
        connection.execute("BEGIN")
        try:
            return operation(_SqliteTransaction(connection))
        finally:
            connection.execute("ROLLBACK")

    async def close(self) -> None:
        """Close admission once and await the one owned connection teardown.

        Stopping the writer task waits for the write in flight, so closing the
        connection cannot land underneath a live ``BEGIN IMMEDIATE`` -- which
        SQLite answers with a segmentation fault rather than an exception.

        Reads are not the writer task's to finish, so they are drained
        separately before the connections they run on are closed.
        """
        close_task = self._close_task
        if close_task is None:
            self._writes.close()
            close_task = asyncio.create_task(
                self._finish_close(),
                name="event_journal_sqlite_close",
            )
            self._close_task = close_task
        await settled(close_task)

    async def hold_exclusively(self, identity: str) -> bool:
        """Claim this database file for one runtime; the operating system withdraws it if the process dies."""
        del identity
        if self._hold is None:
            self._hold = try_exclusive_file_lock(
                self.database_path.with_name(f"{self.database_path.name}.runtime.lock"),
            )
        return self._hold is not None

    async def still_usable(self) -> bool:
        """Return whether this runtime holds the database; an open descriptor holds it until close.

        A local file's connections cannot be lost, so holding the database is all that keeps the journal usable.
        """
        return self._hold is not None

    async def _finish_close(self) -> None:
        """Finish the teardown every close waiter shares; the hold goes last, once nothing can write."""
        await self._writes.stop()
        try:
            await asyncio.gather(
                self._offload.drain(),
                self._recovery_offload.drain(),
            )
            await self._writes.offload.run(self._writer.close)
            with self._reader_lock:
                readers = tuple(self._open_readers)
                self._open_readers.clear()
            for reader in readers:
                await self._offload.run(reader.close)
        finally:
            self._writes.offload.shutdown()
            self._offload.shutdown()
            self._recovery_offload.shutdown()
            hold, self._hold = self._hold, None
            if hold is not None:
                release_file_lock(hold)


@dataclass(slots=True)
class MemorySqliteBackend:
    """A single-loop, session-private journal with one serial worker for all transactions."""

    _connection: sqlite3.Connection
    _offload: ThreadOffload = field(
        default_factory=lambda: ThreadOffload.serial(thread_name_prefix="mindroom-tool-jobs-memory"),
        init=False,
    )
    _closed: bool = field(default=False, init=False)
    _close_task: asyncio.Task[None] | None = field(default=None, init=False)

    @classmethod
    def open(cls) -> MemorySqliteBackend:
        """Create the schema on a new private connection before allocating the worker."""
        connection = sqlite3.connect(":memory:", isolation_level=None, check_same_thread=False)
        try:
            _configure_connection(connection)
            connection.execute("PRAGMA temp_store = MEMORY")
            connection.execute("BEGIN IMMEDIATE")
            for statement in schema_statements(SQLITE_DIALECT):
                connection.execute(statement)
            connection.execute("COMMIT")
            return cls(connection)
        except BaseException:
            try:
                if connection.in_transaction:
                    connection.execute("ROLLBACK")
            finally:
                connection.close()
            raise

    async def write[T](self, operation: Operation[T]) -> T:
        """Run one write on the serial worker and await its commit."""
        if self._closed:
            raise RuntimeError(CLOSED_MESSAGE)
        return await settled(self._offload.submit(partial(self._apply, operation, write=True)))

    async def read[T](self, operation: Operation[T]) -> T:
        """Run one read on the same serial worker, without committing changes."""
        if self._closed:
            raise RuntimeError(CLOSED_MESSAGE)
        return await settled(self._offload.submit(partial(self._apply, operation, write=False)))

    def _apply[T](self, operation: Operation[T], *, write: bool) -> T:
        connection = self._connection
        connection.execute("BEGIN IMMEDIATE" if write else "BEGIN")
        try:
            result = operation(_SqliteTransaction(connection))
            if write:
                connection.execute("COMMIT")
            return result
        finally:
            if connection.in_transaction:
                connection.execute("ROLLBACK")

    async def close(self) -> None:
        """Stop accepting transactions and wait for the one shared teardown."""
        if self._close_task is None:
            self._closed = True
            self._close_task = asyncio.create_task(self._finish_close(), name="event_journal_memory_close")
        await settled(self._close_task)

    async def _finish_close(self) -> None:
        try:
            await self._offload.drain()
            await self._offload.run(self._connection.close)
        finally:
            self._offload.shutdown()
