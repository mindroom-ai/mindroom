"""Shared SQLite journal-mode and explicit transaction helpers."""

from __future__ import annotations

import sqlite3
import time
from contextlib import contextmanager
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterator

_WAL_RETRY_SECONDS = 0.05


def enter_wal(
    connection: sqlite3.Connection,
    *,
    timeout_seconds: float = 10.0,
    retry_seconds: float = _WAL_RETRY_SECONDS,
) -> None:
    """Switch *connection* to WAL journal mode, retrying only ``SQLITE_BUSY`` up to *timeout_seconds*.

    Entering WAL is a journal-mode change that SQLite refuses immediately with ``SQLITE_BUSY`` while
    another opener holds the database rather than invoking ``busy_timeout``.
    """
    deadline = time.monotonic() + timeout_seconds
    while True:
        try:
            connection.execute("PRAGMA journal_mode = WAL")
        except sqlite3.OperationalError as error:
            if error.sqlite_errorcode != sqlite3.SQLITE_BUSY or time.monotonic() >= deadline:
                raise
            time.sleep(retry_seconds)
        else:
            return


def ensure_delete_journal(
    connection: sqlite3.Connection,
    *,
    timeout_seconds: float = 10.0,
    retry_seconds: float = _WAL_RETRY_SECONDS,
) -> None:
    """Switch to DELETE journal mode, without taking a write lock if already in DELETE mode."""
    row = connection.execute("PRAGMA journal_mode").fetchone()
    mode = row[0] if row is not None else None
    if str(mode).lower() == "delete":
        return

    deadline = time.monotonic() + timeout_seconds
    while True:
        try:
            row = connection.execute("PRAGMA journal_mode = DELETE").fetchone()
        except sqlite3.OperationalError as error:
            if error.sqlite_errorcode != sqlite3.SQLITE_BUSY:
                raise
        else:
            # SQLite can return the unchanged journal mode instead of raising.
            mode = row[0] if row is not None else mode
            if str(mode).lower() == "delete":
                return
        if (remaining := deadline - time.monotonic()) <= 0:
            break
        time.sleep(min(retry_seconds, remaining))
        if time.monotonic() >= deadline:
            break

    msg = f"Failed to switch SQLite database from {mode!r} to 'delete' journal mode within {timeout_seconds:.1f}s"
    raise sqlite3.OperationalError(msg)


@contextmanager
def begun(connection: sqlite3.Connection, *, write: bool) -> Iterator[None]:
    """Run the block as one transaction on *connection*, committing on normal exit.

    A write takes the write lock first (``BEGIN IMMEDIATE``). A block that fails or is interrupted rolls
    back immediately rather than leaving that to close.
    """
    connection.execute("BEGIN IMMEDIATE" if write else "BEGIN")
    try:
        yield
    except BaseException:
        connection.rollback()
        raise
    connection.commit()
