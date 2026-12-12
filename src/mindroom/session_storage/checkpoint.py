"""Classify transient contention and failed reads of session checkpoints."""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterator

__all__ = ["checkpoint_read_errors", "retry_checkpoint_read"]


@contextmanager
def retry_checkpoint_read(error_cls: type[Exception]) -> Iterator[None]:
    """Treat contention as a reason to retry rather than as missing spend."""
    try:
        yield
    except Exception as exc:
        busy = isinstance(exc, BlockingIOError | TimeoutError)
        if isinstance(exc, sqlite3.OperationalError):
            code = vars(exc).get("sqlite_errorcode", 0)
            busy = code & 0xFF in {sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED} or str(exc) == "database is locked"
        if not busy:
            try:
                from psycopg.errors import LockNotAvailable  # noqa: PLC0415 - optional PostgreSQL extra
                from psycopg_pool import PoolTimeout  # noqa: PLC0415 - optional PostgreSQL extra
            except ImportError:
                pass
            else:
                busy = isinstance(exc, LockNotAvailable | PoolTimeout)
        if not busy:
            raise
        msg = "A delegated run's checkpoint is temporarily unavailable."
        raise error_cls(msg) from exc


def checkpoint_read_errors() -> tuple[type[Exception], ...]:
    """Return the storage failures for which retained checkpoint data is a fallback."""
    errors = (OSError, sqlite3.DatabaseError, ValueError, KeyError)
    try:
        from psycopg import Error as PostgresError  # noqa: PLC0415 - optional PostgreSQL extra
    except ImportError:
        return errors
    try:
        from psycopg_pool import PoolTimeout  # noqa: PLC0415 - optional PostgreSQL extra
    except ImportError:
        return (*errors, PostgresError)
    return (*errors, PostgresError, PoolTimeout)
