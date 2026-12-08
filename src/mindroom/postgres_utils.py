"""Shared infrastructure for optional PostgreSQL stores.

The pool, retry and SQL helper APIs are staged for the upcoming store backends.
"""

from __future__ import annotations

import atexit
import hashlib
import math
import random
import re
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any
from urllib.parse import unquote, urlsplit

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

    from psycopg import Connection
    from psycopg_pool import ConnectionPool

__all__ = [
    "CLIENT_KEEPALIVES",
    "PostgresPoolRegistry",
    "PostgresPoolSettings",
    "acquire_postgres_pool",
    "advisory_lock_key",
    "close_all_postgres_pools",
    "describe_postgres_connection",
    "qualify_identifier",
    "release_postgres_pool",
    "run_with_retry",
    "validate_postgres_schema_name",
]


# Detect dead TCP peers and keep idle connections alive through middleboxes.
CLIENT_KEEPALIVES: dict[str, Any] = {
    "keepalives": 1,
    "keepalives_idle": 30,
    "keepalives_interval": 10,
    "keepalives_count": 3,
    "tcp_user_timeout": 60_000,
}

_IDENTIFIER = re.compile(r"[a-z_][a-z0-9_]{0,62}")
_DESCRIBED_CONNECTION_FIELDS = ("host", "port", "dbname")
# Do not echo nested DSNs or log delimiters even if they occupy an allowlisted field.
_SAFE_DESCRIPTION_VALUE = re.compile(r"[\w./,:\[\]%-]+")
_UNPARSEABLE_CONNECTION = "postgres (a connection URL that could not be parsed)"
_MISSING_POSTGRES_EXTRA = "PostgreSQL support requires installing mindroom[postgres]"
_RETRYABLE_SQLSTATES = frozenset({"40P01", "40001"})
_MAX_RETRY_DELAY_SECONDS = 1.0


def _url_connection_fields(dsn: str) -> dict[str, str | None]:
    """Describe an ordinary PostgreSQL URL without inspecting its userinfo or query."""
    parsed = urlsplit(dsn)
    if parsed.scheme not in {"postgres", "postgresql"}:
        msg = "not a PostgreSQL URL"
        raise ValueError(msg)
    port = parsed.port
    return {
        "host": parsed.hostname,
        "port": str(port) if port is not None else None,
        "dbname": unquote(parsed.path[1:]),
    }


def describe_postgres_connection(dsn: str) -> str:
    """Describe a DSN using only allowlisted, parsed endpoint fields."""
    try:
        from psycopg import Error  # noqa: PLC0415 - optional postgres extra
        from psycopg.conninfo import conninfo_to_dict  # noqa: PLC0415
    except ImportError:
        try:
            parsed = _url_connection_fields(dsn)
        except ValueError:
            return _UNPARSEABLE_CONNECTION
    else:
        try:
            parsed = conninfo_to_dict(dsn)
        except (Error, UnicodeError):
            return _UNPARSEABLE_CONNECTION
    shown = " ".join(
        f"{field}={value}"
        for field in _DESCRIBED_CONNECTION_FIELDS
        if isinstance(value := parsed.get(field), str) and _SAFE_DESCRIPTION_VALUE.fullmatch(value)
    )
    return f"postgres {shown}" if shown else "postgres (a connection URL naming no host or database)"


def validate_postgres_schema_name(schema: str) -> str:
    """Require a lowercase, non-reserved PostgreSQL schema identifier."""
    if not _IDENTIFIER.fullmatch(schema) or schema.startswith("pg_") or schema == "information_schema":
        msg = "postgres_schema must be a lowercase identifier of at most 63 characters, not pg_* or information_schema"
        raise ValueError(msg)
    return schema


def qualify_identifier(schema: str | None, name: str) -> str:
    """Quote an identifier, explicitly schema-qualified when a schema is configured."""
    if not _IDENTIFIER.fullmatch(name):
        msg = "PostgreSQL identifier must match [a-z_][a-z0-9_]{0,62}"
        raise ValueError(msg)
    if schema is None:
        return f'"{name}"'
    return f'"{validate_postgres_schema_name(schema)}"."{name}"'


def advisory_lock_key(namespace: str, *parts: str) -> int:
    """Hash a namespace and unambiguously framed parts into a PostgreSQL bigint lock key."""
    digest = hashlib.blake2b(digest_size=8)
    for part in (namespace, *parts):
        encoded = part.encode("utf-8")
        digest.update(len(encoded).to_bytes(8, "big"))
        digest.update(encoded)
    return int.from_bytes(digest.digest(), "big", signed=True)


@dataclass(frozen=True, slots=True)
class PostgresPoolSettings:
    """Effective, hashable settings for a shared PostgreSQL connection pool."""

    min_size: int = 0
    max_size: int = 8
    connect_timeout_seconds: float = 10.0
    acquire_timeout_seconds: float = 15.0
    max_idle_seconds: float = 300.0
    max_lifetime_seconds: float = 3600.0
    statement_timeout_ms: int = 30_000
    prepared_statements: bool = True


def _open_pool(dsn: str, settings: PostgresPoolSettings) -> ConnectionPool:
    try:
        from psycopg import Error  # noqa: PLC0415 - optional postgres extra
        from psycopg.conninfo import conninfo_to_dict  # noqa: PLC0415
        from psycopg_pool import ConnectionPool  # noqa: PLC0415
    except ImportError:
        raise RuntimeError(_MISSING_POSTGRES_EXTRA) from None

    try:
        conninfo_to_dict(dsn)
    except (Error, UnicodeError):
        # Pool workers log connection failures, and libpq parse errors can quote parts of the DSN.
        msg = "Invalid PostgreSQL connection string"
        raise ValueError(msg) from None

    def configure(conn: Connection) -> None:
        if not settings.prepared_statements:
            conn.prepare_threshold = None

    class TransactionPool(ConnectionPool):
        @contextmanager
        def connection(self, timeout: float | None = None) -> Iterator[Connection]:
            """Lend a connection for exactly one transaction."""
            with super().connection(timeout=timeout) as conn, conn.transaction():
                # A transaction pooler can assign a different backend on every BEGIN.
                if settings.statement_timeout_ms > 0:
                    conn.execute(
                        "SELECT set_config('statement_timeout', %s, true)",
                        (str(settings.statement_timeout_ms),),
                    )
                yield conn

    return TransactionPool(
        conninfo=dsn,
        kwargs={**CLIENT_KEEPALIVES, "connect_timeout": math.ceil(settings.connect_timeout_seconds)},
        min_size=settings.min_size,
        max_size=settings.max_size,
        timeout=settings.acquire_timeout_seconds,
        max_idle=settings.max_idle_seconds,
        max_lifetime=settings.max_lifetime_seconds,
        configure=configure,
        check=ConnectionPool.check_connection,
        open=True,
    )


@dataclass(slots=True)
class _PoolEntry:
    pool: ConnectionPool
    references: int = 1


class PostgresPoolRegistry:
    """Share a pool among stores with the same DSN and settings in this process."""

    def __init__(self) -> None:
        self._pools: dict[tuple[str, PostgresPoolSettings], _PoolEntry] = {}
        self._lock = threading.Lock()

    def acquire(self, dsn: str, settings: PostgresPoolSettings) -> ConnectionPool:
        """Acquire a pool reference; use each `pool.connection()` for one timed transaction."""
        key = (dsn, settings)
        with self._lock:
            if (entry := self._pools.get(key)) is None:
                entry = self._pools[key] = _PoolEntry(_open_pool(dsn, settings))
            else:
                entry.references += 1
            return entry.pool

    def release(self, pool: ConnectionPool) -> None:
        """Release one ownership reference; close the pool when the last owner leaves."""
        with self._lock:
            for key, entry in self._pools.items():
                if entry.pool is pool:
                    entry.references -= 1
                    if entry.references > 0:
                        return
                    del self._pools[key]
                    break
            else:
                # A delayed release after registry shutdown must not touch a new pool for the same DSN.
                return
        pool.close()

    def close(self) -> None:
        """Close all pools regardless of outstanding ownership references."""
        with self._lock:
            pools, self._pools = self._pools, {}
        for entry in pools.values():
            entry.pool.close()


_DEFAULT_REGISTRY = PostgresPoolRegistry()


def acquire_postgres_pool(dsn: str, settings: PostgresPoolSettings) -> ConnectionPool:
    """Acquire a shared pool; use `pool.connection()` for each timed transaction."""
    return _DEFAULT_REGISTRY.acquire(dsn, settings)


def release_postgres_pool(pool: ConnectionPool) -> None:
    """Release a pool acquired from the process-wide registry."""
    _DEFAULT_REGISTRY.release(pool)


def close_all_postgres_pools() -> None:
    """Close every pool in the process-wide registry."""
    _DEFAULT_REGISTRY.close()


atexit.register(close_all_postgres_pools)


def run_with_retry[T](fn: Callable[[], T], *, max_attempts: int = 5, base_delay: float = 0.01) -> T:
    """Retry a whole, retry-safe transaction on deadlock or serialization failure."""
    if max_attempts < 1 or not math.isfinite(base_delay) or base_delay < 0:
        msg = "max_attempts must be positive and base_delay must be finite and non-negative"
        raise ValueError(msg)
    try:
        from psycopg import Error  # noqa: PLC0415 - optional postgres extra
    except ImportError:
        raise RuntimeError(_MISSING_POSTGRES_EXTRA) from None
    delay = min(base_delay, _MAX_RETRY_DELAY_SECONDS)
    for _ in range(max_attempts - 1):
        try:
            return fn()
        except Error as exc:
            if exc.sqlstate not in _RETRYABLE_SQLSTATES:
                raise
            time.sleep(random.uniform(delay / 2, delay))  # noqa: S311 - backoff jitter, not cryptography
            delay = min(delay * 2, _MAX_RETRY_DELAY_SECONDS)
    return fn()
