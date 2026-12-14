"""Shared infrastructure for optional PostgreSQL stores."""

from __future__ import annotations

import atexit
import hashlib
import math
import random
import re
import select
import threading
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, LiteralString, cast
from urllib.parse import unquote, urlsplit
from uuid import uuid4

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable
    from uuid import UUID

    from psycopg import Connection
    from psycopg_pool import ConnectionPool

__all__ = [
    "PostgresPoolRegistry",
    "PostgresPoolSettings",
    "PostgresSchemaUpgradeRequiredError",
    "acquire_postgres_pool",
    "advisory_lock_key",
    "close_all_postgres_pools",
    "default_keepalive_kwargs",
    "describe_postgres_connection",
    "ensure_postgres_schema",
    "qualify_identifier",
    "release_postgres_pool",
    "run_with_retry",
    "validate_postgres_schema_name",
]


# Detect dead TCP peers and keep idle connections alive through middleboxes.
_CLIENT_KEEPALIVES: dict[str, Any] = {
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
_IDLE_CHECK_SECONDS = float(_CLIENT_KEEPALIVES["keepalives_idle"])


def default_keepalive_kwargs(dsn: str) -> dict[str, Any]:
    """Supply TCP defaults without overriding the operator's connection string."""
    from psycopg.conninfo import conninfo_to_dict  # noqa: PLC0415 - optional postgres extra

    parsed = conninfo_to_dict(dsn)
    keepalives = parsed.get("keepalives") != "0"
    return {k: v for k, v in _CLIENT_KEEPALIVES.items() if k not in parsed and (keepalives or k == "tcp_user_timeout")}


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


class PostgresSchemaUpgradeRequiredError(ValueError):
    """A read-only probe found the expected store at an upgradeable version."""

    def __init__(self, schema: str, version: int, label: str) -> None:
        self.schema = schema
        super().__init__(f"PostgreSQL {label} schema {version} needs a writable upgrade.")


def ensure_postgres_schema(  # noqa: C901, PLR0912 - Keep bootstrap and ordered metadata checks in one transaction.
    raw: Connection[Any],
    *,
    schema: str | None,
    schema_table: str,
    current_version: int,
    ddl: Callable[[str], Iterable[str]],
    expected: UUID | None,
    initialize: bool,
    label: str,
    error_type: type[ValueError],
    upgrade: Callable[[str, int], Iterable[str] | None] | None = None,
    upgrade_pinned: bool = False,
) -> tuple[str, str] | None:
    """Check one store's metadata, optionally bootstrapping in a READ COMMITTED write transaction."""
    from psycopg.rows import tuple_row  # noqa: PLC0415 - optional postgres extra

    write = initialize and (expected is None or upgrade_pinned)
    with raw.cursor(row_factory=tuple_row) as cursor:
        if schema is None:
            (schema,) = cursor.execute("SELECT current_schema()").fetchone() or (None,)
            if schema is None:
                msg = f"PostgreSQL {label} needs a current schema or an explicit postgres_schema."
                raise error_type(msg)
        table = qualify_identifier(schema, schema_table)
        namespace = qualify_identifier(None, schema)
        if write:
            # Both stores may be the first to create this namespace.
            cursor.execute("SELECT pg_advisory_xact_lock(%s)", (advisory_lock_key("pg_schema", schema),))
        catalog = cursor.execute("SELECT to_regnamespace(%s), to_regclass(%s)", (namespace, table)).fetchone()
        assert catalog is not None
        metadata = (
            cursor.execute(
                cast("LiteralString", f"SELECT version, generation FROM {table} WHERE singleton = 1"),  # noqa: S608
            ).fetchone()
            if catalog[1] is not None
            else None
        )
        if metadata is not None and metadata[0] > current_version:
            msg = f"PostgreSQL {label} is from a newer MindRoom (schema {metadata[0]})."
            raise error_type(msg)
        if expected is not None and (metadata is None or metadata[1] != str(expected)):
            msg = f"PostgreSQL {label} generation is missing or does not match expected_generation."
            raise error_type(msg)
        if metadata is not None:
            version, generation = metadata
            if version != current_version:
                statements = upgrade(schema, version) if initialize and upgrade is not None else None
                if statements is None:
                    msg = f"Unsupported PostgreSQL {label} schema {version}."
                    raise error_type(msg)
                if not write:
                    raise PostgresSchemaUpgradeRequiredError(schema, version, label)
                for statement in statements:
                    cursor.execute(cast("LiteralString", statement))
                cursor.execute(
                    cast("LiteralString", f"UPDATE {table} SET version = %s WHERE singleton = 1"),  # noqa: S608
                    (current_version,),
                )
            return schema, generation
        if not write:
            return None
        if catalog[0] is None:
            cursor.execute(cast("LiteralString", f"CREATE SCHEMA IF NOT EXISTS {namespace}"))
        for statement in ddl(schema):
            cursor.execute(cast("LiteralString", statement))
        generation = str(uuid4())
        cursor.execute(
            cast("LiteralString", f"INSERT INTO {table} (singleton, version, generation) VALUES (1, %s, %s)"),  # noqa: S608
            (current_version, generation),
        )
        return schema, generation


@dataclass(frozen=True, slots=True)
class PostgresPoolSettings:
    """Effective, hashable settings for a shared PostgreSQL connection pool.

    With a transaction-mode pooler, set `statement_timeout_ms=0` and configure the timeout in PostgreSQL instead.
    """

    min_size: int = 0
    max_size: int = 8
    connect_timeout_seconds: float = 10.0
    acquire_timeout_seconds: float = 15.0
    max_idle_seconds: float = 300.0
    max_lifetime_seconds: float = 3600.0
    statement_timeout_ms: int = 30_000
    prepared_statements: bool = True


def _socket_readable(fd: int) -> bool:
    from psycopg import OperationalError  # noqa: PLC0415 - optional postgres extra

    if hasattr(select, "poll"):
        errors = select.POLLERR | select.POLLHUP | select.POLLNVAL | getattr(select, "POLLRDHUP", 0)
        poller = select.poll()
        poller.register(fd, select.POLLIN | errors)
        events = poller.poll(0)
        flags = events[0][1] if events else 0
        unusable, readable = flags & errors, flags & select.POLLIN
    else:
        readable, _, unusable = select.select([fd], [], [fd], 0)
    if unusable:
        msg = "PostgreSQL connection socket is no longer usable"
        raise OperationalError(msg)
    return bool(readable)


def _open_pool(dsn: str, settings: PostgresPoolSettings) -> ConnectionPool:
    try:
        from psycopg import Connection, Error, OperationalError  # noqa: PLC0415 - optional postgres extra
        from psycopg.pq import ConnStatus, TransactionStatus  # noqa: PLC0415
        from psycopg_pool import ConnectionPool  # noqa: PLC0415
    except ImportError:
        raise RuntimeError(_MISSING_POSTGRES_EXTRA) from None

    try:
        keepalives = default_keepalive_kwargs(dsn)
    except (Error, UnicodeError):
        # Pool workers log connection failures, and libpq parse errors can quote parts of the DSN.
        msg = "Invalid PostgreSQL connection string"
        raise ValueError(msg) from None

    class _PooledConnection(Connection):
        _last_checked_at: float = 0.0

    def configure(conn: _PooledConnection) -> None:
        if not settings.prepared_statements:
            conn.prepare_threshold = None
        if settings.statement_timeout_ms > 0:
            conn.execute("SELECT set_config('statement_timeout', %s, false)", (str(settings.statement_timeout_ms),))
            conn.commit()
        conn._last_checked_at = time.monotonic()

    def _check_connection(conn: _PooledConnection) -> None:
        if (
            conn.pgconn.status != ConnStatus.OK
            or conn.info.transaction_status != TransactionStatus.IDLE
            or (fd := conn.pgconn.socket) < 0
        ):
            conn.close()
            msg = "PostgreSQL pooled connection is not idle and usable"
            raise OperationalError(msg)
        try:
            now = time.monotonic()
            # Readability can be FATAL even when consume_input() would report OK.
            if _socket_readable(fd) or now - conn._last_checked_at >= _IDLE_CHECK_SECONDS:
                ConnectionPool.check_connection(conn)
            conn._last_checked_at = now
        except BaseException:
            conn.close()
            raise

    pool = ConnectionPool(
        conninfo=dsn,
        connection_class=_PooledConnection,
        kwargs={**keepalives, "connect_timeout": math.ceil(settings.connect_timeout_seconds)},
        min_size=settings.min_size,
        max_size=settings.max_size,
        timeout=settings.acquire_timeout_seconds,
        max_idle=settings.max_idle_seconds,
        max_lifetime=settings.max_lifetime_seconds,
        configure=configure,
        check=_check_connection,
        open=True,
    )
    # Only this factory uses the subclass; borrowers use the ordinary Connection API.
    return cast("ConnectionPool", pool)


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
        """Acquire one ownership reference, creating the pool on first use."""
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
    """Acquire a pool from the process-wide registry."""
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
