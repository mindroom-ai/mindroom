"""Shared PostgreSQL helpers and real pool behavior on Postgres 16."""

from __future__ import annotations

import sys
import traceback
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from typing import TYPE_CHECKING, LiteralString, cast

import pytest

from mindroom import postgres_utils
from mindroom.postgres_utils import (
    PostgresPoolRegistry,
    PostgresPoolSettings,
    acquire_postgres_pool,
    advisory_lock_key,
    close_all_postgres_pools,
    default_keepalive_kwargs,
    describe_postgres_connection,
    qualify_identifier,
    release_postgres_pool,
    run_with_retry,
    validate_postgres_schema_name,
)
from tests.support.postgres import postgres_schema_target

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

    from psycopg import Connection


@contextmanager
def trace_protocol(conn: Connection, path: Path) -> Iterator[None]:
    """Capture libpq traffic across checkouts of one connection."""
    with path.open("wb") as trace:
        conn.pgconn.trace(trace.fileno())
        try:
            yield
        finally:
            conn.pgconn.untrace()


def test_keepalive_defaults_respect_dsn() -> None:
    """An operator can override tuning or disable keepalives altogether."""
    pytest.importorskip("psycopg")
    assert default_keepalive_kwargs("host=db.test keepalives=0") == {"tcp_user_timeout": 60_000}
    defaults = default_keepalive_kwargs("postgresql://db.test/store?keepalives_idle=80&tcp_user_timeout=1234")
    assert defaults == {"keepalives": 1, "keepalives_interval": 10, "keepalives_count": 3}


@pytest.mark.parametrize(
    "dsn",
    [
        "postgresql://fake-userinfo:fake-password@db.test:5433/sessions?sslpassword=fake-token&options=fake-parameter",
        "host=db.test port=5433 dbname=sessions user=fake-userinfo password='fake-password' sslpassword=fake-token",
    ],
)
def test_describe_connection_exposes_only_endpoint_fields(dsn: str) -> None:
    """Installed libpq parses both URL and keyword DSNs but logs only endpoint fields."""
    pytest.importorskip("psycopg")
    assert describe_postgres_connection(dsn) == "postgres host=db.test port=5433 dbname=sessions"


def test_describe_connection_stays_safe_for_unparseable_or_nested_dsns() -> None:
    """Neither the parse error nor a nested connection string belongs in a description."""
    pytest.importorskip("psycopg")
    assert describe_postgres_connection("postgresql://db.test/sessions?token=fake-token") == (
        "postgres (a connection URL that could not be parsed)"
    )
    assert describe_postgres_connection("host=db.test dbname='host=other password=fake-password'") == (
        "postgres host=db.test"
    )


def test_without_postgres_extra_describe_url_safely_and_refuse_pool(monkeypatch: pytest.MonkeyPatch) -> None:
    """Lightweight helpers still work when neither optional PostgreSQL package is installed."""
    monkeypatch.setitem(sys.modules, "psycopg", None)
    monkeypatch.setitem(sys.modules, "psycopg_pool", None)
    dsn = "postgresql://fake-user:fake-password@[::1]:5433/sessions?token=fake-token"
    assert describe_postgres_connection(dsn) == "postgres host=::1 port=5433 dbname=sessions"
    assert describe_postgres_connection("postgresql://fake-user:fake-password@db.test:oops/x") == (
        "postgres (a connection URL that could not be parsed)"
    )
    with pytest.raises(RuntimeError, match=r"mindroom\[postgres\]"):
        PostgresPoolRegistry().acquire(dsn, PostgresPoolSettings())


@pytest.mark.parametrize("schema", ["", "pg_cache", "information_schema", "A", "1schema", 'a"b', "a" * 64])
def test_unsafe_schemas_are_not_qualified(schema: str) -> None:
    """Reject names that PostgreSQL reserves, folds, truncates or parses as more than one identifier."""
    with pytest.raises(ValueError, match="postgres_schema"):
        validate_postgres_schema_name(schema)
    with pytest.raises(ValueError, match="postgres_schema"):
        qualify_identifier(schema, "runs")


def test_qualify_identifier_quotes_both_components() -> None:
    """Quote valid names, including keywords, with no reliance on a session search path."""
    schema = "_" + "a" * 62
    assert validate_postgres_schema_name(schema) == schema
    assert qualify_identifier(schema, "select") == f'"{schema}"."select"'
    assert qualify_identifier(None, "runs") == '"runs"'
    with pytest.raises(ValueError, match="identifier"):
        qualify_identifier("runs", 'items"."other_schema')


def test_advisory_key_preserves_part_boundaries() -> None:
    """Equal sequences produce stable signed bigints; concatenation is not the key format."""
    inputs = [("n", "a", "bc"), ("n", "ab", "c"), ("na", "b", "c"), ("n", "abc"), ("n", "abc", ""), ("n", "é")]
    keys = [advisory_lock_key(*parts) for parts in inputs]
    assert keys == [advisory_lock_key(*parts) for parts in inputs]
    assert len(set(keys)) == len(keys)
    assert all(-(2**63) <= key < 2**63 for key in keys)


@pytest.mark.parametrize("sqlstate", ["40P01", "40001"])
def test_retry_replays_only_the_whole_failed_callable(sqlstate: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """Allow transient transaction failures to succeed on a fresh attempt, with bounded jitter."""
    psycopg = pytest.importorskip("psycopg")
    error = psycopg.errors.lookup(sqlstate)("retry")
    sleeps: list[float] = []
    monkeypatch.setattr("mindroom.postgres_utils.time.sleep", sleeps.append)
    attempts = 0

    def transaction() -> str:
        nonlocal attempts
        attempts += 1
        if attempts <= 3:
            raise error
        return "committed"

    assert run_with_retry(transaction, base_delay=0.5) == "committed"
    assert attempts == 4
    assert len(sleeps) == 3
    assert 0.25 <= sleeps[0] <= 0.5
    assert all(0.5 <= delay <= 1.0 for delay in sleeps[1:])


@pytest.mark.parametrize(("sqlstate", "attempts_expected"), [("23505", 1), ("40001", 3)])
def test_retry_stops_at_limit_or_first_permanent_error(sqlstate: str, attempts_expected: int) -> None:
    """Do not retry other SQLSTATEs or suppress the final failure."""
    psycopg = pytest.importorskip("psycopg")
    error = psycopg.errors.lookup(sqlstate)("original error")
    attempts = 0

    def transaction() -> None:
        nonlocal attempts
        attempts += 1
        raise error

    with pytest.raises(type(error)) as exc:
        run_with_retry(transaction, max_attempts=3, base_delay=0)
    assert exc.value is error
    assert attempts == attempts_expected


@pytest.fixture
def registry() -> Iterator[PostgresPoolRegistry]:
    """Close every pool even if a test assertion fails."""
    registry = PostgresPoolRegistry()
    yield registry
    registry.close()


def test_pool_rejects_malformed_dsn_without_logging_it(
    registry: PostgresPoolRegistry,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The libpq parse error can quote a malformed query value and must not reach pool logging."""
    pytest.importorskip("psycopg_pool")
    fragment = "example-fragment"
    dsn = f"postgresql://db.test/sessions?password=example&{fragment}"
    with (
        caplog.at_level("WARNING", logger="psycopg.pool"),
        pytest.raises(ValueError, match="Invalid PostgreSQL") as exc,
    ):
        registry.acquire(dsn, PostgresPoolSettings(min_size=1, max_size=1))
    assert not caplog.records
    assert fragment not in "".join(traceback.format_exception(exc.value))


def test_schema_target_supports_explicit_and_dsn_qualification(postgres_journal_url: str) -> None:
    """An explicit schema and the fixture's default-schema DSN access the same test data."""
    psycopg = pytest.importorskip("psycopg")
    target = postgres_schema_target(postgres_journal_url, prefix="store")
    table = qualify_identifier(target.schema, "sample")
    with psycopg.connect(target.database_url) as conn:
        conn.execute(cast("LiteralString", f"CREATE TABLE {table} (value integer)"))
        # Only a validated and quoted identifier is interpolated.
        conn.execute(cast("LiteralString", f"INSERT INTO {table} VALUES (%s)"), (42,))  # noqa: S608
    with psycopg.connect(target.scoped_url) as conn:
        assert conn.execute("SELECT value FROM sample").fetchone() == (42,)


def test_pool_can_disable_prepared_statements(
    postgres_journal_url: str,
    registry: PostgresPoolRegistry,
) -> None:
    """Keep automatic prepared statements off for poolers that do not support them."""
    pool = registry.acquire(
        postgres_journal_url,
        PostgresPoolSettings(min_size=1, max_size=1, prepared_statements=False),
    )
    with pool.connection() as conn:
        assert conn.info.server_version // 10_000 == 16
        assert conn.prepare_threshold is None
        for _ in range(7):
            assert conn.execute("SELECT %s", (1,)).fetchone() == (1,)
        assert conn.execute("SELECT count(*) FROM pg_prepared_statements").fetchone() == (0,)


@pytest.mark.parametrize(("timeout_ms", "effective_timeout"), [(250, "250ms"), (0, "750ms")])
def test_pool_configures_timeout_without_changing_checkout_semantics(
    postgres_journal_url: str,
    registry: PostgresPoolRegistry,
    timeout_ms: int,
    effective_timeout: str,
) -> None:
    """Both checkout paths keep ordinary transaction semantics and honor the configured timeout or default."""
    psycopg = pytest.importorskip("psycopg")
    dsn = psycopg.conninfo.make_conninfo(postgres_journal_url, options="-c statement_timeout=750")
    pool = registry.acquire(dsn, PostgresPoolSettings(max_size=1, statement_timeout_ms=timeout_ms))
    raw = pool.getconn()
    try:
        assert raw.info.transaction_status == psycopg.pq.TransactionStatus.IDLE
        assert raw.execute("SHOW statement_timeout").fetchone() == (effective_timeout,)
        raw.commit()
    finally:
        pool.putconn(raw)

    with pool.connection() as conn:
        assert conn.execute("SHOW statement_timeout").fetchone() == (effective_timeout,)
        conn.commit()
        assert conn.execute("SHOW statement_timeout").fetchone() == (effective_timeout,)
        conn.rollback()
        assert conn.info.transaction_status == psycopg.pq.TransactionStatus.IDLE

    with pytest.raises(psycopg.errors.QueryCanceled), pool.connection() as conn:
        conn.execute("SELECT pg_sleep(2)")


def test_pool_refcounts_concurrent_owners_by_dsn_and_settings(
    postgres_journal_url: str,
    registry: PostgresPoolRegistry,
) -> None:
    """Concurrent acquisitions share one pool; only its final release closes it."""
    settings = PostgresPoolSettings()
    with ThreadPoolExecutor(max_workers=2) as workers:
        one, two = workers.map(lambda _: registry.acquire(postgres_journal_url, settings), range(2))
    assert one is two
    assert registry.acquire(postgres_journal_url, PostgresPoolSettings(max_size=1)) is not one
    target = postgres_schema_target(postgres_journal_url, prefix="pool")
    assert registry.acquire(target.scoped_url, settings) is not one
    registry.release(one)
    with two.connection() as conn:
        assert conn.execute("SELECT 1").fetchone() == (1,)
    registry.release(two)
    assert one.closed
    replacement = registry.acquire(postgres_journal_url, settings)
    assert replacement is not one
    registry.close()
    assert replacement.closed


def test_pool_replaces_terminated_idle_connection(postgres_journal_url: str, registry: PostgresPoolRegistry) -> None:
    """A backend killed while idle is not handed out to the next borrower."""
    psycopg = pytest.importorskip("psycopg")
    pool = registry.acquire(postgres_journal_url, PostgresPoolSettings(max_size=1))
    with pool.connection() as conn:
        pid = conn.info.backend_pid
    with psycopg.connect(postgres_journal_url, autocommit=True) as admin:
        assert admin.execute("SELECT pg_terminate_backend(%s, 5000)", (pid,)).fetchone() == (True,)
    with pool.connection() as conn:
        assert conn.info.backend_pid != pid
        assert conn.execute("SELECT 1").fetchone() == (1,)


def test_pool_checkout_round_trips(
    postgres_journal_url: str,
    registry: PostgresPoolRegistry,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A warm connection needs no packets, but a quiet, long-idle connection gets a ping."""
    pool = registry.acquire(postgres_journal_url, PostgresPoolSettings(max_size=1))
    with pool.connection() as conn:
        pass
    path = tmp_path / "wire"
    with trace_protocol(conn, path), pool.connection() as warm:
        assert warm is conn
    assert path.read_bytes() == b""
    monkeypatch.setattr(postgres_utils, "_IDLE_CHECK_SECONDS", 0.0)
    with trace_protocol(conn, path), pool.connection() as idle:
        assert idle is conn
    assert path.read_bytes().count(b"ReadyForQuery") == 1


def test_default_registry_closes_and_ignores_stale_releases(postgres_journal_url: str) -> None:
    """Process-wide shutdown is idempotent and a stale handle cannot release a replacement pool."""
    psycopg_pool = pytest.importorskip("psycopg_pool")
    settings = PostgresPoolSettings()
    first = acquire_postgres_pool(postgres_journal_url, settings)
    try:
        assert acquire_postgres_pool(postgres_journal_url, settings) is first
        close_all_postgres_pools()
        with pytest.raises(psycopg_pool.PoolClosed), first.connection():
            pytest.fail("closed pool unexpectedly lent a connection")
        new = acquire_postgres_pool(postgres_journal_url, settings)
        release_postgres_pool(first)
        assert not new.closed
        release_postgres_pool(new)
        assert new.closed
    finally:
        close_all_postgres_pools()
