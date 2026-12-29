"""Tests for native Wave 6 Batch 2 database toolkits (sql, postgres, redshift, neo4j)."""

from __future__ import annotations

import json
import socket
import sqlite3
import sys
from contextlib import closing, contextmanager
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

import neo4j
import psycopg
import psycopg.conninfo
import psycopg.pq
import psycopg.sql
import pytest
import redshift_connector

from mindroom.config.main import Config, ConfigRuntimeValidationError
from mindroom.config.runtime import validate_config_with_runtime
from mindroom.constants import resolve_runtime_paths
from mindroom.tool_approval_grants import grant_operation
from mindroom.tool_system.registry import builtin_tool_registry
from mindroom.tool_system.toolkit_connections import run_connection
from mindroom.tool_system.toolkits import adapt_toolkit

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

_DUMMY_SECRET = "test-cred-value"  # noqa: S105 - synthetic test fixture


class _FakeCursor:
    def __init__(self, connection: _FakeConnection, responses: list[tuple[list[tuple[str]] | None, list[Any]]]) -> None:
        self.connection = connection
        self._responses = list(responses)
        self.executed: list[tuple[object, object, bool]] = []
        self.description: list[tuple[str]] | None = None
        self.statusmessage = "OK"
        self._rows: list[Any] = []

    def __enter__(self) -> _FakeCursor:
        return self

    def __exit__(self, *_args: object) -> None:
        return None

    def execute(self, query: object, params: object = None, *, prepare: bool | None = None) -> None:
        if prepare is False:
            assert self.connection.in_pipeline
        self.executed.append((query, params, self.connection.in_pipeline))
        if self._responses:
            self.description, self._rows = self._responses.pop(0)
        else:
            self.description, self._rows = None, []

    def fetchall(self) -> list[Any]:
        return list(self._rows)

    def fetchone(self) -> Any:  # noqa: ANN401
        return self._rows[0] if self._rows else None

    def __iter__(self) -> Any:  # noqa: ANN401
        return iter(self._rows)


class _FakeConnection:
    def __init__(self, responses: list[tuple[list[tuple[str]] | None, list[Any]]]) -> None:
        self.cursor_obj = _FakeCursor(self, responses)
        self.info = SimpleNamespace(transaction_status=psycopg.pq.TransactionStatus.IDLE)
        self.in_pipeline = False
        self.closed = False
        self.read_only = False
        self.committed = False
        self.rolled_back = False

    def cursor(self) -> _FakeCursor:
        return self.cursor_obj

    @contextmanager
    def pipeline(self) -> Iterator[None]:
        self.in_pipeline = True
        try:
            yield
        finally:
            self.in_pipeline = False

    @contextmanager
    def transaction(self, *, force_rollback: bool) -> Iterator[None]:
        assert force_rollback
        assert self.read_only
        assert self.info.transaction_status == psycopg.pq.TransactionStatus.IDLE
        try:
            yield
        finally:
            self.rollback()

    def commit(self) -> None:
        self.committed = True

    def rollback(self) -> None:
        self.rolled_back = True

    def close(self) -> None:
        self.closed = True


class _FakeNeo4jResult:
    def __init__(self, rows: list[dict[str, object]]) -> None:
        self._rows = rows

    def __iter__(self) -> Any:  # noqa: ANN401
        return iter(self._rows)

    def data(self) -> list[dict[str, object]]:
        return list(self._rows)


class _FakeNeo4jSession:
    def __enter__(self) -> _FakeNeo4jSession:
        return self

    def __exit__(self, *_args: object) -> None:
        return None

    def run(self, query: object) -> _FakeNeo4jResult:
        text = query.text if isinstance(query, neo4j.Query) else str(query)
        if "db.labels" in text:
            return _FakeNeo4jResult([{"label": "Person"}])
        if "db.relationshipTypes" in text:
            return _FakeNeo4jResult([{"relationshipType": "KNOWS"}])
        return _FakeNeo4jResult([{"n": 1}])


class _FakeNeo4jDriver:
    def __init__(self) -> None:
        self.closed = False

    def __enter__(self) -> _FakeNeo4jDriver:
        return self

    def __exit__(self, *_args: object) -> None:
        self.closed = True

    def session(self, *, database: str) -> _FakeNeo4jSession:
        assert database == "analytics"
        return _FakeNeo4jSession()


def test_sql_end_to_end_and_explicit_none_toggles(tmp_path: Path) -> None:
    """SQLTools inspects tables, queries with limit semantics, commits DML, and respects None toggles."""
    db_file = tmp_path / "shop.sqlite"
    with closing(sqlite3.connect(db_file)) as conn:
        conn.execute("CREATE TABLE orders (id INTEGER PRIMARY KEY, item TEXT)")
        conn.execute("INSERT INTO orders VALUES (1, 'a'), (2, 'b'), (3, 'c')")
        conn.commit()

    sql_cls = cast("Any", builtin_tool_registry().factory("sql")())
    tool = sql_cls(db_url=f"sqlite:///{db_file}")
    try:
        assert json.loads(tool.sql_inspect("list_tables")) == ["orders"]
        cols = json.loads(tool.sql_inspect("describe_table", table_name="orders"))
        assert [c["name"] for c in cols] == ["id", "item"]
        assert len(json.loads(tool.sql_run_query("SELECT * FROM orders ORDER BY id", limit=2))) == 2
        assert len(json.loads(tool.sql_run_query("SELECT * FROM orders ORDER BY id", limit=None))) == 3
        assert json.loads(tool.sql_run_query("SELECT * FROM orders", limit=0)) == []
        assert json.loads(tool.sql_run_query("INSERT INTO orders VALUES (4, 'd')")) == []
        assert len(json.loads(tool.sql_run_query("SELECT * FROM orders", limit=None))) == 4
    finally:
        tool.db_engine.dispose()

    limited = sql_cls(
        db_url=f"sqlite:///{db_file}",
        enable_list_tables=True,
        enable_describe_table=None,
        enable_run_sql_query=None,
    )
    try:
        assert set(limited.functions) == {"sql_inspect"}
        adapted = adapt_toolkit(limited)
        assert adapted.functions[0].parameters["properties"]["action"]["enum"] == ["list_tables"]
        assert "disabled" in limited.sql_inspect("describe_table", table_name="orders")
    finally:
        limited.db_engine.dispose()

    with pytest.raises(ValueError, match="Could not build the database connection"):
        sql_cls()


def test_postgres_scoped_credentials_read_only_and_export(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """PostgresTools fails closed on missing creds, disables libpq ambient files, enforces read_only, and exports CSV."""
    pg_cls = cast("Any", builtin_tool_registry().factory("postgres")())
    monkeypatch.setenv("PGHOST", "ambient-host")
    monkeypatch.setenv("PGPASSWORD", "ambient-secret")

    connect_calls: list[dict[str, object]] = []
    fake_conn = _FakeConnection(
        [
            (None, []),  # SET search_path
            (None, []),  # SET default_transaction_read_only
            ([("table_name",)], [{"table_name": "events"}]),
        ],
    )

    def fake_connect(**kwargs: object) -> _FakeConnection:
        connect_calls.append(dict(kwargs))
        return fake_conn

    monkeypatch.setattr(psycopg, "connect", fake_connect)
    unconfigured = pg_cls(host="db.internal", db_name="app", user="u")
    assert "requires configured credentials: password" in unconfigured.postgres_run_query("SELECT 1")
    assert connect_calls == []

    tool = pg_cls(
        host="db.internal",
        port=5433,
        db_name="app",
        user="u",
        password=_DUMMY_SECRET,
        table_schema="analytics",
    )
    assert tool.postgres_inspect("show_tables") == "table_name\nevents"
    assert connect_calls[0]["passfile"] == ""
    assert connect_calls[0]["port"] == 5433
    assert "service" not in connect_calls[0]
    conninfo_kwargs = {k: v for k, v in connect_calls[0].items() if k != "row_factory"}
    conninfo_str = psycopg.conninfo.make_conninfo("", **conninfo_kwargs)
    psycopg.pq.Conninfo.parse(conninfo_str.encode())
    assert fake_conn.read_only is True
    assert run_connection(tool) is not None
    # Connection stays open and reused across calls within a run until close().
    assert fake_conn.closed is False
    tool.close()
    assert fake_conn.closed is True

    # Ambient PGSERVICE and PGHOSTADDR both fail closed before reaching libpq.
    monkeypatch.setenv("PGSERVICE", "host_prod")
    connect_calls.clear()
    assert "PGSERVICE" in tool.postgres_run_query("SELECT 1")
    assert connect_calls == []
    monkeypatch.delenv("PGSERVICE")

    monkeypatch.setenv("PGHOSTADDR", "10.0.0.5")
    assert "PGHOSTADDR" in tool.postgres_run_query("SELECT 1")
    assert connect_calls == []
    monkeypatch.delenv("PGHOSTADDR")

    export_conn = _FakeConnection(
        [
            ([("id",), ("name",)], [{"id": 1, "name": "alice"}]),
            ([("id",), ("name",)], [{"id": 1, "name": "alice"}]),
        ],
    )
    export_tool = pg_cls(connection=export_conn, table_schema="public")
    out_csv = tmp_path / "users.csv"
    assert "Successfully exported" in export_tool.postgres_export_table_to_path("users", str(out_csv))
    assert out_csv.read_text(encoding="utf-8").splitlines() == ["id,name", "1,alice"]
    assert export_conn.rolled_back is True
    export_conn.rolled_back = False
    assert "Error exporting table:" in export_tool.postgres_export_table_to_path(
        "users",
        str(tmp_path / "missing_dir" / "users.csv"),
    )
    assert export_conn.rolled_back is True
    export_tool.close()
    assert export_conn.closed is False


@pytest.mark.parametrize(
    ("query", "rows", "expected"),
    [
        ("/* outer /* nested */ comment */ SELECT ';' AS result;", [(";",)], "result\n;"),
        (
            "(/* outer /* nested */ comment */ ( -- inner\n SELECT 1 AS result)) UNION ALL (SELECT 2);",
            [(1,), (2,)],
            "result\n1\n2",
        ),
    ],
)
def test_postgres_caller_queries_use_the_extended_protocol(
    query: str,
    rows: list[tuple[str | int]],
    expected: str,
) -> None:
    """Both caller-SQL paths preserve literals and parentheses and request the extended protocol."""
    pg_cls = cast("Any", builtin_tool_registry().factory("postgres")())
    conn = _FakeConnection([([("result",)], rows), ([("QUERY PLAN",)], [("Result",)])])
    tool = pg_cls(connection=conn)

    assert tool.postgres_run_query(query) == expected
    assert tool.postgres_inspect("inspect_query", query=query) == "QUERY PLAN\nResult"
    assert conn.cursor_obj.executed == [(query, None, True), (f"EXPLAIN {query.rstrip(';')}", None, True)]
    assert not conn.read_only  # The supplied connection's original setting is restored.


@pytest.mark.parametrize("status", [psycopg.pq.TransactionStatus.INTRANS, psycopg.pq.TransactionStatus.INERROR])
def test_postgres_leaves_a_supplied_connections_open_transaction_alone(status: psycopg.pq.TransactionStatus) -> None:
    """An open transaction belongs to the caller, even if it is already in an error state."""
    pg_cls = cast("Any", builtin_tool_registry().factory("postgres")())
    conn = _FakeConnection([])
    conn.info.transaction_status = status
    tool = pg_cls(connection=conn)

    assert "commit or roll back" in tool.postgres_run_query("SELECT 1")
    assert "commit or roll back" in tool.postgres_inspect("inspect_query", query="SELECT 1")
    assert conn.info.transaction_status == status
    assert conn.cursor_obj.executed == []
    assert not conn.rolled_back
    assert not conn.committed
    assert not conn.read_only


@pytest.mark.parametrize(
    "query",
    [
        "BEGIN",
        "-- comment\r\n/* outer /* nested */ comment */ cOmMiT",
        "-- comment\rSeT search_path TO public",
        "RESET ALL",
    ],
)
def test_postgres_rejects_control_statements_before_the_cursor(query: str) -> None:
    """Leading whitespace and comments do not let a control statement reach the driver."""
    pg_cls = cast("Any", builtin_tool_registry().factory("postgres")())
    conn = _FakeConnection([])
    tool = pg_cls(connection=conn)
    assert "Expected SELECT" in tool.postgres_run_query(query)
    assert "Expected SELECT" in tool.postgres_inspect("inspect_query", query=query)
    assert conn.cursor_obj.executed == []


def test_postgres_inspect_query_rejects_nested_explain() -> None:
    """inspect_query takes the statement to explain, not another EXPLAIN."""
    pg_cls = cast("Any", builtin_tool_registry().factory("postgres")())
    conn = _FakeConnection([])
    assert "Expected SELECT" in pg_cls(connection=conn).postgres_inspect("inspect_query", query="EXPLAIN SELECT 1")
    assert conn.cursor_obj.executed == []


def test_redshift_scoped_credentials_ssl_default_and_operations(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """RedshiftTools fails closed without creds/IAM keys, keeps SSL enabled on None, and quotes identifiers."""
    rs_cls = cast("Any", builtin_tool_registry().factory("redshift")())
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "ambient-key")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "ambient-secret")

    connect_calls: list[dict[str, object]] = []
    fake_conn = _FakeConnection([([("id",), ("total",)], [(1, 42)])])

    def fake_connect(**kwargs: object) -> _FakeConnection:
        connect_calls.append(dict(kwargs))
        return fake_conn

    monkeypatch.setattr(redshift_connector, "connect", fake_connect)

    iam_missing = rs_cls(host="rs.example", database="dev", iam=True)
    assert "IAM authentication requires" in iam_missing.redshift_run_query("SELECT 1")
    assert connect_calls == []

    assert rs_cls(host="rs.example", database="dev", ssl=None).ssl is True
    assert rs_cls(host="rs.example", database="dev", ssl=False).ssl is False

    tool = rs_cls(
        host="rs.example",
        database="dev",
        user="admin",
        password=_DUMMY_SECRET,
        table_schema="reporting",
    )
    out_csv = tmp_path / "orders.csv"
    assert "Successfully exported" in tool.redshift_export_table_to_path('my"orders', str(out_csv))
    assert out_csv.read_text(encoding="utf-8").splitlines() == ["id,total", "1,42"]
    assert '"reporting"."my""orders"' in str(fake_conn.cursor_obj.executed[0][0])
    assert fake_conn.closed is False
    assert connect_calls[0]["ssl"] is True


def test_neo4j_scoped_credentials_lazy_driver_and_toggles(monkeypatch: pytest.MonkeyPatch) -> None:
    """Neo4jTools rejects ambient-only creds, connects lazily per call, and respects None toggles."""
    neo_cls = cast("Any", builtin_tool_registry().factory("neo4j")())
    monkeypatch.setenv("NEO4J_USERNAME", "ambient")
    monkeypatch.setenv("NEO4J_PASSWORD", "ambient-pw")

    with pytest.raises(ValueError, match="Username and password"):
        neo_cls()

    driver_calls: list[tuple[str, object]] = []
    created_drivers: list[_FakeNeo4jDriver] = []

    def fake_driver(uri: str, *, auth: object) -> _FakeNeo4jDriver:
        driver_calls.append((uri, auth))
        drv = _FakeNeo4jDriver()
        created_drivers.append(drv)
        return drv

    monkeypatch.setattr(neo4j.GraphDatabase, "driver", fake_driver)

    tool = neo_cls(uri="bolt://graph.internal:7687", user="neo4j", password=_DUMMY_SECRET, database="analytics")
    assert driver_calls == []

    assert json.loads(tool.neo4j_inspect("list_labels")) == ["Person"]
    assert json.loads(tool.neo4j_inspect("list_relationship_types")) == ["KNOWS"]
    assert json.loads(tool.neo4j_run_cypher_query("MATCH (n) RETURN count(n) AS n")) == [{"n": 1}]
    assert all(drv.closed for drv in created_drivers)
    assert driver_calls[0] == ("bolt://graph.internal:7687", ("neo4j", _DUMMY_SECRET))

    read_only = neo_cls(
        user="neo4j",
        password=_DUMMY_SECRET,
        enable_list_labels=True,
        enable_list_relationships=None,
        enable_get_schema=False,
        enable_run_cypher=None,
    )
    assert set(read_only.functions) == {"neo4j_inspect"}
    adapted = adapt_toolkit(read_only)
    assert adapted.functions[0].parameters["properties"]["action"]["enum"] == ["list_labels"]


def test_wave6_batch2_action_scoped_grants_and_fail_closed_migration(tmp_path: Path) -> None:
    """Batch 2 inspect tools bind timed grants per action, and retired names fail closed."""
    registry = builtin_tool_registry()
    config = Config.model_validate(
        {
            "models": {"default": {"provider": "openai", "id": "test-model"}},
            "agents": {"dba": {"display_name": "DBA", "tools": ["sql", "postgres", "redshift", "neo4j"]}},
        },
    )

    for toolkit, fn, a1, a2 in (
        ("sql", "sql_inspect", "list_tables", "describe_table"),
        ("postgres", "postgres_inspect", "show_tables", "inspect_query"),
        ("redshift", "redshift_inspect", "show_tables", "summarize_table"),
        ("neo4j", "neo4j_inspect", "list_labels", "get_schema"),
    ):
        op1 = grant_operation(config, fn, {"action": a1}, tools=registry, toolkit_name=toolkit)
        op2 = grant_operation(config, fn, {"action": a2}, tools=registry, toolkit_name=toolkit)
        assert op1 is not None
        assert op2 is not None
        assert op1 != op2

    runtime_paths = resolve_runtime_paths(config_path=tmp_path / "config.yaml", storage_path=tmp_path / "storage")
    for toolkit, retired in (
        ("sql", "describe_table"),
        ("postgres", "summarize_table"),
        ("redshift", "inspect_query"),
        ("neo4j", "list_labels"),
    ):
        with pytest.raises(ConfigRuntimeValidationError, match=retired):
            validate_config_with_runtime(
                {
                    "models": {"default": {"provider": "openai", "id": "test-model"}},
                    "agents": {"dba": {"display_name": "DBA", "tools": [toolkit]}},
                    "tool_approval": {
                        "default": "auto_approve",
                        "rules": [{"match": retired, "action": "require_approval"}],
                    },
                },
                runtime_paths,
            )


def test_postgres_real_conninfo_and_libpq_connect_without_service_error(monkeypatch: pytest.MonkeyPatch) -> None:
    """Real psycopg/libpq connect attempts TCP instead of failing on invalid service=""."""
    monkeypatch.delenv("PGSERVICE", raising=False)
    monkeypatch.delenv("PGSERVICEFILE", raising=False)
    pg_cls = cast("Any", builtin_tool_registry().factory("postgres")())
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        unused_port = sock.getsockname()[1]

    tool = pg_cls(
        host="127.0.0.1",
        port=unused_port,
        db_name="app",
        user="u",
        password=_DUMMY_SECRET,
    )
    err = tool.postgres_run_query("SELECT 1")
    assert 'definition of service "" not found' not in err
    assert "Connection refused" in err or "connection failed" in err


def test_sql_postgresql_scoped_credentials_and_libpq_isolation(monkeypatch: pytest.MonkeyPatch) -> None:
    """SQLTools fails closed on PostgreSQL URLs missing credentials or using libpq service/passfile."""
    import sqlalchemy  # noqa: PLC0415

    monkeypatch.setenv("PGPASSWORD", "ambient-secret")
    monkeypatch.setenv("PGHOST", "ambient-host")
    monkeypatch.setenv("PGPORT", "6543")
    monkeypatch.delenv("PGSERVICE", raising=False)
    sql_cls = cast("Any", builtin_tool_registry().factory("sql")())

    for bad_url in (
        "postgresql+psycopg://u@db.local/app",
        "postgres://u@db.local/app",
        "postgresql+psycopg://:pw@db.local/app",
        "postgresql+psycopg://u:pw@db.local/",
        "postgresql+psycopg://u:pw@db.local/app?service=prod",
        "postgresql+psycopg://u:pw@db.local/app?passfile=/tmp/pgpass",
    ):
        with pytest.raises(ValueError, match="PostgreSQL"):
            sql_cls(db_url=bad_url)

    monkeypatch.setenv("PGSERVICE", "host_prod")
    with pytest.raises(ValueError, match="PGSERVICE"):
        sql_cls(db_url=f"postgresql+psycopg://u:{_DUMMY_SECRET}@db.local/app")
    # Also fails closed when psycopg 3 is unavailable (e.g. psycopg2 dialect).
    monkeypatch.setitem(sys.modules, "psycopg", None)
    with pytest.raises(ValueError, match="PGSERVICE"):
        sql_cls(db_url=f"postgresql+psycopg2://u:{_DUMMY_SECRET}@db.local/app")
    monkeypatch.undo()
    monkeypatch.setenv("PGPASSWORD", "ambient-secret")
    monkeypatch.setenv("PGHOST", "ambient-host")
    monkeypatch.setenv("PGPORT", "6543")
    monkeypatch.delenv("PGSERVICE", raising=False)
    monkeypatch.delenv("PGHOSTADDR", raising=False)

    monkeypatch.setenv("PGHOSTADDR", "10.0.0.5")
    with pytest.raises(ValueError, match="PGHOSTADDR"):
        sql_cls(db_url=f"postgresql+psycopg://u:{_DUMMY_SECRET}@db.local/app")

    captured: list[tuple[object, dict[str, object]]] = []
    real_create_engine = sqlalchemy.create_engine

    def spy_create_engine(url: object, **kwargs: object) -> object:
        captured.append((url, dict(kwargs)))
        return real_create_engine(url, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(sqlalchemy, "create_engine", spy_create_engine)

    # Explicit hostaddr in URL is allowed even when PGHOSTADDR is set in env.
    hostaddr_tool = sql_cls(db_url=f"postgresql+psycopg://u:{_DUMMY_SECRET}@db.local/app?hostaddr=127.0.0.1")
    hostaddr_tool.db_engine.dispose()
    monkeypatch.delenv("PGHOSTADDR")

    tool = sql_cls(db_url=f"postgresql+psycopg://u:{_DUMMY_SECRET}@127.0.0.1/app")
    try:
        url_arg, engine_kwargs = captured[-1]
        assert getattr(url_arg, "port", None) == 5432
        assert engine_kwargs["connect_args"] == {"passfile": ""}
    finally:
        tool.db_engine.dispose()


def test_sql_postgresql_unix_socket_and_embedded_host_ports(monkeypatch: pytest.MonkeyPatch) -> None:
    """SQLTools accepts ?host= Unix-socket URLs and preserves explicit ports embedded in ?host=... entries."""
    import sqlalchemy  # noqa: PLC0415

    monkeypatch.delenv("PGSERVICE", raising=False)
    monkeypatch.delenv("PGHOSTADDR", raising=False)
    sql_cls = cast("Any", builtin_tool_registry().factory("sql")())

    captured: list[tuple[object, dict[str, object]]] = []
    real_create_engine = sqlalchemy.create_engine

    def spy_create_engine(url: object, **kwargs: object) -> object:
        captured.append((url, dict(kwargs)))
        return real_create_engine(url, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(sqlalchemy, "create_engine", spy_create_engine)

    # Unix-socket PostgreSQL URL with ?host=/var/run/postgresql defaults port to 5432 + empty passfile.
    unix_tool = sql_cls(db_url=f"postgresql+psycopg://u:{_DUMMY_SECRET}@/app?host=/var/run/postgresql")
    try:
        unix_url, unix_kwargs = captured[-1]
        assert getattr(unix_url, "host", None) is None
        assert dict(getattr(unix_url, "query", {}))["host"] == "/var/run/postgresql"
        assert unix_kwargs["connect_args"] == {"passfile": "", "port": 5432}
    finally:
        unix_tool.db_engine.dispose()

    # Explicit ports embedded in ?host=... (single or multi-host) are preserved instead of clobbered with 5432.
    for embedded_url, expected_port in (
        (f"postgresql+psycopg://u:{_DUMMY_SECRET}@/app?host=db.example:6432", "6432"),
        (f"postgresql+psycopg://u:{_DUMMY_SECRET}@/app?host=a:6432&host=b:6433", "6432,6433"),
    ):
        emb_tool = sql_cls(db_url=embedded_url)
        try:
            emb_url, emb_kwargs = captured[-1]
            assert emb_kwargs["connect_args"] == {"passfile": ""}
            _, dialect_params = emb_tool.db_engine.dialect.create_connect_args(emb_url)
            assert dialect_params["port"] == expected_port
        finally:
            emb_tool.db_engine.dispose()


class _StatefulRedshiftCursor:
    def __init__(self, conn: _StatefulRedshiftConnection) -> None:
        self._conn = conn
        self.description: list[tuple[str]] | None = None
        self._rows: list[tuple[object, ...]] = []

    def __enter__(self) -> _StatefulRedshiftCursor:
        return self

    def __exit__(self, *_args: object) -> None:
        return None

    def execute(self, query: str, _params: object = None) -> None:
        self._conn.executed.append(query)
        if query.startswith("CREATE TEMP TABLE"):
            self._conn.temp_rows.append((1, "alpha"))
            self.description = None
            self._rows = []
        elif query.startswith("FAIL") or "broken_export" in query:
            self._conn.aborted = True
            self._conn.temp_rows.append((2, "should-rollback"))
            msg = "redshift boom"
            raise redshift_connector.Error(msg)
        elif self._conn.aborted:
            msg = "current transaction is aborted"
            raise redshift_connector.Error(msg)
        elif query.startswith("EXPLAIN "):
            self.description = [("QUERY PLAN",)]
            self._rows = [("Result",)]
        else:
            self.description = [("id",), ("name",)]
            self._rows = list(self._conn.temp_rows)

    def fetchall(self) -> list[tuple[object, ...]]:
        return list(self._rows)


class _StatefulRedshiftConnection:
    def __init__(self) -> None:
        self.executed: list[str] = []
        self.temp_rows: list[tuple[int, str]] = []
        self.committed = False
        self.aborted = False
        self.rolled_back = False
        self.closed = False

    def cursor(self) -> _StatefulRedshiftCursor:
        return _StatefulRedshiftCursor(self)

    def commit(self) -> None:
        self.committed = True

    def rollback(self) -> None:
        self.aborted = False
        self.temp_rows.clear()
        self.rolled_back = True

    def close(self) -> None:
        self.closed = True


def test_redshift_reuses_connection_without_autocommit_and_preserves_explain_semicolons(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Redshift lazily reuses one connection without auto-commit, rolls back on Error, and keeps EXPLAIN literals."""
    rs_cls = cast("Any", builtin_tool_registry().factory("redshift")())
    connections: list[_StatefulRedshiftConnection] = []

    def fake_connect(**_kwargs: object) -> _StatefulRedshiftConnection:
        conn = _StatefulRedshiftConnection()
        connections.append(conn)
        return conn

    monkeypatch.setattr(redshift_connector, "connect", fake_connect)
    tool = rs_cls(host="rs.example", database="dev", user="admin", password=_DUMMY_SECRET)
    assert connections == []

    assert tool.redshift_run_query("CREATE TEMP TABLE t AS SELECT 1") == "Query executed successfully."
    assert len(connections) == 1
    assert connections[0].committed is False
    assert connections[0].closed is False

    # Subsequent call reuses the same connection so temp-table state survives.
    assert tool.redshift_run_query("SELECT id, name FROM t") == "id,name\n1,alpha"
    assert len(connections) == 1

    # inspect_query keeps semicolons inside string literals intact.
    assert tool.redshift_inspect("inspect_query", query="SELECT ';' AS separator;") == "QUERY PLAN\nResult"
    assert connections[0].executed[-1] == "EXPLAIN SELECT ';' AS separator"

    assert run_connection(tool) is not None

    # redshift_connector.Error rolls back the active transaction without closing the reused connection.
    assert "Error executing query: redshift boom" in tool.redshift_run_query("FAIL AFTER STAGING")
    assert connections[0].rolled_back is True
    assert connections[0].committed is False
    assert connections[0].closed is False

    # Failed export_table_to_path also rolls back so subsequent queries succeed on the reused connection.
    connections[0].rolled_back = False
    assert "Error exporting table: redshift boom" in tool.redshift_export_table_to_path(
        "broken_export",
        str(tmp_path / "x.csv"),
    )
    assert connections[0].rolled_back is True
    assert tool.redshift_run_query("CREATE TEMP TABLE t2 AS SELECT 1") == "Query executed successfully."

    # close() closes and clears the cached run-scoped connection.
    tool.close()
    assert connections[0].closed is True
    assert tool._connection is None


class _StatefulPostgresCursor:
    def __init__(self, conn: _StatefulPostgresConnection) -> None:
        self.connection = conn
        self.description: list[tuple[str]] | None = None
        self.statusmessage = "OK"
        self._rows: list[dict[str, object]] = []

    def __enter__(self) -> _StatefulPostgresCursor:
        return self

    def __exit__(self, *_args: object) -> None:
        return None

    def execute(self, query: object, _params: object = None, *, prepare: bool | None = None) -> None:
        rendered = query.as_string(None) if isinstance(query, psycopg.sql.Composable) else str(query)
        if rendered in {"SELECT broken", "SHOW search_path"}:
            assert prepare is False
        self.connection.events.append(f"execute:{rendered}")
        if rendered.startswith("SET search_path TO "):
            self.connection.pending_search_path = rendered.removeprefix("SET search_path TO ").strip('"')
            self.description = None
            self._rows = []
        elif rendered == "SELECT broken":
            msg = "syntax error at or near broken"
            raise RuntimeError(msg)
        elif rendered == "SHOW search_path":
            self.description = [("search_path",)]
            self._rows = [{"search_path": self.connection.current_search_path}]
        else:
            self.description = None
            self._rows = []

    def fetchall(self) -> list[dict[str, object]]:
        return list(self._rows)


class _StatefulPostgresConnection:
    def __init__(self) -> None:
        self.info = SimpleNamespace(transaction_status=psycopg.pq.TransactionStatus.IDLE)
        self.read_only = False
        self.closed = False
        self.events: list[str] = []
        self.committed_search_path = "public"
        self.pending_search_path: str | None = None

    @property
    def current_search_path(self) -> str:
        return self.pending_search_path or self.committed_search_path

    def cursor(self) -> _StatefulPostgresCursor:
        return _StatefulPostgresCursor(self)

    @contextmanager
    def pipeline(self) -> Iterator[None]:
        yield

    @contextmanager
    def transaction(self, *, force_rollback: bool) -> Iterator[None]:
        assert force_rollback
        assert self.read_only
        self.events.append("begin read only")
        try:
            yield
        finally:
            self.rollback()

    def commit(self) -> None:
        if self.pending_search_path is not None:
            self.committed_search_path = self.pending_search_path
            self.pending_search_path = None
        self.events.append("commit")

    def rollback(self) -> None:
        self.pending_search_path = None
        self.events.append("rollback")

    def close(self) -> None:
        self.closed = True


def test_postgres_commits_search_path_before_failed_query_rollback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Postgres commits SET search_path immediately so a failed query rollback does not revert it."""
    pg_cls = cast("Any", builtin_tool_registry().factory("postgres")())
    connections: list[_StatefulPostgresConnection] = []

    def fake_connect(**_kwargs: object) -> _StatefulPostgresConnection:
        conn = _StatefulPostgresConnection()
        connections.append(conn)
        return conn

    monkeypatch.setattr(psycopg, "connect", fake_connect)
    tool = pg_cls(
        host="db.internal",
        db_name="app",
        user="u",
        password=_DUMMY_SECRET,
        table_schema="analytics",
    )

    assert "Error executing query: syntax error at or near broken" in tool.postgres_run_query("SELECT broken")
    assert len(connections) == 1
    conn = connections[0]
    assert conn.events == [
        'execute:SET search_path TO "analytics"',
        "execute:SET default_transaction_read_only = on",
        "commit",
        "begin read only",
        "execute:SELECT broken",
        "rollback",
    ]
    assert conn.committed_search_path == "analytics"
    assert conn.current_search_path == "analytics"

    # Reused connection still has the committed search_path after the rollback.
    assert tool.postgres_run_query("SHOW search_path") == "search_path\nanalytics"
    assert conn.events[-3:] == ["begin read only", "execute:SHOW search_path", "rollback"]
    assert len(connections) == 1

    tool.close()
    assert conn.closed is True


def test_postgres_summarize_table_skips_interval_and_point_columns() -> None:
    """PostgreSQL summarize_table skips interval/point columns and summarizes integer/text columns."""
    pg_cls = cast("Any", builtin_tool_registry().factory("postgres")())
    conn = _FakeConnection(
        [
            (
                [("column_name",), ("data_type",)],
                [
                    {"column_name": "id", "data_type": "integer"},
                    {"column_name": "duration", "data_type": "interval"},
                    {"column_name": "coords", "data_type": "point"},
                    {"column_name": "label", "data_type": "text"},
                ],
            ),
            (
                [
                    ("total_rows",),
                    ("non_null_rows",),
                    ("min",),
                    ("max",),
                    ("average",),
                    ("std_deviation",),
                ],
                [
                    {
                        "total_rows": 3,
                        "non_null_rows": 3,
                        "min": 1,
                        "max": 5,
                        "average": 3.0,
                        "std_deviation": 2.0,
                    },
                ],
            ),
            (
                [("total_rows",), ("non_null_rows",), ("unique_values",), ("avg_length",)],
                [{"total_rows": 3, "non_null_rows": 2, "unique_values": 2, "avg_length": 4.5}],
            ),
        ],
    )
    tool = pg_cls(connection=conn, table_schema="analytics")

    summary = tool.postgres_inspect("summarize_table", table="measurements")

    rendered_queries = [
        query.as_string(None) if isinstance(query, psycopg.sql.Composable) else str(query)
        for query, _params, _in_pipeline in conn.cursor_obj.executed
    ]
    assert len(rendered_queries) == 3
    assert 'STDDEV("id")' in rendered_queries[1]
    assert 'FROM "analytics"."measurements"' in rendered_queries[1]
    assert 'AVG(LENGTH("label"::text))' in rendered_queries[2]
    assert all('"duration"' not in q and '"coords"' not in q for q in rendered_queries)

    assert "Summary for table: measurements" in summary
    assert "--- Column: id (Type: integer) ---" in summary
    assert "  std_deviation: 2.00" in summary
    assert "--- Column: label (Type: text) ---" in summary
    assert "  avg_length: 4.50" in summary
    assert "duration" not in summary
    assert "interval" not in summary
    assert "coords" not in summary
    assert "point" not in summary
    assert conn.rolled_back is True


def test_redshift_local_csv_export_failure_does_not_rollback_connection(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A failed local CSV export in Redshift does not roll back the active transaction."""
    rs_cls = cast("Any", builtin_tool_registry().factory("redshift")())
    connections: list[_StatefulRedshiftConnection] = []

    def fake_connect(**_kwargs: object) -> _StatefulRedshiftConnection:
        conn = _StatefulRedshiftConnection()
        connections.append(conn)
        return conn

    monkeypatch.setattr(redshift_connector, "connect", fake_connect)
    tool = rs_cls(host="rs.example", database="dev", user="admin", password=_DUMMY_SECRET)

    assert tool.redshift_run_query("CREATE TEMP TABLE t AS SELECT 1") == "Query executed successfully."
    assert len(connections) == 1

    missing_path = tmp_path / "missing_dir" / "t.csv"
    assert "Error exporting table:" in tool.redshift_export_table_to_path("t", str(missing_path))
    assert connections[0].rolled_back is False
    # Uncommitted temp-table state remains usable because the connection was not rolled back.
    assert tool.redshift_run_query("SELECT id, name FROM t") == "id,name\n1,alpha"

    tool.close()
    assert connections[0].closed is True
