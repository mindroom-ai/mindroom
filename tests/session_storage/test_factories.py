"""Opening a conversation database through the factories: preflight, conversion, then the store."""

from __future__ import annotations

import sqlite3
from contextlib import closing, contextmanager
from typing import TYPE_CHECKING

import pytest

from mindroom.config.agent import AgentConfig, AgentPrivateConfig
from mindroom.config.main import Config
from mindroom.constants import resolve_runtime_paths
from mindroom.history.types import HistoryScope
from mindroom.llm.runs import RunRecord
from mindroom.session_storage import agent_storage
from mindroom.session_storage import store as store_module
from mindroom.session_storage.agent_storage import (
    create_agent_state_storage,
    create_session_storage,
    prepare_conversation_database,
)
from mindroom.session_storage.legacy_agno3_conversion import _BACKUP_SUFFIX
from mindroom.session_storage.schema import TableNames, table_names
from mindroom.session_storage.store import ConversationStore
from mindroom.session_storage.types import ConversationSession
from mindroom.tool_system.worker_routing import build_requester_execution_identity
from tests.history_helpers import stored_run_ids
from tests.runtime_fixture_helpers import bind_runtime_paths, runtime_paths_for, test_runtime_paths
from tests.session_storage.agno_layout import replacing_database
from tests.support.sessions import create_agno_2_sessions_db, delete_runs, seed_session

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path


_NAMES = TableNames("code")
_OWNER = HistoryScope(kind="agent", scope_id="code")


def _open(tmp_path: Path) -> ConversationStore:
    return create_agent_state_storage("code", tmp_path)


def _tables(db_file: Path) -> set[str]:
    with closing(sqlite3.connect(db_file)) as connection:
        return table_names(connection)


def _run(run_id: str) -> RunRecord:
    return RunRecord(run_id=run_id, agent_id="code", session_id="session-1")


def test_the_conversion_runs_under_the_preflight_lock_before_the_store_opens(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Archive check, conversion, then the store, all while the recovery lock is held."""
    order: list[str] = []

    @contextmanager
    def preflight(*_args: object, **_kwargs: object) -> Iterator[None]:
        order.append("preflight")
        yield
        order.append("preflight released")

    real_store = ConversationStore

    def open_store(*args: object, **kwargs: object) -> ConversationStore:
        order.append("open")
        return real_store(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(agent_storage, "session_storage_preflight", preflight)
    monkeypatch.setattr(agent_storage, "prepare_conversation_database", lambda *_a, **_k: order.append("conversion"))
    monkeypatch.setattr(agent_storage, "ConversationStore", open_store)

    _open(tmp_path)

    assert order == ["preflight", "conversion", "open", "preflight released"]


def test_a_new_database_gets_every_table_when_it_opens(tmp_path: Path) -> None:
    """Opening creates the file with every storage v2 table and no backup, so no write creates a table."""
    store = _open(tmp_path)

    names = TableNames("code")
    assert store.path == tmp_path / "sessions" / "code.db"
    assert _tables(store.path) == {
        names.sessions,
        names.usage,
        names.log_meta,
        names.log_runs,
        names.log_messages,
        names.log_tools,
        names.log_summaries,
        names.log_removed,
        "sqlite_sequence",
    }
    assert sorted(path.name for path in store.path.parent.iterdir()) == ["code.db"]


def test_sqlite_read_connections_keep_their_store_settings(tmp_path: Path) -> None:
    """Child probes wait for a writer, while prepared progress reads fail fast."""
    runtime_paths = test_runtime_paths(tmp_path)
    config = bind_runtime_paths(Config(agents={"code": AgentConfig(display_name="Code")}), runtime_paths)
    identity = build_requester_execution_identity(
        agent_name="code",
        runtime_paths=runtime_paths,
        requester_id="@alice:example.org",
    )
    writable = create_session_storage("code", config, runtime_paths, execution_identity=identity)

    prepared = store_module.open_prepared_conversation_store(writable.path)
    assert prepared is not None
    probe = agent_storage.probe_agent_storage("code", config, runtime_paths, identity)
    assert probe is not None

    cases = ((writable, 30_000, 0), (prepared, 1_000, 2), (probe, 30_000, 2))
    for store, timeout, temp_store in cases:
        with store.transaction(write=False) as connection:
            assert connection.execute("PRAGMA busy_timeout").fetchone() == (timeout,)
            assert connection.execute("PRAGMA locking_mode").fetchone() == ("normal",)
            assert connection.execute("PRAGMA temp_store").fetchone() == (temp_store,)
        with store._recall_snapshot() as connection:
            assert connection is not None
            assert connection.execute("PRAGMA busy_timeout").fetchone() == (timeout,)
            assert connection.execute("PRAGMA locking_mode").fetchone() == ("normal",)
            assert connection.execute("PRAGMA temp_store").fetchone() == (2,)


def test_a_storage_name_that_leaves_the_sessions_directory_opens_nothing(tmp_path: Path) -> None:
    """The opener refuses a name that is not a file directly inside the sessions directory, and creates nothing."""
    with pytest.raises(ValueError, match="must identify a file directly inside its sessions directory"):
        create_agent_state_storage("../outside", tmp_path)

    assert list(tmp_path.iterdir()) == []


def test_an_agno_2_database_is_migrated_once_and_then_keeps_its_log_order(tmp_path: Path) -> None:
    """A real 2.6.12 database converts once, its usage ledger seeded and its blob runs rows, and later saves append."""
    db_file = create_agno_2_sessions_db(tmp_path / "sessions" / "code.db")
    original = db_file.read_bytes()

    store = _open(tmp_path)

    assert {"code_sessions_usage", "code_sessions_log_runs", "code_sessions_log_summaries"} <= _tables(db_file)
    with closing(sqlite3.connect(db_file)) as connection:
        assert [run_id for (run_id,) in connection.execute("SELECT run_id FROM code_sessions_usage ORDER BY id")] == [
            "run-1",
            "run-2",
            "run-3",
        ]
        assert "runs" not in {row[1] for row in connection.execute("PRAGMA table_info(code_sessions)")}
        # Opening a pre-existing file must keep its rollback journal.
        assert connection.execute("PRAGMA journal_mode").fetchone() == ("delete",)
    loaded = store.load_session("session-1")
    assert loaded is not None
    assert [run.run_id for run in loaded.runs] == ["run-1", "run-2", "run-3"]

    delete_runs(store, ["run-2"], session_id="session-1")
    store.save_run(loaded, _run("run-4"), record_usage=False)
    reopened = _open(tmp_path).load_session("session-1")

    assert reopened is not None
    assert [run.run_id for run in reopened.runs] == ["run-1", "run-3", "run-4"]
    assert stored_run_ids(_open(tmp_path), "session-1") == ["run-1", "run-3", "run-4"]
    # No reopen archived the converted file, and its backup keeps the original.
    assert not list(tmp_path.glob("sessions.incompatible-*"))
    assert db_file.with_name(f"code.db{_BACKUP_SUFFIX}").read_bytes() == original


def test_a_process_prepares_each_database_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Later opens of a database the process prepared take neither the recovery lock nor the open-time checks."""
    first = _open(tmp_path)

    def refused(*_args: object, **_kwargs: object) -> None:
        pytest.fail("a later open prepared the database again")

    monkeypatch.setattr(agent_storage, "session_storage_preflight", refused)
    monkeypatch.setattr(agent_storage, "prepare_conversation_database", refused)

    assert _open(tmp_path) == first
    assert _open(tmp_path).load_session("session-1") is None


def test_an_open_after_the_database_was_deleted_creates_it_again(tmp_path: Path) -> None:
    """A prepared database deleted and not yet recreated gets every table again at its next open."""
    store = _open(tmp_path)
    seed_session(store, ConversationSession(kind="agent", session_id="session-1", owner_id="code"))
    store.path.unlink()

    reopened = _open(tmp_path)

    assert reopened.load_session("session-1") is None
    assert _NAMES.log_runs in _tables(reopened.path)


def test_a_database_moved_over_a_prepared_one_is_prepared_at_the_next_open(tmp_path: Path) -> None:
    """Another file at a prepared database's path, here an Agno 2 one, converts at the next open."""
    _open(tmp_path)
    moved = create_agno_2_sessions_db(tmp_path / "elsewhere" / "code.db")
    moved.replace(_NAMES.database_path(tmp_path))

    loaded = _open(tmp_path).load_session("session-1")

    assert loaded is not None
    assert [run.run_id for run in loaded.runs] == ["run-1", "run-2", "run-3"]


def test_a_replacing_database_moves_over_a_prepared_one_without_taking_its_inode(tmp_path: Path) -> None:
    """The tests' ``replacing_database`` keeps the replaced file in place until the new one moves over it.

    ext4 can hand a file deleted and recreated in place its freed inode, which the next open takes for the prepared
    file; tmpfs, where the suite's temporary files live, never does, so the conversion alone would not notice.
    """
    store = _open(tmp_path)
    replaced = store.path.stat().st_ino
    with (
        closing(sqlite3.connect(create_agno_2_sessions_db(tmp_path / "elsewhere" / "code.db"))) as agno_2,
        replacing_database(store.path) as connection,
    ):
        assert store.path.stat().st_ino == replaced
        agno_2.backup(connection)

    loaded = _open(tmp_path).load_session("session-1")

    assert loaded is not None
    assert [run.run_id for run in loaded.runs] == ["run-1", "run-2", "run-3"]


def test_a_file_replacing_a_prepared_sessions_directory_is_refused(tmp_path: Path) -> None:
    """The prepared cache does not hide that the sessions directory is gone."""
    sessions = _open(tmp_path).path.parent
    sessions.rename(tmp_path / "moved")
    sessions.write_text("not a directory")

    with pytest.raises(FileExistsError):
        _open(tmp_path)


def test_a_private_agents_store_is_the_requesters_own(tmp_path: Path) -> None:
    """A per-user private agent's session store is scoped to the requester, so another requester never sees its sessions."""
    runtime_paths = resolve_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=tmp_path,
        process_env={"MATRIX_HOMESERVER": "http://localhost:8008", "MINDROOM_NAMESPACE": ""},
    )
    agent = AgentConfig(display_name="Mind", private=AgentPrivateConfig(per="user", root="mind_data"))
    config = bind_runtime_paths(Config(agents={"mind": agent}), runtime_paths)
    runtime_paths = runtime_paths_for(config)
    alice, bob = (
        build_requester_execution_identity(agent_name="mind", runtime_paths=runtime_paths, requester_id=requester)
        for requester in ("@alice:example.org", "@bob:example.org")
    )
    seed_session(
        create_session_storage("mind", config, runtime_paths, execution_identity=alice),
        ConversationSession(kind="agent", session_id="session-alice", owner_id="mind"),
    )

    for_alice = create_session_storage("mind", config, runtime_paths, execution_identity=alice)
    for_bob = create_session_storage("mind", config, runtime_paths, execution_identity=bob)

    assert for_alice.load_session("session-alice") is not None
    assert for_bob.path != for_alice.path
    assert for_bob.load_session("session-alice") is None


def test_a_current_database_costs_reading_its_schema(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Preparing an indexed database checks its version and index without taking a write lock."""
    database, names = _open(tmp_path).path, _NAMES
    statements: list[str] = []
    connect = store_module.connect_conversation_database

    def traced(
        path: Path,
        *,
        timeout: float = 0.0,
        create: bool = True,
    ) -> sqlite3.Connection:
        connection = connect(path, timeout=timeout, create=create)
        connection.set_trace_callback(statements.append)
        return connection

    monkeypatch.setattr(agent_storage, "connect_conversation_database", traced)
    with closing(connect(database)) as writer:
        writer.execute("BEGIN IMMEDIATE")
        prepare_conversation_database(database, names, _OWNER)

    assert len(statements) == 3
    assert statements[0].startswith("SELECT 1 FROM sqlite_master")
    assert statements[1].startswith("SELECT version FROM")
    assert statements[2].startswith("CREATE INDEX IF NOT EXISTS")
