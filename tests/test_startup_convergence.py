"""A bridge boot upgrades legacy files without needing their feature or agent to start."""

from __future__ import annotations

import hashlib
import json
import math
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import TYPE_CHECKING
from unittest.mock import patch

import pytest
from structlog.testing import capture_logs

from mindroom.attachments.storage import load_attachment
from mindroom.config.agent import AgentConfig
from mindroom.config.knowledge import KnowledgeBaseConfig, KnowledgeGitConfig
from mindroom.config.knowledge_graph import KnowledgeGraphConfig
from mindroom.config.main import Config
from mindroom.config.models import ModelConfig
from mindroom.constants import resolve_runtime_paths
from mindroom.credentials.manager import get_runtime_credentials_manager
from mindroom.delivery_replay import DeliveryReplayStoreError
from mindroom.event_journal import turn_rows
from mindroom.event_journal.legacy_ledger import import_all_legacy_ledger_files
from mindroom.external_triggers.store import external_trigger_replay_store
from mindroom.history.session_runs import matrix_turns
from mindroom.knowledge.indexing_config import knowledge_git_dir
from mindroom.knowledge_graph.episodes import RUN_DONE
from mindroom.knowledge_graph.ingestion import migrate_legacy_knowledge_graph_ingestion_state
from mindroom.knowledge_graph.scope import graph_scope
from mindroom.llm.messages import Message
from mindroom.llm.runs import RunRecord, RunStatus
from mindroom.matrix.sync_continuity import migrate_legacy_sync_continuity_files
from mindroom.mcp_gateway.store import GatewayOAuthStore, migrate_existing_gateway_oauth_store
from mindroom.memory.auto_flush import migrate_legacy_auto_flush_state
from mindroom.oauth.spotify import migrate_legacy_spotify_credentials
from mindroom.orchestration.storage_preparation import prepare_runtime_storage
from mindroom.orchestrator import _MultiAgentOrchestrator, main
from mindroom.reactive_triggers.store import ReactiveTriggerStore, reactive_trigger_db_path
from mindroom.runtime_env_policy import SESSION_STORAGE_PATH_ENV
from mindroom.session_storage.agent_storage import (
    agent_session_database_path,
    create_agent_state_storage,
    create_session_storage,
    prepare_configured_conversation_storage,
)
from mindroom.session_storage.schema import LOG_VERSION, TableNames, layout_version, quote_identifier
from mindroom.session_storage.store import connect_by_name
from mindroom.session_storage.types import ConversationSession
from mindroom.slack.legacy_watch_migration import migrate_startup_slack_watches
from mindroom.tool_system.worker_routing import agent_state_root_path, worker_dir_name, worker_root_path
from tests.conftest import seed_session

if TYPE_CHECKING:
    from collections.abc import Iterator

    from mindroom.constants import RuntimePaths
    from mindroom.session_storage.store import ConversationStore

pytestmark = pytest.mark.asyncio


def _paths(tmp_path: Path) -> RuntimePaths:
    return resolve_runtime_paths(config_path=tmp_path / "config.yaml", storage_path=tmp_path / "data", process_env={})


def _write(path: Path, data: object) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


async def test_fresh_storage_migrations_do_not_initialize_stores(tmp_path: Path) -> None:
    """Only preexisting files should cause storage to open."""
    paths = _paths(tmp_path)
    root = paths.storage_root
    assert paths.control_state_root is not None
    assert not external_trigger_replay_store(paths.control_state_root).migrate_legacy_shared_file()
    assert not migrate_existing_gateway_oauth_store(root)
    assert await migrate_legacy_spotify_credentials(paths, Config()) == 0
    assert migrate_legacy_sync_continuity_files(root) == 0
    assert await migrate_legacy_auto_flush_state(paths, Config()) == 0
    assert await migrate_legacy_knowledge_graph_ingestion_state(paths, Config()) == 0
    await prepare_configured_conversation_storage(paths, Config())
    await migrate_startup_slack_watches(paths, Config())
    assert not reactive_trigger_db_path(paths.control_state_root).exists()
    assert not root.exists()


async def test_startup_database_connection_does_not_create_a_missing_file(tmp_path: Path) -> None:
    """A candidate may disappear after discovery, but the startup connection cannot recreate it."""
    database = tmp_path / "sessions" / "agent_a.db"
    database.parent.mkdir()
    with pytest.raises(sqlite3.OperationalError, match="unable to open database file"):
        connect_by_name(database, create=False)
    assert not database.exists()


async def test_startup_skips_unreadable_graph_ingestion_directory(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A directory scan failure warns instead of blocking startup or changing progress."""
    paths = _paths(tmp_path)
    directory = paths.storage_root / "knowledge_graph" / "ingestion"
    progress = _write(directory / "legacy.json", {"sessions": {"session": {"recheck_at": 1}}})
    before = progress.read_bytes()
    iterdir = Path.iterdir

    def deny_ingestion_scan(path: Path) -> Iterator[Path]:
        if path == directory:
            msg = "Permission denied reading ingestion directory"
            raise PermissionError(msg)
        return iterdir(path)

    monkeypatch.setattr(Path, "iterdir", deny_ingestion_scan)
    with capture_logs() as logs:
        assert await migrate_legacy_knowledge_graph_ingestion_state(paths, Config()) == 0

    [warning] = [log for log in logs if log["log_level"] == "warning"]
    assert warning["event"] == "Knowledge graph migration could not list ingestion files"
    assert warning["path"] == str(directory)
    assert progress.read_bytes() == before


async def test_storage_preparation_converges_before_loading_config(tmp_path: Path) -> None:
    """One normal preparation eagerly brings every eligible store to its current format."""
    paths = _paths(tmp_path)
    root = paths.storage_root
    assert paths.control_state_root is not None
    replay = external_trigger_replay_store(paths.control_state_root)
    assert replay.legacy_shared_file is not None
    shared = _write(replay.legacy_shared_file, {"nonces": {"scope": {"nonce": {"expires_at": 300}}}, "events": {}})
    gateway = root / "mcp_gateway" / "oauth.sqlite3"
    gateway.parent.mkdir()
    with closing(sqlite3.connect(gateway)) as db, db:
        db.execute(
            "CREATE TABLE clients (client_id TEXT PRIMARY KEY, metadata TEXT NOT NULL, expires_at REAL NOT NULL)",
        )
        db.execute("INSERT INTO clients VALUES ('registered', '{}', 1000)")
    previous = {
        "version": "mindroom-sync-continuity-v3",
        "revision": 2,
        "checkpoint": None,
        "pending_join_decrypt_fences": ["!room:localhost"],
    }
    removed = _write(root / "sync_continuity" / "removed.json", previous)
    disabled = _write(
        root / "sync_continuity" / "disabled.json",
        {**previous, "version": "mindroom-sync-continuity-v2"},
    )
    _write(root / "sync_continuity" / "broken.json", {**previous, "revision": False})
    linked_record = _write(tmp_path / "outside.json", previous)
    removed.with_name("linked.json").symlink_to(linked_record)

    def retire_mounts(_paths: RuntimePaths) -> None:
        assert shared.is_file()
        assert json.loads(removed.read_bytes()) == previous
        with closing(sqlite3.connect(gateway)) as db:
            assert db.execute("PRAGMA user_version").fetchone() == (0,)

    with patch("mindroom.orchestration.storage_preparation.retire_state_root_worker_mounts", side_effect=retire_mounts):
        await prepare_runtime_storage(paths)

    assert not shared.exists()
    assert len(list(replay.root.glob("*.json"))) == 1  # No delivery has touched the store yet.
    assert not replay.claim_nonce("scope", "nonce", now=1, ttl_seconds=300)
    with closing(sqlite3.connect(gateway)) as db:
        assert db.execute("PRAGMA user_version").fetchone() == (3,)
        assert db.execute("SELECT client_id FROM clients").fetchall() == [("registered",)]
    current = {
        "version": "mindroom-sync-continuity-v4",
        "revision": 3,
        "pending_join_decrypt_fences": ["!room:localhost"],
    }
    assert json.loads(removed.read_bytes()) == json.loads(disabled.read_bytes()) == current
    assert json.loads(linked_record.read_bytes()) == previous
    removed.with_suffix(".json.lock").unlink()
    mtimes = {path: path.stat().st_mtime_ns for path in (gateway, removed, disabled)}
    await prepare_runtime_storage(paths)
    assert not removed.with_suffix(".json.lock").exists()
    assert {path: path.stat().st_mtime_ns for path in mtimes} == mtimes


async def test_storage_preparation_converts_released_v3_gateway_selections(tmp_path: Path) -> None:
    """Selection arrays need conversion even when the gateway is disabled and SQLite already reports v3."""
    paths = _paths(tmp_path)
    gateway = GatewayOAuthStore(
        paths.storage_root,
        onboarding_max_bytes=10_000,
        max_bytes=10_000,
        user_max_bytes=10_000,
        clock=lambda: 10,
    )
    with closing(sqlite3.connect(gateway.path)) as db, db:
        assert db.execute("PRAGMA user_version").fetchone() == (3,)
        db.execute(
            "INSERT INTO gateway_selections (owner_key, requester_id, agents) VALUES (?, ?, ?)",
            ("owner", "@owner:example.org", '["demo"]'),
        )

    await prepare_runtime_storage(paths)

    with closing(sqlite3.connect(gateway.path)) as db:
        agents, charge = db.execute("SELECT agents, accounted_bytes FROM gateway_selections").fetchone()
        assert json.loads(agents) == {"demo": None}
        assert db.execute("SELECT bytes_used FROM requester_usage").fetchone() == (charge,)
        assert db.execute("PRAGMA user_version").fetchone() == (3,)
    mtime = gateway.path.stat().st_mtime_ns
    assert not migrate_existing_gateway_oauth_store(paths.storage_root)
    await prepare_runtime_storage(paths)
    assert gateway.path.stat().st_mtime_ns == mtime


async def test_pre_config_preserves_fail_closed_replay_and_skips_linked_databases(tmp_path: Path) -> None:
    """Malformed or linked state remains in place without blocking unrelated startup."""
    paths = _paths(tmp_path)
    assert paths.control_state_root is not None
    replay = external_trigger_replay_store(paths.control_state_root)
    assert replay.legacy_shared_file is not None
    malformed = {"nonces": {}, "events": {"scope": {"id": {"state": [], "expires_at": 300}}}}
    shared = _write(replay.legacy_shared_file, malformed)
    before = shared.read_bytes()
    gateway = paths.storage_root / "mcp_gateway" / "oauth.sqlite3"
    gateway.parent.mkdir()
    outside = tmp_path / "outside.sqlite3"
    with closing(sqlite3.connect(outside)) as db:
        db.execute("PRAGMA user_version = 1")
    gateway.symlink_to(outside)

    await prepare_runtime_storage(paths)

    assert shared.read_bytes() == before
    assert not replay.root.exists()
    with pytest.raises(DeliveryReplayStoreError):
        replay.claim_nonce("scope", "nonce", now=1, ttl_seconds=300)
    with closing(sqlite3.connect(outside)) as db:
        assert db.execute("PRAGMA user_version").fetchone() == (1,)
    shared.unlink()
    shared.symlink_to(_write(tmp_path / "outside.json", {"nonces": {}, "events": {}}))
    assert not replay.migrate_legacy_shared_file()
    assert shared.is_symlink()
    gateway.unlink()
    gateway.write_text("not a database", encoding="utf-8")
    await prepare_runtime_storage(paths)
    assert gateway.read_text(encoding="utf-8") == "not a database"


async def test_post_config_migrations_run_before_the_runtime_is_created(tmp_path: Path) -> None:
    """The post-config migrations finish even when their workers are disabled."""
    paths = _paths(tmp_path)
    root = paths.storage_root
    config = Config(agents={"off_": AgentConfig(display_name="Off", knowledge_graph=False)})
    assert not config.memory.auto_flush.enabled
    flush = _write(
        root / "tracking" / "memory_auto_flush.json",
        {"scopes": {"agents/off": {"session": {"marker": []}}}},
    )
    scope = graph_scope("off_", config, paths, None)
    graph = _write(
        root / "knowledge_graph" / "ingestion" / f"{scope.graph_name}.json",
        {"sessions": {"session": {"recheck_at": 1}}},
    )
    queue = _write(root / "memory_flush_state.json", {})
    manager = get_runtime_credentials_manager(paths)
    for credentials in (manager, manager.for_primary_runtime_agent_scope("off_")):
        credentials.save_credentials("spotify", {"access_token": "legacy", "default_market": "GB"})
    assert not (root / "agents").exists()

    class StartupReachedRuntimeErrorError(Exception):
        pass

    def inspect_state(**_kwargs: object) -> None:
        assert not queue.exists()
        assert json.loads(flush.read_bytes())["scopes"]["agents/off"]["session"]["seq"] is None
        assert "recheck_at" not in json.loads(graph.read_bytes())["sessions"]["session"]
        assert not list(root.rglob("*.db"))
        for credentials in (manager, manager.for_primary_runtime_agent_scope("off_")):
            assert credentials.load_credentials("spotify") == {"default_market": "GB"}
            assert credentials.get_credentials_path("spotify_oauth").with_suffix(".sqlite3").is_file()
        raise StartupReachedRuntimeErrorError

    with (
        patch("mindroom.orchestrator.load_startup_config", return_value=config),
        patch("mindroom.orchestrator._MultiAgentOrchestrator", side_effect=inspect_state),
        pytest.raises(StartupReachedRuntimeErrorError),
    ):
        await main(log_level="INFO", runtime_paths=paths, api=False)


@pytest.mark.parametrize("database", ["missing", "older-layout", "incompatible-table"])
async def test_progress_preserves_history_dependent_markers_without_a_prepared_db(
    tmp_path: Path,
    database: str,
) -> None:
    """Do not overwrite old cursors or recover session directories just to strip stale recheck times."""
    paths = _paths(tmp_path)
    root = paths.storage_root
    config = Config(agents={"off": AgentConfig(display_name="Off", knowledge_graph=False)})
    db_path = agent_session_database_path("off", config, paths, None)
    if database == "older-layout":
        store = create_session_storage("off", config, paths, None)
        with store.transaction(write=True) as db:
            db.execute(f"UPDATE {quote_identifier(store.names.log_meta)} SET version = ?", (LOG_VERSION - 1,))  # noqa: S608
    elif database == "incompatible-table":
        db_path.parent.mkdir(parents=True)
        with closing(sqlite3.connect(db_path)) as db, db:
            db.execute("CREATE TABLE off_sessions (not_a_session TEXT)")
    before = {path: path.read_bytes() for path in db_path.parent.glob("*")}
    flush_marker = {"marker": [2, "old"], "recheck_at": 1}
    graph_marker = {"markers": {"conversation": [2, "old", RUN_DONE]}, "recheck_at": 1}
    flush = _write(
        root / "tracking" / "memory_auto_flush.json",
        {
            "scopes": {
                "agents/off": {
                    "legacy": flush_marker,
                    "current": {"seq": 7, "recheck_at": 1},
                },
            },
        },
    )
    graph = _write(
        root / "knowledge_graph" / "ingestion" / f"{graph_scope('off', config, paths, None).graph_name}.json",
        {
            "sessions": {
                "legacy": graph_marker,
                "current": {"markers": {"conversation": [7, RUN_DONE]}, "recheck_at": 1},
            },
        },
    )

    assert await migrate_legacy_auto_flush_state(paths, config) == 1
    assert await migrate_legacy_knowledge_graph_ingestion_state(paths, config) == 1

    flush_entries = json.loads(flush.read_bytes())["scopes"]["agents/off"]
    graph_entries = json.loads(graph.read_bytes())["sessions"]
    assert flush_entries["legacy"] == flush_marker
    assert graph_entries["legacy"] == graph_marker
    assert flush_entries["current"]["seq"] == 7
    assert graph_entries["current"]["markers"] == {"conversation": [7, RUN_DONE]}
    assert "recheck_at" not in flush_entries["current"]
    assert "recheck_at" not in graph_entries["current"]
    assert {path: path.read_bytes() for path in db_path.parent.glob("*")} == before
    assert not list(root.rglob("sessions.incompatible-*"))


def _seed_turns(storage: ConversationStore, session_id: str, *run_ids: str, matrix: bool = True) -> None:
    agent = storage.names.storage_name
    seed_session(
        storage,
        ConversationSession(
            session_id=session_id,
            kind="agent",
            owner_id=agent,
            runs=[
                RunRecord(
                    run_id=run_id,
                    session_id=session_id,
                    agent_id=agent,
                    status=RunStatus.completed,
                    created_at=(index + 1) * 10,
                    metadata={"room_id": "!room:example.org"} if matrix else {},
                    messages=[Message(role="user", content="A question")],
                )
                for index, run_id in enumerate(run_ids)
            ],
        ),
    )


def _legacy_progress_files(paths: RuntimePaths, config: Config, agent: str, **covered_runs: str) -> tuple[Path, Path]:
    scope = graph_scope(agent, config, paths, None)
    root = paths.storage_root
    scope_key = agent_state_root_path(root, agent).relative_to(root).as_posix()
    flush = _write(
        root / "tracking" / "memory_auto_flush.json",
        {"scopes": {scope_key: {session: {"marker": [10, run_id]} for session, run_id in covered_runs.items()}}},
    )
    graph = _write(
        root / "knowledge_graph" / "ingestion" / f"{scope.graph_name}.json",
        {
            "sessions": {
                session: {"markers": {"conversation": [10, run_id, RUN_DONE]}}
                for session, run_id in covered_runs.items()
            },
        },
    )
    return flush, graph


async def test_progress_conversion_isolates_bad_message_rows_and_converts_empty_sessions(tmp_path: Path) -> None:
    """An unreadable session keeps its markers while healthy and non-Matrix sessions converge."""
    paths = _paths(tmp_path)
    config = Config(agents={"off": AgentConfig(display_name="Off", knowledge_graph=False)})
    store = create_session_storage("off", config, paths, None)
    _seed_turns(store, "broken", "broken-run")
    _seed_turns(store, "healthy", "covered", "later")
    _seed_turns(store, "empty", "api-run", matrix=False)
    with store.transaction(write=True) as db:
        db.execute(
            f"UPDATE {quote_identifier(store.names.log_messages)} SET data = ? WHERE run_id = ?",  # noqa: S608
            ('{"content":"missing role"}', "broken-run"),
        )
    with pytest.raises(KeyError, match="role"):
        matrix_turns(store, "broken")
    assert matrix_turns(store, "empty") == []
    flush, graph = _legacy_progress_files(paths, config, "off", broken="broken-run", healthy="covered", empty="old")

    with capture_logs() as logs:
        assert await migrate_legacy_auto_flush_state(paths, config) == 2
        assert await migrate_legacy_knowledge_graph_ingestion_state(paths, config) == 2

    assert [log["session_id"] for log in logs if log.get("error_type") == "KeyError"] == ["broken", "broken"]
    flush_entries = json.loads(flush.read_bytes())["scopes"]["agents/off"]
    graph_entries = json.loads(graph.read_bytes())["sessions"]
    assert flush_entries["broken"] == {"marker": [10, "broken-run"]}
    assert graph_entries["broken"] == {"markers": {"conversation": [10, "broken-run", RUN_DONE]}}
    covered_seq = matrix_turns(store, "healthy")[0].seq
    assert flush_entries["healthy"]["seq"] == covered_seq
    assert graph_entries["healthy"]["markers"]["conversation"] == [covered_seq, RUN_DONE]
    assert flush_entries["empty"]["seq"] == 0
    assert graph_entries["empty"]["markers"]["conversation"] == [0, RUN_DONE]


@pytest.mark.parametrize("has_sibling", [False, True], ids=["only-agent-db", "with-unrelated-db"])
async def test_bridge_boot_upgrades_normalized_agent_db_before_resolving_legacy_markers(
    tmp_path: Path,
    has_sibling: bool,
) -> None:
    """The startup sweep recognizes the DB's exact agent name, not just the normalized state directory name."""
    paths = _paths(tmp_path)
    config = Config(agents={"off_": AgentConfig(display_name="Off", knowledge_graph=False)})
    assert not config.memory.auto_flush.enabled
    store = create_session_storage("off_", config, paths, None)
    directory = paths.storage_root / "agents" / "off"
    assert store.path == directory / "sessions" / "off_.db"
    _seed_turns(store, "healthy", "covered", "later")
    [covered, _later] = matrix_turns(store, "healthy")
    sibling = create_agent_state_storage("other", directory) if has_sibling else None
    for database in (store,) if sibling is None else (store, sibling):
        with database.transaction(write=True) as db:
            db.execute(f"UPDATE {quote_identifier(database.names.log_meta)} SET version = 6")  # noqa: S608
    flush, graph = _legacy_progress_files(paths, config, "off_", healthy="covered")
    before = (flush.read_bytes(), graph.read_bytes())

    await prepare_runtime_storage(paths)

    with store.transaction(write=False) as db:
        assert layout_version(db, store.names) == LOG_VERSION
    if sibling is not None:
        with sibling.transaction(write=False) as db:
            assert layout_version(db, sibling.names) == 6  # Not a verified agent DB for this directory.
        assert await migrate_legacy_auto_flush_state(paths, config) == 0
        assert await migrate_legacy_knowledge_graph_ingestion_state(paths, config) == 0
        assert (flush.read_bytes(), graph.read_bytes()) == before
        return
    assert await migrate_legacy_auto_flush_state(paths, config) == 1
    assert await migrate_legacy_knowledge_graph_ingestion_state(paths, config) == 1
    assert json.loads(flush.read_bytes())["scopes"]["agents/off"]["healthy"]["seq"] == covered.seq
    assert json.loads(graph.read_bytes())["sessions"]["healthy"]["markers"]["conversation"] == [covered.seq, RUN_DONE]


@pytest.mark.parametrize("agent_order", [("off", "off_"), ("off_", "off")], ids=["active-first", "active-last"])
async def test_progress_keeps_history_markers_when_configured_agent_scopes_collide(
    tmp_path: Path,
    agent_order: tuple[str, str],
) -> None:
    """Do not choose between two logs for one progress file, even if only one agent currently uses it."""
    paths = _paths(tmp_path)
    agents = {
        "off": AgentConfig(display_name="Active", memory_backend="file", knowledge_graph=True),
        "off_": AgentConfig(display_name="Inactive", memory_backend="none", knowledge_graph=False),
    }
    config = Config(
        agents={name: agents[name] for name in agent_order},
        models={"test": ModelConfig(provider="openai", id="test-model")},
        knowledge_graph=KnowledgeGraphConfig(model="test"),
    )
    config.memory.auto_flush.enabled = True
    assert config.knowledge_graph_agents() == ["off"]
    active = create_session_storage("off", config, paths, None)
    inactive = create_session_storage("off_", config, paths, None)
    assert active.path.parent == inactive.path.parent
    assert active.path != inactive.path
    _seed_turns(active, "history", "covered", "later")
    _seed_turns(inactive, "history", "unrelated", "more-unrelated")

    flush, graph = _legacy_progress_files(paths, config, "off", history="covered")
    assert graph.stem == graph_scope("off_", config, paths, None).graph_name
    flush_payload = json.loads(flush.read_bytes())
    graph_payload = json.loads(graph.read_bytes())
    flush_payload["scopes"]["agents/off"]["independent"] = {"marker": [], "recheck_at": 1}
    graph_payload["sessions"]["history"]["markers"]["tool_results"] = [10, "unrelated", RUN_DONE]
    graph_payload["sessions"]["independent"] = {"markers": {"conversation": [7, RUN_DONE]}, "recheck_at": 1}
    _write(flush, flush_payload)
    _write(graph, graph_payload)

    with capture_logs() as logs:
        assert await migrate_legacy_auto_flush_state(paths, config) == 1
        assert await migrate_legacy_knowledge_graph_ingestion_state(paths, config) == 1

    warnings = [log for log in logs if log["log_level"] == "warning"]
    assert [log["scope"] for log in warnings] == ["agents/off", graph.stem]
    assert all(log["unresolved_count"] == 1 and log["reasons"] == {"multiple session owners": 1} for log in warnings)
    flush_entries = json.loads(flush.read_bytes())["scopes"]["agents/off"]
    graph_entries = json.loads(graph.read_bytes())["sessions"]
    assert flush_entries["history"] == flush_payload["scopes"]["agents/off"]["history"]
    assert graph_entries["history"] == graph_payload["sessions"]["history"]
    assert flush_entries["independent"]["seq"] is None
    assert graph_entries["independent"]["markers"] == {"conversation": [7, RUN_DONE]}
    assert "recheck_at" not in flush_entries["independent"]
    assert "recheck_at" not in graph_entries["independent"]


async def test_post_config_sweep_upgrades_a_released_sibling_database(tmp_path: Path) -> None:
    """Only the config-aware sweep finds a released DB whose name does not match the shared directory."""
    paths = _paths(tmp_path)
    config = Config(agents={name: AgentConfig(display_name=name) for name in ("agent_a", "alias_agent")})
    workspace = paths.storage_root / "agents" / "agent_a"
    workspace.mkdir(parents=True)
    workspace.with_name("alias_agent").symlink_to(workspace, target_is_directory=True)
    database = agent_session_database_path("alias_agent", config, paths, None)
    database.parent.mkdir()
    fixture = Path(__file__).parent / "fixtures" / "conversation_layout_3" / "agent_code.sql"
    names = TableNames("alias_agent")
    with closing(sqlite3.connect(database)) as db:
        db.executescript(fixture.read_text(encoding="utf-8").replace("code_sessions", names.sessions))
    await prepare_runtime_storage(paths)
    with closing(sqlite3.connect(database)) as db:
        assert layout_version(db, names) == 3
    await prepare_configured_conversation_storage(paths, config)
    with closing(sqlite3.connect(database)) as db:
        assert layout_version(db, names) == LOG_VERSION


@pytest.mark.parametrize("separate_session_root", [False, True])
async def test_bridge_boot_resolves_unique_cursors_in_a_symlinked_workspace(
    tmp_path: Path,
    separate_session_root: bool,
) -> None:
    """After startup, uniquely owned cursors live only in each agent's progress bucket."""
    session_root = tmp_path / "session-data"
    paths = resolve_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=tmp_path / "data",
        process_env={SESSION_STORAGE_PATH_ENV: str(session_root)} if separate_session_root else {},
    )
    config = Config(
        agents={
            "agent_a": AgentConfig(display_name="Agent A", memory_backend="file", knowledge_graph=True),
            "alias_agent": AgentConfig(display_name="Alias Agent", memory_backend="none", knowledge_graph=False),
        },
        models={"test": ModelConfig(provider="openai", id="test-model")},
        knowledge_graph=KnowledgeGraphConfig(model="test"),
    )
    assert config.knowledge_graph_agents() == ["agent_a"]
    workspace = paths.storage_root / "agents" / "agent_a"
    workspace.mkdir(parents=True)
    workspace.with_name("alias_agent").symlink_to(workspace, target_is_directory=True)
    active = create_session_storage("agent_a", config, paths, None)
    alias = create_session_storage("alias_agent", config, paths, None)
    assert active.path.parent == alias.path.parent
    assert alias.path.parent.parent == (session_root / "agents" / "agent_a" if separate_session_root else workspace)
    _seed_turns(active, "session_a", "run_a", "later_a")
    _seed_turns(alias, "session_b", "run_b", "later_b", "new_b")
    _seed_turns(alias, "wrong_time", "run_wrong_time")
    flush, graph = _legacy_progress_files(
        paths,
        config,
        "agent_a",
        session_a="run_a",
        session_b="run_b",
        absent="not-stored",
    )
    assert graph.stem == graph_scope("alias_agent", config, paths, None).graph_name
    flush_entries = json.loads(flush.read_bytes())["scopes"]["agents/agent_a"]
    graph_entries = json.loads(graph.read_bytes())["sessions"]
    flush_entries["wrong_time"] = {"marker": [11, "run_wrong_time"]}
    graph_entries["wrong_time"] = {"markers": {"conversation": [11, "run_wrong_time", RUN_DONE]}}
    graph_entries["session_b"]["markers"]["tool_results"] = [20, "later_b", RUN_DONE]
    graph_entries["session_a"]["markers"]["tool_results"] = []
    _write(flush, {"scopes": {"agents/agent_a": flush_entries}})
    _write(graph, {"sessions": graph_entries})

    class ReachedRuntimeError(Exception):
        pass

    def inspect_state(**_kwargs: object) -> None:
        with alias.transaction(write=False) as db:
            assert layout_version(db, alias.names) == LOG_VERSION
        current_flush = json.loads(flush.read_bytes())["scopes"]["agents/agent_a"]
        current_graph = json.loads(graph.read_bytes())["sessions"]
        alias_flush = json.loads(flush.read_bytes())["scopes"]["agents/alias_agent"]
        alias_graph_path = graph.with_name(f"{graph_scope('alias_agent', config, paths, None).progress_key}.json")
        alias_graph = json.loads(alias_graph_path.read_bytes())["sessions"]
        assert "session_b" not in current_flush
        assert "session_b" not in current_graph
        for session, owner, flush_state, graph_state in (
            ("session_a", active, current_flush, current_graph),
            ("session_b", alias, alias_flush, alias_graph),
        ):
            turns = matrix_turns(owner, session)
            assert flush_state[session]["seq"] == turns[0].seq
            assert graph_state[session]["markers"]["conversation"] == [turns[0].seq, RUN_DONE]
        assert alias_graph["session_b"]["markers"]["tool_results"] == [
            matrix_turns(alias, "session_b")[1].seq,
            RUN_DONE,
        ]
        for session in ("absent", "wrong_time"):
            assert current_flush[session] == flush_entries[session]
            assert current_graph[session] == graph_entries[session]
        raise ReachedRuntimeError

    with (
        patch("mindroom.orchestrator.load_startup_config", return_value=config),
        patch("mindroom.orchestrator._MultiAgentOrchestrator", side_effect=inspect_state),
        patch("mindroom.memory.legacy_auto_flush.matrix_turns", wraps=matrix_turns) as flush_turns,
        patch("mindroom.knowledge_graph.legacy_ingestion.matrix_turns", wraps=matrix_turns) as graph_turns,
        pytest.raises(ReachedRuntimeError),
    ):
        await main(log_level="INFO", runtime_paths=paths, api=False)

    for loaded in (flush_turns, graph_turns):
        assert [(call.args[0].path, call.args[1]) for call in loaded.call_args_list] == [
            (active.path, "session_a"),
            (alias.path, "session_b"),
        ]


@pytest.mark.parametrize("sibling", ["missing", "unprepared", "corrupt", "linked", "nonregular", "unconfigured"])
async def test_shared_cursor_search_requires_every_candidate_to_open(
    tmp_path: Path,
    sibling: str,
) -> None:
    """Only a genuinely absent DB counts as a clean candidate; a failed probe never implies unique ownership."""
    paths = _paths(tmp_path)
    config = Config(agents={name: AgentConfig(display_name=name) for name in ("agent_a", "agent_a_")})
    active = create_session_storage("agent_a", config, paths, None)
    candidate = agent_session_database_path("agent_a_", config, paths, None)
    assert candidate.parent == active.path.parent
    _seed_turns(active, "history", "covered")
    _seed_turns(active, "mixed_logs", "mixed_first")
    flush, graph = _legacy_progress_files(paths, config, "agent_a", history="covered")
    flush_legacy = json.loads(flush.read_bytes())["scopes"]["agents/agent_a"]["history"]
    graph_legacy = json.loads(graph.read_bytes())["sessions"]["history"]
    graph_entries = {
        "history": graph_legacy,
        "mixed_logs": {
            "markers": {"conversation": [10, "mixed_first", RUN_DONE], "tool_results": [10, "other", RUN_DONE]},
        },
        "empty": {"recheck_at": 1},
    }
    _write(graph, {"sessions": graph_entries})
    if sibling == "unprepared":
        candidate.touch()
    elif sibling == "corrupt":
        candidate.write_bytes(b"not SQLite")
    elif sibling == "linked":
        candidate.symlink_to(tmp_path / "not-present.db")
    elif sibling == "nonregular":
        candidate.mkdir()
    elif sibling == "unconfigured":
        candidate.with_name("removed_agent.db").touch()

    with capture_logs() as logs:
        assert await migrate_legacy_auto_flush_state(paths, config) == int(sibling == "missing")
        assert await migrate_legacy_knowledge_graph_ingestion_state(paths, config) == 1 + int(sibling == "missing")

    current_graph = json.loads(graph.read_bytes())["sessions"]
    assert "recheck_at" not in current_graph["empty"]
    assert current_graph["mixed_logs"] == graph_entries["mixed_logs"]
    current_flush = json.loads(flush.read_bytes())["scopes"]["agents/agent_a"]
    if sibling == "missing":
        assert "marker" not in current_flush["history"]
        assert not candidate.exists()
    else:
        assert current_flush["history"] == flush_legacy
        assert current_graph["history"] == graph_legacy
        summaries = [log for log in logs if log["event"] == "Shared legacy cursors left unresolved"]
        assert [log["reasons"] for log in summaries] == [
            {"incomplete candidate set": 1},
            {"incomplete candidate set": 2},
        ]


async def test_progress_does_not_guess_the_owner_when_a_removed_agents_database_remains(tmp_path: Path) -> None:
    """Two on-disk databases still make the legacy cursor ambiguous after one owner is removed from config."""
    paths = _paths(tmp_path)
    config = Config(agents={name: AgentConfig(display_name=name) for name in ("demo", "demo_")})
    active = create_session_storage("demo", config, paths, None)
    removed = create_session_storage("demo_", config, paths, None)
    assert active.path.parent == removed.path.parent
    assert active.path != removed.path
    _seed_turns(active, "history", "unrelated")
    _seed_turns(removed, "history", "covered", "later")
    flush, graph = _legacy_progress_files(paths, config, "demo_", history="covered")
    before = {path: path.read_bytes() for path in (flush, graph)}
    del config.agents["demo_"]

    with capture_logs() as logs:
        assert await migrate_legacy_auto_flush_state(paths, config) == 0
        assert await migrate_legacy_knowledge_graph_ingestion_state(paths, config) == 0

    warnings = [log for log in logs if log["log_level"] == "warning"]
    assert [log["event"] for log in warnings] == [
        "Memory auto-flush migration could not read the session database",
        "Knowledge graph migration could not read the session database",
    ]
    assert all("Ambiguous conversation database" in log["error"] for log in warnings)
    assert {path: path.read_bytes() for path in (flush, graph)} == before

    del config.agents["demo"]
    assert await migrate_legacy_auto_flush_state(paths, config) == 0  # The removed-agent fallback is also ambiguous.
    assert flush.read_bytes() == before[flush]


@pytest.mark.parametrize("bad_timestamp", [math.nan, 10**400], ids=["nan", "overflowing-int"])
async def test_journal_bind_imports_removed_and_disabled_agents_before_bots_start(
    tmp_path: Path,
    bad_timestamp: float,
) -> None:
    """Journal binding imports disabled and removed agents, skipping malformed rows."""
    paths = _paths(tmp_path)
    root = paths.storage_root
    config = Config(agents={"disabled": AgentConfig(display_name="Disabled")})
    record = {"anchor_event_id": "$event", "source_event_ids": ["$event"], "completed": True, "timestamp": 1}
    payload = {"schema_version": 1, "records": {"$event": record}}
    invalid = {**record, "anchor_event_id": "$bad-time", "source_event_ids": ["$bad-time"], "timestamp": bad_timestamp}
    files = [
        _write(
            root / "tracking" / "removed_responded.json",
            {**payload, "records": {"$event": record, "$bad-time": invalid}},
        ),
        _write(root / "tracking" / "disabled_responded.json", payload),
    ]
    broken = files[0].with_name("corrupt_responded.json")
    broken.write_text("{", encoding="utf-8")
    linked = files[0].with_name("linked_responded.json")
    linked.symlink_to(_write(tmp_path / "outside.json", payload))
    runtime = _MultiAgentOrchestrator(runtime_paths=paths, config=config)
    try:
        await runtime._bind_event_journal()
        journal = runtime.event_journal_store()
        assert not runtime.agent_bots
        for file in files:
            assert not file.exists()
            assert file.with_suffix(".json.imported").exists()
            name = file.name.removesuffix("_responded.json")
            assert await journal.turn_records(name).read(turn_rows.is_answered, "$event")
        assert await journal.turn_records("removed").read(turn_rows.get_turn_record, "$bad-time") is None
        assert not await journal.turn_records("linked").read(turn_rows.is_answered, "$event")
        assert linked.is_symlink()
        assert broken.exists()
        assert await import_all_legacy_ledger_files(journal, storage_path=root) == 0
    finally:
        await runtime.stop()


async def test_startup_adopts_attachments_without_loading_current_records(tmp_path: Path) -> None:
    """Reuse the lazy loader's verified copy and deletion rules; current and linked records are not loaded."""
    paths = _paths(tmp_path)
    root = paths.storage_root
    source = tmp_path / "source.md"
    source.write_bytes(b"Attachment content")
    attachments = root / "attachments"
    legacy = {
        "kind": "file",
        "local_path": str(source),
        "content_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
    }
    good = _write(attachments / "good.json", legacy)
    bad = _write(attachments / "bad.json", {**legacy, "content_sha256": "wrong"})
    current = _write(attachments / "current.json", {**legacy, "local_path": str(root / "incoming_media" / "current")})
    broken = attachments / "broken.json"
    broken.write_text("{", encoding="utf-8")
    outside = _write(tmp_path / "outside.json", legacy)
    (attachments / "linked.json").symlink_to(outside)

    with patch("mindroom.attachments.storage.load_attachment", wraps=load_attachment) as load:
        await prepare_runtime_storage(paths)
    assert {call.args[1] for call in load.call_args_list} == {"good", "bad", "broken"}
    retained = Path(json.loads(good.read_bytes())["local_path"])
    assert retained.parent == root / "incoming_media"
    assert retained.read_bytes() == source.read_bytes()
    assert not bad.exists()
    assert broken.read_bytes() == b"{"
    assert json.loads(outside.read_bytes()) == legacy
    mtimes = [path.stat().st_mtime_ns for path in (good, current, outside)]
    await prepare_runtime_storage(paths)
    assert [path.stat().st_mtime_ns for path in (good, current, outside)] == mtimes


async def test_startup_converts_docker_worker_disk_records_without_a_daemon(tmp_path: Path) -> None:
    """Adopt verified keys only, keeping the mounted file inert and an existing control record authoritative."""
    paths = _paths(tmp_path)
    root = paths.storage_root
    worker_a = "v1:default:unscoped:agent_a"
    worker_b = "v1:default:unscoped:agent_b"
    worker_c = "v1:default:unscoped:agent_c"
    control = root / "workers" / ".mindroom-worker-control"
    mounted = {"worker_key": worker_a, "status": "running", "worker_id": "untrusted", "container_name": "untrusted"}
    legacy = _write(worker_root_path(root, worker_a) / "metadata" / "worker.json", mounted)
    _write(worker_root_path(root, worker_b) / "metadata" / "worker.json", mounted)
    _write(worker_root_path(root, worker_c) / "metadata" / "worker.json", {"worker_key": worker_c, "status": "failed"})
    current = {"worker_key": worker_c, "status": "idle", "startup_count": 7}
    old_control = _write(control / worker_dir_name(worker_c) / "metadata" / "worker.json", {**current, "host_port": 9})
    adopted = control / worker_dir_name(worker_a) / "metadata" / "worker.json"

    with patch("mindroom.workers.backends.docker._load_docker_client_and_errors", side_effect=AssertionError):
        await prepare_runtime_storage(paths)
        fresh = json.loads(adopted.read_bytes())
        assert (fresh["worker_key"], fresh["status"], fresh["startup_count"]) == (worker_a, "idle", 0)
        assert fresh["worker_id"] == fresh["container_name"] != "untrusted"
        assert json.loads(legacy.read_bytes()) == mounted
        assert json.loads(old_control.read_bytes()) == current
        assert not (control / worker_dir_name(worker_b)).exists()
        mtimes = [path.stat().st_mtime_ns for path in (adopted, old_control)]
        await prepare_runtime_storage(paths)
        assert [path.stat().st_mtime_ns for path in (adopted, old_control)] == mtimes


async def test_post_config_adopts_local_git_and_slack_without_starting_their_services(tmp_path: Path) -> None:
    """Network setup is neither needed nor attempted to resume Git adoption or commit Slack watches."""
    paths = _paths(tmp_path)
    assert paths.control_state_root is not None
    worktree = tmp_path / "checkout"
    worktree.mkdir()
    git_dir = knowledge_git_dir(paths.storage_root, worktree)
    staging = git_dir.with_name(git_dir.name + ".adopting")
    staging.mkdir(parents=True)
    (staging / "HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")
    (worktree / "doc.md").write_text("Keep the checkout", encoding="utf-8")
    config = Config(
        knowledge_bases={
            "docs": KnowledgeBaseConfig(
                path=str(worktree),
                git=KnowledgeGitConfig(repo_url="https://example.org/unreachable.git"),
            ),
        },
    )
    watch = {
        "room_id": "!room:example.org",
        "owner_id": "@owner:example.org",
        "agent_name": "agent_a",
        "team_id": "T01234567",
        "slack_user_id": "U01234567",
        "mentions": True,
    }
    watches = _write(paths.control_state_root / "slack" / "watches.json", {"watches": {"example": watch}})

    class ReachedRuntimeError(Exception):
        pass

    def inspect_state(**_kwargs: object) -> None:
        assert (git_dir / "HEAD").read_text(encoding="utf-8") == "ref: refs/heads/main\n"
        assert not staging.exists()
        assert (worktree / "doc.md").read_text(encoding="utf-8") == "Keep the checkout"
        assert not watches.exists()
        assert json.loads(watches.with_name("watches.json.migrated").read_bytes()) == {"watches": {"example": watch}}
        assert ReactiveTriggerStore(paths).get_trigger("slack_watch_example") is not None
        raise ReachedRuntimeError

    with (
        patch("mindroom.orchestrator.load_startup_config", return_value=config),
        patch("mindroom.orchestrator._MultiAgentOrchestrator", side_effect=inspect_state),
        patch("mindroom.knowledge.git_source.GitKnowledgeSource._run_git", side_effect=AssertionError),
        pytest.raises(ReachedRuntimeError),
    ):
        await main(log_level="INFO", runtime_paths=paths, api=False)
