"""A bridge boot upgrades legacy files without needing their feature or agent to start."""

from __future__ import annotations

import asyncio
import builtins
import errno
import hashlib
import inspect
import io
import json
import math
import os
import sqlite3
import stat
from contextlib import closing
from dataclasses import replace
from functools import partial
from io import StringIO
from pathlib import Path
from typing import TYPE_CHECKING
from unittest.mock import DEFAULT, AsyncMock, Mock, patch
from urllib.parse import unquote, urlsplit

import pytest
from structlog.testing import capture_logs

from mindroom import requester_identity, runtime_resolution
from mindroom.agent_activity.store import ActivityStore
from mindroom.attachments.storage import (
    _recover_attachment_record,
    load_attachment,
    migrate_legacy_attachments,
    register_local_attachment,
)
from mindroom.config.agent import AgentConfig, AgentPrivateConfig, TeamConfig
from mindroom.config.database import StoreDatabaseConfig
from mindroom.config.knowledge import KnowledgeBaseConfig, KnowledgeGitConfig
from mindroom.config.knowledge_graph import KnowledgeGraphConfig
from mindroom.config.main import Config
from mindroom.config.memory import MemoryAutoFlushConfig, MemoryConfig
from mindroom.config.models import ModelConfig
from mindroom.constants import matrix_state_file, resolve_runtime_paths
from mindroom.credentials.manager import (
    CredentialsManager,
    _reset_credentials_manager_cache,
    get_runtime_credentials_manager,
)
from mindroom.database_runtime import clear_pinned_database_settings, pin_database_settings
from mindroom.delivery_replay import DeliveryReplayStoreError
from mindroom.event_journal import turn_rows
from mindroom.event_journal.legacy_ledger import import_all_legacy_ledger_files
from mindroom.external_triggers.store import external_trigger_replay_store
from mindroom.history.session_context import create_scope_session_storage, scope_session_database_path
from mindroom.history.session_runs import matrix_turns
from mindroom.history.types import HistoryScope
from mindroom.knowledge.indexing_config import knowledge_git_dir
from mindroom.knowledge_graph.episodes import RUN_DONE
from mindroom.knowledge_graph.ingestion import (
    KnowledgeGraphIngestionWorker,
    migrate_legacy_knowledge_graph_ingestion_state,
)
from mindroom.knowledge_graph.scope import graph_scope
from mindroom.knowledge_graph.store import GraphStore
from mindroom.llm.messages import Message
from mindroom.llm.runs import RunRecord, RunStatus
from mindroom.matrix.state import MatrixState
from mindroom.mcp_gateway.store import GatewayOAuthStore, migrate_existing_gateway_oauth_store
from mindroom.memory.auto_flush import _FlushPlan, _MemoryAutoFlushWorker, migrate_legacy_auto_flush_state
from mindroom.oauth.spotify import migrate_legacy_spotify_credentials
from mindroom.orchestration.storage_preparation import prepare_configured_storage, prepare_runtime_storage
from mindroom.orchestrator import _MultiAgentOrchestrator, main
from mindroom.private_storage import private_instance_identity_store
from mindroom.private_storage.private_instance_identity_store import (
    is_recorded_private_instance,
    private_instance_record_path,
)
from mindroom.reactive_triggers.store import ReactiveTriggerStore, reactive_trigger_db_path
from mindroom.requester_identity import agent_instances, discover_agent_instances, is_private_instance_requester_id
from mindroom.runtime_resolution import resolve_agent_storage
from mindroom.session_storage import agent_storage, legacy_agno3_conversion
from mindroom.session_storage import store as store_module
from mindroom.session_storage.agent_storage import (
    agent_session_database_path,
    create_agent_state_storage,
    create_session_storage,
    create_state_storage,
    prepare_configured_conversation_storage,
)
from mindroom.session_storage.preflight import session_storage_preflight
from mindroom.session_storage.schema import (
    LOG_VERSION,
    TableNames,
    create_log_schema,
    index_name,
    layout_version,
    quote_identifier,
)
from mindroom.session_storage.store import connect_conversation_database, open_prepared_conversation_store
from mindroom.session_storage.types import ConversationSession
from mindroom.slack.legacy_watch_migration import migrate_startup_slack_watches
from mindroom.storage_format import finalize_storage_format
from mindroom.tool_system.worker_routing import (
    build_requester_execution_identity,
    worker_dir_name,
    worker_root_path,
)
from mindroom.usage.storage import SYSTEM_USAGE_OWNER, SYSTEM_USAGE_STORAGE_NAME
from tests.agent_activity.helpers import action
from tests.matrix_state_helpers import save_matrix_state
from tests.support.postgres import postgres_schema_target
from tests.support.sessions import seed_session

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator
    from typing import IO

    from mindroom.constants import RuntimePaths
    from mindroom.session_storage.store import ConversationStore
    from mindroom.tool_system.worker_routing import ToolExecutionIdentity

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
    assert await migrate_legacy_auto_flush_state(paths, Config()) == 0
    assert await migrate_legacy_knowledge_graph_ingestion_state(paths, Config()) == 0
    await prepare_configured_conversation_storage(paths, Config())
    await migrate_startup_slack_watches(paths, Config())
    assert not reactive_trigger_db_path(paths.control_state_root).exists()
    assert not root.exists()


async def test_sqlite_startup_prepares_an_existing_database_once(tmp_path: Path) -> None:
    """Both sweeps share only startup successes; the next boot and a normal open still check the DB."""
    paths = _paths(tmp_path)
    config = Config(agents={name: AgentConfig(display_name=name) for name in ("first", "late")})
    finalize_storage_format(paths)
    first = agent_session_database_path("first", config, paths, None)
    names = TableNames("first")
    index = index_name(names.log_messages, "run_id", "message_id")
    first.parent.mkdir(parents=True)
    with closing(connect_conversation_database(first)) as db:
        create_log_schema(db, names, HistoryScope(kind="agent", scope_id="first"))
        db.execute(f"DROP INDEX {quote_identifier(index)}")

    with patch.object(
        legacy_agno3_conversion,
        "connect_conversation_database",
        wraps=connect_conversation_database,
    ) as opened:
        completed: set[Path] = set()
        assert not await prepare_runtime_storage(paths, completed_conversations=completed)
        late = create_session_storage("late", config, paths, None)
        assert not await prepare_configured_storage(paths, config, completed_conversations=completed)
        assert [call.args[0] for call in opened.call_args_list] == [first, late.path]
        assert not await prepare_configured_storage(paths, config, completed_conversations=set())
        assert [call.args[0] for call in opened.call_args_list][2:] == [first, late.path]

    with patch.object(
        agent_storage,
        "session_storage_preflight",
        wraps=session_storage_preflight,
    ) as preflight:
        assert create_session_storage("first", config, paths, None).path == first
        preflight.assert_called_once()
    with closing(connect_conversation_database(first)) as db:
        assert db.execute("SELECT 1 FROM sqlite_master WHERE name = ?", (index,)).fetchone() == (1,)


async def test_startup_database_connection_does_not_create_a_missing_file(tmp_path: Path) -> None:
    """A candidate may disappear after discovery, but the startup connection cannot recreate it."""
    database = tmp_path / "sessions" / "agent_a.db"
    database.parent.mkdir()
    with pytest.raises(sqlite3.OperationalError, match="unable to open database file"):
        connect_conversation_database(database, create=False)
    assert not database.exists()


@pytest.mark.parametrize("vanishes", [False, True])
async def test_read_only_database_open_treats_a_file_disappearing_after_stat_as_missing(
    tmp_path: Path,
    vanishes: bool,
) -> None:
    """A real SQLite error is not suppressed if the file still exists."""
    database = tmp_path / "agent_a.db"
    database.write_bytes(b"\x00" * 100)

    def connect(*_args: object, **_kwargs: object) -> None:
        if vanishes:
            database.unlink()
        msg = "unable to open database file"
        raise sqlite3.OperationalError(msg)

    with patch("mindroom.session_storage.store.sqlite3.connect", side_effect=connect):
        if vanishes:
            assert open_prepared_conversation_store(database) is None
        else:
            with pytest.raises(sqlite3.OperationalError, match="unable to open database file"):
                open_prepared_conversation_store(database)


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

    def retire_mounts(_paths: RuntimePaths) -> None:
        assert shared.is_file()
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
    gateway_mtime = gateway.stat().st_mtime_ns
    await prepare_runtime_storage(paths)
    assert gateway.stat().st_mtime_ns == gateway_mtime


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

    class StartupReachedRuntimeError(Exception):
        pass

    def inspect_state(**_kwargs: object) -> None:
        assert not queue.exists()
        assert not (root / "tracking" / "storage_format.json").exists()  # Journal binding is still pending.
        assert json.loads(flush.read_bytes())["scopes"]["agents/off"]["session"]["seq"] is None
        assert "recheck_at" not in json.loads(graph.read_bytes())["sessions"]["session"]
        assert not list(root.rglob("*.db"))
        for credentials in (manager, manager.for_primary_runtime_agent_scope("off_")):
            assert credentials.load_credentials("spotify") == {"default_market": "GB"}
            assert credentials.get_credentials_path("spotify_oauth").with_suffix(".sqlite3").is_file()
        raise StartupReachedRuntimeError

    with (
        patch("mindroom.orchestrator.load_startup_config", return_value=config),
        patch("mindroom.orchestrator._MultiAgentOrchestrator", side_effect=inspect_state),
        pytest.raises(StartupReachedRuntimeError),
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


@pytest.mark.parametrize(
    "permission_error",
    [
        pytest.param("chmod", marks=pytest.mark.skipif(os.geteuid() == 0, reason="root ignores directory permissions")),
        "simulated",
    ],
)
async def test_startup_converts_private_graph_cursor_despite_unreadable_os_noise(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    permission_error: str,
) -> None:
    """An unreadable lost+found must not hide an owned instance from configured startup."""
    paths = _paths(tmp_path)
    config = Config(
        agents={"pal": AgentConfig(display_name="Pal", knowledge_graph=True, private=AgentPrivateConfig(per="user"))},
        models={"graph": ModelConfig(provider="openai", id="test-model")},
        knowledge_graph=KnowledgeGraphConfig(model="graph"),
    )
    identity = build_requester_execution_identity(
        agent_name="pal",
        runtime_paths=paths,
        requester_id="@alice:example.org",
    )
    store = create_session_storage("pal", config, paths, identity)  # Also records the owner.
    _seed_turns(store, "history", "covered", "later")
    [covered, _later] = matrix_turns(store, "history")
    scope = graph_scope("pal", config, paths, identity)
    progress = _write(
        paths.storage_root / "knowledge_graph" / "ingestion" / f"{scope.graph_name}.json",
        {"sessions": {"history": {"markers": {"conversation": [10, "covered", RUN_DONE]}}}},
    )
    noise = paths.storage_root / "private_instances" / "lost+found"
    noise.mkdir(parents=True)
    if permission_error == "simulated":
        iterdir = Path.iterdir

        def deny_noise_scan(path: Path) -> Iterator[Path]:
            if path == noise:
                raise PermissionError(errno.EACCES, os.strerror(errno.EACCES), path)
            return iterdir(path)

        monkeypatch.setattr(Path, "iterdir", deny_noise_scan)
    else:
        noise.chmod(0o000)

    try:
        pre = await prepare_runtime_storage(paths)
        post = await prepare_configured_storage(paths, config)
        cursor = json.loads(progress.read_bytes())["sessions"]["history"]["markers"]["conversation"]
        [volume] = finalize_storage_format(paths, blockers=(*pre, *post))
    finally:
        if permission_error == "chmod":
            noise.chmod(0o700)

    assert (pre, post) == ((), ())
    assert (cursor, volume.format_version) == ([covered.seq, RUN_DONE], 2)
    assert json.loads(volume.stamp_path.read_bytes())["format_version"] == 2


def _deny_private_listing(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    iterdir = Path.iterdir

    def list_scope(path: Path) -> Iterator[Path]:
        if path in {root / "private_instances", root / "agent_state/private_instances"}:
            raise PermissionError(errno.EACCES, os.strerror(errno.EACCES), path)
        return iterdir(path)

    monkeypatch.setattr(Path, "iterdir", list_scope)


def _deny_owner_record(owner: Path) -> Callable[..., object | None]:
    load = private_instance_identity_store.load_private_instance_record_payload

    def deny_owner(path: Path, *, dir_fd_root: Path | None = None) -> object | None:
        if dir_fd_root is not None and dir_fd_root / path == owner:
            raise PermissionError(errno.EACCES, os.strerror(errno.EACCES), owner)
        return load(path, dir_fd_root=dir_fd_root)

    return deny_owner


def _private_discovery_failure(
    monkeypatch: pytest.MonkeyPatch,
    failure: str,
    root: Path,
    state_root: Path,
    owner: Path,
) -> None:
    alias = state_root.with_name("pal")
    lstat = Path.lstat

    def stat_owner(path: Path) -> os.stat_result:
        if path == alias:
            raise PermissionError(errno.EACCES, os.strerror(errno.EACCES), path)
        return lstat(path)

    if failure == "listing":
        _deny_private_listing(root, monkeypatch)
    elif failure == "owner_io":
        monkeypatch.setattr(
            private_instance_identity_store,
            "load_private_instance_record_payload",
            _deny_owner_record(owner),
        )
    elif failure == "alias_io":
        alias.mkdir()
        monkeypatch.setattr(Path, "lstat", stat_owner)
    elif failure == "second_read_io":

        def verify_with_io_failure(base: Path, key: str, requester: str, *, strict: bool) -> bool:
            assert strict
            if requester == "@bob:example.org":
                return is_recorded_private_instance(base, key, requester, strict=strict)
            with patch.object(
                private_instance_identity_store,
                "load_private_instance_record_payload",
                _deny_owner_record(owner),
            ):
                return is_recorded_private_instance(base, key, requester, strict=strict)

        monkeypatch.setattr(runtime_resolution, "is_recorded_private_instance", verify_with_io_failure)
    elif failure == "missing":
        owner.unlink()
    else:
        owner.write_text("{", encoding="utf-8")


@pytest.mark.parametrize("failure", ["listing", "owner_io", "second_read_io", "missing", "invalid", "alias_io"])
async def test_private_cursor_discovery_blocks_only_on_io(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    failure: str,
) -> None:
    """Both migrators require verified owners and must distinguish an absent owner from I/O failure."""
    paths = _paths(tmp_path)
    root = paths.storage_root
    name = "pal_"  # The private state path uses the exact name, not the normalized "pal".
    config = Config(
        agents={name: AgentConfig(display_name="Pal", private=AgentPrivateConfig(per="user", root="notes"))},
    )
    identity = build_requester_execution_identity(agent_name=name, runtime_paths=paths, requester_id="@li:example.org")
    store = create_session_storage(name, config, paths, identity)
    _seed_turns(store, "history", "covered", "later")
    state_root = store.path.parent.parent
    owner = private_instance_record_path(
        root,
        root / resolve_agent_storage(name, config, paths, identity).scope_path.parent,
    )
    assert owner.is_file()
    scope_key = resolve_agent_storage(name, config, paths, identity).scope_path.as_posix()
    graph_name = graph_scope(name, config, paths, identity).graph_name
    flush = _write(
        root / "tracking" / "memory_auto_flush.json",
        {"scopes": {scope_key: {"history": {"marker": [10, "covered"]}}}},
    )
    graph = _write(
        root / "knowledge_graph" / "ingestion" / f"{graph_name}.json",
        {"sessions": {"history": {"markers": {"conversation": [10, "covered", RUN_DONE]}}}},
    )
    before = (flush.read_bytes(), graph.read_bytes())
    # Localized failures must still let a healthy sibling convert in the same boot.
    bob_graph = None
    if failure in {"owner_io", "second_read_io"}:
        bob = replace(identity, requester_id="@bob:example.org")
        sibling = create_session_storage(name, config, paths, bob)
        _seed_turns(sibling, "history", "covered", "later")
        bob_graph = graph.with_name(f"{graph_scope(name, config, paths, bob).graph_name}.json")
        bob_graph.write_bytes(before[1])
    _private_discovery_failure(monkeypatch, failure, root, state_root, owner)

    assert ((name, "@li:example.org") in agent_instances(config, paths, [name])) is (
        failure in {"second_read_io", "alias_io"}
    )
    blockers = await prepare_configured_storage(paths, config)
    [volume] = finalize_storage_format(paths, blockers=blockers)
    retryable = failure in {"listing", "owner_io", "second_read_io"}
    assert [b.partition(":")[0] for b in blockers] == (["auto_flush", "knowledge_graph"] if retryable else [])
    assert volume.stamp_path.exists() is not retryable
    if failure == "alias_io":
        assert json.loads(flush.read_bytes())["scopes"][scope_key]["history"]["seq"] == 1
        assert json.loads(graph.read_bytes())["sessions"]["history"]["markers"]["conversation"] == [1, RUN_DONE]
    else:
        assert (flush.read_bytes(), graph.read_bytes()) == before
    if bob_graph is not None:
        assert json.loads(bob_graph.read_bytes())["sessions"]["history"]["markers"]["conversation"] == [1, RUN_DONE]


async def test_retired_private_flush_cursor_does_not_block_on_listing_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Only a canonical private history key naming a configured agent needs strict discovery."""
    paths = _paths(tmp_path)
    root = paths.storage_root
    private = AgentConfig(display_name="Private", private=AgentPrivateConfig(per="user"))
    config = Config(agents={"pal": private, "removed": private})
    identity = build_requester_execution_identity(
        agent_name="removed",
        runtime_paths=paths,
        requester_id="@li:example.org",
    )
    store = create_session_storage("removed", config, paths, identity)
    key = store.path.parent.parent.relative_to(root / "agent_state").as_posix()
    del config.agents["removed"]
    flush = _write(
        root / "tracking" / "memory_auto_flush.json",
        {
            "scopes": {
                scope: {"history": {"marker": [10, "covered"]}}
                for scope in (key, f"{key}/pal", "private_instances//pal", "private_instances/../pal")
            },
        },
    )
    before = flush.read_bytes()
    _deny_private_listing(root, monkeypatch)

    blockers = await prepare_configured_storage(paths, config)
    [volume] = finalize_storage_format(paths, blockers=blockers)
    assert not blockers
    assert volume.stamp_path.exists()
    assert flush.read_bytes() == before


def _legacy_progress_files(
    paths: RuntimePaths,
    config: Config,
    agent: str,
    *,
    identity: ToolExecutionIdentity | None = None,
    **covered_runs: str,
) -> tuple[Path, Path]:
    scope = graph_scope(agent, config, paths, identity)
    root = paths.storage_root
    scope_key = resolve_agent_storage(agent, config, paths, identity).scope_path.as_posix()
    flush = root / "tracking" / "memory_auto_flush.json"
    scopes = json.loads(flush.read_bytes())["scopes"] if flush.exists() else {}
    scopes[scope_key] = {session: {"marker": [10, run_id]} for session, run_id in covered_runs.items()}
    _write(flush, {"scopes": scopes})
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


@pytest.mark.parametrize(
    ("failure", "private_history"),
    [("matrix-io", False), ("matrix-io", True), ("matrix-yaml", True), ("identity", True), ("worker-key", True)],
)
async def test_unverifiable_private_requester_does_not_abort_shared_progress_migration(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    failure: str,
    private_history: bool,
) -> None:
    """An identity read failure affects only progress whose owner requires that proof."""
    paths = _paths(tmp_path)
    config = Config(
        agents={
            "shared": AgentConfig(display_name="Shared"),
            "pal": AgentConfig(display_name="Pal", private=AgentPrivateConfig(per="user")),
        },
    )
    alice = build_requester_execution_identity(agent_name="pal", runtime_paths=paths, requester_id="@alice:example.org")
    private = create_session_storage("pal", config, paths, alice)
    shared = create_session_storage("shared", config, paths, None)
    _seed_turns(shared, "history", "covered", "later")
    flush, graph = _legacy_progress_files(paths, config, "shared", history="covered")
    key = private.path.parent.parent.relative_to(paths.storage_root / "agent_state").as_posix()
    if private_history:
        _seed_turns(private, "history", "covered", "later")
        _, private_graph = _legacy_progress_files(paths, config, "pal", identity=alice, history="covered")
        private_before = private_graph.read_bytes()

    assert agent_instances(config, paths, ["pal"]) == [("pal", "@alice:example.org")]
    if failure.startswith("matrix-"):
        _fail_matrix_state_read(paths, monkeypatch, malformed=failure == "matrix-yaml")
    else:
        target = "build_requester_execution_identity" if failure == "identity" else "resolve_worker_key"
        monkeypatch.setattr(runtime_resolution, target, Mock(side_effect=RuntimeError("cannot resolve private owner")))
    if failure == "matrix-io" and private_history:
        with pytest.raises(PermissionError, match="cannot read Matrix state") as raised:
            agent_instances(config, paths, ["pal"])
        listing = discover_agent_instances(config, paths, ["shared", "pal"])
        assert listing.instances == [("shared", None)]
        assert listing.incomplete_agents == {"pal"}
        assert listing.uncertain_scopes == {("pal", paths.storage_root / key.rpartition("/")[0])}
        assert [str(exc) for exc in listing.errors] == [str(raised.value)]
    blockers = await prepare_configured_storage(paths, config)
    volume = finalize_storage_format(paths, blockers=blockers)[0]

    assert [b.partition(":")[0] for b in blockers] == (["auto_flush", "knowledge_graph"] if private_history else [])
    assert volume.stamp_path.exists() is not private_history
    flush_scopes = json.loads(flush.read_bytes())["scopes"]
    assert flush_scopes["agents/shared"]["history"]["seq"] == 1
    assert json.loads(graph.read_bytes())["sessions"]["history"]["markers"]["conversation"] == [1, RUN_DONE]
    if private_history:
        assert flush_scopes[key]["history"] == {"marker": [10, "covered"]}
        assert private_graph.read_bytes() == private_before


def _fail_matrix_state_read(paths: RuntimePaths, monkeypatch: pytest.MonkeyPatch, *, malformed: bool) -> None:
    # This also invalidates the cached read from when the owner was materialized and the file did not exist.
    save_matrix_state(MatrixState(), paths)
    state_path = matrix_state_file(paths)
    real_open = Path.open

    def open_with_failed_state_read(
        path: Path,
        mode: str = "r",
        buffering: int = -1,
        encoding: str | None = None,
        errors: str | None = None,
        newline: str | None = None,
    ) -> IO[bytes] | IO[str]:
        if path == state_path:
            if malformed:
                return StringIO("accounts: [\n")
            raise PermissionError(errno.EACCES, "cannot read Matrix state", path)
        return real_open(path, mode, buffering, encoding, errors, newline)

    monkeypatch.setattr(Path, "open", open_with_failed_state_read)


@pytest.mark.parametrize("failure", ["owner_io", "routing_io"])
async def test_only_healthy_private_cursor_converts_and_stamps_despite_sibling_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    failure: str,
) -> None:
    """Alice's localized failure does not prevent either reader from migrating Bob's cursor."""
    paths = _paths(tmp_path)
    config = Config(agents={"pal": AgentConfig(display_name="Pal", private=AgentPrivateConfig(per="user"))})
    alice = build_requester_execution_identity(agent_name="pal", runtime_paths=paths, requester_id="@alice:example.org")
    create_session_storage("pal", config, paths, alice)
    alice_scope = paths.storage_root / resolve_agent_storage("pal", config, paths, alice).scope_path.parent
    bob = replace(alice, requester_id="@bob:example.org")
    storage = create_session_storage("pal", config, paths, bob)
    _seed_turns(storage, "history", "covered", "later")
    flush, graph = _legacy_progress_files(paths, config, "pal", identity=bob, history="covered")
    key = storage.path.parents[1].relative_to(paths.storage_root / "agent_state").as_posix()

    if failure == "owner_io":
        owner = private_instance_record_path(paths.storage_root, alice_scope)
        _private_discovery_failure(monkeypatch, "owner_io", paths.storage_root, alice_scope / "pal", owner)
    else:

        def check_route(requester: str, config: Config, paths: RuntimePaths) -> bool:
            if requester == "@alice:example.org":
                raise PermissionError(errno.EACCES, "cannot verify Alice's route")
            return is_private_instance_requester_id(requester, config, paths)

        monkeypatch.setattr(requester_identity, "is_private_instance_requester_id", check_route)
    listing = discover_agent_instances(config, paths, ["pal"])
    assert listing.instances == [("pal", "@bob:example.org")]
    assert listing.incomplete_agents == {"pal"}
    assert listing.uncertain_scopes == {("pal", alice_scope)}
    blockers = await prepare_configured_storage(paths, config)

    assert not blockers
    assert finalize_storage_format(paths, blockers=blockers)[0].stamp_path.exists()
    assert json.loads(flush.read_bytes())["scopes"][key]["history"]["seq"] == 1
    assert json.loads(graph.read_bytes())["sessions"]["history"]["markers"]["conversation"] == [1, RUN_DONE]


@pytest.mark.parametrize("malformed", [False, True])
async def test_flush_reports_owner_resolution_errors_but_not_malformed_progress(
    tmp_path: Path,
    malformed: bool,
) -> None:
    """A decoder's ValueError and an ownership proof's ValueError must not be treated alike."""
    paths = _paths(tmp_path)
    config = Config(agents={"off": AgentConfig(display_name="Off")})
    flush, _ = _legacy_progress_files(paths, config, "off", history="covered")
    if malformed:
        flush.write_text("{", encoding="utf-8")
    before = flush.read_bytes()
    blockers: list[str] = []
    with patch(
        "mindroom.memory.legacy_auto_flush.configured_progress_databases",
        side_effect=ValueError("unavailable"),
    ):
        assert await migrate_legacy_auto_flush_state(paths, config, blockers=blockers) == 0
    assert blockers == ([] if malformed else [f"auto_flush: could not migrate {flush}"])
    assert flush.read_bytes() == before


@pytest.mark.parametrize("uncertain", [None, "namespace", "scope", "shared-root"])
async def test_shared_cursor_blocks_only_if_ownership_is_uncertain(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    uncertain: str | None,
) -> None:
    """A resolved shared link is not sufficient proof when it can hide an unreadable private owner."""
    paths = _paths(tmp_path)
    root = paths.storage_root
    config = Config(
        agents={
            "pal": AgentConfig(display_name="Pal", private=AgentPrivateConfig(per="user")),
            "shared": AgentConfig(display_name="Shared"),
        },
    )
    scope_dir = root / "private_instances" / "unreadable-scope"
    store = create_session_storage("shared", config, paths, None)
    _seed_turns(store, "history", "covered", "later")
    flush, graph = _legacy_progress_files(paths, config, "shared", history="covered")
    key = store.path.parent.parent.relative_to(root / "agent_state").as_posix()
    before = (flush.read_bytes(), graph.read_bytes())
    if uncertain in {"namespace", "scope"}:
        scope_dir.mkdir(parents=True)
        state_root = store.path.parents[1]
        state_root.symlink_to(state_root.rename(scope_dir / "pal"), target_is_directory=True)
    if uncertain == "scope":
        iterdir = Path.iterdir

        def deny_scope(path: Path) -> Iterator[Path]:
            if path == scope_dir:
                raise PermissionError(errno.EACCES, "cannot list private scope", path)
            return iterdir(path)

        monkeypatch.setattr(Path, "iterdir", deny_scope)
    elif uncertain == "shared-root":
        config.agents["unresolved"] = AgentConfig(display_name="Unresolved")
        loop = root / "agent_state/agents/unresolved"
        loop.symlink_to(loop)
    else:
        (root / "private_instances").mkdir(exist_ok=True)
        _deny_private_listing(root, monkeypatch)

    blockers = await prepare_configured_storage(paths, config)
    [volume] = finalize_storage_format(paths, blockers=blockers)
    progress_blockers = [b.partition(":")[0] for b in blockers if b.startswith(("auto_flush:", "knowledge_graph:"))]
    assert progress_blockers == (["auto_flush", "knowledge_graph"] if uncertain else [])
    assert volume.stamp_path.exists() is (uncertain is None)
    if uncertain:
        assert (flush.read_bytes(), graph.read_bytes()) == before
    else:
        assert json.loads(flush.read_bytes())["scopes"][key]["history"]["seq"] == 1
        assert json.loads(graph.read_bytes())["sessions"]["history"]["markers"]["conversation"] == [1, RUN_DONE]


@pytest.mark.parametrize("failure", ["relocated-path", "missing-meta-row", "invalid-version", "empty-db"])
async def test_unusable_session_database_blocks_only_its_own_progress(tmp_path: Path, failure: str) -> None:
    """A refused session path or damaged metadata does not freeze other owners' cursors."""
    paths = resolve_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=tmp_path / "data",
        process_env={"MINDROOM_SESSION_STORAGE_PATH": str(tmp_path / "session-volume")},
    )
    config = Config(
        agents={
            "broken": AgentConfig(display_name="Broken"),
            "healthy": AgentConfig(display_name="Healthy"),
        },
    )
    broken = create_session_storage("broken", config, paths, None)
    healthy = create_session_storage("healthy", config, paths, None)
    for storage in (broken, healthy):
        _seed_turns(storage, "history", "covered", "later")
    flush, broken_graph = _legacy_progress_files(paths, config, "broken", history="covered")
    _, healthy_graph = _legacy_progress_files(paths, config, "healthy", history="covered")
    broken_before = broken_graph.read_bytes()
    flush_blocker = "could not open the session database"
    graph_blocker = "could not read the session database"
    if failure == "relocated-path":
        broken_root = broken.path.parents[1]
        outside = broken_root.rename(tmp_path / "outside-session-volume")
        broken_root.symlink_to(outside, target_is_directory=True)
        flush_blocker = "cannot verify the session database owner"
        graph_blocker = flush_blocker
    elif failure == "empty-db":
        broken.path.write_bytes(b"")
    else:
        with broken.transaction(write=True) as connection:
            if failure == "missing-meta-row":
                connection.execute("DELETE FROM broken_sessions_log_meta WHERE id = 1")
            else:
                connection.execute("UPDATE broken_sessions_log_meta SET version = 'invalid' WHERE id = 1")

    blockers = await prepare_configured_storage(paths, config)

    scopes = json.loads(flush.read_bytes())["scopes"]
    assert scopes["agents/healthy"]["history"]["seq"] == 1
    assert json.loads(healthy_graph.read_bytes())["sessions"]["history"]["markers"]["conversation"] == [1, RUN_DONE]
    assert scopes["agents/broken"]["history"] == {"marker": [10, "covered"]}
    assert broken_graph.read_bytes() == broken_before
    assert [b for b in blockers if b.startswith(("auto_flush:", "knowledge_graph:"))] == [
        f"auto_flush: {flush_blocker} for agents/broken",
        f"knowledge_graph: {graph_blocker} for {broken_graph.stem}",
    ]
    primary, session = finalize_storage_format(paths, blockers=blockers)
    assert not primary.stamp_path.exists()
    assert not session.stamp_path.exists()


async def test_unreadable_private_graph_progress_blocks_on_listing_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A failed private listing may conceal the owner of an unreadable progress file."""
    paths = _paths(tmp_path)
    config = Config(agents={"pal": AgentConfig(display_name="Pal", private=AgentPrivateConfig(per="user"))})
    identity = build_requester_execution_identity(agent_name="pal", runtime_paths=paths, requester_id="@li:example.org")
    create_session_storage("pal", config, paths, identity)
    graph_name = graph_scope("pal", config, paths, identity).graph_name
    graph = _write(
        paths.storage_root / "knowledge_graph" / "ingestion" / f"{graph_name}.json",
        {"sessions": {"history": {"markers": {"conversation": [10, "covered", RUN_DONE]}}}},
    )
    lstat = Path.lstat

    def deny_graph_read(path: Path) -> os.stat_result:
        if path == graph:
            raise PermissionError(errno.EACCES, os.strerror(errno.EACCES), path)
        return lstat(path)

    _deny_private_listing(paths.storage_root, monkeypatch)
    monkeypatch.setattr(Path, "lstat", deny_graph_read)

    blockers = await prepare_configured_storage(paths, config)
    [volume] = finalize_storage_format(paths, blockers=blockers)
    assert blockers == (f"knowledge_graph: could not read {graph}",)
    assert not volume.stamp_path.exists()


async def test_unrelated_private_owner_io_does_not_block_retired_shared_cursor(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An owner read error cannot affect cursors from a different state root."""
    paths = _paths(tmp_path)
    config = Config(
        agents={
            "pal": AgentConfig(display_name="Pal", private=AgentPrivateConfig(per="user", root="notes")),
            "removed": AgentConfig(display_name="Removed"),
        },
    )
    identity = build_requester_execution_identity(agent_name="pal", runtime_paths=paths, requester_id="@li:example.org")
    create_session_storage("pal", config, paths, identity)
    owner = private_instance_record_path(
        paths.storage_root,
        paths.storage_root / resolve_agent_storage("pal", config, paths, identity).scope_path.parent,
    )
    assert owner.is_file()
    flush, graph = _legacy_progress_files(paths, config, "removed", history="covered")
    del config.agents["removed"]
    before = (flush.read_bytes(), graph.read_bytes())
    deny_owner = Mock(wraps=_deny_owner_record(owner))
    monkeypatch.setattr(private_instance_identity_store, "load_private_instance_record_payload", deny_owner)
    blockers = await prepare_configured_storage(paths, config)
    [volume] = finalize_storage_format(paths, blockers=blockers)
    deny_owner.assert_any_call(owner.relative_to(paths.storage_root), dir_fd_root=paths.storage_root)
    assert not blockers
    assert volume.stamp_path.exists()
    assert (flush.read_bytes(), graph.read_bytes()) == before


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
    directory = paths.storage_root / "agent_state" / "agents" / "off"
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


@pytest.mark.parametrize("agent_order", [("agent_a", "agent_a_"), ("agent_a_", "agent_a")])
async def test_startup_keeps_history_markers_when_configured_agents_share_a_workspace(
    tmp_path: Path,
    agent_order: tuple[str, str],
) -> None:
    """Never assume the only existing DB's cursor can be reused by an agent that has not replied yet."""
    paths = _paths(tmp_path)
    agents = {
        "agent_a": AgentConfig(display_name="Agent A", memory_backend="none", knowledge_graph=False),
        "agent_a_": AgentConfig(display_name="agent_a_", memory_backend="file", knowledge_graph=True),
    }
    config = Config(
        agents={name: agents[name] for name in agent_order},
        models={"test": ModelConfig(provider="openai", id="test-model")},
        knowledge_graph=KnowledgeGraphConfig(model="test"),
    )
    config.memory.auto_flush.enabled = True
    owner = create_session_storage("agent_a", config, paths, None)
    _seed_turns(owner, "history", "covered", "later")
    peer_db = agent_session_database_path("agent_a_", config, paths, None)
    assert owner.path.parent == peer_db.parent
    assert not peer_db.exists()

    flush, graph = _legacy_progress_files(paths, config, "agent_a", history="covered", second="older")
    assert graph.stem == graph_scope("agent_a_", config, paths, None).graph_name
    flush_payload = json.loads(flush.read_bytes())
    graph_payload = json.loads(graph.read_bytes())
    flush_payload["scopes"]["agents/agent_a"]["empty"] = {"marker": []}
    flush_payload["scopes"]["agents/agent_a"]["current"] = {"seq": 7, "recheck_at": 1}
    graph_payload["sessions"]["empty"] = {"markers": {}, "recheck_at": 1}
    graph_payload["sessions"]["current"] = {"markers": {"conversation": [7, RUN_DONE]}, "recheck_at": 1}
    _write(flush, flush_payload)
    _write(graph, graph_payload)

    class ReachedRuntimeError(Exception):
        pass

    with (
        patch("mindroom.orchestrator.setup_logging"),
        patch("mindroom.orchestrator.load_startup_config", return_value=config),
        patch("mindroom.orchestrator._MultiAgentOrchestrator", side_effect=ReachedRuntimeError),
        patch.object(agent_storage, "open_prepared_conversation_store", side_effect=AssertionError),
        pytest.raises(ReachedRuntimeError),
    ):
        await main(log_level="INFO", runtime_paths=paths, api=False)

    flush_entries = json.loads(flush.read_bytes())["scopes"]["agents/agent_a"]
    graph_entries = json.loads(graph.read_bytes())["sessions"]
    for session in ("history", "second"):
        assert flush_entries[session] == flush_payload["scopes"]["agents/agent_a"][session]
        assert graph_entries[session] == graph_payload["sessions"][session]
    assert flush_entries["empty"]["seq"] is None
    assert "marker" not in flush_entries["empty"]
    assert flush_entries["current"]["seq"] == 7
    assert "recheck_at" not in flush_entries["current"]
    assert graph_entries["empty"]["markers"] == {}
    assert "recheck_at" not in graph_entries["empty"]
    assert graph_entries["current"]["markers"] == {"conversation": [7, RUN_DONE]}
    assert "recheck_at" not in graph_entries["current"]
    assert not peer_db.exists()

    blockers = await prepare_configured_storage(paths, config)
    assert f"knowledge_graph: cannot verify the session database owner for {graph.stem}" in blockers
    [volume] = finalize_storage_format(paths, blockers=blockers)
    assert not volume.stamp_path.exists()


@pytest.mark.parametrize(
    ("fixture_path", "before"),
    [
        ("conversation_layout_3/agent_code.sql", 3),
        ("legacy_agno3/storage/agent_code.sql", None),
    ],
)
async def test_post_config_sweep_upgrades_a_database_discovered_after_pre_config(
    tmp_path: Path,
    fixture_path: str,
    before: int | None,
) -> None:
    """The configured pass handles a known store that was absent at pre-config discovery."""
    paths = _paths(tmp_path)
    config = Config(agents={"alias_agent": AgentConfig(display_name="alias_agent")})
    await prepare_runtime_storage(paths)
    database = agent_session_database_path("alias_agent", config, paths, None)
    database.parent.mkdir(parents=True)
    fixture = Path(__file__).parent / "fixtures" / fixture_path
    names = TableNames("alias_agent")
    with closing(sqlite3.connect(database)) as db:
        db.executescript(fixture.read_text(encoding="utf-8").replace("code_sessions", names.sessions))
    with closing(sqlite3.connect(database)) as db:
        assert layout_version(db, names) == before
    await prepare_configured_conversation_storage(paths, config)
    with closing(sqlite3.connect(database)) as db:
        assert layout_version(db, names) == LOG_VERSION


@pytest.mark.parametrize("inaccessible", [False, True])
async def test_post_config_sweep_upgrades_an_empty_configured_team_database(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    inaccessible: bool,
) -> None:
    """Config supplies the owner absent from an empty pre-v4 database, without initializing a missing store."""
    paths = _paths(tmp_path)
    config = Config(
        agents={"helper": AgentConfig(display_name="Helper")},
        teams={name: TeamConfig(display_name=name, role="Help", agents=["helper"]) for name in ("crew", "fresh")},
    )
    scope = HistoryScope(kind="team", scope_id="crew")
    names = TableNames.of_team(scope)
    database = scope_session_database_path(scope=scope, config=config, runtime_paths=paths, execution_identity=None)
    missing = scope_session_database_path(
        scope=HistoryScope(kind="team", scope_id="fresh"),
        config=config,
        runtime_paths=paths,
        execution_identity=None,
    )
    database.parent.mkdir(parents=True)
    fixture = Path(__file__).parent / "fixtures" / "conversation_layout_3" / "team_crew.sql"
    with closing(sqlite3.connect(database)) as db, db:
        db.executescript(fixture.read_text(encoding="utf-8"))
        db.execute("PRAGMA foreign_keys = ON")
        db.execute(f"DELETE FROM {quote_identifier(names.sessions)}")  # noqa: S608
    if inaccessible:
        lstat = Path.lstat

        def deny_sessions(path: Path) -> os.stat_result:
            if path in {database, database.parent}:
                raise PermissionError(errno.EACCES, "cannot access sessions", path)
            return lstat(path)

        with monkeypatch.context() as denied:
            denied.setattr(Path, "lstat", deny_sessions)
            completed: set[Path] = set()
            pre = await prepare_runtime_storage(paths, completed_conversations=completed)
            post = await prepare_configured_storage(paths, config, completed_conversations=completed)
            assert any(blocker.startswith("conversation_storage: skipped") for blocker in pre)
            assert "conversation_storage: skipped team crew: PermissionError" in post
            [status] = finalize_storage_format(paths, blockers=(*pre, *post))
            assert not status.stamp_path.exists()
    completed: set[Path] = set()
    await prepare_runtime_storage(paths, completed_conversations=completed)
    with closing(sqlite3.connect(database)) as db:
        assert layout_version(db, names) == 3

    blockers = await prepare_configured_storage(paths, config, completed_conversations=completed)
    assert not blockers
    assert finalize_storage_format(paths, blockers=blockers)[0].status == "current"

    with closing(sqlite3.connect(database)) as db:
        assert layout_version(db, names) == LOG_VERSION
        assert db.execute(f"SELECT owner_kind, owner_id FROM {quote_identifier(names.log_meta)}").fetchone() == (  # noqa: S608
            "team",
            "crew",
        )
    assert not missing.exists()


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
        "auto_flush: could not open the session database for agents/demo",
        f"knowledge_graph: could not read the session database for {graph.stem}",
    ]
    assert all("Ambiguous conversation database" in log["error"] for log in warnings)
    assert {path: path.read_bytes() for path in (flush, graph)} == before

    del config.agents["demo"]
    blockers: list[str] = []
    assert await migrate_legacy_auto_flush_state(paths, config, blockers=blockers) == 0
    assert not blockers  # The retired fallback is ambiguous but need not hold the stamp.
    assert flush.read_bytes() == before[flush]


async def test_directory_at_legacy_database_path_withholds_stamp(tmp_path: Path) -> None:
    """A malformed database blocks the stamp even without cursors that would try to read it."""
    paths = _paths(tmp_path)
    config = Config(agents={"demo": AgentConfig(display_name="Demo")})
    relative = Path("agents/demo/sessions/demo.db")
    (paths.storage_root / relative).mkdir(parents=True)

    pre = await prepare_runtime_storage(paths)
    post = await prepare_configured_storage(paths, config)
    [volume] = finalize_storage_format(paths, blockers=(*pre, *post))

    database = paths.storage_root / "agent_state" / relative
    assert database.is_dir()
    assert not volume.stamp_path.exists()
    assert pre == (f"conversation_storage: skipped {database}",)
    assert post == ("conversation_storage: skipped agent demo: ValueError",)


@pytest.mark.parametrize("link_sessions", [False, True], ids=["database-file", "sessions-directory"])
async def test_linked_legacy_database_on_separate_volume_withholds_both_stamps(
    tmp_path: Path,
    link_sessions: bool,
) -> None:
    """Do not certify an unconverted linked database even when there are no progress cursors."""
    paths = resolve_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=tmp_path / "data",
        process_env={"MINDROOM_SESSION_STORAGE_PATH": str(tmp_path / "session-volume")},
    )
    config = Config(agents={"code": AgentConfig(display_name="Code")})
    database = agent_session_database_path("code", config, paths, None)
    link = database.parent if link_sessions else database
    link.parent.mkdir(parents=True)
    outside = tmp_path / "outside"
    outside.mkdir()
    target = outside / database.name
    fixture = Path(__file__).parent / "fixtures" / "legacy_agno3" / "storage" / "agent_code.sql"
    with closing(sqlite3.connect(target)) as db:
        db.executescript(fixture.read_text(encoding="utf-8"))
    before = target.read_bytes()
    link.symlink_to(outside if link_sessions else target, target_is_directory=link_sessions)

    pre = await prepare_runtime_storage(paths)
    post = await prepare_configured_storage(paths, config)
    primary, session = finalize_storage_format(paths, blockers=(*pre, *post))

    assert not primary.stamp_path.exists()
    assert not session.stamp_path.exists()
    assert pre == (f"conversation_storage: skipped {database}",)
    assert post == ("conversation_storage: skipped agent code: ValueError",)
    assert link.is_symlink()
    assert target.read_bytes() == before
    assert list(outside.iterdir()) == [target]


@pytest.mark.parametrize("is_link", [False, True], ids=["database-directory", "database-link"])
async def test_malformed_normalized_sibling_database_withholds_stamp(tmp_path: Path, is_link: bool) -> None:
    """The directory sweep must report a malformed store even if its name differs from its directory's."""
    paths = _paths(tmp_path)
    sessions = paths.storage_root / "agent_state" / "agents" / "demo" / "sessions"
    sessions.mkdir(parents=True)
    (sessions / "unrelated.db").mkdir()
    db = sessions / "demo_.db"
    if is_link:
        db.symlink_to(tmp_path / "absent.db")
    else:
        db.mkdir()

    blockers = await prepare_runtime_storage(paths)

    assert blockers == (f"conversation_storage: skipped {db}",)
    assert not finalize_storage_format(paths, blockers=blockers)[0].stamp_path.exists()


@pytest.mark.parametrize(
    "refusal",
    ["database-directory", "sessions-file", "database-link", "sessions-link", "reopen", "sessions-stat"],
)
async def test_refused_live_database_preserves_both_cursors_and_withholds_stamp(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    refusal: str,
) -> None:
    """An unreadable active store blocks progress migration at the initial probe or the per-session reopen."""
    paths = _paths(tmp_path)
    config = Config(agents={"demo": AgentConfig(display_name="Demo")})
    storage = create_session_storage("demo", config, paths, None)
    _seed_turns(storage, "history", "covered", "later")
    db = storage.path
    flush, graph = _legacy_progress_files(paths, config, "demo", history="covered")
    before = (flush.read_bytes(), graph.read_bytes())
    if refusal == "database-directory":
        db.unlink()
        db.mkdir()
    elif refusal == "sessions-file":
        db.parent.rename(tmp_path / "moved")
        db.parent.touch()
    elif refusal in {"database-link", "sessions-link"}:
        link = db if refusal == "database-link" else db.parent
        moved = link.rename(tmp_path / "moved")
        link.symlink_to(moved, target_is_directory=refusal == "sessions-link")
    elif refusal == "reopen":
        # Each migration first opens a regular DB, then the per-session reopen finds a non-regular file.
        refusal_error = ValueError("Refusing to open non-regular conversation database")
        connect = Mock(
            wraps=store_module.connect_read_only_conversation_database,
            side_effect=[DEFAULT, refusal_error] * 2,
        )
        monkeypatch.setattr(store_module, "connect_read_only_conversation_database", connect)
    else:
        lstat = Path.lstat

        def deny_sessions_stat(path: Path) -> os.stat_result:
            if path == db.parent:
                raise PermissionError(errno.EACCES, "cannot stat sessions directory", path)
            return lstat(path)

        monkeypatch.setattr(Path, "lstat", deny_sessions_stat)

    blockers = await prepare_configured_storage(paths, config)
    assert [b.partition(":")[0] for b in blockers if b.startswith(("auto_flush:", "knowledge_graph:"))] == [
        "auto_flush",
        "knowledge_graph",
    ]
    assert not finalize_storage_format(paths, blockers=blockers)[0].stamp_path.exists()
    assert (flush.read_bytes(), graph.read_bytes()) == before


async def test_live_graph_cursor_blocks_on_ambiguous_db_without_auto_flush_progress(tmp_path: Path) -> None:
    """Even with no flush cursor to migrate, the live graph cursor must withhold the stamp."""
    paths = _paths(tmp_path)
    config = Config(agents={name: AgentConfig(display_name=name) for name in ("demo", "demo_")})
    create_session_storage("demo", config, paths, None)
    create_session_storage("demo_", config, paths, None)
    flush, graph = _legacy_progress_files(paths, config, "demo_", history="covered")
    flush.unlink()
    del config.agents["demo_"]
    before = graph.read_bytes()

    assert not await prepare_runtime_storage(paths)
    blockers = await prepare_configured_storage(paths, config)
    [volume] = finalize_storage_format(paths, blockers=blockers)
    assert blockers == (f"knowledge_graph: could not read the session database for {graph.stem}",)
    assert not volume.stamp_path.exists()
    assert graph.read_bytes() == before


def _write_background_legacy_progress(paths: RuntimePaths, config: Config) -> tuple[Path, Path]:
    """Write released progress with the fields the runtime workers still read."""
    flush, graph = _legacy_progress_files(paths, config, "demo", history="covered")

    cursor = {"updated_at": 0, "failures": 0, "failing_since": 0, "retry_at": 0, "recheck_at": 0}
    flush_state, graph_state = (json.loads(path.read_bytes()) for path in (flush, graph))
    flush_state.update(started_at=0, agents={"demo": 0})
    flush_state["scopes"]["agents/demo"]["history"].update(cursor)
    graph_state["started_at"] = 0
    graph_state["sessions"]["history"].update(cursor, bad_outputs=0, failing_piece=[])
    _write(flush, flush_state)
    _write(graph, graph_state)
    return flush, graph


@pytest.mark.parametrize("removed_owner", [True, False], ids=["sibling-db", "configured-owner"])
async def test_background_passes_preserve_ambiguous_legacy_cursors_across_restarts(
    tmp_path: Path,
    removed_owner: bool,
) -> None:
    """A runtime pass can advance a fresh cursor but must not make the next boot stamp v1."""
    paths = _paths(tmp_path)
    config = Config(
        agents={
            "demo": AgentConfig(display_name="Demo", knowledge_graph=True),
            "demo_": AgentConfig(display_name="Old", memory_backend="none", knowledge_graph=False),
        },
        models={"graph": ModelConfig(provider="openai", id="test-model")},
        knowledge_graph=KnowledgeGraphConfig(model="graph"),
        memory=MemoryConfig(backend="file", auto_flush=MemoryAutoFlushConfig(enabled=True)),
    )
    active = create_session_storage("demo", config, paths, None)
    _seed_turns(active, "history", "a-surviving-turn")
    if removed_owner:
        _seed_turns(create_session_storage("demo_", config, paths, None), "history", "covered", "later")
        del config.agents["demo_"]
    flush, graph = _write_background_legacy_progress(paths, config)
    flush_state, graph_state = (json.loads(path.read_bytes()) for path in (flush, graph))
    # Compare the serialized legacy entries, not the files the fresh session should update.
    legacy_flush = json.dumps({"history": flush_state["scopes"]["agents/demo"]["history"]})[1:-1].encode()
    legacy_graph = json.dumps({"history": graph_state["sessions"]["history"]})[1:-1].encode()

    async def assert_blocked_boot() -> None:
        assert not await prepare_runtime_storage(paths)
        blockers = await prepare_configured_storage(paths, config)
        [volume] = finalize_storage_format(paths, blockers=blockers)
        assert blockers == (
            (
                "auto_flush: could not open the session database for agents/demo",
                f"knowledge_graph: could not read the session database for {graph.stem}",
            )
            if removed_owner
            else (
                "auto_flush: cannot verify the session database owner for agents/demo",
                f"knowledge_graph: cannot verify the session database owner for {graph.stem}",
            )
        )
        assert not volume.stamp_path.exists()
        assert legacy_flush in flush.read_bytes()
        assert legacy_graph in graph.read_bytes()

    await assert_blocked_boot()
    _seed_turns(active, "fresh", "fresh-turn")
    now = max(updated_at for _, updated_at in active.list_updated_sessions(since=0)) + 300
    redacted = AsyncMock(return_value=frozenset())
    plan = _FlushPlan.build(config)
    flush_worker = _MemoryAutoFlushWorker(
        paths,
        redacted,
        lambda: plan,
        logging_config_provider=lambda: config,
        clock=lambda: now,
    )
    graph_worker = KnowledgeGraphIngestionWorker(paths, lambda: config, Mock(spec=GraphStore), redacted)
    with (
        patch("mindroom.memory.auto_flush._extract_memory_summary", return_value=None) as extract,
        patch("mindroom.knowledge_graph.ingestion.record_knowledge_graph_failure") as graph_failure,
    ):
        try:
            await flush_worker._run_cycle()
        finally:
            flush_worker._unsubscribe()
        assert await graph_worker._ingest_graph(config, graph_scope("demo", config, paths, None), now=now)
    await assert_blocked_boot()
    extract.assert_awaited_once()
    assert (active.path.parent / "demo_.db").exists() is removed_owner
    [fresh] = matrix_turns(active, "fresh")
    assert json.loads(flush.read_bytes())["scopes"]["agents/demo"]["fresh"]["seq"] == fresh.seq
    assert json.loads(graph.read_bytes())["sessions"]["fresh"]["markers"]["conversation"] == [fresh.seq, RUN_DONE]
    graph_failure.assert_called_once_with(None)

    if removed_owner:
        (active.path.parent / "demo_.db").unlink()
    else:
        del config.agents["demo_"]
    blockers = await prepare_configured_storage(paths, config)
    assert not blockers
    assert finalize_storage_format(paths, blockers=blockers)[0].stamp_path.exists()
    assert json.loads(flush.read_bytes())["scopes"]["agents/demo"]["history"]["seq"] == 1
    assert json.loads(graph.read_bytes())["sessions"]["history"]["markers"]["conversation"] == [1, RUN_DONE]


async def test_postgres_workers_leave_ambiguous_sqlite_progress_for_startup(
    tmp_path: Path,
    postgres_journal_url: str,
) -> None:
    """The same session ID can advance in PostgreSQL without claiming a retained SQLite cursor."""
    target = postgres_schema_target(postgres_journal_url, prefix="legacy_progress")
    paths = replace(_paths(tmp_path), env_file_values={"MINDROOM_DATABASE_URL": target.database_url})
    config = Config(
        agents={
            "demo": AgentConfig(display_name="Demo", knowledge_graph=True),
            "demo_": AgentConfig(display_name="Other", memory_backend="none", knowledge_graph=False),
        },
        models={"default": ModelConfig(provider="openai", id="test")},
        memory=MemoryConfig(backend="file", auto_flush=MemoryAutoFlushConfig(enabled=True)),
        knowledge_graph=KnowledgeGraphConfig(model="default"),
    )
    sqlite = create_session_storage("demo", config, paths, None)
    _seed_turns(sqlite, "history", "covered", "later")
    create_session_storage("demo_", config, paths, None)
    flush, graph = _write_background_legacy_progress(paths, config)
    legacy_flush = json.loads(flush.read_bytes())["scopes"]["agents/demo"]
    legacy_graph = json.loads(graph.read_bytes())["sessions"]

    config.session_storage = StoreDatabaseConfig(backend="postgres", postgres_schema=target.schema)
    postgres = create_session_storage("demo", config, paths, None)
    namespace = postgres.sequence_namespace
    assert namespace is not None
    _seed_turns(postgres, "history", "postgres-turn")
    now = max(updated_at for _, updated_at in postgres.list_updated_sessions(since=0)) + 300
    redacted = AsyncMock(return_value=frozenset())
    plan = _FlushPlan.build(config)
    flush_worker = _MemoryAutoFlushWorker(
        paths,
        redacted,
        lambda: plan,
        logging_config_provider=lambda: config,
        clock=lambda: now,
    )
    graph_worker = KnowledgeGraphIngestionWorker(paths, lambda: config, Mock(spec=GraphStore), redacted)
    with patch("mindroom.memory.auto_flush._extract_memory_summary", return_value=None) as extract:
        try:
            await flush_worker._run_cycle()
        finally:
            flush_worker._unsubscribe()
        assert await graph_worker._ingest_graph(config, graph_scope("demo", config, paths, None), now=now)
    extract.assert_awaited_once()

    flush_scopes = json.loads(flush.read_bytes())["scopes"]
    assert flush_scopes["agents/demo"] == legacy_flush
    assert flush_scopes[f"{namespace}/agents/demo"]["history"]["seq"] == 1
    graph_state = json.loads(graph.read_bytes())
    assert graph_state["sessions"] == legacy_graph
    assert graph_state["postgres_sessions"][namespace]["history"]["markers"]["conversation"] == [1, RUN_DONE]
    blockers = await prepare_configured_storage(paths, config)
    assert blockers == (
        f"auto_flush: start with session_storage.backend=sqlite to convert {flush}",
        f"knowledge_graph: start with session_storage.backend=sqlite to convert {graph}",
    )
    assert not finalize_storage_format(paths, blockers=blockers)[0].stamp_path.exists()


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
    malformed = {
        "broken": b"{",
        "invalid_utf8": b"\xff",
        "array_kind": json.dumps({**legacy, "kind": []}).encode(),
        "object_kind": json.dumps({**legacy, "kind": {}}).encode(),
    }
    for name, data in malformed.items():
        (attachments / f"{name}.json").write_bytes(data)
    outside = _write(tmp_path / "outside.json", legacy)
    (attachments / "linked.json").symlink_to(outside)

    with patch("mindroom.attachments.storage._recover_attachment_record", wraps=_recover_attachment_record) as recover:
        assert not await prepare_runtime_storage(paths)
    assert {call.args[1] for call in recover.call_args_list} == {"good", "bad"}
    retained = Path(json.loads(good.read_bytes())["local_path"])
    assert retained.parent == root / "incoming_media"
    assert retained.read_bytes() == source.read_bytes()
    assert not bad.exists()
    for name, data in malformed.items():
        assert (attachments / f"{name}.json").read_bytes() == data
    assert json.loads(outside.read_bytes()) == legacy
    mtimes = [path.stat().st_mtime_ns for path in (good, current, outside)]
    _attachment_receipt(root).unlink()
    await prepare_runtime_storage(paths)
    assert [path.stat().st_mtime_ns for path in (good, current, outside)] == mtimes


def _attachment_receipt(root: Path) -> Path:
    return root / "tracking" / "attachment_records_checked.json"


def _legacy_attachment(tmp_path: Path, root: Path, name: str) -> Path:
    source = tmp_path / f"{name}.md"
    source.write_bytes(name.encode())
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    return _write(
        root / "attachments" / f"{name}.json",
        {"kind": "file", "local_path": str(source), "content_sha256": digest},
    )


def _retained_in(metadata: Path) -> Path:
    return Path(json.loads(metadata.read_bytes())["local_path"]).parent


def _seed_retained_sqlite_stores(paths: RuntimePaths, config: Config) -> set[Path]:
    system = create_state_storage(
        SYSTEM_USAGE_STORAGE_NAME,
        paths.storage_root / SYSTEM_USAGE_STORAGE_NAME,
        SYSTEM_USAGE_OWNER,
    )
    databases = {system.path}
    scopes = [HistoryScope(kind="agent", scope_id=name) for name in config.agents]
    scopes.extend(HistoryScope(kind="team", scope_id=name) for name in config.teams)
    for scope in scopes:
        store = create_scope_session_storage(scope=scope, config=config, runtime_paths=paths, execution_identity=None)
        seed_session(store, ConversationSession(session_id="retained", kind=scope.kind, owner_id=scope.scope_id))
        databases.add(store.path)
    return databases


def _assert_indexed_activity_cleanups(db: sqlite3.Connection, statements: list[str]) -> None:
    # Explain the real migration SQL, including its bound parameters, captured during initialization.
    cleanups = [sql for sql in statements if sql.lstrip().startswith("UPDATE agent_actions")]
    assert cleanups
    for sql in cleanups:
        plan = [row[3] for row in db.execute(f"EXPLAIN QUERY PLAN {sql}")]
        assert any("USING INDEX" in step for step in plan), (sql, plan)
        assert all("SCAN agent_actions" not in step for step in plan), (sql, plan)


async def test_converged_v2_restart_skips_completed_sweeps_and_preserves_invariants(  # noqa: PLR0915 - show both boots
    tmp_path: Path,
    postgres_journal_url: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Skip completed storage sweeps, not credential hardening or indexed approval cleanup."""
    target = postgres_schema_target(postgres_journal_url, prefix="converged_restart")
    paths = replace(_paths(tmp_path), env_file_values={"MINDROOM_DATABASE_URL": target.database_url})
    root = paths.storage_root
    workers, knowledge = root / "workers", root / "knowledge_db"
    attachments, worker_records, index_settings = set(), set(), set()
    names = ("first", "second")
    for name in names:
        attachments.add(_legacy_attachment(tmp_path, root, name))
        key = f"v1:default:unscoped:agent_{name}"
        worker_records.add(
            _write(
                worker_root_path(root, key) / "metadata" / "worker.json",
                {"worker_key": key, "container_name": key},
            ),
        )
        index_settings.add(
            _write(knowledge / name / "indexing_settings.json", {"status": "failed", "reason": "try again"}),
        )

    config = Config(
        agents={name: AgentConfig(display_name=name) for name in names},
        teams={f"team_{name}": TeamConfig(display_name=name, role="Help", agents=[name]) for name in names},
    )
    databases = _seed_retained_sqlite_stores(paths, config)
    # These are retained databases under PostgreSQL; the live SQLite backend still prepares its stores on restart.
    config.session_storage = StoreDatabaseConfig(backend="postgres", postgres_schema=target.schema)
    activity = ActivityStore(root / "tracking" / "agent_activity.sqlite")

    async def pin_config() -> None:
        pin_database_settings(config, paths)

    async def prepare() -> None:
        completed: set[Path] = set()
        try:
            assert not await prepare_runtime_storage(
                paths,
                before_conversion=pin_config,
                completed_conversations=completed,
            )
            assert not await prepare_configured_storage(paths, config, completed_conversations=completed)
        finally:
            clear_pinned_database_settings(paths)

    await prepare()
    activity.initialize()
    activity.write([action(f"tool-{i}") for i in range(12)])
    [status] = finalize_storage_format(paths)
    assert status.v2_converged
    assert all(_retained_in(path) == root / "incoming_media" for path in attachments)
    assert _attachment_receipt(root).is_file()
    assert all((path.parent / "refresh_status.json").is_file() for path in index_settings)

    credentials = root / "credentials"
    credentials.chmod(0o755)
    legacy = action(
        "legacy-approval",
        category="approval",
        source_kind="approval",
        status="denied",
        redacted_args_preview="preview",
        metadata={"raw_status": "expired"},
    )
    activity.write([legacy])
    # A new process does not reuse the credential manager or skip its permission checks.
    _reset_credentials_manager_cache()

    connect = sqlite3.connect
    opened_databases: set[Path] = set()
    statements: list[str] = []

    def traced_connect(database: str | bytes | os.PathLike[str], **kwargs: object) -> sqlite3.Connection:
        # SQLite accepts both plain paths and file: URIs for the same database.
        raw = os.fsdecode(database)
        path = Path(unquote(urlsplit(raw).path) if raw.startswith("file:") else raw)
        opened_databases.add(path)
        db = connect(database, **kwargs)
        if path == activity.path:
            db.set_trace_callback(statements.append)
        return db

    touched: set[tuple[str, Path]] = set()
    scan_roots = {root / "attachments", workers, knowledge}
    record_files = attachments | index_settings | worker_records

    def trace_access[T](
        operation: Callable[..., T],
        watched: set[Path],
        *args: object,
        **kwargs: object,
    ) -> T:
        path = args[0] if args else kwargs.get("path", kwargs.get("file"))
        if (
            isinstance(path, (str, bytes, os.PathLike))
            and (target_path := Path(os.fsdecode(path))) in watched
            # Exclude only the worker-root enumeration that is part of credential hardening.
            and (
                target_path != workers
                or not any(
                    frame.frame.f_code is CredentialsManager.__init__.__code__ for frame in inspect.stack(context=0)
                )
            )
        ):
            touched.add((operation.__name__, target_path))
        return operation(*args, **kwargs)

    with monkeypatch.context() as boot:
        for module, operation, watched in (
            (builtins, builtins.open, record_files),
            (io, io.open, record_files),
            (os, os.open, record_files),
            (os, os.stat, worker_records),
            (os, os.lstat, worker_records),
            (os, os.scandir, scan_roots),
            (os, os.listdir, scan_roots),
        ):
            boot.setattr(module, operation.__name__, partial(trace_access, operation, watched))
        boot.setattr(sqlite3, "connect", traced_connect)
        await prepare()
        assert not opened_databases & databases
        activity.initialize()

    assert not touched
    assert stat.S_IMODE(credentials.stat().st_mode) == 0o700
    with closing(connect(activity.path)) as db:
        assert db.execute(
            "SELECT status, redacted_args_preview FROM agent_actions WHERE action_id = ?",
            (legacy.detail.action_id,),
        ).fetchone() == ("expired", None)
        _assert_indexed_activity_cleanups(db, statements)


async def test_startup_scans_attachments_once_per_storage_location(tmp_path: Path) -> None:
    """A finished scan is not repeated until the storage root moves; a skipped record is still repaired on load."""
    paths = _paths(tmp_path)
    root = paths.storage_root
    first = _legacy_attachment(tmp_path, root, "first")
    await prepare_runtime_storage(paths)
    assert _retained_in(first) == root / "incoming_media"

    late = _legacy_attachment(tmp_path, root, "late")
    await prepare_runtime_storage(paths)
    assert _retained_in(late) == tmp_path
    assert load_attachment(root, "late") is not None
    assert _retained_in(late) == root / "incoming_media"

    moved = replace(paths, storage_root=tmp_path / "moved")
    root.rename(moved.storage_root)
    await prepare_runtime_storage(moved)
    for name in ("first", "late"):
        assert _retained_in(moved.storage_root / "attachments" / f"{name}.json") == (
            moved.storage_root / "incoming_media"
        )
    assert json.loads(_attachment_receipt(moved.storage_root).read_bytes())["incoming_media"] == str(
        moved.storage_root / "incoming_media",
    )


@pytest.mark.parametrize("damage", ["malformed", "other_directory", "linked", "directory"])
async def test_startup_scans_attachments_again_without_a_valid_receipt(tmp_path: Path, damage: str) -> None:
    """Only a regular receipt naming this storage root's retained directory skips the scan."""
    paths = _paths(tmp_path)
    root = paths.storage_root
    _legacy_attachment(tmp_path, root, "first")
    await prepare_runtime_storage(paths)
    receipt = _attachment_receipt(root)
    if damage == "malformed":
        receipt.write_text("{", encoding="utf-8")
    elif damage == "other_directory":
        payload = json.loads(receipt.read_bytes())
        payload["incoming_media"] = "/elsewhere/incoming_media"
        receipt.write_text(json.dumps(payload), encoding="utf-8")
    elif damage == "linked":
        receipt.symlink_to(receipt.rename(tmp_path / "receipt.json"))
    else:
        receipt.unlink()
        receipt.mkdir()

    late = _legacy_attachment(tmp_path, root, "late")
    await prepare_runtime_storage(paths)
    assert _retained_in(late) == root / "incoming_media"


async def test_failed_attachment_repair_is_retried_at_the_next_start(tmp_path: Path) -> None:
    """Only this scan's own failures keep it from being recorded as finished."""
    storage = tmp_path / "data"
    metadata = _legacy_attachment(tmp_path, storage, "first")
    blockers: list[str] = []
    with patch("mindroom.attachments.storage._persist_attachment_record", return_value=False):
        migrate_legacy_attachments(storage)  # Without a caller list, the failure still counts.
        assert not _attachment_receipt(storage).exists()
        migrate_legacy_attachments(storage, blockers=blockers)
    assert blockers == ["attachments: could not save first"]
    assert not _attachment_receipt(storage).exists()

    unrelated = ["reminders: OSError"]
    migrate_legacy_attachments(storage, blockers=unrelated)
    assert unrelated == ["reminders: OSError"]
    assert _retained_in(metadata) == storage / "incoming_media"
    assert _attachment_receipt(storage).exists()


async def test_attachment_scan_retries_failed_record_removal(tmp_path: Path) -> None:
    """A transient unlink failure leaves the rejected record pending until the next scan removes it."""
    storage = tmp_path / "data"
    metadata = _write(
        storage / "attachments" / "rejected.json",
        {"kind": "file", "local_path": str(tmp_path / "missing.txt")},
    )
    blockers: list[str] = []
    with patch("pathlib.Path.unlink", side_effect=OSError(errno.EIO, "unlink failed")):
        migrate_legacy_attachments(storage, blockers=blockers)
    assert blockers == [f"attachments: could not remove {metadata}"]
    assert metadata.exists()
    assert not _attachment_receipt(storage).exists()

    migrate_legacy_attachments(storage)
    assert not metadata.exists()
    assert _attachment_receipt(storage).is_file()


@pytest.mark.parametrize(
    ("target", "blocker"),
    [("pathlib.Path.read_text", "skipped"), ("mindroom.attachments.legacy_attachments.os.scandir", "cannot scan")],
)
async def test_unreadable_attachment_metadata_is_scanned_again(tmp_path: Path, target: str, blocker: str) -> None:
    """A record or directory that could not be read keeps the scan from being recorded as finished."""
    storage = tmp_path / "data"
    metadata = _legacy_attachment(tmp_path, storage, "first")
    unreadable = metadata if blocker == "skipped" else metadata.parent
    blockers: list[str] = []
    with patch(target, side_effect=OSError(errno.EIO, "read failed")):
        migrate_legacy_attachments(storage, blockers=blockers)
    assert blockers == [f"attachments: {blocker} {unreadable}"]
    assert not _attachment_receipt(storage).exists()

    migrate_legacy_attachments(storage)
    assert _retained_in(metadata) == storage / "incoming_media"
    assert _attachment_receipt(storage).exists()


async def test_attachment_scan_without_a_directory_or_a_writable_receipt(tmp_path: Path) -> None:
    """Fresh or linked attachment storage gets no receipt, and failing to write one does not stop startup."""
    storage = tmp_path / "data"
    migrate_legacy_attachments(storage)
    assert not storage.exists()

    _legacy_attachment(tmp_path, tmp_path / "other", "linked")
    storage.mkdir()
    (storage / "attachments").symlink_to(tmp_path / "other" / "attachments")
    migrate_legacy_attachments(storage)
    assert not (storage / "tracking").exists()
    (storage / "attachments").unlink()

    metadata = _legacy_attachment(tmp_path, storage, "first")
    blockers: list[str] = []
    with (
        patch("mindroom.attachments.legacy_attachments.write_file_within_root", side_effect=OSError(errno.ENOSPC, "")),
        capture_logs() as logs,
    ):
        migrate_legacy_attachments(storage, blockers=blockers)
    assert blockers == []
    assert _retained_in(metadata) == storage / "incoming_media"
    assert [entry["event"] for entry in logs if entry["log_level"] == "warning"] == [
        "Could not record the attachment metadata scan",
    ]


async def test_startup_repairs_attachments_after_a_failed_move_and_return(tmp_path: Path) -> None:
    """A failed scan at the new root cannot leave a receipt that skips repair on return to the old root."""
    paths = _paths(tmp_path)
    root = paths.storage_root
    first = _legacy_attachment(tmp_path, root, "first")
    second = _legacy_attachment(tmp_path, root, "second")
    await prepare_runtime_storage(paths)
    assert json.loads(_attachment_receipt(root).read_bytes())["incoming_media"] == str(root / "incoming_media")

    moved = replace(paths, storage_root=tmp_path / "moved")
    root.rename(moved.storage_root)
    moved_second = moved.storage_root / second.relative_to(root)
    replace_path = Path.replace

    def fail_second_record(path: Path, target: Path) -> Path:
        if target == moved_second:
            raise OSError(errno.EIO, "replace failed")
        return replace_path(path, target)

    with patch.object(Path, "replace", fail_second_record):
        assert await prepare_runtime_storage(moved) == ("attachments: could not save second",)
    assert _retained_in(moved.storage_root / first.relative_to(root)) == moved.storage_root / "incoming_media"
    assert _retained_in(moved_second) == root / "incoming_media"
    assert not _attachment_receipt(moved.storage_root).exists()

    moved.storage_root.rename(root)
    assert not await prepare_runtime_storage(paths)
    assert _retained_in(first) == root / "incoming_media"
    assert load_attachment(root, "first") is not None


async def test_attachment_scan_waits_until_the_stale_receipt_is_removed(tmp_path: Path) -> None:
    """If invalidation fails, leave the old receipt and all records untouched until startup retries."""
    root = tmp_path / "data"
    metadata = _legacy_attachment(tmp_path, root, "first")
    migrate_legacy_attachments(root)
    moved = root.rename(tmp_path / "moved")
    moved_metadata = moved / metadata.relative_to(root)
    receipt = _attachment_receipt(moved)
    blockers: list[str] = []

    with patch("mindroom.attachments.legacy_attachments.os.unlink", side_effect=PermissionError(errno.EACCES, "")):
        migrate_legacy_attachments(moved, blockers=blockers)
    assert blockers == [f"attachments: could not clear stale receipt {receipt}"]
    assert _retained_in(moved_metadata) == root / "incoming_media"
    assert json.loads(receipt.read_bytes())["incoming_media"] == str(root / "incoming_media")

    migrate_legacy_attachments(moved)
    assert _retained_in(moved_metadata) == moved / "incoming_media"
    assert json.loads(receipt.read_bytes())["incoming_media"] == str(moved / "incoming_media")


async def test_startup_rewrites_retained_attachments_after_storage_is_moved(tmp_path: Path) -> None:
    """A restored storage root retains attachment IDs, context and bytes regardless of the retained naming scheme."""
    original_root = tmp_path / "original"
    paths = _paths(tmp_path)
    records = []
    for index, retained_name in enumerate((None, "matrix_event_media.txt")):
        source = tmp_path / f"source_{index}.txt"
        source.write_bytes(f"contents {index}".encode())
        record = await asyncio.to_thread(
            register_local_attachment,
            original_root,
            source,
            kind="file",
            filename=f"attachment_{index}.txt",
            mime_type="text/plain",
            room_id="!room:example.org",
            thread_id="$thread",
            retained_name=retained_name,
        )
        assert record is not None
        records.append((record, source.read_bytes()))
    assert records[0][0].local_path.name.startswith("att_")
    assert records[1][0].local_path.name == "matrix_event_media.txt"
    original_root.rename(paths.storage_root)
    assert not original_root.exists()

    # Relocation must only rewrite metadata, never recopy or rename retained bytes.
    with patch("mindroom.attachments.storage.atomic_write_file_at", side_effect=AssertionError):
        await prepare_runtime_storage(paths)

    media = paths.storage_root / "incoming_media"
    assert {entry.name for entry in media.iterdir()} == {record.local_path.name for record, _ in records}
    for original, data in records:
        relocated = media / original.local_path.name
        expected = {**original.to_payload(), "local_path": str(relocated)}
        metadata = paths.storage_root / "attachments" / f"{original.attachment_id}.json"
        assert json.loads(metadata.read_bytes()) == expected
        loaded = load_attachment(paths.storage_root, original.attachment_id)
        assert loaded is not None
        assert loaded.to_payload() == expected
        assert loaded.local_path.read_bytes() == data


@pytest.mark.parametrize(
    ("opener", "error_number"),
    [("open_regular_file_within_root", errno.EACCES), ("open_directory_within_root", errno.EMFILE)],
)
async def test_startup_keeps_moved_attachment_when_retained_media_is_temporarily_unreadable(
    tmp_path: Path,
    opener: str,
    error_number: int,
) -> None:
    """A failed probe at the new root must not discard metadata by looking under the old root."""
    original_root = tmp_path / "original"
    source = tmp_path / "notes.txt"
    source.write_bytes(b"restored attachment")
    record = await asyncio.to_thread(
        register_local_attachment,
        original_root,
        source,
        kind="file",
        room_id="!room:example.org",
    )
    assert record is not None
    paths = _paths(tmp_path)
    original_root.rename(paths.storage_root)
    metadata = paths.storage_root / "attachments" / f"{record.attachment_id}.json"
    original_bytes = metadata.read_bytes()

    # Inject the open failure so the permission case is exercised even if pytest runs as root.
    with (
        patch(f"mindroom.attachments.storage.{opener}", side_effect=OSError(error_number, "temporary open failure")),
        capture_logs() as logs,
    ):
        await prepare_runtime_storage(paths)

    assert metadata.read_bytes() == original_bytes
    assert any(
        entry["event"] == "Could not verify relocated retained attachment; leaving record for retry"
        and entry["log_level"] == "warning"
        and entry["attachment_id"] == record.attachment_id
        for entry in logs
    )
    loaded = load_attachment(paths.storage_root, record.attachment_id)
    assert loaded is not None
    assert loaded.attachment_id == record.attachment_id
    assert loaded.room_id == record.room_id
    assert loaded.local_path == paths.storage_root / "incoming_media" / record.local_path.name
    assert loaded.local_path.read_bytes() == b"restored attachment"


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


@pytest.mark.parametrize("invalid", ["workers-link", "control-link", "control-file"])
async def test_startup_warns_once_for_unsafe_docker_worker_directories(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    invalid: str,
) -> None:
    """An unsafe root skips all Docker metadata migration with one warning, not a failure per worker."""
    paths = _paths(tmp_path)
    workers = paths.storage_root / "workers"
    control = workers / ".mindroom-worker-control"
    outside = tmp_path / "outside"
    outside.mkdir()
    if invalid == "workers-link":
        workers.parent.mkdir()
        workers.symlink_to(outside, target_is_directory=True)
    else:
        workers.mkdir(parents=True)
        if invalid == "control-link":
            control.symlink_to(outside, target_is_directory=True)
        else:
            control.write_bytes(b"not a directory")

    await prepare_runtime_storage(paths)

    warnings = [record for record in caplog.records if record.name.endswith(".legacy_docker_worker_metadata")]
    [warning] = warnings
    assert warning.levelname == "WARNING"
    assert warning.getMessage().startswith("Skipping legacy Docker worker metadata:")
    assert not list(outside.iterdir())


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


@pytest.mark.parametrize("failure", [None, "bind", "read", "pre_config", "post_config"])
async def test_runtime_finalizes_after_journal_binding_and_ledger_import(tmp_path: Path, failure: str | None) -> None:
    """A clean import stamps before serving; refusal or retryable I/O leaves v0 for the next start."""
    paths = _paths(tmp_path)
    root = paths.storage_root
    payload = {
        "schema_version": 1,
        "records": {
            "$event": {
                "anchor_event_id": "$event",
                "source_event_ids": ["$event"],
                "completed": True,
                "timestamp": 1,
            },
        },
    }
    ledger = _write(root / "tracking" / "old_responded.json", payload)
    malformed = _write(root / "tracking" / "malformed_responded.json", {})
    malformed.write_text("{")
    stamp = root / "tracking" / "storage_format.json"
    config = Config()
    if failure == "pre_config":
        _write(root / "mcp_gateway" / "oauth.sqlite3", "unreadable database")
    elif failure == "post_config":
        config = Config(agents={"live": AgentConfig(display_name="Live")})
        _write(
            root / "tracking" / "memory_auto_flush.json",
            {"scopes": {"agents/live": {"session": {"marker": [1, "r"]}}}},
        )

    class ReachedBotStartupError(Exception):
        pass

    async def start(runtime: _MultiAgentOrchestrator) -> None:
        if failure == "read":
            assert ledger.exists()
        else:
            assert ledger.with_suffix(".json.imported").is_file()
            assert await runtime.event_journal_store().turn_records("old").read(turn_rows.is_answered, "$event")
        assert malformed.exists()
        assert stamp.exists() is (failure is None)
        raise ReachedBotStartupError

    with (
        patch("mindroom.orchestrator.load_startup_config", return_value=config),
        patch.object(_MultiAgentOrchestrator, "start", start),
    ):
        if failure == "bind":
            with (
                patch("mindroom.orchestrator.bind_event_journal", side_effect=RuntimeError("journal unavailable")),
                pytest.raises(RuntimeError, match="journal unavailable"),
            ):
                await main(log_level="INFO", runtime_paths=paths, api=False)
        elif failure == "read":
            with (
                patch("mindroom.event_journal.legacy_ledger._read_ledger", side_effect=PermissionError("denied")),
                pytest.raises(ReachedBotStartupError),
            ):
                await main(log_level="INFO", runtime_paths=paths, api=False)
        elif failure == "post_config":
            with (
                patch.object(
                    agent_storage,
                    "open_prepared_conversation_store",
                    side_effect=sqlite3.OperationalError("database temporarily locked"),
                ) as open_db,
                pytest.raises(ReachedBotStartupError),
            ):
                await main(log_level="INFO", runtime_paths=paths, api=False)
            open_db.assert_called_once_with(agent_session_database_path("live", config, paths, None))
        else:
            with pytest.raises(ReachedBotStartupError):
                await main(log_level="INFO", runtime_paths=paths, api=False)
    assert stamp.exists() is (failure is None)


@pytest.mark.parametrize(
    ("case", "retryable"),
    [
        ("malformed", False),
        ("invalid_shape", False),
        ("missing_db", False),
        ("mixed_markers", False),
        ("file_io", True),
        ("db_open", True),
        ("db_read", True),
    ],
)
async def test_only_retryable_graph_failures_block_finalization(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    case: str,
    retryable: bool,
) -> None:
    """Historical files never block; an active graph blocks only when it has retryable work."""
    paths = _paths(tmp_path)
    config = Config(agents={"off": AgentConfig(display_name="Off")})
    directory = paths.storage_root / "knowledge_graph" / "ingestion"
    old_name = graph_scope("off", config, paths, None).graph_name
    marker = {"markers": {"conversation": [10, "old_run", RUN_DONE]}}
    historical = _write(
        directory / f"{old_name}.json",
        {"sessions": {"history": marker, "metadata": {"recheck_at": 1}}},
    )
    config.knowledge_graph.generation += 1
    active_name = graph_scope("off", config, paths, None).graph_name
    assert active_name != old_name
    active = directory / f"{active_name}.json"
    _write(active, {"sessions": {"history": marker}})
    if case == "malformed":
        active.write_text("{")
    elif case == "invalid_shape":
        active.write_text("[]")
    elif case == "mixed_markers":
        create_session_storage("off", config, paths, None)
        _write(active, {"sessions": {"history": {"markers": {**marker["markers"], "tools": [1, RUN_DONE]}}}})
    elif case == "file_io":
        lstat = Path.lstat

        def deny_read(path: Path) -> os.stat_result:
            if path == active:
                raise PermissionError(errno.EACCES, "cannot read ingestion progress", path)
            return lstat(path)

        monkeypatch.setattr(Path, "lstat", deny_read)
    elif case == "db_open":
        monkeypatch.setattr(
            agent_storage,
            "open_prepared_conversation_store",
            Mock(side_effect=sqlite3.OperationalError("database temporarily locked")),
        )
    elif case == "db_read":
        create_session_storage("off", config, paths, None)
        monkeypatch.setattr(
            "mindroom.knowledge_graph.legacy_ingestion.matrix_turns",
            Mock(side_effect=sqlite3.OperationalError("cannot read session log")),
        )

    blockers = await prepare_configured_storage(paths, config)
    [status] = finalize_storage_format(paths, blockers=blockers)
    historical_sessions = json.loads(historical.read_bytes())["sessions"]
    assert historical_sessions["history"] == marker
    assert "recheck_at" not in historical_sessions["metadata"]
    if retryable:
        assert len(blockers) == 1
        assert active_name in blockers[0]
        assert status.status == "older_supported"
    else:
        assert not blockers
        assert status.status == "current"
