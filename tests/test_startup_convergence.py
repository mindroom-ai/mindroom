"""A bridge boot upgrades legacy files without needing their feature or agent to start."""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from typing import TYPE_CHECKING
from unittest.mock import patch

import pytest

from mindroom.config.agent import AgentConfig
from mindroom.config.main import Config
from mindroom.constants import resolve_runtime_paths
from mindroom.delivery_replay import DeliveryReplayStoreError
from mindroom.event_journal import turn_rows
from mindroom.event_journal.legacy_ledger import import_all_legacy_ledger_files
from mindroom.external_triggers.store import external_trigger_replay_store
from mindroom.knowledge_graph.ingestion import migrate_legacy_knowledge_graph_ingestion_state
from mindroom.knowledge_graph.scope import graph_scope
from mindroom.matrix.sync_continuity import migrate_legacy_sync_continuity_files
from mindroom.mcp_gateway.store import migrate_existing_gateway_oauth_store
from mindroom.memory.auto_flush import migrate_legacy_auto_flush_state
from mindroom.oauth.spotify import migrate_legacy_spotify_credentials
from mindroom.orchestration.storage_preparation import prepare_runtime_storage
from mindroom.orchestrator import _MultiAgentOrchestrator, main

if TYPE_CHECKING:
    from pathlib import Path

    from mindroom.constants import RuntimePaths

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
    assert await migrate_legacy_spotify_credentials(paths) == 0
    assert migrate_legacy_sync_continuity_files(root) == 0
    assert await migrate_legacy_auto_flush_state(paths, Config()) == 0
    assert await migrate_legacy_knowledge_graph_ingestion_state(paths, Config()) == 0
    assert not root.exists()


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
    spotify = _write(
        root / "credentials" / "spotify_credentials.json",
        {"access_token": "old-token", "default_market": "GB"},
    )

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
    assert json.loads(spotify.read_bytes()) == {"default_market": "GB"}
    oauth_db = spotify.with_name("spotify_oauth_credentials.sqlite3")
    assert oauth_db.is_file()

    removed.with_suffix(".json.lock").unlink()
    mtimes = {path: path.stat().st_mtime_ns for path in (gateway, removed, disabled, spotify, oauth_db)}
    await prepare_runtime_storage(paths)
    assert not removed.with_suffix(".json.lock").exists()
    assert {path: path.stat().st_mtime_ns for path in mtimes} == mtimes


async def test_pre_config_preserves_fail_closed_replay_and_skips_linked_databases(tmp_path: Path) -> None:
    """Malformed or linked state remains in place without blocking unrelated startup."""
    paths = _paths(tmp_path)
    assert paths.control_state_root is not None
    replay = external_trigger_replay_store(paths.control_state_root)
    assert replay.legacy_shared_file is not None
    shared = _write(replay.legacy_shared_file, ["invalid"])
    gateway = paths.storage_root / "mcp_gateway" / "oauth.sqlite3"
    gateway.parent.mkdir()
    outside = tmp_path / "outside.sqlite3"
    with closing(sqlite3.connect(outside)) as db:
        db.execute("PRAGMA user_version = 1")
    gateway.symlink_to(outside)

    await prepare_runtime_storage(paths)

    assert shared.is_file()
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
    config = Config(agents={"off": AgentConfig(display_name="Off", knowledge_graph=False)})
    assert not config.memory.auto_flush.enabled
    flush = _write(
        root / "tracking" / "memory_auto_flush.json",
        {"scopes": {"agents/off": {"session": {"marker": []}}}},
    )
    scope = graph_scope("off", config, paths, None)
    graph = _write(
        root / "knowledge_graph" / "ingestion" / f"{scope.graph_name}.json",
        {"sessions": {"session": {"recheck_at": 1}}},
    )
    queue = _write(root / "memory_flush_state.json", {})

    class StartupReachedRuntimeError(Exception):
        pass

    def inspect_state(**_kwargs: object) -> None:
        assert not queue.exists()
        assert json.loads(flush.read_bytes())["scopes"]["agents/off"]["session"]["seq"] == 0
        assert "recheck_at" not in json.loads(graph.read_bytes())["sessions"]["session"]
        assert not list(root.rglob("*.db"))
        raise StartupReachedRuntimeError

    with (
        patch("mindroom.orchestrator.load_startup_config", return_value=config),
        patch("mindroom.orchestrator._MultiAgentOrchestrator", side_effect=inspect_state),
        pytest.raises(StartupReachedRuntimeError),
    ):
        await main(log_level="INFO", runtime_paths=paths, api=False)


async def test_journal_bind_imports_removed_and_disabled_agents_before_bots_start(tmp_path: Path) -> None:
    """Real journal binding imports ledgers independent of the configured fleet."""
    paths = _paths(tmp_path)
    root = paths.storage_root
    config = Config(agents={"disabled": AgentConfig(display_name="Disabled")})
    record = {"anchor_event_id": "$event", "source_event_ids": ["$event"], "completed": True, "timestamp": 1}
    payload = {"schema_version": 1, "records": {"$event": record}}
    files = [_write(root / "tracking" / f"{name}_responded.json", payload) for name in ("removed", "disabled")]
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
        assert not await journal.turn_records("linked").read(turn_rows.is_answered, "$event")
        assert linked.is_symlink()
        assert broken.exists()
        assert await import_all_legacy_ledger_files(journal, storage_path=root) == 0
    finally:
        await runtime.stop()
