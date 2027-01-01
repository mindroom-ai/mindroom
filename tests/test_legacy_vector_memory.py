"""Startup convergence of release-era Chroma fact collections."""

from __future__ import annotations

import sqlite3
from contextlib import closing
from typing import TYPE_CHECKING, Never
from unittest.mock import Mock

import pytest

from mindroom.config.agent import AgentConfig, AgentPrivateConfig, TeamConfig
from mindroom.config.main import Config
from mindroom.constants import resolve_runtime_paths
from mindroom.headless import _prepare_persistent_storage
from mindroom.knowledge.legacy_chroma import legacy_chroma_store_exists, open_legacy_chroma
from mindroom.memory import legacy_team_memory, legacy_vector_memory
from mindroom.memory.functions import delete_agent_memory, get_agent_memory, list_all_agent_memories
from mindroom.memory.vector_store import VectorStore, encode_vector, vector_memory_path
from mindroom.orchestration.storage_preparation import prepare_configured_storage, prepare_runtime_storage
from mindroom.private_storage.private_instance_identity_store import ensure_private_instance_identity
from mindroom.runtime_resolution import resolve_agent_storage
from mindroom.storage_format import StorageFormatError
from mindroom.tool_system.worker_routing import build_requester_execution_identity, resolve_worker_key

if TYPE_CHECKING:
    from pathlib import Path

    from mindroom.constants import RuntimePaths


# Known answers from released collection naming, including OpenAI's default width.
_RELEASED_SMALL = "mindroom_memories_8f334045"
_RELEASED_LARGE = "mindroom_memories_0dc997ec"


def _runtime_paths(tmp_path: Path) -> RuntimePaths:
    return resolve_runtime_paths(config_path=tmp_path / "config.yaml", storage_path=tmp_path, process_env={})


def _seed(
    root: Path,
    collection: str,
    user_id: str,
    memory_id: str,
    *,
    data: str = "Kept fact.",
    dimensions: int = 2,
    text_lemmatized: str | None = None,
) -> None:
    metadata = {"user_id": user_id, "data": data, "created_at": "2026-09-18T15:42:00Z", "source": "voice"}
    if text_lemmatized is not None:
        metadata["text_lemmatized"] = text_lemmatized
    with open_legacy_chroma(root / "chroma") as client:
        rows = client.get_or_create_collection(collection, embedding_function=None)
        rows.add(
            ids=[memory_id],
            embeddings=[[2.0, -0.25] + [0.0] * (dimensions - 2)],
            metadatas=[metadata],
        )


@pytest.mark.asyncio
async def test_startup_adopts_chroma_facts_with_null_documents_and_original_ids(tmp_path: Path) -> None:
    """Use the legacy metadata text, preserving the same IDs, dates and visibility."""
    paths = _runtime_paths(tmp_path)
    config = Config(
        agents={"one": AgentConfig(display_name="One"), "two": AgentConfig(display_name="Two")},
        teams={"pair": TeamConfig(display_name="Pair", role="Help", agents=["one", "two"])},
    )
    root = tmp_path / "agent_state" / "agents" / "one"
    _seed(root, _RELEASED_SMALL, "agent_one", "own", text_lemmatized="Kept fact.")
    _seed(tmp_path / "team_memory", _RELEASED_SMALL, "team_one+two", "team")
    assert not await prepare_configured_storage(paths, config)
    rows = await list_all_agent_memories("one", config, paths)
    assert [(row["id"], row["memory"], row["created_at"]) for row in rows] == [
        ("own", "Kept fact.", "2026-09-18T15:42:00Z"),
    ]
    assert (team := await get_agent_memory("team", "two", config, paths)) is not None
    assert team["metadata"] == {"source": "voice"}
    assert await get_agent_memory("own", "two", config, paths) is None
    assert (root / "chroma" / "chroma.sqlite3").is_file()

    store = VectorStore(vector_memory_path(root), _RELEASED_SMALL, ("agent_one",))
    assert store.update("own", "Replacement fact.", encode_vector([2.0, -0.25]))
    assert (edited := await get_agent_memory("own", "one", config, paths)) is not None
    assert (edited["id"], edited["memory"], edited["metadata"]) == ("own", "Replacement fact.", {"source": "voice"})


@pytest.mark.asyncio
async def test_import_rejects_a_width_conflict_with_another_scope(tmp_path: Path) -> None:
    """The Chroma bridge cannot introduce a different vector width into an existing native collection."""
    paths = _runtime_paths(tmp_path)
    root = tmp_path / "team_memory"
    path = vector_memory_path(root)
    collection = _RELEASED_SMALL
    first = VectorStore(path, collection, ("team_one+two",))
    second = VectorStore(path, collection, ("team_three+two",))
    vector = encode_vector([2.0, -0.25])
    first.add({"Native fact.": (vector, {})}, [])
    _seed(root, collection, "team_three+two", "incompatible", dimensions=3)

    with pytest.raises(StorageFormatError, match="the source was retained"):
        await prepare_configured_storage(paths, Config())

    assert second.list_all(5) == []
    assert [row["memory"] for row in first.search(vector, 5)] == ["Native fact."]
    assert (root / "chroma" / "chroma.sqlite3").is_file()
    assert not (tmp_path / "tracking" / "vector_memory_imported.json").exists()


@pytest.mark.asyncio
async def test_partial_config_keeps_inactive_collections_and_verified_private_sources(tmp_path: Path) -> None:
    """A headless-sized config must not seal a volume without the other agents' released facts."""
    paths = _runtime_paths(tmp_path)
    config = Config(agents={"mine": AgentConfig(display_name="Mine", private=AgentPrivateConfig(per="user"))})
    alice = build_requester_execution_identity(agent_name="mine", runtime_paths=paths, requester_id="@alice:test.local")
    bob = build_requester_execution_identity(agent_name="mine", runtime_paths=paths, requester_id="@bob:test.local")
    worker_key = resolve_worker_key("user", alice)
    assert worker_key is not None
    ensure_private_instance_identity(tmp_path, worker_key=worker_key, requester_id=alice.requester_id)
    for identity, memory_id in ((alice, "verified"), (bob, "unverified")):
        root = resolve_agent_storage("mine", config, paths, identity).state_root
        _seed(root, _RELEASED_LARGE, "agent_mine", memory_id)
        _seed(root, _RELEASED_LARGE, "agent_other", "planted")
    root = tmp_path / "agent_state" / "agents" / "archive"
    _seed(root, _RELEASED_SMALL, "agent_archive", "first")
    _seed(root, _RELEASED_SMALL, "agent_archive", "same-text")
    _seed(root, _RELEASED_SMALL + "_entities", "agent_archive", "index-only")

    await prepare_configured_storage(paths, Config())

    config.agents["archive"] = AgentConfig(display_name="Archive")
    assert {row["id"] for row in await list_all_agent_memories("archive", config, paths)} == {"first", "same-text"}
    assert await list_all_agent_memories("mine", config, paths, execution_identity=alice) == []
    config.memory.embedder.config.model = "text-embedding-3-large"
    rows = await list_all_agent_memories("mine", config, paths, execution_identity=alice)
    assert [row["id"] for row in rows] == ["verified"]
    assert await list_all_agent_memories("mine", config, paths, execution_identity=bob) == []


@pytest.mark.asyncio
async def test_pre_v2_private_workspace_cannot_supply_native_vector_state(tmp_path: Path) -> None:
    """Keep the former workspace in place and adopt the actual released Chroma facts instead."""
    paths = _runtime_paths(tmp_path)
    config = Config(agents={"mine": AgentConfig(display_name="Mine", private=AgentPrivateConfig(per="user"))})
    identity = build_requester_execution_identity(agent_name="mine", runtime_paths=paths, requester_id="@a:test.local")
    key = resolve_worker_key("user", identity)
    assert key is not None
    ensure_private_instance_identity(tmp_path, worker_key=key, requester_id=identity.requester_id)
    storage = resolve_agent_storage("mine", config, paths, identity)
    old_root = tmp_path / storage.scope_path
    _seed(old_root, _RELEASED_SMALL, "agent_mine", "released")
    workspace_db = vector_memory_path(old_root)
    workspace = workspace_db.parent
    VectorStore(workspace_db, _RELEASED_SMALL, ("agent_mine",)).add(
        {"Workspace content, not memory": (encode_vector([2.0, -0.25]), {})},
        [],
    )
    with closing(sqlite3.connect(workspace_db)) as db:
        db.execute("CREATE TABLE legacy_imported (done INTEGER)")
    (workspace / "notes.md").write_text("Workspace notes", encoding="utf-8")

    assert not await prepare_runtime_storage(paths)
    assert not await prepare_configured_storage(paths, config)

    assert (workspace / "notes.md").read_text(encoding="utf-8") == "Workspace notes"
    assert workspace_db.is_file()
    rows = await list_all_agent_memories("mine", config, paths, execution_identity=identity)
    assert [row["id"] for row in rows] == ["released"]


@pytest.mark.asyncio
async def test_verified_user_agent_source_uses_normalized_key_but_exact_scope(tmp_path: Path) -> None:
    """Import a raw agent directory only for that agent, even when its worker key trims underscores."""
    paths = _runtime_paths(tmp_path)
    agent = "helper_"
    config = Config(agents={agent: AgentConfig(display_name="Helper", private=AgentPrivateConfig(per="user_agent"))})
    identity = build_requester_execution_identity(agent_name=agent, runtime_paths=paths, requester_id="@a:test.local")
    key = resolve_worker_key("user_agent", identity)
    assert key is not None
    assert key.endswith(":helper")
    ensure_private_instance_identity(tmp_path, worker_key=key, requester_id=identity.requester_id)
    state = resolve_agent_storage(agent, config, paths, identity).state_root
    _seed(state, _RELEASED_SMALL, "agent_helper_", "correct")
    _seed(state, _RELEASED_SMALL, "agent_helper", "wrong")

    assert not await prepare_configured_storage(paths, Config())
    assert not await prepare_configured_storage(paths, config)

    view = VectorStore(vector_memory_path(state), _RELEASED_SMALL, ("agent_helper_", "agent_helper"))
    assert [row["id"] for row in view.search(encode_vector([2.0, -0.25]), 5)] == ["correct"]


@pytest.mark.asyncio
async def test_malformed_root_holds_startup_and_resume_never_replays_committed_facts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Withhold readiness until repair and never replay a root that already committed."""
    paths = _runtime_paths(tmp_path)
    config = Config(agents={name: AgentConfig(display_name=name) for name in ("aaa", "zzz")})
    first, last = (tmp_path / "agent_state" / "agents" / name for name in config.agents)
    _seed(first, _RELEASED_SMALL, "agent_aaa", "edited")
    _seed(first, _RELEASED_SMALL, "agent_aaa", "deleted")
    _seed(last, _RELEASED_SMALL, "agent_zzz", "valid")
    _seed(last, _RELEASED_SMALL, "agent_zzz", "invalid", data=" ")

    with pytest.raises(StorageFormatError, match="the source was retained"):
        await prepare_configured_storage(paths, config)
    receipt = tmp_path / "tracking" / "vector_memory_imported.json"
    assert not receipt.exists()
    assert await list_all_agent_memories("zzz", config, paths) == []

    # Repairs happen before restart; the interrupted native root must be adopted atomically.
    with open_legacy_chroma(last / "chroma") as client:
        client.get_collection(_RELEASED_SMALL, embedding_function=None).delete(ids=["invalid"])
    await prepare_configured_storage(paths, config)
    assert [row["id"] for row in await list_all_agent_memories("zzz", config, paths)] == ["valid"]
    store = VectorStore(vector_memory_path(first), _RELEASED_SMALL, ("agent_aaa",))
    assert store.update("edited", "Corrected fact.", encode_vector([2.0, -0.25]))
    await delete_agent_memory("deleted", "aaa", config, paths)

    def rescan(_paths: object) -> Never:
        pytest.fail("A converged startup rescanned its source")

    with monkeypatch.context() as patches:
        patches.setattr(legacy_vector_memory, "_roots", rescan)
        await prepare_configured_storage(paths, config)
    receipt.unlink()  # A missing global receipt must also not replay the source.
    await prepare_configured_storage(paths, config)
    rows = await list_all_agent_memories("aaa", config, paths)
    assert [(row["id"], row["memory"]) for row in rows] == [("edited", "Corrected fact.")]


@pytest.mark.asyncio
async def test_persistent_headless_upgrade_skips_empty_chroma_directory(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An empty directory left by a failed Chroma install must not block headless startup."""
    paths = _runtime_paths(tmp_path)
    config = Config(agents={"general": AgentConfig(display_name="General")})
    (tmp_path / "agent_state" / "agents" / "general" / "chroma").mkdir(parents=True)
    receipts = [tmp_path / "tracking" / name for name in ("team_memory_merged.json", "vector_memory_imported.json")]
    ensure_chroma = Mock(side_effect=ImportError("Chroma is unavailable"))
    monkeypatch.setattr(legacy_team_memory, "ensure_optional_deps", ensure_chroma)
    monkeypatch.setattr(legacy_vector_memory, "ensure_optional_deps", ensure_chroma)

    assert not any(receipt.exists() for receipt in receipts)
    await _prepare_persistent_storage(paths, config)

    assert all(receipt.is_file() for receipt in receipts)
    ensure_chroma.assert_not_called()
    assert not list(tmp_path.rglob("*.sqlite3"))


@pytest.mark.asyncio
async def test_ad_hoc_headless_start_cannot_seal_a_servers_unmerged_copies(tmp_path: Path) -> None:
    """Configured startup finishes the earlier team merge, then a headless restart reads the adopted scope."""
    paths = _runtime_paths(tmp_path)
    config = Config(
        agents={name: AgentConfig(display_name=name) for name in ("general", "helper")},
        teams={"pair": TeamConfig(display_name="Pair", role="Help", agents=["general", "helper"])},
    )
    root = tmp_path / "agent_state" / "agents" / "general"
    _seed(root, _RELEASED_SMALL, "team_general+helper", "old-copy", dimensions=1536)
    with pytest.raises(StorageFormatError, match="configured MindRoom startup"):
        await _prepare_persistent_storage(paths, Config())
    assert not (tmp_path / "tracking" / "team_memory_merged.json").exists()
    assert not (tmp_path / "tracking" / "vector_memory_imported.json").exists()
    await prepare_configured_storage(paths, config)
    await _prepare_persistent_storage(paths, config)
    outcome = VectorStore(
        vector_memory_path(tmp_path / "team_memory"),
        _RELEASED_SMALL,
        ("team_general+helper",),
    )
    assert [row["memory"] for row in outcome.list_all(5)] == ["Kept fact."]


def test_non_directory_is_not_a_chroma_store(tmp_path: Path) -> None:
    """Treat a regular file as a missing Chroma index."""
    storage = tmp_path / "chroma"
    storage.touch()
    assert not legacy_chroma_store_exists(storage)


def test_unverified_private_chroma_link_is_not_followed(tmp_path: Path) -> None:
    """Do not follow a link in a private root without verified ownership."""
    paths = _runtime_paths(tmp_path)
    agent = tmp_path / "agent_state" / "private_instances" / "unverified" / "one"
    agent.mkdir(parents=True)
    (agent / "chroma").symlink_to("chroma")
    assert agent not in [source for source, _owns in legacy_vector_memory._roots(paths)]
