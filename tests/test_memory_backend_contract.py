"""Contract tests running the same behavior against both memory backend adapters."""
# ruff: noqa: D103

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import pytest

from mindroom.config.agent import AgentConfig
from mindroom.config.main import Config
from mindroom.constants import resolve_runtime_paths
from mindroom.memory._backend import resolve_memory_backend
from mindroom.memory._mem0_backend import Mem0MemoryBackend
from mindroom.memory.contracts import MemoryBackendUnavailableError
from mindroom.memory.file_backend import FileMemoryBackend
from mindroom.memory.functions import search_agent_memories, store_conversation_memory
from mindroom.memory.shared import MemoryNotFoundError
from tests.memory_test_support import FakeMem0ScopedMemory, MockTeamConfig, fake_mem0_stores, memory_context
from tests.runtime_fixture_helpers import bind_runtime_paths, runtime_paths_for
from tests.support.turn_mocks import make_visible_message

if TYPE_CHECKING:
    from pathlib import Path

    from mindroom.memory.contracts import MemoryBackend


@dataclass
class BackendEnv:
    """One adapter under test plus the config and storage it operates on, and the Mem0 stores it opened."""

    backend: MemoryBackend
    config: Config
    storage_path: Path
    stores: dict[Path, FakeMem0ScopedMemory]


def _contract_config(tmp_path: Path, memory_backend: str) -> Config:
    runtime_paths = resolve_runtime_paths(config_path=tmp_path / "config.yaml", storage_path=tmp_path)
    config = bind_runtime_paths(
        Config(
            agents={
                "alpha": AgentConfig(display_name="Alpha", role="First assistant"),
                "beta": AgentConfig(display_name="Beta", role="Second assistant"),
                "gamma": AgentConfig(display_name="Gamma", role="Third assistant"),
            },
        ),
        runtime_paths,
    )
    config.memory.backend = memory_backend
    config.teams = {"pair": MockTeamConfig(agents=["alpha", "beta"])}
    return config


@pytest.fixture(params=["file", "mem0"])
def backend_env(request: pytest.FixtureRequest, tmp_path: Path) -> BackendEnv:
    config = _contract_config(tmp_path, request.param)
    stores, create_memory = fake_mem0_stores()
    backend: MemoryBackend = (
        FileMemoryBackend() if request.param == "file" else Mem0MemoryBackend(create_memory=create_memory)
    )
    return BackendEnv(backend=backend, config=config, storage_path=tmp_path, stores=stores)


@pytest.mark.asyncio
async def test_add_search_get_update_delete_roundtrip(backend_env: BackendEnv) -> None:
    backend, config = backend_env.backend, backend_env.config

    assert backend.capabilities.stores_conversations
    assert backend.capabilities.supports_entrypoint_context is isinstance(backend, FileMemoryBackend)
    assert not backend.capabilities.supports_scope_hint
    added = await backend.add(memory_context(config, "alpha"), "Prefers green tea in the morning")
    assert added.status == "created"
    results = (await backend.search(memory_context(config, "alpha"), "green tea", limit=5)).results
    assert [result["memory"] for result in results] == ["Prefers green tea in the morning"]
    memory_id = results[0]["id"]

    loaded = await backend.get(memory_context(config, "alpha"), memory_id)
    assert loaded is not None
    assert loaded["memory"] == "Prefers green tea in the morning"

    await backend.update(memory_context(config, "alpha"), memory_id, "Prefers black coffee instead")
    updated = await backend.get(memory_context(config, "alpha"), memory_id)
    assert updated is not None
    assert updated["memory"] == "Prefers black coffee instead"

    await backend.delete(memory_context(config, "alpha"), memory_id)
    assert await backend.get(memory_context(config, "alpha"), memory_id) is None
    assert (await backend.search(memory_context(config, "alpha"), "black coffee", limit=5)).results == []
    with pytest.raises(MemoryNotFoundError):
        await backend.delete(memory_context(config, "alpha"), memory_id)
    await backend.aclose()


@pytest.mark.asyncio
async def test_list_all_returns_only_agent_scope(backend_env: BackendEnv) -> None:
    backend, config = backend_env.backend, backend_env.config

    await backend.add(memory_context(config, "alpha"), "Alpha fact one")
    await backend.add(memory_context(config, "alpha"), "Alpha fact two")
    await backend.add(memory_context(config, "beta"), "Beta fact")

    alpha_memories = await backend.list_all(memory_context(config, "alpha"), limit=10)
    assert sorted(memory["memory"] for memory in alpha_memories) == ["Alpha fact one", "Alpha fact two"]
    beta_memories = await backend.list_all(memory_context(config, "beta"), limit=10)
    assert [memory["memory"] for memory in beta_memories] == ["Beta fact"]


@pytest.mark.asyncio
async def test_agent_scope_memories_invisible_to_other_agents(backend_env: BackendEnv) -> None:
    backend, config = backend_env.backend, backend_env.config

    await backend.add(memory_context(config, "alpha"), "Alpha secret preference")
    assert (await backend.search(memory_context(config, "beta"), "Alpha secret", limit=5)).results == []

    alpha_results = (await backend.search(memory_context(config, "alpha"), "Alpha secret", limit=5)).results
    assert len(alpha_results) == 1
    memory_id = alpha_results[0]["id"]
    assert await backend.get(memory_context(config, "beta"), memory_id) is None
    with pytest.raises(MemoryNotFoundError):
        await backend.update(memory_context(config, "beta"), memory_id, "Hijacked by beta")


@pytest.mark.asyncio
async def test_single_agent_conversation_memory_stays_member_scoped(backend_env: BackendEnv) -> None:
    backend, config = backend_env.backend, backend_env.config

    await backend.store_conversation(
        memory_context(config, "alpha", "session-solo"),
        [{"role": "user", "content": "Alpha solo reflection"}],
    )

    alpha_results = (await backend.search(memory_context(config, "alpha"), "Alpha solo", limit=5)).results
    assert [result["user_id"] for result in alpha_results] == ["agent_alpha"]
    assert (await backend.search(memory_context(config, "beta"), "Alpha solo", limit=5)).results == []


@pytest.mark.asyncio
async def test_a_team_turn_writes_once_to_the_one_store_every_member_reads_and_edits(backend_env: BackendEnv) -> None:
    backend, config, storage_path = backend_env.backend, backend_env.config, backend_env.storage_path

    for turn in ("Quarterly metrics reviewed", "Quarterly budget approved", "Quarterly hiring paused"):
        await backend.store_conversation(
            memory_context(config, ("alpha", "beta"), "session-team"),
            [{"role": "user", "content": turn}],
        )
    found = {
        result["memory"]: result["id"]
        for result in (await backend.search(memory_context(config, "alpha"), "Quarterly", limit=5)).results
    }

    await backend.update(
        memory_context(config, "alpha"),
        found["Quarterly metrics reviewed"],
        "Quarterly metrics reviewed twice",
    )
    await backend.delete(memory_context(config, "beta"), found["Quarterly budget approved"])

    for member in ("alpha", "beta"):
        results = (await backend.search(memory_context(config, member), "Quarterly", limit=5)).results
        assert sorted(result["memory"] for result in results) == [
            "Quarterly hiring paused",
            "Quarterly metrics reviewed twice",
        ]
        assert {result["user_id"] for result in results} == {"team_alpha+beta"}
        assert await backend.list_all(memory_context(config, member), limit=10) == []
    # Mem0 keeps every team's scope in one store; file memory gives each team its own directory.
    is_mem0 = isinstance(backend, Mem0MemoryBackend)
    team_store = storage_path / "team_memory" if is_mem0 else storage_path / "team_memory" / "team_alpha+beta"
    assert team_store.is_dir()
    assert not any((storage_path / "agents").glob("*/memory_files"))
    holding = {root for root, store in backend_env.stores.items() if (await store.get_all())["results"]}
    assert holding == ({team_store} if is_mem0 else set())


@pytest.mark.asyncio
async def test_a_member_never_sees_edits_or_deletes_another_teams_memories(backend_env: BackendEnv) -> None:
    """Each member reaches only its own teams' scopes, though Mem0 keeps every team's scope in one store."""
    backend, config = backend_env.backend, backend_env.config
    config.teams["other"] = MockTeamConfig(agents=["beta", "gamma"])
    await backend.store_conversation(
        memory_context(config, ("alpha", "beta"), "session-pair"),
        [{"role": "user", "content": "Pair roadmap drafted"}],
    )
    await backend.store_conversation(
        memory_context(config, ("beta", "gamma"), "session-other"),
        [{"role": "user", "content": "Other roadmap drafted"}],
    )
    (other,) = (await backend.search(memory_context(config, "gamma"), "roadmap", limit=5)).results

    alpha_results = (await backend.search(memory_context(config, "alpha"), "roadmap", limit=5)).results
    assert [result["memory"] for result in alpha_results] == ["Pair roadmap drafted"]
    assert await backend.get(memory_context(config, "alpha"), other["id"]) is None
    with pytest.raises(MemoryNotFoundError):
        await backend.update(memory_context(config, "alpha"), other["id"], "Other roadmap rewritten")
    with pytest.raises(MemoryNotFoundError):
        await backend.delete(memory_context(config, "alpha"), other["id"])

    beta_results = (await backend.search(memory_context(config, "beta"), "roadmap", limit=5)).results
    assert sorted(result["memory"] for result in beta_results) == ["Other roadmap drafted", "Pair roadmap drafted"]
    assert [
        result["memory"]
        for result in (await backend.search(memory_context(config, "gamma"), "roadmap", limit=5)).results
    ] == [
        "Other roadmap drafted",
    ]


@pytest.mark.asyncio
async def test_reads_create_no_team_store(backend_env: BackendEnv) -> None:
    backend, config, storage_path = backend_env.backend, backend_env.config, backend_env.storage_path

    await backend.add(memory_context(config, "alpha"), "Alpha keeps notes")
    assert [
        result["memory"] for result in (await backend.search(memory_context(config, "alpha"), "Alpha", limit=5)).results
    ] == [
        "Alpha keeps notes",
    ]
    assert await backend.get(memory_context(config, "alpha"), "unknown-id") is None

    assert not (storage_path / "team_memory").exists()


@pytest.mark.asyncio
async def test_a_member_still_reads_its_teams_store_after_a_teammate_turns_memory_off(backend_env: BackendEnv) -> None:
    backend, config = backend_env.backend, backend_env.config
    await backend.store_conversation(
        memory_context(config, ("alpha", "beta"), "session-team"),
        [{"role": "user", "content": "Quarterly metrics reviewed"}],
    )

    config.agents["beta"].memory_backend = "none"

    results = (await backend.search(memory_context(config, "alpha"), "Quarterly", limit=5)).results
    assert [result["memory"] for result in results] == ["Quarterly metrics reviewed"]


@pytest.mark.asyncio
@pytest.mark.parametrize("selector", ["file", "mem0"])
async def test_builtin_contract_preserves_automatic_redaction_and_scope(
    tmp_path: Path,
    selector: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Automatic saves redact before storage; neither adapter leaks the team turn to a nonmember."""
    config = _contract_config(tmp_path, selector)
    paths = runtime_paths_for(config)
    _, create_memory = fake_mem0_stores()
    monkeypatch.setattr("mindroom.memory._backend.create_memory_instance", create_memory)
    await store_conversation_memory(
        "Release approved.\nUse API key: my-secret-key for the local endpoint.",
        ["beta", "alpha"],
        "session-team",
        config,
        paths,
        thread_history=[make_visible_message(sender="@user:localhost", body="Earlier question")],
        user_id="@user:localhost",
        team_name="pair",
    )
    [result] = (await search_agent_memories("Release", "alpha", config, paths)).results
    assert result["user_id"] == "team_alpha+beta"
    assert "Release approved" in result["memory"]
    assert "my-secret-key" not in result["memory"]
    assert "Earlier question" not in result["memory"]
    assert (await search_agent_memories("Release", "gamma", config, paths)).results == []


def test_unbound_plugin_is_not_a_builtin(tmp_path: Path) -> None:
    config = _contract_config(tmp_path, "plugin:notes")
    with pytest.raises(MemoryBackendUnavailableError, match="Memory backend unavailable"):
        resolve_memory_backend("alpha", config, runtime_paths_for(config))


def test_resolve_memory_backend_maps_scopes_to_adapters(tmp_path: Path) -> None:
    config = _contract_config(tmp_path, "file")
    config.agents["beta"].memory_backend = "mem0"
    runtime_paths = runtime_paths_for(config)

    assert isinstance(resolve_memory_backend("alpha", config, runtime_paths), FileMemoryBackend)
    assert isinstance(resolve_memory_backend("beta", config, runtime_paths), Mem0MemoryBackend)
    assert isinstance(resolve_memory_backend(["alpha", "alpha"], config, runtime_paths), FileMemoryBackend)
    assert isinstance(resolve_memory_backend(["alpha", "beta"], config, runtime_paths), Mem0MemoryBackend)

    config.agents["alpha"].memory_backend = "none"
    assert resolve_memory_backend("alpha", config, runtime_paths) is None
    assert resolve_memory_backend(["alpha", "alpha"], config, runtime_paths) is None
