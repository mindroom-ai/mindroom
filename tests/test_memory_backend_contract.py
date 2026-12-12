"""Contract tests running the same behavior against built-in and external memory backends."""
# ruff: noqa: D103

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import pytest
import pytest_asyncio

from mindroom.config.agent import AgentConfig, TeamConfig
from mindroom.config.main import Config
from mindroom.config.plugin import PluginEntryConfig
from mindroom.constants import resolve_runtime_paths
from mindroom.memory._backend import resolve_memory_backend
from mindroom.memory._mem0_backend import Mem0MemoryBackend
from mindroom.memory.contracts import MemoryBackendUnavailableError
from mindroom.memory.file_backend import FileMemoryBackend
from mindroom.memory.functions import search_agent_memories, store_conversation_memory
from mindroom.memory.shared import MemoryNotFoundError
from mindroom.plugin_check import check_plugin, imports_outside_plugin_api
from tests.memory_plugin_support import PROVIDER_SOURCE, bound_memory_plugins, write_memory_plugin
from tests.memory_test_support import fake_mem0_stores, memory_context
from tests.runtime_fixture_helpers import bind_runtime_paths, runtime_paths_for
from tests.support.turn_mocks import make_visible_message

if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from pathlib import Path

    from mindroom.memory.contracts import MemoryCallContext, MemoryProvider
    from mindroom.tool_system.plugins import ConfigPlugins
    from tests.memory_test_support import FakeMem0ScopedMemory


@dataclass
class BackendEnv:
    """One backend and the config it serves."""

    backend: MemoryProvider
    config: Config


@dataclass
class _BuiltinEnv(BackendEnv):
    stores: dict[Path, FakeMem0ScopedMemory]


@dataclass
class _PluginEnv(BackendEnv):
    plugins: ConfigPlugins
    root: Path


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
    config.teams = {"pair": TeamConfig(display_name="Pair", role="Collaborate", agents=["beta", "alpha"])}
    return config


def _builtin_env(tmp_path: Path, selector: str) -> _BuiltinEnv:
    config = _contract_config(tmp_path, selector)
    stores, create_memory = fake_mem0_stores()
    backend: MemoryProvider = (
        FileMemoryBackend() if selector == "file" else Mem0MemoryBackend(create_memory=create_memory)
    )
    return _BuiltinEnv(backend, config, stores)


@pytest.fixture(params=["file", "mem0"])
def builtin_env(request: pytest.FixtureRequest, tmp_path: Path) -> _BuiltinEnv:
    return _builtin_env(tmp_path, request.param)


@pytest_asyncio.fixture(params=["file", "mem0", "plugin:notes"])
async def backend_env(request: pytest.FixtureRequest, tmp_path: Path) -> AsyncIterator[BackendEnv]:
    if request.param != "plugin:notes":
        yield _builtin_env(tmp_path, request.param)
        return
    config = _contract_config(tmp_path, "plugin:notes")
    paths = runtime_paths_for(config)
    root = write_memory_plugin(tmp_path / "notes", PROVIDER_SOURCE)
    config.plugins = [PluginEntryConfig(path=str(root), settings={"capabilities": {"stores_conversations": True}})]
    async with bound_memory_plugins(config, paths) as plugins:
        backend = resolve_memory_backend("alpha", config, paths, plugins=plugins)
        assert backend is not None
        yield _PluginEnv(backend, config, plugins, root)


def _team_context(config: Config, team: str) -> MemoryCallContext:
    caller = tuple(sorted(config.teams[team].agents))
    return replace(memory_context(config, caller, "store_conversation", f"session-{team}"), team_name=team)


@pytest.mark.asyncio
@pytest.mark.parametrize("backend_env", ["plugin:notes"], indirect=True)
async def test_public_memory_plugin_conforms_without_private_imports(backend_env: BackendEnv) -> None:
    assert isinstance(backend_env, _PluginEnv)
    assert check_plugin(backend_env.root).name == "notes"
    assert not imports_outside_plugin_api(backend_env.root)
    backend, config, view = backend_env.backend, backend_env.config, backend_env.plugins
    assert view.generation.memory is not None
    assert backend is view.generation.memory.backend("notes", view)
    alpha = memory_context(config, "alpha", "add")
    await backend.add(alpha, "Alpha fact")
    [result] = await backend.list_all(replace(alpha, operation="list_all"), limit=1)
    saved_id = result["id"]
    saved = await backend.get(replace(alpha, operation="get"), saved_id)
    assert saved is not None
    assert saved["memory"] == "Alpha fact"
    assert await backend.get(memory_context(config, "beta", "get"), saved_id) is None


@pytest.mark.asyncio
async def test_add_search_get_update_delete_roundtrip(backend_env: BackendEnv) -> None:
    backend, config = backend_env.backend, backend_env.config

    assert backend.capabilities.stores_conversations
    added = await backend.add(memory_context(config, "alpha", "add"), "Prefers green tea in the morning")
    assert added.status == "created"
    results = (
        await backend.search(memory_context(config, "alpha", "search"), "green tea", limit=5, editable=True)
    ).results
    assert [result["memory"] for result in results] == ["Prefers green tea in the morning"]
    memory_id = results[0]["id"]

    loaded = await backend.get(memory_context(config, "alpha", "get"), memory_id)
    assert loaded is not None
    assert loaded["memory"] == "Prefers green tea in the morning"

    await backend.update(memory_context(config, "alpha", "update"), memory_id, "Prefers black coffee instead")
    updated = await backend.get(memory_context(config, "alpha", "get"), memory_id)
    assert updated is not None
    assert updated["memory"] == "Prefers black coffee instead"

    await backend.delete(memory_context(config, "alpha", "delete"), memory_id)
    assert await backend.get(memory_context(config, "alpha", "get"), memory_id) is None
    assert (await backend.search(memory_context(config, "alpha", "search"), "black coffee", limit=5)).results == []
    with pytest.raises(MemoryNotFoundError):
        await backend.delete(memory_context(config, "alpha", "delete"), memory_id)
    with pytest.raises(MemoryNotFoundError):
        await backend.update(memory_context(config, "alpha", "update"), memory_id, "Missing note")


@pytest.mark.asyncio
async def test_list_all_returns_only_agent_scope(backend_env: BackendEnv) -> None:
    backend, config = backend_env.backend, backend_env.config

    await backend.add(memory_context(config, "alpha", "add"), "Alpha fact one")
    await backend.add(memory_context(config, "alpha", "add"), "Alpha fact two")
    await backend.add(memory_context(config, "beta", "add"), "Beta fact")

    alpha_memories = await backend.list_all(memory_context(config, "alpha", "list_all"), limit=10)
    assert sorted(memory["memory"] for memory in alpha_memories) == ["Alpha fact one", "Alpha fact two"]
    [limited] = await backend.list_all(memory_context(config, "alpha", "list_all"), limit=1)
    assert limited in alpha_memories
    [limited_search] = (await backend.search(memory_context(config, "alpha", "search"), "Alpha fact", limit=1)).results
    assert limited_search["id"] in {memory["id"] for memory in alpha_memories}
    beta_memories = await backend.list_all(memory_context(config, "beta", "list_all"), limit=10)
    assert [memory["memory"] for memory in beta_memories] == ["Beta fact"]


@pytest.mark.asyncio
async def test_agent_scope_memories_invisible_to_other_agents(backend_env: BackendEnv) -> None:
    backend, config = backend_env.backend, backend_env.config

    await backend.add(memory_context(config, "alpha", "add"), "Alpha secret preference")
    assert (await backend.search(memory_context(config, "beta", "search"), "Alpha secret", limit=5)).results == []

    alpha_results = (await backend.search(memory_context(config, "alpha", "search"), "Alpha secret", limit=5)).results
    assert len(alpha_results) == 1
    memory_id = alpha_results[0]["id"]
    assert await backend.get(memory_context(config, "beta", "get"), memory_id) is None
    with pytest.raises(MemoryNotFoundError):
        await backend.update(memory_context(config, "beta", "update"), memory_id, "Hijacked by beta")


@pytest.mark.asyncio
async def test_single_agent_conversation_memory_stays_member_scoped(backend_env: BackendEnv) -> None:
    backend, config = backend_env.backend, backend_env.config

    await backend.store_conversation(
        memory_context(config, "alpha", "store_conversation", "session-solo"),
        [{"role": "user", "content": "Alpha solo reflection"}],
    )

    alpha_results = (await backend.search(memory_context(config, "alpha", "search"), "Alpha solo", limit=5)).results
    assert [result["memory"] for result in alpha_results] == ["Alpha solo reflection"]
    assert (await backend.search(memory_context(config, "beta", "search"), "Alpha solo", limit=5)).results == []


@pytest.mark.asyncio
async def test_a_team_turn_writes_once_to_the_one_store_every_member_reads_and_edits(backend_env: BackendEnv) -> None:
    backend, config = backend_env.backend, backend_env.config

    for turn in ("Quarterly metrics reviewed", "Quarterly budget approved", "Quarterly hiring paused"):
        await backend.store_conversation(
            _team_context(config, "pair"),
            [{"role": "user", "content": turn}],
        )
    found = {
        result["memory"]: result["id"]
        for result in (
            await backend.search(memory_context(config, "alpha", "search"), "Quarterly", limit=5, editable=True)
        ).results
    }

    await backend.update(
        memory_context(config, "alpha", "update"),
        found["Quarterly metrics reviewed"],
        "Quarterly metrics reviewed twice",
    )
    await backend.delete(memory_context(config, "beta", "delete"), found["Quarterly budget approved"])

    for member in ("alpha", "beta"):
        results = (await backend.search(memory_context(config, member, "search"), "Quarterly", limit=5)).results
        assert sorted(result["memory"] for result in results) == [
            "Quarterly hiring paused",
            "Quarterly metrics reviewed twice",
        ]
        assert await backend.list_all(memory_context(config, member, "list_all"), limit=10) == []


@pytest.mark.asyncio
async def test_builtin_memory_scopes_and_store_layout(builtin_env: _BuiltinEnv) -> None:
    backend, config = builtin_env.backend, builtin_env.config
    assert backend.capabilities.supports_entrypoint_context is isinstance(backend, FileMemoryBackend)
    assert not backend.capabilities.supports_scope_hint
    await backend.store_conversation(_team_context(config, "pair"), [{"role": "user", "content": "Shared note"}])
    [result] = (await backend.search(memory_context(config, "alpha", "search"), "Shared note", limit=5)).results
    assert result["user_id"] == "team_alpha+beta"

    storage_path = runtime_paths_for(config).storage_root
    # Mem0 keeps every team's scope in one store; file memory gives each team its own directory.
    is_mem0 = isinstance(backend, Mem0MemoryBackend)
    team_store = storage_path / "team_memory" if is_mem0 else storage_path / "team_memory" / "team_alpha+beta"
    assert team_store.is_dir()
    assert not any((storage_path / "agents").glob("*/memory_files"))
    holding = {root for root, store in builtin_env.stores.items() if (await store.get_all())["results"]}
    assert holding == ({team_store} if is_mem0 else set())

    alpha = memory_context(config, "alpha", "store_conversation", "session-solo")
    await backend.store_conversation(alpha, [{"role": "user", "content": "Personal note"}])
    [personal] = (await backend.search(replace(alpha, operation="search"), "Personal", limit=5)).results
    assert personal["user_id"] == "agent_alpha"


@pytest.mark.asyncio
async def test_a_member_never_sees_edits_or_deletes_another_teams_memories(backend_env: BackendEnv) -> None:
    """Each member reaches only its own teams' scopes."""
    backend, config = backend_env.backend, backend_env.config
    config.teams["other"] = TeamConfig(display_name="Other", role="Collaborate", agents=["beta", "gamma"])
    await backend.store_conversation(
        _team_context(config, "pair"),
        [{"role": "user", "content": "Pair roadmap drafted"}],
    )
    await backend.store_conversation(
        _team_context(config, "other"),
        [{"role": "user", "content": "Other roadmap drafted"}],
    )
    (other,) = (await backend.search(memory_context(config, "gamma", "search"), "roadmap", limit=5)).results

    alpha_results = (await backend.search(memory_context(config, "alpha", "search"), "roadmap", limit=5)).results
    assert [result["memory"] for result in alpha_results] == ["Pair roadmap drafted"]
    assert await backend.get(memory_context(config, "alpha", "get"), other["id"]) is None
    with pytest.raises(MemoryNotFoundError):
        await backend.update(memory_context(config, "alpha", "update"), other["id"], "Other roadmap rewritten")
    with pytest.raises(MemoryNotFoundError):
        await backend.delete(memory_context(config, "alpha", "delete"), other["id"])

    beta_results = (await backend.search(memory_context(config, "beta", "search"), "roadmap", limit=5)).results
    assert sorted(result["memory"] for result in beta_results) == ["Other roadmap drafted", "Pair roadmap drafted"]
    assert [
        result["memory"]
        for result in (await backend.search(memory_context(config, "gamma", "search"), "roadmap", limit=5)).results
    ] == [
        "Other roadmap drafted",
    ]


@pytest.mark.asyncio
async def test_builtin_reads_create_no_team_store(builtin_env: _BuiltinEnv) -> None:
    backend, config = builtin_env.backend, builtin_env.config

    await backend.add(memory_context(config, "alpha", "add"), "Alpha keeps notes")
    assert [
        result["memory"]
        for result in (await backend.search(memory_context(config, "alpha", "search"), "Alpha", limit=5)).results
    ] == [
        "Alpha keeps notes",
    ]
    assert await backend.get(memory_context(config, "alpha", "get"), "unknown-id") is None

    assert not (runtime_paths_for(config).storage_root / "team_memory").exists()


@pytest.mark.asyncio
async def test_a_member_still_reads_its_teams_store_after_a_teammate_turns_memory_off(
    builtin_env: _BuiltinEnv,
) -> None:
    backend, config = builtin_env.backend, builtin_env.config
    await backend.store_conversation(
        _team_context(config, "pair"),
        [{"role": "user", "content": "Quarterly metrics reviewed"}],
    )

    config.agents["beta"].memory_backend = "none"

    results = (await backend.search(memory_context(config, "alpha", "search"), "Quarterly", limit=5)).results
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
