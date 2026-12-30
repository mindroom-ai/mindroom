"""The bundled graph provider through package discovery, ordinary dispatch, and primary storage."""

from __future__ import annotations

import asyncio
import sqlite3
import subprocess
import sys
import threading
from contextlib import asynccontextmanager, closing
from dataclasses import replace
from datetime import UTC, datetime
from types import SimpleNamespace
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

import pytest
from google import genai
from google.genai.errors import ServerError
from graphiti_core.helpers import semaphore_gather
from graphiti_core.prompts.dedupe_edges import EdgeDuplicate
from graphiti_core.prompts.dedupe_nodes import NodeResolutions
from graphiti_core.prompts.extract_edges import ExtractedEdges
from graphiti_core.prompts.extract_nodes import ExtractedEntities, SummarizedEntities
from structlog.testing import capture_logs

from mindroom import plugin_graph
from mindroom.agent_loop.helper import HelperResult
from mindroom.background_tasks import wait_for_background_tasks
from mindroom.bundled_plugins.graph_memory.memory import create_memory_backend
from mindroom.config.agent import AgentConfig
from mindroom.config.ai_policy import AIPolicyConfig
from mindroom.config.main import Config
from mindroom.custom_tools.memory import MemoryTools
from mindroom.embeddings import ollama_embedder, vertex_ai_embedder
from mindroom.embeddings.health_state import (
    INERT_EMBEDDER_HEALTH_RECORDER,
    capture_embedder_health_recorder,
    get_embedder_failure,
    publish_embedder_health_config,
)
from mindroom.history.storage import new_scope_session
from mindroom.history.types import HistoryScope
from mindroom.knowledge_graph import clients as graph_clients
from mindroom.knowledge_graph import store as graph_store
from mindroom.knowledge_graph.scope import graph_scope_for_storage
from mindroom.llm.usage import HelperUsage, RunMetrics
from mindroom.memory import functions as memory
from mindroom.memory.contracts import (
    MemoryBackendUnavailableError,
    MemoryCallContext,
    MemoryExposure,
    MemoryPolicyError,
)
from mindroom.memory.runtime import retire_memory
from mindroom.memory.shared import MemoryNotFoundError, MemoryResult
from mindroom.message_target import MessageTarget
from mindroom.orchestration.config_updates import ConfigUpdatePlan
from mindroom.orchestrator import _MultiAgentOrchestrator
from mindroom.plugin_check import check_plugin, imports_outside_plugin_api, resolve_plugin_root
from mindroom.plugin_graph import ScopedGraph, memory_state_root
from mindroom.providers import registry as provider_registry
from mindroom.redaction import REDACTED
from mindroom.reply_turn.locked_turn import LockedTurns
from mindroom.session_storage.agent_storage import create_session_storage
from mindroom.tool_system.runtime_context import live_config_context, tool_runtime_context
from mindroom.tool_system.worker_routing import build_requester_execution_identity
from tests.authorization_helpers import make_test_tool_runtime_context
from tests.fakes.scripted_model import ScriptedModel
from tests.memory_plugin_support import bound_memory_plugins
from tests.runtime_fixture_helpers import test_runtime_paths
from tests.support.sessions import seed_session_row
from tests.support.turn_inputs import message_origin
from tests.support.turn_mocks import make_visible_message
from tests.test_knowledge_graph_store import _HashEmbedder

if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from pathlib import Path

    from graphiti_core import Graphiti
    from graphiti_core.prompts.models import Message
    from pydantic import BaseModel

    from mindroom.constants import RuntimePaths
    from mindroom.embeddings.health_state import EmbedderHealthRecorder
    from mindroom.knowledge_graph.scope import GraphScope
    from mindroom.llm.provider import ModelProvider, ModelRequest, StreamEvent
    from mindroom.tool_system.runtime_context import ToolRuntimeContext

_PLUGIN = "python:mindroom.bundled_plugins.graph_memory"
_SELECTOR = "plugin:graph_memory"
_ALICE = "@alice:example.test"
_BOB = "@bob:example.test"


def _config(*, selected: bool = True, with_model: bool = True) -> Config:
    return Config.model_validate(
        {
            "agents": {
                "alpha": {"display_name": "Alpha Assistant"},
                "beta": {"display_name": "Beta"},
                "private": {"display_name": "Private", "private": {"per": "user"}},
            },
            "models": {"extract": {"provider": "openai", "id": "synthetic-extractor"}},
            "memory": {"backend": _SELECTOR if selected else "file"},
            "knowledge_graph": {"model": "extract"} if with_model else {},
            "plugins": [{"path": _PLUGIN}],
        },
    )


def _read_context(config: Config, paths: RuntimePaths) -> MemoryCallContext:
    return MemoryCallContext(
        backend=_SELECTOR,
        caller="alpha",
        operation="search",
        config=config,
        runtime_paths=paths,
        identity=None,
        session_id=None,
        requester_id=_ALICE,
        scope=None,
        room_state_events_querier=None,
    )


def _empty_graph(ctx: MemoryCallContext) -> None:
    scope = graph_scope_for_storage(ctx.config, plugin_graph._memory_storage(ctx), ctx.identity)
    (ctx.runtime_paths.storage_root / "graph_memory" / "relate" / scope.graph_name).mkdir(parents=True)


async def _matching_notes(config: Config, paths: RuntimePaths, *, count: int = 3) -> list[MemoryResult]:
    args = ("alpha", config, paths)
    for text in ("Project Atlas note", "Project grocery note", "Project calendar note")[:count]:
        await memory.add_agent_memory(text, *args)
    return await memory.list_all_agent_memories(*args)


@asynccontextmanager
async def _turn(config: Config, paths: RuntimePaths, agent: str = "alpha") -> AsyncIterator[ToolRuntimeContext]:
    async with bound_memory_plugins(config, paths) as plugins:
        turn = make_test_tool_runtime_context(
            agent_name=agent,
            config=config,
            runtime_paths=paths,
            plugins=plugins,
            client=MagicMock(),
            target=MessageTarget("!room:test", "$src", "$thread", None, "session"),
            requester_id=_ALICE,
            conversation_reader=MagicMock(),
            relations=MagicMock(),
        )
        with tool_runtime_context(turn):
            yield turn


def test_graph_memory_import_is_lazy(tmp_path: Path) -> None:
    """Importing and calling the provider factory do not import the optional graph stack."""
    script = """
import asyncio
import sys
from pathlib import Path
from mindroom.constants import resolve_runtime_paths
from mindroom.bundled_plugins.graph_memory.memory import create_memory_backend

async def main():
    paths = resolve_runtime_paths(config_path=Path(sys.argv[1]) / 'config.yaml', process_env={})
    provider = await create_memory_backend({}, paths)
    await provider.aclose()

asyncio.run(main())
assert not {'graphiti_core', 'relate'} & sys.modules.keys()
"""
    command = [sys.executable, "-c", script, str(tmp_path)]
    subprocess.run(command, capture_output=True, text=True, check=True, timeout=15)


@pytest.mark.asyncio
async def test_bundled_package_is_strict_opt_in_and_lazy(tmp_path: Path) -> None:
    """Load the package even without optional dependencies or an extraction model."""
    root = resolve_plugin_root(_PLUGIN)
    assert check_plugin(root).name == "graph_memory"
    assert not imports_outside_plugin_api(root)

    paths = test_runtime_paths(tmp_path)
    unselected = _config(selected=False)
    with patch.object(graph_store, "ensure_tool_deps", side_effect=ImportError("optional dependency")) as install:
        async with bound_memory_plugins(unselected, paths) as plugins:
            assert [plugin.name for plugin in plugins.loaded_plugins] == ["graph_memory"]
            assert plugins.generation.memory is None
        config = _config(with_model=False)
        async with _turn(config, paths):
            assert memory.memory_capabilities("alpha", config, paths).stores_conversations
            assert await memory.list_all_agent_memories("alpha", config, paths) == []
        install.assert_not_called()
    assert not paths.storage_root.exists()


@pytest.mark.asyncio
async def test_store_ignores_missing_blank_or_non_user_final_message(tmp_path: Path) -> None:
    """Only the final nonblank user message is eligible for graph ingestion."""
    config, paths = _config(), test_runtime_paths(tmp_path)
    backend = await create_memory_backend({}, paths)
    ctx = replace(_read_context(config, paths), operation="store_conversation")
    try:
        with patch.object(ScopedGraph, "ingest") as ingest:
            await backend.store_conversation(ctx, [])
            for role, content in [("user", " \n "), ("assistant", "Mira leads Project Atlas")]:
                await backend.store_conversation(
                    ctx,
                    [{"role": "user", "content": "Earlier prompt"}, {"role": role, "content": content}],
                )
            ingest.assert_not_awaited()
    finally:
        await backend.aclose()


@pytest.mark.asyncio
async def test_exact_notes_survive_restart_and_generation_change(tmp_path: Path) -> None:
    """Persist edits by ID, handle duplicates, and keep explicit writes out of Graphiti."""
    config, paths = _config(), test_runtime_paths(tmp_path)
    args = ("alpha", config, paths)
    with patch.object(graph_store, "ensure_tool_deps", side_effect=AssertionError) as install:
        async with _turn(config, paths):
            results = await asyncio.gather(*(memory.add_agent_memory("Green tea", *args) for _ in range(2)))
            assert sorted(result.status for result in results if result is not None) == ["created", "duplicate"]
            await memory.add_agent_memory("Green tea with mint", *args)
            note, *_ = (await memory.search_agent_memories("green tea", *args, editable=True, limit=1)).results
            assert note["memory"] == "Green tea"
            note_id = note["id"]
            assert await memory.get_agent_memory(note_id, *args) == note
            with pytest.raises(MemoryBackendUnavailableError):
                await memory.update_agent_memory(note_id, "Green tea with mint", *args)
            assert await memory.get_agent_memory(note_id, *args) == note
            await memory.update_agent_memory(note_id, "Black coffee", *args)
        config.knowledge_graph.generation = 1
        async with _turn(config, paths):
            edited = await memory.get_agent_memory(note_id, *args)
            assert edited is not None
            assert edited["memory"] == "Black coffee"
            assert await memory.get_agent_memory(note_id, "beta", config, paths) is None
            await memory.delete_agent_memory(note_id, *args)
            assert await memory.get_agent_memory(note_id, *args) is None
            with pytest.raises(MemoryNotFoundError):
                await memory.delete_agent_memory(note_id, *args)
        install.assert_not_called()


@pytest.mark.asyncio
async def test_shared_notes_use_exact_agent_name_and_not_requester(tmp_path: Path) -> None:
    """Names with the same host state path own separate notebooks, while one shared agent serves both requesters."""
    config, paths = _config(), test_runtime_paths(tmp_path)
    config.agents["alpha_"] = config.agents["alpha"].model_copy()
    args, other = ("alpha", config, paths), ("alpha_", config, paths)
    bob = build_requester_execution_identity(agent_name="alpha", runtime_paths=paths, requester_id=_BOB)
    async with _turn(config, paths):
        await memory.add_agent_memory("Project Atlas note", *args)
        [note] = await memory.list_all_agent_memories(*args, execution_identity=bob)
        assert await memory.get_agent_memory(note["id"], *other) is None
        result = await memory.add_agent_memory("Project Atlas note", *other)
        assert result is not None
        assert result.status == "created"
        await memory.update_agent_memory(note["id"], "Project Atlas edited", *args, execution_identity=bob)
        [changed] = await memory.list_all_agent_memories(*args)
        assert changed == {"id": note["id"], "memory": "Project Atlas edited"}
        with pytest.raises(MemoryNotFoundError):
            await memory.delete_agent_memory(note["id"], *other)
        await memory.delete_agent_memory(note["id"], *args, execution_identity=bob)
        assert await memory.list_all_agent_memories(*args) == []
        [unaffected] = await memory.list_all_agent_memories(*other)
        assert unaffected["memory"] == note["memory"]


@pytest.mark.asyncio
async def test_private_notes_require_requester_and_never_fall_back(tmp_path: Path) -> None:
    """One requester's IDs cannot read or mutate the other requester's notes."""
    config, paths = _config(), test_runtime_paths(tmp_path)
    args = ("private", config, paths)
    alice, bob = (
        build_requester_execution_identity(agent_name="private", runtime_paths=paths, requester_id=who)
        for who in (_ALICE, _BOB)
    )
    async with _turn(config, paths) as turn:
        await memory.add_agent_memory("Alice note", *args, execution_identity=alice)
        [note] = await memory.list_all_agent_memories(*args, execution_identity=alice)
        assert await memory.list_all_agent_memories(*args, execution_identity=bob) == []
        assert await memory.get_agent_memory(note["id"], *args, execution_identity=bob) is None
        with pytest.raises(MemoryNotFoundError):
            await memory.delete_agent_memory(note["id"], *args, execution_identity=bob)
        with pytest.raises(MemoryPolicyError):
            await memory.add_agent_memory("No requester", *args, source=memory.MemorySource(turn.plugins, None))
        with pytest.raises(MemoryPolicyError):
            await memory.store_conversation_memory("Team prompt", ["alpha", "beta"], "session", config, paths)


@pytest.mark.asyncio
@pytest.mark.parametrize(("query", "limit"), [(" ", 1), ("?!", 1), ("Atlas", 0)])
async def test_noop_search_still_requires_authority(tmp_path: Path, query: str, limit: int) -> None:
    """The backend must refuse a retired agent even if there is nothing to search."""
    config, paths = _config(), test_runtime_paths(tmp_path)
    live = config.model_copy(deep=True)
    del live.agents["alpha"]
    async with _turn(config, paths) as turn:
        with tool_runtime_context(replace(turn, config_provider=lambda: live)), pytest.raises(MemoryPolicyError):
            await memory.search_agent_memories(query, "alpha", config, paths, limit=limit)


def test_memory_state_root_reports_filesystem_outages(tmp_path: Path) -> None:
    """State resolution reports a backend outage, not a policy denial or a raw error."""
    ctx = _read_context(_config(), test_runtime_paths(tmp_path))
    with (
        patch.object(plugin_graph, "resolve_agent_storage", side_effect=PermissionError),
        pytest.raises(MemoryBackendUnavailableError),
    ):
        memory_state_root(ctx)


def test_memory_owner_directory_cannot_link_to_a_sibling(tmp_path: Path) -> None:
    """A notebook cannot resolve through a link even when the target stays inside primary state."""
    ctx = _read_context(_config(), test_runtime_paths(tmp_path))
    root = memory_state_root(ctx)
    sibling = root.with_name("another-owner")
    sibling.mkdir(parents=True)
    root.symlink_to(sibling, target_is_directory=True)
    with pytest.raises(MemoryPolicyError):
        memory_state_root(ctx)


def test_memory_owner_rechecks_live_private_scope(tmp_path: Path) -> None:
    """An existing identity cannot continue using shared storage after the agent becomes private."""
    config, paths = _config(), test_runtime_paths(tmp_path)
    identity = build_requester_execution_identity(agent_name="alpha", runtime_paths=paths, requester_id=_ALICE)
    ctx = replace(_read_context(config, paths), identity=identity)
    live = config.model_copy(deep=True)
    live.agents["alpha"].private = live.agents["private"].private
    assert memory_state_root(ctx) != memory_state_root(replace(ctx, config=live))
    with live_config_context(lambda: live), pytest.raises(MemoryPolicyError):
        memory_state_root(ctx)


@pytest.mark.asyncio
async def test_graph_preflight_reports_filesystem_outages(tmp_path: Path) -> None:
    """The scoped graph also reports outages before opening a store."""
    paths = test_runtime_paths(tmp_path)
    ctx = _read_context(_config(), paths)
    graph = ScopedGraph(paths)
    resolve = type(paths.storage_root).resolve

    def fail_graph_root(path: Path, *, strict: bool = False) -> Path:
        if path.name == "relate":
            raise PermissionError
        return resolve(path, strict=strict)

    with (
        patch.object(type(paths.storage_root), "resolve", fail_graph_root),
        pytest.raises(MemoryBackendUnavailableError),
    ):
        await graph.search(ctx, "Atlas", limit=1)
    await graph.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize(("limit", "note_count", "notes_returned"), [(3, 3, 2), (1, 3, 1), (3, 1, 1), (3, 0, 0)])
async def test_search_balances_notes_and_facts_before_exposing(
    tmp_path: Path,
    limit: int,
    note_count: int,
    notes_returned: int,
) -> None:
    """Even a full page of loose note matches leaves room for learned facts, unless there is just one slot."""
    config, paths = _config(), test_runtime_paths(tmp_path)
    exposures: list[MemoryExposure] = []
    facts = [(f"f{i}", f"Learned fact {i}") for i in range(limit)]
    async with _turn(config, paths) as turn:
        notes = await _matching_notes(config, paths, count=note_count)
        with (
            patch.object(ScopedGraph, "search", return_value=facts) as search_graph,
            tool_runtime_context(replace(turn, _memory_exposures=exposures)),
        ):
            result = await memory.search_agent_memories("Project Borealis", "alpha", config, paths, limit=limit)
        search_graph.assert_awaited_once()
        assert search_graph.call_args.kwargs["limit"] == limit
    shown_notes = notes[:notes_returned]
    shown_facts = facts[: limit - notes_returned]
    assert result.results == [*shown_notes, *({"memory": text} for _, text in shown_facts)]
    assert result.degraded_reason is None
    assert exposures == [
        *(MemoryExposure(_SELECTOR, note["id"]) for note in shown_notes),
        *(MemoryExposure(_SELECTOR, f"fact:{fact_id}") for fact_id, _ in shown_facts),
    ]


@pytest.mark.asyncio
@pytest.mark.usefixtures("atlas_prompt")
@pytest.mark.parametrize("deny", ["notes", "graph"])
@pytest.mark.parametrize("recall", [False, True])
async def test_search_denial_is_not_partial_success(tmp_path: Path, deny: str, recall: bool) -> None:
    """Only automatic embedding-policy denial returns a notice, without exposing either source."""
    config, paths = _config(), test_runtime_paths(tmp_path)
    args = ("alpha", config, paths)
    live = config.model_copy(deep=True)
    exposures: list[MemoryExposure] = []
    async with _turn(config, paths) as turn:
        await _matching_notes(config, paths)
        if deny == "notes":
            del live.agents["alpha"]
        else:
            await memory.store_conversation_memory(_ATLAS_FACT, "alpha", "session", config, paths)
            assert (await memory.search_agent_memories("Project Atlas", *args)).results[-1] == {"memory": _ATLAS_FACT}
            live.ai_policy = AIPolicyConfig(default="any", purposes={"embedding": []})
        with tool_runtime_context(replace(turn, config_provider=lambda: live, _memory_exposures=exposures)):
            search = memory.build_memory_prompt_parts if recall else memory.search_agent_memories
            if deny == "graph" and recall:
                parts = await memory.build_memory_prompt_parts("Project Atlas", *args)
                assert parts.transient_turn_context == (
                    "Graph memory recall was denied by embedding policy; do not assume stored memories were checked."
                )
                outcome = await memory.search_agent_memories("Project Atlas", *args, recall=True)
                assert outcome.results == []
                assert outcome.degraded_reason == parts.transient_turn_context
            else:
                with pytest.raises(MemoryPolicyError):
                    await search("Project Atlas", *args)
            if not recall:
                assert await MemoryTools(*args).memory("search", query="Project Atlas", limit=1) == (
                    "Failed to search memories: Memory access denied."
                )
    assert exposures == []


@pytest.mark.asyncio
async def test_search_reports_graph_outage_but_not_total_note_outage(tmp_path: Path) -> None:
    """A healthy notes search can degrade independently of graph storage."""
    config, paths = _config(), test_runtime_paths(tmp_path)
    args = ("alpha", config, paths)
    exposures: list[MemoryExposure] = []
    ctx = _read_context(config, paths)
    async with _turn(config, paths) as turn:
        notes = await _matching_notes(config, paths)
        _empty_graph(ctx)
        with (
            patch.object(graph_store, "ensure_tool_deps", side_effect=ImportError),
            tool_runtime_context(replace(turn, _memory_exposures=exposures)),
        ):
            result = await MemoryTools(*args).memory("search", query="Project Atlas", limit=1)
            assert "Learned graph facts could not be searched" in result
            assert "Project Atlas note" in result
            parts = await memory.build_memory_prompt_parts("Project Atlas", *args)
            assert "do not assume they were checked" in parts.transient_turn_context
            assert "Project Atlas note" in parts.transient_turn_context
            expected = [MemoryExposure(_SELECTOR, note["id"]) for note in notes]
            assert exposures == [expected[0], *expected]

            (memory_state_root(ctx) / "graph-memory-notes.sqlite3").write_text("broken database", encoding="utf-8")
            assert await MemoryTools(*args).memory("search", query="Project Atlas") == (
                "Failed to search memories: Memory backend unavailable."
            )
            with pytest.raises(MemoryBackendUnavailableError):
                await memory.build_memory_prompt_parts("Project Atlas", *args)
            assert exposures == [expected[0], *expected]


@pytest.mark.asyncio
@pytest.mark.parametrize("serving_failure", [None, "serving credentials rejected"])
async def test_scoped_search_cannot_change_serving_embedder_health(tmp_path: Path, serving_failure: str | None) -> None:
    """A detached graph with an equal config neither sets nor clears serving health."""
    config, paths = _config(), test_runtime_paths(tmp_path / "detached")
    ctx = _read_context(config, paths)
    _empty_graph(ctx)
    graph = ScopedGraph(paths)
    serving = config.model_copy(deep=True)
    publish_embedder_health_config(serving, new_lifetime=True)
    assert capture_embedder_health_recorder(serving).record(serving_failure)

    def build(
        pinned: Config,
        _paths: RuntimePaths,
        *,
        health_recorder: EmbedderHealthRecorder | None = None,
        **_attempt_options: object,
    ) -> _HashEmbedder:
        recorder = health_recorder or capture_embedder_health_recorder(pinned)
        recorder.record("detached credentials rejected" if serving_failure is None else None)
        return _HashEmbedder()

    try:
        with patch.object(graph_store, "create_configured_embedder", side_effect=build) as create:
            assert await graph.search(ctx, "Atlas", limit=1) == []
        create.assert_called_once()
        assert create.call_args.kwargs["health_recorder"] is INERT_EMBEDDER_HEALTH_RECORDER
        assert callable(create.call_args.kwargs["check_attempt"])
        assert get_embedder_failure() == serving_failure
    finally:
        await graph.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("prompt", ["I lead Project Atlas", "  /usr/local/bin/tool belongs to Project Atlas  "])
async def test_completed_handoff_keeps_raw_prompt_without_attribution(tmp_path: Path, prompt: str) -> None:
    """Neither the managed sender nor the requester becomes a person inferred from the handoff."""
    config, paths = _config(), test_runtime_paths(tmp_path)
    origin = message_origin(sender_id=_BOB, requester_id=_ALICE, sender_entity_name="beta")

    async with _turn(config, paths, "private") as turn:
        locked = LockedTurns(MagicMock(runtime_paths=paths))
        locked.deps.runtime.config = config
        locked.deps.runtime.orchestrator.effective_policy_config.side_effect = lambda: locked.deps.runtime.config
        queue = locked.memory_persistence(
            agent_name="private",
            config=config,
            plugins=turn.plugins,
            turn_id="turn",
            memory_exposures=None,
            session_id="session",
            execution_identity=turn.execution_identity,
            prompt=prompt,
            thread_history=(),
            user_id=_ALICE,
            hook_source=None,
            origin=origin,
        )
        assert queue is not None
        with patch.object(graph_store.GraphitiStore, "add_episode", autospec=True) as add:
            queue()
            assert await wait_for_background_tasks(timeout=5, owner=locked.deps.runtime)
        add.assert_awaited_once()
        _, scope, episode, usage = add.await_args.args
        assert episode.body == prompt
        assert all(entity.kind != "person" for entity in episode.known_entities)
        assert scope.agent_name == "private"
        assert scope.execution_identity == turn.execution_identity
        assert (usage.requester_id, usage.execution_identity, usage.session_id) == (
            _ALICE,
            turn.execution_identity,
            "session",
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("already_running", [False, True])
async def test_completed_graph_save_checks_incoming_scope_before_publication(
    tmp_path: Path,
    already_running: bool,
) -> None:
    """Bot teardown sees incoming privacy, even in a pending save that inherited the old tool context."""
    config, paths = _config(), test_runtime_paths(tmp_path)
    runtime = _MultiAgentOrchestrator(paths, config=config)
    incoming = config.model_copy(deep=True)
    incoming.agents["alpha"] = AgentConfig.model_validate({"display_name": "Alpha", "private": {"per": "user"}})
    ready, resume = threading.Event(), threading.Event()
    locked = LockedTurns(MagicMock(runtime_paths=paths))
    locked.deps.runtime.config = config
    locked.deps.runtime.orchestrator = runtime

    def prepare(*_args: object) -> None:
        ready.set()
        assert not already_running or resume.wait(5)

    async with _turn(config, paths) as turn:
        runtime._plugin_generation = turn.plugins.generation
        queue = locked.memory_persistence(
            agent_name="alpha",
            config=config,
            plugins=turn.plugins,
            turn_id="turn",
            memory_exposures=None,
            session_id="session",
            execution_identity=turn.execution_identity,
            prompt="Mira leads Project Atlas",
            thread_history=(),
            user_id=_ALICE,
            hook_source=None,
            origin=message_origin(sender_id=_ALICE, requester_id=_ALICE),
        )
        assert queue is not None
        stop_boundary = RuntimeError("synthetic bot stop boundary")

        async def stop(*_args: object, **_kwargs: object) -> None:
            assert runtime.config is config
            assert runtime.effective_policy_config() is incoming
            if not already_running:
                queue()
            resume.set()
            assert await wait_for_background_tasks(timeout=5, owner=locked.deps.runtime)
            raise stop_boundary

        with (
            tool_runtime_context(replace(turn, config_provider=lambda: runtime.config)),
            patch.object(runtime.fleet, "stop", side_effect=stop),
            patch.object(graph_store, "ensure_tool_deps", side_effect=prepare) as install,
            patch.object(
                graph_clients.MindRoomLLMClient,
                "_extract",
                new_callable=AsyncMock,
                return_value={
                    "extracted_entities": [],
                    "edges": [],
                    "summaries": [],
                    "entity_resolutions": [],
                },
            ) as extract,
        ):
            try:
                if already_running:
                    queue()
                    assert await asyncio.to_thread(ready.wait, 5)
                with pytest.raises(RuntimeError, match="synthetic bot stop boundary"):
                    await runtime._apply_config_update_plan(config, ConfigUpdatePlan(new_config=incoming))
            finally:
                resume.set()
        assert runtime.config is runtime.effective_policy_config() is config
        extract.assert_not_awaited()
        assert install.call_count == int(already_running)


@pytest.mark.asyncio
@pytest.mark.parametrize("revoke", ["scope", "purpose", "principal"])
async def test_scoped_extraction_rechecks_policy_at_dispatch(tmp_path: Path, revoke: str) -> None:
    """The final guard runs after adapter preparation, without exposing any extraction request."""
    config, paths = _config(), test_runtime_paths(tmp_path)
    live = config
    ready, resume = asyncio.Event(), asyncio.Event()
    sent = MagicMock()

    async def stream(request: ModelRequest) -> AsyncIterator[StreamEvent]:
        ready.set()
        await resume.wait()
        if revoke == "scope":
            await request.on_send({})
        else:
            assert request.check_dispatch is not None
            request.check_dispatch()
        sent()
        for event in ():
            yield event

    adapter = ScriptedModel([])
    graph = ScopedGraph(paths)
    ctx = replace(_read_context(config, paths), session_id="session")
    try:
        with (
            patch.object(adapter, "stream", new=stream),
            patch.object(provider_registry, "_build_adapter", return_value=adapter),
            live_config_context(lambda: live),
        ):
            ingest = asyncio.create_task(graph.ingest(ctx, "Mira leads Project Atlas"))
            try:
                await asyncio.wait_for(ready.wait(), 5)
                live = config.model_copy(deep=True)
                if revoke == "scope":
                    live.agents["alpha"] = AgentConfig.model_validate(
                        {"display_name": "Alpha", "private": {"per": "user"}},
                    )
                elif revoke == "purpose":
                    live.ai_policy = AIPolicyConfig(default="any", purposes={"memory": []})
                else:
                    live.agents["alpha"].allow_ai_tags = []
                resume.set()
                with pytest.raises(MemoryPolicyError):
                    await ingest
            finally:
                resume.set()
                await asyncio.gather(ingest, return_exceptions=True)
        sent.assert_not_called()
    finally:
        await graph.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize(("revoke_at", "attempts"), [("construction", 0), ("retry", 1), (None, 2)])
async def test_scoped_vertex_attempts_recheck_policy(
    tmp_path: Path,
    revoke_at: str | None,
    attempts: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Only allowed requests reach Vertex after SDK setup or a retry backoff."""
    config, paths = _config(), test_runtime_paths(tmp_path)
    config.memory.embedder.provider = "vertex_ai"
    ctx = _read_context(config, paths)
    _empty_graph(ctx)
    live = config
    denied = config.model_copy(update={"ai_policy": AIPolicyConfig(default="any", purposes={"embedding": []})})
    send = AsyncMock()
    aio = SimpleNamespace(aclose=AsyncMock(), models=SimpleNamespace(embed_content=send))
    client = SimpleNamespace(aio=aio, close=MagicMock())

    async def respond(**_kwargs: object) -> SimpleNamespace:
        nonlocal live
        if send.await_count == 1:
            if revoke_at == "retry":
                live = denied
            raise ServerError(503, {"message": "temporary synthetic failure"})
        return SimpleNamespace(embeddings=[SimpleNamespace(values=[0.1])])

    def sdk(**_kwargs: object) -> object:
        nonlocal live
        if revoke_at == "construction":
            live = denied
        return client

    send.side_effect = respond
    monkeypatch.setattr(vertex_ai_embedder, "_RETRY_BASE_SECONDS", 0)
    monkeypatch.setattr(genai, "Client", sdk)
    graph = ScopedGraph(paths)
    try:
        with live_config_context(lambda: live):
            if revoke_at is None:
                assert await graph.search(ctx, "Atlas", limit=1) == []
            else:
                with pytest.raises(MemoryPolicyError):
                    await graph.search(ctx, "Atlas", limit=1)
        assert send.await_count == attempts
        aio.aclose.assert_awaited_once()
        client.close.assert_called_once()
    finally:
        await graph.aclose()


@pytest.mark.asyncio
async def test_cancelled_vertex_sdk_construction_closes_owned_transport(tmp_path: Path) -> None:
    """A client built after cancellation is still closed on the graph loop, before releasing the graph."""
    config, paths = _config(), test_runtime_paths(tmp_path)
    config.memory.embedder.provider = "vertex_ai"
    ctx = _read_context(config, paths)
    _empty_graph(ctx)
    started, release, built = threading.Event(), threading.Event(), threading.Event()
    runtime_loop = asyncio.get_running_loop()

    async def aclose() -> None:
        assert asyncio.get_running_loop() is not runtime_loop
        assert built.is_set()

    aio = SimpleNamespace(aclose=AsyncMock(side_effect=aclose), models=SimpleNamespace(embed_content=AsyncMock()))
    client = SimpleNamespace(aio=aio, close=MagicMock())

    def sdk(**_kwargs: object) -> object:
        started.set()
        assert release.wait(5)
        built.set()
        return client

    graph = ScopedGraph(paths)
    with patch.object(genai, "Client", side_effect=sdk):
        lookup = asyncio.create_task(graph.search(ctx, "Atlas", limit=1))
        try:
            assert await asyncio.to_thread(started.wait, 3)
            lookup.cancel()
            # Closing is the final physical owner release and cannot overtake the cancelled lease.
            close = asyncio.create_task(graph.aclose())
            with pytest.raises(TimeoutError):
                await asyncio.wait_for(asyncio.shield(close), 0.1)
        finally:
            release.set()
            await asyncio.gather(lookup, return_exceptions=True)
            await graph.aclose()
    aio.models.embed_content.assert_not_awaited()
    aio.aclose.assert_awaited_once()
    client.close.assert_called_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("parallel", ["batch", "graphiti"])
async def test_scoped_embedding_failure_joins_siblings_before_ollama_close(tmp_path: Path, parallel: str) -> None:
    """Both per-text workers and Graphiti's parallel batches settle before an owned transport closes."""
    config, paths = _config(), test_runtime_paths(tmp_path)
    config.memory.embedder.provider = "ollama"
    ctx = _read_context(config, paths)
    _empty_graph(ctx)
    started = asyncio.Event()
    settled = False

    async def embed(*, model: str, input: str) -> object:  # noqa: A002
        del model
        nonlocal settled
        if input == "fail":
            await started.wait()
            msg = "synthetic outage"
            raise OSError(msg)
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            await asyncio.sleep(0)
            settled = True

    async def close() -> None:
        assert settled

    client = SimpleNamespace(embed=AsyncMock(side_effect=embed), close=AsyncMock(side_effect=close))
    live = config

    async def search_edges(
        _store: graph_store.GraphitiStore,
        _query: str,
        _limit: int,
        graphiti: Graphiti,
        *,
        current: bool,
    ) -> list[object]:
        assert current
        if parallel == "batch":
            await graphiti.embedder.create_batch(["slow", "fail"])
        else:

            async def revoke() -> None:
                nonlocal live
                await started.wait()
                live = config.model_copy(
                    update={"ai_policy": AIPolicyConfig(default="any", purposes={"embedding": []})},
                )
                await graphiti.embedder.create_batch(["fail"])

            # Match Graphiti's two parallel batches for resolved and invalidated edges.
            await semaphore_gather(graphiti.embedder.create_batch(["slow"]), revoke())
        pytest.fail("Embedding should have failed")

    graph = ScopedGraph(paths)
    try:
        with (
            patch.object(ollama_embedder, "AsyncClient", return_value=client),
            patch.object(graph_store.GraphitiStore, "_search_edges", new=search_edges),
            live_config_context(lambda: live),
            pytest.raises(
                MemoryBackendUnavailableError if parallel == "batch" else plugin_graph.GraphEmbeddingDeniedError,
            ),
        ):
            await graph.search(ctx, "Atlas", limit=1)
        client.close.assert_awaited_once()
        assert settled
    finally:
        await graph.aclose()


@pytest.mark.asyncio
async def test_embedder_close_neither_opens_nor_closes_injected_clients() -> None:
    """The close hooks do not construct clients and only own transports created by the adapter."""
    ollama = AsyncMock()
    vertex = SimpleNamespace(aio=AsyncMock(), close=MagicMock())
    with (
        patch.object(ollama_embedder, "AsyncClient") as new_ollama,
        patch.object(genai, "Client") as sdk,
    ):
        for async_client, client in ((None, None), (ollama, vertex)):
            await ollama_embedder.OllamaEmbedder("synthetic", "http://localhost", async_client=async_client).aclose()
            await vertex_ai_embedder.VertexAIEmbedder(
                "synthetic",
                INERT_EMBEDDER_HEALTH_RECORDER,
                client=client,
            ).aclose()
        new_ollama.assert_not_called()
        sdk.assert_not_called()
    ollama.close.assert_not_awaited()
    vertex.aio.aclose.assert_not_awaited()
    vertex.close.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("retired_agent", ["alpha", "beta"])
async def test_new_client_waits_for_native_close_and_rechecks_scope(tmp_path: Path, retired_agent: str) -> None:
    """Even a cancelled close drains the native handle before any same-path client can reopen it."""
    config, paths = _config(), test_runtime_paths(tmp_path)
    ctx = _read_context(config, paths)
    _empty_graph(ctx)
    first, second = ScopedGraph(paths), ScopedGraph(paths)
    closing, release = threading.Event(), threading.Event()
    live = config
    native_close = graph_clients.MindRoomRelateDriver.close

    async def pause_close(driver: graph_clients.MindRoomRelateDriver) -> None:
        closing.set()
        assert await asyncio.to_thread(release.wait, 10)
        await native_close(driver)

    with patch.object(graph_store, "create_configured_embedder", return_value=_HashEmbedder()):
        assert await first.search(ctx, "Atlas", limit=1) == []
        with patch.object(graph_clients.MindRoomRelateDriver, "close", pause_close):
            close = asyncio.create_task(first.aclose())
            repeat = asyncio.create_task(first.aclose())
            try:
                assert await asyncio.to_thread(closing.wait, 10)
                close.cancel()
                with live_config_context(lambda: live):
                    pending = asyncio.create_task(second.search(ctx, "Atlas", limit=1))
                await asyncio.sleep(0)  # It reached the closing owner's wait, before any graph work.
                assert not close.done()
                assert not repeat.done()
                assert not pending.done()
                live = config.model_copy(deep=True)
                del live.agents[retired_agent]
            finally:
                release.set()
                cancelled, repeated = await asyncio.gather(close, repeat, return_exceptions=True)
            assert isinstance(cancelled, asyncio.CancelledError)
            assert repeated is None
            if retired_agent == "alpha":
                with pytest.raises(MemoryPolicyError):
                    await asyncio.wait_for(pending, 10)
            else:
                assert await asyncio.wait_for(pending, 10) == []
        assert await second.search(ctx, "Atlas", limit=1) == []
        await second.aclose()
        await first.aclose()
        with pytest.raises(MemoryBackendUnavailableError):
            await first.search(ctx, "", limit=0)


_ATLAS_FACT = "Mira leads Project Atlas"
_OLD_ATLAS_FACT = "Mira previously led Project Atlas"


@pytest.fixture
def atlas_prompt(monkeypatch: pytest.MonkeyPatch) -> AsyncMock:
    """Use a deterministic extractor with one current and one superseded native graph edge."""
    seen = AsyncMock()

    async def extract(
        _client: graph_clients.MindRoomLLMClient,
        messages: list[Message],
        response_model: type[BaseModel] | None,
    ) -> dict[str, object]:
        if response_model is ExtractedEntities:
            await seen("\n".join(message.content for message in messages))
            return {
                "extracted_entities": [
                    {"name": "Mira", "entity_type_id": 1},
                    {"name": "Project Atlas", "entity_type_id": 8},
                ],
            }
        if response_model is ExtractedEdges:
            return {
                "edges": [
                    {
                        "source_entity_name": "Mira",
                        "target_entity_name": "Project Atlas",
                        "relation_type": "LEADS",
                        "fact": description,
                        "valid_at": datetime(2026, 1, 1, tzinfo=UTC).isoformat(),
                        "invalid_at": invalidated,
                    }
                    for description, invalidated in (
                        (_OLD_ATLAS_FACT, "2026-02-01T00:00:00+00:00"),
                        (_ATLAS_FACT, None),
                    )
                ],
            }
        return {
            NodeResolutions: {"entity_resolutions": []},
            EdgeDuplicate: {"duplicate_facts": [], "contradicted_facts": []},
            SummarizedEntities: {"summaries": []},
        }[response_model]

    monkeypatch.setattr(graph_store, "create_configured_embedder", lambda *_args, **_kwargs: _HashEmbedder())
    monkeypatch.setattr(graph_clients.MindRoomLLMClient, "_extract", extract)
    return seen


@pytest.mark.asyncio
@pytest.mark.parametrize("agent", ["alpha", "private"])
async def test_recall_uses_learned_facts_from_the_completed_prompt(
    tmp_path: Path,
    agent: str,
    atlas_prompt: AsyncMock,
) -> None:
    """Recall a current native edge without an explicit note that could mask a graph miss."""
    config, paths = _config(), test_runtime_paths(tmp_path)
    config.agents[f"{agent}_"] = config.agents[agent].model_copy()
    args = (agent, config, paths)
    prompt = f"{_ATLAS_FACT}\npassword: unlogged-synthetic-value"
    history = [
        make_visible_message(sender=_ALICE, body="Exclude my history"),
        make_visible_message(sender="@assistant:example.test", body="Exclude this assistant response"),
    ]
    exposures: list[MemoryExposure] = []
    async with _turn(config, paths, agent) as turn:
        await memory.store_conversation_memory(prompt, agent, "session", config, paths, history, _ALICE)
        atlas_prompt.assert_awaited_once()
        (text,) = atlas_prompt.await_args.args
        assert "Always extract the speaker" not in text
        assert "speaker listed below as an agent" not in text
        assert "Do not guess who wrote this text" in text
        assert _ATLAS_FACT in text
        assert f"password: {REDACTED}" in text
        assert "unlogged-synthetic-value" not in text
        assert "Exclude my history" not in text
        assert "Exclude this assistant response" not in text

        with tool_runtime_context(replace(turn, _memory_exposures=exposures)):
            parts = await memory.build_memory_prompt_parts("Project Atlas", *args)
        assert _ATLAS_FACT in parts.transient_turn_context
        assert _OLD_ATLAS_FACT not in parts.transient_turn_context
        [exposure] = exposures
        assert exposure.backend == _SELECTOR
        assert exposure.token.startswith("fact:")
        with patch.object(ScopedGraph, "search", side_effect=AssertionError("editable search called the graph")):
            assert not (await memory.search_agent_memories("Project Atlas", *args, editable=True)).results
        assert "[id=?] " + _ATLAS_FACT in await MemoryTools(*args).memory("search", query="Project Atlas", limit=1)
        assert (await memory.search_agent_memories("Project Atlas", f"{agent}_", config, paths)).results == []
        bob = build_requester_execution_identity(agent_name=agent, runtime_paths=paths, requester_id=_BOB)
        outcome = await memory.search_agent_memories("Project Atlas", *args, execution_identity=bob)
        assert outcome.results == ([] if agent == "private" else [{"memory": _ATLAS_FACT}])
        assert outcome.degraded_reason is None
    await _assert_generation_reuse(config, paths, agent, _ATLAS_FACT)
    assert not (paths.storage_root / "knowledge_graph").exists()


@pytest.mark.asyncio
async def test_cancelled_note_write_keeps_retiring_provider_alive(tmp_path: Path) -> None:
    """Cancellation cannot release the provider before the SQLite writer settles, even if repeated."""
    config, paths = _config(), test_runtime_paths(tmp_path)
    args = ("alpha", config, paths)
    path = memory_state_root(_read_context(config, paths)) / "graph-memory-notes.sqlite3"
    entered, finished = threading.Event(), threading.Event()
    connect = sqlite3.connect

    class ObservedConnection(sqlite3.Connection):
        def execute(self, sql: str, *args: object) -> sqlite3.Cursor:
            if sql == "BEGIN IMMEDIATE":
                entered.set()
            return super().execute(sql, *args)

        def close(self) -> None:
            super().close()
            finished.set()

    async with _turn(config, paths) as turn:
        await memory.add_agent_memory("existing note", *args)
        with closing(connect(path)) as lock, patch.object(ScopedGraph, "aclose", autospec=True) as close:
            lock.execute("BEGIN IMMEDIATE")
            with patch.object(sqlite3, "connect", side_effect=lambda path: connect(path, factory=ObservedConnection)):
                write = asyncio.create_task(memory.add_agent_memory("accepted note", *args))
                try:
                    assert await asyncio.to_thread(entered.wait, 3)
                    await retire_memory(turn.plugins.generation)
                    for _ in range(2):
                        write.cancel()
                        await asyncio.sleep(0)
                    close.assert_not_awaited()
                    assert not write.done()
                    assert not finished.is_set()
                finally:
                    lock.rollback()
                    (result,) = await asyncio.gather(write, return_exceptions=True)
                assert isinstance(result, asyncio.CancelledError)
            close.assert_awaited_once()
            assert finished.is_set()
            assert lock.execute("SELECT content FROM notes ORDER BY rowid").fetchall() == [
                ("existing note",),
                ("accepted note",),
            ]


@pytest.mark.asyncio
async def test_scoped_ingestion_leaves_handles_for_cold_recall(tmp_path: Path, atlas_prompt: AsyncMock) -> None:
    """Eight blocked writes on distinct graphs cannot consume the entire pool."""
    config, paths = _config(), test_runtime_paths(tmp_path)
    names = [f"writer{i}" for i in range(graph_store._MAX_OPEN_GRAPHS)]
    config.agents.update(dict.fromkeys(names, config.agents["alpha"]))
    async with _turn(config, paths):
        await memory.store_conversation_memory(_ATLAS_FACT, "alpha", "session", config, paths)
    atlas_prompt.assert_awaited_once()
    graph = ScopedGraph(paths)
    ctx = _read_context(config, paths)
    entered: set[str] = set()
    capacity = len(names) // 2
    loop = asyncio.get_running_loop()
    full, admitted_after_cancel = asyncio.Event(), asyncio.Event()
    hold = asyncio.Event()  # Waited on only on the graph loop.

    async def ingest(_store: graph_store.GraphitiStore, scope: GraphScope, *_: object) -> None:
        entered.add(scope.agent_name)
        if len(entered) == capacity:
            loop.call_soon_threadsafe(full.set)
        if len(entered) == capacity + 1:
            loop.call_soon_threadsafe(admitted_after_cancel.set)
        await hold.wait()

    try:
        with patch.object(graph_store.GraphitiStore, "_add_episode", new=ingest):
            writes = {
                name: asyncio.create_task(graph.ingest(replace(ctx, caller=name, session_id="session"), "Atlas"))
                for name in names
            }
            try:
                await asyncio.wait_for(full.wait(), 5)
                [(_, fact)] = await asyncio.wait_for(graph.search(ctx, "Atlas", limit=1), 5)
                assert fact == _ATLAS_FACT
                active = entered.copy()
                assert len(active) == capacity
                queued = writes[next(name for name in names if name not in active)]
                queued.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await queued
                writes[next(iter(active))].cancel()
                await asyncio.wait_for(admitted_after_cancel.wait(), 3)
                assert len(entered) == capacity + 1
            finally:
                for write in writes.values():
                    write.cancel()
                await asyncio.gather(*writes.values(), return_exceptions=True)
    finally:
        await graph.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("cancelled", [False, True])
async def test_retiring_binding_keeps_graph_write_alive(
    tmp_path: Path,
    atlas_prompt: AsyncMock,
    cancelled: bool,
) -> None:
    """A successor can search, but retirement cannot outlive the old extraction's cancellation cleanup."""
    config, paths = _config(), test_runtime_paths(tmp_path)
    args = ("alpha", config, paths)
    extracting, resume, cleaning, settled = (asyncio.Event() for _ in range(4))

    async def pause(_text: str) -> None:
        extracting.set()
        try:
            await resume.wait()
        except asyncio.CancelledError:
            cleaning.set()
            await resume.wait()
            settled.set()
            raise

    atlas_prompt.side_effect = pause
    async with _turn(config, paths) as first, asyncio.TaskGroup() as tasks:
        save = tasks.create_task(memory.store_conversation_memory(_ATLAS_FACT, "alpha", "session", config, paths))
        try:
            await asyncio.wait_for(extracting.wait(), timeout=10)
            async with _turn(config, paths):
                before = await memory.search_agent_memories("Project Atlas", *args)
                assert before.results == []
                assert before.degraded_reason is None
                await retire_memory(first.plugins.generation)
                with patch.object(ScopedGraph, "aclose", autospec=True, side_effect=ScopedGraph.aclose) as close:
                    if cancelled:
                        save.cancel()
                        await asyncio.wait_for(cleaning.wait(), 5)
                        save.cancel()
                        await asyncio.sleep(0)
                        close.assert_not_awaited()
                        assert not save.done()
                    resume.set()
                    if cancelled:
                        with pytest.raises(asyncio.CancelledError):
                            await save
                        assert settled.is_set()
                    else:
                        await save
                    close.assert_awaited_once()
                after = await memory.search_agent_memories("Project Atlas", *args)
                assert after.results == ([] if cancelled else [{"memory": _ATLAS_FACT}])
        finally:
            resume.set()


@pytest.mark.asyncio
async def test_parallel_edge_failure_drains_sibling_before_retiring_provider(
    tmp_path: Path,
    atlas_prompt: AsyncMock,
) -> None:
    """A real Graphiti edge-resolution failure joins the other extraction on the old provider's lease."""
    config, paths = _config(), test_runtime_paths(tmp_path)
    args = ("alpha", config, paths)
    started, failed, progress, cleaning, release, settled = (asyncio.Event() for _ in range(6))
    fixture_extract = graph_clients.MindRoomLLMClient._extract

    async def extract(
        client: graph_clients.MindRoomLLMClient,
        messages: list[Message],
        response_model: type[BaseModel] | None,
    ) -> dict[str, object]:
        if response_model is EdgeDuplicate:
            if started.is_set():
                failed.set()
                raise MemoryBackendUnavailableError
            started.set()
            try:
                await release.wait()
            finally:
                cleaning.set()
                progress.set()
                await release.wait()
                settled.set()
        result = await fixture_extract(client, messages, response_model)
        if response_model is ExtractedEdges:
            edges = result["edges"]
            assert isinstance(edges, list)
            for edge in edges:
                edge["fact"] += " alongside Robin"
        return result

    async with _turn(config, paths) as first:
        await memory.store_conversation_memory(_ATLAS_FACT, "alpha", "session", config, paths)
        atlas_prompt.assert_awaited_once()
        async with _turn(config, paths):
            assert (await memory.search_agent_memories("Atlas", *args)).results == [{"memory": _ATLAS_FACT}]
            with (
                patch.object(graph_clients.MindRoomLLMClient, "_extract", new=extract),
                patch.object(ScopedGraph, "aclose", autospec=True, side_effect=ScopedGraph.aclose) as close,
            ):
                save = asyncio.create_task(
                    memory.store_conversation_memory(
                        "Mira works with Robin",
                        "alpha",
                        "session",
                        config,
                        paths,
                        source=memory.MemorySource(first.plugins, None),
                    ),
                )
                save.add_done_callback(lambda _: progress.set())
                try:
                    await asyncio.wait_for(failed.wait(), 5)
                    await retire_memory(first.plugins.generation)
                    # Exactly one path must start before release: fixed cleanup or premature provider close.
                    await asyncio.wait_for(progress.wait(), 5)
                    assert cleaning.is_set()
                    assert not settled.is_set()
                    close.assert_not_awaited()
                finally:
                    release.set()
                    (result,) = await asyncio.gather(save, return_exceptions=True)
                assert isinstance(result, MemoryBackendUnavailableError)
                assert settled.is_set()
                close.assert_awaited_once()


async def _assert_generation_reuse(config: Config, paths: RuntimePaths, agent: str, fact: str) -> None:
    async def search() -> list[MemoryResult]:
        async with _turn(config, paths, agent):
            return (await memory.search_agent_memories("Project Atlas", agent, config, paths, limit=1)).results

    config.knowledge_graph.generation = 1
    assert await search() == []
    config.knowledge_graph.generation = 0
    assert await search() == [{"memory": fact}]


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["missing_model", "denied_model", "denied_embedder", "dependencies"])
async def test_store_failures_are_safe_without_logging_the_prompt(
    tmp_path: Path,
    failure: str,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """An unacknowledged extraction never looks like a successful write."""
    config, paths = _config(with_model=failure != "missing_model"), test_runtime_paths(tmp_path)
    live = config.model_copy(deep=True)
    denied = failure.startswith("denied_")
    if denied:
        live.ai_policy = AIPolicyConfig(
            default="any",
            purposes={"memory" if failure == "denied_model" else "embedding": []},
        )
    prompt = "Unlogged synthetic message"
    with (
        patch.object(graph_store, "ensure_tool_deps", side_effect=ImportError(prompt)) as install,
        capture_logs() as logs,
        live_config_context(lambda: live),
        pytest.raises(MemoryPolicyError if denied else MemoryBackendUnavailableError) as error,
        # Match a deferred call: it has a pinned provider and policy source, not an ambient turn.
    ):
        async with bound_memory_plugins(config, paths) as plugins:
            await memory.store_conversation_memory(
                prompt,
                "alpha",
                "session",
                config,
                paths,
                source=memory.MemorySource(plugins, None),
            )
    assert prompt not in str(error.value)
    assert prompt not in str(logs)
    assert prompt not in caplog.text
    assert install.call_count == (1 if failure == "dependencies" else 0)


@pytest.mark.asyncio
async def test_deferred_extraction_rechecks_model_policy_after_startup(tmp_path: Path) -> None:
    """A suspended deferred write cannot send to a model after live permission is withdrawn."""
    config, paths = _config(), test_runtime_paths(tmp_path)
    live = config

    def revoke(*_args: object) -> None:
        nonlocal live
        live = config.model_copy(update={"ai_policy": AIPolicyConfig(default="any", purposes={"memory": []})})

    with (
        patch.object(graph_store, "ensure_tool_deps", side_effect=revoke),
        patch.object(graph_clients, "complete_prompt", new_callable=AsyncMock) as complete,
        live_config_context(lambda: live),
        pytest.raises(MemoryPolicyError),
    ):
        async with bound_memory_plugins(config, paths) as plugins:
            await memory.store_conversation_memory(
                "Unlogged synthetic message",
                "alpha",
                "session",
                config,
                paths,
                source=memory.MemorySource(plugins, None),
            )
    complete.assert_not_called()


@pytest.mark.asyncio
async def test_open_graph_uses_each_bindings_model_and_runtime_loop(tmp_path: Path) -> None:
    """Two independent headless loops may reuse one open handle without sharing their model configuration."""
    paths = test_runtime_paths(tmp_path)
    first = _config()
    first.models["extract"].provider = "synthetic"
    second = first.model_copy(deep=True)
    second.models["extract"].id = "second-extractor"
    calls: list[tuple[asyncio.AbstractEventLoop, str]] = []
    store = create_session_storage("alpha", first, paths, None)
    seed_session_row(
        store,
        new_scope_session(session_id="session", scope=HistoryScope(kind="agent", scope_id="alpha")),
    )

    async def infer(
        provider: ModelProvider,
        _prompt: str,
        *,
        schema: type[BaseModel],
        **_kwargs: object,
    ) -> HelperResult:
        calls.append((asyncio.get_running_loop(), provider.identity.id))
        return HelperResult(
            content=schema.model_validate({"extracted_entities": [], "edges": []}),
            usage=HelperUsage(
                run_id=uuid4().hex,
                model=provider.identity.id,
                provider="synthetic",
                metrics=RunMetrics(),
            ),
        )

    async def run_second() -> asyncio.AbstractEventLoop:
        async with _turn(second, paths):
            await memory.store_conversation_memory("Second prompt", "alpha", "session", second, paths)
        return asyncio.get_running_loop()

    with (
        patch.object(graph_store, "create_configured_embedder", return_value=_HashEmbedder()),
        patch.object(graph_clients, "complete_prompt", infer),
    ):
        async with _turn(first, paths):
            await memory.store_conversation_memory("First prompt", "alpha", "session", first, paths)
            second_loop = await asyncio.to_thread(asyncio.run, run_second())
    assert set(calls) == {
        (asyncio.get_running_loop(), "synthetic-extractor"),
        (second_loop, "second-extractor"),
    }
