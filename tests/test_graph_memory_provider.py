"""The selected Graph provider serves its own scoped facts and exact notes, offline."""

from __future__ import annotations

import asyncio
import time
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, patch

import pytest
from graphiti_core.prompts.dedupe_edges import EdgeDuplicate
from graphiti_core.prompts.dedupe_nodes import NodeResolutions
from graphiti_core.prompts.extract_edges import ExtractedEdges
from graphiti_core.prompts.extract_nodes import ExtractedEntities, SummarizedEntities

from mindroom.coalescing.batch import requester_coalescing_key
from mindroom.config.agent import AgentPrivateConfig
from mindroom.config.knowledge_graph import KnowledgeGraphConfig
from mindroom.config.main import Config
from mindroom.config.models import ToolConfigEntry
from mindroom.constants import resolve_runtime_paths
from mindroom.history.request_messages import replayable_messages
from mindroom.knowledge_graph import store as graph_store_module
from mindroom.knowledge_graph.clients import MindRoomLLMClient
from mindroom.knowledge_graph.extraction import ENTITY_TYPES
from mindroom.knowledge_graph.ingestion import KnowledgeGraphIngestionWorker
from mindroom.knowledge_graph.scope import graph_scope
from mindroom.knowledge_graph.store import GraphitiStore, set_knowledge_graph_store
from mindroom.llm.message_meta import MessageMeta
from mindroom.llm.messages import Message, reauthorize_turn_memory
from mindroom.llm.provider import TurnCompleted
from mindroom.matrix.thread_history_result import ThreadHistoryResult
from mindroom.memory.contracts import MemoryBackendUnavailableError, MemoryPolicyError
from mindroom.memory.functions import (
    add_agent_memory,
    delete_agent_memory,
    get_agent_memory,
    list_all_agent_memories,
    search_agent_memories,
    update_agent_memory,
)
from mindroom.run_metadata_keys import GRAPH_MEMORY_INPUT_KEY
from mindroom.tool_system.runtime_context import live_config_context
from mindroom.tool_system.worker_routing import build_requester_execution_identity
from tests.fakes.scripted_model import Await, answer, calls, tool_call
from tests.response_runner_helpers import _target
from tests.support.turn_inputs import drain_coalescing
from tests.test_knowledge_graph_ingestion import T0, _FakeStore, _no_redactions, _pass, _run, _seed, _worker
from tests.test_knowledge_graph_store import _HashEmbedder, _seed_fact
from tests.test_reply_endings_characterization import _REQUESTER, _ROOM, _SOURCE, _dispatch_room_message, _turn
from tests.test_response_payload_preparation import _held, _preparation, _request

if TYPE_CHECKING:
    from pathlib import Path

    from mindroom.llm.runs import RunRecord
    from tests.test_reply_endings_characterization import _Turn


def _config(*, private: bool = False) -> Config:
    agent = {"display_name": "Mind", "memory_backend": "graph"}
    return Config.model_validate(
        {
            "agents": {"mind": {**agent, **({"private": {"per": "user"}} if private else {})}},
            "models": {"luna": {"provider": "openai", "id": "gpt-6-luna"}},
            "knowledge_graph": {"model": "luna", "ingest": {"idle_seconds": 1}},
        },
    )


def _extraction_result(kind: type, facts: list[str]) -> dict:
    people = [("Alice", "Person"), ("Orchard", "Organization")]
    return {
        ExtractedEntities: {
            "extracted_entities": [
                {"name": name, "entity_type_id": list(ENTITY_TYPES).index(label) + 1} for name, label in people
            ],
        },
        ExtractedEdges: {
            "edges": [
                {
                    "source_entity_name": "Alice",
                    "target_entity_name": "Orchard",
                    "relation_type": "WORKS_AT",
                    "fact": fact,
                    "valid_at": datetime.fromtimestamp(T0, UTC).isoformat(),
                }
                for fact in facts
            ],
        },
        EdgeDuplicate: {"duplicate_facts": [], "contradicted_facts": []},
        NodeResolutions: {"entity_resolutions": []},
        SummarizedEntities: {"summaries": []},
    }[kind]


@pytest.mark.asyncio
async def test_graph_ingestion_crud_and_restart(tmp_path: Path) -> None:  # noqa: PLR0915 - one end-to-end journey
    """A real graph learns originals once, and exact edits and forget survive a cursor retry and restart."""
    config = _config()
    paths = resolve_runtime_paths(config_path=tmp_path / "config.yaml", storage_path=tmp_path)
    scope = graph_scope("mind", config, paths, None)
    graph_facts = ["Alice works at Orchard", "Alice mentors at Orchard", "Alice interviews at Orchard"]

    def stamp(runs: list[RunRecord]) -> None:
        run = runs[-1]
        assert run.metadata is not None
        run.metadata[GRAPH_MEMORY_INPUT_KEY] = {
            "graph": scope.graph_name,
            "sender": "@alice:x",
            "sources": [["$human", "; ".join(graph_facts)]],
        }

    def extract(messages: list, kind: type) -> dict:
        text = " ".join(message.content for message in messages)
        assert "answer " not in text
        assert "Issue for" not in text
        assert "historical" not in text
        return _extraction_result(kind, graph_facts)

    extract_mock = AsyncMock(side_effect=extract)
    session = "!room:x:$thread"
    # Neither legacy runs nor unmarked new runs can become extraction input.
    _seed(config, paths, session, ["historical", "unmarked", "original"], at=T0, spacing=2, edit=stamp)
    options = {"runtime_paths": paths, "config_provider": lambda: config, "redacted_event_ids": _no_redactions}
    caller = ("mind", config, paths)
    with (
        patch.object(graph_store_module, "create_configured_embedder", return_value=_HashEmbedder()),
        patch.object(MindRoomLLMClient, "_extract", new=extract_mock),
    ):
        store = GraphitiStore(lambda: config, paths, asyncio.get_running_loop())
        set_knowledge_graph_store(store)
        try:
            worker = KnowledgeGraphIngestionWorker(**options, store=store)
            assert await _pass(worker, config, now=T0 + 20)
            facts = await list_all_agent_memories(*caller)
            assert {item["memory"] for item in facts} == set(graph_facts)
            work = next(item for item in facts if item["memory"] == graph_facts[0])
            mentor = next(item for item in facts if item["memory"] == graph_facts[1])
            assert work["id"].startswith("gf:")
            # An explicit save can shadow a fact learned from an earlier turn.
            saved = graph_facts[2]
            learned = next(item["id"] for item in facts if item["memory"] == saved)
            await add_agent_memory(saved, *caller)
            [visible] = [item for item in await list_all_agent_memories(*caller) if item["memory"] == saved]
            assert visible["id"].startswith("gn_")
            await delete_agent_memory(visible["id"], *caller)
            assert await get_agent_memory(learned, *caller) is None
            assert _ids(await list_all_agent_memories(*caller)) == {work["id"], mentor["id"]}
            assert (await search_agent_memories("Orchard", *caller)).degraded_reason is None
            assert (await add_agent_memory("Orbit checklist\n- Pack @ noon!", *caller)).status == "created"
            notes = await search_agent_memories("checklist", *caller)
            note = notes.results[0]
            assert note["id"].startswith("gn_")
            assert await get_agent_memory(note["id"], *caller) == note
            await update_agent_memory(note["id"], "Orbit checklist\n- Pack at dusk!", *caller)
            await update_agent_memory(work["id"], "Alice works remotely", *caller)
            replacement = await get_agent_memory(work["id"], *caller)
            assert replacement is not None
            assert replacement["memory"] == "Alice works remotely"
            assert "metadata" not in replacement  # Never cite old evidence for corrected text.
            await delete_agent_memory(work["id"], *caller)
            assert await get_agent_memory(work["id"], *caller) is None
        finally:
            set_knowledge_graph_store(None)
            await store.close()
        extracted = extract_mock.await_count
        # Crash window: the episode committed, but its cursor did not. Replay still sees that original source ID.
        cursor = paths.storage_root / "knowledge_graph" / "ingestion" / f"{scope.graph_name}.json"
        cursor.unlink()
        store = GraphitiStore(lambda: config, paths, asyncio.get_running_loop())
        set_knowledge_graph_store(store)
        try:
            assert await _pass(
                KnowledgeGraphIngestionWorker(**options, store=store),
                config,
                now=T0 + 30,
            )
            assert extract_mock.await_count == extracted
            assert _ids(await list_all_agent_memories(*caller)) == {mentor["id"], note["id"]}
            await delete_agent_memory(note["id"], *caller)
            await add_agent_memory("An exact note remains after a graph reset", *caller)
            config = config.model_copy(
                update={"knowledge_graph": config.knowledge_graph.model_copy(update={"generation": 1})},
            )
            caller = ("mind", config, paths)
            assert graph_scope("mind", config, paths, None) != scope
            assert await _pass(
                KnowledgeGraphIngestionWorker(**options, store=store),
                config,
                now=T0 + 40,
            )
            assert extract_mock.await_count == extracted
            assert [row["memory"] for row in await list_all_agent_memories(*caller)] == [
                "An exact note remains after a graph reset",
            ]
        finally:
            set_knowledge_graph_store(None)
            await store.close()


def _ids(rows: list[dict]) -> set[str]:
    return {row["id"] for row in rows}


@pytest.mark.asyncio
async def test_current_validity_applies_before_the_limit(tmp_path: Path) -> None:
    """A future invalidation is still current, but past and not-yet-valid hits cannot fill the limit."""
    config = _config()
    paths = resolve_runtime_paths(config_path=tmp_path / "config.yaml", storage_path=tmp_path)
    scope = graph_scope("mind", config, paths, None)
    past = datetime.now(UTC) - timedelta(days=1)
    future = past + timedelta(days=2)
    with patch.object(graph_store_module, "create_configured_embedder", return_value=_HashEmbedder()):
        store = GraphitiStore(lambda: config, paths, asyncio.get_running_loop())
        set_knowledge_graph_store(store)
        try:
            current = await _seed_fact(
                store,
                scope,
                fact="active umbrella",
                source_description="memory_human: a",
                valid_at=past,
                invalid_at=future,
            )
            await _seed_fact(
                store,
                scope,
                fact="red striped umbrella",
                source_description="memory_human: b",
                valid_at=past,
                invalid_at=past,
            )
            await _seed_fact(
                store,
                scope,
                fact="new red striped umbrella",
                source_description="memory_human: c",
                valid_at=future,
            )
            caller = ("mind", config, paths)
            assert _ids(await list_all_agent_memories(*caller, limit=1)) == {f"gf:{current}"}
            hits = await search_agent_memories("red striped umbrella", *caller, limit=1)
            assert hits.degraded_reason is None
            assert _ids(hits.results) == {f"gf:{current}"}
        finally:
            set_knowledge_graph_store(None)
            await store.close()


@pytest.mark.asyncio
async def test_private_notes_are_requester_local_and_work_without_a_store(tmp_path: Path) -> None:
    """A store outage still gives keyword notes without falling back to shared or revoked scopes."""
    config = _config(private=True)
    paths = resolve_runtime_paths(config_path=tmp_path / "config.yaml", storage_path=tmp_path)
    caller = ("mind", config, paths)
    alice, bob = (
        build_requester_execution_identity(agent_name="mind", runtime_paths=paths, requester_id=f"@{user}:matrix.test")
        for user in ("alice", "bob")
    )
    with pytest.raises(MemoryPolicyError):
        await add_agent_memory("Invisible note", *caller)
    await add_agent_memory("Orchard note", *caller, execution_identity=alice)
    found = await search_agent_memories("Orchard", *caller, execution_identity=alice)
    assert found.degraded_reason == "graph search is unavailable"
    assert found.results[0]["memory"] == "Orchard note"
    assert not (await search_agent_memories("Orchard", *caller, execution_identity=bob)).results
    note_id = found.results[0]["id"]
    assert await get_agent_memory(note_id, *caller, execution_identity=bob) is None
    with pytest.raises(MemoryBackendUnavailableError):
        await delete_agent_memory(note_id, *caller, execution_identity=alice)
    assert await get_agent_memory(note_id, *caller, execution_identity=alice) == found.results[0]
    revoked = _new_generation(config)
    with live_config_context(lambda: revoked), pytest.raises(MemoryPolicyError):
        await search_agent_memories("Orchard", *caller, execution_identity=alice)


def _new_generation(config: Config) -> Config:
    return config.model_copy(update={"knowledge_graph": config.knowledge_graph.model_copy(update={"generation": 1})})


def test_revoked_recall_is_removed_from_replay_with_opaque_reasoning() -> None:
    """Storage round trips preserve a paused message's authorization token, not its right to replay."""
    scope_reference = "graph:a"
    recall = Message(
        role="user",
        content="ephemeral orchid",
        ephemeral=True,
        meta=MessageMeta(turn_memory_token=scope_reference),
    )
    paused = _run("turn", "!room:x:$thread", T0, agent="mind")
    paused = replace(
        paused,
        messages=[
            *paused.messages[:1],
            recall,
            Message(
                role="assistant",
                content="Public answer",
                reasoning_content="ephemeral orchid",
                provider_data={"signed": "secret"},
            ),
        ],
    )
    assert reauthorize_turn_memory(paused.messages, "graph:a") is paused.messages
    for messages in (reauthorize_turn_memory(paused.messages, "graph:b"), replayable_messages([paused])):
        assert len(messages) == 2
        assert messages[-1].content == "Public answer"
        assert messages[-1].provider_data is None
        assert messages[-1].reasoning_content is None


def _enable_matrix_graph(turn: _Turn, *, private: bool = False) -> None:
    config = turn.bot.config
    config.knowledge_graph = KnowledgeGraphConfig(model="default", ingest={"idle_seconds": 1})
    agent = config.agents["general"]
    agent.memory_backend = "graph"
    if private:
        agent.private = AgentPrivateConfig(per="user")
    assert turn.bot.client is not None
    room = turn.bot.client.rooms[_ROOM]
    room.add_member(_REQUESTER, "Alice", None)
    room.add_member(turn.bot.matrix_id.full_id, "General", None)


def _text(turn: _Turn, body: str, *, thread: str | None = None) -> dict[str, object]:
    content: dict[str, object] = {
        "msgtype": "m.text",
        "body": body,
        "m.mentions": {"user_ids": [turn.bot.matrix_id.full_id]},
    }
    if thread is not None:
        content["m.relates_to"] = {"rel_type": "m.thread", "event_id": thread, "m.in_reply_to": {"event_id": thread}}
    return content


@pytest.mark.asyncio
async def test_new_private_instance_learns_turn_completed_before_first_poll(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The first worker after a restart learns an already admitted private original once."""
    turn = await _turn(tmp_path, monkeypatch, streaming=False, seed_source=False, scripts={"default": [answer("OK")]})
    _enable_matrix_graph(turn, private=True)
    await _dispatch_room_message(turn, _SOURCE, 2, _text(turn, "I mentor at Orchard"))
    await drain_coalescing(turn.bot)
    assert turn.homeserver.bodies[-1] == "OK"
    config, paths = turn.bot.config, turn.bot.runtime_paths
    assert not (paths.storage_root / "knowledge_graph" / "ingestion").exists()
    store = _FakeStore()
    now = time.time() + 5
    assert await _pass(_worker(config, paths, store), config, now=now)
    [(graph, episode, usage)] = store.episodes
    identity = build_requester_execution_identity(agent_name="general", runtime_paths=paths, requester_id=_REQUESTER)
    assert graph == graph_scope("general", config, paths, identity).graph_name
    assert usage.requester_id == _REQUESTER
    assert episode.name == f"memory_human {_SOURCE}"
    assert "I mentor at Orchard" in episode.body
    assert not await _pass(_worker(config, paths, store), config, now=now + 5)


@pytest.mark.asyncio
async def test_graph_ignores_a_queued_edit_but_learns_its_untouched_sibling(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A pending replacement has the original event ID even though the model reads the revised body."""
    turn = await _turn(tmp_path, monkeypatch, streaming=False, seed_source=False, scripts={"default": [answer("OK")]})
    _enable_matrix_graph(turn)
    monkeypatch.setattr(turn.bot._turn_ingress, "_adaptive_text_debounce_seconds", AsyncMock(return_value=60.0))
    await _dispatch_room_message(turn, "$first", 2, _text(turn, "I work at Orchard", thread=_SOURCE))
    key = requester_coalescing_key(_ROOM, _SOURCE, _REQUESTER)
    async with asyncio.timeout(5):
        while not turn.bot._coalescing_gate._queued_pending_events(key):  # noqa: ASYNC110
            await asyncio.sleep(0.001)
    await _dispatch_room_message(
        turn,
        "$edit",
        3,
        {
            **_text(turn, "* I work abroad"),
            "m.new_content": _text(turn, "I work abroad"),
            "m.relates_to": {"rel_type": "m.replace", "event_id": "$first"},
        },
    )
    await _dispatch_room_message(turn, "$sibling", 4, _text(turn, "I play the flute", thread=_SOURCE))
    await drain_coalescing(turn.bot)
    [request] = turn.models["default"].requests
    assert "I work abroad" in request.messages[-1].get_content_string()
    config = turn.bot.config
    store = _FakeStore()
    assert await _pass(_worker(config, turn.bot.runtime_paths, store), config, now=time.time() + 5)
    assert [episode.name for _, episode, _ in store.episodes] == ["memory_human $sibling"]


@pytest.mark.asyncio
async def test_graph_ignores_the_candidate_superseded_by_locked_route_refresh(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The locked route resolver must not let an earlier version of the admitted input become evidence."""
    turn = await _turn(tmp_path, monkeypatch, streaming=False, scripts={"default": [answer("OK")]})
    _enable_matrix_graph(turn)
    target = _target(thread_id="$thread")
    candidate = "I work at Orchard"
    preparation = replace(_preparation(target, prompt=candidate), human_route=True)
    source = _held("$first", "I work abroad", revision="$edit")
    request = replace(
        _request(target, preparation, thread_history=[], prompt_source_event_ids=("$first",)),
        original_human_prompts=(("$first", candidate),),
    )
    monkeypatch.setattr(
        turn.runner.deps.resolver,
        "fetch_thread_history",
        AsyncMock(return_value=ThreadHistoryResult([source], is_full_history=True)),
    )
    await turn.runner.generate_response(request)
    [sent] = turn.models["default"].requests
    assert source.body in sent.messages[-1].get_content_string()
    config = turn.bot.config
    store = _FakeStore()
    assert await _pass(_worker(config, turn.bot.runtime_paths, store), config, now=time.time() + 5)
    assert not store.episodes


@pytest.mark.asyncio
async def test_matrix_explicit_save_and_forget_does_not_leave_a_learned_duplicate(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A native write claims its source, while the other original in the coalesced turn is learned."""
    saved = "Alice works at Orchard"
    sibling = "Alice mentors at Orchard"
    turn = await _turn(
        tmp_path,
        monkeypatch,
        streaming=False,
        seed_source=False,
        tools=["memory"],
        show_tool_calls=False,
        scripts={"default": [calls(tool_call("memory", "save", action="add", content=saved)), answer("Saved")]},
    )
    _enable_matrix_graph(turn)
    monkeypatch.setattr(turn.bot._turn_ingress, "_adaptive_text_debounce_seconds", AsyncMock(return_value=60.0))
    config, paths = turn.bot.config, turn.bot.runtime_paths
    caller = ("general", config, paths)

    def extract(messages: list, kind: type) -> dict:
        text = " ".join(message.content for message in messages)
        return _extraction_result(kind, [fact for fact in (saved, sibling) if fact in text])

    monkeypatch.setattr(graph_store_module, "create_configured_embedder", lambda *_args, **_kwargs: _HashEmbedder())
    monkeypatch.setattr(MindRoomLLMClient, "_extract", AsyncMock(side_effect=extract))
    store = GraphitiStore(lambda: config, paths, asyncio.get_running_loop())
    set_knowledge_graph_store(store)
    try:
        await _dispatch_room_message(turn, "$save", 2, _text(turn, f"Remember: {saved}", thread=_SOURCE))
        await _dispatch_room_message(turn, "$sibling", 3, _text(turn, sibling, thread=_SOURCE))
        await drain_coalescing(turn.bot)
        assert turn.homeserver.bodies[-1] == "Saved"
        first = turn.models["default"].requests[0].messages[-1].get_content_string()
        assert saved in first
        assert sibling in first
        worker = KnowledgeGraphIngestionWorker(paths, lambda: config, store, _no_redactions)
        assert await _pass(worker, config, now=time.time() + 5)
        rows = {item["memory"]: item["id"] for item in await list_all_agent_memories(*caller)}
        assert rows[saved].startswith("gn_")
        assert rows[sibling].startswith("gf:")
        turn.models["default"].turns.extend(
            [calls(tool_call("memory", "forget", action="delete", memory_id=rows[saved])), answer("Forgotten")],
        )
        await _dispatch_room_message(turn, "$forget", 4, _text(turn, f"Forget that {saved}", thread="$other-thread"))
        await drain_coalescing(turn.bot)
        assert turn.homeserver.bodies[-1] == "Forgotten"
        assert await _pass(worker, config, now=time.time() + 5)
        assert [row["memory"] for row in await list_all_agent_memories(*caller)] == [sibling]
        assert saved not in [row["memory"] for row in (await search_agent_memories(saved, *caller)).results]
    finally:
        set_knowledge_graph_store(None)
        await store.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("overrides", [{"include_tools": []}, {"exclude_tools": ["memory"]}])
async def test_in_flight_graph_recall_revoked_by_function_filter(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    overrides: dict[str, object],
) -> None:
    """No recalled block or opaque reasoning crosses the next request after a live config publication."""

    async def reload_config() -> None:
        live = turn.bot.config.model_copy(deep=True)
        live.agents["general"].tools = [ToolConfigEntry(name="memory", overrides=overrides), "calculator"]
        monkeypatch.setattr(turn.bot.orchestrator, "config", live)

    first = calls(tool_call("calculate", "calc", action="multiply", a=2, b=3))
    end = first[-1]
    assert isinstance(end, TurnCompleted)
    end.message.provider_data = {"signature": "opaque reason from recalled input"}
    end.message.reasoning_content = "reason from recalled input"
    turn = await _turn(
        tmp_path,
        monkeypatch,
        streaming=False,
        seed_source=False,
        tools=["memory", "calculator"],
        scripts={"default": [[Await(reload_config), *first], answer("Done")]},
    )
    _enable_matrix_graph(turn)
    note = "Orchard opens at dawn"
    await add_agent_memory(note, "general", turn.bot.config, turn.bot.runtime_paths)
    await _dispatch_room_message(turn, _SOURCE, 2, _text(turn, "When does Orchard open?"))
    await drain_coalescing(turn.bot)
    original, resumed = turn.models["default"].requests
    assert any(note in message.get_content_string() for message in original.messages if message.ephemeral)
    assert all(note not in message.get_content_string() for message in resumed.messages)
    [tool_request] = [message for message in resumed.messages if message.role == "assistant" and message.tool_calls]
    assert tool_request.provider_data is None
    assert tool_request.reasoning_content is None
