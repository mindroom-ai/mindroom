"""The selected Graph provider serves its own scoped facts and exact notes, offline."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, patch

import pytest
from graphiti_core.prompts.dedupe_edges import EdgeDuplicate
from graphiti_core.prompts.dedupe_nodes import NodeResolutions
from graphiti_core.prompts.extract_edges import ExtractedEdges
from graphiti_core.prompts.extract_nodes import ExtractedEntities, SummarizedEntities

from mindroom.config.main import Config
from mindroom.constants import resolve_runtime_paths
from mindroom.custom_tools.memory import MemoryTools
from mindroom.embeddings.errors import EmbedderRequestError
from mindroom.knowledge_graph import store as graph_store_module
from mindroom.knowledge_graph.clients import MindRoomLLMClient
from mindroom.knowledge_graph.extraction import ENTITY_TYPES
from mindroom.knowledge_graph.ingestion import KnowledgeGraphIngestionWorker
from mindroom.knowledge_graph.scope import graph_scope
from mindroom.knowledge_graph.store import GraphitiStore, set_knowledge_graph_store
from mindroom.llm.runs import ToolExecution
from mindroom.memory.contracts import MemoryPolicyError
from mindroom.memory.functions import (
    add_agent_memory,
    delete_agent_memory,
    get_agent_memory,
    list_all_agent_memories,
    search_agent_memories,
    update_agent_memory,
)
from mindroom.run_metadata_keys import (
    GRAPH_MEMORY_INPUT_KEY,
    MATRIX_SEEN_EVENT_IDS_METADATA_KEY,
    MATRIX_SOURCE_EVENT_IDS_METADATA_KEY,
)
from mindroom.tool_system.runtime_context import live_config_context
from mindroom.tool_system.worker_routing import build_requester_execution_identity
from tests.test_knowledge_graph_ingestion import T0, _FakeStore, _no_redactions, _pass, _seed, _worker
from tests.test_knowledge_graph_store import _HashEmbedder, _seed_fact

if TYPE_CHECKING:
    from pathlib import Path

    from mindroom.llm.runs import RunRecord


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
        run.metadata[MATRIX_SOURCE_EVENT_IDS_METADATA_KEY] = ["$human"]
        run.metadata[MATRIX_SEEN_EVENT_IDS_METADATA_KEY] = ["$seen"]
        run.metadata[GRAPH_MEMORY_INPUT_KEY] = {
            "graph": scope.graph_name,
            "sender": "@alice:x",
            "source_count": 1,
            "admitted": ["$human", "$seen"],
            "sources": [["$human", "; ".join(graph_facts)], ["$seen", "Observed context, not answered input"]],
        }

    def extract(messages: list, kind: type) -> dict:
        text = " ".join(message.content for message in messages)
        assert "answer " not in text
        assert "Issue for" not in text
        assert "historical" not in text
        assert "Observed context" not in text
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
            assert (await add_agent_memory("Orbit checklist\n- Pack @ noon!", *caller)).status == "created"
            notes = await search_agent_memories("checklist", *caller)
            note = notes.results[0]
            assert note["id"].startswith("gn_")
            assert note["metadata"] == {"search_mode": "keyword"}
            assert await get_agent_memory(note["id"], *caller) == {k: v for k, v in note.items() if k != "metadata"}
            await update_agent_memory(note["id"], "Orbit checklist\n- Pack at dusk!", *caller)
            await update_agent_memory(work["id"], "Alice works remotely", *caller)
            replacement = await get_agent_memory(work["id"], *caller)
            assert replacement is not None
            assert replacement["memory"] == "Alice works remotely"
            assert "metadata" not in replacement  # Never cite old evidence for corrected text.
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
            assert _ids(await list_all_agent_memories(*caller)) == _ids(facts) | {note["id"]}
            assert await get_agent_memory(work["id"], *caller) == replacement
            await delete_agent_memory(work["id"], *caller)
            assert await get_agent_memory(work["id"], *caller) is None
            assert work["id"] not in _ids((await search_agent_memories("works at Orchard", *caller)).results)
            await update_agent_memory(mentor["id"], "Alice mentors at Grove", *caller)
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
            assert {row["memory"] for row in await list_all_agent_memories(*caller)} == {
                "An exact note remains after a graph reset",
                "Alice mentors at Grove",
            }
        finally:
            set_knowledge_graph_store(None)
            await store.close()


def _ids(rows: list[dict]) -> set[str]:
    return {row["id"] for row in rows}


@pytest.mark.asyncio
async def test_idle_ingestion_ignores_an_approval_pending_save_and_its_denial(tmp_path: Path) -> None:
    """A save request is not an assertion merely because its approval takes longer than the idle interval."""
    config = _config()
    paths = resolve_runtime_paths(config_path=tmp_path / "config.yaml", storage_path=tmp_path)
    scope = graph_scope("mind", config, paths, None)
    session = "!room:x:$thread"

    def stamp(runs: list[RunRecord]) -> None:
        for run in runs:
            event_id, text = (
                ("$original", "Alice works at Orchard")
                if run.run_id.startswith("original")
                else ("$save", "Put this in your notes: Alice mentors at Orchard")
            )
            assert run.metadata is not None
            run.metadata[MATRIX_SOURCE_EVENT_IDS_METADATA_KEY] = [event_id]
            run.metadata[GRAPH_MEMORY_INPUT_KEY] = {
                "graph": scope.graph_name,
                "sender": "@alice:x",
                "source_count": 1,
                "admitted": [event_id] if run.run_id in ("original", "save") else [],
                "sources": [[event_id, text]],
            }
        runs[1].tools = [
            ToolExecution(
                tool_call_id="save",
                tool_name="memory",
                tool_args={"action": "add", "content": "Alice mentors at Orchard"},
                requires_confirmation=True,
            ),
        ]

    store = _FakeStore()
    worker = _worker(config, paths, store)
    _seed(config, paths, session, ["original", "save"], paused=frozenset({"save"}), edit=stamp)
    assert await _pass(worker, config, now=T0 + 20)
    assert [episode.name for _, episode, _ in store.episodes] == ["memory_human $original"]

    # Neither a tool-free replacement nor another completed row for the first source is new evidence.
    _seed(
        config,
        paths,
        session,
        ["original", "save", "replacement", "original-replay"],
        paused=frozenset({"save"}),
        edit=stamp,
    )
    assert await _pass(worker, config, now=T0 + 40)
    assert [episode.name for _, episode, _ in store.episodes] == ["memory_human $original"]

    def deny(runs: list[RunRecord]) -> None:
        stamp(runs)
        assert runs[-1].tools is not None
        runs[-1].tools[0].confirmed = False
        runs[-1].tools[0].result = "Denied"

    _seed(config, paths, session, ["original", "save"], edit=deny, updated_at=T0 + 21)
    assert await _pass(worker, config, now=T0 + 60)
    assert [episode.name for _, episode, _ in store.episodes] == ["memory_human $original"]


@pytest.mark.asyncio
@pytest.mark.parametrize("first", ["note", "fact"])
async def test_same_text_records_are_independently_editable(tmp_path: Path, first: str) -> None:
    """Two independently supported edges and one explicit note keep their IDs even when the text is identical."""
    config = _config()
    paths = resolve_runtime_paths(config_path=tmp_path / "config.yaml", storage_path=tmp_path)
    caller = ("mind", config, paths)
    scope = graph_scope(*caller, None)
    saved = "Alice works at Orchard"
    with patch.object(graph_store_module, "create_configured_embedder", return_value=_HashEmbedder()):
        store = GraphitiStore(lambda: config, paths, asyncio.get_running_loop())
        set_knowledge_graph_store(store)
        try:
            learned, sibling = [
                f"gf:{await _seed_fact(store, scope, fact=saved, source_description=source, valid_at=datetime.now(UTC))}"
                for source in ("memory_human: first", "memory_human: second")
            ]
            assert (await add_agent_memory(saved, *caller)).status == "created"
            assert (await add_agent_memory(saved, *caller)).status == "duplicate"
            rows = await list_all_agent_memories(*caller, limit=3)
            [note] = [row["id"] for row in rows if row["id"].startswith("gn_")]
            assert _ids(rows) == {note, learned, sibling}
            assert _ids((await search_agent_memories(saved, *caller, limit=3)).results) == _ids(rows)
            assert len(await list_all_agent_memories(*caller, limit=2)) == 2
            assert len((await search_agent_memories(saved, *caller, limit=2)).results) == 2
            provenance = {learned: ["memory_human: first"], sibling: ["memory_human: second"]}
            tools = MemoryTools(*caller)
            for action in ("list", "search"):
                result = await tools.memory(action=action, query=saved if action == "search" else None)
                assert all(f"[id={row['id']}]" in result for row in rows)
            for row in rows:
                assert row["memory"] == saved
                assert await get_agent_memory(row["id"], *caller) == row
                assert await tools.memory(action="get", memory_id=row["id"]) == f"[id={row['id']}] {saved}"
                assert (row.get("metadata") or {}).get("observations") == provenance.get(row["id"])

            edited, other = (note, learned) if first == "note" else (learned, note)
            await update_agent_memory(edited, "Alice works from home", *caller)
            replacement = await get_agent_memory(edited, *caller)
            assert replacement is not None
            assert replacement["id"] == edited
            assert replacement["memory"] == "Alice works from home"
            await delete_agent_memory(edited, *caller)
            assert await get_agent_memory(edited, *caller) is None
            assert _ids((await search_agent_memories(saved, *caller, limit=2)).results) == {other, sibling}
            await delete_agent_memory(other, *caller)
            assert _ids(await list_all_agent_memories(*caller, limit=1)) == {sibling}
            assert _ids((await search_agent_memories(saved, *caller, limit=1)).results) == {sibling}
        finally:
            set_knowledge_graph_store(None)
            await store.close()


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
    await update_agent_memory(note_id, "Orchard opens late", *caller, execution_identity=alice)
    updated = await get_agent_memory(note_id, *caller, execution_identity=alice)
    assert updated is not None
    assert updated["memory"] == "Orchard opens late"
    revoked = _new_generation(config)
    with live_config_context(lambda: revoked), pytest.raises(MemoryPolicyError):
        await search_agent_memories("Orchard", *caller, execution_identity=alice)
    await delete_agent_memory(note_id, *caller, execution_identity=alice)
    assert await get_agent_memory(note_id, *caller, execution_identity=alice) is None


@pytest.mark.asyncio
async def test_full_note_matches_leave_a_slot_for_graph_search(tmp_path: Path) -> None:
    """Exact matches keep their rank without concealing learned facts or search failures."""
    config = _config()
    paths = resolve_runtime_paths(config_path=tmp_path / "config.yaml", storage_path=tmp_path)
    caller = ("mind", config, paths)
    for text in ("I work beside the river", "I train at the gym", "I walk to the office"):
        await add_agent_memory(text, *caller)
    query = "I work at Orchard"
    with patch.object(graph_store_module, "create_configured_embedder", return_value=_HashEmbedder()):
        store = GraphitiStore(lambda: config, paths, asyncio.get_running_loop())
        set_knowledge_graph_store(store)
        try:
            fact = await _seed_fact(
                store,
                graph_scope(*caller, None),
                fact="Alice works at Orchard",
                source_description="memory_human: original",
                valid_at=datetime.now(UTC),
            )
            hits = (await search_agent_memories(query, *caller, limit=3)).results
            assert len(hits) == 3
            assert all(row["id"].startswith("gn_") for row in hits[:2])
            assert hits[-1]["id"] == f"gf:{fact}"
            detail = "embedder authentication failed (HTTP 401)"
            with patch.object(store, "search_facts", side_effect=EmbedderRequestError(detail, kind="credentials")):
                degraded = await search_agent_memories(query, *caller, limit=3)
            assert degraded.degraded_reason == detail
            assert len(degraded.results) == 3
        finally:
            set_knowledge_graph_store(None)
            await store.close()
    outage = await search_agent_memories(query, *caller, limit=3)
    assert outage.degraded_reason == "graph search is unavailable"
    assert len(outage.results) == 3


@pytest.mark.asyncio
@pytest.mark.parametrize("limit", [0, -1])
async def test_graph_backend_nonpositive_limit_is_empty(tmp_path: Path, limit: int) -> None:
    """Nonpositive limits never reach SQLite as unbounded requests."""
    paths = resolve_runtime_paths(config_path=tmp_path / "config.yaml", storage_path=tmp_path)
    config = _config()
    caller = ("mind", config, paths)
    await add_agent_memory("Orchard", *caller)
    assert await list_all_agent_memories(*caller, limit=limit) == []
    hits = await search_agent_memories("Orchard", *caller, limit=limit)
    assert not hits.results
    assert hits.degraded_reason is None


def _new_generation(config: Config) -> Config:
    return config.model_copy(update={"knowledge_graph": config.knowledge_graph.model_copy(update={"generation": 1})})
