"""The Graphiti store over embedded RelateDB: one graph per scope, facts with validity and sources."""

from __future__ import annotations

import asyncio
import hashlib
import subprocess
import sys
import threading
from collections.abc import Mapping
from concurrent.futures import Future
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from functools import partial
from itertools import count
from pathlib import Path
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, patch

import pytest
import pytest_asyncio
import relate
from graphiti_core import Graphiti
from graphiti_core.driver.relate import RelateStore, Vector
from graphiti_core.driver.relate._session._errors import TransactionOutcomeIndeterminateError
from graphiti_core.driver.relate._session._store import StoreState
from graphiti_core.edges import EntityEdge
from graphiti_core.nodes import EntityNode, EpisodeType, EpisodicNode
from graphiti_core.prompts.dedupe_edges import EdgeDuplicate
from graphiti_core.prompts.dedupe_nodes import NodeResolutions
from graphiti_core.prompts.extract_edges import ExtractedEdges
from graphiti_core.prompts.extract_nodes import ExtractedEntities, SummarizedEntities
from graphiti_core.search.search_config_recipes import NODE_HYBRID_SEARCH_RRF
from graphiti_core.search.search_filters import ComparisonOperator, DateFilter, SearchFilters
from graphiti_core.utils.maintenance import edge_operations
from structlog.testing import capture_logs

from mindroom.ai_policy import AIPolicyError, _narrow_ai_policy_scope, agent_ai_policy_scope
from mindroom.config.agent import AgentConfig
from mindroom.config.ai_policy import AIPolicyConfig
from mindroom.config.main import Config
from mindroom.config.models import ModelConfig
from mindroom.constants import resolve_runtime_paths
from mindroom.embeddings.health_state import (
    capture_embedder_health_recorder,
    get_embedder_failure,
    publish_embedder_health_config,
    reset_embedder_health_generation,
)
from mindroom.knowledge_graph import clients as clients_module
from mindroom.knowledge_graph import store as store_module
from mindroom.knowledge_graph.async_support import GraphCall, run_on_loop
from mindroom.knowledge_graph.clients import MindRoomEmbedder, MindRoomLLMClient, MindRoomRelateDriver
from mindroom.knowledge_graph.extraction import ENTITY_TYPES, extraction_instructions
from mindroom.knowledge_graph.names import KnownEntity
from mindroom.knowledge_graph.scope import GraphScope, graph_scope
from mindroom.knowledge_graph.store import (
    EpisodeInput,
    GraphitiStore,
    StaleGraphScopeError,
    _EntityRef,
    _FactSource,
    _MergedEntities,
)
from mindroom.knowledge_graph.usage import UsageTarget, current_usage_target

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Callable
    from contextlib import AbstractAsyncContextManager

    from graphiti_core.driver.driver import GraphDriver, GraphDriverSession
    from graphiti_core.driver.relate import QueryResult, RelateTransaction
    from graphiti_core.prompts.models import Message
    from pydantic import BaseModel

    from mindroom.constants import RuntimePaths
    from mindroom.embeddings.health_state import EmbedderHealthRecorder

ALPHA = GraphScope(agent_name="mind", execution_identity=None, graph_name="kg_" + "a" * 24)
BETA = GraphScope(agent_name="mind", execution_identity=None, graph_name="kg_" + "b" * 24)
GAMMA = replace(ALPHA, graph_name="kg_" + "c" * 24)
JAN = datetime(2026, 1, 5, tzinfo=UTC)
MAR = datetime(2026, 3, 9, tzinfo=UTC)


class _HashEmbedder:
    """Deterministic bag-of-words vectors, so related texts land near each other without a model."""

    sends_batches = False

    async def aembed(self, texts: list[str], *, purpose: str) -> list[list[float]]:
        del purpose
        vectors = []
        for text in texts:
            vector = [0.0] * 32
            for word in text.lower().split():
                vector[int(hashlib.sha256(word.encode()).hexdigest(), 16) % 32] += 1.0
            vectors.append(vector)
        return vectors


@pytest_asyncio.fixture
async def store(tmp_path: Path) -> AsyncIterator[GraphitiStore]:
    """A store over a fresh embedded database, with one alias entry."""
    config = Config(
        agents={"mind": AgentConfig(display_name="Mind", knowledge_graph=True)},
        models={"luna": ModelConfig(provider="openai", id="gpt-6-luna")},
        knowledge_graph={"model": "luna", "aliases": {"Robin Vale": ["@robin:example.test", "Robin"]}},
    )
    paths = resolve_runtime_paths(config_path=tmp_path / "config.yaml", storage_path=tmp_path)
    with patch.object(store_module, "create_configured_embedder", return_value=_HashEmbedder()):
        graph_store = GraphitiStore(
            paths.storage_root / "knowledge_graph" / "relate",
            GraphCall(lambda: config, paths, asyncio.get_running_loop()),
        )
        try:
            yield graph_store
        finally:
            await graph_store.close()


async def _opened_client(store: GraphitiStore, scope: GraphScope) -> Graphiti:
    """Get a client for patching or inspecting; perform queries only under a pool lease."""

    async def client(graphiti: Graphiti) -> Graphiti:
        return graphiti

    return await store._run_scoped(scope, client)


def _native(graphiti: Graphiti) -> RelateStore:
    native = graphiti.driver._store
    assert isinstance(native, RelateStore)
    return native


async def _seed_fact(
    graph_store: GraphitiStore,
    scope: GraphScope,
    *,
    fact: str,
    source_description: str,
    valid_at: datetime,
    invalid_at: datetime | None = None,
    expired_at: datetime | None = None,
    seen: int = 1,
) -> str:
    """Store a fact supported by ``seen`` episodes, one day apart from ``valid_at``, numbered in their descriptions.

    Return the fact's uuid.
    """

    # Graphiti's objects belong to the store's graph loop, so the seeding runs there.
    async def seed(graphiti: Graphiti) -> str:
        driver = graphiti.driver
        embedder = graphiti.embedder
        episodes = [
            EpisodicNode(
                name="episode",
                group_id=scope.graph_name,
                source=EpisodeType.text,
                source_description=source_description if seen == 1 else f"{source_description} #{index}",
                content=fact,
                valid_at=valid_at + timedelta(days=index),
            )
            for index in range(seen)
        ]
        for episode in episodes:
            await episode.save(driver)
        alice = EntityNode(name="Alice", group_id=scope.graph_name, summary="Alice leads Project Atlas.")
        atlas = EntityNode(name="Project Atlas", group_id=scope.graph_name, summary="A data platform project.")
        for node in (alice, atlas):
            await node.generate_name_embedding(embedder)
            await node.save(driver)
        edge = EntityEdge(
            source_node_uuid=alice.uuid,
            target_node_uuid=atlas.uuid,
            name="LEADS",
            fact=fact,
            group_id=scope.graph_name,
            episodes=[episode.uuid for episode in episodes],
            created_at=valid_at,
            valid_at=valid_at,
            invalid_at=invalid_at,
            expired_at=expired_at,
        )
        await edge.generate_embedding(embedder)
        await edge.save(driver)
        return edge.uuid

    return await graph_store._run_scoped(scope, seed)


@pytest.mark.asyncio
async def test_search_facts_returns_validity_and_sources(store: GraphitiStore) -> None:
    """A fact comes back with its id, when it held, and which episode supports it."""
    fact_id = await _seed_fact(
        store,
        ALPHA,
        fact="Alice leads Project Atlas",
        source_description="conversation: room !r:x thread $t",
        valid_at=JAN,
        invalid_at=MAR,
    )

    facts = await store.search_facts(ALPHA, "who leads Project Atlas", limit=5)

    assert [fact.fact for fact in facts] == ["Alice leads Project Atlas"]
    assert facts[0].uuid == fact_id
    assert facts[0].valid_at == JAN
    assert facts[0].invalid_at == MAR
    assert facts[0].sources == [
        _FactSource(description="conversation: room !r:x thread $t", observed_at=JAN),
    ]
    # Each scope is its own graph, so a search in one never returns another's facts.
    assert await store.search_facts(BETA, "Alice Project Atlas", limit=5) == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "query",
    [
        "Project _ Atlas",
        "Project At\x1b[31mlas\x1b[0m",
        "Project\x07\x7fAtlas",
        "Project \x1b]8;;https://example.test\x1b\\Atlas\x1b]8;;\x1b\\",
    ],
)
async def test_search_survives_control_characters_and_underscores(store: GraphitiStore, query: str) -> None:
    """Search still finds the fact after stripping formatting and punctuation-only words."""
    await _seed_fact(
        store,
        ALPHA,
        fact="Alice leads Project Atlas",
        source_description="tool_results: room !r:x thread $t",
        valid_at=JAN,
    )

    with patch.object(_HashEmbedder, "aembed", return_value=[[-1.0] * 32]) as embed:
        facts = await store.search_facts(ALPHA, query, limit=5)

    embed.assert_awaited_once_with(["Project Atlas"], purpose="query")
    assert [fact.fact for fact in facts] == ["Alice leads Project Atlas"]


@pytest.mark.timeout(2)
@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("he\x1b[31ml\x9dtitle\x07l\x90data\x9co\x1b[0m", "hello"),
        ("\x9d" * 50_000 + " hello", "hello"),
        ("\x90" * 50_000 + " world", "world"),
    ],
    ids=["valid-escapes", "unterminated-osc", "unterminated-dcs"],
)
def test_search_query_cleans_ansi_quickly(query: str, expected: str) -> None:
    """Strip valid escapes and keep the words after long runs of unterminated controls."""
    assert store_module._search_query(query) == expected


@pytest.mark.asyncio
@pytest.mark.parametrize("query", ["", "   \n", "_ ! : \x07", "\x1b[31m...\x1b[0m"])
async def test_search_ignores_queries_without_words(store: GraphitiStore, query: str) -> None:
    """Punctuation does not trigger a match-all BM25 query or an embedding request."""
    await _seed_fact(store, ALPHA, fact="Alice leads Project Atlas", source_description="conversation: a", valid_at=JAN)
    with patch.object(Graphiti, "search_", side_effect=AssertionError("must not search without words")):
        assert await store.search_facts(ALPHA, query, limit=5) == []
        assert await store.entity(ALPHA, query) is None


@pytest.mark.asyncio
@pytest.mark.parametrize("query", ["openai", "OpenAI", "NOT:(OpenAI)—API", "«CAFÉ_runner»"])
async def test_fact_search_finds_a_bm25_hit_without_vector_similarity(store: GraphitiStore, query: str) -> None:
    """Plain lexical matches must not depend on vector similarity or change the embedding input."""
    alice = await _seed_entity(store, ALPHA, "Alice")
    company = await _seed_entity(store, ALPHA, "OpenAI")
    fact_id = await _seed_edge(store, ALPHA, alice, company, "Alice uses the café_runner from OpenAI")
    with patch.object(_HashEmbedder, "aembed", return_value=[[-1.0] * 32]) as embed:
        hits = await store.search_facts(ALPHA, query, limit=5)
    embed.assert_awaited_once_with([query], purpose="query")
    assert [fact.uuid for fact in hits] == [fact_id]


@pytest.mark.asyncio
async def test_current_fact_filters_apply_before_native_limit(store: GraphitiStore) -> None:
    """Both native search legs must leave room for the current edge even if stale edges rank higher."""
    query = "Atlas compass"
    seed = partial(_seed_fact, store, ALPHA, source_description="conversation: source", valid_at=JAN)
    stale = await seed(fact=query, invalid_at=MAR)
    historical = await seed(fact=query, expired_at=MAR)
    current = await seed(fact="Atlas compass calibration")
    assert (await store.search_facts(ALPHA, query, limit=1))[0].uuid in {stale, historical}
    assert await store.search_current_facts(ALPHA, query, limit=1) == [(current, "Atlas compass calibration")]


@pytest.mark.asyncio
@pytest.mark.parametrize("query", ["OpenAI", "NOT:(OpenAI)"], ids=["mixed-case", "punctuation"])
async def test_entity_search_finds_a_mixed_case_bm25_hit(store: GraphitiStore, query: str) -> None:
    """A fuzzy lookup can find a mixed-case name solely by its text."""
    entity_id = await _seed_entity(store, ALPHA, "OpenAI Research")
    with patch.object(_HashEmbedder, "aembed", return_value=[[-1.0] * 32]) as embed:
        entity = await store.entity(ALPHA, query)
    embed.assert_awaited_once_with([query], purpose="query")
    assert entity is not None
    assert entity.uuid == entity_id


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("procedure", "index"),
    [("queryNodes", "node_name_and_summary"), ("queryRelationships", "edge_name_and_fact")],
    ids=["node", "edge"],
)
async def test_hybrid_search_survives_native_bm25_clause_overflow(
    store: GraphitiStore,
    procedure: str,
    index: str,
) -> None:
    """Unspaced CJK text can exceed Relate's clause limit without exceeding the word limit."""
    fact = "Alice leads Project Atlas"
    fact_id = await _seed_fact(store, ALPHA, fact=fact, source_description="conversation: a", valid_at=JAN)
    query = "我想了解这些中文文献主要描述了哪些内容" * 64

    async def check_native_limit(graphiti: Graphiti) -> None:
        with pytest.raises(
            relate.ProgrammingError,
            match=r"^syntax error: Invalid fulltext query.*: more than 1024 clauses$",
        ):
            await graphiti.driver.execute_query(f'CALL db.index.fulltext.{procedure}("{index}", $query)', query=query)

    await store._run_scoped(ALPHA, check_native_limit)
    node_search = procedure == "queryNodes"
    vectors = await _HashEmbedder().aembed(["Project Atlas" if node_search else fact], purpose="query")
    with patch.object(_HashEmbedder, "aembed", return_value=vectors) as embed:
        if node_search:
            hit = await store.entity(ALPHA, query)
            assert hit is not None
            assert hit.name == "Project Atlas"
        else:
            hits = await store.search_facts(ALPHA, query, limit=5)
            assert [hit.uuid for hit in hits] == [fact_id]
    embed.assert_awaited_once_with([query], purpose="query")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error",
    [
        relate.ProgrammingError("syntax error: parse error: more than 1024 clauses"),
        relate.ProgrammingError("syntax error: Invalid fulltext query 'more than 1024 clauses': unsupported phrase"),
        RuntimeError("syntax error: Invalid fulltext query: more than 1024 clauses"),
    ],
    ids=["unrelated-query-error", "limit-text-in-query", "unrelated-exception-type"],
)
async def test_bm25_search_propagates_other_errors(store: GraphitiStore, error: Exception) -> None:
    """Only the native fulltext clause-limit error can be skipped."""

    async def search(graphiti: Graphiti) -> None:
        driver = graphiti.driver
        with patch.object(driver, "execute_query", side_effect=error), pytest.raises(type(error)) as raised:
            await driver.search_ops.node_fulltext_search(driver, "Atlas", SearchFilters())
        assert raised.value is error

    await store._run_scoped(ALPHA, search)


@pytest.mark.asyncio
async def test_episode_batches_missing_embeddings_before_the_write(store: GraphitiStore) -> None:
    """Only missing vectors are batched, and all vectors are ready before Relate takes the write lease."""
    group_id = ALPHA.graph_name
    vectors = [[float(index)] * 32 for index in range(1, 7)]
    nodes = [EntityNode(name=name, group_id=group_id) for name in ("Project\nAtlas", "Alice", "Project\nOrion")]
    nodes[1].name_embedding = vectors[1]
    edges = [
        EntityEdge(
            name="RELATES_TO",
            fact=fact,
            group_id=group_id,
            source_node_uuid=nodes[1].uuid,
            target_node_uuid=nodes[index].uuid,
            created_at=JAN,
        )
        for index, fact in ((0, "Alice leads\nAtlas"), (0, "Alice joined Atlas"), (2, "Alice reviews\nOrion"))
    ]
    edges[1].fact_embedding = vectors[4]
    episode = EpisodicNode(
        name="episode",
        group_id=group_id,
        source=EpisodeType.text,
        source_description="conversation",
        content="",
        valid_at=JAN,
    )

    async def write(graphiti: Graphiti) -> None:
        native = _native(graphiti)
        transaction = native.transaction

        def checked_transaction() -> AbstractAsyncContextManager[RelateTransaction]:
            assert [node.name_embedding for node in nodes] == vectors[:3]
            assert [edge.fact_embedding for edge in edges] == vectors[3:]
            return transaction()

        with (
            patch.object(native, "transaction", side_effect=checked_transaction) as begin,
            patch.object(graphiti.embedder, "create", side_effect=AssertionError("unexpected single embedding")),
            patch.object(graphiti.embedder, "create_batch", return_value=[vectors[i] for i in (0, 2, 3, 5)]) as batch,
        ):
            await graphiti._process_episode_data(episode, nodes, edges, JAN, group_id)

        batch.assert_awaited_once_with(["Project Atlas", "Project Orion", "Alice leads Atlas", "Alice reviews Orion"])
        begin.assert_called_once_with()

    await store._run_scoped(ALPHA, write)


@pytest.mark.asyncio
async def test_ingestion_invalidates_a_bm25_hit_without_blocking_exact_lookups(store: GraphitiStore) -> None:
    """An exact lookup still works while an invalidating episode waits for a missing embedding."""
    scope = graph_scope("mind", store._call().config(), store._call().paths, None)
    old_fact, new_fact = "Alice runs OpenAI", "Bob now leads (OpenAI's) research team"
    alice = await _seed_entity(store, scope, "Alice")
    company = await _seed_entity(store, scope, "OpenAI")
    fact_id = await _seed_edge(store, scope, alice, company, old_fact, source_description="conversation: a")
    embed = _HashEmbedder.aembed
    embed_edges = edge_operations.create_entity_edge_embeddings
    runtime_loop = asyncio.get_running_loop()
    embedding_started = asyncio.Event()
    resume_embedding = asyncio.Event()

    async def pause_embedding() -> None:
        embedding_started.set()
        await resume_embedding.wait()

    async def embed_dissimilar(self: _HashEmbedder, texts: list[str], *, purpose: str) -> list[list[float]]:
        if texts == [new_fact]:
            return [[-1.0] * 32]
        if texts == [old_fact]:
            await run_on_loop(runtime_loop, pause_embedding())
        return await embed(self, texts, purpose=purpose)

    async def leave_old_embedding_missing(embedder: MindRoomEmbedder, edges: list[EntityEdge]) -> None:
        # Make Graphiti's bulk-save fallback handle the embedding omitted by the search projection.
        await embed_edges(embedder, [edge for edge in edges if edge.uuid != fact_id])

    responses: dict[type[BaseModel], dict] = {
        ExtractedEntities: {
            "extracted_entities": [
                {"name": name, "entity_type_id": list(ENTITY_TYPES).index(kind) + 1}
                for name, kind in (("Bob", "Person"), ("OpenAI", "Organization"))
            ],
        },
        ExtractedEdges: {
            "edges": [
                {
                    "source_entity_name": "Bob",
                    "target_entity_name": "OpenAI",
                    "relation_type": "LEADS",
                    "fact": new_fact,
                    "valid_at": MAR.isoformat(),
                },
            ],
        },
        EdgeDuplicate: {"duplicate_facts": [], "contradicted_facts": [0]},
        NodeResolutions: {"entity_resolutions": []},
        SummarizedEntities: {"summaries": []},
    }

    async def extract(self: MindRoomLLMClient, messages: list[Message], response_model: type[BaseModel] | None) -> dict:
        del self
        assert response_model is not None
        if response_model is EdgeDuplicate:
            assert any(old_fact in message.content for message in messages)
        return responses[response_model]

    episode = EpisodeInput("conversation", "successor", new_fact, "conversation: a", MAR, ())
    with (
        patch.object(_HashEmbedder, "aembed", embed_dissimilar),
        patch.object(MindRoomLLMClient, "_extract", extract),
        patch.object(edge_operations, "create_entity_edge_embeddings", leave_old_embedding_missing),
    ):
        async with asyncio.TaskGroup() as tasks:
            tasks.create_task(store.add_episode(scope, episode, UsageTarget("mind", "!r:$t", None)))
            await asyncio.wait_for(embedding_started.wait(), timeout=10)
            entity = await asyncio.wait_for(store.entity(scope, alice), timeout=5)
            assert entity is not None
            assert [(fact.uuid, fact.invalid_at) for fact in entity.facts] == [(fact_id, None)]
            resume_embedding.set()

    async def read(graphiti: Graphiti) -> EntityEdge:
        return await EntityEdge.get_by_uuid(graphiti.driver, fact_id)

    assert (await store._run_scoped(scope, read)).invalid_at == MAR


@pytest.mark.asyncio
async def test_a_fact_seen_many_times_returns_only_its_newest_sources(store: GraphitiStore) -> None:
    """A fact re-seen on every exploration keeps every source, but a lookup loads and returns only the newest few."""
    await _seed_fact(
        store,
        ALPHA,
        fact="Alice leads Project Atlas",
        source_description="tool_results",
        valid_at=JAN,
        seen=8,
    )

    [fact] = await store.search_facts(ALPHA, "who leads Project Atlas", limit=5)

    assert [source.description for source in fact.sources] == ["tool_results #5", "tool_results #6", "tool_results #7"]
    assert fact.source_count == 8


@pytest.mark.asyncio
async def test_entity_returns_summary_and_facts(store: GraphitiStore) -> None:
    """An entity lookup returns its summary and the facts that touch it."""
    await _seed_fact(
        store,
        ALPHA,
        fact="Alice leads Project Atlas",
        source_description="tool_results: room !r thread $t; calls: github.get_repo 1a2b",
        valid_at=JAN,
    )

    entity = await store.entity(ALPHA, "Alice")

    assert entity is not None
    assert entity.name == "Alice"
    assert entity.summary == "Alice leads Project Atlas."
    assert [fact.fact for fact in entity.facts] == ["Alice leads Project Atlas"]
    assert entity.facts[0].sources[0].description.startswith("tool_results:")
    assert await store.entity(BETA, "Alice") is None


async def _seed_entity(
    graph_store: GraphitiStore,
    scope: GraphScope,
    name: str,
    *,
    summary: str = "",
    facts: int = 0,
    name_embedding: list[float] | None = None,
    created_at: datetime | None = None,
) -> str:
    """Store an entity with ``facts`` edges to other new entities, and optionally a chosen name embedding and age.

    Return the entity's uuid.
    """

    async def seed(graphiti: Graphiti) -> str:
        driver = graphiti.driver
        node = EntityNode(name=name, group_id=scope.graph_name, summary=summary)
        if created_at is not None:
            node.created_at = created_at
        if name_embedding is None:
            await node.generate_name_embedding(graphiti.embedder)
        else:
            node.name_embedding = name_embedding
        await node.save(driver)
        for index in range(facts):
            other = EntityNode(name=f"Counterpart {index}", group_id=scope.graph_name)
            await other.generate_name_embedding(graphiti.embedder)
            await other.save(driver)
            edge = EntityEdge(
                source_node_uuid=node.uuid,
                target_node_uuid=other.uuid,
                name="RELATES",
                fact=f"{name} fact {index}",
                group_id=scope.graph_name,
                episodes=[],
                created_at=JAN,
                valid_at=JAN,
            )
            await edge.generate_embedding(graphiti.embedder)
            await edge.save(driver)
        return node.uuid

    return await graph_store._run_scoped(scope, seed)


async def _search_ranking(graph_store: GraphitiStore, scope: GraphScope, query: str) -> list[str]:
    """The names Graphiti's hybrid search ranks for ``query``, best first, as a lookup without an exact name sees them."""

    async def search(graphiti: Graphiti) -> list[str]:
        results = await graphiti.search_(
            query,
            config=NODE_HYBRID_SEARCH_RRF.model_copy(update={"limit": 5}),
            group_ids=None,
        )
        return [node.name for node in results.nodes]

    return await graph_store._run_scoped(scope, search)


@pytest.mark.asyncio
async def test_entity_prefers_an_exact_name_over_a_better_search_hit(store: GraphitiStore) -> None:
    """A name that matches an entity exactly finds it, even where search ranks a longer name higher."""
    await _seed_entity(
        store,
        ALPHA,
        "Dana - Brokerage",
        summary="Dana dana dana brokerage account",
    )
    # The exact entity's name embedding points away from the query, as a real embedding can for a bare first name.
    await _seed_entity(store, ALPHA, "Dana", summary="A person.", facts=3, name_embedding=[1.0] * 32)
    assert (await _search_ranking(store, ALPHA, "dana"))[0] == "Dana - Brokerage"

    entity = await store.entity(ALPHA, "dana")

    assert entity is not None
    assert entity.name == "Dana"
    assert entity.summary == "A person."
    assert len(entity.facts) == 3
    assert entity.others == []


@pytest.mark.asyncio
async def test_entity_with_several_exact_names_picks_the_one_with_most_facts(store: GraphitiStore) -> None:
    """Names that differ only in case are all exact matches, and the entity with the most facts wins."""
    stray = await _seed_entity(store, ALPHA, "dana", summary="A stray duplicate.", facts=1)
    await _seed_entity(store, ALPHA, "Dana", summary="A person.", facts=3)
    another = await _seed_entity(store, ALPHA, "DANA", summary="Another duplicate.")

    entity = await store.entity(ALPHA, "Dana")

    assert entity is not None
    assert entity.summary == "A person."
    # The other entities of that name are listed, most facts first, so they can be looked up and merged by id.
    assert entity.others == [_EntityRef(name="dana", uuid=stray), _EntityRef(name="DANA", uuid=another)]


@pytest.mark.asyncio
async def test_entity_with_equally_many_facts_picks_the_oldest(store: GraphitiStore) -> None:
    """Exact names with the same number of facts resolve to the oldest entity, whatever order they were stored in."""
    await _seed_entity(store, ALPHA, "DANA", summary="Stored first, created later.", facts=2, created_at=MAR)
    await _seed_entity(store, ALPHA, "dana", summary="Stored second, created earlier.", facts=2, created_at=JAN)
    await _seed_entity(store, BETA, "DANA", summary="Stored first, created earlier.", facts=2, created_at=JAN)
    await _seed_entity(store, BETA, "dana", summary="Stored second, created later.", facts=2, created_at=MAR)

    stored_second = await store.entity(ALPHA, "Dana")
    stored_first = await store.entity(BETA, "Dana")

    assert stored_second is not None
    assert stored_second.summary == "Stored second, created earlier."
    assert stored_first is not None
    assert stored_first.summary == "Stored first, created earlier."


@pytest.mark.asyncio
async def test_entity_without_exact_match_lists_other_close_matches(store: GraphitiStore) -> None:
    """With no exact name, the best search hit is the entity and the next hits are listed as other close matches."""
    for name in ("Atlas dashboard v2", "Atlas Labs", "Project dashboard"):
        await _seed_entity(store, ALPHA, name, summary=f"{name} summary.")

    entity = await store.entity(ALPHA, "Atlas dashboard")

    assert entity is not None
    ranking = await _search_ranking(store, ALPHA, "Atlas dashboard")
    assert ranking[0] == "Atlas dashboard v2"
    assert sorted(ranking) == ["Atlas Labs", "Atlas dashboard v2", "Project dashboard"]
    assert entity.name == ranking[0]
    # Equally scored alternatives may be returned in either order across queries.
    assert sorted(other.name for other in entity.others) == sorted(ranking[1:])


@pytest.mark.asyncio
async def test_entity_looks_up_the_one_name_an_alias_or_id_stands_for(store: GraphitiStore) -> None:
    """A configured alias, Matrix ID, or agent key finds the entity under its one name, ahead of one named the alias.

    The entity named exactly as asked is listed with its id, so a duplicate extracted under the alias can be merged.
    """
    stray = await _seed_entity(store, ALPHA, "Robin", summary="A stray duplicate.")
    by_id = await _seed_entity(store, ALPHA, "@robin:example.test", summary="Extracted under the Matrix ID.")
    await _seed_entity(store, ALPHA, "Robin Vale", summary="A person.", facts=2)
    await _seed_entity(store, ALPHA, "Mind", summary="The agent.")

    for name in ("robin", "ROBIN VALE"):
        entity = await store.entity(ALPHA, name)
        assert entity is not None
        assert entity.name == "Robin Vale"
        assert entity.exact
    # A name asked for lists the entities under it, which are duplicates that only their ids reach.
    alias = await store.entity(ALPHA, "robin")
    assert alias is not None
    assert alias.others == [_EntityRef(name="Robin", uuid=stray)]
    matrix_id = await store.entity(ALPHA, "@robin:example.test")
    assert matrix_id is not None
    assert matrix_id.others == [_EntityRef(name="@robin:example.test", uuid=by_id)]
    matrix_id = await store.entity(ALPHA, "@robin:example.test")
    assert matrix_id is not None
    assert matrix_id.name == "Robin Vale"
    mind = await store.entity(ALPHA, "mind")
    assert mind is not None
    assert mind.summary == "The agent."


@pytest.mark.asyncio
async def test_entity_falls_back_to_the_name_asked_for(store: GraphitiStore) -> None:
    """A graph extracted before an alias entry existed can hold only the alias, which is then found as asked."""
    await _seed_entity(store, ALPHA, "Robin Vale Consulting", summary="A company.")
    await _seed_entity(store, ALPHA, "Robin", summary="A person.", name_embedding=[1.0] * 32)

    entity = await store.entity(ALPHA, "Robin")

    assert entity is not None
    assert entity.summary == "A person."


async def _seed_edge(
    graph_store: GraphitiStore,
    scope: GraphScope,
    source_uuid: str,
    target_uuid: str,
    fact: str,
    *,
    source_description: str | None = None,
) -> str:
    """Store a fact between two stored entities, supported by one episode when ``source_description`` is given."""

    async def seed(graphiti: Graphiti) -> str:
        driver = graphiti.driver
        episodes = []
        if source_description is not None:
            episode = EpisodicNode(
                name="episode",
                group_id=scope.graph_name,
                source=EpisodeType.text,
                source_description=source_description,
                content=fact,
                valid_at=JAN,
            )
            await episode.save(driver)
            episodes.append(episode.uuid)
        edge = EntityEdge(
            source_node_uuid=source_uuid,
            target_node_uuid=target_uuid,
            name="RELATES",
            fact=fact,
            group_id=scope.graph_name,
            episodes=episodes,
            created_at=JAN,
            valid_at=JAN,
        )
        await edge.generate_embedding(graphiti.embedder)
        await edge.save(driver)
        return edge.uuid

    return await graph_store._run_scoped(scope, seed)


async def _graph_contents(graph_store: GraphitiStore, scope: GraphScope) -> tuple[set[str], set[tuple[str, str, str]]]:
    """Return a graph's entity names and its facts as (source, fact, target), checking every fact kept its embedding."""

    async def read(graphiti: Graphiti) -> tuple[set[str], set[tuple[str, str, str]]]:
        driver = graphiti.driver
        nodes, _, _ = await driver.execute_query("MATCH (n:Entity) RETURN n.name AS name")
        edges, _, _ = await driver.execute_query(
            "MATCH (s:Entity)-[e:RELATES_TO]->(t:Entity) "
            "RETURN s.name AS source, e.fact AS fact, t.name AS target, e.fact_embedding IS NOT NULL AS embedded",
        )
        assert all(edge["embedded"] for edge in edges)
        return {node["name"] for node in nodes}, {(edge["source"], edge["fact"], edge["target"]) for edge in edges}

    return await graph_store._run_scoped(scope, read)


@pytest.mark.asyncio
async def test_entity_is_found_by_its_id(store: GraphitiStore) -> None:
    """An id names one entity, even a duplicate that its name alone never reaches."""
    await _seed_entity(store, ALPHA, "Dana", summary="A person.", facts=2)
    duplicate = await _seed_entity(store, ALPHA, "Dana", summary="A duplicate.")

    entity = await store.entity(ALPHA, duplicate)

    assert entity is not None
    assert entity.uuid == duplicate
    assert entity.summary == "A duplicate."
    assert entity.others == []


@pytest.mark.asyncio
async def test_an_unknown_id_finds_no_entity(store: GraphitiStore) -> None:
    """An id that names no entity, such as one deleted or merged away, finds nothing rather than a fuzzy match."""
    gone = await _seed_entity(store, ALPHA, "Ali")
    # A name embedding equal to the id's, so a search for the id would rank this entity first.
    [id_embedding] = await _HashEmbedder().aembed([gone], purpose="query")
    await _seed_entity(store, ALPHA, "Alice Smith", summary="A person.", name_embedding=id_embedding)
    assert await store.delete_entity(ALPHA, gone) == "Ali"
    assert (await _search_ranking(store, ALPHA, gone))[0] == "Alice Smith"

    assert await store.entity(ALPHA, gone) is None
    assert await store.entity(ALPHA, gone.upper()) is None


@pytest.mark.asyncio
async def test_deleting_a_fact_removes_only_that_fact(store: GraphitiStore) -> None:
    """A deleted fact is gone from its own graph, its entities and other facts stay, and another graph's id finds nothing."""
    alice = await _seed_entity(store, ALPHA, "Alice")
    atlas = await _seed_entity(store, ALPHA, "Project Atlas")
    wrong = await _seed_edge(store, ALPHA, alice, atlas, "Alice waters the Atlas office plant")
    await _seed_edge(store, ALPHA, alice, atlas, "Alice leads Project Atlas")

    with _narrow_ai_policy_scope([], label="agents.mind"):
        with pytest.raises(AIPolicyError, match=r"memory\.embedder is blocked"):
            await store.search_facts(ALPHA, "Alice", limit=1)
        assert await store.delete_fact(BETA, wrong) is None
        assert await store.delete_fact(ALPHA, wrong) == "Alice waters the Atlas office plant"
        assert await store.delete_fact(ALPHA, wrong) is None

    assert await _graph_contents(store, ALPHA) == (
        {"Alice", "Project Atlas"},
        {("Alice", "Alice leads Project Atlas", "Project Atlas")},
    )


@pytest.mark.asyncio
async def test_deleting_an_entity_removes_it_with_its_facts(store: GraphitiStore) -> None:
    """A deleted entity takes the facts that touch it along, and leaves every other entity and fact alone."""
    path = await _seed_entity(store, ALPHA, "/home/alice/config.yaml", facts=2)
    alice = await _seed_entity(store, ALPHA, "Alice")
    atlas = await _seed_entity(store, ALPHA, "Project Atlas")
    await _seed_edge(store, ALPHA, alice, atlas, "Alice leads Project Atlas")

    assert await store.delete_entity(BETA, path) is None
    assert await store.delete_entity(ALPHA, path) == "/home/alice/config.yaml"
    assert await store.delete_entity(ALPHA, path) is None

    assert await _graph_contents(store, ALPHA) == (
        {"Counterpart 0", "Counterpart 1", "Alice", "Project Atlas"},
        {("Alice", "Alice leads Project Atlas", "Project Atlas")},
    )


@pytest.mark.asyncio
async def test_merging_moves_the_duplicates_facts_onto_the_kept_entity(store: GraphitiStore) -> None:
    """The duplicate's facts keep their direction, sources, and embedding on the kept entity, and the duplicate goes."""
    alice = await _seed_entity(store, ALPHA, "Alice Smith", summary="A person.")
    ali = await _seed_entity(store, ALPHA, "Ali", summary="A duplicate.")
    acme = await _seed_entity(store, ALPHA, "Acme")
    await _seed_edge(store, ALPHA, alice, acme, "Alice Smith founded Acme")
    await _seed_edge(store, ALPHA, acme, ali, "Acme employs Ali", source_description="tool_results: hr")
    await _seed_edge(store, ALPHA, ali, acme, "Ali chairs the Acme board")
    # A fact between the two would join the kept entity to itself.
    await _seed_edge(store, ALPHA, ali, alice, "Ali is short for Alice Smith")

    assert await store.merge_entities(ALPHA, ali, "missing") is None
    assert await store.merge_entities(BETA, ali, alice) is None
    merged = await store.merge_entities(ALPHA, ali, alice)

    assert merged == _MergedEntities(duplicate="Ali", into="Alice Smith", moved_facts=2)
    assert await _graph_contents(store, ALPHA) == (
        {"Alice Smith", "Acme"},
        {
            ("Alice Smith", "Alice Smith founded Acme", "Acme"),
            ("Acme", "Acme employs Ali", "Alice Smith"),
            ("Alice Smith", "Ali chairs the Acme board", "Acme"),
        },
    )
    entity = await store.entity(ALPHA, "Alice Smith")
    assert entity is not None
    assert entity.summary == "A person."
    employs = next(fact for fact in entity.facts if fact.fact == "Acme employs Ali")
    assert [source.description for source in employs.sources] == ["tool_results: hr"]


@pytest.mark.asyncio
async def test_a_fact_added_to_the_duplicate_during_a_merge_moves_too(store: GraphitiStore) -> None:
    """An episode extracted while a merge runs can add a fact to the duplicate, which the merge moves before deleting it."""
    alice = await _seed_entity(store, ALPHA, "Alice Smith")
    ali = await _seed_entity(store, ALPHA, "Ali")
    acme = await _seed_entity(store, ALPHA, "Acme")
    await _seed_edge(store, ALPHA, ali, acme, "Ali chairs the Acme board")
    load = EntityEdge.load_fact_embedding
    ingested: list[str] = []

    async def load_while_ingesting(edge: EntityEdge, driver: GraphDriver) -> None:
        await load(edge, driver)
        if not ingested:
            # What ingestion saves when an episode resolves a new fact against the duplicate.
            new = EntityEdge(
                source_node_uuid=ali,
                target_node_uuid=acme,
                name="RELATES",
                fact="Ali founded the Acme lab",
                group_id=ALPHA.graph_name,
                episodes=[],
                created_at=MAR,
                valid_at=MAR,
                fact_embedding=[1.0] * 32,
            )
            await new.save(driver)
            ingested.append(new.uuid)

    with patch.object(EntityEdge, "load_fact_embedding", load_while_ingesting):
        merged = await store.merge_entities(ALPHA, ali, alice)

    assert merged == _MergedEntities(duplicate="Ali", into="Alice Smith", moved_facts=2)
    assert await _graph_contents(store, ALPHA) == (
        {"Alice Smith", "Acme"},
        {
            ("Alice Smith", "Ali chairs the Acme board", "Acme"),
            ("Alice Smith", "Ali founded the Acme lab", "Acme"),
        },
    )


@pytest.mark.asyncio
async def test_concurrent_merges_keep_a_fact_between_both_duplicates(store: GraphitiStore) -> None:
    """Merges in one batch of tool calls run one after another, so a fact between their duplicates survives both."""
    alice = await _seed_entity(store, ALPHA, "Alice Smith")
    ali = await _seed_entity(store, ALPHA, "Ali")
    robert = await _seed_entity(store, ALPHA, "Robert Jones")
    bob = await _seed_entity(store, ALPHA, "Bob")
    await _seed_edge(store, ALPHA, ali, bob, "Ali mentors Bob")

    await asyncio.gather(store.merge_entities(ALPHA, ali, alice), store.merge_entities(ALPHA, bob, robert))

    assert await _graph_contents(store, ALPHA) == (
        {"Alice Smith", "Robert Jones"},
        {("Alice Smith", "Ali mentors Bob", "Robert Jones")},
    )


@pytest.mark.asyncio
async def test_an_entity_summary_can_be_rewritten(store: GraphitiStore) -> None:
    """A summary that still states a deleted fact can be rewritten, and a lookup reads the new one."""
    alice = await _seed_entity(store, ALPHA, "Alice", summary="Alice leads Project Atlas and waters the office plant.")

    with _narrow_ai_policy_scope([], label="agents.mind"):
        assert await store.update_entity_summary(BETA, alice, "Alice leads Project Atlas.") is None
        assert await store.update_entity_summary(ALPHA, alice, "Alice leads Project Atlas.") == "Alice"

    entity = await store.entity(ALPHA, alice)
    assert entity is not None
    assert entity.summary == "Alice leads Project Atlas."


@pytest.mark.asyncio
async def test_relate_logs_each_slow_native_operation_once(tmp_path: Path) -> None:
    """Time the cold open and each ordinary or transactional call without logging database content."""
    now = 0.0
    step = 0.25

    def clock() -> float:
        nonlocal now
        now += step
        return now

    with capture_logs() as logs, patch.object(clients_module, "monotonic", side_effect=clock):
        driver = await MindRoomRelateDriver.open(tmp_path / "scope", slow_operation_threshold_seconds=0.25)
        try:
            native = driver._store
            assert isinstance(native, RelateStore)
            step = 0.125
            await native.execute("RETURN 1")

            step = 0.25
            query = "CREATE (:Entity {name: 'private literal', summary: $summary})"
            parameters = {"summary": "private parameter"}
            await native.execute(query, parameters)
            async with native.transaction() as tx:
                await tx.execute(query, parameters)
            async with native.transaction() as tx:
                await tx.execute(query, parameters)
                await tx.rollback()
        finally:
            step = 0.5
            await driver.close()

    assert [entry for entry in logs if entry["event"] == "Slow RelateDB operation"] == [
        {
            "event": "Slow RelateDB operation",
            "log_level": "warning",
            "operation": operation,
            "store": "scope",
            "elapsed_ms": 500.0 if operation == "close" else 250.0,
            "outcome": "ok",
        }
        for operation in ("open", "execute", "commit", "execute", "commit", "execute", "rollback", "close")
    ]


@pytest.mark.asyncio
async def test_relate_logs_a_failed_cold_open_without_replacing_the_error() -> None:
    """Even a failed native open reports its duration, but not the exception message."""
    error = OSError("private details from RelateDB")
    with (
        capture_logs() as logs,
        patch.object(clients_module, "monotonic", side_effect=[0.0, 0.5]),
        patch.object(relate, "connect", side_effect=error),
        pytest.raises(OSError, match="private details from RelateDB") as raised,
    ):
        await MindRoomRelateDriver.open(slow_operation_threshold_seconds=0.25)

    assert raised.value is error
    assert logs == [
        {
            "event": "Slow RelateDB operation",
            "log_level": "warning",
            "operation": "open",
            "store": ":memory:",
            "elapsed_ms": 500.0,
            "outcome": "error",
            "error_type": "OSError",
        },
    ]


@pytest.mark.asyncio
async def test_relate_telemetry_cannot_fail_database_calls() -> None:
    """A broken log handler must not turn a successful native commit into an indeterminate write."""
    with patch.object(clients_module, "monotonic", side_effect=count(0.0, 0.5)):
        driver = await MindRoomRelateDriver.open(slow_operation_threshold_seconds=0.25)
        try:
            with patch.object(clients_module.logger, "warning", side_effect=RuntimeError("broken handler")) as warn:
                records, _, _ = await driver.execute_query("RETURN 1 AS value")
            assert records == [{"value": 1}]
            assert not driver.failed
            assert [call.kwargs["operation"] for call in warn.call_args_list] == ["execute", "commit"]
        finally:
            await driver.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(("threshold", "should_warn"), [("0.5", True), ("1.0", False), ("0", False), ("250ms", False)])
async def test_relate_uses_runtime_stack_threshold(tmp_path: Path, threshold: str, should_warn: bool) -> None:
    """With the detector off, valid thresholds still apply and malformed ones don't break the graph."""
    paths = resolve_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=tmp_path,
        process_env={
            "MINDROOM_EVENT_LOOP_STALL_THRESHOLD_SECONDS": "0",
            "MINDROOM_EVENT_LOOP_STALL_STACK_THRESHOLD_SECONDS": threshold,
        },
    )
    graph_store = GraphitiStore(
        paths.storage_root / "knowledge_graph" / "relate",
        GraphCall(Config, paths, asyncio.get_running_loop()),
    )
    with capture_logs() as logs, patch.object(clients_module, "monotonic", side_effect=count(0.0, 0.5)):
        try:
            entity_id = await _seed_entity(graph_store, ALPHA, "Alice", name_embedding=[1.0] * 32)
            entity = await graph_store.entity(ALPHA, "Alice")
            assert entity is not None
            assert entity.uuid == entity_id
        finally:
            await graph_store.close()

    slow_ops = [entry for entry in logs if entry["event"] == "Slow RelateDB operation"]
    if should_warn:
        assert [entry["store"] for entry in slow_ops if entry["operation"] == "open"] == [ALPHA.graph_name]
    else:
        assert not slow_ops


def _holds_embedding(value: object) -> bool:
    """Whether a Relate reply contains a vector or a numerical list of the test embedder's dimension."""
    if isinstance(value, Vector):
        return True
    if isinstance(value, Mapping):
        return any(_holds_embedding(item) for item in value.values())
    if isinstance(value, (list, tuple)):
        if len(value) == 32 and all(isinstance(item, float) for item in value):
            return True
        return any(_holds_embedding(item) for item in value)
    return False


@pytest.mark.asyncio
async def test_edge_fulltext_search_uses_index_hits_directly() -> None:
    """Return matching entity facts without scanning for each indexed edge or reading its vector."""
    driver = await MindRoomRelateDriver.open()
    try:
        await driver.build_indices_and_constraints()
        await driver.execute_query(
            """
            CREATE (n:Entity:Project {uuid: 'source'}), (m:Entity:Project {uuid: 'target'}),
                   (other:Entity), (external:Project),
                   (n)-[:RELATES_TO {uuid: 'hit', name: 'LEADS'}]->(m),
                   (n)-[:RELATES_TO {uuid: 'wrong-name', name: 'KNOWS'}]->(m),
                   (n)-[:RELATES_TO {uuid: 'invalid', name: 'LEADS', invalid_at: $invalid_at}]->(m),
                   (n)-[:RELATES_TO {uuid: 'wrong-label', name: 'LEADS'}]->(other),
                   (n)-[:RELATES_TO {uuid: 'non-entity', name: 'LEADS'}]->(external)
            """,
            invalid_at=MAR,
        )
        await driver.execute_query(
            "MATCH ()-[e:RELATES_TO]->() "
            "SET e.fact = 'OpenAI project', e.group_id = 'test', e.episodes = [], "
            "e.created_at = $created_at, e.fact_embedding = $embedding",
            created_at=JAN,
            embedding=[1.0] * 32,
        )
        filters = SearchFilters(
            node_labels=["Project"],
            edge_types=["LEADS"],
            invalid_at=[[DateFilter(comparison_operator=ComparisonOperator.is_null)]],
        )
        execute = RelateStore.execute

        async def check_query(
            graph: RelateStore,
            cypher: str,
            parameters: Mapping[str, object] | None = None,
        ) -> QueryResult:
            assert "MATCH (n:Entity)-[e:RELATES_TO {uuid:" not in cypher
            result = await execute(graph, cypher, parameters)
            assert not _holds_embedding(result.rows)
            return result

        with patch.object(RelateStore, "execute", check_query):
            hits = await driver.search_ops.edge_fulltext_search(driver, "OpenAI", filters, group_ids=["unused"])
            assert await driver.search_ops.edge_fulltext_search(driver, "(— _) :", filters) == []
            assert await driver.search_ops.edge_fulltext_search(driver, "OpenAI " * 128, filters) == []

        assert [(edge.uuid, edge.source_node_uuid, edge.target_node_uuid) for edge in hits] == [
            ("hit", "source", "target"),
        ]
    finally:
        await driver.close()


@pytest.mark.asyncio
async def test_lookups_do_not_read_embeddings_back(store: GraphitiStore) -> None:
    """Graphiti drops the embeddings its searches read, and parsing them stalled the event loop for every search."""
    await _seed_fact(store, ALPHA, fact="Alice leads Project Atlas", source_description="conversation: a", valid_at=JAN)
    rows: list[bool] = []
    query = RelateStore.execute

    async def recording_query(graph: RelateStore, *args: object, **kwargs: object) -> QueryResult:
        result = await query(graph, *args, **kwargs)
        # Check the actual materialized driver input, before Graphiti can discard attributes.
        rows.extend(_holds_embedding(row) for row in result.rows)
        return result

    with patch.object(RelateStore, "execute", recording_query):
        facts = await store.search_facts(ALPHA, "who leads Project Atlas", limit=5)
        # An exact name loads the entity by its uuid; any other text goes through Graphiti's node search.
        exact = await store.entity(ALPHA, "Alice")
        before_fuzzy = len(rows)
        fuzzy = await store.entity(ALPHA, "Atlas")

    assert [fact.fact for fact in facts] == ["Alice leads Project Atlas"]
    assert exact is not None
    assert [fact.fact for fact in exact.facts] == ["Alice leads Project Atlas"]
    assert fuzzy is not None
    assert fuzzy.name == "Project Atlas"
    assert before_fuzzy
    assert len(rows) > before_fuzzy
    assert not any(rows)


@pytest.mark.asyncio
async def test_graph_work_does_not_hold_the_event_loop(store: GraphitiStore) -> None:
    """A query waits for a task on the caller's loop, which can only run if Graphiti works on another loop."""
    await _seed_fact(store, ALPHA, fact="Alice leads Project Atlas", source_description="conversation: a", valid_at=JAN)
    querying = threading.Event()
    released = threading.Event()
    ran_on: list[threading.Thread] = []
    query = RelateStore.execute

    async def waiting_query(graph: RelateStore, *args: object, **kwargs: object) -> QueryResult:
        ran_on.append(threading.current_thread())
        querying.set()
        assert released.wait(timeout=10), "the caller's loop never ran while Graphiti queried"
        return await query(graph, *args, **kwargs)

    async def release() -> None:
        # Waiting in a worker thread keeps this loop free, so only a query on this loop could block the release.
        assert await asyncio.to_thread(querying.wait, 10)
        released.set()

    with patch.object(RelateStore, "execute", waiting_query):
        facts, _ = await asyncio.gather(store.search_facts(ALPHA, "who leads Project Atlas", limit=5), release())

    assert [fact.fact for fact in facts] == ["Alice leads Project Atlas"]
    assert ran_on
    assert threading.main_thread() not in ran_on


@pytest.mark.asyncio
async def test_a_cancelled_lookup_still_lets_the_store_close(store: GraphitiStore) -> None:
    """Cancelling a caller cancels its graph work, and closing afterwards stops the graph thread."""
    await _seed_fact(store, ALPHA, fact="Alice leads Project Atlas", source_description="conversation: a", valid_at=JAN)
    started = threading.Event()
    cancelled = threading.Event()

    async def slow_query(*_args: object, **_kwargs: object) -> QueryResult:
        started.set()
        try:
            return await asyncio.Future()
        except asyncio.CancelledError:
            cancelled.set()
            raise

    with patch.object(RelateStore, "execute", slow_query):
        lookup = asyncio.create_task(store.search_facts(ALPHA, "Alice", limit=5))
        assert await asyncio.to_thread(started.wait, 10)
        lookup.cancel()
        with pytest.raises(asyncio.CancelledError):
            await lookup
        # Checked before closing, which would cancel the graph work anyway.
        assert await asyncio.to_thread(cancelled.wait, 10)
    await store.close()

    assert not any(thread.name == "mindroom-knowledge-graph" for thread in threading.enumerate())


@pytest.mark.asyncio
async def test_cancelled_graph_submission_before_start_settles(store: GraphitiStore) -> None:
    """An accepted coroutine cancelled before its first step settles and lets the graph loop close."""
    assert await store.entity(ALPHA, "missing") is None
    assert store._graph_loop is not None
    paused, resume = threading.Event(), threading.Event()

    def pause() -> None:
        paused.set()
        assert resume.wait(5)

    async def work() -> None:
        pytest.fail("A prestart cancellation should not execute the graph operation")

    store._graph_loop.loop.call_soon_threadsafe(pause)
    assert await asyncio.to_thread(paused.wait, 5)
    coroutine = work()
    pending = asyncio.create_task(store._graph_loop.submit(coroutine))
    try:
        await asyncio.sleep(0)
        pending.cancel()
        await asyncio.sleep(0)
        assert not pending.done()
    finally:
        resume.set()
        outcome = await asyncio.gather(pending, return_exceptions=True)
    assert isinstance(outcome[0], asyncio.CancelledError)
    assert coroutine.cr_frame is None
    await store.close()


@pytest.mark.asyncio
async def test_closing_the_store_fails_a_lookup_it_interrupts(store: GraphitiStore) -> None:
    """A lookup cut short by closing the store fails like an outage, which the tool reports as unavailable."""
    await _seed_fact(store, ALPHA, fact="Alice leads Project Atlas", source_description="conversation: a", valid_at=JAN)
    started = threading.Event()

    async def slow_query(*_args: object, **_kwargs: object) -> QueryResult:
        started.set()
        return await asyncio.Future()

    with patch.object(RelateStore, "execute", slow_query):
        lookup = asyncio.create_task(store.search_facts(ALPHA, "Alice", limit=5))
        assert await asyncio.to_thread(started.wait, 10)
        await store.close()
        with pytest.raises(RuntimeError, match="cancelled on the other event loop"):
            await lookup


@pytest.mark.asyncio
async def test_extraction_goes_to_the_owners_loop_whoever_calls_first(store: GraphitiStore) -> None:
    """Extraction runs on the loop that created the store, even when a short-lived loop makes the first call."""
    await asyncio.to_thread(asyncio.run, store.search_facts(ALPHA, "anything", limit=1))

    graphiti = await _opened_client(store, ALPHA)

    assert graphiti.llm_client._call.loop is asyncio.get_running_loop()


@pytest.mark.asyncio
async def test_closing_an_unused_store_starts_no_thread(store: GraphitiStore) -> None:
    """A runtime whose store never ran anything does not start the graph thread to close it."""
    await store.close()

    assert not any(thread.name == "mindroom-knowledge-graph" for thread in threading.enumerate())


@pytest.mark.asyncio
async def test_overlapping_closes_wait_for_native_teardown_before_reopening(store: GraphitiStore) -> None:
    """Cancellation of the first closer cannot let another closer outrun the native shutdown."""
    entity_id = await _seed_entity(store, ALPHA, "Alice")
    native = _native(await _opened_client(store, ALPHA))
    closing, release = threading.Event(), threading.Event()
    close = MindRoomRelateDriver.close

    async def pause_close(driver: MindRoomRelateDriver) -> None:
        closing.set()
        assert await asyncio.to_thread(release.wait, 10)
        await close(driver)

    with patch.object(MindRoomRelateDriver, "close", pause_close):
        first = asyncio.create_task(store.close())
        try:
            assert await asyncio.to_thread(closing.wait, 10)
            first.cancel()
            second = asyncio.create_task(store.close())
            await asyncio.sleep(0)
            assert not second.done()
            with pytest.raises(RuntimeError, match="is closing"):
                await store.entity(ALPHA, entity_id)
        finally:
            release.set()
            with pytest.raises(asyncio.CancelledError):
                await first
        await second

    assert native.state is StoreState.CLOSED
    assert await store.entity(ALPHA, entity_id) is not None


def test_importing_graphiti_leaves_the_environment_alone(tmp_path: Path) -> None:
    """Graphiti loads a .env at import; MindRoom keeps that from changing its process environment."""
    dotenv_file = tmp_path / ".env"
    dotenv_file.write_text("KG_IMPORT_PROBE=leaked\n", encoding="utf-8")
    script = f"""
import os
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from unittest.mock import patch
import dotenv.main
from mindroom.knowledge_graph.store import _import_graphiti

ready = Barrier(2, timeout=10)
def start(_):
    ready.wait()
    _import_graphiti()

with patch.object(dotenv.main, "find_dotenv", return_value={str(dotenv_file)!r}), ThreadPoolExecutor(2) as threads:
    list(threads.map(start, range(2)))
assert "KG_IMPORT_PROBE" not in os.environ, "Graphiti's .env reached os.environ"
assert "PYTHON_DOTENV_DISABLED" not in os.environ
"""
    result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=False)

    assert result.returncode == 0, result.stderr


def test_graph_operations_install_graphiti_before_importing_it() -> None:
    """Every operation reaches the installing, guarded client before it imports anything from Graphiti."""
    script = """
import asyncio
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from mindroom.knowledge_graph.store import GraphitiStore

class ClientReached(Exception):
    pass

@asynccontextmanager
async def client(self, scope, *, write=False):
    assert "graphiti_core" not in sys.modules
    raise ClientReached
    yield

GraphitiStore._graphiti_client = client
store = GraphitiStore(Path("unused"))
for call in (
    store.search_facts(None, "q", 1),
    store.search_current_facts(None, "q", 1),
    store.entity(None, "n"),
    store.add_episode(None, None, None),
):
    try:
        asyncio.run(call)
    except ClientReached:
        pass
    else:
        raise AssertionError(f"{call.cr_code.co_name} did not reach the Graphiti client")
assert "graphiti_core" not in sys.modules, "Graphiti was imported before its client was built"
"""
    result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=False, timeout=15)

    assert result.returncode == 0, result.stderr


@pytest.mark.asyncio
async def test_lazy_loading_rejects_an_incompatible_relate_version(
    store: GraphitiStore,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Importable packages must still satisfy the extra's pin before we open a graph."""
    dist_info = tmp_path / "site" / "relate_db-1.6.0.dist-info"
    dist_info.mkdir(parents=True)
    (dist_info / "METADATA").write_text("Metadata-Version: 2.1\nName: relate-db\nVersion: 1.6.0\n", encoding="utf-8")
    monkeypatch.syspath_prepend(str(dist_info.parent))
    call = store._call()
    paths = replace(call.paths, process_env={"MINDROOM_NO_AUTO_INSTALL_TOOLS": "1"})
    store._call = lambda: replace(call, paths=paths)

    with pytest.raises(ImportError, match=r"relate-db 1\.6\.0 \(needs ==1\.5\.0\)"):
        await store.delete_fact(ALPHA, "missing")


@pytest.mark.asyncio
async def test_dependency_startup_failures_back_off_until_recovery(store: GraphitiStore) -> None:
    """Even calls across multiple graph scopes share the same capped cooldown."""
    now = 100.0
    error = "dependency installation failed"
    with patch.object(store_module, "monotonic", side_effect=lambda: now):
        with patch.object(store_module, "ensure_tool_deps", side_effect=RuntimeError(error)) as start:
            for attempts, delay in enumerate((5, 10, 20, 40, 80, 160, 300, 300), start=1):
                with pytest.raises(RuntimeError, match=rf"^{error}$"):
                    await store.delete_fact(ALPHA, "missing")
                with pytest.raises(RuntimeError, match=f"retry in {delay}s: {error}"):
                    await store.delete_fact(BETA, "missing")
                assert start.call_count == attempts
                now += delay

        assert await store.delete_fact(ALPHA, "missing") is None
    assert (store._startup_failures, store._startup_backoff_until, store._last_startup_error) == (0, 0, "")


@pytest.mark.asyncio
@pytest.mark.parametrize("reset_by", ["close", "new signature"])
async def test_startup_backoff_resets_on_close_or_config_change(store: GraphitiStore, reset_by: str) -> None:
    """The same store makes a new attempt immediately and starts the backoff again at five seconds."""
    with (
        patch.object(store_module, "monotonic", return_value=100.0),
        patch.object(store_module, "ensure_tool_deps", side_effect=RuntimeError("dependency install failed")) as start,
    ):
        with pytest.raises(RuntimeError, match=r"^dependency install failed$"):
            await store.delete_fact(ALPHA, "missing")
        if reset_by == "close":
            await store.close()
        else:
            store._call().config().memory.embedder.config.dimensions = 256
        with pytest.raises(RuntimeError, match=r"^dependency install failed$"):
            await store.delete_fact(ALPHA, "missing")
        with pytest.raises(RuntimeError, match="retry in 5s: dependency install failed"):
            await store.delete_fact(ALPHA, "missing")
        assert start.call_count == 2


@pytest.mark.asyncio
async def test_pool_evicts_idle_lru_handles_but_not_borrowed_ones(store: GraphitiStore, tmp_path: Path) -> None:
    """A full, busy pool waits; releasing one borrower evicts only that idle store and leaves data on disk."""
    with patch.object(store_module, "_MAX_OPEN_GRAPHS", 2):
        alpha_id = await _seed_entity(store, ALPHA, "Alice")
        alpha = await _opened_client(store, ALPHA)
        beta = await _opened_client(store, BETA)
        assert await _opened_client(store, ALPHA) is alpha  # Beta is now the LRU.
        gamma = await _opened_client(store, GAMMA)
    assert _native(beta).state is StoreState.CLOSED
    assert _native(alpha).state is StoreState.OPEN
    assert Path(_native(alpha).database) == tmp_path / "knowledge_graph" / "relate" / ALPHA.graph_name
    assert Path(_native(alpha).database).is_dir()

    async def contend() -> Graphiti:
        async with asyncio.TaskGroup() as tasks, store._graphiti_client(ALPHA) as held:
            async with store._graphiti_client(ALPHA) as another_borrower:
                assert another_borrower is held
            async with store._graphiti_client(GAMMA):
                waiting = tasks.create_task(_opened_client(store, BETA))
                await asyncio.sleep(0)  # Let the request reach the full pool.
                assert not waiting.done()
                assert _native(gamma).state is StoreState.OPEN
            # Alpha is older but still borrowed, so the waiter must evict Gamma.
            reopened_beta = await waiting
            assert _native(gamma).state is StoreState.CLOSED
            assert (await EntityNode.get_by_uuid(held.driver, alpha_id)).name == "Alice"
        return reopened_beta

    with patch.object(store_module, "_MAX_OPEN_GRAPHS", 2):
        reopened_beta = await asyncio.wait_for(store._run(contend()), timeout=15)
    assert reopened_beta is not beta
    await store.close()
    assert _native(alpha).state is _native(reopened_beta).state is StoreState.CLOSED
    assert await store.entity(ALPHA, alpha_id) is not None  # A new handle finds the persisted entity.


@pytest.mark.asyncio
async def test_embedder_reload_replaces_idle_handles_while_busy_handles_drain(store: GraphitiStore) -> None:
    """Idle scopes reopen immediately; a borrowed scope keeps its old embedder until release."""
    alpha = await _opened_client(store, ALPHA)
    beta = await _opened_client(store, BETA)
    assert alpha.embedder is beta.embedder
    call = store._call()
    config = call.config().model_copy(deep=True)
    config.memory.embedder.config.dimensions = 256

    async def reload() -> None:
        async with asyncio.TaskGroup() as tasks:
            async with store._graphiti_client(ALPHA) as held:
                store._call = lambda: replace(call, config=lambda: config)
                fresh_beta = await tasks.create_task(_opened_client(store, BETA))
                assert fresh_beta.embedder is not held.embedder
                assert _native(beta).state is StoreState.CLOSED
                waiting = tasks.create_task(_opened_client(store, ALPHA))
                await asyncio.sleep(0)
                assert not waiting.done()
                assert _native(alpha).state is StoreState.OPEN
                assert await held.embedder.create(["Alice"])
                assert (await held.driver.execute_query("RETURN 1 AS ok"))[0] == [{"ok": 1}]
            assert _native(alpha).state is StoreState.CLOSED
        assert waiting.result().embedder is fresh_beta.embedder

    await asyncio.wait_for(store._run(reload()), timeout=15)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "compatible",
    [pytest.param(False, id="same-dimension-model"), pytest.param(True, id="policy")],
)
async def test_a_scope_queued_at_the_pool_lock_checks_the_live_embedder(store: GraphitiStore, compatible: bool) -> None:
    """A queued scope cannot open with incompatible vectors, but can use a refreshed compatible client."""
    call = store._call()
    config = call.config()
    config.memory.embedder.config.dimensions = 32
    config.memory.embedder.tags = ["local"]
    scope = graph_scope("mind", config, call.paths, None)
    original = await _opened_client(store, BETA)
    updated = config.model_copy(deep=True)
    if compatible:
        updated.ai_policy = AIPolicyConfig(default="any", purposes={"embedding": ["local"]})
    else:
        updated.memory.embedder.config.model = "text-embedding-3-large"

    async def borrow_after_reload() -> Graphiti:
        lock = store._lock
        assert lock is not None
        async with lock:
            pending = asyncio.create_task(_opened_client(store, scope))
            await asyncio.sleep(0)  # Same loop: the borrower runs until it waits on the pool lock.
            assert not pending.done()
            store._call = lambda: replace(call, config=lambda: updated)
        return await pending

    if compatible:
        refreshed = await asyncio.wait_for(store._run(borrow_after_reload()), timeout=15)
        assert refreshed.embedder is not original.embedder
        assert _native(original).state is StoreState.CLOSED
    else:
        with pytest.raises(StaleGraphScopeError, match=scope.graph_name):
            await asyncio.wait_for(store._run(borrow_after_reload()), timeout=15)
        assert _native(original).state is StoreState.OPEN
        assert not Path(_native(original).database).with_name(scope.graph_name).exists()


@pytest.mark.asyncio
async def test_indeterminate_commit_disposes_the_handle(store: GraphitiStore) -> None:
    """A failed commit quarantines the handle before a queued episode can enter extraction."""
    entity_id = await _seed_entity(store, ALPHA, "Alice")
    old = await _opened_client(store, ALPHA)
    native = _native(old)
    writing, queued = asyncio.Event(), asyncio.Event()
    extracted: list[str] = []

    async def write(*, name: str, **_kwargs: object) -> None:
        extracted.append(name)

        async def statement(tx: GraphDriverSession) -> None:
            await tx.run("CREATE (:Entity {name: 'indeterminate'})")
            writing.set()
            await queued.wait()

        async with old.driver.session() as session:
            await session.execute_write(statement)

    async def run_writers() -> None:
        lock = store._graphs[ALPHA.graph_name].write_lock
        acquire = lock.acquire

        async def notify_acquire() -> bool:
            if lock.locked():
                queued.set()
            return await acquire()

        episode = EpisodeInput("conversation", "first", "hi", "conversation", JAN, ())
        usage = UsageTarget("mind", "session", None)
        with (
            patch.object(native, "_commit_native", side_effect=OSError("simulated disk failure")) as commit,
            patch.object(old, "add_episode", write),
            patch.object(lock, "acquire", notify_acquire),
        ):
            first = asyncio.create_task(store.add_episode(ALPHA, episode, usage))
            await writing.wait()
            second = asyncio.create_task(store.add_episode(ALPHA, replace(episode, name="second"), usage))
            failure, rejected = await asyncio.gather(first, second, return_exceptions=True)
        assert isinstance(failure, TransactionOutcomeIndeterminateError)
        assert isinstance(failure.__cause__, OSError)
        assert extracted == ["first"]
        assert isinstance(rejected, RuntimeError)
        commit.assert_called_once()

    await asyncio.wait_for(store._run(run_writers()), timeout=10)
    assert native.state is StoreState.CLOSED
    assert _native(await _opened_client(store, ALPHA)) is not native
    entity = await store.entity(ALPHA, entity_id)
    assert entity is not None
    assert entity.name == "Alice"
    await store.close()


@pytest.mark.asyncio
async def test_cancelled_queued_commit_disposes_the_handle(store: GraphitiStore) -> None:
    """A commit cancelled before reaching RelateDB must not leave its write on a reusable handle."""

    async def cancel_then_write() -> None:
        async with store._graphiti_client(ALPHA) as graphiti:
            driver = graphiti.driver
            assert isinstance(driver, MindRoomRelateDriver)
            native = _native(graphiti)
            executor = native._worker._executor
            submit = executor.submit
            queued_commit: Future[object] = Future()

            def submit_with_queued_commit(function: Callable[..., object], *args: object) -> Future[object]:
                if function != native._commit_native:
                    return submit(function, *args)
                # Leave the commit pending so the owner worker cancels it before it runs.
                task = asyncio.current_task()
                assert task is not None
                task.cancel()
                return queued_commit

            with (
                patch.object(executor, "submit", submit_with_queued_commit),
                pytest.raises(asyncio.CancelledError) as raised,
            ):
                async with native.transaction() as tx:
                    await tx.execute("CREATE (:Entity {name: 'cancelled'})")
            assert raised.value.__cause__ is None
            assert queued_commit.cancelled()
            assert native._gate.owner is None
            assert driver.failed

        assert native.state is StoreState.CLOSED
        async with store._graphiti_client(ALPHA) as fresh:
            assert _native(fresh) is not native
            await fresh.driver.execute_query("CREATE (:Entity {name: 'kept'})")
            records, _, _ = await fresh.driver.execute_query("MATCH (n:Entity) RETURN n.name AS name")
            assert records == [{"name": "kept"}]

    await asyncio.wait_for(store._run(cancel_then_write()), timeout=10)


@pytest.mark.asyncio
async def test_close_during_index_build_disposes_the_opening_handle(store: GraphitiStore) -> None:
    """Cancelling startup must dispose of the store that opened before the index build completed."""
    native: list[RelateStore] = []
    started = threading.Event()

    async def wait_for_indexes(driver: MindRoomRelateDriver) -> None:
        assert isinstance(driver._store, RelateStore)
        native.append(driver._store)
        started.set()
        await asyncio.Future()

    with patch.object(MindRoomRelateDriver, "build_indices_and_constraints", wait_for_indexes):
        lookup = asyncio.create_task(store.entity(ALPHA, "Alice"))
        assert await asyncio.to_thread(started.wait, 10)
        await asyncio.wait_for(store.close(), timeout=15)
        with pytest.raises(RuntimeError, match="cancelled on the other event loop"):
            await lookup
    assert native[0].state is StoreState.CLOSED


@pytest.mark.asyncio
async def test_legacy_graph_rebinds_embedding_health_after_rotation(store: GraphitiStore) -> None:
    """The cached legacy client must refresh its health recorder even when the graph name stays the same."""
    config = store._call().config()
    publish_embedder_health_config(config, new_lifetime=True)

    def build(
        pinned: Config,
        _paths: RuntimePaths,
        *,
        health_recorder: EmbedderHealthRecorder | None = None,
    ) -> _HashEmbedder:
        recorder = health_recorder or capture_embedder_health_recorder(pinned)
        recorder.record(None)
        return _HashEmbedder()

    with patch.object(store_module, "create_configured_embedder", side_effect=build) as factory:
        assert await store.search_facts(ALPHA, "Atlas", limit=1) == []
        assert reset_embedder_health_generation(config).record("replacement credentials rejected")
        assert await store.search_facts(ALPHA, "Atlas", limit=1) == []

    assert factory.call_count == 2
    assert get_embedder_failure() is None


@pytest.mark.asyncio
async def test_the_embedder_is_built_off_the_event_loop(store: GraphitiStore) -> None:
    """A local embedder installs packages and loads a model when built, which must not stall every agent's replies."""
    built_on: list[threading.Thread] = []

    def embedder(*_args: object, **_kwargs: object) -> _HashEmbedder:
        built_on.append(threading.current_thread())
        return _HashEmbedder()

    with patch.object(store_module, "create_configured_embedder", embedder):
        await store.search_facts(ALPHA, "anything", limit=1)

    assert built_on
    assert built_on[0] is not threading.main_thread()


@pytest.mark.asyncio
async def test_episode_embeddings_recheck_the_agents_live_allowlist(store: GraphitiStore) -> None:
    """The episode's entry scope cannot keep sending text after its agent loses the embedder's tag."""
    call = store._call()
    config = call.config()
    config.agents["mind"].allow_ai_tags = ["local"]
    config.memory.embedder.tags = ["local"]
    live = config
    store._call = lambda: replace(call, config=lambda: live)
    graphiti = await _opened_client(store, ALPHA)
    revoked = config.model_copy(deep=True)
    revoked.agents["mind"].allow_ai_tags = []

    async def extract(**_kwargs: object) -> None:
        nonlocal live
        assert await graphiti.embedder.create(["first"])
        live = revoked
        await graphiti.embedder.create(["second"])

    episode = EpisodeInput("conversation", "episode", "first and second", "conversation", JAN, ())
    with (
        patch.object(graphiti, "add_episode", extract),
        agent_ai_policy_scope(config, "mind"),
        pytest.raises(AIPolicyError, match=r"memory\.embedder is blocked"),
    ):
        await store.add_episode(ALPHA, episode, UsageTarget("mind", "!r:$t", None))


@pytest.mark.asyncio
async def test_extraction_sends_only_the_episode_itself(store: GraphitiStore) -> None:
    """Graphiti otherwise adds the graph's last ten episodes, from any conversation, to every extraction prompt.

    The episode is extracted into the entity types, with the generic type excluded and the instructions added: the
    built-in ones, the configured ones, and the names of the agents and people the episode knows.
    """
    store._call().config().knowledge_graph.extraction_instructions = "Focus on lab equipment."
    graphiti = await _opened_client(store, ALPHA)
    known = (KnownEntity("alice", "person", ("@alice:x",)),)
    episode = EpisodeInput("conversation", "conversation", "alice: hi", "conversation: room !r", JAN, known)

    with patch.object(graphiti, "add_episode", AsyncMock()) as add:
        await store.add_episode(ALPHA, episode, UsageTarget("mind", "!r:$t", None))

    assert add.await_args is not None
    kwargs = add.await_args.kwargs
    assert kwargs["previous_episode_uuids"] == []
    assert kwargs["entity_types"] is ENTITY_TYPES
    assert kwargs["excluded_entity_types"] == ["Entity"]
    assert kwargs["custom_extraction_instructions"] == extraction_instructions("Focus on lab equipment.", known)


@pytest.mark.asyncio
async def test_episodes_of_two_graphs_extracted_at_once_stay_apart(store: GraphitiStore) -> None:
    """Each episode lands in its own graph and charges its own conversation while another graph extracts alongside it."""
    both_extracting = asyncio.Event()
    charged: dict[str, set[str]] = {"alpha": set(), "beta": set()}

    async def extract(self: MindRoomLLMClient, messages: list[Message], response_model: type[BaseModel] | None) -> dict:
        del self
        episode = "alpha" if "alpha-only" in "\n".join(message.content for message in messages) else "beta"
        target = current_usage_target()
        assert target is not None
        charged[episode].add(target.session_id)
        if all(charged.values()):
            both_extracting.set()
        await both_extracting.wait()
        return {name: [] for name in response_model.model_fields} if response_model is not None else {}

    episodes = {
        scope: EpisodeInput("conversation", name, f"alice: {name}-only news", "conversation: room !r", JAN, ())
        for scope, name in ((ALPHA, "alpha"), (BETA, "beta"))
    }
    with patch.object(MindRoomLLMClient, "_extract", extract):
        await asyncio.wait_for(
            asyncio.gather(
                store.add_episode(ALPHA, episodes[ALPHA], UsageTarget("mind", "!r:$alpha", None)),
                store.add_episode(BETA, episodes[BETA], UsageTarget("mind", "!r:$beta", None)),
            ),
            timeout=30,
        )

    async def episode_names(graphiti: Graphiti) -> dict[str, str]:
        records, _, _ = await graphiti.driver.execute_query("MATCH (e:Episodic) RETURN e.uuid AS uuid, e.name AS name")
        return {record["uuid"]: record["name"] for record in records}

    alpha = await store._run_scoped(ALPHA, episode_names)
    beta = await store._run_scoped(BETA, episode_names)
    assert list(alpha.values()) == ["alpha"]
    assert list(beta.values()) == ["beta"]

    async def episodes_by_uuid(graphiti: Graphiti) -> set[tuple[str, str]]:
        nodes = await EpisodicNode.get_by_uuids(graphiti.driver, [*alpha, *beta])
        return {(node.name, node.group_id) for node in nodes}

    assert await store._run_scoped(ALPHA, episodes_by_uuid) == {("alpha", ALPHA.graph_name)}
    assert await store._run_scoped(BETA, episodes_by_uuid) == {("beta", BETA.graph_name)}
    assert charged == {"alpha": {"!r:$alpha"}, "beta": {"!r:$beta"}}
