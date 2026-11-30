"""The knowledge_graph tool reads only the caller's own graph and shows when each fact held and where it came from."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from typing import TYPE_CHECKING

import pytest

from mindroom.config.agent import AgentConfig, AgentPrivateConfig
from mindroom.config.main import Config
from mindroom.config.models import ModelConfig, ToolConfigEntry
from mindroom.constants import resolve_runtime_paths
from mindroom.custom_tools.knowledge_graph import KnowledgeGraphTools, _render_fact, with_knowledge_graph
from mindroom.knowledge.read_protocol import SearchHit
from mindroom.knowledge.search import AgentKnowledge, KnowledgeSource, KnowledgeSourceDescription
from mindroom.knowledge_graph.scope import graph_scope
from mindroom.knowledge_graph.store import (
    GraphFact,
    _EntityRef,
    _FactSource,
    _GraphEntity,
    _MergedEntities,
    set_knowledge_graph_store,
)
from mindroom.room_model_policy import RoomModelPolicy, room_model_policy_scope
from mindroom.tool_system.agent_tools import resolve_agent_tools
from mindroom.tool_system.registry import builtin_tool_registry
from mindroom.tool_system.toolkits import adapt_toolkit
from mindroom.tool_system.worker_routing import build_requester_execution_identity

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

    from mindroom.knowledge_graph.scope import GraphScope
    from mindroom.knowledge_graph.store import EpisodeInput
    from mindroom.knowledge_graph.usage import UsageTarget

ALICE = "@alice:example.test"
JAN = datetime(2026, 1, 5, tzinfo=UTC)
MAR = datetime(2026, 3, 9, tzinfo=UTC)
FACT_ID = "5f0c2a8e-0000-4000-8000-000000000001"
FACT = GraphFact(
    uuid=FACT_ID,
    fact="Alice leads Project Atlas",
    valid_at=JAN,
    invalid_at=MAR,
    sources=[
        _FactSource(
            description="tool_results: room !r thread $t; calls: get_repo 1a2b",
            observed_at=JAN,
        ),
    ],
    source_count=1,
)


class _DocsIndex:
    async def asearch(self, query: str, *, limit: int) -> list[SearchHit]:
        del query, limit
        return [SearchHit(content="Atlas runbook")]


@dataclass
class _Store:
    queries: list[tuple[str, str, int]] = field(default_factory=list)
    edits: list[tuple[str, ...]] = field(default_factory=list)
    failure: Exception | None = None

    async def add_episode(self, scope: GraphScope, episode: EpisodeInput, usage: UsageTarget) -> None:
        del scope, episode, usage
        raise AssertionError

    async def search_facts(self, scope: GraphScope, query: str, limit: int) -> list[GraphFact]:
        if self.failure is not None:
            raise self.failure
        self.queries.append((scope.graph_name, query, limit))
        return [FACT]

    async def entity(self, scope: GraphScope, name: str) -> _GraphEntity | None:
        self.queries.append((scope.graph_name, name, 0))
        if name == "Alice":
            return _GraphEntity(
                uuid="alice-id",
                name="Alice",
                summary="Alice leads Atlas.",
                facts=[FACT],
                # Duplicates under the same name and under an alias of it, which only their ids reach.
                others=[_EntityRef("alice", "stray-alice-id"), _EntityRef("Ali", "ali-id")],
                exact=True,
            )
        if name == "Dan":
            return _GraphEntity(
                uuid="dana-id",
                name="Dana",
                summary="A person.",
                facts=[],
                others=[_EntityRef("Dana Whitfield", "whitfield-id"), _EntityRef("Dana's workspace", "workspace-id")],
                exact=False,
            )
        return None

    async def delete_fact(self, scope: GraphScope, fact_id: str) -> str | None:
        if self.failure is not None:
            raise self.failure
        self.edits.append(("delete_fact", scope.graph_name, fact_id))
        return FACT.fact if fact_id == FACT_ID else None

    async def delete_entity(self, scope: GraphScope, entity_id: str) -> str | None:
        self.edits.append(("delete_entity", scope.graph_name, entity_id))
        return "Alice" if entity_id == "alice-id" else None

    async def merge_entities(self, scope: GraphScope, duplicate_id: str, into_id: str) -> _MergedEntities | None:
        self.edits.append(("merge_entities", scope.graph_name, duplicate_id, into_id))
        if (duplicate_id, into_id) == ("stray-alice-id", "alice-id"):
            return _MergedEntities(duplicate="alice", into="Alice", moved_facts=2)
        return None

    async def update_entity_summary(self, scope: GraphScope, entity_id: str, summary: str) -> str | None:
        self.edits.append(("update_entity_summary", scope.graph_name, entity_id, summary))
        return "Alice" if entity_id == "alice-id" else None


@pytest.fixture
def store() -> Iterator[_Store]:
    """Register a fake store as the runtime's graph store."""
    fake = _Store()
    set_knowledge_graph_store(fake)
    yield fake
    set_knowledge_graph_store(None)


def _config(*, enabled: bool = True, private: bool = False, edits: bool = False) -> Config:
    return Config(
        agents={
            "mind": AgentConfig(
                display_name="Mind",
                knowledge_graph=enabled,
                knowledge_graph_edits=edits,
                private=AgentPrivateConfig(per="user") if private else None,
            ),
        },
        models={"luna": ModelConfig(provider="openai", id="gpt-6-luna")},
        knowledge_graph={"model": "luna"},
    )


@pytest.mark.asyncio
async def test_search_graph_reads_only_the_callers_graph(tmp_path: Path, store: _Store) -> None:
    """A private agent's requester searches their own graph, chosen from their identity."""
    config = _config(private=True)
    paths = resolve_runtime_paths(config_path=tmp_path / "config.yaml", storage_path=tmp_path)
    identity = build_requester_execution_identity(agent_name="mind", runtime_paths=paths, requester_id=ALICE)
    tools = KnowledgeGraphTools("mind", config, paths, identity)

    text = await tools.knowledge_graph("search", "who leads Atlas")

    assert store.queries == [(graph_scope("mind", config, paths, identity).graph_name, "who leads Atlas", 10)]
    # Each fact shows when it held and what evidence supports it.
    assert "Alice leads Project Atlas" in text
    assert "valid 2026-01-05 until 2026-03-09 (superseded)" in text
    assert "tool_results: room !r thread $t; calls: get_repo 1a2b (2026-01-05)" in text
    # Ids are only for agents that may edit the graph.
    assert "id: " not in text


@pytest.mark.asyncio
async def test_knowledge_search_finds_facts_in_the_callers_graph(tmp_path: Path, store: _Store) -> None:
    """``search_knowledge_base`` also returns the caller's graph facts, labelled as graph facts."""
    config = _config(private=True)
    paths = resolve_runtime_paths(config_path=tmp_path / "config.yaml", storage_path=tmp_path)
    identity = build_requester_execution_identity(agent_name="mind", runtime_paths=paths, requester_id=ALICE)
    knowledge = with_knowledge_graph(None, "mind", config, paths, identity)

    hits = await knowledge.asearch("who leads Atlas")

    assert store.queries == [(graph_scope("mind", config, paths, identity).graph_name, "who leads Atlas", 10)]
    assert [(hit.content, hit.meta_data) for hit in hits] == [(_render_fact(FACT), {"source": "knowledge_graph"})]


@pytest.mark.asyncio
async def test_knowledge_search_keeps_the_agents_other_sources(tmp_path: Path, store: _Store) -> None:
    """The graph joins the agent's knowledge bases instead of replacing them."""
    paths = resolve_runtime_paths(config_path=tmp_path / "config.yaml", storage_path=tmp_path)
    docs = KnowledgeSource(KnowledgeSourceDescription("docs", "Runbooks."), _DocsIndex())
    knowledge = with_knowledge_graph(AgentKnowledge(sources=(docs,)), "mind", _config(), paths, None)

    hits = await knowledge.asearch("who leads Atlas")

    assert [source.description.base_id for source in knowledge.sources] == ["docs", "knowledge_graph"]
    assert [hit.content for hit in hits] == ["Atlas runbook", _render_fact(FACT)]
    assert len(store.queries) == 1


@pytest.mark.asyncio
async def test_knowledge_search_fails_rather_than_finding_nothing_in_a_stopped_graph(tmp_path: Path) -> None:
    """A graph that is not running is a failed source, so a graph-only search never looks empty."""
    paths = resolve_runtime_paths(config_path=tmp_path / "config.yaml", storage_path=tmp_path)
    knowledge = with_knowledge_graph(None, "mind", _config(), paths, None)

    with pytest.raises(RuntimeError, match="not running"):
        await knowledge.asearch("who leads Atlas")


def test_a_fact_with_more_sources_than_shown_says_how_many_more() -> None:
    """A fact re-seen many times lists its newest sources and counts the rest, so lookups stay small."""
    rendered = _render_fact(replace(FACT, source_count=120))

    assert rendered.count("tool_results:") == 1
    assert "and 119 earlier" in rendered


@pytest.mark.asyncio
@pytest.mark.usefixtures("store")
async def test_graph_entity_returns_summary_or_says_unknown(tmp_path: Path) -> None:
    """An entity lookup shows its summary and facts, and says when nothing matches."""
    paths = resolve_runtime_paths(config_path=tmp_path / "config.yaml", storage_path=tmp_path)
    tools = KnowledgeGraphTools("mind", _config(), paths, None)

    assert "Alice leads Atlas." in await tools.knowledge_graph("entity", "Alice")
    assert "No entity matches" in await tools.knowledge_graph("entity", "Nobody")


@pytest.mark.asyncio
@pytest.mark.usefixtures("store")
async def test_graph_entity_shows_other_close_matches(tmp_path: Path) -> None:
    """A fuzzy match names the next closest entities, and an exact match adds nothing."""
    paths = resolve_runtime_paths(config_path=tmp_path / "config.yaml", storage_path=tmp_path)
    tools = KnowledgeGraphTools("mind", _config(), paths, None)

    fuzzy = await tools.knowledge_graph("entity", "Dan")
    exact = await tools.knowledge_graph("entity", "Alice")

    assert fuzzy.endswith("\nOther close matches: Dana Whitfield, Dana's workspace")
    # Without ids a duplicate found under the name asked for cannot be looked up, so it is not offered.
    assert exact == "Alice: Alice leads Atlas.\n" + _render_fact(FACT)
    assert "(id " not in fuzzy + exact
    assert "id: " not in fuzzy + exact


@pytest.mark.asyncio
async def test_unavailable_graph_returns_a_readable_error(tmp_path: Path, store: _Store) -> None:
    """A database failure becomes a message the agent can relay, not an exception."""
    paths = resolve_runtime_paths(config_path=tmp_path / "config.yaml", storage_path=tmp_path)
    store.failure = ConnectionError("socket closed")

    text = await KnowledgeGraphTools("mind", _config(), paths, None).knowledge_graph("search", "Atlas")

    assert text.startswith("The knowledge graph is unavailable")
    # The error can carry request data or internals; the log keeps it, the agent and its requester do not.
    assert "socket closed" not in text


@pytest.mark.asyncio
async def test_search_limit_is_clamped(tmp_path: Path, store: _Store) -> None:
    """Limits stay between 1 and 50."""
    paths = resolve_runtime_paths(config_path=tmp_path / "config.yaml", storage_path=tmp_path)
    tools = KnowledgeGraphTools("mind", _config(), paths, None)

    await tools.knowledge_graph("search", "a", limit=0)
    await tools.knowledge_graph("search", "b", limit=500)

    assert [limit for _, _, limit in store.queries] == [1, 50]


def test_graph_enabled_agents_are_offered_the_tool() -> None:
    """Enabling the graph gives the agent its tool; disabling removes it."""

    def offered(config: Config) -> set[str]:
        return {entry.name for entry in resolve_agent_tools(config, "mind", builtin_tool_registry()).candidates()}

    assert "knowledge_graph" in offered(_config())
    assert "knowledge_graph" not in offered(_config(enabled=False))


def test_a_deferred_graph_tool_is_offered_only_once_it_attaches() -> None:
    """The graph setting never offers a tool the agent's own entry defers before the turn attaches it."""
    config = _config()
    config.agents["mind"].tools = [ToolConfigEntry(name="knowledge_graph", defer=True)]
    agent_tools = resolve_agent_tools(config, "mind", builtin_tool_registry())

    def offered(deferred: list[str]) -> bool:
        return "knowledge_graph" in {entry.name for entry in agent_tools.candidates(deferred=deferred)}

    assert offered(["knowledge_graph"])
    assert not offered([])


def test_graph_edits_are_offered_only_when_allowed(tmp_path: Path) -> None:
    """Read-only agents only see read actions and fields; editing agents see all 6 actions and edit fields."""
    paths = resolve_runtime_paths(config_path=tmp_path / "config.yaml", storage_path=tmp_path)

    reader = KnowledgeGraphTools("mind", _config(), paths, None)
    editor = KnowledgeGraphTools("mind", _config(edits=True), paths, None)

    assert set(reader.functions) == {"knowledge_graph"}
    assert set(editor.functions) == set(builtin_tool_registry().entries["knowledge_graph"].function_names)

    [reader_fn] = adapt_toolkit(reader).functions
    [editor_fn] = adapt_toolkit(editor).functions
    assert reader_fn.parameters["properties"]["action"]["enum"] == ["search", "entity"]
    assert set(reader_fn.parameters["properties"]) == {"action", "query", "limit"}
    assert "`delete_fact`" not in (reader_fn.description or "")
    assert "`search`" in (reader_fn.description or "")
    assert "`entity`" in (reader_fn.description or "")

    assert editor_fn.parameters["properties"]["action"]["enum"] == [
        "search",
        "entity",
        "update_summary",
        "merge",
        "delete_fact",
        "delete_entity",
    ]
    assert {"fact_id", "entity_id", "duplicate_id", "into_id", "summary"} <= set(editor_fn.parameters["properties"])
    assert "`delete_fact`" in (editor_fn.description or "")


@pytest.mark.asyncio
@pytest.mark.usefixtures("store")
async def test_an_editing_agent_sees_the_ids_it_edits_by(tmp_path: Path) -> None:
    """Facts, entities, and other matches, including a duplicate of the same name, show their ids."""
    paths = resolve_runtime_paths(config_path=tmp_path / "config.yaml", storage_path=tmp_path)
    tools = KnowledgeGraphTools("mind", _config(edits=True), paths, None)

    found = await tools.knowledge_graph("search", "who leads Atlas")
    exact = await tools.knowledge_graph("entity", "Alice")
    fuzzy = await tools.knowledge_graph("entity", "Dan")

    assert f"- Alice leads Project Atlas\n  id: {FACT_ID}\n" in found
    assert exact.startswith("Alice (id alice-id): Alice leads Atlas.\n")
    assert f"id: {FACT_ID}" in exact
    # Entities found under the name asked for are duplicates to merge, not close matches.
    assert exact.endswith("\nOther entities under this name: alice (id stray-alice-id), Ali (id ali-id)")
    assert fuzzy.endswith("\nOther close matches: Dana Whitfield (id whitfield-id), Dana's workspace (id workspace-id)")


@pytest.mark.asyncio
async def test_graph_edits_change_only_the_callers_graph(tmp_path: Path, store: _Store) -> None:
    """Each edit goes to the requester's own graph and reports what it changed or that the id is unknown."""
    config = _config(private=True, edits=True)
    paths = resolve_runtime_paths(config_path=tmp_path / "config.yaml", storage_path=tmp_path)
    identity = build_requester_execution_identity(agent_name="mind", runtime_paths=paths, requester_id=ALICE)
    graph = graph_scope("mind", config, paths, identity).graph_name
    tools = KnowledgeGraphTools("mind", config, paths, identity)

    assert (
        await tools.knowledge_graph("delete_fact", fact_id=FACT_ID) == "Deleted the fact 'Alice leads Project Atlas'."
    )
    assert await tools.knowledge_graph("delete_fact", fact_id="nope") == "No fact in your graph has id 'nope'."
    assert (
        await tools.knowledge_graph("delete_entity", entity_id="alice-id")
        == "Deleted 'Alice' and every fact that touched it."
    )
    assert await tools.knowledge_graph("delete_entity", entity_id="nope") == "No entity in your graph has id 'nope'."
    assert (
        await tools.knowledge_graph("merge", duplicate_id="stray-alice-id", into_id="alice-id")
        == "Merged 'alice' into 'Alice', moving 2 facts."
    )
    assert (
        await tools.knowledge_graph("merge", duplicate_id="nope", into_id="alice-id")
        == "'nope' or 'alice-id' is not the id of an entity in your graph."
    )
    assert (
        await tools.knowledge_graph("update_summary", entity_id="alice-id", summary="Alice leads Atlas.")
        == "Updated the summary of 'Alice'."
    )
    assert (
        await tools.knowledge_graph("update_summary", entity_id="nope", summary="x")
        == "No entity in your graph has id 'nope'."
    )

    assert store.edits == [
        ("delete_fact", graph, FACT_ID),
        ("delete_fact", graph, "nope"),
        ("delete_entity", graph, "alice-id"),
        ("delete_entity", graph, "nope"),
        ("merge_entities", graph, "stray-alice-id", "alice-id"),
        ("merge_entities", graph, "nope", "alice-id"),
        ("update_entity_summary", graph, "alice-id", "Alice leads Atlas."),
        ("update_entity_summary", graph, "nope", "x"),
    ]


@pytest.mark.asyncio
async def test_locked_room_cannot_rewrite_graph_entities(tmp_path: Path, store: _Store) -> None:
    """Lookup and deletion do not publish room content; summaries and merges must not reach the store."""
    paths = resolve_runtime_paths(config_path=tmp_path / "config.yaml", storage_path=tmp_path)
    tools = KnowledgeGraphTools("mind", _config(edits=True), paths, None)

    with room_model_policy_scope(RoomModelPolicy("!room:example.test", ("luna",))):
        updated = await tools.knowledge_graph("update_summary", entity_id="alice-id", summary="Private")
        merged = await tools.knowledge_graph("merge", duplicate_id="stray-alice-id", into_id="alice-id")
        assert all("room model lock" in result for result in (updated, merged))
        assert store.edits == []
        assert "Alice leads Atlas." in await tools.knowledge_graph("entity", "Alice")
        assert "Alice leads Project Atlas" in await tools.knowledge_graph("search", "Atlas")
        assert "Deleted the fact" in await tools.knowledge_graph("delete_fact", fact_id=FACT_ID)


@pytest.mark.asyncio
async def test_an_entity_is_not_merged_into_itself(tmp_path: Path, store: _Store) -> None:
    """Merging an entity into itself would delete it, so the store is never asked."""
    paths = resolve_runtime_paths(config_path=tmp_path / "config.yaml", storage_path=tmp_path)
    tools = KnowledgeGraphTools("mind", _config(edits=True), paths, None)

    assert (
        await tools.knowledge_graph("merge", duplicate_id="alice-id", into_id="alice-id")
        == "An entity cannot be merged into itself."
    )
    assert store.edits == []


@pytest.mark.asyncio
async def test_a_failed_edit_returns_a_readable_error(tmp_path: Path, store: _Store) -> None:
    """A database failure during an edit becomes a message the agent can relay, as for a lookup."""
    paths = resolve_runtime_paths(config_path=tmp_path / "config.yaml", storage_path=tmp_path)
    store.failure = ConnectionError("socket closed")

    text = await KnowledgeGraphTools("mind", _config(edits=True), paths, None).knowledge_graph(
        "delete_fact",
        fact_id=FACT_ID,
    )

    assert text == "The knowledge graph is unavailable right now; try again later."


@pytest.mark.asyncio
async def test_knowledge_graph_validates_actions_parameters_and_empty_summary(tmp_path: Path, store: _Store) -> None:
    """Invalid actions, missing/cross-action parameters, and disabled edits fail cleanly; empty summary is allowed."""
    paths = resolve_runtime_paths(config_path=tmp_path / "config.yaml", storage_path=tmp_path)
    reader = KnowledgeGraphTools("mind", _config(edits=False), paths, None)
    editor = KnowledgeGraphTools("mind", _config(edits=True), paths, None)

    assert (await reader.knowledge_graph("bogus", "Atlas")).startswith("Error: Unsupported action")  # type: ignore[arg-type]
    assert (await reader.knowledge_graph("delete_fact", fact_id=FACT_ID)).startswith(
        "Error: knowledge_graph_edits",
    )
    assert (await editor.knowledge_graph("bogus")).startswith("Error: Unsupported action")  # type: ignore[arg-type]
    assert "required" in await reader.knowledge_graph("search")
    assert "required" in await reader.knowledge_graph("search", query="   ")
    assert "required" in await reader.knowledge_graph("entity")
    assert "cannot be used" in await reader.knowledge_graph("entity", query="Alice", limit=5)
    assert "cannot be used" in await editor.knowledge_graph("search", query="Atlas", fact_id=FACT_ID)
    assert "cannot be used" in await editor.knowledge_graph("delete_fact", fact_id=FACT_ID, query="Atlas")
    assert "cannot be used" in await editor.knowledge_graph("delete_fact", fact_id=FACT_ID, limit=5)
    assert "required" in await editor.knowledge_graph("update_summary", entity_id="alice-id")
    assert "cannot be used" in await editor.knowledge_graph(
        "update_summary",
        entity_id="alice-id",
        summary="x",
        fact_id=FACT_ID,
    )
    assert "required" in await editor.knowledge_graph("merge", duplicate_id="stray-alice-id")
    assert "cannot be used" in await editor.knowledge_graph("merge", duplicate_id="a", into_id="b", entity_id="c")
    assert "required" in await editor.knowledge_graph("delete_fact")
    assert "cannot be used" in await editor.knowledge_graph("delete_fact", fact_id=FACT_ID, summary="x")
    assert "required" in await editor.knowledge_graph("delete_entity")
    assert "cannot be used" in await editor.knowledge_graph(
        "delete_entity",
        entity_id="alice-id",
        fact_id=FACT_ID,
    )
    assert store.edits == []

    # Empty string summary is distinct from omitted summary=None and reaches the store.
    assert (
        await editor.knowledge_graph("update_summary", entity_id="alice-id", summary="")
        == "Updated the summary of 'Alice'."
    )
    assert store.edits == [
        ("update_entity_summary", graph_scope("mind", _config(edits=True), paths, None).graph_name, "alice-id", ""),
    ]
