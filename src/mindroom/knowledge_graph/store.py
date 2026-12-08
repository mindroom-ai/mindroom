"""The runtime's one Graphiti client and the graph operations MindRoom uses.

Graphiti, FalkorDB, and the embedded server load on first use, so a runtime without graph-enabled agents never
imports them. Each scope's graph is addressed by its ``graph_name``, which FalkorDB keeps as a separate graph.
"""

from __future__ import annotations

import asyncio
import functools
import os
import re
import threading
from dataclasses import dataclass
from math import ceil
from time import monotonic
from typing import TYPE_CHECKING, Any, Literal, Protocol

from mindroom.ai_policy import (
    refresh_active_ai_policy_scope,
    require_embedder_allowed,
    require_tags_allowed,
    retained_destination,
)
from mindroom.background_tasks import retry_delay_seconds, run_coroutine_until_complete
from mindroom.embeddings.factory import create_configured_embedder, embedder_client_signature
from mindroom.entity_resolution import prepared_entity_names_by_user_id
from mindroom.knowledge_graph.async_support import run_on_loop
from mindroom.knowledge_graph.extraction import ENTITY_TYPES, EXCLUDED_ENTITY_TYPES, extraction_instructions
from mindroom.knowledge_graph.names import entity_names
from mindroom.knowledge_graph.usage import usage_target
from mindroom.providers.model_http_client import aclose_model_http_client
from mindroom.tool_system.dependencies import ensure_tool_deps, optional_dependency_environment

if TYPE_CHECKING:
    from collections.abc import Callable, Coroutine, Sequence
    from datetime import datetime

    from graphiti_core import Graphiti
    from graphiti_core.driver.driver import GraphDriver
    from graphiti_core.edges import EntityEdge
    from graphiti_core.nodes import EpisodicNode

    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.embeddings.base import Embedder
    from mindroom.knowledge_graph.embedded_server import EmbeddedServer
    from mindroom.knowledge_graph.names import KnownEntity
    from mindroom.knowledge_graph.scope import GraphScope
    from mindroom.knowledge_graph.usage import UsageTarget

__all__ = [
    "EpisodeInput",
    "EpisodeKind",
    "GraphFact",
    "GraphStore",
    "GraphitiStore",
    "knowledge_graph_failure",
    "knowledge_graph_store",
    "record_knowledge_graph_failure",
    "set_knowledge_graph_store",
]

type EpisodeKind = Literal["conversation", "tool_results"]

_DOTENV_DISABLED = "PYTHON_DOTENV_DISABLED"
_FIRST_STARTUP_RETRY_SECONDS = 5
_MAX_STARTUP_RETRY_SECONDS = 300
# RediSearch rejects a fulltext query holding a word that is only a control character or an underscore, both of which
# Graphiti's FalkorDB sanitizer keeps (getzep/graphiti#1820); a tool's colored output carries such characters.
_CONTROL_CHARACTERS = str.maketrans(dict.fromkeys([*range(0x20), *range(0x7F, 0xA0)], " "))
# Facts listed for one entity, current ones first.
_MAX_ENTITY_FACTS = 30
# Entities a lookup takes per name it tries: the best is the answer, and the rest are named as other close matches
# after a fuzzy match, or as the other entities under that name after an exact one.
_ENTITY_CANDIDATES = 5
# The shape of an id, which an entity lookup never matches fuzzily, since a deleted or merged entity's id would find
# some unrelated entity.
_ID_PATTERN = re.compile(r"[0-9a-f]{8}(-[0-9a-f]{4}){3}-[0-9a-f]{12}", re.IGNORECASE)
# An entity's id, or its name: FalkorDB's Cypher has no case-insensitive regex, so names are compared lowercased. Among
# several exact matches the one with the most facts wins, because a duplicate extracted once has few; the oldest, then
# the lowest uuid, settles a tie so the same name always finds the same entity.
_EXACT_ENTITY_QUERY = """
MATCH (n:Entity) WHERE n.uuid = $name OR toLower(n.name) = toLower($name)
OPTIONAL MATCH (n)-[r:RELATES_TO]-()
RETURN n.uuid AS uuid, n.name AS name, n.created_at AS created_at, count(r) AS facts
ORDER BY facts DESC, created_at, uuid LIMIT $limit
"""

_SET_SUMMARY_QUERY = """
MATCH (n:Entity {uuid: $uuid}) SET n.summary = $summary
RETURN n.name AS name
"""


@dataclass(frozen=True)
class EpisodeInput:
    """One episode for Graphiti to extract entities and facts from."""

    kind: EpisodeKind
    name: str
    body: str
    source_description: str
    reference_time: datetime
    # The agents and people the episode knows, whose names the extraction instructions list.
    known_entities: tuple[KnownEntity, ...]


@dataclass(frozen=True)
class _FactSource:
    """An episode that supports a fact: its description, which starts with its kind, and when it was observed."""

    description: str
    observed_at: datetime | None


@dataclass(frozen=True)
class GraphFact:
    """A fact with the window it held in; ``invalid_at`` is set once later evidence superseded it."""

    uuid: str
    fact: str
    valid_at: datetime | None
    invalid_at: datetime | None
    # The newest supporting episodes, oldest first, and how many support the fact in all.
    sources: list[_FactSource]
    source_count: int


@dataclass(frozen=True)
class _EntityRef:
    """An entity's name and id."""

    name: str
    uuid: str


@dataclass(frozen=True)
class _GraphEntity:
    """An entity's summary and the facts that touch it, and the next closest entities, or the others of its name."""

    uuid: str
    name: str
    summary: str
    facts: list[GraphFact]
    others: list[_EntityRef]
    # Whether the entity was found by its id or exact name, so ``others`` are the other entities under that name
    # rather than close matches.
    exact: bool


@dataclass(frozen=True)
class _MergedEntities:
    """The names of a merged duplicate and the entity it went into, and how many of its facts moved."""

    duplicate: str
    into: str
    moved_facts: int


class GraphStore(Protocol):
    """The graph operations ingestion and the tool use."""

    async def add_episode(self, scope: GraphScope, episode: EpisodeInput, usage: UsageTarget) -> None:
        """Extract an episode into the scope's graph, charging extraction to ``usage``."""

    async def search_facts(self, scope: GraphScope, query: str, limit: int) -> list[GraphFact]:
        """Return the scope's facts most relevant to ``query``."""

    async def entity(self, scope: GraphScope, name: str) -> _GraphEntity | None:
        """Return the scope's entity with id ``name``, named ``name`` or the name it stands for, else the best fuzzy match."""

    async def delete_fact(self, scope: GraphScope, fact_id: str) -> str | None:
        """Delete the scope's fact with id ``fact_id`` and return its text, or None when it has none."""

    async def delete_entity(self, scope: GraphScope, entity_id: str) -> str | None:
        """Delete the scope's entity with id ``entity_id`` and its facts and return its name, or None when it has none."""

    async def merge_entities(self, scope: GraphScope, duplicate_id: str, into_id: str) -> _MergedEntities | None:
        """Move one entity's facts onto another of the scope and delete it, or return None when either is missing."""

    async def update_entity_summary(self, scope: GraphScope, entity_id: str, summary: str) -> str | None:
        """Replace the summary of the scope's entity with id ``entity_id`` and return its name, or None when it has none."""


_SHOWN_SOURCES = 3
_failure: str | None = None
_runtime_store: GraphStore | None = None


def knowledge_graph_store() -> GraphStore | None:
    """Return the running runtime's graph store, or None while no agent enables the graph."""
    return _runtime_store


def set_knowledge_graph_store(store: GraphStore | None) -> None:
    """Register the runtime's one graph store, or clear it with None."""
    global _runtime_store
    _runtime_store = store


def knowledge_graph_failure() -> str | None:
    """Return why the knowledge graph last failed, or None once it works again."""
    return _failure


def record_knowledge_graph_failure(detail: str | None) -> None:
    """Record a failure for ``/api/health``, or clear it with None."""
    global _failure
    _failure = detail


def _import_graphiti() -> None:
    """Import Graphiti and MindRoom's clients for it once, inside the optional-dependency scope.

    Graphiti calls ``load_dotenv()`` at import, which copies the first ``.env`` above its install into ``os.environ``;
    MindRoom reads ``.env`` files only deliberately, so that load is switched off while Graphiti imports.
    """
    previous = os.environ.get(_DOTENV_DISABLED)
    os.environ[_DOTENV_DISABLED] = "1"
    try:
        with optional_dependency_environment():
            # Importing any part of Graphiti runs its package import, which loads `graphiti_core.graphiti` too.
            import graphiti_core.driver.falkordb_driver  # noqa: F401, PLC0415
            from graphiti_core.driver.falkordb import fulltext  # noqa: PLC0415

            import mindroom.knowledge_graph.clients  # noqa: F401, PLC0415

            if not hasattr(fulltext.sanitize_falkor_fulltext_query, "__wrapped__"):
                sanitize = _keep_parseable_words(fulltext.sanitize_falkor_fulltext_query)
                fulltext.sanitize_falkor_fulltext_query = sanitize  # ty: ignore[invalid-assignment]
    finally:
        if previous is None:
            os.environ.pop(_DOTENV_DISABLED, None)
        else:
            os.environ[_DOTENV_DISABLED] = previous


def _keep_parseable_words(sanitize: Callable[[str], str]) -> Callable[[str], str]:
    """Wrap Graphiti's fulltext sanitizer so it also drops control characters and words without a letter or digit."""

    @functools.wraps(sanitize)
    def sanitize_query(query: str) -> str:
        words = sanitize(query.translate(_CONTROL_CHARACTERS)).split()
        return " ".join(word for word in words if any(character.isalnum() for character in word))

    return sanitize_query


async def _facts(driver: GraphDriver, edges: Sequence[EntityEdge]) -> list[GraphFact]:
    """Return edges as facts with the newest episodes that support them.

    Graphiti appends an episode to a fact each time it sees the fact again, so a fact explored every day gathers
    hundreds; loading and listing them all would make every lookup grow without bound.
    """
    from graphiti_core.nodes import EpisodicNode  # noqa: PLC0415

    shown = {edge.uuid: edge.episodes[-_SHOWN_SOURCES:] for edge in edges}
    episode_uuids = sorted({uuid for uuids in shown.values() for uuid in uuids})
    episodes: dict[str, EpisodicNode] = {}
    if episode_uuids:
        episodes = {episode.uuid: episode for episode in await EpisodicNode.get_by_uuids(driver, episode_uuids)}
    return [
        GraphFact(
            uuid=edge.uuid,
            fact=edge.fact,
            valid_at=edge.valid_at,
            invalid_at=edge.invalid_at,
            sources=[
                _FactSource(description=episode.source_description, observed_at=episode.valid_at)
                for uuid in shown[edge.uuid]
                if (episode := episodes.get(uuid)) is not None
            ],
            source_count=len(edge.episodes),
        )
        for edge in edges
    ]


class _GraphLoop:
    """The thread and event loop every Graphiti and FalkorDB call runs on.

    Graphiti spends hundreds of milliseconds of Python per episode on parsing and deduplication, which stalled every
    agent's replies while it shared the runtime loop. On its own thread it only competes for the GIL, which the
    interpreter hands over every few milliseconds.
    """

    def __init__(self) -> None:
        self.loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._serve, name="mindroom-knowledge-graph", daemon=True)
        self._thread.start()

    def _serve(self) -> None:
        asyncio.set_event_loop(self.loop)
        self.loop.run_forever()

    async def stop(self, close_client: Callable[[], Coroutine[Any, Any, None]]) -> None:
        """Drain graph work before closing its clients and stopping the loop."""

        async def shutdown() -> None:
            # In particular, cancel startup before waiting for its lock; a disk load can take minutes.
            await _cancel_other_tasks()
            try:
                await close_client()
            finally:
                await aclose_model_http_client()

        try:
            await run_on_loop(self.loop, shutdown())
        finally:
            self.loop.call_soon_threadsafe(self.loop.stop)
            await asyncio.to_thread(self._thread.join)
            self.loop.close()


async def _cancel_other_tasks() -> None:
    current = asyncio.current_task()
    tasks = [task for task in asyncio.all_tasks() if task is not current]
    for task in tasks:
        # Let a caller that already received cancellation finish cleaning up.
        if not task.cancelling():
            task.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)


class GraphitiStore:
    """Own one Graphiti client over the embedded database, rebuilt when the embedder settings change.

    The client, its database connection, and the embedded server live on the store's graph loop; the public methods
    run their work there and return the result to the caller's loop.
    """

    def __init__(
        self,
        config_provider: Callable[[], Config],
        runtime_paths: RuntimePaths,
        runtime_loop: asyncio.AbstractEventLoop,
    ) -> None:
        self._config_provider = config_provider
        self._runtime_paths = runtime_paths
        # The runtime's loop, which extraction calls go back to; taken from the owner, not from whoever calls first.
        self._runtime_loop = runtime_loop
        self._graph_loop: _GraphLoop | None = None
        self._closing = False
        self._lock: asyncio.Lock | None = None
        # Edits run one at a time: two merges in one batch of tool calls would each move a fact between their
        # duplicates and then delete the other's copy with their own duplicate.
        self._edit_lock: asyncio.Lock | None = None
        self._graphiti: Graphiti | None = None
        self._signature: str | None = None
        self._embedded_server: EmbeddedServer | None = None
        self._startup_backoff_until: float
        self._startup_failures: int
        self._last_startup_error: str
        self._reset_startup_backoff()

    async def _run[T](self, coroutine: Coroutine[Any, Any, T]) -> T:
        """Run ``coroutine`` on the graph loop, starting it on first use."""
        if self._closing:
            coroutine.close()
            msg = "The knowledge graph store is closing"
            raise RuntimeError(msg)
        if self._graph_loop is None:
            self._graph_loop = _GraphLoop()
            self._lock = asyncio.Lock()
            self._edit_lock = asyncio.Lock()
        return await run_on_loop(self._graph_loop.loop, coroutine)

    async def _run_edit[T](self, edit: Callable[[], Coroutine[Any, Any, T]]) -> T:
        """Run ``edit`` on the graph loop once the edits before it have finished."""

        async def locked() -> T:
            assert self._edit_lock is not None, "the lock is created with the graph loop"
            async with self._edit_lock:
                return await edit()

        return await self._run(locked())

    async def _graphiti_client(self) -> Graphiti:
        assert self._lock is not None, "the client is only used on the graph loop"
        async with self._lock:
            config = self._config_provider()
            signature = embedder_client_signature(config, self._runtime_paths)
            if self._signature != signature:
                self._reset_startup_backoff()
            # A server that died, for example from running out of memory, is replaced rather than failing every call.
            server_alive = self._embedded_server is not None and self._embedded_server.process.returncode is None
            if self._graphiti is not None and self._signature == signature and server_alive:
                return self._graphiti
            remaining = self._startup_backoff_until - monotonic()
            if remaining > 0:
                msg = f"Knowledge graph startup failed; retry in {ceil(remaining)}s: {self._last_startup_error}"
                raise RuntimeError(msg)
            await self._close_unlocked()
            self._signature = signature
            try:
                self._graphiti = await self._build(config)
            except Exception as exc:
                self._startup_failures += 1
                self._startup_backoff_until = monotonic() + retry_delay_seconds(
                    self._startup_failures,
                    initial_delay_seconds=_FIRST_STARTUP_RETRY_SECONDS,
                    max_delay_seconds=_MAX_STARTUP_RETRY_SECONDS,
                )
                self._last_startup_error = str(exc) or type(exc).__name__
                raise
            self._reset_startup_backoff()
            return self._graphiti

    def _reset_startup_backoff(self) -> None:
        self._startup_backoff_until = 0.0
        self._startup_failures = 0
        self._last_startup_error = ""

    async def _build(self, config: Config) -> Graphiti:
        await asyncio.to_thread(ensure_tool_deps, ["graphiti-core"], "knowledge_graph", self._runtime_paths)
        await asyncio.to_thread(_import_graphiti)
        # why-lazy: Graphiti, FalkorDB, and the embedded server are optional and load only for graph-enabled runtimes.
        from falkordb.asyncio import FalkorDB  # noqa: PLC0415
        from graphiti_core import Graphiti  # noqa: PLC0415

        from mindroom.knowledge_graph.clients import (  # noqa: PLC0415
            MindRoomEmbedder,
            MindRoomFalkorDriver,
            MindRoomLLMClient,
            UnusedCrossEncoder,
        )
        from mindroom.knowledge_graph.embedded_server import start_embedded_server  # noqa: PLC0415

        def check_embedder() -> None:
            live = self._config_provider()
            retained = retained_destination(config.memory.embedder, live.memory.embedder)
            with refresh_active_ai_policy_scope(live):
                require_tags_allowed(
                    live.ai_policy,
                    purpose="embedding",
                    destination="memory.embedder",
                    tags=retained.tags,
                )

        # Loading an embedder is only needed for AI operations, not database edits or exact lookups.
        async def load_embedder() -> Embedder:
            return await asyncio.to_thread(create_configured_embedder, config, self._runtime_paths)

        server = await start_embedded_server(self._runtime_paths.storage_root / "knowledge_graph")
        try:
            driver = MindRoomFalkorDriver(falkor_db=FalkorDB(unix_socket_path=server.socket_path))
            graphiti = Graphiti(
                graph_driver=driver,
                llm_client=MindRoomLLMClient(self._config_provider, self._runtime_paths, self._runtime_loop),
                embedder=MindRoomEmbedder(load_embedder, check_policy=check_embedder),
                cross_encoder=UnusedCrossEncoder(),
            )
        except Exception:
            await server.stop()
            raise
        self._embedded_server = server
        return graphiti

    async def add_episode(self, scope: GraphScope, episode: EpisodeInput, usage: UsageTarget) -> None:
        """Extract an episode into the scope's graph, charging extraction to ``usage``."""
        await self._run(self._add_episode(scope, episode, usage))

    async def search_facts(self, scope: GraphScope, query: str, limit: int) -> list[GraphFact]:
        """Return the scope's facts most relevant to ``query``, without an LLM call."""
        return await self._run(self._search_facts(scope, query, limit))

    async def entity(self, scope: GraphScope, name: str) -> _GraphEntity | None:
        """Return the scope's entity with id ``name``, named ``name`` or the name it stands for, else the best fuzzy match."""
        return await self._run(self._entity(scope, name))

    async def delete_fact(self, scope: GraphScope, fact_id: str) -> str | None:
        """Delete the scope's fact with id ``fact_id`` and return its text, or None when it has none."""
        return await self._run_edit(functools.partial(self._delete_fact, scope, fact_id))

    async def delete_entity(self, scope: GraphScope, entity_id: str) -> str | None:
        """Delete the scope's entity with id ``entity_id`` and its facts and return its name, or None when it has none."""
        return await self._run_edit(functools.partial(self._delete_entity, scope, entity_id))

    async def merge_entities(self, scope: GraphScope, duplicate_id: str, into_id: str) -> _MergedEntities | None:
        """Move one entity's facts onto another of the scope and delete it, or return None when either is missing."""
        return await self._run_edit(functools.partial(self._merge_entities, scope, duplicate_id, into_id))

    async def update_entity_summary(self, scope: GraphScope, entity_id: str, summary: str) -> str | None:
        """Replace the summary of the scope's entity with id ``entity_id`` and return its name, or None when it has none."""
        return await self._run_edit(functools.partial(self._update_entity_summary, scope, entity_id, summary))

    async def _add_episode(self, scope: GraphScope, episode: EpisodeInput, usage: UsageTarget) -> None:
        require_embedder_allowed(self._config_provider())
        # The client installs and imports Graphiti first, so the imports below find it loaded.
        graphiti = await self._graphiti_client()
        from graphiti_core.nodes import EpisodeType  # noqa: PLC0415

        with usage_target(usage):
            await graphiti.add_episode(
                name=episode.name,
                episode_body=episode.body,
                source_description=episode.source_description,
                reference_time=episode.reference_time,
                source=EpisodeType.message if episode.kind == "conversation" else EpisodeType.text,
                group_id=scope.graph_name,
                # Graphiti otherwise adds the graph's ten newest episodes, from any conversation, to every prompt,
                # which multiplies extraction cost and overflows smaller context windows; an episode carries its own context.
                previous_episode_uuids=[],
                entity_types=ENTITY_TYPES,
                excluded_entity_types=EXCLUDED_ENTITY_TYPES,
                custom_extraction_instructions=extraction_instructions(
                    self._config_provider().knowledge_graph.extraction_instructions,
                    episode.known_entities,
                ),
            )

    async def _search_facts(self, scope: GraphScope, query: str, limit: int) -> list[GraphFact]:
        require_embedder_allowed(self._config_provider())
        graphiti = await self._graphiti_client()
        from graphiti_core.search.search_config_recipes import EDGE_HYBRID_SEARCH_RRF  # noqa: PLC0415

        results = await graphiti.search_(
            query,
            config=EDGE_HYBRID_SEARCH_RRF.model_copy(update={"limit": limit}),
            group_ids=[scope.graph_name],
        )
        return await _facts(graphiti.driver.clone(database=scope.graph_name), results.edges)

    async def _entity(self, scope: GraphScope, name: str) -> _GraphEntity | None:
        graphiti = await self._graphiti_client()
        from graphiti_core.edges import EntityEdge  # noqa: PLC0415
        from graphiti_core.nodes import EntityNode  # noqa: PLC0415
        from graphiti_core.search.search_config_recipes import NODE_HYBRID_SEARCH_RRF  # noqa: PLC0415

        driver = graphiti.driver.clone(database=scope.graph_name)
        # Ingestion names a known agent or person by one name, which an alias, agent key, or Matrix ID stands for; a
        # graph extracted before that name was settled can still hold only the name asked for.
        config = self._config_provider()
        agent_keys = await asyncio.to_thread(prepared_entity_names_by_user_id, config, self._runtime_paths)
        canonical = entity_names(config, agent_keys).canonical(name)
        # Hybrid search ranks an entity whose summary or longer name mentions the text above one named exactly that
        # (a bare first name), so an exact name is looked up first. The entity under the one name comes first, and the
        # others named either way are duplicates, such as one extracted under an alias, that only their ids reach.
        records: dict[str, str] = {}
        for exact in dict.fromkeys([canonical, name]):
            found, _, _ = await driver.execute_query(_EXACT_ENTITY_QUERY, name=exact, limit=_ENTITY_CANDIDATES)
            records.update((record["uuid"], record["name"]) for record in found)
        if records:
            first, *rest = records
            node = await EntityNode.get_by_uuid(driver, first)
            others = [_EntityRef(records[uuid], uuid) for uuid in rest]
        elif _ID_PATTERN.fullmatch(name):
            return None
        else:
            results = await graphiti.search_(
                canonical,
                config=NODE_HYBRID_SEARCH_RRF.model_copy(update={"limit": _ENTITY_CANDIDATES}),
                group_ids=[scope.graph_name],
            )
            if not results.nodes:
                return None
            node = results.nodes[0]
            others = [_EntityRef(other.name, other.uuid) for other in results.nodes[1:]]
        edges = await EntityEdge.get_by_node_uuid(driver, node.uuid)
        # Current facts first, then the most recently valid.
        edges.sort(key=lambda edge: (edge.invalid_at is not None, -(edge.valid_at or edge.created_at).timestamp()))
        return _GraphEntity(
            uuid=node.uuid,
            name=node.name,
            summary=node.summary,
            facts=await _facts(driver, edges[:_MAX_ENTITY_FACTS]),
            others=others,
            exact=bool(records),
        )

    async def _delete_fact(self, scope: GraphScope, fact_id: str) -> str | None:
        graphiti = await self._graphiti_client()
        from graphiti_core.edges import EntityEdge  # noqa: PLC0415
        from graphiti_core.errors import EdgeNotFoundError  # noqa: PLC0415

        driver = graphiti.driver.clone(database=scope.graph_name)
        try:
            edge = await EntityEdge.get_by_uuid(driver, fact_id)
        except EdgeNotFoundError:
            return None
        await edge.delete(driver)
        return edge.fact

    async def _delete_entity(self, scope: GraphScope, entity_id: str) -> str | None:
        graphiti = await self._graphiti_client()
        from graphiti_core.errors import NodeNotFoundError  # noqa: PLC0415
        from graphiti_core.nodes import EntityNode  # noqa: PLC0415

        driver = graphiti.driver.clone(database=scope.graph_name)
        try:
            node = await EntityNode.get_by_uuid(driver, entity_id)
        except NodeNotFoundError:
            return None
        # Deleting a node detaches it, which deletes every fact that touches it.
        await node.delete(driver)
        return node.name

    async def _merge_entities(self, scope: GraphScope, duplicate_id: str, into_id: str) -> _MergedEntities | None:
        assert duplicate_id != into_id, "merging an entity into itself would delete it"
        graphiti = await self._graphiti_client()
        from graphiti_core.edges import EntityEdge  # noqa: PLC0415
        from graphiti_core.errors import NodeNotFoundError  # noqa: PLC0415
        from graphiti_core.nodes import EntityNode  # noqa: PLC0415

        driver = graphiti.driver.clone(database=scope.graph_name)
        try:
            duplicate = await EntityNode.get_by_uuid(driver, duplicate_id)
            into = await EntityNode.get_by_uuid(driver, into_id)
        except NodeNotFoundError:
            return None
        moved = 0
        seen: set[str] = set()
        # Ingestion can add a fact to the duplicate while its facts move, so they are listed again until none is new.
        while edges := [e for e in await EntityEdge.get_by_node_uuid(driver, duplicate.uuid) if e.uuid not in seen]:
            for edge in edges:
                seen.add(edge.uuid)
                source, target = (
                    into.uuid if end == duplicate.uuid else end
                    for end in (edge.source_node_uuid, edge.target_node_uuid)
                )
                # A fact between the two would join the kept entity to itself; deleting the duplicate deletes it.
                if source == target:
                    continue
                # Saving writes every property, so the embedding that lookups never load is loaded first.
                await edge.load_fact_embedding(driver)
                edge.source_node_uuid, edge.target_node_uuid = source, target
                # This adds the fact to the kept entity under the same id; deleting the duplicate removes the original,
                # so a merge interrupted in between leaves both, and repeating it saves the same facts again and finishes.
                await edge.save(driver)
                moved += 1
        await duplicate.delete(driver)
        return _MergedEntities(duplicate=duplicate.name, into=into.name, moved_facts=moved)

    async def _update_entity_summary(self, scope: GraphScope, entity_id: str, summary: str) -> str | None:
        graphiti = await self._graphiti_client()
        driver = graphiti.driver.clone(database=scope.graph_name)
        records, _, _ = await driver.execute_query(_SET_SUMMARY_QUERY, uuid=entity_id, summary=summary)
        return records[0]["name"] if records else None

    async def close(self) -> None:
        """Close the client, stop the embedded database server, and stop the graph loop."""
        graph_loop = self._graph_loop
        if graph_loop is None or self._closing:
            return
        self._closing = True
        try:
            await run_coroutine_until_complete(graph_loop.stop(self._close_on_graph_loop))
        finally:
            self._graph_loop = None
            self._closing = False

    async def _close_on_graph_loop(self) -> None:
        assert self._lock is not None, "the client is only used on the graph loop"
        async with self._lock:
            self._signature = None
            self._reset_startup_backoff()
            await self._close_unlocked()

    async def _close_unlocked(self) -> None:
        graphiti, self._graphiti = self._graphiti, None
        try:
            if graphiti is not None:
                await graphiti.close()
        finally:
            if self._embedded_server is not None:
                await self._embedded_server.stop()
                self._embedded_server = None
