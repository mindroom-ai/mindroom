"""Graphiti operations over a pool of embedded RelateDB stores, one persistent store per scope.

Graphiti and RelateDB load on first use; a runtime without graph-enabled agents never imports them.
"""

from __future__ import annotations

import asyncio
import functools
import os
import re
import threading
from collections import OrderedDict
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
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
from mindroom.event_loop_stall import event_loop_stall_stack_threshold_seconds
from mindroom.knowledge_graph.async_support import run_on_loop
from mindroom.knowledge_graph.extraction import ENTITY_TYPES, EXCLUDED_ENTITY_TYPES, extraction_instructions
from mindroom.knowledge_graph.names import entity_names
from mindroom.knowledge_graph.scope import authorized_graph_memory_scope, graph_embedder_signature
from mindroom.knowledge_graph.usage import usage_target
from mindroom.providers.model_http_client import aclose_model_http_client
from mindroom.tool_system.dependencies import ensure_tool_deps, optional_dependency_environment

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Callable, Coroutine, Sequence

    from graphiti_core import Graphiti
    from graphiti_core.driver.driver import GraphDriver
    from graphiti_core.edges import EntityEdge
    from graphiti_core.nodes import EpisodicNode
    from graphiti_core.search.search_filters import SearchFilters

    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.embeddings.base import Embedder
    from mindroom.knowledge_graph.clients import MindRoomEmbedder, MindRoomRelateDriver
    from mindroom.knowledge_graph.names import KnownEntity
    from mindroom.knowledge_graph.scope import GraphScope
    from mindroom.knowledge_graph.usage import UsageTarget

__all__ = [
    "CurrentFacts",
    "EpisodeInput",
    "EpisodeKind",
    "GraphFact",
    "GraphStore",
    "GraphitiStore",
    "StaleGraphScopeError",
    "knowledge_graph_failure",
    "knowledge_graph_store",
    "record_knowledge_graph_failure",
    "set_knowledge_graph_store",
]

type EpisodeKind = Literal["conversation", "tool_results", "memory_human"]

_DOTENV_DISABLED = "PYTHON_DOTENV_DISABLED"
_FIRST_STARTUP_RETRY_SECONDS = 5
_MAX_STARTUP_RETRY_SECONDS = 300
# Four ingestion slots plus room for tool lookups. Each open store owns native resources and threads.
_MAX_OPEN_GRAPHS = 8
# CSI, OSC/DCS and related control strings, and short ESC sequences (e.g. a tool's colored output).
# Stop at another introducer of the same kind so unterminated strings cannot rescan the same body.
_ANSI_ESCAPE = re.compile(
    r"(?:\x1b\[|\x9b)[0-?]*[ -/]*[@-~]|(?:\x1b\]|\x9d)[^\x07\x1b\x9c\x9d]*(?:\x07|\x1b\\|\x9c)"
    r"|(?:\x1b[P^_X]|[\x90\x98\x9e\x9f])[^\x1b\x90\x98\x9c\x9e\x9f]*(?:\x1b\\|\x9c)|\x1b[ -/]*[0-~]",
)
_CONTROL_CHARACTERS = str.maketrans(dict.fromkeys([*range(0x20), *range(0x7F, 0xA0)], " "))
# Facts listed for one entity, current ones first.
_MAX_ENTITY_FACTS = 30
# Entities a lookup takes per name it tries: the best is the answer, and the rest are named as other close matches
# after a fuzzy match, or as the other entities under that name after an exact one.
_ENTITY_CANDIDATES = 5
# The shape of an id, which an entity lookup never matches fuzzily, since a deleted or merged entity's id would find
# some unrelated entity.
_ID_PATTERN = re.compile(r"[0-9a-f]{8}(-[0-9a-f]{4}){3}-[0-9a-f]{12}", re.IGNORECASE)
# Match an entity's id or case-insensitive name. The most facts wins, because a duplicate extracted once has few;
# the oldest, then the lowest uuid, settles a tie so the same name always finds the same entity.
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


class StaleGraphScopeError(RuntimeError):
    """The graph scope was resolved for an incompatible embedder."""


@dataclass(frozen=True, kw_only=True)
class CurrentFacts:
    """Select current graph memory evidence before applying the caller's limit."""

    exclude_uuids: tuple[str, ...] = ()
    fact_id: str | None = None


class GraphStore(Protocol):
    """The graph operations ingestion and the tool use."""

    async def add_episode(self, scope: GraphScope, episode: EpisodeInput, usage: UsageTarget) -> None:
        """Extract an episode into the scope's graph, charging extraction to ``usage``."""

    async def search_facts(
        self,
        scope: GraphScope,
        query: str,
        limit: int,
        *,
        current_only: bool = False,
    ) -> list[GraphFact]:
        """Return the scope's facts most relevant to ``query``."""

    async def current_facts(self, scope: GraphScope, limit: int, selection: CurrentFacts) -> list[GraphFact]:
        """Read current facts without embedding a query or reading entity summaries."""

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
            import mindroom.knowledge_graph.clients  # noqa: F401, PLC0415
    finally:
        if previous is None:
            os.environ.pop(_DOTENV_DISABLED, None)
        else:
            os.environ[_DOTENV_DISABLED] = previous


def _search_query(query: str) -> str:
    """Clean tool output and keep words; Relate BM25 can match everything on punctuation alone."""
    words = _ANSI_ESCAPE.sub("", query).translate(_CONTROL_CHARACTERS).split()
    return " ".join(word for word in words if any(character.isalnum() for character in word))


def _current_fact_filters() -> SearchFilters:
    """Graphiti must filter validity before ranking and limiting each search leg."""
    from graphiti_core.search.search_filters import ComparisonOperator, DateFilter, SearchFilters  # noqa: PLC0415

    as_of = datetime.now(UTC)
    missing = DateFilter(comparison_operator=ComparisonOperator.is_null)
    return SearchFilters(
        valid_at=[[missing], [DateFilter(date=as_of, comparison_operator=ComparisonOperator.less_than_equal)]],
        invalid_at=[[missing], [DateFilter(date=as_of, comparison_operator=ComparisonOperator.greater_than)]],
    )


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
    """The thread and event loop every Graphiti and RelateDB call runs on.

    Graphiti spends hundreds of milliseconds of Python per episode on parsing and deduplication, which stalled every
    agent's replies while it shared the runtime loop. On its own thread it only competes for the GIL, which the
    interpreter hands over every few milliseconds.
    """

    def __init__(self) -> None:
        self.loop = asyncio.new_event_loop()
        self._calls: set[asyncio.Task[Any]] = set()
        self._stopping = False
        self._thread = threading.Thread(target=self._serve, name="mindroom-knowledge-graph", daemon=True)
        self._thread.start()

    def _serve(self) -> None:
        asyncio.set_event_loop(self.loop)
        self.loop.run_forever()

    async def run[T](self, coroutine: Coroutine[Any, Any, T]) -> T:
        """Track calls separately from the cleanup tasks that they await."""

        async def call() -> T:
            if self._stopping:
                coroutine.close()
                msg = "The knowledge graph store is closing"
                raise RuntimeError(msg)
            task = asyncio.current_task()
            assert task is not None
            self._calls.add(task)
            try:
                return await coroutine
            finally:
                self._calls.remove(task)

        return await run_on_loop(self.loop, call())

    async def stop(self, close_client: Callable[[], Coroutine[Any, Any, None]]) -> None:
        """Drain graph work before closing its clients and stopping the loop."""

        async def shutdown() -> None:
            self._stopping = True
            # Let Relate's native open/close and transaction cleanup finish before cancelling any leftover tasks.
            await _cancel_tasks(list(self._calls))
            await _cancel_tasks([task for task in asyncio.all_tasks() if task is not asyncio.current_task()])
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


async def _cancel_tasks(tasks: Sequence[asyncio.Task[Any]]) -> None:
    for task in tasks:
        # Let a caller that already received cancellation finish cleaning up.
        if not task.cancelling():
            task.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)


@dataclass
class _OpenGraph:
    graphiti: Graphiti
    driver: MindRoomRelateDriver
    in_flight: int = 0


class GraphitiStore:
    """Own scoped Graphiti clients and their shared embedder, all used on the graph loop."""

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
        self._released: asyncio.Event | None = None
        self._graphs: OrderedDict[str, _OpenGraph] = OrderedDict()
        self._embedder: MindRoomEmbedder | None = None
        self._signature: str | None = None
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
            self._released = asyncio.Event()
        return await self._graph_loop.run(coroutine)

    @asynccontextmanager
    async def _graphiti_client(self, scope: GraphScope) -> AsyncIterator[Graphiti]:
        lock, released = self._lock, self._released
        assert lock is not None, "the pool is only used on the graph loop"
        assert released is not None, "the event is created with the pool lock"
        name = scope.graph_name
        while True:
            async with lock:
                entry = await self._acquire_graph(scope)
                if entry is not None:
                    entry.in_flight += 1
                    self._graphs.move_to_end(name)
                    break
                released.clear()
            await released.wait()
        try:
            yield entry.graphiti
        finally:
            # No await before releasing the reference, even when the borrower was cancelled.
            entry.in_flight -= 1
            if entry.in_flight == 0:
                released.set()
                if entry.driver.failed or entry.graphiti.embedder is not self._embedder:
                    async with lock:
                        if self._graphs.get(name) is entry and not entry.in_flight:
                            await self._evict(name)

    async def _acquire_graph(self, scope: GraphScope) -> _OpenGraph | None:
        """Acquire under the pool lock, or return None to wait for an in-flight call to release a handle."""
        config = self._config_provider()
        self._require_scope(scope, config)
        name = scope.graph_name
        signature = embedder_client_signature(config, self._runtime_paths)
        if self._signature != signature:
            self._signature = signature
            self._embedder = None
            self._reset_startup_backoff()
            for key in [key for key, handle in self._graphs.items() if not handle.in_flight]:
                await self._evict(key)
        if self._embedder is None:
            self._embedder = await self._prepare_embedder(config)
        entry = self._graphs.get(name)
        if entry is not None:
            if not entry.driver.failed and entry.graphiti.embedder is self._embedder:
                return entry
            if entry.in_flight:
                return None
            await self._evict(name)
        if len(self._graphs) >= _MAX_OPEN_GRAPHS:
            idle = next((key for key, handle in self._graphs.items() if not handle.in_flight), None)
            if idle is None:
                return None
            await self._evict(idle)
        entry = await self._open_graph(name, self._embedder)
        self._graphs[name] = entry
        return entry

    def _require_scope(self, scope: GraphScope, config: Config) -> None:
        """Refuse stale graph scopes before a request can touch their database or embedder."""
        if scope.memory:
            current = authorized_graph_memory_scope(
                scope.agent_name,
                config,
                self._runtime_paths,
                scope.execution_identity,
                None,
            )
            if current != scope:
                msg = "Graph memory no longer has the requested scope"
                raise StaleGraphScopeError(msg)
        elif scope.embedder_signature and scope.embedder_signature != graph_embedder_signature(config):
            msg = f"Knowledge graph scope {scope.graph_name!r} no longer matches the configured embedder"
            raise StaleGraphScopeError(msg)

    async def _evict(self, name: str) -> None:
        entry = self._graphs[name]
        assert not entry.in_flight, "a borrowed graph cannot be closed"
        del self._graphs[name]
        await entry.graphiti.close()

    async def _prepare_embedder(self, config: Config) -> MindRoomEmbedder:
        # Dependency startup is shared; a failure opening one scope's files does not back off other scopes.
        remaining = self._startup_backoff_until - monotonic()
        if remaining > 0:
            msg = f"Knowledge graph startup failed; retry in {ceil(remaining)}s: {self._last_startup_error}"
            raise RuntimeError(msg)
        try:
            await asyncio.to_thread(
                ensure_tool_deps,
                ["graphiti-core", "relate-db"],
                "knowledge_graph",
                self._runtime_paths,
            )
            await asyncio.to_thread(_import_graphiti)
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
        return self._new_embedder(config)

    def _reset_startup_backoff(self) -> None:
        self._startup_backoff_until = 0.0
        self._startup_failures = 0
        self._last_startup_error = ""

    def _new_embedder(self, config: Config) -> MindRoomEmbedder:
        from mindroom.knowledge_graph.clients import MindRoomEmbedder  # noqa: PLC0415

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

        return MindRoomEmbedder(load_embedder, check_policy=check_embedder)

    async def _open_graph(self, name: str, embedder: MindRoomEmbedder) -> _OpenGraph:
        from mindroom.knowledge_graph.clients import (  # noqa: PLC0415
            MindRoomGraphiti,
            MindRoomLLMClient,
            MindRoomRelateDriver,
            UnusedCrossEncoder,
        )

        # Relate's clone(database=...) returns the same driver. UUID and raw Cypher reads have no group filter.
        root = self._runtime_paths.storage_root / "knowledge_graph" / "relate"
        root.mkdir(parents=True, exist_ok=True)
        try:
            slow_operation_threshold_seconds = event_loop_stall_stack_threshold_seconds(self._runtime_paths)
        except ValueError:
            # The detector may be off, leaving its stack threshold unvalidated. Don't block graph access.
            slow_operation_threshold_seconds = None
        driver = await MindRoomRelateDriver.open(
            root / name,
            slow_operation_threshold_seconds=slow_operation_threshold_seconds,
        )
        try:
            graphiti = MindRoomGraphiti(
                graph_driver=driver,
                llm_client=MindRoomLLMClient(self._config_provider, self._runtime_paths, self._runtime_loop),
                embedder=embedder,
                cross_encoder=UnusedCrossEncoder(),
            )
            await graphiti.build_indices_and_constraints()
        except BaseException:
            await driver.close()
            raise
        return _OpenGraph(graphiti, driver)

    async def _run_scoped[T](
        self,
        scope: GraphScope,
        operation: Callable[[Graphiti], Coroutine[Any, Any, T]],
        *,
        edit: bool = False,
    ) -> T:
        async def leased() -> T:
            async with self._graphiti_client(scope) as graphiti:
                self._require_scope(scope, self._config_provider())
                return await operation(graphiti)

        async def locked() -> T:
            assert self._edit_lock is not None, "the lock is created with the graph loop"
            async with self._edit_lock:
                return await leased()

        return await self._run(locked() if edit else leased())

    async def add_episode(self, scope: GraphScope, episode: EpisodeInput, usage: UsageTarget) -> None:
        """Extract an episode into the scope's graph, charging extraction to ``usage``."""
        await self._run_scoped(scope, functools.partial(self._add_episode, scope, episode, usage))

    async def search_facts(
        self,
        scope: GraphScope,
        query: str,
        limit: int,
        *,
        current_only: bool = False,
    ) -> list[GraphFact]:
        """Return the scope's facts most relevant to ``query``, without an LLM call."""
        query = _search_query(query)
        if not query:
            return []
        return await self._run_scoped(scope, functools.partial(self._search_facts, query, limit, current_only))

    async def current_facts(self, scope: GraphScope, limit: int, selection: CurrentFacts) -> list[GraphFact]:
        """Read current facts from the human-only graph, optionally matching an edge ID."""
        if not scope.memory:
            return []
        return await self._run_scoped(scope, functools.partial(self._current_facts, limit, selection))

    async def entity(self, scope: GraphScope, name: str) -> _GraphEntity | None:
        """Return the scope's entity with id ``name``, named ``name`` or the name it stands for, else the best fuzzy match."""
        return await self._run_scoped(scope, functools.partial(self._entity, name))

    async def delete_fact(self, scope: GraphScope, fact_id: str) -> str | None:
        """Delete the scope's fact with id ``fact_id`` and return its text, or None when it has none."""
        return await self._run_scoped(scope, functools.partial(self._delete_fact, fact_id), edit=True)

    async def delete_entity(self, scope: GraphScope, entity_id: str) -> str | None:
        """Delete the scope's entity with id ``entity_id`` and its facts and return its name, or None when it has none."""
        return await self._run_scoped(scope, functools.partial(self._delete_entity, entity_id), edit=True)

    async def merge_entities(self, scope: GraphScope, duplicate_id: str, into_id: str) -> _MergedEntities | None:
        """Move one entity's facts onto another of the scope and delete it, or return None when either is missing."""
        return await self._run_scoped(scope, functools.partial(self._merge_entities, duplicate_id, into_id), edit=True)

    async def update_entity_summary(self, scope: GraphScope, entity_id: str, summary: str) -> str | None:
        """Replace the summary of the scope's entity with id ``entity_id`` and return its name, or None when it has none."""
        return await self._run_scoped(
            scope,
            functools.partial(self._update_entity_summary, entity_id, summary),
            edit=True,
        )

    async def _add_episode(
        self,
        scope: GraphScope,
        episode: EpisodeInput,
        usage: UsageTarget,
        graphiti: Graphiti,
    ) -> None:
        if scope.memory != (episode.kind == "memory_human"):
            msg = "Episode origin does not match the graph scope"
            raise ValueError(msg)
        if scope.memory:
            records, _, _ = await graphiti.driver.execute_query(
                "MATCH (n:Episodic {name: $name}) RETURN n.uuid AS uuid LIMIT 1",
                name=episode.name,
            )
            if records:
                return  # The episode committed before its ingestion cursor did.
        require_embedder_allowed(self._config_provider())
        from graphiti_core.nodes import EpisodeType  # noqa: PLC0415

        instructions = extraction_instructions(
            self._config_provider().knowledge_graph.extraction_instructions,
            episode.known_entities,
        )
        if scope.memory:
            instructions += (
                "\nLearn only facts the human asserts. A request to save, correct, or forget a memory "
                "is not evidence for the fact mentioned in that request."
            )
        with usage_target(usage):
            await graphiti.add_episode(
                name=episode.name,
                episode_body=episode.body,
                source_description=episode.source_description,
                reference_time=episode.reference_time,
                source=EpisodeType.message if episode.kind != "tool_results" else EpisodeType.text,
                group_id=scope.graph_name,
                # Graphiti otherwise adds the graph's ten newest episodes, from any conversation, to every prompt,
                # which multiplies extraction cost and overflows smaller context windows; an episode carries its own context.
                previous_episode_uuids=[],
                entity_types=ENTITY_TYPES,
                excluded_entity_types=EXCLUDED_ENTITY_TYPES,
                custom_extraction_instructions=instructions,
            )

    async def _search_facts(
        self,
        query: str,
        limit: int,
        current_only: bool,
        graphiti: Graphiti,
    ) -> list[GraphFact]:
        require_embedder_allowed(self._config_provider())
        from graphiti_core.search.search_config_recipes import EDGE_HYBRID_SEARCH_RRF  # noqa: PLC0415

        filters = _current_fact_filters() if current_only else None
        # This store already isolates the scope; Relate's grouped fulltext query can miss lexical matches.
        results = await graphiti.search_(
            query,
            config=EDGE_HYBRID_SEARCH_RRF.model_copy(update={"limit": limit}),
            group_ids=None,
            search_filter=filters,
        )
        return await _facts(graphiti.driver, results.edges)

    async def _current_facts(self, limit: int, selection: CurrentFacts, graphiti: Graphiti) -> list[GraphFact]:
        from graphiti_core.edges import EntityEdge  # noqa: PLC0415

        driver = graphiti.driver
        query = """
            MATCH ()-[e:RELATES_TO]->()
            WHERE ($fact_id = '' OR e.uuid = $fact_id) AND NOT e.uuid IN $excluded
              AND (e.valid_at IS NULL OR e.valid_at <= $as_of)
              AND (e.invalid_at IS NULL OR e.invalid_at > $as_of)
            RETURN e.uuid AS uuid ORDER BY e.created_at DESC, e.uuid LIMIT $limit
            """
        records, _, _ = await driver.execute_query(
            query,
            fact_id=selection.fact_id or "",
            excluded=list(selection.exclude_uuids),
            as_of=datetime.now(UTC),
            limit=limit,
        )
        ids = [row["uuid"] for row in records]
        if not ids:
            return []
        by_id = {edge.uuid: edge for edge in await EntityEdge.get_by_uuids(driver, ids)}
        return await _facts(driver, [by_id[uuid] for uuid in ids if uuid in by_id])

    async def _entity(self, name: str, graphiti: Graphiti) -> _GraphEntity | None:
        from graphiti_core.edges import EntityEdge  # noqa: PLC0415
        from graphiti_core.nodes import EntityNode  # noqa: PLC0415
        from graphiti_core.search.search_config_recipes import NODE_HYBRID_SEARCH_RRF  # noqa: PLC0415

        driver = graphiti.driver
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
            query = _search_query(canonical)
            if not query:
                return None
            results = await graphiti.search_(
                query,
                config=NODE_HYBRID_SEARCH_RRF.model_copy(update={"limit": _ENTITY_CANDIDATES}),
                group_ids=None,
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

    async def _delete_fact(self, fact_id: str, graphiti: Graphiti) -> str | None:
        from graphiti_core.edges import EntityEdge  # noqa: PLC0415
        from graphiti_core.errors import EdgeNotFoundError  # noqa: PLC0415

        driver = graphiti.driver
        try:
            edge = await EntityEdge.get_by_uuid(driver, fact_id)
        except EdgeNotFoundError:
            return None
        await edge.delete(driver)
        return edge.fact

    async def _delete_entity(self, entity_id: str, graphiti: Graphiti) -> str | None:
        from graphiti_core.errors import NodeNotFoundError  # noqa: PLC0415
        from graphiti_core.nodes import EntityNode  # noqa: PLC0415

        driver = graphiti.driver
        try:
            node = await EntityNode.get_by_uuid(driver, entity_id)
        except NodeNotFoundError:
            return None
        # Deleting a node detaches it, which deletes every fact that touches it.
        await node.delete(driver)
        return node.name

    async def _merge_entities(self, duplicate_id: str, into_id: str, graphiti: Graphiti) -> _MergedEntities | None:
        assert duplicate_id != into_id, "merging an entity into itself would delete it"
        from graphiti_core.edges import EntityEdge  # noqa: PLC0415
        from graphiti_core.errors import NodeNotFoundError  # noqa: PLC0415
        from graphiti_core.nodes import EntityNode  # noqa: PLC0415

        driver = graphiti.driver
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

    async def _update_entity_summary(self, entity_id: str, summary: str, graphiti: Graphiti) -> str | None:
        driver = graphiti.driver
        records, _, _ = await driver.execute_query(_SET_SUMMARY_QUERY, uuid=entity_id, summary=summary)
        return records[0]["name"] if records else None

    async def close(self) -> None:
        """Close the scoped stores and stop the graph loop."""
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
            await self._close_unlocked()

    async def _close_unlocked(self) -> None:
        errors: list[Exception] = []
        for name in list(self._graphs):
            try:
                await self._evict(name)
            except Exception as exc:
                errors.append(exc)
        self._embedder = None
        self._signature = None
        self._reset_startup_backoff()
        if errors:
            msg = "Failed to close knowledge graph stores"
            raise ExceptionGroup(msg, errors)
