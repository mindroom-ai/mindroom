"""Graphiti's model, embedder, reranker, and database clients; the model and embedder use MindRoom's own construction.

Every provider, credential rule, and base URL MindRoom supports then works for extraction without a second provider
mapping, and each extraction call is one helper request whose tokens are recorded like other helper work.
"""

from __future__ import annotations

import asyncio
import json
from contextlib import contextmanager, suppress
from contextvars import ContextVar
from functools import partial
from pathlib import Path
from string import punctuation
from time import monotonic
from typing import TYPE_CHECKING, Any, Self, cast, override
from unicodedata import category
from uuid import uuid4

from graphiti_core import Graphiti
from graphiti_core.cross_encoder.client import CrossEncoderClient
from graphiti_core.driver.driver import GraphProvider
from graphiti_core.driver.record_parsers import entity_edge_from_record, entity_node_from_record
from graphiti_core.driver.relate import RelateStore, RelateTransaction
from graphiti_core.driver.relate._session._errors import TransactionOutcomeIndeterminateError
from graphiti_core.driver.relate._session._store import StoreState
from graphiti_core.driver.relate.operations.search_ops import MAX_QUERY_LENGTH, RelateSearchOperations
from graphiti_core.driver.relate_driver import RelateDriver
from graphiti_core.embedder.client import EmbedderClient
from graphiti_core.graph_queries import get_nodes_query, get_relationships_query
from graphiti_core.llm_client.client import LLMClient
from graphiti_core.llm_client.config import DEFAULT_MAX_TOKENS, ModelSize
from graphiti_core.models.edges.edge_db_queries import get_entity_edge_return_query
from graphiti_core.models.nodes.node_db_queries import get_entity_node_return_query
from graphiti_core.search.search_filters import (
    edge_search_filter_query_constructor,
    node_search_filter_query_constructor,
)
from pydantic import BaseModel
from relate.exceptions import ProgrammingError

from mindroom.agent_loop.helper import complete_prompt
from mindroom.embeddings.errors import EmbedderRequestError, embedder_batch_cardinality_mismatch
from mindroom.helper_usage import HelperUsageOwner, record_helper_usage
from mindroom.knowledge_graph.async_support import SCOPED_GRAPH_CALL, UnusableExtractionError, cancel_tasks, run_on_loop
from mindroom.knowledge_graph.usage import current_usage_target
from mindroom.llm.provider import RequestOverrides
from mindroom.logging_config import get_logger
from mindroom.providers import registry as provider_registry
from mindroom.session_storage.agent_storage import create_session_storage
from mindroom.timing import elapsed_ms_between
from mindroom.tool_system.runtime_context import live_config_context

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Iterable, Iterator, Mapping
    from contextlib import AbstractAsyncContextManager
    from datetime import datetime
    from os import PathLike

    from graphiti_core.driver.query_executor import QueryExecutor
    from graphiti_core.driver.relate import QueryResult
    from graphiti_core.edges import EntityEdge, EpisodicEdge
    from graphiti_core.graphiti_types import GraphitiClients
    from graphiti_core.nodes import EntityNode, EpisodicNode, SagaNode
    from graphiti_core.prompts.models import Message
    from graphiti_core.search.search_filters import SearchFilters

    from mindroom.embeddings.base import Embedder
    from mindroom.knowledge_graph.async_support import GraphCall

__all__ = ["MindRoomEmbedder", "MindRoomGraphiti", "MindRoomLLMClient", "MindRoomRelateDriver", "UnusedCrossEncoder"]

logger = get_logger(__name__)

# Requests in flight at once for an embedder that embeds one text per request.
_EMBED_CONCURRENCY = 8

# Graphiti's Relate searches return every entity's and fact's embedding and then discard it.
# Reason: the entity and fact return clauses select `properties(n)` and `properties(e)`, which include
# `name_embedding` and `fact_embedding`, and building the records pops them unused. With 3072-dimension embeddings
# the reply parsing took about 15 ms of event loop time per returned row, so ingestion stalled every agent's replies.
# Upstream issue: https://github.com/getzep/graphiti/issues/2021
# Upstream PR: https://github.com/getzep/graphiti/pull/2022 (https://github.com/getzep/graphiti/pull/1234 only adds
# an opt-in lightweight mode to `get_by_group_ids`).
# Remove when: the pinned Graphiti's Relate searches no longer read embeddings back.
# Coverage: tests/test_knowledge_graph_store.py::test_lookups_do_not_read_embeddings_back
_WITHOUT_EMBEDDINGS = (
    ("properties(n) AS attributes", "n {.*, name_embedding: NULL} AS attributes"),
    ("properties(e) AS attributes", "e {.*, fact_embedding: NULL} AS attributes"),
)


class MindRoomGraphiti(Graphiti):
    """Keep embedding provider calls outside the Relate write transaction."""

    # Reason: Graphiti's bulk writer generates any missing vectors while holding Relate's exclusive lease,
    # which blocks even database-only lookups waiting for the embedder. Keep the upstream write atomic.
    # Upstream: graphiti_core/utils/bulk_utils.py, add_nodes_and_edges_bulk_tx.
    # Remove when: bulk record preparation runs before acquiring the transaction.
    # Coverage: tests/test_knowledge_graph_store.py::test_ingestion_invalidates_a_bm25_hit_without_blocking_exact_lookups
    @override
    async def _process_episode_data(
        self,
        episode: EpisodicNode | list[EpisodicNode],
        nodes: list[EntityNode],
        entity_edges: list[EntityEdge],
        now: datetime,
        group_id: str,
        saga: str | SagaNode | None = None,
        saga_previous_episode_uuid: str | None = None,
        node_episode_index_map: dict[str, list[int]] | None = None,
        clients: GraphitiClients | None = None,
    ) -> tuple[list[EpisodicEdge], EpisodicNode]:
        missing_nodes = [node for node in nodes if node.name_embedding is None]
        missing_edges = [edge for edge in entity_edges if edge.fact_embedding is None]
        texts = [node.name.replace("\n", " ") for node in missing_nodes] + [
            edge.fact.replace("\n", " ") for edge in missing_edges
        ]
        if texts:
            embedder = (clients or self.clients).embedder
            embeddings = await embedder.create_batch(texts)
            for node, embedding in zip(missing_nodes, embeddings[: len(missing_nodes)], strict=True):
                node.name_embedding = embedding
            for edge, embedding in zip(missing_edges, embeddings[len(missing_nodes) :], strict=True):
                edge.fact_embedding = embedding
        return await super()._process_episode_data(
            episode,
            nodes,
            entity_edges,
            now,
            group_id,
            saga,
            saga_previous_episode_uuid,
            node_episode_index_map,
            clients,
        )


class MindRoomLLMClient(LLMClient):
    """Run Graphiti's extraction prompts on the ``knowledge_graph.model`` entry with structured output."""

    def __init__(self, call: GraphCall) -> None:
        # Graphiti uses its own model only as a cache key, and caching is off.
        super().__init__(None)
        self._call = call

    async def _generate_response(
        self,
        messages: list[Message],
        response_model: type[BaseModel] | None = None,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        model_size: ModelSize = ModelSize.medium,
        *,
        model: str | None = None,
    ) -> dict[str, Any]:
        # The configured model entry decides its output limit, and one model serves every prompt.
        del max_tokens, model_size, model
        # Graphiti calls from the knowledge graph loop, but the runtime loop owns the model providers' pooled HTTP
        # connections, so the extraction itself runs there.
        return await run_on_loop(self._call.loop, self._extract(messages, response_model))

    async def _extract(self, messages: list[Message], response_model: type[BaseModel] | None) -> dict[str, Any]:
        call = self._call
        # Scoped calls retain the live source copied from their turn. Historical ingestion owns its config source.
        binding = (
            provider_registry.model_policy_check(call.scope_check)
            if call.scope_check is not None
            else live_config_context(call.config)
        )
        with binding:
            config = call.config()
            model_name = config.knowledge_graph.model
            if model_name is None:
                msg = "knowledge_graph.model is not set"
                raise ValueError(msg)
            target = current_usage_target()
            identity = target.execution_identity if target is not None else None
            provider = await provider_registry.abuild_model_provider(
                config,
                call.paths,
                model_name,
                execution_identity=identity,
                purpose="memory",
            )
            system = "\n\n".join(message.content for message in messages if message.role == "system")
            response = await complete_prompt(
                provider,
                "\n\n".join(message.content for message in messages if message.role != "system"),
                instructions=(system,) if system else (),
                schema=response_model,
                overrides=RequestOverrides(prompt_cache_ttl="5m"),
                run_id=uuid4().hex,
            )
        if target is not None:
            await record_helper_usage(
                response.usage,
                owner=HelperUsageOwner(
                    storage_factory=partial(
                        create_session_storage,
                        target.agent_name,
                        config,
                        call.paths,
                        execution_identity=identity,
                    ),
                    session_id=target.session_id,
                ),
                kind="knowledge_graph",
                requester_id=target.requester_id or (identity.requester_id if identity is not None else None),
            )
        content = response.content
        if isinstance(content, BaseModel):
            return content.model_dump()
        # Output Graphiti cannot use counts toward dropping the episode; other errors wait like an outage.
        try:
            parsed = json.loads(content)
            if response_model is not None:
                return response_model.model_validate(parsed).model_dump()
        except ValueError as exc:
            msg = f"The knowledge graph extraction output is unusable: {exc}"
            raise UnusableExtractionError(msg) from exc
        if not isinstance(parsed, dict):
            msg = "The knowledge graph extraction output is not a JSON object"
            raise UnusableExtractionError(msg)
        return parsed


class MindRoomEmbedder(EmbedderClient):
    """Embed with the ``memory.embedder`` that MindRoom's other semantic search uses."""

    def __init__(
        self,
        embedder: Embedder | Callable[[], Awaitable[Embedder]],
        *,
        check_policy: Callable[[], None] | None = None,
        scoped: bool = False,
    ) -> None:
        self._embedder = embedder
        self._check_policy = check_policy
        self._requests: set[asyncio.Task[Any]] | None = set() if scoped else None
        self._closed = False
        self._lock = asyncio.Lock()
        # Cleared once the server answers a batch with the wrong number of vectors.
        self._batches = True

    @contextmanager
    def _request(self) -> Iterator[None]:
        # Graphiti's own gathers can return on one failure while another embedding batch is still running.
        if self._requests is None:
            yield
            return
        if self._closed:
            raise asyncio.CancelledError
        task = asyncio.current_task()
        assert task is not None
        self._requests.add(task)
        try:
            yield
        finally:
            self._requests.remove(task)

    async def aclose(self) -> None:
        """Drain scoped requests and close an initialized adapter, without loading one."""
        assert self._requests is not None
        self._closed = True
        await cancel_tasks(tuple(self._requests))
        if (close := getattr(self._embedder, "aclose", None)) is not None:
            try:
                await close()
            except Exception as exc:
                # A transport cleanup failure must not replace a policy refusal or other operation result.
                logger.warning("Scoped graph embedder close failed", error_type=type(exc).__name__)

    async def _configured_embedder(self) -> Embedder:
        async with self._lock:
            if self._check_policy is not None:
                self._check_policy()
            embedder = self._embedder
            if callable(embedder):
                load = cast("Callable[[], Awaitable[Embedder]]", embedder)
                self._embedder = embedder = await load()
                if self._check_policy is not None:
                    self._check_policy()
            return embedder

    # Graphiti embeds node names, facts and search queries through the same two calls, so it cannot say which a text
    # is. Every graph text is embedded as a query, which keeps names, facts and searches comparable with each other.
    async def create(self, input_data: str | list[str] | Iterable[int] | Iterable[Iterable[int]]) -> list[float]:
        """Embed one text, which Graphiti passes as a one-element list."""
        if isinstance(input_data, list) and input_data and isinstance(input_data[0], str):
            with self._request():
                embedder = await self._configured_embedder()
                return (await embedder.aembed([input_data[0]], purpose="query"))[0]
        msg = "The knowledge graph embeds text only"
        raise TypeError(msg)

    async def create_batch(self, input_data_list: list[str]) -> list[list[float]]:
        """Embed several texts, in batch requests where the embedder sends them.

        Graphiti passes every node name or fact of an episode at once, and one request per text then opened so many
        connections at the same moment that they timed out connecting.
        """
        with self._request():
            return await self._create_batch(input_data_list)

    async def _create_batch(self, input_data_list: list[str]) -> list[list[float]]:
        embedder = await self._configured_embedder()
        if self._batches and embedder.sends_batches:
            try:
                embeddings = await embedder.aembed(input_data_list, purpose="query")
            except EmbedderRequestError as exc:
                # Some OpenAI-compatible servers accept an array but answer with one vector.
                if not embedder_batch_cardinality_mismatch(exc):
                    raise
                self._batches = False
            else:
                return embeddings
        slots = asyncio.Semaphore(_EMBED_CONCURRENCY)

        async def embed_one(text: str) -> list[float]:
            with self._request():
                async with slots:
                    if self._check_policy is not None:
                        self._check_policy()
                    return (await embedder.aembed([text], purpose="query"))[0]

        return list(await asyncio.gather(*(embed_one(text) for text in input_data_list)))


class UnusedCrossEncoder(CrossEncoderClient):
    """Stand in for Graphiti's default OpenAI reranker, which needs an OpenAI key; MindRoom's searches never rerank."""

    async def rank(self, query: str, passages: list[str]) -> list[tuple[str, float]]:
        """Fail loudly, because a call means a search recipe started reranking."""
        del query, passages
        msg = "The knowledge graph searches without a cross-encoder"
        raise RuntimeError(msg)


class _GuardedRelateTransaction(RelateTransaction):
    # Reason: Graphiti 0.32.1 leaves the lease held on an indeterminate commit and can leave the
    # native transaction open when a queued commit is cancelled. Release the lease in the owning task
    # and quarantine the handle so closing it discards uncommitted work. Never retry the write here.
    # Upstream: graphiti_core/driver/relate/_session/_transaction.py, RelateTransaction.commit.
    # Remove when: Graphiti releases the lease and discards uncommitted work or marks the store failed on both paths.
    # Coverage: tests/test_knowledge_graph_store.py::test_indeterminate_commit_disposes_the_handle
    #           tests/test_knowledge_graph_store.py::test_cancelled_queued_commit_disposes_the_handle
    async def commit(self) -> str | None:
        if (call := SCOPED_GRAPH_CALL.get(None)) is not None:
            try:
                call.check_scope()
            except Exception:
                await self.rollback()
                raise
        try:
            return await super().commit()
        except (TransactionOutcomeIndeterminateError, asyncio.CancelledError):
            self._store._state = StoreState.FAILED
            await self._release()
            raise


# RelateStore.open constructs the store with cls() before submitting _open_native to its worker.
_RELATE_OPEN_THRESHOLD: ContextVar[float | None] = ContextVar("relate_open_threshold", default=None)


class _GuardedRelateStore(RelateStore):
    def __init__(self) -> None:
        super().__init__()
        self._slow_operation_threshold_seconds = _RELATE_OPEN_THRESHOLD.get()

    def transaction(self) -> AbstractAsyncContextManager[RelateTransaction]:
        """Use the guarded transaction for writes, including Graphiti's bulk episode save."""
        if self.read_only:
            return super().transaction()
        return _GuardedRelateTransaction(self)

    def _execute_native(self, cypher: str, parameters: Mapping[str, Any] | None, commit: bool) -> QueryResult:
        # Ordinary statements already queued at the gate must check again after acquiring the lease.
        self._check_open()
        return super()._execute_native(cypher, parameters, commit)

    def _time_native[**P, T](self, operation: str, call: Callable[P, T], /, *args: P.args, **kwargs: P.kwargs) -> T:
        threshold = self._slow_operation_threshold_seconds
        if threshold is None:
            return call(*args, **kwargs)
        start = monotonic()
        error_type: str | None = None
        try:
            return call(*args, **kwargs)
        except BaseException as exc:
            error_type = type(exc).__name__
            raise
        finally:
            end = monotonic()
            if end - start >= threshold:
                with suppress(Exception):  # Telemetry must not change the native outcome.
                    logger.warning(
                        "Slow RelateDB operation",
                        operation=operation,
                        store=Path(self._database).name,
                        elapsed_ms=elapsed_ms_between(start, end),
                        outcome="ok" if error_type is None else "error",
                        **({"error_type": error_type} if error_type is not None else {}),
                    )

    @override
    def _open_native(self) -> None:
        self._time_native("open", super()._open_native)

    @override
    def _execute_statement_native(self, cypher: str, parameters: Mapping[str, Any] | None) -> QueryResult:
        return self._time_native("execute", super()._execute_statement_native, cypher, parameters)

    @override
    def _commit_native(self) -> str | None:
        return self._time_native("commit", super()._commit_native)

    @override
    def _rollback_native(self) -> None:
        self._time_native("rollback", super()._rollback_native)

    @override
    def _close_native(self) -> None:
        self._time_native("close", super()._close_native)


class _ScopedRelateSearchOperations(RelateSearchOperations):
    """Run BM25 in a physically scoped store without re-matching fact edges."""

    # Graphiti 0.32.1 emits Lucene syntax that RelateDB 1.5.0 rejects or interprets as phrases.
    # See the pin's TODO in pyproject.toml for when to remove this adaptation.
    @staticmethod
    async def _bm25_records(executor: QueryExecutor, cypher: str, query: str, **params: object) -> list[dict[str, Any]]:
        if len(query.split()) >= MAX_QUERY_LENGTH or not any(char.isalnum() for char in query):
            return []
        terms = "".join(
            " " if char != "_" and (char in punctuation or category(char).startswith("P")) else char for char in query
        ).split()
        fulltext = " ".join(term.lower() if term in {"AND", "OR", "NOT"} else term for term in terms)
        try:
            records, _, _ = await executor.execute_query(cypher, query=fulltext, **params)
        except ProgrammingError as exc:
            # In particular, unspaced CJK text can fit the word cap and still overflow the native clause limit.
            message = str(exc)
            if message.startswith("syntax error: Invalid fulltext query") and message.endswith(
                ": more than 1024 clauses",
            ):
                return []  # Let hybrid search keep the vector hits.
            raise
        return records

    @override
    async def node_fulltext_search(
        self,
        executor: QueryExecutor,
        query: str,
        search_filter: SearchFilters,
        group_ids: list[str] | None = None,
        limit: int = 10,
    ) -> list[EntityNode]:
        # The parent calls its module-level query normalizer directly. Scope is already enforced by the store.
        del group_ids
        filter_queries, filter_params = node_search_filter_query_constructor(search_filter, GraphProvider.RELATE)
        where = " WHERE " + " AND ".join(filter_queries) if filter_queries else ""
        cypher = (
            get_nodes_query("node_name_and_summary", "$query", limit=limit, provider=GraphProvider.RELATE)
            + f"YIELD node AS n, score{where} WITH n, score ORDER BY score DESC LIMIT $limit RETURN "
            + get_entity_node_return_query(GraphProvider.RELATE)
        )
        records = await self._bm25_records(executor, cypher, query, limit=limit, **filter_params)
        return [entity_node_from_record(record) for record in records]

    # Reason: the UUID re-match scans the graph for each BM25 hit before LIMIT. Use the hit's endpoints directly.
    # Upstream: graphiti_core/driver/relate/operations/search_ops.py, RelateSearchOperations.edge_fulltext_search.
    # Remove when: Graphiti reads the yielded edge and its endpoints without a re-match.
    # Coverage: tests/test_knowledge_graph_store.py::test_edge_fulltext_search_uses_index_hits_directly
    @override
    async def edge_fulltext_search(
        self,
        executor: QueryExecutor,
        query: str,
        search_filter: SearchFilters,
        group_ids: list[str] | None = None,
        limit: int = 10,
    ) -> list[EntityEdge]:
        del group_ids
        filter_queries, filter_params = edge_search_filter_query_constructor(search_filter, GraphProvider.RELATE)
        filter_queries.insert(0, "type(e) = 'RELATES_TO' AND 'Entity' IN labels(n) AND 'Entity' IN labels(m)")
        where = " AND ".join(filter_queries)
        cypher = (
            get_relationships_query("edge_name_and_fact", limit=limit, provider=GraphProvider.RELATE)
            + f"""
            YIELD relationship AS e, score
            WITH e, score, startNode(e) AS n, endNode(e) AS m
            WHERE {where}
            RETURN
            """
            + get_entity_edge_return_query(GraphProvider.RELATE)
            + " ORDER BY score DESC LIMIT $limit"
        )
        records = await self._bm25_records(executor, cypher, query, limit=limit, **filter_params)
        return [entity_edge_from_record(record) for record in records]


class MindRoomRelateDriver(RelateDriver):
    """Graphiti's Relate driver adapted to one physical store per scope."""

    @classmethod
    async def open(
        cls,
        database: str | PathLike[str] = ":memory:",
        *,
        namespace: str = "neo4j",
        slow_operation_threshold_seconds: float | None = None,
    ) -> Self:
        """Open a persistent store (or an in-memory one) guarded against indeterminate commits."""
        token = _RELATE_OPEN_THRESHOLD.set(slow_operation_threshold_seconds)
        try:
            store = await _GuardedRelateStore.open(database, namespace=namespace)
        finally:
            _RELATE_OPEN_THRESHOLD.reset(token)
        driver = cls(store=store)
        driver._search_ops = _ScopedRelateSearchOperations()
        return driver

    @property
    def failed(self) -> bool:
        """Whether the pool must dispose of this handle rather than reuse it."""
        return self._store is not None and self._store.state is StoreState.FAILED

    async def execute_query(
        self,
        cypher_query_: str | list[Any],
        **kwargs: object,
    ) -> tuple[list[dict[str, Any]], list[str], None]:
        """Run Graphiti's query without reading entity and fact embeddings back."""
        if isinstance(cypher_query_, str):
            for selected, projected in _WITHOUT_EMBEDDINGS:
                cypher_query_ = cypher_query_.replace(selected, projected)
        return await super().execute_query(cypher_query_, **kwargs)
