"""Scoped, lazy graph operations for trusted memory providers."""

from __future__ import annotations

import asyncio
from concurrent.futures import Future
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from functools import partial
from threading import Lock
from typing import TYPE_CHECKING
from uuid import uuid4

from mindroom.ai_policy import AIPolicyError, agent_ai_policy_scope, require_embedder_allowed
from mindroom.background_tasks import run_coroutine_until_complete
from mindroom.embeddings.health_state import capture_embedder_health_recorder
from mindroom.knowledge_graph.async_support import SCOPED_GRAPH_CALL, GraphCall
from mindroom.knowledge_graph.names import entity_names
from mindroom.knowledge_graph.scope import graph_scope_for_storage
from mindroom.knowledge_graph.store import EpisodeInput, GraphitiStore
from mindroom.knowledge_graph.usage import UsageTarget
from mindroom.memory.contracts import MemoryBackendUnavailableError, MemoryPolicyError
from mindroom.providers.registry import require_model_policy
from mindroom.runtime_resolution import resolve_agent_storage
from mindroom.tool_system.runtime_context import live_runtime_config

if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from pathlib import Path

    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.knowledge_graph.scope import GraphScope
    from mindroom.memory.contracts import MemoryCallContext
    from mindroom.runtime_resolution import ResolvedAgentStorage

__all__ = ["ScopedGraph", "memory_state_root"]


def _resolve_storage(ctx: MemoryCallContext, config: Config) -> ResolvedAgentStorage:
    if ctx.agent_name is None:
        raise MemoryPolicyError
    try:
        return resolve_agent_storage(ctx.agent_name, config, ctx.runtime_paths, ctx.identity)
    except ValueError:
        raise MemoryPolicyError from None
    except OSError:
        raise MemoryBackendUnavailableError from None


def _check_scope(ctx: MemoryCallContext, root: Path) -> None:
    live = live_runtime_config()
    if live is not None and live is not ctx.config and _resolve_storage(ctx, live).state_root != root:
        raise MemoryPolicyError


def memory_state_root(ctx: MemoryCallContext) -> Path:
    """Resolve primary state for the individual caller, failing closed on missing private authority or a team."""
    return _memory_storage(ctx).state_root


def _memory_storage(ctx: MemoryCallContext) -> ResolvedAgentStorage:
    storage = _resolve_storage(ctx, ctx.config)
    _check_scope(ctx, storage.state_root)
    return storage


@dataclass
class _SharedStore:
    store: GraphitiStore
    references: int = 1
    closed: Future[None] = field(default_factory=Future)


# A physical store has one native owner even across independently loaded providers and runtime loops.
_STORES: dict[Path, _SharedStore] = {}
_LOCK = Lock()


def _graph_root(paths: RuntimePaths) -> Path:
    try:
        return (paths.storage_root / "graph_memory" / "relate").resolve()
    except OSError:
        raise MemoryBackendUnavailableError from None


class ScopedGraph:
    """Extract and search one isolated memory graph per resolved agent scope."""

    def __init__(self, runtime_paths: RuntimePaths) -> None:
        self._root = _graph_root(runtime_paths)
        self._owner: _SharedStore | None = None
        self._calls: set[Future[None]] = set()
        self._closing: Future[None] | None = None

    async def _acquire(self) -> GraphitiStore:
        while True:
            with _LOCK:
                if self._owner is not None:
                    return self._owner.store
                owner = _STORES.get(self._root)
                if owner is None:
                    store = GraphitiStore(self._root)
                    self._owner = _STORES[self._root] = _SharedStore(store)
                    return store
                if owner.references:
                    owner.references += 1
                    self._owner = owner
                    return owner.store
            await asyncio.shield(asyncio.wrap_future(owner.closed))

    @asynccontextmanager
    async def _operation(self, ctx: MemoryCallContext) -> AsyncIterator[GraphScope]:
        storage = _memory_storage(ctx)
        if _graph_root(ctx.runtime_paths) != self._root:
            raise MemoryPolicyError
        config = ctx.config
        scope = graph_scope_for_storage(config, storage, ctx.identity)
        # Pin the health writer before waiting for a closing owner, a handle, or dependency startup.
        call = GraphCall(
            lambda: config,
            ctx.runtime_paths,
            asyncio.get_running_loop(),
            scope_check=partial(_check_scope, ctx, storage.state_root),
            health_recorder=capture_embedder_health_recorder(config),
        )
        done: Future[None] = Future()
        with _LOCK:
            if self._closing is not None:
                raise MemoryBackendUnavailableError
            self._calls.add(done)
        token = SCOPED_GRAPH_CALL.set(call)
        try:
            with agent_ai_policy_scope(config, scope.agent_name):
                yield scope
        except AIPolicyError:
            raise MemoryPolicyError from None
        except (MemoryPolicyError, MemoryBackendUnavailableError):
            raise
        except Exception:
            raise MemoryBackendUnavailableError from None
        finally:
            SCOPED_GRAPH_CALL.reset(token)
            with _LOCK:
                self._calls.remove(done)
                done.set_result(None)

    async def ingest(self, ctx: MemoryCallContext, text: str) -> None:
        """Extract facts from one already-filtered user prompt, with usage charged to its conversation."""
        async with self._operation(ctx) as scope:
            config = ctx.config
            model = config.knowledge_graph.model
            if model is None or ctx.session_id is None:
                raise MemoryBackendUnavailableError
            require_model_policy(config, model, purpose="memory")
            _check_embedding(config)
            names = entity_names(config, {})
            speaker = names.speaker(ctx.requester_id, {}, scope.agent_name) if ctx.requester_id else None
            episode = EpisodeInput(
                kind="conversation",
                name=uuid4().hex,
                body=f"{speaker.name if speaker else 'User'}: {text}"[
                    : config.knowledge_graph.ingest.max_episode_chars
                ],
                source_description="conversation: memory",
                reference_time=datetime.now(UTC),
                known_entities=names.known_entities(scope.agent_name, (speaker,) if speaker else ()),
            )
            store = await self._acquire()
            await store.add_episode(
                scope,
                episode,
                UsageTarget(scope.agent_name, ctx.session_id, scope.execution_identity, ctx.requester_id),
            )

    async def search(self, ctx: MemoryCallContext, query: str, *, limit: int) -> list[tuple[str, str]]:
        """Return up to ``limit`` current (opaque reference, text) matches, without creating a graph on a miss."""
        async with self._operation(ctx) as scope:
            if not query.strip() or limit <= 0:
                return []
            try:
                (self._root / scope.graph_name).stat()
            except FileNotFoundError:
                return []
            _check_embedding(ctx.config)
            store = await self._acquire()
            facts = await store.search_current_facts(scope, query, limit)
            SCOPED_GRAPH_CALL.get().check_scope()
            return facts

    async def aclose(self) -> None:
        """Drain this client's calls and release its share of the physical store."""
        with _LOCK:
            closing = self._closing
            if closing is None:
                closing = self._closing = Future()
                calls = tuple(self._calls)
            else:
                calls = None
        if calls is None:
            await asyncio.shield(asyncio.wrap_future(closing))
            return
        try:
            await run_coroutine_until_complete(self._release(calls))
        finally:
            closing.set_result(None)

    async def _release(self, calls: tuple[Future[None], ...]) -> None:
        await asyncio.gather(*(asyncio.wrap_future(call) for call in calls))
        with _LOCK:
            owner = self._owner
            if owner is None:
                return
            owner.references -= 1
            if owner.references:
                return
        try:
            await owner.store.close()
        finally:
            with _LOCK:
                del _STORES[self._root]
                owner.closed.set_result(None)


def _check_embedding(config: Config) -> None:
    require_embedder_allowed(config)
    live = live_runtime_config()
    if live is not None and live is not config:
        require_embedder_allowed(config, live=live)
