"""Scoped, lazy graph operations for trusted memory providers."""

from __future__ import annotations

import asyncio
import hashlib
import json
from concurrent.futures import Future
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from threading import Lock
from typing import TYPE_CHECKING
from uuid import uuid4

from mindroom.ai_policy import AIPolicyError, agent_ai_policy_scope, require_embedder_allowed
from mindroom.background_tasks import run_coroutine_until_complete
from mindroom.knowledge_graph.async_support import SCOPED_GRAPH_CALL, GraphCall
from mindroom.knowledge_graph.names import entity_names
from mindroom.knowledge_graph.scope import graph_scope_for_storage
from mindroom.knowledge_graph.store import EpisodeInput, GraphitiStore
from mindroom.knowledge_graph.usage import UsageTarget
from mindroom.memory.contracts import MemoryBackendUnavailableError, MemoryPolicyError
from mindroom.providers.registry import require_model_policy
from mindroom.runtime_resolution import resolve_agent_storage
from mindroom.tool_system.runtime_context import live_runtime_config
from mindroom.workspaces import confined_directory_path

if TYPE_CHECKING:
    from collections.abc import Iterator

    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.knowledge_graph.scope import GraphScope
    from mindroom.memory.contracts import MemoryCallContext
    from mindroom.runtime_resolution import ResolvedAgentStorage

__all__ = ["GraphEmbeddingDeniedError", "ScopedGraph", "memory_state_root"]


class GraphEmbeddingDeniedError(MemoryPolicyError):
    """The scoped graph's embedding destination was denied, not its storage scope."""


def _resolve_storage(ctx: MemoryCallContext, config: Config) -> ResolvedAgentStorage:
    if ctx.agent_name is None:
        raise MemoryPolicyError
    try:
        storage = resolve_agent_storage(ctx.agent_name, config, ctx.runtime_paths, ctx.identity)
        execution = storage.execution
        owner = (execution.agent_name, execution.worker_key if execution.is_private else None)
        key = hashlib.sha256(json.dumps(owner, separators=(",", ":")).encode()).hexdigest()
        scope = Path("graph_memory") / key
        root = confined_directory_path(storage.state_root, scope, field_name="Graph memory state root")
        return replace(storage, scope_path=scope, state_root=root)
    except ValueError:
        raise MemoryPolicyError from None
    except OSError:
        raise MemoryBackendUnavailableError from None


def _check_scope(ctx: MemoryCallContext, storage: ResolvedAgentStorage) -> None:
    live = live_runtime_config()
    if live is not None and live is not ctx.config:
        current = _resolve_storage(ctx, live)
        if (current.scope_path, current.state_root) != (storage.scope_path, storage.state_root):
            raise MemoryPolicyError


def memory_state_root(ctx: MemoryCallContext) -> Path:
    """Resolve the exact caller's graph-memory records directory within primary state."""
    return _memory_storage(ctx).state_root


def _memory_storage(ctx: MemoryCallContext) -> ResolvedAgentStorage:
    storage = _resolve_storage(ctx, ctx.config)
    _check_scope(ctx, storage)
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
        self._closing: Future[None] | None = None

    async def _acquire(self) -> GraphitiStore:
        while True:
            with _LOCK:
                if self._closing is not None:
                    raise MemoryBackendUnavailableError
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

    @contextmanager
    def _operation(self, ctx: MemoryCallContext) -> Iterator[GraphScope]:
        with _LOCK:
            if self._closing is not None:
                raise MemoryBackendUnavailableError
        storage = _memory_storage(ctx)
        if _graph_root(ctx.runtime_paths) != self._root:
            raise MemoryPolicyError
        config = ctx.config
        scope = graph_scope_for_storage(config, storage, ctx.identity)
        call = GraphCall(
            lambda: config,
            ctx.runtime_paths,
            asyncio.get_running_loop(),
            scope_check=partial(_check_scope, ctx, storage),
        )
        token = SCOPED_GRAPH_CALL.set(call)
        try:
            with agent_ai_policy_scope(config, scope.agent_name):
                yield scope
        except AIPolicyError as exc:
            if exc.purpose == "embedding":
                call.check_scope()
                raise GraphEmbeddingDeniedError from None
            raise MemoryPolicyError from None
        except (MemoryPolicyError, MemoryBackendUnavailableError):
            raise
        except Exception:
            raise MemoryBackendUnavailableError from None
        finally:
            SCOPED_GRAPH_CALL.reset(token)

    async def ingest(self, ctx: MemoryCallContext, text: str) -> None:
        """Extract facts from one already-filtered user prompt, with usage charged to its conversation."""
        with self._operation(ctx) as scope:
            config = ctx.config
            model = config.knowledge_graph.model
            if model is None or ctx.session_id is None:
                raise MemoryBackendUnavailableError
            require_model_policy(config, model, purpose="memory")
            _check_embedding(config)
            episode = EpisodeInput(
                kind="conversation",
                name=uuid4().hex,
                body=text[: config.knowledge_graph.ingest.max_episode_chars],
                source_description="conversation: memory",
                reference_time=datetime.now(UTC),
                known_entities=entity_names(config, {}).known_entities(scope.agent_name, ()),
            )
            store = await self._acquire()
            await store.add_episode(
                scope,
                episode,
                UsageTarget(scope.agent_name, ctx.session_id, scope.execution_identity, ctx.requester_id),
            )

    async def search(self, ctx: MemoryCallContext, query: str, *, limit: int) -> list[tuple[str, str]]:
        """Return up to ``limit`` current (opaque reference, text) matches, without creating a graph on a miss."""
        with self._operation(ctx) as scope:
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
        """Release this client's share of the physical store after its operations finish."""
        with _LOCK:
            closing = self._closing
            owns_close = closing is None
            if closing is None:
                closing = self._closing = Future()
        if not owns_close:
            await asyncio.shield(asyncio.wrap_future(closing))
            return
        try:
            await run_coroutine_until_complete(self._release())
        finally:
            closing.set_result(None)

    async def _release(self) -> None:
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
