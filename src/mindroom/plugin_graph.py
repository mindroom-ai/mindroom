"""Scoped, lazy graph operations for trusted memory providers."""

from __future__ import annotations

import asyncio
from concurrent.futures import Future
from contextlib import asynccontextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import UTC, datetime
from threading import Lock
from typing import TYPE_CHECKING
from uuid import uuid4

from mindroom.ai_policy import AIPolicyError, agent_ai_policy_scope
from mindroom.background_tasks import run_coroutine_until_complete
from mindroom.knowledge_graph.names import entity_names
from mindroom.knowledge_graph.scope import GraphScope, graph_embedder_signature, graph_name_for_state_root
from mindroom.knowledge_graph.store import EpisodeInput, GraphitiStore, require_graph_embedder_allowed
from mindroom.knowledge_graph.usage import UsageTarget
from mindroom.memory.contracts import MemoryBackendUnavailableError, MemoryPolicyError
from mindroom.providers.registry import require_model_policy
from mindroom.runtime_resolution import resolve_agent_storage
from mindroom.tool_system.runtime_context import live_runtime_config, live_runtime_config_provider

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Callable
    from pathlib import Path

    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.memory.contracts import MemoryCallContext

__all__ = ["ScopedGraph", "memory_state_root"]


@dataclass(frozen=True)
class _Call:
    ctx: MemoryCallContext
    loop: asyncio.AbstractEventLoop
    live: Callable[[], Config | None] | None


_CALL: ContextVar[_Call] = ContextVar("scoped_graph_call")


def _live_config() -> Config:
    call = _CALL.get()
    live = (call.live() if call.live else None) or call.ctx.config
    if live is not call.ctx.config:
        _state_root(call.ctx, live)
    return live


def _state_root(ctx: MemoryCallContext, live: Config) -> Path:
    agent = ctx.agent_name
    if agent is None:
        raise MemoryPolicyError
    try:
        pinned = resolve_agent_storage(agent, ctx.config, ctx.runtime_paths, ctx.identity)
        if live is not ctx.config:
            current = resolve_agent_storage(agent, live, ctx.runtime_paths, ctx.identity)
            if (current.scope_path, current.state_root) != (pinned.scope_path, pinned.state_root):
                raise MemoryPolicyError
    except ValueError:
        raise MemoryPolicyError from None
    return pinned.state_root


def memory_state_root(ctx: MemoryCallContext) -> Path:
    """Resolve primary state for the individual caller, failing closed on missing private authority or a team."""
    return _state_root(ctx, live_runtime_config() or ctx.config)


def _scope(ctx: MemoryCallContext) -> GraphScope:
    state = memory_state_root(ctx)
    assert ctx.agent_name is not None
    return GraphScope(
        ctx.agent_name,
        ctx.identity,
        graph_name_for_state_root(state, ctx.config, ctx.runtime_paths),
        graph_embedder_signature(ctx.config),
    )


@dataclass
class _SharedStore:
    store: GraphitiStore
    references: int = 1
    closed: Future[None] = field(default_factory=Future)


# Only this module survives plugin reloading. A physical database must have one native owner, even when
# independent loops have different configuration snapshots. A closing owner is still registered until it drains.
_STORES: dict[Path, _SharedStore] = {}
_LOCK = Lock()


class ScopedGraph:
    """Extract and search one isolated memory graph per resolved agent scope."""

    def __init__(self, runtime_paths: RuntimePaths) -> None:
        self._root = runtime_paths.storage_root / "graph_memory" / "relate"
        self._owner: _SharedStore | None = None
        self._closed = False

    async def _acquire(self) -> GraphitiStore:
        while True:
            with _LOCK:
                if self._closed:
                    raise MemoryBackendUnavailableError
                if self._owner is not None:
                    return self._owner.store
                owner = _STORES.get(self._root)
                if owner is None:
                    store = GraphitiStore(
                        lambda: _CALL.get().ctx.config,
                        lambda: _CALL.get().ctx.runtime_paths,
                        lambda: _CALL.get().loop,
                        graph_root=self._root,
                        live_config_provider=_live_config,
                    )
                    self._owner = _STORES[self._root] = _SharedStore(store)
                    return store
                if owner.references:
                    owner.references += 1
                    self._owner = owner
                    return owner.store
            await asyncio.shield(asyncio.wrap_future(owner.closed))

    @asynccontextmanager
    async def _operation(self, ctx: MemoryCallContext, scope: GraphScope) -> AsyncIterator[None]:
        if ctx.runtime_paths.storage_root / "graph_memory" / "relate" != self._root:
            raise MemoryPolicyError
        token = _CALL.set(_Call(ctx, asyncio.get_running_loop(), live_runtime_config_provider()))
        try:
            with agent_ai_policy_scope(ctx.config, scope.agent_name):
                require_graph_embedder_allowed(ctx.config, _live_config())
                yield
        except AIPolicyError:
            raise MemoryPolicyError from None
        except (MemoryPolicyError, MemoryBackendUnavailableError):
            raise
        except Exception:
            raise MemoryBackendUnavailableError from None
        finally:
            _CALL.reset(token)

    async def ingest(self, ctx: MemoryCallContext, text: str) -> None:
        """Extract facts from one already-filtered user prompt, with usage charged to its conversation."""
        scope = _scope(ctx)
        config = ctx.config
        model = config.knowledge_graph.model
        if model is None or ctx.session_id is None:
            raise MemoryBackendUnavailableError
        async with self._operation(ctx, scope):
            require_model_policy(config, model, purpose="memory")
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
                UsageTarget(scope.agent_name, ctx.session_id, ctx.identity, ctx.requester_id),
                serialize_scope_writes=True,
            )

    async def search(self, ctx: MemoryCallContext, query: str, *, limit: int) -> list[tuple[str, str]]:
        """Return up to ``limit`` current (opaque reference, text) matches, without creating a graph on a miss."""
        scope = _scope(ctx)
        if not query.strip() or limit <= 0 or not (self._root / scope.graph_name).exists():
            return []
        async with self._operation(ctx, scope):
            return await (await self._acquire()).search_current_facts(scope, query, limit)

    async def aclose(self) -> None:
        """Release this client's share after its calls have drained."""
        with _LOCK:
            self._closed = True
            owner, self._owner = self._owner, None
            if owner is None:
                return
            owner.references -= 1
            if owner.references:
                return
        try:
            await run_coroutine_until_complete(owner.store.close())
        finally:
            with _LOCK:
                del _STORES[self._root]
            owner.closed.set_result(None)
