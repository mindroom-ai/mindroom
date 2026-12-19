"""Graphiti is the learned memory corpus; the exact-note ledger owns only user writes and overrides."""

from __future__ import annotations

import asyncio
import sqlite3
from contextlib import contextmanager
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING
from uuid import UUID

from mindroom.ai_policy import AIPolicyError
from mindroom.background_tasks import run_blocking_until_complete
from mindroom.embeddings.errors import classified_embedder_error
from mindroom.knowledge_graph.scope import authorized_graph_memory_scope
from mindroom.knowledge_graph.store import CurrentFacts, knowledge_graph_store
from mindroom.runtime_resolution import resolve_agent_storage
from mindroom.tool_system.runtime_context import live_runtime_config

from ._graph_ledger import GraphLedger
from .contracts import MemoryAddResult, MemoryBackendUnavailableError, MemoryCapabilities, MemoryPolicyError
from .shared import MemoryEntrypointContext, MemorySearchOutcome

if TYPE_CHECKING:
    from collections.abc import Iterator
    from typing import Any

    from mindroom.knowledge_graph.scope import GraphScope
    from mindroom.knowledge_graph.store import GraphFact

    from .contracts import MemoryCallContext
    from .shared import MemoryResult

__all__ = ["GraphMemoryBackend"]

_GRAPH_TIMEOUT_SECONDS = 5


@contextmanager
def _storage_errors() -> Iterator[None]:
    try:
        yield
    except (OSError, sqlite3.Error):
        raise MemoryBackendUnavailableError from None


def _edge_id(memory_id: str) -> str | None:
    if not memory_id.startswith("gf:"):
        return None
    edge = memory_id[3:]
    try:
        return edge if str(UUID(edge)) == edge else None
    except ValueError:
        return None


def _fact_result(fact: GraphFact) -> MemoryResult:
    return {
        "id": f"gf:{fact.uuid}",
        "memory": fact.fact,
        "metadata": {"source": "graph", "observations": [source.description for source in fact.sources]},
    }


@dataclass(frozen=True)
class _MemoryScope:
    scope: GraphScope
    ledger: GraphLedger

    async def suppressed(self) -> tuple[str, ...]:
        return await asyncio.to_thread(self.ledger.suppressed, self.scope.graph_name)


class GraphMemoryBackend:
    """Read current facts and handle exact saves and user edits through the standard memory tools."""

    context_label = "graph"
    capabilities = MemoryCapabilities()

    @staticmethod
    def _authorize(ctx: MemoryCallContext) -> GraphScope:
        agent = ctx.agent_name
        if agent is None:
            raise MemoryPolicyError
        scope = authorized_graph_memory_scope(agent, ctx.config, ctx.runtime_paths, ctx.identity, live_runtime_config())
        if scope is None:
            raise MemoryPolicyError
        return scope

    def _location(self, ctx: MemoryCallContext) -> _MemoryScope:
        scope = self._authorize(ctx)
        resolved = resolve_agent_storage(scope.agent_name, ctx.config, ctx.runtime_paths, ctx.identity)
        return _MemoryScope(scope, GraphLedger(resolved.state_root / "graph_memory.sqlite3"))

    async def add(
        self,
        ctx: MemoryCallContext,
        content: str,
        *,
        metadata: dict[str, Any] | None = None,  # noqa: ARG002 - exact saves carry only their text
    ) -> MemoryAddResult:
        """Save text verbatim, without calling extracting or embedding models."""
        ledger = self._location(ctx).ledger
        with _storage_errors():
            created = await run_blocking_until_complete(partial(ledger.add, content))
        return MemoryAddResult("created" if created else "duplicate")

    async def search(
        self,
        ctx: MemoryCallContext,
        query: str,
        *,
        limit: int,
        editable: bool = False,  # noqa: ARG002 - all hits have editable IDs
        recall: bool = False,  # noqa: ARG002 - use the same ranking for recall
    ) -> MemorySearchOutcome:
        """Combine precise lexical notes with current Graphiti evidence, exposing only this scope."""
        if limit <= 0:
            return MemorySearchOutcome([])
        location = self._location(ctx)
        with _storage_errors():
            notes = await asyncio.to_thread(location.ledger.read, limit, query=query)
        self._authorize(ctx)
        store = knowledge_graph_store()
        if store is None:
            return MemorySearchOutcome(
                notes,
                degraded_reason="graph search is unavailable",
            )
        with _storage_errors():
            suppressed = await location.suppressed()
        self._authorize(ctx)
        reason = None
        facts: list[MemoryResult] = []
        try:
            async with asyncio.timeout(_GRAPH_TIMEOUT_SECONDS):
                matches = await store.search_facts(
                    location.scope,
                    query,
                    limit + len(suppressed),
                    current_only=True,
                )
                # A correction or forget may have landed while graph search waited on its embedder.
                excluded = set(await location.suppressed())
                facts = [_fact_result(fact) for fact in matches if fact.uuid not in excluded][:limit]
        except AIPolicyError:
            reason = "graph search is blocked by AI policy"
        except Exception as exc:
            reason = classified_embedder_error(exc) or "graph search is unavailable"
        self._authorize(ctx)
        # Keep explicit notes first, but make room for one learned fact when both lists can fit.
        if facts and limit > 1:
            notes = notes[: limit - 1]
        return MemorySearchOutcome((notes + facts)[:limit], degraded_reason=reason)

    async def list_all(self, ctx: MemoryCallContext, *, limit: int) -> list[MemoryResult]:
        """List notes and current facts as separate records, up to the caller's limit."""
        if limit <= 0:
            return []
        location = self._location(ctx)
        with _storage_errors():
            notes = await asyncio.to_thread(location.ledger.read, limit)
            remaining = limit - len(notes)
            excluded = await location.suppressed() if remaining else ()
        self._authorize(ctx)
        if remaining:
            facts = await self._current(location.scope, remaining, CurrentFacts(exclude_uuids=excluded))
            self._authorize(ctx)
            notes.extend(map(_fact_result, facts))
        return notes

    async def get(self, ctx: MemoryCallContext, memory_id: str) -> MemoryResult | None:
        """Load an exact note or a current fact by its opaque ID."""
        location = self._location(ctx)
        with _storage_errors():
            note = await asyncio.to_thread(location.ledger.get, memory_id)
        fact = None if note is not None else await self._find_fact(location, memory_id)
        self._authorize(ctx)
        return _fact_result(fact) if fact is not None else note

    async def update(self, ctx: MemoryCallContext, memory_id: str, content: str) -> None:
        """Replace a note or fact without changing its ID."""
        await self._edit(ctx, memory_id, content)

    async def delete(self, ctx: MemoryCallContext, memory_id: str) -> None:
        """Forget exactly the named note or fact."""
        await self._edit(ctx, memory_id, None)

    async def _edit(self, ctx: MemoryCallContext, memory_id: str, content: str | None) -> None:
        location = self._location(ctx)
        with _storage_errors():
            note = await asyncio.to_thread(location.ledger.get, memory_id)
            fact = None if note is not None else await self._find_fact(location, memory_id)
            self._authorize(ctx)
            await run_blocking_until_complete(
                partial(
                    location.ledger.edit,
                    memory_id,
                    content,
                    graph=location.scope.graph_name,
                    existing_edge=fact.uuid if fact is not None else None,
                ),
            )

    async def _find_fact(self, location: _MemoryScope, memory_id: str) -> GraphFact | None:
        edge = _edge_id(memory_id)
        if edge is None:
            return None
        with _storage_errors():
            excluded = await location.suppressed()
        if edge in excluded:
            return None
        facts = await self._current(location.scope, 1, CurrentFacts(fact_id=edge))
        return facts[0] if facts else None

    @staticmethod
    async def _current(scope: GraphScope, limit: int, selection: CurrentFacts) -> list[GraphFact]:
        store = knowledge_graph_store()
        if store is None:
            raise MemoryBackendUnavailableError
        try:
            async with asyncio.timeout(_GRAPH_TIMEOUT_SECONDS):
                return await store.current_facts(scope, limit, selection)
        except Exception:
            raise MemoryBackendUnavailableError from None

    async def store_conversation(self, ctx: MemoryCallContext, messages: list[dict[str, str]]) -> None:
        """Only the supervised human-source worker extracts graph facts."""

    async def load_entrypoint_context(self, ctx: MemoryCallContext) -> MemoryEntrypointContext:  # noqa: ARG002
        """Graph memory has no standing prompt preamble."""
        return MemoryEntrypointContext()

    async def aclose(self) -> None:
        """The runtime owns the graph store; the exact ledger has no retained connection."""
