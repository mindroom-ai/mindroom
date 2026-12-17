"""Run the knowledge graph store and ingestion worker while some agent enables the graph."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from mindroom.background_tasks import SupervisedLoop
from mindroom.knowledge_graph.ingestion import KnowledgeGraphIngestionWorker
from mindroom.knowledge_graph.store import GraphitiStore, record_knowledge_graph_failure, set_knowledge_graph_store

if TYPE_CHECKING:
    from collections.abc import Callable

    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.history.session_runs import RedactedEventIds

__all__ = ["KnowledgeGraphRuntime"]


@dataclass
class KnowledgeGraphRuntime:
    """Own the runtime's one graph store and its ingestion worker."""

    name = "knowledge_graph"
    runtime_paths: RuntimePaths
    config_provider: Callable[[], Config | None]
    redacted_event_ids: RedactedEventIds
    _store: GraphitiStore | None = field(default=None, init=False)
    _loop: SupervisedLoop | None = field(default=None, init=False)

    def bind_store(self, config: Config) -> GraphitiStore | None:
        """Make the lazy store available to live turns without starting ingestion."""
        if not config.knowledge_graph_agents():
            return None
        if self._store is None:
            self._store = GraphitiStore(
                lambda: self.config_provider() or config,
                self.runtime_paths,
                asyncio.get_running_loop(),
            )
            set_knowledge_graph_store(self._store)
        return self._store

    async def sync(self, config: Config) -> None:
        """Start ingestion once an agent enables the graph, and stop it and the store once none does."""
        store = self.bind_store(config)
        if store is None:
            await self.stop()
            return
        if self._loop is not None:
            return
        worker = KnowledgeGraphIngestionWorker(
            runtime_paths=self.runtime_paths,
            config_provider=self.config_provider,
            store=store,
            redacted_event_ids=self.redacted_event_ids,
        )
        self._loop = SupervisedLoop("knowledge_graph_ingestion", worker.run)
        self._loop.start()

    async def stop(self) -> None:
        """Stop the worker, then close the scoped databases."""
        store, loop = self._store, self._loop
        self._store, self._loop = None, None
        if loop is not None:
            # A pass can wait minutes on extraction calls; its marker records progress, so cancelling loses none.
            await loop.stop()
        if store is not None:
            set_knowledge_graph_store(None)
            await store.close()
            record_knowledge_graph_failure(None)
