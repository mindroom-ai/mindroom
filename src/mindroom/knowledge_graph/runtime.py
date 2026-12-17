"""Own the lazy graph store; ingest while some agent enables the graph."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from mindroom.background_tasks import SupervisedLoop
from mindroom.knowledge_graph.ingestion import KnowledgeGraphIngestionWorker
from mindroom.knowledge_graph.store import GraphitiStore, bind_knowledge_graph_store, record_knowledge_graph_failure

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
    request_config_provider: Callable[[], Config | None]
    redacted_event_ids: RedactedEventIds
    _store: GraphitiStore | None = field(default=None, init=False)
    _loop: SupervisedLoop | None = field(default=None, init=False)

    def bind_store(self, config: Config) -> GraphitiStore:
        """Bind before serving: live requests can see an enable before ingestion reconciles."""
        if self._store is None:
            self._store = GraphitiStore(
                lambda: self.config_provider() or config,
                self.runtime_paths,
                asyncio.get_running_loop(),
            )

            def enabled_store() -> GraphitiStore | None:
                live = self.request_config_provider() or self.config_provider() or config
                return self._store if live.knowledge_graph_agents() else None

            bind_knowledge_graph_store(enabled_store)
        return self._store

    async def sync(self, config: Config) -> None:
        """Start ingestion when enabled; otherwise close any open graph resources."""
        if not config.knowledge_graph_agents():
            await self._quiesce()
            return
        if self._loop is not None:
            return
        worker = KnowledgeGraphIngestionWorker(
            runtime_paths=self.runtime_paths,
            config_provider=self.config_provider,
            store=self.bind_store(config),
            redacted_event_ids=self.redacted_event_ids,
        )
        self._loop = SupervisedLoop("knowledge_graph_ingestion", worker.run)
        self._loop.start()

    async def stop(self) -> None:
        """Withdraw access and close the worker and scoped databases at shutdown."""
        if self._store is not None:
            bind_knowledge_graph_store(None)
        await self._quiesce()
        self._store = None

    async def _quiesce(self) -> None:
        loop, self._loop = self._loop, None
        if loop is not None:
            # A pass can wait minutes on extraction calls; its marker records progress, so cancelling loses none.
            await loop.stop()
        if self._store is not None:
            record_knowledge_graph_failure(None)
            await self._store.close()
