"""Published knowledge index handle: embeds queries with the configured embedder and searches the store in process."""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import dataclass
from typing import TYPE_CHECKING

from mindroom.ai_policy import (
    refresh_active_ai_policy_scope,
    require_tags_allowed,
    restricted_ai_policy_scope,
    retained_destination,
)
from mindroom.knowledge.collection_lifetime import read_collection
from mindroom.knowledge.vector_store import KnowledgeCollection
from mindroom.tool_system.context_scope import get_tool_runtime_context
from mindroom.tool_system.runtime_context import live_runtime_config

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from mindroom.config.memory import MemoryConfig
    from mindroom.embeddings.base import Embedder
    from mindroom.knowledge.indexing_config import IndexingSettings
    from mindroom.knowledge.read_protocol import SearchHit

__all__ = ["PublishedIndexReader"]

#: A search's whole budget: embedding the query, waiting for the collection, and ranking it.
_SEARCH_TIMEOUT_SECONDS = 30.0
#: Searches wait on collection locks and load matrices here, never in the event loop's shared default executor.
_search_threads = ThreadPoolExecutor(4, thread_name_prefix="knowledge-search")


@dataclass
class PublishedIndexReader:
    """A scoped read handle; each read selects and holds the current publication compatible with ``settings``."""

    path: Path
    embedder: Embedder
    settings: IndexingSettings
    memory_config: MemoryConfig
    #: The most bytes of vectors a search may load, or None for no limit.
    max_matrix_bytes: int | None = None

    async def asearch(self, query: str, *, limit: int) -> list[SearchHit]:
        """Embed under the caller's credentials, then run the hybrid search on a search thread, all within a deadline.

        Only the query's first chunk-size characters are embedded, a length the embedder already took for every
        indexed chunk: a whole long prompt can exceed its input limit. The hybrid search gets the whole query.
        """
        embedded_query = query[: int(self.settings.chunk_size)] if self.settings.chunk_size else query
        async with asyncio.timeout(_SEARCH_TIMEOUT_SECONDS):
            embedder = self.memory_config.embedder
            active = live_runtime_config() or (context.config if (context := get_tool_runtime_context()) else None)
            with refresh_active_ai_policy_scope(active) if active is not None else nullcontext():
                policy = active.ai_policy if active is not None else None
                if active is not None and (policy is not None or restricted_ai_policy_scope() is not None):
                    embedder = retained_destination(embedder, active.memory.embedder)
                require_tags_allowed(policy, purpose="embedding", destination="memory.embedder", tags=embedder.tags)
                embedding = (await self.embedder.aembed([embedded_query], purpose="query"))[0]
            return await asyncio.get_running_loop().run_in_executor(
                _search_threads,
                self._search,
                query,
                embedding,
                limit,
            )

    def _search(self, query: str, embedding: Sequence[float], limit: int) -> list[SearchHit]:
        with read_collection(self.path, self.settings) as collection_name:
            return KnowledgeCollection(path=self.path, name=collection_name).search(
                embedding,
                limit=limit,
                query=query,
                max_matrix_bytes=self.max_matrix_bytes,
            )
