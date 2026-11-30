"""Published knowledge index handle: embeds queries with the configured embedder and searches the store in process."""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import TYPE_CHECKING

from mindroom.embeddings.base import embedding_allowed
from mindroom.knowledge.collection_lifetime import read_collection
from mindroom.knowledge.vector_store import KnowledgeCollection

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from mindroom.embeddings.base import Embedder
    from mindroom.knowledge.indexing_config import IndexingSettings
    from mindroom.knowledge.read_protocol import SearchHit

#: A search's whole budget: embedding the query, waiting for the collection, and ranking it.
_SEARCH_TIMEOUT_SECONDS = 30.0
#: Searches wait on collection locks and load matrices here, never in the event loop's shared default executor.
_search_threads = ThreadPoolExecutor(4, thread_name_prefix="knowledge-search")


@dataclass
class PublishedIndexReader:
    """A scoped read handle; each read selects and holds the current publication compatible with ``settings``."""

    path: Path
    embedder: Embedder | None
    settings: IndexingSettings
    #: The most bytes of vectors a search may load, or None for no limit.
    max_matrix_bytes: int | None = None

    async def asearch(self, query: str, *, limit: int) -> list[SearchHit]:
        """Search the publication on a search thread, using only FTS5 when the room disallows embedding.

        Otherwise embed the query's first chunk-size characters, a length the embedder already took for each
        indexed chunk: a whole long prompt can exceed its input limit. Both search modes get the whole query.
        """
        embedded_query = query[: int(self.settings.chunk_size)] if self.settings.chunk_size else query
        async with asyncio.timeout(_SEARCH_TIMEOUT_SECONDS):
            embedding = (
                (await self.embedder.aembed([embedded_query], purpose="query"))[0]
                if self.embedder is not None and embedding_allowed(self.embedder)
                else None
            )
            return await asyncio.get_running_loop().run_in_executor(
                _search_threads,
                self._search,
                query,
                embedding,
                limit,
            )

    def _search(self, query: str, embedding: Sequence[float] | None, limit: int) -> list[SearchHit]:
        with read_collection(self.path, self.settings) as collection_name:
            collection = KnowledgeCollection(path=self.path, name=collection_name)
            if embedding is None:
                return collection.search_keyword_only(query, limit=limit)
            return collection.search(
                embedding,
                limit=limit,
                query=query,
                max_matrix_bytes=self.max_matrix_bytes,
            )
