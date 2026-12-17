"""What an agent searches: its published knowledge sources, the search tool the model calls, and its prompt block."""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from itertools import zip_longest
from typing import TYPE_CHECKING, Protocol

from mindroom.knowledge.retrieval import Candidate, Selection, retrieve
from mindroom.logging_config import get_logger
from mindroom.tool_system.authoring import tool
from mindroom.tool_system.tool_schema import closed_parameters
from mindroom.tool_system.toolkits import adapt_callable

if TYPE_CHECKING:
    from collections.abc import Sequence

    from mindroom.knowledge.read_protocol import SearchHit
    from mindroom.knowledge.rerank import Reranker
    from mindroom.tool_system.tool_function import ToolFunction

__all__ = [
    "FILE_MEMORY_SOURCE_ID",
    "KNOWLEDGE_SEARCH_TOOL_NAME",
    "AgentKnowledge",
    "KnowledgeSource",
    "KnowledgeSourceDescription",
]

logger = get_logger(__name__)

KNOWLEDGE_SEARCH_TOOL_NAME = "search_knowledge_base"
# The hit's source category, independent of the overlay's per-scope base ID.
FILE_MEMORY_SOURCE_ID = "file_memory_overlay"
_DEFAULT_MAX_RESULTS = 10
_MAX_MERGED_SOURCE_COVERAGE_RESULTS = 20
#: Hits each source contributes for the reranker to choose from.
_RERANK_CANDIDATES_PER_SOURCE = 20
# Adapted from Agno (https://github.com/agno-agi/agno), Copyright 2025-2026 Agno Inc., Apache License 2.0; modified by MindRoom.
# The prompt text and the tool's docstring, which is its description, are model-visible.
_SEARCH_INSTRUCTIONS = (
    "Use `search_knowledge_base` before assuming an answer or asking for clarification "
    "when the question may depend on stored docs or notes."
)
_NO_DOCUMENTS = "No documents found"


class _KnowledgeIndex(Protocol):
    """One published index a source searches."""

    async def asearch(self, query: str, *, limit: int) -> list[SearchHit]:
        """Return at most ``limit`` hits, nearest first, without blocking the event loop; raise when the search fails."""
        ...


@dataclass(frozen=True)
class KnowledgeSourceDescription:
    """Agent-visible description of one queryable knowledge source."""

    base_id: str
    description: str


@dataclass(frozen=True)
class KnowledgeSource:
    """One knowledge base an agent searches: what the model is told about it, and its published index."""

    description: KnowledgeSourceDescription
    index: _KnowledgeIndex
    #: Optional category to stamp on the index hits before they enter the search results.
    hit_source: str | None = None


def _knowledge_search_tool_description(
    sources: Sequence[KnowledgeSourceDescription],
    *,
    memory_search_available: bool,
) -> str:
    """Build the description shown to the model for the knowledge-search tool."""
    lines = [
        "Search this agent's configured knowledge bases for information about a query.",
        "Available sources:",
    ]
    for source in sources:
        description = source.description or "No description configured."
        lines.append(f"- {source.base_id}: {description}")
    lines.append("This list only describes sources available through search_knowledge_base.")
    if memory_search_available:
        lines.append(
            'For resilient memory search, team-visible memory, and memory IDs, use memory(action="search", ...).',
        )
    return "\n".join(lines)


def _format_search_hits(hits: Sequence[SearchHit]) -> str:
    """Render hits as the JSON the search tool has always returned, or its no-result text."""
    if not hits:
        return _NO_DOCUMENTS
    documents = [
        {
            **({"name": hit.name} if hit.name is not None else {}),
            "meta_data": hit.meta_data,
            "content": hit.content,
        }
        for hit in hits
    ]
    return json.dumps(documents, indent=2, default=str, ensure_ascii=False)


def _interleave(results_by_source: list[list[SearchHit]], limit: int) -> list[SearchHit]:
    """Interleave per-source results so one knowledge base cannot dominate the top hits."""
    return [hit for rank in zip_longest(*results_by_source) for hit in rank if hit is not None][: max(limit, 0)]


@dataclass(frozen=True)
class AgentKnowledge:
    """The knowledge sources one agent searches through ``search_knowledge_base``."""

    sources: tuple[KnowledgeSource, ...]
    reranker: Reranker | None = None

    @property
    def max_results(self) -> int:
        """Return how many hits one search returns, enough for every source to contribute."""
        return max(min(len(self.sources), _MAX_MERGED_SOURCE_COVERAGE_RESULTS), _DEFAULT_MAX_RESULTS)

    async def asearch(self, query: str, limit: int | None = None) -> list[SearchHit]:
        """Search sources sequentially and interleave their hits, or let the reranker order them when one is set.

        A failed source warns and the search goes on, so one unavailable base does not hide the others' results, but
        when every source failed the first failure raises, so it never looks like an empty index (ISSUE-237).
        """
        effective_limit = limit or self.max_results
        source_limit = max(effective_limit, _RERANK_CANDIDATES_PER_SOURCE) if self.reranker else effective_limit
        answered: list[list[SearchHit]] = []
        first_error: Exception | None = None
        for source in self.sources:
            try:
                hits = await source.index.asearch(query, limit=source_limit)
                if source.hit_source is not None:
                    hits = [replace(hit, meta_data={**hit.meta_data, "source": source.hit_source}) for hit in hits]
                answered.append(hits)
            except Exception as exc:
                first_error = first_error or exc
                logger.warning("Knowledge source search failed", base_id=source.description.base_id, exc_info=exc)
        if first_error is not None and not answered:
            raise first_error
        # Scores of different sources are not comparable, and a selection by limit reads none.
        candidates = [Candidate(hit, hit.content, 0.0) for hit in _interleave(answered, source_limit * len(answered))]
        selected = await retrieve(query, candidates, Selection(effective_limit), reranker=self.reranker)
        return [candidate.item for candidate in selected]

    async def _search_tool_result(self, query: str) -> str:
        """Return what ``search_knowledge_base`` tells the model: the hits, no-result text, or the failure's type."""
        try:
            hits = await self.asearch(query)
        except Exception as exc:
            logger.warning("Knowledge search failed", error_type=type(exc).__name__)
            return f"Error searching knowledge base: {type(exc).__name__}"
        return _format_search_hits(hits)

    def search_function(self, *, memory_search_available: bool) -> ToolFunction:
        """Return the ``search_knowledge_base`` tool an agent offers, described by the sources it searches."""

        async def search_knowledge_base(query: str) -> str:
            """Use this function to search the knowledge base for information about a query.

            Args:
                query: The query to search for.

            Returns:
                str: A string containing the response from the knowledge base.

            """
            return await self._search_tool_result(query)

        description = _knowledge_search_tool_description(
            tuple(source.description for source in self.sources),
            memory_search_available=memory_search_available,
        )
        function = adapt_callable(
            tool(name=KNOWLEDGE_SEARCH_TOOL_NAME, description=description, read_only=True)(search_knowledge_base),
        )
        return replace(function, parameters=closed_parameters(search_knowledge_base, function.parameters))

    def prompt_block(self) -> str:
        """Return the system-prompt block that tells the model to search before answering."""
        return f"<knowledge_base>\n{_SEARCH_INSTRUCTIONS}\n</knowledge_base>"
