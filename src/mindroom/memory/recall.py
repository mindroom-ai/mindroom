"""One bounded automatic selection from writer and graph evidence."""

from __future__ import annotations

import asyncio
from dataclasses import replace
from itertools import zip_longest
from typing import TYPE_CHECKING

from mindroom.ai_policy import AIPolicyError, agent_ai_policy_scope
from mindroom.config.resolution import memory_search
from mindroom.knowledge.retrieval import Candidate, o200k_tokens, retrieve
from mindroom.knowledge.utils import configured_reranker
from mindroom.knowledge_graph.read import render_fact, search_graph_facts
from mindroom.knowledge_graph.scope import graph_scope
from mindroom.logging_config import get_logger
from mindroom.prompt_templates import render_prompt_template

from .file_backend import RECALL_DEADLINE_SECONDS, RECALL_SEARCH_LIMIT, RECALL_SELECTION

if TYPE_CHECKING:
    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.tool_system.worker_routing import ToolExecutionIdentity

    from .shared import MemoryResult

__all__ = ["graph_recall_candidates", "render_pooled_recall"]

logger = get_logger(__name__)


async def graph_recall_candidates(
    query: str,
    agent_name: str,
    config: Config,
    runtime_paths: RuntimePaths,
    identity: ToolExecutionIdentity | None,
) -> tuple[list[Candidate[str]], str, str | None]:
    """Recall current, scoped evidence within the retrieval deadline, or keep the writer's ordinary recall."""
    try:
        with agent_ai_policy_scope(config, agent_name):
            async with asyncio.timeout(RECALL_DEADLINE_SECONDS):
                scope = graph_scope(agent_name, config, runtime_paths, identity)
                facts = await search_graph_facts(scope, query, RECALL_SEARCH_LIMIT)
    except AIPolicyError:
        # AI policy already reported the denial; the writer can still recall what it is allowed to read.
        return [], "Knowledge graph recall was blocked by AI policy this turn.", None
    except Exception as exc:
        logger.warning("Knowledge graph recall unavailable", agent=agent_name, error_type=type(exc).__name__)
        return [], "Knowledge graph recall is unavailable this turn.", None
    candidates = [
        Candidate(fact.fact, f"[knowledge graph] {render_fact(fact).removeprefix('- ')}", 0.0)
        for fact in facts
        if fact.invalid_at is None
    ]
    return [candidate for candidate in candidates if _fits(candidate)], "", scope.graph_name


def _fits(candidate: Candidate[str]) -> bool:
    budget = RECALL_SELECTION.token_budget
    return bool(candidate.item.strip()) and (budget is None or o200k_tokens(candidate.text) <= budget)


async def render_pooled_recall(
    query: str,
    graph: list[Candidate[str]],
    memories: list[MemoryResult],
    label: str,
    *,
    config: Config,
    runtime_paths: RuntimePaths,
    agent_name: str,
) -> tuple[str, bool]:
    """Select and render the pooled evidence, and report whether any selected hit came from the graph."""
    writer = [Candidate(text, f"[{label}] {text}", 0.0) for result in memories if (text := result.get("memory"))]
    seen: set[str] = set()
    by_source = (_unique(graph, seen), _unique(writer, seen))
    pool = [hit for pair in zip_longest(*by_source) for hit in pair if hit is not None]
    settings = config.reranker
    if memory_search(config, agent_name).rerank is False:
        settings = None
    with agent_ai_policy_scope(config, agent_name):
        selected = await retrieve(
            query,
            pool,
            replace(RECALL_SELECTION, hybrid_score_gap=None, min_rerank_score=settings.threshold if settings else None),
            reranker=configured_reranker(config, runtime_paths) if settings else None,
            deadline_seconds=RECALL_DEADLINE_SECONDS,
        )
    if not selected:
        return "", False
    graph_items = {hit.item for hit in graph}
    has_graph = any(hit.item in graph_items for hit in selected)
    return (
        render_prompt_template(
            config.get_prompt("MEMORY_CONTEXT_PROMPT_TEMPLATE"),
            context_type="memory and knowledge graph" if has_graph else label,
            memory_lines="\n".join(f"- {hit.text}" for hit in selected),
        ),
        has_graph,
    )


def _unique(candidates: list[Candidate[str]], seen: set[str]) -> list[Candidate[str]]:
    unique = []
    for hit in candidates:
        key = " ".join(hit.item.casefold().split())
        if key not in seen and _fits(hit):
            seen.add(key)
            unique.append(hit)
    return unique
