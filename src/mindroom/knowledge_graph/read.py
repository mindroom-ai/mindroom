"""Requester-scoped graph facts shared by knowledge search and automatic recall."""

from __future__ import annotations

from typing import TYPE_CHECKING

from mindroom.knowledge_graph.store import knowledge_graph_store

if TYPE_CHECKING:
    from datetime import datetime

    from mindroom.knowledge_graph.scope import GraphScope
    from mindroom.knowledge_graph.store import GraphFact

__all__ = ["render_fact", "search_graph_facts"]


async def search_graph_facts(
    scope: GraphScope,
    query: str,
    limit: int,
    *,
    current_only: bool = False,
) -> list[GraphFact]:
    """Search only the graph resolved for this agent and requester."""
    store = knowledge_graph_store()
    if store is None:
        msg = "The knowledge graph is not running"
        raise RuntimeError(msg)
    return await store.search_facts(scope, query, limit, current_only=current_only)


def _date(value: datetime | None) -> str:
    return value.date().isoformat() if value is not None else "unknown"


def render_fact(fact: GraphFact, *, with_id: bool = False) -> str:
    """Render validity and sources; only an explicit graph tool read may request the ID."""
    if fact.invalid_at is not None:
        start = f" {_date(fact.valid_at)}" if fact.valid_at is not None else ""
        validity = f"valid{start} until {_date(fact.invalid_at)}"
    elif fact.valid_at is not None:
        validity = f"valid since {_date(fact.valid_at)}"
    else:
        validity = "validity dates unknown"
    sources = "; ".join(f"{source.description} ({_date(source.observed_at)})" for source in fact.sources) or "unknown"
    if (earlier := fact.source_count - len(fact.sources)) > 0:
        sources = f"{sources}; and {earlier} earlier"
    fact_id = f"\n  id: {fact.uuid}" if with_id else ""
    return f"- {fact.fact}{fact_id}\n  {validity}\n  sources: {sources}"
