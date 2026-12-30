"""Tests for shared agent-run context helpers."""

from __future__ import annotations

from mindroom.hooks.types import EnrichmentItem
from mindroom.knowledge.availability import KnowledgeAvailability
from mindroom.knowledge.enrichment import append_knowledge_availability_enrichment
from mindroom.knowledge.utils import KnowledgeAvailabilityDetail


def test_append_knowledge_availability_enrichment_adds_volatile_notice() -> None:
    """Unavailable knowledge should add one volatile transient enrichment item."""
    existing = (EnrichmentItem(key="room", text="Room context", cache_policy="stable"),)
    enriched = append_knowledge_availability_enrichment(
        existing,
        {
            "docs": KnowledgeAvailabilityDetail(
                availability=KnowledgeAvailability.INITIALIZING,
                search_available=False,
            ),
        },
    )

    assert enriched[:-1] == existing
    assert enriched[-1].key == "knowledge_availability"
    assert enriched[-1].cache_policy == "volatile"
    assert enriched[-1].persist is False
    assert "Knowledge base `docs` is initializing" in enriched[-1].text


def test_append_knowledge_availability_enrichment_leaves_ready_context_unchanged() -> None:
    """The runtime adds no enrichment item when every configured knowledge base is ready."""
    existing = (EnrichmentItem(key="room", text="Room context", cache_policy="stable"),)
    assert append_knowledge_availability_enrichment(existing, {}) == existing
