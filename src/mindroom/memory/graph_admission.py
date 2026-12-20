"""Record which original user inputs may teach the selected Graph memory scope."""

from __future__ import annotations

import hashlib
import json
from typing import TYPE_CHECKING

from mindroom.matrix.visible_body import strip_matrix_rich_reply_fallback
from mindroom.memory.prompting import redact_memory_text, strip_user_turn_time_prefix

if TYPE_CHECKING:
    from collections.abc import Sequence

__all__ = ["human_input_record", "memory_claim_scope"]


def memory_claim_scope(graph: str, session_id: str, requester: str) -> str:
    """Name a Graph learning scope without writing the graph, session, or requester into the claim."""
    return hashlib.sha256(json.dumps([graph, session_id, requester]).encode()).hexdigest()


def human_input_record(
    sources: Sequence[tuple[str, str]],
    *,
    source_count: int,
    graph: str,
    requester: str,
    cap: int,
) -> dict[str, object]:
    """Bind already authenticated originals to this graph and keep only bounded, redacted input."""
    return {
        "claim_bound": True,
        "graph": graph,
        "sender": requester,
        "source_count": source_count,
        "sources": [
            [event_id, redact_memory_text(strip_matrix_rich_reply_fallback(strip_user_turn_time_prefix(text)))[:cap]]
            for event_id, text in sources
        ],
    }
