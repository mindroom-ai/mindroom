"""Record which original user inputs may teach the selected Graph memory scope."""

from __future__ import annotations

from typing import TYPE_CHECKING

from mindroom.knowledge_graph.scope import graph_scope
from mindroom.matrix.visible_body import strip_matrix_rich_reply_fallback
from mindroom.memory.prompting import redact_memory_text, strip_user_turn_time_prefix

if TYPE_CHECKING:
    from collections.abc import Sequence
    from collections.abc import Set as AbstractSet

    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.tool_system.worker_routing import ToolExecutionIdentity

__all__ = ["human_input_record"]


def human_input_record(
    sources: Sequence[tuple[str, str]],
    *,
    previously_claimed: AbstractSet[str],
    source_count: int,
    agent: str,
    requester: str,
    config: Config,
    runtime_paths: RuntimePaths,
    identity: ToolExecutionIdentity,
) -> dict[str, object]:
    """Bind already authenticated originals to this graph and keep only bounded, redacted input."""
    cap = config.knowledge_graph.ingest.max_episode_chars
    return {
        "graph": graph_scope(agent, config, runtime_paths, identity).graph_name,
        "sender": requester,
        "source_count": source_count,
        "admitted": [event_id for event_id, _ in sources if event_id not in previously_claimed],
        "sources": [
            [event_id, redact_memory_text(strip_matrix_rich_reply_fallback(strip_user_turn_time_prefix(text)))[:cap]]
            for event_id, text in sources
        ],
    }
