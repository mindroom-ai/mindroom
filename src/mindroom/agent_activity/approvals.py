"""Project committed approval card signals into the activity index."""

from __future__ import annotations

from datetime import datetime
from typing import TYPE_CHECKING

from .recorder import ActivityContext, is_configured_activity_agent, record_activity, settle_activity

if TYPE_CHECKING:
    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.event_journal.approval_calls import DecisionStatus
    from mindroom.event_journal.approval_signals import DecidedCard, ShownCard

__all__ = ["record_approval_activity"]


def record_approval_activity(
    config: Config,
    runtime_paths: RuntimePaths,
    card: ShownCard | DecidedCard,
    *,
    decision_status: DecisionStatus | None,
    related_agents: tuple[str, ...],
) -> None:
    """Record card metadata only; reading its arguments requires access to the original Matrix event."""
    payload = card.payload
    agent = payload.get("agent_name")
    if not isinstance(agent, str):
        return
    key = (card.principal_id, card.delivery_id)
    if decision_status is not None:
        status = decision_status
        summary = "Tool approval expired" if status == "expired" else "Tool approval decided"
        raw_status = decision_status
        if not all(is_configured_activity_agent(config, name) for name in (agent, *related_agents)):
            settle_activity(runtime_paths, "approval", key, status, summary, raw_status=raw_status)
            return
    else:
        status = "running"
        summary = "Tool approval requested"
        raw_status = "pending_approval"

    tool = payload.get("tool_name")
    requested = payload.get("requested_at")
    if not isinstance(tool, str) or not isinstance(requested, str):
        return
    try:
        timestamp = datetime.fromisoformat(requested)
        if timestamp.tzinfo is None:
            return
    except ValueError:
        return
    requester = payload.get("requester_id")
    thread = payload.get("thread_id")
    record_activity(
        config,
        runtime_paths,
        ActivityContext(
            agent,
            requester if isinstance(requester, str) else None,
            card.room_id,
            thread if isinstance(thread, str) else None,
            card.card_event_id,
            related_agents,
        ),
        "approval",
        key,
        status,
        summary,
        tool_name=tool,
        timestamp_ms=int(timestamp.timestamp() * 1000),
        raw_status=raw_status,
    )
