"""Project committed approval card signals into the activity index."""

from __future__ import annotations

from datetime import datetime
from functools import partial
from typing import TYPE_CHECKING

from .recorder import ActivityContext, is_configured_activity_agent, record_activity, settle_activity

if TYPE_CHECKING:
    from collections.abc import Callable

    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.event_journal.approval_signals import DecidedCard, ShownCard

__all__ = ["record_approval_activity"]


def record_approval_activity(
    config: Config,
    runtime_paths: RuntimePaths,
    card: ShownCard | DecidedCard,
    *,
    decision_status: str | None,
    related_agents: tuple[str, ...],
    render_arguments: Callable[[str, dict[str, object]], str],
) -> None:
    """Record a shown card or settle its exact approval without weakening its original attribution."""
    payload = card.payload
    agent = payload.get("agent_name")
    if not isinstance(agent, str):
        return
    key = (card.principal_id, card.delivery_id)
    if decision_status is not None:
        status = "approved" if decision_status == "approved" else "denied"
        summary = "Tool approval decided"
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
    arguments = payload.get("arguments")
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
        # An expiry can beat the initial Matrix ACK, and a decided card won't emit ShownCard on that ACK.
        arguments=arguments if card.card_event_id and isinstance(arguments, dict) else None,
        render_arguments=partial(render_arguments, tool),
        raw_status=raw_status,
    )
