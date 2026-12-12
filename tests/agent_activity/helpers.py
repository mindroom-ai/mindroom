"""Small fixtures for testing the reader independently of runtime producers."""

from __future__ import annotations

from typing import TYPE_CHECKING

from mindroom.agent_activity.classify import action_id
from mindroom.agent_activity.models import ActivityRecord, AgentActionDetail, now_ms

if TYPE_CHECKING:
    from mindroom.agent_activity.models import AgentScope

ALICE = "@alice:localhost"
BOB = "@bob:localhost"
ALIAS = "@bridge_alice:localhost"
ROOM = "!room:localhost"


def action(
    key: str,
    *,
    timestamp: int | None = None,
    updated: int | None = None,
    scope: AgentScope = "shared",
    personal_agents: tuple[str, ...] = (),
    **fields: object,
) -> ActivityRecord:
    """Build one already-sanitized fixture record, overriding any public fields."""
    stamp = now_ms() if timestamp is None else timestamp
    defaults = {
        "action_id": action_id("tool", key),
        "timestamp": ActivityRecord.timestamp_at(stamp),
        "agent_name": "helper",
        "requester_user_id": ALICE,
        "room_id": ROOM,
        "thread_id": None,
        "event_id": None,
        "category": "tool_call",
        "tool_name": "read_notes",
        "status": "completed",
        "summary": "Read notes",
        "redacted_args_preview": None,
        "redacted_result_preview": None,
        "redacted_error_preview": None,
        "duration_ms": None,
        "source_kind": "tool",
        "metadata": {},
    }
    return ActivityRecord(
        AgentActionDetail.model_validate(defaults | fields),
        stamp,
        updated or stamp,
        scope,
        personal_agents,
    )
