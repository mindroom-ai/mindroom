"""Public activity contracts and the sanitized record lent to the index."""

from __future__ import annotations

import time
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel

__all__ = [
    "AUTOMATION_RUN_FALLBACK_MS",
    "RETENTION_MS",
    "ActionCategory",
    "ActionStatus",
    "ActivityRecord",
    "ActivitySettlement",
    "AgentAction",
    "AgentActionDetail",
    "AgentActionListResponse",
    "AgentScope",
    "TerminalActionStatus",
    "now_ms",
]

ActionCategory = Literal["tool_call", "approval", "delegation", "schedule", "external_write"]
TerminalActionStatus = Literal["completed", "approved", "denied", "expired", "failed"]
ActionStatus = Literal[TerminalActionStatus, "running"]
AgentScope = Literal["shared", "private", "personal"]
RETENTION_MS = 90 * 24 * 60 * 60 * 1000
AUTOMATION_RUN_FALLBACK_MS = 60 * 60 * 1000


def now_ms() -> int:
    """Return wall-clock milliseconds, as used by Matrix history boundaries."""
    return time.time_ns() // 1_000_000


class AgentAction(BaseModel):
    """The list-visible fields of one indexed action."""

    action_id: str
    timestamp: datetime
    agent_name: str
    room_id: str | None
    thread_id: str | None
    event_id: str | None
    requester_user_id: str | None
    category: ActionCategory
    tool_name: str | None
    status: ActionStatus
    summary: str
    redacted_args_preview: str | None
    source_kind: str


class AgentActionDetail(AgentAction):
    """One action with its bounded, redacted detail."""

    redacted_result_preview: str | None
    redacted_error_preview: str | None
    duration_ms: int | None
    metadata: dict[str, Any]


class AgentActionListResponse(BaseModel):
    """One newest-first page plus its continuation."""

    items: list[AgentAction]
    next_cursor: str | None = None
    has_more: bool = False


@dataclass(frozen=True, slots=True)
class ActivityRecord:
    """Sanitized action and storage-only attribution. Never carries raw inputs or output."""

    detail: AgentActionDetail
    timestamp_ms: int
    updated_at_ms: int
    agent_scope: AgentScope
    # Capture generated members even if this is a team, so removing them can't unhide historical actions.
    personal_agents: tuple[str, ...]

    @staticmethod
    def timestamp_at(timestamp_ms: int) -> datetime:
        """Convert the storage clock to the public UTC clock."""
        return datetime.fromtimestamp(timestamp_ms / 1000, UTC)


@dataclass(frozen=True, slots=True)
class ActivitySettlement:
    """A sanitized terminal outcome without the attribution required to insert a new row."""

    action_id: str
    source_kind: Literal["approval", "automation", "delegation"]
    updated_at_ms: int
    status: TerminalActionStatus
    summary: str
    metadata: dict[str, str]
    duration_ms: int | None = None
