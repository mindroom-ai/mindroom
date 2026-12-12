"""Immutable journal snapshots and the legal changes to a conversation goal."""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import UTC, datetime
from typing import Literal

__all__ = ["MAX_OBJECTIVE", "Action", "Change", "Goal", "Outcome", "goal_limit_for_stop_reason"]

MAX_OBJECTIVE = 4000

type Outcome = Literal["achieved", "partial", "blocked"]
type Action = Literal["complete", "wait", "pause"]
type Change = Action | Literal["edit", "resume", "bind", "wake", "empty", "progress"]


@dataclass(frozen=True, slots=True)
class Goal:
    """One revision. Neither this snapshot nor a saved model run conveys write authority."""

    room_id: str
    thread_id: str
    goal_id: str
    owner_entity: str
    owner_entity_kind: Literal["agent", "team"]
    requester_id: str
    objective: str
    origin_invocation: str
    bound_reply_id: str
    created_at: str
    updated_at: str
    status: Literal["active", "waiting", "paused", "completed"] = "active"
    revision: int = 1
    outcome: Outcome | None = None
    reason: str | None = None
    auto_wake_count: int = 0
    consecutive_empty_replies: int = 0
    last_wake_at: str | None = None
    completed_at: str | None = None

    def transition(  # noqa: C901, PLR0911 - one arm per legal edge
        self,
        action: Change,
        text: str = "",
        *,
        outcome: Outcome | None = None,
        reply_id: str | None = None,
        max_wakes: int = 10,
    ) -> Goal | None:
        """Compute the next revision, rejecting invalid edges rather than silently reviving a goal."""
        if self.status == "completed":
            return None
        now = datetime.now(UTC).isoformat()
        new = replace(self, revision=self.revision + 1, updated_at=now, bound_reply_id=reply_id or self.bound_reply_id)
        text = text.strip()
        match action:
            case "edit" if text and len(text) <= MAX_OBJECTIVE:
                return replace(new, objective=text)
            case "resume" if self.status in {"paused", "waiting"}:
                return replace(new, status="active", reason=None, auto_wake_count=0, consecutive_empty_replies=0)
            case "pause" if self.status != "paused" and text:
                return replace(new, status="paused", reason=text)
            case "bind" | "wake" if self.status != "paused":
                if action == "wake":
                    if self.auto_wake_count >= max_wakes:
                        return replace(new, status="paused", reason="wake_limit")
                    new = replace(new, auto_wake_count=self.auto_wake_count + 1, last_wake_at=now)
                return replace(new, status="active", reason=None)
            case "wait" if self.status == "active" and text:
                return replace(new, status="waiting", reason=text, consecutive_empty_replies=0)
            case "complete" if self.status == "active" and outcome in {"achieved", "partial", "blocked"}:
                return replace(new, status="completed", outcome=outcome, completed_at=now, reason=text or None)
            case "empty" | "progress" if self.status == "active":
                count = self.consecutive_empty_replies + 1 if action == "empty" else 0
                new = replace(new, consecutive_empty_replies=count)
                return replace(new, status="paused", reason="empty_replies") if count >= 2 else new
        return None


def goal_limit_for_stop_reason(reason: str | None) -> str | None:
    """Map a terminal model loop limit to the reason for pausing its goal."""
    if reason in {"max_model_calls", "output_limit"}:
        return "budget_limit"
    if reason in {"max_tool_calls", "failing_tool"}:
        return "step_limit"
    return None
