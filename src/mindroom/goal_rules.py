"""Goal objectives, actions and outcomes shared by the loop, native tools and journal."""

from __future__ import annotations

from typing import Literal, cast, get_args

__all__ = [
    "MAX_OBJECTIVE",
    "OUTCOMES",
    "Action",
    "Outcome",
    "goal_start_error",
    "objective_error",
    "recorded_goal_status",
]

MAX_OBJECTIVE = 4000

Outcome = Literal["achieved", "partial", "blocked"]
OUTCOMES = get_args(Outcome)
type Action = Literal["complete", "wait", "wait_requester", "pause"]


def objective_error(objective: str) -> str | None:
    """Validate a trimmed task before proposing, admitting or storing it."""
    if not objective:
        return "Provide a non-blank goal."
    if "\x00" in objective:
        return "Remove NUL characters from the goal."
    if len(objective) > MAX_OBJECTIVE:
        return f"Keep the goal within {MAX_OBJECTIVE} characters."
    return None


def goal_start_error(goal: object) -> str | None:
    """Validate the start_goal argument both before approval and at execution."""
    return objective_error(goal.strip() if isinstance(goal, str) else "")


def recorded_goal_status(value: object) -> Outcome | None:
    """Read only recognized agent-reported outcomes from durable metadata or tool arguments."""
    return cast("Outcome", value) if isinstance(value, str) and value in OUTCOMES else None
