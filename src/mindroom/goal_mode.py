"""The native goal tools and prompt text for a goal turn."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, Literal, cast, get_args

from mindroom.run_metadata_keys import OWNER_RUN_METADATA_KEY
from mindroom.tool_system.owner_tools import OwnerToolOffer
from mindroom.tool_system.tool_function import AdaptedToolkit, ToolFunction, ToolGate, ToolOutcome
from mindroom.tool_system.tool_schema import closed_parameters

if TYPE_CHECKING:
    from mindroom.llm.runs import AnyRunRecord

__all__ = [
    "GOAL_CONTINUATION_NOTICE_TEXT",
    "GOAL_INSTRUCTIONS",
    "GOAL_STATUSES",
    "START_GOAL_TOOL_OFFER",
    "GoalStatus",
    "is_goal_start",
    "observed_goal_owner",
    "persist_goal_outcome",
    "recorded_goal_status",
    "stamp_goal_owner",
]

GoalStatus = Literal["achieved", "partial", "blocked"]
GOAL_STATUSES = get_args(GoalStatus)
GOAL_INSTRUCTIONS = (
    "Goal mode is active. Keep working while you can make progress. Before your final response, call "
    "`complete_goal` with the honest status: `achieved`, `partial`, or `blocked`."
)
GOAL_CONTINUATION_NOTICE_TEXT = (
    "Goal mode is still active. Keep working on the task, or call `complete_goal` with its status."
)


def recorded_goal_status(value: object) -> GoalStatus | None:
    """Read only recognized agent-reported outcomes from durable metadata or tool arguments."""
    return cast("GoalStatus", value) if isinstance(value, str) and value in GOAL_STATUSES else None


def observed_goal_owner(record: AnyRunRecord) -> Mapping[str, Any] | None:
    """Read a valid owner marker, folding in any new native completion without losing other fields."""
    owner = (record.metadata or {}).get(OWNER_RUN_METADATA_KEY)
    if (
        record.parent_run_id is not None
        or not isinstance(owner, Mapping)
        or owner.get("option") != "goal"
        or not isinstance(invocation := owner.get("invocation"), str)
        or not invocation
    ):
        return None
    if owner.get("fulfilled") is not True:
        for tool in reversed(record.tools or ()):
            if tool.owner_run_option == "goal" and tool.is_error is False:
                status = recorded_goal_status((tool.tool_args or {}).get("status"))
                return {**owner, "fulfilled": True, "goal_status": status}
    return owner


def stamp_goal_owner(metadata: Mapping[str, Any] | None, owner: Mapping[str, Any] | None) -> dict[str, Any]:
    """Set or clear the owner marker without altering the input metadata."""
    result = dict(metadata or {})
    if owner is None:
        result.pop(OWNER_RUN_METADATA_KEY, None)
    else:
        result[OWNER_RUN_METADATA_KEY] = dict(owner)
    return result


def persist_goal_outcome(record: AnyRunRecord) -> None:
    """Keep the outcome even if a later fold removes the completion call from the transcript."""
    saved = (record.metadata or {}).get(OWNER_RUN_METADATA_KEY)
    if (owner := observed_goal_owner(record)) is not None and owner is not saved:
        record.metadata = stamp_goal_owner(record.metadata, owner)


def _start_goal(goal: str) -> ToolOutcome:
    """Propose goal mode for multi-step tasks that benefit from autonomous work until you call complete_goal.

    Do not use for simple questions or quick replies. Call start_goal alone, not in a batch. The user must approve it.
    """
    normalized = goal.strip() if isinstance(goal, str) else ""
    if not normalized:
        return ToolOutcome(content="Provide a non-blank goal.", is_error=True, stop_after_call=False)
    return ToolOutcome(content="Goal mode approved and activated.", stop_after_call=True)


START_GOAL_TOOL_OFFER = OwnerToolOffer(
    toolkit=AdaptedToolkit(
        name="goal",
        functions=(
            ToolFunction(
                name="start_goal",
                description=_start_goal.__doc__,
                parameters=closed_parameters(
                    _start_goal,
                    {"type": "object", "properties": {"goal": {"type": "string", "minLength": 1}}},
                ),
                entrypoint=_start_goal,
                toolkit="goal",
                direct_only=True,
                gate=ToolGate.CONFIRM,
                require_explicit_approval=True,
                may_stop_run=True,
                offer_background_after=False,
                offer_output_path=False,
                allow_output_files=False,
            ),
        ),
        instructions=None,
    ),
    minimal_wire_policy="always",
)


def is_goal_start(function: ToolFunction | None) -> bool:
    """Identify the owner's built-in offer, not a plugin with the same function name."""
    return function is not None and function.entrypoint is _start_goal
