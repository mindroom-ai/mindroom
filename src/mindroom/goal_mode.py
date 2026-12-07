"""The native goal tools and prompt text for a goal turn."""

from mindroom.tool_system.owner_tools import OwnerToolOffer
from mindroom.tool_system.tool_function import AdaptedToolkit, ToolFunction, ToolGate, ToolOutcome
from mindroom.tool_system.tool_schema import closed_parameters

__all__ = [
    "GOAL_CONTINUATION_NOTICE_TEXT",
    "GOAL_INSTRUCTIONS",
    "GOAL_TOOL_OFFER",
    "START_GOAL_TOOL_OFFER",
    "is_goal_start",
]

_COMPLETE_GOAL_TOOL_NAME = "complete_goal"
GOAL_INSTRUCTIONS = (
    "Goal mode is active. Keep working until you achieve the goal. Call `complete_goal` before your final response. "
    "Only call `complete_goal` early if you are genuinely blocked and cannot make further progress, "
    "and explain why in your response."
)
GOAL_CONTINUATION_NOTICE_TEXT = (
    "Goal mode is still active. Keep working on the task, or call `complete_goal` if done or blocked."
)


def _complete_goal() -> str:
    """Mark the current goal complete before the final response."""
    return "Goal marked complete. You may now send your final response to the user."


GOAL_TOOL_OFFER = OwnerToolOffer(
    toolkit=AdaptedToolkit(
        name="goal",
        functions=(
            ToolFunction(
                name=_COMPLETE_GOAL_TOOL_NAME,
                description=_complete_goal.__doc__,
                parameters=closed_parameters(_complete_goal, {"type": "object", "properties": {}}),
                entrypoint=_complete_goal,
                direct_only=True,
                owner_run_option="goal",
                offer_background_after=False,
                offer_output_path=False,
                allow_output_files=False,
            ),
        ),
        instructions=None,
    ),
    minimal_wire_policy="always",
)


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
