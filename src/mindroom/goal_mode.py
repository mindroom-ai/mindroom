"""The native completion tool and prompt text for a goal turn."""

from mindroom.tool_system.owner_tools import OwnerToolOffer
from mindroom.tool_system.tool_function import AdaptedToolkit, ToolFunction
from mindroom.tool_system.tool_schema import closed_parameters

__all__ = ["GOAL_CONTINUATION_NOTICE_TEXT", "GOAL_INSTRUCTIONS", "GOAL_TOOL_OFFER"]

_COMPLETE_GOAL_TOOL_NAME = "complete_goal"
GOAL_INSTRUCTIONS = (
    "Goal mode is active. Keep working until you achieve the goal. Call `complete_goal` before your final response. "
    "If you are blocked or need input, call `complete_goal` and explain what you need in your response."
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
                offer_background_after=False,
                offer_output_path=False,
                allow_output_files=False,
            ),
        ),
        instructions=None,
    ),
    minimal_wire_policy="always",
)
