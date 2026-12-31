"""The native goal tools and prompt text for a goal turn."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from types import MethodType
from typing import TYPE_CHECKING, Any

from mindroom.goal_rules import MAX_OBJECTIVE, Outcome, goal_start_error, recorded_goal_status
from mindroom.llm.runs import SettledTool
from mindroom.run_metadata_keys import OWNER_RUN_METADATA_KEY
from mindroom.tool_system.owner_tools import OwnerToolOffer
from mindroom.tool_system.tool_function import AdaptedToolkit, ToolFunction, ToolGate, ToolOutcome
from mindroom.tool_system.tool_schema import closed_parameters

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from mindroom.goal_rules import Action
    from mindroom.llm.runs import AnyRunRecord

__all__ = [
    "GOAL_CONTINUATION_NOTICE_TEXT",
    "GOAL_INSTRUCTIONS",
    "REFUSED_GOAL_START_TOOL_OFFER",
    "START_GOAL_TOOL_OFFER",
    "GoalTools",
    "is_goal_action",
    "is_goal_start",
    "observed_goal_owner",
    "persist_goal_outcome",
    "stamp_goal_owner",
    "stateless_completion",
]

GOAL_INSTRUCTIONS = (
    "Goal mode is active. Keep working while you can make progress. Before your final response, call "
    "`complete_goal` with the honest status: `achieved`, `partial`, or `blocked`."
)
GOAL_CONTINUATION_NOTICE_TEXT = (
    "Goal mode is still active. Keep working on the task, or call `complete_goal` with its status."
)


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
                execution = tool.editable() if isinstance(tool, SettledTool) else tool
                status = recorded_goal_status((execution.tool_args or {}).get("status"))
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
    if error := goal_start_error(goal):
        return ToolOutcome(content=error, is_error=True)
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
                    {
                        "type": "object",
                        "properties": {"goal": {"type": "string", "minLength": 1, "maxLength": MAX_OBJECTIVE}},
                    },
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


def _refuse_goal_start(goal: str) -> ToolOutcome:  # noqa: ARG001 - same parameters as the real goal tool
    return ToolOutcome(content="This turn cannot start a goal. Continue without one.", is_error=True)


_GOAL_START_TOOLKIT = START_GOAL_TOOL_OFFER.toolkit
_REFUSED_GOAL_START = replace(
    _GOAL_START_TOOLKIT.functions[0],
    entrypoint=_refuse_goal_start,
    gate=None,
    may_stop_run=False,
)
REFUSED_GOAL_START_TOOL_OFFER = replace(
    START_GOAL_TOOL_OFFER,
    toolkit=replace(_GOAL_START_TOOLKIT, functions=(_REFUSED_GOAL_START,)),
)


def is_goal_start(function: ToolFunction | None) -> bool:
    """Identify the owner's built-in offer, not a plugin with the same function name."""
    return function is not None and function.entrypoint is _start_goal


async def stateless_completion(status: Outcome | None = None) -> str | ToolOutcome:
    """Close the current goal with its outcome before the final response."""
    if status is not None and recorded_goal_status(status) is None:
        return ToolOutcome(content="status must be achieved, partial, or blocked, or omitted.", is_error=True)
    return "Goal closed" if status is None else f"Goal closed as {status}"


@dataclass(frozen=True)
class GoalTools:
    """Native entrypoints with the conversation, reply and goal bound outside their schemas."""

    change: Callable[[Action, str, Outcome | None], Awaitable[bool]]

    async def complete_goal(self, status: Outcome, summary: str = "") -> str | ToolOutcome:
        """Close this goal with its honest outcome and an optional summary."""
        if recorded_goal_status(status) and await self.change("complete", summary, status):
            return f"Goal closed as {status}"
        return _rejected()

    async def wait_goal(self, reason: str, requester_only: bool = False) -> str | ToolOutcome:
        """Call alone with a reason. Set requester_only to ask for input; otherwise confirm an event wake source."""
        if await self.change("wait_requester" if requester_only else "wait", reason, None):
            if requester_only:
                return "Goal waiting for the requester. Ask the concrete question in your reply."
            return "Goal waiting. Send a checkpoint or NO_REPLY for a silent check-in."
        return _rejected()

    async def pause_goal(self, reason: str) -> str | ToolOutcome:
        """Require explicit resume after a hard stop, such as cancellation, a task switch, or a safety blocker."""
        if await self.change("pause", reason, None):
            return "Goal paused until /goal resume."
        return _rejected()


def _rejected() -> ToolOutcome:
    return ToolOutcome(
        content="Goal changed or invalid transition. Check the objective and provide a reason.",
        is_error=True,
    )


def is_goal_action(function: ToolFunction) -> bool:
    """A tool name or owner_run_option copied by a plugin cannot mint native receipts."""
    entry = function.entrypoint
    return entry is stateless_completion or (
        isinstance(entry, MethodType)
        and entry.__func__ in (GoalTools.complete_goal, GoalTools.wait_goal, GoalTools.pause_goal)
    )
