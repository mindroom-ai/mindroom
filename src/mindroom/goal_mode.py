"""The turn-local goal instructions, completion tool, and completion check."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

from mindroom import ai_runtime
from mindroom.agent_loop.model_loop import EndRun, SendRequest
from mindroom.hooks import EnrichmentItem
from mindroom.llm.messages import GOAL_CONTINUATION_NOTICE_MARKER_KEY, Message
from mindroom.tool_system.tool_function import AdaptedToolkit, ToolFunction
from mindroom.tool_system.tool_schema import closed_parameters

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from typing import Any

    from mindroom.agent_loop.model_loop import AfterTextTurnHook, LoopState, RequestDecision
    from mindroom.llm.provider import TurnCompleted
    from mindroom.llm.runs import AnyRunRecord

COMPLETE_GOAL_TOOL_NAME = "complete_goal"
GOAL_MODE_METADATA_KEY = "goal_mode"


def complete_goal() -> str:
    """Mark the current goal complete before the final response."""
    return "Goal marked complete. You may now send your final response to the user."


def goal_toolkit() -> AdaptedToolkit:
    """Return the built-in completion tool, offered only to a goal turn."""
    function = ToolFunction(
        name=COMPLETE_GOAL_TOOL_NAME,
        description=complete_goal.__doc__,
        parameters=closed_parameters(complete_goal, {"type": "object", "properties": {}}),
        entrypoint=complete_goal,
        offer_background_after=False,
        offer_output_path=False,
        allow_output_files=False,
    )
    return AdaptedToolkit(name="goal", functions=(function,), instructions=None)


def with_goal_toolkit(toolkits: Sequence[AdaptedToolkit]) -> tuple[AdaptedToolkit, ...]:
    """Offer the built-in completion tool in place of any toolkit's function of the same name."""
    retained = []
    for toolkit in toolkits:
        functions = tuple(function for function in toolkit.functions if function.name != COMPLETE_GOAL_TOOL_NAME)
        if len(functions) == len(toolkit.functions):
            retained.append(toolkit)
        elif functions:
            retained.append(replace(toolkit, functions=functions))
    return (*retained, goal_toolkit())


def goal_mode_enrichment_item() -> EnrichmentItem:
    """Return the instructions added to this goal turn's prompt, including in minimal mode."""
    return EnrichmentItem(
        key=GOAL_MODE_METADATA_KEY,
        text=(
            f"Goal mode is active. Keep working until you achieve the goal. Call `{COMPLETE_GOAL_TOOL_NAME}` before your final response. "
            f"If you are blocked or need input, call `{COMPLETE_GOAL_TOOL_NAME}` and explain what you need in your response."
        ),
        cache_policy="volatile",
        minimal_required=True,
    )


def is_goal_mode_metadata(metadata: Mapping[str, Any] | None) -> bool:
    """Return whether the run metadata explicitly marks this as a goal turn."""
    return metadata is not None and metadata.get(GOAL_MODE_METADATA_KEY) is True


def with_goal_mode_metadata(metadata: dict[str, Any] | None, *, goal_mode: bool) -> dict[str, Any] | None:
    """Stamp a new attempt's active goal state without inheriting an earlier attempt's marker."""
    if goal_mode:
        return {**(metadata or {}), GOAL_MODE_METADATA_KEY: True}
    if metadata is not None and GOAL_MODE_METADATA_KEY in metadata:
        return {key: value for key, value in metadata.items() if key != GOAL_MODE_METADATA_KEY}
    return metadata


def is_goal_completed(record: AnyRunRecord, messages: Sequence[Message] | None = None) -> bool:
    """Read completion from the run's tools even after compaction removed their messages."""
    tools = record.tools or ()
    for tool in reversed(tools):
        if tool.is_error is True:
            return False
        if tool.tool_name == COMPLETE_GOAL_TOOL_NAME and tool.is_error is False:
            siblings = _goal_batch_siblings(record.messages if messages is None else messages, tool.tool_call_id)
            return not any(
                sibling.tool_call_id in siblings and (sibling.is_error is True or sibling.is_paused)
                for sibling in tools
            )
    return False


def _goal_batch_siblings(messages: Sequence[Message], call_id: str) -> set[str]:
    for message in reversed(messages):
        if message.role != "assistant" or message.from_history or not message.tool_calls:
            continue
        ids = {call["id"] for call in message.tool_calls if isinstance(call.get("id"), str)}
        if call_id in ids:
            return ids - {call_id}
    return set()


def goal_continuation_hook(goal_notice: str, pause_notice: str, *, steering: bool) -> AfterTextTurnHook:
    """Keep a prose-only goal turn going until it is complete or a newer message takes precedence."""

    async def after_text_turn(state: LoopState, turn: TurnCompleted) -> RequestDecision:
        if (
            not state.can_request
            or not state.has_tool_budget
            or turn.stop_reason not in (None, "end")
            or not turn.message.get_content_string().strip()
            or is_goal_completed(state.record, state.messages)
        ):
            return EndRun()
        decision = await ai_runtime.check_waiting_before_continuation(
            state.messages,
            notice_text=pause_notice,
            steering=steering,
        )
        if decision == "end":
            return EndRun()
        if decision == "continue":
            state.messages.append(
                Message(role="user", content=goal_notice, provider_data={GOAL_CONTINUATION_NOTICE_MARKER_KEY: True}),
            )
        return SendRequest()

    return after_text_turn
