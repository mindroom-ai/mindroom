"""Non-model conversation goal controls, executed under the ordinary command claim."""

from __future__ import annotations

from typing import TYPE_CHECKING

from mindroom.goals.state import MAX_OBJECTIVE
from mindroom.matrix.client_room_admin import room_admin_power_user
from mindroom.requester_identity import is_platform_administrator

if TYPE_CHECKING:
    from mindroom.commands.handler import CommandHandlerContext
    from mindroom.commands.parsing import Command

__all__ = ["handle_goal_command"]


async def handle_goal_command(  # noqa: C901, PLR0911 - each command returns a single status line
    context: CommandHandlerContext,
    command: Command,
    requester: str,
    sender: str,
    event_id: str,
) -> str:
    """Only the requester edits; admins may also halt or clear a conversation's goal."""
    store = context.goals
    assert store is not None
    target = context.stable_target
    goal = await store.get(target.room_id, target.resolved_thread_id)
    if goal is None:
        return "No goal here. Use /goal <task> to start one."
    action = command.args["action"]
    if action == "status":
        result = f" ({goal.outcome})" if goal.outcome else ""
        reason = f"\nReason: {goal.reason}" if goal.reason else ""
        last = f" (last: {goal.last_wake_at})" if goal.last_wake_at else ""
        return (
            f"Goal: {goal.status}{result} — {goal.objective}\nOwner: {goal.owner_entity}; requester: {goal.requester_id}"
            f"\nAutomatic wakes: {goal.auto_wake_count}/{context.config.defaults.max_automatic_wakes}{last}{reason}"
        )
    if goal.requester_id != requester:
        if action == "edit":
            return "Only the requester can edit this goal."
        if (
            not is_platform_administrator(requester, context.config, context.runtime_paths)
            and await room_admin_power_user(
                context.client,
                target.room_id,
                (requester, sender),
            )
            is None
        ):
            return "Only the requester or an admin can halt or clear this goal."
    changed = "Goal changed. Check /goal."
    if action == "clear":
        return "Goal cleared." if await store.clear(goal) else changed
    if goal.status == "completed":
        return "This goal is already completed."
    if action == "edit":
        text = command.args["objective"]
        if len(text) > MAX_OBJECTIVE:
            return f"Goal objectives are limited to {MAX_OBJECTIVE} characters."
        return "Goal updated." if await store.change(goal, "edit", text) else changed
    if goal.status == "paused":
        return "Goal already paused."
    if action == "stop":
        # The reply transaction pauses the goal too. An idle wait can outlive its reply row.
        assert context.stop_goal_reply is not None
        await context.stop_goal_reply(goal.bound_reply_id, event_id)
        latest = await store.get(target.room_id, target.resolved_thread_id)
        if latest and latest.goal_id == goal.goal_id and latest.status == "paused":
            return "Goal stopped."
    reason = "stopped_by_user" if action == "stop" else "user_command"
    return "Goal paused. Use /goal resume to continue." if await store.change(goal, "pause", reason) else changed
