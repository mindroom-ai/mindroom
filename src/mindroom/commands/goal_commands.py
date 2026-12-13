"""Non-model conversation goal controls, executed under the ordinary command claim."""

from __future__ import annotations

from typing import TYPE_CHECKING

from mindroom.matrix.client_room_admin import room_admin_power_user
from mindroom.requester_identity import is_platform_administrator

if TYPE_CHECKING:
    from mindroom.commands.handler import CommandHandlerContext
    from mindroom.commands.parsing import Command

__all__ = ["handle_goal_command"]


async def handle_goal_command(  # noqa: PLR0911 - each command returns a single status line
    context: CommandHandlerContext,
    command: Command,
    requester: str,
    sender: str,
) -> str:
    """Pause or clear the selected revision before stopping its reply, so Stop cannot race the command."""
    action = command.args["action"]
    if action not in {"status", "pause", "clear"}:
        return "Usage: /goal, /goal <task>, /goal pause, /goal resume or /goal clear."
    store = context.goals
    assert store is not None
    target = context.stable_target
    goal = await store.get(target.room_id, target.resolved_thread_id)
    if goal is None:
        return "No goal here. Use /goal <task> to start one."
    if action == "status":
        result = f" ({goal.outcome})" if goal.outcome else ""
        reason = f"\nReason: {goal.reason}" if goal.reason else ""
        last = f" (last: {goal.last_wake_at})" if goal.last_wake_at else ""
        return (
            f"Goal: {goal.status}{result} — {goal.objective}\nOwner: {goal.owner_entity}; requester: {goal.requester_id}"
            f"\nAutomatic wakes: {goal.auto_wake_count}/{context.config.defaults.max_automatic_wakes}{last}{reason}"
        )
    if (
        goal.requester_id != requester
        and not is_platform_administrator(requester, context.config, context.runtime_paths)
        and await room_admin_power_user(context.client, target.room_id, (requester, sender)) is None
    ):
        return "Only the requester or an admin can halt or clear this goal."
    if action == "clear":
        changed = await store.clear(goal)
        result = "Goal cleared."
    elif goal.status == "completed":
        return "Goal already completed."
    else:
        changed = goal.status == "paused" or await store.change(goal, "pause", "user_paused") is not None
        result = "Goal paused. Use /goal resume to continue."
    if not changed:
        return "Goal changed. Check /goal."
    if goal.status != "completed" and goal.bound_reply_id:
        assert context.stop_goal_reply is not None
        await context.stop_goal_reply(goal.owner_entity, goal.bound_reply_id)
    return result
