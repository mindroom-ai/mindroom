"""Non-model conversation goal controls, executed under the ordinary command claim."""

from __future__ import annotations

from typing import TYPE_CHECKING

from mindroom.event_journal.identity import journal_principal_id
from mindroom.event_journal.replies import AppliedTransition, halt_goal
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
    """Pause or clear the selected revision together with the Stop on its reply."""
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
        principal = journal_principal_id(context.agent_name, context.client.user_id)
        visible = await store.can_show(goal, principal)
        objective = goal.objective if visible else "Objective hidden from this bot; check with the goal owner."
        owner = context.agent_name == goal.owner_entity
        reason = f"\nReason: {goal.reason}" if owner and goal.reason else ""
        last = f" (last: {goal.last_wake_at})" if goal.last_wake_at else ""
        status = "waiting for requester reply" if goal.waiting_for_requester else goal.status
        return (
            f"Goal: {status}{result} — {objective}\nOwner: {goal.owner_entity}; requester: {goal.requester_id}"
            f"\nAutomatic wakes: {goal.auto_wake_count}/{context.config.defaults.max_automatic_wakes}{last}{reason}"
        )
    if (
        goal.requester_id != requester
        and not is_platform_administrator(requester, context.config, context.runtime_paths)
        and await room_admin_power_user(context.client, target.room_id, (requester, sender)) is None
    ):
        return "Only the requester or an admin can halt or clear this goal."
    if action == "pause" and goal.status == "completed":
        return "Goal already completed."
    assert context.receipt_order is not None
    stopped = await halt_goal(store, goal, clear=action == "clear", receipt_order=context.receipt_order)
    if not stopped:
        return "Goal changed. Check /goal."
    if isinstance(stopped, AppliedTransition) and context.after_goal_stop is not None:
        await context.after_goal_stop(goal.owner_entity, stopped)
    return "Goal cleared." if action == "clear" else "Goal paused. Use /goal resume to continue."
