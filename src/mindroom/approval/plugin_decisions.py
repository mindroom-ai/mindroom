"""Apply a tool-approval decision from a plugin, on behalf of the approval's own requester."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from mindroom.logging_config import get_logger
from mindroom.tool_system.runtime_context import get_tool_runtime_context

if TYPE_CHECKING:
    from mindroom.runtime_protocols import OrchestratorRuntime

logger = get_logger(__name__)

type ToolApprovalDecisionStatus = Literal["decided", "already_decided", "not_found"]

_AUTO_APPROVE_MINUTES = (5, 10, 30)
_RUNTIME: OrchestratorRuntime | None = None


class ToolApprovalDecisionRefusedError(PermissionError):
    """The decision was refused, and the approval is unchanged."""


@dataclass(frozen=True, slots=True)
class ToolApprovalDecisionResult:
    """What ``decide_tool_approval`` did with a decision it did not refuse."""

    status: ToolApprovalDecisionStatus


def bind_tool_approval_decisions(runtime: OrchestratorRuntime | None) -> None:
    """Bind the runtime whose approvals ``decide_tool_approval`` decides, or unbind it with ``None``."""
    global _RUNTIME
    _RUNTIME = runtime


async def decide_tool_approval(
    approval_id: str,
    *,
    acting_user_id: str,
    approve: bool,
    auto_approve_minutes: int | None = None,
    reason: str | None = None,
) -> ToolApprovalDecisionResult:
    """Approve or deny one pending approval as ``acting_user_id``, exactly as their answer on its card would.

    Only the approval's requester may decide it.
    ``auto_approve_minutes`` (5, 10, or 30) approves with auto-approval for that long, which only a card offering it
    allows, and ``reason`` is recorded with a denial.
    Raises ``ToolApprovalDecisionRefusedError`` when the decision is refused and ``RuntimeError`` when MindRoom cannot
    decide approvals now or the call comes from inside a tool call.
    """
    _check_request(approve=approve, auto_approve_minutes=auto_approve_minutes, reason=reason)
    # Imported here so plugin_api stays free of the Matrix client at import.
    from mindroom.approval.inbound import handle_tool_approval_action  # noqa: PLC0415
    from mindroom.approval.manager import get_approval_store  # noqa: PLC0415
    from mindroom.requester_identity import resolve_human_requester_alias  # noqa: PLC0415

    runtime = _RUNTIME
    manager = get_approval_store()
    if runtime is None or manager is None or manager.cards is None:
        msg = "Tool approvals cannot be decided until MindRoom has started"
        raise RuntimeError(msg)
    card = await manager.cards.approvals.approval_card_for_delivery(delivery_id=approval_id)
    if card is None or card.kind != "request" or card.card_event_id is None:
        return ToolApprovalDecisionResult("not_found")
    if card.retired or card.decided or (card.expires_at_ns is not None and card.expires_at_ns <= time.time_ns()):
        return ToolApprovalDecisionResult("already_decided")
    requester_id = resolve_human_requester_alias(acting_user_id, runtime.config, runtime.runtime_paths)
    if requester_id != card.approver_user_id:
        msg = "Only the person who asked for this approval may decide it"
        raise ToolApprovalDecisionRefusedError(msg)
    if auto_approve_minutes is not None and not (card.offers_timed_approval and card.approvable):
        msg = "This approval does not offer auto-approval"
        raise ToolApprovalDecisionRefusedError(msg)
    bot = manager.transport.sender_bot(card.sender_principal_id, card.room_id)
    room = None if bot is None or bot.client is None else bot.client.rooms.get(card.room_id)
    if room is None:
        msg = "The agent that posted this approval is not running in its room"
        raise RuntimeError(msg)
    handled = await handle_tool_approval_action(
        room=room,
        sender_id=acting_user_id,
        config=runtime.config,
        runtime_paths=runtime.runtime_paths,
        orchestrator=runtime,
        logger=logger,
        approval_event_id=card.card_event_id,
        status="approved" if approve else "denied",
        reason=reason,
        membership_index=runtime.agent_reply_memberships,
        auto_approve_seconds=None if auto_approve_minutes is None else auto_approve_minutes * 60,
    )
    if not handled:
        msg = "The requester can no longer decide this approval in its room"
        raise ToolApprovalDecisionRefusedError(msg)
    return ToolApprovalDecisionResult("decided")


def _check_request(*, approve: bool, auto_approve_minutes: int | None, reason: str | None) -> None:
    """Refuse a call from a tool, and a decision whose options contradict each other."""
    if get_tool_runtime_context() is not None:
        msg = "decide_tool_approval() cannot be called from a tool call"
        raise RuntimeError(msg)
    if auto_approve_minutes is not None and (not approve or auto_approve_minutes not in _AUTO_APPROVE_MINUTES):
        msg = "auto_approve_minutes must be 5, 10, or 30, and only with approve=True"
        raise ValueError(msg)
    if approve and reason is not None:
        msg = "reason is recorded only with a denial"
        raise ValueError(msg)
