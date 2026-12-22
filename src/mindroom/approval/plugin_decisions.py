"""Apply a tool-approval decision from a plugin, on behalf of the approval's own requester."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

from mindroom.logging_config import get_logger
from mindroom.matrix.media import decrypt_media_bytes, download_mxc_bytes
from mindroom.tool_approval_grants import AUTO_APPROVE_OPTIONS
from mindroom.tool_system.context_scope import current_tool_call, get_tool_runtime_context

if TYPE_CHECKING:
    import nio

    from mindroom.event_journal.approval_cards import ApprovalCardView
    from mindroom.runtime_protocols import OrchestratorRuntime

__all__ = [
    "ToolApprovalDecisionRefusedError",
    "ToolApprovalDecisionResult",
    "ToolApprovalDecisionStatus",
    "bind_tool_approval_decisions",
    "decide_tool_approval",
    "tool_approval_arguments",
]

logger = get_logger(__name__)

type ToolApprovalDecisionStatus = Literal["decided", "already_decided", "not_found"]

_AUTO_APPROVE_MINUTES = tuple(seconds // 60 for seconds in AUTO_APPROVE_OPTIONS)
_REQUESTER_CANNOT_DECIDE = "The requester can no longer decide this approval in its room"
_STOPPED_MESSAGE = "Tool approvals cannot be decided after MindRoom has stopped"
_MAX_CARD_ARGUMENTS_BYTES = 2 * 1024 * 1024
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


async def decide_tool_approval(  # noqa: C901, PLR0912, PLR0915 - validate access, then classify the outcome
    approval_id: str,
    *,
    acting_user_id: str,
    approve: bool,
    auto_approve_minutes: int | None = None,
    reason: str | None = None,
) -> ToolApprovalDecisionResult:
    """Approve or deny one pending approval as ``acting_user_id``, exactly as their answer on its card would.

    Only the approval's requester may decide it, while joined to its room and allowed to use its agent there.
    ``auto_approve_minutes`` (5, 10, or 30) approves with auto-approval for that long, which only a card offering it
    allows, and ``reason`` is recorded with a denial.
    Raises ``ToolApprovalDecisionRefusedError`` when the decision is refused and ``RuntimeError`` when MindRoom cannot
    decide approvals now or the call comes from inside a tool call.
    """
    _check_request(approve=approve, auto_approve_minutes=auto_approve_minutes, reason=reason)
    # Imported here so plugin_api stays free of the Matrix client at import.
    import nio  # noqa: PLC0415

    from mindroom.approval.inbound import handle_tool_approval_action  # noqa: PLC0415
    from mindroom.approval.manager import get_approval_store  # noqa: PLC0415
    from mindroom.matrix.joined_members import read_joined_members  # noqa: PLC0415
    from mindroom.requester_identity import equivalent_requester_ids, resolve_human_requester_alias  # noqa: PLC0415

    runtime = _RUNTIME
    manager = get_approval_store()
    if runtime is None or manager is None or manager.cards is None:
        msg = "Tool approvals cannot be decided until MindRoom has started"
        raise RuntimeError(msg)
    card = await manager.cards.approvals.approval_card_for_delivery(delivery_id=approval_id)
    if card is None or card.kind != "request" or card.card_event_id is None or card.approver_user_id is None:
        return ToolApprovalDecisionResult("not_found")
    requester_id = resolve_human_requester_alias(acting_user_id, runtime.config, runtime.runtime_paths)
    if requester_id != card.approver_user_id:
        msg = "Only the person who asked for this approval may decide it"
        raise ToolApprovalDecisionRefusedError(msg)
    if _card_is_done(card):
        return ToolApprovalDecisionResult("already_decided")
    if approve and not card.approvable:
        msg = "This approval cannot be approved because its full arguments could not be shown"
        raise ToolApprovalDecisionRefusedError(msg)
    if auto_approve_minutes is not None and not card.offers_timed_approval:
        msg = "This approval does not offer auto-approval"
        raise ToolApprovalDecisionRefusedError(msg)
    bot = manager.transport.sender_bot(card.sender_principal_id, card.room_id)
    client = bot.client if bot is not None else None
    room = client.rooms.get(card.room_id) if client is not None else None
    if client is None or room is None:
        msg = "The agent that posted this approval is not running in its room"
        raise RuntimeError(msg)
    membership_unavailable = "Could not verify room membership for this approval"
    try:
        members = await read_joined_members(client, card.room_id)
    except Exception as exc:
        raise RuntimeError(membership_unavailable) from exc
    if not isinstance(members, nio.JoinedMembersResponse):
        raise RuntimeError(membership_unavailable)  # noqa: TRY004 - homeserver lookup failed, not a caller type error
    requester_ids = equivalent_requester_ids(requester_id, runtime.config, runtime.runtime_paths)
    if requester_ids.isdisjoint(member.user_id for member in members.members):
        raise ToolApprovalDecisionRefusedError(_REQUESTER_CANNOT_DECIDE)

    async def require_live_runtime() -> None:
        # Shutdown unbinds plugin decisions before it releases the manager used by other work.
        if _RUNTIME is not runtime or get_approval_store() is not manager or manager.cards is None:
            raise RuntimeError(_STOPPED_MESSAGE)

    requested_status: Literal["approved", "denied"] = "approved" if approve else "denied"
    result = await handle_tool_approval_action(
        room=room,
        sender_id=acting_user_id,
        config=runtime.config,
        runtime_paths=runtime.runtime_paths,
        orchestrator=runtime,
        logger=logger,
        approval_event_id=card.card_event_id,
        status=requested_status,
        reason=reason,
        before_consume=require_live_runtime,
        membership_index=runtime.agent_reply_memberships,
        auto_approve_seconds=None if auto_approve_minutes is None else auto_approve_minutes * 60,
    )
    if result.recorded_status == requested_status:
        return ToolApprovalDecisionResult("decided")
    if result.recorded_status == "expired":
        return ToolApprovalDecisionResult("already_decided")
    current_manager = get_approval_store()
    if _RUNTIME is None or current_manager is not manager or current_manager.cards is None:
        raise RuntimeError(_STOPPED_MESSAGE)
    if manager.has_active_in_memory_approval_card(card.card_event_id):
        return ToolApprovalDecisionResult("already_decided")
    updated = await current_manager.cards.approvals.approval_card_for_delivery(delivery_id=approval_id)
    if updated is None or _card_is_done(updated):
        return ToolApprovalDecisionResult("already_decided")
    if auto_approve_minutes is not None and result.consumed:
        msg = "This approval can no longer start auto-approval"
        raise ToolApprovalDecisionRefusedError(msg)
    raise ToolApprovalDecisionRefusedError(_REQUESTER_CANNOT_DECIDE)


async def tool_approval_arguments(approval_id: str, *, acting_user_id: str) -> dict[str, Any]:
    """Return the full arguments one pending approval's card shows its requester, for review before deciding.

    Only the approval's requester may read them.
    Raises ``ToolApprovalDecisionRefusedError`` for anyone else, ``LookupError`` for an unknown or finished approval,
    and ``RuntimeError`` when MindRoom cannot read the card now or the call comes from inside a tool call.
    """
    if get_tool_runtime_context() is not None or current_tool_call() is not None:
        msg = "tool_approval_arguments() cannot be called from a tool call"
        raise RuntimeError(msg)
    import nio  # noqa: PLC0415 - keeps the Matrix client off plugin_api import

    from mindroom.approval.manager import get_approval_store  # noqa: PLC0415
    from mindroom.requester_identity import resolve_human_requester_alias  # noqa: PLC0415

    runtime = _RUNTIME
    manager = get_approval_store()
    if runtime is None or manager is None or manager.cards is None:
        msg = "Tool approvals cannot be read until MindRoom has started"
        raise RuntimeError(msg)
    card = await manager.cards.approvals.approval_card_for_delivery(delivery_id=approval_id)
    if card is None or card.kind != "request" or card.card_event_id is None or card.approver_user_id is None:
        msg = "No such pending approval"
        raise LookupError(msg)
    if resolve_human_requester_alias(acting_user_id, runtime.config, runtime.runtime_paths) != card.approver_user_id:
        msg = "Only the person who asked for this approval may read its arguments"
        raise ToolApprovalDecisionRefusedError(msg)
    if _card_is_done(card):
        msg = "This approval is already decided"
        raise LookupError(msg)
    bot = manager.transport.sender_bot(card.sender_principal_id, card.room_id)
    client = bot.client if bot is not None else None
    if client is None:
        msg = "The agent that posted this approval is not running in its room"
        raise RuntimeError(msg)
    response = await client.room_get_event(card.room_id, card.card_event_id)
    if not isinstance(response, nio.RoomGetEventResponse):
        msg = "The approval card could not be read"
        raise RuntimeError(msg)  # noqa: TRY004 - homeserver lookup failed, not a caller type error
    return await _card_arguments(client, response.event.source.get("content") or {})


async def _card_arguments(client: nio.AsyncClient, content: dict[str, Any]) -> dict[str, Any]:
    """The complete arguments a card carries: inline, in its encrypted file, or its untruncated preview."""
    unreadable = "The approval card's full arguments could not be read"
    full = content.get("full_arguments")
    if isinstance(full, dict):
        return full
    file_info = content.get("full_arguments_file")
    if isinstance(file_info, dict) and isinstance(file_info.get("url"), str):
        loaded = await _encrypted_json(client, file_info)
        if not isinstance(loaded, dict):
            raise RuntimeError(unreadable)  # noqa: TRY004 - a damaged card, not a caller type error
        return loaded
    arguments = content.get("arguments")
    if not content.get("arguments_truncated") and isinstance(arguments, dict):
        return arguments
    raise RuntimeError(unreadable)


async def _encrypted_json(client: nio.AsyncClient, file_info: dict[str, Any]) -> object:
    """The JSON in one encrypted Matrix file, or None when it cannot be fetched, decrypted, or parsed."""
    body = await download_mxc_bytes(client, file_info["url"], max_bytes=_MAX_CARD_ARGUMENTS_BYTES)
    if body is None:
        return None
    try:
        plain = decrypt_media_bytes(
            body,
            key=file_info["key"]["k"],
            sha256=file_info["hashes"]["sha256"],
            iv=file_info["iv"],
        )
        return json.loads(plain)
    except Exception:
        return None


def _card_is_done(card: ApprovalCardView) -> bool:
    return card.retired or card.decided or (card.expires_at_ns is not None and card.expires_at_ns <= time.time_ns())


def _check_request(*, approve: bool, auto_approve_minutes: int | None, reason: str | None) -> None:
    """Refuse a call from a tool, and a decision whose options contradict each other."""
    if get_tool_runtime_context() is not None or current_tool_call() is not None:
        msg = "decide_tool_approval() cannot be called from a tool call"
        raise RuntimeError(msg)
    if type(approve) is not bool:
        msg = "approve must be a bool"
        raise TypeError(msg)
    if auto_approve_minutes is not None and (
        not approve or type(auto_approve_minutes) is not int or auto_approve_minutes not in _AUTO_APPROVE_MINUTES
    ):
        msg = "auto_approve_minutes must be 5, 10, or 30, and only with approve=True"
        raise ValueError(msg)
    if reason is not None and not isinstance(reason, str):
        msg = "reason must be a str or None"
        raise TypeError(msg)
    if approve and reason is not None:
        msg = "reason is recorded only with a denial"
        raise ValueError(msg)
