"""Matrix card actions and shutdown for the process-local approval runtime."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from mindroom.approval import manager as approval_manager
from mindroom.approval.manager import ApprovalActionResult
from mindroom.approval.tool_approval import clear_approval_script_cache

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

__all__ = [
    "MatrixApprovalAction",
    "handle_matrix_approval_action",
    "is_process_active_approval_card",
    "shutdown_approval_runtime",
]

# The terminal card edit carries the reason twice, and nio encrypts it as ASCII-escaped JSON that base64 grows by 4/3.
# Escaping turns one emoji into 12 bytes, so the reply is bounded by escaped size to keep the edit below the event limit.
_MAX_RESOLUTION_REASON_JSON_BYTES = 2000


@dataclass(frozen=True, slots=True)
class MatrixApprovalAction:
    """One Matrix approval action emitted by a reaction, reply, or custom event."""

    room_id: str
    sender_id: str
    card_event_id: str | None
    status: Literal["approved", "denied"] | None
    reason: str | None
    auto_approve_seconds: int | None = None
    action: Literal["revoke_auto_approval"] | None = None
    grant_id: str | None = None
    current_binding: str | None = None
    scheduled_scope: str | None = None


def is_process_active_approval_card(card_event_id: str) -> bool:
    """Return whether one approval card is being settled in this process."""
    manager = approval_manager.get_approval_store()
    return manager is not None and manager.has_active_in_memory_approval_card(card_event_id)


def _bounded_resolution_reason(reason: str) -> str:
    """Return the longest prefix whose ASCII-escaped JSON string body fits the reason budget."""
    escaped_bytes = 0
    for index, character in enumerate(reason):
        escaped_bytes += len(json.dumps(character)) - 2
        if escaped_bytes > _MAX_RESOLUTION_REASON_JSON_BYTES:
            return reason[:index]
    return reason


async def handle_matrix_approval_action(
    action: MatrixApprovalAction,
    *,
    authorize_responder: Callable[[str], bool],
    before_consume: Callable[[], Awaitable[None]] | None = None,
) -> ApprovalActionResult:
    """Resolve a durable continuation card anchored to its Matrix event."""
    manager = approval_manager.get_approval_store()
    if manager is None:
        return ApprovalActionResult(consumed=False)
    sanitized_reason = (
        _bounded_resolution_reason(action.reason.strip())
        if isinstance(action.reason, str) and action.reason.strip()
        else None
    )
    if action.card_event_id is None:
        return ApprovalActionResult(consumed=False)
    if (
        action.action == "revoke_auto_approval"
        and action.grant_id is not None
        and action.status is None
        and action.auto_approve_seconds is None
        and action.scheduled_scope is None
    ):
        return await manager.handle_grant_revocation(
            room_id=action.room_id,
            sender_id=action.sender_id,
            card_event_id=action.card_event_id,
            grant_id=action.grant_id,
            authorize_responder=authorize_responder,
            before_consume=before_consume,
        )
    if (
        action.status is None
        or action.action is not None
        or action.grant_id is not None
        or (action.scheduled_scope is not None and action.auto_approve_seconds is not None)
    ):
        return ApprovalActionResult(consumed=False)
    return await manager.handle_card_response(
        room_id=action.room_id,
        sender_id=action.sender_id,
        card_event_id=action.card_event_id,
        status=action.status,
        reason=sanitized_reason,
        before_consume=before_consume,
        authorize_responder=authorize_responder,
        auto_approve_seconds=action.auto_approve_seconds,
        current_binding=action.current_binding,
        scheduled_scope=action.scheduled_scope,
    )


async def shutdown_approval_runtime() -> None:
    """Stop approval transport work, drop runtime state, and clear script state."""
    try:
        await approval_manager.shutdown_approval_manager()
    finally:
        clear_approval_script_cache()
