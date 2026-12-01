"""Inbound Matrix approval handling — parse responses and resolve approvals."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from mindroom.approval.tool_approval import (
    ApprovalActionResult,
    MatrixApprovalAction,
    handle_matrix_approval_action,
)
from mindroom.authorization import is_sender_allowed_for_responder
from mindroom.matrix.event_info import EventInfo
from mindroom.matrix.visible_body import strip_matrix_rich_reply_fallback
from mindroom.requester_identity import resolve_human_requester_alias
from mindroom.tool_approval_grants import SCHEDULED_SCOPE_OPTIONS, approval_binding, valid_auto_approve_seconds

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    import nio
    import structlog

    from mindroom.agent_reply_membership import AgentReplyMembershipIndex
    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.runtime_protocols import OrchestratorRuntime, SupportsConfigOrchestrator

__all__ = [
    "ApprovalResponsePayload",
    "handle_tool_approval_action",
    "handle_tool_approval_action_result",
    "handle_tool_approval_response_event",
    "maybe_handle_tool_approval_reply",
    "parse_approval_response_event",
]


@dataclass(frozen=True, slots=True)
class ApprovalResponsePayload:
    """Decoded fields from one custom Matrix approval response event."""

    card_event_id: str | None
    status: Literal["approved", "denied"] | None
    reason: str | None
    auto_approve_seconds: int | None = None
    action: Literal["revoke_auto_approval"] | None = None
    grant_id: str | None = None
    scheduled_scope: str | None = None


def parse_approval_response_event(event: nio.UnknownEvent) -> ApprovalResponsePayload:
    """Parse one custom approval response event into a structured payload."""
    content = event.source.get("content", {})
    if not isinstance(content, dict):
        return ApprovalResponsePayload(card_event_id=None, status=None, reason=None)

    card_event_id = EventInfo.from_event(event.source).reply_to_event_id

    raw_status = content.get("status")
    status: Literal["approved", "denied"] | None = None
    if raw_status in ("approved", "denied"):
        status = raw_status

    raw_action = content.get("action")
    raw_seconds = content.get("auto_approve_seconds")
    grant_id = content.get("grant_id")
    if "action" in content:
        if (
            raw_action == "revoke_auto_approval"
            and isinstance(grant_id, str)
            and grant_id
            and "status" not in content
            and "auto_approve_seconds" not in content
            and "scheduled_scope" not in content
        ):
            return ApprovalResponsePayload(card_event_id, None, None, action="revoke_auto_approval", grant_id=grant_id)
        return ApprovalResponsePayload(card_event_id, None, None)
    raw_scope = content.get("scheduled_scope")
    if (
        "grant_id" in content
        or ("auto_approve_seconds" in content and (status != "approved" or not valid_auto_approve_seconds(raw_seconds)))
        or (
            "scheduled_scope" in content
            and (status != "approved" or raw_scope not in SCHEDULED_SCOPE_OPTIONS or "auto_approve_seconds" in content)
        )
    ):
        return ApprovalResponsePayload(card_event_id, None, None)
    raw_reason = content.get("reason")
    if not isinstance(raw_reason, str) or not raw_reason.strip():
        raw_reason = content.get("denial_reason")
    reason = raw_reason.strip() if isinstance(raw_reason, str) and raw_reason.strip() else None
    return ApprovalResponsePayload(
        card_event_id=card_event_id,
        status=status,
        reason=reason,
        auto_approve_seconds=raw_seconds if isinstance(raw_seconds, int) else None,
        scheduled_scope=raw_scope if isinstance(raw_scope, str) else None,
    )


async def handle_tool_approval_action(
    *,
    room: nio.MatrixRoom,
    sender_id: str,
    config: Config,
    runtime_paths: RuntimePaths,
    orchestrator: OrchestratorRuntime | None,
    logger: structlog.stdlib.BoundLogger,
    approval_event_id: str | None,
    status: Literal["approved", "denied"] | None,
    reason: str | None,
    before_consume: Callable[[], Awaitable[None]] | None = None,
    membership_index: AgentReplyMembershipIndex,
    auto_approve_seconds: int | None = None,
    action: Literal["revoke_auto_approval"] | None = None,
    grant_id: str | None = None,
    scheduled_scope: str | None = None,
) -> bool:
    """Return whether the inbound approval action was consumed."""
    result = await handle_tool_approval_action_result(
        room=room,
        sender_id=sender_id,
        config=config,
        runtime_paths=runtime_paths,
        orchestrator=orchestrator,
        logger=logger,
        approval_event_id=approval_event_id,
        status=status,
        reason=reason,
        before_consume=before_consume,
        membership_index=membership_index,
        auto_approve_seconds=auto_approve_seconds,
        action=action,
        grant_id=grant_id,
        scheduled_scope=scheduled_scope,
    )
    return result.consumed


async def handle_tool_approval_action_result(
    *,
    room: nio.MatrixRoom,
    sender_id: str,
    config: Config,
    runtime_paths: RuntimePaths,
    orchestrator: OrchestratorRuntime | None,
    logger: structlog.stdlib.BoundLogger,
    approval_event_id: str | None,
    status: Literal["approved", "denied"] | None,
    reason: str | None,
    before_consume: Callable[[], Awaitable[None]] | None = None,
    membership_index: AgentReplyMembershipIndex,
    auto_approve_seconds: int | None = None,
    action: Literal["revoke_auto_approval"] | None = None,
    grant_id: str | None = None,
    scheduled_scope: str | None = None,
) -> ApprovalActionResult:
    """Resolve one approval action only when the sender still has access."""
    if approval_event_id is None:
        return ApprovalActionResult(consumed=False)
    requester_id = resolve_human_requester_alias(sender_id, config, runtime_paths)

    def authorize_responder(entity_name: str) -> bool:
        allowed = is_sender_allowed_for_responder(
            requester_id,
            entity_name,
            room.room_id,
            config,
            runtime_paths,
            membership_index,
            require_resolved_membership=True,
        )
        if not allowed:
            logger.debug(
                "ignoring_tool_approval_action_from_unauthorized_sender",
                user_id=requester_id,
                transport_sender_id=sender_id,
                entity_name=entity_name,
            )
        return allowed

    matrix_action = MatrixApprovalAction(
        room_id=room.room_id,
        sender_id=requester_id,
        card_event_id=approval_event_id,
        status=status,
        reason=reason,
        auto_approve_seconds=auto_approve_seconds,
        action=action,
        grant_id=grant_id,
        current_binding=approval_binding(config) if auto_approve_seconds is not None else None,
        scheduled_scope=scheduled_scope,
    )
    result = await handle_matrix_approval_action(
        matrix_action,
        before_consume=before_consume,
        authorize_responder=authorize_responder,
    )
    if result.error_reason is not None and orchestrator is not None:
        await orchestrator.send_approval_notice(
            room_id=room.room_id,
            approval_event_id=approval_event_id,
            thread_id=result.thread_id,
            reason=result.error_reason,
        )
    return result


async def handle_tool_approval_response_event(
    room: nio.MatrixRoom,
    event: nio.UnknownEvent,
    *,
    runtime: SupportsConfigOrchestrator,
    runtime_paths: RuntimePaths,
    logger: structlog.stdlib.BoundLogger,
) -> None:
    """Resolve one approval response a client sent as a custom event, under the live config."""
    raw_sender_id = event.source.get("sender")
    if not isinstance(raw_sender_id, str) or not raw_sender_id:
        logger.debug("ignoring_tool_approval_response_without_sender")
        return
    payload = parse_approval_response_event(event)
    if payload.status is None and payload.action is None:
        return
    await handle_tool_approval_action(
        room=room,
        sender_id=raw_sender_id,
        config=runtime.config,
        runtime_paths=runtime_paths,
        orchestrator=runtime.orchestrator,
        logger=logger,
        approval_event_id=payload.card_event_id,
        status=payload.status,
        reason=payload.reason,
        auto_approve_seconds=payload.auto_approve_seconds,
        action=payload.action,
        grant_id=payload.grant_id,
        scheduled_scope=payload.scheduled_scope,
        membership_index=runtime.agent_reply_memberships,
    )


async def maybe_handle_tool_approval_reply(
    *,
    room: nio.MatrixRoom,
    event: nio.RoomMessageFormatted,
    config: Config,
    runtime_paths: RuntimePaths,
    orchestrator: OrchestratorRuntime | None,
    logger: structlog.stdlib.BoundLogger,
    before_consume: Callable[[], Awaitable[None]] | None = None,
    membership_index: AgentReplyMembershipIndex,
) -> bool:
    """Deny live approvals or expire detached approval cards targeted by replies."""
    event_info = EventInfo.from_event(event.source)
    reply_to_event_id = event_info.reply_to_event_id
    if reply_to_event_id is None:
        return False
    content = event.source.get("content")
    relates_to = content.get("m.relates_to") if isinstance(content, dict) else None
    if event_info.is_thread and isinstance(relates_to, dict) and relates_to.get("is_falling_back") is True:
        return False
    return await handle_tool_approval_action(
        room=room,
        sender_id=event.sender,
        config=config,
        runtime_paths=runtime_paths,
        orchestrator=orchestrator,
        logger=logger,
        approval_event_id=reply_to_event_id,
        status="denied",
        reason=strip_matrix_rich_reply_fallback(event.body),
        before_consume=before_consume,
        membership_index=membership_index,
    )
