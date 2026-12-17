"""Access tool approvals from a plugin, on behalf of the approval's own requester."""

from __future__ import annotations

import time
from copy import deepcopy
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

from mindroom.constants import ROUTER_AGENT_NAME
from mindroom.logging_config import get_logger
from mindroom.orchestration.plugin_actions import assert_not_in_tool_call, bind_plugin_runtime, get_plugin_runtime
from mindroom.reply_lifecycle import WriteStage
from mindroom.tool_approval_grants import AUTO_APPROVE_OPTIONS

if TYPE_CHECKING:
    import nio

    from mindroom.approval.manager import ApprovalManager
    from mindroom.event_journal.approval_cards import ApprovalCardView
    from mindroom.event_journal.views import ApprovalDeliveryView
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
_SENDER_UNAVAILABLE = "The agent that posted this approval is not running in its room"


class ToolApprovalDecisionRefusedError(PermissionError):
    """The decision was refused, and the approval is unchanged."""


@dataclass(frozen=True, slots=True)
class ToolApprovalDecisionResult:
    """What ``decide_tool_approval`` did with a decision it did not refuse."""

    status: ToolApprovalDecisionStatus


@dataclass(frozen=True, slots=True)
class _ApprovalSession:
    """The runtime and journal one plugin call is authorized against."""

    runtime: OrchestratorRuntime
    manager: ApprovalManager
    cards: ApprovalDeliveryView
    operation: str

    @classmethod
    def bound(cls, operation: str) -> _ApprovalSession:
        from mindroom.approval.manager import get_approval_store  # noqa: PLC0415 - keep plugin_api slim

        runtime = get_plugin_runtime()
        manager = get_approval_store()
        cards = manager.cards if manager is not None else None
        if runtime is None or not runtime.running or manager is None or cards is None:
            msg = f"Tool approvals cannot be {operation} until MindRoom has started"
            raise RuntimeError(msg)
        return cls(runtime, manager, cards, operation)

    def require_live(self) -> None:
        from mindroom.approval.manager import get_approval_store  # noqa: PLC0415 - keep plugin_api slim

        if (
            get_plugin_runtime() is not self.runtime
            or not self.runtime.running
            or get_approval_store() is not self.manager
            or self.manager.cards is not self.cards
        ):
            msg = f"Tool approvals cannot be {self.operation} after MindRoom has stopped"
            raise RuntimeError(msg)

    async def request_card(self, approval_id: str) -> ApprovalCardView | None:
        try:
            card = await self.cards.approvals.approval_card_for_delivery(delivery_id=approval_id)
        except (TypeError, ValueError, RecursionError):
            # The view itself decodes the stored payload. Do not propagate corrupt JSON or its exception context.
            pass
        else:
            self.require_live()
            if card is None or card.kind != "request" or card.card_event_id is None or card.approver_user_id is None:
                return None
            return card
        msg = "Could not read the stored approval card"
        raise RuntimeError(msg)

    def requester_id(self, acting_user_id: str) -> str:
        from mindroom.requester_identity import resolve_human_requester_alias  # noqa: PLC0415 - keep plugin_api slim

        return resolve_human_requester_alias(acting_user_id, self.runtime.config, self.runtime.runtime_paths)

    def sender_room(self, card: ApprovalCardView) -> tuple[nio.AsyncClient, nio.MatrixRoom]:
        bot = self.manager.transport.sender_bot(card.sender_principal_id, card.room_id)
        client = bot.client if bot is not None else None
        room = client.rooms.get(card.room_id) if client is not None else None
        if client is None or room is None:
            raise RuntimeError(_SENDER_UNAVAILABLE)
        return client, room

    def requester_is_joined(self, requester_id: str, members: set[str]) -> bool:
        from mindroom.requester_identity import equivalent_requester_ids  # noqa: PLC0415 - keep plugin_api slim

        requester_ids = equivalent_requester_ids(requester_id, self.runtime.config, self.runtime.runtime_paths)
        return not requester_ids.isdisjoint(members)


def bind_tool_approval_decisions(runtime: OrchestratorRuntime | None) -> None:
    """Bind or unbind the shared primary runtime for approval decisions."""
    bind_plugin_runtime(runtime)


async def decide_tool_approval(  # noqa: C901 - validate access, then classify the outcome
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
    from mindroom.approval.inbound import handle_tool_approval_action  # noqa: PLC0415 - keep plugin_api slim

    session = _ApprovalSession.bound("decided")
    runtime = session.runtime
    card = await session.request_card(approval_id)
    if card is None:
        return ToolApprovalDecisionResult("not_found")
    requester_id = session.requester_id(acting_user_id)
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
    client, room = session.sender_room(card)
    members = await _joined_members(client, card.room_id)
    if not session.requester_is_joined(requester_id, members):
        raise ToolApprovalDecisionRefusedError(_REQUESTER_CANNOT_DECIDE)

    async def require_live_runtime() -> None:
        # Shutdown unbinds plugin decisions before it releases the manager used by other work.
        session.require_live()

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
    session.require_live()
    assert card.card_event_id is not None
    if session.manager.has_active_in_memory_approval_card(card.card_event_id):
        return ToolApprovalDecisionResult("already_decided")
    updated = await session.request_card(approval_id)
    if updated is None or _card_is_done(updated):
        return ToolApprovalDecisionResult("already_decided")
    if auto_approve_minutes is not None and result.consumed:
        msg = "This approval can no longer start auto-approval"
        raise ToolApprovalDecisionRefusedError(msg)
    raise ToolApprovalDecisionRefusedError(_REQUESTER_CANNOT_DECIDE)


async def tool_approval_arguments(  # noqa: C901, PLR0911 - recheck access at each evidence boundary
    approval_id: str,
    *,
    acting_user_id: str,
) -> dict[str, Any] | None:
    """Read one pending card's complete reviewable arguments without making a decision.

    Returns ``None`` if there is no pending approval with reviewable arguments that the requester may access.
    Returns the same redacted evidence the card shows, not the stored tool call's unredacted arguments.
    Raises ``RuntimeError`` if called from a tool call, the approval runtime is unavailable, or evidence cannot be read.
    """
    assert_not_in_tool_call("tool_approval_arguments")
    _check_nonblank_string(approval_id, "approval_id")
    _check_nonblank_string(acting_user_id, "acting_user_id")
    from mindroom.approval.events import approval_argument_evidence  # noqa: PLC0415 - keep plugin_api slim

    session = _ApprovalSession.bound("read")
    card = await session.request_card(approval_id)
    if card is None or session.requester_id(acting_user_id) != card.approver_user_id:
        return None
    assert card.card_event_id is not None
    event_ref = (card.room_id, card.card_event_id)

    async def card_is_redacted() -> bool:
        redacted = await session.runtime.event_journal_store().redacted_event_ids((event_ref,))
        session.require_live()
        return event_ref in redacted

    responder = card.responder_entity_name if card.owner_kind == "reply" else card.invoking_agent
    if responder is None or not _arguments_pending(session, card) or await card_is_redacted():
        return None
    client, _room = session.sender_room(card)
    members = await _joined_members(client, card.room_id)
    session.require_live()
    if not _arguments_allowed(session, card, responder, acting_user_id, members):
        return None

    async def still_visible(members: set[str]) -> bool:
        # The journal and the sender can change while awaiting membership or argument evidence.
        if (
            await session.request_card(approval_id) != card
            or await card_is_redacted()
            or not _arguments_pending(session, card)
        ):
            return False
        current_client, _ = session.sender_room(card)
        if current_client is not client:
            raise RuntimeError(_SENDER_UNAVAILABLE)
        return _arguments_allowed(session, card, responder, acting_user_id, members)

    try:
        delivery = await session.cards.load_matrix_delivery(delivery_id=approval_id, stage=WriteStage.INITIAL)
    except (TypeError, ValueError, RecursionError):
        delivery = None
    session.require_live()
    if (
        delivery is None
        or delivery.payload is None
        or delivery.room_id != card.room_id
        or delivery.payload.get("approval_id") != approval_id
        or delivery.retired
        or delivery.permanently_failed
    ):
        return None
    evidence = approval_argument_evidence(delivery.payload)
    if evidence is None or not await still_visible(members):
        return None
    if isinstance(evidence, dict):
        return deepcopy(evidence)
    arguments = await evidence.read(client)
    session.require_live()
    members = await _joined_members(client, card.room_id)
    if not await still_visible(members):
        return None
    if arguments is None:
        msg = "Could not read the full arguments for this approval"
        raise RuntimeError(msg)
    return arguments


def _arguments_pending(session: _ApprovalSession, card: ApprovalCardView) -> bool:
    assert card.card_event_id is not None
    return (
        card.current
        and card.approvable
        and card.owner_kind is not None
        and card.expires_at_ns is not None
        and not _card_is_done(card)
        and not session.manager.has_active_in_memory_approval_card(card.card_event_id)
    )


def _arguments_allowed(
    session: _ApprovalSession,
    card: ApprovalCardView,
    responder: str,
    acting_user_id: str,
    members: set[str],
) -> bool:
    from mindroom.authorization import is_sender_allowed_for_responder  # noqa: PLC0415 - keep plugin_api slim

    requester = session.requester_id(acting_user_id)
    config = session.runtime.config
    return (
        requester == card.approver_user_id
        and (responder == ROUTER_AGENT_NAME or responder in config.agents or responder in config.teams)
        and session.requester_is_joined(requester, members)
        and is_sender_allowed_for_responder(
            requester,
            responder,
            card.room_id,
            config,
            session.runtime.runtime_paths,
            session.runtime.agent_reply_memberships,
            require_resolved_membership=True,
        )
    )


async def _joined_members(client: nio.AsyncClient, room_id: str) -> set[str]:
    import nio  # noqa: PLC0415

    from mindroom.matrix.joined_members import read_joined_members  # noqa: PLC0415

    msg = "Could not verify room membership for this approval"
    try:
        members = await read_joined_members(client, room_id)
    except Exception as exc:
        raise RuntimeError(msg) from exc
    if not isinstance(members, nio.JoinedMembersResponse) or members.room_id != room_id:
        raise RuntimeError(msg)
    return {member.user_id for member in members.members}


def _card_is_done(card: ApprovalCardView) -> bool:
    return card.retired or card.decided or (card.expires_at_ns is not None and card.expires_at_ns <= time.time_ns())


def _check_nonblank_string(value: str, name: str) -> None:
    if not isinstance(value, str):
        msg = f"{name} must be a str"
        raise TypeError(msg)
    if not value.strip():
        msg = f"{name} must not be blank"
        raise ValueError(msg)


def _check_request(*, approve: bool, auto_approve_minutes: int | None, reason: str | None) -> None:
    """Refuse a call from a tool, and a decision whose options contradict each other."""
    assert_not_in_tool_call("decide_tool_approval")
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
