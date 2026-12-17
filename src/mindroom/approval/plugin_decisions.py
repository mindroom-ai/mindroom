"""Access tool approvals from a plugin, on behalf of the approval's own requester."""

from __future__ import annotations

import time
from copy import deepcopy
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

from mindroom.constants import ROUTER_AGENT_NAME
from mindroom.logging_config import get_logger
from mindroom.reply_lifecycle import WriteStage
from mindroom.tool_approval_grants import AUTO_APPROVE_OPTIONS
from mindroom.tool_system.plugin_actions import assert_not_in_tool_call, get_plugin_runtime, plugin_runtime_is_current

if TYPE_CHECKING:
    import nio

    from mindroom.approval.manager import ApprovalManager
    from mindroom.event_journal.approval_cards import ApprovalCardView
    from mindroom.event_journal.models import MatrixDelivery
    from mindroom.event_journal.views import ApprovalDeliveryView
    from mindroom.runtime_protocols import OrchestratorRuntime

__all__ = [
    "ToolApprovalDecisionRefusedError",
    "ToolApprovalDecisionResult",
    "ToolApprovalDecisionStatus",
    "decide_tool_approval",
    "tool_approval_arguments",
]

logger = get_logger(__name__)

type ToolApprovalDecisionStatus = Literal["decided", "already_decided", "not_found"]

_CARD_DECODE_ERRORS = (TypeError, ValueError, RecursionError)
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
        return cls(runtime, manager, operation)

    def require_live(self) -> ApprovalDeliveryView:
        from mindroom.approval.manager import get_approval_store  # noqa: PLC0415 - keep plugin_api slim

        if (
            not plugin_runtime_is_current(self.runtime)
            or get_approval_store() is not self.manager
            or (cards := self.manager.cards) is None
        ):
            msg = f"Tool approvals cannot be {self.operation} after MindRoom has stopped"
            raise RuntimeError(msg)
        return cards

    async def request_card(self, approval_id: str) -> ApprovalCardView | None:
        try:
            card = await self.require_live().approvals.approval_card_for_delivery(delivery_id=approval_id)
        except _CARD_DECODE_ERRORS:
            # The view itself decodes the stored payload. Do not propagate corrupt JSON or its exception context.
            pass
        else:
            self.require_live()
            if card is None or card.kind != "request" or card.card_event_id is None or card.approver_user_id is None:
                return None
            return card
        msg = "Could not read the stored approval card"
        raise RuntimeError(msg)

    async def argument_delivery(self, card: ApprovalCardView) -> MatrixDelivery | None:
        try:
            delivery = await self.require_live().load_matrix_delivery(
                delivery_id=card.delivery_id,
                stage=WriteStage.INITIAL,
            )
        except _CARD_DECODE_ERRORS:
            delivery = None
        self.require_live()
        if delivery is None or delivery.room_id != card.room_id or delivery.retired or delivery.permanently_failed:
            return None
        return delivery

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

    def requester_ids(self, requester_id: str) -> set[str]:
        from mindroom.requester_identity import equivalent_requester_ids  # noqa: PLC0415 - keep plugin_api slim

        return equivalent_requester_ids(requester_id, self.runtime.config, self.runtime.runtime_paths)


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
    if session.requester_ids(requester_id).isdisjoint(members):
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
    requester_id = session.requester_id(acting_user_id)
    if card is None or requester_id != card.approver_user_id:
        return None
    assert card.card_event_id is not None
    responder = card.authorization_responder
    if responder is None or not card.current or not card.approvable:
        return None
    event_id = card.card_event_id

    def pending() -> bool:
        return not _card_is_done(card) and not session.manager.has_active_in_memory_approval_card(event_id)

    if not pending():
        return None
    delivery = await session.argument_delivery(card)
    if (
        delivery is None
        or delivery.acknowledged_event_id != event_id
        or (payload := delivery.payload) is None
        or payload.get("approval_id") != approval_id
    ):
        return None
    evidence = approval_argument_evidence(payload)
    if evidence is None:
        return None
    requester_ids = session.requester_ids(requester_id)
    client: nio.AsyncClient | None = None

    def arguments_allowed() -> bool:
        from mindroom.authorization import is_sender_allowed_for_responder  # noqa: PLC0415 - keep plugin_api slim

        requester = session.requester_id(acting_user_id)
        config = session.runtime.config
        return (
            requester == card.approver_user_id
            and (responder == ROUTER_AGENT_NAME or responder in config.agents or responder in config.teams)
            and session.requester_ids(requester) == requester_ids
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

    def pinned_client() -> nio.AsyncClient:
        current, _ = session.sender_room(card)
        if client is not None and current is not client:
            raise RuntimeError(_SENDER_UNAVAILABLE)
        return current

    async def prove_card(require_current_join: bool) -> bool:
        nonlocal client
        client = pinned_client()
        members = await _joined_members(client, card.room_id)
        cards = session.require_live()
        eligible = requester_ids & members
        if not eligible or not arguments_allowed():
            return False
        return await session.manager.transport.prove_pending_card(
            client,
            delivery,
            card.sender_principal_id or cards.principal_id,
            eligible,
            require_current_join=require_current_join,
        )

    async def still_visible() -> bool:
        # The journal and the sender can change while awaiting membership or argument evidence.
        visible = await session.runtime.approval_card_visible((card.room_id, event_id), prove_card)
        session.require_live()
        if not visible or await session.request_card(approval_id) != card or not pending():
            return False
        pinned_client()
        return arguments_allowed()

    if not await still_visible():
        return None
    if isinstance(evidence, dict):
        return deepcopy(evidence)
    assert client is not None  # The visibility audit called prove_card on this session.
    arguments = await evidence.read(client)
    session.require_live()
    if not await still_visible():
        return None
    if arguments is None:
        msg = "Could not read the full arguments for this approval"
        raise RuntimeError(msg)
    return arguments


async def _joined_members(client: nio.AsyncClient, room_id: str) -> set[str]:
    from mindroom.matrix.joined_members import read_joined_members, require_joined_member_ids  # noqa: PLC0415

    msg = "Could not verify room membership for this approval"
    try:
        members = await read_joined_members(client, room_id)
    except Exception as exc:
        raise RuntimeError(msg) from exc
    return require_joined_member_ids(members, room_id, error_message=msg)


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
