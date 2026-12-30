"""Approval-domain decisions backed by the shared Matrix delivery outbox."""

from __future__ import annotations

import asyncio
import json
import threading
import time
from contextlib import contextmanager, suppress
from contextvars import Context
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from html import escape
from typing import TYPE_CHECKING, Any, Literal, cast
from weakref import WeakValueDictionary

from yaml import YAMLError

from mindroom.approval.events import card_approvable
from mindroom.approval.placement import approval_card_arguments
from mindroom.background_tasks import run_coroutine_until_complete
from mindroom.constants import ROUTER_AGENT_NAME
from mindroom.contacts.parties import party_name, resolve_target
from mindroom.entity_resolution import owner_matrix_id
from mindroom.event_journal.approval_calls import BackgroundApprovalDecision, CallKey, approval_arguments_digest
from mindroom.event_journal.approval_cards import (
    TIMEOUT_REASON,
    ApprovalCardReservation,
    ApprovalCardView,
    ApprovalDecisionMetadata,
    visible_card_text,
)
from mindroom.event_journal.identity import journal_principal_id
from mindroom.event_journal.matrix_delivery import MatrixDeliveryWorker
from mindroom.event_journal.scheduled_approvals import (
    SCHEDULED_APPROVAL_WINDOW_NS,
    ScheduledCall,
    ScheduledCallClaim,
    ScheduledCallOutcome,
    ScheduledCallRefusal,
)
from mindroom.logging_config import get_logger
from mindroom.matrix_content_keys import TOOL_APPROVAL_CONTENT_KEY
from mindroom.matrix_identifiers import is_concrete_matrix_user_id
from mindroom.redaction import nests_beyond_redaction_depth, redact_sensitive_data, truncate_review_text
from mindroom.reply_lifecycle import WriteStage as DeliveryStage
from mindroom.tool_approval_grants import (
    AUTO_APPROVE_OPTIONS,
    EXACT_ARGUMENTS,
    SCHEDULED_SCOPE_OPTIONS,
    ApprovalGrantScope,
    ApprovalOperation,
    ScheduledCallBinding,
    approval_timestamp,
    requires_exact_worker_approval,
    valid_auto_approve_seconds,
)
from mindroom.tool_system.tool_calls import sanitize_failure_text, sanitize_failure_value

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable, Collection, Iterator, Mapping

    from mindroom.approval.recovery import ApprovalRecovery
    from mindroom.approval.tool_approval import BackgroundScriptToolOrigin
    from mindroom.approval.transport import ApprovalMatrixTransport
    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.event_journal.approval_calls import DecisionStatus
    from mindroom.event_journal.approval_cards import RecordedApprovalDecision
    from mindroom.event_journal.approval_signals import DecidedCard
    from mindroom.event_journal.scheduled_approvals import ScheduledApprovalArmState
    from mindroom.event_journal.store import EventJournalStore
    from mindroom.event_journal.views import ApprovalDeliveryView

__all__ = [
    "RUNTIME_NOT_READY_REASON",
    "ApprovalActionResult",
    "ApprovalManager",
    "ToolApprovalTransportError",
    "UnverifiableApprovalCardError",
    "approval_action_authorized",
    "approval_card_store",
    "build_full_event_arguments",
    "exact_approval_preview",
    "exact_review_digest",
    "get_approval_store",
    "initialize_approval_store",
    "shutdown_approval_manager",
]

_ResolutionStatus = Literal["approved", "denied"]

_STARTUP_RECOVERY_SCAN_PAGE = 256
_DEADLINE_SWEEP_SECONDS = 60.0
_EVENT_TYPE = "io.mindroom.tool_approval"
# What an approval request or settlement meets before the approval runtime and the card store are bound.
RUNTIME_NOT_READY_REASON = "Tool approval runtime is not ready."
_DENY_CARD_INSTRUCTIONS = "❌ to deny · Reply to this message to deny with a reason"
_DEFAULT_TRUNCATED_APPROVAL_REASON = (
    "Cannot approve: the tool arguments cannot be shown in full, so a human cannot review "
    "exactly what would run. Retry with a smaller or simpler payload — for example save large content to a "
    "workspace file via `mindroom_output_path` or send it as a file attachment with a short message "
    "body — or auto-approve this tool via a script-based approval rule."
)
_MAX_ARGUMENTS_PREVIEW_CHARS = 1200
_MAX_FULL_ARGUMENTS_JSON_BYTES = 2_000_000
_MANAGER: ApprovalManager | None = None
logger = get_logger(__name__)


def approval_action_authorized(card: ApprovalCardView, authorize_responder: Callable[[str], bool]) -> bool:
    """Authorize an actionable card against its trusted originating responder."""
    entity_name = card.responder_entity_name if card.owner_kind == "reply" else card.invoking_agent
    return entity_name is not None and authorize_responder(entity_name)


class ToolApprovalTransportError(RuntimeError):
    """One actionable reason an approval card cannot be transported or verified."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


class UnverifiableApprovalCardError(ToolApprovalTransportError):
    """An approval action target no account of the room may read cannot be authenticated by Matrix."""


def _scheduled_call_target(task_id: str, execute_at_ns: int) -> dict[str, object]:
    """Name the scheduled task a scheduling card or its receipt belongs to."""
    return {
        "approval_target": "scheduled_call",
        "scheduled_task_id": task_id,
        "scheduled_for": approval_timestamp(execute_at_ns),
    }


def _utcnow() -> datetime:
    return datetime.now(UTC)


def _compact_preview_text(value: object) -> str:
    if isinstance(value, str):
        return value
    try:
        return json.dumps(value, ensure_ascii=False, sort_keys=True)
    except TypeError:
        return str(value)


def _json_preview_length(value: object) -> int:
    return len(json.dumps(value, ensure_ascii=False, sort_keys=True))


def _truncate_event_argument_value(value: object, *, max_length: int) -> object:
    # The value is already redacted; redacting its JSON text again could hide text the first pass kept.
    if _json_preview_length(value) <= max_length:
        return value
    return truncate_review_text(_compact_preview_text(value), max_length)


def _build_event_arguments_preview(arguments: dict[str, Any], placeholders: dict[str, str]) -> dict[str, Any]:
    sanitized = sanitize_failure_value(arguments, token_placeholders=placeholders)
    if not isinstance(sanitized, dict):
        return {"value": _truncate_event_argument_value(sanitized, max_length=_MAX_ARGUMENTS_PREVIEW_CHARS // 2)}
    if _json_preview_length(sanitized) <= _MAX_ARGUMENTS_PREVIEW_CHARS:
        return sanitized
    per_value_budget = max(24, _MAX_ARGUMENTS_PREVIEW_CHARS // max(len(sanitized), 1))
    preview = {
        key: _truncate_event_argument_value(value, max_length=per_value_budget) for key, value in sanitized.items()
    }
    while _json_preview_length(preview) > _MAX_ARGUMENTS_PREVIEW_CHARS and preview:
        drop_key = max(preview, key=lambda key: len(_compact_preview_text(preview[key])))
        preview.pop(drop_key)
    if not preview:
        return {
            "_summary": sanitize_failure_text(
                f"{len(sanitized)} arguments omitted because the preview exceeded the size limit.",
                max_length=max(24, _MAX_ARGUMENTS_PREVIEW_CHARS // 2),
            ),
        }
    return preview


def _raw_arguments_json_bytes(arguments: dict[str, Any]) -> int:
    # Raw tool arguments may carry lone surrogates or values JSON cannot encode; only their size matters here.
    return len(json.dumps(arguments, ensure_ascii=False, default=repr).encode("utf-8", "surrogatepass"))


def build_full_event_arguments(arguments: dict[str, Any], placeholders: dict[str, str]) -> dict[str, Any] | None:
    """Return the complete redacted arguments, or ``None`` when a reviewer could not see all of them.

    The size cap applies to the raw arguments, so redaction itself never makes a card unapprovable.
    """
    if nests_beyond_redaction_depth(arguments) or _raw_arguments_json_bytes(arguments) > _MAX_FULL_ARGUMENTS_JSON_BYTES:
        return None
    return cast("dict[str, Any]", redact_sensitive_data(arguments, token_placeholders=placeholders))


@dataclass(frozen=True, slots=True)
class _EventArguments:
    """Redacted tool arguments for one approval card."""

    preview: dict[str, Any]
    full: dict[str, Any] | None
    """The complete redacted arguments, or ``None`` when a reviewer could not see all of them."""

    @property
    def truncated(self) -> bool:
        """Whether the preview shows less than the complete redacted arguments."""
        return self.preview != self.full


def _build_event_arguments(arguments: dict[str, Any]) -> _EventArguments:
    # One placeholder mapping per card, so a token has the same number in the preview and the full copy.
    placeholders: dict[str, str] = {}
    full = build_full_event_arguments(arguments, placeholders)
    return _EventArguments(preview=_build_event_arguments_preview(arguments, placeholders), full=full)


def exact_approval_preview(arguments: dict[str, object]) -> bool:
    """Whether the generic card shows every review argument verbatim, without redaction or truncation."""
    event_arguments = _build_event_arguments(arguments)
    return event_arguments.preview == event_arguments.full == arguments


def exact_review_digest(arguments: dict[str, object], approver: str) -> str:
    """Bind the exact visible review and the independently resolved human to its detached decision."""
    return approval_arguments_digest({"review": arguments, "approver": approver})


def _bind_exact_review(
    reservation: ApprovalCardReservation | None,
    arguments: dict[str, object],
    approver: str,
) -> ApprovalCardReservation | None:
    if (
        reservation is None
        or not reservation.approvable
        or reservation.payload.get("arguments_truncated") is True
        or reservation.payload.get("arguments") != arguments
    ):
        return None
    return replace(reservation, arguments_digest=exact_review_digest(arguments, approver))


def _contact_argument_labels(
    config: Config,
    runtime_paths: RuntimePaths,
    raw: dict[str, Any],
    preview: dict[str, Any],
) -> dict[str, str] | None:
    """Label a contacts request only when its exact target is visible in the preview."""
    target = raw.get("target")
    if raw.get("action") != "request" or not isinstance(target, str) or target != preview.get("target"):
        return None
    try:
        party = resolve_target(config, runtime_paths, target)
    except (OSError, ValueError, YAMLError):
        return None
    name = party_name(config, party).strip()
    if not name.isprintable() or name in ("", party.id, target) or is_concrete_matrix_user_id(name):
        return None
    # Unlike argument text, a display name need not preserve credential assignments or URLs with secrets.
    if sanitize_failure_text(name) != name or sanitize_failure_value(name, token_placeholders={}) != name:
        return None
    return {"target": name}


@dataclass(frozen=True, slots=True)
class _ApprovalStartupSweep:
    """What one generic recovery pass settled and still owes."""

    discarded: int
    failed: int
    scanned: int = field(default=0, compare=False)

    @property
    def complete(self) -> bool:
        """Return whether the pass left no delivery debt."""
        return self.failed == 0


@dataclass(frozen=True, slots=True)
class ApprovalActionResult:
    """The outcome of one approval action."""

    consumed: bool
    error_reason: str | None = None
    thread_id: str | None = None
    card_event_id: str | None = None
    recorded_status: DecisionStatus | None = None


@dataclass
class ApprovalManager:
    """Own approval semantics while the generic worker owns Matrix delivery."""

    runtime_paths: RuntimePaths
    # Prepares, sends, and verifies cards through the account that asks, and wakes the replies their decisions unblock.
    transport: ApprovalMatrixTransport
    cards: ApprovalDeliveryView | None = None
    recovery: ApprovalRecovery | None = None
    config_getter: Callable[[], Config] | None = None
    _resolving_card_event_ids: set[str] = field(default_factory=set, init=False, repr=False)
    _live_lock: threading.RLock = field(default_factory=threading.RLock, init=False, repr=False)
    _closed: bool = field(default=False, init=False, repr=False)
    _deadline_task: asyncio.Task[None] | None = field(default=None, init=False, repr=False)
    _stop_decided_cards: Callable[[], None] | None = field(default=None, init=False, repr=False)
    # Shared by every worker this manager builds, so the deadline sweep and another pass never send one delivery at once.
    _delivery_locks: WeakValueDictionary[str, asyncio.Lock] = field(
        default_factory=WeakValueDictionary,
        init=False,
        repr=False,
    )
    # The terminal edits of cards decided as they committed, wherever the decision was written.
    _decided_flushes: set[asyncio.Task[bool]] = field(default_factory=set, init=False, repr=False)

    def __post_init__(self) -> None:
        """Attach recovery to its owning runtime after construction."""
        if self.recovery is not None:
            self.recovery.bind(self)

    async def prepare_reply_card(
        self,
        *,
        approval_id: str,
        continuation_id: str,
        continuation_generation: int,
        entity_name: str,
        response_event_id: str,
        tool_call_id: str,
        tool_name: str,
        arguments: dict[str, Any],
        room_id: str,
        requester_id: str,
        approver_user_id: str,
        expires_at_ns: int,
        agent_name: str,
        thread_id: str | None,
        grant_operation: ApprovalOperation | None,
        explicit_confirmation: bool = False,
        toolkit_name: str | None = None,
        worker_options: Mapping[str, object] | None = None,
    ) -> ApprovalCardReservation | None:
        """Prepare the frozen card payload of one paused-reply call without creating delivery debt."""
        explicit_confirmation = explicit_confirmation or requires_exact_worker_approval(tool_name, toolkit_name)
        return await self._prepare_approval_card(
            approval_id=approval_id,
            tool_call_id=tool_call_id,
            tool_name=tool_name,
            toolkit_name=toolkit_name,
            raw_arguments=arguments,
            worker_options=worker_options,
            agent_name=agent_name,
            sender_entity=entity_name,
            room_id=room_id,
            thread_id=thread_id,
            requester_id=requester_id,
            approver_user_id=approver_user_id,
            expires_at_ns=expires_at_ns,
            grant_operation=None if explicit_confirmation else grant_operation,
            target_fields={
                **({"explicit_confirmation": True} if explicit_confirmation else {}),
                "continuation_id": continuation_id,
                "continuation_generation": continuation_generation,
                "tool_call_id": tool_call_id,
                "response_event_id": response_event_id,
                **(
                    {"approval_scope": grant_operation.scope_wire("0" * 64, entity_name, agent_name or entity_name)}
                    if grant_operation is not None
                    else {}
                ),
            },
        )

    async def background_approval_matches(
        self,
        run_id: str,
        call_id: str,
        digest: str | None,
    ) -> bool:
        """Do not silently change the placement of a previously gated job when policy no longer asks."""
        if self.cards is None:
            return False
        return await self.cards.approvals.detached_arguments_match(CallKey.detached(run_id, call_id), digest)

    async def request_background_approval(
        self,
        *,
        origin: BackgroundScriptToolOrigin,
        owner_kind: Literal["job", "script"],
        room_id: str,
        thread_id: str | None,
        agent_name: str,
        requester_id: str,
        approver_user_id: str,
        tool_name: str,
        arguments: dict[str, object],
        timeout_seconds: float,
        entity_name: str | None = None,
        grant_operation: ApprovalOperation | None = None,
        response_event_id: str | None = None,
        explicit_confirmation: bool = False,
        exact_review: bool = False,
        expected_worker_digest: str | None = None,
        worker_options: Mapping[str, object] | None = None,
    ) -> BackgroundApprovalDecision:
        """Publish and await one durable exact-call background approval.

        With a grant operation, the card offers timed approvals scoped like a paused reply's to the conversation
        of ``entity_name``, and an active grant of that scope approves the call without a card.
        ``explicit_confirmation`` excludes the card from both timed grants and auto-approve window sweeps.
        ``exact_review`` binds the complete visible review and its approver to the detached decision.
        ``response_event_id`` names the reply event whose tool call the card gates, as a paused reply's card does.
        """
        explicit_confirmation = (
            exact_review
            or explicit_confirmation
            or requires_exact_worker_approval(
                tool_name,
                origin.toolkit_name,
            )
        )
        cards = self.cards
        if cards is None:
            return BackgroundApprovalDecision(status="denied", reason=RUNTIME_NOT_READY_REASON)
        delivery_id = f"script-approval:{origin.run_id}:{origin.call_id}"
        expires_at_ns = time.time_ns() + max(0, round(timeout_seconds * 1_000_000_000))
        grant_scope = (
            None
            if explicit_confirmation or grant_operation is None or entity_name is None
            else self._grant_scope(
                room_id=room_id,
                thread_id=thread_id,
                requester_id=requester_id,
                entity_name=entity_name,
                invoking_agent=agent_name,
            )
        )
        if grant_scope is None:
            grant_operation = None
        reservation = await self._prepare_approval_card(
            approval_id=delivery_id,
            tool_call_id=origin.call_id,
            tool_name=tool_name,
            toolkit_name=origin.toolkit_name,
            raw_arguments=arguments,
            worker_options=worker_options,
            agent_name=agent_name,
            sender_entity=entity_name or agent_name,
            room_id=room_id,
            thread_id=thread_id,
            requester_id=requester_id,
            approver_user_id=approver_user_id,
            expires_at_ns=expires_at_ns,
            grant_operation=grant_operation,
            target_fields={
                "approval_target": "background_script",
                **({"explicit_confirmation": True} if explicit_confirmation else {}),
                "background_run_id": origin.run_id,
                "background_call_id": origin.call_id,
                **({} if response_event_id is None else {"response_event_id": response_event_id}),
                **(
                    {}
                    if grant_operation is None or grant_scope is None
                    else {"approval_scope": grant_operation.scope_wire("0" * 64, grant_scope.entity_name, agent_name)}
                ),
            },
        )
        if exact_review:
            reservation = _bind_exact_review(reservation, arguments, approver_user_id)
        if reservation is None or (
            expected_worker_digest is not None and reservation.arguments_digest != expected_worker_digest
        ):
            reason = (
                "Tool approval card could not be prepared."
                if reservation is None
                else "The named worker placement changed before its approval card was ready; retry the request."
            )
            return BackgroundApprovalDecision(status="denied", reason=reason)
        call = CallKey.detached(origin.run_id, origin.call_id)
        # Registered before the card is reserved, so a decision that commits at any point after it, an active grant's
        # included, ends the wait.
        with cards.approvals.signals.decision_wakeup(call) as decided:
            reserved = await cards.approvals.reserve_detached_card(
                call=call,
                owner_kind=owner_kind,
                tool_name=tool_name,
                toolkit_name=origin.toolkit_name,
                invoking_agent=agent_name,
                room_id=room_id,
                thread_id=thread_id,
                expires_at_ns=expires_at_ns,
                card=reservation,
                grant_scope=grant_scope,
            )
            if not reserved:
                return BackgroundApprovalDecision(
                    status="denied",
                    reason="Approval card could not be published in this room.",
                )
            await self._publish_reserved_cards([delivery_id])
            while True:
                # Cleared before each read, so a decision that commits on either side of the read is seen.
                decided.clear()
                decision = await cards.approvals.detached_decision(call)
                if decision is not None:
                    return decision
                remaining = (expires_at_ns - time.time_ns()) / 1_000_000_000
                if remaining <= 0:
                    expired = await cards.approvals.resolve_approval_call(
                        call,
                        requested_status="expired",
                        reason=TIMEOUT_REASON,
                    )
                    await self._flush_decided(expired)
                    decision = await cards.approvals.detached_decision(call)
                    if decision is not None:
                        return decision
                    return BackgroundApprovalDecision(status="denied", reason=TIMEOUT_REASON)
                with suppress(TimeoutError):
                    async with asyncio.timeout(remaining):
                        await decided.wait()

    def _grant_scope(
        self,
        *,
        room_id: str,
        thread_id: str | None,
        requester_id: str,
        entity_name: str,
        invoking_agent: str,
    ) -> ApprovalGrantScope | None:
        """Bind a detached call's timed approvals to its conversation's responder, or None while that is unknown."""
        responder_principal_id = self.transport.responder_principal_id(entity_name)
        if responder_principal_id is None:
            return None
        return ApprovalGrantScope(
            room_id=room_id,
            thread_id=thread_id,
            requester_id=requester_id,
            entity_name=entity_name,
            responder_principal_id=responder_principal_id,
            invoking_agent=invoking_agent,
        )

    async def request_scheduled_call_approval(
        self,
        binding: ScheduledCallBinding,
        *,
        approver_user_id: str,
        scheduled_for_text: str,
        any_arguments_offered: bool,
    ) -> bool:
        """Publish one card approving the call a scheduled task stores for later."""
        cards = self.cards
        if cards is None:
            return False
        delivery_id = f"scheduled-approval:{binding.task_id}"
        arguments = json.loads(binding.arguments_json)
        any_arguments_offered = any_arguments_offered and (
            approval_card_arguments(
                binding.tool_name,
                arguments,
                self.runtime_paths,
                toolkit_name=binding.toolkit_name,
                fresh_worker=True,
            )[1]
            is None
        )
        reservation = await self._prepare_approval_card(
            approval_id=delivery_id,
            tool_call_id=binding.task_id,
            tool_name=binding.tool_name,
            toolkit_name=binding.toolkit_name,
            raw_arguments=arguments,
            agent_name=binding.agent_name,
            sender_entity=binding.agent_name,
            room_id=binding.room_id,
            thread_id=binding.thread_id,
            requester_id=binding.requester_id,
            approver_user_id=approver_user_id,
            expires_at_ns=binding.execute_at_ns,
            fresh_worker=True,
            scheduled_for_text=scheduled_for_text,
            target_fields={
                **_scheduled_call_target(binding.task_id, binding.execute_at_ns),
                "scheduled_window_seconds": SCHEDULED_APPROVAL_WINDOW_NS // 1_000_000_000,
                **({"scheduled_scope_options": list(SCHEDULED_SCOPE_OPTIONS)} if any_arguments_offered else {}),
            },
        )
        if reservation is None or not reservation.approvable:
            return False
        if not await cards.approvals.reserve_scheduled_call_approval(
            binding=binding,
            card=reservation,
            any_arguments_offered=any_arguments_offered,
        ):
            return False
        await self._publish_reserved_cards([delivery_id])
        return True

    async def scheduled_call(self, task_id: str) -> ScheduledCall | None:
        """Read the call one scheduled task stored."""
        return None if self.cards is None else await self.cards.approvals.scheduled_call(task_id=task_id)

    async def claim_scheduled_call(
        self,
        call: ScheduledCall,
        *,
        arguments_json: str,
        approver_user_id: str,
    ) -> ScheduledCallClaim | ScheduledCallRefusal | None:
        """Spend a scheduled approval for the arguments about to run and publish its receipt.

        Returns None when the approval runtime cannot prepare the receipt, which claims nothing.
        """
        cards = self.cards
        if cards is None:
            return None
        delivery_id = f"scheduled-receipt:{call.task_id}"
        receipt = await self._prepare_approval_card(
            approval_id=delivery_id,
            tool_call_id=call.task_id,
            tool_name=call.tool_name,
            toolkit_name=call.toolkit_name,
            raw_arguments=json.loads(arguments_json),
            agent_name=call.agent_name,
            sender_entity=call.agent_name,
            room_id=call.room_id,
            thread_id=call.thread_id,
            requester_id=call.requester_id,
            approver_user_id=approver_user_id,
            expires_at_ns=call.execute_at_ns + SCHEDULED_APPROVAL_WINDOW_NS,
            fresh_worker=True,
            target_fields=_scheduled_call_target(call.task_id, call.execute_at_ns),
        )
        if receipt is None:
            return None
        claimed = await cards.approvals.claim_scheduled_call(call=call, arguments_json=arguments_json, receipt=receipt)
        if isinstance(claimed, ScheduledCallClaim):
            await self._publish_reserved_cards([delivery_id])
        return claimed

    async def record_scheduled_call_outcome(self, task_id: str, outcome: ScheduledCallOutcome) -> None:
        """Record how one claimed scheduled call ended."""
        if self.cards is not None:
            await self.cards.approvals.record_scheduled_call_outcome(task_id=task_id, outcome=outcome)

    async def arm_scheduled_call_approval(
        self,
        task_id: str,
        workflow_digest: str,
        *,
        any_arguments_allowed: bool,
    ) -> ScheduledApprovalArmState:
        """Arm one approved scheduled call as its unchanged task fires."""
        if self.cards is None:
            return "none"
        return await self.cards.approvals.arm_scheduled_call_approval(
            task_id=task_id,
            workflow_digest=workflow_digest,
            any_arguments_allowed=any_arguments_allowed,
        )

    async def withdraw_scheduled_call_approval(self, task_id: str, *, reason: str) -> None:
        """Withdraw a cancelled task's approval and deny its card if it is still pending, or raise while it cannot."""
        if self.cards is None:
            raise RuntimeError(RUNTIME_NOT_READY_REASON)
        await self._flush_decided(
            await self.cards.approvals.withdraw_scheduled_call_approval(task_id=task_id, reason=reason),
        )

    async def _prepare_approval_card(
        self,
        *,
        approval_id: str,
        tool_call_id: str,
        tool_name: str,
        toolkit_name: str | None,
        raw_arguments: dict[str, Any],
        agent_name: str | None,
        sender_entity: str,
        room_id: str,
        thread_id: str | None,
        requester_id: str,
        approver_user_id: str,
        expires_at_ns: int,
        target_fields: dict[str, object],
        scheduled_for_text: str | None = None,
        grant_operation: ApprovalOperation | None = None,
        fresh_worker: bool = False,
        worker_options: Mapping[str, object] | None = None,
    ) -> ApprovalCardReservation | None:
        """Prepare one shared pending-card payload for a typed exact-call target."""
        arguments, arguments_digest = approval_card_arguments(
            tool_name,
            raw_arguments,
            self.runtime_paths,
            toolkit_name=toolkit_name,
            agent_name=agent_name,
            fresh_worker=fresh_worker,
            worker_options=worker_options,
        )
        event_arguments = await asyncio.to_thread(_build_event_arguments, arguments)
        config = self.config_getter() if self.config_getter is not None else None
        display_name = None
        if agent_name is not None and config is not None:
            entity = config.agents.get(agent_name) or config.teams.get(agent_name)
            if entity is not None:
                display_name = entity.display_name
        content = self._pending_event_content(
            approval_id=approval_id,
            tool_name=tool_name,
            arguments=event_arguments.preview,
            arguments_truncated=event_arguments.truncated,
            display_name=display_name,
            scheduled_for_text=scheduled_for_text,
            full_arguments=event_arguments.full if event_arguments.truncated else None,
            agent_name=agent_name,
            thread_id=thread_id,
            requester_id=requester_id,
            approver_user_id=approver_user_id,
            requested_at=_utcnow(),
            expires_at=datetime.fromtimestamp(expires_at_ns / 1_000_000_000, tz=UTC),
        )
        if (
            grant_operation is not None
            and thread_id
            and agent_name
            and requester_id == approver_user_id
            and content.get("approvable", True)
        ):
            content["auto_approve_options"] = list(AUTO_APPROVE_OPTIONS)
        else:
            grant_operation = None
        content.update(target_fields)
        if grant_operation is None:
            content.pop("approval_scope", None)
        if (toolkit_name, tool_name) == ("contacts", "contacts_write") and config is not None:
            labels = _contact_argument_labels(config, self.runtime_paths, raw_arguments, event_arguments.preview)
            if labels is not None:
                content["argument_labels"] = labels
        prepared = await self.transport.prepare_approval_event(room_id, thread_id, content, sender_entity)
        # A reload can remove the sender's bot while the card is prepared; a card without a sender is a legacy router's.
        sender_principal_id = self.transport.responder_principal_id(sender_entity)
        if prepared is None or sender_principal_id is None:
            return None
        if prepared.get("approvable", True) is not True:
            grant_operation = None
            prepared.pop("auto_approve_options", None)
            prepared.pop("approval_scope", None)
            instructions = (
                f"Full arguments are unavailable; this call can't be approved · React {_DENY_CARD_INSTRUCTIONS}"
            )
            prepared["body"] = f"{prepared['body'].rsplit('\n\n', 1)[0]}\n\n{instructions}"
            prepared["formatted_body"] = f"{prepared['formatted_body'].rsplit('<p>', 1)[0]}<p>{instructions}</p>"
        return ApprovalCardReservation(
            delivery_id=approval_id,
            tool_call_id=tool_call_id,
            event_type=_EVENT_TYPE,
            payload=prepared,
            approver_user_id=approver_user_id,
            approvable=card_approvable(prepared),
            grant_operation=grant_operation,
            sender_principal_id=sender_principal_id,
            arguments_digest=arguments_digest,
        )

    async def settle_background_approval(
        self,
        origin: BackgroundScriptToolOrigin,
        *,
        reason: str,
    ) -> bool:
        """Deny one cancelled exact call and drive its shared terminal delivery."""
        if self.cards is None:
            return False
        recorded = await self.cards.approvals.resolve_approval_call(
            CallKey.detached(origin.run_id, origin.call_id),
            requested_status="denied",
            reason=reason,
        )
        if recorded.resolution is None:
            return False
        await self._flush_decided(recorded)
        return recorded.recorded

    async def settle_pending_background_approvals(self, run_id: str, *, reason: str) -> int:
        """Deny only the still-pending approval targets owned by one run, and deliver their cards' terminal edits."""
        if self.cards is None:
            return 0
        decided = await self.cards.approvals.deny_pending_detached_calls(owner_id=run_id, reason=reason)
        for recorded in decided:
            await self._flush_decided(recorded)
        return len(decided)

    async def prune_background_approvals(self, run_id: str) -> bool:
        """Prune settled background targets only after terminal card retirement."""
        if self.cards is None:
            return False
        return await self.cards.approvals.prune_detached_calls(owner_id=run_id)

    async def reserve_and_publish(
        self,
        *,
        continuation_principal_id: str,
        continuation_id: str,
        continuation_generation: int,
        cards: tuple[ApprovalCardReservation, ...],
    ) -> bool:
        """Reserve a complete generation atomically, then best-effort flush its cards."""
        if self.cards is None:
            return False
        reserved = await self.cards.approvals.reserve_reply_cards(
            continuation_principal_id=continuation_principal_id,
            continuation_id=continuation_id,
            expected_generation=continuation_generation,
            cards=cards,
        )
        if not reserved:
            return False
        await self._publish_reserved_cards([card.delivery_id for card in cards])
        return True

    async def _publish_reserved_cards(self, delivery_ids: list[str]) -> None:
        """Send reserved cards now, leaving any failed send to the delivery worker's retries."""
        for delivery_id in delivery_ids:
            try:
                await (await self._worker(delivery_id)).flush(delivery_id=delivery_id, stage=DeliveryStage.INITIAL)
            except Exception:
                logger.warning(
                    "approval_card_initial_delivery_deferred",
                    delivery_id=delivery_id,
                    exc_info=True,
                )
        self.ensure_deadline_sweep()

    async def _worker(self, delivery_id: str | None = None) -> MatrixDeliveryWorker:
        """Return the worker pinned to the client of one card's sender; without a card, one that only walks the outbox."""
        if self.cards is None:
            raise ToolApprovalTransportError(RUNTIME_NOT_READY_REASON)
        send, resolve_delivered = await self.transport.pinned_delivery(delivery_id)
        return MatrixDeliveryWorker(
            store=self.cards,
            send=send,
            event_type=_EVENT_TYPE,
            resolve_delivered=resolve_delivered,
            delivery_locks=self._delivery_locks,
        )

    async def handle_card_response(  # noqa: C901, PLR0911, PLR0912 - transport recovery and domain terminal states meet here
        self,
        *,
        room_id: str,
        sender_id: str,
        card_event_id: str,
        status: _ResolutionStatus,
        reason: str | None,
        authorize_responder: Callable[[str], bool],
        before_consume: Callable[[], Awaitable[None]] | None,
        auto_approve_seconds: int | None,
        current_binding: str | None,
        scheduled_scope: str | None,
    ) -> ApprovalActionResult:
        """Atomically choose the exact-call winner and enqueue its terminal edit."""
        if self.has_active_in_memory_approval_card(card_event_id):
            if before_consume is not None:
                await before_consume()
            return ApprovalActionResult(consumed=True, card_event_id=card_event_id)
        cards = self.cards
        if cards is None:
            return ApprovalActionResult(consumed=False, card_event_id=card_event_id)
        card = await cards.approvals.approval_card(room_id=room_id, card_event_id=card_event_id)
        if card is None:
            try:
                card = await self._bind_action_delivery(cards, room_id=room_id, card_event_id=card_event_id)
            except UnverifiableApprovalCardError as exc:
                if before_consume is not None:
                    await before_consume()
                logger.warning(
                    "unverifiable_approval_action_ignored",
                    room_id=room_id,
                    card_event_id=card_event_id,
                    transport_reason=exc.reason,
                )
                return ApprovalActionResult(consumed=True, card_event_id=card_event_id)
        if card is None:
            return ApprovalActionResult(consumed=False, card_event_id=card_event_id)
        if card.terminal:
            if before_consume is not None:
                await before_consume()
            return ApprovalActionResult(consumed=True, card_event_id=card_event_id)
        if not card.current:
            return ApprovalActionResult(consumed=False, card_event_id=card_event_id)
        if card.decided:
            if before_consume is not None:
                await before_consume()
            await self._flush_card_delivery(card.delivery_id, card_event_id, room_id=room_id)
            self.ensure_deadline_sweep()
            return ApprovalActionResult(consumed=True, card_event_id=card_event_id)
        if (
            not self._sender_ready(card)
            or card.approver_user_id != sender_id
            or not approval_action_authorized(card, authorize_responder)
            or (
                auto_approve_seconds is not None
                and (
                    status != "approved"
                    or not valid_auto_approve_seconds(auto_approve_seconds)
                    or not card.offers_timed_approval
                    or not card.approvable
                )
            )
            or (
                scheduled_scope is not None
                and (
                    status != "approved"
                    or not card.any_arguments_offered
                    or scheduled_scope not in SCHEDULED_SCOPE_OPTIONS
                )
            )
        ):
            return ApprovalActionResult(consumed=False, card_event_id=card_event_id)
        if before_consume is not None:
            await before_consume()
        resolved_status, resolved_reason, resolution_was_truncated = self._normalized_resolution_request(
            card,
            status=status,
            reason=reason,
        )
        # A timed approval that normalizes to an expiry or a denial is recorded as that decision, like any other click.
        if auto_approve_seconds is not None and resolved_status == "approved":
            return await self._approve_with_grant(
                cards,
                card,
                card_event_id=card_event_id,
                sender_id=sender_id,
                seconds=auto_approve_seconds,
                reason=reason,
                current_binding=current_binding,
            )
        with self._claimed_resolution(card_event_id):
            recorded, _ = await self._record_and_flush_resolution(
                card,
                status=resolved_status,
                reason=resolved_reason,
                resolved_by=sender_id if resolved_status == status else None,
                scheduled_scope=(scheduled_scope or EXACT_ARGUMENTS)
                if card.owner_kind == "scheduled" and resolved_status == "approved"
                else None,
            )
        return ApprovalActionResult(
            consumed=True,
            error_reason=_DEFAULT_TRUNCATED_APPROVAL_REASON if resolution_was_truncated else None,
            thread_id=card.thread_id,
            card_event_id=card_event_id,
            recorded_status=None if recorded is None else recorded.recorded_status,
        )

    async def _approve_with_grant(
        self,
        cards: ApprovalDeliveryView,
        card: ApprovalCardView,
        *,
        card_event_id: str,
        sender_id: str,
        seconds: int,
        reason: str | None,
        current_binding: str | None,
    ) -> ApprovalActionResult:
        """Commit the grant batch and wake every newly executable continuation."""
        decisions = await cards.approvals.create_approval_grant(
            room_id=card.room_id,
            card_event_id=card_event_id,
            sender_id=sender_id,
            seconds=seconds,
            metadata=ApprovalDecisionMetadata(resolved_by=sender_id, resolved_at=_utcnow().isoformat()),
            reason=reason,
            current_binding=current_binding,
        )
        for decision in decisions:
            if decision.recorded and decision.continuation_ready:
                await self._wake_continuation(decision)
        for decision in decisions:
            if decision.delivery_id is not None:
                await self._flush_card_delivery(decision.delivery_id, decision.card_event_id, room_id=card.room_id)
        self.ensure_deadline_sweep()
        return ApprovalActionResult(
            consumed=True,
            thread_id=card.thread_id,
            card_event_id=card_event_id,
            recorded_status=decisions[0].recorded_status if decisions else None,
        )

    async def handle_grant_revocation(
        self,
        *,
        room_id: str,
        sender_id: str,
        card_event_id: str,
        grant_id: str,
        authorize_responder: Callable[[str], bool],
        before_consume: Callable[[], Awaitable[None]] | None,
    ) -> ApprovalActionResult:
        """Authenticate a retained grant and deliver its durable revocation edit."""
        if self.cards is None:
            return ApprovalActionResult(consumed=False)
        grant = await self.cards.approvals.approval_grant_for_card(room_id=room_id, card_event_id=card_event_id)
        if (
            grant is None
            or grant.grant_id != grant_id
            or grant.requester_id != sender_id
            or not authorize_responder(grant.entity_name)
        ):
            return ApprovalActionResult(consumed=False)
        if before_consume is not None:
            await before_consume()
        revocation = await self.cards.approvals.revoke_approval_grant(
            room_id=room_id,
            card_event_id=card_event_id,
            sender_id=sender_id,
            grant_id=grant_id,
        )
        if revocation is None:
            return ApprovalActionResult(consumed=True)
        await self._flush_card_delivery(revocation.original_delivery_id, card_event_id, room_id=room_id)
        await self._maintain_automatic_approvals(grant_id=grant_id)
        self.ensure_deadline_sweep()
        return ApprovalActionResult(
            consumed=True,
            card_event_id=card_event_id,
            thread_id=grant.thread_id,
        )

    async def _bind_action_delivery(
        self,
        cards: ApprovalDeliveryView,
        *,
        room_id: str,
        card_event_id: str,
    ) -> ApprovalCardView | None:
        """Bind the exact visible action target to generic delivery debt."""
        delivery_id = await self.transport.resolve_approval_action_delivery(room_id, card_event_id)
        if delivery_id is None:
            return None
        delivery = await cards.load_matrix_delivery(
            delivery_id=delivery_id,
            stage=DeliveryStage.INITIAL,
        )
        if delivery is not None and (
            delivery.room_id != room_id
            or delivery.event_type != _EVENT_TYPE
            or delivery.payload is None
            or delivery.payload.get("approval_id") != delivery_id
        ):
            return None
        if delivery is not None and delivery.acknowledged_event_id in {None, card_event_id}:
            acknowledgement = await cards.acknowledge_matrix_delivery(
                delivery_id=delivery_id,
                stage=DeliveryStage.INITIAL,
                event_id=card_event_id,
                delivered_projections=(),
            )
            if acknowledgement.settled_event_id == card_event_id:
                return await cards.approvals.approval_card(room_id=room_id, card_event_id=card_event_id)
        await cards.approvals.remember_terminal_approval_alias(
            room_id=room_id,
            card_event_id=card_event_id,
            delivery_id=delivery_id,
        )
        return await cards.approvals.approval_card(room_id=room_id, card_event_id=card_event_id)

    async def _record_and_flush_resolution(
        self,
        card: ApprovalCardView,
        *,
        status: DecisionStatus,
        reason: str | None,
        resolved_by: str | None,
        scheduled_scope: str | None = None,
    ) -> tuple[RecordedApprovalDecision | None, bool]:
        if self.cards is None:
            return None, False
        recorded = await self.cards.approvals.resolve_approval_call(
            card.call,
            requested_status=status,
            reason=reason,
            metadata=ApprovalDecisionMetadata(
                resolved_by=resolved_by,
                resolved_at=_utcnow().isoformat(),
                scheduled_scope=scheduled_scope,
            ),
        )
        if recorded.resolution is None:
            return recorded, False
        if recorded.recorded and recorded.continuation_ready:
            await self._wake_continuation(recorded)
        flushed = await self._flush_card_delivery(card.delivery_id, recorded.card_event_id, room_id=card.room_id)
        return recorded, flushed

    async def _flush_decided(self, recorded: RecordedApprovalDecision) -> None:
        """Deliver the terminal edit of the card that shows one decided call; the deadline sweep retries what fails."""
        if recorded.delivery_id is not None:
            await self._flush_card_delivery(recorded.delivery_id, recorded.card_event_id)

    async def _flush_card_delivery(
        self,
        delivery_id: str,
        card_event_id: str | None,
        *,
        room_id: str | None = None,
    ) -> bool:
        """Deliver one committed card decision, preserving INITIAL before FINAL; return whether the card retired."""
        assert self.cards is not None
        try:
            worker = await self._worker(delivery_id)
            if card_event_id is None:
                card_event_id = await worker.flush(delivery_id=delivery_id, stage=DeliveryStage.INITIAL)
            if card_event_id is not None:
                await worker.flush(delivery_id=delivery_id, stage=DeliveryStage.FINAL)
        except Exception:
            logger.warning(
                "approval_terminal_delivery_deferred",
                delivery_id=delivery_id,
                room_id=room_id,
                exc_info=True,
            )
            return False
        # A card retires once its terminal edit is acknowledged, and one that another flush of the same decision
        # already retired is delivered too.
        return await self.cards.approvals.retire_approval_card(delivery_id=delivery_id)

    async def expire_continuation_cards(self, continuation_id: str, reason: str, *, unedited: bool = False) -> bool:
        """Enqueue and flush expiry for every card owned by one failed continuation, with its failure's reason."""
        owned = await self.expire_cards(
            lambda card: card.owner_kind == "reply" and card.call.owner_id == continuation_id,
            reason,
            unedited,
        )
        return self.cards is not None and all(owned)

    async def expire_cards(self, matches: Callable[..., bool], reason: str, unedited: bool = False) -> list[bool]:
        """Expire every live card that matches; ``unedited`` retires unedited one whose removed sender has no bot left."""
        if self.cards is None:
            return []
        retire = self.cards.approvals.retire_approval_card
        return [
            await self._expire_stored(card, reason=reason)
            or (
                unedited
                and not self._sender_ready(card)
                and await retire(delivery_id=card.delivery_id, without_edit=True)
            )
            for room_id in await self.cards.approvals.pending_approval_room_ids()
            async for card in self._pending_cards(self.cards, room_id)
            if matches(card)
        ]

    @staticmethod
    async def _pending_cards(cards: ApprovalDeliveryView, room_id: str) -> AsyncIterator[ApprovalCardView]:
        """Yield one room's live request cards oldest first, one page at a time."""
        cursor: tuple[int, str] | None = None
        while True:
            page = await cards.approvals.pending_approval_cards(
                room_id=room_id,
                limit=_STARTUP_RECOVERY_SCAN_PAGE,
                after=cursor,
            )
            if not page:
                return
            cursor = (page[-1].created_at_ns, page[-1].delivery_id)
            for card in page:
                yield card
            if len(page) < _STARTUP_RECOVERY_SCAN_PAGE:
                return

    async def _waiting_cards(self, room_id: str) -> AsyncIterator[ApprovalCardView]:
        """Yield one room's published, unanswered and unexpired cards whose call still exists."""
        if self.cards is None:
            return
        now_ns = time.time_ns()
        # A card past its deadline expires when answered, until the deadline sweep retires it.
        async for card in self._pending_cards(self.cards, room_id):
            if (
                card.card_event_id is not None
                and not card.decided
                and card.owner_kind is not None
                and card.expires_at_ns is not None
                and card.expires_at_ns > now_ns
            ):
                yield card

    async def pending_card_event_ids(
        self,
        *,
        room_id: str,
        thread_id: str | None,
        approver_user_id: str,
    ) -> tuple[str, ...]:
        """Return the unanswered cards eligible for an auto-approve window sweep in this conversation."""
        return tuple(
            [
                cast("str", card.card_event_id)
                async for card in self._waiting_cards(room_id)
                if card.owner_kind != "scheduled"
                and not card.explicit_confirmation
                and card.thread_id == thread_id
                and card.approver_user_id == approver_user_id
                and card.approvable
            ],
        )

    async def pending_approval_threads(
        self,
        *,
        room_id: str,
        approver_user_ids: Collection[str],
    ) -> dict[str | None, int]:
        """Map each conversation of a room to the creation time (ms) of its newest card that waits for an approver."""
        # Deny-only and scheduled cards count too: the person is asked about both.
        return {
            card.thread_id: card.created_at_ns // 1_000_000
            async for card in self._waiting_cards(room_id)
            if card.approver_user_id in approver_user_ids
        }

    async def _expire_stored(self, card: ApprovalCardView, *, reason: str = TIMEOUT_REASON) -> bool:
        if self.cards is None:
            return False
        if card.card_event_id is None and card.decided:
            # Outbox recovery owns sending it; it is finished here only once Matrix refused it for good.
            return await self.cards.approvals.retire_approval_card(delivery_id=card.delivery_id)
        if card.card_event_id is None:
            recorded = await self.cards.approvals.resolve_approval_call(
                card.call,
                requested_status="expired",
                reason=reason,
            )
            if recorded.recorded and recorded.continuation_ready:
                await self._wake_continuation(recorded)
            return False
        if card.decided:
            return await self._flush_card_delivery(card.delivery_id, card.card_event_id, room_id=card.room_id)
        _, flushed = await self._record_and_flush_resolution(
            card,
            status="expired",
            reason=reason,
            resolved_by=None,
        )
        return flushed

    async def _wake_continuation(self, recorded: RecordedApprovalDecision) -> None:
        if recorded.continuation_entity_name is None or recorded.continuation_room_id is None:
            return
        await self.transport.wake_continuation_sources(
            recorded.continuation_entity_name,
            recorded.continuation_room_id,
            recorded.source_event_ids,
        )

    async def _settle_startup_card(self, card: ApprovalCardView) -> bool | None:
        """Settle due recovery work, or return None when none is currently due."""
        if card.decided or card.expires_at_ns is None or card.expires_at_ns <= time.time_ns():
            return await self._expire_stored(card)
        return None

    async def _maintain_automatic_approvals(self, *, grant_id: str | None = None) -> set[tuple[str, DeliveryStage]]:
        """Retire spent payloads and flush newly unblocked acknowledgements."""
        assert self.cards is not None
        failed: set[tuple[str, DeliveryStage]] = set()
        for delivery_id in await self.cards.approvals.maintain_automatic_approvals(grant_id=grant_id):
            try:
                worker = await self._worker(delivery_id)
                acknowledged = await worker.flush(delivery_id=delivery_id, stage=DeliveryStage.FINAL)
            except Exception:
                logger.warning("approval_grant_revocation_delivery_deferred", delivery_id=delivery_id, exc_info=True)
                acknowledged = None
            if acknowledged is None:
                failed.add((delivery_id, DeliveryStage.FINAL))
        return failed

    async def _owed_deliveries(self) -> set[tuple[str, DeliveryStage]]:
        """Read the durable delivery debt left after the sweep."""
        assert self.cards is not None
        owed: set[tuple[str, DeliveryStage]] = set()
        cursor: tuple[int, str, str] | None = None
        while batch := await self.cards.unacknowledged_matrix_deliveries(event_type=_EVENT_TYPE, after=cursor):
            owed.update((row.delivery_id, row.stage) for row in batch)
            cursor = (batch[-1].created_at_ns, batch[-1].delivery_id, batch[-1].stage.value)
        return owed

    async def recover_cards_on_startup(self) -> _ApprovalStartupSweep:
        """Run generic delivery recovery, deadline decisions, and domain retirement."""
        if self.cards is None:
            return _ApprovalStartupSweep(discarded=0, failed=1)
        await (await self._worker()).recover(self._worker)
        # Grant revocations can remain due even when their outbox rows are retired.
        owed = await self._maintain_automatic_approvals()
        scanned = 0
        retired = 0
        unsettled_cards: set[str] = set()
        for room_id in await self.cards.approvals.pending_approval_room_ids():
            async for card in self._pending_cards(self.cards, room_id):
                scanned += 1
                settled = await self._settle_startup_card(card)
                if settled is True:
                    retired += 1
                elif settled is False:
                    unsettled_cards.add(card.delivery_id)
        owed |= await self._owed_deliveries()
        owed_ids = {delivery_id for delivery_id, _stage in owed}
        return _ApprovalStartupSweep(
            discarded=retired,
            failed=len(owed) + len(unsettled_cards - owed_ids),
            scanned=scanned,
        )

    def ensure_deadline_sweep(self) -> None:
        """Start periodic recovery and follow decisions until shutdown, without waking a running sweep."""
        if self._closed or self.cards is None:
            return
        if self._stop_decided_cards is None:
            self._stop_decided_cards = self.cards.approvals.signals.follow_decided_cards(self._card_decided)
        if self._deadline_task is None or self._deadline_task.done():
            # A turn's approval request can start the never-ending sweep, which must not keep that turn's Agent.
            self._deadline_task = asyncio.create_task(
                self._run_deadline_sweep(),
                name="approval_deadline_sweep",
                context=Context(),
            )

    async def _run_deadline_sweep(self) -> None:
        while True:
            await asyncio.sleep(_DEADLINE_SWEEP_SECONDS)
            try:
                await self.recover_cards_on_startup()
            except Exception:
                logger.warning("approval_deadline_sweep_failed", exc_info=True)

    def _card_decided(self, card: DecidedCard) -> None:
        """Send the terminal edit of a card whose call was just decided."""
        flush = asyncio.create_task(
            self._flush_card_delivery(card.delivery_id, card.card_event_id, room_id=card.room_id),
            name=f"approval_decided_card:{card.delivery_id}",
            context=Context(),
        )
        self._decided_flushes.add(flush)
        flush.add_done_callback(self._decided_flushes.discard)

    async def shutdown(self) -> None:
        """Stop the domain deadline scanner and decided-card sends; durable delivery debt remains in the outbox."""
        self._closed = True
        stop_decided_cards, self._stop_decided_cards = self._stop_decided_cards, None
        if stop_decided_cards is not None:
            stop_decided_cards()
        task = self._deadline_task
        self._deadline_task = None
        if task is not None:
            task.cancel()
        flushes = tuple(self._decided_flushes)
        for flush in flushes:
            flush.cancel()
        if self.recovery is not None:
            await self.recovery.close()
        if task is not None:
            await asyncio.gather(task, return_exceptions=True)
        await asyncio.gather(*flushes, return_exceptions=True)

    def _has_live_work(self) -> bool:
        """Report decisions currently committing in this process."""
        with self._live_lock:
            return bool(self._resolving_card_event_ids)

    def has_active_in_memory_approval_card(self, card_event_id: str) -> bool:
        """Prevent a concurrent callback from consuming an active decision."""
        with self._live_lock:
            return card_event_id in self._resolving_card_event_ids

    @contextmanager
    def _claimed_resolution(self, card_event_id: str) -> Iterator[None]:
        with self._live_lock:
            self._resolving_card_event_ids.add(card_event_id)
        try:
            yield
        finally:
            with self._live_lock:
                self._resolving_card_event_ids.discard(card_event_id)

    def _sender_ready(self, card: ApprovalCardView) -> bool:
        """Return whether the account that sent a card runs in its room, without which the card is not acted on."""
        return self.transport.sender_bot(card.sender_principal_id, card.room_id) is not None

    @staticmethod
    def _pending_event_content(
        *,
        approval_id: str,
        tool_name: str,
        arguments: dict[str, Any],
        arguments_truncated: bool,
        agent_name: str | None,
        thread_id: str | None,
        requester_id: str,
        approver_user_id: str,
        requested_at: datetime,
        expires_at: datetime,
        full_arguments: dict[str, Any] | None = None,
        display_name: str | None = None,
        scheduled_for_text: str | None = None,
    ) -> dict[str, Any]:
        agent_label = visible_card_text(display_name or agent_name or "An agent")
        tool_label = visible_card_text(tool_name)
        schedule = f" (scheduled for {scheduled_for_text})" if scheduled_for_text else ""
        # This is the redacted preview, never the complete arguments or sidecar contents.
        preview = visible_card_text(json.dumps(arguments, ensure_ascii=False, indent=2), multiline=True)
        if len(preview) > 2 * _MAX_ARGUMENTS_PREVIEW_CHARS:
            preview = visible_card_text(json.dumps(arguments, ensure_ascii=False))
        preview_too_long = len(preview) > 2 * _MAX_ARGUMENTS_PREVIEW_CHARS
        if preview_too_long:
            preview = "…"
        instructions = (
            f"The full arguments are too long to show here; review them in MindRoom Chat · React {_DENY_CARD_INSTRUCTIONS}"
            if arguments_truncated or preview_too_long
            else f"React ✅ to approve or {_DENY_CARD_INSTRUCTIONS}"
        )
        content: dict[str, Any] = {
            "msgtype": "m.notice",
            TOOL_APPROVAL_CONTENT_KEY: True,
            "m.mentions": {},
            "body": f"🔒 {agent_label} wants to run `{tool_label}`{schedule}\n\n{preview}\n\n{instructions}",
            "format": "org.matrix.custom.html",
            "formatted_body": (
                f"<p><strong>🔒 {escape(agent_label)} wants to run <code>{escape(tool_label)}</code>"
                f"{escape(schedule)}</strong></p><pre><code>{escape(preview, quote=False)}</code></pre>"
                f"<p>{instructions}</p>"
            ),
            "tool_name": tool_name,
            "arguments": arguments,
            "status": "pending",
            "approval_id": approval_id,
            "approver_user_id": approver_user_id,
            "requester_id": requester_id,
            "requested_at": requested_at.isoformat(),
            "expires_at": expires_at.isoformat(),
            "thread_id": thread_id,
        }
        if agent_name is not None:
            content["agent_name"] = agent_name
        if arguments_truncated:
            content["arguments_truncated"] = True
            if full_arguments is None:
                content["approvable"] = False
            else:
                content["full_arguments"] = full_arguments
        return content

    @staticmethod
    def _normalized_resolution_request(
        card: ApprovalCardView,
        *,
        status: _ResolutionStatus,
        reason: str | None,
    ) -> tuple[DecisionStatus, str | None, bool]:
        """Expire a card past its deadline, and deny an approval no reviewer could see in full."""
        if card.expires_at_ns is not None and card.expires_at_ns <= time.time_ns():
            return "expired", TIMEOUT_REASON, False
        if status == "approved" and not card.approvable:
            return "denied", _DEFAULT_TRUNCATED_APPROVAL_REASON, True
        return status, reason, False


def approval_card_store(journal: Callable[[], EventJournalStore], runtime_paths: RuntimePaths) -> ApprovalDeliveryView:
    """Return the principal that keeps every approval's books: the owner account's, which needs no prepared account."""
    return journal().principal(journal_principal_id(ROUTER_AGENT_NAME, owner_matrix_id(runtime_paths)))


def get_approval_store() -> ApprovalManager | None:
    """Return the configured approval domain, if the runtime is ready."""
    return _MANAGER


def initialize_approval_store(
    runtime_paths: RuntimePaths,
    *,
    transport: ApprovalMatrixTransport,
    cards: ApprovalDeliveryView | None,
    recovery: ApprovalRecovery | None,
    config_getter: Callable[[], Config] | None = None,
) -> ApprovalManager:
    """Initialize the module-level approval domain for one runtime context, or rebind it after a reload.

    A rebind keeps the bound card store and recovery when it is given none, as before the Matrix accounts are prepared.
    """
    global _MANAGER
    if _MANAGER is not None and _MANAGER.runtime_paths.storage_root == runtime_paths.storage_root:
        _MANAGER.transport = transport
        if config_getter is not None:
            _MANAGER.config_getter = config_getter
        if cards is not None:
            _MANAGER.cards = cards
        if recovery is not None:
            _MANAGER.recovery = recovery
            recovery.bind(_MANAGER)
        return _MANAGER
    if _MANAGER is not None and _MANAGER._has_live_work():
        msg = "Cannot reinitialize approval store while a decision is committing"
        raise RuntimeError(msg)
    _MANAGER = ApprovalManager(runtime_paths, transport, cards=cards, recovery=recovery, config_getter=config_getter)
    return _MANAGER


async def shutdown_approval_manager() -> None:
    """Stop deadline scanning and release the process-local domain facade."""
    global _MANAGER
    manager = _MANAGER
    if manager is not None:
        try:
            await run_coroutine_until_complete(manager.shutdown())
        finally:
            _MANAGER = None
