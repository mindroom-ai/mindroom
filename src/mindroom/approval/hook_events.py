"""Emit ``approval:requested`` when a tool-approval card is first shown and ``approval:decided`` when it is decided."""

from __future__ import annotations

import asyncio
import json
from contextvars import Context
from dataclasses import dataclass, field
from datetime import datetime
from typing import TYPE_CHECKING

from mindroom.approval.events import card_approvable
from mindroom.event_journal import TIMEOUT_REASON
from mindroom.event_journal.approval_signals import DecidedCard
from mindroom.hooks import (
    EVENT_APPROVAL_DECIDED,
    EVENT_APPROVAL_REQUESTED,
    ApprovalDecidedContext,
    ApprovalDecisionInfo,
    ApprovalOutcome,
    ApprovalRequestedContext,
    ApprovalRequestInfo,
    emit,
)
from mindroom.logging_config import get_logger
from mindroom.turn_restrictions import turn_restrictions_from_trusted_content

if TYPE_CHECKING:
    from collections.abc import Callable

    from mindroom.event_journal.approval_signals import ApprovalSignals, ShownCard
    from mindroom.runtime_protocols import OrchestratorRuntime
    from mindroom.turn_restrictions import TurnRestrictions

logger = get_logger(__name__)

_MAX_PENDING_EMISSIONS = 256


@dataclass
class ApprovalHookEvents:
    """Emit the approval events of one runtime's card store one at a time, in the order the cards committed.

    Both events come from the store's committed writes, so a card a reply pauses for and a card a background job
    posts are reported alike, and a card shown or decided before a restart is not reported again after it.
    """

    runtime: OrchestratorRuntime
    _signals: ApprovalSignals | None = field(default=None, init=False, repr=False)
    _stops: tuple[Callable[[], None], ...] = field(default=(), init=False, repr=False)
    _pending: asyncio.Queue[
        tuple[str, ApprovalRequestInfo | ApprovalDecisionInfo, dict[str, str | None], TurnRestrictions]
    ] = field(
        default_factory=lambda: asyncio.Queue(maxsize=_MAX_PENDING_EMISSIONS),
        init=False,
        repr=False,
    )
    _worker: asyncio.Task[None] | None = field(default=None, init=False, repr=False)
    _closed: bool = field(default=False, init=False, repr=False)

    def follow(self, signals: ApprovalSignals) -> None:
        """Follow one card store's signals, instead of any store followed before."""
        self._closed = False
        if signals is self._signals:
            return
        self._stop_following()
        self._signals = signals
        self._stops = (signals.follow_shown_cards(self._on_card), signals.follow_decided_cards(self._on_card))

    async def close(self) -> None:
        """Stop following signals and drop emissions not yet run."""
        self._closed = True
        self._stop_following()
        worker, self._worker = self._worker, None
        if worker is not None:
            worker.cancel()
            await asyncio.gather(worker, return_exceptions=True)
        while not self._pending.empty():
            self._pending.get_nowait()

    def _stop_following(self) -> None:
        for stop in self._stops:
            stop()
        self._stops = ()
        self._signals = None

    def _on_card(self, card: ShownCard | DecidedCard) -> None:
        # A card decided before Matrix showed it was never reported as requested.
        card_event_id = card.card_event_id
        if card_event_id is None:
            return
        event_name = EVENT_APPROVAL_DECIDED if isinstance(card, DecidedCard) else EVENT_APPROVAL_REQUESTED
        if self._closed or not self.runtime.service_hook_bindings().registry.has_hooks(event_name):
            return
        approval_id = card.delivery_id
        try:
            payload = _decision_info(card, card_event_id) if isinstance(card, DecidedCard) else _request_info(card)
            restrictions = turn_restrictions_from_trusted_content(card.payload).derived()
            self._pending.put_nowait((event_name, payload, _scope(card), restrictions))
        except asyncio.QueueFull:
            logger.warning("approval_hook_emission_dropped", event_name=event_name, approval_id=approval_id)
            return
        except (KeyError, TypeError, ValueError):
            logger.warning(
                "approval_hook_card_unreadable",
                event_name=event_name,
                approval_id=approval_id,
                exc_info=True,
            )
            return
        if self._worker is None or self._worker.done():
            # A fresh context, so no turn or tool call the signal committed in leaks into the hooks.
            self._worker = asyncio.create_task(self._run(), name="approval_hook_events", context=Context())

    async def _run(self) -> None:
        while not self._closed:
            event_name, payload, scope, restrictions = await self._pending.get()
            approval_id = payload.approval_id
            try:
                bindings = self.runtime.service_hook_bindings()
                if not bindings.registry.has_hooks(event_name):
                    continue
                base = bindings.context_kwargs(
                    event_name,
                    config=self.runtime.config,
                    runtime_paths=self.runtime.runtime_paths,
                    correlation_id=f"{event_name}:{approval_id}",
                )
                base.update(scope)
                base["_turn_restrictions"] = restrictions
                context = (
                    ApprovalRequestedContext(**base, approval=payload)
                    if isinstance(payload, ApprovalRequestInfo)
                    else ApprovalDecidedContext(**base, decision=payload)
                )
                await emit(bindings.registry, event_name, context, should_continue=lambda: not self._closed)
            except asyncio.CancelledError:
                task = asyncio.current_task()
                if self._closed or (task is not None and task.cancelling()):
                    raise
                logger.warning("approval_hook_emission_cancelled", event_name=event_name, approval_id=approval_id)
            except Exception:
                logger.exception("approval_hook_dispatch_failed", event_name=event_name, approval_id=approval_id)


def _optional_str(value: object) -> str | None:
    return value if isinstance(value, str) and value else None


def _scope(card: ShownCard | DecidedCard) -> dict[str, str | None]:
    """Return the agent, room, and thread that ``agents`` and ``rooms`` filters match a card's hooks by."""
    return {
        "agent_name": _optional_str(card.payload.get("agent_name")),
        "room_id": card.room_id,
        "thread_id": _optional_str(card.payload.get("thread_id")),
    }


def _request_info(card: ShownCard) -> ApprovalRequestInfo:
    payload = card.payload
    options = payload.get("auto_approve_options", ())
    approvable = card_approvable(payload)
    raw_scheduled_for = _optional_str(payload.get("scheduled_for"))
    return ApprovalRequestInfo(
        approval_id=card.delivery_id,
        card_event_id=card.card_event_id,
        tool_name=str(payload["tool_name"]),
        requester_id=str(payload["approver_user_id"]),
        arguments_preview=json.dumps(payload.get("arguments", {}), ensure_ascii=False, separators=(",", ":")),
        arguments_truncated=bool(payload.get("arguments_truncated", False)),
        approvable=approvable,
        auto_approve_minutes=tuple(seconds // 60 for seconds in options if isinstance(seconds, int))
        if approvable
        else (),
        expires_at=datetime.fromisoformat(str(payload["expires_at"])),
        scheduled_for=None if raw_scheduled_for is None else datetime.fromisoformat(raw_scheduled_for),
    )


def _outcome(card: DecidedCard) -> ApprovalOutcome:
    if card.status == "approved":
        return ApprovalOutcome.APPROVED
    if card.status == "denied" and card.resolved_by is not None:
        return ApprovalOutcome.DENIED
    if card.status == "expired" and card.reason == TIMEOUT_REASON:
        return ApprovalOutcome.EXPIRED
    # Ended by MindRoom, such as a stopped reply, a cancelled job, or a departed agent.
    return ApprovalOutcome.CANCELLED


def _decision_info(card: DecidedCard, card_event_id: str) -> ApprovalDecisionInfo:
    return ApprovalDecisionInfo(
        approval_id=card.delivery_id,
        card_event_id=card_event_id,
        tool_name=str(card.payload["tool_name"]),
        outcome=_outcome(card),
        reason=card.reason,
        decided_by=card.resolved_by,
        created_timed_grant=card.created_grant,
    )
