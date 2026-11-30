"""Emit ``approval:requested`` when a tool-approval card is first shown and ``approval:decided`` when it is decided."""

from __future__ import annotations

import asyncio
import json
from contextvars import Context
from dataclasses import dataclass, field
from datetime import datetime
from typing import TYPE_CHECKING, Any

from mindroom.event_journal import TIMEOUT_REASON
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

if TYPE_CHECKING:
    from collections.abc import Callable

    from mindroom.event_journal.approval_signals import ApprovalSignals, DecidedCard, ShownCard
    from mindroom.hooks import HookContext, HookRegistry
    from mindroom.runtime_protocols import OrchestratorRuntime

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
    _pending: asyncio.Queue[tuple[HookRegistry, str, HookContext]] = field(
        default_factory=lambda: asyncio.Queue(maxsize=_MAX_PENDING_EMISSIONS),
        init=False,
        repr=False,
    )
    _worker: asyncio.Task[None] | None = field(default=None, init=False, repr=False)

    def follow(self, signals: ApprovalSignals) -> None:
        """Follow one card store's signals, instead of any store followed before."""
        if signals is self._signals:
            return
        self._stop_following()
        self._signals = signals
        self._stops = (signals.follow_shown_cards(self._shown), signals.follow_decided_cards(self._decided))

    async def close(self) -> None:
        """Stop following signals and drop emissions not yet run."""
        self._stop_following()
        worker, self._worker = self._worker, None
        if worker is not None:
            worker.cancel()
            await asyncio.gather(worker, return_exceptions=True)

    def _stop_following(self) -> None:
        for stop in self._stops:
            stop()
        self._stops = ()
        self._signals = None

    def _shown(self, card: ShownCard) -> None:
        self._enqueue(
            EVENT_APPROVAL_REQUESTED,
            card.delivery_id,
            lambda base: ApprovalRequestedContext(**base, approval=_request_info(card), **_scope(card)),
        )

    def _decided(self, card: DecidedCard) -> None:
        # A card decided before Matrix showed it was never reported as requested.
        card_event_id = card.card_event_id
        if card_event_id is None:
            return
        self._enqueue(
            EVENT_APPROVAL_DECIDED,
            card.delivery_id,
            lambda base: ApprovalDecidedContext(
                **base,
                decision=_decision_info(card, card_event_id),
                **_scope(card),
            ),
        )

    def _enqueue(self, event_name: str, approval_id: str, build: Callable[[dict[str, Any]], HookContext]) -> None:
        bindings = self.runtime.service_hook_bindings()
        if not bindings.registry.has_hooks(event_name):
            return
        base = bindings.context_kwargs(
            event_name,
            config=self.runtime.config,
            runtime_paths=self.runtime.runtime_paths,
            correlation_id=f"{event_name}:{approval_id}",
        )
        try:
            self._pending.put_nowait((bindings.registry, event_name, build(base)))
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
        while True:
            registry, event_name, context = await self._pending.get()
            await emit(registry, event_name, context)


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
    return ApprovalRequestInfo(
        approval_id=card.delivery_id,
        card_event_id=card.card_event_id,
        tool_name=str(payload["tool_name"]),
        requester_id=str(payload["approver_user_id"]),
        arguments_preview=json.dumps(payload.get("arguments", {}), ensure_ascii=False, separators=(",", ":")),
        auto_approve_minutes=tuple(seconds // 60 for seconds in options if isinstance(seconds, int)),
        expires_at=datetime.fromisoformat(str(payload["expires_at"])),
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
