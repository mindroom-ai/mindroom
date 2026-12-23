"""Offer durable wakes in one pass of the host's job loop."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING

from mindroom.coordination.models import DispatchNotReadyError
from mindroom.logging_config import get_logger

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Collection

    from mindroom.coordination.models import WakeClaim
    from mindroom.coordination.store import CoordinationStore

__all__ = ["WakeDispatcher"]

logger = get_logger(__name__)


class WakeDispatcher:
    """Offer queued turns after the host recovers interrupted work.

    The host calls one pass at a time. Dispatch admission should return quickly
    and may be called again for an activation the host already accepted.
    """

    def __init__(
        self,
        store: CoordinationStore,
        dispatch_wake: Callable[[WakeClaim], Awaitable[None]],
        continuing: Collection[str] = (),
    ) -> None:
        self._store = store
        self._dispatch_wake = dispatch_wake
        self._continuing = frozenset(continuing)
        self._accepted: set[str] = set()
        self._retries: dict[str, tuple[int, int]] = {}

    async def run(self) -> None:
        """Fire due timers, then offer every claim that can start."""
        for scope in await asyncio.to_thread(self._store.due_scopes):
            try:
                await asyncio.to_thread(self._store.fire_timers, scope)
            except Exception:
                logger.exception("coordination_timer_failed", scope_id=scope)
        claims = await asyncio.to_thread(self._store.queued_claims)
        queued = {claim.activation_id for claim in claims}
        self._accepted.intersection_update(queued)
        self._retries = {key: retry for key, retry in self._retries.items() if key in queued}
        now = self._store.clock_ms()
        offers = [
            claim
            for claim in claims
            if claim.activation_id not in self._continuing
            and claim.activation_id not in self._accepted
            and self._retries.get(claim.activation_id, (0, now))[1] <= now
        ]
        results = await asyncio.gather(*(self._offer(claim) for claim in offers), return_exceptions=True)
        for claim, result in zip(offers, results, strict=True):
            if isinstance(result, BaseException):
                logger.error("coordination_offer_failed", activation_id=claim.activation_id, exc_info=result)

    async def _offer(self, claim: WakeClaim) -> None:
        activation = claim.activation_id
        failures, _ = self._retries.get(activation, (0, 0))
        if failures < 6:
            try:
                await self._dispatch_wake(claim)
            except DispatchNotReadyError:
                return
            except Exception:
                failures += 1
                retry_at = self._store.clock_ms() + (1_000 << (failures - 1) if failures < 6 else 0)
                self._retries[activation] = (failures, retry_at)
                logger.exception("coordination_dispatch_failed", activation_id=activation, failures=failures)
                if failures < 6:
                    return
            else:
                self._accepted.add(activation)
                self._retries.pop(activation, None)
                return
        await asyncio.to_thread(
            self._store.settle_activation,
            claim.scope_id,
            claim.member_name,
            activation,
            outcome="failed",
            error="wake dispatch failed",
        )
