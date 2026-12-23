"""Dispatch durable wakes and timers without holding database locks."""

from __future__ import annotations

import asyncio
from contextlib import suppress
from typing import TYPE_CHECKING

from mindroom.coordination.models import DispatchNotReadyError, MemberStatus
from mindroom.logging_config import get_logger

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Collection

    from mindroom.coordination.models import WakeClaim
    from mindroom.coordination.store import CoordinationStore
    from mindroom.tool_jobs.conversation_key import ConversationKey

logger = get_logger(__name__)


async def _wait(changed: asyncio.Event, seconds: float) -> None:
    with suppress(TimeoutError):
        await asyncio.wait_for(changed.wait(), seconds)


class WakeEngine:
    """Run timers and deliver claims to the host.

    Start the engine before any scope turn runs. Dispatch may be called again
    for an activation the host already accepted. The loop awaits
    ``on_owner_called``, so that callback must return quickly.
    """

    def __init__(
        self,
        store: CoordinationStore,
        dispatch_wake: Callable[[WakeClaim], Awaitable[None]],
        on_owner_called: Callable[[], Awaitable[None]],
        *,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
        wait: Callable[[asyncio.Event, float], Awaitable[None]] = _wait,
    ) -> None:
        self._store = store
        self._dispatch_wake = dispatch_wake
        self._on_owner_called = on_owner_called
        self._sleep = sleep
        self._wait = wait
        self._loop: asyncio.Task[None] | None = None
        self._dispatches: dict[str, asyncio.Task[None]] = {}
        self._accepted: set[str] = set()
        self._continuing: set[str] = set()
        self._changed = asyncio.Event()

    async def start(self, continuing: Collection[str]) -> None:
        """Recover interrupted work before polling for claims."""
        if self._loop is None:
            await asyncio.to_thread(self._store.recover, continuing)
            self._continuing = set(continuing)
            self._accepted.clear()
            self._loop = asyncio.create_task(self._run())

    async def stop(self) -> None:
        """Stop polling and cancel in-flight dispatch tasks."""
        if self._loop is not None:
            tasks = (self._loop, *self._dispatches.values())
            self._loop = None
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            self._dispatches.clear()

    def notify(self) -> None:
        """Look for persisted work without waiting for the next poll."""
        if self._loop is not None:
            self._changed.set()

    async def has_waiting_scope(self, key: ConversationKey) -> bool:
        """Check for a parked scope without blocking the job runtime."""
        return await asyncio.to_thread(self._store.has_waiting_scope, key)

    async def _fire_timers(self) -> bool:
        ok = True
        for scope in await asyncio.to_thread(self._store.due_scopes):
            try:
                await asyncio.to_thread(self._store.fire_timers, scope)
            except Exception:
                logger.exception("coordination_timer_failed", scope_id=scope)
                ok = False
        return ok

    def _offer(self, claims: tuple[WakeClaim, ...]) -> None:
        for activation, task in tuple(self._dispatches.items()):
            if task.done():
                del self._dispatches[activation]
                if not task.cancelled() and (error := task.exception()) is not None:
                    logger.error("coordination_dispatch_task_failed", activation_id=activation, exc_info=error)
        self._accepted.intersection_update(claim.activation_id for claim in claims)
        for claim in claims:
            activation = claim.activation_id
            if (
                activation not in self._accepted
                and activation not in self._continuing
                and activation not in self._dispatches
            ):
                self._dispatches[activation] = asyncio.create_task(self._dispatch(claim))

    async def _run(self) -> None:
        delay = 1
        previous: tuple[tuple[str, int], ...] = ()
        while True:
            self._changed.clear()
            try:
                healthy = await self._fire_timers()
                self._offer(await asyncio.to_thread(self._store.queued_claims))
                pending = await asyncio.to_thread(self._store.owner_calls)
                if pending and pending != previous:
                    await self._on_owner_called()
                previous = pending
                deadline = await asyncio.to_thread(self._store.earliest_deadline_ms)
            except Exception:
                logger.exception("coordination_poll_failed", retry_seconds=delay)
                healthy = False
            if not healthy:
                await self._wait(self._changed, delay)
                delay = min(delay * 2, 60)
                continue
            delay = 1
            seconds = 30.0 if deadline is None else min(30.0, (deadline - self._store.clock_ms()) / 1000)
            if seconds > 0:
                await self._wait(self._changed, seconds)

    async def _dispatch(self, claim: WakeClaim) -> None:
        failures = 0
        delay = 1
        while True:
            member = await asyncio.to_thread(self._store.get_member, claim.scope_id, claim.member_name)
            if (
                member.status != MemberStatus.QUEUED
                or member.active_activation_id != claim.activation_id
                or member.settling_activation_id is not None
            ):
                return
            if failures == 6:
                await asyncio.to_thread(
                    self._store.settle_activation,
                    claim.scope_id,
                    claim.member_name,
                    claim.activation_id,
                    outcome="failed",
                    error="wake dispatch failed",
                )
                self.notify()
                return
            try:
                await self._dispatch_wake(claim)
            except DispatchNotReadyError:
                pass
            except Exception:
                failures += 1
                logger.exception("coordination_dispatch_failed", activation_id=claim.activation_id, failures=failures)
                if failures == 6:
                    continue
            else:
                self._accepted.add(claim.activation_id)
                return
            await self._sleep(delay)
            delay = min(delay * 2, 60)
