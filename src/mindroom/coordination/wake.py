"""Dispatch durable wakes and timers without holding database locks."""

from __future__ import annotations

import asyncio
import logging
from contextlib import suppress
from typing import TYPE_CHECKING

from mindroom.coordination.models import DispatchNotReadyError, MemberStatus, StaleActivationError

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Collection, Iterable

    from mindroom.coordination.models import Effects, WakeClaim
    from mindroom.coordination.store import CoordinationStore
    from mindroom.tool_jobs.conversation_key import ConversationKey

logger = logging.getLogger(__name__)


class WakeEngine:
    """Run timers and deliver claims to the host."""

    def __init__(
        self,
        store: CoordinationStore,
        dispatch_wake: Callable[[WakeClaim], Awaitable[None]],
        on_owner_called: Callable[[], Awaitable[None]] | None = None,
        *,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        self._store = store
        self._dispatch_wake = dispatch_wake
        self._on_owner_called = on_owner_called
        self._sleep = sleep
        self._timer: asyncio.Future[None] | None = None
        self._tasks: set[asyncio.Future[None]] = set()
        self._dispatching: set[WakeClaim] = set()
        self._renotified: set[WakeClaim] = set()
        self._changed = asyncio.Event()

    async def start(self, continuing: Collection[str]) -> None:
        """Recover interrupted work and start watching deadlines."""
        if self._timer is None:
            recovered = await asyncio.to_thread(self._store.recover, continuing)
            pending = await asyncio.to_thread(self._store.owner_calls)
            self._timer = self._spawn(self._timers())
            if pending:
                self.notify_owner()
            for result in recovered:
                self.notify_claims(result.wakes)

    async def stop(self) -> None:
        """Stop watching deadlines and cancel dispatch attempts."""
        self._timer = None
        tasks = tuple(self._tasks)
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

    async def has_waiting_scope(self, key: ConversationKey) -> bool:
        """Check for a parked scope without blocking the job runtime."""
        return await asyncio.to_thread(self._store.has_waiting_scope, key)

    def notify_claims(self, claims: Iterable[WakeClaim]) -> None:
        """Dispatch new claims and refresh the next deadline, even with no claims."""
        self._changed.set()
        for claim in claims:
            if claim in self._dispatching:
                self._renotified.add(claim)
            else:
                self._dispatching.add(claim)
                self._spawn(self._dispatch(claim))

    def notify_owner(self) -> None:
        """Prompt the host to read pending owner calls."""
        if self._on_owner_called is not None:
            self._spawn(self._on_owner_called())

    def _spawn(self, work: Awaitable[None]) -> asyncio.Future[None]:
        task = asyncio.ensure_future(work)
        self._tasks.add(task)
        task.add_done_callback(self._done)
        return task

    def _done(self, task: asyncio.Future[None]) -> None:
        self._tasks.discard(task)
        if not task.cancelled() and (error := task.exception()) is not None:
            logger.error("Coordination task failed", exc_info=error)

    def _notify(self, result: Effects) -> None:
        self.notify_claims(result.wakes)
        if result.calls_owner:
            self.notify_owner()

    async def _timers(self) -> None:
        while True:
            self._changed.clear()
            for result in await asyncio.to_thread(self._store.fire_due_timers):
                self._notify(result)
            deadline = await asyncio.to_thread(self._store.earliest_deadline_ms)
            if deadline is None:
                await self._changed.wait()
            else:
                timeout = (deadline - self._store.clock_ms()) / 1000
                if timeout > 0:
                    with suppress(TimeoutError):
                        await asyncio.wait_for(self._changed.wait(), timeout)

    async def _dispatch(self, claim: WakeClaim) -> None:  # noqa: C901 - Keep retry and notification ordering together.
        blocked = False
        failures = 0
        delay = 1
        try:
            while True:
                member = await asyncio.to_thread(self._store.get_member, claim.scope_id, claim.member_name)
                if member.status != MemberStatus.QUEUED or member.active_activation_id != claim.activation_id:
                    return
                if member.settling_activation_id is not None:
                    blocked = True
                    return
                if failures >= 6:
                    try:
                        result = await asyncio.to_thread(
                            self._store.settle_activation,
                            claim.scope_id,
                            claim.member_name,
                            claim.activation_id,
                            outcome="failed",
                            error="wake dispatch failed",
                        )
                    except StaleActivationError:
                        return
                    self._notify(result)
                    return
                try:
                    await self._dispatch_wake(claim)
                except DispatchNotReadyError:
                    pass
                except Exception:
                    logger.exception("Wake dispatch failed for %s in %s", claim.member_name, claim.scope_id)
                    failures += 1
                else:
                    return
                if failures < 6:
                    await self._sleep(delay)
                    delay = min(delay * 2, 60)
        finally:
            self._dispatching.discard(claim)
            renotified = claim in self._renotified
            self._renotified.discard(claim)
            if blocked and renotified and self._timer is not None:
                # Settlement may have committed while the earlier read was in flight.
                self.notify_claims((claim,))
