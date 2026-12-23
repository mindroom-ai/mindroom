"""Dispatch durable wakes and timers without holding database locks."""

from __future__ import annotations

import asyncio
from contextlib import suppress
from typing import TYPE_CHECKING

from mindroom.coordination.models import DispatchNotReadyError, Effects, MemberStatus, StaleActivationError
from mindroom.logging_config import get_logger

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Collection

    from mindroom.coordination.models import WakeClaim
    from mindroom.coordination.store import CoordinationStore
    from mindroom.tool_jobs.conversation_key import ConversationKey

logger = get_logger(__name__)


class WakeEngine:
    """Run timers and deliver claims to the host.

    The host starts the engine before any turn of a scope runs. It must accept
    that dispatch_wake may be called again for an activation it already accepted.
    """

    def __init__(
        self,
        store: CoordinationStore,
        dispatch_wake: Callable[[WakeClaim], Awaitable[None]],
        on_owner_called: Callable[[], Awaitable[None]],
        *,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        self._store = store
        self._dispatch_wake = dispatch_wake
        self._on_owner_called = on_owner_called
        self._sleep = sleep
        self._timer: asyncio.Future[None] | None = None
        self._tasks: set[asyncio.Future[None]] = set()
        self._renotified: dict[WakeClaim, bool] = {}
        self._changed = asyncio.Event()

    async def start(self, continuing: Collection[str]) -> None:
        """Recover interrupted work before accepting notifications."""
        if self._timer is None:
            recovered = await asyncio.to_thread(self._store.recover, continuing)
            pending = await asyncio.to_thread(self._store.owner_calls)
            self._timer = self._spawn(self._timers())
            wakes = tuple(claim for result in recovered for claim in result.wakes)
            self.notify(Effects(wakes=wakes, calls_owner=bool(pending)))

    async def stop(self) -> None:
        """Stop watching deadlines and cancel dispatch attempts."""
        self._timer = None
        tasks = tuple(self._tasks)
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        self._renotified.clear()

    async def has_waiting_scope(self, key: ConversationKey) -> bool:
        """Check for a parked scope without blocking the job runtime."""
        return await asyncio.to_thread(self._store.has_waiting_scope, key)

    def notify(self, effects: Effects) -> None:
        """Deliver committed work and refresh the next deadline while running."""
        if self._timer is None:
            return
        self._changed.set()
        for claim in effects.wakes:
            if claim in self._renotified:
                self._renotified[claim] = True
            else:
                self._renotified[claim] = False
                self._spawn(self._dispatch(claim))
        if effects.calls_owner:
            self._spawn(self._call_owner())

    async def _call_owner(self) -> None:
        await self._on_owner_called()

    def _spawn(self, work: Awaitable[None]) -> asyncio.Future[None]:
        task = asyncio.ensure_future(work)
        self._tasks.add(task)
        task.add_done_callback(self._done)
        return task

    def _done(self, task: asyncio.Future[None]) -> None:
        self._tasks.discard(task)
        if not task.cancelled() and (error := task.exception()) is not None:
            logger.error("coordination_task_failed", exc_info=error)

    async def _timers(self) -> None:
        delay = 1
        while True:
            self._changed.clear()
            scope_id = None
            try:
                for scope_id in await asyncio.to_thread(self._store.due_scopes):
                    self.notify(await asyncio.to_thread(self._store.fire_timers, scope_id))
                scope_id = None
                deadline = await asyncio.to_thread(self._store.earliest_deadline_ms)
            except Exception:
                logger.exception("coordination_timer_store_failed", scope_id=scope_id, retry_seconds=delay)
                await self._sleep(delay)
                delay = min(delay * 2, 60)
                continue
            delay = 1
            timeout = None if deadline is None else (deadline - self._store.clock_ms()) / 1000
            if timeout is None or timeout > 0:
                with suppress(TimeoutError):
                    await asyncio.wait_for(self._changed.wait(), timeout)

    async def _dispatch(self, claim: WakeClaim) -> None:  # noqa: C901, PLR0912 - Keep retry and notification ordering together.
        failures = 0
        delay = 1
        log = logger.bind(scope_id=claim.scope_id, member_name=claim.member_name, activation_id=claim.activation_id)
        try:
            while True:
                self._renotified[claim] = False
                try:
                    member = await asyncio.to_thread(self._store.get_member, claim.scope_id, claim.member_name)
                    if member.status != MemberStatus.QUEUED or member.active_activation_id != claim.activation_id:
                        return
                    if member.settling_activation_id is not None:
                        if self._renotified[claim]:
                            continue
                        return
                    if failures == 6:
                        result = await asyncio.to_thread(
                            self._store.settle_activation,
                            claim.scope_id,
                            claim.member_name,
                            claim.activation_id,
                            outcome="failed",
                            error="wake dispatch failed",
                        )
                        self.notify(result)
                        return
                except StaleActivationError:
                    return
                except Exception:
                    log.exception("coordination_dispatch_store_failed", retry_seconds=delay)
                else:
                    try:
                        await self._dispatch_wake(claim)
                    except DispatchNotReadyError:
                        pass
                    except Exception:
                        failures += 1
                        log.exception("coordination_wake_dispatch_failed", failures=failures)
                        if failures == 6:
                            continue
                    else:
                        return
                await self._sleep(delay)
                delay = min(delay * 2, 60)
        finally:
            self._renotified.pop(claim, None)
