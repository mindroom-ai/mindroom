"""Supervised reminder delivery for both standalone and API-serving runtimes."""

from __future__ import annotations

import asyncio
import contextlib
import sqlite3
from typing import TYPE_CHECKING, Any
from uuid import uuid4

from mindroom.background_tasks import SupervisedLoop, retry_delay_seconds, wait_for_future_until_complete
from mindroom.logging_config import get_logger
from mindroom.reminders.delivery import ReminderDelivery
from mindroom.reminders.models import DeliveryError
from mindroom.reminders.store import RETENTION_MS, ReminderStore

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Mapping

    import nio

    from mindroom.bot import AgentBot
    from mindroom.config.main import Config
    from mindroom.reminders.models import ReminderRecord

__all__ = ["ReminderRuntimeService"]

logger = get_logger(__name__)
_MAX_SLEEP_SECONDS = 15
_DELIVERY_TIMEOUT_SECONDS = 90  # Leave time to settle before a second worker can acquire the lease.
_PRUNE_INTERVAL_MS = 86_400_000


class ReminderRuntimeService:
    """Claim, privately deliver and settle one reminder at a time."""

    name = "reminders"

    def __init__(
        self,
        store: ReminderStore,
        bots: Callable[[], Mapping[str, AgentBot]],
        send_message: Callable[[nio.AsyncClient, str, dict[str, Any], str], Awaitable[bool]],
    ) -> None:
        self._store = store
        self._bots = bots
        self._delivery = ReminderDelivery(store, send_message)
        self._owner = uuid4().hex
        self._wake = asyncio.Event()
        self._loop = SupervisedLoop(self.name, self._run)

    async def sync(self, config: Config) -> None:  # noqa: ARG002 - the bot provider always sees the published fleet
        """Start once and reconsider waiting work after a config reload."""
        self._loop.start()
        self.notify_work()

    async def stop(self) -> None:
        """Stop scanning and release any in-flight claim."""
        await self._loop.stop()

    def notify_work(self) -> None:
        """Wake the scheduler after a reminder is added or rescheduled."""
        self._wake.set()

    async def dm_room_ids(self) -> set[str] | None:
        """Return room exclusions, or None if invite reconciliation cannot safely read them."""
        try:
            return await self._store.dm_room_ids()
        except (sqlite3.Error, OSError):
            logger.warning("reminder_dm_rooms_read_failed", exc_info=True)
            return None

    async def _run(self) -> None:
        next_prune = 0
        while True:
            self._wake.clear()
            now = self._store.clock()
            if now >= next_prune:
                await self._store.prune_terminal(now - RETENTION_MS)
                next_prune = now + _PRUNE_INTERVAL_MS
            if await self._deliver_due(now):
                continue
            due = await self._store.next_due_ms()
            delay = _MAX_SLEEP_SECONDS if due is None else min(_MAX_SLEEP_SECONDS, (due - self._store.clock()) / 1000)
            if delay > 0:
                with contextlib.suppress(TimeoutError):
                    await asyncio.wait_for(self._wake.wait(), delay)

    async def _deliver_due(self, now_ms: int) -> bool:
        claim = asyncio.create_task(self._store.claim_due(now_ms, self._owner))
        try:
            record = await wait_for_future_until_complete(claim)
            if record is None:
                return False
            await self._deliver(record)
        except asyncio.CancelledError:
            # The claim may have committed while shutdown was cancelling its waiter.
            if not claim.cancelled() and claim.exception() is None and (record := claim.result()) is not None:
                assert record.lease_token is not None
                await self._store.release_on_shutdown(record.reminder_id, record.lease_token)
            raise
        return True

    async def _deliver(self, record: ReminderRecord) -> None:
        assert record.lease_token is not None
        try:
            async with asyncio.timeout(_DELIVERY_TIMEOUT_SECONDS):
                failure = await self._delivery.send(record, self._bots())
        except TimeoutError:
            failure = DeliveryError.SEND_FAILED
        if failure is None:
            await self._store.mark_delivered(record.reminder_id, record.lease_token)
        elif failure is DeliveryError.REPLAY_UNSAFE:
            logger.warning("reminder_replay_refused", reminder_id=record.reminder_id)
            await self._store.mark_failed(record.reminder_id, record.lease_token, failure)
        else:
            delay_ms = int(1000 * retry_delay_seconds(record.attempts, initial_delay_seconds=5, max_delay_seconds=300))
            await self._store.mark_retry(record.reminder_id, record.lease_token, failure, delay_ms)
