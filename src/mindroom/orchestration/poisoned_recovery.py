"""Recover dead Matrix client generations through the serialized runtime apply path."""

from __future__ import annotations

import asyncio
import time
from contextlib import suppress
from contextvars import Context
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, NamedTuple

from mindroom.background_tasks import create_background_task, retry_delay_seconds
from mindroom.constants import ROUTER_AGENT_NAME
from mindroom.logging_config import get_logger

from .runtime import (
    STARTUP_RETRY_INITIAL_DELAY_SECONDS,
    STARTUP_RETRY_MAX_DELAY_SECONDS,
    is_permanent_startup_error,
    run_with_retry,
)

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Iterable
    from contextlib import AbstractAsyncContextManager

    from mindroom.bot import AgentBot
    from mindroom.orchestration.config_lifecycle import ConfigReloadLifecycle
    from mindroom.orchestration.entity_fleet import EntityFleet
    from mindroom.orchestration.rooms import RoomSetup

logger = get_logger(__name__)


class _PendingReplacement(NamedTuple):
    ready_at: float
    expected_bot: AgentBot | None  # None means the previous stop succeeded but rebuilding the slot did not.


@dataclass
class PoisonedEntityRecovery:
    """Own a single queue for poisoned generations and the detached retries they need."""

    fleet: EntityFleet
    config_reload: ConfigReloadLifecycle
    rooms: RoomSetup
    is_running: Callable[[], bool]
    is_ready: Callable[[], bool]
    is_configured: Callable[[str], bool]
    pause_maintenance: Callable[[], AbstractAsyncContextManager[bool]]
    running_bots: Callable[[Iterable[str]], list[AgentBot]]
    set_up_rooms_then_bind: Callable[[list[AgentBot]], Awaitable[None]]
    bind_trigger_runtimes: Callable[[], None]
    _pending: dict[str, _PendingReplacement] = field(default_factory=dict, init=False, repr=False)
    _attempts: dict[str, tuple[int, float]] = field(default_factory=dict, init=False, repr=False)
    _wake: asyncio.Event = field(default_factory=asyncio.Event, init=False, repr=False)
    _task: asyncio.Task[None] | None = field(default=None, init=False, repr=False)
    _room_retries: set[asyncio.Task[None]] = field(default_factory=set, init=False, repr=False)

    def notify(self, bot: AgentBot) -> None:
        """Hand replacement off the sync task, which stopping the old generation cancels."""
        name = bot.agent_name
        if not self.is_running() or self.fleet.bots.get(name) is not bot:
            return
        if (pending := self._pending.get(name)) is not None and pending.expected_bot is bot:
            return  # Also covers a coalesced entry currently being replaced.
        self._queue(name, bot, now=time.monotonic())
        self._wake.set()
        if self._task is None:
            self._task = create_background_task(self._run(), name="poison_recovery", owner=self, context=Context())

    def cancel(self) -> None:
        """Interrupt replacement before it can start a successor during shutdown; the caller drains this owner."""
        self._pending.clear()
        self._attempts.clear()
        if self._task is not None:
            self._task.cancel()
            self._task = None
        for task in self._room_retries:
            task.cancel()

    def _queue(self, name: str, bot: AgentBot | None, *, now: float, failed: bool = False) -> None:
        attempts, last_attempt = self._attempts.get(name, (0, now))
        if not failed and now - last_attempt >= STARTUP_RETRY_MAX_DELAY_SECONDS:
            attempts = 0
        delay = (
            retry_delay_seconds(
                attempts,
                initial_delay_seconds=STARTUP_RETRY_INITIAL_DELAY_SECONDS,
                max_delay_seconds=STARTUP_RETRY_MAX_DELAY_SECONDS,
            )
            if attempts
            else 0.0
        )
        self._attempts[name] = (attempts + 1, now)
        self._pending[name] = _PendingReplacement(now + delay, bot)

    def _is_actionable(self, name: str, bot: AgentBot | None) -> bool:
        current = self.fleet.bots.get(name)
        if bot is None:
            return current is None and self.is_configured(name)
        return current is bot and bot.matrix_session_poisoned is True

    def _request_is_current(self) -> bool:
        """Prune stale requests under the admission apply lock before interrupting exports."""
        if not self.is_running():
            return False
        for name, entry in tuple(self._pending.items()):
            if not self._is_actionable(name, entry.expected_bot):
                del self._pending[name]
        now = time.monotonic()
        # A peer's sync may not have reported the same disk failure yet. Never bypass its queued backoff.
        for name, bot in self.fleet.bots.items():
            if name not in self._pending and bot.matrix_session_poisoned is True:
                self._queue(name, bot, now=now)
        for name in self._attempts.keys() - self.fleet.names - self._pending.keys():
            del self._attempts[name]
        return any(entry.ready_at <= now for entry in self._pending.values())

    async def _run(self) -> None:
        try:
            while self.is_running() and self._pending:
                wait = min(entry.ready_at for entry in self._pending.values()) - time.monotonic()
                if wait > 0:
                    self._wake.clear()
                    with suppress(TimeoutError):
                        await asyncio.wait_for(self._wake.wait(), timeout=wait)
                    continue
                await asyncio.sleep(0)  # Coalesce simultaneous poison notifications.
                changed, retry_rooms = False, ()

                async def apply() -> None:
                    nonlocal changed, retry_rooms
                    changed, retry_rooms = await self._apply()

                await self.config_reload.apply_with_response_admission(
                    apply,
                    operation_name="poisoned Matrix session recovery",
                    request_is_current=self._request_is_current,
                    wait_for_idle=False,
                )
                if retry_rooms and self.is_running():
                    self._schedule_room_retry(retry_rooms)
                if changed:
                    await self._publish_if_ready()
        finally:
            if self._task is asyncio.current_task():
                self._task = None

    async def _apply(self) -> tuple[bool, tuple[str, ...]]:
        async with self.config_reload.config_update_lock:
            if not self.is_running():
                return False, ()
            now = time.monotonic()
            due = {name: entry for name, entry in self._pending.items() if entry.ready_at <= now}
            started: list[AgentBot] = []
            changed = False
            async with self.pause_maintenance():
                for name in sorted(due, key=lambda name: (name != ROUTER_AGENT_NAME, name)):
                    if not self.is_running():
                        break
                    changed |= await self._replace(name, due[name], started)
                # Startup maintenance owns the first room setup and trigger binding.
                if self.is_running() and self.is_ready():
                    try:
                        await self.set_up_rooms_then_bind(started)
                    except Exception as exc:
                        logger.warning("poisoned_entity_room_setup_failed", exc_info=True)
                        if not is_permanent_startup_error(exc):
                            return changed, tuple(bot.agent_name for bot in started)
            return changed, ()

    async def _replace(self, name: str, entry: _PendingReplacement, started: list[AgentBot]) -> bool:
        if self._pending.get(name) is not entry:
            return False  # A newer generation's notification keeps its own due time.
        bot = entry.expected_bot
        if not self._is_actionable(name, bot):
            del self._pending[name]
            return False
        # Refresh the attempt time when actually trying, not just when scheduling the backoff.
        self._attempts[name] = (self._attempts[name][0], time.monotonic())
        try:
            if bot is None:
                await self.fleet.create([name])
                results = await self.fleet.start([name])
            else:
                results = await self.fleet.replace([name])
        except Exception:
            logger.exception("poisoned_entity_replacement_failed", agent=name)
            if self.is_running() and self._pending.get(name) is entry:
                current = self.fleet.bots.get(name)
                if (current is bot or current is None) and self._is_actionable(name, current):
                    self._queue(name, current, now=time.monotonic(), failed=True)
            return False
        finally:
            # A successor can poison while fleet.start() publishes. Don't erase that notification.
            if self._pending.get(name) is entry:
                del self._pending[name]
        started.extend(results.started_bots)
        return True

    def _schedule_room_retry(self, names: tuple[str, ...]) -> None:
        async def reconcile() -> None:
            if self.is_running() and (bots := self.running_bots(names)):
                await self.rooms.setup(bots)
                self.bind_trigger_runtimes()
                await self._publish_if_ready()

        task = create_background_task(
            run_with_retry(
                "Updating rooms after poisoned Matrix session recovery",
                reconcile,
                permanent_error_check=is_permanent_startup_error,
                update_runtime_state=False,
            ),
            name="poisoned_entity_room_setup_retry",
            owner=self,
            context=Context(),
        )
        self._room_retries.add(task)
        task.add_done_callback(self._room_retries.discard, context=Context())

    async def _publish_if_ready(self) -> None:
        if self.is_running() and self.is_ready() and not self.config_reload.response_admission_gate.closed:
            await self.rooms.publish_room_state()
