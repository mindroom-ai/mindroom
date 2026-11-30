"""Coalesce poisoned Matrix generations for fleet replacement under runtime admission."""

from __future__ import annotations

import asyncio
import time
from contextlib import suppress
from contextvars import Context
from dataclasses import dataclass, field
from functools import partial
from math import inf
from typing import TYPE_CHECKING

from mindroom.background_tasks import create_background_task, retry_delay_seconds
from mindroom.constants import ROUTER_AGENT_NAME
from mindroom.logging_config import get_logger

from .runtime import STARTUP_RETRY_INITIAL_DELAY_SECONDS, STARTUP_RETRY_MAX_DELAY_SECONDS, is_permanent_startup_error

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Coroutine, Iterable
    from contextlib import AbstractAsyncContextManager

    from mindroom.bot import AgentBot
    from mindroom.orchestration.config_lifecycle import ConfigReloadLifecycle
    from mindroom.orchestration.entity_fleet import EntityFleet

logger = get_logger(__name__)


type _PendingReplacement = tuple[float, AgentBot]  # ready_at, expected generation


@dataclass
class PoisonedEntityRecovery:
    """Hand a dead sync session back to the fleet without delaying healthy bots' responses."""

    fleet: EntityFleet
    config_reload: ConfigReloadLifecycle
    is_running: Callable[[], bool]
    is_ready: Callable[[], bool]
    pause_maintenance: Callable[[], AbstractAsyncContextManager[bool]]
    setup_rooms_after_retry: Callable[[str], Awaitable[None]]
    bind_trigger_runtimes: Callable[[], None]
    _pending: dict[str, _PendingReplacement] = field(default_factory=dict, init=False, repr=False)
    _attempts: dict[str, tuple[int, float]] = field(default_factory=dict, init=False, repr=False)
    _wake: asyncio.Event = field(default_factory=asyncio.Event, init=False, repr=False)
    _task: asyncio.Task[None] | None = field(default=None, init=False, repr=False)
    _room_tasks: dict[str, asyncio.Task[None]] = field(default_factory=dict, init=False, repr=False)

    def notify(self, bot: AgentBot) -> None:
        """Hand replacement off the sync task, which stopping the old generation cancels."""
        name = bot.agent_name
        if not self.is_running() or self.fleet.bots.get(name) is not bot:
            return
        if (entry := self._pending.get(name)) is not None and entry[1] is bot:
            return
        self._queue(name, bot)
        self._wake.set()
        if self._task is None:
            self._task = self._spawn(self._run(), "poison_recovery")

    def cancel(self) -> None:
        """Fence replacement and room work on shutdown; the caller drains this task owner."""
        self._pending.clear()
        self._attempts.clear()
        if self._task is not None:
            self._task.cancel()
            self._task = None
        self.cancel_room_setup(tuple(self._room_tasks))

    def cancel_room_setup(self, entity_names: Iterable[str]) -> None:
        """Withdraw room work for the generations about to stop."""
        for name in entity_names:
            if (task := self._room_tasks.pop(name, None)) is not None:
                task.cancel()

    def _spawn(self, operation: Coroutine[None, None, None], name: str) -> asyncio.Task[None]:
        return create_background_task(operation, name=name, owner=self, context=Context())

    def _queue(self, name: str, bot: AgentBot, *, failed: bool = False) -> None:
        now = time.monotonic()
        attempts, last_attempt = self._attempts.get(name, (0, now))
        if not failed and now - last_attempt >= STARTUP_RETRY_MAX_DELAY_SECONDS:
            attempts = 0
        self._attempts[name] = (attempts + 1, now)
        ready_at = now
        if attempts:
            ready_at += retry_delay_seconds(
                attempts,
                initial_delay_seconds=STARTUP_RETRY_INITIAL_DELAY_SECONDS,
                max_delay_seconds=STARTUP_RETRY_MAX_DELAY_SECONDS,
            )
        self._pending[name] = (ready_at, bot)

    def _request_is_current(self) -> bool:
        if not self.is_running():
            return False
        bots = self.fleet.bots
        for name, (_, bot) in tuple(self._pending.items()):
            if bots.get(name) is not bot or bot.matrix_session_poisoned is not True:
                del self._pending[name]
        for name, bot in bots.items():
            if name not in self._pending and bot.matrix_session_poisoned is True:
                self._queue(name, bot)  # Coalesce peers whose sync task has not reported the failure yet.
        for name in self._attempts.keys() - self.fleet.names:
            del self._attempts[name]
        now = time.monotonic()
        return any(ready_at <= now for ready_at, _ in self._pending.values())

    async def _run(self) -> None:
        try:
            while self.is_running() and self._pending:
                due_at = min(ready_at for ready_at, _ in self._pending.values())
                if due_at == inf:  # Only permanently failed generations remain.
                    break
                if (wait := due_at - time.monotonic()) > 0:
                    self._wake.clear()
                    with suppress(TimeoutError):
                        await asyncio.wait_for(self._wake.wait(), timeout=wait)
                    continue
                await asyncio.sleep(0)  # Let simultaneous sync failures report before acquiring admission.
                started: list[str] = []
                await self.config_reload.apply_with_response_admission(
                    partial(self._apply, started),
                    operation_name="poisoned Matrix session recovery",
                    request_is_current=self._request_is_current,
                    wait_for_idle=False,
                )
                if self.is_running() and self.is_ready():
                    self.cancel_room_setup(started)
                    for name in (ROUTER_AGENT_NAME,) if ROUTER_AGENT_NAME in started else started:
                        self._room_tasks[name] = self._spawn(self._setup_rooms(name), f"poison_room_setup:{name}")
        finally:
            if self._task is asyncio.current_task():
                self._task = None

    async def _apply(self, started: list[str]) -> None:
        async with self.config_reload.config_update_lock, self.pause_maintenance() as interrupted:
            now = time.monotonic()
            for name in sorted(self._pending, key=lambda name: (name != ROUTER_AGENT_NAME, name)):
                if not self.is_running():
                    return
                ready_at, bot = entry = self._pending[name]
                if ready_at <= now and self.fleet.bots.get(name) is bot:
                    started.extend(await self._replace(name, entry))
            if self.is_running() and self.is_ready() and not interrupted:
                self.bind_trigger_runtimes()
            else:
                started.clear()  # Startup maintenance owns first setup and binding.

    async def _replace(self, name: str, entry: _PendingReplacement) -> tuple[str, ...]:
        _, bot = entry
        self._attempts[name] = (self._attempts[name][0], time.monotonic())
        try:
            results = await self.fleet.replace([name])
        except Exception as exc:
            logger.exception("poisoned_entity_replacement_failed", agent=name)
            if self.is_running() and self.fleet.bots.get(name) is bot:
                if is_permanent_startup_error(exc):
                    # Remember the verdict for this generation so peer discovery does not resurrect it.
                    self._pending[name] = (inf, bot)
                else:
                    self._queue(name, bot, failed=True)
            return ()
        finally:
            # A successor can poison while fleet.start() publishes; keep its new entry.
            if self._pending.get(name) is entry:
                del self._pending[name]
        return tuple(bot.agent_name for bot in results.started_bots)

    async def _setup_rooms(self, name: str) -> None:
        try:
            await self.setup_rooms_after_retry(name)
        finally:
            if self._room_tasks.get(name) is asyncio.current_task():
                del self._room_tasks[name]
