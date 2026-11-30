"""Detached startup maintenance lifecycle."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from mindroom.logging_config import get_logger
from mindroom.orchestration.runtime import (
    cancel_logged_task,
    create_logged_task,
    log_startup_phase_finished,
    log_startup_phase_started,
)

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from mindroom.bot import AgentBot
    from mindroom.config.main import Config

logger = get_logger(__name__)

type _SetupRooms = Callable[[list[AgentBot]], Awaitable[None]]
type _SyncRuntimeSupport = Callable[[Config], Awaitable[None]]
type _MarkRuntimeSupportReady = Callable[[], Awaitable[None]]
type _CleanupOrphanedBots = Callable[[Config], Awaitable[None]]
type _WaitForFirstSyncs = Callable[[list[AgentBot], float | None], Awaitable[None]]
type _RunningBots = Callable[[], list[AgentBot]]


@dataclass
class StartupMaintenanceController:
    """Own detached post-sync startup maintenance task lifecycle."""

    setup_rooms_and_memberships: _SetupRooms
    sync_runtime_support: _SyncRuntimeSupport
    mark_runtime_support_ready: _MarkRuntimeSupportReady
    cleanup_orphaned_bots: _CleanupOrphanedBots | None = None
    wait_for_first_syncs: _WaitForFirstSyncs | None = None
    task: asyncio.Task[None] | None = field(default=None, init=False)
    _deferred_replay: bool = field(default=False, init=False)
    _first_sync_deadline: float | None = field(default=None, init=False)

    def start(
        self,
        bots: list[AgentBot],
        config: Config,
        *,
        first_sync_deadline: float | None = None,
    ) -> None:
        """Schedule detached startup maintenance for one startup generation."""
        self._first_sync_deadline = first_sync_deadline
        self.task = create_logged_task(
            self._run(bots, config, first_sync_deadline=first_sync_deadline),
            name="startup_maintenance",
            failure_message="Startup maintenance task failed",
        )
        self.task.add_done_callback(self._clear_finished_deadline)

    def _clear_finished_deadline(self, task: asyncio.Task[None]) -> None:
        if self.task is task:
            self._first_sync_deadline = None

    async def cancel(self) -> bool:
        """Cancel detached startup maintenance and report whether unfinished work was interrupted."""
        task = self.task
        self.task = None
        self._deferred_replay = False
        self._first_sync_deadline = None
        should_replay = task is not None and not task.done()
        await cancel_logged_task(task)
        return should_replay

    @asynccontextmanager
    async def paused(
        self,
        *,
        config_provider: Callable[[], Config | None],
        running_bots: _RunningBots,
    ) -> AsyncIterator[bool]:
        """Cancel maintenance across a runtime replacement, then replay it with the bots running after it.

        Maintenance holds the bots it started with, so a replacement that
        interrupted it replays it with the replacements, even when the
        replacement itself failed. Yields whether unfinished maintenance was
        interrupted and will replay on exit.
        """
        was_deferred = self._deferred_replay
        deadline = self._first_sync_deadline
        interrupted = (await self.cancel()) or was_deferred
        try:
            yield interrupted
        finally:
            config = config_provider()
            if interrupted and config is not None and self.task is None:
                self._deferred_replay = True
                self._first_sync_deadline = deadline
                self.resume_if_deferred(running_bots(), config)

    def resume_if_deferred(self, bots: list[AgentBot], config: Config) -> bool:
        """Replay interrupted startup maintenance when an entity is running again."""
        if not self._deferred_replay or self.task is not None or not bots:
            return False
        self._deferred_replay = False
        if self._first_sync_deadline is None:
            self.start(bots, config)
        else:
            self.start(bots, config, first_sync_deadline=self._first_sync_deadline)
        return True

    async def _run(
        self,
        bots: list[AgentBot],
        config: Config,
        *,
        first_sync_deadline: float | None,
    ) -> None:
        if self.wait_for_first_syncs is not None:
            wait = self.wait_for_first_syncs
            await self._run_phase(
                "startup_maintenance.wait_for_first_syncs",
                lambda: wait(bots, first_sync_deadline),
                failure_message="Startup wait for initial syncs failed",
            )
        if self.cleanup_orphaned_bots is not None:
            cleanup = self.cleanup_orphaned_bots
            await self._run_phase(
                "startup_maintenance.orphaned_bots",
                lambda: cleanup(config),
                failure_message="Startup orphaned bot cleanup failed",
            )
        await self._run_phase(
            "startup_maintenance.rooms_and_memberships",
            lambda: self.setup_rooms_and_memberships(bots),
            failure_message="Startup room and membership maintenance failed",
        )
        runtime_support_ready = await self._run_phase(
            "startup_maintenance.runtime_support",
            lambda: self.sync_runtime_support(config),
            failure_message="Startup runtime support maintenance failed",
        )
        if runtime_support_ready:
            await self.mark_runtime_support_ready()

    async def _run_phase(
        self,
        phase: str,
        operation: Callable[[], Awaitable[None]],
        *,
        failure_message: str,
    ) -> bool:
        phase_started = log_startup_phase_started(phase)
        try:
            await operation()
        except asyncio.CancelledError:
            log_startup_phase_finished(phase, phase_started, status="cancelled")
            raise
        except Exception:
            log_startup_phase_finished(phase, phase_started, status="failed")
            logger.warning(failure_message, exc_info=True)
            return False
        log_startup_phase_finished(phase, phase_started)
        return True
