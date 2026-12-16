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

__all__ = ["StartupMaintenanceController"]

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
    sync_script_checks: _SyncRuntimeSupport | None = None
    task: asyncio.Task[None] | None = field(default=None, init=False)
    replay_pending: bool = field(default=False, init=False)

    def start(
        self,
        bots: list[AgentBot],
        config: Config,
        *,
        first_sync_deadline: float | None = None,
    ) -> None:
        """Schedule detached startup maintenance for one startup generation."""
        self.replay_pending = False
        self.task = create_logged_task(
            self._run(bots, config, first_sync_deadline=first_sync_deadline),
            name="startup_maintenance",
            failure_message="Startup maintenance task failed",
        )

    async def cancel(self, *, replay: bool = False) -> None:
        """Cancel detached maintenance, retaining unfinished work only for a replacement."""
        task, self.task = self.task, None
        self.replay_pending = replay and (self.replay_pending or (task is not None and not task.done()))
        await cancel_logged_task(task)

    def resume_pending(self, config: Config | None, running_bots: _RunningBots) -> bool:
        """Resume interrupted maintenance when bots are available; a missing config discards it."""
        if not self.replay_pending:
            return False
        if config is None:
            self.replay_pending = False
        elif bots := running_bots():
            self.start(bots, config)
            return True
        return False

    @asynccontextmanager
    async def paused(
        self,
        *,
        config_provider: Callable[[], Config | None],
        running_bots: _RunningBots,
    ) -> AsyncIterator[bool]:
        """Cancel maintenance across a runtime replacement, then replay it with the bots running after it.

        Yields whether unfinished maintenance needs replay. If no bots are running
        on exit, replay stays pending until a bot recovers or shutdown cancels it.
        """
        await self.cancel(replay=True)
        try:
            yield self.replay_pending
        finally:
            self.resume_pending(config_provider(), running_bots)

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
        if self.sync_script_checks is not None:
            sync_checks = self.sync_script_checks
            await self._run_phase(
                "startup_maintenance.script_checks",
                lambda: sync_checks(config),
                failure_message="Startup script check polling failed to start",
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
