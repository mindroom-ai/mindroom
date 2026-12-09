"""Connect room observation boundaries to the runtime services that use them."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from mindroom.logging_config import get_logger

if TYPE_CHECKING:
    from collections.abc import Mapping
    from typing import Any

    from mindroom.bot import AgentBot
    from mindroom.orchestration.thread_auto_reopen_runtime import ThreadAutoReopenCoordinator
    from mindroom.orchestration.thread_snooze_runtime import ThreadSnoozeRuntimeCoordinator
    from mindroom.reactive_triggers.service import ReactiveTriggerService
    from mindroom.scheduling.runtime import ScheduledTaskRuntime
    from mindroom.thread_export.workspace_sync import WorkspaceThreadExportRunner

__all__ = ["RoomObservers"]

logger = get_logger(__name__)


@dataclass(frozen=True, slots=True, kw_only=True)
class RoomObservers:
    """Dispatch each room observation to its statically wired consumers."""

    scheduled_tasks: ScheduledTaskRuntime
    thread_snooze: ThreadSnoozeRuntimeCoordinator
    reactive_triggers: ReactiveTriggerService
    thread_export_runner: WorkspaceThreadExportRunner
    thread_auto_reopen: ThreadAutoReopenCoordinator

    async def restore_joined_room(self, bot: AgentBot, room_id: str) -> None:
        """Restore schedules, snoozes, and reactive triggers in order."""
        await self.scheduled_tasks.restore_room(bot, room_id)
        await self.thread_snooze.restore_room(bot, room_id)
        await self.reactive_triggers.restore_room(bot, room_id)

    async def on_thread_tag_state(self, room_id: str, source: Mapping[str, Any], *, agent_name: str) -> None:
        """Notify both tag observers even if either fails to process this event."""
        try:
            self.thread_snooze.observe_state_event(room_id, source)
        except Exception:
            logger.exception("thread_snooze_observe_failed", room_id=room_id, agent=agent_name)
        try:
            await self.reactive_triggers.observe_state_event(room_id, source)
        except Exception:
            logger.exception("reactive_triggers_observe_failed", room_id=room_id, agent=agent_name)

    def on_admitted_room_activity(self, room_id: str) -> None:
        """Let thread exports know about new activity in the room."""
        self.thread_export_runner.mark_room_activity(room_id)

    def on_live_timeline_event(self, room_id: str, source: Mapping[str, Any], *, agent_name: str) -> None:
        """Offer new live cleartext to auto-reopen without interrupting ingestion on failure."""
        try:
            self.thread_auto_reopen.observe_timeline_event(room_id, source)
        except Exception:
            logger.exception("thread_auto_reopen_observe_failed", room_id=room_id, agent=agent_name)
