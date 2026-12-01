"""Report config edits that cannot take effect until the runtime restarts."""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

from mindroom.event_journal.opening import pending_event_journal_restart
from mindroom.tool_jobs.settings import pending_background_tool_jobs_restart

if TYPE_CHECKING:
    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths

__all__ = ["PendingRestartReason", "has_pending_restart", "pending_restart_reasons"]

type PendingRestartReason = Literal["background_tool_jobs", "event_journal"]


def pending_restart_reasons(config: Config, runtime_paths: RuntimePaths) -> tuple[PendingRestartReason, ...]:
    """Return the startup-pinned settings that differ from the saved config, in notice order."""
    reasons: list[PendingRestartReason] = []
    if pending_background_tool_jobs_restart(config, runtime_paths):
        reasons.append("background_tool_jobs")
    if pending_event_journal_restart(config, runtime_paths):
        reasons.append("event_journal")
    return tuple(reasons)


def has_pending_restart(config: Config, runtime_paths: RuntimePaths) -> bool:
    """Return whether any saved settings require a process restart to take effect."""
    return bool(pending_restart_reasons(config, runtime_paths))
