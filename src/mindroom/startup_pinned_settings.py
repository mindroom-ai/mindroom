"""Report whether saved config edits require a process restart to take effect."""

from __future__ import annotations

from typing import TYPE_CHECKING

from mindroom.database_runtime import pending_database_restart
from mindroom.event_journal.opening import pending_event_journal_restart
from mindroom.tool_jobs.settings import pending_background_tool_jobs_restart

if TYPE_CHECKING:
    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths

__all__ = ["has_pending_restart"]


def has_pending_restart(config: Config, runtime_paths: RuntimePaths) -> bool:
    """Return whether any startup-pinned settings differ from the saved config."""
    return (
        pending_event_journal_restart(config, runtime_paths)
        or pending_background_tool_jobs_restart(config, runtime_paths)
        or pending_database_restart(config, runtime_paths)
    )
