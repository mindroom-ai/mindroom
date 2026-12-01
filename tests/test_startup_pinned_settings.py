"""Restart notices reflect the settings pinned by the running runtime."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from mindroom.config.main import Config
from mindroom.config.matrix import EventJournalConfig
from mindroom.event_journal.opening import record_opened_event_journal
from mindroom.startup_pinned_settings import has_pending_restart, pending_restart_reasons
from mindroom.tool_jobs.instances import pin_background_tool_jobs, release_background_tool_jobs
from tests.conftest import test_runtime_paths

if TYPE_CHECKING:
    from pathlib import Path

    from mindroom.startup_pinned_settings import PendingRestartReason


@pytest.mark.parametrize(
    "expected",
    [(), ("background_tool_jobs",), ("event_journal",), ("background_tool_jobs", "event_journal")],
)
def test_pending_restart_reasons(tmp_path: Path, expected: tuple[PendingRestartReason, ...]) -> None:
    """Both startup settings contribute independently, with tool jobs listed first."""
    paths = test_runtime_paths(tmp_path)
    startup = Config()
    record_opened_event_journal(startup.event_journal, runtime_paths=paths)
    instance = pin_background_tool_jobs(startup, paths)
    try:
        saved = startup.model_copy(deep=True)
        if "background_tool_jobs" in expected:
            saved.background_tool_jobs.enabled = not startup.background_tool_jobs.enabled
        if "event_journal" in expected:
            saved.event_journal = EventJournalConfig(
                backend="postgres",
                database_url="postgresql://journal.invalid/moved",
            )

        assert pending_restart_reasons(saved, paths) == expected
        assert has_pending_restart(saved, paths) is bool(expected)
    finally:
        release_background_tool_jobs(paths, instance)
