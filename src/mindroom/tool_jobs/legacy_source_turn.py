"""Source-turn provenance inferable from older saved jobs."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

from mindroom.dispatch_source import SILENT_SCHEDULE_SOURCE_KIND
from mindroom.turn_origin import TurnIntent

if TYPE_CHECKING:
    from mindroom.tool_jobs.runtime import BackgroundJob

__all__ = ["legacy_source_turn"]


# LEGACY_COMPAT: Continuable jobs saved without a source-turn payload.
# Legacy format: the adapter has no `source_turn`; origin may be inferred from a synthetic `source_event_id` and
# `source_kind`, and workflow correlation from the delegation child's `workflow_run_id`.
# Last legacy release: v2026.12.35; the as-yet unreleased replacement saves `source_turn` for new continuable jobs.
# Handling: restore automation and workflow restrictions when the row provides that evidence; other fields default.
# Coverage: tests/test_tool_job_source_turn.py::test_restore_source_turn.
def legacy_source_turn(job: BackgroundJob) -> dict[str, Any]:
    """Infer just the provenance the old row can establish."""
    turn: dict[str, Any] = {}
    # The frozen wire format through v2026.12.35: keep it independent of follow_ups.py.
    if isinstance(job.source_event_id, str) and job.source_event_id.startswith("job-follow-up:"):
        turn["automation_origin"] = (
            SILENT_SCHEDULE_SOURCE_KIND
            if job.source_kind == SILENT_SCHEDULE_SOURCE_KIND
            else TurnIntent.JOB_FOLLOW_UP.value
        )
    if (
        job.kind == "delegation"
        and isinstance(child := job.adapter.get("child"), Mapping)
        and isinstance(run_id := child.get("workflow_run_id"), str)
        and run_id
    ):
        turn["correlation_id"] = f"workflow:{run_id}"
    return turn
