"""The dedicated Matrix schedule format at the convergence bridge."""

from __future__ import annotations

from uuid import uuid4

__all__ = ["upgraded_schedule_content"]


# LEGACY_COMPAT: Dedicated state events for pending schedules.
# Legacy format: com.mindroom.scheduled.task uses the entire task ID as its state key.
# Last legacy release: v2026.12.457 wrote new tasks here; v2026.12.458 writes new tasks to slots.
# Handling: Publish the matching generation before clearing the old key; retain the validated original execution ID.
#   Until retirement, old handles share the slot lock and resolve the exact pair; keep settled legacy history.
# Coverage: tests/test_scheduled_task_runtime.py::test_restore_publishes_only_pending_dedicated_schedules,
#   tests/test_legacy_schedules.py.
def upgraded_schedule_content(
    source: dict[str, object],
    task_id: str,
    legacy_id: str,
    owner_id: str,
) -> dict[str, object]:
    """Change the envelope, not the workflow bytes or creation time."""
    revision = source.get("revision")
    return {
        **source,
        "task_id": task_id,
        "legacy_id": legacy_id,
        "owner": owner_id,
        "status": "pending",
        "revision": revision if isinstance(revision, str) and revision.strip() else str(uuid4()),
    }
