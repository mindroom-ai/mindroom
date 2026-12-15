"""Read the historical one-key-per-task Matrix payload without treating it as slot state."""

from __future__ import annotations

from mindroom.matrix_content_keys import SCHEDULED_TASK_EVENT_TYPE
from mindroom.scheduling.slots import is_slot_task_id

__all__ = ["legacy_task_content"]


# LEGACY_COMPAT: One state event per schedule, including earlier events without an owner or revision.
# Legacy format: com.mindroom.scheduled.task with the old task ID as key. Missing status meant pending;
#   a missing, empty or non-string owner meant the managed sender. Older events have no revision.
# Last legacy release: v2026.12.457 was the last native writer for all tasks; v2026.12.458 introduced slots
#   for new tasks but still rewrote legacy keys until the startup bridge.
# Handling: Normalize the envelope for conversion, unresolved pending visibility and diagnostics, or opt-in settled history.
# Coverage: tests/test_schedule_upgrade.py::test_restore_moves_pending_legacy_task_once,
#   tests/test_scheduled_task_runtime.py::test_task_saved_without_an_owner_keeps_its_writer_as_owner_through_a_rewrite,
#   tests/test_scheduling.py::test_list_unresolved_legacy_tasks_without_exposing_them_to_restore.
def legacy_task_content(
    event: dict[str, object],
    content: dict[str, object],
) -> tuple[str, dict[str, object]] | None:
    """Normalize an already verified historical event's key, status and owner."""
    key = event.get("state_key")
    if event.get("type") != SCHEDULED_TASK_EVENT_TYPE or not isinstance(key, str) or not key or is_slot_task_id(key):
        return None
    status = content.get("status", "pending")
    if not isinstance(status, str):
        return None
    owner = content.get("owner")
    return key, {
        **content,
        "status": status,
        "owner": owner if isinstance(owner, str) and owner else event["sender"],
    }
