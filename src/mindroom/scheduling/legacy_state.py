"""Read the historical one-key-per-task Matrix payload without treating it as slot state."""

from __future__ import annotations

from mindroom.matrix_content_keys import SCHEDULED_TASK_EVENT_TYPE
from mindroom.scheduling.slots import is_slot_task_id

__all__ = ["legacy_task_content", "legacy_task_key"]


# LEGACY_COMPAT: One state event per schedule, including earlier events without an owner or revision.
# Legacy format: com.mindroom.scheduled.task with the old task ID as key. Missing status meant pending;
#   a missing, empty or non-string owner meant the managed sender. Older events have no revision.
# Last legacy release: v2026.12.457 was the last native writer for all tasks; v2026.12.458 introduced slots
#   for new tasks but still rewrote legacy keys until the startup bridge.
# Handling: Normalize the envelope for conversion, unresolved pending visibility and diagnostics, or opt-in settled history.
# Coverage: tests/test_schedule_upgrade.py::test_restore_moves_pending_legacy_task_once,
#   tests/test_scheduled_task_runtime.py::test_task_saved_without_an_owner_keeps_its_writer_as_owner_through_a_rewrite,
#   tests/test_scheduling.py::test_list_unresolved_legacy_tasks_without_exposing_them_to_restore.
def legacy_task_key(event: dict[str, object]) -> str | None:
    """Recognize a historical address, without trusting or loading its payload."""
    key = event.get("state_key")
    if event.get("type") == SCHEDULED_TASK_EVENT_TYPE and isinstance(key, str) and key and not is_slot_task_id(key):
        return key
    return None


def legacy_task_content(event: dict[str, object]) -> dict[str, object]:
    """Apply the historical defaults to already verified state."""
    content = event["content"]
    assert isinstance(content, dict)
    owner = content.get("owner")
    owner = owner if isinstance(owner, str) and owner else event["sender"]
    normalized = {"status": "pending", **content, "owner": owner}
    normalized.pop("legacy_id", None)  # Only a verified migrated slot may override its execution identity.
    return normalized
