"""The dedicated Matrix schedule format at the convergence bridge."""

from __future__ import annotations

from contextlib import suppress
from typing import TYPE_CHECKING
from uuid import uuid4

from mindroom.logging_config import get_logger
from mindroom.scheduling.errors import ScheduledTaskStateReadError, ScheduledTaskStorageError
from mindroom.scheduling.slots import migrated_slot_id
from mindroom.scheduling.tasks import put_scheduled_task_state_content, read_schedule_address

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    import nio

    from mindroom.constants import RuntimePaths
    from mindroom.scheduling.tasks import ScheduledTaskRecord

__all__ = ["upgrade_scheduled_task"]

logger = get_logger(__name__)


# LEGACY_COMPAT: Dedicated state events for pending schedules.
# Legacy format: com.mindroom.scheduled.task uses the entire task ID as its state key.
# Last legacy release: v2026.12.457 wrote new tasks here; v2026.12.458 writes new tasks to slots.
# Handling: Publish the matching generation before clearing the old key; retain the validated original execution ID.
#   Until retirement, old handles share the slot lock and resolve the exact pair; keep settled legacy history.
# Coverage: tests/test_scheduled_task_runtime.py::test_restore_publishes_only_pending_dedicated_schedules,
#   tests/test_legacy_schedules.py.
def _upgraded_schedule_content(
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


async def upgrade_scheduled_task(  # noqa: C901
    client: nio.AsyncClient,
    snapshot: ScheduledTaskRecord,
    paths: RuntimePaths,
    *,
    choose_owner: Callable[[ScheduledTaskRecord], Awaitable[str | None]],
    writer: nio.AsyncClient | None,
    publish: bool,
    admitted: Callable[[], Awaitable[bool]],
) -> ScheduledTaskRecord | None:
    """Try the move under the paired lock; a runner can follow the logical task even if the move fails."""
    room_id, legacy_id = snapshot.room_id, snapshot.task_id
    slot_id = migrated_slot_id(room_id, legacy_id)

    async def read_pair() -> tuple[bool, ScheduledTaskRecord | None]:
        occupied, stored = await read_schedule_address(client, room_id, slot_id, paths)
        record = stored.record if stored is not None else None
        return occupied, record if record is not None and record.legacy_id == legacy_id else None

    try:
        _, source = await read_schedule_address(client, room_id, legacy_id, paths)
        occupied, slot = await read_pair()
    except ScheduledTaskStateReadError:
        # Recover execution authority, not permission to move state. A trusted slot wins without reading the source.
        _, source = await read_schedule_address(client, room_id, legacy_id, paths, resolve_legacy=True)
        slot = source.record if source is not None and source.task_id == slot_id else None
        occupied, writer = True, None
    if slot is None:
        task = source.record if source is not None else None
        if task is None or (task.status, task.workflow.room_id, task.owner_id) != (
            "pending",
            room_id,
            snapshot.owner_id,
        ):
            return None
        owner_id = await choose_owner(task)
        if not await admitted():
            return None
        if not publish or occupied or writer is None or owner_id is None:
            return task
        assert source is not None
        try:
            await put_scheduled_task_state_content(
                writer,
                room_id,
                slot_id,
                _upgraded_schedule_content(source.content, slot_id, legacy_id, owner_id),
            )
        except ScheduledTaskStorageError as error:
            logger.warning("schedule_upgrade_publish_failed", room_id=room_id, task_id=legacy_id, error=str(error))
        with suppress(ScheduledTaskStateReadError):
            _, slot = await read_pair()
        if slot is None:
            return task if await admitted() else None
    unchanged = False
    if writer is not None and source is not None and source.status == "pending":
        with suppress(ScheduledTaskStateReadError):
            _, latest = await read_schedule_address(client, room_id, legacy_id, paths)
            unchanged = source == latest
    if not await admitted():
        return None
    if unchanged and writer is not None:
        try:
            await put_scheduled_task_state_content(writer, room_id, legacy_id, {})
        except ScheduledTaskStorageError as error:
            logger.warning("schedule_upgrade_retirement_failed", room_id=room_id, task_id=legacy_id, error=str(error))
    return slot
