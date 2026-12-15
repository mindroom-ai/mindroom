"""Publish the sole canonical slot for a pending legacy schedule, then retire its source."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING

from mindroom.entity_resolution import entity_identity_registry, owner_matrix_id, persisted_bot_user_ids
from mindroom.logging_config import get_logger
from mindroom.matrix.mentions import parse_mentions_in_text
from mindroom.matrix_content_keys import SCHEDULED_TASK_EVENT_TYPE
from mindroom.scheduling.errors import (
    ScheduledTaskStateReadError,
    ScheduledTaskStateRefusedError,
    ScheduledTaskStorageError,
    SchedulingError,
)
from mindroom.scheduling.executor import scheduled_trigger_message_type
from mindroom.scheduling.legacy_state import legacy_task_content
from mindroom.scheduling.slots import migrated_slot_id, schedule_address
from mindroom.scheduling.tasks import (
    decode_slot_event,
    put_schedule_state,
    read_schedule_event,
    scheduled_task_state_lock,
    trusted_schedule_content,
)

if TYPE_CHECKING:
    import nio

    from mindroom.scheduling.runtime import ScheduledTaskRuntime
    from mindroom.scheduling.tasks import ScheduledTaskRecord

__all__ = ["pending_legacy_events", "upgrade_legacy_event"]

logger = get_logger(__name__)
_PUBLICATION_VERIFY_DELAYS = (0, 0.25, 1.0)
_PUBLICATION_READ_TIMEOUT = 5.0


def pending_legacy_events(events: list[dict]) -> list[dict[str, object]]:
    """Nominate pending legacy state without copying or parsing settled payloads."""
    return [
        event
        for event in events
        if isinstance(event, dict)
        and event.get("type") == SCHEDULED_TASK_EVENT_TYPE
        and isinstance(content := event.get("content"), dict)
        and content
        and content.get("status", "pending") == "pending"
    ]


def _same_event(expected: dict[str, object], current: dict[str, object] | None) -> bool:
    return (
        current is not None
        and isinstance(current.get("event_id"), str)
        and all(expected.get(key) == current.get(key) for key in ("event_id", "sender", "content"))
    )


# LEGACY_COMPAT: Router-owned schedules.
# Legacy format: The stored or implicit owner is the router rather than the bot that created the task.
# Last legacy release: v2026.11.490 assigned the router; v2026.11.491 elected a responder at restore time.
# Handling: Freeze the already-used heir rule into the slot owner once, without relying on bot startup order.
# Coverage: tests/test_scheduled_task_runtime.py::test_restore_reowns_router_task_and_fires_through_new_owner.
def _slot_owner(task: ScheduledTaskRecord, room: nio.MatrixRoom, runtime: ScheduledTaskRuntime) -> str | None:
    paths, config = runtime.runtime_paths, runtime.config_provider()
    router = owner_matrix_id(paths)
    if task.owner_id != router:
        return task.owner_id
    agents = sorted(
        m.full_id for m in entity_identity_registry(config, paths).current_ids.values() if m.full_id != router
    )
    mentioned = parse_mentions_in_text(task.workflow.message, config, paths)[1]
    trigger = "m.room.encrypted" if room.encrypted else scheduled_trigger_message_type(task.workflow.silent)
    return next(
        (
            user_id
            for user_id in [*(user for user in mentioned if user in agents), *agents]
            if user_id in room.users
            and user_id not in room.invited_users
            and room.power_levels.can_user_send_message(user_id, trigger)
        ),
        None,
    )


async def upgrade_legacy_event(
    client: nio.AsyncClient,
    room: nio.MatrixRoom,
    candidate: dict[str, object],
    runtime: ScheduledTaskRuntime,
) -> ScheduledTaskRecord | None:
    """Verify and convert one candidate without suppressing unrelated schedules on IO failure."""
    room_id = room.room_id
    authors = persisted_bot_user_ids(runtime.runtime_paths)
    trusted = trusted_schedule_content(room_id, candidate, authors)
    legacy = legacy_task_content(candidate, trusted) if trusted else None
    if legacy is None or legacy[1]["status"] != "pending":
        return None
    old_id, payload = legacy
    slot_id = migrated_slot_id(room_id, old_id)
    source, destination = (SCHEDULED_TASK_EVENT_TYPE, old_id), schedule_address(slot_id)
    slot = None
    try:
        async with scheduled_task_state_lock(client, room_id, slot_id):
            current = await read_schedule_event(client, room_id, source)
            if not _same_event(candidate, current) or trusted_schedule_content(room_id, current, authors) is None:
                return None
            event = await read_schedule_event(client, room_id, destination)
            if event is None:
                content = _slot_content(candidate, payload, slot_id, old_id, room, authors, runtime)
                try:
                    await _write(client, room, destination, content, authors, runtime)
                except ScheduledTaskStateRefusedError:
                    raise
                except ScheduledTaskStorageError as error:
                    # A lost PUT response need not mean the write failed. Never reissue it here.
                    logger.warning(
                        "scheduled_task_publication_uncertain",
                        room_id=room_id,
                        task_id=old_id,
                        error=str(error),
                    )
                event = await _verify_publication(client, room_id, destination)
            decoded = decode_slot_event(room_id, event, authors) if event is not None else None
            if decoded is None or decoded.task_id != slot_id or decoded.legacy_id != old_id:
                logger.warning("scheduled_task_upgrade_destination_unverified", room_id=room_id, task_id=old_id)
                return None
            slot = decoded
            current = await read_schedule_event(client, room_id, source)
            if _same_event(candidate, current) and trusted_schedule_content(room_id, current, authors) is not None:
                await _write(client, room, source, {}, authors, runtime)
    except SchedulingError as error:
        # After positive verification the slot won even if cleanup fails; no runner ever reads the source.
        logger.warning("scheduled_task_upgrade_blocked", room_id=room_id, task_id=old_id, error=str(error))
    return slot if slot is not None and slot.status == "pending" else None


async def _verify_publication(
    client: nio.AsyncClient,
    room_id: str,
    destination: tuple[str, str],
) -> dict[str, object] | None:
    for delay in _PUBLICATION_VERIFY_DELAYS:
        if delay:
            await asyncio.sleep(delay)
        try:
            async with asyncio.timeout(_PUBLICATION_READ_TIMEOUT):
                event = await read_schedule_event(client, room_id, destination)
        except (ScheduledTaskStateReadError, TimeoutError):
            continue
        if event is not None:
            return event
    return None


def _slot_content(
    candidate: dict[str, object],
    payload: dict[str, object],
    slot_id: str,
    old_id: str,
    room: nio.MatrixRoom,
    authors: frozenset[str],
    runtime: ScheduledTaskRuntime,
) -> dict[str, object]:
    event_type, state_key = schedule_address(slot_id)
    revision = payload.get("revision")
    content = {
        **payload,
        "task_id": slot_id,
        "legacy_id": old_id,
        "revision": revision if isinstance(revision, str) and revision.strip() else candidate["event_id"],
    }
    proposed = decode_slot_event(
        room.room_id,
        {**candidate, "type": event_type, "state_key": state_key, "content": content},
        authors,
    )
    if proposed is None or not (
        proposed.workflow.execute_at if proposed.workflow.schedule_type == "once" else proposed.workflow.cron_schedule
    ):
        msg = "Legacy workflow is not usable in this room"
        raise SchedulingError(msg)
    owner = _slot_owner(proposed, room, runtime)
    if owner is None:
        msg = "The router's schedule has no eligible heir"
        raise SchedulingError(msg)
    return {**content, "owner": owner}


async def _write(
    client: nio.AsyncClient,
    room: nio.MatrixRoom,
    address: tuple[str, str],
    content: dict[str, object],
    authors: frozenset[str],
    runtime: ScheduledTaskRuntime,
) -> None:
    # Recovery can precede the room cache or first sync. Use the authenticated room view, not a readiness wait.
    with runtime.lend_client(room.room_id) as steward:
        for writer in (steward, client):
            if writer is None:
                continue
            user_id = writer.user_id
            if (
                user_id in authors
                and user_id in room.users
                and user_id not in room.invited_users
                and room.power_levels.can_user_send_state(user_id, address[0])
            ):
                await put_schedule_state(writer, room.room_id, address, content)
                return
    msg = "No managed writer with schedule state power"
    raise SchedulingError(msg)
