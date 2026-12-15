"""Publish the sole canonical slot for a pending legacy schedule, then retire its source."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING

from mindroom.entity_resolution import entity_identity_registry, owner_matrix_id, persisted_bot_user_ids
from mindroom.logging_config import get_logger
from mindroom.matrix.client_session import single_attempt_transport
from mindroom.matrix.mentions import parse_mentions_in_text
from mindroom.matrix_content_keys import SCHEDULED_TASK_EVENT_TYPE
from mindroom.scheduling.errors import (
    ScheduledTaskStateReadError,
    ScheduledTaskStateRefusedError,
    ScheduledTaskStorageError,
    SchedulingError,
)
from mindroom.scheduling.executor import scheduled_trigger_message_type
from mindroom.scheduling.slots import migrated_slot_id, schedule_address
from mindroom.scheduling.tasks import (
    SCHEDULE_STATE_PROBE_TIMEOUT_SECONDS,
    decode_legacy_pending,
    decode_slot_event,
    put_schedule_state,
    read_schedule_event,
    schedule_state_address_lock,
    trusted_schedule_content,
)

if TYPE_CHECKING:
    import nio

    from mindroom.bot import AgentBot
    from mindroom.scheduling.runtime import ScheduledTaskRuntime
    from mindroom.scheduling.tasks import ScheduledTaskRecord

__all__ = ["pending_legacy_events", "recover_room", "retained_owner"]

logger = get_logger(__name__)
_PUBLICATION_VERIFY_DELAYS = (0, 0.25, 1.0)


def pending_legacy_events(
    room_id: str,
    events: list[dict],
    authors: frozenset[str],
) -> list[dict[str, object]]:
    """Nominate pending legacy state without copying or parsing settled payloads."""
    return [
        event
        for event in events
        if isinstance(event, dict)
        and event.get("type") == SCHEDULED_TASK_EVENT_TYPE
        and isinstance(event.get("state_key"), str)
        and isinstance(content := event.get("content"), dict)
        and content
        and content.get("status", "pending") == "pending"
        and trusted_schedule_content(room_id, event, authors) is not None
    ]


async def recover_room(
    runtime: ScheduledTaskRuntime,
    bot: AgentBot,
    room: nio.MatrixRoom,
    sources: list[dict[str, object]],
) -> int:
    """Convert positive legacy candidates using the join callback's room snapshot."""
    client = bot.client
    if client is None:
        return 0
    authors = persisted_bot_user_ids(runtime.runtime_paths)
    room_id = room.room_id

    async def recover(source: dict[str, object]) -> bool:
        restored = False
        old_id = source.get("state_key")
        try:
            result = await _publish_legacy_slot(client, room, source, authors, runtime)
            if result is None:
                return False
            slot, source_current = result
            if slot.status == "pending":
                restored = await runtime.restore_owned_task(bot, client, room, slot, from_legacy_source=source_current)
            if not source_current:
                return restored
            # Verification commits the move. Retirement must not hold the slot's runner or mutation lock.
            assert isinstance(old_id, str)  # The slot was verified for this exact source.
            address = SCHEDULED_TASK_EVENT_TYPE, old_id
            async with schedule_state_address_lock(client, room_id, address):
                with single_attempt_transport():
                    current = await read_schedule_event(client, room_id, address)
                    if _same_trusted_source(room_id, source, current, authors):
                        await _write(client, room, address, {}, authors, runtime)
        except SchedulingError as error:
            logger.warning("scheduled_task_upgrade_blocked", room_id=room_id, task_id=old_id, error=str(error))
        except Exception:
            logger.exception("scheduled_task_upgrade_failed", room_id=room_id, task_id=old_id)
        return restored

    # At shutdown, wait for every cancelled source to unwind, even after a sibling has exited.
    async with asyncio.TaskGroup() as group:
        recoveries = [group.create_task(recover(source)) for source in sources]
    return sum(recovery.result() for recovery in recoveries)


def _joined(room: nio.MatrixRoom, user_id: str) -> bool:
    return user_id in room.users and user_id not in room.invited_users


def _same_trusted_source(
    room_id: str,
    expected: dict[str, object],
    current: dict[str, object] | None,
    authors: frozenset[str],
) -> bool:
    return (
        current is not None
        and isinstance(current.get("event_id"), str)
        and all(expected.get(key) == current.get(key) for key in ("event_id", "sender", "content"))
        and trusted_schedule_content(room_id, current, authors) is not None
    )


async def retained_owner(
    runtime: ScheduledTaskRuntime,
    room: nio.MatrixRoom,
    name: str,
    user_id: str,
    *,
    require_live: bool = True,
) -> bool:
    """Prove the registered owner's retention; delegated admission also requires a live bot."""
    bot = runtime._current_bot(name, require_live=require_live)
    return (
        _joined(room, user_id)
        and bot is not None
        and bot.agent_name == name
        and bot.agent_user.user_id == user_id
        and (bot.client is None or bot.client.user_id == user_id)
        and await bot.retains_joined_room(room.room_id)
        and runtime._current_bot(name, require_live=require_live) is bot
    )


# LEGACY_COMPAT: Router-owned schedules.
# Legacy format: The stored or implicit owner is the router rather than the bot that created the task.
# Last legacy release: v2026.11.490 assigned the router; v2026.11.491 elected a responder at restore time.
# Handling: Elect an eligible joined responder with positive room retention, not a bot merely awaiting departure.
# Coverage: tests/test_scheduled_task_runtime.py::test_restore_reowns_router_task_and_fires_through_new_owner.
async def _slot_owner(task: ScheduledTaskRecord, room: nio.MatrixRoom, runtime: ScheduledTaskRuntime) -> str:
    paths, config = runtime.runtime_paths, runtime.config_provider()
    router = owner_matrix_id(paths)
    if task.owner_id is not None and task.owner_id != router:
        return task.owner_id
    names = {matrix_id.full_id: name for name, matrix_id in entity_identity_registry(config, paths).current_ids.items()}
    mentioned = parse_mentions_in_text(task.workflow.message, config, paths)[1]
    trigger = "m.room.encrypted" if room.encrypted else scheduled_trigger_message_type(task.workflow.silent)
    for user_id in dict.fromkeys([*mentioned, *sorted(names)]):
        if (
            (name := names.get(user_id)) is not None
            and user_id != router
            and room.power_levels.can_user_send_message(user_id, trigger)
            and await retained_owner(runtime, room, name, user_id, require_live=False)
        ):
            return user_id
    msg = "The router's schedule has no eligible retained heir"
    raise SchedulingError(msg)


async def _publish_legacy_slot(
    client: nio.AsyncClient,
    room: nio.MatrixRoom,
    candidate: dict[str, object],
    authors: frozenset[str],
    runtime: ScheduledTaskRuntime,
) -> tuple[ScheduledTaskRecord, bool] | None:
    """Read or publish the canonical slot and report whether this is still the exact legacy source."""
    room_id = room.room_id
    legacy = decode_legacy_pending(room_id, candidate, authors)
    if legacy is None:
        return None
    task, payload = legacy
    old_id = task.task_id
    slot_id = migrated_slot_id(room_id, old_id)
    source, destination = (SCHEDULED_TASK_EVENT_TYPE, old_id), schedule_address(slot_id)
    async with schedule_state_address_lock(client, room_id, destination):
        current = await read_schedule_event(client, room_id, source)
        source_current = _same_trusted_source(room_id, candidate, current, authors)
        event = await read_schedule_event(client, room_id, destination)
        if event is None:
            if not source_current:
                return None
            owner = await _slot_owner(task, room, runtime)
            revision = task.revision
            content = {
                **payload,
                "task_id": slot_id,
                "legacy_id": old_id,
                "owner": owner,
                "revision": revision if revision and revision.strip() else candidate["event_id"],
            }
            try:
                with single_attempt_transport(retry_rate_limits=True):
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
        # The source may have been retired since the owner's join snapshot. The slot is then native recovery only.
        return decoded, source_current


async def _verify_publication(
    client: nio.AsyncClient,
    room_id: str,
    destination: tuple[str, str],
) -> dict[str, object] | None:
    for delay in _PUBLICATION_VERIFY_DELAYS:
        if delay:
            await asyncio.sleep(delay)
        try:
            async with asyncio.timeout(SCHEDULE_STATE_PROBE_TIMEOUT_SECONDS):
                event = await read_schedule_event(client, room_id, destination)
        except (ScheduledTaskStateReadError, TimeoutError):
            continue
        if event is not None:
            return event
    return None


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
                and _joined(room, user_id)
                and room.power_levels.can_user_send_state(user_id, address[0])
            ):
                await put_schedule_state(writer, room.room_id, address, content)
                return
    msg = "No managed writer with schedule state power"
    raise SchedulingError(msg)
