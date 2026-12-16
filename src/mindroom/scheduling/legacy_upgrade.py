"""Publish the sole canonical slot for a pending legacy schedule, then retire its source."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING

from mindroom.entity_resolution import entity_identity_registry, owner_matrix_id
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
    migrated_slot_content,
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

__all__ = ["is_joined", "legacy_owner_is_current", "recover_source"]

logger = get_logger(__name__)
_PUBLICATION_VERIFY_DELAYS = (0, 0.25, 1.0)


async def recover_source(
    runtime: ScheduledTaskRuntime,
    bot: AgentBot,
    client: nio.AsyncClient,
    room: nio.MatrixRoom,
    old_id: str,
    source: dict[str, object],
    authors: frozenset[str],
    *,
    epoch: int | None,
) -> None:
    """Convert one source within the scheduler's batch; contain failure, not cancellation."""
    room_id = room.room_id
    try:
        if not await runtime.recovery_is_current(bot, client, room_id, epoch):
            return
        slot = await _publish_legacy_slot(runtime, bot, client, room, old_id, source, authors, epoch=epoch)
        if slot is None or not await runtime.recovery_is_current(bot, client, room_id, epoch):
            return
        if slot.status == "pending":
            await runtime.restore_owned_task(bot, client, room, slot, legacy=(source, authors), epoch=epoch)
        # Verification commits the move. Retirement must not hold the slot's runner or mutation lock.
        address = SCHEDULED_TASK_EVENT_TYPE, old_id
        async with schedule_state_address_lock(client, room_id, address):
            with single_attempt_transport():
                if await _source_is_current(runtime, bot, client, room_id, old_id, source, authors, epoch):
                    await _write(client, room, address, {}, authors, runtime)
    except SchedulingError as error:
        logger.warning("scheduled_task_upgrade_blocked", room_id=room_id, task_id=old_id, error=str(error))
    except Exception:
        logger.exception("scheduled_task_upgrade_failed", room_id=room_id, task_id=old_id)


def is_joined(room: nio.MatrixRoom, user_id: str) -> bool:
    """Whether the bridge can treat this room member as joined, not invited."""
    return user_id in room.users and user_id not in room.invited_users


async def _source_is_current(
    runtime: ScheduledTaskRuntime,
    bot: AgentBot,
    client: nio.AsyncClient,
    room_id: str,
    old_id: str,
    expected: dict[str, object],
    authors: frozenset[str],
    epoch: int | None,
) -> bool:
    current = await read_schedule_event(client, room_id, (SCHEDULED_TASK_EVENT_TYPE, old_id))
    return (
        current is not None
        and isinstance(current.get("event_id"), str)
        and all(expected.get(key) == current.get(key) for key in ("event_id", "sender", "content"))
        and trusted_schedule_content(room_id, current, authors) is not None
        and await runtime.recovery_is_current(bot, client, room_id, epoch)
    )


async def _retained_owner(
    runtime: ScheduledTaskRuntime,
    room: nio.MatrixRoom,
    name: str,
    user_id: str,
    *,
    require_live: bool,
) -> AgentBot | None:
    """Prove the registered owner's retention; delegated admission also requires a live bot."""
    bot = runtime._current_bot(name, require_live=require_live)
    if bot is None or not is_joined(room, user_id) or bot.agent_name != name or bot.agent_user.user_id != user_id:
        return None
    client = bot.client
    if (
        (client is None or client.user_id == user_id)
        and await bot.retains_joined_room(room.room_id)
        and runtime._current_bot(name, require_live=require_live) is bot
        and bot.client is client
    ):
        return bot
    return None


async def legacy_owner_is_current(
    runtime: ScheduledTaskRuntime,
    bot: AgentBot,
    client: nio.AsyncClient,
    room: nio.MatrixRoom,
    task: ScheduledTaskRecord,
    owner: str,
    legacy: tuple[dict[str, object], frozenset[str]],
    epoch: int | None,
) -> bool:
    """Delegate only to the retained generation and after freshly authenticating the original source."""
    if task.legacy_id is None or task.owner_id is None:
        return False
    heir = await _retained_owner(runtime, room, owner, task.owner_id, require_live=True)
    if heir is None or (sender := heir.client) is None or not heir.accepting_work:
        return False
    source, authors = legacy
    return (
        await _source_is_current(runtime, bot, client, room.room_id, task.legacy_id, source, authors, epoch)
        and runtime._current_bot(owner, require_live=True) is heir
        and heir.accepting_work
        and heir.client is sender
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
            and await _retained_owner(runtime, room, name, user_id, require_live=False) is not None
        ):
            return user_id
    msg = "The router's schedule has no eligible retained heir"
    raise SchedulingError(msg)


async def _publish_legacy_slot(
    runtime: ScheduledTaskRuntime,
    bot: AgentBot,
    client: nio.AsyncClient,
    room: nio.MatrixRoom,
    old_id: str,
    candidate: dict[str, object],
    authors: frozenset[str],
    *,
    epoch: int | None,
) -> ScheduledTaskRecord | None:
    """Read or publish the canonical slot under its physical address lock."""
    room_id = room.room_id
    if (task := decode_legacy_pending(room_id, old_id, candidate)) is None:
        return None
    slot_id = migrated_slot_id(room_id, old_id)
    destination = schedule_address(slot_id)
    async with schedule_state_address_lock(client, room_id, destination):
        event = await read_schedule_event(client, room_id, destination)
        if event is None:
            owner = await _slot_owner(task, room, runtime)
            # The heir lookup may wait on a DM proof. The snapshot only nominates the source.
            if not await _source_is_current(runtime, bot, client, room_id, old_id, candidate, authors, epoch):
                return None
            content = migrated_slot_content(task, candidate, slot_id, owner=owner)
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
        if decoded is None or decoded.legacy_id != old_id:
            logger.warning("scheduled_task_upgrade_destination_unverified", room_id=room_id, task_id=old_id)
            return None
        # The actual owner can recover a committed slot even if the old address has already been retired.
        return decoded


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
                and is_joined(room, user_id)
                and room.power_levels.can_user_send_state(user_id, address[0])
            ):
                await put_schedule_state(writer, room.room_id, address, content)
                return
    msg = "No managed writer with schedule state power"
    raise SchedulingError(msg)
