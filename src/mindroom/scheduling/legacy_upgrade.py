"""Publish the sole canonical slot for a pending legacy schedule, then retire its source."""

from __future__ import annotations

import asyncio
from contextlib import contextmanager
from contextvars import ContextVar
from typing import TYPE_CHECKING

from mindroom.entity_resolution import entity_identity_registry, owner_matrix_id, persisted_bot_user_ids
from mindroom.logging_config import get_logger
from mindroom.matrix.mentions import parse_mentions_in_text
from mindroom.matrix_content_keys import SCHEDULED_SLOT_EVENT_TYPE, SCHEDULED_TASK_EVENT_TYPE
from mindroom.scheduling.errors import (
    ScheduledTaskStateReadError,
    ScheduledTaskStateRefusedError,
    ScheduledTaskStorageError,
    SchedulingError,
)
from mindroom.scheduling.executor import scheduled_trigger_message_type
from mindroom.scheduling.slots import migrated_slot_id, schedule_address
from mindroom.scheduling.tasks import (
    decode_legacy_pending,
    decode_slot_event,
    put_schedule_state,
    read_schedule_event,
    scheduled_task_state_lock,
    trusted_schedule_content,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

    import nio

    from mindroom.bot import AgentBot
    from mindroom.scheduling.runtime import ScheduledTaskRuntime
    from mindroom.scheduling.tasks import ScheduledTaskRecord

__all__ = ["defer_upgrades", "pending_legacy_events", "recover_room"]

logger = get_logger(__name__)
_PUBLICATION_VERIFY_DELAYS = (0, 0.25, 1.0)
_PUBLICATION_READ_TIMEOUT = 5.0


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


_nominate: ContextVar[Callable[[ScheduledTaskRuntime, AgentBot, nio.MatrixRoom], bool] | None] = ContextVar(
    "legacy_schedule_nomination",
    default=None,
)


@contextmanager
def defer_upgrades(runtime: ScheduledTaskRuntime) -> Iterator[None]:
    """Hand off only rooms known to have pending legacy state, once per setup pass."""
    pending: dict[str, tuple[bool, AgentBot]] | None = {}
    completed = False

    def nominate(candidate_runtime: ScheduledTaskRuntime, bot: AgentBot, room: nio.MatrixRoom) -> bool:
        if candidate_runtime is not runtime or bot.client is None:
            return False
        if pending is None:
            return not completed  # An inherited join from failed setup cannot establish legacy authority.
        user_id = bot.client.user_id
        can_write = _joined(room, user_id) and room.power_levels.can_user_send_state(user_id, SCHEDULED_SLOT_EVENT_TYPE)
        existing = pending.get(room.room_id)
        if existing is None or (can_write and not existing[0]):
            pending[room.room_id] = can_write, bot
        return True

    token = _nominate.set(nominate)
    try:
        yield
        completed = True
    finally:
        rooms, pending = pending, None  # A child task can outlive its inherited scope.
        _nominate.reset(token)
    for room_id, (_, bot) in (rooms or {}).items():
        bot.create_owned_task(_restore_after_setup(runtime, bot, room_id), name=f"legacy_schedule_upgrade:{room_id}")


async def _restore_after_setup(runtime: ScheduledTaskRuntime, bot: AgentBot, room_id: str) -> None:
    # A nomination proves presence of pending state, not authority. Reuse the normal fresh read and checks.
    await runtime.restore_room(bot, room_id)


async def recover_room(
    runtime: ScheduledTaskRuntime,
    bot: AgentBot,
    room: nio.MatrixRoom,
    sources: list[dict[str, object]],
) -> int:
    """Defer only the legacy part of a setup restore; other joins can convert immediately."""
    if (nominate := _nominate.get()) is not None and nominate(runtime, bot, room):
        return 0
    client = bot.client
    if client is None:
        return 0
    restored = 0
    for source in sources:
        task = await _upgrade_legacy_event(client, room, source, runtime)
        if task is not None:
            restored += await runtime.restore_owned_task(bot, client, room, task)
    return restored


def _joined(room: nio.MatrixRoom, user_id: str) -> bool:
    return user_id in room.users and user_id not in room.invited_users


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
def _slot_owner(task: ScheduledTaskRecord, room: nio.MatrixRoom, runtime: ScheduledTaskRuntime) -> str:
    paths, config = runtime.runtime_paths, runtime.config_provider()
    router = owner_matrix_id(paths)
    if task.owner_id is not None and task.owner_id != router:
        return task.owner_id
    agents = sorted(
        m.full_id for m in entity_identity_registry(config, paths).current_ids.values() if m.full_id != router
    )
    mentioned = parse_mentions_in_text(task.workflow.message, config, paths)[1]
    trigger = "m.room.encrypted" if room.encrypted else scheduled_trigger_message_type(task.workflow.silent)
    owner = next(
        (
            user_id
            for user_id in [*(user for user in mentioned if user in agents), *agents]
            if _joined(room, user_id) and room.power_levels.can_user_send_message(user_id, trigger)
        ),
        None,
    )
    if owner is None:
        msg = "The router's schedule has no eligible heir"
        raise SchedulingError(msg)
    return owner


async def _upgrade_legacy_event(
    client: nio.AsyncClient,
    room: nio.MatrixRoom,
    candidate: dict[str, object],
    runtime: ScheduledTaskRuntime,
) -> ScheduledTaskRecord | None:
    """Verify and convert one candidate without suppressing unrelated schedules on IO failure."""
    room_id = room.room_id
    authors = persisted_bot_user_ids(runtime.runtime_paths)
    legacy = decode_legacy_pending(room_id, candidate, authors)
    if legacy is None:
        return None
    task, payload = legacy
    old_id = task.task_id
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
                owner = _slot_owner(task, room, runtime)
                revision = task.revision
                content = {
                    **payload,
                    "task_id": slot_id,
                    "legacy_id": old_id,
                    "owner": owner,
                    "revision": revision if revision and revision.strip() else candidate["event_id"],
                }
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
