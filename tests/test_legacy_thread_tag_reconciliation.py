"""Conversion neither publishes to armed watches nor restores their state."""

from __future__ import annotations

import asyncio
import sqlite3
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, Mock

import pytest

from mindroom.matrix_filtered_state import read_filtered_room_state
from mindroom.reactive_triggers import service as reactive_service
from mindroom.thread_tags import THREAD_TAGS_EVENT_TYPE
from tests.scheduled_task_room_fixtures import make_schedule_bot
from tests.scheduled_task_room_fixtures import native_bot as native_bot  # noqa: PLC0414 - pytest fixture
from tests.thread_tag_recovery_helpers import HUMAN, RESOLVED, ROOM, ROOT, WAITING, ThreadTagRoom, metadata

if TYPE_CHECKING:
    from mindroom.bot import AgentBot


@pytest.mark.asyncio
async def test_retained_conversion_leaves_offline_removal_to_the_normal_watcher(
    native_bot: AgentBot,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Retiring an unrelated source must not consume an unseen canonical removal."""
    room = ThreadTagRoom(native_bot)
    service = native_bot.orchestrator.reactive_triggers
    room.tag(RESOLVED, metadata())
    store = room.watch_resolution()
    await service.restore_room(native_bot, ROOM)
    checkpoint = store.get_thread_checkpoint("removed")
    assert checkpoint is not None
    assert checkpoint.tag_present
    service._restored_rooms.clear()  # The room dropped out of the active sync window.
    room.matrix_client.rooms.clear()
    room._put(THREAD_TAGS_EVENT_TYPE, RESOLVED, {}, HUMAN)
    removal = room.events[THREAD_TAGS_EVENT_TYPE, RESOLVED]["event_id"]
    room.tag("$unrelated", {"tags": {"waiting": metadata()}})
    room.tag(ROOT, {"tags": {"resolved": metadata()}})
    read = AsyncMock(wraps=read_filtered_room_state)
    monkeypatch.setattr(reactive_service, "read_filtered_room_state", read)

    await room.recover("retained")

    read.assert_not_awaited()
    assert room.content("$unrelated") == {}
    assert room.content(ROOT) == room.content(RESOLVED) == {}
    assert store.get_thread_checkpoint("removed") == checkpoint
    assert not store.list_due_firings()
    assert ROOM not in service._restored_rooms

    room.matrix_client.rooms.update(room.client(room.writer).rooms)
    await service.restore_room(native_bot, ROOM)
    await service.restore_room(native_bot, ROOM)
    assert [firing.dedupe_key for firing in store.list_due_firings()] == [removal]

    warm = make_schedule_bot("watcher", native_bot.config, (ROOM,))
    warm.running = True
    monkeypatch.setattr(service, "bots", lambda: {warm.agent_name: warm})
    assert service._still_watched(native_bot, ROOM)
    read.reset_mock()
    room.tag("$sibling-setup", {"tags": {"waiting": metadata()}})
    async with service._restore_locks.setdefault(ROOM, asyncio.Lock()):
        await room.recover("inline")
    read.assert_not_awaited()
    assert ROOM in service._restored_rooms
    assert room.content("$sibling-setup") == {}


@pytest.mark.asyncio
@pytest.mark.parametrize("release", ["disable", "expiry"])
async def test_retained_upgrade_defers_only_missing_watched_keys(
    native_bot: AgentBot,
    monkeypatch: pytest.MonkeyPatch,
    release: str,
) -> None:
    """Sibling coverage proceeds and ordinary recovery retries when the pair is no longer watched."""
    room = ThreadTagRoom(native_bot)
    room.matrix_client.rooms.clear()
    legacy = {"tags": {"resolved": metadata(), "waiting": metadata()}}
    room.tag(ROOT, legacy)
    room.tag("$unwatched", {"tags": {"resolved": metadata()}})
    store = room.watch_resolution()
    monkeypatch.setattr(native_bot.config, "triggers", native_bot.config.triggers.model_copy(update={"enabled": False}))

    await room.recover("retained")

    assert room.content(ROOT) == legacy
    assert (THREAD_TAGS_EVENT_TYPE, RESOLVED) not in room.events
    assert room.content(WAITING)
    assert room.content("$unwatched") == {}
    assert not store.list_due_firings()
    with store._write_transaction() as conn:
        if release == "disable":
            conn.execute("UPDATE reactive_triggers SET enabled = 0")
        else:
            conn.execute("UPDATE reactive_triggers SET expires_at = 1")
    await room.recover("retained")
    assert room.content(ROOT) == {}
    assert room.content(RESOLVED)
    writes = room.matrix_client.room_put_state.await_count
    read = AsyncMock()
    monkeypatch.setattr(native_bot.orchestrator.reactive_triggers, "watched_thread_tags", read)
    await room.recover("retained")
    read.assert_not_awaited()
    assert room.matrix_client.room_put_state.await_count == writes


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["database", "unreadable-rule"])
async def test_watcher_inventory_failure_keeps_source(
    native_bot: AgentBot,
    monkeypatch: pytest.MonkeyPatch,
    failure: str,
) -> None:
    """Unreadable enabled rules are not proof that a canonical key can be created safely."""
    room = ThreadTagRoom(native_bot)
    legacy = {"tags": {"resolved": metadata()}}
    room.tag(ROOT, legacy)
    store = room.watch_resolution()
    if failure == "database":
        monkeypatch.setattr(store, "_read_connection", Mock(side_effect=sqlite3.OperationalError("busy")))
    else:
        with store._write_transaction() as conn:
            conn.execute("UPDATE reactive_triggers SET spec_json = '{}' WHERE trigger_id = 'added'")

    await room.recover("retained")

    assert room.content(ROOT) == legacy
    room.matrix_client.room_put_state.assert_not_awaited()
