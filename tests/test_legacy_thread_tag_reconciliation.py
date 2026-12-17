"""Legacy retirement depends on successful watcher recovery, not a cached room."""

from __future__ import annotations

from typing import TYPE_CHECKING
from unittest.mock import AsyncMock

import nio
import pytest

from mindroom.reactive_triggers import service as reactive_service
from mindroom.thread_tags import THREAD_TAGS_EVENT_TYPE
from tests.scheduled_task_room_fixtures import native_bot as native_bot  # noqa: PLC0414 - pytest fixture
from tests.thread_tag_recovery_helpers import RESOLVED, ROOM, ROOT, TS, ThreadTagRoom, metadata

if TYPE_CHECKING:
    from mindroom.bot import AgentBot


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["retained", "inline"])
async def test_retirement_requires_reconciled_watchers(
    native_bot: AgentBot,
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
) -> None:
    """Recover an offline removal despite a warm cache or a failed inline watcher read."""
    room = ThreadTagRoom(native_bot)
    cached = room.matrix_client.rooms.pop(ROOM)
    legacy = {"tags": {"resolved": metadata()}}
    room.tag(ROOT, legacy)
    store = room.watch_resolution()
    put = room.matrix_client.room_put_state.side_effect

    async def interrupt_retirement(*, state_key: str, **kwargs: object) -> nio.Response:
        if state_key == ROOT:
            return nio.RoomPutStateError("unavailable", "M_LIMIT_EXCEEDED")
        response = await put(state_key=state_key, **kwargs)
        room.events[THREAD_TAGS_EVENT_TYPE, RESOLVED]["origin_server_ts"] = TS + 1
        return response

    room.matrix_client.room_put_state.side_effect = interrupt_retirement
    await room.recover("retained")
    assert room.content(ROOT) == legacy
    assert not store.list_due_firings()
    checkpoint = store.get_thread_checkpoint("removed")
    assert checkpoint is not None
    assert checkpoint.tag_present

    room.matrix_client.room_put_state.side_effect = put
    store = await room.restart_watchers(monkeypatch)
    room.tag(RESOLVED, {})
    room.events[THREAD_TAGS_EVENT_TYPE, RESOLVED].update(event_id="$offline-removal", origin_server_ts=TS + 2)
    room.matrix_client.rooms[ROOM] = cached  # Restored before receiving any current frame for the room.
    if mode == "inline":
        read = AsyncMock(return_value=nio.RoomGetStateError("unavailable"))
        with monkeypatch.context() as patch:
            patch.setattr(reactive_service, "read_filtered_room_state", read)
            await room.recover("inline")
        read.assert_awaited_once()
        assert room.content(ROOT) == legacy
        assert not store.list_due_firings()

    await room.recover(mode)
    assert [firing.dedupe_key for firing in store.list_due_firings()] == ["$offline-removal"]
    assert room.content(ROOT) == {}
    checkpoint = store.get_thread_checkpoint("added")
    assert checkpoint is not None
    assert not checkpoint.tag_present
    await native_bot.orchestrator.reactive_triggers.stop()
