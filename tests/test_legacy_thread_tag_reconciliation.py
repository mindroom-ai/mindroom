"""Legacy retirement depends on successful watcher recovery, not a cached room."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, cast
from unittest.mock import AsyncMock

import nio
import pytest

from mindroom.reactive_triggers import service as reactive_service
from mindroom.thread_tags import THREAD_TAGS_EVENT_TYPE
from tests.bot_helpers import make_test_agent_bot
from tests.scheduled_task_room_fixtures import native_bot as native_bot  # noqa: PLC0414 - pytest fixture
from tests.support.config_reload import swap_fleet_bot
from tests.support.turn_deps import install_runtime_journal_support
from tests.thread_tag_recovery_helpers import HUMAN, RESOLVED, ROOM, ROOT, ThreadTagRoom, metadata

if TYPE_CHECKING:
    from mindroom.bot import AgentBot
    from tests.runtime_fakes import ReadyRuntime


def _replace_room_bot(room: ThreadTagRoom, runtime: ReadyRuntime) -> AgentBot:
    """Replace the bot in the fleet without replacing its shared watcher service."""
    room.bot.running = False
    replacement = make_test_agent_bot(room.bot.agent_user, orchestrator=runtime)
    replacement.running = replacement._first_sync_done = True
    replacement.client = room.matrix_client
    install_runtime_journal_support(replacement)
    swap_fleet_bot(runtime, replacement.agent_name, replacement)
    room.bot = replacement
    return replacement


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["retained", "inline", "inline-read-failed"])
async def test_retirement_requires_reconciled_watchers(
    native_bot: AgentBot,
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
) -> None:
    """A bot reload must reconcile offline transitions before retiring the last legacy source."""
    room = ThreadTagRoom(native_bot)
    cached = room.matrix_client.rooms.pop(ROOM)
    runtime = cast("ReadyRuntime", native_bot.orchestrator)
    service = runtime.reactive_triggers
    legacy = {"tags": {"resolved": metadata()}}
    room.tag(ROOT, legacy)
    store = room.watch_resolution()
    put = room.matrix_client.room_put_state.side_effect

    async def interrupt_retirement(*, state_key: str, **kwargs: object) -> nio.Response:
        if state_key == ROOT:
            return nio.RoomPutStateError("unavailable", "M_LIMIT_EXCEEDED")
        return await put(state_key=state_key, **kwargs)

    room.matrix_client.room_put_state.side_effect = interrupt_retirement
    await room.recover("retained")
    assert room.content(ROOT) == legacy
    assert not store.list_due_firings()
    checkpoint = store.get_thread_checkpoint("removed")
    assert checkpoint is not None
    assert checkpoint.tag_present

    room.matrix_client.room_put_state.side_effect = put
    room._put(THREAD_TAGS_EVENT_TYPE, RESOLVED, {}, HUMAN)
    room.events[THREAD_TAGS_EVENT_TYPE, RESOLVED]["event_id"] = "$offline-removal"
    replacement = _replace_room_bot(room, runtime)
    room.matrix_client.rooms[ROOM] = cached  # Restored before receiving a current frame for the room.
    if mode == "inline-read-failed":
        read = AsyncMock(return_value=nio.RoomGetStateError("unavailable"))
        with monkeypatch.context() as patch:
            patch.setattr(reactive_service, "read_filtered_room_state", read)
            await room.recover("inline")
        read.assert_awaited_once()
        assert room.content(ROOT) == legacy
    else:
        warm_user = replace(native_bot.agent_user, agent_name="mindroom_router", user_id="@mindroom_router:localhost")
        warm_bot = make_test_agent_bot(warm_user, orchestrator=runtime)
        warm_bot.running = True
        warm_bot.client = room.client(warm_user.user_id)
        assert service._still_watched(replacement, ROOM)

    await room.recover("retained" if mode == "retained" else "inline")
    assert room.content(ROOT) == {}
    assert [firing.dedupe_key for firing in store.list_due_firings()] == ["$offline-removal"]
    room._put(THREAD_TAGS_EVENT_TYPE, RESOLVED, metadata(), HUMAN)
    added = room.events[THREAD_TAGS_EVENT_TYPE, RESOLVED]
    added["event_id"] = "$genuine-add"
    await service.observe_state_event(ROOM, added)
    await service.observe_state_event(ROOM, added)
    assert sorted(firing.dedupe_key for firing in store.list_due_firings()) == ["$genuine-add", "$offline-removal"]
    await service.stop()
