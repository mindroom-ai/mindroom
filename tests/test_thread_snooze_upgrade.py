"""Room tag recovery must preserve native snooze delivery."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock

import nio
import pytest

from mindroom import legacy_thread_tags
from mindroom.thread_snooze import SNOOZE_RETRY_DELAY, SNOOZE_STALE_AFTER
from mindroom.thread_tags import THREAD_TAGS_EVENT_TYPE, ThreadTagRecord
from tests.scheduled_task_room_fixtures import native_bot as native_bot  # noqa: PLC0414 - pytest fixture
from tests.thread_tag_recovery_helpers import RESOLVED, ROOM, ROOT, SNOOZED, TS, WAITING, ThreadTagRoom, metadata

if TYPE_CHECKING:
    from mindroom.bot import AgentBot


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["due", "retry", "lagging-point", "lagging-snapshot"])
async def test_resolution_import_does_not_cancel_a_native_snooze_wake(
    native_bot: AgentBot,
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
) -> None:
    """Restored snoozes and wake-message retries still deliver before legacy resolution can become canonical."""
    room = ThreadTagRoom(native_bot)
    # Set a real wake deadline and advance only the runtime's clock to it, without waiting for its loop.
    now = datetime.fromtimestamp(TS / 1000, UTC) + timedelta(seconds=10)
    clock = SimpleNamespace(time_ns=lambda: round(now.timestamp() * 1000) * 1_000_000)
    monkeypatch.setattr(legacy_thread_tags, "time", clock)
    until = now - timedelta(seconds=1) if mode == "retry" else now
    room.tag(SNOOZED, metadata(set_at="2025-12-06T10:11:12Z", data={"until": until.isoformat()}))
    coordinator = native_bot.orchestrator.thread_snooze
    monkeypatch.setattr(coordinator, "bots", lambda: {native_bot.agent_name: native_bot})
    runtime = coordinator._runtime
    monkeypatch.setattr(runtime, "_clock", lambda: now)
    send_message = AsyncMock(return_value="$wake")
    monkeypatch.setattr(type(native_bot.hook_context), "send_message", send_message)
    if mode == "retry":
        send_message.side_effect = [None, "$wake"]
        await coordinator.restore_room(native_bot, ROOM)
        await runtime._wake_due()
        assert room.content(SNOOZED) == {}
        room.events[THREAD_TAGS_EVENT_TYPE, SNOOZED]["origin_server_ts"] = clock.time_ns() // 1_000_000
        send_message.reset_mock()
        now += SNOOZE_RETRY_DELAY
    legacy = {"tags": {"resolved": metadata(), "waiting": metadata()}}
    room.tag(ROOT, legacy)
    read_state = room.matrix_client.room_get_state.side_effect

    async def lagging_snapshot(room_id: str) -> nio.RoomGetStateResponse:
        snapshot = await read_state(room_id)
        snapshot.events[:] = [event for event in snapshot.events if event["state_key"] != SNOOZED]
        return snapshot

    if mode == "lagging-snapshot":
        room.matrix_client.room_get_state.side_effect = lagging_snapshot
        coordinator.snoozed(ROOM, ROOT, ThreadTagRecord.model_validate(room.content(SNOOZED)))
    elif mode == "lagging-point":
        room.tag_read_errors[SNOOZED] = nio.RoomGetStateEventError("missing", "M_NOT_FOUND", http_status=404)
    await room.recover("inline")
    room.matrix_client.room_get_state.side_effect = read_state
    room.tag_read_errors.clear()
    await runtime._wake_due()

    send_message.assert_awaited_once()
    assert send_message.await_args.args[:3] == (ROOM, "⏰ Snooze ended", ROOT)
    assert room.content(SNOOZED) == {}
    assert room.content(ROOT) == legacy
    assert (THREAD_TAGS_EVENT_TYPE, RESOLVED) not in room.events
    assert room.content(WAITING)["io.mindroom.original_ts"] == TS
    # A recovery after the stale wake-delivery horizon can complete the conversion.
    room.events[THREAD_TAGS_EVENT_TYPE, SNOOZED]["origin_server_ts"] = clock.time_ns() // 1_000_000
    now += SNOOZE_STALE_AFTER
    await room.recover("inline")
    assert room.content(ROOT) == legacy
    now += timedelta(milliseconds=1)
    await room.recover("inline")
    assert room.content(ROOT) == {}
    assert room.content(RESOLVED)["io.mindroom.original_ts"] == TS
