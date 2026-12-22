"""Thread-tag recovery requires authoritative point-read event envelopes."""

from __future__ import annotations

from typing import TYPE_CHECKING
from unittest.mock import AsyncMock

import nio
import pytest

from tests.scheduled_task_room_fixtures import native_bot as native_bot  # noqa: PLC0414 - pytest fixture
from tests.thread_tag_recovery_helpers import ROOM, ROOT, ThreadTagRoom, metadata

if TYPE_CHECKING:
    from mindroom.bot import AgentBot


@pytest.mark.asyncio
async def test_legacy_upgrade_probes_event_format_before_reading_tags(
    native_bot: AgentBot,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A homeserver returning ordinary bare content cannot supply import provenance."""
    room = ThreadTagRoom(native_bot)
    legacy = {"tags": {"resolved": metadata()}}
    room.tag(ROOT, legacy)

    def bare_state(*_args: object, response_data: tuple[str, str, str]) -> nio.RoomGetStateEventResponse:
        event_type, key, _ = response_data
        return nio.RoomGetStateEventResponse(room.events[event_type, key]["content"], *response_data)

    room.matrix_client._send.side_effect = bare_state
    observe = AsyncMock()
    monkeypatch.setattr(native_bot.orchestrator.reactive_triggers, "observe_state_event", observe)
    await room.recover("inline")

    point_reads = [call.kwargs["response_data"] for call in room.matrix_client._send.await_args_list]
    assert point_reads == [("m.room.create", "", ROOM)]
    observe.assert_not_awaited()
    room.matrix_client.room_put_state.assert_not_awaited()
    assert room.content(ROOT) == legacy
