"""Synthetic Matrix state shared by tag recovery and snooze delivery tests."""

from __future__ import annotations

import time
from typing import TYPE_CHECKING, Any

import nio

from mindroom.background_tasks import wait_for_background_tasks
from mindroom.reactive_triggers.models import (
    ReactiveTriggerRecord,
    ThreadCheckpoint,
    ThreadTagSourceSpec,
    TriggerTargetSpec,
)
from mindroom.reactive_triggers.service import ReactiveTriggerService
from mindroom.reactive_triggers.store import ReactiveTriggerStore
from mindroom.thread_tags import THREAD_TAGS_EVENT_TYPE
from tests.journal_membership_helpers import admit_room_membership
from tests.scheduling_helpers import SharedScheduleRoom, persist_schedule_writer

if TYPE_CHECKING:
    from collections.abc import Collection

    import pytest

    from mindroom.bot import AgentBot


ROOM = "!room:localhost"
HUMAN = "@alice:localhost"
ROOT = "$thread"
TS = 1_765_000_000_000
MS = 1_764_999_999_123
RESOLVED = '["$thread","resolved"]'
SNOOZED = '["$thread","snoozed"]'
WAITING = '["$thread","waiting"]'


class ThreadTagRoom(SharedScheduleRoom):
    """Serve aggregate and canonical tags to the bot's actual room recovery owners."""

    def __init__(self, bot: AgentBot) -> None:
        self.bot = bot
        self.writer = bot.agent_user.user_id
        persist_schedule_writer(bot.runtime_paths, self.writer, entity_name=bot.agent_name)
        super().__init__({self.writer: 100, HUMAN: 50}, room_id=ROOM)
        self._put("m.room.create", "", {"room_version": "11"}, self.writer)
        self._put("m.room.history_visibility", "", {"history_visibility": "shared"}, self.writer)
        self._server_ts = TS
        self.matrix_client = bot.client = super().client(self.writer)
        self.matrix_client.joined_rooms.return_value = nio.JoinedRoomsResponse([ROOM])
        self.tag_read_errors: dict[str, nio.RoomGetStateEventError] = {}

        async def send(
            response_type: type,
            method: str,
            path: str,
            *,
            response_data: tuple[str, str, str],
        ) -> nio.Response:
            event_type, key, room_id = response_data
            assert (response_type, method, room_id) == (nio.RoomGetStateEventResponse, "GET", ROOM)
            assert "format=event" in path
            if event_type == THREAD_TAGS_EVENT_TYPE and key in self.tag_read_errors:
                return self.tag_read_errors[key]
            event = self.events.get((event_type, key))
            if event is None:
                return nio.RoomGetStateEventError("missing", "M_NOT_FOUND", http_status=404)
            return nio.RoomGetStateEventResponse(dict(event), event_type, key, room_id)

        self.matrix_client._send.side_effect = send

    def filtered(self, room_id: str, types: Collection[str]) -> nio.RoomGetStateResponse:
        """Return a strict room-state snapshot of the requested types."""
        events = [event for event in self.events.values() if event["type"] in types]
        response = nio.RoomGetStateResponse(events, room_id)
        response.is_strict_filtered_state = True
        return response

    def tag(self, key: str, content: dict[str, Any], *, sender: str = HUMAN) -> None:
        """Seed a tag with an authenticated server clock."""
        self._put(THREAD_TAGS_EVENT_TYPE, key, content, sender)
        self.events[THREAD_TAGS_EVENT_TYPE, key]["origin_server_ts"] = TS

    def content(self, key: str) -> dict[str, Any]:
        """Return the current tag content from synthetic server state."""
        return self.events[THREAD_TAGS_EVENT_TYPE, key]["content"]

    def watch_resolution(self) -> ReactiveTriggerStore:
        """Register addition and removal watchers with initially absent state."""
        store = self.bot.orchestrator.reactive_triggers.store
        assert store is not None
        now = time.time()
        for transition in ("added", "removed"):
            store.create_trigger(
                ReactiveTriggerRecord(
                    trigger_id=transition,
                    owner_user_id=HUMAN,
                    source=ThreadTagSourceSpec(room_id=ROOM, thread_id=ROOT, tag="resolved", transition=transition),
                    target=TriggerTargetSpec(
                        agent=self.bot.agent_name,
                        room_id=ROOM,
                        thread_id=ROOT,
                        prompt="Check tag",
                    ),
                    once=False,
                    created_at=now,
                    updated_at=now,
                ),
                initial_checkpoint=ThreadCheckpoint(tag_present=False, state_event_id=None, updated_at=now),
            )
        return store

    async def restart_watchers(self, monkeypatch: pytest.MonkeyPatch) -> ReactiveTriggerStore:
        """Restart the reactive owner without carrying over its transient state."""
        runtime = self.bot.orchestrator
        service = runtime.reactive_triggers
        await service.stop()
        store = ReactiveTriggerStore(self.bot.runtime_paths)
        restarted = ReactiveTriggerService(
            runtime_paths=self.bot.runtime_paths,
            config_provider=service.config_provider,
            bots=service.bots,
            memberships=service.memberships,
            store=store,
        )
        monkeypatch.setattr(runtime, "reactive_triggers", restarted)
        return store

    async def recover(self, mode: str) -> None:
        """Exercise real admission and wait for all owned recovery tasks."""
        runtime = self.bot.orchestrator.scheduled_tasks
        if mode == "inline":
            await self.bot._restore_joined_room(ROOM)
        else:
            principal = self.bot.journal_principal()
            await admit_room_membership(principal, ROOM, "join")
            position = await principal.ingestion_membership_position(ROOM)
            assert position is not None
            await self.bot._room_lifecycle._remember_invited_room(ROOM)
            runtime.queue_room_recovery(
                self.bot,
                {ROOM},
                epoch=position.membership_epoch if mode == "reported" else None,
            )
        assert await wait_for_background_tasks(timeout=2, owner=self.bot._runtime_view)


def metadata(**fields: object) -> dict[str, object]:
    """Build historical metadata with a millisecond date unless overridden."""
    return {"set_by": HUMAN, "set_at": MS, **fields}
