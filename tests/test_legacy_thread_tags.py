"""Room recovery upgrades legacy thread tag state without turning it into new actions."""

from __future__ import annotations

import asyncio
import time
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

import nio
import pytest

from mindroom.background_tasks import wait_for_background_tasks
from mindroom.matrix.event_types import ROOM_SETTINGS_EVENT_TYPE
from mindroom.matrix_content_keys import SCHEDULED_TASK_EVENT_TYPES
from mindroom.reactive_triggers.models import (
    ReactiveTriggerRecord,
    ThreadCheckpoint,
    ThreadTagSourceSpec,
    TriggerTargetSpec,
)
from mindroom.thread_tags import THREAD_TAGS_EVENT_TYPE, get_thread_tags
from mindroom.turn_restrictions import draft_reopen_tombstone
from tests.journal_membership_helpers import admit_room_membership
from tests.scheduled_task_room_fixtures import make_schedule_bot
from tests.scheduled_task_room_fixtures import native_bot as native_bot  # noqa: PLC0414 - pytest fixture
from tests.scheduling_helpers import SharedScheduleRoom, persist_schedule_writer

if TYPE_CHECKING:
    from collections.abc import Collection

    from mindroom.bot import AgentBot

_ROOM = "!room:localhost"
_HUMAN = "@alice:localhost"
_ROOT = "$thread"
_TS = 1_765_000_000_000
_MS = 1_764_999_999_123
_RESOLVED = '["$thread","resolved"]'


class _Room(SharedScheduleRoom):
    def __init__(self, bot: AgentBot) -> None:
        self.bot = bot
        self.writer = bot.agent_user.user_id
        persist_schedule_writer(bot.runtime_paths, self.writer, entity_name=bot.agent_name)
        super().__init__({self.writer: 100, _HUMAN: 50}, room_id=_ROOM)
        self._put("m.room.create", "", {"room_version": "11"}, self.writer)
        self._put("m.room.history_visibility", "", {"history_visibility": "shared"}, self.writer)
        self.matrix_client = bot.client = super().client(self.writer)
        self.matrix_client.joined_rooms.return_value = nio.JoinedRoomsResponse([_ROOM])

        async def send(
            response_type: type,
            method: str,
            path: str,
            *,
            response_data: tuple[str, str, str],
        ) -> nio.Response:
            event_type, key, room_id = response_data
            assert (response_type, method, room_id) == (nio.RoomGetStateEventResponse, "GET", _ROOM)
            assert "format=event" in path
            event = self.events.get((event_type, key))
            if event is None:
                return nio.RoomGetStateEventError("missing", "M_NOT_FOUND", http_status=404)
            return nio.RoomGetStateEventResponse(dict(event), event_type, key, room_id)

        self.matrix_client._send.side_effect = send

    def filtered(self, room_id: str, types: Collection[str]) -> nio.RoomGetStateResponse:
        events = [event for event in self.events.values() if event["type"] in types]
        response = nio.RoomGetStateResponse(events, room_id)
        response.is_strict_filtered_state = True
        return response

    def tag(self, key: str, content: dict[str, Any], *, sender: str = _HUMAN) -> None:
        self._put(THREAD_TAGS_EVENT_TYPE, key, content, sender)
        self.events[THREAD_TAGS_EVENT_TYPE, key]["origin_server_ts"] = _TS

    def content(self, key: str) -> dict[str, Any]:
        return self.events[THREAD_TAGS_EVENT_TYPE, key]["content"]

    async def recover(self, mode: str) -> None:
        runtime = self.bot.orchestrator.scheduled_tasks
        if mode == "inline":
            await self.bot._restore_joined_room(_ROOM)
        else:
            principal = self.bot.journal_principal()
            await admit_room_membership(principal, _ROOM, "join")
            position = await principal.ingestion_membership_position(_ROOM)
            assert position is not None
            await self.bot._room_lifecycle._remember_invited_room(_ROOM)
            runtime.queue_room_recovery(
                self.bot,
                {_ROOM},
                epoch=position.membership_epoch if mode == "reported" else None,
            )
        assert await wait_for_background_tasks(timeout=2, owner=self.bot._runtime_view)


def _metadata(**fields: object) -> dict[str, object]:
    return {"set_by": _HUMAN, "set_at": _MS, **fields}


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["inline", "retained", "reported"])
async def test_schedule_recovery_keeps_tag_discovery_out_of_its_state_query(
    native_bot: AgentBot,
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
) -> None:
    """An ordinary room's tags use the snooze snapshot or a separate tag-only read, never the schedule read."""
    room = _Room(native_bot)
    room.tag(_RESOLVED, _metadata(set_at="2025-12-06T10:11:12Z"))
    reads: list[set[str]] = []

    async def filtered(_client: nio.AsyncClient, room_id: str, types: Collection[str]) -> nio.RoomGetStateResponse:
        reads.append(set(types))
        return room.filtered(room_id, types)

    monkeypatch.setattr(type(room.matrix_client), "room_get_filtered_state", filtered, raising=False)
    await room.recover(mode)

    assert reads == [
        {"m.room.create", "m.room.member", "m.room.power_levels", "m.room.encryption", *SCHEDULED_TASK_EVENT_TYPES},
        {THREAD_TAGS_EVENT_TYPE, ROOM_SETTINGS_EVENT_TYPE} if mode == "inline" else {THREAD_TAGS_EVENT_TYPE},
    ]
    room.matrix_client.room_get_state_event.assert_not_awaited()
    room.matrix_client.room_put_state.assert_not_awaited()


@pytest.mark.asyncio
async def test_slow_tag_discovery_does_not_hold_up_other_retained_rooms(
    native_bot: AgentBot,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A blocked tag-only read neither delays other schedule recovery nor survives release."""
    room = _Room(native_bot)
    other_room = "!second:localhost"
    started, finished, second_room_read = asyncio.Event(), asyncio.Event(), asyncio.Event()

    async def filtered(_client: nio.AsyncClient, room_id: str, types: Collection[str]) -> nio.RoomGetStateResponse:
        if room_id == _ROOM and tuple(types) == (THREAD_TAGS_EVENT_TYPE,):
            started.set()
            try:
                await asyncio.Future()
            finally:
                finished.set()
        if room_id == other_room and set(SCHEDULED_TASK_EVENT_TYPES).issubset(types):
            second_room_read.set()
        return room.filtered(room_id, types)

    monkeypatch.setattr(type(room.matrix_client), "room_get_filtered_state", filtered, raising=False)
    for room_id in (_ROOM, other_room):
        await admit_room_membership(native_bot.journal_principal(), room_id, "join")
        await native_bot._room_lifecycle._remember_invited_room(room_id)
    schedules = native_bot.orchestrator.scheduled_tasks
    schedules.queue_room_recovery(native_bot, {_ROOM, other_room})

    async with asyncio.timeout(3):
        await started.wait()
        await second_room_read.wait()
        await schedules.release({native_bot.agent_name})
        await finished.wait()


@pytest.mark.asyncio
async def test_retained_recovery_reuses_unfiltered_room_state(native_bot: AgentBot) -> None:
    """A homeserver without strict filtering need not send the same state twice for discovery."""
    room = _Room(native_bot)
    room.tag(_RESOLVED, _metadata(set_at="2025-12-06T10:11:12Z"))

    await room.recover("retained")

    room.matrix_client.room_get_state.assert_awaited_once_with(_ROOM)


@pytest.mark.asyncio
async def test_inline_reuses_full_state_when_another_bot_watches_the_room(
    native_bot: AgentBot,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A second bot joining an ordinary room needs only its existing schedule-state read."""
    room = _Room(native_bot)
    watcher = make_schedule_bot("watcher", native_bot.config, (_ROOM,))
    watcher.client = room.client("@mindroom_watcher:localhost")
    watcher.running = True
    snoozes = native_bot.orchestrator.thread_snooze
    monkeypatch.setattr(snoozes, "bots", lambda: {"watcher": watcher, native_bot.agent_name: native_bot})
    await snoozes.restore_room(watcher, _ROOM)

    await room.recover("inline")

    room.matrix_client.room_get_state.assert_awaited_once_with(_ROOM)
    room.matrix_client.room_get_state_event.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["inline", "retained", "reported"])
async def test_recovery_upgrades_mixed_tags_and_keeps_canonical_edits(
    native_bot: AgentBot,
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
) -> None:
    """Ordinary readers see the original attribution and dates, without reviving any occupied keys."""
    room = _Room(native_bot)

    async def filtered(_client: nio.AsyncClient, room_id: str, types: Collection[str]) -> nio.RoomGetStateResponse:
        return room.filtered(room_id, types)

    monkeypatch.setattr(type(room.matrix_client), "room_get_filtered_state", filtered, raising=False)
    room.tag(
        _ROOT,
        {"tags": {"Resolved": _metadata(), "priority": _metadata(), "gone": _metadata(), "reopened": _metadata()}},
    )
    override = _metadata(set_at="2025-12-06T10:11:12.123456Z", data={"level": "high"})
    room.tag('["$thread", "priority"]', override)
    room.tag('["$thread","gone"]', {})
    room.tag('["$thread","reopened"]', draft_reopen_tombstone())
    room.tag(
        "$on-behalf",
        {"tags": {"blocked": _metadata(set_at="2025-12-06T10:11:12.123456Z", note="Waiting")}},
        sender=room.writer,
    )

    await room.recover(mode)

    assert room.content(_ROOT) == room.content("$on-behalf") == {}
    assert room.content('["$thread", "priority"]') == override
    assert room.content('["$thread","gone"]') == {}
    assert room.content('["$thread","reopened"]') == draft_reopen_tombstone()
    assert room.content(_RESOLVED)["io.mindroom.original_ts"] == _TS
    state = await get_thread_tags(room.matrix_client, _ROOM, _ROOT)
    assert state is not None
    assert state.tags.keys() == {"priority", "resolved"}
    resolved = state.tags["resolved"]
    assert resolved.set_at == datetime.fromtimestamp(_MS / 1000, UTC)
    assert resolved.set_by == _HUMAN
    delegated = await get_thread_tags(room.matrix_client, _ROOM, "$on-behalf")
    assert delegated is not None
    assert delegated.tags["blocked"].set_at.microsecond == 123456
    assert delegated.tags["blocked"].note == "Waiting"
    assert delegated.tags["blocked"].set_by == _HUMAN

    writes = room.matrix_client.room_put_state.await_count
    reads = room.matrix_client.room_get_state_event.await_count, room.matrix_client._send.await_count
    await room.recover(mode)
    assert room.matrix_client.room_put_state.await_count == writes == 4
    assert (room.matrix_client.room_get_state_event.await_count, room.matrix_client._send.await_count) == reads


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "hazard",
    ["joined-only", "pre-policy", "foreign-invite", "unpersisted", "unjoined", "forged", "malformed", "stale-join"],
)
async def test_recovery_leaves_unverified_rooms_and_sources_intact(native_bot: AgentBot, hazard: str) -> None:
    """Even state visible to this candidate writer need not be safe to republish to today's room."""
    room = _Room(native_bot)
    legacy = {"tags": {"resolved": _metadata()}}
    room.tag(_ROOT, legacy)
    if hazard == "joined-only":
        room.events["m.room.history_visibility", ""]["content"]["history_visibility"] = "joined"
    elif hazard == "pre-policy":
        room.events["m.room.history_visibility", ""]["origin_server_ts"] = _TS
    elif hazard == "foreign-invite":
        room._put("m.room.member", "@guest:elsewhere.test", {"membership": "invite"}, room.writer)
    elif hazard == "unpersisted":
        room.matrix_client.user_id = "@mindroom_unpersisted:localhost"
    elif hazard == "unjoined":
        room.events["m.room.member", room.writer]["content"]["membership"] = "leave"
    elif hazard == "forged":
        room.tag(_ROOT, legacy, sender="@mindroom_imposter:localhost")
    elif hazard == "malformed":
        legacy["tags"][" RESOLVED "] = _metadata(note="Conflicting duplicate")
    else:
        await admit_room_membership(native_bot.journal_principal(), _ROOM, "leave")

    await room.recover("inline")

    assert room.content(_ROOT) == legacy
    room.matrix_client.room_put_state.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("hazard", ["refused", "proxy-404", "malformed", "legacy-snooze"])
async def test_conversion_does_not_treat_inconclusive_state_as_coverage(native_bot: AgentBot, hazard: str) -> None:
    """No failed read, malformed occupant or old snooze counts as proof that a tag can be written or discarded."""
    room = _Room(native_bot)
    legacy = {"tags": {"resolved": _metadata()}}
    room.tag(_ROOT, legacy)
    if hazard == "malformed":
        room.tag(_RESOLVED, {"note": "Unrecognized content"})
    elif hazard == "legacy-snooze":
        legacy["tags"]["snoozed"] = _metadata(data={"until": "2025-12-06T10:11:12Z"})
    else:
        room.matrix_client.room_get_state_event.side_effect = None
        room.matrix_client.room_get_state_event.return_value = (
            nio.RoomGetStateEventError("forbidden", "M_FORBIDDEN", http_status=403)
            if hazard == "refused"
            else nio.RoomGetStateEventError("proxy", "M_UNKNOWN", http_status=404)
        )

    await room.recover("inline")

    assert room.content(_ROOT) == legacy
    destinations = [call.kwargs["state_key"] for call in room.matrix_client.room_put_state.await_args_list]
    assert destinations == ([_RESOLVED] if hazard == "legacy-snooze" else [])


@pytest.mark.asyncio
async def test_stale_not_found_cannot_republish_an_observed_tombstone(native_bot: AgentBot) -> None:
    """A contradiction between full state and an individual key cannot revive the old tag."""
    room = _Room(native_bot)
    legacy = {"tags": {"resolved": _metadata()}}
    tombstone = draft_reopen_tombstone()
    room.tag(_ROOT, legacy)
    room.tag(_RESOLVED, tombstone)
    read = room.matrix_client.room_get_state_event.side_effect
    send = room.matrix_client._send.side_effect
    missing = nio.RoomGetStateEventError("missing", "M_NOT_FOUND", http_status=404)

    async def read_key(room_id: str, event_type: str, key: str) -> nio.Response:
        if key == _RESOLVED and room.content(key) == tombstone:
            return missing
        return await read(room_id, event_type, key)

    async def send_full(*args: object, response_data: tuple[str, str, str]) -> nio.Response:
        if response_data[1] == _RESOLVED and room.content(_RESOLVED) == tombstone:
            return missing
        return await send(*args, response_data=response_data)

    room.matrix_client.room_get_state_event.side_effect = read_key
    room.matrix_client._send.side_effect = send_full
    await room.recover("inline")

    assert room.content(_RESOLVED) == tombstone
    assert room.content(_ROOT) == legacy
    room.matrix_client.room_put_state.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["complete", "partial", "restart"])
async def test_retained_import_arms_removal_watch_without_a_sync_echo(native_bot: AgentBot, mode: str) -> None:
    """Confirmed imports arm removal watchers even if a later tag fails and the room never syncs the write."""
    room = _Room(native_bot)
    room.matrix_client.rooms.clear()  # Retained by recovery but outside the client's Sliding window.
    tags = {"waiting": _metadata()} if mode == "restart" else {}
    tags["resolved"] = _metadata()
    if mode == "partial":
        tags["waiting"] = _metadata()
    legacy = {"tags": tags}
    room.tag(_ROOT, legacy)
    if mode == "restart":
        room.tag(
            _RESOLVED,
            _metadata(set_at="2025-12-06T10:11:12Z", **{"io.mindroom.original_ts": _TS}),
            sender=room.writer,
        )
        room.events[THREAD_TAGS_EVENT_TYPE, _RESOLVED]["origin_server_ts"] = _TS + 1
    service = native_bot.orchestrator.reactive_triggers
    store = service.store
    assert store is not None
    now = time.time()
    for transition in ("added", "removed"):
        store.create_trigger(
            ReactiveTriggerRecord(
                trigger_id=transition,
                owner_user_id=_HUMAN,
                source=ThreadTagSourceSpec(room_id=_ROOM, thread_id=_ROOT, tag="resolved", transition=transition),
                target=TriggerTargetSpec(
                    agent=native_bot.agent_name,
                    room_id=_ROOM,
                    thread_id=_ROOT,
                    prompt="Check tag",
                ),
                once=False,
                created_at=now,
                updated_at=now,
            ),
            initial_checkpoint=ThreadCheckpoint(tag_present=False, state_event_id=None, updated_at=now),
        )
    put = room.matrix_client.room_put_state.side_effect

    async def put_with_server_clock(**kwargs: object) -> nio.Response:
        key = kwargs["state_key"]
        assert isinstance(key, str)
        if key == '["$thread","waiting"]':
            return nio.RoomPutStateError("temporarily unavailable", "M_UNKNOWN", http_status=503)
        response = await put(**kwargs)
        room.events[THREAD_TAGS_EVENT_TYPE, key]["origin_server_ts"] = _TS + 1
        return response

    room.matrix_client.room_put_state.side_effect = put_with_server_clock
    await room.recover("retained")

    assert room.content(_ROOT) == ({} if mode == "complete" else legacy)
    if mode == "restart":
        assert [call.kwargs["state_key"] for call in room.matrix_client.room_put_state.await_args_list] == [
            '["$thread","waiting"]',
        ]
    published = room.events[THREAD_TAGS_EVENT_TYPE, _RESOLVED]
    checkpoint = store.get_thread_checkpoint("removed")
    assert checkpoint is not None
    assert checkpoint.tag_present
    assert checkpoint.state_event_id == published["event_id"]
    assert not store.list_due_firings()
    room.tag(_RESOLVED, {})
    removed = room.events[THREAD_TAGS_EVENT_TYPE, _RESOLVED]
    await service.observe_state_event(_ROOM, removed)
    await service.observe_state_event(_ROOM, removed)
    assert [firing.dedupe_key for firing in store.list_due_firings()] == [removed["event_id"]]


@pytest.mark.asyncio
@pytest.mark.parametrize("changed", [False, True])
async def test_partial_upgrade_keeps_source_and_does_not_reverse_a_removal(
    native_bot: AgentBot,
    *,
    changed: bool,
) -> None:
    """A failed second write leaves a retryable source; a newer source revision cannot be cleared by stale work."""
    room = _Room(native_bot)
    room.events.pop(("m.room.history_visibility", ""))  # Proven default shared since creation.
    legacy = {"tags": {"resolved": _metadata(), "waiting": _metadata()}}
    room.tag(_ROOT, legacy)
    put = room.matrix_client.room_put_state.side_effect
    waiting = '["$thread","waiting"]'

    async def interrupt(**kwargs: Any) -> nio.Response:  # noqa: ANN401 - mirrors the Matrix transport
        if kwargs["state_key"] == waiting:
            if changed:
                # A real edit: same legacy bytes and sender, different event (hence a new resolution clock).
                room.events[THREAD_TAGS_EVENT_TYPE, _ROOT].update(event_id="$revised", origin_server_ts=_TS + 1)
                return await put(**kwargs)
            return nio.RoomPutStateError("temporarily unavailable", "M_UNKNOWN", http_status=503)
        return await put(**kwargs)

    room.matrix_client.room_put_state.side_effect = interrupt
    await room.recover("inline")
    assert room.content(_ROOT) == legacy
    assert room.content(_RESOLVED)["io.mindroom.original_ts"] == _TS
    room.matrix_client.room_put_state.side_effect = put
    if not changed:
        room.tag(_RESOLVED, draft_reopen_tombstone())

    await room.recover("inline")

    if changed:
        assert room.content(_ROOT) == legacy
    else:
        assert room.content(_ROOT) == {}
        assert room.content(_RESOLVED) == draft_reopen_tombstone()
        assert room.content(waiting)["io.mindroom.original_ts"] == _TS
    assert [c.kwargs["state_key"] for c in room.matrix_client.room_put_state.await_args_list].count(_RESOLVED) == 1


@pytest.mark.asyncio
async def test_tag_publication_does_not_hold_room_restore_or_survive_owner_release(native_bot: AgentBot) -> None:
    """A slow legacy write neither gates room startup nor keeps using the client after a reload fences it."""
    room = _Room(native_bot)
    legacy = {"tags": {"resolved": _metadata()}}
    room.tag(_ROOT, legacy)
    started, finished = asyncio.Event(), asyncio.Event()

    async def blocked_write(**_kwargs: object) -> None:
        started.set()
        try:
            await asyncio.Future()
        finally:
            finished.set()

    room.matrix_client.room_put_state.side_effect = blocked_write
    async with asyncio.timeout(3):
        await native_bot._restore_joined_room(_ROOM)
        await started.wait()
        await native_bot.orchestrator.scheduled_tasks.release({native_bot.agent_name})
        await finished.wait()
    assert room.content(_ROOT) == legacy
    assert (THREAD_TAGS_EVENT_TYPE, _RESOLVED) not in room.events
