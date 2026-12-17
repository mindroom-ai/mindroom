"""Room recovery upgrades legacy thread tag state without turning it into new actions."""

from __future__ import annotations

import asyncio
import json
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any
from unittest.mock import AsyncMock, Mock
from urllib.parse import unquote, urlsplit

import aiohttp
import nio
import pytest

from mindroom.matrix.client_session import MindRoomAsyncClient
from mindroom.matrix.event_types import ROOM_SETTINGS_EVENT_TYPE
from mindroom.matrix_content_keys import SCHEDULED_TASK_EVENT_TYPES
from mindroom.thread_tags import THREAD_TAGS_EVENT_TYPE, get_thread_tags
from mindroom.turn_restrictions import draft_reopen_tombstone
from tests.journal_membership_helpers import admit_room_membership
from tests.scheduled_task_room_fixtures import make_schedule_bot
from tests.scheduled_task_room_fixtures import native_bot as native_bot  # noqa: PLC0414 - pytest fixture
from tests.thread_tag_recovery_helpers import HUMAN, MS, RESOLVED, ROOM, ROOT, SNOOZED, TS, ThreadTagRoom, metadata

if TYPE_CHECKING:
    from collections.abc import Collection

    from mindroom.bot import AgentBot
    from mindroom.reactive_triggers.store import ReactiveTriggerStore


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["inline", "retained", "reported"])
async def test_schedule_recovery_keeps_tag_discovery_out_of_its_state_query(
    native_bot: AgentBot,
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
) -> None:
    """An ordinary room's tags use the snooze snapshot or a separate tag-only read, never the schedule read."""
    room = ThreadTagRoom(native_bot)
    room.tag(RESOLVED, metadata(set_at="2025-12-06T10:11:12Z"))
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
    room = ThreadTagRoom(native_bot)
    other_room = "!second:localhost"
    started, finished, second_room_read = asyncio.Event(), asyncio.Event(), asyncio.Event()

    async def filtered(_client: nio.AsyncClient, room_id: str, types: Collection[str]) -> nio.RoomGetStateResponse:
        if room_id == ROOM and tuple(types) == (THREAD_TAGS_EVENT_TYPE,):
            started.set()
            try:
                await asyncio.Future()
            finally:
                finished.set()
        if room_id == other_room and set(SCHEDULED_TASK_EVENT_TYPES).issubset(types):
            second_room_read.set()
        return room.filtered(room_id, types)

    monkeypatch.setattr(type(room.matrix_client), "room_get_filtered_state", filtered, raising=False)
    for room_id in (ROOM, other_room):
        await admit_room_membership(native_bot.journal_principal(), room_id, "join")
        await native_bot._room_lifecycle._remember_invited_room(room_id)
    schedules = native_bot.orchestrator.scheduled_tasks
    schedules.queue_room_recovery(native_bot, {ROOM, other_room})

    async with asyncio.timeout(3):
        await started.wait()
        await second_room_read.wait()
        await schedules.release({native_bot.agent_name})
        await finished.wait()


@pytest.mark.asyncio
async def test_retained_recovery_reuses_unfiltered_room_state(native_bot: AgentBot) -> None:
    """A homeserver without strict filtering need not send the same state twice for discovery."""
    room = ThreadTagRoom(native_bot)
    room.tag(RESOLVED, metadata(set_at="2025-12-06T10:11:12Z"))

    await room.recover("retained")

    room.matrix_client.room_get_state.assert_awaited_once_with(ROOM)


@pytest.mark.asyncio
async def test_inline_reuses_full_state_when_another_bot_watches_the_room(
    native_bot: AgentBot,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A second bot joining an ordinary room needs only its existing schedule-state read."""
    room = ThreadTagRoom(native_bot)
    watcher = make_schedule_bot("watcher", native_bot.config, (ROOM,))
    watcher.client = room.client("@mindroom_watcher:localhost")
    watcher.running = True
    snoozes = native_bot.orchestrator.thread_snooze
    monkeypatch.setattr(snoozes, "bots", lambda: {"watcher": watcher, native_bot.agent_name: native_bot})
    await snoozes.restore_room(watcher, ROOM)

    await room.recover("inline")

    room.matrix_client.room_get_state.assert_awaited_once_with(ROOM)
    room.matrix_client.room_get_state_event.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["inline", "retained", "reported"])
async def test_recovery_upgrades_mixed_tags_and_keeps_canonical_edits(
    native_bot: AgentBot,
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
) -> None:
    """Ordinary readers see the original attribution and dates, without reviving any occupied keys."""
    room = ThreadTagRoom(native_bot)

    async def filtered(_client: nio.AsyncClient, room_id: str, types: Collection[str]) -> nio.RoomGetStateResponse:
        return room.filtered(room_id, types)

    monkeypatch.setattr(type(room.matrix_client), "room_get_filtered_state", filtered, raising=False)
    room.tag(
        ROOT,
        {"tags": {"Resolved": metadata(), "priority": metadata(), "gone": metadata(), "reopened": metadata()}},
    )
    priority_key = '["$thread", "priority"]'
    override = metadata(set_at=MS, data={"level": "high"})
    room.tag(priority_key, override)
    occupied = dict(room.events[THREAD_TAGS_EVENT_TYPE, priority_key])
    room.tag('["$thread","gone"]', {})
    room.tag('["$thread","reopened"]', draft_reopen_tombstone())
    room.tag(
        "$on-behalf",
        {"tags": {"blocked": metadata(set_at="2025-12-06T10:11:12.123456Z", note="Waiting")}},
        sender=room.writer,
    )

    await room.recover(mode)

    assert room.events[THREAD_TAGS_EVENT_TYPE, priority_key] == occupied
    assert room.content(ROOT) == room.content("$on-behalf") == {}
    assert room.content('["$thread","gone"]') == {}
    assert room.content('["$thread","reopened"]') == draft_reopen_tombstone()
    imported = room.events[THREAD_TAGS_EVENT_TYPE, RESOLVED]
    assert imported["content"]["io.mindroom.original_ts"] == TS < imported["origin_server_ts"]
    state = await get_thread_tags(room.matrix_client, ROOM, ROOT)
    assert state is not None
    assert state.tags.keys() == {"priority", "resolved"}
    resolved = state.tags["resolved"]
    assert resolved.set_at == datetime.fromtimestamp(MS / 1000, UTC)
    assert resolved.set_by == HUMAN
    delegated = await get_thread_tags(room.matrix_client, ROOM, "$on-behalf")
    assert delegated is not None
    assert delegated.tags["blocked"].set_at.microsecond == 123456
    assert delegated.tags["blocked"].note == "Waiting"
    assert delegated.tags["blocked"].set_by == HUMAN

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
    room = ThreadTagRoom(native_bot)
    legacy = {"tags": {"resolved": metadata()}}
    room.tag(ROOT, legacy)
    if hazard == "joined-only":
        room.events["m.room.history_visibility", ""]["content"]["history_visibility"] = "joined"
    elif hazard == "pre-policy":
        room.events["m.room.history_visibility", ""]["origin_server_ts"] = TS
    elif hazard == "foreign-invite":
        room._put("m.room.member", "@guest:elsewhere.test", {"membership": "invite"}, room.writer)
    elif hazard == "unpersisted":
        room.matrix_client.user_id = "@mindroom_unpersisted:localhost"
    elif hazard == "unjoined":
        room.events["m.room.member", room.writer]["content"]["membership"] = "leave"
    elif hazard == "forged":
        room.tag(ROOT, legacy, sender="@mindroom_imposter:localhost")
    elif hazard == "malformed":
        legacy["tags"][" RESOLVED "] = metadata(note="Conflicting duplicate")
    else:
        await admit_room_membership(native_bot.journal_principal(), ROOM, "leave")

    await room.recover("inline")

    assert room.content(ROOT) == legacy
    room.matrix_client.room_put_state.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "hazard",
    [
        "refused",
        "proxy-404",
        "malformed",
        "bool-date",
        "string-date",
        "legacy-snooze",
        "unreadable-snooze",
        "ambiguous-snooze",
    ],
)
async def test_conversion_does_not_treat_inconclusive_state_as_coverage(native_bot: AgentBot, hazard: str) -> None:
    """No failed read, malformed occupant or old snooze counts as proof that a tag can be written or discarded."""
    room = ThreadTagRoom(native_bot)
    legacy = {"tags": {"resolved": metadata()}}
    room.tag(ROOT, legacy)
    if hazard == "malformed":
        room.tag(RESOLVED, {"note": "Unrecognized content"})
    elif hazard in {"bool-date", "string-date"}:
        room.tag(RESOLVED, metadata(set_at=True if hazard == "bool-date" else str(MS)))
    elif hazard == "legacy-snooze":
        legacy["tags"]["snoozed"] = metadata(data={"until": "2025-12-06T10:11:12Z"})
    elif hazard == "ambiguous-snooze":
        room.tag(SNOOZED, {})
        room.tag('["$thread", "snoozed"]', {})
    else:
        key = SNOOZED if hazard == "unreadable-snooze" else RESOLVED
        room.tag_read_errors[key] = (
            nio.RoomGetStateEventError("proxy", "M_UNKNOWN", http_status=404)
            if hazard == "proxy-404"
            else nio.RoomGetStateEventError("forbidden", "M_FORBIDDEN", http_status=403)
        )

    await room.recover("inline")

    for key in room.tag_read_errors:
        assert any(
            c.kwargs["response_data"] == (THREAD_TAGS_EVENT_TYPE, key, ROOM)
            for c in room.matrix_client._send.await_args_list
        )
    assert room.content(ROOT) == legacy
    destinations = [call.kwargs["state_key"] for call in room.matrix_client.room_put_state.await_args_list]
    assert destinations == ([RESOLVED] if hazard == "legacy-snooze" else [])


@pytest.mark.asyncio
async def test_stale_not_found_cannot_republish_an_observed_tombstone(native_bot: AgentBot) -> None:
    """A contradiction between full state and an individual key cannot revive the old tag."""
    room = ThreadTagRoom(native_bot)
    legacy = {"tags": {"resolved": metadata()}}
    tombstone = draft_reopen_tombstone()
    room.tag(ROOT, legacy)
    room.tag(RESOLVED, tombstone)
    room.tag_read_errors[RESOLVED] = nio.RoomGetStateEventError("missing", "M_NOT_FOUND", http_status=404)
    await room.recover("inline")

    assert room.content(RESOLVED) == tombstone
    assert room.content(ROOT) == legacy
    room.matrix_client.room_put_state.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["complete", "partial", "restart"])
async def test_retained_import_arms_removal_watch_without_a_sync_echo(native_bot: AgentBot, mode: str) -> None:
    """Confirmed imports arm removal watchers even if a later tag fails and the room never syncs the write."""
    room = ThreadTagRoom(native_bot)
    room.matrix_client.rooms.clear()  # Retained by recovery but outside the client's Sliding window.
    tags = {"waiting": metadata()} if mode == "restart" else {}
    tags["resolved"] = metadata()
    if mode == "partial":
        tags["waiting"] = metadata()
    legacy = {"tags": tags}
    room.tag(ROOT, legacy)
    if mode == "restart":
        room._put(
            THREAD_TAGS_EVENT_TYPE,
            RESOLVED,
            metadata(set_at="2025-12-06T10:11:12Z", **{"io.mindroom.original_ts": TS}),
            room.writer,
        )
    service = native_bot.orchestrator.reactive_triggers
    store = room.watch_resolution()
    put = room.matrix_client.room_put_state.side_effect

    async def reject_waiting(**kwargs: object) -> nio.Response:
        if kwargs["state_key"] == '["$thread","waiting"]':
            return nio.RoomPutStateError("temporarily unavailable", "M_UNKNOWN", http_status=503)
        return await put(**kwargs)

    room.matrix_client.room_put_state.side_effect = reject_waiting
    await room.recover("retained")

    assert room.content(ROOT) == ({} if mode == "complete" else legacy)
    if mode == "restart":
        assert [call.kwargs["state_key"] for call in room.matrix_client.room_put_state.await_args_list] == [
            '["$thread","waiting"]',
        ]
    published = room.events[THREAD_TAGS_EVENT_TYPE, RESOLVED]
    checkpoint = store.get_thread_checkpoint("removed")
    assert checkpoint is not None
    assert checkpoint.tag_present
    assert checkpoint.state_event_id == published["event_id"]
    assert not store.list_due_firings()
    room._put(THREAD_TAGS_EVENT_TYPE, RESOLVED, {}, HUMAN)
    removed = room.events[THREAD_TAGS_EVENT_TYPE, RESOLVED]
    await service.observe_state_event(ROOM, removed)
    await service.observe_state_event(ROOM, removed)
    assert [firing.dedupe_key for firing in store.list_due_firings()] == [removed["event_id"]]


@pytest.mark.asyncio
@pytest.mark.parametrize("revision", ["removed", "new-clock", "same-clock"])
async def test_partial_upgrade_keeps_source_and_does_not_reverse_a_removal(native_bot: AgentBot, revision: str) -> None:
    """A half-finished import is not coverage for a different source, even within the same millisecond."""
    room = ThreadTagRoom(native_bot)
    room.events.pop(("m.room.history_visibility", ""))  # Proven default shared since creation.
    legacy = {"tags": {"resolved": metadata(data={"ack": 1}), "waiting": metadata()}}
    room.tag(ROOT, legacy)
    put = room.matrix_client.room_put_state.side_effect
    waiting = '["$thread","waiting"]'

    async def interrupt(**kwargs: Any) -> nio.Response:  # noqa: ANN401 - mirrors the Matrix transport
        if kwargs["state_key"] == waiting:
            if revision == "new-clock":
                room.tag(ROOT, legacy)
                room.events[THREAD_TAGS_EVENT_TYPE, ROOT].update(event_id="$revised", origin_server_ts=TS + 1)
                return await put(**kwargs)
            return nio.RoomPutStateError("temporarily unavailable", "M_UNKNOWN", http_status=503)
        return await put(**kwargs)

    room.matrix_client.room_put_state.side_effect = interrupt
    await room.recover("inline")
    assert room.content(ROOT) == legacy
    imported = room.content(RESOLVED)
    assert imported["io.mindroom.original_ts"] == TS
    room.matrix_client.room_put_state.side_effect = put
    if revision == "removed":
        room.tag(RESOLVED, draft_reopen_tombstone())
    elif revision == "same-clock":
        legacy = {"tags": {**legacy["tags"], "resolved": metadata(data={"ack": True})}}
        room.tag(ROOT, legacy)
        room.events[THREAD_TAGS_EVENT_TYPE, ROOT]["event_id"] = "$revised-within-millisecond"

    await room.recover("inline")

    if revision == "removed":
        assert room.content(ROOT) == {}
        assert room.content(RESOLVED) == draft_reopen_tombstone()
    else:
        assert room.content(ROOT) == legacy
        assert room.content(RESOLVED) == imported
    assert room.content(waiting)["io.mindroom.original_ts"] == TS
    assert [c.kwargs["state_key"] for c in room.matrix_client.room_put_state.await_args_list].count(RESOLVED) == 1


@pytest.mark.asyncio
async def test_tag_publication_does_not_hold_room_restore_or_survive_owner_release(native_bot: AgentBot) -> None:
    """A slow legacy write neither gates room startup nor keeps using the client after a reload fences it."""
    room = ThreadTagRoom(native_bot)
    legacy = {"tags": {"resolved": metadata()}}
    room.tag(ROOT, legacy)
    started, finished = asyncio.Event(), asyncio.Event()

    async def blocked_write(**_kwargs: object) -> None:
        started.set()
        try:
            await asyncio.Future()
        finally:
            finished.set()

    room.matrix_client.room_put_state.side_effect = blocked_write
    async with asyncio.timeout(3):
        await native_bot._restore_joined_room(ROOM)
        await started.wait()
        await native_bot.orchestrator.scheduled_tasks.release({native_bot.agent_name})
        await finished.wait()
    assert room.content(ROOT) == legacy
    assert (THREAD_TAGS_EVENT_TYPE, RESOLVED) not in room.events


@pytest.mark.asyncio
@pytest.mark.parametrize("change", ["history", "invite", "join"])
async def test_room_authority_change_during_import_blocks_sibling_publication(
    native_bot: AgentBot,
    change: str,
) -> None:
    """The next key must still be safe to publish under the current history policy and audience."""
    room = ThreadTagRoom(native_bot)
    legacy = {"tags": {"resolved": metadata(), "waiting": metadata()}}
    room.tag(ROOT, legacy)
    put = room.matrix_client.room_put_state.side_effect

    async def publish(**kwargs: Any) -> nio.Response:  # noqa: ANN401 - mirrors the Matrix transport
        response = await put(**kwargs)
        if kwargs["state_key"] == RESOLVED:
            if change == "history":
                room._put("m.room.history_visibility", "", {"history_visibility": "world_readable"}, HUMAN)
            else:
                room._put("m.room.member", "@guest:elsewhere.test", {"membership": change}, HUMAN)
        return response

    room.matrix_client.room_put_state.side_effect = publish
    await room.recover("inline")

    assert [call.kwargs["state_key"] for call in room.matrix_client.room_put_state.await_args_list] == [RESOLVED]
    assert room.content(ROOT) == legacy


@pytest.mark.asyncio
@pytest.mark.parametrize("failure_key", [RESOLVED, ROOT], ids=["import-timeout", "retirement-429"])
async def test_historical_puts_return_uncertain_results_to_room_recovery(
    native_bot: AgentBot,
    failure_key: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Uncertain writes must neither replay nor hide a removal, including one while offline."""
    room = ThreadTagRoom(native_bot)
    legacy = {"tags": {"resolved": metadata()}}
    room.tag(ROOT, legacy)
    room.matrix_client.rooms.clear()
    store = room.watch_resolution()
    attempts = []
    client = MindRoomAsyncClient(
        "https://matrix.example.org",
        room.writer,
        config=nio.AsyncClientConfig(max_timeouts=1, max_limit_exceeded=1),
    )
    client.restore_login(room.writer, "TEST", "test-token")

    async def transport(method: str, path: str, data: str, *_args: object, **_kwargs: object) -> aiohttp.ClientResponse:
        assert method == "PUT"
        key = unquote(urlsplit(path).path.rsplit("/", 1)[-1])
        attempts.append(key)
        first_failure = key == failure_key and attempts.count(key) == 1
        status, body = 200, {"event_id": "$accepted"}
        if first_failure and key == ROOT:
            status, body = 429, {"errcode": "M_LIMIT_EXCEEDED", "error": "slow down", "retry_after_ms": 1}
        else:
            room._put(THREAD_TAGS_EVENT_TYPE, key, json.loads(data), room.writer)
            if first_failure:
                raise TimeoutError  # The homeserver accepted the import but the response was lost.
        response = Mock(spec=aiohttp.ClientResponse, status=status, content_type="application/json")
        response.json = AsyncMock(return_value=body)
        return response

    client.send = AsyncMock(side_effect=transport)
    room.matrix_client.room_put_state.side_effect = client.room_put_state
    await room.recover("retained")

    assert attempts == [RESOLVED] + ([ROOT] if failure_key == ROOT else [])
    assert room.content(ROOT) == legacy
    assert not store.list_due_firings()
    if failure_key == RESOLVED:
        room._put(THREAD_TAGS_EVENT_TYPE, RESOLVED, {}, HUMAN)
        removed = room.events[THREAD_TAGS_EVENT_TYPE, RESOLVED]
        await native_bot.orchestrator.reactive_triggers.observe_state_event(ROOM, removed)
        assert [firing.dedupe_key for firing in store.list_due_firings()] == [removed["event_id"]]
    else:
        checkpoint = store.get_thread_checkpoint("removed")
        assert checkpoint is not None
        assert checkpoint.tag_present
        store = await room.restart_watchers(monkeypatch)
        room._put(THREAD_TAGS_EVENT_TYPE, RESOLVED, {}, HUMAN)
        room.events[THREAD_TAGS_EVENT_TYPE, RESOLVED]["event_id"] = "$offline-removal"
    await room.recover("retained")
    assert room.content(ROOT) == {}
    assert attempts.count(RESOLVED) == 1
    if failure_key == ROOT:
        await _assert_removal_and_readd_fire(room, store)


async def _assert_removal_and_readd_fire(room: ThreadTagRoom, store: ReactiveTriggerStore) -> None:
    assert [firing.dedupe_key for firing in store.list_due_firings()] == ["$offline-removal"]
    room._put(THREAD_TAGS_EVENT_TYPE, RESOLVED, metadata(set_at="2025-12-06T10:11:12Z"), HUMAN)
    added = room.events[THREAD_TAGS_EVENT_TYPE, RESOLVED]
    added["event_id"] = "$genuine-add"
    service = room.bot.orchestrator.reactive_triggers
    await service.observe_state_event(ROOM, added)
    await service.observe_state_event(ROOM, added)
    assert sorted(firing.dedupe_key for firing in store.list_due_firings()) == ["$genuine-add", "$offline-removal"]
