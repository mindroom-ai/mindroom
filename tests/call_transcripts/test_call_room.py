"""The router's side of the rooms calls are in, over a fake of the router's Matrix client at the HTTP boundary."""

from __future__ import annotations

import asyncio
import gc
import json
from dataclasses import dataclass, field, replace
from functools import partial
from typing import TYPE_CHECKING, Any, cast
from unittest.mock import AsyncMock, Mock

import aiohttp
import httpx
import nio
import pytest
from aiohttp import web
from structlog.testing import capture_logs

from mindroom.call_transcripts import call_room
from mindroom.call_transcripts.access import CallRefusedError
from mindroom.call_transcripts.call_room import CallRoom
from mindroom.call_transcripts.service import CallTranscript, CallTranscriptService, EndedRow, TranscriptMessage, _Turn
from mindroom.call_transcripts.store import CallTranscriptStore
from mindroom.call_transcripts.transcriber import SpeechTranscriber
from mindroom.config.ai_policy import AIPolicyConfig
from mindroom.config.calls import CallsConfig, CallTranscriptsConfig
from mindroom.config.main import Config
from mindroom.config.voice import VoiceConfig, VoiceSTTConfig
from mindroom.constants import SKIP_MENTIONS_KEY
from mindroom.matrix import message_content
from mindroom.matrix.personal_room_store import PERSONAL_ROOM_OWNERSHIP_EVENT
from mindroom.matrix.server_features import STRICT_FILTERED_STATE_FEATURE
from mindroom.matrix_content_keys import CALL_TRANSCRIPT_CONTENT_KEY
from mindroom.voice import handler as voice_handler
from tests.call_transcripts.test_ogg_opus import SPEECH_OGG
from tests.call_transcripts.test_service import FakeClock, FakeNotes, FakeTranscriber, _wav
from tests.runtime_fixture_helpers import test_runtime_paths
from tests.test_journal_ingress import TestAdmittedWorkReachesItsCallback as _AdmittedWork
from tests.test_matrix_room_state_read import authorization_state_client

if TYPE_CHECKING:
    import io
    from collections.abc import Callable
    from pathlib import Path

    from mindroom.event_journal.store import EventJournalStore

ROOM = "!room:example.org"
OTHER_ROOM = "!other:example.org"
ROUTER = "@mindroom_router:example.org"
ANN = "@ann:example.org"
BOB = "@bob:example.org"
CAROL = "@carol:example.org"
NOW_MS = 1_800_000_000_000


def _member(user_id: str, membership: str = "join", displayname: str | None = None) -> dict[str, Any]:
    content: dict[str, Any] = {"membership": membership}
    if displayname is not None:
        content["displayname"] = displayname
    return {
        "type": "m.room.member",
        "state_key": user_id,
        "sender": user_id,
        "content": content,
        "event_id": f"$member-{user_id}",
        "origin_server_ts": 0,
    }


def _power_levels(**content: Any) -> dict[str, Any]:  # noqa: ANN401
    return {
        "type": "m.room.power_levels",
        "state_key": "",
        "sender": ROUTER,
        "content": content,
        "event_id": "$power",
        "origin_server_ts": 0,
    }


def _encryption() -> dict[str, Any]:
    return {
        "type": "m.room.encryption",
        "state_key": "",
        "sender": ROUTER,
        "content": {"algorithm": "m.megolm.v1.aes-sha2"},
        "event_id": "$encryption",
        "origin_server_ts": 0,
    }


def _create(room_version: str, creator: str = ROUTER) -> dict[str, Any]:
    return {
        "type": "m.room.create",
        "state_key": "",
        "sender": creator,
        "content": {"room_version": room_version},
        "event_id": "$create",
        "origin_server_ts": 0,
    }


@dataclass
class FakeRouterClient:
    """The router's Matrix client as the room side uses it: room state reads, sends and uploads, recorded."""

    state: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    unreadable: BaseException | nio.ErrorResponse | None = None
    send_error: BaseException | nio.RoomSendError | None = None
    upload_error: nio.UploadError | None = None
    user_id: str = ROUTER
    device_id: str = "ROUTER"
    access_token: str = "router-token"  # noqa: S105 - a fake client's token
    olm: None = None
    rooms: dict[str, nio.MatrixRoom] = field(default_factory=dict)
    sent: list[dict[str, Any]] = field(default_factory=list)
    uploads: list[bytes] = field(default_factory=list)
    reads: int = 0
    state_reads: int = 0
    reading: asyncio.Event = field(default_factory=asyncio.Event)  # Set once a room state read has started.
    gate: asyncio.Event | None = None  # When given, each room state read waits for it before it answers.
    uploading: asyncio.Event = field(default_factory=asyncio.Event)  # Set once an upload has started.
    upload_gate: asyncio.Event | None = None  # When given, each upload waits for it before it answers.

    def __post_init__(self) -> None:
        """The router has synced every room it has state for."""
        for room_id in self.state:
            self.rooms.setdefault(room_id, nio.MatrixRoom(room_id, self.user_id))

    async def room_get_state(self, room_id: str) -> nio.RoomGetStateResponse | nio.RoomGetStateError:
        """Return the room's whole state, after the event loop has had a turn, as a request to a homeserver does."""
        self.reads += 1
        self.state_reads += 1
        self.reading.set()
        await asyncio.sleep(0)
        if self.gate is not None:
            await self.gate.wait()
        if isinstance(self.unreadable, BaseException):
            raise self.unreadable
        if self.unreadable is not None:
            return nio.RoomGetStateError(self.unreadable.message, self.unreadable.status_code, room_id=room_id)
        return nio.RoomGetStateResponse(events=list(self.state.get(room_id, [])), room_id=room_id)

    async def room_get_state_event(
        self,
        room_id: str,
        event_type: str,
        state_key: str = "",
    ) -> nio.RoomGetStateEventResponse | nio.RoomGetStateEventError:
        """Return one state event's content, M_NOT_FOUND when the room has none."""
        self.reads += 1
        if isinstance(self.unreadable, BaseException):
            raise self.unreadable
        if self.unreadable is not None:
            return nio.RoomGetStateEventError(self.unreadable.message, self.unreadable.status_code, room_id=room_id)
        for event in self.state.get(room_id, []):
            if event["type"] == event_type and event["state_key"] == state_key:
                return nio.RoomGetStateEventResponse(dict(event["content"]), event_type, state_key, room_id)
        return nio.RoomGetStateEventError("Event not found.", "M_NOT_FOUND", room_id=room_id)

    async def room_send(
        self,
        room_id: str,
        message_type: str,
        content: dict[str, Any],
        tx_id: str | None = None,
        ignore_unverified_devices: bool = False,
    ) -> nio.RoomSendResponse | nio.RoomSendError:
        """Record the event; the homeserver answers a transaction it already took with that same event."""
        assert ignore_unverified_devices
        if isinstance(self.send_error, BaseException):
            raise self.send_error
        if self.send_error is not None:
            return self.send_error
        for index, sent in enumerate(self.sent):
            if sent["tx_id"] == tx_id:
                return nio.RoomSendResponse(f"$event-{index}", room_id)
        self.sent.append({"room_id": room_id, "type": message_type, "content": content, "tx_id": tx_id})
        return nio.RoomSendResponse(f"$event-{len(self.sent) - 1}", room_id)

    async def upload(
        self,
        *,
        data_provider: Callable[[object, object], io.BytesIO],
        content_type: str,
        filename: str,
        filesize: int,
    ) -> tuple[nio.UploadResponse | nio.UploadError, None]:
        """Keep the uploaded bytes, or refuse them with ``upload_error``."""
        del content_type, filename
        data = data_provider(None, None).read()
        assert len(data) == filesize
        self.uploading.set()
        if self.upload_gate is not None:
            await self.upload_gate.wait()
        if self.upload_error is not None:
            return self.upload_error, None
        self.uploads.append(data)
        return nio.UploadResponse(f"mxc://example.org/upload-{len(self.uploads)}"), None


def _room(
    client: FakeRouterClient | None,
    *,
    monotonic: Callable[[], float] = lambda: 0.0,
    titles: list[tuple[str, str, str, str]] | None = None,
    poster: FakeRouterClient | None = None,
) -> CallRoom:
    """The room side over ``client``, which reads and, unless ``poster`` is given, posts in the rooms it is in.

    Each request to title a thread again goes into ``titles``.
    """
    asked = [] if titles is None else titles
    return CallRoom(
        ready=lambda _room_id: client is not None,
        reader=partial(_in_room, client),
        poster=partial(_in_room, poster or client),
        retitle=lambda *request: asked.append(request),
        monotonic=monotonic,
    )


def _in_room(client: FakeRouterClient | None, room_id: str) -> nio.AsyncClient | None:
    """Return the client for a room it is in, as the runtime picks a room's steward and poster among the joined bots."""
    return cast("nio.AsyncClient", client) if client is not None and room_id in client.rooms else None


def _ended_row(*, transcript_event_id: str | None = None) -> EndedRow:
    return EndedRow(
        room_id=ROOM,
        call_id="call1",
        row_event_id="$row",
        body="Call ended · 2 min",
        ended_at=NOW_MS / 1000,
        duration_seconds=125,
        transcript_event_id=transcript_event_id,
    )


def _message(*, body: str = "Call · 2 min", turns: tuple[_Turn, ...] | None = None) -> TranscriptMessage:
    if turns is None:
        turns = (_Turn(sender=ANN, text="We ship on Friday."), _Turn(sender=BOB, text="I will write the notes."))
    return TranscriptMessage(
        room_id=ROOM,
        call_id="call1",
        row_event_id="$row",
        body=body,
        transcript=CallTranscript(
            call_id="call1",
            room_id=ROOM,
            duration_seconds=125,
            turns=turns,
            names={ANN: "Ann", BOB: "Bob"},
        ),
    )


# Reading the room


@pytest.mark.asyncio
async def test_without_a_ready_router_nothing_can_be_told() -> None:
    """Before the router is ready, or after it stopped, every question is answered with None and nothing is posted."""
    room = _room(None)

    assert room.poster_joined(ROOM) is None
    assert await room.is_member(ROOM, ANN) is None
    assert await room.may_post(ROOM, ANN) is None
    assert await room.display_names(ROOM, [ANN]) is None
    assert await room.post_row(ROOM, "call1") is None
    assert await room.post_transcript(_message()) is None
    assert await room.edit_row(_ended_row()) is None


@pytest.mark.asyncio
async def test_a_room_the_router_is_not_in_has_no_members() -> None:
    """The router reads only rooms it is in: in any other, nobody is a member or may post."""
    client = FakeRouterClient(state={ROOM: [_member(ANN)]})
    assert _room(client).poster_joined(ROOM) is True
    client.rooms.clear()

    room = _room(client)

    assert room.poster_joined(ROOM) is False
    assert await room.is_member(ROOM, ANN) is False
    assert await room.may_post(ROOM, ANN) is False
    assert await room.display_names(ROOM, [ANN]) is None
    assert await room.external_room(ROOM, ANN) is None  # No reader is not proof the recorder left.
    assert client.reads == 0


@pytest.mark.asyncio
async def test_heartbeats_together_share_one_read_of_the_rooms_state_for_five_seconds() -> None:
    """Many people asking at once, about members and posting, cause one full state read per five seconds."""
    client = FakeRouterClient(state={ROOM: [_create("11"), _member(ANN), _member(BOB)]})
    now = [0.0]
    room = _room(client, monotonic=lambda: now[0])

    async def heartbeat(user_id: str) -> tuple[object, ...]:
        return (await room.is_member(ROOM, user_id), await room.may_post(ROOM, user_id))

    answers = await asyncio.gather(*(heartbeat(user_id) for user_id in (ANN, BOB) * 5))

    assert client.state_reads == 1
    assert set(answers) == {(True, True)}
    now[0] += 4.9
    await heartbeat(ANN)
    assert client.state_reads == 1
    now[0] += 0.1
    await asyncio.gather(heartbeat(ANN), heartbeat(BOB))
    assert client.state_reads == 2


@pytest.mark.asyncio
@pytest.mark.usefixtures("real_strict_filtered_state_discovery")
@pytest.mark.parametrize("strict", [True, False])
async def test_call_room_reuses_only_in_flight_strict_reads(*, strict: bool) -> None:
    """Strict reads coalesce, but a departure is visible on the first read after completion."""
    queries: list[str | None] = []
    joined = True

    async def versions(_request: web.Request) -> web.Response:
        return web.json_response({"unstable_features": {STRICT_FILTERED_STATE_FEATURE: strict}})

    async def state(request: web.Request) -> web.Response:
        queries.append(request.query.get("io.mindroom.types"))
        return web.json_response([_create("11"), _member(ANN, "join" if joined else "leave")])

    async with authorization_state_client(versions, state) as client:
        room = CallRoom(lambda _: True, lambda _: client, lambda _: client, lambda *_: None, monotonic=lambda: 0.0)
        assert await asyncio.gather(room.is_member(ROOM, ANN), room.is_member(ROOM, ANN)) == [True, True]
        assert len(queries) == 1
        joined = False
        assert await room.is_member(ROOM, ANN) is not strict

    assert queries == (
        ['["m.room.create","m.room.encryption","m.room.member","m.room.power_levels","org.mindroom.personal_room"]'] * 2
        if strict
        else [None]
    )


@pytest.mark.asyncio
@pytest.mark.usefixtures("real_strict_filtered_state_discovery")
async def test_clip_hints_only_include_verified_active_participants(tmp_path: Path) -> None:
    """The strict state read used for authorization also supplies the filtered name lookup, without a second read."""
    clock = FakeClock()
    stale = "@stale:example.org"
    unrelated = "@unrelated:example.org"
    events = [
        _create("11"),
        _member(ANN, displayname="\uff32e\u200bcórder"),
        _member(BOB, displayname="Bob"),
        _member(CAROL, displayname="Carol"),
        _member(stale, displayname="Expired Person"),
        _member(unrelated, displayname="Nonparticipant"),
        _member(ROUTER),
    ]
    reads = 0

    async def versions(_request: web.Request) -> web.Response:
        return web.json_response({"unstable_features": {STRICT_FILTERED_STATE_FEATURE: True}})

    async def state(_request: web.Request) -> web.Response:
        nonlocal reads
        reads += 1
        return web.json_response(events)

    async with authorization_state_client(versions, state, user_id=ROUTER) as client:
        room = CallRoom(lambda _: True, lambda _: client, lambda _: None, lambda *_: None)
        stt = FakeTranscriber()
        config = Config(calls=CallsConfig(transcripts=CallTranscriptsConfig(participant_name_hints=True)))
        service = CallTranscriptService(
            CallTranscriptStore(tmp_path),
            room,
            stt,
            FakeNotes(),
            clock=clock,
            config_provider=lambda: config,
        )
        try:
            await service.join(ROOM, stale)
            clock.advance(30)
            for user in (BOB, CAROL, ANN):
                call = await service.join(ROOM, user)
            clock.advance(32)
            events[3] = _member(CAROL, "leave", "Former Member")
            before = reads
            with capture_logs() as logs:
                line = await service.speech(call.id, ANN, audio=_wav(), started_at=clock() - 3)
            assert line is not None
            assert reads == before + 1
            assert stt.prompts == ["Recórder, Bob"]
            assert "Recórder" not in str(logs)
        finally:
            await service.stop()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("context", "expected"),
    [
        ("off", None),
        ("encrypted", None),
        ("encrypted-sync", None),
        ("departed-steward", None),
        ("ambiguous", None),
        ("missing", None),
        ("unreadable-private", None),
        ("ended", None),
        ("external", None),
        ("external-private", None),
        ("personal-record", "Ann"),
        ("personal-marker", "Ann"),
    ],
)
async def test_hint_privacy_boundaries(tmp_path: Path, context: str, expected: str | None) -> None:
    """Transcription can proceed when hints must be suppressed; private native rooms only offer the recorder."""
    clock = FakeClock()
    events = [
        _create("11"),
        _power_levels(),
        _member(ROUTER),
        _member(ANN, displayname="Ann"),
        _member(BOB, displayname="Bob"),
    ]
    router = FakeRouterClient(state={ROOM: events})

    async def has_record(_room_id: str) -> bool:
        if context == "unreadable-private":
            raise CallRefusedError(code="unavailable", message="Personal-room record unavailable.")
        return context == "personal-record"

    async def private_assistant(_room_id: str, _owner: str, _expected: str | None) -> str:
        return ROUTER

    room = replace(_room(router, monotonic=clock), has_personal_record=has_record, private_assistant=private_assistant)
    stt = FakeTranscriber()
    config = Config(calls=CallsConfig(transcripts=CallTranscriptsConfig(participant_name_hints=context != "off")))
    service = CallTranscriptService(
        CallTranscriptStore(tmp_path),
        room,
        stt,
        FakeNotes(),
        clock=clock,
        config_provider=lambda: config,
    )
    try:
        if context.startswith("external"):
            call = await service.join(ROOM, ANN, source_kind="external", personal_only=context == "external-private")
        else:
            call = await service.join(ROOM, ANN)
            await service.join(ROOM, BOB)
        clock.advance(6)
        if context == "ended":
            await service.leave(call.id, BOB)
            await service.leave(call.id, ANN)
        elif context == "encrypted-sync":
            router.rooms[ROOM].encrypted = True
        elif context == "departed-steward":
            # The steward is still in the room according to local sync, but the server returns a departure snapshot.
            events[2] = _member(ROUTER, "leave")
        elif context == "missing":
            events[-2:] = [_member(ANN), _member(BOB, "invite", "Unverified")]
        extra_event = {
            "encrypted": _encryption(),
            "ambiguous": _member(BOB, displayname="Conflicting"),
            "personal-marker": {"type": PERSONAL_ROOM_OWNERSHIP_EVENT, "state_key": "", "content": {}},
        }.get(context)
        if extra_event is not None:
            events.append(extra_event)

        line = await service.speech(call.id, ANN, audio=_wav(), started_at=clock() - 3)
        assert line is not None
        assert stt.prompts == [expected]
    finally:
        await service.stop()


@pytest.mark.asyncio
@pytest.mark.parametrize("mime_type", ["audio/wav", "audio/ogg"])
async def test_speech_keeps_opt_ins_bound_to_its_stt_endpoint_during_reload(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mime_type: str,
) -> None:
    """Publish a different endpoint with both opt-ins off while speech is waiting for Matrix authorization."""
    original = Config(
        calls=CallsConfig(transcripts=CallTranscriptsConfig(participant_name_hints=True, ogg_opus_uploads=True)),
        voice=VoiceConfig(stt=VoiceSTTConfig(host="https://old-stt.example.org")),
    )
    replacement = Config(voice=VoiceConfig(stt=VoiceSTTConfig(host="https://new-stt.example.org")))
    published = original
    paths = test_runtime_paths(tmp_path)
    voice_stt = AsyncMock(return_value=None)
    monkeypatch.setattr("mindroom.call_transcripts.transcriber.transcribe_speech", voice_stt)
    clock = FakeClock()
    router = FakeRouterClient(state={ROOM: [_create("11"), _member(ROUTER), _member(ANN, displayname="Ann")]})
    service = CallTranscriptService(
        CallTranscriptStore(tmp_path),
        _room(router, monotonic=clock),
        SpeechTranscriber(paths),
        FakeNotes(),
        config_provider=lambda: published,
        clock=clock,
    )
    ogg = SPEECH_OGG.read_bytes()
    audio = ogg if mime_type == "audio/ogg" else _wav()
    try:
        call = await service.join(ROOM, ANN)
        clock.advance(6)
        router.reading.clear()
        router.gate = asyncio.Event()
        async with asyncio.TaskGroup() as tasks:
            tasks.create_task(service.speech(call.id, ANN, audio=audio, started_at=clock() - 3))
            await asyncio.wait_for(router.reading.wait(), timeout=5)
            published = replacement
            router.gate.set()

        voice_stt.assert_awaited_once_with(
            audio,
            original,
            paths,
            mime_type=mime_type,
            language=None,
            prompt="Ann",
            word_timing_seconds=None,
        )
        assert not service.accepts_ogg_opus()
        voice_stt.reset_mock()
        with pytest.raises(CallRefusedError) as refused:
            await service.speech(call.id, ANN, audio=ogg, started_at=clock() - 3)
        assert refused.value.code == "unsupported-audio"
        voice_stt.assert_not_awaited()

        wav = _wav()
        await service.speech(call.id, ANN, audio=wav, started_at=clock() - 3)
        voice_stt.assert_awaited_once_with(
            wav,
            replacement,
            paths,
            mime_type="audio/wav",
            language=None,
            prompt=None,
            word_timing_seconds=None,
        )
    finally:
        if router.gate is not None:
            router.gate.set()
        await service.stop()


@pytest.mark.asyncio
@pytest.mark.parametrize("reload", ["deny-speech", "replace-endpoint"])
async def test_pending_wav_upload_checks_live_speech_policy_before_stt(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    reload: str,
) -> None:
    """A new policy or endpoint must not authorize a send based on the retained endpoint's old permission."""
    original = Config(
        ai_policy=AIPolicyConfig(default=["local"]),
        voice=VoiceConfig(stt=VoiceSTTConfig(host="https://old-stt.example.org", tags=["local"])),
    )
    published = original
    if reload == "deny-speech":
        replacement = original.model_copy(update={"ai_policy": AIPolicyConfig(default=[])})
    else:
        new_voice = VoiceConfig(stt=VoiceSTTConfig(host="https://new-stt.example.org", tags=["local"]))
        replacement = original.model_copy(update={"voice": new_voice})
    lookup = Mock()
    post = AsyncMock(return_value=httpx.Response(200, json={"text": "hello"}))
    monkeypatch.setattr(voice_handler, "resolve_speech_api_key", lookup)
    monkeypatch.setattr(httpx.AsyncClient, "post", post)
    clock = FakeClock()
    router = FakeRouterClient(state={ROOM: [_create("11"), _member(ROUTER), _member(ANN)]})
    gate = asyncio.Event()
    service = CallTranscriptService(
        CallTranscriptStore(tmp_path),
        _room(router, monotonic=clock),
        SpeechTranscriber(test_runtime_paths(tmp_path)),
        FakeNotes(),
        config_provider=lambda: published,
        clock=clock,
    )
    try:
        call = await service.join(ROOM, ANN)
        clock.advance(6)
        router.reading.clear()
        router.gate = gate
        async with asyncio.TaskGroup() as tasks:
            upload = tasks.create_task(service.speech(call.id, ANN, audio=_wav(), started_at=clock() - 3))
            await asyncio.wait_for(router.reading.wait(), timeout=5)
            published = replacement
            gate.set()

        post.assert_not_awaited()
        lookup.assert_not_called()
        line = upload.result()
        assert line is not None
        assert (line.kind, line.reason) == ("gap", "not-transcribed")
    finally:
        gate.set()
        await service.stop()


@pytest.mark.asyncio
async def test_external_permission_uses_one_fresh_state_read_even_with_a_warm_cache() -> None:
    """A warm live-call cache cannot hide poster departure, encryption or unreadable permissions."""
    poster_id = "@poster:example.org"
    joined = [_create("11"), _member(ANN), _member(ROUTER), _member(poster_id)]
    client = FakeRouterClient(state={ROOM: joined.copy()})
    poster = FakeRouterClient(state={ROOM: []}, user_id=poster_id)
    room = _room(client, poster=poster)
    assert await room.may_post(ROOM, ANN) is True  # Prime the ordinary read's cache.

    access = await room.external_room(ROOM, ANN)
    assert access is not None
    assert access.joined
    assert access.may_post
    assert access.poster_may_post
    assert client.state_reads == 2
    assert not poster.state_reads  # The steward's snapshot covers both writers.

    without_poster = await replace(room, poster=lambda _: None).external_room(ROOM, ANN)
    assert without_poster is not None
    assert without_poster.joined
    assert without_poster.poster_may_post is None

    client.state[ROOM] = [*joined[:-1], _member(poster_id, "leave"), _encryption()]
    access = await room.external_room(ROOM, ANN)
    assert access is not None
    assert access.encrypted
    assert access.poster_may_post is None
    assert client.state_reads == 4

    client.state[ROOM] = [*joined, _power_levels(events_default=50, users={ANN: 50, ROUTER: 100})]
    access = await room.external_room(ROOM, ANN)
    assert access is not None
    assert access.poster_may_post is False
    client.state[ROOM] = [*joined, _power_levels(users={ANN: "not a power level"})]
    assert await room.external_room(ROOM, ANN) is None


@pytest.mark.asyncio
async def test_external_live_read_refuses_departed_viewer_with_warm_native_cache(tmp_path: Path) -> None:
    """A shared capture uses current membership, and refusing its viewer does not revoke the recorder."""
    levels = _power_levels(events_default=50, users={ANN: 50, ROUTER: 100})
    client = FakeRouterClient(state={ROOM: [_create("11"), levels, _member(ANN), _member(ROUTER), _member(BOB)]})
    room = _room(client)
    service = CallTranscriptService(
        CallTranscriptStore(tmp_path),
        room,
        FakeTranscriber(),
        FakeNotes(),
        config_provider=Config,
        clock=FakeClock(),
    )
    try:
        call = await service.join(ROOM, ANN, source_kind="external")
        await asyncio.gather(*service._settling.values())
        assert (await service.live(ROOM, BOB)).call is not None  # A viewer need not be able to post.
        assert await room.is_member(ROOM, BOB) is True
        client.state[ROOM][-1] = _member(BOB, "leave")
        assert await room.is_member(ROOM, BOB) is True  # The native cache is deliberately still warm.

        reads = client.state_reads
        with pytest.raises(CallRefusedError) as refused:
            await service.live(ROOM, BOB)
        assert refused.value.code == "not-found"
        assert client.state_reads == reads + 1
        assert (await service.heartbeat_external(ROOM, ANN, call.id)).id == call.id
    finally:
        await service.stop()


@pytest.mark.asyncio
@pytest.mark.parametrize("ambiguous", [_member(ANN, "leave"), {**_encryption(), "state_key": "unexpected"}])
async def test_external_state_does_not_discard_conflicting_evidence(ambiguous: dict[str, Any]) -> None:
    """Conflicting membership or malformed encryption is not evidence for external admission."""
    client = FakeRouterClient(state={ROOM: [_create("11"), ambiguous, _member(ANN), _member(ROUTER)]})
    assert await _room(client).external_room(ROOM, ANN) is None


@pytest.mark.asyncio
@pytest.mark.parametrize("membership", [None, "unknown", [], "leave", "ban", "invite", "knock"])
async def test_external_membership_distinguishes_unreadable_evidence_from_non_join(membership: object) -> None:
    """An unusable membership is not proof that the recorder left."""
    member = {**_member(ANN), "content": {} if membership is None else {"membership": membership}}
    client = FakeRouterClient(state={ROOM: [_create("11"), member, _member(ROUTER)]})
    access = await _room(client).external_room(ROOM, ANN)
    if membership in ("leave", "ban", "invite", "knock"):
        assert access is not None
        assert not access.joined
    else:
        assert access is None


@pytest.mark.asyncio
async def test_a_question_that_goes_away_leaves_the_shared_read_running_for_the_others() -> None:
    """Cancelling one question waiting for the room's read cancels neither the read nor the others sharing it."""
    gate = asyncio.Event()
    client = FakeRouterClient(state={ROOM: [_member(ANN), _member(BOB)]}, gate=gate)
    room = _room(client)
    leaving = asyncio.create_task(room.is_member(ROOM, ANN))
    staying = asyncio.create_task(room.is_member(ROOM, BOB))
    await client.reading.wait()

    leaving.cancel()
    with pytest.raises(asyncio.CancelledError):
        await leaving
    gate.set()

    assert await staying is True
    assert await room.is_member(ROOM, ANN) is True
    assert client.state_reads == 1


@pytest.mark.asyncio
async def test_a_read_that_fails_after_everyone_waiting_went_away_reports_nothing() -> None:
    """A read that raises once its only question was cancelled leaves no unretrieved error for the event loop."""
    loop = asyncio.get_running_loop()
    reported: list[dict[str, Any]] = []
    loop.set_exception_handler(lambda _loop, context: reported.append(context))
    try:
        gate = asyncio.Event()
        client = FakeRouterClient(state={ROOM: [_member(ANN)]}, unreadable=RuntimeError("A bug."), gate=gate)
        room = _room(client)
        leaving = asyncio.create_task(room.is_member(ROOM, ANN))
        await client.reading.wait()
        leaving.cancel()
        with pytest.raises(asyncio.CancelledError):
            await leaving
        read = room._reads[ROOM].result
        gate.set()
        await asyncio.wait([read])
        del room, read
        gc.collect()
    finally:
        loop.set_exception_handler(None)

    assert reported == []


@pytest.mark.asyncio
async def test_a_failed_read_of_the_room_is_never_reused() -> None:
    """After a read failed, the next question reads the room again."""
    client = FakeRouterClient(state={ROOM: [_member(ANN)]}, unreadable=aiohttp.ClientConnectionError("down"))
    room = _room(client)

    assert await room.is_member(ROOM, ANN) is None
    client.unreadable = None

    assert await room.is_member(ROOM, ANN) is True
    assert client.state_reads == 2


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error",
    [nio.LocalProtocolError("The client is logged out."), ValueError("Not JSON."), TimeoutError()],
)
async def test_a_read_that_raises_cannot_tell_and_never_raises(error: BaseException) -> None:
    """Whatever reading the room raises, every question about it answers None, so the routes answer unavailable."""
    client = FakeRouterClient(state={ROOM: [_create("12", creator=ANN), _member(ANN)]}, unreadable=error)
    room = _room(client)

    assert await room.may_post(ROOM, ANN) is None
    assert await room.is_member(ROOM, ANN) is None
    assert await room.display_names(ROOM, [ANN]) is None


# Who is in the room, and who may post


@pytest.mark.asyncio
async def test_a_read_of_the_room_that_takes_too_long_cannot_tell(monkeypatch: pytest.MonkeyPatch) -> None:
    """A homeserver that does not answer a read of the room in time is a room that cannot be read, never a wait."""
    monkeypatch.setattr(call_room, "_STATE_READ_TIMEOUT_SECONDS", 0.01)
    client = FakeRouterClient(state={ROOM: [_member(ANN)]}, gate=asyncio.Event())
    room = _room(client)

    async with asyncio.timeout(5):
        assert await room.is_member(ROOM, ANN) is None

    client.gate.set()
    assert await room.is_member(ROOM, ANN) is True
    assert client.state_reads == 2


@pytest.mark.asyncio
async def test_only_people_joined_to_the_room_are_members() -> None:
    """A joined person is a member; someone who left, was invited, or never came is not."""
    client = FakeRouterClient(state={ROOM: [_member(ANN), _member(BOB, "leave"), _member(CAROL, "invite")]})
    room = _room(client)

    assert await room.is_member(ROOM, ANN) is True
    assert await room.is_member(ROOM, BOB) is False
    assert await room.is_member(ROOM, CAROL) is False
    assert await room.is_member(ROOM, "@eve:example.org") is False


@pytest.mark.asyncio
async def test_membership_that_cannot_be_read_cannot_be_told() -> None:
    """A failed read of someone's membership answers None."""
    client = FakeRouterClient(state={ROOM: [_member(ANN)]}, unreadable=nio.ErrorResponse("Bad gateway", "M_UNKNOWN"))

    assert await _room(client).is_member(ROOM, ANN) is None


@pytest.mark.asyncio
async def test_posting_follows_the_power_levels_for_messages() -> None:
    """Who may post is decided by the level for ``m.room.message``, then ``events_default``."""
    levels = _power_levels(users={ANN: 50, BOB: 10}, users_default=0, events_default=0, events={"m.room.message": 20})
    room = _room(FakeRouterClient(state={ROOM: [_create("11"), levels]}))

    assert await room.may_post(ROOM, ANN) is True
    assert await room.may_post(ROOM, BOB) is False
    assert await room.may_post(ROOM, CAROL) is False

    by_default = _power_levels(users={ANN: 50}, users_default=0, events_default=50)
    room = _room(FakeRouterClient(state={ROOM: [_create("11"), by_default]}))

    assert await room.may_post(ROOM, ANN) is True
    assert await room.may_post(ROOM, BOB) is False


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("thresholds", "expected"),
    [
        ({"events": {"m.room.message": "50"}}, (True, False)),
        ({"events_default": " +50 "}, (True, False)),
        ({"events": {"m.room.message": None}, "events_default": 0}, (None, None)),
        ({"events_default": "50.0"}, (None, None)),
        ({"events": "bad"}, (None, None)),
    ],
)
async def test_posting_honors_legacy_levels_and_reports_malformed_levels_as_unknown(
    thresholds: dict[str, object],
    expected: tuple[bool | None, bool | None],
) -> None:
    """Distinguish a known refusal from a power level that could not be read."""
    levels = _power_levels(users={ANN: 50}, **thresholds)
    room = _room(FakeRouterClient(state={ROOM: [_create("9"), levels]}))
    assert (await room.may_post(ROOM, ANN), await room.may_post(ROOM, BOB)) == expected


@pytest.mark.asyncio
async def test_the_router_is_held_to_the_power_levels_for_messages_too() -> None:
    """Whether the router may post its calls' messages follows the same rule; without a ready router it cannot tell."""
    levels = _power_levels(users={ROUTER: 0}, events_default=50)

    assert await _room(FakeRouterClient(state={ROOM: [_create("11"), levels]})).poster_may_post(ROOM) is False
    assert await _room(FakeRouterClient(state={ROOM: [_create("11")]})).poster_may_post(ROOM) is True
    assert await _room(None).poster_may_post(ROOM) is None


@pytest.mark.asyncio
async def test_posting_in_an_encrypted_room_follows_the_power_levels_for_encrypted_events() -> None:
    """Messages in an encrypted room are sent as ``m.room.encrypted``, so its level decides, then ``events_default``."""
    levels = _power_levels(
        users={ANN: 50, BOB: 10, ROUTER: 10},
        events_default=0,
        events={"m.room.message": 0, "m.room.encrypted": 50},
    )
    encrypted = _room(FakeRouterClient(state={ROOM: [_create("11"), _encryption(), levels]}))

    assert await encrypted.may_post(ROOM, ANN) is True
    assert await encrypted.may_post(ROOM, BOB) is False
    assert await encrypted.poster_may_post(ROOM) is False

    plain = _room(FakeRouterClient(state={ROOM: [_create("11"), levels]}))

    assert await plain.may_post(ROOM, BOB) is True
    assert await plain.poster_may_post(ROOM) is True

    by_default = _power_levels(users={ANN: 50, BOB: 10}, events_default=50, events={"m.room.message": 0})
    encrypted = _room(FakeRouterClient(state={ROOM: [_create("11"), _encryption(), by_default]}))

    assert await encrypted.may_post(ROOM, ANN) is True
    assert await encrypted.may_post(ROOM, BOB) is False


@pytest.mark.asyncio
async def test_everyone_may_post_in_a_room_without_power_levels() -> None:
    """Without power levels everyone is at level 0, which may post messages."""
    room = _room(FakeRouterClient(state={ROOM: [_create("11"), _member(BOB)]}))

    assert await room.may_post(ROOM, BOB) is True


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "content_field",
    [
        pytest.param({}, id="missing"),
        pytest.param({"content": None}, id="null"),
        pytest.param({"content": []}, id="list"),
        pytest.param({"content": "bad"}, id="string"),
    ],
)
async def test_posting_is_unknown_when_the_power_level_event_has_malformed_content(
    content_field: dict[str, object],
) -> None:
    """Only an absent event permits the default power levels."""
    levels = _power_levels()
    del levels["content"]
    levels.update(content_field)
    room = _room(FakeRouterClient(state={ROOM: [_create("11"), _member(BOB), levels]}))

    assert await room.is_member(ROOM, BOB) is True
    assert await room.may_post(ROOM, BOB) is None


@pytest.mark.asyncio
async def test_a_room_version_12_creator_may_post_although_power_levels_do_not_list_them() -> None:
    """Creators of a room version 12 room have unlimited power, which power levels never list."""
    levels = _power_levels(users={}, users_default=0, events_default=50)
    room = _room(FakeRouterClient(state={ROOM: [_create("12", creator=ANN), levels]}))

    assert await room.may_post(ROOM, ANN) is True
    assert await room.may_post(ROOM, BOB) is False


@pytest.mark.asyncio
async def test_power_levels_that_cannot_be_read_cannot_tell_who_may_post() -> None:
    """A failed read of the power levels answers None."""
    client = FakeRouterClient(state={ROOM: [_create("11")]}, unreadable=aiohttp.ClientConnectionError("down"))

    assert await _room(client).may_post(ROOM, ANN) is None


@pytest.mark.asyncio
async def test_display_names_come_from_each_persons_membership() -> None:
    """Each person's display name in the room; None for someone without one or whose membership cannot be found."""
    client = FakeRouterClient(state={ROOM: [_member(ANN, displayname="Ann"), _member(BOB), _member(CAROL, "leave")]})

    names = await _room(client).display_names(ROOM, {ANN, BOB, CAROL, "@eve:example.org"})

    assert names == {ANN: "Ann", BOB: None, CAROL: None, "@eve:example.org": None}


# The row and the transcript message


@pytest.mark.asyncio
async def test_the_row_is_a_notice_that_wakes_no_agent_and_mentions_nobody() -> None:
    """The row says the call started, names the call, mentions nobody, and is sent as a transaction of that call."""
    client = FakeRouterClient(state={ROOM: [_member(ANN)]})

    event_id = await _room(client).post_row(ROOM, "call1")

    assert event_id == "$event-0"
    [sent] = client.sent
    assert sent["room_id"] == ROOM
    assert sent["type"] == "m.room.message"
    assert sent["content"] == {
        "msgtype": "m.notice",
        "body": "Call started",
        "io.mindroom.call": {"call_id": "call1"},
        "m.mentions": {},
        SKIP_MENTIONS_KEY: True,
    }
    assert sent["tx_id"]


@pytest.mark.asyncio
async def test_posting_a_calls_row_or_message_again_is_never_a_second_event() -> None:
    """Each call's row and message have their own transaction, so sending one again posts nothing new."""
    client = FakeRouterClient(state={ROOM: [_member(ANN)]})
    room = _room(client)

    row = await room.post_row(ROOM, "call1")
    message = await room.post_transcript(_message())
    assert await room.post_row(ROOM, "call1") == row
    assert await room.post_transcript(_message()) == message
    other_call_row = await room.post_row(ROOM, "call2")

    assert len({row, message, other_call_row}) == 3
    assert len(client.sent) == 3


@pytest.mark.asyncio
async def test_the_row_is_edited_to_say_its_call_ended_and_then_where_its_transcript_is() -> None:
    """Each edit replaces the row as a notice that mentions nobody, sent as a transaction of that call and edit."""
    client = FakeRouterClient(state={ROOM: [_member(ANN)]})
    room = _room(client)

    ended = await room.edit_row(_ended_row())
    linked = await room.edit_row(_ended_row(transcript_event_id="$transcript"))
    assert await room.edit_row(_ended_row()) == ended
    assert await room.edit_row(_ended_row(transcript_event_id="$transcript")) == linked

    assert len({ended, linked}) == 2
    [end, link] = client.sent
    replacement = {
        "msgtype": "m.notice",
        "body": "Call ended · 2 min",
        "io.mindroom.call": {"call_id": "call1", "ended_at": "2027-01-15T08:00:00.000Z", "duration_seconds": 125},
        "m.mentions": {},
        SKIP_MENTIONS_KEY: True,
    }
    assert end["content"]["m.new_content"] == replacement
    assert end["content"]["m.relates_to"] == {"rel_type": "m.replace", "event_id": "$row"}
    assert (end["content"]["msgtype"], end["content"]["body"]) == ("m.notice", "* Call ended · 2 min")
    assert end["content"]["m.mentions"] == {}
    assert link["content"]["m.new_content"] == {
        **replacement,
        "io.mindroom.call": {**replacement["io.mindroom.call"], "transcript_event_id": "$transcript"},
    }
    assert link["content"]["m.relates_to"] == {"rel_type": "m.replace", "event_id": "$row"}
    assert end["tx_id"]
    assert link["tx_id"]
    other_call = await room.edit_row(replace(_ended_row(), call_id="call2"))
    assert other_call not in {ended, linked}


@pytest.mark.asyncio
async def test_the_transcript_message_is_a_notice_in_the_rows_thread_with_the_transcript_and_the_call() -> None:
    """The message replies in the row's thread, carries the turns by sender ID, and names its call."""
    client = FakeRouterClient(state={ROOM: [_member(ANN)]})

    event_id = await _room(client).post_transcript(_message())

    assert event_id == "$event-0"
    [sent] = client.sent
    content = sent["content"]
    assert content["msgtype"] == "m.notice"
    assert content["body"] == "Call · 2 min"
    assert content["m.relates_to"]["rel_type"] == "m.thread"
    assert content["m.relates_to"]["event_id"] == "$row"
    assert content[CALL_TRANSCRIPT_CONTENT_KEY] == {
        "duration_seconds": 125,
        "turns": [
            {"sender": ANN, "text": "We ship on Friday."},
            {"sender": BOB, "text": "I will write the notes."},
        ],
    }
    assert content["io.mindroom.call_notes"] == {"call_id": "call1"}
    assert content["m.mentions"] == {}
    assert content[SKIP_MENTIONS_KEY] is True
    assert sent["tx_id"]


@pytest.mark.asyncio
async def test_mentions_in_the_notes_are_neutralised() -> None:
    """A Matrix ID or room mention the notes model wrote pings nobody, in the body or its HTML; an address stays."""
    client = FakeRouterClient(state={ROOM: [_member(ANN)]})
    notes = "We planned the launch.\n\n**Action items**\n- @ann:example.org: send the deck to @room and ann@example.org"

    await _room(client).post_transcript(_message(body=notes))

    content = client.sent[0]["content"]
    assert "@ann:example.org" not in content["body"]
    assert "@room" not in content["body"]
    assert "@ann:example.org" not in content["formatted_body"]
    assert content["body"].replace("\u200b", "") == notes
    assert "<strong>Action items</strong>" in content["formatted_body"]
    assert "and ann@example.org" in content["body"]


def test_the_rows_thread_is_titled_from_the_notes_as_posted() -> None:
    """The router titles the row's thread counting the posted message, with the text it posted: mentions neutralised."""
    titles: list[tuple[str, str, str, str]] = []
    room = _room(FakeRouterClient(), titles=titles)

    room.title_thread(_message(body="We planned the launch with @ann:example.org."), "$notes")

    assert titles == [(ROOM, "$row", "$notes", "We planned the launch with @\u200bann:example.org.")]


@pytest.mark.asyncio
async def test_a_transcript_too_large_for_one_event_goes_to_the_sidecar() -> None:
    """A long call's transcript is uploaded beside a preview that still names the call and lives in the thread."""
    client = FakeRouterClient(state={ROOM: [_member(ANN)]})
    turns = tuple(_Turn(sender=ANN if index % 2 else BOB, text="word " * 400) for index in range(60))

    event_id = await _room(client).post_transcript(_message(turns=turns))

    assert event_id == "$event-0"
    [sent] = client.sent
    content = sent["content"]
    assert CALL_TRANSCRIPT_CONTENT_KEY not in content
    assert content["io.mindroom.call_notes"] == {"call_id": "call1"}
    assert content["m.relates_to"]["event_id"] == "$row"
    assert content["io.mindroom.long_text"]["is_complete_content"] is True
    # Still a notice that mentions nobody, so it notifies nobody either.
    assert content["msgtype"] == "m.notice"
    assert content["m.mentions"] == {}
    assert content[SKIP_MENTIONS_KEY] is True
    [upload] = client.uploads
    sidecar = json.loads(upload)
    assert len(sidecar[CALL_TRANSCRIPT_CONTENT_KEY]["turns"]) == 60
    assert sidecar["io.mindroom.call_notes"] == {"call_id": "call1"}


@pytest.mark.asyncio
async def test_transcript_send_checks_after_sidecar_upload() -> None:
    """The final check sees changes during the upload and prevents the Matrix event from making it readable."""
    client = FakeRouterClient(state={ROOM: [_member(ANN)]})
    turns = tuple(_Turn(sender=ANN, text="word " * 400) for _ in range(60))

    async def refuse() -> None:
        assert len(client.uploads) == 1
        msg = "Personal room changed"
        raise RuntimeError(msg)

    with pytest.raises(RuntimeError, match="Personal room changed"):
        await _room(client).post_transcript(_message(turns=turns), validate_send=refuse)
    assert client.sent == []


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["revoked", "unavailable", "unchanged", "native"])
async def test_room_event_rechecks_external_consent_on_real_nio_retry(tmp_path: Path, mode: str) -> None:
    """Every external PUT, including the retry below, needs current consent; native retries stay unchanged."""
    attempts: list[tuple[str, int]] = []
    state_reads = 0

    async def versions(_request: web.Request) -> web.Response:
        return web.json_response({"versions": ["v1.11"]})

    async def state(_request: web.Request) -> web.Response:
        nonlocal state_reads
        state_reads += 1
        if attempts and mode == "unavailable":
            return web.json_response({"errcode": "M_UNKNOWN", "error": "State unavailable"}, status=503)
        membership = "leave" if attempts and mode in {"revoked", "native"} else "join"
        return web.json_response([_create("11"), _power_levels(), _member(ROUTER), _member(ANN, membership)])

    async def send(request: web.Request) -> web.Response:
        attempts.append((request.match_info["tx_id"], state_reads))
        if len(attempts) == 1:
            return web.json_response(
                {"errcode": "M_LIMIT_EXCEEDED", "error": "Rate limited", "retry_after_ms": 1},
                status=429,
            )
        return web.json_response({"event_id": "$row"})

    config = nio.AsyncClientConfig(max_limit_exceeded=1, max_timeouts=0)
    async with authorization_state_client(versions, state, send=send, user_id=ROUTER, config=config) as client:
        client.rooms[ROOM] = nio.MatrixRoom(ROOM, ROUTER)
        room = CallRoom(lambda _: True, lambda _: client, lambda _: client, lambda *_: None)
        store = CallTranscriptStore(tmp_path)
        service = CallTranscriptService(
            store,
            room,
            FakeTranscriber(),
            FakeNotes(),
            config_provider=Config,
            clock=FakeClock(),
        )
        try:
            call = await service.join(ROOM, ANN, source_kind="native" if mode == "native" else "external")
            await asyncio.gather(*service._settling.values())
            recorded = store.call(call.id)
            assert recorded is not None
            if mode in {"revoked", "unavailable"}:
                assert len(attempts) == 1
                assert recorded.row_event_id is None
                assert recorded.privacy_revoked is (mode == "revoked")
                assert (recorded.retry_at is not None) is (mode == "unavailable")
            else:
                (tx, first_reads), (retry_tx, retry_reads) = attempts
                assert retry_tx == tx
                assert retry_reads == first_reads + (mode == "unchanged")
                assert recorded.row_event_id == "$row"
        finally:
            await service.stop()


@pytest.mark.asyncio
async def test_a_transcript_whose_sidecar_cannot_be_uploaded_is_not_posted() -> None:
    """Without its sidecar the transcript is not sent at all, never as a cut-short text that would replace it."""
    client = FakeRouterClient(
        state={ROOM: [_member(ANN)]},
        upload_error=nio.UploadError("Service unavailable", "M_UNKNOWN"),
    )
    room = _room(client)
    turns = tuple(_Turn(sender=ANN if index % 2 else BOB, text="word " * 400) for index in range(60))

    assert await room.post_transcript(_message(turns=turns)) is None
    assert client.sent == []

    client.upload_error = None
    assert await room.post_transcript(_message(turns=turns)) == "$event-0"
    assert client.sent[0]["content"]["io.mindroom.long_text"]["is_complete_content"] is True


@pytest.mark.asyncio
async def test_switching_off_while_the_sidecar_uploads_sends_nothing() -> None:
    """A transcript whose sidecar is still uploading when call transcripts go off is never sent."""
    client = FakeRouterClient(state={ROOM: [_member(ANN)]}, upload_gate=asyncio.Event())
    on = True
    room = CallRoom(
        ready=lambda _room_id: on,
        reader=partial(_in_room, client),
        poster=partial(_in_room, client),
        retitle=lambda *_: None,
    )
    turns = tuple(_Turn(sender=ANN if index % 2 else BOB, text="word " * 400) for index in range(60))
    posting = asyncio.ensure_future(room.post_transcript(_message(turns=turns)))
    await client.uploading.wait()

    on = False
    client.upload_gate.set()

    assert await posting is None
    assert client.sent == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "send_error",
    [nio.RoomSendError("Forbidden", "M_FORBIDDEN", room_id=ROOM), aiohttp.ClientConnectionError("down")],
)
async def test_a_failed_post_answers_none(send_error: BaseException | nio.RoomSendError) -> None:
    """A post the homeserver refused, or that never reached it, is not posted."""
    client = FakeRouterClient(state={ROOM: [_member(ANN)]}, send_error=send_error)
    room = _room(client)

    assert await room.post_row(ROOM, "call1") is None
    assert await room.post_transcript(_message()) is None
    assert await room.edit_row(_ended_row()) is None


@pytest.mark.asyncio
async def test_a_failed_post_to_a_room_the_router_has_not_synced_answers_none() -> None:
    """Posting needs the room's encryption state; failing to read it is a failed post, not an error."""
    client = FakeRouterClient(state={ROOM: [_member(ANN)]}, unreadable=aiohttp.ClientConnectionError("down"))
    client.rooms.clear()

    assert await _room(client).post_row(OTHER_ROOM, "call1") is None


@pytest.mark.asyncio
async def test_call_rows_posted_by_room_poster() -> None:
    """In a room with one person, one agent and no owner account, the room's poster sends the row and the message."""
    steward = FakeRouterClient(state={ROOM: [_member(ANN)]}, user_id="@mindroom_steward:example.org")
    agent = FakeRouterClient(state={ROOM: [_member(ANN)]}, user_id="@mindroom_code:example.org")
    room = _room(steward, poster=agent)

    assert room.poster_joined(ROOM) is True
    assert await room.is_member(ROOM, ANN) is True
    assert await room.poster_may_post(ROOM) is True
    assert await room.post_row(ROOM, "call1") == "$event-0"
    assert await room.edit_row(_ended_row()) == "$event-1"
    assert await room.post_transcript(_message()) == "$event-2"
    assert len(agent.sent) == 3
    assert (steward.sent, steward.state_reads, agent.state_reads) == ([], 1, 0)


@pytest.mark.asyncio
async def test_no_agent_room_gets_no_transcript() -> None:
    """A room no agent is in has no poster: its call's row and transcript are never posted, by anyone."""
    elsewhere = FakeRouterClient(state={OTHER_ROOM: [_member(ANN)]})
    room = _room(elsewhere)

    assert room.poster_joined(ROOM) is False
    assert await room.poster_may_post(ROOM) is False
    assert await room.post_row(ROOM, "call1") is None
    assert await room.post_transcript(_message()) is None
    assert elsewhere.sent == []
    assert elsewhere.reads == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("message", ["row", "row edit", "transcript", "transcript in a sidecar"])
async def test_the_row_and_the_transcript_message_start_no_agent_turn(
    journal_store: EventJournalStore,
    message: str,
) -> None:
    """An agent in the room takes the router's row, its edits and the transcript message as conversation, never as a turn."""
    client = FakeRouterClient(state={ROOM: [_member(ANN)]})
    room = _room(client)
    if message == "row":
        await room.post_row(ROOM, "call1")
    elif message == "row edit":
        await room.edit_row(_ended_row(transcript_event_id="$transcript"))
    elif message == "transcript":
        await room.post_transcript(_message(body="We planned the launch. @mindroom_helper:example.org will book it."))
    else:
        await room.post_transcript(_message(turns=tuple(_Turn(sender=ANN, text="word " * 400) for _ in range(60))))
    [sent] = client.sent
    event = nio.Event.parse_event(
        {
            "event_id": "$sent",
            "sender": ROUTER,
            "origin_server_ts": 1_000,
            "type": sent["type"],
            "content": sent["content"],
        },
    )
    assert isinstance(event, nio.Event)

    delivery = await _AdmittedWork()._deliver(
        journal_store.principal("agent@helper"),
        event,
        nio.TimelineEventProvenance.LIVE,
    )

    assert not delivery.owed_work
    assert delivery.handled == ()


@pytest.mark.asyncio
@pytest.mark.parametrize("large", [False, True], ids=["inline", "sidecar"])
@pytest.mark.parametrize("remote_speaker", [None, 2], ids=["others", "speaker-2"])
async def test_external_transcript_preserves_attribution_in_matrix_and_context(
    large: bool,
    remote_speaker: int | None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Matrix metadata, hydrated history body and notes keep two sources without inventing a sender."""
    client = FakeRouterClient(state={ROOM: [_member(ANN), _member(ROUTER)]})
    room = _room(client)
    speech = "I'll book the room."
    if large:
        speech = f"{speech} {'Filler ' * 10000}"
    base = _message(
        body="Others volunteered to book the room.",
        turns=(
            _Turn(sender=ANN, text="We need a room.", offset_seconds=4),
            _Turn(sender=ANN, text=speech, speaker="others", offset_seconds=11, remote_speaker=remote_speaker),
        ),
    )
    message = replace(base, transcript=replace(base.transcript, source_kind="external", app_name="Meetings"))
    row_id = await room.post_row(ROOM, "call1", source_kind="external", app_name="Meetings")
    assert row_id is not None
    await room.edit_row(
        replace(
            _ended_row(),
            source_kind="external",
            app_name="Meetings",
            body="Call in Meetings · 2 min",
            row_event_id=row_id,
        ),
    )
    event_id = await room.post_transcript(replace(message, row_event_id=row_id))
    initial, edited, posted = [entry["content"] for entry in client.sent]
    capture = {"source": "external", "app_name": "Meetings"}
    assert initial["body"] == "Call in Meetings"
    assert initial["io.mindroom.call"] == {"call_id": "call1", **capture}
    assert edited["m.new_content"]["body"] == "Call in Meetings · 2 min"
    assert edited["m.new_content"]["io.mindroom.call"] == {
        "call_id": "call1",
        **capture,
        "duration_seconds": 125,
        "ended_at": "2027-01-15T08:00:00.000Z",
    }
    if large:
        [uploaded] = client.uploads
        assert CALL_TRANSCRIPT_CONTENT_KEY not in posted

        async def download(_client: nio.AsyncClient, mxc: str, *, max_bytes: int) -> bytes:
            assert mxc == "mxc://example.org/upload-1"
            assert len(uploaded) <= max_bytes
            return uploaded

        monkeypatch.setattr(message_content, "download_mxc_bytes", download)
    else:
        assert client.uploads == []

    event = nio.RoomMessageNotice.from_dict(
        {
            "type": "m.room.message",
            "sender": ROUTER,
            "event_id": event_id,
            "origin_server_ts": NOW_MS,
            "content": posted,
        },
    )
    visible = await message_content.extract_and_resolve_message(
        event,
        _in_room(client, ROOM),
        trusted_sender_ids={ROUTER},
    )
    label = "Others" if remote_speaker is None else f"Speaker {remote_speaker}"
    assert (
        f"Transcript (Others are unidentified, not the recorder):\nAnn: We need a room.\n{label}: I'll book the room."
        in visible["body"]
    )
    assert "Ann: I'll book the room." not in visible["body"]
    assert "Ann: We need a room." not in visible["content"]["formatted_body"]
    assert visible["content"][CALL_TRANSCRIPT_CONTENT_KEY] == {
        **capture,
        "duration_seconds": 125,
        "turns": [
            {"sender": ANN, "text": "We need a room.", "offset_seconds": 4},
            {
                "sender": ANN,
                "speaker": "others",
                "text": speech,
                "offset_seconds": 11,
                **({"remote_speaker": remote_speaker} if remote_speaker is not None else {}),
            },
        ],
    }
