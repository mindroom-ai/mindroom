"""The call transcript routes through MindRoom's real API app, with client sessions, its CORS policy and a live service."""

from __future__ import annotations

import asyncio
import json
import tempfile
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any
from urllib.parse import quote

import httpx
import pytest
import pytest_asyncio
import starlette.formparsers

from mindroom.api import main
from mindroom.api.client_sessions import client_session_store
from mindroom.call_transcripts import routes, service
from mindroom.call_transcripts.notes import _prompt
from mindroom.call_transcripts.segments import SpeechSegment
from mindroom.call_transcripts.service import AgentCallRoom
from mindroom.constants import resolve_runtime_paths
from mindroom.matrix.authenticated_user import AUTHENTICATED_USER_SCOPE_KEY
from tests.call_transcripts.test_ogg_opus import SPEECH_OGG
from tests.call_transcripts.test_service import (
    AGENT,
    ANN,
    BOB,
    CAROL,
    OUTSIDER,
    ROOM,
    START,
    FakeAgentCall,
    FakeRoom,
    World,
    _wav,
)
from tests.runtime_fakes import bind_test_embedded_runtime
from tests.support.matrix_http import matrix_identity

if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from pathlib import Path

    from starlette.types import Message, Receive, Scope, Send

CHAT = "https://chat.example.org"
PREFIX = "/api/call-transcripts/v1"


@dataclass
class Api:
    """MindRoom's API app lent one call transcript service, and an HTTP client that calls it in this event loop."""

    world: World
    client: httpx.AsyncClient
    enabled: bool = True
    agent_room: AgentCallRoom | None = None
    """``ROOM`` as the agent answering calls in it reads it, None while no agent answers calls there."""

    def headers(self, user_id: str) -> dict[str, str]:
        """Sign ``user_id`` in with a client session, from MindRoom Chat's origin."""
        token = client_session_store(main.app).create(user_id).token
        return {"Authorization": f"Bearer {token}", "Origin": CHAT}

    async def join(self, user_id: str) -> httpx.Response:
        """Join or check in to the room's call."""
        return await self.client.post(f"{PREFIX}/rooms/{quote(ROOM)}/call", headers=self.headers(user_id))

    async def pause(self, call_id: str, user_id: str, *, paused: bool) -> httpx.Response:
        """Pause or resume transcription in the call."""
        return await self.client.post(
            f"{PREFIX}/calls/{call_id}/pause",
            headers=self.headers(user_id),
            json={"paused": paused},
        )

    async def live(self, user_id: str, *, after: str | None = None, agent_only: bool = False) -> httpx.Response:
        """Read the room's live call, as MindRoom Chat polls it."""
        params = {} if after is None else {"after": after}
        if agent_only:
            params["agentOnly"] = "true"
        return await self.client.get(
            f"{PREFIX}/rooms/{quote(ROOM)}/call",
            headers=self.headers(user_id),
            params=params,
        )

    async def speech(
        self,
        call_id: str,
        user_id: str,
        *,
        audio: bytes | None = None,
        started_at: str | None = "1970-01-01T00:16:40.000Z",
        source: str | None = None,
        mime_type: str = "audio/wav",
    ) -> httpx.Response:
        """Upload a stretch of speech as MindRoom Chat does."""
        data = {} if started_at is None else {"startedAt": started_at}
        if source is not None:
            data["source"] = source
        return await self.client.post(
            f"{PREFIX}/calls/{call_id}/speech",
            headers=self.headers(user_id),
            files={"audio": ("speech.wav", _wav() if audio is None else audio, mime_type)},
            data=data,
        )


@pytest_asyncio.fixture
async def api(tmp_path: Path) -> AsyncIterator[Api]:
    """Serve MindRoom's API app, with Chat's origin allowed, lent a service over a real store and fake room side."""
    paths = resolve_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=tmp_path / "storage",
        process_env={"MINDROOM_COMPUTER_ALLOWED_ORIGINS": f'["{CHAT}"]'},
    )
    main.initialize_api_app(main.app, paths)
    world = World(tmp_path)
    world.clock.advance(5)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=main.app),
        base_url="http://mindroom.test",
    ) as client:
        served = Api(world, client)
        bind_test_embedded_runtime(
            main.app,
            call_transcripts=lambda: served.world.service if served.enabled else None,
            agent_call_room=lambda room_id: served.agent_room if room_id == ROOM else None,
        )
        yield served


def _refusal(response: httpx.Response, status: int, code: str) -> None:
    assert response.status_code == status, response.text
    body = response.json()
    assert body["code"] == code
    assert isinstance(body["error"], str)
    assert body["error"]


# Every route


ROUTES = [
    ("GET", "/destination"),
    ("POST", f"/rooms/{quote(ROOM)}/call"),
    ("POST", "/calls/call1/leave"),
    ("POST", "/calls/call1/pause"),
    ("POST", "/calls/call1/speech"),
    ("GET", f"/rooms/{quote(ROOM)}/call"),
]


@pytest.mark.asyncio
@pytest.mark.parametrize(("method", "path"), ROUTES)
async def test_every_route_answers_404_while_call_transcripts_are_off(api: Api, method: str, path: str) -> None:
    """Off, the routes look absent to everyone, signed in or not, and MindRoom Chat can still read that answer."""
    api.enabled = False
    preflight = await api.client.options(
        PREFIX + path,
        headers={
            "Origin": CHAT,
            "Access-Control-Request-Method": method,
            "Access-Control-Request-Headers": "authorization",
        },
    )
    params = {"roomId": ROOM} if path == "/destination" else None
    signed_in = await api.client.request(method, PREFIX + path, headers=api.headers(ANN), params=params)
    anonymous = await api.client.request(method, PREFIX + path, headers={"Origin": CHAT}, params=params)

    assert preflight.status_code == 200
    assert preflight.headers["access-control-allow-origin"] == CHAT
    for response in (signed_in, anonymous):
        if response is anonymous and method == "GET":
            # Both reads authenticate before revealing anything about a room.
            assert response.status_code == 401
        else:
            _refusal(response, 404, "not-found")
        assert response.headers["access-control-allow-origin"] == CHAT
        assert response.headers["cache-control"] == "no-store"
        assert "access-control-allow-credentials" not in response.headers


@pytest.mark.asyncio
@pytest.mark.parametrize(("method", "path"), ROUTES)
async def test_every_route_needs_a_client_session(api: Api, method: str, path: str) -> None:
    """Without a session, or with one that ran out, the answer is 401 and nothing is done."""
    store = client_session_store(main.app)
    expired = store.create(ANN).token
    store.clock = lambda: time.time() + 3601
    try:
        for headers in ({}, {"Authorization": "Bearer nope"}, {"Authorization": f"Bearer {expired}"}):
            response = await api.client.request(method, PREFIX + path, headers={"Origin": CHAT, **headers})
            assert response.status_code == 401
            assert response.json() == {"detail": "Missing, invalid or expired client session."}
            assert response.headers["www-authenticate"] == "Bearer"
    finally:
        store.clock = time.time
    assert api.world.store.live_call(ROOM) is None


@pytest.mark.asyncio
async def test_destination_returns_only_the_requested_room_without_starting_a_call(api: Api) -> None:
    """A signed-in request gets only the named room's permission, never a call or a default room."""
    response = await api.client.get(f"{PREFIX}/destination", headers=api.headers(ANN), params={"roomId": ROOM})

    assert response.status_code == 200, response.text
    assert response.headers["cache-control"] == "no-store"
    assert response.json() == {"id": ROOM, "label": ROOM, "isPersonalAssistant": False}
    assert api.world.store.live_call(ROOM) is None
    assert not api.world.room.rows

    missing = await api.client.get(f"{PREFIX}/destination", headers=api.headers(ANN))
    assert missing.status_code == 422  # No implicit default or room list.
    outside = await api.client.get(f"{PREFIX}/destination", headers=api.headers(OUTSIDER), params={"roomId": ROOM})
    _refusal(outside, 404, "not-found")


@pytest.mark.asyncio
async def test_matrix_client_can_preflight_start_and_renew_external_capture(api: Api) -> None:
    """The Matrix carrier's verified identity reaches the same destination and admission checks without a bearer."""

    async def matrix_app(scope: Scope, receive: Receive, send: Send) -> None:
        scope[AUTHENTICATED_USER_SCOPE_KEY] = matrix_identity(ANN)
        await main.client_api_app(scope, receive, send)

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=matrix_app),
        base_url="http://mindroom.test",
    ) as client:
        preflight = await client.get(f"{PREFIX}/destination", params={"roomId": ROOM})
        assert preflight.status_code == 200
        assert preflight.json() == {"id": ROOM, "label": ROOM, "isPersonalAssistant": False}
        assert preflight.headers["cache-control"] == "no-store"
        assert api.world.store.live_call(ROOM) is None

        path = f"{PREFIX}/rooms/{quote(ROOM)}/call"
        started = await client.post(path, json={"source": "external"})
        assert started.status_code == 200
        call = started.json()["call"]
        assert call["source"] == "external"
        assert call["members"] == [ANN]
        _refusal(await client.post(path, json={"source": "external"}), 409, "call-in-progress")
        heartbeat = await client.post(path, json={"source": "external", "callId": call["id"]})
        assert heartbeat.status_code == 200
        assert heartbeat.json()["call"]["id"] == call["id"]
        assert (await client.post(f"{PREFIX}/calls/{call['id']}/leave")).status_code == 200


@pytest.mark.asyncio
async def test_retry_after_is_readable_from_chats_origin_on_these_routes_only(api: Api) -> None:
    """Chat reads Retry-After here; plugin routes keep exposing only WWW-Authenticate."""
    calls = await api.join(ANN)
    plugin = await api.client.get("/api/plugins/x/y", headers={"Origin": CHAT})
    elsewhere = await api.client.get("/api/call-transcriptsX/v1", headers={"Origin": CHAT})

    exposed = {name.strip().lower() for name in calls.headers["access-control-expose-headers"].split(",")}
    assert exposed == {"www-authenticate", "retry-after"}
    assert plugin.headers["access-control-expose-headers"].lower() == "www-authenticate"
    assert "access-control-allow-origin" not in elsewhere.headers


# Joining, leaving and Pause


@pytest.mark.asyncio
async def test_join_answers_the_live_call_and_is_also_the_heartbeat(api: Api) -> None:
    """The first join starts the call; later ones from anyone answer the same call, with times in ISO 8601."""
    first = await api.join(ANN)
    await api.world.settled()
    api.world.clock.advance(10)
    again = await api.join(ANN)
    other = await api.join(BOB)

    assert first.status_code == 200
    call = first.json()["call"]
    assert call == {
        "id": call["id"],
        "roomId": ROOM,
        "rowEventId": None,
        "startedAt": "1970-01-01T00:16:45.000Z",
        "endedAt": None,
        "members": [ANN],
        "pausedBy": None,
    }
    assert (again.json()["call"]["id"], again.json()["call"]["rowEventId"]) == (call["id"], "$row-1")
    assert other.json()["call"]["members"] == [ANN, BOB]
    assert first.headers["cache-control"] == "no-store"
    assert first.headers["access-control-allow-origin"] == CHAT


@pytest.mark.asyncio
async def test_refusals_answer_with_their_status_sentence_and_code(api: Api) -> None:
    """Outsiders get 404, members who may not post 403, and a room that cannot be checked 503."""
    _refusal(await api.join(OUTSIDER), 404, "not-found")
    api.world.room.posters.discard(CAROL)
    _refusal(await api.join(CAROL), 403, "forbidden")
    api.world.room.readable = False
    _refusal(await api.join(ANN), 503, "unavailable")
    assert api.world.store.live_call(ROOM) is None


@pytest.mark.asyncio
async def test_call_routes_take_the_room_from_the_call_and_404_outsiders(api: Api) -> None:
    """Someone outside the call's room cannot leave, pause, speak in or even find the call; nor can anyone an unknown one."""
    call_id = (await api.join(ANN)).json()["call"]["id"]

    for user_id, target in ((OUTSIDER, call_id), (ANN, "unknown")):
        headers = api.headers(user_id)
        _refusal(await api.client.post(f"{PREFIX}/calls/{target}/leave", headers=headers), 404, "not-found")
        _refusal(await api.pause(target, user_id, paused=True), 404, "not-found")
        _refusal(await api.speech(target, user_id), 404, "not-found")
    stored = api.world.store.call(call_id)
    assert stored is not None
    assert stored.paused_by is None
    assert api.world.store.lines(call_id) == []


@pytest.mark.asyncio
async def test_pause_toggles_for_everyone_and_refuses_speech_meanwhile(api: Api) -> None:
    """Pausing shows who paused and refuses speech with 409; anyone in the call resumes it."""
    call_id = (await api.join(ANN)).json()["call"]["id"]
    await api.join(BOB)
    paused = await api.pause(call_id, ANN, paused=True)
    refused = await api.speech(call_id, BOB)
    resumed = await api.pause(call_id, BOB, paused=False)

    assert paused.json()["call"]["pausedBy"] == ANN
    _refusal(refused, 409, "paused")
    assert resumed.json()["call"]["pausedBy"] is None


@pytest.mark.asyncio
@pytest.mark.parametrize("body", [b"", b"{}", b'{"paused": "yes"}', b'{"paused": 1}', b"not json", b"[true]"])
async def test_pause_needs_paused_true_or_false(api: Api, body: bytes) -> None:
    """Anything but a JSON object with a boolean ``paused`` is invalid, and pauses nothing."""
    call_id = (await api.join(ANN)).json()["call"]["id"]

    response = await api.client.post(
        f"{PREFIX}/calls/{call_id}/pause",
        headers={**api.headers(ANN), "Content-Type": "application/json"},
        content=body,
    )

    _refusal(response, 400, "invalid")
    stored = api.world.store.call(call_id)
    assert stored is not None
    assert stored.paused_by is None


@pytest.mark.asyncio
async def test_leaving_answers_an_empty_object_and_ends_the_call_for_the_last_one_out(api: Api) -> None:
    """The last app out ends the call."""
    call_id = (await api.join(ANN)).json()["call"]["id"]

    response = await api.client.post(f"{PREFIX}/calls/{call_id}/leave", headers=api.headers(ANN))

    assert (response.status_code, response.json()) == (200, {})
    ended = api.world.store.call(call_id)
    assert ended is not None
    assert ended.ended_at is not None


# Speech


@pytest.mark.asyncio
async def test_speech_becomes_a_line(api: Api) -> None:
    """A WAV stretch with when it began becomes a line of what was said, under the session's own user."""
    call_id = (await api.join(ANN)).json()["call"]["id"]
    api.world.clock.advance(10)
    api.world.transcriber.text = "We ship on Friday."

    response = await api.speech(call_id, ANN, started_at="1970-01-01T01:16:47.500+01:00")

    assert response.status_code == 200
    line = response.json()["line"]
    assert line == {
        "id": line["id"],
        "callId": call_id,
        "userId": ANN,
        "saidAt": "1970-01-01T00:16:47.500Z",
        "seconds": 2.0,
        "kind": "speech",
        "text": "We ship on Friday.",
    }
    assert api.world.transcriber.requests == [(call_id, ANN, 2.0)]


@pytest.mark.asyncio
async def test_negotiated_opus_and_wav_are_detected_from_bytes(api: Api, monkeypatch: pytest.MonkeyPatch) -> None:
    """A 415 consumes no speech admission; WAV fallback and later negotiated Opus both use canonical MIME."""
    monkeypatch.setattr(service, "_SPEECH_PER_MINUTE", 2)
    audio = SPEECH_OGG.read_bytes()
    joined = (await api.join(ANN)).json()
    call_id = joined["call"]["id"]
    assert "acceptedAudioTypes" not in joined
    _refusal(await api.speech(call_id, ANN, audio=audio), 415, "unsupported-audio")
    assert not api.world.transcriber.requests
    assert not api.world.store.lines(call_id)

    fallback = await api.speech(call_id, ANN, audio=_wav(rate=8_000), mime_type="audio/ogg")
    assert fallback.status_code == 200
    assert fallback.json()["line"]["seconds"] == 2
    api.world.config.calls.transcripts.ogg_opus_uploads = True
    assert (await api.join(ANN)).json()["acceptedAudioTypes"] == ["audio/wav", "audio/ogg"]
    compressed = await api.speech(call_id, ANN, audio=audio)  # Misleading WAV filename and MIME.
    assert compressed.status_code == 200
    assert compressed.json()["line"]["seconds"] == 3.9
    _refusal(await api.speech(call_id, ANN, audio=audio[:-1]), 400, "invalid")
    _refusal(await api.speech(call_id, ANN, audio=audio.ljust(1_000_001, b"\0")), 413, "too-large")
    assert api.world.transcriber.audio_types == ["audio/wav", "audio/ogg"]


@pytest.mark.asyncio
async def test_speech_that_fails_to_transcribe_answers_a_gap(api: Api) -> None:
    """A stretch speech-to-text could not hear is a gap with its reason and no text."""
    call_id = (await api.join(ANN)).json()["call"]["id"]
    api.world.clock.advance(10)
    api.world.transcriber.text = None

    line = (await api.speech(call_id, ANN)).json()["line"]

    assert (line["kind"], line["reason"]) == ("gap", "not-transcribed")
    assert "text" not in line


@pytest.mark.asyncio
async def test_speech_in_which_no_words_were_heard_answers_no_line(api: Api) -> None:
    """A stretch speech-to-text heard no words in answers a null line and leaves nothing in the call."""
    call_id = (await api.join(ANN)).json()["call"]["id"]
    api.world.clock.advance(10)
    api.world.transcriber.text = ""

    response = await api.speech(call_id, ANN)

    assert response.status_code == 200
    assert response.json() == {"line": None}
    assert api.world.store.lines(call_id) == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("started_at", "audio"),
    [
        (None, None),
        ("yesterday", None),
        ("1970-01-01T00:16:47", None),
        ("1970-01-01T00:16:47Z", b"not a wav"),
    ],
    ids=["no-start", "not-a-time", "no-time-zone", "not-wav"],
)
async def test_speech_needs_a_start_with_a_time_zone_and_a_wav(
    api: Api,
    started_at: str | None,
    audio: bytes | None,
) -> None:
    """A stretch without a start, with one that names no time zone, or that is not a WAV is invalid."""
    call_id = (await api.join(ANN)).json()["call"]["id"]

    _refusal(await api.speech(call_id, ANN, audio=audio, started_at=started_at), 400, "invalid")
    assert api.world.transcriber.requests == []


@pytest.mark.asyncio
async def test_speech_must_be_multipart_with_its_audio(api: Api) -> None:
    """Speech sent as anything but multipart form data with an ``audio`` part is invalid."""
    call_id = (await api.join(ANN)).json()["call"]["id"]
    url = f"{PREFIX}/calls/{call_id}/speech"

    raw = await api.client.post(url, headers={**api.headers(ANN), "Content-Type": "audio/wav"}, content=_wav())
    no_audio = await api.client.post(url, headers=api.headers(ANN), files={"sound": ("s.wav", _wav(), "audio/wav")})
    broken = await api.client.post(
        url,
        headers={**api.headers(ANN), "Content-Type": "multipart/form-data; boundary=xyz"},
        content=b"--xyz\r\nnonsense",
    )

    for response in (raw, no_audio, broken):
        _refusal(response, 400, "invalid")
    assert api.world.transcriber.requests == []


@pytest.mark.asyncio
async def test_speech_longer_than_30_seconds_is_too_large(api: Api) -> None:
    """A WAV whose header says more than 30 seconds is refused with 413, untranscribed."""
    call_id = (await api.join(ANN)).json()["call"]["id"]

    _refusal(await api.speech(call_id, ANN, audio=_wav(31.0)), 413, "too-large")
    assert api.world.transcriber.requests == []


@pytest.mark.asyncio
async def test_too_many_stretches_say_when_to_try_again(api: Api) -> None:
    """A second stretch while the first is still at speech-to-text is refused with 429 and Retry-After."""
    call_id = (await api.join(ANN)).json()["call"]["id"]
    api.world.clock.advance(10)
    api.world.transcriber.gate = asyncio.Event()
    first = asyncio.create_task(api.speech(call_id, ANN))
    await api.world.transcriber.started.wait()

    second = await api.speech(call_id, ANN)
    api.world.transcriber.gate.set()

    _refusal(second, 429, "too-many-requests")
    assert second.headers["retry-after"] == "3"
    assert (await first).status_code == 200


async def _drive(
    path: str,
    headers: dict[str, str],
    chunks: list[bytes],
    *,
    reading: asyncio.Event | None = None,
) -> tuple[int, dict[str, Any], int, dict[str, str]]:
    """Send one POST through the API app body chunk by chunk; return its status, JSON answer, chunks read, headers.

    With ``reading``, set it once the body is first read, and never end the body: an upload still being sent.
    """
    read = 0
    sent: list[Message] = []

    async def receive() -> Message:
        nonlocal read
        if reading is not None:
            reading.set()
        if read == len(chunks):
            await asyncio.Event().wait()
        read += 1
        return {
            "type": "http.request",
            "body": chunks[read - 1],
            "more_body": reading is not None or read < len(chunks),
        }

    async def send(message: Message) -> None:
        sent.append(message)

    scope = {
        "type": "http",
        "asgi": {"version": "3.0", "spec_version": "2.3"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "server": ("mindroom.test", 80),
        "client": ("127.0.0.1", 50000),
        "root_path": "",
        "path": path,
        "raw_path": path.encode(),
        "query_string": b"",
        "headers": [(name.lower().encode(), value.encode()) for name, value in headers.items()],
    }
    async with asyncio.timeout(10):
        await main.app(scope, receive, send)
    [start, *body] = sent
    answer = json.loads(b"".join(message.get("body", b"") for message in body))
    return start["status"], answer, read, {name.decode(): value.decode() for name, value in start["headers"]}


@pytest.mark.asyncio
async def test_speech_too_large_is_refused_before_its_body_is_read(api: Api) -> None:
    """A declared length over the limit is refused unread; an undeclared one stops being read once it is over."""
    call_id = (await api.join(ANN)).json()["call"]["id"]
    path = f"{PREFIX}/calls/{call_id}/speech"
    headers = {**api.headers(ANN), "Content-Type": "multipart/form-data; boundary=xyz"}
    chunk = b"x" * 65_536

    declared = await _drive(path, {**headers, "Content-Length": "2000000"}, [chunk] * 31)
    undeclared = await _drive(path, headers, [chunk] * 48)

    assert declared[:2] == (413, {"error": declared[1]["error"], "code": "too-large"})
    assert declared[2] == 0
    assert undeclared[:2] == (413, {"error": undeclared[1]["error"], "code": "too-large"})
    assert undeclared[2] * len(chunk) <= routes._MAX_SPEECH_BODY_BYTES + len(chunk)
    assert api.world.transcriber.requests == []


@pytest.mark.asyncio
async def test_speech_from_outside_the_call_or_with_a_stretch_in_flight_is_refused_before_its_body_is_read(
    api: Api,
) -> None:
    """Who sends a stretch is checked before its audio is read: 404 outside the call's room, 429 with one in flight."""
    call_id = (await api.join(ANN)).json()["call"]["id"]
    api.world.clock.advance(10)
    path = f"{PREFIX}/calls/{call_id}/speech"
    form = {"Content-Type": "multipart/form-data; boundary=xyz"}
    chunks = [b"x" * 65_536] * 4

    outsider = await _drive(path, {**api.headers(OUTSIDER), **form}, chunks)
    unknown = await _drive(f"{PREFIX}/calls/unknown/speech", {**api.headers(ANN), **form}, chunks)
    api.world.transcriber.gate = asyncio.Event()
    first = asyncio.create_task(api.speech(call_id, ANN))
    await api.world.transcriber.started.wait()
    in_flight = await _drive(path, {**api.headers(ANN), **form}, chunks)
    api.world.transcriber.gate.set()

    assert (outsider[0], outsider[1]["code"], outsider[2]) == (404, "not-found", 0)
    assert (unknown[0], unknown[1]["code"], unknown[2]) == (404, "not-found", 0)
    assert (in_flight[0], in_flight[1]["code"], in_flight[2]) == (429, "too-many-requests", 0)
    assert (await first).status_code == 200
    assert len(api.world.transcriber.requests) == 1


@pytest.mark.asyncio
async def test_a_second_upload_at_once_or_one_from_a_member_not_in_the_call_is_refused_before_its_body_is_read(
    api: Api,
) -> None:
    """One upload at a time per person, from someone in the call: a second is 429 and a member not in the call 403.

    An upload still being sent holds its slot however long it takes.
    """
    call_id = (await api.join(ANN)).json()["call"]["id"]
    api.world.clock.advance(10)
    path = f"{PREFIX}/calls/{call_id}/speech"
    form = {"Content-Type": "multipart/form-data; boundary=xyz"}
    chunks = [b"x" * 65_536] * 4
    reading = asyncio.Event()
    first = asyncio.create_task(_drive(path, {**api.headers(ANN), **form}, chunks[:1], reading=reading))
    await reading.wait()

    second = await _drive(path, {**api.headers(ANN), **form}, chunks)
    member = await _drive(path, {**api.headers(CAROL), **form}, chunks)
    api.world.clock.advance(30)
    later = await _drive(path, {**api.headers(ANN), **form}, chunks)
    first.cancel()
    await asyncio.gather(first, return_exceptions=True)

    assert (second[0], second[1]["code"], second[2], second[3]["retry-after"]) == (429, "too-many-requests", 0, "3")
    assert (member[0], member[1]["code"], member[2]) == (403, "forbidden", 0)
    assert (later[0], later[1]["code"], later[2]) == (429, "too-many-requests", 0)
    assert (await api.speech(call_id, ANN)).status_code == 200
    assert len(api.world.transcriber.requests) == 1


@pytest.mark.asyncio
async def test_a_slow_transcription_holds_the_upload_slot_no_longer_than_chat_waits(api: Api) -> None:
    """Chat gives up on an upload after 30 seconds and sends its next stretch: 25 seconds on, that one is taken.

    Both stretches are transcribed into lines, the slow one once speech-to-text answers.
    """
    call_id = (await api.join(ANN)).json()["call"]["id"]
    api.world.clock.advance(10)
    api.world.transcriber.gate = asyncio.Event()
    first = asyncio.create_task(api.speech(call_id, ANN))
    await api.world.transcriber.started.wait()

    api.world.clock.advance(24)
    refused = await api.speech(call_id, ANN)
    api.world.clock.advance(1)
    api.world.transcriber.started.clear()
    second = asyncio.create_task(api.speech(call_id, ANN))
    started = asyncio.create_task(api.world.transcriber.started.wait())
    await asyncio.wait({second, started}, return_when=asyncio.FIRST_COMPLETED)
    started.cancel()
    api.world.transcriber.gate.set()
    answers = await asyncio.gather(first, second)

    _refusal(refused, 429, "too-many-requests")
    assert [answer.status_code for answer in answers] == [200, 200]
    assert [answer.json()["line"]["text"] for answer in answers] == ["Hello there", "Hello there"]


@pytest.mark.asyncio
async def test_speech_is_never_written_to_disk(api: Api, monkeypatch: pytest.MonkeyPatch) -> None:
    """The audio goes from the request to speech-to-text in memory: no temporary file, spooled or not, is made."""
    call_id = (await api.join(ANN)).json()["call"]["id"]
    api.world.clock.advance(10)

    def no_files(*_args: object, **_kwargs: object) -> None:
        msg = "speech must not be written to a file"
        raise AssertionError(msg)

    for name in ("SpooledTemporaryFile", "TemporaryFile", "NamedTemporaryFile", "mkstemp", "mkdtemp"):
        monkeypatch.setattr(tempfile, name, no_files)
    monkeypatch.setattr(starlette.formparsers, "SpooledTemporaryFile", no_files)

    response = await api.speech(call_id, ANN)

    assert response.status_code == 200, response.text
    assert response.json()["line"]["kind"] == "speech"


# The live call


@pytest.mark.asyncio
async def test_the_live_call_has_its_lines_and_names(api: Api) -> None:
    """A member reads the call, its lines and everyone's names; with no call, nothing."""
    empty = await api.live(ANN)
    call_id = (await api.join(ANN)).json()["call"]["id"]
    api.world.clock.advance(10)
    line = (await api.speech(call_id, ANN)).json()["line"]

    live = await api.live(BOB)
    outsider = await api.live(OUTSIDER)

    assert empty.json() == {"call": None, "lines": [], "names": {}}
    assert live.headers["cache-control"] == "no-store"
    body = live.json()
    assert body["call"]["id"] == call_id
    assert body["lines"] == [line]
    assert body["names"] == {ANN: "Ann"}
    _refusal(outsider, 404, "not-found")


@pytest.mark.asyncio
async def test_polling_after_a_line_answers_only_the_lines_added_since(api: Api) -> None:
    """``after`` names the last line the app has; the answer has the call and only what was added after it."""
    call_id = (await api.join(ANN)).json()["call"]["id"]
    api.world.clock.advance(10)
    first = (await api.speech(call_id, ANN)).json()["line"]

    nothing_new = (await api.live(BOB, after=first["id"])).json()
    second = (await api.speech(call_id, ANN)).json()["line"]
    await api.pause(call_id, ANN, paused=True)
    polled = (await api.live(BOB, after=first["id"])).json()

    assert (nothing_new["call"]["id"], nothing_new["lines"]) == (call_id, [])
    assert polled["lines"] == [second]
    assert polled["call"]["pausedBy"] == ANN
    assert polled["names"] == {ANN: "Ann"}


@pytest.mark.asyncio
@pytest.mark.parametrize("enabled", [True, False])
async def test_an_agent_call_reads_as_the_rooms_live_call_with_call_transcripts_on_or_off(
    api: Api,
    *,
    enabled: bool,
) -> None:
    """Chat polls an agent call as it polls a call between people, the same JSON, whether call transcripts are on."""
    api.enabled = enabled
    spoken = ((ANN, "Book the train", START + 5), (AGENT, "Booked", START + 9))
    api.agent_room = AgentCallRoom(room_id=ROOM, room=FakeRoom(), call=FakeAgentCall(spoken=spoken))

    response = await api.live(ANN)
    newer = await api.live(ANN, after="agentcall:1")

    assert response.status_code == 200, response.text
    assert response.json() == {
        "call": {
            "id": "agentcall",
            "roomId": ROOM,
            "rowEventId": None,
            "startedAt": "1970-01-01T00:16:40.000Z",
            "endedAt": None,
            "members": [ANN, AGENT],
            "pausedBy": None,
        },
        "lines": [
            {
                "id": "agentcall:1",
                "callId": "agentcall",
                "userId": ANN,
                "saidAt": "1970-01-01T00:16:45.000Z",
                "seconds": 0.0,
                "kind": "speech",
                "text": "Book the train",
            },
            {
                "id": "agentcall:2",
                "callId": "agentcall",
                "userId": AGENT,
                "saidAt": "1970-01-01T00:16:49.000Z",
                "seconds": 0.0,
                "kind": "speech",
                "text": "Booked",
            },
        ],
        "names": {ANN: "Ann", AGENT: "Helper"},
    }
    assert [line["id"] for line in newer.json()["lines"]] == ["agentcall:2"]


@pytest.mark.asyncio
async def test_with_call_transcripts_off_an_agents_room_answers_its_members_only_once_signed_in(api: Api) -> None:
    """Off, an agent's room needs a session, refuses outsiders as on, and reads as having no call between its calls."""
    api.enabled = False
    api.agent_room = AgentCallRoom(room_id=ROOM, room=FakeRoom(), call=None)

    anonymous = await api.client.get(f"{PREFIX}/rooms/{quote(ROOM)}/call", headers={"Origin": CHAT})
    outsider = await api.live(OUTSIDER)
    member = await api.live(ANN)

    assert anonymous.status_code == 401
    _refusal(outsider, 404, "not-found")
    assert member.json() == {"call": None, "lines": [], "names": {}}


async def _post_external(
    api: Api,
    user_id: str,
    app: str = "Meetings",
    *,
    room_id: str = ROOM,
    call_id: str | None = None,
    personal_only: bool = False,
) -> httpx.Response:
    body: dict[str, str | bool] = {"source": "external", "appName": app}
    if personal_only:
        body["personalOnly"] = True
    if call_id is not None:
        body["callId"] = call_id
    return await api.client.post(
        f"{PREFIX}/rooms/{quote(room_id)}/call",
        headers=api.headers(user_id),
        json=body,
    )


@pytest.mark.asyncio
async def test_opus_capability_does_not_change_destination(api: Api) -> None:
    """External clients negotiate at start and renewal, never during destination preflight."""
    api.world.config.calls.transcripts.ogg_opus_uploads = True
    preflight = await api.client.get(f"{PREFIX}/destination", headers=api.headers(ANN), params={"roomId": ROOM})
    assert preflight.json() == {"id": ROOM, "label": ROOM, "isPersonalAssistant": False}
    started = (await _post_external(api, ANN)).json()
    assert started["acceptedAudioTypes"] == ["audio/wav", "audio/ogg"]
    heartbeat = (await _post_external(api, ANN, call_id=started["call"]["id"])).json()
    assert heartbeat["acceptedAudioTypes"] == ["audio/wav", "audio/ogg"]


@pytest.mark.asyncio
async def test_agent_only_polls_the_agent_instead_of_the_simultaneous_external_capture(api: Api) -> None:
    """Agent-only reads keep their own membership, caller privacy and cursor, without falling back to capture."""
    external_id = (await _post_external(api, ANN)).json()["call"]["id"]
    spoken = ((ANN, "Book the train", START + 5), (AGENT, "Booked", START + 9))
    agent_view = FakeRoom(members={ANN, BOB})
    api.agent_room = AgentCallRoom(room_id=ROOM, room=agent_view, call=FakeAgentCall(spoken=spoken))

    assert (await api.live(ANN)).json()["call"]["id"] == external_id
    api.world.room.readable = False  # The agent reads through its own room view.
    response = await api.live(ANN, agent_only=True, after="agentcall:1")
    assert response.status_code == 200, response.text
    agent = response.json()
    assert agent["call"]["id"] == "agentcall"
    assert [line["text"] for line in agent["lines"]] == ["Booked"]
    empty = {"call": None, "lines": [], "names": {}}
    assert (await api.live(BOB, agent_only=True)).json() == empty
    _refusal(await api.live(CAROL, agent_only=True), 404, "not-found")
    anonymous = await api.client.get(f"{PREFIX}/rooms/{quote(ROOM)}/call?agentOnly=true", headers={"Origin": CHAT})
    assert anonymous.status_code == 401

    api.agent_room = AgentCallRoom(room_id=ROOM, room=agent_view, call=None)
    assert (await api.live(ANN, agent_only=True)).json() == empty
    api.agent_room = None
    _refusal(await api.live(ANN, agent_only=True), 404, "not-found")
    await api.world.settled()


@pytest.mark.asyncio
@pytest.mark.parametrize("during_upload", [False, True])
async def test_private_invite_blocks_audio_without_waiting_for_a_poll(api: Api, during_upload: bool) -> None:
    """A changed pair blocks starting the form, or STT when it changed during the form."""
    world = api.world
    world.room.members = {ANN, AGENT}
    call_id = (await _post_external(api, ANN, personal_only=True)).json()["call"]["id"]
    world.clock.advance(5)
    assert (await api.speech(call_id, ANN)).status_code == 200
    await world.settled()

    path = f"{PREFIX}/calls/{call_id}/speech"
    form = api.client.build_request(
        "POST",
        path,
        data={"startedAt": "1970-01-01T00:16:45Z"},
        files={"audio": ("speech.wav", _wav(), "audio/wav")},
    )
    read = False

    async def body() -> AsyncIterator[bytes]:
        nonlocal read
        read = True
        world.room.pending_invite = True
        yield form.read()

    if not during_upload:
        world.room.pending_invite = True
    response = await api.client.post(
        path,
        content=body(),
        headers={**api.headers(ANN), "Content-Type": form.headers["Content-Type"]},
    )

    _refusal(response, 403, "forbidden")
    assert read is during_upload
    assert world.transcriber.requests == [(call_id, ANN, 2.0)]
    assert world.store.lines(call_id) == []
    assert world.store.live_call(ROOM) is None


@pytest.mark.asyncio
@pytest.mark.parametrize("personal_only", [True, False])
async def test_external_consent_controls_live_and_delivery_after_a_guest_joins(api: Api, personal_only: bool) -> None:
    """Only a personal capture stops at a changed audience; explicit sharing still reaches the selected room."""
    world = api.world
    world.room.members = {ANN, AGENT}
    first = await _post_external(api, ANN, personal_only=personal_only)
    assert first.status_code == 200, first.text
    call_id = first.json()["call"]["id"]
    world.clock.advance(5)
    assert (await api.speech(call_id, ANN)).status_code == 200
    assert (await api.live(ANN)).json()["lines"]
    world.room.members.add(BOB)
    guest = await api.live(BOB)
    heartbeat = await _post_external(api, ANN, call_id=call_id)
    if personal_only:
        _refusal(guest, 404, "not-found")
        _refusal(await api.client.post(f"{PREFIX}/calls/{call_id}/leave", headers=api.headers(BOB)), 404, "not-found")
        _refusal(heartbeat, 403, "forbidden")
        assert (await api.live(ANN)).json()["lines"] == []
        world.room.members.remove(BOB)  # An observed loss cannot be reversed to post earlier speech.
    else:
        assert guest.json()["lines"]
        assert heartbeat.json()["call"]["id"] == call_id
        await world.service.leave(call_id, ANN)
    world.clock.advance(31)
    await world.tick()
    assert [message.call_id for message in world.room.transcripts] == ([] if personal_only else [call_id])
    assert world.store.lines(call_id) == []


@pytest.mark.asyncio
@pytest.mark.parametrize("departure", [False, True], ids=["revoked-capture", "departed-viewer"])
async def test_live_response_discards_lines_after_access_changes_during_names(api: Api, *, departure: bool) -> None:
    """A shared poll cannot release speech after its viewer leaves or its recorder loses posting power."""
    world = api.world
    call_id = (await _post_external(api, ANN)).json()["call"]["id"]
    world.transcriber.text = "Already read from the store"
    assert (await api.speech(call_id, ANN)).status_code == 200
    await world.settled()
    names_gate = world.room.names_gate = asyncio.Event()
    pending = asyncio.create_task(api.live(BOB))
    try:
        async with asyncio.timeout(5):
            await world.room.names_started.wait()
            if departure:
                world.room.members.remove(BOB)
            else:
                world.room.posters.remove(ANN)
                _refusal(await _post_external(api, ANN, call_id=call_id), 403, "forbidden")
                world.room.posters.add(ANN)
    finally:
        names_gate.set()
        response = await pending

    _refusal(response, 404, "not-found")
    assert "Already read from the store" not in response.text
    assert bool(world.store.lines(call_id)) is departure
    if departure:
        assert (await _post_external(api, ANN, call_id=call_id)).json()["call"]["id"] == call_id


@pytest.mark.asyncio
async def test_personal_recorder_cannot_read_when_the_pair_is_unverified(api: Api) -> None:
    """An outage hides live text but only a verified change discards it."""
    room = api.world.room
    room.members = {ANN, AGENT}
    first = await _post_external(api, ANN, personal_only=True)
    assert first.status_code == 200
    call_id = first.json()["call"]["id"]
    api.world.clock.advance(5)
    assert (await api.speech(call_id, ANN)).status_code == 200

    room.readable = False
    _refusal(await api.live(ANN), 503, "unavailable")
    assert api.world.store.lines(call_id)
    room.readable = True
    room.members.remove(AGENT)
    _refusal(await api.live(ANN), 403, "forbidden")
    assert api.world.store.lines(call_id) == []
    await api.world.settled()


@pytest.mark.asyncio
async def test_personal_admission_requires_authoritative_room(api: Api) -> None:
    """Asking for personal consent in an ordinary room never starts a generic capture instead."""
    _refusal(await _post_external(api, ANN, personal_only=True), 403, "forbidden")
    assert api.world.store.live_call(ROOM) is None


@pytest.mark.asyncio
async def test_external_call_heartbeat_conflict_and_expiry(api: Api) -> None:
    """A new capture is busy even for the same user; its first call ID is needed to check in."""
    first = await _post_external(api, ANN, "\t@ @Meeting\n App\x00\u202e " + "x" * 64)
    assert first.status_code == 200, first.text
    call = first.json()["call"]
    assert (call["source"], call["appName"], call["members"]) == ("external", ("Meeting App " + "x" * 64)[:64], [ANN])

    api.world.clock.advance(30)
    heartbeat = (await _post_external(api, ANN, "Changed", call_id=call["id"])).json()["call"]
    assert (heartbeat["id"], heartbeat["appName"]) == (call["id"], call["appName"])
    api.world.clock.advance(55)
    _refusal(await _post_external(api, ANN, "Another meeting"), 409, "call-in-progress")
    _refusal(await api.join(ANN), 409, "call-in-progress")
    _refusal(await _post_external(api, BOB), 409, "call-in-progress")
    _refusal(await _post_external(api, OUTSIDER), 404, "not-found")
    _refusal(await _post_external(api, BOB, call_id=call["id"]), 404, "not-found")
    assert (await api.live(BOB)).json()["call"]["members"] == [ANN]

    api.world.clock.advance(6)
    native = (await api.join(BOB)).json()["call"]
    assert native["id"] != call["id"]
    assert "source" not in native
    assert "appName" not in native
    _refusal(await _post_external(api, BOB), 409, "call-in-progress")
    _refusal(await _post_external(api, BOB, call_id=native["id"]), 404, "not-found")
    ended = api.world.store.call(call["id"])
    assert ended is not None
    assert ended.ended_at == START + 35
    await api.world.settled()


@pytest.mark.asyncio
async def test_expired_external_heartbeat_cannot_start_or_renew_a_new_call(api: Api) -> None:
    """A delayed heartbeat cannot open a phantom call or keep the next meeting alive."""
    first_id = (await _post_external(api, ANN)).json()["call"]["id"]
    api.world.clock.advance(61)
    _refusal(await _post_external(api, ANN, call_id=first_id), 404, "not-found")
    assert [call.id for call in api.world.store.calls()] == [first_id]

    fresh_id = (await _post_external(api, ANN)).json()["call"]["id"]
    assert fresh_id != first_id
    api.world.clock.advance(55)
    _refusal(await _post_external(api, ANN, call_id=first_id), 404, "not-found")
    _refusal(await _post_external(api, ANN, room_id="!other:example.org", call_id=fresh_id), 404, "not-found")
    api.world.room.members.remove(ANN)
    _refusal(await _post_external(api, ANN, call_id=fresh_id), 404, "not-found")

    api.world.clock.advance(6)
    await api.world.tick()
    assert (await api.live(BOB)).json()["call"] is None
    assert [call.id for call in api.world.store.calls()] == [first_id, fresh_id]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("body", "status", "code"),
    [
        (b'{"source":"invalid"}', 400, "invalid"),
        (b'{"appName":null}', 400, "invalid"),
        (b'{"source":"external","appName":1}', 400, "invalid"),
        (b'{"personalOnly":true}', 400, "invalid"),
        (b'{"source":"external","personalOnly":"true"}', 400, "invalid"),
        (b'{"source":"external","callId":"abc","personalOnly":false}', 400, "invalid"),
        (b'{"source":"external","callId":null}', 400, "invalid"),
        (b'{"source":"external","callId":1}', 400, "invalid"),
        (b'{"source":"external","callId":""}', 400, "invalid"),
        (b'{"source":"external","callId":" "}', 400, "invalid"),
        (b'{"source":"external","call_id":"abc"}', 400, "invalid"),
        (b'{"source":"native","callId":"abc"}', 400, "invalid"),
        (b'{"callId":"abc"}', 400, "invalid"),
        (b"null", 400, "invalid"),
        (b" " * 1025, 413, "too-large"),
    ],
)
async def test_external_join_options_are_bounded_and_strict(api: Api, body: bytes, status: int, code: str) -> None:
    """Invalid join metadata never creates a call."""
    response = await api.client.post(f"{PREFIX}/rooms/{quote(ROOM)}/call", headers=api.headers(ANN), content=body)
    _refusal(response, status, code)
    assert api.world.store.live_call(ROOM) is None


@pytest.mark.asyncio
async def test_external_uploads_have_separate_slots_and_cannot_impersonate(api: Api) -> None:
    """The two roles overlap at STT, each slot stays single, and role is not user identity."""
    call_id = (await _post_external(api, ANN)).json()["call"]["id"]
    api.world.clock.advance(10)
    transcriber = api.world.transcriber
    transcriber.gate = asyncio.Event()
    uploads = [
        asyncio.create_task(
            api.client.post(
                f"{PREFIX}/calls/{call_id}/speech",
                headers=api.headers(ANN),
                data={"source": "self", "startedAt": "1970-01-01T00:16:45Z", "userId": BOB, "remoteSpeaker": "1"},
                files={"audio": ("speech.wav", _wav(), "audio/wav")},
            ),
        ),
    ]
    try:
        async with asyncio.timeout(5):
            await transcriber.started.wait()
            transcriber.started.clear()
            uploads.append(
                asyncio.create_task(
                    api.client.post(
                        f"{PREFIX}/calls/{call_id}/speech",
                        headers=api.headers(ANN),
                        data={
                            "source": "remote",
                            "startedAt": "1970-01-01T00:16:47Z",
                            "userId": BOB,
                            "displayName": "Bob",
                            "remoteSpeaker": "16",
                            "remote_speaker": "16",
                        },
                        files={"audio": ("speech.wav", _wav(), "audio/wav")},
                    ),
                ),
            )
            await transcriber.started.wait()
            for source in ("self", "remote"):
                _refusal(await api.speech(call_id, ANN, source=source), 429, "too-many-requests")
    finally:
        transcriber.gate.set()
        responses = await asyncio.gather(*uploads)

    local, remote = responses
    assert (local.status_code, remote.status_code) == (200, 200)
    ours, theirs = local.json()["line"], remote.json()["line"]
    assert "speaker" not in ours
    assert "remoteSpeaker" not in ours
    assert theirs["speaker"] == "others"
    assert "remoteSpeaker" not in theirs
    assert [ours["userId"], theirs["userId"]] == [ANN, ANN]
    assert (await api.live(BOB)).json()["names"] == {ANN: "Ann"}
    assert {line["id"] for line in (await api.live(BOB)).json()["lines"]} == {ours["id"], theirs["id"]}
    assert transcriber.requests == [(call_id, ANN, 2.0), (call_id, ANN, 2.0)]


@pytest.mark.asyncio
async def test_segmented_upload_acknowledges_first_row_and_polls_the_rest(api: Api) -> None:
    """Cursors follow insertion order, while final turns follow speech order and gaps break speaker runs."""
    call_id = (await _post_external(api, ANN)).json()["call"]["id"]
    world = api.world
    world.clock.advance(30)
    world.transcriber.text = "First. Second. Third."
    world.transcriber.segments = (
        SpeechSegment(250, 750, "First.", 1),
        SpeechSegment(750, 1000, "Second.", 2),
        SpeechSegment(1000, 1750, "Third.", 1),
    )
    response = await api.speech(call_id, ANN, source="remote", started_at="1970-01-01T00:16:54Z")
    assert response.status_code == 200, response.text
    first = response.json()["line"]
    second, third = (await api.live(BOB, after=first["id"])).json()["lines"]
    assert len({line["id"] for line in (first, second, third)}) == 3
    assert [(line["text"], line["remoteSpeaker"], line["seconds"]) for line in (first, second, third)] == [
        ("First.", 1, 0.5),
        ("Second.", 2, 0.25),
        ("Third.", 1, 0.75),
    ]
    assert first["saidAt"] == "1970-01-01T00:16:54.250Z"
    assert (first["userId"], first["speaker"]) == (ANN, "others")  # An older reader still sees Others.

    world.transcriber.text = "Local."
    world.transcriber.segments = (SpeechSegment(500, 1500, "Local.", 16),)
    local = (await api.speech(call_id, ANN, source="self", started_at="1970-01-01T00:16:49Z")).json()["line"]
    assert "remoteSpeaker" not in local
    assert "speaker" not in local
    assert local["seconds"] == 2.0
    assert (await api.live(BOB, after=third["id"])).json()["lines"] == [local]

    world.transcriber.segments = (SpeechSegment(0, 1000, "More.", 1),)
    for start, text in [("57", "More."), ("59", None)]:
        world.transcriber.text = text
        line = (await api.speech(call_id, ANN, source="remote", started_at=f"1970-01-01T00:16:{start}Z")).json()["line"]
        if text is None:
            assert line["kind"] == "gap"
            assert "remoteSpeaker" not in line
    world.transcriber.text = "More."
    await api.speech(call_id, ANN, source="remote", started_at="1970-01-01T00:17:01Z")
    await world.service.leave(call_id, ANN)
    await world.settled()
    world.clock.advance(30)
    await world.tick()

    [transcript] = world.notes.transcripts
    assert [(turn.text, turn.remote_speaker, turn.offset_seconds) for turn in transcript.turns] == [
        ("Local.", None, 4),
        ("First.", 1, 9),
        ("Second.", 2, 9),
        ("Third. More.", 1, 10),
        ("More.", 1, 16),
    ]


@pytest.mark.asyncio
async def test_external_speech_pause_resume_and_end(api: Api) -> None:
    """Only the recorder controls capture; paused audio never reaches STT, even after resuming."""
    api.world.notes.markdown = None
    call_id = (await _post_external(api, ANN, "")).json()["call"]["id"]
    path = f"{PREFIX}/calls/{call_id}/leave"
    api.world.clock.advance(10)
    _refusal(await api.pause(call_id, BOB, paused=True), 403, "forbidden")
    _refusal(await api.speech(call_id, BOB, source="remote"), 403, "forbidden")
    assert (await api.client.post(path, headers=api.headers(BOB))).json() == {}
    _refusal(await api.speech(call_id, ANN, source="@bob:example.org"), 400, "invalid")
    assert (await api.pause(call_id, ANN, paused=True)).json()["call"]["pausedBy"] == ANN
    api.world.clock.advance(4)
    paused_at = "1970-01-01T00:16:56Z"
    _refusal(await api.speech(call_id, ANN, source="remote", started_at=paused_at), 409, "paused")
    assert (await api.pause(call_id, ANN, paused=False)).json()["call"]["pausedBy"] is None
    api.world.clock.advance(10)
    _refusal(await api.speech(call_id, ANN, source="remote", started_at=paused_at), 409, "paused")
    assert api.world.transcriber.requests == []

    api.world.transcriber.text = None
    gap = (await api.speech(call_id, ANN, source="remote", started_at="1970-01-01T00:17:01Z")).json()["line"]
    assert (gap["reason"], gap["speaker"], gap["userId"]) == ("not-transcribed", "others", ANN)
    assert (await api.live(ANN)).json()["call"]["appName"] is None
    assert (await api.client.post(path, headers=api.headers(ANN))).json() == {}
    assert (await api.live(ANN)).json()["call"] is None
    api.world.clock.advance(2)
    api.world.transcriber.text = "Agreed"
    late = await api.speech(call_id, ANN, source="remote", started_at="1970-01-01T00:17:02Z")
    assert late.json()["line"]["speaker"] == "others"
    api.world.clock.advance(28)
    _refusal(await api.speech(call_id, ANN, source="remote"), 403, "forbidden")
    await api.world.service.tick()
    await api.world.settled()
    [message] = api.world.room.transcripts
    assert message.body == "External call · 1 min"
    assert [turn.speaker for turn in message.transcript.turns] == ["others"]
    assert api.world.room.row_edits[-1].transcript_event_id == "$transcript-1"
    native_id = (await api.join(ANN)).json()["call"]["id"]
    _refusal(await api.speech(native_id, ANN, source="remote"), 400, "invalid")
    await api.world.settled()


@pytest.mark.asyncio
@pytest.mark.parametrize("source", ["self", "remote"])
@pytest.mark.parametrize(
    ("offset", "seconds", "overlaps"),
    [
        (20, 2, False),
        (28, 2, False),
        (29, 2, True),
        (32, 1, True),
        (39, 2, True),
        (40, 2, False),
        (26, 3.9, False),  # The Ogg clip ends just before the pause.
        (27, 3.9, True),  # A 2-second clip would fit; this Ogg clip crosses the boundary.
    ],
)
async def test_external_pause_admission_uses_the_audio_interval(
    api: Api,
    source: str,
    offset: int,
    seconds: float,
    *,
    overlaps: bool,
) -> None:
    """Both external roles use the validated audio interval, not the late HTTP arrival time."""
    ogg = seconds == 3.9
    api.world.config.calls.transcripts.ogg_opus_uploads = ogg
    call_id = (await _post_external(api, ANN)).json()["call"]["id"]
    capture_start = api.world.clock.now + offset
    api.world.clock.advance(30)
    assert (await api.pause(call_id, ANN, paused=True)).status_code == 200
    api.world.clock.advance(10)
    assert (await api.pause(call_id, ANN, paused=False)).status_code == 200
    api.world.clock.advance(5)

    mime_type = "audio/ogg" if ogg else "audio/wav"
    response = await api.speech(
        call_id,
        ANN,
        audio=SPEECH_OGG.read_bytes() if ogg else _wav(seconds),
        started_at=datetime.fromtimestamp(capture_start, UTC).isoformat(),
        source=source,
        mime_type=mime_type,
    )

    if overlaps:
        _refusal(response, 409, "paused")
        assert api.world.transcriber.requests == []
    else:
        assert response.status_code == 200, response.text
        line = response.json()["line"]
        assert datetime.fromisoformat(line["saidAt"]).timestamp() == capture_start
        assert (line["kind"], line["seconds"]) == ("speech", seconds)
        assert api.world.transcriber.requests == [(call_id, ANN, seconds)]
        assert api.world.transcriber.audio_types == [mime_type]


@pytest.mark.asyncio
async def test_external_call_groups_chronological_turns_for_notes(api: Api) -> None:
    """The two streams can arrive out of order but grouped notes preserve roles, time and identity."""
    call_id = (await _post_external(api, ANN)).json()["call"]["id"]
    api.world.clock.advance(20)
    for second, source, text in [
        ("54", "remote", "I will book it."),
        ("49", "self", "We need a room."),
        ("57", "remote", "By Friday."),
        ("59", "self", "Thanks."),
    ]:
        api.world.transcriber.text = text
        answer = await api.speech(call_id, ANN, source=source, started_at=f"1970-01-01T00:16:{second}Z")
        assert answer.status_code == 200, answer.text
    await api.client.post(f"{PREFIX}/calls/{call_id}/leave", headers=api.headers(ANN))
    await api.world.settled()
    api.world.clock.advance(30)
    await api.world.tick()

    [transcript] = api.world.notes.transcripts
    assert [(turn.sender, turn.speaker, turn.offset_seconds) for turn in transcript.turns] == [
        (ANN, "self", 4),
        (ANN, "others", 9),
        (ANN, "self", 14),
    ]
    assert "Ann: We need a room.\nOthers: I will book it. By Friday.\nAnn: Thanks." in _prompt(transcript)
    assert '"Others" is unidentified remote audio, not the recorder.' in _prompt(transcript)
    assert [row.body for row in api.world.room.row_edits] == ["Call in Meetings · 1 min"] * 2
