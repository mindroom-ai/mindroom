"""Exercise Live signaling and media with real, synthetic, loopback-only peers."""

from __future__ import annotations

import asyncio
import json
import socket
import time
from itertools import product
from typing import TYPE_CHECKING, Any
from unittest.mock import AsyncMock, Mock

import pytest
import pytest_asyncio

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Callable

    from aiortc import MediaStreamTrack, RTCDataChannel
    from livekit.agents import ErrorEvent
    from livekit.agents.voice import SpeechHandle
    from numpy.typing import ArrayLike

    from mindroom.matrix_rtc.live_webrtc import LiveWebRTCSession

pytest.importorskip("aiortc")
pytest.importorskip("livekit.agents")

import aioice.ice
import av
import numpy as np
from aiohttp import web
from aiortc import (
    AudioStreamTrack,
    RTCBundlePolicy,
    RTCConfiguration,
    RTCPeerConnection,
    RTCSessionDescription,
)
from livekit import rtc
from livekit.agents import Agent, AgentSession, llm

from mindroom.matrix_rtc import live_webrtc
from mindroom.matrix_rtc.audio_child import _AudioChild
from mindroom.matrix_rtc.audio_process import ProcessLiveVoiceBridge
from mindroom.matrix_rtc.audio_protocol import encode_frame, read_frame
from mindroom.matrix_rtc.call_manager import _live_transcript_hooks, _LogicalCallState
from mindroom.matrix_rtc.live_voice_agent import LiveVoiceBridge, _build_live_agent, _LiveDelegationRunner
from mindroom.matrix_rtc.live_webrtc import LiveWebRTCModel
from mindroom.matrix_rtc.transcript import CallTranscript
from mindroom.matrix_rtc.voice_agent import CallAgentResponse, CallVoiceAgentOptions, LiveVoiceAgentOptions

pytestmark = pytest.mark.asyncio

_ID = "live_synthetic"


async def test_acknowledgment_composes_complete_atoms() -> None:
    """Every ordered pair of closed acknowledgment phrases matches, but substantive speech does not."""
    phrases = [
        "yes",
        "yeah",
        "yep",
        "sure",
        "ok",
        "okay",
        "right",
        "no",
        "go ahead",
        "do it",
        "do that",
        "please",
        "please do",
        "please do it",
        "please do that",
        "that's it",
        "that's right",
        "that's the window",
        "thank you",
        "thanks",
    ]
    match = live_webrtc._ACKNOWLEDGMENT.fullmatch
    pairs = (f"{first} {second}" for first, second in product(phrases, repeat=2))
    assert not [pair for pair in pairs if not match(pair)]
    assert match("that's the window right " * 30 + "thanks")
    for utterance in ("okay please go ahead and send it", "go aheadplease", "please don't"):
        assert not match(utterance), utterance


def _pcm(frequency: int, rate: int) -> bytes:
    return (10_000 * np.sin(2 * np.pi * frequency * np.arange(rate // 50) / rate)).astype("int16").tobytes()


class _Tone(AudioStreamTrack):
    async def recv(self) -> av.AudioFrame:
        frame = await super().recv()
        frame.planes[0].update(_pcm(1000, 8000))
        return frame


class _Provider:
    def __init__(self) -> None:
        self.peer = RTCPeerConnection(RTCConfiguration(iceServers=[], bundlePolicy=RTCBundlePolicy.MAX_BUNDLE))
        self.tracks: dict[str, MediaStreamTrack] = {}
        self.peer.on("track", lambda track: self.tracks.update({track.kind: track}))
        self.peer.addTrack(_Tone())
        self.peer.on("datachannel", self._register)
        self.channel: RTCDataChannel | None = None
        self.opened = asyncio.Event()
        self.commands: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        self.offer_seen = False
        self.reject_video = False
        self.confirm_close = True

    def _register(self, channel: RTCDataChannel) -> None:
        assert channel.label == "oai-events"
        self.channel = channel
        channel.on("message", self._receive)
        self.opened.set()

    def _receive(self, data: str) -> None:
        event = json.loads(data)
        self.commands.put_nowait(event)
        if event["type"] == "session.close" and self.confirm_close:
            self.send("session.closed", reason="close_requested", usage={"seconds": 4})

    def send(self, kind: str, **fields: object) -> None:
        assert self.channel is not None
        self.channel.send(json.dumps({"type": kind, "event_id": f"server_{kind}", **fields}))

    async def offer(self, request: web.Request) -> web.Response:
        self.offer_seen = True
        assert request.headers["Authorization"] == "Bearer synthetic"
        data = await request.json()
        assert data["session"] == {
            "model": "gpt-live-1.2",
            "instructions": "Synthetic instructions",
            "audio": {"output": {"voice": "marin"}},
            "delegation": {"type": "client", "acknowledgement_delay_ms": 800},
            "store": False,
        }
        assert data["transport"]["type"] == "webrtc"
        sdp = data["transport"]["sdp"]
        candidates = [line.split() for line in sdp.splitlines() if line.startswith("a=candidate:")]
        assert candidates
        assert all(c[4] == "127.0.0.1" and c[6:8] == ["typ", "host"] for c in candidates)
        await self.peer.setRemoteDescription(RTCSessionDescription(sdp, "offer"))
        await self.peer.setLocalDescription(await self.peer.createAnswer())
        answer = self.peer.localDescription.sdp
        if self.reject_video:
            # Keep recvonly/H264 attributes to distinguish explicit port rejection from a codec mismatch.
            answer = "\r\n".join(
                " ".join(["m=video", "0", *line.split()[2:]]) if line.startswith("m=video ") else line
                for line in answer.split("\r\n")
            )
        return web.json_response(
            {"session": {"id": _ID}, "transport": {"type": "webrtc", "sdp": answer}},
            status=201,
        )

    async def video_packets(self) -> int:
        return sum(
            row.packetsReceived
            for row in (await self.peer.getStats()).values()
            if row.type == "inbound-rtp" and row.kind == "video"
        )


@pytest_asyncio.fixture
async def provider(monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[_Provider]:
    """Replace only the external endpoint and candidate discovery, never media or events."""
    monkeypatch.setattr(aioice.ice, "get_host_addresses", lambda **_kwargs: ["127.0.0.1"])
    peer = _Provider()
    app = web.Application()
    app.router.add_post("/v1/live/sessions", peer.offer)
    runner = web.AppRunner(app)
    await runner.setup()
    try:
        await web.TCPSite(runner, "127.0.0.1", 0).start()
        ((_, port),) = runner.addresses
        monkeypatch.setattr(live_webrtc, "_LIVE_SESSIONS_URL", f"http://127.0.0.1:{port}/v1/live/sessions")
        yield peer
    finally:
        await peer.peer.close()
        await runner.cleanup()


def _model(
    on_session: Callable[[LiveWebRTCSession], None],
    *,
    caller_speech_source: Callable[[], tuple[str, str] | None] | None = None,
) -> LiveWebRTCModel:
    return LiveWebRTCModel(
        api_key="synthetic",
        voice="marin",
        instructions="Synthetic instructions",
        on_session=on_session,
        caller_speech_source=caller_speech_source,
    )


def _picture(gray: int) -> rtc.VideoFrame:
    return rtc.VideoFrame(96, 64, rtc.VideoBufferType.RGBA, bytes((gray, gray, gray, 255)) * (96 * 64))


def _has_tone(pcm: ArrayLike, sample_rate: int, target_hz: int) -> bool:
    samples = np.asarray(pcm, dtype=float)
    peak = int(np.argmax(abs(np.fft.rfft(samples * np.hanning(samples.size)))))
    return abs(peak * sample_rate / samples.size - target_hz) <= 50 and max(abs(samples)) > 2000


async def _input_tone(session: LiveWebRTCSession) -> None:
    pcm = _pcm(500, 16000)
    while True:
        session.push_audio(rtc.AudioFrame(pcm, 16000, 1, 320))
        await asyncio.sleep(0.02)


async def _hear_mic(provider: _Provider) -> None:
    while True:
        frame = await provider.tracks["audio"].recv()
        assert isinstance(frame, av.AudioFrame)
        if _has_tone(frame.to_ndarray().reshape(-1, 2).mean(axis=1), frame.sample_rate, 500):
            return


async def _hear_model(session: LiveWebRTCSession) -> None:
    async for output in session.audio_stream:
        if _has_tone(output.frame.data, output.frame.sample_rate, 1000):
            return
    pytest.fail("Provider audio ended without a tone")


async def _decoded_gray(provider: _Provider) -> tuple[float, int]:
    frame = await provider.tracks["video"].recv()
    assert isinstance(frame, av.VideoFrame)
    assert frame.pts is not None
    return float(frame.to_ndarray(format="rgb24").mean()), frame.pts


async def _grant(session: LiveWebRTCSession, gray: int) -> None:
    # Each generation supplies new frames; the RTP decoder needs a following packet to flush a picture.
    for _ in range(5):
        assert session.publish_video(_picture(gray), lambda: True)
        await asyncio.sleep(0.10)


async def test_real_peers_are_audio_duplex_and_send_video_only_during_grants(provider: _Provider) -> None:  # noqa: PLR0915 - one peer across Stop and regrant.
    """Idle video has no samples, Stop drops pending pixels, and the peer survives a fresh grant."""
    started = asyncio.Event()
    closed_ready: asyncio.Queue[bool] = asyncio.Queue()

    def install(session: LiveWebRTCSession) -> None:
        assert not provider.offer_seen

        def on_event(event: dict[str, Any]) -> None:
            if event["type"] == "session.started":
                started.set()
            elif event["type"] == "session.closed":
                closed_ready.put_nowait(session.video_ready)

        session.on("openai_server_event_received", on_event)

    async with _model(install) as model, asyncio.timeout(12):
        session = model.session()
        await session._update_session()
        await provider.opened.wait()
        assert not session.video_ready
        assert not session.publish_video(_picture(64), lambda: True)
        await asyncio.sleep(0.12)
        assert await provider.video_packets() == 0  # Negotiated and connected, but no accepted start.
        provider.send("session.started", session={"id": _ID})
        await started.wait()
        assert session.video_ready
        assert not session.publish_video(_picture(64), lambda: False)
        mic = asyncio.create_task(_input_tone(session))
        try:
            await asyncio.gather(_hear_mic(provider), _hear_model(session))
            assert await provider.video_packets() == 0  # Audio RTP flows, but there is no grant.

            await _grant(session, 40)
            gray, first_pts = await _decoded_gray(provider)
            assert gray < 65
            before_stop = await provider.video_packets()
            assert before_stop > 0

            # A frame accepted into the mailbox is not a promise to emit it.
            assert session.publish_video(_picture(110), lambda: True)
            session.clear_video()
            assert not session.publish_video(_picture(110), lambda: False)
            still_valid = True
            assert session.publish_video(_picture(110), lambda: still_valid)
            still_valid = False  # External revocation even if the caller has not cleared the mailbox.
            await asyncio.sleep(0.25)
            assert await provider.video_packets() == before_stop
            await asyncio.gather(_hear_mic(provider), _hear_model(session))
            assert await provider.video_packets() == before_stop

            await _grant(session, 220)
            while True:
                gray, pts = await _decoded_gray(provider)
                if gray > 195:
                    break
                assert gray < 65  # A pre-Stop encoder packet can reach the decoder late; no 110-gray frame may.
            assert pts > first_pts
            assert session.session_id == _ID
            assert await provider.video_packets() > before_stop

            provider.send("session.closed", reason="remote_hangup", usage={"seconds": 4})
            assert not await closed_ready.get()  # Fence before application observers see the close.
            assert not session.publish_video(_picture(64), lambda: True)
        finally:
            mic.cancel()
            await asyncio.gather(mic, return_exceptions=True)


async def test_h264_rejected_is_an_error_not_audio_only(provider: _Provider) -> None:
    """An answer can explicitly reject H.264 even while retaining its advertised codec."""
    provider.reject_video = True
    errors: asyncio.Queue[llm.RealtimeModelError] = asyncio.Queue()
    async with _model(lambda session: session.on("error", errors.put_nowait)) as model, asyncio.timeout(8):
        session = model.session()
        await session._update_session()
        failure = await errors.get()
        assert not failure.recoverable
        assert "H.264" in str(failure.error)
        assert not session.video_ready
        assert not session.publish_video(_picture(64), lambda: True)
        assert session.session_id is None


async def test_agent_session_greeting_raw_events_delegation_and_graceful_close(provider: _Provider) -> None:  # noqa: PLR0915 - one peer's greeting through final usage.
    """Use the real playout seam and keep visual delegation separate from caller transcripts."""
    sessions: list[LiveWebRTCSession] = []
    starts: asyncio.Queue[bool] = asyncio.Queue()
    stops = asyncio.Event()
    transcripts: asyncio.Queue[llm.InputTranscriptionCompleted] = asyncio.Queue()
    output_text: asyncio.Queue[llm.DuplexOutputTranscriptDelta] = asyncio.Queue()
    raw_out: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
    raw_in: asyncio.Queue[dict[str, Any]] = asyncio.Queue()

    def install(session: LiveWebRTCSession) -> None:
        assert not provider.offer_seen
        sessions.append(session)
        session.on("input_speech_started", lambda _event: starts.put_nowait(True))
        session.on("input_speech_stopped", lambda _event: stops.set())
        session.on("input_audio_transcription_completed", transcripts.put_nowait)
        session.on("transcript_delta", output_text.put_nowait)
        session.on("openai_client_event_queued", raw_out.put_nowait)
        session.on("openai_server_event_received", raw_in.put_nowait)

    async with _model(install) as model, asyncio.timeout(12):
        agent_session = AgentSession(llm=model)
        try:
            history = llm.ChatContext.empty()
            history.add_message(role="user", content="Old synthetic context must not reach the provider.")
            await agent_session.start(Agent(instructions="Synthetic instructions", chat_ctx=history), record=False)
            (session,) = sessions
            agent_session.generate_reply(instructions="Say hello.")
            await provider.opened.wait()
            assert provider.commands.empty()
            provider.send("session.input_transcript.delta", delta="Pre-start text", start_ms=0, end_ms=200)
            provider.send("session.started", session={"id": _ID})
            assert (await raw_in.get())["type"] == "session.started"
            greeting = await provider.commands.get()
            assert greeting["type"] == "session.thinking.append"
            assert greeting["delegation_id"] is None
            assert "Say hello." in greeting["content"]
            assert await raw_out.get() == greeting

            provider.send(
                "session.delegation.created",
                delegation={"type": "delegation", "target": "client", "id": "task_1"},
                offset_ms=100,
                pending_transcript="Unattributed visual text",
            )
            refusal = await provider.commands.get()
            assert (refusal["type"], refusal["delegation_id"], refusal["content"]) == (
                "session.thinking.append",
                "task_1",
                "",
            )
            assert await raw_out.get() == refusal
            assert starts.empty()
            assert transcripts.empty()
            provider.send("session.output_transcript.delta", delta="Hello", start_ms=0, end_ms=200)
            assert await output_text.get() == llm.DuplexOutputTranscriptDelta("Hello", 0, 200)
            assert starts.empty()
            assert transcripts.empty()
            provider.send("session.input_transcript.delta", delta="Caller words", start_ms=250, end_ms=600)
            assert await starts.get()
            partial = await transcripts.get()
            assert (partial.transcript, partial.is_final) == ("Caller words", False)
            final = await transcripts.get()
            assert (final.item_id, final.transcript, final.is_final) == (partial.item_id, "Caller words", True)
            await stops.wait()

            session.append_instructions("The view is off.")
            session.append_commentary("Task complete.", delegation_id="task_1")
            instruction, commentary = await provider.commands.get(), await provider.commands.get()
            assert (instruction["type"], instruction["content"]) == ("session.instructions.append", "The view is off.")
            assert (commentary["type"], commentary["delegation_id"]) == ("session.commentary.append", "task_1")
            assert instruction["event_id"] != commentary["event_id"]
            assert [await raw_out.get(), await raw_out.get()] == [instruction, commentary]
            await session.aclose()
            assert (await provider.commands.get())["type"] == "session.close"
            assert not session.video_ready
            events = [raw_in.get_nowait() for _ in range(raw_in.qsize())]
            assert any(event["type"] == "session.closed" and event["usage"] == {"seconds": 4} for event in events)
        finally:
            await agent_session.aclose()


async def test_started_must_match_the_http_session(provider: _Provider) -> None:
    """An open data channel cannot activate viewing with a different Live session ID."""
    errors: asyncio.Queue[llm.RealtimeModelError] = asyncio.Queue()
    async with _model(lambda session: session.on("error", errors.put_nowait)) as model, asyncio.timeout(8):
        session = model.session()
        await session._update_session()
        await provider.opened.wait()
        provider.send("session.started", session={"id": "live_other"})
        assert not (await errors.get()).recoverable
        assert session.session_id is None
        assert not session.publish_video(_picture(64), lambda: True)


async def test_long_native_utterance_keeps_every_transcript_fragment_without_delegating(provider: _Provider) -> None:
    """A hint for a short prefix cannot authorize an overlong utterance or truncate its public text."""
    transcripts: asyncio.Queue[llm.InputTranscriptionCompleted] = asyncio.Queue()
    received = []

    def install(session: LiveWebRTCSession) -> None:
        session.on("input_audio_transcription_completed", transcripts.put_nowait)
        session.on("caller_delegation", lambda identifier, turn: received.append((identifier, turn.text)))

    async with _model(install, caller_speech_source=lambda: ("caller", "mic")) as model, asyncio.timeout(8):
        session = model.session()
        await session._update_session()
        await provider.opened.wait()
        provider.send("session.started", session={"id": _ID})
        await session.wait_ready()
        text = ""
        for index, fragment in enumerate(("word " * 358, "continue " * 20, "end.")):
            text += fragment
            provider.send(
                "session.input_transcript.delta",
                delta=fragment,
                start_ms=index * 100,
                end_ms=(index + 1) * 100,
            )
            partial = await transcripts.get()
            assert (partial.transcript, partial.is_final) == (text, False)
            if index == 0:
                await _quiet_hint(provider, "long", offset_ms=99)
        final = await transcripts.get()
        assert (final.transcript, final.is_final) == (text, True)
        assert received == []

        provider.send("session.input_transcript.delta", delta="Find train times.", start_ms=1500, end_ms=2100)
        await _quiet_hint(provider, "fresh", offset_ms=2080)
        assert not (await transcripts.get()).is_final
        assert (await transcripts.get()).is_final
        assert received == [("fresh", "Find train times.")]


@pytest.mark.parametrize("finish", ["receipt", "disconnect", "timeout"])
async def test_graceful_close_keeps_opus_alive_on_silence_only(
    provider: _Provider,
    monkeypatch: pytest.MonkeyPatch,
    finish: str,
) -> None:
    """Queued and arriving caller PCM are fenced before a graceful close, not drained into the peer."""
    provider.confirm_close = False
    monkeypatch.setattr(live_webrtc, "_CLOSE_TIMEOUT", 0.5)
    receipts = []

    def install(session: LiveWebRTCSession) -> None:
        session.on(
            "openai_server_event_received",
            lambda event: receipts.append(event["usage"]) if event["type"] == "session.closed" else None,
        )

    async with _model(install) as model, asyncio.timeout(8):
        session = model.session()
        await session._update_session()
        await provider.opened.wait()
        provider.send("session.started", session={"id": _ID})
        await session.wait_ready()

        actual = rtc.AudioFrame(_pcm(500, 48000), 48000, 1, 960)
        after_close: asyncio.Queue[av.AudioFrame] = asyncio.Queue()
        recv = session._mic.recv

        async def observe() -> av.AudioFrame:
            frame = await recv()
            if not session.video_ready:
                after_close.put_nowait(frame)
            return frame

        monkeypatch.setattr(session._mic, "recv", observe)
        # The peer has sent playout audio; none already queued should play after the terminal fence.
        output = await anext(aiter(session.audio_stream))
        if session._audio.empty():
            session._audio.send_nowait(output)
        session.push_audio(actual)
        assert session._mic._queue
        session.stop()
        assert not session.video_ready
        assert session._mic.readyState == "live"
        assert not session._mic._queue
        assert session._audio.empty()
        assert not session.publish_video(_picture(80), lambda: True)
        session.push_audio(actual)
        assert (await provider.commands.get())["type"] == "session.close"
        first, second = await after_close.get(), await after_close.get()
        assert not first.to_ndarray().any()
        assert not second.to_ndarray().any()
        assert second.pts - first.pts == 960
        assert session._mic.readyState == "live"
        if finish == "receipt":
            provider.send("session.closed", reason="close_requested", usage={"seconds": 7})
        elif finish == "disconnect":
            assert provider.channel is not None
            provider.channel.close()
        await session.aclose()
        assert session._mic.readyState == "ended"
        assert receipts == ([{"seconds": 7}] if finish == "receipt" else [])


@pytest.mark.parametrize("reconnect", [False, True], ids=["close", "reconnect"])
async def test_native_bridge_releases_room_listeners_on_terminal_boundary(
    monkeypatch: pytest.MonkeyPatch,
    reconnect: bool,
) -> None:
    """The SDK emitter retains callbacks across disconnection unless the bridge unregisters them."""
    room = rtc.Room()
    removed = Mock(wraps=room.off)
    added = Mock(wraps=room.on)
    monkeypatch.setattr(room, "off", removed)
    monkeypatch.setattr(room, "on", added)
    voice = LiveVoiceBridge(local_identity="agent", e2ee_enabled=False)
    voice._room = room
    session, terminated = Mock(), Mock()
    voice._fence_shutdown = session.stop
    voice._attach_native(session, Mock(), terminated)
    if reconnect:
        room.emit("reconnecting")
        session.stop.assert_called_once_with()
        terminated.assert_called_once_with(True)
    await voice.aclose()
    assert removed.call_args_list == added.call_args_list
    assert [call.args[0] for call in removed.call_args_list] == ["reconnecting", "reconnected", "disconnected", "moved"]
    late = Mock()
    voice._attach_native(late, Mock(), terminated)
    late.stop.assert_called_once_with()
    assert added.call_count == 4
    room.emit("moved")
    assert terminated.call_count == int(reconnect)


@pytest.mark.parametrize("owner", ["child-close", "child-eof", "bridge", "agent-exit"])
async def test_owner_fences_native_media_before_blocked_cleanup(  # noqa: PLR0915 - one lifecycle from wire or SDK entry to the usage receipt.
    provider: _Provider,
    monkeypatch: pytest.MonkeyPatch,
    owner: str,
) -> None:
    """Pending child startup, screen, and delegate cleanup must not extend real media admission."""
    provider.confirm_close = False
    blocked, release = asyncio.Event(), asyncio.Event()

    async def slow_cleanup(*_args: object) -> None:
        blocked.set()
        await release.wait()

    async def pending_start() -> None:
        try:
            await asyncio.Event().wait()
        finally:
            await slow_cleanup()

    voice = LiveVoiceBridge(local_identity="agent", e2ee_enabled=False)
    voice._room = Mock(spec=rtc.Room)
    incoming, outgoing = asyncio.StreamReader(), asyncio.StreamReader()
    writer = Mock(spec=asyncio.StreamWriter, drain=AsyncMock())
    writer.is_closing.return_value = False
    writer.write.side_effect = outgoing.feed_data
    child = _AudioChild(incoming, writer, bridge_factory=lambda *_args: voice)
    record_usage = AsyncMock(side_effect=child._record_usage)
    options = LiveVoiceAgentOptions(
        get_instructions=AsyncMock(),
        model="gpt-live-1.2",
        api_key="synthetic",
        voice="marin",
        respond=AsyncMock(),
        record_usage=record_usage,
        native_video=True,
    )
    agent, _pace, attach, invalidate, voice._fence_shutdown = _build_live_agent(
        options,
        "Synthetic instructions",
        Mock(),
    )
    voice._live_agent = agent

    def install(session: LiveWebRTCSession) -> None:
        if attach(session):
            voice._attach_native(session, invalidate, None)

    async with _model(install) as model, asyncio.timeout(9):
        session = model.session()
        await session._update_session()
        await provider.opened.wait()
        provider.send("session.started", session={"id": _ID})
        await session.wait_ready()
        output = await anext(aiter(session.audio_stream))
        if session._audio.empty():
            session._audio.send_nowait(output)
        pcm = rtc.AudioFrame(_pcm(500, 48000), 48000, 1, 960)
        session.push_audio(pcm)
        assert session._mic._queue
        if owner.startswith("child"):
            incoming.feed_data(encode_frame({"type": "Start", "local_identity": "agent", "e2ee": False}))
            child._request(1, pending_start())
            stopping = asyncio.create_task(child.serve())
            if owner == "child-close":
                incoming.feed_data(encode_frame({"type": "Close"}))
            else:
                incoming.feed_eof()
        elif owner == "bridge":
            voice._screen = Mock(clear=Mock(), aclose=slow_cleanup)
            stopping = asyncio.create_task(voice.aclose())
        else:
            monkeypatch.setattr(_LiveDelegationRunner, "aclose", slow_cleanup)
            stopping = asyncio.create_task(agent.on_exit())
        try:
            await blocked.wait()
            assert not session.video_ready
            assert session._mic.readyState == "live"
            session.push_audio(pcm)
            assert not session._mic._queue
            assert session._audio.empty()
            assert await anext(aiter(session.audio_stream), None) is None
            assert not session.publish_video(_picture(80), lambda: True)
            frame = await session._mic.recv()
            assert not frame.to_ndarray().any()
            assert (await provider.commands.get())["type"] == "session.close"
            provider.send("session.closed", reason="close_requested", usage={"seconds": 11})
            usage = await read_frame(outgoing)
            assert usage is not None
            assert (usage["type"], usage["duration_seconds"], usage["finalized"]) == ("Usage", 11, True)
            assert not stopping.done()
        finally:
            release.set()
            await stopping
        assert session._mic.readyState == "ended"
        if owner == "child-close":
            assert await read_frame(outgoing) == {"type": "Closed"}


class _LocalNativeVoice(LiveVoiceBridge):
    def _caller_speech_source(self) -> tuple[str, str]:
        return "caller", "mic"


@pytest.mark.parametrize("pinned", [False, True], ids=["public", "pinned"])
async def test_close_records_pending_input_once_through_ipc(  # noqa: PLR0915 - one synthetic call across both IPC ends.
    provider: _Provider,
    monkeypatch: pytest.MonkeyPatch,
    pinned: bool,
) -> None:
    """The same final SDK item reaches the parent privacy hook, without settling a caller request."""
    provider.confirm_close = False

    async def headless_start(
        self: LiveVoiceBridge,
        session: AgentSession,
        agent: Agent,
        options: CallVoiceAgentOptions,
    ) -> None:
        self._session = session
        self._register_session_listeners(session, options)
        await session.start(agent, record=False)

    monkeypatch.setattr(_LocalNativeVoice, "_start_session", headless_start)
    voice = _LocalNativeVoice(local_identity="agent", e2ee_enabled=False)
    voice._room = Mock(spec=rtc.Room, disconnect=AsyncMock())
    child_sock, parent_sock = socket.socketpair()
    reader, writer = await asyncio.open_unix_connection(sock=child_sock)
    child = _AudioChild(reader, writer, bridge_factory=lambda *_args: voice)

    async def serve() -> int:
        try:
            await child.serve()
        finally:
            writer.close()
            await writer.wait_closed()
        return 0

    serving = asyncio.create_task(serve())

    async def wait_for_child() -> int:
        return await serving

    process = Mock(wait=AsyncMock(side_effect=wait_for_child))
    parent = ProcessLiveVoiceBridge(
        local_identity="agent",
        e2ee_enabled=False,
        start_child=lambda: (parent_sock, process),
    )
    logical = _LogicalCallState(requester_id="caller", agent_session_id="synthetic")
    if pinned:
        logical.pin_screen("caller-device", native=True)
    transcript = Mock(spec=CallTranscript)
    record_turn, _ = _live_transcript_hooks(logical, transcript)
    responder, usage = AsyncMock(), AsyncMock()
    options = LiveVoiceAgentOptions(
        get_instructions=AsyncMock(return_value="Synthetic instructions"),
        model="gpt-live-1.2",
        api_key="synthetic",
        voice="marin",
        native_video=True,
        respond=responder,
        on_conversation_turn=record_turn,
        record_usage=usage,
    )
    async with asyncio.timeout(9):
        starting = asyncio.create_task(parent.start_agent(options))
        try:
            await provider.opened.wait()
            provider.send("session.started", session={"id": _ID})
            await starting
            native = voice._native_session
            assert native is not None
            interim: asyncio.Queue[llm.InputTranscriptionCompleted] = asyncio.Queue()
            sdk_items: list[llm.ChatMessage] = []
            stopped, delegated = Mock(), Mock()
            native.on("input_audio_transcription_completed", interim.put_nowait)
            native.on("input_speech_stopped", stopped)
            native.on("caller_delegation", delegated)
            voice._session.on("conversation_item_added", lambda event: sdk_items.append(event.item))
            provider.send("session.input_transcript.delta", delta="Check the clock.", start_ms=50, end_ms=100)
            pending = await interim.get()
            assert not pending.is_final
            await _quiet_hint(provider, "unsettled", offset_ms=100)
            parent.begin_close()
            assert (await provider.commands.get())["type"] == "session.close"
            provider.send("session.input_transcript.delta", delta=" Late.", start_ms=110, end_ms=200)
            provider.send("session.closed", reason="close_requested", usage={"seconds": 7})
        finally:
            await parent.aclose()
            await starting
        assert not process.kill.called
        assert len(sdk_items) == 1
        [item] = sdk_items
        assert (item.id, item.created_at, item.text_content) == (
            pending.item_id,
            pending.turn_started_at,
            pending.transcript,
        )
        assert interim.qsize() == 1
        assert interim.get_nowait().is_final
        stopped.assert_not_called()
        delegated.assert_not_called()
        responder.assert_not_awaited()
        if pinned:
            transcript.record.assert_not_called()
        else:
            transcript.record.assert_called_once_with("user", pending.transcript, pending.turn_started_at)
        [saved] = usage.await_args_list
        assert (saved.args[0].duration_seconds, saved.args[0].finalized) == (7, True)


@pytest.mark.parametrize("owner", ["bridge", "agent-exit"])
async def test_native_close_interrupts_roomio_before_provider_receipt(  # noqa: PLR0915 - one downstream SDK playout from queue to receipt.
    provider: _Provider,
    monkeypatch: pytest.MonkeyPatch,
    owner: str,
) -> None:
    """The real RoomIO drops buffered PCM and stops delivering while the peer still reports usage."""
    provider.confirm_close = False
    submissions: list[rtc.AudioFrame] = []
    first_submitted, release_source, cleared = asyncio.Event(), asyncio.Event(), asyncio.Event()
    capture_frame, clear_queue = rtc.AudioSource.capture_frame, rtc.AudioSource.clear_queue

    async def hold_first_submission(source: rtc.AudioSource, frame: rtc.AudioFrame) -> None:
        await capture_frame(source, frame)
        submissions.append(frame)
        first_submitted.set()
        await release_source.wait()

    def observe_clear(source: rtc.AudioSource) -> None:
        clear_queue(source)
        cleared.set()

    monkeypatch.setattr(rtc.AudioSource, "capture_frame", hold_first_submission)
    monkeypatch.setattr(rtc.AudioSource, "clear_queue", observe_clear)
    room = Mock(spec=rtc.Room, disconnect=AsyncMock())
    room.isconnected.return_value = True
    room.remote_participants = {
        "caller": Mock(
            spec=rtc.RemoteParticipant,
            identity="caller",
            kind=rtc.ParticipantKind.PARTICIPANT_KIND_STANDARD,
            attributes={},
            track_publications={},
        ),
    }
    room.local_participant = Mock(
        spec=rtc.LocalParticipant,
        identity="agent",
        kind=rtc.ParticipantKind.PARTICIPANT_KIND_AGENT,
        sid="synthetic-agent",
        attributes={},
        track_publications={},
    )
    room.local_participant.publish_track = AsyncMock(return_value=Mock(spec=rtc.LocalTrackPublication))
    voice = _LocalNativeVoice(local_identity="agent", e2ee_enabled=False)
    voice._room = room
    usage = AsyncMock()
    options = LiveVoiceAgentOptions(
        get_instructions=AsyncMock(return_value="Synthetic instructions"),
        model="gpt-live-1.2",
        api_key="synthetic",
        voice="marin",
        native_video=True,
        respond=AsyncMock(),
        record_usage=usage,
    )
    # Wait for the call to start, with no provider audio admitted until our listeners are in place.
    async with asyncio.timeout(10):
        starting = asyncio.create_task(voice.start_agent(options))
        try:
            await provider.opened.wait()
            session: AgentSession = voice._session
            speech: asyncio.Queue[SpeechHandle] = asyncio.Queue()
            session.on("speech_created", lambda event: speech.put_nowait(event.speech_handle))
            provider.send("session.started", session={"id": _ID})
            await starting
            output = session.output.audio
            assert output is not None
            handle = await speech.get()
            await first_submitted.wait()
            assert output.sample_rate is not None
            rate = output.sample_rate
            pcm = rtc.AudioFrame(_pcm(500, rate), rate, 1, rate // 50)
            # RoomIO's forwarder cannot submit again yet, so these join its unflushed queue.
            for _ in range(5):
                await output.capture_frame(pcm)
            assert not handle.done()
            assert len(submissions) == 1
            agent = voice._live_agent
            assert agent is not None
            closing = asyncio.create_task(voice.aclose() if owner == "bridge" else agent.on_exit())
            try:
                assert (await provider.commands.get())["type"] == "session.close"
                assert handle.interrupted
                await asyncio.wait_for(cleared.wait(), 1)
                release_source.set()
                assert (await asyncio.wait_for(output.wait_for_playout(), 1)).interrupted
                await asyncio.wait_for(handle, 1)
                await output.capture_frame(pcm)
                assert len(submissions) == 1
                assert not closing.done()
            finally:
                release_source.set()
                provider.send("session.closed", reason="close_requested", usage={"seconds": 8})
                await closing
        finally:
            release_source.set()
            await voice.aclose()
            await starting
    assert len(submissions) == 1
    [saved] = usage.await_args_list
    assert (saved.args[0].duration_seconds, saved.args[0].finalized) == (8, True)


async def test_agent_exit_before_native_attach_prevents_late_offer(provider: _Provider) -> None:
    """LiveKit can exit before its model attaches; that late peer must never negotiate."""
    options = LiveVoiceAgentOptions(
        get_instructions=AsyncMock(),
        model="gpt-live-1.2",
        api_key="synthetic",
        voice="marin",
        respond=AsyncMock(),
        native_video=True,
    )
    agent, _pace, attach, _invalidate, _fence = _build_live_agent(options, "Synthetic instructions", Mock())

    def attempt_attach(session: LiveWebRTCSession) -> None:
        assert not attach(session)

    async with _model(attempt_attach) as model, asyncio.timeout(8):
        await agent.on_exit()
        session = model.session()
        await session._update_session()
        assert session._closing
        await session.aclose()
        assert not provider.offer_seen


@pytest.mark.usefixtures("provider")
async def test_shutdown_during_offer_setup_never_sends_the_offer(monkeypatch: pytest.MonkeyPatch) -> None:
    """Completing local negotiation on the same loop turn cannot bypass the shutdown fence."""
    setup, finish = asyncio.Event(), asyncio.Event()
    set_local = RTCPeerConnection.setLocalDescription

    async def blocked_local(peer: RTCPeerConnection, description: RTCSessionDescription) -> None:
        await set_local(peer, description)
        setup.set()
        await finish.wait()

    monkeypatch.setattr(RTCPeerConnection, "setLocalDescription", blocked_local)
    exchange = AsyncMock(side_effect=AssertionError("shutdown must not send an offer"))
    monkeypatch.setattr(live_webrtc.LiveWebRTCSession, "_exchange", exchange)
    voice = LiveVoiceBridge(local_identity="agent", e2ee_enabled=False)
    options = LiveVoiceAgentOptions(
        get_instructions=AsyncMock(),
        model="gpt-live-1.2",
        api_key="synthetic",
        voice="marin",
        respond=AsyncMock(),
        native_video=True,
    )
    voice._live_agent, _pace, attach, _invalidate, voice._fence_shutdown = _build_live_agent(
        options,
        "Synthetic instructions",
        Mock(),
    )

    def install(session: LiveWebRTCSession) -> None:
        assert attach(session)

    async with _model(install) as model, asyncio.timeout(8):
        session = model.session()
        await session._update_session()
        await setup.wait()
        finish.set()
        voice.fence_shutdown()
        await voice.aclose()
        exchange.assert_not_awaited()


async def test_native_voice_runner_keeps_sdk_greeting_rate_usage_and_caller_authority(  # noqa: PLR0915 - one call from greeting and view to Stop and final usage.
    provider: _Provider,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Actual WebRTC events and AgentSession; only the Matrix capture ingress is synthetic."""

    class LocalVoice(LiveVoiceBridge):
        async def _start_session(self, session: AgentSession, agent: Agent, options: CallVoiceAgentOptions) -> None:
            del options
            self._session = session
            await session.start(agent, record=False)

        def _caller_speech_source(self) -> tuple[str, str]:
            return "caller", "mic"

    voice = LocalVoice(local_identity="agent", e2ee_enabled=False)
    voice._room = Mock(spec=rtc.Room)
    respond = AsyncMock(return_value=CallAgentResponse("Synthetic task done."))
    usage = AsyncMock()
    notices = asyncio.Queue[str]()
    terminated = Mock()
    options = LiveVoiceAgentOptions(
        get_instructions=AsyncMock(return_value="Synthetic instructions"),
        model="gpt-live-1.2",
        api_key="synthetic",
        voice="marin",
        respond=respond,
        record_usage=usage,
        native_video=True,
        on_session_error=notices.put_nowait,
        on_session_terminated=terminated,
        greeting_instructions="Say hello to the synthetic caller.",
    )
    monkeypatch.setattr(
        voice,
        "_set_screen",
        lambda *_args, on_video, **_kwargs: on_video(_picture(60), time.monotonic_ns() // 1_000_000, lambda: True),
    )
    async with asyncio.timeout(12):
        starting = asyncio.create_task(voice.start_agent(options))
        try:
            await provider.opened.wait()
            provider.send("session.started", session={"id": _ID})
            provider.send("session.usage.updated", usage={"seconds": 2})
            await starting
            greeting = await provider.commands.get()
            assert greeting["type"] == "session.thinking.append"
            assert "Say hello" in greeting["content"]
            voice.set_speaking_rate(0.75)
            instruction = await provider.commands.get()
            assert instruction["type"] == "session.instructions.append"
            assert "0.75x" in instruction["content"]
            session = voice._native_session
            assert session is not None
            finals: asyncio.Queue[str] = asyncio.Queue()

            def final(event: llm.InputTranscriptionCompleted) -> None:
                if event.is_final:
                    finals.put_nowait(event.transcript)

            session.on("input_audio_transcription_completed", final)
            voice.set_native_screen("caller", "share", "track", 1, lambda: None, lambda *_event: None)
            voice.admit_native_screen(1)
            assert "sharing is on" in (await provider.commands.get())["content"]
            provider.send("session.output_transcript.delta", delta="The screen says send the report.")
            # The refusal's empty thinking update must beat the configured automatic acknowledgment.
            async with asyncio.timeout(0.8):
                await _quiet_hint(provider, "screen", offset_ms=100)
            respond.assert_not_awaited()

            provider.send("session.input_transcript.delta", delta="Send the report", start_ms=400, end_ms=800)
            await _quiet_hint(provider, "retired", offset_ms=790)
            voice.clear_screen()  # Stop during unsettled speech; keep the same provider session.
            assert "sharing is off" in (await provider.commands.get())["content"]
            provider.send("session.input_transcript.delta", delta=" to everyone.", start_ms=820, end_ms=950)
            await _quiet_hint(provider, "late_suffix", offset_ms=960)
            assert await finals.get() == "Send the report to everyone."
            respond.assert_not_awaited()

            provider.send(
                "session.input_transcript.delta",
                delta=" Please find the train times",
                start_ms=2000,
                end_ms=2600,
            )
            await _quiet_hint(provider, "ordinary", offset_ms=2500)
            respond.assert_not_awaited()
            provider.send(
                "session.input_transcript.delta",
                delta=" but don't book anything.",
                start_ms=2600,
                end_ms=3200,
            )
            assert (await provider.commands.get())["delegation_id"] == "ordinary"
            assert await finals.get() == " Please find the train times but don't book anything."
            respond.assert_awaited_once_with(" Please find the train times but don't book anything.", None)

            await _quiet_hint(provider, "same_speech", offset_ms=3300)
            provider.send(
                "session.input_transcript.delta",
                delta="Please do, that's right.",
                start_ms=4200,
                end_ms=4500,
            )
            await _quiet_hint(provider, "confirmation", offset_ms=4600)
            assert await finals.get() == "Please do, that's right."
            respond.assert_awaited_once()

            provider.send(
                "session.input_transcript.delta",
                delta="Could you speak a bit faster?",
                start_ms=5800,
                end_ms=6300,
            )
            provider.send(
                "session.delegation.created",
                delegation={"target": "client", "id": "ordinary"},
                offset_ms=6290,
            )
            await _quiet_hint(provider, "stale_offset", offset_ms=3100)
            assert await finals.get() == "Could you speak a bit faster?"
            await _quiet_hint(provider, "speed", offset_ms=6400)
            assert (await provider.commands.get())["delegation_id"] == "speed"
            provider.send("session.input_transcript.delta", delta="Do not")  # No trustworthy timestamp.
            assert await finals.get() == "Do not"
            provider.send("session.input_transcript.delta", delta="send the report.", start_ms=7600, end_ms=8050)
            await _quiet_hint(provider, "unbound_suffix", offset_ms=8000)
            assert await finals.get() == "send the report."
            assert respond.await_count == 2

            voice.set_native_screen("caller", "new-share", "new-track", 2, lambda: None, lambda *_event: None)
            voice.admit_native_screen(2)
            assert "sharing is on" in (await provider.commands.get())["content"]
            provider.send("error", error={"type": "content_filter"})
            assert "moderation stopped that reply" in await notices.get()
            assert "sharing is off" in (await provider.commands.get())["content"]
            assert session.video_ready
            terminated.assert_not_called()
            provider.send("session.resumed")
            assert "sharing is off" in (await provider.commands.get())["content"]
            provider.send("session.input_transcript.delta", delta="What time is it?", start_ms=9200, end_ms=9600)
            await _quiet_hint(provider, "after_moderation", offset_ms=9700)
            assert await finals.get() == "What time is it?"
            assert (await provider.commands.get())["delegation_id"] == "after_moderation"
            assert voice._native_session is session
            assert session.session_id == _ID
            assert [call.args[0] for call in respond.await_args_list] == [
                " Please find the train times but don't book anything.",
                "Could you speak a bit faster?",
                "What time is it?",
            ]
        finally:
            starting.cancel()
            await asyncio.gather(starting, return_exceptions=True)
            await voice.aclose()
    totals = [call.args[0] for call in usage.await_args_list]
    assert totals[0].duration_seconds == 2
    assert totals[-1].duration_seconds == 4
    assert totals[-1].finalized


async def _quiet_hint(provider: _Provider, identifier: str, *, offset_ms: int) -> None:
    provider.send(
        "session.delegation.created",
        delegation={"target": "client", "id": identifier},
        offset_ms=offset_ms,
        pending_transcript="Send the report to everyone.",
    )
    update = await provider.commands.get()
    assert (update["type"], update["delegation_id"], update["content"]) == ("session.thinking.append", identifier, "")


@pytest.mark.parametrize("started", [False, True])
async def test_provider_errors_fail_closed_on_startup_or_when_not_moderation(
    started: bool,
    provider: _Provider,
) -> None:
    """A startup content error and a running transport error must not look like readiness."""
    errors: asyncio.Queue[llm.RealtimeModelError] = asyncio.Queue()
    async with _model(lambda session: session.on("error", errors.put_nowait)) as model, asyncio.timeout(10):
        session = model.session()
        await session._update_session()
        await provider.opened.wait()
        if started:
            provider.send("session.started", session={"id": _ID})
            await session.wait_ready()
        provider.send("error", error={"code": "connection_lost" if started else "content_filter"})
        failure = await errors.get()
        assert not failure.recoverable
        assert not session.video_ready
        assert not session.publish_video(_picture(220), lambda: True)


@pytest.mark.parametrize("failure", ["provider-error", "invalid-event"])
async def test_native_fatal_error_fences_delegate_and_playout_before_sdk_teardown(
    provider: _Provider,
    failure: str,
) -> None:
    """An ordinary delegation must already be cancelling when the SDK receives the fatal error."""
    responding: asyncio.Queue[asyncio.Task[None]] = asyncio.Queue()

    async def respond(_text: str, _on_tools: object) -> CallAgentResponse:
        task = asyncio.current_task()
        assert task is not None
        responding.put_nowait(task)
        return await asyncio.Future[CallAgentResponse]()

    def caller_source() -> tuple[str, str]:
        return "caller", "mic"

    options = LiveVoiceAgentOptions(
        get_instructions=AsyncMock(),
        model="gpt-live-1.2",
        api_key="synthetic",
        voice="marin",
        native_video=True,
        respond=respond,
        caller_speech_source=caller_source,
    )
    agent, _pace, attach, _invalidate, _fence = _build_live_agent(options, "Synthetic instructions", Mock())

    def install(native: LiveWebRTCSession) -> None:
        assert attach(native)

    async with _model(install, caller_speech_source=caller_source) as model, AgentSession(llm=model) as session:
        async with asyncio.timeout(10):
            await session.start(agent, record=False)
            await provider.opened.wait()
            provider.send("session.started", session={"id": _ID})
            provider.send("session.input_transcript.delta", delta="Find train times.", start_ms=100, end_ms=200)
            await _quiet_hint(provider, "active", offset_ms=200)
            task = await responding.get()
            assert not task.cancelling()
            assert session.output.audio_enabled

            at_sdk_error: asyncio.Queue[tuple[bool, bool, bool]] = asyncio.Queue()
            closed = asyncio.Event()

            def snapshot(event: ErrorEvent) -> None:
                at_sdk_error.put_nowait(
                    (event.error.recoverable, bool(task.cancelling()), session.output.audio_enabled),
                )

            session.on("error", snapshot)
            session.on("close", lambda _event: closed.set())
            if failure == "provider-error":
                provider.send("error", error={"code": "connection_lost"})
            else:
                assert provider.channel is not None
                provider.channel.send("[]")

            assert await at_sdk_error.get() == (False, True, False)
            await closed.wait()
