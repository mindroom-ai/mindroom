"""A fresh, client-delegated GPT-Live session over one audio/video WebRTC peer."""

from __future__ import annotations

import asyncio
import json
import re
import time
from collections import deque
from contextlib import suppress
from dataclasses import dataclass
from fractions import Fraction
from typing import TYPE_CHECKING, Any, Literal
from uuid import uuid4

import aiohttp
import av
from aiortc import (
    AudioStreamTrack,
    RTCBundlePolicy,
    RTCConfiguration,
    RTCPeerConnection,
    RTCRtpSender,
    RTCSessionDescription,
    VideoStreamTrack,
)
from aiortc.mediastreams import MediaStreamError
from aiortc.sdp import SessionDescription
from livekit import rtc
from livekit.agents import APIStatusError, llm
from livekit.agents.types import NOT_GIVEN, NotGivenOr
from livekit.agents.utils import aio, audio, is_given

from mindroom.model_defaults import OPENAI_BASE_URL_DEFAULT, OPENAI_LIVE_NATIVE_VIDEO

if TYPE_CHECKING:
    from collections.abc import AsyncIterable, Callable

    from aiortc import MediaStreamTrack, RTCDataChannel

__all__ = ["LiveWebRTCModel", "LiveWebRTCSession", "SettledCallerRequest"]

_LIVE_SESSIONS_URL = f"{OPENAI_BASE_URL_DEFAULT}/live/sessions"
_START_TIMEOUT = 15.0
_CLOSE_TIMEOUT = 5.0  # Match the Live WebSocket plugin's budget for final usage.
_SPEECH_GAP = 0.8  # Match the WebSocket SDK's pause on the model timeline; not a provider turn marker.
_REQUEST_MAX_AGE = 5.0
_REQUEST_MAX_CHARS = 1800
# These acknowledge a conversation, not a new independent request to the normal agent.
# Commit only a complete atom, not a prefix like "that" inside "that's".
_ACKNOWLEDGMENT_ATOM = (
    r"(?>(?:yes|yeah|yep|sure|ok(?:ay)?|right|no|go ahead|do (?:it|that)|"
    r"please(?: do(?: (?:it|that))?)?|that's (?:it|right|the window)|thank you|thanks)(?= |\Z))"
)
_ACKNOWLEDGMENT = re.compile(rf"{_ACKNOWLEDGMENT_ATOM}(?: {_ACKNOWLEDGMENT_ATOM})*+")
_OPUS_RATE = 48_000
_AUDIO_SAMPLES = 960  # aiortc's Opus encoder uses 20 ms frames.
_AUDIO_STEP = _AUDIO_SAMPLES / _OPUS_RATE
_AUDIO_QUEUE = 5  # At most 100 ms of buffered PCM in either adapter direction.
_AUDIO_TIME_BASE = Fraction(1, _OPUS_RATE)
_VIDEO_RATE = 90_000
_VIDEO_TIME_BASE = Fraction(1, _VIDEO_RATE)
_VIDEO_STEP = 1 / 15
_MAX_CONTROL_BYTES = 64 * 1024
_MAX_PENDING_COMMANDS = 32
_LiveEvent = Literal["openai_server_event_received", "openai_client_event_queued", "caller_delegation"]


def _audio_bytes(frame: av.AudioFrame) -> bytes:
    return bytes(frame.planes[0])[: 2 * frame.samples]


class _Microphone(AudioStreamTrack):
    """Pace Opus on its own clock, sending silence rather than replaying an input backlog."""

    def __init__(self) -> None:
        super().__init__()
        self._queue: deque[bytes] = deque(maxlen=_AUDIO_QUEUE)
        self._chunks = audio.AudioByteStream(_OPUS_RATE, 1, _AUDIO_SAMPLES)
        self._shape: tuple[int, int] | None = None
        self._resampler: av.AudioResampler | None = av.AudioResampler(format="s16", layout="mono", rate=_OPUS_RATE)
        self._next = 0.0
        self._pts = 0

    def push(self, frame: rtc.AudioFrame) -> None:
        if self._resampler is None:
            return
        shape = frame.sample_rate, frame.num_channels
        if self._shape != shape:
            self._shape = shape
            self._resampler = av.AudioResampler(format="s16", layout="mono", rate=_OPUS_RATE)
            self._chunks = audio.AudioByteStream(_OPUS_RATE, 1, _AUDIO_SAMPLES)
            self._queue.clear()
        layout = "mono" if frame.num_channels == 1 else "stereo"
        source = av.AudioFrame(format="s16", layout=layout, samples=frame.samples_per_channel)
        source.sample_rate = frame.sample_rate
        source.planes[0].update(frame.data.cast("B")[: 2 * frame.samples_per_channel * frame.num_channels].tobytes())
        for resampled in self._resampler.resample(source):
            self._queue.extend(chunk.data.tobytes() for chunk in self._chunks.push(_audio_bytes(resampled)))

    async def recv(self) -> av.AudioFrame:
        loop = asyncio.get_running_loop()
        await asyncio.sleep(max(0.0, self._next - loop.time()))
        if self.readyState != "live":
            raise MediaStreamError
        self._next = max(self._next + _AUDIO_STEP, loop.time())
        frame = av.AudioFrame(format="s16", layout="mono", samples=_AUDIO_SAMPLES)
        frame.planes[0].update(self._queue.popleft() if self._queue else bytes(2 * _AUDIO_SAMPLES))
        frame.pts, frame.time_base, frame.sample_rate = self._pts, _AUDIO_TIME_BASE, _OPUS_RATE
        self._pts += _AUDIO_SAMPLES
        return frame

    def silence(self) -> None:
        """Drop queued and partial PCM permanently, without ending the paced Opus track."""
        if self._resampler is None:
            return
        self._queue.clear()
        self._chunks = audio.AudioByteStream(_OPUS_RATE, 1, _AUDIO_SAMPLES)
        self._resampler = None

    def stop(self) -> None:
        self.silence()
        super().stop()


class _Screen(VideoStreamTrack):
    """Hold only the latest frame and never select pixels until after the pacing wait."""

    def __init__(self, ready: Callable[[], bool], fail: Callable[[Exception], None]) -> None:
        super().__init__()
        self._ready = ready
        self._fail = fail
        self._latest: tuple[rtc.VideoFrame, Callable[[], bool]] | None = None
        self._available = asyncio.Event()
        self._last: float | None = None
        self._origin: float | None = None

    def publish(self, frame: rtc.VideoFrame, valid: Callable[[], bool]) -> bool:
        try:
            if not self._ready() or not valid():
                return False
        except Exception as error:
            self._fail(error)
            return False
        self._latest = frame, valid
        self._available.set()
        return True

    def clear(self) -> None:
        self._latest = None
        self._available.clear()

    def stop(self) -> None:
        self.clear()
        super().stop()
        self._available.set()

    def _take(self) -> av.VideoFrame | None:
        pending = self._latest
        self.clear()
        if pending is None or not self._ready():
            return None
        source, valid = pending
        if not valid():
            return None
        if source.type != rtc.VideoBufferType.RGBA:
            source = source.convert(rtc.VideoBufferType.RGBA)
        width, height = source.width, source.height
        if min(width, height) < 2 or width * height > 4_194_304:
            return None
        # Keep coded pictures within the offered 42e01f (level 3.1) picture size in either orientation.
        scale = min(1.0, 1280 / max(width, height), 720 / min(width, height))
        frame = av.VideoFrame.from_bytes(source.data.tobytes(), width, height).reformat(
            width=max(2, int(width * scale) // 2 * 2),
            height=max(2, int(height * scale) // 2 * 2),
            format="yuv420p",
        )
        if not self._ready() or not valid():
            return None
        now = asyncio.get_running_loop().time()
        if self._origin is None:
            self._origin = now
        self._last = now
        frame.pts, frame.time_base = int((now - self._origin) * _VIDEO_RATE), _VIDEO_TIME_BASE
        return frame

    async def recv(self) -> av.VideoFrame:
        while True:
            await self._available.wait()
            if self._last is not None and self.readyState == "live":
                await asyncio.sleep(max(0.0, self._last + _VIDEO_STEP - asyncio.get_running_loop().time()))
            if self.readyState != "live":
                raise MediaStreamError
            try:
                if (frame := self._take()) is not None:
                    return frame
            except Exception as error:
                self._fail(error)
                raise MediaStreamError from error


def _validate_answer(sdp: str) -> None:
    media = SessionDescription.parse(sdp).media
    if [section.kind for section in media] != ["audio", "video", "application"]:
        msg = "GPT-Live WebRTC answer did not accept the offered media sections"
        raise llm.RealtimeError(msg)
    required = (("sendrecv", "audio/opus", "duplex Opus"), ("recvonly", "video/h264", "send-only H.264"))
    for section, (direction, mimetype, label) in zip(media[:2], required, strict=True):
        if (
            not section.port
            or section.direction != direction
            or not any(codec.mimeType.lower() == mimetype for codec in section.rtp.codecs)
        ):
            msg = f"GPT-Live WebRTC answer did not accept {label}"
            raise llm.RealtimeError(msg)
    if not media[2].port:
        msg = "GPT-Live WebRTC answer rejected the event channel"
        raise llm.RealtimeError(msg)


@dataclass(slots=True)
class _Speech:
    id: str
    started_at: float
    start_ms: int | None
    verified: bool
    source: tuple[str, str] | None
    text: str = ""
    end_ms: int | None = None
    expires_at: float = 0.0
    delegation_id: str | None = None


@dataclass(frozen=True, slots=True)
class SettledCallerRequest:
    """Verified microphone text and the original receipt's deadline on the event loop clock."""

    text: str
    expires_at: float
    source: tuple[str, str]


class LiveWebRTCModel(llm.DuplexModel):
    """The opt-in GPT-Live 1.2 transport for a MatrixRTC AgentSession."""

    def __init__(
        self,
        *,
        api_key: str,
        voice: str | dict[str, Any],
        instructions: str,
        on_session: Callable[[LiveWebRTCSession], None],
        caller_speech_source: Callable[[], tuple[str, str] | None] | None = None,
    ) -> None:
        super().__init__(capabilities=llm.DuplexCapabilities(user_transcription=True, auto_tool_reply_generation=False))
        self._api_key = api_key
        self._voice = voice
        self._instructions = instructions
        self._on_session = on_session
        self._caller_speech_source = caller_speech_source
        self._sessions: set[LiveWebRTCSession] = set()
        self._closed = False

    @property
    def model(self) -> str:
        """The Live model selected by this transport."""
        return OPENAI_LIVE_NATIVE_VIDEO

    @property
    def provider(self) -> str:
        """The production Live endpoint's provider name, as in the plugin."""
        return "api.openai.com"

    def audio_gate(self) -> llm.AudioGate:
        """Reuse LiveKit's Live playout segmentation, without imposing a microphone VAD."""
        return llm.FixedGate(0.0006, min_silence_duration=_SPEECH_GAP)

    def session(self) -> LiveWebRTCSession:
        """Install application listeners before LiveKit configures or starts the peer."""
        if self._closed:
            msg = "GPT-Live WebRTC model is closed"
            raise llm.RealtimeError(msg)
        session = LiveWebRTCSession(self)
        self._on_session(session)
        self._sessions.add(session)
        session._start_task = asyncio.create_task(session._connect(), name="gpt-live-webrtc-connect")
        return session

    async def aclose(self) -> None:
        """Close remaining peers; a closed model cannot open another one."""
        self._closed = True
        await asyncio.gather(*(session.aclose() for session in self._sessions))


class LiveWebRTCSession(llm.DuplexSession[_LiveEvent]):
    """One peer, one provider session, and no reconnect or replay."""

    def __init__(self, model: LiveWebRTCModel) -> None:
        super().__init__(model)
        self._model = model
        self._instructions = model._instructions
        self._session_id: str | None = None
        self._expected_id: str | None = None
        self._started = asyncio.Event()
        self._provider_closed = asyncio.Event()
        self._peer: RTCPeerConnection | None = None
        self._channel: RTCDataChannel | None = None
        self._mic = _Microphone()
        self._screen = _Screen(lambda: self.video_ready, self._fail)
        self._screen.on("ended", self._on_track_ended)
        self._mic.on("ended", self._on_track_ended)
        self._audio = aio.Chan[llm.DuplexAudioFrame](maxsize=_AUDIO_QUEUE)
        self._pending: deque[dict[str, Any]] = deque()
        self._start_task: asyncio.Task[None] | None = None
        self._audio_task: asyncio.Task[None] | None = None
        self._close_task: asyncio.Task[None] | None = None
        self._speech: _Speech | None = None
        self._settled_speech: _Speech | None = None
        self._caller_end_ms: int | None = None
        self._caller_heard = False
        self._delegation_ids: set[str] = set()
        self._speech_timer: asyncio.TimerHandle | None = None

    @property
    def session_id(self) -> str | None:
        """The accepted provider ID, kept during close for final usage attribution."""
        return self._session_id

    @property
    def video_ready(self) -> bool:
        """The peer accepted all sections and the event channel and Live session are running."""
        return (
            not self._closing
            and self._session_id is not None
            and self._peer is not None
            and self._peer.connectionState == "connected"
            and self._channel is not None
            and self._channel.readyState == "open"
        )

    async def wait_ready(self) -> None:
        """Do not report agent startup before the negotiated provider session is usable."""
        async with asyncio.timeout(_START_TIMEOUT + 1):
            await self._started.wait()
        if not self.video_ready:
            msg = "GPT-Live WebRTC did not start an accepted audio/video session"
            raise llm.RealtimeError(msg)

    def publish_video(self, frame: rtc.VideoFrame, valid: Callable[[], bool]) -> bool:
        """Admit one latest frame; valid must identify the exact, still-live capture grant."""
        return self._screen.publish(frame, valid)

    def clear_video(self) -> None:
        """Drop pending pixels synchronously without renegotiating or stopping voice."""
        self._screen.clear()

    @property
    def audio_stream(self) -> AsyncIterable[llm.DuplexAudioFrame]:
        """Decoded provider speech and silence for the LiveKit playout adapter."""
        return self._audio

    @property
    def tools(self) -> llm.ToolContext:
        """The provider delegates to the application, not LiveKit tools."""
        return llm.ToolContext.empty()

    def push_audio(self, frame: rtc.AudioFrame) -> None:
        """Use LiveKit's authorized mic frames; never retain audio across startup or failure."""
        if self.video_ready:
            try:
                self._mic.push(frame)
            except Exception as error:
                self._fail(error)

    async def _connect(self) -> None:
        await self._configured.wait()
        if self._closing:
            return
        try:
            async with asyncio.timeout(_START_TIMEOUT):
                peer = self._peer = RTCPeerConnection(
                    RTCConfiguration(iceServers=[], bundlePolicy=RTCBundlePolicy.MAX_BUNDLE),
                )
                peer.on("connectionstatechange", self._on_peer_state)
                peer.on("track", self._on_track)
                channel = self._channel = peer.createDataChannel("oai-events")
                channel.on("message", self._on_message)
                channel.on("close", self._on_channel_close)
                mic = peer.addTransceiver(self._mic, direction="sendrecv")
                audio_codecs = RTCRtpSender.getCapabilities("audio").codecs
                mic.setCodecPreferences([codec for codec in audio_codecs if codec.mimeType.lower() == "audio/opus"])
                screen = peer.addTransceiver(self._screen, direction="sendonly")
                screen.setCodecPreferences(
                    [
                        codec
                        for codec in RTCRtpSender.getCapabilities("video").codecs
                        if codec.mimeType == "video/H264" and codec.parameters.get("profile-level-id") == "42e01f"
                    ],
                )
                offer = await peer.createOffer()
                # Do not negotiate generic packet NACK (or RTX) for video; allow picture loss recovery via PLI.
                video_start = offer.sdp.index("m=video ")
                video_end = offer.sdp.index("m=application ", video_start)
                video_sdp = re.sub(r"(?m)^a=rtcp-fb:\d+ nack\r\n", "", offer.sdp[video_start:video_end])
                await peer.setLocalDescription(
                    RTCSessionDescription(offer.sdp[:video_start] + video_sdp + offer.sdp[video_end:], "offer"),
                )
                if self._closing:
                    return
                local = peer.localDescription
                if local is None:
                    self._fail(llm.RealtimeError("GPT-Live WebRTC did not create a local offer"))
                    return
                self._expected_id, answer = await self._exchange(local.sdp)
                _validate_answer(answer)
                await peer.setRemoteDescription(RTCSessionDescription(answer, "answer"))
                await self._started.wait()
        except Exception as error:
            self._fail(error)

    async def _exchange(self, sdp: str) -> tuple[str, str]:
        request = {
            "session": {
                "model": OPENAI_LIVE_NATIVE_VIDEO,
                "instructions": self._instructions,
                "audio": {"output": {"voice": self._model._voice}},
                # Leave time for an empty thinking update to suppress acknowledgment of a refused hint.
                "delegation": {"type": "client", "acknowledgement_delay_ms": 800},
                "store": False,
            },
            "transport": {"type": "webrtc", "sdp": sdp},
        }
        headers = {"Authorization": f"Bearer {self._model._api_key}"}
        async with (
            aiohttp.ClientSession() as client,
            client.post(_LIVE_SESSIONS_URL, json=request, headers=headers, allow_redirects=False) as response,
        ):
            if response.status != 201:
                msg = "GPT-Live WebRTC session creation failed"
                raise APIStatusError(msg, status_code=response.status)
            data = await response.json()
        try:
            session_id, transport = data["session"]["id"], data["transport"]
            answer = transport["sdp"]
            if (
                transport["type"] == "webrtc"
                and isinstance(session_id, str)
                and session_id
                and isinstance(answer, str)
                and answer
            ):
                return session_id, answer
        except (KeyError, TypeError):
            pass
        msg = "GPT-Live returned an invalid WebRTC session response"
        raise llm.RealtimeError(msg)

    def _on_peer_state(self) -> None:
        if self._peer is not None and self._peer.connectionState in {"failed", "closed", "disconnected"}:
            self._on_channel_close()
        else:
            self._flush_commands()

    def _on_channel_close(self) -> None:
        self._provider_closed.set()
        self._fail(ConnectionError("GPT-Live WebRTC transport disconnected"))

    def _on_track_ended(self) -> None:
        self._fail(ConnectionError("GPT-Live WebRTC media sender stopped"))

    def _on_track(self, track: MediaStreamTrack) -> None:
        if track.kind != "audio" or self._audio_task is not None:
            self._fail(ConnectionError("GPT-Live WebRTC returned an unexpected track"))
            return
        self._audio_task = asyncio.create_task(self._read_audio(track), name="gpt-live-webrtc-audio")

    async def _read_audio(self, track: MediaStreamTrack) -> None:
        resampler = av.AudioResampler(format="s16", layout="mono", rate=_OPUS_RATE)
        try:
            while True:
                packet = await track.recv()
                if not self.video_ready or not isinstance(packet, av.AudioFrame):
                    continue
                for frame in resampler.resample(packet):
                    pcm = rtc.AudioFrame(_audio_bytes(frame), _OPUS_RATE, 1, frame.samples)
                    if self._audio.full():
                        self._audio.recv_nowait()
                    self._audio.send_nowait(llm.DuplexAudioFrame(frame=pcm))
        except Exception as error:
            self._fail(error)

    def _on_message(self, message: str | bytes) -> None:
        try:
            event = json.loads(message)
            if isinstance(event, dict) and isinstance(event.get("type"), str):
                self._handle_event(event)
            else:
                self._fail(llm.RealtimeError("GPT-Live WebRTC returned an invalid event"))
        except Exception as error:
            self._fail(error)

    def _handle_event(self, event: dict[str, Any]) -> None:
        kind = event["type"]
        if kind == "session.closed":
            self._provider_closed.set()
            self._begin_close()
        elif (self._closing and kind != "session.usage.updated") or (
            kind == "session.started" and not self._accept_start(event.get("session"))
        ):
            return
        elif kind == "error":
            error = event.get("error")
            if (
                self._session_id is None
                or not isinstance(error, dict)
                or "content_filter" not in (error.get("code"), error.get("type"))
            ):
                # Unknown or startup errors are fatal; an accepted session can still report final usage.
                self._begin_close(graceful=True)
                self.emit("openai_server_event_received", event)
                self._emit_error(llm.RealtimeError("GPT-Live WebRTC reported a provider error"))
                return
            # Moderation can cut off a reply without closing the conversation.
            self.clear_video()
            self.retire_caller_speech()
        # No pre-start transcript can be attributed to the accepted provider session.
        if kind != "session.closed" and self._session_id is None:
            return
        self.emit("openai_server_event_received", event)
        if self._closing:
            return
        match event:
            case {"type": "session.delegation.created", "delegation": {"target": "client", "id": str(identifier)}} if (
                identifier
            ):
                self._hint(identifier, event.get("offset_ms"))
            case {"type": "session.input_transcript.delta" | "session.output_transcript.delta"}:
                self._transcript(event, user=kind == "session.input_transcript.delta")

    def _accept_start(self, session: object) -> bool:
        if not isinstance(session, dict) or self._expected_id is None or session.get("id") != self._expected_id:
            self._fail(llm.RealtimeError("GPT-Live WebRTC start did not match the negotiated session ID"))
            return False
        self._session_id = self._expected_id
        self._started.set()
        self._flush_commands()
        return not self._closing

    def _transcript(self, event: dict[str, Any], *, user: bool) -> None:
        delta = event.get("delta")
        if not isinstance(delta, str) or not delta:
            return
        start, end = event.get("start_ms"), event.get("end_ms")
        start = start if type(start) is int else None
        end = end if type(end) is int else None
        if not user:
            self.emit("transcript_delta", llm.DuplexOutputTranscriptDelta(text=delta, start_ms=start, end_ms=end))
            return
        source = self._caller_source()
        previous_end = self._caller_end_ms
        ordered = (
            start is not None
            and end is not None
            and 0 <= start < end
            and (previous_end is None or start >= previous_end)
        )
        separated = not self._caller_heard or (
            previous_end is not None and start is not None and start - previous_end > _SPEECH_GAP * 1000
        )
        self._caller_heard = True
        speech = self._speech
        if (
            speech is not None
            and speech.end_ms is not None
            and start is not None
            and start - speech.end_ms > _SPEECH_GAP * 1000
        ):
            # The other utterance has already begun. Do not start work from the old speech now.
            self._finish_speech(settle=False)
            speech = None
        if speech is None:
            self._settled_speech = None
            # A late fragment on the same audio timeline is not a fresh independent utterance.
            self._speech = speech = _Speech(
                f"speech_{uuid4().hex}",
                time.time(),
                start,
                verified=separated,
                source=source,
            )
            self.emit("input_speech_started", llm.InputSpeechStartedEvent())
        speech.verified = speech.verified and ordered and source is not None and source == speech.source
        speech.text += delta
        # Delegation limits never truncate the transcript or rehabilitate a later suffix.
        speech.verified = speech.verified and len(speech.text) <= _REQUEST_MAX_CHARS
        if end is not None:
            speech.end_ms = max(end, speech.end_ms or 0)
        # A malformed event might be the start of a sentence. Without a known end, the next fragment
        # cannot establish a fresh boundary, even if it has good timestamps itself.
        self._caller_end_ms = None if end is None else max(previous_end or 0, end)
        loop = asyncio.get_running_loop()
        speech.expires_at = loop.time() + _REQUEST_MAX_AGE
        self._emit_transcription(speech, final=False)
        if self._speech_timer is not None:
            self._speech_timer.cancel()
        self._speech_timer = loop.call_later(_SPEECH_GAP, self._finish_speech)

    def _emit_transcription(self, speech: _Speech, *, final: bool) -> None:
        self.emit(
            "input_audio_transcription_completed",
            llm.InputTranscriptionCompleted(
                item_id=speech.id,
                transcript=speech.text,
                is_final=final,
                turn_started_at=speech.started_at,
            ),
        )

    def _finish_speech(self, *, settle: bool = True) -> None:
        if self._speech_timer is not None:
            self._speech_timer.cancel()
            self._speech_timer = None
        speech, self._speech = self._speech, None
        if speech is None:
            return
        if self._closing:
            # Preserve received text in the normal transcript path, without speech feedback or authority.
            self._emit_transcription(speech, final=True)
            return
        self._settled_speech = speech if settle and speech.verified and self._caller_source() == speech.source else None
        self._emit_transcription(speech, final=True)
        self.emit("input_speech_stopped", llm.InputSpeechStoppedEvent(user_transcription_enabled=False))
        self._dispatch_caller_request()

    def _caller_source(self) -> tuple[str, str] | None:
        source = self._model._caller_speech_source
        return source() if source is not None else None

    def retire_caller_speech(self) -> None:
        """Discard authority without letting a late suffix of the old utterance become a new request."""
        self._settled_speech = None
        if self._speech is not None:
            self._speech.verified = False

    def _hint(self, identifier: str, offset: object) -> None:
        if identifier in self._delegation_ids:
            return
        self._delegation_ids.add(identifier)
        # Quietly acknowledge even a refused hint; OpenAI uses empty thinking to cancel auto-acknowledgment.
        self.append_thinking("", delegation_id=identifier)
        speech = self._speech or self._settled_speech
        source = self._caller_source()
        if speech is not None and (source is None or source != speech.source):
            self.retire_caller_speech()
            return
        if (
            speech is not None
            and speech.verified
            and speech.delegation_id is None
            and asyncio.get_running_loop().time() < speech.expires_at
            and type(offset) is int
            and speech.start_ms is not None
            and speech.end_ms is not None
            and speech.start_ms <= offset <= speech.end_ms + _REQUEST_MAX_AGE * 1000
        ):
            speech.delegation_id = identifier
            self._dispatch_caller_request()

    def _dispatch_caller_request(self) -> None:
        speech = self._settled_speech
        if speech is None or speech.delegation_id is None:
            return
        self._settled_speech = None
        text = speech.text
        if (
            asyncio.get_running_loop().time() >= speech.expires_at
            or speech.source is None
            or self._caller_source() != speech.source
        ):
            return
        normalized = " ".join(re.findall(r"[^\W_]+(?:'[^\W_]+)*", text.lower().replace("\u2019", "'")))
        if normalized and not _ACKNOWLEDGMENT.fullmatch(normalized):
            caller = SettledCallerRequest(text, speech.expires_at, speech.source)
            self.emit("caller_delegation", speech.delegation_id, caller)

    def append_instructions(self, text: str, *, delegation_id: str | None = None) -> None:
        """Append a standing rule without replaying or replacing session instructions."""
        self._append("session.instructions.append", text, delegation_id)

    def append_thinking(self, text: str, *, delegation_id: str | None = None) -> None:
        """Append quiet context or acknowledge a hint without asking Live to speak."""
        self._append("session.thinking.append", text, delegation_id)

    def append_commentary(self, text: str, *, delegation_id: str | None = None) -> None:
        """Send spoken commentary, optionally tied to one client delegation."""
        self._append("session.commentary.append", text, delegation_id)

    def _append(self, kind: str, text: str, delegation_id: str | None) -> None:
        if self._closing:
            return
        event = {"type": kind, "event_id": uuid4().hex, "content": text, "delegation_id": delegation_id}
        if len(self._pending) >= _MAX_PENDING_COMMANDS:
            self._fail(ConnectionError("GPT-Live WebRTC control queue is full"))
            return
        self._pending.append(event)
        self._flush_commands()

    def _flush_commands(self) -> None:
        try:
            while self.video_ready and self._pending:
                self._send(self._pending.popleft())
        except Exception as error:
            self._fail(error)

    def _send(self, event: dict[str, Any]) -> None:
        channel = self._channel
        data = json.dumps(event)
        if channel is None or channel.readyState != "open" or channel.bufferedAmount + len(data) > _MAX_CONTROL_BYTES:
            msg = "GPT-Live WebRTC event channel is unavailable"
            raise ConnectionError(msg)
        channel.send(data)
        # The plugin emits from its send loop, after append_commentary has returned to the caller.
        asyncio.get_running_loop().call_soon(self.emit, "openai_client_event_queued", event)

    def _generate_reply(
        self,
        *,
        instructions: NotGivenOr[str] = NOT_GIVEN,
        tool_choice: NotGivenOr[llm.ToolChoice] = NOT_GIVEN,  # noqa: ARG002 - DuplexSession hook.
        tools: NotGivenOr[list[llm.Tool]] = NOT_GIVEN,  # noqa: ARG002 - DuplexSession hook.
    ) -> None:
        if self._closing:
            msg = "GPT-Live WebRTC session is closed"
            raise llm.RealtimeError(msg)
        # The Live typed-input guide uses thinking.append to ask for an immediate spoken reply.
        text = instructions if is_given(instructions) else ""
        self.append_thinking(f"{text}\nReply aloud now, then pause and listen.")

    async def _update_instructions(self, instructions: str) -> None:
        if self._configured.is_set() and instructions != self._instructions:
            msg = "GPT-Live WebRTC instructions cannot be replaced; use append_instructions"
            raise llm.RealtimeError(msg)
        self._instructions = instructions

    async def _append_items(self, items: list[llm.ChatItem]) -> None:
        # AgentSession owns its local transcript; do not send chat history or images to Live.
        pass

    async def _update_tools(self, tools: list[llm.Tool]) -> None:
        if tools:
            msg = "GPT-Live WebRTC uses client delegation and cannot register tools"
            raise llm.RealtimeError(msg)

    def _update_options(self, *, tool_choice: NotGivenOr[llm.ToolChoice | None] = NOT_GIVEN) -> None:
        pass

    def _emit_error(self, error: Exception) -> None:
        self.emit(
            "error",
            llm.RealtimeModelError(timestamp=time.time(), label=self._model.label, error=error, recoverable=False),
        )

    def _fail(self, error: Exception) -> None:
        if not self._closing:
            self._begin_close()
            self._emit_error(error)

    def _begin_close(self, *, graceful: bool = False) -> asyncio.Task[None]:
        if self._close_task is None:
            graceful = graceful and self.video_ready
            self._closing = True
            self._started.set()
            self._screen.stop()
            if graceful:
                # The peer must keep receiving paced Opus until the final usage receipt or timeout.
                self._mic.silence()
            else:
                self._mic.stop()
            while not self._audio.empty():
                self._audio.recv_nowait()
            self._audio.close()
            self._pending.clear()
            self.retire_caller_speech()
            self._finish_speech()
            self._close_task = asyncio.create_task(self._close(graceful=graceful), name="gpt-live-webrtc-close")
        return self._close_task

    def stop(self) -> None:
        """Fence real media immediately and leave provider usage subscribed during graceful close."""
        self._begin_close(graceful=True)

    async def aclose(self) -> None:
        """Fence media now, then await at most one final provider usage receipt."""
        await asyncio.shield(self._begin_close(graceful=True))

    async def _close(self, *, graceful: bool) -> None:
        try:
            await super().aclose()
            if self._start_task is not None:
                await aio.cancel_and_wait(self._start_task)
            if graceful and not self._provider_closed.is_set():
                with suppress(Exception):  # A missing receipt is not final usage; always release the peer.
                    self._send({"type": "session.close", "event_id": uuid4().hex})
                    async with asyncio.timeout(_CLOSE_TIMEOUT):
                        await self._provider_closed.wait()
        finally:
            self._mic.stop()
            if self._audio_task is not None:
                await aio.cancel_and_wait(self._audio_task)
            if self._peer is not None:
                await self._peer.close()
            self._model._sessions.discard(self)
