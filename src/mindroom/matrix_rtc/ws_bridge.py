"""Headless voice-agent media for a direct WebSocket call."""

from __future__ import annotations

import asyncio
import time
from array import array
from collections import deque
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING

from mindroom.matrix_rtc.live_voice_agent import LiveVoiceSession
from mindroom.matrix_rtc.voice_agent import CascadedVoiceAgentOptions, LiveVoiceAgentOptions

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

    from livekit import rtc
    from livekit.agents import Agent, AgentSession
    from livekit.agents.voice.events import AgentStateChangedEvent
    from livekit.agents.voice.io import AudioInput

    from mindroom.matrix_rtc.voice_agent import CallVoiceAgentOptions

__all__ = [
    "WS_AUDIO_CHANNELS",
    "WS_AUDIO_FRAME_MS",
    "WS_AUDIO_SAMPLE_RATE",
    "WS_MAX_INPUT_AUDIO_BYTES",
    "WS_MAX_OUTPUT_AHEAD_FRAMES",
    "WebSocketVoiceBridge",
]

WS_AUDIO_SAMPLE_RATE = 16_000
WS_AUDIO_CHANNELS = 1
WS_AUDIO_FRAME_MS = 20
_AUDIO_FRAME_BYTES = 640
WS_MAX_INPUT_AUDIO_BYTES = 6_400
WS_MAX_OUTPUT_AHEAD_FRAMES = 12_000 // WS_AUDIO_FRAME_MS  # 12 seconds of 20 ms wire packets.
_SAMPLES_PER_FRAME = _AUDIO_FRAME_BYTES // 2
_MAX_OUTPUT_AHEAD_SAMPLES = WS_MAX_OUTPUT_AHEAD_FRAMES * _SAMPLES_PER_FRAME
_FRAME_SECONDS = WS_AUDIO_FRAME_MS / 1000
_SILENCE = bytes(_AUDIO_FRAME_BYTES)
_PLAYOUT_ACK_GRACE_S = 3.0
_CLEAR_ACK_GRACE_S = 0.4


class _WebSocketAudioInput:
    """Reframe microphone packets, bounding queued speech to one second."""

    def __init__(self, *, continuous_audio: bool = False) -> None:
        from livekit.agents.voice.io import AudioInput  # noqa: PLC0415

        class _Input(AudioInput):
            async def __anext__(audio: AudioInput) -> rtc.AudioFrame:  # noqa: N805
                return await anext(self)

        self.audio = _Input(label="MindRoomWebSocketInput")
        self._continuous = continuous_audio
        self._frames: deque[bytes] = deque(maxlen=50)
        self._partial = b""
        self._changed = asyncio.Event()
        self._next_frame = 0.0
        self._muted = self._closed = False

    def push_pcm(self, pcm: bytes) -> None:
        """Queue a validated PCM16LE packet, dropping old audio under load."""
        if self._muted or self._closed:
            return
        data = self._partial + pcm
        size = len(data) // _AUDIO_FRAME_BYTES * _AUDIO_FRAME_BYTES
        self._frames.extend(data[i : i + _AUDIO_FRAME_BYTES] for i in range(0, size, _AUDIO_FRAME_BYTES))
        self._partial = data[size:]
        self._changed.set()

    def set_muted(self, *, muted: bool) -> None:
        """Discard buffered speech and feed silence while muted, even if the client stops sending."""
        self._muted = muted
        if muted:
            self._frames.clear()
            self._partial = b""
        self._changed.set()

    async def __anext__(self) -> rtc.AudioFrame:
        """Read the next paced or buffered microphone frame."""
        from livekit import rtc  # noqa: PLC0415

        loop = asyncio.get_running_loop()
        while not self._closed:
            if self._continuous or self._muted:
                now = loop.time()
                if (delay := self._next_frame - now) > 0:
                    await asyncio.sleep(delay)
                    continue
                # Carry ordinary late wakeups forward; rebase after a missed frame instead of bursting.
                if self._next_frame < now - _FRAME_SECONDS:
                    self._next_frame = now
                self._next_frame += _FRAME_SECONDS
            elif not self._frames:
                self._changed.clear()
                await self._changed.wait()
                continue
            pcm = self._frames.popleft() if self._frames else _SILENCE
            return rtc.AudioFrame(pcm, WS_AUDIO_SAMPLE_RATE, WS_AUDIO_CHANNELS, _SAMPLES_PER_FRAME)
        raise StopAsyncIteration

    async def aclose(self) -> None:
        """Wake the input consumer and stop supplying audio."""
        self._closed = True
        self.set_muted(muted=True)


@dataclass
class _Segment:
    id: int
    sent_samples: int = 0
    played_samples: int = 0
    started_at: float | None = None
    timeout: asyncio.TimerHandle | None = None  # Set by flush or clear; still accepting audio otherwise.
    clearing: bool = False
    changed: asyncio.Event = field(default_factory=asyncio.Event)
    flush_tail: bytes = b""  # Final resampler/padding packets may still need client playout credit.

    @property
    def available_samples(self) -> int:
        return _MAX_OUTPUT_AHEAD_SAMPLES - (self.sent_samples - self.played_samples)


class _WebSocketAudioOutput:
    """Bound PCM sent ahead of the client's playout and settle the SDK's wait on ack, clear, close or timeout."""

    def __init__(
        self,
        on_control_event: Callable[[dict[str, object]], None],
        on_audio_frame: Callable[[bytes], None],
    ) -> None:
        from livekit.agents.voice.io import AudioOutput, AudioOutputCapabilities  # noqa: PLC0415

        class _Output(AudioOutput):
            async def capture_frame(audio, frame: rtc.AudioFrame) -> None:  # noqa: N805
                if self._discard_until_flush:
                    return
                if self._segment is not None and self._segment.timeout is not None:
                    await audio.wait_for_playout()
                if self._closed or self._discard_until_flush:
                    return
                await super().capture_frame(frame)
                await self._capture(frame)

            def flush(audio) -> None:  # noqa: N805
                super().flush()
                self._flush()

            def clear_buffer(audio) -> None:  # noqa: N805
                self._clear()

        self.audio = _Output(
            label="MindRoomWebSocketOutput",
            capabilities=AudioOutputCapabilities(pause=False),
            sample_rate=WS_AUDIO_SAMPLE_RATE,
        )
        self._control = on_control_event
        self._send = on_audio_frame
        self._segment: _Segment | None = None
        self._next_id = 1
        self._discard_until_flush = self._closed = False
        self._resampler: rtc.AudioResampler | None = None
        self._sample_rate = WS_AUDIO_SAMPLE_RATE
        self._partial = b""

    async def _capture(self, frame: rtc.AudioFrame) -> None:
        if (segment := self._segment) is None:
            segment = self._segment = _Segment(self._next_id)
            self._next_id += 1
            self._segment_event(segment, "start")
        for data in self._resample(frame):
            for packet in self._packets(data.data.tobytes()):
                if not await self._wait_for_credit(segment):
                    return
                self._send_packet(segment, packet)

    async def _wait_for_credit(self, segment: _Segment) -> bool:
        while self._segment is segment and segment.timeout is None:
            if segment.available_samples >= _SAMPLES_PER_FRAME:
                return True
            segment.changed.clear()
            try:
                async with asyncio.timeout(_MAX_OUTPUT_AHEAD_SAMPLES / WS_AUDIO_SAMPLE_RATE + _PLAYOUT_ACK_GRACE_S):
                    await segment.changed.wait()
            except TimeoutError:
                # A stalled/non-acknowledging client must not pin the provider mid-turn indefinitely.
                if self._segment is segment and segment.timeout is None:
                    self._clear()
                return False
        return False

    def _resample(self, frame: rtc.AudioFrame) -> list[rtc.AudioFrame]:
        from livekit import rtc  # noqa: PLC0415

        frames: list[rtc.AudioFrame] = []
        if frame.num_channels != WS_AUDIO_CHANNELS:
            samples, n = frame.data, frame.num_channels
            mono = array("h", (sum(samples[i : i + n]) // n for i in range(0, len(samples), n)))
            frame = rtc.AudioFrame(mono.tobytes(), frame.sample_rate, WS_AUDIO_CHANNELS, frame.samples_per_channel)
        if frame.sample_rate != self._sample_rate:
            frames = self._drain_resampler()
            self._sample_rate = frame.sample_rate
            if self._sample_rate != WS_AUDIO_SAMPLE_RATE:
                self._resampler = rtc.AudioResampler(self._sample_rate, WS_AUDIO_SAMPLE_RATE)
        frames.extend(self._resampler.push(frame) if self._resampler is not None else (frame,))
        return frames

    def _drain_resampler(self) -> list[rtc.AudioFrame]:
        resampler, self._resampler = self._resampler, None
        return resampler.flush() if resampler is not None else []

    def _packets(self, pcm: bytes) -> Iterator[bytes]:
        data = self._partial + pcm
        size = len(data) // _AUDIO_FRAME_BYTES * _AUDIO_FRAME_BYTES
        self._partial = data[size:]
        for i in range(0, size, _AUDIO_FRAME_BYTES):
            yield data[i : i + _AUDIO_FRAME_BYTES]

    def _send_packet(self, segment: _Segment, packet: bytes) -> None:
        segment.sent_samples += _SAMPLES_PER_FRAME
        self._send(packet)

    def _segment_event(self, segment: _Segment, event: str) -> None:
        self._control({"type": "output_segment", "segment_id": segment.id, "event": event})

    def _flush(self) -> None:
        self._discard_until_flush = False
        if (segment := self._segment) is None or segment.timeout is not None:
            return
        tail = self._partial + b"".join(data.data.tobytes() for data in self._drain_resampler())
        self._partial = b""
        self._sample_rate = WS_AUDIO_SAMPLE_RATE
        segment.flush_tail = tail + bytes(-len(tail) % _AUDIO_FRAME_BYTES)
        self._send_flush_tail(segment)
        segment.changed.set()

    def _send_flush_tail(self, segment: _Segment) -> None:
        # The SDK's flush is synchronous; an ack can release the remaining tail without exceeding the window.
        credit_bytes = segment.available_samples // _SAMPLES_PER_FRAME * _AUDIO_FRAME_BYTES
        size = min(credit_bytes, len(segment.flush_tail))
        for i in range(0, size, _AUDIO_FRAME_BYTES):
            self._send_packet(segment, segment.flush_tail[i : i + _AUDIO_FRAME_BYTES])
        segment.flush_tail = segment.flush_tail[size:]
        if segment.timeout is not None:
            segment.timeout.cancel()
        segment.timeout = asyncio.get_running_loop().call_later(
            (segment.sent_samples - segment.played_samples) / WS_AUDIO_SAMPLE_RATE + _PLAYOUT_ACK_GRACE_S,
            self._ack_timed_out,
            segment.id,
        )
        if not segment.flush_tail:
            self._segment_event(segment, "flush")

    def _ack_timed_out(self, segment_id: int) -> None:
        if (segment := self._segment) is not None and segment.id == segment_id:
            if segment.clearing:
                self._finish(segment, interrupted=True)
            elif segment.flush_tail:
                self._clear()
            else:
                self.handle_playout_ack(segment_id, "finished", segment.sent_samples)

    def handle_playout_ack(self, segment_id: int, event: str, played_samples: int) -> None:
        """Update monotonically, ignoring stale segment IDs and never counting unsent samples."""
        segment = self._segment
        if segment is None or segment.id != segment_id:
            return
        played = min(played_samples, segment.sent_samples)
        advanced = played > segment.played_samples
        if segment.started_at is None and (played > 0 or event == "started"):
            segment.started_at = time.time() - played / WS_AUDIO_SAMPLE_RATE
            self.audio.on_playback_started(created_at=segment.started_at)
        if segment.started_at is not None and advanced:
            offset = segment.played_samples / WS_AUDIO_SAMPLE_RATE
            duration = (played - segment.played_samples) / WS_AUDIO_SAMPLE_RATE
            segment.played_samples = played
            segment.changed.set()
            self.audio.on_playback_progressed(started_at=segment.started_at + offset, offset=offset, duration=duration)
        if event == "interrupted":
            self._clear()
            self._finish(segment, interrupted=True)
        elif segment.flush_tail:
            if advanced:
                self._send_flush_tail(segment)
        elif event == "finished" and segment.timeout is not None:
            self._finish(segment, interrupted=segment.clearing)

    def _clear(self) -> None:
        if (segment := self._segment) is None or segment.clearing:
            return
        self._discard_until_flush = segment.timeout is None
        if segment.timeout is not None:
            segment.timeout.cancel()
        segment.clearing = True
        segment.flush_tail = b""
        segment.timeout = asyncio.get_running_loop().call_later(_CLEAR_ACK_GRACE_S, self._ack_timed_out, segment.id)
        segment.changed.set()
        self._control({"type": "clear_output", "segment_id": segment.id})

    def _finish(self, segment: _Segment, *, interrupted: bool) -> None:
        if segment.timeout is not None:
            segment.timeout.cancel()
        self._segment = self._resampler = None
        self._sample_rate = WS_AUDIO_SAMPLE_RATE
        self._partial = b""
        segment.changed.set()
        self.audio.on_playback_finished(
            playback_position=segment.played_samples / WS_AUDIO_SAMPLE_RATE,
            interrupted=interrupted,
        )

    async def aclose(self) -> None:
        """Interrupt any outstanding playout before closing the SDK session."""
        self._closed = True
        if (segment := self._segment) is not None:
            self._finish(segment, interrupted=True)


class WebSocketVoiceBridge(LiveVoiceSession):
    """Drive any MindRoom voice agent over socket audio instead of a LiveKit room."""

    def __init__(
        self,
        *,
        on_control_event: Callable[[dict[str, object]], None],
        on_audio_frame: Callable[[bytes], None],
        on_state_changed: Callable[[str], None],
        on_transcript: Callable[[str, str], None],
    ) -> None:
        super().__init__()
        self._control = on_control_event
        self._send = on_audio_frame
        self._on_state_changed = on_state_changed
        self._on_transcript = on_transcript
        self._input: _WebSocketAudioInput | None = None
        self._output: _WebSocketAudioOutput | None = None
        self._muted = False

    async def start_agent(self, options: CallVoiceAgentOptions) -> None:
        """Start the selected speech backend with socket audio attached to the SDK."""
        self._on_state_changed("connecting")
        if isinstance(options, LiveVoiceAgentOptions):
            await self._start_live_agent(options)
        elif isinstance(options, CascadedVoiceAgentOptions):
            await self._start_cascaded_agent(options)
        else:
            await self._start_realtime_agent(options)

    async def _start_session(self, session: AgentSession, agent: Agent, options: CallVoiceAgentOptions) -> None:
        self._session = session
        self._input = _WebSocketAudioInput(continuous_audio=isinstance(options, LiveVoiceAgentOptions))
        self._input.set_muted(muted=self._muted)
        self._output = _WebSocketAudioOutput(self._control, self._send)
        session.input.audio = self._input.audio
        session.output.audio = self._output.audio
        on_turn = options.on_conversation_turn

        def record_turn(role: str, text: str, spoken_at: float) -> None:
            if on_turn is not None:
                on_turn(role, text, spoken_at)
            if role in {"user", "assistant"}:
                self._on_transcript(role, text)

        def state_changed(event: AgentStateChangedEvent) -> None:
            state = {"initializing": "connecting", "idle": "listening"}.get(event.new_state, event.new_state)
            self._on_state_changed(state)

        self._register_session_listeners(session, replace(options, on_conversation_turn=record_turn))
        session.on("agent_state_changed", state_changed)
        await session.start(agent)
        await self._prepare_session_output(session, options)

    def push_audio(self, pcm: bytes) -> None:
        """Deliver microphone bytes to the agent."""
        if self._input is not None:
            self._input.push_pcm(pcm)

    def set_muted(self, *, muted: bool) -> None:
        """Mute or unmute the microphone, retaining the choice during provider startup."""
        self._muted = muted
        if self._input is not None:
            self._input.set_muted(muted=muted)

    def on_playout_ack(self, segment_id: int, event: str, played_samples: int) -> None:
        """Forward a client playback acknowledgement to the audio sink."""
        if self._output is not None:
            self._output.handle_playout_ack(segment_id, event, played_samples)

    def report_error(self, message: str) -> None:
        """Forward a provider notice already reduced to safe user-facing text."""
        self._control({"type": "error", "code": "provider_error", "message": message, "fatal": False})

    async def aclose(self) -> None:
        """Unblock all audio I/O, then drain the provider and its usage saves."""
        if self._input is not None:
            await self._input.aclose()
        if self._output is not None:
            await self._output.aclose()
        await super().aclose()
