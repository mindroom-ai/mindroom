"""PCM transport with actual LiveKit playback events, without a room or hardware."""

from __future__ import annotations

import asyncio
from array import array
from types import SimpleNamespace
from typing import TYPE_CHECKING

import pytest

from mindroom.matrix_rtc import ws_bridge
from mindroom.model_defaults import OPENAI_BASE_URL_DEFAULT, OPENAI_TTS

if TYPE_CHECKING:
    from livekit.agents.voice.io import PlaybackProgressedEvent, PlaybackStartedEvent

rtc = pytest.importorskip("livekit.rtc")
pytestmark = pytest.mark.asyncio


async def test_input_bounds_latency_and_paces_muted_live_audio() -> None:
    """Variable packet sizes are reassembled; backlog and muted speech cannot replay later."""
    audio = ws_bridge._WebSocketAudioInput()
    for sample in range(55):
        pcm = sample.to_bytes(2, "little") * 320
        audio.push_pcm(pcm[:200])
        audio.push_pcm(pcm[200:])
    first = await anext(audio)
    assert (first.sample_rate, first.num_channels, first.samples_per_channel) == (16_000, 1, 320)
    assert first.data[0] == 5
    await audio.aclose()
    with pytest.raises(StopAsyncIteration):
        await anext(audio)

    live = ws_bridge._WebSocketAudioInput(continuous_audio=True)
    live.push_pcm(b"\x01\x00" * 320)
    assert (await anext(live)).data[0] == 1
    live.set_muted(muted=True)
    live.push_pcm(b"\xff\x00" * 320)
    assert not any((await anext(live)).data)
    live.set_muted(muted=False)
    assert not any((await anext(live)).data)
    await live.aclose()


async def test_live_mic_cadence_does_not_accumulate_late_wakeups(monkeypatch: pytest.MonkeyPatch) -> None:
    """A sustained 20 ms stream stays current even with a 1 ms overshoot on each scheduled wakeup."""
    audio = ws_bridge._WebSocketAudioInput(continuous_audio=True)
    now, next_sample = 10.0, 1

    def supply_frames() -> None:
        nonlocal next_sample
        while 10.0 + (next_sample - 1) * 0.02 <= now:
            audio.push_pcm(next_sample.to_bytes(2, "little") * 320)
            next_sample += 1

    async def sleep(delay: float) -> None:
        nonlocal now
        now += delay + 0.001
        supply_frames()

    monkeypatch.setattr(
        ws_bridge,
        "asyncio",
        SimpleNamespace(get_running_loop=lambda: SimpleNamespace(time=lambda: now), sleep=sleep),
    )
    supply_frames()
    for sample in range(1, 3001):
        assert (await anext(audio)).data[0] == sample
        assert now - (10.0 + (sample - 1) * 0.02) < 0.002
    await audio.aclose()


async def test_output_resamples_with_playout_and_interrupts() -> None:
    """Stereo provider audio becomes fixed mono frames; acks only affect the current segment."""
    controls: list[dict] = []
    frames: list[bytes] = []
    output = ws_bridge._WebSocketAudioOutput(controls.append, frames.append)
    starts: list[PlaybackStartedEvent] = []
    progress: list[PlaybackProgressedEvent] = []
    output.audio.on("playback_started", starts.append)
    output.audio.on("playback_progressed", progress.append)
    data = array("h", [200, 400] * 1200).tobytes()
    await output.audio.capture_frame(rtc.AudioFrame(data, 24_000, 2, 1200))
    output.audio.flush()
    assert [len(frame) for frame in frames] == [640] * 3
    assert int.from_bytes(frames[1][100:102], "little", signed=True) == pytest.approx(300, abs=2)
    assert controls == [
        {"type": "output_segment", "segment_id": 1, "event": "start"},
        {"type": "output_segment", "segment_id": 1, "event": "flush"},
    ]
    output.handle_playout_ack(1, "started", 0)
    output.handle_playout_ack(1, "progressed", 320)
    output.handle_playout_ack(1, "finished", 960)
    assert len(starts) == 1
    assert progress[0].duration == 0.02
    assert (await output.audio.wait_for_playout()).playback_position == 0.06

    frame = rtc.AudioFrame(bytes(640), 16_000, 1, 320)
    await output.audio.capture_frame(frame)
    output.handle_playout_ack(1, "finished", 960)
    output.audio.clear_buffer()
    assert controls[-1] == {"type": "clear_output", "segment_id": 2}
    await output.audio.capture_frame(frame)
    assert len(frames) == 4  # No audio leaks after clear but before the SDK's flush.
    output.handle_playout_ack(2, "interrupted", 320)
    assert (await output.audio.wait_for_playout()).interrupted
    output.audio.flush()
    await output.aclose()


async def test_output_paces_a_long_reply_to_client_progress() -> None:
    """A burst of 45 seconds stays at most 12 seconds ahead, even within a large provider frame."""
    sent: list[bytes] = []
    controls: list[dict] = []
    output = ws_bridge._WebSocketAudioOutput(controls.append, sent.append)
    expected = [sample.to_bytes(2, "little") * 320 for sample in range(2250)]

    async def generate() -> None:
        # Use 500 ms chunks to exercise pacing within a multi-packet capture.
        for start in range(0, len(expected), 25):
            await output.audio.capture_frame(rtc.AudioFrame(b"".join(expected[start : start + 25]), 16_000, 1, 8000))
        output.audio.flush()

    producer = asyncio.create_task(generate())
    try:
        await asyncio.sleep(0)
        assert len(sent) == 600
        assert not producer.done()
        output.handle_playout_ack(2, "progressed", 16_000)  # A stale or wrong segment earns no credit.
        await asyncio.sleep(0)
        assert len(sent) == 600
        for played in range(5, 1651, 5):
            output.handle_playout_ack(1, "progressed", played * 320)
            await asyncio.sleep(0)
            assert len(sent) == played + 600
        async with asyncio.timeout(1):
            await producer
        assert sent == expected
        assert controls[-1] == {"type": "output_segment", "segment_id": 1, "event": "flush"}
        output.handle_playout_ack(1, "finished", 45 * 16_000)
        assert (await output.audio.wait_for_playout()).playback_position == 45
    finally:
        producer.cancel()
        await output.aclose()
        await asyncio.gather(producer, return_exceptions=True)


@pytest.mark.parametrize("stop", ["clear", "close", "cancel"])
async def test_output_unblocks_when_a_paced_segment_stops(stop: str) -> None:
    """A blocked packet never escapes its interrupted segment or prevents the next turn."""
    controls: list[dict] = []
    sent: list[bytes] = []
    output = ws_bridge._WebSocketAudioOutput(controls.append, sent.append)
    await output.audio.capture_frame(rtc.AudioFrame(bytes(640 * 600), 16_000, 1, 320 * 600))
    stale = rtc.AudioFrame(b"\x01\x00" * 320, 16_000, 1, 320)
    pending = asyncio.create_task(output.audio.capture_frame(stale))
    try:
        await asyncio.sleep(0)
        assert not pending.done()
        if stop == "clear":
            output.audio.clear_buffer()
            assert controls[-1] == {"type": "clear_output", "segment_id": 1}
        elif stop == "close":
            await output.aclose()
        else:
            pending.cancel()
        # Wait for capture to exit before any final acknowledgement can arrive.
        await asyncio.sleep(0)
        assert pending.done()
        if stop == "cancel":
            assert pending.cancelled()
        else:
            pending.result()
        assert len(sent) == 600

        if stop == "clear":
            output.audio.flush()
            output.handle_playout_ack(1, "interrupted", 320)
            output.handle_playout_ack(1, "progressed", 16_000)
            await output.audio.capture_frame(rtc.AudioFrame(b"\x02\x00" * 320, 16_000, 1, 320))
            assert controls[-1] == {"type": "output_segment", "segment_id": 2, "event": "start"}
            assert sent[600:] == [b"\x02\x00" * 320]
    finally:
        pending.cancel()
        await output.aclose()
        await asyncio.gather(pending, return_exceptions=True)


async def test_output_flush_waits_for_credit_before_sending_the_tail() -> None:
    """Even a padded final packet obeys the window; the flush marker follows it on the wire."""
    wire: list[bytes | dict[str, object]] = []
    output = ws_bridge._WebSocketAudioOutput(wire.append, wire.append)
    await output.audio.capture_frame(rtc.AudioFrame(bytes(640 * 600) + b"\x07\x00", 16_000, 1, 320 * 600 + 1))
    output.audio.flush()
    assert len(wire) == 601  # Segment start and 600 PCM packets, but no tail or flush marker yet.
    output.handle_playout_ack(1, "progressed", 319)
    assert len(wire) == 601
    output.handle_playout_ack(1, "progressed", 320)
    assert wire[601:] == [b"\x07\x00" + bytes(638), {"type": "output_segment", "segment_id": 1, "event": "flush"}]
    output.handle_playout_ack(1, "finished", 320 * 601)
    assert not (await output.audio.wait_for_playout()).interrupted
    await output.aclose()


async def test_output_interrupts_if_playout_progress_stalls(monkeypatch: pytest.MonkeyPatch) -> None:
    """A connected client that never acknowledges playout does not pin a long provider turn."""
    monkeypatch.setattr(ws_bridge, "_MAX_OUTPUT_AHEAD_SAMPLES", 320)
    monkeypatch.setattr(ws_bridge, "_PLAYOUT_ACK_GRACE_S", 0)
    wire: list[bytes | dict[str, object]] = []
    output = ws_bridge._WebSocketAudioOutput(wire.append, wire.append)
    try:
        async with asyncio.timeout(1):
            await output.audio.capture_frame(rtc.AudioFrame(bytes(1280), 16_000, 1, 640))
            assert wire == [
                {"type": "output_segment", "segment_id": 1, "event": "start"},
                bytes(640),
                {"type": "clear_output", "segment_id": 1},
            ]
            assert (await output.audio.wait_for_playout()).interrupted
    finally:
        await output.aclose()


@pytest.mark.parametrize("settle", ["interrupted", "finished", "timeout", "close"])
async def test_clear_output_uses_final_playout_position(settle: str) -> None:
    """Server interruption waits for the client's exact position, but never wedges playout."""
    controls: list[dict] = []
    output = ws_bridge._WebSocketAudioOutput(controls.append, lambda _: None)
    frame = rtc.AudioFrame(bytes(640), 16_000, 1, 320)
    for _ in range(50):
        await output.audio.capture_frame(frame)
    output.audio.flush()
    output.handle_playout_ack(1, "progressed", 3200)
    output.audio.clear_buffer()
    output.audio.clear_buffer()
    assert controls.count({"type": "clear_output", "segment_id": 1}) == 1
    playback = asyncio.create_task(output.audio.wait_for_playout())
    await asyncio.sleep(0)
    assert not playback.done()
    if settle == "close":
        await output.aclose()
    elif settle != "timeout":
        output.handle_playout_ack(1, settle, 12800)
    async with asyncio.timeout(1):
        result = await playback
    assert result.interrupted
    assert result.playback_position == (0.2 if settle in {"close", "timeout"} else 0.8)
    await output.aclose()


async def test_missing_playout_ack_never_holds_sdk_open(monkeypatch: pytest.MonkeyPatch) -> None:
    """A client which never acknowledges playback cannot wedge a provider turn or hangup."""
    monkeypatch.setattr(ws_bridge, "_PLAYOUT_ACK_GRACE_S", 0)
    output = ws_bridge._WebSocketAudioOutput(lambda _: None, lambda _: None)
    await output.audio.capture_frame(rtc.AudioFrame(bytes(640), 16_000, 1, 320))
    output.audio.flush()
    async with asyncio.timeout(1):
        assert (await output.audio.wait_for_playout()).playback_position == 0.02
    await output.aclose()


@pytest.mark.parametrize(
    "tts_model",
    [
        pytest.param(None, id="realtime"),
        pytest.param(OPENAI_TTS, id="default-tts"),
        pytest.param("gpt-4o-mini-tts", id="explicit-hosted-tts"),
    ],
)
async def test_headless_agents_share_provider_and_final_turn_hooks(
    tts_model: str | None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exercise both builders and their real SDK event emitter, with only session startup replaced."""
    from unittest.mock import AsyncMock  # noqa: PLC0415

    from livekit.agents import AgentSession  # noqa: PLC0415
    from livekit.agents.llm import ChatMessage  # noqa: PLC0415
    from livekit.agents.voice.events import AgentStateChangedEvent, ConversationItemAddedEvent  # noqa: PLC0415

    from mindroom.matrix_rtc.voice_agent import (  # noqa: PLC0415
        CascadedVoiceAgentOptions,
        SpeechServiceOptions,
        VoiceAgentOptions,
    )

    states: list[str] = []
    captions: list[tuple[str, str]] = []
    saved: list[tuple[str, str]] = []
    bridge = ws_bridge.WebSocketVoiceBridge(
        on_control_event=lambda _: None,
        on_audio_frame=lambda _: None,
        on_state_changed=states.append,
        on_transcript=lambda role, text: captions.append((role, text)),
    )
    bridge.set_muted(muted=True)  # A mute can arrive while provider setup is still in progress.

    async def start(session: AgentSession, agent: object) -> None:
        assert agent is not None
        assert session.input.audio is not None
        assert session.output.audio is not None
        if tts_model is not None:
            assert session.tts is not None
            assert session.tts.model == tts_model
        bridge.push_audio(b"\x01\x00" * 320)
        assert not any((await anext(session.input.audio)).data)
        session.emit("agent_state_changed", AgentStateChangedEvent(old_state="listening", new_state="thinking"))
        session.emit(
            "conversation_item_added",
            ConversationItemAddedEvent(item=ChatMessage(role="user", content=["Hi"])),
        )

    def record(role: str, text: str, _: float) -> None:
        saved.append((role, text))

    monkeypatch.setattr(AgentSession, "start", start)
    options: CascadedVoiceAgentOptions | VoiceAgentOptions
    if tts_model is not None:
        options = CascadedVoiceAgentOptions(
            stt=SpeechServiceOptions("openai", "whisper-1", "test"),
            tts=SpeechServiceOptions("openai", tts_model, "test", base_url=OPENAI_BASE_URL_DEFAULT),
            respond=AsyncMock(),
            on_conversation_turn=record,
        )
    else:
        options = VoiceAgentOptions("Test", "gpt-realtime", "test", on_conversation_turn=record)
    try:
        await bridge.start_agent(options)
        bridge.set_speaking_rate(1.1)
        assert captions == saved == [("user", "Hi")]
        assert states == ["connecting", "thinking"]
        assert (bridge._session.output.transcription is not None) == (tts_model is not None)
    finally:
        await bridge.aclose()
