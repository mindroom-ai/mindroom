"""PCM transport with actual LiveKit playback events, without a room or hardware."""

from __future__ import annotations

import asyncio
from array import array
from types import SimpleNamespace
from typing import TYPE_CHECKING

import pytest

from mindroom.matrix_rtc import ws_bridge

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


@pytest.mark.parametrize("cascaded", [False, True])
async def test_headless_agents_share_provider_and_final_turn_hooks(
    cascaded: bool,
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
    if cascaded:
        options = CascadedVoiceAgentOptions(
            stt=SpeechServiceOptions("openai", "whisper-1", "test"),
            tts=SpeechServiceOptions("openai", "gpt-4o-mini-tts", "test"),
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
        assert (bridge._session.output.transcription is not None) == cascaded
    finally:
        await bridge.aclose()
