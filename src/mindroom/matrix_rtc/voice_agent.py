"""LiveKit media bridges for realtime and cascaded MindRoom voice calls.

This is the media plane of a MatrixRTC call: it connects to the LiveKit SFU
with the credentials minted by the MatrixRTC Authorization Service, applies
per-participant frame-encryption keys, and drives a ``livekit-agents``
``AgentSession`` backed by either OpenAI realtime speech-to-speech or separate
STT, normal MindRoom agent, and TTS components.

The heavy ``livekit`` / ``livekit-agents`` dependencies are optional (the
``matrix_calls`` extra), so all imports happen inside functions.
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, replace
from functools import partial
from typing import TYPE_CHECKING, Any, cast
from uuid import uuid4

from mindroom.background_tasks import wait_for_future_until_complete
from mindroom.llm.usage import TokenCounts
from mindroom.logging_config import get_logger
from mindroom.tool_system.dependencies import check_deps_installed

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable
    from types import ModuleType

    from livekit import rtc
    from livekit.agents import Agent as LiveKitAgent
    from livekit.agents import AgentSession, APIConnectOptions, NotGivenOr
    from livekit.agents.llm import LLM, ChatContext, LLMStream, Tool, ToolChoice
    from livekit.agents.voice.events import (
        CloseEvent,
        ConversationItemAddedEvent,
        ErrorEvent,
        FunctionToolsExecutedEvent,
        SessionUsageUpdatedEvent,
        SpeechCreatedEvent,
        UserStateChangedEvent,
    )
    from livekit.agents.voice.io import AudioInput, AudioOutput
    from livekit.agents.voice.speech_handle import SpeechHandle
    from livekit.plugins.openai import TTS

    from mindroom.matrix_rtc.focus import SfuGrant
    from mindroom.matrix_rtc.live_relay import LiveRelay
    from mindroom.matrix_rtc.realtime_tts import RealtimeTTS

__all__ = [
    "MATRIX_CALLS_MODULES",
    "CallAgentResponse",
    "CallVoiceAgentOptions",
    "CascadedVoiceAgentOptions",
    "CascadedVoiceBridge",
    "LiveVoiceAgentOptions",
    "LiveVoiceUsage",
    "RealtimeCallUsage",
    "RealtimeVoiceBridge",
    "SpeechServiceOptions",
    "VoiceAgentOptions",
    "VoiceSession",
    "matrix_calls_dependencies_available",
]

logger = get_logger(__name__)

#: Frame-crypto settings mirroring Element Call's ``MatrixKeyProvider``
#: (``keyringSize: 256`` fits the 0-255 key indices, ``ratchetWindowSize: 10``).
_KEY_RING_SIZE = 256
_RATCHET_WINDOW_SIZE = 10
_SFU_CONNECT_TIMEOUT_S = 10.0
_SFU_CONNECT_CANCEL_TIMEOUT_S = 1.0
#: How long a caller's subscribed audio may stay undecryptable before the room
#: is told the agent cannot hear them; a key that arrives late cancels it.
_INBOUND_KEY_TIMEOUT_S = 15.0
#: How long the agent stays in the SFU room while nobody in the Matrix call roster is connected to it.
#: It outlasts an SFU reconnect and a caller who publishes membership before connecting media.
_CALLER_ABSENT_TIMEOUT_S = 60.0
#: The same wait once the Matrix call roster has emptied: a caller who hung up leaves the SFU
#: right after their membership, while one whose membership merely lapsed stays connected.
_VACATED_ROSTER_ABSENT_TIMEOUT_S = 2.0
_AUDIO_SAMPLE_RATE = 24_000
_AUDIO_CHANNELS = 1
_AUDIO_FRAME_SIZE_MS = 20
#: Keep at most 500 ms of recent microphone audio if Live stalls.
_LIVE_INPUT_MAX_BUFFERED_MS = 500
_CALL_TURN_CORRELATION_KEY = "mindroom_call_turn_id"
#: GPT-Live streams speech in real time, on average slightly slower, so the
#: output would hold almost nothing when the next 100 ms delta arrives. Each
#: delta that came late would then play as LiveKit's 10 ms blocks of digital
#: silence in the middle of a word, which the caller hears as crackling.
#: Playback therefore starts this long after the first audio of an utterance,
#: and again after the output ran dry, to keep a cushion for late deltas.
_LIVE_OUTPUT_PLAYOUT_LEAD_S = 0.1
#: An event-loop stall leaves the speech it held back queued to play late.
#: When the caller starts talking over more than this much queued speech, the
#: queue is discarded so they hear the model react instead of the late speech.
#: Up to this much, the cushion included, stays for GPT-Live to finish or yield on its own.
_LIVE_OUTPUT_MAX_QUEUED_S = 0.5


class _AudioFrameStream:
    """Convert LiveKit ``AudioFrameEvent`` items into mixer-ready frames."""

    def __init__(self, stream: rtc.AudioStream, participant_identity: str, track: rtc.RemoteTrack) -> None:
        self._stream = stream
        self.track = track
        self._participant_identity = participant_identity
        self.last_received: float | None = None

    def __aiter__(self) -> _AudioFrameStream:
        return self

    async def __anext__(self) -> rtc.AudioFrame:
        frame = (await self._stream.__anext__()).frame
        if self.last_received is None:
            logger.info("call_audio_first_frame", participant=self._participant_identity)
        self.last_received = time.monotonic()
        return frame

    async def aclose(self) -> None:
        """Close the underlying SDK audio stream."""
        await self._stream.aclose()


class _AuthorizedParticipantAudioInput:
    """Mix microphone audio only from identities in the Matrix call roster."""

    def __init__(
        self,
        room: rtc.Room,
        rtc_module: ModuleType,
        participant_identities: frozenset[str],
        *,
        continuous_audio: bool = False,
    ) -> None:
        self._room = room
        self._rtc = rtc_module
        self._participant_identities = participant_identities
        self._continuous_audio = continuous_audio
        self._pending_frame: asyncio.Task[rtc.AudioFrame] | None = None
        self._next_frame_at: float | None = None
        self._closed_future: asyncio.Future[None] | None = None
        self._mixer = rtc_module.AudioMixer(
            _AUDIO_SAMPLE_RATE,
            _AUDIO_CHANNELS,
            blocksize=_AUDIO_SAMPLE_RATE * _AUDIO_FRAME_SIZE_MS // 1000,
            capacity=1 if continuous_audio else 100,
        )
        self._streams: dict[str, tuple[str, _AudioFrameStream]] = {}
        self._close_tasks: set[asyncio.Task[None]] = set()
        self._close_task: asyncio.Task[None] | None = None
        self._closed = False
        room.on("participant_connected", self._on_participant_connected)
        room.on("participant_disconnected", self._on_participant_disconnected)
        room.on("track_published", self._on_track_published)
        room.on("track_unpublished", self._on_track_unpublished)
        room.on("track_subscribed", self._on_track_subscribed)
        room.on("track_unsubscribed", self._on_track_unsubscribed)
        for participant in room.remote_participants.values():
            self._sync_participant(participant)

    def __aiter__(self) -> _AuthorizedParticipantAudioInput:
        return self

    @property
    def label(self) -> str:
        """Describe this leaf in LiveKit's input-chain diagnostics."""
        return "authorized MatrixRTC participants"

    async def __anext__(self) -> rtc.AudioFrame:
        if not self._continuous_audio:
            return await self._mixer.__anext__()
        if self._closed:
            raise StopAsyncIteration
        return await self._read_continuous_frame()

    async def _read_continuous_frame(self) -> rtc.AudioFrame:
        loop = asyncio.get_running_loop()
        if self._closed_future is None:
            self._closed_future = loop.create_future()
        # Keep one mixer read across silence deadlines and consumer cancellation.
        # Cancelling and restarting reads can lose a frame arriving at the boundary.
        if self._pending_frame is None:
            self._pending_frame = asyncio.create_task(self._mixer.__anext__())
        frame_duration = _AUDIO_FRAME_SIZE_MS / 1000
        if self._next_frame_at is None:
            self._next_frame_at = loop.time()

        while True:
            if not self._pending_frame.done():
                await asyncio.wait(
                    {self._pending_frame, self._closed_future},
                    return_when=asyncio.FIRST_COMPLETED,
                    timeout=max(0.0, self._next_frame_at - loop.time()),
                )
            # Close wins even if the mixer read finished at the same time.
            if self._closed:
                raise StopAsyncIteration
            now = loop.time()
            if self._pending_frame.done():
                pending_frame, self._pending_frame = self._pending_frame, None
                frame = pending_frame.result()
                # Don't pace real frames: a wall-clock gate would keep a startup or jitter backlog queued.
                # Wait one expected frame interval plus one of jitter tolerance before inserting silence.
                self._next_frame_at = now + 2 * frame_duration
                return frame
            if now >= self._next_frame_at:
                # Carry ordinary late wakeups forward without accumulating silence drift.
                # After a full missed frame, rebase rather than emitting a catch-up burst.
                if self._next_frame_at < now - frame_duration:
                    self._next_frame_at = now
                self._next_frame_at += frame_duration
                return self._rtc.AudioFrame.create(
                    _AUDIO_SAMPLE_RATE,
                    _AUDIO_CHANNELS,
                    _AUDIO_SAMPLE_RATE * _AUDIO_FRAME_SIZE_MS // 1000,
                )

    @property
    def source(self) -> AudioInput | None:
        """Satisfy the LiveKit AgentSession audio-input interface (terminal input, no upstream)."""
        return None

    def on_attached(self) -> None:
        """Satisfy the LiveKit AgentSession audio-input interface."""

    def on_detached(self) -> None:
        """Satisfy the LiveKit AgentSession audio-input interface."""

    def set_participant_identities(self, participant_identities: frozenset[str]) -> None:
        """Apply a new authoritative roster and resubscribe immediately."""
        if self._closed:
            return
        self._participant_identities = participant_identities
        for publication_sid, (identity, _stream) in list(self._streams.items()):
            if identity not in participant_identities:
                self._remove_stream(publication_sid)
        for participant in self._room.remote_participants.values():
            self._sync_participant(participant)

    def sole_microphone(self, identity: str) -> rtc.RemoteTrackPublication | None:
        """Return only the sole live microphone whose actual track supplied recent audio."""
        if self._closed or self._participant_identities != {identity} or len(self._streams) != 1:
            return None
        sid, (speaker, stream) = next(iter(self._streams.items()))
        if speaker != identity or stream.last_received is None or not 0 <= time.monotonic() - stream.last_received <= 5:
            return None
        pubs = self._room.remote_participants[identity].track_publications
        pub = pubs.get(sid)
        if (
            pub is None
            or pub.sid != sid
            or not self._is_microphone(pub)
            or any(other is not pub and self._is_microphone(other) for other in pubs.values())
            or not pub.subscribed
            or pub.muted
            or pub.track is not stream.track
            or stream.track.sid != sid
            or stream.track.kind != pub.kind
            or stream.track.muted
        ):
            return None
        return pub

    def _is_microphone(self, publication: rtc.RemoteTrackPublication) -> bool:
        return (
            publication.kind == self._rtc.TrackKind.KIND_AUDIO
            and publication.source == self._rtc.TrackSource.SOURCE_MICROPHONE
        )

    def _sync_participant(self, participant: rtc.RemoteParticipant) -> None:
        allowed = participant.identity in self._participant_identities
        for publication in participant.track_publications.values():
            if not self._is_microphone(publication):
                continue
            if not allowed:
                self._remove_stream(publication.sid)
            if publication.subscribed != allowed:
                publication.set_subscribed(allowed)
            if allowed and publication.track is not None:
                self._add_stream(publication.sid, participant.identity, publication.track)

    def _add_stream(self, publication_sid: str, participant_identity: str, track: rtc.RemoteTrack) -> None:
        if publication_sid in self._streams or participant_identity not in self._participant_identities:
            return
        stream = _AudioFrameStream(
            self._rtc.AudioStream(
                track,
                sample_rate=_AUDIO_SAMPLE_RATE,
                num_channels=_AUDIO_CHANNELS,
                frame_size_ms=_AUDIO_FRAME_SIZE_MS,
                capacity=_LIVE_INPUT_MAX_BUFFERED_MS // _AUDIO_FRAME_SIZE_MS if self._continuous_audio else 0,
            ),
            participant_identity,
            track,
        )
        self._streams[publication_sid] = (participant_identity, stream)
        self._mixer.add_stream(stream)
        logger.info("call_audio_stream_added", participant=participant_identity, publication_sid=publication_sid)

    def _remove_stream(self, publication_sid: str) -> None:
        entry = self._streams.pop(publication_sid, None)
        if entry is None:
            return
        _identity, stream = entry
        self._mixer.remove_stream(stream)
        task = asyncio.create_task(stream.aclose())
        self._close_tasks.add(task)
        task.add_done_callback(self._observe_close_task)

    def _observe_close_task(self, task: asyncio.Task[None]) -> None:
        self._close_tasks.discard(task)
        if not task.cancelled() and task.exception() is not None:
            logger.warning("call_audio_stream_close_failed", error=str(task.exception()))

    def _on_participant_connected(self, participant: rtc.RemoteParticipant) -> None:
        self._sync_participant(participant)

    def _on_participant_disconnected(self, participant: rtc.RemoteParticipant) -> None:
        for publication_sid, (identity, _stream) in list(self._streams.items()):
            if identity == participant.identity:
                self._remove_stream(publication_sid)

    def _on_track_published(
        self,
        _publication: rtc.RemoteTrackPublication,
        participant: rtc.RemoteParticipant,
    ) -> None:
        self._sync_participant(participant)

    def _on_track_unpublished(
        self,
        publication: rtc.RemoteTrackPublication,
        _participant: rtc.RemoteParticipant,
    ) -> None:
        self._remove_stream(publication.sid)

    def _on_track_subscribed(
        self,
        track: rtc.RemoteTrack,
        publication: rtc.RemoteTrackPublication,
        participant: rtc.RemoteParticipant,
    ) -> None:
        # The screen reader owns manual video subscriptions, never the audio mixer.
        if self._continuous_audio and publication.kind == self._rtc.TrackKind.KIND_VIDEO:
            return
        if participant.identity not in self._participant_identities or not self._is_microphone(publication):
            publication.set_subscribed(False)
            return
        self._add_stream(publication.sid, participant.identity, track)

    def _on_track_unsubscribed(
        self,
        _track: rtc.RemoteTrack,
        publication: rtc.RemoteTrackPublication,
        _participant: rtc.RemoteParticipant,
    ) -> None:
        self._remove_stream(publication.sid)

    async def aclose(self) -> None:
        """Unregister room listeners and close every participant stream."""
        if self._close_task is None:
            self._close_task = asyncio.create_task(self._close())
        await wait_for_future_until_complete(self._close_task)

    async def _close(self) -> None:
        """Own teardown until every audio resource has settled, even on cancellation."""
        self._closed = True
        if self._closed_future is not None and not self._closed_future.done():
            self._closed_future.set_result(None)
        self._room.off("participant_connected", self._on_participant_connected)
        self._room.off("participant_disconnected", self._on_participant_disconnected)
        self._room.off("track_published", self._on_track_published)
        self._room.off("track_unpublished", self._on_track_unpublished)
        self._room.off("track_subscribed", self._on_track_subscribed)
        self._room.off("track_unsubscribed", self._on_track_unsubscribed)
        for publication_sid in list(self._streams):
            self._remove_stream(publication_sid)
        if self._pending_frame is not None:
            self._pending_frame.cancel()
            await asyncio.gather(self._pending_frame, return_exceptions=True)
            self._pending_frame = None
        await self._mixer.aclose()
        if self._close_tasks:
            await asyncio.gather(*self._close_tasks, return_exceptions=True)


#: Base call modules; native video adds a separate optional extra.
MATRIX_CALLS_MODULES = ["livekit.rtc", "livekit.agents", "livekit.plugins.openai"]


def matrix_calls_dependencies_available() -> bool:
    """Whether the base call SDKs are available for preload."""
    return check_deps_installed(MATRIX_CALLS_MODULES)


@dataclass(frozen=True)
class CallAgentResponse:
    """One normal MindRoom agent turn returned to the cascaded voice pipe."""

    text: str
    tool_names: tuple[str, ...] = ()
    turn_id: str | None = None


@dataclass(frozen=True)
class VoiceAgentOptions:
    """Everything the realtime voice agent needs to join and speak."""

    instructions: str
    model: str
    api_key: str
    voice: str | None = None
    speed: float | None = None
    greeting_instructions: str | None = None
    #: LiveKit function tools exposed to the realtime model.
    tools: tuple[Any, ...] = ()
    #: Called with (speaker, text, Unix time its speech started) for every finalized conversation turn.
    on_conversation_turn: Callable[[str, str, float], None] | None = None
    #: Called with executed tool names after each tool round.
    on_tools_executed: Callable[[list[str]], None] | None = None
    #: Called after an unexpected terminal SDK close; bool means retryable.
    on_session_terminated: Callable[[bool], None] | None = None
    #: Called with a safe, actionable user-facing description of a runtime failure.
    on_session_error: Callable[[str], None] | None = None
    #: Saves the speech model's cumulative token usage for the call after each update.
    record_usage: Callable[[RealtimeCallUsage], Awaitable[None]] | None = None
    #: Closes what the call's tools connected, once the call ends.
    close_tools: Callable[[], Awaitable[None]] | None = None


@dataclass(frozen=True)
class SpeechServiceOptions:
    """Resolved connection settings for one cascaded speech component."""

    provider: str
    model: str
    api_key: str
    base_url: str | None = None
    extra_kwargs: dict[str, Any] | None = None


@dataclass(frozen=True)
class CascadedVoiceAgentOptions:
    """Everything the cascaded voice agent needs to join and speak."""

    stt: SpeechServiceOptions
    tts: SpeechServiceOptions
    respond: Callable[[str, Callable[[list[str]], None] | None], Awaitable[CallAgentResponse]]
    speed: float | None = None
    finalize_spoken_response: Callable[[str | None, str, bool], Awaitable[None] | None] | None = None
    close_responder: Callable[[], Awaitable[None]] | None = None
    greeting_text: str | None = None
    on_conversation_turn: Callable[[str, str, float], None] | None = None
    on_tools_executed: Callable[[list[str]], None] | None = None
    on_session_terminated: Callable[[bool], None] | None = None
    on_session_error: Callable[[str], None] | None = None


@dataclass(frozen=True)
class LiveVoiceUsage:
    """Cumulative provider duration for one GPT-Live session."""

    provider_session_id: str
    model: str
    created_at: float
    duration_seconds: float
    finalized: bool


@dataclass(frozen=True)
class _RealtimeResponseUsage:
    """Token usage of one realtime speech-model response."""

    created_at: float
    tokens: TokenCounts


@dataclass(frozen=True)
class RealtimeCallUsage:
    """Every response's token usage so far in one realtime call."""

    usage_id: str
    model: str
    created_at: float
    responses: tuple[_RealtimeResponseUsage, ...]


type _Responder = Callable[[str, Callable[[list[str]], None] | None], Awaitable[CallAgentResponse]]


@dataclass(frozen=True)
class LiveVoiceAgentOptions:
    """GPT-Live speech with delegation to the normal MindRoom agent."""

    get_instructions: Callable[[], Awaitable[str]]
    model: str
    api_key: str
    voice: str | dict[str, Any]
    respond: _Responder
    speech_responder: Callable[[], _Responder | None] | None = None
    screen_available: Callable[[], bool | None] | None = None
    on_screen_delegation: Callable[[str], None] | None = None
    speed: float | None = None
    record_usage: Callable[[LiveVoiceUsage], Awaitable[None]] | None = None
    close_responder: Callable[[], Awaitable[None]] | None = None
    greeting_instructions: str | None = None
    on_conversation_turn: Callable[[str, str, float], None] | None = None
    on_tools_executed: Callable[[list[str]], None] | None = None
    on_session_terminated: Callable[[bool], None] | None = None
    on_session_error: Callable[[str], None] | None = None
    desktop_relay: Callable[[], LiveRelay | None] | None = None
    native_video: bool = False
    on_native_exposure: Callable[[str], None] | None = None
    caller_speech_source: Callable[[], tuple[str, str] | None] | None = None


type CallVoiceAgentOptions = VoiceAgentOptions | CascadedVoiceAgentOptions | LiveVoiceAgentOptions


class VoiceSession:
    """Shared speech providers, SDK listeners and teardown, independent of the audio transport."""

    def __init__(self) -> None:
        self._session: Any = None
        self._set_model_speaking_rate: Callable[[float], None] | None = None
        self._pending_speaking_rate: float | None = None
        self._owned_speech_resource_closers: tuple[Callable[[], Awaitable[None]], ...] = ()
        self._session_event_tasks: set[asyncio.Future[None]] = set()
        self._usage_lock = asyncio.Lock()
        self._realtime_usage: RealtimeCallUsage | None = None
        self._saved_realtime_usage: RealtimeCallUsage | None = None
        self._record_realtime_usage: Callable[[RealtimeCallUsage], Awaitable[None]] | None = None

    async def _start_realtime_agent(self, options: VoiceAgentOptions) -> None:
        from livekit.agents import Agent, AgentSession  # noqa: PLC0415
        from livekit.plugins.openai import realtime  # noqa: PLC0415

        if options.close_tools is not None:
            self._owned_speech_resource_closers += (options.close_tools,)
        speed = self._pending_speaking_rate if self._pending_speaking_rate is not None else options.speed
        self._pending_speaking_rate = None
        model_kwargs: dict[str, Any] = {"model": options.model, "api_key": options.api_key}
        if options.voice:
            model_kwargs["voice"] = options.voice
        if speed is not None:
            model_kwargs["speed"] = speed
        model = realtime.RealtimeModel(**model_kwargs)
        self._set_model_speaking_rate = lambda rate: model.update_options(speed=rate)
        self._owned_speech_resource_closers += (model.aclose,)
        session: AgentSession = AgentSession(llm=model)
        agent = Agent(instructions=options.instructions, tools=list(options.tools))
        await self._start_session(session, agent, options)
        if options.greeting_instructions:
            session.generate_reply(instructions=options.greeting_instructions)

    async def _start_cascaded_agent(self, options: CascadedVoiceAgentOptions) -> None:
        from livekit.agents import Agent, AgentSession, TurnHandlingOptions, inference  # noqa: PLC0415
        from livekit.plugins import openai  # noqa: PLC0415
        from openai import AsyncOpenAI  # noqa: PLC0415

        if options.close_responder is not None:
            self._owned_speech_resource_closers += (options.close_responder,)

        speed = self._pending_speaking_rate if self._pending_speaking_rate is not None else options.speed
        self._pending_speaking_rate = None
        stt_client = AsyncOpenAI(
            api_key=options.stt.api_key,
            base_url=options.stt.base_url,
            max_retries=0,
        )
        stt_kwargs = _speech_component_kwargs(options.stt)
        del stt_kwargs["api_key"]
        stt_kwargs.pop("base_url", None)
        try:
            stt = openai.STT(client=stt_client, **stt_kwargs)
            tts = _cascaded_tts(options.tts, speed=speed)
        except BaseException:
            await stt_client.close()
            raise
        self._set_model_speaking_rate = lambda rate: tts.update_options(speed=rate)
        self._owned_speech_resource_closers += (stt_client.close, tts.aclose)
        mindroom_llm = _build_mindroom_llm(options.respond, options.on_tools_executed)
        session: AgentSession = AgentSession(
            stt=stt,
            vad=inference.VAD(model="silero"),
            llm=mindroom_llm,
            tts=tts,
            turn_handling=TurnHandlingOptions(
                turn_detection="vad",
                endpointing={"min_delay": 1.0},
                interruption={"enabled": True, "mode": "vad"},
                preemptive_generation={"enabled": False},
            ),
        )
        agent = Agent(instructions="MindRoom owns this call's model, prompt, history, and tools.")
        await self._start_session(session, agent, options)
        if options.greeting_text:
            session.say(options.greeting_text)

    async def _start_session(self, session: AgentSession, agent: LiveKitAgent, options: CallVoiceAgentOptions) -> None:
        raise NotImplementedError

    async def _prepare_session_output(self, session: AgentSession, options: CallVoiceAgentOptions) -> None:
        if isinstance(options, CascadedVoiceAgentOptions):
            private_sync_close = await _attach_private_transcript_synchronizer(session)
            self._owned_speech_resource_closers += (private_sync_close,)
        elif isinstance(options, LiveVoiceAgentOptions):
            _drop_live_backlog_on_caller_speech(session, native=options.native_video)

    def _register_session_listeners(self, session: AgentSession, options: CallVoiceAgentOptions) -> None:
        self._register_conversation_listener(session, options)
        if isinstance(options, CascadedVoiceAgentOptions) and options.finalize_spoken_response is not None:
            self._register_unforwarded_speech_listener(session, options.finalize_spoken_response)

        on_tools = options.on_tools_executed
        if on_tools is not None:

            def _on_tools_executed(event: FunctionToolsExecutedEvent) -> None:
                on_tools([call.name for call in event.function_calls])

            session.on("function_tools_executed", _on_tools_executed)

        self._register_termination_listener(session, options)
        self._register_error_listener(session, options)
        if isinstance(options, VoiceAgentOptions) and options.record_usage is not None:
            self._register_usage_listener(session, options.model, options.record_usage)

    def _register_usage_listener(
        self,
        session: AgentSession,
        model: str,
        record_usage: Callable[[RealtimeCallUsage], Awaitable[None]],
    ) -> None:
        """Keep the realtime speech model's cumulative token usage saved for the call."""
        from livekit.agents.metrics.usage import LLMModelUsage  # noqa: PLC0415

        usage_id = uuid4().hex
        created_at = time.time()
        self._record_realtime_usage = record_usage

        totals = TokenCounts()
        responses: list[_RealtimeResponseUsage] = []

        def _on_usage(event: SessionUsageUpdatedEvent) -> None:
            nonlocal totals
            # Accept updates while the session drains at hang-up; teardown awaits their saves.
            llm_usage = [entry for entry in event.usage.model_usage if isinstance(entry, LLMModelUsage)]
            if not llm_usage:
                return
            # LiveKit reports running totals after each response, so the increase is that response's usage.
            current = TokenCounts(
                input_tokens=sum(entry.input_tokens for entry in llm_usage),
                output_tokens=sum(entry.output_tokens for entry in llm_usage),
                cache_read_tokens=sum(entry.input_cached_tokens for entry in llm_usage),
                cache_write_tokens=sum(entry.input_cache_creation_tokens for entry in llm_usage),
                audio_input_tokens=sum(entry.input_audio_tokens for entry in llm_usage),
                audio_output_tokens=sum(entry.output_audio_tokens for entry in llm_usage),
                reasoning_tokens=sum(entry.output_reasoning_tokens for entry in llm_usage),
            )
            increase = current - totals
            totals = current
            if increase == TokenCounts():
                return
            responses.append(_RealtimeResponseUsage(time.time(), increase))
            self._realtime_usage = RealtimeCallUsage(
                usage_id=usage_id,
                model=model,
                created_at=created_at,
                responses=tuple(responses),
            )
            self._schedule_session_event(self._save_realtime_usage())

        session.on("session_usage_updated", _on_usage)

    async def _save_realtime_usage(self) -> None:
        # Saves run one at a time and write the newest totals, so a slow save cannot overwrite newer ones.
        async with self._usage_lock:
            usage = self._realtime_usage
            record_usage = self._record_realtime_usage
            if usage is None or record_usage is None or usage is self._saved_realtime_usage:
                return
            try:
                await record_usage(usage)
            except Exception as error:
                logger.warning("call_realtime_usage_save_failed", error_type=type(error).__name__)
            else:
                self._saved_realtime_usage = usage

    def _register_error_listener(self, session: AgentSession, options: CallVoiceAgentOptions) -> None:
        """Turn provider/runtime failures into safe, actionable call notices."""
        on_error = options.on_session_error
        if on_error is None:
            return

        def _on_error(event: ErrorEvent) -> None:
            if self._session is not session:
                return
            if (notice := self._describe_session_error(event)) is not None:
                on_error(notice)

        session.on("error", _on_error)

    def _describe_session_error(self, event: ErrorEvent) -> str | None:
        return _describe_voice_error(event)

    def _register_conversation_listener(self, session: AgentSession, options: CallVoiceAgentOptions) -> None:
        """Record speech text and reconcile cascaded assistant playout."""
        from livekit.agents.llm import ChatMessage  # noqa: PLC0415

        on_turn = options.on_conversation_turn
        finalize_spoken_response = (
            options.finalize_spoken_response if isinstance(options, CascadedVoiceAgentOptions) else None
        )
        if on_turn is not None or finalize_spoken_response is not None:

            def _on_item_added(event: ConversationItemAddedEvent) -> None:
                item = event.item
                if not isinstance(item, ChatMessage):
                    return
                text = item.text_content
                if text:
                    if on_turn is not None:
                        on_turn(str(item.role), text, item.metrics.get("started_speaking_at", item.created_at))
                    if item.role == "assistant" and finalize_spoken_response is not None:
                        correlation_id = item.extra.get(_CALL_TURN_CORRELATION_KEY)
                        self._schedule_session_event(
                            finalize_spoken_response(
                                correlation_id if isinstance(correlation_id, str) else None,
                                text,
                                item.interrupted,
                            ),
                        )

            session.on("conversation_item_added", _on_item_added)

    def _register_unforwarded_speech_listener(
        self,
        session: AgentSession,
        finalize_spoken_response: Callable[[str | None, str, bool], Awaitable[None] | None],
    ) -> None:
        """Reconcile generated responses that produced no assistant transcript."""
        from livekit.agents.llm import ChatMessage  # noqa: PLC0415

        def _on_speech_created(event: SpeechCreatedEvent) -> None:
            if event.source != "generate_reply":
                return

            def _on_speech_done(handle: SpeechHandle) -> None:
                forwarded = any(
                    isinstance(item, ChatMessage)
                    and item.role == "assistant"
                    and isinstance(item.extra.get(_CALL_TURN_CORRELATION_KEY), str)
                    for item in handle.chat_items
                )
                if not forwarded:
                    self._schedule_session_event(finalize_spoken_response(None, "", True))

            event.speech_handle.add_done_callback(_on_speech_done)

        session.on("speech_created", _on_speech_created)

    def _schedule_session_event(self, operation: Awaitable[None] | None) -> None:
        """Track async session-event work so call teardown waits for persistence."""
        if operation is None:
            return
        task = asyncio.ensure_future(operation)
        self._session_event_tasks.add(task)
        task.add_done_callback(self._observe_session_event_task)

    def _observe_session_event_task(self, task: asyncio.Future[None]) -> None:
        self._session_event_tasks.discard(task)
        if not task.cancelled() and task.exception() is not None:
            logger.warning("call_session_event_failed", error_type=type(task.exception()).__name__)

    def _register_termination_listener(self, session: AgentSession, options: CallVoiceAgentOptions) -> None:
        from livekit.agents import APIError, CloseReason  # noqa: PLC0415

        on_terminated = options.on_session_terminated
        if on_terminated is not None:

            def _on_close(event: CloseEvent) -> None:
                if self._session is not session:
                    return
                retryable = event.reason == CloseReason.ERROR
                if retryable and event.error is not None and isinstance(event.error.error, APIError):
                    retryable = event.error.error.retryable
                on_terminated(retryable)

            session.on("close", _on_close)

    def set_speaking_rate(self, rate: float) -> None:
        """Adjust the speech provider's pace for subsequent turns."""
        if self._set_model_speaking_rate is not None:
            self._set_model_speaking_rate(rate)
        else:
            self._pending_speaking_rate = rate

    async def aclose(self) -> None:
        """Drain the SDK session, pending usage saves and tool/speech resources."""
        session, self._session = self._session, None
        self._set_model_speaking_rate = None
        self._pending_speaking_rate = None
        speech_resource_closers, self._owned_speech_resource_closers = self._owned_speech_resource_closers, ()
        try:
            if session is not None:
                await session.aclose()
        finally:
            try:
                if self._session_event_tasks:
                    await asyncio.gather(*self._session_event_tasks, return_exceptions=True)
                if self._record_realtime_usage is not None:
                    # Retry the call's latest total once if its last save failed.
                    await self._save_realtime_usage()
                    if self._realtime_usage is not self._saved_realtime_usage:
                        logger.error("call_realtime_usage_unpersisted")
            finally:
                await _close_speech_resources(speech_resource_closers)


class RealtimeVoiceBridge(VoiceSession):
    """One LiveKit connection with an OpenAI realtime agent on top."""

    def __init__(self, *, local_identity: str, e2ee_enabled: bool) -> None:
        super().__init__()
        self._local_identity = local_identity
        self._e2ee_enabled = e2ee_enabled
        self._room: Any = None
        self._connect_task: asyncio.Task[None] | None = None
        self._audio_input: _AuthorizedParticipantAudioInput | None = None
        self._participant_identities: frozenset[str] = frozenset()
        self._inbound_key_timers: dict[str, asyncio.Task[None]] = {}
        self._on_callers_absent: Callable[[], None] | None = None
        self._caller_presence_listener: Callable[[rtc.RemoteParticipant], None] | None = None
        self._caller_absent_timer: asyncio.TimerHandle | None = None
        self._roster_vacated = False
        self._own_key_index: int | None = None
        self._own_key: bytes | None = None
        self._on_own_key_failure: Callable[[], None] | None = None
        self._failed_disconnect: asyncio.Task[None] | None = None
        self._installed: set[str] = set()
        self._decrypted: set[str] = set()

    def set_participant_identities(self, participant_identities: frozenset[str]) -> None:
        """Restrict SFU subscriptions and published output to the Matrix roster."""
        self._participant_identities = participant_identities
        self._installed.intersection_update(participant_identities)
        self._decrypted.intersection_update(participant_identities)
        self._roster_vacated = False
        # A departed caller's timer must not report on, or block, a later rejoin.
        for identity in self._inbound_key_timers.keys() - participant_identities:
            self._inbound_key_timers.pop(identity).cancel()
        if self._audio_input is not None:
            self._audio_input.set_participant_identities(participant_identities)
        self._apply_output_permissions()
        self._watch_caller_presence(restart=True)

    def vacate_roster(self) -> None:
        """Keep the last roster's devices after the Matrix roster emptied, but end once none is in the SFU.

        A membership lapses while its media stays connected when the client stops refreshing
        its delayed leave event (MSC4140) for a while, as an app in the background does; the
        client publishes a new membership as soon as it runs again.
        """
        self._roster_vacated = True
        self._watch_caller_presence(restart=True)

    async def connect(self, grant: SfuGrant) -> None:
        """Connect to the SFU, enabling frame encryption when required."""
        from livekit import rtc  # noqa: PLC0415

        options = rtc.RoomOptions(auto_subscribe=False, connect_timeout=_SFU_CONNECT_TIMEOUT_S)
        if self._e2ee_enabled:
            options = rtc.RoomOptions(
                auto_subscribe=False,
                connect_timeout=_SFU_CONNECT_TIMEOUT_S,
                encryption=rtc.E2EEOptions(
                    key_provider_options=rtc.KeyProviderOptions(
                        ratchet_window_size=_RATCHET_WINDOW_SIZE,
                        key_ring_size=_KEY_RING_SIZE,
                        key_derivation_function=rtc.KeyDerivationFunction.HKDF,
                    ),
                ),
            )
        room = rtc.Room()
        self._room = room
        if self._e2ee_enabled:
            # LiveKit starts every new sender (a full reconnect republishes ours) on key index 0 and
            # enables it before this event reaches Python. Moving it here lets callers decode it;
            # set_frame_key keeps our slot 0 on the active key, so frames sent before the event
            # cannot use a retired key that a departed device still holds. A track first published
            # during a full reconnect gets no publish event, so reconnecting re-applies the index too.
            reapply = partial(self._reapply_own_key_index, room)
            room.on("local_track_published", reapply)
            room.on("local_track_republished", reapply)
            room.on("reconnected", reapply)
        connect_task = asyncio.create_task(
            room.connect(grant.url, grant.jwt, options),
            name="matrix_rtc_livekit_connect",
        )
        self._connect_task = connect_task
        try:
            await asyncio.shield(connect_task)
        finally:
            if connect_task.done():
                self._connect_task = None
        self._apply_output_permissions()
        logger.info("call_sfu_connected", url=grant.url, identity=self._local_identity)

    def _apply_output_permissions(self) -> None:
        """Allow only current Matrix call members to subscribe to our tracks."""
        if self._room is None:
            return
        from livekit import rtc  # noqa: PLC0415

        permissions = [
            rtc.ParticipantTrackPermission(participant_identity=identity, allow_all=True)
            for identity in sorted(self._participant_identities)
        ]
        self._room.local_participant.set_track_subscription_permissions(
            allow_all_participants=False,
            participant_permissions=permissions,
        )
        logger.info("call_output_permissions_applied", participants=sorted(self._participant_identities))

    def set_own_key_failure_handler(self, handler: Callable[[], None]) -> None:
        """Report a fatal failure to install or activate the local sender's key."""
        self._on_own_key_failure = handler

    def set_frame_key(self, participant_identity: str, key: bytes, key_index: int) -> None:
        """Install a media frame key for one participant (or ourselves)."""
        room = self._room
        if room is None or not self._e2ee_enabled or self._failed_disconnect is not None:
            return
        if participant_identity != self._local_identity:
            room.e2ee_manager.key_provider.set_key(participant_identity, key, key_index)
            self._installed.add(participant_identity)
            # In LiveKit 1.2.0 even a remote key install changes the data sender's slot.
            self._restore_data_key()
            return

        try:
            key_provider = room.e2ee_manager.key_provider
            if key_index != 0:
                # New senders start on slot 0: give it the active key, never the retired one.
                key_provider.set_key(participant_identity, key, 0)
            key_provider.set_key(participant_identity, key, key_index)
            # set_key only stores the key: senders keep their old index until told.
            self._own_key_index = key_index
            self._own_key = key
            self._apply_own_key_index(room)
        except Exception:
            self._fail_own_key(room, key_index)

    def _restore_data_key(self) -> bool:
        """Restore the local data sender after a native write or stop if the restore fails."""
        room, key, index = self._room, self._own_key, self._own_key_index
        if room is None or key is None or index is None:
            return False
        try:
            room.e2ee_manager.key_provider.set_key(self._local_identity, key, index)
        except Exception:
            self._fail_own_key(room, index)
            return False
        return True

    def data_encryption_ready(self) -> bool:
        """Reassert the *active* own slot immediately before sending encrypted data."""
        room = self._room
        if not self._e2ee_enabled or room is None:
            return False
        try:
            enabled = room.e2ee_manager.enabled is True
        except Exception:
            return False
        return enabled and self._restore_data_key()

    def _apply_own_key_index(self, room: rtc.Room) -> None:
        """Encrypt our outgoing tracks with the own key index the call session last activated."""
        if self._own_key_index is None:
            return
        for cryptor in room.e2ee_manager.frame_cryptors():
            if cryptor.participant_identity == self._local_identity:
                cryptor.set_key_index(self._own_key_index)

    def _reapply_own_key_index(self, room: rtc.Room, *_event_args: object) -> None:
        if self._failed_disconnect is not None:
            # LiveKit can still report a new or republished track while disconnecting.
            self._mute_local_tracks(room)
        elif self._room is room:
            try:
                self._apply_own_key_index(room)
            except Exception:
                self._fail_own_key(room, self._own_key_index)

    def _fail_own_key(self, room: rtc.Room, key_index: int | None) -> None:
        """Mute the native publishers and start disconnecting before requesting call recovery."""
        self._own_key = self._own_key_index = None
        self._mute_local_tracks(room)
        self._failed_disconnect = asyncio.create_task(room.disconnect(), name="matrix_rtc_failed_media_disconnect")
        logger.exception("call_own_key_install_failed", key_index=key_index)
        if self._on_own_key_failure is not None:
            self._on_own_key_failure()

    @staticmethod
    def _mute_local_tracks(room: rtc.Room) -> None:
        for publication in room.local_participant.track_publications.values():
            track = publication.track
            if track is not None:
                try:
                    track.mute()
                except Exception:
                    logger.warning("call_failed_media_mute_failed", exc_info=True)

    async def start_agent(self, options: CallVoiceAgentOptions) -> None:
        """Start the realtime agent session on the connected room."""
        if not isinstance(options, VoiceAgentOptions):
            msg = "RealtimeVoiceBridge requires realtime agent options"
            raise TypeError(msg)
        await self._start_realtime_agent(options)

    async def _start_session(self, session: AgentSession, agent: LiveKitAgent, options: CallVoiceAgentOptions) -> None:
        """Attach authorized audio and start one configured LiveKit session."""
        from livekit import rtc  # noqa: PLC0415
        from livekit.agents import room_io  # noqa: PLC0415

        self._session = session
        if self._room is None:
            msg = "connect() must succeed before start_agent()"
            raise RuntimeError(msg)
        if self._e2ee_enabled and options.on_session_error is not None:
            # Registered before the audio input subscribes to any caller track.
            self._register_inbound_key_watch(session, rtc, options.on_session_error)
        audio_input = _AuthorizedParticipantAudioInput(
            self._room,
            rtc,
            self._participant_identities,
            continuous_audio=isinstance(options, LiveVoiceAgentOptions),
        )
        self._audio_input = audio_input
        session.input.audio = cast("AudioInput", audio_input)
        self._register_session_listeners(session, options)
        await session.start(
            agent,
            room=self._room,
            room_options=room_io.RoomOptions(
                audio_input=False,
                video_input=False,
                text_input=False,
                text_output=False,
                close_on_disconnect=False,
            ),
        )
        self._log_media_snapshot()
        await self._prepare_session_output(session, options)
        if options.on_session_terminated is not None:
            self._register_caller_presence_watch(options.on_session_terminated)

    def _register_caller_presence_watch(self, on_terminated: Callable[[bool], None]) -> None:
        """End the session once no roster participant has been in the SFU room for a while.

        The call roster comes from Matrix call memberships. A client that closes without
        removing its membership (a page reload, a crash, a lost network) leaves it behind
        until it expires, hours later, unless the homeserver removes it through delayed
        events (MSC4140). Without this watch the agent would wait in an empty SFU room,
        counted as an active call, for that whole time. The end is retryable only when
        the agent's own SFU connection is down, because the caller may still be in the call.
        """
        room = self._room

        def on_absent() -> None:
            self._caller_absent_timer = None
            # Losing our own SFU connection also empties the room; a fresh session can rejoin the caller.
            sfu_connected = room.isconnected()
            # After the roster emptied this is how an ordinary hang-up ends the call.
            log = logger.info if self._roster_vacated else logger.warning
            log(
                "call_roster_absent_from_sfu",
                roster=sorted(self._participant_identities),
                timeout_s=self._caller_absent_timeout_s(),
                roster_vacated=self._roster_vacated,
                sfu_connected=sfu_connected,
            )
            on_terminated(not sfu_connected)

        def on_participant_change(_participant: rtc.RemoteParticipant) -> None:
            self._watch_caller_presence()

        self._on_callers_absent = on_absent
        self._caller_presence_listener = on_participant_change
        room.on("participant_connected", on_participant_change)
        room.on("participant_disconnected", on_participant_change)
        self._watch_caller_presence()

    def _roster_in_sfu(self) -> bool:
        """Return whether any device in the Matrix call roster is connected to the SFU room."""
        return any(
            participant.identity in self._participant_identities
            for participant in self._room.remote_participants.values()
        )

    def _watch_caller_presence(self, *, restart: bool = False) -> None:
        """Run the absence timer only while no roster participant is connected to the SFU room.

        ``restart`` gives the roster a fresh grace: a Matrix roster update may carry a
        membership the caller just published, even for a device already in the roster.
        """
        on_absent = self._on_callers_absent
        if on_absent is None:
            return
        present = self._roster_in_sfu()
        if (present or restart) and self._caller_absent_timer is not None:
            self._caller_absent_timer.cancel()
            self._caller_absent_timer = None
        if not present and self._caller_absent_timer is None:
            self._caller_absent_timer = asyncio.get_running_loop().call_later(
                self._caller_absent_timeout_s(),
                on_absent,
            )

    def _caller_absent_timeout_s(self) -> float:
        return _VACATED_ROSTER_ABSENT_TIMEOUT_S if self._roster_vacated else _CALLER_ABSENT_TIMEOUT_S

    def _stop_caller_presence_watch(self) -> None:
        """Cancel the absence timer and stop following SFU participants."""
        self._on_callers_absent = None
        listener, self._caller_presence_listener = self._caller_presence_listener, None
        if listener is not None:
            self._room.off("participant_connected", listener)
            self._room.off("participant_disconnected", listener)
        if self._caller_absent_timer is not None:
            self._caller_absent_timer.cancel()
            self._caller_absent_timer = None

    def _register_inbound_key_watch(
        self,
        session: AgentSession,
        rtc_module: ModuleType,
        on_error: Callable[[str], None],
    ) -> None:
        """Explain a caller whose audio reaches the agent without a usable frame key.

        LiveKit reports decryption state only for subscribed tracks, so a caller
        still connecting to the SFU, with nothing published yet, is never
        mistaken for a key problem.
        """
        undecryptable = {rtc_module.EncryptionState.MISSING_KEY, rtc_module.EncryptionState.DECRYPTION_FAILED}

        async def report_after_timeout(identity: str) -> None:
            # Roster departures and aclose cancel this timer, so no guard is needed after the sleep.
            await asyncio.sleep(_INBOUND_KEY_TIMEOUT_S)
            logger.warning("call_inbound_audio_undecryptable", participant=identity)
            device_id = identity.rpartition(":")[2]
            on_error(
                "Encrypted call setup error: MindRoom receives your microphone audio but has no usable media "
                f"encryption key for it from your Matrix device ({device_id}), so the agent cannot hear you. "
                "Leave and rejoin the call after the client has fully synced. If it repeats, restart the Matrix "
                "client and have the server operator inspect encrypted to-device events, the device's Olm "
                "session, and its signed one-time-key supply.",
            )

        def on_state_changed(participant: rtc.Participant | None, state: int) -> None:
            if self._session is not session or participant is None:
                return
            identity = participant.identity
            if identity not in self._participant_identities:
                return
            if state == rtc_module.EncryptionState.OK:
                self._decrypted.add(identity)
            elif state != rtc_module.EncryptionState.KEY_RATCHETED:
                self._decrypted.discard(identity)
            if state not in undecryptable:
                timer = self._inbound_key_timers.pop(identity, None)
                if timer is not None:
                    timer.cancel()
            elif identity not in self._inbound_key_timers:
                self._inbound_key_timers[identity] = asyncio.create_task(report_after_timeout(identity))

        self._room.on("e2ee_state_changed", on_state_changed)

    def _log_media_snapshot(self) -> None:
        """Log local publications and remote subscription state for call diagnostics."""
        if self._room is None:
            return
        local_tracks = [
            str(publication.sid) for publication in self._room.local_participant.track_publications.values()
        ]
        remotes = {
            participant.identity: [
                {"sid": str(publication.sid), "subscribed": publication.subscribed, "muted": publication.muted}
                for publication in participant.track_publications.values()
            ]
            for participant in self._room.remote_participants.values()
        }
        logger.info(
            "call_media_snapshot",
            local_published_tracks=local_tracks,
            remote_participants=remotes,
            roster=sorted(self._participant_identities),
        )

    async def aclose(self) -> None:
        """Tear down the agent session and leave the SFU."""
        for timer in self._inbound_key_timers.values():
            timer.cancel()
        self._inbound_key_timers.clear()
        self._stop_caller_presence_watch()
        audio_input, self._audio_input = self._audio_input, None
        connect_task, self._connect_task = self._connect_task, None
        self._own_key = self._own_key_index = None
        room, self._room = self._room, None
        try:
            if connect_task is not None:
                await self._settle_connect_task(connect_task)
            await super().aclose()
        finally:
            try:
                if audio_input is not None:
                    await audio_input.aclose()
            finally:
                if room is not None:
                    if self._failed_disconnect is not None:
                        await self._failed_disconnect
                    else:
                        await room.disconnect()

    async def _settle_connect_task(self, connect_task: asyncio.Task[None]) -> None:
        """Wait for or cancel an in-flight native SFU connection deterministically."""
        done, pending = await asyncio.wait({connect_task}, timeout=_SFU_CONNECT_TIMEOUT_S)
        if pending:
            logger.warning("call_sfu_connect_teardown_timeout", identity=self._local_identity)
            connect_task.cancel()
            cancelled, pending = await asyncio.wait(pending, timeout=_SFU_CONNECT_CANCEL_TIMEOUT_S)
            done.update(cancelled)
        if pending:
            logger.error("call_sfu_connect_cancel_timeout", identity=self._local_identity)
            for task in pending:
                task.add_done_callback(_consume_task_result)
        if done:
            await asyncio.gather(*done, return_exceptions=True)


class CascadedVoiceBridge(RealtimeVoiceBridge):
    """MatrixRTC media bridge with a cascaded speech session on top."""

    async def start_agent(self, options: CallVoiceAgentOptions) -> None:
        """Start STT -> normal MindRoom agent -> TTS on the connected room."""
        if not isinstance(options, CascadedVoiceAgentOptions):
            msg = "CascadedVoiceBridge requires cascaded agent options"
            raise TypeError(msg)
        await self._start_cascaded_agent(options)


def _describe_voice_error(event: ErrorEvent) -> str:
    """Describe a LiveKit speech failure without leaking provider payloads or keys."""
    wrapper = event.error
    underlying = getattr(wrapper, "error", wrapper)
    status_code = getattr(underlying, "status_code", None)
    error_text = _exception_chain_text(underlying)
    error_type = getattr(wrapper, "type", "voice_error")
    component = {
        "realtime_model_error": "OpenAI Realtime voice model",
        "stt_error": "speech-to-text service",
        "tts_error": "text-to-speech service",
        "llm_error": "language model",
    }.get(error_type, "voice runtime")

    if status_code in {401, 403} or any(
        marker in error_text for marker in ("invalid_api_key", "incorrect api key", "unauthorized")
    ):
        return (
            f"Voice call error: the {component} rejected MindRoom's configured credential, so the agent "
            "cannot reliably hear or speak in this call. Update the credential used by the MindRoom runtime, "
            "restart the MindRoom service so it reloads that credential, then leave and rejoin the call. "
            "Retrying with the same credential will not fix the call."
        )
    if any(
        marker in error_text
        for marker in ("certificate_verify_failed", "certificate verify failed", "sslcertverificationerror")
    ):
        return (
            f"Voice call error: MindRoom could not establish a trusted TLS connection to the {component}, so "
            "the agent cannot hear or speak. Ensure the MindRoom service has an up-to-date system CA bundle; "
            "for a custom Python runtime, configure SSL_CERT_FILE to point at that bundle. Restart MindRoom "
            "after correcting the service environment, then leave and rejoin the call."
        )
    if status_code == 429 or "rate limit" in error_text or "rate_limit" in error_text:
        return (
            f"Voice call error: the {component} is rate-limiting this MindRoom instance, so the agent may not "
            "produce a response. Check the provider account's quota/billing and request limits, then retry the "
            "call after the limit clears."
        )
    if status_code is not None and status_code >= 500:
        return (
            f"Voice call error: the {component} returned a server-side failure (HTTP {status_code}), so the "
            "agent may not hear or speak. This is usually temporary; retry after the provider recovers. If it "
            "continues, inspect the MindRoom service logs for the corresponding provider error."
        )
    return (
        f"Voice call error: the {component} failed, so the agent may not hear or speak in this call. Leave and "
        "rejoin once. If the problem repeats, inspect the MindRoom service logs for the underlying provider "
        "error and verify that the configured model, endpoint, credential, quota, and network access are valid."
    )


def _exception_chain_text(error: object) -> str:
    """Collect exception causes for classification without exposing them to users."""
    parts: list[str] = []
    current: object | None = error
    seen: set[int] = set()
    while current is not None and id(current) not in seen and len(parts) < 8:
        seen.add(id(current))
        parts.append(f"{type(current).__name__}: {current}".lower())
        current = getattr(current, "__cause__", None) or getattr(current, "__context__", None)
    return " | ".join(parts)


def _cascaded_tts(options: SpeechServiceOptions, *, speed: float | None = None) -> TTS | RealtimeTTS:
    """Build a cascaded call's TTS: Realtime for ``gpt-realtime`` models, the speech endpoint otherwise."""
    from livekit.plugins import openai  # noqa: PLC0415

    from mindroom.voice.openai_realtime_speech import is_realtime_speech_model  # noqa: PLC0415

    kwargs = _speech_component_kwargs(options)
    if speed is not None:
        kwargs["speed"] = speed
    if is_realtime_speech_model(options.model):
        from mindroom.matrix_rtc.realtime_tts import RealtimeTTS  # noqa: PLC0415

        return RealtimeTTS(**kwargs)
    return openai.TTS(**kwargs)


def _speech_component_kwargs(options: SpeechServiceOptions) -> dict[str, Any]:
    """Build one LiveKit OpenAI-plugin component constructor payload."""
    kwargs = dict(options.extra_kwargs or {})
    kwargs.update(model=options.model, api_key=options.api_key)
    if options.base_url is not None:
        kwargs["base_url"] = options.base_url
    return kwargs


def _build_mindroom_llm(
    respond: Callable[[str, Callable[[list[str]], None] | None], Awaitable[CallAgentResponse]],
    on_tools_executed: Callable[[list[str]], None] | None,
) -> LLM:
    """Adapt finalized LiveKit transcripts to the normal MindRoom agent path."""
    from livekit.agents import NOT_GIVEN, llm  # noqa: PLC0415
    from livekit.agents.types import DEFAULT_API_CONNECT_OPTIONS  # noqa: PLC0415

    class _MindRoomLLMStream(llm.LLMStream):
        async def _run(self) -> None:
            transcript = _latest_user_transcript(self._chat_ctx).strip()
            if not any(character.isalnum() for character in transcript):
                logger.warning("cascaded_voice_turn_skipped_no_speech_content")
                return
            result = await respond(transcript, on_tools_executed)
            if result.text:
                self._event_ch.send_nowait(
                    llm.ChatChunk(
                        id=f"mindroom-{id(self)}",
                        delta=llm.ChoiceDelta(
                            role="assistant",
                            content=result.text,
                            extra=(
                                {_CALL_TURN_CORRELATION_KEY: result.turn_id} if result.turn_id is not None else None
                            ),
                        ),
                    ),
                )

    class _MindRoomLLM(llm.LLM):
        @property
        def model(self) -> str:
            return "configured-agent-model"

        @property
        def provider(self) -> str:
            return "mindroom"

        def chat(
            self,
            *,
            chat_ctx: ChatContext,
            tools: list[Tool] | None = None,
            conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS,
            parallel_tool_calls: NotGivenOr[bool] = NOT_GIVEN,
            tool_choice: NotGivenOr[ToolChoice] = NOT_GIVEN,
            extra_kwargs: NotGivenOr[dict[str, Any]] = NOT_GIVEN,
        ) -> LLMStream:
            del parallel_tool_calls, tool_choice, extra_kwargs
            return _MindRoomLLMStream(
                self,
                chat_ctx=chat_ctx,
                tools=tools or [],
                conn_options=replace(conn_options, max_retry=0),
            )

    return _MindRoomLLM()


def _session_audio_output(session: AgentSession) -> AudioOutput:
    """Return the RoomIO audio output attached by ``session.start()``."""
    audio_output = session.output.audio
    if audio_output is None:
        msg = "Voice session has no audio output"
        raise RuntimeError(msg)
    return audio_output


async def _attach_private_transcript_synchronizer(
    session: AgentSession,
) -> Callable[[], Awaitable[None]]:
    """Sync assistant playout text without publishing transcripts to the SFU."""
    from livekit.agents.voice.transcription import TranscriptSynchronizer  # noqa: PLC0415

    synchronizer = TranscriptSynchronizer(
        next_in_chain_audio=_session_audio_output(session),
        next_in_chain_text=None,
    )
    try:
        session.output.audio = synchronizer.audio_output
        session.output.transcription = synchronizer.text_output
    except BaseException:
        await synchronizer.aclose()
        raise
    return synchronizer.aclose


def _drop_live_backlog_on_caller_speech(session: AgentSession, *, native: bool) -> None:  # noqa: C901 - Lazy SDK class.
    """Play GPT-Live speech with a cushion, and discard what a stall left queued once the caller talks over it."""
    from livekit.agents.voice.io import AudioOutput, AudioOutputCapabilities  # noqa: PLC0415

    class _LiveOutputBacklog(AudioOutput):
        def __init__(self, audio_output: AudioOutput) -> None:
            super().__init__(
                label="MindRoomLiveOutputBacklog",
                capabilities=AudioOutputCapabilities(pause=True),
                next_in_chain=audio_output,
                sample_rate=audio_output.sample_rate,
            )
            # The base class may put a proxy in front of the sink; use the chain it built.
            self._sink = cast("AudioOutput", self.next_in_chain)
            # When the audio already handed to the sink finishes playing at real-time pace.
            self._playout_end = 0.0
            self._capturing = False
            # RoomIO discards the rest of a segment cleared before its flush, so those frames never play.
            self._segment_cleared = False

        def _playout_stopped(self) -> bool:
            return native and not session.output.audio_enabled

        async def capture_frame(self, frame: rtc.AudioFrame) -> None:
            if self._playout_stopped():
                return
            if not self._segment_cleared and time.monotonic() >= self._playout_end:
                # Nothing is left to play: start this audio with a cushion.
                await asyncio.sleep(_LIVE_OUTPUT_PLAYOUT_LEAD_S)
            if self._playout_stopped():
                return
            if native:
                # RoomIO can wait for a subscription, in which case cancelling capture never starts a segment.
                await self._sink.capture_frame(frame)
                if self._playout_stopped():
                    self._sink.flush()
                    self._sink.clear_buffer()
                    return
            # Counted only once the frame goes on: speech interrupted during the cushion left
            # nothing in RoomIO, so a segment counted here would never report its playout.
            await super().capture_frame(frame)
            self._capturing = True
            if not native:
                await self._sink.capture_frame(frame)
            if not self._segment_cleared:
                self._playout_end = max(self._playout_end, time.monotonic()) + frame.duration

        def flush(self) -> None:
            if self._playout_stopped() and not self._capturing:
                return  # The SDK may also flush when its interrupted forwarding task ends.
            super().flush()
            self._capturing = False
            self._segment_cleared = False
            self._sink.flush()

        def clear_buffer(self) -> None:
            if self._playout_stopped() and self._capturing:
                # RoomIO clears its queued PCM in the playout task started by flush.
                self.flush()
            self._playout_end = 0.0
            self._segment_cleared = self._capturing
            self._sink.clear_buffer()

        def drop_backlog(self) -> None:
            queued = self._playout_end - time.monotonic()
            if queued > _LIVE_OUTPUT_MAX_QUEUED_S:
                self.clear_buffer()
                logger.warning("call_output_backlog_dropped", dropped_ms=round(queued * 1000))

    output = _LiveOutputBacklog(_session_audio_output(session))
    session.output.audio = output

    # LiveKit reports this when GPT-Live starts hearing the caller, even while the model keeps talking.
    def on_user_state_changed(event: UserStateChangedEvent) -> None:
        if event.new_state == "speaking":
            output.drop_backlog()

    session.on("user_state_changed", on_user_state_changed)


def _latest_user_transcript(chat_ctx: ChatContext) -> str:
    """Return only the finalized user turn that triggered this generation."""
    from livekit.agents.llm import ChatMessage  # noqa: PLC0415

    for item in reversed(chat_ctx.items):
        if not isinstance(item, ChatMessage):
            continue
        if item.role == "user":
            return item.text_content or ""
        if item.role == "assistant":
            return ""
    return ""


async def _close_speech_resources(closers: tuple[Callable[[], Awaitable[None]], ...]) -> None:
    """Close caller-owned LiveKit speech providers without blocking room teardown."""
    if not closers:
        return
    results = await asyncio.gather(*(close() for close in closers), return_exceptions=True)
    for result in results:
        if isinstance(result, BaseException):
            logger.warning("call_speech_model_close_failed", error_type=type(result).__name__)


def _consume_task_result(task: asyncio.Task[None]) -> None:
    """Retrieve a late connect result after bounded teardown stopped waiting."""
    if not task.cancelled():
        task.exception()
