"""GPT-Live speech delegates authorized work to a normal MindRoom agent."""

from __future__ import annotations

import asyncio
import sys
import time
from collections import deque
from dataclasses import replace
from typing import TYPE_CHECKING, Any

from mindroom.background_tasks import wait_for_future_until_complete
from mindroom.logging_config import exception_frames, get_logger
from mindroom.matrix_rtc.live_relay import LiveRelay, desktop_turn
from mindroom.matrix_rtc.screen_track import LatestScreenFrame, ScreenTrack
from mindroom.matrix_rtc.spoken_turns import merge_spoken_turns
from mindroom.matrix_rtc.voice_agent import (
    CallVoiceAgentOptions,
    LiveVoiceAgentOptions,
    LiveVoiceUsage,
    RealtimeVoiceBridge,
    VoiceSession,
)
from mindroom.model_defaults import OPENAI_BASE_URL_DEFAULT
from mindroom.timing import elapsed_ms_since

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

    from livekit.agents import Agent, ErrorEvent
    from livekit.agents.llm import ChatContext, InputSpeechStartedEvent, RealtimeSessionReconnectedEvent
    from livekit.plugins.openai.realtime import GPTLiveDelegation, GPTLiveSession

__all__ = ["LiveVoiceBridge", "LiveVoiceSession"]

logger = get_logger(__name__)
_DELEGATION_ERROR = "Voice call error: the agent could not complete the delegated request. Please try again."
_EMPTY_DELEGATION_RESPONSE = "No response is available from the agent for this request."
_CONTENT_CLOSE_RECOVERY_WINDOW_SECONDS = 5 * 60
_CONTENT_CLOSE_FAST_REPEAT_SECONDS = 30
_CONTENT_CLOSE_RECOVERY_TIMEOUT_SECONDS = 10
_MODERATION_NOTICE = "Voice call notice: the voice model's moderation stopped that reply. Try rephrasing."
_MODERATION_ENDED_NOTICE = (
    "Voice call notice: moderation closed the voice session again, so the call ended. "
    "Leave and rejoin to start a new call."
)


def _live_speaking_rate_instruction(rate: float) -> str:
    """Translate a numeric speaking rate into a concise standing GPT-Live pacing rule."""
    if rate <= 0.65:
        return (
            f"Standing pacing rule: speak very slowly and deliberately (about {rate:g}x normal speed). "
            "Lengthen vowels and syllables smoothly rather than inserting silences between words, "
            "keeping every word clear and unhurried."
        )
    if rate < 1.0:
        return (
            f"Standing pacing rule: speak slower than normal (about {rate:g}x speed). "
            "Stretch syllables gently with a calm, steady rhythm instead of adding pauses or silences between words."
        )
    if rate == 1.0:
        return (
            "Standing pacing rule: speak at a normal, natural conversational pace (1x speed), "
            "resetting any previous slower or faster pacing adjustment."
        )
    if rate <= 1.25:
        return (
            f"Standing pacing rule: speak briskly and fluently (about {rate:g}x normal speed) "
            "with crisp, connected articulation, brief pauses, and clear intelligibility."
        )
    return (
        f"Standing pacing rule: speak quickly and briskly (about {rate:g}x normal speed) "
        "with tight, fluent, connected articulation and minimal pauses while staying clearly intelligible."
    )


def _commentary_chunks(text: str) -> Iterator[str]:
    """Stay below Live's 500-token append limit using a conservative byte cap."""
    start = 0
    size = 0
    for index, character in enumerate(text):
        character_size = len(character.encode("utf-8"))
        if size + character_size > 480:
            yield text[start:index]
            start = index
            size = 0
        size += character_size
    if start < len(text):
        yield text[start:]


class _LiveDelegationRunner:
    """Own and serialize client delegations, including authorization admission."""

    def __init__(self, options: LiveVoiceAgentOptions, session: GPTLiveSession) -> None:
        self._options = options
        self._session = session
        self._lock = asyncio.Lock()
        self._tasks: dict[asyncio.Task[None], str | None] = {}
        self._delegation_ids: set[str] = set()
        self._message_ids: set[str] = set()
        self._pending_transcript = ""
        self._speech_options: LiveVoiceAgentOptions | None = None
        self._utterance = 0
        self._generation = 0
        self._closed = False
        self._created_at: dict[str, float] = {}
        # Delegated commentary chunks as (delegation ID, chunk index, chunk count), first in
        # call order until the SDK sends them, then by the client event ID awaiting acknowledgement.
        self._unsent_chunks: deque[tuple[str, int, int]] = deque()
        self._unacked_chunks: dict[str, tuple[str, int, int]] = {}

    def user_spoke(self) -> None:
        """Snapshot the speaking share, not pixels; never carry it to a later delegation."""
        self._utterance += 1
        if self._options.speech_responder is not None:
            responder = self._options.speech_responder()
            self._speech_options = replace(self._options, respond=responder) if responder else None

    def submit(self, delegation: GPTLiveDelegation, context: ChatContext) -> None:
        """Snapshot new speech synchronously before the SDK finalizes pending text."""
        from livekit.agents.llm import ChatMessage  # noqa: PLC0415

        if self._closed or delegation.id in self._delegation_ids:
            return
        self._delegation_ids.add(delegation.id)
        self._created_at[delegation.id] = time.monotonic()
        self._log_stage(delegation.id, "created")
        messages = tuple(
            (item.id, item.role, item.text_content)
            for item in context.items
            if isinstance(item, ChatMessage) and item.role in {"user", "assistant"} and item.text_content
        )
        speech, self._speech_options = self._speech_options, None
        relay = self._options.desktop_relay() if self._options.desktop_relay else None
        binding = relay.turn if relay is not None and not relay.closed else None
        task = asyncio.create_task(
            self._answer(delegation, messages, self._generation, self._utterance, speech, binding),
        )
        self._tasks[task] = binding
        task.add_done_callback(self._on_task_done)

    def on_speech_started(self, _event: InputSpeechStartedEvent) -> None:
        """Speech over an active or queued delegate interrupts control, not the voice call."""
        relay = self._options.desktop_relay() if self._options.desktop_relay else None
        if relay is not None and relay.turn in self._tasks.values():
            relay.interrupt()

    def _prompt(self, messages: tuple[tuple[str, str, str], ...], pending: str) -> tuple[str, str]:
        """Compute a delta against requests already dispatched to the delegate."""
        turns: list[tuple[str, str]] = []
        previous_pending = self._pending_transcript
        for identifier, role, content in messages:
            if identifier in self._message_ids:
                continue
            text = " ".join(content.split())
            if role == "user" and previous_pending and text.startswith(previous_pending):
                text = text[len(previous_pending) :].strip()
                previous_pending = ""
            if text:
                turns.append((role, text))
        new_pending = pending
        if previous_pending and new_pending.startswith(previous_pending):
            new_pending = new_pending[len(previous_pending) :].strip()
        if new_pending and (not turns or turns[-1] != ("user", new_pending)):
            turns.append(("user", new_pending))
        prompt = (
            "Handle the current voice request using your normal instructions and tools. "
            "The following is new conversation context since the previous delegation; "
            "earlier context is already in this call's history.\n\n"
            + "\n".join(f"{role}: {text}" for role, text in merge_spoken_turns(turns))
        )
        return prompt, pending or previous_pending

    async def _answer(
        self,
        delegation: GPTLiveDelegation,
        messages: tuple[tuple[str, str, str], ...],
        generation: int,
        utterance: int,
        speech: LiveVoiceAgentOptions | None,
        binding: str | None,
    ) -> None:
        desktop_turn.set(binding)
        async with self._lock:
            self._log_stage(delegation.id, "lock_acquired")
            if self._closed or generation != self._generation:
                return
            # New speech while this request waited behind another delegation supersedes its image, not its words.
            options = speech if speech is not None and utterance == self._utterance else self._options
            prompt, pending = self._prompt(messages, " ".join(delegation.pending_transcript.split()))
            # An attempted request can complete tools without returning text,
            # or fail after side effects. Never label it as new context again.
            self._message_ids.update(identifier for identifier, _, _ in messages)
            self._pending_transcript = pending
            try:
                response = await options.respond(prompt, options.on_tools_executed)
                self._log_stage(delegation.id, "response_done", response_chars=len(response.text))
                if self._closed or generation != self._generation:
                    return
                self._append_commentary(
                    delegation.id,
                    list(_commentary_chunks(response.text or _EMPTY_DELEGATION_RESPONSE)),
                )
            except Exception as error:
                logger.warning(
                    "call_live_delegation_failed",
                    delegation_id=delegation.id,
                    error_type=type(error).__name__,
                    traceback_frames=exception_frames(error),
                )
                if self._closed or generation != self._generation:
                    return
                if self._options.on_session_error is not None:
                    self._options.on_session_error(_DELEGATION_ERROR)
                self._append_commentary(delegation.id, [_DELEGATION_ERROR])

    def _append_commentary(self, delegation_id: str, chunks: list[str]) -> None:
        for index, chunk in enumerate(chunks):
            self._session.append_commentary(chunk, delegation_id=delegation_id)
            self._unsent_chunks.append((delegation_id, index, len(chunks)))
            self._log_stage(delegation_id, "commentary_appended", chunk_index=index, chunk_count=len(chunks))

    def on_client_event(self, event: dict[str, Any]) -> None:
        """Learn the client event ID the SDK assigned when it sent a delegated commentary chunk."""
        if event.get("type") == "session.commentary.append" and event.get("delegation_id") is not None:
            self._unacked_chunks[event["event_id"]] = self._unsent_chunks.popleft()

    def on_commentary_acked(self, event: dict[str, Any]) -> None:
        """Time the provider's acknowledgement of one delegated commentary chunk."""
        if (chunk := self._unacked_chunks.pop(event.get("client_event_id", ""), None)) is not None:
            delegation_id, index, count = chunk
            self._log_stage(delegation_id, "commentary_acked", chunk_index=index, chunk_count=count)

    def _log_stage(self, delegation_id: str, stage: str, **fields: object) -> None:
        logger.info(
            "call_delegation_stage",
            delegation_id=delegation_id,
            stage=stage,
            elapsed_ms=elapsed_ms_since(self._created_at[delegation_id]),
            **fields,
        )

    def _on_task_done(self, task: asyncio.Task[None]) -> None:
        self._tasks.pop(task, None)
        if not task.cancelled() and (error := task.exception()) is not None:
            logger.warning(
                "call_live_delegation_delivery_failed",
                error_type=type(error).__name__,
                traceback_frames=exception_frames(error),
            )

    @property
    def has_unsent_commentary(self) -> bool:
        """Return whether the SDK could send queued delegated commentary after reconnecting."""
        return bool(self._unsent_chunks)

    def on_reconnected(self) -> None:
        """Invalidate connection-scoped IDs and cancel their unfinished work."""
        self._speech_options = None
        if self._options.desktop_relay and (relay := self._options.desktop_relay()):
            relay.close()
        self._generation += 1
        self._delegation_ids.clear()
        for task in self._tasks:
            task.cancel()

    def stop(self) -> None:
        """Reject new work immediately when the provider session ends."""
        self._closed = True
        self.on_reconnected()

    async def aclose(self) -> None:
        """Cancel and settle delegation work before releasing the agent cache."""
        self.stop()
        if self._tasks:
            await asyncio.gather(*self._tasks, return_exceptions=True)


def _build_live_agent(  # noqa: C901 - SDK class is defined lazily
    options: LiveVoiceAgentOptions,
    instructions: str,
    suppress_wrapped_error: Callable[[], None],
    *,
    startup_speed: float | None = None,
) -> tuple[Agent, Callable[[float], None]]:
    """Load the optional SDK only when a Live call starts."""
    from livekit.agents import Agent  # noqa: PLC0415
    from livekit.plugins.openai.realtime import GPTLiveSession  # noqa: PLC0415

    class LiveCallAgent(Agent):
        def __init__(self) -> None:
            super().__init__(instructions=instructions, tools=[])
            self._delegations: _LiveDelegationRunner | None = None
            self._live_session: GPTLiveSession | None = None
            self._provider_close_task: asyncio.Task[None] | None = None
            self._last_recovered_content_close: float | None = None
            self._recovery_deadline: asyncio.TimerHandle | None = None
            self._awaiting_replacement_start = False
            self._exiting = False
            self._exit_task: asyncio.Task[None] | None = None
            self._voice_started_at = time.time()
            self._voice_usage: dict[str, LiveVoiceUsage] = {}
            self._usage_tasks: set[asyncio.Task[None]] = set()
            self._usage_lock = asyncio.Lock()
            self._saved_voice_usage: dict[str, LiveVoiceUsage] = {}
            self._speaking_rate: float | None = None

        def set_speaking_rate(self, rate: float) -> None:
            self._speaking_rate = rate
            if self._live_session is not None and not self._exiting:
                self._live_session.append_instructions(_live_speaking_rate_instruction(rate))

        async def on_enter(self) -> None:
            session = self.duplex_session
            if not isinstance(session, GPTLiveSession):
                msg = "GPT-Live requires a GPTLiveSession"
                raise TypeError(msg)
            self._live_session = session
            self._delegations = _LiveDelegationRunner(options, session)
            session.on("input_speech_started", self._delegations.on_speech_started)
            session.on("delegation_created", self._on_delegation)
            session.on("session_reconnected", self._on_reconnected)
            session.on("openai_server_event_received", self._on_server_event)
            session.on("openai_client_event_queued", self._on_client_event)
            if self._speaking_rate is not None:
                session.append_instructions(_live_speaking_rate_instruction(self._speaking_rate))

        def _on_delegation(self, event: GPTLiveDelegation) -> None:
            # A delegation can follow the accepted start in the same receive-loop turn.
            self._confirm_replacement_started()
            if self._delegations is not None and self._recovery_deadline is None:
                self._delegations.submit(event, self.chat_ctx)

        def _on_reconnected(self, _event: RealtimeSessionReconnectedEvent) -> None:
            self._awaiting_replacement_start = self._recovery_deadline is not None
            if self._delegations is not None:
                self._delegations.on_reconnected()
            if (
                self._live_session is not None
                and not self._exiting
                and self._speaking_rate is not None
                and self._speaking_rate != startup_speed
            ):
                self._live_session.append_instructions(_live_speaking_rate_instruction(self._speaking_rate))

        def _on_client_event(self, event: dict[str, Any]) -> None:
            if self._delegations is not None:
                self._delegations.on_client_event(event)

        def _on_server_event(self, event: dict[str, Any]) -> None:
            event_type = event.get("type")
            if event_type == "session.input_transcript.delta" and self._delegations is not None:
                delta = event.get("delta")
                if isinstance(delta, str) and delta.strip():
                    self._delegations.user_spoke()
            if event_type == "session.commentary.appended" and self._delegations is not None:
                self._delegations.on_commentary_acked(event)
            if event_type == "session.started":
                self._voice_started_at = time.time()
                if self._awaiting_replacement_start:
                    # The SDK handles this event synchronously after the raw callback.
                    asyncio.get_running_loop().call_soon(self._confirm_replacement_started)
            if event_type in {"session.usage.updated", "session.closed"}:
                self._capture_usage(event)
            if event_type == "session.closed":
                self._on_provider_close(event.get("reason"))
            elif event_type == "error" and not self._exiting and self._provider_close_task is None:
                error = event.get("error")
                if (
                    options.on_session_error is not None
                    and isinstance(error, dict)
                    and "content_filter" in (error.get("code"), error.get("type"))
                ):
                    suppress_wrapped_error()
                    options.on_session_error(_MODERATION_NOTICE)

        def _on_provider_close(self, reason: object) -> None:
            if reason not in ("close_requested", "expired", "content", "remote_hangup", "connection_lost"):
                reason = "unknown"
            ending = self._provider_close_task is not None or self._exiting
            delegations = self._delegations
            retryable = True
            fast_repeat_fallback = False
            queued_commentary_fallback = False
            if not ending and reason == "content":
                now = time.monotonic()
                previous = self._last_recovered_content_close
                elapsed = now - previous if previous is not None else None
                if self._recovery_deadline is not None or (
                    elapsed is not None and elapsed < _CONTENT_CLOSE_FAST_REPEAT_SECONDS
                ):
                    # If replaying history triggers another close, rejoin without that history.
                    fast_repeat_fallback = True
                elif elapsed is not None and elapsed < _CONTENT_CLOSE_RECOVERY_WINDOW_SECONDS:
                    retryable = False
                else:
                    # The SDK queue survives reconnect. Rejoin fresh rather than replay queued commentary.
                    queued_commentary_fallback = delegations is not None and delegations.has_unsent_commentary
                    if not queued_commentary_fallback:
                        logger.info("call_live_session_closed", reason=reason, action="recovering")
                        self._last_recovered_content_close = now
                        # Fence off the moderated delegation now; the SDK reconnects with its own history.
                        if delegations is not None:
                            delegations.on_reconnected()
                        self._recovery_deadline = asyncio.get_running_loop().call_later(
                            _CONTENT_CLOSE_RECOVERY_TIMEOUT_SECONDS,
                            self._on_recovery_timeout,
                        )
                        return

            logger.info(
                "call_live_session_closed",
                reason=reason,
                action="ending",
                fast_repeat_fallback=fast_repeat_fallback,
                queued_commentary_fallback=queued_commentary_fallback,
            )
            if not ending:
                self._end_provider_session(retryable=retryable)

        def _confirm_replacement_started(self) -> None:
            # The SDK resets session_id on reconnect and assigns it only after accepting session.started.
            if self._awaiting_replacement_start and self._live_session is not None and self._live_session.session_id:
                self._cancel_recovery_deadline()

        def _cancel_recovery_deadline(self) -> None:
            self._awaiting_replacement_start = False
            if self._recovery_deadline is not None:
                self._recovery_deadline.cancel()
                self._recovery_deadline = None

        def _on_recovery_timeout(self) -> None:
            self._confirm_replacement_started()
            if self._recovery_deadline is None:
                return
            logger.warning("call_live_session_recovery_timed_out")
            self._end_provider_session(retryable=True)

        def _end_provider_session(self, *, retryable: bool) -> None:
            self._cancel_recovery_deadline()
            if self._delegations is not None:
                self._delegations.stop()
            if self._live_session is not None:
                # Close the queue before the SDK can reconnect, even with max_retry=0.
                self._provider_close_task = asyncio.create_task(self._live_session.aclose())
            if not retryable and options.on_session_error is not None:
                options.on_session_error(_MODERATION_ENDED_NOTICE)
            if options.on_session_terminated is not None:
                options.on_session_terminated(retryable)

        def _capture_usage(self, event: dict[str, Any]) -> None:
            session_id = self._live_session.session_id if self._live_session is not None else None
            raw_usage = event.get("usage")
            seconds = raw_usage.get("seconds") if isinstance(raw_usage, dict) else None
            if options.record_usage is None or not session_id:
                return
            if (
                isinstance(seconds, bool)
                or not isinstance(seconds, (int, float))
                or not 0 <= seconds <= sys.float_info.max
            ):
                logger.warning("call_live_usage_invalid")
                return
            previous = self._voice_usage.get(session_id)
            usage = LiveVoiceUsage(
                provider_session_id=session_id,
                model=options.model,
                created_at=previous.created_at if previous is not None else self._voice_started_at,
                duration_seconds=max(float(seconds), previous.duration_seconds if previous is not None else 0.0),
                finalized=event["type"] == "session.closed" or (previous is not None and previous.finalized),
            )
            self._voice_usage[session_id] = usage
            task = asyncio.create_task(self._save_usage(session_id))
            self._usage_tasks.add(task)
            task.add_done_callback(self._usage_tasks.discard)

        async def _save_usage(self, session_id: str) -> None:
            # Read the newest cumulative total once admitted to the writer; a slow save cannot overtake it.
            async with self._usage_lock:
                usage = self._voice_usage[session_id]
                if self._saved_voice_usage.get(session_id) == usage or options.record_usage is None:
                    return
                try:
                    await options.record_usage(usage)
                except Exception as error:
                    logger.warning("call_live_usage_save_failed", error_type=type(error).__name__)
                else:
                    self._saved_voice_usage[session_id] = usage

        async def on_exit(self) -> None:
            self._exiting = True
            self._cancel_recovery_deadline()
            if self._exit_task is None:
                self._exit_task = asyncio.create_task(self._close())
            await wait_for_future_until_complete(self._exit_task)

        async def _close(self) -> None:
            if self._delegations is not None:
                await self._delegations.aclose()
            if self._live_session is not None:
                # Keep usage subscribed while the provider drains its final duration.
                # A disconnected SDK session re-raises its already-reported transport error.
                await asyncio.gather(self._live_session.aclose(), return_exceptions=True)
                self._live_session.off("delegation_created", self._on_delegation)
                if self._delegations is not None:
                    self._live_session.off("input_speech_started", self._delegations.on_speech_started)
                self._live_session.off("session_reconnected", self._on_reconnected)
                self._live_session.off("openai_server_event_received", self._on_server_event)
                self._live_session.off("openai_client_event_queued", self._on_client_event)
                self._live_session = None
            if self._provider_close_task is not None:
                await asyncio.gather(self._provider_close_task, return_exceptions=True)
            if self._usage_tasks:
                await asyncio.gather(*self._usage_tasks)
            # Retry the latest totals (including the provider's final duration) before releasing the call.
            for session_id in self._voice_usage:
                await self._save_usage(session_id)
                if self._saved_voice_usage.get(session_id) != self._voice_usage[session_id]:
                    logger.error("call_live_usage_unpersisted")

    agent = LiveCallAgent()
    return agent, agent.set_speaking_rate


class LiveVoiceSession(VoiceSession):
    """GPT-Live speech with client-side delegation, regardless of audio transport."""

    _live_agent: Agent | None = None
    _suppress_wrapped_error = False

    def _mark_moderation_error(self) -> None:
        # The SDK emits the wrapped error synchronously after the raw event and drops its code.
        self._suppress_wrapped_error = True
        asyncio.get_running_loop().call_soon(self._clear_moderation_error)

    def _clear_moderation_error(self) -> None:
        self._suppress_wrapped_error = False

    def _describe_session_error(self, event: ErrorEvent) -> str | None:
        if self._suppress_wrapped_error and event.error.type == "realtime_model_error" and event.error.recoverable:
            self._clear_moderation_error()
            return None
        return super()._describe_session_error(event)

    async def _start_live_agent(self, options: LiveVoiceAgentOptions) -> None:
        from livekit.agents import AgentSession, APIConnectOptions  # noqa: PLC0415
        from livekit.plugins.openai.realtime import GPTLiveModel  # noqa: PLC0415

        if options.close_responder is not None:
            self._owned_speech_resource_closers += (options.close_responder,)
        instructions = await options.get_instructions()
        startup_speed = self._pending_speaking_rate if self._pending_speaking_rate is not None else options.speed
        self._pending_speaking_rate = None
        if startup_speed is not None and startup_speed != 1.0:
            instructions = f"{instructions}\n\n{_live_speaking_rate_instruction(startup_speed)}"
        model = GPTLiveModel(
            model=options.model,
            api_key=options.api_key,
            base_url=OPENAI_BASE_URL_DEFAULT,
            voice=options.voice,
            delegation="client",
            # CallManager retries transport failures with a fresh provider queue.
            # The SDK can still reconnect after a graceful moderation close.
            conn_options=APIConnectOptions(max_retry=0),
        )
        self._owned_speech_resource_closers += (model.aclose,)
        session: AgentSession = AgentSession(llm=model)
        self._live_agent, self._set_model_speaking_rate = _build_live_agent(
            options,
            instructions,
            self._mark_moderation_error,
            startup_speed=startup_speed,
        )
        await self._start_session(session, self._live_agent, options)
        if options.greeting_instructions:
            session.generate_reply(instructions=options.greeting_instructions)

    async def aclose(self) -> None:
        """Settle delegates before the parent closes the normal agent cache."""
        agent, self._live_agent = self._live_agent, None
        try:
            if agent is not None:
                await agent.on_exit()
        finally:
            await super().aclose()


class LiveVoiceBridge(LiveVoiceSession, RealtimeVoiceBridge):
    """MatrixRTC media with GPT-Live speech."""

    _screen: ScreenTrack | None = None

    def _media_ready(self) -> bool:
        """Reassert encrypted data keys, never infer an unencrypted call from missing keys."""
        if self._e2ee_enabled:
            return self.data_encryption_ready()
        try:
            manager = self._room.e2ee_manager
            unencrypted = manager.enabled is False and manager.options is None
        except Exception:
            return False
        return self._e2ee_enabled is False and unencrypted

    def set_screen(self, identity: str, share_id: str, sid: str, on_frame: Callable[[str, int], None]) -> None:
        """Admit a single publication in this session's original media mode."""
        if (
            self._roster_vacated
            or self._participant_identities != {identity}
            or (self._e2ee_enabled and identity not in self._installed)
            or not self._media_ready()
        ):
            on_frame(share_id, 0)
            return
        if self._screen is None:
            self._screen = ScreenTrack(self._room, on_frame, media_e2ee=self._e2ee_enabled)
        self._screen.authorize(identity, share_id, sid)

    def clear_screen(self) -> None:
        """Drop all pending and active vision without closing voice."""
        if self._screen is not None:
            self._screen.clear()

    def speaking_screen(self) -> LatestScreenFrame | None:
        """Resolve the sole verified speaker again before attaching a snapshot."""
        if self._screen is None or self._audio_input is None or self._roster_vacated:
            return None
        frame = self._screen.latest()
        if frame and (not self._e2ee_enabled or frame.participant_identity in self._decrypted):
            try:
                mic = self._audio_input.sole_microphone(frame.participant_identity)
                if mic is not None and self._screen.receiver_enabled(frame.participant_identity, mic.sid):
                    return frame
            except Exception:
                self.clear_screen()
        return None

    async def aclose(self) -> None:
        """Unsubscribe before tearing down the room or waiting for pending voice work."""
        if self._screen is not None:
            await self._screen.aclose()
        await super().aclose()

    def bind_desktop(
        self,
        binding: str,
        identity: str,
        share_id: str,
        receive: Callable[[str | None], None],
    ) -> LiveRelay | None:
        """Relay only paired ciphertext to the sole caller, independent of media encryption."""
        if (
            self._room is None
            or self._roster_vacated
            or self._participant_identities != {identity}
            or identity == self._local_identity
        ):
            receive(None)
            return None
        return LiveRelay(
            self._room,
            binding,
            identity,
            share_id,
            receive,
            self._media_ready,
        )

    async def start_agent(self, options: CallVoiceAgentOptions) -> None:
        """Start GPT-Live on the connected room."""
        if not isinstance(options, LiveVoiceAgentOptions):
            msg = "LiveVoiceBridge requires live agent options"
            raise TypeError(msg)
        await self._start_live_agent(options)
