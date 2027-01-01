"""GPT-Live speech delegates authorized work to a normal MindRoom agent."""

from __future__ import annotations

import asyncio
import sys
import time
from collections import deque
from contextlib import suppress
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

from mindroom.background_tasks import wait_for_future_until_complete
from mindroom.logging_config import exception_frames, get_logger
from mindroom.matrix_rtc.live_relay import LiveRelay, desktop_turn
from mindroom.matrix_rtc.screen_share import is_ios_source, native_control_action
from mindroom.matrix_rtc.screen_track import LatestScreenFrame, ScreenTrack, media_mode_matches, receiver_enabled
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

    from livekit import rtc
    from livekit.agents import Agent, ErrorEvent
    from livekit.agents.llm import (
        ChatContext,
        InputSpeechStartedEvent,
        RealtimeModelError,
        RealtimeSessionReconnectedEvent,
    )
    from livekit.plugins.openai.realtime import GPTLiveDelegation, GPTLiveSession

    from mindroom.matrix_rtc.live_webrtc import LiveWebRTCSession, SettledCallerRequest
    from mindroom.matrix_rtc.screen_share import ScreenSource

__all__ = ["LiveVoiceBridge", "LiveVoiceSession"]

logger = get_logger(__name__)
_DELEGATION_ERROR = "Voice call error: the agent could not complete the delegated request. Please try again."
_EMPTY_DELEGATION_RESPONSE = "No response is available from the agent for this request."
_DESKTOP_BARGE_IN_GAP_MS = 800
_MISSED_FOLLOW_UP = "That follow-up wasn't run. Please ask again if you still want it."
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


_VIEW_ON = "Live {source} sharing is on. Use only fresh frames for the current view. Don't announce this change."
_VIEW_OFF = "Live {source} sharing is off. Earlier images are history only. Don't announce this change."


class _LiveDelegationRunner:
    """Own and serialize client delegations, including authorization admission."""

    def __init__(self, options: LiveVoiceAgentOptions, session: GPTLiveSession | LiveWebRTCSession) -> None:
        self._options = options
        self._session = session
        self._lock = asyncio.Lock()
        # Keep the paired relay epoch and whether a turn carries any capture-dependent access.
        self._tasks: dict[asyncio.Task[None], tuple[str | None, bool]] = {}
        self._delegation_ids: set[str] = set()
        self._message_ids: set[str] = set()
        self._pending_transcript = ""
        self._speech_options: LiveVoiceAgentOptions | None = None
        self._native_speech_binding: str | None = None
        self._latest_ordinary_request: str | None = None
        self._utterance = 0
        self._closed = False
        self._created_at: dict[str, float] = {}
        # Delegated commentary chunks as (delegation ID, chunk index, chunk count), first in
        # call order until the SDK sends them, then by the client event ID awaiting acknowledgement.
        self._unsent_chunks: deque[tuple[str, int, int]] = deque()
        self._unacked_chunks: dict[str, tuple[str, int, int]] = {}

    def user_spoke(self) -> None:
        """Snapshot the speaking share, not pixels; never carry it to a later delegation."""
        if self._closed:
            return
        self._utterance += 1
        if self._options.speech_responder is not None:
            responder = self._options.speech_responder()
            self._speech_options = replace(self._options, respond=responder) if responder else None

    def submit(self, delegation: GPTLiveDelegation, context: ChatContext) -> None:
        """Snapshot WebSocket speech synchronously before the SDK finalizes pending text."""
        from livekit.agents.llm import ChatMessage  # noqa: PLC0415

        if self._closed or delegation.id in self._delegation_ids:
            return
        self._delegation_ids.add(delegation.id)
        messages = tuple(
            (item.id, item.role, item.text_content)
            for item in context.items
            if isinstance(item, ChatMessage) and item.role in {"user", "assistant"} and item.text_content
        )
        self._schedule(delegation.id, messages, delegation.pending_transcript)

    def submit_native(self, identifier: str, caller: SettledCallerRequest) -> None:
        """Schedule exactly the caller words the WebRTC adapter settled and consumed once."""
        if not self._closed:
            self._schedule(identifier, (), "", caller=caller)

    def _schedule(
        self,
        identifier: str,
        messages: tuple[tuple[str, str, str], ...],
        pending: str,
        *,
        caller: SettledCallerRequest | None = None,
    ) -> None:
        self._created_at[identifier] = time.monotonic()
        self._log_stage(identifier, "created")
        speech, self._speech_options = self._speech_options, None
        if caller is None:
            binding = self._desktop_binding()
        else:
            control = native_control_action(caller.text) is not None
            binding = self._native_speech_binding if control else None
            self._native_speech_binding = None
            if not control and speech is None:
                self._latest_ordinary_request = identifier
        task = asyncio.create_task(
            self._answer(
                identifier,
                messages,
                pending,
                utterance=self._utterance,
                speech=speech,
                binding=binding,
                caller=caller,
            ),
        )
        self._tasks[task] = binding, binding is not None or speech is not None
        task.add_done_callback(self._on_task_done)

    def _desktop_binding(self) -> str | None:
        relay = self._options.desktop_relay() if self._options.desktop_relay else None
        return relay.turn if relay is not None and not relay.closed else None

    def on_speech_started(self, _event: InputSpeechStartedEvent) -> None:
        """Speech over an active or queued delegate interrupts control, not the voice call."""
        self.interrupt_desktop()
        if self._options.native_video:
            self._native_speech_binding = self._desktop_binding()

    def interrupt_desktop(self) -> None:
        """Fence the active and queued desktop actions without cancelling the voice request."""
        relay = self._options.desktop_relay() if self._options.desktop_relay else None
        if relay is not None and any(binding == relay.turn for binding, _ in self._tasks.values()):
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

    def _admit_caller_request(self, identifier: str, caller: SettledCallerRequest, utterance: int) -> bool:
        source = self._options.caller_speech_source
        if source is None or source() != caller.source:
            return False
        if utterance == self._utterance and asyncio.get_running_loop().time() < caller.expires_at:
            return True
        # Report only the newest ordinary follow-up, not a stack of notices for older requests.
        if self._latest_ordinary_request == identifier:
            self._append_commentary(identifier, [_MISSED_FOLLOW_UP])
        return False

    async def _answer(
        self,
        identifier: str,
        messages: tuple[tuple[str, str, str], ...],
        pending: str,
        *,
        utterance: int,
        speech: LiveVoiceAgentOptions | None,
        binding: str | None,
        caller: SettledCallerRequest | None,
    ) -> None:
        task = asyncio.current_task()
        assert task is not None
        async with self._lock:
            self._log_stage(identifier, "lock_acquired")
            if self._closed or task.cancelling():
                return
            options = speech if speech is not None and utterance == self._utterance else self._options
            if caller is None:
                prompt, self._pending_transcript = self._prompt(messages, " ".join(pending.split()))
                # Work can execute tools even without delivering a reply. Never label it as new context again.
                self._message_ids.update(identifier for identifier, _, _ in messages)
            else:
                if not self._admit_caller_request(identifier, caller, utterance):
                    return
                prompt = caller.text
                if binding is not None and binding != self._desktop_binding():
                    binding = None
            desktop_turn.set(binding)
            try:
                response = await options.respond(prompt, options.on_tools_executed)
                self._log_stage(identifier, "response_done", response_chars=len(response.text))
                if self._closed or task.cancelling():
                    return
                self._append_commentary(
                    identifier,
                    list(_commentary_chunks(response.text or _EMPTY_DELEGATION_RESPONSE)),
                )
            except Exception as error:
                logger.warning(
                    "call_live_delegation_failed",
                    delegation_id=identifier,
                    error_type=type(error).__name__,
                    traceback_frames=exception_frames(error),
                )
                if self._closed or task.cancelling():
                    return
                if self._options.on_session_error is not None:
                    self._options.on_session_error(_DELEGATION_ERROR)
                self._append_commentary(identifier, [_DELEGATION_ERROR])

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

    def retire_speech(self, *, capture_only: bool = True) -> None:
        """Invalidate pending speaker access and cancel only capture-bound work on share changes."""
        self._speech_options = None
        self._native_speech_binding = None
        if self._options.desktop_relay and (relay := self._options.desktop_relay()):
            relay.close()
        for task, (_, capture_bound) in self._tasks.items():
            if (capture_bound or not capture_only) and not task.cancelling():
                task.cancel()

    def on_reconnected(self) -> None:
        """Invalidate connection-scoped IDs and cancel their unfinished work."""
        self.retire_speech(capture_only=False)
        self._delegation_ids.clear()
        self._latest_ordinary_request = None

    def stop(self) -> None:
        """Permanently stop admission and commentary delivery before any teardown awaits."""
        if self._closed:
            return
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
    native_event: Callable[[dict[str, Any]], None] | None = None,
) -> tuple[
    Agent,
    Callable[[float], None],
    Callable[[GPTLiveSession | LiveWebRTCSession], bool],
    Callable[[bool], None],
    Callable[[], None],
]:
    """Load the optional SDK only when a Live call starts."""
    from livekit.agents import Agent  # noqa: PLC0415
    from livekit.plugins.openai.realtime import GPTLiveSession  # noqa: PLC0415

    class LiveCallAgent(Agent):
        def __init__(self) -> None:
            super().__init__(instructions=instructions, tools=[])
            self._delegations: _LiveDelegationRunner | None = None
            self._live_session: GPTLiveSession | LiveWebRTCSession | None = None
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
            self._ws_speech_end_ms: int | None = None

        def set_speaking_rate(self, rate: float) -> None:
            self._speaking_rate = rate
            if self._live_session is not None and not self._exiting:
                self._live_session.append_instructions(_live_speaking_rate_instruction(rate))

        async def on_enter(self) -> None:
            if options.native_video:
                return  # The native model attaches before it configures or starts the peer.
            session = self.duplex_session
            if not isinstance(session, GPTLiveSession):
                msg = "GPT-Live requires a GPTLiveSession"
                raise TypeError(msg)
            self.attach(session)

        def attach(self, session: GPTLiveSession | LiveWebRTCSession) -> bool:
            if self._exiting and not isinstance(session, GPTLiveSession):
                session.stop()
                return False
            self._live_session = session
            self._delegations = _LiveDelegationRunner(options, session)
            if self._exiting:
                self._delegations.stop()
            session.on("input_speech_started", self._delegations.on_speech_started)
            if isinstance(session, GPTLiveSession):
                session.on("delegation_created", self._on_delegation)
            else:
                session.on("caller_delegation", self._delegations.submit_native)
                session.on("error", self._on_native_error)
            session.on("session_reconnected", self._on_reconnected)
            session.on("openai_server_event_received", self._on_server_event)
            session.on("openai_client_event_queued", self._on_client_event)
            if self._speaking_rate is not None:
                session.append_instructions(_live_speaking_rate_instruction(self._speaking_rate))
            return True

        def _on_delegation(self, event: GPTLiveDelegation) -> None:
            if event.mode != "client":
                return
            # A delegation can follow the accepted start in the same receive-loop turn.
            self._confirm_replacement_started()
            if self._delegations is not None and self._recovery_deadline is None:
                self._delegations.submit(event, self.chat_ctx)

        def retire_speech(self, capture_only: bool) -> None:
            if self._live_session is not None and not isinstance(self._live_session, GPTLiveSession):
                self._live_session.retire_caller_speech()
            if self._delegations is not None:
                self._delegations.retire_speech(capture_only=capture_only)

        def _on_reconnected(self, _event: RealtimeSessionReconnectedEvent) -> None:
            self._ws_speech_end_ms = None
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

        def _on_native_error(self, error: RealtimeModelError) -> None:
            if not error.recoverable:
                # Fence the call now; the SDK still owns error reporting and teardown.
                self.fence_shutdown()

        def _on_server_event(self, event: dict[str, Any]) -> None:
            event_type = event.get("type")
            if native_event is not None:
                native_event(event)
            if event_type == "session.input_transcript.delta":
                self._on_input_transcript(event)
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
            elif event_type == "error":
                self._notice_moderation(event.get("error"))

        def _on_input_transcript(self, event: dict[str, Any]) -> None:
            delegations = self._delegations
            if delegations is None or not isinstance(delta := event.get("delta"), str) or not delta.strip():
                return
            if not options.native_video:
                start, end = event.get("start_ms"), event.get("end_ms")
                previous_end = self._ws_speech_end_ms
                if type(start) is int and previous_end is not None and start - previous_end > _DESKTOP_BARGE_IN_GAP_MS:
                    # A pause can interrupt desktop work even when the SDK sees no timed reply to end the turn.
                    delegations.interrupt_desktop()
                if type(end) is int:
                    self._ws_speech_end_ms = max(end, previous_end or 0)
            delegations.user_spoke()

        def _notice_moderation(self, error: object) -> None:
            if (
                not self._exiting
                and self._provider_close_task is None
                and options.on_session_error is not None
                and isinstance(error, dict)
                and "content_filter" in (error.get("code"), error.get("type"))
            ):
                if not options.native_video:  # The WebRTC adapter does not re-emit a handled moderation error.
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
            if not ending and reason == "content" and not options.native_video:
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
            self.fence_shutdown()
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

        def _stop_native_playout(self) -> None:
            try:
                session = self.session
            except RuntimeError:  # No SDK activity before startup or after exit.
                return
            session.output.set_audio_enabled(False)
            if (output := session.output.audio) is not None:
                output.clear_buffer()
            # Interrupt local speech handles; the Duplex adapter cannot cancel the provider's own speech.
            session.interrupt(force=True)

        def fence_shutdown(self) -> None:
            stop_native_playout = options.native_video and not self._exiting
            self._exiting = True
            if stop_native_playout:
                self._stop_native_playout()
            self._cancel_recovery_deadline()
            if self._live_session is not None and not isinstance(self._live_session, GPTLiveSession):
                self._live_session.stop()
            if self._delegations is not None:
                self._delegations.stop()

        async def on_exit(self) -> None:
            self.fence_shutdown()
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
                if isinstance(self._live_session, GPTLiveSession):
                    self._live_session.off("delegation_created", self._on_delegation)
                else:
                    self._live_session.off("error", self._on_native_error)
                    if self._delegations is not None:
                        self._live_session.off("caller_delegation", self._delegations.submit_native)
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

    return agent, agent.set_speaking_rate, agent.attach, agent.retire_speech, agent.fence_shutdown


class LiveVoiceSession(VoiceSession):
    """GPT-Live speech with client-side delegation, regardless of audio transport."""

    _live_agent: Agent | None = None
    _suppress_wrapped_error = False
    _fence_shutdown: Callable[[], None] | None = None

    def fence_shutdown(self) -> None:
        """Retire native media and delegated work without detaching provider usage listeners."""
        if self._fence_shutdown is not None:
            self._fence_shutdown()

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

    async def _start_live_agent(
        self,
        options: LiveVoiceAgentOptions,
        *,
        native_attach: Callable[[LiveWebRTCSession, Callable[[bool], None]], None] | None = None,
        native_event: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        from livekit.agents import AgentSession, APIConnectOptions  # noqa: PLC0415
        from livekit.plugins.openai.realtime import GPTLiveModel  # noqa: PLC0415

        if native_attach is None and options.native_video:
            options = replace(options, native_video=False)
        if options.close_responder is not None:
            self._owned_speech_resource_closers += (options.close_responder,)
        instructions = await options.get_instructions()
        startup_speed = self._pending_speaking_rate if self._pending_speaking_rate is not None else options.speed
        self._pending_speaking_rate = None
        if startup_speed is not None and startup_speed != 1.0:
            instructions = f"{instructions}\n\n{_live_speaking_rate_instruction(startup_speed)}"
        self._live_agent, self._set_model_speaking_rate, attach, invalidate, self._fence_shutdown = _build_live_agent(
            options,
            instructions,
            self._mark_moderation_error,
            startup_speed=startup_speed,
            native_event=native_event,
        )
        native_session: LiveWebRTCSession | None = None
        if native_attach is not None:
            from mindroom.matrix_rtc.live_webrtc import LiveWebRTCModel  # noqa: PLC0415

            def attach_native(session: LiveWebRTCSession) -> None:
                nonlocal native_session
                native_session = session
                if attach(session):
                    native_attach(session, invalidate)

            model = LiveWebRTCModel(
                api_key=options.api_key,
                voice=options.voice,
                instructions=instructions,
                on_session=attach_native,
                caller_speech_source=options.caller_speech_source,
            )
        else:
            model = GPTLiveModel(
                model=options.model,
                api_key=options.api_key,
                base_url=OPENAI_BASE_URL_DEFAULT,
                voice=options.voice,
                delegation="client",
                # Retry in CallManager with a fresh provider queue, except graceful SDK moderation recovery.
                conn_options=APIConnectOptions(max_retry=0),
            )
        self._owned_speech_resource_closers += (model.aclose,)
        session: AgentSession = AgentSession(llm=model)
        await self._start_session(session, self._live_agent, options)
        if native_session is not None:
            await native_session.wait_ready()
        if options.greeting_instructions:
            session.generate_reply(instructions=options.greeting_instructions)

    async def aclose(self) -> None:
        """Settle delegates before the parent closes the normal agent cache."""
        agent, self._live_agent = self._live_agent, None
        self._fence_shutdown = None
        try:
            if agent is not None:
                await agent.on_exit()
        finally:
            await super().aclose()


def _fresh_native_stamp(captured: int) -> bool:
    return 0 <= time.monotonic_ns() // 1_000_000 - captured <= 3000


@dataclass(slots=True)
class _NativeScreen:
    generation: int
    source: ScreenSource = "screen"
    pending: tuple[rtc.VideoFrame, int, Callable[[], bool]] | None = None
    admitted: bool = False
    viewing: bool = False
    last_sample: int = 0


class LiveVoiceBridge(LiveVoiceSession, RealtimeVoiceBridge):
    """MatrixRTC media with GPT-Live speech."""

    _screen: ScreenTrack | None = None
    _native: _NativeScreen | None = None
    _last_view_source: ScreenSource = "screen"
    _native_session: LiveWebRTCSession | None = None
    _native_interrupted = False
    _retire_speech: Callable[[bool], None] | None = None
    _detach_native_room_listeners: Callable[[], None] | None = None

    def _media_ready(self) -> bool:
        """Reassert encrypted data keys, never infer an unencrypted call from missing keys."""
        if self._e2ee_enabled:
            return self.data_encryption_ready()
        return media_mode_matches(self._room, media_e2ee=self._e2ee_enabled)

    def set_screen(self, identity: str, share_id: str, sid: str, on_frame: Callable[[str, int], None]) -> None:
        """Admit a single publication in this session's original media mode."""
        self._invalidate_speech()
        self._set_screen(identity, share_id, sid, on_frame)

    def _set_screen(
        self,
        identity: str,
        share_id: str,
        sid: str,
        on_frame: Callable[[str, int], None],
        *,
        on_ready: Callable[[], None] | None = None,
        on_video: Callable[[rtc.VideoFrame, int, Callable[[], bool]], None] | None = None,
        source: ScreenSource = "screen",
        prepare_receiver: Callable[[str], None] | None = None,
    ) -> None:
        if (
            self._roster_vacated
            or self._participant_identities != {identity}
            or (self._e2ee_enabled and identity not in self._installed)
            or not self._media_ready()
        ):
            on_frame(share_id, 0)
            return
        if self._screen is None:
            self._screen = ScreenTrack(self._room, media_e2ee=self._e2ee_enabled)

        def report(share_id: str, captured: int) -> None:
            if not captured and on_video is None:
                self._invalidate_speech()
            on_frame(share_id, captured)

        self._screen.authorize(
            identity,
            share_id,
            sid,
            on_sample=report,
            on_ready=on_ready,
            on_video=on_video,
            source=source,
            prepare_receiver=prepare_receiver,
        )

    def set_native_screen(
        self,
        identity: str,
        share_id: str,
        sid: str,
        generation: int,
        on_ready: Callable[[], None],
        on_frame: Callable[[str, int], None],
        *,
        source: ScreenSource = "screen",
        sender_key: bytes | None = None,
    ) -> None:
        """Subscribe only to the exact publication, keeping its initial sample out of the provider."""
        self.clear_screen()
        self._invalidate_speech()
        session = self._native_session
        encrypted_sender = is_ios_source(source) and self._e2ee_enabled
        if (
            self._native_interrupted
            or session is None
            or not session.video_ready
            or encrypted_sender != (sender_key is not None)
            or (sender_key is not None and len(sender_key) != 32)
        ):
            on_frame(share_id, 0)
            return
        grant = self._native = _NativeScreen(generation, source)

        def lost(share_id: str, captured: int) -> None:
            if not captured and self._native is grant:
                self._stop_viewing()
            on_frame(share_id, captured)

        def sample(frame: rtc.VideoFrame, captured: int, valid: Callable[[], bool]) -> None:
            if self._native is not grant:
                return
            if not session.video_ready:
                self.clear_screen()
                return
            grant.pending = frame, captured, valid
            if grant.last_sample == 0 or captured - grant.last_sample >= 250:
                grant.last_sample = captured
                on_frame(share_id, captured)
            self._publish_native(grant)

        def prepare_receiver(publisher: str) -> None:
            assert sender_key is not None
            # It is not a MatrixRTC member and must not enter the audio key or roster path.
            try:
                self._room.e2ee_manager.key_provider.set_key(publisher, sender_key, 0)
            finally:
                self._restore_data_key()

        # Each grant binds its own callbacks; a retired reader cannot report a later grant.
        self._set_screen(
            identity,
            share_id,
            sid,
            lost,
            on_ready=on_ready,
            on_video=sample,
            source=source,
            prepare_receiver=prepare_receiver if encrypted_sender else None,
        )

    def admit_native_screen(self, generation: int) -> None:
        """Apply only the parent reply for the current fresh sample generation."""
        if (grant := self._native) is not None and grant.generation == generation and not grant.admitted:
            self._invalidate_speech()
            grant.admitted = True
            self._publish_native(grant)

    def _publish_native(self, grant: _NativeScreen) -> None:
        session = self._native_session
        if not grant.admitted or grant.pending is None or session is None:
            return
        frame, captured, bound = grant.pending
        grant.pending = None

        def valid() -> bool:
            return self._native is grant and _fresh_native_stamp(captured) and bound()

        if not session.publish_video(frame, valid):
            self.clear_screen()
            return
        if not grant.viewing:
            self._last_view_source = grant.source
            session.append_instructions(_VIEW_ON.format(source=grant.source))
            grant.viewing = True

    def _stop_viewing(self) -> None:
        grant, self._native = self._native, None
        if grant is not None:
            self._invalidate_speech()
            grant.pending = None
            if (session := self._native_session) is not None:
                session.clear_video()
                if grant.viewing and session.video_ready:
                    session.append_instructions(_VIEW_OFF.format(source=grant.source))

    def _native_event(self, event: dict[str, Any]) -> None:
        if event.get("type") in {"error", "session.closed"}:
            self.clear_screen()
        elif event.get("type") == "session.resumed" and self._native_session is not None:
            viewing = self._native and self._native.viewing and self._screen is not None and self._screen.active()
            instructions = _VIEW_ON if viewing else _VIEW_OFF
            self._native_session.append_instructions(instructions.format(source=self._last_view_source))

    def _invalidate_speech(self, *, capture_only: bool = True) -> None:
        if self._retire_speech is not None:
            self._retire_speech(capture_only)

    def _attach_native(
        self,
        session: LiveWebRTCSession,
        invalidate: Callable[[bool], None],
        terminate: Callable[[bool], None] | None,
    ) -> None:
        if self._native_interrupted:
            session.stop()
            return
        if self._detach_native_room_listeners is not None:
            self._detach_native_room_listeners()
        self._native_session = session
        self._retire_speech = invalidate
        room = self._room
        events = ("reconnecting", "reconnected", "disconnected", "moved")

        def connection_changed(*_event: object) -> None:
            if self._native_interrupted:
                return
            self.fence_shutdown()
            if terminate is not None:
                terminate(True)

        def detach() -> None:
            for event in events:
                room.off(event, connection_changed)

        self._detach_native_room_listeners = detach
        for event in events:
            room.on(event, connection_changed)

    def fence_shutdown(self) -> None:
        """Revoke native media and detach room listeners before any teardown can wait."""
        self._native_interrupted = True
        super().fence_shutdown()
        detach, self._detach_native_room_listeners = self._detach_native_room_listeners, None
        if detach is not None:
            detach()
        self.clear_screen()

    def _caller_speech_source(self) -> tuple[str, str] | None:
        if (
            self._native_interrupted
            or self._roster_vacated
            or self._audio_input is None
            or len(self._participant_identities) != 1
        ):
            return None
        identity = next(iter(self._participant_identities))
        with suppress(Exception):
            if (
                (
                    len(self._room.remote_participants) == 1
                    or (self._screen is not None and self._screen.has_video_only_ios_peer(identity))
                )
                and self._room.isconnected()
                and media_mode_matches(self._room, media_e2ee=self._e2ee_enabled)
                and (not self._e2ee_enabled or identity in self._decrypted)
                and (microphone := self._audio_input.sole_microphone(identity)) is not None
                and receiver_enabled(self._room, identity, microphone.sid, media_e2ee=self._e2ee_enabled)
            ):
                return identity, microphone.sid
        return None

    def set_participant_identities(self, participant_identities: frozenset[str]) -> None:
        """Drop unsettled requests at a roster boundary even when no screen has been shared."""
        if self._roster_vacated or self._participant_identities != participant_identities:
            self.clear_screen()
            self._invalidate_speech(capture_only=False)
        super().set_participant_identities(participant_identities)

    def vacate_roster(self) -> None:
        """The departed caller cannot authorize pending work despite SFU media still being present."""
        self.clear_screen()
        self._invalidate_speech(capture_only=False)
        super().vacate_roster()

    def clear_screen(self) -> None:
        """Drop all pending and active vision without closing voice."""
        self._stop_viewing()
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
                if mic is not None and receiver_enabled(
                    self._room,
                    frame.participant_identity,
                    mic.sid,
                    media_e2ee=self._e2ee_enabled,
                ):
                    return frame
            except Exception:
                self.clear_screen()
        return None

    async def aclose(self) -> None:
        """Unsubscribe before tearing down the room or waiting for pending voice work."""
        self.fence_shutdown()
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
        if options.native_video:
            await self._start_live_agent(
                replace(options, caller_speech_source=self._caller_speech_source),
                native_attach=lambda session, invalidate: self._attach_native(
                    session,
                    invalidate,
                    options.on_session_terminated,
                ),
                native_event=self._native_event,
            )
        else:
            await self._start_live_agent(options)
