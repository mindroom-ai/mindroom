"""Main-process side of a GPT-Live call whose media runs in its own process.

``ProcessLiveVoiceBridge`` is the ``VoiceBridgeLike`` the call session drives.
It starts ``mindroom.matrix_rtc.audio_child``, which runs the LiveKit room,
frame encryption, the agent session and GPT-Live, and talks to it over an
inherited socket. The main process keeps everything that needs MindRoom state:
resolving instructions, running delegations, storing transcripts and usage,
and closing the delegate. Stalls on the main event loop then delay only those
steps, never the call audio.

A new audio process spends about 1.5 s importing the LiveKit Agents SDK, so
one idle process is kept started ahead of the next call.
"""

from __future__ import annotations

import asyncio
import contextlib
import os
import signal
import socket
import subprocess
import sys
from typing import TYPE_CHECKING, Any, Protocol
from uuid import UUID, uuid4

from mindroom.logging_config import current_log_file, exception_frames, get_logger, subprocess_logging_env
from mindroom.matrix_rtc.audio_protocol import desktop_writable, encode_frame, encode_key, read_frame
from mindroom.matrix_rtc.live_desktop import LiveDesktop, delegated_desktop
from mindroom.matrix_rtc.live_relay import desktop_turn, valid_packet
from mindroom.matrix_rtc.screen_share import ScreenConsent, ScreenShare, native_control_action, verified_caller_turn
from mindroom.matrix_rtc.voice_agent import LiveVoiceAgentOptions, LiveVoiceUsage

if TYPE_CHECKING:
    from collections.abc import Callable

    from mindroom.matrix_rtc.focus import SfuGrant
    from mindroom.matrix_rtc.voice_agent import CallVoiceAgentOptions

__all__ = ["ProcessLiveVoiceBridge", "prewarm_call_audio_process"]

logger = get_logger(__name__)

_CLOSED_TIMEOUT_S = 10.0
_EXIT_TIMEOUT_S = 5.0
_CHILD_ENV_KEYS = (
    "PATH",
    "HOME",
    "PYTHONPATH",
    "LD_LIBRARY_PATH",
    "DYLD_LIBRARY_PATH",
    "NIX_LD_LIBRARY_PATH",
    "SSL_CERT_FILE",
    "SSL_CERT_DIR",
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "NO_PROXY",
    "ALL_PROXY",
    "http_proxy",
    "https_proxy",
    "no_proxy",
    "all_proxy",
)


class _ChildProcess(Protocol):
    """The started call audio process."""

    async def wait(self) -> int:
        """Return the exit code once the process has exited."""
        ...

    def running(self) -> bool:
        """Return whether the process has not exited yet."""
        ...

    def kill(self) -> None:
        """Kill the process and its group."""
        ...


class _PopenChild:
    def __init__(self, process: subprocess.Popen[bytes]) -> None:
        self._process = process

    async def wait(self) -> int:
        return await asyncio.to_thread(self._process.wait)

    def running(self) -> bool:
        return self._process.poll() is None

    def kill(self) -> None:
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(self._process.pid, signal.SIGKILL)


def _spawn_audio_child(child_socket: socket.socket) -> _ChildProcess:
    """Start the call audio process on one end of a socketpair; secrets only ever cross that socket."""
    fd = child_socket.fileno()
    args = [sys.executable, "-m", "mindroom.matrix_rtc.audio_child", "--fd", str(fd)]
    if (log_file := current_log_file()) is not None:
        args += ["--log-file", str(log_file)]
    env = {key: value for key in _CHILD_ENV_KEYS if (value := os.environ.get(key)) is not None}
    env.update({key: value for key, value in os.environ.items() if key.startswith("LIVEKIT_")})
    env.update(subprocess_logging_env())
    # argv is this interpreter, a fixed module, the fd and MindRoom's own log path, run without a shell.
    process = subprocess.Popen(  # nosemgrep: dangerous-subprocess-use-audit
        args,
        pass_fds=(fd,),
        start_new_session=True,
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
    )
    child_socket.close()
    return _PopenChild(process)


class _WarmAudioProcess:
    """One idle call audio process, started before it is needed."""

    def __init__(self, spawn: Callable[[socket.socket], _ChildProcess] = _spawn_audio_child) -> None:
        self._spawn = spawn
        self._idle: tuple[socket.socket, _ChildProcess] | None = None

    def prewarm(self) -> None:
        """Start the idle process unless a live one is already waiting."""
        if self._idle is not None:
            if self._idle[1].running():
                return
            self._idle[0].close()
        main_socket, child_socket = socket.socketpair()
        try:
            self._idle = (main_socket, self._spawn(child_socket))
        except OSError:
            main_socket.close()
            child_socket.close()
            raise

    def take(self) -> tuple[socket.socket, _ChildProcess]:
        """Hand the idle process to a call and start the next call's process."""
        self.prewarm()
        assert self._idle is not None
        taken, self._idle = self._idle, None
        try:
            self.prewarm()
        except OSError:
            logger.warning("call_audio_prewarm_failed", exc_info=True)
        return taken


_warm_audio_process = _WarmAudioProcess()
prewarm_call_audio_process = _warm_audio_process.prewarm


class ProcessLiveVoiceBridge:
    """One GPT-Live call whose media runs in a child process."""

    def __init__(
        self,
        *,
        local_identity: str,
        e2ee_enabled: bool,
        start_child: Callable[[], tuple[socket.socket, _ChildProcess]] = _warm_audio_process.take,
    ) -> None:
        main_socket, self._child = start_child()
        self._queued: list[dict[str, Any]] = [{"type": "Start", "local_identity": local_identity, "e2ee": e2ee_enabled}]
        self._writer: asyncio.StreamWriter | None = None
        self._replies: dict[int, asyncio.Future[None]] = {}
        self._next_request = 0
        self._options: LiveVoiceAgentOptions | None = None
        self._on_own_key_failure: Callable[[], None] | None = None
        self._agent_started = False
        self._encrypted = e2ee_enabled
        self._roster: frozenset[str] = frozenset()
        self._desktop: Callable[[str | None], None] | None = None
        self.live_desktop: LiveDesktop | None = None
        self._turn: str | None = None
        self._binding: str | None = None
        self._bound: asyncio.Event | None = None
        self._finishing = False
        self._close_task: asyncio.Task[None] | None = None
        self._closed = asyncio.Event()
        self._gone = asyncio.Event()
        self._termination_reported = False
        self._responds: dict[int, asyncio.Task[None]] = {}
        self._usage_saves: asyncio.Task[None] | None = None
        self._unsaved_usage: dict[str, LiveVoiceUsage] = {}
        self._screen = ScreenConsent(self._send)
        self._screen_request: int | None = None
        self._channel = asyncio.get_running_loop().create_task(self._run_channel(main_socket))

    @property
    def media_e2ee(self) -> bool:
        """The fixed mode passed to the audio child at startup."""
        return self._encrypted

    def update_screen(
        self,
        share: ScreenShare,
        *,
        active: bool,
        allowed: Callable[[], bool],
        ack: Callable[[bool], None] | None = None,
        ready: Callable[[], bool] = lambda: True,
        native_ready: Callable[[], None] | None = None,
        parent_key: bytes | None = None,
    ) -> bool:
        """Report whether this publication was handled, so a pending Start remains retryable."""

        def authorized() -> bool:
            return not self._delegation_stopped() and self._roster == {share.identity} and allowed()

        def available() -> bool | None:
            if not self._agent_started or not self._options or not ready():
                return None
            if native_ready is not None:
                return self._options.native_video and self._options.on_native_exposure is not None
            check = self._options.screen_available
            return check() if check else False

        def pin_device() -> None:
            assert self._options is not None
            assert self._options.on_native_exposure is not None
            self._options.on_native_exposure(share.device_id)

        return self._screen.update(
            share,
            active=active,
            allowed=authorized,
            ack=ack,
            available=available,
            native_ready=native_ready,
            native_admit=pin_device if native_ready is not None else None,
            parent_key=parent_key,
        )

    def screen_capture_ready(self, share: ScreenShare) -> bool:
        """Revalidate the native grant immediately before releasing the blank publisher."""
        return self._screen.pending(share)

    def clear_screen(self) -> None:
        """Revoke vision and control without interrupting voice."""
        self.close_desktop()
        self._screen.clear()

    def set_screen_listener(self, callback: Callable[[ScreenShare | None], None]) -> None:
        """Report matched samples and loss of live freshness, without transporting images."""
        self._screen.listener = callback

    def current_screen_share(self) -> ScreenShare | None:
        """Return an active, authenticated share only while matched media is arriving."""
        return self._screen.current()

    def set_participant_identities(self, participant_identities: frozenset[str]) -> None:
        """Restrict the child's media to the current Matrix call roster."""
        if self._roster != participant_identities:
            self.clear_screen()
            self._roster = participant_identities
        self._send({"type": "SetRoster", "identities": sorted(participant_identities)})

    def vacate_roster(self) -> None:
        """Keep the child's last roster after the Matrix roster emptied (see ``RealtimeVoiceBridge.vacate_roster``)."""
        self.clear_screen()
        self._roster = frozenset()
        self._send({"type": "VacateRoster"})

    def current_desktop_turn(self) -> bool:
        """Check the binding captured when GPT-Live submitted this delegation."""
        return self._desktop is not None and self._turn == desktop_turn.get()

    def _receive_desktop(self, binding: str, packet: str | None) -> None:
        if self._desktop is None or binding != self._binding:
            return
        if packet is None:
            self.close_desktop()
            return
        try:
            if packet == ":bound" and self._bound is not None:
                self._bound.set()
            elif packet.endswith(":interrupt"):
                self._turn = packet.removesuffix(":interrupt")
                self._desktop("")
            else:
                self._desktop(packet)
        except Exception:
            if self._binding == binding:
                self.close_desktop()

    def bind_desktop(
        self,
        receive: Callable[[str | None], None],
        *,
        identity: str,
        share_id: str,
    ) -> Callable[[str], None]:
        """Bind a paired session. Only synchronous enqueue is guaranteed; failures invalidate via None."""
        unavailable = "Live desktop transport unavailable."
        if self._finishing:
            raise RuntimeError(unavailable)
        self.close_desktop()
        share = self.current_screen_share()
        if (
            share is None
            or share.source != "screen"
            or (share.identity, share.share_id) != (identity, share_id)
            or not self._agent_started
            or self._delegation_stopped()
            or not identity
            or self._roster != {identity}
            or str(UUID(share_id)) != share_id
            or not desktop_writable(self._writer)
        ):
            raise RuntimeError(unavailable)
        binding = uuid4().hex
        self._send({"type": "DesktopBind", "binding": binding, "identity": identity, "share_id": share_id})
        self._turn = binding
        self._bound = asyncio.Event()
        self._binding, self._desktop = binding, receive

        def send(packet: str) -> None:
            if self._binding != binding:
                raise RuntimeError(unavailable)
            if not valid_packet(packet) or not desktop_writable(self._writer):
                self.close_desktop()
                raise RuntimeError(unavailable)
            self._send({"type": "DesktopPacket", "binding": binding, "packet": packet, "final": self._finishing})

        return send

    async def wait_desktop_bound(self) -> bool:
        """Wait only for this binding. A torn-down or superseded registration is never ready."""
        bound = self._bound
        if bound is None:
            return False
        async with asyncio.timeout(2):
            await bound.wait()
        return self._bound is bound

    def close_desktop(self) -> None:
        """Invalidate both relay directions before yielding, without closing the voice channel."""
        if self._desktop is None:
            return
        receive, self._desktop = self._desktop, None
        if self._bound is not None:
            self._bound.set()
            self._bound = None
        # The owner may enqueue an authenticated priority cancel synchronously, never after returning.
        self._finishing = True
        with contextlib.suppress(Exception):
            receive(None)
        self._finishing = False
        binding, self._binding = self._binding, None
        self._send({"type": "DesktopPacket", "binding": binding, "packet": None})

    async def connect(self, grant: SfuGrant) -> None:
        """Connect the child to the SFU."""
        await self._call({"type": "Connect", "url": grant.url, "jwt": grant.jwt})

    def set_frame_key(self, participant_identity: str, key: bytes, key_index: int) -> None:
        """Install one participant's media frame key in the child."""
        if participant_identity in self._roster:
            self._screen.current()  # Revoke a derived sender before forwarding a changed parent key.
        self._send(
            {"type": "SetFrameKey", "identity": participant_identity, "key": encode_key(key), "index": key_index},
        )

    def set_own_key_failure_handler(self, handler: Callable[[], None]) -> None:
        """Report the child's fatal key failure independent of the voice agent's options."""
        self._on_own_key_failure = handler

    async def start_agent(self, options: CallVoiceAgentOptions) -> None:
        """Resolve the instructions here, then start GPT-Live in the child."""
        if not isinstance(options, LiveVoiceAgentOptions):
            msg = "the call audio process only runs the live backend"
            raise TypeError(msg)
        self._options = options
        instructions = await options.get_instructions()
        await self._call(
            {
                "type": "StartAgent",
                "model": options.model,
                "api_key": options.api_key,
                "voice": options.voice,
                "speed": options.speed,
                "native_video": options.native_video,
                "instructions": instructions,
                "greeting_instructions": options.greeting_instructions,
            },
        )
        self._agent_started = True

    def set_speaking_rate(self, rate: float) -> None:
        """Forward a speaking-rate adjustment to the child's live bridge."""
        if self._close_task is None:
            self._send({"type": "SetSpeakingRate", "speed": rate})

    def begin_close(self) -> None:
        """Fence delegated work and signal Close before any teardown wait; keep reading final usage."""
        if self._close_task is not None:
            return
        self._close_task = asyncio.create_task(self._drain_close())
        self._cancel_responds()
        try:
            self.clear_screen()
        finally:
            if not self._gone.is_set():
                self._send({"type": "Close"})

    async def aclose(self) -> None:
        """Wait for the child's last events and close the responder once."""
        self.begin_close()
        assert self._close_task is not None
        await asyncio.shield(self._close_task)

    async def _drain_close(self) -> None:
        if not self._gone.is_set() and not await self._wait_any(self._closed, self._gone, limit_s=_CLOSED_TIMEOUT_S):
            logger.warning("call_audio_child_close_timed_out", timeout_s=_CLOSED_TIMEOUT_S)
            self._child.kill()
        try:
            await asyncio.wait_for(self._child.wait(), _EXIT_TIMEOUT_S)
        except TimeoutError:
            self._child.kill()
        with contextlib.suppress(TimeoutError):
            await asyncio.wait_for(self._channel, _EXIT_TIMEOUT_S)
        await asyncio.gather(*self._responds.values(), return_exceptions=True)
        await self._finish_usage_saves()
        if self._options is not None and self._options.close_responder is not None:
            await self._options.close_responder()

    async def _run_channel(self, main_socket: socket.socket) -> None:
        try:
            reader, writer = await asyncio.open_unix_connection(sock=main_socket)
            self._writer = writer
            for message in self._queued:
                writer.write(encode_frame(message))
            self._queued.clear()
            while (message := await read_frame(reader)) is not None:
                self._dispatch(message)
        except Exception:
            logger.warning("call_audio_channel_failed", exc_info=True)
        finally:
            if self._writer is not None:
                self._writer.close()
            self._child_gone()

    def _send(self, message: dict[str, Any]) -> None:
        if self._writer is None:
            self._queued.append(message)
        elif not self._writer.is_closing():
            self._writer.write(encode_frame(message))

    async def _call(self, message: dict[str, Any]) -> None:
        """Send one request and wait for the child's Ok or Error."""
        if self._gone.is_set():
            msg = "call audio process exited"
            raise RuntimeError(msg)
        request = self._next_request
        self._next_request += 1
        reply = asyncio.get_running_loop().create_future()
        self._replies[request] = reply
        self._send({**message, "id": request})
        try:
            await reply
        finally:
            self._replies.pop(request, None)

    def _dispatch(self, message: dict[str, Any]) -> None:
        kind = message["type"]
        if kind in {"Ok", "Error"}:
            reply = self._replies.get(message["id"])
            if reply is not None and not reply.done():
                if kind == "Ok":
                    reply.set_result(None)
                else:
                    reply.set_exception(RuntimeError(message["message"]))
        elif kind == "DesktopPacket":
            self._receive_desktop(message["binding"], message["packet"])
        elif kind == "RespondRequest":
            self._admit_respond(message)
        elif kind == "RespondCancel":
            if (respond := self._responds.get(message["req"])) is not None and not respond.cancelling():
                respond.cancel()
        elif kind == "Closed":
            self._closed.set()
        elif kind == "OwnKeyFailure":
            self._report_own_key_failure()
        else:
            self._dispatch_event(message)

    def _admit_respond(self, message: dict[str, Any]) -> None:
        has_screen_frame = "screen_frame" in message
        # Transfer ownership even on refusal: the reader can retain its last IPC message while idle.
        screen_frame = message.pop("screen_frame", None)
        if self._delegation_stopped():
            return
        request = message["req"]
        if has_screen_frame:
            self._screen_request = request
        self._responds[request] = asyncio.create_task(
            self._respond(request, message["prompt"], screen_frame, message.get("desktop")),
        )

    def _dispatch_event(self, message: dict[str, Any]) -> None:
        """Route child events, keeping speech text separate from screen admission metadata."""
        kind = message["type"]
        options = self._options
        if kind == "ScreenFrame":
            self._screen.sample(message["share_id"], message["capture_ts_ms"], generation=message.get("generation"))
        elif kind == "ScreenReady":
            self._screen.ready(message["share_id"], message["generation"])
        elif kind == "DiscardScreenFrame":
            if self._screen_request == message["req"]:
                self._screen_request = None
                self._screen.discard_turn()
        elif kind == "Terminated":
            self._report_termination(retryable=message["retryable"])
        elif options is None:
            return
        elif kind == "Turn" and options.on_conversation_turn is not None:
            options.on_conversation_turn(message["speaker"], message["text"], message["spoken_at"])
        elif kind == "SessionError" and options.on_session_error is not None:
            options.on_session_error(message["message"])
        elif kind == "Usage":
            usage = LiveVoiceUsage(
                provider_session_id=message["provider_session_id"],
                model=message["model"],
                created_at=message["created_at"],
                duration_seconds=message["duration_seconds"],
                finalized=message["finalized"],
            )
            self._usage_saves = asyncio.create_task(self._save_usage(usage, self._usage_saves))

    async def _respond(self, request: int, prompt: str, screen_frame: object, desktop: str | None) -> None:
        """Run one delegation in the main process and answer the child."""
        options = self._options
        # The child delegates only after StartAgent, which is sent after the options are set.
        assert options is not None
        action = native_control_action(prompt) if options.native_video else None
        desktop_turn.set(desktop if not options.native_video or action is not None else None)
        control_action = action if desktop is not None and self.current_desktop_turn() else None
        verified_caller_turn.set(options.native_video)
        try:
            # Both IPC messages can arrive in the same read before this task has even started.
            with self._screen.turn(
                screen_frame if request == self._screen_request else None,
                control_action=control_action,
            ) as admitted:
                del screen_frame
                allow_desktop = not options.native_video or (control_action is not None and admitted is not None)
                delegated_desktop.set(self.live_desktop if allow_desktop else None)
                if admitted is not None and options.on_screen_delegation is not None:
                    options.on_screen_delegation(admitted.device_id)
                response = await options.respond(prompt, options.on_tools_executed)
        except asyncio.CancelledError:
            return
        except Exception as error:
            # The child sees only the type; the main process logs where it failed, without the message.
            logger.warning(
                "call_audio_delegation_failed",
                error_type=type(error).__name__,
                traceback_frames=exception_frames(error),
            )
            if not self._delegation_stopped():
                self._send({"type": "RespondError", "req": request, "message": type(error).__name__})
        else:
            if not self._delegation_stopped():
                self._send(
                    {
                        "type": "RespondResult",
                        "req": request,
                        "text": response.text,
                        "tool_names": list(response.tool_names),
                        "turn_id": response.turn_id,
                    },
                )
        finally:
            self._responds.pop(request, None)

    async def _save_usage(self, usage: LiveVoiceUsage, previous: asyncio.Task[None] | None) -> None:
        """Store usage snapshots in order; remember each provider session's newest failed snapshot."""
        if previous is not None:
            await asyncio.gather(previous, return_exceptions=True)
        options = self._options
        if options is None or options.record_usage is None:
            return
        try:
            await options.record_usage(usage)
        except Exception:
            logger.warning("call_audio_usage_save_failed", exc_info=True)
            self._unsaved_usage[usage.provider_session_id] = usage
        else:
            self._unsaved_usage.pop(usage.provider_session_id, None)

    async def _finish_usage_saves(self) -> None:
        """Wait for pending usage saves, then retry each failed provider session's snapshot once."""
        if self._usage_saves is not None:
            await asyncio.gather(self._usage_saves, return_exceptions=True)
        unsaved, self._unsaved_usage = list(self._unsaved_usage.values()), {}
        options = self._options
        if options is None or options.record_usage is None:
            return
        for usage in unsaved:
            try:
                await options.record_usage(usage)
            except Exception:
                logger.warning("call_audio_usage_save_retry_failed", exc_info=True)

    def _child_gone(self) -> None:
        """Fail pending requests; an unexpected exit after start ends the call as retryable."""
        self._gone.set()
        self._cancel_responds()
        self.clear_screen()
        for reply in self._replies.values():
            if not reply.done():
                reply.set_exception(RuntimeError("call audio process exited"))
        if self._close_task is not None:
            return
        if self._agent_started:
            logger.warning("call_audio_child_exited_unexpectedly")
            self._report_termination(retryable=True)

    def _delegation_stopped(self) -> bool:
        return self._close_task is not None or self._termination_reported or self._gone.is_set()

    def _cancel_responds(self) -> None:
        """Cancel running delegations; one already cancelling keeps running its cleanup."""
        for respond in self._responds.values():
            if not respond.cancelling():
                respond.cancel()

    def _report_termination(self, *, retryable: bool) -> None:
        if self._termination_reported:
            return
        self._termination_reported = True
        self._cancel_responds()
        self.clear_screen()
        if self._options is not None and self._options.on_session_terminated is not None:
            self._options.on_session_terminated(retryable)

    def _report_own_key_failure(self) -> None:
        if self._close_task is None:
            # A fatal notification owns this exit; EOF and late Terminated events must not report it again.
            self._termination_reported = True
            self.begin_close()
            if self._on_own_key_failure is not None:
                self._on_own_key_failure()

    @staticmethod
    async def _wait_any(*events: asyncio.Event, limit_s: float) -> bool:
        """Return whether any event was set within ``limit_s`` seconds."""
        waiters = [asyncio.create_task(event.wait()) for event in events]
        try:
            done, _pending = await asyncio.wait(waiters, timeout=limit_s, return_when=asyncio.FIRST_COMPLETED)
        finally:
            for waiter in waiters:
                waiter.cancel()
        return bool(done)
