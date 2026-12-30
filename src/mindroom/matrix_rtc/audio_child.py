"""Child process that runs one GPT-Live call's media, away from the MindRoom event loop.

The main process (``audio_process.ProcessLiveVoiceBridge``) drives this
process over an inherited socket. Here ``LiveVoiceBridge`` owns the LiveKit
room, frame encryption, the agent session and GPT-Live, so
garbage collection, SQLite commits and other work on the main loop cannot
interrupt call audio. Bridge callbacks become messages back to the main
process; delegations are a request the main process answers.

Run as ``python -m mindroom.matrix_rtc.audio_child --fd N [--log-file PATH]``.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import contextlib
import ctypes
import gc
import signal
import socket
import sys
import time
from dataclasses import asdict
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any

from mindroom.failure_text import failure_text
from mindroom.logging_config import get_logger, setup_subprocess_logging
from mindroom.matrix_rtc.audio_protocol import (
    AudioProtocolError,
    decode_key,
    desktop_writable,
    encode_frame,
    read_frame,
)
from mindroom.matrix_rtc.focus import SfuGrant
from mindroom.matrix_rtc.live_relay import desktop_turn
from mindroom.matrix_rtc.live_voice_agent import LiveVoiceBridge
from mindroom.matrix_rtc.voice_agent import CallAgentResponse, LiveVoiceAgentOptions

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from mindroom.matrix_rtc.live_relay import LiveRelay
    from mindroom.matrix_rtc.voice_agent import LiveVoiceUsage

__all__ = []

logger = get_logger(__name__)

_PR_SET_PDEATHSIG = 1


def _live_bridge(local_identity: str, e2ee_enabled: bool) -> LiveVoiceBridge:
    return LiveVoiceBridge(local_identity=local_identity, e2ee_enabled=e2ee_enabled)


class _AudioChild:
    """Serve one call's bridge over a stream until the main process closes it or goes away."""

    def __init__(
        self,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
        *,
        bridge_factory: Callable[[str, bool], Any] = _live_bridge,
    ) -> None:
        self._reader = reader
        self._writer = writer
        self._bridge_factory = bridge_factory
        self._bridge: Any = None
        self._local_identity: str | None = None
        self._own_key_failed = False
        self._desktop: LiveRelay | None = None
        self._requests: set[asyncio.Task[None]] = set()
        self._responses: dict[int, asyncio.Future[CallAgentResponse]] = {}
        self._next_request = 0
        self._closed = False
        self._speech: tuple[str, float] | None = None
        self._screen_request: int | None = None

    async def serve(self) -> None:
        """Handle messages until ``Close`` or end of stream; always close the bridge."""
        try:
            while not self._own_key_failed and (message := await read_frame(self._reader)) is not None:
                if self._own_key_failed or await self._handle(message):
                    return
        finally:
            await self._close_bridge()

    async def _handle(self, message: dict[str, Any]) -> bool:  # noqa: C901 - exhaustive wire dispatch
        """Apply one message; return whether the child should stop serving."""
        kind = message["type"]
        if kind == "Start":
            self._local_identity = message["local_identity"]
            self._bridge = self._bridge_factory(self._local_identity, message["e2ee"])
            self._bridge.set_own_key_failure_handler(self._report_own_key_failure)
        elif kind == "SetRoster":
            self._bridge.set_participant_identities(frozenset(message["identities"]))
        elif kind == "VacateRoster":
            self._bridge.vacate_roster()
        elif kind in {"SetScreen", "AdmitScreen", "ClearScreen"}:
            self._handle_screen(message)
        elif kind == "SetFrameKey":
            self._install_frame_key(message["identity"], decode_key(message["key"]), message["index"])
        elif kind == "Connect":
            self._request(message["id"], self._bridge.connect(SfuGrant(url=message["url"], jwt=message["jwt"])))
        elif kind == "StartAgent":
            self._request(message["id"], self._bridge.start_agent(self._agent_options(message)))
        elif kind == "SetSpeakingRate":
            self._bridge.set_speaking_rate(message["speed"])
        elif kind in {"RespondResult", "RespondError"}:
            self._resolve_response(message)
        elif kind == "Close":
            await self._close_bridge()
            self._send({"type": "Closed"})
            await self._writer.drain()
            return True
        else:
            self._handle_desktop(message)
        return False

    def _install_frame_key(self, identity: str, key: bytes, index: int) -> None:
        try:
            self._bridge.set_frame_key(identity, key, index)
        except Exception:
            if identity != self._local_identity:
                raise
            logger.exception("call_own_key_install_failed", key_index=index)
            self._report_own_key_failure()

    def _report_own_key_failure(self) -> None:
        if not self._closed and not self._own_key_failed:
            self._own_key_failed = True
            self._send({"type": "OwnKeyFailure"})

    def _handle_screen(self, message: dict[str, Any]) -> None:
        kind = message["type"]
        if kind == "SetScreen":
            identity, share_id, sid = message["identity"], message["share_id"], message["track_sid"]
            if (generation := message.get("generation")) is None:
                self._bridge.set_screen(identity, share_id, sid, self._sample)
            else:
                key = message.get("sender_key")
                self._bridge.set_native_screen(
                    identity,
                    share_id,
                    sid,
                    generation,
                    lambda: self._send({"type": "ScreenReady", "share_id": share_id, "generation": generation}),
                    lambda share_id, captured: self._sample(share_id, captured, generation=generation),
                    source=message["source"],
                    sender_key=decode_key(key) if key is not None else None,
                )
        elif kind == "AdmitScreen":
            self._bridge.admit_native_screen(message["generation"])
        else:
            self._close_desktop()
            self._bridge.clear_screen()

    def _close_desktop(self) -> None:
        # Revoke immediately. The closed relay rejects ordinary traffic but must still
        # carry the parent's authenticated final packet back to this exact peer.
        if self._desktop is not None:
            self._desktop.close()

    def _handle_desktop(self, message: dict[str, Any]) -> None:
        if message["type"] == "DesktopPacket":
            relay = self._desktop
            if relay is not None and relay.binding == message["binding"]:
                if message["packet"] is None or message["final"]:
                    self._desktop = None
                if message["packet"] is None:
                    relay.close()
                else:
                    relay.send(message["packet"], final=message["final"])
            return
        if message["type"] != "DesktopBind":
            msg = f"unknown message type {message['type']!r}"
            raise AudioProtocolError(msg)
        self._close_desktop()
        binding = message["binding"]

        def receive(packet: str | None) -> None:
            if packet is not None and not desktop_writable(self._writer):
                if self._desktop is not None and self._desktop.binding == binding:
                    self._desktop.close()
                return
            self._send({"type": "DesktopPacket", "binding": binding, "packet": packet})

        self._desktop = self._bridge.bind_desktop(binding, message["identity"], message["share_id"], receive)
        if self._desktop is not None and not self._desktop.closed:
            receive(":bound")  # Local IPC only: the exact peer's data listener is now installed.

    def _request(self, request_id: int, operation: Awaitable[None]) -> None:
        """Run one request without blocking the reader, then reply Ok or Error."""

        async def run() -> None:
            try:
                await operation
            except Exception as error:
                self._send({"type": "Error", "id": request_id, "message": failure_text(error)})
            else:
                self._send({"type": "Ok", "id": request_id})

        task = asyncio.create_task(run())
        self._requests.add(task)
        task.add_done_callback(self._requests.discard)

    def _agent_options(self, message: dict[str, Any]) -> LiveVoiceAgentOptions:
        instructions = message["instructions"]

        async def get_instructions() -> str:
            return instructions

        return LiveVoiceAgentOptions(
            get_instructions=get_instructions,
            model=message["model"],
            api_key=message["api_key"],
            voice=message["voice"],
            speed=message.get("speed"),
            native_video=message.get("native_video", False),
            respond=self._respond,
            speech_responder=self._speech_responder,
            desktop_relay=lambda: self._desktop,
            record_usage=self._record_usage,
            greeting_instructions=message.get("greeting_instructions"),
            on_conversation_turn=lambda speaker, text, spoken_at: self._send(
                {"type": "Turn", "speaker": speaker, "text": text, "spoken_at": spoken_at},
            ),
            on_session_terminated=lambda retryable: self._send({"type": "Terminated", "retryable": retryable}),
            on_session_error=lambda error: self._send({"type": "SessionError", "message": error}),
        )

    def _sample(self, share_id: str, captured: int, *, generation: int | None = None) -> None:
        if not captured:
            self._close_desktop()
        # Never build up a queue of heartbeats if the main loop stalls. Loss is unconditional.
        if not captured or not self._writer.transport.get_write_buffer_size():
            self._send(
                {
                    "type": "ScreenFrame",
                    "share_id": share_id,
                    "capture_ts_ms": captured,
                    **({"generation": generation} if generation is not None else {}),
                },
            )

    def _speech_responder(self) -> Callable[[str, object], Awaitable[CallAgentResponse]] | None:
        # The previous utterance may already have crossed IPC and be waiting on the provider connection.
        if self._screen_request is not None:
            self._send({"type": "DiscardScreenFrame", "req": self._screen_request})
            self._screen_request = None
        # Snapshot only a generation and timestamp, never an image in a queued delegation.
        self._speech = None
        if (frame := self._bridge.speaking_screen()) is None:
            return None
        self._speech = frame.share_id, time.monotonic()
        return partial(self._respond, speech=self._speech)

    def _send_request(self, message: dict[str, Any], speech: tuple[str, float] | None) -> None:
        if (
            speech is not None
            and speech is self._speech
            and 0 <= time.monotonic() - speech[1] <= 5
            and not self._writer.transport.get_write_buffer_size()
            and (frame := self._bridge.speaking_screen()) is not None
            and frame.share_id == speech[0]
        ):
            self._speech = None
            message["screen_frame"] = {
                "share_id": frame.share_id,
                "track_sid": frame.track_sid,
                "capture_ts_ms": frame.capture_ts_ms,
                "mime_type": "image/jpeg",
                "width": frame.width,
                "height": frame.height,
                "data_base64": base64.b64encode(frame.jpeg_bytes).decode(),
            }
            try:
                self._send(message)
            except AudioProtocolError:
                # A large transcript can leave too little room for the optional frame.
                del message["screen_frame"]
            else:
                self._screen_request = message["req"]
                return
        self._send(message)

    async def _respond(
        self,
        prompt: str,
        _on_tools_executed: object,
        *,
        speech: tuple[str, float] | None = None,
    ) -> CallAgentResponse:
        """Ask the main process to run one agent turn; cancelling asks it to cancel that turn."""
        if self._closed:
            raise asyncio.CancelledError
        request = self._next_request
        self._next_request += 1
        response = asyncio.get_running_loop().create_future()
        self._responses[request] = response
        message: dict[str, Any] = {"type": "RespondRequest", "req": request, "prompt": prompt}
        if (binding := desktop_turn.get()) is not None:
            message["desktop"] = binding
        try:
            self._send_request(message, speech)
            return await response
        except asyncio.CancelledError:
            # Cancelling this task also cancels the future it awaits; only an arrived answer needs no cancel.
            if response.cancelled() or not response.done():
                self._send({"type": "RespondCancel", "req": request})
            raise
        finally:
            self._responses.pop(request, None)
            if self._screen_request == request:
                self._screen_request = None

    def _resolve_response(self, message: dict[str, Any]) -> None:
        response = self._responses.get(message["req"])
        if response is None or response.done():
            return
        if message["type"] == "RespondResult":
            response.set_result(
                CallAgentResponse(
                    text=message["text"],
                    tool_names=tuple(message["tool_names"]),
                    turn_id=message["turn_id"],
                ),
            )
        else:
            response.set_exception(RuntimeError(message["message"]))

    async def _record_usage(self, usage: LiveVoiceUsage) -> None:
        """Hand the cumulative usage to the main process, which stores it."""
        self._send({"type": "Usage", **asdict(usage)})

    def _send(self, message: dict[str, Any]) -> None:
        """Queue one frame without waiting, so a stalled main process never blocks call audio."""
        if not self._writer.is_closing():
            self._writer.write(encode_frame(message))

    async def _close_bridge(self) -> None:
        if self._closed:
            return
        self._closed = True
        # Fence native media and any runner with an already resolved result before startup cleanup can wait.
        if self._bridge is not None:
            self._bridge.fence_shutdown()
        for response in self._responses.values():
            response.cancel()
        self._close_desktop()
        self._desktop = None
        # An agent start still running holds the session lock that closing the bridge needs.
        for request in list(self._requests):
            request.cancel()
        await asyncio.gather(*self._requests, return_exceptions=True)
        if self._bridge is not None:
            await self._bridge.aclose()


def _die_with_parent() -> None:
    """Ask Linux to kill this process when the MindRoom process that started it exits.

    Linux sends the signal when the spawning thread exits, so MindRoom spawns
    this process from its event loop thread, never from a worker thread.
    """
    if sys.platform != "linux":
        return
    with contextlib.suppress(OSError, AttributeError):
        ctypes.CDLL(None, use_errno=True).prctl(_PR_SET_PDEATHSIG, signal.SIGKILL)


async def _serve_socket(fd: int) -> int:
    sock = socket.socket(fileno=fd)
    reader, writer = await asyncio.open_unix_connection(sock=sock)
    try:
        await _AudioChild(reader, writer).serve()
    except AudioProtocolError:
        logger.exception("call_audio_child_protocol_error")
        return 1
    finally:
        writer.close()
        # Flush any final events, including a fatal key notice, before the process exits.
        with contextlib.suppress(OSError):
            await writer.wait_closed()
    return 0


def _main(argv: list[str] | None = None) -> int:
    """Run one call's media until the main process closes it."""
    parser = argparse.ArgumentParser(prog="mindroom.matrix_rtc.audio_child")
    parser.add_argument("--fd", type=int, required=True)
    parser.add_argument("--log-file")
    args = parser.parse_args(argv)
    _die_with_parent()
    setup_subprocess_logging(log_file=Path(args.log_file) if args.log_file else None)
    # Importing the LiveKit Agents SDK takes about 1.5 s; MindRoom starts this process before a call needs it.
    # LiveKit registers its plugins only on the main thread.
    from livekit.plugins import openai  # noqa: F401, PLC0415

    # The child's import-time heap never needs collecting again.
    gc.collect()
    gc.freeze()
    return asyncio.run(_serve_socket(args.fd))


if __name__ == "__main__":
    raise SystemExit(_main())
