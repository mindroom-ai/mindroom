"""Stdlib-only Chrome Native Messaging stdio <-> local Unix domain socket shim."""

from __future__ import annotations

import json
import queue
import selectors
import socket
import sys
import threading
from contextlib import suppress
from typing import TYPE_CHECKING, BinaryIO

from mindroom.desktop.native_messaging_framing import (
    encode_chunked_frames,
    read_frame,
    resolve_browser_relay_socket_path,
    verify_peer_uid,
    write_frame,
)

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

_DEFAULT_RECONNECT_BACKOFF = (0.5, 1.0, 2.0, 5.0)
_SHIM_POLL_SECONDS = 0.1


def _require_verified_peer(sock: socket.socket) -> None:
    if not verify_peer_uid(sock):
        msg = "Refused browser relay socket owned by a different user."
        raise PermissionError(msg)


def _connect_verified_unix_socket(path: Path) -> socket.socket:
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        sock.settimeout(2.0)
        sock.connect(str(path))
        _require_verified_peer(sock)
        sock.settimeout(30.0)
        for option in (socket.SO_SNDBUF, socket.SO_RCVBUF):
            with suppress(OSError):
                sock.setsockopt(socket.SOL_SOCKET, option, 256 * 1024)
    except BaseException:
        sock.close()
        raise
    return sock


def _read_socket_frame_interruptible(sock: socket.socket, stop_event: threading.Event) -> bytes | None:
    if stop_event.is_set():
        return None
    with selectors.DefaultSelector() as selector:
        selector.register(sock, selectors.EVENT_READ)
        while not stop_event.is_set():
            # The writer shares this socket: idle polling must not shorten its send timeout.
            if selector.select(timeout=_SHIM_POLL_SECONDS):
                return read_frame(sock)
    return None


class _NativeMessagingShim:
    def __init__(
        self,
        socket_path: Path,
        *,
        stdin: BinaryIO,
        stdout: BinaryIO,
        delays: tuple[float, ...],
    ) -> None:
        self._socket_path = socket_path
        self._stdin = stdin
        self._stdout = stdout
        self._delays = delays
        self._stop_event = threading.Event()
        self._hub_connected = threading.Event()
        self._stdout_lock = threading.Lock()
        self._outbound: queue.Queue[bytes | None] = queue.Queue(maxsize=2048)

    def _emit_to_browser(self, payload: bytes) -> None:
        with self._stdout_lock:
            for chunk in encode_chunked_frames(payload):
                write_frame(self._stdout, chunk)

    def _emit_relay_status(self, *, connected: bool) -> None:
        if self._stop_event.is_set():
            return
        frame = json.dumps({"t": "relay_status", "connected": connected}, separators=(",", ":")).encode("utf-8")
        with suppress(OSError):
            self._emit_to_browser(frame)

    def _drain_outbound(self) -> None:
        while True:
            try:
                item = self._outbound.get_nowait()
            except queue.Empty:
                return
            if item is None:
                self._stop_event.set()
                with suppress(queue.Full):
                    self._outbound.put_nowait(None)
                return

    def _read_stdin_loop(self) -> None:
        try:
            while not self._stop_event.is_set():
                frame = read_frame(self._stdin)
                if frame is None:
                    break
                if self._maybe_reply_ping(frame):
                    continue
                while self._hub_connected.is_set() and not self._stop_event.is_set():
                    try:
                        self._outbound.put(frame, timeout=_SHIM_POLL_SECONDS)
                        break
                    except queue.Full:
                        continue
                else:
                    # Disconnected: do not let stale frames block reading the next ping.
                    with suppress(queue.Full):
                        self._outbound.put_nowait(frame)
        except (EOFError, OSError, ValueError):
            pass
        finally:
            self._stop_event.set()
            with suppress(queue.Full):
                self._outbound.put_nowait(None)

    def _maybe_reply_ping(self, frame: bytes) -> bool:
        try:
            parsed = json.loads(frame.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            return False
        if not isinstance(parsed, dict) or parsed.get("t") != "ping":
            return False
        pong = json.dumps({"t": "pong", "ts": parsed.get("ts")}, separators=(",", ":")).encode("utf-8")
        with suppress(OSError):
            self._emit_to_browser(pong)
        return True

    def _forward_to_hub(self, sock: socket.socket, disconnected: threading.Event) -> None:
        while not self._stop_event.is_set() and not disconnected.is_set():
            try:
                item = self._outbound.get(timeout=_SHIM_POLL_SECONDS)
            except queue.Empty:
                continue
            if item is None:
                break
            try:
                write_frame(sock, item)
            except OSError:
                disconnected.set()
                with suppress(OSError):
                    sock.shutdown(socket.SHUT_RDWR)  # Wake the reader on a write-side failure.
                break

    def _serve_connected_socket(self, sock: socket.socket) -> None:
        disconnected = threading.Event()
        writer = threading.Thread(
            target=self._forward_to_hub,
            args=(sock, disconnected),
            name="mindroom_nm_hub_writer",
            daemon=True,
        )
        writer.start()
        self._hub_connected.set()
        try:
            self._emit_relay_status(connected=True)
            while not self._stop_event.is_set() and not disconnected.is_set():
                frame = _read_socket_frame_interruptible(sock, self._stop_event)
                if frame is None:
                    break
                self._emit_to_browser(frame)
        except (EOFError, OSError, ValueError):
            pass
        finally:
            self._hub_connected.clear()
            disconnected.set()
            with suppress(OSError):
                sock.shutdown(socket.SHUT_RDWR)
            with suppress(OSError):
                sock.close()
            writer.join(timeout=1.0)
            self._drain_outbound()

    def run(self) -> int:
        stdin_thread = threading.Thread(target=self._read_stdin_loop, name="mindroom_nm_stdin", daemon=True)
        stdin_thread.start()
        attempt = 0
        connected_once = False
        reported_disconnected = False
        try:
            while not self._stop_event.is_set():
                try:
                    sock = _connect_verified_unix_socket(self._socket_path)
                except OSError:
                    if not reported_disconnected:
                        self._emit_relay_status(connected=False)
                        reported_disconnected = True
                    self._stop_event.wait(self._delays[min(attempt, len(self._delays) - 1)])
                    attempt += 1
                    continue
                if connected_once or reported_disconnected:
                    self._drain_outbound()
                connected_once = True
                attempt = 0
                reported_disconnected = False
                self._serve_connected_socket(sock)
                if not self._stop_event.is_set():
                    self._emit_relay_status(connected=False)
                    reported_disconnected = True
        finally:
            self._stop_event.set()
            stdin_thread.join(timeout=1.0)
        return 0


def run_native_messaging_shim(
    socket_path: Path | None = None,
    *,
    stdin: BinaryIO | None = None,
    stdout: BinaryIO | None = None,
    backoff_seconds: Sequence[float] = _DEFAULT_RECONNECT_BACKOFF,
) -> int:
    """Bridge Chrome Native Messaging stdio frames to the local MindRoom helper Unix socket."""
    shim = _NativeMessagingShim(
        resolve_browser_relay_socket_path() if socket_path is None else socket_path,
        stdin=sys.stdin.buffer if stdin is None else stdin,
        stdout=sys.stdout.buffer if stdout is None else stdout,
        delays=tuple(backoff_seconds) or _DEFAULT_RECONNECT_BACKOFF,
    )
    return shim.run()


__all__ = ["run_native_messaging_shim"]
