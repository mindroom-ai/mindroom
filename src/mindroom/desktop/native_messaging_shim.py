"""Stdlib-only Chrome Native Messaging host shim and framing utilities."""

from __future__ import annotations

import base64
import ctypes
import hashlib
import json
import os
import queue
import socket
import stat
import struct
import sys
import threading
import time
from contextlib import suppress
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, BinaryIO, Protocol
from uuid import uuid4

if TYPE_CHECKING:
    from collections.abc import Sequence

MINDROOM_BROWSER_EXTENSION_ID = "jihdpbhkelcipolllkdcioljjlipmjfo"
NATIVE_MESSAGING_HOST_NAME = "chat.mindroom.browser"
MAX_FRAME_BYTES = 64 * 1024 * 1024
CHUNK_THRESHOLD_BYTES = 512 * 1024
RAW_CHUNK_BYTES = 360 * 1024
MAX_CONCURRENT_CHUNK_STREAMS = 16
CHUNK_STALE_SECONDS = 30.0
_MAX_UNIX_SOCKET_PATH_BYTES = 100
_MAX_CHUNK_COUNT = 256
_DEFAULT_RECONNECT_BACKOFF = (0.5, 1.0, 2.0, 5.0)
_SHIM_POLL_SECONDS = 0.1


def compute_extension_id(public_key_b64: str) -> str:
    """Derive a Chromium 32-character ``[a-p]`` extension ID from a Base64 DER SPKI public key."""
    try:
        spki_der = base64.b64decode(public_key_b64.strip(), validate=True)
    except ValueError as exc:
        msg = "Extension public key must be valid Base64 DER SPKI bytes."
        raise ValueError(msg) from exc
    if not spki_der:
        msg = "Extension public key must not be empty."
        raise ValueError(msg)
    digest = hashlib.sha256(spki_der).digest()[:16]
    return "".join(chr(ord("a") + (byte >> 4)) + chr(ord("a") + (byte & 0x0F)) for byte in digest)


def _is_owned_private_dir(path: Path) -> bool:
    try:
        st = os.lstat(path)
    except OSError:
        return False
    if not stat.S_ISDIR(st.st_mode):
        return False
    if hasattr(os, "getuid") and st.st_uid != os.getuid():
        return False
    return stat.S_IMODE(st.st_mode) == 0o700


def ensure_secure_socket_dir(directory: Path) -> None:
    """Create or verify a non-symlink ``0o700`` directory owned by the current user."""
    if not directory.exists():
        directory.mkdir(parents=True, mode=0o700, exist_ok=True)
    st = os.lstat(directory)
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode):
        msg = f"Browser relay socket directory must be a real directory, not a symlink: {directory}"
        raise PermissionError(msg)
    if hasattr(os, "getuid") and st.st_uid != os.getuid():
        msg = f"Browser relay socket directory is not owned by the current user: {directory}"
        raise PermissionError(msg)
    if os.name != "nt" and stat.S_IMODE(st.st_mode) != 0o700:
        directory.chmod(0o700)
        st = os.lstat(directory)
        if stat.S_IMODE(st.st_mode) != 0o700:
            msg = f"Browser relay socket directory must have mode 0o700: {directory}"
            raise PermissionError(msg)


def resolve_browser_relay_socket_path() -> Path:
    """Resolve the per-user Unix domain socket path for the browser extension relay."""
    if override := os.environ.get("MINDROOM_BROWSER_RELAY_SOCKET", "").strip():
        return Path(override).expanduser()

    candidate: Path | None = None
    if sys.platform.startswith("linux"):
        xdg_runtime = os.environ.get("XDG_RUNTIME_DIR", "").strip()
        if xdg_runtime and _is_owned_private_dir(Path(xdg_runtime)):
            candidate = Path(xdg_runtime) / "mindroom" / "browser-relay.sock"

    if candidate is None:
        candidate = Path.home() / ".mindroom" / "run" / "browser-relay.sock"

    if len(os.fsencode(candidate)) > _MAX_UNIX_SOCKET_PATH_BYTES:
        uid = os.getuid() if hasattr(os, "getuid") else 0
        fallback_dir = Path("/tmp") / f"mindroom-{uid}"  # noqa: S108 - verified non-symlink 0o700 owned dir
        ensure_secure_socket_dir(fallback_dir)
        return fallback_dir / "browser-relay.sock"
    return candidate


class _PeerCredSocket(Protocol):
    def fileno(self) -> int: ...
    def getsockopt(self, level: int, optname: int, buflen: int, /) -> bytes: ...


def verify_peer_uid(sock: _PeerCredSocket) -> bool:
    """Verify the Unix-socket peer belongs to the current user via OS kernel credentials."""
    if not hasattr(os, "getuid"):
        return False
    expected_uid = os.getuid()
    try:
        if sys.platform == "darwin":
            libc = ctypes.CDLL(None)
            euid = ctypes.c_uint32()
            egid = ctypes.c_uint32()
            rc = libc.getpeereid(sock.fileno(), ctypes.byref(euid), ctypes.byref(egid))
            return rc == 0 and int(euid.value) == expected_uid
        if sys.platform.startswith("linux"):
            so_peercred = getattr(socket, "SO_PEERCRED", 17)
            cred = sock.getsockopt(socket.SOL_SOCKET, so_peercred, struct.calcsize("3i"))
            _pid, uid, _gid = struct.unpack("3i", cred)
            return int(uid) == expected_uid
    except OSError:
        return False
    return False


def _read_exact(source: BinaryIO | socket.socket, size: int, *, allow_eof_at_start: bool) -> bytes | None:
    chunks: list[bytes] = []
    remaining = size
    is_sock = isinstance(source, socket.socket)
    while remaining > 0:
        chunk = source.recv(remaining) if is_sock else source.read(remaining)
        if not chunk:
            if allow_eof_at_start and not chunks:
                return None
            msg = "Unexpected EOF while reading framed message."
            raise EOFError(msg)
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def read_frame(source: BinaryIO | socket.socket, *, max_bytes: int = MAX_FRAME_BYTES) -> bytes | None:
    """Read one 4-byte little-endian length-prefixed frame, or return None on clean EOF."""
    header = _read_exact(source, 4, allow_eof_at_start=True)
    if header is None:
        return None
    (length,) = struct.unpack("<I", header)
    if length == 0 or length > max_bytes:
        msg = f"Native Messaging frame length {length} exceeds allowed bounds (1..{max_bytes})."
        raise ValueError(msg)
    payload = _read_exact(source, length, allow_eof_at_start=False)
    assert payload is not None
    return payload


def write_frame(dest: BinaryIO | socket.socket, payload: bytes, *, max_bytes: int = MAX_FRAME_BYTES) -> None:
    """Write one 4-byte little-endian length-prefixed frame."""
    if not payload or len(payload) > max_bytes:
        msg = f"Native Messaging frame length {len(payload)} exceeds allowed bounds (1..{max_bytes})."
        raise ValueError(msg)
    framed = struct.pack("<I", len(payload)) + payload
    if isinstance(dest, socket.socket):
        dest.sendall(framed)
    else:
        dest.write(framed)
        dest.flush()


def encode_chunked_frames(
    payload: bytes,
    *,
    chunk_threshold: int = CHUNK_THRESHOLD_BYTES,
    raw_chunk_size: int = RAW_CHUNK_BYTES,
) -> list[bytes]:
    """Split a JSON payload exceeding ``chunk_threshold`` into base64-encoded chunk envelopes."""
    if len(payload) <= chunk_threshold:
        return [payload]
    total = (len(payload) + raw_chunk_size - 1) // raw_chunk_size
    if total > _MAX_CHUNK_COUNT:
        msg = f"Chunked payload requires {total} chunks, exceeding maximum {_MAX_CHUNK_COUNT}."
        raise ValueError(msg)
    chunk_id = uuid4().hex
    return [
        json.dumps(
            {
                "t": "chunk",
                "id": chunk_id,
                "i": index,
                "n": total,
                "d": base64.b64encode(payload[index * raw_chunk_size : (index + 1) * raw_chunk_size]).decode("ascii"),
            },
            separators=(",", ":"),
        ).encode("utf-8")
        for index in range(total)
    ]


@dataclass
class _ChunkStream:
    total: int
    parts: dict[int, bytes] = field(default_factory=dict)
    total_bytes: int = 0
    updated_at: float = field(default_factory=time.monotonic)


class ChunkReassembler:
    """Bounded reassembler for chunked ``{t: 'chunk', id, i, n, d}`` JSON messages."""

    def __init__(
        self,
        *,
        max_bytes: int = MAX_FRAME_BYTES,
        max_streams: int = MAX_CONCURRENT_CHUNK_STREAMS,
        stale_seconds: float = CHUNK_STALE_SECONDS,
    ) -> None:
        self._max_bytes = max_bytes
        self._max_streams = max_streams
        self._stale_seconds = stale_seconds
        self._streams: dict[str, _ChunkStream] = {}
        self._buffered_bytes = 0

    def clear(self) -> None:
        """Drop all incomplete chunk streams."""
        self._streams.clear()
        self._buffered_bytes = 0

    def evict_stale(self, *, now: float | None = None) -> int:
        """Evict incomplete chunk streams older than ``stale_seconds`` and return evicted count."""
        current = time.monotonic() if now is None else now
        stale_ids = [
            stream_id
            for stream_id, stream in self._streams.items()
            if current - stream.updated_at > self._stale_seconds
        ]
        for stream_id in stale_ids:
            removed = self._streams.pop(stream_id)
            self._buffered_bytes = max(0, self._buffered_bytes - removed.total_bytes)
        return len(stale_ids)

    def feed(self, message: dict[str, Any], *, now: float | None = None) -> dict[str, Any] | None:
        """Pass through normal messages or reassemble chunk frames into one complete JSON object."""
        current = time.monotonic() if now is None else now
        self.evict_stale(now=current)
        if message.get("t") != "chunk":
            return message

        chunk_id, index, total, chunk_bytes = _parse_chunk_envelope(message)
        stream = self._streams.get(chunk_id)
        if stream is None:
            if len(self._streams) >= self._max_streams:
                msg = f"Too many concurrent chunk streams (max {self._max_streams})."
                raise ValueError(msg)
            stream = _ChunkStream(total=total, updated_at=current)
            self._streams[chunk_id] = stream
        if stream.total != total or index in stream.parts:
            msg = "Inconsistent or duplicate chunk index."
            raise ValueError(msg)
        if (
            stream.total_bytes + len(chunk_bytes) > self._max_bytes
            or self._buffered_bytes + len(chunk_bytes) > self._max_bytes
        ):
            self._streams.pop(chunk_id, None)
            self._buffered_bytes = max(0, self._buffered_bytes - stream.total_bytes)
            msg = f"Reassembled chunk payload exceeds {self._max_bytes} bytes."
            raise ValueError(msg)

        stream.parts[index] = chunk_bytes
        stream.total_bytes += len(chunk_bytes)
        stream.updated_at = current
        self._buffered_bytes += len(chunk_bytes)
        if len(stream.parts) < stream.total:
            return None

        self._streams.pop(chunk_id)
        self._buffered_bytes = max(0, self._buffered_bytes - stream.total_bytes)
        merged = b"".join(stream.parts[idx] for idx in range(stream.total))
        parsed = json.loads(merged.decode("utf-8"))
        if not isinstance(parsed, dict):
            msg = "Reassembled Native Messaging payload must be a JSON object."
            raise TypeError(msg)
        return parsed


def _parse_chunk_envelope(message: dict[str, Any]) -> tuple[str, int, int, bytes]:
    chunk_id = message.get("id")
    index = message.get("i")
    total = message.get("n")
    encoded = message.get("d")
    if (
        not isinstance(chunk_id, str)
        or not chunk_id
        or isinstance(total, bool)
        or not isinstance(total, int)
        or not 1 <= total <= _MAX_CHUNK_COUNT
        or isinstance(index, bool)
        or not isinstance(index, int)
        or not 0 <= index < total
        or not isinstance(encoded, str)
    ):
        msg = "Malformed chunk envelope."
        raise ValueError(msg)
    try:
        chunk_bytes = base64.b64decode(encoded, validate=True)
    except ValueError as exc:
        msg = "Chunk data must be valid Base64."
        raise ValueError(msg) from exc
    return chunk_id, index, total, chunk_bytes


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
        sock.settimeout(_SHIM_POLL_SECONDS)
    except BaseException:
        sock.close()
        raise
    return sock


def _read_socket_frame_interruptible(sock: socket.socket, stop_event: threading.Event) -> bytes | None:
    while not stop_event.is_set():
        try:
            first = sock.recv(1)
        except TimeoutError:
            continue
        if not first:
            return None
        sock.settimeout(10.0)
        try:
            rest_header = _read_exact(sock, 3, allow_eof_at_start=False)
            assert rest_header is not None
            (length,) = struct.unpack("<I", first + rest_header)
            if length == 0 or length > MAX_FRAME_BYTES:
                msg = f"Unix socket frame length {length} exceeds allowed bounds."
                raise ValueError(msg)
            return _read_exact(sock, length, allow_eof_at_start=False)
        finally:
            sock.settimeout(_SHIM_POLL_SECONDS)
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
        self._stdout_lock = threading.Lock()
        self._outbound: queue.Queue[bytes | None] = queue.Queue(maxsize=256)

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

    def _read_stdin_loop(self) -> None:
        try:
            while not self._stop_event.is_set():
                frame = read_frame(self._stdin)
                if frame is None:
                    break
                if self._maybe_reply_ping(frame):
                    continue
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
        try:
            while not self._stop_event.is_set() and not disconnected.is_set():
                frame = _read_socket_frame_interruptible(sock, self._stop_event)
                if frame is None:
                    break
                self._emit_to_browser(frame)
        except (EOFError, OSError, ValueError):
            pass
        finally:
            disconnected.set()
            with suppress(OSError):
                sock.close()
            writer.join(timeout=1.0)

    def run(self) -> int:
        stdin_thread = threading.Thread(target=self._read_stdin_loop, name="mindroom_nm_stdin", daemon=True)
        stdin_thread.start()
        attempt = 0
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
                attempt = 0
                reported_disconnected = False
                self._emit_relay_status(connected=True)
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


__all__ = [
    "CHUNK_STALE_SECONDS",
    "CHUNK_THRESHOLD_BYTES",
    "MAX_CONCURRENT_CHUNK_STREAMS",
    "MAX_FRAME_BYTES",
    "MINDROOM_BROWSER_EXTENSION_ID",
    "NATIVE_MESSAGING_HOST_NAME",
    "RAW_CHUNK_BYTES",
    "ChunkReassembler",
    "compute_extension_id",
    "encode_chunked_frames",
    "ensure_secure_socket_dir",
    "read_frame",
    "resolve_browser_relay_socket_path",
    "run_native_messaging_shim",
    "verify_peer_uid",
    "write_frame",
]
