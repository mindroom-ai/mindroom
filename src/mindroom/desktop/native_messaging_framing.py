"""Stdlib-only Chrome Native Messaging framing, chunking, and Unix socket security helpers."""

from __future__ import annotations

import base64
import ctypes
import hashlib
import json
import os
import socket
import stat
import struct
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, BinaryIO, Protocol
from uuid import uuid4

if TYPE_CHECKING:
    from collections.abc import Sequence

MINDROOM_BROWSER_EXTENSION_ID = "jihdpbhkelcipolllkdcioljjlipmjfo"
MINDROOM_CHROME_WEB_STORE_EXTENSION_ID: str | None = None
NATIVE_MESSAGING_HOST_NAME = "chat.mindroom.browser"
MAX_FRAME_BYTES = 64 * 1024 * 1024
CHUNK_THRESHOLD_BYTES = 512 * 1024
RAW_CHUNK_BYTES = 360 * 1024
MAX_CONCURRENT_CHUNK_STREAMS = 16
CHUNK_STALE_SECONDS = 30.0
_MAX_UNIX_SOCKET_PATH_BYTES = 100
_MAX_CHUNK_COUNT = 256


def is_valid_extension_id(value: str) -> bool:
    """Check the exact Chromium extension ID format."""
    return isinstance(value, str) and len(value) == 32 and all("a" <= char <= "p" for char in value)


def allowed_browser_extension_ids(*, extra_ids: Sequence[str] = ()) -> tuple[str, ...]:
    """Return trusted extension IDs, with the store ID first once published."""
    store_id = MINDROOM_CHROME_WEB_STORE_EXTENSION_ID
    ids = (() if store_id is None else (store_id,)) + (MINDROOM_BROWSER_EXTENSION_ID, *extra_ids)
    for ext_id in ids:
        if not is_valid_extension_id(ext_id):
            msg = f"Invalid Chromium extension ID: {ext_id!r}"
            raise ValueError(msg)
    return tuple(dict.fromkeys(ids))


def allowed_browser_extension_origins(*, extra_ids: Sequence[str] = ()) -> tuple[str, ...]:
    """Return exact Native Messaging origins for the trusted IDs."""
    return tuple(f"chrome-extension://{ext_id}/" for ext_id in allowed_browser_extension_ids(extra_ids=extra_ids))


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


def _is_forbidden_socket_dir(directory: Path) -> bool:
    resolved = directory.resolve(strict=False)
    forbidden = {Path.home().resolve(strict=False), Path("/").resolve(strict=False)}
    if os.name != "nt":
        forbidden.add(Path("/tmp").resolve(strict=False))  # noqa: S108 - refuse shared /tmp as direct parent
    return resolved in forbidden


def ensure_secure_socket_dir(directory: Path) -> None:
    """Create or verify a non-symlink ``0o700`` private subdirectory owned by the current user."""
    try:
        st = os.lstat(directory)
    except FileNotFoundError:
        if _is_forbidden_socket_dir(directory):
            msg = f"Browser relay socket must live in a dedicated private subdirectory, not {directory}."
            raise PermissionError(msg) from None
        directory.mkdir(parents=True, mode=0o700, exist_ok=True)
        st = os.lstat(directory)
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode):
        msg = f"Browser relay socket directory must be a real directory, not a symlink: {directory}"
        raise PermissionError(msg)
    if _is_forbidden_socket_dir(directory):
        msg = f"Browser relay socket must live in a dedicated private subdirectory, not {directory}."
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
    def getsockopt(self, _level: int, _optname: int, _buflen: int, /) -> bytes: ...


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


def read_exact(source: BinaryIO | socket.socket, size: int, *, allow_eof_at_start: bool) -> bytes | None:
    """Read exactly ``size`` bytes from a stream or socket, optionally returning None on clean start EOF."""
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
    header = read_exact(source, 4, allow_eof_at_start=True)
    if header is None:
        return None
    (length,) = struct.unpack("<I", header)
    if length == 0 or length > max_bytes:
        msg = f"Native Messaging frame length {length} exceeds allowed bounds (1..{max_bytes})."
        raise ValueError(msg)
    payload = read_exact(source, length, allow_eof_at_start=False)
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


__all__ = [
    "CHUNK_STALE_SECONDS",
    "CHUNK_THRESHOLD_BYTES",
    "MAX_CONCURRENT_CHUNK_STREAMS",
    "MAX_FRAME_BYTES",
    "MINDROOM_BROWSER_EXTENSION_ID",
    "MINDROOM_CHROME_WEB_STORE_EXTENSION_ID",
    "NATIVE_MESSAGING_HOST_NAME",
    "RAW_CHUNK_BYTES",
    "ChunkReassembler",
    "allowed_browser_extension_ids",
    "allowed_browser_extension_origins",
    "compute_extension_id",
    "encode_chunked_frames",
    "ensure_secure_socket_dir",
    "is_valid_extension_id",
    "read_exact",
    "read_frame",
    "resolve_browser_relay_socket_path",
    "verify_peer_uid",
    "write_frame",
]
