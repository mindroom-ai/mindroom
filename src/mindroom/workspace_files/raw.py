"""Signed workspace download tickets, single ranges and safe raw file response metadata."""

from __future__ import annotations

import base64
import hmac
import json
import re
import unicodedata
from dataclasses import asdict, dataclass
from pathlib import PurePosixPath
from time import time
from typing import Literal
from urllib.parse import quote

__all__ = [
    "DEFAULT_TICKET_TTL_SECONDS",
    "ByteRange",
    "InvalidRawTicketError",
    "RawTicketClaims",
    "UnsatisfiableRangeError",
    "content_disposition",
    "parse_byte_range",
    "sign_raw_ticket",
    "sniff_safe_media",
    "verify_raw_ticket",
]

DEFAULT_TICKET_TTL_SECONDS = 60
_SNIFF_BYTES = 4096


@dataclass(frozen=True)
class RawTicketClaims:
    """The identity, file and deadline a raw download ticket authorizes."""

    user_id: str
    room_id: str
    agent_user_id: str
    path: str
    expires_at: int


class InvalidRawTicketError(ValueError):
    """A raw download ticket is malformed, not authentic, or expired."""


def _b64url(data: bytes) -> bytes:
    return base64.urlsafe_b64encode(data).rstrip(b"=")


def sign_raw_ticket(
    key: bytes,
    *,
    user_id: str,
    room_id: str,
    agent_user_id: str,
    path: str,
    now: float | None = None,
    ttl_seconds: int = DEFAULT_TICKET_TTL_SECONDS,
) -> tuple[str, int]:
    """Issue a reusable HMAC-SHA256 ticket and return it with its expiration timestamp."""
    expires_at = int(time() if now is None else now) + ttl_seconds
    claims = RawTicketClaims(user_id, room_id, agent_user_id, path, expires_at)
    payload = json.dumps(asdict(claims), separators=(",", ":"), ensure_ascii=False).encode()
    message = b"v1." + _b64url(payload)
    signature = _b64url(hmac.digest(key, message, "sha256"))
    return (message + b"." + signature).decode("ascii"), expires_at


def verify_raw_ticket(key: bytes, ticket: str, *, now: float | None = None) -> RawTicketClaims:
    """Authenticate a v1 ticket and reject malformed claims or a deadline that has passed."""
    version, _, encoded = ticket.partition(".")
    payload, _, signature = encoded.partition(".")
    message = f"v1.{payload}"
    if version != "v1" or re.fullmatch(r"[A-Za-z0-9_-]+", payload) is None or not signature.isascii():
        raise InvalidRawTicketError
    if not hmac.compare_digest(signature.encode("ascii"), _b64url(hmac.digest(key, message.encode("ascii"), "sha256"))):
        raise InvalidRawTicketError
    try:
        decoded = base64.urlsafe_b64decode(payload + "=" * (-len(payload) % 4))
        claims = RawTicketClaims(**json.loads(decoded.decode("utf-8")))
    except (ValueError, TypeError, RecursionError):
        raise InvalidRawTicketError from None
    fields = (claims.user_id, claims.room_id, claims.agent_user_id, claims.path)
    if (
        _b64url(decoded) != payload.encode("ascii")
        or any(not isinstance(field, str) or not field or "\0" in field for field in fields)
        or type(claims.expires_at) is not int
        or (time() if now is None else now) > claims.expires_at
    ):
        raise InvalidRawTicketError
    return claims


@dataclass(frozen=True)
class ByteRange:
    """Inclusive byte offsets of a satisfiable range."""

    start: int
    end: int


class UnsatisfiableRangeError(ValueError):
    """A single byte range cannot be served for a file of this size."""

    def __init__(self, size: int) -> None:
        super().__init__(f"Unsatisfiable byte range for {size} bytes.")
        self.size = size


def _bounded_decimal(digits: str, size: int) -> int:
    # Byte offsets need only distinguish values up to size, even for thousands of digits.
    significant = digits.lstrip("0")
    return size if len(significant) > len(str(size)) else min(int(significant or "0"), size)


def parse_byte_range(header: str | None, size: int) -> ByteRange | None:
    """Parse one byte range; ignore other units and multiple ranges instead of serving multipart responses."""
    value = (header or "").strip()
    if value[:6].lower() != "bytes=" or "," in value:
        return None
    match = re.fullmatch(r"([0-9]*)-([0-9]*)", value[6:])
    if match is None or size == 0:
        raise UnsatisfiableRangeError(size)
    first, last = match.groups()
    start = _bounded_decimal(first, size) if first else size - _bounded_decimal(last, size)
    end = min(size - 1, _bounded_decimal(last, size)) if first and last else size - 1
    if start > end:
        raise UnsatisfiableRangeError(size)
    return ByteRange(start, end)


_PREFIX_TYPES = (
    (b"\x89PNG\r\n\x1a\n", "image/png"),
    (b"\xff\xd8\xff", "image/jpeg"),
    (b"GIF87a", "image/gif"),
    (b"GIF89a", "image/gif"),
    (b"%PDF-", "application/pdf"),
    (b"fLaC", "audio/flac"),
    (b"ID3", "audio/mpeg"),
)


def _mp4_type(head: bytes, suffix: str) -> str | None:
    box_size = int.from_bytes(head[:4], "big")
    # Check the box shape, not just the word 'ftyp' in arbitrary text at offset four.
    if box_size and (not 16 <= box_size <= _SNIFF_BYTES or box_size % 4):
        return None
    end = min(box_size or len(head), len(head))
    brands = {head[8:12], *(head[i : i + 4] for i in range(16, end - 3, 4))}
    if brands & {b"avif", b"avis"}:
        return "image/avif"
    if b"qt  " in brands:
        return "video/quicktime"
    if brands & {b"M4A ", b"M4B ", b"M4P ", b"F4A ", b"F4B "}:
        return "audio/mp4"
    if brands & {b"isom", b"iso2", b"iso4", b"iso5", b"iso6", b"mp41", b"mp42", b"avc1", b"dash", b"M4V "}:
        return "audio/mp4" if suffix == ".m4a" else "video/mp4"
    return None


def _mpeg_frame(head: bytes) -> bool:
    return (
        len(head) >= 4
        and head[0] == 0xFF
        and head[1] & 0xE0 == 0xE0
        and head[1] & 0x18 != 0x08  # version is not reserved
        and head[1] & 0x06 != 0  # layer is not reserved
        and 0 < head[2] & 0xF0 < 0xF0  # bitrate index
        and head[2] & 0x0C != 0x0C  # sample rate is not reserved
    )


def _container_type(head: bytes, suffix: str) -> str | None:
    if len(head) >= 12 and head[4:8] == b"ftyp":
        return _mp4_type(head, suffix)
    if head.startswith(b"\x1a\x45\xdf\xa3"):
        if b"\x42\x82\x84webm" in head:  # DocType element, four-byte value
            return "audio/webm" if suffix == ".weba" else "video/webm"
        if suffix == ".webm" and re.search(rb"<\s*[a-z!?/]", head, re.IGNORECASE) is None:
            return "video/webm"
    if head.startswith(b"OggS"):
        return "video/ogg" if suffix == ".ogv" or b"\x80theora" in head else "audio/ogg"
    if head.startswith(b"RIFF"):
        return {b"WEBP": "image/webp", b"WAVE": "audio/wav"}.get(head[8:12])
    return None


def sniff_safe_media(filename: str, head: bytes) -> tuple[str, Literal["inline", "attachment"]]:
    """Allow inline delivery only for recognized media signatures, never on an extension alone."""
    head = head[:_SNIFF_BYTES]
    suffix = PurePosixPath(filename).suffix.lower()
    for signature, prefix_type in _PREFIX_TYPES:
        if head.startswith(signature):
            return prefix_type, "inline"
    if media_type := _container_type(head, suffix):
        return media_type, "inline"
    if _mpeg_frame(head):
        return "audio/mpeg", "inline"
    if suffix == ".aac" and len(head) >= 7 and head[0] == 0xFF and head[1] & 0xF6 == 0xF0 and head[2] & 0x3C < 0x34:
        return "audio/aac", "inline"
    return "application/octet-stream", "attachment"


def content_disposition(disposition: Literal["inline", "attachment"], filename: str) -> str:
    """Quote a safe ASCII fallback and include a UTF-8 filename when needed."""
    clean = "".join(char for char in filename if unicodedata.category(char) not in {"Cc", "Cf", "Cs"}) or "file"
    fallback = clean.encode("ascii", "replace").decode("ascii").replace("\\", "\\\\").replace('"', '\\"')
    header = f'{disposition}; filename="{fallback}"'
    return header if clean.isascii() else f"{header}; filename*=UTF-8''{quote(clean, safe='')}"
