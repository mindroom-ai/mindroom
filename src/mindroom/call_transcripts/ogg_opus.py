"""Structural validation of standalone, zero-origin mono Ogg/Opus speech clips (RFC 7845 and RFC 6716)."""

from __future__ import annotations

import struct

__all__ = ["InvalidOggOpusError", "OggOpusTooLongError", "ogg_opus_seconds"]

_PAGE = struct.Struct("<4sBBQIIIB")
_OPUS_RATE = 48_000  # Granules always use the 48 kHz clock, regardless of the input sample rate.
_MAX_PLAYABLE = 30 * _OPUS_RATE
_MAX_PRE_SKIP = 3_840  # Allow up to 80 ms of leading decoder priming.
_MAX_PACKET_SAMPLES = 5_760  # 120 ms
_MAX_PACKET_BYTES = 65_536  # Includes any padding or tags.
_MAX_FRAME_BYTES = 1_275
_NO_GRANULE = (1 << 64) - 1  # Ogg represents a page with no completed packet as -1.
_CONTINUED, _BOS, _EOS = 1, 2, 4


class InvalidOggOpusError(ValueError):
    """The audio is not in the supported Ogg/Opus profile."""


class OggOpusTooLongError(ValueError):
    """The playable or decoded samples exceed their budgets."""


_INVALID = "The audio is not a complete standalone mono Ogg/Opus clip."


def _require(condition: bool, /) -> None:
    if not condition:
        raise InvalidOggOpusError(_INVALID)


def _crc_entry(first_byte: int) -> int:
    value = first_byte << 24
    for _ in range(8):
        value = (value << 1) ^ (0x04C11DB7 if value & (1 << 31) else 0)
    return value & 0xFFFFFFFF


_CRC_TABLE = tuple(map(_crc_entry, range(256)))


def _page_checksum(page: memoryview) -> int:
    checksum = 0
    for offset, byte in enumerate(page):
        value = 0 if 22 <= offset < 26 else byte  # Treat the checksum field as zero.
        checksum = ((checksum << 8) & 0xFFFFFFFF) ^ _CRC_TABLE[(checksum >> 24) ^ value]
    return checksum


def ogg_opus_seconds(audio: bytes) -> float:
    """Validate a byte-bounded call upload and return its playable duration in seconds."""
    view = memoryview(audio)
    cursor = sequence = decoded = pre_skip = headers = 0
    serial: int | None = None
    packet = bytearray()
    while cursor + _PAGE.size <= len(view):
        capture, version, flags, granule, page_serial, index, checksum, segments = _PAGE.unpack_from(view, cursor)
        _require(capture == b"OggS" and version == 0 and flags <= 7 and segments > 0)
        if sequence == 0:
            serial = page_serial
        _require(page_serial == serial and index == sequence and bool(flags & _BOS) == (sequence == 0))
        _require(bool(flags & _CONTINUED) == bool(packet))
        lacing_start = cursor + _PAGE.size
        body = lacing_start + segments
        _require(body <= len(view))
        lacing = view[lacing_start:body]
        end = body + sum(lacing)
        _require(end <= len(view) and _page_checksum(view[cursor:end]) == checksum)

        # A header must finish its page; audio can have multiple completed or continued packets per page.
        page_granule = _NO_GRANULE
        last_samples = 0
        for segment, size in enumerate(lacing):
            _require(len(packet) + size <= _MAX_PACKET_BYTES)
            packet.extend(view[body : body + size])
            body += size
            if size == 255:
                continue
            if headers < 2:
                _require(segment == segments - 1)
                if headers == 0:
                    pre_skip = _read_head(packet)
                else:
                    _check_tags(packet)
                headers += 1
                page_granule = 0
            else:
                last_samples = _packet_samples(packet)
                decoded += last_samples
                if decoded > _MAX_PLAYABLE + pre_skip + _MAX_PACKET_SAMPLES:
                    raise OggOpusTooLongError
                page_granule = decoded
            packet.clear()

        if flags & _EOS:
            _require(end == len(view) and not packet and last_samples > 0)
            _require(decoded - last_samples <= granule <= decoded and granule > pre_skip)
            playable = granule - pre_skip
            if playable > _MAX_PLAYABLE:
                raise OggOpusTooLongError
            return playable / _OPUS_RATE
        _require(granule == page_granule and (sequence != 0 or headers == 1))
        cursor = end
        sequence += 1

    raise InvalidOggOpusError(_INVALID)  # Missing or truncated EOS page.


def _read_head(packet: bytearray) -> int:
    _require(len(packet) == 19 and packet.startswith(b"OpusHead\x01\x01") and packet[18] == 0)
    pre_skip = int.from_bytes(packet[10:12], "little")
    _require(pre_skip <= _MAX_PRE_SKIP)
    return pre_skip


def _check_tags(packet: bytearray) -> None:
    """Check length-prefixed vendor and comment fields without interpreting their contents or optional padding."""
    _require(len(packet) >= 16 and packet.startswith(b"OpusTags"))
    cursor = 12 + int.from_bytes(packet[8:12], "little")
    _require(cursor + 4 <= len(packet))
    comments = int.from_bytes(packet[cursor : cursor + 4], "little")
    cursor += 4
    _require(comments <= (len(packet) - cursor) // 4)
    for _ in range(comments):
        _require(cursor + 4 <= len(packet))
        cursor += 4 + int.from_bytes(packet[cursor : cursor + 4], "little")
        _require(cursor <= len(packet))


def _frame_size(packet: bytearray, cursor: int, end: int) -> tuple[int, int]:
    _require(cursor < end)
    size = packet[cursor]
    if size < 252:
        return size, cursor + 1
    _require(cursor + 1 < end)
    return size + 4 * packet[cursor + 1], cursor + 2


def _packet_samples(packet: bytearray) -> int:
    """Validate RFC 6716 §3 framing, not the encoded frame payload, and count its decoded samples."""
    _require(bool(packet) and not packet[0] & 4)  # TOC stereo bit
    config, code = packet[0] >> 3, packet[0] & 3
    if config < 12:
        frame_samples = (480, 960, 1_920, 2_880)[config % 4]
    elif config < 16:
        frame_samples = (480, 960)[config % 2]
    else:
        frame_samples = (120, 240, 480, 960)[config % 4]

    cursor, end = 1, len(packet)
    frames = 1 if code == 0 else 2
    vbr = code == 2
    if code == 3:
        _require(cursor < end)
        control = packet[cursor]
        cursor += 1
        frames = control & 63
        vbr = bool(control & 128)
        if control & 64:
            while True:
                _require(cursor < end)
                padding = packet[cursor]
                cursor += 1
                end -= 254 if padding == 255 else padding
                _require(cursor <= end)
                if padding != 255:
                    break

    samples = frames * frame_samples
    _require(0 < samples <= _MAX_PACKET_SAMPLES)
    if vbr:
        used = 0
        for _ in range(frames - 1):
            size, cursor = _frame_size(packet, cursor, end - used)
            used += size
        _require(0 <= end - cursor - used <= _MAX_FRAME_BYTES)
    else:
        size, remainder = divmod(end - cursor, frames)
        _require(remainder == 0 and size <= _MAX_FRAME_BYTES)
    return samples
