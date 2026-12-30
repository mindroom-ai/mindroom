"""The call upload profile, using a real libopus recording and structurally targeted packets."""

from __future__ import annotations

import struct
from pathlib import Path

import pytest

from mindroom.call_transcripts.ogg_opus import InvalidOggOpusError, OggOpusTooLongError, ogg_opus_seconds

# Existing spoken WAV encoded with libopus in mono VoIP mode, 20 ms packets, at 32 kbps.
SPEECH_OGG = Path(__file__).parents[1] / "fixtures" / "call_transcripts" / "speech.ogg"
MONO_20_MS = b"\xf8\xff\xfe"
_TAGS = b"OpusTags" + bytes(8)


def _head(*, pre_skip: int = 312, version: int = 1, channels: int = 1, mapping: int = 0) -> bytes:
    return struct.pack("<8sBBHIhB", b"OpusHead", version, channels, pre_skip, 16_000, 0, mapping)


def _page(
    seq: int,
    granule: int,
    packets: tuple[bytes, ...],
    *,
    flags: int = 0,
    lacing: bytes | None = None,
    serial: int = 99,
    version: int = 0,
) -> bytes:
    if lacing is None:
        lacing = b"".join(bytes([255]) * (len(packet) // 255) + bytes([len(packet) % 255]) for packet in packets)
    page = bytearray(struct.pack("<4sBBqIIIB", b"OggS", version, flags, granule, serial, seq, 0, len(lacing)))
    page.extend(lacing + b"".join(packets))
    crc = 0
    for byte in page:
        crc ^= byte << 24
        for _ in range(8):
            crc = ((crc << 1) ^ (0x04C11DB7 if crc & 0x80000000 else 0)) & 0xFFFFFFFF
    struct.pack_into("<I", page, 22, crc)
    return bytes(page)


def _headers(head: bytes = _head(), tags: bytes = _TAGS) -> bytes:
    return _page(0, 0, (head,), flags=2) + _page(1, 0, (tags,))


def _many_packets(*, count: int, final: int, pre_skip: int = 312) -> bytes:
    pages = [_headers(_head(pre_skip=pre_skip))]
    for seq, start in enumerate(range(0, count, 200), start=2):
        stop = min(start + 200, count)
        eos = stop == count
        pages.append(_page(seq, final if eos else stop * 960, (MONO_20_MS,) * (stop - start), flags=4 if eos else 0))
    return b"".join(pages)


def test_real_mono_opus_preserves_playable_duration() -> None:
    """A libopus speech clip with pre-skip and an EOS trim plays for the same duration as the original WAV."""
    assert ogg_opus_seconds(SPEECH_OGG.read_bytes()) == 3.9


def test_30_seconds_is_inclusive_but_one_more_sample_is_not() -> None:
    """Use the exact 48 kHz granule-minus-pre-skip limit, not rounded seconds or raw decoded length."""
    assert ogg_opus_seconds(_many_packets(count=1501, final=1_440_312)) == 30
    assert ogg_opus_seconds(_many_packets(count=1501, final=1_440_311)) == 1_439_999 / 48_000
    with pytest.raises(OggOpusTooLongError):
        ogg_opus_seconds(_many_packets(count=1501, final=1_440_313))


def test_preroll_alone_is_not_playable_speech() -> None:
    """Pre-skip may span packets, but at least one sample must survive it."""
    clip = _headers(_head(pre_skip=3840)) + _page(2, 3840, (MONO_20_MS,) * 4)
    assert ogg_opus_seconds(clip + _page(3, 3841, (MONO_20_MS,), flags=4)) == 1 / 48_000
    with pytest.raises(InvalidOggOpusError):
        ogg_opus_seconds(clip + _page(3, 3840, (MONO_20_MS,), flags=4))


def test_spoofed_short_eos_cannot_hide_excess_decoded_samples() -> None:
    """Apply the independent decoded budget even with a final granule that claims a short clip."""
    with pytest.raises(OggOpusTooLongError):
        ogg_opus_seconds(_many_packets(count=1507, final=960))


@pytest.mark.parametrize("middle", [-1, 0, 959, 961])
def test_middle_audio_granule_must_equal_cumulative_samples(middle: int) -> None:
    """Reject nonzero stream origins and attempts to reset or conceal decoded time."""
    audio = _headers() + _page(2, middle, (MONO_20_MS,)) + _page(3, 1920, (MONO_20_MS,), flags=4)
    with pytest.raises(InvalidOggOpusError):
        ogg_opus_seconds(audio)


@pytest.mark.parametrize("final", [-1, 312, 959, 1921])
def test_eos_may_only_trim_the_final_packet(final: int) -> None:
    """A valid EOS granule never trims a penultimate packet or announces undecoded samples."""
    with pytest.raises(InvalidOggOpusError):
        ogg_opus_seconds(_headers() + _page(2, final, (MONO_20_MS, MONO_20_MS), flags=4))
    assert ogg_opus_seconds(_headers() + _page(2, 961, (MONO_20_MS, MONO_20_MS), flags=4)) == 649 / 48_000


@pytest.mark.parametrize("suffix", [b"x", b"chain", b"truncated", b"checksum", b"missing-eos"])
def test_requires_a_complete_single_stream(suffix: bytes) -> None:
    """No bytes may follow EOS, and a page must include all its bytes and the right checksum."""
    clip = _headers() + _page(2, 960, (MONO_20_MS,), flags=4)
    bad = {
        b"chain": clip + clip,
        b"truncated": clip[:-1],
        b"checksum": clip[:-1] + b"\0",
        b"missing-eos": _headers() + _page(2, 960, (MONO_20_MS,)),
    }.get(suffix, clip + suffix)
    with pytest.raises(InvalidOggOpusError):
        ogg_opus_seconds(bad)


@pytest.mark.parametrize(
    "bad_page",
    [
        _page(3, 960, (MONO_20_MS,), flags=4),
        _page(2, 960, (MONO_20_MS,), flags=4, serial=100),
        _page(2, 960, (MONO_20_MS,), flags=4, version=1),
        _page(2, 960, (MONO_20_MS,), flags=6),
        _page(2, 960, (MONO_20_MS,), flags=12),
        _page(2, 960, (MONO_20_MS,), flags=5),
        _page(2, 960, (), flags=4),
    ],
    ids=["sequence", "serial", "version", "extra-bos", "reserved", "unexpected-continuation", "empty-page"],
)
def test_requires_valid_contiguous_pages(bad_page: bytes) -> None:
    """Pages must stay in the same stream in order, with valid version, flags and segments."""
    with pytest.raises(InvalidOggOpusError):
        ogg_opus_seconds(_headers() + bad_page)


def test_packets_continue_across_pages_and_need_a_terminating_lace() -> None:
    """A 255-byte packet can finish on a zero lace, but not without the continuation flag or granule sentinel."""
    packet = b"\xf8" + bytes(254)
    partial = _page(2, -1, (packet,), lacing=b"\xff")
    final = _page(3, 960, (b"",), flags=5)
    assert ogg_opus_seconds(_headers() + partial + final) == 648 / 48_000
    for middle, end in [(partial, _page(3, 960, (b"",), flags=4)), (_page(2, 0, (packet,), lacing=b"\xff"), final)]:
        with pytest.raises(InvalidOggOpusError):
            ogg_opus_seconds(_headers() + middle + end)


@pytest.mark.parametrize(
    "head",
    [_head(version=2), _head(channels=2), _head(mapping=1), _head(pre_skip=3841), _head() + b"extra"],
)
def test_rejects_heads_outside_the_mono_profile(head: bytes) -> None:
    """The negotiated profile has an exact v1 mono mapping-zero header and bounded pre-skip."""
    with pytest.raises(InvalidOggOpusError):
        ogg_opus_seconds(_headers(head) + _page(2, 960, (MONO_20_MS,), flags=4))


def test_validates_tags_lengths_placement_and_assembly_bound() -> None:
    """Tags may span pages, but must end their page, and cannot announce out-of-bounds fields or exceed 64 KiB."""
    head = _page(0, 0, (_head(),), flags=2)
    audio = _page(2, 960, (MONO_20_MS,), flags=4)
    for tags in (b"OpusTags", b"OpusTags" + struct.pack("<II", 16, 0), _TAGS[:-4] + struct.pack("<II", 1, 99)):
        with pytest.raises(InvalidOggOpusError):
            ogg_opus_seconds(head + _page(1, 0, (tags,)) + audio)
    for first in (_page(0, 0, (_head(),)), _page(0, 0, (_head(), _TAGS), flags=2)):
        with pytest.raises(InvalidOggOpusError):
            ogg_opus_seconds(first + _page(1, 960, (MONO_20_MS,), flags=4))
    with pytest.raises(InvalidOggOpusError):
        ogg_opus_seconds(head + _page(1, 960, (_TAGS, MONO_20_MS), flags=4))

    partial = _page(1, -1, (_TAGS.ljust(65_025, b"\0"),), lacing=b"\xff" * 255)
    eos = _page(3, 960, (MONO_20_MS,), flags=4)
    assert ogg_opus_seconds(head + partial + _page(2, 0, (bytes(511),), flags=1) + eos) == 648 / 48_000
    with pytest.raises(InvalidOggOpusError):
        ogg_opus_seconds(head + partial + _page(2, 0, (bytes(512),), flags=1) + eos)


@pytest.mark.parametrize(
    ("packet", "samples"),
    [
        (b"\x18", 2880),  # Zero-length SILK frame (DTX).
        (b"\x61\x01\x02", 960),  # Two equal-sized hybrid frames.
        (b"\x82\xfc\x00" + bytes(253), 240),  # Two VBR frames, with a two-byte size field.
        (b"\xfb\x06" + bytes(6), 5760),  # Six 20 ms CBR frames, exactly 120 ms.
        (b"\xfb\xc2\xff\x02\x01\x11\x22\x33" + bytes(256), 1920),  # VBR with padding.
    ],
)
def test_opus_toc_duration_and_framing(packet: bytes, samples: int) -> None:
    """The different framing codes and modes contribute their TOC duration."""
    assert ogg_opus_seconds(_headers(_head(pre_skip=0)) + _page(2, samples, (packet,), flags=4)) == samples / 48_000


@pytest.mark.parametrize(
    "packet",
    [
        b"",
        b"\xfc",
        b"\xf8" + bytes(1276),
        b"\xf9\0",
        b"\xfa\xfc",
        b"\xfa\x02\0",
        b"\xfb",
        b"\xfb\0",
        b"\xfb\x07",
        b"\x83\x31",
        b"\xfb\x41\xff",
        b"\xfb\x41\x01",
        b"\xfb\x83\x01\x01\0",
        b"\xfb\x02\0",
    ],
)
def test_invalid_opus_framing_is_rejected(packet: bytes) -> None:
    """Reject bad TOCs, frame lengths/counts, padding and CBR divisibility regardless of the claimed granule."""
    with pytest.raises(InvalidOggOpusError):
        ogg_opus_seconds(_headers() + _page(2, 960, (packet,), flags=4))
