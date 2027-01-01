"""Standalone decoder child; imports trusted code, then loses OS access before reading any media."""

from __future__ import annotations

import base64
import ctypes
import errno
import io
import json
import math
import mmap
import os
import resource
import sys
import wave
from fractions import Fraction
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import av

__all__ = []

# The child has three inherited descriptors (stdin, stdout, stderr), no process creation, filesystem or network.
_ALLOWED_SYSCALLS = (  # noqa: SIM905 - keep the complete allowlist reviewable together
    "read readv write writev close fstat lseek brk mmap mprotect munmap mremap madvise clock_gettime getrandom "
    "getpid gettid sched_getaffinity futex rt_sigaction rt_sigprocmask rt_sigreturn sigaltstack exit exit_group"
).split()
_CONTAINERS = "mov,mp4,m4a,3gp,3g2,mj2,matroska,webm,avi,ogg"
# Keep in sync with RETAINED_MEDIA_MAX_BYTES; the isolated script has no package imports.
_MAX_INPUT = 64 * 1024**2
_MEMORY_BUDGET = 768 * 1024**2
_MAX_DECODED_PIXELS = 16_000_000
_MAX_FRAMES = 512
_AUDIO_RATE = 24000


class _ReadError(ValueError):
    """A fixed wire diagnostic, not a human-readable exception message."""

    def __init__(self, *, code: str) -> None:
        super().__init__(code)


def _isolate() -> None:
    """Apply limits and a default-deny OS policy before reading from stdin."""
    # Cap Darwin's potentially unlimited NOFILE: the parent already closes all inherited descriptors above stderr.
    upper_fd = 4096 if sys.platform == "darwin" else resource.getrlimit(resource.RLIMIT_NOFILE)[0]
    os.closerange(3, upper_fd)
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    resource.setrlimit(resource.RLIMIT_CPU, (15, 16))
    if sys.platform == "darwin":
        _isolate_darwin()
    else:
        _isolate_linux()


def _isolate_linux() -> None:
    resource.setrlimit(resource.RLIMIT_AS, (_MEMORY_BUDGET, _MEMORY_BUDGET))
    # Don't expose decoder bytes to another same-UID process inspecting /proc or collecting a core dump.
    if ctypes.CDLL(None).prctl(4, 0, 0, 0, 0):  # PR_SET_DUMPABLE
        raise OSError
    seccomp = ctypes.CDLL("libseccomp.so.2")
    seccomp.seccomp_init.argtypes = [ctypes.c_uint32]
    seccomp.seccomp_init.restype = ctypes.c_void_p
    seccomp.seccomp_syscall_resolve_name.argtypes = [ctypes.c_char_p]
    seccomp.seccomp_rule_add.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int, ctypes.c_uint]
    seccomp.seccomp_load.argtypes = [ctypes.c_void_p]
    seccomp.seccomp_release.argtypes = [ctypes.c_void_p]
    policy = seccomp.seccomp_init(0x00050000 | errno.EPERM)  # SCMP_ACT_ERRNO
    if not policy:
        raise OSError
    try:
        for name in _ALLOWED_SYSCALLS:
            number = seccomp.seccomp_syscall_resolve_name(name.encode())
            if number >= 0 and seccomp.seccomp_rule_add(policy, 0x7FFF0000, number, 0):  # SCMP_ACT_ALLOW
                raise OSError
        if seccomp.seccomp_load(policy):
            raise OSError
    finally:
        seccomp.seccomp_release(policy)


def _isolate_darwin() -> None:
    system = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
    system.proc_pidinfo.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_uint64, ctypes.c_void_p, ctypes.c_int]
    system.proc_pidinfo.restype = ctypes.c_int
    task_info = (ctypes.c_uint64 * 12)()  # 96-byte proc_taskinfo starts with pti_virtual_size.
    size = ctypes.sizeof(task_info)
    if system.proc_pidinfo(os.getpid(), 4, 0, task_info, size) != size:  # PROC_PIDTASKINFO
        raise OSError
    # Allocations served from already reserved malloc ranges do not count toward the new-mapping budget.
    limit = task_info[0] + _MEMORY_BUDGET
    resource.setrlimit(resource.RLIMIT_AS, (limit, limit))
    # Older macOS versions may accept RLIMIT_AS without enforcing it.
    try:
        mmap.mmap(-1, _MEMORY_BUDGET + 1).close()
    except OSError as exc:
        if exc.errno != errno.ENOMEM:
            raise
    else:
        raise OSError
    system.ptrace.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_int]
    system.ptrace.restype = ctypes.c_int
    if system.ptrace(31, 0, None, 0):  # PT_DENY_ATTACH
        raise OSError
    system.sandbox_init.argtypes = [ctypes.c_char_p, ctypes.c_uint64, ctypes.POINTER(ctypes.c_char_p)]
    system.sandbox_init.restype = ctypes.c_int
    if system.sandbox_init(b"(version 1)(deny default)", 0, ctypes.byref(ctypes.c_char_p())):
        raise OSError


def _stamp(frame: av.VideoFrame | av.AudioFrame, origin: Fraction) -> Fraction:
    if frame.pts is None or frame.time_base is None:
        raise ValueError
    return frame.pts * frame.time_base - origin


def _url(mime: str, data: bytes) -> str:
    return f"data:{mime};base64,{base64.b64encode(data).decode('ascii')}"


def _bounded_pixels(width: int, height: int) -> None:
    if not 0 < width * height <= _MAX_DECODED_PIXELS:
        raise _ReadError(code="limits")


def _no_external_io(*_args: object) -> None:
    raise OSError


def _open(source: bytes) -> av.container.InputContainer:
    import av  # noqa: PLC0415

    return av.open(
        io.BytesIO(source),
        mode="r",
        io_open=_no_external_io,
        options={"format_whitelist": _CONTAINERS, "protocol_whitelist": "data", "enable_drefs": "0", "threads": "1"},
    )


def _matroska_duration(source: bytes, origin: Fraction, frame_duration: Fraction) -> float:
    # Restart demuxing to include packets consumed by the first decode.
    end = Fraction(0)
    with _open(source) as container:
        for packet in container.demux(*container.streams.video[:1], *container.streams.audio[:1]):
            if packet.pts is None or not packet.time_base:
                continue
            ticks = packet.duration or 0
            if ticks > 0:
                length = ticks * packet.time_base
            elif ticks == 0 and packet.stream is not None and packet.stream.type == "video":
                length = frame_duration
            else:
                continue
            end = max(end, packet.pts * packet.time_base + length - origin)
    return float(end)


def _geometry(
    size: tuple[int, int],
    options: dict[str, Any],
) -> tuple[tuple[int, int, int, int], tuple[int, int]]:
    width, height = size
    crop = options.get("crop") or {"x": 0, "y": 0, "width": width, "height": height}
    x, y, w, h = (crop[key] for key in ("x", "y", "width", "height"))
    if x + w > width or y + h > height:
        raise _ReadError(code="crop")
    requested = options.get("size") or {"width": w, "height": h}
    target = (requested["width"], requested["height"])
    _bounded_pixels(*target)
    return (x, y, x + w, y + h), target


def _frame_jpeg(
    frame: av.VideoFrame,
    rotation: int,
    box: tuple[int, int, int, int],
    target: tuple[int, int],
) -> bytes:
    from PIL import Image  # noqa: PLC0415

    image = frame.to_image(threads=1)
    if rotation:
        image = image.rotate(rotation, expand=True)
    if box != (0, 0, *image.size):
        image = image.crop(box)
    if target != image.size:
        image = image.resize(target, Image.Resampling.LANCZOS)
    jpeg = io.BytesIO()
    image.save(jpeg, format="JPEG", quality=82)
    return jpeg.getvalue()


def _frames(
    source: bytes,
    size: tuple[int, int],
    rotation: int,
    interval: tuple[float, float],
    origin: Fraction,
    options: dict[str, Any],
    limit: int,
) -> tuple[list[dict[str, Any]], int]:
    start, end = (Fraction(str(value)) for value in interval)
    step = 1 / Fraction(str(options["fps"]))
    if math.ceil((end - start) / step) > _MAX_FRAMES:
        raise _ReadError(code="limits")
    box, target = _geometry(size, options)
    frames = []
    sample_index = 0
    next_sample = start
    last = Fraction(-1)
    with _open(source) as container:
        stream = container.streams.video[0]
        stream.codec_context.thread_count = 1
        if start > 1:
            container.seek(math.floor((origin + start) / stream.time_base), stream=stream)
        for frame in container.decode(stream):
            stamp = _stamp(frame, origin)
            if stamp >= end or next_sample >= end:
                break
            if stamp <= last or stamp + frame.time_base / 2 < next_sample or stamp < start:
                continue
            _bounded_pixels(frame.width, frame.height)
            encoded = _frame_jpeg(frame, rotation, box, target)
            limit -= 4 * ((len(encoded) + 2) // 3) + 96
            if limit < 0:
                raise _ReadError(code="limits")
            frames.append({"timestamp_seconds": float(stamp), "image_url": _url("image/jpeg", encoded)})
            last = stamp
            sample_index = max(sample_index + 1, math.floor((stamp - start) / step) + 1)
            next_sample = start + sample_index * step
    if not frames:
        raise _ReadError(code="no_frames")
    return frames, limit


def _audio(source: bytes, origin: Fraction, start: float, end: float, limit: int, audio_url_limit: int) -> str:
    import av  # noqa: PLC0415

    count = round((end - start) * _AUDIO_RATE)
    if count < 300:
        raise _ReadError(code="short_audio")
    encoded_size = 4 * ((44 + 2 * count + 2) // 3)
    if encoded_size + len("data:audio/wav;base64,") > audio_url_limit or encoded_size + 128 > limit:
        raise _ReadError(code="limits")
    # A fixed source interval: initial and internal gaps are silent, and decoded samples beyond either edge are dropped.
    samples = bytearray(2 * count)
    with _open(source) as container:
        stream = container.streams.audio[0]
        stream.codec_context.thread_count = 1
        if start > 1:
            container.seek(
                math.floor((origin + Fraction(str(start)) - Fraction(1, 2)) / stream.time_base),
                stream=stream,
            )
        resampler = av.AudioResampler(format="s16", layout="mono", rate=_AUDIO_RATE)

        def write(frame: av.AudioFrame | None) -> None:
            for converted in resampler.resample(frame):
                offset = round((float(_stamp(converted, origin)) - start) * _AUDIO_RATE)
                lo, hi = max(0, offset), min(count, offset + converted.samples)
                if lo < hi:
                    pcm = memoryview(converted.planes[0])
                    samples[2 * lo : 2 * hi] = pcm[2 * (lo - offset) : 2 * (hi - offset)]

        for frame in container.decode(stream):
            if _stamp(frame, origin) >= end + 0.1:
                break
            write(frame)
        write(None)
    recording = io.BytesIO()
    with wave.open(recording, "wb") as wav:
        wav.setparams((1, 2, _AUDIO_RATE, count, "NONE", ""))
        wav.writeframes(samples)
    return _url("audio/wav", recording.getvalue())


def _decode(source: bytes, request: dict[str, Any]) -> dict[str, Any]:
    with _open(source) as container:
        stream = container.streams.video[0]
        stream.codec_context.thread_count = 1
        _bounded_pixels(stream.width, stream.height)
        first = next(container.decode(stream))
        _bounded_pixels(first.width, first.height)
        rotation = first.rotation % 360
        if rotation not in {0, 90, 180, 270}:
            raise ValueError
        size = (first.width, first.height) if rotation % 180 == 0 else (first.height, first.width)
        origin = Fraction(container.start_time or 0, 1_000_000)
        # The read interval is relative to the container origin, which may precede the video stream.
        duration = (container.duration or 0) / 1e6
        if duration <= 0 and stream.duration and stream.time_base:
            offset = stream.start_time * stream.time_base - origin if stream.start_time is not None else 0
            duration = float(offset + stream.duration * stream.time_base)
        rate = stream.average_rate or stream.guessed_rate or Fraction(0)
        has_audio = bool(container.streams.audio)
        # Matroska/WebM headers may omit duration or count the positive origin toward it.
        scan_duration = (duration <= 0 or origin > 0) and rate > 0 and container.format.name == "matroska,webm"
    if scan_duration:
        duration = _matroska_duration(source, origin, 1 / rate)
    if duration <= 0 or rate <= 0:
        raise ValueError
    read = request["read"]
    if read is None:
        return {
            "duration_seconds": duration,
            "width": size[0],
            "height": size[1],
            "source_fps": float(rate),
            "has_audio": has_audio,
        }
    start, end = read["start_seconds"], min(read["end_seconds"], duration)
    if start >= end:
        raise _ReadError(code="interval")
    limit = request["limit"]
    result = {}
    if "frames" in read["modalities"]:
        result["frames"], limit = _frames(source, size, rotation, (start, end), origin, read["frames"], limit)
    if "audio" in read["modalities"] and has_audio:
        url = _audio(source, origin, start, end, limit, request["audio_url_limit"])
        result["audio"] = {"start_seconds": start, "audio_url": url}
    if not result:
        raise _ReadError(code="no_audio")
    return result


def _main() -> int:
    try:
        import av.subtitles.stream  # noqa: PLC0415 - PyAV discovers this module during demuxing
        from PIL import JpegImagePlugin  # noqa: F401, PLC0415 - load the encoder before denying filesystem access

        _isolate()
    except Exception:
        return 69
    try:
        request = json.loads(sys.stdin.buffer.readline(4096))
        source = sys.stdin.buffer.read(_MAX_INPUT + 1)
        if not 0 < len(source) <= _MAX_INPUT:
            return 1
        try:
            result = json.dumps(_decode(source, request), allow_nan=False, separators=(",", ":")).encode()
        except _ReadError as exc:
            result = json.dumps(str(exc)).encode()
        if len(result) > request["limit"]:
            result = b'"limits"'
        sys.stdout.buffer.write(result)
        sys.stdout.buffer.flush()
    except (av.FFmpegError, OSError, ValueError, IndexError, StopIteration, MemoryError):
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(_main())
