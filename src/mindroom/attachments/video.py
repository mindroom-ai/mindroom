"""Read retained videos through the isolated decoder."""

from __future__ import annotations

import asyncio
import json
import os
import re
import signal
import stat
import sys
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from threading import BoundedSemaphore
from typing import TYPE_CHECKING, Annotated, Literal, NotRequired, TypedDict

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, TypeAdapter

from mindroom.background_tasks import run_blocking_until_complete, run_coroutine_until_complete
from mindroom.constants import RETAINED_MEDIA_MAX_BYTES

if TYPE_CHECKING:
    from mindroom.llm.media import Video

__all__ = [
    "MIN_VIDEO_RESULT_BYTES",
    "VIDEO_LIMIT_DIAGNOSTIC",
    "VideoRead",
    "VideoSource",
    "read_source",
    "video_file_stamp",
]

_MAX_VIDEO_RESULT_BYTES = 64 * 1024**2
MIN_VIDEO_RESULT_BYTES = 256
_READ_WORKERS = BoundedSemaphore(1)
_DECODER_TIMEOUT = 24
_DECODER = Path(__file__).with_name("_video_decoder.py").resolve()
# The Linux Nix shell opts in at launch; the decoder never inherits the parent's loader settings.
_NIX_LIB_DIR = os.environ.get("MINDROOM_VIDEO_DECODER_NIX_LIB_DIR", "")
_NIX_SECCOMP_DIR = re.compile(
    r"/nix/store/[0123456789abcdfghijklmnpqrsvwxyz]{32}-libseccomp-[0-9]+(?:\.[0-9]+)+(?:-lib)?/lib",
)
_CANNOT_DECODE = "The video could not be decoded safely."
_UNAVAILABLE = "The isolated video decoder is unavailable."
VIDEO_LIMIT_DIAGNOSTIC = (
    "This read exceeds the local limits. Try a shorter interval, lower frame rate or smaller frames."
)
_DIAGNOSTICS = {
    "interval": "Choose a nonempty interval inside the video.",
    "limits": VIDEO_LIMIT_DIAGNOSTIC,
    "crop": "Choose a crop inside the video dimensions.",
    "no_audio": "The video has no audio track.",
    "no_frames": "No frame falls inside this interval. Try a wider interval.",
    "short_audio": "Request at least 12.5 milliseconds of audio.",
}


class _Size(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    width: Annotated[int, Field(gt=0, le=16384)]
    height: Annotated[int, Field(gt=0, le=16384)]


class _Crop(_Size):
    x: Annotated[int, Field(ge=0, le=16384)]
    y: Annotated[int, Field(ge=0, le=16384)]


class _FrameOptions(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)
    fps: Annotated[float, Field(gt=0)]
    size: _Size | None = None
    crop: _Crop | None = None


class VideoRead(BaseModel):
    """A bounded interval and the model's chosen output modalities, never a source locator."""

    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)
    start_seconds: Annotated[float, Field(ge=0, le=86400)]
    end_seconds: Annotated[float, Field(gt=0, le=86400)]
    modalities: Annotated[list[Literal["frames", "audio"]], Field(min_length=1, max_length=2)]
    frames: _FrameOptions | None = None


class _Metadata(TypedDict):
    duration_seconds: Annotated[float, Field(gt=0, allow_inf_nan=False)]
    width: Annotated[int, Field(gt=0)]
    height: Annotated[int, Field(gt=0)]
    source_fps: Annotated[float, Field(gt=0, allow_inf_nan=False)]
    has_audio: bool


class _Frame(TypedDict):
    timestamp_seconds: Annotated[float, Field(ge=0, allow_inf_nan=False)]
    image_url: Annotated[str, StringConstraints(pattern=r"^data:image/jpeg;base64,[A-Za-z0-9+/]+={0,2}$")]


class _Audio(TypedDict):
    start_seconds: Annotated[float, Field(ge=0, allow_inf_nan=False)]
    audio_url: Annotated[str, StringConstraints(pattern=r"^data:audio/wav;base64,[A-Za-z0-9+/]+={0,2}$")]


class _Media(TypedDict):
    frames: NotRequired[list[_Frame]]
    audio: NotRequired[_Audio]


type _VideoResult = _Metadata | _Media | str
_METADATA_RESULT = TypeAdapter(_Metadata)
_MEDIA_RESULT = TypeAdapter(_Media)


def _trusted_nix_seccomp_dir(value: str) -> bool:
    """Restrict the shell's opt-in to a canonical libseccomp output in the immutable system Nix store."""
    if not _NIX_SECCOMP_DIR.fullmatch(value):
        return False
    directory = Path(value)
    store = directory.parent.parent
    try:
        library = (directory / "libseccomp.so.2").resolve(strict=True)
        if library.parent != directory or not re.fullmatch(r"libseccomp\.so\.2(?:\.[0-9]+)*", library.name):
            return False
        for entry in (store.parent, store, directory.parent, directory, library):
            info = entry.stat()
            forbidden = 0o222 if entry not in (store.parent, store) else stat.S_IWGRP | stat.S_IWOTH
            # The multi-user store may be group-writable if the sticky bit protects its root-owned entries.
            if entry == store and info.st_mode & stat.S_ISVTX:
                forbidden &= ~stat.S_IWGRP
            if info.st_uid != 0 or info.st_mode & forbidden:
                return False
        return stat.S_ISREG(info.st_mode)
    except (OSError, RuntimeError):
        return False


async def _run(source: bytes, header: bytes, limit: int) -> tuple[int, bytes]:
    env = {"OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"}
    if _trusted_nix_seccomp_dir(_NIX_LIB_DIR):
        env["LD_LIBRARY_PATH"] = _NIX_LIB_DIR
    process = await asyncio.create_subprocess_exec(
        sys.executable,
        "-IB",
        str(_DECODER),
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.DEVNULL,
        env=env,
        close_fds=True,
    )

    async def supply() -> None:
        assert process.stdin is not None
        chunk_size = 64 * 1024
        try:
            process.stdin.write(header)
            for offset in range(0, len(source), chunk_size):
                process.stdin.write(source[offset : offset + chunk_size])
                await process.stdin.drain()
        except (BrokenPipeError, ConnectionResetError):
            pass
        finally:
            process.stdin.close()

    assert process.stdout is not None
    try:
        async with asyncio.timeout(_DECODER_TIMEOUT), asyncio.TaskGroup() as group:
            group.create_task(supply())
            try:
                await process.stdout.readexactly(limit + 1)
            except asyncio.IncompleteReadError as exc:
                data = exc.partial
            else:
                data = None
                if process.returncode is None:
                    with suppress(ProcessLookupError):
                        process.kill()
        if data is not None:
            async with asyncio.timeout(1):
                return await process.wait(), data
        return -1, b""
    finally:
        if process.returncode is None:
            with suppress(ProcessLookupError):
                process.kill()
        # Drain the pipe after a kill, including when the output limit paused its transport.
        await run_coroutine_until_complete(process.communicate())


def _result(code: int, data: bytes, *, metadata: bool) -> _VideoResult:
    if code == 69:
        return _UNAVAILABLE
    if code == -signal.SIGXCPU and not metadata:
        return VIDEO_LIMIT_DIAGNOSTIC
    if code != 0:
        return _CANNOT_DECODE
    decoded = json.loads(data)
    if isinstance(decoded, str):
        return _DIAGNOSTICS.get(decoded, _CANNOT_DECODE)
    if metadata:
        return _METADATA_RESULT.validate_python(decoded, strict=True)
    return _MEDIA_RESULT.validate_python(decoded, strict=True) or _CANNOT_DECODE


async def _read_video(  # noqa: PLR0911
    source: bytes,
    read: VideoRead | None,
    *,
    limit: int = _MAX_VIDEO_RESULT_BYTES,
    audio_url_limit: int,
) -> _VideoResult:
    """Read metadata (``read=None``) or extract only the requested media from already authorized bytes."""
    if sys.platform not in {"linux", "darwin"}:
        return _UNAVAILABLE
    if not source or len(source) > RETAINED_MEDIA_MAX_BYTES:
        return _CANNOT_DECODE
    if read is not None and (
        read.start_seconds >= read.end_seconds
        or ("frames" in read.modalities) != (read.frames is not None)
        or len(set(read.modalities)) != len(read.modalities)
    ):
        return "Specify a valid interval and options for the requested modalities."
    limit = min(limit, _MAX_VIDEO_RESULT_BYTES)
    if limit < MIN_VIDEO_RESULT_BYTES:
        return VIDEO_LIMIT_DIAGNOSTIC
    request = {
        "read": read.model_dump(exclude_none=True) if read else None,
        "limit": limit,
        "audio_url_limit": audio_url_limit,
    }
    header = json.dumps(request).encode() + b"\n"
    try:
        code, data = await _run(source, header, limit)
        result = _result(code, data, metadata=read is None)
    except TimeoutError:
        result = VIDEO_LIMIT_DIAGNOSTIC if read is not None else _CANNOT_DECODE
    except (OSError, ValueError, ExceptionGroup):
        return _CANNOT_DECODE
    if result == VIDEO_LIMIT_DIAGNOSTIC and limit < _MAX_VIDEO_RESULT_BYTES:
        return f"{result} Available result budget: {limit:,} bytes."
    return result


async def read_source(source: VideoSource, read: VideoRead | None, limit: int, *, audio_url_limit: int) -> _VideoResult:
    """Hold a decoder slot while reading and decoding an admitted original."""
    # Hold the slot through file read, child reaping and parsing; cancellation must not strand a large disk read.
    if not _READ_WORKERS.acquire(blocking=False):
        return "The video decoder is busy. Try again."
    try:
        original = await run_blocking_until_complete(source.read) if source.video.filepath else source.read()
        if not original:
            return "This video source is no longer available."
        return await _read_video(original, read, limit=limit, audio_url_limit=audio_url_limit)
    finally:
        _READ_WORKERS.release()


def video_file_stamp(info: os.stat_result) -> tuple[int, ...] | None:
    """Identify a regular file that fits the retained video limit."""
    if stat.S_ISREG(info.st_mode) and 0 < info.st_size <= RETAINED_MEDIA_MAX_BYTES:
        return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns
    return None


@dataclass(frozen=True, slots=True)
class VideoSource:
    """One admitted media slot with a file stamp when its original bytes are on disk."""

    video: Video
    stamp: tuple[int, ...] | None = None

    def read(self) -> bytes:
        """Read only the stamped regular file or immutable admitted bytes, never a model-supplied locator."""
        if self.video.content is not None:
            return self.video.content
        if self.video.filepath is None or self.stamp is None or not hasattr(os, "O_NOFOLLOW"):
            return b""
        try:
            fd = os.open(self.video.filepath, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW)
            with os.fdopen(fd, "rb") as handle:
                if video_file_stamp(os.fstat(fd)) != self.stamp:
                    return b""
                size = self.stamp[2]
                data = handle.read(size + 1)
                if len(data) == size and video_file_stamp(os.fstat(fd)) == self.stamp:
                    return data
        except (OSError, ValueError):
            pass
        return b""
