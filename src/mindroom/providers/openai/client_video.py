"""Validate client video reads and exchange bounded data with the isolated decoder."""

from __future__ import annotations

import asyncio
import json
import os
import re
import stat
import sys
from contextlib import suppress
from pathlib import Path
from threading import BoundedSemaphore
from typing import Annotated, Literal, NotRequired, TypedDict

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, TypeAdapter

from mindroom.background_tasks import run_coroutine_until_complete
from mindroom.llm.image_encoding import MAX_IMAGE_SOURCE_BYTES

__all__ = ["MAX_VIDEO_RESULT_BYTES", "MIN_VIDEO_RESULT_BYTES", "VideoRead", "VideoResult", "read_video"]

MAX_VIDEO_RESULT_BYTES = 4 * 1024 * 1024
MIN_VIDEO_RESULT_BYTES = 256
_READ_WORKERS = BoundedSemaphore(4)
_DECODER_TIMEOUT = 8
_DECODER = Path(__file__).with_name("_video_decoder.py").resolve()
# The Linux Nix shell opts in at launch; the decoder never inherits the parent's loader settings.
_NIX_LIB_DIR = os.environ.get("MINDROOM_VIDEO_DECODER_NIX_LIB_DIR", "")
_NIX_SECCOMP_DIR = re.compile(
    r"/nix/store/[0123456789abcdfghijklmnpqrsvwxyz]{32}-libseccomp-[0-9]+(?:\.[0-9]+)+(?:-lib)?/lib",
)
_CANNOT_DECODE = "The video could not be decoded safely."
_UNAVAILABLE = "The isolated video decoder is unavailable."
_DIAGNOSTICS = {
    "interval": "Choose a nonempty interval inside the video.",
    "limits": "This read exceeds the local limits. Try a shorter interval, lower frame rate or smaller frames.",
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
    fps: Annotated[float, Field(gt=0, le=120)]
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


type VideoResult = _Metadata | _Media | str
_METADATA_RESULT = TypeAdapter(_Metadata)
_MEDIA_RESULT = TypeAdapter(_Media)


async def _supply(process: asyncio.subprocess.Process, header: bytes, source: bytes) -> None:
    assert process.stdin is not None
    try:
        process.stdin.write(header)
        for offset in range(0, len(source), 64 * 1024):
            process.stdin.write(source[offset : offset + 64 * 1024])
            await process.stdin.drain()
    except (BrokenPipeError, ConnectionResetError):
        pass
    finally:
        process.stdin.close()


async def _collect(process: asyncio.subprocess.Process, limit: int) -> bytes | None:
    assert process.stdout is not None
    try:
        await process.stdout.readexactly(limit + 1)
    except asyncio.IncompleteReadError as exc:
        return exc.partial
    return None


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
        for parent in (store.parent, store):
            info = parent.stat()
            # A multi-user store is group-writable with a sticky bit, so its root-owned entries cannot be replaced.
            unsafe_group = info.st_mode & stat.S_IWGRP and (parent != store or not info.st_mode & stat.S_ISVTX)
            if info.st_uid != 0 or info.st_mode & stat.S_IWOTH or unsafe_group:
                return False
        for entry in (directory.parent, directory, library):
            info = entry.stat()
            if info.st_uid != 0 or info.st_mode & 0o222:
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
    try:
        async with asyncio.timeout(_DECODER_TIMEOUT), asyncio.TaskGroup() as group:
            group.create_task(_supply(process, header, source))
            output = group.create_task(_collect(process, limit))
        if (data := output.result()) is not None:
            async with asyncio.timeout(1):
                return await process.wait(), data
        return -1, b""
    finally:
        if process.returncode is None:
            with suppress(ProcessLookupError):
                process.kill()
        # Drain the pipe after a kill, including when the output limit paused its transport.
        await run_coroutine_until_complete(process.communicate())


def _result(code: int, data: bytes, *, metadata: bool) -> VideoResult:
    if code == 69:
        return _UNAVAILABLE
    if code != 0:
        return _CANNOT_DECODE
    decoded = json.loads(data)
    if isinstance(decoded, str):
        return _DIAGNOSTICS.get(decoded, _CANNOT_DECODE)
    if metadata:
        return _METADATA_RESULT.validate_python(decoded, strict=True)
    return _MEDIA_RESULT.validate_python(decoded, strict=True) or _CANNOT_DECODE


async def read_video(  # noqa: PLR0911
    source: bytes,
    read: VideoRead | None,
    *,
    limit: int = MAX_VIDEO_RESULT_BYTES,
) -> VideoResult:
    """Read metadata (``read=None``) or extract only the requested media from already authorized bytes."""
    if sys.platform != "linux":
        return _UNAVAILABLE
    if not source or len(source) > MAX_IMAGE_SOURCE_BYTES:
        return _CANNOT_DECODE
    if read is not None and (
        read.start_seconds >= read.end_seconds
        or ("frames" in read.modalities) != (read.frames is not None)
        or len(set(read.modalities)) != len(read.modalities)
    ):
        return "Specify a valid interval and options for the requested modalities."
    limit = min(limit, MAX_VIDEO_RESULT_BYTES)
    if limit < MIN_VIDEO_RESULT_BYTES:
        return _DIAGNOSTICS["limits"]
    header = json.dumps({"read": read.model_dump(exclude_none=True) if read else None, "limit": limit}).encode() + b"\n"
    if not _READ_WORKERS.acquire(blocking=False):
        return "The video decoder is busy. Try again."
    try:
        code, data = await _run(source, header, limit)
        result = _result(code, data, metadata=read is None)
    except (OSError, ValueError, TimeoutError, ExceptionGroup):
        return _CANNOT_DECODE
    else:
        if result == _DIAGNOSTICS["limits"] and limit < MAX_VIDEO_RESULT_BYTES:
            return f"{result} Available result budget: {limit:,} bytes."
        return result
    finally:
        _READ_WORKERS.release()
