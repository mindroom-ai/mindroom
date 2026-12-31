"""Validate client video reads and exchange bounded data with the isolated decoder."""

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
from typing import TYPE_CHECKING, Annotated, Any, Literal, NotRequired, TypedDict

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, TypeAdapter, ValidationError

from mindroom.background_tasks import run_blocking_until_complete, run_coroutine_until_complete
from mindroom.constants import RETAINED_MEDIA_MAX_BYTES
from mindroom.llm.errors import CLIENT_VIDEO_PROTOCOL_ERROR, ProviderError

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from mindroom.llm.media import Video
    from mindroom.llm.messages import Message
    from mindroom.llm.provider import VideoReadBudget

__all__ = [
    "VIDEO_TOOL",
    "VideoExchangeBudget",
    "VideoRead",
    "VideoSource",
    "answer_video_batch",
    "client_video_protocol_error",
    "echoes_video_sample",
    "is_client_video_item",
    "validate_video_batch",
    "video_ref",
    "video_sources",
]

_MAX_VIDEO_RESULT_BYTES = 64 * 1024**2
_MAX_EXCHANGE_BYTES = 96 * 1024**2
_MAX_INLINE_PART_BYTES = 50 * 1024**2
_MAX_DECODED_AUDIO_BYTES = 64 * 1024**2
_MIN_VIDEO_RESULT_BYTES = 256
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
        return _DIAGNOSTICS["limits"]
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
) -> _VideoResult:
    """Read metadata (``read=None``) or extract only the requested media from already authorized bytes."""
    if sys.platform != "linux":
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
    if limit < _MIN_VIDEO_RESULT_BYTES:
        return _DIAGNOSTICS["limits"]
    request = {
        "read": read.model_dump(exclude_none=True) if read else None,
        "limit": limit,
        "audio_url_limit": _MAX_INLINE_PART_BYTES,
    }
    header = json.dumps(request).encode() + b"\n"
    try:
        code, data = await _run(source, header, limit)
        result = _result(code, data, metadata=read is None)
    except TimeoutError:
        result = _DIAGNOSTICS["limits"] if read is not None else _CANNOT_DECODE
    except (OSError, ValueError, ExceptionGroup):
        return _CANNOT_DECODE
    if result == _DIAGNOSTICS["limits"] and limit < _MAX_VIDEO_RESULT_BYTES:
        return f"{result} Available result budget: {limit:,} bytes."
    return result


async def _read_source(source: VideoSource, read: VideoRead | None, limit: int) -> _VideoResult:
    # Hold the slot through file read, child reaping and parsing; cancellation must not strand a large disk read.
    if not _READ_WORKERS.acquire(blocking=False):
        return "The video decoder is busy. Try again."
    try:
        original = await run_blocking_until_complete(source.read) if source.video.filepath else source.read()
        if not original:
            return "This video source is no longer available."
        return await _read_video(original, read, limit=limit)
    finally:
        _READ_WORKERS.release()


VIDEO_TOOL = {"type": "video_read", "execution": "client"}
_CALLS = ("video_metadata_call", "video_read_call")
_OUTPUTS = tuple(f"{kind}_output" for kind in _CALLS)
_MAX_CALLS = 64
_MAX_BATCH = 16
_MAX_CALL_ID = 256
_GRACE_RESERVE = 2 * _MAX_BATCH * (2 * _MAX_CALL_ID + _MIN_VIDEO_RESULT_BYTES)
_DEFERRED = "Deferred, not run; call again separately without any video calls."
_EXHAUSTED = "The turn's client video budget is exhausted. This call was not read."


@dataclass(slots=True)
class VideoExchangeBudget:
    """Charge the rendered prefix and each retained replay once, not every resend of the same items."""

    used_bytes: int = 0
    audio_bytes: int = 0
    full: bool = False

    @property
    def remaining(self) -> int:
        """Leave space for diagnostics for both the current and grace batches."""
        return _MAX_EXCHANGE_BYTES - self.used_bytes - _GRACE_RESERVE

    def accept(self, item: object) -> bool:
        """Reserve room atomically using lengths, without encoding or copying media strings."""
        size = audio = 0
        pending = [("", item)]
        while pending:
            key, value = pending.pop()
            size += len(key) + 4
            if isinstance(value, dict):
                pending.extend(value.items())
            elif isinstance(value, list):
                pending.extend(("", part) for part in value)
            elif isinstance(value, str):
                size += len(value) if value.isascii() else 4 * len(value)
                if key in {"image_url", "audio_url"} and value.startswith("data:"):
                    comma = value.find(",", 0, 256)
                    decoded = len(value)
                    if comma >= 7 and value.startswith(";base64", comma - 7):
                        payload = len(value) - comma - 1
                        decoded = max(0, payload * 3 // 4 - value.endswith("=") - value.endswith("=="))
                    if (len(value) if key == "audio_url" else decoded) > _MAX_INLINE_PART_BYTES:
                        return False
                    if key == "audio_url":
                        audio += decoded
        # The local limit also implies the upstream aggregate inline-URL limit (<512 MiB).
        if self.used_bytes + size > _MAX_EXCHANGE_BYTES or self.audio_bytes + audio > _MAX_DECODED_AUDIO_BYTES:
            return False
        self.used_bytes += size
        self.audio_bytes += audio
        return True


def is_client_video_item(item: Mapping[str, Any]) -> bool:
    """Distinguish locally executed video calls and outputs from hosted file-ID reads."""
    return item.get("type") in (*_CALLS, *_OUTPUTS) and (
        item.get("execution") == "client"
        or "video_id" in item
        or (item.get("execution") is None and "file_id" not in item)
    )


def _file_stamp(info: os.stat_result) -> tuple[int, ...] | None:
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
                if _file_stamp(os.fstat(fd)) != self.stamp:
                    return b""
                size = self.stamp[2]
                data = handle.read(size + 1)
                if len(data) == size and _file_stamp(os.fstat(fd)) == self.stamp:
                    return data
        except (OSError, ValueError):
            pass
        return b""


def video_ref(message_index: int, slot: int) -> str:
    """Name a media slot for this request only."""
    return f"vid_{message_index}_{slot}"


def video_sources(history: Sequence[Message]) -> dict[str, VideoSource]:
    """Assign opaque, request-local names to available user media slots without reading the files."""
    sources: dict[str, VideoSource] = {}
    for index, message in enumerate(history):
        if message.role != "user":
            continue
        for slot, video in enumerate(message.videos or ()):
            stamp = None
            if video.filepath is not None:
                try:
                    stamp = _file_stamp(Path(video.filepath).stat(follow_symlinks=False))
                except (OSError, ValueError):
                    continue
            if stamp is not None or (video.content and len(video.content) <= RETAINED_MEDIA_MAX_BYTES):
                sources[video_ref(index, slot)] = VideoSource(video, stamp)
    return sources


def client_video_protocol_error(
    provider: str,
    message: str = "The provider returned an invalid client video batch.",
) -> ProviderError:
    """Mark a local terminal error without any provider echo or reroute candidate."""
    return ProviderError(message, provider=provider, code=CLIENT_VIDEO_PROTOCOL_ERROR)


def _local_call(item: dict[str, Any]) -> bool:
    return item.get("type") == "function_call" or (is_client_video_item(item) and item.get("type") in _CALLS)


type _LocalCall = tuple[dict[str, Any], VideoSource | None, VideoRead | None]


def validate_video_batch(  # noqa: C901, PLR0912 - validate the whole batch atomically
    output: list[dict[str, Any]],
    exchange: list[dict[str, Any]],
    sources: dict[str, VideoSource],
    provider: str,
    *,
    completed: bool,
    cut_off: bool,
) -> list[_LocalCall]:
    """Validate local owners and replayable assistant items before any local read or handoff."""
    native = any(map(is_client_video_item, output))
    if native and not completed:
        raise client_video_protocol_error(provider)
    # A terminal function may reissue a deferred call, but a replayed native batch needs distinct wire IDs.
    previous = exchange if native else ()
    item_ids = {item["id"] for item in previous if isinstance(item.get("id"), str)}
    call_ids = {item["call_id"] for item in previous if _local_call(item) and isinstance(item.get("call_id"), str)}
    calls = []
    for item in output:
        kind = item.get("type")
        if not isinstance(kind, str) or (kind in _OUTPUTS and is_client_video_item(item)):
            raise client_video_protocol_error(provider)
        local = (completed or cut_off) and _local_call(item)
        for key, seen in (("id", item_ids), ("call_id", call_ids)) if local else (("id", item_ids),):
            value = item.get(key)
            if value is None and not local:
                continue
            if not isinstance(value, str) or not value.strip() or value in seen:
                raise client_video_protocol_error(provider)
            if key == "call_id" and (len(value) > _MAX_CALL_ID or not value.isascii() or not value.isprintable()):
                raise client_video_protocol_error(provider)
            seen.add(value)
        if not local:
            if kind == "message" and not _valid_message(item):
                raise client_video_protocol_error(provider)
            continue
        if native and len(calls) >= _MAX_BATCH:
            raise client_video_protocol_error(provider, "The model exceeded the client video batch call limit.")
        if kind == "function_call":
            if (
                (
                    completed
                    and (item.get("status") not in (None, "completed") or not isinstance(item.get("arguments"), str))
                )
                or not isinstance(item.get("name"), str)
                or not item["name"].strip()
                or (item.get("namespace") is not None and not isinstance(item["namespace"], str))
            ):
                raise client_video_protocol_error(provider)
            calls.append((item, None, None))
            continue
        ref = item.get("video_id")
        source = sources.get(ref) if isinstance(ref, str) else None
        read = kind == "video_read_call"
        if (
            source is None
            or "file_id" in item
            or (
                (item.get("status") != "completed" or item.get("execution", "client") != "client")
                if read
                else item.get("status") is not None or item.get("execution") != "client"
            )
        ):
            raise client_video_protocol_error(provider)
        try:
            options = (
                VideoRead.model_validate({key: item[key] for key in VideoRead.model_fields if key in item})
                if read
                else None
            )
        except ValidationError:
            raise client_video_protocol_error(provider) from None
        calls.append((item, source, options))
    return calls if native else []


def _valid_message(item: dict[str, Any]) -> bool:
    content = item.get("content")
    return (
        item.get("role") == "assistant"
        and isinstance(content, list)
        and all(
            isinstance(part, dict)
            and (
                (part.get("type") == "output_text" and isinstance(part.get("text"), str))
                or (part.get("type") == "refusal" and isinstance(part.get("refusal"), str))
            )
            for part in content
        )
    )


async def answer_video_batch(
    calls: list[_LocalCall],
    budget: VideoReadBudget,
    exchange: VideoExchangeBudget,
    provider: str,
) -> list[dict[str, Any]]:
    """Pair the complete mixed batch in wire order, never executing its ordinary functions."""
    if budget.exhausted or exchange.full:
        raise client_video_protocol_error(provider, "The model did not finish within the client video budget.")
    results = []
    for item, source, options in calls:
        result = {"call_id": item["call_id"]}
        if source is None:
            result.update(type="function_call_output", output=_DEFERRED)
        else:
            result.update(type=f"{item['type']}_output", execution="client")
            if options is not None:
                result["status"] = "completed"
            if budget.calls >= _MAX_CALLS:
                budget.exhausted = True
                result["output"] = _EXHAUSTED
            elif exchange.remaining < _MIN_VIDEO_RESULT_BYTES:
                exchange.full = True
                result["output"] = "The private video exchange has no room for another read."
            else:
                budget.calls += 1
                result["output"] = await _read_source(source, options, exchange.remaining)
        if not exchange.accept(result):
            # The decoded-audio cap (including siblings) may be tighter than the decoder response cap.
            result["output"] = _DIAGNOSTICS["limits"]
            if not exchange.accept(result):
                raise client_video_protocol_error(provider, "The client video exchange exceeds the local limits.")
        results.append(result)
    return results


def echoes_video_sample(exposed: str, exchange: list[dict[str, Any]]) -> bool:
    """Check serialized text and tool calls for verbatim private frame or audio samples."""
    for item in exchange:
        if item.get("type") != "video_read_call_output" or not isinstance(media := item.get("output"), dict):
            continue
        urls = [frame["image_url"] for frame in media.get("frames", ())]
        if "audio" in media:
            urls.append(media["audio"]["audio_url"])
        if any(len(url) - (start := url.index(",") + 1) <= len(exposed) and url[start:] in exposed for url in urls):
            return True
    return False
