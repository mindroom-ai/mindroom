"""Authority and bounded local results for the Responses client video protocol."""

from __future__ import annotations

import asyncio
import json
import os
import stat
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from pydantic import ValidationError

from mindroom.llm.errors import CLIENT_VIDEO_PROTOCOL_ERROR, ProviderError
from mindroom.llm.image_encoding import MAX_IMAGE_SOURCE_BYTES
from mindroom.providers.openai.client_video import MAX_VIDEO_RESULT_BYTES, MIN_VIDEO_RESULT_BYTES, VideoRead, read_video

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from mindroom.llm.media import Video
    from mindroom.llm.messages import Message
    from mindroom.llm.provider import VideoReadBudget

__all__ = [
    "VIDEO_TOOL",
    "VideoSource",
    "answer_video_batch",
    "client_video_protocol_error",
    "is_client_video_item",
    "validate_video_batch",
    "video_sources",
]

VIDEO_TOOL = {"type": "video_read", "execution": "client"}
_CALLS = ("video_metadata_call", "video_read_call")
_OUTPUTS = ("video_metadata_call_output", "video_read_call_output")
_MAX_CALLS = 8
_MAX_BATCH = 16
_MAX_CALL_ID = 256
_GRACE_RESERVE = 2 * _MAX_BATCH * (2 * _MAX_CALL_ID + MIN_VIDEO_RESULT_BYTES)
_DEFERRED = "Deferred, not run; call again separately without any video calls."
_EXHAUSTED = "The turn's client video budget is exhausted. This call was not read."


def is_client_video_item(item: Mapping[str, Any]) -> bool:
    """Distinguish locally executed video calls and outputs from hosted file-ID reads."""
    return item.get("type") in (*_CALLS, *_OUTPUTS) and (
        item.get("execution") == "client"
        or "video_id" in item
        or (item.get("execution") is None and "file_id" not in item)
    )


def _file_stamp(info: os.stat_result) -> tuple[int, ...] | None:
    if stat.S_ISREG(info.st_mode) and 0 < info.st_size <= MAX_IMAGE_SOURCE_BYTES:
        return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns
    return None


@dataclass(frozen=True, slots=True)
class VideoSource:
    """One admitted media slot with a file stamp when its original bytes are on disk."""

    message_index: int
    slot: int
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
                data = handle.read(MAX_IMAGE_SOURCE_BYTES + 1)
                if _file_stamp(os.fstat(fd)) == self.stamp:
                    return data
        except (OSError, ValueError):
            pass
        return b""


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
            if stamp is not None or (video.content and len(video.content) <= MAX_IMAGE_SOURCE_BYTES):
                sources[f"vid_{index}_{slot}"] = VideoSource(index, slot, video, stamp)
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
    replay: list[Any],
    sources: dict[str, VideoSource],
    provider: str,
) -> list[_LocalCall]:
    """Validate local owners and replayable assistant items before any local read or handoff."""
    item_ids = {item["id"] for item in replay if isinstance(item, dict) and isinstance(item.get("id"), str)}
    call_ids = {
        item["call_id"]
        for item in replay
        if isinstance(item, dict) and _local_call(item) and isinstance(item.get("call_id"), str)
    }
    calls = []
    for item in output:
        kind = item.get("type")
        if not isinstance(kind, str) or (kind in _OUTPUTS and is_client_video_item(item)):
            raise client_video_protocol_error(provider)
        local = _local_call(item)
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
        if len(calls) >= _MAX_BATCH:
            raise client_video_protocol_error(provider, "The model exceeded the client video batch call limit.")
        if kind == "function_call":
            if (
                item.get("status") not in (None, "completed")
                or not isinstance(item.get("arguments"), str)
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
    return calls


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
    provider: str,
) -> list[dict[str, Any]]:
    """Pair the complete mixed batch in wire order, never executing its ordinary functions."""
    if budget.exhausted:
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
            # Leave space for the remaining fixed diagnostics in this batch and one grace batch.
            limit = MAX_VIDEO_RESULT_BYTES - budget.result_bytes - _GRACE_RESERVE
            if budget.calls >= _MAX_CALLS or limit < MIN_VIDEO_RESULT_BYTES:
                budget.exhausted = True
                result["output"] = _EXHAUSTED
            else:
                budget.calls += 1
                original = await asyncio.to_thread(source.read)
                result["output"] = (
                    await read_video(original, options, limit=limit)
                    if original
                    else "This video source is no longer available."
                )
        budget.result_bytes += len(json.dumps(result, separators=(",", ":")))
        results.append(result)
    return results
