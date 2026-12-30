"""The Responses client video protocol: offer only authorized sources and answer bounded, completed calls."""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import stat
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from pydantic import ValidationError

from mindroom.llm.errors import CLIENT_VIDEO_PROTOCOL_ERROR, ProviderError
from mindroom.llm.image_encoding import MAX_IMAGE_SOURCE_BYTES
from mindroom.llm.runs import VideoBudget
from mindroom.providers.openai.client_video import (
    MAX_VIDEO_RESULT_BYTES,
    MIN_VIDEO_RESULT_BYTES,
    VideoRead,
    read_video,
)

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from mindroom.llm.media import Video
    from mindroom.llm.messages import Message
    from mindroom.providers.openai.client_video import VideoResult
    from mindroom.providers.openai.responses_replay_plan import VideoExchange

__all__ = [
    "VIDEO_CALL_TYPES",
    "VIDEO_TOOL",
    "VideoSource",
    "answer_video_calls",
    "awaits_local_result",
    "client_video_protocol_error",
    "is_client_video_item",
    "is_video_call",
    "video_sources",
]

VIDEO_TOOL = {"type": "video_read", "execution": "client"}
VIDEO_CALL_TYPES = frozenset({"video_metadata_call", "video_read_call"})
_MAX_CALLS = 8
# One metadata call and one read per work slot may arrive in the same response.
_MAX_BATCH_CALLS = 2 * _MAX_CALLS


def is_video_call(item: Mapping[str, Any]) -> bool:
    """Identify a video call, independently of whether its protocol fields are valid."""
    return isinstance(kind := item.get("type"), str) and kind in VIDEO_CALL_TYPES


def awaits_local_result(item: Mapping[str, Any]) -> bool:
    """Whether this output item owns a locally produced function or client video result."""
    return item.get("type") == "function_call" or is_video_call(item)


def is_client_video_item(item: Mapping[str, Any]) -> bool:
    """Identify items that need their active source and paired client output, not hosted file-ID reads."""
    kind = item.get("type")
    return (
        isinstance(kind, str)
        and kind.removesuffix("_output") in VIDEO_CALL_TYPES
        and (item.get("execution") == "client" or (item.get("execution") is None and "file_id" not in item))
    )


def _file_stamp(info: os.stat_result) -> tuple[int, ...] | None:
    if stat.S_ISREG(info.st_mode) and 0 < info.st_size <= MAX_IMAGE_SOURCE_BYTES:
        return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns
    return None


@dataclass(frozen=True, slots=True)
class VideoSource:
    """A reference minted for a user media slot, not for a locator the provider can supply."""

    message_index: int
    slot: int
    video: Video
    stamp: bytes | tuple[int, ...]

    def read(self) -> bytes:
        """Read a retained file only if it is still the admitted regular file; never open a URL."""
        if self.video.content is not None:
            return self.video.content
        if self.video.filepath is None or not hasattr(os, "O_NOFOLLOW"):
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


def _source_stamp(video: Video) -> bytes | tuple[int, ...] | None:
    if video.content is not None and 0 < len(video.content) <= MAX_IMAGE_SOURCE_BYTES:
        return hashlib.sha256(video.content).digest()
    if video.filepath is not None:
        try:
            return _file_stamp(Path(video.filepath).stat(follow_symlinks=False))
        except (OSError, ValueError):
            return None
    return None


def video_sources(history: Sequence[Message]) -> dict[str, VideoSource]:
    """Collect available sources across the effective prefix and suffix, without opening or decoding files."""
    sources: dict[str, VideoSource] = {}
    owners: dict[tuple[str, str], tuple[int, bytes | tuple[int, ...] | None]] = {}
    ambiguous: set[tuple[str, str]] = set()
    for index, message in enumerate(history):
        if message.role != "user":
            continue
        occurrences: Counter[str] = Counter()
        for slot, video in enumerate(message.videos or ()):
            key = message.id, video.id
            stamp = _source_stamp(video)
            if owners.setdefault(key, (index, stamp)) != (index, stamp):
                ambiguous.add(key)
            # Multiple reads of identical bytes are valid; removing a different ID must not rename them.
            if stamp is not None:
                identity = json.dumps((*key, occurrences[video.id]), separators=(",", ":"))
                ref = "vid_" + hashlib.sha256(identity.encode()).hexdigest()[:32]
                sources[ref] = VideoSource(index, slot, video, stamp)
            occurrences[video.id] += 1
    return {
        ref: source
        for ref, source in sources.items()
        if (history[source.message_index].id, source.video.id) not in ambiguous
    }


def client_video_protocol_error(
    provider: str,
    message: str = "The provider returned an invalid client video call.",
) -> ProviderError:
    """Mark a local terminal error, not a media fallback or a reroute candidate."""
    return ProviderError(message, provider=provider, code=CLIENT_VIDEO_PROTOCOL_ERROR)


def _validated_calls(
    output: Sequence[dict[str, Any]],
    earlier: Sequence[VideoExchange],
    *,
    provider: str,
) -> list[dict[str, Any]]:
    calls = [item for item in output if is_video_call(item)]
    if len(calls) > _MAX_BATCH_CALLS:
        raise client_video_protocol_error(provider, "The model exceeded the client video call limit for one batch.")
    if not calls:
        return []
    ids = {item["id"] for frame in earlier for item in frame.output if is_video_call(item)}
    call_ids = {result["call_id"] for frame in earlier for result in frame.results}
    for item in output:
        item_id, call_id = item.get("id"), item.get("call_id")
        kind = item.get("type")
        if is_video_call(item) and not (
            isinstance(item_id, str)
            and item_id.strip()
            and isinstance(call_id, str)
            and call_id.strip()
            and "file_id" not in item
            and (
                (kind == "video_metadata_call" and item.get("execution") == "client" and "status" not in item)
                or (
                    kind == "video_read_call"
                    and item.get("execution", "client") == "client"
                    and item.get("status") == "completed"
                )
            )
        ):
            raise client_video_protocol_error(provider)
        # Server call/output pairs share a call ID but retain distinct output item IDs.
        local_call_id = call_id if awaits_local_result(item) else None
        for value, seen in ((item_id, ids), (local_call_id, call_ids)):
            if isinstance(value, str):
                if value in seen:
                    raise client_video_protocol_error(provider)
                seen.add(value)
    return calls


async def _answer_video_call(call: dict[str, Any], sources: dict[str, VideoSource], remaining: int) -> VideoResult:
    try:
        options = (
            VideoRead.model_validate({key: call[key] for key in VideoRead.model_fields if key in call})
            if call["type"] == "video_read_call"
            else None
        )
    except ValidationError:
        return "Specify valid timestamps, modalities and frame options."
    video_id = call.get("video_id")
    source = sources.get(video_id) if isinstance(video_id, str) else None
    if source is None:
        return "This video reference is not available in the request."
    if remaining < MIN_VIDEO_RESULT_BYTES:
        return "The turn's video result byte budget is exhausted. This call was not read."
    if source_bytes := await asyncio.to_thread(source.read):
        return await read_video(source_bytes, options, limit=remaining)
    return "This video source is no longer available."


async def answer_video_calls(
    output: list[dict[str, Any]],
    sources: dict[str, VideoSource],
    earlier: Sequence[VideoExchange],
    *,
    budget: VideoBudget | None,
    provider: str,
) -> tuple[list[dict[str, Any]], int]:
    """Answer one completed output in order, validating the entire batch before reading a source."""
    calls = _validated_calls(output, earlier, provider=provider)
    if (calls and not sources) or any(
        item.get("type") in ("video_metadata_call_output", "video_read_call_output") for item in output
    ):
        raise client_video_protocol_error(provider)
    if not calls:
        return [], 0
    if budget is None:
        # A standalone grace batch pairs every call; only its prior replayable results can record this in memory.
        answered = sum(len(frame.results) for frame in earlier)
        budget = VideoBudget(
            calls=min(answered, _MAX_CALLS),
            result_bytes=sum(frame.result_bytes for frame in earlier),
            overflowed=answered > _MAX_CALLS,
        )
    admitted = min(len(calls), max(0, _MAX_CALLS - budget.calls))
    if admitted < len(calls):
        if budget.overflowed:
            raise client_video_protocol_error(
                provider,
                "The model repeated a call after the turn's client video call limit was reported.",
            )
        budget.overflowed = True
    budget.calls += admitted
    results = []
    before = budget.result_bytes
    for index, call in enumerate(calls):
        value = (
            await _answer_video_call(call, sources, MAX_VIDEO_RESULT_BYTES - budget.result_bytes)
            if index < admitted
            else "The turn's client video call limit is exhausted. This call was not read."
        )
        if not isinstance(value, str):
            budget.result_bytes += len(json.dumps(value, separators=(",", ":")))
        read = call["type"] == "video_read_call"
        if read:
            call.setdefault("execution", "client")
        results.append(
            {
                "type": f"{call['type']}_output",
                "execution": "client",
                "call_id": call["call_id"],
                "output": value,
                **({"status": "completed"} if read else {}),
            },
        )
    return results, budget.result_bytes - before
