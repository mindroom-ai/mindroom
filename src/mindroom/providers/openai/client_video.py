"""Validate OpenAI client video calls and bound their private exchange."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from pydantic import ValidationError

from mindroom.attachments import video as video_reader
from mindroom.attachments.video import VideoRead
from mindroom.constants import RETAINED_MEDIA_MAX_BYTES
from mindroom.llm.errors import CLIENT_VIDEO_PROTOCOL_ERROR, ProviderError

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from mindroom.llm.messages import Message
    from mindroom.llm.provider import VideoReadBudget

__all__ = [
    "VIDEO_TOOL",
    "VideoExchangeBudget",
    "answer_video_batch",
    "client_video_protocol_error",
    "echoes_video_sample",
    "is_client_video_item",
    "validate_video_batch",
    "video_ref",
    "video_sources",
]

_MAX_EXCHANGE_BYTES = 96 * 1024**2
_MAX_INLINE_PART_BYTES = 50 * 1024**2
_MAX_DECODED_AUDIO_BYTES = 64 * 1024**2

VIDEO_TOOL = {"type": "video_read", "execution": "client"}
_CALLS = ("video_metadata_call", "video_read_call")
_OUTPUTS = tuple(f"{kind}_output" for kind in _CALLS)
_MAX_CALLS = 64
_MAX_BATCH = 16
_MAX_CALL_ID = 256
_GRACE_RESERVE = 2 * _MAX_BATCH * (2 * _MAX_CALL_ID + video_reader.MIN_VIDEO_RESULT_BYTES)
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


def video_ref(message_index: int, slot: int) -> str:
    """Name a media slot for this request only."""
    return f"vid_{message_index}_{slot}"


def video_sources(history: Sequence[Message]) -> dict[str, video_reader.VideoSource]:
    """Assign opaque, request-local names to available user media slots without reading the files."""
    sources: dict[str, video_reader.VideoSource] = {}
    for index, message in enumerate(history):
        if message.role != "user":
            continue
        for slot, video in enumerate(message.videos or ()):
            stamp = None
            if video.filepath is not None:
                try:
                    stamp = video_reader.video_file_stamp(Path(video.filepath).stat(follow_symlinks=False))
                except (OSError, ValueError):
                    continue
            if stamp is not None or (video.content and len(video.content) <= RETAINED_MEDIA_MAX_BYTES):
                sources[video_ref(index, slot)] = video_reader.VideoSource(video, stamp)
    return sources


def client_video_protocol_error(
    provider: str,
    message: str = "The provider returned an invalid client video batch.",
) -> ProviderError:
    """Mark a local terminal error without any provider echo or reroute candidate."""
    return ProviderError(message, provider=provider, code=CLIENT_VIDEO_PROTOCOL_ERROR)


def _local_call(item: dict[str, Any]) -> bool:
    return item.get("type") == "function_call" or (is_client_video_item(item) and item.get("type") in _CALLS)


type _LocalCall = tuple[dict[str, Any], video_reader.VideoSource | None, VideoRead | None]


def validate_video_batch(  # noqa: C901, PLR0912 - validate the whole batch atomically
    output: list[dict[str, Any]],
    exchange: list[dict[str, Any]],
    sources: dict[str, video_reader.VideoSource],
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
            elif exchange.remaining < video_reader.MIN_VIDEO_RESULT_BYTES:
                exchange.full = True
                result["output"] = "The private video exchange has no room for another read."
            else:
                budget.calls += 1
                result["output"] = await video_reader.read_source(
                    source,
                    options,
                    exchange.remaining,
                    audio_url_limit=_MAX_INLINE_PART_BYTES,
                )
        if not exchange.accept(result):
            # The decoded-audio cap (including siblings) may be tighter than the decoder response cap.
            result["output"] = video_reader.VIDEO_LIMIT_DIAGNOSTIC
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
