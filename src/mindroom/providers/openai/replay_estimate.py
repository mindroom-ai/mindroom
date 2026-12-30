# Adapted from Agno (https://github.com/agno-agi/agno), Copyright 2025-2026 Agno Inc., Apache License 2.0; modified by MindRoom.
"""Size a Responses request as the model context its body gives the model.

A typed ``input_image`` block counts by the visual patches OpenAI bills for it, read from the image header when the
bytes are inline, never by its encoded transport bytes. Encrypted reasoning counts by the reasoning tokens its response
reported, never by its ciphertext.
"""

from __future__ import annotations

import base64
import math
from typing import TYPE_CHECKING, Any

from mindroom.llm.media import image_header_dimensions
from mindroom.providers.model_families import parse_openai_gpt_version
from mindroom.providers.openai.response_replay import recorded_output
from mindroom.providers.openai.responses_replay_plan import VideoExchange
from mindroom.token_counting.counts import opaque_tokens

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from mindroom.llm.messages import Message
    from mindroom.token_counting.requests import RequestParts

__all__ = ["responses_body_parts", "responses_visual_patch_version"]

# Header bytes read from an inline image; longer metadata before the frame falls back to the patch ceiling.
_HEADER_SCAN_BYTES = 64 * 1024
_FIRST_PATCH_VERSION = (5, 4)


def responses_visual_patch_version(model_id: str) -> tuple[int, int] | None:
    """Return the model version when it has a known visual patch budget."""
    version = parse_openai_gpt_version(model_id)
    return version if version is not None and version >= _FIRST_PATCH_VERSION else None


def responses_body_parts(
    body: Mapping[str, Any],
    messages: Sequence[Message],
    parts: RequestParts,
    *,
    patch_version: tuple[int, int] | None,
    chained: bool,
    static: bool,
) -> None:
    """Add what a Responses body built as an explicit replay of ``messages`` gives its model to ``parts``.

    The input items count serialized without their ciphertext: an encrypted reasoning item counts the reasoning tokens
    its answer reported, a checkpoint's ciphertext a quarter token per character, and an image its visual patches on
    a model priced by them. A request that ``chained`` continues a stored response whose reasoning the provider keeps,
    so each of this run's answers whose reasoning the replay does not send counts its reported reasoning tokens.
    With ``static`` the instructions and the tool definitions the request bills count too; a deferred tool counts
    once a tool search loads it, inside that search's output.
    """
    items = list(body.get("input") or [])
    ciphertext = sum(
        len(str(item.get("encrypted_content") or ""))
        for item in items
        if isinstance(item, dict) and item.get("type") == "compaction"
    )
    parts.cost(opaque_tokens(ciphertext))
    formatted = [_without_video_transport(_without_ciphertext(item), parts, patch_version) for item in items]
    if patch_version is not None:
        formatted, image_tokens = _without_image_transport(formatted, patch_version)
        parts.cost(image_tokens)
    parts.value(formatted)
    replayed = _replayed_reasoning_ids(items)
    for message in messages:
        if message.role != "assistant":
            continue
        if replayed & _reasoning_ids(message) or (chained and not message.from_history):
            parts.cost(message.metrics.tokens.reasoning_tokens)
    if static:
        if isinstance(instructions := body.get("instructions"), str):
            parts.text(instructions)
        parts.value([tool for tool in body.get("tools") or () if not tool.get("defer_loading")])


def _replayed_reasoning_ids(items: Sequence[Any]) -> set[object]:
    return {
        item["id"]
        for item in items
        if isinstance(item, dict)
        and item.get("type") == "reasoning"
        and item.get("encrypted_content")
        and item.get("id")
    }


def _without_image_transport(items: list[Any], version: tuple[int, int]) -> tuple[list[Any], int]:
    """Return the items without image transport fields, and the visual patches their images cost."""
    projected_items: list[Any] = []
    image_tokens = 0
    for item in items:
        projected = dict(item) if isinstance(item, dict) else item
        for field_name in ("content", "output"):
            content = item.get(field_name) if isinstance(item, dict) else None
            if not isinstance(content, list):
                continue
            blocks: list[Any] = []
            for block in content:
                if isinstance(block, dict) and block.get("type") == "input_image":
                    image_tokens += _image_tokens(block, version)
                    blocks.append({key: value for key, value in block.items() if key not in {"image_url", "file_id"}})
                else:
                    blocks.append(block)
            projected[field_name] = blocks
        projected_items.append(projected)
    return projected_items, image_tokens


def _without_video_transport(item: Any, parts: RequestParts, version: tuple[int, int] | None) -> Any:  # noqa: ANN401
    """Estimate sampled video as visual patches and PCM duration, never as text transport bytes."""
    if not isinstance(item, dict) or item.get("type") != "video_read_call_output":
        return item
    if not isinstance(output := item.get("output"), dict):
        return item
    frames = output.get("frames") or []
    cost = sum(_image_tokens(frame, version or (6, 0)) for frame in frames)
    if isinstance(audio := output.get("audio"), dict) and isinstance(url := audio.get("audio_url"), str):
        # 24 kHz mono 16-bit WAV, approximately 20 audio tokens/s; account for base64 expansion.
        cost += math.ceil(len(url) / 3200)
    parts.cost(cost)
    return {**item, "output": {"frame_count": len(frames), "audio": isinstance(audio, dict)}}


def _without_ciphertext(item: Any) -> Any:  # noqa: ANN401
    """Drop the ciphertext of encrypted reasoning and of a checkpoint, which its length does not measure."""
    if isinstance(item, dict) and "encrypted_content" in item:
        return {key: value for key, value in item.items() if key != "encrypted_content"}
    return item


def _reasoning_ids(message: Message) -> set[object]:
    """Return the ids of the reasoning items in a stored answer's ordered output, the only reasoning replay sends."""
    frame = message._provider_exchange
    output = frame.output if isinstance(frame, VideoExchange) else recorded_output(message)
    return {item.get("id") for item in output or () if item.get("type") == "reasoning"}


def _image_tokens(block: dict[str, Any], version: tuple[int, int]) -> int:
    """Estimate one image's visual patches; unknown dimensions use the model and detail ceiling.

    Current patch-model sizing: https://developers.openai.com/api/docs/guides/images-vision
    """
    detail = block.get("detail", "auto")
    recent = version >= (5, 6)
    if detail == "auto":
        detail = "high" if version == (5, 4) else "original"
    max_dimension, patch_limit = 65_535, 30_000
    if detail == "low":
        max_dimension, patch_limit = (2048, 6144) if version == (5, 4) else (512, 256)
    elif detail == "high":
        max_dimension, patch_limit = (65_535 if version >= (6, 0) else 2048), 2500
    elif not recent:
        max_dimension, patch_limit = 6000, 10_000

    dimensions = _embedded_image_dimensions(block.get("image_url"))
    if dimensions is None:
        return math.ceil(patch_limit * 1.2)
    width, height = dimensions
    scale = min(1, max_dimension / max(width, height))
    patches = math.ceil(math.ceil(width * scale) / 32) * math.ceil(math.ceil(height * scale) / 32)
    # The resize budget is a conservative upper bound; exact resized coverage can be slightly smaller. Original
    # detail on recent models is not resized to the 30,000-patch rejection limit, so oversized input stays visible.
    if not (recent and detail == "original"):
        patches = min(patches, patch_limit)
    return math.ceil(patches * 1.2)


def _embedded_image_dimensions(source: object) -> tuple[int, int] | None:
    """Read a known image header from a base64 data URL, with no URL fetch or pixel decoding."""
    if not isinstance(source, str) or not source.startswith("data:image/") or ";base64," not in source:
        return None
    try:
        offset = source.index(",") + 1
        data = base64.b64decode(source[offset : offset + _HEADER_SCAN_BYTES], validate=True)
    except (ValueError, TypeError):
        return None
    return image_header_dimensions(data)
