"""Shared message projections for history serialization, estimation, and replay: text, media, and narrowed tool calls."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

from mindroom.llm.media import VIEWED_IMAGE_ID_PREFIX
from mindroom.llm.messages import PRUNED_MEDIA_FOLLOW_UP_TEXT, is_media_follow_up, stable_serialize

if TYPE_CHECKING:
    from collections.abc import Sequence

    from mindroom.llm.media import Audio, File, Image, Video
    from mindroom.llm.messages import Message

__all__ = [
    "has_in_turn_fallback",
    "media_payload_snapshot",
    "message_media_entries",
    "pending_provider_continuation",
    "project_history_media_for_replay",
    "prune_in_turn_tool_images",
    "render_message_content",
    "with_tool_calls",
]


def has_in_turn_fallback(messages: Sequence[Message]) -> bool:
    """Return whether a fallback model already answered inside the current turn."""
    return any(
        not message.from_history and message.role == "assistant" and message.meta.fallback_model is not None
        for message in messages
    )


@dataclass(frozen=True)
class _ImageBudget:
    """Prune to the target once either trigger is exceeded."""

    trigger_count: int
    trigger_bytes: int
    target_count: int
    target_bytes: int


_MIB = 1024 * 1024
_HISTORY_VIEWED_IMAGE_BUDGET = _ImageBudget(8, 10 * _MIB, 4, 5 * _MIB)
_IN_TURN_VIEWED_IMAGE_BUDGET = _ImageBudget(12, 15 * _MIB, 4, 10 * _MIB)

# Cached steps take ~0.25 s longer per MB sent. Two 4 MiB screenshot groups use ~11.2 MB after base64,
# leaving ~4.8 MB of Bedrock/OpenRouter's BEDROCK_MAX_INLINE_MEDIA_BYTES for attached and viewed images.
_TRANSIENT_IMAGE_BUDGET = _ImageBudget(30, 4 * _MIB, 2, _MIB)

_VIEWED_IMAGE_REOPEN_HINT = (
    "Reopen the original workspace path with view_file, or an authorized attachment ID "
    'with attachment(action="get", attachment_id=..., view=True).'
)


def message_media_entries(message: Message) -> tuple[tuple[str, Sequence[Image | Audio | Video | File] | None], ...]:
    """Return the message's media fields in stable order."""
    return (
        ("images", message.images),
        ("audio", message.audio),
        ("videos", message.videos),
        ("files", message.files),
    )


def media_payload_snapshot(media: Sequence[Image | Audio | Video | File]) -> list[dict[str, Any]]:
    """Serialize media metadata without embedding the binary content."""
    return [item.to_dict(include_content=False) for item in media]


def _retained_replay_images(messages: Sequence[Message]) -> set[tuple[int, int]]:
    """Fold both budgets oldest to newest so extending history cannot bring back a dropped image."""
    viewed: list[tuple[int, int, int, bool]] = []
    transient: list[tuple[int, int, int, bool]] = []
    for message_index, message in enumerate(messages):
        tool_media = is_media_follow_up(message)
        for image_index, image in enumerate(message.images or ()):
            if not image.content:
                continue
            if _is_viewed_image(image):
                entries, budget = viewed, _HISTORY_VIEWED_IMAGE_BUDGET
            elif tool_media:
                entries, budget = transient, _TRANSIENT_IMAGE_BUDGET
            else:
                continue
            entries.append((message_index, image_index, len(image.content), True))
            if dropped := _select_images_to_drop(entries, budget):
                entries[:] = [entry for entry in entries if entry[:2] not in dropped]
    return {
        (message_index, image_index) for entries in (viewed, transient) for message_index, image_index, _, _ in entries
    }


def project_history_media_for_replay(messages: Sequence[Message]) -> list[Message]:
    """Replay batch-pruned tool images with omission notices, without changing stored runs.

    Only retained images replay with bytes; audio carries metadata for an omission note, and video and files replay
    as text.
    """
    retained = _retained_replay_images(messages)
    projected: list[Message] = []
    for message_index, message in enumerate(messages):
        if not (message.images or message.videos or message.files):
            projected.append(message)
            continue
        images = message.images or ()
        kept = [image for image_index, image in enumerate(images) if (message_index, image_index) in retained]
        omitted_viewed = sum(_is_viewed_image(image) for image in images) - sum(
            _is_viewed_image(image) for image in kept
        )
        omitted_transient = len(images) - len(kept) - omitted_viewed if is_media_follow_up(message) else 0
        copy = replace(message, images=kept or None, videos=None, files=None)
        if omitted_viewed or omitted_transient:
            content = render_message_content(message)
            if omitted_transient:
                content = _content_after_tool_image_drop(content, omitted_transient, has_media=bool(kept or copy.audio))
            if omitted_viewed:
                content = _content_with_viewed_image_omission(content, omitted_viewed)
            copy = replace(copy, content=content, compressed_content=None)
        projected.append(copy)
    return projected


def _is_viewed_image(image: Image) -> bool:
    """Return whether an image is a viewed one ``image_result`` attached."""
    return image.id.startswith(VIEWED_IMAGE_ID_PREFIX)


def _content_with_viewed_image_omission(content: str, omitted: int) -> str:
    """Append the notice that ``omitted`` viewed images do not replay."""
    noun = "image" if omitted == 1 else "images"
    budget = _HISTORY_VIEWED_IMAGE_BUDGET
    notice = (
        f"[{omitted} historical viewed {noun} omitted from replay to keep history within the "
        f"{budget.target_count}-image, {budget.target_bytes // _MIB} MiB limit. {_VIEWED_IMAGE_REOPEN_HINT}]"
    )
    return f"{content}\n\n{notice}" if content else notice


def _in_turn_viewed_omission_notice(omitted: int) -> str:
    """Return the notice appended when in-turn pruning drops ``omitted`` viewed images."""
    noun = "image" if omitted == 1 else "images"
    budget = _IN_TURN_VIEWED_IMAGE_BUDGET
    return (
        f"[{omitted} earlier viewed {noun} omitted to keep context within the "
        f"{budget.target_count}-image, {budget.target_bytes // _MIB} MiB limit. "
        f"{_VIEWED_IMAGE_REOPEN_HINT}]"
    )


def _select_images_to_drop(
    entries: Sequence[tuple[int, int, int, bool]],
    budget: _ImageBudget,
    *,
    trigger_scale: int = 1,
) -> set[tuple[int, int]]:
    """Return ``(message, image)`` indexes of oldest seen entries to drop when totals exceed the trigger."""
    total_count = len(entries)
    total_bytes = sum(size for _, _, size, _ in entries)
    if total_count <= budget.trigger_count * trigger_scale and total_bytes <= budget.trigger_bytes * trigger_scale:
        return set()
    dropped: set[tuple[int, int]] = set()
    for message_index, image_index, size, seen in entries:
        if (total_count <= budget.target_count and total_bytes <= budget.target_bytes) or total_count <= 1:
            break
        if not seen:
            continue
        dropped.add((message_index, image_index))
        total_count -= 1
        total_bytes -= size
    return dropped


def _content_after_tool_image_drop(content: str, omitted: int, *, has_media: bool) -> str:
    """Use the same tool-image omission text in the turn and on replay."""
    if not has_media:
        _, separator, notes = content.partition("\n\n")
        return f"{PRUNED_MEDIA_FOLLOW_UP_TEXT}{separator}{notes}"
    if not omitted:
        return content
    noun = "image" if omitted == 1 else "images"
    return f"{content}\n\n[{omitted} earlier tool {noun} omitted to keep context bounded.]"


def _prune_follow_up_message(message: Message, message_index: int, dropped: set[tuple[int, int]]) -> Message:
    """Return a copy of ``message`` with ``dropped`` images removed and its omission text updated."""
    kept: list[Image] = []
    dropped_transient = 0
    dropped_viewed = 0
    for image_index, image in enumerate(message.images or ()):
        if (message_index, image_index) in dropped:
            if _is_viewed_image(image):
                dropped_viewed += 1
            else:
                dropped_transient += 1
        else:
            kept.append(image)
    content = _content_after_tool_image_drop(
        message.content if isinstance(message.content, str) else "",
        dropped_transient,
        has_media=bool(kept or message.audio or message.videos or message.files),
    )
    if dropped_viewed:
        content = f"{content}\n\n{_in_turn_viewed_omission_notice(dropped_viewed)}"
    return replace(message, images=kept or None, content=content)


def pending_provider_continuation(messages: Sequence[Message]) -> bool:
    """Protect the sent prefix only until the next assistant turn supersedes its pending results."""
    latest = next((message for message in reversed(messages) if message.role == "assistant"), None)
    return latest is not None and latest.provider_continuation_pending


def prune_in_turn_tool_images(messages: list[Message]) -> bool:
    """Batch-prune older seen in-turn tool images in place using two-tier hysteresis.

    Only non-history media follow-up messages with images are eligible. Images after the latest assistant message
    count toward totals so oversized batches still trigger pruning of older seen images, but are never dropped.
    Replaces pruned slots with ``dataclasses.replace`` copies, preserving ids, timestamps, and ordinals.

    Native results get one chance at delivery before pruning. After delivery, relax discretionary pruning for the
    live chain, but keep a hard bound and let compaction independently act on the real context size.
    """
    last_assistant = max((index for index, message in enumerate(messages) if message.role == "assistant"), default=-1)
    exchange = messages[last_assistant]._provider_exchange if last_assistant >= 0 else None
    if exchange is not None and exchange.pending:
        return False
    # Allow one normal window for already-sent images and one for the new batch, not two per inference.
    # The limits are cumulative across the whole turn; crossing either triggers ordinary pruning to target.
    trigger_scale = 2 if exchange is not None and exchange.retains_prefix else 1
    transient: list[tuple[int, int, int, bool]] = []
    viewed: list[tuple[int, int, int, bool]] = []
    for message_index, message in enumerate(messages):
        if message.from_history or not is_media_follow_up(message) or not message.images:
            continue
        seen = message_index < last_assistant
        for image_index, image in enumerate(message.images):
            size = len(image.content) if image.content else 0
            (viewed if _is_viewed_image(image) else transient).append((message_index, image_index, size, seen))
    dropped = _select_images_to_drop(transient, _TRANSIENT_IMAGE_BUDGET, trigger_scale=trigger_scale) | (
        _select_images_to_drop(viewed, _IN_TURN_VIEWED_IMAGE_BUDGET, trigger_scale=trigger_scale)
    )
    if not dropped:
        return False
    for message_index in sorted({index for index, _ in dropped}):
        messages[message_index] = _prune_follow_up_message(messages[message_index], message_index, dropped)
    return True


def render_message_content(message: Message) -> str:
    """Render one replayable string form of a message body: a legacy row's compressed copy, if any, else the content.

    The copy is legacy data (``Message.compressed_content``); no provider is sent it.
    """
    content = message.compressed_content if message.compressed_content is not None else message.content
    if isinstance(content, str):
        return content
    if content is None:
        return ""
    return "\n".join(stable_serialize(part) for part in content)


def with_tool_calls(message: Message, calls: list[dict[str, Any]]) -> Message | None:
    """Return a copy of an assistant ``message`` holding only ``calls``, or None when it then has no call and no content.

    A message left with nothing would replay as an empty assistant turn that takes a message slot, so every step that
    narrows a message's calls, the legacy repair and the tool-call window, drops it instead. A message that keeps its
    content ends without calls as None, the shape of a message that never had any.
    """
    if not calls and not message.content:
        return None
    return replace(message, tool_calls=calls or None)
