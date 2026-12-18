"""Typed ingress values and payload metadata used by turn dispatch."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

import nio

from mindroom.attachments.storage import parse_attachment_ids_from_event_source
from mindroom.constants import (
    ORIGINAL_SENDER_KEY,
    SKIP_MENTIONS_KEY,
    VOICE_ATTACHMENT_PLACEHOLDER,
    VOICE_PREFIX,
    VOICE_RAW_AUDIO_FALLBACK_KEY,
    VOICE_TRANSCRIPT_KEY,
)
from mindroom.matrix.media import (
    MatrixMediaDispatchEvent,
    extract_media_caption,
    is_audio_message_event,
    is_file_message_event,
    is_image_message_event,
    is_matrix_media_dispatch_event,
    is_video_message_event,
)
from mindroom.matrix.visible_body import skips_mentions, visible_content_from_content
from mindroom.tool_system.events import body_without_tool_markers

__all__ = [
    "DispatchEvent",
    "DispatchPayloadMetadata",
    "MediaDispatchEvent",
    "PreparedIngress",
    "authored_prompt_for_event",
    "dispatch_prompt_for_event",
    "is_media_dispatch_event",
    "payload_metadata_from_source",
    "prepare_media_ingress",
    "room_level_context_event",
]

# Voice messages are normalized into PreparedIngress before coalescing, so
# this contract only includes routed image/file/video events.
type MediaDispatchEvent = MatrixMediaDispatchEvent
# Raw formatted messages exist only before normalization. Once ingress reaches
# the coalescing boundary, every text-like value is PreparedIngress.
type _TextDispatchEvent = nio.RoomMessageFormatted | PreparedIngress
type DispatchEvent = _TextDispatchEvent | MediaDispatchEvent


@dataclass(frozen=True)
class PreparedIngress:
    """Canonical prepared ingress value: the normalized inbound text dispatch reads.

    The core value (sender/event_id/body/source) is the normalized inbound text
    for dispatch; raw Matrix media events are wrapped at enqueue with their
    caption as body and the protocol object retained on ``raw_event`` for
    attachment registration and media planning. Where the event came from is
    classified once at admission and travels beside it as ``IngressFacts``.
    """

    sender: str
    event_id: str
    body: str
    source: dict[str, Any]
    server_timestamp: int | float | None = None
    # Whether MindRoom wrote this payload itself, as voice it normalized. A managed sender's content is trusted
    # through its facts instead.
    payload_trusted: bool = False
    # Set by the gate when the event queued behind its conversation's running response.
    active_follow_up: bool = False
    turn_dispatch_recovery: bool = False
    raw_event: MediaDispatchEvent | None = None
    # Whom it mentions: ``None`` nobody, ``False`` this agent, ``True`` only other agents or people.
    # A message for another participant never shares a turn with messages for this agent.
    for_another_participant: bool | None = None


def room_level_context_event(event: PreparedIngress) -> PreparedIngress:
    """Return an event view without its Matrix relation, so a turn decided room-level is targeted like a plain message."""
    content = event.source.get("content")
    if not isinstance(content, dict) or "m.relates_to" not in content:
        return event
    stripped_content = dict(content)
    stripped_content.pop("m.relates_to", None)
    return replace(event, source={**event.source, "content": stripped_content})


@dataclass(frozen=True)
class DispatchPayloadMetadata:
    """Payload facts that should not rely on synthetic Matrix event content."""

    attachment_ids: tuple[str, ...] | None = None
    original_sender: str | None = None
    raw_audio_fallback: bool | None = None
    voice_transcript: bool | None = None
    # Visible content of each contributing event, preserving that event's mention semantics.
    mention_sources: tuple[dict[str, object], ...] | None = None


def is_media_dispatch_event(event: DispatchEvent) -> bool:
    """Return whether one dispatch event is image, file, or video media, direct or wrapped."""
    if isinstance(event, PreparedIngress):
        return event.raw_event is not None
    return is_matrix_media_dispatch_event(event)


def dispatch_prompt_for_event(event: DispatchEvent) -> str:
    """Return the prompt text contributed by one dispatch event."""
    if is_audio_message_event(event):
        msg = "Raw audio must be normalized into PreparedIngress before coalescing"
        raise TypeError(msg)
    if is_image_message_event(event):
        return extract_media_caption(event, default="[Attached image]")
    if is_video_message_event(event):
        return extract_media_caption(event, default="[Attached video]")
    if is_file_message_event(event):
        return extract_media_caption(event, default="[Attached file]")
    # A finished MindRoom reply can wake another agent; its tool display markers never reach a prompt.
    content = event.source.get("content") if isinstance(event.source, dict) else None
    return body_without_tool_markers(event.body, content) if isinstance(content, dict) else event.body


def prepare_media_ingress(event: MediaDispatchEvent) -> PreparedIngress:
    """Wrap one raw Matrix media event into its prepared ingress form.

    The body is the caption exactly as ``dispatch_prompt_for_event`` renders it;
    the raw protocol event is retained on ``raw_event`` for attachment
    registration and media planning.
    """
    return PreparedIngress(
        sender=event.sender,
        event_id=event.event_id,
        body=dispatch_prompt_for_event(event),
        source=event.source,
        server_timestamp=event.server_timestamp,
        raw_event=event,
    )


def authored_prompt_for_event(event: PreparedIngress, prompt: str) -> str:
    """Keep source evidence separate from the dispatch prompt's media scaffolding."""
    if event.raw_event is not None:
        return extract_media_caption(event.raw_event, default="")
    content = event.source.get("content")
    if event.payload_trusted and isinstance(content, dict):
        if content.get(VOICE_RAW_AUDIO_FALLBACK_KEY) is True:
            caption = prompt.removeprefix(VOICE_PREFIX)
            return "" if caption == VOICE_ATTACHMENT_PLACEHOLDER else caption
        if content.get(VOICE_TRANSCRIPT_KEY) is True:
            return prompt.removeprefix(VOICE_PREFIX)
    return prompt


def payload_metadata_from_source(
    source: dict[str, Any],
    *,
    trust_internal_metadata: bool,
    media_caption: str | None = None,
) -> DispatchPayloadMetadata:
    """Extract payload metadata from a resolved Matrix event source."""
    content = source.get("content")
    if not isinstance(content, dict):
        return DispatchPayloadMetadata()

    visible_content = visible_content_from_content(content)
    if media_caption is not None:
        visible_content["body"] = media_caption
    if trust_internal_metadata and skips_mentions(content):
        mention_sources: tuple[dict[str, object], ...] = ()
    else:
        visible_content.pop(SKIP_MENTIONS_KEY, None)
        mention_sources = (visible_content,)
    trusted = content if trust_internal_metadata else {}
    original_sender = trusted.get(ORIGINAL_SENDER_KEY)
    return DispatchPayloadMetadata(
        attachment_ids=tuple(parse_attachment_ids_from_event_source(source)) if trust_internal_metadata else (),
        original_sender=original_sender if isinstance(original_sender, str) else None,
        raw_audio_fallback=trusted.get(VOICE_RAW_AUDIO_FALLBACK_KEY) is True,
        voice_transcript=trusted.get(VOICE_TRANSCRIPT_KEY) is True,
        mention_sources=mention_sources,
    )
