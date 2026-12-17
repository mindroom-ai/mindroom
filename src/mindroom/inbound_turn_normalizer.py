"""Own raw input shaping for inbound Matrix turns."""

from __future__ import annotations

import time
from collections.abc import Mapping, Sequence  # noqa: TC003
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from mindroom.attachments.ids import merge_attachment_ids
from mindroom.attachments.media import attachment_records_to_media, resolve_scoped_attachments
from mindroom.attachments.storage import (
    format_attachments_prompt,
    format_voice_transcript_attachment_guidance,
    parent_attachment_refs_in_history,
    parse_attachment_ids_from_thread_history,
    register_matrix_media_attachment,
    register_thread_history_media_attachments,
    resolve_thread_attachment_ids,
)
from mindroom.constants import SOURCE_KIND_KEY
from mindroom.dispatch_handoff import MediaDispatchEvent, PreparedIngress
from mindroom.dispatch_source import VOICE_SOURCE_KIND
from mindroom.hooks.enrichment import render_enrichment_block
from mindroom.hooks.types import EnrichmentItem
from mindroom.logging_config import bound_log_context
from mindroom.matrix.client_visible_messages import resolve_visible_event_source
from mindroom.matrix.image_handler import download_image
from mindroom.matrix.media import (
    AudioMessageEvent,
    FileMessageEvent,
    FileOrVideoMessageEvent,
    is_file_or_video_message_event,
    is_image_message_event,
    is_matrix_media_dispatch_event,
)
from mindroom.matrix.message_content import resolve_event_source_content
from mindroom.matrix.sidecar_content import holds_unresolved_sidecar
from mindroom.matrix.thread_forks import fork_parent_scopes
from mindroom.media_inputs import MediaInputs
from mindroom.runtime_protocols import SupportsClientConfigMemberships  # noqa: TC001
from mindroom.timing import emit_elapsed_timing
from mindroom.voice.handler import prepare_raw_voice_fallback_message, prepare_voice_message

if TYPE_CHECKING:
    from pathlib import Path

    import nio
    import structlog

    from mindroom.constants import RuntimePaths
    from mindroom.llm.media import Image
    from mindroom.matrix.client_visible_messages import ResolvedVisibleMessage

__all__ = [
    "BatchMediaAttachmentRequest",
    "DispatchPayload",
    "DispatchPayloadWithAttachmentsRequest",
    "InboundTurnNormalizer",
    "InboundTurnNormalizerDeps",
    "TextNormalizationRequest",
    "VoiceNormalizationRequest",
]


@dataclass(frozen=True)
class TextNormalizationRequest:
    """One inbound text-like event to normalize."""

    event: nio.RoomMessageFormatted | FileMessageEvent | PreparedIngress


@dataclass(frozen=True)
class VoiceNormalizationRequest:
    """One inbound audio event to normalize into a text dispatch event."""

    room: nio.MatrixRoom
    event: AudioMessageEvent
    thread_id: str | None


@dataclass(frozen=True)
class _VoiceNormalizationResult:
    """Normalized text event for one audio turn."""

    event: PreparedIngress


@dataclass(frozen=True)
class BatchMediaAttachmentRequest:
    """One batch of media events to register for downstream dispatch."""

    room_id: str
    thread_id: str | None
    media_events: list[MediaDispatchEvent]


@dataclass(frozen=True)
class _BatchMediaAttachmentResult:
    """Attachment IDs and fallback images resolved from one media batch."""

    attachment_ids: list[str]
    fallback_images: list[Image] | None = None


@dataclass(frozen=True)
class DispatchPayload:
    """Prompt plus multimodal payload assembled for downstream response generation."""

    prompt: str
    model_prompt: str | None = None
    media: MediaInputs = field(default_factory=MediaInputs)
    attachment_ids: list[str] | None = None


@dataclass(frozen=True)
class DispatchPayloadWithAttachmentsRequest:
    """One payload build request that merges current, thread, and history attachments."""

    room_id: str
    prompt: str
    current_attachment_ids: list[str]
    thread_id: str | None
    media_thread_id: str | None
    thread_history: Sequence[ResolvedVisibleMessage]
    fallback_images: list[Image] | None = None
    trusted_current_attachment_ids: list[str] = field(default_factory=list)
    raw_audio_fallback: bool = False
    voice_transcript: bool = False


@dataclass(frozen=True)
class InboundTurnNormalizerDeps:
    """Explicit collaborators for inbound normalization."""

    runtime: SupportsClientConfigMemberships
    logger: structlog.stdlib.BoundLogger
    storage_path: Path
    runtime_paths: RuntimePaths


@dataclass(frozen=True)
class InboundTurnNormalizer:
    """Turn raw text, voice, sidecar, and media events into canonical turn inputs."""

    deps: InboundTurnNormalizerDeps

    def _client(self) -> nio.AsyncClient:
        client = self.deps.runtime.client
        if client is None:
            msg = "Matrix client is not ready for inbound normalization"
            raise RuntimeError(msg)
        return client

    async def resolve_text_event(self, request: TextNormalizationRequest) -> PreparedIngress:
        """Return one canonical text event for hooks, routing, and command handling."""
        event = request.event
        if isinstance(event, PreparedIngress):
            return event

        resolved_source, body = await resolve_visible_event_source(
            event.source,
            self._client(),
            fallback_body=event.body,
            config=self.deps.runtime.config,
            runtime_paths=self.deps.runtime_paths,
        )
        return PreparedIngress(
            sender=event.sender,
            event_id=event.event_id,
            body=body,
            source=resolved_source,
            server_timestamp=event.server_timestamp if isinstance(event.server_timestamp, int) else None,
        )

    async def prepare_voice_event(self, request: VoiceNormalizationRequest) -> _VoiceNormalizationResult | None:
        """Normalize one audio message into a prepared text event."""
        client = self._client()
        effective_thread_id = request.thread_id
        with bound_log_context(room_id=request.room.room_id, thread_id=effective_thread_id):
            prepared_voice = await prepare_voice_message(
                client,
                self.deps.storage_path,
                request.room,
                request.event,
                self.deps.runtime.config,
                runtime_paths=self.deps.runtime_paths,
                thread_id=effective_thread_id,
                membership_index=self.deps.runtime.agent_reply_memberships,
            )
            if prepared_voice is None:
                return None

            return _VoiceNormalizationResult(
                event=PreparedIngress(
                    sender=request.event.sender,
                    event_id=request.event.event_id,
                    body=prepared_voice.text,
                    source={
                        **prepared_voice.source,
                        "content": {
                            **prepared_voice.source.get("content", {}),
                            SOURCE_KIND_KEY: VOICE_SOURCE_KIND,
                        },
                    },
                    server_timestamp=request.event.server_timestamp,
                    payload_trusted=True,
                ),
            )

    async def prepare_raw_voice_fallback_event(self, request: VoiceNormalizationRequest) -> _VoiceNormalizationResult:
        """Register raw audio and return a prepared fallback event without STT."""
        client = self._client()
        effective_thread_id = request.thread_id
        with bound_log_context(room_id=request.room.room_id, thread_id=effective_thread_id):
            prepared_voice = await prepare_raw_voice_fallback_message(
                client,
                self.deps.storage_path,
                request.room,
                request.event,
                self.deps.runtime.config,
                runtime_paths=self.deps.runtime_paths,
                thread_id=effective_thread_id,
                membership_index=self.deps.runtime.agent_reply_memberships,
            )
            return _VoiceNormalizationResult(
                event=PreparedIngress(
                    sender=request.event.sender,
                    event_id=request.event.event_id,
                    body=prepared_voice.text,
                    source={
                        **prepared_voice.source,
                        "content": {
                            **prepared_voice.source.get("content", {}),
                            SOURCE_KIND_KEY: VOICE_SOURCE_KIND,
                        },
                    },
                    server_timestamp=request.event.server_timestamp
                    if isinstance(request.event.server_timestamp, int)
                    else None,
                    payload_trusted=True,
                ),
            )

    async def long_text_content(self, preview: Mapping[str, Any]) -> Mapping[str, Any]:
        """Return the whole content a long-text preview stands for, or none of it while its file cannot be read."""
        content = (await resolve_event_source_content({"content": dict(preview)}, self._client()))["content"]
        return {} if holds_unresolved_sidecar(content) else content

    async def register_routed_attachment(
        self,
        *,
        room_id: str,
        thread_id: str | None,
        event: nio.RoomMessageFormatted | PreparedIngress | MediaDispatchEvent,
    ) -> str | None:
        """Register a routed media event and return its attachment ID when available."""
        if not is_matrix_media_dispatch_event(event):
            return None
        attachment_record = await register_matrix_media_attachment(
            self._client(),
            self.deps.storage_path,
            room_id=room_id,
            thread_id=thread_id,
            event=event,
        )
        if attachment_record is None:
            self.deps.logger.error(
                "Failed to register routed media attachment",
                event_id=event.event_id,
            )
            return None
        return attachment_record.attachment_id

    async def register_batch_media_attachments(
        self,
        request: BatchMediaAttachmentRequest,
    ) -> _BatchMediaAttachmentResult:
        """Register media attachments for one coalesced batch."""
        started = time.monotonic()
        media_event_count = len(request.media_events)
        image_event_count = 0
        file_or_video_event_count = 0
        attachment_ids: list[str] = []
        fallback_images: list[Image] = []

        def emit_registration_timing(*, outcome: str) -> None:
            emit_elapsed_timing(
                "response_payload.register_batch_media_attachments",
                started,
                room_id=request.room_id,
                thread_id=request.thread_id,
                outcome=outcome,
                media_event_count=media_event_count,
                image_event_count=image_event_count,
                file_or_video_event_count=file_or_video_event_count,
                attachment_count=len(attachment_ids),
                fallback_image_count=len(fallback_images),
            )

        registration_succeeded = False
        try:
            if not request.media_events:
                registration_succeeded = True
                return _BatchMediaAttachmentResult(attachment_ids=[])

            client = self._client()
            for media_event in request.media_events:
                if is_image_message_event(media_event):
                    image_event_count += 1
                    image = await download_image(client, media_event)
                    if image is None:
                        msg = "Failed to download image"
                        raise RuntimeError(msg)
                    attachment_record = await register_matrix_media_attachment(
                        client,
                        self.deps.storage_path,
                        room_id=request.room_id,
                        thread_id=request.thread_id,
                        event=media_event,
                        image_bytes=image.content,
                    )
                    if attachment_record is not None:
                        attachment_ids.append(attachment_record.attachment_id)
                    else:
                        fallback_images.append(image)
                    continue

                file_or_video_event_count += 1
                attachment_record = await register_matrix_media_attachment(
                    client,
                    self.deps.storage_path,
                    room_id=request.room_id,
                    thread_id=request.thread_id,
                    event=self._as_file_or_video_dispatch_event(media_event),
                )
                if attachment_record is None:
                    msg = "Failed to register media attachment"
                    raise RuntimeError(msg)
                attachment_ids.append(attachment_record.attachment_id)

            registration_succeeded = True
            return _BatchMediaAttachmentResult(
                attachment_ids=attachment_ids,
                fallback_images=fallback_images or None,
            )
        finally:
            emit_registration_timing(outcome="success" if registration_succeeded else "failed")

    async def build_dispatch_payload_with_attachments(
        self,
        request: DispatchPayloadWithAttachmentsRequest,
    ) -> DispatchPayload:
        """Build dispatch payload by merging thread/history attachment media."""
        thread_attachment_ids = (
            await resolve_thread_attachment_ids(
                self._client(),
                self.deps.storage_path,
                room_id=request.room_id,
                thread_id=request.thread_id,
                thread_history=request.thread_history,
            )
            if request.thread_id
            else []
        )
        history_attachment_ids = parse_attachment_ids_from_thread_history(request.thread_history)
        # A fork's turn may use the attachments of its parents' messages it shows, registered in those scopes.
        parent_scopes = (
            fork_parent_scopes(request.thread_history, request.media_thread_id, room_id=request.room_id)
            if request.media_thread_id is not None
            else frozenset()
        )
        parent_refs = (
            parent_attachment_refs_in_history(
                request.thread_history,
                room_id=request.room_id,
                parent_scopes=parent_scopes,
            )
            if parent_scopes
            else ()
        )
        history_media_attachment_ids = await register_thread_history_media_attachments(
            self._client(),
            self.deps.storage_path,
            room_id=request.room_id,
            thread_id=request.media_thread_id,
            thread_history=request.thread_history,
            parent_scopes=parent_scopes,
        )
        trusted_current_attachment_ids = merge_attachment_ids(request.trusted_current_attachment_ids)
        attachment_ids = merge_attachment_ids(
            request.current_attachment_ids,
            thread_attachment_ids,
            history_attachment_ids,
            history_media_attachment_ids,
            [attachment_id for _, _, attachment_id in parent_refs],
        )
        scoped_attachment_ids = [
            attachment_id for attachment_id in attachment_ids if attachment_id not in trusted_current_attachment_ids
        ]
        scoped_records = resolve_scoped_attachments(
            self.deps.storage_path,
            scoped_attachment_ids,
            room_id=request.room_id,
            thread_id=request.media_thread_id,
            parent_scopes=parent_scopes,
        )
        if parent_scopes:
            parent_ref_set = frozenset(parent_refs)
            scoped_records = [
                record
                for record in scoped_records
                if (record.room_id == request.room_id and record.thread_id == request.media_thread_id)
                or (
                    record.room_id is not None
                    and record.thread_id is not None
                    and (record.room_id, record.thread_id, record.attachment_id) in parent_ref_set
                )
            ]
        trusted_records = (
            resolve_scoped_attachments(self.deps.storage_path, trusted_current_attachment_ids)
            if trusted_current_attachment_ids
            else []
        )
        trusted_record_ids = {record.attachment_id for record in trusted_records}
        resolved_records = [
            *trusted_records,
            *[record for record in scoped_records if record.attachment_id not in trusted_record_ids],
        ]
        # Media bytes for earlier attachments stay pinned to the thread-history
        # messages that carried them; only current-turn media rides this input.
        current_attachment_id_set = {*trusted_current_attachment_ids, *request.current_attachment_ids}
        current_records = [record for record in resolved_records if record.attachment_id in current_attachment_id_set]
        attachment_audio, attachment_images, attachment_files, attachment_videos = attachment_records_to_media(
            current_records,
        )
        if request.fallback_images:
            attachment_images = [*attachment_images, *request.fallback_images]
        attachment_prompt_blocks = []
        if attachment_listing := format_attachments_prompt(current_records):
            attachment_prompt_blocks.append(
                render_enrichment_block(
                    [EnrichmentItem(key="current_attachments", text=attachment_listing, persist=False)],
                ),
            )
        if request.voice_transcript and not request.raw_audio_fallback:
            attachment_prompt_blocks.append(format_voice_transcript_attachment_guidance(current_records))
        attachment_prompt = "\n\n".join(block for block in attachment_prompt_blocks if block) or None
        resolved_attachment_ids = [record.attachment_id for record in resolved_records]
        return DispatchPayload(
            prompt=request.prompt,
            model_prompt=attachment_prompt,
            media=MediaInputs.from_optional(
                audio=attachment_audio,
                images=attachment_images,
                files=attachment_files,
                videos=attachment_videos,
            ),
            attachment_ids=resolved_attachment_ids or None,
        )

    @staticmethod
    def _as_file_or_video_dispatch_event(
        event: MediaDispatchEvent,
    ) -> FileOrVideoMessageEvent:
        """Narrow a media dispatch event to the file/video subset used for attachment registration."""
        if is_file_or_video_message_event(event):
            return event
        msg = f"Expected file or video event, got {type(event).__name__}"
        raise TypeError(msg)
