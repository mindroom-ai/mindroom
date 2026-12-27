"""Attachment-to-model media conversion helpers."""

from __future__ import annotations

import time
from typing import TYPE_CHECKING

from mindroom.llm.media import Audio, File, Image, Video, named_audio_mime_type
from mindroom.logging_config import get_logger
from mindroom.timing import emit_elapsed_timing

from .storage import AttachmentRecord, filter_attachments_for_context, resolve_attachments

if TYPE_CHECKING:
    from collections.abc import Collection
    from pathlib import Path

__all__ = ["attachment_records_to_media", "resolve_scoped_attachments"]

logger = get_logger(__name__)


def attachment_records_to_media(
    attachment_records: list[AttachmentRecord],
) -> tuple[list[Audio], list[Image], list[File], list[Video]]:
    """Convert attachment records into model media objects."""
    audio: list[Audio] = []
    images: list[Image] = []
    files: list[File] = []
    videos: list[Video] = []

    for record in attachment_records:
        if not record.local_path.is_file():
            continue
        if record.kind == "audio":
            mime_type = record.mime_type
            if mime_type in {None, "application/octet-stream"}:
                # Retention may store the bytes in a .bin even when the sender's filename names an audio format.
                mime_type = named_audio_mime_type(record.filename or "") or mime_type
            audio.append(
                Audio(
                    id=record.attachment_id,
                    filepath=str(record.local_path),
                    mime_type=mime_type,
                ),
            )
        elif record.kind == "image":
            images.append(
                Image(
                    id=record.attachment_id,
                    filepath=str(record.local_path),
                    mime_type=record.mime_type,
                ),
            )
        elif record.kind == "file":
            files.append(
                File(
                    id=record.attachment_id,
                    filepath=str(record.local_path),
                    mime_type=record.mime_type,
                    filename=record.filename,
                ),
            )
        elif record.kind == "video":
            videos.append(
                Video(
                    id=record.attachment_id,
                    filepath=str(record.local_path),
                    mime_type=record.mime_type,
                ),
            )

    return audio, images, files, videos


def resolve_scoped_attachments(
    storage_path: Path,
    attachment_ids: list[str],
    *,
    room_id: str | None = None,
    thread_id: str | None = None,
    parent_scopes: Collection[tuple[str, str]] = (),
) -> list[AttachmentRecord]:
    """Resolve attachment IDs into records scoped to the current context.

    When *room_id* is provided, only attachments registered for the current
    room/thread context, or a forked thread's parents, are included.
    Mismatched records are dropped with a debug log.
    """
    started = time.monotonic()
    rejected_count = 0
    attachment_records = resolve_attachments(storage_path, attachment_ids)
    if room_id is not None:
        attachment_records, rejected = filter_attachments_for_context(
            attachment_records,
            room_id=room_id,
            thread_id=thread_id,
            parent_scopes=parent_scopes,
        )
        rejected_count = len(rejected)
        if rejected:
            logger.debug(
                "Rejected out-of-context attachment IDs",
                rejected=rejected,
                room_id=room_id,
                thread_id=thread_id,
            )
    emit_elapsed_timing(
        "response_payload.resolve_scoped_attachments",
        started,
        room_id=room_id,
        thread_id=thread_id,
        requested_attachment_count=len(attachment_ids),
        resolved_attachment_count=len(attachment_records),
        rejected_attachment_count=rejected_count,
    )
    return attachment_records
