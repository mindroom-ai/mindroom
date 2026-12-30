"""Retain viewed media and recheck saved video inputs against the resumed turn's grants."""

from __future__ import annotations

import json
from dataclasses import replace
from typing import TYPE_CHECKING, Any
from uuid import uuid4

from mindroom.attachments.storage import load_attachment, register_bytes_attachment
from mindroom.llm.media import Video
from mindroom.tool_system.context_scope import get_tool_runtime_context
from mindroom.tool_system.runtime_context import append_tool_runtime_attachment_id

if TYPE_CHECKING:
    from mindroom.llm.messages import Message
    from mindroom.tool_system.tool_function import ToolValue

__all__ = ["finalize_tool_media", "reauthorize_resumed_videos"]


def _ready_receipt(result: ToolValue) -> dict[str, Any] | None:
    """Return the JSON receipt of a ready media view, or None when ``result`` is not one."""
    try:
        receipt = json.loads(result.content)
    except ValueError:
        return None
    return receipt if isinstance(receipt, dict) and receipt.get("view_status") == "ready" else None


def finalize_tool_media(result: ToolValue) -> ToolValue:
    """Keep a ready view's delivered bytes as an attachment without reopening the source path."""
    context = get_tool_runtime_context()
    if context is None or context.storage_path is None or len(result.images) + len(result.videos) != 1:
        return result
    metadata = _ready_receipt(result)
    if metadata is None or metadata.get("attachment_id"):
        return result
    media = (result.images or result.videos)[0]
    kind = "video" if isinstance(media, Video) else "image"
    mime = media.mime_type
    if not isinstance(media.content, bytes) or not mime:
        return result
    if kind == "video":
        extension = f".{media.format}" if media.format and media.format.isascii() and media.format.isalnum() else ""
    elif mime in {"image/png", "image/jpeg"}:
        extension = ".png" if mime == "image/png" else ".jpg"
    else:
        return result
    attachment_id = f"att_{uuid4().hex[:16]}"
    record = register_bytes_attachment(
        context.storage_path,
        media.content,
        kind=kind,
        attachment_id=attachment_id,
        filename=f"viewed-{kind}{extension}",
        mime_type=mime,
        room_id=context.room_id,
        thread_id=context.resolved_thread_id,
        sender=context.requester_id,
    )
    if record is None:
        metadata["attachment_warning"] = "Media is viewable, but a reusable attachment could not be retained."
    else:
        append_tool_runtime_attachment_id(record.attachment_id)
        metadata["attachment_id"] = record.attachment_id
        metadata["attachment_is_viewed_copy"] = True
        if isinstance(media, Video):
            result = replace(result, videos=(replace(media, id=record.attachment_id),))
    return replace(result, content=json.dumps(metadata, sort_keys=True))


def reauthorize_resumed_videos(messages: list[Message]) -> None:
    """Drop saved Matrix video inputs that no longer have an attachment grant before provider replay."""
    context = get_tool_runtime_context()
    if context is None or context.execution_identity.channel != "matrix":
        return
    received = set(context.attachment_ids) | set(context.runtime_attachment_ids)
    scope = context.room_id, context.resolved_thread_id
    storage_path = context.storage_path
    parent_scopes = context.fork_parent_scopes

    def allowed(video: Video) -> bool:
        # Only retained attachments have the reserved ID; in particular, a headless inline view has no grant to refresh.
        if not video.id.startswith("att_"):
            return True
        record = load_attachment(storage_path, video.id) if storage_path is not None else None
        if record is None or record.kind != "video" or not record.local_path.is_file():
            return False
        if video.filepath is not None and video.filepath != str(record.local_path):
            return False
        origin = record.room_id, record.thread_id
        return origin == scope or (video.id in received and origin in parent_scopes)

    for index, message in enumerate(messages):
        if message.videos and len(kept := [video for video in message.videos if allowed(video)]) != len(message.videos):
            messages[index] = replace(message, videos=kept or None)
