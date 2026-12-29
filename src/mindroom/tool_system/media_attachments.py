"""Retain tool-produced media as authorized attachments without publishing them."""

from __future__ import annotations

import json
from dataclasses import replace
from typing import TYPE_CHECKING, Any
from uuid import uuid4

from mindroom.attachments.storage import register_bytes_attachment
from mindroom.llm.media import Video
from mindroom.tool_system.context_scope import get_tool_runtime_context
from mindroom.tool_system.runtime_context import append_tool_runtime_attachment_id

if TYPE_CHECKING:
    from mindroom.tool_system.tool_function import ToolValue

__all__ = ["finalize_tool_media"]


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
