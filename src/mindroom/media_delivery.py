"""Bounded media delivery from authorized files and image preparation for browser captures."""

from __future__ import annotations

import io
import json
import os
import warnings
from pathlib import PurePath
from typing import TYPE_CHECKING
from uuid import uuid4

from mindroom.constants import RETAINED_MEDIA_MAX_BYTES
from mindroom.file_access import resolve_agent_file
from mindroom.llm.image_encoding import (
    MAX_IMAGE_DECODED_PIXELS,
    MAX_IMAGE_EDGE,
    MAX_IMAGE_SOURCE_BYTES,
    MAX_INLINE_IMAGE_BYTES,
    encode_png_or_jpeg,
)
from mindroom.llm.media import (
    IMAGE_HEADER_BYTES,
    INLINE_TOOL_VIDEO_VIEW_KEY,
    VIEWED_IMAGE_ID_PREFIX,
    VIEWED_VIDEO_ID_PREFIX,
    Image,
    Video,
    image_format,
    named_mime_type,
)
from mindroom.tool_system.tool_function import ToolValue
from mindroom.tool_system.video_snapshots import read_video_snapshot

if TYPE_CHECKING:
    from pathlib import Path

    from mindroom.config.models import FileAccess
    from mindroom.file_access import AuthorizedFile

__all__ = [
    "SUPPORTED_IMAGE_FORMATS",
    "image_result",
    "media_error",
    "video_result",
    "view_agent_media",
]

# Untrusted images decode only in these formats, so Pillow never hands them to an external renderer such as Ghostscript.
SUPPORTED_IMAGE_FORMATS = ("PNG", "JPEG", "GIF", "WEBP")


def media_error(message: str, *, metadata: dict[str, object]) -> ToolValue:
    """Keep the artifact receipt while explicitly reporting unsuccessful viewing."""
    return ToolValue(content=json.dumps({**metadata, "view_status": "error", "message": message}, sort_keys=True))


def image_result(data: bytes, *, metadata: dict[str, object]) -> ToolValue:  # noqa: PLR0911
    """Deliver supported image bytes as model media with disclosed transformations."""
    if not data:
        return media_error("Image file is empty.", metadata=metadata)
    if len(data) > MAX_IMAGE_SOURCE_BYTES:
        return media_error(f"Image exceeds the {MAX_IMAGE_SOURCE_BYTES}-byte source limit.", metadata=metadata)

    # Keep the image decoder lazy during slim worker startup.
    from PIL import Image as PILImage  # noqa: PLC0415
    from PIL import ImageOps, UnidentifiedImageError  # noqa: PLC0415

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", PILImage.DecompressionBombWarning)
            with PILImage.open(io.BytesIO(data)) as source:
                original_width, original_height = source.size
                if source.format not in SUPPORTED_IMAGE_FORMATS:
                    return media_error("Viewing supports PNG, JPEG, GIF and WebP images.", metadata=metadata)
                if original_width * original_height > MAX_IMAGE_DECODED_PIXELS:
                    return media_error(
                        f"Image exceeds the {MAX_IMAGE_DECODED_PIXELS}-pixel decoded limit.",
                        metadata=metadata,
                    )
                animated = source.n_frames > 1 if source.format in {"GIF", "WEBP", "PNG"} else False
                source.seek(0)
                oriented = ImageOps.exif_transpose(source)
                assert oriented is not None
                original_format = source.format
                resized = max(oriented.size) > MAX_IMAGE_EDGE
                oriented.thumbnail((MAX_IMAGE_EDGE, MAX_IMAGE_EDGE), PILImage.Resampling.LANCZOS)
                converted = original_format not in {"PNG", "JPEG"} or bool(source.getexif().get(274))
                if resized or animated or converted or len(data) > MAX_INLINE_IMAGE_BYTES:
                    data, mime_type = encode_png_or_jpeg(oriented, max_bytes=MAX_INLINE_IMAGE_BYTES)
                    converted = True
                else:
                    mime_type = "image/png" if original_format == "PNG" else "image/jpeg"
                if len(data) > MAX_INLINE_IMAGE_BYTES:
                    return media_error(
                        f"Prepared image exceeds the {MAX_INLINE_IMAGE_BYTES}-byte payload limit.",
                        metadata=metadata,
                    )
                width, height = oriented.size
    except (
        OSError,
        ValueError,
        SyntaxError,
        UnidentifiedImageError,
        PILImage.DecompressionBombError,
        PILImage.DecompressionBombWarning,
    ):
        return media_error("Image cannot be decoded safely as PNG, JPEG, GIF or WebP.", metadata=metadata)

    receipt = {
        **metadata,
        "view_status": "ready",
        "mime_type": mime_type,
        "width": width,
        "height": height,
        "original_width": original_width,
        "original_height": original_height,
        "size_bytes": len(data),
        "resized": resized,
        "converted": converted,
        "first_frame_only": animated,
    }
    return ToolValue(
        content=json.dumps(receipt, sort_keys=True),
        images=(Image(id=f"{VIEWED_IMAGE_ID_PREFIX}{uuid4().hex}", content=data, mime_type=mime_type),),
    )


def video_result(
    data: bytes,
    *,
    filename: str,
    metadata: dict[str, object],
    mime_type: str | None = None,
    attachment_id: str | None = None,
) -> ToolValue:
    """Return the original video bytes without decoding in the file viewer."""
    if not data or len(data) > RETAINED_MEDIA_MAX_BYTES:
        return media_error(
            f"Video is empty or exceeds the {RETAINED_MEDIA_MAX_BYTES}-byte source limit.",
            metadata=metadata,
        )
    mime = mime_type
    if attachment_id is None:
        candidate = mime or named_mime_type(filename) or ""
        mime = candidate if candidate.startswith("video/") else "video/unknown"
    receipt = {**metadata, "view_status": "ready", "view_kind": "video", "mime_type": mime, "size_bytes": len(data)}
    video = Video(
        id=attachment_id or f"{VIEWED_VIDEO_ID_PREFIX}{uuid4().hex}",
        content=data,
        mime_type=mime,
        format=PurePath(filename).suffix.lstrip(".").lower() or None,
        metadata={INLINE_TOOL_VIDEO_VIEW_KEY: True},
    )
    if attachment_id is None:
        receipt["view_id"] = video.id
    return ToolValue(content=json.dumps(receipt, sort_keys=True), videos=(video,))


def _supported_image(data: bytes) -> bool:
    return (image_format(data[:IMAGE_HEADER_BYTES]) or "").upper() in SUPPORTED_IMAGE_FORMATS


def _read_authorized_media(authorized: AuthorizedFile, *, video_limit: int | None) -> bytes:
    """Read through directory descriptors so path swaps cannot escape the authorizing root."""
    with authorized.open() as file:
        limit = MAX_IMAGE_SOURCE_BYTES
        if video_limit is not None:
            video = not _supported_image(file.read(IMAGE_HEADER_BYTES))
            if video:
                limit = video_limit
            file.seek(0)
        else:
            video = False
        size = os.fstat(file.fileno()).st_size
        if size > limit:
            message = f"Media exceeds the {limit}-byte source limit."
            raise ValueError(message)
        return read_video_snapshot(file, size) if video else file.read(limit + 1)


def view_agent_media(
    path: str,
    *,
    workspace: Path | None,
    file_access: FileAccess,
    video_source_limit: int = RETAINED_MEDIA_MAX_BYTES,
) -> ToolValue:
    """Read one regular image or video under the agent's file access, resolving relative paths from the workspace."""
    metadata: dict[str, object] = {"path": path}
    if not isinstance(path, str) or not path.strip():
        return media_error("path must be a non-empty string.", metadata=metadata)
    if file_access == "workspace" and workspace is None:
        return media_error("An authorized workspace is required for path viewing.", metadata=metadata)
    try:
        authorized = resolve_agent_file(
            path,
            workspace_root=workspace,
            file_access=file_access,
            field_name="Media path",
        )
        metadata["path"] = authorized.relative.as_posix() if file_access == "workspace" else authorized.display_path
        filename = authorized.relative.name
        mime = named_mime_type(filename)
        video = mime is not None and mime.startswith("video/")
        data = _read_authorized_media(authorized, video_limit=video_source_limit if video else None)
    except ValueError as exc:
        return media_error(str(exc), metadata=metadata)
    except OSError:
        return media_error(
            "Media file is missing, inaccessible, or outside the authorized workspace.",
            metadata=metadata,
        )
    if video and not _supported_image(data):
        return video_result(data, filename=filename, metadata=metadata, mime_type=mime)
    return image_result(data, metadata=metadata)
