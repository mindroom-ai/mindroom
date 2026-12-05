"""Bounded image preparation shared by file viewing and browser captures.

Only image media is supported here today; callers retain source artifacts and
supply their own authorized resolution of files and attachment handles.
"""

from __future__ import annotations

import io
import json
import os
import warnings
from typing import TYPE_CHECKING
from uuid import uuid4

from mindroom.file_access import resolve_agent_file
from mindroom.llm.image_encoding import (
    MAX_IMAGE_DECODED_PIXELS,
    MAX_IMAGE_EDGE,
    MAX_IMAGE_SOURCE_BYTES,
    MAX_INLINE_IMAGE_BYTES,
    encode_png_or_jpeg,
)
from mindroom.llm.media import VIEWED_IMAGE_ID_PREFIX, Image
from mindroom.tool_system.tool_function import ToolValue

if TYPE_CHECKING:
    from pathlib import Path

    from PIL.Image import Image as PillowImage

    from mindroom.config.models import FileAccess
    from mindroom.file_access import AuthorizedFile

__all__ = [
    "MAX_DECODED_PIXELS",
    "MAX_SOURCE_BYTES",
    "SUPPORTED_IMAGE_FORMATS",
    "image_result",
    "media_error",
    "view_agent_image",
]

MAX_SOURCE_BYTES = MAX_IMAGE_SOURCE_BYTES
_MAX_IMAGE_BYTES = MAX_INLINE_IMAGE_BYTES
# Untrusted images decode only in these formats, so Pillow never hands them to an external renderer such as Ghostscript.
SUPPORTED_IMAGE_FORMATS = ("PNG", "JPEG", "GIF", "WEBP")
MAX_DECODED_PIXELS = MAX_IMAGE_DECODED_PIXELS
_MAX_EDGE = MAX_IMAGE_EDGE


def media_error(message: str, *, metadata: dict[str, object]) -> ToolValue:
    """Keep the artifact receipt while explicitly reporting unsuccessful viewing."""
    return ToolValue(content=json.dumps({**metadata, "view_status": "error", "message": message}, sort_keys=True))


def _encode_image(image: PillowImage) -> tuple[bytes, str]:
    return encode_png_or_jpeg(image, max_bytes=_MAX_IMAGE_BYTES)


def image_result(data: bytes, *, metadata: dict[str, object]) -> ToolValue:  # noqa: PLR0911
    """Deliver supported image bytes as model media with disclosed transformations."""
    if not data:
        return media_error("Image file is empty.", metadata=metadata)
    if len(data) > MAX_SOURCE_BYTES:
        return media_error(f"Image exceeds the {MAX_SOURCE_BYTES}-byte source limit.", metadata=metadata)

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
                if original_width * original_height > MAX_DECODED_PIXELS:
                    return media_error(
                        f"Image exceeds the {MAX_DECODED_PIXELS}-pixel decoded limit.",
                        metadata=metadata,
                    )
                animated = source.n_frames > 1 if source.format in {"GIF", "WEBP", "PNG"} else False
                source.seek(0)
                oriented = ImageOps.exif_transpose(source)
                assert oriented is not None
                original_format = source.format
                resized = max(oriented.size) > _MAX_EDGE
                oriented.thumbnail((_MAX_EDGE, _MAX_EDGE), PILImage.Resampling.LANCZOS)
                converted = original_format not in {"PNG", "JPEG"} or bool(source.getexif().get(274))
                if resized or animated or converted or len(data) > _MAX_IMAGE_BYTES:
                    data, mime_type = _encode_image(oriented)
                    converted = True
                else:
                    mime_type = "image/png" if original_format == "PNG" else "image/jpeg"
                if len(data) > _MAX_IMAGE_BYTES:
                    return media_error(
                        f"Prepared image exceeds the {_MAX_IMAGE_BYTES}-byte payload limit.",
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


def _read_authorized_image(authorized: AuthorizedFile) -> bytes:
    """Read through directory descriptors so path swaps cannot escape the authorizing root."""
    with authorized.open() as file:
        if os.fstat(file.fileno()).st_size > MAX_SOURCE_BYTES:
            message = f"Image exceeds the {MAX_SOURCE_BYTES}-byte source limit."
            raise ValueError(message)
        return file.read(MAX_SOURCE_BYTES + 1)


def view_agent_image(path: str, *, workspace: Path | None, file_access: FileAccess) -> ToolValue:
    """Read one regular image under the agent's file access, resolving relative paths from the workspace."""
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
            field_name="Image path",
        )
        metadata["path"] = authorized.relative.as_posix() if file_access == "workspace" else authorized.display_path
        data = _read_authorized_image(authorized)
    except ValueError as exc:
        return media_error(str(exc), metadata=metadata)
    except OSError:
        return media_error(
            "Image file is missing, inaccessible, or outside the authorized workspace.",
            metadata=metadata,
        )
    return image_result(data, metadata=metadata)
