"""Fast native macOS ImageIO CGImage thumbnailing, cropping, and JPEG encoding."""

from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
from typing import Any

# PyObjC Quartz/ImageIO/Foundation exposes dynamic runtime symbols.
# ruff: noqa: ANN401


@dataclass(frozen=True, slots=True)
class EncodedCapture:
    """Directly encoded macOS JPEG screenshot plus source and output pixel dimensions."""

    content: bytes
    source_width: int
    source_height: int
    image_width: int
    image_height: int


def _imageio_api() -> tuple[Any, Any] | None:
    """Return ``(imageio_module, quartz_module)`` when ImageIO destination APIs are available."""
    try:
        import Quartz  # noqa: PLC0415
    except ImportError:
        return None
    imageio: Any | None = None
    try:
        import ImageIO  # noqa: PLC0415

        if hasattr(ImageIO, "CGImageDestinationCreateWithData"):
            imageio = ImageIO
    except ImportError:
        imageio = None
    if imageio is None and hasattr(Quartz, "CGImageDestinationCreateWithData"):
        imageio = Quartz
    if imageio is None:
        return None
    return imageio, Quartz


def _mutable_cf_data(quartz: Any) -> Any | None:
    for module_name in ("Foundation", "AppKit"):
        try:
            module = __import__(module_name)
        except ImportError:
            continue
        ns_mutable_data = getattr(module, "NSMutableData", None)
        if ns_mutable_data is not None and callable(getattr(ns_mutable_data, "data", None)):
            return ns_mutable_data.data()
    create_mutable = getattr(quartz, "CFDataCreateMutable", None)
    if callable(create_mutable):
        return create_mutable(None, 0)
    return None


def crop_cgimage(cg_image: object, *, x: int, y: int, width: int, height: int) -> object | None:
    """Crop a ``CGImage`` natively with CoreGraphics without decoding to PNG/Pillow."""
    if width <= 0 or height <= 0:
        return None
    try:
        import Quartz  # noqa: PLC0415
    except ImportError:
        return None
    crop_fn = getattr(Quartz, "CGImageCreateWithImageInRect", None)
    rect_fn = getattr(Quartz, "CGRectMake", None)
    if not callable(crop_fn) or not callable(rect_fn):
        return None
    return crop_fn(cg_image, rect_fn(x, y, width, height))


def _cgimage_dimensions(quartz: Any, cg_image: object) -> tuple[int, int] | None:
    get_width = getattr(quartz, "CGImageGetWidth", None)
    get_height = getattr(quartz, "CGImageGetHeight", None)
    if not callable(get_width) or not callable(get_height):
        return None
    source_width = int(get_width(cg_image))
    source_height = int(get_height(cg_image))
    return (source_width, source_height) if source_width > 0 and source_height > 0 else None


def _write_jpeg_bytes(imageio: Any, buffer: Any, cg_image: object, properties: dict[object, object]) -> bytes | None:
    create_dest = getattr(imageio, "CGImageDestinationCreateWithData", None)
    add_image = getattr(imageio, "CGImageDestinationAddImage", None)
    finalize = getattr(imageio, "CGImageDestinationFinalize", None)
    if not (callable(create_dest) and callable(add_image) and callable(finalize)):
        return None
    destination = create_dest(buffer, "public.jpeg", 1, None)
    if destination is None:
        return None
    add_image(destination, cg_image, properties)
    if not finalize(destination):
        return None
    content = bytes(buffer)
    return content or None


def encode_cgimage_to_jpeg(
    cg_image: object,
    *,
    max_width: int,
    jpeg_quality: int,
) -> EncodedCapture | None:
    """Encode a ``CGImage`` directly to resized JPEG bytes via ImageIO, or return ``None`` for Pillow fallback."""
    apis = _imageio_api()
    if apis is None:
        return None
    imageio, quartz = apis
    dimensions = _cgimage_dimensions(quartz, cg_image)
    buffer = _mutable_cf_data(quartz) if dimensions is not None else None
    if dimensions is None or buffer is None:
        return None
    source_width, source_height = dimensions
    quality_key = getattr(
        imageio,
        "kCGImageDestinationLossyCompressionQuality",
        "kCGImageDestinationLossyCompressionQuality",
    )
    max_pixel_key = getattr(
        imageio,
        "kCGImageDestinationImageMaxPixelSize",
        "kCGImageDestinationImageMaxPixelSize",
    )
    properties: dict[object, object] = {quality_key: max(0.0, min(1.0, jpeg_quality / 100.0))}
    if source_width > max_width:
        properties[max_pixel_key] = max(max_width, round(source_height * max_width / source_width))
    content = _write_jpeg_bytes(imageio, buffer, cg_image, properties)
    if content is None:
        return None
    # ImageIO can round either axis down. Only read the JPEG header, not its pixels.
    from PIL import Image  # noqa: PLC0415

    try:
        with Image.open(BytesIO(content), formats=("JPEG",)) as encoded:
            image_width, image_height = encoded.size
    except (OSError, Image.DecompressionBombError):
        return None
    return EncodedCapture(
        content=content,
        source_width=source_width,
        source_height=source_height,
        image_width=image_width,
        image_height=image_height,
    )


__all__ = ["EncodedCapture", "crop_cgimage", "encode_cgimage_to_jpeg"]
